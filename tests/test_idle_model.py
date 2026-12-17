"""Idle GPU models must unload, and unloading must never break a request.

Codex review 2026-12-14: every model stayed on the GPU for the life of the process.
Failure modes covered: unload during an inference, two cold requests loading twice,
a failed load leaving a half-built model referenced, reload after unload, attribute
access (YOLO `.names`) after unload, unload disabled with idle_s None.
"""

import threading
import time
from typing import Any, Callable, Optional

import pytest

from types import SimpleNamespace

from utils.idle_model import IdleModel, release_gpu_caches


class _Clock:
    """Manually advanced monotonic clock."""

    def __init__(self) -> None:
        self.t = 0.0

    def __call__(self) -> float:
        """Current time.

        Returns:
            Seconds.
        """
        return self.t


class _Model:
    """Fake model that fails if it runs after being released."""

    names = {0: "car"}
    """Plain attribute, like YOLO's."""

    def __init__(self) -> None:
        self.released = False
        self.busy = False

    def __call__(self, x: int, hold: float = 0.0) -> int:
        """Inference.

        Args:
            x: input.
            hold: seconds to stay busy.

        Returns:
            x.

        Raises:
            RuntimeError: when called after release or concurrently.
        """
        if self.released or self.busy:
            raise RuntimeError("bad state")
        self.busy = True
        time.sleep(hold)
        self.busy = False
        return x

    def predict(self, input: int) -> int:  # noqa: A002 - PaddleOCR's keyword
        """PaddleOCR-style method.

        Args:
            input: input.

        Returns:
            input.
        """
        return self(input)


def _slot(
    idle_s: float = 10.0,
    clock: Optional[_Clock] = None,
    factory: Optional[Callable[[], Any]] = None,
    releases: Optional[list] = None,
) -> tuple:
    """Build a slot without its reaper thread interfering (clock-driven tests).

    Args:
        idle_s: idle window.
        clock: time source.
        factory: model builder.
        releases: list appended to on each release.

    Returns:
        (slot, built models list).
    """
    built: list = []

    def make() -> _Model:
        """Build and record a model.

        Returns:
            The model.
        """
        m = _Model()
        built.append(m)
        return m

    rel = releases if releases is not None else []
    slot = IdleModel(
        "t",
        factory or make,
        idle_s,
        release=lambda: rel.append(1),
        clock=clock or _Clock(),
    )
    slot._stop.set()
    return slot, built


def test_lazy_then_loaded_once():
    slot, built = _slot()
    assert not slot.loaded and built == []
    assert slot(3) == 3 and slot.predict(input=4) == 4
    assert len(built) == 1 and slot.loads == 1


def test_unloads_after_idle_and_reloads():
    clock, releases = _Clock(), []
    slot, built = _slot(idle_s=10, clock=clock, releases=releases)
    slot(1)
    clock.t = 9.9
    assert not slot.unload_if_idle() and slot.loaded
    clock.t = 10.0
    assert slot.unload_if_idle() and not slot.loaded
    assert releases == [1]
    for cycle in range(3):
        assert slot(cycle) == cycle
        clock.t += 11
        assert slot.unload_if_idle()
    assert slot.loads == 4 and slot.unloads == 4 and len(built) == 4


def test_names_attribute_after_unload():
    clock = _Clock()
    slot, _ = _slot(idle_s=1, clock=clock)
    assert slot.names == {0: "car"}
    clock.t = 5
    assert slot.unload_if_idle()
    assert slot.names == {0: "car"} and slot.loaded


def test_method_bound_before_unload_uses_reloaded_model():
    clock = _Clock()
    slot, built = _slot(idle_s=1, clock=clock)
    predict = slot.predict
    clock.t = 5
    slot.unload_if_idle()
    built[0].released = True
    assert predict(input=7) == 7 and len(built) == 2


def test_never_unloads_mid_inference():
    """Real reaper thread, inference longer than the idle window."""
    built: list = []

    def make() -> _Model:
        """Build a model.

        Returns:
            The model.
        """
        built.append(_Model())
        return built[-1]

    slot = IdleModel("t", make, idle_s=0.05, release=lambda: None)
    try:
        assert slot(1, hold=0.4) == 1
        assert slot.unloads == 0
        deadline = time.monotonic() + 2
        while slot.loaded and time.monotonic() < deadline:
            time.sleep(0.02)
        assert not slot.loaded and slot.unloads == 1
    finally:
        slot.close()


def test_concurrent_cold_start_loads_once():
    calls = []

    def slow_make() -> _Model:
        """Slow load, like PaddleOCR.

        Returns:
            The model.
        """
        calls.append(1)
        time.sleep(0.1)
        return _Model()

    slot, _ = _slot(factory=slow_make)
    barrier, errors = threading.Barrier(6), []

    def one() -> None:
        """Call the slot together with the others."""
        barrier.wait()
        try:
            slot(1)
        except Exception as e:  # noqa: BLE001 - collected for the assert
            errors.append(e)

    threads = [threading.Thread(target=one) for _ in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert errors == [] and len(calls) == 1


def test_failed_load_leaves_slot_empty_and_retries():
    attempts = []

    def flaky() -> _Model:
        """Fail the first load (CUDA OOM on a busy GPU).

        Returns:
            The model.

        Raises:
            RuntimeError: on the first attempt.
        """
        attempts.append(1)
        if len(attempts) == 1:
            raise RuntimeError("CUDA out of memory")
        return _Model()

    slot, _ = _slot(factory=flaky)
    with pytest.raises(RuntimeError):
        slot(1)
    assert not slot.loaded and slot.loads == 0
    assert slot(2) == 2 and slot.loads == 1


def test_zero_idle_never_unloads():
    clock = _Clock()
    slot, _ = _slot(idle_s=None, clock=clock)
    slot(1)
    clock.t = 1e9
    assert not slot.unload_if_idle() and slot.loaded


def test_private_attribute_does_not_load():
    slot, built = _slot()
    with pytest.raises(AttributeError):
        slot.__deepcopy__  # noqa: B018 - the access is the test
    assert built == []


def test_hold_blocks_idle_unload_without_resetting_clock():
    """A request running detector then OCR must not lose a model between calls,
    and holding must not make an unused model look recently used."""
    clock = _Clock()
    slot, _ = _slot(idle_s=60, clock=clock)
    slot(1)
    slot.hold()
    clock.t = 600
    assert not slot.unload_if_idle() and slot.loaded
    slot.release_hold()
    assert slot.unload_if_idle()


def test_back_to_back_holds_do_not_pin_an_unused_model():
    """Constant unrelated traffic: each request holds and releases; model idles out."""
    clock = _Clock()
    slot, _ = _slot(idle_s=60, clock=clock)
    slot(1)
    for t in range(0, 120, 5):
        clock.t = t
        slot.hold()
        slot.release_hold()
    clock.t = 120
    assert slot.unload_if_idle()


def test_hold_does_not_load():
    slot, built = _slot()
    slot.hold()
    slot.release_hold()
    assert built == [] and not slot.loaded


def test_nested_holds():
    clock = _Clock()
    slot, _ = _slot(idle_s=1, clock=clock)
    slot(1)
    slot.hold()
    slot.hold()
    slot.release_hold()
    clock.t = 100
    assert not slot.unload_if_idle()
    slot.release_hold()
    clock.t = 200
    assert slot.unload_if_idle()


def test_request_scope_holds_only_models_it_calls():
    """Overlapping requests that never call a model must not keep it loaded."""
    from utils.idle_model import request_scope

    clock = _Clock()
    used, _ = _slot(idle_s=60, clock=clock)
    unused, _ = _slot(idle_s=60, clock=clock)
    unused(1)
    with request_scope():
        used(1)
        clock.t = 600
        assert not used.unload_if_idle()
        assert unused.unload_if_idle()
    assert used.holds == 0 and unused.holds == 0
    assert used.unload_if_idle()


def test_request_scope_releases_on_error_and_counts_once():
    from utils.idle_model import request_scope

    slot, _ = _slot()
    with pytest.raises(ValueError):
        with request_scope():
            slot(1)
            slot(2)
            assert slot.holds == 1
            raise ValueError
    assert slot.holds == 0


@pytest.mark.parametrize("start", ["call", "attribute", "warm"])
def test_a_load_counts_as_model_work_for_the_hang_watchdog(start: str) -> None:
    from utils import progress

    seen = []

    class Model:
        size = 1

        def __call__(self) -> None:
            return None

    def make() -> Model:
        seen.append(progress._calls)
        return Model()

    slot = IdleModel("t", make, idle_s=None, release=lambda: None)
    if start == "call":
        slot()
    elif start == "attribute":
        assert slot.size == 1
    else:
        slot.warm()
    assert seen and seen[0] >= 1
    assert progress._calls == 0


def test_release_gpu_caches_skips_frameworks_not_loaded(monkeypatch: pytest.MonkeyPatch) -> None:
    """With neither framework imported, release imports nothing and does nothing.

    Args:
        monkeypatch: pytest monkeypatch fixture.
    """
    import sys

    monkeypatch.delitem(sys.modules, "torch", raising=False)
    monkeypatch.delitem(sys.modules, "paddle", raising=False)
    release_gpu_caches()
    assert "torch" not in sys.modules and "paddle" not in sys.modules


def test_release_gpu_caches_empties_loaded_cuda_frameworks(monkeypatch: pytest.MonkeyPatch) -> None:
    """A loaded framework with CUDA gets its cache emptied; one without CUDA is left alone.

    Args:
        monkeypatch: pytest monkeypatch fixture.
    """
    import sys

    calls: list[str] = []
    torch = SimpleNamespace(
        cuda=SimpleNamespace(is_available=lambda: True, empty_cache=lambda: calls.append("torch"))
    )
    paddle = SimpleNamespace(
        device=SimpleNamespace(
            is_compiled_with_cuda=lambda: False,
            cuda=SimpleNamespace(empty_cache=lambda: calls.append("paddle")),
        )
    )
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "paddle", paddle)
    release_gpu_caches()
    assert calls == ["torch"]


def test_release_gpu_caches_logs_a_cuda_error_instead_of_raising(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Interrogate 2026-12-17: a CUDA error in empty_cache made unload() raise after the swap.

    Args:
        monkeypatch: pytest monkeypatch fixture.
        caplog: pytest log capture fixture.
    """
    import sys

    def boom() -> None:
        raise RuntimeError("CUDA error: an illegal memory access was encountered")

    calls: list[str] = []
    torch = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: True, empty_cache=boom))
    paddle = SimpleNamespace(
        device=SimpleNamespace(
            is_compiled_with_cuda=lambda: True,
            cuda=SimpleNamespace(empty_cache=lambda: calls.append("paddle")),
        )
    )
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "paddle", paddle)
    slot = IdleModel("t", lambda: object(), 60, release=release_gpu_caches)
    slot._stop.set()
    slot.warm()
    slot.unload()
    assert calls == ["paddle"]
    assert "empty_cache failed" in caplog.text
    assert slot._model is None
