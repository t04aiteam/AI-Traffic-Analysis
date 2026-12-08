"""Shared models must never run two inferences at once.

Regression, staging 2026-12-08: 3 requests sent together to a freshly started container
gave 2 'processing failed' items in 0.2-2.9 s (warm: 0/3). FastAPI runs the sync
endpoint in a threadpool and every request shares one YOLO / PaddleOCR / fast-plate-ocr
instance; ultralytics builds its predictor on first call and overwrites predictor.args
per call (vehicle 640 vs plate 1280 imgsz), so concurrent first use breaks.
"""

import threading
import time

from utils.serialized import Serialized


class _NotThreadSafe:
    """Fake model that fails if two calls overlap, like a half-built predictor."""

    names = {0: "car"}
    """Plain attribute; must pass through the wrapper untouched."""

    def __init__(self) -> None:
        self.busy = False
        self.calls = 0

    def _enter(self) -> None:
        """Simulate inference that breaks when another call is in flight.

        Raises:
            RuntimeError: when a second call overlaps the first.
        """
        if self.busy:
            raise RuntimeError("concurrent inference")
        self.busy = True
        time.sleep(0.02)
        self.calls += 1
        self.busy = False

    def __call__(self, x: int) -> int:
        """YOLO-style call.

        Args:
            x: input.

        Returns:
            x.
        """
        self._enter()
        return x

    def predict(self, input: int) -> int:  # noqa: A002 - PaddleOCR's keyword
        """PaddleOCR-style method.

        Args:
            input: input.

        Returns:
            input.
        """
        self._enter()
        return input


def _hammer(fn: object, n: int = 8) -> list:
    """Call fn from n threads released together.

    Args:
        fn: callable taking one int.
        n: thread count.

    Returns:
        Exceptions raised, empty when every call succeeded.
    """
    barrier, errors = threading.Barrier(n), []

    def one(i: int) -> None:
        """Wait for the others, then call.

        Args:
            i: thread index.
        """
        barrier.wait()
        try:
            fn(i)
        except Exception as e:
            errors.append(e)

    threads = [threading.Thread(target=one, args=(i,)) for i in range(n)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return errors


def test_unwrapped_model_breaks_under_concurrency() -> None:
    """Control: the fake really does fail when called concurrently."""
    assert _hammer(_NotThreadSafe())


def test_wrapped_call_and_methods_are_serialised() -> None:
    """__call__ and methods go through one lock; attributes pass through."""
    m = _NotThreadSafe()
    w = Serialized(m)
    assert _hammer(w) == []
    assert _hammer(lambda i: w.predict(input=i)) == []
    assert m.calls == 16
    assert w.names == {0: "car"}
    assert w(5) == 5
