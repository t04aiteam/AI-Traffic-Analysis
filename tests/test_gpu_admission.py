"""GPU admission: the lock shared with the other services on the card, and the free-memory check.

Failure modes covered:
1. Two processes load at once: the second waits for the first, or gives up after its
   wait with GpuBusy, never loading alongside it.
2. Free memory below the need: GpuBusy, the factory never runs, the slot stays empty,
   and the same slot loads once memory frees.
3. The first load of a process also pays for its CUDA context; later loads do not.
4. nvidia-smi missing or failing: the load goes ahead (logged as unknown).
5. The GPU is named the way nvidia-smi names it, through CUDA_VISIBLE_DEVICES.
6. A missing lock file is created world-writable (services run as different users).
7. A refused load is a 503 with Retry-After, not a 500 or a per-image error.
"""

import os
import stat
import subprocess
import sys
import textwrap
import time
from pathlib import Path
from typing import Callable, Optional

import pytest
from fastapi.testclient import TestClient

from test_auto_endpoint import _jpg, app_main  # noqa: F401 - fixture
from utils.gpu_admission import GpuAdmission, GpuBusy, free_mib, physical_gpu
from utils.idle_model import IdleModel

ROOT = Path(__file__).resolve().parents[1]


def _gate(
    path: Path,
    free: Callable[[str], Optional[int]] = lambda gpu: 100_000,
    wait_s: float = 5.0,
    **needs: int,
) -> GpuAdmission:
    """Build an admission gate on a private lock file.

    Args:
        path: lock file.
        free: fake free-memory query.
        wait_s: lock wait.
        **needs: slot name to MiB.

    Returns:
        The gate.
    """
    return GpuAdmission("0", str(path), {"context": 0, **needs}, wait_s, smi=free)


def test_second_process_waits_for_the_first_load(tmp_path: Path) -> None:
    lock = tmp_path / "gpu0.lock"
    holder = subprocess.Popen(
        [
            sys.executable,
            "-c",
            textwrap.dedent(
                f"""
                import sys, time
                from utils.gpu_admission import GpuAdmission
                gate = GpuAdmission("0", {str(lock)!r}, {{"m": 0}}, 5)
                with gate.admit("m"):
                    print("held", flush=True)
                    time.sleep(2)
                """
            ),
        ],
        cwd=ROOT,
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        assert holder.stdout.readline().strip() == "held"
        # A short wait gives up without loading.
        t0 = time.monotonic()
        with pytest.raises(GpuBusy, match="still loading"):
            with _gate(lock, wait_s=0.5, m=0).admit("m"):
                raise AssertionError("loaded while another process held the lock")
        assert time.monotonic() - t0 < 1.5
        # A long enough wait loads right after the holder lets go, not before.
        t0 = time.monotonic()
        with _gate(lock, wait_s=10, m=0).admit("m"):
            assert holder.poll() is not None or time.monotonic() - t0 > 0.5
    finally:
        holder.wait(10)
    assert holder.returncode == 0


def test_refused_load_leaves_slot_empty_then_loads_when_memory_frees(
    tmp_path: Path,
) -> None:
    free = {"mib": 500}
    gate = _gate(tmp_path / "l", free=lambda gpu: free["mib"], m=1000)
    built = []
    slot = IdleModel(
        "m", lambda: built.append(1) or (lambda x: x * 2), 0, admit=gate.admit
    )

    with pytest.raises(GpuBusy, match="500 MiB free, this load needs 1000 MiB"):
        slot(21)
    assert built == [] and not slot.loaded

    free["mib"] = 4000
    assert slot(21) == 42
    assert built == [1] and slot.loaded


def test_context_counts_until_the_first_load(tmp_path: Path) -> None:
    gate = GpuAdmission(
        "0", str(tmp_path / "l"), {"context": 400, "m": 1000}, 5, smi=lambda g: 10**6
    )
    assert gate.need("m") == 1400
    with gate.admit("m"):
        pass
    assert gate.need("m") == 1000


def test_failed_load_still_owes_the_context(tmp_path: Path) -> None:
    gate = GpuAdmission(
        "0", str(tmp_path / "l"), {"context": 400, "m": 1000}, 5, smi=lambda g: 10**6
    )
    with pytest.raises(RuntimeError):
        with gate.admit("m"):
            raise RuntimeError("CUDA out of memory")
    assert gate.need("m") == 1400


def test_zero_need_skips_the_memory_check(tmp_path: Path) -> None:
    gate = _gate(tmp_path / "l", free=lambda gpu: 0, m=0)
    with gate.admit("m"):
        pass


def test_unknown_free_memory_loads_anyway(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    gate = _gate(tmp_path / "l", free=lambda gpu: None, m=1000)
    caplog.set_level("INFO", logger="utils.idle_model")
    with gate.admit("m"):
        pass
    assert "result=unknown" in caplog.text and "free=unknown" in caplog.text


def test_log_line_names_gpu_free_need_and_result(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level("INFO", logger="utils.idle_model")
    with _gate(tmp_path / "l", free=lambda gpu: 5000, m=1000).admit("m"):
        time.sleep(0.5)  # a slow load is not lock wait
    with pytest.raises(GpuBusy):
        with _gate(tmp_path / "l", free=lambda gpu: 10, m=1000).admit("m"):
            pass
    assert (
        "gpu admission gpu=0 slot=m free=5000 need=1000 waited=0.0s result=loaded"
        in caplog.text
    )
    assert "result=loaded" in caplog.text and "result=refused" in caplog.text


def test_missing_lock_file_is_created_world_writable(tmp_path: Path) -> None:
    lock = tmp_path / "tts-gpu0.lock"
    old = os.umask(0o022)
    try:
        with _gate(lock, m=0).admit("m"):
            pass
    finally:
        os.umask(old)
    assert stat.S_IMODE(lock.stat().st_mode) == 0o666


def test_a_symlink_at_the_lock_path_is_refused_and_its_target_untouched(
    tmp_path: Path,
) -> None:
    target = tmp_path / "victim"
    lock = tmp_path / "tts-gpu0.lock"
    lock.symlink_to(target)  # dangling: a plain O_CREAT would create the target 0666
    with pytest.raises(GpuBusy), _gate(lock, m=0).admit("m"):
        pass
    assert not target.exists()
    target.write_text("x")
    target.chmod(0o600)
    with pytest.raises(GpuBusy), _gate(lock, m=0).admit("m"):
        pass
    assert stat.S_IMODE(target.stat().st_mode) == 0o600


def test_a_fifo_at_the_lock_path_is_refused_without_blocking(tmp_path: Path) -> None:
    lock = tmp_path / "tts-gpu0.lock"
    os.mkfifo(lock)
    with pytest.raises(GpuBusy), _gate(lock, m=0).admit("m"):
        pass


def test_free_mib_asks_nvidia_smi_for_that_gpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = tmp_path / "nvidia-smi"
    fake.write_text('#!/bin/sh\necho "$@" > "$(dirname "$0")/args"\necho 1234\n')
    fake.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}{os.pathsep}{os.environ['PATH']}")
    assert free_mib("3") == 1234
    assert (tmp_path / "args").read_text().split()[-2:] == ["-i", "3"]


def test_free_mib_is_none_without_nvidia_smi(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PATH", "/nonexistent")
    assert free_mib("0") is None


def test_gpu_is_named_through_cuda_visible_devices() -> None:
    assert physical_gpu(0, {}) == "0"
    assert physical_gpu(1, {"CUDA_VISIBLE_DEVICES": "2,3"}) == "3"


def test_settings_come_from_the_environment() -> None:
    gate = GpuAdmission.from_env(
        0,
        {
            "CUDA_VISIBLE_DEVICES": "3",
            "GPU_NEED_MIB_PLATE_DETECTOR": "0",
            "GPU_NEED_MIB_OCR_PPV6": "2500",
            "GPU_LOCK_WAIT_SECONDS": "7",
        },
    )
    assert gate.lock_path == "/tmp/tts-gpu3.lock"  # audio-api's path: one lock per card
    assert gate.need("plate_detector") == 0
    assert gate.needs["ocr_ppv6"] == 2500
    assert gate.wait_s == 7
    assert GpuAdmission.from_env(
        0, {"GPU_LOCK_PATH": "/host-tmp/tts-gpu0.lock"}
    ).lock_path == ("/host-tmp/tts-gpu0.lock")


def test_refused_load_is_a_503_with_retry_after(app_main) -> None:  # noqa: F811
    def busy(*_args, **_kwargs):
        raise GpuBusy(
            "GPU 0 has 10 MiB free, this load needs 1000 MiB (plate_detector)"
        )

    app_main.traffic_service.process_frame = busy
    app_main._auto_one = busy
    client = TestClient(app_main.app)

    frame = client.post("/predict/frame", files={"file": ("f.jpg", _jpg(h=480, w=640))})
    assert frame.status_code == 503
    assert frame.headers["retry-after"] == "30"
    assert "1000 MiB" in frame.json()["detail"]

    auto = client.post("/predict/plates/auto", files={"files": ("p.jpg", _jpg())})
    assert auto.status_code == 503, auto.text
    assert auto.headers["retry-after"] == "30"
