"""Load a model onto the GPU only when the card has room, one service at a time.

c09 runs audio-api, chi-ban and traffic-ai on one GPU. Each takes the same lock file,
`/tmp/tts-gpu<N>.lock` (N = nvidia-smi index), while it moves weights onto the card,
then checks free memory against what the load needs. Two cold starts never allocate at
once, and a load that would not fit answers 503 instead of crashing another service
with CUDA out-of-memory. The lock path and its semantics are audio-api's
(`deploy/on_demand_gpu.py` `gpu_lock`, shipped 739a1f8); do not change them alone.

Settings (environment):
  GPU_LOCK_PATH            lock file (default /tmp/tts-gpu<N>.lock)
  GPU_LOCK_WAIT_SECONDS    how long a load waits for another service's load (default 120)
  GPU_NEED_MIB_<SLOT>      free MiB a slot's load needs, e.g. GPU_NEED_MIB_PLATE_DETECTOR;
                           0 skips the memory check for that slot (the lock still holds)
  GPU_NEED_MIB_CONTEXT     extra MiB for the first load of a process (its CUDA context)
"""

import fcntl
import logging
import os
import re
import shutil
import stat
import subprocess
import threading
import time
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from typing import Optional

log = logging.getLogger("utils.idle_model")

RETRY_AFTER_SECONDS = 30

# Free MiB each slot's load needs. Box 222 (RTX 3090), 2026-12-16, one process per slot,
# peak nvidia-smi MiB of the process over load + first inference on a 1280x720 frame,
# minus the CUDA context (torch + paddle: 300 MiB), then +50% because a real worker
# with all four slots reached 1178 MiB against 918 MiB summed here (bigger images).
NEED_MIB: Mapping[str, int] = {
    "context": 300,  # measured 300
    "vehicle_detector": 150,  # measured 100
    "plate_detector": 200,  # measured 112
    "ocr_ppv6": 650,  # measured 406
    "ocr_paddle": 650,  # measured 406 (builds the same PP-OCRv6 pipeline)
    "dual_ppocr": 650,  # the PP-OCRv6 pipeline again
    # fast-plate-ocr on onnxruntime: ran on CPU on box 222 (no CUDA provider there), so
    # its GPU arena is unmeasured; 300 is an estimate.
    "ocr_fpo": 300,
    "dual_fpo": 300,
}
DEFAULT_NEED_MIB = 1000  # a slot missing from the table (an SR engine): unmeasured


class GpuBusy(RuntimeError):
    """The GPU cannot take this load now; answered as 503 with Retry-After."""

    retry_after = RETRY_AFTER_SECONDS
    """Seconds a client should wait before trying again."""


def free_mib(gpu: str) -> Optional[int]:
    """Free memory of one GPU per nvidia-smi.

    Args:
        gpu: nvidia-smi index or UUID.

    Returns:
        MiB free, or None when nvidia-smi is missing or fails.
    """
    smi = shutil.which("nvidia-smi")
    if not smi:
        return None
    try:
        out = subprocess.run(
            [
                smi,
                "--query-gpu=memory.free",
                "--format=csv,noheader,nounits",
                "-i",
                gpu,
            ],
            capture_output=True,
            text=True,
            timeout=20,
            check=True,
        ).stdout.split()
        return int(out[0])
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return None


def physical_gpu(ordinal: int, env: Mapping[str, str] = os.environ) -> str:
    """nvidia-smi index of a CUDA ordinal of this process.

    CUDA_VISIBLE_DEVICES renumbers the GPUs a process sees; the lock and the memory
    query must name the card the way every other service on the host does.

    Args:
        ordinal: torch/paddle device index (`cuda:1` -> 1).
        env: environment to read CUDA_VISIBLE_DEVICES from.

    Returns:
        The nvidia-smi index, as a string.
    """
    visible = [
        d.strip() for d in env.get("CUDA_VISIBLE_DEVICES", "").split(",") if d.strip()
    ]
    if ordinal < len(visible):
        device = visible[ordinal]
        if device.isdigit():
            return device
        smi = shutil.which("nvidia-smi")
        if smi:  # a UUID: ask nvidia-smi which index it is
            try:
                out = subprocess.run(
                    [smi, "--query-gpu=index", "--format=csv,noheader", "-i", device],
                    capture_output=True,
                    text=True,
                    timeout=20,
                    check=True,
                ).stdout.split()
                if out and out[0].isdigit():
                    return out[0]
            except (OSError, subprocess.SubprocessError):
                pass
    return str(ordinal)


def _open_lock(path: str) -> int:
    """Open the shared lock file, creating it world-writable if it is missing.

    Args:
        path: lock file path.

    Returns:
        An open file descriptor.

    Raises:
        GpuBusy: when the file can be neither opened nor created, or is a symlink or
            anything but a regular file (another local user could plant one in /tmp).
    """
    # No symlinks, no blocking open of a planted FIFO, not inherited by children.
    flags = os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC
    try:
        try:
            # Read-only first: /tmp is sticky, and another user's file refuses O_CREAT.
            fd = os.open(path, os.O_RDONLY | flags)
        except FileNotFoundError:
            try:
                fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_EXCL | flags, 0o666)
            except FileExistsError:  # another service created it just now
                fd = os.open(path, os.O_RDONLY | flags)
            else:
                os.fchmod(fd, 0o666)  # the other services run as other users
        regular = stat.S_ISREG(os.fstat(fd).st_mode)
    except OSError as exc:
        raise GpuBusy(f"GPU startup lock {path}: {exc}") from exc
    if not regular:
        os.close(fd)
        raise GpuBusy(f"GPU startup lock {path}: not a regular file")
    return fd


class GpuAdmission:
    """Admit model loads onto one GPU: shared lock, then a free-memory check."""

    def __init__(
        self,
        gpu: str,
        lock_path: str,
        needs: Mapping[str, int],
        wait_s: float,
        smi: Callable[[str], Optional[int]] = free_mib,
    ) -> None:
        """Store the settings; nothing is opened until a load.

        Args:
            gpu: nvidia-smi index of the card.
            lock_path: shared lock file.
            needs: slot name to MiB its load needs ("context" for the first load).
            wait_s: seconds to wait for another service's load.
            smi: free-memory query (tests pass a fake).
        """
        self.gpu = gpu
        self.lock_path = lock_path
        self.needs = dict(needs)
        self.wait_s = wait_s
        self._smi = smi
        self._context_paid = False
        self._paid_lock = threading.Lock()

    @classmethod
    def from_env(
        cls, ordinal: int, env: Mapping[str, str] = os.environ
    ) -> "GpuAdmission":
        """Build from the environment for this process's CUDA ordinal.

        Args:
            ordinal: torch/paddle device index.
            env: environment.

        Returns:
            The admission gate.
        """
        gpu = physical_gpu(ordinal, env)
        needs = dict(NEED_MIB)
        for key, value in env.items():
            m = re.fullmatch(r"GPU_NEED_MIB_([A-Z0-9_]+)", key)
            if m and value.strip().isdigit():
                needs[m.group(1).lower()] = int(value)
        return cls(
            gpu=gpu,
            lock_path=env.get("GPU_LOCK_PATH") or f"/tmp/tts-gpu{gpu}.lock",
            needs=needs,
            wait_s=float(env.get("GPU_LOCK_WAIT_SECONDS", "120")),
        )

    def need(self, name: str) -> int:
        """MiB this slot's load needs now.

        Args:
            name: slot name.

        Returns:
            0 when the slot's check is off; else its need plus the CUDA context
            while this process has not loaded anything onto the GPU yet.
        """
        need = self.needs.get(name, DEFAULT_NEED_MIB)
        if need and not self._context_paid:
            need += self.needs.get("context", 0)
        return need

    @contextmanager
    def admit(self, name: str) -> Iterator[None]:
        """Hold the GPU lock while the body loads a model, after checking free memory.

        Args:
            name: slot name, for the need table and the log.

        Raises:
            GpuBusy: another load held the lock past wait_s, or the card has less free
                memory than the load needs. Nothing was loaded.
        """
        t0 = time.monotonic()
        fd = _open_lock(self.lock_path)
        try:
            while True:
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    if time.monotonic() - t0 >= self.wait_s:
                        self._log(
                            name,
                            None,
                            self.need(name),
                            time.monotonic() - t0,
                            "refused",
                        )
                        raise GpuBusy(
                            f"another service is still loading onto GPU {self.gpu} "
                            f"after {self.wait_s:g} s ({self.lock_path})"
                        ) from None
                    time.sleep(0.2)
            waited = time.monotonic() - t0  # the lock wait only, not the load
            need = self.need(name)
            free = self._smi(self.gpu) if need else None
            if need and free is not None and free < need:
                self._log(name, free, need, waited, "refused")
                raise GpuBusy(
                    f"GPU {self.gpu} has {free} MiB free, this load needs {need} MiB "
                    f"({name}); try again later"
                )
            yield
            with self._paid_lock:
                self._context_paid = True
            self._log(
                name,
                free,
                need,
                waited,
                "unknown" if need and free is None else "loaded",
            )
        finally:
            os.close(fd)  # closing the descriptor releases the flock

    def _log(
        self, name: str, free: Optional[int], need: int, waited: float, result: str
    ) -> None:
        log.log(
            logging.WARNING if result != "loaded" else logging.INFO,
            "gpu admission gpu=%s slot=%s free=%s need=%s waited=%.1fs result=%s",
            self.gpu,
            name,
            "unknown" if free is None else free,
            need,
            waited,
            result,
        )
