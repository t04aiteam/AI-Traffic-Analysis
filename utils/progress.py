"""Progress beats from the inference worker to its supervisor (the hang watchdog).

The supervisor creates a small file and passes its path in MODEL_BEAT_FILE. The worker
writes two values into it through a shared mmap: the `time.monotonic()` of its last
beat, and how many model calls are running now. The watchdog only counts silence while a
model call runs, so a slow upload or download around the call is never taken for a hang.
CLOCK_MONOTONIC is system-wide, so the supervisor compares the beat with its own clock.
Without MODEL_BEAT_FILE, beats and calls do nothing.
"""

import mmap
import os
import struct
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Optional

BEAT = struct.Struct("dq")  # last beat (monotonic seconds), model calls running

_lock = threading.Lock()
_map: Optional[mmap.mmap] = None
_opened = False
_calls = 0


def _open() -> Optional[mmap.mmap]:
    """Map the beat file once per process.

    Returns:
        The shared map, or None when this process has no supervisor watching it.
    """
    global _map, _opened
    with _lock:
        if not _opened:
            _opened = True
            path = os.environ.get("MODEL_BEAT_FILE")
            if path:
                with open(path, "r+b") as f:
                    _map = mmap.mmap(f.fileno(), BEAT.size)
    return _map


def _write(shared: mmap.mmap) -> None:
    BEAT.pack_into(shared, 0, time.monotonic(), _calls)


def beat() -> None:
    """Record that inference made progress now."""
    shared = _map if _opened else _open()
    if shared is not None:
        with _lock:
            _write(shared)


@contextmanager
def calling() -> Iterator[None]:
    """Mark a model call as running, with a beat as it starts and as it ends.

    Yields:
        None.
    """
    global _calls
    shared = _map if _opened else _open()
    with _lock:
        _calls += 1
        if shared is not None:
            _write(shared)
    try:
        yield
    finally:
        with _lock:
            _calls -= 1
            if shared is not None:
                _write(shared)


def read(shared: mmap.mmap) -> tuple[float, int]:
    """Read a beat map.

    Args:
        shared: map of a beat file.

    Returns:
        The last beat as a `time.monotonic()` value (0.0 before the first), and the
        number of model calls running.
    """
    last, calls = BEAT.unpack_from(shared, 0)
    return last, calls
