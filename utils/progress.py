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
from typing import NamedTuple, Optional


class Beat(NamedTuple):
    """One record in the beat file."""

    last_monotonic: float
    """`time.monotonic()` of the last beat; 0.0 before the first."""
    calls_running: int
    """Model calls running now."""


_FIELD_FORMATS = {"last_monotonic": "d", "calls_running": "q"}
BEAT = struct.Struct("".join(_FIELD_FORMATS[name] for name in Beat._fields))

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
    BEAT.pack_into(shared, 0, *Beat(time.monotonic(), _calls))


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


def read(shared: mmap.mmap) -> Beat:
    """Read a beat map.

    Args:
        shared: map of a beat file.

    Returns:
        The last beat and the number of model calls running.
    """
    return Beat(*BEAT.unpack_from(shared, 0))
