"""Progress beats from the inference worker to its supervisor (the hang watchdog).

The supervisor creates an 8-byte file and passes its path in MODEL_BEAT_FILE. Every
model load and call writes `time.monotonic()` into it through a shared mmap, so a beat
costs one struct pack and no system call. CLOCK_MONOTONIC is system-wide, so the
supervisor compares it with its own clock. Without MODEL_BEAT_FILE a beat does nothing.
"""

import mmap
import os
import struct
import threading
import time
from typing import Optional

BEAT = struct.Struct("d")

_lock = threading.Lock()
_map: Optional[mmap.mmap] = None
_opened = False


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


def beat() -> None:
    """Record that inference made progress now."""
    shared = _map if _opened else _open()
    if shared is not None:
        BEAT.pack_into(shared, 0, time.monotonic())


def read(shared: mmap.mmap) -> float:
    """Return the last beat time written into a beat map (0.0 before the first).

    Args:
        shared: map of a beat file.

    Returns:
        A `time.monotonic()` value.
    """
    return BEAT.unpack_from(shared, 0)[0]
