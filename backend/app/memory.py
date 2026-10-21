"""Give freed memory back to the operating system.

The worker decodes full-size images on several threads. glibc keeps memory a thread freed
in that thread's arena for reuse, so the process size ratchets up to its worst moment and
stays there, which on Docker Desktop shows up as a WSL VM that never shrinks.
``MALLOC_ARENA_MAX=2`` (set in the image) limits the arenas; :func:`release` returns the
free pages after a job. Both are no-ops outside glibc (macOS, Windows, musl).
"""

from __future__ import annotations

import ctypes
import ctypes.util
import logging
import threading
import time

log = logging.getLogger(__name__)

_lock = threading.Lock()
_last = 0.0
_libc = None
try:  # glibc only; musl and other platforms have no malloc_trim
    _name = ctypes.util.find_library("c")
    if _name:
        _candidate = ctypes.CDLL(_name)
        if hasattr(_candidate, "malloc_trim"):
            _candidate.malloc_trim.argtypes = [ctypes.c_size_t]
            _candidate.malloc_trim.restype = ctypes.c_int
            _libc = _candidate
except OSError:  # pragma: no cover - no C library to load
    _libc = None


def release(min_interval: float = 5.0) -> bool:
    """Return free heap pages to the OS, at most every ``min_interval`` seconds per process.

    Cheap (a few ms) and safe to call from any thread. Returns True when it ran.
    """
    global _last
    if _libc is None:
        return False
    now = time.monotonic()
    with _lock:
        if now - _last < min_interval:
            return False
        _last = now
    try:
        _libc.malloc_trim(0)
    except Exception as exc:  # pragma: no cover - defensive: never break a job over this
        log.debug("malloc_trim failed: %s", exc)
        return False
    return True


def available() -> bool:
    return _libc is not None
