"""Load a model on first use and drop it after it sits idle, so idle GPU memory goes back.

Drop-in for `Serialized`: same call/method proxy, same one-inference-at-a-time lock.
The lock also guards load and unload, so a model is never unloaded mid-inference and
two cold requests never load it twice. A failed load leaves the slot empty; the next
call retries from scratch (no half-built engine stays referenced).

What unloading gives back: the weights and the allocator caches (torch, paddle; ONNX
Runtime frees its arena when the session is dropped). It does not give back the CUDA
context (a few hundred MB per process per GPU), which lives until the process exits.
"""

import gc
import logging
import sys
import threading
import time
from contextlib import AbstractContextManager, contextmanager, nullcontext
from contextvars import ContextVar
from typing import Any, Callable, Iterator, Optional, Set, Union

from utils.progress import calling

log = logging.getLogger(__name__)

_request_slots: ContextVar[Optional[Set["IdleModel"]]] = ContextVar(
    "idle_request_slots", default=None
)


def optional_seconds(raw: Union[str, float, None]) -> Optional[float]:
    """Positive seconds, or None for "never": the one place blank, 0 and negative mean off."""
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        return None
    seconds = float(raw)
    return seconds if seconds > 0 else None


class _HoldCounter:
    """Count of requests pinning a model, behind its own leaf lock.

    The lock guards only the integer and never wraps a call out, so it cannot take
    part in a lock cycle with the model lock.
    """

    def __init__(self) -> None:
        """Start at zero."""
        self._lock = threading.Lock()
        self._count = 0

    def add(self) -> None:
        """Pin the model one more time."""
        with self._lock:
            self._count += 1

    def remove(self) -> None:
        """Release one pin; never goes below zero."""
        with self._lock:
            self._count = max(0, self._count - 1)

    @property
    def count(self) -> int:
        """Requests pinning the model now."""
        with self._lock:
            return self._count


@contextmanager
def request_scope() -> Iterator[None]:
    """Keep each model the request actually uses loaded until the request ends.

    A slot joins the scope on its first call inside it, so overlapping requests only
    pin the models they run; a model nobody calls still idles out.
    """
    used: Set["IdleModel"] = set()
    token = _request_slots.set(used)
    try:
        yield
    finally:
        _request_slots.reset(token)
        for slot in used:
            slot.release_hold()


def release_gpu_caches() -> None:
    """Return cached, unreferenced allocator blocks to the driver (torch and paddle).

    Best effort: a CUDA error here is logged, never raised, because the caller has already
    dropped the model and an unload must not fail after the swap.
    """
    torch = sys.modules.get("torch")
    paddle = sys.modules.get("paddle")
    try:
        if torch is not None and torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        log.warning("torch.cuda.empty_cache failed; the model is unloaded anyway", exc_info=True)
    try:
        if paddle is not None and paddle.device.is_compiled_with_cuda():
            paddle.device.cuda.empty_cache()
    except Exception:
        log.warning("paddle empty_cache failed; the model is unloaded anyway", exc_info=True)


class IdleModel:
    """Lazily loaded, idle-evicted, call-serialised model proxy.

    Plain attributes (YOLO `.names`) and callables both load the model if needed;
    calls run under the lock.
    """

    def __init__(
        self,
        name: str,
        factory: Callable[[], Any],
        idle_s: Optional[float],
        release: Callable[[], None] = release_gpu_caches,
        clock: Callable[[], float] = time.monotonic,
        admit: Optional[Callable[[str], AbstractContextManager[None]]] = None,
    ) -> None:
        """Create an empty slot; nothing loads until first use.

        Args:
            name: label for logs and /health.
            factory: builds the model; called under the lock.
            idle_s: seconds unused before unload; None keeps it loaded forever.
            release: called after a model is dropped, to return allocator caches.
            clock: monotonic time source (tests pass a fake).
            admit: wraps each load (GPU lock + free-memory check, see
                utils/gpu_admission.py); None loads without a gate (CPU).

        Raises:
            ValueError: idle_s is zero or negative (None means never).
        """
        self.name = name
        self._factory = factory
        if idle_s is not None and idle_s <= 0:
            raise ValueError(f"idle_s must be positive or None (never), got {idle_s}")
        self._idle_s = idle_s
        self._release = release
        self._clock = clock
        self._admit = admit or (lambda _name: nullcontext())
        self._lock = threading.RLock()
        self._model: Optional[Any] = None
        self._last_used = clock()
        self.loads = 0
        self.unloads = 0
        self._stop = threading.Event()
        self._holds = _HoldCounter()
        self._reaper: Optional[threading.Thread] = None
        if self._idle_s is not None:
            self._reaper = threading.Thread(
                target=self._reap_loop, name=f"idle-{name}", daemon=True
            )
            self._reaper.start()

    @property
    def loaded(self) -> bool:
        """Whether the model is resident now.

        Returns:
            True when loaded.
        """
        return self._model is not None

    @property
    def holds(self) -> int:
        """Requests currently pinning the model."""
        return self._holds.count

    def _get(self) -> Any:
        """Return the model, loading it if needed. Caller holds the lock.

        Returns:
            The model instance.
        """
        scope = _request_slots.get()
        if scope is not None and self not in scope:
            self.hold()
            scope.add(self)
        if self._model is None:
            t0 = time.monotonic()
            with calling(), self._admit(self.name):
                model = self._factory()
            self._model = model
            self.loads += 1
            log.info(
                "model %s loaded in %.1f s (load #%d)",
                self.name,
                time.monotonic() - t0,
                self.loads,
            )
        self._last_used = self._clock()
        return self._model

    def warm(self) -> None:
        """Load now (startup preload)."""
        with self._lock:
            self._get()

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        """Call the model under the lock.

        Args:
            *args: positional arguments for the model.
            **kwargs: keyword arguments for the model.

        Returns:
            Whatever the model returns.
        """
        with self._lock, calling():
            try:
                return self._get()(*args, **kwargs)
            finally:
                self._last_used = self._clock()

    def __getattr__(self, name: str) -> Any:
        """Forward attribute access; methods run under the lock against the live model.

        Args:
            name: attribute name.

        Returns:
            The attribute, or a locked wrapper when it is callable.

        Raises:
            AttributeError: for private names, so copy/pickle probes never load a model.
        """
        if name.startswith("_"):
            raise AttributeError(name)
        with self._lock:
            attr = getattr(self._get(), name)
        if not callable(attr):
            return attr

        def locked(*args: Any, **kwargs: Any) -> Any:
            """Look the method up again under the lock (the model may have reloaded).

            Args:
                *args: positional arguments.
                **kwargs: keyword arguments.

            Returns:
                Whatever the method returns.
            """
            with self._lock, calling():
                try:
                    return getattr(self._get(), name)(*args, **kwargs)
                finally:
                    self._last_used = self._clock()

        return locked

    def hold(self) -> None:
        """Mark a request in flight: the model stays loaded until release_hold.

        A request that runs several models one after another (detector, then OCR)
        must not lose one between its calls. Holding does not load the model.
        """
        self._holds.add()

    def release_hold(self) -> None:
        """End a hold. The idle clock is not reset: a slot the request never called
        stays as idle as it was, so unrelated traffic cannot keep it loaded.
        """
        self._holds.remove()

    def unload_if_idle(self) -> bool:
        """Drop the model when unused for idle_s and nobody holds it.

        Returns:
            True when a model was dropped.
        """
        if self._idle_s is None or not self._lock.acquire(blocking=False):
            return False
        try:
            if (
                self._model is None
                or self._holds.count > 0
                or self._clock() - self._last_used < self._idle_s
            ):
                return False
            self._drop()
            return True
        finally:
            self._lock.release()

    def unload(self) -> None:
        """Drop the model now, waiting for an in-flight call to finish."""
        with self._lock:
            if self._model is not None:
                self._drop()

    def _drop(self) -> None:
        """Release the model. Caller holds the lock."""
        idle = self._clock() - self._last_used
        self._model = None
        self.unloads += 1
        gc.collect()
        self._release()
        log.info("model %s unloaded after %.0f s idle", self.name, idle)

    def close(self) -> None:
        """Stop the reaper and drop the model (used when a slot is replaced)."""
        self._stop.set()
        self.unload()

    def _reap_loop(self) -> None:
        """Check for idleness a few times per idle window."""
        if self._idle_s is None:
            return
        period = min(max(self._idle_s / 4, 0.05), 30.0)
        while not self._stop.wait(period):
            try:
                self.unload_if_idle()
            except Exception:
                log.exception("idle unload of %s failed", self.name)
