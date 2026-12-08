"""Run a shared, non-thread-safe model one inference at a time.

FastAPI runs sync endpoints in a threadpool, and every request shares one YOLO,
PaddleOCR and fast-plate-ocr instance. Ultralytics builds its predictor on first call
and overwrites `predictor.args` on every call, so overlapping calls broke: on a fresh
container 2 of 3 simultaneous /predict/plates/auto requests failed. Inference is
CPU-bound with its own thread pools, so serialising per model costs little throughput
while different models (vehicle detector, plate detector, OCR) still overlap.
"""

import threading
from typing import Any


class Serialized:
    """Proxy that holds one lock around calls to the model and to its methods.

    Plain attributes (YOLO `.names`) pass through unlocked; anything callable,
    the model itself or a bound method like `.predict` / `.run`, runs under the lock.
    """

    def __init__(self, model: Any) -> None:
        """Wrap a model.

        Args:
            model: the shared model instance.
        """
        self._model = model
        self._lock = threading.RLock()

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        """Call the model under the lock.

        Args:
            *args: positional arguments for the model.
            **kwargs: keyword arguments for the model.

        Returns:
            Whatever the model returns.
        """
        with self._lock:
            return self._model(*args, **kwargs)

    def __getattr__(self, name: str) -> Any:
        """Forward attribute access; wrap methods so they run under the lock.

        Args:
            name: attribute name.

        Returns:
            The attribute, or a locked wrapper when it is callable.
        """
        attr = getattr(self._model, name)
        if not callable(attr):
            return attr

        def locked(*args: Any, **kwargs: Any) -> Any:
            """Call the method under the lock.

            Args:
                *args: positional arguments.
                **kwargs: keyword arguments.

            Returns:
                Whatever the method returns.
            """
            with self._lock:
                return attr(*args, **kwargs)

        return locked
