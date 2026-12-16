"""A stand-in inference worker for the hang watchdog tests (served by utils.idle_worker).

Routes run model calls the way utils.idle_model does (utils.progress.calling), then
beat, stop beating to hang, or do slow work outside any model call.
"""

import os
import time

from fastapi import FastAPI

from utils.progress import beat, calling

app = FastAPI()


@app.get("/config")
def config() -> dict:
    """Answer the supervisor's startup probe.

    Returns:
        A CPU config.
    """
    return {"device": "cpu"}


@app.get("/health")
def health() -> dict:
    """Answer health polls.

    Returns:
        No resident models.
    """
    return {"models_resident": {}}


@app.post("/predict/pid")
def pid() -> dict:
    """One model call.

    Returns:
        The worker's pid.
    """
    with calling():
        pass
    return {"pid": os.getpid()}


@app.post("/predict/hang")
def hang(seconds: float = 3600) -> dict:
    """A model call that stops making progress.

    Args:
        seconds: how long to stay silent.

    Returns:
        The worker's pid, if it survives.
    """
    with calling():
        time.sleep(seconds)
    return {"pid": os.getpid()}


@app.post("/predict/beat")
def beating(seconds: float) -> dict:
    """A long model call that keeps making progress.

    Args:
        seconds: how long to run.

    Returns:
        The worker's pid.
    """
    end = time.monotonic() + seconds
    with calling():
        while time.monotonic() < end:
            beat()
            time.sleep(0.1)
    return {"pid": os.getpid()}


@app.post("/predict/slow-io")
def slow_io(seconds: float) -> dict:
    """Slow work outside any model call, like decoding a large upload.

    Args:
        seconds: how long it takes.

    Returns:
        The worker's pid.
    """
    with calling():
        pass
    time.sleep(seconds)
    return {"pid": os.getpid()}
