"""A stand-in inference worker for the hang watchdog tests (served by utils.idle_worker).

Routes beat the way model calls do (utils.progress.beat), or stop beating to hang.
"""

import os
import time

from fastapi import FastAPI

from utils.progress import beat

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
    beat()
    return {"pid": os.getpid()}


@app.post("/predict/hang")
def hang(seconds: float = 3600) -> dict:
    """A model call that stops making progress (one beat, then silence).

    Args:
        seconds: how long to stay silent.

    Returns:
        The worker's pid, if it survives.
    """
    beat()
    time.sleep(seconds)
    return {"pid": os.getpid()}


@app.post("/predict/beat")
def beating(seconds: float) -> dict:
    """A long call that keeps making progress.

    Args:
        seconds: how long to run.

    Returns:
        The worker's pid.
    """
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        beat()
        time.sleep(0.1)
    return {"pid": os.getpid()}
