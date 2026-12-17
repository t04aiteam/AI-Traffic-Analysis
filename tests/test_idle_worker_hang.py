"""Hang watchdog of the idle inference worker (utils/idle_worker.py).

Failure modes covered:
1. A call that stops making progress: the worker is killed and reaped, the caller gets
   a 503 with Retry-After, and the next request runs on a new worker.
2. A long call that keeps beating is never mistaken for a hang.
3. GPU_WORKER_TIMEOUT_SECONDS=0 never kills.
4. Idle time before a request does not count: a worker that sat unused for longer than
   the timeout is not killed by the next short call (the clock starts with the call).
5. Slow work outside a model call (uploads, decoding) is never taken for a hang.
"""

import os
import time
from typing import Optional
from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from utils.idle_worker import IdleWorker, WorkerRoutes


def _client(hang_s: Optional[float]) -> Iterator[TestClient]:
    """Serve tests/_hang_app.py behind a supervisor.

    Args:
        hang_s: watchdog timeout.

    Yields:
        TestClient: a client of the public app.
    """
    # Another installed package may own the name `tests`: import the app by its own name.
    os.environ["PYTHONPATH"] = os.pathsep.join(
        [str(Path(__file__).parent), os.environ.get("PYTHONPATH", "")]
    )
    worker = IdleWorker(30, hang_s=hang_s, app="_hang_app:app")
    outer = FastAPI(lifespan=worker.lifespan)
    outer.add_middleware(WorkerRoutes, worker=worker)
    with TestClient(outer) as client:
        yield client


@pytest.fixture()
def watched() -> Iterator[TestClient]:
    """Supervisor with a 1 s hang timeout.

    Yields:
        TestClient: a client of the public app.
    """
    yield from _client(1.0)


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def test_hung_call_kills_worker_and_next_call_gets_a_new_one(
    watched: TestClient,
) -> None:
    first = watched.post("/predict/pid").json()["pid"]

    t0 = time.monotonic()
    hung = watched.post("/predict/hang")
    assert hung.status_code == 503
    assert hung.headers["retry-after"] == "30"
    assert time.monotonic() - t0 < 6
    assert not _alive(first)

    assert watched.post("/predict/pid").json()["pid"] != first


def test_long_call_that_keeps_beating_survives(watched: TestClient) -> None:
    first = watched.post("/predict/pid").json()["pid"]
    response = watched.post("/predict/beat", params={"seconds": 3})
    assert response.status_code == 200
    assert response.json()["pid"] == first


def test_idle_time_before_a_call_does_not_count(watched: TestClient) -> None:
    first = watched.post("/predict/pid").json()["pid"]
    time.sleep(2.5)
    response = watched.post("/predict/hang", params={"seconds": 0.5})
    assert response.status_code == 200
    assert response.json()["pid"] == first


def test_zero_timeout_never_kills() -> None:
    for client in _client(None):
        response = client.post("/predict/hang", params={"seconds": 2.5})
        assert response.status_code == 200


def test_slow_work_outside_a_model_call_is_not_a_hang(watched: TestClient) -> None:
    first = watched.post("/predict/pid").json()["pid"]
    response = watched.post("/predict/slow-io", params={"seconds": 2.5})
    assert response.status_code == 200
    assert response.json()["pid"] == first
