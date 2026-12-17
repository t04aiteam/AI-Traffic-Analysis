"""H6: the Roboflow API key must never come back out of the training dashboard API.

Before the fix `/training/start` stored `config.model_dump()`, key included, and
`GET /training/jobs` and `/training/jobs/{id}` returned it to anyone. Failure
modes covered:

- the key is in the stored job config, so the list or detail endpoint returns it
- the key is masked so well that the training runner no longer gets it
- a download error quotes the key (Roboflow puts it in the request URL), and the
  job's message, error or traceback returns it
"""

import asyncio
import json
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from webapp.backend import dashboard_api

KEY = "rf_SECRET_9f8e7d6c"


def _body() -> dict:
    """Build a /training/start body carrying KEY.

    Returns:
        JSON body.
    """
    return {
        "job_name": "plates",
        "model_type": "yolov8n.yaml",
        "roboflow_dataset": {
            "api_key": KEY,
            "workspace": "w",
            "project": "p",
            "version": 1,
        },
    }


@pytest.fixture()
def keys_seen() -> list[str]:
    """Keys the fake runner received, in call order.

    Returns:
        Empty list the client fixture appends to.
    """
    return []


@pytest.fixture()
def client(monkeypatch: pytest.MonkeyPatch, keys_seen: list[str]) -> TestClient:
    """App with only the dashboard router; the runner records the key it got.

    Args:
        monkeypatch: pytest monkeypatch fixture.
        keys_seen: list the fake runner appends to.

    Returns:
        TestClient for the router.
    """

    async def fake_run(job_id: str, config: dashboard_api.TrainingConfig) -> None:
        """Record the key the runner would use.

        Args:
            job_id: job id.
            config: validated config.
        """
        keys_seen.append(config.roboflow_dataset.api_key.get_secret_value())

    monkeypatch.setattr(dashboard_api, "run_training_job", fake_run)
    monkeypatch.setattr(dashboard_api, "training_jobs", {})
    app = FastAPI()
    app.include_router(dashboard_api.router)
    return TestClient(app)


def test_job_list_and_detail_never_return_the_key(client: TestClient) -> None:
    """Neither the list nor the detail endpoint contains the key anywhere.

    Args:
        client: TestClient.
    """
    r = client.post("/api/dashboard/training/start", json=_body())
    assert r.status_code == 200, r.text
    job_id = r.json()["job_id"]
    listing = client.get("/api/dashboard/training/jobs")
    detail = client.get(f"/api/dashboard/training/jobs/{job_id}")
    assert listing.status_code == 200 and detail.status_code == 200
    assert KEY not in listing.text
    assert KEY not in detail.text
    assert detail.json()["config"]["roboflow_dataset"]["workspace"] == "w"


def test_runner_still_gets_the_real_key(client: TestClient, keys_seen: list[str]) -> None:
    """Hiding the key from responses must not hide it from the download.

    Args:
        client: TestClient.
        keys_seen: keys the fake runner received.
    """
    client.post("/api/dashboard/training/start", json=_body())
    assert keys_seen == [KEY]


def test_download_error_quoting_the_key_is_redacted(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """An error message that contains the key is stored with the key removed.

    Args:
        monkeypatch: pytest monkeypatch fixture.
        tmp_path: pytest temp dir, stands in for the repo root.
    """

    def failing_download(dataset: dashboard_api.RoboflowDataset, output_dir: Path) -> None:
        """Fail the way an HTTP error from Roboflow does, URL and key included.

        Args:
            dataset: dataset spec.
            output_dir: target dir.

        Raises:
            RuntimeError: always.
        """
        key = dataset.api_key.get_secret_value()
        raise RuntimeError(f"401 for https://api.roboflow.com/w/p/1?api_key={key}")

    monkeypatch.setattr(dashboard_api, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(
        dashboard_api, "download_roboflow_dataset_sync", failing_download
    )
    monkeypatch.setattr(dashboard_api, "training_jobs", {"j": {}})
    config = dashboard_api.TrainingConfig(**_body())
    asyncio.run(dashboard_api.run_training_job("j", config))
    job = dashboard_api.training_jobs["j"]
    assert job["status"] == "failed"
    stored = json.dumps(job)
    assert "api.roboflow.com" in stored, "the useful part of the error is kept"
    assert KEY not in stored
