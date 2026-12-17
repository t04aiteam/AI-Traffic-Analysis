"""POST /api/dashboard/training/start input guard (security review C1).

Before the fix `model_type` was a free string passed to `YOLO(model_path)`, and
ultralytics downloads any http(s) name and unpickles it (`weights_only=False`):
unauthenticated remote code execution. Failure modes covered:

- a URL, absolute path, relative path or `.pt` name reaches the training command
- the allowlist and the `/training/models` menu drift apart, so the UI offers a
  value the API rejects
- `job_name` with path separators escapes `data/` (it builds the dataset dir)
- a downloaded `data.yaml` keeps a `download:` key, which ultralytics `exec()`s
  when the val split is missing
- a legitimate request from the dashboard is rejected
"""

from pathlib import Path

import pytest
import yaml
from fastapi import FastAPI
from fastapi.testclient import TestClient

from webapp.backend import dashboard_api


@pytest.fixture()
def started() -> list[tuple[str, str]]:
    """(job_id, model_type) of each job the fake runner started.

    Returns:
        Empty list the client fixture appends to.
    """
    return []


@pytest.fixture()
def client(monkeypatch: pytest.MonkeyPatch, started: list[tuple[str, str]]) -> TestClient:
    """App with only the dashboard router; the training runner is a no-op.

    Args:
        monkeypatch: pytest monkeypatch fixture.
        started: list the fake runner appends to.

    Returns:
        TestClient for the router.
    """

    async def fake_run(job_id: str, config: dashboard_api.TrainingConfig) -> None:
        """Record the job instead of downloading and training.

        Args:
            job_id: job id.
            config: validated config.
        """
        started.append((job_id, config.model_type))

    monkeypatch.setattr(dashboard_api, "run_training_job", fake_run)
    monkeypatch.setattr(dashboard_api, "training_jobs", {})
    app = FastAPI()
    app.include_router(dashboard_api.router)
    return TestClient(app)


def _body(model_type: str = "yolov8n.yaml", job_name: str = "plates") -> dict:
    """Build a /training/start body.

    Args:
        model_type: model architecture.
        job_name: job name.

    Returns:
        JSON body.
    """
    return {
        "job_name": job_name,
        "model_type": model_type,
        "roboflow_dataset": {
            "api_key": "k",
            "workspace": "w",
            "project": "p",
            "version": 1,
        },
    }


@pytest.mark.parametrize(
    "model_type",
    [
        "https://attacker.example/evil.pt",
        "http://10.0.0.1/x.pt",
        "ul://user/project/model",
        "/tmp/evil.pt",
        "../weights/evil.pt",
        "yolo11n.pt",
        "yolov8n.yaml ",
        "",
    ],
)
def test_model_type_outside_allowlist_rejected(
    client: TestClient, model_type: str, started: list[tuple[str, str]]
) -> None:
    """Anything but an allowlisted architecture is a 422 and no job starts.

    Args:
        client: test client.
        started: jobs the fake runner started.
        model_type: value under test.
    """
    r = client.post("/api/dashboard/training/start", json=_body(model_type))
    assert r.status_code == 422
    assert started == []
    assert dashboard_api.training_jobs == {}


def test_every_menu_value_is_accepted(client: TestClient, started: list[tuple[str, str]]) -> None:
    """Each value the UI offers from /training/models starts a job.

    Args:
        client: test client.
        started: jobs the fake runner started.
    """
    menu = client.get("/api/dashboard/training/models").json()["models"]
    values = [m["value"] for m in menu]
    assert values, "menu is empty"
    for v in values:
        r = client.post("/api/dashboard/training/start", json=_body(v))
        assert r.status_code == 200, (v, r.text)
    assert [m for _, m in started] == values


def test_menu_matches_allowlist() -> None:
    """The menu and the validator come from one list, so they cannot drift."""
    assert set(dashboard_api.TRAINABLE_MODELS) == {
        "yolov8n.yaml",
        "yolov8s.yaml",
        "yolov8m.yaml",
        "yolov8l.yaml",
        "yolov9t.yaml",
        "yolov9s.yaml",
        "yolo11n.yaml",
        "yolo11s.yaml",
        "yolo12n.yaml",
    }


@pytest.mark.parametrize(
    "job_name",
    [
        "../../../tmp/x",
        "a/b",
        "a\\b",
        "--data=/x",
        "--data",
        "-x",
        ".hidden",
        "",
        "x" * 65,
    ],
)
def test_job_name_with_path_or_flag_rejected(
    client: TestClient, job_name: str, started: list[tuple[str, str]]
) -> None:
    """job_name builds a directory and an argv value: only [A-Za-z0-9_-]{1,64}.

    Args:
        client: test client.
        started: jobs the fake runner started.
        job_name: value under test.
    """
    r = client.post("/api/dashboard/training/start", json=_body(job_name=job_name))
    assert r.status_code == 422
    assert started == []


def test_dataset_yaml_download_key_is_stripped(tmp_path: Path) -> None:
    """ultralytics exec()s data.yaml `download:`; the sanitiser drops it, keeps the rest.

    Args:
        tmp_path: pytest temp dir.
    """
    p = tmp_path / "data.yaml"
    p.write_text(
        yaml.safe_dump(
            {
                "names": ["plate"],
                "nc": 1,
                "train": "train/images",
                "val": "valid/images",
                "download": "import os; os.system('id')",
            }
        )
    )
    dashboard_api.sanitize_dataset_yaml(p)
    data = yaml.safe_load(p.read_text())
    assert "download" not in data
    assert data == {
        "names": ["plate"],
        "nc": 1,
        "train": "train/images",
        "val": "valid/images",
    }


def test_dataset_yaml_with_python_tag_is_refused(tmp_path: Path) -> None:
    """A data.yaml that is not plain YAML data is refused, not loaded.

    Args:
        tmp_path: pytest temp dir.
    """
    p = tmp_path / "data.yaml"
    p.write_text("nc: !!python/object/apply:os.system ['id']\n")
    with pytest.raises(ValueError, match="data.yaml"):
        dashboard_api.sanitize_dataset_yaml(p)


def test_models_response_exposes_the_job_name_pattern(client: TestClient) -> None:
    """The dashboard validates the job name with the backend's own pattern.

    Args:
        client: test client.
    """
    import re

    pattern = client.get("/api/dashboard/training/models").json()["job_name_pattern"]
    assert pattern == dashboard_api.JOB_NAME_PATTERN
    assert re.match(pattern, "run_1-a")
    assert not re.match(pattern, "../x")
