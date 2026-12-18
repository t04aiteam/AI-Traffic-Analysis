"""scripts/gpu_residency_probe.py --api-port: the worker-cycle check, with and without host GPU sampling."""

import importlib.util
import json
import pathlib
import subprocess
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]


def _probe_module():
    """Load the probe script as a module.

    Returns:
        The module.
    """
    sys.path.insert(0, str(ROOT))
    spec = importlib.util.spec_from_file_location("gpu_probe", ROOT / "scripts" / "gpu_residency_probe.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class _Resp:
    def __init__(self, data):
        self.data = data

    def raise_for_status(self):
        return self

    def json(self):
        return self.data


class _FakeApi:
    """API whose worker starts on each predict and exits on the next /health."""

    def __init__(self, *a, **k):
        self.worker = None
        self.next_pid = 200

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def get(self, path):
        state = {"api_pid": 100, "worker_pid": self.worker, "model_idle_unload_s": 0,
                 "models_resident": {"plate": self.worker is not None}}
        self.worker = None
        return _Resp(state)

    def post(self, path, files):
        self.next_pid += 1
        self.worker = self.next_pid
        return _Resp({"results": [{"plate": "30A12345"}]})


@pytest.fixture
def probe(monkeypatch):
    """Probe module with httpx.Client faked and nvidia-smi returning no container PIDs.

    Args:
        monkeypatch: pytest monkeypatch.

    Returns:
        The probe module.
    """
    mod = _probe_module()
    import httpx

    monkeypatch.setattr(httpx, "Client", _FakeApi)
    monkeypatch.setattr(mod.time, "sleep", lambda s: None)
    smi = subprocess.CompletedProcess([], 0, stdout="999, 1500\n", stderr="")
    monkeypatch.setattr(mod.subprocess, "run", lambda *a, **k: smi)
    return mod


def test_in_container_probe_fails_when_gpu_pids_are_hidden(probe, tmp_path):
    """nvidia-smi shows host PIDs only: without --gpu-from-host the PID check fails.

    Args:
        probe: probe module with fakes.
        tmp_path: pytest temp dir.
    """
    out = tmp_path / "r.json"
    assert probe.probe_api(7862, str(out)) == 1
    assert "GPU PID not visible" in json.loads(out.read_text())["error"]


def test_gpu_from_host_checks_the_worker_cycle_only(probe, tmp_path):
    """--gpu-from-host: two worker cycles under one API pid pass; GPU MiB is left to the host.

    Args:
        probe: probe module with fakes.
        tmp_path: pytest temp dir.
    """
    out = tmp_path / "r.json"
    assert probe.probe_api(7862, str(out), gpu_from_host=True) == 0
    report = json.loads(out.read_text())
    assert report["verified"] is True
    assert [s["stage"] for s in report["samples"]] == ["active 1", "idle 1", "active 2", "idle 2"]
    assert all("gpu_mib_by_pid" not in s for s in report["samples"])
