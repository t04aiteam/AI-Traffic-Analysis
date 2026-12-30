"""Where fast-plate-ocr really runs: CUDA when it can, and a visible report when it cannot.

ONNX Runtime falls back to the CPU with only a Python warning when its CUDA provider is
missing or fails to load. Failure modes covered:
1. CUDA requested, session on CPU: served anyway, one warning in the log, /health says so.
2. CUDA requested and used: /health names the GPU and reports no fallback.
3. FPO_DEVICE=cpu or a CPU server: CPU by choice, not a fallback, and no GPU admission.
4. A misspelt FPO_DEVICE stops startup.
5. The idle worker's parent process passes both fields on, also after the worker exits.
6. An install gets exactly one onnxruntime build: GPU on Linux x86_64, CPU elsewhere.
"""

import asyncio
import json
import logging
import re
import subprocess
import sys
import tomllib
import types
from collections.abc import Iterator
from pathlib import Path
from unittest import mock

import numpy as np
import pytest
from fastapi.testclient import TestClient
from packaging.requirements import Requirement

from utils.idle_worker import IdleWorker
from utils.traffic_analysis import TrafficAnalysisService

ROOT = Path(__file__).resolve().parents[1]
CPU = "CPUExecutionProvider"
CUDA = "CUDAExecutionProvider"
CROP = np.zeros((32, 96, 3), np.uint8)


class _Ort:
    """Fake fast-plate-ocr whose session ends up on the providers this machine has."""

    def __init__(self) -> None:
        self.available = [CUDA, CPU]
        self.asked: list = []

    def recognizer(self, _model: str, **kw: object) -> types.SimpleNamespace:
        """Stand-in for LicensePlateRecognizer.

        Args:
            _model: hub model name.
            **kw: `device` or `providers`, as the service passes them.

        Returns:
            A recognizer with a session that knows its providers.
        """
        self.asked.append(kw)
        wanted = [p if isinstance(p, str) else p[0] for p in kw.get("providers", [CPU])]
        got = [p for p in self.available if p in wanted or p == CPU]
        return types.SimpleNamespace(
            run=lambda img, return_confidence: [],
            model=types.SimpleNamespace(get_providers=lambda: got),
        )


@pytest.fixture()
def ort() -> Iterator[_Ort]:
    """Patch fast-plate-ocr in, on a machine where torch sees a GPU.

    Yields:
        The fake.
    """
    fake = _Ort()
    module = types.SimpleNamespace(LicensePlateRecognizer=fake.recognizer)
    with (
        mock.patch.dict(sys.modules, {"fast_plate_ocr": module}),
        mock.patch("torch.cuda.is_available", return_value=True),
        mock.patch("utils.gpu_admission.free_mib", return_value=None),
    ):
        yield fake


def _svc(tmp_path: Path, **kw: object) -> TrafficAnalysisService:
    """Build the service without loading a model.

    Args:
        tmp_path: folder for a private GPU lock.
        **kw: extra opts.

    Returns:
        The service.
    """
    opts = {"vehicle_weight": "v.pt", "plate_weight": "p.pt", "device": "cuda:1",
            "ocr_engine": "none", "preload": False, **kw}
    with mock.patch.dict("os.environ", {"GPU_LOCK_PATH": str(tmp_path / "gpu.lock")}):
        return TrafficAnalysisService(types.SimpleNamespace(**opts))


def test_cuda_session_is_reported_on_its_gpu(ort: _Ort, tmp_path: Path) -> None:
    svc = _svc(tmp_path)
    assert svc.fpo_device is None
    svc._ocr_plates_fpo(CROP)
    assert (svc.fpo_device, svc.fpo_cpu_fallback) == ("cuda:1", False)


def test_silent_cpu_fallback_is_logged_and_still_serves(
    ort: _Ort, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    ort.available = [CPU]
    svc = _svc(tmp_path)
    with caplog.at_level(logging.WARNING):
        assert svc._ocr_plates_fpo(CROP) == ("", 0.0)
    assert (svc.fpo_device, svc.fpo_cpu_fallback) == ("cpu", True)
    lines = [r.getMessage() for r in caplog.records if "fast-plate-ocr" in r.getMessage()]
    assert len(lines) == 1 and "cuda:1" in lines[0] and "CPU" in lines[0]


@pytest.mark.parametrize("opts", [{"fpo_device": "cpu"}, {"device": "cpu"}])
def test_cpu_by_choice_is_not_a_fallback(
    ort: _Ort, tmp_path: Path, caplog: pytest.LogCaptureFixture, opts: dict
) -> None:
    svc = _svc(tmp_path, **opts)
    svc._ocr_plates_fpo(CROP)
    assert ort.asked == [{"device": "cpu"}]
    assert (svc.fpo_device, svc.fpo_cpu_fallback) == ("cpu", False)
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]
    assert not (tmp_path / "gpu.lock").exists()


def test_unknown_fpo_device_stops_startup(ort: _Ort, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="FPO_DEVICE"):
        _svc(tmp_path, fpo_device="gpu")


def test_health_reports_the_fallback(ort: _Ort, tmp_path: Path) -> None:
    ort.available = [CPU]
    sys.modules.pop("main", None)
    env = {"ALPR_DEVICE": "cuda:0", "MODEL_PRELOAD": "false", "MODEL_IDLE_WORKER": "0",
           "OCR_ENGINE": "fpo", "GPU_LOCK_PATH": str(tmp_path / "gpu.lock")}
    with mock.patch.dict("os.environ", env):
        import main

        client = TestClient(main.app)
        before = client.get("/health").json()
        main.traffic_service.read_primary_ocr(CROP)
        after = client.get("/health").json()
    sys.modules.pop("main", None)
    assert (before["fpo_device"], before["fpo_cpu_fallback"]) == (None, False)
    assert (after["device"], after["fpo_device"], after["fpo_cpu_fallback"]) == (
        "cuda:0", "cpu", True,
    )


def test_idle_worker_parent_passes_the_fields_on() -> None:
    worker = IdleWorker(60)
    worker.last_health = {"device": "cuda:0", "models_resident": {"dual_fpo": True},
                          "fpo_device": "cpu", "fpo_cpu_fallback": True}
    body = json.loads(asyncio.run(worker.health("auto", "sort")).body)
    assert body["models_resident"] == {"dual_fpo": False}
    assert (body["fpo_device"], body["fpo_cpu_fallback"]) == ("cpu", True)


def _requirements(name: str) -> list[Requirement]:
    """Dependency lines of one install path.

    Args:
        name: file name under the repo root.

    Returns:
        Parsed requirements.
    """
    text = (ROOT / name).read_text()
    lines = (
        tomllib.loads(text)["project"]["dependencies"]
        if name.endswith(".toml")
        else [ln for ln in text.splitlines() if ln.strip() and not ln.startswith("#")]
    )
    return [Requirement(ln) for ln in lines]


@pytest.mark.parametrize("name", ["pyproject.toml", "requirements.txt", "webapp/requirements.txt"])
@pytest.mark.parametrize(
    ("system", "machine", "build"),
    [("linux", "x86_64", "onnxruntime-gpu"), ("linux", "aarch64", "onnxruntime"),
     ("darwin", "arm64", "onnxruntime")],
)
def test_each_platform_gets_one_onnxruntime(
    name: str, system: str, machine: str, build: str
) -> None:
    env = {"sys_platform": system, "platform_machine": machine}
    reqs = [r for r in _requirements(name) if r.marker is None or r.marker.evaluate(env)]
    assert [r.name for r in reqs if r.name.startswith("onnxruntime")] == [build]
    # ton-ocr depends on onnxruntime-gpu on every platform, and no code imports it.
    assert "ton-ocr" not in {r.name for r in reqs}


def test_lock_gives_each_platform_one_onnxruntime() -> None:
    lock = tomllib.loads((ROOT / "uv.lock").read_text())
    app = next(p for p in lock["package"] if p["name"] == "ai-traffic-analysis")
    deps = [d for d in app["dependencies"] if d["name"].startswith("onnxruntime")]
    others = {
        p["name"]
        for p in lock["package"]
        for d in p.get("dependencies", [])
        if p is not app and re.match("onnxruntime", d["name"])
    }
    assert others == set()
    for system, machine, build in [("linux", "x86_64", "onnxruntime-gpu"),
                                   ("darwin", "arm64", "onnxruntime")]:
        env = {"sys_platform": system, "platform_machine": machine, "python_full_version": "3.12.3"}
        got = [d for d in deps if Requirement(f"x; {d['marker']}").marker.evaluate(env)]
        assert [(d["name"], d["version"]) for d in got] == [(build, "1.27.0")]


def test_torch_is_loaded_before_onnx_runtime() -> None:
    """ONNX Runtime 1.27 for CUDA 13 finds the CUDA libraries only in a process that torch loaded them into."""
    order = subprocess.run(
        [sys.executable, "-c", "import sys, utils.traffic_analysis; m = list(sys.modules); print(m.index('torch') < m.index('onnxruntime'))"],
        cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True, check=True,
    )
    assert order.stdout.split()[-1] == "True"
