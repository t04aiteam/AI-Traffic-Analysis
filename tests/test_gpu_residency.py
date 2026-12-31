"""Service-level GPU residency: lazy dual OCR, no half-built engines, GPU pinning.

Codex review 2026-12-14 findings:
- dual OCR kept a loaded FPO referenced when PaddleOCR failed to build;
- both dual engines stayed resident for the process lifetime, beside the primary OCR;
- `cuda:1` still put fast-plate-ocr on GPU 0 (device="cuda") and Paddle on its default.
"""

import sys
import types
from typing import Iterator
from unittest import mock

import cv2
import numpy as np
import pytest

from utils.traffic_analysis import TrafficAnalysisService


class _Rec:
    """Records constructor kwargs of the fake OCR libraries."""

    def __init__(self) -> None:
        self.fpo: list = []
        self.paddle: list = []
        self.paddle_fails = 0

    def modules(self) -> dict:
        """Fake paddleocr / fast_plate_ocr modules, and a Paddle that sees two GPUs.

        Returns:
            Module name to fake module, for sys.modules.
        """

        def paddle(**kw: object) -> object:
            """Fake PaddleOCR constructor.

            Args:
                **kw: constructor kwargs.

            Returns:
                A stand-in model.

            Raises:
                RuntimeError: while paddle_fails > 0 (CUDA OOM).
            """
            if self.paddle_fails:
                self.paddle_fails -= 1
                raise RuntimeError("CUDA out of memory")
            self.paddle.append(kw)
            return types.SimpleNamespace(predict=lambda input: [])  # noqa: A006

        def fpo(*a: object, **kw: object) -> object:
            """Fake LicensePlateRecognizer constructor.

            Args:
                *a: positional args.
                **kw: constructor kwargs.

            Returns:
                A stand-in model.
            """
            self.fpo.append(kw)
            session = types.SimpleNamespace(
                get_providers=lambda: ["CUDAExecutionProvider", "CPUExecutionProvider"]
            )
            return types.SimpleNamespace(
                run=lambda img, return_confidence: [], model=session
            )

        cuda = types.SimpleNamespace(device_count=lambda: 2, empty_cache=lambda: None)
        device = types.SimpleNamespace(is_compiled_with_cuda=lambda: True, cuda=cuda)
        return {
            "paddle": types.SimpleNamespace(device=device),
            "paddleocr": types.SimpleNamespace(PaddleOCR=paddle),
            "fast_plate_ocr": types.SimpleNamespace(LicensePlateRecognizer=fpo),
        }


@pytest.fixture()
def rec() -> Iterator[_Rec]:
    """Patch the OCR libraries and YOLO.

    Yields:
        _Rec: the recorder.
    """
    r = _Rec()
    with (
        mock.patch.dict(sys.modules, r.modules()),
        mock.patch.dict(
            TrafficAnalysisService._load_yolo.__globals__,
            {"YOLO": mock.MagicMock(), "Sort": mock.MagicMock()},
        ),
        mock.patch("torch.cuda.is_available", return_value=True),
    ):
        yield r


def _svc(
    engine: str = "fpo", device: str = "cuda:1", **kw: object
) -> TrafficAnalysisService:
    """Build the service with fakes.

    Args:
        engine: OCR_ENGINE.
        device: ALPR_DEVICE.
        **kw: extra opts.

    Returns:
        The service.
    """
    opts = types.SimpleNamespace(
        vehicle_weight="v.pt",
        plate_weight="p.pt",
        device=device,
        ocr_engine=engine,
        sr_engine="none",
        **{"preload": False, "model_idle_s": None, **kw},
    )
    return TrafficAnalysisService(opts)


def test_nothing_loads_without_preload(rec):
    svc = _svc()
    assert not any(s.loaded for s in svc.model_slots().values())
    assert rec.fpo == [] and rec.paddle == []


def test_preload_loads_primary_only_not_dual(rec):
    svc = _svc(preload=True)
    res = {n: s.loaded for n, s in svc.model_slots().items()}
    assert res == {
        "vehicle_detector": True,
        "plate_detector": True,
        "ocr_fpo": True,
        "dual_ppocr": False,
    }


def test_dual_fpo_reuses_primary_fpo_slot(rec):
    svc = _svc(engine="fpo")
    assert svc._dual_fpo is svc.ocr
    svc = _svc(engine="ppv6")
    assert svc._dual_ppocr is svc.ocr


def test_failed_ppocr_load_leaves_nothing_half_built(rec):
    svc = _svc(engine="paddle")
    rec.paddle_fails = 1
    svc._ocr_plates_fpo(_crop())
    with pytest.raises(RuntimeError):
        svc._ocr_plates_ppocr(_crop())
    assert svc._dual_fpo.loaded and not svc._dual_ppocr.loaded
    svc._ocr_plates_ppocr(_crop())
    assert svc._dual_ppocr.loads == 1 and len(rec.paddle) == 1


def test_cuda_index_reaches_every_backend(rec):
    svc = _svc(engine="ppv6", device="cuda:1")
    svc._ocr_plates_fpo(_crop())
    svc._ocr_plates_ppocr(_crop())
    assert rec.fpo[0]["providers"] == [("CUDAExecutionProvider", {"device_id": 1})]
    assert rec.paddle[0]["device"] == "gpu:1"


def test_cpu_device(rec):
    svc = _svc(engine="ppv6", device="cpu")
    svc._ocr_plates_fpo(_crop())
    svc._ocr_plates_ppocr(_crop())
    assert rec.fpo[0] == {"device": "cpu"} and rec.paddle[0]["device"] == "cpu"


def test_unload_models_drops_everything(rec):
    svc = _svc(preload=True)
    svc.unload_models()
    assert not any(s.loaded for s in svc.model_slots().values())


def test_set_vehicle_weight_closes_old_slot(rec):
    svc = _svc(preload=True)
    old = svc.vehicle_detector
    svc.set_vehicle_weight("v2.pt")
    assert not old.loaded and svc.vehicle_detector.loaded


def test_health_reports_residency():
    sys.modules.pop("main", None)
    r = _Rec()
    with (
        mock.patch.dict(sys.modules, r.modules()),
        mock.patch("utils.traffic_analysis.YOLO"),
        mock.patch.dict(
            "os.environ",
            {
                "MODEL_IDLE_UNLOAD_S": "600",
                "MODEL_PRELOAD": "false",
                "OCR_ENGINE": "fpo",
            },
        ),
    ):
        import main
        from fastapi.testclient import TestClient

        body = TestClient(main.app).get("/health").json()
    sys.modules.pop("main", None)
    assert body["model_idle_unload_s"] == 600
    assert body["models_resident"] == {
        "vehicle_detector": False,
        "plate_detector": False,
        "ocr_fpo": False,
        "dual_ppocr": False,
    }


def _crop() -> "np.ndarray":
    """A small BGR crop.

    Returns:
        ndarray.
    """
    return np.zeros((32, 96, 3), np.uint8)


def test_failed_weight_swap_keeps_working_detector(rec):
    svc = _svc(preload=True)
    old = svc.vehicle_detector
    yolo = TrafficAnalysisService._load_yolo.__globals__["YOLO"]
    yolo.side_effect = lambda path, task: (_ for _ in ()).throw(
        FileNotFoundError(path)
    )
    with pytest.raises(FileNotFoundError):
        svc.set_vehicle_weight("missing.pt")
    assert svc.vehicle_detector is old and old.loaded
    assert svc.opts.vehicle_weight == "v.pt"


def test_swap_failing_gpu_placement_keeps_working_detector(rec):
    svc = _svc(preload=True)
    old = svc.vehicle_detector
    yolo = TrafficAnalysisService._load_yolo.__globals__["YOLO"]
    yolo.return_value.to.side_effect = RuntimeError("CUDA out of memory")
    with pytest.raises(RuntimeError):
        svc.set_vehicle_weight("v2.pt")
    assert svc.vehicle_detector is old and old.loaded
    assert svc.opts.vehicle_weight == "v.pt"


def test_only_model_endpoints_hold_models():
    sys.modules.pop("main", None)
    r = _Rec()
    with (
        mock.patch.dict(sys.modules, r.modules()),
        mock.patch("utils.traffic_analysis.YOLO"),
        mock.patch.dict(
            "os.environ",
            {"MODEL_IDLE_UNLOAD_S": "60", "MODEL_PRELOAD": "false", "OCR_ENGINE": "fpo"},
        ),
    ):
        import main
        from fastapi.testclient import TestClient

        seen = []
        slots = list(main.traffic_service.model_slots().values())
        svc = main.traffic_service
        snap = lambda *a, **k: seen.append([s.holds for s in slots]) or []  # noqa: E731

        def uses_plate_detector(img: np.ndarray) -> list:
            """Run one model, then record holds (like the real endpoint mid-request).

            Args:
                img: decoded upload.

            Returns:
                No plates.
            """
            svc.plate_detector(img)
            return snap()

        svc.reset = snap
        svc.detect_plates_dual_ocr = uses_plate_detector
        client = TestClient(main.app)
        assert client.post("/reset").status_code == 200
        png = cv2.imencode(".png", np.zeros((64, 64, 3), np.uint8))[1].tobytes()
        r = client.post(
            "/predict/plates/batch", files={"files": ("a.png", png, "image/png")}
        )
        assert r.status_code == 200, r.text
        client.get("/health")
        after = [s.holds for s in slots]
    sys.modules.pop("main", None)
    names = [s.name for s in slots]
    only_plate = [int(n == "plate_detector") for n in names]
    assert seen == [[0] * len(slots), only_plate]
    assert after == [0] * len(slots)
