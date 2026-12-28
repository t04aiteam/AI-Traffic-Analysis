"""Every model slot the service can create has its own GPU memory need.

`deepsort_reid` shipped without one (98da916) and asked for the 1000 MiB default.
Failure modes covered:
1. A slot for some OCR engine, tracker or SR engine is missing from the need table.
2. Code adds a slot under a new name: building it stops, on a CPU box too.
3. DeepSORT's ReID need is the measured one, not a guess.
"""

import types
from pathlib import Path
from unittest import mock

import pytest

from tracking.tracker_kind import TrackerKind
from utils import gpu_admission, sr
from utils.traffic_analysis import TrafficAnalysisService


def _svc(tmp_path: Path, **kw: object) -> TrafficAnalysisService:
    """Build the service without loading a model.

    Args:
        tmp_path: folder for the empty ReID checkpoint.
        **kw: extra opts.

    Returns:
        The service.
    """
    ckpt = tmp_path / "ckpt.t7"
    ckpt.touch()
    opts = {
        "vehicle_weight": "v.pt",
        "plate_weight": "p.pt",
        "dsort_weight": str(ckpt),
        "device": "cuda:0",
        "preload": False,
        **kw,
    }
    with mock.patch("torch.cuda.is_available", return_value=True):
        return TrafficAnalysisService(types.SimpleNamespace(**opts))


@pytest.mark.parametrize("sr_engine", ["none", *sorted(sr._REGISTRY)])
@pytest.mark.parametrize("tracker", list(TrackerKind))
@pytest.mark.parametrize("ocr_engine", ["paddle", "ppv6", "fpo", "none"])
def test_every_slot_has_an_explicit_need(
    tmp_path: Path, ocr_engine: str, tracker: TrackerKind, sr_engine: str
) -> None:
    svc = _svc(tmp_path, ocr_engine=ocr_engine, tracker=tracker, sr_engine=sr_engine)
    slots = set(svc.model_slots())
    assert {"vehicle_detector", "plate_detector"} < slots
    assert slots <= set(gpu_admission.NEED_MIB)


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_a_slot_without_a_need_cannot_be_built(tmp_path: Path, device: str) -> None:
    svc = _svc(tmp_path, device=device)
    with pytest.raises(ValueError, match="brand_new_model.*NEED_MIB"):
        svc._slot("brand_new_model", object)


def test_reid_need_is_measured() -> None:
    assert "deepsort_reid" in gpu_admission.MEASURED_OVER_CONTEXT_MIB
