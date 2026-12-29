"""Every model slot the service can create has its own GPU memory need.

`deepsort_reid` shipped without one (98da916) and asked for the 1000 MiB default.
Failure modes covered:
1. A slot for some OCR engine, tracker or SR engine is missing from the need table.
2. Code adds a slot under a new name: building it stops, on a CPU box too.
3. DeepSORT's ReID need is the measured one, not a guess.
4. A slot asks for less than it was measured to use (vehicle_detector: 150 asked, 166 used).
"""

import json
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


REID_TABLE_CROPS = 30


def test_no_slot_asks_for_less_than_it_measured() -> None:
    """Each need covers the recorded RTX 3090 peak over the CUDA context."""
    path = Path(__file__).parents[1] / "evals/gpu_residency/box222_rtx3090_reid_fpo.json"
    runs = json.loads(path.read_text())
    context = max(
        r["peak"] for r in runs["need_one_slot_per_process"] if r["case"] == "ctx"
    )
    used: dict[str, int] = {}
    for key in (k for k in runs if k.startswith("need_")):
        for r in runs[key]:
            if r["case"] != "ctx" and r["count"] <= REID_TABLE_CROPS:
                used[r["case"]] = max(used.get(r["case"], 0), r["peak"] - context)
    assert "vehicle_detector" in used
    asked = gpu_admission.NEED_MIB
    short = {s: (asked[s], u) for s, u in used.items() if asked[s] < u}
    assert not short, f"slot: (asked, used) {short}"
