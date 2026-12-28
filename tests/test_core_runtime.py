"""Core runtime contracts: explicit "never" settings, named layouts, lifespan preload.

Covers `optional_seconds`, `IdleModel` idle validation, the beat file record, the GPU
need table (effective thresholds pinned), the shared OCR confidence helpers, the
benchmark artifact behind PPOCR_DET_CAP, and main.py's startup preload, OpenAPI text,
video writer release and upload expansion helpers.
"""

import json
import mmap
import pathlib
import sys
from collections.abc import Iterator
from types import ModuleType
from unittest import mock

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from utils import gpu_admission, progress
from utils.idle_model import IdleModel, optional_seconds
from utils.traffic_analysis import (
    PPOCR_DET_CAP,
    PPOCR_DET_LONG_SIDE_PX,
    fpo_text_and_confidence,
    ppocr_text_and_confidence,
)

ROOT = pathlib.Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(
    ("raw", "expected"),
    [(None, None), ("", None), ("  ", None), ("0", None), (0, None), ("-5", None),
     ("60", 60.0), (2.5, 2.5)],
)
def test_optional_seconds_spells_never_as_none(raw, expected) -> None:
    assert optional_seconds(raw) == expected


@pytest.mark.parametrize("bad", [0, 0.0, -1])
def test_idle_model_rejects_non_positive_idle(bad) -> None:
    with pytest.raises(ValueError):
        IdleModel("t", lambda: object(), bad)


def test_beat_round_trips_named_fields() -> None:
    shared = mmap.mmap(-1, progress.BEAT.size)
    progress.BEAT.pack_into(shared, 0, *progress.Beat(12.5, 3))
    beat = progress.read(shared)
    assert beat.last_monotonic == 12.5 and beat.calls_running == 3
    assert progress.read(mmap.mmap(-1, progress.BEAT.size)) == (0.0, 0)


def test_need_table_keeps_the_shipped_thresholds() -> None:
    assert dict(gpu_admission.NEED_MIB) == {
        "context": 300,
        "vehicle_detector": 150,
        "plate_detector": 200,
        "ocr_ppv6": 650,
        "ocr_paddle": 650,
        "dual_ppocr": 650,
        "ocr_fpo": 300,
        "dual_fpo": 300,
        "deepsort_reid": 300,
        "sr_realesrgan": 1000,
        "sr_lcofl": 1000,
        "sr_bicubic": 0,
    }
    gate = gpu_admission.GpuAdmission("0", "/nonexistent", gpu_admission.NEED_MIB, 1)
    assert gate.need("deepsort_reid") == 300 + 300
    assert gate.need("sr_bicubic") == 0


def test_ppocr_confidence_is_mean_of_scores() -> None:
    result = [{"rec_texts": ["51A", "123"], "rec_scores": [0.5, 1.0]}]
    assert ppocr_text_and_confidence(result) == ("51A 123", 0.75)
    assert ppocr_text_and_confidence([]) == ("", 0.0)
    assert ppocr_text_and_confidence([{"rec_texts": ["x"]}]) == ("x", 0.0)


def test_fpo_confidence_uses_probs_of_the_text_only() -> None:
    pred = mock.Mock(plate="AB", char_probs=np.array([0.5, 1.0, 0.0]))
    assert fpo_text_and_confidence([pred]) == ("AB", 0.75)
    assert fpo_text_and_confidence([]) == ("", 0.0)
    assert fpo_text_and_confidence([mock.Mock(plate="AB", char_probs=None)]) == ("AB", 0.0)


def test_shipped_det_cap_is_backed_by_the_benchmark_artifact() -> None:
    summary = json.loads((ROOT / "evals/plates_auto/time_det_cap.json").read_text())
    assert summary["shipped_cap_px"] == PPOCR_DET_LONG_SIDE_PX
    assert PPOCR_DET_CAP["text_det_limit_side_len"] == PPOCR_DET_LONG_SIDE_PX
    caps = summary["caps"]
    shipped = caps[str(PPOCR_DET_LONG_SIDE_PX)]
    assert shipped["wrong"] == []
    assert all(shipped["exact"] >= c["exact"] for c in caps.values())


@pytest.fixture()
def app_main() -> Iterator[ModuleType]:
    """Import main with models mocked and MODEL_PRELOAD on.

    Yields:
        The imported main module.
    """
    sys.modules.pop("main", None)
    from utils.traffic_analysis import TrafficAnalysisService

    with (
        mock.patch("utils.traffic_analysis.YOLO"),
        mock.patch("utils.traffic_analysis.Sort"),
        mock.patch("utils.traffic_analysis.DeepSort"),
        mock.patch.object(TrafficAnalysisService, "_init_ocr_engine", lambda self: None),
        mock.patch.object(TrafficAnalysisService, "_init_sr_engine", lambda self: None),
        mock.patch.dict("os.environ", {"MODEL_PRELOAD": "true", "MODEL_IDLE_UNLOAD_S": "0"}),
        mock.patch.object(TrafficAnalysisService, "preload_models") as preload,
    ):
        import main

        main.preload_mock = preload
        yield main
    sys.modules.pop("main", None)


def test_import_loads_no_models_and_startup_does(app_main: ModuleType) -> None:
    assert app_main.MODEL_IDLE_S is None
    app_main.preload_mock.assert_not_called()
    with TestClient(app_main.app):
        app_main.preload_mock.assert_called_once()


def test_openapi_says_what_false_residency_means(app_main: ModuleType) -> None:
    schema = app_main.app.openapi()["components"]["schemas"]["HealthResponse"]
    text = schema["properties"]["models_resident"]["description"]
    assert "False means" in text and "not loaded yet" in text


def test_reset_without_worker_resets_the_service(app_main: ModuleType) -> None:
    app_main.traffic_service.reset = mock.MagicMock()
    assert TestClient(app_main.app).post("/reset").json()["status"] == "success"
    app_main.traffic_service.reset.assert_called_once()


def test_video_writer_released_once_and_output_read(app_main: ModuleType) -> None:
    writer = mock.MagicMock()
    app_main.traffic_service.detect_vehicles_only = lambda f: f
    frames = iter([np.zeros((8, 8, 3), np.uint8)] * 3)
    with mock.patch.object(cv2, "VideoWriter", return_value=writer):
        app_main._annotate_video(frames, 1)
    writer.release.assert_called_once()


def test_video_writer_released_when_annotation_fails(app_main: ModuleType) -> None:
    writer = mock.MagicMock()
    app_main.traffic_service.detect_vehicles_only = mock.Mock(side_effect=RuntimeError)
    with mock.patch.object(cv2, "VideoWriter", return_value=writer):
        with pytest.raises(RuntimeError):
            app_main._annotate_video(iter([np.zeros((8, 8, 3), np.uint8)]), 1)
    writer.release.assert_called_once()


def test_expand_one_images_only_messages(app_main: ModuleType) -> None:
    png = cv2.imencode(".png", np.zeros((4, 4, 3), np.uint8))[1].tobytes()
    expand = lambda name, raw: list(app_main._expand_one(name, raw, images_only=True))  # noqa: E731
    assert expand("a.png", png)[0][1] == "image"
    assert expand("a.png", b"junk") == [("a.png", "error", "could not decode image")]
    assert expand("a.mp4", png) == [("a.mp4", "error", app_main._VIDEO_NOT_HERE)]
    assert expand("a.txt", b"junk")[0][2].startswith("not an image")


def test_expand_one_skips_undecodable_image_extension(app_main: ModuleType) -> None:
    assert list(app_main._expand_one("a.png", b"junk")) == []
