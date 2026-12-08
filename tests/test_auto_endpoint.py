"""POST /predict/plates/auto: upload any plate image, get the plate back.

Failure modes covered (models mocked; routing rules live in test_plate_router.py):
1. Close-up read returns the cleaned plate, type 'closeup', no bbox.
2. Scene read returns every detected plate with its bbox, type 'scene'.
3. One bad file (undecodable, or a video) must not sink the other files: it gets its
   own error item, results keep upload order.
4. Every file undecodable -> 400, not an empty 200.
5. same_plate=true fuses all crops into one reading; fusion down -> 503.
6. Zips are expanded, members reported by their own names.
"""

import io
import sys
import zipfile
from collections.abc import Iterator
from types import ModuleType
from unittest import mock

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient
from httpx import Response


def _jpg(val: int = 150, h: int = 48, w: int = 96) -> bytes:
    """Encode a flat grey JPEG.

    Args:
        val: grey level.
        h: height in pixels.
        w: width in pixels.

    Returns:
        JPEG bytes.
    """
    ok, buf = cv2.imencode(".jpg", np.full((h, w, 3), val, dtype=np.uint8))
    return buf.tobytes()


def _scene_plate(text: str, conf: float) -> dict:
    """Build one detect_plates_dual_ocr result.

    Args:
        text: OCR text for both engines.
        conf: plate-detector confidence.

    Returns:
        Dict shaped like TrafficAnalysisService.detect_plates_dual_ocr items.
    """
    return {
        "bbox": {"x1": 10, "y1": 20, "x2": 50, "y2": 40},
        "confidence": conf,
        "fpo": {"text": text, "confidence": 0.9},
        "ppocr": {"text": text, "confidence": 0.8},
    }


@pytest.fixture()
def app_main() -> Iterator[ModuleType]:
    """Import main with every model mocked out.

    Yields:
        ModuleType: the imported main module; tests set per-case model behaviour on it.
    """
    sys.modules.pop("main", None)
    from utils.traffic_analysis import TrafficAnalysisService

    with (
        mock.patch("utils.traffic_analysis.YOLO"),
        mock.patch("utils.traffic_analysis.Sort"),
        mock.patch("utils.traffic_analysis.DeepSort"),
        mock.patch.object(
            TrafficAnalysisService, "_init_ocr_engine", lambda self: None
        ),
        mock.patch.object(TrafficAnalysisService, "_init_sr_engine", lambda self: None),
    ):
        import main

        svc = main.traffic_service
        svc._ensure_dual_ocr = lambda: None
        svc.count_vehicles = lambda img: 0
        svc.detect_plates_dual_ocr = lambda img: []
        svc._ocr_plates_fpo = lambda crop: ("51A01234", 0.95)
        svc._ocr_plates_ppocr = lambda crop: ("330mm 51A 165mm 012.34", 0.99)
        with mock.patch(
            "main.fusion_fuse", return_value=np.full((64, 192, 3), 90, np.uint8)
        ):
            yield main
    sys.modules.pop("main", None)


def _post(main: ModuleType, files: list, **params: str) -> Response:
    """POST files to /predict/plates/auto.

    Args:
        main: imported main module.
        files: list of (name, bytes, mime).
        **params: query parameters.

    Returns:
        The httpx Response.
    """
    payload = [("files", f) for f in files]
    return TestClient(main.app).post(
        "/predict/plates/auto", files=payload, params=params
    )


def test_closeup_returns_clean_plate(app_main: ModuleType) -> None:
    """Close-up: cleaned plate, type closeup, no bbox, raw PP-OCR kept.

    Args:
        app_main: main imported with models mocked.
    """
    r = _post(app_main, [("1.1TL.jpg", _jpg(), "image/jpeg")])
    assert r.status_code == 200
    (item,) = r.json()["results"]
    assert item["source"] == "1.1TL.jpg"
    assert item["type"] == "closeup"
    assert item["plate"] == "51A01234"
    assert item["fallback"] is True  # crop read first, whole image answered
    assert item["plates"][0]["bbox"] is None
    assert item["plates"][0]["ppocr"]["text"] == "330mm 51A 165mm 012.34"


def test_scene_returns_every_plate_with_bbox(app_main: ModuleType) -> None:
    """Scene: every plate box returned with bbox; plate is the most confident.

    Args:
        app_main: main imported with models mocked.
    """
    app_main.traffic_service.count_vehicles = lambda img: 2
    app_main.traffic_service.detect_plates_dual_ocr = lambda img: [
        _scene_plate("30A-123.45", 0.7),
        _scene_plate("51G-678.90", 0.9),
    ]
    (item,) = _post(app_main, [("street.jpg", _jpg(), "image/jpeg")]).json()["results"]
    assert item["type"] == "scene"
    assert item["vehicles"] == 2
    assert item["plate"] == "51G67890"
    assert [p["plate"] for p in item["plates"]] == ["30A12345", "51G67890"]
    assert item["plates"][0]["bbox"] == {"x1": 10, "y1": 20, "x2": 50, "y2": 40}
    assert item["plates"][1]["detector_confidence"] == 0.9


def test_bad_files_get_error_items_in_upload_order(app_main: ModuleType) -> None:
    """Bad files get their own error items; results keep upload order.

    Args:
        app_main: main imported with models mocked.
    """
    files = [
        ("a.jpg", _jpg(), "image/jpeg"),
        ("broken.jpg", b"not an image", "image/jpeg"),
        ("clip.mp4", b"\x00" * 64, "video/mp4"),
        ("b.jpg", _jpg(120), "image/jpeg"),
    ]
    results = _post(app_main, files).json()["results"]
    assert [(r["source"], r["type"]) for r in results] == [
        ("a.jpg", "closeup"),
        ("broken.jpg", "error"),
        ("clip.mp4", "error"),
        ("b.jpg", "closeup"),
    ]
    assert "/predict/plates/video" in results[2]["error"]


def test_all_undecodable_is_400(app_main: ModuleType) -> None:
    """Every file undecodable: 400, not an empty 200.

    Args:
        app_main: main imported with models mocked.
    """
    r = _post(app_main, [("x.jpg", b"nope", "image/jpeg")])
    assert r.status_code == 400


def test_same_plate_fuses_into_one_reading(app_main: ModuleType) -> None:
    """same_plate=true fuses all crops into one fused reading.

    Args:
        app_main: main imported with models mocked.
    """
    files = [(f"c{i}.jpg", _jpg(140 + i), "image/jpeg") for i in range(3)]
    with mock.patch(
        "main.fusion_fuse", return_value=np.full((64, 192, 3), 90, np.uint8)
    ) as fuse:
        r = _post(app_main, files, same_plate="true")
    assert fuse.call_count == 1
    (item,) = r.json()["results"]
    assert item["type"] == "fused"
    assert item["frames_used"] == 3
    assert item["source"] == "c0.jpg,c1.jpg,c2.jpg"
    assert item["plate"] == "51A01234"


def test_same_plate_fusion_down_is_503(app_main: ModuleType) -> None:
    """same_plate=true with fusion down: 503.

    Args:
        app_main: main imported with models mocked.
    """
    from utils.fusion_client import FusionUnavailable

    files = [(f"c{i}.jpg", _jpg(), "image/jpeg") for i in range(2)]
    with mock.patch("main.fusion_fuse", side_effect=FusionUnavailable("down")):
        r = _post(app_main, files, same_plate="true")
    assert r.status_code == 503


def test_zip_members_reported_by_name(app_main: ModuleType) -> None:
    """Zip members are reported by their path inside the zip.

    Args:
        app_main: main imported with models mocked.
    """
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("p/one.jpg", _jpg())
        zf.writestr("p/two.jpg", _jpg(100))
    r = _post(app_main, [("batch.zip", buf.getvalue(), "application/zip")])
    assert [x["source"] for x in r.json()["results"]] == ["p/one.jpg", "p/two.jpg"]


def test_no_files_is_rejected(app_main: ModuleType) -> None:
    """No files: 400 or 422.

    Args:
        app_main: main imported with models mocked.
    """
    r = TestClient(app_main.app).post("/predict/plates/auto")
    assert r.status_code in (400, 422)


def test_videos_in_zip_are_never_decoded(app_main: ModuleType) -> None:
    """Regression: a video inside a zip (or with an unknown extension) was decoded into
    up to 9000 frames before being rejected, enough to OOM the 8 GB prod container.

    Args:
        app_main: main imported with models mocked.
    """
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("p/one.jpg", _jpg())
        zf.writestr("p/clip.mp4", b"\x00" * 64)
        zf.writestr("p/clip.3gp", b"\x00" * 64)
    with mock.patch("main._read_video_frames", side_effect=AssertionError("decoded")) as rv:
        r = _post(app_main, [("batch.zip", buf.getvalue(), "application/zip"), ("x.ts", b"\x00" * 64, "video/mp2t")])
    assert rv.call_count == 0
    assert [(x["source"], x["type"]) for x in r.json()["results"]] == [
        ("p/one.jpg", "closeup"),
        ("p/clip.mp4", "error"),
        ("p/clip.3gp", "error"),
        ("x.ts", "error"),
    ]
    assert "/predict/plates/video" in r.json()["results"][1]["error"]


def test_same_plate_keeps_error_items(app_main: ModuleType) -> None:
    """Regression: with same_plate=true, undecodable files and videos vanished from the response.

    Args:
        app_main: main imported with models mocked.
    """
    files = [
        ("c0.jpg", _jpg(140), "image/jpeg"),
        ("c1.jpg", _jpg(141), "image/jpeg"),
        ("broken.jpg", b"nope", "image/jpeg"),
        ("x.mp4", b"\x00" * 64, "video/mp4"),
    ]
    results = _post(app_main, files, same_plate="true").json()["results"]
    assert [(x["source"], x["type"]) for x in results] == [
        ("c0.jpg,c1.jpg", "fused"),
        ("broken.jpg", "error"),
        ("x.mp4", "error"),
    ]
