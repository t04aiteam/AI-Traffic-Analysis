"""Fusion resource limits (security review H3).

mf-lpr2 output is (H*scale, W*scale) and its peak memory grows ~0.85 GB per output
megapixel, CPU time with the frame count. Before these limits one request with
`scale=5000` OOM-killed the 8 GB prod container. Failure modes covered:

- scale 0, negative or above MAX_SCALE reaches the engine
- a large crop at a legal scale still blows past the output pixel budget (mflpr2)
- eott, which ignores scale, is wrongly rejected by the mflpr2 pixel budget
- an unbounded number of crops reaches the engine (/fuse has no window)
- endpoints turn a rejected input into 500 instead of 4xx
- endpoints call fusion at all for an out-of-range scale
"""

import contextlib
import sys
from collections.abc import Iterator
from unittest import mock

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from utils import fusion_client
from utils.fusion_client import (
    MAX_FUSED_PIXELS,
    MAX_FUSION_FRAMES,
    MAX_SCALE,
    FusionInputError,
    FusionUnavailable,
    fuse,
)


def _crop(h: int = 32, w: int = 96) -> np.ndarray:
    """Build a flat BGR crop.

    Args:
        h: height.
        w: width.

    Returns:
        h x w x 3 uint8 array.
    """
    return np.full((h, w, 3), 120, dtype=np.uint8)


@pytest.fixture()
def engines(monkeypatch: pytest.MonkeyPatch) -> list:
    """Replace both engines with recorders that return a small image.

    Args:
        monkeypatch: pytest monkeypatch fixture.

    Returns:
        List of (engine, n_crops, scale) calls.
    """
    calls: list = []
    for name in ("mflpr2", "eott"):

        def fake(crops: list, scale: int, _name: str = name) -> np.ndarray:
            """Record the call.

            Args:
                crops: crops passed by fuse.
                scale: scale passed by fuse.
                _name: engine name bound at definition.

            Returns:
                A small image.
            """
            calls.append((_name, len(crops), scale))
            return np.zeros((8, 8, 3), np.uint8)

        monkeypatch.setitem(fusion_client._ENGINES, name, fake)
    return calls


@pytest.mark.parametrize("scale", [0, -1, MAX_SCALE + 1, 5000])
def test_out_of_range_scale_never_reaches_engine(engines: list, scale: int) -> None:
    """Scale outside 1..MAX_SCALE raises FusionInputError before any engine runs.

    Args:
        engines: recorded engine calls.
        scale: scale under test.
    """
    with pytest.raises(FusionInputError, match="scale"):
        fuse([_crop(), _crop()], engine="mflpr2", scale=scale)
    assert engines == []


def test_mflpr2_output_pixel_budget(engines: list) -> None:
    """A crop whose scaled output exceeds MAX_FUSED_PIXELS is rejected for mflpr2.

    Args:
        engines: recorded engine calls.
    """
    side = int((MAX_FUSED_PIXELS / MAX_SCALE**2) ** 0.5) + 2
    with pytest.raises(FusionInputError, match="pixels"):
        fuse([_crop(side, side), _crop()], engine="mflpr2", scale=MAX_SCALE)
    assert engines == []


def test_mflpr2_scale_one_large_crop_rejected(engines: list) -> None:
    """The budget also covers scale=1 with an oversized crop (memory is per output pixel).

    Args:
        engines: recorded engine calls.
    """
    side = int(MAX_FUSED_PIXELS**0.5) + 2
    with pytest.raises(FusionInputError, match="pixels"):
        fuse([_crop(side, side)], engine="mflpr2", scale=1)
    assert engines == []


def test_eott_ignores_scale_so_no_pixel_budget(engines: list) -> None:
    """eott reconstructs onto a fixed grid; a crop that mflpr2 would refuse still runs.

    Args:
        engines: recorded engine calls.
    """
    side = int((MAX_FUSED_PIXELS / MAX_SCALE**2) ** 0.5) + 2
    fuse([_crop(side, side), _crop(side, side)], engine="eott", scale=MAX_SCALE)
    assert engines == [("eott", 2, MAX_SCALE)]


def test_typical_plate_burst_is_allowed(engines: list) -> None:
    """32 crops of a 100x300 plate at scale 2 (0.12 MP out) pass unchanged.

    Args:
        engines: recorded engine calls.
    """
    fuse([_crop(100, 300)] * 32, engine="mflpr2", scale=2)
    assert engines == [("mflpr2", 32, 2)]


def test_too_many_frames_rejected(engines: list) -> None:
    """More than MAX_FUSION_FRAMES crops is rejected; exactly the cap runs.

    Args:
        engines: recorded engine calls.
    """
    with pytest.raises(FusionInputError, match="frames"):
        fuse([_crop()] * (MAX_FUSION_FRAMES + 1), engine="eott")
    fuse([_crop()] * MAX_FUSION_FRAMES, engine="eott")
    assert engines == [("eott", MAX_FUSION_FRAMES, 1)]


def test_fusion_input_error_is_value_error() -> None:
    """Callers that catch ValueError keep working."""
    assert issubclass(FusionInputError, ValueError)


def _png(h: int = 32, w: int = 96) -> bytes:
    """Encode a flat PNG.

    Args:
        h: height.
        w: width.

    Returns:
        PNG bytes.
    """
    ok, buf = cv2.imencode(".png", np.full((h, w, 3), 130, np.uint8))
    return buf.tobytes()


@pytest.fixture()
def api() -> Iterator[tuple]:
    """Import main with models mocked; yield (client, mocked fusion_fuse).

    Yields:
        tuple: (TestClient, MagicMock) pair.
    """
    sys.modules.pop("main", None)
    tas = __import__(
        "utils.traffic_analysis", fromlist=["TrafficAnalysisService"]
    ).TrafficAnalysisService
    with (
        mock.patch("utils.traffic_analysis.YOLO"),
        mock.patch("utils.traffic_analysis.Sort"),
        mock.patch("utils.traffic_analysis.DeepSort"),
        mock.patch.object(tas, "_init_ocr_engine", lambda self: None),
        mock.patch.object(tas, "_init_sr_engine", lambda self: None),
    ):
        import main

        main.traffic_service._ocr_plates_fpo = lambda crop: ("51A12345", 0.9)
        main.traffic_service._ocr_plates_ppocr = lambda crop: ("51A12345", 0.9)
        with mock.patch(
            "main.fusion_fuse", return_value=np.zeros((8, 8, 3), np.uint8)
        ) as ff:
            yield TestClient(main.app), ff
    sys.modules.pop("main", None)


def _crops(n: int = 3) -> list:
    """Multipart file list of n PNG crops.

    Args:
        n: number of crops.

    Returns:
        List for TestClient `files=`.
    """
    return [("files", (f"c{i}.png", _png(), "image/png")) for i in range(n)]


@pytest.mark.parametrize("path", ["/fuse", "/predict/plates/multiframe"])
@pytest.mark.parametrize("scale", [0, MAX_SCALE + 1, 5000])
def test_endpoints_reject_bad_scale_with_422(api: tuple, path: str, scale: int) -> None:
    """Out-of-range scale is a 422 and fusion is never called.

    Args:
        api: (client, fusion mock).
        path: endpoint path.
        scale: scale under test.
    """
    client, ff = api
    r = client.post(f"{path}?engine=mflpr2&scale={scale}", files=_crops())
    assert r.status_code == 422
    ff.assert_not_called()


@pytest.mark.parametrize("scale", [0, MAX_SCALE + 1])
def test_video_endpoint_rejects_bad_scale_with_422(api: tuple, scale: int) -> None:
    """/predict/plates/video validates scale before decoding the upload.

    Args:
        api: (client, fusion mock).
        scale: scale under test.
    """
    client, ff = api
    r = client.post(
        f"/predict/plates/video?scale={scale}",
        files={"file": ("v.mp4", b"not a video", "video/mp4")},
    )
    assert r.status_code == 422
    ff.assert_not_called()


@pytest.mark.parametrize("max_frames", [0, MAX_FUSION_FRAMES + 1])
def test_multiframe_rejects_bad_max_frames(api: tuple, max_frames: int) -> None:
    """max_frames outside 1..MAX_FUSION_FRAMES is a 422 (0 used to 500).

    Args:
        api: (client, fusion mock).
        max_frames: value under test.
    """
    client, ff = api
    r = client.post(
        f"/predict/plates/multiframe?max_frames={max_frames}", files=_crops()
    )
    assert r.status_code == 422
    ff.assert_not_called()


@pytest.mark.parametrize("path", ["/fuse", "/predict/plates/multiframe"])
def test_fusion_input_error_maps_to_400(api: tuple, path: str) -> None:
    """A FusionInputError from the guard is a client error (400), not a 500.

    Args:
        api: (client, fusion mock).
        path: endpoint path.
    """
    client, ff = api
    ff.side_effect = FusionInputError("output 9000000 pixels exceeds budget")
    r = client.post(f"{path}?scale=2", files=_crops())
    assert r.status_code == 400
    assert "pixels" in r.json()["detail"]


@pytest.mark.parametrize("path", ["/fuse", "/predict/plates/multiframe"])
def test_missing_fusion_engine_maps_to_503(api: tuple, path: str) -> None:
    """A server without the fusion engines answers 503 on every fusion endpoint, not 500.

    Args:
        api: (client, fusion mock).
        path: endpoint path.
    """
    client, ff = api
    ff.side_effect = FusionUnavailable("fusion engine mflpr2 is not installed")
    r = client.post(f"{path}?scale=2", files=_crops())
    assert r.status_code == 503
    assert "not installed" in r.json()["detail"]


def test_legal_scale_still_works(api: tuple) -> None:
    """scale=2 (the documented example) is passed through to fusion.

    Args:
        api: (client, fusion mock).
    """
    client, ff = api
    r = client.post("/fuse?engine=mflpr2&scale=2", files=_crops())
    assert r.status_code == 200
    assert ff.call_args.kwargs["scale"] == 2


@pytest.fixture()
def api_real_fusion() -> Iterator[TestClient]:
    """Import main with detection/OCR models mocked but the real fusion engines.

    Yields:
        TestClient: client for main.app.
    """
    pytest.importorskip("fusion_svc.adapters.mflpr2_adapter", reason="fusion engines not installed")
    sys.modules.pop("main", None)
    tas = __import__(
        "utils.traffic_analysis", fromlist=["TrafficAnalysisService"]
    ).TrafficAnalysisService
    with (
        mock.patch("utils.traffic_analysis.YOLO"),
        mock.patch("utils.traffic_analysis.Sort"),
        mock.patch("utils.traffic_analysis.DeepSort"),
        mock.patch.object(tas, "_init_ocr_engine", lambda self: None),
        mock.patch.object(tas, "_init_sr_engine", lambda self: None),
    ):
        import main

        yield TestClient(main.app)
    sys.modules.pop("main", None)


def test_e2e_fuse_real_mflpr2_limits(api_real_fusion: TestClient) -> None:
    """Real mf-lpr2 behind /fuse: legal scale works, the attack inputs fail fast.

    Args:
        api_real_fusion: client with real fusion engines.
    """
    import time

    client = api_real_fusion
    ok = client.post("/fuse?engine=mflpr2&scale=4", files=_crops(3))
    assert ok.status_code == 200
    img = cv2.imdecode(np.frombuffer(ok.content, np.uint8), cv2.IMREAD_COLOR)
    assert img.shape == (32 * 4, 96 * 4, 3)

    t = time.perf_counter()
    r = client.post("/fuse?engine=mflpr2&scale=5000", files=_crops(2))
    assert r.status_code == 422

    big = [("files", (f"b{i}.png", _png(600, 600), "image/png")) for i in range(2)]
    r = client.post("/fuse?engine=mflpr2&scale=2", files=big)
    assert r.status_code == 400
    assert "pixels" in r.json()["detail"]

    many = _crops(MAX_FUSION_FRAMES + 1)
    r = client.post("/fuse?engine=eott", files=many)
    assert r.status_code == 400
    assert time.perf_counter() - t < 5, "rejections must not run the engine"


def test_same_plate_downscales_large_frames_to_budget(api: tuple) -> None:
    """same_plate takes any images: full-HD frames are shrunk to fit, not refused.

    Args:
        api: (client, fusion mock).
    """
    client, ff = api
    files = [("files", (f"f{i}.png", _png(1080, 1920), "image/png")) for i in range(2)]
    r = client.post("/predict/plates/auto?same_plate=true", files=files)
    assert r.status_code == 200, r.text
    assert r.json()["results"][0]["type"] == "fused"
    crops = ff.call_args.args[0]
    assert all(c.shape[0] * c.shape[1] <= MAX_FUSED_PIXELS for c in crops)
    assert {c.shape for c in crops} == {crops[0].shape}
    h, w = crops[0].shape[:2]
    assert abs(w / h - 1920 / 1080) < 0.01, "aspect ratio kept"


def test_video_track_over_limit_is_error_item_not_400(api: tuple) -> None:
    """One track breaking a fusion limit must not discard the other tracks' plates.

    Args:
        api: (client, fusion mock).
    """
    import main

    client, ff = api
    main._video_reader = lambda src: contextlib.nullcontext(iter([np.zeros((50, 50, 3), np.uint8)] * 8))
    main.traffic_service.collect_plate_bursts = lambda frames, stream, **kw: {
        1: [np.zeros((500, 250, 3), np.uint8)] * 8,
        2: [np.zeros((40, 120, 3), np.uint8)] * 8,
    }
    ok = np.zeros((40, 120, 3), np.uint8)
    ff.side_effect = [FusionInputError("fused output would be 2000000 pixels"), ok]
    r = client.post(
        "/predict/plates/video?scale=4",
        files={"file": ("v.mp4", b"x", "video/mp4")},
    )
    assert r.status_code == 200, r.text
    by_id = {t["track_id"]: t for t in r.json()}
    assert "pixels" in by_id[1]["error"]
    assert by_id[1]["plate"] == ""
    assert by_id[2]["plate"] == "51A12345"
    assert "error" not in by_id[2]
