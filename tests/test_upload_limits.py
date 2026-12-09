"""M1: upload size, decoded size and memory limits on the prod API (main.py).

Failure modes covered, written before the fix:
1. A request body over the cap (Content-Length or chunked) reaches an endpoint.
2. One uploaded file over its per-file cap is read whole into RAM.
3. A small PNG with huge dimensions decodes to gigabytes.
4. A video is decoded whole into a list of frames (9000 1080p frames = 56 GB).
5. /predict/batch keeps every decoded input of a request in memory at once.
6. A zip member with a bad CRC turns the request into a 500.
7. A video with a huge frame size decodes before anything checks it.
"""

import io
import os
import sys
import tempfile
import tracemalloc
import zipfile
from collections.abc import Iterator
from types import ModuleType
from unittest import mock

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

TEST_MAX_IMAGE_PIXELS = 4_000_000  # set in tests/conftest.py

MB = 1024 * 1024


def _png(h: int, w: int) -> bytes:
    """Encode a flat grey PNG; it compresses to a few KB at any size.

    Args:
        h: height.
        w: width.

    Returns:
        PNG bytes.
    """
    ok, buf = cv2.imencode(".png", np.full((h, w, 3), 120, np.uint8))
    assert ok
    return buf.tobytes()


def _mp4(n: int, h: int = 480, w: int = 640) -> bytes:
    """Encode an mp4v video of n flat frames.

    Args:
        n: frame count.
        h: frame height.
        w: frame width.

    Returns:
        mp4 bytes.
    """
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "v.mp4")
        vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), 25, (w, h))
        for i in range(n):
            vw.write(np.full((h, w, 3), i % 255, np.uint8))
        vw.release()
        with open(path, "rb") as fh:
            return fh.read()


@pytest.fixture()
def app_main() -> Iterator[ModuleType]:
    """Import main with every model mocked.

    Yields:
        ModuleType: the imported main module.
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

        main.traffic_service.process_frame = mock.MagicMock()
        main.traffic_service.vehicles = {}
        yield main
    sys.modules.pop("main", None)


@pytest.fixture()
def client(app_main: ModuleType) -> TestClient:
    """TestClient over the mocked app.

    Args:
        app_main: main imported with models mocked.

    Returns:
        TestClient.
    """
    return TestClient(app_main.app)


# 1. request body cap -------------------------------------------------------


def test_body_over_cap_with_content_length_is_413(
    app_main: ModuleType, client: TestClient
) -> None:
    """A declared body over the cap is refused before the endpoint runs.

    Args:
        app_main: main module.
        client: TestClient.
    """
    app_main._MAX_REQUEST_BYTES = 10_000
    r = client.post("/predict/frame", files={"file": ("f.png", b"\x00" * 20_000)})
    assert r.status_code == 413, r.text
    app_main.traffic_service.process_frame.assert_not_called()


def test_chunked_body_over_cap_is_413(app_main: ModuleType, client: TestClient) -> None:
    """A body sent without Content-Length is counted while it streams in.

    Args:
        app_main: main module.
        client: TestClient.
    """
    app_main._MAX_REQUEST_BYTES = 10_000
    boundary = "b0undary"
    body = (
        (
            f'--{boundary}\r\nContent-Disposition: form-data; name="file"; '
            f'filename="f.png"\r\nContent-Type: image/png\r\n\r\n'
        ).encode()
        + b"\x00" * 30_000
        + f"\r\n--{boundary}--\r\n".encode()
    )

    def chunks() -> Iterator[bytes]:
        """Stream the body in 4 KB chunks.

        Yields:
            bytes: body chunks.
        """
        for i in range(0, len(body), 4096):
            yield body[i : i + 4096]

    r = client.post(
        "/predict/frame",
        content=chunks(),
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
    )
    assert r.status_code == 413, r.text
    app_main.traffic_service.process_frame.assert_not_called()


def test_body_under_cap_passes(client: TestClient) -> None:
    """A normal frame still works.

    Args:
        client: TestClient.
    """
    r = client.post("/predict/frame", files={"file": ("f.png", _png(48, 64))})
    assert r.status_code == 200, r.text


# 2. per-file caps ---------------------------------------------------------


def test_image_file_over_cap_is_413(app_main: ModuleType, client: TestClient) -> None:
    """/predict/frame refuses an image file over the per-image cap.

    Args:
        app_main: main module.
        client: TestClient.
    """
    app_main._MAX_IMAGE_UPLOAD_BYTES = 1000
    r = client.post(
        "/predict/frame", files={"file": ("f.png", _png(400, 400) + b"\x00" * 2000)}
    )
    assert r.status_code == 413, r.text
    assert "f.png" in r.json()["detail"]


def test_video_file_over_cap_is_413(app_main: ModuleType, client: TestClient) -> None:
    """/predict/plates/video refuses a file over the per-file cap.

    Args:
        app_main: main module.
        client: TestClient.
    """
    app_main._MAX_FILE_UPLOAD_BYTES = 1000
    r = client.post(
        "/predict/plates/video",
        files={"file": ("v.mp4", _mp4(3, 64, 64) + b"\x00" * 2000)},
    )
    assert r.status_code == 413, r.text


# 3. decoded pixel cap -----------------------------------------------------


def test_pixel_cap_comes_from_opencv_env(app_main: ModuleType) -> None:
    """main reports the cap OpenCV enforces, not a second copy of it.

    Args:
        app_main: main module.
    """
    assert app_main.MAX_IMAGE_PIXELS == TEST_MAX_IMAGE_PIXELS


def test_huge_dimension_png_is_413_on_frame(client: TestClient) -> None:
    """A few-KB PNG over the pixel cap is refused, not decoded.

    Args:
        client: TestClient.
    """
    raw = _png(2100, 2100)
    assert len(raw) < 100_000
    r = client.post("/predict/frame", files={"file": ("big.png", raw)})
    assert r.status_code == 413, r.text
    assert "MP" in r.json()["detail"]


def test_huge_dimension_png_is_error_item_on_auto(
    app_main: ModuleType, client: TestClient
) -> None:
    """On /predict/plates/auto an oversized image is one error item; the rest is read.

    Args:
        app_main: main module.
        client: TestClient.
    """
    with mock.patch.object(
        app_main, "_auto_one", return_value={"source": "ok.png", "type": "closeup"}
    ):
        r = client.post(
            "/predict/plates/auto",
            files=[
                ("files", ("big.png", _png(2100, 2100))),
                ("files", ("ok.png", _png(40, 120))),
            ],
        )
    assert r.status_code == 200, r.text
    big, ok = r.json()["results"]
    assert big["type"] == "error" and "MP" in big["error"]
    assert ok["type"] == "closeup"


def test_huge_dimension_crop_is_413_on_fuse(client: TestClient) -> None:
    """A fusion crop over the pixel cap is refused.

    Args:
        client: TestClient.
    """
    r = client.post(
        "/fuse",
        files=[
            ("files", ("a.png", _png(2100, 2100))),
            ("files", ("b.png", _png(40, 120))),
        ],
    )
    assert r.status_code == 413, r.text


@pytest.mark.parametrize("path", ["/fuse", "/predict/plates/multiframe"])
def test_burst_decoded_total_is_capped(
    app_main: ModuleType, client: TestClient, path: str
) -> None:
    """Many under-cap images cannot add up to an unbounded decoded burst.

    Args:
        app_main: main module.
        client: TestClient.
        path: burst endpoint.
    """
    app_main._MAX_BURST_DECODED_BYTES = 3 * 1000 * 1000 * 3 - 1  # under 3 x 1 MP
    with mock.patch.object(app_main, "fusion_fuse") as ff:
        r = client.post(
            path, files=[("files", (f"{i}.png", _png(1000, 1000))) for i in range(3)]
        )
    assert r.status_code == 413, r.text
    ff.assert_not_called()


# 4/7. video decoding ------------------------------------------------------


def test_video_frames_are_streamed_not_listed(
    app_main: ModuleType, client: TestClient
) -> None:
    """184 MB of decoded frames pass through with a small peak.

    Args:
        app_main: main module.
        client: TestClient.
    """
    seen = []

    def consume(frames: Iterator[np.ndarray], min_frames: int, max_frames: int) -> dict:
        """Iterate the frames like collect_plate_bursts does.

        Args:
            frames: frame iterable.
            min_frames: unused.
            max_frames: unused.

        Returns:
            no bursts.
        """
        for f in frames:
            seen.append(f.shape)
        return {}

    app_main.traffic_service.collect_plate_bursts = consume
    raw = _mp4(200)
    tracemalloc.start()
    try:
        r = client.post("/predict/plates/video", files={"file": ("v.mp4", raw)})
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert r.status_code == 200, r.text
    assert len(seen) == 200
    assert peak < 40 * MB, f"peak {peak / MB:.0f} MB: frames were held in memory"


def test_video_over_pixel_cap_is_413(app_main: ModuleType, client: TestClient) -> None:
    """A video whose frames exceed the pixel cap is refused before decoding.

    Args:
        app_main: main module.
        client: TestClient.
    """
    app_main.MAX_IMAGE_PIXELS = 64 * 64 - 1
    app_main.traffic_service.collect_plate_bursts = mock.MagicMock(return_value={})
    r = client.post("/predict/plates/video", files={"file": ("v.mp4", _mp4(3, 64, 64))})
    assert r.status_code == 413, r.text
    app_main.traffic_service.collect_plate_bursts.assert_not_called()


def test_undecodable_video_is_400(client: TestClient) -> None:
    """Garbage bytes are still a 400.

    Args:
        client: TestClient.
    """
    r = client.post("/predict/plates/video", files={"file": ("v.mp4", b"\x00" * 64)})
    assert r.status_code == 400, r.text


# 5. batch streams inputs --------------------------------------------------


def test_batch_processes_inputs_one_at_a_time(
    app_main: ModuleType, client: TestClient
) -> None:
    """20 images of 2.9 MB decoded each never sit in memory together.

    Args:
        app_main: main module.
        client: TestClient.
    """
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for i in range(20):
            zf.writestr(f"img{i}.png", _png(1000, 1000))
    app_main._detections_image = lambda img: []
    tracemalloc.start()
    try:
        r = client.post(
            "/predict/batch?format=json", files={"files": ("set.zip", buf.getvalue())}
        )
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert r.status_code == 200, r.text
    assert len(r.json()["results"]) == 20
    assert peak < 25 * MB, f"peak {peak / MB:.0f} MB: inputs were listed"


def test_batch_video_in_zip_is_tracked(
    app_main: ModuleType, client: TestClient
) -> None:
    """A video inside a zip still yields a tracks result with its frame count.

    Args:
        app_main: main module.
        client: TestClient.
    """
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("clip.mp4", _mp4(10, 64, 64))
    r = client.post(
        "/predict/batch?format=json&frame_stride=3",
        files={"files": ("set.zip", buf.getvalue())},
    )
    assert r.status_code == 200, r.text
    (res,) = r.json()["results"]
    assert res["kind"] == "video" and res["n_frames"] == 10
    assert app_main.traffic_service.process_frame.call_count == 4  # frames 0,3,6,9


# 6. corrupt zip member ----------------------------------------------------


def _bad_crc_zip() -> bytes:
    """Zip with one good PNG and one member whose data no longer matches its CRC.

    Returns:
        zip bytes.
    """
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_STORED) as zf:
        zf.writestr("good.png", _png(40, 120))
        zf.writestr("bad.png", b"A" * 64)
    raw = bytearray(buf.getvalue())
    raw[raw.index(b"A" * 64)] = ord("B")
    return bytes(raw)


def test_batch_bad_crc_member_is_skipped_not_500(
    app_main: ModuleType, client: TestClient
) -> None:
    """A corrupt member is skipped; the good one is still processed.

    Args:
        app_main: main module.
        client: TestClient.
    """
    app_main._detections_image = lambda img: []
    r = client.post(
        "/predict/batch?format=json", files={"files": ("s.zip", _bad_crc_zip())}
    )
    assert r.status_code == 200, r.text
    assert [x["source"] for x in r.json()["results"]] == ["good.png"]


def test_auto_bad_crc_member_is_error_item(
    app_main: ModuleType, client: TestClient
) -> None:
    """On /predict/plates/auto a corrupt member is an error item.

    Args:
        app_main: main module.
        client: TestClient.
    """
    with mock.patch.object(
        app_main, "_auto_one", return_value={"source": "good.png", "type": "closeup"}
    ):
        r = client.post(
            "/predict/plates/auto", files={"files": ("s.zip", _bad_crc_zip())}
        )
    assert r.status_code == 200, r.text
    types = {x["source"]: x["type"] for x in r.json()["results"]}
    assert types == {"good.png": "closeup", "bad.png": "error"}
