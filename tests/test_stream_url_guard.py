"""H4: the webapp stream endpoints open only camera presets or rtsp(s) URLs.

Before the fix `/api/video`, `/api/alpr_stream` and `/api/webrtc/offer` passed any
`url` to `cv2.VideoCapture`, so FFmpeg would open server files (`/etc/...`,
`file:`), pseudo-protocols (`concat:`, `subfile:`), HLS playlists and internal
http services, then stream what it read back as JPEG frames. `/api/cameras` also
handed every visitor the preset RTSP URLs with their passwords. Failure modes
covered:

- a local path, file:, concat:, subfile:, http(s) or hostless URL reaches FFmpeg
- the guard sits inside the streaming generator, so a 200 starts before it runs
- a preset label no longer opens its camera
- a plain rtsp:// URL is refused
- /api/cameras returns preset URLs
- the WebRTC offer skips the guard
"""

import json
import sys
from collections.abc import Iterator
from pathlib import Path
from types import ModuleType
from unittest import mock

import pytest
from fastapi.testclient import TestClient

PRESET_URL = "rtsp://admin:hunter2@10.0.0.5:554/Streaming/Channels/101"


@pytest.fixture()
def webapp(tmp_path: Path) -> Iterator[tuple[ModuleType, mock.MagicMock]]:
    """Import the webapp with the ALPR service and VideoCapture mocked.

    Args:
        tmp_path: pytest temp dir for the camera preset file.

    Yields:
        tuple[ModuleType, mock.MagicMock]: the module and the VideoCapture mock.
    """
    sys.modules.pop("webapp.backend.main", None)
    with mock.patch("utils.traffic_analysis.TrafficAnalysisService"):
        import webapp.backend.main as wm
    presets = tmp_path / "rtsp_url.json"
    presets.write_text(json.dumps({"Gate 1": PRESET_URL}))
    cap = mock.MagicMock()
    cap.read.return_value = (False, None)
    cap.isOpened.return_value = True
    with (
        mock.patch.object(wm, "CAMERA_CONFIG_PATH", presets),
        mock.patch.object(wm.cv2, "VideoCapture", return_value=cap) as vc,
    ):
        yield wm, vc
    sys.modules.pop("webapp.backend.main", None)


BAD_URLS = [
    "/etc/passwd",
    "file:///etc/passwd",
    "concat:/a.mp4|/b.mp4",
    "subfile:,start,0,end,0,:/etc/passwd",
    "http://169.254.169.254/latest/meta-data/",
    "https://internal.example/playlist.m3u8",
    "rtsp://",
    "RTSP://cam/x",
    "rtsp:///no-host",
    "rtsp://cam/x\nfile:/etc/passwd",
    "",
]


@pytest.mark.parametrize("path", ["/api/video", "/api/alpr_stream"])
@pytest.mark.parametrize("url", BAD_URLS)
def test_mjpeg_endpoints_refuse_non_camera_urls(
    webapp: tuple, path: str, url: str
) -> None:
    """Every non-camera URL is a 400 and FFmpeg never sees it.

    Args:
        webapp: (module, VideoCapture mock).
        path: endpoint.
        url: candidate URL.
    """
    wm, vc = webapp
    r = TestClient(wm.app).get(path, params={"url": url})
    assert r.status_code == 400, r.text
    vc.assert_not_called()


@pytest.mark.parametrize("url", ["rtsp://10.0.0.9:554/live", "rtsps://cam.local/s1"])
def test_rtsp_urls_are_opened(webapp: tuple, url: str) -> None:
    """A custom rtsp(s) URL still streams.

    Args:
        webapp: (module, VideoCapture mock).
        url: camera URL.
    """
    wm, vc = webapp
    r = TestClient(wm.app).get("/api/video", params={"url": url})
    assert r.status_code == 200, r.text
    vc.assert_called_once_with(url)


def test_preset_label_opens_its_camera(webapp: tuple) -> None:
    """The browser sends the preset label; the server opens the preset URL.

    Args:
        webapp: (module, VideoCapture mock).
    """
    wm, vc = webapp
    r = TestClient(wm.app).get("/api/alpr_stream", params={"url": "Gate 1"})
    assert r.status_code == 200, r.text
    vc.assert_called_once_with(PRESET_URL)


def test_camera_list_has_labels_not_urls(webapp: tuple) -> None:
    """/api/cameras returns labels only, so preset passwords stay on the server.

    Args:
        webapp: (module, VideoCapture mock).
    """
    wm, _ = webapp
    r = TestClient(wm.app).get("/api/cameras")
    assert r.status_code == 200
    assert r.json() == {"presets": [{"label": "Gate 1"}]}
    assert "hunter2" not in r.text


def test_webrtc_offer_refuses_local_file(webapp: tuple) -> None:
    """The WebRTC path has the same guard.

    Args:
        webapp: (module, VideoCapture mock).
    """
    wm, vc = webapp
    r = TestClient(wm.app).post(
        "/api/webrtc/offer",
        json={"url": "/etc/passwd", "sdp": "v=0", "type": "offer"},
    )
    assert r.status_code == 400, r.text
    vc.assert_not_called()
