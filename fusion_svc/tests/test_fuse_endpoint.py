import cv2
import numpy as np
from eott import Config
from fastapi.testclient import TestClient
from fusion_svc.app import app

client = TestClient(app)


def _eott_expected_shape():
    cfg = Config()
    w, h = cfg.hr_size  # (width, height)
    mx, my = int(w * cfg.crop_margin), int(h * cfg.crop_margin)
    return (h - 2 * my, w - 2 * mx, 3)


def _png_bytes(h=32, w=96, val=200):
    img = np.zeros((h, w, 3), dtype=np.uint8)
    img[8:24, 10:86] = val
    ok, buf = cv2.imencode(".png", img)
    assert ok
    return buf.tobytes()


def _files(n=6):
    return [
        ("files", (f"c{i}.png", _png_bytes(val=180 + i), "image/png")) for i in range(n)
    ]


def test_health():
    assert client.get("/health").json() == {"status": "ok"}


def test_fuse_mflpr2_returns_png():
    r = client.post("/fuse?engine=mflpr2&scale=2", files=_files())
    assert r.status_code == 200
    assert r.headers["content-type"] == "image/png"
    arr = cv2.imdecode(np.frombuffer(r.content, np.uint8), cv2.IMREAD_COLOR)
    assert arr is not None and arr.shape == (64, 192, 3)


def test_fuse_eott_returns_png():
    r = client.post("/fuse?engine=eott", files=_files())
    assert r.status_code == 200
    arr = cv2.imdecode(np.frombuffer(r.content, np.uint8), cv2.IMREAD_COLOR)
    # eott returns the native binarized plate on a fixed hr grid (scale ignored)
    assert arr is not None and arr.shape == _eott_expected_shape()


def test_fuse_unknown_engine_400():
    r = client.post("/fuse?engine=bogus", files=_files())
    assert r.status_code == 400


def test_fuse_no_files_400():
    r = client.post("/fuse?engine=mflpr2", files=[])
    assert r.status_code in (400, 422)


def test_fuse_scale_above_4_is_422():
    """Same scale cap as the in-process API (security review H3)."""
    r = client.post("/fuse?engine=mflpr2&scale=5", files=_files(2))
    assert r.status_code == 422


def test_fuse_mflpr2_output_over_budget_is_400():
    """600x600 crops at scale 2 = 1.44 MP out: refused before the engine runs."""
    big = [
        ("files", (f"b{i}.png", _png_bytes(600, 600), "image/png")) for i in range(2)
    ]
    r = client.post("/fuse?engine=mflpr2&scale=2", files=big)
    assert r.status_code == 400
    assert "pixels" in r.json()["detail"]


def test_fuse_too_many_frames_is_400():
    """More than 64 crops is refused (mf-lpr2 CPU time grows with crop count)."""
    r = client.post("/fuse?engine=eott", files=_files(65))
    assert r.status_code == 400
    assert "frames" in r.json()["detail"]
