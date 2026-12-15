"""Exercise real worker startup, concurrent requests, idle polling and restart."""

import os
import subprocess
import sys


def test_idle_worker():
    subprocess.run(
        [sys.executable, __file__],
        check=True,
        timeout=180,
        env=dict(
            os.environ,
            MODEL_IDLE_UNLOAD_S="2",
            MODEL_IDLE_WORKER="1",
            MODEL_PRELOAD="false",
            ALPR_DEVICE="cpu",
            YOLO_OFFLINE="true",
            PYTHONPATH=os.getcwd(),
        ),
    )


if __name__ == "__main__":
    import time
    import cv2
    import numpy as np

    from concurrent.futures import ThreadPoolExecutor
    from fastapi.testclient import TestClient
    import main

    assert not {"torch", "paddle", "ultralytics"} & sys.modules.keys()
    with TestClient(main.app) as client:

        def health():
            return client.get("/health").json()

        assert health()["worker_pid"] is None
        response = client.post("/predict/frame", headers={"content-length": str(2**31)})
        assert response.status_code == 413
        assert health()["worker_pid"] is None

        def cold_request(_):
            assert client.get("/config").json()["device"] == "cpu"
            assert client.post("/reset").json()["status"] == "success"
            return health()["worker_pid"]

        with ThreadPoolExecutor(2) as pool:
            a, b = pool.map(cold_request, range(2))
        assert a and a == b
        assert (
            client.post(
                "/predict/frame", files={"file": ("bad.png", b"bad")}
            ).status_code
            == 400
        )
        frame = cv2.imencode(".jpg", np.zeros((480, 640, 3), np.uint8))[1].tobytes()

        def predict():
            response = client.post(
                "/predict/frame?frame_number=42",
                files={"file": ("frame.jpg", frame, "image/jpeg")},
            )
            assert response.status_code == 200, response.text
            assert response.json()["frame_count"] == 42
            assert health()["models_resident"]["vehicle_detector"]

        predict()
        deadline = time.monotonic() + 10
        while health()["worker_pid"] is not None:
            assert time.monotonic() < deadline
            time.sleep(0.1)
        try:
            os.kill(a, 0)
        except ProcessLookupError:
            pass
        else:
            raise AssertionError("idle worker still alive")
        assert client.get("/config").json()["device"] == "cpu"
        assert client.post("/reset").status_code == 200
        assert health()["worker_pid"] is None
        predict()
        assert health()["worker_pid"] != a
        assert not {"torch", "paddle", "ultralytics"} & sys.modules.keys()


def test_probe_requires_visible_worker_and_zero_idle_memory(tmp_path, monkeypatch):
    import json
    from types import SimpleNamespace

    import httpx
    from scripts import gpu_residency_probe as probe

    monkeypatch.setattr(probe.time, "sleep", lambda _: None)
    client = httpx.Client
    for idle, active, expected in [
        ("", "21, 501", True),
        ("10, 386", "21, 501", False),
        ("21, 386", "21, 501", False),
        ("", "999, 501", False),
    ]:
        states = iter([None, 21, None, 22, None])
        samples = iter([active, idle, "22, 502", ""])

        def respond(request):
            if request.url.path == "/health":
                return httpx.Response(
                    200,
                    json=dict(
                        worker_pid=next(states),
                        api_pid=10,
                        models_resident={},
                        model_idle_unload_s=1,
                    ),
                )
            return httpx.Response(200, json={"results": [{"plate": "51A12345"}]})

        monkeypatch.setattr(
            httpx,
            "Client",
            lambda **kw: client(transport=httpx.MockTransport(respond), **kw),
        )
        monkeypatch.setattr(
            probe.subprocess,
            "run",
            lambda *a, **kw: SimpleNamespace(stdout=next(samples)),
        )
        report = tmp_path / "probe.json"
        assert probe.probe_api(7862, str(report)) == int(not expected)
        assert json.loads(report.read_text())["verified"] is expected
