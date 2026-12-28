"""Concurrent requests never see each other's vehicles or plates (security review M2).

Two clients are told apart by brightness: client A sends dark frames with a car on
the left and plate 51A11111, client B bright frames with a car on the right and
plate 30B22222. The models are fakes; the app, the endpoints and the three
trackers are real.

Failure modes covered:
1. Simultaneous batch images, batch videos or plate videos mix their results. A
   barrier inside the fake detector forces the requests to run frame by frame in
   lockstep, so the overlap does not depend on luck.
2. A plate video loses frames or gains cars from the clip processed before it.
3. A batch or plate-video call changes the live /predict/frame stream.
4. /reset stops clearing the live stream.
5. DeepSORT reloads its ReID checkpoint per request, or runs one extractor from
   two threads at once.
6. Threads creating tracks at the same time get the same track id. Tracing yields
   the interpreter between every bytecode of the id allocation.
"""

import contextlib
import os
import pathlib
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from types import ModuleType, SimpleNamespace
from unittest import mock

import cv2
import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient
from ultralytics.engine.results import Boxes

from tracking.bytetrack.basetrack import BaseTrack
from tracking.deep_sort.deep.feature_extractor import Extractor
from tracking.sort import KalmanBoxTracker
from utils.gpu_admission import GpuBusy

ROOT = pathlib.Path(__file__).resolve().parents[1]
PLATE = {"A": "51A11111", "B": "30B22222"}
VALUE = {"A": 50, "B": 200}
LEFT_EDGE = {"A": 20, "B": 340}
N_FRAMES = 6
SHAPE = (300, 600)
TRACKERS = ["sort", "bytetrack", "deepsort"]


def _who(img: np.ndarray) -> str:
    return "A" if img.mean() < 125 else "B"


def _result(xyxy: list, shape: tuple) -> SimpleNamespace:
    data = torch.tensor([[*xyxy, 0.9, 2.0]], dtype=torch.float32)
    return SimpleNamespace(boxes=Boxes(data, shape))


class _Detector:
    """Fake vehicle detector: one car, placed by the frame's brightness."""

    def __init__(self) -> None:
        """Start without a rendezvous."""
        self.rendezvous: threading.Barrier | None = None

    def __call__(self, img: np.ndarray, **_: object) -> list:
        """Wait for the other requests, then report this frame's car.

        Args:
            img: frame.

        Returns:
            One ultralytics-like result.
        """
        if self.rendezvous is not None:
            # A broken barrier means the others finished; carry on alone.
            with contextlib.suppress(threading.BrokenBarrierError):
                self.rendezvous.wait()
        x = LEFT_EDGE[_who(img)]
        return [_result([x, 40, x + 200, 240], img.shape[:2])]


def _plates(crops: list, **_: object) -> list:
    return [_result([50, 120, 150, 160], c.shape[:2]) for c in crops]


@pytest.fixture()
def app(request: pytest.FixtureRequest) -> Iterator[ModuleType]:
    """main imported with the requested tracker and fake models.

    Args:
        request: its param, when set, is the TRACKER value.

    Yields:
        The imported main module.
    """
    sys.modules.pop("main", None)
    from utils.traffic_analysis import TrafficAnalysisService

    env = {
        "TRACKER": getattr(request, "param", "sort"),
        "USE_DEEPSORT": "",
        "DSORT_WEIGHT": str(ROOT / "weights/tracking/deepsort/ckpt.t7"),
        "DEVICE": "cpu",
        "MODEL_IDLE_UNLOAD_S": "0",
        "LANG": "en",
    }
    with (
        mock.patch.dict(os.environ, env),
        mock.patch("utils.traffic_analysis.YOLO"),
        mock.patch.object(
            TrafficAnalysisService, "_init_ocr_engine", lambda self: None
        ),
        mock.patch.object(TrafficAnalysisService, "_init_sr_engine", lambda self: None),
    ):
        import main

        service = main.traffic_service
        assert service.tracker_kind.value == env["TRACKER"]
        service.vehicle_detector = _Detector()
        service.plate_detector = _plates
        service.sr_engine, service.read_plate = None, True
        service._extract_plate_text = lambda img: (PLATE[_who(img)], 0.95)
        with (
            mock.patch.object(main, "fusion_fuse", lambda crops, **_: crops[0]),
            mock.patch.object(
                main,
                "_dual_ocr",
                lambda img: ({"text": PLATE[_who(img)], "confidence": 0.9},) * 2,
            ),
        ):
            yield main
    sys.modules.pop("main", None)


def _png(who: str) -> bytes:
    return cv2.imencode(".png", np.full((*SHAPE, 3), VALUE[who], np.uint8))[1].tobytes()


def _mp4(who: str) -> bytes:
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "clip.mp4")
        writer = cv2.VideoWriter(
            path, cv2.VideoWriter_fourcc(*"mp4v"), 25, (SHAPE[1], SHAPE[0])
        )
        for _ in range(N_FRAMES):
            writer.write(np.full((*SHAPE, 3), VALUE[who], np.uint8))
        writer.release()
        return pathlib.Path(path).read_bytes()


def _post(app: ModuleType, url: str, **kwargs: object) -> object:
    response = TestClient(app.app).post(url, **kwargs)
    assert response.status_code == 200, response.text
    return response.json()


def _batch_image(app: ModuleType, who: str) -> list:
    body = _post(
        app, "/predict/batch?format=json", files={"files": ("x.png", _png(who))}
    )
    return sorted(d["license_plate"] for d in body["results"][0]["detections"])


def _batch_video(app: ModuleType, who: str) -> list:
    body = _post(
        app, "/predict/batch?format=json", files={"files": ("v.mp4", _mp4(who))}
    )
    return sorted(
        (t["license_plate"], t["frames_seen"]) for t in body["results"][0]["tracks"]
    )


def _plates_video(app: ModuleType, who: str) -> list:
    body = _post(
        app, "/predict/plates/video?min_frames=4", files={"file": ("v.mp4", _mp4(who))}
    )
    return sorted((r["plate"], r["n_frames"]) for r in body)


def _frame(app: ModuleType, who: str) -> list:
    body = _post(app, "/predict/frame", files={"file": ("x.png", _png(who))})
    return [(d["track_id"], d["license_plate"]) for d in body["detections"]]


def _together(app: ModuleType, call: Callable, clients: str) -> list:
    detector = app.traffic_service.vehicle_detector
    detector.rendezvous = threading.Barrier(len(clients), timeout=5)
    try:
        with ThreadPoolExecutor(len(clients)) as pool:
            return list(pool.map(lambda who: call(app, who), clients))
    finally:
        detector.rendezvous = None


@pytest.mark.parametrize("clients", ["AB", "ABAB"])
def test_concurrent_batch_images_keep_their_own_vehicles(
    app: ModuleType, clients: str
) -> None:
    """Each simultaneous image request returns exactly its own car."""
    assert _together(app, _batch_image, clients) == [[PLATE[w]] for w in clients]


@pytest.mark.parametrize("app", TRACKERS, indirect=True)
def test_concurrent_batch_videos_match_their_solo_results(app: ModuleType) -> None:
    """Two videos processed in lockstep give what each gives alone."""
    solo = [_batch_video(app, w) for w in "AB"]
    assert [[plate for plate, _ in tracks] for tracks in solo] == [
        [PLATE["A"]],
        [PLATE["B"]],
    ]
    assert _together(app, _batch_video, "AB") == solo


@pytest.mark.parametrize("app", TRACKERS, indirect=True)
def test_concurrent_plate_videos_match_their_solo_results(app: ModuleType) -> None:
    """Two plate videos in lockstep give what each gives after a reset."""
    solo = []
    for who in "AB":
        _post(app, "/reset")
        solo.append(_plates_video(app, who))
    assert [[plate for plate, _ in tracks] for tracks in solo] == [
        [PLATE["A"]],
        [PLATE["B"]],
    ]
    assert _together(app, _plates_video, "AB") == solo


def test_second_plate_video_loses_no_frames(app: ModuleType) -> None:
    """A clip processed after another one keeps every frame and only its own car."""
    assert _plates_video(app, "A") == [(PLATE["A"], N_FRAMES)]
    assert _plates_video(app, "B") == [(PLATE["B"], N_FRAMES)]


@pytest.mark.parametrize("app", TRACKERS, indirect=True)
@pytest.mark.parametrize("call", [_batch_image, _batch_video, _plates_video])
def test_live_stream_is_undisturbed(app: ModuleType, call: Callable) -> None:
    """Another client's batch or plate call changes neither track ids nor cars."""
    before = [_frame(app, "A") for _ in range(4)][-1]
    assert [plate for _, plate in before] == [PLATE["A"]]
    call(app, "B")
    assert [_frame(app, "A") for _ in range(4)] == [before] * 4


def test_reset_clears_the_live_stream(app: ModuleType) -> None:
    """After /reset the next frame holds only what that frame shows."""
    _frame(app, "A")
    _post(app, "/reset")
    assert [plate for _, plate in _frame(app, "B")] == [PLATE["B"]]


@pytest.mark.parametrize("app", ["deepsort"], indirect=True)
def test_deepsort_shares_one_reid_model_one_call_at_a_time(app: ModuleType) -> None:
    """Requests reuse the loaded checkpoint and never enter one extractor together."""
    _batch_video(app, "A")
    inside: dict = {}
    overlaps = []
    real = Extractor.__call__

    def watched(self: Extractor, crops: list) -> np.ndarray:
        """Record how many threads are inside this extractor.

        Args:
            self: the extractor.
            crops: vehicle crops.

        Returns:
            The real features.
        """
        inside[id(self)] = inside.get(id(self), 0) + 1
        overlaps.append(inside[id(self)])
        time.sleep(0.01)
        try:
            return real(self, crops)
        finally:
            inside[id(self)] -= 1

    with (
        mock.patch.object(Extractor, "__call__", watched),
        mock.patch("torch.load", side_effect=torch.load) as load,
    ):
        _batch_image(app, "A")
        _together(app, _batch_video, "AB")
        _post(app, "/reset")
    assert load.call_count == 0
    assert overlaps and max(overlaps) == 1


@pytest.mark.parametrize("app", ["deepsort"], indirect=True)
def test_refused_reid_load_is_not_an_empty_result(app: ModuleType) -> None:
    """A ReID model that cannot load answers 503, not a scene without vehicles."""
    app.traffic_service.model_slots()["deepsort_reid"].unload()
    with mock.patch.object(Extractor, "__init__", side_effect=GpuBusy("GPU full")):
        response = TestClient(app.app).post(
            "/predict/batch?format=json", files={"files": ("v.mp4", _mp4("A"))}
        )
    assert response.status_code == 503, response.text


@pytest.mark.parametrize("app", ["deepsort"], indirect=True)
def test_refused_reid_load_fails_a_plate_video_with_retry_after(
    app: ModuleType,
) -> None:
    """The plate-video path answers 503 + Retry-After, not an empty list."""
    app.traffic_service.model_slots()["deepsort_reid"].unload()
    with mock.patch.object(Extractor, "__init__", side_effect=GpuBusy("GPU full")):
        response = TestClient(app.app).post(
            "/predict/plates/video?min_frames=4",
            files={"file": ("v.mp4", _mp4("A"))},
        )
    assert response.status_code == 503, response.text
    assert int(response.headers["retry-after"]) > 0


def test_missing_reid_checkpoint_fails_at_startup(tmp_path: pathlib.Path) -> None:
    """With preload off, a wrong DSORT_WEIGHT stops startup, not every request."""
    sys.modules.pop("main", None)
    from utils.traffic_analysis import TrafficAnalysisService

    env = {
        "TRACKER": "deepsort",
        "USE_DEEPSORT": "",
        "DSORT_WEIGHT": str(tmp_path / "missing.t7"),
        "MODEL_PRELOAD": "false",
        "MODEL_IDLE_UNLOAD_S": "0",
    }
    with (
        mock.patch.dict(os.environ, env),
        mock.patch("utils.traffic_analysis.YOLO"),
        mock.patch.object(
            TrafficAnalysisService, "_init_ocr_engine", lambda self: None
        ),
        mock.patch.object(TrafficAnalysisService, "_init_sr_engine", lambda self: None),
        pytest.raises(FileNotFoundError, match="missing.t7"),
    ):
        import main  # noqa: F401


@pytest.mark.parametrize("app", ["deepsort"], indirect=True)
def test_startup_does_not_load_the_reid_model(app: ModuleType) -> None:
    """Checking that the checkpoint exists does not load it."""
    assert app.traffic_service.model_slots()["deepsort_reid"].loaded is False


def _new_sort_id() -> int:
    return KalmanBoxTracker(np.array([0.0, 0.0, 10.0, 10.0])).id


@pytest.mark.parametrize(
    ("allocate", "allocator"),
    [
        (_new_sort_id, KalmanBoxTracker.__init__),
        (lambda: BaseTrack.next_id(), BaseTrack.next_id),
    ],
    ids=["sort", "bytetrack"],
)
def test_track_ids_are_unique_across_threads(
    allocate: Callable, allocator: Callable
) -> None:
    """Threads interleaved inside the allocation still get distinct ids."""

    def on_opcode(frame: object, event: str, arg: object) -> Callable:
        """Give up the interpreter before each bytecode.

        Args:
            frame: traced frame.
            event: trace event.
            arg: unused.

        Returns:
            This tracer.
        """
        if event == "opcode":
            time.sleep(0)
        return on_opcode

    def on_call(frame: object, event: str, arg: object) -> Callable | None:
        """Trace opcodes in the allocator only.

        Args:
            frame: called frame.
            event: trace event.
            arg: unused.

        Returns:
            The opcode tracer for the allocator, else None.
        """
        if frame.f_code is not allocator.__code__:
            return None
        frame.f_trace_opcodes = True
        return on_opcode

    start = threading.Barrier(4, timeout=5)

    def worker(_: int) -> list:
        """Allocate ids under tracing.

        Args:
            _: worker number.

        Returns:
            The ids.
        """
        sys.settrace(on_call)
        try:
            start.wait()
            return [allocate() for _ in range(25)]
        finally:
            sys.settrace(None)

    with ThreadPoolExecutor(4) as pool:
        ids = [i for chunk in pool.map(worker, range(4)) for i in chunk]
    assert len(set(ids)) == len(ids)
