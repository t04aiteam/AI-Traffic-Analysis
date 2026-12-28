"""ByteTrack on the service's tracker path, with synthetic boxes only.

Failure modes covered:
1. The adapter returns the wrong row shape or dtype for the callers of Sort output.
2. Boxes moving linearly change id mid-clip, or two boxes swap ids.
3. The 5-column branch of BYTETracker.update crashes (class column) or mutates the
   caller's boxes.
4. collect_plate_bursts, the video path, finds no tracked vehicle under
   TRACKER=bytetrack.
5. /health does not name the tracker, or startup accepts a contradicting config.
"""

import sys
import types
from unittest import mock

import numpy as np
import pytest

from tracking.bytetrack.adapter import ByteTrackAdapter
from tracking.tracker_kind import TrackerKind

FRAME_SHAPE = (480, 640, 3)
N_FRAMES = 30


def _truth(frame: int) -> np.ndarray:
    """Three boxes that move linearly and never overlap.

    Args:
        frame: frame index.

    Returns:
        3 x 4 xyxy ground truth.
    """
    return np.array(
        [
            [20 + 4 * frame, 20, 100 + 4 * frame, 100],
            [300 - 3 * frame, 200, 380 - 3 * frame, 280],
            [50, 350 + 2 * frame, 130, 420 + 2 * frame],
        ],
        dtype=float,
    )


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    """IoU of two xyxy boxes.

    Args:
        a: first box.
        b: second box.

    Returns:
        IoU.
    """
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    inter = max(w, 0) * max(h, 0)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union


def test_adapter_keeps_one_stable_id_per_moving_box() -> None:
    """30 frames, 3 boxes: every box keeps one id and the three ids differ."""
    tracker = ByteTrackAdapter()
    ids: dict[int, set] = {0: set(), 1: set(), 2: set()}
    for frame in range(N_FRAMES):
        truth = _truth(frame)
        out = tracker.update(truth.copy(), np.full(3, 0.9), FRAME_SHAPE)
        assert out.dtype.kind == "i"
        assert out.ndim == 2
        assert out.shape[1] == 5
        assert out.shape[0] == 3
        for row in out:
            best = max(range(3), key=lambda k: _iou(truth[k], row[:4]))
            assert _iou(truth[best], row[:4]) > 0.8
            ids[best].add(int(row[4]))
    assert all(len(v) == 1 for v in ids.values()), ids
    assert len(set.union(*ids.values())) == 3


def test_adapter_does_not_mutate_input_and_handles_empty_frames() -> None:
    """Callers keep their boxes, and a frame with no detections returns (0, 5)."""
    tracker = ByteTrackAdapter()
    boxes = _truth(0)
    before = boxes.copy()
    tracker.update(boxes, np.full(3, 0.9), FRAME_SHAPE)
    np.testing.assert_array_equal(boxes, before)
    out = tracker.update(np.empty((0, 4)), np.empty(0), FRAME_SHAPE)
    assert out.shape == (0, 5)
    assert out.dtype.kind == "i"


def test_adapter_survives_a_missed_detection() -> None:
    """A box missing for 3 frames comes back with the same id."""
    tracker = ByteTrackAdapter()
    seen = []
    for frame in range(N_FRAMES):
        truth = _truth(frame)[:1]
        if 10 <= frame < 13:
            truth = np.empty((0, 4))
        out = tracker.update(truth, np.full(len(truth), 0.9), FRAME_SHAPE)
        seen.extend(int(i) for i in out[:, 4])
    assert len(set(seen)) == 1


def test_adapter_ignores_degenerate_boxes() -> None:
    """Zero-width and zero-height boxes are dropped instead of poisoning the filter."""
    tracker = ByteTrackAdapter()
    boxes = np.array([[10.0, 10.0, 10.0, 50.0], [10.0, 10.0, 60.0, 10.0]])
    out = tracker.update(boxes, np.array([0.9, 0.9]), FRAME_SHAPE)
    assert out.shape == (0, 5)
    out = tracker.update(_truth(1), np.full(3, 0.9), FRAME_SHAPE)
    assert np.isfinite(out).all()


def _boxes_for(frame: int) -> mock.MagicMock:
    """Mimic ultralytics Boxes: .cpu() gives .xyxy and .conf, len() counts boxes.

    Args:
        frame: frame index.

    Returns:
        the fake boxes.
    """
    truth = _truth(frame)[:2]
    boxes = mock.MagicMock()
    boxes.cpu.return_value.xyxy = truth
    boxes.cpu.return_value.conf = np.full(len(truth), 0.9)
    boxes.__len__ = lambda self=boxes: 2
    return boxes


@pytest.fixture()
def bytetrack_service() -> object:
    """Build a service with TRACKER=bytetrack and stubbed detectors.

    Returns:
        the service.
    """
    sys.modules.pop("utils.traffic_analysis", None)
    with mock.patch("utils.traffic_analysis.YOLO"):
        from utils.traffic_analysis import TrafficAnalysisService

        svc = TrafficAnalysisService.__new__(TrafficAnalysisService)
        svc.opts = types.SimpleNamespace(device="cpu", vconf=0.6, pconf=0.25)
        svc.tracker_kind = TrackerKind.BYTETRACK
        svc._is_cuda = False
        svc._reid = svc._create_reid()
        return svc


def _plate_result(pbox: list) -> mock.MagicMock:
    """Mimic a plate detector result.

    Args:
        pbox: xyxy plate box in vehicle-crop pixels.

    Returns:
        the fake result.
    """
    res = mock.MagicMock()
    t = mock.MagicMock()
    t.cpu.return_value.numpy.return_value = np.array(pbox, dtype=float)
    res.boxes.xyxy = [t]
    res.boxes.__len__ = lambda self=res.boxes: 1
    return res


def test_video_path_tracks_vehicles_with_bytetrack(bytetrack_service: object) -> None:
    """collect_plate_bursts yields one burst per moving vehicle, no new dependency."""
    svc = bytetrack_service
    frames = [np.full(FRAME_SHAPE, 40 + i, dtype=np.uint8) for i in range(N_FRAMES)]
    counter = iter(range(N_FRAMES))
    svc.vehicle_detector = mock.MagicMock(
        side_effect=lambda f, **k: [mock.MagicMock(boxes=_boxes_for(next(counter)))]
    )
    svc.plate_detector = mock.MagicMock(
        side_effect=lambda crops, **k: [_plate_result([5, 5, 40, 20]) for _ in crops]
    )

    bursts = svc.collect_plate_bursts(
        frames, svc.new_stream(), min_frames=8, max_frames=64
    )

    assert len(bursts) == 2
    assert all(len(crops) == N_FRAMES for crops in bursts.values())


def test_sort_path_unchanged(bytetrack_service: object) -> None:
    """The SORT branch still passes xyxy only and returns int rows."""
    svc = bytetrack_service
    svc.tracker_kind = TrackerKind.SORT
    stream = svc.new_stream()
    stream.tracker = mock.MagicMock()
    stream.tracker.update.return_value = np.array([[1.0, 2.0, 3.0, 4.0, 5.0]])
    out = svc._update_tracker(stream, _boxes_for(0), np.zeros(FRAME_SHAPE, np.uint8))
    assert out.dtype.kind == "i"
    assert len(stream.tracker.update.call_args.args) == 1


def _health_body(env: dict) -> dict:
    """Import main under an environment and return GET /health.

    Args:
        env: environment overrides.

    Returns:
        the JSON body.
    """
    sys.modules.pop("main", None)
    base = {"MODEL_PRELOAD": "false", "OCR_ENGINE": "none", "MODEL_IDLE_UNLOAD_S": ""}
    try:
        with (
            mock.patch("utils.traffic_analysis.YOLO"),
            mock.patch.dict("os.environ", {**base, **env}),
        ):
            import main
            from fastapi.testclient import TestClient

            return TestClient(main.app).get("/health").json()
    finally:
        sys.modules.pop("main", None)


@pytest.mark.parametrize(
    ("env", "expected"),
    [
        ({"TRACKER": "bytetrack"}, "bytetrack"),
        ({"USE_DEEPSORT": "true"}, "deepsort"),
        ({}, "sort"),
    ],
)
def test_health_reports_the_tracker(env: dict, expected: str) -> None:
    """GET /health names the active tracker.

    Args:
        env: environment overrides.
        expected: tracker name in the body.
    """
    with mock.patch("tracking.deep_sort.DeepSort"), mock.patch(
        "utils.traffic_analysis.DeepSort"
    ):
        assert _health_body(env)["tracker"] == expected


def test_startup_fails_on_contradicting_env() -> None:
    """Importing the app with TRACKER=sort and USE_DEEPSORT=true raises."""
    with pytest.raises(ValueError, match="USE_DEEPSORT"):
        _health_body({"TRACKER": "sort", "USE_DEEPSORT": "true"})
