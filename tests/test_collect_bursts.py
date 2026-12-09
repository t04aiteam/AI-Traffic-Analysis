import sys
import types
from unittest import mock

import numpy as np
import pytest


@pytest.fixture()
def service() -> object:
    """Build a TrafficAnalysisService with detectors/tracker/OCR stubbed out.

    Returns:
        the service, with only the attributes collect_plate_bursts touches.
    """
    sys.modules.pop("utils.traffic_analysis", None)
    with (
        mock.patch("utils.traffic_analysis.YOLO"),
        mock.patch("utils.traffic_analysis.Sort"),
        mock.patch("utils.traffic_analysis.DeepSort"),
    ):
        from utils.traffic_analysis import TrafficAnalysisService

        svc = TrafficAnalysisService.__new__(TrafficAnalysisService)
        # minimal attributes the method touches
        svc.opts = types.SimpleNamespace(device="cpu", vconf=0.6, pconf=0.25)
        svc.deepsort = False
        svc.vehicles = {}
        return svc


def _frame(val: int = 50) -> np.ndarray:
    """Build a flat 200x200 BGR frame.

    Args:
        val: pixel value.

    Returns:
        the frame.
    """
    return np.full((200, 200, 3), val, dtype=np.uint8)


def _fake_vehicle_detection(box: list) -> list:
    """Mimic ultralytics result[0] with .boxes.cpu().xyxy.

    Args:
        box: xyxy vehicle box.

    Returns:
        one-element result list.
    """
    boxes = mock.MagicMock()
    xyxy = np.array([box], dtype=float)
    boxes.cpu.return_value.xyxy = xyxy
    boxes.__len__ = lambda self=boxes: 1
    res = mock.MagicMock()
    res.boxes = boxes
    return [res]


def _fake_plate_result(pbox: list) -> mock.MagicMock:
    """Mimic plate detector result with .boxes.xyxy[0].

    Args:
        pbox: xyxy plate box inside the vehicle crop.

    Returns:
        the fake result.
    """
    res = mock.MagicMock()
    t = mock.MagicMock()
    t.cpu.return_value.numpy.return_value = np.array(pbox, dtype=float)
    res.boxes.xyxy = [t]
    res.boxes.__len__ = lambda self=res.boxes: 1
    return res


def test_collect_groups_by_track_id_and_filters(service: object) -> None:
    """Crops group by track id, and each kept crop owns its pixels.

    Args:
        service: stubbed service.
    """
    frames = [_frame(40 + i) for i in range(10)]

    # vehicle detector returns a single fixed vehicle box per frame
    service.vehicle_detector = mock.MagicMock(
        side_effect=lambda f, **k: _fake_vehicle_detection([20, 20, 120, 120])
    )
    # tracker assigns the same track_id=7 every frame
    service.tracker = mock.MagicMock()
    service.tracker.update.return_value = np.array([[20, 20, 120, 120, 7]])
    # plate detector finds a plate inside the vehicle crop every frame
    service.plate_detector = mock.MagicMock(
        side_effect=lambda crops, **k: [
            _fake_plate_result([10, 10, 60, 30]) for _ in crops
        ]
    )

    bursts = service.collect_plate_bursts(frames, min_frames=8, max_frames=32)
    assert set(bursts.keys()) == {7}
    assert len(bursts[7]) == 10
    assert all(c.ndim == 3 for c in bursts[7])
    # M1: a kept crop must own its pixels. A view pins its whole decoded frame,
    # so a streamed 9000-frame 1080p video would still hold 56 GB.
    assert all(c.base is None for c in bursts[7])


def _fake_vehicle_detection_xywh(box: list) -> list:
    """Mimic ultralytics result[0] with .boxes exposing both xywh and conf.

    Args:
        box: xyxy vehicle box.

    Returns:
        one-element result list.
    """
    boxes = mock.MagicMock()
    boxes.cpu.return_value.xyxy = np.array([box], dtype=float)
    boxes.cpu.return_value.xywh = np.array(
        [
            [
                box[0] + (box[2] - box[0]) / 2,
                box[1] + (box[3] - box[1]) / 2,
                box[2] - box[0],
                box[3] - box[1],
            ]
        ],
        dtype=float,
    )
    boxes.cpu.return_value.conf = np.array([0.9], dtype=float)
    boxes.__len__ = lambda self=boxes: 1
    res = mock.MagicMock()
    res.boxes = boxes
    return [res]


def test_collect_deepsort_path(service: object) -> None:
    """DeepSort tracker must be called with (xywh, conf, frame), three positional args.

    Args:
        service: stubbed service.
    """
    frames = [_frame(40 + i) for i in range(10)]
    service.deepsort = True

    service.vehicle_detector = mock.MagicMock(
        side_effect=lambda f, **k: _fake_vehicle_detection_xywh([20, 20, 120, 120])
    )

    def _deepsort_update(
        xywh: np.ndarray, conf: np.ndarray, frame_arg: np.ndarray
    ) -> np.ndarray:
        """Check the DeepSort call shape and return one track.

        Args:
            xywh: boxes.
            conf: confidences.
            frame_arg: the frame.

        Returns:
            one tracked box with id 7.
        """
        assert xywh is not None
        assert conf is not None
        assert frame_arg is not None
        return np.array([[20, 20, 120, 120, 7]])

    service.tracker = mock.MagicMock()
    service.tracker.update.side_effect = _deepsort_update

    service.plate_detector = mock.MagicMock(
        side_effect=lambda crops, **k: [
            _fake_plate_result([10, 10, 60, 30]) for _ in crops
        ]
    )

    bursts = service.collect_plate_bursts(frames, min_frames=8, max_frames=32)
    assert set(bursts.keys()) == {7}
    assert len(bursts[7]) == 10
    # Verify update was always called with 3 args (deepsort signature)
    for call in service.tracker.update.call_args_list:
        assert len(call.args) == 3


def test_collect_drops_short_tracks(service: object) -> None:
    """Tracks with fewer crops than min_frames are dropped.

    Args:
        service: stubbed service.
    """
    frames = [_frame(40 + i) for i in range(3)]  # only 3 frames < min_frames=8
    service.vehicle_detector = mock.MagicMock(
        side_effect=lambda f, **k: _fake_vehicle_detection([20, 20, 120, 120])
    )
    service.tracker = mock.MagicMock()
    service.tracker.update.return_value = np.array([[20, 20, 120, 120, 7]])
    service.plate_detector = mock.MagicMock(
        side_effect=lambda crops, **k: [
            _fake_plate_result([10, 10, 60, 30]) for _ in crops
        ]
    )
    bursts = service.collect_plate_bursts(frames, min_frames=8, max_frames=32)
    assert bursts == {}
