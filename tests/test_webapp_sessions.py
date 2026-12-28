"""Open camera sessions in the webapp never see each other's vehicles (security review M2).

Two cameras are told apart by brightness: camera A sends dark frames with a car on
the left and plate 51A11111, camera B bright frames with a car on the right and
plate 30B22222. The detectors and OCR are fakes; the webapp, its MJPEG generator,
its WebRTC track, the model-select endpoint and the tracker are real. What a viewer
sees is read from the text drawn on each frame.

Failure modes covered:
1. Two open sessions, of either type, share one tracker and lose or swap cars.
2. A vehicle model swap leaves an already open session on its old tracks, so it
   keeps drawing plates read before the swap.
"""

import asyncio
import os
import pathlib
import sys
from collections.abc import Callable, Iterator
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient
from ultralytics.engine.results import Boxes

PLATE = {"A": "51A11111", "B": "30B22222"}
PLATE_AFTER_SWAP = {"A": "51A33333", "B": "30B44444"}
VALUE = {"A": 50, "B": 200}
LEFT_EDGE = {"A": 20, "B": 340}
N_FRAMES = 6
SHAPE = (300, 600, 3)
KINDS = ["mjpeg", "webrtc"]


def _who(img: np.ndarray) -> str:
    return "A" if img.mean() < 125 else "B"


def _result(xyxy: list, shape: tuple) -> SimpleNamespace:
    data = torch.tensor([[*xyxy, 0.9, 2.0]], dtype=torch.float32)
    return SimpleNamespace(boxes=Boxes(data, shape))


def _alone(plate: str) -> list:
    # A plate is read on a track's first frame and drawn from the next one on.
    return [[]] + [[plate]] * (N_FRAMES - 1)


class _Vehicles:
    """Fake vehicle detector: one car, placed by the frame's brightness."""

    def to(self, device: str) -> None:
        """Stay where it is.

        Args:
            device: ignored.
        """

    def __call__(self, img: np.ndarray, **_: object) -> list:
        """Report this frame's car.

        Args:
            img: frame.

        Returns:
            One ultralytics-like result.
        """
        x = LEFT_EDGE[_who(img)]
        return [_result([x, 40, x + 200, 240], img.shape[:2])]


class _Plates(_Vehicles):
    """Fake plate detector: one plate in every vehicle crop."""

    def __call__(self, crops: list, **_: object) -> list:
        """Report a plate per crop.

        Args:
            crops: vehicle crops.

        Returns:
            One result per crop.
        """
        return [_result([50, 120, 150, 160], c.shape[:2]) for c in crops]


def _fake_yolo(path: str, **_: object) -> _Vehicles:
    return _Plates() if "plate" in pathlib.Path(path).name else _Vehicles()


class _Camera:
    """Fake cv2.VideoCapture of the camera named at the end of the URL."""

    def __init__(self, url: str) -> None:
        """Open the camera.

        Args:
            url: ends in A or B.
        """
        self.who = url[-1]

    def isOpened(self) -> bool:
        """Always open.

        Returns:
            True.
        """
        return True

    def read(self) -> tuple:
        """Next frame.

        Returns:
            (True, frame).
        """
        return True, np.full(SHAPE, VALUE[self.who], np.uint8)

    def release(self) -> None:
        """Nothing to free."""


@pytest.fixture()
def viewer(tmp_path: pathlib.Path) -> Iterator[SimpleNamespace]:
    """The webapp with fake cameras and models, recording the text it draws.

    Args:
        tmp_path: holds the vehicle weight that the swap selects.

    Yields:
        wm (the module), drawn (texts drawn so far) and plates (the OCR answers,
        which a test may change).
    """
    (tmp_path / "vehicle_other.pt").touch()
    sys.modules.pop("webapp.backend.main", None)
    from utils.traffic_analysis import TrafficAnalysisService

    drawn: list = []
    plates = dict(PLATE)
    env = {"ALPR_DEVICE": "cpu", "MODEL_PRELOAD": "false", "MODEL_IDLE_UNLOAD_S": "0"}
    with (
        mock.patch.dict(os.environ, env),
        mock.patch("utils.traffic_analysis.YOLO", _fake_yolo),
        mock.patch(
            "utils.traffic_analysis.draw_text",
            lambda **kwargs: drawn.append(kwargs["text"]),
        ),
        mock.patch.object(
            TrafficAnalysisService, "_init_ocr_engine", lambda self: None
        ),
        mock.patch.object(TrafficAnalysisService, "_init_sr_engine", lambda self: None),
    ):
        import webapp.backend.main as wm

        wm.traffic_service.sr_engine = None
        wm.traffic_service._extract_plate_text = lambda img: (plates[_who(img)], 0.95)
        with (
            mock.patch.object(wm, "VEHICLE_WEIGHTS_DIR", tmp_path),
            mock.patch.object(wm.cv2, "VideoCapture", _Camera),
        ):
            yield SimpleNamespace(wm=wm, drawn=drawn, plates=plates)
    sys.modules.pop("webapp.backend.main", None)


def _open(viewer: SimpleNamespace, kind: str, who: str) -> Callable[[], list]:
    """Open one camera session.

    Args:
        viewer: the fixture.
        kind: "mjpeg" or "webrtc".
        who: camera, "A" or "B".

    Returns:
        A function that pulls the next frame and returns the plates drawn on it.
    """
    wm, url = viewer.wm, f"rtsp://cam/{who}"
    if kind == "mjpeg":
        frames = wm.gen_frames(url, True)

        def pull() -> object:
            return next(frames)

    else:
        track = wm.ALPRWebRTCVideoTrack(
            url=url, process=True, vconf=None, pconf=None, read_plate=None
        )
        loop = asyncio.new_event_loop()

        def pull() -> object:
            return loop.run_until_complete(track.recv())

    def next_plates() -> list:
        """Pull one frame.

        Returns:
            Plate texts drawn on it.
        """
        viewer.drawn.clear()
        pull()
        known = {*PLATE.values(), *PLATE_AFTER_SWAP.values()}
        return [text for text in viewer.drawn if text in known]

    return next_plates


def _interleave(sessions: list) -> list:
    rounds = [[session() for session in sessions] for _ in range(N_FRAMES)]
    return [list(frames) for frames in zip(*rounds)]


@pytest.mark.parametrize(
    "kinds",
    [("mjpeg", "mjpeg"), ("webrtc", "webrtc"), ("mjpeg", "webrtc")],
    ids="+".join,
)
def test_interleaved_sessions_keep_their_own_vehicles(
    viewer: SimpleNamespace, kinds: tuple
) -> None:
    """Each of two open sessions shows what it would show alone."""
    sessions = [_open(viewer, kind, who) for kind, who in zip(kinds, "AB")]
    assert _interleave(sessions) == [_alone(PLATE["A"]), _alone(PLATE["B"])]


@pytest.mark.parametrize("kind", KINDS)
def test_model_swap_restarts_open_sessions(viewer: SimpleNamespace, kind: str) -> None:
    """After a swap, open sessions forget their vehicles and stay separate."""
    sessions = [_open(viewer, kind, who) for who in "AB"]
    for session in sessions:
        for _ in range(N_FRAMES):
            session()
    viewer.plates.update(PLATE_AFTER_SWAP)
    response = TestClient(viewer.wm.app).post(
        "/api/vehicle_models/select", json={"weight": "vehicle_other.pt"}
    )
    assert response.status_code == 200, response.text
    assert _interleave(sessions) == [_alone(PLATE_AFTER_SWAP[who]) for who in "AB"]
