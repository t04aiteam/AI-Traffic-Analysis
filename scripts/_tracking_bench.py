"""Shared pieces of the tracker benchmark scripts (evals/tracking/README.md).

A `Sequence` is a run of frames with detections, from the real-video cache or the
synthetic generator. `run_arm` feeds one to a tracker built and called exactly as
`TrafficAnalysisService` builds and calls it (`new_stream`, `_update_tracker`
with ultralytics `Boxes`), timing only the tracker call.
"""

import dataclasses
import json
import os
import pathlib
import platform
import subprocess
import sys
import time
from collections.abc import Iterable, Iterator

import numpy as np
import scipy
import torch
from ultralytics.engine.results import Boxes

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tracking.tracker_kind import TrackerKind  # noqa: E402
from utils.traffic_analysis import TrafficAnalysisService  # noqa: E402

EVAL_DIR = ROOT / "evals" / "tracking"
RESULTS = EVAL_DIR / "results.json"
DSORT_WEIGHT = ROOT / "weights/tracking/deepsort/ckpt.t7"
PROD_VCONF = 0.6
LOW_FLOOR = 0.1


@dataclasses.dataclass(frozen=True)
class Sequence:
    """Detections of consecutive processed frames; frame i owns rows offsets[i]:offsets[i+1]."""

    name: str
    offsets: np.ndarray
    boxes: np.ndarray
    scores: np.ndarray
    classes: np.ndarray
    size: tuple[int, int]
    fps: float

    @property
    def n_frames(self) -> int:
        """Number of processed frames."""
        return len(self.offsets) - 1

    def frame(
        self, i: int, min_score: float
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Boxes, scores and classes of frame i with score >= min_score."""
        lo, hi = self.offsets[i], self.offsets[i + 1]
        keep = self.scores[lo:hi] >= min_score
        return (
            self.boxes[lo:hi][keep],
            self.scores[lo:hi][keep],
            self.classes[lo:hi][keep],
        )


@dataclasses.dataclass(frozen=True)
class Arm:
    """One benchmark arm: a tracker kind fed detections at or above min_score."""

    name: str
    kind: TrackerKind
    min_score: float


ARMS = (
    Arm("sort", TrackerKind.SORT, PROD_VCONF),
    Arm("deepsort", TrackerKind.DEEPSORT, PROD_VCONF),
    Arm("bytetrack", TrackerKind.BYTETRACK, PROD_VCONF),
    Arm("bytetrack_lowconf", TrackerKind.BYTETRACK, LOW_FLOOR),
)


@dataclasses.dataclass
class TrackLog:
    """What a tracker emitted per frame, its call times and swallowed errors.

    ids[i] and boxes[i] are the track ids and x1, y1, x2, y2 boxes of frame i.
    """

    ids: list[np.ndarray]
    boxes: list[np.ndarray]
    ms: np.ndarray
    errors: int


def load_sequence(path: pathlib.Path) -> Sequence:
    """Read one npz written by scripts/cache_vehicle_detections.py."""
    data = np.load(path)
    return Sequence(
        name=path.stem,
        offsets=data["offsets"],
        boxes=data["boxes_xyxy"].astype(np.float32),
        scores=data["scores"].astype(np.float32),
        classes=data["classes"].astype(np.int16),
        size=(int(data["size"][0]), int(data["size"][1])),
        fps=float(data["fps"]),
    )


def service_with_tracker(kind: TrackerKind) -> TrafficAnalysisService:
    """A TrafficAnalysisService with only its tracker parts set up, as __init__ does.

    Models are not built: the benchmark feeds cached detections. use_cuda is off,
    as on a CPU host.
    """
    svc = object.__new__(TrafficAnalysisService)
    svc.tracker_kind = kind
    svc.dsort_weight = str(DSORT_WEIGHT)
    svc._is_cuda = False
    svc._reid = svc._create_reid()
    if svc._reid is not None:
        svc._reid.warm()  # keep the checkpoint load out of the first frame's time
    return svc


def as_boxes(
    boxes: np.ndarray, scores: np.ndarray, classes: np.ndarray, size: tuple
) -> Boxes:
    """Wrap detections in the ultralytics Boxes the detector hands to _update_tracker."""
    data = np.column_stack([boxes, scores, classes]).astype(np.float32).reshape(-1, 6)
    return Boxes(torch.from_numpy(data), size)


def run_arm(
    seq: Sequence, arm: Arm, frames: Iterable[np.ndarray] | None = None
) -> TrackLog:
    """Feed every frame of seq to a fresh service tracker; time each tracker call.

    frames supplies the BGR images (DeepSORT crops them for appearance features);
    without it every call gets a black frame of the right shape, which SORT and
    ByteTrack only read the shape of. Like process_frame, a tracker exception
    counts as a frame with no tracks.
    """
    svc = service_with_tracker(arm.kind)
    stream = svc.new_stream()
    blank = np.zeros((*seq.size, 3), dtype=np.uint8)
    images: Iterator[np.ndarray] = iter(frames) if frames is not None else iter(())
    ids, out_boxes = [], []
    ms = np.zeros(seq.n_frames)
    errors = 0
    for i in range(seq.n_frames):
        image = next(images, None) if frames is not None else blank
        if image is None:
            raise RuntimeError(f"{seq.name}: frame source ran out at frame {i}")
        boxes = as_boxes(*seq.frame(i, arm.min_score), seq.size)
        t0 = time.perf_counter()
        try:
            out = svc._update_tracker(stream, boxes, image)
        except Exception:
            out = np.empty((0, 5))
            errors += 1
        ms[i] = 1000 * (time.perf_counter() - t0)
        rows = np.asarray(out, dtype=float).reshape(-1, 5)
        ids.append(rows[:, 4].astype(np.int64))
        out_boxes.append(rows[:, :4])
    return TrackLog(ids=ids, boxes=out_boxes, ms=ms, errors=errors)


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pairwise IoU of x1, y1, x2, y2 boxes (no +1 pixel convention)."""
    a = np.asarray(a, dtype=float).reshape(-1, 4)
    b = np.asarray(b, dtype=float).reshape(-1, 4)
    inter_w = np.clip(
        np.minimum(a[:, None, 2], b[None, :, 2])
        - np.maximum(a[:, None, 0], b[None, :, 0]),
        0,
        None,
    )
    inter_h = np.clip(
        np.minimum(a[:, None, 3], b[None, :, 3])
        - np.maximum(a[:, None, 1], b[None, :, 1]),
        0,
        None,
    )
    inter = inter_w * inter_h
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)


def git_commit() -> str:
    """HEAD commit, with -dirty when the code a benchmark runs has changes, untracked files included."""
    sha = subprocess.run(
        ["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True
    ).stdout.strip()
    dirty = subprocess.run(
        ["git", "-C", str(ROOT), "status", "--porcelain", "--", "main.py", "utils", "tracking", "scripts"],
        capture_output=True,
        text=True,
    ).stdout.strip()
    return sha + ("-dirty" if dirty else "")


def environment() -> dict:
    """CPU, OS, library versions, commit and load average of this run."""
    cpu = platform.processor()
    if sys.platform == "darwin":
        cpu = subprocess.run(
            ["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True
        ).stdout.strip()

    return {
        "cpu": cpu,
        "cores": os.cpu_count(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "torch": torch.__version__,
        "torch_threads": torch.get_num_threads(),
        "commit": git_commit(),
        "load_average_at_start": [round(x, 2) for x in os.getloadavg()],
        "date": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }


def update_results(section: str, data: dict) -> None:
    """Replace one top-level section of results.json, keeping the others."""
    results = json.loads(RESULTS.read_text()) if RESULTS.exists() else {}
    results[section] = data
    tmp = RESULTS.with_suffix(".tmp")
    tmp.write_text(json.dumps(results, indent=1, default=float) + "\n")
    os.replace(tmp, RESULTS)
