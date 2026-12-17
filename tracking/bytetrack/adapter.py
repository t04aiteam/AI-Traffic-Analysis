from types import SimpleNamespace

import numpy as np

from .byte_tracker import BYTETracker

TRACK_THRESH = 0.5
TRACK_BUFFER = 30
MATCH_THRESH = 0.8
FRAME_RATE = 30


class ByteTrackAdapter:
    """ByteTrack behind the same call shape the service uses for SORT output."""

    def __init__(self) -> None:
        """Build a tracker with ByteTrack's reference demo settings.

        New tracks start at confidence TRACK_THRESH + 0.1; detections between 0.1
        and TRACK_THRESH only extend tracks that already exist.
        """
        args = SimpleNamespace(
            track_thresh=TRACK_THRESH,
            track_buffer=TRACK_BUFFER,
            match_thresh=MATCH_THRESH,
            mot20=False,
        )
        self.tracker = BYTETracker(args, frame_rate=FRAME_RATE)

    def update(
        self, xyxy: np.ndarray, conf: np.ndarray, frame_shape: tuple[int, ...]
    ) -> np.ndarray:
        """Advance one frame and return an int array of x1, y1, x2, y2, track_id rows.

        xyxy holds n detection boxes in frame pixels, conf their n scores, and
        frame_shape the frame's shape (height first); boxes are never rescaled.
        Rows are the tracks ByteTrack reports this frame, as Sort.update(...) does.
        """
        boxes = np.array(xyxy, dtype=float).reshape(-1, 4)
        scores = np.array(conf, dtype=float).reshape(-1)
        valid = (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])
        detections = np.column_stack([boxes[valid], scores[valid]])
        size = frame_shape[:2]
        tracks = self.tracker.update(detections, size, size, None)
        rows = [[*track.tlbr, track.track_id] for track in tracks]
        return np.array(rows, dtype=float).reshape(-1, 5).astype(int)
