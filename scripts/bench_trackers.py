"""Compare SORT, DeepSORT and ByteTrack on the cached real-video detections.

No ground truth exists for these videos, so every number here is a proxy:
- unique track ids, and track length (frames a track id is reported): median, p10,
  and the share of tracks shorter than 10 frames;
- interior births: tracks first reported after frame 30 with the box at least 5% of
  the frame inside every border (on a road filmed from above a vehicle enters at an
  edge, but in perspective a far vehicle is first detected mid-frame, so this is a
  weak signal of a lost track coming back under a new id);
- rebirths: a track born within 30 frames after another track's last report, its
  first box overlapping that last box at IoU >= 0.3 (a likely id switch);
- the share of detections at production vconf covered by a reported track box at
  IoU >= 0.5;
- tracker-only milliseconds per frame (detection excluded, DeepSORT's appearance
  features included).
Videos are re-decoded only for the DeepSORT arm, outside the timed region.

Usage:
  uv run --no-sync python scripts/bench_trackers.py \
      --dets evals/tracking/overhead_dets --videos /path/to/overhead
"""

import argparse
import pathlib
import sys
import time

import cv2
import numpy as np
from _tracking_bench import (
    ARMS,
    EVAL_DIR,
    PROD_VCONF,
    Arm,
    Sequence,
    TrackLog,
    environment,
    iou_matrix,
    load_sequence,
    run_arm,
    update_results,
)

SHORT_TRACK = 10
WARMUP_FRAMES = 30
REBIRTH_GAP = 30
REBIRTH_IOU = 0.3
BORDER_FRACTION = 0.05
COVER_IOU = 0.5


def decoded_frames(video: pathlib.Path, frame_index: np.ndarray):
    """Yield the BGR frames whose numbers are in frame_index, in order."""
    wanted = set(int(i) for i in frame_index)
    cap = cv2.VideoCapture(str(video))
    try:
        idx = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                return
            if idx in wanted:
                yield frame
            idx += 1
    finally:
        cap.release()


def track_stats(log: TrackLog) -> dict:
    """Per track id: frames reported, and the frame and box of its first and last report."""
    lengths: dict[int, int] = {}
    first: dict[int, tuple[int, np.ndarray]] = {}
    last: dict[int, tuple[int, np.ndarray]] = {}
    for i, (ids, boxes) in enumerate(zip(log.ids, log.boxes, strict=True)):
        for tid, box in zip(ids.tolist(), boxes, strict=True):
            lengths[tid] = lengths.get(tid, 0) + 1
            first.setdefault(tid, (i, box))
            last[tid] = (i, box)
    return {"lengths": lengths, "first": first, "last": last}


def interior(box: np.ndarray, size: tuple[int, int]) -> bool:
    """True when every edge of box is at least 5% of the frame inside the border."""
    h, w = size
    mx, my = BORDER_FRACTION * w, BORDER_FRACTION * h
    return box[0] >= mx and box[1] >= my and box[2] <= w - mx and box[3] <= h - my


def rebirths(stats: dict) -> int:
    """Count tracks born where another track ended shortly before: likely id switches.

    A birth counts when, within REBIRTH_GAP frames before it, a different track was
    last reported with a box overlapping the new track's first box at IoU >= 0.3.
    """
    ends = sorted((frame, tid, box) for tid, (frame, box) in stats["last"].items())
    count = 0
    for tid, (born, box) in stats["first"].items():
        if born < WARMUP_FRAMES:
            continue
        for frame, other, end_box in ends:
            if other == tid or frame >= born or frame < born - REBIRTH_GAP:
                continue
            if iou_matrix(box, end_box)[0, 0] >= REBIRTH_IOU:
                count += 1
                break
    return count


def coverage(seq: Sequence, log: TrackLog) -> tuple[int, int]:
    """Count detections >= vconf, and those with a reported track box at IoU >= 0.5."""
    total = covered = 0
    for i in range(seq.n_frames):
        dets, _, _ = seq.frame(i, PROD_VCONF)
        total += len(dets)
        if len(dets) and len(log.boxes[i]):
            covered += int(
                (iou_matrix(dets, log.boxes[i]).max(axis=1) >= COVER_IOU).sum()
            )
    return total, covered


def proxies(
    lengths: list[int],
    births_late: int,
    births_interior: int,
    reborn: int,
    dets: int,
    covered: int,
    ms: np.ndarray,
    errors: int,
    frames: int,
) -> dict:
    """Summarise one arm's proxies over one video or a pool of videos."""
    lens = np.asarray(lengths, dtype=float)
    n = len(lens)
    return {
        "frames": frames,
        "unique_ids": n,
        "ids_per_1000_frames": round(1000 * n / max(frames, 1), 2),
        "track_len_median": float(np.median(lens)) if n else 0.0,
        "track_len_p10": float(np.percentile(lens, 10)) if n else 0.0,
        "frac_tracks_lt_10": round(float((lens < SHORT_TRACK).mean()), 4) if n else 0.0,
        "births_after_warmup": births_late,
        "births_interior": births_interior,
        "frac_births_interior": round(births_interior / births_late, 4)
        if births_late
        else 0.0,
        "rebirths": reborn,
        "frac_rebirths": round(reborn / births_late, 4) if births_late else 0.0,
        "dets_at_vconf": dets,
        "frac_dets_covered": round(covered / dets, 4) if dets else 0.0,
        "ms_median": round(float(np.median(ms)), 4) if len(ms) else 0.0,
        "ms_p95": round(float(np.percentile(ms, 95)), 4) if len(ms) else 0.0,
        "ms_total": round(float(ms.sum()), 1),
        "errors": errors,
    }


def main() -> int:
    """Run every arm on every cached video; write the real_video section of results.json."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dets", type=pathlib.Path, default=EVAL_DIR / "overhead_dets")
    parser.add_argument("--videos", type=pathlib.Path, required=True)
    parser.add_argument("--arms", nargs="*", default=[a.name for a in ARMS])
    parser.add_argument(
        "--limit", type=int, default=0, help="first N videos only (smoke run)"
    )
    parser.add_argument("--names", nargs="*", default=[], help="only these video stems")
    parser.add_argument("--section", default="real_video")
    args = parser.parse_args()

    env = environment()
    arms: list[Arm] = [a for a in ARMS if a.name in args.arms]
    paths = sorted(args.dets.glob("*.npz"))
    if args.names:
        paths = [p for p in paths if p.stem in args.names]
    if args.limit:
        paths = paths[: args.limit]
    pooled = {
        a.name: {
            "lengths": [],
            "late": 0,
            "births": 0,
            "reborn": 0,
            "dets": 0,
            "covered": 0,
            "ms": [],
            "errors": 0,
            "frames": 0,
        }
        for a in arms
    }
    per_video: dict[str, dict] = {}
    started = time.time()
    for n, path in enumerate(paths, 1):
        seq = load_sequence(path)
        frame_index = np.load(path)["frame_index"]
        per_video[seq.name] = {}
        for arm in arms:
            frames = (
                decoded_frames(args.videos / f"{seq.name}.mov", frame_index)
                if arm.name == "deepsort"
                else None
            )
            log = run_arm(seq, arm, frames)
            stats = track_stats(log)
            lengths = list(stats["lengths"].values())
            late = [b for i, b in stats["first"].values() if i >= WARMUP_FRAMES]
            births = int(sum(interior(b, seq.size) for b in late))
            reborn = rebirths(stats)
            dets, covered = coverage(seq, log)
            per_video[seq.name][arm.name] = proxies(
                lengths,
                len(late),
                births,
                reborn,
                dets,
                covered,
                log.ms,
                log.errors,
                seq.n_frames,
            )
            pool = pooled[arm.name]
            pool["lengths"] += lengths
            pool["late"] += len(late)
            pool["births"] += births
            pool["reborn"] += reborn
            pool["dets"] += dets
            pool["covered"] += covered
            pool["ms"].append(log.ms)
            pool["errors"] += log.errors
            pool["frames"] += seq.n_frames
        print(
            f"[{n}/{len(paths)}] {seq.name} frames={seq.n_frames} "
            + " ".join(
                f"{a}={v['unique_ids']}ids/{v['ms_median']}ms"
                for a, v in per_video[seq.name].items()
            ),
            flush=True,
        )
    overall = {
        name: proxies(
            p["lengths"],
            p["late"],
            p["births"],
            p["reborn"],
            p["dets"],
            p["covered"],
            np.concatenate(p["ms"]) if p["ms"] else np.empty(0),
            p["errors"],
            p["frames"],
        )
        for name, p in pooled.items()
    }
    update_results(
        args.section,
        {
            "environment": env,
            "seconds": round(time.time() - started, 1),
            "videos": len(paths),
            "arms": {
                a.name: {"tracker": a.kind.value, "min_score": a.min_score}
                for a in arms
            },
            "definitions": {
                "short_track_frames": SHORT_TRACK,
                "border_fraction": BORDER_FRACTION,
                "birth_warmup_frames": WARMUP_FRAMES,
                "rebirth_gap_frames": REBIRTH_GAP,
                "rebirth_iou": REBIRTH_IOU,
                "cover_iou": COVER_IOU,
                "prod_vconf": PROD_VCONF,
            },
            "overall": overall,
            "per_video": per_video,
        },
    )
    for name, row in overall.items():
        print(name, row, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
