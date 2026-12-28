"""Time ByteTrack's matching: original lap + cython_bbox against the scipy + numpy port.

Micro: `linear_assignment`, `ious` and `iou_distance` on n x n inputs, the two
implementations timed in alternating rounds on the same inputs (median and range of
the rounds' per-call times, warm-up excluded). End to end: the service's ByteTrack
(built by `TrafficAnalysisService._init_tracker`) run over the cached real-video
detections once with each matching module, comparing the emitted track ids and
boxes frame by frame and timing every tracker call.

The original module is `git show 222228e:tracking/bytetrack/matching.py`; lap and
cython_bbox are not project dependencies, so run with uv's --with.

Usage:
  git show 222228e:tracking/bytetrack/matching.py > $TMPDIR/orig_matching.py
  uv run --no-sync --with lap --with cython-bbox python scripts/bench_bytetrack_matching.py \
      --original $TMPDIR/orig_matching.py
"""

import argparse
import itertools
import importlib.metadata
import pathlib
import sys
import time

import numpy as np
from _tracking_bench import (
    ARMS,
    EVAL_DIR,
    environment,
    load_sequence,
    run_arm,
    update_results,
)
from check_bytetrack_port import load_original

from tracking.bytetrack import byte_tracker
from tracking.bytetrack import matching as port
from tracking.bytetrack.basetrack import BaseTrack

SIZES = (5, 20, 50, 200)
ROUNDS = 7
WARMUP = 20
ROUND_SECONDS = 0.1
THRESH = 0.8


def tracker_like_boxes(
    rng: np.random.Generator, n: int
) -> tuple[np.ndarray, np.ndarray]:
    """n track boxes on a 1080 x 1920 frame and n detections: the tracks jittered, shuffled."""
    xy = rng.uniform(0, [900, 1600], size=(n, 2))
    wh = rng.uniform([120, 250], [260, 480], size=(n, 2))
    tracks = np.hstack([xy, xy + wh])
    dets = tracks + rng.normal(0, 8, size=tracks.shape)
    return tracks, dets[rng.permutation(n)]


def per_call_seconds(fn, args: tuple) -> float:
    """Seconds per call of fn(*args), from a loop long enough to time reliably."""
    for _ in range(WARMUP):
        fn(*args)
    calls = 1
    while True:
        t0 = time.perf_counter()
        for _ in range(calls):
            fn(*args)
        elapsed = time.perf_counter() - t0
        if elapsed >= ROUND_SECONDS:
            return elapsed / calls
        calls *= 2


def compare(name: str, n: int, orig_fn, port_fn, make_args) -> dict:
    """Alternate original and port for ROUNDS rounds; per-call microseconds of each."""
    times = {"original": [], "port": []}
    for r in range(ROUNDS):
        order = (
            (("original", orig_fn), ("port", port_fn))
            if r % 2 == 0
            else (("port", port_fn), ("original", orig_fn))
        )
        for side, fn in order:
            times[side].append(1e6 * per_call_seconds(fn, make_args()))
    row = {"op": name, "n": n, "rounds": ROUNDS}
    for side, values in times.items():
        row[side] = {
            "median_us": round(float(np.median(values)), 2),
            "min_us": round(min(values), 2),
            "max_us": round(max(values), 2),
        }
    row["port_over_original"] = round(
        row["port"]["median_us"] / row["original"]["median_us"], 2
    )
    print(row, flush=True)
    return row


def micro(orig) -> list[dict]:
    """Micro timings of every op at every size."""
    rng = np.random.default_rng(0)
    rows = []
    for n in SIZES:
        tracks, dets = tracker_like_boxes(rng, n)
        cost_iou = 1 - port.ious(tracks, dets)
        cost_uniform = rng.random((n, n))
        rows.append(
            compare(
                "linear_assignment[iou cost]",
                n,
                orig.linear_assignment,
                port.linear_assignment,
                lambda c=cost_iou: (c.copy(), THRESH),
            )
        )
        rows.append(
            compare(
                "linear_assignment[uniform cost]",
                n,
                orig.linear_assignment,
                port.linear_assignment,
                lambda c=cost_uniform: (c.copy(), THRESH),
            )
        )
        rows.append(
            compare("ious", n, orig.ious, port.ious, lambda t=tracks, d=dets: (t, d))
        )
        rows.append(
            compare(
                "iou_distance",
                n,
                orig.iou_distance,
                port.iou_distance,
                lambda t=tracks, d=dets: (list(t), list(d)),
            )
        )
    return rows


def run_with(module, seq, arm):
    """Run the service's ByteTrack over seq with byte_tracker using module for matching."""
    byte_tracker.matching = module
    BaseTrack._ids = itertools.count(1)
    try:
        return run_arm(seq, arm)
    finally:
        byte_tracker.matching = port


def differing_frames(a, b) -> int:
    """Frames whose emitted (id, box) rows differ between two TrackLogs."""
    diff = 0
    for ids_a, boxes_a, ids_b, boxes_b in zip(
        a.ids, a.boxes, b.ids, b.boxes, strict=True
    ):
        rows_a = sorted(zip(ids_a.tolist(), map(tuple, boxes_a.tolist()), strict=True))
        rows_b = sorted(zip(ids_b.tolist(), map(tuple, boxes_b.tolist()), strict=True))
        diff += rows_a != rows_b
    return diff


def end_to_end(orig, dets_dir: pathlib.Path, passes: int) -> dict:
    """Both matchings on every cached video for both ByteTrack feeds; identity and time."""
    arms = [a for a in ARMS if a.kind.value == "bytetrack"]
    paths = sorted(dets_dir.glob("*.npz"))
    out = {}
    for arm in arms:
        ms = {"original": [], "port": []}
        frames = differing = 0
        per_video_diff = {}
        for k, path in enumerate(paths):
            seq = load_sequence(path)
            for p in range(passes):
                first = (k + p) % 2 == 0
                order = (
                    (("original", orig), ("port", port))
                    if first
                    else (("port", port), ("original", orig))
                )
                logs = {side: run_with(module, seq, arm) for side, module in order}
                ms["original"].append(logs["original"].ms)
                ms["port"].append(logs["port"].ms)
                if p == 0:
                    d = differing_frames(logs["original"], logs["port"])
                    differing += d
                    frames += seq.n_frames
                    if d:
                        per_video_diff[seq.name] = d
                    errors = logs["original"].errors + logs["port"].errors
                    if errors:
                        raise SystemExit(f"{seq.name}: {errors} tracker errors")
        row = {
            "videos": len(paths),
            "frames": frames,
            "passes": passes,
            "differing_frames": differing,
            "videos_with_differences": per_video_diff,
        }
        for side, chunks in ms.items():
            all_ms = np.concatenate(chunks)
            row[side] = {
                "ms_per_frame_mean": round(float(all_ms.mean()), 4),
                "ms_per_frame_median": round(float(np.median(all_ms)), 4),
                "ms_per_frame_p95": round(float(np.percentile(all_ms, 95)), 4),
                "pass_totals_s": [
                    round(float(sum(c.sum() for c in chunks[p::passes])) / 1000, 3)
                    for p in range(passes)
                ],
            }
        row["port_over_original_mean"] = round(
            row["port"]["ms_per_frame_mean"] / row["original"]["ms_per_frame_mean"], 3
        )
        print(arm.name, row, flush=True)
        out[arm.name] = row
    return out


def main() -> int:
    """Run the micro and end-to-end comparisons; write the matching section of results.json."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--original", type=pathlib.Path, required=True)
    parser.add_argument("--dets", type=pathlib.Path, default=EVAL_DIR / "overhead_dets")
    parser.add_argument("--passes", type=int, default=3)
    parser.add_argument("--skip-micro", action="store_true")
    parser.add_argument("--section", default="matching")
    args = parser.parse_args()

    env = environment() | {
        "lap": importlib.metadata.version("lap"),
        "cython_bbox": importlib.metadata.version("cython-bbox"),
    }
    orig = load_original(args.original)
    started = time.time()
    result = {"environment": env, "thresh": THRESH}
    if not args.skip_micro:
        result["micro"] = micro(orig)
    result["end_to_end"] = end_to_end(orig, args.dets, args.passes)
    result["seconds"] = round(time.time() - started, 1)
    update_results(args.section, result)
    return 0


if __name__ == "__main__":
    sys.exit(main())
