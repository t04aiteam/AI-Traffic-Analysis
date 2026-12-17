"""Cache the production vehicle detector's boxes for a set of videos.

Runs the detector the way `TrafficAnalysisService.process_frame` does (same weight,
imgsz 640, BGR frames from cv2.VideoCapture, no class filter) but at a low
confidence floor, so the tracker benchmark can replay detections at any threshold
at or above it without running the detector again. One npz per video:

  frame_index  (F,)   int32    decoded frame number of each processed frame
  offsets      (F+1,) int64    detections of frame i are rows offsets[i]:offsets[i+1]
  boxes_xyxy   (D, 4) float32  frame pixels
  scores       (D,)   float32
  classes      (D,)   int16
  fps, size (height, width), stride

plus manifest.json with per-video frames, detections and detector seconds, the
device, weight file and sha256, imgsz, the confidence floor and production vconf.
Videos whose npz already exists with the same settings are skipped, so a killed run
resumes where it stopped. Files are written to a temporary name and renamed.

Usage:
  uv run --no-sync python scripts/cache_vehicle_detections.py \
      --glob '/path/to/overhead/IMG_*.mov' --exclude IMG_2047_first3s.mov \
      --out evals/tracking/overhead_dets --device mps --verify-frames 30
"""

import argparse
import glob
import hashlib
import json
import os
import pathlib
import platform
import sys
import time

import cv2
import numpy as np
import torch
from ultralytics import YOLO

ROOT = pathlib.Path(__file__).resolve().parents[1]
DEFAULT_WEIGHT = "weights/vehicle/vehicle_yolov9s_640_30oct2025.pt"
IMGSZ = 640
PROD_VCONF = 0.6
BOX_TOL_PX = 2.0
SCORE_TOL = 0.02


def sha256(path: pathlib.Path) -> str:
    """Hex sha256 of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def detect(model: YOLO, frame: np.ndarray, device: str, conf: float) -> tuple:
    """Run the detector on one BGR frame as process_frame does, at conf.

    Gives (boxes_xyxy float32 (n, 4), scores float32 (n,), classes int16 (n,)).
    """
    boxes = model(frame, verbose=False, imgsz=IMGSZ, device=device, conf=conf)[0].boxes
    boxes = boxes.cpu()
    return (
        boxes.xyxy.numpy().astype(np.float32).reshape(-1, 4),
        boxes.conf.numpy().astype(np.float32).reshape(-1),
        boxes.cls.numpy().astype(np.int16).reshape(-1),
    )


def frames(path: str, stride: int):
    """Yield (frame number, BGR frame) for every stride-th decoded frame."""
    cap = cv2.VideoCapture(path)
    try:
        idx = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                return
            if idx % stride == 0:
                yield idx, frame
            idx += 1
    finally:
        cap.release()


def match_error(a: tuple, b: tuple) -> dict:
    """Compare two (boxes, scores, classes) sets of one frame, box to nearest twin.

    Gives the count difference and the worst box-corner and score differences.
    """
    boxes_a, scores_a, _ = a
    boxes_b, scores_b, _ = b
    if len(boxes_a) != len(boxes_b):
        return {
            "count_diff": abs(len(boxes_a) - len(boxes_b)),
            "box": np.inf,
            "score": np.inf,
        }
    if len(boxes_a) == 0:
        return {"count_diff": 0, "box": 0.0, "score": 0.0}
    dist = np.abs(boxes_a[:, None, :] - boxes_b[None, :, :]).max(axis=2)
    nearest = dist.argmin(axis=1)
    return {
        "count_diff": 0,
        "box": float(dist[np.arange(len(boxes_a)), nearest].max()),
        "score": float(np.abs(scores_a - scores_b[nearest]).max()),
    }


def verify_device(
    model_dev: YOLO, model_cpu: YOLO, device: str, video: str, n: int
) -> dict:
    """Check that device boxes match CPU boxes on the first n frames of a video.

    Compared at the production threshold (what the trackers are fed) and at 0.1;
    gives the worst differences per threshold, and exits when vconf disagrees.
    """
    worst = {"frames": 0, "tolerance_px": BOX_TOL_PX, "tolerance_score": SCORE_TOL}
    for conf in (PROD_VCONF, 0.1):
        box_err = score_err = 0.0
        count_frames = 0
        for i, (_, frame) in enumerate(frames(video, 1)):
            if i >= n:
                break
            err = match_error(
                detect(model_dev, frame, device, conf),
                detect(model_cpu, frame, "cpu", conf),
            )
            if err["count_diff"]:
                count_frames += 1
                continue
            box_err = max(box_err, err["box"])
            score_err = max(score_err, err["score"])
        worst[f"conf_{conf}"] = {
            "max_box_diff_px": box_err,
            "max_score_diff": score_err,
            "frames_with_count_diff": count_frames,
        }
        worst["frames"] = n
    at_prod = worst[f"conf_{PROD_VCONF}"]
    ok = (
        at_prod["frames_with_count_diff"] == 0
        and at_prod["max_box_diff_px"] <= BOX_TOL_PX
        and at_prod["max_score_diff"] <= SCORE_TOL
    )
    worst["ok"] = ok
    print(f"device check {device} vs cpu: {json.dumps(worst)}", flush=True)
    if not ok:
        raise SystemExit(
            f"{device} boxes differ from CPU beyond tolerance; rerun with --device cpu"
        )
    return worst


def verify_floor(model: YOLO, device: str, video: str, n: int, floor: float) -> dict:
    """Check that detecting at the floor and keeping scores >= vconf equals detecting at vconf.

    NMS never lets a lower score suppress a higher one, so the two should agree; this
    proves it on the first n frames of a video, and exits when they do not.
    """
    worst = {"frames": n, "max_box_diff_px": 0.0, "frames_with_count_diff": 0}
    for i, (_, frame) in enumerate(frames(video, 1)):
        if i >= n:
            break
        boxes, scores, classes = detect(model, frame, device, floor)
        keep = scores >= PROD_VCONF
        err = match_error(
            (boxes[keep], scores[keep], classes[keep]),
            detect(model, frame, device, PROD_VCONF),
        )
        if err["count_diff"]:
            worst["frames_with_count_diff"] += 1
        else:
            worst["max_box_diff_px"] = max(worst["max_box_diff_px"], err["box"])
    worst["ok"] = (
        worst["frames_with_count_diff"] == 0 and worst["max_box_diff_px"] <= BOX_TOL_PX
    )
    print(
        f"floor check {floor} filtered vs {PROD_VCONF}: {json.dumps(worst)}", flush=True
    )
    if not worst["ok"]:
        raise SystemExit(
            "filtering the low-floor cache does not reproduce production detections"
        )
    return worst


def cache_video(
    model: YOLO, video: str, out: pathlib.Path, device: str, conf: float, stride: int
) -> dict:
    """Detect every stride-th frame of one video and write its npz atomically.

    Gives the manifest entry for the video.
    """
    cap = cv2.VideoCapture(video)
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    cap.release()
    frame_index, offsets, boxes, scores, classes = [], [0], [], [], []
    size = None
    seconds = 0.0
    for idx, frame in frames(video, stride):
        size = frame.shape[:2]
        t0 = time.perf_counter()
        b, s, c = detect(model, frame, device, conf)
        seconds += time.perf_counter() - t0
        frame_index.append(idx)
        boxes.append(b)
        scores.append(s)
        classes.append(c)
        offsets.append(offsets[-1] + len(b))
    tmp = out.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp,
        frame_index=np.asarray(frame_index, dtype=np.int32),
        offsets=np.asarray(offsets, dtype=np.int64),
        boxes_xyxy=np.concatenate(boxes) if boxes else np.empty((0, 4), np.float32),
        scores=np.concatenate(scores) if scores else np.empty((0,), np.float32),
        classes=np.concatenate(classes) if classes else np.empty((0,), np.int16),
        fps=np.float64(fps),
        size=np.asarray(size, dtype=np.int32),
        stride=np.int32(stride),
    )
    os.replace(tmp, out)
    return {
        "frames": len(frame_index),
        "detections": int(offsets[-1]),
        "detections_at_vconf": int(sum(int((s >= PROD_VCONF).sum()) for s in scores)),
        "seconds": round(seconds, 2),
        "fps": fps,
        "size": list(size) if size else None,
    }


def main() -> int:
    """Cache detections for every matching video; print one progress line per video."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--glob", required=True)
    parser.add_argument("--exclude", nargs="*", default=[])
    parser.add_argument(
        "--out", type=pathlib.Path, default=ROOT / "evals/tracking/overhead_dets"
    )
    parser.add_argument("--weight", type=pathlib.Path, default=ROOT / DEFAULT_WEIGHT)
    parser.add_argument("--conf-floor", type=float, default=0.1)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--verify-frames", type=int, default=30)
    args = parser.parse_args()

    videos = [
        v
        for v in sorted(glob.glob(args.glob))
        if pathlib.Path(v).name not in args.exclude
    ]
    if not videos:
        raise SystemExit(f"no videos match {args.glob}")
    args.out.mkdir(parents=True, exist_ok=True)
    manifest_path = args.out / "manifest.json"
    settings = {
        "weight": str(
            args.weight.relative_to(ROOT)
            if args.weight.is_relative_to(ROOT)
            else args.weight
        ),
        "weight_sha256": sha256(args.weight),
        "imgsz": IMGSZ,
        "conf_floor": args.conf_floor,
        "prod_vconf": PROD_VCONF,
        "stride": args.stride,
        "device": args.device,
    }
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    if manifest.get("settings", {}) | {"device": args.device} != settings:
        manifest = {"settings": settings, "videos": {}}
    manifest["settings"] = settings
    manifest["environment"] = {
        "machine": platform.machine(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "opencv": cv2.__version__,
        "numpy": np.__version__,
    }

    model = YOLO(str(args.weight), task="detect")
    model.to(args.device)
    if args.device != "cpu" and "device_check" not in manifest:
        cpu_model = YOLO(str(args.weight), task="detect")
        cpu_model.to("cpu")
        manifest["device_check"] = verify_device(
            model, cpu_model, args.device, videos[0], args.verify_frames
        )
        del cpu_model

    if "floor_check" not in manifest:
        manifest["floor_check"] = verify_floor(
            model, args.device, videos[0], args.verify_frames, args.conf_floor
        )
    for n, video in enumerate(videos, 1):
        name = pathlib.Path(video).stem
        out = args.out / f"{name}.npz"
        if out.exists() and name in manifest["videos"]:
            print(f"[{n}/{len(videos)}] {name} cached, skip", flush=True)
            continue
        entry = cache_video(
            model, video, out, args.device, args.conf_floor, args.stride
        )
        entry["device"] = args.device
        manifest["videos"][name] = entry
        tmp = manifest_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(manifest, indent=1))
        os.replace(tmp, manifest_path)
        print(
            f"[{n}/{len(videos)}] {name} frames={entry['frames']} dets={entry['detections']} "
            f"{1000 * entry['seconds'] / max(entry['frames'], 1):.1f} ms/frame",
            flush=True,
        )
    total = manifest["videos"].values()
    print(
        f"done videos={len(manifest['videos'])} frames={sum(v['frames'] for v in total)} "
        f"dets={sum(v['detections'] for v in total)}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
