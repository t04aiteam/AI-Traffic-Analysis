"""Explain what the crop step costs on close-ups, and why it reads no plate there.

For each graded front view (synthetic test data, plate text may be printed), times the
plate detector alone and the full crop step (detector + both OCR engines per box), and
reports box count, the largest box's share of the image, and whether any crop read
matched the ground truth.

Usage:
  uv run scripts/diag_closeup_crop_step.py ~/Downloads/lipla-ocr-postman/test-data
"""

import csv
import pathlib
import statistics
import sys
import time

import cv2
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from eval_plates_auto import graded_images, load_gt  # noqa: E402
from main import traffic_service as svc  # noqa: E402
from utils.plate_router import read_plate  # noqa: E402


def detect_only(img: "np.ndarray") -> list:
    """Run just the plate detector, the way detect_plates_dual_ocr calls it.

    Args:
        img: BGR image.

    Returns:
        Box xyxy lists.
    """
    det = svc.plate_detector(
        img,
        verbose=False,
        imgsz=getattr(svc.opts, "plate_imgsz", 1280),
        device=svc.opts.device,
        conf=svc.opts.pconf,
    )[0]
    return [b.xyxy[0].cpu().numpy().tolist() for b in det.boxes]


def main() -> int:
    """Print one row per image and a timing summary.

    Returns:
        Exit code 0, or 1 when no graded image was found.
    """
    root = pathlib.Path(sys.argv[1]).expanduser()
    gt = load_gt(str(ROOT / "scripts" / "eval_data" / "plate_text_front45.csv"))
    svc._ensure_dual_ocr()
    rows = []
    for key, truth, path in graded_images(root, gt):
        img = cv2.imread(str(path))
        h, w = img.shape[:2]
        t0 = time.perf_counter()
        boxes = detect_only(img)
        t1 = time.perf_counter()
        reads = svc.detect_plates_dual_ocr(img)
        t2 = time.perf_counter()
        share = max(
            ((x2 - x1) * (y2 - y1) / (w * h) for x1, y1, x2, y2 in boxes), default=0.0
        )
        plates = [read_plate(r["fpo"], r["ppocr"]) for r in reads]
        row = {
            "image": key,
            "size": f"{w}x{h}",
            "boxes": len(boxes),
            "max_box_share": round(share, 3),
            "detect_sec": round(t1 - t0, 2),
            "crop_step_sec": round(t2 - t1, 2),
            "crop_plates": "|".join(plates),
            "match": truth in plates,
            "ppocr_raw": "|".join(r["ppocr"]["text"] for r in reads),
        }
        rows.append(row)
        print(row, flush=True)
    if not rows:
        print("no graded image found")
        return 1
    out = ROOT / "evals" / "plates_auto" / "diag_closeup_crop_step.csv"
    with open(out, "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    print(
        f"n={len(rows)} with_box={sum(r['boxes'] > 0 for r in rows)} "
        f"match={sum(r['match'] for r in rows)} "
        f"detect_median={statistics.median(r['detect_sec'] for r in rows):.2f}s "
        f"crop_step_median={statistics.median(r['crop_step_sec'] for r in rows):.2f}s\ncsv: {out}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
