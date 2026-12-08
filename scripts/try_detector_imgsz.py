"""Does a smaller plate-detector input size let the crop step read close-ups?

The plate detector runs at imgsz 1280, tuned for street photos where plates are small.
On a close-up the plate fills the frame and the detector misses it or boxes a label.
For each graded front view (synthetic test data) and each imgsz, runs the detector,
reads every box with both engines (production `read_plate`), and grades the best box
(highest detector confidence, as `best_plate` does) against the ground truth.

Usage:
  uv run scripts/try_detector_imgsz.py ~/Downloads/lipla-ocr-postman/test-data --imgsz 1280 640 320
"""

import argparse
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


def crop_reads(img: np.ndarray, imgsz: int) -> list:
    """Detect plates at imgsz and read each box.

    Args:
        img: BGR image.
        imgsz: detector input size.

    Returns:
        (detector confidence, plate) per box.
    """
    det = svc.plate_detector(
        img, verbose=False, imgsz=imgsz, device=svc.opts.device, conf=svc.opts.pconf
    )[0]
    out = []
    for b in det.boxes:
        x1, y1, x2, y2 = b.xyxy[0].cpu().numpy().astype(int)
        crop = img[max(0, y1) : y2, max(0, x1) : x2]
        if crop.size == 0:
            continue
        ft, fc = svc._ocr_plates_fpo(crop)
        pt, pc = svc._ocr_plates_ppocr(crop)
        plate = read_plate(
            {"text": ft, "confidence": fc}, {"text": pt, "confidence": pc}
        )
        out.append((float(b.conf[0]), plate))
    return out


def main() -> int:
    """Print exact/wrong/empty and timing per imgsz, write a CSV.

    Returns:
        Exit code 0, or 1 when no graded image was found.
    """
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--imgsz", type=int, nargs="+", default=[1280, 640, 320])
    a = ap.parse_args()
    root = pathlib.Path(a.folder).expanduser()
    gt = load_gt(str(ROOT / "scripts" / "eval_data" / "plate_text_front45.csv"))
    svc._ensure_dual_ocr()
    rows = []
    for key, truth, path in graded_images(root, gt):
        img = cv2.imread(str(path))
        for size in a.imgsz:
            t = time.perf_counter()
            reads = crop_reads(img, size)
            sec = time.perf_counter() - t
            found = [r for r in reads if r[1]]
            plate = max(found)[1] if found else ""
            rows.append(
                {
                    "image": key,
                    "imgsz": size,
                    "boxes": len(reads),
                    "plate": plate,
                    "result": "empty"
                    if not plate
                    else ("exact" if plate == truth else "wrong"),
                    "sec": round(sec, 2),
                }
            )
        print(
            key,
            [(r["imgsz"], r["result"], r["sec"]) for r in rows[-len(a.imgsz) :]],
            flush=True,
        )
    if not rows:
        print("no graded image found")
        return 1
    out = ROOT / "evals" / "plates_auto" / "try_detector_imgsz.csv"
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for size in a.imgsz:
        rs = [r for r in rows if r["imgsz"] == size]
        res = [r["result"] for r in rs]
        print(
            f"imgsz={size}: exact={res.count('exact')} wrong={res.count('wrong')} "
            f"empty={res.count('empty')} median={statistics.median(r['sec'] for r in rs):.2f}s"
        )
    print(f"csv: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
