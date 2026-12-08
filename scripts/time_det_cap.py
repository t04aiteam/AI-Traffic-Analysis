"""Time the whole-image PP-OCR read at several text-detection size caps, and check accuracy.

For each graded front view (synthetic test data), runs the production PP-OCR pipeline
(`utils/traffic_analysis.py` settings) with `text_det_limit_side_len` = each cap, plus the
detection model alone, so the time splits into "find text" and "read text". The plate
is picked with the production `read_plate` (fast-plate-ocr read once, same for every cap)
and graded against `plate_text_front45.csv`. Each timing is the faster of 2 runs.

Usage:
  uv run scripts/time_det_cap.py ~/Downloads/lipla-ocr-postman/test-data --caps 960 640 480
"""

import argparse
import csv
import os
import pathlib
import statistics
import sys
import time
from typing import Callable

import cv2
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
from eval_plates_auto import graded_images, load_gt  # noqa: E402
from paddleocr import PaddleOCR, TextDetection  # noqa: E402
from utils.plate_router import read_plate  # noqa: E402

DET = "PP-OCRv6_medium_det"


def best_of(fn: Callable[[], object], n: int = 2) -> tuple:
    """Run fn n times; return the last result and the fastest time.

    Args:
        fn: zero-argument callable.
        n: number of runs.

    Returns:
        (result, seconds).
    """
    best, out = float("inf"), None
    for _ in range(n):
        t = time.perf_counter()
        out = fn()
        best = min(best, time.perf_counter() - t)
    return out, best


def main() -> int:
    """Print per-cap timing and accuracy, write a CSV.

    Returns:
        Exit code 0, or 1 when no graded image was found.
    """
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--caps", type=int, nargs="+", default=[960, 640])
    a = ap.parse_args()
    root = pathlib.Path(a.folder).expanduser()
    gt = load_gt(str(ROOT / "scripts" / "eval_data" / "plate_text_front45.csv"))

    from fast_plate_ocr import LicensePlateRecognizer

    fpo = LicensePlateRecognizer("cct-s-v2-global-model", device="cpu")
    ocr = PaddleOCR(
        text_detection_model_name=DET,
        text_recognition_model_name="PP-OCRv6_medium_rec",
        use_doc_orientation_classify=False,
        use_doc_unwarping=False,
        use_textline_orientation=False,
        enable_mkldnn=False,
        text_det_limit_type="max",
    )
    det = TextDetection(model_name=DET, enable_mkldnn=False)

    rows = []
    for key, truth, path in graded_images(root, gt):
        img = cv2.imread(str(path))
        preds = fpo.run(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), return_confidence=True)
        text = (getattr(preds[0], "plate", "") or "") if preds else ""
        probs = getattr(preds[0], "char_probs", None) if preds else None
        fast = {  # same confidence rule as TrafficAnalysisService._ocr_plates_fpo
            "text": text,
            "confidence": float(np.mean(probs[: len(text)]))
            if probs is not None and len(probs) and text
            else 0.0,
        }
        for cap in a.caps:
            _, det_sec = best_of(
                lambda: det.predict(img, limit_side_len=cap, limit_type="max")
            )
            res, full_sec = best_of(
                lambda: ocr.predict(
                    img, text_det_limit_side_len=cap, text_det_limit_type="max"
                )
            )
            texts = res[0].get("rec_texts", []) if res else []
            scores = res[0].get("rec_scores", []) if res else []
            ppocr = {
                "text": " ".join(texts),
                "confidence": float(sum(scores) / len(scores)) if scores else 0.0,
            }
            plate = read_plate(fast, ppocr)
            rows.append(
                {
                    "image": key,
                    "cap": cap,
                    "det_sec": round(det_sec, 3),
                    "full_sec": round(full_sec, 3),
                    "plate": plate,
                    "exact": plate == truth,
                }
            )
        print(
            key,
            [(r["cap"], r["full_sec"], r["exact"]) for r in rows[-len(a.caps) :]],
            flush=True,
        )

    if not rows:
        print("no graded image found")
        return 1
    out = ROOT / "evals" / "plates_auto" / "time_det_cap.csv"
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for cap in a.caps:
        rs = [r for r in rows if r["cap"] == cap]
        print(
            f"cap={cap}: exact={sum(r['exact'] for r in rs)}/{len(rs)} "
            f"det_median={statistics.median(r['det_sec'] for r in rs):.2f}s "
            f"full_median={statistics.median(r['full_sec'] for r in rs):.2f}s "
            f"full_total={sum(r['full_sec'] for r in rs):.0f}s"
        )
    print(f"csv: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
