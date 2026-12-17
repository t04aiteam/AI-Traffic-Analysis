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
import json
import os
import pathlib
import statistics
import sys
import time
from typing import Callable

import cv2

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
from eval_plates_auto import graded_images, load_gt  # noqa: E402
from paddleocr import PaddleOCR, TextDetection  # noqa: E402
from utils.plate_router import read_plate  # noqa: E402
from utils.traffic_analysis import (  # noqa: E402
    PPOCR_DET_LONG_SIDE_PX,
    fpo_text_and_confidence,
    ppocr_text_and_confidence,
)

DET = "PP-OCRv6_medium_det"
CSV_PATH = ROOT / "evals" / "plates_auto" / "time_det_cap.csv"
JSON_PATH = CSV_PATH.with_suffix(".json")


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


def summarize(rows: list) -> dict:
    """Per-cap accuracy and timing, with the cap the service ships.

    Args:
        rows: one dict per image and cap, as written to the CSV.

    Returns:
        The benchmark artifact: shipped cap and, per cap, exact count, timing medians
        and the images read wrongly.
    """
    caps = {}
    for cap in sorted({int(r["cap"]) for r in rows}):
        rs = [r for r in rows if int(r["cap"]) == cap]
        caps[str(cap)] = {
            "images": len(rs),
            "exact": sum(r["exact"] for r in rs),
            "det_median_s": round(statistics.median(r["det_sec"] for r in rs), 3),
            "full_median_s": round(statistics.median(r["full_sec"] for r in rs), 3),
            "full_total_s": round(sum(r["full_sec"] for r in rs), 1),
            "wrong": [r["image"] for r in rs if not r["exact"]],
        }
    return {"shipped_cap_px": PPOCR_DET_LONG_SIDE_PX, "caps": caps}


def load_rows(path: pathlib.Path) -> list:
    """Read a CSV this script wrote.

    Args:
        path: the CSV.

    Returns:
        Rows with numeric and boolean fields converted.
    """
    with open(path, newline="") as fh:
        return [
            {
                **r,
                "cap": int(r["cap"]),
                "det_sec": float(r["det_sec"]),
                "full_sec": float(r["full_sec"]),
                "exact": r["exact"] == "True",
            }
            for r in csv.DictReader(fh)
        ]


def write_summary(rows: list) -> int:
    """Print and save the per-cap summary next to the CSV.

    Args:
        rows: one dict per image and cap.

    Returns:
        Exit code 0.
    """
    summary = summarize(rows)
    for cap, s in summary["caps"].items():
        print(
            f"cap={cap}: exact={s['exact']}/{s['images']} "
            f"det_median={s['det_median_s']:.2f}s full_median={s['full_median_s']:.2f}s "
            f"full_total={s['full_total_s']:.0f}s"
        )
    JSON_PATH.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"json: {JSON_PATH}")
    return 0


def main() -> int:
    """Print per-cap timing and accuracy, write a CSV and a JSON summary.

    Returns:
        Exit code 0, or 1 when no graded image was found.
    """
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", nargs="?")
    ap.add_argument(
        "--caps", type=int, nargs="+", default=[PPOCR_DET_LONG_SIDE_PX, 640, 480]
    )
    ap.add_argument(
        "--summarize-csv",
        action="store_true",
        help="rebuild the JSON from the existing CSV without timing anything",
    )
    a = ap.parse_args()
    if a.summarize_csv:
        return write_summary(load_rows(CSV_PATH))
    if not a.folder:
        ap.error("folder is required unless --summarize-csv")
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
        fast_text, fast_conf = fpo_text_and_confidence(preds)
        fast = {"text": fast_text, "confidence": fast_conf}
        for cap in a.caps:
            _, det_sec = best_of(
                lambda: det.predict(img, limit_side_len=cap, limit_type="max")
            )
            res, full_sec = best_of(
                lambda: ocr.predict(
                    img, text_det_limit_side_len=cap, text_det_limit_type="max"
                )
            )
            ppocr_text, ppocr_conf = ppocr_text_and_confidence(res)
            ppocr = {"text": ppocr_text, "confidence": ppocr_conf}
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
    with open(CSV_PATH, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"csv: {CSV_PATH}")
    return write_summary(rows)


if __name__ == "__main__":
    sys.exit(main())
