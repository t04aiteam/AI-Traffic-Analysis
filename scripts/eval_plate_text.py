"""Score pick_plate on recorded raw OCR outputs (whole-image rows of an experiment CSV).

Usage: uv run --no-project scripts/eval_plate_text.py <exp_pad_clean.csv> [min_rate]
The CSV has columns image, variant, fpo_raw, ppocr_raw (from the 2026-11-26 run on the
45 lipla-ocr front views). Exits 1 when the plate rate is below min_rate (default 0.95).
"""

import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils.plate_text import clean_plate, pick_plate  # noqa: E402


def main() -> int:
    """Print per-engine and combined plate rates; return a process exit code.

    Returns:
        0 when the combined rate meets the threshold, else 1.
    """
    rows = [
        r
        for r in csv.DictReader(open(sys.argv[1], encoding="utf-8"))
        if r["variant"] == "whole"
    ]
    min_rate = float(sys.argv[2]) if len(sys.argv) > 2 else 0.95
    n = len(rows)
    ppo = sum(bool(clean_plate(r["ppocr_raw"])) for r in rows)
    fast = sum(bool(clean_plate(r["fpo_raw"])) for r in rows)
    picked = [pick_plate(r["fpo_raw"], r["ppocr_raw"]) for r in rows]
    rate = sum(map(bool, picked)) / n
    print(
        f"images={n} ppocr_clean={ppo} fast_clean={fast} plate={sum(map(bool, picked))} rate={rate:.3f}"
    )
    for r, p in zip(rows, picked):
        if not p:
            print("  no plate:", r["image"], repr(r["ppocr_raw"]))
    return 0 if rate >= min_rate else 1


if __name__ == "__main__":
    sys.exit(main())
