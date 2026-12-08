"""Count how often detect-first plate reads are empty, match whole-image OCR, or differ.

Input is the padding experiment CSV (one row per image x variant, variants `whole`
and `detect_x1..3`). A detect-first read that is non-empty but differs from the
whole-image read is a confident wrong answer, the failure an auto-routing endpoint
must avoid when it tries plate detection first.

Usage: uv run scripts/compare_detect_vs_whole.py exp_pad_clean.csv
"""

import csv
import sys
from collections import Counter, defaultdict


def tally(path: str) -> dict:
    """Tally detect-first outcomes against the whole-image read.

    Args:
        path: CSV with columns image, variant, fpo_clean, ppocr_clean.

    Returns:
        {variant: Counter(empty=, match=, wrong=)}.
    """
    reads = defaultdict(dict)
    with open(path, newline="") as fh:
        for r in csv.DictReader(fh):
            reads[r["image"]][r["variant"]] = r["ppocr_clean"] or r["fpo_clean"]
    out = {}
    for variant in ("detect_x1", "detect_x2", "detect_x3"):
        c = Counter()
        for by_variant in reads.values():
            got, ref = by_variant.get(variant, ""), by_variant.get("whole", "")
            c["empty" if not got else ("match" if got == ref else "wrong")] += 1
        out[variant] = c
    return out


if __name__ == "__main__":
    for variant, counts in tally(sys.argv[1]).items():
        print(variant, dict(counts))
