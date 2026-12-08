"""Count a person's checks from review.html's exported CSV; print counts only, no plate text.

Usage:
  uv run scripts/grade_plate_review.py ~/Downloads/plate-review-checked.csv
"""

import argparse
import csv
from collections import Counter


def grade(rows: list) -> dict:
    """Tally checks per set and overall, over rows where the API returned a plate.

    Args:
        rows: dicts with keys set, api_plate, check.

    Returns:
        {set name or "all": Counter of check values ("correct", "wrong", "unsure", "unchecked"), plus "no_plate"}.
    """
    out: dict = {}
    for r in rows:
        for k in (r["set"], "all"):
            c = out.setdefault(k, Counter())
            c["no_plate" if not r["api_plate"] else (r["check"] or "unchecked")] += 1
    return out


def main() -> None:
    """Print one line of counts per set."""
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    with open(ap.parse_args().csv, newline="") as f:
        res = grade(list(csv.DictReader(f)))
    for k, c in res.items():
        judged = c["correct"] + c["wrong"]
        acc = f"{c['correct'] / judged:.1%}" if judged else "n/a"
        print(
            f"{k:8} correct={c['correct']} wrong={c['wrong']} unsure={c['unsure']} "
            f"unchecked={c['unchecked']} no_plate={c['no_plate']}  accuracy(correct/judged)={acc}"
        )


if __name__ == "__main__":
    main()
