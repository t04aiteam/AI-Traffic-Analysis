"""Compare per-label time between two eval_plates_auto.py CSVs, on the images both ran.

Usage:
  uv run scripts/compare_eval_runs.py evals/plates_auto/stage_OLD.csv evals/plates_auto/stage_NEW.csv
"""

import argparse
import csv
import statistics
import sys


def load(path: str) -> dict:
    """Load successful eval rows keyed by (label, image).

    Failed requests and 'error' items are dropped: their time is time-to-failure.

    Args:
        path: eval CSV.

    Returns:
        {(label, image): seconds}.
    """
    with open(path) as fh:
        return {
            (r["label"], r["image"]): float(r["sec"])
            for r in csv.DictReader(fh)
            if r["status"] == "200" and r["route"] != "error"
        }


def compare(old: dict, new: dict) -> dict:
    """Median and total seconds per label over the images both runs share.

    Args:
        old: rows from load() for the earlier run.
        new: rows from load() for the later run.

    Returns:
        {label: {n, old_median, new_median, old_total, new_total}}.
    """
    out = {}
    common = old.keys() & new.keys()
    for label in sorted({k[0] for k in common}):
        keys = [k for k in common if k[0] == label]
        o, n = [old[k] for k in keys], [new[k] for k in keys]
        out[label] = {
            "n": len(keys),
            "old_median": statistics.median(o),
            "new_median": statistics.median(n),
            "old_total": sum(o),
            "new_total": sum(n),
        }
    return out


def main() -> int:
    """Print the comparison.

    Returns:
        Exit code 0.
    """
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("old", help="earlier eval CSV")
    ap.add_argument("new", help="later eval CSV")
    a = ap.parse_args()
    for label, s in compare(load(a.old), load(a.new)).items():
        print(
            f"{label}: n={s['n']} median {s['old_median']:.2f}s -> {s['new_median']:.2f}s, "
            f"total {s['old_total']:.0f}s -> {s['new_total']:.0f}s"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
