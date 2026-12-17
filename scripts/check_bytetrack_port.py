"""Check the scipy/numpy matching port against the original lap/cython_bbox module.

The original `tracking/bytetrack/matching.py` (commit 222228e) imports `lap` and
`cython_bbox`, which are not project dependencies, so this runs as a one-off script
and not in the test suite. It loads the original source from a file, shims the
`np.float` alias that numpy 1.24 removed, and compares the original and the port on
random synthetic inputs: `linear_assignment` (same matches and unmatched sets; on
cost ties, the same total cost) and `ious` / `iou_distance` (same values).

Usage:
  git show 222228e:tracking/bytetrack/matching.py > $TMPDIR/orig_matching.py
  uv run --no-sync --with lap --with cython-bbox scripts/check_bytetrack_port.py \
      --original $TMPDIR/orig_matching.py --trials 2000
"""

import argparse
import importlib.util
import pathlib
import sys
import types

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tracking.bytetrack import matching as port  # noqa: E402

THRESHOLDS = (0.2, 0.5, 0.7, 0.8, 0.9)


def load_original(path: pathlib.Path) -> types.ModuleType:
    """Import the original source as a submodule of tracking.bytetrack.

    Needs lap and cython_bbox installed, and shims np.float on numpy 1.24 and later.
    """
    if not hasattr(np, "float"):
        np.float = float
    source = path.read_text(encoding="utf-8")
    spec = importlib.util.spec_from_loader(
        "tracking.bytetrack.orig_matching", loader=None
    )
    module = importlib.util.module_from_spec(spec)
    module.__package__ = "tracking.bytetrack"
    exec(compile(source, str(path), "exec"), module.__dict__)  # noqa: S102
    return module


def total_cost(cost: np.ndarray, thresh: float, matches: np.ndarray) -> float:
    """Score a matching with lapjv's extended objective.

    That is the matched cost plus thresh / 2 for each unmatched row and column.
    """
    n, m = cost.shape
    matched = sum(cost[r, c] for r, c in matches)
    return matched + (n + m - 2 * len(matches)) * thresh / 2


def as_sets(result: tuple) -> tuple:
    """Turn (matches, unmatched_a, unmatched_b) into (pair set, row set, col set)."""
    matches, un_a, un_b = result
    pairs = {(int(r), int(c)) for r, c in np.asarray(matches).reshape(-1, 2)}
    return pairs, {int(i) for i in un_a}, {int(i) for i in un_b}


def check_assignment(
    orig: types.ModuleType, rng: np.random.Generator, trials: int
) -> dict:
    """Compare linear_assignment on random cost matrices, a third of them tied.

    Returns counts of exact agreement, agreement up to a cost tie, and mismatches.
    """
    counts = {"exact": 0, "tie_equal_cost": 0, "mismatch": 0}
    for trial in range(trials):
        n, m = rng.integers(0, 9, size=2)
        cost = rng.random((n, m))
        if trial % 3 == 0:
            cost = np.round(cost, 1)
        thresh = float(rng.choice(THRESHOLDS))
        a = orig.linear_assignment(cost.copy(), thresh)
        b = port.linear_assignment(cost.copy(), thresh)
        if as_sets(a) == as_sets(b):
            counts["exact"] += 1
            continue
        pairs_a = np.array(sorted(as_sets(a)[0])).reshape(-1, 2)
        pairs_b = np.array(sorted(as_sets(b)[0])).reshape(-1, 2)
        cost_a = total_cost(cost, thresh, pairs_a)
        cost_b = total_cost(cost, thresh, pairs_b)
        counts["tie_equal_cost" if np.isclose(cost_a, cost_b) else "mismatch"] += 1
    return counts


def random_boxes(rng: np.random.Generator, n: int) -> np.ndarray:
    """Draw n tlbr boxes on a small canvas so many overlap, some zero-area."""
    xy = rng.integers(0, 60, size=(n, 2)).astype(float)
    wh = rng.integers(0, 40, size=(n, 2)).astype(float)
    if rng.random() < 0.5:
        xy = xy + rng.random((n, 2))
        wh = wh + rng.random((n, 2))
    return np.hstack([xy, xy + wh])


def check_ious(orig: types.ModuleType, rng: np.random.Generator, trials: int) -> dict:
    """Compare ious and iou_distance on random box sets.

    Returns how many trials were bit-exact and the largest absolute difference.
    """
    exact = 0
    worst = 0.0
    for _ in range(trials):
        a = random_boxes(rng, int(rng.integers(1, 15)))
        b = random_boxes(rng, int(rng.integers(1, 15)))
        dist_orig = orig.iou_distance(list(a), list(b))
        dist_port = port.iou_distance(list(a), list(b))
        diff = max(
            np.abs(orig.ious(a, b) - port.ious(a, b)).max(),
            np.abs(dist_orig - dist_port).max(),
        )
        exact += int(diff == 0.0)
        worst = max(worst, float(diff))
    return {"bit_exact": exact, "trials": trials, "max_abs_diff": worst}


def main() -> int:
    """Run both comparisons and print the counts; exit 1 on any disagreement."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--original", type=pathlib.Path, required=True)
    parser.add_argument("--trials", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    orig = load_original(args.original)
    rng = np.random.default_rng(args.seed)
    assignment = check_assignment(orig, rng, args.trials)
    ious = check_ious(orig, rng, args.trials)
    print(f"linear_assignment {assignment}")
    print(f"ious/iou_distance {ious}")
    ok = assignment["mismatch"] == 0 and ious["max_abs_diff"] < 1e-12
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
