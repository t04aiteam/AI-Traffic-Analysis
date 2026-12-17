"""The scipy/numpy port of ByteTrack's matching helpers.

Failure modes covered:
1. linear_assignment returns a suboptimal or over-threshold match.
2. Empty or all-above-threshold cost matrices crash or mislabel unmatched rows.
3. Unmatched rows and columns are not the exact complement of the matches.
4. bbox IoU disagrees with the +1 pixel convention ByteTrack was tuned with, or
   divides by zero on empty and zero-area boxes.
"""

import ast
import pathlib

import numpy as np
import pytest

from tracking.bytetrack import matching


def _best_objective(cost: np.ndarray, thresh: float) -> float:
    """Brute-force the optimum of lapjv's extended problem.

    Every unmatched row or column costs thresh / 2, so a pair is worth matching
    only when its cost is below thresh.

    Args:
        cost: n x m cost matrix.
        thresh: matching threshold.

    Returns:
        Minimum over all partial matchings of matched cost plus unmatched penalty.
    """
    n, m = cost.shape
    best = (n + m) * thresh / 2

    def walk(row: int, used: frozenset, total: float, matched: int) -> None:
        nonlocal best
        if row == n:
            best = min(best, total + (n + m - 2 * matched) * thresh / 2)
            return
        walk(row + 1, used, total, matched)
        for col in range(m):
            if col not in used:
                walk(row + 1, used | {col}, total + cost[row, col], matched + 1)

    walk(0, frozenset(), 0.0, 0)
    return best


def _objective(cost: np.ndarray, thresh: float, matches: np.ndarray) -> float:
    """Score a returned matching with the same objective.

    Args:
        cost: n x m cost matrix.
        thresh: matching threshold.
        matches: k x 2 matched (row, col) pairs.

    Returns:
        Matched cost plus the unmatched penalty.
    """
    n, m = cost.shape
    matched_cost = sum(cost[r, c] for r, c in matches)
    return matched_cost + (n + m - 2 * len(matches)) * thresh / 2


@pytest.mark.parametrize("seed", range(40))
def test_linear_assignment_is_optimal(seed: int) -> None:
    """The matching reaches the brute-force optimum and respects the threshold.

    Args:
        seed: random seed.
    """
    rng = np.random.default_rng(seed)
    n, m = rng.integers(1, 6, size=2)
    cost = rng.random((n, m))
    thresh = float(rng.choice([0.2, 0.5, 0.8, 0.95]))

    matches, un_a, un_b = matching.linear_assignment(cost, thresh)

    assert _objective(cost, thresh, matches) == pytest.approx(
        _best_objective(cost, thresh)
    )
    assert all(cost[r, c] <= thresh for r, c in matches)
    assert len(set(matches[:, 0])) == len(matches) == len(set(matches[:, 1]))
    assert set(un_a) == set(range(n)) - set(matches[:, 0])
    assert set(un_b) == set(range(m)) - set(matches[:, 1])


def test_linear_assignment_all_above_threshold() -> None:
    """Nothing is matched and everything is returned unmatched."""
    cost = np.full((3, 2), 0.9)
    matches, un_a, un_b = matching.linear_assignment(cost, 0.5)
    assert matches.shape == (0, 2)
    assert sorted(un_a) == [0, 1, 2]
    assert sorted(un_b) == [0, 1]


@pytest.mark.parametrize("shape", [(0, 0), (0, 3), (4, 0)])
def test_linear_assignment_empty(shape: tuple) -> None:
    """An empty side leaves the other side unmatched.

    Args:
        shape: cost matrix shape.
    """
    matches, un_a, un_b = matching.linear_assignment(np.empty(shape), 0.8)
    assert matches.shape == (0, 2)
    assert sorted(un_a) == list(range(shape[0]))
    assert sorted(un_b) == list(range(shape[1]))


def test_linear_assignment_skips_infinite_costs() -> None:
    """Gated pairs (inf) are never matched, and the rest still pair up."""
    cost = np.array([[np.inf, 0.1], [0.2, np.inf]])
    matches, un_a, un_b = matching.linear_assignment(cost, 0.8)
    assert sorted(map(tuple, matches)) == [(0, 1), (1, 0)]
    assert len(un_a) == len(un_b) == 0


def _reference_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Straight loop of the +1 pixel IoU used by cython_bbox.

    Args:
        a: n x 4 tlbr boxes.
        b: m x 4 tlbr boxes.

    Returns:
        n x m IoU matrix.
    """
    out = np.zeros((len(a), len(b)))
    for i, p in enumerate(a):
        for j, q in enumerate(b):
            area_p = (p[2] - p[0] + 1) * (p[3] - p[1] + 1)
            area_q = (q[2] - q[0] + 1) * (q[3] - q[1] + 1)
            iw = min(p[2], q[2]) - max(p[0], q[0]) + 1
            ih = min(p[3], q[3]) - max(p[1], q[1]) + 1
            if iw > 0 and ih > 0:
                out[i, j] = iw * ih / (area_p + area_q - iw * ih)
    return out


def _random_boxes(rng: np.random.Generator, n: int) -> np.ndarray:
    """Draw tlbr boxes, some zero-area, in a small canvas so many overlap.

    Args:
        rng: random generator.
        n: box count.

    Returns:
        n x 4 float array.
    """
    xy = rng.integers(0, 50, size=(n, 2)).astype(float)
    wh = rng.integers(0, 30, size=(n, 2)).astype(float)
    return np.hstack([xy, xy + wh])


@pytest.mark.parametrize("seed", range(20))
def test_ious_match_reference(seed: int) -> None:
    """Vectorised IoU equals the loop on random boxes, zero-area ones included.

    Args:
        seed: random seed.
    """
    rng = np.random.default_rng(seed)
    a = _random_boxes(rng, int(rng.integers(1, 12)))
    b = _random_boxes(rng, int(rng.integers(1, 12)))
    np.testing.assert_allclose(matching.ious(a, b), _reference_iou(a, b), atol=1e-12)


@pytest.mark.parametrize("shape", [((0, 4), (3, 4)), ((2, 4), (0, 4)), ((0, 4), (0, 4))])
def test_ious_empty(shape: tuple) -> None:
    """Empty inputs give an empty matrix of the right shape.

    Args:
        shape: shapes of the two box arrays.
    """
    out = matching.ious(np.empty(shape[0]), np.empty(shape[1]))
    assert out.shape == (shape[0][0], shape[1][0])


def test_ious_accepts_lists_and_empty_lists() -> None:
    """Plain Python lists work, including empty ones."""
    assert matching.ious([], []).shape == (0, 0)
    out = matching.ious([[0, 0, 9, 9]], [[0, 0, 9, 9], [100, 100, 110, 110]])
    np.testing.assert_allclose(out, [[1.0, 0.0]])


def test_iou_distance_is_one_minus_iou() -> None:
    """iou_distance on raw arrays is 1 - IoU."""
    a = np.array([[0.0, 0.0, 9.0, 9.0]])
    b = np.array([[0.0, 0.0, 9.0, 9.0], [5.0, 0.0, 14.0, 9.0]])
    np.testing.assert_allclose(
        matching.iou_distance(a, b), 1 - _reference_iou(a, b), atol=1e-12
    )


def test_module_imports_only_installed_packages() -> None:
    """The port imports numpy and scipy, never lap or cython_bbox."""
    tree = ast.parse(pathlib.Path(matching.__file__).read_text(encoding="utf-8"))
    roots = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            roots |= {alias.name.split(".")[0] for alias in node.names}
        elif isinstance(node, ast.ImportFrom) and node.level == 0:
            roots.add((node.module or "").split(".")[0])
    assert roots <= {"numpy", "scipy"}, roots
