"""The tracker benchmark's synthetic generator and harness (scripts/synth_tracking.py)."""

import dataclasses
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "scripts"))

from _tracking_bench import ARMS, iou_matrix, run_arm  # noqa: E402
from synth_tracking import SCENARIOS, generate  # noqa: E402

CLEAN = dataclasses.replace(next(s for s in SCENARIOS if s.name == "clean"), frames=300)
MIXED = dataclasses.replace(next(s for s in SCENARIOS if s.name == "mixed"), frames=300)


def test_same_seed_gives_the_same_sequence_and_another_seed_does_not():
    a, b, c = generate(MIXED, 3), generate(MIXED, 3), generate(MIXED, 4)
    assert np.array_equal(a.seq.boxes, b.seq.boxes)
    assert np.array_equal(a.gt_ids, b.gt_ids)
    assert not np.array_equal(a.seq.boxes[:50], c.seq.boxes[:50])


def test_clean_detections_are_the_ground_truth_boxes():
    synth = generate(CLEAN, 0)
    assert np.array_equal(synth.seq.offsets, synth.gt_offsets)
    assert np.allclose(synth.seq.boxes, synth.gt_boxes, atol=1e-3)
    assert (synth.seq.scores >= 0.65).all()


def test_mixed_has_low_scores_and_misses_for_bytetracks_second_pass():
    synth = generate(MIXED, 0)
    true_low = ((synth.seq.scores >= 0.1) & (synth.seq.scores < 0.4)).sum()
    assert true_low > 0.05 * len(synth.seq.scores)
    assert len(synth.seq.scores) < len(synth.gt_ids) + 0.5 * CLEAN.frames


def test_bytetrack_keeps_one_id_per_vehicle_on_clean_data():
    synth = generate(CLEAN, 0)
    log = run_arm(synth.seq, next(a for a in ARMS if a.name == "bytetrack"))
    ids_per_vehicle: dict[int, set[int]] = {}
    for i in range(synth.seq.n_frames):
        lo, hi = synth.gt_offsets[i], synth.gt_offsets[i + 1]
        if hi == lo or not len(log.boxes[i]):
            continue
        iou = iou_matrix(synth.gt_boxes[lo:hi], log.boxes[i])
        for g, row in zip(synth.gt_ids[lo:hi], iou, strict=True):
            if row.max() >= 0.5:
                ids_per_vehicle.setdefault(int(g), set()).add(
                    int(log.ids[i][row.argmax()])
                )
    assert ids_per_vehicle
    assert all(len(ids) == 1 for ids in ids_per_vehicle.values())
    assert log.errors == 0


def test_results_cite_commits_reachable_from_head() -> None:
    """Interrogate 2026-12-17: results.json cited a feature-branch commit lost after the squash."""
    import json
    import pathlib
    import subprocess

    root = pathlib.Path(__file__).resolve().parents[1]
    text = (root / "evals/tracking/results.json").read_text()
    commits = set()

    def walk(node: object) -> None:
        if isinstance(node, dict):
            if isinstance(node.get("commit"), str):
                commits.add(node["commit"].removesuffix("-dirty"))
            for v in node.values():
                walk(v)
        elif isinstance(node, list):
            for v in node:
                walk(v)

    walk(json.loads(text))
    assert commits
    for c in commits:
        r = subprocess.run(["git", "-C", str(root), "merge-base", "--is-ancestor", c, "HEAD"])
        assert r.returncode == 0, f"{c} is not in HEAD's history"
