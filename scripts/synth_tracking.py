"""Score SORT, DeepSORT and ByteTrack against synthetic ground truth with motmetrics.

The generator draws an overhead road (1080 x 1920 portrait, 60 fps, like the real
clips) with vehicles that move at constant speed with gentle turns, traffic that
crosses the main flow (and occludes it), and a simulated detector with random
misses, misses under occlusion, box jitter, false positives and a low-score regime
in which a vehicle's true box scores 0.1 to 0.4 for a stretch of frames. Frames are
rendered as distinctly coloured, striped vehicle shapes on a textured road so
DeepSORT has appearance input; its re-id network was trained on real images (751
identities, the Market-1501 pedestrian set's size), not on these shapes, so it is
at a disadvantage here. The `clean` scenario turns every detector fault off and
checks that the scoring works (every tracker should be near perfect there).

No real data is read or written. Every sequence comes from a fixed seed. motmetrics
is imported only for scoring, so the generator works without it.

Usage:
  uv run --no-sync --with motmetrics python scripts/synth_tracking.py --seeds 0 1 2 3 4
"""

import argparse
import dataclasses
import sys
import time

import cv2
import numpy as np
import torch
from _tracking_bench import (
    ARMS,
    DSORT_WEIGHT,
    Sequence,
    environment,
    iou_matrix,
    run_arm,
    update_results,
)

HEIGHT, WIDTH = 1920, 1080
FPS = 60.0
MIN_VISIBLE = 0.3
MATCH_IOU = 0.5
LANES = ((0.2, 9.0), (0.4, 7.0), (0.6, 7.0), (0.8, 9.0))
METRICS = (
    "mota",
    "idf1",
    "num_switches",
    "num_fragmentations",
    "mostly_tracked",
    "mostly_lost",
    "num_unique_objects",
    "precision",
    "recall",
    "num_false_positives",
    "num_misses",
)


@dataclasses.dataclass(frozen=True)
class Scenario:
    """Knobs of the world and of the simulated detector."""

    name: str
    frames: int = 900
    spawn_rate: float = 0.035
    cross_share: float = 0.3
    miss_rate: float = 0.08
    occluded_miss_rate: float = 0.9
    jitter: float = 0.03
    fp_rate: float = 0.4
    hard_enter: float = 0.02
    hard_exit: float = 0.08
    occlusion_score_drop: float = 0.5


SCENARIOS = (
    Scenario("mixed"),
    Scenario(
        "clean",
        miss_rate=0.0,
        occluded_miss_rate=0.0,
        jitter=0.0,
        fp_rate=0.0,
        hard_enter=0.0,
        occlusion_score_drop=0.0,
    ),
)


@dataclasses.dataclass
class Vehicle:
    """A simulated vehicle: centre, heading, speed, turn rate, size, depth and look."""

    vid: int
    cx: float
    cy: float
    heading: float
    speed: float
    turn: float
    length: float
    width: float
    z: float
    color: tuple[int, int, int]
    stripes: int
    hard: bool = False
    entered: bool = False

    def corners(self) -> np.ndarray:
        """The four corners of the rotated body, (4, 2) float."""
        c, s = np.cos(self.heading), np.sin(self.heading)
        along = np.array([c, s]) * self.length / 2
        across = np.array([-s, c]) * self.width / 2
        centre = np.array([self.cx, self.cy])
        return np.array(
            [
                centre + along + across,
                centre + along - across,
                centre - along - across,
                centre - along + across,
            ]
        )


@dataclasses.dataclass(frozen=True)
class SynthSequence:
    """Detections as a Sequence plus the ground truth and what to draw per frame."""

    seq: Sequence
    gt_offsets: np.ndarray
    gt_ids: np.ndarray
    gt_boxes: np.ndarray
    drawings: list
    seed: int


def spawn(rng: np.random.Generator, vid: int, scenario: Scenario) -> Vehicle:
    """A new vehicle just outside an edge, heading into the frame."""
    hue = (vid * 0.618034) % 1.0
    hsv = np.uint8(
        [[[int(hue * 179), int(rng.uniform(150, 255)), int(rng.uniform(150, 255))]]]
    )
    color = tuple(int(x) for x in cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0])
    length, width = rng.uniform(300, 480), rng.uniform(150, 240)
    common = dict(
        vid=vid,
        speed=rng.uniform(5, 12),
        turn=rng.uniform(-0.0008, 0.0008),
        length=length,
        width=width,
        z=rng.random(),
        color=color,
        stripes=int(rng.integers(1, 4)),
    )
    if rng.random() < scenario.cross_share:
        from_left = rng.random() < 0.5
        return Vehicle(
            cx=-length / 2 if from_left else WIDTH + length / 2,
            cy=rng.uniform(0.25, 0.75) * HEIGHT,
            heading=0.0 if from_left else np.pi,
            **common,
        )
    lane, lane_speed = LANES[int(rng.integers(0, len(LANES)))]
    from_top = lane < 0.5
    common["speed"] = lane_speed * rng.uniform(0.9, 1.1)
    return Vehicle(
        cx=lane * WIDTH + rng.normal(0, 15),
        cy=-length / 2 if from_top else HEIGHT + length / 2,
        heading=np.pi / 2 if from_top else -np.pi / 2,
        **common,
    )


def clipped(box: np.ndarray) -> np.ndarray:
    """Box clipped to the frame."""
    return np.array(
        [max(box[0], 0), max(box[1], 0), min(box[2], WIDTH), min(box[3], HEIGHT)]
    )


def area(box: np.ndarray) -> float:
    """Area of an x1, y1, x2, y2 box, 0 when empty."""
    return max(box[2] - box[0], 0.0) * max(box[3] - box[1], 0.0)


def body(v: Vehicle) -> np.ndarray:
    """Axis-aligned box around a vehicle's rotated body, not clipped to the frame."""
    corners = v.corners()
    return np.array([*corners.min(axis=0), *corners.max(axis=0)])


def overlap(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Intersection box of two x1, y1, x2, y2 boxes (empty when they do not meet)."""
    return np.array(
        [max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])]
    )


def occluded_share(box: np.ndarray, others: list[np.ndarray]) -> float:
    """Largest share of box covered by any one of the boxes drawn above it."""
    worst = 0.0
    for other in others:
        worst = max(worst, area(overlap(box, other)) / max(area(box), 1.0))
    return worst


def generate(scenario: Scenario, seed: int) -> SynthSequence:
    """Simulate one sequence: world motion, ground truth and detector output."""
    rng = np.random.default_rng(seed)
    vehicles: list[Vehicle] = []
    next_id = 1
    offsets, boxes, scores = [0], [], []
    gt_offsets, gt_ids, gt_boxes = [0], [], []
    drawings = []
    for _ in range(scenario.frames):
        if rng.random() < scenario.spawn_rate:
            new = spawn(rng, next_id, scenario)
            if all(area(overlap(body(new), body(v))) == 0 for v in vehicles):
                vehicles.append(new)
                next_id += 1
        frame_boxes = []
        for v in vehicles:
            v.heading += v.turn
            v.cx += v.speed * np.cos(v.heading)
            v.cy += v.speed * np.sin(v.heading)
            full = body(v)
            visible = area(clipped(full)) / area(full)
            v.entered |= visible > 0
            frame_boxes.append((v, full, visible))
        vehicles = [v for v, _, vis in frame_boxes if vis > 0 or not v.entered]
        shown = [(v, full, vis) for v, full, vis in frame_boxes if vis > 0]
        drawings.append([(v.z, v.corners(), v.color, v.stripes) for v, _, _ in shown])
        frame_dets, frame_scores = [], []
        for v, full, vis in shown:
            box = clipped(full)
            if vis < MIN_VISIBLE:
                continue
            gt_ids.append(v.vid)
            gt_boxes.append(box)
            above = [clipped(f) for o, f, _ in shown if o.z > v.z]
            if v.hard:
                v.hard = rng.random() >= scenario.hard_exit
            else:
                v.hard = rng.random() < scenario.hard_enter
            occ = occluded_share(box, above)
            miss = scenario.occluded_miss_rate if occ > 0.5 else scenario.miss_rate
            if rng.random() < miss:
                continue
            size = np.array([box[2] - box[0], box[3] - box[1]] * 2)
            noisy = clipped(box + rng.normal(0, scenario.jitter, 4) * size)
            if area(noisy) <= 0:
                continue
            score = rng.uniform(0.1, 0.4) if v.hard else rng.uniform(0.65, 0.95)
            if occ > 0.2:
                score *= 1 - scenario.occlusion_score_drop * occ
            frame_dets.append(noisy)
            frame_scores.append(score)
        for _ in range(rng.poisson(scenario.fp_rate)):
            w, h = rng.uniform(80, 250, 2)
            x, y = rng.uniform(0, WIDTH - w), rng.uniform(0, HEIGHT - h)
            frame_dets.append(np.array([x, y, x + w, y + h]))
            frame_scores.append(
                rng.uniform(0.1, 0.5) if rng.random() < 0.8 else rng.uniform(0.5, 0.75)
            )
        boxes += frame_dets
        scores += frame_scores
        offsets.append(len(boxes))
        gt_offsets.append(len(gt_ids))
    seq = Sequence(
        name=f"{scenario.name}_seed{seed}",
        offsets=np.asarray(offsets, dtype=np.int64),
        boxes=np.asarray(boxes, dtype=np.float32).reshape(-1, 4),
        scores=np.asarray(scores, dtype=np.float32),
        classes=np.full(len(scores), 2, dtype=np.int16),
        size=(HEIGHT, WIDTH),
        fps=FPS,
    )
    return SynthSequence(
        seq,
        np.asarray(gt_offsets),
        np.asarray(gt_ids),
        np.asarray(gt_boxes).reshape(-1, 4),
        drawings,
        seed,
    )


def road(seed: int) -> np.ndarray:
    """A grey asphalt texture with dashed lane lines, fixed by seed."""
    rng = np.random.default_rng(10_000 + seed)
    noise = rng.normal(0, 12, (HEIGHT // 8, WIDTH // 8)).astype(np.float32)
    texture = cv2.resize(noise, (WIDTH, HEIGHT), interpolation=cv2.INTER_CUBIC)
    img = np.clip(95 + texture + rng.normal(0, 6, (HEIGHT, WIDTH)), 0, 255).astype(
        np.uint8
    )
    img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    for x in (0.3, 0.5, 0.7):
        for y in range(0, HEIGHT, 120):
            cv2.line(
                img, (int(x * WIDTH), y), (int(x * WIDTH), y + 60), (220, 220, 220), 6
            )
    return img


def render(synth: SynthSequence):
    """Yield the BGR frame of every step: vehicles drawn back to front over the road."""
    background = road(synth.seed)
    for items in synth.drawings:
        img = background.copy()
        for _, corners, color, stripes in sorted(items, key=lambda item: item[0]):
            cv2.fillPoly(img, [corners.astype(np.int32)], color)
            front, back = (corners[0] + corners[1]) / 2, (corners[2] + corners[3]) / 2
            glass = np.array(
                [
                    corners[0],
                    corners[1],
                    0.75 * corners[1] + 0.25 * corners[2],
                    0.75 * corners[0] + 0.25 * corners[3],
                ]
            )
            cv2.fillPoly(img, [glass.astype(np.int32)], tuple(c // 3 for c in color))
            for k in range(stripes):
                t = (k + 1) / (stripes + 1)
                a = corners[3] + t * (corners[2] - corners[3])
                b = corners[0] + t * (corners[1] - corners[0])
                cv2.line(
                    img,
                    tuple((0.6 * a + 0.4 * b).astype(int)),
                    tuple((0.4 * a + 0.6 * b).astype(int)),
                    (255, 255, 255),
                    8,
                )
            cv2.line(
                img,
                tuple(front.astype(int)),
                tuple(back.astype(int)),
                tuple(255 - c for c in color),
                3,
            )
        yield img


def score(synth: SynthSequence, ids: list[np.ndarray], boxes: list[np.ndarray]) -> dict:
    """motmetrics summary of one tracker run against the ground truth (IoU >= 0.5)."""
    import motmetrics as mm

    acc = mm.MOTAccumulator(auto_id=True)
    for i in range(synth.seq.n_frames):
        lo, hi = synth.gt_offsets[i], synth.gt_offsets[i + 1]
        gt = synth.gt_boxes[lo:hi]
        hyp = boxes[i]
        iou = iou_matrix(gt, hyp)
        dist = np.where(iou >= MATCH_IOU, 1 - iou, np.nan)
        acc.update(synth.gt_ids[lo:hi].tolist(), ids[i].tolist(), dist)
    summary = mm.metrics.create().compute(acc, metrics=list(METRICS), name="run")
    return {m: float(summary[m].iloc[0]) for m in METRICS}


def spread(values: list[float]) -> dict:
    """Mean, standard deviation, min and max of per-seed values."""
    arr = np.asarray(values, dtype=float)
    return {
        "mean": round(float(arr.mean()), 4),
        "std": round(float(arr.std(ddof=1)) if len(arr) > 1 else 0.0, 4),
        "min": round(float(arr.min()), 4),
        "max": round(float(arr.max()), 4),
    }


def reid_classes() -> int:
    """Number of identities the DeepSORT checkpoint's classifier was trained on."""
    state = torch.load(DSORT_WEIGHT, map_location="cpu", weights_only=True)["net_dict"]
    return int(state["classifier.4.weight"].shape[0])


def main() -> int:
    """Generate every scenario and seed, run every arm, write the synthetic section."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seeds", type=int, nargs="*", default=[0, 1, 2, 3, 4])
    parser.add_argument("--scenarios", nargs="*", default=[s.name for s in SCENARIOS])
    parser.add_argument(
        "--frames", type=int, default=0, help="override frames per sequence (smoke run)"
    )
    parser.add_argument("--section", default="synthetic")
    args = parser.parse_args()

    env = environment()
    started = time.time()
    out: dict = {}
    for scenario in (s for s in SCENARIOS if s.name in args.scenarios):
        if args.frames:
            scenario = dataclasses.replace(scenario, frames=args.frames)
        per_seed: dict[str, dict] = {arm.name: {} for arm in ARMS}
        ms: dict[str, list] = {arm.name: [] for arm in ARMS}
        gt_stats = []
        for seed in args.seeds:
            synth = generate(scenario, seed)
            gt_stats.append(
                {
                    "seed": seed,
                    "objects": len(set(synth.gt_ids.tolist())),
                    "gt_boxes": len(synth.gt_ids),
                    "detections": len(synth.seq.scores),
                    "detections_at_vconf": int((synth.seq.scores >= 0.6).sum()),
                }
            )
            for arm in ARMS:
                log = run_arm(
                    synth.seq, arm, render(synth) if arm.name == "deepsort" else None
                )
                per_seed[arm.name][seed] = score(synth, log.ids, log.boxes) | {
                    "errors": log.errors
                }
                ms[arm.name].append(log.ms)
            print(
                f"{scenario.name} seed {seed}: "
                + " ".join(
                    f"{a}: mota={per_seed[a][seed]['mota']:.3f} idf1={per_seed[a][seed]['idf1']:.3f} idsw={per_seed[a][seed]['num_switches']:.0f}"
                    for a in per_seed
                ),
                flush=True,
            )
        out[scenario.name] = {
            "config": dataclasses.asdict(scenario),
            "sequences": gt_stats,
            "arms": {
                name: {
                    m: spread([per_seed[name][s][m] for s in args.seeds])
                    for m in (*METRICS, "errors")
                }
                | {
                    "ms_median": round(float(np.median(np.concatenate(ms[name]))), 4),
                    "ms_p95": round(
                        float(np.percentile(np.concatenate(ms[name]), 95)), 4
                    ),
                }
                for name in per_seed
            },
            "per_seed": per_seed,
        }
    update_results(
        args.section,
        {
            "environment": env,
            "seconds": round(time.time() - started, 1),
            "seeds": args.seeds,
            "size": [HEIGHT, WIDTH],
            "fps": FPS,
            "min_visible_for_gt": MIN_VISIBLE,
            "match_iou": MATCH_IOU,
            "deepsort_reid_classes": reid_classes(),
            "arms": {
                a.name: {"tracker": a.kind.value, "min_score": a.min_score}
                for a in ARMS
            },
            "scenarios": out,
        },
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
