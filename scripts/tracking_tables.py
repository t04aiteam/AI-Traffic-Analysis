"""Print the Markdown tables of evals/tracking/README.md from evals/tracking/results.json.

Usage:
  uv run --no-sync python scripts/tracking_tables.py
"""

import json
import pathlib
import sys

RESULTS = pathlib.Path(__file__).resolve().parents[1] / "evals/tracking/results.json"


def table(header: list[str], rows: list[list]) -> str:
    """A Markdown table."""
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)


def micro(res: dict) -> str:
    """Q1 micro table: per-call microseconds, original vs port."""
    rows = [
        [
            r["op"],
            r["n"],
            f"{r['original']['median_us']} ({r['original']['min_us']}-{r['original']['max_us']})",
            f"{r['port']['median_us']} ({r['port']['min_us']}-{r['port']['max_us']})",
            r["port_over_original"],
        ]
        for r in res["matching"]["micro"]
    ]
    return table(
        ["op", "n x n", "original us (range)", "port us (range)", "port / original"],
        rows,
    )


def end_to_end(res: dict) -> str:
    """Q1 end-to-end table: ByteTrack ms per frame with each matching, and identity."""
    rows = []
    for arm, r in res["matching"]["end_to_end"].items():
        rows.append(
            [
                arm,
                r["frames"],
                r["passes"],
                f"{r['original']['ms_per_frame_mean']} / {r['original']['ms_per_frame_median']} / {r['original']['ms_per_frame_p95']}",
                f"{r['port']['ms_per_frame_mean']} / {r['port']['ms_per_frame_median']} / {r['port']['ms_per_frame_p95']}",
                ", ".join(str(x) for x in r["original"]["pass_totals_s"]),
                ", ".join(str(x) for x in r["port"]["pass_totals_s"]),
                r["differing_frames"],
            ]
        )
    return table(
        [
            "feed",
            "frames",
            "passes",
            "original ms mean / median / p95",
            "port ms mean / median / p95",
            "original s per pass",
            "port s per pass",
            "frames that differ",
        ],
        rows,
    )


def real(res: dict, section: str = "real_video") -> str:
    """Q2 real-video proxies, pooled over all videos, one row per arm."""
    keys = [
        "unique_ids",
        "track_len_median",
        "track_len_p10",
        "frac_tracks_lt_10",
        "frac_births_interior",
        "rebirths",
        "frac_rebirths",
        "frac_dets_covered",
        "ms_median",
        "ms_p95",
        "errors",
    ]
    rows = [[arm, *(r[k] for k in keys)] for arm, r in res[section]["overall"].items()]
    return table(["arm", *keys], rows)


def synthetic(res: dict) -> str:
    """Q2 synthetic scores, mean ± std over seeds, one row per scenario and arm."""
    keys = [
        "mota",
        "idf1",
        "num_switches",
        "num_fragmentations",
        "mostly_tracked",
        "mostly_lost",
        "precision",
        "recall",
    ]
    rows = []
    for scenario, sres in res["synthetic"]["scenarios"].items():
        for arm, a in sres["arms"].items():
            rows.append(
                [
                    scenario,
                    arm,
                    *(f"{a[k]['mean']} ± {a[k]['std']}" for k in keys),
                    a["ms_median"],
                ]
            )
    return table(["scenario", "arm", *keys, "ms median"], rows)


def main() -> int:
    """Print every table that results.json has data for."""
    res = json.loads(RESULTS.read_text())
    if "matching" in res:
        print(
            "Q1 micro\n\n"
            + micro(res)
            + "\n\nQ1 end to end\n\n"
            + end_to_end(res)
            + "\n"
        )
    for section in ("real_video", "real_video_rerun", "real_video_deepsort_subset"):
        if section in res:
            print(f"Q2 {section}\n\n" + real(res, section) + "\n")
    if "synthetic" in res:
        print("Q2 synthetic\n\n" + synthetic(res) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
