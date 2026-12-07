"""E2E eval for POST /predict/plates/auto against a live API.

Sends every image in one or more folders, one request per image, and writes one CSV
row per image plus a summary. Each folder is labelled with the image type it holds
(`closeup` or `scene`), so routing accuracy is measured without hand labels.

Ground truth (optional): a CSV with `image` and `ppocr_clean` columns
(scripts/eval_data/plate_text_front45.csv). Rows whose file name is in it get an
exact-match check; a plate-shaped read that differs counts as `wrong`, the worst case.

Customer images: pass `--redact scene` to keep plate text for that label out of the
CSV and stdout (only `plate_found` is kept), per the company data rule.

Pass thresholds (exit 1 when missed):
- closeup routing  >= --min-closeup-route (default 0.95)
- scene routing    >= --min-scene-route   (default 0.90)
- ground truth     exact >= --min-gt-exact (default 44 of 45 front views), wrong == 0

Usage:
  uv run scripts/eval_plates_auto.py --url http://192.168.103.222:7862 \\
      --set closeup=~/Downloads/lipla-ocr-postman/test-data \\
      --set scene=/path/to/scenes --redact scene \\
      --gt scripts/eval_data/plate_text_front45.csv --out eval_auto.csv
"""

import argparse
import csv
import pathlib
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import httpx

_IMG = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def collect(sets: list, limit: int) -> list:
    """List (label, path) for every image in the labelled folders.

    Args:
        sets: 'label=folder' strings.
        limit: keep at most this many images per folder (0 = all), evenly spaced.

    Returns:
        (label, Path) tuples, sorted per folder.
    """
    out = []
    for spec in sets:
        label, folder = spec.split("=", 1)
        files = sorted(
            p
            for p in pathlib.Path(folder).expanduser().rglob("*")
            if p.suffix.lower() in _IMG
        )
        if limit and len(files) > limit:
            step = len(files) / limit
            files = [files[int(i * step)] for i in range(limit)]
        out += [(label, p) for p in files]
    return out


def post_one(client: httpx.Client, url: str, label: str, path: pathlib.Path) -> dict:
    """Send one image to /predict/plates/auto.

    Args:
        client: shared HTTP client.
        url: API base URL.
        label: expected image type for this file.
        path: image path.

    Returns:
        Row dict: label, image, route, plate, fallback, vehicles, sec, status.
    """
    t0 = time.perf_counter()
    try:
        with path.open("rb") as fh:
            r = client.post(
                f"{url}/predict/plates/auto", files={"files": (path.name, fh.read())}
            )
        sec = round(time.perf_counter() - t0, 2)
        if r.status_code != 200:
            return {
                "label": label,
                "image": path.name,
                "route": "",
                "plate": "",
                "fallback": "",
                "vehicles": "",
                "sec": sec,
                "status": r.status_code,
            }
        item = r.json()["results"][0]
        return {
            "label": label,
            "image": path.name,
            "route": item["type"],
            "plate": item.get("plate", ""),
            "fallback": item.get("fallback", ""),
            "vehicles": item.get("vehicles", ""),
            "sec": sec,
            "status": 200,
        }
    except httpx.HTTPError as e:
        return {
            "label": label,
            "image": path.name,
            "route": "",
            "plate": "",
            "fallback": "",
            "vehicles": "",
            "sec": round(time.perf_counter() - t0, 2),
            "status": type(e).__name__,
        }


def summarise(rows: list, gt: dict) -> dict:
    """Compute routing, read and ground-truth metrics.

    Args:
        rows: result rows from post_one.
        gt: {image file name: expected plate}.

    Returns:
        Metrics dict.
    """
    m = {}
    for label in sorted({r["label"] for r in rows}):
        sub = [r for r in rows if r["label"] == label]
        ok = [r for r in sub if r["status"] == 200]
        m[label] = {
            "n": len(sub),
            "http_errors": len(sub) - len(ok),
            "routed_as_label": sum(r["route"] == label for r in ok),
            "plate_found": sum(bool(r["plate"]) for r in ok),
            "fallback": sum(r["fallback"] is True for r in ok),
            "median_sec": sorted(r["sec"] for r in ok)[len(ok) // 2] if ok else None,
        }
    graded = [r for r in rows if r["image"] in gt]
    m["gt"] = {
        "n": len(graded),
        "exact": sum(r["plate"] == gt[r["image"]] for r in graded),
        "empty": sum(not r["plate"] for r in graded),
        "wrong": sum(bool(r["plate"]) and r["plate"] != gt[r["image"]] for r in graded),
    }
    return m


def main() -> int:
    """Run the eval, write the CSV, print the summary, apply thresholds.

    Returns:
        Process exit code: 0 when every threshold passes, else 1.
    """
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--url", required=True)
    ap.add_argument(
        "--set",
        action="append",
        required=True,
        help="label=folder, label in {closeup, scene}",
    )
    ap.add_argument("--gt", help="CSV with image, ppocr_clean")
    ap.add_argument("--out", default="eval_plates_auto.csv")
    ap.add_argument(
        "--redact",
        action="append",
        default=[],
        help="label whose plate text is not written",
    )
    ap.add_argument("--limit", type=int, default=0, help="max images per folder")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--min-closeup-route", type=float, default=0.95)
    ap.add_argument("--min-scene-route", type=float, default=0.90)
    ap.add_argument("--min-gt-exact", type=int, default=44)
    a = ap.parse_args()

    gt = {}
    if a.gt:
        with open(a.gt, newline="") as fh:
            gt = {r["image"]: r["ppocr_clean"] for r in csv.DictReader(fh)}
    todo = collect(a.set, a.limit)
    print(f"{len(todo)} images -> {a.url}", flush=True)
    with httpx.Client(timeout=300) as client, ThreadPoolExecutor(a.workers) as pool:
        futures = [pool.submit(post_one, client, a.url, label, p) for label, p in todo]
        rows = []
        for i, f in enumerate(futures, 1):
            rows.append(f.result())
            if i % 20 == 0 or i == len(futures):
                print(f"  {i}/{len(futures)}", flush=True)

    m = summarise(rows, gt)
    for r in rows:
        r["plate_found"] = bool(r["plate"])
        if r["label"] in a.redact:
            r["plate"] = ""
    with open(a.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    fails = []
    for label, need in (("closeup", a.min_closeup_route), ("scene", a.min_scene_route)):
        if label in m:
            s = m[label]
            rate = s["routed_as_label"] / s["n"] if s["n"] else 0.0
            print(
                f"{label}: n={s['n']} routed_as_{label}={s['routed_as_label']} ({rate:.1%}) "
                f"plate_found={s['plate_found']} fallback={s['fallback']} http_errors={s['http_errors']} "
                f"median_sec={s['median_sec']}"
            )
            if rate < need:
                fails.append(f"{label} routing {rate:.1%} < {need:.0%}")
    if m["gt"]["n"]:
        g = m["gt"]
        print(
            f"ground truth: n={g['n']} exact={g['exact']} empty={g['empty']} wrong={g['wrong']}"
        )
        if g["exact"] < a.min_gt_exact or g["wrong"]:
            fails.append(
                f"ground truth exact {g['exact']} < {a.min_gt_exact} or wrong {g['wrong']} > 0"
            )
    print(f"csv: {a.out}")
    print("PASS" if not fails else "FAIL: " + "; ".join(fails))
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
