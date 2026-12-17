"""E2E eval for POST /predict/plates/auto against a live API.

Sends every image in one or more labelled folders (`closeup` or `scene`), one request
per image, writes one CSV row per image and prints a summary.

What is gated (exit 1 when missed), because it is what the caller sees:
- ground truth: exact reads >= --min-gt-exact and confident wrong reads == 0
- scene folders: share of images with a plate read >= --min-scene-found
- no HTTP errors
Routing (how many images went to each reader) is printed, not gated: the right route
is whichever one reads the plate, and the staging run showed the vehicle detector
firing on close-ups and missing on tight camera shots while the plate was still read.

Ground truth: scripts/eval_data/plate_text_front45.csv, keyed by the image path relative
to its folder (`Biển số Phú Thọ/32.1.jpg`). Expected plate = `ppocr_clean`, or
clean_plate(`ppocr_raw`) where the CSV predates the NN-plate regex and left it empty.

Customer images: `--redact scene` keeps plate text for that label out of the CSV;
only `plate_found` is written, per the company data rule.

Usage:
  uv run scripts/eval_plates_auto.py --url http://192.168.103.222:7862 \\
      --set closeup=~/Downloads/lipla-ocr-postman/test-data \\
      --set scene=/path/to/scenes --cap scene=60 --redact scene \\
      --gt scripts/eval_data/plate_text_front45.csv --out eval_auto.csv
"""

import argparse
import csv
import pathlib
import sys
import time
import unicodedata
from concurrent.futures import ThreadPoolExecutor

import httpx

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from utils.plate_text import clean_plate  # noqa: E402

_IMG = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def nfc(s: str) -> str:
    """Normalise a path key to NFC.

    macOS hands back decomposed (NFD) Vietnamese file names ('Biển số Phú Thọ'), the
    ground-truth CSV may hold either form; keys must compare equal.

    Args:
        s: path string.

    Returns:
        NFC form of s.
    """
    return unicodedata.normalize("NFC", s)


def collect(sets: list, limit: int, caps: dict | None = None) -> list:
    """List (label, root, path) for every image in the labelled folders.

    Args:
        sets: 'label=folder' strings.
        limit: default cap per folder (0 = all); capped folders are sampled evenly.
        caps: per-label cap overriding limit.

    Returns:
        (label, root folder, image Path) tuples, sorted per folder.

    Raises:
        NotADirectoryError: a folder does not exist, e.g. the old `folder@N` form.
    """
    out = []
    for spec in sets:
        label, folder = spec.split("=", 1)
        cap = (caps or {}).get(label, limit)
        root = pathlib.Path(folder).expanduser()
        if not root.is_dir():
            raise NotADirectoryError(f"--set {spec}: {root} is not a folder (caps go in --cap {label}=N)")
        files = sorted(p for p in root.rglob("*") if p.suffix.lower() in _IMG)
        if cap and len(files) > cap:
            step = len(files) / cap
            files = [files[int(i * step)] for i in range(cap)]
        out += [(label, root, p) for p in files]
    return out


def parse_caps(specs: list) -> dict:
    """Parse `--cap label=N` options.

    Args:
        specs: 'label=N' strings.

    Returns:
        Cap per label.
    """
    return {k: int(v) for k, v in (c.split("=", 1) for c in specs)}


def keep_gt_only(todo: list, gt: dict) -> list:
    """Drop close-ups that have no ground truth; keep every other label.

    Args:
        todo: (label, root, path) tuples from collect().
        gt: ground truth keyed by NFC relative path.

    Returns:
        The filtered tuples, order kept.
    """
    return [
        (label, root, p)
        for label, root, p in todo
        if label != "closeup" or nfc(p.relative_to(root).as_posix()) in gt
    ]


def graded_images(root: pathlib.Path, gt: dict) -> list:
    """Find each ground-truth image under root, walking the folder once.

    Args:
        root: folder holding the graded images (subfolders allowed).
        gt: ground truth keyed by NFC relative path.

    Returns:
        (key, truth, Path) for every ground-truth image found, sorted by key.
        Missing keys are printed and skipped.
    """
    index = {
        nfc(p.relative_to(root).as_posix()): p
        for p in root.rglob("*")
        if p.suffix.lower() in _IMG
    }
    missing = sorted(set(gt) - set(index))
    if missing:
        print(f"{len(missing)} ground-truth images not under {root}: {missing}")
    return [(k, gt[k], index[k]) for k in sorted(gt) if k in index]


def inside_repo(path: str) -> bool:
    """True when path resolves inside this repository, where a file could get committed.

    Args:
        path: file path to check.

    Returns:
        Whether path is under the repository root.
    """
    repo = pathlib.Path(__file__).resolve().parents[1]
    return pathlib.Path(path).expanduser().resolve().is_relative_to(repo)


def redacted(rows: list, labels: list) -> list:
    """Copy rows with the plate text blanked for the given labels.

    Args:
        rows: result rows from post_one().
        labels: labels whose plate text must not be written.

    Returns:
        New row dicts; the input rows are left unchanged.
    """
    return [{**r, "plate": ""} if r["label"] in labels else dict(r) for r in rows]


def write_csv(path: str, rows: list) -> None:
    """Write result rows to a CSV file, creating its folder.

    Args:
        path: output CSV path.
        rows: row dicts with identical keys.
    """
    out = pathlib.Path(path).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def post_one(
    client: httpx.Client, url: str, label: str, root: pathlib.Path, path: pathlib.Path
) -> dict:
    """Send one image to /predict/plates/auto.

    Args:
        client: shared HTTP client.
        url: API base URL.
        label: folder label, 'closeup' or 'scene'.
        root: labelled folder the image came from.
        path: image path.

    Returns:
        Row dict: label, image (path relative to root), route, plate, fallback, vehicles, sec, status.
    """
    row = {
        "label": label,
        "image": nfc(path.relative_to(root).as_posix()),
        "route": "",
        "plate": "",
        "fallback": "",
        "vehicles": "",
        "sec": 0.0,
        "status": "",
        "bytes_sent": 0,
        "error": "",
    }
    t0 = time.perf_counter()
    try:
        data = path.read_bytes()
        row["bytes_sent"] = len(data)
        r = client.post(
            f"{url}/predict/plates/auto",
            files={"files": (path.name, data)},
        )
        row["status"] = r.status_code
        if r.status_code == 200:
            item = r.json()["results"][0]
            row.update(
                route=item["type"],
                plate=item.get("plate", ""),
                fallback=item.get("fallback", ""),
                vehicles=item.get("vehicles", ""),
                error=item.get("error", ""),
            )
    except httpx.HTTPError as e:
        row["status"] = type(e).__name__
    row["sec"] = round(time.perf_counter() - t0, 2)
    return row


def load_gt(path: str) -> dict:
    """Load expected plates keyed by relative image path.

    Args:
        path: ground-truth CSV with image, ppocr_clean, ppocr_raw.

    Returns:
        {relative image path: expected plate}.
    """
    with open(path, newline="") as fh:
        return {
            nfc(r["image"]): r["ppocr_clean"] or clean_plate(r["ppocr_raw"])
            for r in csv.DictReader(fh)
        }


def summarise(rows: list, gt: dict, redact: tuple = ()) -> dict:
    """Compute per-label and ground-truth metrics.

    Args:
        rows: result rows from post_one.
        gt: {relative image path: expected plate}.
        redact: labels never graded or printed (customer images).

    Returns:
        Metrics dict, plus 'gt_misses' listing every non-exact graded row.
    """
    m = {}
    for label in sorted({r["label"] for r in rows}):
        sub = [r for r in rows if r["label"] == label]
        ok = [r for r in sub if r["status"] == 200]
        routes = {}
        for r in ok:
            routes[r["route"]] = routes.get(r["route"], 0) + 1
        m[label] = {
            "n": len(sub),
            "http_errors": len(sub) - len(ok),
            "server_errors": sum(r["route"] == "error" for r in ok),
            "routes": routes,
            "plate_found": sum(bool(r["plate"]) for r in ok),
            "fallback": sum(r["fallback"] is True for r in ok),
            "median_sec": sorted(r["sec"] for r in ok)[len(ok) // 2] if ok else None,
            "route_median_sec": {
                rt: sorted(r["sec"] for r in ok if r["route"] == rt)[n // 2]
                for rt, n in routes.items()
            },
        }
    graded = [r for r in rows if r["image"] in gt and r["label"] not in redact]
    m["gt"] = {
        "n": len(graded),
        "exact": sum(r["plate"] == gt[r["image"]] for r in graded),
        "empty": sum(not r["plate"] for r in graded),
        "wrong": sum(bool(r["plate"]) and r["plate"] != gt[r["image"]] for r in graded),
    }
    m["gt_misses"] = [
        (r["image"], r["route"], r["plate"], gt[r["image"]])
        for r in graded
        if r["plate"] != gt[r["image"]]
    ]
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
    ap.add_argument(
        "--cap",
        action="append",
        default=[],
        help="label=N: max images for that label (overrides --limit)",
    )
    ap.add_argument("--gt", help="ground-truth CSV (image, ppocr_clean, ppocr_raw)")
    ap.add_argument("--out", default="eval_plates_auto.csv")
    ap.add_argument(
        "--redact",
        action="append",
        default=[],
        help="label whose plate text is not written",
    )
    ap.add_argument(
        "--limit", type=int, default=0, help="default max images per folder"
    )
    ap.add_argument(
        "--private-out",
        help="also write an unredacted CSV here, for a person to check (keep out of git)",
    )
    ap.add_argument(
        "--gt-only",
        action="store_true",
        help="send only close-ups listed in --gt (street photos are always sent)",
    )
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--min-gt-exact", type=int, default=45)
    ap.add_argument("--min-scene-found", type=float, default=0.90)
    a = ap.parse_args()
    if a.gt_only and not a.gt:
        ap.error("--gt-only needs --gt (it keeps only close-ups listed there)")
    if a.private_out and inside_repo(a.private_out):
        ap.error(
            "--private-out must be outside the repository (it holds unredacted plates)"
        )

    gt = load_gt(a.gt) if a.gt else {}
    todo = collect(
        a.set,
        a.limit,
        parse_caps(a.cap),
    )
    if a.gt_only:
        todo = keep_gt_only(todo, gt)
        if not any(lbl == "closeup" for lbl, _, _ in todo):
            ap.error("--gt-only left no close-up to grade (check the closeup folder)")
    print(f"{len(todo)} images -> {a.url}", flush=True)
    with httpx.Client(timeout=600) as client, ThreadPoolExecutor(a.workers) as pool:
        futures = [pool.submit(post_one, client, a.url, *t) for t in todo]
        rows = []
        for i, f in enumerate(futures, 1):
            rows.append(f.result())
            if i % 20 == 0 or i == len(futures):
                print(f"  {i}/{len(futures)}", flush=True)

    m = summarise(rows, gt, tuple(a.redact))
    for r in rows:
        r["plate_found"] = bool(r["plate"])
    if a.private_out:
        write_csv(a.private_out, rows)
        print(f"full plate text (not for git or AI): {a.private_out}")
    write_csv(a.out, redacted(rows, a.redact))

    fails = []
    for label in ("closeup", "scene"):
        if label not in m:
            continue
        s = m[label]
        print(
            f"{label}: n={s['n']} routes={s['routes']} plate_found={s['plate_found']} "
            f"fallback={s['fallback']} http_errors={s['http_errors']} "
            f"server_errors={s['server_errors']} median_sec={s['median_sec']} "
            f"by_route={s['route_median_sec']}"
        )
        if s["http_errors"] or s["server_errors"]:
            fails.append(
                f"{label}: {s['http_errors']} HTTP errors, {s['server_errors']} error items"
            )
        if (
            label == "scene"
            and s["n"]
            and s["plate_found"] / s["n"] < a.min_scene_found
        ):
            fails.append(
                f"scene plate_found {s['plate_found']}/{s['n']} < {a.min_scene_found:.0%}"
            )
    if gt:
        g = m["gt"]
        print(
            f"ground truth: n={g['n']} exact={g['exact']} empty={g['empty']} wrong={g['wrong']}"
        )
        for miss in m["gt_misses"]:
            print("  miss: image=%s route=%s got=%r want=%r" % miss)
        if g["exact"] < a.min_gt_exact or g["wrong"]:
            fails.append(
                f"ground truth exact {g['exact']} < {a.min_gt_exact} or wrong {g['wrong']} > 0"
            )
    print(f"csv: {a.out}")
    print("PASS" if not fails else "FAIL: " + "; ".join(fails))
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
