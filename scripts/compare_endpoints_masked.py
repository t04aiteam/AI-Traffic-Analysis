"""Ask every image-reading plate endpoint to read the same images; print no plate text.

Covers the three distinct plate pipelines for still images:
- /predict/plates/auto: vehicle count picks plate-detect-on-full-image or whole-image OCR
- /predict/plates/multiframe: whole image read as one plate (mflpr2 fusion, 1 frame)
- /predict/batch?format=json: vehicle detect, then plate detect inside each vehicle crop

Not called, because they share a pipeline above or return no text: /predict/plates/batch
(same detector + OCR as auto's scene reader, returns a jpeg), /predict/frame (same
process_frame as /predict/batch), /fuse (image only), /predict/plates/video (videos).

Per endpoint and image it prints whether a plate-shaped string came back and its D/L
mask, so customer images can be compared under the company data rule.

Usage:
  uv run scripts/compare_endpoints_masked.py --url http://192.168.103.222:7862 IMG [IMG ...]
"""

import argparse
import csv
import sys
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from diag_plates_auto import shape  # noqa: E402
from utils.plate_text import clean_plate  # noqa: E402


def post(url: str, img: Path) -> tuple:
    """POST one image as `files` and time it.

    Args:
        url: full endpoint URL with query string.
        img: image path.

    Returns:
        (json body, seconds).
    """
    with img.open("rb") as f:
        r = requests.post(url, files={"files": (img.name, f, "image/png")}, timeout=600)
    r.raise_for_status()
    return r.json(), r.elapsed.total_seconds()


def read_auto(body: dict) -> list:
    """Plate strings from a /predict/plates/auto body.

    Args:
        body: response JSON.

    Returns:
        Raw texts from every plate box (PP-OCR and fast-plate-ocr), plate field first.
    """
    res = body["results"][0]
    return [res["plate"]] + [
        t for p in res["plates"] for t in (p["ppocr"]["text"], p["fast"]["text"])
    ]


def read_multiframe(body: dict) -> list:
    """Plate strings from a /predict/plates/multiframe body.

    Args:
        body: response JSON.

    Returns:
        plate field, then PP-OCR and fast-plate-ocr raw text.
    """
    return [body.get("plate", ""), body["ppocr"]["text"], body["fast"]["text"]]


def read_batch(body: dict) -> list:
    """Plate strings from a /predict/batch?format=json body.

    Args:
        body: response JSON.

    Returns:
        license_plate of every detected vehicle.
    """
    return [
        d.get("license_plate") or "" for d in body["results"][0].get("detections", [])
    ]


ENDPOINTS = {
    "auto": ("/predict/plates/auto", read_auto),
    "multiframe": ("/predict/plates/multiframe?engine=mflpr2&scale=1", read_multiframe),
    "batch": ("/predict/batch?format=json", read_batch),
}


def main() -> None:
    """Run every endpoint on every image, print masked results, optionally write a CSV."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--out", type=Path)
    ap.add_argument("images", nargs="+", type=Path)
    args = ap.parse_args()
    rows = []
    for img in args.images:
        for name, (path, reader) in ENDPOINTS.items():
            body, sec = post(args.url + path, img)
            texts = [t for t in reader(body) if t]
            plates = [clean_plate(t) for t in texts if clean_plate(t)]
            row = {
                "image": img.name,
                "endpoint": name,
                "plate_found": bool(plates),
                "plate_shape": shape(plates[0]) if plates else "",
                "raw_shapes": " | ".join(shape(t) for t in texts),
                "sec": round(sec, 2),
            }
            if name == "batch":
                row["raw_shapes"] = (
                    f"vehicles={len(body['results'][0].get('detections', []))} "
                    + row["raw_shapes"]
                )
            rows.append(row)
            print(
                f"{img.name:24} {name:10} found={row['plate_found']!s:5} {row['plate_shape']:12} {row['sec']:>6}s  {row['raw_shapes']}"
            )
    if args.out:
        with args.out.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print("csv:", args.out)


if __name__ == "__main__":
    main()
