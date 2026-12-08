"""Explain why /predict/plates/auto read no plate, without printing any plate text.

For each image, posts it to the live API and prints, per detected plate box: box size,
detector confidence, both OCR confidences, raw text length and whether the cleaned
plate passed the Vietnamese plate regex. Text itself is never printed, so customer
images can be diagnosed under the company data rule.

Usage:
  uv run scripts/diag_plates_auto.py --url http://192.168.103.222:7862 IMG [IMG ...]
"""

import argparse
import re
import sys
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from utils.plate_router import FAST_ONLY_MIN_CONF  # noqa: E402
from utils.plate_text import clean_plate  # noqa: E402


def describe(read: dict) -> str:
    """Summarise one plate read as numbers only.

    Args:
        read: one entry of the response `plates` list.

    Returns:
        A one-line description with no plate text.
    """
    b = read.get("bbox") or {}
    w, h = b.get("x2", 0) - b.get("x1", 0), b.get("y2", 0) - b.get("y1", 0)
    fast, pp = read["fast"], read["ppocr"]
    return (
        f"box {w:>4}x{h:<4}det={read.get('detector_confidence') or 0:.2f} "
        f"fast(conf={fast['confidence']:.2f} len={len(fast['text'])} "
        f"valid={bool(clean_plate(fast['text']))} trusted={fast['confidence'] >= FAST_ONLY_MIN_CONF}) "
        f"ppocr(conf={pp['confidence']:.2f} len={len(pp['text'])} valid={bool(clean_plate(pp['text']))}) "
        f"plate={'yes' if read['plate'] else 'no'} "
        f"shape fast={shape(fast['text'])!r} ppocr={shape(pp['text'])!r}"
    )


def shape(text: str) -> str:
    """Mask OCR text to its character classes so its layout shows but not its value.

    Args:
        text: raw OCR text.

    Returns:
        Text with digits as D and letters as L; separators kept.
    """
    return re.sub(r"\d", "D", re.sub(r"[A-Za-z]", "L", text))


def save_crop(img: Path, bbox: dict, out: Path) -> None:
    """Write one plate box, 8x nearest-neighbour upscaled, so a person can judge legibility.

    Args:
        img: source image.
        bbox: {x1, y1, x2, y2} in source pixels.
        out: PNG path to write.
    """
    import cv2

    out.parent.mkdir(parents=True, exist_ok=True)
    crop = cv2.imread(str(img))[bbox["y1"] : bbox["y2"], bbox["x1"] : bbox["x2"]]
    cv2.imwrite(
        str(out), cv2.resize(crop, None, fx=8, fy=8, interpolation=cv2.INTER_NEAREST)
    )


def main() -> None:
    """Post each image and print the per-box diagnosis."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("images", nargs="+", type=Path)
    ap.add_argument(
        "--crops",
        type=Path,
        help="save each plate box, 8x upscaled, for a human to look at",
    )
    args = ap.parse_args()
    for img in args.images:
        with img.open("rb") as f:
            r = requests.post(
                f"{args.url}/predict/plates/auto",
                files={"files": (img.name, f, "image/png")},
                timeout=300,
            )
        r.raise_for_status()
        res = r.json()["results"][0]
        print(
            f"{img.name}: type={res['type']} vehicles={res['vehicles']} "
            f"boxes={len(res['plates'])} found={bool(res['plate'])} sec={res['seconds']}"
        )
        for i, p in enumerate(res["plates"]):
            print("   ", describe(p))
            if args.crops and p.get("bbox"):  # whole-image reads have no box
                save_crop(img, p["bbox"], args.crops / f"{img.stem}_box{i}.png")


if __name__ == "__main__":
    main()
