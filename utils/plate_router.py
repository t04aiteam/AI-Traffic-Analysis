"""Decide how to read a plate from one uploaded image when the caller doesn't say what it is.

Two readers exist and each fails on the other's input:
- whole-image OCR (`closeup`) reads 45/45 lipla-ocr close-ups, but on a street scene it
  sees every sign and label in the frame;
- plate detection + OCR on the crop (`scene`) is built for vehicles in a scene, but on
  the same 45 close-ups it returned 44 empty reads and 1 confident wrong plate
  (scripts/compare_detect_vs_whole.py on exp_pad_clean.csv).

So the cheap crop read goes first and the whole-image read is the fallback when no crop
reads a plate. A large plate box on a 0-vehicle image (a close-up where the detector
boxed part of the plate) is also checked against the whole-image read. A wrong but
plate-shaped crop read is the remaining failure; the eval (scripts/eval_plates_auto.py)
counts it.
"""

from dataclasses import dataclass, field
from typing import Callable, Optional

from utils.plate_text import clean_plate

FAST_ONLY_MIN_CONF = 0.9
"""fast-plate-ocr emits plate-shaped text for any crop, even a '330mm' label (0.51 on
32.1.jpg). When PP-OCR sees no plate, trust fast-plate-ocr only above this confidence;
its correct reads on the 45 front views sit at 0.99+."""
SCENE_NO_RETRY_VEHICLES = 3
"""At this many vehicles the image is a street scene: an empty plate-box read is final.
Close-ups showed at most 2 vehicles (0 of 208 had 3+); whole-image OCR on a street
costs 5-10 s and can stitch text from different signs into a plate-shaped string."""
CLOSEUP_BOX_SHARE = 0.05
"""A plate box covering this share of a 0-vehicle image means a close-up: street plates
are ~0.2% of the frame, while the detector's boxes on close-ups (part of a 2-line
plate) cover 9-35% (scripts/diag_closeup_crop_step.py). Such a crop read is checked
against the whole-image read, which reads 45/45 close-ups."""


def read_plate(fast: dict, ppocr: dict) -> str:
    """Turn one dual-OCR result into a plate string for the auto router.

    Like plate_text.pick_plate, but a fast-plate-ocr-only read needs
    FAST_ONLY_MIN_CONF, since that engine never answers 'no plate'.

    Args:
        fast: fast-plate-ocr {text, confidence}.
        ppocr: PP-OCRv6 {text, confidence}.

    Returns:
        Cleaned plate string, or '' when no trustworthy plate was read.
    """
    plate = clean_plate(ppocr["text"])
    if plate:
        return plate
    if fast["confidence"] >= FAST_ONLY_MIN_CONF:
        return clean_plate(fast["text"])
    return ""


@dataclass(frozen=True)
class PlateRead:
    """One plate reading, from a detected box or from the whole image."""

    plate: str
    """Cleaned plate string, '' when the OCR text has no plate shape."""
    fast: dict
    """fast-plate-ocr output: {text, confidence}."""
    ppocr: dict
    """PP-OCRv6 output: {text, confidence}."""
    bbox: Optional[dict] = None
    """Plate box {x1, y1, x2, y2} in image pixels; None for whole-image reads."""
    detector_confidence: Optional[float] = None
    """Plate-detector confidence; None for whole-image reads."""


@dataclass(frozen=True)
class Routed:
    """Outcome of routing one image."""

    type: str
    """Reader whose result is returned: 'closeup' or 'scene'."""
    plate: str
    """Best plate string, '' when nothing plate-shaped was read."""
    fallback: bool
    """True when the first reader read nothing and the second one was used."""
    plates: list = field(default_factory=list)
    """Every PlateRead from the returned reader, readable or not."""


def best_plate(reads: list) -> str:
    """Pick the plate string to report from a list of reads.

    Args:
        reads: PlateRead list from one reader.

    Returns:
        The readable plate with the highest detector confidence (whole-image reads
        count as 1.0), or '' when none is readable.
    """
    readable = [r for r in reads if r.plate]
    if not readable:
        return ""
    return max(
        readable,
        key=lambda r: 1.0 if r.detector_confidence is None else r.detector_confidence,
    ).plate


def _box_share(read: PlateRead, image_area: int) -> float:
    """Share of the image covered by a read's plate box.

    Args:
        read: plate reading with a bbox.
        image_area: image width x height in pixels.

    Returns:
        Box area / image area, 0.0 for whole-image reads.
    """
    if read.bbox is None or image_area <= 0:
        return 0.0
    b = read.bbox
    return (b["x2"] - b["x1"]) * (b["y2"] - b["y1"]) / image_area


def _needs_whole_image_check(
    scene_reads: list, n_vehicles: int, image_area: int
) -> bool:
    """True when a readable plate box is large on a 0-vehicle image (a close-up).

    Args:
        scene_reads: PlateRead list from the crop reader.
        n_vehicles: vehicles the vehicle detector found.
        image_area: image width x height in pixels.

    Returns:
        Whether the crop's plate must be checked against the whole-image read.
    """
    return n_vehicles == 0 and any(
        r.plate and _box_share(r, image_area) >= CLOSEUP_BOX_SHARE for r in scene_reads
    )


def route(
    n_vehicles: int,
    image_area: int,
    read_closeup: Callable[[], list],
    read_scene: Callable[[], list],
) -> Routed:
    """Read one image: plate-box crops first, whole image only if no crop reads a plate.

    The crop read is cheap (one request at a time on box 222: street photo 2.4 s vs
    ~9 s with the whole-image read) but never reads a full-frame close-up (0 of 45
    front views), so the whole-image read stays as the fallback. The vehicle count
    does not pick the order (the detector missed vehicles in 18 of 20 andan shots); it
    stops the fallback on busy streets and, at 0, marks a large plate box as a
    close-up whose crop read is checked against the whole image.

    Args:
        n_vehicles: vehicles the vehicle detector found in the image.
        image_area: image width x height in pixels.
        read_closeup: runs whole-image OCR, returns a PlateRead list.
        read_scene: runs plate detection + crop OCR, returns a PlateRead list.

    Returns:
        Routed result: 'scene' when a crop's plate is returned (or boxes were found
        but nothing read); 'closeup' with fallback=True when the whole-image read was
        used, including when nothing read and no plate box was found.
    """
    scene_reads = read_scene()
    plate = best_plate(scene_reads)
    checked = _needs_whole_image_check(scene_reads, n_vehicles, image_area)
    if (plate and not checked) or (not plate and n_vehicles >= SCENE_NO_RETRY_VEHICLES):
        return Routed("scene", plate, False, scene_reads)
    closeup_reads = read_closeup()
    whole = best_plate(closeup_reads)
    if whole or not scene_reads:
        return Routed("closeup", whole, True, closeup_reads)
    return Routed("scene", plate, False, scene_reads)
