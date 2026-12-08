"""Decide how to read a plate from one uploaded image when the caller doesn't say what it is.

Two readers exist and each fails on the other's input:
- whole-image OCR (`closeup`) reads 45/45 lipla-ocr close-ups, but on a street scene it
  sees every sign and label in the frame;
- plate detection + OCR on the crop (`scene`) is built for vehicles in a scene, but on
  the same 45 close-ups it returned 44 empty reads and 1 confident wrong plate
  (scripts/compare_detect_vs_whole.py on exp_pad_clean.csv).

So the vehicle detector picks the first reader (vehicle found -> scene, else closeup) and
an empty read from it falls back to the other. A wrong but plate-shaped read from the
first reader is the remaining failure; the eval (scripts/eval_plates_auto.py) counts it.
"""

from dataclasses import dataclass, field
from typing import Callable, Optional

from utils.plate_text import clean_plate

FAST_ONLY_MIN_CONF = 0.9
# At this many vehicles the image is a street scene: an empty plate-box read is final.
# Close-ups showed at most 2 vehicles (0 of 208 had 3+); whole-image OCR on a street
# costs 5-10 s and can stitch text from different signs into a plate-shaped string.
SCENE_NO_RETRY_VEHICLES = 3
"""fast-plate-ocr emits plate-shaped text for any crop, even a '330mm' label (0.51 on
32.1.jpg). When PP-OCR sees no plate, trust fast-plate-ocr only above this confidence;
its correct reads on the 45 front views sit at 0.99+."""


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


def route(
    n_vehicles: int, read_closeup: Callable[[], list], read_scene: Callable[[], list]
) -> Routed:
    """Read one image: plate-box crops first, whole image only if no crop reads a plate.

    The crop read is cheap (median 0.53 s vs 2.56 s for whole-image OCR on 20 andan
    camera shots, same plate on 18 of 19) but never reads a full-frame close-up (0 of
    45 front views), so the whole-image read stays as the fallback. The vehicle count
    no longer picks the order (the detector missed vehicles in 18 of those 20 shots);
    it only stops the fallback on busy streets.

    Args:
        n_vehicles: vehicles the vehicle detector found in the image.
        read_closeup: runs whole-image OCR, returns a PlateRead list.
        read_scene: runs plate detection + crop OCR, returns a PlateRead list.

    Returns:
        Routed result: 'scene' when a crop read a plate (or nothing read at all),
        'closeup' with fallback=True when only the whole-image read did. No
        whole-image read at SCENE_NO_RETRY_VEHICLES or more vehicles.
    """
    scene_reads = read_scene()
    plate = best_plate(scene_reads)
    if plate or n_vehicles >= SCENE_NO_RETRY_VEHICLES:
        return Routed("scene", plate, False, scene_reads)
    closeup_reads = read_closeup()
    plate = best_plate(closeup_reads)
    if plate:
        return Routed("closeup", plate, True, closeup_reads)
    return Routed("scene", "", False, scene_reads)
