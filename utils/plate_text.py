"""Turn raw OCR text into a Vietnamese plate string (e.g. `51A01234`, `19636NN01`).

PP-OCR reads every piece of text in the image, so close-up plate photos come back
with dimension labels (`330mm`) and ruler ticks mixed in. fast-plate-ocr reads only
plate characters but drops the last digit on 10-character NN plates.
On the 45 lipla-ocr front views: PP-OCR cleaned 45/45, engines agreed 43/45, and both
disagreements were fast-plate-ocr missing a digit, hence PP-OCR first in pick_plate.
"""

import re

_DIM_LABEL = re.compile(r"-?\d+\s*MM\b")
_STANDARD_PLATE_PATTERN = r"\d{2}[A-Z]{1,2}\d{4,6}"
_NN_PLATE_PATTERN = r"\d{5}NN\d{2,3}"
_PLATE = re.compile(f"{_STANDARD_PLATE_PATTERN}|{_NN_PLATE_PATTERN}")


def clean_plate(text: str) -> str:
    """Extract the first plate-shaped string from raw OCR text.

    Args:
        text: raw OCR output, possibly several detections joined by spaces.

    Returns:
        Plate characters without separators, or '' when nothing plate-shaped is found.
    """
    t = _DIM_LABEL.sub(" ", (text or "").upper())
    m = _PLATE.search(re.sub(r"[^A-Z0-9]", "", t))
    return m.group(0) if m else ""


def pick_plate(fast_text: str, ppocr_text: str) -> str:
    """Choose the plate string: PP-OCR's cleaned text, else fast-plate-ocr's.

    Args:
        fast_text: fast-plate-ocr output.
        ppocr_text: PP-OCR output.

    Returns:
        Plate string, or '' when neither engine read a plate.
    """
    return clean_plate(ppocr_text) or clean_plate(fast_text)
