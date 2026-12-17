import argparse
import re
import sys, os
from functools import lru_cache
from typing import Optional, Tuple

import cv2
import numpy as np
from paddleocr import PaddleOCR

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from utils.utils import check_legit_plate

@lru_cache(maxsize=1)
def get_ocr(use_mobile: bool = False) -> PaddleOCR:
    """Lazily construct and cache a PaddleOCR instance.

    Returns:
        PaddleOCR: Configured OCR engine instance.
    """
    if use_mobile:
        return PaddleOCR(
                    text_detection_model_name="PP-OCRv5_mobile_det",
                    text_recognition_model_name="PP-OCRv5_mobile_rec",
                    use_doc_orientation_classify=False,
                    use_doc_unwarping=False,
                    use_textline_orientation=False,
                    device="cpu"
                )
    else:
        return PaddleOCR(
            use_doc_orientation_classify=False,
            use_doc_unwarping=False,
            use_textline_orientation=False,
        )


def fix_series_letter_c(plate_info: str) -> str:
    """Replace a 'C' read in the third position with '0'.

    Args:
        plate_info: Cleaned OCR text.

    Returns:
        The text with the misread digit corrected, or unchanged.
    """
    if plate_info and plate_info[0].isalpha() and len(plate_info) > 2:
        if plate_info[2] == "C":
            return plate_info[:2] + "0" + plate_info[3:]
    return plate_info


def extract_plate_info(
    plate_image: np.ndarray,
    conf_thres: float = 0.5,
    ocr: Optional[PaddleOCR] = None,
) -> Tuple[str, float]:
    """Extract license plate text and confidence from an image.

    Args:
        plate_image: OpenCV image (BGR) containing a license plate.
        conf_thres: Minimum average confidence to accept the OCR result.
        ocr: Optional OCR engine; if not provided, uses a cached PaddleOCR.

    Returns:
        Tuple[str, float]: (plate_text, avg_confidence). Returns ('', 0.0) if
        confidence is below threshold or the plate text is not valid.
    """
    if plate_image is None or not isinstance(plate_image, np.ndarray):
        return "", 0.0

    engine = ocr or get_ocr(use_mobile=True)

    try:
        results = engine.predict(input=plate_image)
    except Exception:
        return "", 0.0

    if not results:
        return "", 0.0

    rec_texts = results[0].get("rec_texts", [])
    rec_scores = results[0].get("rec_scores", [])

    plate_info = " ".join(rec_texts) if rec_texts else ""

    plate_info = re.sub(r"[^A-Za-z0-9\-.]", "", plate_info)

    plate_info = fix_series_letter_c(plate_info)

    conf = float(sum(rec_scores) / len(rec_scores)) if rec_scores else 0.0

    if conf >= conf_thres and check_legit_plate(plate_info):
        return plate_info, conf
    return "", 0.0


def _cli() -> None:
    parser = argparse.ArgumentParser(description="OCR license plate text from an image.")
    parser.add_argument("image", help="Path to input image (OpenCV-readable)")
    parser.add_argument("--thres", type=float, default=0.5, help="Confidence threshold")
    args = parser.parse_args()

    img = cv2.imread(args.image)
    text, conf = extract_plate_info(img, conf_thres=args.thres)
    print({"text": text, "confidence": conf})


if __name__ == "__main__":
    _cli()
