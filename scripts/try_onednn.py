"""Check whether PP-OCRv6 runs with oneDNN on this machine, and how fast, against the default.

Runs the production PaddleOCR settings (`utils/traffic_analysis.py`) with enable_mkldnn
on or off over the given images: whole-image read, best of 2 runs each, prints time and
text. Intel/AMD x86 only (oneDNN does nothing on Apple silicon). Run it inside the
container, e.g. with PIR off as well: FLAGS_enable_pir_api=0 python try_onednn.py --mkldnn on a.jpg

Usage:
  python scripts/try_onednn.py --mkldnn on|off IMG [IMG ...]
"""

import argparse
import os
import sys
import time

import cv2

os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
from paddleocr import PaddleOCR  # noqa: E402


def main() -> int:
    """Time whole-image PP-OCR per image and print the read text.

    Returns:
        Exit code 0, or 1 when OCR raised.
    """
    ap = argparse.ArgumentParser()
    ap.add_argument("--mkldnn", choices=["on", "off"], required=True)
    ap.add_argument("images", nargs="+")
    a = ap.parse_args()
    ocr = PaddleOCR(
        text_detection_model_name="PP-OCRv6_medium_det",
        text_recognition_model_name="PP-OCRv6_medium_rec",
        use_doc_orientation_classify=False,
        use_doc_unwarping=False,
        use_textline_orientation=False,
        enable_mkldnn=a.mkldnn == "on",
        text_det_limit_type="max",
        text_det_limit_side_len=960,
    )
    total = 0.0
    for path in a.images:
        img = cv2.imread(path)
        best, res = float("inf"), None
        for _ in range(2):
            t = time.perf_counter()
            try:
                res = ocr.predict(img)
            except Exception as e:  # report the crash this script exists to detect
                print(f"{path}: FAILED {type(e).__name__}: {e}"[:400])
                return 1
            best = min(best, time.perf_counter() - t)
        total += best
        text = " ".join(res[0].get("rec_texts", [])) if res else ""
        print(f"{path}: {best:.2f}s {text}", flush=True)
    print(
        f"mkldnn={a.mkldnn} pir={os.environ.get('FLAGS_enable_pir_api', 'default')} total={total:.1f}s"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
