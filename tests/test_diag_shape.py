"""The diagnostic mask must hide plate values but keep their layout readable."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from diag_plates_auto import shape  # noqa: E402


def test_shape_keeps_digit_letter_layout() -> None:
    """Regression: masking digits first turned every D into L, hiding the series letter."""
    assert shape("51A-012.34") == "DDL-DDD.DD"


def test_shape_leaks_no_characters() -> None:
    """Nothing but D, L and separators survives the mask."""
    assert set(shape("29E1 28912 NN")) <= {"D", "L", " "}


def test_batch_unread_placeholder_is_not_a_plate() -> None:
    """/predict/batch reports unread vehicles as 'nan'; the comparison must not count it."""
    from compare_endpoints_masked import read_batch

    from utils.plate_text import clean_plate

    body = {
        "results": [{"detections": [{"license_plate": "nan"}, {"license_plate": None}]}]
    }
    assert [clean_plate(t) for t in read_batch(body) if t] == [""]
