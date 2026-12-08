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
