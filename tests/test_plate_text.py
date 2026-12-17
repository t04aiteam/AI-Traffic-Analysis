"""Plate text cleaning: real OCR outputs from the 45 lipla-ocr front-view images (2026-11-26)."""

import pytest

from utils.plate_text import clean_plate, pick_plate


@pytest.mark.parametrize(
    "raw, want",
    [
        pytest.param("330mm 51A 165mm 012.34", "51A01234", id="dimension_labels_around_two_line_plate"),
        pytest.param("-520mm 19CD-012.34 110mm", "19CD01234", id="leading_minus_on_label"),
        pytest.param("520 mm 19-636-NN-01 10 mm", "19636NN01", id="nn_plate_spaced_mm"),
        pytest.param("190 mm 19-123 40 mm NN-012", "19123NN012", id="two_line_nn_plate_three_digit_serial"),
        pytest.param("30A-123.45", "30A12345", id="dashed_dotted_plate"),
        pytest.param("51A01234", "51A01234", id="already_clean_fast_ocr_output"),
        pytest.param("15 5 15 5", "", id="ruler_ticks_only"),
        pytest.param("1111 7704 15 5 02", "", id="no_letter_not_a_plate"),
        pytest.param("330mm ATC 165mm NE.STO", "", id="mirrored_back_side"),
        pytest.param("", "", id="empty_text"),
    ],
)
def test_clean_plate(raw, want):
    assert clean_plate(raw) == want


def test_pick_prefers_ppocr_when_fast_drops_last_digit():
    assert pick_plate("19123NN01", "190 mm 19-123 40 mm NN-012") == "19123NN012"


def test_pick_falls_back_to_fast_when_ppocr_has_no_plate():
    assert pick_plate("51A01234", "15 5 15 5") == "51A01234"


def test_pick_empty_when_neither_has_a_plate():
    assert pick_plate("", "15 5 15 5") == ""
