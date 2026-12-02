"""Plate text cleaning: real OCR outputs from the 45 lipla-ocr front-view images (2026-11-26)."""

import pytest

from utils.plate_text import clean_plate, pick_plate


@pytest.mark.parametrize(
    "raw, want",
    [
        (
            "330mm 51A 165mm 012.34",
            "51A01234",
        ),  # dimension labels around a 2-line plate
        ("-520mm 19CD-012.34 110mm", "19CD01234"),  # leading minus on a label
        ("520 mm 19-636-NN-01 10 mm", "19636NN01"),  # NN plate, spaced "mm"
        ("190 mm 19-123 40 mm NN-012", "19123NN012"),  # 2-line NN plate, 3-digit serial
        ("30A-123.45", "30A12345"),
        ("51A01234", "51A01234"),  # fast-plate-ocr output, already clean
        ("15 5 15 5", ""),  # ruler ticks only
        ("1111 7704 15 5 02", ""),  # no letter, not a plate
        ("330mm ATC 165mm NE.STO", ""),  # mirrored back side
        ("", ""),
    ],
)
def test_clean_plate(raw, want):
    assert clean_plate(raw) == want


def test_pick_prefers_ppocr_when_fast_drops_last_digit():
    # fast-plate-ocr stops at 9 chars on 10-char NN plates; PP-OCR reads all 10.
    assert pick_plate("19123NN01", "190 mm 19-123 40 mm NN-012") == "19123NN012"


def test_pick_falls_back_to_fast_when_ppocr_has_no_plate():
    assert pick_plate("51A01234", "15 5 15 5") == "51A01234"


def test_pick_empty_when_neither_has_a_plate():
    assert pick_plate("", "15 5 15 5") == ""
