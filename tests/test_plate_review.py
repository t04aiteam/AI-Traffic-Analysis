"""Grading of the human plate review: counts only, empty API reads kept apart."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from grade_plate_review import grade  # noqa: E402


def test_grade_counts_per_set_and_total() -> None:
    """Checked rows count per set and in 'all'; an empty API read is no_plate, not wrong."""
    rows = [
        {"set": "andan", "api_plate": "51A01234", "check": "correct"},
        {"set": "andan", "api_plate": "51A01235", "check": "wrong"},
        {"set": "ninhloc", "api_plate": "", "check": "wrong"},
        {"set": "ninhloc", "api_plate": "30A12345", "check": ""},
    ]
    g = grade(rows)
    assert (g["andan"]["correct"], g["andan"]["wrong"]) == (1, 1)
    assert (
        g["ninhloc"]["no_plate"],
        g["ninhloc"]["unchecked"],
        g["ninhloc"]["wrong"],
    ) == (1, 1, 0)
    assert (
        g["all"]["correct"]
        + g["all"]["wrong"]
        + g["all"]["no_plate"]
        + g["all"]["unchecked"]
        == 4
    )
