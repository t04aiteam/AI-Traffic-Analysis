"""The auto-endpoint eval must grade all 45 front views.

The first staging run graded 6 of 45: ground truth was keyed by relative path but rows
by bare file name, and 11 NN plates had an empty `ppocr_clean` (CSV predates the NN
regex), so their correct reads were scored as wrong.
"""

import importlib.util
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]


def _eval_module():
    """Import scripts/eval_plates_auto.py as a module.

    Returns:
        The loaded module.
    """
    spec = importlib.util.spec_from_file_location(
        "eval_plates_auto", ROOT / "scripts" / "eval_plates_auto.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_ground_truth_has_a_plate_for_every_front_view():
    mod = _eval_module()
    gt = mod.load_gt(
        str(ROOT / "scripts" / "eval_data" / "plate_text_front45.csv")
    )
    assert len(gt) == 45
    assert all(gt.values())
    assert gt[mod.nfc("Biển số Phú Thọ/26.1.jpg")] == "19636NN01"
    assert gt[mod.nfc("Biển số Phú Thọ/32.1.jpg")] == "19CD23456"


def test_rows_are_keyed_like_ground_truth(tmp_path):
    sub = tmp_path / "Biển số Phú Thọ"
    sub.mkdir()
    (sub / "32.1.jpg").write_bytes(b"x")
    (tmp_path / "14.1.jpg").write_bytes(b"x")
    mod = _eval_module()
    keys = sorted(
        mod.nfc(p.relative_to(root).as_posix())
        for _, root, p in mod.collect([f"closeup={tmp_path}"], 0)
    )
    assert keys == ["14.1.jpg", mod.nfc("Biển số Phú Thọ/32.1.jpg")]
    gt = mod.load_gt(str(ROOT / "scripts" / "eval_data" / "plate_text_front45.csv"))
    assert keys[1] in gt
