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


def test_ground_truth_has_a_plate_for_every_front_view() -> None:
    """All 45 front views have a non-empty expected plate, NN plates included."""
    mod = _eval_module()
    gt = mod.load_gt(str(ROOT / "scripts" / "eval_data" / "plate_text_front45.csv"))
    assert len(gt) == 45
    assert all(gt.values())
    assert gt[mod.nfc("Biển số Phú Thọ/26.1.jpg")] == "19636NN01"
    assert gt[mod.nfc("Biển số Phú Thọ/32.1.jpg")] == "19CD23456"


def test_rows_are_keyed_like_ground_truth(tmp_path: pathlib.Path) -> None:
    """Eval row keys (NFC relative paths) match ground-truth keys.

    Args:
        tmp_path: pytest temporary folder.
    """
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


def test_at_sign_in_folder_is_not_a_cap(tmp_path: pathlib.Path) -> None:
    """Regression: 'GoogleDrive-user@gmail.com/scenes' was split on '@' and crashed on int().

    Args:
        tmp_path: pytest temporary folder.
    """
    mod = _eval_module()
    d = tmp_path / "GoogleDrive-user@gmail.com" / "scenes"
    d.mkdir(parents=True)
    for i in range(4):
        (d / f"{i}.jpg").write_bytes(b"x")
    assert len(mod.collect([f"scene={d}"], 0)) == 4
    assert len(mod.collect([f"scene={d}@2"], 0)) == 2


def test_redacted_blanks_scene_text_but_keeps_the_original() -> None:
    """The repo CSV loses street plate text; the private CSV, written from the originals, keeps it."""
    mod = _eval_module()
    rows = [
        {"label": "scene", "plate": "99Z99999"},
        {"label": "closeup", "plate": "19CD23456"},
    ]
    assert mod.redacted(rows, ["scene"]) == [
        {"label": "scene", "plate": ""},
        {"label": "closeup", "plate": "19CD23456"},
    ]
    assert rows[0]["plate"] == "99Z99999"


def test_gt_only_keeps_graded_closeups_and_all_scenes(tmp_path: pathlib.Path) -> None:
    """--gt-only sends only close-ups that have ground truth; street photos are untouched.

    Args:
        tmp_path: pytest temporary folder.
    """
    close = tmp_path / "close" / "Biển số Phú Thọ"
    close.mkdir(parents=True)
    for name in ("32.1.jpg", "32.2.jpg", "32.3.JPG"):
        (close / name).write_bytes(b"x")
    scene = tmp_path / "scene"
    scene.mkdir()
    (scene / "a.jpg").write_bytes(b"x")
    mod = _eval_module()
    gt = mod.load_gt(str(ROOT / "scripts" / "eval_data" / "plate_text_front45.csv"))
    todo = mod.collect([f"closeup={tmp_path / 'close'}", f"scene={scene}"], 0)
    kept = mod.keep_gt_only(todo, gt)
    assert [(lbl, p.name) for lbl, _, p in kept] == [
        ("closeup", "32.1.jpg"),
        ("scene", "a.jpg"),
    ]


def test_server_error_items_count_as_errors():
    """Regression: a 200 response with type 'error' passed the 'no HTTP errors' gate."""
    mod = _eval_module()
    row = {"label": "scene", "status": 200, "plate": "", "fallback": "", "sec": 1.0}
    rows = [
        {**row, "image": "a.jpg", "route": "error"},
        {**row, "image": "b.jpg", "route": "scene", "plate": "30A12345"},
    ]
    s = mod.summarise(rows, {})["scene"]
    assert s["server_errors"] == 1
    assert s["route_median_sec"] == {"error": 1.0, "scene": 1.0}
