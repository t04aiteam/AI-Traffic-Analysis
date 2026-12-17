"""The auto-endpoint eval must grade all 45 front views.

The first staging run graded 6 of 45: ground truth was keyed by relative path but rows
by bare file name, and 11 NN plates had an empty `ppocr_clean` (CSV predates the NN
regex), so their correct reads were scored as wrong.
"""

import importlib.util
import pathlib
import subprocess
import sys

import pytest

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
    assert len(mod.collect([f"scene={d}"], 0, {"scene": 2})) == 2


def test_graded_images_skips_missing_and_names_them(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture
) -> None:
    """Review PR #4: a missing ground-truth image raised a bare StopIteration.

    Args:
        tmp_path: pytest temporary folder.
        capsys: pytest output capture.
    """
    sub = tmp_path / "Biển số Phú Thọ"
    sub.mkdir()
    (sub / "32.1.jpg").write_bytes(b"x")
    mod = _eval_module()
    gt = mod.load_gt(str(ROOT / "scripts" / "eval_data" / "plate_text_front45.csv"))
    found = mod.graded_images(tmp_path, gt)
    assert [(k, t) for k, t, _ in found] == [
        (mod.nfc("Biển số Phú Thọ/32.1.jpg"), "19CD23456")
    ]
    assert "44 ground-truth images not under" in capsys.readouterr().out


def test_compare_ignores_failed_requests(tmp_path: pathlib.Path) -> None:
    """Review PR #4: timeouts and error items skewed before/after medians.

    Args:
        tmp_path: pytest temporary folder.
    """
    spec = importlib.util.spec_from_file_location(
        "compare_eval_runs", ROOT / "scripts" / "compare_eval_runs.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    f = tmp_path / "run.csv"
    f.write_text(
        "label,image,route,status,sec\n"
        "scene,a.jpg,scene,200,2.0\n"
        "scene,b.jpg,,ReadTimeout,600.0\n"
        "scene,c.jpg,error,200,0.1\n"
    )
    assert mod.load(str(f)) == {("scene", "a.jpg"): 2.0}


def _run_eval(*args: str) -> subprocess.CompletedProcess:
    """Run the eval CLI; argument checks fail before any request is sent.

    Args:
        *args: command-line arguments.

    Returns:
        The finished process.
    """
    script = ROOT / "scripts" / "eval_plates_auto.py"
    return subprocess.run(
        [sys.executable, str(script), "--url", "http://127.0.0.1:9", *args],
        capture_output=True,
        text=True,
        timeout=60,
    )


def test_gt_only_without_gt_is_refused(tmp_path: pathlib.Path) -> None:
    """Review PR #4: --gt-only without --gt dropped every close-up, skipped grading, PASSed.

    Args:
        tmp_path: pytest temporary folder.
    """
    p = _run_eval("--set", f"closeup={tmp_path}", "--gt-only")
    assert p.returncode == 2 and "--gt-only needs --gt" in p.stderr


def test_gt_only_with_no_graded_closeup_is_refused(tmp_path: pathlib.Path) -> None:
    """A closeup folder with none of the ground-truth images must not run ungraded.

    Args:
        tmp_path: pytest temporary folder.
    """
    (tmp_path / "other.jpg").write_bytes(b"x")
    gt = str(ROOT / "scripts" / "eval_data" / "plate_text_front45.csv")
    p = _run_eval("--set", f"closeup={tmp_path}", "--gt", gt, "--gt-only")
    assert p.returncode == 2 and "left no close-up" in p.stderr


def test_private_out_inside_repo_is_refused(tmp_path: pathlib.Path) -> None:
    """Review PR #4: an unredacted CSV next to the redacted ones could get committed.

    Args:
        tmp_path: pytest temporary folder.
    """
    out = str(ROOT / "evals" / "plates_auto" / "x_private.csv")
    p = _run_eval("--set", f"scene={tmp_path}", "--private-out", out)
    assert p.returncode == 2 and "outside the repository" in p.stderr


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


def test_old_at_n_cap_form_fails_loudly(tmp_path: pathlib.Path) -> None:
    """Interrogate 2026-12-17: review_plates' 'folder@60' silently collected 0 images.

    Args:
        tmp_path: pytest temporary folder.
    """
    mod = _eval_module()
    for i in range(5):
        (tmp_path / f"{i}.png").write_bytes(b"x")
    with pytest.raises(NotADirectoryError, match="--cap x=N"):
        mod.collect([f"x={tmp_path}@2"], 0)
    assert len(mod.collect([f"x={tmp_path}"], 0, mod.parse_caps(["x=2"]))) == 2


def test_review_plates_takes_cap_options() -> None:
    """review_plates shares collect(), so it must pass --cap the same way."""
    text = (pathlib.Path(__file__).resolve().parents[1] / "scripts/review_plates.py").read_text()
    assert "collect(a.set, 0, parse_caps(a.cap))" in text
    assert "@60" not in text
