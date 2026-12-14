"""runtime.env: the settings path for site deploys that cannot change container env."""

import os
import pathlib

import pytest

from utils.runtime_env import load_runtime_env


def test_sets_missing_keys_and_skips_comments(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("RT_A", raising=False)
    monkeypatch.delenv("RT_B", raising=False)
    f = tmp_path / "runtime.env"
    f.write_text("# comment\n\nRT_A=60\n RT_B = x=y \nno_equals_line\n")
    assert load_runtime_env(f) == {"RT_A": "60", "RT_B": "x=y"}
    assert os.environ["RT_A"] == "60" and os.environ["RT_B"] == "x=y"


def test_real_env_wins(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("RT_A", "0")
    f = tmp_path / "runtime.env"
    f.write_text("RT_A=60\n")
    assert load_runtime_env(f) == {}
    assert os.environ["RT_A"] == "0"


def test_missing_file_is_noop(tmp_path: pathlib.Path):
    assert load_runtime_env(tmp_path / "nope.env") == {}


def test_crlf_file_from_windows(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("RT_C", raising=False)
    f = tmp_path / "runtime.env"
    f.write_bytes(b"RT_C=60\r\n")
    load_runtime_env(f)
    assert os.environ["RT_C"] == "60"
