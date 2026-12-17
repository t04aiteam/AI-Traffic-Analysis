"""identify_commit.py: name the known commit that the running code matches."""

import hashlib
import pathlib
import subprocess
import sys

SCRIPT = (
    pathlib.Path(__file__).resolve().parents[1]
    / "deploy"
    / "site"
    / "identify_commit.py"
)


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _identify(app: pathlib.Path, known: str) -> str:
    r = subprocess.run(
        [sys.executable, "-I", "-c", SCRIPT.read_text(), str(app)],
        input=known,
        capture_output=True,
        text=True,
        check=True,
    )
    return r.stdout.strip()


def test_names_the_commit_whose_every_file_matches(tmp_path: pathlib.Path):
    (tmp_path / "main.py").write_text("v2")
    (tmp_path / "utils").mkdir()
    (tmp_path / "utils" / "a.py").write_text("a")
    known = (
        f"c1 main.py {_sha('v1')}\nc2 main.py {_sha('v2')}\nc2 utils/a.py {_sha('a')}\n"
    )
    assert _identify(tmp_path, known) == "c2"


def test_prints_nothing_when_no_commit_matches(tmp_path: pathlib.Path):
    (tmp_path / "main.py").write_text("edited on the server")
    assert _identify(tmp_path, f"c1 main.py {_sha('v1')}\n") == ""


def test_a_missing_file_never_matches(tmp_path: pathlib.Path):
    (tmp_path / "main.py").write_text("v1")
    known = f"c1 main.py {_sha('v1')}\nc1 utils/a.py {_sha('a')}\n"
    assert _identify(tmp_path, known) == ""


def test_the_commit_covering_most_files_wins_a_tie_of_hashes(tmp_path: pathlib.Path):
    (tmp_path / "main.py").write_text("v1")
    (tmp_path / "b.py").write_text("b")
    known = (
        f"small main.py {_sha('v1')}\nbig main.py {_sha('v1')}\nbig b.py {_sha('b')}\n"
    )
    assert _identify(tmp_path, known) == "big"
