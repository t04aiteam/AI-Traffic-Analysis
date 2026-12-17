"""Every code-only deploy ships every first-party module the API imports.

The box 222 thin image, the c09 carry and the site kit copy only the paths in
`deploy/code_paths.txt` onto a server that already holds an older tree. When
`main.py` started importing `tracking.tracker_kind`, all three shipped main.py and
utils/ only, and the new code could not start on any of them.
"""

import ast
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _module_file(module: str) -> Path | None:
    """Repo file that defines a dotted module, or None for third-party modules."""
    base = ROOT.joinpath(*module.split("."))
    for candidate in (base.with_suffix(".py"), base / "__init__.py"):
        if candidate.is_file():
            return candidate
    return None


def _imported_modules(path: Path) -> set[str]:
    """Dotted names imported anywhere in a file, relative imports resolved."""
    tree = ast.parse(path.read_text(), filename=str(path))
    package = path.relative_to(ROOT).with_suffix("").parts[:-1]
    if path.name == "__init__.py":
        package = path.relative_to(ROOT).parts[:-1]
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            parent = (
                list(package[: len(package) - node.level + 1]) if node.level else []
            )
            base = ".".join(parent + ([node.module] if node.module else []))
            names.add(base)
            names.update(f"{base}.{alias.name}" for alias in node.names)
    return names


def _first_party_closure(entry: Path) -> set[str]:
    """Repo-relative paths of every repo .py file reachable by imports from entry."""
    seen: set[Path] = set()
    todo = [entry]
    while todo:
        path = todo.pop()
        if path in seen:
            continue
        seen.add(path)
        for name in _imported_modules(path):
            parts = name.split(".")
            for i in range(1, len(parts) + 1):
                found = _module_file(".".join(parts[:i]))
                if found is not None and found not in seen:
                    todo.append(found)
    return {p.relative_to(ROOT).as_posix() for p in seen}


def _code_paths() -> list[str]:
    """Pathspecs in deploy/code_paths.txt."""
    lines = (ROOT / "deploy/code_paths.txt").read_text().splitlines()
    return [line for line in lines if line and not line.startswith("#")]


def _shipped_files() -> set[str]:
    """Repo files the pathspecs select, untracked included."""
    out = subprocess.run(
        [
            "git",
            "ls-files",
            "--cached",
            "--others",
            "--exclude-standard",
            "--",
            *_code_paths(),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    return set(out.split())


def test_code_paths_cover_every_module_the_api_imports() -> None:
    """Every repo module reachable from main.py is in the shipped paths."""
    needed = _first_party_closure(ROOT / "main.py")
    optional = {
        p for p in needed if p.startswith("fusion_svc/")
    }  # imported only when installed
    missing = sorted(needed - optional - _shipped_files())
    assert "tracking/tracker_kind.py" in needed
    assert missing == [], f"deploy/code_paths.txt does not ship: {missing}"


def test_code_paths_ship_no_weights() -> None:
    """No file over 1 MB: the server keeps its own weights."""
    heavy = sorted(f for f in _shipped_files() if (ROOT / f).stat().st_size > 1_000_000)
    assert heavy == [], f"code-only deploys must not carry weights: {heavy}"


def test_every_deploy_script_reads_code_paths() -> None:
    """The three code-only deploys take their payload from one list."""
    for script in (
        "deploy/box222/deploy.sh",
        "deploy/carry/build.sh",
        "deploy/site/make_kit.sh",
    ):
        text = (ROOT / script).read_text()
        assert "code_paths.txt" in text, f"{script} hard-codes its payload"


def test_box222_dockerfile_copies_every_top_level_path() -> None:
    """The thin image copies every top-level path the zip carries."""
    copied = set(
        re.findall(
            r"^COPY (\S+) ", (ROOT / "deploy/box222/Dockerfile").read_text(), re.M
        )
    )
    tops = {f.split("/")[0] for f in _shipped_files()}
    assert tops <= copied, f"Dockerfile misses {sorted(tops - copied)}"


def test_site_backs_up_and_owns_every_top_level_path() -> None:
    """site.sh backs up and chowns every top-level folder it overwrites."""
    site = (ROOT / "deploy/site/site.sh").read_text()
    tops = {f.split("/")[0] for f in _shipped_files()} - {"main.py"}
    for top in tops:
        assert re.search(rf'get_file "\$APPDIR/{top}"', site), (
            f"site.sh does not back up {top}/"
        )
        assert re.search(rf"(chown -R|find) .*\b{top}\b", site), (
            f"site.sh fix_owner skips {top}/"
        )
