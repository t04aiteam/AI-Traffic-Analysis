"""The scratch folders of the box 222 rehearsal: only what a run made is ever emptied.

/dev/shm is shared with other users, and the scripts empty their folder with a root container.
The scripts run here with /dev/shm moved into the test's folder and a stand-in docker that
really deletes what the root container would.
"""

import os
import pathlib
import subprocess

import pytest

CARRY = pathlib.Path(__file__).resolve().parents[1] / "deploy" / "carry"

DOCKER = r"""#!/usr/bin/env bash
echo "$*" >> "$BOX/docker.log"
ram=""; prev=""
for a in "$@"; do [ "$prev" = -v ] && case "$a" in *:/ram) ram="${a%:/ram}" ;; esac; prev="$a"; done
case "$1" in
  inspect) echo img ;;
  image) [ -f "$BOX/image" ] ;;
  commit) : > "$BOX/image" ;;
  history) echo 60MB ;;
  run) case "$ram" in "${BOX:?}"/*) rm -rf "${ram:?}"/* ;; esac ;;
  rmi) rm -f "${BOX:?}/image" ;;
esac
"""

STAT = r"""#!/bin/sh
# GNU `stat -c '%u %a'`; STUB_OTHERS names a folder that belongs to somebody else
[ "$2" = '%u %a' ] || exit 1
set -- "$3" $(/usr/bin/stat -c '%u %a' "$3" 2>/dev/null || /usr/bin/stat -f '%u %Lp' "$3")
if [ "$1" = "${STUB_OTHERS:-}" ]; then echo "4242 $3"; else echo "$2 $3"; fi
"""

DF = '#!/bin/sh\necho h\necho "/dev/x 999999 1 99999 1% /"\n'


class Box:
    """A folder that stands in for box 222."""

    def __init__(self, tmp: pathlib.Path):
        """Copy the scripts and lay out /dev/shm.

        Args:
            tmp: pytest temp dir.
        """
        self.tmp, self.shm, bin_ = tmp, tmp / "shm", tmp / "bin"
        for folder in (self.shm, bin_, tmp / "scripts"):
            folder.mkdir()
        for name, text in {"docker": DOCKER, "stat": STAT, "df": DF}.items():
            (bin_ / name).write_text(text)
            (bin_ / name).chmod(0o755)
        for name in ("rehearse_py312.sh", "gpu_read_222.sh"):
            (tmp / "scripts" / name).write_text((CARRY / name).read_text().replace("/dev/shm", str(self.shm)))
        self.env = {**os.environ, "PATH": f"{bin_}:{os.environ['PATH']}", "BOX": str(tmp)}

    def run(self, script: str, *args: str, **env: str) -> subprocess.CompletedProcess:
        """Run one script as on the box.

        Args:
            script: file name.
            *args: its arguments.
            **env: extra environment.

        Returns:
            The finished process.
        """
        return subprocess.run(
            ["bash", str(self.tmp / "scripts" / script), *args], env={**self.env, **env},
            capture_output=True, text=True, timeout=60, stdin=subprocess.DEVNULL,
        )

    def plant(self, name: str, kind: str) -> dict:
        """Put something of somebody else's where a script keeps its scratch files.

        Args:
            name: entry in /dev/shm.
            kind: "link" to a folder, "other owner" folder, or "open mode" folder.

        Returns:
            The environment that goes with it.
        """
        path = self.shm / name
        self.keep = self.tmp / "theirs" if kind == "link" else path
        self.keep.mkdir()
        self.keep.chmod(0o775 if kind == "open mode" else 0o700)
        (self.keep / "READY").write_text("theirs")
        (self.keep / "data").write_text("theirs")
        if kind == "link":
            path.symlink_to(self.keep)
        return {"STUB_OTHERS": str(path)} if kind == "other owner" else {}

    def survived(self) -> bool:
        """Whether the planted files are all still there.

        Returns:
            True when they are.
        """
        return all((self.keep / n).exists() and (self.keep / n).read_text() == "theirs" for n in ("READY", "data"))


@pytest.mark.parametrize("kind", ["link", "other owner", "open mode"])
@pytest.mark.parametrize("step", ["build", "clean"])
def test_a_py312_folder_that_is_not_ours_is_refused_and_left_alone(tmp_path: pathlib.Path, kind: str, step: str):
    """Neither reused nor emptied.

    Args:
        tmp_path: pytest temp dir.
        kind: what sits at the path.
        step: rehearse_py312.sh command.
    """
    box = Box(tmp_path)
    env = box.plant("carry-rehearse-py312", kind)
    (tmp_path / "image").write_text("")
    r = box.run("rehearse_py312.sh", step, "img", **env)
    assert r.returncode != 0 and "not a folder of ours" in r.stderr, r.stdout + r.stderr
    assert box.survived()


def test_our_own_py312_folder_is_reused_and_then_removed(tmp_path: pathlib.Path):
    """build, build again, clean: private outside, readable by the API's user inside.

    Args:
        tmp_path: pytest temp dir.
    """
    box = Box(tmp_path)
    ram = box.shm / "carry-rehearse-py312"
    r = box.run("rehearse_py312.sh", "build", "img")
    assert r.returncode == 0, r.stdout + r.stderr
    assert ram.stat().st_mode & 0o777 == 0o700 and (ram / "py312").stat().st_mode & 0o777 == 0o755
    assert f"{ram}/py312:/opt/py312" in (tmp_path / "docker.log").read_text()
    r = box.run("rehearse_py312.sh", "build", "img")
    assert r.returncode == 0 and "reusing" in r.stdout, r.stdout + r.stderr
    r = box.run("rehearse_py312.sh", "clean", "img")
    assert r.returncode == 0 and not ram.exists(), r.stdout + r.stderr


@pytest.mark.parametrize("kind", ["link", "other owner"])
def test_the_gpu_read_never_touches_a_folder_it_did_not_make(tmp_path: pathlib.Path, kind: str):
    """Somebody else's folder or link at the old fixed name keeps its files.

    Args:
        tmp_path: pytest temp dir.
        kind: what sits at the path.
    """
    box = Box(tmp_path)
    env = box.plant("carry-rehearse-gpu-read", kind)
    r = box.run("gpu_read_222.sh", "--no-gpu", ON_BOX="1", PACKAGE="w.tar.gz", **env)
    assert box.survived(), r.stdout + r.stderr
    assert sorted(p.name for p in box.shm.iterdir()) == ["carry-rehearse-gpu-read"], r.stdout + r.stderr


def test_a_gpu_read_that_cannot_make_its_folder_removes_nothing(tmp_path: pathlib.Path):
    """mktemp fails: no cleanup runs at all.

    Args:
        tmp_path: pytest temp dir.
    """
    box = Box(tmp_path)
    box.shm.rmdir()
    r = box.run("gpu_read_222.sh", "--no-gpu", ON_BOX="1", PACKAGE="w.tar.gz")
    assert r.returncode != 0 and "cleaned up" not in r.stdout, r.stdout + r.stderr
    log = tmp_path / "docker.log"
    assert not log.exists() or "rm -f" not in log.read_text()
