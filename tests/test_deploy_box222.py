"""deploy.sh against a fake ssh: change order, rollback, base image check."""

import os
import pathlib
import shutil
import subprocess

import pytest

REPO = pathlib.Path(__file__).resolve().parents[1]
BOX222 = REPO / "deploy" / "box222"

FAKE_SSH = r"""#!/bin/bash
cmd="${@: -1}"
echo "$cmd" >> "$FAKE_LOG"
case "$cmd" in
  *"docker stop traffic-ai-7862"*) exit "${FAKE_STOP_RC:-0}" ;;
  *"docker image inspect"*) echo "$FAKE_BASE_ID" ;;
  *"Labels"*) echo "$FAKE_RUNNING_BASE_ID" ;;
  *"docker build"*) exit "${FAKE_BUILD_RC:-0}" ;;
  *"docker run -d --name traffic-ai-7862"*) exit "${FAKE_RUN_RC:-0}" ;;
  *"curl -sf"*) exit "${FAKE_HEALTH_RC:-0}" ;;
esac
exit 0
"""


@pytest.fixture
def workdir(tmp_path: pathlib.Path) -> pathlib.Path:
    """A throwaway git repo with deploy.sh, the Dockerfile and fake ssh/scp on PATH."""
    repo = tmp_path / "repo"
    (repo / "deploy" / "box222").mkdir(parents=True)
    (repo / "utils").mkdir()
    (repo / "main.py").write_text("x")
    (repo / "utils" / "a.py").write_text("x")
    (repo / "tracking").mkdir()
    (repo / "tracking" / "t.py").write_text("x")
    shutil.copy(REPO / "deploy" / "code_paths.txt", repo / "deploy" / "code_paths.txt")
    for name in ("deploy.sh", "Dockerfile"):
        shutil.copy(BOX222 / name, repo / "deploy" / "box222" / name)
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "ssh").write_text(FAKE_SSH)
    (bin_dir / "scp").write_text("#!/bin/sh\nexit 0\n")
    for p in bin_dir.iterdir():
        p.chmod(0o755)
    git = ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t"]
    subprocess.run([*git, "init", "-q"], check=True)
    subprocess.run([*git, "add", "."], check=True)
    subprocess.run([*git, "commit", "-q", "-m", "x"], check=True)
    return tmp_path


def _deploy(work: pathlib.Path, mode: str, **env: str) -> tuple:
    log = work / "ssh.log"
    log.write_text("")
    r = subprocess.run(
        ["bash", str(work / "repo" / "deploy" / "box222" / "deploy.sh"), mode],
        env={
            **os.environ,
            "PATH": f"{work / 'bin'}:{os.environ['PATH']}",
            "TMPDIR": str(work),
            "FAKE_LOG": str(log),
            "FAKE_BASE_ID": "sha256:new",
            "FAKE_RUNNING_BASE_ID": "sha256:new",
            **env,
        },
        capture_output=True,
        text=True,
        timeout=60,
    )
    return r, log.read_text().splitlines()


def _index(calls: list, needle: str) -> int:
    return next(i for i, c in enumerate(calls) if needle in c)


def test_promote_builds_before_renaming_and_records_the_base(workdir: pathlib.Path):
    r, calls = _deploy(workdir, "promote")
    assert r.returncode == 0, r.stderr
    assert "promoted traffic-ai:cpu-" in r.stdout
    assert _index(calls, "docker build") < _index(
        calls, "docker rename traffic-ai-7862 traffic-ai-7862-prev"
    )
    assert "--build-arg BASE_ID=sha256:new" in calls[_index(calls, "docker build")]
    assert not [
        c
        for c in calls
        if "rolling back" in c
        or "docker rename traffic-ai-7862-prev traffic-ai-7862" in c
    ]


@pytest.mark.parametrize("failure", [{"FAKE_RUN_RC": "1"}, {"FAKE_HEALTH_RC": "1"}])
def test_failed_promote_puts_the_previous_container_back(
    workdir: pathlib.Path, failure: dict
):
    r, calls = _deploy(workdir, "promote", **failure)
    assert r.returncode == 1
    assert "rolling back to traffic-ai-7862-prev" in r.stderr
    renamed = _index(calls, "docker rename traffic-ai-7862 traffic-ai-7862-prev")
    restored = _index(calls, "docker rename traffic-ai-7862-prev traffic-ai-7862")
    assert renamed < restored
    assert "docker start traffic-ai-7862" in calls[restored]


def test_failed_build_renames_nothing(workdir: pathlib.Path):
    r, calls = _deploy(workdir, "promote", FAKE_BUILD_RC="1")
    assert r.returncode != 0
    assert not [
        c
        for c in calls
        if "docker rename" in c or "docker stop" in c or "docker run" in c
    ], calls


def test_promote_refuses_a_base_that_changed_since_the_running_container(
    workdir: pathlib.Path,
):
    r, calls = _deploy(workdir, "promote", FAKE_RUNNING_BASE_ID="sha256:old")
    assert r.returncode == 1
    assert "built on sha256:old" in r.stderr
    assert not [
        c
        for c in calls
        if "docker build" in c or "docker rename" in c or "docker stop" in c
    ], calls


def test_promote_accepts_a_changed_base_when_told_to(workdir: pathlib.Path):
    r, _ = _deploy(
        workdir,
        "promote",
        FAKE_RUNNING_BASE_ID="sha256:old",
        DEPLOY_ACCEPT_NEW_BASE="1",
    )
    assert r.returncode == 0, r.stderr


def test_promote_without_a_recorded_base_goes_ahead_and_records_it(
    workdir: pathlib.Path,
):
    r, calls = _deploy(workdir, "promote", FAKE_RUNNING_BASE_ID="")
    assert r.returncode == 0, r.stderr
    assert "BASE_ID=sha256:new" in calls[_index(calls, "docker build")]


def test_dockerfile_labels_the_image_with_its_base():
    text = (BOX222 / "Dockerfile").read_text()
    assert "ARG BASE_ID" in text and "LABEL traffic-ai.base-id=${BASE_ID}" in text


@pytest.mark.parametrize("value", ["0", "false", "yes"])
def test_promote_refuses_a_changed_base_unless_told_exactly_1(
    workdir: pathlib.Path, value: str
):
    r, calls = _deploy(
        workdir,
        "promote",
        FAKE_RUNNING_BASE_ID="sha256:old",
        DEPLOY_ACCEPT_NEW_BASE=value,
    )
    assert r.returncode == 1
    assert "built on sha256:old" in r.stderr
    assert not [c for c in calls if "docker build" in c or "docker stop" in c], calls


def test_failed_stop_or_rename_restarts_the_running_container(workdir: pathlib.Path):
    r, calls = _deploy(workdir, "promote", FAKE_STOP_RC="1")
    assert r.returncode == 1
    assert "rolling back" in r.stderr
    restore = calls[-1]
    assert "docker inspect traffic-ai-7862-prev" in restore
    assert restore.endswith("docker start traffic-ai-7862")
    assert not [c for c in calls if "docker run" in c], calls


def test_promote_ships_the_tracking_package(workdir: pathlib.Path):
    import zipfile

    r, _ = _deploy(workdir, "promote")
    assert r.returncode == 0, r.stderr
    (archive,) = workdir.glob("traffic-ai-*.zip")
    assert "tracking/t.py" in zipfile.ZipFile(archive).namelist()
