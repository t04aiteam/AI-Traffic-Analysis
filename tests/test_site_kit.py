"""deploy/site/site.sh against a stub docker: guards that must hold before touching a container."""

import os
import pathlib
import subprocess

SITE = pathlib.Path(__file__).resolve().parents[1] / "deploy" / "site" / "site.sh"

# Answers only what site.sh asks before it changes anything; logs every call.
STUB_DOCKER = r"""#!/usr/bin/env bash
echo "$*" >> "$STUB_LOG"
case "$1" in
  ps) exit 0 ;;
  port) exit 0 ;;
  inspect)
    case "$*" in
      *State.Running*) echo true ;;
      *WorkingDir*) echo /app ;;
      *Config.Image*) echo img ;;
    esac
    exit 0 ;;
  exec)
    case "$*" in
      *"/proc/"*) printf /app/.venv/bin/python ;;
      *urllib*) printf '{"status":"healthy"}' ;;
    esac
    exit 0 ;;
  *) exit 0 ;;
esac
"""


def _kit(tmp_path: pathlib.Path) -> tuple:
    """Kit folder with a pending (interrupted) backup that belongs to container `other`.

    Args:
        tmp_path: pytest temp dir.

    Returns:
        (kit dir, env for running site.sh, docker call log path).
    """
    kit = tmp_path / "kit"
    kit.mkdir()
    (kit / "site.sh").write_text(SITE.read_text())
    (kit / "code.tar").write_bytes(b"x")
    (kit / "VERSION").write_text("abc 2026-12-14 test\n")
    (kit / "SHA256SUMS").write_text("")
    pending = kit / "backups" / "20261214-000000"
    (pending / "code").mkdir(parents=True)
    (pending / "code" / "main.py").write_text("old")
    (pending / "container").write_text("other")
    (pending / "IN_PROGRESS").write_text("")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for name, body in {"docker": STUB_DOCKER, "sha256sum": "#!/bin/sh\nexit 0\n"}.items():
        p = bin_dir / name
        p.write_text(body)
        p.chmod(0o755)
    log = tmp_path / "docker.log"
    env = {**os.environ, "PATH": f"{bin_dir}:{os.environ['PATH']}", "STUB_LOG": str(log),
           "CONTAINER": "target", "SITE_DETACHED": "1"}
    return kit, env, log


def test_pending_backup_of_another_container_is_never_restored(tmp_path: pathlib.Path):
    kit, env, log = _kit(tmp_path)
    r = subprocess.run(["bash", str(kit / "site.sh"), "apply"], env=env, capture_output=True, text=True, timeout=60)
    out = (kit / "logs").glob("apply-*.log")
    text = "".join(p.read_text() for p in out)
    assert r.returncode != 0
    assert "interrupted update of container 'other' is pending" in text
    calls = log.read_text().splitlines()
    assert not [c for c in calls if c.startswith("cp ")], calls  # nothing copied into or out of 'target'
    assert (kit / "backups" / "20261214-000000" / "IN_PROGRESS").exists()
