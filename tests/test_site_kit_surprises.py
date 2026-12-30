"""What c09 can throw at site.sh around the update itself: reboots, dropped sessions, sudo, odd disks, a busy GPU."""

import json
import os
import pathlib
import re
import shutil
import signal
import subprocess
import time

import pytest
from test_site_kit import _function
from test_site_kit_native import Host

pytestmark = pytest.mark.skipif(
    not pathlib.Path("/proc/net/tcp").exists(), reason="reads /proc (Linux)"
)


@pytest.fixture
def host(tmp_path: pathlib.Path):
    """A running API and its kit; the API is stopped afterwards.

    Args:
        tmp_path: pytest temp dir.

    Yields:
        The Host.
    """
    h = Host(tmp_path, "30A12345")
    yield h
    h.close()


def _run(h: Host, mode: str, **env: str) -> tuple:
    """Runs one command in the operator's terminal, not in the background part.

    Args:
        h: the host.
        mode: the command.
        **env: extra variables.

    Returns:
        (exit code, what the terminal showed).
    """
    clean = {k: v for k, v in h.env.items() if k != "SITE_DETACHED"}
    r = subprocess.run(
        ["bash", str(h.kit / "site.sh"), mode], env={**clean, **env}, stdin=subprocess.DEVNULL,
        capture_output=True, text=True, timeout=300, start_new_session=True,
    )
    return r.returncode, r.stdout + r.stderr


def _cut_off(h: Host) -> None:
    """Leaves the last update as a kill in the middle of it would.

    Args:
        h: the host.
    """
    (backup,) = (h.kit / "backups").iterdir()
    (backup / "IN_PROGRESS").write_text("")


def test_apply_finishes_an_update_that_was_cut_off_by_a_reboot(host: Host):
    assert host.site("apply")[0] == 0
    _cut_off(host)
    host.kill_api()
    rc, log = host.site("apply")
    assert (rc, host.code()) == (0, "new") and ">>> DONE" in log, log


# systemd with our service: starts main.py, and again 1 s after each end. `systemctl` reads what it writes.
SYSTEMD = """cd "$1"; trap 'kill "$pid"; exit' TERM
while :; do
  "$2" main.py "$3" & pid=$!; echo "$pid" > "$4/main-pid"; echo active > "$4/state"
  wait "$pid"; echo 0 > "$4/main-pid"; echo activating > "$4/state"; sleep 1
done
"""
SYSTEMCTL = """#!/bin/bash
case "$1" in
  is-active) cat "$SYSTEMD_STATE/state" ;;
  show) case "$*" in *MainPID*) cat "$SYSTEMD_STATE/main-pid" ;; *Restart*) echo always ;; esac ;;
  is-enabled) echo enabled ;;
esac
"""


def _command(folder: pathlib.Path, name: str, text: str) -> None:
    """Adds a stand-in command.

    Args:
        folder: a folder of the PATH; made when missing.
        name: the command.
        text: the script.
    """
    folder.mkdir(exist_ok=True)
    (folder / name).write_text(text)
    (folder / name).chmod(0o755)


def _our_service(h: Host, tmp_path: pathlib.Path) -> pathlib.Path:
    """Makes the kit see its own systemd service.

    Args:
        h: the host.
        tmp_path: pytest temp dir.

    Returns:
        The folder with the service's state.
    """
    state = tmp_path / "systemd"
    state.mkdir()
    (state / "main-pid").write_text("0")
    unit = tmp_path / "traffic-ai-api.service"
    unit.write_text(f"# Written by the traffic-ai site kit\nWorkingDirectory={h.app}\n")
    _command(tmp_path / "bin", "systemctl", SYSTEMCTL)
    h.env.update(
        SITE_UNIT_FILE=str(unit), SYSTEMD_STATE=str(state), PATH=f"{tmp_path / 'bin'}:{h.env['PATH']}"
    )
    return state


def test_rollback_leaves_one_api_when_systemd_keeps_restarting_a_broken_one(host: Host, tmp_path: pathlib.Path):
    assert host.site("apply")[0] == 0
    host.kill_api()
    (host.app / "utils" / "traffic_analysis.py").write_text("raise SystemExit(1)\n")
    state = _our_service(host, tmp_path)
    systemd = subprocess.Popen(["bash", "-c", SYSTEMD, "systemd", host.app, host.python, str(host.port), state], env=host.env)
    try:
        rc, log = host.site("rollback")
        time.sleep(3)
        assert (rc, host.code()) == (0, "old"), log
        assert host.pids() == [int((state / "main-pid").read_text())], log
    finally:
        systemd.terminate()
        systemd.wait()


def test_rollback_starts_the_api_itself_when_our_service_was_stopped(host: Host, tmp_path: pathlib.Path):
    assert host.site("apply")[0] == 0
    host.kill_api()
    (_our_service(host, tmp_path) / "state").write_text("inactive")
    (record,) = (host.kit / "backups").glob("*/launch.unit")
    record.write_text("traffic-ai-api.service")
    rc, log = host.site("rollback")
    assert (rc, host.code()) == (0, "old"), log


@pytest.mark.parametrize(
    ("cgroup", "unit"),
    [
        ("0::/system.slice/cron.service", ""),
        ("0::/system.slice/crond.service", ""),
        ("0::/system.slice/atd.service", ""),
        ("0::/system.slice/ssh.service", ""),
        ("0::/user.slice/user-1000.slice/session-4.scope", ""),
        ("0::/system.slice/traffic-ai-api.service", "traffic-ai-api.service"),
        ("12:pids:/system.slice/alpr.service\n0::/system.slice/alpr.service", "alpr.service"),
    ],
)
def test_an_api_started_by_cron_or_from_a_login_is_not_a_service(tmp_path: pathlib.Path, cgroup: str, unit: str):
    (tmp_path / "cgroup").write_text(cgroup + "\n")
    script = _function("service_of") + 'service_of "$1"'
    r = subprocess.run(["bash", "-c", script, "x", tmp_path / "cgroup"], capture_output=True, text=True)
    assert r.stdout.strip() == unit, r


def test_a_kit_on_a_disk_without_permissions_says_where_to_copy_it(host: Host, tmp_path: pathlib.Path):
    _command(tmp_path / "bin", "chmod", "#!/bin/sh\nexit 0\n")  # what vfat with umask 000 does
    host.env["PATH"] = f"{tmp_path / 'bin'}:{host.env['PATH']}"
    script = f'umask 000; exec bash "{host.kit}/site.sh" "$1"'
    clean = {k: v for k, v in host.env.items() if k != "SITE_DETACHED"}
    r = subprocess.run(["bash", "-c", script, "x", "check"], env=clean, capture_output=True, text=True, timeout=60)
    assert r.returncode == 1 and ">>> READY" not in r.stdout, r.stdout
    assert f"cp -r '{host.kit.parent}' ~/" in r.stdout and "ask Claude" not in r.stdout, r.stdout
    pids = host.pids()
    subprocess.run(["bash", "-c", script, "x", "apply"], env=host.env, timeout=60)
    (log,) = (host.kit / "logs").glob("apply-*.log")
    assert "~/" in log.read_text() and "Nothing was changed" in log.read_text(), log.read_text()
    assert host.pids() == pids and not list((host.kit / "backups").iterdir())


def test_a_kit_copied_with_mode_777_on_a_normal_disk_installs(host: Host):
    for p in (host.kit, *host.kit.rglob("*")):
        p.chmod(0o777)
    rc, log = host.site("apply")
    assert (rc, host.code()) == (0, "new"), log
    rc, log = host.site("rollback")
    assert (rc, host.code()) == (0, "old"), log


def test_a_backup_is_on_the_disk_before_it_counts_as_complete(host: Host, tmp_path: pathlib.Path):
    seen = tmp_path / "synced"
    _command(
        tmp_path / "bin", "sync",
        f'#!/bin/bash\n(shopt -s nullglob; echo "$(cd {host.kit}/backups && echo */code/main.py */COMPLETE */IN_PROGRESS) | $*") >> {seen}\n',
    )
    host.env["PATH"] = f"{tmp_path / 'bin'}:{host.env['PATH']}"
    rc, log = host.site("apply")
    assert rc == 0, log
    first, *_, last = seen.read_text().splitlines()
    assert "code/main.py" in first and "COMPLETE" not in first, seen.read_text()
    assert "IN_PROGRESS" in last and str(host.app) in last, seen.read_text()  # the new code, before the update counts as done
