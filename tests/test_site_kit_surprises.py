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
from test_site_kit_native_gpu import GpuHost, _start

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


class BusyHost(Host):
    """An API that answers 503 as often as the file `busy` in its folder says."""

    def _write_code(self, folder: pathlib.Path, code: str, plate: str, starts_in: int = 0) -> None:
        """Writes one version of the API.

        Args:
            folder: where main.py and utils/ go.
            code: name of the version.
            plate: the plate it reads.
            starts_in: seconds before it opens its port.
        """
        super()._write_code(folder, code, plate, starts_in)
        main = (folder / "main.py").read_text()
        read = "        self.reply({\"results\""
        assert main.count(read) == 1
        (folder / "main.py").write_text(main.replace(read, """        busy = json.load(open("busy")) if os.path.exists("busy") else {"times": 0}
        if busy["times"]:
            json.dump({**busy, "times": busy["times"] - 1}, open("busy", "w"))
            self.send_response(503); self.send_header("Retry-After", "1"); self.end_headers()
            self.wfile.write(json.dumps({"detail": busy["detail"]}).encode()); return
""" + read))

    def busy(self, times: int, detail: str = "GPU 0 has 10 MiB free, this load needs 500 MiB") -> None:
        """Sets how often the API answers 503 from now on.

        Args:
            times: number of answers; -1 for ever.
            detail: the reason it gives.
        """
        (self.app / "busy").write_text(json.dumps({"times": times, "detail": detail}))


@pytest.fixture
def busy_host(tmp_path: pathlib.Path):
    """A BusyHost that is not busy yet.

    Args:
        tmp_path: pytest temp dir.

    Yields:
        The host.
    """
    h = BusyHost(tmp_path, "30A12345")
    h.env["SITE_SMOKE_WAIT"] = "5"
    yield h
    h.close()


def test_the_test_read_waits_for_a_card_that_is_busy_for_a_moment(busy_host: BusyHost):
    busy_host.busy(2)
    rc, log = busy_host.site("apply")
    assert (rc, busy_host.code()) == (0, "new") and "test image read OK" in log, log
    assert "NOT TESTED" not in log, log


@pytest.mark.parametrize(
    "reason",
    [
        "GPU 0 has 10 MiB free, this load needs 500 MiB (vehicle); try again later",
        "another service is still loading onto GPU 0 after 120 s (/tmp/tts-gpu0.lock)",
    ],
)
def test_a_card_that_stays_busy_keeps_the_update_and_says_it_is_not_tested(busy_host: BusyHost, reason: str):
    busy_host.busy(-1, reason)
    rc, log = busy_host.site("apply")
    assert (rc, busy_host.code()) == (0, "new") and ">>> DONE" in log, log
    assert ">>> NOT TESTED WITH AN IMAGE" in log and "test image read OK" not in log, log
    assert "ROLLED BACK" not in log and not list(busy_host.kit.glob("backups/*/IN_PROGRESS")), log
    busy_host.busy(0)
    rc, log = busy_host.site("apply")  # the command it names tests again
    assert rc == 0 and "test image read OK" in log and "NOT TESTED" not in log, log


def test_a_worker_that_never_answers_is_not_a_busy_card(busy_host: BusyHost):
    busy_host.busy(-1, "Inference worker unavailable")
    rc, log = busy_host.site("apply")
    assert rc == 1 and ">>> ROLLED BACK" in log and busy_host.code() == "old", log


HOSTILE_KB = "UNPACKED_KB=a[$(touch pwned)]"


@pytest.mark.parametrize(
    "answer",
    [
        {"conf": "../../evil"},
        {"conf": "cu13 cu12"},
        {"site": "/tmp/$(touch pwned)/site-packages"},
        {"site": "/tmp/x/../site-packages"},
        {"entries": "onnxruntime $(touch pwned).dist-info"},
        {"entries": "onnxruntime *"},
        {"entries": "onnxruntime -rf.dist-info"},
        {"linked": "$(touch pwned)"},
        {"writable": "$(touch pwned)"},
    ],
    ids=lambda answer: " ".join(f"{k}={v}" for k, v in answer.items()).replace("/", "|"),
)
def test_a_hostile_answer_of_the_apis_python_costs_only_the_gpu_package(
    tmp_path: pathlib.Path, request: pytest.FixtureRequest, answer: dict
):
    h = _start(tmp_path, request)
    (tmp_path / "evil.conf").write_text((h.kit / "wheels" / "cu13.conf").read_text().replace("UNPACKED_KB=1", HOSTILE_KB))
    asked = h.kit / "gpu_package.py"
    text = asked.read_text()
    assert text.count("    for key, value in facts.items():") == 1
    asked.write_text(text.replace("    for key, value in facts.items():", f"    facts.update({answer!r})\n    for key, value in facts.items():"))
    h.seal()
    _stays_out(h, tmp_path)


@pytest.mark.parametrize("line", [HOSTILE_KB, "PACKAGE=../ort-13.tar.gz", "WHEEL=onnxruntime_gpu-$(touch pwned)-x.whl"])
def test_a_package_file_with_an_unusual_value_costs_only_the_gpu_package(
    tmp_path: pathlib.Path, request: pytest.FixtureRequest, line: str
):
    h = _start(tmp_path, request)
    conf = h.kit / "wheels" / "cu13.conf"
    key = line.split("=")[0]
    conf.write_text(re.sub(rf"^{key}=.*$", lambda _: line, conf.read_text(), flags=re.M))
    h.seal()
    _stays_out(h, tmp_path)


def _stays_out(h: GpuHost, tmp_path: pathlib.Path) -> None:
    """The code update ends well, the package is left alone, and nothing hostile ran.

    Args:
        h: the host.
        tmp_path: pytest temp dir.
    """
    before = h.snapshot()
    rc, log = h.site("apply")
    assert (rc, h.code()) == (0, "new") and ">>> DONE" in log, log
    assert ">>> GPU PACKAGE NOT INSTALLED" in log and h.snapshot() == before, log
    assert not list(tmp_path.rglob("pwned*")), log


RUN_SH = pathlib.Path(__file__).resolve().parents[1] / "deploy" / "carry" / "run.sh"
SERVE = """import os, pathlib, sys, time
sys.path.insert(0, sys.argv[1])
import test_site_kit_native as n
h = n.Host(pathlib.Path(sys.argv[2]), "30A12345")
pathlib.Path(sys.argv[2], "port").write_text(str(h.port))
time.sleep(600)
"""
USER = {"user": 1000, "group": 1000, "extra_groups": []}


@pytest.fixture
def sudo_host(tmp_path: pathlib.Path):
    """An API and a carry kit of user 1000, for tests that run as root (in Docker with --cap-add SYS_PTRACE).

    Args:
        tmp_path: pytest temp dir.

    Yields:
        (kit folder, function that runs `kit/run.sh <mode>` with subprocess.run's user arguments).
    """
    if os.geteuid() != 0:
        pytest.skip("plays sudo: needs root")
    home = tmp_path / "home"
    home.mkdir()
    for p in (home, *(p for p in home.parents if str(p).startswith("/tmp/"))):
        p.chmod(0o755)
    os.chown(home, 1000, 1000)
    env = {**os.environ, "HOME": str(home), "PYTHONDONTWRITEBYTECODE": "1"}
    keeper = subprocess.Popen(
        [shutil.which("python3"), "-c", SERVE, pathlib.Path(__file__).parent, home], env=env, start_new_session=True, **USER
    )
    deadline = time.time() + 30
    while not (home / "port").exists():
        assert time.time() < deadline
        time.sleep(0.2)
    env.update(PORT=(home / "port").read_text(), PYTHONPATH=str(home / "stubs"), SITE_HEALTH_WAIT="20")
    kit = home / "kit"
    (kit / "run.sh").write_text(RUN_SH.read_text())
    (kit / "backups").rmdir()

    def run(mode: str, port: str = env["PORT"], **who: object) -> subprocess.CompletedProcess:
        return subprocess.run(
            ["bash", kit / "run.sh", mode], env={**env, "PORT": port}, stdin=subprocess.DEVNULL,
            capture_output=True, text=True, timeout=200, **who,
        )

    yield kit, run
    os.killpg(keeper.pid, signal.SIGKILL)
    subprocess.run(["pkill", "-9", "-u", "1000", "-f", "main.py"])
    keeper.wait()


def test_sudo_by_mistake_leaves_nothing_and_the_command_it_prints_works(sudo_host: tuple):
    kit, run = sudo_host
    before = sorted(kit.rglob("*"))
    for mode in ("check", "apply", "rollback"):
        r = run(mode)
        assert r.returncode == 1 and f"Run it without sudo: bash {kit}/run.sh {mode}" in r.stdout, r.stdout + r.stderr
    assert sorted(kit.rglob("*")) == before
    for mode in ("check", "apply", "rollback"):
        r = run(mode, **USER)
        assert r.returncode == 0, r.stdout + r.stderr


def test_sudo_follows_no_planted_link_and_trusts_no_program_on_the_port(sudo_host: tuple, tmp_path: pathlib.Path):
    kit, run = sudo_host
    theirs = tmp_path / "root-only"
    theirs.mkdir(mode=0o700)
    (theirs / "secret").write_text("x")
    for name in ("logs", "backups", ".lock"):
        (kit / name).symlink_to(theirs / "secret" if name == ".lock" else theirs)
        os.chown(kit / name, 1000, 1000, follow_symlinks=False)
    other = subprocess.Popen(
        ["python3", "-m", "http.server", "18999", "--bind", "127.0.0.1"], user=1001, group=1001, extra_groups=[],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, cwd="/",
    )
    try:
        time.sleep(2)
        for name in ("logs", "backups", ".lock", ""):
            r = run("check")
            assert r.returncode == 1 and (f"{name} is a link" if name else "without sudo") in r.stdout, r.stdout + r.stderr
            if name:
                (kit / name).unlink()
        r = run("apply", port="18999")
        assert r.returncode == 1 and "runs as user 1001, and this kit belongs to" in r.stdout, r.stdout + r.stderr
    finally:
        other.kill()
        other.wait()
    assert [(p.name, p.stat().st_uid) for p in theirs.iterdir()] == [("secret", 0)]
    assert theirs.stat().st_uid == 0 and (theirs / "secret").read_text() == "x"


START = r"bash \S*site\.sh start"


def test_after_a_reboot_one_command_starts_the_updated_api_again(host: Host):
    assert host.site("apply")[0] == 0
    host.kill_api()
    for mode in ("check", "status", "apply"):
        rc, out = host.site(mode)
        assert rc == 1 and re.search(START, out) and "NO SAFE OPTION" not in out, out
    rc, out = _run(host, "start")
    assert (rc, host.code()) == (0, "new") and ">>> STARTED" in out, out
    pids = host.pids()
    rc, out = _run(host, "start")
    assert rc == 0 and "already running" in out and host.pids() == pids, out
    rc, out = _run(host, "check")
    assert rc == 0 and "is already running" in out, out


def test_a_new_kit_starts_the_api_from_the_record_of_an_earlier_kit_and_updates_it(host: Host, tmp_path: pathlib.Path):
    assert host.site("apply")[0] == 0
    assert host.site("rollback")[0] == 0
    host.kill_api()
    newer = tmp_path / "traffic-ai-update-b" / "kit"
    shutil.copytree(host.kit, newer, ignore=shutil.ignore_patterns("logs", "backups", ".lock"))
    host.kit = newer
    rc, out = _run(host, "check")
    assert rc == 1 and re.search(START, out), out
    rc, out = _run(host, "start")
    assert (rc, host.code()) == (0, "old"), out
    rc, log = host.site("apply")
    assert (rc, host.code()) == (0, "new"), log


class FolderHost(Host):
    """An API that c09's operator starts with `.venv/bin/python3 main.py`; the port comes from the environment."""

    def _write_code(self, folder: pathlib.Path, code: str, plate: str, starts_in: int = 0) -> None:
        """Writes one version of the API, with a venv next to it.

        Args:
            folder: where main.py and utils/ go.
            code: name of the version.
            plate: the plate it reads.
            starts_in: seconds before it opens its port.
        """
        super()._write_code(folder, code, plate, starts_in)
        main = folder / "main.py"
        main.write_text(main.read_text().replace("int(sys.argv[1])", 'int((sys.argv[1:] or [os.environ["PORT"]])[0])'))
        if code == "old":
            (folder / ".venv" / "bin").mkdir(parents=True)
            (folder / ".venv" / "bin" / "python3").symlink_to(shutil.which("python3"))

    def close(self) -> None:
        """Ends every API of this test, also one started without the port as an argument."""
        for p in pathlib.Path("/proc").glob("[0-9]*"):
            try:
                if os.readlink(p / "cwd").startswith(str(self.app.parent)) and b"main.py" in (p / "cmdline").read_bytes():
                    os.kill(int(p.name), signal.SIGKILL)
            except OSError:
                continue
        super().close()


@pytest.fixture
def folder_host(tmp_path: pathlib.Path):
    """A stopped API that no kit ever recorded.

    Args:
        tmp_path: pytest temp dir.

    Yields:
        The host.
    """
    h = FolderHost(tmp_path, "30A12345")
    h.kill_api()
    yield h
    h.close()


def test_without_any_record_the_api_starts_from_its_folder_and_the_update_goes_on(folder_host: FolderHost):
    rc, out = _run(folder_host, "check")
    assert rc == 1 and re.search(START, out) and str(folder_host.app) in out, out
    rc, out = _run(folder_host, "start")
    assert (rc, folder_host.code()) == (0, "old"), out
    rc, log = folder_host.site("apply")
    assert (rc, folder_host.code()) == (0, "new") and ">>> DONE" in log, log
    rc, log = folder_host.site("rollback")
    assert (rc, folder_host.code()) == (0, "old"), log


def test_with_two_possible_folders_the_operator_names_one(folder_host: FolderHost, tmp_path: pathlib.Path):
    shutil.copytree(folder_host.app, tmp_path / "copy", symlinks=True)
    for mode in ("check", "start"):
        rc, out = _run(folder_host, mode)
        assert rc == 1 and folder_host.code() == "down", out
        assert f"APPDIR={folder_host.app} bash" in out and f"APPDIR={tmp_path / 'copy'} bash" in out, out
    rc, out = _run(folder_host, "start", APPDIR=str(folder_host.app))
    assert (rc, folder_host.code()) == (0, "old"), out


def test_start_waits_for_an_api_that_is_starting_already(tmp_path: pathlib.Path):
    h = Host(tmp_path, "30A12345", old_starts_in=8)
    try:
        assert h.site("apply")[0] == 0
        assert h.site("rollback")[0] == 0
        h.kill_api()
        api = subprocess.Popen([h.python, "main.py", str(h.port)], cwd=h.app, env=h.env)
        time.sleep(1)
        rc, out = _run(h, "check")
        assert rc == 1 and ">>> WAIT: the API is starting" in out, out
        rc, out = _run(h, "start")
        assert rc == 0 and h.pids() == [api.pid], out
        api.kill()
        api.wait()
    finally:
        h.close()


def test_start_does_not_start_half_an_update(host: Host):
    assert host.site("apply")[0] == 0
    _cut_off(host)
    host.kill_api()
    rc, out = _run(host, "start")
    assert rc == 1 and host.code() == "down" and re.search(r"To finish it: bash \S*site\.sh apply", out), out


CRONTAB = """#!/bin/bash
case "$1" in -l) cat "$HOME/tab" 2>/dev/null ;; -) cat > "$HOME/tab.new"; mv "$HOME/tab.new" "$HOME/tab" ;; esac
"""


@pytest.fixture
def cron(host: Host, tmp_path: pathlib.Path):
    """A server where cron runs; option 1 of the plan is then the start at boot by crontab.

    Args:
        host: the host.
        tmp_path: pytest temp dir.

    Yields:
        The crontab file.
    """
    _command(tmp_path / "bin", "crontab", CRONTAB)
    shutil.copy(shutil.which("sleep"), tmp_path / "bin" / "cron")
    daemon = subprocess.Popen([tmp_path / "bin" / "cron", "600"])
    host.env["PATH"] = f"{tmp_path / 'bin'}:{host.env['PATH']}"
    yield tmp_path / "tab"
    daemon.kill()
    daemon.wait()


def _pick_1_and_drop(h: Host) -> str:
    """Picks the recommended option, and closes the SSH session as soon as the backup is made.

    Args:
        h: the host.

    Returns:
        The log of the update, once it has ended.
    """
    env = {k: v for k, v in h.env.items() if k != "SITE_DETACHED"}
    ssh = subprocess.Popen(
        ["bash", h.kit / "site.sh"], env={**env, "CHOICE": "1"}, start_new_session=True,
        stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    deadline = time.time() + 60
    log = ""
    while "backup of running code" not in log:
        assert time.time() < deadline, log
        time.sleep(0.05)
        log = "".join(p.read_text() for p in (h.kit / "logs").glob("apply-*.log"))
    os.killpg(ssh.pid, signal.SIGHUP)
    ssh.wait()
    while not list((h.kit / "logs").glob("apply-*.rc")):
        assert time.time() < deadline
        time.sleep(0.1)
    (log_file,) = (h.kit / "logs").glob("apply-*.log")
    return log_file.read_text()


def test_a_dropped_session_does_not_lose_the_chosen_crontab_start(host: Host, cron: pathlib.Path):
    log = _pick_1_and_drop(host)
    assert ">>> DONE" in log and "start again after a reboot" in log, log
    (line,) = cron.read_text().splitlines()
    assert line.startswith("@reboot bash ") and str(host.app) in line
    host.kill_api()
    booted = subprocess.Popen(line.removeprefix("@reboot "), shell=True, env={"PATH": os.environ["PATH"]})
    deadline = time.time() + 20
    while host.code() != "new" and time.time() < deadline:
        time.sleep(0.2)
    assert host.code() == "new"
    host.kill_api()
    booted.wait()


def test_a_dropped_session_says_that_the_chosen_service_is_still_missing(host: Host, tmp_path: pathlib.Path):
    site = host.kit / "site.sh"
    text = site.read_text()
    first = '  [ "$(cat /proc/1/comm 2>/dev/null)" = systemd ] ||'
    assert text.count(first) == 1
    site.write_text(text.replace(first, "  true ||"))  # a container has no systemd; nothing is installed in this test
    host.seal()
    _command(tmp_path / "bin", "systemctl", "#!/bin/sh\nexit 1\n")
    _command(tmp_path / "bin", "sudo", "#!/bin/sh\nexit 1\n")
    host.env["PATH"] = f"{tmp_path / 'bin'}:{host.env['PATH']}"
    log = _pick_1_and_drop(host)
    assert ">>> DONE" in log, log
    command = r">>> START AT BOOT IS NOT SET UP YET.*: BOOT_HOW=systemd bash \S*site\.sh boot"
    assert re.search(command, log), log
    for mode in ("status", "check"):
        rc, out = _run(host, mode)
        assert rc == 0 and re.search(command, out), out


def test_an_update_whose_crontab_line_is_refused_is_still_done(host: Host, cron: pathlib.Path, tmp_path: pathlib.Path):
    _command(tmp_path / "bin", "crontab", '#!/bin/sh\n[ "$1" = -l ]\n')
    log = _pick_1_and_drop(host)
    assert ">>> DONE" in log and host.code() == "new", log
    assert ">>> START AT BOOT IS NOT SET UP YET" in log, log
