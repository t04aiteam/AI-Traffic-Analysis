"""What c09 can throw at site.sh around the update itself: reboots, dropped sessions, sudo, odd disks, a busy GPU."""

import hashlib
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
from test_site_kit_native import SITE, Host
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

    def run(mode: str, port: str = env["PORT"], kit: pathlib.Path = kit, **who: object) -> subprocess.CompletedProcess:
        return subprocess.run(
            ["bash", kit / "run.sh", mode], env={**env, "PORT": port}, stdin=subprocess.DEVNULL,
            capture_output=True, text=True, timeout=200, **who,
        )

    yield kit, run
    os.killpg(keeper.pid, signal.SIGKILL)
    subprocess.run(["pkill", "-9", "-u", "1000", "-f", f"main.py {env['PORT']}"])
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
    for name in ("logs", "backups", ".lock", "not-tested"):
        (kit / name).symlink_to(theirs / "secret" if name in (".lock", "not-tested") else theirs)
        os.chown(kit / name, 1000, 1000, follow_symlinks=False)
    other = subprocess.Popen(
        ["python3", "-m", "http.server", "18999", "--bind", "127.0.0.1"], user=1001, group=1001, extra_groups=[],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, cwd="/",
    )
    try:
        time.sleep(2)
        for name in ("logs", "backups", ".lock", "not-tested", ""):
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


@pytest.mark.parametrize("place", ["on a stick", "in the home folder"])
def test_a_kit_of_root_stops_at_once_and_names_one_command_that_works(sudo_host: tuple, tmp_path: pathlib.Path, place: str):
    kit, run = sudo_host
    home = kit.parent
    theirs = (tmp_path if place == "on a stick" else home) / "a carry" / "kit"
    shutil.copytree(kit, theirs)
    for p in (theirs.parent, *theirs.parent.rglob("*")):
        os.chown(p, 0, 0)
        p.chmod(0o755)
    before = sorted(theirs.rglob("*"))
    for mode in ("check", "apply", "status"):
        started = time.time()
        r = run(mode, kit=theirs, **USER)
        assert r.returncode == 1 and ">>> READY" not in r.stdout and time.time() - started < 20, r.stdout + r.stderr
        assert "Permission denied" not in r.stdout + r.stderr, r.stdout + r.stderr
    as_root, as_user = run("check", kit=theirs).stdout, run("check", kit=theirs, **USER).stdout
    (command,) = set(re.findall(r"cp -r .* check$", as_user, re.M))
    if place == "on a stick":
        assert command in as_root, as_root  # sudo leads to the same command, not back to the first one
    assert "without sudo" in as_root and "sudo -u" not in as_root, as_root
    assert sorted(theirs.rglob("*")) == before
    env = {**os.environ, "HOME": str(home), "PYTHONPATH": str(home / "stubs"), "PORT": (home / "port").read_text()}
    r = subprocess.run(["bash", "-c", command], env=env, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=100, cwd="/", **USER)
    assert r.returncode == 0 and ">>> READY" in r.stdout, r.stdout + r.stderr


def test_a_run_that_never_began_is_noticed_in_seconds(host: Host, tmp_path: pathlib.Path):
    _command(tmp_path / "bin", "setsid", "#!/bin/sh\nexit 1\n")
    started = time.time()
    rc, out = _run(host, "apply", PATH=f"{tmp_path / 'bin'}:{host.env['PATH']}")
    assert rc == 1 and "did not begin. Nothing was changed" in out and time.time() - started < 30, out


@pytest.mark.skipif(not os.path.ismount("/small"), reason="needs `docker run --tmpfs /small:size=8m`")
def test_apply_on_a_full_disk_says_why_it_stopped(host: Host):
    subprocess.run("rm -rf /small/*", shell=True, check=True)
    shutil.copytree(host.kit, "/small/kit")
    host.kit = pathlib.Path("/small/kit")
    try:
        subprocess.run("cat /dev/zero > /small/fill", shell=True, stderr=subprocess.DEVNULL)
        rc, out = _run(host, "apply")
        assert rc == 1 and "no disk space left in /small/kit" in out and "Nothing was changed" in out, out
    finally:
        subprocess.run("rm -rf /small/*", shell=True, check=True)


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


def _pretend_systemd(h: Host) -> None:
    """Makes the kit believe that systemd and sudo are there; the test brings its own commands for them.

    Args:
        h: the host.
    """
    site = h.kit / "site.sh"
    text = site.read_text()
    for old, new in (
        ('  [ "$(cat /proc/1/comm 2>/dev/null)" = systemd ] ||', "  true ||"),
        ('[ "$(id -u)" = 0 ] && SUDO=""', ":"),  # the tests run as root
    ):
        assert text.count(old) == 1
        text = text.replace(old, new)
    site.write_text(text)
    h.seal()


@pytest.mark.parametrize("sudo", ["exit 1", 'case "$1 $2" in "systemctl daemon-reload") exit 1 ;; systemctl*) ;; "install "*) shift $(($# - 2)); cp "$1" "$2" ;; *) "$@" ;; esac'], ids=["refused", "no reload"])
def test_a_service_that_sudo_does_not_install_leaves_a_good_update_looking_good(host: Host, tmp_path: pathlib.Path, sudo: str):
    assert host.site("apply")[0] == 0
    _pretend_systemd(host)
    _command(tmp_path / "bin", "systemctl", "#!/bin/sh\nexit 1\n")
    _command(tmp_path / "bin", "sudo", f"#!/bin/sh\n{sudo}\n")
    unit, pids = tmp_path / "unit", host.pids()
    rc, out = _run(host, "boot", BOOT_HOW="systemd", SITE_UNIT_FILE=str(unit), PATH=f"{tmp_path / 'bin'}:{host.env['PATH']}")
    assert rc == 1 and host.pids() == pids and not unit.exists(), out
    assert ">>> START AT BOOT IS NOT SET UP" in out and "no rollback" in out, out
    assert "HAD changed" not in out and "STOPPED" not in out and "ask Claude" not in out, out
    assert re.search(r"BOOT_HOW=systemd bash \S*site\.sh boot", out), out


def test_status_and_check_say_that_the_update_still_runs(busy_host: BusyHost):
    busy_host.busy(4)
    busy_host.env["SITE_SMOKE_WAIT"] = "60"
    env = {k: v for k, v in busy_host.env.items() if k != "SITE_DETACHED"}
    update = subprocess.Popen(["bash", busy_host.kit / "site.sh", "apply"], env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, text=True)
    while "trying again" not in update.stdout.readline():
        assert update.poll() is None
    seen = [_run(busy_host, mode) for mode in ("status", "check")]
    out, _ = update.communicate()
    for rc, text in seen:
        assert rc == 1 and ">>> WAIT: an apply or rollback from this kit is still running" in text, text
        assert "cut off" not in text and "[ OK ]" not in text, text
    assert update.returncode == 0 and ">>> DONE" in out, out  # asking did not disturb it
    assert _run(busy_host, "status")[0] == 0


def test_an_api_that_hangs_is_not_done_and_one_command_restarts_it(host: Host):
    assert host.site("apply")[0] == 0
    host.env["SITE_HEALTH_WAIT"] = "5"
    hung = host.pids()
    [os.kill(p, signal.SIGSTOP) for p in hung]
    try:
        for mode in ("check", "apply", "status", "start"):
            rc, out = _run(host, mode)
            assert rc == 1 and ">>> DONE" not in out and ">>> READY" not in out and "[ OK ] the API is already" not in out, out
            if mode != "check":  # that one offers the restart as an option
                assert re.search(r"RESTART=1 bash \S*site\.sh start", out), out
        host.env["SITE_HEALTH_WAIT"] = "20"
        rc, out = _run(host, "start", RESTART="1")
    finally:
        for p in hung:
            if pathlib.Path(f"/proc/{p}").exists():
                os.kill(p, signal.SIGKILL)
    assert (rc, host.code()) == (0, "new") and ">>> STARTED" in out and host.pids() != hung, out


def test_an_api_that_pauses_for_a_moment_is_no_reason_to_stop(host: Host):
    pids = host.pids()
    [os.kill(p, signal.SIGSTOP) for p in pids]
    update = subprocess.Popen(["bash", host.kit / "site.sh", "apply"], env=host.env)
    time.sleep(12)  # one /health answer is given up after 5 s
    [os.kill(p, signal.SIGCONT) for p in pids]
    assert update.wait(timeout=200) == 0 and host.code() == "new"


def test_a_repeated_test_that_fails_is_not_done(busy_host: BusyHost):
    busy_host.busy(-1)
    assert ">>> NOT TESTED WITH AN IMAGE" in busy_host.site("apply")[1]
    busy_host.busy(-1, "Inference worker unavailable")  # the card is free now, and the new code cannot read
    rc, log = busy_host.site("apply")
    assert rc == 1 and ">>> DONE" not in log and ">>> TEST FAILED" in log, log
    assert re.search(r"To put the old code back: bash \S*site\.sh rollback$", log.strip()), log


def test_a_lock_file_that_the_api_cannot_open_is_not_a_busy_card(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch):
    lock = tmp_path / "gpu.lock"
    _command(tmp_path / "bin", "nvidia-smi", "#!/bin/sh\n")
    monkeypatch.setenv("PATH", f"{tmp_path / 'bin'}:{os.environ['PATH']}")
    monkeypatch.setenv("GPU_LOCK_PATH", str(lock))

    class Planted(BusyHost):  # the link appears after the first look at the lock file
        def _write_code(self, folder: pathlib.Path, code: str, plate: str, starts_in: int = 0) -> None:
            super()._write_code(folder, code, plate, starts_in)
            if code == "new":
                with (folder / "utils" / "traffic_analysis.py").open("a") as f:
                    f.write(f"import os\nif not os.path.lexists({str(lock)!r}): os.symlink('/dev/null', {str(lock)!r})\n")

    h = Planted(tmp_path, "30A12345")
    h.env["SITE_SMOKE_WAIT"] = "5"
    try:
        h.busy(-1, f"GPU startup lock {lock}: [Errno 40] Too many levels of symbolic links: '{lock}'")
        rc, log = h.site("apply")
        assert rc == 1 and ">>> ROLLED BACK" in log and h.code() == "old", log
        assert f"sudo mv -T {lock} {lock}.old" in log and "chmod 666" not in log, log
    finally:
        h.close()


@pytest.mark.parametrize(
    ("make", "name", "command"),
    [
        ("touch", "gpu.lock", f"sudo -u '#{os.getuid()}' chmod 666 {{0}}"),
        ("ln -s /etc/passwd", "gpu.lock", "sudo mv -T {0} {0}.old"),
        ("mkdir", "gpu.lock", "sudo mv -T {0} {0}.old"),
        ("ln other", "gpu.lock", "sudo mv -T {0} {0}.old"),
        ("touch", "a;id", "sudo mv -T {1}/a\\;id {1}/a\\;id.old"),
    ],
    ids=["plain", "link", "folder", "second hard link", "unusual name"],
)
def test_root_is_told_to_chmod_only_a_plain_lock_file(tmp_path: pathlib.Path, make: str, name: str, command: str):
    folder = tmp_path / "locks"
    folder.mkdir()
    (folder / "other").write_text("")
    subprocess.run([*make.split(), name], cwd=folder, check=True)
    r = subprocess.run(["bash", "-c", _function("lock_fix") + 'lock_fix "$1"', "x", folder / name], capture_output=True, text=True)
    assert r.stdout == command.format(folder / name, folder), r


@pytest.mark.parametrize("lock_is", ["a link", "closed", "open", "missing", "closed, and the API uses the CPU"])
def test_the_gpu_lock_file_is_looked_at_before_anything_changes(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, lock_is: str):
    if "closed" in lock_is and os.geteuid() == 0:
        pytest.skip("root can open anything")
    lock = tmp_path / "gpu.lock"
    if lock_is == "a link":
        lock.symlink_to("/dev/null")
    elif lock_is != "missing":
        lock.write_text("")
        lock.chmod(0o666 if lock_is == "open" else 0)
    _command(tmp_path / "bin", "nvidia-smi", "#!/bin/sh\n")
    monkeypatch.setenv("PATH", f"{tmp_path / 'bin'}:{os.environ['PATH']}")
    monkeypatch.setenv("GPU_LOCK_PATH", str(lock))
    if "CPU" in lock_is:
        monkeypatch.setenv("ALPR_DEVICE", "cpu")
    h = Host(tmp_path, "30A12345")
    try:
        pids = h.pids()
        (check, seen), (rc, log) = _run(h, "check"), h.site("apply")
        if lock_is in ("a link", "closed"):
            assert check == rc == 1 and ">>> READY" not in seen and h.pids() == pids, seen + log
            for text in (seen, log):
                assert str(lock) in text and "Fix it with: sudo " in text and "ask Claude" not in text, text
            assert not list((h.kit / "backups").iterdir())
        else:
            assert check == rc == 0 and h.code() == "new", seen + log
    finally:
        h.close()


class ErrorHost(Host):
    """An API that answers 200 with an error item, as main.py does, and writes the reason to its output only."""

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
        (folder / "main.py").write_text(main.replace(read, """        errors = json.load(open("errors")) if os.path.exists("errors") else []
        if errors:
            json.dump(errors[1:], open("errors", "w")); print(errors[0], file=sys.stderr, flush=True)
            self.reply({"results": [{"type": "error", "error": "processing failed, see server log"}]}); return
""" + read))


OOM = "torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 20.00 MiB. GPU 0 has a total capacity of 44.98 GiB"
BUG = "AttributeError: 'NoneType' object has no attribute 'shape'"


@pytest.mark.parametrize(
    ("errors", "rc", "code", "says"),
    [
        ([OOM], 0, "new", "test image read OK"),
        ([OOM] * 3, 0, "new", ">>> NOT TESTED WITH AN IMAGE"),
        ([BUG] * 3, 1, "old", ">>> ROLLED BACK"),
        ([OOM, BUG, BUG], 1, "old", ">>> ROLLED BACK"),
    ],
    ids=["full once", "stays full", "broken code", "full, then broken"],
)
def test_a_full_card_during_the_read_does_not_undo_good_code(tmp_path: pathlib.Path, errors: list, rc: int, code: str, says: str):
    class Logged(ErrorHost):
        api_output = tmp_path / "api.log"

    h = Logged(tmp_path, "30A12345")
    h.env["SITE_SMOKE_PAUSE"] = "1"
    try:
        (tmp_path / "api.log").write_text(OOM + "\n")  # an old one, from before the update, says nothing
        (h.app / "errors").write_text(json.dumps(errors))
        got, log = h.site("apply")
        assert (got, h.code()) == (rc, code) and says in log, log
    finally:
        h.close()


def test_an_api_whose_output_is_a_pipe_does_not_make_the_test_wait(tmp_path: pathlib.Path):
    h = ErrorHost(tmp_path, "30A12345")
    h.env["SITE_SMOKE_PAUSE"] = "1"
    try:
        assert h.site("apply")[0] == 0
        h.kill_api()
        api = subprocess.Popen([h.python, "main.py", str(h.port)], cwd=h.app, env=h.env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        while not h.pids():
            time.sleep(0.1)
        (h.app / "errors").write_text(json.dumps([OOM] * 3))
        started = time.time()
        rc, log = h.site("apply")
        assert rc == 1 and ">>> TEST FAILED" in log and time.time() - started < 60, log
        api.kill()
        assert api.communicate()[0].decode().count(OOM) == 3
    finally:
        h.close()


def test_the_reasons_of_a_busy_card_are_the_ones_the_real_code_gives(tmp_path: pathlib.Path):
    """site.sh tells a busy card by two phrases of utils/gpu_admission.py: this breaks when one is reworded."""
    import importlib.util

    source = pathlib.Path(__file__).resolve().parents[1] / "utils" / "gpu_admission.py"
    spec = importlib.util.spec_from_file_location("gpu_admission", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    def reason(free: int, lock: pathlib.Path) -> str:
        gate = module.GpuAdmission("0", str(lock), {"slot": 500}, 0, smi=lambda gpu: free)
        with pytest.raises(module.GpuBusy) as error, gate.admit("slot"):
            pass
        return str(error.value)

    lock = tmp_path / "lock"
    full = reason(10, lock)
    with module.GpuAdmission("0", str(lock), {"slot": 0}, 0).admit("slot"):
        loading = reason(1000, lock)
    (tmp_path / "link").symlink_to(lock)
    closed = reason(1000, tmp_path / "link")
    text = (SITE).read_text()
    (line,) = [x for x in text.splitlines() if "sys.exit(3)" in x and "in reason" in x]
    phrases = re.findall(r'"([^"]+)" in reason', line)
    assert [[p in r for p in phrases].count(True) for r in (full, loading, closed)] == [1, 1, 0], (full, loading, closed)
    assert closed.startswith(re.search(r'reason\.startswith\("([^"]+)"\)', text)[1])


@pytest.mark.parametrize("put_back", ["running", "on the disk only"])
def test_old_code_under_the_kits_version_file_is_installed_again(host: Host, tmp_path: pathlib.Path, put_back: str):
    old = tmp_path / "saved"
    shutil.copytree(host.app, old)
    assert host.site("apply")[0] == 0
    # each version of the test API differs in one file only
    shutil.copy(old / "utils" / "traffic_analysis.py", host.app / "utils" / "traffic_analysis.py")
    if put_back == "running":
        host.kill_api()
        assert _run(host, "start")[0] == 0 and host.code() == "old"
    rc, out = _run(host, "check")
    assert rc == 0 and "utils/traffic_analysis.py is not this kit's file" in out and "already running" not in out, out
    rc, log = host.site("apply")
    assert (rc, host.code()) == (0, "new") and "ALREADY INSTALLED" not in log, log
    (host.app / "runtime.env").write_text("MODEL_IDLE_UNLOAD_S=90\n")  # a setting changed on site is no other version
    rc, log = host.site("apply")
    assert rc == 0 and "ALREADY INSTALLED" in log, log
    rc, log = host.site("rollback")
    assert (rc, host.code()) == (0, "old") and "old code is back" in log, log


@pytest.fixture
def carried(host: Host) -> Host:
    """The host with a carry kit, which knows the versions of this repo as build.sh lists them.

    Args:
        host: the host.

    Returns:
        The host.
    """
    _carry_kit(host)
    return host


def _carry_kit(h: Host) -> None:
    """Adds what build.sh adds to a kit.

    Args:
        h: the host.
    """
    lines = [
        f"{name} {f} {hashlib.sha256((folder / f).read_bytes()).hexdigest()}"
        for name, folder in (("abc", h.app.parent / "new"), ("4b27a9a", h.app))
        for f in ("main.py", "utils/__init__.py", "utils/traffic_analysis.py")
    ]
    (h.kit / "known_code.txt").write_text("\n".join(lines) + "\n")
    (h.kit / "BASE").write_text("4b27a9a 4b27a9a\n")
    shutil.copy(SITE.parent / "identify_commit.py", h.kit)
    h.seal()


def test_an_api_that_hangs_on_arrival_is_restarted_by_the_recommended_option_and_then_updated(carried: Host):
    carried.env["SITE_HEALTH_WAIT"] = "5"
    hung = carried.pids()
    [os.kill(p, signal.SIGSTOP) for p in hung]
    try:
        rc, out = _run(carried, "check")
        assert rc == 1 and re.search(r"1\) Restart the API as it runs now.*<- recommended", out), out
        carried.env["SITE_HEALTH_WAIT"] = "20"
        rc, out = _run(carried, "plan", CHOICE="1")
    finally:
        for p in hung:
            if pathlib.Path(f"/proc/{p}").exists():
                os.kill(p, signal.SIGKILL)
    assert (rc, carried.code()) == (0, "old") and carried.pids() != hung, out
    assert ">>> STARTED" in out and re.search(r"Go on with: bash \S*site\.sh$", out.strip()), out
    rc, out = _run(carried, "check")
    assert rc == 0 and re.search(r"1\) Update to.*<- recommended", out), out


def test_an_update_that_was_never_tested_is_named_until_a_read_works(busy_host: BusyHost):
    _carry_kit(busy_host)
    named = r">>> NOT TESTED WITH AN IMAGE: .* run bash \S*site\.sh apply again"
    busy_host.busy(-1)
    assert re.search(named, busy_host.site("apply")[1])
    for mode in ("status", "check"):
        rc, out = _run(busy_host, mode)
        assert rc == 0 and re.search(named, out), out
    assert busy_host.site("rollback")[0] == 0
    assert "NOT TESTED" not in _run(busy_host, "status")[1] + _run(busy_host, "check")[1]  # that is the old code
    assert re.search(named, busy_host.site("apply")[1])
    busy_host.busy(0)
    assert "test image read OK" in busy_host.site("apply")[1]
    assert "NOT TESTED" not in _run(busy_host, "status")[1] + _run(busy_host, "check")[1]


def test_undo_from_a_second_copy_of_the_kit_says_where_the_backup_can_be(host: Host, tmp_path: pathlib.Path):
    first, second = (tmp_path / name / "kit" for name in ("carry", "carry-2"))
    shutil.copytree(host.kit, first)
    host.kit = first
    assert host.site("apply")[0] == 0
    host.kit = second
    shutil.copytree(first, second, ignore=shutil.ignore_patterns("logs", "backups", ".lock"))
    pids = host.pids()
    rc, out = _run(host, "rollback")
    assert rc == 1 and host.pids() == pids and "another copy of this same kit did the update" in out, out
    assert str(first) not in out, out  # another folder is no place to send the operator to by command
    host.kit = first
    assert host.site("rollback")[0] == 0 and host.code() == "old"


def test_the_not_tested_mark_never_writes_through_a_link(busy_host: BusyHost, tmp_path: pathlib.Path):
    (tmp_path / "other").write_text("x")
    mark = busy_host.kit / "not-tested"
    mark.symlink_to(tmp_path / "other")
    busy_host.busy(-1)
    assert ">>> NOT TESTED WITH AN IMAGE" in busy_host.site("apply")[1]
    assert (tmp_path / "other").read_text() == "x" and mark.is_file() and not mark.is_symlink()


def test_the_start_at_boot_waits_until_a_cut_off_update_is_finished(host: Host, cron: pathlib.Path):
    assert host.site("apply")[0] == 0
    (host.kit / "boot-wanted").write_text("cron\n")
    _cut_off(host)
    finish = r"To finish it: bash \S*site\.sh apply"
    rc, out = _run(host, "status")
    assert rc == 1 and re.search(finish, out) and "START AT BOOT" not in out, out
    pids = host.pids()
    rc, out = _run(host, "boot", BOOT_HOW="cron")
    assert rc == 1 and re.search(finish, out) and host.pids() == pids and not cron.exists(), out
    (host.kit / "backups").glob("*/IN_PROGRESS").__next__().unlink()
    with subprocess.Popen(["flock", host.kit / ".lock", "sleep", "600"], start_new_session=True) as update:
        time.sleep(1)
        rc, out = _run(host, "boot", BOOT_HOW="cron")
        os.killpg(update.pid, signal.SIGKILL)
    assert rc == 1 and ">>> WAIT" in out and not cron.exists(), out
    assert "START AT BOOT IS NOT SET UP YET" in _run(host, "status")[1]
    rc, out = _run(host, "boot", BOOT_HOW="cron")
    assert rc == 0 and cron.exists() and not (host.kit / "boot-wanted").exists(), out


def test_start_names_the_update_that_was_cut_off_while_the_api_runs(host: Host):
    assert host.site("apply")[0] == 0
    _cut_off(host)
    pids = host.pids()
    rc, out = _run(host, "start")
    assert rc == 1 and "already running" in out and re.search(r"To finish it: bash \S*site\.sh apply", out), out
    assert host.pids() == pids


def test_rollback_gives_the_old_code_after_the_version_file_was_lost(carried: Host):
    assert carried.site("apply")[0] == 0
    (carried.app / "DEPLOYED_VERSION").unlink()
    rc, log = carried.site("apply")
    assert (rc, carried.code()) == (0, "new") and ">>> DONE" in log, log
    rc, log = carried.site("rollback")
    assert (rc, carried.code()) == (0, "old") and "old code is back and healthy: 4b27a9a" in log, log


@pytest.mark.parametrize("lost", ["the version file is another version's", "the backup is of another API"])
def test_an_older_backup_is_kept_only_when_it_is_the_code_before_this_one(carried: Host, lost: str):
    assert carried.site("apply")[0] == 0
    (older,) = (carried.kit / "backups").iterdir()
    if "another version" in lost:
        (carried.app / "DEPLOYED_VERSION").write_text("def 2026-12-31 another kit with the same code\n")
    else:
        (carried.app / "DEPLOYED_VERSION").unlink()
        (older / "container_id").write_text("native:/elsewhere")
    rc, log = carried.site("apply")
    assert rc == 0 and "backup of running code" in log, log
    (newer,) = set((carried.kit / "backups").iterdir()) - {older}
    assert "'new'" in (newer / "code" / "utils" / "traffic_analysis.py").read_text()
