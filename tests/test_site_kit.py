"""deploy/site/site.sh against a stub docker: guards that must hold before touching a container."""

import os
import re
import pathlib
import shutil
import signal
import socket
import subprocess
import sys
import threading

import pytest

SITE = pathlib.Path(__file__).resolve().parents[1] / "deploy" / "site" / "site.sh"

STUB_DOCKER = r"""#!/usr/bin/env bash
echo "$*" >> "$STUB_LOG"
case "$1" in
  ps) case "$*" in *"{{.ID}} {{.Names}}"*) printf "%b" "${STUB_PS:-}" ;; *publish=*) ;; *-q*) printf "a\nb\nc\n" ;; *) echo "audio-api  img  0.0.0.0:8000->8000/tcp" ;; esac; exit 0 ;;
  start|restart) : > "$STUB_LOG.started"; : > "$STUB_LOG.restarted"
    if [ -n "${STUB_DIES:-}" ]; then [ "$1" = start ] && : > "$STUB_LOG.revived"; [ "$1" = restart ] && [ ! -f "$STUB_LOG.revived" ] && : > "$STUB_LOG.dead"; fi
    exit 0 ;;
  top) printf "PID COMMAND\n4242 python\n"; exit 0 ;;
  cp) case "$*" in ${STUB_CP_FAIL:-@none@}) exit 1 ;; esac
      case "$2" in id-*:*) [ -e "$3" ] || echo x > "$3" ;; esac; exit 0 ;;
  port) exit 0 ;;
  inspect)
    [ -n "${STUB_GONE:-}" ] && case "$*" in *"--type container"*" $STUB_GONE") exit 1 ;; *" $STUB_GONE") exit 0 ;; esac  # the name is also an image
    case "$*" in
      *".Id"*) echo "$STUB_ID" ;;
      *State.Running*) if [ -f "$STUB_LOG.started" ]; then echo true; else echo "${STUB_STATE:-true}"; fi ;;
      *State.Status*) if [ -f "$STUB_LOG.dead" ] && [ ! -f "$STUB_LOG.revived" ]; then echo exited; elif [ -f "$STUB_LOG.started" ]; then echo running; elif [ -n "${STUB_STATUS:-}" ]; then echo "$STUB_STATUS"; elif [ "${STUB_STATE:-true}" = false ]; then echo exited; else echo running; fi ;;
      *PortBindings*) case "$*" in *" ida") echo "7862 " ;; *" idb") echo "8000 " ;; esac ;;
      *RestartPolicy*) echo "${STUB_POLICY:-unless-stopped}" ;;
      *AutoRemove*) echo "${STUB_RM:-false}" ;;
      *WorkingDir*) echo /app ;;
      *Config.Image*) echo img ;;
      *DeviceIDs*) printf "%s" "${STUB_DEVICES:-}" ;;
      *Mounts*) printf "%b" "${STUB_MOUNTS:-}" ;;
      *Config.Env*) printf "%b" "${STUB_ENV:-}" ;;
    esac
    exit 0 ;;
  exec)
    [ -f "$STUB_LOG.dead" ] && [ ! -f "$STUB_LOG.revived" ] && { echo "Error response from daemon: container is not running" >&2; exit 1; }
    [ "${STUB_STATUS:-}" = restarting ] && [ ! -f "$STUB_LOG.started" ] && { echo "Error response from daemon: Container is restarting, wait until the container is running" >&2; exit 1; }
    case "$*" in
      *"/proc/"*) printf /app/.venv/bin/python ;;
      *DEPLOYED_VERSION*) [ -n "${STUB_RUNNING:-}" ] && echo "$STUB_RUNNING" ;;
      *known_code*) cat >/dev/null; printf '%s' "${STUB_CODE:-}" ;;
      *hashlib*) cat >/dev/null; echo "$STUB_SUM" ;;
      *--api-port*) echo "4242, 1500" > "$STUB_SMI"; sleep 3; [ -n "${STUB_IDLE_MIB:-}" ] || : > "$STUB_SMI"; exit "${STUB_PROBE_RC:-0}" ;;
      *urllib*) [ -n "${STUB_UNHEALTHY:-}" ] && [ -f "$STUB_LOG.restarted" ] && exit 1; printf '{"status":"healthy","models_resident":{}}' ;;
    esac
    exit 0 ;;
  *) exit 0 ;;
esac
"""


def _kit(tmp_path: pathlib.Path, owner: str = "other", owner_id: str = "") -> tuple:
    """Kit folder with a pending (interrupted) backup recorded for container `owner`.

    Args:
        tmp_path: pytest temp dir.
        owner: container name recorded in the pending backup.
        owner_id: container ID recorded in the pending backup (empty = old kit, none recorded).

    Returns:
        (kit dir, env for running site.sh, docker call log path).
    """
    kit = tmp_path / "kit"
    kit.mkdir()
    (kit / "site.sh").write_text(SITE.read_text())
    (kit / "code.tar").write_bytes(b"x")
    (kit / "VERSION").write_text("abc 2026-12-14 test\n")
    identify = SITE.parent / "identify_commit.py"
    (kit / "identify_commit.py").write_text(identify.read_text())
    (kit / "SHA256SUMS").write_text("")
    pending = kit / "backups" / "20261214-000000"
    (pending / "code").mkdir(parents=True)
    (pending / "code" / "main.py").write_text("old")
    (pending / "container").write_text(owner)
    if owner_id:
        (pending / "container_id").write_text(owner_id)
    (pending / "IN_PROGRESS").write_text("")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for name, body in {
        "docker": STUB_DOCKER,
        "sha256sum": "#!/bin/sh\nexit 0\n",
        "nohup": "#!/bin/sh\nexec \"$@\"\n",
    }.items():
        p = bin_dir / name
        p.write_text(body)
        p.chmod(0o755)
    log = tmp_path / "docker.log"
    env = {
        **os.environ,
        "PATH": f"{bin_dir}:{os.environ['PATH']}",
        "STUB_LOG": str(log),
        "CONTAINER": "target",
        "SITE_DETACHED": "1",
        "STUB_ID": "id-new",
        "STUB_SMI": str(tmp_path / "smi.txt"),
    }
    return kit, env, log


def test_pending_backup_of_another_container_is_never_restored(tmp_path: pathlib.Path):
    kit, env, log = _kit(tmp_path)
    r = subprocess.run(
        ["bash", str(kit / "site.sh"), "apply"],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    out = (kit / "logs").glob("apply-*.log")
    text = "".join(p.read_text() for p in out)
    assert r.returncode != 0
    assert "interrupted update of container 'other' is pending" in text
    calls = log.read_text().splitlines()
    assert not [c for c in calls if c.startswith("cp ")], (
        calls
    )
    assert (kit / "backups" / "20261214-000000" / "IN_PROGRESS").exists()


def test_pending_backup_of_a_recreated_same_name_container_is_never_restored(
    tmp_path: pathlib.Path,
):
    """Same name, new container ID: the stale backup must not be copied into the replacement.

    Args:
        tmp_path: pytest temp dir.
    """
    kit, env, log = _kit(tmp_path, owner="target", owner_id="id-old")
    subprocess.run(
        ["bash", str(kit / "site.sh"), "apply"],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    text = "".join(p.read_text() for p in (kit / "logs").glob("apply-*.log"))
    assert "was re-created since the interrupted update" in text
    calls = log.read_text().splitlines()
    assert not [c for c in calls if "20261214-000000" in c], (
        calls
    )
    stale = kit / "backups" / "20261214-000000"
    assert (
        not (stale / "IN_PROGRESS").exists()
        and (stale / "OBSOLETE_container_recreated").exists()
    )


def test_pending_backup_of_the_same_container_is_restored(tmp_path: pathlib.Path):
    """Same name and same ID: recovery puts the backed-up code back (the normal interrupted case).

    Args:
        tmp_path: pytest temp dir.
    """
    kit, env, log = _kit(tmp_path, owner="target", owner_id="id-new")
    subprocess.run(
        ["bash", str(kit / "site.sh"), "apply"],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    calls = log.read_text().splitlines()
    assert [
        c for c in calls if c.startswith("cp ") and "20261214-000000/code/." in c
    ], calls


def test_every_change_targets_the_container_id_not_its_name(tmp_path: pathlib.Path):
    """After resolving the name once, cp/exec/restart must hit the ID, so a name reused mid-run can't be hit.

    Args:
        tmp_path: pytest temp dir.
    """
    kit, env, log = _kit(tmp_path, owner="target", owner_id="id-new")
    subprocess.run(
        ["bash", str(kit / "site.sh"), "apply"],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    calls = log.read_text().splitlines()
    changing = [
        c
        for c in calls
        if c.split()[0] in ("cp", "restart") or c.startswith("exec -u 0")
    ]
    assert changing, calls
    bad = [
        c
        for c in changing
        if " target:" in c or c.endswith(" target") or " target " in c
    ]
    assert not bad, bad
    assert any("id-new:/app" in c for c in changing if c.startswith("cp "))


def _bare_path(tmp_path: pathlib.Path, bin_dir: pathlib.Path) -> str:
    """A PATH with only the stub docker and basic shell tools: no tar, unzip, python, seq, sha256sum.

    Args:
        tmp_path: pytest temp dir.
        bin_dir: dir holding the stub docker.

    Returns:
        The PATH string.
    """
    import shutil

    bare = tmp_path / "bare"
    bare.mkdir()
    for t in (
        "bash",
        "sh",
        "grep",
        "sed",
        "tee",
        "head",
        "tail",
        "cat",
        "date",
        "mkdir",
        "rm",
        "mv",
        "sleep",
        "nohup",
        "kill",
        "cp",
        "dirname",
        "printf",
        "ls",
        "env",
        "tr",
    ):
        real = shutil.which(t)
        if real:
            (bare / t).symlink_to(real)
    (bare / "docker").symlink_to(bin_dir / "docker")
    return str(bare)


def test_check_works_on_a_bare_host_and_still_catches_damage(tmp_path: pathlib.Path):
    """No sha256sum/shasum/python/tar on the host: checksums are verified with the container's python.

    Args:
        tmp_path: pytest temp dir.
    """
    kit, env, log = _kit(tmp_path, owner="target", owner_id="id-new")
    for p in (kit / "backups").iterdir():
        (p / "IN_PROGRESS").unlink()
    (kit / "SHA256SUMS").write_text("goodsum  code.tar\n")
    env = {**env, "PATH": _bare_path(tmp_path, tmp_path / "bin"), "STUB_SUM": "goodsum"}
    env.pop("SITE_DETACHED")
    r = subprocess.run(
        ["bash", str(kit / "site.sh"), "check"],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert "checked on the API container" in r.stdout, r.stdout + r.stderr
    assert ">>> READY" in r.stdout
    env["STUB_SUM"] = "badsum"
    r = subprocess.run(
        ["bash", str(kit / "site.sh"), "check"],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert "kit files are damaged" in r.stdout and r.returncode != 0


def test_apply_refuses_a_container_started_with_rm(tmp_path: pathlib.Path):
    """A --rm container is deleted when it stops, so an in-place update would vanish: refuse, change nothing.

    Args:
        tmp_path: pytest temp dir.
    """
    kit, env, log = _kit(tmp_path, owner="target", owner_id="id-new")
    for p in (kit / "backups").iterdir():
        (p / "IN_PROGRESS").unlink()
    env["STUB_RM"] = "true"
    r = subprocess.run(
        ["bash", str(kit / "site.sh"), "apply"],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    text = "".join(p.read_text() for p in (kit / "logs").glob("apply-*.log"))
    assert r.returncode != 0 and "started with --rm" in text
    calls = log.read_text().splitlines()
    assert not [c for c in calls if c.startswith(("cp ", "restart"))], calls


def test_check_says_what_happens_after_a_reboot(tmp_path: pathlib.Path):
    kit, env, _ = _kit(tmp_path, owner="target", owner_id="id-new")
    for p in (kit / "backups").iterdir():
        (p / "IN_PROGRESS").unlink()
    env.pop("SITE_DETACHED")
    env["STUB_POLICY"] = "no"
    r = subprocess.run(
        ["bash", str(kit / "site.sh"), "check"],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert "no restart policy: after a reboot it stays down" in r.stdout, r.stdout
    assert "Started at boot by crontab" in r.stdout


def test_survey_masks_secrets_before_they_reach_the_logs():
    """Logs come back from the site: command lines and crontab lines must not carry secrets."""
    src = SITE.read_text()
    start = src.index("REDACTED=")
    fn = src[start : src.index("\n)\n", src.index("redact() (")) + 3]
    line = (
        "python main.py --api-key abc123 DB_PASSWORD=hunter2 https://user:pw@host/x TOKEN=zz -p s3cr3t -pattached --token=yy positional_secret admin:hunter3\n"
        "uvicorn SECRET=k1:app\nuvicorn a:k2:c\n"
        ".venv/bin/python -m uvicorn app.main:app --host 0.0.0.0 --port 8020"
    )
    out = subprocess.run(
        ["bash", "-c", fn + "redact"], input=line, capture_output=True, text=True
    ).stdout
    for secret in (
        "abc123",
        "hunter2",
        "user:pw",
        "zz",
        "s3cr3t",
        "attached",
        "yy",
        "positional_secret",
        "hunter3",
        "k1",
        "k2",
    ):
        assert secret not in out, out
    assert "python main.py" in out and "-m uvicorn app.main:app" in out, out


def _plan(tmp_path: pathlib.Path, choice: str = "", **stub: str) -> tuple:
    """Run the guided mode against the stub docker; no pending backup.

    Args:
        tmp_path: pytest temp dir.
        choice: what the operator types (empty = no answer, no terminal).
        **stub: STUB_* variables for the stub docker.

    Returns:
        (completed process, docker call log lines).

    Raises:
        subprocess.TimeoutExpired: site.sh did not finish in 60 s (its logs are printed first).
    """
    kit, env, log = _kit(tmp_path, owner="target", owner_id="id-new")
    for p in (kit / "backups").iterdir():
        (p / "IN_PROGRESS").unlink()
    env.pop("SITE_DETACHED")
    env.update(stub)
    if choice:
        env["CHOICE"] = choice
    try:
        r = subprocess.run(
            ["bash", str(kit / "site.sh")],
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
            stdin=subprocess.DEVNULL,
            start_new_session=True,
        )
    except subprocess.TimeoutExpired:
        for p in sorted((kit / "logs").iterdir()):
            print("==", p.name, p.read_text()[-800:])
        raise
    return r, log.read_text().splitlines() if log.exists() else []


def test_plan_recommends_the_update_and_runs_it_when_picked(tmp_path: pathlib.Path):
    r, calls = _plan(tmp_path, choice="1")
    assert ">>> RECOMMENDED: 1" in r.stdout and "<- recommended" in r.stdout, r.stdout
    assert "you picked 1" in r.stdout
    assert "== traffic-ai site kit: apply" in r.stdout


def test_plan_offers_reboot_safety_when_docker_would_not_restart_it(
    tmp_path: pathlib.Path,
):
    r, _ = _plan(tmp_path, STUB_POLICY="no")
    assert (
        "1) Update to" in r.stdout
        and "make Docker start it again after a reboot" in r.stdout
        and "<- recommended" in r.stdout
    )
    assert "no terminal to ask on; nothing done" in r.stdout


def test_plan_with_no_safe_option_says_ask_claude_and_changes_nothing(
    tmp_path: pathlib.Path,
):
    r, calls = _plan(tmp_path, STUB_RM="true")
    assert "NO OPTION I CAN RECOMMEND" in r.stdout and "ask Claude" in r.stdout, (
        r.stdout
    )
    assert not [c for c in calls if c.startswith(("cp ", "restart", "update"))], calls


def test_plan_already_installed_recommends_doing_nothing(tmp_path: pathlib.Path):
    r, calls = _plan(tmp_path, choice="1", STUB_RUNNING="abc 2026-12-14 test")
    assert (
        "Do nothing: this version is already running" in r.stdout
        and "Nothing changed" in r.stdout
    ), r.stdout
    assert not [c for c in calls if c.startswith(("cp ", "restart"))], calls


def test_plan_without_any_api_says_ask_claude(tmp_path: pathlib.Path):
    kit, env, log = _kit(tmp_path)
    env.pop("SITE_DETACHED")
    env.pop("CONTAINER")
    env["PORT"] = "7999"
    r = subprocess.run(
        ["bash", str(kit / "site.sh")],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        stdin=subprocess.DEVNULL,
        start_new_session=True,
    )
    assert (
        r.returncode != 0 and "NO SAFE OPTION" in r.stdout and "ask Claude" in r.stdout
    ), r.stdout
    assert not [
        c for c in log.read_text().splitlines() if c.startswith(("cp ", "restart"))
    ]


def test_saved_launch_is_never_started_from_files_others_can_change(
    tmp_path: pathlib.Path,
):
    """Rollback restarts the API from files in the backup: they must be ours, unwritable by others, same user.

    Args:
        tmp_path: pytest temp dir.
    """
    src = SITE.read_text()
    fn = src[
        src.index("spec_ok() {") : src.index("\n}\n", src.index("spec_ok() {")) + 3
    ]
    d = tmp_path / "b"
    d.mkdir()
    for name in ("launch.argv", "launch.env", "launch.out", "launch.py"):
        (d / name).write_text("x")
    (d / "launch.uid").write_text(str(os.getuid()))
    for p in (d, *d.iterdir()):  # the test may run under umask 002, as on c09
        p.chmod(p.stat().st_mode & ~0o022)

    def check() -> subprocess.CompletedProcess:
        return subprocess.run(
            [
                "bash",
                "-c",
                fn + 'MODE=rollback; spec_ok "$1" && echo OK || echo "NO: $PROBLEM"',
                "x",
                str(d),
            ],
            capture_output=True,
            text=True,
        )

    assert check().stdout.strip() == "OK"
    (d / "launch.argv").chmod(0o666)
    assert "can be changed by other users" in check().stdout
    (d / "launch.argv").chmod(0o644)
    (d / "launch.uid").write_text("0" if os.getuid() else "12345")
    assert "Re-run as that user" in check().stdout


def test_start_at_boot_adds_one_reboot_line_and_keeps_the_others(
    tmp_path: pathlib.Path,
):
    """Run twice: exactly one kit @reboot line naming the API folder, the user's own lines untouched.

    Args:
        tmp_path: pytest temp dir.
    """
    src = SITE.read_text()
    a = src.index("BOOT_DIR=")
    fns = src[a : src.index("\n}\n", src.index("install_boot() {")) + 3]
    tab = tmp_path / "crontab.txt"
    tab.write_text("@reboot /home/u/other.sh\n0 3 * * * /home/u/nightly.sh\n")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "crontab").write_text(
        f'#!/bin/sh\nif [ "$1" = -l ]; then cat "{tab}"; else cat > "{tab}"; fi\n'
    )
    (bin_dir / "crontab").chmod(0o755)
    (bin_dir / "ps").write_text("#!/bin/sh\nprintf 'init\\ncron\\nbash\\n'\n")
    (bin_dir / "ps").chmod(0o755)
    home = tmp_path / "home"
    home.mkdir()
    script = fns + (
        'save_launch() { printf "a\\0" > "$1/launch.argv"; printf "E=1\\0" > "$1/launch.env"; printf "%s" "$KIT/logs/x.log" > "$1/launch.out"; }\n'
        "KIT=/kit; APPDIR=/srv/api; PORT=7862; INSTALL_KIND=native\n"
        'install_boot && install_boot && echo OK || echo "NO: $PROBLEM"\n'
    )
    env = {
        **os.environ,
        "PATH": f"{bin_dir}:{os.environ['PATH']}",
        "HOME": str(home),
    }
    r = subprocess.run(["bash", "-c", script], env=env, capture_output=True, text=True)
    assert r.stdout.strip() == "OK", r.stdout + r.stderr
    lines = tab.read_text().splitlines()
    assert (
        "@reboot /home/u/other.sh" in lines and "0 3 * * * /home/u/nightly.sh" in lines
    )
    ours = [x for x in lines if "traffic-ai site kit autostart" in x]
    assert ours == [
        f"@reboot bash {home}/.traffic-ai-boot/start.sh >/dev/null 2>&1 # traffic-ai site kit autostart /srv/api"
    ], lines
    boot = home / ".traffic-ai-boot"
    assert (boot / "start.sh").stat().st_mode & 0o777 == 0o700
    assert (
        (boot / "launch.out").read_text() == f"{boot}/api.log"
    )
    assert (boot / "appdir").read_text() == "/srv/api" and (
        boot / "port"
    ).read_text() == "7862"


def test_systemd_service_falls_back_to_the_old_process_when_it_does_not_come_up(
    tmp_path: pathlib.Path,
):
    """install_systemd writes a Restart=always unit for this user; if the service never answers, it removes the unit and restarts the API as before.

    Args:
        tmp_path: pytest temp dir.
    """
    src = SITE.read_text()
    a = src.index("BOOT_DIR=")
    fns = src[a : src.index("\n}\n", src.index("install_systemd() {")) + 3]
    calls = tmp_path / "calls.txt"
    unitf = tmp_path / "traffic-ai-api.service"
    home = tmp_path / "home"
    home.mkdir()
    script = fns + (
        f'UNITF="{unitf}"; SUDO=""\n'
        "say() { :; }; systemd_ready() { return 0; }; wait_healthy() { return 0; }; spec_ok() { return 0; }\n"
        "listen_pids() { :; }; port_busy() { return 0; }\n"
        f'systemctl() {{ echo "systemctl $*" >> "{calls}"; }}\n'
        f'restart_native() {{ echo "restart_native $1" >> "{calls}"; }}\n'
        'install() { cp "${@: -2:1}" "${@: -1}"; }\n'
        'save_launch() { printf "a\\0" > "$1/launch.argv"; printf "E=1\\0" > "$1/launch.env"; printf "%s" "$KIT/logs/x.log" > "$1/launch.out"; }\n'
        "KIT=/kit; APPDIR=/srv/api; PORT=7862; INSTALL_KIND=native\n"
        'install_systemd && echo OK || echo "NO: $PROBLEM"\n'
    )
    r = subprocess.run(
        ["bash", "-c", script],
        env={**os.environ, "HOME": str(home)},
        capture_output=True,
        text=True,
    )
    assert r.stdout.strip().startswith(
        "NO: the systemd service did not come up healthy"
    ), r.stdout + r.stderr
    boot = home / ".traffic-ai-boot"
    unit = (boot / "unit.tmp").read_text()
    for want in (
        f"User={os.environ.get('USER') or subprocess.check_output(['id', '-nu'], text=True).strip()}",
        "Restart=always",
        f"ExecStart={subprocess.check_output(['bash', '-c', 'command -v bash'], text=True).strip()} {boot}/run.sh",
        "WorkingDirectory=/srv/api",
        f"RequiresMountsFor=/srv/api {boot}",
        "WantedBy=multi-user.target",
        "traffic-ai site kit",
    ):
        assert want in unit, (want, unit)
    assert (boot / "run.sh").stat().st_mode & 0o777 == 0o700
    assert not unitf.exists()
    log = calls.read_text().splitlines()
    assert log == [
        "systemctl daemon-reload",
        "systemctl enable --now traffic-ai-api.service",
        "systemctl disable --now traffic-ai-api.service",
        "systemctl daemon-reload",
        f"restart_native {boot}",
    ], log


def _check(tmp_path: pathlib.Path, **stub: str) -> str:
    """Run `site.sh check` against the stub docker with a healthy, idle container.

    Args:
        tmp_path: pytest temp dir.
        **stub: extra STUB_* settings for the stub docker.

    Returns:
        What check printed.
    """
    kit, env, _ = _kit(tmp_path, owner="target", owner_id="id-new")
    for p in (kit / "backups").iterdir():
        (p / "IN_PROGRESS").unlink()
    env.pop("SITE_DETACHED")
    env.update(stub)
    r = subprocess.run(
        ["bash", str(kit / "site.sh"), "check"],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    return r.stdout


def test_check_says_when_the_gpu_lock_is_not_shared_with_the_host(
    tmp_path: pathlib.Path,
):
    out = _check(tmp_path, STUB_MOUNTS=r"/srv/weights|/app/weights\n")
    assert "NOTE GPU lock: not shared with audio-api and chi-ban" in out, out
    assert "-v /tmp/tts-gpu0.lock:/tmp/tts-gpu0.lock" in out


def test_check_sees_a_shared_gpu_lock_file_mount(tmp_path: pathlib.Path):
    out = _check(tmp_path, STUB_MOUNTS=r"/tmp/tts-gpu0.lock|/tmp/tts-gpu0.lock\n")
    assert "GPU lock shared with the host" in out, out


def test_check_sees_a_shared_lock_dir_named_by_gpu_lock_path(tmp_path: pathlib.Path):
    out = _check(
        tmp_path,
        STUB_ENV=r"GPU_LOCK_PATH=/host-tmp/tts-gpu0.lock\n",
        STUB_MOUNTS=r"/tmp|/host-tmp\n",
    )
    assert "GPU lock shared with the host: /tmp is mounted at /host-tmp" in out, out


KNOWN = "49a19ae main.py aaa\na29522e main.py bbb\n0844ed7 main.py ccc\n"


def _carry(
    tmp_path: pathlib.Path, mode: str, without_identify: bool = False, **stub: str
) -> tuple:
    """Run site.sh `mode` in a carry kit (CARRY, BASE, known_code.txt) against the stub docker.

    Args:
        tmp_path: pytest temp dir.
        mode: site.sh command.
        without_identify: leave identify_commit.py out of the kit.
        **stub: STUB_* settings; STUB_CODE is what the code identification prints.

    Returns:
        (everything site.sh printed or logged, docker call log lines).
    """
    kit, env, log = _kit(tmp_path, owner="target", owner_id="id-new")
    for p in (kit / "backups").iterdir():
        (p / "IN_PROGRESS").unlink()
    (kit / "CARRY").write_text("traffic-ai 6ec8b18 -> 49a19ae\n")
    (kit / "BASE").write_text("6ec8b18 a29522e\n")
    (kit / "known_code.txt").write_text(KNOWN)
    if without_identify:
        (kit / "identify_commit.py").unlink()
    smi = tmp_path / "bin" / "nvidia-smi"
    smi.write_text(
        "#!/bin/sh\ncase \"$*\" in *query-compute-apps=pid,used_memory*) cat \"$STUB_SMI\" 2>/dev/null; exit 0 ;; *query*) exit 0 ;; esac\n"
        'echo "| NVIDIA-SMI 550.1   Driver Version: 550.1   CUDA Version: ${STUB_DRIVER_CUDA:-13.2} |"\n'
    )
    smi.chmod(0o755)
    if mode not in ("apply", "rollback"):
        env.pop("SITE_DETACHED")
    env["SITE_ME"] = "bash kit/run.sh"
    env.update(stub)
    r = subprocess.run(
        ["bash", str(kit / "site.sh"), mode],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        stdin=subprocess.DEVNULL,
        start_new_session=True,
    )
    text = r.stdout + "".join(p.read_text() for p in (kit / "logs").glob(f"{mode}-*.log"))
    return text, log.read_text().splitlines() if log.exists() else []


def test_check_names_the_base_when_the_running_code_is_the_base(tmp_path: pathlib.Path):
    """6ec8b18 changed no runtime file after a29522e, so finding a29522e's files means the base runs.

    Args:
        tmp_path: pytest temp dir.
    """
    out, _ = _carry(tmp_path, "check", STUB_CODE="a29522e")
    assert "running code: a29522e, the same code as 6ec8b18, which this update starts from" in out, out
    assert ">>> READY. To do it: bash kit/run.sh" in out, out


def test_check_warns_but_recommends_for_other_known_code(tmp_path: pathlib.Path):
    """Code from another commit of this repo: say so, still recommend the update.

    Args:
        tmp_path: pytest temp dir.
    """
    out, _ = _carry(tmp_path, "check", STUB_CODE="0844ed7")
    assert "[WARN] running code: 0844ed7, not 6ec8b18" in out, out
    assert ">>> RECOMMENDED: 1" in out, out


def test_check_recommends_nothing_for_unknown_code(tmp_path: pathlib.Path):
    """Code that matches no commit: no recommendation, ask Claude.

    Args:
        tmp_path: pytest temp dir.
    """
    out, _ = _carry(tmp_path, "check", STUB_CODE="")
    assert "running code: not 6ec8b18 and not any version in this repo's history" in out, out
    assert "NO OPTION I CAN RECOMMEND" in out, out


def test_apply_stops_on_unknown_code_before_any_change(tmp_path: pathlib.Path):
    """Unknown running code: STOPPED before the backup, nothing copied or restarted.

    Args:
        tmp_path: pytest temp dir.
    """
    out, calls = _carry(tmp_path, "apply", STUB_CODE="")
    assert ">>> STOPPED: the running code is not 6ec8b18" in out, out
    assert "Nothing was changed" in out
    assert not [c for c in calls if c.startswith(("cp ", "restart"))], calls


def test_apply_warns_and_goes_on_for_other_known_code(tmp_path: pathlib.Path):
    """Known non-base code: a warning, then the normal update path (backup copied out).

    Args:
        tmp_path: pytest temp dir.
    """
    out, calls = _carry(tmp_path, "apply", STUB_CODE="0844ed7")
    assert "[WARN] running code: 0844ed7, not 6ec8b18" in out, out
    assert [c for c in calls if c.startswith("cp id-new:/app/main.py")], calls


def test_apply_stops_when_the_image_cuda_is_newer_than_the_driver(tmp_path: pathlib.Path):
    """Image built for CUDA 13.0 on a driver that supports 12.4: stop before any change.

    Args:
        tmp_path: pytest temp dir.
    """
    out, calls = _carry(
        tmp_path, "apply", STUB_CODE="a29522e", STUB_ENV=r"CUDA_VERSION=13.0.1\n", STUB_DRIVER_CUDA="12.4"
    )
    assert ">>> STOPPED: the image needs CUDA 13.0, the driver supports up to 12.4" in out, out
    assert not [c for c in calls if c.startswith(("cp ", "restart"))], calls


def test_check_reports_image_cuda_against_the_driver(tmp_path: pathlib.Path):
    """Check says which CUDA the image needs and which the driver supports.

    Args:
        tmp_path: pytest temp dir.
    """
    out, _ = _carry(tmp_path, "check", STUB_CODE="a29522e", STUB_ENV=r"CUDA_VERSION=12.6.0\n")
    assert "CUDA: image 12.6, driver supports up to 13.2" in out, out


def test_already_installed_prints_the_carry_done_line(tmp_path: pathlib.Path):
    """A rerun on an updated server ends with the contract's success line.

    Args:
        tmp_path: pytest temp dir.
    """
    out, _ = _carry(tmp_path, "apply", STUB_RUNNING="abc 2026-12-14 test")
    assert ">>> ALREADY INSTALLED" in out and ">>> DONE: traffic-ai 6ec8b18 -> 49a19ae" in out, out


def test_probe_lists_container_processes_and_host_gpu_use(tmp_path: pathlib.Path):
    """Containers can hide GPU PIDs: probe records docker top and host nvidia-smi next to the report.

    Args:
        tmp_path: pytest temp dir.
    """
    out, calls = _carry(tmp_path, "probe")
    assert [c for c in calls if c.startswith("top id-new")], calls
    assert "GPU processes on the host (nvidia-smi)" in out, out


def test_messages_name_the_command_the_operator_typed(tmp_path: pathlib.Path):
    """Docker without permission: the advice names `sudo bash kit/run.sh`, not the inner site.sh.

    Args:
        tmp_path: pytest temp dir.
    """
    deny = tmp_path / "deny"
    deny.mkdir()
    d = deny / "docker"
    d.write_text("#!/bin/sh\necho 'permission denied while trying to connect to the Docker daemon socket' >&2\nexit 1\n")
    d.chmod(0o755)
    out, _ = _carry(tmp_path, "check", PATH=f"{deny}:{os.environ['PATH']}", CONTAINER="")
    assert "sudo bash kit/run.sh check" in out, out


def test_check_names_the_lock_of_the_card_the_container_was_given(tmp_path: pathlib.Path):
    """`--gpus device=1`: the container sees card 0, the host lock is gpu1; the mount maps one to the other.

    Args:
        tmp_path: pytest temp dir.
    """
    out = _check(tmp_path, STUB_DEVICES="1 ")
    assert "-v /tmp/tts-gpu1.lock:/tmp/tts-gpu0.lock" in out, out


def test_boot_by_crontab_is_refused_when_no_cron_service_runs(tmp_path: pathlib.Path):
    """A crontab command alone is not enough: without cron an @reboot line never runs.

    Args:
        tmp_path: pytest temp dir.
    """
    src = SITE.read_text()
    a = src.index("running_process_names() {")
    fns = src[a : src.index("\n}\n", src.index("cron_ready() {")) + 3]
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "crontab").write_text("#!/bin/sh\nexit 0\n")
    (bin_dir / "ps").write_text("#!/bin/sh\nprintf 'init\\nbash\\n'\n")
    for p in bin_dir.iterdir():
        p.chmod(0o755)
    env = {**os.environ, "PATH": f"{bin_dir}:{os.environ['PATH']}"}
    script = fns + 'cron_ready && echo OK || echo "NO: $PROBLEM"\n'
    r = subprocess.run(["bash", "-c", script], env=env, capture_output=True, text=True)
    want = "NO: crontab exists but no cron service is running"
    assert r.stdout.strip().startswith(want), r.stdout

    (bin_dir / "ps").write_text("#!/bin/sh\nprintf 'init\\ncrond\\n'\n")
    r = subprocess.run(["bash", "-c", script], env=env, capture_output=True, text=True)
    assert r.stdout.strip() == "OK", r.stdout



def test_kit_without_identify_commit_stops_before_any_change(tmp_path: pathlib.Path):
    """Without the script that reads known_code.txt, say the kit is incomplete.

    Args:
        tmp_path: pytest temp dir.
    """
    out, calls = _carry(tmp_path, "apply", without_identify=True, STUB_CODE="a29522e")
    assert "kit is incomplete (identify_commit.py missing)" in out, out
    assert "edited on the server" not in out
    assert not [c for c in calls if c.startswith(("cp ", "restart"))], calls


def _no_disk(tmp_path: pathlib.Path) -> pathlib.Path:
    """A `df` that reports 0 KB free, in a folder to put first on PATH.

    Args:
        tmp_path: pytest temp dir.

    Returns:
        The folder holding the fake df.
    """
    d = tmp_path / "nodisk"
    d.mkdir()
    df = d / "df"
    df.write_text(
        "#!/bin/sh\necho 'Filesystem 1024-blocks Used Available Capacity Mounted on'\n"
        "echo '/dev/x 100 100 0 100% /'\n"
    )
    df.chmod(0o755)
    return d


def test_apply_stops_before_the_backup_when_the_disk_is_full(tmp_path: pathlib.Path):
    """0 KB free: STOPPED before anything is copied out or in, and no backup folder is left.

    Args:
        tmp_path: pytest temp dir.
    """
    d = _no_disk(tmp_path)
    out, calls = _carry(tmp_path, "apply", STUB_CODE="a29522e", PATH=f"{d}:{tmp_path / 'bin'}:{os.environ['PATH']}")
    assert ">>> STOPPED: not enough disk space for the backup" in out, out
    assert "Nothing was changed" in out
    assert not [c for c in calls if c.startswith(("cp ", "restart"))], calls
    assert [p.name for p in (tmp_path / "kit" / "backups").iterdir()] == ["20261214-000000"]


def test_a_backup_cut_off_halfway_is_removed_and_says_nothing_changed(tmp_path: pathlib.Path):
    """Copying utils/ out fails (disk filled up meanwhile): the partial backup is deleted.

    Args:
        tmp_path: pytest temp dir.
    """
    out, calls = _carry(tmp_path, "apply", STUB_CODE="a29522e", STUB_CP_FAIL="*/app/utils*")
    assert ">>> STOPPED: could not back up the running code" in out, out
    assert "Nothing was changed" in out
    assert not [c for c in calls if c.startswith("cp ") and c.split()[-1].startswith("id-new:")], calls
    assert [p.name for p in (tmp_path / "kit" / "backups").iterdir()] == ["20261214-000000"]


def test_rollback_skips_a_backup_that_never_finished(tmp_path: pathlib.Path):
    """A newer backup without COMPLETE (cut off) is never restored; the last complete one is.

    Args:
        tmp_path: pytest temp dir.
    """
    kit, env, log = _kit(tmp_path, owner="target", owner_id="id-new")
    good = kit / "backups" / "20261214-000000"
    (good / "IN_PROGRESS").unlink()
    (good / "COMPLETE").write_text("")
    partial = kit / "backups" / "20261215-000000"
    (partial / "code").mkdir(parents=True)
    (partial / "code" / "main.py").write_text("half")
    (partial / "container").write_text("target")
    (partial / "container_id").write_text("id-new")
    subprocess.run(["bash", str(kit / "site.sh"), "rollback"], env=env, capture_output=True, text=True, timeout=60)
    text = "".join(p.read_text() for p in (kit / "logs").glob("rollback-*.log"))
    assert f"restoring {good}" in text, text
    assert not [c for c in log.read_text().splitlines() if "20261215-000000" in c]


def test_rollback_of_a_stopped_container_copies_the_backup_back_and_starts_it(tmp_path: pathlib.Path):
    """New code died at start (container stopped): rollback still restores and starts it.

    Args:
        tmp_path: pytest temp dir.
    """
    kit, env, log = _kit(tmp_path, owner="target", owner_id="id-new")
    b = kit / "backups" / "20261214-000000"
    (b / "IN_PROGRESS").unlink()
    (b / "COMPLETE").write_text("")
    env["STUB_STATE"] = "false"
    r = subprocess.run(["bash", str(kit / "site.sh"), "rollback"], env=env, capture_output=True, text=True, timeout=60)
    text = "".join(p.read_text() for p in (kit / "logs").glob("rollback-*.log"))
    calls = log.read_text().splitlines()
    assert f"cp {b}/code/. id-new:/app/" in calls, calls
    assert "start id-new" in calls, calls
    assert "old code is back and healthy" in text, text
    assert r.returncode == 0, text


def test_apply_cut_off_then_stopped_resumes_from_its_backup(tmp_path: pathlib.Path):
    """Apply cut off and the container stopped (reboot): apply puts the backup back, not STOPPED.

    Args:
        tmp_path: pytest temp dir.
    """
    kit, env, log = _kit(tmp_path, owner="target", owner_id="id-new")
    env["STUB_STATE"] = "false"
    subprocess.run(["bash", str(kit / "site.sh"), "apply"], env=env, capture_output=True, text=True, timeout=60)
    text = "".join(p.read_text() for p in (kit / "logs").glob("apply-*.log"))
    calls = log.read_text().splitlines()
    assert "container target is exited, not running" in text and "was not finished" in text, text
    assert "start id-new" in calls, calls
    assert "is not running" not in text, text


def test_a_failed_restore_says_the_api_was_changed(tmp_path: pathlib.Path):
    """Restore copy fails during rollback: never claim "Nothing was changed".

    Args:
        tmp_path: pytest temp dir.
    """
    kit, env, _ = _kit(tmp_path, owner="target", owner_id="id-new")
    b = kit / "backups" / "20261214-000000"
    (b / "COMPLETE").write_text("")
    env["STUB_CP_FAIL"] = "* id-new:*"
    subprocess.run(["bash", str(kit / "site.sh"), "rollback"], env=env, capture_output=True, text=True, timeout=60)
    text = "".join(p.read_text() for p in (kit / "logs").glob("rollback-*.log"))
    assert "HAD changed the API" in text, text
    assert "Nothing was changed" not in text, text


def test_survey_never_names_other_containers(tmp_path: pathlib.Path):
    """No API found: the survey counts the host's other containers but does not name them.

    Args:
        tmp_path: pytest temp dir.
    """
    out, _ = _carry(tmp_path, "check", CONTAINER="")
    assert "other containers running: 3 in total" in out, out
    assert "audio-api" not in out, out


def test_apply_on_another_known_commit_names_it_in_the_done_line(tmp_path: pathlib.Path):
    """Running code is 0844ed7, not the base: DONE says 0844ed7 ->, never the kit's base.

    Args:
        tmp_path: pytest temp dir.
    """
    out, _ = _carry(tmp_path, "apply", STUB_CODE="0844ed7")
    assert ">>> DONE: traffic-ai 0844ed7 -> 49a19ae (this kit was made for 6ec8b18)" in out, out
    assert ">>> DONE: traffic-ai 6ec8b18" not in out, out


def test_probe_measures_the_container_gpu_memory_on_the_host(tmp_path: pathlib.Path):
    """Docker: busy and idle MiB come from host nvidia-smi rows of the container's PIDs.

    Args:
        tmp_path: pytest temp dir.
    """
    out, calls = _carry(tmp_path, "probe")
    assert "peak 1500 MiB while busy, 0 MiB when idle" in out, out
    assert [c for c in calls if "--gpu-from-host" in c], calls
    assert "top id-new -eo pid,comm" in calls, calls


def test_probe_fails_when_the_container_keeps_gpu_memory_when_idle(tmp_path: pathlib.Path):
    """The container still holds 1500 MiB after the worker exits: probe fails.

    Args:
        tmp_path: pytest temp dir.
    """
    out, _ = _carry(tmp_path, "probe", STUB_IDLE_MIB="1")
    assert "still 1500 MiB when idle (must be 0)" in out, out


def test_check_masks_secret_values_in_the_container_env(tmp_path: pathlib.Path):
    """MODEL_API_KEY=... is listed by name only.

    Args:
        tmp_path: pytest temp dir.
    """
    out, _ = _carry(tmp_path, "check", STUB_CODE="a29522e", STUB_ENV=r"MODEL_API_KEY=s3cr3t\nMODEL_IDLE_UNLOAD_S=60\n")
    assert "MODEL_API_KEY=***" in out and "s3cr3t" not in out, out
    assert "MODEL_IDLE_UNLOAD_S=60" in out, out


def test_a_stop_after_restoring_an_interrupted_update_says_the_api_was_changed(tmp_path: pathlib.Path):
    """apply first puts back an interrupted update's backup; a later STOP must not claim nothing changed.

    Args:
        tmp_path: pytest temp dir.
    """
    kit, env, _ = _kit(tmp_path, owner="target", owner_id="id-new")
    (kit / "CARRY").write_text("traffic-ai 6ec8b18 -> 49a19ae\n")
    (kit / "BASE").write_text("6ec8b18 a29522e\n")
    (kit / "known_code.txt").write_text(KNOWN)
    env["STUB_CODE"] = ""
    subprocess.run(["bash", str(kit / "site.sh"), "apply"], env=env, capture_output=True, text=True, timeout=60)
    text = "".join(p.read_text() for p in (kit / "logs").glob("apply-*.log"))
    assert "old code restored" in text and ">>> STOPPED: the running code is not 6ec8b18" in text, text
    assert "HAD changed the API" in text and "Nothing was changed" not in text, text


def test_a_stop_after_starting_a_stopped_container_says_the_api_was_changed(tmp_path: pathlib.Path):
    """The kit copied a backup into a stopped container and started it; a later STOP says so.

    Args:
        tmp_path: pytest temp dir.
    """
    kit, env, _ = _kit(tmp_path, owner="target", owner_id="id-new")
    env["STUB_STATE"] = "false"
    (tmp_path / "bin" / "sha256sum").write_text("#!/bin/sh\nexit 1\n")
    subprocess.run(["bash", str(kit / "site.sh"), "apply"], env=env, capture_output=True, text=True, timeout=60)
    text = "".join(p.read_text() for p in (kit / "logs").glob("apply-*.log"))
    assert "kit files are damaged" in text, text
    assert "HAD changed the API" in text and "Nothing was changed" not in text, text


def test_check_never_prints_values_of_unknown_model_variables(tmp_path: pathlib.Path):
    """Only known non-secret names show a value; any other MODEL_* name shows ***.

    Args:
        tmp_path: pytest temp dir.
    """
    env = r"MODEL_URL=https://bob:hunter2@hub.local/m\nMODEL_PWD=hunter3\nMODEL_AUTH=Bearer hunter5\nMODEL_IDLE_UNLOAD_S=60\nALPR_DEVICE=cuda:0\n"
    out, _ = _carry(tmp_path, "check", STUB_CODE="a29522e", STUB_ENV=env)
    assert "hunter" not in out, out
    assert "MODEL_URL=***" in out and "MODEL_IDLE_UNLOAD_S=60" in out and "ALPR_DEVICE=cuda:0" in out, out


def test_rerun_after_updating_another_commit_still_names_that_commit(tmp_path: pathlib.Path):
    """ALREADY INSTALLED after an update from 0844ed7: DONE names 0844ed7, never the kit's base.

    Args:
        tmp_path: pytest temp dir.
    """
    first, _ = _carry(tmp_path, "apply", STUB_CODE="0844ed7")
    assert ">>> DONE: traffic-ai 0844ed7 -> 49a19ae" in first, first
    kit = tmp_path / "kit"
    for p in (kit / "logs").glob("*"):
        p.unlink()
    env = {**os.environ, "PATH": f"{tmp_path / 'bin'}:{os.environ['PATH']}", "STUB_LOG": str(tmp_path / "docker.log"),
           "CONTAINER": "target", "SITE_DETACHED": "1", "STUB_ID": "id-new", "STUB_SMI": str(tmp_path / "smi.txt"),
           "STUB_CODE": "0844ed7", "STUB_RUNNING": "abc 2026-12-14 test", "SITE_ME": "bash kit/run.sh"}
    subprocess.run(["bash", str(kit / "site.sh"), "apply"], env=env, capture_output=True, text=True, timeout=60)
    text = "".join(p.read_text() for p in (kit / "logs").glob("apply-*.log"))
    assert ">>> ALREADY INSTALLED" in text, text
    assert ">>> DONE: traffic-ai 0844ed7 -> 49a19ae" in text and "DONE: traffic-ai 6ec8b18" not in text, text


def test_rollback_of_a_crash_looping_container_restores_and_restarts_it(tmp_path: pathlib.Path):
    """Restart policy + new code crashing at start = status `restarting`: rollback still restores it.

    Args:
        tmp_path: pytest temp dir.
    """
    kit, env, log = _kit(tmp_path, owner="target", owner_id="id-new")
    b = kit / "backups" / "20261214-000000"
    (b / "IN_PROGRESS").unlink()
    (b / "COMPLETE").write_text("")
    env["STUB_STATUS"] = "restarting"
    r = subprocess.run(["bash", str(kit / "site.sh"), "rollback"], env=env, capture_output=True, text=True, timeout=60)
    text = "".join(p.read_text() for p in (kit / "logs").glob("rollback-*.log"))
    calls = log.read_text().splitlines()
    assert f"cp {b}/code/. id-new:/app/" in calls, calls
    assert "restart id-new" in calls, calls
    assert "old code is back and healthy" in text and r.returncode == 0, text


def test_a_second_apply_while_one_runs_says_nothing_changed(tmp_path: pathlib.Path):
    """The kit lock is held: STOPPED plus "Nothing was changed", like every stop before a write.

    Args:
        tmp_path: pytest temp dir.
    """
    kit, env, _ = _kit(tmp_path, owner="target", owner_id="id-new")
    flock = tmp_path / "bin" / "flock"
    flock.write_text("#!/bin/sh\nexit 1\n")
    flock.chmod(0o755)
    subprocess.run(["bash", str(kit / "site.sh"), "apply"], env=env, capture_output=True, text=True, timeout=60)
    text = "".join(p.read_text() for p in (kit / "logs").glob("apply-*.log"))
    assert ">>> STOPPED: another apply/rollback from this kit is still running" in text, text
    assert "Nothing was changed" in text, text


def test_install_keeps_the_app_folder_owner_and_mode(tmp_path: pathlib.Path):
    """`cp -a .site_new/. ./` copies `.`'s mode onto the app folder; the install puts it back.

    Runs the exact install command site.sh sends to the container, with GNU coreutils.

    Args:
        tmp_path: pytest temp dir.
    """
    gnu = {n: shutil.which(f"g{n}") for n in ("cp", "stat", "chown", "chmod")}
    if not all(gnu.values()) or os.path.realpath(gnu["cp"]).endswith("git"):
        pytest.skip("needs GNU coreutils (gcp, gstat, gchown, gchmod)")
    (tmp_path / "run").mkdir()
    _, calls = _carry(tmp_path / "run", "apply", STUB_CODE="a29522e")
    install = [c for c in calls if "cp -a .site_new/. ./" in c]
    assert install, calls
    script = install[0].split("sh -c ", 1)[1]
    shims = tmp_path / "gnu"
    shims.mkdir()
    for n, p in gnu.items():
        (shims / n).symlink_to(p)
    app = tmp_path / "app"
    (app / ".site_new").mkdir(parents=True)
    (app / ".site_new" / "main.py").write_text("new")
    app.chmod(0o750)
    (app / ".site_new").chmod(0o755)
    subprocess.run(["sh", "-c", script], cwd=app, env={**os.environ, "PATH": f"{shims}:{os.environ['PATH']}"}, check=True)
    assert oct(app.stat().st_mode & 0o777) == "0o750"
    assert (app / "main.py").read_text() == "new" and not (app / ".site_new").exists()


def test_check_hides_urls_even_under_known_names(tmp_path: pathlib.Path):
    """VEHICLE_WEIGHT may be a URL with a password in it: never printed.

    Args:
        tmp_path: pytest temp dir.
    """
    env = r"VEHICLE_WEIGHT=https://deploy:ghp_tok123@git.local/w/v.pt\nPLATE_WEIGHT=/models/plate.pt\n"
    out, _ = _carry(tmp_path, "check", STUB_CODE="a29522e", STUB_ENV=env)
    assert "ghp_tok123" not in out and "VEHICLE_WEIGHT=***" in out, out
    assert "PLATE_WEIGHT=/models/plate.pt" in out, out


def test_check_does_not_recommend_the_update_when_the_backup_will_not_fit(tmp_path: pathlib.Path):
    """0 KB free: check names the disk problem and does not say READY.

    Args:
        tmp_path: pytest temp dir.
    """
    d = _no_disk(tmp_path)
    out, _ = _carry(tmp_path, "check", STUB_CODE="a29522e", PATH=f"{d}:{tmp_path / 'bin'}:{os.environ['PATH']}")
    assert "not enough disk space for the backup" in out, out
    assert ">>> READY" not in out and "NO OPTION I CAN RECOMMEND" in out, out


def _without_flock(tmp_path: pathlib.Path, path: str) -> str:
    """The same commands but no flock, also where flock shares a folder with bash (Debian, Ubuntu).

    Args:
        tmp_path: pytest temp dir.
        path: the PATH to copy.

    Returns:
        A PATH without flock.
    """
    kept = []
    for i, folder in enumerate(path.split(":")):
        if (pathlib.Path(folder) / "flock").exists():
            links = tmp_path / f"noflock{i}"
            links.mkdir()
            for command in pathlib.Path(folder).iterdir():
                if command.name != "flock":
                    (links / command.name).symlink_to(command)
            folder = str(links)
        kept.append(folder)
    return ":".join(kept)


def test_without_flock_a_second_apply_waits_for_the_first(tmp_path: pathlib.Path):
    """No flock on the server: a lock folder with a live owner pid stops the second apply.

    Args:
        tmp_path: pytest temp dir.
    """
    kit, env, log = _kit(tmp_path, owner="target", owner_id="id-new")
    env["PATH"] = _without_flock(tmp_path, env["PATH"])
    (kit / ".lockdir").mkdir()
    holder = subprocess.Popen(["bash", "-c", "sleep 30; :", "site.sh"])
    try:
        (kit / ".lockdir" / "pid").write_text(str(holder.pid))
        subprocess.run(["bash", str(kit / "site.sh"), "apply"], env=env, capture_output=True, text=True, timeout=60)
    finally:
        holder.kill()
    text = "".join(p.read_text() for p in (kit / "logs").glob("apply-*.log"))
    assert ">>> STOPPED: another apply/rollback from this kit is still running" in text, text
    assert not [c for c in log.read_text().splitlines() if c.startswith(("cp ", "restart"))] if log.exists() else True


def test_without_flock_a_dead_owners_lock_is_taken_over(tmp_path: pathlib.Path):
    """The lock folder names a pid that no longer runs (apply killed): the next apply goes ahead.

    Args:
        tmp_path: pytest temp dir.
    """
    kit, env, _ = _kit(tmp_path, owner="target", owner_id="id-new")
    env["PATH"] = _without_flock(tmp_path, env["PATH"])
    (kit / ".lockdir").mkdir()
    dead = subprocess.Popen(["true"])
    dead.wait()
    (kit / ".lockdir" / "pid").write_text(str(dead.pid))
    subprocess.run(["bash", str(kit / "site.sh"), "apply"], env=env, capture_output=True, text=True, timeout=60)
    text = "".join(p.read_text() for p in (kit / "logs").glob("apply-*.log"))
    assert "still running" not in text, text
    assert "a previous apply was interrupted" in text, text
    assert not (kit / ".lockdir").exists()


def test_the_container_is_found_by_its_host_port_not_its_inner_port(tmp_path: pathlib.Path):
    """`docker ps --filter publish=7862` matches the container side; the API is the one bound to host 7862.

    Args:
        tmp_path: pytest temp dir.
    """
    out, calls = _carry(tmp_path, "check", STUB_CODE="a29522e", CONTAINER="", STUB_PS=r"idb other-app\nida traffic\n")
    assert "the API runs in Docker container traffic" in out, out
    assert not [c for c in calls if c.startswith("exec") and "other-app" in c], calls


def test_live_unrelated_pid_in_a_stale_lock_does_not_block(tmp_path: pathlib.Path):
    """After a reboot the lock's pid can belong to another program: its lock is taken over.

    Args:
        tmp_path: pytest temp dir.
    """
    kit, env, _ = _kit(tmp_path, owner="target", owner_id="id-new")
    env["PATH"] = _without_flock(tmp_path, env["PATH"])
    holder = subprocess.Popen(["sleep", "30"])
    proc = tmp_path / "proc" / str(holder.pid)
    proc.mkdir(parents=True)
    (proc / "cmdline").write_bytes(b"sleep\x0030\x00")
    env["SITE_PROC"] = str(tmp_path / "proc")
    (kit / ".lockdir").mkdir()
    (kit / ".lockdir" / "pid").write_text(str(holder.pid))
    try:
        subprocess.run(["bash", str(kit / "site.sh"), "apply"], env=env, capture_output=True, text=True, timeout=60)
    finally:
        holder.kill()
    text = "".join(p.read_text() for p in (kit / "logs").glob("apply-*.log"))
    assert "still running" not in text and "a previous apply was interrupted" in text, text


def test_a_rollback_that_ends_unhealthy_says_the_api_was_changed(tmp_path: pathlib.Path):
    """Backup copied in and restarted, /health then fails: the end says HAD changed.

    Args:
        tmp_path: pytest temp dir.
    """
    kit, env, _ = _kit(tmp_path, owner="target", owner_id="id-new")
    (kit / "backups" / "20261214-000000" / "COMPLETE").write_text("")
    env.update(STUB_UNHEALTHY="1", SITE_HEALTH_WAIT="2")
    r = subprocess.run(["bash", str(kit / "site.sh"), "rollback"], env=env, capture_output=True, text=True, timeout=60)
    text = "".join(p.read_text() for p in (kit / "logs").glob("rollback-*.log"))
    assert r.returncode != 0 and ">>> STOPPED: the backup is restored, but /health does not answer" in text, text
    assert "HAD changed the API" in text, text


def test_a_pending_backup_of_a_container_that_is_gone_is_set_aside(tmp_path: pathlib.Path):
    """The interrupted update's container no longer exists: its backup can't block every apply.

    Args:
        tmp_path: pytest temp dir.
    """
    kit, env, log = _kit(tmp_path, owner="other")
    env["STUB_GONE"] = "other"
    subprocess.run(["bash", str(kit / "site.sh"), "apply"], env=env, capture_output=True, text=True, timeout=60)
    text = "".join(p.read_text() for p in (kit / "logs").glob("apply-*.log"))
    old = kit / "backups" / "20261214-000000"
    assert "container 'other' of the interrupted update" in text and "no longer exists" in text, text
    assert (old / "OBSOLETE_container_gone").exists() and not (old / "IN_PROGRESS").exists()
    assert not [c for c in log.read_text().splitlines() if "20261214-000000" in c]


def test_check_with_an_interrupted_update_and_a_full_disk_is_not_ready(tmp_path: pathlib.Path):
    """Finishing an interrupted update ends in a new backup: a full disk means no recommendation.

    Args:
        tmp_path: pytest temp dir.
    """
    kit, env, log = _kit(tmp_path, owner="target", owner_id="id-new")
    d = _no_disk(tmp_path)
    env["PATH"] = f"{d}:{env['PATH']}"
    env.pop("SITE_DETACHED")
    r = subprocess.run(["bash", str(kit / "site.sh"), "check"], env=env, capture_output=True, text=True, timeout=60,
                       stdin=subprocess.DEVNULL)
    assert "not enough disk space for the backup" in r.stdout and ">>> READY" not in r.stdout, r.stdout
    env["SITE_DETACHED"] = "1"
    subprocess.run(["bash", str(kit / "site.sh"), "apply"], env=env, capture_output=True, text=True, timeout=60)
    text = "".join(p.read_text() for p in (kit / "logs").glob("apply-*.log"))
    assert ">>> STOPPED: not enough disk space" in text and "Nothing was changed" in text, text
    assert not [c for c in log.read_text().splitlines() if c.startswith(("cp ", "restart"))]


def test_restoring_a_backup_keeps_the_app_folder_owner_and_mode(tmp_path: pathlib.Path):
    """put_tree (rollback, automatic restore) must not copy the backup folder's mode onto the app folder.

    Args:
        tmp_path: pytest temp dir.
    """
    gnu = {n: shutil.which(f"g{n}") for n in ("cp", "stat", "chown", "chmod")}
    if not all(gnu.values()) or os.path.realpath(gnu["cp"]).endswith("git"):
        pytest.skip("needs GNU coreutils (gcp, gstat, gchown, gchmod)")
    shims = tmp_path / "gnu"
    shims.mkdir()
    for n, p in gnu.items():
        (shims / n).symlink_to(p)
    app, code = tmp_path / "app", tmp_path / "bk" / "code"
    app.mkdir()
    code.mkdir(parents=True)
    (code / "main.py").write_text("old")
    app.chmod(0o750)
    code.chmod(0o755)
    text = SITE.read_text()
    funcs = "".join(re.search(rf"^{n}\(\) \{{.*?^\}}\n", text, re.S | re.M).group(0) for n in ("asowner", "put_tree")) + re.search(r"^set_mode\(\) .*\n", text, re.M).group(0)
    script = f'INSTALL_KIND=native APPDIR="{app}"\n{funcs}put_tree "{code}"'
    subprocess.run(["bash", "-c", script], env={**os.environ, "PATH": f"{shims}:{os.environ['PATH']}"}, check=True)
    assert oct(app.stat().st_mode & 0o777) == "0o750"
    assert (app / "main.py").read_text() == "old"


def test_after_a_sudo_run_a_plain_run_says_to_use_sudo_again(tmp_path: pathlib.Path):
    """kit/.lock left root-owned by `sudo bash kit/run.sh apply`: say so, not "another apply is running".

    Args:
        tmp_path: pytest temp dir.
    """
    if os.geteuid() == 0:
        pytest.skip("root can write anything")
    kit, env, _ = _kit(tmp_path, owner="target", owner_id="id-new")
    (kit / ".lock").write_text("")
    (kit / ".lock").chmod(0o444)
    env["SITE_ME"] = "bash kit/run.sh"
    r = subprocess.run(["bash", str(kit / "site.sh"), "rollback"], env=env, capture_output=True, text=True, timeout=60)
    assert r.returncode == 1, r.stdout + r.stderr
    assert "an earlier run used sudo" in r.stdout and "sudo bash kit/run.sh rollback" in r.stdout, r.stdout
    assert "still running" not in r.stdout + r.stderr


def test_health_check_ignores_proxy_settings_in_the_container(tmp_path: pathlib.Path):
    """Docker can inject http_proxy; /health on 127.0.0.1 must still be read directly.

    Args:
        tmp_path: pytest temp dir.
    """
    import http.server
    import sys
    import threading

    class Health(http.server.BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'{"status":"healthy"}')

        def log_message(self, *a):
            pass

    srv = http.server.HTTPServer(("127.0.0.1", 0), Health)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    body = re.search(r'^health\(\) \{\n  inapp "\$PY" -c "\n(.*?)"\n\}', SITE.read_text(), re.S | re.M).group(1)
    code = body.replace("$INNER_PORT", str(srv.server_port))
    env = {**os.environ, "http_proxy": "http://127.0.0.1:9", "HTTP_PROXY": "http://127.0.0.1:9", "no_proxy": "", "NO_PROXY": ""}
    try:
        r = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=30)
    finally:
        srv.shutdown()
    assert r.returncode == 0 and "healthy" in r.stdout, r.stdout + r.stderr


def test_a_failed_systemd_reload_after_the_unit_is_written_says_the_api_was_changed(tmp_path: pathlib.Path):
    """The unit file is in /etc/systemd/system when daemon-reload fails: STOPPED must not say nothing changed.

    Args:
        tmp_path: pytest temp dir.
    """
    src = SITE.read_text()
    msgs = "".join(re.search(rf"^{n}\(\) .*\n", src, re.M).group(0) for n in ("die", "changed"))
    a = src.index("BOOT_DIR=")
    fns = src[a : src.index("\n}\n", src.index("install_systemd() {")) + 3]
    unitf = tmp_path / "traffic-ai-api.service"
    home = tmp_path / "home"
    home.mkdir()
    script = "WROTE=0; LOG=/dev/null\n" + msgs + fns + (
        f'UNITF="{unitf}"; SUDO=""\n'
        "say() { :; }; systemd_ready() { return 0; }; wait_healthy() { return 0; }; spec_ok() { return 0; }\n"
        "listen_pids() { :; }; port_busy() { return 0; }\n"
        'systemctl() { [ "$1" != daemon-reload ]; }\n'
        "restart_native() { :; }\n"
        'install() { cp "${@: -2:1}" "${@: -1}"; }\n'
        'save_launch() { printf "a\\0" > "$1/launch.argv"; printf "E=1\\0" > "$1/launch.env"; printf "%s" "$KIT/logs/x.log" > "$1/launch.out"; }\n'
        "KIT=/kit; APPDIR=/srv/api; PORT=7862; INSTALL_KIND=native\n"
        'install_systemd || die "$PROBLEM"\n'
    )
    r = subprocess.run(["bash", "-c", script], env={**os.environ, "HOME": str(home)}, capture_output=True, text=True)
    assert unitf.exists(), r.stdout + r.stderr
    assert "HAD changed" in r.stdout and "Nothing was changed" not in r.stdout, r.stdout + r.stderr


def test_an_automatic_rollback_after_the_new_code_died_starts_the_container_before_cleaning_up(tmp_path: pathlib.Path):
    """New code exits at start: docker exec cannot run in a stopped container, so restore starts it first.

    Args:
        tmp_path: pytest temp dir.
    """
    out, calls = _carry(tmp_path, "apply", STUB_CODE="a29522e", STUB_DIES="1", SITE_HEALTH_WAIT="2")
    assert ">>> ROLLED BACK" in out, out
    assert "start id-new" in calls, calls
    after = calls[calls.index("start id-new"):]
    assert [c for c in after if c.startswith("exec") and "rm -rf .site_new" in c], calls


def test_a_container_the_new_code_killed_is_started_even_when_the_old_code_cannot_be_copied_back(tmp_path: pathlib.Path):
    """The automatic undo must not leave the container stopped because one copy failed.

    Args:
        tmp_path: pytest temp dir.
    """
    out, calls = _carry(
        tmp_path, "apply", STUB_CODE="a29522e", STUB_DIES="1", STUB_CP_FAIL="*/code/. id-new:*", SITE_HEALTH_WAIT="2"
    )
    assert "start id-new" in calls, calls
    assert "ROLLBACK DID NOT COME BACK HEALTHY" in out, out


def test_a_stopped_container_rollback_puts_back_the_recorded_folder_owner_and_mode(tmp_path: pathlib.Path):
    """The copy into a stopped container already changed the folder: the mode comes from the backup, not the live folder.

    Args:
        tmp_path: pytest temp dir.
    """
    kit, env, log = _kit(tmp_path, owner="target", owner_id="id-new")
    b = kit / "backups" / "20261214-000000"
    (b / "IN_PROGRESS").unlink()
    (b / "COMPLETE").write_text("")
    (b / "app_mode").write_text("1000:1000 750\n")
    env["STUB_STATE"] = "false"
    subprocess.run(["bash", str(kit / "site.sh"), "rollback"], env=env, capture_output=True, text=True, timeout=60)
    text = "".join(p.read_text() for p in (kit / "logs").glob("rollback-*.log"))
    calls = log.read_text().splitlines()
    assert [c for c in calls if c.startswith("exec") and "chown 1000:1000 . && chmod 750 ." in c], calls
    assert "is the last backup" in text and "was not finished" not in text, text


def test_check_on_a_stopped_container_with_a_cut_off_update_names_the_way_out(tmp_path: pathlib.Path):
    """After a cut-off apply and a reboot the container is exited: check says apply or rollback, not "ask Claude".

    Args:
        tmp_path: pytest temp dir.
    """
    kit, env, _ = _kit(tmp_path, owner="target", owner_id="id-new")
    env.pop("SITE_DETACHED")
    env.update(STUB_STATUS="exited", STUB_STATE="false", SITE_ME="bash kit/run.sh")
    for mode in ("check", "status"):
        r = subprocess.run(["bash", str(kit / "site.sh"), mode], env=env, capture_output=True, text=True, timeout=60,
                           stdin=subprocess.DEVNULL)
        assert "To finish it: bash kit/run.sh apply" in r.stdout, (mode, r.stdout)
        assert "bash kit/run.sh rollback" in r.stdout and "ask Claude" not in r.stdout, (mode, r.stdout)


def test_status_while_a_detached_apply_runs_says_wait(tmp_path: pathlib.Path):
    """README step 5 after an SSH drop: status during a running apply says so instead of "API not found".

    Args:
        tmp_path: pytest temp dir.
    """
    if not shutil.which("flock"):
        pytest.skip("needs flock")
    kit, env, _ = _kit(tmp_path, owner="target", owner_id="id-new")
    env.pop("SITE_DETACHED")
    env.update(STUB_STATUS="exited", STUB_STATE="false", SITE_ME="bash kit/run.sh")
    (kit / ".lock").write_text("")
    holder = subprocess.Popen(["flock", str(kit / ".lock"), "sleep", "30"])
    try:
        import time
        time.sleep(1)
        r = subprocess.run(["bash", str(kit / "site.sh"), "status"], env=env, capture_output=True, text=True, timeout=60)
    finally:
        holder.kill()
    assert ">>> WAIT: an apply or rollback from this kit is still running" in r.stdout, r.stdout
    assert "ask Claude" not in r.stdout, r.stdout


def _function(name: str) -> str:
    """One shell function of site.sh, as text.

    Args:
        name: the function's name.

    Returns:
        Its definition with a trailing newline.
    """
    src = SITE.read_text()
    first = re.search(rf"^{name}\(\)[^\n]*\}}[ \t]*$", src, re.M)
    found = first or re.search(rf"^{name}\(\).*?^\}}$", src, re.M | re.S)
    assert found, name
    return found.group(0) + "\n"


def test_a_start_record_the_kit_refuses_never_stops_the_running_api(tmp_path: pathlib.Path):
    """c09, 2026-12-30: restart_native killed the API, then refused its own record and left it down.

    Args:
        tmp_path: pytest temp dir.
    """
    spec = tmp_path / "backup"
    spec.mkdir()
    for name in ("launch.argv", "launch.env", "launch.out", "launch.py"):
        (spec / name).write_text("x")
    (spec / "launch.uid").write_text(str(os.getuid()))
    spec.chmod(0o775)
    api = subprocess.Popen(["sleep", "60"])
    try:
        script = (
            _function("spec_ok")
            + _function("restart_native")
            + "say() { echo \"$*\"; }; sleep() { :; }\n"
            + f"listen_pids() {{ kill -0 {api.pid} 2>/dev/null && echo {api.pid}; }}\n"
            + "port_busy() { return 1; }\n"
            + f'KIT="{tmp_path}"; APPDIR="{tmp_path}"; PORT=7862; UNIT=""; WROTE=0; MODE=apply\n'
            + f'restart_native "{spec}" || echo REFUSED\n'
        )
        r = subprocess.run(["bash", "-c", script], capture_output=True, text=True, timeout=30)
        assert "can be changed by other users" in r.stdout and "REFUSED" in r.stdout, r
        assert api.poll() is None, "the running API was stopped"
    finally:
        api.kill()
        api.wait()


def test_systemd_install_stops_before_any_change_when_its_start_record_is_refused(tmp_path: pathlib.Path):
    """The way back from a failed service is that record, so it is checked while the API still runs.

    Args:
        tmp_path: pytest temp dir.
    """
    src = SITE.read_text()
    fns = src[src.index("BOOT_DIR=") : src.index("\n}\n", src.index("install_systemd() {")) + 3]
    boot = tmp_path / ".traffic-ai-boot"
    boot.mkdir()
    boot.chmod(0o775)
    calls = tmp_path / "calls"
    script = fns + _function("spec_ok") + (
        f'UNITF="{tmp_path}/unit"; SUDO=""; KIT=/kit; APPDIR=/srv/api; PORT=7862\n'
        "say() { :; }; systemd_ready() { return 0; }\n"
        'save_launch() { local f; for f in argv env uid out py; do id -u > "$1/launch.$f"; done; }\n'
        f'install() {{ echo install >> "{calls}"; }}; systemctl() {{ echo systemctl >> "{calls}"; }}\n'
        f'listen_pids() {{ echo listen_pids >> "{calls}"; }}\n'
        'install_systemd || echo "$PROBLEM"\n'
    )
    r = subprocess.run(["bash", "-c", script], env={**os.environ, "HOME": str(tmp_path)}, capture_output=True, text=True)
    assert "can be changed by other users" in r.stdout, r
    assert not calls.exists(), calls.read_text()


@pytest.mark.skipif(not pathlib.Path("/proc/net/tcp").exists(), reason="reads /proc (Linux)")
def test_backup_made_under_umask_002_restarts_the_api(tmp_path: pathlib.Path):
    """The c09 failure end to end: umask 002, a plain program, backup, then stop and start it.

    Args:
        tmp_path: pytest temp dir.
    """
    app = tmp_path / "app"
    (app / "utils").mkdir(parents=True)
    (app / "main.py").write_text(
        "import http.server, sys\n"
        "http.server.HTTPServer(('127.0.0.1', int(sys.argv[1])), "
        "http.server.SimpleHTTPRequestHandler).serve_forever()\n"
    )
    kit = tmp_path / "kit"
    (kit / "logs").mkdir(parents=True)
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    api = subprocess.Popen([sys.executable, "main.py", str(port)], cwd=app)
    names = ("say", "ok", "listen_inodes", "port_busy", "listen_pids", "spec_ok", "save_launch",
             "session_pids", "end_session", "restart_native", "inapp", "get_file", "backup_failed", "make_backup")
    script = (
        "umask 002\n"
        + "".join(_function(n) for n in names)
        + 'die() { echo "DIED: $*"; exit 1; }\n'
        + f'KIT="{kit}"; APPDIR="{app}"; PORT={port}; HEALTH_WAIT=30; TS=20261230-090732; MODE=apply; WROTE=0; UNIT=""\n'
        + f'INSTALL_KIND=native; INSTALL_OWNER="native:{app}"; INSTALL_OWNER_ID="native:{app}"\n'
        + f'APP_PID={api.pid}; APP_UID="$(id -u)"; PY="{sys.executable}"; CODE=base\n'
        + 'i=0; while ! port_busy && [ $i -lt 50 ]; do sleep 0.1; i=$((i+1)); done\n'
        + 'make_backup && restart_native "$B" && echo "UP $APP_PID"\n'
    )
    new = 0
    reaper = threading.Thread(target=api.wait)
    reaper.start()
    try:
        r = subprocess.run(["bash", "-c", script], capture_output=True, text=True, timeout=90)
        up = re.search(r"^UP (\d+)$", r.stdout, re.M)
        assert up, r.stdout + r.stderr
        new = int(up.group(1))
        assert new != api.pid
        with socket.create_connection(("127.0.0.1", port), timeout=5):
            pass
        backup = kit / "backups" / "20261230-090732"
        for p in (backup, *backup.glob("launch.*")):
            assert p.stat().st_mode & 0o022 == 0, p
    finally:
        if new:
            os.kill(new, signal.SIGKILL)
        api.kill()
        reaper.join()
