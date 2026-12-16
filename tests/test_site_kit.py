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
      *".Id"*) echo "$STUB_ID" ;;
      *State.Running*) echo true ;;
      *RestartPolicy*) echo "${STUB_POLICY:-unless-stopped}" ;;
      *AutoRemove*) echo "${STUB_RM:-false}" ;;
      *WorkingDir*) echo /app ;;
      *Config.Image*) echo img ;;
      *Mounts*) printf "%b" "${STUB_MOUNTS:-}" ;;
      *Config.Env*) printf "%b" "${STUB_ENV:-}" ;;
    esac
    exit 0 ;;
  exec)
    case "$*" in
      *"/proc/"*) printf /app/.venv/bin/python ;;
      *DEPLOYED_VERSION*) [ -n "${STUB_RUNNING:-}" ] && echo "$STUB_RUNNING" ;;
      *hashlib*) cat >/dev/null; echo "$STUB_SUM" ;;
      *urllib*) printf '{"status":"healthy","models_resident":{}}' ;;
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
    for name, body in {"docker": STUB_DOCKER, "sha256sum": "#!/bin/sh\nexit 0\n"}.items():
        p = bin_dir / name
        p.write_text(body)
        p.chmod(0o755)
    log = tmp_path / "docker.log"
    env = {**os.environ, "PATH": f"{bin_dir}:{os.environ['PATH']}", "STUB_LOG": str(log),
           "CONTAINER": "target", "SITE_DETACHED": "1", "STUB_ID": "id-new"}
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


def test_pending_backup_of_a_recreated_same_name_container_is_never_restored(tmp_path: pathlib.Path):
    """Same name, new container ID: the stale backup must not be copied into the replacement."""
    kit, env, log = _kit(tmp_path, owner="target", owner_id="id-old")
    subprocess.run(["bash", str(kit / "site.sh"), "apply"], env=env, capture_output=True, text=True, timeout=60)
    text = "".join(p.read_text() for p in (kit / "logs").glob("apply-*.log"))
    assert "was re-created since the interrupted update" in text
    calls = log.read_text().splitlines()
    assert not [c for c in calls if "20261214-000000" in c], calls  # stale backup never touched the container
    stale = kit / "backups" / "20261214-000000"
    assert not (stale / "IN_PROGRESS").exists() and (stale / "OBSOLETE_container_recreated").exists()


def test_pending_backup_of_the_same_container_is_restored(tmp_path: pathlib.Path):
    """Same name and same ID: recovery puts the backed-up code back (the normal interrupted case)."""
    kit, env, log = _kit(tmp_path, owner="target", owner_id="id-new")
    subprocess.run(["bash", str(kit / "site.sh"), "apply"], env=env, capture_output=True, text=True, timeout=60)
    calls = log.read_text().splitlines()
    assert [c for c in calls if c.startswith("cp ") and "20261214-000000/code/." in c], calls


def test_every_change_targets_the_container_id_not_its_name(tmp_path: pathlib.Path):
    """After resolving the name once, cp/exec/restart must hit the ID, so a name reused mid-run can't be hit."""
    kit, env, log = _kit(tmp_path, owner="target", owner_id="id-new")
    subprocess.run(["bash", str(kit / "site.sh"), "apply"], env=env, capture_output=True, text=True, timeout=60)
    calls = log.read_text().splitlines()
    changing = [c for c in calls if c.split()[0] in ("cp", "restart") or c.startswith("exec -u 0")]
    assert changing, calls
    bad = [c for c in changing if " target:" in c or c.endswith(" target") or " target " in c]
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
    for t in ("bash", "sh", "grep", "sed", "tee", "head", "tail", "cat", "date", "mkdir", "rm", "mv",
              "sleep", "nohup", "kill", "cp", "dirname", "printf", "ls", "env", "tr"):
        real = shutil.which(t)
        if real:
            (bare / t).symlink_to(real)
    (bare / "docker").symlink_to(bin_dir / "docker")
    return str(bare)


def test_check_works_on_a_bare_host_and_still_catches_damage(tmp_path: pathlib.Path):
    """No sha256sum/shasum/python/tar on the host: checksums are verified with the container's python."""
    kit, env, log = _kit(tmp_path, owner="target", owner_id="id-new")
    for p in (kit / "backups").iterdir():  # no pending update for this test
        (p / "IN_PROGRESS").unlink()
    (kit / "SHA256SUMS").write_text("goodsum  code.tar\n")
    env = {**env, "PATH": _bare_path(tmp_path, tmp_path / "bin"), "STUB_SUM": "goodsum"}
    env.pop("SITE_DETACHED")
    r = subprocess.run(["bash", str(kit / "site.sh"), "check"], env=env, capture_output=True, text=True, timeout=60)
    assert "checked on the API container" in r.stdout, r.stdout + r.stderr
    assert ">>> READY" in r.stdout
    env["STUB_SUM"] = "badsum"
    r = subprocess.run(["bash", str(kit / "site.sh"), "check"], env=env, capture_output=True, text=True, timeout=60)
    assert "kit files are damaged" in r.stdout and r.returncode != 0


def test_apply_refuses_a_container_started_with_rm(tmp_path: pathlib.Path):
    """A --rm container is deleted when it stops, so an in-place update would vanish: refuse, change nothing."""
    kit, env, log = _kit(tmp_path, owner="target", owner_id="id-new")
    for p in (kit / "backups").iterdir():
        (p / "IN_PROGRESS").unlink()
    env["STUB_RM"] = "true"
    r = subprocess.run(["bash", str(kit / "site.sh"), "apply"], env=env, capture_output=True, text=True, timeout=60)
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
    r = subprocess.run(["bash", str(kit / "site.sh"), "check"], env=env, capture_output=True, text=True, timeout=60)
    assert "no restart policy: after a reboot it stays down" in r.stdout, r.stdout
    assert "Started at boot by crontab" in r.stdout


def test_survey_masks_secrets_before_they_reach_the_logs():
    """Logs come back from the site: command lines and crontab lines must not carry secrets."""
    src = SITE.read_text()
    fn = src[src.index("redact() ("): src.index("\n)\n", src.index("redact() (")) + 3]
    line = ("python main.py --api-key abc123 DB_PASSWORD=hunter2 https://user:pw@host/x TOKEN=zz -p s3cr3t -pattached --token=yy positional_secret admin:hunter3\n"
            "uvicorn SECRET=k1:app\nuvicorn a:k2:c\n"
            ".venv/bin/python -m uvicorn app.main:app --host 0.0.0.0 --port 8020")
    out = subprocess.run(["bash", "-c", fn + "redact"], input=line, capture_output=True, text=True).stdout
    for secret in ("abc123", "hunter2", "user:pw", "zz", "s3cr3t", "attached", "yy", "positional_secret", "hunter3", "k1", "k2"):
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
    """
    kit, env, log = _kit(tmp_path, owner="target", owner_id="id-new")
    for p in (kit / "backups").iterdir():
        (p / "IN_PROGRESS").unlink()
    env.pop("SITE_DETACHED")
    env["SITE_FOREGROUND"] = "1"  # the update it starts runs in this process, so the test sees it
    env.update(stub)
    if choice:
        env["CHOICE"] = choice
    try:
        r = subprocess.run(["bash", str(kit / "site.sh")], env=env, capture_output=True, text=True, timeout=60,
                           stdin=subprocess.DEVNULL, start_new_session=True)  # no terminal to ask on
    except subprocess.TimeoutExpired:
        for p in sorted((kit / "logs").iterdir()):
            print("==", p.name, p.read_text()[-800:])
        raise
    return r, log.read_text().splitlines() if log.exists() else []


def test_plan_recommends_the_update_and_runs_it_when_picked(tmp_path: pathlib.Path):
    r, calls = _plan(tmp_path, choice="1")
    assert ">>> RECOMMENDED: 1" in r.stdout and "<- recommended" in r.stdout, r.stdout
    assert "you picked 1" in r.stdout
    assert "== traffic-ai site kit: apply" in r.stdout  # it went on to the update


def test_plan_offers_reboot_safety_when_docker_would_not_restart_it(tmp_path: pathlib.Path):
    r, _ = _plan(tmp_path, STUB_POLICY="no")
    assert "1) Update to" in r.stdout and "make Docker start it again after a reboot" in r.stdout and "<- recommended" in r.stdout
    assert "no terminal to ask on; nothing done" in r.stdout


def test_plan_with_no_safe_option_says_ask_claude_and_changes_nothing(tmp_path: pathlib.Path):
    r, calls = _plan(tmp_path, STUB_RM="true")
    assert "NO OPTION I CAN RECOMMEND" in r.stdout and "ask Claude" in r.stdout, r.stdout
    assert not [c for c in calls if c.startswith(("cp ", "restart", "update"))], calls


def test_plan_already_installed_recommends_doing_nothing(tmp_path: pathlib.Path):
    r, calls = _plan(tmp_path, choice="1", STUB_RUNNING="abc 2026-12-14 test")
    assert "Do nothing: this version is already running" in r.stdout and "Nothing changed" in r.stdout, r.stdout
    assert not [c for c in calls if c.startswith(("cp ", "restart"))], calls


def test_plan_without_any_api_says_ask_claude(tmp_path: pathlib.Path):
    kit, env, log = _kit(tmp_path)
    env.pop("SITE_DETACHED"); env.pop("CONTAINER")
    env["PORT"] = "7999"
    r = subprocess.run(["bash", str(kit / "site.sh")], env=env, capture_output=True, text=True, timeout=60,
                       stdin=subprocess.DEVNULL, start_new_session=True)
    assert r.returncode != 0 and "NO SAFE OPTION" in r.stdout and "ask Claude" in r.stdout, r.stdout
    assert not [c for c in log.read_text().splitlines() if c.startswith(("cp ", "restart"))]


def test_saved_launch_is_never_started_from_files_others_can_change(tmp_path: pathlib.Path):
    """Rollback restarts the API from files in the backup: they must be ours, unwritable by others, same user."""
    src = SITE.read_text()
    fn = src[src.index("spec_ok() {"): src.index("\n}\n", src.index("spec_ok() {")) + 3]
    d = tmp_path / "b"
    d.mkdir()
    for name in ("launch.argv", "launch.env", "launch.out", "launch.py"):
        (d / name).write_text("x")
    (d / "launch.uid").write_text(str(os.getuid()))

    def check() -> subprocess.CompletedProcess:
        return subprocess.run(["bash", "-c", fn + 'MODE=rollback; spec_ok "$1" && echo OK || echo "NO: $PROBLEM"', "x", str(d)],
                              capture_output=True, text=True)

    assert check().stdout.strip() == "OK"
    (d / "launch.argv").chmod(0o666)
    assert "can be changed by other users" in check().stdout
    (d / "launch.argv").chmod(0o644)
    (d / "launch.uid").write_text("0" if os.getuid() else "12345")
    assert "Re-run as that user" in check().stdout


def test_start_at_boot_adds_one_reboot_line_and_keeps_the_others(tmp_path: pathlib.Path):
    """Run twice: exactly one kit @reboot line naming the API folder, the user's own lines untouched."""
    src = SITE.read_text()
    a = src.index("BOOT_DIR=")
    fns = src[a: src.index("\n}\n", src.index("install_boot() {")) + 3]
    tab = tmp_path / "crontab.txt"
    tab.write_text("@reboot /home/u/other.sh\n0 3 * * * /home/u/nightly.sh\n")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "crontab").write_text(f'#!/bin/sh\nif [ "$1" = -l ]; then cat "{tab}"; else cat > "{tab}"; fi\n')
    (bin_dir / "crontab").chmod(0o755)
    home = tmp_path / "home"
    home.mkdir()
    script = fns + (
        'save_launch() { printf "a\\0" > "$1/launch.argv"; printf "E=1\\0" > "$1/launch.env"; printf "%s" "$KIT/logs/x.log" > "$1/launch.out"; }\n'
        'KIT=/kit; APPDIR=/srv/api; PORT=7862; KIND=native\n'
        'install_boot && install_boot && echo OK || echo "NO: $PROBLEM"\n')
    env = {**os.environ, "PATH": f"{bin_dir}:{os.environ['PATH']}", "HOME": str(home), "SITE_ASSUME_CRON": "1"}
    r = subprocess.run(["bash", "-c", script], env=env, capture_output=True, text=True)
    assert r.stdout.strip() == "OK", r.stdout + r.stderr
    lines = tab.read_text().splitlines()
    assert "@reboot /home/u/other.sh" in lines and "0 3 * * * /home/u/nightly.sh" in lines
    ours = [x for x in lines if "traffic-ai site kit autostart" in x]
    assert ours == [f"@reboot bash {home}/.traffic-ai-boot/start.sh >/dev/null 2>&1 # traffic-ai site kit autostart /srv/api"], lines
    boot = home / ".traffic-ai-boot"
    assert (boot / "start.sh").stat().st_mode & 0o777 == 0o700
    assert (boot / "launch.out").read_text() == f"{boot}/api.log"  # not inside the kit folder, which may be deleted
    assert (boot / "appdir").read_text() == "/srv/api" and (boot / "port").read_text() == "7862"


def test_systemd_service_falls_back_to_the_old_process_when_it_does_not_come_up(tmp_path: pathlib.Path):
    """install_systemd writes a Restart=always unit for this user; if the service never answers, it removes the unit and restarts the API as before."""
    src = SITE.read_text()
    a = src.index("BOOT_DIR=")
    fns = src[a: src.index("\n}\n", src.index("install_systemd() {")) + 3]
    calls = tmp_path / "calls.txt"
    unitf = tmp_path / "traffic-ai-api.service"
    home = tmp_path / "home"
    home.mkdir()
    script = fns + (
        f'UNITF="{unitf}"; SUDO=""\n'
        'say() { :; }; systemd_ready() { return 0; }; wait_healthy() { return 0; }\n'
        'listen_pids() { :; }; port_busy() { return 0; }\n'
        f'systemctl() {{ echo "systemctl $*" >> "{calls}"; }}\n'
        f'restart_native() {{ echo "restart_native $1" >> "{calls}"; }}\n'
        'install() { cp "${@: -2:1}" "${@: -1}"; }\n'
        'save_launch() { printf "a\\0" > "$1/launch.argv"; printf "E=1\\0" > "$1/launch.env"; printf "%s" "$KIT/logs/x.log" > "$1/launch.out"; }\n'
        'KIT=/kit; APPDIR=/srv/api; PORT=7862; KIND=native\n'
        'install_systemd && echo OK || echo "NO: $PROBLEM"\n')
    r = subprocess.run(["bash", "-c", script], env={**os.environ, "HOME": str(home)}, capture_output=True, text=True)
    assert r.stdout.strip().startswith("NO: the systemd service did not come up healthy"), r.stdout + r.stderr
    boot = home / ".traffic-ai-boot"
    unit = (boot / "unit.tmp").read_text()
    for want in (f"User={os.environ.get('USER') or subprocess.check_output(['id', '-nu'], text=True).strip()}",
                 "Restart=always", f"ExecStart={subprocess.check_output(['bash', '-c', 'command -v bash'], text=True).strip()} {boot}/run.sh",
                 "WorkingDirectory=/srv/api", f"RequiresMountsFor=/srv/api {boot}", "WantedBy=multi-user.target", "traffic-ai site kit"):
        assert want in unit, (want, unit)
    assert (boot / "run.sh").stat().st_mode & 0o777 == 0o700
    assert not unitf.exists()  # a unit that never came up is not left behind
    log = calls.read_text().splitlines()
    assert log == ["systemctl daemon-reload", "systemctl enable --now traffic-ai-api.service",
                   "systemctl disable --now traffic-ai-api.service", "systemctl daemon-reload",
                   f"restart_native {boot}"], log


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
    r = subprocess.run(["bash", str(kit / "site.sh"), "check"], env=env, capture_output=True, text=True, timeout=60)
    return r.stdout


def test_check_says_when_the_gpu_lock_is_not_shared_with_the_host(tmp_path: pathlib.Path):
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
