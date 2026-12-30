"""What deploy/carry/rehearse.sh concludes from a native rehearsal: a kit may go to the site only on PASS.

The rehearsal itself needs Docker and takes minutes, so a stand-in for rehearse_native.sh prints its lines here.
"""

import hashlib
import pathlib
import re
import shutil
import subprocess

import pytest

REPO = pathlib.Path(__file__).resolve().parents[1]
CARRY = REPO / "deploy" / "carry"
NAME = "traffic-ai-update-4b27a9a-to-8ae1b0b"
NATIVE = (CARRY / "rehearse_native.sh").read_text()
STEPS_LINE = re.search(r'(?m)^steps="(.*)"$', NATIVE)
STEPS = STEPS_LINE.group(1).split()
ALL_PASS = "\n".join(["GATE same as AI-03: x", *(f"PASS {s}" for s in STEPS), "ROUND cpu DONE in 9 s"])
AI03_FAIL = (
    "PASS check\nFAIL install: apply ended with an error; the API is down at the end "
    "(the kit said: /x/backups/1 can be changed by other users)\nUNTESTED reboot: not reached, because install failed"
)


class Desk:
    """A clone of this repo with the carry scripts as they are now, a built kit and the model folders."""

    def __init__(self, tmp: pathlib.Path):
        self.repo = tmp / "repo"
        subprocess.run(["git", "clone", "-q", "-s", "-n", str(REPO), str(self.repo)], check=True)
        shutil.copytree(CARRY, self.repo / "deploy/carry", ignore=shutil.ignore_patterns("logs"))
        self.home = tmp / "home"
        for d in (
            ".paddlex/official_models/PP-OCRv6_medium_det",
            ".paddlex/official_models/PP-OCRv6_medium_rec",
            ".cache/fast-plate-ocr/cct-s-v2-global-model",
        ):
            (self.home / d).mkdir(parents=True)
        kit = self.repo / "dist" / NAME / "kit"
        kit.mkdir(parents=True)
        (kit / "SHA256SUMS").write_text("made for the test\n")
        self.kit_id = hashlib.sha256((kit / "SHA256SUMS").read_bytes()).hexdigest()
        self.logs = self.repo / "deploy/carry/logs"
        self.logs.mkdir()

    def rehearse(self, lines: str, *args: str, **env: str) -> tuple:
        """Runs rehearse.sh on this machine with a stand-in for the rehearsal.

        Args:
            lines: what the rehearsal prints.
            *args: options of rehearse.sh.
            **env: extra environment.

        Returns:
            (exit code, everything printed, lines of the rehearsal log).
        """
        (self.repo / "said").write_text(lines + "\n")
        (self.repo / "deploy/carry/rehearse_native.sh").write_text(
            f"{STEPS_LINE.group(0)}\necho \"SERVER $SERVER\"; cat '{self.logs}/{NAME}.rehearsal.log' > '{self.repo}/log-during'; cat '{self.repo}/said'\n"
        )
        r = subprocess.run(
            ["bash", str(self.repo / "deploy/carry/rehearse.sh"), *args, NAME],
            env={"PATH": "/usr/local/bin:/opt/homebrew/bin:/usr/bin:/bin", "HOME": str(self.home), "TMPDIR": str(self.home),
                 "REHEARSE_HOST": "local", "REHEARSE_BOX": "mac", **env},
            capture_output=True, text=True, timeout=120,
        )
        log = self.logs / f"{NAME}.rehearsal.log"
        return r.returncode, r.stdout + r.stderr, log.read_text().splitlines() if log.exists() else []


@pytest.fixture
def desk(tmp_path: pathlib.Path) -> Desk:
    """A fresh desk.

    Args:
        tmp_path: pytest temp dir.

    Returns:
        The Desk.
    """
    return Desk(tmp_path)


def test_a_clean_run_passes_and_names_every_gpu_round_untested(desk: Desk):
    rc, out, log = desk.rehearse(ALL_PASS)
    assert rc == 0, out
    assert f"KIT_ID {desk.kit_id}" in log
    assert [f"PASS {s}" for s in STEPS] == [line for line in log if line.startswith("PASS ")]
    for pair in ("cu12", "cu13"):
        assert any(line.startswith(f"UNTESTED GPU round {pair}") for line in log), log


def test_the_ai03_failure_is_a_fail_and_a_nonzero_exit(desk: Desk):
    rc, out, log = desk.rehearse(AI03_FAIL)
    assert rc != 0 and "do not take this kit to the site" in out
    assert any(line.startswith("FAIL install") and "the API is down at the end" in line for line in log), log
    assert "UNTESTED reboot: not reached, because install failed" in log


def test_a_run_that_stops_without_a_word_is_a_fail(desk: Desk):
    rc, out, log = desk.rehearse("PASS check\nPASS install\nPASS health\nPASS rollback\nPASS rerun")
    assert rc != 0, out
    assert any(line.startswith("FAIL rehearsal") for line in log), log


def test_a_step_that_never_said_pass_is_a_fail(desk: Desk):
    rc, out, log = desk.rehearse(ALL_PASS.replace("PASS reboot\n", ""))
    assert rc != 0 and "FAIL reboot: the run did not say PASS" in log, out


def test_an_older_good_log_does_not_outlive_a_new_run(desk: Desk):
    """Neither while the new run goes on, nor when it fails, nor when it is cut off before its end."""
    assert desk.rehearse(ALL_PASS)[0] == 0
    rc, out, log = desk.rehearse(ALL_PASS + "\nFAIL reboot: nobody logged in and the API did not start")
    during = (desk.repo / "log-during").read_text()
    assert "PASS" not in during and "\nFAIL rehearsal: a run" in during
    assert rc != 0 and "FAIL reboot: nobody logged in and the API did not start" in log, out
    assert desk.rehearse(ALL_PASS)[0] == 0
    shutil.rmtree(desk.home / ".paddlex")
    rc, out, log = desk.rehearse(ALL_PASS)
    assert rc != 0 and any(line.startswith("FAIL rehearsal: a run") for line in log), out


def test_a_server_that_others_use_never_gets_the_systemd_container(desk: Desk):
    """Its steps count beside the round on the Mac, never instead of it."""
    rc, out, log = desk.rehearse(ALL_PASS, SERVER="plain", REHEARSE_BOX="222")
    assert rc != 0 and "SERVER plain" in out and "run rehearse.sh on the Mac" in out
    rc, out, log = desk.rehearse(ALL_PASS)
    assert rc == 0 and "SERVER systemd" in out and "PASS plain-container on box 222" in log, out
    rc, out, log = desk.rehearse("FAIL install: x", SERVER="plain", REHEARSE_BOX="222")
    assert rc != 0 and "FAIL plain-container: FAIL install: x" in log, out
    assert "ssh_ \"SERVER=plain KEEP=" in (CARRY / "rehearse.sh").read_text(), "a run on another host is always plain"


@pytest.mark.parametrize("system, refused", [("Ubuntu 22.04.5 LTS", True), ("", True), ("OrbStack", False), ("Docker Desktop", False)])
def test_the_systemd_container_starts_only_in_a_desktop_vm(tmp_path: pathlib.Path, system: str, refused: bool):
    docker = tmp_path / "docker"
    docker.write_text(f"#!/bin/sh\necho \"$@\" >> '{tmp_path}/calls'\n[ \"$1\" != info ] || echo '{system}'\n[ \"$1\" = info ]\n")
    docker.chmod(0o755)
    r = subprocess.run(
        ["bash", str(CARRY / "rehearse_native.sh"), str(tmp_path), NAME, "4b27a9a", "8ae1b0b"],
        env={"PATH": f"{tmp_path}:/usr/bin:/bin", "SERVER": "systemd"}, capture_output=True, text=True, timeout=60,
    )
    calls = (tmp_path / "calls").read_text()
    assert r.returncode != 0 and ("that is refused here" in r.stdout) is refused, r.stdout
    assert ("run " in calls) is not refused, calls


def test_a_gpu_round_counts_only_for_the_kit_it_ran_on(desk: Desk):
    rc, out, log = desk.rehearse("PASS check\nROUND cu12 DONE in 9 s", "--gpu", "cu12")
    assert rc != 0 and "PASS gpu-cu12 on box mac" in log, "a GPU round alone is not a rehearsal: " + out
    rc, out, log = desk.rehearse(ALL_PASS)
    assert rc == 0 and "PASS gpu-cu12 on box mac" in log, out
    (desk.repo / "dist" / NAME / "kit" / "SHA256SUMS").write_text("another build\n")
    rc, out, log = desk.rehearse(ALL_PASS)
    assert rc == 0 and any(line.startswith("UNTESTED GPU round cu12") for line in log), out


def test_a_failed_gpu_round_fails_the_kit(desk: Desk):
    desk.rehearse(ALL_PASS)
    rc, out, log = desk.rehearse("FAIL health: fast-plate-ocr does not run on the GPU", "--gpu", "cu13")
    assert rc != 0, out
    assert "FAIL gpu-cu13: FAIL health: fast-plate-ocr does not run on the GPU" in log


@pytest.mark.parametrize("lines, caught", [(AI03_FAIL, True), (ALL_PASS, False), ("FAIL setup: no Docker", False)])
def test_the_self_test_accepts_only_the_ai03_failure(desk: Desk, lines: str, caught: bool):
    rc, out, log = desk.rehearse(lines, "--self-test")
    assert (rc == 0) is caught, out
    assert log == [], "a self-test must not write the log that package.sh reads"


def test_a_failed_self_test_spoils_the_log_of_that_kit(desk: Desk):
    assert desk.rehearse(ALL_PASS)[0] == 0
    rc, out, log = desk.rehearse(ALL_PASS, "--self-test")
    assert rc != 0 and any(line.startswith("FAIL self-test") for line in log), out


def test_the_surprises_count_only_when_they_ran(desk: Desk):
    """A known gap is shown and does not fail the kit; any other failed surprise does; not run means UNTESTED."""
    rc, out, log = desk.rehearse(ALL_PASS)
    assert rc == 0 and any(line.startswith("UNTESTED surprises") for line in log), out
    known = "KNOWN-GAP gap-2-reboot-after-done: the API is down at the end"
    rc, out, log = desk.rehearse(f"{ALL_PASS}\n{known}\nSURPRISES DONE", "--full")
    assert rc == 0 and known in log and not any("UNTESTED surprises" in line for line in log), out
    rc, out, log = desk.rehearse(f"{ALL_PASS}\nFAIL disk-full: apply hangs\nSURPRISES DONE", "--full")
    assert rc != 0 and "FAIL disk-full: apply hangs" in log, out
    rc, out, log = desk.rehearse(ALL_PASS, "--full", SERVER="plain")
    assert rc != 0 and "--full needs systemd" in out


@pytest.mark.parametrize("known, reason, printed", [
    ("2", "the API is down", "KNOWN-GAP gap-2-x: the API is down"),
    ("2", "setup: no SSH", "FAIL gap-2-x: setup: no SSH"),
    ("4", "the API is down", "FAIL gap-2-x: the API is down"),
])
def test_only_a_known_gap_is_excused_and_never_a_broken_setup(tmp_path: pathlib.Path, known: str, reason: str, printed: str):
    text = (CARRY / "rehearse_surprises.sh").read_text()
    body = re.search(r"(?ms)^surprise\(\) \{.*?^\}$", text).group(0)
    script = f"known_gaps='{known}'; work='{tmp_path}'\nfresh_server() {{ :; }}; passed() {{ :; }}\n"
    script += f"broken() {{ echo \"FAIL $step: {reason}\"; exit 1; }}\n{body}\nsurprise gap-2-x broken\n"
    r = subprocess.run(["bash", "-c", script], capture_output=True, text=True, timeout=30)
    assert r.stdout.strip() == printed, r.stdout + r.stderr


def test_both_languages_list_the_same_number_of_untested_items():
    en, vi = ((CARRY / f).read_text().splitlines() for f in ("untested.txt", "untested-vi.txt"))
    assert len(en) == len(vi)
    assert all(len(line) <= 74 for line in en + vi), "package.sh indents them by 6 and allows 80"
