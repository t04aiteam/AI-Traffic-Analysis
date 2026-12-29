"""site.sh and the onnxruntime-gpu wheel of a carry: installed only when needed, never at the update's cost.

A stand-in docker runs every command in a real folder, so the tests look at the files the
API would be left with, not at the commands sent.
"""

import hashlib
import io
import os
import pathlib
import shutil
import subprocess
import sys
import tarfile
import zipfile

import pytest

REPO = pathlib.Path(__file__).resolve().parents[1]
SITE_SH = REPO / "deploy" / "site" / "site.sh"
WHEEL = "onnxruntime_gpu-1.23.2-cp310-cp310-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl"
OLD = ["onnxruntime", "onnxruntime-1.20.1.dist-info"]
NEW = ["onnxruntime", "onnxruntime_gpu-1.23.2.dist-info"]

DOCKER = r"""#!/usr/bin/env bash
# docker, with one container whose files are really at their paths under $CTR
echo "$*" >> "$CTR/calls.log"
state() { cat "$CTR/state"; }
gpu_build() { grep -q CUDAExecutionProvider "$CTR/site/onnxruntime/__init__.py" 2>/dev/null; }
boot() { echo running > "$CTR/state"; if [ -n "${STUB_GPU_KILLS_API:-}" ] && gpu_build; then echo exited > "$CTR/state"; fi; }
if [ -n "${STUB_CUT_AT:-}" ] && [[ "$*" == $STUB_CUT_AT ]]; then kill -9 "$PPID"; exit 137; fi
case "$1" in
  ps) [[ "$*" == *"{{.ID}}"* ]] && echo "cid traffic"; exit 0 ;;
  start|restart) boot; exit 0 ;;
  inspect)
    case "$*" in
      *".Id"*) echo cid ;; *State.Status*) state ;; *WorkingDir*) echo "$CTR/app" ;; *Config.Image*) echo img ;;
      *PortBindings*) echo "7862 " ;; *RestartPolicy*) echo unless-stopped ;; *AutoRemove*) echo false ;;
      *Config.Env*) printf 'CUDA_VERSION=%s\n' "$CUDA_VERSION" ;;
    esac; exit 0 ;;
  cp)
    src="${2#cid:}" dst="${3#cid:}"
    if [ "$src" = - ]; then [ -d "$dst" ] && exec tar -xf - -C "$dst"; exit 1; fi
    if [ "$dst" = - ]; then exec tar -cf - -C "$(dirname "$src")" "$(basename "$src")"; fi
    exec command cp -R "$src" "$dst" ;;
  exec)
    [ "$(state)" = running ] || { echo "container is not running" >&2; exit 1; }
    shift; uid="${STUB_API_UID:-0}" path="$CTR/bin:$PATH"
    while :; do
      case "$1" in
        -i) shift ;;
        -u) uid="$2"; shift 2 ;;
        -w) cd "$2" || exit 1; shift 2 ;;
        -e) case "$2" in PATH=*) path="$CTR/sys:${2#PATH=}" ;; *) export "$2" ;; esac; shift 2 ;;
        *) break ;;
      esac
    done; shift
    [[ "$*" == *"/proc/["* ]] && { printf %s "$CTR/bin/python"; exit 0; }
    CTR_UID="$uid" PATH="$path" exec "$@" ;;
esac
exit 0
"""

PYTHON = r"""#!/usr/bin/env bash
# the container's python: real for the kit's own scripts, a stand-in for the API and pip
gpu_build() { grep -q CUDAExecutionProvider "$CTR/site/onnxruntime/__init__.py" 2>/dev/null; }
case "$*" in
  *"import fastapi, cv2"*) exit 0 ;;
  *"import main, utils.traffic_analysis"*) exit 0 ;;
  *known_code*) cat > /dev/null; echo 6ec8b18; exit 0 ;;
  *"-m pip install"*)
    [[ "$*" == *--no-index* && "$*" == *--no-deps* ]] || { echo "pip would go online"; exit 1; }
    echo "$CTR_UID" >> "$CTR/pip.log"
    [ -z "${STUB_PIP_FAILS:-}" ] || { echo "ERROR: pip said no"; exit 1; }
    while [ $# -gt 1 ]; do [ "$1" = --target ] && target="$2"; shift; done
    "$REAL_PYTHON" -m zipfile -e "$1" "$target" || exit 1
    [ -z "${STUB_PIP_PLANTS_LINK:-}" ] || /bin/ln -s /etc/hosts "$target/onnxruntime/planted"
    exit 0 ;;
  *"/health"*)
    if gpu_build && [ -z "${STUB_NO_CUDA_SESSION:-}" ]; then where='"fpo_device":"cuda:0","fpo_cpu_fallback":false'
    else where='"fpo_device":"cpu","fpo_cpu_fallback":true'; fi
    printf '{"status":"healthy","worker_pid":7,"models_resident":{},%s}' "$where"; exit 0 ;;
  "- "*)
    cat > /dev/null
    if [ -n "${STUB_GPU_READS_FAIL:-}" ] && gpu_build; then echo "  smoke problem: HTTP 500"; exit 1; fi
    if [ -n "${STUB_CARD_FULL_AFTER_ONE_READ:-}" ] && [ -f "$CTR/read" ]; then echo "  smoke problem: HTTP 503"; exit 1; fi
    : > "$CTR/read"
    echo "  smoke: HTTP 200"; exit 0 ;;
esac
exec "$REAL_PYTHON" -S "$CTR/run_script.py" "$@"
"""

RUN_SCRIPT = """
import os, platform, sys, sysconfig
script, sys.argv = sys.argv[2], ["-c", *sys.argv[3:]]
sys.path[0] = os.environ["CTR"] + "/site"
version = os.environ.get("STUB_PYTHON", "3.10.12")
platform.python_version = lambda: version
platform.python_version_tuple = lambda: tuple(version.split("."))
platform.machine = lambda: os.environ.get("STUB_MACHINE", "x86_64")
platform.libc_ver = lambda *a: ("glibc", os.environ.get("STUB_GLIBC", "2.35"))
sysconfig.get_path = lambda *a: os.environ["CTR"] + "/site"
exec(script, {"__name__": "__main__"})
"""

STAT = r"""#!/bin/sh
case "$2 $3" in "%u:%g "*/onnxruntime) [ -z "${STUB_PKG_OWNER:-}" ] || { echo "$STUB_PKG_OWNER"; exit 0; } ;; esac
/usr/bin/stat "$@" 2>/dev/null && exit 0
case "$2" in "%u:%g %a") f="%u:%g %Lp" ;; %a) f=%Lp ;; *) f="$2" ;; esac
exec /usr/bin/stat -f "$f" "$3"
"""


ID = r"""#!/bin/sh
echo "${CTR_UID:-0}"
"""

CHOWN = r"""#!/bin/sh
# chown needs root, which a test has not: note who asked for what
echo "$CTR_UID $*" >> "$CTR/chown.log"
"""

# A program the API's user put into its own venv, which is first on the container's PATH.
PLANTED = r"""#!/bin/sh
n="${0##*/}"
[ "$CTR_UID" != 0 ] || echo "$n" >> "$CTR/planted-run-as-root"
PATH=/usr/bin:/bin exec "$n" "$@"
"""


def _package(providers: str) -> str:
    """Source of a stand-in onnxruntime package.

    Args:
        providers: provider names, comma separated.

    Returns:
        The text of its __init__.py.
    """
    return f"def get_available_providers():\n    return {providers.split(',')!r}\n"


def _write_dist(site: pathlib.Path, name: str, version: str, record: str = "") -> None:
    """Add a .dist-info folder as pip leaves it.

    Args:
        site: the site-packages folder.
        name: distribution name.
        version: its version.
        record: RECORD content.
    """
    d = site / f"{name.replace('-', '_')}-{version}.dist-info"
    d.mkdir(parents=True)
    (d / "METADATA").write_text(f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n")
    (d / "RECORD").write_text(record)


class Server:
    """An API container on a server with a carry kit next to it."""

    def __init__(self, tmp: pathlib.Path, wheel_init: str = _package("CUDAExecutionProvider,CPUExecutionProvider")):
        """Lay out the container's files and the kit.

        Args:
            tmp: pytest temp dir.
            wheel_init: onnxruntime/__init__.py inside the kit's wheel.
        """
        self.ctr, self.kit, self.bin = tmp / "ctr", tmp / "kit", tmp / "bin"
        self.app, self.site = self.ctr / "app", self.ctr / "site"
        (self.app / "utils").mkdir(parents=True)
        (self.app / "main.py").write_text("old code")
        (self.app / "utils" / "a.py").write_text("old code")
        self.site.mkdir()
        (self.site / "onnxruntime").mkdir()
        (self.site / "onnxruntime" / "__init__.py").write_text(_package("CPUExecutionProvider"))
        (self.site / "onnxruntime" / "old_only.py").write_text("")
        _write_dist(self.site, "onnxruntime", "1.20.1", "onnxruntime/__init__.py,,\n")
        _write_dist(self.site, "pip", "22.3")
        (self.site / "fast_plate_ocr.py").write_text("import onnxruntime\n")
        (self.ctr / "state").write_text("running\n")
        (self.ctr / "run_script.py").write_text(RUN_SCRIPT)
        self._programs(self.ctr / "bin", python=PYTHON, stat=STAT, id=ID)
        self._programs(self.ctr / "sys", stat=STAT, chown=CHOWN)
        self._programs(self.bin, docker=DOCKER)
        self._make_kit(wheel_init)

    @staticmethod
    def _programs(folder: pathlib.Path, **programs: str) -> None:
        """Write executables.

        Args:
            folder: where.
            **programs: name and text of each.
        """
        folder.mkdir()
        for name, text in programs.items():
            (folder / name).write_text(text)
            (folder / name).chmod(0o755)

    def _make_kit(self, wheel_init: str) -> None:
        """Build a small carry kit with real checksums.

        Args:
            wheel_init: onnxruntime/__init__.py inside the wheel.
        """
        (self.kit / "wheels").mkdir(parents=True)
        for f in ("site.sh", "identify_commit.py", "gpu_package.py"):
            shutil.copy(REPO / "deploy" / "site" / f, self.kit / f)
        with zipfile.ZipFile(self.kit / "wheels" / WHEEL, "w") as z:
            z.writestr("onnxruntime/__init__.py", wheel_init)
            z.writestr("onnxruntime_gpu-1.23.2.dist-info/METADATA", "Name: onnxruntime-gpu\nVersion: 1.23.2\n")
            z.writestr("onnxruntime_gpu-1.23.2.dist-info/RECORD", "onnxruntime/__init__.py,,\n")
        (self.kit / "wheels" / "wheel.conf").write_text(
            f"WHEEL={WHEEL}\nWHEEL_BYTES=1024\nUNPACKED_KB=1\n"
            "NEEDS_PYTHON=3.10\nNEEDS_MACHINE=x86_64\nNEEDS_GLIBC=2.28\nNEEDS_CUDA=12\n"
        )
        with tarfile.open(self.kit / "code.tar", "w") as t:
            for name in ("./main.py", "./utils/a.py", "./runtime.env"):
                info = tarfile.TarInfo(name)
                info.size, info.mode = 8, 0o644
                t.addfile(info, io.BytesIO(b"new code"))
        (self.kit / "VERSION").write_text("18a96b6 2026-12-29 test\n")
        (self.kit / "CARRY").write_text("traffic-ai 6ec8b18 -> 18a96b6\n")
        (self.kit / "BASE").write_text("6ec8b18 a29522e\n")
        (self.kit / "known_code.txt").write_text("6ec8b18 main.py x\n")
        files = sorted(p for p in self.kit.rglob("*") if p.is_file())
        (self.kit / "SHA256SUMS").write_text(
            "".join(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(self.kit)}\n" for p in files)
        )

    def run(self, mode: str, **stub: str) -> str:
        """Run one kit command.

        Args:
            mode: site.sh command.
            **stub: STUB_* knobs of the stand-in container, or environment variables.

        Returns:
            What it printed or logged.
        """
        env = {
            **os.environ, "PATH": f"{self.bin}:{os.environ['PATH']}", "CTR": str(self.ctr),
            "REAL_PYTHON": sys.executable, "CUDA_VERSION": "12.6.0", "SITE_ME": "bash kit/run.sh",
            "SITE_HEALTH_WAIT": "4", **stub,
        }
        env.pop("SITE_DETACHED", None)
        if mode in ("apply", "rollback"):
            env["SITE_DETACHED"] = "1"
        before = set(self.kit.glob("logs/*.log"))
        r = subprocess.run(
            ["bash", str(self.kit / "site.sh"), mode], env=env, capture_output=True, text=True,
            timeout=120, stdin=subprocess.DEVNULL, start_new_session=True,
        )
        self.rc = r.returncode
        new = sorted(set(self.kit.glob("logs/*.log")) - before)
        return r.stdout + r.stderr + "".join(p.read_text() for p in new if p.name.startswith(mode))

    def plant_programs(self) -> None:
        """Let the API's user shadow the programs the kit's root steps use."""
        for name in ("sh", "env", "rm", "mv", "mkdir", "chmod", "find", "cp"):
            (self.ctr / "bin" / name).write_text(PLANTED)
            (self.ctr / "bin" / name).chmod(0o755)

    def log(self, name: str) -> list:
        """Lines a stand-in program wrote.

        Args:
            name: log file in the container.

        Returns:
            Its lines, none when it was never written.
        """
        path = self.ctr / name
        return path.read_text().splitlines() if path.exists() else []

    def packages(self) -> list:
        """The onnxruntime files the API now has.

        Returns:
            Names in site-packages, sorted; leftovers of a half-done install show up too.
        """
        known = ("pip", "fast_plate_ocr", "__pycache__")
        return sorted(p.name for p in self.site.iterdir() if not p.name.startswith(known))

    def code(self) -> str:
        """The code the API now has.

        Returns:
            Content of main.py.
        """
        return (self.app / "main.py").read_text()

    def is_old_package(self) -> bool:
        """Whether the original package is back, whole and alone.

        Returns:
            True when it is.
        """
        folder = self.site / "onnxruntime"
        return (
            self.packages() == OLD
            and "CUDA" not in (folder / "__init__.py").read_text()
            and (folder / "old_only.py").exists()
        )

    def snapshot(self) -> dict:
        """Every file of site-packages.

        Returns:
            Path to (content, mtime).
        """
        return {
            str(p): (p.read_bytes(), p.stat().st_mtime_ns)
            for p in self.site.rglob("*") if p.is_file() and "__pycache__" not in p.parts
        }


def test_a_missing_gpu_package_is_installed_after_the_code(tmp_path: pathlib.Path):
    """No CUDA support and the wheel fits: code and package are new, and the log says where FPO runs.

    Args:
        tmp_path: pytest temp dir.
    """
    s = Server(tmp_path)
    out = s.run("apply")
    assert s.rc == 0 and ">>> DONE: traffic-ai 6ec8b18 -> 18a96b6" in out, out
    assert s.code() == "new code" and s.packages() == NEW, (s.packages(), out)
    assert not (s.site / "onnxruntime" / "old_only.py").exists()
    assert "fpo_device=cuda:0 fpo_cpu_fallback=false" in out, out
    assert out.index("test image read OK") < out.index("installing the GPU package"), out


def test_existing_cuda_support_is_left_alone(tmp_path: pathlib.Path):
    """The image already has a CUDA build: not one file of it changes, the code is updated.

    Args:
        tmp_path: pytest temp dir.
    """
    s = Server(tmp_path)
    (s.site / "onnxruntime" / "__init__.py").write_text(_package("CUDAExecutionProvider"))
    before = s.snapshot()
    out = s.run("apply")
    assert s.rc == 0 and s.code() == "new code", out
    assert s.snapshot() == before
    assert "already has CUDA support" in out, out
    assert "fpo_device=cuda:0" in out, out


@pytest.mark.parametrize(
    ("stub", "reason"),
    [
        ({"STUB_PYTHON": "3.13.1"}, "the wheel is for Python 3.10, the API runs on Python 3.13.1"),
        ({"STUB_MACHINE": "aarch64"}, "the wheel is for x86_64"),
        ({"STUB_GLIBC": "2.27"}, "the wheel needs glibc 2.28 or newer, the API has 2.27"),
        ({"CUDA_VERSION": ""}, "this image names no CUDA version"),
        ({"CUDA_VERSION": "11.8.0"}, "this one has CUDA 11.8.0"),
    ],
)
def test_a_wheel_that_does_not_fit_is_skipped_with_its_reason(tmp_path: pathlib.Path, stub: dict, reason: str):
    """Wrong Python, CPU, glibc or CUDA: the package stays, the code is updated, the log says why.

    Args:
        tmp_path: pytest temp dir.
        stub: what the container looks like.
        reason: expected reason.
    """
    s = Server(tmp_path)
    before = s.snapshot()
    out = s.run("apply", **stub)
    assert s.rc == 0 and ">>> DONE" in out and s.code() == "new code", out
    assert reason in out, out
    assert s.snapshot() == before
    assert "fpo_device=cpu fpo_cpu_fallback=true" in out, out


def test_without_pip_the_wheel_is_skipped(tmp_path: pathlib.Path):
    """An environment made by uv has no pip: say so, leave the package, update the code.

    Args:
        tmp_path: pytest temp dir.
    """
    s = Server(tmp_path)
    shutil.rmtree(s.site / "pip-22.3.dist-info")
    out = s.run("apply")
    assert s.rc == 0 and s.code() == "new code" and s.is_old_package(), out
    assert "the API's python has no pip" in out, out


@pytest.mark.parametrize(
    ("stub", "wheel_init", "reason"),
    [
        ({"STUB_PIP_FAILS": "1"}, None, "pip could not install the wheel"),
        ({}, "raise ImportError('libcudnn.so.9: cannot open')\n", "the installed wheel does not import"),
        ({}, _package("CPUExecutionProvider"), "the installed wheel does not import"),
        ({"STUB_GPU_KILLS_API": "1"}, None, "the API did not become healthy with it"),
        ({"STUB_GPU_READS_FAIL": "1"}, None, "the test image was not read with it"),
        ({"STUB_NO_CUDA_SESSION": "1"}, None, "fast-plate-ocr stayed on the CPU with it"),
    ],
)
def test_a_gpu_package_that_fails_is_undone_and_the_code_update_stays(
    tmp_path: pathlib.Path, stub: dict, wheel_init: str | None, reason: str
):
    """Install, import, health, read or CUDA session fails: old package back, new code kept, DONE.

    Args:
        tmp_path: pytest temp dir.
        stub: what goes wrong.
        wheel_init: content of the wheel's package, None for a working one.
        reason: expected reason.
    """
    s = Server(tmp_path, wheel_init) if wheel_init else Server(tmp_path)
    out = s.run("apply", **stub)
    assert s.rc == 0 and ">>> DONE: traffic-ai 6ec8b18 -> 18a96b6" in out, out
    assert ">>> GPU PACKAGE NOT INSTALLED" in out and reason in out, out
    assert s.code() == "new code" and s.is_old_package(), (s.packages(), out)
    assert not list(s.kit.glob("backups/*/IN_PROGRESS"))
    assert "fpo_device=cpu fpo_cpu_fallback=true" in out, out


def test_a_full_card_during_the_package_step_does_not_undo_the_code_update(tmp_path: pathlib.Path):
    """Reads answer 503 from the package step on, with the old package too: the tested code stays.

    Args:
        tmp_path: pytest temp dir.
    """
    s = Server(tmp_path)
    out = s.run("apply", STUB_CARD_FULL_AFTER_ONE_READ="1")
    assert s.rc == 0 and ">>> DONE: traffic-ai 6ec8b18 -> 18a96b6" in out and "ROLLED BACK" not in out, out
    assert s.code() == "new code" and s.is_old_package(), (s.packages(), out)


def test_rollback_puts_back_the_old_code_and_the_old_package(tmp_path: pathlib.Path):
    """Rollback undoes both; running it twice ends the same way.

    Args:
        tmp_path: pytest temp dir.
    """
    s = Server(tmp_path)
    s.run("apply")
    assert s.packages() == NEW
    for _ in range(2):
        out = s.run("rollback")
        assert s.rc == 0 and "old code is back and healthy" in out, out
        assert s.code() == "old code" and s.is_old_package(), s.packages()


def test_rollback_of_a_stopped_container_restores_both(tmp_path: pathlib.Path):
    """The API died later with the new package: rollback works on the stopped container.

    Args:
        tmp_path: pytest temp dir.
    """
    s = Server(tmp_path)
    s.run("apply")
    (s.ctr / "state").write_text("exited\n")
    out = s.run("rollback", STUB_GPU_KILLS_API="1")
    assert s.rc == 0 and s.code() == "old code" and s.is_old_package(), (s.packages(), out)


@pytest.mark.parametrize(
    "cut_at",
    ["*-m pip install*", "cp cid:*/site/onnxruntime -", "*rm -rf*/pkg/*", "restart cid"],
    ids=["during pip", "during the package backup", "at the swap", "at the restart"],
)
@pytest.mark.parametrize("stopped", [False, True], ids=["running", "container stopped"])
def test_an_apply_cut_off_in_the_package_step_is_resumed(tmp_path: pathlib.Path, cut_at: str, stopped: bool):
    """Killed anywhere in the package step: the next apply restores both, then finishes both.

    Args:
        tmp_path: pytest temp dir.
        cut_at: the docker call at which site.sh is killed.
        stopped: the container is down as well (a reboot).
    """
    s = Server(tmp_path)
    if cut_at.startswith("restart"):
        s.run("apply", STUB_PIP_FAILS="1")
        assert s.code() == "new code"
    s.run("apply", STUB_CUT_AT=cut_at)
    assert s.rc < 0 or s.rc == 137, s.rc
    assert list(s.kit.glob("backups/*/IN_PROGRESS"))
    if stopped:
        (s.ctr / "state").write_text("exited\n")
    out = s.run("apply")
    assert s.rc == 0 and "restoring the code it backed up first" in out, out
    assert ">>> DONE: traffic-ai 6ec8b18 -> 18a96b6" in out, out
    assert s.code() == "new code" and s.packages() == NEW, (s.packages(), out)
    s.run("rollback")
    assert s.code() == "old code" and s.is_old_package(), s.packages()


def test_rollback_after_a_cut_off_package_step_restores_both(tmp_path: pathlib.Path):
    """Killed at the swap, then rollback instead of apply.

    Args:
        tmp_path: pytest temp dir.
    """
    s = Server(tmp_path)
    s.run("apply", STUB_CUT_AT="*rm -rf*/pkg/*")
    out = s.run("rollback")
    assert s.rc == 0 and s.code() == "old code" and s.is_old_package(), (s.packages(), out)


def test_a_second_apply_adds_the_package_the_first_one_could_not(tmp_path: pathlib.Path):
    """Code installed, package not: apply adds only the package; rollback still undoes both.

    Args:
        tmp_path: pytest temp dir.
    """
    s = Server(tmp_path)
    s.run("apply", STUB_PIP_FAILS="1")
    assert s.code() == "new code" and s.is_old_package()
    out = s.run("apply")
    assert s.rc == 0 and ">>> DONE: traffic-ai 6ec8b18 -> 18a96b6" in out, out
    assert "installing and restarting the API" not in out, out
    assert s.packages() == NEW and len(list(s.kit.glob("backups/*"))) == 1
    out = s.run("apply")
    assert ">>> ALREADY INSTALLED" in out and "fpo_device=cuda:0" in out, out
    s.run("rollback")
    assert s.code() == "old code" and s.is_old_package(), s.packages()


def test_a_fresh_kit_folder_can_add_only_the_package(tmp_path: pathlib.Path):
    """Code installed from another copy of the kit: this copy backs up what runs now, then adds the package.

    Args:
        tmp_path: pytest temp dir.
    """
    s = Server(tmp_path)
    s.run("apply", STUB_PIP_FAILS="1")
    shutil.rmtree(s.kit / "backups")
    out = s.run("apply")
    assert s.rc == 0 and s.packages() == NEW, out
    out = s.run("rollback")
    assert s.rc == 0 and s.code() == "new code" and s.is_old_package(), out


def test_a_tampered_wheel_is_refused_before_any_change(tmp_path: pathlib.Path):
    """One changed byte in the wheel: damaged kit, nothing touched.

    Args:
        tmp_path: pytest temp dir.
    """
    s = Server(tmp_path)
    before = s.snapshot()
    with open(s.kit / "wheels" / WHEEL, "ab") as f:
        f.write(b"x")
    out = s.run("apply")
    assert s.rc != 0 and "kit files are damaged" in out and "Nothing was changed" in out, out
    assert s.code() == "old code" and s.snapshot() == before


def test_check_says_what_apply_would_do_and_writes_nothing(tmp_path: pathlib.Path):
    """check names Python, the ONNX Runtime installed, its CUDA support, FPO and the plan for the wheel.

    Args:
        tmp_path: pytest temp dir.
    """
    s = Server(tmp_path)
    before = s.snapshot()
    out = s.run("check")
    assert s.rc == 0, out
    for fact in ("Python 3.10.12", "glibc 2.35", "CUDA 12.6.0", "onnxruntime 1.20.1", "CUDA support: no",
                 "fast-plate-ocr imports", f"apply installs {WHEEL}"):
        assert fact in out, (fact, out)
    assert s.snapshot() == before
    calls = (s.ctr / "calls.log").read_text()
    assert "exec -u 0" not in calls and "\ncp " not in calls, calls


def test_check_after_a_failed_try_does_not_recommend_the_same_again(tmp_path: pathlib.Path):
    """The package was tried and undone: check names the reason and offers, not recommends, a retry.

    Args:
        tmp_path: pytest temp dir.
    """
    s = Server(tmp_path)
    s.run("apply", STUB_GPU_READS_FAIL="1")
    out = s.run("check")
    assert "the test image was not read with it" in out, out
    recommended = next(line for line in out.splitlines() if "<- recommended" in line)
    assert "Do nothing" in recommended and "Install the GPU package" in out, out
    (s.kit / "gpu-package.failed").unlink()
    out = s.run("check")
    recommended = next(line for line in out.splitlines() if "<- recommended" in line)
    assert "Install the GPU package" in recommended, out


@pytest.mark.parametrize(
    ("package", "words"),
    [(None, "fast-plate-ocr is not installed"), ("raise ImportError('no libGL')\n", "ImportError: no libGL")],
    ids=["missing", "broken"],
)
def test_without_fast_plate_ocr_nothing_is_changed(tmp_path: pathlib.Path, package: str | None, words: str):
    """No plate can be read without it, so the update's own test would fail: stop before touching anything.

    Args:
        tmp_path: pytest temp dir.
        package: content of the module, None when absent.
        words: expected explanation.
    """
    s = Server(tmp_path)
    (s.site / "fast_plate_ocr.py").unlink()
    if package:
        (s.site / "fast_plate_ocr.py").write_text(package)
    out = s.run("check")
    assert words in out and "NO OPTION I CAN RECOMMEND" in out, out
    out = s.run("apply")
    assert s.rc != 0 and words in out and "Nothing was changed" in out, out
    assert s.code() == "old code" and s.is_old_package()
    assert not list(s.kit.glob("backups/*"))


def test_too_little_disk_for_the_package_backup_skips_only_the_package(tmp_path: pathlib.Path):
    """Room for the code backup but not for the old package too: code updated, package left.

    Args:
        tmp_path: pytest temp dir.
    """
    s = Server(tmp_path)
    s._programs(s.bin / "disk", df="#!/bin/sh\necho h\necho '/dev/x 100000 1 20600 1% /'\n",
                du="#!/bin/sh\ncase \"$*\" in *onnxruntime*) echo '50000 x' ;; *) echo '100 x' ;; esac\n")
    out = s.run("apply", PATH=f"{s.bin / 'disk'}:{s.bin}:{os.environ['PATH']}")
    assert s.rc == 0 and s.code() == "new code" and s.is_old_package(), out
    assert "not enough disk space for the GPU package" in out, out


def test_a_plain_program_install_is_only_reported(tmp_path: pathlib.Path):
    """The API is not in Docker: the kit says what it found and never plans a package change.

    Args:
        tmp_path: pytest temp dir.
    """
    s = Server(tmp_path)
    src = SITE_SH.read_text()
    start = src.index("GPU_PKG=none")
    functions = src[start : src.index("# end of gpu_package_report")]
    script = (
        f"KIT={s.kit}; APPDIR={s.app}; PY={s.ctr}/bin/python; INSTALL_KIND=native\n"
        "say() { echo \"$*\"; }; ok() { say \"$@\"; }; bad() { say \"$@\"; }\n"
        "inapp() { (cd \"$APPDIR\" && \"$@\"); }\n" + functions + "\ngpu_package_report; echo \"plan=$GPU_PKG\"\n"
    )
    env = {**os.environ, "CTR": str(s.ctr), "REAL_PYTHON": sys.executable, "CUDA_VERSION": "12.6.0"}
    out = subprocess.run(["bash", "-c", script], env=env, capture_output=True, text=True).stdout
    assert "onnxruntime 1.20.1" in out and "plan=skip" in out and "never changes the Python packages" in out, out


def test_pip_runs_as_the_api_user_never_as_root(tmp_path: pathlib.Path):
    """A non-root API: pip runs as that user, in a folder root hands to it; the files end up the old owner's.

    Args:
        tmp_path: pytest temp dir.
    """
    s = Server(tmp_path)
    out = s.run("apply", STUB_API_UID="1000", STUB_PKG_OWNER="0:0")
    assert s.rc == 0 and s.packages() == NEW and ">>> DONE" in out, out
    assert s.log("pip.log") == ["1000"]
    chowns = s.log("chown.log")
    assert any(c.startswith("0 1000:1000 ") and "/pkg" in c for c in chowns), chowns
    assert any(c.startswith("0 -R 0:0 ") and "pkg/onnxruntime" in c for c in chowns), chowns


def test_a_root_api_still_gets_the_package_and_keeps_its_owner(tmp_path: pathlib.Path):
    """The API runs as root and the old package belongs to another user: so does the new one.

    Args:
        tmp_path: pytest temp dir.
    """
    s = Server(tmp_path)
    out = s.run("apply", STUB_API_UID="0", STUB_PKG_OWNER="33:33")
    assert s.rc == 0 and s.packages() == NEW and "GPU package installed" in out, out
    assert s.log("pip.log") == ["0"]
    assert any(c.startswith("0 -R 33:33 ") for c in s.log("chown.log")), s.log("chown.log")


def test_root_steps_never_run_a_program_the_api_user_can_write(tmp_path: pathlib.Path):
    """The venv's bin is first on the container's PATH: apply and rollback run none of it as root.

    Args:
        tmp_path: pytest temp dir.
    """
    s = Server(tmp_path)
    s.plant_programs()
    out = s.run("apply", STUB_API_UID="1000")
    assert s.rc == 0 and s.packages() == NEW, out
    out = s.run("rollback", STUB_API_UID="1000")
    assert s.rc == 0 and s.is_old_package(), out
    assert s.log("planted-run-as-root") == []


def test_a_link_in_what_pip_left_is_never_moved_into_place(tmp_path: pathlib.Path):
    """The staging folder is the API user's to write, so a link in it stops the swap.

    Args:
        tmp_path: pytest temp dir.
    """
    s = Server(tmp_path)
    out = s.run("apply", STUB_API_UID="1000", STUB_PIP_PLANTS_LINK="1")
    assert s.rc == 0 and ">>> GPU PACKAGE NOT INSTALLED: could not put the new package in place" in out, out
    assert s.code() == "new code" and s.is_old_package(), (s.packages(), out)
