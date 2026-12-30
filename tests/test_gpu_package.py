"""site.sh and the onnxruntime-gpu package of a carry: installed only when needed, never at the update's cost.

A stand-in docker runs every command in a real folder, so the tests look at the files the
API would be left with, not at the commands sent. The container's root folder is $CTR/root.
"""

import hashlib
import io
import os
import pathlib
import shutil
import subprocess
import sys
import tarfile

import pytest

REPO = pathlib.Path(__file__).resolve().parents[1]
SITE_SH = REPO / "deploy" / "site" / "site.sh"
WHEEL = "onnxruntime_gpu-1.23.2-cp310-cp310-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl"
PACKAGE = "onnxruntime_gpu-1.23.2-cp310-linux_x86_64.tar.gz"
SIDE = ".traffic-ai-onnx"
OLD = ["onnxruntime", "onnxruntime-1.20.1.dist-info"]
NEW = ["onnxruntime", "onnxruntime_gpu-1.23.2.dist-info"]

DOCKER = r"""#!/usr/bin/env bash
# docker, with one container whose files are really at their paths under $CTR
echo "$*" >> "$CTR/calls.log"
state() { cat "$CTR/state"; }
gpu_build() { grep -q CUDAExecutionProvider "$CTR/site-packages/onnxruntime/__init__.py" 2>/dev/null; }
args=(); for a in "$@"; do args+=("${a//\/.traffic-ai-onnx/$CTR/root/.traffic-ai-onnx}"); done; set -- "${args[@]}"
boot() { echo running > "$CTR/state"; if [ -n "${STUB_GPU_KILLS_API:-}" ] && gpu_build; then echo exited > "$CTR/state"; fi; }
if [ -n "${STUB_CUT_AT:-}" ] && [[ "$*" == $STUB_CUT_AT ]]; then kill -9 0; fi  # site.sh and all it runs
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
    if [ "$src" = - ]; then
      case "$dst" in "$CTR/root/"*) [ -z "${STUB_COPY_FAILS:-}" ] || { echo "no space left on device" >&2; exit 1; } ;; esac
      [ -d "$dst" ] && exec tar -xf - -C "$dst"; exit 1
    fi
    if [ "$dst" = - ]; then exec tar -cf - -C "$(dirname "$src")" "$(basename "$src")"; fi
    command cp -R "$src" "$dst"; exit ;;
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
    export CTR_UID="$uid" PATH="$path"
    if [ -n "${STUB_SWAP_SITE:-}" ] && [ ! -e "$CTR/swapped" ] && [[ "$*" == *"mv -"*"$CTR/root/"* ]]; then
      # The API's user owns the folder above site-packages and swaps it for a link, just before root moves files in.
      /bin/mv "$CTR/site-packages" "$CTR/swapped"; /bin/ln -s "$CTR/elsewhere" "$CTR/site-packages"
      "$@"; rc=$?
      /bin/rm "$CTR/site-packages"; /bin/mv "$CTR/swapped" "$CTR/site-packages"; : > "$CTR/swapped"; exit $rc
    fi
    exec "$@" ;;
esac
exit 0
"""

PYTHON = r"""#!/usr/bin/env bash
# the container's python: real for the kit's own scripts, a stand-in for the API; it has no pip
echo "$CTR_UID" >> "$CTR/python.log"
gpu_build() { grep -q CUDAExecutionProvider "$CTR/site-packages/onnxruntime/__init__.py" 2>/dev/null; }
case "$*" in
  *"import fastapi, cv2"*) exit 0 ;;
  *"import main, utils.traffic_analysis"*) exit 0 ;;
  *known_code*) cat > /dev/null; echo 6ec8b18; exit 0 ;;
  *"-m pip"*) echo "$CTR_UID" >> "$CTR/pip.log"; echo "No module named pip"; exit 1 ;;
  *"import onnxruntime, fast_plate_ocr"*) stat -c "%u:%g %a" "$CTR/root/.traffic-ai-onnx" | cut -d" " -f2 >> "$CTR/trial.log" ;;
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
sys.path[0] = os.environ["CTR"] + "/site-packages"
version = os.environ.get("STUB_PYTHON", "3.10.12")
platform.python_version = lambda: version
platform.python_version_tuple = lambda: tuple(version.split("."))
platform.machine = lambda: os.environ.get("STUB_MACHINE", "x86_64")
platform.libc_ver = lambda *a: ("glibc", os.environ.get("STUB_GLIBC", "2.35"))
sysconfig.get_path = lambda *a: os.environ["CTR"] + "/site-packages"
exec(script, {"__name__": "__main__"})
"""

STAT = r"""#!/bin/sh
case "$2 $3" in
  "%d "*/.traffic-ai-onnx) [ -z "${STUB_OTHER_DISK:-}" ] || { echo 4242; exit 0; } ;;
  "%u:%g %a /") echo "${STUB_ROOT_FOLDER:-0:0 755}"; exit 0 ;;
  "%u:%g "*/onnxruntime) [ -z "${STUB_PKG_OWNER:-}" ] || { echo "$STUB_PKG_OWNER"; exit 0; } ;; esac
/usr/bin/stat "$@" 2>/dev/null && exit 0
case "$2" in "%u:%g %a") f="%u:%g %Lp" ;; %a) f=%Lp ;; *) f="$2" ;; esac
exec /usr/bin/stat -f "$f" "$3"
"""


ID = r"""#!/bin/sh
echo "${CTR_UID:-0}"
"""

CHOWN = r"""#!/bin/sh
# chown needs root, which a test has not: note who asked for what
echo "$CTR_UID $* side=$(stat -c "%u:%g %a" "$CTR/root/.traffic-ai-onnx" 2>/dev/null | cut -d" " -f2)" >> "$CTR/chown.log"
"""

MV = r"""#!/bin/sh
# GNU `mv -T from to`: a plain rename, which neither follows a link at `to` nor moves into a folder there
[ "$1" = -T ] || exec /bin/mv "$@"
if [ -n "${STUB_PLANT_LINK:-}" ] && [ ! -e "$CTR/planted" ]; then : > "$CTR/planted"; /bin/ln -s "$CTR/elsewhere" "$3"; fi
exec perl -e 'rename($ARGV[0], $ARGV[1]) or die "mv: $!\n"' "$2" "$3"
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

    def __init__(self, tmp: pathlib.Path, new_init: str = _package("CUDAExecutionProvider,CPUExecutionProvider")):
        """Lay out the container's files and the kit.

        Args:
            tmp: pytest temp dir.
            new_init: onnxruntime/__init__.py inside the kit's package.
        """
        tmp = pathlib.Path(os.path.realpath(tmp))
        self.ctr, self.kit, self.bin = tmp / "ctr", tmp / "kit", tmp / "bin"
        self.app, self.site = self.ctr / "app", self.ctr / "site-packages"
        self.root, self.elsewhere = self.ctr / "root", self.ctr / "elsewhere"
        (self.app / "utils").mkdir(parents=True)
        (self.app / "main.py").write_text("old code")
        (self.app / "utils" / "a.py").write_text("old code")
        for folder in (self.site, self.root, self.elsewhere):
            folder.mkdir()
        (self.site / "onnxruntime").mkdir()
        (self.site / "onnxruntime" / "__init__.py").write_text(_package("CPUExecutionProvider"))
        (self.site / "onnxruntime" / "old_only.py").write_text("")
        _write_dist(self.site, "onnxruntime", "1.20.1", "onnxruntime/__init__.py,,\n")
        (self.site / "fast_plate_ocr.py").write_text("import onnxruntime\n")
        (self.ctr / "state").write_text("running\n")
        (self.ctr / "run_script.py").write_text(RUN_SCRIPT)
        self._programs(self.ctr / "bin", python=PYTHON, stat=STAT, id=ID)
        self._programs(self.ctr / "sys", stat=STAT, chown=CHOWN, mv=MV)
        self._programs(self.bin, docker=DOCKER)
        self._make_kit(new_init)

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

    def _make_kit(self, new_init: str) -> None:
        """Build a small carry kit with real checksums.

        Args:
            new_init: onnxruntime/__init__.py inside the package.
        """
        (self.kit / "wheels").mkdir(parents=True)
        for f in ("site.sh", "identify_commit.py", "gpu_package.py", "gpu_trial.py", "gpu_swap.py"):
            shutil.copy(REPO / "deploy" / "site" / f, self.kit / f)
        with tarfile.open(self.kit / "wheels" / PACKAGE, "w:gz") as t:
            for name, text in {
                "onnxruntime/__init__.py": new_init,
                "onnxruntime_gpu-1.23.2.dist-info/METADATA": "Name: onnxruntime-gpu\nVersion: 1.23.2\n",
                "onnxruntime_gpu-1.23.2.dist-info/RECORD": "onnxruntime/__init__.py,,\n",
            }.items():
                info = tarfile.TarInfo(name)
                info.size, info.mode = len(text), 0o644
                t.addfile(info, io.BytesIO(text.encode()))
        (self.kit / "wheels" / "cp310-cu12.conf").write_text(
            f"WHEEL={WHEEL}\nPACKAGE={PACKAGE}\nUNPACKED_KB=1\n"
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
        before = {p: p.read_text() for p in self.kit.glob("logs/*.log")}
        r = subprocess.run(
            ["bash", str(self.kit / "site.sh"), mode], env=env, capture_output=True, text=True,
            timeout=120, stdin=subprocess.DEVNULL, start_new_session=True,
        )
        self.rc = r.returncode
        logs = sorted(self.kit.glob(f"logs/{mode}*.log"))  # two runs in one second share a file
        return r.stdout + r.stderr + "".join(p.read_text().removeprefix(before.get(p, "")) for p in logs)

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
            Names in site-packages, sorted; a side folder left behind shows up too.
        """
        known = ("fast_plate_ocr", "__pycache__")
        left = [p.name for p in self.root.iterdir()]
        return sorted(p.name for p in self.site.iterdir() if not p.name.startswith(known)) + left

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
    assert ">>> GPU PACKAGE INSTALLED: the plate reader runs on the GPU (fpo_device=cuda:0 fpo_cpu_fallback=false)" in out, out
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
        ({"STUB_PYTHON": "3.13.1"}, "needs Python 3.10, and the API runs on Python 3.13.1"),
        ({"STUB_MACHINE": "aarch64"}, "needs processor x86_64, and this server is aarch64"),
        ({"STUB_GLIBC": "2.27"}, "needs glibc 2.28, and the API has 2.27"),
        ({"CUDA_VERSION": ""}, "this image names no CUDA version"),
        ({"CUDA_VERSION": "11.8.0"}, "this image has CUDA 11.8.0"),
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
    assert ">>> GPU PACKAGE NOT INSTALLED: " in out and "GPU PACKAGE INSTALLED" not in out, out
    assert s.snapshot() == before
    assert "fpo_device=cpu fpo_cpu_fallback=true" in out, out


@pytest.mark.parametrize(
    ("stub", "new_init", "reason"),
    [
        ({"STUB_COPY_FAILS": "1"}, None, "could not copy the package into the container"),
        ({"STUB_ROOT_FOLDER": "0:0 777"}, None, "the container has no folder that only root can write"),
        ({"STUB_ROOT_FOLDER": "1000:0 755"}, None, "the container has no folder that only root can write"),
        ({"STUB_OTHER_DISK": "1"}, None, "package folder is a link or on a disk of its own"),
        ({}, "raise ImportError('libcudnn.so.9: cannot open')\n", "the new package does not import"),
        ({}, _package("CPUExecutionProvider"), "the new package does not import"),
        ({"STUB_GPU_KILLS_API": "1"}, None, "the API did not become healthy with it"),
        ({"STUB_GPU_READS_FAIL": "1"}, None, "the test image was not read with it"),
        ({"STUB_NO_CUDA_SESSION": "1"}, None, "fast-plate-ocr stayed on the CPU with it"),
    ],
)
def test_a_gpu_package_that_fails_is_undone_and_the_code_update_stays(
    tmp_path: pathlib.Path, stub: dict, new_init: str | None, reason: str
):
    """Install, import, health, read or CUDA session fails: old package back, new code kept, DONE.

    Args:
        tmp_path: pytest temp dir.
        stub: what goes wrong.
        new_init: content of the new package, None for a working one.
        reason: expected reason.
    """
    s = Server(tmp_path, new_init) if new_init else Server(tmp_path)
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
    ["cp - cid:*/.traffic-ai-onnx", "*import onnxruntime, fast_plate_ocr*", "cp cid:*/site-packages/onnxruntime -", "*mv -T*",
     "restart cid"],
    ids=["during the copy", "during the trial import", "during the package backup", "at the swap", "at the restart"],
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
        s.run("apply", STUB_COPY_FAILS="1")
        assert s.code() == "new code"
    s.run("apply", STUB_CUT_AT=cut_at)
    assert s.rc < 0, s.rc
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
    s.run("apply", STUB_CUT_AT="*mv -T*")
    out = s.run("rollback")
    assert s.rc == 0 and s.code() == "old code" and s.is_old_package(), (s.packages(), out)


def test_a_second_apply_adds_the_package_the_first_one_could_not(tmp_path: pathlib.Path):
    """Code installed, package not: apply adds only the package; rollback still undoes both.

    Args:
        tmp_path: pytest temp dir.
    """
    s = Server(tmp_path)
    s.run("apply", STUB_COPY_FAILS="1")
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
    s.run("apply", STUB_COPY_FAILS="1")
    shutil.rmtree(s.kit / "backups")
    out = s.run("apply")
    assert s.rc == 0 and s.packages() == NEW, out
    out = s.run("rollback")
    assert s.rc == 0 and s.code() == "new code" and s.is_old_package(), out


def test_a_tampered_package_is_refused_before_any_change(tmp_path: pathlib.Path):
    """One changed byte in the package: damaged kit, nothing touched.

    Args:
        tmp_path: pytest temp dir.
    """
    s = Server(tmp_path)
    before = s.snapshot()
    with open(s.kit / "wheels" / PACKAGE, "ab") as f:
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


KIT_PACKAGES = ["cu12=3.12,x86_64,2.28,12", "cu13=3.12,x86_64,2.28,13"]


def _look(s: Server, *packages: str, python: str = "3.12.3") -> dict:
    """Run gpu_package.py in the stand-in environment.

    Args:
        s: the server; its site-packages is what is looked at.
        *packages: the kit's packages, both by default.
        python: version the environment claims.

    Returns:
        The facts it printed.
    """
    r = subprocess.run(
        [str(s.ctr / "bin" / "python"), "-c", (REPO / "deploy/site/gpu_package.py").read_text(), *(packages or KIT_PACKAGES)],
        env={**os.environ, "CTR": str(s.ctr), "REAL_PYTHON": sys.executable, "STUB_PYTHON": python, "CUDA_VERSION": ""},
        capture_output=True, text=True,
    )
    assert r.returncode == 0, r.stderr
    return dict(line.split("=", 1) for line in r.stdout.splitlines() if "=" in line)


def _torch(s: Server, cuda: str | None) -> None:
    """Add a stand-in torch that ONNX Runtime needs to be imported first.

    Args:
        s: the server.
        cuda: the CUDA version torch is built for.
    """
    (s.site / "torch.py").write_text(
        f"__version__ = '2.12.0'\nclass version:\n    cuda = {cuda!r}\nimport builtins\nbuiltins.TORCH_IS_IN = True\n"
    )


@pytest.mark.parametrize(
    ("cuda", "wheel", "conf", "why"),
    [
        ("13.0", "install", "cu13", "no CUDA support, and the package fits"),
        ("12.8", "install", "cu12", "no CUDA support, and the package fits"),
        ("11.8", "skip", "", "needs CUDA 12 or 13, and torch here is built for CUDA 11.8"),
        (None, "skip", "", "needs CUDA 12 or 13, and torch here is built without CUDA"),
    ],
)
def test_the_package_is_the_one_for_torchs_cuda(tmp_path: pathlib.Path, cuda: str | None, wheel: str, conf: str, why: str):
    """The kit carries one package per CUDA major version and never guesses.

    Args:
        tmp_path: pytest temp dir.
        cuda: the CUDA torch is built for.
        wheel: expected verdict.
        conf: expected package.
        why: words of the reason.
    """
    s = Server(tmp_path)
    _torch(s, cuda)
    facts = _look(s)
    assert (facts["wheel"], facts["conf"]) == (wheel, conf) and why in facts["why"], facts


def test_torch_that_does_not_import_is_the_reason(tmp_path: pathlib.Path):
    """A broken torch means nothing here can be tried.

    Args:
        tmp_path: pytest temp dir.
    """
    s = Server(tmp_path)
    (s.site / "torch.py").write_text("raise OSError('libcublas.so.13 not found')\n")
    facts = _look(s)
    assert facts["wheel"] == "skip" and "libcublas.so.13 not found" in facts["why"], facts


def test_a_package_that_needs_torch_loaded_first_counts_as_working(tmp_path: pathlib.Path):
    """ONNX Runtime 1.27 finds the CUDA libraries only after torch: it must not be offered again once installed.

    Args:
        tmp_path: pytest temp dir.
    """
    s = Server(tmp_path)
    _torch(s, "13.0")
    (s.site / "onnxruntime" / "__init__.py").write_text(
        "import builtins\nif not hasattr(builtins, 'TORCH_IS_IN'): raise ImportError('libcudart.so.13')\n"
        + _package("CUDAExecutionProvider,CPUExecutionProvider")
    )
    assert _look(s)["wheel"] == "present"


def test_two_packages_in_one_folder_are_named_and_replaced_together(tmp_path: pathlib.Path):
    """c09's state: the CPU package installed over the GPU one.

    Args:
        tmp_path: pytest temp dir.
    """
    s = Server(tmp_path)
    _torch(s, "13.0")
    _write_dist(s.site, "onnxruntime-gpu", "1.26.0", "onnxruntime/__init__.py,,\n")
    facts = _look(s)
    assert facts["conflict"] == "yes" and facts["wheel"] == "install", facts
    assert facts["onnxruntime"] == "onnxruntime 1.20.1, onnxruntime-gpu 1.26.0"
    assert facts["entries"].split() == ["onnxruntime", "onnxruntime-1.20.1.dist-info", "onnxruntime_gpu-1.26.0.dist-info"]
    assert "two ONNX Runtime packages share one folder" in facts["why"], facts


@pytest.mark.parametrize("owner", ["0:0", "1000:1000"], ids=["cannot write its venv", "owns its venv"])
def test_a_plain_user_api_gets_the_package_without_pip_and_without_python_as_root(tmp_path: pathlib.Path, owner: str):
    """apply and rollback run python only as the API's user and never pip; the files get the old owner.

    Args:
        tmp_path: pytest temp dir.
        owner: who the old package belongs to.
    """
    s = Server(tmp_path)
    out = s.run("apply", STUB_API_UID="1000", STUB_PKG_OWNER=owner)
    assert s.rc == 0 and s.packages() == NEW and ">>> DONE" in out and "GPU package installed" in out, out
    given = [c for c in s.log("chown.log") if ".traffic-ai-onnx" in c or "onnxruntime" in c]
    assert given and all(c.startswith(f"0 -h {owner} ") for c in given), given
    s.run("rollback", STUB_API_UID="1000", STUB_PKG_OWNER=owner)
    assert s.rc == 0 and s.is_old_package()
    assert set(s.log("python.log")) == {"1000"} and s.log("pip.log") == []


def test_the_api_user_only_ever_reads_the_side_folder(tmp_path: pathlib.Path):
    """Root's while the import is tried from it, and closed before any file in it gets another owner.

    Args:
        tmp_path: pytest temp dir.
    """
    s = Server(tmp_path)
    out = s.run("apply", STUB_API_UID="1000", STUB_PKG_OWNER="1000:1000")
    assert s.rc == 0 and s.packages() == NEW, out
    assert s.log("trial.log") == ["755"]
    given = [c for c in s.log("chown.log") if "onnxruntime" in c]
    assert given and all(c.endswith("side=700") for c in given), given


def test_a_root_api_still_gets_the_package_and_keeps_its_owner(tmp_path: pathlib.Path):
    """The API runs as root and the old package belongs to another user: so does the new one.

    Args:
        tmp_path: pytest temp dir.
    """
    s = Server(tmp_path)
    out = s.run("apply", STUB_API_UID="0", STUB_PKG_OWNER="33:33")
    assert s.rc == 0 and s.packages() == NEW and "GPU package installed" in out, out
    assert any(c.startswith("0 -h 33:33 ") for c in s.log("chown.log")), s.log("chown.log")
    assert s.log("pip.log") == []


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


@pytest.mark.parametrize("trick", ["STUB_PLANT_LINK", "STUB_SWAP_SITE"], ids=["link at the target", "site-packages swapped"])
def test_a_path_swapped_under_root_sends_no_file_elsewhere(tmp_path: pathlib.Path, trick: str):
    """The API's user owns site-packages and changes it just before the move: old package back, code kept.

    Args:
        tmp_path: pytest temp dir.
        trick: what the stand-in container swaps for a link.
    """
    s = Server(tmp_path)
    out = s.run("apply", STUB_API_UID="1000", STUB_PKG_OWNER="1000:1000", **{trick: "1"})
    assert (s.ctr / ("planted" if trick == "STUB_PLANT_LINK" else "swapped")).exists(), out
    assert list(s.elsewhere.iterdir()) == []
    assert s.rc == 0 and ">>> GPU PACKAGE NOT INSTALLED: could not put the new package in place" in out, out
    assert s.code() == "new code" and s.is_old_package(), (s.packages(), out)


def test_a_package_folder_the_api_names_wrongly_is_not_touched(tmp_path: pathlib.Path):
    """The API's python says which folder and files to replace; root only accepts ONNX Runtime's own names.

    Args:
        tmp_path: pytest temp dir.
    """
    s = Server(tmp_path)
    (s.site / "passwd").write_text("")
    lie = (s.kit / "gpu_package.py").read_text().replace(
        'facts["entries"] = ', 'facts["entries"] = "onnxruntime passwd"\n    _ = ')
    (s.kit / "gpu_package.py").write_text(lie)
    sums = [line for line in (s.kit / "SHA256SUMS").read_text().splitlines() if "gpu_package.py" not in line]
    (s.kit / "SHA256SUMS").write_text("\n".join(sums) + "\n")
    out = s.run("apply", STUB_API_UID="1000")
    assert s.rc == 0 and s.code() == "new code" and "unusual file names" in out, out
    assert (s.site / "passwd").exists() and (s.site / "onnxruntime" / "old_only.py").exists()
