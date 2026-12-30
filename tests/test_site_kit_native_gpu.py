"""The GPU package on an API that is a plain program: site.sh, gpu_trial.py and gpu_swap.py on real processes.

The API runs from a venv in c09's state: the CPU ONNX Runtime installed over the GPU one. The packages are
stand-ins, so this proves the mechanics (choice, trial, swap, undo, kills), never a real GPU.
"""

import io
import os
import pathlib
import platform
import re
import subprocess
import sys
import tarfile

import pytest
from test_site_kit_native import Host

SITE = pathlib.Path(__file__).resolve().parents[1] / "deploy" / "site"

pytestmark = pytest.mark.skipif(
    not pathlib.Path("/proc/net/tcp").exists() or sys.version_info[:2] != (3, 12),
    reason="reads /proc (Linux) and unpacks with Python 3.12",
)

# The API: what site.sh asks for, and what gpu_trial.py uses of the real app.
MAIN = """import http.server, json, os, sys, types
import utils.traffic_analysis as t
traffic_service = t.Service()
opts = types.SimpleNamespace(fpo_model="m", device="cuda:0", fpo_device="auto")
class H(http.server.BaseHTTPRequestHandler):
    def reply(self, status, body):
        self.send_response(status); self.end_headers(); self.wfile.write(json.dumps(body).encode())
    def do_GET(self):
        self.reply(200, {"status": "healthy", "worker_pid": os.getpid(), "code": t.CODE,
                         "fpo_device": traffic_service.fpo_device, "fpo_cpu_fallback": traffic_service.fpo_device == "cpu"})
    def do_POST(self):  # /predict/plates/auto
        self.rfile.read(int(self.headers["Content-Length"]))
        try:
            self.reply(200, {"results": [{"plate": traffic_service._ocr_plates_fpo(None)[0]}]})
        except Exception as e:
            self.reply(500, {"detail": repr(e)})
if __name__ == "__main__":
    print("the API started", flush=True)
    http.server.ThreadingHTTPServer(("127.0.0.1", int(sys.argv[1])), H).serve_forever()
"""
TRAFFIC_ANALYSIS = """import contextlib, os
import torch, onnxruntime  # at the top, as in the real app: a broken package stops the API at its start
class GpuBusy(RuntimeError): pass
def fpo_text_and_confidence(text): return text, 1.0
class Service:
    _fpo_wants_cuda = not os.path.exists("api-uses-the-cpu")
    fpo_device = None
    @contextlib.contextmanager
    def _gpu_admit(self, slot):
        if os.path.exists("card-is-busy"): raise GpuBusy("GPU 0 has 10 MiB free, this load needs 500 MiB")
        yield
    def _ocr_plates_fpo(self, crop):
        import torch
        from fast_plate_ocr import LicensePlateRecognizer
        with self._gpu_admit("dual_fpo") if torch.CUDA_BUILD_LOADS() else contextlib.nullcontext():
            reader = LicensePlateRecognizer("m", providers=[("CUDAExecutionProvider", {"device_id": 0})])
        self.fpo_device = "cuda:0" if "CUDAExecutionProvider" in reader.model.get_providers() else "cpu"
        return reader.run(crop, return_confidence=True), 1.0
    def unload_models(self): pass
"""
TORCH = """__version__ = "2.12.0+cu130"
class version: cuda = "13.0"
def CUDA_BUILD_LOADS():
    import onnxruntime
    return "CUDAExecutionProvider" in onnxruntime.get_available_providers()
"""
FAST_PLATE_OCR = """import json, onnxruntime
CUDA, CPU = "CUDAExecutionProvider", "CPUExecutionProvider"
class LicensePlateRecognizer:
    def __init__(self, name, device=None, providers=None, sess_options=None):
        self.on_gpu = device != "cpu" and onnxruntime.session_gets_cuda()
        self.model, self.options = self, sess_options
    def get_providers(self): return [CUDA, CPU] if self.on_gpu else [CPU]
    def run(self, image, return_confidence): return onnxruntime.TEXT if self.on_gpu else "30A12345"
    def end_profiling(self):
        path = self.options.profile_file_prefix + ".json"
        with open(path, "w") as f:
            json.dump([{"cat": "Session"}, {"cat": "Node", "args": {"provider": onnxruntime.NODES_RUN_ON}}], f)
        return path
"""
# The kit's ONNX Runtime. IN_SIDE is true during the trial, before it is moved into place.
GPU_RUNTIME = """import os
__version__ = "1.27.0"
IN_SIDE = ".traffic-ai-onnx-" in os.path.abspath(__file__)
TEXT, NODES_RUN_ON = "30A12345", "CUDAExecutionProvider"
class SessionOptions: pass
def get_available_providers(): return ["CUDAExecutionProvider", "CPUExecutionProvider"]
def session_gets_cuda(): return True
"""
CPU_RUNTIME = """__version__ = "1.27.0"
def get_available_providers(): return ["CPUExecutionProvider"]
def session_gets_cuda(): return False
"""
# In place of gpu_swap.py's rename: dies with site.sh once as many renames are done as the file `kill-after` says.
KILLING_RENAME = """    order = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kill-after")
    def dies_here():
        try:
            with open(order) as f: left = int(f.read())
        except FileNotFoundError: return
        if left > 0:
            with open(order, "w") as f: f.write(str(left - 1))
            return
        os.unlink(order)
        pid = os.getppid()
        while b"site.sh" in open(f"/proc/{pid}/cmdline", "rb").read():
            with open(f"/proc/{pid}/stat") as f: above = int(f.read().rsplit(") ", 1)[1].split()[1])
            os.kill(pid, 9); pid = above
        os.kill(os.getpid(), 9)
    if not os.path.exists(order + ".started"):
        open(order + ".started", "w").close()
        dies_here()
    os.rename(source, target)
    dies_here()
"""
OLD = "onnxruntime 1.27.0, onnxruntime-gpu 1.26.0"
INSTALLED = ">>> GPU PACKAGE INSTALLED: the plate reader runs on the GPU (fpo_device=cuda:0 fpo_cpu_fallback=false)"


class GpuHost(Host):
    """c09's API in its venv with two ONNX Runtime packages in one folder, and a kit with two GPU packages."""

    kit_name = "a kit"  # nobody promises a folder name without spaces
    new_runtime = GPU_RUNTIME

    def _write_code(
        self, folder: pathlib.Path, code: str, plate: str, starts_in: int = 0
    ) -> None:
        """Writes one version of the API.

        Args:
            folder: where main.py and utils/ go.
            code: name of the version.
            plate: not used; the reader decides.
            starts_in: not used.
        """
        (folder / "utils").mkdir(parents=True)
        (folder / "main.py").write_text(MAIN)
        (folder / "utils" / "__init__.py").write_text("")
        (folder / "utils" / "traffic_analysis.py").write_text(
            f"CODE = {code!r}\n{TRAFFIC_ANALYSIS}"
        )

    def _more(self, tmp_path: pathlib.Path) -> None:
        """Adds the venv, its packages and the kit's packages.

        Args:
            tmp_path: pytest temp dir.
        """
        venv = self.app / ".venv"
        subprocess.run(
            [sys.executable, "-m", "venv", "--without-pip", str(venv)], check=True
        )
        self.python = str(venv / "bin" / "python3")
        (self.packages,) = venv.glob("lib/python3*/site-packages")
        for name, text in {
            "torch.py": TORCH,
            "fast_plate_ocr.py": FAST_PLATE_OCR,
        }.items():
            (self.packages / name).write_text(text)
        runtime = self.packages / "onnxruntime"
        (runtime / "capi").mkdir(parents=True)
        (runtime / "__init__.py").write_text(CPU_RUNTIME)
        # uv shares files between venvs by hard link: what is written into one shows up in the other.
        self.shared = tmp_path / "uv-cache.so"
        self.shared.write_text("a file of 1.26.0 that 1.27.0 did not overwrite")
        os.link(self.shared, runtime / "capi" / "libonnxruntime_providers_cuda.so")
        for name, version in (("onnxruntime", "1.27.0"), ("onnxruntime-gpu", "1.26.0")):
            info = self.packages / f"{name.replace('-', '_')}-{version}.dist-info"
            info.mkdir()
            (info / "METADATA").write_text(
                f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n"
            )
            (info / "RECORD").write_text("onnxruntime/__init__.py,,\n")
        for f in ("gpu_package.py", "gpu_trial.py", "gpu_swap.py"):
            (self.kit / f).write_text((SITE / f).read_text())
        (self.kit / "wheels").mkdir()
        for cuda, version in (("13", "1.27.0"), ("12", "1.26.0")):
            self._write_package(cuda, version)

    def _write_package(self, cuda: str, version: str) -> None:
        """Adds one GPU package to the kit.

        Args:
            cuda: CUDA major version it is for.
            version: its version.
        """
        with tarfile.open(self.kit / "wheels" / f"ort-{cuda}.tar.gz", "w:gz") as t:
            for name, text in {
                "onnxruntime/__init__.py": self.new_runtime.replace("1.27.0", version),
                f"onnxruntime_gpu-{version}.dist-info/METADATA": f"Name: onnxruntime-gpu\nVersion: {version}\n",
                f"onnxruntime_gpu-{version}.dist-info/RECORD": "onnxruntime/__init__.py,,\n",
            }.items():
                member = tarfile.TarInfo(name)
                member.size, member.mode = len(text), 0o644
                t.addfile(member, io.BytesIO(text.encode()))
        (self.kit / "wheels" / f"cu{cuda}.conf").write_text(
            f"WHEEL=onnxruntime_gpu-{version}-test.whl\nPACKAGE=ort-{cuda}.tar.gz\nUNPACKED_KB=1\n"
            f"NEEDS_PYTHON=3.12\nNEEDS_MACHINE={platform.machine()}\nNEEDS_GLIBC=2.17\nNEEDS_CUDA={cuda}\n"
        )

    def installed(self) -> list:
        """The packages the API has, and any folder the kit left.

        Returns:
            Names in site-packages, without the ones that never change.
        """
        same = ("torch.py", "fast_plate_ocr.py", "__pycache__")
        return sorted(p.name for p in self.packages.iterdir() if p.name not in same)

    def snapshot(self) -> dict:
        """Every file of the packages, down to its inode.

        Returns:
            Path to mode, inode, time and content; python's caches are left out.
        """
        found = {}
        for p in self.packages.rglob("*"):
            if "__pycache__" not in p.parts:
                info = p.lstat()
                found[str(p.relative_to(self.packages))] = (
                    info.st_mode,
                    info.st_ino,
                    p.is_file() and (info.st_mtime_ns, p.read_bytes()),
                )
        return found

    def kill_after(self, renames: int) -> None:
        """Makes gpu_swap.py kill site.sh and itself after so many renames, once.

        Args:
            renames: 0 is before the first one.
        """
        swap = self.kit / "gpu_swap.py"
        text = swap.read_text()
        if "kill-after" not in text:
            assert text.count("    os.rename(source, target)\n") == 1
            swap.write_text(
                text.replace("    os.rename(source, target)\n", KILLING_RENAME)
            )
            self.seal()
        (self.kit / "kill-after.started").unlink(missing_ok=True)
        (self.kit / "kill-after").write_text(str(renames))


NEW = ["onnxruntime", "onnxruntime_gpu-1.27.0.dist-info"]


def _start(
    tmp_path: pathlib.Path, request: pytest.FixtureRequest, **settings: object
) -> GpuHost:
    """A running GpuHost that is stopped when the test ends.

    Args:
        tmp_path: pytest temp dir.
        request: the test's request.
        **settings: class attributes to override.

    Returns:
        The host.
    """
    h = type("Configured", (GpuHost,), settings)(tmp_path, "")
    request.addfinalizer(h.close)
    return h


@pytest.fixture
def gpu(tmp_path: pathlib.Path, request: pytest.FixtureRequest) -> GpuHost:
    """A server whose GPU package works.

    Args:
        tmp_path: pytest temp dir.
        request: the test's request.

    Returns:
        The host.
    """
    return _start(tmp_path, request)


def test_install_leaves_one_package_and_rollback_gives_back_the_same_files(
    gpu: GpuHost,
):
    before = gpu.snapshot()
    rc, log = gpu.site("check")
    assert (
        rc == 0
        and OLD in log
        and "apply installs onnxruntime_gpu-1.27.0-test.whl" in log
    ), log
    assert gpu.snapshot() == before

    rc, log = gpu.site("apply")
    assert (rc, gpu.code()) == (0, "new") and INSTALLED in log, log
    side, *rest = gpu.installed()
    assert rest == NEW and side.startswith(".traffic-ai-onnx-"), log
    assert (
        str(gpu.packages / side) in log
        and str(gpu.kit) in log.split("Do not delete")[1]
    ), log
    rc, log = gpu.site("apply")
    assert rc == 0 and ">>> ALREADY INSTALLED" in log and INSTALLED in log, log

    for _ in range(2):
        rc, log = gpu.site("rollback")
        assert (rc, gpu.code()) == (0, "old"), log
        assert gpu.snapshot() == before, log
    assert gpu.shared.read_text() == "a file of 1.26.0 that 1.27.0 did not overwrite"
    rc, log = gpu.site("apply")
    assert rc == 0 and INSTALLED in log, log


CPU_IN_PLACE = "def session_gets_cuda(): return IN_SIDE\n"


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        ("raise ImportError('libcudart.so.13: cannot open')\n", "libcudart.so.13"),
        ("def session_gets_cuda(): return False\n", "the CUDA session did not start"),
        (
            "NODES_RUN_ON = 'CPUExecutionProvider'\n",
            "no part of the model ran on the GPU",
        ),
        (
            "TEXT = '30A12346'\n",
            "the GPU read '30A12346' where the CPU reads '30A12345'",
        ),
        ("os._exit(139)\n", "ended with status 139"),
    ],
    ids=["import", "session on the CPU", "nodes on the CPU", "wrong text", "crash"],
)
def test_a_failed_trial_replaces_nothing_and_does_not_restart_the_api(
    tmp_path: pathlib.Path, request: pytest.FixtureRequest, change: str, reason: str
):
    h = _start(tmp_path, request, new_runtime=GPU_RUNTIME + change)
    before = h.snapshot()
    rc, log = h.site("apply")
    assert (rc, h.code()) == (0, "new") and ">>> DONE" in log, log
    assert re.search(
        r">>> GPU PACKAGE NOT INSTALLED: .*"
        + re.escape(reason)
        + ".*The API is running",
        log,
    ), log
    assert h.snapshot() == before, log
    (pid,) = re.findall(r"started again: pid (\d+)", log)  # once: for the code
    assert h.pids() == [int(pid)], log
    assert (h.kit / "gpu-package.failed").exists()


@pytest.mark.parametrize(
    ("marker", "reason", "failed"),
    [
        ("card-is-busy", "the GPU is busy now", False),
        ("api-uses-the-cpu", "the API uses the CPU here", True),
    ],
)
def test_a_busy_card_or_a_cpu_api_keeps_the_old_package(
    gpu: GpuHost, marker: str, reason: str, failed: bool
):
    before = gpu.snapshot()
    (gpu.app / marker).write_text("")
    rc, log = gpu.site("apply")
    assert (rc, gpu.code()) == (
        0,
        "new",
    ) and f">>> GPU PACKAGE NOT INSTALLED: {reason}" in log, log
    assert gpu.snapshot() == before, log
    assert (gpu.kit / "gpu-package.failed").exists() == failed
    (gpu.app / marker).unlink()
    rc, log = gpu.site("apply")
    assert rc == 0 and INSTALLED in log and "only the GPU package is missing" in log, (
        log
    )
    rc, log = gpu.site("rollback")
    assert (rc, gpu.code()) == (0, "old") and gpu.snapshot() == before, log


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        (
            "if not IN_SIDE: raise ImportError('broken in place')\n",
            "the API did not become healthy with it",
        ),
        (
            "def session_gets_cuda(): return IN_SIDE or no_such_name\n",
            "the test image was not read with it",
        ),
        (
            CPU_IN_PLACE,
            "fast-plate-ocr was not seen on the GPU with it (fpo_device=cpu fpo_cpu_fallback=true)",
        ),
    ],
    ids=["the API does not start", "no read", "falls back to the CPU"],
)
def test_a_package_that_fails_in_place_is_undone_exactly(
    tmp_path: pathlib.Path, request: pytest.FixtureRequest, change: str, reason: str
):
    h = _start(tmp_path, request, new_runtime=GPU_RUNTIME + change)
    before = h.snapshot()
    rc, log = h.site("apply")
    assert (rc, h.code()) == (
        0,
        "new",
    ) and f">>> GPU PACKAGE NOT INSTALLED: {reason}" in log, log
    assert f"back exactly as before: {OLD}" in log and h.snapshot() == before, log
    assert not list(h.kit.glob("backups/*/IN_PROGRESS"))


@pytest.mark.parametrize("renames", range(6))
def test_a_kill_after_any_rename_then_rollback_gives_back_the_same_files(
    gpu: GpuHost, renames: int
):
    before = gpu.snapshot()
    gpu.kill_after(renames)
    rc, log = gpu.site("apply")
    assert rc == -9 and gpu.code() == "new", log
    rc, log = gpu.site("rollback")
    assert (rc, gpu.code()) == (0, "old") and gpu.snapshot() == before, log


@pytest.mark.parametrize("renames", [1, 4])
def test_a_kill_between_renames_then_apply_finishes_the_update(
    gpu: GpuHost, renames: int
):
    before = gpu.snapshot()
    gpu.kill_after(renames)
    assert gpu.site("apply")[0] == -9
    rc, log = gpu.site("apply")
    assert (rc, gpu.code()) == (0, "new") and INSTALLED in log, log
    rc, log = gpu.site("rollback")
    assert (rc, gpu.code()) == (0, "old") and gpu.snapshot() == before, log


@pytest.mark.parametrize("renames", [2, 3])
def test_a_kill_and_a_reboot_leave_one_named_command_that_repairs(
    gpu: GpuHost, renames: int
):
    before = gpu.snapshot()
    gpu.kill_after(renames)
    assert gpu.site("apply")[0] == -9
    gpu.kill_api()
    rc, log = gpu.site("check")
    assert rc == 1 and re.search(r"start the API: bash .*site\.sh rollback", log), log
    rc, log = gpu.site("rollback")
    assert (rc, gpu.code()) == (0, "old") and gpu.snapshot() == before, log
    rc, log = gpu.site("apply")
    assert (rc, gpu.code()) == (0, "new") and INSTALLED in log, log


@pytest.mark.parametrize("renames", range(1, 6))
def test_a_kill_during_the_rollback_is_finished_by_the_next_one(
    gpu: GpuHost, renames: int
):
    before = gpu.snapshot()
    assert gpu.site("apply")[0] == 0
    gpu.kill_after(renames)
    assert gpu.site("rollback")[0] == -9
    rc, log = gpu.site("rollback")
    assert (rc, gpu.code()) == (0, "old") and gpu.snapshot() == before, log


def test_a_rollback_whose_old_files_changed_says_so_and_still_starts_the_api(
    gpu: GpuHost,
):
    assert gpu.site("apply")[0] == 0
    (old,) = gpu.packages.glob(".traffic-ai-onnx-*/old/onnxruntime/__init__.py")
    old.write_text(CPU_RUNTIME + "# edited\n")
    rc, log = gpu.site("rollback")
    assert gpu.code() == "old" and rc == 1, log
    assert (
        "its files are not the same as before the update" in log
        and "exactly as before" not in log
    ), log


def test_packages_reached_through_a_link_are_left_alone(
    tmp_path: pathlib.Path, request: pytest.FixtureRequest
):
    def linked(self: GpuHost, tmp: pathlib.Path) -> None:
        """The same server, but its venv is a link.

        Args:
            self: the host.
            tmp: pytest temp dir.
        """
        GpuHost._more(self, tmp)
        (self.app / ".venv").rename(tmp / "shared-venv")
        (self.app / ".venv").symlink_to(tmp / "shared-venv")

    h = _start(tmp_path, request, _more=linked)
    before = h.snapshot()
    rc, log = h.site("apply")
    assert (rc, h.code()) == (0, "new") and h.snapshot() == before, log
    assert (
        ">>> GPU PACKAGE NOT INSTALLED: the API's Python packages are reached through a link"
        in log
    ), log


def test_the_folder_of_an_earlier_kit_that_holds_the_apis_log_stays_and_is_named(
    tmp_path: pathlib.Path, request: pytest.FixtureRequest
):
    earlier = tmp_path / "traffic-ai-update-old" / "kit"
    code = earlier / "backups" / "20261230-090732" / "code" / "main.py"
    code.parent.mkdir(parents=True)
    code.write_text("the only backup")
    (earlier / "logs").mkdir()
    h = _start(tmp_path, request, api_output=earlier / "logs" / "api-native.log")
    for mode in ("check", "apply", "rollback"):
        rc, log = h.site(mode)
        assert rc == 0 and str(earlier) in log.split("Do not delete")[1], log
    assert code.read_text() == "the only backup"
    assert (
        h.api_output.read_text().count("the API started") >= 3
    )  # it was added to, never replaced


def test_status_says_that_the_update_was_cut_off(gpu: GpuHost):
    gpu.kill_after(2)
    assert gpu.site("apply")[0] == -9  # the old ONNX Runtime is out and the new one is not in; the API still answers
    rc, log = gpu.site("status")
    assert rc == 1 and re.search(r"An update from this kit was cut off. To finish it: bash .*site\.sh apply", log), log


def _uv_sync(h: GpuHost) -> None:
    """Puts the CPU ONNX Runtime over the kit's package, as `uv sync` would.

    Args:
        h: the host.
    """
    (h.packages / "onnxruntime_gpu-1.27.0.dist-info").rename(h.app / "gone")
    (h.packages / "onnxruntime" / "__init__.py").write_text(CPU_RUNTIME)
    info = h.packages / "onnxruntime-1.27.0.dist-info"
    info.mkdir()
    (info / "METADATA").write_text("Metadata-Version: 2.1\nName: onnxruntime\nVersion: 1.27.0\n")
    (info / "RECORD").write_text("onnxruntime/__init__.py,,\n")


def test_rollback_reaches_the_old_code_after_uv_sync_and_a_second_apply(gpu: GpuHost):
    assert gpu.site("apply")[0] == 0
    _uv_sync(gpu)
    rc, log = gpu.site("apply")
    assert rc == 0 and INSTALLED in log and "holds no older code" not in log, log
    for _ in range(2):
        rc, log = gpu.site("rollback")
        assert (rc, gpu.code()) == (0, "old") and "old code is back and healthy" in log, log


@pytest.mark.parametrize("package", ["still there", "gone"])
def test_rollback_reaches_the_old_code_after_the_version_file_was_lost(gpu: GpuHost, package: str):
    before = gpu.snapshot()
    assert gpu.site("apply")[0] == 0
    (gpu.app / "DEPLOYED_VERSION").unlink()
    if package == "gone":
        _uv_sync(gpu)
    rc, log = gpu.site("apply")
    assert (rc, gpu.code()) == (0, "new") and "[ OK ] fast-plate-ocr runs on the GPU" in log, log
    rc, log = gpu.site("rollback")
    assert (rc, gpu.code()) == (0, "old") and "old code is back and healthy" in log, log
    assert package == "gone" or gpu.snapshot() == before, log


def test_rollback_of_the_package_alone_does_not_claim_older_code(gpu: GpuHost):
    assert gpu.site("apply")[0] == 0
    for backup in (gpu.kit / "backups").iterdir():
        backup.rename(gpu.app.parent / backup.name)  # a fresh copy of the kit on an updated server
    _uv_sync(gpu)
    assert gpu.site("apply")[0] == 0
    rc, log = gpu.site("rollback")
    assert (rc, gpu.code()) == (0, "new") and "old code is back" not in log and "holds no older code" in log, log


@pytest.mark.parametrize("renames", [1, 3])
def test_the_command_named_after_a_cut_off_rollback_finishes_it(gpu: GpuHost, renames: int):
    before = gpu.snapshot()
    assert gpu.site("apply")[0] == 0
    gpu.kill_after(renames)
    assert gpu.site("rollback")[0] == -9
    rc, log = gpu.site("status")
    assert rc == 1 and "A rollback from this kit was cut off" in log, log
    rc, log = gpu.site("check")
    assert rc == 0 and "Finish the interrupted rollback" in log, log
    gpu.kill_api()
    rc, log = gpu.site("check")
    assert rc == 1 and re.findall(r"site\.sh (\w+)", log)[0] == "rollback", log
    rc, log = gpu.site("rollback")
    assert (rc, gpu.code()) == (0, "old") and gpu.snapshot() == before, log
