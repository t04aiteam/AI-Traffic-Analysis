"""deploy/site/site.sh against a real API process on this host (c09 runs it as a plain program)."""

import os
import pathlib
import signal
import socket
import subprocess
import sys
import tarfile
import threading
import time

import pytest

SITE = pathlib.Path(__file__).resolve().parents[1] / "deploy" / "site" / "site.sh"

pytestmark = pytest.mark.skipif(
    not pathlib.Path("/proc/net/tcp").exists(), reason="reads /proc (Linux)"
)

# Serves what site.sh asks for: /health, and one plate read from the test image.
MAIN = """import http.server, json, os, sys, time
import utils.traffic_analysis as t
class H(http.server.BaseHTTPRequestHandler):
    def reply(self, body):
        self.send_response(200); self.end_headers(); self.wfile.write(json.dumps(body).encode())
    def do_GET(self):
        self.reply({"status": "healthy", "worker_pid": os.getpid(), "code": t.CODE})
    def do_POST(self):  # /predict/plates/auto
        self.rfile.read(int(self.headers["Content-Length"]))
        self.reply({"results": [{"plate": t.PLATE}]})
if __name__ == "__main__":
    time.sleep(t.STARTS_IN)
    http.server.ThreadingHTTPServer(("127.0.0.1", int(sys.argv[1])), H).serve_forever()
"""
STUBS = {
    "fastapi.py": "",
    "numpy.py": "uint8 = 0\ndef full(*a): return None\n",
    "cv2.py": "FONT_HERSHEY_SIMPLEX = COLOR_BGR2RGB = 0\n"
    "def cvtColor(image, code): return image\n"
    "def rectangle(*a): pass\n"
    "def putText(*a): pass\n"
    "class _Jpg:\n    def tobytes(self): return b'jpg'\n"
    "def imencode(*a): return True, _Jpg()\n",
}


def _write_code(folder: pathlib.Path, code: str, plate: str, starts_in: int = 0) -> None:
    """One version of the API's code.

    Args:
        folder: where main.py and utils/ go.
        code: name of the version, shown by /health.
        plate: the plate this version reads from any image.
        starts_in: seconds before it opens its port.
    """
    (folder / "utils").mkdir(parents=True)
    (folder / "main.py").write_text(MAIN)
    (folder / "utils" / "__init__.py").write_text("")
    (folder / "utils" / "traffic_analysis.py").write_text(
        f"CODE = {code!r}\nPLATE = {plate!r}\nSTARTS_IN = {starts_in}\n"
    )


class Host:
    """An API started by hand, and a site kit next to it, under c09's umask 002."""

    kit_name = "kit"
    api_output: pathlib.Path | None = None
    """Where the API's output goes; nowhere when None."""

    def __init__(self, tmp_path: pathlib.Path, new_plate: str, old_starts_in: int = 0, new_starts_in: int = 0):
        self.app, self.kit = tmp_path / "app", tmp_path / self.kit_name
        self.python = sys.executable
        self._write_code(self.app, "old", "30A12345", old_starts_in)
        self._write_code(tmp_path / "new", "new", new_plate, new_starts_in)
        self.kit.mkdir()
        (self.kit / "backups").mkdir()
        (self.kit / "backups").chmod(0o775)
        (self.kit / "site.sh").write_text(SITE.read_text())
        (self.kit / "VERSION").write_text("abc 2026-12-30 test\n")
        with tarfile.open(self.kit / "code.tar", "w") as tar:
            tar.add(tmp_path / "new", arcname=".")
        self._more(tmp_path)
        self.seal()
        stubs = tmp_path / "stubs"
        stubs.mkdir()
        for name, body in STUBS.items():
            (stubs / name).write_text(body)
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            self.port = s.getsockname()[1]
        self.env = {
            **os.environ,
            "HOME": str(tmp_path),
            "PYTHONPATH": str(stubs),
            "PYTHONDONTWRITEBYTECODE": "1",
            "PORT": str(self.port),
            "SITE_DETACHED": "1",
            "SITE_HEALTH_WAIT": "20",
        }
        output = open(self.api_output, "ab") if self.api_output else subprocess.DEVNULL
        self.api = subprocess.Popen(
            [self.python, "main.py", str(self.port)], cwd=self.app, env=self.env,
            stdout=output, stderr=output,
        )
        self.reaper = threading.Thread(target=self.api.wait)
        self.reaper.start()
        deadline = time.time() + 20
        while not self.pids():
            assert time.time() < deadline, "the test API did not start"
            time.sleep(0.1)

    def _write_code(self, folder: pathlib.Path, code: str, plate: str, starts_in: int = 0) -> None:
        """Writes one version of the API; a subclass has its own.

        Args:
            folder: where main.py and utils/ go.
            code: name of the version.
            plate: the plate it reads.
            starts_in: seconds before it opens its port.
        """
        _write_code(folder, code, plate, starts_in)

    def _more(self, tmp_path: pathlib.Path) -> None:
        """What a subclass adds before the kit is sealed and the API starts.

        Args:
            tmp_path: pytest temp dir.
        """

    def seal(self) -> None:
        """Writes the kit's checksums for the files it holds now."""
        files = sorted(str(p.relative_to(self.kit)) for p in self.kit.rglob("*") if p.is_file() and p.name != "SHA256SUMS" and not {"logs", "backups"} & set(p.parts))
        sums = subprocess.run(["sha256sum", *files], cwd=self.kit, capture_output=True, text=True, check=True)
        (self.kit / "SHA256SUMS").write_text(sums.stdout)

    def pids(self) -> list:
        """Processes that run the API now.

        Returns:
            Their pids, only while the port accepts connections.
        """
        with socket.socket() as s:
            if s.connect_ex(("127.0.0.1", self.port)):
                return []
        want = f"main.py\0{self.port}\0".encode()
        found = []
        for p in pathlib.Path("/proc").glob("[0-9]*"):
            try:
                if (p / "cmdline").read_bytes().endswith(want):
                    found.append(int(p.name))
            except OSError:
                continue
        return found

    def code(self) -> str:
        """Which version answers /health.

        Returns:
            "old", "new", or "down".
        """
        import json
        import urllib.request

        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{self.port}/health", timeout=5) as r:
                return json.loads(r.read())["code"]
        except OSError:
            return "down"

    def site(self, mode: str) -> tuple:
        """Runs one site.sh command the way c09's operator does.

        Args:
            mode: apply or rollback.

        Returns:
            (exit code, log text).
        """
        time.sleep(1)  # logs are named by the second
        before = set((self.kit / "logs").glob(f"{mode}-*.log"))
        r = subprocess.run(
            ["bash", "-c", f'umask 002; exec bash "{self.kit}/site.sh" {mode}'],
            env=self.env, capture_output=True, text=True, timeout=300,
        )
        (log,) = set((self.kit / "logs").glob(f"{mode}-*.log")) - before
        return r.returncode, log.read_text()

    def kill_api(self) -> None:
        """Stops the API, as a crash would."""
        for pid in self.pids():
            os.kill(pid, signal.SIGKILL)
        deadline = time.time() + 10
        while self.pids() and time.time() < deadline:
            time.sleep(0.1)

    def close(self) -> None:
        """Ends the test API, whatever state the test left it in."""
        self.kill_api()
        if self.api.poll() is None:
            self.api.kill()
        self.reaper.join()

    def block_restore(self) -> None:
        """Makes one file of the backup impossible to copy back: a folder has its name."""
        target = self.app / "utils" / "__init__.py"
        target.unlink()
        target.mkdir()


@pytest.fixture
def host(tmp_path: pathlib.Path, request: pytest.FixtureRequest):
    """A running API and its kit; the API is stopped afterwards.

    Args:
        tmp_path: pytest temp dir.
        request: its param is the plate the kit's new code reads (default: the right one).

    Yields:
        The Host.
    """
    h = Host(tmp_path, getattr(request, "param", "30A12345"))
    yield h
    h.close()


def test_apply_under_umask_002_ends_with_the_new_code_running(host: Host):
    rc, log = host.site("apply")
    assert host.code() == "new", log
    assert rc == 0, log
    assert ">>> DONE" in log, log
    assert (host.kit / "backups").stat().st_mode & 0o022 == 0
    rc, log = host.site("rollback")
    assert (rc, host.code()) == (0, "old"), log


@pytest.mark.parametrize("host", ["99X99999"], indirect=True)
def test_apply_of_code_that_misreads_plates_ends_with_the_old_code_running(host: Host):
    rc, log = host.site("apply")
    assert host.code() == "old", log
    assert rc == 1 and ">>> ROLLED BACK" in log, log


def test_a_restore_that_cannot_copy_every_file_still_starts_a_stopped_api(host: Host):
    assert host.site("apply")[0] == 0
    host.kill_api()
    host.block_restore()
    rc, log = host.site("rollback")
    assert "utils/__init__.py" in log, log
    assert host.code() == "old", log
    assert rc == 1 and "could not copy the whole backup back" in log, log


def test_a_restore_that_cannot_copy_every_file_leaves_a_running_api_alone(host: Host):
    assert host.site("apply")[0] == 0
    pids = host.pids()
    host.block_restore()
    rc, log = host.site("rollback")
    assert host.pids() == pids and host.code() == "new", log
    assert rc == 1 and "could not copy the whole backup back" in log, log


def test_a_start_record_changed_after_the_stop_is_not_used(host: Host):
    def spoil():
        host.api.wait()
        (record,) = (host.kit / "backups").glob("*/launch.argv")
        record.write_bytes(b"false\0")
        record.with_name("launch.env").unlink()
        record.with_name("launch.out").unlink()

    spoiler = threading.Thread(target=spoil)
    spoiler.start()
    rc, log = host.site("apply")
    spoiler.join()
    assert host.code() == "new", log
    assert rc == 0, log


def test_an_empty_start_record_never_stops_the_running_api(host: Host):
    assert host.site("apply")[0] == 0
    pids = host.pids()
    (record,) = (host.kit / "backups").glob("*/launch.argv")
    record.write_bytes(b"")
    rc, log = host.site("rollback")
    assert host.pids() == pids, log
    assert rc == 1 and "launch.argv" in log, log


def test_a_start_works_when_the_recorded_output_file_is_gone(host: Host):
    assert host.site("apply")[0] == 0
    (record,) = (host.kit / "backups").glob("*/launch.out")
    record.write_text(str(host.app / "no-such-folder" / "api.log"))
    rc, log = host.site("rollback")
    assert (rc, host.code()) == (0, "old"), log


def test_a_new_version_that_starts_too_slowly_never_answers_after_the_rollback(tmp_path: pathlib.Path):
    h = Host(tmp_path, "30A12345", old_starts_in=4, new_starts_in=9)
    h.env["SITE_HEALTH_WAIT"] = "6"
    try:
        rc, log = h.site("apply")
        assert rc == 1 and ">>> ROLLED BACK" in log, log
        time.sleep(5)  # past the moment the new version would have opened the port
        assert h.code() == "old", log
        assert len(h.pids()) == 1, log
    finally:
        h.close()


def test_a_new_version_that_dies_at_its_start_is_rolled_back_at_once(tmp_path: pathlib.Path):
    h = Host(tmp_path, "30A12345")
    h.env["SITE_HEALTH_WAIT"] = "100"
    with tarfile.open(h.kit / "code.tar", "a") as tar:
        broken = tmp_path / "broken.py"
        broken.write_text(MAIN.replace("time.sleep(t.STARTS_IN)", "sys.exit(1)"))
        tar.add(broken, arcname="./main.py")
    h.seal()
    try:
        started = time.time()
        rc, log = h.site("apply")
        assert rc == 1 and ">>> ROLLED BACK" in log and h.code() == "old", log
        assert time.time() - started < 60, log
    finally:
        h.close()
