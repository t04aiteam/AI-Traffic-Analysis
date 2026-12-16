"""Keep CUDA in one disposable API worker behind a private Unix socket.

The worker exits after `idle` seconds without requests, so its CUDA context leaves the
GPU. With `hang_s` > 0 a watchdog also kills it (SIGKILL, then reap) when requests are
in flight and its models made no progress for `hang_s` seconds: every model load and
call beats through a shared file (utils/progress.py). The requests in flight get a 503
with Retry-After, and the next request starts a fresh worker.
"""

import asyncio
import logging
import mmap
import os
import sys
import tempfile
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
from starlette.types import ASGIApp, Receive, Scope, Send
from starlette.requests import Request
from starlette.responses import JSONResponse

from utils import progress

log = logging.getLogger("uvicorn.error")
_HOP = {b"connection", b"transfer-encoding", b"keep-alive", b"upgrade", b"expect"}
RETRY_AFTER_SECONDS = 30


class WorkerRoutes:
    """Forward inference and stateful operations, leaving polling in the supervisor."""

    def __init__(self, app: ASGIApp, worker: "IdleWorker") -> None:
        """Bind the supervisor to the public ASGI application.

        Args:
            app: the public application.
            worker: the supervisor that owns the inference worker.
        """
        self.app = app
        self.worker = worker

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        """Route model operations before FastAPI consumes the upload.

        Args:
            scope: ASGI scope.
            receive: ASGI receive.
            send: ASGI send.
        """
        if scope["type"] == "http":
            path = scope["path"].rstrip("/")
            if (
                scope["method"] == "POST"
                and (
                    path.startswith("/predict/")
                    or path == "/fuse"
                    or (path == "/reset" and self.worker.process)
                )
            ) or (
                scope["method"] == "GET"
                and path == "/config"
                and self.worker.config is None
            ):
                await self.worker.forward(scope, receive, send)
                return
        await self.app(scope, receive, send)


class IdleWorker:
    """One event loop owns the timer, active request count and child process."""

    def __init__(self, idle: float, hang_s: float = 0.0, app: str = "main:app") -> None:
        """Store the timeouts without starting a child.

        Args:
            idle: seconds without requests before the worker exits.
            hang_s: seconds without model progress, while requests are in flight,
                before the worker is killed; 0 never kills.
            app: ASGI app the worker serves, as "module:attribute".
        """
        self.idle = idle
        self.hang_s = hang_s
        self.app = app
        self.process = self.timer = self.directory = None
        self.beats: mmap.mmap | None = None
        self.watch_task: asyncio.Task | None = None
        self.lock = asyncio.Lock()
        self.active = 0
        # When requests last went from none to some: a hang counts from here or
        # from the last beat, whichever is later.
        self.busy_since = 0.0
        self.last_health = {}
        self.config = None

    @asynccontextmanager
    async def lifespan(self, _app: ASGIApp) -> AsyncIterator[None]:
        """Reap the worker on API shutdown even if its idle timer is pending.

        Args:
            _app: the application (unused).
        """
        try:
            yield
        finally:
            if self.timer:
                self.timer.cancel()
            async with self.lock:
                await self.stop()

    async def stop(self, kill: bool = False) -> None:
        """End and reap the child before removing its private directory.

        Args:
            kill: SIGKILL at once (a hung worker) instead of SIGTERM with 5 s grace.
        """
        proc = self.process
        if proc and proc.returncode is None:
            if kill:
                proc.kill()
            else:
                proc.terminate()
            try:
                await asyncio.wait_for(proc.wait(), 5)
            except asyncio.TimeoutError:
                proc.kill()
                await proc.wait()
            log.info("Inference worker exited pid=%s", proc.pid)
        self.process = None
        if self.watch_task and self.watch_task is not asyncio.current_task():
            self.watch_task.cancel()
        self.watch_task = None
        if self.beats:
            self.beats.close()
            self.beats = None
        if self.directory:
            self.directory.cleanup()
            self.directory = None

    async def expire(self) -> None:
        """Recheck the active count in case a request raced the timer."""
        async with self.lock:
            if not self.active:
                await self.stop()

    async def start(self) -> None:
        """Share one cold start across concurrent requests.

        Raises:
            RuntimeError: the worker exited or made no socket within 300 s.
            BaseException: any other startup failure, after the child is reaped.
        """
        async with self.lock:
            if self.process and self.process.returncode is None:
                return
            await self.stop()
            self.last_health = {}
            self.directory = tempfile.TemporaryDirectory(dir="/tmp")
            self.socket = self.directory.name + "/api.sock"
            beat_file = Path(self.directory.name) / "beat"
            beat_file.write_bytes(bytes(progress.BEAT.size))
            with open(beat_file, "r+b") as f:
                self.beats = mmap.mmap(f.fileno(), progress.BEAT.size)
            self.process = await asyncio.create_subprocess_exec(
                sys.executable,
                "-m",
                "utils.idle_worker",
                self.socket,
                str(os.getpid()),
                self.app,
                cwd=Path(__file__).resolve().parents[1],
                env=dict(
                    os.environ,
                    MODEL_IDLE_WORKER="0",
                    MODEL_PRELOAD="false",
                    MODEL_BEAT_FILE=str(beat_file),
                ),
            )
            try:
                loop = asyncio.get_running_loop()
                deadline = loop.time() + 300
                while not Path(self.socket).exists():
                    if self.process.returncode is not None or loop.time() >= deadline:
                        raise RuntimeError("Inference worker failed to start")
                    await asyncio.sleep(0.05)
                # Config is immutable for this API lifetime. Polls after the first
                # request can read it without starting or retaining a CUDA process.
                async with self.client() as client:
                    result = await client.get("/config", timeout=10)
                    self.config = result.raise_for_status().json()
            except BaseException:
                await self.stop()
                raise
            if self.hang_s > 0:
                self.watch_task = asyncio.create_task(self.watch(self.process))
            log.info("Inference worker ready pid=%s", self.process.pid)

    async def watch(self, proc: asyncio.subprocess.Process) -> None:
        """Kill the worker when requests wait on it and its models stopped progressing.

        Args:
            proc: the worker this watchdog guards; it ends when that worker is gone.
        """
        period = min(1.0, self.hang_s / 4)
        while proc is self.process and proc.returncode is None:
            await asyncio.sleep(period)
            if not self.active or proc is not self.process or not self.beats:
                continue
            stalled = time.monotonic() - max(progress.read(self.beats), self.busy_since)
            if stalled <= self.hang_s:
                continue
            async with self.lock:
                if proc is self.process and proc.returncode is None:
                    log.error(
                        "Inference worker pid=%s made no progress for %.0f s "
                        "(GPU_WORKER_TIMEOUT_SECONDS=%g); killing it",
                        proc.pid,
                        stalled,
                        self.hang_s,
                    )
                    await self.stop(kill=True)
            return

    def client(self) -> httpx.AsyncClient:
        """Connect only to the private socket, allowing long video requests.

        Returns:
            A client bound to the worker's socket.
        """
        return httpx.AsyncClient(
            transport=httpx.AsyncHTTPTransport(uds=self.socket),
            base_url="http://localhost",
            timeout=None,
        )

    async def health(self, device: str) -> JSONResponse:
        """Report process and slot residency without extending the idle timer.

        Args:
            device: configured device, reported when no worker has answered yet.

        Returns:
            The /health body.
        """
        # Polling must neither start a worker nor extend its lifetime.
        proc = self.process
        pid = proc.pid if proc and proc.returncode is None else None
        if pid and not self.lock.locked():
            try:
                async with self.client() as client:
                    result = await client.get("/health", timeout=1)
                    self.last_health = result.json()
            except httpx.HTTPError:
                pass  # A busy worker may be running synchronous inference.
        if proc is not self.process or (proc and proc.returncode is not None):
            pid = None
        data = dict(self.last_health)
        if not pid:
            data["models_resident"] = dict.fromkeys(
                data.get("models_resident", {}), False
            )
        return JSONResponse(
            dict(
                status="healthy",
                device=data.get("device", device),
                models_loaded=bool(
                    pid and any(data.get("models_resident", {}).values())
                ),
                worker_pid=pid,
                api_pid=os.getpid(),
                models_resident=data.get("models_resident", {}),
                model_idle_unload_s=self.idle,
            )
        )

    async def forward(self, scope: Scope, receive: Receive, send: Send) -> None:
        """Keep the child alive through upload, inference and response streaming.

        A worker that dies (or is killed as hung) before answering gives a 503 with
        Retry-After; one that dies mid-stream breaks the response.

        Args:
            scope: ASGI scope.
            receive: ASGI receive.
            send: ASGI send.

        Raises:
            httpx.HTTPError: the worker failed after the response started.
            OSError: the same, at the socket level.
            RuntimeError: the same, from the transport.
            asyncio.TimeoutError: the same, on a timed-out read.
        """
        if not self.active:
            self.busy_since = time.monotonic()
        self.active += 1
        if self.timer:
            self.timer.cancel()
        started = False
        try:
            await self.start()
            request = Request(scope, receive)
            url = httpx.URL("http://localhost").copy_with(
                raw_path=scope["raw_path"]
                + (b"?" + scope["query_string"] if scope["query_string"] else b"")
            )
            headers = [(k, v) for k, v in scope["headers"] if k not in _HOP]
            async with self.client() as client:
                async with client.stream(
                    scope["method"], url, headers=headers, content=request.stream()
                ) as response:
                    started = True
                    await send(
                        dict(
                            type="http.response.start",
                            status=response.status_code,
                            headers=[
                                (k, v)
                                for k, v in response.headers.raw
                                if k.lower() not in _HOP
                            ],
                        )
                    )
                    async for chunk in response.aiter_raw():
                        await send(
                            dict(type="http.response.body", body=chunk, more_body=True)
                        )
                    await send(dict(type="http.response.body", body=b""))
        except (httpx.HTTPError, OSError, RuntimeError, asyncio.TimeoutError):
            if started:
                raise
            log.exception("Inference worker unavailable")
            await JSONResponse(
                {"detail": "Inference worker unavailable"},
                503,
                headers={"Retry-After": str(RETRY_AFTER_SECONDS)},
            )(scope, receive, send)
        finally:
            self.active -= 1
            if not self.active:
                self.timer = asyncio.get_running_loop().call_later(
                    self.idle, lambda: asyncio.create_task(self.expire())
                )


if __name__ == "__main__":
    if sys.platform == "linux":
        import ctypes
        import signal

        # PR_SET_PDEATHSIG also releases CUDA if the supervisor is killed.
        if ctypes.CDLL(None).prctl(1, signal.SIGKILL, 0, 0, 0) or os.getppid() != int(
            sys.argv[2]
        ):
            sys.exit(1)
    import uvicorn

    uvicorn.run(
        sys.argv[3] if len(sys.argv) > 3 else "main:app",
        uds=sys.argv[1],
        access_log=False,
        proxy_headers=False,
    )
