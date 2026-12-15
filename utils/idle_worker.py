"""Keep CUDA in one disposable API worker behind a private Unix socket."""

import asyncio
import logging
import os
import sys
import tempfile
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
from starlette.types import ASGIApp, Receive, Scope, Send
from starlette.requests import Request
from starlette.responses import JSONResponse

log = logging.getLogger("uvicorn.error")
_HOP = {b"connection", b"transfer-encoding", b"keep-alive", b"upgrade", b"expect"}


class WorkerRoutes:
    """Forward inference and stateful operations, leaving polling in the supervisor."""

    def __init__(self, app: ASGIApp, worker: "IdleWorker") -> None:
        """Bind the supervisor to the public ASGI application."""
        self.app = app
        self.worker = worker

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        """Route model operations before FastAPI consumes the upload."""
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

    def __init__(self, idle: float) -> None:
        """Store the idle timeout in seconds without starting a child."""
        self.idle = idle
        self.process = self.timer = self.directory = None
        self.lock = asyncio.Lock()
        self.active = 0
        self.last_health = {}
        self.config = None

    @asynccontextmanager
    async def lifespan(self, _app: ASGIApp) -> AsyncIterator[None]:
        """Reap the worker on API shutdown even if its idle timer is pending."""
        try:
            yield
        finally:
            if self.timer:
                self.timer.cancel()
            async with self.lock:
                await self.stop()

    async def stop(self) -> None:
        """Terminate and reap the child before removing its private directory."""
        proc = self.process
        if proc and proc.returncode is None:
            proc.terminate()
            try:
                await asyncio.wait_for(proc.wait(), 5)
            except asyncio.TimeoutError:
                proc.kill()
                await proc.wait()
            log.info("Inference worker exited pid=%s", proc.pid)
        self.process = None
        if self.directory:
            self.directory.cleanup()
            self.directory = None

    async def expire(self) -> None:
        """Recheck the active count in case a request raced the timer."""
        async with self.lock:
            if not self.active:
                await self.stop()

    async def start(self) -> None:
        """Share one cold start across concurrent requests."""
        async with self.lock:
            if self.process and self.process.returncode is None:
                return
            await self.stop()
            self.last_health = {}
            self.directory = tempfile.TemporaryDirectory(dir="/tmp")
            self.socket = self.directory.name + "/api.sock"
            self.process = await asyncio.create_subprocess_exec(
                sys.executable,
                "-m",
                "utils.idle_worker",
                self.socket,
                str(os.getpid()),
                cwd=Path(__file__).resolve().parents[1],
                env=dict(os.environ, MODEL_IDLE_WORKER="0", MODEL_PRELOAD="false"),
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
            log.info("Inference worker ready pid=%s", self.process.pid)

    def client(self) -> httpx.AsyncClient:
        """Connect only to the private socket, allowing long video requests."""
        return httpx.AsyncClient(
            transport=httpx.AsyncHTTPTransport(uds=self.socket),
            base_url="http://localhost",
            timeout=None,
        )

    async def health(self, device: str) -> JSONResponse:
        """Report process and slot residency without extending the idle timer."""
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
        """Keep the child alive through upload, inference and response streaming."""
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
            await JSONResponse({"detail": "Inference worker unavailable"}, 503)(
                scope, receive, send
            )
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

    uvicorn.run("main:app", uds=sys.argv[1], access_log=False, proxy_headers=False)
