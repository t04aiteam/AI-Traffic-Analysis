"""
Copyright (C) 2023 TonAI
Traffic AI Service - FastAPI Backend for License Plate Recognition
"""

import os
import pathlib

from tracking.tracker_kind import TrackerKind, parse_tracker_kind

# OpenCV reads its decode cap once, when cv2 is first imported, so this must
# run before any cv2 import. Over the cap cv2.imdecode raises instead of
# allocating (a few-KB PNG can declare 2^30 pixels, about 3 GB of BGR).
os.environ.setdefault("OPENCV_IO_MAX_IMAGE_PIXELS", "100000000")

from utils.runtime_env import load_runtime_env  # noqa: E402

_RUNTIME_ENV = load_runtime_env(pathlib.Path(__file__).with_name("runtime.env"))

import contextlib
import io
import logging
import shutil
import tempfile
import time
import typing
import zipfile
from datetime import datetime, timezone
from types import SimpleNamespace
from typing import Dict, Iterator, List, Optional

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool
from starlette.types import ASGIApp, Message, Receive, Scope, Send

logger = logging.getLogger(__name__)
if _RUNTIME_ENV:
    logger.warning(
        "runtime.env applied: %s",
        ", ".join(f"{k}={v}" for k, v in _RUNTIME_ENV.items()),
    )
_idle_log = logging.getLogger("utils.idle_model")
_idle_log.setLevel(logging.INFO)
if not _idle_log.handlers:
    _h = logging.StreamHandler()
    _h.setFormatter(
        logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
    )
    _idle_log.addHandler(_h)

from utils.gpu_admission import GpuBusy
from utils.defaults import DEFAULT_PLATE_IMGSZ
from utils.idle_model import optional_seconds, request_scope

worker = None
MODEL_IDLE_S = optional_seconds(os.getenv("MODEL_IDLE_UNLOAD_S"))
GPU_WORKER_TIMEOUT_S = optional_seconds(os.getenv("GPU_WORKER_TIMEOUT_SECONDS", "600"))
MODEL_PRELOAD = os.environ.get("MODEL_PRELOAD", "true").lower() == "true"

if os.getenv("MODEL_IDLE_WORKER") == "1" and MODEL_IDLE_S is not None:
    from utils.idle_worker import IdleWorker, WorkerRoutes

    worker = IdleWorker(
        MODEL_IDLE_S,
        hang_s=GPU_WORKER_TIMEOUT_S,
    )
else:
    from utils.traffic_analysis import TrafficAnalysisService

from utils.fusion_client import (
    MAX_FUSED_PIXELS,
    MAX_FUSION_FRAMES,
    MAX_SCALE,
    FusionInputError,
    FusionUnavailable,
    fuse as fusion_fuse,
)
from utils.plate_burst import (
    fit_burst_to_pixels,
    resize_burst_to_common,
    select_burst_window,
)
from utils.plate_router import PlateRead, read_plate
from utils.plate_router import route as route_plate
from utils.plate_text import pick_plate


@contextlib.asynccontextmanager
async def _preload_models_on_startup(_app: FastAPI) -> typing.AsyncIterator[None]:
    """Load the detectors and primary OCR at startup when MODEL_PRELOAD is on."""
    if MODEL_PRELOAD:
        await run_in_threadpool(traffic_service.preload_models)
    yield


app = FastAPI(
    lifespan=worker.lifespan if worker else _preload_models_on_startup,
    title="Traffic AI Service",
    description="License Plate Recognition API for vehicle detection and tracking",
    version="1.0.0",
)

MB = 1024 * 1024
MAX_IMAGE_PIXELS = int(os.environ["OPENCV_IO_MAX_IMAGE_PIXELS"])
_MAX_REQUEST_BYTES = 1024 * MB
_MAX_FILE_UPLOAD_BYTES = 500 * MB
_MAX_IMAGE_UPLOAD_BYTES = 50 * MB
_MAX_AUTO_DECODED_BYTES = 2048 * MB
_MAX_BURST_DECODED_BYTES = 1024 * MB


class _BodyTooLarge(Exception):
    """Raised from the wrapped ASGI receive once the body passes the cap."""


def _too_large_response(limit: int) -> JSONResponse:
    """Build the 413 sent when a request body passes the cap.

    Args:
        limit: the cap in bytes.

    Returns:
        JSONResponse with status 413.
    """
    return JSONResponse(
        status_code=413,
        content={"detail": f"request body larger than {limit // MB} MB"},
    )


class BodySizeLimit:
    """ASGI middleware: refuse request bodies over _MAX_REQUEST_BYTES with a 413.

    A declared Content-Length over the cap is refused before the app runs. A body
    without one (chunked) is counted as it streams in; at the cap the receive raises,
    whatever response the app then tries to send is dropped, and a 413 goes out.
    """

    def __init__(self, app: ASGIApp) -> None:
        """Wrap an ASGI app.

        Args:
            app: the inner ASGI app.
        """
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        """Run the inner app with a counting receive.

        Args:
            scope: ASGI scope.
            receive: ASGI receive.
            send: ASGI send.
        """
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        limit = _MAX_REQUEST_BYTES
        declared = dict(scope["headers"]).get(b"content-length", b"")
        if declared.isdigit() and int(declared) > limit:
            await _too_large_response(limit)(scope, receive, send)
            return

        seen = 0
        over = False
        started = False

        async def counting_receive() -> Message:
            """Receive one message and add its body to the running total.

            Returns:
                The ASGI message.

            Raises:
                _BodyTooLarge: once the running total passes the cap.
            """
            nonlocal seen, over
            message = await receive()
            if message["type"] == "http.request":
                seen += len(message.get("body", b""))
                if seen > limit:
                    over = True
                    raise _BodyTooLarge
            return message

        async def guarded_send(message: Message) -> None:
            """Forward a message unless the body went over the cap.

            Args:
                message: ASGI message.
            """
            nonlocal started
            if over:
                return
            started = True
            await send(message)

        # FastAPI turns a body-parse failure (our _BodyTooLarge included) into its
        # own 400, so the exception rarely reaches here; the `over` flag is what
        # counts: guarded_send drops that 400 and the 413 below goes out instead.
        try:
            await self.app(scope, counting_receive, guarded_send)
        except _BodyTooLarge:
            pass
        if over and not started:
            await _too_large_response(limit)(scope, receive, send)


_MODEL_PATH_PREFIXES = ("/predict/", "/fuse")


def _uses_models(path: str) -> bool:
    """Whether a request path can run a model (and so should hold model slots).

    Args:
        path: request path.

    Returns:
        True for /predict/* and /fuse.
    """
    return path.startswith(_MODEL_PATH_PREFIXES)


class HoldModels:
    """ASGI middleware: a model a request has used stays loaded until that request ends.

    With a short MODEL_IDLE_UNLOAD_S a request that runs the detector, then OCR, could
    otherwise lose a model between its calls. Holds end after the last response byte,
    so streamed responses are covered. Only model endpoints hold, so polling /health,
    /config or /docs never keeps models loaded.
    """

    def __init__(self, app: ASGIApp) -> None:
        """Wrap an ASGI app.

        Args:
            app: the inner ASGI app.
        """
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        """Run the inner app with every model slot held.

        Args:
            scope: ASGI scope.
            receive: ASGI receive.
            send: ASGI send.
        """
        if scope["type"] != "http" or not _uses_models(scope.get("path", "")):
            await self.app(scope, receive, send)
            return
        with request_scope():
            await self.app(scope, receive, send)


if worker:
    app.add_middleware(WorkerRoutes, worker=worker)
else:
    app.add_middleware(HoldModels)
app.add_middleware(BodySizeLimit)

# CORS middleware (added last, so it wraps the 413 too and browsers can read it)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

DEFAULT_DEVICE = os.environ.get("ALPR_DEVICE", "auto")

opts = SimpleNamespace(
    vehicle_weight=os.environ.get(
        "VEHICLE_WEIGHT", "weights/vehicle/vehicle_yolov9s_640_30oct2025.pt"
    ),
    plate_weight=os.environ.get(
        "PLATE_WEIGHT", "weights/plate/plate_yolo12n_640_2025.pt"
    ),
    dsort_weight=os.environ.get("DSORT_WEIGHT", "weights/tracking/deepsort/ckpt.t7"),
    vconf=float(os.environ.get("VEHICLE_CONF", "0.6")),
    pconf=float(os.environ.get("PLATE_CONF", "0.25")),
    plate_imgsz=int(os.environ.get("PLATE_IMGSZ", DEFAULT_PLATE_IMGSZ)),
    ocr_thres=float(os.environ.get("OCR_THRESHOLD", "0.9")),
    ocr_engine=os.environ.get("OCR_ENGINE", "paddle").strip().lower(),
    fpo_model=os.environ.get("FPO_MODEL", "cct-s-v2-global-model"),
    fpo_device=os.environ.get("FPO_DEVICE", "auto"),
    sr_engine=os.environ.get("SR_ENGINE", "none").strip().lower(),
    sr_scale=int(os.environ.get("SR_SCALE", "2")),
    realesrgan_weight=os.environ.get("REALESRGAN_WEIGHT", None),
    device=DEFAULT_DEVICE,
    tracker=parse_tracker_kind(
        os.environ.get("TRACKER"), os.environ.get("USE_DEEPSORT")
    ),
    read_plate=True,
    lang=os.environ.get("LANG", "en"),
    model_idle_s=MODEL_IDLE_S,
    preload=False,
)

if worker is None:
    traffic_service = TrafficAnalysisService(opts)


class BoundingBox(BaseModel):
    x1: float
    y1: float
    x2: float
    y2: float


class VehicleDetection(BaseModel):
    track_id: int
    bbox: BoundingBox
    vehicle_type: Optional[str] = None
    license_plate: Optional[str] = None
    plate_bbox: Optional[BoundingBox] = None
    confidence: Optional[float] = None


class PredictionResponse(BaseModel):
    detections: List[VehicleDetection]
    frame_count: Optional[int] = None


class OCRResult(BaseModel):
    text: str
    confidence: float


class PlateDetectionResult(BaseModel):
    bbox: BoundingBox
    confidence: float
    fpo: OCRResult
    ppocr: OCRResult


class PlatesImageResult(BaseModel):
    filename: str
    plates: List[PlateDetectionResult]


class HealthResponse(BaseModel):
    status: str
    device: str
    models_loaded: bool
    models_resident: Dict[str, bool] = Field(
        default_factory=dict,
        description=(
            "Model slot name to whether its weights are in memory now. False means "
            "not loaded yet, unloaded after MODEL_IDLE_UNLOAD_S idle seconds, or no "
            "inference worker running; the next request that needs it loads it."
        ),
    )
    model_idle_unload_s: float = Field(
        default=0.0,
        description="Idle seconds before a model unloads; 0 means models never unload.",
    )
    tracker: str = Field(
        default="sort",
        description="Active tracker: sort, deepsort or bytetrack (env TRACKER).",
    )
    fpo_device: Optional[str] = Field(
        default=None,
        description=(
            "Where fast-plate-ocr runs, read from its ONNX Runtime session: cuda:N or "
            "cpu. Null until its first load."
        ),
    )
    fpo_cpu_fallback: bool = Field(
        default=False,
        description=(
            "True when fast-plate-ocr was asked for the GPU but ONNX Runtime put it on "
            "the CPU (no CUDA build, or its libraries did not load). Reads still work, "
            "slower."
        ),
    )
    api_pid: Optional[int] = None
    worker_pid: Optional[int] = None


@app.get("/", response_model=dict)
async def root():
    """Describe the service and its endpoints.

    Returns:
        Service name, version and an endpoint map.
    """
    return {
        "service": "Traffic AI - License Plate Recognition",
        "version": "1.0.0",
        "endpoints": {
            "/health": "Health check",
            "/predict/frame": "Process a video frame, stateful tracking (POST)",
            "/predict/batch": "Images/videos/zips -> annotated media or JSON (POST)",
            "/predict/plates/batch": "Plate detect + dual-OCR, annotated (POST)",
            "/predict/plates/auto": "Any plate images -> plate text, image type auto-detected (POST)",
            "/predict/plates/multiframe": "Crops of one plate -> fused plate text (POST)",
            "/predict/plates/video": "Video -> plate text per tracked plate (POST)",
            "/fuse": "Crops of one plate -> restored plate image (POST)",
            "/reset": "Reset tracker (POST)",
        },
    }


@app.get("/health", response_model=HealthResponse, response_model_exclude_unset=True)
async def health():
    """Report service health.

    Returns:
        HealthResponse with status and device.
    """
    if worker:
        return await worker.health(DEFAULT_DEVICE, opts.tracker.value)
    return HealthResponse(
        status="healthy",
        device=str(traffic_service.opts.device),
        models_loaded=True,
        models_resident={
            name: slot.loaded for name, slot in traffic_service.model_slots().items()
        },
        model_idle_unload_s=traffic_service.idle_s or 0.0,
        tracker=traffic_service.tracker_kind.value,
        fpo_device=traffic_service.fpo_device,
        fpo_cpu_fallback=traffic_service.fpo_cpu_fallback,
    )


@app.post("/predict/frame", response_model=PredictionResponse)
async def predict_frame(
    file: UploadFile = File(...), frame_number: Optional[int] = None
):
    """
    Process a video frame and return vehicle detections with license plates.
    Maintains tracking state across frames.

    Args:
        file: Image file representing a video frame
        frame_number: Optional frame number for reference

    Returns:
        JSON with list of detections containing track_id, bbox, vehicle_type, license_plate

    Raises:
        HTTPException: 400 on an undecodable frame, 413 on a file over the cap, 500 on a processing error.
        ImageTooLarge: when the frame is over the pixel cap (answered as 413).
    """
    try:
        raw = await run_in_threadpool(_read_upload, file, _MAX_IMAGE_UPLOAD_BYTES)
        frame = _imdecode(raw)

        if frame is None:
            raise HTTPException(status_code=400, detail="Invalid frame")

        stream = traffic_service.live_stream
        _ = traffic_service.process_frame(frame, stream)

        detections = []
        for track_id, vehicle in stream.vehicles.items():
            bbox_xyxy = vehicle.bbox_xyxy

            detection = VehicleDetection(
                track_id=track_id,
                bbox=BoundingBox(
                    x1=float(bbox_xyxy[0]),
                    y1=float(bbox_xyxy[1]),
                    x2=float(bbox_xyxy[2]),
                    y2=float(bbox_xyxy[3]),
                ),
                vehicle_type=vehicle.vehicle_type if vehicle.vehicle_type else None,
                license_plate=vehicle.plate_number if vehicle.plate_number else None,
                confidence=float(vehicle.ocr_conf) if vehicle.ocr_conf > 0 else None,
            )

            if vehicle.license_plate_bbox is not None:
                plate_bbox = vehicle.license_plate_bbox
                detection.plate_bbox = BoundingBox(
                    x1=float(plate_bbox[0]),
                    y1=float(plate_bbox[1]),
                    x2=float(plate_bbox[2]),
                    y2=float(plate_bbox[3]),
                )

            detections.append(detection)

        return PredictionResponse(detections=detections, frame_count=frame_number)

    except (HTTPException, ImageTooLarge, GpuBusy):
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Processing error: {str(e)}")


_RESET_RESPONSE = {"status": "success", "message": "Tracker reset successfully"}


@app.post("/reset")
async def reset_tracker():
    """Reset the tracking state. Useful when starting a new video or stream.

    With an inference worker, WorkerRoutes forwards POST /reset to the running worker
    before this handler runs. A call that reaches it anyway found no worker, so there
    is no tracker state to clear.

    Returns:
        {status, message}.

    Raises:
        HTTPException: 500 when the reset fails.
    """
    if worker is not None:
        return _RESET_RESPONSE
    try:
        traffic_service.reset()
        return _RESET_RESPONSE
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Reset error: {str(e)}")


@app.get("/config")
async def get_config():
    """Report the active weights, thresholds and engines.

    Returns:
        Configuration dict.
    """
    if worker:
        return worker.config
    return {
        "vehicle_weight": traffic_service.opts.vehicle_weight,
        "plate_weight": traffic_service.opts.plate_weight,
        "device": str(traffic_service.opts.device),
        "vehicle_confidence": traffic_service.opts.vconf,
        "plate_confidence": traffic_service.opts.pconf,
        "ocr_threshold": traffic_service.ocr_thres,
        "ocr_engine": getattr(traffic_service, "ocr_engine_name", "paddle"),
        "sr_engine": getattr(traffic_service, "sr_engine_name", "none"),
        "sr_scale": getattr(traffic_service, "sr_scale", 2),
        "use_deepsort": traffic_service.tracker_kind is TrackerKind.DEEPSORT,
        "tracker": traffic_service.tracker_kind.value,
        "read_plate": traffic_service.read_plate,
        "language": traffic_service.lang,
    }


_IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff", ".gif"}
_VID_EXT = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}

_MAX_ZIP_DEPTH = 2
_MAX_MEMBERS = 500
_MAX_ENTRY_BYTES = 300 * 1024 * 1024
_MAX_TOTAL_BYTES = 2 * 1024 * 1024 * 1024


_VIDEO_NOT_HERE = "video not supported here, use /predict/plates/video"


class ImageTooLarge(ValueError):
    """An image or video frame over MAX_IMAGE_PIXELS; mapped to HTTP 413."""


@app.exception_handler(ImageTooLarge)
async def _image_too_large(request: Request, exc: ImageTooLarge) -> JSONResponse:
    """Answer an oversized image or video frame with a 413.

    Args:
        request: the request.
        exc: the error.

    Returns:
        JSONResponse with status 413.
    """
    return JSONResponse(status_code=413, content={"detail": str(exc)})


@app.exception_handler(GpuBusy)
async def _gpu_busy(request: Request, exc: GpuBusy) -> JSONResponse:
    """Answer a model load the GPU cannot take now with a 503 and Retry-After.

    Args:
        request: the request.
        exc: the error.

    Returns:
        JSONResponse with status 503.
    """
    return JSONResponse(
        status_code=503,
        content={"detail": str(exc)},
        headers={"Retry-After": str(exc.retry_after)},
    )


def _pixels_message() -> str:
    """Name the pixel cap for an error message.

    Returns:
        e.g. 'image larger than 100 MP'.
    """
    return f"image larger than {MAX_IMAGE_PIXELS / 1e6:g} MP"


def _check_upload(up: UploadFile, limit: int) -> None:
    """Refuse an uploaded file over `limit` bytes without reading it.

    The multipart parser already spooled it, so seek/tell gives the size.

    Args:
        up: the upload.
        limit: cap in bytes.

    Raises:
        HTTPException: 413 when the file is over the cap.
    """
    f = up.file
    f.seek(0, os.SEEK_END)
    size = f.tell()
    f.seek(0)
    if size > limit:
        raise HTTPException(
            status_code=413,
            detail=f"{up.filename or 'file'}: larger than {limit // MB} MB",
        )


def _read_upload(up: UploadFile, limit: int) -> bytes:
    """Read an uploaded file after checking it against `limit`.

    Args:
        up: the upload.
        limit: cap in bytes.

    Returns:
        file bytes.
    """
    _check_upload(up, limit)
    return up.file.read()


def _imdecode(raw: bytes) -> Optional[np.ndarray]:
    """Decode image bytes to BGR under OpenCV's pixel cap.

    Args:
        raw: encoded image bytes.

    Returns:
        BGR image, or None when the bytes are not an image.

    Raises:
        ImageTooLarge: when the image declares more pixels than the cap.
    """
    try:
        return cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    except cv2.error as e:
        if "CV_IO_MAX_IMAGE_PIXELS" in str(e):
            raise ImageTooLarge(_pixels_message()) from e
        return None


def _frames(cap: cv2.VideoCapture, first: np.ndarray) -> Iterator[np.ndarray]:
    """Yield decoded frames one at a time, at most _MAX_VIDEO_FRAMES.

    Args:
        cap: an opened capture, already past `first`.
        first: the first decoded frame.

    Yields:
        np.ndarray: BGR frames.

    Raises:
        ImageTooLarge: when a frame is over the pixel cap.
    """
    frame = first
    for _ in range(_MAX_VIDEO_FRAMES):
        if frame.shape[0] * frame.shape[1] > MAX_IMAGE_PIXELS:
            raise ImageTooLarge(_pixels_message())
        yield frame
        ok, frame = cap.read()
        if not ok:
            return


@contextlib.contextmanager
def _video_reader(
    src: bytes | typing.BinaryIO,
) -> Iterator[Optional[Iterator[np.ndarray]]]:
    """Open video bytes or a file object and stream its frames.

    Frames are decoded lazily, one at a time, so memory stays at one frame
    whatever the length (a list of 9000 1080p frames is 56 GB). The temp file and
    the capture are released when the block exits.

    Args:
        src: video bytes, or a binary file object (an upload's spooled file).

    Yields:
        Optional[Iterator[np.ndarray]]: the frame stream, or None when nothing decodes.

    Raises:
        ImageTooLarge: when the declared frame size is over the pixel cap.
    """
    with tempfile.NamedTemporaryFile(suffix=".mp4") as tmp:
        if isinstance(src, (bytes, bytearray)):
            tmp.write(src)
        else:
            shutil.copyfileobj(src, tmp)
        tmp.flush()
        cap = cv2.VideoCapture(tmp.name)
        try:
            w = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
            h = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
            if w * h > MAX_IMAGE_PIXELS:
                raise ImageTooLarge(_pixels_message())
            ok, first = cap.read()
            yield _frames(cap, first) if ok and first is not None else None
        finally:
            cap.release()


def _expand_one(
    name: str,
    raw: bytes,
    depth: int = 0,
    budget: Optional[dict] = None,
    images_only: bool = False,
) -> Iterator[tuple]:
    """Expand one uploaded file into decoded images and videos, one at a time.

    Zips are extracted recursively under hard depth/count/size caps (zip-bomb
    guard); unknown extensions are sniffed by trying image- then video-decode.
    A video item's frames stream from a temp file that lives only until the
    consumer asks for the next item, so consume each item before advancing.

    Args:
        name: file name, used for the extension and as the source name.
        raw: file bytes.
        depth: current zip nesting depth.
        budget: running {bytes, members} totals shared across one request.
        images_only: never decode video; anything that is not an image yields
            an 'error' item instead.

    Yields:
        tuple: (source_name, kind, payload), kind 'image' (ndarray), 'video' (frame
        iterator), or 'error' (message). Errors are yielded only with images_only;
        otherwise unreadable inputs are logged and skipped.
    """
    if budget is None:
        budget = {"bytes": 0, "members": 0}

    ext = os.path.splitext(name)[1].lower()
    if ext == ".zip":
        if depth >= _MAX_ZIP_DEPTH:
            logger.warning("zip nesting too deep, skipping %s", name)
            return
        try:
            zf = zipfile.ZipFile(io.BytesIO(raw))
        except Exception:
            return
        for info in zf.infolist():
            if info.is_dir():
                continue
            budget["members"] += 1
            if budget["members"] > _MAX_MEMBERS:
                logger.warning("zip member cap (%d) hit, stopping", _MAX_MEMBERS)
                return
            if info.file_size > _MAX_ENTRY_BYTES:
                logger.warning(
                    "zip member %s too large (%d), skipping",
                    info.filename,
                    info.file_size,
                )
                continue
            budget["bytes"] += info.file_size
            if budget["bytes"] > _MAX_TOTAL_BYTES:
                logger.warning("zip total size cap hit, stopping")
                return
            try:
                member = zf.read(info)
            except Exception as e:
                logger.warning("corrupt zip member %s: %s", info.filename, e)
                if images_only:
                    yield (info.filename, "error", "corrupt zip member")
                continue
            yield from _expand_one(
                info.filename, member, depth + 1, budget, images_only
            )
        return
    try:
        image = _maybe_image(raw, ext)
        if image is not None:
            yield (name, "image", image)
        elif images_only:
            yield (name, "error", _not_an_image_message(name, len(raw), ext))
        elif ext not in _IMG_EXT:
            yield from _maybe_video(name, raw)
    except ImageTooLarge as e:
        logger.warning("skipping %s: %s", name, e)
        if images_only:
            yield (name, "error", str(e))


def _maybe_image(raw: bytes, ext: str) -> Optional[np.ndarray]:
    """Decode raw as an image unless its extension says video.

    Args:
        raw: file bytes.
        ext: lower-case extension with its dot.

    Returns:
        The BGR image, or None when it is a video extension or does not decode.
    """
    return None if ext in _VID_EXT else _imdecode(raw)


def _maybe_video(name: str, raw: bytes) -> Iterator[tuple]:
    """Open raw as a video and yield it as one item when it has readable frames.

    Args:
        name: source name.
        raw: file bytes.

    Yields:
        (name, 'video', frame iterator), nothing when the bytes are not a video.
    """
    with _video_reader(raw) as frames:
        if frames is not None:
            yield (name, "video", frames)


def _not_an_image_message(name: str, size: int, ext: str) -> str:
    """Explain why an image-only endpoint could not use a file.

    Args:
        name: source name, logged when an image extension fails to decode.
        size: byte count, logged with it.
        ext: lower-case extension with its dot.

    Returns:
        The message for the error item.
    """
    if ext in _IMG_EXT:
        logger.warning("could not decode %s (%d bytes)", name, size)
        return "could not decode image"
    if ext in _VID_EXT:
        return _VIDEO_NOT_HERE
    return "not an image; videos go to /predict/plates/video"

def _expand_inputs(uploads: list) -> Iterator[tuple]:
    """Expand every upload of a request, lazily, under one shared zip budget.

    Args:
        uploads: UploadFile list.

    Yields:
        tuple: _expand_one items.
    """
    budget = {"bytes": 0, "members": 0}
    for up in uploads:
        raw = _read_upload(up, _MAX_FILE_UPLOAD_BYTES)
        yield from _expand_one(up.filename or "file", raw, 0, budget)


def _vehicle_entry(track_id, vehicle):
    b = vehicle.bbox_xyxy
    entry = {
        "track_id": int(track_id),
        "vehicle_type": vehicle.vehicle_type or None,
        "license_plate": vehicle.plate_number or None,
        "confidence": float(vehicle.ocr_conf) if vehicle.ocr_conf > 0 else None,
        "bbox": {
            "x1": float(b[0]),
            "y1": float(b[1]),
            "x2": float(b[2]),
            "y2": float(b[3]),
        },
        "plate_bbox": None,
    }
    if vehicle.license_plate_bbox is not None:
        pb = vehicle.license_plate_bbox
        entry["plate_bbox"] = {
            "x1": float(pb[0]),
            "y1": float(pb[1]),
            "x2": float(pb[2]),
            "y2": float(pb[3]),
        }
    return entry


def _detections_image(img):
    stream = traffic_service.new_stream()
    traffic_service.process_frame(img, stream)
    return [_vehicle_entry(tid, v) for tid, v in stream.vehicles.items()]


def _tracks_video(name: str, frames: Iterator[np.ndarray], stride: int) -> dict:
    """Track vehicles through a frame stream, processing every Nth frame.

    Args:
        name: source name.
        frames: BGR frame stream.
        stride: process every Nth frame.

    Returns:
        {source, kind, n_frames, stride, tracks}.
    """
    stream = traffic_service.new_stream()
    tracks: dict[int, dict] = {}
    n_frames = 0
    for idx, frame in enumerate(frames):
        n_frames += 1
        if idx % stride:
            continue
        traffic_service.process_frame(frame, stream)
        for tid, v in stream.vehicles.items():
            e = tracks.setdefault(int(tid), {"frames_seen": 0})
            e.update(_vehicle_entry(tid, v))
            e["frames_seen"] = e.get("frames_seen", 0) + 1
    return {
        "source": name,
        "kind": "video",
        "n_frames": n_frames,
        "stride": stride,
        "tracks": list(tracks.values()),
    }


def _annotate_video(frames: Iterator[np.ndarray], stride: int) -> bytes:
    """Annotate (detect) every Nth frame of a stream and encode the result as mp4.

    The writer opens on the first frame, so the stream is read once. The temp file
    is unlinked unconditionally, even if annotation raises.

    Args:
        frames: BGR frame stream, non-empty.
        stride: annotate every Nth frame.

    Returns:
        mp4 bytes.
    """
    out_path = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False).name
    vw = None
    try:
        try:
            for idx, frame in enumerate(frames):
                if idx % stride:
                    continue
                if vw is None:
                    h, w = frame.shape[:2]
                    vw = cv2.VideoWriter(
                        out_path, cv2.VideoWriter_fourcc(*"mp4v"), 20, (w, h)
                    )
                vw.write(traffic_service.detect_vehicles_only(frame))
        finally:
            if vw is not None:
                vw.release()
        with open(out_path, "rb") as fh:
            return fh.read()
    finally:
        try:
            os.unlink(out_path)
        except FileNotFoundError:
            pass


@app.post("/predict/batch")
def predict_batch(
    files: List[UploadFile] = File(...),
    format: str = "media",
    frame_stride: int = 1,
):
    """Detect vehicles across one or more files of mixed type → annotated media or JSON.

    Accepts **multiple files** of any mix of: images (jpg/png/bmp/webp/tif/gif/...),
    videos (mp4/avi/mov/mkv/webm/m4v), and **zips** (extracted recursively).
    Unknown extensions are sniffed (image-decode, then video-decode).

    `format=media` (default): annotated JPEG per image, annotated MP4 per video.
      one output → that file; multiple → a zip.
    `format=json`: `{results:[{source, kind, detections|tracks}]}` — no images.
    `frame_stride`: process every Nth video frame (speed vs coverage).

    Args:
        files: uploaded images, videos and zips.
        format: 'media' or 'json'.
        frame_stride: process every Nth video frame.

    Returns:
        JSON results, or a StreamingResponse with the annotated file or zip.

    Raises:
        HTTPException: 400 on a bad format or no decodable input, 500 when nothing was annotated.
    """
    if format not in ("media", "json"):
        raise HTTPException(status_code=400, detail="format must be 'media' or 'json'")
    stride = max(1, frame_stride)

    n_inputs = 0
    if format == "json":
        results = []
        for name, kind, payload in _expand_inputs(files):
            n_inputs += 1
            try:
                if kind == "image":
                    results.append(
                        {
                            "source": name,
                            "kind": "image",
                            "detections": _detections_image(payload),
                        }
                    )
                else:
                    results.append(_tracks_video(name, payload, stride))
            except ImageTooLarge as e:
                logger.warning("Skipping %s: %s", name, e)
        if not results:
            raise HTTPException(
                status_code=400, detail="no decodable images/videos in upload"
            )
        return {"results": results}

    outputs: list[tuple[str, bytes, str]] = []
    for name, kind, payload in _expand_inputs(files):
        n_inputs += 1
        stem = pathlib.PurePosixPath(name.replace("\\", "/")).stem or "out"
        try:
            if kind == "image":
                ok, buf = cv2.imencode(
                    ".jpg", traffic_service.detect_vehicles_only(payload)
                )
                if ok:
                    outputs.append((f"{stem}_pred.jpg", buf.tobytes(), "image/jpeg"))
            else:
                outputs.append(
                    (f"{stem}_pred.mp4", _annotate_video(payload, stride), "video/mp4")
                )
        except GpuBusy:
            raise
        except Exception as e:
            logger.warning("Skipping %s: %s", name, e)

    if not n_inputs:
        raise HTTPException(
            status_code=400, detail="no decodable images/videos in upload"
        )
    if not outputs:
        raise HTTPException(status_code=500, detail="annotation produced no output")

    if len(outputs) == 1:
        fn, data, mt = outputs[0]
        return StreamingResponse(
            io.BytesIO(data),
            media_type=mt,
            headers={"Content-Disposition": f'attachment; filename="{fn}"'},
        )

    zip_buf = io.BytesIO()
    seen: dict[str, int] = {}
    with zipfile.ZipFile(zip_buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for fn, data, _ in outputs:
            n = seen.get(fn, 0)
            seen[fn] = n + 1
            if n:
                base, ext = fn.rsplit(".", 1)
                fn = f"{base}_{n}.{ext}"
            zf.writestr(fn, data)
    zip_buf.seek(0)
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    return StreamingResponse(
        zip_buf,
        media_type="application/zip",
        headers={"Content-Disposition": f'attachment; filename="predictions_{ts}.zip"'},
    )


@app.post("/predict/plates/batch")
def predict_plates_batch(files: List[UploadFile] = File(...)):
    """
    Detect license plates in one or more images and return annotated output.

    Each plate crop is run through fast-plate-ocr and PPOCRv6-medium. The
    full image is returned annotated with plate bboxes and both OCR results
    as text labels.

    Single image → image/jpeg. Multiple images → application/zip.
    Invalid images are skipped; all invalid → HTTP 400.
    Both OCR engines are lazily initialised on the first call.

    Args:
        files: uploaded images.

    Returns:
        StreamingResponse: annotated JPEG, or a zip for several images.

    Raises:
        HTTPException: 400 when no image could be processed.
    """
    results: list[tuple[str, bytes]] = []

    for upload in files:
        try:
            frame = _imdecode(_read_upload(upload, _MAX_IMAGE_UPLOAD_BYTES))
        except ImageTooLarge as e:
            logger.warning("Skipping %s: %s", upload.filename, e)
            frame = None
        raw_name = (
            pathlib.PurePosixPath((upload.filename or "").replace("\\", "/")).name
            or f"image_{len(results)}.jpg"
        )
        if not raw_name.lower().endswith((".jpg", ".jpeg")):
            base = raw_name.rsplit(".", 1)[0] if "." in raw_name else raw_name
            raw_name = base + ".jpg"
        if frame is None:
            continue
        try:
            plates = traffic_service.detect_plates_dual_ocr(frame)
            annotated = frame.copy()
            for p in plates:
                b = p["bbox"]
                x1, y1, x2, y2 = b["x1"], b["y1"], b["x2"], b["y2"]
                cv2.rectangle(annotated, (x1, y1), (x2, y2), (255, 100, 0), 2)
                fpo_text = p["fpo"]["text"] or "-"
                fpo_conf = p["fpo"]["confidence"]
                ppo_text = p["ppocr"]["text"] or "-"
                ppo_conf = p["ppocr"]["confidence"]
                label1 = f"FAST: {fpo_text} ({fpo_conf:.2f})"
                label2 = f"PPO: {ppo_text} ({ppo_conf:.2f})"
                cy = max(y1 - 22, 0)
                cv2.putText(
                    annotated,
                    label1,
                    (x1, cy),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (255, 100, 0),
                    2,
                )
                cv2.putText(
                    annotated,
                    label2,
                    (x1, max(cy - 18, 0)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (255, 100, 0),
                    2,
                )
            ok, buf = cv2.imencode(".jpg", annotated)
            if not ok:
                continue
            results.append((raw_name, buf.tobytes()))
        except GpuBusy:
            raise
        except Exception as e:
            logger.warning("Skipping %s: %s", upload.filename, e)
            continue

    if not results:
        raise HTTPException(status_code=400, detail="No valid images in batch")

    if len(results) == 1:
        return StreamingResponse(io.BytesIO(results[0][1]), media_type="image/jpeg")

    zip_buf = io.BytesIO()
    seen: dict[str, int] = {}
    with zipfile.ZipFile(zip_buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for raw_name, data in results:
            n = seen.get(raw_name, 0)
            seen[raw_name] = n + 1
            entry = raw_name if n == 0 else f"{raw_name.rsplit('.', 1)[0]}_{n}.jpg"
            zf.writestr(entry, data)
    zip_buf.seek(0)
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    return StreamingResponse(
        zip_buf,
        media_type="application/zip",
        headers={"Content-Disposition": f'attachment; filename="plates_{ts}.zip"'},
    )


def _decode_uploads(files: list) -> list:
    """Decode a burst of uploads into BGR images, skipping undecodable ones.

    The whole burst is held at once, so its decoded total is capped as well as
    each image (up to 1000 files of 100 MP would otherwise all fit the per-image caps).

    Args:
        files: UploadFile list.

    Returns:
        BGR ndarrays.

    Raises:
        HTTPException: 413 when the decoded burst passes _MAX_BURST_DECODED_BYTES.
    """
    crops = []
    held_decoded_bytes = 0
    for up in files:
        arr = _imdecode(_read_upload(up, _MAX_IMAGE_UPLOAD_BYTES))
        if arr is None:
            continue
        held_decoded_bytes += arr.nbytes
        if held_decoded_bytes > _MAX_BURST_DECODED_BYTES:
            raise HTTPException(
                status_code=413,
                detail=f"burst over {_MAX_BURST_DECODED_BYTES // MB} MB decoded; "
                "send plate crops, not whole images",
            )
        crops.append(arr)
    return crops


def _dual_ocr(crop: np.ndarray) -> tuple:
    """Run fast-plate-ocr and PP-OCRv6 on a BGR image.

    Args:
        crop: BGR plate crop or whole image.

    Returns:
        (fast, ppocr) dicts, each {text, confidence}.
    """
    fpo_text, fpo_conf = traffic_service._ocr_plates_fpo(crop)
    ppo_text, ppo_conf = traffic_service._ocr_plates_ppocr(crop)
    return (
        {"text": fpo_text, "confidence": float(fpo_conf)},
        {"text": ppo_text, "confidence": float(ppo_conf)},
    )


@app.post("/predict/plates/multiframe")
def predict_plates_multiframe(
    files: List[UploadFile] = File(...),
    engine: str = "mflpr2",
    scale: int = Query(1, ge=1, le=MAX_SCALE),
    max_frames: int = Query(32, ge=1, le=MAX_FUSION_FRAMES),
):
    """Fuse a burst of one plate's crops, then dual-OCR the restored plate.

    Args:
        files: crops of one plate.
        engine: fusion engine, 'mflpr2' or 'eott'.
        scale: fusion upscale factor.
        max_frames: keep at most this many evenly spaced crops.

    Returns:
        {engine, frames_used, fast, ppocr, plate}.

    Raises:
        HTTPException: 400 on a bad engine, no decodable crop or a fusion limit, 503 when fusion is unavailable.
    """
    if engine not in ("mflpr2", "eott"):
        raise HTTPException(status_code=400, detail=f"unknown engine: {engine!r}")
    crops = _decode_uploads(files)
    if not crops:
        raise HTTPException(status_code=400, detail="no valid plate crops")
    crops = select_burst_window(crops, max_frames)
    crops = resize_burst_to_common(crops)
    try:
        restored = fusion_fuse(crops, engine=engine, scale=scale)
    except FusionInputError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except FusionUnavailable as e:
        raise HTTPException(status_code=503, detail=str(e))
    fast, ppocr = _dual_ocr(restored)
    return {
        "engine": engine,
        "frames_used": len(crops),
        "fast": fast,
        "ppocr": ppocr,
        "plate": pick_plate(fast["text"], ppocr["text"]),
    }


def _read_dict(r: PlateRead) -> dict:
    """Serialise one PlateRead for the JSON response.

    Args:
        r: plate reading.

    Returns:
        {plate, bbox, detector_confidence, fast, ppocr}.
    """
    return {
        "plate": r.plate,
        "bbox": r.bbox,
        "detector_confidence": r.detector_confidence,
        "fast": r.fast,
        "ppocr": r.ppocr,
    }


def _closeup_reads(img: np.ndarray) -> list:
    """Whole-image dual OCR: the reader for close-up or tightly cropped plates.

    Args:
        img: BGR image.

    Returns:
        One PlateRead with no bbox.
    """
    fast, ppocr = _dual_ocr(img)
    return [PlateRead(read_plate(fast, ppocr), fast, ppocr)]


def _scene_reads(img: np.ndarray) -> list:
    """Plate detection + dual OCR per crop: the reader for vehicles in a scene.

    Args:
        img: BGR image.

    Returns:
        One PlateRead per detected plate box.
    """
    return [
        PlateRead(
            read_plate(p["fpo"], p["ppocr"]),
            p["fpo"],
            p["ppocr"],
            p["bbox"],
            float(p["confidence"]),
        )
        for p in traffic_service.detect_plates_dual_ocr(img)
    ]


def _auto_one(name: str, img: np.ndarray) -> dict:
    """Route one image to the right reader and build its result item.

    Args:
        name: source file name.
        img: BGR image.

    Returns:
        Result item {source, type, plate, fallback, vehicles, plates, seconds}.
    """
    t0 = time.perf_counter()
    n_vehicles = traffic_service.count_vehicles(img)
    routed = route_plate(
        n_vehicles,
        img.shape[0] * img.shape[1],
        lambda: _closeup_reads(img),
        lambda: _scene_reads(img),
    )
    secs = round(time.perf_counter() - t0, 2)
    logger.info(
        "plates/auto source=%s type=%s fallback=%s vehicles=%d plate_found=%s sec=%.2f",
        name,
        routed.type,
        routed.fallback,
        n_vehicles,
        bool(routed.plate),
        secs,
    )
    return {
        "source": name,
        "type": routed.type,
        "plate": routed.plate,
        "fallback": routed.fallback,
        "vehicles": n_vehicles,
        "plates": [_read_dict(r) for r in routed.plates],
        "seconds": secs,
    }


_AUTO_BUDGET_ERROR = (
    f"over {_MAX_AUTO_DECODED_BYTES // MB} MB of decoded images in one request; "
    "send fewer images per request"
)


def _auto_inputs(files: list) -> list:
    """Decode uploads for /predict/plates/auto, keeping upload order.

    Zips are expanded like /predict/batch. Videos, top-level or inside a zip, are
    never decoded: they get an error item pointing at /predict/plates/video.

    Args:
        files: UploadFile list.

    Returns:
        (source_name, BGR image or None, error or None) tuples.
    """
    out = []
    budget = {"bytes": 0, "members": 0}
    held_decoded_bytes = 0
    for up in files:
        name = up.filename or "file"
        raw = _read_upload(up, _MAX_FILE_UPLOAD_BYTES)
        n_items = 0
        for src, kind, payload in _expand_one(name, raw, 0, budget, images_only=True):
            n_items += 1
            if kind != "image":
                out.append((src, None, payload))
                continue
            held_decoded_bytes += payload.nbytes
            if held_decoded_bytes > _MAX_AUTO_DECODED_BYTES:
                out.append((src, None, _AUTO_BUDGET_ERROR))
                continue
            out.append((src, payload, None))
        if not n_items:
            logger.warning("plates/auto could not decode %s (%d bytes)", name, len(raw))
            out.append((name, None, "could not decode image"))
    return out


@app.post("/predict/plates/auto")
def predict_plates_auto(
    files: List[UploadFile] = File(...),
    same_plate: bool = False,
):
    """Read plates from any images, without saying whether they are close-ups or scenes.

    Per image: plate detection + crop OCR first; whole-image OCR only when no crop
    reads a plate (skipped at 3+ vehicles), or to check a large plate box on an
    image with no vehicle (a close-up). `fallback: true` means the whole-image read
    was used, which is normal for close-ups. `same_plate=true` treats all images as
    crops of one plate and fuses them into a single reading.

    Returns `{results: [...]}` in upload order. Undecodable files and videos get
    `{source, type: "error", error}` items; all files undecodable -> 400.

    Args:
        files: plate images, close-ups or scenes, or zips of them.
        same_plate: fuse all images into one reading of one plate.

    Returns:
        {results: [item per image]}, or one 'fused' item when same_plate.

    Raises:
        HTTPException: 400 when no image decodes or same_plate breaks a fusion limit, 503 when same_plate fusion is unavailable.
    """
    inputs = _auto_inputs(files)
    images = [(n, img) for n, img, err in inputs if err is None]
    if not images:
        raise HTTPException(status_code=400, detail="no decodable images in upload")

    if same_plate and len(images) > 1:
        crops = fit_burst_to_pixels(
            resize_burst_to_common(select_burst_window([img for _, img in images], 32)),
            MAX_FUSED_PIXELS,
        )
        try:
            restored = fusion_fuse(crops, engine="mflpr2", scale=1)
        except FusionInputError as e:
            raise HTTPException(status_code=400, detail=str(e))
        except FusionUnavailable as e:
            raise HTTPException(status_code=503, detail=str(e))
        (read,) = _closeup_reads(restored)
        return {
            "results": [
                {
                    "source": ",".join(n for n, _ in images),
                    "type": "fused",
                    "plate": read.plate,
                    "fallback": False,
                    "vehicles": None,
                    "frames_used": len(crops),
                    "plates": [_read_dict(read)],
                }
            ]
            + [
                {"source": n, "type": "error", "error": err}
                for n, _, err in inputs
                if err is not None
            ]
        }

    results = []
    for name, img, err in inputs:
        if err is not None:
            results.append({"source": name, "type": "error", "error": err})
            continue
        try:
            results.append(_auto_one(name, img))
        except GpuBusy:
            raise
        except Exception:
            logger.exception("plates/auto failed on %s", name)
            results.append(
                {
                    "source": name,
                    "type": "error",
                    "error": "processing failed, see server log",
                }
            )
    return {"results": results}


@app.post("/fuse")
def fuse_plates(
    files: List[UploadFile] = File(...),
    engine: str = "mflpr2",
    scale: int = Query(1, ge=1, le=MAX_SCALE),
):
    """Multi-frame plate fusion (image-only, no OCR). Returns a restored plate PNG.

    Mirrors the former fusion sidecar's POST /fuse, now served in-process on the
    same port. N ordered same-size plate crops -> one restored plate (BGR PNG).

    Args:
        files: crops of one plate.
        engine: fusion engine, 'mflpr2' or 'eott'.
        scale: fusion upscale factor.

    Returns:
        StreamingResponse with the restored plate PNG.

    Raises:
        HTTPException: 400 on a bad engine, no decodable frame or a fusion limit, 500 when fusion or encoding fails.
    """
    if engine not in ("mflpr2", "eott"):
        raise HTTPException(status_code=400, detail=f"unknown engine: {engine!r}")
    crops = _decode_uploads(files)
    if not crops:
        raise HTTPException(status_code=400, detail="no decodable frames")
    try:
        out = fusion_fuse(crops, engine=engine, scale=scale)
    except FusionInputError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except FusionUnavailable as e:
        raise HTTPException(status_code=503, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"{engine} failed: {e}")
    ok, buf = cv2.imencode(".png", out)
    if not ok:
        raise HTTPException(status_code=500, detail="png encode failed")
    return StreamingResponse(io.BytesIO(buf.tobytes()), media_type="image/png")


_MAX_VIDEO_FRAMES = 9000


@app.post("/predict/plates/video")
def predict_plates_video(
    file: UploadFile = File(...),
    engine: str = "mflpr2",
    scale: int = Query(1, ge=1, le=MAX_SCALE),
    min_frames: int = Query(8, ge=1),
    max_frames: int = Query(32, ge=1, le=MAX_FUSION_FRAMES),
):
    """Detect and track plates across a video, fuse each track's burst, dual-OCR it.

    Args:
        file: video upload.
        engine: fusion engine, 'mflpr2' or 'eott'.
        scale: fusion upscale factor.
        min_frames: drop tracks with fewer plate crops than this.
        max_frames: keep at most this many crops per track.

    Returns:
        [{track_id, n_frames, engine, fast, ppocr, plate}].

    Raises:
        HTTPException: 400 on a bad engine, undecodable video or a fusion limit, 503 when fusion is unavailable.
    """
    if engine not in ("mflpr2", "eott"):
        raise HTTPException(status_code=400, detail=f"unknown engine: {engine!r}")
    _check_upload(file, _MAX_FILE_UPLOAD_BYTES)
    with _video_reader(file.file) as frames:
        if frames is None:
            raise HTTPException(status_code=400, detail="could not decode video")
        bursts = traffic_service.collect_plate_bursts(
            frames,
            traffic_service.new_stream(),
            min_frames=min_frames,
            max_frames=max_frames,
        )

    results = []
    for track_id, crops in bursts.items():
        crops = resize_burst_to_common(crops)
        try:
            restored = fusion_fuse(crops, engine=engine, scale=scale)
        except FusionInputError as e:
            results.append(
                {
                    "track_id": int(track_id),
                    "n_frames": len(crops),
                    "engine": engine,
                    "fast": None,
                    "ppocr": None,
                    "plate": "",
                    "error": str(e),
                }
            )
            continue
        except FusionUnavailable as e:
            raise HTTPException(status_code=503, detail=str(e))
        fast, ppocr = _dual_ocr(restored)
        results.append(
            {
                "track_id": int(track_id),
                "n_frames": len(crops),
                "engine": engine,
                "fast": fast,
                "ppocr": ppocr,
                "plate": pick_plate(fast["text"], ppocr["text"]),
            }
        )
    return results


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        app,
        host=os.environ.get("HOST", "0.0.0.0"),
        port=int(os.environ.get("PORT", "7862")),
        log_level="info",
    )
