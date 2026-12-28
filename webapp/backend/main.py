import asyncio
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import StreamingResponse, Response
from pathlib import Path
import cv2
import numpy as np
import json
from types import SimpleNamespace
from typing import Dict, Optional, Set
from urllib.parse import urlsplit
from threading import Lock
from tracking.tracker_kind import TrackerKind
from utils.idle_model import optional_seconds
from utils.traffic_analysis import StreamState, TrafficAnalysisService
import os
from typing import List
import av
from aiortc import RTCPeerConnection, RTCSessionDescription, VideoStreamTrack
from aiortc.mediastreams import MediaStreamError
from webapp.backend.dashboard_api import router as dashboard_router

DEFAULT_DEVICE = os.environ.get("ALPR_DEVICE", "auto")

app = FastAPI()

app.include_router(dashboard_router)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

BASE_DIR = Path(__file__).resolve().parent.parent
STATIC_DIR = BASE_DIR / "frontend"
REPO_ROOT = BASE_DIR.parent
CAMERA_CONFIG_PATH = REPO_ROOT / "webapp" / "rtsp_url.json"
VEHICLE_WEIGHTS_DIR = REPO_ROOT / "weights"
VEHICLE_WEIGHT_EXTENSIONS = {".pt", ".pth"}

opts = SimpleNamespace(
    vehicle_weight=str(REPO_ROOT / "weights" / "vehicle" / "vehicle_yolo11s_640_30oct2025.pt"),
    plate_weight=str(REPO_ROOT / "weights" / "plate" / "plate_yolo12n_640_2025.pt"),
    dsort_weight=str(REPO_ROOT / "weights" / "tracking" / "deepsort" / "ckpt.t7"),
    vconf=0.6,
    pconf=0.25,
    ocr_thres=0.8,
    device=DEFAULT_DEVICE,
    tracker=TrackerKind.SORT,
    read_plate=True,
    lang="en",
    model_idle_s=optional_seconds(os.environ.get("MODEL_IDLE_UNLOAD_S")),
    preload=os.environ.get("MODEL_PRELOAD", "true").lower() == "true",
)
traffic_service = TrafficAnalysisService(opts)
ALPR_PROCESS_LOCK = Lock()
peer_connections: Set[RTCPeerConnection] = set()
peer_tracks: Dict[RTCPeerConnection, List["ALPRWebRTCVideoTrack"]] = {}


def _find_vehicle_weights() -> List[Path]:
    if not VEHICLE_WEIGHTS_DIR.exists():
        return []
    weights: List[Path] = []
    for path in VEHICLE_WEIGHTS_DIR.rglob("*"):
        if not path.is_file():
            continue
        if path.suffix.lower() not in VEHICLE_WEIGHT_EXTENSIONS:
            continue
        if "vehicle" not in path.stem.lower():
            continue
        try:
            path.relative_to(VEHICLE_WEIGHTS_DIR)
        except ValueError:
            continue
        weights.append(path)
    weights.sort()
    return weights


def _serialize_weight_path(path: Path) -> dict:
    try:
        rel_path = path.relative_to(VEHICLE_WEIGHTS_DIR)
    except ValueError:
        rel_path = path
    label = path.stem.replace("_", " ").title()
    return {
        "label": label,
        "filename": path.name,
        "path": rel_path.as_posix(),
    }


class SessionStream:
    """Tracking state of one open camera session."""

    def __init__(self) -> None:
        """Start empty; the first processed frame creates the stream."""
        self._detector: Optional[object] = None
        self._stream: Optional[StreamState] = None

    def current(self) -> StreamState:
        """This session's stream, started over after a vehicle model swap.

        set_vehicle_weight replaces traffic_service.vehicle_detector, so a new
        detector object means a swap. Call under ALPR_PROCESS_LOCK.

        Returns:
            The stream to pass to process_frame.
        """
        if self._detector is not traffic_service.vehicle_detector:
            self._detector = traffic_service.vehicle_detector
            self._stream = traffic_service.new_stream()
        return self._stream


def gen_frames(
    url: str,
    process: bool = False,
    vconf: Optional[float] = None,
    pconf: Optional[float] = None,
    read_plate: Optional[bool] = None,
):
    cap = cv2.VideoCapture(url)
    session = SessionStream()
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if process:
            with ALPR_PROCESS_LOCK:
                if read_plate is not None:
                    traffic_service.read_plate = bool(read_plate)
                    setattr(traffic_service.opts, "read_plate", bool(read_plate))
                if vconf is not None:
                    traffic_service.opts.vconf = float(vconf)
                if pconf is not None:
                    traffic_service.opts.pconf = float(pconf)
                frame = traffic_service.process_frame(frame, session.current())
        _, buffer = cv2.imencode('.jpg', frame)
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')
    cap.release()


class ALPRWebRTCVideoTrack(VideoStreamTrack):
    kind = "video"

    def __init__(
        self,
        *,
        url: str,
        process: bool,
        vconf: Optional[float],
        pconf: Optional[float],
        read_plate: Optional[bool],
    ):
        super().__init__()
        self._url = url
        self._session = SessionStream()
        self._process = process
        self._vconf = float(vconf) if vconf is not None else None
        self._pconf = float(pconf) if pconf is not None else None
        if read_plate is None:
            self._read_plate: Optional[bool] = None
        else:
            self._read_plate = bool(read_plate)
        self._cap = cv2.VideoCapture(url)
        if not self._cap or not self._cap.isOpened():
            self.close()
            raise ValueError("Unable to open video source")
        self._closed = False

    def _read_frame(self) -> Optional[np.ndarray]:
        if self._cap is None:
            return None
        ret, frame = self._cap.read()
        if not ret or frame is None:
            return None
        return frame

    async def recv(self) -> av.VideoFrame:
        if self._closed:
            raise MediaStreamError("Video track already closed")

        loop = asyncio.get_running_loop()
        frame = await loop.run_in_executor(None, self._read_frame)

        if frame is None:
            self.close()
            raise MediaStreamError("Stream ended or failed to decode frame")

        if self._process:
            with ALPR_PROCESS_LOCK:
                if self._read_plate is not None:
                    traffic_service.read_plate = self._read_plate
                    setattr(traffic_service.opts, "read_plate", self._read_plate)
                if self._vconf is not None:
                    traffic_service.opts.vconf = self._vconf
                if self._pconf is not None:
                    traffic_service.opts.pconf = self._pconf
                frame = traffic_service.process_frame(frame, self._session.current())

        pts, time_base = await self.next_timestamp()
        video_frame = av.VideoFrame.from_ndarray(frame, format="bgr24")
        video_frame.pts = pts
        video_frame.time_base = time_base
        return video_frame

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._cap is not None:
            try:
                self._cap.release()
            finally:
                self._cap = None
        super().stop()


async def _cleanup_peer_connection(pc: RTCPeerConnection) -> None:
    if pc in peer_connections:
        peer_connections.remove(pc)
    for sender in pc.getSenders():
        track = getattr(sender, "track", None)
        if isinstance(track, ALPRWebRTCVideoTrack):
            track.close()
    for track in peer_tracks.pop(pc, []):
        track.close()
    await pc.close()


# FFmpeg picks its protocol from the URL scheme, so allowing only these schemes
# keeps it off local files (paths, file:), pseudo-protocols (concat:, subfile:)
# and http(s), which reaches internal services and HLS playlists.
STREAM_SCHEMES = {"rtsp", "rtsps"}


def _load_camera_presets() -> Dict[str, str]:
    """Read the label -> RTSP URL presets.

    Returns:
        {label: url}.

    Raises:
        HTTPException: 404 when the file is missing, 500 when it is not a JSON mapping.
    """
    try:
        with open(CAMERA_CONFIG_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
    except FileNotFoundError as exc:  # pragma: no cover
        raise HTTPException(status_code=404, detail="Camera preset file missing") from exc
    except json.JSONDecodeError as exc:  # pragma: no cover
        raise HTTPException(status_code=500, detail="Camera preset file invalid") from exc
    if not isinstance(data, dict):
        raise HTTPException(status_code=500, detail="Camera preset file must be a mapping")
    return {str(k): str(v) for k, v in data.items()}


def resolve_stream_url(source: str) -> str:
    """Turn what the browser sent into the URL OpenCV may open.

    A preset label maps to its URL from rtsp_url.json (the browser never sees it).
    Anything else must be an rtsp:// or rtsps:// URL with a host.

    Args:
        source: a preset label or a camera URL.

    Returns:
        The URL to open.

    Raises:
        HTTPException: 400 for anything that is neither.
    """
    source = (source or "").strip()
    try:
        presets = _load_camera_presets()
    except HTTPException:
        presets = {}
    if source in presets:
        return presets[source]
    if any(ord(c) < 32 or c.isspace() for c in source):
        raise HTTPException(status_code=400, detail="Stream URL must not contain spaces or control characters")
    parts = urlsplit(source)
    # Exact lowercase: FFmpeg matches protocol names case-sensitively, so
    # "RTSP://x" would not be rtsp to it.
    if not source.startswith(tuple(f"{s}://" for s in STREAM_SCHEMES)) or not parts.hostname:
        raise HTTPException(
            status_code=400,
            detail="Stream source must be a camera preset or an rtsp:// / rtsps:// URL",
        )
    return source


@app.get("/api/video")
def video_stream(url: str):
    url = resolve_stream_url(url)
    return StreamingResponse(gen_frames(url, False), media_type="multipart/x-mixed-replace; boundary=frame")


@app.get("/api/alpr_stream")
def alpr_stream(
    url: str,
    vconf: Optional[float] = None,
    pconf: Optional[float] = None,
    read_plate: Optional[bool] = None,
):
    url = resolve_stream_url(url)
    return StreamingResponse(
        gen_frames(url, True, vconf=vconf, pconf=pconf, read_plate=read_plate),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )


def _parse_optional_float(value: Optional[object], field: str) -> Optional[float]:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        raise HTTPException(status_code=400, detail=f"Invalid {field} value")


def _parse_optional_bool(value: Optional[object], field: str) -> Optional[bool]:
    if value is None or value == "":
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"true", "1", "yes", "on"}:
            return True
        if lowered in {"false", "0", "no", "off"}:
            return False
    if isinstance(value, (int, float)):
        return bool(value)
    raise HTTPException(status_code=400, detail=f"Invalid {field} value")


@app.post("/api/webrtc/offer")
async def webrtc_offer(payload: dict):
    url = (payload.get("url") or "").strip()
    if not url:
        raise HTTPException(status_code=400, detail="Stream URL is required")
    url = resolve_stream_url(url)

    mode = (payload.get("mode") or "alpr").strip().lower()
    process = mode != "preview"

    offer_sdp = payload.get("sdp")
    offer_type = payload.get("type")
    if not offer_sdp or not offer_type:
        raise HTTPException(status_code=400, detail="SDP offer is required")

    if offer_type != "offer":
        raise HTTPException(status_code=400, detail="SDP type must be 'offer'")

    vconf = _parse_optional_float(payload.get("vconf"), "vconf")
    pconf = _parse_optional_float(payload.get("pconf"), "pconf")
    read_plate = _parse_optional_bool(payload.get("read_plate"), "read_plate")

    try:
        track = ALPRWebRTCVideoTrack(
            url=url,
            process=process,
            vconf=vconf,
            pconf=pconf,
            read_plate=read_plate,
        )
    except HTTPException:
        raise
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:  # pragma: no cover
        raise HTTPException(status_code=500, detail="Failed to initialize video track") from exc

    pc = RTCPeerConnection()
    peer_connections.add(pc)
    peer_tracks[pc] = [track]

    @pc.on("connectionstatechange")
    async def on_connection_state_change() -> None:
        if pc.connectionState in {"failed", "closed", "disconnected"}:
            await _cleanup_peer_connection(pc)

    try:
        await pc.setRemoteDescription(RTCSessionDescription(sdp=offer_sdp, type=offer_type))
        pc.addTrack(track)
        answer = await pc.createAnswer()
        await pc.setLocalDescription(answer)
    except Exception as exc:
        track.close()
        await _cleanup_peer_connection(pc)
        raise HTTPException(status_code=500, detail=f"WebRTC negotiation failed: {exc}") from exc

    return {"sdp": pc.localDescription.sdp, "type": pc.localDescription.type}


@app.post("/api/alpr")
async def alpr(file: UploadFile = File(...)):
    data = await file.read()
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    result = traffic_service.process_frame(img, traffic_service.new_stream())
    _, buffer = cv2.imencode('.jpg', result)
    return Response(content=buffer.tobytes(), media_type="image/jpeg")




@app.get("/api/cameras")
def camera_presets():
    """List camera presets by label; the URLs (with their passwords) stay here.

    Returns:
        {presets: [{label}]}.
    """
    return {"presets": [{"label": label} for label in _load_camera_presets()]}


@app.get("/api/vehicle_models")
def vehicle_models():
    weights = _find_vehicle_weights()
    selected_path = Path(getattr(traffic_service.opts, "vehicle_weight", ""))
    selected_id: Optional[str] = None
    try:
        selected_id = selected_path.relative_to(VEHICLE_WEIGHTS_DIR).as_posix()
    except Exception:
        try:
            resolved = selected_path.resolve()
            selected_id = resolved.relative_to(VEHICLE_WEIGHTS_DIR.resolve()).as_posix()
        except Exception:
            selected_id = selected_path.name or None

    models = [_serialize_weight_path(path) for path in weights]
    return {"models": models, "selected": selected_id}


@app.post("/api/vehicle_models/select")
def select_vehicle_model(payload: dict):
    weight_id = payload.get("weight")
    if not weight_id or not isinstance(weight_id, str):
        raise HTTPException(status_code=400, detail="Field 'weight' is required")

    candidate_path = Path(weight_id)
    if candidate_path.is_absolute():
        try:
            candidate_path = candidate_path.relative_to(VEHICLE_WEIGHTS_DIR)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail="Weight must be inside the weights directory") from exc

    resolved_path = (VEHICLE_WEIGHTS_DIR / candidate_path).resolve()
    try:
        resolved_path.relative_to(VEHICLE_WEIGHTS_DIR.resolve())
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="Invalid weight path") from exc

    if not resolved_path.exists() or not resolved_path.is_file():
        raise HTTPException(status_code=404, detail="Vehicle weight not found")
    if resolved_path.suffix.lower() not in VEHICLE_WEIGHT_EXTENSIONS:
        raise HTTPException(status_code=400, detail="Unsupported weight format")
    if "vehicle" not in resolved_path.stem.lower():
        raise HTTPException(status_code=400, detail="Not a vehicle weight")

    with ALPR_PROCESS_LOCK:
        try:
            traffic_service.set_vehicle_weight(str(resolved_path))
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Failed to load vehicle model: {exc}") from exc

    selected_rel = resolved_path.relative_to(VEHICLE_WEIGHTS_DIR).as_posix()
    return {"selected": selected_rel}





@app.on_event("shutdown")
async def shutdown_webapp() -> None:
    remaining = list(peer_connections)
    for pc in remaining:
        await _cleanup_peer_connection(pc)

# Keep this last so it doesn't intercept /api/* routes
app.mount("/", StaticFiles(directory=STATIC_DIR, html=True), name="static")
