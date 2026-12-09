"""
Copyright (C) 2023 TonAI
Traffic AI Service - FastAPI Backend for License Plate Recognition
"""

from fastapi import FastAPI, File, UploadFile, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from typing import Iterator, List, Optional
import cv2
import io
import logging
import numpy as np
import os
import pathlib
import tempfile
import time
import zipfile
from datetime import datetime, timezone
from types import SimpleNamespace

logger = logging.getLogger(__name__)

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

# Initialize FastAPI
app = FastAPI(
    title="Traffic AI Service",
    description="License Plate Recognition API for vehicle detection and tracking",
    version="1.0.0",
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Default device configuration
DEFAULT_DEVICE = os.environ.get("ALPR_DEVICE", "auto")

# Initialize ALPR Core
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
    # 1280 (not the weight's native 320/640) so small plates in wide/overhead
    # frames still survive downscaling and get detected; override via PLATE_IMGSZ.
    plate_imgsz=int(os.environ.get("PLATE_IMGSZ", "1280")),
    ocr_thres=float(os.environ.get("OCR_THRESHOLD", "0.9")),
    ocr_engine=os.environ.get("OCR_ENGINE", "paddle").strip().lower(),
    fpo_model=os.environ.get("FPO_MODEL", "cct-s-v2-global-model"),
    sr_engine=os.environ.get("SR_ENGINE", "none").strip().lower(),
    sr_scale=int(os.environ.get("SR_SCALE", "2")),
    realesrgan_weight=os.environ.get("REALESRGAN_WEIGHT", None),
    device=DEFAULT_DEVICE,
    deepsort=os.environ.get("USE_DEEPSORT", "false").lower() == "true",
    read_plate=True,
    lang=os.environ.get("LANG", "en"),
)

traffic_service = TrafficAnalysisService(opts)


# Pydantic models for API responses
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


@app.get("/health", response_model=HealthResponse)
async def health():
    """Report service health.

    Returns:
        HealthResponse with status and device.
    """
    return HealthResponse(
        status="healthy", device=str(traffic_service.opts.device), models_loaded=True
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
        HTTPException: 400 on an undecodable frame, 500 on a processing error.
    """
    try:
        # Read frame
        contents = await file.read()
        nparr = np.frombuffer(contents, np.uint8)
        frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        if frame is None:
            raise HTTPException(status_code=400, detail="Invalid frame")

        # Process frame (maintains tracking state)
        _ = traffic_service.process_frame(frame)

        # Extract detections
        detections = []
        for track_id, vehicle in traffic_service.vehicles.items():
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

            # Add plate bbox if available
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

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Processing error: {str(e)}")


@app.post("/reset")
async def reset_tracker():
    """Reset the tracking state. Useful when starting a new video or stream.

    Returns:
        {status, message}.

    Raises:
        HTTPException: 500 when the reset fails.
    """
    try:
        traffic_service.reset()
        return {"status": "success", "message": "Tracker reset successfully"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Reset error: {str(e)}")


@app.get("/config")
async def get_config():
    """Report the active weights, thresholds and engines.

    Returns:
        Configuration dict.
    """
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
        "use_deepsort": traffic_service.deepsort,
        "read_plate": traffic_service.read_plate,
        "language": traffic_service.lang,
    }


_IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff", ".gif"}
_VID_EXT = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}

# Anti-DoS limits for the smart-input expander (zip bombs / oversized media).
_MAX_ZIP_DEPTH = 2  # nested-zip recursion cap
_MAX_MEMBERS = 500  # total files expanded per request
_MAX_ENTRY_BYTES = 300 * 1024 * 1024  # per zip member (uncompressed)
_MAX_TOTAL_BYTES = 2 * 1024 * 1024 * 1024  # summed uncompressed across request


_VIDEO_NOT_HERE = "video not supported here, use /predict/plates/video"


def _expand_one(
    name: str,
    raw: bytes,
    depth: int = 0,
    budget: Optional[dict] = None,
    images_only: bool = False,
) -> Iterator[tuple]:
    """Expand one uploaded file into decoded images and videos.

    Zips are extracted recursively under hard depth/count/size caps (zip-bomb
    guard); unknown extensions are sniffed by trying image- then video-decode.

    Args:
        name: file name, used for the extension and as the source name.
        raw: file bytes.
        depth: current zip nesting depth.
        budget: running {bytes, members} totals shared across one request.
        images_only: never decode video (a full decode holds up to 9000 frames);
            anything that is not an image yields an 'error' item instead.

    Yields:
        tuple: (source_name, kind, payload), kind 'image' (ndarray), 'video' (list of
        frames), or with images_only 'error' (message).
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
            yield from _expand_one(
                info.filename, zf.read(info), depth + 1, budget, images_only
            )
        return
    if images_only:
        arr = None
        if ext not in _VID_EXT:
            arr = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        if arr is not None:
            yield (name, "image", arr)
        elif ext in _IMG_EXT:
            logger.warning("could not decode %s (%d bytes)", name, len(raw))
            yield (name, "error", "could not decode image")
        else:
            yield (
                name,
                "error",
                _VIDEO_NOT_HERE
                if ext in _VID_EXT
                else "not an image; videos go to /predict/plates/video",
            )
        return
    if ext in _IMG_EXT or ext not in _VID_EXT:  # image, or sniff unknown
        arr = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        if arr is not None:
            yield (name, "image", arr)
            return
        if ext in _IMG_EXT:  # named image but undecodable
            return
    if ext in _VID_EXT or ext not in _IMG_EXT:  # video, or sniff unknown
        frames = _read_video_frames(raw)
        if frames:
            yield (name, "video", frames)


def _expand_inputs(uploads):
    budget = {"bytes": 0, "members": 0}
    for up in uploads:
        yield from _expand_one(up.filename or "file", up.file.read(), 0, budget)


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
    traffic_service.reset()
    traffic_service.process_frame(img)
    return [_vehicle_entry(tid, v) for tid, v in traffic_service.vehicles.items()]


def _tracks_video(name, frames, stride):
    traffic_service.reset()
    tracks: dict[int, dict] = {}
    for idx in range(0, len(frames), stride):
        traffic_service.process_frame(frames[idx])
        for tid, v in traffic_service.vehicles.items():
            e = tracks.setdefault(int(tid), {"frames_seen": 0})
            e.update(_vehicle_entry(tid, v))
            e["frames_seen"] = e.get("frames_seen", 0) + 1
    return {
        "source": name,
        "kind": "video",
        "n_frames": len(frames),
        "stride": stride,
        "tracks": list(tracks.values()),
    }


def _annotate_video(frames: list, stride: int) -> bytes:
    """Annotate (detect) every Nth frame and encode the result as mp4.

    The temp file is unlinked unconditionally, even if annotation raises.

    Args:
        frames: BGR frames.
        stride: annotate every Nth frame.

    Returns:
        mp4 bytes.
    """
    h, w = frames[0].shape[:2]
    out_path = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False).name
    vw = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), 20, (w, h))
    try:
        for idx in range(0, len(frames), stride):
            vw.write(traffic_service.detect_vehicles_only(frames[idx]))
        vw.release()
        with open(out_path, "rb") as fh:
            return fh.read()
    finally:
        vw.release()  # idempotent; ensures release even on exception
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

    inputs = list(_expand_inputs(files))
    if not inputs:
        raise HTTPException(
            status_code=400, detail="no decodable images/videos in upload"
        )

    if format == "json":
        results = []
        for name, kind, payload in inputs:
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
        return {"results": results}

    # media: annotate each input
    outputs: list[tuple[str, bytes, str]] = []
    for name, kind, payload in inputs:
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
        except Exception as e:
            logger.warning("Skipping %s: %s", name, e)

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
        contents = upload.file.read()
        nparr = np.frombuffer(contents, np.uint8)
        frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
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
    """Decode uploads into BGR images, skipping undecodable ones.

    Args:
        files: UploadFile list.

    Returns:
        BGR ndarrays.
    """
    crops = []
    for up in files:
        data = up.file.read()
        arr = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if arr is not None:
            crops.append(arr)
    return crops


def _dual_ocr(crop: np.ndarray) -> tuple:
    """Run fast-plate-ocr and PP-OCRv6 on a BGR image.

    Args:
        crop: BGR plate crop or whole image.

    Returns:
        (fast, ppocr) dicts, each {text, confidence}.
    """
    traffic_service._ensure_dual_ocr()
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
    for up in files:
        name = up.filename or "file"
        raw = up.file.read()
        expanded = list(_expand_one(name, raw, 0, budget, images_only=True))
        if not expanded:  # unreadable or empty zip
            logger.warning("plates/auto could not decode %s (%d bytes)", name, len(raw))
            out.append((name, None, "could not decode image"))
        for src, kind, payload in expanded:
            out.append(
                (src, payload, None) if kind == "image" else (src, None, payload)
            )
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
        # Whole images, not plate crops: shrink to the fusion pixel budget so a
        # full-HD burst is read instead of refused.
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
        except Exception:  # one bad image must not sink the batch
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
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"{engine} failed: {e}")
    ok, buf = cv2.imencode(".png", out)
    if not ok:
        raise HTTPException(status_code=500, detail="png encode failed")
    return StreamingResponse(io.BytesIO(buf.tobytes()), media_type="image/png")


_MAX_VIDEO_FRAMES = 9000  # ~5 min at 30fps; bounds memory/CPU per request


def _read_video_frames(data: bytes) -> list:
    """Decode video bytes into BGR frames via a temp file.

    Caps at _MAX_VIDEO_FRAMES to bound memory/CPU on huge or crafted inputs.
    The temp file is auto-removed by the NamedTemporaryFile context manager.

    Args:
        data: video file bytes.

    Returns:
        BGR frames, empty when the video does not decode.
    """
    frames = []
    with tempfile.NamedTemporaryFile(suffix=".mp4") as tmp:
        tmp.write(data)
        tmp.flush()
        cap = cv2.VideoCapture(tmp.name)
        while len(frames) < _MAX_VIDEO_FRAMES:
            ok, frame = cap.read()
            if not ok:
                break
            frames.append(frame)
        cap.release()
    return frames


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
    data = file.file.read()
    frames = _read_video_frames(data)
    if not frames:
        raise HTTPException(status_code=400, detail="could not decode video")

    bursts = traffic_service.collect_plate_bursts(
        frames, min_frames=min_frames, max_frames=max_frames
    )

    results = []
    for track_id, crops in bursts.items():
        crops = resize_burst_to_common(crops)
        try:
            restored = fusion_fuse(crops, engine=engine, scale=scale)
        except FusionInputError as e:
            # One oversized track must not discard the plates already read.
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
