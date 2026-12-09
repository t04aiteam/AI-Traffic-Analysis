"""fusion-svc: multi-frame plate restoration microservice (no OCR).

POST /fuse?engine=mflpr2|eott&scale=N
  body: multipart `files` — N ordered same-size plate crops
  returns: image/png (restored plate, BGR-encoded)

Resource limits match the main API's `utils/fusion_client.py` (security review H3):
mf-lpr2 peaks at ~0.85 GB per output megapixel and its CPU time grows with the crop
count. They are copied, not imported, because this service deploys on its own.
"""

import io

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import StreamingResponse

from fusion_svc.adapters.eott_adapter import fuse_eott
from fusion_svc.adapters.mflpr2_adapter import fuse_mflpr2

app = FastAPI(title="fusion-svc", version="0.1.0")

_ENGINES = {"mflpr2": fuse_mflpr2, "eott": fuse_eott}

MAX_SCALE = 4
"""Largest upscale factor."""

MAX_FUSED_PIXELS = 1_000_000
"""mf-lpr2 output budget: H*W*scale^2 of the largest crop."""

MAX_FUSION_FRAMES = 64
"""Most crops fused in one call."""


@app.get("/health")
def health() -> dict:
    """Report liveness.

    Returns:
        {"status": "ok"}.
    """
    return {"status": "ok"}


@app.post("/fuse")
def fuse(
    files: list[UploadFile] = File(...),
    engine: str = Query("mflpr2"),
    scale: int = Query(1, ge=1, le=MAX_SCALE),
) -> StreamingResponse:
    """Fuse N crops of one plate into one restored plate PNG.

    Args:
        files: ordered same-size plate crops.
        engine: 'mflpr2' or 'eott'.
        scale: upscale factor (mflpr2 applies it, eott ignores it).

    Returns:
        The restored plate as image/png.

    Raises:
        HTTPException: 400 on a bad engine, no decodable frame or a resource limit,
            500 when the engine or PNG encoding fails.
    """
    if engine not in _ENGINES:
        raise HTTPException(status_code=400, detail=f"unknown engine: {engine!r}")
    if len(files) > MAX_FUSION_FRAMES:
        raise HTTPException(
            status_code=400,
            detail=f"at most {MAX_FUSION_FRAMES} frames per fusion, got {len(files)}",
        )
    frames: list[np.ndarray] = []
    for up in files:
        data = up.file.read()
        arr = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if arr is not None:
            frames.append(arr)
    if not frames:
        raise HTTPException(status_code=400, detail="no decodable frames")
    if engine == "mflpr2":
        out_px = max(f.shape[0] * f.shape[1] for f in frames) * scale * scale
        if out_px > MAX_FUSED_PIXELS:
            raise HTTPException(
                status_code=400,
                detail=f"fused output would be {out_px} pixels, limit {MAX_FUSED_PIXELS}",
            )
    try:
        out = _ENGINES[engine](frames, scale=scale)
    except Exception as e:  # engine-internal failure
        raise HTTPException(status_code=500, detail=f"{engine} failed: {e}")
    ok, buf = cv2.imencode(".png", out)
    if not ok:
        raise HTTPException(status_code=500, detail="png encode failed")
    return StreamingResponse(io.BytesIO(buf.tobytes()), media_type="image/png")
