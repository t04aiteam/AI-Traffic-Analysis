# Computer Vision API — Traffic AI Service (`traffic-ai`)

FastAPI backend for vehicle detection, license-plate detection/tracking, and
dual-engine plate OCR, with in-process multi-frame plate restoration. One
process, one port — a caller sends images/videos/plate-crop bursts over HTTP
and gets back JSON detections, annotated media, or a restored plate image.

## Core Principle — MOSTLY STATELESS, ONE STATEFUL ROUTE

Every endpoint is stateless (each call is self-contained) **except**
`POST /predict/frame`, which keeps DeepSORT/tracker state across calls so a
caller can feed a live stream frame-by-frame and get consistent `track_id`s.
Call `POST /reset` between unrelated clips/streams when using that route. No
auth, no request queue, no persistence — the caller's backend owns retries,
storage, and any multi-request orchestration.

## How It Works (pipeline overview)

**Step 1 — Detect:** YOLO vehicle model + YOLO plate model locate vehicles and
license plates in a frame. Runs inside every `/predict/*` route.

**Step 2 — Track:** DeepSORT (or a lighter built-in tracker) assigns/keeps
`track_id`s across frames — used by `/predict/frame`, `/predict/batch` (video
inputs), and `/predict/plates/video`.

**Step 3 — Read (dual OCR):** each plate crop is read by two independent
engines — `fast-plate-ocr` and PaddleOCR (PP-OCRv6) — and both results are
returned so the caller can pick/compare (`/predict/plates/batch`,
`/predict/plates/multiframe`, `/predict/plates/video`).

**Step 4 — Restore (optional, in-process fusion):** for low-res/blurry plates,
a burst of crops of the *same* plate can be fused into one higher-quality
image before OCR. Two engines: `mflpr2` (color-restored, upscale via `scale`)
and `eott` (binarized, fixed grid, `scale` ignored). Call via
`POST /fuse` (image only) or let `/predict/plates/multiframe` and
`/predict/plates/video` fuse-then-OCR in one call.

### Internal processing

Pipeline order: YOLO vehicle detect → YOLO plate detect → tracker (DeepSORT or
lighter) → optional super-resolution pre-OCR (`SR_ENGINE`) → dual OCR
(`fast-plate-ocr` + PP-OCRv6). Fusion (`mflpr2` / `eott`, vendored under
[`fusion_svc/`](../fusion_svc/)) runs **in-process** via
[`utils/fusion_client.py`](../utils/fusion_client.py) — no sidecar HTTP hop.

### Input constraints

- Images: `.jpg .jpeg .png .bmp .webp .tif .tiff .gif`. Videos: `.mp4 .avi
  .mov .mkv .webm .m4v`. `.zip` is expanded recursively (depth ≤ 2).
- Anti-DoS caps on `/predict/batch`: ≤ 500 expanded members/request, ≤ 300 MB
  per zip entry (uncompressed), ≤ 2 GB total (uncompressed) per request.
- Video decoding caps at 9000 frames (~5 min at 30 fps) per file. Frames are
  decoded one at a time, so video length does not change memory use.
- Upload size: request body ≤ 1 GB (else **413**). Per file: ≤ 50 MB on the
  image-only endpoints (`/predict/frame`, `/predict/plates/batch`, `/fuse`,
  `/predict/plates/multiframe`), ≤ 500 MB on `/predict/batch`,
  `/predict/plates/auto` and `/predict/plates/video` (else **413**).
- Decoded size: an image or video frame over 100 MP (e.g. 12000×10000) is
  refused with **413** on single-image endpoints, `/fuse`, `/predict/plates/multiframe`
  and `/predict/plates/video`; on `/predict/plates/auto` it becomes an error
  item; `/predict/batch` and `/predict/plates/batch` skip it. `/predict/plates/auto`
  holds at most 2 GB of decoded images per request (about 330 full-HD images);
  images past that become error items.
- A corrupt zip member (bad CRC, truncated) is skipped by `/predict/batch` and is
  an error item on `/predict/plates/auto`.
- `/fuse` and `/predict/plates/multiframe` expect crops of **one** plate;
  `/predict/plates/multiframe` auto-resizes an unequal-size burst to a common
  size before fusing — `/fuse` does not, so pre-size crops equally there.

## Typical End-to-End Flow (prose)

Plate photos of unknown type (close-up, crop or street scene), plate text is all
you need → `POST /predict/plates/auto` (the service picks the reader per image).
One-off image → `POST /predict/batch?format=json` (vehicle type + plate per
detection, no state to manage). Live stream → `POST /predict/frame` per frame,
consistent `track_id`s across calls, `POST /reset` when the stream restarts.
Need every plate read by two OCR engines with boxes drawn in → `POST
/predict/plates/batch`. Plate too small/blurry for reliable OCR → collect a
short burst of crops of that one plate and call `POST
/predict/plates/multiframe` (fuse + dual-OCR in one call), or run
`POST /predict/plates/video` to let the service track + burst + fuse + OCR an
entire clip automatically. Need the restored image only, no OCR → `POST /fuse`.

## Connection Info

- **Base URL:** `http://10.8.0.16:7862` (shared CPU server; connect to the c09 VPN
  first) or `http://192.168.103.222:7862` from the office LAN (same server). A local run listens on `http://127.0.0.1:7862` (binds `0.0.0.0:7862`;
  override via `HOST`/`PORT`). Examples below use the shared server.
- **Content-Type:** `multipart/form-data` for every request that uploads
  files. Responses are JSON except: `/predict/batch` (`format=media`, default)
  returns `image/jpeg`, `video/mp4`, or `application/zip`; `/predict/plates/batch`
  returns `image/jpeg` or `application/zip`; `/fuse` returns `image/png`.
- **Network:** internal service, no auth — reach it over the internal
  network/VPN, do not expose publicly as-is.
- **Route convention:** `/{entity}/{action}` — e.g. `/predict/frame`,
  `/predict/plates/video`.
- **Interactive docs:** Swagger UI at `GET /docs` · OpenAPI JSON at
  `GET /openapi.json`.

## Common Fields (appear across multiple endpoints)

| Field | Type | Required/Default | Description |
|---|---|---|---|
| `track_id` | int | — | stable per-vehicle/per-plate id from the tracker; consistent across frames within one session |
| `bbox` / `plate_bbox` | object `{x1,y1,x2,y2}` | — | pixel box, from vehicle or plate detector |
| `vehicle_type` | str \| null | — | vehicle class name, `null` if not classified |
| `license_plate` | str \| null | — | best OCR text for the vehicle's plate (from `/predict/frame`, `/predict/batch`) |
| `confidence` | float \| null | — | OCR confidence for `license_plate`, `null` if not read |
| `engine` | str | default `mflpr2` | fusion engine — `mflpr2` (color restore) \| `eott` (binarized) |
| `scale` | int | default `1`, range 1–4 | fusion upscale factor — applied by `mflpr2`, **ignored by `eott`** |

---

## Endpoints

### 1. Service info

**GET `/`**

Returns service name, version, and a short endpoint list. No params.

#### Response (JSON)

```json
{"service": "Traffic AI - License Plate Recognition", "version": "1.0.0",
 "endpoints": {"/health": "Health check", "...": "..."}}
```

### 2. Health check

**GET `/health`**

| Field | Type | Description |
|---|---|---|
| status | str | `"healthy"` |
| device | str | resolved compute device (`cuda:0` / `cpu`) |
| models_loaded | bool | always `true` once the process is up |
| models_resident | object | model slot → `true` if its weights are in memory now. With `MODEL_IDLE_UNLOAD_S` > 0 a slot unloads after that many idle seconds and the next request that needs it reloads it (slower first response) |
| model_idle_unload_s | number | idle seconds before a model unloads; `0` = never |
| tracker | str | active tracker: `sort`, `deepsort` or `bytetrack` (env `TRACKER`) |
| fpo_device | str or null | where fast-plate-ocr runs now: `cuda:N` or `cpu`; `null` until its first load |
| fpo_cpu_fallback | bool | `true` when fast-plate-ocr was asked for the GPU but ONNX Runtime put it on the CPU (no CUDA build of ONNX Runtime, or its CUDA libraries did not load). Reads still work, slower; the log has one warning per load |

**Postman:** GET `{{base_url}}/health`

### 3. Get active configuration

**GET `/config`**

Returns the resolved weights, confidences, OCR/SR engine, and tracker
settings the service is currently running with (see [Config](#config-env-all-optional)).

### 4. Detect vehicles + plates (batch)

**POST `/predict/batch`**

Accepts any mix of images, videos, and zips (extracted recursively) → either
annotated media or JSON detections/tracks. This is the stateless, general-
purpose entry point.

#### Request (form-data)

| Field | Type | Required/Default | Description |
|---|---|---|---|
| files | file[] | Required, 1..N | images/videos/zips, any mix |
| format | str | `media` | `media` → annotated output; `json` → detections/tracks only |
| frame_stride | int | `1` | process every Nth video frame |

**Example — curl**

```bash
curl -F files=@scene.jpg 'http://10.8.0.16:7862/predict/batch?format=json'
```

**Postman:** POST `{{base_url}}/predict/batch` · Body → form-data: `files` (file, repeatable) · Params: `format`, `frame_stride`

#### Response (JSON, `format=json`)

| Field | Type | Description |
|---|---|---|
| results | array | one entry per input; `detections` for images, `tracks` for videos |

```json
{"results": [{"source": "scene.jpg", "kind": "image",
  "detections": [{"track_id": 1, "vehicle_type": "car",
    "license_plate": "51A12345", "confidence": 0.94,
    "bbox": {"x1": 10, "y1": 20, "x2": 200, "y2": 180},
    "plate_bbox": {"x1": 60, "y1": 140, "x2": 120, "y2": 165}}]}]}
```

`format=media` (default): 1 output → raw `image/jpeg`/`video/mp4` bytes; >1
output → `application/zip` of `<stem>_pred.jpg` / `<stem>_pred.mp4`.

**Errors specific to this endpoint:** no decodable file in the upload → `400
{"detail":"no decodable images/videos in upload"}`; `format` not `media`/`json`
→ `400`; annotation produced nothing → `500`.

### 5. Detect + dual-OCR plates (batch, annotated)

**POST `/predict/plates/batch`**

Detects plates in one or more images, reads each with both OCR engines, and
returns the image annotated with boxes + `FAST:`/`PPO:` text labels.

#### Request (form-data)

| Field | Type | Required/Default | Description |
|---|---|---|---|
| files | file[] | Required, 1..N | images |

**Example — curl**

```bash
curl -F files=@scene.jpg http://10.8.0.16:7862/predict/plates/batch -o plates.jpg
```

**Postman:** POST `{{base_url}}/predict/plates/batch` · Body → form-data: `files` (file, repeatable)

#### Response

1 image → `image/jpeg` (annotated). >1 → `application/zip` of annotated jpegs.

**Errors specific to this endpoint:** every file undecodable → `400
{"detail":"No valid images in batch"}`.

### 6. Process one frame (stateful tracking)

**POST `/predict/frame`**

Processes a single image as one frame of a stream, **keeping tracker state**
across calls so the same vehicle keeps the same `track_id` on the next call.
Call `POST /reset` before starting an unrelated clip.

#### Request (form-data + query)

| Field | Type | Required/Default | Description |
|---|---|---|---|
| file | file | Required | one image, treated as the next frame |
| frame_number | int | optional | echoed back in the response, for the caller's own bookkeeping |

**Example — curl**

```bash
curl -F file=@frame0007.jpg 'http://10.8.0.16:7862/predict/frame?frame_number=7'
```

**Postman:** POST `{{base_url}}/predict/frame` · Body → form-data: `file` (file) · Params: `frame_number`

#### Response (JSON)

| Field | Type | Description |
|---|---|---|
| detections | array | current tracked vehicles, same shape as [Common Fields](#common-fields-appear-across-multiple-endpoints) |
| frame_count | int \| null | echoes `frame_number` if given |

**Errors specific to this endpoint:** undecodable image → `400
{"detail":"Invalid frame"}`; inference exception → `500
{"detail":"Processing error: ..."}`.

### 7. Reset tracker

**POST `/reset`**

Clears tracker state (used before switching `/predict/frame` to a new clip).
No body.

```json
{"status": "success", "message": "Tracker reset successfully"}
```

### 8. Fuse a plate-crop burst (image only, no OCR)

**POST `/fuse`**

Merges N ordered, **same-size** crops of one plate into a single restored
plate image. No OCR — mirrors the `/fuse` route of the standalone fusion sidecar, served
in-process here.

#### Request (form-data + query)

| Field | Type | Required/Default | Description |
|---|---|---|---|
| files | file[] | Required, N crops | same-size, ordered crops of one plate |
| engine | str | `mflpr2` | `mflpr2` \| `eott` |
| scale | int | `1` | upscale factor 1–4, `mflpr2` only |

**Example — curl**

```bash
curl -X POST 'http://10.8.0.16:7862/fuse?engine=mflpr2&scale=2' \
  -F files=@01.png -F files=@02.png -o fused.png
```

**Postman:** POST `{{base_url}}/fuse` · Body → form-data: `files` (file, repeatable) · Params: `engine`, `scale`

#### Response

`image/png` — restored plate, BGR-encoded. `mflpr2` keeps the input size (× `scale`); `eott` always returns a 264×88 black-and-white plate.

**Errors specific to this endpoint:** `engine` not `mflpr2`/`eott` → `400`; no
decodable file → `400 {"detail":"no decodable frames"}`; engine failure
(e.g. mismatched crop sizes) → `500 {"detail":"<engine> failed: ..."}`; fusion engines
not installed on this server → `503 {"detail":"fusion engine <engine> is not installed on this server: ..."}`.

`scale` outside 1–4 → `422`; an `mflpr2` output over 1,000,000 pixels (largest crop H×W×scale²) or more than 64 crops → `400`.

### 9. Fuse + dual-OCR one plate's crop burst

**POST `/predict/plates/multiframe`**

Same fusion as `/fuse`, plus dual-OCR of the restored plate. Auto-resizes an
unequal-size burst to a common size before fusing (so, unlike `/fuse`, crops
don't need to already match).

#### Request (form-data + query)

| Field | Type | Required/Default | Description |
|---|---|---|---|
| files | file[] | Required, N crops | crops of one plate, any size |
| engine | str | `mflpr2` | `mflpr2` \| `eott` |
| scale | int | `1` | upscale factor 1–4, `mflpr2` only |
| max_frames | int | `32` | cap on crops fused, 1–64 |

**Example — curl**

```bash
curl -X POST 'http://10.8.0.16:7862/predict/plates/multiframe?engine=mflpr2&scale=2' \
  -F files=@01.png -F files=@02.png -F files=@03.png
```

**Postman:** POST `{{base_url}}/predict/plates/multiframe` · Body → form-data: `files` (file, repeatable) · Params: `engine`, `scale`, `max_frames`

#### Response (JSON)

| Field | Type | Description |
|---|---|---|
| engine | str | engine used |
| frames_used | int | crops actually fused (after `max_frames` cap) |
| fast | object `{text, confidence}` | fast-plate-ocr result |
| ppocr | object `{text, confidence}` | PP-OCRv6 result (all text in the image, labels included) |
| plate | str | cleaned plate string: `NNNmm` labels and separators removed, PP-OCR first, else fast-plate-ocr; `""` if neither read a plate |

```json
{"engine": "mflpr2", "frames_used": 5,
 "fast": {"text": "51A12345", "confidence": 0.91},
 "ppocr": {"text": "51A12345", "confidence": 0.97},
 "plate": "51A12345"}
```

**Errors specific to this endpoint:** `engine` invalid → `400`; no valid crops
→ `400 {"detail":"no valid plate crops"}`; fusion engine unavailable → `503`.

`scale` outside 1–4 or `max_frames` outside 1–64 → `422`; more crops than `max_frames` are subsampled evenly (`frames_used` shows the count); an `mflpr2` output over 1,000,000 pixels (largest crop H×W×scale²) → `400`.

### 10. Detect + track + fuse + OCR plates in a video

**POST `/predict/plates/video`**

Runs detect+track over the whole clip, groups plate crops per track, then
fuses + dual-OCRs each track's burst — the fully automatic path for a video
with one or more plates.

#### Request (form-data + query)

| Field | Type | Required/Default | Description |
|---|---|---|---|
| file | file | Required | one video |
| engine | str | `mflpr2` | `mflpr2` \| `eott` |
| scale | int | `1` | upscale factor 1–4, `mflpr2` only |
| min_frames | int | `8` | min track length to attempt fusion |
| max_frames | int | `32` | cap on crops fused per track, 1–64 |

**Example — curl**

```bash
curl -X POST 'http://10.8.0.16:7862/predict/plates/video?engine=mflpr2' -F file=@clip.mp4
```

**Postman:** POST `{{base_url}}/predict/plates/video` · Body → form-data: `file` (file) · Params: `engine`, `scale`, `min_frames`, `max_frames`

#### Response (JSON)

Array, one entry per plate track:

```json
[{"track_id": 3, "n_frames": 12, "engine": "mflpr2",
  "fast": {"text": "51A12345", "confidence": 0.91},
  "ppocr": {"text": "51A12345", "confidence": 0.97}, "plate": "51A12345"}]
```

**Errors specific to this endpoint:** `engine` invalid or video undecodable →
`400`; fusion engine unavailable → `503`.

`scale` outside 1–4 or `max_frames` outside 1–64 → `422`. A track whose `mflpr2` output would exceed 1,000,000 pixels (largest crop H×W×scale²) is returned as `{track_id, n_frames, engine, fast: null, ppocr: null, plate: "", error}`; the other tracks are still read.

### 11. Read plates from any image, type auto-detected

**POST `/predict/plates/auto`**

For callers that cannot tell close-ups from scenes. Each image is routed:

1. **scene** reader first: plate detection on the full image, dual-OCR on each plate crop. Fast: on the server, one request at a time, a street photo takes 2.4 s (median) and a plate-only crop 2.0-2.5 s.
2. If no crop reads a plate → **closeup** reader: dual-OCR on the whole image (what `/predict/plates/multiframe` does with one file), `type` = `closeup`, `fallback` = `true`. This is the normal path for full-frame close-ups: the plate detector does not read a plate that fills the frame (0 of 45 front views), whole-image OCR reads 45 of 45. A large close-up takes about 9 s.
3. With no vehicle detected and a readable plate box covering 5% or more of the image (the detector boxed part of a close-up plate), the whole image is read too; a non-empty whole-image plate replaces the crop read.
4. No whole-image read when the vehicle detector counts 3 or more vehicles and no crop reads a plate: that is a street scene, where reading all text in the image is slow and can join text from different signs into a false plate, so `plate` stays `""`.
5. Nothing read: `plate` = `""`. `plates` holds the unreadable plate boxes (`type` = `scene`), or, when no box was found, the whole-image read with its raw OCR text (`type` = `closeup`).

#### Request (form-data + query)

| Field | Type | Required/Default | Description |
|---|---|---|---|
| files | file[] | Required, 1..N | images (any type) and/or zips of images |
| same_plate | bool | `false` | `true`: all images are crops of one plate; up to 32 evenly spaced images are fused (`mflpr2`, scale 1) into one reading (`frames_used` shows the count); images over 1 MP are shrunk first; ignored with a single image |

**Example — curl**

```bash
curl -X POST 'http://10.8.0.16:7862/predict/plates/auto' -F files=@closeup.jpg -F files=@street.jpg
curl -X POST 'http://10.8.0.16:7862/predict/plates/auto?same_plate=true' -F files=@c1.jpg -F files=@c2.jpg
```

**Postman:** POST `{{base_url}}/predict/plates/auto` · Body → form-data: `files` (file, repeatable) · Params: `same_plate`

#### Response (JSON)

`{"results": [item, ...]}`, one item per image in upload order.

| Field | Type | Description |
|---|---|---|
| source | str | file name (path inside the zip for zip members; comma-joined names for `fused`) |
| type | str | `closeup` \| `scene` \| `fused` \| `error` |
| plate | str | plate to use: cleaned, no separators; most confident readable plate in a scene; `""` if none |
| fallback | bool | no plate crop read a plate, the whole-image read was used (normal for close-ups) |
| vehicles | int \| null | vehicles detected (`null` for `fused`) |
| plates | object[] | every reading: `{plate, bbox, detector_confidence, fast, ppocr}`; `bbox`/`detector_confidence` are `null` for whole-image reads |
| seconds | float | server time for this image (not on `fused`) |
| frames_used | int | `fused` only: crops fused |
| error | str | `error` only: why this file was skipped |

```json
{"results": [
  {"source": "1.1TL.jpg", "type": "closeup", "plate": "51A01234", "fallback": true, "vehicles": 0,
   "plates": [{"plate": "51A01234", "bbox": null, "detector_confidence": null,
               "fast": {"text": "51A01234", "confidence": 0.99},
               "ppocr": {"text": "330mm 51A 165mm 012.34", "confidence": 0.99}}],
   "seconds": 10.3},
  {"source": "clip.mp4", "type": "error", "error": "video not supported here, use /predict/plates/video"}]}
```

**Errors specific to this endpoint:** no decodable image in the whole upload →
`400`; `same_plate=true` with fusion unavailable → `503`. A bad file among good
ones is an `error` item, not an HTTP error.

<!-- === end repeatable endpoint block === -->

---

## Integration Flows (for backend implementers)

```
0. User uploads plate images, type unknown (close-up, crop or scene):
1) POST /predict/plates/auto (files=[img1..imgN]) -> results[i].plate
```

```
A. One-off image, vehicle type + plate:
1) POST /predict/batch?format=json (files=[image]) -> results[0].detections
```

```
B. Live stream, stable per-vehicle track_id across frames:
1) POST /reset                                      (new stream starts)
2) POST /predict/frame?frame_number=N (file=frame_N) -> detections   # repeat per frame
```

```
C. Small/blurry plate needs restoration before trusting OCR:
# have a burst of crops of ONE plate already (e.g. from your own tracker):
   POST /predict/plates/multiframe?engine=mflpr2&scale=2 (files=[crop1..cropN])
   -> {fast, ppocr}
# have a raw video instead, let the service track+burst+fuse+OCR:
   POST /predict/plates/video?engine=mflpr2 (file=clip.mp4) -> [{track_id, fast, ppocr}, ...]
# want the restored image only, no OCR:
   POST /fuse?engine=mflpr2&scale=2 (files=[crop1..cropN]) -> image/png
```

## Common Error Codes

| HTTP | Meaning | When |
|---|---|---|
| 200 | OK | success — JSON, image, video, or zip depending on endpoint |
| 400 | Bad Request | undecodable file(s), invalid `format`/`engine`, empty batch |
| 413 | Content Too Large | request body over 1 GB, file over its cap, image or video frame over 100 MP (see Input constraints) |
| 500 | Server Error | inference exception, encode failure, engine-internal error |
| 503 | Unavailable | fusion engine (`mflpr2`/`eott`) not available in this venv |

---

## Install & Run

```bash
uv sync                              # main deps (torch / paddle / YOLO / OCR)
scripts/install_fusion_inproc.sh     # vendored mf-lpr2 + eott into this venv (needed for /fuse, /predict/plates/multiframe, /predict/plates/video)
uv run main.py                       # binds 0.0.0.0:7862 (HOST/PORT env to override)
```

`install_fusion_inproc.sh` inits the engine submodules and installs them
`--no-deps` (avoids an `opencv-contrib-python` vs `opencv-python-headless`
clash). **Re-run it after any `uv sync`** — `uv sync` prunes packages not in
`pyproject.toml`, which includes the two engines.

Background / survives logout:

```bash
nohup uv run main.py > main.log 2>&1 &
```

Stop:

```bash
kill $(ss -ltnp | grep ':7862' | grep -oP 'pid=\K[0-9]+')
```

## Config (env, all optional)

| var | default | meaning |
|---|---|---|
| `ALPR_DEVICE` | `auto` | `cuda:0` \| `cpu` |
| `VEHICLE_WEIGHT` | `weights/vehicle/vehicle_yolov9s_640_30oct2025.pt` | vehicle YOLO |
| `PLATE_WEIGHT` | `weights/plate/plate_yolo12n_640_2025.pt` | plate YOLO |
| `PLATE_IMGSZ` | `1280` | plate detect inference size (full-frame path) — small/distant plates in wide frames need this above the weight's native 640 |
| `DSORT_WEIGHT` | `weights/tracking/deepsort/ckpt.t7` | DeepSORT re-id |
| `VEHICLE_CONF` / `PLATE_CONF` | `0.6` / `0.25` | detector confidences |
| `OCR_THRESHOLD` | `0.9` | OCR accept threshold |
| `OCR_ENGINE` | `paddle` | plate OCR engine |
| `FPO_MODEL` | `cct-s-v2-global-model` | fast-plate-ocr model |
| `FPO_DEVICE` | `auto` | `auto`: fast-plate-ocr runs on `ALPR_DEVICE`; `cpu`: always on the CPU |
| `SR_ENGINE` / `SR_SCALE` | `none` / `2` | optional super-resolution pre-OCR |
| `TRACKER` | `sort` | `sort`, `deepsort` or `bytetrack`; ByteTrack needs no extra install or weights; it starts a track on a detection of confidence 0.6 or more and reports it from its second frame |
| `USE_DEEPSORT` | `false` | legacy alias: `true` means `TRACKER=deepsort`; startup fails if it contradicts `TRACKER` |
| `LANG` | `en` | label language |
| `HOST` / `PORT` | `0.0.0.0` / `7862` | bind address |

Fusion runs in-process — nothing else to configure or start.

## Smoke Test

```bash
uv run main.py &                  # start API (7862) — fusion is in-process
uv run scripts/smoke_api_all.py   # exercises all 11 endpoints (incl. /fuse, OCR and /predict/plates/auto)
```

Synthetic inputs; checks status codes + response shape (not OCR accuracy).
Override target with `MAIN_URL`.
