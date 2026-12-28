# Traffic AI API · Quick reference

Base URL: `http://10.8.0.16:7862` (c09 VPN) or `http://192.168.103.222:7862` (office LAN), same server · Uploads: `multipart/form-data` · Query params in the URL · CPU server; one request at a time: `/predict/plates/auto` ~2.5 s per street photo or plate crop, ~9 s per large close-up or street photo where no crop reads a plate; fusion endpoints (`multiframe`, `video`, `/fuse`) up to ~47 s at their limits (64 crops near 1 MP); slower when requests arrive together

## What to send where

**Don't know the image type? Use `/predict/plates/auto`.** It takes any plate image (close-up, cropped plate, or street scene) and picks the right reader itself. The other plate endpoints remain for callers who know the type.

| You have | Send to | Field | Get back |
|---|---|---|---|
| **Any plate image(s), type unknown** (recommended) | `/predict/plates/auto` | `files` × 1..N (images or zip) | plate text per image (JSON) |
| Several crops of the **same** plate, via the auto endpoint | `/predict/plates/auto?same_plate=true` | `files` × N | one fused plate text (JSON) |
| Cropped plate / close-up plate photo | `/predict/plates/multiframe` | `files` × 1 | plate text (JSON) |
| Several crops of the **same** plate | `/predict/plates/multiframe` | `files` × N | one fused plate text (JSON) |
| Street / traffic scene image(s) | `/predict/batch?format=json` | `files` × 1..N | vehicles + plate text (JSON); plates are read only on detected vehicles |
| Street / traffic scene image(s), visual check | `/predict/plates/batch` | `files` × 1..N | image with plates boxed + read (jpeg / zip) |
| Video | `/predict/plates/video` | `file` × 1 | plate text per tracked plate (JSON) |
| Video, vehicles + plates | `/predict/batch?format=json` | `files` × 1 | per-track results (JSON) |
| Zip of images / videos | `/predict/batch` | `files` × 1..N | JSON or annotated media |
| Live camera frames, one at a time | `/predict/frame` (after `/reset`) | `file` × 1 | vehicles with stable `track_id` (JSON) |
| Several same-size crops, restored image only | `/fuse` | `files` × N | restored plate (png), no text |

**Not supported:** zips anywhere except `/predict/batch` and `/predict/plates/auto`; videos anywhere except `/predict/batch` and `/predict/plates/video`; scene images to `/predict/plates/multiframe` (it reads the whole image as one plate, so labels and other text get mixed in).

## Accepted formats

| Kind | Formats | Endpoints |
|---|---|---|
| Image | jpg, jpeg, png, bmp, webp, tif, tiff | all except `/predict/plates/video` |
| Video | mp4, avi, mov, mkv, webm, m4v | `/predict/batch`, `/predict/plates/video` |
| Zip | zip of images and/or videos (nested zips up to 2 levels; max 500 files, 2 GB unzipped per request) | `/predict/batch`; `/predict/plates/auto` (images inside the zip only) |

Mixed images, videos and zips can go in one `/predict/batch` request. `/predict/plates/auto` takes images and zips; a video gets its own error item and the other files are still processed.

## Endpoints

| # | Method | Path | Input | Output |
|---|---|---|---|---|
| 1 | GET | `/health` | none | JSON `{status, device, models_loaded, models_resident, model_idle_unload_s, tracker, fpo_device, fpo_cpu_fallback}` |
| 2 | GET | `/config` | none | JSON: active weights, thresholds, engines |
| 3 | POST | `/predict/plates/multiframe` | `files` × 1..N plate crops; `engine`, `scale`, `max_frames` | JSON `{engine, frames_used, fast, ppocr, plate}` |
| 4 | POST | `/predict/plates/batch` | `files` × 1..N scene images | 1 file: `image/jpeg`; N: `application/zip` (boxes + OCR drawn on) |
| 5 | POST | `/predict/batch` | `files` × 1..N images/videos/zips; `format`, `frame_stride` | `format=json`: JSON `{results}`; `media`: jpeg/mp4/zip |
| 6 | POST | `/predict/plates/video` | `file` × 1 video; `engine`, `scale`, `min_frames`, `max_frames` | JSON `[{track_id, n_frames, engine, fast, ppocr, plate}]` |
| 7 | POST | `/predict/frame` | `file` × 1 frame; `frame_number` | JSON `{detections, frame_count}` (keeps tracking state) |
| 8 | POST | `/reset` | none | JSON `{status, message}` (clears tracking state) |
| 9 | POST | `/fuse` | `files` × N same-size crops; `engine`, `scale` | `image/png` restored plate, no OCR (`eott`: fixed 264×88 black-and-white) |
| 10 | POST | `/predict/plates/auto` | `files` × 1..N images or zips, any type; `same_plate` | JSON `{results: [{source, type, plate, fallback, vehicles, plates, seconds}]}` |

## Parameters

| Param | Used by | Default | Values |
|---|---|---|---|
| `engine` | 3, 6, 9 | `mflpr2` | `mflpr2`, `eott` |
| `scale` | 3, 6, 9 | `1` | upscale factor 1–4, `mflpr2` only. Use `1` |
| `max_frames` | 3, 6 | `32` | max crops fused, 1–64 |
| `min_frames` | 6 | `8` | min track length to read |
| `format` | 5 | `media` | `media`, `json` |
| `frame_stride` | 5 | `1` | process every Nth video frame |
| `frame_number` | 7 | none | echoed back as `frame_count` |
| `same_plate` | 10 | `false` | `true`: all files are crops of one plate, fused into one reading |

## Responses

**3 · `/predict/plates/multiframe`**
```json
{"engine": "mflpr2", "frames_used": 1,
 "fast":  {"text": "30A12345",   "confidence": 0.995},
 "ppocr": {"text": "30A-123.45", "confidence": 1.0},
 "plate": "30A12345"}
```
- `fast` = fast-plate-ocr: plate characters only.
- `ppocr` = PP-OCRv6: all text in the image (may include labels such as `330mm`).
- `plate` = cleaned plate string (labels removed, no separators); PP-OCR's reading first, else fast-plate-ocr's; `""` when neither read a plate. **Use this field.**

**5 · `/predict/batch?format=json`**
```json
{"results": [{"source": "scene.jpg", "kind": "image",
  "detections": [{"track_id": 1, "vehicle_type": "car", "license_plate": "51A12345",
    "confidence": 0.94, "bbox": {"x1": 10, "y1": 20, "x2": 200, "y2": 180},
    "plate_bbox": {"x1": 60, "y1": 140, "x2": 120, "y2": 165}}]}]}
```
Videos return `tracks` instead of `detections`.

**6 · `/predict/plates/video`**
```json
[{"track_id": 3, "n_frames": 12, "engine": "mflpr2",
  "fast": {"text": "51A12345", "confidence": 0.91},
  "ppocr": {"text": "51A12345", "confidence": 0.97}, "plate": "51A12345"}]
```

**10 · `/predict/plates/auto`**
```json
{"results": [
  {"source": "1.1TL.jpg", "type": "closeup", "plate": "51A01234", "fallback": true, "vehicles": 0,
   "plates": [{"plate": "51A01234", "bbox": null, "detector_confidence": null,
               "fast": {"text": "51A01234", "confidence": 0.99},
               "ppocr": {"text": "330mm 51A 165mm 012.34", "confidence": 0.99}}],
   "seconds": 10.3},
  {"source": "street.jpg", "type": "scene", "plate": "30A12345", "fallback": false, "vehicles": 2,
   "plates": [{"plate": "30A12345", "bbox": {"x1": 412, "y1": 630, "x2": 520, "y2": 668},
               "detector_confidence": 0.81, "fast": {...}, "ppocr": {...}}],
   "seconds": 2.1},
  {"source": "clip.mp4", "type": "error", "error": "video not supported here, use /predict/plates/video"}]}
```
- One item per image, in upload order (zip members by their path inside the zip).
- `plate` = the plate to use; `""` when nothing plate-shaped was read. In a scene with several plates it is the most confident one; all are in `plates`.
- `type`: `closeup` (whole image read as one plate), `scene` (plates detected, each crop read, `bbox` set), `fused` (`same_plate=true`), `error` (that file only; others still processed).
- How the type is picked: plate boxes are detected and each crop is read first (`scene`); if no crop reads a plate, the whole image is read (`closeup`, `fallback` = `true`, the normal path for close-ups). A large plate box on an image with no vehicle is also checked against the whole-image read. With 3 or more vehicles (a street scene) there is no whole-image read, so `plate` stays `""`.

## Examples

```bash
B=http://10.8.0.16:7862
curl $B/health
curl -F files=@any_plate_photo.jpg "$B/predict/plates/auto"
curl -F files=@a.jpg -F files=@street.jpg "$B/predict/plates/auto"
curl -F files=@c1.jpg -F files=@c2.jpg "$B/predict/plates/auto?same_plate=true"
curl -F files=@plate.jpg "$B/predict/plates/multiframe?engine=mflpr2&scale=1"
curl -F files=@a.jpg -F files=@b.jpg "$B/predict/plates/multiframe"
curl -F files=@scene.jpg $B/predict/plates/batch -o plates.jpg
curl -F files=@scene.jpg "$B/predict/batch?format=json"
curl -F file=@clip.mp4 "$B/predict/plates/video"
```

## Errors

| Code | When |
|---|---|
| 400 | file not decodable, no files, bad `engine` / `format` |
| 413 | request over 1 GB, file over its cap (50 MB image, 500 MB video/zip), image or frame over 100 MP |
| 500 | processing error |
| 503 | fusion engine unavailable |

Body: `{"detail": "<reason>"}`
