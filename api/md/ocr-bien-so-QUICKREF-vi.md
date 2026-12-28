# Traffic AI API · Tra cứu nhanh

Base URL: `http://10.8.0.16:7862` (qua VPN c09) hoặc `http://192.168.103.222:7862` (mạng LAN văn phòng), cùng một server · Upload: `multipart/form-data` · Tham số query trên URL · Server CPU; gửi từng request một: `/predict/plates/auto` ~2,5 s mỗi ảnh đường phố hoặc ảnh crop biển số, ~9 s mỗi ảnh chụp cận cỡ lớn hoặc ảnh đường phố không vùng cắt nào ra biển số; các endpoint ghép ảnh (`multiframe`, `video`, `/fuse`) tới ~47 s ở giới hạn (64 crop gần 1 MP); chậm hơn khi nhiều request đến cùng lúc

## Gửi gì vào đâu

**Không biết ảnh thuộc loại nào? Dùng `/predict/plates/auto`.** Endpoint này nhận mọi ảnh biển số (ảnh cận, ảnh crop, ảnh toàn cảnh) và tự chọn cách đọc. Các endpoint biển số khác vẫn giữ cho bên gọi đã biết loại ảnh.

| Bạn có | Gửi tới | Trường | Nhận về |
|---|---|---|---|
| **Ảnh biển số bất kỳ, không rõ loại** (khuyên dùng) | `/predict/plates/auto` | `files` × 1..N (ảnh hoặc zip) | chữ biển số cho từng ảnh (JSON) |
| Nhiều crop của **cùng một** biển số, qua endpoint auto | `/predict/plates/auto?same_plate=true` | `files` × N | một kết quả biển số đã gộp (JSON) |
| Ảnh crop biển số / ảnh chụp cận biển số | `/predict/plates/multiframe` | `files` × 1 | chữ biển số (JSON) |
| Nhiều crop của **cùng một** biển số | `/predict/plates/multiframe` | `files` × N | một kết quả biển số đã gộp (JSON) |
| Ảnh toàn cảnh đường phố / giao thông | `/predict/batch?format=json` | `files` × 1..N | xe + chữ biển số (JSON); chỉ đọc biển số trên xe phát hiện được |
| Ảnh toàn cảnh, cần xem trực quan | `/predict/plates/batch` | `files` × 1..N | ảnh có khung biển số + kết quả đọc (jpeg / zip) |
| Video | `/predict/plates/video` | `file` × 1 | chữ biển số cho từng biển được theo dõi (JSON) |
| Video, cần cả xe + biển số | `/predict/batch?format=json` | `files` × 1 | kết quả theo từng track (JSON) |
| File zip chứa ảnh / video | `/predict/batch` | `files` × 1..N | JSON hoặc media có chú thích |
| Frame camera trực tiếp, từng frame | `/predict/frame` (sau `/reset`) | `file` × 1 | xe với `track_id` ổn định (JSON) |
| Nhiều crop cùng kích thước, chỉ cần ảnh phục hồi | `/fuse` | `files` × N | ảnh biển số đã phục hồi (png), không có chữ |

**Không hỗ trợ:** zip ở mọi endpoint trừ `/predict/batch` và `/predict/plates/auto`; video ở mọi endpoint trừ `/predict/batch` và `/predict/plates/video`; ảnh toàn cảnh gửi vào `/predict/plates/multiframe` (endpoint này đọc cả ảnh như một biển số nên lẫn nhãn và chữ khác).

## Định dạng hỗ trợ

| Loại | Định dạng | Endpoint |
|---|---|---|
| Ảnh | jpg, jpeg, png, bmp, webp, tif, tiff | tất cả trừ `/predict/plates/video` |
| Video | mp4, avi, mov, mkv, webm, m4v | `/predict/batch`, `/predict/plates/video` |
| Zip | zip chứa ảnh và/hoặc video (zip lồng tối đa 2 cấp; tối đa 500 file, 2 GB sau giải nén mỗi request) | `/predict/batch`; `/predict/plates/auto` (chỉ ảnh trong zip) |

Có thể trộn ảnh, video và zip trong một request `/predict/batch`. `/predict/plates/auto` nhận ảnh và zip; video gửi vào sẽ nhận mục lỗi riêng, các file khác vẫn được xử lý.

## Endpoint

| # | Method | Path | Đầu vào | Đầu ra |
|---|---|---|---|---|
| 1 | GET | `/health` | không | JSON `{status, device, models_loaded, models_resident, model_idle_unload_s, tracker, fpo_device, fpo_cpu_fallback}` |
| 2 | GET | `/config` | không | JSON: weights, ngưỡng, engine đang dùng |
| 3 | POST | `/predict/plates/multiframe` | `files` × 1..N ảnh crop biển số; `engine`, `scale`, `max_frames` | JSON `{engine, frames_used, fast, ppocr, plate}` |
| 4 | POST | `/predict/plates/batch` | `files` × 1..N ảnh toàn cảnh | 1 file: `image/jpeg`; N file: `application/zip` (vẽ box + kết quả OCR) |
| 5 | POST | `/predict/batch` | `files` × 1..N ảnh/video/zip; `format`, `frame_stride` | `format=json`: JSON `{results}`; `media`: jpeg/mp4/zip |
| 6 | POST | `/predict/plates/video` | `file` × 1 video; `engine`, `scale`, `min_frames`, `max_frames` | JSON `[{track_id, n_frames, engine, fast, ppocr, plate}]` |
| 7 | POST | `/predict/frame` | `file` × 1 frame; `frame_number` | JSON `{detections, frame_count}` (giữ trạng thái tracking) |
| 8 | POST | `/reset` | không | JSON `{status, message}` (xóa trạng thái tracking) |
| 9 | POST | `/fuse` | `files` × N crop cùng kích thước; `engine`, `scale` | `image/png` biển số đã phục hồi, không OCR (`eott`: cố định 264×88 đen trắng) |
| 10 | POST | `/predict/plates/auto` | `files` × 1..N ảnh hoặc zip, loại bất kỳ; `same_plate` | JSON `{results: [{source, type, plate, fallback, vehicles, plates, seconds}]}` |

## Tham số

| Tham số | Dùng ở | Mặc định | Giá trị |
|---|---|---|---|
| `engine` | 3, 6, 9 | `mflpr2` | `mflpr2`, `eott` |
| `scale` | 3, 6, 9 | `1` | hệ số phóng to 1–4, chỉ `mflpr2`. Dùng `1` |
| `max_frames` | 3, 6 | `32` | số crop tối đa được gộp, 1–64 |
| `min_frames` | 6 | `8` | độ dài track tối thiểu để đọc |
| `format` | 5 | `media` | `media`, `json` |
| `frame_stride` | 5 | `1` | xử lý mỗi frame thứ N của video |
| `frame_number` | 7 | không | trả lại trong `frame_count` |
| `same_plate` | 10 | `false` | `true`: mọi file là crop của cùng một biển, gộp thành một kết quả |

## Phản hồi

**3 · `/predict/plates/multiframe`**
```json
{"engine": "mflpr2", "frames_used": 1,
 "fast":  {"text": "30A12345",   "confidence": 0.995},
 "ppocr": {"text": "30A-123.45", "confidence": 1.0},
 "plate": "30A12345"}
```
- `fast` = fast-plate-ocr: chỉ ký tự biển số.
- `ppocr` = PP-OCRv6: mọi chữ trong ảnh (có thể lẫn nhãn như `330mm`).
- `plate` = chuỗi biển số đã làm sạch (bỏ nhãn, bỏ dấu phân cách); ưu tiên kết quả PP-OCR, nếu không có thì lấy fast-plate-ocr; `""` khi không engine nào đọc được biển. **Dùng trường này.**

**5 · `/predict/batch?format=json`**
```json
{"results": [{"source": "scene.jpg", "kind": "image",
  "detections": [{"track_id": 1, "vehicle_type": "car", "license_plate": "51A12345",
    "confidence": 0.94, "bbox": {"x1": 10, "y1": 20, "x2": 200, "y2": 180},
    "plate_bbox": {"x1": 60, "y1": 140, "x2": 120, "y2": 165}}]}]}
```
Với video, trả `tracks` thay cho `detections`.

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
- Mỗi ảnh một mục, theo thứ tự upload (file trong zip lấy theo đường dẫn trong zip).
- `plate` = biển số cần dùng; `""` khi không đọc được chuỗi có dạng biển số. Ảnh toàn cảnh có nhiều biển thì lấy biển có độ tin cậy cao nhất; tất cả nằm trong `plates`.
- `type`: `closeup` (đọc cả ảnh như một biển), `scene` (phát hiện biển, đọc từng vùng cắt, có `bbox`), `fused` (`same_plate=true`), `error` (chỉ file đó lỗi; các file khác vẫn xử lý).
- Cách chọn loại: phát hiện biển và đọc từng vùng cắt trước (`scene`); nếu không vùng nào ra biển số thì đọc cả ảnh (`closeup`, `fallback` = `true`, là đường bình thường với ảnh chụp cận). Khung biển lớn trên ảnh không có xe cũng được đối chiếu với kết quả đọc cả ảnh. Ảnh có từ 3 xe trở lên (ảnh đường phố) không đọc cả ảnh, `plate` giữ là `""`.

## Ví dụ

```bash
B=http://10.8.0.16:7862
curl $B/health
curl -F files=@anh_bien_so_bat_ky.jpg "$B/predict/plates/auto"
curl -F files=@a.jpg -F files=@duong_pho.jpg "$B/predict/plates/auto"
curl -F files=@c1.jpg -F files=@c2.jpg "$B/predict/plates/auto?same_plate=true"
curl -F files=@plate.jpg "$B/predict/plates/multiframe?engine=mflpr2&scale=1"
curl -F files=@a.jpg -F files=@b.jpg "$B/predict/plates/multiframe"
curl -F files=@scene.jpg $B/predict/plates/batch -o plates.jpg
curl -F files=@scene.jpg "$B/predict/batch?format=json"
curl -F file=@clip.mp4 "$B/predict/plates/video"
```

## Lỗi

| Mã | Khi nào |
|---|---|
| 400 | file không đọc được, thiếu file, `engine` / `format` sai |
| 413 | request trên 1 GB, file vượt giới hạn (ảnh 50 MB, video/zip 500 MB), ảnh hoặc frame trên 100 MP |
| 500 | lỗi xử lý |
| 503 | engine gộp biển không khả dụng |

Body: `{"detail": "<lý do>"}`
