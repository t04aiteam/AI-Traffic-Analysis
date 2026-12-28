"""Does dropping a PP-OCRv6 slot give its GPU memory back? Ad-hoc driver, box 222.

Uses the repo's own IdleModel slots and probe helpers. FPO is left out (no glibc-2.23
onnxruntime wheel for py3.12); the question here is Paddle (and torch for contrast).
"""
import json
import sys
import time
from types import SimpleNamespace

sys.path.insert(0, ".")
from scripts.gpu_residency_probe import gpu_used_mib, proc_used_mib, synthetic_images, torch_mib  # noqa: E402
from utils.traffic_analysis import TrafficAnalysisService  # noqa: E402

opts = SimpleNamespace(
    vehicle_weight="weights/vehicle/vehicle_yolov9s_640_30oct2025.pt",
    plate_weight="weights/plate/plate_yolo12n_640_2025.pt",
    vconf=0.6, pconf=0.25, plate_imgsz=1280, ocr_thres=0.9, ocr_engine="ppv6",
    sr_engine="none", device="cuda:0", read_plate=False, lang="en",
    model_idle_s=None, preload=False,
)
_free = 24576 - (gpu_used_mib(0) or 24576)
if _free < 5000:
    sys.exit(f"ABORT: only {_free} MiB free on the GPU")
svc = TrafficAnalysisService(opts)
frame, crop = synthetic_images()
rows = []


def snap(stage):
    time.sleep(2)
    r = {"stage": stage, "process_mib": proc_used_mib(), "gpu_used_mib": gpu_used_mib(0), **torch_mib()}
    if r["gpu_used_mib"] and r["gpu_used_mib"] > 23500:
        sys.exit("ABORT: GPU over 23.5 GB in use, stopping to protect other workloads")
    rows.append(r)
    print(json.dumps(r), flush=True)


snap("baseline (torch imported, nothing loaded)")
for cycle in range(1, 4):
    t0 = time.monotonic()
    for _ in range(5):
        svc._ocr_plates_ppocr(crop)
        svc._ocr_predict(crop)
    print(f"cycle {cycle} ppocr 10 calls {time.monotonic()-t0:.1f}s", flush=True)
    snap(f"cycle {cycle}: paddle ppv6 loaded + used")
    svc.ocr.unload()
    snap(f"cycle {cycle}: paddle ppv6 unloaded")
    t0 = time.monotonic()
    for _ in range(5):
        svc.process_frame(frame, svc.live_stream)
    print(f"cycle {cycle} yolo 5 frames {time.monotonic()-t0:.1f}s", flush=True)
    snap(f"cycle {cycle}: yolo loaded + used")
    svc.vehicle_detector.unload()
    svc.plate_detector.unload()
    snap(f"cycle {cycle}: yolo unloaded")
json.dump(rows, open("paddle_release_222.json", "w"), indent=2)
print("DONE")
