"""One model slot per process: load + first inference, peak GPU MiB of this PID per nvidia-smi.

Measures utils/gpu_admission.py MEASURED_OVER_CONTEXT_MIB. Subtract the `ctx` case. With
CTX_FIRST=1 the torch and paddle contexts exist before the load, as in a running service.

usage (repo root, PYTHONPATH=.): slot_need.py <case> [vehicle crops] [frame image]
case: ctx | vehicle_detector | plate_detector | ocr_paddle | deepsort_reid | dual_fpo
"""
import json, os, subprocess, sys, threading, time

peak = {"mib": 0, "n": 0}

def mine():
    out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True, timeout=20).stdout
    return sum(int(l.split(",")[1]) for l in out.splitlines() if l.split(",")[0].strip() == str(os.getpid()))

def sample():
    while True:
        m = mine()
        peak["n"] += 1
        peak["mib"] = max(peak["mib"], m)
        if m > 4800:
            print("ABORT over 4800 MiB", m, flush=True); os._exit(3)

case, count = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 1
import cv2, numpy as np, torch, paddle
import main
from utils.traffic_analysis import TrafficAnalysisService
from scripts.gpu_residency_probe import synthetic_images
o = main.opts
o.tracker = main.parse_tracker_kind("deepsort", None)
s = TrafficAnalysisService(o)
threading.Thread(target=sample, daemon=True).start()
frame = cv2.imread(sys.argv[3]) if len(sys.argv) > 3 else synthetic_images()[0]
frame = cv2.resize(frame, (1280, 720))
rng = np.random.default_rng(0)
crops = []
for _ in range(count):
    h, w = int(rng.integers(60, 360)), int(rng.integers(60, 420))
    y, x = int(rng.integers(0, 720 - h)), int(rng.integers(0, 1280 - w))
    crops.append(frame[y:y + h, x:x + w])
plate = frame[:90, :240].copy()
dev = s.opts.device
def ctx():
    torch.zeros(1, device=dev); paddle.set_device("gpu:0"); paddle.zeros([1])
run = {"ctx": ctx,
       "vehicle_detector": lambda: s.vehicle_detector(frame, verbose=False, device=dev),
       "plate_detector": lambda: s.plate_detector(frame, verbose=False, device=dev),
       "ocr_paddle": lambda: s.read_primary_ocr(plate),
       "deepsort_reid": lambda: s._reid(crops),
       "dual_fpo": lambda: s._ocr_plates_fpo(plate)}[case]
if os.environ.get("CTX_FIRST"):
    ctx(); time.sleep(1); print("ctx_mib", mine())
run(); time.sleep(1); first = mine(); p1 = peak["mib"]
for _ in range(5): run()
time.sleep(1)
prov = s._dual_fpo.model.get_providers() if case == "dual_fpo" else None
print("NEED", json.dumps(dict(case=case, count=count, first=first, peak_first=p1, steady=mine(), peak=peak["mib"], samples=peak["n"],
      torch_peak=round(torch.cuda.max_memory_reserved() / 2**20), providers=prov)), flush=True)
os._exit(0)
