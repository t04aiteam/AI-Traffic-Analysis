"""Per-crop latency of fast-plate-ocr as the service calls it (one crop per run()), CPU vs CUDA, interleaved rounds."""
import json, os, statistics as st, subprocess, sys, time
import cv2, numpy as np, torch
import onnxruntime as ort
from fast_plate_ocr import LicensePlateRecognizer

torch.zeros(1, device="cuda:0")
M = "cct-s-v2-global-model"
def used():
    out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
    return sum(int(l.split(",")[1]) for l in out.splitlines() if l.split(",")[0].strip() == str(os.getpid()))
def cpu(n):
    so = ort.SessionOptions()
    if n: so.intra_op_num_threads = n
    return lambda: LicensePlateRecognizer(M, providers=["CPUExecutionProvider"], sess_options=so)
def cuda(**kw):
    return lambda: LicensePlateRecognizer(M, providers=[("CUDAExecutionProvider", {"device_id": 0, **kw})])
SIDES = {"cpu_default": cpu(0), "cpu_1t": cpu(1), "cpu_4t": cpu(4), "cpu_8t": cpu(8),
         "cuda": cuda(), "cuda_heur": cuda(cudnn_conv_algo_search="HEURISTIC", arena_extend_strategy="kSameAsRequested")}
rng = np.random.default_rng(1)
crops, truth = [], []
for i in range(40):
    t = f"{rng.integers(11, 99)}{'ABCDEFGHKLMNPSTUVXYZ'[rng.integers(20)]}{rng.integers(10000, 99999)}"
    img = np.full((90, 330, 3), 235, np.uint8)
    cv2.putText(img, t, (12, 62), cv2.FONT_HERSHEY_SIMPLEX, 1.7, (20, 20, 20), 5)
    img = np.clip(img + rng.normal(0, 12, img.shape), 0, 255).astype(np.uint8)
    f = rng.uniform(0.35, 1.0)
    crops.append(cv2.resize(img, None, fx=f, fy=f)); truth.append(t)
print("ort", ort.__version__, ort.get_available_providers(), "load", os.getloadavg(), "affinity", len(os.sched_getaffinity(0)))
m, load, first = {}, {}, {}
for k, f in SIDES.items():
    b = used(); t = time.perf_counter(); m[k] = f(); load[k] = time.perf_counter() - t
    t = time.perf_counter(); m[k].run(crops[0], return_confidence=True); first[k] = time.perf_counter() - t
    print("LOAD", k, m[k].model.get_providers(), f"load_s={load[k]:.2f} first_ms={first[k]*1e3:.1f} mib+={used()-b}", flush=True)
rounds = {k: [] for k in SIDES}; texts = {k: None for k in SIDES}; errors = 0; bad = {k: 0 for k in SIDES}
order = list(SIDES)
for r in range(12):
    for k in (order if r % 2 == 0 else order[::-1]):
        ms = []
        out = []
        for c in crops:
            t = time.perf_counter()
            p = m[k].run(c, return_confidence=True)[0]
            ms.append((time.perf_counter() - t) * 1e3)
            out.append((p.plate, round(float(np.mean(p.char_probs)), 3)))
        if r >= 2: rounds[k].append((st.median(ms), sorted(ms)[37]))
        if texts[k] is None: texts[k] = out
        bad[k] += out != texts[k]
        time.sleep(0.05)
for k in SIDES:
    meds = [a for a, _ in rounds[k]]
    same = sum(a[0] == b[0] for a, b in zip(texts[k], texts["cpu_default"]))
    print("BENCH", json.dumps(dict(side=k, rounds=len(meds), crops_per_round=len(crops), p50_ms=round(st.median(meds), 2),
          range_ms=[round(min(meds), 2), round(max(meds), 2)], p95_ms=round(st.median(b for _, b in rounds[k]), 2),
          same_text_as_cpu=f"{same}/{len(crops)}", max_conf_diff=max(abs(a[1]-b[1]) for a, b in zip(texts[k], texts["cpu_default"])), unstable_rounds=bad[k])))
print("correct vs drawn text", sum(a[0] == t for a, t in zip(texts["cpu_default"], truth)), "/", len(truth), texts["cuda"][:4])
print("load after", os.getloadavg())
