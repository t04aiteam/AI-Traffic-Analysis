"""detect_plates_dual_ocr with FPO on CUDA vs CPU, interleaved in one process; splits FPO time from the rest.

cuda2 is a second CUDA service (A/A control). cpu_nospin turns off ONNX Runtime's busy-waiting threads.
"""
import copy, json, statistics as st, time
import cv2, numpy as np, onnxruntime as ort
import main
from fast_plate_ocr import LicensePlateRecognizer
from utils.traffic_analysis import TrafficAnalysisService
def svc(dev):
    o = copy.copy(main.opts); o.fpo_device = dev
    return TrafficAnalysisService(o)
S = {"cpu": svc("cpu"), "cuda": svc("auto"), "cpu_nospin": svc("cpu"), "cuda2": svc("auto")}
def nospin():
    so = ort.SessionOptions(); so.add_session_config_entry("session.intra_op.allow_spinning", "0")
    return LicensePlateRecognizer("cct-s-v2-global-model", providers=["CPUExecutionProvider"], sess_options=so)
S["cpu_nospin"]._dual_fpo._factory = nospin
rng = np.random.default_rng(3); scenes = []
for i in range(6):
    f = np.full((720, 1280, 3), 95, np.uint8)
    for x, y in ((150, 200), (600, 420), (950, 250)):
        cv2.rectangle(f, (x, y), (x + 230, y + 60), (240, 240, 240), -1)
        cv2.putText(f, f"{rng.integers(11,99)}A{rng.integers(10000,99999)}", (x + 8, y + 44), cv2.FONT_HERSHEY_SIMPLEX, 1.25, (15, 15, 15), 4)
    scenes.append(f)
acc = {k: 0.0 for k in S}; fp = {k: [] for k in S}; rest = {k: [] for k in S}; tot = {k: [] for k in S}; out = {}
for k, s in S.items():
    def timed(c, orig=s._ocr_plates_fpo, k=k):
        t = time.perf_counter(); r = orig(c); acc[k] += time.perf_counter() - t; return r
    s._ocr_plates_fpo = timed
    for f in scenes: s.detect_plates_dual_ocr(f)
for r in range(12):
    for k in (list(S) if r % 2 else list(S)[::-1]):
        acc[k] = 0.0; t = time.perf_counter()
        res = [s2 for f in scenes for s2 in [S[k].detect_plates_dual_ocr(f)]]
        d = (time.perf_counter() - t) * 1e3 / len(scenes); a = acc[k] * 1e3 / len(scenes)
        tot[k].append(d); fp[k].append(a); rest[k].append(d - a); out.setdefault(k, repr([[p["fpo"]["text"] for p in x] for x in res]))
R = lambda v: [round(st.median(v), 1), round(min(v), 1), round(max(v), 1)]
for k in S:
    print("E2E", json.dumps(dict(side=k, device=S[k].fpo_device, scene_ms=R(tot[k]), fpo_ms_per_scene=R(fp[k]), rest_ms=R(rest[k]), same_texts=out[k] == out["cpu"])))
