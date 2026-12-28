"""Measure per-GPU memory through load -> infer -> idle unload -> reload, offline.

Built for the prod L40 box: we only get there on deploy trips and its internet is
spotty, so this needs no network, no dataset (synthetic images only) and no running
API. It loads the real service in-process with a short idle window and writes one
JSON report (plus a printed table) to bring back.

    uv run scripts/gpu_residency_probe.py --api-port 7862  # live worker exit/reload
    uv run scripts/gpu_residency_probe.py --device cuda:0 --idle 20 --out probe.json
    uv run scripts/gpu_residency_probe.py --preflight   # model files cached? no GPU work

Run --preflight at home on the exact image first: a model that is not cached would
need the internet on site. Exit code 0 = every check passed.
"""

import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("YOLO_OFFLINE", "true")
os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")

from utils.defaults import DEFAULT_PLATE_IMGSZ  # noqa: E402


def gpu_used_mib(index: int) -> Optional[int]:
    """Device-wide used memory from nvidia-smi (works inside containers).

    Args:
        index: physical/visible GPU index for nvidia-smi.

    Returns:
        MiB used, or None without nvidia-smi.
    """
    if not shutil.which("nvidia-smi"):
        return None
    out = subprocess.run(
        [
            "nvidia-smi",
            f"--id={index}",
            "--query-gpu=memory.used",
            "--format=csv,noheader,nounits",
        ],
        capture_output=True,
        text=True,
        timeout=20,
    )
    try:
        return int(out.stdout.strip().splitlines()[0])
    except (ValueError, IndexError):
        return None


def proc_used_mib() -> Optional[int]:
    """This process's GPU memory per nvidia-smi (None when PIDs are namespaced).

    Returns:
        MiB, or None.
    """
    if not shutil.which("nvidia-smi"):
        return None
    out = subprocess.run(
        [
            "nvidia-smi",
            "--query-compute-apps=pid,used_memory",
            "--format=csv,noheader,nounits",
        ],
        capture_output=True,
        text=True,
        timeout=20,
    )
    total, seen = 0, False
    for line in out.stdout.splitlines():
        pid, _, mem = line.partition(",")
        if pid.strip() == str(os.getpid()):
            total += int(mem.strip())
            seen = True
    return total if seen else None


def rss_mib() -> Optional[int]:
    """Resident host memory of this process (the CPU-box view).

    Returns:
        MiB, or None without psutil.
    """
    try:
        import psutil
    except ImportError:
        return None
    return psutil.Process().memory_info().rss // 2**20


def torch_mib() -> Dict[str, float]:
    """Torch allocator view of the current device.

    Returns:
        allocated/reserved MiB.
    """
    import torch

    if not torch.cuda.is_available():
        return {}
    return {
        "torch_allocated_mib": round(torch.cuda.memory_allocated() / 2**20, 1),
        "torch_reserved_mib": round(torch.cuda.memory_reserved() / 2**20, 1),
    }


def snapshot(stage: str, svc: Any, gpu_index: int, baseline: Optional[int]) -> Dict:
    """One measurement row.

    Args:
        stage: label.
        svc: the service (None before it exists).
        gpu_index: nvidia-smi GPU index.
        baseline: device MiB before this process touched the GPU.

    Returns:
        Row dict.
    """
    time.sleep(1.0)  # let async frees settle
    used = gpu_used_mib(gpu_index)
    row: Dict[str, Any] = {
        "stage": stage,
        "t": round(time.time(), 1),
        "gpu_used_mib": used,
        "delta_vs_baseline_mib": (used - baseline)
        if used is not None and baseline is not None
        else None,
        "process_mib": proc_used_mib(),
        "rss_mib": rss_mib(),
        **torch_mib(),
    }
    if svc is not None:
        row["resident"] = {n: s.loaded for n, s in svc.model_slots().items()}
    return row


def synthetic_images() -> List[Any]:
    """Synthetic inputs: a street-sized frame with a drawn plate, and a plate crop.

    Returns:
        [frame, crop] as BGR arrays.
    """
    import cv2
    import numpy as np

    frame = np.full((1080, 1920, 3), 90, np.uint8)
    cv2.rectangle(frame, (800, 600), (1120, 690), (255, 255, 255), -1)
    cv2.putText(
        frame, "51A12345", (815, 665), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 0), 4
    )
    crop = frame[600:690, 800:1120].copy()
    return [frame, crop]


def run_all(svc: Any, frame: Any, crop: Any) -> Dict[str, float]:
    """Exercise every model slot once, timing each.

    Args:
        svc: the service.
        frame: full frame.
        crop: plate crop.

    Returns:
        Seconds per step.
    """
    times = {}
    for name, fn in (
        ("process_frame", lambda: svc.process_frame(frame, svc.live_stream)),
        ("detect_plates_dual_ocr", lambda: svc.detect_plates_dual_ocr(frame)),
        ("dual_fpo", lambda: svc._ocr_plates_fpo(crop)),
        ("dual_ppocr", lambda: svc._ocr_plates_ppocr(crop)),
        ("primary_ocr", lambda: svc.read_primary_ocr(crop)),
        (
            "sr",
            lambda: svc.sr_engine.enhance(crop)
            if getattr(svc, "sr_engine", None) is not None
            else None,
        ),
    ):
        t0 = time.monotonic()
        fn()
        times[name] = round(time.monotonic() - t0, 2)
    return times


def residency_checks(svc: Any, rows: List[Dict], loads: Dict[str, int]) -> Dict[str, bool]:
    """Every slot must have loaded, unloaded when idle, reloaded and unloaded again.

    Args:
        svc: the service.
        rows: snapshot rows (stage -> resident map).
        loads: load count per slot.

    Returns:
        Check name to pass/fail.
    """
    by_stage = {r["stage"]: r.get("resident", {}) for r in rows}
    checks = {}
    for name, slot in svc.model_slots().items():
        checks[f"{name}: loaded after cold run"] = by_stage[
            "after first inference (cold)"
        ].get(name, False)
        checks[f"{name}: unloaded after idle"] = not by_stage["after idle unload"].get(
            name, True
        )
        checks[f"{name}: reloaded"] = by_stage["after reload"].get(name, False)
        checks[f"{name}: exactly 2 loads"] = loads.get(name) == 2
        checks[f"{name}: unloaded at end"] = not slot.loaded
    return checks


def build_opts(args: argparse.Namespace) -> SimpleNamespace:
    """Same options main.py builds, from the same env vars.

    Args:
        args: CLI args.

    Returns:
        Options namespace.
    """
    env = os.environ.get
    return SimpleNamespace(
        vehicle_weight=env(
            "VEHICLE_WEIGHT", "weights/vehicle/vehicle_yolov9s_640_30oct2025.pt"
        ),
        plate_weight=env("PLATE_WEIGHT", "weights/plate/plate_yolo12n_640_2025.pt"),
        dsort_weight=env("DSORT_WEIGHT", "weights/tracking/deepsort/ckpt.t7"),
        vconf=float(env("VEHICLE_CONF", "0.6")),
        pconf=float(env("PLATE_CONF", "0.25")),
        plate_imgsz=int(env("PLATE_IMGSZ", DEFAULT_PLATE_IMGSZ)),
        ocr_thres=float(env("OCR_THRESHOLD", "0.9")),
        ocr_engine=env("OCR_ENGINE", "paddle").strip().lower(),
        fpo_model=env("FPO_MODEL", "cct-s-v2-global-model"),
        fpo_device=env("FPO_DEVICE", "auto"),
        sr_engine=env("SR_ENGINE", "none").strip().lower(),
        sr_scale=int(env("SR_SCALE", "2")),
        realesrgan_weight=env("REALESRGAN_WEIGHT", None),
        device=args.device,
        read_plate=True,
        lang="en",
        model_idle_s=args.idle,
        preload=False,
    )


def _block_network() -> None:
    """Point every HTTP proxy at a dead port and force offline model loading."""
    for var in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"):
        os.environ[var] = "http://127.0.0.1:9"
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")


def preflight(opts: SimpleNamespace) -> int:
    """Check weights exist and every OCR model loads with the network blocked.

    Args:
        opts: service options.

    Returns:
        Process exit code.
    """
    _block_network()
    opts.device = "cpu"
    ok = True
    for w in (opts.vehicle_weight, opts.plate_weight):
        exists = Path(w).is_file()
        ok &= exists
        print(f"{'ok ' if exists else 'MISSING'} weight {w}")
    from utils.traffic_analysis import TrafficAnalysisService

    svc = TrafficAnalysisService(opts)
    for name, slot in svc.model_slots().items():
        try:
            slot.warm()
            print(f"ok  model {name} loads offline")
        except Exception as e:  # noqa: BLE001 - report every failure
            ok = False
            print(f"FAIL model {name}: {type(e).__name__}: {e}")
    print("PREFLIGHT", "PASS" if ok else "FAIL")
    return 0 if ok else 1


def probe_api(port: int, output: str, gpu_from_host: bool = False) -> int:
    """Check two live inference/exit cycles. Require positive GPU PID attribution.

    Args:
        port: API port.
        output: report path.
        gpu_from_host: skip GPU PID checks here; a container often hides its GPU PIDs, so
            the caller measures the container's GPU memory with the host nvidia-smi.

    Returns:
        Process exit code.
    """
    import cv2
    import httpx

    report = {"samples": [], "verified": False}
    image = cv2.imencode(".jpg", synthetic_images()[1])[1].tobytes()
    with httpx.Client(
        base_url=f"http://127.0.0.1:{port}", timeout=300, trust_env=False
    ) as api:

        def health():
            return api.get("/health").raise_for_status().json()

        def sample(stage, state):
            if gpu_from_host:
                row = dict(stage=stage, health=state, at=time.time())
                report["samples"].append(row)
                print(row, flush=True)
                return {}
            result = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-compute-apps=pid,used_memory",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=20,
                check=True,
            )
            usage = {}
            for line in result.stdout.splitlines():
                pid, _, mib = line.partition(",")
                if pid.strip().isdigit():
                    key = int(pid)
                    usage[key] = usage.get(key, 0) + int(mib.strip())
            row = dict(stage=stage, health=state, gpu_mib_by_pid=usage)
            report["samples"].append(row)
            print(row, flush=True)
            return usage

        try:
            parent = health()["api_pid"]
            previous = None
            for cycle in (1, 2):
                data = (
                    api.post(
                        "/predict/plates/auto",
                        files={"files": ("plate.jpg", image, "image/jpeg")},
                    )
                    .raise_for_status()
                    .json()
                )
                item = data["results"][0]
                if item.get("error") or item.get("type") == "error":
                    raise RuntimeError(str(item))
                state = health()
                pid = state["worker_pid"]
                active = sample(f"active {cycle}", state)
                if not pid or pid == previous or state["api_pid"] != parent:
                    raise RuntimeError(
                        "Expected a new worker under the same API process"
                    )
                deadline = time.monotonic() + state["model_idle_unload_s"] + 30
                while state["worker_pid"] is not None:
                    if time.monotonic() > deadline:
                        raise RuntimeError(
                            "Worker still running. Check for concurrent requests."
                        )
                    time.sleep(1)
                    state = health()
                idle = sample(f"idle {cycle}", state)
                if state["api_pid"] != parent or any(state["models_resident"].values()):
                    raise RuntimeError("API restarted or still reports resident models")
                if not gpu_from_host and not active.get(pid):
                    raise RuntimeError(
                        "GPU PID not visible. Check host nvidia-smi and container PID mapping."
                    )
                if idle.get(pid) or idle.get(parent):
                    raise RuntimeError("API or worker still holds GPU memory")
                previous = pid
            report["verified"] = True
        except Exception as exc:
            report["error"] = str(exc)
            print("Probe failed:", exc)
        finally:
            Path(output).write_text(json.dumps(report, indent=2))
    return 0 if report["verified"] else 1


def main() -> int:
    """Run the probe.

    Returns:
        Process exit code.
    """
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--device", default=os.environ.get("ALPR_DEVICE", "cuda:0"))
    p.add_argument(
        "--gpu-index",
        type=int,
        default=None,
        help="nvidia-smi index (default: ordinal of --device; set it when "
        "CUDA_VISIBLE_DEVICES remaps)",
    )
    p.add_argument("--idle", type=float, default=20.0, help="idle unload seconds")
    p.add_argument("--out", default="gpu_residency_probe.json")
    p.add_argument("--preflight", action="store_true")
    p.add_argument("--api-port", type=int, help="probe the running API instead of standalone slots")
    p.add_argument(
        "--gpu-from-host",
        action="store_true",
        help="with --api-port: check the worker cycle only; GPU memory is measured on the host",
    )
    args = p.parse_args()
    if args.api_port:
        return probe_api(args.api_port, args.out, args.gpu_from_host)
    opts = build_opts(args)
    if args.preflight:
        return preflight(opts)

    _, _, idx = args.device.partition(":")
    gpu_index = args.gpu_index if args.gpu_index is not None else int(idx) if idx else 0
    if "CUDA_VISIBLE_DEVICES" in os.environ and args.gpu_index is None:
        visible = os.environ["CUDA_VISIBLE_DEVICES"].split(",")
        if visible[0].strip().isdigit():
            gpu_index = int(visible[int(idx or 0)])

    baseline = gpu_used_mib(gpu_index)
    rows: List[Dict] = [
        {"stage": "baseline (before this process)", "gpu_used_mib": baseline}
    ]
    from utils.traffic_analysis import TrafficAnalysisService

    t0 = time.monotonic()
    svc = TrafficAnalysisService(opts)
    rows.append(snapshot("service built, nothing loaded", svc, gpu_index, baseline))
    frame, crop = synthetic_images()

    cold = run_all(svc, frame, crop)
    rows.append(snapshot("after first inference (cold)", svc, gpu_index, baseline))
    warm = run_all(svc, frame, crop)
    rows.append(snapshot("after second inference (warm)", svc, gpu_index, baseline))

    deadline = time.monotonic() + args.idle * 3 + 30
    while any(s.loaded for s in svc.model_slots().values()):
        if time.monotonic() > deadline:
            break
        time.sleep(1)
    rows.append(snapshot("after idle unload", svc, gpu_index, baseline))

    reload_ = run_all(svc, frame, crop)
    rows.append(snapshot("after reload", svc, gpu_index, baseline))
    svc.unload_models()
    rows.append(snapshot("after unload_models()", svc, gpu_index, baseline))

    report = {
        "host": platform.node(),
        "device": args.device,
        "gpu_index": gpu_index,
        "gpu_name": subprocess.run(
            [
                "nvidia-smi",
                f"--id={gpu_index}",
                "--query-gpu=name",
                "--format=csv,noheader",
            ],
            capture_output=True,
            text=True,
        ).stdout.strip()
        if shutil.which("nvidia-smi")
        else None,
        "idle_s": args.idle,
        "ocr_engine": opts.ocr_engine,
        "seconds": {"cold": cold, "warm": warm, "reload": reload_},
        "total_s": round(time.monotonic() - t0, 1),
        "load_counts": {n: s.loads for n, s in svc.model_slots().items()},
        "unload_counts": {n: s.unloads for n, s in svc.model_slots().items()},
        "rows": rows,
    }
    report["checks"] = residency_checks(svc, rows, report["load_counts"])
    failed = [k for k, ok in report["checks"].items() if not ok]
    Path(args.out).write_text(json.dumps(report, indent=2))
    print(f"{'stage':34} {'gpu MiB':>8} {'delta':>7} {'proc':>6} {'torch res':>9} {'rss MiB':>8}")
    for r in rows:
        print(
            f"{r['stage']:34} {str(r.get('gpu_used_mib')):>8} "
            f"{str(r.get('delta_vs_baseline_mib')):>7} {str(r.get('process_mib')):>6} "
            f"{str(r.get('torch_reserved_mib')):>9} {str(r.get('rss_mib')):>8}"
        )
    print("cold s:", cold, "\nwarm s:", warm, "\nreload s:", reload_)
    print(f"report written to {args.out}")
    print("CHECKS", "PASS" if not failed else f"FAIL: {failed}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
