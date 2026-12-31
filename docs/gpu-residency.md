# GPU residency: idle unload and the L40 site check

## API worker lifetime

The Compose API and offline kit set `MODEL_IDLE_WORKER=1` and `MODEL_IDLE_UNLOAD_S=60`.
The public process serves health and documentation. It streams inference through a private
Unix socket to one child with lazy model loading. The first config request can start that
child to resolve the device. The API caches the result so repeated config and health
polls leave the timer alone. After the last active request finishes, 60 idle seconds
trigger child shutdown. Process exit frees CUDA contexts, including Paddle and Torch pools.
The target is **0 MiB attributed to traffic-ai**. Other applications can still use the GPU.

The next request pays for imports and model loading. Frame tracking starts fresh after
exit. Keep the timeout longer than any gap that should preserve tracking. A timeout of
zero disables both worker isolation and unloading. The single-process mode remains the
default for direct development runs.

## Per-model unloading

Each model (vehicle detector, plate detector, primary OCR, dual FPO, dual PP-OCRv6, SR) sits in
its own `IdleModel` slot (`utils/idle_model.py`). A slot loads its model on first use. It drops the
model after `MODEL_IDLE_UNLOAD_S` seconds without a call. The next call reloads it. One lock
covers load, call and unload, so:

- an inference never loses its model partway through;
- two cold requests load a model only once;
- a failed load (for example, CUDA OOM) leaves the slot empty, and the next call retries.

Requests to model endpoints (`/predict/*`, `/fuse`) keep each model they actually call loaded
until their last response byte is sent (`request_scope` in `utils/idle_model.py`), so a request that runs the detector and then
OCR never loses a model between the two calls. Holding does not reset a model's idle clock: the
clock counts from the model's last actual call, so traffic that never uses a model (or polls
`/health`, `/config`) cannot keep it loaded.

`GET /health` reports `models_resident` (slot → loaded), `model_idle_unload_s` and where fast-plate-ocr
runs (`fpo_device`, `fpo_cpu_fallback`).

| Env | Default | Prod GPU (docker-compose.yml) |
|---|---|---|
| `MODEL_IDLE_UNLOAD_S` | `0` (never unload) | `60` |
| `MODEL_IDLE_WORKER` | `0` | `1` |
| `MODEL_PRELOAD` | `true` (detectors and primary OCR load at startup) | child forces `false` |
| `ALPR_DEVICE` | `auto` → `cuda:0` | `cuda:0`. Each service sees one GPU (`device_ids`): API on GPU 0, webapp on GPU 1. The webapp is behind the `webapp` compose profile, so `docker compose up` starts the API only |
| `YOLO_OFFLINE` | unset | `true` (no ultralytics analytics or online checks) |
| `FPO_DEVICE` | `auto` (fast-plate-ocr on the same device as the rest) | `auto`; `cpu` keeps it off the GPU |

`cuda:N` now reaches every backend: YOLO uses `.to()`, fast-plate-ocr uses the ORT
`CUDAExecutionProvider` with `device_id: N`, and Paddle uses `device="gpu:N"` when it can. Before this change,
fast-plate-ocr and Paddle always ran on GPU 0.

PaddleOCR runs on the GPU only when Paddle itself sees that GPU. `uv.lock` installs `paddlepaddle`, the CPU
build, so after `uv sync` PaddleOCR runs on the CPU of a GPU server: it takes no GPU lock, needs no free GPU
memory, and the log says `PaddleOCR runs on the CPU` once per process. `paddlepaddle-gpu` puts it on the GPU.
Never pass `gpu:N` to a Paddle without CUDA: paddlex 3.7.1 switches to the CPU and turns oneDNN on in spite of
`enable_mkldnn=False` (`setdefault_by_model_name` in its `pp_option.py`), and PP-OCRv6 crashes in oneDNN.

fast-plate-ocr needs the CUDA build of ONNX Runtime. `onnxruntime` and `onnxruntime-gpu` install the
same Python package, so an environment gets exactly one: `onnxruntime-gpu` on Linux x86_64,
`onnxruntime` elsewhere. The CUDA major version must match a CUDA that is already loaded or on the
library path: `uv.lock` has torch with CUDA 13 and `onnxruntime-gpu` 1.27 (CUDA 13, NVIDIA driver 580
or later); the Docker image is Python 3.10 with CUDA 12.6, where pip picks 1.23.2 (CUDA 12). When the
CUDA session cannot start, ONNX Runtime uses the CPU. The service then logs one warning and
`GET /health` reports `fpo_device: "cpu"` with `fpo_cpu_fallback: true`.

The c09 carry brings two packages for Python 3.12: 1.27.0 for CUDA 13 and 1.26.0 for CUDA 12. The site kit
takes the one for torch's CUDA version, only when the API lacks CUDA support, and only when it fits the
API's Python and glibc. 1.27 finds the CUDA libraries that torch has loaded, so torch must be imported
first (`utils/traffic_analysis.py` does; a test holds it). When the API is a plain program, the package first
reads a test plate on the GPU next to the running API and is then swapped in by renaming folders; `rollback`
gives back the same files (`deploy/site/README.md`, "GPU package"). The CUDA 12.6 Docker image has
Python 3.10, which neither package fits: it stays as it is. A list of providers that names CUDA proves
nothing; `fpo_device: "cuda:N"` in `/health` after a plate read does.

Before it loads on the GPU, the plate reader asks for 200 MiB of free memory: 102 MiB measured, padded like
every other model (`utils/gpu_admission.py`). The old entry, 50 MiB, was below what it takes.

## Historical measurements with per-model unloading only

- The CUDA context stays allocated, roughly 300-500 MB per process per GPU. Only exiting the process frees it.
- On CPU, unloading frees almost no RAM. Measured on the Mac (M1, `--device cpu`, `OCR_ENGINE=ppv6`):
  RSS was 282 MB before anything loaded, 1105 MB after first inference, 979 MB after idle unload,
  999 MB after reload and 993 MB after a second unload. The allocator keeps freed pages, so only
  about 100 MB comes back. Memory does not grow across unload/reload cycles. **Keep
  `MODEL_IDLE_UNLOAD_S=0` on CPU box 222.**
- On GPU, unloading does give the memory back. Measured on box 222 (RTX 3090, paddlepaddle-gpu
  3.3.1 cu126, 3 load/unload cycles, `evals/gpu_residency/`): this process used 502 → 330 MiB
  for PP-OCRv6 load → unload in cycle 1 (before torch had made its CUDA context), then
  558 → 386 MiB in cycles 2 and 3; YOLO 486 → 386 MiB every cycle. Each unload frees ~170 MiB
  (Paddle) or ~100 MiB (YOLO); no growth after cycle 1. The 386 MiB floor is the CUDA contexts (torch + paddle), which only exiting frees.
  So per service on one GPU: ~350-400 MiB fixed, ~100-200 MiB per model that idle unload
  returns. Activations on real full-size images can be larger than this synthetic run.
- Cold reload on CPU (Mac) took 1.7 s for `detect_plates_dual_ocr` versus 0.6 s warm. The first
  load ever (PP-OCRv6) took 7 s.

## Site check on the L40 box

**Updating code on site:** use the offline kit in `deploy/site/` (`make_kit.sh` at home, then
`bash site.sh check | apply | probe` on the server; see `deploy/site/README.md`). It updates the
running container in place, sets `MODEL_IDLE_UNLOAD_S=60` through `runtime.env`, and rolls back
by itself on failure. Run `bash site.sh probe` during a quiet period. It exercises the live API twice
with a synthetic plate. Check `verified` in the JSON report. Each cycle requires a visible
GPU allocation for a new worker, an unchanged API PID, a null worker PID after idle and zero
MiB for both PIDs. If container and host PIDs differ, verify the mapping with
`docker top traffic-analysis-service` and host `nvidia-smi` during inference and after idle.
Missing PID evidence fails verification. The site environment needs HTTPX for Unix socket
transport. The kit checks imports before replacing code.

## Standalone model diagnostics

The following separate probe exercises model slots in a single process. It retains a
CUDA context and cannot verify worker exit.

Site access is rare, the trip is long and the site's internet is unreliable. Everything below
runs offline and produces one file to bring back.

**At home, before the trip** (on the exact image you will deploy):

1. Run `docker run --rm --network none -v $PWD/weights:/app/weights <image> python scripts/gpu_residency_probe.py --preflight`.
   It runs with no network at all, checks both
   weight files and loads every model slot. It must print `PREFLIGHT PASS`. If it fails, the
   image is missing a cached model (PaddleX models live in `~/.paddlex`, fast-plate-ocr models
   in its hub cache), and that model would need internet on site. Bake the cache into the image
   first.
2. Bring the image as a tarball (`docker save`), not a registry pull.

**On site:**

1. Deploy with `MODEL_IDLE_UNLOAD_S=60`. The compose file already sets this.
   If the box ever ran the webapp from an older compose file, `docker compose up` leaves that
   container running (compose ignores services outside the active profiles), still holding
   GPU memory. Remove it once: `docker rm -f traffic-webapp`, then check that `docker ps` shows
   only `traffic-analysis-service`.
2. Before starting the services, run the probe on each GPU:

   ```bash
   # each compose service sees one GPU (API: 0, webapp: 1), so --device is cuda:0 in both
   docker compose run --rm --no-deps -v $PWD:/out analysis-service \
     python scripts/gpu_residency_probe.py --device cuda:0 --idle 20 --out /out/probe_gpu0.json
   # GPU 1 has nothing on it in prod (webapp is profile-only); probe it only if you plan to use it
   docker compose --profile webapp run --rm --no-deps -v $PWD:/out webapp \
     python scripts/gpu_residency_probe.py --device cuda:0 --idle 20 --out /out/probe_gpu1.json
   ```

   Each run takes about 2 minutes and uses synthetic images only, no customer data. Inside
   a container `nvidia-smi` shows only its own GPU, as index 0.
3. Bring back both JSON files, plus `curl localhost:7862/health` taken after 15 idle minutes.

**Reading the report:**

- `after idle unload` `delta_vs_baseline_mib` should fall back near the CUDA context size. If it
  stays close to `after second inference`, the GPU memory was not returned. The usual cause is
  Paddle keeping its pool. Next step: run PP-OCR in a subprocess so its memory can be freed.
- Compare `after reload` with `after second inference`. Growth across cycles means a leak.
- `seconds.reload` is the latency a request pays after an idle gap. If that is too slow for the
  integrator, raise `MODEL_IDLE_UNLOAD_S`.

**Rollback without a rebuild:** set `MODEL_IDLE_UNLOAD_S=0` and restart the container.
