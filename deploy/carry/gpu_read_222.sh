#!/usr/bin/env bash
# Read one plate with fast-plate-ocr on box 222's RTX 3090, with the exact package of a built carry.
# The card is shared with other teams' production: get Logan's yes first.
#
#   bash deploy/carry/gpu_read_222.sh --no-gpu [<name>]   # everything except the card: safe at any time
#   bash deploy/carry/gpu_read_222.sh --gpu [<name>]      # the real read
#
# <name> is a carry in dist/ (default: the newest). Its package goes into the Python 3.12 scratch
# image (rehearse_py312.sh) the way site.sh installs it: side folder, then a move. The script adds
# CUDA 12.6 and cuDNN 9.5 libraries, reads the same
# drawn plate on the GPU and on the CPU, and removes everything it made.
#
# Needs, measured with --no-gpu on 2026-12-29: 5 GB of RAM (/dev/shm) and 157 s, 76 of them to build
# the scratch image. Disk while it runs: about 0.8 GB (the package packed and unpacked; computed).
# GPU memory: about 350 MiB (CUDA context 300, model 50; measured 2026-12-28 with another
# ONNX Runtime version).
# Those numbers are from the Python 3.10 package that older kits had; the script has not run since it moved to
# the CUDA 12 package for Python 3.12. `rehearse.sh --gpu cu12` tests that package in a whole update.
set -euo pipefail

mode="${1:-}"
case "$mode" in --gpu|--no-gpu) ;; *) sed -n '2,19p' "$0" | sed 's/^# \{0,1\}//'; exit 2 ;; esac
ctr=carry-rehearse-gpu-read   # the folder the scripts are copied to; a run adds its own suffix

if [ -z "${ON_BOX:-}" ]; then
  here="$(cd "$(dirname "$0")" && pwd)"
  host="${REHEARSE_HOST:-tnadmin@192.168.103.222}"
  dist="$here/../../dist"
  # shellcheck disable=SC2012  # carry names are plain
  name="${2:-$(cd "$dist" 2>/dev/null && ls -td traffic-ai-update-*/ 2>/dev/null | head -1)}"
  kit="$dist/${name%/}/kit"
  package="$(sed -n 's/^PACKAGE=//p' "$kit/wheels/cp312-cu12.conf" 2>/dev/null)" || true
  [ -n "$package" ] && (cd "$kit" && grep " wheels/$package\$" SHA256SUMS | shasum -a 256 -c --quiet) \
    || { echo "no good package in $kit: run build.sh first" >&2; exit 1; }
  echo "package of ${name%/}: $package"
  dir="nblong-t04/$ctr"
  ssh -o BatchMode=yes "$host" "mkdir -p '$dir'"
  scp -q "$kit/wheels/$package" "$here/gpu_read_222.sh" "$here/rehearse_py312.sh" "$host:$dir/"
  rc=0; ssh -o BatchMode=yes -o ServerAliveInterval=20 "$host" "ON_BOX=1 KEEP_PY310='${KEEP_PY310:-}' PACKAGE='$package' bash '$dir/gpu_read_222.sh' $mode" || rc=$?
  ssh -o BatchMode=yes "$host" "rm -rf '$dir'"
  exit "$rc"
fi

dir="$(cd "$(dirname "$0")" && pwd)"
py312=/dev/shm/carry-rehearse-py312/py312
site=/app/.venv/lib/python3.12/site-packages
image="$(docker inspect -f '{{.Config.Image}}' traffic-ai-7862)"
disk() { df -Pm / | awk 'NR == 2 { print $4 }'; }
before="$(disk)"; start="$(date +%s)"
[ "$before" -ge 11000 ] || { echo "only $before MB free on /; stopping" >&2; exit 1; }
gpu=(); card=""
if [ "$mode" = --gpu ]; then
  free="$(nvidia-smi --id=0 --query-gpu=memory.free --format=csv,noheader,nounits)"
  [ "$free" -ge 2000 ] || { echo "only $free MiB free on the card; stopping" >&2; exit 1; }
  gpu=(--gpus device=0); card=0
fi
# /dev/shm is shared with other users: a folder of this run's own, and no cleanup until it exists.
ram="$(mktemp -d /dev/shm/$ctr.XXXXXX)"
ctr="${ram##*/}"
cleanup() {
  docker rm -f "$ctr" >/dev/null 2>&1 || true
  [ ! -d "$ram" ] || docker run --rm --name "$ctr" --network none -u 0 -v "$ram:/ram" --entrypoint sh "$image" -c 'rm -rf /ram/*' || true
  rmdir "$ram" 2>/dev/null || true
  [ -n "${KEEP_PY310:-}" ] || bash "$dir/rehearse_py312.sh" clean "$image" || true
  echo "cleaned up; free disk $before -> $(disk) MB; took $(( $(date +%s) - start )) s"
}
trap cleanup EXIT
bash "$dir/rehearse_py312.sh" build "$image" 2>&1 | tail -1
limits=(--cpus 4 --memory 12g --memory-swap 12g --oom-score-adj 1000)
docker run --rm --name "$ctr" -u 0 "${limits[@]}" -v "$ram:/cuda" -v "$py312:/opt/py312:ro" --entrypoint sh carry-rehearse-py312:cpu -ec '
  export UV_CACHE_DIR=/cuda/tmp TMPDIR=/cuda/tmp UV_NO_PROGRESS=1; unset UV_NO_CACHE; mkdir -p "$TMPDIR"
  nice -n 19 uv pip install -q --python /app/.venv/bin/python --target /cuda/lib --link-mode hardlink --no-deps \
    "nvidia-cuda-runtime-cu12==12.6.*" "nvidia-cublas-cu12==12.6.*" "nvidia-cufft-cu12==11.3.*" "nvidia-curand-cu12==10.3.7.*" \
    "nvidia-cuda-nvrtc-cu12==12.6.*" "nvidia-cudnn-cu12==9.5.*"
  rm -rf /cuda/tmp'
libs="$(find "$ram/lib/nvidia" -maxdepth 2 -name lib -type d | sed "s|^$ram|/cuda|" | paste -sd: -)"
echo "RAM: $(du -sm "$ram" "$py312" | awk '{ s += $1 } END { print s }') MB in /dev/shm"

docker run -d --name "$ctr" -u 0 --network none "${gpu[@]}" "${limits[@]}" -e CUDA_VISIBLE_DEVICES="$card" -e LD_LIBRARY_PATH="$libs" \
  -v "$ram:/cuda:ro" -v "$py312:/opt/py312:ro" -v traffic-ai-7862-models:/home/traffic:ro --entrypoint sleep carry-rehearse-py312:cpu 900 >/dev/null
side=/.traffic-ai-onnx
docker exec "$ctr" mkdir -m 700 "$side"
gzip -dc "$dir/$PACKAGE" | docker cp - "$ctr:$side"
docker exec -w "$side" "$ctr" sh -ec 'rm -rf "$1/onnxruntime" "$1/onnxruntime-1.23.2.dist-info"; for n in *; do mv -T "$n" "$1/$n"; done; rmdir "$2"' sh "$site" "$side"
echo "libraries the CUDA provider cannot find: $(docker exec "$ctr" sh -c "ldd $site/onnxruntime/capi/libonnxruntime_providers_cuda.so" | grep 'not found' || echo none)"
docker exec -i "$ctr" /app/.venv/bin/python - "$mode" <<'PY'
import subprocess, sys, time
import cv2, numpy as np, onnxruntime
from fast_plate_ocr import LicensePlateRecognizer

img = np.full((60, 200, 3), 255, np.uint8)
cv2.putText(img, "30A12345", (12, 42), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 0), 3)
print("onnxruntime", onnxruntime.__version__, onnxruntime.get_available_providers())


def read(providers):
    r = LicensePlateRecognizer("cct-s-v2-global-model", providers=providers)
    first = r.run(img)
    t = time.perf_counter()
    for _ in range(20):
        r.run(img)
    ms = (time.perf_counter() - t) / 20 * 1000
    text = getattr(first[0], "plate", first[0])
    print(f"  session {r.model.get_providers()} read {text!r}, {ms:.1f} ms per read")
    return text, r.model.get_providers()


cpu, _ = read(["CPUExecutionProvider"])
if sys.argv[1] == "--gpu":
    text, providers = read([("CUDAExecutionProvider", {"device_id": 0})])
    print("  card:", subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip(), "used by everything on it")
    ok = "CUDAExecutionProvider" in providers and text == cpu
    print("PASS gpu-read" if ok else "FAIL gpu-read")
    sys.exit(not ok)
print("PASS everything except the card")
PY
