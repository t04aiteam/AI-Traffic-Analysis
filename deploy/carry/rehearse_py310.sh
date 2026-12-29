#!/usr/bin/env bash
# Runs ON the rehearsal box (copied there by rehearse.sh). Box 222's prod image is Python 3.13,
# the onnxruntime-gpu wheel is for the Python 3.10 c09 is thought to run. This makes a scratch
# image that runs the same API on Python 3.10 with the CPU build of ONNX Runtime:
#   - the heavy packages (torch, paddle, ...) sit in RAM (/dev/shm), mounted read-only;
#   - only a small venv with pip and onnxruntime is in the image, as on c09, so replacing
#     onnxruntime is a real change to an image layer.
#
#   bash rehearse_py310.sh build <prod image>   # carry-rehearse-py310:cpu
#   bash rehearse_py310.sh clean <prod image>   # removes the image and the RAM folder
set -euo pipefail

img=carry-rehearse-py310:cpu
ctr=carry-rehearse-py310-build
# /dev/shm is shared with other users, and clean empties this folder as root. So it is used only when
# it is ours: a real folder, not a link, owned by this user, mode 0700. The files the scratch
# containers mount are in py310/ inside it, readable by the API's user.
ram=/dev/shm/carry-rehearse-py310
files="$ram/py310"
ours() { [ -d "$ram" ] && [ ! -L "$ram" ] && [ "$(stat -c '%u %a' "$ram")" = "$(id -u) 700" ]; }
refuse() { echo "py310: $ram is not a folder of ours (not a link, owner $(id -un), mode 0700); not touching it" >&2; exit 1; }
prod="${2:-}"
[ -n "$prod" ] || { echo "usage: rehearse_py310.sh build <prod image> | clean <prod image>" >&2; exit 2; }
case "${1:-}" in
  clean)
    docker rm -f "$ctr" >/dev/null 2>&1 || true
    docker rmi "$img" >/dev/null 2>&1 || true
    [ -e "$ram" ] || [ -L "$ram" ] || exit 0
    ours || refuse
    docker run --rm --name "$ctr" --network none -u 0 -v "$ram:/ram" --entrypoint sh "$prod" -c 'rm -rf /ram/*' || true
    rmdir "$ram" 2>/dev/null || true
    [ ! -d "$ram" ] || { echo "clean: $ram is still there"; exit 1; }
    exit 0 ;;
  build) ;;
  *) echo "usage: rehearse_py310.sh build <prod image> | clean <prod image>" >&2; exit 2 ;;
esac
if [ -e "$ram" ] || [ -L "$ram" ]; then ours || refuse; fi
if docker image inspect "$img" >/dev/null 2>&1 && [ -f "$ram/READY" ]; then echo "py310: reusing $img"; exit 0; fi
[ ! -e "$ram" ] || { echo "py310: $ram exists but is not finished; run: bash rehearse_py310.sh clean $prod" >&2; exit 1; }
[ "$(df -Pm / | awk 'NR == 2 { print $4 }')" -ge 11000 ] || { echo "py310: under 11 GB free on /" >&2; exit 1; }
[ "$(df -Pm /dev/shm | awk 'NR == 2 { print $4 }')" -ge 16000 ] || { echo "py310: under 16 GB free in /dev/shm" >&2; exit 1; }
mkdir -m 700 "$ram"; mkdir -m 755 "$files"; start="$(date +%s)"
docker run --name "$ctr" -u 0 --cpus 4 --memory 14g --memory-swap 14g --oom-score-adj 1000 \
  -e CUDA_VISIBLE_DEVICES= -v "$files:/opt/py310" --entrypoint nice "$prod" -n 19 sh -ec '
  export UV_PYTHON_DOWNLOADS=automatic UV_PYTHON_INSTALL_DIR=/opt/py310/python UV_CACHE_DIR=/opt/py310/tmp TMPDIR=/opt/py310/tmp UV_NO_PROGRESS=1
  unset UV_NO_CACHE; mkdir -p "$TMPDIR"
  uv python install 3.10
  mkdir /opt/py310/fusion
  cp -r /app/.venv/lib/python3*/site-packages/fusion_svc /app/.venv/lib/python3*/site-packages/eott /app/.venv/lib/python3*/site-packages/mf_lpr2 /opt/py310/fusion/
  rm -rf /app/.venv
  uv venv --seed --python 3.10 /app/.venv
  uv pip install --python /app/.venv/bin/python --link-mode copy --no-deps onnxruntime==1.23.2
  uv pip install --python /app/.venv/bin/python --target /opt/py310/site --link-mode hardlink \
    --torch-backend cpu \
    torch torchvision paddlepaddle==3.3.1 paddleocr==3.7.0 paddlex==3.7.1 ultralytics==8.4.68 opencv-python-headless numpy fast-plate-ocr==1.1.0 \
    fastapi uvicorn pydantic python-multipart httpx easydict onnx onnxruntime==1.23.2 protobuf filterpy \
    scikit-learn scikit-image tqdm pandas shapely pyclipper aiortc
  rm -rf /opt/py310/site/onnxruntime /opt/py310/site/onnxruntime-*.dist-info /opt/py310/tmp
  printf "%s\n" /opt/py310/site /opt/py310/fusion > /app/.venv/lib/python3.10/site-packages/carry_rehearsal.pth
  /app/.venv/bin/python -c "import torch, paddle, paddleocr, ultralytics, fast_plate_ocr, fusion_svc.adapters.eott_adapter, fusion_svc.adapters.mflpr2_adapter, onnxruntime as o, sys; print(sys.version.split()[0], torch.__version__, paddle.__version__, paddleocr.__version__, ultralytics.__version__, o.__version__, o.get_available_providers())"
' || { docker rm -f "$ctr" >/dev/null; echo "py310: build failed; run: bash rehearse_py310.sh clean $prod" >&2; exit 1; }
docker commit --change 'ENTRYPOINT []' --change 'CMD ["/app/.venv/bin/python","main.py"]' --change 'USER traffic' "$ctr" "$img" >/dev/null
docker rm "$ctr" >/dev/null
date > "$ram/READY"
echo "py310: $img ($(docker history --format '{{.Size}}' "$img" | head -1) on top of $prod), $(du -sm "$files" | cut -f1) MB in RAM, $(( $(date +%s) - start )) s"
