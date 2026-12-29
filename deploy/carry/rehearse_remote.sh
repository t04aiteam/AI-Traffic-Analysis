#!/usr/bin/env bash
# Runs ON the rehearsal box (copied there by rehearse.sh). Never touches any container but its
# own scratch ones: copies of the API on a loopback port, with a copy of the model volume.
#
#   bash rehearse_remote.sh <carry dir> <image> <port> <base code tar> <base> <head>
#
# Round 1 runs the prod image as it is (Python 3.13, no CUDA): the GPU package must be skipped.
# Round 2 runs the same API on Python 3.10 (rehearse_py310.sh) with CUDA_VERSION=12.6 set on the
# container: the real package is installed, undone, cut off and installed again.
# Round 3 starts with the GPU package already there: it must stay as it is.
# Round 4 installs the package for the two other users an API can have: one that can write its own
# venv, and root. The other rounds run it as a user that cannot (the image's venv is root's).
# No GPU anywhere: the wheel's ONNX Runtime runs its CPU provider.
set -uo pipefail
case "$1" in /*) ;; *) echo "FAIL setup: carry dir must be absolute"; exit 1 ;; esac
dir="$1" image="$2" port="$3" base_tar="$4" base="$5" head="$6"
ctr=carry-rehearse-traffic-ai
vol=carry-rehearse-traffic-ai-models
models=traffic-ai-7862-models
py310=carry-rehearse-py310:cpu
ram=/dev/shm/carry-rehearse-py310/py310
site=/app/.venv/lib/python3.10/site-packages
wheel="$(sed -n 's/^WHEEL=//p' "$dir/kit/wheels/wheel.conf")"
package="$dir/kit/wheels/$(sed -n 's/^PACKAGE=//p' "$dir/kit/wheels/wheel.conf")"
side=/.traffic-ai-onnx   # where site.sh keeps the new files before the swap
export CONTAINER="$ctr" PORT="$port"

cleanup() { touch "$dir/tries.stop"; pkill -9 -f "$dir/kit/site.sh" 2>/dev/null; pkill -f "tail -n [+]1 -f $dir/kit/logs" 2>/dev/null; docker rm -f "$ctr" >/dev/null 2>&1; docker volume rm "$vol" >/dev/null 2>&1; true; }
grep -qx "$ctr" <<<"$(docker ps -a --format '{{.Names}}')" && { echo "FAIL setup: $ctr exists (an earlier run?)"; exit 1; }
trap cleanup EXIT
fail() { echo "FAIL $1"; for f in $(find "$dir/kit/logs" -name '*.log' -printf '%T@ %p\n' 2>/dev/null | sort -rn | head -2 | cut -d' ' -f2); do echo "--- $f"; tail -40 "$f"; done; exit 1; }
disk_ok() { local mb; mb="$(df -Pm / | awk 'NR == 2 { print $4 }')"; [ "$mb" -ge 10500 ] || fail "setup: only $mb MB free on this shared box, stopping"; }
healthy() { local _i; for _i in $(seq 1 100); do curl -sf -m 3 "127.0.0.1:$port/health" >/dev/null && return 0; sleep 3; done; return 1; }
run() { bash "$dir/kit/run.sh" "$@" < /dev/null > "$dir/out.txt" 2>&1; local rc=$?; cat "$dir/out.txt"; return $rc; }
done_line() { grep -q ">>> DONE: traffic-ai $base -> $head" <<<"$1"; }
on_base() { grep -q "running code: [0-9a-f]*, the same code as $base\|running code: $base," <<<"$1"; }
# Every ONNX Runtime file with its owner, mode and content; compiled .pyc files come and go.
package_owner() { docker exec "$ctr" stat -c %u:%g "$site/onnxruntime"; }
package_files() {
  docker exec -u 0 -w "$site" "$ctr" sh -c \
    'find . -path "./onnxruntime*" ! -name "*.pyc" ! -name __pycache__ -printf "%p %U:%G %m %l\n" | sort; find . -path "./onnxruntime*" -type f ! -name "*.pyc" -exec sha256sum {} + | sort -k2'
}
providers() { docker exec "$ctr" /app/.venv/bin/python -c "import onnxruntime as o; print(o.__version__, *o.get_available_providers())"; }

start() {  # $1 image, then extra docker run arguments: a fresh container that runs <base>'s code
  local from="$1"; shift
  disk_ok
  docker rm -f "$ctr" >/dev/null 2>&1
  docker run -d --name "$ctr" -p "127.0.0.1:$port:7862" --restart unless-stopped --cpus 4 --memory 8g --memory-swap 8g --oom-score-adj 1000 \
    -v "$vol:/home/traffic" -e PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK=True -e CUDA_VISIBLE_DEVICES= "$@" "$from" >/dev/null \
    || fail "setup: docker run"
  local owner; owner="$(docker exec "$ctr" stat -c %u:%g /app)"
  docker exec -u 0 -w /app "$ctr" sh -c 'rm -rf utils runtime.env DEPLOYED_VERSION scripts/gpu_residency_probe.py; find tracking -name "*.py" -delete'
  docker cp - "$ctr:/app" < "$base_tar" || fail "setup: base code"
  docker exec -u 0 -w /app "$ctr" chown -R "$owner" main.py utils tracking
  docker restart "$ctr" >/dev/null
  healthy || { docker logs --tail 40 "$ctr"; fail "setup: base code not healthy"; }
}
# During an apply, the API's user keeps trying to write in or move the side folder; $dir/tries gets what happened.
try_to_write_side() {
  while [ -d "$dir" ] && [ ! -e "$dir/tries.stop" ]; do
    docker exec "$ctr" sh -c '[ -d "$1" ] || exit 0; echo tried; [ ! -r "$1/onnxruntime" ] || echo read
      for p in "$1/x" "$1/onnxruntime/x" "$1/onnxruntime/__init__.py"; do touch "$p" 2>/dev/null && echo "WROTE $p"; done
      mv "$1" /tmp/side 2>/dev/null && echo "MOVED $1"' sh "$side" 2>/dev/null
    sleep 0.2
  done > "$dir/tries"
}
cut_apply() {  # $1 text in the apply log at which site.sh is killed (kill -9)
  local runner cut="" log pids
  touch "$dir/cut.mark"; sleep 1
  bash "$dir/kit/run.sh" apply < /dev/null > "$dir/cut.txt" 2>&1 &
  runner=$!
  for _ in $(seq 1 6000); do
    log="$(find "$dir/kit/logs" -name 'apply-*.log' -newer "$dir/cut.mark" | head -1)"
    if [ -n "$log" ] && grep -q "$1" "$log"; then
      pids="$(pgrep -f "$dir/kit/site.sh apply")"
      [ -n "$pids" ] || fail "rerun: no site.sh apply process to cut off"
      # shellcheck disable=SC2086  # one pid per word
      kill -9 $pids "$runner" 2>/dev/null; cut="$log"
      pkill -f "tail -n [+]1 -f $dir/kit/logs" 2>/dev/null
      break
    fi
    sleep 0.1
  done
  [ -n "$cut" ] || fail "rerun: could not cut the apply off at: $1"
  echo "  cut off: $(tail -1 "$cut")"
  ls "$dir"/kit/backups/*/IN_PROGRESS >/dev/null 2>&1 || fail "rerun: the cut-off apply left no IN_PROGRESS backup"
}

cleanup
docker volume create "$vol" >/dev/null
docker run --rm --name "$ctr-copy" -u 0 --network none -v "$models:/src:ro" -v "$vol:/dst" --entrypoint sh "$image" -c 'cp -a /src/. /dst/' \
  || { echo "FAIL setup: copy of the model volume"; exit 1; }

echo "== round 1: $image as it is"
start "$image"
out="$(run apply)"; rc=$?; echo "$out" | grep -v '^(runs' | tail -32 | sed 's/^/  apply| /'
[ $rc = 0 ] && done_line "$out" && grep -q "GPU package: not installed, because the wheel is for Python 3.10" <<<"$out" \
  && [ -z "$(ls -d "$dir"/kit/backups/*/onnx 2>/dev/null)" ] && echo "PASS wheel-skipped-on-wrong-python" || fail wheel-skipped-on-wrong-python

echo "== round 2: Python 3.10, CPU build of ONNX Runtime, CUDA_VERSION=12.6 set by hand"
start "$py310" -v "$ram:/opt/py310:ro" -e CUDA_VERSION=12.6
echo "setup: $ctr on 127.0.0.1:$port from $py310, running $base's code; ONNX Runtime $(providers)"
package_files > "$dir/package.before"
owner="$(package_owner)"
out="$(run check)"; echo "$out" | sed 's/^/  check| /'
on_base "$out" || fail "check did not identify the base"
grep -q "apply installs $wheel" <<<"$out" || fail "check does not plan the wheel"
package_files | cmp -s - "$dir/package.before" || fail "check changed the package"

out="$(run apply)"; rc=$?; echo "$out" | tail -45 | sed 's/^/  apply| /'
now="$(providers)"; echo "  ONNX Runtime now: $now"
[ $rc = 0 ] && done_line "$out" && grep -q "GPU package installed" <<<"$out" && grep -q CUDAExecutionProvider <<<"$now" \
  && [ "$(package_owner)" = "$owner" ] && echo "PASS install" || fail install

ver="$(docker exec "$ctr" head -1 /app/DEPLOYED_VERSION 2>/dev/null)"
if curl -sf -m 5 "127.0.0.1:$port/health" >/dev/null && [ "${ver%% *}" = "$head" ] && grep -q "fpo_device=cpu fpo_cpu_fallback=false" <<<"$out" && run status >/dev/null; then
  echo "PASS health"; else fail "health (DEPLOYED_VERSION: $ver)"; fi

out="$(run rollback)"; rc=$?; echo "$out" | tail -8 | sed 's/^/  rollback| /'
[ $rc = 0 ] && healthy || fail rollback
package_files > "$dir/package.after"
cmp "$dir/package.before" "$dir/package.after" || fail "rollback: the old ONNX Runtime files differ (owner, mode or content)"
echo "  ONNX Runtime now: $(providers); $(wc -l < "$dir/package.after") lines of owner, mode and sha256 the same as before the update"
out="$(run check)"
on_base "$out" && echo "PASS rollback" || fail "rollback left other code"

cut_apply "installing and restarting the API"
out="$(run apply)"; rc=$?; echo "$out" | tail -45 | sed 's/^/  rerun| /'
grep -q "previous apply was interrupted" <<<"$out" || fail "rerun did not resume the cut-off apply"
[ $rc = 0 ] && done_line "$out" && grep -q "GPU package installed" <<<"$out" || fail rerun
out="$(run apply)"; rc=$?; echo "$out" | tail -14 | sed 's/^/  again| /'
[ $rc = 0 ] && grep -q "ALREADY INSTALLED" <<<"$out" && done_line "$out" && grep -q "already has CUDA support" <<<"$out" \
  && echo "PASS rerun" || fail "rerun: a second apply did not say ALREADY INSTALLED"

run rollback >/dev/null || fail "rollback before the second cut"
cut_apply "backup of the installed ONNX Runtime"
docker stop "$ctr" >/dev/null
echo "  and the container is stopped, as after a reboot"
out="$(run apply)"; rc=$?; echo "$out" | tail -45 | sed 's/^/  resume| /'
[ $rc = 0 ] && done_line "$out" && grep -q CUDAExecutionProvider <<<"$(providers)" || fail "cut-in-package-step"
run rollback >/dev/null || fail "rollback after the resumed package step"
package_files | cmp - "$dir/package.before" && echo "PASS cut-in-package-step-then-stopped" || fail "cut-in-package-step: rollback did not bring the old package back"

# A package that imports in its side folder but breaks the API once it is in place.
docker exec -i -u 0 "$ctr" sh -c "cat > $site/sitecustomize.py" <<'PY'
import os, sys
if any(n.startswith("onnxruntime_gpu-") for n in os.listdir(os.path.dirname(__file__))):
    sys.modules["onnxruntime"] = None
PY
out="$(run apply)"; rc=$?; echo "$out" | tail -30 | sed 's/^/  broken| /'
[ $rc = 0 ] && done_line "$out" && grep -q ">>> GPU PACKAGE NOT INSTALLED: the test image was not read with it" <<<"$out" || fail "package-undone"
package_files | cmp - "$dir/package.before" || fail "package-undone: the old package is not back"
ver="$(docker exec "$ctr" head -1 /app/DEPLOYED_VERSION)"
[ "${ver%% *}" = "$head" ] && echo "PASS broken-package-undone-code-update-kept" || fail "package-undone: the code update was lost"

echo "== round 3: Python 3.10 with the GPU package already in the container"
start "$py310" -v "$ram:/opt/py310:ro" -e CUDA_VERSION=12.6
docker exec -u 0 "$ctr" rm -rf "$site/onnxruntime" "$site/onnxruntime-1.23.2.dist-info"
gzip -dc "$package" | docker cp - "$ctr:$site" || fail "setup: GPU package"
docker restart "$ctr" >/dev/null; healthy || fail "setup: base code with the GPU package"
package_files > "$dir/package.gpu"
out="$(run apply)"; rc=$?; echo "$out" | tail -25 | sed 's/^/  present| /'
[ $rc = 0 ] && done_line "$out" && grep -q "already has CUDA support; the wheel in this kit is not used" <<<"$out" || fail "gpu-package-already-there"
package_files | cmp - "$dir/package.gpu" && echo "PASS gpu-package-already-there-untouched" || fail "gpu-package-already-there: its files changed"
echo "== round 4: the GPU package for an API that can write its venv, then for an API that runs as root"
for who in venv-owner root; do
  if [ $who = root ]; then start "$py310" -v "$ram:/opt/py310:ro" -e CUDA_VERSION=12.6 --user 0 -e HOME=/home/traffic
  else
    start "$py310" -v "$ram:/opt/py310:ro" -e CUDA_VERSION=12.6
    docker exec -u 0 "$ctr" chown -R "$(docker exec "$ctr" id -u):$(docker exec "$ctr" id -g)" "$site" || fail "setup: venv owner"
  fi
  owner="$(package_owner)"
  if [ $who = venv-owner ]; then rm -f "$dir/tries.stop"; try_to_write_side & tries=$!; fi
  out="$(run apply)"; rc=$?; echo "$out" | tail -16 | sed "s/^/  $who| /"
  if [ $who = venv-owner ]; then
    touch "$dir/tries.stop"; wait "$tries"
    echo "  the API's user met the side folder $(grep -c tried "$dir/tries") times, could read it $(grep -c read "$dir/tries") times, and wrote or moved: $(grep "WROTE\|MOVED" "$dir/tries" || echo nothing)"
    grep -q read "$dir/tries" && ! grep -q "WROTE\|MOVED" "$dir/tries" || fail "gpu-package-api-$who: the side folder"
  fi
  echo "  API user $(docker exec "$ctr" id -u), ONNX Runtime owner before $owner, after $(package_owner)"
  [ $rc = 0 ] && done_line "$out" && grep -q "GPU package installed" <<<"$out" && [ "$(package_owner)" = "$owner" ] \
    && echo "PASS gpu-package-api-$who" || fail "gpu-package-api-$who"
done
echo "results files: $(find "$dir/kit" -maxdepth 1 -name 'results-*.tar.gz' | wc -l)"
echo "how long each finished step took, in order:"; find "$dir/kit/logs" -name "facts-*.txt" | sort -t- -k3 | xargs grep -h "^step " | sed "s/^/  /"
