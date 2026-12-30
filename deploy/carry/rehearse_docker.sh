#!/usr/bin/env bash
# Runs ON the rehearsal box (copied there by rehearse.sh). Never touches any container but its
# own scratch ones: copies of the API on a loopback port, with a copy of the model volume.
#
#   bash rehearse_docker.sh <carry dir> <image> <port> <base code tar> <base> <head>
#
# It runs the prod image as it is: Python 3.13, no GPU. The kit's GPU packages are for Python 3.12, so each apply
# must say that none is installed and leave ONNX Runtime alone. Installing one is rehearsed by rehearse_native.sh.
set -uo pipefail
case "$1" in /*) ;; *) echo "FAIL setup: carry dir must be absolute"; exit 1 ;; esac
dir="$1" image="$2" port="$3" base_tar="$4" base="$5" head="$6"
ctr=carry-rehearse-traffic-ai
vol=carry-rehearse-traffic-ai-models
models=traffic-ai-7862-models
export CONTAINER="$ctr" PORT="$port"

cleanup() { pkill -9 -f "$dir/kit/site.sh" 2>/dev/null; pkill -f "tail -n [+]1 -f $dir/kit/logs" 2>/dev/null; docker rm -f "$ctr" >/dev/null 2>&1; docker volume rm "$vol" >/dev/null 2>&1; true; }
grep -qx "$ctr" <<<"$(docker ps -a --format '{{.Names}}')" && { echo "FAIL setup: $ctr exists (an earlier run?)"; exit 1; }
trap cleanup EXIT
fail() { echo "FAIL $1"; for f in $(find "$dir/kit/logs" -name '*.log' -printf '%T@ %p\n' 2>/dev/null | sort -rn | head -2 | cut -d' ' -f2); do echo "--- $f"; tail -40 "$f"; done; exit 1; }
disk_ok() { local mb; mb="$(df -Pm / | awk 'NR == 2 { print $4 }')"; [ "$mb" -ge 10500 ] || fail "setup: only $mb MB free on this shared box, stopping"; }
healthy() { local _i; for _i in $(seq 1 100); do curl -sf -m 3 "127.0.0.1:$port/health" >/dev/null && return 0; sleep 3; done; return 1; }
run() { bash "$dir/kit/run.sh" "$@" < /dev/null > "$dir/out.txt" 2>&1; local rc=$?; cat "$dir/out.txt"; return $rc; }
done_line() { grep -q ">>> DONE: traffic-ai $base -> $head" <<<"$1"; }
on_base() { grep -q "running code: [0-9a-f]*, the same code as $base\|running code: $base," <<<"$1"; }
# Every ONNX Runtime file with its owner, mode and content; compiled .pyc files come and go.
package_files() {
  docker exec -u 0 "$ctr" sh -c \
    'cd /app/.venv/lib/python3*/site-packages && find . -path "./onnxruntime*" ! -name "*.pyc" ! -name __pycache__ -printf "%p %U:%G %m %l\n" | sort; find . -path "./onnxruntime*" -type f ! -name "*.pyc" -exec sha256sum {} + | sort -k2'
}
providers() { docker exec "$ctr" /app/.venv/bin/python -c "import onnxruntime as o; print(o.__version__, *o.get_available_providers())"; }

start() {  # a fresh container that runs <base>'s code
  disk_ok
  docker rm -f "$ctr" >/dev/null 2>&1
  docker run -d --name "$ctr" -p "127.0.0.1:$port:7862" --restart unless-stopped --cpus 4 --memory 8g --memory-swap 8g --oom-score-adj 1000 \
    -v "$vol:/home/traffic" -e PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK=True -e CUDA_VISIBLE_DEVICES= "$image" >/dev/null \
    || fail "setup: docker run"
  local owner; owner="$(docker exec "$ctr" stat -c %u:%g /app)"
  docker exec -u 0 -w /app "$ctr" sh -c 'rm -rf utils runtime.env DEPLOYED_VERSION scripts/gpu_residency_probe.py; find tracking -name "*.py" -delete'
  docker cp - "$ctr:/app" < "$base_tar" || fail "setup: base code"
  docker exec -u 0 -w /app "$ctr" chown -R "$owner" main.py utils tracking
  docker restart "$ctr" >/dev/null
  healthy || { docker logs --tail 40 "$ctr"; fail "setup: base code not healthy"; }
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

start
echo "setup: $ctr on 127.0.0.1:$port from $image, running $base's code; ONNX Runtime $(providers)"
package_files > "$dir/package.before"
same_package() { package_files | cmp - "$dir/package.before"; }
no_package() { grep -q ">>> GPU PACKAGE NOT INSTALLED: the kit's package needs Python 3.12" <<<"$1" && same_package; }
out="$(run check)"; echo "$out" | sed 's/^/  check| /'
on_base "$out" || fail "check did not identify the base"

out="$(run apply)"; rc=$?; echo "$out" | grep -v '^(runs' | tail -32 | sed 's/^/  apply| /'
[ $rc = 0 ] && done_line "$out" || fail install
no_package "$out" && [ -z "$(ls -d "$dir"/kit/backups/*/onnx 2>/dev/null)" ] || fail "install: the GPU package does not fit here, and apply did not say so or changed ONNX Runtime"
echo "PASS install"

ver="$(docker exec "$ctr" head -1 /app/DEPLOYED_VERSION 2>/dev/null)"
if curl -sf -m 5 "127.0.0.1:$port/health" >/dev/null && [ "${ver%% *}" = "$head" ] && grep -q "fpo_device=cpu fpo_cpu_fallback=false" <<<"$out" && run status >/dev/null; then
  echo "PASS health"; else fail "health (DEPLOYED_VERSION: $ver)"; fi

out="$(run rollback)"; rc=$?; echo "$out" | tail -8 | sed 's/^/  rollback| /'
[ $rc = 0 ] && healthy || fail rollback
same_package || fail "rollback: ONNX Runtime files differ (owner, mode or content)"
out="$(run check)"
on_base "$out" && echo "PASS rollback" || fail "rollback left other code"

cut_apply "installing and restarting the API"
out="$(run apply)"; rc=$?; echo "$out" | tail -45 | sed 's/^/  rerun| /'
grep -q "previous apply was interrupted" <<<"$out" || fail "rerun did not resume the cut-off apply"
[ $rc = 0 ] && done_line "$out" && no_package "$out" || fail rerun
out="$(run apply)"; rc=$?; echo "$out" | tail -14 | sed 's/^/  again| /'
[ $rc = 0 ] && grep -q "ALREADY INSTALLED" <<<"$out" && done_line "$out" && echo "PASS rerun" || fail "rerun: a second apply did not say ALREADY INSTALLED"

echo "results files: $(find "$dir/kit" -maxdepth 1 -name 'results-*.tar.gz' | wc -l)"
echo "how long each finished step took, in order:"; find "$dir/kit/logs" -name "facts-*.txt" | sort -t- -k3 | xargs grep -h "^step " | sed "s/^/  /"
