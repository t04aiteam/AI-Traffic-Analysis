#!/usr/bin/env bash
# Runs ON the rehearsal box (copied there by rehearse.sh). Never touches any container but its
# own scratch one: a copy of the prod image on a loopback port, with a copy of the model volume.
#
#   bash rehearse_remote.sh <carry dir> <image> <port> <base code tar> <base> <head>
#
# Prints PASS/FAIL per step: install, health, rollback, rerun. Removes its container, volume
# and carry dir on exit.
set -uo pipefail
case "$1" in /*) ;; *) echo "FAIL setup: carry dir must be absolute"; exit 1 ;; esac
dir="$1" image="$2" port="$3" base_tar="$4" base="$5" head="$6"
ctr=carry-rehearse-traffic-ai
vol=carry-rehearse-traffic-ai-models
models=traffic-ai-7862-models   # prod's model cache, mounted read-only to copy it
export CONTAINER="$ctr" PORT="$port"

cleanup() { pkill -9 -f "$dir/kit/site.sh" 2>/dev/null; pkill -f "tail -n [+]1 -f $dir/kit/logs" 2>/dev/null; docker rm -f "$ctr" >/dev/null 2>&1; docker volume rm "$vol" >/dev/null 2>&1; true; }
grep -qx "$ctr" < <(docker ps -a --format '{{.Names}}') && { echo "FAIL setup: $ctr exists (an earlier run?)"; exit 1; }
trap cleanup EXIT
fail() { echo "FAIL $1"; for f in $(ls -t "$dir"/kit/logs/*.log 2>/dev/null | head -2); do echo "--- $f"; tail -40 "$f"; done; exit 1; }
healthy() { local _i; for _i in $(seq 1 100); do curl -sf -m 3 "127.0.0.1:$port/health" >/dev/null && return 0; sleep 3; done; return 1; }
run() { bash "$dir/kit/run.sh" "$@" < /dev/null > "$dir/out.txt" 2>&1; local rc=$?; cat "$dir/out.txt"; return $rc; }

# ---------- stand-in for c09: the prod image, running <base>'s code ----------
cleanup
docker volume create "$vol" >/dev/null
docker run --rm -u 0 --network none -v "$models:/src:ro" -v "$vol:/dst" --entrypoint sh "$image" -c 'cp -a /src/. /dst/' \
  || { echo "FAIL setup: copy of the model volume"; exit 1; }
docker run -d --name "$ctr" -p "127.0.0.1:$port:7862" --restart unless-stopped --cpus 4 --memory 8g \
  -v "$vol:/home/traffic" -e PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK=True -e CUDA_VISIBLE_DEVICES= "$image" >/dev/null \
  || { echo "FAIL setup: docker run"; exit 1; }
owner="$(docker exec "$ctr" stat -c %u:%g /app)"
docker exec -u 0 -w /app "$ctr" sh -c 'rm -rf utils runtime.env DEPLOYED_VERSION scripts/gpu_residency_probe.py'
docker cp - "$ctr:/app" < "$base_tar" || { echo "FAIL setup: base code"; exit 1; }
docker exec -u 0 -w /app "$ctr" chown -R "$owner" main.py utils
docker restart "$ctr" >/dev/null
healthy || { docker logs --tail 40 "$ctr"; echo "FAIL setup: base code not healthy"; exit 1; }
echo "setup: $ctr on 127.0.0.1:$port from $image, running $base's main.py and utils/"

out="$(run check)"; echo "$out" | sed 's/^/  check| /'
grep -q "running code: [0-9a-f]*, the same code as $base\|running code: $base," <<<"$out" || fail "check did not identify the base"

# ---------- install + health ----------
out="$(run apply)"; rc=$?; echo "$out" | tail -25 | sed 's/^/  apply| /'
[ $rc = 0 ] && grep -q ">>> DONE: traffic-ai $base -> $head" <<<"$out" && echo "PASS install" || fail install

ver="$(docker exec "$ctr" head -1 /app/DEPLOYED_VERSION 2>/dev/null)"
if curl -sf -m 5 "127.0.0.1:$port/health" >/dev/null && [ "${ver%% *}" = "$head" ] && run status >/dev/null; then
  echo "PASS health"; else fail "health (DEPLOYED_VERSION: $ver)"; fi

# ---------- rollback ----------
out="$(run rollback)"; rc=$?; echo "$out" | tail -8 | sed 's/^/  rollback| /'
[ $rc = 0 ] && healthy || fail rollback
out="$(run check)"
grep -q "running code: [0-9a-f]*, the same code as $base\|running code: $base," <<<"$out" && echo "PASS rollback" || fail "rollback left other code"

# ---------- cut an apply off halfway, then run it again ----------
touch "$dir/cut.mark"; sleep 1   # the earlier apply logs also hold the line waited for below
bash "$dir/kit/run.sh" apply < /dev/null > "$dir/cut.txt" 2>&1 &
runner=$!
cut=""
for _ in $(seq 1 3000); do
  log="$(find "$dir/kit/logs" -name 'apply-*.log' -newer "$dir/cut.mark" | head -1)"
  if [ -n "$log" ] && grep -q "installing and restarting the API" "$log"; then
    pids="$(pgrep -f "$dir/kit/site.sh apply")"
    [ -n "$pids" ] || { ps -ef | grep -F "$dir/kit" | grep -v grep; fail "rerun: no site.sh apply process to cut off"; }
    kill -9 $pids "$runner" 2>/dev/null; cut="$log"
    pkill -f "tail -n [+]1 -f $dir/kit/logs" 2>/dev/null   # the killed apply's log follower
    break
  fi
  sleep 0.2
done
[ -n "$cut" ] || fail "rerun: could not cut the apply off"
echo "  cut off: $(tail -1 "$cut")"
ls "$dir"/kit/backups/*/IN_PROGRESS >/dev/null 2>&1 || fail "rerun: the cut-off apply left no IN_PROGRESS backup"
out="$(run apply)"; rc=$?; echo "$out" | tail -25 | sed 's/^/  rerun| /'
grep -q "previous apply was interrupted" <<<"$out" || fail "rerun did not resume the cut-off apply"
[ $rc = 0 ] && grep -q ">>> DONE: traffic-ai $base -> $head" <<<"$out" || fail rerun
out="$(run apply)"; rc=$?
[ $rc = 0 ] && grep -q "ALREADY INSTALLED" <<<"$out" && grep -q ">>> DONE: traffic-ai $base -> $head" <<<"$out" \
  && echo "PASS rerun" || fail "rerun: a second apply did not say ALREADY INSTALLED"
ls "$dir"/kit/results-*.tar.gz >/dev/null 2>&1 && echo "results files: $(ls "$dir"/kit/results-*.tar.gz | wc -l)"
