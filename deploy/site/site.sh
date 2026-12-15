#!/usr/bin/env bash
# Update the traffic-ai API on an offline server from this kit folder.
#
#   bash site.sh check      read-only: finds the API, checks the kit, says READY or why not
#   bash site.sh apply      backs up the running code, installs this kit, verifies it,
#                           and puts the old code back by itself if anything fails
#   bash site.sh rollback   puts back the code from the last apply's backup
#   bash site.sh status     version and health of the running API
#   bash site.sh probe      GPU memory check (~2 min, synthetic images) -> reports/*.json
#
# Works on a running Docker container that serves the API (found by its published
# port, 7862 by default). Code is copied in with `docker cp`; the image, weights,
# volumes and run flags are not touched. Every run writes a log under logs/.
# Overrides: CONTAINER=<name>, PORT=<host port>.
set -uo pipefail

KIT="$(cd "$(dirname "$0")" && pwd)"
# Only basic shell tools are needed on the host (no tar, unzip, python, seq or sha256sum):
# the code is unpacked and checked by docker and the API container itself.
missing=""
for t in grep sed tee head tail cat date mkdir rm mv sleep nohup kill; do command -v "$t" >/dev/null || missing="$missing $t"; done
[ -z "$missing" ] || { echo ">>> STOPPED: this server lacks basic commands:$missing. Nothing was changed."; exit 1; }
MODE="${1:-}"
PORT="${PORT:-7862}"
TS="${SITE_TS:-$(date +%Y%m%d-%H%M%S)}"
mkdir -p "$KIT/logs" "$KIT/backups"
LOG="$KIT/logs/$MODE-$TS.log"
RC="$KIT/logs/$MODE-$TS.rc"

# apply and rollback run detached from this terminal: if the SSH session drops midway they
# still finish (or roll back) on their own. This shell only shows the log until they end.
if { [ "$MODE" = apply ] || [ "$MODE" = rollback ]; } && [ -z "${SITE_DETACHED:-}" ]; then
  : > "$LOG"
  ss=""; command -v setsid >/dev/null && ss=setsid
  SITE_DETACHED=1 SITE_TS="$TS" nohup $ss bash "$0" "$MODE" </dev/null >/dev/null 2>&1 &
  printf '(runs in the background; safe if this SSH session drops. Log: %s)\n' "$LOG"
  tail -n +1 -f "$LOG" & tailpid=$!
  i=0; while [ ! -f "$RC" ] && [ $i -lt 2400 ]; do sleep 1; i=$((i+1)); done
  if [ ! -f "$RC" ]; then kill "$tailpid" 2>/dev/null; echo ">>> still running after 40 min; check later with: bash $0 status"; exit 1; fi
  sleep 1; kill "$tailpid" 2>/dev/null
  exit "$(cat "$RC")"
fi
if [ -n "${SITE_DETACHED:-}" ]; then
  trap 'echo $? > "$RC"' EXIT
  exec >>"$LOG" 2>&1
  exec 9>"$KIT/.lock"
  if command -v flock >/dev/null && ! flock -n 9; then echo ">>> STOPPED: another apply/rollback from this kit is still running"; exit 1; fi
else
  exec > >(tee -a "$LOG") 2>&1
fi

say()  { printf '%s\n' "$*"; }
ok()   { printf '  [ OK ] %s\n' "$*"; }
bad()  { printf '  [FAIL] %s\n' "$*"; }
die()  { printf '\n>>> STOPPED: %s\n>>> Nothing was changed by this step. Log: %s\n' "$*" "$LOG"; exit 1; }

usage() { sed -n '2,14p' "$0" | sed 's/^# \{0,1\}//'; exit 2; }
case "$MODE" in check|apply|rollback|status|probe) ;; *) usage ;; esac

VERSION="$(cat "$KIT/VERSION" 2>/dev/null || echo unknown)"
say "== traffic-ai site kit: $MODE  ($(date '+%F %T'))"
say "   kit version: $VERSION"

# ---------- shared checks ----------

need_docker() {
  command -v docker >/dev/null || { survey; die "docker is not installed here, so this kit cannot update the API. Bring back this log."; }
  local err; err="$(docker ps -q 2>&1 >/dev/null)" || {
    case "$err" in *permission*|*denied*) die "docker needs root here. Re-run: sudo bash $0 $MODE" ;; esac
    die "docker is not working: $err"
  }
}

find_python() {  # the interpreter the running API uses (a venv python, not just any python)
  local argv0 cand
  argv0="$(docker exec "$C" sh -c 'for p in /proc/[0-9]*; do a=$(tr "\\0" "\\n" < $p/cmdline 2>/dev/null); case "$a" in *main.py*|*uvicorn*) printf "%s" "$a" | head -1; exit 0;; esac; done; exit 1')" || argv0=""
  for cand in "$argv0" "$APPDIR/.venv/bin/python" python3 python; do
    case "$cand" in ""|*/uv|uv|sh|*/sh|bash|*/bash) continue ;; esac
    if docker exec -w "$APPDIR" "$C" "$cand" -c "import fastapi, cv2" >/dev/null 2>&1; then PY="$cand"; ok "API python: $PY"; return 0; fi
  done
  die "cannot find the python that runs the API inside $C (tried: $argv0, .venv, python3, python)"
}

redact() (  # subshell: set -f stays local  # logs leave the site. Allowlist: keep the program, `-m module`, script/module names
  # (*.py *.sh, pkg.mod:app), bare option names and a few plain words; every other word becomes ***.
  set -f   # no glob expansion of words like *
  local line w out first keep_next prev
  while IFS= read -r line || [ -n "$line" ]; do
    out=""; first=1; keep_next=0; prev=""
    for w in $line; do
      if [ "$first" = 1 ]; then first=0; case "$w" in *=*|*://*) w="***" ;; esac
      elif [ "$keep_next" = 1 ]; then keep_next=0; case "$w" in *[!A-Za-z0-9_.:]*) w="***" ;; esac
      elif [ "$w" = "-m" ]; then keep_next=1
      else case "$w" in
        --[a-z]*=*) w="${w%%=*}=***" ;;
        --[a-z]*) case "${w#--}" in *[!a-z0-9-]*) w="***" ;; esac ;;
        -[A-Za-z]) ;;
        -[A-Za-z]*) w="${w:0:2}***" ;;
        @reboot|export|exec|bash|sh|nohup|cd|\;|\&\&) ;;
        *.py|*.sh) case "$w" in *[!A-Za-z0-9_./-]*) w="***" ;; esac ;;
        *) case "$prev" in  # pkg.mod:app only as the app argument of a known server, checked strictly
             uvicorn|gunicorn|hypercorn)
               case "$w" in
                 [A-Za-z_]*:[A-Za-z_]*) case "${w%%:*}|${w#*:}" in *[!A-Za-z0-9_.\|]*|*\|*\|*) w="***" ;; esac ;;
                 *) w="***" ;;
               esac ;;
             *) w="***" ;; esac ;;
      esac; fi
      prev="$w"
      out="$out $w"
    done
    printf '%s\n' "${out# }"
  done
)

survey() {  # read-only: how the API runs on this box, when it is not a container this kit can update
  say "  --- how the API runs here (read-only survey) ---"
  say "  What listens on port $PORT:"
  (ss -ltnp 2>/dev/null || netstat -ltnp 2>/dev/null) | grep ":$PORT " | sed 's/^/    /' || say "    (nothing, or ss/netstat missing)"
  say "  Python API processes (main.py / uvicorn) outside Docker:"
  local p a found=0
  for p in /proc/[0-9]*; do
    a="$( { tr '\0' ' ' < "$p/cmdline"; } 2>/dev/null | redact)"   # process may exit meanwhile
    case "$a" in *main.py*|*uvicorn*) ;; *) continue ;; esac
    grep -q docker "$p/cgroup" 2>/dev/null && continue
    found=1; say "    pid ${p#/proc/}  dir $(readlink "$p/cwd" 2>/dev/null || echo '?')  cmd: $a"
  done
  [ "$found" = 1 ] || say "    none"
  boot_report
  if command -v docker >/dev/null; then
    say "  Running containers:"; docker ps --format '    {{.Names}}  {{.Image}}  {{.Ports}}' 2>/dev/null || say "    (docker not usable)"
  else say "  Docker: not installed"; fi
}

boot_report() {  # read-only: what starts things at boot
  say "  Started at boot by crontab (@reboot):"
  if command -v crontab >/dev/null; then (crontab -l 2>/dev/null | grep '@reboot' | redact | sed 's/^/    /') || say "    none for this user"
  else say "    (no crontab command)"; fi
  if command -v systemctl >/dev/null; then
    say "  systemd services that look related:"
    (systemctl list-units --type=service --no-legend 2>/dev/null | grep -iE 'traffic|alpr|plate|ocr|7862' | sed 's/^/    /') || say "    none"
  fi
}

restart_report() {  # sets AUTOREMOVE; says what happens to this container after a reboot
  local pol; pol="$(docker inspect -f '{{.HostConfig.RestartPolicy.Name}}' "$C")"
  AUTOREMOVE="$(docker inspect -f '{{.HostConfig.AutoRemove}}' "$C")"
  case "$pol" in
    always|unless-stopped) ok "after a reboot: Docker restarts it by itself (restart policy: $pol)" ;;
    on-failure) say "  [NOTE] restart policy on-failure: after a reboot it stays down unless a boot script starts it" ;;
    *) say "  [NOTE] no restart policy: after a reboot it stays down unless a boot script starts it" ;;
  esac
  [ "$AUTOREMOVE" = true ] && say "  [WARN] started with --rm: Docker deletes this container when it stops, and any update with it"
  boot_report
}

find_container() {
  if [ -n "${CONTAINER:-}" ]; then C="$CONTAINER"; else
    local names; names="$(docker ps --filter "publish=$PORT" --format '{{.Names}}')"
    local n; n="$(printf '%s' "$names" | grep -c . || true)"
    if [ "$n" = 0 ]; then
      say "  No running container publishes port $PORT."; survey
      die "API container not found. If it runs under another port: PORT=<port> bash $0 $MODE ; if it is not Docker, bring back this log."
    fi
    [ "$n" = 1 ] || die "several containers publish $PORT ($names). Pick one: CONTAINER=<name> bash $0 $MODE"
    C="$names"
  fi
  docker inspect "$C" >/dev/null 2>&1 || die "container '$C' does not exist"
  CID="$(docker inspect -f '{{.Id}}' "$C")"
  NAME="$C"; C="$CID"   # from here on, docker calls hit this exact container even if the name is reused
  [ "$(docker inspect -f '{{.State.Running}}' "$C")" = true ] || die "container '$C' is not running"
  APPDIR="$(docker inspect -f '{{.Config.WorkingDir}}' "$C")"; APPDIR="${APPDIR:-/app}"
  docker exec "$C" test -f "$APPDIR/main.py" || die "no main.py in $C:$APPDIR; this is not the traffic-ai API"
  find_python
  ok "API container: $NAME  (image $(docker inspect -f '{{.Config.Image}}' "$C"), code in $APPDIR)"
}

health() {  # prints /health body; exit 1 if not 200
  docker exec "$C" "$PY" -c "
import sys, urllib.request
try:
    r = urllib.request.urlopen('http://127.0.0.1:${INNER_PORT:-7862}/health', timeout=5)
    sys.stdout.write(r.read().decode()); sys.exit(0 if r.status == 200 else 1)
except Exception as e:
    sys.stdout.write(str(e)); sys.exit(1)"
}

inner_port() {  # container-side port mapped to $PORT (default 7862)
  command -v awk >/dev/null || { INNER_PORT=7862; return 0; }
  INNER_PORT="$(docker port "$C" 2>/dev/null | awk -v p=":$PORT" '$0 ~ p"$" {split($1,a,"/"); print a[1]; exit}')"
  INNER_PORT="${INNER_PORT:-7862}"
}

wait_healthy() {  # $1 = seconds; needs new code's models_resident when $2=new
  local until=$(( $(date +%s) + $1 )) body
  while [ "$(date +%s)" -lt "$until" ]; do
    if body="$(health)"; then
      if [ "${2:-}" != new ] || grep -q '"models_resident"' <<<"$body"; then return 0; fi
    fi
    sleep 3
  done
  say "  last /health answer: ${body:-none}"
  return 1
}

verify_kit() {
  [ -f "$KIT/code.tar" ] && [ -f "$KIT/SHA256SUMS" ] || die "kit is incomplete (code.tar or SHA256SUMS missing). Copy the whole folder again."
  local how
  if command -v sha256sum >/dev/null; then how=host; (cd "$KIT" && sha256sum -c --quiet SHA256SUMS)
  elif command -v shasum >/dev/null; then how=host; (cd "$KIT" && shasum -a 256 -c --quiet SHA256SUMS)
  else
    # bare host: hash with the API container's python (file bytes go in on stdin)
    how="the API container (no sha256sum on this host)"
    local sum name got bad=0
    while read -r sum name; do
      [ -n "$name" ] || continue
      got="$(docker exec -i "$C" "$PY" -c "import hashlib,sys; print(hashlib.sha256(sys.stdin.buffer.read()).hexdigest())" < "$KIT/$name")"
      [ "$got" = "$sum" ] || { echo "  $name: checksum mismatch"; bad=1; }
    done < "$KIT/SHA256SUMS"
    [ "$bad" = 0 ]
  fi || die "kit files are damaged (checksum mismatch). Copy the folder again from the USB stick."
  ok "kit files intact (checksums match, checked on $how)"
}

smoke() {  # one synthetic image through the main plate endpoint; models load on first use
  docker exec -i "$C" "$PY" - "${INNER_PORT:-7862}" <<'PYEOF'
import json, sys, urllib.request, uuid
import cv2, numpy as np
img = np.full((480, 640, 3), 128, np.uint8)
cv2.rectangle(img, (250, 300), (390, 340), (255, 255, 255), -1)
cv2.putText(img, "30A12345", (255, 330), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
jpg = cv2.imencode(".jpg", img)[1].tobytes()
b = uuid.uuid4().hex
body = (f"--{b}\r\nContent-Disposition: form-data; name=\"files\"; filename=\"site_check.jpg\"\r\n"
        f"Content-Type: image/jpeg\r\n\r\n").encode() + jpg + f"\r\n--{b}--\r\n".encode()
req = urllib.request.Request(f"http://127.0.0.1:{sys.argv[1]}/predict/plates/auto", data=body,
                             headers={"Content-Type": f"multipart/form-data; boundary={b}"})
r = urllib.request.urlopen(req, timeout=300)
out = json.loads(r.read())
print("  smoke: HTTP", r.status, json.dumps(out)[:200])
# HTTP 200 is not enough: a per-image error (model failed to load, OCR crashed) also
# comes back as 200. The synthetic plate is clean, so the models must actually read it.
items = out.get("results") or []
item = items[0] if items else {}
plate = "".join(ch for ch in str(item.get("plate") or "") if ch.isalnum())
problems = []
if r.status != 200: problems.append(f"HTTP {r.status}")
if not items: problems.append("no results")
if item.get("error") or item.get("type") == "error": problems.append(f"error: {item.get('error') or item}")
if plate != "30A12345": problems.append(f"read {plate!r}, expected '30A12345'")
for p in problems: print("  smoke problem:", p)
sys.exit(1 if problems else 0)
PYEOF
}

# ---------- modes ----------

if [ "$MODE" = status ]; then
  need_docker; find_container; inner_port
  docker exec "$C" sh -c "cat '$APPDIR/DEPLOYED_VERSION' 2>/dev/null || echo 'deployed version: unknown (not installed by this kit)'"
  if body="$(health)"; then ok "health: $body"; else bad "health: $body"; exit 1; fi
  exit 0
fi

if [ "$MODE" = probe ]; then
  need_docker; find_container
  docker exec "$C" test -f "$APPDIR/scripts/gpu_residency_probe.py" || die "probe not installed; run apply first"
  mkdir -p "$KIT/reports"; out="probe-$TS.json"
  docker exec -w "$APPDIR" "$C" sh -c 'if command -v timeout >/dev/null; then exec timeout "$@"; else shift; exec "$@"; fi' sh 900 "$PY" scripts/gpu_residency_probe.py --idle 20 --out "/tmp/$out" || bad "probe reported failures (see above)"
  docker cp "$C:/tmp/$out" "$KIT/reports/$out" && ok "report: $KIT/reports/$out  (bring this file back)"
  docker exec -u 0 "$C" rm -f "/tmp/$out"
  exit 0
fi

if [ "$MODE" = check ]; then
  need_docker; find_container; inner_port; verify_kit
  docker exec "$C" sh -c "cat '$APPDIR/DEPLOYED_VERSION' 2>/dev/null || echo '  running code: not installed by this kit before'"
  healthy=0; if body="$(health)"; then healthy=1; ok "API answers /health"; else bad "API does not answer /health now: $body"; fi
  say "  GPUs:"; (nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv,noheader 2>/dev/null || say "    nvidia-smi not available") | sed 's/^/    /'
  say "  Container GPU access: $(docker inspect -f '{{json .HostConfig.DeviceRequests}}' "$C")"
  say "  Container env (no secrets printed):"
  docker inspect -f '{{range .Config.Env}}{{println .}}{{end}}' "$C" | grep -E '^(ALPR_DEVICE|MODEL_|CUDA_VISIBLE|VEHICLE_WEIGHT|PLATE_WEIGHT|PORT|HOST)=' | sed 's/^/    /'
  say "  Disk free for backups: $(df -h "$KIT" 2>/dev/null | tail -1)"
  restart_report
  [ "$healthy" = 1 ] || die "API is not healthy right now; fix that before deploying (docker logs $C)"
  say ""; say ">>> READY. Next: bash $0 apply"
  exit 0
fi

fix_owner() {  # docker cp writes files as root; give them back to the owner of main.py
  docker exec -u 0 "$C" sh -c "o=\$(stat -c %u:%g '$APPDIR'); cd '$APPDIR' && chown -R \$o main.py utils scripts runtime.env DEPLOYED_VERSION 2>/dev/null; true"
}

restore_backup() {  # $1 = backup dir
  local b="$1"
  docker cp "$b/code/." "$C:$APPDIR/" || return 1
  fix_owner
  if [ -f "$b/no_runtime_env" ]; then docker exec -u 0 "$C" rm -f "$APPDIR/runtime.env"; fi
  [ -f "$b/code/DEPLOYED_VERSION" ] || docker exec -u 0 "$C" rm -f "$APPDIR/DEPLOYED_VERSION"
  docker exec -u 0 "$C" rm -rf "$APPDIR/.site_new"
  docker restart "$C" >/dev/null
}

if [ "$MODE" = rollback ]; then
  need_docker; find_container; inner_port
  B="$(ls -1d "$KIT"/backups/*/ 2>/dev/null | tail -1)"; B="${B%/}"
  for M in "$KIT"/backups/*/IN_PROGRESS; do [ -f "$M" ] && B="${M%/IN_PROGRESS}"; done
  [ -n "$B" ] && [ -f "$B/code/main.py" ] || die "no backup found in $KIT/backups"
  [ "$(cat "$B/container")" = "$NAME" ] || die "backup $B is for container $(cat "$B/container"), not $C"
  if [ -f "$B/container_id" ] && [ "$(cat "$B/container_id")" != "$CID" ]; then die "$C was re-created after backup $B was taken; restoring it would put stale code into the new container"; fi
  say "  restoring $B"
  restore_backup "$B" || die "could not copy the backup back"
  if wait_healthy 300; then ok "old code is back and healthy"; rm -f "$B/IN_PROGRESS"; exit 0; fi
  bad "restored, but /health does not answer. Look at: docker logs --tail 100 $C"; exit 1
fi

# ---------- apply ----------
need_docker; find_container; inner_port; verify_kit
for M in "$KIT"/backups/*/IN_PROGRESS; do
  [ -f "$M" ] || continue
  P="${M%/IN_PROGRESS}"
  owner="$(cat "$P/container" 2>/dev/null)"
  [ "$owner" = "$NAME" ] || die "an interrupted update of container '$owner' is pending ($P). Finish it first: CONTAINER=$owner bash $0 apply"
  if [ -f "$P/container_id" ] && [ "$(cat "$P/container_id")" != "$CID" ]; then
    say "  $C was re-created since the interrupted update ($P); its backup no longer applies, skipping it"
    mv "$M" "$P/OBSOLETE_container_recreated"; continue
  fi
  say "  a previous apply was interrupted ($P); restoring the code it backed up first"
  restore_backup "$P" && wait_healthy 300 || die "could not restore the interrupted update's backup; run: bash $0 rollback"
  rm -f "$M"; ok "old code restored and healthy"
done
running="$(docker exec "$C" head -1 "$APPDIR/DEPLOYED_VERSION" 2>/dev/null || true)"
if [ "$running" = "$VERSION" ]; then say ""; say ">>> ALREADY INSTALLED: $VERSION is running. Nothing to do."; exit 0; fi
restart_report >/dev/null
[ "$AUTOREMOVE" = true ] && die "this container was started with --rm: Docker deletes it when it stops, so the update would not last. Re-create it without --rm (and with --restart unless-stopped) first."
health >/dev/null || die "API is not healthy before the update; not touching it (docker logs $C)"
ok "API healthy before update"

B="$KIT/backups/$TS"; mkdir -p "$B/code"
printf '%s' "$NAME" > "$B/container"
printf '%s' "$CID" > "$B/container_id"
docker cp "$C:$APPDIR/main.py" "$B/code/main.py" && docker cp "$C:$APPDIR/utils" "$B/code/utils" \
  || die "could not back up the running code"
if docker exec "$C" test -f "$APPDIR/runtime.env"; then docker cp "$C:$APPDIR/runtime.env" "$B/code/runtime.env"
else : > "$B/no_runtime_env"; fi
docker exec "$C" test -f "$APPDIR/DEPLOYED_VERSION" && docker cp "$C:$APPDIR/DEPLOYED_VERSION" "$B/code/DEPLOYED_VERSION"
[ -s "$B/code/main.py" ] || die "backup is empty"
: > "$B/IN_PROGRESS"   # removed only when the update is verified or the old code is back
ok "backup of running code: $B"

# Stage and import-check the new code inside the container before it goes live.
docker exec -u 0 "$C" rm -rf "$APPDIR/.site_new"
docker exec -u 0 "$C" mkdir -p "$APPDIR/.site_new"
# docker unpacks the tar itself, so the host needs no tar/unzip/python
docker cp - "$C:$APPDIR/.site_new" < "$KIT/code.tar" || die "could not copy new code into the container"
docker exec -u 0 "$C" chmod -R a+rX "$APPDIR/.site_new"
if ! docker exec -w "$APPDIR" -e MODEL_PRELOAD=false "$C" sh -c 'if command -v timeout >/dev/null; then exec timeout "$@"; else shift; exec "$@"; fi' sh 300 "$PY" -c "import sys; sys.path[:0] = ['$APPDIR/.site_new', '$APPDIR']; import main; assert main.__file__.startswith('$APPDIR/.site_new/'), main.__file__" > "$KIT/logs/import-$TS.log" 2>&1; then
  tail -20 "$KIT/logs/import-$TS.log"
  docker exec -u 0 "$C" rm -rf "$APPDIR/.site_new"
  die "new code fails to import in this container (missing package?). Running API untouched."
fi
ok "new code imports cleanly inside the container"

say "  installing and restarting $C ..."
fail() {
  bad "$1"
  say "  >>> putting the old code back automatically"
  restore_backup "$B" && wait_healthy 300 && { rm -f "$B/IN_PROGRESS"; say ">>> ROLLED BACK: the old version is running again. Bring back $LOG"; exit 1; }
  say ">>> ROLLBACK DID NOT COME BACK HEALTHY. Run: bash $0 rollback ; then: docker logs --tail 100 $C"; exit 1
}
docker exec -u 0 "$C" sh -c "cp -a '$APPDIR/.site_new/.' '$APPDIR/' && rm -rf '$APPDIR/.site_new'" || fail "copying files into place failed"
fix_owner
docker restart "$C" >/dev/null || fail "docker restart failed"
wait_healthy 300 new || fail "new version did not become healthy within 5 minutes"
ok "new version answers /health"
smoke || fail "test image through /predict/plates/auto failed"
ok "test image read OK"
printf '%s\n' "$VERSION" "installed $(date '+%F %T') from $KIT" > "$B/new_version"
docker cp "$B/new_version" "$C:$APPDIR/DEPLOYED_VERSION" && fix_owner || fail "could not record the installed version"
rm -f "$B/IN_PROGRESS"
say ""
say ">>> DONE. Running: $VERSION"
say "    Undo any time with: bash $0 rollback"
