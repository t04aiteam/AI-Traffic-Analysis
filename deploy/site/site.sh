#!/usr/bin/env bash
# Update the traffic-ai API on an offline server from this kit folder.
#
#   bash site.sh            guided: looks at how the API runs here, lists what can be done,
#                           recommends one, asks you to pick, then does it. Changes nothing
#                           until you pick. When no option is safe it says so: ask Claude.
#   bash site.sh check      read-only: the same findings and options, no question asked
#   bash site.sh apply      backs up the running code, installs this kit, verifies it,
#                           and puts the old code back by itself if anything fails
#   bash site.sh rollback   puts back the code from the last apply's backup
#   bash site.sh status     version and health of the running API
#   bash site.sh probe      GPU memory check (~2 min, synthetic images) -> reports/*.json
#
# The API can run in a Docker container (found by its published port, 7862 by default;
# code copied in with `docker cp`, image/weights/volumes/flags untouched) or as a plain
# python process on this host (found by the port it listens on; its files are swapped in
# place and it is restarted with the same command, folder, user and environment).
# Every run writes a log under logs/. Overrides: CONTAINER=<name>, PORT=<host port>.
set -uo pipefail

KIT="$(cd "$(dirname "$0")" && pwd)"
ME="${SITE_ME:-bash $0}"   # the command the operator types, for advice; a carry's kit/run.sh sets it
# In a carry (deploy/carry/build.sh) this file is kit/site.sh, next to CARRY, BASE and
# known_code.txt: check and apply then name the commit whose code runs, stop when it is no
# commit of this repo, and end a successful apply with ">>> DONE: <CARRY>".
# Only basic shell tools are needed on the host (no tar, unzip, python, seq or sha256sum):
# the code is unpacked and checked by the API's own python.
missing=""
for t in grep sed tee head tail cat date mkdir rm mv cp sleep nohup kill; do command -v "$t" >/dev/null || missing="$missing $t"; done
[ -z "$missing" ] || { echo ">>> STOPPED: this server lacks basic commands:$missing. Nothing was changed."; exit 1; }
MODE="${1:-plan}"
PORT="${PORT:-7862}"
TS="${SITE_TS:-$(date +%Y%m%d-%H%M%S)}"
mkdir -p "$KIT/logs" "$KIT/backups"
LOG="$KIT/logs/$MODE-$TS.log"
RC="$KIT/logs/$MODE-$TS.rc"

# apply and rollback run detached from this terminal: if the SSH session drops midway they
# still finish (or roll back) on their own. This shell only shows the log until they end.
if { [ "$MODE" = apply ] || [ "$MODE" = rollback ]; } && [ -z "${SITE_DETACHED:-}" ] && [ -z "${SITE_FOREGROUND:-}" ]; then  # SITE_FOREGROUND=1: no detaching (tests)
  : > "$LOG"
  ss=""; command -v setsid >/dev/null && ss=setsid
  SITE_DETACHED=1 SITE_TS="$TS" nohup $ss bash "$0" "$MODE" </dev/null >/dev/null 2>&1 &
  printf '(runs in the background; safe if this SSH session drops. Log: %s)\n' "$LOG"
  tail -n +1 -f "$LOG" & tailpid=$!
  i=0; while [ ! -f "$RC" ] && [ $i -lt 2400 ]; do sleep 1; i=$((i+1)); done
  if [ ! -f "$RC" ]; then kill "$tailpid" 2>/dev/null; echo ">>> still running after 40 min; check later with: $ME status"; exit 1; fi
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
carry_done() { [ -f "$KIT/CARRY" ] && say ">>> DONE: $(head -1 "$KIT/CARRY")"; return 0; }  # a carry's success line
CODE=""; CODE_KIND=""; BASE_NAME=""; CUDA_PROBLEM=""

usage() { sed -n '2,19p' "$0" | sed 's/^# \{0,1\}//'; exit 2; }
case "$MODE" in plan|check|apply|rollback|status|probe|boot) ;; *) usage ;; esac

VERSION="$(cat "$KIT/VERSION" 2>/dev/null || echo unknown)"
say "== traffic-ai site kit: $MODE  ($(date '+%F %T'))"
say "   kit version: $VERSION"

# ---------- reports (read-only) ----------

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

BOOT_LINES=""
boot_report() {  # read-only: what starts things at boot; keeps the raw lines in BOOT_LINES
  say "  Started at boot by crontab (@reboot):"
  if command -v crontab >/dev/null; then
    BOOT_LINES="$(crontab -l 2>/dev/null | grep '@reboot')"
    if [ -n "$BOOT_LINES" ]; then printf '%s\n' "$BOOT_LINES" | redact | sed 's/^/    /'; else say "    none for this user"; fi
  else say "    (no crontab command)"; fi
  if command -v systemctl >/dev/null; then
    say "  systemd services that look related:"
    (systemctl list-units --type=service --no-legend 2>/dev/null | grep -iE 'traffic|alpr|plate|ocr|7862' | sed 's/^/    /') || say "    none"
  fi
}

# ---------- finding the API: one of two kinds ----------
# KIND=docker: C (container ID), NAME, APPDIR, PY (python inside the container)
# KIND=native: APP_PID, APPDIR, PY (python on this host), APP_UID, UNIT (systemd unit or empty)
# OWNER/OWNER_ID label backups, so a backup is only ever restored into the API it came from.
KIND=""; PROBLEM=""; C=""; CID=""; NAME=""; APPDIR=""; PY=""; APP_PID=""; APP_UID=""; UNIT=""; INNER_PORT="$PORT"

docker_usable() {
  command -v docker >/dev/null || return 1
  local err; err="$(docker ps -q 2>&1 >/dev/null)" && return 0
  case "$err" in *permission*|*denied*) PROBLEM="docker needs root here. Re-run with sudo: sudo $ME $*" ;; esac
  return 1
}

find_docker_python() {  # the interpreter the running API uses (a venv python, not just any python)
  local argv0 cand
  argv0="$(docker exec "$C" sh -c 'for p in /proc/[0-9]*; do a=$(tr "\\0" "\\n" < $p/cmdline 2>/dev/null); case "$a" in *main.py*|*uvicorn*) printf "%s" "$a" | head -1; exit 0;; esac; done; exit 1')" || argv0=""
  for cand in "$argv0" "$APPDIR/.venv/bin/python" python3 python; do
    case "$cand" in ""|*/uv|uv|sh|*/sh|bash|*/bash) continue ;; esac
    if docker exec -w "$APPDIR" "$C" "$cand" -c "import fastapi, cv2" >/dev/null 2>&1; then PY="$cand"; return 0; fi
  done
  PROBLEM="cannot find the python that runs the API inside container $NAME (tried: $argv0, .venv, python3, python)"; return 1
}

find_docker() {  # 0 = found; 1 = no container on the port (PROBLEM empty) or a real problem (PROBLEM set)
  if [ -n "${CONTAINER:-}" ]; then C="$CONTAINER"; else
    local names n; names="$(docker ps --filter "publish=$PORT" --format '{{.Names}}')"
    n="$(printf '%s' "$names" | grep -c . || true)"
    [ "$n" = 0 ] && return 1
    [ "$n" = 1 ] || { PROBLEM="several containers publish port $PORT ($names). Pick one: CONTAINER=<name> $ME $MODE"; return 1; }
    C="$names"
  fi
  docker inspect "$C" >/dev/null 2>&1 || { PROBLEM="container '$C' does not exist"; return 1; }
  CID="$(docker inspect -f '{{.Id}}' "$C")"
  NAME="$C"; C="$CID"   # from here on, docker calls hit this exact container even if the name is reused
  [ "$(docker inspect -f '{{.State.Running}}' "$C")" = true ] || { PROBLEM="container '$NAME' is not running"; return 1; }
  APPDIR="$(docker inspect -f '{{.Config.WorkingDir}}' "$C")"; APPDIR="${APPDIR:-/app}"
  case "$APPDIR" in *[!A-Za-z0-9._/-]*) PROBLEM="the container's code folder has unusual characters ($APPDIR)"; return 1 ;; esac
  docker exec "$C" test -f "$APPDIR/main.py" || { PROBLEM="no main.py in $NAME:$APPDIR; this is not the traffic-ai API"; return 1; }
  find_docker_python || return 1
  KIND=docker; OWNER="$NAME"; OWNER_ID="$CID"
  if command -v awk >/dev/null; then
    INNER_PORT="$(docker port "$C" 2>/dev/null | awk -v p=":$PORT" '$0 ~ p"$" {split($1,a,"/"); print a[1]; exit}')"
  fi
  INNER_PORT="${INNER_PORT:-7862}"
  return 0
}

listen_inodes() {  # socket inodes listening on TCP $PORT, from /proc (no ss/netstat needed)
  local f hex loc st inode
  hex="$(printf '%04X' "$PORT")"
  for f in /proc/net/tcp /proc/net/tcp6; do
    [ -r "$f" ] || continue
    while read -r _ loc _ st _ _ _ _ _ inode _; do
      if [ "$st" = 0A ] && [ "${loc##*:}" = "$hex" ]; then printf '%s\n' "$inode"; fi
    done < "$f"
  done
}
port_busy() { [ -n "$(listen_inodes)" ]; }

listen_pids() {  # pids holding a listening socket on $PORT
  local inodes p fd l i
  inodes="$(listen_inodes)"
  [ -n "$inodes" ] || return 0
  for p in /proc/[0-9]*; do
    for fd in "$p"/fd/*; do
      l="$(readlink "$fd" 2>/dev/null)" || continue
      case "$l" in socket:\[*\]) for i in $inodes; do [ "$l" = "socket:[$i]" ] && { printf '%s\n' "${p#/proc/}"; break 2; }; done ;; esac
    done
  done
}

unit_prop() {  # $1 unit, $2 Restart|enabled; works without a D-Bus session (reads the unit files)
  local v=""
  if [ "$2" = enabled ]; then v="$(systemctl is-enabled "$1" 2>/dev/null)"
    [ -n "$v" ] || { ls /etc/systemd/system/*.wants/"$1" >/dev/null 2>&1 && v=enabled; }
  else v="$(systemctl show -p "$2" --value "$1" 2>/dev/null)"
    [ -n "$v" ] || v="$(sed -n "s/^$2=//p" /etc/systemd/system/"$1" /usr/lib/systemd/system/"$1" /lib/systemd/system/"$1" 2>/dev/null | tail -1)"
  fi
  printf '%s' "$v"
}
find_native() {
  [ -r /proc/net/tcp ] || return 1
  local pids p top="" pp hex
  hex="$(printf '%04X' "$PORT")"
  port_busy || return 1
  pids="$(listen_pids)"
  [ -n "$pids" ] || { PROBLEM="something listens on port $PORT but this user cannot see which program. Re-run with sudo: sudo $ME $MODE"; return 1; }
  for p in $pids; do  # uvicorn workers share the socket: keep the one whose parent is not in the set
    pp="$(sed -n 's/^PPid:[[:space:]]*//p' "/proc/$p/status" 2>/dev/null)"
    grep -qx "$pp" <<<"$pids" || top="$top $p"
  done
  set -- $top
  [ $# = 1 ] || { PROBLEM="several programs listen on port $PORT (pids:$top)"; return 1; }
  APP_PID="$1"
  grep -q docker "/proc/$APP_PID/cgroup" 2>/dev/null && { PROBLEM="port $PORT belongs to a Docker container this user cannot manage. Re-run with sudo: sudo $ME $MODE"; return 1; }
  local cmd; cmd="$(tr '\0' ' ' < "/proc/$APP_PID/cmdline" 2>/dev/null)"
  case "$cmd" in docker-proxy*|*/docker-proxy*) PROBLEM="port $PORT is published by Docker, but docker is not usable by this user. Re-run with sudo: sudo $ME $MODE"; return 1 ;; esac
  APPDIR="$(readlink "/proc/$APP_PID/cwd" 2>/dev/null)"
  [ -n "$APPDIR" ] || { PROBLEM="cannot see the folder of the program on port $PORT (pid $APP_PID). Re-run with sudo: sudo $ME $MODE"; return 1; }
  [ -f "$APPDIR/main.py" ] && [ -d "$APPDIR/utils" ] && grep -q 'predict/plates' "$APPDIR/main.py" \
    || { PROBLEM="the program on port $PORT (pid $APP_PID, folder $APPDIR) is not the traffic-ai API, or runs from a folder this kit does not understand: $(printf '%s' "$cmd" | redact)"; return 1; }
  APP_UID="$(awk '/^Uid:/ {print $2}' "/proc/$APP_PID/status" 2>/dev/null || sed -n 's/^Uid:[[:space:]]*\([0-9]*\).*/\1/p' "/proc/$APP_PID/status")"
  UNIT="$(sed -n 's#.*/system\.slice/\(.*\.service\)$#\1#p' "/proc/$APP_PID/cgroup" 2>/dev/null | head -1)"
  # One user does everything: the kit runs as the user that runs the API, and that user owns the
  # API folder. Then nothing runs as root on files or programs another user controls.
  local me uname; me="$(id -u)"; uname="$(id -nu "$APP_UID" 2>/dev/null || echo "#$APP_UID")"
  case "$APPDIR" in *[!A-Za-z0-9._/-]*) PROBLEM="the API folder name has unusual characters ($APPDIR)"; return 1 ;; esac
  if [ -n "$UNIT" ] && [ "$APP_UID" = 0 ] && [ "$me" != 0 ]; then PROBLEM="the API is the systemd service $UNIT running as root; restarting it needs root. Re-run with sudo: sudo $ME $MODE"; return 1; fi
  if [ -n "$UNIT" ] && [ "$APP_UID" != 0 ] && [ "$(unit_prop "$UNIT" Restart)" != always ]; then
    PROBLEM="the API is the systemd service $UNIT running as user $uname without Restart=always, so this kit cannot restart it without root"; return 1
  fi
  if [ "$me" != "$APP_UID" ]; then
    PROBLEM="the API runs as user $uname, and the kit acts only as that same user. Re-run as that user: sudo -u $uname $ME $MODE"; return 1
  fi
  if [ ! -O "$APPDIR" ] || [ ! -w "$APPDIR" ] || [ ! -w "$APPDIR/main.py" ] || [ ! -w "$APPDIR/utils" ]; then
    PROBLEM="the API runs as user $uname, but its folder $APPDIR belongs to someone else, so updating it would need one user to change files that another user runs"; return 1
  fi
  [ -r "/proc/$APP_PID/environ" ] || { PROBLEM="cannot read how the API was started (pid $APP_PID). Re-run with sudo: sudo $ME $MODE"; return 1; }
  # the venv python: argv0 if it is a python, else the shebang of the script it runs (uvicorn, main.py)
  local a0 a1 cand sb
  a0="$(tr '\0' '\n' < "/proc/$APP_PID/cmdline" | sed -n 1p)"; a1="$(tr '\0' '\n' < "/proc/$APP_PID/cmdline" | sed -n 2p)"
  for cand in "$a0" "$APPDIR/.venv/bin/python" "$(head -1 "$a0" 2>/dev/null | sed -n 's/^#!//p')" "$(cd "$APPDIR" && head -1 "$a1" 2>/dev/null | sed -n 's/^#!//p')"; do
    [ -n "$cand" ] || continue
    case "$cand" in /*) ;; *) [ -x "$APPDIR/$cand" ] && cand="$APPDIR/$cand" ;; esac
    case "$cand" in *python*) ;; *) continue ;; esac
    sb="${cand%% *}"
    if (cd "$APPDIR" && "$sb" -c "import fastapi, cv2") >/dev/null 2>&1; then PY="$sb"; break; fi
  done
  [ -n "$PY" ] || { PROBLEM="cannot find the python that runs the API (pid $APP_PID, folder $APPDIR)"; return 1; }
  KIND=native; OWNER="native:$APPDIR"; OWNER_ID="native:$APPDIR"; INNER_PORT="$PORT"
  return 0
}

detect() {  # sets KIND, or PROBLEM (empty PROBLEM = the API is simply not found)
  if docker_usable "$MODE"; then
    find_docker && return 0
    [ -n "$PROBLEM" ] && return 1
  elif [ -n "${CONTAINER:-}" ]; then PROBLEM="${PROBLEM:-CONTAINER=$CONTAINER was given but docker is not usable here}"; return 1
  fi
  local dp="$PROBLEM"; PROBLEM=""
  find_native && return 0
  [ -z "$PROBLEM" ] && PROBLEM="$dp"
  return 1
}

survey() {  # read-only: everything that might be the API, for the log you bring back
  say "  --- how the API runs here (read-only survey) ---"
  say "  Programs listening on port $PORT: $(listen_pids | tr '\n' ' ')"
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

spec_ok() {  # $1 backup dir: its launch files are ours alone and record this same user (never start them as anyone else)
  local d="$1" x m
  for x in "$d" "$d/launch.argv" "$d/launch.env" "$d/launch.uid" "$d/launch.out" "$d/launch.py"; do
    [ -e "$x" ] && [ -O "$x" ] || { PROBLEM="$x is missing or not owned by you"; return 1; }
    m="$(ls -ld "$x" | cut -c1-10)"
    case "$m" in ?????w????|????????w?) PROBLEM="$x can be changed by other users"; return 1 ;; esac
  done
  [ "$(id -u)" = "$(cat "$d/launch.uid")" ] || { PROBLEM="that backup was made by user $(id -nu "$(cat "$d/launch.uid")" 2>/dev/null || cat "$d/launch.uid"). Re-run as that user: sudo -u $(id -nu "$(cat "$d/launch.uid")" 2>/dev/null || echo "#$(cat "$d/launch.uid")") $ME $MODE"; return 1; }
}

adopt_native_backup() {  # the native API is down (failed or cut-off update): act on the folder its backup names
  local b="$1" o; o="$(cat "$b/container" 2>/dev/null)"
  case "$o" in native:*) ;; *) return 1 ;; esac
  [ -f "$b/launch.argv" ] && [ -f "$b/launch.py" ] || return 1
  spec_ok "$b" || die "$PROBLEM"
  case "${o#native:}" in *[!A-Za-z0-9._/-]*) die "the folder recorded in $b has unusual characters" ;; esac
  [ -O "${o#native:}" ] || die "the folder recorded in $b (${o#native:}) is not owned by you"
  KIND=native; APPDIR="${o#native:}"; OWNER="$o"; OWNER_ID="$o"; PY="$(cat "$b/launch.py")"; UNIT="$(cat "$b/launch.unit" 2>/dev/null)"; APP_PID=""; INNER_PORT="$PORT"
  say "  the API is not running; using the folder recorded in $b: $APPDIR"
}

need_api() { detect && return 0
  if [ -z "$PROBLEM" ] && { [ "$MODE" = rollback ] || [ "$MODE" = apply ]; }; then
    local b="" m; for m in "$KIT"/backups/*/IN_PROGRESS; do [ -f "$m" ] && b="${m%/IN_PROGRESS}"; done
    [ -z "$b" ] && [ "$MODE" = rollback ] && { b="$(ls -1d "$KIT"/backups/*/ 2>/dev/null | tail -1)"; b="${b%/}"; }
    [ -n "$b" ] && adopt_native_backup "$b" && return 0
  fi
  [ -n "$PROBLEM" ] || { survey; PROBLEM="the API was not found on port $PORT (not a container, not a program on this host). If it uses another port: PORT=<port> $ME $MODE ; otherwise bring back this log and ask Claude."; }; die "$PROBLEM"; }

# ---------- running things next to the API (same calls for both kinds) ----------

inapp() {    # run a command in the API's folder, where the API runs
  if [ "$KIND" = docker ]; then docker exec -w "$APPDIR" "$C" "$@"; else (cd "$APPDIR" && "$@"); fi
}
inapp_in() { # same, with this shell's stdin passed through
  if [ "$KIND" = docker ]; then docker exec -i -w "$APPDIR" "$C" "$@"; else (cd "$APPDIR" && "$@"); fi
}
asowner() {  # change files in the API folder (root inside the container; on a host, this user)
  if [ "$KIND" = docker ]; then docker exec -u 0 -w "$APPDIR" "$C" sh -c "$1"; else (cd "$APPDIR" && sh -c "$1"); fi
}
get_file() { # $1 path inside the API's filesystem, $2 host destination
  if [ "$KIND" = docker ]; then docker cp "$C:$1" "$2"; else cp -a "$1" "$2"; fi
}
put_tree() { # $1 host dir whose contents go into the API folder
  if [ "$KIND" = docker ]; then docker cp "$1/." "$C:$APPDIR/"; else cp -a "$1/." "$APPDIR/"; fi
}
fix_owner() {  # files copied in as root go back to the owner of the API folder
  if [ "$KIND" = docker ]; then  # native: the kit runs as the folder's owner, files are already theirs
    asowner "o=\$(stat -c %u:%g '$APPDIR'); chown -R \$o main.py utils scripts runtime.env DEPLOYED_VERSION 2>/dev/null; true"
  fi
}
unpack_new() {  # code.tar -> $APPDIR/.site_new, with the API's python (no tar needed on the host)
  asowner "rm -rf .site_new && mkdir -p .site_new" || return 1
  if [ "$KIND" = docker ]; then docker cp - "$C:$APPDIR/.site_new" < "$KIT/code.tar" || return 1
  else inapp "$PY" -c "
import sys, tarfile
t = tarfile.open(sys.argv[1])
try: t.extractall(sys.argv[2], filter='data')
except TypeError: t.extractall(sys.argv[2])" "$KIT/code.tar" "$APPDIR/.site_new" || return 1
  fi
  asowner "chmod -R a+rX .site_new"
}

health() {  # prints /health body; exit 1 if not 200
  inapp "$PY" -c "
import sys, urllib.request
try:
    r = urllib.request.urlopen('http://127.0.0.1:$INNER_PORT/health', timeout=5)
    sys.stdout.write(r.read().decode()); sys.exit(0 if r.status == 200 else 1)
except Exception as e:
    sys.stdout.write(str(e)); sys.exit(1)"
}

wait_healthy() {  # $1 = seconds; needs the new code's worker_pid or models_resident when $2=new
  local until=$(( $(date +%s) + $1 )) body
  while [ "$(date +%s)" -lt "$until" ]; do
    if body="$(health)"; then
      if [ "${2:-}" != new ] || grep -qE '"worker_pid"|"models_resident"' <<<"$body"; then return 0; fi
    fi
    sleep 3
  done
  say "  last /health answer: ${body:-none}"
  return 1
}

verify_kit() {  # 0 = intact; sets KIT_OK_HOW
  [ -f "$KIT/code.tar" ] && [ -f "$KIT/SHA256SUMS" ] || { PROBLEM="kit is incomplete (code.tar or SHA256SUMS missing). Copy the whole folder again."; return 1; }
  if command -v sha256sum >/dev/null; then KIT_OK_HOW=host; (cd "$KIT" && sha256sum -c --quiet SHA256SUMS)
  elif command -v shasum >/dev/null; then KIT_OK_HOW=host; (cd "$KIT" && shasum -a 256 -c --quiet SHA256SUMS)
  else
    # bare host: hash with the API's python (file bytes go in on stdin)
    KIT_OK_HOW="the API's python (no sha256sum on this host)"; [ "$KIND" = docker ] && KIT_OK_HOW="the API container (no sha256sum on this host)"
    local sum name got bad=0
    while read -r sum name; do
      [ -n "$name" ] || continue
      got="$(inapp_in "$PY" -c "import hashlib,sys; print(hashlib.sha256(sys.stdin.buffer.read()).hexdigest())" < "$KIT/$name")"
      [ "$got" = "$sum" ] || { echo "  $name: checksum mismatch"; bad=1; }
    done < "$KIT/SHA256SUMS"
    [ "$bad" = 0 ]
  fi || { PROBLEM="kit files are damaged (checksum mismatch). Copy the folder again from the USB stick."; return 1; }
}

smoke() {  # one synthetic image through the main plate endpoint; models load on first use
  inapp_in "$PY" - "$INNER_PORT" <<'PYEOF'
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

# ---------- restarting ----------

save_launch() {  # $1 dir: how the native API was started (command, environment, output file)
  [ "$KIND" = native ] || return 0
  ( umask 077
    cat "/proc/$APP_PID/cmdline" > "$1/launch.argv"
    cat "/proc/$APP_PID/environ" > "$1/launch.env" )   # stays on this server; never printed
  printf '%s' "$APP_UID" > "$1/launch.uid"
  printf '%s' "$PY" > "$1/launch.py"; printf '%s' "$UNIT" > "$1/launch.unit"
  local out; out="$(readlink "/proc/$APP_PID/fd/1" 2>/dev/null)"
  case "$out" in /*" (deleted)"|"") out="$KIT/logs/api-native.log" ;; /dev/*) out="$KIT/logs/api-native.log" ;; /*) ;; *) out="$KIT/logs/api-native.log" ;; esac
  printf '%s' "$out" > "$1/launch.out"
  [ -s "$1/launch.argv" ] || return 1
}


restart_native() {  # $1 dir with the saved launch: stop the running API, start it the same way
  local spec="$1" pid i x
  if [ -n "$UNIT" ] && [ "$(id -u)" = 0 ]; then systemctl restart "$UNIT"; return $?; fi
  if [ -n "$UNIT" ]; then  # a service with Restart=always running as us: stop the process, systemd starts it again
    pid="$(listen_pids | head -1)"
    if [ -n "$pid" ]; then
      for x in $(listen_pids); do kill -TERM "$x" 2>/dev/null; done
      i=0; while [ -d "/proc/$pid" ] && [ $i -lt 30 ]; do sleep 1; i=$((i+1)); done
      [ -d "/proc/$pid" ] && kill -KILL "$pid" 2>/dev/null
    fi
    i=0; while ! port_busy && [ $i -lt 180 ]; do sleep 1; i=$((i+1)); done
    APP_PID="$(listen_pids | head -1)"
    say "  systemd started it again ($UNIT): pid ${APP_PID:-?}"
    [ -n "$APP_PID" ]; return $?
  fi
  pid="$(listen_pids | head -1)"
  if [ -n "$pid" ]; then
    for x in $(listen_pids); do kill -TERM "$x" 2>/dev/null; done
    i=0; while [ -d "/proc/$pid" ] && [ $i -lt 30 ]; do sleep 1; i=$((i+1)); done
    [ -d "/proc/$pid" ] && kill -KILL "$pid" 2>/dev/null
    i=0; while port_busy && [ $i -lt 15 ]; do sleep 1; i=$((i+1)); done
    port_busy && { say "  port $PORT is still taken after stopping pid $pid"; return 1; }
    sleep 5   # whatever supervises it (a loop script) may bring it back by itself
    if port_busy; then say "  something restarted the API by itself (pid $(listen_pids | head -1))"; APP_PID="$(listen_pids | head -1)"; return 0; fi
  fi
  spec_ok "$spec" || { say "  $PROBLEM"; return 1; }
  local -a argv=() envv=()
  while IFS= read -r -d '' x; do argv+=("$x"); done < "$spec/launch.argv"
  while IFS= read -r -d '' x; do envv+=("$x"); done < "$spec/launch.env"
  local ss=""; command -v setsid >/dev/null && ss=setsid
  ( exec 9>&-; cd "$APPDIR" && exec env -i ${envv[@]+"${envv[@]}"} $ss nohup "${argv[@]}" </dev/null >>"$(cat "$spec/launch.out")" 2>&1 ) &
  i=0; while ! port_busy && [ $i -lt 120 ]; do sleep 1; i=$((i+1)); done
  APP_PID="$(listen_pids | head -1)"
  say "  started again: pid ${APP_PID:-?} (output goes to $(cat "$spec/launch.out"))"
  [ -n "$APP_PID" ]
}

restart_api() {  # $1 = backup dir holding the launch spec (native)
  if [ "$KIND" = docker ]; then docker restart "$C" >/dev/null; else restart_native "$1"; fi
}

restore_backup() {  # $1 = backup dir
  local b="$1"
  put_tree "$b/code" || return 1
  fix_owner
  if [ -f "$b/no_runtime_env" ]; then asowner "rm -f runtime.env"; fi
  [ -f "$b/code/DEPLOYED_VERSION" ] || asowner "rm -f DEPLOYED_VERSION"
  asowner "rm -rf .site_new"
  restart_api "$b"
}

# ---------- what happens after a reboot ----------

AUTOREMOVE=false; REBOOT_OK=0; REBOOT_NOTE=""
reboot_report() {
  if [ "$KIND" = docker ]; then
    local pol; pol="$(docker inspect -f '{{.HostConfig.RestartPolicy.Name}}' "$C")"
    AUTOREMOVE="$(docker inspect -f '{{.HostConfig.AutoRemove}}' "$C")"
    case "$pol" in
      always|unless-stopped) REBOOT_OK=1; ok "after a reboot: Docker restarts it by itself (restart policy: $pol)" ;;
      on-failure) REBOOT_NOTE="restart policy on-failure"; say "  [NOTE] restart policy on-failure: after a reboot it stays down unless a boot script starts it" ;;
      *) REBOOT_NOTE="no restart policy"; say "  [NOTE] no restart policy: after a reboot it stays down unless a boot script starts it" ;;
    esac
    [ "$AUTOREMOVE" = true ] && say "  [WARN] started with --rm: Docker deletes this container when it stops, and any update with it"
    boot_report
  else
    boot_report
    if [ -n "$UNIT" ]; then
      if [ "$(unit_prop "$UNIT" enabled)" = enabled ]; then REBOOT_OK=1; ok "after a reboot: systemd starts $UNIT (enabled)"
      else REBOOT_NOTE="systemd service $UNIT is not enabled at boot"; say "  [NOTE] the systemd service $UNIT is not enabled, so it stays down after a reboot"; fi
    elif grep -qF "$APPDIR" <<<"$BOOT_LINES"; then REBOOT_OK=1; ok "after a reboot: a crontab @reboot line starts it from $APPDIR"
    else REBOOT_NOTE="nothing found that starts it at boot"; say "  [NOTE] nothing found that starts it after a reboot (no systemd unit, no @reboot line naming $APPDIR)"; fi
  fi
}

# Which commit's code the API runs: kit/known_code.txt lists "<commit> <path> <sha256>" for every
# file under main.py and utils/ of each commit that changed them. The match is the commit whose
# files are all there with those exact contents (extra files are ignored), the one with the most
# files when several match. Prints the commit, or nothing when no commit matches.
IDENTIFY='
import hashlib, os, sys
d = sys.argv[1]
known_code = {}
for line in sys.stdin:
    c, p, h = line.split()
    known_code.setdefault(c, {})[p] = h
seen = {}
def sha(p):
    if p not in seen:
        try:
            with open(os.path.join(d, p), "rb") as f:
                seen[p] = hashlib.sha256(f.read()).hexdigest()
        except OSError:
            seen[p] = None
    return seen[p]
hits = [c for c, files in known_code.items() if all(sha(p) == h for p, h in files.items())]
print(max(hits, key=lambda c: len(known_code[c])) if hits else "")'

code_report() {  # carry kits only (kit/BASE + kit/known_code.txt): sets CODE and CODE_KIND base|known|unknown
  CODE=""; CODE_KIND=""
  [ -f "$KIT/BASE" ] && [ -f "$KIT/known_code.txt" ] || return 0
  local same; read -r BASE_NAME same < "$KIT/BASE"   # "6ec8b18 a29522e": the base, then commits with the same code
  CODE="$(inapp_in "$PY" -c "$IDENTIFY" "$APPDIR" < "$KIT/known_code.txt" 2>/dev/null)" || CODE=""
  if [ -z "$CODE" ]; then CODE_KIND=unknown
    bad "running code: not $BASE_NAME and not any version in this repo's history (edited on the server?)"
  elif [ "$CODE" = "$BASE_NAME" ] || case " $same " in *" $CODE "*) true ;; *) false ;; esac; then CODE_KIND=base
    if [ "$CODE" = "$BASE_NAME" ]; then ok "running code: $BASE_NAME, which this update starts from"
    else ok "running code: $CODE, the same code as $BASE_NAME, which this update starts from"; fi
  else CODE_KIND=known
    say "  [WARN] running code: $CODE, not $BASE_NAME (another version of this repo); the update replaces it as a whole"
  fi
}

ver_gt() { local a1="${1%%.*}" a2="${1#*.}" b1="${2%%.*}" b2="${2#*.}"; [ "$a1" -gt "$b1" ] || { [ "$a1" = "$b1" ] && [ "$a2" -gt "$b2" ]; }; }
cuda_report() {  # Docker: the image's CUDA against what the driver supports; sets CUDA_PROBLEM when too new
  CUDA_PROBLEM=""
  [ "$KIND" = docker ] || return 0
  local img drv
  img="$(docker inspect -f '{{range .Config.Env}}{{println .}}{{end}}' "$C" | sed -n 's/^CUDA_VERSION=\([0-9][0-9]*\.[0-9][0-9]*\).*/\1/p' | tail -1)"
  drv="$(nvidia-smi 2>/dev/null | sed -n 's/.*CUDA Version: *\([0-9][0-9]*\.[0-9][0-9]*\).*/\1/p' | head -1)"
  if [ -z "$img" ]; then say "  CUDA: the image names no CUDA_VERSION (a CPU image?)${drv:+; the driver supports up to $drv}"
  elif [ -z "$drv" ]; then say "  CUDA: image $img; nvidia-smi gave no driver CUDA version here"
  elif ver_gt "$img" "$drv"; then CUDA_PROBLEM="the image needs CUDA $img, the driver supports up to $drv"; bad "CUDA: $CUDA_PROBLEM"
  else ok "CUDA: image $img, driver supports up to $drv"; fi
}

# ---------- start at boot (plain program): one @reboot line in this user's crontab ----------

BOOT_DIR="${HOME:-/nonexistent}/.traffic-ai-boot"
BOOT_MARK="# traffic-ai site kit autostart"
gpu_lock_report() {  # read-only: does the API's GPU load lock reach the host file audio-api and chi-ban use?
  local host="/tmp/tts-gpu0.lock" lock src dst env inner ids
  if [ "$KIND" != docker ]; then
    say "  GPU lock: /tmp/tts-gpu<card>.lock on this host, shared with the other GPU services (audio-api, chi-ban)"; return 0
  fi
  # One lock file per card, named by its nvidia-smi index on the host. Inside the container the
  # API names the card as it sees it (CUDA_VISIBLE_DEVICES, else 0); `--gpus device=N` shows
  # host card N to the container as card 0.
  env="$(docker inspect -f '{{range .Config.Env}}{{println .}}{{end}}' "$C")"
  inner="$(sed -n 's/^CUDA_VISIBLE_DEVICES=//p' <<<"$env" | tail -1)"; inner="${inner%%,*}"
  case "$inner" in ''|*[!0-9]*) inner=0 ;; esac
  ids="$(docker inspect -f '{{range .HostConfig.DeviceRequests}}{{range .DeviceIDs}}{{.}} {{end}}{{end}}' "$C" 2>/dev/null)"
  case "$ids" in [0-9]" "|[0-9][0-9]" ") host="/tmp/tts-gpu${ids% }.lock" ;; *) host="/tmp/tts-gpu$inner.lock" ;; esac
  lock="$(sed -n 's/^GPU_LOCK_PATH=//p' <<<"$env" | tail -1)"
  lock="${lock:-/tmp/tts-gpu$inner.lock}"
  while IFS='|' read -r src dst; do
    [ -n "$dst" ] || continue
    case "$lock" in
      "$dst"|"$dst"/*) if [ "$src${lock#"$dst"}" = "$host" ]; then
          ok "GPU lock shared with the host: $src is mounted at $dst (audio-api and chi-ban use $host)"; return 0
        fi ;;
    esac
  done < <(docker inspect -f '{{range .Mounts}}{{.Source}}|{{.Destination}}{{println}}{{end}}' "$C")
  say "  NOTE GPU lock: not shared with audio-api and chi-ban (inside the container, $lock is its own file)."
  say "       Each model load still checks free GPU memory first, but it can race another service's load."
  say "       To share it the next time the container is re-created (this kit never re-creates it):"
  say "         on the host, once: touch $host && chmod 666 $host"
  say "         docker run ... -v $host:$lock ..."
}

cron_ready() {  # 0 = an @reboot line would run here; else PROBLEM says why
  command -v crontab >/dev/null || { PROBLEM="there is no crontab command on this server"; return 1; }
  [ -n "${SITE_ASSUME_CRON:-}" ] && return 0   # tests: containers have no cron service
  local p; for p in /proc/[0-9]*/comm; do case "$(cat "$p" 2>/dev/null)" in cron|crond|cronie) return 0 ;; esac; done
  PROBLEM="crontab exists but no cron service is running, so an @reboot line would never run"; return 1
}
install_boot() {  # the running API (APP_PID) gets started the same way at every boot
  cron_ready || return 1
  case "$BOOT_DIR$APPDIR" in *[!A-Za-z0-9._/-]*) PROBLEM="the home or API folder path has characters a crontab line can't hold"; return 1 ;; esac
  ( umask 077; mkdir -p "$BOOT_DIR" ) && [ -O "$BOOT_DIR" ] || { PROBLEM="could not create $BOOT_DIR"; return 1; }
  ( umask 077; save_launch "$BOOT_DIR" ) || { PROBLEM="could not record how the API is started"; return 1; }
  case "$(cat "$BOOT_DIR/launch.out")" in "$KIT"/*) printf '%s' "$BOOT_DIR/api.log" > "$BOOT_DIR/launch.out" ;; esac  # the kit folder may be deleted later
  printf '%s' "$APPDIR" > "$BOOT_DIR/appdir"; printf '%s' "$PORT" > "$BOOT_DIR/port"
  cat > "$BOOT_DIR/start.sh" <<'SH'
#!/usr/bin/env bash
# Written by the traffic-ai site kit: at boot, start the API the way it was running.
D="$(cd "$(dirname "$0")" && pwd)"; A="$(cat "$D/appdir")"; P="$(cat "$D/port")"
i=0; while [ ! -f "$A/main.py" ] && [ $i -lt 120 ]; do sleep 5; i=$((i+1)); done   # a disk mounted late
hex="$(printf '%04X' "$P")"
busy() { local f l s; for f in /proc/net/tcp /proc/net/tcp6; do [ -r "$f" ] || continue
  while read -r _ l _ s _; do [ "$s" = 0A ] && [ "${l##*:}" = "$hex" ] && return 0; done < "$f"; done; return 1; }
busy && exit 0   # already running
argv=(); envv=()
while IFS= read -r -d '' x; do argv+=("$x"); done < "$D/launch.argv"
while IFS= read -r -d '' x; do envv+=("$x"); done < "$D/launch.env"
out="$(cat "$D/launch.out")"; [ -d "$(dirname "$out")" ] || out="$D/api.log"
cd "$A" || exit 1
ss=""; command -v setsid >/dev/null && ss=setsid
exec env -i "${envv[@]}" $ss nohup "${argv[@]}" </dev/null >>"$out" 2>&1
SH
  chmod 700 "$BOOT_DIR/start.sh"
  local t line="@reboot bash $BOOT_DIR/start.sh >/dev/null 2>&1 $BOOT_MARK $APPDIR"
  t="$(crontab -l 2>/dev/null || true)"
  { grep -vF "$BOOT_MARK" <<<"$t" | grep -v '^$' || true; printf '%s\n' "$line"; } | crontab - 2>/dev/null || { PROBLEM="crontab refused the new line"; return 1; }
  grep -qF "$BOOT_MARK $APPDIR" <<<"$(crontab -l 2>/dev/null)" || { PROBLEM="the @reboot line did not stick in crontab"; return 1; }
}

SVC="traffic-ai-api.service"; UNITF="/etc/systemd/system/$SVC"
SUDO="sudo"; [ "$(id -u)" = 0 ] && SUDO=""
systemd_ready() {  # 0 = a systemd service can be installed here (with sudo unless root)
  [ "$(cat /proc/1/comm 2>/dev/null)" = systemd ] || { PROBLEM="this server does not run systemd"; return 1; }
  command -v systemctl >/dev/null || { PROBLEM="there is no systemctl command"; return 1; }
  [ -z "$SUDO" ] || command -v sudo >/dev/null || { PROBLEM="there is no sudo command, and installing a service needs root"; return 1; }
  if [ -e "$UNITF" ] && ! grep -q "traffic-ai site kit" "$UNITF" 2>/dev/null; then PROBLEM="$UNITF already exists and was not written by this kit"; return 1; fi
}
install_systemd() {  # run the API as a systemd service (its own user, Restart=always), replacing the hand-started process
  systemd_ready || return 1
  case "$BOOT_DIR$APPDIR" in *[!A-Za-z0-9._/-]*) PROBLEM="the home or API folder path has unusual characters"; return 1 ;; esac
  ( umask 077; mkdir -p "$BOOT_DIR" ) && [ -O "$BOOT_DIR" ] || { PROBLEM="could not create $BOOT_DIR"; return 1; }
  ( umask 077; save_launch "$BOOT_DIR" ) || { PROBLEM="could not record how the API is started"; return 1; }
  case "$(cat "$BOOT_DIR/launch.out")" in "$KIT"/*) printf '%s' "$BOOT_DIR/api.log" > "$BOOT_DIR/launch.out" ;; esac
  printf '%s' "$APPDIR" > "$BOOT_DIR/appdir"
  cat > "$BOOT_DIR/run.sh" <<'SH'
#!/usr/bin/env bash
# Written by the traffic-ai site kit: systemd runs this to start the API the way it was running.
D="$(cd "$(dirname "$0")" && pwd)"; A="$(cat "$D/appdir")"
argv=(); envv=()
while IFS= read -r -d '' x; do argv+=("$x"); done < "$D/launch.argv"
while IFS= read -r -d '' x; do envv+=("$x"); done < "$D/launch.env"
out="$(cat "$D/launch.out")"; [ -d "$(dirname "$out")" ] || out="$D/api.log"
cd "$A" || exit 1
exec env -i "${envv[@]}" "${argv[@]}" </dev/null >>"$out" 2>&1
SH
  chmod 700 "$BOOT_DIR/run.sh"
  local u g b; u="$(id -nu)"; g="$(id -gn)"; b="$(command -v bash)"
  cat > "$BOOT_DIR/unit.tmp" <<UNIT
# Written by the traffic-ai site kit: runs the traffic-ai API as $u from $APPDIR
[Unit]
Description=traffic-ai API (traffic-ai site kit)
After=network-online.target
Wants=network-online.target
RequiresMountsFor=$APPDIR $BOOT_DIR

[Service]
Type=simple
User=$u
Group=$g
WorkingDirectory=$APPDIR
ExecStart=$b $BOOT_DIR/run.sh
Restart=always
RestartSec=5
TimeoutStopSec=30

[Install]
WantedBy=multi-user.target
UNIT
  chmod 644 "$BOOT_DIR/unit.tmp"
  [ -n "$SUDO" ] && say "  installing $UNITF; sudo may ask for your password"
  $SUDO install -m 644 -o root -g root "$BOOT_DIR/unit.tmp" "$UNITF" || { PROBLEM="could not install $UNITF (sudo refused?)"; return 1; }
  $SUDO systemctl daemon-reload || { PROBLEM="systemctl daemon-reload failed"; return 1; }
  # hand the running API over to systemd: stop the hand-started process, then start the service
  local pid x i; pid="$(listen_pids | head -1)"
  if [ -n "$pid" ]; then
    for x in $(listen_pids); do kill -TERM "$x" 2>/dev/null; done
    i=0; while [ -d "/proc/$pid" ] && [ $i -lt 30 ]; do sleep 1; i=$((i+1)); done
    [ -d "/proc/$pid" ] && kill -KILL "$pid" 2>/dev/null
    i=0; while port_busy && [ $i -lt 15 ]; do sleep 1; i=$((i+1)); done
  fi
  if $SUDO systemctl enable --now "$SVC" >/dev/null 2>&1; then
    i=0; while ! port_busy && [ $i -lt 180 ]; do sleep 1; i=$((i+1)); done
    APP_PID="$(listen_pids | head -1)"
    if [ -n "$APP_PID" ] && grep -q "$SVC" "/proc/$APP_PID/cgroup" 2>/dev/null && wait_healthy 300; then
      UNIT="$SVC"
      if command -v crontab >/dev/null && grep -qF "$BOOT_MARK" <<<"$(crontab -l 2>/dev/null)"; then  # the service replaces the kit's @reboot line
        grep -vF "$BOOT_MARK" <<<"$(crontab -l 2>/dev/null)" | crontab - 2>/dev/null
      fi
      say "  systemd runs it now: pid $APP_PID, service $SVC"
      return 0
    fi
  fi
  say "  the service did not come up healthy; putting the API back the way it ran before"
  $SUDO systemctl disable --now "$SVC" >/dev/null 2>&1; $SUDO rm -f "$UNITF"; $SUDO systemctl daemon-reload
  UNIT=""; restart_native "$BOOT_DIR" && wait_healthy 300
  PROBLEM="the systemd service did not come up healthy (see: journalctl -u $SVC); the API runs as before"; return 1
}

# ---------- plan / check: findings, options, a recommendation, then (plan) your pick ----------

if [ "$MODE" = plan ] || [ "$MODE" = check ]; then
  say ""; say "== What I found"
  if ! detect; then
    [ -n "$PROBLEM" ] || PROBLEM="the API was not found on port $PORT: not a Docker container, not a program on this host"
    survey
    say ""; say ">>> NO SAFE OPTION. Nothing was changed."
    say "    Why: $PROBLEM"
    case "$PROBLEM" in *"Re-run"*) ;; *) say "    Bring back this log ($LOG) and ask Claude what to do." ;; esac
    exit 1
  fi
  if [ "$KIND" = docker ]; then ok "the API runs in Docker container $NAME (image $(docker inspect -f '{{.Config.Image}}' "$C"), code in $APPDIR)"
  else ok "the API runs as a plain program on this host: pid $APP_PID, folder $APPDIR, user $(id -nu "$APP_UID" 2>/dev/null || echo "$APP_UID")${UNIT:+, systemd service $UNIT}"
       say "    command: $(tr '\0' ' ' < "/proc/$APP_PID/cmdline" | redact)"; fi
  say "  API python: $PY"
  kit_ok=1; verify_kit && ok "kit files intact (checksums match, checked on $KIT_OK_HOW)" || { kit_ok=0; bad "$PROBLEM"; }
  running="$(inapp head -1 DEPLOYED_VERSION 2>/dev/null || true)"
  say "  running version: ${running:-not installed by this kit before}"
  [ "$running" = "$VERSION" ] || code_report
  healthy=0; if body="$(health)"; then healthy=1; ok "API answers /health"; else bad "API does not answer /health now: $body"; fi
  say "  GPUs:"; (nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv,noheader 2>/dev/null || say "    nvidia-smi not available") | sed 's/^/    /'
  if [ "$KIND" = docker ]; then
    say "  Container GPU access: $(docker inspect -f '{{json .HostConfig.DeviceRequests}}' "$C")"
    say "  Container env (no secrets printed):"
    docker inspect -f '{{range .Config.Env}}{{println .}}{{end}}' "$C" | grep -E '^(ALPR_DEVICE|MODEL_|CUDA_VISIBLE|VEHICLE_WEIGHT|PLATE_WEIGHT|PORT|HOST)=' | sed 's/^/    /'
  fi
  say "  Disk free for backups: $(df -h "$KIT" 2>/dev/null | tail -1)"
  reboot_report
  gpu_lock_report
  cuda_report
  last_backup="$(ls -1d "$KIT"/backups/*/ 2>/dev/null | tail -1)"; last_backup="${last_backup%/}"
  pending=""; for M in "$KIT"/backups/*/IN_PROGRESS; do [ -f "$M" ] && pending="${M%/IN_PROGRESS}"; done

  # Options: label|command env|why. REC = recommended number (0 = none is safe enough).
  opts=(); REC=0; WHY=""
  add() { opts+=("$1|$2"); }
  boot_opts() {  # $1 label start, $2 action prefix; 0 = at least one start-at-boot option added
    local any=1
    if [ -n "$UNIT" ]; then add "$1enable its systemd service $UNIT at boot (sudo systemctl enable)" "${2}enable"; return 0; fi
    systemd_ready && { add "$1run it as a systemd service: starts after a reboot and restarts after a crash (asks for your sudo password)" "${2}systemd"; any=0; }
    cron_ready && { add "$1start it after a reboot with a crontab @reboot line (no sudo; does not restart it after a crash)" "${2}cron"; any=0; }
    return $any
  }
  upd="Update to ${VERSION%% *}: back up the running code, install, test with an image, undo by itself on failure"
  if [ "$kit_ok" = 0 ]; then
    WHY="$PROBLEM"
  elif [ "$running" = "$VERSION" ]; then
    if [ "$KIND" = native ] && [ "$REBOOT_OK" = 0 ] && boot_opts "No update; " "boot BOOT_HOW="; then
      REC=1
      WHY="this version is already running, but nothing starts the API after a reboot"
      add "Do nothing: this version is already running" "none"
    else
      add "Do nothing: this version is already running" "none"; REC=1; WHY="the kit's version is already installed"
    fi
    [ -n "$last_backup" ] && add "Roll back to the code from before the last update ($last_backup)" "rollback"
  elif [ -n "$pending" ]; then
    add "Finish the interrupted update: put back the code it saved, then update again" "apply"; REC=1
    WHY="an earlier update was cut off midway ($pending); this repairs it first"
  elif [ "$CODE_KIND" = unknown ]; then
    WHY="the running code is not $BASE_NAME or any version in this repo's history, so this update was not made for it"
  elif [ -n "$CUDA_PROBLEM" ]; then
    WHY="$CUDA_PROBLEM"
  elif [ "$healthy" = 0 ]; then
    [ -n "$last_backup" ] && add "Roll back to the code from before the last update ($last_backup)" "rollback"
    add "$upd (not recommended: the API is already unhealthy, so a failed test can't tell why)" "apply FORCE_UNHEALTHY=1"
    WHY="the API does not answer /health right now; the cause should be understood first"
  elif [ "$KIND" = docker ] && [ "$AUTOREMOVE" = true ]; then
    add "$upd (lasts only until the container stops: it was started with --rm)" "apply ALLOW_RM=1"
    WHY="the container is deleted when it stops, so any update is temporary; it needs re-creating without --rm"
  elif [ "$KIND" = native ] && [ "$REBOOT_OK" = 0 ] && boot_opts "$upd, and " "apply BOOT_HOW="; then
    add "$upd only (after a reboot it stays down until someone starts it)" "apply"
    REC=1; WHY="the update is safe, and today nothing starts the API after a reboot"
  elif [ "$KIND" = docker ] && [ "$REBOOT_OK" = 0 ]; then
    add "$upd, and make Docker start it again after a reboot (docker update --restart unless-stopped)" "apply SET_RESTART=1"
    add "$upd only (after a reboot it stays down unless something else starts it)" "apply"
    REC=1; WHY="the update is safe, and today a reboot would leave the API down ($REBOOT_NOTE)"
  else
    add "$upd" "apply"; REC=1
    if [ "$KIND" = docker ]; then WHY="the API is healthy and Docker brings it back after a reboot"
    else WHY="the API is healthy; its files are swapped in place and it is restarted with the same command, folder and user"; fi
    [ "$KIND" = native ] && [ "$REBOOT_OK" = 0 ] && WHY="$WHY. Note: nothing starts it after a reboot, and a boot start can't be added here ($PROBLEM); ask Claude"
  fi
  add "Do nothing now" "none"

  say ""; say "== Options"
  n=0; for o in "${opts[@]}"; do n=$((n+1)); tag=""; [ "$n" = "$REC" ] && tag="   <- recommended"; say "  $n) ${o%%|*}$tag"; done
  say ""
  if [ "$REC" = 0 ]; then
    say ">>> NO OPTION I CAN RECOMMEND. Why: $WHY"
    say "    Best: pick the last option (do nothing), bring back this log ($LOG) and ask Claude."
  else
    say ">>> RECOMMENDED: $REC, because $WHY."
  fi
  if [ "$MODE" = check ]; then
    [ "$REC" != 0 ] && say ">>> READY. To do it: $ME   (then pick $REC)"
    [ "$REC" != 0 ]; exit $?
  fi

  pick="${CHOICE:-}"
  if [ -z "$pick" ]; then
    if { : </dev/tty; } 2>/dev/null; then
      dflt="$REC"; [ "$REC" = 0 ] && dflt="$n"
      printf 'Type a number and press Enter (Enter alone = %s, q = quit): ' "$dflt"
      read -r pick < /dev/tty || pick=q
      pick="${pick:-$dflt}"
    else say "(no terminal to ask on; nothing done)"; exit 0; fi
  fi
  case "$pick" in q|Q) say "quit; nothing changed."; exit 0 ;; esac
  case "$pick" in ''|*[!0-9]*) die "'$pick' is not one of the numbers above" ;; esac
  [ "$pick" -ge 1 ] && [ "$pick" -le "$n" ] || die "'$pick' is not one of the numbers above"
  o="${opts[$((pick-1))]}"; act="${o#*|}"
  say "  you picked $pick: ${o%%|*}"
  [ "$REC" != 0 ] && [ "$pick" != "$REC" ] && say "  (not the recommended one)"
  [ "$act" = none ] && { say ">>> Nothing changed."; exit 0; }
  set -- $act
  sub="$1"; shift
  tgt=(); [ "$KIND" = docker ] && tgt=(CONTAINER="$NAME")
  bh=""; for a in "$@"; do case "$a" in BOOT_HOW=*) bh="${a#BOOT_HOW=}" ;; esac; done
  if [ "$sub" = apply ] && [ -n "$bh" ]; then  # update first (in the background), then the boot step here, where sudo can ask
    env ${tgt[@]+"${tgt[@]}"} PORT="$PORT" bash "$0" apply || exit $?
    exec env BOOT_HOW="$bh" PORT="$PORT" bash "$0" boot
  fi
  exec env ${tgt[@]+"${tgt[@]}"} "$@" PORT="$PORT" bash "$0" "$sub"
fi

# ---------- status / probe ----------

if [ "$MODE" = status ]; then
  need_api
  inapp sh -c "cat DEPLOYED_VERSION 2>/dev/null || echo 'deployed version: unknown (not installed by this kit)'"
  if body="$(health)"; then ok "health: $body"; else bad "health: $body"; exit 1; fi
  exit 0
fi

if [ "$MODE" = probe ]; then
  need_api
  inapp test -f scripts/gpu_residency_probe.py || die "probe not installed; run the update first"
  mkdir -p "$KIT/reports"; out="probe-$TS.json"
  result=0
  inapp sh -c 'if command -v timeout >/dev/null; then exec timeout "$@"; else shift; exec "$@"; fi' sh 900 "$PY" scripts/gpu_residency_probe.py --api-port "$INNER_PORT" --out "/tmp/$out" || { bad "probe reported failures (see above)"; result=1; }
  get_file "/tmp/$out" "$KIT/reports/$out" && ok "report: $KIT/reports/$out  (bring this file back)"
  asowner "rm -f '/tmp/$out'"
  # A container often hides its GPU PIDs from nvidia-smi: list both sides so they can be matched.
  if [ "$KIND" = docker ]; then say "  processes in container $NAME (docker top):"; docker top "$C" 2>&1 | sed 's/^/    /'; fi
  say "  GPU processes on the host (nvidia-smi):"
  (nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name,used_memory --format=csv,noheader 2>/dev/null || say "nvidia-smi not available") | sed 's/^/    /'
  exit "$result"
fi

if [ "$MODE" = boot ]; then
  need_api
  [ "$KIND" = native ] || die "start-at-boot is for an API that runs as a plain program; for Docker, the update option sets the restart policy"
  case "${BOOT_HOW:-cron}" in
    cron)
      install_boot || die "$PROBLEM"
      ok "the API will start again after a reboot (@reboot line in this user's crontab, launcher in $BOOT_DIR)"
      crontab -l | grep -F "$BOOT_MARK" | redact | sed 's/^/    /' ;;
    systemd)
      install_systemd || die "$PROBLEM"
      ok "the API now runs as the systemd service $SVC: it starts after a reboot and restarts after a crash" ;;
    enable)
      [ -n "$UNIT" ] || die "the API is not a systemd service"
      $SUDO systemctl enable "$UNIT" || die "sudo systemctl enable $UNIT failed"
      ok "systemd will start $UNIT after a reboot" ;;
    *) die "BOOT_HOW must be systemd, cron or enable" ;;
  esac
  exit 0
fi

# ---------- rollback ----------

if [ "$MODE" = rollback ]; then
  need_api
  B="$(ls -1d "$KIT"/backups/*/ 2>/dev/null | tail -1)"; B="${B%/}"
  for M in "$KIT"/backups/*/IN_PROGRESS; do [ -f "$M" ] && B="${M%/IN_PROGRESS}"; done
  [ -n "$B" ] && [ -f "$B/code/main.py" ] || die "no backup found in $KIT/backups"
  [ "$(cat "$B/container")" = "$OWNER" ] || die "backup $B is for $(cat "$B/container"), not $OWNER"
  if [ -f "$B/container_id" ] && [ "$(cat "$B/container_id")" != "$OWNER_ID" ]; then die "$NAME was re-created after backup $B was taken; restoring it would put stale code into the new container"; fi
  say "  restoring $B"
  restore_backup "$B" || die "could not copy the backup back"
  if wait_healthy 300; then ok "old code is back and healthy"; rm -f "$B/IN_PROGRESS"; exit 0; fi
  bad "restored, but /health does not answer. Look at: ${C:+docker logs --tail 100 $NAME}${APP_PID:+the API output in $(cat "$B/launch.out" 2>/dev/null)}"; exit 1
fi

# ---------- apply ----------
need_api
ok "API: ${NAME:-pid $APP_PID} (code in $APPDIR, python $PY)"
verify_kit || die "$PROBLEM"
ok "kit files intact (checksums match, checked on $KIT_OK_HOW)"
for M in "$KIT"/backups/*/IN_PROGRESS; do
  [ -f "$M" ] || continue
  P="${M%/IN_PROGRESS}"
  owner="$(cat "$P/container" 2>/dev/null)"
  [ "$owner" = "$OWNER" ] || die "an interrupted update of container '$owner' is pending ($P). Finish it first: CONTAINER=$owner $ME apply"
  if [ -f "$P/container_id" ] && [ "$(cat "$P/container_id")" != "$OWNER_ID" ]; then
    say "  $NAME was re-created since the interrupted update ($P); its backup no longer applies, skipping it"
    mv "$M" "$P/OBSOLETE_container_recreated"; continue
  fi
  say "  a previous apply was interrupted ($P); restoring the code it backed up first"
  restore_backup "$P" && wait_healthy 300 || die "could not restore the interrupted update's backup; run: $ME rollback"
  rm -f "$M"; ok "old code restored and healthy"
done
running="$(inapp head -1 DEPLOYED_VERSION 2>/dev/null || true)"
if [ "$running" = "$VERSION" ]; then say ""; say ">>> ALREADY INSTALLED: $VERSION is running. Nothing to do."; carry_done; exit 0; fi
code_report
[ "$CODE_KIND" = unknown ] && die "the running code is not $BASE_NAME or any version in this repo's history; this update was not made for it. Bring back this log and ask Claude"
cuda_report
[ -z "$CUDA_PROBLEM" ] || die "$CUDA_PROBLEM"
reboot_report >/dev/null
[ "$AUTOREMOVE" = true ] && [ -z "${ALLOW_RM:-}" ] && die "this container was started with --rm: Docker deletes it when it stops, so the update would not last. Re-create it without --rm (and with --restart unless-stopped) first."
if ! health >/dev/null; then
  [ -n "${FORCE_UNHEALTHY:-}" ] || die "API is not healthy before the update; not touching it"
  say "  [WARN] API is not healthy before the update; going ahead because you chose to"
else ok "API healthy before update"; fi

B="$KIT/backups/$TS"; mkdir -p "$B/code"
printf '%s' "$OWNER" > "$B/container"
printf '%s' "$OWNER_ID" > "$B/container_id"
save_launch "$B" || die "could not record how the API was started"
get_file "$APPDIR/main.py" "$B/code/main.py" && get_file "$APPDIR/utils" "$B/code/utils" \
  || die "could not back up the running code"
if inapp test -f runtime.env; then get_file "$APPDIR/runtime.env" "$B/code/runtime.env"
else : > "$B/no_runtime_env"; fi
inapp test -f DEPLOYED_VERSION && get_file "$APPDIR/DEPLOYED_VERSION" "$B/code/DEPLOYED_VERSION"
[ -s "$B/code/main.py" ] || die "backup is empty"
: > "$B/IN_PROGRESS"   # removed only when the update is verified or the old code is back
ok "backup of running code: $B"

# Stage and import-check the new code next to the API before it goes live.
untouched() { asowner "rm -rf .site_new"; rm -f "$B/IN_PROGRESS"; die "$1"; }  # nothing in the API changed yet
unpack_new || untouched "could not unpack the new code next to the API"
if ! inapp env MODEL_PRELOAD=false sh -c 'if command -v timeout >/dev/null; then exec timeout "$@"; else shift; exec "$@"; fi' sh 300 "$PY" -c "import sys; d = sys.argv[1]; sys.path[:0] = [d + '/.site_new', d]; import main, utils.traffic_analysis; assert main.__file__.startswith(d + '/.site_new/'), main.__file__" "$APPDIR" > "$KIT/logs/import-$TS.log" 2>&1; then
  tail -20 "$KIT/logs/import-$TS.log"
  untouched "new code fails to import next to the API (missing package?). Running API untouched."
fi
ok "new code imports cleanly with the API's python"
if [ "$KIND" = native ]; then  # every file the update writes must be writable by this user, checked before anything changes
  notw="$(inapp "$PY" -c "
import os, sys
d = sys.argv[1]; new = os.path.join(d, '.site_new')
for root, dirs, files in os.walk(new):
    rel = os.path.relpath(root, new)
    dst = os.path.normpath(os.path.join(d, rel))
    if os.path.lexists(dst):
        if os.path.islink(dst) or not os.access(dst, os.W_OK): print(dst)
    for f in files:
        t = os.path.join(dst, f)
        if os.path.lexists(t) and (os.path.islink(t) or not os.access(t, os.W_OK)): print(t)" "$APPDIR")"
  [ -z "$notw" ] || untouched "these paths in the API folder are links or not writable by you, so the update could only half-apply: $(printf '%s ' $notw)"
  ok "every file the update writes is writable"
fi

say "  installing and restarting the API ..."
fail() {
  bad "$1"
  say "  >>> putting the old code back automatically"
  restore_backup "$B" && wait_healthy 300 && { rm -f "$B/IN_PROGRESS"; say ">>> ROLLED BACK: the old version is running again. Bring back $LOG"; exit 1; }
  say ">>> ROLLBACK DID NOT COME BACK HEALTHY. Run: $ME rollback ; then bring back this log and ask Claude"; exit 1
}
asowner "cp -a .site_new/. ./ && rm -rf .site_new" || fail "copying files into place failed"
fix_owner
restart_api "$B" || fail "restarting the API failed"
wait_healthy 300 new || fail "new version did not become healthy within 5 minutes"
ok "new version answers /health"
smoke || fail "test image through /predict/plates/auto failed"
ok "test image read OK"
printf '%s\n' "$VERSION" "installed $(date '+%F %T') from $KIT" > "$B/new_version"
if [ "$KIND" = docker ]; then docker cp "$B/new_version" "$C:$APPDIR/DEPLOYED_VERSION"; else cp "$B/new_version" "$APPDIR/DEPLOYED_VERSION"; fi \
  && fix_owner || fail "could not record the installed version"
rm -f "$B/IN_PROGRESS"
if [ -n "${SET_RESTART:-}" ] && [ "$KIND" = docker ]; then
  if docker update --restart unless-stopped "$C" >/dev/null; then ok "Docker will now start it again after a reboot (restart policy unless-stopped)"
  else bad "could not set the restart policy (the update itself is fine)"; fi
fi
say ""
say ">>> DONE. Running: $VERSION"
carry_done
say "    Undo any time with: $ME rollback"
