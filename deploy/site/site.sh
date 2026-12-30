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
#   bash site.sh start      starts a plain program again that is down, as it last ran (after a reboot, say)
#   bash site.sh probe      GPU memory check (~2 min, synthetic images) -> reports/*.json
#
# The API can run in a Docker container (found by its published port, 7862 by default;
# code copied in with `docker cp`, image/weights/volumes/flags untouched) or as a plain
# python process on this host (found by the port it listens on; its files are swapped in
# place and it is restarted with the same command, folder, user and environment).
# Every run writes a log under logs/. Overrides: CONTAINER=<name>, PORT=<host port>.
set -uo pipefail

KIT="$(cd "$(dirname "$0")" && pwd)"
ME="${SITE_ME:-bash $0}"
missing=""
for t in grep sed tee head tail cat date mkdir rm mv cp sleep nohup kill; do command -v "$t" >/dev/null || missing="$missing $t"; done
[ -z "$missing" ] || { echo ">>> STOPPED: this server lacks basic commands:$missing. Nothing was changed."; exit 1; }
MODE="${1:-plan}"
ASKED_DIR="${APPDIR:-}"; ASKED_DIR="${ASKED_DIR%/}"  # `start` only: the API's folder, when the kit cannot tell
PORT="${PORT:-7862}"
HEALTH_WAIT="${SITE_HEALTH_WAIT:-300}"  # seconds to wait for /health after a restart
SMOKE_WAIT="${SITE_SMOKE_WAIT:-300}"    # seconds the test read waits for a busy GPU
SMOKE_PAUSE="${SITE_SMOKE_PAUSE:-30}"   # seconds before a read that ended in an error is tried again
TS="${SITE_TS:-$(date +%Y%m%d-%H%M%S)}"
port_owners() {  # names of containers whose HOST side binds $PORT (`docker ps --filter publish=` matches the container side); $1=-a adds stopped ones
  local id name
  docker ps ${1:-} --format '{{.ID}} {{.Names}}' 2>/dev/null | while read -r id name; do
    grep -qx "$PORT" <<<"$(docker inspect --type container -f '{{range $p, $b := .HostConfig.PortBindings}}{{range $b}}{{.HostPort}} {{end}}{{end}}' "$id" 2>/dev/null | tr ' ' '\n')" && printf '%s\n' "$name"
  done
  return 0
}

listen_inodes() {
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

listen_pids() {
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
# As root in a kit of another user, every file made here would lock that user out, who is the one that can update a
# plain program. So this comes before the first write; kit/run.sh asks for it alone (`may-run`) for the same reason.
copy_command() {  # $1 the home folder it is for: one command that copies this kit there and goes on from the copy
  local folder="$KIT" script=site.sh name to i=2
  [ ! -f "$KIT/run.sh" ] || script=run.sh
  [ "${KIT##*/}" != kit ] || { folder="${KIT%/kit}"; script="kit/$script"; }
  name="${folder##*/}"
  # shellcheck disable=SC2088  # the text of a command, for the user who runs it
  to="~/"
  # shellcheck disable=SC2088
  while [ -e "$1/$name" ]; do name="${folder##*/}-$i"; to="~/'$name'"; i=$((i+1)); done
  printf "cp -r '%s' %s && cd ~/'%s' && bash %s" "$folder" "$to" "$name" "$script"
  [ "$MODE" = plan ] || printf ' %s' "$MODE"
}
sudo_is_wrong() {  # sets PROBLEM
  [ "$(id -u)" = 0 ] || return 1
  local pid p user
  if [ -O "$KIT/site.sh" ]; then  # root's own kit: right for Docker and for an API of root, a dead end for any other
    [ -z "${CONTAINER:-}" ] || return 1
    if command -v docker >/dev/null && [ -n "$(port_owners -a)" ]; then return 1; fi
    pid="$(listen_pids | head -1)"
    [ -n "$pid" ] && [ ! -O "/proc/$pid" ] && ! grep -q docker "/proc/$pid/cgroup" 2>/dev/null || return 1
    user="$(ls -ld "/proc/$pid" | awk '{ print $3 }')"
    PROBLEM="this kit's folder belongs to root, and the API runs as user $user, who has to run the kit. As $user, without sudo: $(copy_command "$(sed -n "s/^$user:.*:\(\/[^:]*\):[^:]*\$/\1/p" /etc/passwd | head -1)")"
    return 0
  fi
  for p in logs backups reports .lock .lockdir; do
    [ ! -L "$KIT/$p" ] || { PROBLEM="$KIT/$p is a link, and root must not write through it. Delete the link and run this again"; return 0; }
  done
  [ -z "${CONTAINER:-}" ] || return 1
  [ ! -e "$KIT/logs" ] || [ ! -O "$KIT/logs" ] || return 1  # sudo was right before
  if command -v docker >/dev/null && [ -n "$(port_owners -a)" ]; then return 1; fi
  pid="$(listen_pids | head -1)"
  PROBLEM="the API is not in Docker, so this kit must not run as root. Run it without sudo: $ME $MODE"
  [ -n "$pid" ] || { PROBLEM="no program and no container serves port $PORT, so the API is down, and root must not start it. Run this without sudo: $ME start"; return 0; }
  [ ! -O "/proc/$pid" ] || return 1  # root runs the API
  [ "$(ls -nd "/proc/$pid" | awk '{ print $3 }')" = "$(ls -n "$KIT/site.sh" | awk '{ print $3 }')" ] \
    || PROBLEM="the program on port $PORT runs as user $(ls -ld "/proc/$pid" | awk '{ print $3 }'), and this kit belongs to $(ls -l "$KIT/site.sh" | awk '{ print $3 }'). Copy the kit's folder to the home of the API's user, log in as that user and run it there without sudo"
}
kit_is_closed() {  # sets PROBLEM when this user cannot write to the kit: root unpacked or copied it, or ran it before
  local p closed=""
  for p in "$KIT/.lock" "$KIT/backups" "$KIT/logs" "$KIT"; do
    [ ! -e "$p" ] || [ -w "$p" ] || closed="$p"
  done
  [ -n "$closed" ] || return 1
  if [ -n "${CONTAINER:-}" ] || { [ -z "$(listen_pids)" ] && { port_busy || [ -n "$(port_owners -a)" ]; }; }; then  # Docker, or a program of another user
    PROBLEM="$closed belongs to another user (an earlier run used sudo). Run it the same way: sudo $ME $MODE"
  elif [ -O "$KIT" ] && [ ! -w "$KIT" ]; then PROBLEM="you cannot write to this kit's folder. Allow it, then run this again: chmod -R u+w '$KIT'"
  else PROBLEM="you cannot write to $closed (it belongs to $(ls -ld "$closed" | awk '{ print $3 }')). Copy the kit to your home folder and go on from there, without sudo: $(copy_command "${HOME:-/nonexistent}")"; fi
}
[ "$MODE" != may-run ] || { MODE="${2:-plan}"; ONLY_CHECK=1; }
if sudo_is_wrong || kit_is_closed; then echo ">>> STOPPED: $PROBLEM"; echo ">>> Nothing was changed."; exit 1; fi
[ -z "${ONLY_CHECK:-}" ] || exit 0
mkdir -p "$KIT/logs" "$KIT/backups" 2>/dev/null
[ -d "$KIT/logs" ] && [ -d "$KIT/backups" ] || { echo ">>> STOPPED: could not create $KIT/logs and $KIT/backups (no disk space left?). Nothing was changed."; exit 1; }
[ ! -O "$KIT/backups" ] || chmod go-w "$KIT/backups" 2>/dev/null  # start records live here, and c09 has umask 002
LOG="$KIT/logs/$MODE-$TS.log"
RC="$KIT/logs/$MODE-$TS.rc"

lock_held() {  # an apply, rollback or start of this kit runs right now
  if command -v flock >/dev/null; then [ -e "$KIT/.lock" ] || return 1; flock -n -E 75 "$KIT/.lock" true 2>/dev/null; [ $? = 75 ]; return; fi
  local o; o="$(cat "$KIT/.lockdir/pid" 2>/dev/null)"
  [ -n "$o" ] && kill -0 "$o" 2>/dev/null && { [ ! -r "${SITE_PROC:-/proc}/$o/cmdline" ] || grep -q 'site\.sh' <<<"$(tr '\0' ' ' < "${SITE_PROC:-/proc}/$o/cmdline")"; }
}
if { [ "$MODE" = apply ] || [ "$MODE" = rollback ]; } && [ -z "${SITE_DETACHED:-}" ]; then
  { printf '\n' > "$LOG"; } 2>/dev/null || { echo ">>> STOPPED: no disk space left in $KIT, so not even a log can be written. Free some space and run this again. Nothing was changed."; exit 1; }
  ss=""; command -v setsid >/dev/null && ss=setsid
  SITE_DETACHED=1 SITE_TS="$TS" nohup $ss bash "$0" "$MODE" </dev/null >/dev/null 2>&1 & run=$!
  printf '(runs in the background; safe if this SSH session drops. Log: %s)\n' "$LOG"
  tail -n +1 -f "$LOG" & tailpid=$!
  i=0; gone=0
  while [ ! -f "$RC" ] && [ $i -lt 2400 ] && [ $gone -lt 3 ]; do
    sleep 1; i=$((i+1))
    if kill -0 "$run" 2>/dev/null || lock_held; then gone=0; else gone=$((gone+1)); fi
  done
  sleep 1; kill "$tailpid" 2>/dev/null
  rc="$(cat "$RC" 2>/dev/null)"
  [ -z "$rc" ] || exit "$rc"
  if [ -f "$RC" ]; then echo ">>> STOPPED: no disk space left in $KIT, so the result could not be written. Free some space, then see what is installed: $ME check"
  elif [ $gone -lt 3 ]; then echo ">>> still running after 40 min; check later with: $ME status"
  elif grep -q 'site kit' "$LOG"; then echo ">>> STOPPED: the $MODE was cut off before its end. See what is left to do: $ME check"
  else echo ">>> STOPPED: the $MODE did not begin. Nothing was changed. Bring back $LOG and ask Claude"; fi
  exit 1
fi
take_lock() {  # one apply, rollback or start at a time
  exec 9>"$KIT/.lock"
  busy() { printf '\n>>> STOPPED: another apply/rollback from this kit is still running%s\n>>> Nothing was changed by this step. Log: %s\n' "${1:-}" "$LOG"; exit 1; }
  # `status` and `check` hold the lock for a moment when they ask whether it is free.
  if command -v flock >/dev/null; then flock -n 9 || { sleep 1; flock -n 9; } || busy
  else  # no flock here: a lock folder holding the owner's pid; a dead owner's lock is taken over
    if ! mkdir "$KIT/.lockdir" 2>/dev/null; then
      owner="$(cat "$KIT/.lockdir/pid" 2>/dev/null)"; [ -n "$owner" ] || { sleep 2; owner="$(cat "$KIT/.lockdir/pid" 2>/dev/null)"; }
      proc="${SITE_PROC:-/proc}/$owner/cmdline"  # after a reboot the pid may belong to another program
      [ -n "$owner" ] && kill -0 "$owner" 2>/dev/null && { [ ! -r "$proc" ] || grep -q 'site\.sh' <<<"$(tr '\0' ' ' < "$proc")"; } && busy " (if none is, delete the folder $KIT/.lockdir and run again)"
    fi
    echo $$ > "$KIT/.lockdir/pid"
    trap 'rc=$?; rm -rf "$KIT/.lockdir"; echo $rc > "$RC"' EXIT
  fi
}
if [ -n "${SITE_DETACHED:-}" ]; then
  trap 'echo $? > "$RC"' EXIT
  exec >>"$LOG" 2>&1
  take_lock
else
  exec > >(tee -a "$LOG") 2>&1
  [ "$MODE" != start ] || take_lock
fi

say()  { printf '%s\n' "$*"; }
ok()   { printf '  [ OK ] %s\n' "$*"; }
bad()  { printf '  [FAIL] %s\n' "$*"; }
WROTE=0  # set once this run has copied code into the API or restarted it; die then says so
die()  { [ "$WROTE" = 1 ] && changed "$@"; printf '\n>>> STOPPED: %s\n>>> Nothing was changed by this step. Log: %s\n' "$*" "$LOG"; exit 1; }
changed() { printf '\n>>> STOPPED: %s\n>>> This step HAD changed the API before it stopped: bring back this log and ask Claude. Log: %s\n' "$*" "$LOG"; exit 1; }
carry_done() {
  [ -f "$KIT/CARRY" ] || return 0
  local c; c="$(head -1 "$KIT/CARRY")"
  local from="${CODE_KIND:+$CODE}" made_for; read -r made_for _ < "$KIT/BASE" 2>/dev/null || made_for=""
  [ -n "$from" ] || { local b; b="$(latest_backup)"; [ -n "$b" ] && from="$(cat "$b/from" 2>/dev/null)"; }
  if [ "${CODE_KIND:-}" = known ] || { [ -z "${CODE_KIND:-}" ] && [ -n "$from" ] && [ "$from" != "$made_for" ] && ! grep -qw -- "$from" "$KIT/BASE"; }; then
    say ">>> DONE: traffic-ai $from -> ${c##* } (this kit was made for $made_for)"
  else say ">>> DONE: $c"; fi
}
CODE=""; CODE_KIND=""; BASE_NAME=""; CUDA_PROBLEM=""

usage() { sed -n '2,20p' "$0" | sed 's/^# \{0,1\}//'; exit 2; }
case "$MODE" in plan|check|apply|rollback|status|start|probe|boot) ;; *) usage ;; esac

VERSION="$(cat "$KIT/VERSION" 2>/dev/null || echo unknown)"
say "== traffic-ai site kit: $MODE  ($(date '+%F %T'))"
say "   kit version: $VERSION"

REDACTED='***'
mask_first_word() {
  case "$1" in *=*|*://*) MASKED="$REDACTED" ;; *) MASKED="$1" ;; esac
}
mask_module_after_dash_m() {
  case "$1" in *[!A-Za-z0-9_.:]*) MASKED="$REDACTED" ;; *) MASKED="$1" ;; esac
}
mask_long_flag() {
  case "$1" in
    --[a-z]*=*) MASKED="${1%%=*}=$REDACTED" ;;
    *) case "${1#--}" in *[!a-z0-9-]*) MASKED="$REDACTED" ;; *) MASKED="$1" ;; esac ;;
  esac
}
mask_script_path() {
  case "$1" in *[!A-Za-z0-9_./-]*) MASKED="$REDACTED" ;; *) MASKED="$1" ;; esac
}
mask_asgi_app() {
  case "$1" in
    [A-Za-z_]*:[A-Za-z_]*) case "${1%%:*}|${1#*:}" in *[!A-Za-z0-9_.\|]*|*\|*\|*) MASKED="$REDACTED" ;; *) MASKED="$1" ;; esac ;;
    *) MASKED="$REDACTED" ;;
  esac
}
mask_word() {
  local word="$1" previous="$2"
  case "$word" in
    --[a-z]*) mask_long_flag "$word" ;;
    -[A-Za-z]) MASKED="$word" ;;
    -[A-Za-z]*) MASKED="${word:0:2}$REDACTED" ;;
    @reboot|export|exec|bash|sh|nohup|cd|\;|\&\&) MASKED="$word" ;;
    *.py|*.sh) mask_script_path "$word" ;;
    *) case "$previous" in
         uvicorn|gunicorn|hypercorn) mask_asgi_app "$word" ;;
         *) MASKED="$REDACTED" ;;
       esac ;;
  esac
}
redact() (
  set -f
  local line word out first_word=1 module_next previous
  while IFS= read -r line || [ -n "$line" ]; do
    out=""; first_word=1; module_next=0; previous=""
    for word in $line; do
      if [ "$first_word" = 1 ]; then first_word=0; mask_first_word "$word"
      elif [ "$module_next" = 1 ]; then module_next=0; mask_module_after_dash_m "$word"
      elif [ "$word" = "-m" ]; then module_next=1; MASKED="$word"
      else mask_word "$word" "$previous"; fi
      previous="$MASKED"
      out="$out $MASKED"
    done
    printf '%s\n' "${out# }"
  done
)

BOOT_LINES=""
boot_report() {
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

INSTALL_KIND=none; PROBLEM=""; CONTAINER_ID=""; CONTAINER_NAME=""; APPDIR=""; PY=""; APP_PID=""; APP_UID=""; UNIT=""; INNER_PORT="$PORT"

docker_usable() {
  command -v docker >/dev/null || return 1
  local err; err="$(docker ps -q 2>&1 >/dev/null)" && return 0
  case "$err" in *permission*|*denied*) PROBLEM="docker needs root here. Re-run with sudo: sudo $ME $*" ;; esac
  return 1
}

find_docker_python() {
  local argv0 cand
  argv0="$(docker exec "$CONTAINER_ID" sh -c 'for p in /proc/[0-9]*; do a=$(tr "\\0" "\\n" < $p/cmdline 2>/dev/null); case "$a" in *main.py*|*uvicorn*) printf "%s" "$a" | head -1; exit 0;; esac; done; exit 1')" || argv0=""
  for cand in "$argv0" "$APPDIR/.venv/bin/python" python3 python; do
    case "$cand" in ""|*/uv|uv|sh|*/sh|bash|*/bash) continue ;; esac
    if docker exec -w "$APPDIR" "$CONTAINER_ID" "$cand" -c "import fastapi, cv2" >/dev/null 2>&1; then PY="$cand"; return 0; fi
  done
  PROBLEM="cannot find the python that runs the API inside container $CONTAINER_NAME (tried: $argv0, .venv, python3, python)"; return 1
}

find_docker() {
  if [ -n "${CONTAINER:-}" ]; then CONTAINER_NAME="$CONTAINER"; else
    local names n; names="$(port_owners)"
    n="$(printf '%s' "$names" | grep -c . || true)"
    [ "$n" = 0 ] && return 1
    [ "$n" = 1 ] || { PROBLEM="several containers publish port $PORT ($names). Pick one: CONTAINER=<name> $ME $MODE"; return 1; }
    CONTAINER_NAME="$names"
  fi
  docker inspect --type container "$CONTAINER_NAME" >/dev/null 2>&1 || { PROBLEM="container '$CONTAINER_NAME' does not exist"; return 1; }
  CONTAINER_ID="$(docker inspect --type container -f '{{.Id}}' "$CONTAINER_NAME")"
  local status; status="$(docker inspect --type container -f '{{.State.Status}}' "$CONTAINER_ID")"
  [ "$status" = running ] || { PROBLEM="container '$CONTAINER_NAME' is not running ($status)"; return 1; }
  APPDIR="$(docker inspect --type container -f '{{.Config.WorkingDir}}' "$CONTAINER_ID")"; APPDIR="${APPDIR:-/app}"
  case "$APPDIR" in *[!A-Za-z0-9._/-]*) PROBLEM="the container's code folder has unusual characters ($APPDIR)"; return 1 ;; esac
  docker exec "$CONTAINER_ID" test -f "$APPDIR/main.py" || { PROBLEM="no main.py in $CONTAINER_NAME:$APPDIR; this is not the traffic-ai API"; return 1; }
  find_docker_python || return 1
  INSTALL_KIND=docker; INSTALL_OWNER="$CONTAINER_NAME"; INSTALL_OWNER_ID="$CONTAINER_ID"
  if command -v awk >/dev/null; then
    INNER_PORT="$(docker port "$CONTAINER_ID" 2>/dev/null | awk -v p=":$PORT" '$0 ~ p"$" {split($1,a,"/"); print a[1]; exit}')"
  fi
  INNER_PORT="${INNER_PORT:-7862}"
  return 0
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
service_of() {  # $1 a cgroup file: the service that runs the program. What cron, at or a login starts also sits in their service
  local u; u="$(sed -n 's#.*/system\.slice/\(.*\.service\)$#\1#p' "$1" 2>/dev/null | head -1)"
  case "$u" in cron.service|crond.service|cronie.service|anacron.service|atd.service|ssh.service|sshd.service) ;; *) printf '%s' "$u" ;; esac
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
  UNIT="$(service_of "/proc/$APP_PID/cgroup")"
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
  INSTALL_KIND=native; INSTALL_OWNER="native:$APPDIR"; INSTALL_OWNER_ID="native:$APPDIR"; INNER_PORT="$PORT"
  return 0
}

detect_install_kind() {
  INSTALL_KIND=none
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

survey() {
  say "  --- how the API runs here (read-only survey) ---"
  say "  Programs listening on port $PORT: $(listen_pids | tr '\n' ' ')"
  say "  Python API processes (main.py / uvicorn) outside Docker:"
  local p a found=0
  for p in /proc/[0-9]*; do
    a="$( { tr '\0' ' ' < "$p/cmdline"; } 2>/dev/null | redact)"
    case "$a" in *main.py*|*uvicorn*) ;; *) continue ;; esac
    grep -q docker "$p/cgroup" 2>/dev/null && continue
    found=1; say "    pid ${p#/proc/}  dir $(readlink "$p/cwd" 2>/dev/null || echo '?')  cmd: $a"
  done
  [ "$found" = 1 ] || say "    none"
  boot_report
  if command -v docker >/dev/null; then
    say "  Containers publishing port $PORT (others on this host are not listed):"
    port_owners -a | while read -r n; do say "    $n  $(docker inspect --type container -f '{{.Config.Image}}  {{.State.Status}}' "$n" 2>/dev/null)"; done
    say "  other containers running: $(docker ps -q 2>/dev/null | wc -l | tr -d ' ') in total"
  else say "  Docker: not installed"; fi
}

spec_ok() {
  local d="$1" x m
  for x in "$d" "$d/launch.argv" "$d/launch.env" "$d/launch.uid" "$d/launch.out" "$d/launch.py"; do
    [ -e "$x" ] && [ -O "$x" ] || { PROBLEM="$x is missing or not owned by you"; return 1; }
    m="$(ls -ld "$x" | cut -c1-10)"
    case "$m" in ?????w????|????????w?) PROBLEM="$x can be changed by other users"; return 1 ;; esac
  done
  [ "$(id -u)" = "$(cat "$d/launch.uid")" ] || { PROBLEM="that backup was made by user $(id -nu "$(cat "$d/launch.uid")" 2>/dev/null || cat "$d/launch.uid"). Re-run as that user: sudo -u $(id -nu "$(cat "$d/launch.uid")" 2>/dev/null || echo "#$(cat "$d/launch.uid")") $ME $MODE"; return 1; }
}

unit_now() {  # the record may be older than the service, or the service may be stopped or gone since
  if [ -z "$UNIT" ] && grep -q "traffic-ai site kit" "$UNITF" 2>/dev/null && grep -qxF "WorkingDirectory=$APPDIR" "$UNITF"; then UNIT="$SVC"; fi
  [ -n "$UNIT" ] || return 0
  case "$(systemctl is-active "$UNIT" 2>/dev/null)" in inactive|failed|deactivating|unknown) UNIT="" ;; esac
}
adopt_native_backup() {
  local b="$1" o; o="$(cat "$b/container" 2>/dev/null)"
  case "$o" in native:*) ;; *) return 1 ;; esac
  [ -f "$b/launch.argv" ] && [ -f "$b/launch.py" ] || return 1
  spec_ok "$b" || die "$PROBLEM"
  case "${o#native:}" in *[!A-Za-z0-9._/-]*) die "the folder recorded in $b has unusual characters" ;; esac
  [ -O "${o#native:}" ] || die "the folder recorded in $b (${o#native:}) is not owned by you"
  INSTALL_KIND=native; APPDIR="${o#native:}"; INSTALL_OWNER="$o"; INSTALL_OWNER_ID="$o"; PY="$(cat "$b/launch.py")"; UNIT="$(cat "$b/launch.unit" 2>/dev/null)"; APP_PID=""; INNER_PORT="$PORT"
  APP_UID="$(id -u)"  # spec_ok: this user made the record
  unit_now
  say "  the API is not running; using the folder recorded in $b: $APPDIR"
}

adopt_docker_backup() {
  local b="$1" id name appdir
  id="$(cat "$b/container_id" 2>/dev/null)"; name="$(cat "$b/container" 2>/dev/null)"
  [ -n "$id" ] && [ -n "$name" ] && command -v docker >/dev/null || return 1
  local status; status="$(docker inspect --type container -f '{{.State.Status}}' "$id" 2>/dev/null)"
  case "$status" in exited|created|restarting) ;; *) return 1 ;; esac
  appdir="$(docker inspect --type container -f '{{.Config.WorkingDir}}' "$id")"; appdir="${appdir:-/app}"
  case "$appdir" in *[!A-Za-z0-9._/-]*) return 1 ;; esac
  local what="was not finished"; [ -f "$b/IN_PROGRESS" ] || what="is the last backup"
  say "  container $name is $status, not running, and $b $what: copying its backed-up code back, then starting it"
  WROTE=1
  docker cp "$b/code/." "$id:$appdir/" || changed "could not copy the backup into the stopped container $name"
  if [ -f "$b/onnx/COMPLETE" ]; then
    CONTAINER_ID="$id"; put_package_files "$b" "$(cat "$b/onnx/site")" || changed "could not copy the old ONNX Runtime into the stopped container $name"
  fi
  if [ "$status" = restarting ]; then docker restart "$id" >/dev/null; else docker start "$id" >/dev/null; fi \
    || changed "the backed-up code is back in $name, but starting it failed"
  CONTAINER="$name"; PROBLEM=""
  find_docker || changed "$name is started with its backed-up code, but: $PROBLEM"
  after_restore "$b" || changed "could not put the old ONNX Runtime back in $name"
}

latest_backup() {  # newest backup that finished (COMPLETE); a backup cut off by a full disk is skipped
  local d last=""; for d in "$KIT"/backups/*/; do [ -f "${d}COMPLETE" ] && last="${d%/}"; done; printf '%s' "$last"
}
other_copies() {  # after "no backup found": the copies of this same kit next to it that hold one of this API. Never another kit
  local c k last="$KIT"
  for c in "$KIT"/../*/backups/*/COMPLETE "$KIT"/../../*/kit/backups/*/COMPLETE; do
    [ -f "$c" ] && [ "$(cat "${c%/*}/container_id" 2>/dev/null)" = "$INSTALL_OWNER_ID" ] || continue
    k="$(cd "${c%/*}/../.." && pwd)"
    [ "$k" != "$last" ] && [ "$(cat "$k/SHA256SUMS" 2>/dev/null)" = "$(cat "$KIT/SHA256SUMS")" ] || continue
    last="$k"; printf "\n    This copy of the kit has one: bash '%s' rollback" "$k/$([ -f "$k/run.sh" ] && echo run.sh || echo site.sh)"
  done
}
wait_if_running() {  # what an update that is not finished shows is not final, so nothing is said about it
  lock_held || return 0
  # shellcheck disable=SC2012  # our own log names
  local l; l="$(ls -t "$KIT"/logs/apply-*.log "$KIT"/logs/rollback-*.log 2>/dev/null | head -1)"
  say ""; say ">>> WAIT: an apply or rollback from this kit is still running${l:+ (log: $l)}. Nothing was changed."
  say "    Run $ME status again in a few minutes."; exit 1
}
cut_off_in_rollback() { [ "$(cat "$1/IN_PROGRESS" 2>/dev/null)" = rollback ]; }  # $1 backup
cut_off() {  # $1 backup with IN_PROGRESS: what was cut off, and the command that finishes it
  if cut_off_in_rollback "$1"; then say "    A rollback from this kit was cut off. To finish it: $ME rollback"
  else say "    An update from this kit was cut off. To finish it: $ME apply"; fi
}
stop_if_cut_off() {
  local p; p="$(pending_backup)"; [ -n "$p" ] || return 0
  say ""; say ">>> STOPPED: the installed code may be half of an update. Nothing was changed."; cut_off "$p"; exit 1
}
way_out() {  # API not found: say what this kit can still do instead of a dead end
  local p b; p="$(pending_backup)"; b="${p:-$(latest_backup)}"
  case "$PROBLEM" in
    *" is not running ("*)
      [ -n "$b" ] || return 0
      say ""; say ">>> STOPPED: $PROBLEM. Nothing was changed."
      [ -z "$p" ] || cut_off "$p"
      say "    To put back the code from the last backup and start the container: $ME rollback"
      exit 1 ;;
    ""|*"was not found on port"*) ;;  # a plain program that is down looks the same as no API at all
    *) return 0 ;;
  esac
  case "$(cat "$b/container" 2>/dev/null)" in native:*) ;; *) p=""; b="" ;; esac
  if [ -z "$p" ] && ! find_start; then
    [ -n "$START_WHY" ] || return 0
    say ""; say ">>> STOPPED: nothing listens on port $PORT. Nothing was changed. $START_WHY"; exit 1
  fi
  if [ -z "$p" ] && [ -n "$(api_processes "$START_DIR")" ]; then
    say ""; say ">>> WAIT: the API is starting (pid $(api_processes "$START_DIR" | head -1)), port $PORT is not open yet. Nothing was changed."
    say "    Run $ME $MODE again in a minute. If it still says this: $ME start"; exit 1
  fi
  say ""; say ">>> STOPPED: the API is not running (nothing listens on port $PORT). Nothing was changed."
  if [ -n "$p" ]; then cut_off "$p"
  else say "    To start it again as it last ran, from $START_DIR: $ME start"
       say "    Then run $ME again to go on."; fi
  [ -z "$b" ] || say "    To put back the code and packages from before the last update and start the API: $ME rollback"
  exit 1
}

# ---- `start`: a plain program that is down. Nothing starts c09's API at boot. ----
code_in() {  # $1 backup: the version of the code in it
  local v; v="$(cat "$1/from" 2>/dev/null)"; [ -n "$v" ] || v="$(head -1 "$1/code/DEPLOYED_VERSION" 2>/dev/null)"
  printf '%s' "${v:-a version without a name}"
}
pending_backup() { local m p=""; for m in "$KIT"/backups/*/IN_PROGRESS; do [ -f "$m" ] && p="${m%/IN_PROGRESS}"; done; printf '%s' "$p"; }
START_DIR=""   # the API's folder
START_FROM=""  # the start record to use; empty when there is none and the folder has to do
START_WHY=""   # what the operator has to do before `start` can work
is_api_folder() {
  case "$1" in *[!A-Za-z0-9._/-]*) return 1 ;; esac
  [ -d "$1/utils" ] && [ -O "$1" ] && grep -q 'predict/plates' "$1/main.py" 2>/dev/null
}
record_folder() {  # $1 a start record: a backup of this kit or an earlier one, or what starts the API at boot
  local o; o="$(cat "$1/appdir" 2>/dev/null)"; [ -n "$o" ] || o="$(cat "$1/container" 2>/dev/null)"
  printf '%s' "${o#native:}"
}
find_start() {  # sets START_DIR, and START_FROM to the newest usable record. Fails when nothing can be started
  START_DIR=""; START_FROM=""; START_WHY=""
  [ -r /proc/net/tcp ] || return 1
  local r d p PROBLEM="" h="${HOME:-/nonexistent}"; local -a found=()
  for r in "$KIT"/backups/*/ "$KIT"/start/ "$BOOT_DIR"/ "$KIT"/../*/backups/*/ "$KIT"/../../*/kit/backups/*/ "$h"/*/backups/*/ "$h"/*/kit/backups/*/; do
    r="${r%/}"; [ -s "$r/launch.argv" ] && [ -s "$r/launch.env" ] || continue
    d="$(record_folder "$r")"
    [ -n "$d" ] && { [ -z "$ASKED_DIR" ] || [ "$d" = "$ASKED_DIR" ]; } && is_api_folder "$d" && spec_ok "$r" || continue
    p="$(tr '\0' '\n' < "$r/launch.env" | sed -n 's/^PORT=//p' | tail -1)"; [ "${p:-$PORT}" = "$PORT" ] || continue
    if [ -z "$START_FROM" ] || [ "$r/launch.argv" -nt "$START_FROM/launch.argv" ]; then START_FROM="$r"; START_DIR="$d"; fi
  done
  [ -z "$START_FROM" ] || return 0
  if [ -n "$ASKED_DIR" ]; then
    is_api_folder "$ASKED_DIR" && [ -x "$ASKED_DIR/.venv/bin/python3" ] && { START_DIR="$ASKED_DIR"; return 0; }
    START_WHY="$ASKED_DIR is not a folder of the traffic-ai API that is yours and has .venv/bin/python3 in it"; return 1
  fi
  for d in "$h"/*/ "$h"/*/*/ {/mnt,/data,/opt,/srv}/*/ {/mnt,/data,/opt,/srv}/*/*/ {/mnt,/data,/opt,/srv}/*/*/*/; do
    d="${d%/}"; [ -x "$d/.venv/bin/python3" ] && is_api_folder "$d" && found+=("$d")
  done
  case "${#found[@]}" in
    0) return 1 ;;
    1) START_DIR="${found[0]}" ;;
    *) START_WHY="Several folders hold the API. Start the one that ran, with one of:$(printf "\n      APPDIR=%s $ME start" "${found[@]}")"; return 1 ;;
  esac
}
api_processes() {  # $1 the API's folder: programs that run it, also before they open the port
  local p
  for p in /proc/[0-9]*; do
    [ "$(readlink "$p/cwd" 2>/dev/null)" = "$1" ] || continue
    case "$( { tr '\0' ' ' < "$p/cmdline"; } 2>/dev/null)" in *python*main.py*|*uvicorn*main:app*) printf '%s\n' "${p#/proc/}" ;; esac
  done
}
folder_record() {  # makes a start record from nothing but START_DIR: the usual command, in this login's environment
  local x; START_FROM="$KIT/start"
  ( umask 077; mkdir -p "$START_FROM" ) || return 1
  printf '%s\0' .venv/bin/python3 main.py > "$START_FROM/launch.argv"
  ( umask 077
    while IFS= read -r -d '' x; do
      case "$x" in SITE_*|SUDO_*|APPDIR=*|BOOT_HOW=*|CHOICE=*|CONTAINER=*|FORCE_UNHEALTHY=*|ALLOW_RM=*|SET_RESTART=*) ;; *) printf '%s\0' "$x" ;; esac
    done < "/proc/$$/environ" > "$START_FROM/launch.env" )
  id -u > "$START_FROM/launch.uid"; : > "$START_FROM/launch.unit"
  printf '%s' "$START_DIR/.venv/bin/python3" > "$START_FROM/launch.py"
  printf '%s' "$KIT/logs/api-native.log" > "$START_FROM/launch.out"
  printf '%s' "$START_DIR" > "$START_FROM/appdir"
  chmod go-w "$START_FROM" "$START_FROM"/*
}
start_api() {
  local p i=0
  if port_busy; then
    detect_install_kind || die "$PROBLEM"
    if [ -z "${RESTART:-}" ]; then
      answers_health >/dev/null && { ok "the API is already running: ${CONTAINER_NAME:-pid $APP_PID}, folder $APPDIR"; stop_if_cut_off; return 0; }
      die "the API runs (${CONTAINER_NAME:-pid $APP_PID}), but /health does not answer. Restart it as it runs now: RESTART=1 $ME start"
    fi
    stop_if_cut_off
    START_FROM="$KIT/start"
    ( umask 077; rm -rf "$START_FROM" && mkdir "$START_FROM" && save_launch "$START_FROM" && printf '%s' "$APPDIR" > "$START_FROM/appdir" ) || die "could not write to $START_FROM"
    [ "$INSTALL_KIND" = docker ] || spec_ok "$START_FROM" || die "$PROBLEM"
    say "  restarting the API as it runs now"
    trap '' HUP PIPE  # as below
    restart_api "$START_FROM" || changed "the API did not start again"
    started_again; return 0
  fi
  p="$(pending_backup)"
  case "$(cat "$p/container" 2>/dev/null)" in native:*) way_out ;; esac
  find_start || { [ -n "$START_WHY" ] || START_WHY="found neither a start record nor the API's folder. Name the folder: APPDIR=<folder> $ME start"; die "$START_WHY"; }
  while [ -n "$(api_processes "$START_DIR")" ] && ! port_busy && [ $i -lt "$HEALTH_WAIT" ]; do
    [ $i -gt 0 ] || say "  the API is starting already (pid $(api_processes "$START_DIR" | head -1)); waiting for port $PORT ..."
    sleep 1; i=$((i+1))
  done
  if ! port_busy; then
    p="$(api_processes "$START_DIR" | tr '\n' ' ')"
    [ -z "$p" ] || die "the API's program runs but has not opened port $PORT after $i s. End it with: kill $p; then run $ME start again"
    if [ -n "$START_FROM" ]; then say "  starting the API as recorded in $START_FROM"
    else say "  no start record found; starting .venv/bin/python3 main.py in $START_DIR"; folder_record || die "could not write to $KIT/start"; fi
    INSTALL_KIND=native; APPDIR="$START_DIR"; INNER_PORT="$PORT"; APP_UID="$(id -u)"; APP_PID=""
    PY="$(cat "$START_FROM/launch.py")"; UNIT="$(cat "$START_FROM/launch.unit" 2>/dev/null)"; unit_now
    trap '' HUP PIPE  # the start goes on when the SSH session drops
    restart_native "$START_FROM" || changed "the API did not start. Its output is in $(cat "$START_FROM/launch.out")"
  fi
  started_again
}
started_again() {
  detect_install_kind || changed "$PROBLEM"
  wait_healthy "$HEALTH_WAIT" || changed "the API runs (${CONTAINER_NAME:-pid $APP_PID}), but /health does not answer"
  say ""; say ">>> STARTED: the API runs again (${CONTAINER_NAME:-pid $APP_PID}, folder $APPDIR, version: $(inapp head -1 DEPLOYED_VERSION 2>/dev/null || echo "not installed by this kit"))."
}
need_api() { detect_install_kind && return 0
  local saved="$PROBLEM"
  if { [ -z "$PROBLEM" ] || case "$PROBLEM" in *" is not running ("*) true ;; *) false ;; esac; } && { [ "$MODE" = rollback ] || [ "$MODE" = apply ]; }; then
    local b; b="$(pending_backup)"
    [ -z "$b" ] && [ "$MODE" = rollback ] && b="$(latest_backup)"
    [ -n "$b" ] && adopt_docker_backup "$b" && return 0
    [ -n "$b" ] && adopt_native_backup "$b" && return 0
  fi
  PROBLEM="$saved"
  way_out
  [ -n "$PROBLEM" ] || { survey; PROBLEM="the API was not found on port $PORT (not a container, not a program on this host). If it uses another port: PORT=<port> $ME $MODE ; otherwise bring back this log and ask Claude."; }; die "$PROBLEM"; }

inapp() {
  if [ "$INSTALL_KIND" = docker ]; then docker exec -w "$APPDIR" "$CONTAINER_ID" "$@"; else (cd "$APPDIR" && "$@"); fi
}
inapp_in() {
  if [ "$INSTALL_KIND" = docker ]; then docker exec -i -w "$APPDIR" "$CONTAINER_ID" "$@"; else (cd "$APPDIR" && "$@"); fi
}
# In a container asowner is root. The container's PATH and library path may name folders the API's user
# can write (a venv's bin comes first), so root gets the system's own programs only.
asowner() {
  if [ "$INSTALL_KIND" = docker ]; then
    docker exec -u 0 -e PATH=/usr/sbin:/usr/bin:/sbin:/bin -e LD_LIBRARY_PATH= -e LD_PRELOAD= -w "$APPDIR" "$CONTAINER_ID" /bin/sh -c "$1"
  else (cd "$APPDIR" && sh -c "$1"); fi
}
get_file() {
  if [ "$INSTALL_KIND" = docker ]; then docker cp "$CONTAINER_ID:$1" "$2"; else cp -a "$1" "$2"; fi
}
put_tree() {  # copies a backup over the code; `cp -a src/.` would also copy src's owner and mode onto the app folder
  WROTE=1
  local keep rc; keep="$(cat "$1/../app_mode" 2>/dev/null)"; [ -n "$keep" ] || keep="$(asowner 'stat -c "%u:%g %a" . 2>/dev/null' 2>/dev/null)"
  if [ "$INSTALL_KIND" = docker ]; then docker cp "$1/." "$CONTAINER_ID:$APPDIR/"; else cp -a "$1/." "$APPDIR/"; fi
  rc=$?
  set_mode "$keep"
  return "$rc"
}
set_mode() { [ -z "$1" ] || asowner "chown ${1% *} . && chmod ${1#* } ." || true; }
until_running() {  # docker exec needs a running container: start one the new code left exited or crash-looping
  [ "$INSTALL_KIND" = docker ] || return 0
  local i=0 st
  while [ $i -lt 60 ]; do
    st="$(docker inspect --type container -f '{{.State.Status}}' "$CONTAINER_ID" 2>/dev/null)"
    [ "$st" = running ] && return 0
    case "$st" in exited|created) docker start "$CONTAINER_ID" >/dev/null 2>&1 ;; esac
    sleep 2; i=$((i+1))
  done
  return 1
}
after_restore() {  # owner, mode and leftovers; needs the API's container running
  local b="$1"
  set_mode "$(cat "$b/app_mode" 2>/dev/null)"
  fix_owner
  if [ -f "$b/no_runtime_env" ]; then asowner "rm -f runtime.env"; fi
  [ -f "$b/code/DEPLOYED_VERSION" ] || asowner "rm -f DEPLOYED_VERSION"
  restore_package "$b" || return 1
  asowner "rm -rf .site_new"
}
fix_owner() {
  if [ "$INSTALL_KIND" = docker ]; then
    asowner "o=\$(stat -c %u:%g '$APPDIR'); chown -R \$o main.py utils runtime.env DEPLOYED_VERSION 2>/dev/null; find tracking scripts -name '*.py' -exec chown \$o {} + 2>/dev/null; true"
  fi
}
unpack_new() {
  asowner "rm -rf .site_new && mkdir -p .site_new" || return 1
  if [ "$INSTALL_KIND" = docker ]; then docker cp - "$CONTAINER_ID:$APPDIR/.site_new" < "$KIT/code.tar" || return 1
  else inapp "$PY" -c "
import sys, tarfile
t = tarfile.open(sys.argv[1])
try: t.extractall(sys.argv[2], filter='data')
except TypeError: t.extractall(sys.argv[2])" "$KIT/code.tar" "$APPDIR/.site_new" || return 1
  fi
  asowner "chmod -R a+rX .site_new"
}

container_gpu_mib() {  # MiB on the GPU held by the container's processes; fails without nvidia-smi
  local pids rows
  rows="$(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits 2>/dev/null)" || return 1
  pids=" $(docker top "$CONTAINER_ID" -eo pid 2>/dev/null | awk 'NR > 1 { printf "%s ", $1 }')"
  printf '%s\n' "$rows" | awk -F', *' -v p="$pids" 'index(p, " " $1 " ") { s += $2 } END { print s + 0 }'
}

health() {
  inapp "$PY" -c "
import sys, urllib.request
urllib.request.install_opener(urllib.request.build_opener(urllib.request.ProxyHandler({})))
try:
    r = urllib.request.urlopen('http://127.0.0.1:$INNER_PORT/health', timeout=5)
    sys.stdout.write(r.read().decode()); sys.exit(0 if r.status == 200 else 1)
except Exception as e:
    sys.stdout.write(str(e)); sys.exit(1)"
}

answers_health() {  # prints the answer. One long request can hold /health up for a moment, so it asks for up to 30 s
  local until body; until=$(( $(date +%s) + (HEALTH_WAIT < 30 ? HEALTH_WAIT : 30) ))
  while :; do
    if body="$(health)"; then printf '%s' "$body"; return 0; fi
    [ "$(date +%s)" -lt "$until" ] || { printf '%s' "$body"; return 1; }
    sleep 3
  done
}
no_answer_help() {  # the API holds its port but /health does not answer
  say "    Wait a minute, then run: $ME status"
  say "    Still no answer? Restart the API as it runs now: RESTART=1 $ME start"
  [ -z "$(latest_backup)" ] || say "    If that does not help, put the old code back: $ME rollback"
}

wait_healthy() {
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

keeps_modes() {  # a USB stick or a shared drive can show every file as writable by all, and spec_ok refuses such a start record
  local f="$KIT/backups/.mode-test.$$" m
  { : > "$f"; } 2>/dev/null || return 0
  chmod 600 "$f" 2>/dev/null; m="$(ls -ld "$f" | cut -c1-10)"; rm -f "$f"
  case "$m" in ?????w????|????????w?) ;; *) return 0 ;; esac
  PROBLEM="this folder is on a disk that keeps no file permissions (a USB stick or a shared drive). Copy it to your home folder and run it there: $(copy_command "${HOME:-/nonexistent}")"; return 1
}
to_disk() {  # a power cut must not leave a marker on the disk without the files it stands for. Best effort: it never stops anything
  local p limit=""; command -v sync >/dev/null || return 0
  ! command -v timeout >/dev/null || limit="timeout 120"
  for p in "$@"; do $limit sync -f "$p" 2>/dev/null || $limit sync 2>/dev/null; done
  return 0
}
verify_kit() {
  [ -f "$KIT/code.tar" ] && [ -f "$KIT/SHA256SUMS" ] || { PROBLEM="kit is incomplete (code.tar or SHA256SUMS missing). Copy the whole folder again."; return 1; }
  [ "$INSTALL_KIND" != native ] || keeps_modes || return 1
  if command -v sha256sum >/dev/null; then KIT_OK_HOW=host; (cd "$KIT" && sha256sum -c --quiet SHA256SUMS)
  elif command -v shasum >/dev/null; then KIT_OK_HOW=host; (cd "$KIT" && shasum -a 256 -c --quiet SHA256SUMS)
  else
    KIT_OK_HOW="the API's python (no sha256sum on this host)"; [ "$INSTALL_KIND" = docker ] && KIT_OK_HOW="the API container (no sha256sum on this host)"
    local sum name got bad=0
    while read -r sum name; do
      [ -n "$name" ] || continue
      got="$(inapp_in "$PY" -c "import hashlib,sys; print(hashlib.sha256(sys.stdin.buffer.read()).hexdigest())" < "$KIT/$name")"
      [ "$got" = "$sum" ] || { echo "  $name: checksum mismatch"; bad=1; }
    done < "$KIT/SHA256SUMS"
    [ "$bad" = 0 ]
  fi || { PROBLEM="kit files are damaged (checksum mismatch). Copy the folder again from the USB stick."; return 1; }
}

NOT_TESTED=""  # set when the card stayed busy, so that no test image was read
UNTESTED="$KIT/not-tested"  # there from then on, until a read works
plate_read() {  # $1 seconds to wait for a busy GPU. Returns 0 the plate was read, 3 the GPU stayed busy, 4 the API answered with an error item, 5 it cannot open its GPU lock file, 1 anything else
  inapp_in "$PY" - "$INNER_PORT" "${1:-$SMOKE_WAIT}" <<'PYEOF'
import json, sys, time, urllib.error, urllib.request, uuid
urllib.request.install_opener(urllib.request.build_opener(urllib.request.ProxyHandler({})))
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
started = time.monotonic()
while True:
    try:
        r = urllib.request.urlopen(req, timeout=300)
        break
    except urllib.error.HTTPError as e:
        text, after = e.read(500).decode(errors="replace"), e.headers.get("Retry-After") or ""
        if e.code != 503 or not after.isdigit():
            print(f"  smoke problem: HTTP {e.code} {text[:200]}")
            sys.exit(1)
        try: reason = str(json.loads(text)["detail"])[:200]
        except (ValueError, KeyError, TypeError): reason = text[:200]
        waited, pause = time.monotonic() - started, min(max(int(after), 1), 60)
        if waited + pause > float(sys.argv[2]):
            print(f"  smoke problem: still HTTP 503 after {waited:.0f} s: {reason}")
            # The two reasons of utils/gpu_admission.py that pass by themselves. A lock file that cannot be opened, or a worker
            # that dies on every read, answers 503 too, and that is no busy card.
            if "MiB free" in reason or "is still loading" in reason: sys.exit(3)
            sys.exit(5 if reason.startswith("GPU startup lock ") else 1)
        print(f"  smoke: HTTP 503 ({reason}); trying again in {pause} s", flush=True)
        time.sleep(pause)
out = json.loads(r.read())
print("  smoke: HTTP", r.status, json.dumps(out)[:200])
items = out.get("results") or []
item = items[0] if items else {}
plate = "".join(ch for ch in str(item.get("plate") or "") if ch.isalnum())
problems = []
if r.status != 200: problems.append(f"HTTP {r.status}")
if not items: problems.append("no results")
if item.get("error") or item.get("type") == "error": problems.append(f"error: {item.get('error') or item}")
if plate != "30A12345": problems.append(f"read {plate!r}, expected '30A12345'")
for p in problems: print("  smoke problem:", p)
sys.exit(4 if item.get("type") == "error" else 1 if problems else 0)
PYEOF
}
api_output() {  # the file a plain program writes its errors to. Reading a pipe or a terminal would wait and take what is in it
  local f; f="/proc/$(listen_pids | head -1)/fd/2"; [ ! -f "$f" ] || printf '%s' "$f"
}
api_output_mark() {  # where the API's output ends now
  if [ "$INSTALL_KIND" = docker ]; then date +%s; return; fi
  local f; f="$(api_output)"; [ -z "$f" ] || wc -c < "$f"
}
ran_out_of_memory() {  # $1 a mark: the API's output since then names a full card. The answer itself hides the reason
  [ -n "$1" ] || return 1
  { if [ "$INSTALL_KIND" = docker ]; then docker logs --since "$1" "$CONTAINER_ID" 2>&1
    else tail -c "+$(( $1 + 1 ))" "$(api_output)" 2>/dev/null; fi
  } | grep -iE 'out of memory|OutOfMemory|ResourceExhausted|Failed to allocate memory' >/dev/null
}
smoke() {  # like plate_read, without 4 and 5: an error item gets two more tries, for a card that was full for a moment
  local try mark rc
  for try in 1 2 3; do
    [ "$try" = 1 ] || { say "  smoke: trying again in $SMOKE_PAUSE s"; sleep "$SMOKE_PAUSE"; }
    mark="$(api_output_mark)"
    plate_read "$@"; rc=$?
    [ "$rc" != 5 ] || { gpu_lock_file; [ -z "$LOCK_PROBLEM" ] || say "  smoke problem: $LOCK_PROBLEM"; return 1; }
    [ "$rc" != 0 ] || rm -f "$UNTESTED"
    [ "$rc" = 4 ] || return "$rc"
  done
  ran_out_of_memory "$mark" || return 1
  say "  smoke problem: the GPU was out of memory at the last try"
  return 3
}

read_test_image() {  # a busy card says nothing about the code, so it is no failure
  smoke; case $? in
    0) ok "test image read OK" ;;
    3) NOT_TESTED=1; { : > "$UNTESTED"; } 2>/dev/null; say "  [WARN] the GPU stayed busy, so the test image was not read" ;;
    *) return 1 ;;
  esac
}

save_launch() {
  [ "$INSTALL_KIND" = native ] || return 0
  ( umask 077
    cat "/proc/$APP_PID/cmdline" > "$1/launch.argv"
    cat "/proc/$APP_PID/environ" > "$1/launch.env" )
  printf '%s' "$APP_UID" > "$1/launch.uid"
  printf '%s' "$PY" > "$1/launch.py"; printf '%s' "$UNIT" > "$1/launch.unit"
  local out; out="$(readlink "/proc/$APP_PID/fd/1" 2>/dev/null)"
  case "$out" in /*" (deleted)"|"") out="$KIT/logs/api-native.log" ;; /dev/*) out="$KIT/logs/api-native.log" ;; /*) [ -w "$out" ] || out="$KIT/logs/api-native.log" ;; *) out="$KIT/logs/api-native.log" ;; esac
  printf '%s' "$out" > "$1/launch.out"
  [ -s "$1/launch.argv" ] || return 1
}
refresh_launch() {  # $1 backup: from now on it starts the API the way it runs now
  rm -rf "$1/launch.now"
  ( umask 077; mkdir "$1/launch.now" && save_launch "$1/launch.now" ) && mv -f "$1/launch.now/"launch.* "$1/" && rmdir "$1/launch.now" && spec_ok "$1"
}

session_pids() {  # $1 pid of a program restart_native started (setsid makes it lead a session): it, its children and its session, without the dead
  local p s; local -a f
  for p in /proc/[0-9]*; do
    { read -r s < "$p/stat"; } 2>/dev/null || continue
    read -r -a f <<<"${s##*) }"  # state, parent, process group, session
    [ "${f[0]}" != Z ] || continue
    if [ "${p##*/}" = "$1" ] || [ "${f[1]}" = "$1" ] || [ "${f[3]}" = "$1" ]; then printf '%s\n' "${p##*/}"; fi
  done
}
end_session() {  # $1 the same pid. Left alone, a slow start would take the port later, with code or packages that were undone since
  local x i=0
  for x in $(session_pids "$1"); do kill -TERM "$x" 2>/dev/null; done
  while [ -n "$(session_pids "$1")" ] && [ $i -lt 30 ]; do sleep 1; i=$((i+1)); done
  for x in $(session_pids "$1"); do kill -KILL "$x" 2>/dev/null; done
  i=0; while [ -n "$(session_pids "$1")" ] && [ $i -lt 15 ]; do sleep 1; i=$((i+1)); done
}
restart_native() {
  WROTE=1
  local spec="$1" pid pids i x out started
  local -a argv=() envv=()
  if [ -n "$UNIT" ] && [ "$(id -u)" = 0 ]; then systemctl restart "$UNIT"; return $?; fi
  if [ -n "$UNIT" ]; then
    pids="$(listen_pids)"  # one that has not opened its port yet is known to systemd only
    [ -n "$pids" ] || pids="$(systemctl show -p MainPID --value "$UNIT" 2>/dev/null | grep -vx 0)"
    pid="$(head -1 <<<"$pids")"
    if [ -n "$pid" ]; then
      for x in $pids; do kill -TERM "$x" 2>/dev/null; done
      i=0; while [ -d "/proc/$pid" ] && [ $i -lt 30 ]; do sleep 1; i=$((i+1)); done
      [ -d "/proc/$pid" ] && kill -KILL "$pid" 2>/dev/null
    fi
    i=0; while ! port_busy && [ $i -lt "$HEALTH_WAIT" ]; do sleep 1; i=$((i+1)); done
    APP_PID="$(listen_pids | head -1)"
    say "  systemd started it again ($UNIT): pid ${APP_PID:-?}"
    [ -n "$APP_PID" ]; return $?
  fi
  # Check and read the whole start record before the stop: nothing about it may cost the running API,
  # and nobody can change it in the time the stop takes.
  spec_ok "$spec" || { say "  $PROBLEM"; return 1; }
  { while IFS= read -r -d '' x; do argv+=("$x"); done < "$spec/launch.argv"; } && [ -n "${argv[0]:-}" ] \
    && { while IFS= read -r -d '' x; do envv+=("$x"); done < "$spec/launch.env"; } \
    || { say "  $spec/launch.argv or launch.env is empty or cannot be read"; return 1; }
  out="$(cat "$spec/launch.out")"
  { : >> "$out"; } 2>/dev/null || out="$KIT/logs/api-native.log"
  pid="$(listen_pids | head -1)"
  if [ -n "$pid" ]; then
    WROTE=1
    for x in $(listen_pids); do kill -TERM "$x" 2>/dev/null; done
    i=0; while [ -d "/proc/$pid" ] && [ $i -lt 30 ]; do sleep 1; i=$((i+1)); done
    [ -d "/proc/$pid" ] && kill -KILL "$pid" 2>/dev/null
    i=0; while port_busy && [ $i -lt 15 ]; do sleep 1; i=$((i+1)); done
    port_busy && { say "  port $PORT is still taken after stopping pid $pid"; return 1; }
    sleep 5
    if port_busy; then say "  something restarted the API by itself (pid $(listen_pids | head -1))"; APP_PID="$(listen_pids | head -1)"; return 0; fi
  fi
  local ss=""; command -v setsid >/dev/null && ss=setsid
  ( exec 9>&-; cd "$APPDIR" && exec env -i ${envv[@]+"${envv[@]}"} $ss nohup "${argv[@]}" </dev/null >>"$out" 2>&1 ) &
  started=$!
  i=0; while ! port_busy && [ $i -lt "$HEALTH_WAIT" ] && [ -n "$(session_pids "$started")" ]; do sleep 1; i=$((i+1)); done
  APP_PID="$(listen_pids | head -1)"
  if [ -n "$APP_PID" ] && grep -qx "$APP_PID" <<<"$(session_pids "$started")"; then
    say "  started again: pid $APP_PID (output goes to $out)"; return 0
  fi
  if [ -n "$APP_PID" ]; then say "  port $PORT was taken by another program (pid $APP_PID), not by the API just started (pid $started)"
  elif [ -n "$(session_pids "$started")" ]; then say "  the API just started (pid $started) did not open port $PORT within $i s; ending it (output is in $out)"
  else say "  the API just started (pid $started) ended by itself after $i s (output is in $out)"; fi
  end_session "$started"
  return 1
}

restart_api() {
  WROTE=1
  if [ "$INSTALL_KIND" = docker ]; then docker restart "$CONTAINER_ID" >/dev/null; else restart_native "$1"; fi
}

put_back() {  # the files of a backup, without the restart
  put_tree "$1/code" || return 1
  if [ -f "$1/onnx/COMPLETE" ] && ! container_running; then put_package_files "$1" "$(cat "$1/onnx/site")" || return 1; fi
  until_running && after_restore "$1"
}
restore_backup() {
  if put_back "$1"; then restart_api "$1"; return; fi
  # The files may now be a mix of old and new. A running API has its code in memory, so it is left alone.
  if [ "$INSTALL_KIND" = docker ]; then until_running
  elif ! port_busy; then
    say "  not every file could be put back; starting the stopped API with the files that are there"
    restart_native "$1"
  fi
  return 1
}

# ---- the GPU package: ONNX Runtime with CUDA support, for fast-plate-ocr ----
# Only a carry has kit/wheels/. The code update is finished and tested before any of this runs, and
# a package that does not work is undone on its own, so it can never cost the update.
GPU_PKG=none      # none (this kit has no package) | present | install | skip
GPU_PKG_WHY=""    # the reason for it
GPU_FACTS=""      # key=value lines from gpu_package.py
FPO_PROBLEM=""    # set when fast-plate-ocr cannot be imported
FPO_STATE=""      # where the last plate read ran, from /health
GPU_FAILED="$KIT/gpu-package.failed"  # why the last try was undone
# Where files wait on their way into a container's site-packages: a folder root makes in the container's own
# root folder. The API's user may own site-packages, but it can neither write nor rename anything here.
SIDE=/.traffic-ai-onnx
gpu_fact() { sed -n "s/^$1=//p" <<<"$GPU_FACTS" | head -1; }
wheel_conf() { sed -n "s/^$1=//p" "$KIT/wheels/$(gpu_fact conf).conf" | head -1; }
code_kb() { inapp sh -c 'du -sk main.py utils tracking runtime.env 2>/dev/null' | sum_kb; }
sum_kb() { awk '$1 ~ /^[0-9]+$/ { s += $1 } END { printf "%d\n", s }'; }
df_free() { awk 'NR == 2 { print $4 }'; }  # from `df -Pk`
number() { case "$1" in ''|*[!0-9]*) return 1 ;; esac; }
gpu_skip() { GPU_PKG=skip; GPU_PKG_WHY="$1"; }

as_the_api() {  # runs a command in the API's folder with the running API's environment, not the operator's
  [ "$INSTALL_KIND" = native ] || { inapp "$@"; return; }
  local x; local -a envv=()
  [ -r "/proc/$APP_PID/environ" ] || APP_PID="$(listen_pids | head -1)"
  { while IFS= read -r -d '' x; do envv+=("$x"); done < "/proc/$APP_PID/environ"; } 2>/dev/null && [ "${#envv[@]}" -gt 0 ] \
    || { echo "why=the API's environment could not be read"; return 1; }
  ( exec 9>&-; cd "$APPDIR" && exec env -i "${envv[@]}" "$@" )
}

gpu_package_report() {
  GPU_PKG=none; GPU_PKG_WHY=""; FPO_PROBLEM=""
  local f k word; local -a packages=()
  for f in "$KIT"/wheels/*.conf; do
    [ -f "$f" ] || continue
    case "${f##*/}" in *[!A-Za-z0-9._-]*) continue ;; esac
    word=""; for k in PYTHON MACHINE GLIBC CUDA; do word="$word,$(sed -n "s/^NEEDS_$k=//p" "$f" | head -1)"; done
    f="${f##*/}"; packages+=("${f%.conf}=${word#,}")
  done
  [ "${#packages[@]}" -gt 0 ] || return 0
  GPU_FACTS="$(as_the_api "$PY" -c "$(cat "$KIT/gpu_package.py")" "${packages[@]}" 2>/dev/null | LC_ALL=C tr -cd '\11\12\40-\176')"
  GPU_PKG="$(gpu_fact wheel)"; GPU_PKG_WHY="$(gpu_fact why)"
  case "$GPU_PKG" in present|install|skip) ;; *)
    gpu_skip "the API's python did not answer when asked for its packages"
    say "  [WARN] GPU package: not installed, because $GPU_PKG_WHY"; return 0 ;;
  esac
  local cuda onnx error torch; cuda="$(gpu_fact cuda)"; onnx="$(gpu_fact onnxruntime)"; error="$(gpu_fact onnx_error)"; torch="$(gpu_fact torch)"
  say "  API python: Python $(gpu_fact python), glibc $(gpu_fact glibc), CUDA ${cuda:-not named}${torch:+ (torch $torch)}"
  say "  ONNX Runtime: ${onnx:-not installed}; CUDA support: $(gpu_fact cuda_provider)${error:+ ($error)}"
  case "$(gpu_fact fast_plate_ocr)" in
    yes) ok "fast-plate-ocr imports" ;;
    missing) FPO_PROBLEM="fast-plate-ocr is not installed in the API's python" ;;
    *) FPO_PROBLEM="fast-plate-ocr does not import in the API's python ($(gpu_fact fast_plate_ocr))" ;;
  esac
  [ -z "$FPO_PROBLEM" ] || { FPO_PROBLEM="$FPO_PROBLEM, so no version of the API can read plates and the update's own test would fail"; bad "$FPO_PROBLEM"; }
  if [ "$GPU_PKG" = install ] && [ "$INSTALL_KIND" = native ]; then
    if [ "$(gpu_fact linked)" != no ]; then gpu_skip "the API's Python packages are reached through a link, so another program may use them too"
    elif [ "$(gpu_fact writable)" != yes ]; then gpu_skip "the API's user cannot write to the API's Python packages ($(gpu_fact site))"; fi
  fi
  [ "$GPU_PKG" != install ] || gpu_package_named "${packages[@]}"
  [ "$GPU_PKG" != install ] || gpu_package_room
  case "$GPU_PKG" in
    present) ok "GPU package: $GPU_PKG_WHY; the kit's package is not used" ;;
    install) ok "GPU package: apply installs $(wheel_conf WHEEL) after the code update ($GPU_PKG_WHY). It backs up what is there now" ;;
    skip) say "  [NOTE] GPU package: not installed, because $GPU_PKG_WHY. The code update does not need it" ;;
  esac
}
# The answer comes from the API's python, in Docker from inside the container. What reaches a path, arithmetic or an
# unquoted word on this host is compared with the kit's own names or held to plain characters first.
gpu_package_named() {  # $@ the kit's packages as gpu_package_report lists them
  local conf key value known=0; conf="$(gpu_fact conf)"
  for value in "$@"; do [ "${value%%=*}" != "$conf" ] || known=1; done
  [ "$known" = 1 ] || { gpu_skip "the API's python named a package that this kit does not have"; return 0; }
  for key in PACKAGE WHEEL; do
    value="$(wheel_conf "$key")"
    case "$value" in ''|[!A-Za-z0-9]*|*[!A-Za-z0-9._+-]*) gpu_skip "the kit's $conf.conf has an unusual $key"; return 0 ;; esac
  done
  number "$(wheel_conf UNPACKED_KB)" || gpu_skip "the kit's $conf.conf has no plain number for UNPACKED_KB"
}
gpu_package_room() {  # turns install into skip when a path is unusual or a disk is too full
  local site entries name code old=0 free need
  site="$(gpu_fact site)"; entries="$(gpu_fact entries)"
  case "$site" in /*[!A-Za-z0-9._/-]*|[!/]*|/|'') gpu_skip "the package folder has an unusual name ($site)"; return 0 ;; esac
  # The API's own python named them, and root may be going to replace them: only what a package leaves in site-packages.
  case "$site" in */../*|*/./*) gpu_skip "the package folder has an unusual name ($site)"; return 0 ;; */site-packages|*/dist-packages) ;; *) gpu_skip "the package folder has an unusual name ($site)"; return 0 ;; esac
  # First as one text: unquoted, a * would become the names of files that happen to be here.
  case "$entries" in *[!A-Za-z0-9._+\ -]*) gpu_skip "the installed ONNX Runtime has unusual file names"; return 0 ;; esac
  for name in $entries; do
    case "$name" in [!A-Za-z0-9_]*) ;; onnxruntime|?*.dist-info|?*.egg-info) continue ;; esac
    gpu_skip "the installed ONNX Runtime has unusual file names ($entries)"; return 0
  done
  code="$(code_kb)"
  if [ "$INSTALL_KIND" = docker ]; then  # there the old package is copied out; a plain program's is only renamed
    # shellcheck disable=SC2016,SC2086  # $1 belongs to the inner shell; entries are plain names, one word each
    old="$(inapp sh -c 'cd "$1" && shift && [ $# -gt 0 ] && du -sk "$@"' sh "$site" $entries | sum_kb)"
  fi
  free="$(df -Pk "$KIT" 2>/dev/null | df_free)"
  need=$(( code + old + 20480 ))
  if number "$free" && [ "$free" -lt "$need" ]; then
    gpu_skip "not enough disk space for the GPU package: $(( free / 1024 )) MB free in $KIT, needs about $(( need / 1024 )) MB for both backups"; return 0
  fi
  free="$(inapp df -Pk "$site" 2>/dev/null | df_free)"
  need=$(( need + $(wheel_conf UNPACKED_KB) ))
  if number "$free" && [ "$free" -lt "$need" ]; then
    gpu_skip "not enough disk space for the GPU package: $(( free / 1024 )) MB free in $site, needs about $(( need / 1024 )) MB"
  fi
  return 0
}

container_running() { [ "$(docker inspect --type container -f '{{.State.Status}}' "$CONTAINER_ID" 2>/dev/null)" = running ]; }
put_package_files() {  # $1 backup, $2 folder in the container; docker cp also works on a stopped container
  local f
  for f in "$1"/onnx/*.tar; do
    [ -f "$f" ] || continue
    docker cp - "$CONTAINER_ID:$2" < "$f" || return 1
  done
}
open_side() {  # an empty side folder, closed to everyone but root. The container's root folder must be root's alone
  asowner "case \"\$(stat -c '%u:%g %a' /)\" in 0:*[0145][0145]) ;; *) exit 1 ;; esac; rm -rf $SIDE && mkdir -m 700 $SIDE"
}
# A user who owns site-packages can swap any path in or above it at any time. So root goes in, makes sure it
# is where it meant to go, and then uses names in that folder only. rm and `mv -T` do not follow a link
# there, and a move within one disk is a rename, so root never writes through a path of that user's.
# What is left gives that user nothing new: it can make the step fail, or change the package once it is in
# place, but the owner of site-packages decides what code the API runs anyway.
in_site() {  # $1 site-packages, $2 commands for root to run in it
  asowner "cd -P '$1' && [ \"\$(pwd -P)\" = '$1' ] && [ \"\$(stat -c %d .)\" = \"\$(stat -c %d $SIDE)\" ] || exit 1; $2"
}
move_from_side() {  # $1 site-packages, $2 names; then removes the side folder
  in_site "$1" "for n in $2; do mv -T \"$SIDE/\$n\" \"./\$n\" || exit 1; done; rm -rf $SIDE"
}
names_in() { cat "$@" | tr '\n' ' '; }  # plain names, one word each (gpu_package_room)
restore_package() {  # puts back the ONNX Runtime a backup holds; nothing to do when it was never replaced
  if [ "$INSTALL_KIND" = native ]; then restore_native_package "$1"; return; fi
  [ -f "$1/onnx/site" ] || return 0
  if [ ! -f "$1/onnx/COMPLETE" ]; then asowner "rm -rf $SIDE"; return 0; fi
  local site; site="$(cat "$1/onnx/site")"
  # The new files go first: a full disk then has room for the old ones.
  open_side && in_site "$site" "rm -rf $(names_in "$1/onnx/new" "$1/onnx/old")" \
    && put_package_files "$1" "$SIDE" && move_from_side "$site" "$(names_in "$1/onnx/old")"
}

# A plain program has one user who owns the API and its packages, so there is no root step. gpu_swap.py only
# renames: the old files stay in site-packages/.traffic-ai-onnx-<time>/old, and a restore gives back the same files.
gpu_swap() { inapp "$PY" -I -S -B "$KIT/gpu_swap.py" "$@"; }
PKG_NOT_EXACT=""  # set when the old package is back but is not what the record says
restore_native_package() {  # $1 backup. Safe to run again, and after a kill at any point
  if [ -f "$1/onnx/native.json" ]; then
    gpu_swap restore "$1/onnx/native.json"
    case $? in
      0) ;;
      2) PKG_NOT_EXACT="the old ONNX Runtime is back, but its files are not the same as before the update"; bad "$PKG_NOT_EXACT" ;;
      *) return 1 ;;
    esac
  elif [ -f "$1/onnx/side" ]; then gpu_swap discard "$(cat "$1/onnx/side")" || say "  [WARN] the unpacked GPU package could not be deleted; it is not used"
  fi
  return 0
}
trial_native_package() {  # $1 side folder. The API keeps running and nothing is replaced yet
  local log="$KIT/logs/gpu-trial-$TS.log" rc
  say "  trying the GPU package next to the running API ..."
  # shellcheck disable=SC2016  # $@ belongs to the inner shell
  as_the_api sh -c 'if command -v timeout >/dev/null; then exec timeout -k 15 "$@"; else shift; exec "$@"; fi' sh 300 \
    "$PY" -B "$KIT/gpu_trial.py" "$1/new" > "$log" 2>&1
  rc=$?
  [ "$rc" != 0 ] || { ok "GPU trial: $(tail -1 "$log")"; return 0; }
  tail -8 "$log" | sed 's/^/    /'
  GPU_PKG_FAIL="$(sed -n 's/^why=//p' "$log" | tail -1)"
  case "$rc" in
    3) GPU_BUSY=1; GPU_PKG_FAIL="the GPU is busy now ($GPU_PKG_FAIL). Run $ME apply again later to try it again" ;;
    124|137) GPU_PKG_FAIL="the test read on the GPU did not finish in 5 minutes" ;;
    *) GPU_PKG_FAIL="${GPU_PKG_FAIL:-the test read on the GPU ended with status $rc}" ;;
  esac
  return 1
}
swap_native_package() {  # $1 backup; replaces the API's ONNX Runtime with the kit's; sets GPU_PKG_FAIL
  local b="$1" side; side="$(gpu_fact site)/.traffic-ai-onnx-$TS"
  restore_native_package "$b"  # an earlier try that was cut off before it replaced anything
  ( umask 022; mkdir -p "$b/onnx" ) && printf '%s\n' "$side" > "$b/onnx/side" || { GPU_PKG_FAIL="could not write to $b"; return 1; }
  gpu_swap unpack "$KIT/wheels/$(wheel_conf PACKAGE)" "$side" || { GPU_PKG_FAIL="could not unpack the package next to the installed one"; return 1; }
  trial_native_package "$side" || return 1
  : > "$b/IN_PROGRESS"
  WROTE=1
  # shellcheck disable=SC2046  # entries are plain names, one word each (gpu_package_room)
  gpu_swap install "$b/onnx/native.json" "$side" "$(gpu_fact onnxruntime)" $(gpu_fact entries) \
    || { GPU_PKG_FAIL="could not put the new package in place"; return 1; }
  ok "the old ONNX Runtime ($(gpu_fact onnxruntime)) is kept in $side/old"
}

GPU_PKG_FAIL=""; GPU_BUSY=""
swap_package() {  # $1 backup; replaces the container's ONNX Runtime with the kit's; sets GPU_PKG_FAIL
  local b="$1" site new name; site="$(gpu_fact site)"
  new="onnxruntime $(cut -d- -f1-2 <<<"$(wheel_conf WHEEL)").dist-info"
  if [ ! -f "$b/onnx/COMPLETE" ]; then
    rm -rf "$b/onnx"; mkdir -p "$b/onnx" && printf '%s\n' "$site" > "$b/onnx/site" || { GPU_PKG_FAIL="could not write to $b"; return 1; }
  fi
  : > "$b/IN_PROGRESS"
  WROTE=1
  # The new files are tried in the side folder; the old package is untouched until the swap. They come
  # straight from the kit, whose checksums were checked, and are root's: the API's user only reads them.
  open_side || { GPU_PKG_FAIL="the container has no folder that only root can write"; return 1; }
  in_site "$site" true || { GPU_PKG_FAIL="the API's package folder is a link or on a disk of its own ($site)"; return 1; }
  gzip -dc "$KIT/wheels/$(wheel_conf PACKAGE)" | docker cp - "$CONTAINER_ID:$SIDE" && asowner "chmod 755 $SIDE" \
    || { GPU_PKG_FAIL="could not copy the package into the container"; return 1; }
  inapp env PYTHONDONTWRITEBYTECODE=1 "$PY" -c "
import sys
sys.path.insert(0, sys.argv[1])
import onnxruntime, fast_plate_ocr
assert onnxruntime.__file__.startswith(sys.argv[1]), onnxruntime.__file__
found = onnxruntime.get_available_providers()
assert 'CUDAExecutionProvider' in found, found" "$SIDE" 2>&1 | tail -3 | sed 's/^/    /'
  [ "${PIPESTATUS[0]}" = 0 ] || { GPU_PKG_FAIL="the new package does not import (above)"; return 1; }
  if [ ! -f "$b/onnx/COMPLETE" ]; then
    printf '%s\n' $new > "$b/onnx/new"
    : > "$b/onnx/old"
    for name in $(gpu_fact entries); do
      docker cp "$CONTAINER_ID:$site/$name" - > "$b/onnx/$name.tar" && printf '%s\n' "$name" >> "$b/onnx/old" \
        || { GPU_PKG_FAIL="could not back up the installed ONNX Runtime"; return 1; }
    done
    gpu_fact onnxruntime > "$b/onnx/version"
    : > "$b/onnx/COMPLETE"
    ok "backup of the installed ONNX Runtime ($(gpu_fact onnxruntime)): $b/onnx"
  fi
  # The files get the owner of what they replace once the folder is closed again, and each folder after
  # what is in it: until the last chown, no part of the tree root still has to walk is the API user's.
  asowner "chmod 700 $SIDE && cd $SIDE && [ -z \"\$(find . ! -type d ! -type f)\" ] \
    && o=\$(stat -c %u:%g '$site/onnxruntime' 2>/dev/null || stat -c %u:%g '$site') && find $new -depth -exec chown -h \$o {} +" \
    && in_site "$site" "rm -rf $(names_in "$b/onnx/new" "$b/onnx/old")" && move_from_side "$site" "$new" \
    || { GPU_PKG_FAIL="could not put the new package in place"; return 1; }
}
fpo_state() {  # where fast-plate-ocr ran in the last read: "fpo_device=... fpo_cpu_fallback=..."
  local body dev back; body="$(health)" || return 1
  dev="$(sed -n 's/.*"fpo_device": *"\{0,1\}\([a-z0-9:]*\).*/\1/p' <<<"$body")"
  back="$(sed -n 's/.*"fpo_cpu_fallback": *\([a-z]*\).*/\1/p' <<<"$body")"
  printf 'fpo_device=%s fpo_cpu_fallback=%s' "${dev:-unknown}" "${back:-unknown}"
}
fpo_report() {  # call it right after a plate read
  [ "$GPU_PKG" != none ] && [ -z "$NOT_TESTED" ] || return 0
  FPO_STATE="$(fpo_state)" || { FPO_STATE=""; say "  [WARN] /health did not say where fast-plate-ocr runs"; return 0; }
  case "$FPO_STATE" in
    fpo_device=cuda*) ok "fast-plate-ocr runs on the GPU: $FPO_STATE" ;;
    *=true) say "  [WARN] fast-plate-ocr runs on the CPU, slower, although the API uses the GPU: $FPO_STATE" ;;
    fpo_device=cpu*) say "  [NOTE] fast-plate-ocr runs on the CPU because the API is set to use the CPU: $FPO_STATE" ;;
    *) say "  [WARN] /health does not say where fast-plate-ocr runs: $FPO_STATE" ;;
  esac
}
test_result() {
  [ -z "$NOT_TESTED" ] || say ">>> NOT TESTED WITH AN IMAGE: the GPU stayed busy. $VERSION is installed and answers /health. When the GPU has room, run $ME apply again: it only repeats the test."
}
still_untested() {  # for a healthy API: names an update whose test never ran. After a rollback the version is another one
  [ -f "$UNTESTED" ] && [ -z "$(pending_backup)" ] && [ "$(inapp head -1 DEPLOYED_VERSION 2>/dev/null)" = "$VERSION" ] || return 0
  NOT_TESTED=1; test_result
}
gpu_result() {  # the one line for the operator: the plate reader got the GPU, or not and why
  local api="The API is running"; [ "$GPU_PKG" = none ] || health >/dev/null || api="But /health does not answer now"
  case "$GPU_PKG" in
    none) ;;
    skip) say ">>> GPU PACKAGE NOT INSTALLED: $GPU_PKG_WHY. $api; the plate reader uses the CPU as before." ;;
    *) case "$FPO_STATE" in
         fpo_device=cuda*fpo_cpu_fallback=false) say ">>> GPU PACKAGE INSTALLED: the plate reader runs on the GPU ($FPO_STATE)." ;;
         *) say ">>> GPU PACKAGE INSTALLED, BUT NOT SEEN ON THE GPU: the plate reader said ${FPO_STATE:-nothing}. $api." ;;
       esac ;;
  esac
}
earlier_kit() {  # the folder of another kit that a plain program still writes its log into, as its start command says
  [ "$INSTALL_KIND" = native ] || return 0
  local out folder; out="$(readlink "/proc/$APP_PID/fd/1" 2>/dev/null)"; folder="${out%/logs/api-native.log}"
  [ "$folder" = "$out" ] || [ "$folder" = "$KIT" ] || printf '%s' "$folder"
}
keep_note() {  # folders on the server that must stay
  local b folder; b="$(latest_backup)"; folder="$(earlier_kit)"
  say "    Do not delete, move or rename:"
  say "      $KIT   (the backup that a rollback needs)"
  [ ! -f "$b/onnx/native.json" ] || say "      $(cat "$b/onnx/side")   (the old ONNX Runtime, for a rollback)"
  [ -z "$folder" ] || say "      $folder   (an earlier kit: the API writes its log there, and it holds the backup of older code)"
}
try_package() {  # $1 backup; sets GPU_PKG_FAIL
  GPU_PKG_FAIL=""; GPU_BUSY=""
  if [ "$INSTALL_KIND" = native ]; then swap_native_package "$1" || return 1
  else swap_package "$1" || return 1; fi
  { restart_api "$1" && wait_healthy "$HEALTH_WAIT" new; } || { GPU_PKG_FAIL="the API did not become healthy with it"; return 1; }
  smoke; case $? in
    0) ;;
    3) GPU_BUSY=1; GPU_PKG_FAIL="the GPU is busy now, so the package could not be tested. Run $ME apply again later to try it again"; return 1 ;;
    *) GPU_PKG_FAIL="the test image was not read with it"; return 1 ;;
  esac
  local state; state="$(fpo_state)"
  case "$INSTALL_KIND $state" in
    docker*fpo_cpu_fallback=true)
      # shellcheck disable=SC2016  # $1 belongs to the inner shell
      inapp sh -c 'ldd "$1" | grep "not found"' sh "$(gpu_fact site)/onnxruntime/capi/libonnxruntime_providers_cuda.so" 2>/dev/null | sed 's/^/    missing for CUDA:/'
      GPU_PKG_FAIL="fast-plate-ocr stayed on the CPU with it, so it brings nothing"; return 1 ;;
    docker*|native\ fpo_device=cuda*fpo_cpu_fallback=false) ;;
    *) GPU_PKG_FAIL="fast-plate-ocr was not seen on the GPU with it (${state:-no answer from /health})"; return 1 ;;
  esac
}
package_replaced() { [ -f "$1/onnx/COMPLETE" ] || [ -f "$1/onnx/native.json" ]; }
gpu_package_step() {  # $1 backup of the code before the update. Fails only when the API could not be put back in order
  [ "$GPU_PKG" = install ] || return 0
  if [ -n "$NOT_TESTED" ]; then gpu_skip "the GPU is busy now. Run $ME apply again later to install it"; return 0; fi
  local b="$1" version; version="$(gpu_fact onnxruntime)"
  say "  installing the GPU package for fast-plate-ocr ($(wheel_conf WHEEL)) ..."
  if try_package "$b"; then
    rm -f "$GPU_FAILED"; ok "GPU package installed: ONNX Runtime with CUDA support"; return 0
  fi
  bad "GPU package: $GPU_PKG_FAIL"
  if package_replaced "$b"; then
    say "  putting the old ONNX Runtime back; the updated code stays"
    [ "$INSTALL_KIND" = native ] || container_running || put_package_files "$b" "$(cat "$b/onnx/site")" || return 1
    until_running && restore_package "$b" && restart_api "$b" && wait_healthy "$HEALTH_WAIT" new || return 1
    ok "the old ONNX Runtime (${version:-none}) is back and the API is healthy"
    # This code already read the image with this package. A read that fails now (a full card answers 503) must not undo it.
    smoke 0 || say "  [WARN] the test image was not read this time; run $ME apply again later to test it"
  else restore_package "$b" || return 1; fi
  [ -n "$PKG_NOT_EXACT" ] || rm -rf "$b/onnx"
  [ -n "$GPU_BUSY" ] || printf '%s\n' "$GPU_PKG_FAIL" > "$GPU_FAILED"
  gpu_skip "$GPU_PKG_FAIL${PKG_NOT_EXACT:+; $PKG_NOT_EXACT}"
}

settle() {  # what is in the API's folder now is final: the backup in $B is no longer half of an update
  if [ "$INSTALL_KIND" = native ]; then to_disk "$APPDIR"; fi
  rm -f "$B/IN_PROGRESS"
}

DISK_PROBLEM=""
backup_space() {  # sets DISK_PROBLEM when the kit's disk cannot hold a backup of the running code
  local need_kb free_kb
  need_kb=$(( $(code_kb) + 20480 )); DISK_PROBLEM=""
  free_kb="$(df -Pk "$KIT" 2>/dev/null | df_free)"
  case "$free_kb" in
    ''|*[!0-9]*) say "  [WARN] could not read the free disk space of $KIT; the backup needs about $(( need_kb / 1024 )) MB" ;;
    *) if [ "$free_kb" -ge "$need_kb" ]; then ok "disk space for the backup: $(( free_kb / 1024 )) MB free, needs about $(( need_kb / 1024 )) MB"
       else DISK_PROBLEM="not enough disk space for the backup: $(( free_kb / 1024 )) MB free in $KIT, needs about $(( need_kb / 1024 )) MB (main.py, utils/, tracking/ with its weights). Free some space or copy the kit to a bigger disk"
            bad "$DISK_PROBLEM"; fi ;;
  esac
}

AUTOREMOVE=false; REBOOT_OK=0; REBOOT_NOTE=""
reboot_report() {
  if [ "$INSTALL_KIND" = docker ]; then
    local pol; pol="$(docker inspect --type container -f '{{.HostConfig.RestartPolicy.Name}}' "$CONTAINER_ID")"
    AUTOREMOVE="$(docker inspect --type container -f '{{.HostConfig.AutoRemove}}' "$CONTAINER_ID")"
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

code_report() {
  CODE=""; CODE_KIND=""
  [ -f "$KIT/BASE" ] && [ -f "$KIT/known_code.txt" ] || return 0
  [ -f "$KIT/identify_commit.py" ] || die "kit is incomplete (identify_commit.py missing). Copy the whole folder again."
  local base_twin; read -r BASE_NAME base_twin < "$KIT/BASE"
  CODE="$(inapp_in "$PY" -c "$(cat "$KIT/identify_commit.py")" "$APPDIR" < "$KIT/known_code.txt" 2>/dev/null)" || CODE=""
  if [ -z "$CODE" ]; then CODE_KIND=unknown
    bad "running code: not $BASE_NAME and not any version in this repo's history (edited on the server?)"
  elif [ "$CODE" = "$BASE_NAME" ] || case " $base_twin " in *" $CODE "*) true ;; *) false ;; esac; then CODE_KIND=base
    if [ "$CODE" = "$BASE_NAME" ]; then ok "running code: $BASE_NAME, which this update starts from"
    else ok "running code: $CODE, the same code as $BASE_NAME, which this update starts from"; fi
  else CODE_KIND=known
    say "  [WARN] running code: $CODE, not $BASE_NAME (another version of this repo); the update replaces it as a whole"
  fi
}

kit_files() {  # "same" when the API's folder holds this kit's files, "differs: <file>" when not, nothing when that cannot be told
  inapp_in "$PY" -c "
import sys, tarfile
for m in (t := tarfile.open(fileobj=sys.stdin.buffer, mode='r|*')):
    if not m.isfile() or m.name.removeprefix('./') == 'runtime.env': continue
    try:
        with open(m.name, 'rb') as f: same = f.read() == t.extractfile(m).read()
    except OSError: same = False
    if not same: print('differs:', m.name.removeprefix('./')); break
else: print('same')" < "$KIT/code.tar" 2>/dev/null
}
installed_version() {  # sets running: what DEPLOYED_VERSION says, or nothing when the files are not the ones of this kit
  running="$(inapp head -1 DEPLOYED_VERSION 2>/dev/null || true)"
  [ "$running" = "$VERSION" ] || return 0
  local other
  other="$(kit_files | sed -n 's/^differs: //p')"
  [ -n "$other" ] || return 0
  running=""
  say "  [WARN] DEPLOYED_VERSION names this kit's version, but $other is not this kit's file. That version file is ignored"
}

ver_gt() { local a1="${1%%.*}" a2="${1#*.}" b1="${2%%.*}" b2="${2#*.}"; [ "$a1" -gt "$b1" ] || { [ "$a1" = "$b1" ] && [ "$a2" -gt "$b2" ]; }; }
cuda_report() {
  CUDA_PROBLEM=""
  [ "$INSTALL_KIND" = docker ] || return 0
  local img drv
  img="$(docker inspect --type container -f '{{range .Config.Env}}{{println .}}{{end}}' "$CONTAINER_ID" | sed -n 's/^CUDA_VERSION=\([0-9][0-9]*\.[0-9][0-9]*\).*/\1/p' | tail -1)"
  drv="$(nvidia-smi 2>/dev/null | sed -n 's/.*CUDA Version: *\([0-9][0-9]*\.[0-9][0-9]*\).*/\1/p' | head -1)"
  if [ -z "$img" ]; then say "  CUDA: the image names no CUDA_VERSION (a CPU image?)${drv:+; the driver supports up to $drv}"
  elif [ -z "$drv" ]; then say "  CUDA: image $img; nvidia-smi gave no driver CUDA version here"
  elif ver_gt "$img" "$drv"; then CUDA_PROBLEM="the image needs CUDA $img, the driver supports up to $drv"; bad "CUDA: $CUDA_PROBLEM"
  else ok "CUDA: image $img, driver supports up to $drv"; fi
}

BOOT_DIR="${HOME:-/nonexistent}/.traffic-ai-boot"
BOOT_MARK="# traffic-ai site kit autostart"
gpu_lock_report() {
  local host="/tmp/tts-gpu0.lock" lock src dst env inner ids
  if [ "$INSTALL_KIND" != docker ]; then
    gpu_lock_file
    if [ -n "$LOCK_PROBLEM" ]; then bad "$LOCK_PROBLEM"
    else say "  GPU lock: /tmp/tts-gpu<card>.lock on this host, shared with the other GPU services (audio-api, chi-ban)"; fi
    return 0
  fi
  # `--gpus device=N` shows host card N to the container as card 0.
  env="$(docker inspect --type container -f '{{range .Config.Env}}{{println .}}{{end}}' "$CONTAINER_ID")"
  inner="$(sed -n 's/^CUDA_VISIBLE_DEVICES=//p' <<<"$env" | tail -1)"; inner="${inner%%,*}"
  case "$inner" in ''|*[!0-9]*) inner=0 ;; esac
  ids="$(docker inspect --type container -f '{{range .HostConfig.DeviceRequests}}{{range .DeviceIDs}}{{.}} {{end}}{{end}}' "$CONTAINER_ID" 2>/dev/null)"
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
  done < <(docker inspect --type container -f '{{range .Mounts}}{{.Source}}|{{.Destination}}{{println}}{{end}}' "$CONTAINER_ID")
  say "  NOTE GPU lock: not shared with audio-api and chi-ban (inside the container, $lock is its own file)."
  say "       Each model load still checks free GPU memory first, but it can race another service's load."
  say "       To share it the next time the container is re-created (this kit never re-creates it):"
  say "         on the host, once: touch $host && chmod 666 $host"
  say "         docker run ... -v $host:$lock ..."
}

api_env() { { tr '\0' '\n' < "/proc/$APP_PID/environ"; } 2>/dev/null | sed -n "s/^$1=//p" | tail -1; }
LOCK_PROBLEM=""
gpu_lock_file() {  # sets LOCK_PROBLEM when a plain program cannot open the lock file of its card: each of its model loads would answer 503
  LOCK_PROBLEM=""
  [ "$INSTALL_KIND" = native ] && [ -n "$APP_PID" ] && nvidia-smi -L >/dev/null 2>&1 || return 0
  local card=0 lock visible; local -a cards
  case "$(api_env ALPR_DEVICE)" in ""|auto|cuda) ;; cuda:[0-9]) card="$(api_env ALPR_DEVICE)"; card="${card#cuda:}" ;; *) return 0 ;; esac
  lock="$(api_env GPU_LOCK_PATH)"
  if [ -z "$lock" ]; then
    visible="$(api_env CUDA_VISIBLE_DEVICES)"
    if [ -n "$visible" ]; then IFS=', ' read -r -a cards <<<"$visible"; card="${cards[card]:-}"
    elif { tr '\0' '\n' < "/proc/$APP_PID/environ"; } 2>/dev/null | grep -x 'CUDA_VISIBLE_DEVICES=' >/dev/null; then return 0; fi
    number "$card" || return 0  # a card named another way: the test read finds out
    lock="/tmp/tts-gpu$card.lock"
  fi
  [ -e "$lock" ] || [ -L "$lock" ] || return 0  # the API makes it
  [ -L "$lock" ] || [ ! -f "$lock" ] || [ ! -r "$lock" ] || return 0
  LOCK_PROBLEM="the GPU lock file $(printf %q "$lock") belongs to $(ls -ld "$lock" | awk '{ print $3 }') and the API cannot open it, so the new code could not load a model. Fix it with: $(lock_fix "$lock")"
}
lock_fix() {  # $1 a lock file on this host: the command that lets the API open it
  # In /tmp anyone can plant a link or a second hard link, also after this check, and chmod follows it. So only a plain
  # file gets the chmod, and its owner does it, not root: that reaches no file of anyone else.
  # The chmod keeps the lock of a service that holds it now; a move lets two load at once.
  case "$1" in [!/]*|*[!A-Za-z0-9._/-]*) ;; *)
    if [ ! -L "$1" ] && [ -f "$1" ] && [ "$(ls -ld "$1" | awk '{ print $2 }')" = 1 ]; then printf "sudo -u '#%s' chmod 666 %s" "$(ls -ldn "$1" | awk '{ print $3 }')" "$1"; return; fi ;;
  esac
  printf 'sudo mv -T %q %q' "$1" "$1.old"
}

running_process_names() {
  ps -e -o comm= 2>/dev/null && return 0
  cat /proc/[0-9]*/comm 2>/dev/null
  return 0
}
cron_ready() {
  command -v crontab >/dev/null || { PROBLEM="there is no crontab command on this server"; return 1; }
  local name; for name in $(running_process_names); do case "$name" in cron|crond|cronie) return 0 ;; esac; done
  PROBLEM="crontab exists but no cron service is running, so an @reboot line would never run"; return 1
}
install_boot() {
  cron_ready || return 1
  case "$BOOT_DIR$APPDIR" in *[!A-Za-z0-9._/-]*) PROBLEM="the home or API folder path has characters a crontab line can't hold"; return 1 ;; esac
  ( umask 077; mkdir -p "$BOOT_DIR" ) && [ -O "$BOOT_DIR" ] || { PROBLEM="could not create $BOOT_DIR"; return 1; }
  ( umask 077; save_launch "$BOOT_DIR" ) || { PROBLEM="could not record how the API is started"; return 1; }
  case "$(cat "$BOOT_DIR/launch.out")" in "$KIT"/*) printf '%s' "$BOOT_DIR/api.log" > "$BOOT_DIR/launch.out" ;; esac
  printf '%s' "$APPDIR" > "$BOOT_DIR/appdir"; printf '%s' "$PORT" > "$BOOT_DIR/port"
  cat > "$BOOT_DIR/start.sh" <<'SH'
#!/usr/bin/env bash
# Written by the traffic-ai site kit: at boot, start the API the way it was running.
D="$(cd "$(dirname "$0")" && pwd)"; A="$(cat "$D/appdir")"; P="$(cat "$D/port")"
i=0; while [ ! -f "$A/main.py" ] && [ $i -lt 120 ]; do sleep 5; i=$((i+1)); done
hex="$(printf '%04X' "$P")"
busy() { local f l s; for f in /proc/net/tcp /proc/net/tcp6; do [ -r "$f" ] || continue
  while read -r _ l _ s _; do [ "$s" = 0A ] && [ "${l##*:}" = "$hex" ] && return 0; done < "$f"; done; return 1; }
busy && exit 0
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
  WROTE=1
  { grep -vF "$BOOT_MARK" <<<"$t" | grep -v '^$' || true; printf '%s\n' "$line"; } | crontab - 2>/dev/null || { PROBLEM="crontab refused the new line"; return 1; }
  grep -qF "$BOOT_MARK $APPDIR" <<<"$(crontab -l 2>/dev/null)" || { PROBLEM="the @reboot line did not stick in crontab"; return 1; }
}

# The start at boot that the operator picked, until it is set up. The update runs on when the SSH session drops, but
# a service needs sudo and so a terminal: without this file nobody would know that the step is missing.
BOOT_WANTED="$KIT/boot-wanted"
boot_step() {  # in the background part, after a good update
  [ "$INSTALL_KIND" = native ] && [ -n "${BOOT_HOW:-}" ] || return 0
  printf '%s\n' "$BOOT_HOW" > "$BOOT_WANTED"
  [ "$BOOT_HOW" = cron ] || return 0
  if install_boot; then rm -f "$BOOT_WANTED"; boot_cron_done; else say "  [WARN] the start at boot could not be set up: $PROBLEM"; fi
}
boot_cron_done() { ok "the API will start again after a reboot (@reboot line in this user's crontab, launcher in $BOOT_DIR)"; }
boot_missing() {  # says what is left to do. Never a reason to stop
  [ -z "$(pending_backup)" ] || return 0  # the update comes first
  local how; how="$(head -1 "$BOOT_WANTED" 2>/dev/null)"
  case "$how" in systemd|cron|enable) ;; *) return 0 ;; esac
  say ">>> START AT BOOT IS NOT SET UP YET: after a reboot the API stays down. ${1:-Set it up with}: BOOT_HOW=$how $ME boot"
}

SVC="traffic-ai-api.service"; UNITF="${SITE_UNIT_FILE:-/etc/systemd/system/$SVC}"
SUDO="sudo"; [ "$(id -u)" = 0 ] && SUDO=""
systemd_ready() {
  [ "$(cat /proc/1/comm 2>/dev/null)" = systemd ] || { PROBLEM="this server does not run systemd"; return 1; }
  command -v systemctl >/dev/null || { PROBLEM="there is no systemctl command"; return 1; }
  [ -z "$SUDO" ] || command -v sudo >/dev/null || { PROBLEM="there is no sudo command, and installing a service needs root"; return 1; }
  if [ -e "$UNITF" ] && ! grep -q "traffic-ai site kit" "$UNITF" 2>/dev/null; then PROBLEM="$UNITF already exists and was not written by this kit"; return 1; fi
}
install_systemd() {
  systemd_ready || return 1
  case "$BOOT_DIR$APPDIR" in *[!A-Za-z0-9._/-]*) PROBLEM="the home or API folder path has unusual characters"; return 1 ;; esac
  ( umask 077; mkdir -p "$BOOT_DIR" ) && [ -O "$BOOT_DIR" ] || { PROBLEM="could not create $BOOT_DIR"; return 1; }
  ( umask 077; save_launch "$BOOT_DIR" ) || { PROBLEM="could not record how the API is started"; return 1; }
  case "$(cat "$BOOT_DIR/launch.out")" in "$KIT"/*) printf '%s' "$BOOT_DIR/api.log" > "$BOOT_DIR/launch.out" ;; esac
  spec_ok "$BOOT_DIR" || return 1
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
  $SUDO systemctl daemon-reload || { $SUDO rm -f "$UNITF"; PROBLEM="systemctl daemon-reload failed"; return 1; }
  local pid x i; pid="$(listen_pids | head -1)"
  if [ -n "$pid" ]; then
    WROTE=1
    trap '' HUP INT PIPE  # a dropped SSH session must not end this between the stop and the start
    for x in $(listen_pids); do kill -TERM "$x" 2>/dev/null; done
    i=0; while [ -d "/proc/$pid" ] && [ $i -lt 30 ]; do sleep 1; i=$((i+1)); done
    [ -d "/proc/$pid" ] && kill -KILL "$pid" 2>/dev/null
    i=0; while port_busy && [ $i -lt 15 ]; do sleep 1; i=$((i+1)); done
  fi
  if $SUDO systemctl enable --now "$SVC" >/dev/null 2>&1; then
    i=0; while ! port_busy && [ $i -lt 180 ]; do sleep 1; i=$((i+1)); done
    APP_PID="$(listen_pids | head -1)"
    if [ -n "$APP_PID" ] && grep -q "$SVC" "/proc/$APP_PID/cgroup" 2>/dev/null && wait_healthy "$HEALTH_WAIT"; then
      UNIT="$SVC"
      if command -v crontab >/dev/null && grep -qF "$BOOT_MARK" <<<"$(crontab -l 2>/dev/null)"; then
        grep -vF "$BOOT_MARK" <<<"$(crontab -l 2>/dev/null)" | crontab - 2>/dev/null
      fi
      say "  systemd runs it now: pid $APP_PID, service $SVC"
      return 0
    fi
  fi
  say "  the service did not come up healthy; putting the API back the way it ran before"
  $SUDO systemctl disable --now "$SVC" >/dev/null 2>&1; $SUDO rm -f "$UNITF"; $SUDO systemctl daemon-reload
  UNIT=""
  restart_native "$BOOT_DIR" && wait_healthy "$HEALTH_WAIT" \
    || changed "the systemd service did not come up healthy (see: journalctl -u $SVC), and the API did not come back the old way either. Start it with: $ME start"
  PROBLEM="the systemd service did not come up healthy (see: journalctl -u $SVC); the API runs as before"; return 1
}

case "$MODE" in plan|check|status|probe|boot) [ -n "${SITE_DETACHED:-}" ] || wait_if_running ;; esac  # detached, this run holds the lock itself

if [ "$MODE" = plan ] || [ "$MODE" = check ]; then
  say ""; say "== What I found"
  if ! detect_install_kind; then
    [ -n "$PROBLEM" ] || PROBLEM="the API was not found on port $PORT: not a Docker container, not a program on this host"
    survey
    way_out
    say ""; say ">>> NO SAFE OPTION. Nothing was changed."
    say "    Why: $PROBLEM"
    case "$PROBLEM" in *"Re-run"*) ;; *"was not found on port"*) say "    If you know the API's folder: APPDIR=<folder> $ME start"
       say "    Otherwise bring back this log ($LOG) and ask Claude what to do." ;; *) say "    Bring back this log ($LOG) and ask Claude what to do." ;; esac
    exit 1
  fi
  if [ "$INSTALL_KIND" = docker ]; then ok "the API runs in Docker container $CONTAINER_NAME (image $(docker inspect --type container -f '{{.Config.Image}}' "$CONTAINER_ID"), code in $APPDIR)"
  else ok "the API runs as a plain program on this host: pid $APP_PID, folder $APPDIR, user $(id -nu "$APP_UID" 2>/dev/null || echo "$APP_UID")${UNIT:+, systemd service $UNIT}"
       say "    command: $(tr '\0' ' ' < "/proc/$APP_PID/cmdline" | redact)"; fi
  say "  API python: $PY"
  kit_ok=1; verify_kit && ok "kit files intact (checksums match, checked on $KIT_OK_HOW)" || { kit_ok=0; bad "$PROBLEM"; }
  installed_version
  say "  running version: ${running:-not installed by this kit before}"
  [ "$running" = "$VERSION" ] || code_report
  healthy=0; if body="$(answers_health)"; then healthy=1; ok "API answers /health"; else bad "API does not answer /health now: $body"; fi
  say "  GPUs:"; (nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv,noheader 2>/dev/null || say "    nvidia-smi not available") | sed 's/^/    /'
  if [ "$INSTALL_KIND" = docker ]; then
    say "  Container GPU access: $(docker inspect --type container -f '{{json .HostConfig.DeviceRequests}}' "$CONTAINER_ID")"
    say "  Container env (no secrets printed):"
    docker inspect --type container -f '{{range .Config.Env}}{{println .}}{{end}}' "$CONTAINER_ID" | awk -F= '
      $1 ~ /^(ALPR_DEVICE|CUDA_VISIBLE_DEVICES|VEHICLE_WEIGHT|PLATE_WEIGHT|PORT|HOST|TRACKER|GPU_WORKER_TIMEOUT_SECONDS|MODEL_IDLE_UNLOAD_S|MODEL_IDLE_WORKER|MODEL_PRELOAD|MODEL_BEAT_FILE)$/ { v = substr($0, length($1) + 2); if (v ~ /:\/\/|@/) print "    " $1 "=*** (a URL; not shown)"; else print "    " $0; next }
      $1 ~ /^MODEL_/ { print "    " $1 "=*** (value not shown)" }'
  fi
  gpu_package_report
  say "  Disk free for backups: $(df -h "$KIT" 2>/dev/null | tail -1)"
  backup_space
  earlier="$(earlier_kit)"
  [ -z "$earlier" ] || say "  [NOTE] Do not delete, move or rename $earlier: the API writes its log there, and it holds the backup of older code"
  reboot_report
  [ "$REBOOT_OK" = 1 ] || boot_missing
  gpu_lock_report
  cuda_report
  last_backup="$(latest_backup)"
  pending="$(pending_backup)"
  [ "$healthy" = 0 ] || [ "$running" != "$VERSION" ] || still_untested

  option_texts=(); option_actions=(); REC=0; WHY=""
  add_option() { option_texts+=("$1"); option_actions+=("$2"); }
  boot_opts() {
    local any=1
    if [ -n "$UNIT" ]; then add_option "$1enable its systemd service $UNIT at boot (sudo systemctl enable)" "${2}enable"; return 0; fi
    systemd_ready && { add_option "$1run it as a systemd service: starts after a reboot and restarts after a crash (asks for your sudo password)" "${2}systemd"; any=0; }
    cron_ready && { add_option "$1start it after a reboot with a crontab @reboot line (no sudo; does not restart it after a crash)" "${2}cron"; any=0; }
    return $any
  }
  upd="Update to ${VERSION%% *}: back up the running code, install, test with an image, undo by itself on failure"
  add_gpu="Install the GPU package for fast-plate-ocr (this version is already running without it)"
  [ "$GPU_PKG" = install ] && upd="$upd; then install the GPU package for fast-plate-ocr"
  if [ -f "$GPU_FAILED" ]; then say "  [NOTE] GPU package: the last try was undone, because $(head -1 "$GPU_FAILED")"; fi
  if [ "$kit_ok" = 0 ]; then
    WHY="$PROBLEM"
  elif [ -n "$LOCK_PROBLEM" ]; then
    WHY="$LOCK_PROBLEM"
  elif [ "$running" = "$VERSION" ] && [ -z "$pending" ] && [ "$healthy" = 0 ]; then
    add_option "Restart the API as it runs now" "start RESTART=1"; REC=1
    WHY="this version is installed, but the API does not answer /health"
    [ -n "$last_backup" ] && add_option "Roll back to the code from before the last update ($last_backup)" "rollback"
  elif [ "$running" = "$VERSION" ] && [ -z "$pending" ]; then
    if [ "$GPU_PKG" = install ] && [ "$healthy" = 1 ] && [ ! -f "$GPU_FAILED" ]; then
      add_option "$add_gpu" "apply"; REC=1
      WHY="the code is up to date, and fast-plate-ocr runs on the CPU for lack of this package"
      add_option "Do nothing: this version is already running" "none"
    elif [ "$INSTALL_KIND" = native ] && [ "$REBOOT_OK" = 0 ] && boot_opts "No update; " "boot BOOT_HOW="; then
      REC=1
      WHY="this version is already running, but nothing starts the API after a reboot"
      add_option "Do nothing: this version is already running" "none"
    else
      add_option "Do nothing: this version is already running" "none"; REC=1; WHY="the kit's version is already installed"
      [ "$GPU_PKG" = install ] && [ "$healthy" = 1 ] && add_option "$add_gpu. The last try was undone" "apply"
    fi
    [ -n "$last_backup" ] && add_option "Roll back to the code from before the last update ($last_backup)" "rollback"
  elif [ -n "$DISK_PROBLEM" ]; then
    WHY="$DISK_PROBLEM"
  elif [ -n "$pending" ] && cut_off_in_rollback "$pending"; then
    add_option "Finish the interrupted rollback: put back the code it saved" "rollback"; REC=1
    WHY="an earlier rollback was cut off midway ($pending)"
  elif [ -n "$pending" ]; then
    add_option "Finish the interrupted update: put back the code it saved, then update again" "apply"; REC=1
    WHY="an earlier update was cut off midway ($pending); this repairs it first"
  elif [ "$CODE_KIND" = unknown ]; then
    WHY="the running code is not $BASE_NAME or any version in this repo's history, so this update was not made for it"
  elif [ -n "$FPO_PROBLEM" ]; then
    WHY="$FPO_PROBLEM"
  elif [ -n "$CUDA_PROBLEM" ]; then
    WHY="$CUDA_PROBLEM"
  elif [ "$healthy" = 0 ]; then
    add_option "Restart the API as it runs now, without the update" "start RESTART=1"; REC=1
    [ -n "$last_backup" ] && add_option "Roll back to the code from before the last update ($last_backup)" "rollback"
    add_option "$upd (not recommended: the API is already unhealthy, so a failed test can't tell why)" "apply FORCE_UNHEALTHY=1"
    WHY="the API does not answer /health right now. Once it does, run $ME again for the update"
  elif [ "$INSTALL_KIND" = docker ] && [ "$AUTOREMOVE" = true ]; then
    add_option "$upd (lasts only until the container stops: it was started with --rm)" "apply ALLOW_RM=1"
    WHY="the container is deleted when it stops, so any update is temporary; it needs re-creating without --rm"
  elif [ "$INSTALL_KIND" = native ] && [ "$REBOOT_OK" = 0 ] && boot_opts "$upd, and " "apply BOOT_HOW="; then
    add_option "$upd only (after a reboot it stays down until someone starts it)" "apply"
    REC=1; WHY="the update is safe, and today nothing starts the API after a reboot"
  elif [ "$INSTALL_KIND" = docker ] && [ "$REBOOT_OK" = 0 ]; then
    add_option "$upd, and make Docker start it again after a reboot (docker update --restart unless-stopped)" "apply SET_RESTART=1"
    add_option "$upd only (after a reboot it stays down unless something else starts it)" "apply"
    REC=1; WHY="the update is safe, and today a reboot would leave the API down ($REBOOT_NOTE)"
  else
    add_option "$upd" "apply"; REC=1
    if [ "$INSTALL_KIND" = docker ]; then WHY="the API is healthy and Docker brings it back after a reboot"
    else WHY="the API is healthy; its files are swapped in place and it is restarted with the same command, folder and user"; fi
    [ "$INSTALL_KIND" = native ] && [ "$REBOOT_OK" = 0 ] && WHY="$WHY. Note: nothing starts it after a reboot, and a boot start can't be added here ($PROBLEM); ask Claude"
  fi
  add_option "Do nothing now" "none"

  say ""; say "== Options"
  n=${#option_texts[@]}
  for ((i = 1; i <= n; i++)); do tag=""; [ "$i" = "$REC" ] && tag="   <- recommended"; say "  $i) ${option_texts[i-1]}$tag"; done
  say ""
  if [ "$REC" = 0 ]; then
    say ">>> NO OPTION I CAN RECOMMEND. Why: $WHY"
    case "$WHY" in *" Copy "*|*" Fix it with: "*) say "    Nothing was changed. Do that, then run it again." ;;
      *) say "    Best: pick the last option (do nothing), bring back this log ($LOG) and ask Claude." ;; esac
  else
    say ">>> RECOMMENDED: $REC, because $WHY."
  fi
  if [ "$MODE" = check ]; then
    [ "$REC" != 0 ] || exit 1
    [ "$healthy" = 1 ] || [ -n "$pending" ] || { say ">>> THE API DOES NOT ANSWER. To do it: $ME   (then pick $REC)"; exit 1; }
    say ">>> READY. To do it: $ME   (then pick $REC)"; exit 0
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
  act="${option_actions[pick-1]}"
  say "  you picked $pick: ${option_texts[pick-1]}"
  [ "$REC" != 0 ] && [ "$pick" != "$REC" ] && say "  (not the recommended one)"
  [ "$act" = none ] && { say ">>> Nothing changed."; exit 0; }
  set -- $act
  sub="$1"; shift
  tgt=(); [ "$INSTALL_KIND" = docker ] && tgt=(CONTAINER="$CONTAINER_NAME")
  bh=""; for a in "$@"; do case "$a" in BOOT_HOW=*) bh="${a#BOOT_HOW=}" ;; esac; done
  if [ "$sub" = apply ] && [ -n "$bh" ]; then
    env ${tgt[@]+"${tgt[@]}"} PORT="$PORT" BOOT_HOW="$bh" bash "$0" apply || exit $?
    [ -f "$BOOT_WANTED" ] || exit 0
    exec env BOOT_HOW="$bh" PORT="$PORT" bash "$0" boot
  fi
  exec env ${tgt[@]+"${tgt[@]}"} "$@" PORT="$PORT" bash "$0" "$sub"
fi

if [ "$MODE" = start ]; then
  start_api
  say "    Go on with: $ME"
  exit 0
fi

if [ "$MODE" = status ]; then
  need_api
  inapp sh -c "cat DEPLOYED_VERSION 2>/dev/null || echo 'deployed version: unknown (not installed by this kit)'"
  boot_missing
  result=0; p="$(pending_backup)"
  if body="$(answers_health)"; then ok "health: $body"; still_untested; else bad "health: $body"; [ -n "$p" ] || no_answer_help; result=1; fi
  [ -z "$p" ] || { say ">>> NOT FINISHED, whatever /health says:"; cut_off "$p"; result=1; }
  exit "$result"
fi

if [ "$MODE" = probe ]; then
  need_api
  inapp test -f scripts/gpu_residency_probe.py || die "probe not installed; run the update first"
  mkdir -p "$KIT/reports"; out="probe-$TS.json"
  result=0
  probe_cmd=("$PY" scripts/gpu_residency_probe.py --api-port "$INNER_PORT" --out "/tmp/$out")
  if [ "$INSTALL_KIND" = docker ]; then
    # A container often hides its GPU PIDs, so its GPU memory is read here: host nvidia-smi
    # rows whose PID belongs to the container (the host PIDs from docker top).
    gpu_log="$KIT/reports/probe-$TS.gpu.txt"; : > "$gpu_log"
    inapp sh -c 'if command -v timeout >/dev/null; then exec timeout "$@"; else shift; exec "$@"; fi' sh 900 "${probe_cmd[@]}" --gpu-from-host &
    probe_pid=$!
    peak=0
    while kill -0 "$probe_pid" 2>/dev/null; do
      mib="$(container_gpu_mib)" || mib=""
      printf '%s %s\n' "$(date +%s)" "${mib:-?}" >> "$gpu_log"
      case "$mib" in ''|*[!0-9]*) ;; *) [ "$mib" -gt "$peak" ] && peak="$mib" ;; esac
      sleep 2
    done
    wait "$probe_pid" || { bad "probe reported failures (see above)"; result=1; }
    sleep 5
    idle_mib="$(container_gpu_mib)" || idle_mib=""
    printf '%s %s idle\n' "$(date +%s)" "${idle_mib:-?}" >> "$gpu_log"
    if [ -z "$idle_mib" ]; then bad "host nvidia-smi gave no GPU process list; GPU memory of $CONTAINER_NAME not measured"; result=1
    elif [ "$peak" -le 0 ]; then bad "no GPU memory seen for $CONTAINER_NAME while busy (is it on the GPU? ALPR_DEVICE)"; result=1
    elif [ "$idle_mib" -ne 0 ]; then bad "GPU memory of $CONTAINER_NAME: peak $peak MiB while busy, still $idle_mib MiB when idle (must be 0)"; result=1
    else ok "GPU memory of $CONTAINER_NAME: peak $peak MiB while busy, 0 MiB when idle"; fi
    ok "GPU timeline: $gpu_log"
  else
    inapp sh -c 'if command -v timeout >/dev/null; then exec timeout "$@"; else shift; exec "$@"; fi' sh 900 "${probe_cmd[@]}" || { bad "probe reported failures (see above)"; result=1; }
  fi
  get_file "/tmp/$out" "$KIT/reports/$out" && ok "report: $KIT/reports/$out  (bring this file back)"
  asowner "rm -f '/tmp/$out'"
  if [ "$INSTALL_KIND" = docker ]; then say "  processes in container $CONTAINER_NAME (docker top, host PID and name only):"; docker top "$CONTAINER_ID" -eo pid,comm 2>&1 | sed 's/^/    /'; fi
  say "  GPU processes on the host (nvidia-smi):"
  (nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name,used_memory --format=csv,noheader 2>/dev/null || say "nvidia-smi not available") | sed 's/^/    /'
  exit "$result"
fi

boot_failed() {  # the update, if there was one, is finished and good: this must not read as if it were not
  local why="$1" body
  say ""; say ">>> START AT BOOT IS NOT SET UP: $why"
  if body="$(answers_health)"; then say "    Only that is missing. The API runs and answers /health, and an update that ended with DONE is fine: no rollback."
  else say "    The API does not answer /health now: $body"; no_answer_help; fi
  [ "${BOOT_HOW:-cron}" = cron ] || say "    Try again: BOOT_HOW=$BOOT_HOW $ME boot"
  [ -n "$UNIT" ] || ! cron_ready || say "    ${2:-Without sudo}: BOOT_HOW=cron $ME boot"
  exit 1
}
if [ "$MODE" = boot ]; then
  need_api
  [ "$INSTALL_KIND" = native ] || die "start-at-boot is for an API that runs as a plain program; for Docker, the update option sets the restart policy"
  stop_if_cut_off
  case "${BOOT_HOW:-cron}" in
    cron)
      install_boot || boot_failed "$PROBLEM" "Try again"
      boot_cron_done
      crontab -l | grep -F "$BOOT_MARK" | redact | sed 's/^/    /' ;;
    systemd)
      install_systemd || boot_failed "$PROBLEM"
      ok "the API now runs as the systemd service $SVC: it starts after a reboot and restarts after a crash" ;;
    enable)
      [ -n "$UNIT" ] || die "the API is not a systemd service"
      $SUDO systemctl enable "$UNIT" || boot_failed "sudo systemctl enable $UNIT failed"
      ok "systemd will start $UNIT after a reboot" ;;
    *) die "BOOT_HOW must be systemd, cron or enable" ;;
  esac
  rm -f "$BOOT_WANTED"
  exit 0
fi

if [ "$MODE" = rollback ]; then
  need_api
  B="$(latest_backup)"
  for M in "$KIT"/backups/*/IN_PROGRESS; do [ -f "$M" ] && B="${M%/IN_PROGRESS}"; done
  [ -n "$B" ] && [ -f "$B/code/main.py" ] || die "no backup found in $KIT/backups$(other_copies)"
  [ "$(cat "$B/container")" = "$INSTALL_OWNER" ] || die "backup $B is for $(cat "$B/container"), not $INSTALL_OWNER"
  if [ -f "$B/container_id" ] && [ "$(cat "$B/container_id")" != "$INSTALL_OWNER_ID" ]; then die "$CONTAINER_NAME was re-created after backup $B was taken; restoring it would put stale code into the new container"; fi
  say "  restoring $B: $(code_in "$B")"
  printf 'rollback\n' > "$B/IN_PROGRESS"; to_disk "$B"
  restore_backup "$B" || changed "could not copy the whole backup back; run: $ME rollback again"
  if wait_healthy "$HEALTH_WAIT"; then settle
    if [ "$(head -1 "$B/code/DEPLOYED_VERSION" 2>/dev/null)" = "$VERSION" ]; then ok "the API is healthy, still with this kit's code ($VERSION): this kit folder holds no older code"
    else ok "old code is back and healthy: $(code_in "$B")"; fi
    [ -z "$PKG_NOT_EXACT" ] || changed "the old code is back and the API is running, but $PKG_NOT_EXACT"
    keep_note; exit 0
  fi
  changed "the backup is restored, but /health does not answer. Look at: ${CONTAINER_ID:+docker logs --tail 100 $CONTAINER_NAME}${APP_PID:+the API output in $(cat "$B/launch.out" 2>/dev/null)}"
fi

need_api
ok "API: ${CONTAINER_NAME:-pid $APP_PID} (code in $APPDIR, python $PY)"
verify_kit || die "$PROBLEM"
ok "kit files intact (checksums match, checked on $KIT_OK_HOW)"
gpu_lock_file; [ -z "$LOCK_PROBLEM" ] || die "$LOCK_PROBLEM"
for M in "$KIT"/backups/*/IN_PROGRESS; do  # finishing an interrupted update ends in a new backup: check the disk first
  [ -f "$M" ] && { backup_space; [ -z "$DISK_PROBLEM" ] || die "$DISK_PROBLEM"; break; }
done
for M in "$KIT"/backups/*/IN_PROGRESS; do
  [ -f "$M" ] || continue
  P="${M%/IN_PROGRESS}"
  owner="$(cat "$P/container" 2>/dev/null)"
  if [ "$INSTALL_KIND" = docker ] && [ "$owner" != "$INSTALL_OWNER" ] && case "$owner" in native:*) false ;; *) true ;; esac && ! docker inspect --type container "$owner" >/dev/null 2>&1; then
    say "  container '$owner' of the interrupted update ($P) no longer exists; its backup cannot be restored anywhere, skipping it"
    mv "$M" "$P/OBSOLETE_container_gone"; continue
  fi
  [ "$owner" = "$INSTALL_OWNER" ] || die "an interrupted update of container '$owner' is pending ($P). Finish it first: CONTAINER=$owner $ME apply"
  if [ -f "$P/container_id" ] && [ "$(cat "$P/container_id")" != "$INSTALL_OWNER_ID" ]; then
    say "  $CONTAINER_NAME was re-created since the interrupted update ($P); its backup no longer applies, skipping it"
    mv "$M" "$P/OBSOLETE_container_recreated"; continue
  fi
  say "  a previous apply was interrupted ($P); restoring the code it backed up first"
  restore_backup "$P" && wait_healthy "$HEALTH_WAIT" || changed "could not restore the interrupted update's backup; run: $ME rollback"
  B="$P"; settle; ok "old code restored and healthy"
done
installed_version
fail() {
  bad "$1"
  say "  >>> putting the old code back automatically"
  restore_backup "$B" && wait_healthy "$HEALTH_WAIT" && { settle; say ">>> ROLLED BACK: the old version is running again. Bring back $LOG"; exit 1; }
  say ">>> ROLLBACK DID NOT COME BACK HEALTHY. Run: $ME rollback ; then bring back this log and ask Claude"; exit 1
}
backup_failed() { rm -rf "$B"; die "$1"; }
make_backup() {  # $1 an earlier backup whose code is the one to go back to; without it, the running code
  local what="running code"
  # c09 has umask 002, and spec_ok refuses a start record that the group can write.
  B="$KIT/backups/$TS"; ( umask 022; mkdir -p "$B/code" ) || die "could not create $B"
  printf '%s' "$INSTALL_OWNER" > "$B/container"
  printf '%s' "$INSTALL_OWNER_ID" > "$B/container_id"
  ( umask 077; save_launch "$B" ) || backup_failed "could not record how the API was started"
  [ "$INSTALL_KIND" != native ] || spec_ok "$B" || backup_failed "$PROBLEM"
  if [ -n "${1:-}" ]; then
    cp -a "$1/code/." "$B/code/" && cp "$1/from" "$B/from" || backup_failed "could not copy the code of $1 (disk full?)"
    [ ! -f "$1/no_runtime_env" ] || : > "$B/no_runtime_env"
    what="how the API runs now, with the earlier code ($(code_in "$1"))"
  else copy_running_code; fi
  [ -s "$B/code/main.py" ] || backup_failed "backup is empty"
  asowner 'stat -c "%u:%g %a" .' > "$B/app_mode" 2>/dev/null || true
  to_disk "$B"
  : > "$B/COMPLETE"
  : > "$B/IN_PROGRESS"
  to_disk "$B"
  ok "backup of $what: $B"
}
copy_running_code() {
  get_file "$APPDIR/main.py" "$B/code/main.py" && get_file "$APPDIR/utils" "$B/code/utils" \
    && { inapp test ! -d tracking || get_file "$APPDIR/tracking" "$B/code/tracking"; } \
    || backup_failed "could not back up the running code (disk full?)"
  if inapp test -f runtime.env; then get_file "$APPDIR/runtime.env" "$B/code/runtime.env" || backup_failed "could not back up runtime.env"
  else : > "$B/no_runtime_env"; fi
  if [ -n "$running" ]; then get_file "$APPDIR/DEPLOYED_VERSION" "$B/code/DEPLOYED_VERSION" || backup_failed "could not back up DEPLOYED_VERSION"; fi
  printf '%s\n' "$CODE" > "$B/from"
}
keep_backup() {  # sets B when this kit's code is in place already: the code to go back to is in the last backup. Fails without one for this API
  B="$(latest_backup)"
  [ -n "$B" ] && [ "$(cat "$B/container_id" 2>/dev/null)" = "$INSTALL_OWNER_ID" ] || return 1
  if [ "$GPU_PKG" = install ] && [ -f "$B/onnx/native.json" ]; then
    make_backup "$B"  # its record belongs to a package that something else has replaced since: it stays as it is
  elif [ "$INSTALL_KIND" = native ]; then refresh_launch "$B" || die "could not record how the API runs now"; fi
}
need_health() {  # nothing is DONE while the API does not answer
  local body; body="$(answers_health)" && return 0
  say ""; say ">>> NOT DONE: $VERSION is installed, but the API does not answer /health now: $body"
  no_answer_help; exit 1
}
gpu_package_report
if [ "$running" = "$VERSION" ]; then
  say ""
  if [ "$GPU_PKG" = install ] && answers_health >/dev/null; then
    say "  this version is already running; only the GPU package is missing"
    keep_backup || { make_backup; say "  (this kit folder holds no older code, so a rollback from it undoes only the GPU package)"; }
    gpu_package_step "$B" || fail "the API did not come back in order after the GPU package was undone"
    settle; fpo_report
  else
    say ">>> ALREADY INSTALLED: $VERSION is running. Nothing to do."
    need_health
    read_test_image || {
      say ""; say "    $VERSION runs and answers /health. Bring back this log: $LOG"
      say ">>> TEST FAILED: the test image was not read (reason above). To put the old code back: $ME rollback"; exit 1
    }
    fpo_report
  fi
  need_health
  carry_done; test_result; gpu_result; keep_note; exit 0
fi
code_report
[ "$CODE_KIND" = unknown ] && die "the running code is not $BASE_NAME or any version in this repo's history; this update was not made for it. Bring back this log and ask Claude"
[ -z "$FPO_PROBLEM" ] || die "$FPO_PROBLEM. Bring back this log and ask Claude"
cuda_report
[ -z "$CUDA_PROBLEM" ] || die "$CUDA_PROBLEM"
reboot_report >/dev/null
[ "$AUTOREMOVE" = true ] && [ -z "${ALLOW_RM:-}" ] && die "this container was started with --rm: Docker deletes it when it stops, so the update would not last. Re-create it without --rm (and with --restart unless-stopped) first."
if ! body="$(answers_health)"; then
  [ -n "${FORCE_UNHEALTHY:-}" ] || die "API is not healthy before the update; not touching it. /health: $body. To restart it as it runs now: RESTART=1 $ME start"
  say "  [WARN] API is not healthy before the update; going ahead because you chose to"
else ok "API healthy before update"; fi

backup_space; [ -z "$DISK_PROBLEM" ] || die "$DISK_PROBLEM"
if [ -z "$running" ] && [ "$(kit_files)" = same ] && keep_backup; then  # only DEPLOYED_VERSION is gone: a backup of this code would hide the old one
  : > "$B/IN_PROGRESS"; to_disk "$B"
  ok "this version's files are here already, only DEPLOYED_VERSION is not. The backup stays $B ($(code_in "$B"))"
else make_backup; fi

untouched() { asowner "rm -rf .site_new"; rm -f "$B/IN_PROGRESS"; die "$1"; }
unpack_new || untouched "could not unpack the new code next to the API"
if ! inapp env MODEL_PRELOAD=false sh -c 'if command -v timeout >/dev/null; then exec timeout "$@"; else shift; exec "$@"; fi' sh 300 "$PY" -c "import sys; d = sys.argv[1]; sys.path[:0] = [d + '/.site_new', d]; import main, utils.traffic_analysis; assert main.__file__.startswith(d + '/.site_new/'), main.__file__" "$APPDIR" > "$KIT/logs/import-$TS.log" 2>&1; then
  tail -20 "$KIT/logs/import-$TS.log"
  untouched "new code fails to import next to the API (missing package?). Running API untouched."
fi
ok "new code imports cleanly with the API's python"
if [ "$INSTALL_KIND" = native ]; then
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
WROTE=1
asowner "o=\$(stat -c %u:%g .) m=\$(stat -c %a .); cp -a .site_new/. ./ && chown \$o . && chmod \$m . && rm -rf .site_new" || fail "copying files into place failed"
fix_owner
restart_api "$B" || fail "restarting the API failed"
wait_healthy "$HEALTH_WAIT" new || fail "new version did not become healthy within 5 minutes"
ok "new version answers /health"
read_test_image || fail "test image through /predict/plates/auto failed"
printf '%s\n' "$VERSION" "installed $(date '+%F %T') from $KIT" > "$B/new_version"
if [ "$INSTALL_KIND" = docker ]; then docker cp "$B/new_version" "$CONTAINER_ID:$APPDIR/DEPLOYED_VERSION"; else cp "$B/new_version" "$APPDIR/DEPLOYED_VERSION"; fi \
  && fix_owner || fail "could not record the installed version"
gpu_package_step "$B" || fail "the API did not come back in order after the GPU package was undone"
settle
fpo_report
if [ -n "${SET_RESTART:-}" ] && [ "$INSTALL_KIND" = docker ]; then
  if docker update --restart unless-stopped "$CONTAINER_ID" >/dev/null; then ok "Docker will now start it again after a reboot (restart policy unless-stopped)"
  else bad "could not set the restart policy (the update itself is fine)"; fi
fi
boot_step
need_health
say ""
say ">>> DONE. Running: $VERSION"
carry_done
test_result
gpu_result
boot_missing "The window you started this from does it next. If that window is gone, run"
say "    Undo any time with: $ME rollback"
keep_note
