#!/usr/bin/env bash
# Runs ON the rehearsal box (rehearse.sh copies it there), or on this Mac. Rehearses a carry the way
# C09-SVR-AI-03 runs the API: a plain program that a person started by hand, no Docker in sight.
#
#   SERVER=systemd|plain bash rehearse_native.sh <work dir> <name> <base> <head> [cpu|cu12|cu13]
#
# <work dir> holds in/<name>/kit, base.tar (the code, weights and uv.lock of <base>) and models/.
# The "server" is one container: Ubuntu 24.04, real SSH logins (so umask 002 is the system's own) and no network.
# SERVER=systemd runs a real systemd in it as process 1; a restart of it is the reboot. That container needs SYS_ADMIN
# and no seccomp or AppArmor, so it runs only where Docker is a VM of a desktop, never on a server others use.
# SERVER=plain is an ordinary container with the SSH server as process 1; the steps that need systemd are UNTESTED.
# Every step ends with the API answering, or it is a FAIL. The first FAIL ends the round.
#
# cpu, the default, has the packages of the lock and no GPU, so the kit's test read on the GPU fails and must change
# nothing. cu12 and cu13 need --gpus and read plates on the GPU.
# FULL=1 adds the scenarios of rehearse_surprises.sh, which is then in <work dir> too.
# KEEP=1 keeps the image and the package cache for the next run. On a server the 9 GB of packages are in memory
# (a folder of our own in /dev/shm), because box 222 is short of disk.
set -uo pipefail

work="$1" name="$2" base="$3" head="$4" round="${5:-cpu}" server="${SERVER:-plain}"
case "$work" in /*) ;; *) echo "FAIL setup: the work dir must be absolute"; exit 1 ;; esac
case "$round" in cpu|cu12|cu13) ;; *) echo "FAIL setup: no such round: $round"; exit 1 ;; esac
img=carry-rehearse-native:os ctr=carry-rehearse-native vol=carry-rehearse-native-data
user=administrator
data=/mnt/data                                     # a disk of its own on AI-03, a volume here
app="$data/nblong-t04/AI-Traffic-Analysis"
site_packages="$app/.venv/lib/python3.12/site-packages"
picture="$data/nblong-t04/plate.jpg"
home="/home/$user"
kit="$home/$name/kit"
old="$home/traffic-ai-update-6ec8b18-to-18a96b6/kit"  # its log takes the API's output, as on AI-03
gate="ONNX Runtime: onnxruntime 1.27.0, onnxruntime-gpu 1.26.0; CUDA support: no"  # AI-03, 2026-12-30
# package.sh and rehearse.sh read this line: a kit is packed only when each of these passed.
steps="check install gpu-trial-fails cpu-paddle-on-a-gpu-server health probe-leaves-the-api-up rollback dropped-session rerun systemd-option reboot rollback-under-systemd"
[ "$round" = cpu ] || steps="${steps/gpu-trial-fails/gpu-package-installed}"
step=setup
finished=" "
began="$(date +%s)"
ram=""

cleanup() {
  docker rm -f "$ctr" "$ctr-setup" >/dev/null 2>&1
  if [ -n "$ram" ]; then  # its files belong to the container's users
    docker run --rm -v "$vol:$data" "$img" sh -c 'rm -rf "$1"/* "$1"/.uv-cache' _ "$data" >/dev/null 2>&1; docker volume rm "$vol" >/dev/null 2>&1; rmdir "$ram"
  fi
  [ -n "${KEEP:-}" ] || { docker volume rm "$vol" >/dev/null 2>&1; docker rmi "$img" >/dev/null 2>&1; }
  true
}
indent() { sed "s/^/  $1| /"; }
root() { docker exec -i "$ctr" "$@"; }
login() { docker exec -i "$ctr" ssh -q -o BatchMode=yes "$user@127.0.0.1" "$@" < /dev/null; }  # one SSH session
health() { root curl -sf -m 5 http://127.0.0.1:7862/health; }
wait_health() { local until=$(( $(date +%s) + $1 )); until health >/dev/null; do [ "$(date +%s)" -lt "$until" ] || return 1; sleep 2; done; }
reads_plate() {  # sets $plate. The base has no /predict/plates/auto yet: there, the annotated picture counts
  plate="$(root curl -s -m 300 -F files=@"$picture" http://127.0.0.1:7862/predict/plates/auto)"
  if [ "$plate" = '{"detail":"Not Found"}' ] && [ -z "$(version)" ]; then
    plate="$(root curl -s -m 300 -o /dev/null -w '%{http_code} %{content_type}' -F files=@"$picture" http://127.0.0.1:7862/predict/plates/batch)"
    [ "$plate" = "200 image/jpeg" ]; return
  fi
  grep -q 30A12345 <<<"$plate"
}
pid() { root pgrep -o -u "$user" -f 'python3 main.py'; }
newest() { root sh -c "ls -t $kit/logs/$1-*.log 2>/dev/null | head -1"; }
code_files() { root sh -c "cd $app && find main.py utils tracking runtime.env DEPLOYED_VERSION -type f ! -name '*.pyc' 2>/dev/null | sort | xargs sha256sum"; }
package_files() { root sh -c "cd $site_packages && find . -path './onnxruntime*' ! -name '*.pyc' ! -name __pycache__ -printf '%p %u:%g %m %l\n' | sort; find . -path './onnxruntime*' -type f ! -name '*.pyc' | sort | xargs sha256sum"; }
old_kit_files() { root sh -c "cd $old && find . -type f ! -name api-native.log | sort | xargs stat -c '%n %a %s %Y'"; }
version() { root head -1 "$app/DEPLOYED_VERSION" 2>/dev/null | cut -d' ' -f1; }

fail() {  # $1 reason; prints what the kit said last, then one line per step
  local why="$1" log said="" s
  log="$(newest apply 2>/dev/null)"; [ -n "$log" ] || log="$(newest '*' 2>/dev/null)"
  if [ "$step" != setup ] && [ -n "$log" ]; then
    echo "--- $log"; root tail -30 "$log" | indent kit
    said="$(root grep -hE 'can be changed by other users|\[FAIL\]|>>> STOPPED' "$log" | head -2 | sed 's/^ *//' | tr '\n' ' ')"
  fi
  echo "--- the API's own output, last lines"; root tail -5 "$old/logs/api-native.log" 2>/dev/null | indent api
  if [ "$step" != setup ] && ! wait_health 20; then why="$why; the API is down at the end"; fi
  echo "FAIL $step: $why${said:+ (the kit said: ${said% })}"
  for s in $steps; do
    case "$finished$step " in *" $s "*) ;; *) echo "UNTESTED $s: not reached, because $step failed" ;; esac
  done
  exit 1
}
passed() {  # the end of every step: the API must read a plate, whatever the step was about
  wait_health 60 || fail "the step is over and the API does not answer /health"
  reads_plate || fail "the API answers /health but did not read the test image: ${plate:0:300}"
  old_kit_files | cmp -s - "$work/old.before" || fail "the older kit's folder changed; it holds the only backup"
  finished="$finished$step "
  echo "PASS $step"; echo "  ($(( $(date +%s) - began )) s since the start)"
}
kit_run() { login "bash $kit/run.sh $*" > "$work/out.txt" 2>&1; local rc=$?; grep -v '^(runs in' "$work/out.txt" | tail -45 | indent "$step"; return $rc; }
said() { grep -qF -- "$1" "$work/out.txt"; }
apply_ok() { kit_run apply || fail "apply ended with an error"; said ">>> DONE: traffic-ai $base -> $head" || fail "no DONE line"; on_new; }
on_new() { [ "$(version)" = "$head" ] || fail "the running version is '$(version)', not $head"; }
same_code() {  # every file of the base is as it was; files that only the new version has may stay, except the two the kit adds
  code_files > "$work/code.now"
  [ -z "$(comm -23 <(sort "$work/code.before") <(sort "$work/code.now"))" ] && ! grep -qE ' (runtime.env|DEPLOYED_VERSION)$' "$work/code.now"
}
rollback_ok() {
  kit_run rollback || fail "rollback ended with an error"
  same_code || fail "rollback left other code than before the update"
  package_files | cmp -s - "$work/packages.before" || fail "rollback left another ONNX Runtime than before the update"
}

start_by_hand() { login "cd $app; setsid nohup .venv/bin/python3 main.py < /dev/null >> $old/logs/api-native.log 2>&1 &"; }
start_apply() { root touch /srv/mark; sleep 1; docker exec -d "$ctr" ssh -tt "$user@127.0.0.1" "${1:-bash $kit/run.sh apply}"; }  # in an SSH session of its own
drop_ssh() { root pkill -9 -f '^ssh -tt'; }
apply_reaches() {  # waits until the log of that apply says $1
  # shellcheck disable=SC2016  # $1 and $2 belong to the container's shell
  root bash -c '
    for _ in $(seq 1 3000); do
      log="$(find "$2/logs" -name "apply-*.log" -newer /srv/mark | head -1)"
      if [ -n "$log" ] && grep -q "$1" "$log"; then echo "  the apply is at: $(tail -1 "$log")"; exit 0; fi
      if [ -n "$log" ] && grep -q "^>>> " "$log"; then tail -15 "$log"; exit 1; fi  # it ended before that
      sleep 0.2
    done; exit 1' _ "$1" "$kit" || fail "the apply never got to: $1"
}
kill_apply() {  # kill -9 for the script and everything it started; the running API is in a session of its own
  # shellcheck disable=SC2016
  root bash -c 'for p in $(pgrep -f "$1/site.sh"); do s="$(ps -o sid= -p "$p" | tr -d " ")"; [ -z "$s" ] || [ "$s" = 0 ] || pkill -9 -s "$s"; done' _ "$kit"
  drop_ssh
}
apply_ends() { local i=0; while root pgrep -f "$kit/site.sh apply" >/dev/null; do i=$((i+1)); [ $i -lt 600 ] || fail "the apply still runs after 20 minutes"; sleep 2; done; }

# shellcheck disable=SC2016  # both scripts run in a container; $1 and the names in them belong there
os_script='
  export DEBIAN_FRONTEND=noninteractive
  apt-get update -qq
  apt-get install -y -qq --no-install-recommends systemd systemd-sysv dbus libpam-systemd openssh-server openssh-client sudo \
    cron curl ca-certificates procps python3 python3-venv libgl1 libglib2.0-0t64 libgomp1
  ! id ubuntu >/dev/null 2>&1 || userdel -r ubuntu 2>/dev/null
  useradd -m -u 1000 -s /bin/bash -G sudo "$1"
  echo "$1 ALL=(ALL) NOPASSWD:ALL" > /etc/sudoers.d/rehearsal
  install -d -m 700 /root/.ssh
  ssh-keygen -q -t ed25519 -N "" -f /root/.ssh/id_ed25519
  echo "StrictHostKeyChecking accept-new" > /root/.ssh/config
  install -d -m 700 -o "$1" -g "$1" "/home/$1/.ssh"
  install -m 600 -o "$1" -g "$1" /root/.ssh/id_ed25519.pub "/home/$1/.ssh/authorized_keys"
  systemctl enable ssh cron
  # On a Mac this image runs translated, and systemd-logind dies under these limits. No unit of the kit has them.
  mkdir /etc/systemd/system/service.d
  printf "[Service]\nMemoryDenyWriteExecute=no\nSystemCallFilter=\nSystemCallArchitectures=\n" > /etc/systemd/system/service.d/rehearsal.conf
  python3 -m venv /opt/setup
  /opt/setup/bin/pip install -q uv
  apt-get clean'
# As the API user: the code of <base>, its locked packages, then the two ONNX Runtimes over each other.
# Every file must have the hash the lock names (onnxruntime-gpu: the one of wheel-cp312-cu12.conf). Only the CUDA 12
# torch of round cu12 has none: the lock has no such build, so its version and PyTorch's own index have to do.
venv_script='
  umask 002; mkdir -p "$app"; cd "$app"; tar -xf /in/base.tar
  uv venv -q --python /usr/bin/python3 .venv
  uv export -q --frozen --no-dev --no-emit-project -o /tmp/lock.txt
  pick() { awk -v names="$1" -v want="$2" "/^[^ #]/ { hit = \$0 ~ names } hit == want" /tmp/lock.txt; }  # with their hashes
  pick "^onnxruntime==1.27.0" 1 > /tmp/onnx-cpu.txt
  echo "onnxruntime-gpu==1.26.0 --hash=sha256:3c01119ed4d9449d60367fa8ccffcd02bd3fe736754284e4b198d131f54edad6" > /tmp/onnx-gpu.txt
  if [ "$round" = cu12 ]; then
    pick "^(torch|torchvision|triton|nvidia-|cuda-)" 0 > /tmp/lock2.txt; mv /tmp/lock2.txt /tmp/lock.txt
    uv pip install -q torch==2.11.0 torchvision --torch-backend cu128
  fi
  uv pip install -q --require-hashes --no-deps -r /tmp/lock.txt
  uv pip install -q --require-hashes --no-deps -r /tmp/onnx-gpu.txt
  uv pip install -q --require-hashes --no-deps --reinstall-package onnxruntime -r /tmp/onnx-cpu.txt'

# ---- the server ----
! docker container inspect "$ctr" >/dev/null 2>&1 || { echo "FAIL setup: $ctr exists (an earlier run?)"; exit 1; }
daemon="$(docker info -f '{{.OperatingSystem}}' 2>/dev/null)"
case "$daemon" in OrbStack|"Docker Desktop") vm=1 ;; *) vm="" ;; esac
case "$server" in
  plain) ;;
  systemd) [ -n "$vm" ] || { echo "FAIL setup: systemd needs a container with SYS_ADMIN, and that is refused here: Docker runs on ${daemon:-an unknown system}, not in a desktop VM"; exit 1; } ;;
  *) echo "FAIL setup: no such SERVER: $server"; exit 1 ;;
esac
trap cleanup EXIT
gpus=()
case "$round" in cu12|cu13)
  driver="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -1)"
  need=525; [ "$round" = cu12 ] || need=580
  [ "${driver%%.*}" -ge "$need" ] 2>/dev/null || fail "round $round needs an NVIDIA driver $need or newer, this box has ${driver:-none}"
  gpus=(--gpus "${GPUS:-device=0}") ;;
esac
if [ -z "$vm" ]; then  # a server that others use: nothing big on its disk, and never the last free space
  [ "$(df -Pm /dev/shm | awk 'NR == 2 { print $4 }')" -ge 24000 ] || fail "under 24 GB free in /dev/shm"
  ! docker volume inspect "$vol" >/dev/null 2>&1 || fail "volume $vol exists (an earlier run with KEEP=1?): docker volume rm $vol"
  [ "$(df -Pm / | awk 'NR == 2 { print $4 }')" -ge 15000 ] || fail "under 15 GB free on /"
  ram="$(mktemp -d /dev/shm/carry-rehearse-native.XXXXXX)" || fail "no folder in /dev/shm"
fi
limits=(--cpus "${CPUS:-4}" --oom-score-adj 1000)
if ! docker image inspect "$img" >/dev/null 2>&1; then
  docker run --platform linux/amd64 --name "$ctr-setup" ubuntu:24.04 bash -ec "$os_script" _ "$user" > "$work/os.txt" 2>&1 || { tail -20 "$work/os.txt"; fail "the Ubuntu image was not made"; }
  docker commit "$ctr-setup" "$img" >/dev/null && docker rm "$ctr-setup" >/dev/null || fail "docker commit"
fi
volume=(); [ -z "$ram" ] || volume=(--driver local --opt type=none --opt o=bind --opt "device=$ram")
docker volume create ${volume[@]+"${volume[@]}"} "$vol" >/dev/null || fail "docker volume create"
docker run --rm --platform linux/amd64 --name "$ctr-setup" -v "$vol:$data" "$img" sh -ec 'cd "$1"; rm -rf nblong-t04; install -d -o "$2" -g "$2" nblong-t04 .uv-cache' _ "$data" "$user" || fail "the data disk"
docker run --rm --platform linux/amd64 --name "$ctr-setup" "${limits[@]}" -v "$vol:$data" -v "$work:/in:ro" -u "$user" -e HOME="$home" \
  -e round="$round" -e app="$app" -e UV_CACHE_DIR="$data/.uv-cache" -e UV_LINK_MODE=hardlink -e UV_NO_PROGRESS=1 -e PATH=/opt/setup/bin:/usr/bin:/bin \
  "$img" bash -ec "$venv_script" > "$work/venv.txt" 2>&1 || { tail -20 "$work/venv.txt"; fail "the environment of $base was not made"; }
if [ "$server" = systemd ]; then
  kind=(--cgroupns=private --tmpfs /run --tmpfs /run/lock --cap-add SYS_ADMIN --security-opt seccomp=unconfined --security-opt apparmor=unconfined --stop-signal SIGRTMIN+3)
  boot='mount -o remount,rw /sys/fs/cgroup; exec /lib/systemd/systemd'
else kind=(--init) boot='mkdir -p /run/sshd; exec /usr/sbin/sshd -D'; fi
docker run -d --platform linux/amd64 --name "$ctr" --hostname C09-SVR-AI-03 --network none "${limits[@]}" --memory "${MEMORY:-8g}" "${kind[@]}" \
  -v "$vol:$data" -v "$work/in:/srv/in:ro" -v "$work/models:/srv/models:ro" ${gpus[@]+"${gpus[@]}"} \
  "$img" sh -c "$boot" >/dev/null || fail "docker run"
i=0; until login true 2>/dev/null; do i=$((i+1)); [ $i -lt 60 ] || { docker logs "$ctr" 2>&1 | tail; fail "no SSH login after 60 tries"; }; sleep 1; done
[ "$(login umask)" = 0002 ] || fail "umask is $(login umask), AI-03 has 0002"
if [ "$server" = systemd ]; then
  [ "$(root cat /proc/1/comm)" = systemd ] || fail "process 1 is not systemd"
  login 'grep -q "user-1000.slice/session-" /proc/self/cgroup' || fail "an SSH login gets no session from systemd: $(login cat /proc/self/cgroup)"
fi
if root sh -c 'command -v docker'; then fail "the kit can see Docker"; fi
if root curl -s -m 5 https://pypi.org >/dev/null; then fail "there is a network"; fi
echo "setup: $(root sh -c '. /etc/os-release; echo $PRETTY_NAME'), $(root "$app/.venv/bin/python3" -V), user $user ($(login id -u)), umask $(login umask), round $round, server $server"

# The older kit's folder, as the visit of 2026-12-30 left it: the backup, and the log the API writes to.
login "mkdir -p $old/logs $old/backups/20261230-090732/code ~/.paddlex ~/.cache && cd $app && cp -a main.py utils tracking $old/backups/20261230-090732/code/ \
  && touch $old/backups/20261230-090732/COMPLETE && cp -r /srv/models/official_models ~/.paddlex/ && cp -r /srv/models/fast-plate-ocr ~/.cache/" || fail "the home folder"
old_kit_files > "$work/old.before"
# The fusion engines are private code that no step uses; the base only needs their names to start.
root sh -c "mkdir -p $site_packages/fusion_svc/adapters && cd $site_packages/fusion_svc && touch __init__.py adapters/__init__.py \
  && echo 'def fuse_eott(*a, **k): raise RuntimeError(\"rehearsal stand-in\")' > adapters/eott_adapter.py \
  && echo 'def fuse_mflpr2(*a, **k): raise RuntimeError(\"rehearsal stand-in\")' > adapters/mflpr2_adapter.py && chown -R $user:$user ."
docker exec -u "$user" "$ctr" "$app/.venv/bin/python3" -c '
import cv2, numpy as np
i = np.full((480, 640, 3), 128, np.uint8); cv2.rectangle(i, (250, 300), (390, 340), (255,) * 3, -1)
cv2.putText(i, "30A12345", (255, 330), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2); assert cv2.imwrite(__import__("sys").argv[1], i)' "$picture" || fail "the test image"
start_by_hand
wait_health 300 || fail "$base did not start by hand"
reads_plate || fail "$base does not read the test image: ${plate:0:300}"
root scp -q -r "/srv/in/$name" "$user@127.0.0.1:" || fail "the kit was not copied"
code_files > "$work/code.before"; package_files > "$work/packages.before"
echo "setup: $base runs, pid $(pid), output in $old/logs/api-native.log ($(( $(date +%s) - began )) s)"

# ---- the steps ----
step=check; before="$(pid)"
kit_run check
said "$gate" || fail "NOT TRUE TO THE SITE: AI-03 said '$gate', this server says '$(grep -o 'ONNX Runtime: .*' "$work/out.txt")'"
echo "GATE same as AI-03: $gate"
said "running code: $base" || said "the same code as $base" || fail "check did not recognize the code of $base"
said "the API runs as a plain program" || fail "check did not see a plain program"
said ">>> READY" || fail "check recommends nothing"
[ "$(pid)" = "$before" ] && code_files | cmp -s - "$work/code.before" || fail "check changed something"
passed

step=install; apply_ok; passed

if [ "$round" = cpu ]; then
  step=gpu-trial-fails  # the package fits, but there is no GPU: the kit must try it, say why not, and leave no trace
  said "two ONNX Runtime packages share one folder here" || fail "apply did not see the two ONNX Runtime packages in one folder"
  said ">>> GPU PACKAGE NOT INSTALLED: " || fail "apply did not say that the GPU package is not installed"
  grep -F ">>> GPU PACKAGE" "$work/out.txt"
  trial="$(root sh -c "ls -t $kit/logs/gpu-trial-*.log | head -1")"
  root grep -q "^why=" "$trial" || fail "no test read was tried on the GPU"
  package_files | cmp -s - "$work/packages.before" || fail "the refused package changed the installed ONNX Runtime"
  ! root sh -c "ls -d $site_packages/.traffic-ai-onnx-*" >/dev/null 2>&1 || fail "the refused package left its folder in site-packages"
else
  step=gpu-package-installed
  said ">>> GPU PACKAGE INSTALLED: " || fail "apply did not install the GPU package: $(grep -F ">>> GPU PACKAGE" "$work/out.txt")"
fi
passed

step=cpu-paddle-on-a-gpu-server
# On AI-03 torch sees a GPU, and the locked paddlepaddle is the CPU build. There is no card here, so torch is told to
# say yes; the packages, the model and the read are real. The kit of 620424e passed here and failed on box 222.
said_ocr="$(docker exec -u "$user" -w "$app" "$ctr" .venv/bin/python3 -c '
import sys, types, cv2, torch
torch.cuda.is_available = lambda: True
from utils.traffic_analysis import TrafficAnalysisService
service = TrafficAnalysisService(types.SimpleNamespace(vehicle_weight="", plate_weight="", device="cuda:0", ocr_engine="ppv6", preload=False))
print("PaddleOCR read", service.read_primary_ocr(cv2.imread(sys.argv[1])[290:350, 240:400]))' "$picture" 2>&1)"
grep -q "PaddleOCR read .*30A12345" <<<"$said_ocr" || fail "PaddleOCR does not read a plate where torch sees a GPU and Paddle is the CPU build: $(tail -1 <<<"$said_ocr" | cut -c1-300)"
grep -E "PaddleOCR (runs|read)" <<<"$said_ocr" | indent "$step"
passed

step=health
kit_run status || fail "status ended with an error"
now="$(health)"; echo "  /health: $now"
if [ "$round" != cpu ]; then
  grep -q '"fpo_device": *"cuda' <<<"$now" && grep -q '"fpo_cpu_fallback": *false' <<<"$now" || fail "fast-plate-ocr does not run on the GPU"
fi
passed

step=probe-leaves-the-api-up
kit_run probe; rc=$?
if [ "$round" = cpu ]; then echo "  what the probe measures needs a GPU, see UNTESTED"
else
  # nvidia-smi in a container does not see its own processes, so the kit's probe cannot pass here: measure from the box.
  sleep 90; pids=" $(docker top "$ctr" -eo pid | tr '\n' ' ') "
  mib="$(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits | awk -F', *' -v p="$pids" 'index(p, " " $1 " ") { s += $2 } END { print s + 0 }')"
  echo "  kit probe exit $rc; GPU memory of the API after 90 idle seconds, seen from the box: $mib MiB"
  [ "$mib" = 0 ] || fail "the API still holds $mib MiB when idle"
fi
passed

step=rollback; rollback_ok; passed

step=dropped-session
start_apply; apply_reaches "installing and restarting the API"; drop_ssh; echo "  the SSH session is cut"; apply_ends
kit_run status || fail "status after the dropped session ended with an error"
on_new; passed

step=rerun  # cut off for good after the backup; the API still runs its old code from memory
rollback_ok
start_apply; apply_reaches "backup of running code"; kill_apply
root sh -c "ls $kit/backups/*/IN_PROGRESS" >/dev/null || fail "the killed apply left no unfinished backup"
echo "  the apply is killed (kill -9)"
apply_ok; said "a previous apply was interrupted" || fail "apply did not finish the killed one first"
before="$(pid)"; again="ALREADY INSTALLED"
[ "$round" != cpu ] || again="only the GPU package is missing"  # so it tries the package once more, and that fails again
kit_run apply && said "$again" || fail "a second apply did not say: $again"
[ "$(pid)" = "$before" ] || fail "a second apply restarted the API"
[ "$round" != cpu ] || package_files | cmp -s - "$work/packages.before" || fail "a second apply changed the installed ONNX Runtime"
passed

if [ "$server" = plain ]; then
  for s in systemd-option reboot rollback-under-systemd; do echo "UNTESTED $s: needs systemd, which runs only in a desktop VM (rehearse.sh on the Mac)"; done
  echo "ROUND $round DONE in $(( $(date +%s) - began )) s"; exit 0
fi

step=systemd-option  # what a person types on site: bash kit/run.sh, then the recommended number
rollback_ok
login "CHOICE=1 bash $kit/run.sh" > "$work/out.txt" 2>&1; rc=$?; grep -v '^(runs in' "$work/out.txt" | tail -30 | indent "$step"
[ $rc = 0 ] || fail "option 1 ended with an error"
grep -q 'you picked 1: .*systemd service' "$work/out.txt" || fail "option 1 was not the systemd service"
on_new
[ "$(root systemctl is-active traffic-ai-api)$(root systemctl is-enabled traffic-ai-api)" = activeenabled ] || fail "the service is not active and enabled"
passed

step=reboot
before="$(pid)"; docker restart -t 60 "$ctr" >/dev/null || fail "docker restart"
wait_health 300 || fail "nobody logged in after the reboot and the API did not start"
[ "$(root systemctl is-active traffic-ai-api)" = active ] || fail "something else than the service started the API"
echo "  up again without a login: pid $(pid) (before: $before)"
on_new; passed

step=rollback-under-systemd; rollback_ok; passed

# shellcheck source=deploy/carry/rehearse_surprises.sh
[ -z "${FULL:-}" ] || . "$work/rehearse_surprises.sh"
echo "ROUND $round DONE in $(( $(date +%s) - began )) s"
