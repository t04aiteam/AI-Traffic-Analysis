#!/usr/bin/env bash
# Rehearse a built carry. The kit goes to C09-SVR-AI-03, which runs the API as a plain program, so that is
# what this imitates (rehearse_native.sh): the update, its undo, a dropped SSH session, a kill at the worst
# moment, the systemd option and a reboot. After every step the API must read a plate.
#
#   bash deploy/carry/rehearse.sh <name>              # in Docker on this Mac: every step. package.sh needs this one
#   bash deploy/carry/rehearse.sh --self-test <name>  # must FAIL: the same kit with the site.sh of 61d2c0c, the
#                                                     # one that left AI-03 down. Exit 0 when it is caught
#   bash deploy/carry/rehearse.sh --full <name>       # also the surprises of rehearse_surprises.sh
#   REHEARSE_HOST=tnadmin@192.168.103.222 REHEARSE_BOX=222 bash deploy/carry/rehearse.sh <name>    # on a server
#   ... the same with --gpu cu12 <name>               # on its GPU (222: driver 575, CUDA 12 package)
#   REHEARSE_HOST=<user>@<c11> REHEARSE_BOX=c11 bash deploy/carry/rehearse.sh --gpu cu13 <name>   # driver 580+
#   bash deploy/carry/rehearse.sh --docker <name>     # the older rehearsal, for a server that runs a container
#
# The steps with systemd (the service, the reboot) need a container with SYS_ADMIN. That runs only in the Docker VM of
# a desktop, never on a server that others use: there these steps are UNTESTED, and rehearse_native.sh refuses them.
# The GPU rounds use a shared card: ask first. A GPU round that was not run on this exact kit is written as UNTESTED.
# KEEP=1 keeps the image and packages for the next run.
# package.sh reads logs/<name>.rehearsal.log. Only the native rehearsal writes it; from the start of a run until its
# end it says FAIL. Exit code 1 on any FAIL.
set -euo pipefail
cd "$(dirname "$0")/../.."

die() { echo "rehearse: $*" >&2; exit 1; }
usage() { die "usage: bash deploy/carry/rehearse.sh [--full | --gpu cu12|cu13 | --self-test | --docker] <name>"; }
mode=native round=cpu full=
case "${1:-}" in
  --docker) mode=docker; shift ;;
  --self-test) mode=self-test; shift ;;
  --full) full=1; shift ;;
  --gpu) round="${2:-}"; case "$round" in cu12|cu13) shift 2 ;; *) usage ;; esac ;;
esac
name="${1:-}"
case "$name" in traffic-ai-update-*-to-*) ;; *) usage ;; esac
host="${REHEARSE_HOST:-local}"; [ "$mode" != docker ] || host="${REHEARSE_HOST:-tnadmin@192.168.103.222}"
box="${REHEARSE_BOX:-$([ "$host" = local ] && uname -sm | tr ' ' '-' || echo "${host#*@}")}"
server=plain; [ "$host" != local ] || [ "$round" != cpu ] || server="${SERVER:-systemd}"
[ -z "$full" ] || [ "$server" = systemd ] || die "--full needs systemd: run it on the Mac"
kit="${CARRY_DIST:-dist}/$name/kit"
[ -f "$kit/SHA256SUMS" ] || die "no $kit: run build.sh first"
base="${name#traffic-ai-update-}"; base="${base%%-to-*}"
head="${name##*-to-}"
logs="${CARRY_LOGS:-deploy/carry/logs}"; mkdir -p "$logs"
kit_id="$(shasum -a 256 "$kit/SHA256SUMS" | cut -d' ' -f1)"
tmp="$(mktemp -d "${TMPDIR:-/tmp}/carry-reh.XXXXXX")"; trap 'rm -rf "$tmp"' EXIT
ssh_() { ssh -o BatchMode=yes -o ServerAliveInterval=20 "$host" "$@"; }

if [ "$mode" = docker ]; then
  [ "$host" != local ] || die "--docker needs box 222: it copies that box's prod image"
  tr="$logs/$name.docker.out"; rl="$logs/$name.docker.log"; port="${REHEARSE_PORT:-17881}"
  git archive --format=tar "$base" main.py utils ':(glob)tracking/**/*.py' > "$tmp/base.tar"
  image="$(ssh_ "docker inspect -f '{{.Config.Image}}' traffic-ai-7862")"
  rdir="$(ssh_ 'echo $HOME')/nblong-t04/carry-rehearse-$name"
  ssh_ "mkdir -p '$rdir/$name'"
  COPYFILE_DISABLE=1 scp -q -r "$kit" "$host:$rdir/$name/"
  scp -q "$tmp/base.tar" deploy/carry/rehearse_docker.sh "$host:$rdir/"
  set +e
  limits="systemd-run --user --scope -q -p MemoryMax=16G -p MemorySwapMax=0 choom -n 1000 -- nice -n 19"
  ssh_ "$limits bash '$rdir/rehearse_docker.sh' '$rdir/$name' '$image' '$port' '$rdir/base.tar' '$base' '$head'" | tee "$tr"
  ssh_ "rm -rf '$rdir'"
  set -e
  {
    echo "KIT_ID $kit_id"
    echo "BOX $box"
    echo "DATE $(date +%F)"
    echo "IMAGE $image (prod image of traffic-ai-7862 on box $box, Python 3.13, no GPU)"
    grep -E '^(PASS|FAIL) ' "$tr"
  } > "$rl"
  cat "$rl"
  ! grep -q '^FAIL ' "$rl" || die "the Docker rehearsal failed (see $tr)"
  for s in install health rollback rerun; do grep -qx "PASS $s" "$rl" || die "the Docker rehearsal has no PASS $s (see $tr)"; done
  exit 0
fi

# ---- native: everything a run needs goes into one folder, here or on the box ----
out="$logs/$name.native-$round.out"; [ "$round$server" != cpuplain ] || out="$logs/$name.native-plain.out"
[ "$mode" != self-test ] || out="$logs/$name.self-test.out"
rl="$logs/$name.rehearsal.log"
# A run that fails or is cut off must not leave an older good log for package.sh.
rm -f "$out"
[ "$mode" = self-test ] || printf 'KIT_ID %s\nFAIL rehearsal: a run (%s) started on %s and did not end\n' "$kit_id" "$(basename "$out" .out)" "$(date '+%F %T')" > "$rl"
mkdir -p "$tmp/in/$name" "$tmp/models/official_models" "$tmp/models/fast-plate-ocr"
COPYFILE_DISABLE=1 command cp -R "$kit" "$tmp/in/$name/"
if [ "$mode" = self-test ]; then
  # With that commit's own helper files: a newer kit may name or lay them out in another way.
  git show 61d2c0c:deploy/site/site.sh > "$tmp/in/$name/kit/site.sh"
  git show 61d2c0c:deploy/site/gpu_package.py > "$tmp/in/$name/kit/gpu_package.py"
  rm -rf "$tmp/in/$name/kit/wheels"; mkdir "$tmp/in/$name/kit/wheels"
  git show 61d2c0c:deploy/carry/wheel.conf > "$tmp/in/$name/kit/wheels/wheel.conf"
  (cd "$tmp/in/$name/kit" && find . -type f ! -name SHA256SUMS -print0 | xargs -0 shasum -a 256 > ../sums && command mv -f ../sums SHA256SUMS)
fi
git archive --format=tar "$base" main.py utils weights pyproject.toml uv.lock ':(glob)tracking/**/*.py' > "$tmp/base.tar"
for m in PP-OCRv6_medium_det PP-OCRv6_medium_rec; do
  [ -d "$HOME/.paddlex/official_models/$m" ] || die "no $m in ~/.paddlex/official_models: run the API here once"
  command cp -R "$HOME/.paddlex/official_models/$m" "$tmp/models/official_models/"
done
[ -d "$HOME/.cache/fast-plate-ocr/cct-s-v2-global-model" ] || die "no plate reader model in ~/.cache/fast-plate-ocr: run the API here once"
command cp -R "$HOME/.cache/fast-plate-ocr/cct-s-v2-global-model" "$tmp/models/fast-plate-ocr/"
command cp deploy/carry/rehearse_native.sh deploy/carry/rehearse_surprises.sh "$tmp/"

set +e
if [ "$host" = local ]; then
  FULL="$full" SERVER="$server" KEEP="${KEEP:-}" bash "$tmp/rehearse_native.sh" "$tmp" "$name" "$base" "$head" "$round" | tee "$tmp/out"
else
  rdir="$(ssh_ 'd=$HOME/nblong-t04; mkdir -p "$d" && mktemp -d "$d/carry-rehearse-native.XXXXXX"')" || die "no work folder on $host"
  (cd "$tmp" && COPYFILE_DISABLE=1 tar --no-xattrs -cf - in models base.tar rehearse_native.sh) | ssh_ "tar -xf - -C '$rdir'" || die "copy to $host"
  ssh_ "SERVER=plain KEEP='${KEEP:-}' nice -n 19 bash '$rdir/rehearse_native.sh' '$rdir' '$name' '$base' '$head' '$round'; rm -rf '$rdir'" | tee "$tmp/out"
fi
set -e
{ echo "KIT_ID $kit_id"; echo "BOX $box"; echo "DATE $(date +%F)"; cat "$tmp/out"; } > "$out"

if [ "$mode" = self-test ]; then
  grep -q '^FAIL install: .*the API is down at the end.*can be changed by other users' "$out" \
    || { why="SELF-TEST FAILED: the site.sh that left AI-03 down was not caught (see $out). Do not trust this rehearsal"
         [ ! -f "$rl" ] || echo "FAIL self-test: the failure of AI-03 was not caught" >> "$rl"; die "$why"; }
  echo "self-test OK: the site.sh that left AI-03 down fails here for the same reason"; exit 0
fi

# ---- the log of this kit: the steps of the round without a GPU, and what each GPU round says ----
of_this_kit() { [ "$(sed -n 's/^KIT_ID //p' "$1" 2>/dev/null | head -1)" = "$kit_id" ]; }
cpu="$logs/$name.native-cpu.out"; plain="$logs/$name.native-plain.out"
{
  echo "KIT_ID $kit_id"
  if of_this_kit "$cpu"; then
    grep -E '^(BOX|DATE|GATE|PASS|FAIL|KNOWN-GAP|UNTESTED) ' "$cpu"
    grep -q '^ROUND cpu DONE' "$cpu" || grep -q '^FAIL ' "$cpu" || echo "FAIL rehearsal: it stopped before its last step"
    # shellcheck disable=SC2013  # step names are single words
    for s in $(sed -n 's/^steps="\(.*\)"$/\1/p' deploy/carry/rehearse_native.sh); do
      grep -qx "PASS $s" "$cpu" || grep -q '^FAIL ' "$cpu" || echo "FAIL $s: the run did not say PASS"
    done
  else echo "FAIL rehearsal: the round with systemd was not run on this kit (rehearse.sh on the Mac)"; fi
  if of_this_kit "$plain"; then
    if grep -q '^ROUND cpu DONE' "$plain" && ! grep -q '^FAIL ' "$plain"; then echo "PASS plain-container on box $(sed -n 's/^BOX //p' "$plain" | head -1)"
    else echo "FAIL plain-container: $(grep -m1 '^FAIL ' "$plain" || echo "it stopped before its last step")"; fi
  fi
  echo "SIMULATED AI-03 is one container with systemd, SSH and no network; sudo asks for no password"
  echo "SIMULATED the fusion engines are stand-ins (no step uses them); the plate, vehicle and OCR models are the real ones"
  while IFS= read -r item; do
    case "$item" in "GPU round cu12"*) r=cu12 ;; "GPU round cu13"*) r=cu13 ;; *) r="" ;; esac
    case "$item" in "surprises"*) ! of_this_kit "$cpu" || ! grep -q '^SURPRISES DONE' "$cpu" || continue ;; esac
    g="$logs/$name.native-$r.out"
    if [ -n "$r" ] && of_this_kit "$g"; then
      if grep -q "^ROUND $r DONE" "$g"; then echo "PASS gpu-$r on box $(sed -n 's/^BOX //p' "$g" | head -1)"
      else echo "FAIL gpu-$r: $(grep -m1 '^FAIL ' "$g" || echo "it stopped before its last step")"; fi
    else echo "UNTESTED $item"; fi
  done < deploy/carry/untested.txt
} > "$rl"
cat "$rl"
if [ "$out" != "$cpu" ] && ! of_this_kit "$cpu"; then
  ! grep -qE '^FAIL (plain-container|gpu-)' "$rl" || die "REHEARSAL FAILED: do not take this kit to the site (see $out)"
  die "this round passed, but the rehearsal is not complete: run rehearse.sh on the Mac for the steps with systemd"
fi
! grep -q '^FAIL ' "$rl" || die "REHEARSAL FAILED: do not take this kit to the site (see $out)"
