#!/usr/bin/env bash
# Rehearse a built carry. The kit goes to C09-SVR-AI-03, which runs the API as a plain program, so that is
# what this imitates (rehearse_native.sh): the update, its undo, a dropped SSH session, a kill at the worst
# moment, the systemd option and a reboot. After every step the API must read a plate.
#
#   bash deploy/carry/rehearse.sh <name>              # on box 222
#   REHEARSE_HOST=local bash deploy/carry/rehearse.sh <name>    # in Docker on this machine
#   bash deploy/carry/rehearse.sh --gpu cu12 <name>   # the same steps on the GPU (222: driver 575, CUDA 12 pair)
#   REHEARSE_HOST=<user>@<c11> REHEARSE_BOX=c11 bash deploy/carry/rehearse.sh --gpu cu13 <name>   # driver 580+
#   bash deploy/carry/rehearse.sh --self-test <name>  # must FAIL: the same kit with the site.sh of 61d2c0c, the
#                                                     # one that left AI-03 down. Exit 0 when it is caught
#   bash deploy/carry/rehearse.sh --docker <name>     # the older rehearsal, for a server that runs a container
#
# The GPU rounds use a shared card: ask first. They are off by default, and a round that was not run on this
# exact kit is written as UNTESTED. KEEP=1 keeps the image and packages on the box for the next run.
# package.sh reads logs/<name>.rehearsal.log, which only the native rehearsal writes. Exit code 1 on any FAIL.
set -euo pipefail
cd "$(dirname "$0")/../.."

die() { echo "rehearse: $*" >&2; exit 1; }
usage() { die "usage: bash deploy/carry/rehearse.sh [--gpu cu12|cu13 | --self-test | --docker] <name>"; }
mode=native round=cpu
case "${1:-}" in
  --docker) mode=docker; shift ;;
  --self-test) mode=self-test; shift ;;
  --gpu) round="${2:-}"; case "$round" in cu12|cu13) shift 2 ;; *) usage ;; esac ;;
esac
name="${1:-}"
case "$name" in traffic-ai-update-*-to-*) ;; *) usage ;; esac
host="${REHEARSE_HOST:-tnadmin@192.168.103.222}"
box="${REHEARSE_BOX:-222}"
[ "$host" != local ] || box="${REHEARSE_BOX:-$(uname -sm | tr ' ' '-')}"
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
  [ -f "$kit/wheels/wheel.conf" ] || die "--docker knows only a kit with the Python 3.10 package (kit/wheels/wheel.conf); this kit has none"
  tr="$logs/$name.docker.out"; rl="$logs/$name.docker.log"; port="${REHEARSE_PORT:-17881}"
  git archive --format=tar "$base" main.py utils ':(glob)tracking/**/*.py' > "$tmp/base.tar"
  image="$(ssh_ "docker inspect -f '{{.Config.Image}}' traffic-ai-7862")"
  rdir="$(ssh_ 'echo $HOME')/nblong-t04/carry-rehearse-$name"
  ssh_ "mkdir -p '$rdir/$name'"
  COPYFILE_DISABLE=1 scp -q -r "$kit" "$host:$rdir/$name/"
  scp -q "$tmp/base.tar" deploy/carry/rehearse_docker.sh deploy/carry/rehearse_py310.sh "$host:$rdir/"
  set +e
  limits="systemd-run --user --scope -q -p MemoryMax=16G -p MemorySwapMax=0 choom -n 1000 -- nice -n 19"
  ssh_ "bash '$rdir/rehearse_py310.sh' build '$image'" | tail -3 || { ssh_ "rm -rf '$rdir'"; die "the Python 3.10 scratch image was not built (above)"; }
  ssh_ "$limits bash '$rdir/rehearse_docker.sh' '$rdir/$name' '$image' '$port' '$rdir/base.tar' '$base' '$head'" | tee "$tr"
  [ -n "${KEEP_PY310:-}" ] || ssh_ "bash '$rdir/rehearse_py310.sh' clean '$image'"
  ssh_ "rm -rf '$rdir'"
  set -e
  {
    echo "KIT_ID $kit_id"
    echo "BOX $box"
    echo "DATE $(date +%F)"
    echo "IMAGE $image (prod image of traffic-ai-7862 on box $box, CPU, Python 3.13) for wheel-skipped-on-wrong-python"
    echo "IMAGE carry-rehearse-py310:cpu (the same API on Python 3.10, made by rehearse_py310.sh) for every other step"
    echo "SIMULATED CUDA_VERSION=12.6 was set by hand on the scratch container; it has no CUDA and saw no GPU"
    grep -E '^(PASS|FAIL) ' "$tr"
  } > "$rl"
  cat "$rl"
  ! grep -q '^FAIL ' "$rl" || die "the Docker rehearsal failed (see $tr)"
  for s in install health rollback rerun; do grep -qx "PASS $s" "$rl" || die "the Docker rehearsal has no PASS $s (see $tr)"; done
  exit 0
fi

# ---- native: everything a run needs goes into one folder, here or on the box ----
out="$logs/$name.native-$round.out"
mkdir -p "$tmp/in/$name" "$tmp/models/official_models" "$tmp/models/fast-plate-ocr"
COPYFILE_DISABLE=1 command cp -R "$kit" "$tmp/in/$name/"
if [ "$mode" = self-test ]; then
  out="$logs/$name.self-test.out"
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
command cp deploy/carry/rehearse_native.sh "$tmp/"

set +e
if [ "$host" = local ]; then
  KEEP="${KEEP:-}" bash "$tmp/rehearse_native.sh" "$tmp" "$name" "$base" "$head" "$round" | tee "$tmp/out"
else
  rdir="$(ssh_ 'd=$HOME/nblong-t04; mkdir -p "$d" && mktemp -d "$d/carry-rehearse-native.XXXXXX"')" || die "no work folder on $host"
  (cd "$tmp" && COPYFILE_DISABLE=1 tar --no-xattrs -cf - in models base.tar rehearse_native.sh) | ssh_ "tar -xf - -C '$rdir'" || die "copy to $host"
  ssh_ "KEEP='${KEEP:-}' nice -n 19 bash '$rdir/rehearse_native.sh' '$rdir' '$name' '$base' '$head' '$round'; rm -rf '$rdir'" | tee "$tmp/out"
fi
set -e
{ echo "KIT_ID $kit_id"; echo "BOX $box"; echo "DATE $(date +%F)"; cat "$tmp/out"; } > "$out"

if [ "$mode" = self-test ]; then
  grep -q '^FAIL install: .*the API is down at the end.*can be changed by other users' "$out" \
    || die "SELF-TEST FAILED: the site.sh that left AI-03 down was not caught (see $out). Do not trust this rehearsal"
  echo "self-test OK: the site.sh that left AI-03 down fails here for the same reason"; exit 0
fi

# ---- the log of this kit: the steps of the round without a GPU, and what each GPU round says ----
of_this_kit() { [ "$(sed -n 's/^KIT_ID //p' "$1" 2>/dev/null | head -1)" = "$kit_id" ]; }
rl="$logs/$name.rehearsal.log"
cpu="$logs/$name.native-cpu.out"
{
  echo "KIT_ID $kit_id"
  if of_this_kit "$cpu"; then
    grep -E '^(BOX|DATE|GATE|PASS|FAIL|UNTESTED) ' "$cpu"
    grep -q '^ROUND cpu DONE' "$cpu" || grep -q '^FAIL ' "$cpu" || echo "FAIL rehearsal: it stopped before its last step"
  else echo "FAIL rehearsal: the round without a GPU was not run on this kit"; fi
  echo "SIMULATED AI-03 is one container with systemd, SSH and no network; torch is its CPU build; sudo asks for no password"
  echo "SIMULATED the fusion engines are stand-ins (no step uses them); the plate, vehicle and OCR models are the real ones"
  while IFS= read -r item; do
    case "$item" in "GPU round cu12"*) r=cu12 ;; "GPU round cu13"*) r=cu13 ;; *) r="" ;; esac
    g="$logs/$name.native-$r.out"
    if [ -n "$r" ] && of_this_kit "$g"; then
      if grep -q "^ROUND $r DONE" "$g"; then echo "PASS gpu-$r on box $(sed -n 's/^BOX //p' "$g" | head -1)"
      else echo "FAIL gpu-$r: $(grep -m1 '^FAIL ' "$g" || echo "it stopped before its last step")"; fi
    else echo "UNTESTED $item"; fi
  done < deploy/carry/untested.txt
} > "$rl"
cat "$rl"
! grep -q '^FAIL ' "$rl" || die "REHEARSAL FAILED: do not take this kit to the site (see $out)"
