#!/usr/bin/env bash
# Rehearse a built carry on box 222: scratch containers run <base>'s code, then the kit installs,
# checks health, rolls back, and resumes an apply cut off halfway (see rehearse_remote.sh).
#
#   bash deploy/carry/rehearse.sh <name>     # e.g. traffic-ai-update-6ec8b18-to-49a19ae
#
# KEEP_PY310=1 leaves the Python 3.10 scratch image on the box for the next rehearsal.
set -euo pipefail
cd "$(dirname "$0")/../.."

die() { echo "rehearse: $*" >&2; exit 1; }
name="${1:?usage: bash deploy/carry/rehearse.sh <name>}"
host="${REHEARSE_HOST:-tnadmin@192.168.103.222}"
box="${REHEARSE_BOX:-222}"
port="${REHEARSE_PORT:-17881}"
kit="dist/$name/kit"
[ -f "$kit/SHA256SUMS" ] || die "no $kit: run build.sh first"
base="${name#traffic-ai-update-}"; base="${base%%-to-*}"
head="${name##*-to-}"
logs=deploy/carry/logs
rl="$logs/$name.rehearsal.log"
tr="$logs/$name.rehearsal.out"
kit_id="$(shasum -a 256 "$kit/SHA256SUMS" | cut -d' ' -f1)"

tmp="$(mktemp -d "${TMPDIR:-/tmp}/carry-reh.XXXXXX")"; trap 'rm -rf "$tmp"' EXIT
git archive --format=tar "$base" main.py utils ':(glob)tracking/**/*.py' > "$tmp/base.tar"
ssh_() { ssh -o BatchMode=yes -o ServerAliveInterval=20 "$host" "$@"; }
image="$(ssh_ "docker inspect -f '{{.Config.Image}}' traffic-ai-7862")"
rhome="$(ssh_ 'echo $HOME')"
rdir="$rhome/nblong-t04/carry-rehearse-$name"
ssh_ "mkdir -p '$rdir/$name'"
COPYFILE_DISABLE=1 scp -q -r "$kit" "$host:$rdir/$name/"
scp -q "$tmp/base.tar" deploy/carry/rehearse_remote.sh deploy/carry/rehearse_py310.sh "$host:$rdir/"

set +e
limits="systemd-run --user --scope -q -p MemoryMax=16G -p MemorySwapMax=0 choom -n 1000 -- nice -n 19"
ssh_ "bash '$rdir/rehearse_py310.sh' build '$image'" | tail -3 || { ssh_ "rm -rf '$rdir'"; die "the Python 3.10 scratch image was not built (above)"; }
ssh_ "$limits bash '$rdir/rehearse_remote.sh' '$rdir/$name' '$image' '$port' '$rdir/base.tar' '$base' '$head'" | tee "$tr"
[ -n "${KEEP_PY310:-}" ] || ssh_ "bash '$rdir/rehearse_py310.sh' clean '$image'"
ssh_ "rm -rf '$rdir'"
set -e

{
  echo "KIT_ID $kit_id"
  echo "BOX $box"
  echo "DATE $(date +%F)"
  echo "IMAGE $image (prod image of traffic-ai-7862 on box $box, CPU, Python 3.13) for wheel-skipped-on-wrong-python"
  echo "IMAGE carry-rehearse-py310:cpu (the same API on Python 3.10, made by rehearse_py310.sh) for every other step"
  echo "WHEEL $(sed -n 's/^WHEEL=//p' "$kit/wheels/wheel.conf") (its real files, sha256 checked by the kit)"
  echo "SIMULATED Python 3.10 came from uv, not from the paddlepaddle/paddle image c09 is thought to run"
  echo "SIMULATED CUDA_VERSION=12.6 was set by hand on the scratch container; it has no CUDA and saw no GPU"
  echo "SIMULATED the wheel read plates with its CPU provider (ALPR_DEVICE=cpu)"
  grep -E '^(PASS|FAIL) ' "$tr"
  sed 's/^/UNTESTED /' deploy/carry/untested.txt
} > "$rl"
cat "$rl"
for s in install health rollback rerun; do grep -qx "PASS $s" "$rl" || die "rehearsal failed at $s (see $tr)"; done
