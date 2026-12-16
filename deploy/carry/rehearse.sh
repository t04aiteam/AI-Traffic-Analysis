#!/usr/bin/env bash
# Rehearse a built carry on box 222: a scratch container from the prod image runs <base>'s code,
# then the kit installs, checks health, rolls back, and resumes an apply cut off halfway.
#
#   bash deploy/carry/rehearse.sh <name>     # e.g. traffic-ai-update-6ec8b18-to-49a19ae
#
# Writes deploy/carry/logs/<name>.rehearsal.log (KIT_ID, BOX, DATE, PASS lines, one UNTESTED
# line per deploy/carry/untested.txt) and <name>.rehearsal.out (the full transcript).
# Box 222 runs other people's production: this only reads traffic-ai-7862 (its image name)
# and copies its model volume read-only; the scratch container, volume and folder are removed.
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
git archive --format=tar "$base" main.py utils > "$tmp/base.tar"
ssh_() { ssh -o BatchMode=yes -o ServerAliveInterval=20 "$host" "$@"; }
image="$(ssh_ "docker inspect -f '{{.Config.Image}}' traffic-ai-7862")"
rhome="$(ssh_ 'echo $HOME')"
rdir="$rhome/nblong-t04/carry-rehearse-$name"
ssh_ "mkdir -p '$rdir/$name'"
COPYFILE_DISABLE=1 scp -q -r "$kit" "$host:$rdir/$name/"
scp -q "$tmp/base.tar" deploy/carry/rehearse_remote.sh "$host:$rdir/"

set +e
ssh_ "bash '$rdir/rehearse_remote.sh' '$rdir/$name' '$image' '$port' '$rdir/base.tar' '$base' '$head'" | tee "$tr"
ssh_ "rm -rf '$rdir'"
set -e

{
  echo "KIT_ID $kit_id"
  echo "BOX $box"
  echo "DATE $(date +%F)"
  echo "IMAGE $image (prod image of traffic-ai-7862 on box $box, CPU)"
  grep -E '^(PASS|FAIL) ' "$tr"
  sed 's/^/UNTESTED /' deploy/carry/untested.txt
} > "$rl"
cat "$rl"
for s in install health rollback rerun; do grep -qx "PASS $s" "$rl" || die "rehearsal failed at $s (see $tr)"; done
