#!/usr/bin/env bash
# Finish a rehearsed carry: write its READMEs, zip it, checksum the zip.
#
#   bash deploy/carry/package.sh <name>     # e.g. traffic-ai-update-6ec8b18-to-49a19ae
#
# Needs dist/<name>/kit/ from build.sh and deploy/carry/logs/<name>.rehearsal.log naming this
# exact kit with PASS install/health/rollback/rerun. Writes dist/<name>/README.txt and
# README-vi.txt (from README.txt.in / README-vi.txt.in; "Probe on site" lists untested.txt),
# then dist/<name>.zip and dist/<name>.zip.sha256. Overrides for tests: CARRY_DIST, CARRY_LOGS.
set -euo pipefail
cd "$(dirname "$0")/../.."

die() { echo "package: $*" >&2; exit 1; }
name="${1:?usage: bash deploy/carry/package.sh <name>}"
case "$name" in traffic-ai-update-[0-9a-f]*-to-[0-9a-f]*) ;; *) die "not a carry name: $name" ;; esac
dist="${CARRY_DIST:-dist}"
logs="${CARRY_LOGS:-deploy/carry/logs}"
out="$dist/$name"
rl="$logs/$name.rehearsal.log"
[ -f "$out/kit/SHA256SUMS" ] || die "no $out/kit: run build.sh first"
[ ! -e "$dist/$name.zip" ] || die "$dist/$name.zip already exists; never overwriting a carry"
[ -f "$rl" ] || die "no rehearsal log $rl: rehearse this kit first"
kit_id="$(shasum -a 256 "$out/kit/SHA256SUMS" | cut -d' ' -f1)"
[ "$(sed -n 's/^KIT_ID //p' "$rl" | head -1)" = "$kit_id" ] || die "$rl is for another kit; rehearse this one ($kit_id)"
for s in install health rollback rerun; do grep -qx "PASS $s" "$rl" || die "$rl lacks PASS $s"; done

base="${name#traffic-ai-update-}"; base="${base%%-to-*}"
head="${name##*-to-}"
box="$(sed -n 's/^BOX //p' "$rl" | head -1)"
rehearsed="$(sed -n 's/^DATE //p' "$rl" | head -1)"
size="$(du -sk "$out/kit" | cut -f1) KB"
tmp="$(mktemp -d "${TMPDIR:-/tmp}/carry-pkg.XXXXXX")"; trap 'rm -rf "$tmp"' EXIT
render() {  # $1 template, $2 probe item list, $3 output
  sed 's/^/      /' "$2" > "$tmp/items"
  sed -e "s/@NAME@/$name/g" -e "s/@BASE@/$base/g" -e "s/@HEAD@/$head/g" -e "s/@DATE@/$(date +%F)/g" \
      -e "s/@SIZE@/$size/g" -e "s/@BOX@/$box/g" -e "s/@REHEARSED@/$rehearsed/g" \
      -e "/@PROBE_ITEMS@/{r $tmp/items" -e 'd;}' "$1" > "$3"
  ! grep -n '@[A-Z_]*@' "$3" || die "$3 still has a placeholder"
  local wide; wide="$(perl -CSD -ne 'chomp; print "$.(" . length . ") " if length > 80' "$3")"
  [ -z "$wide" ] || die "$3 has lines over 80 characters: $wide"
}
render deploy/carry/README.txt.in deploy/carry/untested.txt "$out/README.txt"
render deploy/carry/README-vi.txt.in deploy/carry/untested-vi.txt "$out/README-vi.txt"
while IFS= read -r u; do
  grep -qF "$u" "$out/README.txt" || die "README.txt does not list untested item: $u"
done < <(sed -n 's/^UNTESTED //p' "$rl")

(cd "$dist" && command 7zz a -tzip -mx0 "$name.zip" "$name" >/dev/null && shasum -a 256 "$name.zip" > "$name.zip.sha256")
echo "zip: $dist/$name.zip"
cat "$dist/$name.zip.sha256"
