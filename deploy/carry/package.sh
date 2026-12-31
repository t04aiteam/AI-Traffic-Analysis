#!/usr/bin/env bash
# Finish a rehearsed carry: write its READMEs, zip it, checksum the zip.
#
#   bash deploy/carry/package.sh <name>     # e.g. traffic-ai-update-6ec8b18-to-49a19ae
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
! grep -m1 '^FAIL' "$rl" >&2 || die "$rl has a FAIL (above): this kit must not go to the site"
grep -q '^GATE same as AI-03' "$rl" || die "$rl does not say that the rehearsal was true to the site"
steps="$(sed -n 's/^steps="\(.*\)"$/\1/p' deploy/carry/rehearse_native.sh)"
[ -n "$steps" ] || die "deploy/carry/rehearse_native.sh names no steps"
for s in $steps; do grep -qx "PASS $s" "$rl" || die "$rl lacks PASS $s"; done

base="${name#traffic-ai-update-}"; base="${base%%-to-*}"
head="${name##*-to-}"
box="$(sed -n 's/^BOX //p' "$rl" | head -1)"
rehearsed="$(sed -n 's/^DATE //p' "$rl" | head -1)"
size="$(du -sk "$out/kit" | awk '{ if ($1 < 10240) print $1 " KB"; else print int($1 / 1024 + 0.5) " MB" }')"
tmp="$(mktemp -d "${TMPDIR:-/tmp}/carry-pkg.XXXXXX")"; trap 'rm -rf "$tmp"' EXIT
# The READMEs list what rehearsal.log still calls UNTESTED, and name the GPU rounds it says passed.
still_untested() {  # $1 untested.txt or its twin, line for line the same items
  paste deploy/carry/untested.txt "$1" | while IFS=$'\t' read -r en shown; do
    ! grep -qxF "UNTESTED $en" "$rl" || printf '      %s\n' "$shown"
  done
}
gpu_passed() { sed -n "s/^PASS gpu-\(cu1[23]\) on box \(.*\)/$1/p" "$rl"; }
render() {
  still_untested "$2" > "$tmp/items"
  gpu_passed "$4" > "$tmp/passed"
  sed -e "s/@NAME@/$name/g" -e "s/@BASE@/$base/g" -e "s/@HEAD@/$head/g" -e "s/@DATE@/$(date +%F)/g" \
      -e "s/@SIZE@/$size/g" -e "s/@BOX@/$box/g" -e "s/@REHEARSED@/$rehearsed/g" \
      -e "/@PASSED_ITEMS@/{r $tmp/passed" -e 'd;}' \
      -e "/@PROBE_ITEMS@/{r $tmp/items" -e 'd;}' "$1" > "$3"
  ! grep -n '@[A-Z_]*@' "$3" || die "$3 still has a placeholder"
  local wide; wide="$(perl -CSD -ne 'chomp; print "$.(" . length . ") " if length > 80' "$3")"
  [ -z "$wide" ] || die "$3 has lines over 80 characters: $wide"
}
render deploy/carry/README.txt.in deploy/carry/untested.txt "$out/README.txt" \
  "  - GPU round \1 PASSED on box \2, a real card (the package ran)."
render deploy/carry/README-vi.txt.in deploy/carry/untested-vi.txt "$out/README-vi.txt" \
  "  - Vòng GPU \1 ĐẠT trên box \2, card thật (gói đã chạy)."
while IFS= read -r u; do
  grep -qF "$u" "$out/README.txt" || die "README.txt does not list untested item: $u"
done < <(sed -n 's/^UNTESTED //p' "$rl")

(cd "$dist" && command 7zz a -tzip -mx0 "$name.zip" "$name" >/dev/null && shasum -a 256 "$name.zip" > "$name.zip.sha256")
echo "zip: $dist/$name.zip"
cat "$dist/$name.zip.sha256"
