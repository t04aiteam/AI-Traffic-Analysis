#!/usr/bin/env bash
# Build the kit of a carry: the code at <head> (default HEAD), as an update from <base> (the commit c09 runs).
#
#   bash deploy/carry/build.sh <base> [<head>]     # <head> defaults to HEAD
#
# The kit also carries the files of the one wheel named in wheel.conf (286 MB). It is downloaded once
# into .cache/wheels/ (or CARRY_WHEELS), checked against its pinned sha256, and never committed;
# pack_wheel.sh checks what is in it and makes the tar the kit ships.
set -euo pipefail
cd "$(dirname "$0")/../.."

die() { echo "build: $*" >&2; exit 1; }
base_in="${1:?usage: bash deploy/carry/build.sh <base commit>}"
git rev-parse -q --verify "$base_in^{commit}" >/dev/null || die "unknown commit $base_in"
base="$(git rev-parse --short=7 "$base_in^{commit}")"
head_in="${2:-HEAD}"
git rev-parse -q --verify "$head_in^{commit}" >/dev/null || die "unknown commit $head_in"
head="$(git rev-parse --short=7 "$head_in^{commit}")"
runtime=(main.py utils tracking)   # identifies the site's code; tracking/ counts by its .py files only
code_paths=(); while IFS= read -r p; do case "$p" in ""|"#"*) ;; *) code_paths+=("$p") ;; esac; done < deploy/code_paths.txt
payload=("${code_paths[@]}" scripts/gpu_residency_probe.py)
if [ -z "${CARRY_ALLOW_DIRTY:-}" ] && [ -n "$(git status --porcelain -- "${payload[@]}" deploy)" ]; then
  die "commit your changes to ${payload[*]} deploy first: the kit scripts come from the working tree"
fi

name="traffic-ai-update-$base-to-$head"
dist="${CARRY_DIST:-dist}"
out="$dist/$name"
kit="$out/kit"
logs="${CARRY_LOGS:-deploy/carry/logs}"
blog="$logs/$name.build.log"
[ ! -e "$out" ] || die "$out already exists; never overwriting a carry (it may be on its way to the site)"

wheel_file="${CARRY_WHEEL_CONF:-deploy/carry/wheel.conf}"
wheel_conf() { sed -n "s/^$1=//p" "$wheel_file" | head -1; }
wheel="$(wheel_conf WHEEL)"
wheels="${CARRY_WHEELS:-.cache/wheels}"
wheel_ok() { [ -f "$1" ] && [ "$(shasum -a 256 "$1" | cut -d' ' -f1)" = "$(wheel_conf WHEEL_SHA256)" ]; }
if ! wheel_ok "$wheels/$wheel"; then
  mkdir -p "$wheels"; rm -f "$wheels/$wheel" "$wheels/$wheel.part"
  curl -fsSL -o "$wheels/$wheel.part" "$(wheel_conf WHEEL_URL)" || die "could not download $wheel"
  wheel_ok "$wheels/$wheel.part" || { rm -f "$wheels/$wheel.part"; die "the downloaded $wheel does not match its pinned sha256"; }
  mv "$wheels/$wheel.part" "$wheels/$wheel"
fi
mkdir -p "$kit" "$logs"
stage="$(mktemp -d "${TMPDIR:-/tmp}/carry.XXXXXX")"; trap 'rm -rf "$stage"' EXIT
: > "$blog"
log() { printf '%s\n' "$*" | tee -a "$blog"; }
log "build $name ($(date '+%F %T'))"

lock_versions() {
  git show "$1:uv.lock" 2>/dev/null | awk '
    /^\[\[package\]\]/ { n = "" }
    /^name = /    { n = $3; gsub(/"/, "", n); n = tolower(n) }
    /^version = / { if (n != "") { v = $3; gsub(/"/, "", v); print n, v; n = "" } }'
}
specs() {
  { git show "$1:requirements.txt" 2>/dev/null | sed -e 's/#.*//' -e 's/[[:space:]]//g' | grep -v '^$' | sed 's/^/requirements.txt: /'
    git show "$1:pyproject.toml" 2>/dev/null | sed -n '/^dependencies = \[/,/^\]/p' | grep -o '"[^"]*"' | tr -d '"' | sed 's/^/pyproject.toml: /'
  } | LC_ALL=C sort -u
}
spec_name() { printf '%s' "$1" | sed -E 's/[][<>=!~;( ].*//' | tr 'A-Z_.' 'a-z--'; }
ver_ge() { [ "$(printf '%s\n%s\n' "$2" "$1" | sort -t. -k1,1n -k2,2n -k3,3n | head -1)" = "$2" ]; }

# Packages the code runs without: a site that lacks one gets the carry, and the log says what it loses.
degraded_without() {
  case "$1" in
    onnxruntime-gpu) echo "kit/wheels/ carries the files of $wheel; apply installs them only when the API lacks CUDA support and has Python $(wheel_conf NEEDS_PYTHON), CUDA $(wheel_conf NEEDS_CUDA) and glibc $(wheel_conf NEEDS_GLIBC) or newer; otherwise fast-plate-ocr stays on the CPU" ;;
    *) return 1 ;;
  esac
}

ok_pkgs=1
base_lock="$(lock_versions "$base")"
[ -n "$base_lock" ] || { log "no uv.lock at $base: cannot tell what the site's environment holds"; ok_pkgs=0; }
new_specs="$(LC_ALL=C comm -13 <(specs "$base") <(specs "$head"))"
if [ -z "$new_specs" ]; then log "dependency lines: none new since $base"; fi
while IFS= read -r s; do
  [ -n "$s" ] || continue
  n="$(spec_name "${s#*: }")"
  have="$(awk -v n="$n" '$1 == n { print $2; exit }' <<<"$base_lock")"
  if [ -z "$have" ] && loses="$(degraded_without "$n")"; then log "OPTIONAL $s: not in $base's uv.lock; $loses"; continue; fi
  if [ -z "$have" ]; then log "MISSING $s: not in $base's uv.lock"; ok_pkgs=0; continue; fi
  min="$(printf '%s' "$s" | sed -nE 's/.*>=([0-9][0-9.]*).*/\1/p')"
  if [ -n "$min" ] && ! ver_ge "$have" "$min"; then log "MISSING $s: $base's uv.lock has $n $have"; ok_pkgs=0; continue; fi
  log "new in ${s%%: *}: ${s#*: }; $base's uv.lock already pins $n $have"
done <<<"$new_specs"
newer="$(LC_ALL=C comm -13 <(LC_ALL=C sort <<<"$base_lock") <(lock_versions "$head" | LC_ALL=C sort))"
required=""
while read -r n v; do
  [ -n "$n" ] || continue
  if ! grep -q "^$n " <<<"$base_lock" && degraded_without "$n" >/dev/null; then log "OPTIONAL uv.lock: $n $v, not in $base's"; else required="$required $n $v"; fi
done <<<"$newer"
if [ -n "$required" ]; then
  log "MISSING: uv.lock at $head pins versions $base's does not:$required"; ok_pkgs=0
else log "uv.lock: every package $head needs is pinned the same at $base"; fi
[ "$ok_pkgs" = 1 ] || die "the new code needs packages the site may lack (above): this needs a full image, not a carry"
log "on site, apply also imports the new code with the API's own python before changing anything"
log "PACKAGES OK"

twin="$(git log -1 --format=%h --abbrev=7 "$base" -- "${runtime[@]}")"
git diff --quiet "$twin" "$base" -- "${runtime[@]}" || die "bug: $twin and $base differ in ${runtime[*]}"
printf '%s %s\n' "$base" "$twin" > "$kit/BASE"
for c in $(git log --format=%h --abbrev=7 "$head" -- "${runtime[@]}"); do
  while read -r _ type obj path; do
    [ "$type" = blob ] || continue
    [ -f "$stage/sha-$obj" ] || git cat-file blob "$obj" | shasum -a 256 | cut -d' ' -f1 > "$stage/sha-$obj"
    printf '%s %s %s\n' "$c" "$path" "$(cat "$stage/sha-$obj")"
  done < <(git ls-tree -r "$c" -- "${runtime[@]}" | awk '$4 !~ /^tracking\// || $4 ~ /\.py$/')
done > "$kit/known_code.txt"
log "known code: $(cut -d' ' -f1 "$kit/known_code.txt" | uniq | wc -l | tr -d ' ') commits; base $base = $twin"

mkdir "$stage/code"
git archive --format=tar "$head" "${payload[@]}" | tar -x -C "$stage/code"
git show "$head":deploy/site/runtime.env > "$stage/code/runtime.env"
chmod -R u=rwX,go=rX "$stage/code"   # mktemp dirs are 700; the app user in the container must read the code
# No macOS ._* files or xattrs: docker cp would unpack them as junk.
COPYFILE_DISABLE=1 tar --no-xattrs --format ustar -cf "$kit/code.tar" -C "$stage/code" .
command cp -f deploy/site/site.sh "$kit/site.sh"
command cp -f deploy/site/identify_commit.py deploy/site/gpu_package.py "$kit/"
mkdir "$kit/wheels"
command cp -f "$wheel_file" "$kit/wheels/wheel.conf"
package="$(wheel_conf PACKAGE)"
packed="$(bash deploy/carry/pack_wheel.sh "$wheels/$wheel" "$kit/wheels/$package")" || die "no package made from $wheel (above)"
command cp -f deploy/carry/run.sh "$kit/run.sh"
printf '%s %s %s\n' "$head" "$(git log -1 --format=%cs "$head")" "$(git log -1 --format=%s "$head")" > "$kit/VERSION"
printf 'traffic-ai %s -> %s\n' "$base" "$head" > "$kit/CARRY"
! grep -l $'\r' "$kit/site.sh" "$kit/run.sh" "$kit"/*.py "$kit/wheels/wheel.conf" || die "CRLF line endings in the scripts"
(cd "$kit" && find . -type f ! -name SHA256SUMS | sed 's|^\./||' | LC_ALL=C sort | xargs shasum -a 256) > "$out/SHA256SUMS.new"
command mv -f "$out/SHA256SUMS.new" "$kit/SHA256SUMS"
(cd "$kit" && shasum -a 256 -c --quiet SHA256SUMS)
log "kit id $(shasum -a 256 "$kit/SHA256SUMS" | cut -d' ' -f1)"
log "wheel: $wheel ($(wheel_conf WHEEL_SHA256))"
log "package: $packed ($(shasum -a 256 "$kit/wheels/$package" | cut -d' ' -f1))"
log "kit: $kit ($(du -sk "$kit" | cut -f1) KB)"
tar -tf "$kit/code.tar" | grep -v '/$' | sed 's/^/  /' | tee -a "$blog"
