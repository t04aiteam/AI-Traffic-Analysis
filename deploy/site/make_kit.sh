#!/usr/bin/env bash
# Build the offline site kit from the committed HEAD (run on the Mac).
#
#   deploy/site/make_kit.sh [out_parent_dir]     # default: ~/Downloads
#
# Produces <out>/traffic-ai-site-<date>-<sha>/ : site.sh, code.tar, VERSION, SHA256SUMS,
# README.md, README-vi.md. Copy that whole folder to the server; see README.md inside.
set -euo pipefail
cd "$(dirname "$0")/../.."

paths=(main.py utils scripts/gpu_residency_probe.py)
[ -z "$(git status --porcelain -- "${paths[@]}" deploy/site)" ] || { echo "commit your changes to ${paths[*]} deploy/site first" >&2; exit 1; }

sha="$(git rev-parse --short HEAD)"
out="${1:-$HOME/Downloads}/traffic-ai-site-$(date +%Y%m%d)-$sha"
[ ! -e "$out" ] || { echo "$out already exists; never overwriting a kit (it may be the one on its way to prod)" >&2; exit 1; }
mkdir -p "$out"
stage="$(mktemp -d "${TMPDIR:-/tmp}/kit.XXXXXX")"; trap 'rm -rf "$stage"' EXIT

git archive --format=tar HEAD "${paths[@]}" | tar -x -C "$stage"
git show HEAD:deploy/site/runtime.env > "$stage/runtime.env"
chmod -R u=rwX,go=rX "$stage"   # mktemp dirs are 700; the app user in the container must read the code
# No macOS ._* files or xattrs: the server's tar would unpack them as junk.
COPYFILE_DISABLE=1 tar --no-xattrs --format ustar -cf "$out/code.tar" -C "$stage" .
for f in site.sh README.md README-vi.md; do git show "HEAD:deploy/site/$f" > "$out/$f"; done
# READMEs name this exact kit folder, so the commands can be copied as they are on site.
name="$(basename "$out")"
for f in README.md README-vi.md; do sed -i.bak "s/traffic-ai-site-XXXX/$name/g" "$out/$f" && rm "$out/$f.bak"; done
! grep -q XXXX "$out/README.md" "$out/README-vi.md" || { echo "README still has a XXXX placeholder" >&2; exit 1; }
chmod +x "$out/site.sh"
printf '%s %s %s\n' "$sha" "$(git log -1 --format=%cs)" "$(git log -1 --format=%s)" > "$out/VERSION"

if grep -q $'\r' "$out/site.sh"; then echo "site.sh has CRLF line endings" >&2; exit 1; fi
(cd "$out" && shasum -a 256 code.tar site.sh VERSION) > "$out/SHA256SUMS"
(cd "$out" && shasum -a 256 -c --quiet SHA256SUMS)

echo "kit: $out"
du -sh "$out" | cut -f1 | sed 's/^/size: /'
tar -tf "$out/code.tar" | grep -v '/$' | sed 's/^/  /'
