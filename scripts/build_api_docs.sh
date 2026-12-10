#!/usr/bin/env bash
# Rebuild the derived API docs from their Markdown sources (the .md files are the source of truth):
#   api/md/*.md               -> api/html/*.html (standalone, one file each, opens offline)
#   api/md/ocr-bien-so-*-vi.md -> api/docx/*.docx      (Vietnamese handoff copies)
#   api/html/*.html         -> api/pdf/*.pdf   (printable copies, same styling as the HTML)
# Run after any edit under api/. Needs pandoc (brew install pandoc) and Chrome/Chromium for the
# PDFs: CHROME=<path or command> overrides the macOS default; SKIP_PDF=1 builds without PDFs
# (then do not commit, the PDFs would no longer match the Markdown). On macOS run it outside the
# Claude Code sandbox, which blocks Chrome.
#
# A doc is rebuilt only when its Markdown, the CSS or this script changed (hashes in
# api/.doc-hashes): docx and PDF embed build timestamps, so rebuilding unchanged docs would
# commit new binaries with identical content.
set -euo pipefail
cd "$(dirname "$0")/.."

docs=(traffic-ai-QUICKREF traffic-ai-API traffic-ai-POSTMAN
      ocr-bien-so-QUICKREF-vi ocr-bien-so-API-vi ocr-bien-so-POSTMAN-vi)
hashes=api/.doc-hashes
touch "$hashes"

chrome=""
if [ "${SKIP_PDF:-0}" != 1 ]; then
  chrome="$(command -v "${CHROME:-/Applications/Google Chrome.app/Contents/MacOS/Google Chrome}" || true)"
  [ -n "$chrome" ] || { echo "no Chrome found (set CHROME=..., or SKIP_PDF=1 and do not commit)" >&2; exit 1; }
fi
work="$(mktemp -d)"  # one Chrome profile + a space-free copy of each page for the file:// URL
trap 'rm -rf "$work"' EXIT

mkdir -p api/html api/pdf api/docx
for base in "${docs[@]}"; do
  md="api/md/$base.md"
  sum="$( (cat "$md" scripts/api_docs.css "$0"; echo "pdf=${chrome:+1}") | shasum -a 256 | cut -c1-16)"
  outs=("api/html/$base.html")
  [ -n "$chrome" ] && outs+=("api/pdf/$base.pdf")
  case "$base" in *-vi) outs+=("api/docx/$base.docx") ;; esac
  missing=0
  for o in "${outs[@]}"; do [ -f "$o" ] || missing=1; done
  if [ "$missing" = 0 ] && grep -qx "$base $sum" "$hashes"; then
    echo "unchanged $base"
    continue
  fi

  title="$(head -1 "$md" | sed 's/^# *//')"
  pandoc "$md" -s --embed-resources --metadata title="$title" \
    -c scripts/api_docs.css -o "api/html/$base.html"
  case "$base" in *-vi) pandoc "$md" -o "api/docx/$base.docx" ;; esac
  if [ -n "$chrome" ]; then
    cp "api/html/$base.html" "$work/page.html"
    rm -f "api/pdf/$base.pdf"
    "$chrome" --headless --disable-gpu --no-pdf-header-footer --user-data-dir="$work/profile" \
      --print-to-pdf="$PWD/api/pdf/$base.pdf" "file://$work/page.html" 2>"$work/chrome.log" \
      || { echo "PDF failed for $base:" >&2; cat "$work/chrome.log" >&2; exit 1; }
    [ -s "api/pdf/$base.pdf" ] || { echo "PDF not written for $base" >&2; exit 1; }
  fi
  grep -v "^$base " "$hashes" > "$work/hashes" || true
  echo "$base $sum" >> "$work/hashes"
  sort "$work/hashes" > "$hashes"
  echo "built $base"
done
