#!/usr/bin/env bash
# Rebuild the derived API docs from their Markdown sources (the .md files are the source of truth):
#   api/*.md            -> api/html/*.html   (standalone, one file each, opens offline)
#   api/ocr-bien-so-*-vi.md -> .docx          (Vietnamese handoff copies)
#   api/html/*.html     -> api/pdf/*.pdf     (printable copies, same styling as the HTML)
# Run after any edit under api/. Needs pandoc (brew install pandoc) and Google Chrome for
# the PDFs (override the binary with CHROME=...; PDFs are skipped with a warning if absent).
set -euo pipefail
cd "$(dirname "$0")/.."

chrome="${CHROME:-/Applications/Google Chrome.app/Contents/MacOS/Google Chrome}"
mkdir -p api/html api/pdf
for md in api/traffic-ai-QUICKREF.md api/traffic-ai-API.md api/traffic-ai-POSTMAN.md \
          api/ocr-bien-so-QUICKREF-vi.md api/ocr-bien-so-API-vi.md api/ocr-bien-so-POSTMAN-vi.md; do
  base="$(basename "$md" .md)"
  title="$(head -1 "$md" | sed 's/^# *//')"
  pandoc "$md" -s --embed-resources --metadata title="$title" \
    -c scripts/api_docs.css -o "api/html/$base.html"
  case "$base" in *-vi) pandoc "$md" -o "api/$base.docx" ;; esac
  if [ -x "$chrome" ]; then
    "$chrome" --headless --disable-gpu --no-pdf-header-footer --user-data-dir="$(mktemp -d)" \
      --print-to-pdf="api/pdf/$base.pdf" "file://$PWD/api/html/$base.html" 2>/dev/null
  else
    echo "warning: no Chrome at $chrome, skipped api/pdf/$base.pdf" >&2
  fi
  echo "built $base"
done
