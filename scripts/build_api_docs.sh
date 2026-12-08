#!/usr/bin/env bash
# Rebuild the derived API docs from their Markdown sources (the .md files are the source of truth):
#   api/*.md            -> api/html/*.html   (standalone, one file each, opens offline)
#   api/ocr-bien-so-*-vi.md -> .docx          (Vietnamese handoff copies)
# Run after any edit under api/. Needs pandoc (brew install pandoc).
set -euo pipefail
cd "$(dirname "$0")/.."

mkdir -p api/html
for md in api/traffic-ai-QUICKREF.md api/traffic-ai-API.md api/traffic-ai-POSTMAN.md \
          api/ocr-bien-so-QUICKREF-vi.md api/ocr-bien-so-API-vi.md api/ocr-bien-so-POSTMAN-vi.md; do
  base="$(basename "$md" .md)"
  title="$(head -1 "$md" | sed 's/^# *//')"
  pandoc "$md" -s --embed-resources --metadata title="$title" \
    -c scripts/api_docs.css -o "api/html/$base.html"
  case "$base" in *-vi) pandoc "$md" -o "api/$base.docx" ;; esac
  echo "built $base"
done
