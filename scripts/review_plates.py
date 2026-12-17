"""Build a local review page of /predict/plates/auto readings for a person to check.

For customer images (andan, ninhloc): the plate text goes only into the output folder,
which stays on this machine and out of git. Stdout prints counts only, so an AI agent
running this never sees the text (company data rule).

The page shows, per image: the image with the plate box drawn, each plate box enlarged,
the `plate` the API returned, and both engines' raw text. Mark each row Correct / Wrong /
Unsure (type the true plate when wrong), then press "Download CSV". Grade the CSV with
`scripts/grade_plate_review.py`, which also prints counts only.

Usage (same 120 images as the 2026-12-07 staging eval):
  uv run scripts/review_plates.py --url http://192.168.103.222:7862 \
      --set andan=/Volumes/Crucial/AI/DATASETS/LIPLA/data/adnl/andan --cap andan=60 \
      --set ninhloc=/Volumes/Crucial/AI/DATASETS/LIPLA/data/adnl/ninhloc --cap ninhloc=60 \
      --out ~/Downloads/plate-review
  open ~/Downloads/plate-review/review.html
"""

import argparse
import html
import json
import pathlib
import sys
from concurrent.futures import ThreadPoolExecutor

import cv2
import httpx

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from eval_plates_auto import collect, nfc, parse_caps  # noqa: E402

_PAGE = """<!doctype html><meta charset="utf-8"><title>Plate review</title>
<style>
body{font:14px system-ui,sans-serif;margin:16px;background:#fafafa}
table{border-collapse:collapse;width:100%}
td,th{border:1px solid #ccc;padding:6px;vertical-align:top;background:#fff}
th{position:sticky;top:0;background:#eee}
.plate{font:bold 20px ui-monospace,monospace}
.raw{font:12px ui-monospace,monospace;color:#555;white-space:pre-wrap}
img.full{max-width:420px}
img.crop{display:block;margin-bottom:4px;image-rendering:pixelated;max-width:360px}
tr.correct td{background:#eaf7ea} tr.wrong td{background:#fbeaea} tr.unsure td{background:#fff7e0}
#bar{position:sticky;top:0;z-index:2;background:#fafafa;padding:8px 0}
</style>
<div id="bar"><b>__N__ images</b> · <span id="tally"></span>
 · <button onclick="dl()">Download CSV</button>
 · keys on a focused row: <b>c</b> correct, <b>w</b> wrong, <b>u</b> unsure</div>
<table><tr><th>#</th><th>image</th><th>plate boxes (enlarged)</th><th>API plate</th>
<th>raw OCR</th><th>your check</th></tr>
__ROWS__
</table>
<script>
const KEY='plate-review:'+location.pathname;
const saved=JSON.parse(localStorage.getItem(KEY)||'{}');
function rows(){return [...document.querySelectorAll('tr[data-id]')]}
function save(){const s={};rows().forEach(r=>{s[r.dataset.id]={v:r.querySelector('select').value,
 t:r.querySelector('input').value}});localStorage.setItem(KEY,JSON.stringify(s));tally()}
function paint(r){r.className=r.querySelector('select').value}
function tally(){const c={correct:0,wrong:0,unsure:0,'':0};rows().forEach(r=>c[r.querySelector('select').value]++);
 document.getElementById('tally').textContent=`correct ${c.correct} · wrong ${c.wrong} · unsure ${c.unsure} · unchecked ${c['']}`}
rows().forEach(r=>{const s=saved[r.dataset.id];if(s){r.querySelector('select').value=s.v;r.querySelector('input').value=s.t}
 paint(r);r.tabIndex=0;r.querySelector('select').onchange=()=>{paint(r);save()};r.querySelector('input').oninput=save;
 r.onkeydown=e=>{if(e.target.tagName==='INPUT')return;const m={c:'correct',w:'wrong',u:'unsure'}[e.key];
 if(m){r.querySelector('select').value=m;paint(r);save();(r.nextElementSibling||r).focus()}}});
tally();
function q(s){return '"'+String(s).replace(/"/g,'""')+'"'}
function dl(){const lines=['set,image,api_plate,check,true_plate'];rows().forEach(r=>lines.push(
 [r.dataset.set,r.dataset.image,r.dataset.plate,r.querySelector('select').value,r.querySelector('input').value].map(q).join(',')));
 const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([lines.join('\\n')],{type:'text/csv'}));
 a.download='plate-review-checked.csv';a.click()}
</script>"""


def read_one(client: httpx.Client, url: str, path: pathlib.Path) -> dict:
    """Send one image to /predict/plates/auto.

    Args:
        client: shared HTTP client.
        url: API base URL.
        path: image path.

    Returns:
        The image's result item, or {"type": "error", "error": ...} on an HTTP failure.
    """
    try:
        r = client.post(
            f"{url}/predict/plates/auto",
            files={"files": (path.name, path.read_bytes())},
        )
        r.raise_for_status()
        return r.json()["results"][0]
    except httpx.HTTPError as e:
        return {"type": "error", "error": type(e).__name__, "plate": "", "plates": []}


def write_media(path: pathlib.Path, item: dict, out: pathlib.Path, stem: str) -> tuple:
    """Save a downscaled copy with plate boxes drawn, plus each plate box enlarged.

    Args:
        path: source image.
        item: API result item.
        out: output folder.
        stem: unique file stem for this image.

    Returns:
        (full-image file name, list of crop file names), relative to out.
    """
    img = cv2.imread(str(path))
    if img is None:
        return "", []
    crops = []
    full = img.copy()
    for i, p in enumerate(item.get("plates") or []):
        b = p.get("bbox")
        if not b:
            continue
        x1, y1, x2, y2 = b["x1"], b["y1"], b["x2"], b["y2"]
        crop = img[max(y1 - 4, 0) : y2 + 4, max(x1 - 4, 0) : x2 + 4]
        if crop.size:
            scale = max(1, min(8, 240 // max(crop.shape[1], 1)))
            name = f"{stem}_box{i}.png"
            cv2.imwrite(
                str(out / name),
                cv2.resize(
                    crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST
                ),
            )
            crops.append(name)
        cv2.rectangle(
            full, (x1, y1), (x2, y2), (0, 0, 255), max(2, img.shape[1] // 400)
        )
    s = 840 / max(full.shape[1], 1)
    if s < 1:
        full = cv2.resize(full, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    name = f"{stem}.jpg"
    cv2.imwrite(str(out / name), full, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return name, crops


def row_html(n: int, label: str, key: str, item: dict, full: str, crops: list) -> str:
    """Render one table row.

    Args:
        n: 1-based row number.
        label: set name (andan / ninhloc).
        key: image path relative to its set folder.
        item: API result item.
        full: annotated image file name.
        crops: enlarged plate box file names.

    Returns:
        HTML for one <tr>.
    """
    e = html.escape
    plate = item.get("plate", "")
    raw = "\n".join(
        f"box{i} fast={p['fast']['text']!r} ({p['fast']['confidence']:.2f})  "
        f"ppocr={p['ppocr']['text']!r} ({p['ppocr']['confidence']:.2f})"
        for i, p in enumerate(item.get("plates") or [])
    )
    meta = f"type={item.get('type')} fallback={item.get('fallback')} vehicles={item.get('vehicles')}"
    if item.get("error"):
        meta += f" error={item['error']}"
    return (
        f'<tr data-id="{n}" data-set="{e(label)}" data-image="{e(key)}" data-plate="{e(plate)}">'
        f"<td>{n}</td><td>{e(label)}/{e(key)}<br>"
        + (
            f'<a href="{e(full)}"><img class="full" src="{e(full)}" loading="lazy"></a>'
            if full
            else ""
        )
        + "</td><td>"
        + "".join(f'<img class="crop" src="{e(c)}" loading="lazy">' for c in crops)
        + f'</td><td class="plate">{e(plate) or "—"}</td>'
        f'<td class="raw">{e(meta)}\n{e(raw)}</td>'
        '<td><select><option value="">unchecked</option><option value="correct">correct</option>'
        '<option value="wrong">wrong</option><option value="unsure">unsure</option></select><br>'
        '<input placeholder="true plate if wrong" size="14"></td></tr>'
    )


def main() -> None:
    """Read every image, write review.html + readings.json into --out, print counts only."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--set", action="append", required=True, help="name=folder")
    ap.add_argument("--cap", action="append", default=[], help="name=N: sample N images of that set")
    ap.add_argument("--out", required=True, type=pathlib.Path)
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    out = a.out.expanduser()
    out.mkdir(parents=True, exist_ok=True)
    todo = collect(a.set, 0, parse_caps(a.cap))
    print(f"{len(todo)} images -> {a.url}", flush=True)
    with httpx.Client(timeout=600) as client, ThreadPoolExecutor(a.workers) as pool:
        items = list(pool.map(lambda t: read_one(client, a.url, t[2]), todo))
    rows, dump = [], []
    for n, ((label, root, path), item) in enumerate(zip(todo, items), 1):
        key = nfc(path.relative_to(root).as_posix())
        full, crops = write_media(path, item, out, f"{n:04d}")
        rows.append(row_html(n, label, key, item, full, crops))
        dump.append({"set": label, "image": key, "path": str(path), "result": item})
    (out / "readings.json").write_text(json.dumps(dump, ensure_ascii=False, indent=1))
    (out / "review.html").write_text(
        _PAGE.replace("__N__", str(len(rows))).replace("__ROWS__", "\n".join(rows))
    )
    found = sum(bool(i.get("plate")) for i in items)
    errors = sum(i.get("type") == "error" for i in items)
    print(f"plate returned {found}/{len(items)}, errors {errors}")
    print(f"review page: {out / 'review.html'}")


if __name__ == "__main__":
    main()
