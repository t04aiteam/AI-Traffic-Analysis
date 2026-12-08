# DEVLOG · AI-Traffic-Analysis

## Open ideas
- [ ] Real street-scene set with hand-labelled plates for `/predict/plates/auto` (the andan/ninhloc set is customer data: only plate-found rates are measured, not correctness)
- [ ] `/predict/plates/auto` latency: close-ups run vehicle det + whole-image PP-OCR (~10 s alone, median 31 s at 3 concurrent on 8 CPUs); scene-routed images that fall back run both readers
- [ ] Skip the whole-image fallback at ≥3 vehicles: 0/208 close-ups had ≥3 (max 2), 5/6 overhead frames did; saves 5-10 s per overhead miss
- [ ] `reason` on empty reads (`no_plate_box` / `plate_too_small` below ~40 px wide / `unreadable`) so the app can ask for a closer photo
- [ ] Overhead frames: get full-resolution source frames instead of screen captures; plates at 7-30 px can't be read by any OCR

## Rejected
- 2026-11-26: Pad close-ups 2-3x before plate detection · 32/45 vs 45/45 for whole-image OCR + cleaning, and adds stray digits
- 2026-11-26: Ask API users to shrink images before upload · users won't do it; the fix belongs server-side

## Log

### 2026-12-07 · `/predict/plates/auto`: one endpoint, image type auto-detected [done]
- **Goal:** integrator's app lets users upload any plate photo without choosing close-up / scene / burst; API picks the reader. Outcome measured: plate exact-match on the 45 front views, plate-found rate on scenes, 0 confident wrong reads
- **Design** (`utils/plate_router.py`): vehicle detector picks the first reader (vehicle → plate detection + crop OCR, none → whole-image OCR); empty read falls back to the other. `same_plate=true` fuses N crops. Zips accepted; videos/undecodable files get per-file `error` items. Replaces the pinned "detect plate first" idea: detect-first on 45 close-ups = 44 empty + 1 wrong (`scripts/compare_detect_vs_whole.py`)
- **Staging eval 1 (463aeb7) FAIL:** 32.1.jpg returned `33O10110` (want `19CD23456`): vehicle detector fired on the close-up, plate detector boxed the `330mm` label, fast-plate-ocr hallucinated a plate at 0.51. Fix: `read_plate` takes fast-plate-ocr alone only at ≥ 0.9 (regression tests in `tests/test_plate_router.py`). Eval itself graded 6/45 (bare names vs relative NFC paths, NN ground truth empty) → fixed + `tests/test_eval_ground_truth.py`
- **Staging eval 2 (430ba05) PASS** (`evals/plates_auto/stage_430ba05.csv`): front views 45/45 exact, 0 wrong. lipla close-ups 168: routed closeup 132 / scene 35 / error 1, plate found 50 (rest are `.2`/`.3`/`.4` back/emblem shots, as before). Scenes 120 (andan 60 + ninhloc 60, redacted): plate found 114/120, routed scene 39 / closeup 81 (vehicle detector at 0.6 misses tight camera shots; whole-image OCR still reads them). Median 31 s close-up / 20 s scene at 3 concurrent requests
- **Routing share is reported, not gated:** the vehicle detector fires on 35/168 close-ups and misses 81/120 camera shots, yet the fallback reads them; what callers see is the plate, so the gate is exact/wrong + plate-found
- **Open:** 1.2TL.jpg came back `error` (could not decode) once in 288 requests, 0.2 s; not reproduced in 6 concurrent retries, no OOM (peak 3.2 GB / 8 GB). Undecodable uploads are now logged with byte count
- **Deploy:** `deploy/box222/deploy.sh stage|promote|unstage` (thin code layer over `traffic-ai:cpu-plate`, rollback container kept). Prod `traffic-ai-7862` = `traffic-ai:cpu-d3902f7`, old one stopped as `traffic-ai-7862-prev`. Smoke on 192.168.103.222:7862: 1.1TL → `51A01234`, 32.1 → `19CD23456` (fallback), 26.1 → `19636NN01`, CSV upload → 400, multiframe unchanged
- **Tests:** 36 → 55 passing (+6 router, +3 read_plate, +8 endpoint, +2 eval GT); same 4 pre-existing failures (test_batch_endpoint ×2, test_fusion_client ×2)
- **2026-12-08 overhead frames** (`data/overhead-frames`, 6 screenshots, redacted, `evals/plates_auto/overhead_prod.csv`): plate found 1/6 on prod, 0 HTTP errors, all routed scene (2-20 vehicles). `scripts/diag_plates_auto.py` (numbers + D/L masks only, never text) per miss: 4 images have plate boxes 7-30 px wide (13x8, 15x9, 16x10...), too few pixels for 7-10 characters; the plate detector also boxes 1-3 plates for 2-20 vehicles. 1 image (jtfi) has a 75x22 plate both engines read as all digits (`DDD-DDD.DD`, PP-OCR 0.96): the series letter is read as a digit, regex rejects it, so no wrong plate is returned. Misses cost 6-16 s because the whole-image fallback also runs
- **Same 6 frames, every plate pipeline** (`scripts/compare_endpoints_masked.py`, `evals/plates_auto/overhead_endpoints_prod.csv`): `/predict/plates/auto` 1/6, `/predict/batch?format=json` 1/6 (same image; 66 of 67 vehicles `nan`), `/predict/plates/multiframe` 0/6 (whole-image OCR mixes in on-screen overlay text, incl. CJK). No endpoint reads the other 5. `/predict/plates/batch` and `/predict/frame` share the detector/OCR of auto and batch, so not run separately

### 2026-11-27..2026-12-02 · Handoff docs + `plate` field [done]
- **Goal:** recipient can call the API from Postman/curl without our help, and gets one usable plate string
- **Docs:** one-page quick reference `api/traffic-ai-QUICKREF.md` + `ocr-bien-so-QUICKREF-vi.{md,docx}` (~800 words vs ~2460 for the full API doc) with a "what to send where" table and accepted formats; Vietnamese docs + Postman collection renamed `ocr-bien-so-*`, collection display name "OCR biển số"; all API docs point at `10.8.0.16:7862`; links to the undeployed fusion sidecar doc removed; `-vi` suffix standardised here and in the YOLO repo (85 `-vi` vs 9 `.vi` across repos)
- **`plate` field** (`utils/plate_text.py`): `/predict/plates/multiframe` and `/predict/plates/video` return `plate` = PP-OCR text with `NNNmm` labels and separators removed, else fast-plate-ocr's, else `""`. Raw `fast`/`ppocr` unchanged. Eval `scripts/eval_plate_text.py` on the 45 recorded front-view outputs: 45/45. Tests 22 -> 36 passing (same 4 pre-existing failures in test_batch_endpoint / test_fusion_client). Live: 1.1TL.jpg -> `51A01234`, 2.1.jpg -> `19CD01234`
- **Smoke test, all 10 endpoints live:** all 200, bad `engine`/`format` -> 400. `/fuse?engine=eott` returns a fixed 264x88 binarised plate (now documented)
- **Deploy:** image `traffic-ai:cpu-plate` on box 222, same run flags as before
- **Known gaps:** fast-plate-ocr drops the last digit on 10-char NN plates (`plate` prefers PP-OCR, which reads them); overhead-video readings unreliable (`29E1289` vs `2 42932` on one clip)

### 2026-11-26 · Deploy Traffic AI on box 222 (CPU) + OCR speed investigation [done]
- **Goal:** shareable API for still-plate OCR over the c09 VPN at `http://10.8.0.16:7862`
- **Steps:** container `traffic-ai-7862` (image `traffic-ai:cpu-01787c7`) published on `0.0.0.0:7862`; Postman collection + guides point at 10.8.0.16; memory limit 8 GiB -> 24 GiB
- **Result:** small plate crop 1.9s. On `lipla-ocr` photos (median 1.2 MP, max 17.7 MP) one request took 16s / 57s / 240s. 24 GiB only helped the largest (240s -> 172s). Cause: PP-OCRv6 detection runs at full resolution; fast-plate-ocr takes 0.2-0.3s at every size
- **Capped run (960 px det, all 168 `lipla-ocr` images, offline script in the container, API untouched):** 24.0 min total, 8.6s/image avg, max 13.1s; >4MP images avg 7.9s (was 57-240s). Plate-like text read on 36/168; both engines agree on all 34 that fast-plate-ocr read. Misses are mostly not readable plates: `.2` = mirrored back side 1/38, `.3`/`.4` = emblem close-ups with rulers 0/76; `.1` front views 27/38
- **Shipped cap** (`f396168`, image `traffic-ai:cpu-f396168`): live API over VPN 1.1TL.jpg 57s -> 10.6s, 14TLmscah.JPG 240s -> 24.8s, 6.4.JPG 16s -> 15.5s
- **/predict/plates/batch on all 168 (one request):** 310s total (~1.8s/image incl. 140 MB upload). Plate detector misfires on these close-up plate shots: boxes single characters or half a plate (1.1TL: one box on the `0`, both OCR empty; 2.1: boxes `CD` and `.34`)
- **Experiment, 45 front-view `.1` images (solutions 1+2):** text cleaning (drop `NNNmm`, keep VN plate shape incl. `19-636-NN-01`) on whole-image OCR: 45/45 plate read by both engines, engines agree 43/45 (2 diffs: fast-plate-ocr drops a digit on NN-012/NN-345, PP-OCR correct). Plate detection: pad 1x 1/45, 2x 18/45, 3x 32/45 (adds a stray digit on 17.1, 18.1). Whole image + cleaning wins; padding not worth shipping. Earlier 27/38 front-view count was low because the regex missed NN plates
- **Next:** plate-JSON endpoint (Open ideas) needs a whole-image fallback when the plate fills the frame
