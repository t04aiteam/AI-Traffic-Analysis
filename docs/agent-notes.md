# Agent notes

Findings moved here from global memory (2026-12-09). The production port :7862 on box 222 is already in `DEVLOG.md`. Items below were not re-verified.

- Services: main API on :7862, fusion service on :8100 (its own nested venv, `fusion_svc/`).
- Startup is silent for 20 to 40 s while torch, paddle, YOLO and PP-OCRv6 load. Do not treat that as a hang.
- Plate fusion: raw crops beat pre-super-resolution crops. Pre-SR flipped a result from 8 to 0 (the original note does not say which metric) and was about 40x slower.
- Adapters: `mflpr2` takes scale 1; `eott` runs its own native pre-OCR step.
