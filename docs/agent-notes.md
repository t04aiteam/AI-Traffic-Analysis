# Agent notes

Findings moved here from global memory (2026-12-09). The production port :7862 on box 222 is already in `DEVLOG.md`. Items below were not re-verified.

- Services: main API on :7862, fusion service on :8100 (its own nested venv, `fusion_svc/`).
- Startup is silent for 20 to 40 s while torch, paddle, YOLO and PP-OCRv6 load. Do not treat that as a hang.
- Plate fusion: raw crops beat pre-super-resolution crops. Pre-SR flipped a result from 8 to 0 (the original note does not say which metric) and was about 40x slower.
- Adapters: `mflpr2` takes scale 1; `eott` runs its own native pre-OCR step.
- Site kit (`deploy/site/site.sh`) testing gotchas, verified 2026-12-15:
  - Non-root `systemctl show` / `is-enabled` print nothing without a D-Bus session; the kit's `unit_prop` falls back to reading the unit file and `*.wants/` links.
  - systemd as PID 1 in Docker on 222 (cgroup v2) needs `--cgroupns=private --tmpfs /run --tmpfs /run/lock --cap-add SYS_ADMIN`, seccomp and apparmor unconfined, and `mount -o remount,rw /sys/fs/cgroup` before `exec /lib/systemd/systemd`; `--privileged` is not needed. That systemd mounts a fresh tmpfs on `/tmp`, so test folders go in `/srv`.
  - apply and rollback always re-run themselves detached (nohup, plus setsid when present); the cron-daemon check reads `ps -e -o comm=`, falling back to `/proc/*/comm`. There are no test switches: `tests/test_site_kit.py` puts a fake `nohup` and `ps` on PATH.
- Code-only deploys (box 222 thin image, c09 carry, site kit) ship exactly the pathspecs in `deploy/code_paths.txt`. A new first-party package the API imports goes in that file; `tests/test_deploy_payload.py` walks main.py's imports and fails otherwise (7a57abb shipped without `tracking/` and could not start, 2026-12-17).
