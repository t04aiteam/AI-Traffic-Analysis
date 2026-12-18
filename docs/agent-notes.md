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
- site.sh after a write: set `WROTE=1` before the write (then `die` says "HAD changed"), or call `changed "<reason>"`. Find containers by host port (`port_owners`: `.HostConfig.PortBindings` HostPort; `docker ps --filter publish=N` matches the CONTAINER port) and always `docker inspect --type container` (an image named like a removed container answers an untyped inspect). `docker exec` fails in a stopped or restarting container: restores start it first (`until_running`). A container is never found once stopped; `need_api` adopts a pending or complete backup for it (`adopt_docker_backup`). In Docker mode the probe cannot see GPU PIDs from inside, so `site.sh probe` passes `--gpu-from-host` and sums host `nvidia-smi` rows of the `docker top` PIDs (2026-12-17).
- The c09 image was built with `pip install -r requirements.txt` (unpinned), not uv.lock; the build's `PACKAGES OK` compares uv.lock files, so the on-site import gate is the real package check.
