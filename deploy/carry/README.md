# deploy/carry: offline updates for c09 in the carry layout

A carry is one zip a person takes to the air-gapped c09 server: `<name>/README.txt`,
`README-vi.txt` and `kit/`. The contract (layout, the six `bash kit/run.sh` commands, the
rehearsal log, the checker) lives in the `carry` skill; `carry.conf` tells it how this repo
does each step. The work on the server is `deploy/site/site.sh`, shipped as `kit/site.sh`.

```bash
bash deploy/carry/build.sh <base> [<head>]   # dist/<name>/kit/ + logs/<name>.build.log (PACKAGES OK); fetches the wheel once
bash deploy/carry/rehearse.sh <name>         # box 222 scratch container: install, health, rollback, rerun
bash deploy/carry/package.sh <name>          # READMEs from *.txt.in, dist/<name>.zip + .sha256
bash ~/.claude/skills/carry/scripts/verify_carry.sh --repo . dist/<name>.zip
```

`<base>` is the site profile's `INSTALLED_traffic_ai`; `<name>` is
`traffic-ai-update-<base>-to-<head>`. `<head>` picks the code (default `HEAD`); the kit
scripts always come from the working tree, which must be committed.

- **Which code runs.** c09's version is inferred, not read, so `kit/known_code.txt` lists the
  sha256 of every `main.py`, `utils/` and `tracking/**/*.py` file of each commit that changed
  one. The kit installs the paths in `deploy/code_paths.txt` (the same set); the server keeps
  its own tracking weights. `check` and `apply` name the matching commit
  (`kit/identify_commit.py`): the base (or its twin with the same code) goes ahead; another
  commit of this repo gets a warning and the DONE line names that commit; anything else stops
  before a change.
- **Backup and disk.** `apply` stops before the backup unless the kit's disk holds main.py,
  utils/ and tracking/ (weights included) plus 20 MB. A backup that fails halfway is deleted;
  a finished one gets a `COMPLETE` marker, and `rollback` only restores complete backups.
- **Stopped container.** When the container is stopped (new code died at start, or a reboot
  cut an apply off), `rollback` and a resumed `apply` copy the backup into the stopped
  container with `docker cp`, start it, and go on.
- **Packages.** The build stops unless every dependency line new since `<base>` is already
  pinned, at an accepted version, in `<base>`'s `uv.lock`. `onnxruntime-gpu` is the exception: the build logs
  `OPTIONAL` and ships the wheel (next item). On site, `apply` also imports the
  new code with the API's own python before it touches anything.
- **GPU package.** `wheel.conf` pins the one wheel a carry brings (onnxruntime-gpu 1.23.2, 286 MB,
  sha256) and what it needs (Python 3.10, x86_64, glibc 2.28, CUDA 12). `build.sh` keeps it in
  `.cache/wheels/` (untracked) and ships it in `kit/wheels/`. On site `kit/gpu_package.py` reads
  what the API's python has. `apply` installs the wheel only when ONNX Runtime there has no CUDA
  support and every need is met, and only after the code update is done and tested:
  1. pip installs it offline into a side folder (`--no-index --no-deps`), where it must import. pip
     and the import run as the API's user, never as root on its behalf: root only owns the side folder,
     and afterwards gives the finished files the owner of the package they replace and moves them
     (links refused). Root steps use `/bin/sh` and the system PATH, not the container's PATH;
  2. the old `onnxruntime` files go into the same backup as the old code (`backups/<time>/onnx/`);
  3. the folders are swapped, the API restarts, and the test image must be read with
     fast-plate-ocr on the GPU (or on the CPU when the API is set to use the CPU).

  If any step fails, the old package comes back, the new code stays, and the log says
  `>>> GPU PACKAGE NOT INSTALLED` with the reason. `rollback`, a resumed apply and a stopped
  container restore code and package together. A later `apply` tries again when only the package is
  missing. Re-creating the container loses both the code and the package: run the carry again.
  A plain (non-Docker) install is only reported on.
- **Without fast-plate-ocr** no version can read a plate, so the update's own test would fail:
  `check` recommends nothing and `apply` stops before a change.
- **Rehearsal.** Box 222 runs other people's production: the rehearsal reads only the prod
  container's image name, copies its model volume read-only, runs `carry-rehearse-traffic-ai`
  on a loopback port, and removes the container, volume, scratch image and folders at the end.
  The prod image is Python 3.13 on CPU, so `rehearse_py310.sh` makes a Python 3.10 one: heavy
  packages in RAM (3 GB in `/dev/shm`), 60 MB on disk. `CUDA_VERSION=12.6` is set by hand on that
  container only; the kit has no override. `SIMULATED` lines in the log say what this is not.
  The last round installs the package with the API as root and as a user that can write its venv
  (the other rounds: a user that cannot).
- **Scratch folders on box 222.** `/dev/shm` is shared with other users and the scripts empty their
  folders with a root container. `/dev/shm/carry-rehearse-py310` is used only when it is a real folder
  (not a link), owned by the current user and mode 0700; the GPU read makes its own with `mktemp -d`.
- **GPU read on box 222.** `gpu_read_222.sh` reads a plate with this exact wheel on the RTX 3090.
  It uses the shared card, so it needs a yes first; see its header for time, disk and memory.
- **Probe on site.** `untested.txt` (and `untested-vi.txt`) list what the rehearsal box can't
  show; they become the rehearsal log's `UNTESTED` lines and the READMEs' "Probe on site".
- Logs in `logs/` are committed: they are the record of what went to the site.
