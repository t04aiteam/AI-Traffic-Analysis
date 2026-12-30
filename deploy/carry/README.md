# deploy/carry: offline updates for c09 in the carry layout

A carry is one zip a person takes to the air-gapped server C09-SVR-AI-03, where the API is a plain
program started by hand (no Docker; read there on 2026-12-30, running 4b27a9a): `<name>/README.txt`,
`README-vi.txt` and `kit/`. The contract (layout, the six `bash kit/run.sh` commands, the
rehearsal log, the checker) lives in the `carry` skill; `carry.conf` tells it how this repo
does each step. The work on the server is `deploy/site/site.sh`, shipped as `kit/site.sh`.

```bash
bash deploy/carry/build.sh <base> [<head>]   # dist/<name>/kit/ + logs/<name>.build.log (PACKAGES OK); fetches the wheel once
bash deploy/carry/rehearse.sh <name>         # a copy of AI-03 on box 222: update, undo, SSH drop, kill, systemd, reboot
bash deploy/carry/package.sh <name>          # READMEs from *.txt.in, dist/<name>.zip + .sha256
bash ~/.claude/skills/carry/scripts/verify_carry.sh --repo . dist/<name>.zip
```

`<base>` is the site profile's `INSTALLED_traffic_ai`; `<name>` is
`traffic-ai-update-<base>-to-<head>`. `<head>` picks the code (default `HEAD`); the kit
scripts always come from the working tree, which must be committed.

- **Which code runs.** The version on a server can differ from the profile (30/12: 4b27a9a, not 6ec8b18), so `kit/known_code.txt` lists the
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
  `OPTIONAL` and ships the package (next item). On site, `apply` also imports the
  new code with the API's own python before it touches anything.
- **GPU package.** `wheel.conf` pins the one wheel a carry brings (onnxruntime-gpu 1.23.2, 286 MB,
  sha256) and what it needs (Python 3.10, x86_64, glibc 2.28, CUDA 12). `build.sh` keeps it in
  `.cache/wheels/` (untracked). A wheel is a zip, and this one holds two folders to copy and nothing
  to run, so the server needs no pip: `pack_wheel.sh` checks every file against the wheel's own
  RECORD, refuses links and any path outside the two folders, and packs them as one tar owned by root,
  which ships in `kit/wheels/` and is listed in `SHA256SUMS`. The three `.onnx` samples of the
  wheel's documentation (1 KB) stay out, because a carry brings no model files. On site
  `kit/gpu_package.py` reads what the API's python has. `apply` installs the package only when ONNX
  Runtime there has no CUDA support and every need is met, and only after the code update is done and
  tested:
  1. root unpacks it into a side folder, `/.traffic-ai-onnx` in the container. Only root can write to
     the container's root folder, so the API's user can read the side folder but not change or move it.
     The import is tried from there, as the API's user. Root runs no python at all;
  2. the old `onnxruntime` files go into the same backup as the old code (`backups/<time>/onnx/`);
  3. root closes the side folder, gives the files the owner of the package they replace, and moves
     them into site-packages by name, never through a link (`mv -T`). The API restarts, and the
     test image must be read with fast-plate-ocr on the GPU (or on the CPU when the API is set to use
     the CPU).

  The API's packages must be in the container itself, not on a volume of their own: a move between
  disks is a copy, which is not safe in a folder another user owns.

  If any step fails, the old package comes back, the new code stays, and the log says
  `>>> GPU PACKAGE NOT INSTALLED` with the reason. `rollback`, a resumed apply and a stopped
  container restore code and package together. A later `apply` tries again when only the package is
  missing. Re-creating the container loses both the code and the package: run the carry again.
  A plain (non-Docker) install is only reported on.
- **Without fast-plate-ocr** no version can read a plate, so the update's own test would fail:
  `check` recommends nothing and `apply` stops before a change.
- **Rehearsal.** The kit of 18a96b6 passed a rehearsal in Docker and then left AI-03 down for 21 minutes.
  So `rehearse.sh` now runs the kit on a copy of AI-03 (`rehearse_native.sh`): one container with Ubuntu
  24.04, Python 3.12, a real systemd, real SSH logins (umask 002) and no network; the base's code, models
  and locked packages; the API started by hand, its output in an older kit's folder. `check` must
  print AI-03's own ONNX Runtime line, or the run ends as not true to the site. After every step the API must
  read a plate and the older kit's folder must be unchanged; an API that is down is always a FAIL.
  - Steps: check, install, health, probe, rollback, SSH session dropped in an apply, apply killed
    halfway and run again, the systemd option, a restart of the container as the reboot, rollback.
  - `--self-test` puts the `site.sh` of 61d2c0c in the kit and must see AI-03's failure. Run it after
    every change to the rehearsal.
  - `--gpu cu12` (box 222) and `--gpu cu13` (driver 580 or newer, box c11) repeat the steps on a card and
    want `fpo_device=cuda`. Both cards are shared: ask first. A round not run on this kit is `UNTESTED`.
  - Not like AI-03: torch is its CPU build outside the GPU rounds, sudo asks for no password, the fusion
    engines are stand-ins (no step uses them), and the kit's GPU probe has no card to measure.
  - It makes only `carry-rehearse-native*` containers, image and volume, publishes no port, and removes them
    at the end (`KEEP=1` keeps image and packages: the next run is faster).
- **Rehearsal in Docker.** `rehearse.sh --docker` is the older one, for a server that runs a container
  (`rehearse_docker.sh`, `rehearse_py310.sh`). It needs a kit with the Python 3.10 package and writes
  `<name>.docker.log`, which `package.sh` does not accept.
- **Scratch folders on box 222.** `/dev/shm` is shared with other users and the scripts empty their
  folders with a root container. `/dev/shm/carry-rehearse-py310` is used only when it is a real folder
  (not a link), owned by the current user and mode 0700; the GPU read makes its own with `mktemp -d`.
- **GPU read on box 222.** `gpu_read_222.sh` reads a plate with the package of a built carry on the RTX 3090.
  It uses the shared card, so it needs a yes first; see its header for time, disk and memory.
- **Probe on site.** `untested.txt` (and `untested-vi.txt`) list what the rehearsal box can't
  show; they become the rehearsal log's `UNTESTED` lines and the READMEs' "Probe on site".
- Logs in `logs/` are committed: they are the record of what went to the site.
