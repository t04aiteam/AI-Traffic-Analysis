# deploy/carry: offline updates for c09 in the carry layout

A carry is one zip a person takes to the air-gapped server C09-SVR-AI-03, where the API is a plain
program started by hand (no Docker; read there on 2026-12-30, running 4b27a9a): `<name>/README.txt`,
`README-vi.txt` and `kit/`. The contract (layout, the six `bash kit/run.sh` commands, the
rehearsal log, the checker) lives in the `carry` skill; `carry.conf` tells it how this repo
does each step. The work on the server is `deploy/site/site.sh`, shipped as `kit/site.sh`.

```bash
bash deploy/carry/build.sh <base> [<head>]   # dist/<name>/kit/ + logs/<name>.build.log (PACKAGES OK); fetches the wheels once
bash deploy/carry/rehearse.sh <name>         # a copy of AI-03 in Docker on this Mac: update, undo, SSH drop, kill, systemd, reboot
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
- **GPU package.** `wheel-<id>.conf` pins each wheel a carry brings (`WHEELS` in `carry.conf`), its sha256 and what it
  needs: onnxruntime-gpu 1.27.0 for CUDA 13 (`cp312-cu13`) and 1.26.0 for CUDA 12 (`cp312-cu12`), both for Python 3.12,
  x86_64, glibc 2.28; 497 MB together. `build.sh` keeps them in `.cache/wheels/` (untracked). A wheel is a zip that holds two
  folders to copy and nothing to run, so the server needs no pip: `pack_wheel.sh` checks every file against the wheel's
  own RECORD, refuses links and any path outside the two folders, and packs them as one tar, which ships in
  `kit/wheels/` beside `<id>.conf`. The three `.onnx` samples of the wheel's documentation stay out, because a carry
  brings no model files.
  - On site `kit/gpu_package.py` reads what the API's python has and takes the package for the CUDA version its torch is built
    for. `apply` installs it after the code update is done and tested, and only when ONNX Runtime there has no
    CUDA support. An image with another Python (3.10, 3.13) gets none.
  - Plain program: the package is unpacked into `.traffic-ai-onnx-<time>/new` in site-packages, and `gpu_trial.py` reads a
    plate with it on the GPU while the API runs. Then `gpu_swap.py` renames the folders, keeps the old ones in
    `.traffic-ai-onnx-<time>/old`, and the API restarts. The steps for a container are in `deploy/site/README.md`.
  - If any of it fails, the old package comes back and the new code stays. The last line of `apply` is
    `>>> GPU PACKAGE INSTALLED` or `>>> GPU PACKAGE NOT INSTALLED: <reason>`; the second is not a failed update.
    `rollback` restores code and package together. A later `uv sync` or `pip install` can remove the package.
  - Untested: the CUDA 13 package, and a read on any real GPU with either package.
- **Without fast-plate-ocr** no version can read a plate, so the update's own test would fail:
  `check` recommends nothing and `apply` stops before a change.
- **Rehearsal.** The kit of 18a96b6 passed a rehearsal in Docker and then left AI-03 down for 21 minutes.
  So `rehearse.sh` now runs the kit on a copy of AI-03 (`rehearse_native.sh`): one container with Ubuntu
  24.04, Python 3.12, a real systemd, real SSH logins (umask 002) and no network; the base's code, models
  and locked packages, with onnxruntime 1.27.0 over onnxruntime-gpu 1.26.0 as on AI-03; the API started by hand, its
  output in an older kit's folder. `check` must print AI-03's own ONNX Runtime line, or the run ends as not true to
  the site. After every step the API must read a plate and the older kit's folder must be unchanged; an API that is
  down is always a FAIL.
  - Steps: check, install, the GPU package refused because there is no GPU (no file may differ), a PaddleOCR read
    with torch told that it has a GPU while Paddle is the CPU build (the kit of 620424e fails here), health, probe,
    rollback, SSH session dropped in an apply, apply killed halfway and run again, the systemd option, a restart
    of the container as the reboot, rollback.
  - `--full` adds the surprises of 2026-12-31 (`rehearse_surprises.sh`, each on a server put back to its first state): API down on
    arrival, a reboot after DONE and in the middle of an apply, the terminal killed after the systemd option was chosen,
    sudo once, a start that needs over 120 s, an API started by cron, an apply killed while the API is stopped, a rollback
    while the service crashes, a full disk. The scenario types the command the kit prints. Without `--full` they are
    `UNTESTED`. A gap the kit is known to have goes in `known_gaps` there and is printed as `KNOWN-GAP`; the list is empty now.
  - `package.sh` refuses a log with any FAIL or without PASS for one of these steps. From its start until its end
    a run replaces the log with a FAIL, so an older good one can't be packed by mistake.
  - `--self-test` puts the `site.sh` of 61d2c0c in the kit and must see AI-03's failure. Run it after
    every change to the rehearsal.
  - The systemd container needs SYS_ADMIN and no seccomp or AppArmor. `rehearse_native.sh` starts it only when Docker
    itself is a desktop VM (OrbStack, Docker Desktop). On a server (`REHEARSE_HOST=...`) an ordinary container runs
    the steps up to the killed apply; the rest is `UNTESTED` there and comes from the run on the Mac.
  - `--gpu cu12` (box 222) and `--gpu cu13` (driver 580 or newer, box c11) run those steps on a card and
    want `fpo_device=cuda`. Both cards are shared: ask first. A round not run on this kit is `UNTESTED`.
  - Packages are installed with the hashes of the base's `uv.lock`. Only torch in `--gpu cu12` has none, because the lock
    has no CUDA 12 build of it.
  - Not like AI-03: sudo asks for no password, the fusion engines are stand-ins (no step uses them), and without a
    GPU round the kit's probe has no card to measure.
  - It makes only `carry-rehearse-native*` containers, image and volume, publishes no port, and removes them
    at the end (`KEEP=1` keeps image and packages: the next run is faster).
- **Rehearsal in Docker.** `rehearse.sh --docker` is the older one, for a server that runs a container
  (`rehearse_docker.sh`, box 222's prod image). No GPU package fits that image, and the kit must say so. It writes
  `<name>.docker.log`, which `package.sh` does not accept.
- **Scratch folders on box 222.** `/dev/shm` is shared with other users and the scripts empty their
  folders with a root container. `/dev/shm/carry-rehearse-py312` is used only when it is a real folder
  (not a link), owned by the current user and mode 0700; the GPU read makes its own with `mktemp -d`.
- **GPU read on box 222.** `gpu_read_222.sh` reads a plate with the CUDA 12 package of a built carry on the RTX 3090.
  It uses the shared card, so it needs a yes first; see its header for time, disk and memory.
- **Probe on site.** `untested.txt` (and `untested-vi.txt`) list what the rehearsal box can't
  show; they become the rehearsal log's `UNTESTED` lines and the READMEs' "Probe on site". An item
  the log no longer calls `UNTESTED` is left out, and the READMEs name each GPU round that passed.
- Logs in `logs/` are committed: they are the record of what went to the site.
