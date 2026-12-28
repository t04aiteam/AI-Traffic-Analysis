# deploy/carry: offline updates for c09 in the carry layout

A carry is one zip a person takes to the air-gapped c09 server: `<name>/README.txt`,
`README-vi.txt` and `kit/`. The contract (layout, the six `bash kit/run.sh` commands, the
rehearsal log, the checker) lives in the `carry` skill; `carry.conf` tells it how this repo
does each step. The work on the server is `deploy/site/site.sh`, shipped as `kit/site.sh`.

```bash
bash deploy/carry/build.sh <base> [<head>]   # dist/<name>/kit/ + logs/<name>.build.log (PACKAGES OK)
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
  pinned, at an accepted version, in `<base>`'s `uv.lock`. `onnxruntime-gpu` is the exception: without it fast-plate-ocr
  runs on the CPU, so the build logs `OPTIONAL` and goes on. On site, `apply` also imports the
  new code with the API's own python before it touches anything.
- **Rehearsal.** Box 222 runs other people's production: the rehearsal reads only the prod
  container's image name, copies its model volume read-only, runs `carry-rehearse-traffic-ai`
  on a loopback port, and removes the container, volume and folder at the end.
- **Probe on site.** `untested.txt` (and `untested-vi.txt`) list what the rehearsal box can't
  show; they become the rehearsal log's `UNTESTED` lines and the READMEs' "Probe on site".
- Logs in `logs/` are committed: they are the record of what went to the site.
