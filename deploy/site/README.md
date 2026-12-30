# traffic-ai site update kit

This folder updates the traffic-ai API on an offline server. It looks at how the API runs
there, tells you what it can do, recommends one option, and does what you pick. It changes
only the Python code (plus a small settings file); model weights and the way the API is
started stay as they are. Every step checks itself, and a failed update puts the old code
back by itself.

It handles two setups:

- **Docker container** (found by the published port, 7862): the code is copied into the
  running container, which is restarted.
- **Plain program** on the server (found by the port it listens on): its files are swapped
  in place and it is restarted with the same command, folder, user and environment.

`VERSION` says which build this is.

## 1. Get the folder onto the server

The server needs only basic shell commands (and Docker, if the API runs in Docker). No
unzip, tar, python or sha256sum: the API's own python unpacks and checks the files. Do not
zip the folder; copy it as a folder.

Copy the whole folder unchanged: Drive → USB stick → Windows PC. Then, in PowerShell on
that PC:

```powershell
scp -r .\traffic-ai-site-XXXX <user>@<server>:~/
```

## 2. On the server

```bash
cd ~/traffic-ai-site-XXXX
bash site.sh
```

It prints what it found, then numbered options, for example:

```
== Options
  1) Update to 4419cc8: back up the running code, install, test with an image, undo by itself on failure, and make Docker start it again after a reboot   <- recommended
  2) Update to 4419cc8: ... only (after a reboot it stays down unless something else starts it)
  3) Do nothing now

>>> RECOMMENDED: 1, because the update is safe, and today a reboot would leave the API down (no restart policy).
Type a number and press Enter (Enter alone = 1, q = quit):
```

Press Enter for the recommended option, type another number, or `q` to quit. Nothing
changes before you answer. An update takes about 1-3 minutes and must end with `>>> DONE`.

When no option is safe, it says `>>> NO SAFE OPTION` or `>>> NO OPTION I CAN RECOMMEND`
with the reason. Then pick "Do nothing", bring back `logs/`, and ask Claude. If the reason
ends in "Re-run with sudo ..." or "Re-run as that user ...", run that exact command instead.

After updating, run `bash site.sh probe` with no other requests for two idle periods.
For a container, the probe reads GPU memory on the host: every 2 s it sums the host
`nvidia-smi` rows whose PID is one of the container's (`docker top`), while the probe inside
drives two worker cycles. It must show a peak above 0 MiB while busy and 0 MiB when idle; the
timeline is in `reports/probe-*.gpu.txt`. For a plain program, `verified` in `reports/` says it.

The update keeps running in the background if the SSH connection drops; just reconnect and
run `bash site.sh status`. It says `>>> WAIT` while the update runs, and `>>> NOT FINISHED` with the command to run
when an update or a rollback was cut off. Exit 0 with `[ OK ] health` means that no update is running or half done.

To undo a successful update later, run `bash site.sh` and pick "Roll back", or
`bash site.sh rollback`.

If the API is down (after a reboot, for example), run `bash site.sh start`, then `bash site.sh` again. `start`
uses the newest start record: from this kit, from an earlier kit in the home folder, or from the start at boot.
Without a record it looks for the API's folder and runs `.venv/bin/python3 main.py` there. If it finds several
folders, it prints one command for each.

If the API runs but `/health` does not answer, `RESTART=1 bash site.sh start` ends it and starts the same code again.

Other commands: `bash site.sh check` (the same findings and options, no question asked),
`status`, `start`, `apply`, `rollback`, `probe`, and `boot` (only the start-at-boot step, no update:
`BOOT_HOW=systemd bash site.sh boot`, or `BOOT_HOW=cron`).

## 3. Bring back

The `logs/` folder, and `reports/` if you ran the probe. Both are small text files.
Passwords and keys in command lines are masked (`***`) before they are written.

## If it says...

| Message | Do this |
|---|---|
| `docker needs root here` / `Re-run with sudo` | Run the command it prints (`sudo bash site.sh`) |
| `Re-run as that user` | Run the command it prints (`sudo -u <user> bash site.sh`) |
| `kit files are damaged` | Copy the folder again from the USB stick |
| `the API was not found on port 7862` | If it uses another port: `PORT=<port> bash site.sh`. Otherwise bring back `logs/` and ask Claude |
| `several containers publish 7862` | `CONTAINER=<name> bash site.sh` with the right name from the list it printed |
| `its folder ... belongs to someone else` | The API runs as one user from a folder another user owns. Nothing changed; ask Claude |
| `links or not writable by you` | Some files the update would write can't be written. Nothing changed; ask Claude |
| `new code fails to import` | The server lacks a package this version needs. Nothing changed; bring back `logs/` |
| `>>> GPU PACKAGE NOT INSTALLED` | The API is running with the updated code; ONNX Runtime is as before and plates are read on the CPU. The reason is on the same line. For `the GPU is busy now`, run `bash site.sh` again later. Otherwise bring back `logs/` |
| `>>> GPU PACKAGE INSTALLED, BUT NOT SEEN ON THE GPU` | The package is in, but the test read did not run on the GPU. The API still reads plates. Bring back `logs/` |
| `>>> STOPPED: the API is not running` | The API is down. Run the first command it prints: `start` starts the installed code again, `apply` finishes an update that was cut off. `rollback` puts back the old code and package and starts that |
| `>>> WAIT: the API is starting` | Its program runs but has not opened the port yet. Run the same command again in a minute |
| `>>> NOT TESTED WITH AN IMAGE` | The GPU stayed busy for 5 minutes, or was out of memory three times in a row, so no test plate was read. The update stays and the API answers `/health`. Run `bash site.sh apply` later: it only repeats the test |
| `>>> TEST FAILED` | A later `apply` repeated the test, and the installed code did not read the plate. The API still answers `/health`. Bring back `logs/`; `bash site.sh rollback` puts the old code back |
| `>>> NOT DONE` / `API does not answer /health` | The code is installed, but the API does not answer now. Follow the lines below it, in that order: wait, restart, roll back |
| `>>> NOT FINISHED` | An update or a rollback was cut off. Run the command it prints, also when `/health` is OK |
| `>>> START AT BOOT IS NOT SET UP YET` | The update is done, but the SSH session dropped before the last step. Run the command it prints |
| `>>> START AT BOOT IS NOT SET UP:` | The update is fine: do not roll back. Only the start after a reboot is missing, for the reason on that line. Run one of the commands it prints |
| `the GPU lock file ... belongs to ...` | The new code could not load a model. Nothing changed. Run the `sudo` command it prints, then run the kit again |
| `this kit's folder belongs to root` / `you cannot write to ...` | Root copied or unpacked the kit. Run the `cp` command it prints: it goes on from the copy. Nothing changed |
| `the apply did not begin` | The background part ended before its first line. Nothing changed; bring back `logs/` |
| `no disk space left in ...` | Free space on the disk that holds the kit. If it says the result could not be written, run `bash site.sh check` to see what is installed |
| `keeps no file permissions` | The kit runs from a USB stick or a shared drive. Run the `cp` command it prints and start the kit from there. Nothing changed |
| `Run it without sudo` | A plain program is updated as its own user. Run the command it prints. Nothing changed |
| `runs as user ..., and this kit belongs to ...` | Copy the kit to the home folder of the API's user and run it as that user. Nothing changed |
| `... is a link, and root must not write through it` | Delete that link in the kit folder and run the command again. Nothing changed |
| `its files are not the same as before the update` | The API runs again, but someone changed the old package in the meantime. Bring back `logs/` and ask Claude |
| `fast-plate-ocr is not installed` / `does not import` | No version can read plates without it. Nothing changed; ask Claude |
| `started with --rm` | Docker deletes that container when it stops, so an update would not last. Ask Claude |
| `DEPLOYED_VERSION names this kit's version, but ...` | Someone put other code under the version file. `apply` installs this version again when the code is one of this repo's; otherwise it stops and changes nothing |
| `$'\r': command not found` | The file got Windows line endings: `sed -i 's/\r$//' site.sh` |
| `ROLLBACK DID NOT COME BACK HEALTHY` | `bash site.sh rollback`, then bring back `logs/` and ask Claude |
| `not enough disk space for the backup` | Free space on the disk that holds the kit, or copy the kit to a bigger disk. Nothing changed |
| `This step HAD changed the API` | It stopped after it had started to write. If the line above it names a command, run that. Otherwise run `bash site.sh status`. When it says `[ OK ] health` and nothing is left to finish, do not roll back. When it does not, run `bash site.sh rollback`. Then bring back `logs/` and ask Claude |
| `>>> WAIT: an apply or rollback from this kit is still running` | The detached apply or rollback is still working (after an SSH drop). Run `bash site.sh status` again in a few minutes |
| `belongs to another user (an earlier run used sudo)` | Run it the way it prints, with `sudo` |
| `To finish it: ... apply` / `start the container: ... rollback` | The container is stopped after a cut-off update. Run the command it prints |
| `another apply/rollback ... (if none is, delete the folder ...lockdir` | Only after a reboot or a killed run: delete that folder and run again |
| `the systemd service did not come up healthy` | The kit removed the service and the API runs as before. Bring back `logs/` and the output of `journalctl -u traffic-ai-api -n 100` |
| `could not install ... (sudo refused?)` | Wrong password, or your user can't use sudo. The update is fine. Run the command it prints: with the right password, or the one with crontab |
| `already exists and was not written by this kit` | Someone else made a `traffic-ai-api.service`. Nothing changed; ask Claude |
| `without Restart=always` | The API is a service that runs as a normal user and won't restart by itself. Nothing changed; ask Claude |

## Good to know

- Docker: the update lives inside the container. A `docker restart` or reboot keeps it, but
  re-creating the container from its image (`docker rm` + `docker run`, or
  `docker compose up` after changing compose) brings back the old code. Then just run
  `bash site.sh` again.
- Plain program: the kit acts only as the user that runs the API, and only if that user owns
  the API folder. It never acts as root on another user's files or programs. It reports
  whether anything starts the API after a reboot (a crontab `@reboot` line or a systemd
  service, which must be enabled). If nothing does, it offers two ways, best first:
  - **systemd service** `traffic-ai-api.service` (recommended; asks for your sudo password once):
    runs the API as the same user, starts it after a reboot and restarts it after a crash.
    If the service does not come up healthy, the kit removes it and restarts the API as before.
  - **crontab `@reboot` line** (no sudo; only if cron runs): starts it after a reboot, but not
    after a crash. Your other crontab lines are kept.

  Both keep the saved start command in `~/.traffic-ai-boot/`, readable only by that user.
  If the SSH session drops during the update, the crontab line is still added. The service needs your sudo
  password, so it is not; `status` and `check` then print the command for it. A refused password changes nothing: the
  API runs on, and the kit prints the command to try again.
  A service that exists but is not enabled gets the option `sudo systemctl enable`.
  To remove the kit's service: `sudo systemctl disable --now traffic-ai-api` and
  `sudo rm /etc/systemd/system/traffic-ai-api.service`, then start the API by hand.
  Its log is in the same file as before; systemd messages are in `journalctl -u traffic-ai-api`.
- Settings are in `runtime.env` next to `main.py` (requires HTTPX).
  The inference worker exits after 60 idle seconds, releasing CUDA and clearing tracking.
  The next prediction starts a new worker and reloads models.
  An environment variable set on the container or program always wins over that file.
- The GPU is shared with audio-api and chi-ban. Before a model goes onto the GPU, the API takes
  the lock file `/tmp/tts-gpu0.lock` that the other two also use, and checks that the card has
  enough free memory. If it does not, that request gets `503` with `Retry-After: 30` and nothing
  is loaded. `bash site.sh check` says whether the container can see the host's lock file; if
  it cannot, the memory check still works but a load can race the other services. A model
  call stuck for 10 minutes (`GPU_WORKER_TIMEOUT_SECONDS=600`) kills the inference process,
  which frees its GPU memory; that request gets `503` and the next one starts a new process.
- GPU package (only when the kit has a `wheels/` folder): fast-plate-ocr runs on the GPU only with a CUDA
  build of ONNX Runtime. `check` prints what the API has and what `apply` would do. `apply` updates the code
  first, then installs the package that fits the API's Python and torch's CUDA version; it asks nothing extra.
  If the package does not work, the old one comes back, the code update stays and the API keeps running. The
  `>>> GPU PACKAGE ...` line at the end says which. No pip is needed.
  - Plain program: the new package is unpacked into a `.traffic-ai-onnx-...` folder in the API's
    site-packages and reads a test plate on the GPU while the API still runs with the old one. Only then does the kit swap
    the folders by renaming them and restart the API. The old package stays in that folder; `rollback` puts back
    those same files.
  - Docker: root unpacks into `/.traffic-ai-onnx`, the import is tried there as the API's user, and root
    moves the files in. Re-creating the container loses both the code and the package, so run `bash site.sh` again.
  - A later `uv sync` or `pip install` in the API's environment can remove the package. Run `bash site.sh` again.
    `rollback` still goes back to the code from before the update, and prints which version that is.
- Do not delete, move or rename the folders the kit lists at the end: this kit's folder, the old package, and
  an earlier kit's folder when the API still writes its log there (it holds the backup of older code).
- Backups of the replaced code (main.py, utils/, tracking/ with its weights, about 60 MB) are in
  `backups/`, one folder per update; `COMPLETE` marks a finished one. A container that is stopped
  can still be rolled back: the kit copies the backup in and starts it.
