# traffic-ai site update kit

This folder updates the traffic-ai API on an offline server, inside the Docker container
that already runs it. It changes only the Python code (plus a small settings file); the
image, model weights, volumes and run flags stay as they are. Every step checks itself,
and a failed update puts the old code back by itself.

`VERSION` says which build this is.

## 1. Get the folder onto the server

The server needs only Docker and basic shell commands. No unzip, tar, python or
sha256sum: Docker and the API container unpack and check the files themselves. Do not zip
the folder; copy it as a folder.

Copy the whole folder unchanged: Drive → USB stick → Windows PC. Then, in PowerShell on
that PC:

```powershell
scp -r .\traffic-ai-site-XXXX <user>@<server>:~/
```

## 2. On the server

```bash
cd ~/traffic-ai-site-XXXX
bash site.sh check      # read-only. Must end with ">>> READY"
bash site.sh apply      # about 1-3 minutes. Must end with ">>> DONE"
bash site.sh probe      # optional, ~2 min: GPU memory report in reports/
```

`apply` and `rollback` keep running in the background if the SSH connection drops; just
reconnect and run `bash site.sh status`. If an `apply` was cut off halfway (power, kill), run
`bash site.sh apply` again: it first puts the old code back, then installs cleanly.

That's all. If `apply` fails at any step, it says so and restores the old code
itself (`>>> ROLLED BACK`). The API keeps running the old version, and nothing else is needed on site.

To undo a successful update later:

```bash
bash site.sh rollback
```

## 3. Bring back

The `logs/` folder, and `reports/` if you ran the probe. Both are small text files.

## If it says...

| Message | Do this |
|---|---|
| `docker needs root here` | `sudo bash site.sh check` (then `sudo` for apply too) |
| `kit files are damaged` | Copy the folder again from the USB stick |
| `API container not found` | The API is not a Docker container on port 7862. Bring back `logs/`; do not improvise |
| `several containers publish 7862` | `CONTAINER=<name> bash site.sh check` with the right name from the list it printed |
| `new code fails to import` | The image lacks a package this version needs. Nothing changed; bring back `logs/` |
| `$'\r': command not found` | The file got Windows line endings: `sed -i 's/\r$//' site.sh` |
| `API container not found` + a survey | The API is not a Docker container here. The survey shows how it runs (process, folder, boot lines); bring back `logs/` |
| `[NOTE] no restart policy` | After a reboot the API stays down unless a boot script starts it. Fine if the box has one; otherwise ask for `--restart unless-stopped` |
| `started with --rm` | `apply` refuses: Docker would delete the container (and the update) when it stops |
| `ROLLBACK DID NOT COME BACK HEALTHY` | `bash site.sh rollback`, then `docker logs --tail 100 <container>`; bring back both |

## Good to know

- The update lives inside the container. A `docker restart` or reboot keeps it, but
  re-creating the container from its image (`docker rm` + `docker run`, or
  `docker compose up` after changing compose) brings back the old code. Then just run
  `bash site.sh apply` again.
- Settings are in `runtime.env` next to `main.py` (models unload after 60 s idle).
  An env var set on the container itself always wins over that file.
- Backups of the replaced code are in `backups/`, one folder per apply.
