#!/usr/bin/env bash
# Offline update of the traffic-ai API. Start it from the carry folder, always with bash:
#
#   bash kit/run.sh            plan: what runs here, the options, one recommended; asks
#   bash kit/run.sh check      the same findings, no question, no change
#   bash kit/run.sh apply      back up, install, test with an image, roll back by itself
#   bash kit/run.sh rollback   put back the code from the last backup
#   bash kit/run.sh status     running version and health
#   bash kit/run.sh probe      GPU memory while busy and after idle (about 2 min)
#
# Every command ends by writing one results file, kit/results-<host>-<time>.tar.gz: bring it
# home. The work itself is kit/site.sh's; this adds the facts the results file needs.
set -uo pipefail

KITDIR="$(cd "$(dirname "$0")" && pwd)"
CMD="${1:-plan}"
case "$CMD" in
  plan|check|apply|rollback|status|probe) ;;
  *) sed -n '2,9p' "$0" | sed 's/^# \{0,1\}//'; exit 2 ;;
esac
export SITE_ME="bash $0"   # site.sh's advice names this command, not itself

TS="$(date +%Y%m%d-%H%M%S)"
HOST="$(hostname 2>/dev/null || uname -n)"
mkdir -p "$KITDIR/logs"
FACTS="$KITDIR/logs/facts-$CMD-$TS.txt"
facts() {  # $1 = before|after; no secrets: none of these print environments or command lines
  {
    echo "== $1 $CMD $(date '+%F %T')"
    echo "kit: $(head -1 "$KITDIR/CARRY" 2>/dev/null)"
    if command -v sha256sum >/dev/null; then echo "kit id: $(sha256sum "$KITDIR/SHA256SUMS" | cut -d' ' -f1)"
    elif command -v shasum >/dev/null; then echo "kit id: $(shasum -a 256 "$KITDIR/SHA256SUMS" | cut -d' ' -f1)"; fi
    echo "user: $(id 2>/dev/null)"
    echo "disk: $(df -k "$KITDIR" 2>/dev/null | tail -1)"
    if [ "$1" = before ]; then
      echo "os: $(. /etc/os-release 2>/dev/null && echo "$PRETTY_NAME") $(uname -r)"
      missing=""; for t in tar gzip sha256sum python3 flock setsid timeout nvidia-smi crontab systemctl; do
        command -v "$t" >/dev/null || missing="$missing $t"; done
      echo "missing tools:${missing:- none}"
      command -v docker >/dev/null && echo "docker: $(docker info --format '{{.ServerVersion}} storage={{.Driver}} root={{.DockerRootDir}} runtimes={{range $k, $v := .Runtimes}}{{$k}} {{end}}' 2>&1 | head -1)"
    fi
    echo "backups: $(du -sk "$KITDIR"/backups/* 2>/dev/null | tr '\t\n' ' ')"
    echo "nvidia-smi:"
    nvidia-smi 2>&1 | sed 's/^/  /' || true
  } >> "$FACTS" 2>&1
}

facts before
start="$(date +%s)"
bash "$KITDIR/site.sh" "$CMD"
rc=$?
echo "step $CMD exit $rc in $(( $(date +%s) - start )) s" >> "$FACTS"
facts after

# One results file: logs, probe reports, notes. Backups stay here (they are the site's code).
OUT="$KITDIR/results-$HOST-$TS.tar.gz"
items=(logs); for f in reports notes.txt; do [ -e "$KITDIR/$f" ] && items+=("$f"); done
if command -v tar >/dev/null && (cd "$KITDIR" && tar -czf "$OUT" "${items[@]}") 2>/dev/null; then
  echo ""; echo "Results file (bring it home): $OUT"
else
  echo ""; echo "No tar on this server: bring home the folder $KITDIR/logs instead"
fi
exit "$rc"
