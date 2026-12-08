#!/usr/bin/env bash
# Deploy the committed HEAD's API code to box 222 as a thin layer over the CPU base image.
#
#   deploy/box222/deploy.sh stage     # run traffic-ai-stage on :7863 (prod untouched)
#   deploy/box222/deploy.sh promote   # replace traffic-ai-7862 on :7862, roll back if unhealthy
#   deploy/box222/deploy.sh unstage   # remove the staging container
#
# Image tag = traffic-ai:cpu-<short sha>. Run flags match the container created 2026-11-26
# (8 CPUs, 8 GiB, model cache volume, restart unless-stopped). Never touches vatm_*/vnpc*.
# The previous prod container is kept stopped as traffic-ai-7862-prev for rollback:
#   ssh tnadmin@192.168.103.222 'docker rm -f traffic-ai-7862 && docker rename traffic-ai-7862-prev traffic-ai-7862 && docker start traffic-ai-7862'
set -euo pipefail
cd "$(dirname "$0")/../.."

mode="${1:?usage: deploy.sh stage|promote|unstage}"
host="${DEPLOY_HOST:-tnadmin@192.168.103.222}"
base="${DEPLOY_BASE:-traffic-ai:cpu-plate}"

if [ "$mode" = unstage ]; then
  ssh -o BatchMode=yes "$host" "docker rm -f traffic-ai-stage"
  exit 0
fi

[ -z "$(git status --porcelain -- main.py utils deploy)" ] || { echo "commit main.py/utils first" >&2; exit 1; }
sha="$(git rev-parse --short HEAD)"
tag="traffic-ai:cpu-$sha"
dir="nblong-t04/traffic-ai-build-$sha"

# git archive streams committed files only (no AppleDouble ._* junk, no untracked files).
git archive --format=zip -o "${TMPDIR:-/tmp}/traffic-ai-$sha.zip" HEAD main.py utils deploy/box222/Dockerfile
ssh -o BatchMode=yes "$host" "mkdir -p ~/$dir"
scp -q "${TMPDIR:-/tmp}/traffic-ai-$sha.zip" "$host:$dir/src.zip"
ssh -o BatchMode=yes "$host" "cd ~/$dir && rm -rf ctx && mkdir ctx && cd ctx && python3 -c 'import zipfile; zipfile.ZipFile(\"../src.zip\").extractall()' \
  && docker build -q -f deploy/box222/Dockerfile --build-arg BASE=$base -t $tag ."

run_flags="--restart unless-stopped --cpus 8 --memory 8g -v traffic-ai-7862-models:/home/traffic \
  -e PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK=True -e CUDA_VISIBLE_DEVICES="

wait_healthy() {  # $1 = port; models load in 20-40 s
  ssh -o BatchMode=yes "$host" "for i in \$(seq 1 60); do curl -sf -m 3 localhost:$1/health >/dev/null && exit 0; sleep 3; done; exit 1"
}

if [ "$mode" = stage ]; then
  ssh -o BatchMode=yes "$host" "docker rm -f traffic-ai-stage >/dev/null 2>&1; docker run -d --name traffic-ai-stage -p 7863:7862 $run_flags $tag"
  if wait_healthy 7863; then
    echo "staged $tag on :7863"
    exit 0
  fi
  echo "staged $tag on :7863 is unhealthy (docker logs traffic-ai-stage on the box)" >&2
  exit 1
fi

rollback() {
  echo "rolling back to traffic-ai-7862-prev" >&2
  ssh -o BatchMode=yes "$host" "docker rm -f traffic-ai-7862 >/dev/null 2>&1; docker rename traffic-ai-7862-prev traffic-ai-7862 && docker start traffic-ai-7862"
}

if [ "$mode" = promote ]; then
  # Nothing is renamed until this succeeds, so a failure here leaves prod as it was.
  ssh -o BatchMode=yes "$host" "docker rm -f traffic-ai-7862-prev >/dev/null 2>&1; \
    docker stop traffic-ai-7862 && docker rename traffic-ai-7862 traffic-ai-7862-prev"
  # From here prod is down: every failure must roll back explicitly (set -e would skip it).
  if ! ssh -o BatchMode=yes "$host" "docker run -d --name traffic-ai-7862 -p 7862:7862 $run_flags $tag"; then
    echo "docker run failed" >&2
    rollback
    exit 1
  fi
  if wait_healthy 7862; then
    echo "promoted $tag on :7862 (previous kept stopped as traffic-ai-7862-prev)"
    exit 0
  fi
  echo "unhealthy" >&2
  rollback
  exit 1
fi
echo "unknown mode: $mode" >&2
exit 2
