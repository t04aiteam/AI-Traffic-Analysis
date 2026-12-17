#!/usr/bin/env bash
# Deploy the committed HEAD's API code to box 222 as a thin layer over the CPU base image.
#
#   deploy/box222/deploy.sh stage     # run traffic-ai-stage on :7863 (prod untouched)
#   deploy/box222/deploy.sh promote   # replace traffic-ai-7862 on :7862, roll back if unhealthy
#   deploy/box222/deploy.sh unstage   # remove the staging container
#   DEPLOY_ACCEPT_NEW_BASE=1 deploy/box222/deploy.sh promote   # promote onto a base image prod was not built on
set -euo pipefail
cd "$(dirname "$0")/../.."

mode="${1:?usage: deploy.sh stage|promote|unstage}"
host="${DEPLOY_HOST:-tnadmin@192.168.103.222}"
base="${DEPLOY_BASE:-traffic-ai:cpu-plate}"
ssh_box() { ssh -o BatchMode=yes "$host" "$@"; }

if [ "$mode" = unstage ]; then
  ssh_box "docker rm -f traffic-ai-stage"
  exit 0
fi

code_paths=(); while IFS= read -r p; do case "$p" in ""|"#"*) ;; *) code_paths+=("$p") ;; esac; done < deploy/code_paths.txt
[ -z "$(git status --porcelain -- "${code_paths[@]}" deploy)" ] || { echo "commit ${code_paths[*]} deploy first" >&2; exit 1; }
sha="$(git rev-parse --short HEAD)"
tag="traffic-ai:cpu-$sha"
dir="nblong-t04/traffic-ai-build-$sha"

base_id="$(ssh_box "docker image inspect -f '{{.Id}}' $base")" || { echo "base image $base is not on the box" >&2; exit 1; }
if [ "$mode" = promote ]; then
  running_base_id="$(ssh_box "docker inspect -f '{{index .Config.Labels \"traffic-ai.base-id\"}}' traffic-ai-7862 2>/dev/null" || true)"
  if [ -n "$running_base_id" ] && [ "$running_base_id" != "$base_id" ] && [ "${DEPLOY_ACCEPT_NEW_BASE:-}" != 1 ]; then
    echo "base image $base is $base_id; the running container was built on $running_base_id. Check the base, then DEPLOY_ACCEPT_NEW_BASE=1 to build on it" >&2
    exit 1
  fi
fi

git archive --format=zip -o "${TMPDIR:-/tmp}/traffic-ai-$sha.zip" HEAD "${code_paths[@]}" deploy/box222/Dockerfile
ssh_box "mkdir -p ~/$dir"
scp -q "${TMPDIR:-/tmp}/traffic-ai-$sha.zip" "$host:$dir/src.zip"
ssh_box "cd ~/$dir && rm -rf ctx && mkdir ctx && cd ctx && python3 -c 'import zipfile; zipfile.ZipFile(\"../src.zip\").extractall()' \
  && docker build -q -f deploy/box222/Dockerfile --build-arg BASE=$base --build-arg BASE_ID=$base_id -t $tag ."

run_flags="--restart unless-stopped --cpus 8 --memory 8g -v traffic-ai-7862-models:/home/traffic \
  -e PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK=True -e CUDA_VISIBLE_DEVICES="

wait_healthy() {
  ssh_box "for i in \$(seq 1 60); do curl -sf -m 3 localhost:$1/health >/dev/null && exit 0; sleep 3; done; exit 1"
}

if [ "$mode" = stage ]; then
  ssh_box "docker rm -f traffic-ai-stage >/dev/null 2>&1; docker run -d --name traffic-ai-stage -p 7863:7862 $run_flags $tag"
  if wait_healthy 7863; then
    echo "staged $tag on :7863"
    exit 0
  fi
  echo "staged $tag on :7863 is unhealthy (docker logs traffic-ai-stage on the box)" >&2
  exit 1
fi

promoted=0
restore_previous_unless_promoted() {
  local status=$?
  trap - EXIT
  [ "$promoted" = 1 ] && exit "$status"
  echo "rolling back to traffic-ai-7862-prev" >&2
  ssh_box "if docker inspect traffic-ai-7862-prev >/dev/null 2>&1; then docker rm -f traffic-ai-7862 >/dev/null 2>&1; docker rename traffic-ai-7862-prev traffic-ai-7862; fi && docker start traffic-ai-7862" \
    || echo "ROLLBACK FAILED: traffic-ai-7862 is down; docker rename traffic-ai-7862-prev traffic-ai-7862 && docker start traffic-ai-7862 on the box" >&2
  exit "$((status == 0 ? 1 : status))"
}

if [ "$mode" = promote ]; then
  trap 'restore_previous_unless_promoted' EXIT
  ssh_box "docker rm -f traffic-ai-7862-prev >/dev/null 2>&1; \
    docker stop traffic-ai-7862 && docker rename traffic-ai-7862 traffic-ai-7862-prev"
  ssh_box "docker run -d --name traffic-ai-7862 -p 7862:7862 $run_flags $tag" || { echo "docker run failed" >&2; exit 1; }
  wait_healthy 7862 || { echo "unhealthy" >&2; exit 1; }
  promoted=1
  echo "promoted $tag on :7862 (previous kept stopped as traffic-ai-7862-prev)"
  exit 0
fi
echo "unknown mode: $mode" >&2
exit 2
