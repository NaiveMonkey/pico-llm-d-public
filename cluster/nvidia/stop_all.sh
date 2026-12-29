#!/usr/bin/env bash
set -euo pipefail
# Gateway runs in foreground; stop it with Ctrl-C first.
[[ $# == 0 ]] || exit 2
docker info >/dev/null || {
  echo "Docker unavailable" >&2
  exit 1
}
for name in pico-worker-1 pico-worker-0 pico-render; do
  if docker container inspect "$name" >/dev/null 2>&1; then
    [[ $(docker inspect -f '{{index .Config.Labels "pico-llm-d.nvidia"}}' "$name") == true ]] || {
      echo "Refusing to remove unrelated container $name" >&2
      exit 1
    }
    docker rm -f "$name"
  fi
done
