#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
[[ $# == 0 ]] || {
  echo 'Usage: start_colocated.sh' >&2
  exit 2
}
bash start_worker.sh 0 colocated
bash start_worker.sh 1 colocated
