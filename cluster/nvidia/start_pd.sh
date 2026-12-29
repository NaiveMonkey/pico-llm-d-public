#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
[[ $# == 0 ]] || {
  echo 'Usage: start_pd.sh' >&2
  exit 2
}
bash start_worker.sh 0 prefill
bash start_worker.sh 1 decode
