#!/usr/bin/env bash
# Shared launch helpers; source only from NVIDIA entrypoints.
source "$(dirname -- "${BASH_SOURCE[0]}")/common.sh"
: "${READY_TIMEOUT=900}"
[[ $READY_TIMEOUT =~ ^[1-9][0-9]*$ ]] || die 'Invalid READY_TIMEOUT'
# Use repository ID as the served name across renderer, workers and gateway.
SERVED_MODEL_NAME=$MODEL_ID
resolve_revisions() {
  local record
  record=$(
    python3 - "$HF_CACHE_DIR/pico-revisions/$MODEL_PROFILE.json" "$MODEL_ID" "${MODEL_REVISION:-main}" "${TOKENIZER_REVISION:-${MODEL_REVISION:-main}}" <<'PY'
import json, re, sys
from pathlib import Path
p, repo, model, tokenizer = sys.argv[1:]
try:
    r = json.loads(Path(p).read_text())
    if (r['repo_id'], r['model_revision_requested'], r['tokenizer_revision_requested']) != (repo, model, tokenizer):
        raise ValueError('revision record does not match configuration; rerun download_models.sh')
    for key in ('model_revision_resolved', 'tokenizer_revision_resolved'):
        value = r[key]
        if not isinstance(value, str) or not re.fullmatch('[0-9a-f]{40}', value):
            raise ValueError('missing resolved commit')
        snapshot = Path(p).parent.parent / ('models--' + repo.replace('/', '--')) / 'snapshots' / value
        if not snapshot.is_dir():
            raise ValueError(f'missing snapshot: {snapshot}')
        print(value)
except (OSError, ValueError, KeyError, TypeError) as e:
    sys.exit(str(e))
PY
  ) || die 'Run download_models.sh with the selected profile first.'
  MODEL_COMMIT=${record%%$'\n'*}
  TOKENIZER_COMMIT=${record##*$'\n'}
}
container_base() {
  local name=$1
  DOCKER_ARGS=(run -d --pull=never --name "$name" --label pico-llm-d.nvidia=true --network host --ipc host --user "$(id -u):$(id -g)" --mount "type=bind,source=$HF_CACHE_DIR,target=/hf-cache" -e HF_HUB_CACHE=/hf-cache -e HF_HOME=/tmp/pico-hf -e HF_HUB_OFFLINE=1 -e HOME=/tmp --entrypoint vllm)
}
wait_http() {
  local name=$1 port=$2 deadline=$((SECONDS + READY_TIMEOUT))
  while ((SECONDS < deadline)); do
    [[ $(docker inspect -f '{{.State.Running}}' "$name" 2>/dev/null) == true ]] || die "$name exited; inspect docker logs $name"
    if curl -fsS --max-time 3 "http://127.0.0.1:$port/health" >/dev/null 2>&1; then
      printf '%s health endpoint ready\n' "$name"
      return
    fi
    sleep 2
  done
  die "$name readiness timeout; inspect docker logs $name"
}

check_port() {
  python3 - "$1" <<'PYPORT'
import socket, sys
with socket.socket() as s:
    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    s.bind(('127.0.0.1', int(sys.argv[1])))
PYPORT
}
