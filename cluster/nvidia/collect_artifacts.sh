#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/common.sh"
[[ $# == 1 && $1 =~ ^(colocated|pd)$ ]] || die 'Usage: collect_artifacts.sh colocated|pd'
umask 077
mkdir -p "$REPO_ROOT/artifacts/nvidia"
out=$(mktemp -d "$REPO_ROOT/artifacts/nvidia/$(date -u +%Y%m%d-%H%M%S)-$1-collect-XXXXXX")
failed=0
capture() {
  local file=$1
  shift
  if ! "$@" >"$out/$file" 2>"$out/$file.stderr"; then
    printf 'WARN: %s failed\n' "$file" >&2
    failed=1
  fi
}
if [[ -e "$REPO_ROOT/.git" ]] && git -C "$REPO_ROOT" rev-parse --verify HEAD >/dev/null 2>&1; then
  capture git.txt git -C "$REPO_ROOT" rev-parse HEAD
  capture git-status.txt git -C "$REPO_ROOT" status --short
else
  capture source-sha256.txt python3 - "$REPO_ROOT" <<'PYTHON'
import hashlib
import sys
from pathlib import Path

root = Path(sys.argv[1])
files = [root / name for name in ("pyproject.toml", "uv.lock")]
files.extend((root / "src").rglob("*.py"))
files.extend((root / "cluster/nvidia").glob("*.sh"))
files.extend((root / "cluster/nvidia").glob("*.py"))
files.append(root / "cluster/nvidia/env.example")
for path in sorted(files):
    print(hashlib.sha256(path.read_bytes()).hexdigest(), path.relative_to(root))
PYTHON
fi
capture gpu.txt nvidia-smi -q
capture topology.txt nvidia-smi topo -m
capture image.txt docker image inspect --format '{{.Id}} {{json .RepoDigests}}' "$VLLM_IMAGE"
for name in pico-render pico-worker-0 pico-worker-1; do
  capture "$name.log" docker logs --timestamps "$name"
  capture "$name-config.txt" docker inspect --format '{{json .Config.Cmd}} {{json .HostConfig.DeviceRequests}} {{.Image}} {{.State.Status}}' "$name"
done
for pair in "worker-0:$WORKER_0_PORT" "worker-1:$WORKER_1_PORT" "gateway:$GATEWAY_PORT"; do
  capture "${pair%%:*}.prom" curl --noproxy '*' -fsS --max-time 15 "http://127.0.0.1:${pair#*:}/metrics"
done
capture profile.json cat "$REPO_ROOT/configs/nvidia-$1.json"
capture revisions.json cat "$HF_CACHE_DIR/pico-revisions/$MODEL_PROFILE.json"
printf 'Artifacts: %s\n' "$out"
exit "$failed"
