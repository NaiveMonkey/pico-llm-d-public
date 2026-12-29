#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/common.sh"
[[ $# == 1 && $1 =~ ^(colocated|pd)$ ]] || die 'Usage: smoke_test.sh colocated|pd'
cd "$REPO_ROOT"
exec uv run --locked python "$NVIDIA_DIR/verify_runtime.py" "$1" --model "$MODEL_ID" --ports "$RENDERER_PORT" "$WORKER_0_PORT" "$WORKER_1_PORT" "$GATEWAY_PORT" --block-size "$BLOCK_SIZE" --max-model-len "$MAX_MODEL_LEN"
