#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/launch_common.sh"
[[ $# == 1 && $1 =~ ^(colocated|pd)$ ]] || die 'Usage: start_gateway.sh colocated|pd'
profile=$(bash "$NVIDIA_DIR/generate_profile.sh" "$1")
cd "$REPO_ROOT"
# Validate using the actual gateway schema before launch.
uv run --locked python -c 'import sys; from pico_llm_d.config import load_config; load_config(sys.argv[1])' "$profile"
export PICO_CONFIG="$profile"
exec uv run --locked uvicorn pico_llm_d.gateway.app:app --host 127.0.0.1 --port "$GATEWAY_PORT"
