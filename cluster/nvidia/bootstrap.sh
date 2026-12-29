#!/usr/bin/env bash
set -euo pipefail
# shellcheck source=cluster/nvidia/common.sh
source "$(dirname -- "${BASH_SOURCE[0]}")/common.sh"
[[ $# == 0 ]] || die "Usage: bootstrap.sh"
command -v uv >/dev/null || die "Install uv for your user, then rerun bootstrap."
command -v python3 >/dev/null || die "Provide host python3 for preflight."
command -v nvidia-smi >/dev/null || die "Choose a driver-equipped GPU host or ask its administrator to provision NVIDIA drivers."
nvidia-smi -L || die "nvidia-smi cannot list GPUs; check the host driver."
command -v docker >/dev/null || die "Provision Docker Engine on this host before bootstrap."
docker info >/dev/null || die "Check that the local Docker daemon runs and your account can access it."
cd "$REPO_ROOT"
uv python find --no-python-downloads 3.12 >/dev/null || die "Provide Python 3.12 for uv before bootstrap."
UV_PYTHON_DOWNLOADS=never uv sync --locked
mkdir -p -- "$HF_CACHE_DIR"
[[ -w $HF_CACHE_DIR ]] || die "Choose a writable persistent HF_CACHE_DIR."
docker pull "$VLLM_IMAGE" || die "Could not pull configured image; check tag, network, registry access and Docker storage."
docker image inspect --format 'Image ID: {{.Id}}; repository digests: {{json .RepoDigests}}' "$VLLM_IMAGE"
