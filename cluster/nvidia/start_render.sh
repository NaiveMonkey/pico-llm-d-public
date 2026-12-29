#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/launch_common.sh"
[[ $# == 0 ]] || die 'Usage: start_render.sh'
resolve_revisions
check_port "$RENDERER_PORT" || die "Renderer port unavailable"
container_base pico-render
# Expose GPU for vLLM platform detection; renderer does not load model weights.
parser_args=()
if [[ $MODEL_PROFILE == glm ]]; then
  parser_args+=(--enable-auto-tool-choice
    --tool-call-parser glm47
    --reasoning-parser glm47)
fi
docker "${DOCKER_ARGS[@]}" --gpus "device=$GPU_0" "$VLLM_IMAGE" launch render "$MODEL_ID" --revision "$MODEL_COMMIT" --tokenizer-revision "$TOKENIZER_COMMIT" --served-model-name "$SERVED_MODEL_NAME" --host 127.0.0.1 --port "$RENDERER_PORT" "${parser_args[@]}"
wait_http pico-render "$RENDERER_PORT"
