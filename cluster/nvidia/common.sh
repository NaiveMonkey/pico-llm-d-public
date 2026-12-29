#!/usr/bin/env bash
# shellcheck disable=SC2034  # Variables are consumed by the sourcing entrypoints.

# Shared by the three entrypoints. No network, installs or downloads during load.
NVIDIA_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd -- "$NVIDIA_DIR/../.." && pwd)
die() {
  printf 'FAIL: %s\n' "$*" >&2
  exit 1
}

config=${PICO_NVIDIA_ENV-"$NVIDIA_DIR/.env"}
if [[ -e $config || -n ${PICO_NVIDIA_ENV+x} ]]; then
  [[ -f $config && -r $config ]] || die "Cannot read NVIDIA configuration: $config"
  # shellcheck disable=SC1090
  source "$config"
fi
# shellcheck source=cluster/nvidia/env.example
source "$NVIDIA_DIR/env.example"

case $MODEL_PROFILE in
glm)
  MODEL_ID=$GLM_MODEL_ID
  MODEL_REVISION=$GLM_MODEL_REVISION
  TOKENIZER_REVISION=$GLM_TOKENIZER_REVISION
  ATTENTION_BACKEND=$GLM_ATTENTION_BACKEND
  QUANTIZATION=$GLM_QUANTIZATION
  ;;
qwen)
  MODEL_ID=$QWEN_MODEL_ID
  MODEL_REVISION=$QWEN_MODEL_REVISION
  TOKENIZER_REVISION=$QWEN_TOKENIZER_REVISION
  ATTENTION_BACKEND=''
  QUANTIZATION=''
  ;;
*) die "MODEL_PROFILE must be glm or qwen" ;;
esac

[[ $MODEL_ID =~ ^[a-zA-Z0-9_-][a-zA-Z0-9._-]*/[a-zA-Z0-9_-][a-zA-Z0-9._-]*$ ]] || die "Expected MODEL_ID in owner/name form"
[[ -n $VLLM_VERSION && $VLLM_IMAGE =~ ^[[:alnum:]][[:alnum:]._/@:-]*$ ]] || die "Set VLLM_IMAGE and VLLM_VERSION"
[[ $HF_CACHE_DIR == /* && $HF_CACHE_DIR != / && $HF_CACHE_DIR != *,* ]] || die "HF_CACHE_DIR must be an absolute non-root path without commas"
[[ $GPU_0 =~ ^(0|[1-9][0-9]*)$ && $GPU_1 =~ ^(0|[1-9][0-9]*)$ && $GPU_0 != "$GPU_1" ]] || die "Set GPU_0 and GPU_1 to distinct GPU indexes"
[[ $TENSOR_PARALLEL_SIZE == 1 && $DTYPE == float16 && $KV_CACHE_DTYPE == float16 ]] || die "This experiment expects independent TP1 workers and FP16 activations and KV cache"
[[ $BLOCK_SIZE =~ ^[1-9][0-9]*$ && $PREFIX_MATCH_UNIT == "$BLOCK_SIZE" ]] || die "BLOCK_SIZE and PREFIX_MATCH_UNIT must be equal positive integers"
[[ $MAX_MODEL_LEN =~ ^[1-9][0-9]*$ ]] || die "MAX_MODEL_LEN must be a positive integer"
[[ $GPU_MEMORY_UTILIZATION =~ ^(0\.[0-9]*[1-9][0-9]*|1(\.0+)?)$ ]] || die "GPU_MEMORY_UTILIZATION must be in (0,1]"
[[ $KV_CONNECTOR == NixlPullConnector && $KV_LOAD_FAILURE_POLICY == fail ]] || die "This experiment requires NIXL pull and fail-on-load-error"

PORT_NAMES=(GATEWAY_PORT RENDERER_PORT WORKER_0_PORT WORKER_1_PORT KV_EVENTS_0_PORT KV_EVENTS_1_PORT NIXL_0_PORT NIXL_1_PORT)
seen=' '
for name in "${PORT_NAMES[@]}"; do
  port=${!name}
  if ! [[ $port =~ ^[1-9][0-9]{0,4}$ ]] || ((port > 65535)); then
    die "Invalid TCP port: $name"
  fi
  [[ $seen != *" $port "* ]] || die "Duplicate TCP port: $name=$port"
  seen+="$port "
done
