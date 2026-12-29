#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/launch_common.sh"
[[ $# == 2 && $1 =~ ^[01]$ && $2 =~ ^(colocated|prefill|decode)$ ]] || die 'Usage: start_worker.sh 0|1 colocated|prefill|decode'
slot=$1 role=$2
[[ $PICO_CACHE_RESET =~ ^[01]$ ]] || die 'PICO_CACHE_RESET must be 0 or 1'
[[ $role == colocated || ($slot == 0 && $role == prefill) || ($slot == 1 && $role == decode) ]] || die 'P/D requires slot 0 prefill, slot 1 decode'
gpu_var=GPU_$slot
port_var=WORKER_${slot}_PORT
event_var=KV_EVENTS_${slot}_PORT
nixl_var=NIXL_${slot}_PORT
uuid=$(nvidia-smi -i "${!gpu_var}" --query-gpu=uuid --format=csv,noheader) || die 'GPU UUID lookup failed'
[[ $uuid =~ ^GPU-[a-fA-F0-9-]+$ ]] || die 'Invalid GPU UUID'
resolve_revisions
check_port "${!port_var}" && check_port "${!event_var}" || die "Worker port unavailable"
if [[ $role != colocated ]]; then check_port "${!nixl_var}" || die "NIXL port unavailable"; fi
name=pico-worker-$slot
container_base "$name"
DOCKER_ARGS+=(--gpus "device=$uuid")
if [[ $PICO_CACHE_RESET == 1 ]]; then
  DOCKER_ARGS+=(-e VLLM_SERVER_DEV_MODE=1)
fi
args=(serve "$MODEL_ID" --revision "$MODEL_COMMIT" --tokenizer-revision "$TOKENIZER_COMMIT" --served-model-name "$SERVED_MODEL_NAME" --host 127.0.0.1 --port "${!port_var}" --dtype "$DTYPE" --kv-cache-dtype "$KV_CACHE_DTYPE" --tensor-parallel-size "$TENSOR_PARALLEL_SIZE" --max-model-len "$MAX_MODEL_LEN" --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION" --block-size "$BLOCK_SIZE" --prefix-match-unit "$PREFIX_MATCH_UNIT" --enable-prefix-caching --kv-events-config "{\"enable_kv_cache_events\":true,\"publisher\":\"zmq\",\"endpoint\":\"tcp://127.0.0.1:${!event_var}\",\"topic\":\"kv@\"}")
[[ -z $ATTENTION_BACKEND ]] || args+=(--attention-backend "$ATTENTION_BACKEND")
[[ -z $QUANTIZATION ]] || args+=(--quantization "$QUANTIZATION")
if [[ $MODEL_PROFILE == glm ]]; then
  args+=(--enable-auto-tool-choice
    --tool-call-parser glm47
    --reasoning-parser glm47)
fi
if [[ $role != colocated ]]; then
  kv_role=kv_producer
  [[ $role != decode ]] || kv_role=kv_consumer
  DOCKER_ARGS+=(-e "VLLM_NIXL_SIDE_CHANNEL_HOST=$NIXL_SIDE_CHANNEL_HOST" -e "VLLM_NIXL_SIDE_CHANNEL_PORT=${!nixl_var}" -e UCX_NET_DEVICES=all)
  args+=(--kv-transfer-config "{\"kv_connector\":\"$KV_CONNECTOR\",\"kv_role\":\"$kv_role\",\"kv_load_failure_policy\":\"$KV_LOAD_FAILURE_POLICY\"}")
fi
docker "${DOCKER_ARGS[@]}" "$VLLM_IMAGE" "${args[@]}"
wait_http "$name" "${!port_var}"
