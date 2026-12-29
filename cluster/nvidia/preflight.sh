#!/usr/bin/env bash
set -euo pipefail
# shellcheck source-path=SCRIPTDIR
source "$(dirname -- "${BASH_SOURCE[0]}")/common.sh"

blocked=0
block() {
  printf 'BLOCK: %s\n' "$*" >&2
  blocked=1
}
warn() { printf 'WARN: %s\n' "$*" >&2; }

host_os=$(uname -s)
host_arch=$(uname -m)
printf 'Host kernel: %s; architecture: %s\n' "$host_os" "$host_arch"
if [[ "$host_os" != Linux ]]; then
  block "Run NVIDIA preflight on the Linux GPU host."
elif [[ -r /etc/os-release ]]; then
  grep '^PRETTY_NAME=' /etc/os-release || true
fi

# Resolve configured host indexes to UUIDs before asking Docker for devices.
gpu_uuids=()
if ! command -v nvidia-smi >/dev/null; then
  block "nvidia-smi not found; use a Lambda image with a working NVIDIA driver."
else
  fields=index,uuid,driver_version,name,memory.total
  if inventory=$(nvidia-smi --query-gpu="$fields,compute_cap" --format=csv,noheader 2>/dev/null); then
    printf 'Host GPUs (index, UUID, driver, model, memory, compute capability):\n%s\n' "$inventory"
  elif inventory=$(nvidia-smi --query-gpu="$fields" --format=csv,noheader); then
    printf 'Host GPUs (index, UUID, driver, model, memory):\n%s\n' "$inventory"
    warn "Host compute capability query unavailable; see the PyTorch probe."
  else
    block "Host GPU query failed; check the NVIDIA driver and attached devices."
    inventory=''
  fi
  if [[ -n "$inventory" ]]; then
    gpu_count=0
    while IFS=, read -r index uuid _; do
      [[ -n "$index" ]] || continue
      gpu_count=$((gpu_count + 1))
    done <<<"$inventory"
    printf 'Host GPU count: %d\n' "$gpu_count"

    for selected in "$GPU_0" "$GPU_1"; do
      found=''
      while IFS=, read -r index uuid _; do
        if [[ "${index//[[:space:]]/}" == "$selected" ]]; then
          found=${uuid//[[:space:]]/}
          break
        fi
      done <<<"$inventory"
      if [[ "$found" == GPU-* ]]; then
        gpu_uuids+=("$found")
      else
        block "Configured NVIDIA GPU index $selected is missing; two distinct devices are needed."
      fi
    done

    printf 'GPU topology:\n'
    nvidia-smi topo -m || warn "GPU topology unavailable."
    if nvlink=$(nvidia-smi nvlink --status 2>&1); then
      printf 'NVLink status:\n%s\n' "$nvlink"
      if ! grep -qi 'GB/s' <<<"$nvlink"; then
        warn "No active NVLink reported; NVLink is not required."
      fi
    else
      warn "NVLink status unavailable; NVLink is not required. ($nvlink)"
    fi
  elif ((! blocked)); then
    block "No NVIDIA GPUs reported; two distinct devices are needed."
  fi
fi

if command -v python3 >/dev/null; then
  port_args=()
  for key in "${PORT_NAMES[@]}"; do
    port_args+=("$key=${!key}")
  done
  if ! python3 - "$HF_CACHE_DIR" "${port_args[@]}" <<'PY'
import os
from pathlib import Path
import shutil
import socket
import sys

ok = True

# Do not create the cache or retain any socket; these are point-in-time checks.
cache = Path(sys.argv[1])
base = cache
while not base.exists() and not base.is_symlink() and base != base.parent:
    base = base.parent
print(f"Model cache directory: {cache}")
try:
    if not base.is_dir() or not os.access(base, os.W_OK | os.X_OK):
        raise OSError(f"cache directory or nearest existing parent is not writable: {base}")
    free = shutil.disk_usage(base).free
    print(f"Cache filesystem available: {free / 2**30:.2f} GiB (at {base})")
    if free < 40 * 2**30:
        print("WARN: Less than 40 GiB free in model cache; check checkpoint size and cached blobs.", file=sys.stderr)
    if not free:
        raise OSError("cache filesystem has no space available")
    if base != cache:
        print(f"WARN: Cache directory does not exist yet: {cache}", file=sys.stderr)
except OSError as exc:
    print(f"BLOCK: {exc}", file=sys.stderr)
    ok = False

for setting in sys.argv[2:]:
    name, port = setting.split("=", 1)
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
            probe.bind(("0.0.0.0", int(port)))
        print(f"TCP port {name}={port}: bindable (IPv4)")
    except OSError as exc:
        print(f"BLOCK: TCP port {name}={port} is not bindable: {exc}", file=sys.stderr)
        ok = False

sys.exit(0 if ok else 1)
PY
  then
    block "Fix host port or cache issues before deployment."
  fi
else
  block "python3 not found; provide Python 3 to check ports and the model cache."
fi

if command -v nvidia-ctk >/dev/null && nvidia-ctk --version; then
  :
elif command -v nvidia-container-cli >/dev/null && nvidia-container-cli --version; then
  :
else
  warn "NVIDIA Container Toolkit version not detected on PATH; GPU container access is checked below."
fi

docker_ready=false
if ! command -v docker >/dev/null; then
  block "Docker CLI not found; install Docker Engine and configure the NVIDIA Container Toolkit."
elif daemon=$(docker info --format '{{.ServerVersion}} ({{.OSType}}/{{.Architecture}}) runtimes={{json .Runtimes}}'); then
  printf 'Docker daemon: %s\n' "$daemon"
  if image=$(docker image inspect --format '{{.Id}} {{.Os}}/{{.Architecture}} {{json .RepoDigests}}' "$VLLM_IMAGE"); then
    printf 'Local image: %s (%s)\n' "$VLLM_IMAGE" "$image"
    docker_ready=true
  else
    block "Image $VLLM_IMAGE is not available locally; run cluster/nvidia/bootstrap.sh on Lambda."
  fi
  if docker_root=$(docker info --format '{{.DockerRootDir}}') && [[ -d "$docker_root" ]]; then
    printf 'Docker data filesystem (%s):\n' "$docker_root"
    df -h "$docker_root" || warn "Could not read Docker filesystem usage."
  else
    warn "Docker data filesystem not accessible from this shell; check its available disk separately."
  fi
else
  block "Docker daemon unavailable; start it and ensure this account can run docker info."
fi

if [[ "$host_os" == Linux && "$docker_ready" == true && "${#gpu_uuids[@]}" == 2 ]]; then
  gpu_devices=$(
    IFS=,
    printf '%s' "${gpu_uuids[*]}"
  )
  # Docker uses CSV parsing for --gpus and needs the inner quotes.
  if ! docker run --rm --interactive --pull=never --network none --gpus "\"device=$gpu_devices\"" \
    --entrypoint python3 "$VLLM_IMAGE" - "$VLLM_VERSION" "$gpu_devices" \
    "$ATTENTION_BACKEND" "$QUANTIZATION" "$MODEL_PROFILE" <<'PY'
import re
import subprocess
import sys

expected_version, devices, attention, quantization, profile = sys.argv[1:]
expected_uuids = set(devices.split(","))
ok = True


def block(message):
    global ok
    ok = False
    print(f"BLOCK: {message}", file=sys.stderr)


try:
    result = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=uuid,name", "--format=csv,noheader"], text=True
    )
    print(f"Container-visible GPUs (UUID, model):\n{result.strip()}")
    present = {row.partition(",")[0].strip() for row in result.splitlines()}
    if present != expected_uuids:
        block(f"GPU UUIDs differ from configured devices: expected {sorted(expected_uuids)}")
except (OSError, subprocess.CalledProcessError) as exc:
    block(f"Container nvidia-smi failed: {exc}")

try:
    import torch

    available = torch.cuda.is_available()
    count = torch.cuda.device_count()
    print(f"PyTorch {torch.__version__}, built for CUDA {torch.version.cuda}: available={available}, count={count}")
    if not available or count != len(expected_uuids):
        block("PyTorch CUDA availability or device count does not match the request")
    for index in range(count):
        print(f"CUDA GPU {index}: {torch.cuda.get_device_name(index)}, compute capability {torch.cuda.get_device_capability(index)}")
except Exception as exc:
    block(f"PyTorch CUDA probe failed: {exc}")

try:
    import vllm

    print(f"Installed vLLM version: {vllm.__version__}")
    if str(vllm.__version__).removeprefix("v") != expected_version.removeprefix("v"):
        block(f"Unexpected vLLM version; expected {expected_version}")
except Exception as exc:
    block(f"vLLM import failed: {exc}")

try:
    from vllm.distributed.nixl_utils import NixlWrapper
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl import NixlPullConnector

    if NixlWrapper is None:
        block("vLLM could not import the NVIDIA NIXL Python bindings")
    else:
        print(f"NIXL bindings and {NixlPullConnector.__name__} importable")
except Exception as exc:
    block(f"NIXL import failed: {exc}")

flags = [
    "--host", "--port", "--revision", "--tokenizer-revision", "--served-model-name",
    "--tensor-parallel-size",
    "--dtype", "--kv-cache-dtype", "--max-model-len", "--gpu-memory-utilization",
    "--block-size", "--prefix-match-unit", "--enable-prefix-caching",
    "--kv-events-config", "--kv-transfer-config",
]
if profile == "glm":
    flags.extend(["--enable-auto-tool-choice", "--tool-call-parser", "--reasoning-parser"])
if attention:
    flags.append("--attention-backend")
if quantization:
    flags.append("--quantization")
try:
    result = subprocess.run(
        ["vllm", "serve", "--help=all"], capture_output=True, text=True, check=False
    )
    if result.returncode:
        block(f"vllm serve --help=all failed (exit {result.returncode})")
        print(result.stderr or result.stdout, file=sys.stderr)
    else:
        supported = set(re.findall(r"(?<![\w-])--[a-z][a-z\d-]*", result.stdout))
        print(f"CLI options present: {', '.join(flag for flag in flags if flag in supported)}")
        missing = [flag for flag in flags if flag not in supported]
        if missing:
            block(f"Required CLI options not listed: {', '.join(missing)}")
except OSError as exc:
    block(f"Could not run the vLLM CLI: {exc}")

try:
    result = subprocess.run(["vllm", "launch", "render", "--help"], capture_output=True, text=True)
    if result.returncode:
        block(f"Renderer CLI help failed (exit {result.returncode})")
    else:
        print("Renderer CLI help available; startup remains unverified.")
except OSError as exc:
    block(f"Could not check renderer CLI: {exc}")

sys.exit(0 if ok else 1)
PY
  then
    block "Container probe failed; verify the NVIDIA Container Toolkit, driver, and selected image."
  fi
else
  warn "GPU container checks skipped; Linux, a local image, and both selected GPUs are required."
fi

if ((blocked)); then
  printf 'Preflight blocked. Resolve BLOCK entries before proceeding.\n' >&2
  exit 1
fi
printf 'Preflight passed. These checks do not validate AWQ, MLA, KV layout, or NIXL transfer.\n'
