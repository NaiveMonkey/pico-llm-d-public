#!/usr/bin/env bash
# Never trace configuration or credentials, including when invoked with bash -x.
set +x
set -euo pipefail

if (($# != 0)); then
  printf 'Usage: [MODEL_PROFILE=glm|qwen] %s (no arguments)\n' "$0" >&2
  exit 2
fi

# shellcheck source=cluster/nvidia/common.sh
source "$(dirname -- "${BASH_SOURCE[0]}")/common.sh"

if ! command -v docker >/dev/null 2>&1; then
  printf 'ERROR: Docker is missing; install Docker Engine before downloading.\n' >&2
  exit 1
fi

if ! docker image inspect -- "$VLLM_IMAGE" >/dev/null; then
  printf 'ERROR: Cannot inspect the configured local image. Check Docker access and run bootstrap.sh first.\n' >&2
  exit 1
fi

mkdir -p -- "$HF_CACHE_DIR"
if [[ ! -w $HF_CACHE_DIR || ! -x $HF_CACHE_DIR ]]; then
  printf 'ERROR: HF_CACHE_DIR must be writable and searchable by the deployment user.\n' >&2
  exit 1
fi

# Run only the download client, without GPUs, from the already-pulled image.
# Forward a token only by environment name; no credentials in Docker arguments.
docker run --rm --pull=never -i \
  --user "$(id -u):$(id -g)" \
  --mount "type=bind,source=$HF_CACHE_DIR,target=/hf-cache" \
  --env HF_TOKEN \
  --env HF_HOME=/tmp/pico-hf --env HF_HUB_CACHE=/hf-cache \
  --env HF_DEBUG=0 --env HF_HUB_DISABLE_PROGRESS_BARS=1 \
  --entrypoint python3 -- "$VLLM_IMAGE" - "$MODEL_PROFILE" "$MODEL_ID" "$MODEL_REVISION" "$TOKENIZER_REVISION" <<'PY'
import json
import logging
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory

profile, repo_id, model_revision, tokenizer_revision = sys.argv[1:]
model_ref = model_revision or "main"
tokenizer_ref = tokenizer_revision or model_ref

# Separate tokenizer refs intentionally fetch data assets, not model shards.
tokenizer_files = [
    "config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
    "added_tokens.json", "vocab.json", "vocab.txt", "merges.txt", "tokenizer.model",
    "spiece.model", "*.tiktoken", "chat_template.jinja", "chat_template.json",
    "chat_templates/*.jinja", "additional_chat_templates/*.jinja",
]

# Hub HTTP logs and exception messages may contain request details.
logging.disable(logging.CRITICAL)
try:
    from huggingface_hub import snapshot_download
except ImportError:
    sys.exit("ERROR: huggingface_hub is not importable in the configured image.")

def fetch(kind, ref, **kwargs):
    print(f"Downloading {kind}: {repo_id}@{ref}", flush=True)
    try:
        path = Path(snapshot_download(repo_id=repo_id, revision=ref, **kwargs))
    except Exception as exc:
        status = getattr(getattr(exc, "response", None), "status_code", None)
        detail = f", HTTP {status}" if isinstance(status, int) else ""
        sys.exit(
            f"ERROR: {kind} download failed ({type(exc).__name__}{detail}). "
            "Check the repo/ref, access and HF_TOKEN, network, cache permissions, and disk space."
        )
    resolved = path.name if path.parent.name == "snapshots" and re.fullmatch(r"[0-9a-f]{40}", path.name) else None
    return resolved

model_commit = fetch("model", model_ref)
tokenizer_commit = (
    model_commit if tokenizer_ref == model_ref
    else fetch("tokenizer", tokenizer_ref, allow_patterns=tokenizer_files)
)
record = {
    "repo_id": repo_id,
    "model_revision_requested": model_ref,
    "model_revision_resolved": model_commit,
    "tokenizer_revision_requested": tokenizer_ref,
    "tokenizer_revision_resolved": tokenizer_commit,
}
record_dir = Path("/hf-cache/pico-revisions")
payload = json.dumps(record, indent=2)
try:
    record_dir.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=record_dir) as staging:
        staged_record = Path(staging) / "revision.json"
        staged_record.write_text(payload + "\n", encoding="utf-8")
        staged_record.replace(record_dir / f"{profile}.json")
except OSError:
    sys.exit("ERROR: Cannot write the revision record; check cache permissions and disk space.")
print(payload)
if not model_commit or not tokenizer_commit:
    print("WARNING: Could not resolve every revision to a commit.", file=sys.stderr)
PY
