#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/launch_common.sh"
[[ $# == 1 && $1 =~ ^(colocated|pd)$ ]] || die 'Usage: generate_profile.sh colocated|pd'
mode=$1
[[ $PICO_DISPATCH_SLOTS =~ ^[1-9][0-9]*$ ]] || die 'PICO_DISPATCH_SLOTS must be a positive integer'
export PICO_DISPATCH_SLOTS
out="$REPO_ROOT/configs/nvidia-$mode.json"
python3 - "$REPO_ROOT" "$out" "$mode" "$SERVED_MODEL_NAME" "$RENDERER_PORT" "$BLOCK_SIZE" "$MAX_MODEL_LEN" "$DTYPE" "$QUANTIZATION" "$KV_CONNECTOR" "$WORKER_0_PORT" "$WORKER_1_PORT" "$KV_EVENTS_0_PORT" "$KV_EVENTS_1_PORT" <<'PY'
import json, sys, tempfile, os
from pathlib import Path
root, out, mode, model, render, block, length, dtype, quant, connector, p0, p1, e0, e1 = sys.argv[1:]
root, out = Path(root), Path(out)
config = json.loads((root / 'configs/local-fake-pd.json').read_text())
slots = int(os.environ['PICO_DISPATCH_SLOTS'])
config['flow_control']['max_concurrency'] = slots
config['routing']['max_inflight_requests'] = slots
config['deployment'] = {'mode': 'colocated'} if mode == 'colocated' else {'mode': 'disaggregated', 'kv_connector': connector}
config['model'] = {'id': model, 'render_base_url': f'http://127.0.0.1:{render}'}
config['engine'] = {'block_size': int(block), 'max_model_len': int(length), 'tensor_parallel_size': 1, 'dtype': dtype}
if quant: config['engine']['quantization'] = quant
roles = ['colocated', 'colocated'] if mode == 'colocated' else ['prefill', 'decode']
config['workers'] = [
    {'id': f'worker-{i}', 'role': role, 'base_url': f'http://127.0.0.1:{p}',
     'kv_event_endpoint': f'tcp://127.0.0.1:{e}', 'kv_event_bind': True}
    for i,(role,p,e) in enumerate(zip(roles,[p0,p1],[e0,e1]))
]
with tempfile.NamedTemporaryFile(mode='w', dir=out.parent, delete=False) as f:
    json.dump(config, f, indent=2); f.write('\n'); tmp=f.name
os.replace(tmp,out)
print(out)
PY
