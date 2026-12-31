# Two-worker GPU runbook

Follow the [Mac and GPU stage checklist](stages.md) in order. This page provides the individual procedures.

Run from the project root on a dedicated Linux host with two distinct NVIDIA GPUs,
Docker with NVIDIA support, Bash, curl, Python 3.12 and uv. Transfer the working
tree (including `configs/local-fake-pd.json` and `uv.lock`), not a local virtual
environment or credentials. Git history is optional. Keep host networking private,
including KV event and transfer ports. Review `cluster/nvidia/env.example` before
launch. Use an ignored `cluster/nvidia/.env` for trusted Bash overrides; keep the
same settings in every terminal. Record the actual hardware, image and revisions.

The NVIDIA profiles set `kv_event_bind: true` on each worker. vLLM's ZMQ
publisher connects to each explicit loopback TCP endpoint, so the gateway
subscriber binds it. Run one gateway per host on these ports. Stop it before
using the manual subscriber. Regenerate older profiles via the gateway launch
script. A healthy HTTP worker does not establish event delivery. Check the
gateway log for `kv_all_blocks_cleared` after a reset and subsequent traffic.
Profiles that omit the flag use subscriber connect mode.

## Transfer from the Mac

Use an SSH alias with the correct user and key. Record the actual start
when billing begins. If already running, substitute its UTC start below.
Keep the same rental ID in all Mac terminals.

```bash
export GPU_HOST=your-ssh-alias
export RENTAL_ID=$(date -u +%Y%m%dT%H%M%SZ)
bash cluster/transfer.sh deploy
ssh "$GPU_HOST"
```

The script packages selected runtime files, creates a fresh remote
`pico-<RENTAL_ID>` directory and verifies the archive checksum. In each
GPU terminal change to that directory before running the commands below.
For every backup, run `bash cluster/transfer.sh backup` from the Mac root.
It copies the remote artifacts into a new private local directory. A copy
alone does not validate the contents.

## Start a session

On the GPU host, provision once. Resolve every preflight blocker before continuing.
Preflight alone does not validate model loading or KV transfer.

```bash
bash cluster/nvidia/bootstrap.sh
bash cluster/nvidia/preflight.sh
bash cluster/nvidia/download_models.sh
```

In terminal A, choose one mode. For the second session set `mode=pd` after
teardown. The gateway runs in the foreground on the GPU host, not on the laptop.
Keep its terminal open and preserve its logs privately.

```bash
mode=colocated
bash cluster/nvidia/start_render.sh
mkdir -p artifacts/nvidia
set -o pipefail
launch_log=$(mktemp "artifacts/nvidia/$mode-launch-XXXXXX.log")
PICO_CACHE_RESET=1 bash "cluster/nvidia/start_${mode}.sh" 2>&1 | tee "$launch_log" || {
  code=$?
  echo "${mode}_launch_exit=$code" | tee -a "$launch_log"
  exit "$code"
}
gateway_log=$(mktemp "artifacts/nvidia/$mode-gateway-XXXXXX")
echo "$gateway_log"
TZ=UTC bash cluster/nvidia/start_gateway.sh "$mode" 2>&1 | tee "$gateway_log"
```

In terminal B on the same host, set the matching mode. Start local monitoring
through SSH before sending traffic. Verify all three scrape targets are live.

```bash
mode=colocated
bash cluster/nvidia/smoke_test.sh "$mode"
bash cluster/nvidia/collect_artifacts.sh "$mode"
```

Do not count smoke requests as cold-start samples. For cold measurements,
restart the deployment after smoke, resume scraping and send the first controlled
Pi request before other inference traffic. Repeat the same input in a fresh
session and record worker identity and cache hits. A new session does not clear
engine caches. Separate process startup, first user-visible token and complete
turn time; label cache reuse separately from warmup.

## Gateway concurrency

Start both topologies with four global slots and a limit of four reservations
per worker. The global limit applies across all workers. Keep ten queue entries,
the ten-second deadline and the 90% KV admission threshold fixed. These are
experimental starting values. Use the resolved engine capacity and actual
turn lengths to decide whether to increase traffic.

For a controlled comparison, stop only the idle gateway after saving its
profile and logs. Run the same gateway command with `PICO_DISPATCH_SLOTS=2`,
`4`, `8` or `16` in its environment. This sets both limits. Capture the regenerated
profile for each window. Apply the same prefix reset and warmup sequence to
each trial. The new gateway starts with an empty prefix index and new counters.
Compare the same input, client concurrency and worker state across limits.

Use the [capacity and sweep steps](stages.md#calibrate-each-topology)
before setting the main limit. Mixed has six clients and overload has
sixteen. Neither can queue behind sixteen slots without other work.

## Reset local prefixes

Only on a dedicated, isolated experiment host, the worker command above
opts into vLLM development endpoints including RPC. Keep the workers on
loopback and restrict access to trusted clients. Omit `PICO_CACHE_RESET=1`
for normal deployments. Changing the flag requires starting new containers.

Between independent trials, stop all traffic and save the previous window.
In GPU terminal B, set `gateway_log` to the current log path printed in A.

```bash
set -o pipefail
uv run --locked python cluster/nvidia/reset_cache.py "${gateway_log:?set the current gateway log}" \
  | tee "$(mktemp artifacts/nvidia/reset-XXXXXX)"
```

- On success, verify two local reset confirmations and two new gateway clear
  events. Wait for a fresh monitoring baseline before starting the next trial.
- Exit 3 means both local resets succeeded but event delivery is unconfirmed.
  Save the log. Restart only the gateway with the same profile and a new log
  to start with an empty index. Check for delayed events after the next
  workload. Record any missing events. Avoid an inference probe that would
  repopulate prefixes. The [vLLM scheduler](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/core/sched/scheduler.py#L2804-L2819)
  publishes queued KV events while processing engine output.
- If a local reset fails after retries, stop the trial. Check for outstanding
  work and capture diagnostics. Restart the workers and gateway if needed,
  then label the new trial as a restart. Never force cancellation for a reset.
- Keep warm repeats, cancellation recovery and outage observations continuous.
  This endpoint does not verify connector state. Inspect NIXL separately.

## Collect isolated evidence

On the Mac, wait for at least three successful scrapes per target after restart.
Run `python3 app/session.py "$mode" single --execute` three times separately.
Compare the first call with repeats only after checking the worker, prefix hits,
one HTTP 200 per turn, and no concurrent traffic. For each engine, divide the
change in `vllm:time_to_first_token_seconds_sum` by the change in its count
only with a valid baseline, positive count and no reset. A count above one
gives a mean. Missing counters are unavailable. Keep Pi first text and gateway
first chunk separate. For P/D, inspect both roles independently.

Keep gateway logs private. Match `pd_metadata_forward_attempted` with
`request_finished` by request ID. The alias represents the longest complete
block prefix within one gateway process. The rendered prompt length is not
the transferred token count. Confirm actual transfer separately using isolated
decode-side NIXL deltas and errors. Group `queue_wait_ms` by priority and
queue outcome, excluding N/A. Sum `observed_blocks` in `kv_blocks_removed`
per worker separately from `kv_all_blocks_cleared`. These events count reported
removals, not necessarily pressure evictions. Check subscriber gaps and resets.

For synthetic prefix comparisons, run on the GPU host in separate windows
with the default GLM profile. Set a fresh output path for each repeat. Use
the Mac exporter around each command and keep the input seed fixed across modes.

```bash
scenario=shared  # repeat with unique
uv run --locked python -m benchmarks.main "$scenario" --render-url http://127.0.0.1:8082 \
  --model QuantTrio/GLM-4.7-Flash-AWQ --max-model-len 16384 --seed 1 \
  --count 6 --concurrency 2 --output "artifacts/nvidia/$mode-$scenario-$(date +%s).json"
```

## Evidence and recovery

- Run the collector before and after each workload window. Record UTC boundaries,
  mode, task IDs, offered load and output paths. Retain continuous time series
  and client traces separately; snapshots cannot reconstruct queue peaks.
- Compare identical task sets across modes. For P/D, check decode-side transfer
  byte and count deltas, errors and request IDs. Aggregate traffic alone cannot
  establish which request transferred KV.
- For a planned outage in **colocated mode only**, capture the healthy baseline
  first. Stop worker 1, observe routing and errors, then restart the same container:

```bash
docker stop pico-worker-1
# Observe the outage before continuing.
docker start pico-worker-1
curl -fsS http://127.0.0.1:8001/health
```

Wait for health to return, then check fresh gateway snapshots and successful
traffic before increasing load. Preserve errors, counter resets and time to
recovery. A health response alone is not a warmup result.

For an isolated 503 stop both with `docker stop pico-worker-0 pico-worker-1`
after one-worker recovery. Wait for three down scrapes before running
`python3 app/probes.py outage --execute` on the Mac. See the
[continuous recovery window](stages.md#recovery-and-backup).

Restart both with `docker start pico-worker-0 pico-worker-1` even if the
probe failed. Check fresh snapshots and a successful turn. A 503 from
`no_fresh_snapshot` is an admission rejection and skips overflow evaluation.
Keep this separate from queue saturation. Check the entire outage window.

On startup failure, inspect the failed container's logs before cleanup. On a
gateway-only failure, restart just the foreground gateway and repeat smoke.
Treat resets as a new measurement window. Check collector warnings and
`*.stderr`; without a local Git commit the collector writes a SHA-256 runtime
source manifest instead. Back up `artifacts/nvidia/`, gateway logs, local traces
and time series privately. Check that the backup parses before releasing the host.

Stop the gateway with Ctrl-C in terminal A, then remove the project's containers
before switching modes or terminating the instance:

```bash
bash cluster/nvidia/stop_all.sh
```

## Dedicated quota window

The normal quota is 100 requests per 10 seconds. A burst of sixteen Pi processes
may fill the queue **without** producing a 429. Do not present those as the same
failure. After normal colocated runs, stop only the gateway and start a separate
controlled window on the GPU host with a temporary one-request quota:

```bash
mkdir -p artifacts/quota
python3 - <<'PY'
import json
from pathlib import Path
profile = json.loads(Path("configs/nvidia-colocated.json").read_text())
profile["admission"]["tenant_rate_limit"] = {"max_requests": 1, "window_seconds": 60}
Path("artifacts/quota/profile.json").write_text(json.dumps(profile, indent=2))
PY
TZ=UTC PICO_CONFIG="$PWD/artifacts/quota/profile.json" uv run --locked uvicorn \
  pico_llm_d.gateway.app:app --host 127.0.0.1 --port 9000 2>&1 | tee "$(mktemp artifacts/nvidia/colocated-gateway-XXXXXX)"
```

Wait for healthy snapshots. On the Mac run `python3 app/probes.py quota --execute`.
Verify 200 followed by 429 and the tenant rejection reason. Save the quota
profile and log. Restart the normal gateway before any other measurement.
Keep windows separate across restarts.
