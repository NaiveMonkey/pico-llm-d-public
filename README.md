# pico-llm-d

[Executed queue notebook · Part 5](notebook/queue.ipynb) · [Design](DESIGN.md) · [Experiment map](metrics/README.md#experiment-map) · [Ten figures](plots/README.md)

A student asks Pi to explain a serving concept, read a note or inspect two source
files. Each tool result grows the context for the next model call. This Python
gateway decides which requests enter, which tenant goes next and where each
step runs. It is an independent implementation developed for this project.

On two RTX A6000s, I would keep **two colocated replicas** as the baseline.
In both builds the median successful turn was shorter with this layout.
Split serving demonstrated KV transfer and required a second scheduling
decision on the decode engine.
The [design](DESIGN.md) explains when I would scale each pool.

## What happened in 384 Pi turns?

**All 880 gateway requests completed. Pi passed the execution checks on 318 of 384 turns.**
These four validation runs account for 384 of 867 Pi turns. The other 483
cover exploration, bursts and diagnostics. A turn can involve several model
calls, tool errors or a timeout even when every HTTP response succeeds. The [three-layer analysis](metrics/LAYERS.md) connects
the [measured distributions](metrics/TABLES.md) to the [design decisions](DESIGN.md).

| One run at 16 slots | Pi successes | Successful turn median | Gateway requests | Entry to first chunk p95 | Engine mean TPOT |
| --- | ---: | ---: | ---: | ---: | ---: |
| Initial colocated | 82/96 | 7.33 s | 179 | 464 ms | 12.63 ms |
| Initial split | 80/96 | 10.63 s | 175 | 1,357 ms | 18.06 ms |
| Revised colocated | 79/96 | 8.31 s | 347 | 316 ms | 12.06 ms |
| Revised split | 77/96 | 10.26 s | 179 | 1,551 ms | 16.49 ms |

Each run offered about 0.60 turns/s. The first upstream chunk may be metadata.
TPOT averages per-request generation time per output token after the first.
One [revised colocated turn (index 65)](metrics/evidence/revised.json) timed out at 180 s
after 173 HTTP 200 responses. It heavily weights request statistics and extends
the load window. Its step usage is missing.

[![Execution success and timing by task](plots/validation.png)](metrics/TABLES.md)

The initial gateway missed KV events while engine caching worked. The revised
ZMQ subscriber received those events. The [serial routing test](plots/routing.png)
demonstrated affinity for repeated prompts. One agent run per condition cannot
isolate the effect of that fix. [Answer review](metrics/ANSWER-REVIEW.md)
also distinguishes successful execution from a useful answer.

## Where did requests wait?

With two dispatch slots, both overload runs filled the gateway's ten-entry
queue while sampled vLLM waiting stayed at zero. In a separate
[16-slot split sweep](metrics/pd-sweep-16/series.csv), the decode engine
had 11 waiting and five running in one sample. Monitoring only one queue
would miss part of the backlog.

[![Overload queues](plots/queue.png)](notebook/queue.ipynb)

## What ran on the GPUs?

Two NVIDIA RTX A6000 GPUs (48 GB each) ran GLM-4.7-Flash-AWQ on vLLM
0.35.0, one worker per GPU. Colocated workers each handle a whole request.
In split mode, worker 0 handles prefill and worker 1 pulls KV for decode.
The gateway forwards transfer metadata. The engines move the data.

| Question | Evidence |
| --- | --- |
| How many sequences fit? | [Capacity calculation](metrics/CAPACITY.md) · At 16,384 tokens, each final pool fits 25 colocated or 27 split sequences per GPU without prefix reuse. |
| Did KV cross workers? | [872 NIXL transfers](DESIGN.md#hop-cancellation-and-recovery) across Pi P/D runs (693 initial, 179 revised), with zero recorded transfer failures. [Figure 8](plots/nixl.png) isolates four of them to check bytes per request. |
| Did the gateway remove stale mappings? | [Eviction trace](plots/evictions.png) · 13,005 block removals matched 13,005 index deletions in a synthetic pressure test. |
| What happened under failure? | [Gateway outcomes](metrics/evidence/gateway.json) · Guard failures, quota 429, queue and outage 503s, [overflow decisions](DESIGN.md#when-a-local-request-fails), cancellation and [recovery](plots/recovery.png). |
| What did Grafana show? | [Dashboard queries](cluster/monitoring/dashboard.json) and [captured panel summaries](metrics/evidence/dashboard.json) for nine windows. |

**After the GPU runs**, the gateway guard was updated to check both output
limit fields, including the one used by Pi. The [change and local tests](DESIGN.md#output-limits-and-the-measured-builds)
are separate from the measurements above.

## Verify the results without GPUs

From the repository root, use Python 3.12. These commands need only the
standard library and the files in this repository.

```bash
python3 metrics/verify.py
python3 -m cluster.capacity_report
python3 app/session.py colocated matrix
```

The first command checks file hashes and reconciles **60 scrape windows and
867 Pi turns** across all experiments. The second prints per-worker capacity
estimates. The third previews 18 tasks without calling a model.

The [notebook](notebook/queue.ipynb) includes saved outputs for all nine
queue questions. To rerun it, open it in Jupyter with a Python 3.12 kernel
and Matplotlib, then run all cells. To regenerate the ten PNGs in place,
run `python3 -m plots.generate` from the root with Matplotlib installed
(tested with 3.9.2). These analysis tools are separate from the gateway
environment.

## Run the code locally

Use Python 3.12 and uv for the gateway and tests. The optional last command
also requires the Pi CLI and exercises a tool loop against a local mock server.

```bash
uv sync --locked
uv run --locked pytest -q tests app/pi
python3 app/pi/test_local.py
```

Follow a turn from the [Pi client](app/pi/README.md) through the
[HTTP entry point](src/pico_llm_d/gateway/app.py) and
[request handler](src/pico_llm_d/request_handler/handler.py).
The [queue](src/pico_llm_d/flow_control/processor.py) reserves a dispatch slot before
[placement](src/pico_llm_d/scheduler/scheduler.py) binds workers. The
[dispatcher](src/pico_llm_d/dispatcher/dispatcher.py) sends the model request.
vLLM owns batching, preemption and physical KV allocation.

## Run a new GPU experiment

Follow the [stage checklist](cluster/stages.md), [GPU host runbook](cluster/README.md)
and [client monitoring setup](cluster/monitoring/README.md). The current
NVIDIA profile uses the revised KV subscriber. The commands below are
individual workload examples after provisioning and smoke checks. Use the
checklist for clean restarts, cache resets, capacity calibration and matched
[steady validation](cluster/stages.md#steady-traffic-and-stress-tests).

On the Mac, connect the SSH tunnel and check that all monitoring targets are up. The GPU host runs the gateway as well
as the renderer and workers. Confirm the actual topology in the generated profile: the runner checks the CLI label against the live gateway metric. The Pi runner targets the default GLM profile.

Run each line separately. Inspect successful tool reads, failed attempts, first-text timing, counters and scrape
coverage before moving on. For first-request observations follow the restart procedure in the GPU runbook.

```bash
mode=colocated  # repeat with pd after switching the remote deployment
python3 app/session.py "$mode" single --execute  # repeat in separate windows after a clean restart
python3 app/session.py "$mode" warmup --execute
python3 app/session.py "$mode" matrix --execute
python3 app/session.py "$mode" mixed --execute
python3 app/session.py "$mode" overload --execute
```

| Window   | Offered work                                                 | Interpretation                                                                                   |
|----------|--------------------------------------------------------------|--------------------------------------------------------------------------------------------------|
| single   | One tool-free queue explanation                              | Isolate the first completion and repeat on the same deployment. Check retries and placement.     |
| warmup   | Three independent turns on the same study task               | Check placement before comparing repeats; prompt reuse can confound warmup.                      |
| matrix   | Six topics × three modes, sequential                         | Compare actual token counts, tool steps and errors, not just wall time.                          |
| steady   | Fixed-rate turns with all three interactive modes and batch study | Use the [steady procedure](cluster/stages.md#steady-traffic-and-stress-tests) to compare measured turn outcomes. |
| sweep    | Twenty study clients, ten per priority | Requires a capacity report. Compare matched trials at eligible limits. |
| mixed    | Twelve turns, up to six in flight, two tenant/priority pairs | Observe interactive and batch contention, not a causal policy ablation.                          |
| overload | Sixteen batch turns launched by up to sixteen clients        | An attempted burst, not a guarantee of queue saturation or rejection.                            |
| probe    | One study turn                                               | Use before, during and after a controlled outage. A missing worker can make export exit nonzero. |

The runner writes private `artifacts/<run>/turns.jsonl`, `window.json` and `series.csv`. A failed turn yields a nonzero
exit after collection. Inspect partial files on any error. For recovery, also export a single window spanning the entire
outage. Keep the remote collector output separately. Do not terminate the GPU host until both copies are readable.

Review labels, paths and output before copying any evidence into [metrics](metrics/README.md). Run the notebook in a
Jupyter environment with Matplotlib. Never publish personal Pi settings, raw conversations, host logs or credentials.
