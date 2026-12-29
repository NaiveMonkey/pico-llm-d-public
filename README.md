# pico-llm-d

A small Python control plane for serving an inference engineering study agent. It chooses **when to release a request
and where to run it**. The same Pi tasks can run on two independent replicas or a prefill/decode pair. This is an
independent implementation, not a fork of llm-d.

**Status:** experiment harness and design, not a performance report. No new NVIDIA measurements have been published. The
local tests use substitutes for inference.

## Start locally

Use Python 3.12, uv and the Pi CLI. From the repository root:

```bash
uv sync --locked
uv run --locked pytest -q tests app/pi
python3 app/pi/test_local.py              # isolated Pi tool loop, fake SSE responses
python3 app/session.py colocated matrix   # dry run: 18 turns, no model calls
```

- [Study tasks and tool restrictions](app/pi/README.md) — explain a concept, consult a note or inspect a fixed source
  snapshot.
- [Control plane](src/pico_llm_d/) and [design decisions](DESIGN.md) — eligibility, queue, placement and dispatch.
- [GPU host](cluster/README.md) and [Mac monitoring](cluster/monitoring/README.md) — two GPU workers, renderer, gateway,
  SSH, Prometheus and Grafana.
- [Queue notebook](notebook/queue.ipynb), [reviewed inputs](metrics/) and [figures](plots/).
- [Synthetic benchmarks](benchmarks/) are separate from agent turns.

## Run an experiment

Use the [stage checklist](cluster/stages.md) for the full rental, including
capacity calibration, failure probes, backup and verification.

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
| steady   | Fixed-rate turns with all three interactive modes and batch study | Use the [steady procedure](cluster/stages.md#steady-traffic-and-stress-tests) to test SLO attainment. |
| sweep    | Twenty study clients, ten per priority | Requires a capacity report. Compare matched trials at eligible limits. |
| mixed    | Twelve turns, up to six in flight, two tenant/priority pairs | Observe interactive and batch contention, not a causal policy ablation.                          |
| overload | Sixteen batch turns launched by up to sixteen clients        | An attempted burst, not a guarantee of queue saturation or rejection.                            |
| probe    | One study turn                                               | Use before, during and after a controlled outage. A missing worker can make export exit nonzero. |

The runner writes private `artifacts/<run>/turns.jsonl`, `window.json` and `series.csv`. A failed turn yields a nonzero
exit after collection. Inspect partial files on any error. For recovery, also export a single window spanning the entire
outage. Keep the remote collector output separately. Do not terminate the GPU host until both copies are readable.

Review labels, paths and output before copying any evidence into [metrics](metrics/README.md). Run the notebook in a
Jupyter environment with Matplotlib. Never publish personal Pi settings, raw conversations, host logs or credentials.
