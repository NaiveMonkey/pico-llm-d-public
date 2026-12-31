# GPU measurements

From the repository root, run `python3 -m plots.generate` in a Python environment
with Matplotlib (tested with 3.9.2). The [renderer](generate.py) runs the
[public data checks](../metrics/verify.py) before replacing the ten PNG files.
It uses a headless backend and needs no GPU, network or access to private logs.
The gateway runtime does not require Matplotlib.

## Pi workload

[![Successful Pi turns per class and median seconds to first text and completion](validation.png)](validation.png)

Investigate succeeded on 24 of 24 turns in each run. Study succeeded on 14 to 19 of 24.
Each panel uses one run's `turns.jsonl` from the [manifest](../metrics/manifest.json).
The bars count successes out of all attempts. Both medians use the successful
turns in that cell. The revised colocated timeout counts as a failure. The [layer measurements](../metrics/LAYERS.md) describe
the clocks and the effect of repeated requests. [Answer review](../metrics/ANSWER-REVIEW.md)
covers answer quality separately.

| Figure | Inputs | How to read it |
| --- | --- | --- |
| [02 · Dispatch limits](concurrency.png) | [Colocated](../metrics/colocated-sweep-2/) and [P/D](../metrics/pd-sweep-2/) sweep directories ending in 2, 4, 8 or 16 | One 20-turn burst per setting. Each Pi turn contributes once, including turns with several HTTP attempts. |
| [03 · Queues](queue.png) | [Colocated](../metrics/colocated-overload-2/series.csv), [P/D](../metrics/pd-overload-2/series.csv) and [gateway outcomes](../metrics/evidence/gateway.json) | Read down each column from unassigned requests to occupied global slots, then running and waiting requests per engine. Each target uses its own scrape times. Overlapping symbols show similar counts at nearby times. Full and expired counts include HTTP retries. |
| [04 · Capacity](capacity.png) | [Sizing assumptions and calculation](../metrics/CAPACITY.md) | All bars estimate independent sequences per GPU. The middle bar uses the final block count divided by blocks per sequence, rounded down. The planning bound uses 90% of the pool and applies the engine limit. |
| [08 · NIXL](nixl.png) | [Four isolated requests](../metrics/evidence/hops.json) · [All Pi P/D transfers](../DESIGN.md#hop-cancellation-and-recovery) | Of 872 transfers (693 initial, 179 revised), four initial windows each contain one request. This isolates its byte count for a block-size check. TTFT is measured inside the decode engine. |
| [09 · Recovery](recovery.png) | [Continuous scrapes](../metrics/recovery/series.csv) and [restart events](../metrics/evidence/gateway.json) | Colors show the last observed scrape state until the next sample. Arrows measure restart to readiness checks. Neither a healthy scrape nor an HTTP 200 guarantees a successful turn. |

## Controlled synthetic tests

These experiments isolate mechanisms under controlled input lengths and reuse.
The initial run measured engine prefix reuse. The revised runs also received
gateway KV events.

| Figure | Inputs | How to read it |
| --- | --- | --- |
| [05 · Placement](routing.png) | [Routing trials](../metrics/evidence/supplement.json) | Each median covers eight second requests per seed. Same-worker returns and hit tokens combine both seeds within a policy. Each policy saw 64,896 queried tokens. |
| [06 · Long prompts](pressure.png) | [Pressure trials](../metrics/evidence/supplement.json) · [Engine queue wait and TPOT](../metrics/README.md#long-prompt-latency) | Input throughput uses the full run time. The client measures each request to first text (TTFT) and completion (E2E). Active KV is the larger sampled peak across the two workers. |
| [07 · Eviction](evictions.png) | [Active KV](../metrics/synthetic-pressure16/series.csv) and [removal events](../metrics/synthetic-pressure16/evictions.csv) | Each point in the lower panel gives gateway deletions for the same second as the bar. Seconds without events have no row. |
| [10 · Prefix reuse](prefix.png) | [Engine and client measurements](../metrics/evidence/prefix.json) | Each mean covers six requests in a fixed order, so it gives little information about tail latency. Colocated counts combine disjoint work. Both P/D stages saw the same prompts, so their counts are shown separately. |
