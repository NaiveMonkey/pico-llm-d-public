# GPU evidence

Run `python3 metrics/verify.py` from the repository root. It checks the data files against
[SHA256SUMS](SHA256SUMS) and reconciles turn counts, the three-layer tables, historical exploration counts, selected HTTP outcomes, missing token
usage, isolated transfers and eviction totals. No GPU, network or private files are needed.

[manifest.json](manifest.json) indexes 60 scrape windows on two NVIDIA RTX A6000 GPUs.
There are 48 Pi windows, five diagnostics and seven synthetic windows. Six additional
serial routing trials are included as summaries only. Each run name identifies a capture.
Some diagnostic windows overlap the continuous recovery trace. Never add those observations twice.

## Experiment map

Start with [validation](#start-with-the-four-validation-runs) for the user experience.
To trace how we chose the load, read the sweep **before** validation. The sweep
varied the global dispatch limit and per-worker inflight cap together. We used
16 for both in validation and offered half the successful turns/s of the
16-slot colocated burst. This choice did not establish sustainable capacity.

### Pi agent traffic

The 48 windows below contain 867 turns. Only validation includes both the
initial and revised gateway. The other 483 turns all used the initial build.
The [runner](../app/session.py) defines the workloads. Each run's `window.json`
records client concurrency and global slots separately.

| Purpose | Windows × turns | What varied or stayed fixed | Evidence |
|---|---:|---|---|
| Choose dispatch limits (sweep) | 8 × 20 | Both layouts, limits 2/4/8/16, ten interactive and ten batch Study turns per burst | [02](../plots/concurrency.png) |
| Explore steady rates | 6 × 24 | 16 slots, 25% batch, about 0.23–0.60 turns/s across trials | [Colocated](colocated-steady-1/window.json) · [Split](pd-steady-5/window.json) |
| Validate the same mix and rate | 4 × 96 | Two layouts × two builds, one run per combination | [01](../plots/validation.png) · [Layer tables](TABLES.md) |
| Locate overload | 4 × 16 | Batch burst at 2 or 16 slots per layout, queue limit 10 and timeout 10 s | [03 at two slots](../plots/queue.png) · [Rejections](evidence/gateway.json) |
| Compare priority classes (mixed) | 5 × 12 | Up to six clients, two priorities, 2 or 16 slots, including a post-recovery run | [Part 5 notebook](../notebook/queue.ipynb) |
| Size real steps (matrix) | 2 × 18 | Six topics × three modes, one client, four slots per layout | [04](../plots/capacity.png) · [Capacity math](CAPACITY.md) |
| Isolate transfers (single) | 7 × 1 | One Explain turn at a time, four slots, three colocated and four split windows | [08](../plots/nixl.png) · [Hop records](evidence/hops.json) |
| Check availability (probe) | 12 × 1 | One Study turn per probe, worker availability and limits varied | [Manifest](manifest.json) · [Recovery trace](recovery/series.csv) |

### Diagnostics and synthetic traffic

These observations are outside the Pi turn count. Some windows cover the
same events. Figure 07 reuses the concurrency-16 run from Figure 06.

| Purpose | Build and conditions | Evidence |
|---|---|---|
| Check guard, quota, cancellation, outage and recovery | Initial colocated, five diagnostic windows including a continuous recovery trace | [09](../plots/recovery.png) · [Gateway events](evidence/gateway.json) |
| Test engine prefix reuse | Initial, shared vs unique inputs on both layouts, six requests per condition, 512 input and 128 output tokens | [10](../plots/prefix.png) |
| Test routing affinity | Revised colocated, three scoring policies × two seeds, eight serial pairs per trial, summaries only | [05](../plots/routing.png) |
| Measure long-prompt pressure and eviction | Revised colocated, three windows at concurrency 4/8/16, cache retained | [06](../plots/pressure.png) · [07](../plots/evictions.png) · [Latency](#long-prompt-latency) |

## Start with the four validation runs

Each row covers one independent run of 96 scheduled turns at 16 global dispatch slots and a per-worker cap of 16, approximately 0.6002 turns/s and 25% batch traffic. A turn can generate several
HTTP requests. Success requires the agent to finish the task under the harness rules.
It does not certify the factual accuracy of an answer.
See the [paired answer review](ANSWER-REVIEW.md) for three fixed examples per layout and version.

[Measurement guide](LAYERS.md) · [Eight reproducible tables](TABLES.md) · [Aggregate worker histograms and gateway distributions](evidence/layers.json)

| Gateway version | Run | Successful turns | Completed requests |
| --- | --- | ---: | ---: |
| Initial | [Colocated](colocated-steady-initial/) | 82 | 179 |
| Initial | [Split](pd-steady-initial/) | 80 | 175 |
| Revised | [Colocated](colocated-steady-revised/) | 79 | 347 |
| Revised | [Split](pd-steady-revised/) | 77 | 179 |

The initial build collected 675 Pi turns. Its gateway missed KV events.
Engine prefix hits and NIXL transfers were observable, but the initial runs cannot
demonstrate prefix-aware placement. The revised gateway bound its event subscribers
and collected another 192 turns. Keep the versions separate. Each configuration has
one validation run per version. The other 483 turns were outside these four runs.

In the revised colocated run, index 65 timed out after 180 seconds and recorded
173 HTTP 200 responses. Its per-step usage is missing. [Reconciliation](evidence/revised.json)
reports residual engine counts separately. They cannot be assigned to that turn as
directly measured usage. The load duration includes the wait for completion.

## File conventions

- `window.json` records Pi capture and load boundaries in Unix seconds. Use
  `load_end - load_start` for throughput. Numbered steady runs are exploratory
  captures. Numbered single and probe runs follow capture order within each topology.
  Numeric sweep, mixed and overload suffixes give both the global slot limit and the per-worker inflight cap.
- `turns.jsonl` retains zero-based scheduling indices, task categories, priority
  (0 interactive, 1 batch), timing, HTTP statuses, step outcomes, file-read counts
  and numeric token usage where observed. Rows follow completion order. Join by index.
  For historical exploration only, the on_time fields
  in the manifest and the deadlines fields in revised.json
  count successful turns with positive elapsed time at most
  5, 10 or 20 seconds for interactive Explain, Study or Investigate, and 60 seconds
  for batch. Keep all scheduled turns in the denominator.
- `series.csv` retains selected Prometheus samples at the original timestamps
  (approximately two seconds apart). Labels are restricted to workload and control
  dimensions. The gateway queue is unassigned. Worker waiting and running belong to
  vLLM. A zero sample can miss a short burst. An absent series is unknown.
  Use counter differences within a process lifetime. Split recovery at restarts.
- `worker0` and `worker1` map to workers 0 and 1. In split mode they serve prefill
  and decode respectively. Count client token usage once, using decode for engine
  reconciliation. Do not add prefix hits across split stages.
- Private logs, user text, responses, file names read by the agent, account and
  connection details, raw request identifiers and prefix keys are excluded.

## Evidence map

| Question | Source and interpretation |
| --- | --- |
| How much KV did the engine report? | [Colocated](evidence/capacity-colocated.json) and [split](evidence/capacity-pd.json) contain device memory, startup log values, launch options, server-reported sequence limits and successful matrix-step lengths. Model load and available KV are rounded log values. |
| What was rejected, queued or canceled? | [Gateway](evidence/gateway.json) summarizes matched client and gateway observations. Compare [two-slot overload](colocated-overload-2/series.csv) with [16 slots](colocated-overload-16/series.csv). [Recovery](recovery/series.csv) retains intentional downtime. |
| Was KV transferred? | [Isolated samples](evidence/hops.json) separate metadata from decode counter changes. [Initial split windows](evidence/pd-initial.json) give per-window counter differences. [Revised validation](evidence/revised.json) lists deadline counts in Explain, Study, Investigate, Batch order. |
| What did prefix reuse change? | [Shared and unique](evidence/prefix.json) compares six synthetic requests per condition, 512 input and 128 output tokens each. Worker counters are end-minus-start differences. Client times are means. |
| Did routing and eviction work? | [Supplement](evidence/supplement.json) contains revised synthetic trials. [Evictions](synthetic-pressure16/evictions.csv) sums notifications and deleted gateway mappings by UTC second with events. These counts do not measure physical memory reclamation or preemption. |
| Which panels had data? | [Panel summaries](evidence/dashboard.json) retain valid point counts and extrema for nine windows using the [dashboard queries](../cluster/monitoring/dashboard.json). Empty arrays indicate missing series. |

The routing trials use eight sequential request pairs per seed and policy. Weights
are ordered as load, KV headroom and prefix match. `same` counts pairs placed on the
same worker. `second_ms` is median second-request TTFT. The pressure trials used
unique long prompts at concurrency 4, 8 and 16 with the cache retained between trials.
`tps` divides input tokens by total elapsed seconds. `median_ms` measures client TTFT.
`util` contains mean GPU utilization percentages during requests from one-second
samples. `peak_kv`, `waiting` and `running` are sampled maxima in worker order.

## Long-prompt latency

The [benchmark client](../benchmarks/client.py) sent unique prompts of about
8,180 tokens and requested 32 output tokens. All 128 requests returned HTTP 200.
Client TTFT ends at the first nonempty content delta. E2E runs through stream
completion. The engine columns average request observations across both workers.

| Concurrency | Requests | Client median TTFT (ms) | Client median E2E (ms) | Engine mean queue wait (ms) | Engine mean TPOT (ms) |
|---:|---:|---:|---:|---:|---:|
| 4 | 16 | 2248.7 | 4105.0 | 510.55 | 45.09 |
| 8 | 32 | 2717.0 | 5397.5 | 1198.95 | 76.10 |
| 16 | 80 | 4968.1 | 10379.4 | 2837.01 | 179.62 |

From 8 to 16, input throughput grew 6% while median completion time nearly
doubled. Engine waiting and time per output token both grew. These clocks
overlap, so subtracting the columns cannot isolate overhead. Request counts
and run durations differed, with one run per setting.

[Supplement](evidence/supplement.json) stores the two client medians and
the summed changes in the workers' queue and TPOT histogram sums in ms.
Divide each sum by `engine_count`, the combined request count for each
metric. The [verifier](verify.py) checks these means and the published table.
Recomputing client medians from individual requests requires private logs.
