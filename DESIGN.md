# Serving a study agent on two RTX A6000s

**Keep colocated serving as the baseline for this workload.** In both builds it
had a shorter median successful turn and two more successful turns per 96
attempts than split serving. Splitting demonstrated working KV transfer but
added a second scheduling point. Before buying capacity I would trace repeated
model calls and tool failures. The two-slot bursts expose gateway saturation,
while the fixed-rate trials show delay even with spare dispatch slots.

## What a user waits for

[Pi](app/pi/run.py) helps a student understand the serving code. Explain is
a no-tool control, Study reads one note, and Investigate inspects two source
files. A [tool guard](app/pi/guard.ts) restricts reads to supplied copies.
Each turn starts fresh. The system instructions and tool schema can share a
prefix within a mode. The question, generated history and tool observations
vary. Each new model step sends the growing context through the gateway.
A background sweep runs Study at lower priority.

[![Pi sends each model call through the gateway to one vLLM replica or a prefill and decode pair. The response streams back through the gateway to Pi.](plots/request-flow.svg)](plots/request-flow.svg)

**Each run uses one layout.** In colocated mode the gateway picks one
replica per call. In split mode it calls worker 0 first, then sends the
prompt and transfer metadata to worker 1. The orange arrow shows the KV
data that worker 1 pulls from worker 0 via NIXL. [Prometheus and Grafana](cluster/monitoring/)
monitor the system outside the request path.

The [engine smoke check](cluster/nvidia/smoke_test.sh) is separate from app
traffic. The [client setup](app/pi/README.md) forwards only the gateway.
The renderer supplies token IDs for routing. Losing that hint can reduce
affinity. The gateway never schedules GPU kernels.

### Validation at the same offered rate

The [runner](app/session.py) schedules arrivals independently of completions,
with up to 20 clients. Each validation offered 96 turns at about 0.6002 turns/s.
The common rate was half the measured successful turn rate of the 16-slot
colocated burst. The [original search assumptions](metrics/LAYERS.md) guided
exploration. No sustainable capacity was established. Each class contributed
24 attempts. The initial gateway missed KV events. Revised runs used the ZMQ
subscription fix. Each row below is an independent run.

| [Run](metrics/TABLES.md) | Successful / 96 | OK/s | First text median / p95 (s) | Turn median / p95 (s) | Queue wait p95 (ms) | Entry to chunk p95 (ms) | Worker 0 / 1 mean TTFT (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [Initial colocated](metrics/colocated-steady-initial/) | 82 | 0.492 | 4.81 / 11.04 | 7.33 / 11.98 | 0.120 | 464.0 | 103.2 / 117.0 |
| [Initial split](metrics/pd-steady-initial/) | 80 | 0.474 | 6.32 / 14.71 | 10.63 / 17.31 | 0.125 | 1357.5 | 108.0 / 189.9 |
| [Revised colocated](metrics/colocated-steady-revised/) | 79 | 0.274 | 5.23 / 10.84 | 8.31 / 12.27 | 0.072 | 315.5 | 108.8 / 128.9 |
| [Revised split](metrics/pd-steady-revised/) | 77 | 0.458 | 7.26 / 14.79 | 10.26 / 17.30 | 0.095 | 1551.1 | 117.6 / 220.5 |

Pi times cover successful turns from launch to first nonempty text or completion.
OK/s includes drain time. Gateway timings count each request, including multiple
calls per turn. The first upstream chunk may contain metadata. Engine TTFT
covers a worker request, with prefill on worker 0 and decode on worker 1 in
split runs. These clocks overlap. See [definitions and histogram bounds](metrics/LAYERS.md).

The gateway queue sampled zero across these trials. Split decode waiting
peaked at one and three requests, with mean engine waits of 112 and 161 ms.
The split transfer counters rose by 175 and 179 with zero failures. Mean
generation intervals were 17.95 and 16.52 ms on split decode versus 12.47 and
12.62 ms across colocated workers. All four ITL p95s fall in (10, 25] ms.
The histograms cannot distinguish exact tail values or isolate network cost.

All 880 requests completed, yet 39 turns had tool errors, 17 ended at the
length limit, nine skipped a required read and one timed out. Investigate
passed all 24 execution checks in each run. In revised colocated serving,
successful Explain turns needed a median 9.72 s to first text despite using
no tools. I would trace startup, model output before visible text and remote
communication on the same calls to understand that delay.

| Same run order | HTTP statuses recorded | Recorded input tokens | Recorded output tokens |
| --- | ---: | ---: | ---: |
| Initial colocated | 179 | 119,202 | 49,794 |
| Initial split | 175 | 115,047 | 50,651 |
| Revised colocated | 347 | 115,644* | 50,921* |
| Revised split | 179 | 118,308 | 50,859 |

\* Sums use available Pi step records. Revised colocated [turn 65](metrics/colocated-steady-revised/turns.jsonl)
timed out at 180 seconds with 173 HTTP 200 responses and missing step usage.
It extended the load window. [Engine residuals](metrics/evidence/revised.json)
cannot be assigned to that turn directly. Tool paths, lengths and retries
varied. One run per layout and version cannot isolate the effect of the fix.
[Answer review](metrics/ANSWER-REVIEW.md) also found successful turns that
failed to answer the question.

## Cluster and capacity

[Launch](cluster/nvidia/start_worker.sh) pins one vLLM 0.35.0 container to
each full 48 GB RTX A6000, TP=1. Independent GPUs let both layouts use the
same hardware without time slicing or cross-GPU tensor parallelism. The
GLM-4.7-Flash-AWQ model fits on one GPU and supports the tool parser. Its
16.95 GiB load plus runtime use and activations would leave little room for
KV on a 24 GiB device at the same 90% memory target. The larger devices
leave over 21 GiB of final KV payload each. No smaller GPU was benchmarked.

- **Colocated** gives two complete replicas and keeps a request's KV local.
- **Split** dedicates worker 0 to prefill and worker 1 to decode. This isolates
  phase demand but requires a transfer and holds decode capacity during
  prefill. Losing either role breaks the pair. There is only one choice per role.

AWQ reduces weight storage. The model's FP16 MLA cache stores a compressed
latent and rotary key per layer. Both layouts use the same model.

```text
bytes/token = 47 × (512 + 64) × 2 = 54,144
bytes/block = 16 × 54,144 = 866,304
paper blocks = floor((target bytes − consumed bytes − peak activation bytes) / 866,304)
sequences per GPU = floor(blocks / ceil(sequence tokens / 16))
```

| Per GPU | Paper KV | Final blocks | At 16,384 tokens, paper → final | At measured peak, paper → final |
| --- | ---: | ---: | ---: | ---: |
| Colocated | 23.99 GiB | 26,510 | 29 → 25 | 4,555 tokens, 104 → 93 |
| Split | 23.07 GiB | 28,596 | 27 → 27 | 4,835 tokens, 94 → 94 |

The [capacity report](metrics/CAPACITY.md) traces the colocated reduction
to post-warmup resizing. Split workers disabled extensible allocation.
Peak lengths are single steps from successful matrix turns. These bounds
assume independent sequences. A single sequence cannot pool both GPUs.

The 16,384 context cap leaves room for tool history beyond observed steps.
A 32k prompt exceeds it. The engines reported chunked prefill and
`max_num_seqs=256`. The launcher left batching limits at engine defaults
to vary gateway concurrency first. The resolved `max_num_batched_tokens`
was not captured. vLLM owns continuous batching, block allocation, waiting
and preemption. The [generated profile](cluster/nvidia/generate_profile.sh)
sets both global slots and each worker's inflight cap to the sweep value
(2, 4, 8 or 16). Validation used 16 globally, even with two replicas.

## One request through the gateway

The [handler](src/pico_llm_d/request_handler/handler.py) queues **before**
placement. This differs from the assignment diagram. A queued request holds
no worker reservation, so a long wait cannot pin an idle GPU or lock in
an old cache hint. The trade-off is that admission can succeed and placement
can still fail. The queue has no per-worker depth until vLLM receives work.

| Decision and code | Rule | What the client can see |
| --- | --- | --- |
| [Guard](src/pico_llm_d/guardrails/guardrails.py) | Allow the served model and check either `max_tokens` or `max_completion_tokens` against 4,096. | 404 for model, 400 for invalid, conflicting or excessive limits |
| [Admit](src/pico_llm_d/admission/controller.py) | Require a snapshot within 3 s and at least one fresh worker below 90% active KV. Then charge the tenant. | 503 if stale or out of headroom, 429 with [Retry-After](src/pico_llm_d/gateway/exception_handlers.py) for quota |
| [Queue](src/pico_llm_d/flow_control/controller.py) | Allow ten waiting entries. Expire after 10 s and [check again before release](src/pico_llm_d/flow_control/processor.py). | 503 for full or expired queue |
| [Place](src/pico_llm_d/scheduler/scheduler.py) | Recheck role, [freshness, KV and inflight limits](src/pico_llm_d/scheduler/filters.py). Reserve one worker or the pair together. | No eligible target or failed reservation ends the attempt locally with 503 |
| [Dispatch](src/pico_llm_d/dispatcher/dispatcher.py) | Send to the selected target or execute the two stages in order. | Upstream response or failure, with no rerouting loop |

### Output limits and the measured builds

[Pi](app/pi/run.py) requests up to 1,024 output tokens per model call. The
gateway accepts explicit budgets up to 4,096 across clients. A smaller budget
can bound decode work and slot occupancy. The engine's 16,384-token context
also has to fit the input. In split mode the [dispatcher](src/pico_llm_d/dispatcher/dispatcher.py)
sets prefill to one token and preserves the client's limit for decode.

**Post-experiment correction.** Both GPU builds checked only `max_tokens`.
The [recorded guard probe](metrics/evidence/gateway.json) exercised that field.
A local Pi replay sent `max_completion_tokens`, which the old guard overlooked.
Worker counters for generation requests averaged a requested limit of 1,024
in every validation run. All 17 Explain length stops reached 1,024 tokens.
Increasing that budget could allow longer answers and consume more decode time.
The effect on task success is unknown.

The submitted [schema](src/pico_llm_d/gateway/schemas.py) requires a positive
integer for either non-null field. The guard rejects two non-null limits even
when equal, before admission. If both are absent or null, engine defaults still
apply. The gateway does not impose a default output budget. Validation errors
no longer print request bodies. [Gateway tests](tests/integration/test_gateway.py)
and [split dispatch tests](tests/unit/test_dispatcher.py) verify the correction
locally. All GPU measurements predate this change.

The [tenant window](src/pico_llm_d/admission/rate_limiter.py) allows 100
requests per 10 seconds per tenant in one gateway process. The
[base settings](configs/local-fake-pd.json) also bound consecutive interactive
releases to two while batch waits. [Priority](src/pico_llm_d/flow_control/policies/priority.py)
chooses the class, [fairness](src/pico_llm_d/flow_control/policies/fairness.py)
rotates tenants within it, and each flow is FIFO. A tenant can still consume
more GPU time with long requests. The ten-second queue timeout bounds only
one wait inside a potentially longer turn. A future deadline check should reject work
whose predicted wait plus service exceeds the remaining turn budget.

### Where the backlog formed

Selected rows from the [two-slot split overload](metrics/pd-overload-2/series.csv),
with empty labels omitted. These are separate scrapes within one second.

```text
timestamp       job      metric                                    value
1798551784.043  worker0  vllm:num_requests_running                 0
1798551784.043  worker0  vllm:num_requests_waiting                 0
1798551784.13   worker1  vllm:num_requests_running                 2
1798551784.13   worker1  vllm:num_requests_waiting                 0
1798551784.82   gateway  pico_llm_d_global_dispatch_slots_in_use   2
1798551784.82   gateway  pico_llm_d_queue_depth                   10
```

Both slots were occupied and ten requests waited outside vLLM. Short prefill
work can fall between two-second scrapes. [Gateway events](metrics/evidence/gateway.json)
separate HTTP failures from failed turns, including follow-ups and retries.

| Probe | Observed outcome |
| --- | --- |
| Guard and temporary one-request/minute quota | One 400, one 404 and one 429, all unassigned |
| Both workers down | One 503 for no fresh snapshot |
| Two-slot batch overload | Colocated 12 full + 8 expired, split 11 full + 5 expired, all 503 |
| Sixteen-slot batch overload | 31 colocated and 37 split completions, zero queue rejections in those windows |

In [mixed colocated traffic](metrics/colocated-mixed-2/series.csv), released
interactive requests waited 4,160.408 ms at p99 versus 7,652.437 ms for
batch. The batch-minus-interactive spread was 3,492.029 ms. With only 13
and 15 releases, nearest-rank p99 is the maximum. This comparison excludes
expired requests. The [queue notebook](notebook/queue.ipynb) compares both
layouts and breaks out engine waiting, running and preemptions.

### Which worker wins?

[Scoring](src/pico_llm_d/scheduler/scorers.py) uses the larger of local
inflight and engine running plus waiting to limit double counting.
Lower relative load scores higher. The [gateway](src/pico_llm_d/gateway/app.py)
adds free KV fraction and twice the fraction of complete prefix blocks matched
for colocated and prefill workers. Decode uses load and headroom alone.
A full match can outweigh a load penalty among eligible candidates.
[Equal scores](src/pico_llm_d/scheduler/picker.py) rotate in sorted order.

Two experiments separate engine reuse from the gateway's routing decision.

1. **Initial build.** The gateway missed KV events. In the [fixed-length
   colocated test](metrics/evidence/prefix.json), vLLM still reported 1,600
   hit tokens out of 3,072 shared queries versus zero on unique inputs.
   Mean client TTFT was 133.4 vs 168.9 ms. Prefix reuse avoids duplicate
   work on matching blocks. Paging organizes memory in blocks. These
   counters do not quantify physical bytes saved by either mechanism.
2. **Revised build.** The NVIDIA profile makes the [subscriber](src/pico_llm_d/data_layer/kv_events/subscriber.py)
   bind locally. In [serial repeated pairs](metrics/evidence/supplement.json)
   across two seeds, prefix weighting returned 16/16 repeats to the same
   worker and produced 32,256 hit tokens. Load alone and load plus headroom
   each returned 0/16 with zero hits. Median second-request TTFT was
   115–122 ms with affinity versus 277–284 ms for the controls. Concurrent
   Pi traffic can change these choices.

vLLM evicts cached blocks. The [indexer](src/pico_llm_d/data_layer/prefix_cache/indexer.py)
deletes the corresponding worker mappings or clears the worker on reset.
A missed invalidation leaves a ghost match that can misdirect placement.
[Long-prompt pressure](metrics/synthetic-pressure16/evictions.csv) produced
13,005 block removals and 13,005 mapping deletions. Active KV peaked at
15.47% and neither preemption counter increased. The tests did not trigger
full-KV rejection. After admission, vLLM can still face pressure as outputs grow.

## Hop, cancellation and recovery

[Split dispatch](src/pico_llm_d/dispatcher/dispatcher.py#L143-L224) selects
no additional workers. The scheduler already chose decode then prefill.
The dispatcher sends non-streaming prefill with a one-token cap, extracts
`kv_transfer_params`, releases the prefill reservation and forwards the
metadata with the decode payload. The decode engine pulls KV through
`NixlPullConnector`. The gateway never copies tensors. Colocated requests
stay on one worker and emit no hop. The physical transport was not identified.

**What can overlap?** The [scheduler](src/pico_llm_d/scheduler/scheduler.py)
reserves one inflight position on each worker together. Within a request,
decode dispatch waits for the prefill response. Once prefill finishes, the
[handler](src/pico_llm_d/request_handler/handler.py) releases just that position.
It holds the decode position and global dispatch slot until response cleanup.
A second request can therefore start prefill while the first streams, provided
another global slot and a decode position are available. Either limit can
leave prefill idle. This describes gateway reservations and dispatch order.
It does not establish simultaneous GPU kernel execution.

Across 449 Pi turns in P/D, the decode worker recorded **872 NIXL transfers**
and zero transfer failures. We summed counter changes within each window,
excluding synthetic traffic and smoke tests.

| Pi P/D scope | Windows | Turns | Transfers | Transfer failures |
|---|---:|---:|---:|---:|
| [Initial build, all Pi runs](metrics/evidence/pd-initial.json) | 21 | 353 | 693 | 0 |
| [Revised build, steady validation](metrics/pd-steady-revised/series.csv) | 1 | 96 | 179 | 0 |

The initial total includes exploratory runs and the 175 transfers from
[initial steady validation](metrics/TABLES.md). The totals cover different
workloads and durations, so they cannot measure the effect of the revision.

[Figure 8](plots/nixl.png) uses [four of the initial transfers](metrics/evidence/hops.json)
as a functional check. Each window isolated one Pi Explain request, one
metadata handoff and one decode transfer. This lets us attribute the byte
counter change to one request and check it against the missing KV blocks.
The four samples cannot characterize typical latency or tail behavior.
Distinct prefix aliases can share early blocks.

| Worker 0 → 1 | Prefix | Prompt / output tokens | Decode hit tokens | Decode NIXL bytes Δ | Decode TTFT ms | Pi first text s |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| First observed | prefix-1 | 118 / 883 | 0 | 6,930,432 | 664.2 | 9.34 |
| Next | prefix-2 | 119 / 827 | 80 | 2,598,912 | 71.9 | 8.13 |
| Next | prefix-3 | 119 / 920 | 80 | 2,598,912 | 69.1 | 9.11 |
| After cache reset and gateway restart | prefix-4 | 116 / 748 | 0 | 6,930,432 | 88.0 | 7.59 |

The first and fourth requests each moved eight blocks. The later one was
much faster even without hits. The intervening requests each needed three
blocks. This is consistent with a first-use cost, but the reset did not
restart the engines and the prompts varied. These samples cannot isolate
warmup from other latency sources. Decode TTFT also ends well before the
user sees text. Neither clock measures completion of a tool turn.

**Client disconnect.** The [disconnect watcher](src/pico_llm_d/gateway/disconnect.py)
cancels pending work. Queue cleanup removes the entry, and the
[stream handler](src/pico_llm_d/request_handler/handler.py) closes upstream
and releases local state. vLLM owns request teardown and KV block reuse.
The [cancel probe](metrics/evidence/gateway.json) closed after content on a
200 stream. The gateway recorded one cancellation. Slots and both engines'
running and waiting gauges returned to idle for at least two samples.
These observations cannot time physical reclamation.

**Worker restart.** In the [continuous trace](metrics/recovery/series.csv),
the [recovery checks](metrics/evidence/gateway.json) passed 74 seconds after
each restart command, first for one worker and later for both. Checks required
three healthy scrapes and refreshed snapshots. The gateway currently allows
fresh eligible workers up to the full cap. In production I would first run a
representative tool turn, then increase the cap in stages while checking
interactive p99 and execution success against healthy peers. Roll back on
regression. This ramp is a proposal. The [recovery plot](plots/recovery.png)
shows availability only.

## When a local request fails

[OverflowPolicy](src/pico_llm_d/overflow/policy.py) makes a decision only.
The deployed mapping is empty and overflow is disabled. A 429, 500 or
`slice_oom` stays local. Only a 503 or 529 before response start and
before any previous overflow attempt can qualify. The [handler](src/pico_llm_d/request_handler/handler.py)
checks selected failures such as queue full. Queue expiry and stale admission
return directly. A recorded 503 alone says nothing about an overflow decision.

**Recorded decisions.** In the [GPU runs](metrics/evidence/gateway.json),
the quota 429 stayed local (`status_not_eligible`). The two-slot overloads
recorded 12 colocated and 11 split queue-full 503s as stays
(`overflow_disabled`). There were no external dispatches.

**Fallback choice.** I would map the served model to
`QuantTrio/GLM-4.7-Flash-AWQ` at the same revision on a separately provisioned
standby pool. This preserves the tokenizer and tool parser contract while
isolating capacity failures. Use the separate overflow limiter of two attempts
per tenant per 60 seconds, allow one attempt per request and require enough
deadline budget. A standby with the same model may share model-specific
failures. No standby was provisioned.

**Local policy checks.** With overflow enabled and a test mapping, the
[policy tests](tests/unit/test_overflow_policy.py) verify that eligible 503
and 529 responses select the mapped target. The [per-tenant limiter](src/pico_llm_d/admission/rate_limiter.py)
allows two decisions to leave in a rolling 60-second window. The third stays
local while a different tenant remains eligible. These checks exercise the
decision without calling a second endpoint.

## Operating the cluster

Open the [Grafana dashboard definition](cluster/monitoring/dashboard.json)
alongside the [captured panel summaries](metrics/evidence/dashboard.json).
Start with scrape health and outcomes, compare queue depth and wait p95
against each engine's running and waiting gauges, then inspect worker
selections, prefix hits, KV fraction, preemptions and NIXL bytes. Check
overflow decisions separately. Empty series are unknown. The dashboard's
queue p95 and the event-based p99 above use different statistics.

### Four proposed production alerts

These starting thresholds need calibration on longer runs. They were not
deployed during the experiment.

| Signal | Trigger | First action |
| --- | --- | --- |
| Worker unavailable | A required role fails three consecutive scrapes or the gateway repeatedly rejects stale snapshots for 30 s | Check the collector and worker, then warm the recovered role before restoring traffic. |
| Repeated agent failure | Two consecutive 10-minute windows show rising tool-error rates or process timeouts for the same class | Split queue expirations from tool errors, retries and slow generation. Pause batch growth. |
| Active KV pressure | A worker stays at or above 90% KV for 1 minute and preemptions increase | Reduce admitted context or concurrency and inspect long-lived sequences. |
| Split transfer failure | Decode failed-transfer counter increases within 5 minutes | Stop adding split traffic and check connector health and counter resets before resuming. |

### What to change at ten times the offered rate

The dispatch-limit hypothesis held for the [two-slot bursts](plots/queue.png).
Across validation runs, sampled peaks reached only 7/16 slots colocated
and 8/16 split. Active KV stayed below 2.1% and preemption counters were
flat. Short spikes remain possible. For [long synthetic inputs](plots/pressure.png),
raising concurrency from 8 to 16 raised input throughput from 11,370 to
12,099 tokens/s while median TTFT rose from 2.72 to 4.97 s. Both GPUs
averaged over 96% utilization at 16. This cannot separate compute from memory
bandwidth or establish the bottleneck for Pi.

At roughly six offered turns/s, I would first bound repeated agent steps,
measure uncached input tokens and decode occupancy per successful turn,
and replay the mix in rate increments. Protect interactive latency by
limiting background work and rejecting attempts with insufficient time
remaining. The experiment used fixed containers with no autoscaler.

- Scale **prefill** when uncached tokens/s and prefill waiting rise with
  TTFT while decode has spare slots. Check routing affinity before adding a GPU.
- Scale **decode** when long generations keep decode slots occupied and
  waiting grows while prefill remains healthy. Account for slots held during
  prefill and verify transfer bandwidth before adding consumers.
- If transfer errors or transfer time grow first, investigate the connector
  and link before expanding either pool. For colocated service, each new
  replica also starts with an empty local cache.

Three changes would be premature here. Raising concurrency blindly can
increase TTFT with little throughput gain. Extending queue timeouts lets
already-late turns occupy the queue. Duplicating the entire split deployment
adds cold caches and cost even if only one phase is constrained.
