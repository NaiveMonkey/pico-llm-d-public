# One turn can generate many requests

[All eight tables](TABLES.md) · [Figure 1](../plots/validation.png) · [Queue notebook](../notebook/queue.ipynb)

Four independent runs each offered 24 Explain, 24 Study, 24 Investigate and 24 background Study turns. The common rate (0.6002 turns/s) was fixed before validation at half the observed successful turn rate of the 16-slot colocated burst. Each run had 16 global slots, a per-worker cap of 16 and up to 20 clients. A cold local prefix cache after reset does not imply a cold engine process. The design supports a matched comparison at one load. Sustainable capacity remains unknown.

## What the counts tell us

- **Agent.** 318 of 384 attempts passed the execution checks. The 66 failures comprise 39 turns with tool errors, 17 ending at the length limit, nine Study turns missing the required read and one process timeout. These categories describe observed symptoms. A missing first text can overlap a failure. Investigate succeeded on all 96 attempts across runs. A successful read can still lead to a poor [answer](ANSWER-REVIEW.md).
- **Serving.** The same windows contain 880 released and completed requests and 880 HTTP 200 observations. Queue wait p95 was at most 0.125 ms per run. Even the largest observed queue wait was under 0.2 ms. Gateway queueing offers little explanation for seconds of user delay here. [Overload](evidence/gateway.json) tested a different operating point.
- **Engine.** The split decode worker had mean waiting times of 112.28 and 160.98 ms, compared with 0.12–1.69 ms across colocated workers. Peak sampled decode waiting was one and three. NIXL recorded 175 and 179 transfers with no failed transfers. Waiting and transfer can overlap. These measurements do not isolate a transfer penalty. In both versions, successful turns had a lower median completion time on colocated workers. Output lengths, cache history and tool paths varied, with only one observation per layout and build.

### Why the revised colocated run needs special care

[Turn 65](colocated-steady-revised/turns.jsonl) reached the 180 s process timeout with 173 HTTP 200 responses. That is 49.9% of 347 responses but only one of 96 turns. The other 95 turns account for 174 logged model steps. The request median was 0.942 s while the all-turn median was 8.47 s. The timeout appears in the maximum (180.03 s), outside the all-turn p95. It extended drain time to a total load window of 288.42 s, reducing observed successful throughput to 0.274 turns/s.

Worker 1 recorded 835,600 prefix hits on 872,755 queried tokens. Its 95.7% hit rate weights tokens, so repeated long contexts can dominate it. The [engine residual](evidence/revised.json) is 797,850 input and 6,117 output tokens beyond recorded Pi usage. Neither the residual nor individual latency samples can be reliably assigned to that turn. All responses remain in the request distribution. The short median and high hit rate are insufficient evidence for a routing improvement.

## How to read the clocks

| Layer and unit | Start and end | Aggregation |
| --- | --- | --- |
| [Pi](../app/pi/run.py), one scheduled turn | Immediately before Pi process launch to the first nonempty [text delta](../app/pi/guard.ts), or through exit and result collection. Includes startup, remote calls, tools and retries. Scheduling lag is separate. | First text can precede the final answer. Successful-turn distributions require success and observed text. All-turn elapsed times include failures. |
| [Gateway](../src/pico_llm_d/request_handler/context.py), one request | Queue entry to release. Dispatch to first upstream chunk excludes queueing. Handler entry to that chunk includes it. Stream runs from that chunk to logical finish. Request E2E runs from handler entry to logical finish before cleanup. | Per-request entry-to-chunk equals total minus stream duration in the same log record. The first chunk may carry role metadata. It cannot establish token or text arrival. |
| vLLM, one worker request | Engine request arrival to first token (TTFT) or engine completion (E2E). Waiting, prefill and decode are vLLM's own phase timers. Split worker 0 produces the prefill result and worker 1 runs the decode request. | Report workers separately. A split request appears on both. Phase labels describe local accounting, including prefill time reported on the decode worker. |
| vLLM, generation | After the first token through subsequent generation. TPOT gives each request's average time per output token one vote. ITL counts intervals between successive generated tokens. | Pool histogram deltas for both full replicas or use only split worker 1. Verify interval count equals generated tokens minus first tokens. NIXL durations are per connector transfer. |

Success requires a clean process exit, final stop, no error step or tool errors and the expected file reads. Throughput divides all successful turns by load end minus load start, including drain. Reads count tool starts. Step and token totals include observed failures and repeated context, with missing steps excluded. In successful turns Explain had one HTTP response and no reads, Study and Batch two responses and one read, Investigate two responses and two reads. Two reads can occur in one step.

Medians average the middle pair for even samples. p95 uses sorted rank ceil(0.95 × count). With fewer than 20 observations it is the maximum. Compare populations side by side. Subtracting separate averages or percentiles cannot identify overhead. Linking engine, request and turn clocks would require correlated traces.

## Reproduction and limits

Run `python3 metrics/layers.py` to print [TABLES.md](TABLES.md). The [verifier](verify.py) compares that output byte for byte. Inputs are the four validation directories in the [index](README.md), [residuals](evidence/revised.json) and [aggregate evidence](evidence/layers.json).

- The export matched unique completed gateway log entries inside each capture window to Pi HTTP counts. Only median, p95 and maximum in milliseconds are released for each timing. Public readers can check counts and quantile ordering. Recomputing request quantiles from individual log lines requires the private source.
- Worker histograms retain after-minus-before counts, sums (seconds or bytes) and cumulative upper bounds (`le`, with `inf` covering all observations). Creation timestamps were unchanged. The first bucket reaching the p95 rank bounds that percentile. For example, (10, 25] ms means above 10 and at most 25 ms. No interpolation or raw percentile is implied. Means use total sum divided by total count.
- Approximately two-second scrapes give sampled gauge peaks independently per series. Short bursts may be missed and peaks need not coincide. Prefix hit rate uses changes in hit and query token counters on each worker. Preemptions are counter increases. The verifier reconciles TTFT and split transfer deltas with public scrapes.
- The [original search](../cluster/stages.md) used assumed completion budgets of 5/10/20/60 seconds and 95% timely success per class. These were project choices without quantitative calibration or an industry standard. The search found no qualifying validation load. Historical fields and scripts remain for provenance. This evaluation uses measured indicators without deadline scoring, deadline-based goodput or replacement targets.
