# GPU experiment matrix

> Historical experiment protocol. The timing goals and goodput calculations
> below guided exploration. The [final analysis](../metrics/LAYERS.md) reports
> measured indicators and preserves the original assumptions for context.

See [the staged execution checklist](stages.md) for commands. Use one run ID per window. Keep raw inputs, profiles, logs and timestamps in
private artifacts. Record the deployed mode from the host profile. Send all
inference through the gateway. Run the colocated baseline before switching
to split serving. Preserve the baseline on the Mac before restarting workers.

| Question | Controlled run | Evidence to retain | Interpretation |
| --- | --- | --- | --- |
| What work does Pi produce? | Run the six-topic matrix with explain, study and investigate. | Per-step usage, read paths, tool errors, observed HTTP responses, first text and elapsed time. | Check successful tool turns against the expected files. Explain is the control. Missing usage cannot establish token growth. |
| Are sampled answers useful? | Preselect interactive indices 32, 61 and 94 in both matched 96-turn windows. | Private final answers, prompts, supplied sources and [manual ratings](stages.md#answer-review). | Report each pair and any missing answers separately from SLOs. Six cases cannot establish equivalent quality. |
| What limits concurrency? | Collect both GPUs at startup and under load. | Device IDs, HBM, model and tokenizer revisions, weights, non-KV overhead, block size, KV budget, dtype, engine limits and actual sequence lengths. | Estimate capacity per GPU at maximum and observed lengths. Compare with engine limits and the configured gateway slots. |
| Is a replica warm? | After smoke, restart. Run single once before other inference and twice more separately. | Startup log, placement, engine TTFT sum and count, prefix hits, first chunk and first text. | Compare the same worker and role. Flag retries, cache reuse and missing baselines. A health check cannot establish warmup. |
| Where is work rejected? | Send an unknown model and an excessive output limit. Use a separate quota profile and an isolated outage. | HTTP status, reason, request ID, dispatch and overflow logs. | Expect guard 404 and 400, quota 429 and stale admission 503. Distinguish queue full, timeout and placement failure. A local policy decision cannot prove an external dispatch. |
| Where is work placed? | Compare repeated and varied Pi inputs. Supplement with matched shared and unique synthetic runs. | Candidate scores, selections, per-worker prefix queries and hits, token lengths and load. | Keep synthetic results separate. Check contiguous reuse and worker choice before explaining latency. |
| Which dispatch limit? | Estimate per-worker capacity from actual matrix turns and worker logs. Sweep eligible limits from 2, 4, 8, 16 with 20 clients. | Preserve profiles, capacity reports, failures, interactive latency, queue wait, TTFT, KV peaks and turn throughput. | Check pressure and reject rates together. Select a limit after reviewing measurements. |
| What offered rate meets all targets? | Pace Pi turns at a fixed interval independently of completion. Use 75% interactive (equal shares per mode) and 25% batch study. Seed the adaptive search from measured burst throughput. Explore rates with 24 turns each. Validate finalists with 96 turns each (24 per class, at least 23 on time per class). | Scheduled and actual starts, attempts and on-time successes per class, goodput, successful batch throughput and scrape coverage. | Exclude invalid pacing. Report only tested rates. Keep burst, overload and recovery windows separate. |
| Who waits? | Run mixed and overload with the same offered work across modes. | Priority and queue outcome per request, release order, unassigned queue depth, slots, per-worker waiting, running and preemptions. | Plot the same time axis in the queue notebook. Two-second samples may miss a burst. Completion order cannot establish release order. |
| What happens under KV pressure? | Increase demand in bounded steps after the baseline. Record any changed limits separately. | KV utilization, admission reasons, preemptions, block removal events, clears and subscriber gaps. | Report the highest observed pressure. Distinguish unobserved eviction from a measured zero and block removal from pressure eviction. |
| What happens on cancellation? | Disconnect an active stream, then send a fresh probe. | Cancellation outcome, dispatch slots, worker running and waiting, KV usage and subsequent success. | Separate gateway release from engine cleanup. A cached block may remain resident. |
| Does a worker recover? | In colocated mode stop one worker, probe, restart, then ramp from a single request to mixed traffic. | Continuous scrape including downtime, snapshot freshness, worker identity, first successful request on the returned worker and later latency. | Split counter deltas at restarts. A response from the surviving replica cannot establish recovery. |
| Did KV cross workers? | In split mode isolate one successful completion with no other traffic. Repeat the application workloads. | Join metadata attempt and terminal outcome by request ID. Retain source, destination, prefix alias, rendered tokens, connector and decode-side NIXL byte, transfer and failure deltas. | Require distinct workers and positive byte and transfer deltas with no failed transfers or resets. Metadata alone is insufficient. Rendered tokens do not measure transferred bytes. |

## State between stages

Run one stage at a time. Collect and inspect its evidence before advancing.
Keep Prometheus running and retain its volume. Save a fresh run ID, UTC bounds,
profile and process start times for each window. Before an ordinary load stage,
wait for zero gateway queue depth and occupied slots, zero running and waiting
on both workers, and three consecutive healthy scrapes. Let the tenant quota
window expire. Record counter deltas within one process lifetime only.

| Transition | State to preserve or reset |
| --- | --- |
| Inference smoke to first request | Save smoke logs. Restart both workers and the gateway. Keep model downloads. Label this the first application request after engine startup. |
| First request to warm repeats | Keep workers and gateway alive. Separate windows and check placement and cache hits. |
| Matrix, mixed, overload, cancellation | Drain and reset local prefixes before independent windows. Retain state inside a workload. Save the recovery trace before waiting for idle. |
| Shared versus unique | Reset both local prefixes before each condition. Use fresh content seeds for independent trials and match the seed schedule across topologies. Record any common template hits. Record the reset result for both workers. |
| Quota override | Restart only the gateway with the override, then restore the normal profile. Its prefix index starts empty even if workers retain KV. |
| Worker outage | Keep the gateway and scraper alive. Restart only the affected workers. Capture the interruption continuously and split counter analysis at each restart. |
| Colocated to split | Back up the baseline, stop the gateway, and replace both workers with the new roles. Start the gateway with the matching profile. |

## Independent cache trials

Keep workers loaded for independent trials. Stop sending traffic, drain,
and follow the [reset procedure](README.md#reset-local-prefixes). Do not
reset between the first request and its warm repeats. Distinguish a warm
engine with invalidated local prefixes from a restarted engine. A local
reset establishes neither connector state nor KV transfer. Keep reset
events separate from observed block removals and record gateway restarts.
Never clear Prometheus history. Compare counters only within a process.

## Three-hour rental budget

Record the rental start in UTC, including provisioning and model download time.
At 150 minutes, stop troubleshooting unverified split transfer and switch to
the fallback checks. Reserve the final 30 minutes for missing baseline evidence,
backup and validation. An elapsed deadline never clears a missing requirement.
If all evidence is verified earlier, finish early. Release the instance manually.

## Before releasing the host

Check the Mac copy of the remote evidence, all client windows, scrape coverage,
dashboard queries and a regenerated queue plot. Keep a record of missing
observations and failed runs. Review results against the capacity hypothesis,
identify the constrained pool and document operational alerts and scaling choices.

The normal target includes verified split transfer. If troubleshooting ends
without that evidence, preserve the failed attempt and its diagnosis. A
fallback requires a verified two-worker colocated run, real tool traffic,
live queue and engine observations, rejection and recovery evidence, and
a measured first-versus-repeat warmup comparison. Report split transfer as
unverified in that case. Never count local mock data toward either outcome.
