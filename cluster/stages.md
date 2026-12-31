# Rental checklist

> Historical experiment protocol. The timing goals and goodput calculations
> below guided exploration. The [final analysis](../metrics/LAYERS.md) reports
> measured indicators and preserves the original assumptions for context.

Work from the Mac repository and the deployed GPU directory. Use the same
`RENTAL_ID` across Mac terminals. Check [expected evidence](experiments.md)
after each stage. Reserve minutes 150–180 for verification and backup.

| Order | Mac | GPU host |
| --- | --- | --- |
| 1 | [Transfer](README.md#transfer-from-the-mac), then [tunnel and monitoring](monitoring/README.md). | [Provision and start colocated](README.md#start-a-session) in terminal A. Use B for collection. |
| 2 | Verify three healthy targets. | Smoke, collect, stop gateway and containers, then start again without smoke. |
| 3 | Run isolated first and repeat measurements, then a study probe and matrix. | Keep the fresh deployment idle until the first Pi request. |
| 4 | Back up, estimate capacity, run burst sweeps and validate finalists with steady traffic. | Collect, drain, reset local prefixes and restart gateway only for each limit. |
| 5 | Run mixed, overload, guard and cancel. Export separate synthetic windows. | Set the selected limit. Capture logs and snapshots. Run shared and unique separately. |
| 6 | Capture recovery and failure probes. Back up before teardown. | Stop one worker, restore, then test both down. Run isolated quota override. |
| 7 | Prioritize isolated P/D transfer evidence. Repeat 3–5 with matching inputs, excluding failure probes. | Switch to pd, repeat smoke and clean restart. Keep failed launch logs. |
| 8 | Verify the final backup, dashboard and plots before manual release. | Collect final snapshots while healthy. Keep the instance until verification finishes. |

## Calibrate each topology

Check UTC time on the Mac and GPU host with `date -u` before collecting
evidence. Correct clock skew before running singles. Their gateway events
must fall inside the client load interval. Wait for three healthy scrapes
after each restart. If any scrape fails during a comparison window, keep
the invalid directory, restore monitoring and repeat that measurement.

Set `mode=colocated` or `mode=pd` in every terminal. In GPU B run
`bash cluster/nvidia/collect_artifacts.sh "$mode"` before and after each
window. Record the output directory. In Mac terminal C run separately:

```bash
python3 app/session.py "$mode" single --execute  # run three times in separate windows
python3 app/session.py "$mode" probe --execute
python3 app/session.py "$mode" matrix --execute
bash cluster/transfer.sh backup
```

Allow ten seconds between windows to exclude the preceding turn and clear
the default tenant quota. In P/D, if the first request has no NIXL baseline,
save its evidence, reset prefixes after warm repeats and run a fresh isolated
single once counters exist. Never assume an absent counter was zero.

Check the [warmup evidence](README.md#collect-isolated-evidence) and actual
reads. Set `COLLECT` to the current downloaded collection directory containing
profile.json and the worker logs. Set `MATRIX` to the matrix run directory
printed by the session runner.

```bash
report="artifacts/pico-$RENTAL_ID/capacity-$mode.json"
python3 cluster/capacity.py "$COLLECT" "$MATRIX/turns.jsonl" > "$report" && cat "$report"
```

Check usage against engine counters. Review excluded steps. If usage is absent,
resolve streaming usage before sweeping. Supply verified overrides with
`--kv-tokens W0 W1` and `--max-seqs W0 W1` if needed. Retain their sources.
The estimate rounds to whole blocks at maximum length, observed peak length
and Pi output budget. It uses the lower worker estimate and configured KV
threshold. Check any missing sequence limit manually. For the paper estimate
also record HBM, weights, activations and KV bytes/token for the actual model.

Try only eligible limits from 2, 4, 8 and 16 in ascending order. Stop on
memory errors, repeated preemptions or unhealthy targets. Skip an empty
candidate list. Save the current collection, [reset local prefixes](README.md#reset-local-prefixes),
stop the foreground gateway and run in GPU A:

```bash
slots=2  # one eligible candidate at a time
gateway_log=$(mktemp "artifacts/nvidia/$mode-gateway-XXXXXX")
echo "$gateway_log"
set -o pipefail
TZ=UTC PICO_DISPATCH_SLOTS="$slots" bash cluster/nvidia/start_gateway.sh "$mode" 2>&1 | tee "$gateway_log"
```

Wait for three fresh scrapes. On the Mac run the same twenty study clients
(ten per priority) at each limit. The runner checks live mode and limits.
A nonzero exit can include useful rejections. Inspect the evidence before
continuing. Save the regenerated profile with the collector in B.

```bash
python3 app/session.py "$mode" sweep --capacity "$report" --execute
python3 cluster/compare_sweeps.py artifacts/"$mode"-sweep-*  # narrow to this rental
```

Run `python3 cluster/compare_sweeps.py "$MATRIX"` to inspect the six turns
per mode separately. The interactive deadlines are 5 s for explain, 10 s
for study and 20 s for investigate. Require at least 95% on-time success
per interactive mode. Rank qualifying settings by interactive goodput
within the same workload. Report a miss if none qualify. The field
`sample_meets_target` applies only to the observed sample.
Compare sweep windows with other sweeps
only. Each has ten interactive study turns. Report their on-time counts and
goodput separately from batch throughput. A single sweep cannot establish
a production tail-latency objective.

For batch traffic, require 95% success within 60 seconds. Compare batch
successful turns per second among qualifying settings under equal load.
The comparison script also accepts mixed and overload directories. Keep
each workload separate. A null batch result means no batch traffic.

## Steady traffic and stress tests

Use the burst sweep to shortlist limits. For each finalist, fix the mix,
count, cache policy and topic order across both topologies. The primary steady mix is
75% interactive and 25% batch. Each group of four contains one interactive
explain, study and investigate turn plus one batch study turn. Use multiples
of 24 to balance all six topics. Keep optional `--batch-percent` overrides
separate from the primary comparison. Mixed and sweep stay at 50:50.
Rate is offered Pi turns per second. One turn can issue several gateway requests.

Set SWEEP to the burst directory for this topology and dispatch limit.
The helper recommends one rate. It never launches clients. Use only the
current rental and list completed exploration windows in chronological order.

```bash
python3 cluster/compare_sweeps.py --next-rate "$SWEEP"
# Set rate to the printed next_rate only when the action is explore.
python3 app/session.py "$mode" steady --capacity "$report" --rate "${rate:?set next_rate}" --count 24 --execute
# Set STEADY to the printed directory. Append further trials to this command.
python3 cluster/compare_sweeps.py --next-rate "$SWEEP" "$STEADY"
```

Start at half the observed successful burst turns per second. Double after a
pass or halve after a miss until both bounds exist. Test their midpoint next.
These are short trial heuristics. Stop at five valid exploration windows per
candidate or when the failing rate is within 20% of the passing rate. Keep
time for P/D, startup, drain and backup. The displayed scheduled seconds
exclude drain and setup. Stop early if the next run threatens the rental budget.

Inspect invalid pacing on the Mac and repeat that rate. Keep invalid runs
in the record. Review contradictory outcomes before continuing. If no rate
passes, report that result. Never infer a successful rate below the lowest
failure. With no observed failure the highest pass is a lower bound only.

On `validate` use the highest passing rate for an independent 96-turn run.
For a paired comparison also test the same rate and slot count on both
topologies. Keep the first topology's results before switching. A failure
under matched load is still a useful comparison. Only label the rate a
common pass when both validations pass.

Apply the same reset and warmup policy before each window. Preserve cache
state across all four cycles inside that window. Choose the comparison rate
and slots before seeing answers. On the Mac run this once per topology for
the designated matched pair. Omit `--review-samples` for other validations.
Save the colocated review sample before switching even if P/D may fail.
Set FINAL to the printed directory each time.

```bash
python3 app/session.py "$mode" steady --capacity "$report" --rate "$rate" --count 96 --review-samples --execute
python3 cluster/compare_sweeps.py "$FINAL"
if [ "$mode" = colocated ]; then
    COLOCATED_FINAL="$FINAL"
    python3 app/review.py "$COLOCATED_FINAL"  # check before switching
else
    PD_FINAL="$FINAL"
fi
```

Compare the two final directories on the Mac:

```bash
python3 cluster/compare_sweeps.py --paired "$COLOCATED_FINAL" "$PD_FINAL"
```

Record the Pi version and the model's resolved generation settings. Inspect
the workload summary for each class before interpreting latency differences.
Check token usage coverage and the per-step traces for retries and tool
errors. Retain unusual outcomes. Only repeat a faulty measurement with its
original artifacts and a documented reason. Matching token counts and reads
cannot establish answer correctness.

Use `validation_passed` for the final comparison. Each class needs 23 of 24
on-time successes. A failed SLO is a reportable measurement. A null result
means no validation was attempted in that window. Never pool exploration
with validation. Count failures in the denominator. A missed launch or a
start lag of one arrival interval invalidates pacing. Check the Mac before
attributing it to the gateway. Report the highest tested rate that passes
all four targets with valid pacing, the next failed rate if available,
and the counts for each class. Short runs are exploratory. The throughput
denominator includes the final drain. Do not pool bursts, overload or
deliberate faults with steady trials.

Compare successful turns, interactive latency, successful turns per second,
engine TTFT and sampled peak KV. Missing deltas are unavailable. At low
limits a burst can exceed the ten-entry queue. Separate queue rejection
from engine saturation. Restart the gateway with the selected limit.
Reset between independent trials and keep recovery windows continuous.

```bash
python3 app/session.py "$mode" mixed --execute
python3 app/session.py "$mode" overload --execute
# Wait for the queue and both engines to drain, then verify recovery.
python3 app/session.py "$mode" probe --execute
# Colocated only
python3 app/probes.py guard --execute
python3 app/probes.py cancel --execute
python3 app/session.py colocated probe --execute
```

Check cancellation in gateway logs, released slots, engine activity and the
follow-up turn. A client disconnect alone cannot prove engine cleanup.

## Recovery and backup

1. On the Mac save `start=$(date +%s)` and run a healthy colocated probe.
   In GPU B run `docker stop pico-worker-1`. Wait for down scrapes and probe
   again. Export may return nonzero with a worker down. Restart worker 1,
   check health and fresh snapshots, then probe again.
2. On the GPU host run `docker stop pico-worker-0 pico-worker-1` and wait for
   three down scrapes. On the Mac run `python3 app/probes.py outage --execute`.
   Restart both with `docker start pico-worker-0 pico-worker-1` even if the
   probe failed. Wait for health and fresh snapshots. Run a colocated probe
   then mixed. Verify that worker 1 actually served a request.
3. On the Mac run `python3 cluster/monitoring/export.py "recovery-$start" "$start" "$(date +%s)"`.
   Keep this continuous trace and split counter deltas at restarts.
4. Run the [quota procedure](README.md#dedicated-quota-window). Restore the
   original gateway. Back up before switching modes and after the last collection.

```bash
bash cluster/transfer.sh backup
python3 cluster/preview_queue.py "$MIXED"  # set MIXED to a private mixed run directory
python3 cluster/verify_evidence.py "$RENTAL_ID"
# When both validation windows exist, check the samples separately.
python3 app/review.py "${COLOCATED_FINAL:?set baseline directory}" "${PD_FINAL:?set paired directory}"
```

Resolve incomplete evidence before release. Review the actual first-request
timestamps, deployment settings, Grafana panels and regenerated queue figure.
If P/D remains unsuccessful after minute 150, retain the attempt and run
these commands in place of the paired checks. Record a specific diagnosis
and keep the launch exit log, failed runtime check or an isolated matched
hop with a measured flat transfer counter or rising failure counter.
A flat counter may reflect cache reuse. Retry after resetting prefixes and
check the logs before invoking the fallback. Missing samples alone cannot
prove a failed attempt. A verified transfer still needs the P/D inventory.

```bash
python3 cluster/verify_evidence.py "$RENTAL_ID" --fallback-reason "${DIAGNOSIS:?record the observed failure}"
python3 app/review.py "${COLOCATED_FINAL:?set baseline directory}"
```

Fallback review cannot certify transfer or terminate an instance.


The preview uses the Mac Python environment with Matplotlib. Inspect
`queue-preview.png` in the selected run. Review the Grafana time range
against the actual load timestamps. Export reviewed input separately for
publication. A missing NIXL failure series requires checking worker logs.
Use `--review-pd-failures "specific evidence"` only after that review.
`INCOMPLETE` blocks release. `REVIEW` and `FALLBACK_REVIEW` both require
the manual checks listed in the report. Keep any failure diagnosis private.

## Answer review

Use the same checkout throughout. The Mac runner saves the prompt, supplied
files and final answer in each selected window's private `review.json`.
Indices refer to zero-based scheduled arrivals, independent of completion order.
Resolve missing artifacts before release. A failed turn stays at its original
index even if it has no answer. Preserve it and report the failure. Never
replace a poor or failed answer with a later turn.

After release, create a private worksheet once on the Mac. The command
refuses to overwrite an existing worksheet. Omit the second directory for
a baseline-only fallback and report that no paired review was possible.

```bash
python3 app/review.py "$COLOCATED_FINAL" "$PD_FINAL" --worksheet "$COLOCATED_FINAL/ratings.json"
```

Read each pair against the prompt and the `files` field in its review.json.
Use the following checks when editing ratings.json.

| Index | Task | Check |
| --- | --- | --- |
| 32 | routing/explain | Does it explain when affinity can outweigh load among eligible workers? Check against the scheduler filters and scorers. No citation required. |
| 61 | queue/study | Does it explain both priority and starvation prevention, with support from note.md? |
| 94 | split/investigate | Does it distinguish worker selection from dispatch and metadata from KV transfer, citing both source files accurately? |

Mark each criterion pass, partial or fail. Assess factual correctness,
support for claims and required citations (evidence), and coverage of the
question and 120-word limit (completeness). Use unavailable for missing
answers. Record a short justification in notes, including any protocol
failure. Report the three pairs individually. Keep these observations
separate from SLO pass rates and avoid population-level quality claims.
Keep the files under ignored artifacts and publish only reviewed summaries.
