# Design: binding a study turn to workers

## Boundary and workload

Pi runs on a laptop. A user turn can involve several completion requests separated by local tool calls. The system
prompt and tool definitions can repeat within a mode; the question, tool results and generated history vary. The no-tool
mode is a control, not proof of agent execution. Check completed reads and recorded tokens before grouping turns.

For the primary comparison, replay the same task order, source snapshot,
tool permissions, model revision, arrival schedule and cache procedure.
Let the serving stack apply its sampling defaults. Keep natural differences
in generated lengths, tool sequences, retries and failures. Compare those
distributions alongside turn latency. A shorter answer can finish faster
even when the serving path is unchanged. The synthetic prefix benchmark
uses fixed generation settings for a separate diagnostic.

The GPU host runs one gateway, a renderer and two independent TP1 workers. Browser dashboards and the external scraper
stay on the laptop. Remote client latency affects turn time, but the worker polling and placement loop runs on the GPU
host. Measure host contention as well as GPU activity before attributing a slowdown to the engine.

## Turn deadlines

Interactive (priority 0) means the user is waiting. Batch (priority 1)
runs in the background. A turn covers one question through the final response,
including all model calls and tools. The target is at least 95% on-time
success for each interactive task mode separately.

The experiment uses 5 seconds for explain, 10 seconds for study, and 20 seconds
for investigate. These are product targets. Measure from Pi launch through
completion, including tool execution and retries. Count an on-time success
only when the runner validates the required reads and completion within the
deadline. This measures protocol completion, not the quality of the answer.

For each mode, divide on-time successes by all offered interactive turns,
including rejected, timed-out and failed turns. Count a retried turn once.
Goodput is on-time interactive successes per second of the entire load window,
excluding scrape padding. Keep batch turns and deliberate fault probes separate.
Report counts alongside ratios. The sequential matrix covers all three modes.
The mixed and sweep workloads measure study under contention. Steady
trials schedule turns by clock independently of previous completions. They
allocate 25% of turns to each interactive mode and 25% to batch study.
These shares count user turns. Tool use can change the completion request mix.
Mixed and sweep runs use equal numbers of interactive and batch study turns.
Use 24 turns to explore a rate and an independent 96-turn window to
validate it. Each class needs at least 23 of 24 on-time successes in
validation. This is a sample result, not a production guarantee.
Require all four targets within the same window. Keep the offered rate,
launch lag and observed throughput separate. Up to 20 Pi clients may run
at once. Missed launches invalidate the trial for server capacity claims.

Batch turns share a 60-second deadline across task modes. At least 95% of
all offered batch turns must succeed within that time. Among eligible
settings, maximize successful batch turns per second of wall-clock load.
A late success contributes to throughput but misses the deadline. In mixed
traffic, check interactive targets separately. A batch-only overload window
measures stress behavior and cannot establish interactive performance.

## Who owns a request?

1. [HTTP entry](src/pico_llm_d/gateway/app.py) reads tenant and
   priority. [Guardrails](src/pico_llm_d/guardrails/guardrails.py) check model and explicit output
   limits. [Admission](src/pico_llm_d/admission/controller.py) checks snapshot age, KV headroom and a tenant **request**
   window, not a token budget. A fresh worker does not guarantee an eligible P/D pair later.
2. [The handler](src/pico_llm_d/request_handler/handler.py) asks the renderer for token IDs. Failure can remove the
   prefix hint. [The queue](src/pico_llm_d/flow_control/processor.py) holds **no worker assignment or reservation while
   waiting**. At release it takes a logical dispatch slot. The default experiment profile has four slots, ten waiting
   entries and a ten-second queue deadline. This is a timeout, not a prediction at admission.
3. Within a flow, requests are FIFO. Tenants rotate within a priority. If both classes stay backlogged, the configured
   interactive burst limit is two. Check release order; model completion order is not queue order.
4. [Placement](src/pico_llm_d/scheduler/scheduler.py) uses current eligibility
   and [scores](src/pico_llm_d/scheduler/scorers.py). The load signal is max(engine running + waiting, local inflight).
   This includes worker waiting without adding overlapping counts twice. KV headroom and contiguous prefix affinity also
   contribute; decode does not use the prefix score. Only selected workers are reserved. A failed selection does not
   bounce between workers.
5. [Dispatch](src/pico_llm_d/dispatcher/dispatcher.py) sends a single request in colocated mode. Split placement selects
   decode then prefill, reserves both and sends HTTP to prefill first. Decode capacity is held during prefill. The
   gateway relays metadata, not tensors. Look for decode-side NIXL transfer counters and failures, separately from
   metadata events. With only one candidate per role this is not a test of multi-prefill routing.
6. The engine owns its internal queue, batching, preemption and physical KV allocation. Gateway cleanup releases local
   state, not proof of memory reclamation. A stale prefix hint can survive a missed eviction; check event continuity and
   actual cache hits. A 200 health check is not a warm turn.
7. [Overflow](src/pico_llm_d/overflow/policy.py) is decision-only. The default profile has no external destination.
   Quota errors, internal errors and slice OOM stay local; unavailable or overloaded responses are not evidence of a
   remote dispatch. No hosted fallback has been validated.

## Evidence to collect

For each actual GPU, record HBM, loaded weights, non-KV overhead, block size, model revision, cache dtype and resolved
engine limits. Estimate sequences as floor(usable KV bytes / (bytes per token × block-rounded length)) at the configured
maximum and at measured turn lengths. Use the actual model layout and measured engine cache budget, not a generic model
formula. Compare the bound to reported capacity, per-worker limits and gateway slots. Do not sum two independent memory
pools as if a sequence spanned them.

Hypothesis: at the default settings the configured gateway slots may constrain concurrency before KV exhaustion. Vary offered
demand first. Check queue wait, running/waiting, preemptions, prefix hit/query deltas, actual input/output tokens and
transfer volume together. Separate smoke, first turn, steady runs and recovery. Missing counters are unknown. Report
observed rejections, recovery and eviction counts only after measurement.

## Operational choices

Investigate (1) stale worker observations, (2) sustained queue expiration or interactive latency above its objective,
(3) KV pressure accompanied by preemption, and (4) failed transfers or a missing decode worker. Calibrate thresholds
from measured traffic. At higher demand distinguish uncached prompt work from long-lived decode slots before adding
capacity. Do not blindly raise concurrency, extend deadlines or duplicate the entire deployment. There is no automatic
scaling or automated warmup ramp here.

## Results

Pending hardware runs. Link each conclusion to a reviewed window, resolved profile and notebook output. Report sampling
gaps and failed turns alongside successes.
