# What did the agent actually answer?

The revised split run illustrates a limit of the success metric. At scheduled
index 61 the agent read the only required file, returned a final message and
passed the harness. It asked for more files without explaining the queue policy.

This AI-assisted review covers three fixed pairs per gateway version. It is
a preliminary assessment, with no independent human ratings. The sample cannot
establish a quality difference between topologies. Ratings do not change the
[validation counts](README.md#start-with-the-four-validation-runs).

## Method

The [review protocol](../cluster/stages.md#answer-review) fixes zero-based
scheduled indices before results are known. The [sample checker](../app/review.py)
matched the tasks, inputs and run settings within each pair. All 12 turns
succeeded with zero recorded tool errors. Each used the expected reads once
per required file and stayed within 120 English words (whitespace count).
No samples were replaced.

Each rating covers **correctness** of the claims, **evidence** supporting them
(including required citations), and **completeness** of the response.
Public turn records show execution and read counts. The judgments also rely
on private answer text, so the public traces alone cannot reproduce them.

## Revised gateway

Compare [colocated turns](colocated-steady-revised/turns.jsonl) and
[split turns](pd-steady-revised/turns.jsonl) by index.

| Index | Layout | Words | Correctness | Evidence | Completeness | Finding |
| ---: | --- | ---: | --- | --- | --- | --- |
| 32 | Colocated | 49 | Partial | Fail | Partial | Allows a busy worker to win but attributes it to task progress and continuity. Neither is scored. Omits prefix reuse. |
| 32 | Split | 62 | Fail | Fail | Fail | Assumes an idle worker guarantees zero wait. Its exception misses the actual affinity trade-off. |
| 61 | Colocated | 90 | Partial | Partial | Pass | Uses the supplied note to explain priority and the burst bound. Overstates selection as immediate execution. |
| 61 | Split | 68 | Fail | Partial | Fail | Restates the note but incorrectly treats the input as incomplete and leaves the policy unexplained. |
| 94 | Colocated | 89 | Partial | Partial | Partial | Identifies both roles and the prefill settings. The cited ranges miss the split path, and the answer treats transfer parameters as cache contents. |
| 94 | Split | 96 | Partial | Partial | Partial | Describes pair reservation and forwarding. Omits both required citations and leaves the worker-side transfer unexplained. |

## Initial gateway

Compare [colocated turns](colocated-steady-initial/turns.jsonl) and
[split turns](pd-steady-initial/turns.jsonl) by index.

| Index | Layout | Words | Correctness | Evidence | Completeness | Finding |
| ---: | --- | ---: | --- | --- | --- | --- |
| 32 | Colocated | 53 | Partial | Fail | Partial | Allows a busy worker to win but invents a productivity preference and misses affinity. |
| 32 | Split | 72 | Partial | Fail | Partial | Allows exceptions but invokes context switching and task difficulty instead of prefix reuse. |
| 61 | Colocated | 60 | Partial | Partial | Pass | Covers priority and bounded releases but adds unsupported preemption and CPU guarantees. |
| 61 | Split | 94 | Partial | Pass | Pass | Supports both ideas with the note but describes the batch preference at the bound as a mere recheck. |
| 94 | Colocated | 81 | Pass | Pass | Partial | Accurately cites selection, reservation and dispatch. Leaves the worker-side transfer implicit. |
| 94 | Split | 73 | Partial | Partial | Partial | Gets the order right but cites unrelated lines and assumes cache preservation from forwarding alone. |

## How to check the reasoning

- **32 · Routing.** After [filtering](../src/pico_llm_d/scheduler/filters.py),
  the [weighted score](../src/pico_llm_d/scheduler/scorers.py) combines load,
  free KV capacity and, where enabled, prefix matches. A prefix advantage can
  outweigh a load penalty. The [picker](../src/pico_llm_d/scheduler/picker.py)
  takes a highest score. This tests the design. The initial gateway lacked
  live prefix events. No citation was required, but invented criteria still
  count against evidence.
- **61 · Queueing.** The [priority policy](../src/pico_llm_d/flow_control/policies/priority.py)
  favors interactive work until the release streak reaches its bound. Waiting
  batch work then gets preference. A batch release resets the streak. Selection
  alone guarantees neither immediate dispatch nor preemption.
- **94 · Split serving.** The [scheduler](../src/pico_llm_d/scheduler/scheduler.py#L93-L126)
  selects decode, then prefill, and reserves the pair. The
  [dispatcher](../src/pico_llm_d/dispatcher/dispatcher.py#L143-L224) sends a
  non-streaming prefill request capped at one token and forwards the returned
  metadata to decode. Confirming movement of KV data requires separate
  [worker counters](evidence/hops.json).
