# How many sequences fit on one RTX A6000?

At the 16,384-token context limit, the final KV pools fit **25 independent
sequences per colocated worker** and **27 per split worker**. The gateway
allowed at most **16 simultaneous dispatches across the deployment** during
validation. A Pi turn can make multiple sequential dispatches.

Run `python3 -m cluster.capacity_report` at the repository root. The
[calculator](../cluster/capacity_report.py) reads both worker records and
recomputes lengths from successful matrix turns using [the original sizing
routine](../cluster/capacity.py). All calculations are per GPU, TP=1. Both
workers in each topology reported the same capacity.

## Bytes per token

The [exact AWQ model revision](https://huggingface.co/QuantTrio/GLM-4.7-Flash-AWQ/blob/88e3d3d913c0d97c8f505cdc03433c48226bedc3/config.json)
has 47 layers, KV latent rank 512 and a 64-element rotary key. The workers
used TRITON_MLA with FP16 KV. AWQ quantizes the weights. For each layer,
[vLLM's MLA implementation](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/model_executor/layers/attention/mla_attention.py#L497-L505)
stores one compressed latent shared by K and V plus the rotary key.
The [page calculation](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/kv_cache_interface.py#L493-L540)
therefore counts that vector once. Both deployments used the same model.

```text
KV bytes/token = 47 × (512 + 64) × 2 = 54,144 B = 52.875 KiB
KV bytes/block = 16 × 54,144         = 866,304 B = 846 KiB
```

The four [isolated decode transfers](evidence/hops.json) provide an independent
check. With zero hits, prompts of 118 and 116 tokens each occupied eight blocks
(6,930,432 bytes). With 80 cached tokens, each 119-token prompt needed three
more blocks (2,598,912 bytes). All four byte deltas match. These counters
cannot establish which physical link carried the data.

## From the memory profile to the final pool

The physical devices reported 49,140 MiB of framebuffer memory each. vLLM saw
47.4 GiB per device and targeted 90% of that amount, or 42.66 GiB. Its
17.53 GiB consumed-memory figure includes the 16.95 GiB model load and
non-PyTorch use. Subtracting model load separately would count it twice.

| Per worker | [Colocated](evidence/capacity-colocated.json) | [Split](evidence/capacity-pd.json) |
| --- | ---: | ---: |
| Target memory (GiB) | 42.66 | 42.66 |
| Weights and non-PyTorch use (GiB) | 17.53 | 17.53 |
| Profiled peak activation (GiB) | 1.14 | 2.06 |
| Paper KV budget (target − consumed − activation, GiB) | 23.99 | 23.07 |
| Extensible KV cache | Enabled | Disabled |
| Final GPU blocks | 26,510 | 28,596 |
| Final token slots | 424,160 | 457,536 |
| Final KV payload (blocks × 866,304 / 2³⁰, GiB) | 21.388493 | 23.071495 |

The profile values are rounded startup observations. The last row derives
from the final `vllm:cache_config_info` block counts. It represents logical
cache payload and excludes allocator metadata.

**Why did the smaller initial split budget fit more tokens?** The colocated
engine [resized its cache after warmup](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/worker/extensible_kv_cache.py#L646-L725).
It kept 2.36 GiB for transient activations and reported 21.39 GiB for KV.
The reduction from the early estimate was about 2.60 GiB. These memory
snapshots cover different phases, so the whole difference cannot be
attributed to transient activations alone.

Both split workers logged a missing IMEX channel and disabled extensible
allocation under [vLLM's transfer configuration rule](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/config/vllm.py#L3482-L3498).
Their final payload agrees with the 23.07 GiB profile to its displayed precision.
The difference depends on this deployment's allocator settings. It does not
establish an inherent advantage for P/D. The separately logged CUDA graph
figures describe profiling and capture phases and are not additional deductions
from the final block pool.

## Length assumptions and bounds

Each independent sequence needs `ceil(length / 16)` blocks. The paper column
divides the estimated KV budget by block bytes and rounds down to whole blocks.
The final column uses the engine's block count. Both divide by blocks per
sequence and round down. The planning column first keeps 90% of final blocks
and caps the result at `max_num_seqs = 256`. This second 90% is a KV usage
threshold, distinct from GPU memory utilization. [Admission](../src/pico_llm_d/admission/controller.py)
checks sampled usage, so the planning column is a sizing scenario rather than
an enforced per-request reservation.

| Topology | Length basis | Tokens | Blocks | Paper | Final | Planning |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Colocated | Context limit | 16,384 | 1,024 | 29 | 25 | 23 |
| Colocated | Matrix peak | 4,555 | 285 | 104 | 93 | 83 |
| Colocated | Output budget | 4,912 | 307 | 96 | 86 | 77 |
| Split | Context limit | 16,384 | 1,024 | 27 | 27 | 25 |
| Split | Matrix peak | 4,835 | 303 | 94 | 94 | 84 |
| Split | Output budget | 4,922 | 308 | 92 | 92 | 83 |

Matrix peaks include prompt and generated tokens for a single step.
[Colocated](colocated-matrix/turns.jsonl) contributed 29 steps from 17 successful
turns and [split](pd-matrix/turns.jsonl) contributed 27 steps from 16. One and
two failed turns respectively were excluded only from sizing. The output-budget
rows allow the largest measured prompt (3,888 or 3,898 tokens) plus 1,024 output
tokens. The figures assume no prefix reuse. Independent replicas have separate
pools and a split dispatch reserves both roles.

## Which limit appeared first?

The working hypothesis was that dispatch slots would bind before KV exhaustion.

- **Bursts support it.** In both [colocated](colocated-overload-2/series.csv)
  and [split](pd-overload-2/series.csv) two-slot overloads, occupied slots reached
  two and the gateway queue reached ten. [Gateway records](evidence/gateway.json)
  show 20 and 16 HTTP 503 responses respectively from queue overflow or expiration.
  Peak sampled active KV stayed below 0.4% on each worker.
- **Steady traffic did not saturate either resource.** Across the four
  [validation runs](README.md), observed global dispatch peaks were 7 of 16 for
  colocated and 8 of 16 for split. Peak worker KV stayed below 2.1%. The gateway
  queue sampled zero and preemption counters did not increase. Some turns still
  failed execution checks. The two-second sampling interval can hide short spikes. These runs
  establish neither a sustainable rate nor a single cause of end-to-end delay.
- **Long synthetic prompts behaved differently.** From concurrency 8 to 16,
  [input throughput](evidence/supplement.json) rose from 11,370 to 12,099 tokens/s
  while median TTFT grew from 2.72 to 4.97 seconds. Both GPUs averaged above 96%
  utilization at 16. The measurements cannot separate compute from bandwidth
  pressure. Cache replacement events concern reusable blocks and do not imply
  active-sequence preemption.
