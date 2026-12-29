"""Estimate per-worker dispatch trial limits from a GPU collection and Pi turns."""

import argparse
import json
import re
from decimal import Decimal
from pathlib import Path

PI_OUTPUT_BUDGET = 1024
KV_SIZE = re.compile(r"GPU KV cache size:\s*([0-9]{1,3}(?:,[0-9]{3})+|[0-9]+) tokens\b")
MAX_SEQS = re.compile(r"""\bmax_num_seqs["']?\s*[:=]\s*(\d+)\b|--max-num-seqs[= ](\d+)\b""")


def positive(value, field):
    if type(value) is not int or value < 1:
        raise ValueError(f"{field} must be a positive integer")
    return value


def read_usage(turns, context):
    valid = excluded = failed = peak_prompt = peak_total = 0
    with turns.open() as stream:
        for line_number, line in enumerate(stream, 1):
            turn = json.loads(line)
            if not isinstance(turn, dict):
                raise TypeError(f"Invalid turn on line {line_number}")
            if turn.get("ok") is not True:
                failed += 1
                continue
            steps = turn.get("tokens")
            if not isinstance(steps, list) or not steps:
                failed += 1
                continue
            for step in steps:
                keys = ("input", "cacheRead", "cacheWrite", "output")
                if not isinstance(step, dict) or any(
                    type(step.get(k)) is not int or step[k] < 0 for k in keys
                ):
                    excluded += 1
                    continue
                prompt = step["input"] + step["cacheRead"] + step["cacheWrite"]
                total = prompt + step["output"]
                if total == 0:
                    excluded += 1
                    continue
                if total > context:
                    raise ValueError(f"Usage exceeds max_model_len on line {line_number}")
                peak_prompt = max(peak_prompt, prompt)
                peak_total = max(peak_total, total)
                valid += 1
    if not valid:
        raise ValueError("No successful Pi steps with complete, nonzero token usage")
    return {
        "valid_steps": valid,
        "excluded_steps": excluded,
        "excluded_turns": failed,
        "peak_prompt_tokens": peak_prompt,
        "peak_total_tokens": peak_total,
        "output_budget": PI_OUTPUT_BUDGET,
        "budget_tokens": min(context, max(peak_total, peak_prompt + PI_OUTPUT_BUDGET)),
    }


def worker_limits(folder, slot, kv_tokens, max_seqs, configured):
    kv_sizes, seq_limits = set(), set()
    for suffix in (".log", ".log.stderr"):
        log = folder / f"pico-worker-{slot}{suffix}"
        if log.exists():
            with log.open(errors="replace") as stream:
                for line in stream:
                    for match in KV_SIZE.finditer(line):
                        kv_sizes.add(int(match[1].replace(",", "")))
                    for match in MAX_SEQS.finditer(line):
                        seq_limits.add(int(match[1] or match[2]))
    if kv_tokens is None and len(kv_sizes) != 1:
        raise ValueError(f"Worker {slot} has missing or conflicting GPU KV sizes. Supply --kv-tokens.")
    if max_seqs is None and len(seq_limits) > 1:
        raise ValueError(f"Worker {slot} has conflicting sequence limits. Supply --max-seqs.")
    if kv_tokens is None:
        kv_tokens = kv_sizes.pop()
        kv_source = "log"
    else:
        kv_source = "override"
    seq_source = "override"
    if max_seqs is None:
        max_seqs = next(iter(seq_limits), configured)
        seq_source = "log" if seq_limits else "profile" if configured is not None else None
    if max_seqs is not None:
        positive(max_seqs, "max_num_seqs")
    return {
        "kv_tokens": positive(kv_tokens, "KV tokens"),
        "kv_source": kv_source,
        "max_seqs": max_seqs,
        "max_seqs_source": seq_source,
    }


def estimate(folder, turns, kv_tokens=(None, None), max_seqs=(None, None)):
    profile = json.loads((folder / "profile.json").read_text())
    mode = profile["deployment"]["mode"]
    topology = {"colocated": "colocated", "disaggregated": "pd"}[mode]
    roles = ["colocated", "colocated"] if topology == "colocated" else ["prefill", "decode"]
    if [w["role"] for w in profile["workers"]] != roles:
        raise ValueError("Expected two workers in generated GPU profile order")
    engine = profile["engine"]
    block = positive(engine["block_size"], "block_size")
    context = positive(engine["max_model_len"], "max_model_len")
    threshold = profile["admission"]["max_kv_cache_usage"]
    if type(threshold) not in (float, int) or not 0 < threshold <= 1:
        raise ValueError("Invalid max_kv_cache_usage")
    usage = read_usage(turns, context)
    lengths = {
        "at_max_length": context,
        "at_observed_peak": usage["peak_total_tokens"],
        "at_budget": usage["budget_tokens"],
    }
    workers = []
    for i, role in enumerate(roles):
        worker = worker_limits(folder, i, kv_tokens[i], max_seqs[i], engine.get("max_num_seqs"))
        worker.update(id=profile["workers"][i]["id"], role=role)
        blocks = worker["kv_tokens"] // block
        usable = int(blocks * Decimal(str(threshold)))
        for key, tokens in lengths.items():
            needed = (tokens + block - 1) // block
            admitted = usable // needed
            if worker["max_seqs"] is not None:
                admitted = min(admitted, worker["max_seqs"])
            worker[key] = {
                "tokens_per_sequence": tokens,
                "blocks_per_sequence": needed,
                "kv_sequences": blocks // needed,
                "admitted_sequences": admitted,
            }
        workers.append(worker)
    # A single colocated replica may receive the entire burst. Split requests
    # need capacity on both roles. Assume independent sequences with no reuse.
    limit = min(w["at_budget"]["admitted_sequences"] for w in workers)
    return {
        "topology": topology,
        "block_size": block,
        "max_model_len": context,
        "max_kv_cache_usage": threshold,
        "usage": usage,
        "workers": workers,
        "candidate_limit": limit,
        "candidates": [n for n in (2, 4, 8, 16) if n <= limit],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("collect_dir", type=Path)
    parser.add_argument("turns_jsonl", type=Path)
    parser.add_argument("--kv-tokens", type=int, nargs=2, default=(None, None), metavar=("W0", "W1"))
    parser.add_argument("--max-seqs", type=int, nargs=2, default=(None, None), metavar=("W0", "W1"))
    args = parser.parse_args()
    try:
        report = estimate(args.collect_dir, args.turns_jsonl, args.kv_tokens, args.max_seqs)
    except (OSError, ValueError, TypeError, KeyError, AttributeError) as error:
        parser.error(f"Check the collected profile, worker logs and Pi usage ({error})")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
