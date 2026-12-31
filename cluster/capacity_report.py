"""Recompute per-worker MLA capacity from the public GPU evidence."""

import json
from decimal import Decimal
from pathlib import Path

from cluster.capacity import read_usage

METRICS = Path(__file__).resolve().parents[1] / "metrics"
GIB = 1 << 30


def mla_bytes_per_token(config):
    if config["kv_dtype"] != "float16":
        raise ValueError("This report assumes the measured FP16 MLA cache")
    width = config["kv_lora_rank"] + config["qk_rope_head_dim"]
    return config["num_hidden_layers"] * width * 2


def capacity_rows(mode):
    data = json.loads((METRICS / "evidence" / f"capacity-{mode}.json").read_text())
    block = data["block_size"]
    block_bytes = block * mla_bytes_per_token(data["mla"])
    usage = read_usage(METRICS / f"{mode}-matrix/turns.jsonl", data["max_model_len"])
    if usage != data["usage"]:
        raise ValueError(f"{mode} matrix usage disagrees with saved evidence")
    lengths = {
        "context": data["max_model_len"],
        "matrix_peak": usage["peak_total_tokens"],
        "output_budget": usage["budget_tokens"],
    }
    for worker in data["workers"]:
        # Use rounded profile figures for the paper estimate only.
        budget = (
            worker["device_gib"] * worker["gpu_memory_utilization"]
            - worker["weights_and_non_torch_gib"]
            - worker["peak_activation_gib"]
        )
        paper_blocks = int(budget * GIB / block_bytes)
        blocks = worker["num_gpu_blocks"]
        if blocks * block != worker["kv_tokens"]:
            raise ValueError(f"{mode} block and token counters disagree")
        usable = int(blocks * Decimal(str(data["max_kv_cache_usage"])))
        for case, length in lengths.items():
            needed = (length + block - 1) // block
            yield {
                "topology": mode,
                "worker": worker["worker"],
                "case": case,
                "tokens": length,
                "blocks": needed,
                "paper_gib": round(budget, 2),
                "final_gib": round(blocks * block_bytes / GIB, 6),
                "paper_sequences": paper_blocks // needed,
                "kv_sequences": blocks // needed,
                "planning_sequences": min(usable // needed, worker["max_seqs"]),
            }


if __name__ == "__main__":
    import csv
    import sys

    rows = [row for mode in ("colocated", "pd") for row in capacity_rows(mode)]
    writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
