import csv
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EVIDENCE = ROOT / "metrics/evidence"


def test_capacity_matches_profile_and_engine_blocks():
    output = subprocess.check_output(
        [sys.executable, "-m", "cluster.capacity_report"], cwd=ROOT, text=True
    )
    rows = list(csv.DictReader(output.splitlines()))
    assert len(rows) == 12
    expected = {
        "colocated": [(16384, 29, 25, 23), (4555, 104, 93, 83), (4912, 96, 86, 77)],
        "pd": [(16384, 27, 27, 25), (4835, 94, 94, 84), (4922, 92, 92, 83)],
    }
    for mode, limits in expected.items():
        evidence = json.loads((EVIDENCE / f"capacity-{mode}.json").read_text())
        for worker in evidence["workers"]:
            selected = [
                row
                for row in rows
                if row["topology"] == mode and int(row["worker"]) == worker["worker"]
            ]
            keys = ("tokens", "paper_sequences", "kv_sequences", "planning_sequences")
            assert [tuple(int(r[k]) for k in keys) for r in selected] == limits
            for row in selected:
                assert float(row["paper_gib"]) == worker["available_kv_gib"]
                assert round(float(row["final_gib"]), 2) == worker.get(
                    "warmup_kv_gib", worker["available_kv_gib"]
                )


def test_isolated_nixl_bytes_match_block_rounded_uncached_prompt():
    data = json.loads((EVIDENCE / "capacity-pd.json").read_text())
    config = data["mla"]
    block = data["block_size"]
    width = config["kv_lora_rank"] + config["qk_rope_head_dim"]
    block_bytes = block * width * config["num_hidden_layers"] * 2
    assert block_bytes == 866_304
    hops = json.loads((EVIDENCE / "hops.json").read_text())["runs"]
    split = [h for h in hops if h["src"] != h["dst"]]
    assert len(split) == 4
    for hop in split:
        hits = hop["workers"][hop["dst"]]["prefix_hit_tokens"]
        remaining = hop["prompt_tokens"] - hits
        assert (
            hop["decode_nixl"]["bytes"]
            == ((remaining + block - 1) // block) * block_bytes
        )
