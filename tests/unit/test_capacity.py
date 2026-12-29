import json
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "cluster/capacity.py"
STEP = {"input": 8, "output": 2, "cacheRead": 5, "cacheWrite": 4}


def collect(tmp_path, mode="colocated"):
    roles = ["colocated", "colocated"] if mode == "colocated" else ["prefill", "decode"]
    profile = {
        "deployment": {"mode": mode},
        "engine": {"block_size": 16, "max_model_len": 4095},
        "admission": {"max_kv_cache_usage": 0.9},
        "workers": [{"id": f"worker-{i}", "role": role} for i, role in enumerate(roles)],
    }
    (tmp_path / "profile.json").write_text(json.dumps(profile))
    (tmp_path / "pico-worker-0.log").write_text("INFO GPU KV cache size: 32,768 tokens, Max...\n")
    (tmp_path / "pico-worker-1.log").write_text("")
    (tmp_path / "pico-worker-1.log.stderr").write_text("GPU KV cache size: 8192 tokens\n")
    (tmp_path / "turns.jsonl").write_text(json.dumps({"ok": True, "tokens": [STEP]}))


def run(tmp_path, *options, fail=False):
    result = subprocess.run(
        [sys.executable, str(SCRIPT), str(tmp_path), str(tmp_path / "turns.jsonl"), *options],
        capture_output=True,
        text=True,
        check=False,
    )
    if fail:
        assert result.returncode != 0
        assert not result.stdout
        assert "Traceback" not in result.stderr
        return result.stderr
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


@pytest.mark.parametrize("mode, label", [("colocated", "colocated"), ("disaggregated", "pd")])
def test_weakest_worker_bounds_candidates(tmp_path, mode, label):
    collect(tmp_path, mode)
    data = run(tmp_path)
    assert data["topology"] == label
    assert data["candidates"] == [2, 4]
    assert data["candidate_limit"] == 6
    assert data["usage"]["peak_prompt_tokens"] == 17
    assert data["usage"]["peak_total_tokens"] == 19
    assert data["usage"]["budget_tokens"] == 1041
    first, second = data["workers"]
    assert first["kv_tokens"] == 32768
    assert first["max_seqs"] is None
    assert first["at_max_length"]["kv_sequences"] == 8
    assert first["at_max_length"]["admitted_sequences"] == 7
    assert second["at_observed_peak"]["blocks_per_sequence"] == 2
    assert second["at_budget"]["blocks_per_sequence"] == 66
    assert second["at_budget"]["kv_sequences"] == 7


def test_step_peaks_and_exclusions(tmp_path):
    collect(tmp_path)
    turns = [
        {"ok": False, "tokens": [dict(STEP, input=9999)]},
        {"ok": True, "tokens": [STEP, dict(STEP, input=4055)]},
        {"ok": True, "tokens": [{}, dict.fromkeys(STEP, 0), dict(STEP, output=-1)]},
    ]
    (tmp_path / "turns.jsonl").write_text("".join(json.dumps(t) + "\n" for t in turns))
    data = run(tmp_path)
    usage = data["usage"]
    assert (usage["valid_steps"], usage["excluded_turns"], usage["excluded_steps"]) == (2, 1, 3)
    assert usage["peak_total_tokens"] == 4066
    assert usage["budget_tokens"] == 4095
    assert data["candidates"] == []


def test_engine_and_operator_caps(tmp_path):
    collect(tmp_path)
    with (tmp_path / "pico-worker-0.log").open("a") as stream:
        stream.write("SchedulerConfig(max_num_seqs=3, max_num_batched_tokens=4096)\n")
    assert run(tmp_path)["candidates"] == [2]
    data = run(tmp_path, "--kv-tokens", "50000", "60000", "--max-seqs", "12", "32")
    assert data["candidates"] == [2, 4, 8]
    assert data["workers"][0]["kv_source"] == "override"
    assert data["workers"][1]["max_seqs"] == 32


@pytest.mark.parametrize("bad_log", ["", "GPU KV cache size: 0 tokens", "GPU KV cache size: 12,34 tokens"])
def test_no_guessed_capacity(tmp_path, bad_log):
    collect(tmp_path)
    (tmp_path / "pico-worker-0.log").write_text(bad_log)
    assert "KV" in run(tmp_path, fail=True)
    assert "positive" in run(tmp_path, "--kv-tokens", "0", "20000", fail=True)


def test_conflicting_workers_need_evidence(tmp_path):
    collect(tmp_path)
    (tmp_path / "pico-worker-1.log").write_text("GPU KV cache size: 16,384 tokens")
    assert "--kv-tokens" in run(tmp_path, fail=True)


@pytest.mark.parametrize("usage", [{}, dict.fromkeys(STEP, 0), dict(STEP, input=None), dict(STEP, input=4096)])
def test_empty_or_impossible_usage_blocks_trials(tmp_path, usage):
    collect(tmp_path)
    (tmp_path / "turns.jsonl").write_text(json.dumps({"ok": True, "tokens": [usage]}))
    assert "usage" in run(tmp_path, fail=True)
