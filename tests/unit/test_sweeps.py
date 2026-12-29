import csv
import json
import runpy
import sys
from collections import Counter
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
compare = runpy.run_path(str(ROOT / "cluster/compare_sweeps.py"))


def test_live_limits(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "app"))
    session = runpy.run_path(str(ROOT / "app/session.py"))
    turns, clients = session["plan"]("sweep")
    assert len(turns) == clients == 20
    assert sum(p for _, p in turns) == 10
    samples = [
        {"metric": {"mode": "disaggregated", "per_worker": "4"}, "value": [1, "4"]}
    ]
    assert session["deployment"]("pd", samples) == 4
    with pytest.raises(ValueError):
        session["deployment"]("colocated", samples)
    samples[0]["value"][1] = "8"
    with pytest.raises(ValueError):
        session["deployment"]("pd", samples)


def test_counter_reset():
    series = {
        ("x_sum", "worker0", "{}"): [(0, 1), (2, 5)],
        ("x_count", "worker0", "{}"): [(0, 2), (2, 4)],
    }
    assert compare["mean_delta"](series, "x") == 2
    assert compare["mean_delta"](series, "x", {"load_start": -1, "load_end": 1}) is None
    series["x_count", "worker0", "{}"][-1] = (2, 1)
    assert compare["mean_delta"](series, "x") is None


def test_sweep_rejections_and_missing_metrics(tmp_path):
    w = {
        "case": "sweep",
        "topology": "pd",
        "concurrency": 20,
        "dispatch_slots": 4,
        "start": 1,
        "end": 8,
        "load_start": 2,
        "load_end": 6,
    }
    (tmp_path / "window.json").write_text(json.dumps(w))
    rows = [
        {"priority": p, "task": "queue/study", "ok": not p, "elapsed_s": 2}
        for p in [1, 0, 0, 1] * 5
    ]
    (tmp_path / "turns.jsonl").write_text("\n".join(map(json.dumps, rows)))
    with (tmp_path / "series.csv").open("w") as stream:
        writer = csv.writer(stream)
        writer.writerow(["timestamp", "job", "metric", "labels", "value"])
        for t in (2, 4, 6, 8):
            for job in ("gateway", "worker0", "worker1"):
                writer.writerow([t, job, "up", "{}", 1])
            writer.writerow(
                [
                    t,
                    "gateway",
                    "pico_llm_d_dispatch_limit",
                    json.dumps({"mode": "disaggregated", "per_worker": "4"}),
                    4,
                ]
            )
    result = compare["summarize"](tmp_path)
    assert result["successful_turns_per_s"] == 2.5
    assert result["interactive_median_s"] == 2
    assert result["engine_mean_ttft_s"]["worker0"] is None
    w["dispatch_slots"] = 8
    (tmp_path / "window.json").write_text(json.dumps(w))
    with pytest.raises(ValueError, match="dispatch limit"):
        compare["summarize"](tmp_path)


@pytest.mark.parametrize(
    "mode, deadline", [("explain", 5), ("study", 10), ("investigate", 20)]
)
def test_deadlines_count_failed_and_late_interactive_turns(mode, deadline):
    task = f"queue/{mode}"
    turns = [
        {"priority": 0, "task": task, "ok": True, "elapsed_s": deadline},
        {"priority": 0, "task": task, "ok": True, "elapsed_s": deadline + 0.01},
        {"priority": 0, "task": task, "ok": False, "http_statuses": [503]},
        {"priority": 1, "task": task, "ok": True, "elapsed_s": 1},
    ]
    assert compare["interactive_slo"](turns, 40) == {
        mode: {
            "deadline_s": deadline,
            "attempts": 3,
            "on_time_successes": 1,
            "attainment": 1 / 3,
            "target": 0.95,
            "sample_meets_target": False,
            "goodput_turns_per_s": 1 / 40,
        }
    }


@pytest.mark.parametrize("case", ["matrix", "mixed", "sweep", "overload"])
def test_slo_workloads_match_session(case, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "app"))
    session = runpy.run_path(str(ROOT / "app/session.py"))
    tasks, clients = session["plan"](case)
    turns = [
        {"priority": p, "task": task, "elapsed_s": 1, "ok": True} for task, p in tasks
    ]
    window = {"case": case, "concurrency": clients}
    assert compare["validate_workload"](window, turns)
    assert not compare["validate_workload"](window, turns[:-1])
    summary = compare["interactive_slo"](turns, 30)
    counts = {mode: row["attempts"] for mode, row in summary.items()}
    if case == "overload":
        assert not counts
        assert compare["batch_slo"](turns, 30)["attempts"] == 16
    elif case == "matrix":
        assert compare["batch_slo"](turns, 30) is None
        assert counts == {"explain": 6, "study": 6, "investigate": 6}
    else:
        assert counts == {"study": 10 if case == "sweep" else 6}


def test_target_applies_per_mode_at_exactly_95_percent():
    turns = [
        {"task": f"queue/{mode}", "priority": 0, "ok": i < hits, "elapsed_s": 5}
        for mode, hits in (("explain", 19), ("study", 18), ("investigate", 20))
        for i in range(20)
    ]
    result = compare["interactive_slo"](turns, 60)
    assert result["explain"]["sample_meets_target"] is True
    assert result["study"]["sample_meets_target"] is False
    assert result["investigate"]["sample_meets_target"] is True


def test_batch_deadline_does_not_change_successful_throughput():
    turns = [{"priority": 1, "ok": True, "elapsed_s": 60}] * 19 + [
        {"priority": 1, "ok": True, "elapsed_s": 60.01},
        {"priority": 0, "ok": False},
    ]
    result = compare["batch_slo"](turns, 80)
    assert result["attempts"] == 20
    assert result["attainment"] == 0.95
    assert result["sample_meets_target"] is True
    assert result["goodput_turns_per_s"] == 19 / 80
    assert result["successful_turns_per_s"] == 20 / 80
    turns[0] = {"priority": 1, "ok": False, "http_statuses": [429]}
    assert compare["batch_slo"](turns, 80)["sample_meets_target"] is False


@pytest.mark.parametrize(("mix", "count"), [(10, 30), (25, 24), (50, 36)])
def test_steady_mix(monkeypatch, mix, count):
    monkeypatch.syspath_prepend(str(ROOT / "app"))
    session = runpy.run_path(str(ROOT / "app/session.py"))
    turns = session["steady_plan"](count, mix)
    assert sum(p for _, p in turns) == count * mix // 100
    rows = [
        {"index": i, "task": task, "priority": p} for i, (task, p) in enumerate(turns)
    ]
    window = {
        "case": "steady",
        "rate": 1,
        "count": count,
        "batch_percent": mix,
        "concurrency": 20,
        "load_start": 1,
        "load_end": 1 + count,
    }
    assert compare["validate_workload"](window, rows[::-1])
    assert not compare["validate_workload"](window, rows[:-1])
    with pytest.raises(ValueError):
        session["steady_plan"](count - 1, mix)


def test_paced_arrivals_do_not_wait_for_completion(monkeypatch):
    from concurrent.futures import Future
    from types import SimpleNamespace

    monkeypatch.syspath_prepend(str(ROOT / "app"))
    paced = runpy.run_path(str(ROOT / "app/session.py"))["paced_results"]
    clock = [0]
    monkeypatch.setitem(
        paced.__globals__,
        "time",
        SimpleNamespace(
            monotonic=lambda: clock[0],
            sleep=lambda s: clock.__setitem__(0, clock[0] + s),
        ),
    )
    future = Future()
    pool = SimpleNamespace(submit=lambda *_: future)
    output = paced(pool, [("queue/study", 0)] * 3, 2, 1)
    index, row = next(output)
    assert (index, row["error"], clock[0]) == (1, "client_missed_arrival", 0.5)
    future.set_result({"ok": True})
    assert list(output) == [(0, {"ok": True}), (2, {"ok": True})]
    assert clock[0] == 1


def test_steady_requires_all_slos_and_pacing(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "app"))
    plan = runpy.run_path(str(ROOT / "app/session.py"))["steady_plan"]
    window = {
        "case": "steady",
        "topology": "pd",
        "dispatch_slots": 4,
        "concurrency": 4,
        "start": 1,
        "end": 10,
        "load_start": 2,
        "load_end": 8,
        "count": 4,
        "rate": 1,
        "batch_percent": 25,
    }
    (tmp_path / "window.json").write_text(json.dumps(window))
    rows = [
        {
            "index": i,
            "priority": p,
            "task": task,
            "ok": True,
            "elapsed_s": 1,
            "started_at": 2 + i,
        }
        for i, (task, p) in enumerate(plan(4, 25))
    ]
    with (tmp_path / "series.csv").open("w") as stream:
        writer = csv.writer(stream)
        writer.writerow(["timestamp", "job", "metric", "labels", "value"])
        for t in (2, 4, 6, 8, 10):
            for job in ("gateway", "worker0", "worker1"):
                writer.writerow([t, job, "up", "{}", 1])
            writer.writerow(
                [
                    t,
                    "gateway",
                    "pico_llm_d_dispatch_limit",
                    json.dumps({"mode": "disaggregated", "per_worker": "4"}),
                    4,
                ]
            )

    def report():
        (tmp_path / "turns.jsonl").write_text("\n".join(map(json.dumps, rows)))
        return compare["summarize"](tmp_path)

    assert report()["qualifies_at_tested_rate"]
    rows[0]["started_at"] += 1
    assert not report()["qualifies_at_tested_rate"]
    rows[0]["started_at"] -= 1
    rows[-1]["ok"] = False
    assert report()["pacing_valid"] and not report()["qualifies_at_tested_rate"]


def test_default_steady_mix(monkeypatch, capsys):
    monkeypatch.syspath_prepend(str(ROOT / "app"))
    monkeypatch.setattr(
        sys, "argv", ["session.py", "pd", "steady", "--count", "24", "--rate", "1"]
    )
    runpy.run_path(str(ROOT / "app/session.py"), run_name="__main__")
    preview = json.loads(capsys.readouterr().out)
    assert preview["batch_percent"] == 25
    turns = preview["turns"]
    assert len(turns) == 24
    assert Counter((task.split("/")[1], priority) for task, priority in turns) == {
        ("explain", 0): 6,
        ("study", 0): 6,
        ("investigate", 0): 6,
        ("study", 1): 6,
    }
    assert len({(task, priority) for task, priority in turns}) == 24


@pytest.mark.parametrize("count,phase", [(24, "exploration"), (96, "validation")])
def test_steady_phase_and_validation_count(monkeypatch, capsys, tmp_path, count, phase):
    monkeypatch.syspath_prepend(str(ROOT / "app"))
    args = ["session.py", "pd", "steady", "--rate", "1"]
    if count == 96:
        args += ["--count", "96"]
    monkeypatch.setattr(sys, "argv", args)
    runpy.run_path(str(ROOT / "app/session.py"), run_name="__main__")
    window = json.loads(capsys.readouterr().out)
    assert window["phase"] == phase
    tasks = window.pop("turns")
    assert len(tasks) == count
    window.update(
        case="steady",
        topology="pd",
        dispatch_slots=4,
        start=0,
        end=count + 8,
        load_start=4,
        load_end=count + 4,
    )
    (tmp_path / "window.json").write_text(json.dumps(window))
    rows = [
        {
            "index": i,
            "task": task,
            "priority": p,
            "ok": True,
            "elapsed_s": 1,
            "started_at": 4 + i,
        }
        for i, (task, p) in enumerate(tasks)
    ]
    with (tmp_path / "series.csv").open("w") as stream:
        writer = csv.writer(stream)
        writer.writerow(["timestamp", "job", "metric", "labels", "value"])
        for t in range(2, count + 9, 2):
            for job in ("gateway", "worker0", "worker1"):
                writer.writerow([t, job, "up", "{}", 1])
            writer.writerow(
                [
                    t,
                    "gateway",
                    "pico_llm_d_dispatch_limit",
                    json.dumps({"mode": "disaggregated", "per_worker": "4"}),
                    4,
                ]
            )

    def report():
        (tmp_path / "turns.jsonl").write_text("\n".join(map(json.dumps, rows)))
        return compare["summarize"](tmp_path)

    result = report()
    assert result["batch_slo"]["attempts"] == count // 4
    assert all(x["attempts"] == count // 4 for x in result["interactive_slo"].values())
    if count == 24:
        assert result["validation_passed"] is None
    else:
        rows[0]["ok"] = False
        assert report()["validation_passed"] is True
        rows[4]["ok"] = False
        assert report()["validation_passed"] is False
        rows[4]["task"] = rows[0]["task"]
        with pytest.raises(ValueError, match="unbalanced"):
            report()


def test_adaptive_search_excludes_invalid_pacing_and_never_assumes_success():
    seed = {
        "run": "burst",
        "case": "sweep",
        "successful_turns_per_s": 2,
        "slots": 4,
        "topology": "pd",
    }

    def suggest(*cases):
        trials = [
            {
                **seed,
                "case": "steady",
                "run": str(i),
                "phase": "exploration",
                "offered_turns_per_s": rate,
                "pacing_valid": passed is not None,
                "qualifies_at_tested_rate": passed is True,
            }
            for i, (rate, passed) in enumerate(cases)
        ]
        return compare["next_rate"](seed, trials)

    assert suggest()["next_rate"] == 1
    assert suggest((1, False))["next_rate"] == 0.5
    assert suggest((1, True))["next_rate"] == 2
    assert suggest((1, True), (2, False))["next_rate"] == 1.5
    invalid = suggest((1, True), (2, None))
    assert invalid["action"] == "check_client_and_retry"
    assert invalid["lowest_failing_rate"] is None
    assert suggest((1, True), (1, False))["action"] == "review_conflicting_samples"
    final = suggest((1, True), (1.125, False))
    assert (final["action"], final["count"], final["next_rate"]) == ("validate", 96, 1)
    assert (
        suggest(*[(1 / 2**i, False) for i in range(5)])["action"] == "no_passing_rate"
    )
    with pytest.raises(ValueError):
        compare["next_rate"](seed, [{**seed, "phase": "validation"}])


def test_paired_validation_requires_matching_load():
    a = {
        "topology": "colocated",
        "phase": "validation",
        "pacing_valid": True,
        "validation_passed": True,
        "slots": 4,
        "offered_turns_per_s": 0.5,
    }
    b = {**a, "topology": "pd", "validation_passed": False}
    assert not compare["paired_validation"]([a, b])["both_passed"]
    for mismatch in (
        {"slots": 8},
        {"offered_turns_per_s": 1},
        {"pacing_valid": False},
        {"phase": "exploration"},
    ):
        with pytest.raises(ValueError):
            compare["paired_validation"]([a, {**b, **mismatch}])


def test_workload_summary_preserves_variation_and_missing_usage():
    turn = {
        "priority": 0,
        "task": "queue/study",
        "ok": True,
        "steps": ["toolUse", "stop"],
        "reads": ["note.md"],
    }
    rows = [
        {**turn, "tokens": [{"output": 5}, {"output": 20}]},
        {**turn, "tokens": [{"output": 4}, {"output": 31}]},
        {**turn, "tokens": [{"output": 4}, {"output": 0}]},
        {**turn, "ok": False, "tool_errors": 1},
        {**turn, "priority": 1},
    ]
    result = compare["workload_summary"](rows)
    assert result["interactive/study"] == {
        "attempts": 4,
        "successes": 3,
        "turns_with_output_usage": 2,
        "median_output_tokens": 30,
        "output_token_range": [25, 35],
        "median_reads": 1,
        "turns_with_tool_errors": 1,
    }
    assert result["batch/study"]["median_output_tokens"] is None
