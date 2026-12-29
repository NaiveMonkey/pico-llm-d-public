"""Report interactive and batch deadlines separately for each Pi workload and dispatch limit. Run on the Mac."""

import argparse
import csv
import itertools
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import median

TARGET = 0.95
BATCH_DEADLINE = 60
DEADLINES = {"explain": 5, "study": 10, "investigate": 20}


def deadline_stats(rows, seconds, deadline):
    """Each offered turn counts once, even after retries or rejection."""
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("Invalid load duration")
    hits = sum(t["ok"] is True and 0 < t["elapsed_s"] <= deadline for t in rows)
    return {
        "deadline_s": deadline,
        "attempts": len(rows),
        "on_time_successes": hits,
        "attainment": hits / len(rows),
        "target": TARGET,
        "sample_meets_target": hits / len(rows) >= TARGET,
        "goodput_turns_per_s": hits / seconds,
    }


def interactive_slo(turns, seconds):
    by_mode = defaultdict(list)
    for turn in turns:
        if turn["priority"] == 0:
            by_mode[turn["task"].split("/")[-1]].append(turn)
    return {
        mode: deadline_stats(rows, seconds, DEADLINES[mode])
        for mode, rows in by_mode.items()
    }


def batch_slo(turns, seconds):
    batch = [t for t in turns if t["priority"] == 1]
    if not batch:
        return None
    stats = deadline_stats(batch, seconds, BATCH_DEADLINE)
    stats["successful_turns_per_s"] = sum(t["ok"] is True for t in batch) / seconds
    return stats


def workload_summary(turns):
    """Describe observed work per successful turn without interpreting answer quality."""
    groups = defaultdict(list)
    for turn in turns:
        label = "interactive" if turn["priority"] == 0 else "batch"
        groups[label + "/" + turn["task"].split("/")[-1]].append(turn)
    result = {}
    for label, rows in groups.items():
        successes = [row for row in rows if row["ok"]]
        outputs = []
        reads = []
        for row in successes:
            if isinstance(row.get("reads"), list):
                reads.append(len(row["reads"]))
            usage = row.get("tokens") or []
            if (
                usage
                and len(usage) == len(row.get("steps", []))
                and all(
                    type(step.get("output")) is int and step["output"] > 0
                    for step in usage
                )
            ):
                outputs.append(sum(step["output"] for step in usage))
        result[label] = {
            "attempts": len(rows),
            "successes": len(successes),
            "turns_with_output_usage": len(outputs),
            "median_output_tokens": median(outputs) if outputs else None,
            "output_token_range": [min(outputs), max(outputs)] if outputs else None,
            "median_reads": median(reads) if reads else None,
            "turns_with_tool_errors": sum(bool(row.get("tool_errors")) for row in rows),
        }
    return result


def validate_workload(window, turns):
    case = window["case"]
    if case == "steady":
        n, rate, mix = window["count"], window["rate"], window["batch_percent"]
        if (
            n != len(turns)
            or n <= 0
            or mix not in (10, 25, 50)
            or not math.isfinite(rate)
            or rate <= 0
            or window["concurrency"] != min(20, n)
            or window["load_end"] - window["load_start"] + 0.001 < n / rate
        ):
            return False
        counts = defaultdict(int)
        for i, row in enumerate(sorted(turns, key=lambda row: row["index"])):
            batch = (i + 1) * mix // 100 > i * mix // 100
            mode = row["task"].split("/")[-1]
            if row["index"] != i or row["priority"] != int(batch):
                return False
            if batch and mode != "study":
                return False
            if not batch:
                counts[mode] += 1
        return (
            n * mix % 100 == 0
            and set(counts) == set(DEADLINES)
            and len(set(counts.values())) == 1
        )
    if case == "matrix":
        topics = {t["task"].split("/")[0] for t in turns}
        expected = {f"{topic}/{mode}" for topic in topics for mode in DEADLINES}
        return (
            window["concurrency"] == 1
            and len(topics) == 6
            and len(turns) == 18
            and {t["task"] for t in turns} == expected
            and all(t["priority"] == 0 for t in turns)
        )
    if case == "overload":
        return window["concurrency"] == len(turns) == 16 and all(
            t["priority"] == 1 and t["task"] == "routing/study" for t in turns
        )
    if case == "sweep":
        clients, priorities = 20, [1, 0, 0, 1] * 5
    elif case == "mixed":
        clients, priorities = 6, [1, 1, 0, 1, 0, 0] * 2
    else:
        return False
    return (
        window["concurrency"] == clients
        and [t["priority"] for t in turns] == priorities
        and all(t["task"] == "queue/study" for t in turns)
    )


def mean_delta(series, stem, window=None):
    sums = {k[1:]: pts for k, pts in series.items() if k[0] == stem + "_sum"}
    counts = {k[1:]: pts for k, pts in series.items() if k[0] == stem + "_count"}
    if not sums or sums.keys() != counts.keys():
        return None
    total, n = 0, 0
    for key, pts in sums.items():
        if len(pts) < 2 or [t for t, _ in pts] != [t for t, _ in counts[key]]:
            return None
        if window and (
            pts[0][0] > window["load_start"] or pts[-1][0] < window["load_end"]
        ):
            return None
        for values in (pts, counts[key]):
            if any(b[1] < a[1] for a, b in itertools.pairwise(values)):
                return None
        total += pts[-1][1] - pts[0][1]
        n += counts[key][-1][1] - counts[key][0][1]
    return total / n if n > 0 else None


def summarize(path):
    w = json.loads((path / "window.json").read_text())
    turns = [
        json.loads(line) for line in (path / "turns.jsonl").read_text().splitlines()
    ]
    if not validate_workload(w, turns):
        raise ValueError(f"{path}: unexpected workload")
    series = defaultdict(list)
    with (path / "series.csv").open() as stream:
        for row in csv.DictReader(stream):
            value = float(row["value"])
            if math.isfinite(value):
                series[row["metric"], row["job"], row["labels"]].append(
                    (float(row["timestamp"]), value)
                )
    for points in series.values():
        points.sort()
    for job in ("gateway", "worker0", "worker1"):
        up = [v for (metric, j, _), v in series.items() if metric == "up" and j == job]
        if len(up) != 1 or len(up[0]) < 3 or any(v != 1 for _, v in up[0]):
            raise ValueError(f"{path}: unhealthy {job}")
        times = [w["start"], *(t for t, _ in up[0]), w["end"]]
        if any(b - a > 4 or b < a for a, b in itertools.pairwise(times)):
            raise ValueError(f"{path}: scrape gap for {job}")
    slots = w["dispatch_slots"]
    limits = [
        (json.loads(labels), pts)
        for (m, j, labels), pts in series.items()
        if m == "pico_llm_d_dispatch_limit" and j == "gateway"
    ]
    mode = "disaggregated" if w["topology"] == "pd" else "colocated"
    if (
        len(limits) != 1
        or limits[0][0] != {"mode": mode, "per_worker": str(slots)}
        or any(v != slots for _, v in limits[0][1])
    ):
        raise ValueError(f"{path}: missing or changed dispatch limit")
    seconds = w["load_end"] - w["load_start"]
    good = [t for t in turns if t["ok"]]
    interactive = [t["elapsed_s"] for t in good if t["priority"] == 0]
    interactive_stats = interactive_slo(turns, seconds)
    batch_stats = batch_slo(turns, seconds)
    pacing = {}
    if w["case"] == "steady":
        rate = w["rate"]
        lags = [
            t["started_at"] - (w["load_start"] + t["index"] / rate)
            for t in turns
            if "started_at" in t
        ]
        missed = len(turns) - len(lags)
        on_schedule = not missed and all(-0.001 <= lag < 1 / rate for lag in lags)
        phase = w.get("phase", "custom")
        expected = {"exploration": 24, "validation": 96}
        if phase != "custom":
            if expected.get(phase) != len(turns) or w["batch_percent"] != 25:
                raise ValueError(f"{path}: unexpected sample size or mix for {phase}")
            frequencies = defaultdict(int)
            for turn in turns:
                frequencies[turn["task"], turn["priority"]] += 1
            if len(frequencies) != 24 or set(frequencies.values()) != {
                len(turns) // 24
            }:
                raise ValueError(f"{path}: unbalanced topic coverage")
        qualifies = (
            on_schedule
            and all(stat["sample_meets_target"] for stat in interactive_stats.values())
            and batch_stats["sample_meets_target"]
        )
        pacing = {
            "phase": phase,
            "validation_passed": qualifies if phase == "validation" else None,
            "offered_turns_per_s": rate,
            "batch_percent": w["batch_percent"],
            "unconfirmed_starts": missed,
            "max_start_lag_s": max(lags, default=None),
            "pacing_valid": on_schedule,
            "qualifies_at_tested_rate": qualifies,
        }
    return {
        **pacing,
        "run": path.name,
        "case": w["case"],
        "workload": workload_summary(turns),
        "interactive_slo": interactive_stats,
        "batch_slo": batch_stats,
        "topology": w["topology"],
        "slots": slots,
        "successful_turns": len(good),
        "interactive_successes": len(interactive),
        "interactive_median_s": median(interactive) if interactive else None,
        "successful_turns_per_s": len(good) / seconds,
        "gateway_mean_wait_s": mean_delta(series, "pico_llm_d_queue_wait_seconds", w),
        "engine_mean_ttft_s": {
            job: mean_delta(
                {k: v for k, v in series.items() if k[1] == job},
                "vllm:time_to_first_token_seconds",
                w,
            )
            for job in ("worker0", "worker1")
        },
        "peak_sampled_kv": {
            job: max(
                (
                    v
                    for (m, j, _), pts in series.items()
                    if m == "vllm:kv_cache_usage_perc" and j == job
                    for _, v in pts
                ),
                default=None,
            )
            for job in ("worker0", "worker1")
        },
    }


def next_rate(seed, trials):
    """Suggest one independent window without scheduling or starting traffic."""
    speed = seed["successful_turns_per_s"]
    if seed["case"] != "sweep" or not math.isfinite(speed) or speed <= 0:
        raise ValueError(
            "Start from a burst sweep with positive successful throughput."
        )
    passed, failed, excluded = [], [], []
    seen = {seed["run"]}
    for trial in trials:
        if (
            trial.get("phase") != "exploration"
            or trial["case"] != "steady"
            or trial["topology"] != seed["topology"]
            or trial["slots"] != seed["slots"]
            or trial["run"] in seen
        ):
            raise ValueError(
                "Use distinct exploration runs at the same topology and limit."
            )
        seen.add(trial["run"])
        if not trial["pacing_valid"]:
            excluded.append(trial["run"])
            continue
        rates = passed if trial["qualifies_at_tested_rate"] else failed
        rates.append(trial["offered_turns_per_s"])
    low, high = max(passed, default=None), min(failed, default=None)
    rate = None
    if trials and not trials[-1]["pacing_valid"]:
        action = "check_client_and_retry"
    elif low and high and low >= high:
        action = "review_conflicting_samples"
    elif (low and high and high <= 1.2 * low) or len(passed) + len(failed) >= 5:
        action = "validate" if low else "no_passing_rate"
        rate = low
    elif not low and not high:
        action, rate = "explore", speed / 2
    elif not high:
        action, rate = "explore", low * 2
    elif not low:
        action, rate = "explore", high / 2
    else:
        action, rate = "explore", (low + high) / 2
    count = {"explore": 24, "validate": 96}.get(action)
    return {
        "topology": seed["topology"],
        "slots": seed["slots"],
        "action": action,
        "highest_passing_rate": low,
        "lowest_failing_rate": high,
        "excluded_runs": excluded,
        "next_rate": rate,
        "count": count,
        "scheduled_seconds": count / rate if rate else None,
    }


def paired_validation(rows):
    if len(rows) != 2 or {r["topology"] for r in rows} != {"colocated", "pd"}:
        raise ValueError("Supply one colocated and one P/D validation.")
    if any(r.get("phase") != "validation" or not r["pacing_valid"] for r in rows):
        raise ValueError("Both runs need 96 turns and valid pacing.")
    if len({(r["slots"], r["offered_turns_per_s"]) for r in rows}) != 1:
        raise ValueError("Match the dispatch limit and offered turn rate.")
    return {"both_passed": all(r["validation_passed"] for r in rows), "results": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--next-rate",
        action="store_true",
        help="Supply one sweep followed by its 24-turn trials in order",
    )
    mode.add_argument(
        "--paired", action="store_true", help="Compare two matched 96-turn validations"
    )
    parser.add_argument("windows", type=Path, nargs="+")
    args = parser.parse_args()
    try:
        rows = [summarize(p) for p in args.windows]
        if args.next_rate:
            output = next_rate(rows[0], rows[1:])
        elif args.paired:
            output = paired_validation(rows)
        else:
            output = rows
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))
    print(json.dumps(output, indent=2))
