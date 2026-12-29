"""Plan a Pi workload or run it against the forwarded gateway."""

import argparse
import json
import math
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen

from pi.run import MODES, TOPICS, task_inputs

REVIEW = {32: "routing/explain", 61: "queue/study", 94: "split/investigate"}

ROOT = Path(__file__).resolve().parents[1]


def plan(case):
    if case == "single":
        return [("queue/explain", 0)], 1
    if case == "warmup":
        return [("queue/study", 0)] * 3, 1
    if case == "matrix":
        return [(f"{t}/{m}", 0) for t in TOPICS for m in MODES], 1
    if case == "sweep":
        return [("queue/study", p) for p in [1, 0, 0, 1] * 5], 20
    if case == "mixed":
        return [("queue/study", p) for p in [1, 1, 0, 1, 0, 0] * 2], 6
    if case == "overload":
        return [("routing/study", 1)] * 16, 16
    return [("queue/study", 0)], 1


def steady_plan(count, batch_percent):
    # Complete cycles give each interactive task mode the same number of turns.
    cycle = {10: 10, 25: 4, 50: 6}[batch_percent]
    if count <= 0 or count % cycle:
        raise ValueError(f"Use a positive multiple of {cycle} turns for this mix.")
    topics = list(TOPICS)
    turns = []
    interactive = batch = 0
    for i in range(count):
        if (i + 1) * batch_percent // 100 > batch:
            turns.append((f"{topics[batch % len(topics)]}/study", 1))
            batch += 1
        else:
            topic = topics[interactive // len(MODES) % len(topics)]
            turns.append((f"{topic}/{MODES[interactive % len(MODES)]}", 0))
            interactive += 1
    return turns


def paced_results(pool, turns, rate, limit, samples=()):
    """Launch by clock, preserving missed arrivals instead of queuing them locally."""
    origin = time.monotonic()
    pending = {}
    for i, turn in enumerate(turns):
        due = origin + i / rate
        time.sleep(max(0, due - time.monotonic()))
        for future in list(pending):
            if future.done():
                yield pending.pop(future), future.result()
        if len(pending) >= limit or time.monotonic() - due >= 1 / rate:
            yield (
                i,
                {
                    "task": turn[0],
                    "priority": turn[1],
                    "ok": False,
                    "error": "client_missed_arrival",
                },
            )
            continue
        pending[pool.submit(run_turn, turn, i in samples)] = i
    for future in as_completed(pending):
        yield pending[future], future.result()


def run_turn(turn, capture=False):
    task, priority = turn
    cmd = [
        sys.executable,
        str(ROOT / "app/pi/run.py"),
        task,
        "--priority",
        str(priority),
        "--tenant",
        "batch" if priority else "interactive",
        "--execute",
    ]
    if capture:
        cmd.append("--capture-answer")
    result = subprocess.run(cmd, check=False, capture_output=True, text=True)
    try:
        return json.loads(result.stdout)
    except ValueError:
        return {
            "task": task,
            "priority": priority,
            "ok": False,
            "runner_exit": result.returncode,
        }


def deployment(topology, samples):
    expected = "disaggregated" if topology == "pd" else "colocated"
    if len(samples) != 1 or samples[0]["metric"].get("mode") != expected:
        raise ValueError("Check the running gateway topology and Prometheus target.")
    sample = samples[0]
    slots = float(sample["value"][1])
    if (
        not slots.is_integer()
        or slots < 1
        or str(int(slots)) != sample["metric"].get("per_worker")
    ):
        raise ValueError("Expected matching global and per-worker dispatch limits.")
    return int(slots)


def query(expr):
    params = urlencode({"query": expr})
    with urlopen("http://127.0.0.1:9090/api/v1/query?" + params, timeout=5) as response:
        return json.load(response)["data"]["result"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("topology", choices=["colocated", "pd"])
    parser.add_argument(
        "case",
        choices=[
            "single",
            "warmup",
            "matrix",
            "sweep",
            "steady",
            "mixed",
            "overload",
            "probe",
        ],
    )
    parser.add_argument(
        "--capacity",
        type=Path,
        help="Capacity report required for a live sweep or steady trial",
    )
    parser.add_argument("--rate", type=float, help="Scheduled Pi turns per second")
    parser.add_argument(
        "--count",
        type=int,
        help="Scheduled Pi turns (default: 24 for exploration, use 96 for validation)",
    )
    parser.add_argument(
        "--batch-percent",
        type=int,
        choices=[10, 25, 50],
        help="Batch share for steady trials (default: 25%%)",
    )
    parser.add_argument("--execute", action="store_true")
    parser.add_argument(
        "--review-samples",
        action="store_true",
        help="Save three private answers for matched validation",
    )
    args = parser.parse_args()
    pacing = {}
    if args.case == "steady":
        if args.rate is None or not math.isfinite(args.rate) or args.rate <= 0:
            parser.error("Steady requires a finite positive --rate")
        if args.batch_percent is None:
            args.batch_percent = 25
        if args.count is None:
            args.count = 24
        if not 0 < args.count <= 10000:
            parser.error("Supply --count (1 to 10000, complete cycles only)")
        if args.count / args.rate > 86400 - 200:
            parser.error("Plan exceeds the exporter time range")
        try:
            turns = steady_plan(args.count, args.batch_percent)
        except ValueError as exc:
            parser.error(str(exc))
        concurrency = min(20, len(turns))
        phase = {24: "exploration", 96: "validation"}.get(args.count, "custom")
        pacing = {
            "phase": phase if args.batch_percent == 25 else "custom",
            "rate": args.rate,
            "count": args.count,
            "batch_percent": args.batch_percent,
        }
    else:
        if any(x is not None for x in (args.rate, args.count, args.batch_percent)):
            parser.error("Pacing arguments require steady")
        turns, concurrency = plan(args.case)
    samples = REVIEW if args.review_samples else {}
    if samples:
        if pacing.get("phase") != "validation" or any(
            turns[i] != (task, 0) for i, task in samples.items()
        ):
            parser.error("Review requires the standard 96-turn, 25% batch validation")
        pacing["review_indices"] = list(samples)
    if not args.execute:
        print(json.dumps({"turns": turns, "concurrency": concurrency, **pacing}))
        return
    with urlopen("http://127.0.0.1:9000/health", timeout=5):
        pass
    up = query("up[8s]")
    missing = {"gateway", "worker0", "worker1"} - {
        r["metric"]["job"]
        for r in up
        if len(r["values"]) >= 3
        and all(float(v) == 1 for _, v in r["values"][-3:])
        and time.time() - r["values"][-1][0] < 4
    }
    if missing and (args.case != "probe" or "gateway" in missing):
        parser.error(f"Need three healthy scrapes for: {sorted(missing)}")
    try:
        slots = deployment(
            args.topology, query('pico_llm_d_dispatch_limit{job="gateway"}')
        )
    except ValueError as exc:
        parser.error(str(exc))
    if args.case in ("steady", "sweep"):
        if not args.capacity:
            parser.error("Supply --capacity from cluster/capacity.py")
        report = json.loads(args.capacity.read_text())
        if (
            report["topology"] != args.topology
            or slots not in report["candidates"]
            or slots not in (2, 4, 8, 16)
        ):
            parser.error("Live dispatch limit or topology outside the capacity report")
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    name = f"{args.topology}-{args.case}-{stamp}"
    out = ROOT / "artifacts" / name
    out.mkdir(parents=True)
    start = int(time.time()) - 4
    print(f"Writing {out}", flush=True)
    if args.case in ("steady", "sweep"):
        (out / "capacity.json").write_text(json.dumps(report))
    load_start = time.time()
    failed = 0
    review = {}
    with (
        (out / "turns.jsonl").open("x") as stream,
        ThreadPoolExecutor(concurrency) as pool,
    ):
        results = (
            paced_results(pool, turns, args.rate, concurrency, samples)
            if pacing
            else enumerate(pool.map(run_turn, turns))
        )
        for i, result in results:
            if pacing:
                result["scheduled_at"] = load_start + i / args.rate
                if "started_at" in result:
                    result["start_lag_s"] = (
                        result["started_at"] - result["scheduled_at"]
                    )
            if i in samples:
                review[i] = {
                    "task": result["task"],
                    "ok": result["ok"],
                    "answer": result.pop("answer", None),
                }
            failed += not result["ok"]
            print(json.dumps(dict(index=i, **result)), file=stream, flush=True)
            print(i, result["task"], result["ok"], flush=True)
    if pacing:
        # Include the full final arrival interval even if the last turn fails fast.
        time.sleep(max(0, load_start + args.count / args.rate - time.time()))
    load_end = time.time()
    if samples:
        for i, task in samples.items():
            prompt, files = task_inputs(task)
            review[i].update(prompt=prompt, files=files)
        path = out / "review.json"
        path.touch(mode=0o600, exist_ok=False)
        path.write_text(
            json.dumps(review, indent=2, sort_keys=True, ensure_ascii=False)
        )
    time.sleep(5)
    end = int(time.time())
    (out / "window.json").write_text(
        json.dumps(
            {
                "start": start,
                "end": end,
                "topology": args.topology,
                "case": args.case,
                "concurrency": concurrency,
                "dispatch_slots": slots,
                "load_start": load_start,
                "load_end": load_end,
                "failed": failed,
                **pacing,
            }
        )
    )
    print(
        f"{failed}/{len(turns)} turns failed; inspect retries and errors before comparison."
    )
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "cluster/monitoring/export.py"),
            name,
            str(start),
            str(end),
        ],
        check=True,
    )
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
