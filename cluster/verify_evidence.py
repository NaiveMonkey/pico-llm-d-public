"""Audit private Mac-side evidence before manual GPU release. Exit 1 for missing proof."""

import argparse
import csv
import json
import math
import re
import time
from collections import defaultdict
from datetime import UTC, datetime
from itertools import pairwise
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "artifacts"
STAMP = "%Y%m%dT%H%M%SZ"
PROBES = {
    "guard": [(404, "model_not_allowed"), (400, "max_output_tokens_exceeded")],
    "quota": [(200, None), (429, "tenant_rate_limit_exceeded")],
    "outage": [(503, "no_fresh_snapshot")],
    "cancel": [(200, None)],
}
JOBS = ("gateway", "worker0", "worker1")
READ_ERRORS = (ValueError, TypeError, KeyError, AttributeError, IndexError, OSError, csv.Error)


def read(path):
    return json.loads(path.read_text())


def inventory(folder, mode):
    profile = read(folder / "profile.json")
    revision = read(folder / "revisions.json")
    roles = ["colocated", "colocated"] if mode == "colocated" else ["prefill", "decode"]
    if [(w["id"], w["role"]) for w in profile["workers"]] != list(zip(["worker-0", "worker-1"], roles)):
        return False
    if mode == "pd" and profile["deployment"]["kv_connector"] != "NixlPullConnector":
        return False
    if profile["model"]["id"] != revision["repo_id"] or not all(
        re.fullmatch("[0-9a-f]{40}", revision[f"{key}_revision_resolved"] or "")
        for key in ("model", "tokenizer")
    ):
        return False
    gpu = (folder / "gpu.txt").read_text()
    devices = set()
    for i in range(2):
        config = (folder / f"pico-worker-{i}-config.txt").read_text()
        uuid = re.search(r'GPU-[0-9a-fA-F-]+', config)
        if not uuid or uuid[0] not in gpu or "running" not in config:
            return False
        devices.add(uuid[0])
        if not any(p.stat().st_size for p in folder.glob(f"pico-worker-{i}.log*") if p.is_file()):
            return False
        if "vllm:num_requests_running" not in (folder / f"worker-{i}.prom").read_text():
            return False
    return len(devices) == 2 and all((folder / name).read_text().strip() for name in (
        "image.txt", "topology.txt", "gateway.prom",
    ))


def gateway_events(backup, mode):
    events = []
    for path in backup.glob(f"{mode}-gateway-*"):
        with path.open(errors="replace") as stream:
            for line in stream:
                if "request_finished " not in line and "pd_metadata_forward_attempted " not in line:
                    continue
                when = datetime.strptime(line[:23], "%Y-%m-%d %H:%M:%S,%f").replace(tzinfo=UTC)
                fields = dict(re.findall(r"(\w+)=(\S+)", line))
                events.append((when.timestamp(), "request_finished " in line, fields))
    return sorted(events, key=lambda event: event[0])


def samples(path, start, end):
    values = defaultdict(list)
    with path.open() as stream:
        for row in csv.DictReader(stream):
            t, value = float(row["timestamp"]), float(row["value"])
            if start <= t <= end:
                if not math.isfinite(value) and (row["metric"] == "up" or row["metric"].startswith("vllm:nixl_")):
                    raise ValueError(f"Invalid {row['metric']} sample")
                if not math.isfinite(value):
                    continue
                key = row["job"], row["metric"], row["labels"]
                values[key].append((t, value))
    for points in values.values():
        points.sort()
    return values


def series(data, job, name):
    return sorted(point for (j, metric, _), pts in data.items()
                  if (j, metric) == (job, name) for point in pts)


def covered(data, start, end, outage=False):
    for job in JOBS:
        up = series(data, job, "up")
        wanted = int(job == "gateway" or not outage)
        if len(up) < 3 or any(v != wanted for _, v in up):
            return False
        times = [start, *(t for t, _ in up), end]
        if max(b - a for a, b in pairwise(times)) > 5:
            return False
        metrics = (["pico_llm_d_queue_depth", "pico_llm_d_global_dispatch_slots_in_use"]
                   if job == "gateway" else ["vllm:num_requests_running", "vllm:num_requests_waiting"])
        if wanted and any(len(series(data, job, name)) < 3 for name in metrics):
            return False
    return True


def delta(data, job, metric, window):
    # Compare matching label sets across the load. A missing baseline is unknown.
    result = 0
    found = False
    for (j, name, _), points in data.items():
        if (j, name) != (job, metric):
            continue
        if (points[0][0] > window["load_start"] or points[-1][0] < window["load_end"]
                or any(b < a for (_, a), (_, b) in pairwise(points))):
            return None
        found = True
        result += points[-1][1] - points[0][1]
    return result if found else None


def matched_hop(window, event, hops):
    if len(hops) != 1 or not window["start"] <= window["load_start"] < window["load_end"] <= window["end"]:
        return False
    hop = hops[0]
    return (hop["request_id"] == event["request_id"] and hop["src"] == "worker-0"
            and hop["dst"] == event["worker"] == "worker-1"
            and hop["configured_connector"] == "NixlPullConnector"
            and hop["prompt_tokens"].isdigit() and int(hop["prompt_tokens"]) > 0
            and re.fullmatch("[0-9a-f]{16}", hop["prefix_alias"]) is not None)


def split_proof(data, window, review):
    for metric in ("nixl_bytes_transferred_sum", "nixl_xfer_time_seconds_count"):
        if (delta(data, "worker1", "vllm:" + metric, window) or 0) <= 0:
            return False
    failure = "vllm:nixl_num_failed_transfers_total"
    if not series(data, "worker1", failure):
        return bool(review.strip())
    return delta(data, "worker1", failure, window) == 0


def probe_ok(case, obs, data, finished):
    if [(r["status"], r["code"]) for r in obs] != PROBES[case]:
        return False
    if case == "cancel":
        slots = series(data, "gateway", "pico_llm_d_global_dispatch_slots_in_use")
        return (obs[0].get("closed_after_content") is True and slots[-1][1] == 0
                and any(e["status"] == "canceled" and e["reason"] == "client_canceled"
                        for e in finished))
    return True


def recovery(data, outage):
    # The outage probe alone may cover only the down interval.
    for job in JOBS[1:]:
        up = series(data, job, "up")
        if not any(t < outage[0] and v == 1 for t, v in up):
            return False
        if not any(outage[0] <= t <= outage[1] and v == 0 for t, v in up):
            return False
        if not any(t > outage[1] and v == 1 for t, v in up):
            return False
    return True


def audit(root, rental_id, now, fallback="", review=""):
    start = datetime.strptime(rental_id, STAMP).replace(tzinfo=UTC).timestamp()
    if start > now:
        raise ValueError("Rental start is in the future.")
    elapsed = (now - start) / 60
    checks = dict.fromkeys(("colocated_inventory", "tool_turn", "mixed", "warmup", *PROBES,
                            "recovery", "pd_inventory", "pd_transfer"), False)
    notes, evidence = [], {}
    backups = list((root / f"pico-{rental_id}").glob("backup-*"))
    if not backups:
        raise ValueError("No backup. Run bash cluster/transfer.sh backup.")
    backup = max(backups, key=lambda p: p.stat().st_mtime) / "artifacts/nvidia"
    if not backup.is_dir():
        raise ValueError(f"Missing nvidia directory in {backup}")
    logs = {}
    failed_pd = any(
        re.search(r"(?:^|\n)pd_launch_exit=[1-9]\d*\s*\Z", path.read_text(errors="replace"))
        for path in backup.glob("pd-launch-*.log")
    )
    for mode in ("colocated", "pd"):
        logs[mode] = gateway_events(backup, mode)
        for folder in backup.glob(f"*-{mode}-*"):
            try:
                stamp = datetime.strptime(folder.name[:15], "%Y%m%d-%H%M%S").replace(tzinfo=UTC)
                if not start <= stamp.timestamp() <= now:
                    continue
                if "-collect-" in folder.name and inventory(folder, mode):
                    checks[mode + "_inventory"] = True
                    evidence[mode + "_inventory"] = folder.name
                if mode == "pd" and (folder / "results.json").is_file():
                    failed_pd |= any(row["status"] == "FAIL" for row in read(folder / "results.json"))
            except READ_ERRORS as exc:
                notes.append(f"{folder.name}: {exc}")
    singles, outages, returns = [], [], []
    for path in sorted(root.glob("*/*.json")):
        if path.name not in ("window.json", "probes.json"):
            continue
        folder = path.parent
        try:
            w = read(path)
            a, b, mode, case = w["start"], w["end"], w["topology"], w["case"]
            if not start <= a < b <= now or mode not in logs:
                continue
            data = samples(folder / "series.csv", a, b)
            if not covered(data, a, b, case == "outage"):
                notes.append(f"{folder.name}: check targets, gauges and scrape gaps")
                continue
            events = [(terminal, row) for t, terminal, row in logs[mode] if a <= t <= b]
            if case == "single" and any(
                not w["load_start"] <= t <= w["load_end"]
                for t, _, _ in logs[mode] if a <= t <= b
            ):
                notes.append(f"{folder.name}: traffic outside single load interval, check UTC clocks")
                continue
            finished = [r for terminal, r in events if terminal]
            hops = [r for terminal, r in events if not terminal]
            if path.name == "probes.json":
                if mode == "colocated" and w["ok"] and probe_ok(case, w["observations"], data, finished):
                    checks[case] = True
                    evidence[case] = folder.name
                    if case == "outage":
                        outages.append((a, b))
                continue
            turns = [json.loads(line) for line in (folder / "turns.jsonl").read_text().splitlines()]
            good = [r for r in turns if r["ok"] and r.get("http_statuses")
                    and set(r["http_statuses"]) == {200}]
            if len(good) != len(turns):
                notes.append(f"{folder.name}: inspect failed turns and retries")
            if mode == "colocated":
                if any(r.get("reads") and r.get("tool_errors") == 0 and len(r["steps"]) > 1 for r in good):
                    checks["tool_turn"] = True
                    evidence["tool_turn"] = folder.name
                if case == "mixed" and {r["priority"] for r in good} == {0, 1}:
                    checks["mixed"] = True
                    evidence["mixed"] = folder.name
                if case in ("mixed", "probe", "single") and good and any(
                    r["worker"] == "worker-1" and r["status"] == "completed" for r in finished
                ):
                    returns.append((a, folder.name))
            if case != "single" or len(turns) != 1 or len(good) != 1 or len(finished) != 1:
                continue
            turn, event = good[0], finished[0]
            if (turn["http_statuses"] != [200] or event["status"] != "completed"
                    or not 0 < turn["first_text_s"] <= turn["elapsed_s"]):
                continue
            if mode == "pd":
                if not matched_hop(w, event, hops):
                    notes.append(f"{folder.name}: verify isolated hop and request ID")
                    continue
                if split_proof(data, w, review):
                    checks["pd_transfer"] = True
                    evidence["pd_transfer"] = folder.name
                else:
                    notes.append(f"{folder.name}: verify NIXL deltas and failure series")
                    # A flat counter can reflect reuse. It only documents an
                    # unconfirmed attempt, never successful transfer or its cause.
                    counters = ("nixl_bytes_transferred_sum", "nixl_xfer_time_seconds_count")
                    if any(delta(data, "worker1", "vllm:" + name, w) == 0 for name in counters) or (
                        delta(data, "worker1", "vllm:nixl_num_failed_transfers_total", w) or 0
                    ) > 0:
                        evidence["pd_unconfirmed"] = folder.name
            else:
                worker = event["worker"]
                job = worker.replace("-", "")
                count = delta(data, job, "vllm:time_to_first_token_seconds_count", w)
                total = delta(data, job, "vllm:time_to_first_token_seconds_sum", w)
                if count == 1 and total is not None and total > 0:
                    singles.append((a, b, worker, folder.name, total))
        except READ_ERRORS as exc:
            notes.append(f"{folder.name}: {exc}")
    singles.sort()
    for repeat in singles[1:]:
        first = singles[0]
        if first[1] <= repeat[0] and first[2] == repeat[2]:
            checks["warmup"] = True
            evidence["warmup"] = [first[3:], repeat[3:]]
            break
    for path in root.glob("*/series.csv"):
        if not outages or (path.parent / "window.json").exists() or (path.parent / "probes.json").exists():
            continue
        try:
            trace = samples(path, start, now)
            for outage in outages:
                if recovery(trace, outage) and any(t > outage[1] for t, _ in returns):
                    checks["recovery"] = True
                    evidence["recovery"] = [path.parent.name, *[name for t, name in returns if t > outage[1]]]
        except READ_ERRORS as exc:
            notes.append(f"{path.parent.name}: {exc}")
    missing = [key for key, ok in checks.items() if not ok]
    status = "INCOMPLETE" if missing else "REVIEW"
    if "pd_transfer" in missing and fallback.strip() and not (set(missing) - {"pd_transfer", "pd_inventory"}):
        if elapsed >= 150 and (failed_pd or (checks["pd_inventory"] and "pd_unconfirmed" in evidence)):
            status = "FALLBACK_REVIEW"
        else:
            notes.append("Fallback needs 150 elapsed minutes and a failed PD launch, runtime check or documented unconfirmed transfer.")
    return {
        "status": status, "rental": rental_id, "minutes": round(elapsed, 1),
        "backup": str(backup), "missing": missing, "evidence": evidence,
        "fallback_reason": fallback, "pd_failure_review": review, "notes": notes,
        "manual_review": [
            "Confirm the hardware origin, complete backup, revisions, UTC clocks and process boundaries.",
            "Verify cold startup, same-worker placement, retries and isolated transfer traffic.",
            "Review capacity, error and cancellation cleanup, recovery ramp, Grafana and regenerated queue plot.",
            "Keep the host until review is complete. Release manually.",
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rental_id", help="Billing start in UTC, YYYYMMDDTHHMMSSZ")
    parser.add_argument("--fallback-reason", default="", help="Explain failed split transfer after 150 minutes.")
    parser.add_argument("--review-pd-failures", default="", help="Document engine log review for an absent failure counter.")
    args = parser.parse_args()
    try:
        result = audit(ROOT, args.rental_id, time.time(), args.fallback_reason, args.review_pd_failures)
    except READ_ERRORS as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2))
    return int(result["status"] == "INCOMPLETE")


if __name__ == "__main__":
    raise SystemExit(main())
