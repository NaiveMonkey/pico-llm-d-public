"""Check the public release offline with only Python's standard library."""

import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

if __package__:
    from .layers import report
else:
    from layers import report

ROOT = Path(__file__).resolve().parent


def read(name):
    return json.loads((ROOT / name).read_text(encoding="utf-8"))


def check(condition, context):
    if not condition:
        raise ValueError(f"Evidence mismatch in {context}")


def verify_files():
    expected = {}
    for line in (ROOT / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split("  ", 1)
        expected[name] = digest
    actual = {
        path.relative_to(ROOT).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in ROOT.rglob("*")
        if path.suffix in {".json", ".csv", ".jsonl"}
    }
    check(actual == expected, sorted(set(actual.items()) ^ set(expected.items())))


def verify_pressure(trials):
    guide = (ROOT / "README.md").read_text(encoding="utf-8").split(
        "## Long-prompt latency\n", 1
    )[-1]
    for concurrency, n in ((4, 16), (8, 32), (16, 80)):
        name = f"synthetic-pressure{concurrency}"
        trial = trials[name]
        check(trial["concurrency"] == concurrency, name)
        check(trial["n"] == trial["engine_count"] == n, name)
        check(trial["output_tokens"] == 32 * n, name)
        ttft, e2e = trial["median_ms"], trial["e2e_median_ms"]
        wait = trial["engine_queue_sum_ms"] / n
        tpot = trial["engine_tpot_sum_ms"] / n
        check(0 < ttft <= e2e and wait >= 0 and tpot > 0, name)
        row = f"| {concurrency} | {n} | {ttft:.1f} | {e2e:.1f} | {wait:.2f} | {tpot:.2f} |"
        check(row in guide.splitlines(), f"{name} latency table")


def main():
    verify_files()
    check(report() == (ROOT / "TABLES.md").read_text(), "validation tables")
    runs = read("manifest.json")["runs"]
    revised = read("evidence/revised.json")
    gateway = read("evidence/gateway.json")["runs"]
    totals = Counter()
    for name, run in runs.items():
        check((ROOT / name / "series.csv").is_file(), name)
        if run["kind"] != "pi":
            continue
        window = read(f"{name}/window.json")
        lines = (ROOT / name / "turns.jsonl").read_text().splitlines()
        turns = [json.loads(line) for line in lines]
        totals[run["version"]] += len(turns)
        check(sorted(t["index"] for t in turns) == list(range(run["turns"])), name)
        successes = sum(t["ok"] for t in turns)
        check(successes == run["successes"] == len(turns) - window["failed"], name)
        if window.get("phase") == "validation":
            limits = {"explain": 5, "study": 10, "investigate": 20, "batch": 60}
            attempts, hits = Counter(), Counter()
            for turn in turns:
                check(turn["priority"] in (0, 1), name)
                group = (
                    "batch" if turn["priority"] == 1 else turn["task"].split("/")[-1]
                )
                attempts[group] += 1
                if turn["ok"] and 0 < turn["elapsed_s"] <= limits[group]:
                    hits[group] += 1
            check(attempts == {key: 24 for key in limits}, name)
            check(all(hits[key] == run["on_time"][key] for key in limits), name)
            print(f"{name}: {successes}/96 successful")
        http = Counter(str(s) for t in turns for s in t["http_statuses"])
        if name in gateway:
            check(http == Counter(gateway[name]["http"]), name)
        if name in revised:
            evidence = revised[name]
            check(sum(http.values()) == evidence["http"], name)
            missing = [t["index"] for t in turns if "tokens" not in t]
            check(missing == evidence["missing_usage_indices"], name)
            for key in ("input", "output"):
                usage = sum(s[key] for t in turns for s in t.get("tokens", []))
                gap = evidence["unattributed_engine_usage"].get(key, 0)
                check(usage + gap == evidence[key], name)
    check(totals == {"initial": 675, "revised": 192}, totals)

    for hop in read("evidence/hops.json")["runs"]:
        split = hop["src"] != hop["dst"]
        check(hop["metadata_attempts"] == int(split), hop["run"])
        delta = hop["decode_nixl"]
        if split:
            check(
                delta["transfers"] == 1
                and delta["failures"] == 0
                and delta["bytes"] > 0,
                hop["run"],
            )
        else:
            check(delta is None, hop["run"])

    trials = read("evidence/supplement.json")
    verify_pressure(trials)
    pressure = trials["synthetic-pressure16"]
    with (ROOT / "synthetic-pressure16/evictions.csv").open() as stream:
        events = list(csv.DictReader(stream))
    for key, field in (
        ("observed_blocks", "removed"),
        ("indexed_blocks_removed", "invalidated"),
    ):
        check(sum(int(e[key]) for e in events) == pressure[field], field)
    print(
        f"Verified checksums, {len(runs)} scrape windows and {sum(totals.values())} Pi turns."
    )


if __name__ == "__main__":
    main()
