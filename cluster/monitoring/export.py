"""Export raw Prometheus samples from a bounded session; no interpolation."""
import argparse
import csv
import json
import re
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen

METRICS = [
    "up", "pico_llm_d_dispatch_limit", "pico_llm_d_queue_depth", "pico_llm_d_global_dispatch_slots_in_use",
    "pico_llm_d_request_outcomes_total", "pico_llm_d_queue_wait_seconds_bucket",
    "pico_llm_d_queue_wait_seconds_sum", "pico_llm_d_queue_wait_seconds_count",
    "pico_llm_d_scheduler_worker_selections_total", "pico_llm_d_overflow_decisions_total",
    "pico_llm_d_pd_kv_metadata_events_total", "pico_llm_d_metrics_collection_total",
    "pico_llm_d_first_chunk_latency_seconds_sum", "pico_llm_d_first_chunk_latency_seconds_count",
    "vllm:time_to_first_token_seconds_sum", "vllm:time_to_first_token_seconds_count",
    "vllm:nixl_xfer_time_seconds_count",
    "vllm:num_requests_waiting", "vllm:num_requests_running", "vllm:num_preemptions_total",
    "vllm:kv_cache_usage_perc", "vllm:prefix_cache_queries_total", "vllm:prefix_cache_hits_total",
    "vllm:nixl_bytes_transferred_sum", "vllm:nixl_bytes_transferred_count",
    "vllm:nixl_xfer_time_seconds_sum", "vllm:nixl_num_failed_transfers_total",
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run")
    parser.add_argument("start", type=int)
    parser.add_argument("end", type=int)
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.run) or not 0 < args.end - args.start <= 86400:
        parser.error("Use a simple run ID and a positive interval up to 24 hours.")
    query = '{job=~"gateway|worker0|worker1",__name__=~"' + "|".join(METRICS) + '"}'
    params = urlencode({"query": f"{query}[{args.end - args.start}s]", "time": args.end})
    with urlopen("http://127.0.0.1:9090/api/v1/query?" + params, timeout=60) as response:
        series = json.load(response)["data"]["result"]
    out = Path(__file__).resolve().parents[2] / "artifacts" / args.run / "series.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    healthy = set()
    with out.open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["timestamp", "job", "metric", "labels", "value"])
        for item in series:
            labels = item["metric"]
            job = labels.pop("job")
            name = labels.pop("__name__")
            labels.pop("instance", None)
            for timestamp, value in item["values"]:
                writer.writerow([timestamp, job, name, json.dumps(labels, sort_keys=True), value])
                if name == "up" and float(value) == 1:
                    healthy.add(job)
    print(out)
    missing = {"gateway", "worker0", "worker1"} - healthy
    if missing:
        raise SystemExit(f"No successful scrape for {sorted(missing)}; check targets before teardown.")


if __name__ == "__main__":
    main()
