"""Reset both local prefix caches between trials while client traffic is paused."""

import argparse
import json
import re
import time
from pathlib import Path

import httpx
from prometheus_client.parser import text_string_to_metric_families

GATEWAY = {"pico_llm_d_queue_depth", "pico_llm_d_global_dispatch_slots_in_use"}
ENGINE = {"vllm:num_requests_running", "vllm:num_requests_waiting"}
CLEARED = re.compile(rb"\bkv_all_blocks_cleared worker=(worker-[01]) sequence=(\d+)\b")


def idle(client, port, expected):
    response = client.get(f"http://127.0.0.1:{port}/metrics")
    response.raise_for_status()
    seen = set()
    for family in text_string_to_metric_families(response.text):
        for sample in family.samples:
            if sample.name in expected:
                if sample.value != 0:
                    return False
                seen.add(sample.name)
    if seen != expected:
        raise ValueError(f"Missing gauges on port {port}: {sorted(expected - seen)}")
    return True


def drain(client, ports, result):
    result["idle_samples"] = 0
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        if all(idle(client, port, GATEWAY if i == 0 else ENGINE)
               for i, port in enumerate(ports)):
            result["idle_samples"] += 1
            if result["idle_samples"] == 3:
                return
        else:
            result["idle_samples"] = 0
        time.sleep(2)
    raise RuntimeError("Traffic did not drain. Pause clients and check the queues.")


def reset(client, ports, log, result):
    workers = result["workers"]
    drain(client, ports, result)
    for i, port in enumerate(ports[1:]):
        name = f"worker-{i}"
        record = workers[name]
        for attempt in range(1, 4):
            if attempt > 1:
                drain(client, ports, result)
            record["attempts"] = attempt
            record["log_offset"] = log.seek(0, 2)
            response = client.post(f"http://127.0.0.1:{port}/reset_prefix_cache")
            response.raise_for_status()
            body = response.json()
            if not isinstance(body, dict) or type(body.get("success")) is not bool:
                raise ValueError(f"Invalid reset response from {name}")
            if body["success"]:
                record["success"] = True
                break
        else:
            raise RuntimeError(f"{name} reset failed three times. Restart workers before retrying.")

    # Idle engines may defer event publication until a later scheduler step.
    # Avoid sending a completion that would warm the cache just cleared.
    for _ in range(11):
        for name, record in workers.items():
            if record["event_sequence"] is not None:
                continue
            log.seek(record["log_offset"])
            for worker, sequence in CLEARED.findall(log.read()):
                if worker.decode() == name:
                    record["event_sequence"] = int(sequence)
                    break
        if all(w["event_sequence"] is not None for w in workers.values()):
            result["status"] = "verified"
            return 0
        time.sleep(0.5)
    result["status"] = "events_pending"
    result["reason"] = (
        "Both local resets succeeded. Restart only the gateway for a clean index. "
        "Check for delayed events after the next workload."
    )
    return 3


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gateway_log", type=Path)
    parser.add_argument("--ports", type=int, nargs=3, default=[9000, 8000, 8001],
                        metavar=("GATEWAY", "WORKER0", "WORKER1"))
    args = parser.parse_args()
    if len(set(args.ports)) != 3 or not all(1 <= port <= 65535 for port in args.ports):
        parser.error("Specify three distinct valid TCP ports.")
    result = {
        "status": "failed",
        "idle_samples": 0,
        "workers": {
            f"worker-{i}": {"attempts": 0, "success": False, "event_sequence": None}
            for i in range(2)
        },
    }
    try:
        with args.gateway_log.open("rb") as log, httpx.Client(timeout=5, trust_env=False) as client:
            code = reset(client, args.ports, log, result)
    except (OSError, httpx.HTTPError, ValueError, RuntimeError) as exc:
        result["reason"] = str(exc)
        code = 1
    print(json.dumps(result))
    return code


if __name__ == "__main__":
    raise SystemExit(main())
