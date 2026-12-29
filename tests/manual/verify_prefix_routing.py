import time

import httpx
from prometheus_client.parser import text_string_to_metric_families

GATEWAY = "http://127.0.0.1:9000"
WORKER_2 = "http://127.0.0.1:8001"

RUN_ID = "worker-recovery-test-001"

PROMPT = (
        f"Routing experiment {RUN_ID}. "
        + "Explain the architecture of distributed inference systems. " * 40
        + "Focus on scheduling and load balancing."
)

PAYLOAD = {
    "model": "Qwen/Qwen3-0.6B",
    "messages": [
        {"role": "user", "content": PROMPT},
    ],
    "max_tokens": 32,
    "stream": False,
    "chat_template_kwargs": {
        "enable_thinking": False,
    },
}


def read_prefix_metrics(client):
    response = client.get(f"{WORKER_2}/metrics")
    response.raise_for_status()

    values = {}

    for family in text_string_to_metric_families(response.text):
        for sample in family.samples:
            if sample.name in {
                "vllm:prefix_cache_queries_total",
                "vllm:prefix_cache_hits_total",
            }:
                values[sample.name] = sample.value

    return (
        values["vllm:prefix_cache_queries_total"],
        values["vllm:prefix_cache_hits_total"],
    )


if __name__ == "__main__":
    with httpx.Client(timeout=120.0) as client:
        print("\n=== A. Cold prefix ===")
        response = client.post(
            f"{GATEWAY}/debug/prefix-match",
            json=PAYLOAD,
        )
        response.raise_for_status()
        print(response.json())

        print("\n=== B. Warm worker-2 directly ===")
        response = client.post(
            f"{WORKER_2}/v1/chat/completions",
            json=PAYLOAD,
        )
        response.raise_for_status()
        print(response.json()["usage"])

        time.sleep(1)

        print("\n=== C. Check prefix location ===")
        response = client.post(
            f"{GATEWAY}/debug/prefix-match",
            json=PAYLOAD,
        )
        response.raise_for_status()
        print(response.json())

        before_queries, before_hits = read_prefix_metrics(client)

        print("\n=== D. Request through gateway ===")
        response = client.post(
            f"{GATEWAY}/v1/chat/completions",
            json=PAYLOAD,
        )
        response.raise_for_status()
        print(response.json()["usage"])

        time.sleep(1)

        after_queries, after_hits = read_prefix_metrics(client)

        print("\n=== E. Actual worker-2 cache metrics ===")

        query_delta = after_queries - before_queries
        hit_delta = after_hits - before_hits

        print(f"Queried tokens: {query_delta}")
        print(f"Cached tokens:  {hit_delta}")

        if query_delta > 0:
            print(f"Hit ratio: {hit_delta / query_delta:.2%}")
