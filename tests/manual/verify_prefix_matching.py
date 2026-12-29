"""Legacy diagnostic: requires /debug/prefix-match (not exposed by the current gateway)."""

import time

import httpx

from pico_llm_d.config import load_config

GATEWAY_URL = "http://127.0.0.1:9000"
WORKER_1_URL = "http://127.0.0.1:8000"
WORKER_2_URL = "http://127.0.0.1:8001"

MODEL = "Qwen/Qwen3-0.6B"

RUN_ID = time.time_ns()

PREFIX = (
        f"Experiment {RUN_ID}. "
        + "Explain the architecture of distributed inference systems. " * 40
)

PROMPT = PREFIX + "Focus on scheduling and load balancing."


def make_payload(prompt: str) -> dict:
    return {
        "model": MODEL,
        "messages": [
            {"role": "user", "content": prompt}
        ],
        "max_tokens": 32,
        "stream": False,
        "chat_template_kwargs": {
            "enable_thinking": False
        },
    }


def check_match(client, title, prompt):
    response = client.post(
        f"{GATEWAY_URL}/debug/prefix-match",
        json=make_payload(prompt),
    )
    response.raise_for_status()

    result = response.json()

    print(f"\n{'=' * 60}")
    print(title)
    print(f"{'=' * 60}")
    print(f"Prompt tokens: {result['prompt_tokens']}")
    print(f"Total blocks:  {result['total_blocks']}")

    for worker_id, matched in sorted(
            result["matched_blocks"].items()
    ):
        total = result["total_blocks"]
        ratio = matched / total if total else 0

        print(
            f"{worker_id}: "
            f"{matched}/{total} blocks "
            f"({ratio:.1%})"
        )


def warm_worker(client, worker_url, prompt):
    response = client.post(
        f"{worker_url}/v1/chat/completions",
        json=make_payload(prompt),
    )
    response.raise_for_status()

    print(f"\nInference completed: {worker_url}")
    print(f"Usage: {response.json()['usage']}")

    # Allow asynchronous KV events to reach the gateway.
    time.sleep(1)


def get_prefix_cache_metrics(client, worker_url):
    response = client.get(f"{worker_url}/metrics")
    response.raise_for_status()

    from prometheus_client.parser import (
        text_string_to_metric_families,
    )

    metrics = {
        "vllm:prefix_cache_queries_total": 0,
        "vllm:prefix_cache_hits_total": 0,
    }

    for family in text_string_to_metric_families(response.text):
        for sample in family.samples:
            if sample.name in metrics:
                metrics[sample.name] += sample.value

    return metrics


def verify_actual_hits(client, worker_url, prompt):
    prediction = client.post(
        f"{GATEWAY_URL}/debug/prefix-match",
        json=make_payload(prompt),
    )
    prediction.raise_for_status()
    prediction = prediction.json()

    predicted_blocks = prediction["matched_blocks"]["worker-1"]
    predicted_tokens = predicted_blocks * load_config().engine.block_size

    before = get_prefix_cache_metrics(client, worker_url)

    warm_worker(client, worker_url, prompt)

    after = get_prefix_cache_metrics(client, worker_url)

    actual_queries = (
            after["vllm:prefix_cache_queries_total"]
            - before["vllm:prefix_cache_queries_total"]
    )

    actual_hits = (
            after["vllm:prefix_cache_hits_total"]
            - before["vllm:prefix_cache_hits_total"]
    )

    print(f"\n{'=' * 60}")
    print("F. Prediction vs Actual")
    print(f"{'=' * 60}")
    print(f"Predicted cached tokens: {predicted_tokens}")
    print(f"Actual queried tokens:   {actual_queries:.0f}")
    print(f"Actual cached tokens:    {actual_hits:.0f}")
    print(f"Prediction correct:      {predicted_tokens == actual_hits}")


def main():
    with httpx.Client(timeout=120.0) as client:
        check_match(
            client,
            "A. Cold prefix",
            PROMPT,
        )

        warm_worker(client, WORKER_1_URL, PROMPT)

        check_match(
            client,
            "B. Worker 1 warmed",
            PROMPT,
        )

        warm_worker(client, WORKER_2_URL, PROMPT)

        check_match(
            client,
            "C. Both workers warmed",
            PROMPT,
        )

        check_match(
            client,
            "D. Modified suffix",
            PREFIX + "Discuss GPU memory management.",
        )

        check_match(
            client,
            "E. Modified prefix",
            f"Completely different experiment {RUN_ID}. "
            + PROMPT,
        )

        verify_actual_hits(client, WORKER_1_URL, PROMPT)


if __name__ == "__main__":
    main()
