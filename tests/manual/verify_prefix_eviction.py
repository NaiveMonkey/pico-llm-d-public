import time

import httpx

from verify_prefix_routing import PAYLOAD

GATEWAY = "http://localhost:9000"
WORKER_2 = "http://localhost:8001"

RUN_ID = time.time_ns()


def check_prefix(client: httpx.Client):
    response = client.post(
        f"{GATEWAY}/debug/prefix-match",
        json=PAYLOAD,
    )
    response.raise_for_status()
    return response.json()


if __name__ == "__main__":
    with httpx.Client(timeout=120.0) as client:
        print("\n=== A. Before eviction ===")

        before = check_prefix(client)
        print(before)

        if before["matched_blocks"]["worker-2"] == 0:
            raise RuntimeError("No cached prefix to evict")

        print("\n=== B. Generate cache pressure ===")

        for i in range(25):
            prompt = (
                    f"Eviction experiment {RUN_ID}-{i}. "
                    + "Explain distributed inference architecture. " * 60
            )

            payload = {
                "model": "Qwen/Qwen3-0.6B",
                "messages": [
                    {"role": "user", "content": prompt}
                ],
                "max_tokens": 8,
                "stream": False,
                "chat_template_kwargs": {
                    "enable_thinking": False,
                },
            }

            response = client.post(
                f"{WORKER_2}/v1/chat/completions",
                json=payload,
            )
            response.raise_for_status()

            time.sleep(0.5)

            usage = response.json()["usage"]
            matched = check_prefix(client)

            print(
                f"Request {i + 1:02d}: "
                f"prompt_tokens={usage['prompt_tokens']}, "
                f"original_matched_blocks="
                f"{matched['matched_blocks']['worker-2']}"
            )

        print("\n=== C. After eviction ===")
        print(check_prefix(client))
