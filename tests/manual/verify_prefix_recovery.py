import httpx

from verify_prefix_routing import PAYLOAD

response = httpx.post(
    "http://localhost:9000/debug/prefix-match",
    json=PAYLOAD,
    timeout=10.0,
)

response.raise_for_status()
print(response.json())
