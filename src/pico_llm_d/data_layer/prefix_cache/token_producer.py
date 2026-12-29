import httpx


class TokenProducer:

    def __init__(
            self,
            client: httpx.AsyncClient,
            base_url: str,
            timeout_seconds: float = 5.0
    ):
        self._client = client
        self._base_url = base_url
        self._timeout_seconds = timeout_seconds

    async def produce(self, payload: dict) -> tuple[int, ...]:
        response = await self._client.post(
            f"{self._base_url}/v1/chat/completions/render",
            json=payload,
            timeout=self._timeout_seconds,
        )
        response.raise_for_status()
        body = response.json()
        return tuple(body["token_ids"])
