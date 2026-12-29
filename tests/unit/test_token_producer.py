import json

import httpx
import pytest

from pico_llm_d.data_layer.prefix_cache.token_producer import TokenProducer

BASE_URL = "http://render-server:8082"

PAYLOAD = {
    "model": "Qwen/Qwen3-0.6B",
    "messages": [
        {"role": "user", "content": "Hello"}
    ],
    "max_tokens": 32,
    "chat_template_kwargs": {
        "enable_thinking": False
    },
}


@pytest.mark.asyncio
async def test_produce_token_ids():
    def handler(request: httpx.Request):
        assert request.method == "POST"
        assert str(request.url) == (
            f"{BASE_URL}/v1/chat/completions/render"
        )
        assert json.loads(request.content) == PAYLOAD

        return httpx.Response(
            200,
            json={
                "token_ids": [151644, 872, 198],
                "features": None,
            },
        )

    transport = httpx.MockTransport(handler)

    async with httpx.AsyncClient(transport=transport) as client:
        producer = TokenProducer(client, BASE_URL)

        result = await producer.produce(PAYLOAD)

        assert result == (151644, 872, 198)
        assert isinstance(result, tuple)


@pytest.mark.asyncio
@pytest.mark.parametrize("status_code", [403, 500])
async def test_propagates_http_status_error(status_code):
    def handler(request: httpx.Request):
        return httpx.Response(status_code)

    transport = httpx.MockTransport(handler)

    async with httpx.AsyncClient(transport=transport) as client:
        producer = TokenProducer(client, BASE_URL)

        with pytest.raises(httpx.HTTPStatusError) as exc_info:
            await producer.produce(PAYLOAD)

        assert exc_info.value.response.status_code == status_code


@pytest.mark.asyncio
async def test_propagates_connection_error():
    def handler(request: httpx.Request):
        raise httpx.ConnectError(
            "Connection failed",
            request=request,
        )

    transport = httpx.MockTransport(handler)

    async with httpx.AsyncClient(transport=transport) as client:
        producer = TokenProducer(client, BASE_URL)

        with pytest.raises(httpx.ConnectError):
            await producer.produce(PAYLOAD)


@pytest.mark.asyncio
async def test_propagates_timeout():
    def handler(request: httpx.Request):
        raise httpx.ReadTimeout(
            "Render timeout",
            request=request,
        )

    transport = httpx.MockTransport(handler)

    async with httpx.AsyncClient(transport=transport) as client:
        producer = TokenProducer(client, BASE_URL)

        with pytest.raises(httpx.ReadTimeout):
            await producer.produce(PAYLOAD)


@pytest.mark.asyncio
async def test_propagates_missing_token_ids():
    def handler(request: httpx.Request):
        return httpx.Response(
            200,
            json={"features": None},
        )

    transport = httpx.MockTransport(handler)

    async with httpx.AsyncClient(transport=transport) as client:
        producer = TokenProducer(client, BASE_URL)

        with pytest.raises(KeyError):
            await producer.produce(PAYLOAD)
