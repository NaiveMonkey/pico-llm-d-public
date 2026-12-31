import asyncio
import json

import httpx
import pytest

from pico_llm_d.data_layer.worker import Worker, WorkerRole
from pico_llm_d.dispatcher.dispatcher import Dispatcher
from pico_llm_d.observability.metrics import GatewayMetrics


@pytest.mark.asyncio
@pytest.mark.parametrize("limit_field", ["max_tokens", "max_completion_tokens"])
async def test_dispatch_disaggregated(caplog, limit_field):
    caplog.set_level("INFO")
    prefill_worker = Worker(
        id="p1",
        role=WorkerRole.PREFILL,
        base_url="http://prefill:8000",
    )

    decode_worker = Worker(
        id="d1",
        role=WorkerRole.DECODE,
        base_url="http://decode:8000",
    )

    payload = {
        "model": "test-model",
        "messages": [
            {"role": "user", "content": "Hello"}
        ],
        limit_field: 128,
        "stream": False,
    }

    kv_transfer_params = {
        "do_remote_decode": False,
        "do_remote_prefill": True,
        "remote_engine_id": "prefill-engine",
        "remote_block_ids": [1, 2, 3],
        "remote_host": "prefill",
        "remote_port": 5557,
    }

    events = []

    def on_prefill_finished():
        events.append("prefill_finished")

    async def mock_handler(
            request: httpx.Request,
    ) -> httpx.Response:
        body = json.loads(request.content)

        assert request.headers["X-Request-Id"] == "req-1"

        if request.url.host == "prefill":
            events.append("prefill")

            assert body["max_tokens"] == 1
            assert "max_completion_tokens" not in body
            assert body["stream"] is False
            assert body["kv_transfer_params"]["do_remote_decode"] is True

            return httpx.Response(
                status_code=200,
                json={
                    "kv_transfer_params": kv_transfer_params,
                },
            )

        if request.url.host == "decode":
            events.append("decode")

            assert body[limit_field] == 128
            assert body["kv_transfer_params"] == kv_transfer_params

            return httpx.Response(
                status_code=200,
                json={"result": "success"},
            )

        raise AssertionError("Unexpected worker")

    transport = httpx.MockTransport(mock_handler)

    async with httpx.AsyncClient(transport=transport) as client:
        metrics = GatewayMetrics()
        dispatcher = Dispatcher(client, metrics=metrics.request, kv_connector="test-connector")

        dispatch_result = await dispatcher.dispatch_disaggregated(
            prefill_worker=prefill_worker,
            decode_worker=decode_worker,
            payload=payload,
            request_id="req-1",
            stream=False,
            on_prefill_finished=on_prefill_finished,
            prompt_tokens=33,
            prefix_key="private-prefix",
        )

        assert "pd_metadata_forward_attempted request_id=req-1 src=p1 dst=d1 prompt_tokens=33" in caplog.text
        assert "configured_connector=test-connector" in caplog.text
        assert "prefix_alias=unavailable" not in caplog.text
        assert "private-prefix" not in caplog.text
        assert "prefill-engine" not in caplog.text
        assert "Hello" not in caplog.text
        assert dispatch_result.response.status_code == 200
        assert dispatch_result.response.json() == {"result": "success"}
        assert dispatch_result.stream_timing is None

        assert metrics.registry.get_sample_value(
            "pico_llm_d_upstream_duration_seconds_count",
            {
                "role": "prefill",
                "mode": "buffered",
                "outcome": "success",
            },
        ) == 1

        assert metrics.registry.get_sample_value(
            "pico_llm_d_upstream_duration_seconds_count",
            {
                "role": "decode",
                "mode": "buffered",
                "outcome": "success",
            },
        ) == 1

    assert events == [
        "prefill",
        "prefill_finished",
        "decode",
    ]

    assert payload[limit_field] == 128
    assert "kv_transfer_params" not in payload


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    ("exception_type", "expected_outcome"),
    [
        (httpx.ConnectTimeout, "timeout"),
        (httpx.ConnectError, "transport_error"),
        (asyncio.CancelledError, "canceled"),
    ],
)
async def test_upstream_duration_recorded_on_dispatch_failure(
        stream,
        exception_type,
        expected_outcome,
):
    worker = Worker(
        id="worker-1",
        role=WorkerRole.COLOCATED,
        base_url="http://worker:8000",
    )

    payload = {
        "model": "test-model",
        "messages": [
            {"role": "user", "content": "Hello"},
        ],
        "stream": stream,
    }

    async def mock_handler(
            request: httpx.Request,
    ) -> httpx.Response:
        raise exception_type("Simulated dispatch failure")

    transport = httpx.MockTransport(mock_handler)
    metrics = GatewayMetrics()

    async with httpx.AsyncClient(transport=transport) as client:
        dispatcher = Dispatcher(
            client,
            metrics=metrics.request,
        )

        with pytest.raises(exception_type):
            if stream:
                await dispatcher.dispatch_stream(worker, payload)
            else:
                await dispatcher.dispatch(worker, payload)

    mode = "stream" if stream else "buffered"
    registry = metrics.registry

    assert registry.get_sample_value(
        "pico_llm_d_upstream_duration_seconds_count",
        {
            "role": "colocated",
            "mode": mode,
            "outcome": expected_outcome,
        },
    ) == 1

    assert registry.get_sample_value(
        "pico_llm_d_upstream_duration_seconds_count",
        {
            "role": "colocated",
            "mode": mode,
            "outcome": "success",
        },
    ) is None
