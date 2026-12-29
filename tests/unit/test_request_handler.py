import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import httpx
import pytest

from pico_llm_d.data_layer.worker import WorkerRole
from pico_llm_d.dispatcher.result import DispatchResult, StreamTiming
from pico_llm_d.observability.metrics import GatewayMetrics
from pico_llm_d.request_handler.context import RequestContext
from pico_llm_d.request_handler.handler import (
    RequestHandler,
    RequestResult,
)


@pytest.fixture
def metrics():
    return GatewayMetrics()


@pytest.fixture
def handler(metrics):
    return RequestHandler(
        lifecycle=Mock(),
        token_producer=Mock(),
        token_processor=Mock(),
        dispatcher=Mock(),
        guardrails=Mock(),
        admission_controller=Mock(),
        snapshot_store=Mock(),
        flow_controller=Mock(),
        scheduler=Mock(),
        overflow_policy=Mock(),
        metrics=metrics,
    )


@pytest.mark.asyncio
async def test_decode_stream_duration_recorded_on_completion(
        handler,
        metrics,
):
    response = httpx.Response(
        status_code=200,
        content=b"data: hello\n\ndata: [DONE]\n\n",
        headers={"content-type": "text/event-stream"},
    )

    result = RequestResult(
        context=RequestContext(),
        response=response,
        stream_timing=StreamTiming(
            role=WorkerRole.DECODE,
            started_at=time.monotonic(),
        ),
    )

    chunks = [
        chunk
        async for chunk in handler.stream_response(result)
    ]

    assert b"".join(chunks) == response.content
    assert result.stream_timing is None
    assert response.is_closed

    assert metrics.registry.get_sample_value(
        "pico_llm_d_upstream_duration_seconds_count",
        {
            "role": "decode",
            "mode": "stream",
            "outcome": "success",
        },
    ) == 1

    assert metrics.registry.get_sample_value(
        "pico_llm_d_upstream_first_chunk_latency_seconds_count",
        {"role": "decode"},
    ) == 1


class TimeoutStream(httpx.AsyncByteStream):
    async def __aiter__(self):
        yield b"data: hello\n\n"

        raise httpx.ReadTimeout("Decode stream timed out")


@pytest.mark.asyncio
async def test_decode_stream_duration_recorded_on_timeout(
        handler,
        metrics,
):
    response = httpx.Response(
        status_code=200,
        stream=TimeoutStream(),
        headers={"content-type": "text/event-stream"},
        request=httpx.Request(
            "POST",
            "http://decode:8000/v1/chat/completions",
        ),
    )

    result = RequestResult(
        context=RequestContext(),
        response=response,
        stream_timing=StreamTiming(
            role=WorkerRole.DECODE,
            started_at=time.monotonic(),
        ),
    )

    chunks = []

    with pytest.raises(httpx.ReadTimeout):
        async for chunk in handler.stream_response(result):
            chunks.append(chunk)

    assert chunks == [b"data: hello\n\n"]
    assert result.stream_timing is None
    assert response.is_closed

    assert metrics.registry.get_sample_value(
        "pico_llm_d_upstream_duration_seconds_count",
        {
            "role": "decode",
            "mode": "stream",
            "outcome": "timeout",
        },
    ) == 1

    assert metrics.registry.get_sample_value(
        "pico_llm_d_upstream_duration_seconds_count",
        {
            "role": "decode",
            "mode": "stream",
            "outcome": "success",
        },
    ) is None

    assert metrics.registry.get_sample_value(
        "pico_llm_d_upstream_first_chunk_latency_seconds_count",
        {"role": "decode"},
    ) == 1


@pytest.mark.asyncio
async def test_decode_stream_duration_recorded_on_cancel(
        handler,
        metrics,
):
    response = httpx.Response(
        status_code=200,
        stream=TimeoutStream(),
        headers={"content-type": "text/event-stream"},
        request=httpx.Request(
            "POST",
            "http://decode:8000/v1/chat/completions",
        ),
    )

    result = RequestResult(
        context=RequestContext(),
        response=response,
        stream_timing=StreamTiming(
            role=WorkerRole.DECODE,
            started_at=time.monotonic(),
        ),
    )

    assert not response.is_closed
    assert not response.is_stream_consumed

    await handler.cancel_result(result)

    assert result.stream_timing is None
    assert response.is_closed
    assert not response.is_stream_consumed

    assert metrics.registry.get_sample_value(
        "pico_llm_d_upstream_duration_seconds_count",
        {
            "role": "decode",
            "mode": "stream",
            "outcome": "canceled",
        },
    ) == 1

    assert metrics.registry.get_sample_value(
        "pico_llm_d_upstream_first_chunk_latency_seconds_count",
        {"role": "decode"},
    ) is None


@pytest.fixture
def pd_handler(handler):
    context = RequestContext()

    handler._lifecycle.start.return_value = context

    handler._guardrails.inspect.return_value.allowed = True
    handler._admission_controller.should_shed.return_value.allowed = True

    handler._token_producer.produce = AsyncMock(
        return_value=[1, 2, 3],
    )

    handler._token_processor.compute_block_keys.return_value = ()
    handler._flow_controller.enqueue_and_wait = AsyncMock()

    handler._scheduler.schedule.return_value = SimpleNamespace(
        target_worker=Mock(id="d1"),
        prefill_worker=Mock(id="p1"),
    )

    handler._dispatcher.dispatch_disaggregated = AsyncMock()

    return handler


@pytest.mark.asyncio
async def test_decode_stream_duration_recorded_once_on_overflow(
        pd_handler,
        metrics,
):
    response = httpx.Response(
        status_code=503,
        json={"error": {"code": "slice_oom"}},
    )

    pd_handler._dispatcher.dispatch_disaggregated.return_value = (
        DispatchResult(
            response=response,
            stream_timing=StreamTiming(
                role=WorkerRole.DECODE,
                started_at=time.monotonic(),
            )
        )
    )

    result = await pd_handler.handle(
        payload={"model": "test-model"},
        tenant_id="tenant-1",
        stream=True,
    )

    kwargs = pd_handler._dispatcher.dispatch_disaggregated.await_args.kwargs
    assert kwargs["prompt_tokens"] == 3
    assert kwargs["prefix_key"] is None

    metric_name = "pico_llm_d_upstream_duration_seconds_count"

    labels = {
        "role": "decode",
        "mode": "stream",
        "outcome": "http_error",
    }

    assert result.stream_timing is None

    assert metrics.registry.get_sample_value(
        metric_name,
        labels,
    ) == 1

    body = await pd_handler.read_response(result)

    assert body == response.content
    assert response.is_closed

    assert metrics.registry.get_sample_value(
        metric_name,
        labels,
    ) == 1


@pytest.mark.asyncio
async def test_decode_stream_duration_recorded_on_overflow_timeout(
        pd_handler,
        metrics,
):
    response = httpx.Response(
        status_code=503,
        stream=TimeoutStream(),
        request=httpx.Request(
            "POST",
            "http://decode:8000/v1/chat/completions",
        ),
    )

    pd_handler._dispatcher.dispatch_disaggregated.return_value = (
        DispatchResult(
            response=response,
            stream_timing=StreamTiming(
                role=WorkerRole.DECODE,
                started_at=time.monotonic(),
            )
        )
    )

    with pytest.raises(httpx.ReadTimeout):
        await pd_handler.handle(
            payload={"model": "test-model"},
            tenant_id="tenant-1",
            stream=True,
        )

    assert response.is_closed

    metric_name = "pico_llm_d_upstream_duration_seconds_count"

    assert metrics.registry.get_sample_value(
        metric_name,
        {
            "role": "decode",
            "mode": "stream",
            "outcome": "timeout",
        },
    ) == 1

    assert metrics.registry.get_sample_value(
        metric_name,
        {
            "role": "decode",
            "mode": "stream",
            "outcome": "http_error",
        },
    ) is None
