from unittest.mock import Mock

import httpx
import pytest

from pico_llm_d.data_layer.metrics_collector import MetricsCollector
from pico_llm_d.data_layer.metrics_parser import MetricsParser
from pico_llm_d.data_layer.worker import Worker
from pico_llm_d.data_layer.worker_snapshot_store import WorkerSnapshotStore
from pico_llm_d.observability.metrics import GatewayMetrics

METRICS_TEXT = """
# TYPE vllm:num_requests_running gauge
vllm:num_requests_running 3.0

# TYPE vllm:num_requests_waiting gauge
vllm:num_requests_waiting 2.0

# TYPE vllm:kv_cache_usage_perc gauge
vllm:kv_cache_usage_perc 0.65
"""


@pytest.mark.asyncio
async def test_collect_success():
    def mock_worker(request: httpx.Request) -> httpx.Response:
        return httpx.Response(status_code=200, text=METRICS_TEXT)

    transport = httpx.MockTransport(mock_worker)

    async with httpx.AsyncClient(transport=transport) as client:
        store = WorkerSnapshotStore()
        on_reset = Mock()
        collector = MetricsCollector(
            client,
            MetricsParser(),
            store,
            GatewayMetrics(),
            on_reset=on_reset,
        )
        worker = Worker(id="worker-1", base_url="http://localhost:8001")

        result = await collector.collect(worker)
        snapshot = store.get(worker.id)

        assert result
        assert snapshot is not None
        assert snapshot.running_requests == 3
        assert snapshot.waiting_requests == 2
        assert snapshot.kv_cache_usage == 0.65
        on_reset.assert_not_called()


@pytest.mark.asyncio
async def test_collect_http_failure():
    responses = iter([
        httpx.Response(200, text=METRICS_TEXT),
        httpx.Response(503),
    ])

    def mock_worker(request: httpx.Request) -> httpx.Response:
        return next(responses)

    transport = httpx.MockTransport(mock_worker)

    async with httpx.AsyncClient(transport=transport) as client:
        store = WorkerSnapshotStore()
        on_reset = Mock()

        collector = MetricsCollector(
            client,
            MetricsParser(),
            store,
            GatewayMetrics(),
            on_reset=on_reset,
        )

        worker = Worker(
            id="worker-1",
            base_url="http://localhost:8001",
        )

        first = await collector.collect(worker)

        assert first
        assert store.get(worker.id) is not None
        on_reset.assert_not_called()

        second = await collector.collect(worker)

        assert not second
        assert store.get(worker.id) is None
        on_reset.assert_called_once_with(worker.id)


@pytest.mark.asyncio
async def test_collect_parse_failure():
    responses = iter([
        httpx.Response(200, text=METRICS_TEXT),
        httpx.Response(200, text=""),
    ])

    def mock_worker(request: httpx.Request) -> httpx.Response:
        return next(responses)

    transport = httpx.MockTransport(mock_worker)

    async with httpx.AsyncClient(transport=transport) as client:
        store = WorkerSnapshotStore()
        on_reset = Mock()
        collector = MetricsCollector(
            client,
            MetricsParser(),
            store,
            GatewayMetrics(),
            on_reset=on_reset,
        )
        worker = Worker(id="worker-1", base_url="http://localhost:8001")

        first = await collector.collect(worker)
        f_snapshot = store.get(worker.id)

        assert first
        assert f_snapshot is not None

        second = await collector.collect(worker)
        s_snapshot = store.get(worker.id)

        assert not second
        assert s_snapshot is None
        on_reset.assert_called_once_with(worker.id)


def make_metrics_text(
        created: float | None = None,
        total: int | None = None,
) -> str:
    text = METRICS_TEXT

    if created is not None:
        text += f"""
# TYPE vllm:prefix_cache_queries_created gauge
vllm:prefix_cache_queries_created {created}
"""

    if total is not None:
        text += f"""
# TYPE vllm:prefix_cache_queries_total counter
vllm:prefix_cache_queries_total {total}
"""

    return text


@pytest.mark.asyncio
async def test_collect_created_changed():
    responses = iter([
        httpx.Response(
            200,
            text=make_metrics_text(created=100.0, total=500),
        ),
        httpx.Response(
            200,
            text=make_metrics_text(created=200.0, total=500),
        ),
    ])

    def mock_worker(request: httpx.Request) -> httpx.Response:
        return next(responses)

    transport = httpx.MockTransport(mock_worker)

    async with httpx.AsyncClient(transport=transport) as client:
        store = WorkerSnapshotStore()
        on_reset = Mock()
        collector = MetricsCollector(
            client,
            MetricsParser(),
            store,
            GatewayMetrics(),
            on_reset=on_reset,
        )
        worker = Worker(id="worker-1", base_url="http://localhost:8001")

        first = await collector.collect(worker)
        assert first
        on_reset.assert_not_called()

        second = await collector.collect(worker)
        assert second
        on_reset.assert_called_once_with(worker.id)

        snapshot = store.get(worker.id)
        assert snapshot is not None
        assert snapshot.prefix_cache_queries_created == 200.0
        assert snapshot.prefix_cache_queries_total == 500


@pytest.mark.asyncio
async def test_collect_counter_reset():
    responses = iter([
        httpx.Response(
            200,
            text=make_metrics_text(created=None, total=500),
        ),
        httpx.Response(
            200,
            text=make_metrics_text(created=None, total=100),
        ),
    ])

    def mock_worker(request: httpx.Request) -> httpx.Response:
        return next(responses)

    transport = httpx.MockTransport(mock_worker)

    async with httpx.AsyncClient(transport=transport) as client:
        store = WorkerSnapshotStore()
        on_reset = Mock()
        collector = MetricsCollector(
            client,
            MetricsParser(),
            store,
            GatewayMetrics(),
            on_reset=on_reset,
        )
        worker = Worker(id="worker-1", base_url="http://localhost:8001")

        first = await collector.collect(worker)
        assert first
        on_reset.assert_not_called()

        second = await collector.collect(worker)
        assert second
        on_reset.assert_called_once_with(worker.id)

        snapshot = store.get(worker.id)
        assert snapshot is not None
        assert snapshot.prefix_cache_queries_created is None
        assert snapshot.prefix_cache_queries_total == 100
