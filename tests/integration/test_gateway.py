import asyncio
import json
import time
from pathlib import Path

import httpx
import msgspec
import pytest
from fastapi.testclient import TestClient
from httpx import MockTransport

from pico_llm_d.admission.controller import AdmissionController
from pico_llm_d.admission.rate_limiter import TenantRateLimiter
from pico_llm_d.data_layer.inflight_request_tracker import InflightRequestTracker
from pico_llm_d.data_layer.kv_events.subscriber_manager import KVEventSubscriberManager
from pico_llm_d.data_layer.prefix_cache.index import KVBlockIndex
from pico_llm_d.data_layer.prefix_cache.prefix_matcher import PrefixMatcher
from pico_llm_d.data_layer.prefix_cache.token_processor import TokenProcessor
from pico_llm_d.data_layer.prefix_cache.token_producer import TokenProducer
from pico_llm_d.data_layer.worker import Worker
from pico_llm_d.data_layer.worker_registry import WorkerRegistry
from pico_llm_d.data_layer.worker_snapshot import WorkerSnapshot
from pico_llm_d.data_layer.worker_snapshot_store import WorkerSnapshotStore
from pico_llm_d.dispatcher.dispatcher import Dispatcher
from pico_llm_d.flow_control.controller import FlowController
from pico_llm_d.flow_control.policies.fairness import FairnessPolicy
from pico_llm_d.flow_control.policies.priority import PriorityPolicy
from pico_llm_d.flow_control.processor import Processor
from pico_llm_d.flow_control.queue import RequestQueue
from pico_llm_d.flow_control.saturation_detector import SaturationDetector
from pico_llm_d.gateway.app import app
from pico_llm_d.gateway.dependencies import get_request_handler
from pico_llm_d.guardrails.guardrails import Guardrails
from pico_llm_d.observability.metrics import GatewayMetrics
from pico_llm_d.overflow.policy import OverflowPolicy
from pico_llm_d.request_handler.handler import RequestHandler
from pico_llm_d.request_handler.lifecycle import RequestLifecycle
from pico_llm_d.scheduler.filters import EligibilityFilter
from pico_llm_d.scheduler.picker import MaxScorePicker
from pico_llm_d.scheduler.scheduler import Scheduler
from pico_llm_d.scheduler.scorers import (
    KVCacheScorer,
    LoadScorer,
    PrefixCacheScorer,
    WeightedScorer,
)


@pytest.fixture
def gateway_client():
    calls: list[httpx.Request] = []
    metrics = GatewayMetrics()

    def mock_worker(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/chat/completions/render":
            return httpx.Response(
                status_code=200,
                json={"token_ids": list(range(32))},
            )

        calls.append(request)

        payload = json.loads(request.content)

        if payload.get("stream"):
            return httpx.Response(
                status_code=200,
                headers={
                    "content-type": "text/event-stream",
                },
                content=(
                    b'data: {"choices":[{"delta":{"content":"Hello"}}]}\n\n'
                    b'data: {"choices":[{"delta":{"content":" world"}}]}\n\n'
                    b'data: [DONE]\n\n'
                ),
            )

        return httpx.Response(
            status_code=200,
            json={"worker_id": "worker-1"},
        )

    async def override_handler():
        async with httpx.AsyncClient(
                transport=MockTransport(mock_worker)
        ) as upstream_client:
            registry = WorkerRegistry()
            registry.register(
                Worker(
                    id="worker-1",
                    base_url="http://worker-1:8000",
                )
            )

            snapshot_store = WorkerSnapshotStore()
            snapshot_store.update(
                WorkerSnapshot(
                    worker_id="worker-1",
                    running_requests=0,
                    waiting_requests=0,
                    kv_cache_usage=0.1,
                    observed_at=time.monotonic(),
                )
            )

            guardrails = Guardrails(
                allowed_models={"test-model"},
                max_output_tokens=4096,
            )

            admission_controller = AdmissionController(
                rate_limiter=TenantRateLimiter(
                    max_requests=100,
                    window_seconds=10.0,
                ),
                max_kv_cache_usage=0.9,
            )

            queue = RequestQueue()

            processor = Processor(
                queue=queue,
                saturation_detector=SaturationDetector(
                    max_concurrency=2,
                ),
                priority_policy=PriorityPolicy(
                    max_interactive_burst=2,
                ),
                fairness_policy=FairnessPolicy(),
            )

            flow_controller = FlowController(
                processor=processor,
                max_queue_size=10,
                metrics=metrics.flow_control
            )

            inflight_tracker = InflightRequestTracker()

            kv_block_index = KVBlockIndex()
            prefix_matcher = PrefixMatcher(index=kv_block_index)

            token_processor = TokenProcessor(block_size=16)
            token_producer = TokenProducer(
                client=upstream_client,
                base_url="http://worker-1",
            )

            scheduler = Scheduler(
                worker_registry=registry,
                snapshot_store=snapshot_store,
                inflight_tracker=inflight_tracker,
                eligibility_filter=EligibilityFilter(
                    max_snapshot_age_seconds=3.0,
                    max_kv_cache_usage=0.9,
                    max_inflight_requests=2,
                ),
                prefix_matcher=prefix_matcher,
                scorer=WeightedScorer([
                    (LoadScorer(), 1.0),
                    (KVCacheScorer(), 1.0),
                ]),
                picker=MaxScorePicker(),
                metrics=metrics.scheduler
            )

            overflow_policy = OverflowPolicy(
                enabled=False,
                model_mapping={
                    "test-model": "fake-overflow-model",
                },
                rate_limiter=TenantRateLimiter(
                    max_requests=2,
                    window_seconds=60,
                ),
            )

            lifecycle = RequestLifecycle(metrics.request)

            yield RequestHandler(
                lifecycle=lifecycle,
                token_producer=token_producer,
                token_processor=token_processor,
                dispatcher=Dispatcher(upstream_client, metrics=metrics.request),
                guardrails=guardrails,
                admission_controller=admission_controller,
                snapshot_store=snapshot_store,
                flow_controller=flow_controller,
                scheduler=scheduler,
                overflow_policy=overflow_policy,
                metrics=metrics,
            )

    app.dependency_overrides[get_request_handler] = override_handler

    try:
        with TestClient(app) as client:
            yield client, calls, metrics
    finally:
        app.dependency_overrides.pop(get_request_handler, None)


def test_health(gateway_client):
    client, _, _ = gateway_client

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_chat_completion(gateway_client):
    client, calls, metrics = gateway_client

    response = client.post(
        "/v1/chat/completions",
        json={
            "model": "test-model",
            "messages": [
                {
                    "role": "user",
                    "content": "Hello",
                }
            ],
            "stream": False,
        },
    )

    assert response.status_code == 200
    assert response.json()["worker_id"] == "worker-1"

    assert len(calls) == 1
    assert calls[0].method == "POST"
    assert str(calls[0].url) == (
        "http://worker-1:8000/v1/chat/completions"
    )

    registry = metrics.registry

    assert registry.get_sample_value(
        "pico_llm_d_requests_total",
    ) == 1

    assert registry.get_sample_value(
        "pico_llm_d_request_duration_seconds_count",
        {"status": "completed"},
    ) == 1

    assert registry.get_sample_value(
        "pico_llm_d_queue_wait_seconds_count",
        {"outcome": "released"},
    ) == 1

    assert registry.get_sample_value(
        "pico_llm_d_scheduler_worker_selections_total",
        {"worker_id": "worker-1", "role": "colocated"},
    ) == 1

    assert registry.get_sample_value(
        "pico_llm_d_first_chunk_latency_seconds_count",
    ) == 0

    assert registry.get_sample_value(
        "pico_llm_d_stream_duration_seconds_count",
        {"status": "completed"},
    ) is None

    assert registry.get_sample_value(
        "pico_llm_d_upstream_duration_seconds_count",
        {
            "role": "colocated",
            "mode": "buffered",
            "outcome": "success",
        },
    ) == 1

    assert registry.get_sample_value(
        "pico_llm_d_dispatch_duration_seconds_count",
        {"status": "completed"},
    ) == 1

    request_duration = registry.get_sample_value(
        "pico_llm_d_request_duration_seconds_sum",
        {"status": "completed"},
    )

    dispatch_duration = registry.get_sample_value(
        "pico_llm_d_dispatch_duration_seconds_sum",
        {"status": "completed"},
    )

    assert 0 <= dispatch_duration <= request_duration

    assert registry.get_sample_value(
        "pico_llm_d_upstream_first_chunk_latency_seconds_count",
        {"role": "colocated"},
    ) is None


def test_chat_completion_streaming(gateway_client):
    client, calls, metrics = gateway_client

    response = client.post(
        "/v1/chat/completions",
        json={
            "model": "test-model",
            "messages": [
                {
                    "role": "user",
                    "content": "Hello",
                },
            ],
            "stream": True,
        },
    )

    assert response.status_code == 200
    assert "text/event-stream" in response.headers["content-type"]
    assert "Hello" in response.text
    assert " world" in response.text
    assert "data: [DONE]" in response.text

    assert len(calls) == 1

    registry = metrics.registry

    assert registry.get_sample_value(
        "pico_llm_d_requests_total",
    ) == 1

    assert registry.get_sample_value(
        "pico_llm_d_request_duration_seconds_count",
        {"status": "completed"},
    ) == 1

    assert registry.get_sample_value(
        "pico_llm_d_first_chunk_latency_seconds_count",
    ) == 1

    assert registry.get_sample_value(
        "pico_llm_d_stream_duration_seconds_count",
        {"status": "completed"},
    ) == 1

    assert registry.get_sample_value(
        "pico_llm_d_queue_wait_seconds_count",
        {"outcome": "released"},
    ) == 1

    assert registry.get_sample_value(
        "pico_llm_d_scheduler_worker_selections_total",
        {"worker_id": "worker-1", "role": "colocated"},
    ) == 1

    assert metrics.registry.get_sample_value(
        "pico_llm_d_upstream_duration_seconds_count",
        {
            "role": "colocated",
            "mode": "stream",
            "outcome": "success",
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

    assert registry.get_sample_value(
        "pico_llm_d_dispatch_duration_seconds_count",
        {"status": "completed"},
    ) == 1

    request_duration = registry.get_sample_value(
        "pico_llm_d_request_duration_seconds_sum",
        {"status": "completed"},
    )

    dispatch_duration = registry.get_sample_value(
        "pico_llm_d_dispatch_duration_seconds_sum",
        {"status": "completed"},
    )

    assert 0 <= dispatch_duration <= request_duration

    assert registry.get_sample_value(
        "pico_llm_d_upstream_first_chunk_latency_seconds_count",
        {"role": "colocated"},
    ) == 1

    assert registry.get_sample_value(
        "pico_llm_d_upstream_first_chunk_latency_seconds_count",
        {"role": "decode"},
    ) is None

    first_chunk_latency = registry.get_sample_value(
        "pico_llm_d_first_chunk_latency_seconds_sum",
    )

    upstream_first_chunk_latency = registry.get_sample_value(
        "pico_llm_d_upstream_first_chunk_latency_seconds_sum",
        {"role": "colocated"},
    )

    assert 0 <= upstream_first_chunk_latency <= first_chunk_latency


@pytest.mark.asyncio
@pytest.mark.parametrize("block_size", [16, 32, 64])
async def test_lifespan_routes_with_prefix_at_release(monkeypatch, tmp_path, block_size):
    profile = Path(__file__).resolve().parents[2] / "configs/local-metal.json"
    config = json.loads(profile.read_text())
    config["engine"]["block_size"] = block_size
    config["flow_control"]["max_concurrency"] = 1
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config))
    monkeypatch.setenv("PICO_CONFIG", str(path))

    # Replace the transports, not the gateway's decoder, indexer or request handler.
    def render_or_dispatch(request):
        if request.url.path == "/metrics":
            return httpx.Response(200, text=(
                "vllm:num_requests_running 0\nvllm:num_requests_waiting 0\nvllm:kv_cache_usage_perc 0.1\n"
            ))
        if request.url.path.endswith("/render"):
            content = json.loads(request.content)["messages"][0]["content"]
            count = block_size - 1 if content == "short" else 2 * block_size
            return httpx.Response(200, json={"token_ids": list(range(count))})
        return httpx.Response(200, json={"port": request.url.port})

    upstream = httpx.AsyncClient(transport=MockTransport(render_or_dispatch))
    monkeypatch.setattr(
        httpx, "AsyncClient", lambda **kwargs: upstream
    )
    publish = {}

    def connect(manager, workers):
        def store(worker_id, blocks):
            event = {
                "type": "BlockStored", "block_hashes": list(range(blocks)),
                "parent_block_hash": None, "token_ids": list(range(block_size * blocks)),
                "block_size": block_size,
            }
            frames = [b"kv@", bytes(8), msgspec.msgpack.encode([0.0, [event]])]
            manager._on_event(manager._decoder.decode(worker_id, frames))

        for worker in workers:
            publish[worker.id] = lambda blocks, w=worker: store(w.id, blocks)

    monkeypatch.setattr(KVEventSubscriberManager, "start", connect)
    observed = []
    score = PrefixCacheScorer.score

    def observe(scorer, candidates):
        scores = score(scorer, candidates)
        observed.append(({c.worker.id: c.prefix_match_info for c in candidates}, scores))
        return scores

    monkeypatch.setattr(PrefixCacheScorer, "score", observe)

    async with app.router.lifespan_context(app), asyncio.timeout(5):
        handler = app.state.handler
        while len(handler._snapshot_store.get_all()) != 2:
            await asyncio.sleep(0)

        def request(content):
            payload = {"model": config["model"]["id"], "messages": [{"role": "user", "content": content}]}
            return handler.handle(payload, tenant_id="tenant")

        publish["worker-2"](1)
        first = await request("short")
        assert observed[0][1] == {"worker-1": 0.0, "worker-2": 0.0}

        # Hold the first response open so the second request enters the real queue.
        async with asyncio.TaskGroup() as tasks:
            waiting = tasks.create_task(request("long"))
            while handler._flow_controller._queue.size() != 1:
                await asyncio.sleep(0)
            assert len(observed) == 1
            assert handler._scheduler._inflight_tracker.get_total_count() == 1
            publish["worker-1"](2)
            await handler.read_response(first)

        result = waiting.result()
        assert json.loads(await handler.read_response(result))["port"] == 8000
        matches, scores = observed[1]
        assert scores == {"worker-1": 1.0, "worker-2": 0.5}
        assert {w: (m.matched_blocks, m.total_blocks, m.block_size) for w, m in matches.items()} == {
            "worker-1": (2, 2, block_size), "worker-2": (1, 2, block_size),
        }


@pytest.mark.parametrize(
    "limits",
    [
        {"max_tokens": 1},
        {"max_completion_tokens": 1024},
        {"max_tokens": 4096, "max_completion_tokens": None},
        {"max_completion_tokens": 4096, "max_tokens": None},
    ],
)
def test_output_limit_forwarded(gateway_client, limits):
    client, calls, _ = gateway_client
    payload = {
        "model": "test-model",
        "messages": [{"role": "user", "content": "Hello"}],
        **limits,
    }
    response = client.post("/v1/chat/completions", json=payload)
    assert response.status_code == 200
    assert len(calls) == 1
    assert json.loads(calls[0].content) == payload


@pytest.mark.parametrize(
    ("limits", "reason"),
    [
        ({"max_tokens": 4097}, "max_output_tokens_exceeded"),
        ({"max_completion_tokens": 4097}, "max_output_tokens_exceeded"),
        ({"max_tokens": 32, "max_completion_tokens": 32}, "conflicting_output_token_limits"),
    ],
)
def test_output_guard_rejects_before_dispatch(gateway_client, limits, reason):
    client, calls, _ = gateway_client
    response = client.post(
        "/v1/chat/completions",
        json={
            "model": "test-model",
            "messages": [{"role": "user", "content": "Hello"}],
            "stream": True,
            **limits,
        },
    )
    assert response.status_code == 400
    assert response.json()["error"]["code"] == reason
    assert not calls


@pytest.mark.parametrize("field", ["max_tokens", "max_completion_tokens"])
@pytest.mark.parametrize("value", [0, -1, True, 1.5, "1024"])
def test_output_limit_requires_positive_integer(gateway_client, capsys, field, value):
    client, calls, _ = gateway_client
    response = client.post(
        "/v1/chat/completions",
        json={
            "model": "test-model",
            "messages": [{"role": "user", "content": "private-test-marker"}],
            field: value,
        },
    )
    assert response.status_code == 400
    assert response.json()["error"]["param"] == field
    assert not calls
    assert "private-test-marker" not in capsys.readouterr().out
