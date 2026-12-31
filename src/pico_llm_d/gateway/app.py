import asyncio
import logging
from contextlib import asynccontextmanager, suppress
from typing import Annotated

import httpx
from fastapi import Depends, FastAPI, Request
from fastapi.responses import Response, StreamingResponse
from prometheus_client import CONTENT_TYPE_LATEST, Gauge, generate_latest

from pico_llm_d.admission.controller import AdmissionController
from pico_llm_d.admission.rate_limiter import TenantRateLimiter
from pico_llm_d.config import load_config
from pico_llm_d.data_layer.inflight_request_tracker import InflightRequestTracker
from pico_llm_d.data_layer.kv_events.decoder import KVEventsDecoder
from pico_llm_d.data_layer.kv_events.subscriber_manager import KVEventSubscriberManager
from pico_llm_d.data_layer.metrics_collector import MetricsCollector
from pico_llm_d.data_layer.metrics_parser import MetricsParser
from pico_llm_d.data_layer.prefix_cache.index import KVBlockIndex
from pico_llm_d.data_layer.prefix_cache.indexer import Indexer
from pico_llm_d.data_layer.prefix_cache.prefix_matcher import PrefixMatcher
from pico_llm_d.data_layer.prefix_cache.token_processor import TokenProcessor
from pico_llm_d.data_layer.prefix_cache.token_producer import TokenProducer
from pico_llm_d.data_layer.worker import Worker
from pico_llm_d.data_layer.worker_registry import WorkerRegistry
from pico_llm_d.data_layer.worker_snapshot_store import WorkerSnapshotStore
from pico_llm_d.dispatcher.dispatcher import Dispatcher
from pico_llm_d.flow_control.controller import FlowController
from pico_llm_d.flow_control.policies.fairness import FairnessPolicy
from pico_llm_d.flow_control.policies.priority import PriorityPolicy
from pico_llm_d.flow_control.processor import Processor
from pico_llm_d.flow_control.queue import RequestQueue
from pico_llm_d.flow_control.saturation_detector import SaturationDetector
from pico_llm_d.gateway.dependencies import get_gateway_metrics, get_request_handler
from pico_llm_d.gateway.disconnect import run_until_disconnect
from pico_llm_d.gateway.exception_handlers import register_exception_handlers
from pico_llm_d.gateway.schemas import (
    ChatCompletionRequest,
)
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

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)

logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("pico_llm_d.scheduler").setLevel(logging.DEBUG)

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(application: FastAPI):
    config = load_config()

    async with httpx.AsyncClient(
            timeout=httpx.Timeout(5.0, read=120.0),
    ) as client:
        registry = WorkerRegistry()
        for worker in config.workers:
            registry.register(Worker(
                id=worker.id,
                role=worker.role,
                base_url=str(worker.base_url).rstrip("/"),
                kv_event_endpoint=worker.kv_event_endpoint,
                kv_event_bind=worker.kv_event_bind,
            ))

        token_producer = TokenProducer(
            client=client,
            base_url=str(config.model.render_base_url).rstrip("/"),
        )
        token_processor = TokenProcessor(block_size=config.engine.block_size)
        kv_block_index = KVBlockIndex()
        indexer = Indexer(
            token_processor=token_processor,
            index=kv_block_index,
            model_name=config.model.id,
        )

        subscribe_manager = KVEventSubscriberManager(
            decoder=KVEventsDecoder(expected_block_size=config.engine.block_size),
            on_event=indexer.process_event,
            on_reset=indexer.clear_worker
        )

        subscribe_manager.start(registry.get_all())

        prefix_matcher = PrefixMatcher(index=kv_block_index)

        logger.info("registered_workers workers=%s", registry.get_all())

        metrics = GatewayMetrics()
        Gauge(
            "pico_llm_d_dispatch_limit",
            "Configured global dispatch slots for this gateway process.",
            ("mode", "per_worker"),
            registry=metrics.registry,
        ).labels(config.deployment.mode.value, str(config.routing.max_inflight_requests)).set(
            config.flow_control.max_concurrency
        )
        dispatcher = Dispatcher(
            client, metrics=metrics.request, kv_connector=config.deployment.kv_connector,
        )
        guardrails = Guardrails(
            allowed_models={config.model.id},
            max_output_tokens=config.max_output_tokens
        )
        rate_limiter = TenantRateLimiter(
            max_requests=config.admission.tenant_rate_limit.max_requests,
            window_seconds=config.admission.tenant_rate_limit.window_seconds,
        )
        admission_controller = AdmissionController(
            rate_limiter=rate_limiter,
            max_kv_cache_usage=config.admission.max_kv_cache_usage,
            max_snapshot_age_seconds=config.routing.max_snapshot_age_seconds,
        )
        snapshot_store = WorkerSnapshotStore()
        parser = MetricsParser()
        collector = MetricsCollector(
            client=client,
            parser=parser,
            snapshot_store=snapshot_store,
            metrics=metrics,
            on_reset=indexer.clear_worker
        )
        queue = RequestQueue()
        saturation_detector = SaturationDetector(
            max_concurrency=config.flow_control.max_concurrency,
        )
        priority_policy = PriorityPolicy(
            max_interactive_burst=config.flow_control.max_interactive_burst,
        )
        fairness_policy = FairnessPolicy()
        processor = Processor(
            queue=queue,
            saturation_detector=saturation_detector,
            priority_policy=priority_policy,
            fairness_policy=fairness_policy,
        )
        flow_controller = FlowController(
            processor=processor,
            max_queue_size=config.flow_control.max_queue_size,
            metrics=metrics.flow_control,
            queue_timeout_seconds=config.flow_control.queue_timeout_seconds
        )
        inflight_tracker = InflightRequestTracker()

        metrics.flow_control.bind_queue_depth(queue.size)
        metrics.flow_control.bind_global_dispatch_slots_in_use(
            saturation_detector.get_active_count,
        )

        for worker in registry.get_all():
            metrics.data_layer.bind_inflight_requests(
                worker_id=worker.id,
                callback=lambda worker_id=worker.id:
                inflight_tracker.get_count(worker_id),
            )

        eligibility_filter = EligibilityFilter(
            max_snapshot_age_seconds=config.routing.max_snapshot_age_seconds,
            max_kv_cache_usage=config.admission.max_kv_cache_usage,
            max_inflight_requests=config.routing.max_inflight_requests
        )

        scorer = WeightedScorer([
            (LoadScorer(), config.routing.load_weight),
            (KVCacheScorer(), config.routing.kv_cache_weight),
            (PrefixCacheScorer(), config.routing.prefix_cache_weight),
        ])

        decode_scorer = WeightedScorer([
            (LoadScorer(), config.routing.load_weight),
            (KVCacheScorer(), config.routing.kv_cache_weight),
        ])

        scheduler = Scheduler(
            worker_registry=registry,
            snapshot_store=snapshot_store,
            inflight_tracker=inflight_tracker,
            eligibility_filter=eligibility_filter,
            prefix_matcher=prefix_matcher,
            scorer=scorer,
            picker=MaxScorePicker(),
            metrics=metrics.scheduler,
            block_size=config.engine.block_size,
            deployment_mode=config.deployment.mode,
            decode_scorer=decode_scorer
        )

        overflow_policy = OverflowPolicy(
            enabled=config.overflow.enabled,
            model_mapping=config.overflow.model_mapping,
            rate_limiter=TenantRateLimiter(
                max_requests=config.overflow.rate_limit.max_requests,
                window_seconds=config.overflow.rate_limit.window_seconds,
            ),
        )

        lifecycle = RequestLifecycle(metrics.request)

        handler = RequestHandler(
            lifecycle=lifecycle,
            token_producer=token_producer,
            token_processor=token_processor,
            dispatcher=dispatcher,
            guardrails=guardrails,
            admission_controller=admission_controller,
            snapshot_store=snapshot_store,
            flow_controller=flow_controller,
            scheduler=scheduler,
            overflow_policy=overflow_policy,
            metrics=metrics,
        )

        application.state.handler = handler
        application.state.metrics = metrics

        collection_task = asyncio.create_task(collector.run(registry))

        try:
            yield
        finally:
            await subscribe_manager.stop()
            collection_task.cancel()
            with suppress(asyncio.CancelledError):
                await collection_task


app = FastAPI(title="pico llm-d", version="0.0.1", lifespan=lifespan)

register_exception_handlers(app)


@app.get("/health", status_code=200)
async def health():
    return {"status": "ok"}


@app.get("/metrics")
async def get_metrics(metrics: Annotated[GatewayMetrics, Depends(get_gateway_metrics)]) -> Response:
    return Response(
        content=generate_latest(metrics.registry),
        headers={"Content-Type": CONTENT_TYPE_LATEST},
    )


@app.post("/v1/chat/completions")
async def chat_completions(
        raw_request: Request,
        request: ChatCompletionRequest,
        handler: Annotated[RequestHandler, Depends(get_request_handler)]
) -> Response:
    tenant_id = raw_request.headers.get("X-Tenant-Id", "default")
    priority = raw_request.headers.get("X-Priority", "0")
    payload = await raw_request.json()
    result = await run_until_disconnect(
        raw_request,
        handler.handle(payload=payload, tenant_id=tenant_id, stream=request.stream, priority=int(priority)),
        handler.cancel_result
    )

    if result is None:
        return Response(status_code=499)

    response = result.response

    if request.stream:
        content_type = response.headers.get("content-type", "")
        media_type = content_type.split(";", 1)[0].strip().lower()

        if response.is_success and media_type == "text/event-stream":
            return StreamingResponse(
                handler.stream_response(result),
                status_code=response.status_code,
                media_type=response.headers.get("content-type"),
            )

    return Response(
        content=await handler.read_response(result),
        status_code=response.status_code,
        media_type=response.headers.get("content-type"),
    )
