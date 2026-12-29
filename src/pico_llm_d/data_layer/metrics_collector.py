# Fetch worker metrics, parse responses and refresh snapshots.
import asyncio
import logging
import time
from collections.abc import Callable

import httpx

from pico_llm_d.data_layer.metrics_parser import MetricsParser
from pico_llm_d.data_layer.worker import Worker
from pico_llm_d.data_layer.worker_registry import WorkerRegistry
from pico_llm_d.data_layer.worker_snapshot import WorkerSnapshot
from pico_llm_d.data_layer.worker_snapshot_store import WorkerSnapshotStore
from pico_llm_d.observability.metrics import GatewayMetrics

logger = logging.getLogger(__name__)


class MetricsCollector:

    def __init__(
            self,
            client: httpx.AsyncClient,
            parser: MetricsParser,
            snapshot_store: WorkerSnapshotStore,
            metrics: GatewayMetrics,
            on_reset: Callable[[str], None],
    ):
        self._client = client
        self._parser = parser
        self._snapshot_store = snapshot_store
        self._metrics = metrics
        self._on_reset = on_reset

    async def collect(self, worker: Worker) -> bool:
        try:
            response = await self._client.get(
                f"{worker.base_url}/metrics",
                timeout=5.0
            )
            response.raise_for_status()

            previous = self._snapshot_store.get(worker.id)

            metrics = self._parser.parse(response.text)
            snapshot = WorkerSnapshot(
                worker_id=worker.id,
                running_requests=metrics.running_requests,
                waiting_requests=metrics.waiting_requests,
                kv_cache_usage=metrics.kv_cache_usage,
                observed_at=time.monotonic(),
                prefix_cache_queries_created=metrics.prefix_cache_queries_created,
                prefix_cache_queries_total=metrics.prefix_cache_queries_total,
            )

            if self._has_worker_restarted(previous, snapshot):
                logger.warning(
                    "worker_restart_detected worker_id=%s",
                    worker.id,
                )
                self._on_reset(worker.id)

            self._snapshot_store.update(snapshot)

        except (httpx.HTTPError, ValueError) as exc:
            logger.warning(
                "metrics_collection_failed worker=%s error=%s",
                worker.id,
                exc,
            )

            self._metrics.data_layer.record_collection(
                worker_id=worker.id,
                outcome="error"
            )

            self._on_reset(worker.id)
            self._snapshot_store.remove(worker.id)

            return False

        self._metrics.data_layer.record_collection(
            worker_id=worker.id,
            outcome="success"
        )

        return True

    async def collect_all(self, workers: list[Worker]):
        coroutines = [self.collect(worker) for worker in workers]
        await asyncio.gather(*coroutines)

    async def run(self, registry: WorkerRegistry, interval_seconds: float = 1.0):
        if interval_seconds <= 0:
            raise ValueError("interval_seconds must be positive")

        while True:
            workers = registry.get_all()
            await self.collect_all(workers)
            await asyncio.sleep(interval_seconds)

    def _has_worker_restarted(self, previous: WorkerSnapshot | None, current: WorkerSnapshot) -> bool:
        if previous is None:
            return False

        prev_created = previous.prefix_cache_queries_created
        curr_created = current.prefix_cache_queries_created

        if (prev_created is not None and curr_created is not None) and (prev_created != curr_created):
            return True

        prev_total = previous.prefix_cache_queries_total
        curr_total = current.prefix_cache_queries_total

        if (prev_total is not None and curr_total is not None) and (curr_total < prev_total):
            return True

        return False
