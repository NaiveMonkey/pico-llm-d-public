from collections.abc import Callable

from prometheus_client import CollectorRegistry, Counter, Gauge


class DataLayerMetrics:

    def __init__(self, registry: CollectorRegistry):
        self._inflight_requests = Gauge(
            name="pico_llm_d_inflight_requests",
            documentation="Current gateway-tracked inflight requests per worker.",
            labelnames=("worker_id",),
            registry=registry,
        )

        self._metrics_collection_total = Counter(
            name="pico_llm_d_metrics_collection_total",
            documentation="Total worker metrics collection attempts by outcome.",
            labelnames=("worker_id", "outcome"),
            registry=registry,
        )

    def bind_inflight_requests(
            self,
            worker_id: str,
            callback: Callable[[], int],
    ) -> None:
        self._inflight_requests.labels(
            worker_id=worker_id,
        ).set_function(callback)

    def record_collection(
            self,
            worker_id: str,
            outcome: str,
    ):
        self._metrics_collection_total.labels(
            worker_id=worker_id,
            outcome=outcome,
        ).inc()
