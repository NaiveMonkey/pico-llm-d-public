from collections.abc import Callable

from prometheus_client import CollectorRegistry, Gauge, Histogram


class FlowControlMetrics:

    def __init__(self, registry: CollectorRegistry):
        self._queue_wait_seconds = Histogram(
            name="pico_llm_d_queue_wait_seconds",
            documentation="Time spent in the gateway queue.",
            labelnames=("outcome",),
            buckets=(
                0.0001, 0.0005, 0.001, 0.005,
                0.01, 0.025, 0.05, 0.1,
                0.25, 0.5, 1, 2.5, 5, 10, 30, 60,
            ),
            registry=registry,
        )

        # Establish a baseline before the first load on a fresh gateway.
        for outcome in ("released", "timed_out", "canceled"):
            self._queue_wait_seconds.labels(outcome=outcome)

        self._queue_depth = Gauge(
            name="pico_llm_d_queue_depth",
            documentation="Current number of requests waiting in the gateway queue.",
            registry=registry,
        )

        self._global_dispatch_slots_in_use = Gauge(
            name="pico_llm_d_global_dispatch_slots_in_use",
            documentation="Current number of occupied global dispatch slots.",
            registry=registry,
        )

    def record_queue_wait(
            self,
            outcome: str,
            duration: float
    ):
        self._queue_wait_seconds.labels(
            outcome=outcome
        ).observe(duration)

    def bind_queue_depth(
            self,
            callback: Callable[[], int],
    ):
        self._queue_depth.set_function(callback)

    def bind_global_dispatch_slots_in_use(
            self,
            callback: Callable[[], int],
    ):
        self._global_dispatch_slots_in_use.set_function(callback)
