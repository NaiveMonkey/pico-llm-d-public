from prometheus_client import CollectorRegistry, Counter, Histogram


class RequestMetrics:

    def __init__(self, registry: CollectorRegistry):
        self._requests_total = Counter(
            name="pico_llm_d_requests_total",
            documentation="Total requests received by the request handler.",
            registry=registry,
        )

        self._request_outcomes_total = Counter(
            name="pico_llm_d_request_outcomes_total",
            documentation="Total terminal request outcomes.",
            labelnames=("status", "reason"),
            registry=registry,
        )

        self._request_duration_seconds = Histogram(
            name="pico_llm_d_request_duration_seconds",
            documentation="Request duration from receipt to terminal state.",
            labelnames=("status",),
            buckets=(
                0.01, 0.05, 0.1, 0.25, 0.5,
                1, 2.5, 5, 10, 30, 60, 120,
            ),
            registry=registry,
        )

        self._dispatch_duration_seconds = Histogram(
            name="pico_llm_d_dispatch_duration_seconds",
            documentation="Request duration from dispatch to terminal state.",
            labelnames=("status",),
            buckets=(
                0.01, 0.05, 0.1, 0.25, 0.5,
                1, 2.5, 5, 10, 30, 60, 120,
            ),
            registry=registry,
        )

        self._first_chunk_latency_seconds = Histogram(
            name="pico_llm_d_first_chunk_latency_seconds",
            documentation="Time from dispatch to the first upstream response chunk.",
            buckets=(
                0.001, 0.005, 0.01, 0.025, 0.05,
                0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30,
            ),
            registry=registry,
        )

        self._stream_duration_seconds = Histogram(
            name="pico_llm_d_stream_duration_seconds",
            documentation="Duration from the first response chunk to terminal state.",
            labelnames=("status",),
            buckets=(
                0.1, 0.25, 0.5, 1, 2.5,
                5, 10, 30, 60, 120, 300,
            ),
            registry=registry,
        )

        self._pd_kv_metadata_events_total = Counter(
            name="pico_llm_d_pd_kv_metadata_events_total",
            documentation="Total P/D KV transfer metadata events.",
            labelnames=("event",),
            registry=registry,
        )

        self._upstream_duration_seconds = Histogram(
            name="pico_llm_d_upstream_duration_seconds",
            documentation="Duration of individual upstream worker HTTP requests.",
            labelnames=("role", "mode", "outcome"),
            buckets=(
                0.01, 0.05, 0.1, 0.25, 0.5,
                1, 2.5, 5, 10, 30, 60, 120, 300,
            ),
            registry=registry,
        )

        self._upstream_first_chunk_latency_seconds = Histogram(
            name="pico_llm_d_upstream_first_chunk_latency_seconds",
            documentation="Time from upstream streaming request start to first response chunk.",
            labelnames=("role",),
            buckets=(
                0.01, 0.05, 0.1, 0.25, 0.5,
                1, 2.5, 5, 10, 30, 60, 120,
            ),
            registry=registry,
        )

    def record_started(self):
        self._requests_total.inc()

    def record_first_chunk_latency(self, latency: float):
        self._first_chunk_latency_seconds.observe(latency)

    def record_finished(
            self,
            status: str,
            reason: str | None,
            duration: float | None,
            stream_duration: float | None,
            dispatch_duration: float | None = None,
    ):
        self._request_outcomes_total.labels(
            status=status,
            reason=reason or "none",
        ).inc()

        if duration is not None:
            self._request_duration_seconds.labels(
                status=status
            ).observe(duration)

        if stream_duration is not None:
            self._stream_duration_seconds.labels(
                status=status,
            ).observe(stream_duration)

        if dispatch_duration is not None:
            self._dispatch_duration_seconds.labels(
                status=status,
            ).observe(dispatch_duration)

    def record_kv_metadata_event(self, event: str):
        self._pd_kv_metadata_events_total.labels(
            event=event,
        ).inc()

    def record_upstream_duration(
            self,
            role: str,
            mode: str,
            outcome: str,
            duration: float,
    ):
        self._upstream_duration_seconds.labels(
            role=role,
            mode=mode,
            outcome=outcome,
        ).observe(duration)

    def record_upstream_first_chunk_latency(
            self,
            role: str,
            duration: float,
    ):
        self._upstream_first_chunk_latency_seconds.labels(
            role=role,
        ).observe(duration)
