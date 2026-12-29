from prometheus_client import CollectorRegistry, Counter, Histogram

from pico_llm_d.data_layer.worker import WorkerRole


class SchedulerMetrics:
    def __init__(self, registry: CollectorRegistry):
        self._scheduling_attempts_total = Counter(
            name="pico_llm_d_scheduling_attempts_total",
            documentation="Total scheduling attempts.",
            registry=registry,
        )

        self._scheduling_outcomes_total = Counter(
            name="pico_llm_d_scheduling_outcomes_total",
            documentation="Total scheduling results by outcome, reason and phase.",
            labelnames=("outcome", "reason", "phase"),
            registry=registry,
        )

        self._scheduling_duration_seconds = Histogram(
            name="pico_llm_d_scheduling_duration_seconds",
            documentation="End-to-end scheduler execution time in seconds.",
            labelnames=("outcome",),
            buckets=(
                0.00001, 0.00005, 0.0001, 0.0005,
                0.001, 0.005, 0.01, 0.05,
                0.1, 0.5, 1.0,
            ),
            registry=registry,
        )

        self._scheduler_worker_selections_total = Counter(
            name="pico_llm_d_scheduler_worker_selections_total",
            documentation="Total successful worker selections with capacity reservation.",
            labelnames=("worker_id", "role"),
            registry=registry,
        )

        self._scheduler_candidate_count = Histogram(
            name="pico_llm_d_scheduler_candidate_count",
            documentation="Number of scheduling candidates before and after filtering.",
            labelnames=("stage",),
            buckets=(0, 1, 2, 4, 8, 16, 32, 64, 128),
            registry=registry,
        )

    def record_attempt(self):
        self._scheduling_attempts_total.inc()

    def record_candidates_before_filter(self, count: int):
        self._scheduler_candidate_count.labels(
            stage="before_filter",
        ).observe(count)

    def record_candidates_after_filter(self, count: int):
        self._scheduler_candidate_count.labels(
            stage="after_filter",
        ).observe(count)

    def record_success(
            self,
            duration: float,
            targets: dict[WorkerRole, str],
    ):
        self._scheduling_outcomes_total.labels(
            outcome="success",
            reason="none",
            phase="complete",
        ).inc()

        self._scheduling_duration_seconds.labels(
            outcome="success",
        ).observe(duration)

        for role, worker_id in targets.items():
            self._scheduler_worker_selections_total.labels(
                worker_id=worker_id,
                role=role.value,
            ).inc()

    def record_failure(
            self,
            duration: float,
            reason: str,
            phase: str
    ):
        self._scheduling_outcomes_total.labels(
            outcome="failure",
            reason=reason,
            phase=phase,
        ).inc()

        self._scheduling_duration_seconds.labels(
            outcome="failure",
        ).observe(duration)
