from prometheus_client import CollectorRegistry, Counter

from pico_llm_d.overflow.decision import OverflowDecision


class OverflowMetrics:

    def __init__(self, registry: CollectorRegistry):
        self._decisions_total = Counter(
            name="pico_llm_d_overflow_decisions_total",
            documentation="Total number of overflow policy decisions",
            labelnames=["action", "reason", "local_status"],
            registry=registry,
        )

    def record_decision(
            self,
            decision: OverflowDecision,
            local_status: int,
    ):
        self._decisions_total.labels(
            action=decision.action,
            reason=decision.reason,
            local_status=local_status,
        ).inc()
