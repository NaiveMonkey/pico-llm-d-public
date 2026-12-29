import logging

from pico_llm_d.observability.request_metrics import RequestMetrics
from pico_llm_d.request_handler.context import (
    RequestContext,
    RequestStatus,
)

logger = logging.getLogger(__name__)


class RequestLifecycle:

    def __init__(self, metrics: RequestMetrics):
        self._metrics = metrics

    def start(self, priority: int = 0) -> RequestContext:
        context = RequestContext(priority=priority)
        self._metrics.record_started()
        return context

    def mark_queued(self, context: RequestContext):
        context.transition_to(RequestStatus.QUEUED)

    def mark_dispatched(
            self,
            context: RequestContext,
            worker_id: str,
    ):
        if context.is_terminal:
            return

        context.transition_to(RequestStatus.DISPATCHED)
        context.worker_id = worker_id

    def mark_first_chunk(self, context: RequestContext):
        if context.status != RequestStatus.DISPATCHED:
            return

        context.transition_to(RequestStatus.STREAMING)

        latency = context.first_chunk_latency_seconds

        if latency is not None:
            self._metrics.record_first_chunk_latency(latency)

    def finish(
            self,
            context: RequestContext,
            status: RequestStatus,
            reason: str | None = None,
    ):
        if not status.is_terminal:
            raise ValueError(f"Not a terminal status: {status}")

        # Record completion only once.
        if context.finish_recorded:
            return

        context.transition_to(status)
        context.finish_recorded = True

        self._metrics.record_finished(
            status=context.status.value,
            reason=reason,
            duration=context.total_latency_seconds,
            stream_duration=context.stream_duration_seconds,
            dispatch_duration=context.dispatch_duration_seconds,
        )

        # Log the terminal outcome.
        def to_ms(seconds: float | None) -> str:
            if seconds is None:
                return "N/A"
            return f"{seconds * 1000:.3f}"

        logger.info(
            "request_finished request_id=%s worker=%s status=%s "
            "reason=%s queue_outcome=%s queue_wait_ms=%s "
            "first_chunk_ms=%s stream_duration_ms=%s total_latency_ms=%s priority=%s",
            context.request_id,
            context.worker_id,
            context.status.value,
            reason,
            context.queue_outcome.value
            if context.queue_outcome is not None else None,
            to_ms(context.queue_wait_seconds),
            to_ms(context.first_chunk_latency_seconds),
            to_ms(context.stream_duration_seconds),
            to_ms(context.total_latency_seconds),
            context.priority,
        )
