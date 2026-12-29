# Enqueue, Wait, Cancellation
import asyncio
import time
from collections.abc import Callable

from pico_llm_d.flow_control.entry import QueueEntry, QueueOutcome
from pico_llm_d.flow_control.exceptions import QueueFullError, QueueTimeoutError
from pico_llm_d.flow_control.processor import Processor
from pico_llm_d.observability.flow_control_metrics import FlowControlMetrics


class FlowController:
    def __init__(
            self,
            processor: Processor,
            max_queue_size: int,
            metrics: FlowControlMetrics,
            queue_timeout_seconds: float = 10.0
    ):
        if max_queue_size <= 0:
            raise ValueError("max_queue_size must be positive")

        self._processor = processor
        self._max_queue_size = max_queue_size
        self._metrics = metrics
        self._queue_timeout_seconds = queue_timeout_seconds
        self._queue = processor.queue
        self._saturation_detector = processor.saturation_detector

    async def enqueue_and_wait(
            self,
            request_id: str,
            tenant_id: str,
            priority: int,
            on_queue_exit: Callable[[float | None, QueueOutcome | None], None] | None = None,
    ):
        if self._max_queue_size <= self._queue.size():
            raise QueueFullError()

        entry = QueueEntry.create(
            request_id=request_id,
            tenant_id=tenant_id,
            priority=priority,
            timeout_seconds=self._queue_timeout_seconds,
        )

        if entry.deadline is not None and entry.deadline <= time.monotonic():
            raise QueueTimeoutError()

        self._queue.enqueue(entry)
        self._processor.dispatch_cycle()

        try:
            if entry.deadline is None:
                await entry.release_future
            else:
                await asyncio.wait_for(
                    entry.release_future,
                    timeout=entry.deadline - time.monotonic(),
                )
        except TimeoutError as exc:
            self._cleanup(entry, QueueOutcome.TIMED_OUT)
            raise QueueTimeoutError() from exc
        except asyncio.CancelledError:
            self._cleanup(entry, QueueOutcome.CANCELED)
            raise
        finally:
            outcome = entry.outcome
            duration = entry.queue_wait_seconds

            if on_queue_exit is not None:
                on_queue_exit(duration, outcome)

            if outcome is not None and duration is not None:
                self._metrics.record_queue_wait(
                    outcome=outcome.value,
                    duration=duration,
                )

    def release_dispatch(self, request_id: str):
        self._saturation_detector.release_dispatch(request_id)
        self._processor.dispatch_cycle()

    def _cleanup(self, entry: QueueEntry, outcome: QueueOutcome):
        self._queue.remove(entry.request_id, outcome)

        if not entry.release_future.done():
            entry.release_future.cancel()

        self.release_dispatch(entry.request_id)
