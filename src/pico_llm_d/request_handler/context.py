import time
from dataclasses import dataclass, field
from enum import StrEnum
from typing import ClassVar
from uuid import uuid4

from pico_llm_d.flow_control.entry import QueueOutcome


class RequestStatus(StrEnum):
    RECEIVED = "received"
    QUEUED = "queued"
    DISPATCHED = "dispatched"
    STREAMING = "streaming"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELED = "canceled"
    TIMED_OUT = "timed_out"

    @property
    def is_terminal(self) -> bool:
        return self in (
            RequestStatus.COMPLETED,
            RequestStatus.FAILED,
            RequestStatus.CANCELED,
            RequestStatus.TIMED_OUT
        )


@dataclass
class RequestContext:  # Tracks the entire request lifecycle.
    request_id: str = field(default_factory=lambda: str(uuid4()))
    status: RequestStatus = RequestStatus.RECEIVED
    received_at: float = field(default_factory=time.monotonic)  # Entry into the handler.
    dispatched_at: float | None = None  # Immediately before sending to the upstream worker.
    first_chunk_at: float | None = None  # First upstream stream chunk, not necessarily the first token.
    finished_at: float | None = None  # Logical completion, before connection cleanup and reservation release.
    worker_id: str | None = None
    dispatch_reserved: bool = False
    finish_recorded: bool = False
    queue_wait_seconds: float | None = None
    queue_outcome: QueueOutcome | None = None
    priority: int = 0

    _TRANSITION_RULES: ClassVar[dict[RequestStatus, set[RequestStatus]]] = {
        RequestStatus.RECEIVED: {
            RequestStatus.QUEUED,
            RequestStatus.DISPATCHED,
            RequestStatus.FAILED,
            RequestStatus.CANCELED,
            RequestStatus.TIMED_OUT
        },
        RequestStatus.QUEUED: {
            RequestStatus.DISPATCHED,
            RequestStatus.FAILED,
            RequestStatus.CANCELED,
            RequestStatus.TIMED_OUT
        },
        RequestStatus.DISPATCHED: {
            RequestStatus.STREAMING,
            RequestStatus.COMPLETED,
            RequestStatus.FAILED,
            RequestStatus.CANCELED,
            RequestStatus.TIMED_OUT
        },
        RequestStatus.STREAMING: {
            RequestStatus.COMPLETED,
            RequestStatus.FAILED,
            RequestStatus.CANCELED,
            RequestStatus.TIMED_OUT
        }
    }

    @property
    def first_chunk_latency_seconds(self) -> float | None:
        if self.dispatched_at is None or self.first_chunk_at is None:
            return None
        return self.first_chunk_at - self.dispatched_at

    @property
    def stream_duration_seconds(self) -> float | None:
        if self.first_chunk_at is None or self.finished_at is None:
            return None
        return self.finished_at - self.first_chunk_at

    @property
    def total_latency_seconds(self) -> float | None:
        if self.finished_at is None:
            return None
        return self.finished_at - self.received_at

    @property
    def dispatch_duration_seconds(self) -> float | None:
        if self.dispatched_at is None or self.finished_at is None:
            return None

        return self.finished_at - self.dispatched_at

    @property
    def is_terminal(self) -> bool:
        return self.status.is_terminal

    def transition_to(self, new_status: RequestStatus):
        if self.is_terminal:
            return

        if new_status not in self._TRANSITION_RULES[self.status]:
            raise ValueError(f"Not allowed transitions: {new_status}")

        self.status = new_status
        now = time.monotonic()

        if self.status == RequestStatus.DISPATCHED:
            self.dispatched_at = now
        elif self.status == RequestStatus.STREAMING:
            self.first_chunk_at = now
        elif self.is_terminal:
            self.finished_at = now

    def update_queue_lifecycle(self, duration: float | None, outcome: QueueOutcome | None):
        self.queue_wait_seconds = duration
        self.queue_outcome = outcome
