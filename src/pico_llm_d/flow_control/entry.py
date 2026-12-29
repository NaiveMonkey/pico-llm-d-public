# FlowKey, QueueEntry, Future
import asyncio
import time
from dataclasses import dataclass
from enum import StrEnum


@dataclass(frozen=True)
class FlowKey:
    priority: int
    tenant_id: str


class QueueOutcome(StrEnum):
    RELEASED = "released"
    TIMED_OUT = "timed_out"
    CANCELED = "canceled"


@dataclass
class QueueEntry:  # Tracks the lifecycle inside the queue.
    request_id: str
    tenant_id: str
    priority: int
    created_at: float
    deadline: float | None
    release_future: asyncio.Future[None]
    enqueued_at: float | None = None
    removed_at: float | None = None
    outcome: QueueOutcome | None = None

    @property
    def flow_key(self) -> FlowKey:
        return FlowKey(
            priority=self.priority,
            tenant_id=self.tenant_id,
        )

    @property
    def queue_wait_seconds(self) -> float | None:
        if self.enqueued_at is None or self.removed_at is None:
            return None
        return self.removed_at - self.enqueued_at

    @classmethod
    def create(
            cls,
            request_id: str,
            tenant_id: str,
            priority: int = 1,
            timeout_seconds: float | None = None,
    ) -> "QueueEntry":
        loop = asyncio.get_running_loop()
        now = time.monotonic()

        deadline = (
            now + timeout_seconds
            if timeout_seconds is not None
            else None
        )

        return cls(
            request_id=request_id,
            tenant_id=tenant_id,
            priority=priority,
            created_at=now,
            deadline=deadline,
            release_future=loop.create_future(),
        )

    def mark_enqueued(self):
        if self.enqueued_at is not None:
            raise ValueError("Queue entry already enqueued")
        self.enqueued_at = time.monotonic()

    def mark_removed(self, outcome: QueueOutcome):
        if self.enqueued_at is None:
            raise ValueError("Queue entry has not been enqueued")

        if self.removed_at is not None:
            raise ValueError("Queue entry already removed")

        self.removed_at = time.monotonic()
        self.outcome = outcome
