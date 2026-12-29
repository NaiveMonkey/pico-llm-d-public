import pytest

from pico_llm_d.flow_control.entry import QueueEntry, QueueOutcome
from pico_llm_d.flow_control.queue import RequestQueue


@pytest.mark.asyncio
async def test_fifo_order():
    queue = RequestQueue()

    entry1 = QueueEntry.create("req-1", "tenant-a")
    entry2 = QueueEntry.create("req-2", "tenant-a")

    queue.enqueue(entry1)
    queue.enqueue(entry2)

    assert queue.size() == 2
    assert queue.peek(entry1.flow_key) is entry1
    assert queue.size() == 2

    # Check enqueue time.
    for entry in (entry1, entry2):
        assert entry.enqueued_at is not None
        assert entry.created_at <= entry.enqueued_at
        assert entry.removed_at is None
        assert entry.outcome is None
        assert entry.queue_wait_seconds is None

    assert queue.pop(entry1.flow_key, QueueOutcome.RELEASED) is entry1
    assert queue.pop(entry2.flow_key, QueueOutcome.RELEASED) is entry2
    assert queue.is_empty()

    # Check the lifecycle after release.
    for entry in (entry1, entry2):
        assert entry.enqueued_at is not None
        assert entry.removed_at is not None
        assert entry.enqueued_at <= entry.removed_at
        assert entry.outcome == QueueOutcome.RELEASED
        assert entry.queue_wait_seconds is not None
        assert entry.queue_wait_seconds >= 0.0


@pytest.mark.asyncio
async def test_remove_request():
    queue = RequestQueue()

    entry1 = QueueEntry.create("req-1", "tenant-a")
    entry2 = QueueEntry.create("req-2", "tenant-a")
    entry3 = QueueEntry.create("req-3", "tenant-a")

    queue.enqueue(entry1)
    queue.enqueue(entry2)
    queue.enqueue(entry3)

    assert queue.size() == 3

    assert queue.remove(
        entry2.request_id, QueueOutcome.CANCELED
    ) is entry2
    assert queue.size() == 2

    # Check the entry removed by cancellation.
    assert entry2.outcome == QueueOutcome.CANCELED
    assert entry2.removed_at is not None
    assert entry2.queue_wait_seconds is not None
    assert entry2.queue_wait_seconds >= 0

    # Repeated removal must preserve lifecycle state.
    removed_at = entry2.removed_at

    assert queue.remove(
        entry2.request_id, QueueOutcome.TIMED_OUT
    ) is None

    assert entry2.outcome == QueueOutcome.CANCELED
    assert entry2.removed_at == removed_at
    assert queue.size() == 2

    assert queue.pop(entry1.flow_key, QueueOutcome.RELEASED) is entry1
    assert queue.pop(entry3.flow_key, QueueOutcome.RELEASED) is entry3
    assert queue.is_empty()


@pytest.mark.asyncio
async def test_empty_flow_cleanup():
    queue = RequestQueue()

    entry1 = QueueEntry.create("req-1", "tenant-a")
    entry2 = QueueEntry.create("req-2", "tenant-b")

    queue.enqueue(entry1)
    queue.enqueue(entry2)

    assert queue.size() == 2

    queue.pop(entry1.flow_key, QueueOutcome.RELEASED)

    assert entry1.flow_key not in queue.get_flow_keys()
    assert entry2.flow_key in queue.get_flow_keys()

    queue.remove(entry2.request_id, QueueOutcome.CANCELED)
    assert queue.is_empty()
