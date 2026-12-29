import pytest

from pico_llm_d.flow_control.entry import QueueEntry, QueueOutcome
from pico_llm_d.flow_control.exceptions import QueueTimeoutError
from pico_llm_d.flow_control.policies.fairness import FairnessPolicy
from pico_llm_d.flow_control.policies.priority import PriorityPolicy
from pico_llm_d.flow_control.processor import Processor
from pico_llm_d.flow_control.queue import RequestQueue
from pico_llm_d.flow_control.saturation_detector import SaturationDetector


@pytest.fixture
def flow_control_processor():
    queue = RequestQueue()
    detector = SaturationDetector(max_concurrency=2)

    processor = Processor(
        queue=queue,
        saturation_detector=detector,
        priority_policy=PriorityPolicy(),
        fairness_policy=FairnessPolicy(),
    )
    return queue, detector, processor


@pytest.mark.asyncio
async def test_capacity_limited_dispatch(flow_control_processor):
    queue, detector, processor = flow_control_processor

    entry1 = QueueEntry.create("req-1", "tenant-a", priority=0)
    entry2 = QueueEntry.create("req-2", "tenant-a", priority=0)
    entry3 = QueueEntry.create("req-3", "tenant-a", priority=0)

    queue.enqueue(entry1)
    queue.enqueue(entry2)
    queue.enqueue(entry3)

    released_count = processor.dispatch_cycle()

    assert released_count == 2
    assert entry1.release_future.done()
    assert entry2.release_future.done()
    assert not entry3.release_future.done()
    assert queue.size() == 1
    assert detector.is_saturated()

    # Check the released entry.
    for entry in (entry1, entry2):
        assert entry.outcome == QueueOutcome.RELEASED
        assert entry.removed_at is not None
        assert entry.queue_wait_seconds is not None
        assert entry.queue_wait_seconds >= 0

    # Check the entry still waiting in the queue.
    assert entry3.enqueued_at is not None
    assert entry3.removed_at is None
    assert entry3.outcome is None
    assert entry3.queue_wait_seconds is None

    detector.release_dispatch("req-1")

    assert not detector.is_saturated()

    released_count = processor.dispatch_cycle()

    assert released_count == 1
    assert entry3.release_future.done()
    assert queue.is_empty()
    assert detector.is_saturated()

    assert entry3.outcome == QueueOutcome.RELEASED
    assert entry3.removed_at is not None
    assert entry3.queue_wait_seconds is not None
    assert entry3.queue_wait_seconds >= 0


@pytest.mark.asyncio
async def test_skip_cancelled_entry(flow_control_processor):
    queue, detector, processor = flow_control_processor

    entry1 = QueueEntry.create("req-1", "tenant-a", priority=0)
    entry2 = QueueEntry.create("req-2", "tenant-a", priority=0)
    entry3 = QueueEntry.create("req-3", "tenant-a", priority=0)

    queue.enqueue(entry1)
    queue.enqueue(entry2)
    queue.enqueue(entry3)

    entry1.release_future.cancel()

    released_count = processor.dispatch_cycle()

    assert released_count == 2
    assert entry1.release_future.cancelled()
    assert entry2.release_future.done()
    assert entry3.release_future.done()
    assert queue.is_empty()
    assert detector.is_saturated()

    # Check the cancelled entry's lifecycle.
    assert entry1.outcome == QueueOutcome.CANCELED
    assert entry1.removed_at is not None
    assert entry1.queue_wait_seconds is not None
    assert entry1.queue_wait_seconds >= 0

    assert entry2.outcome == QueueOutcome.RELEASED
    assert entry3.outcome == QueueOutcome.RELEASED


@pytest.mark.asyncio
async def test_skip_expired_entry(flow_control_processor):
    queue, detector, processor = flow_control_processor

    entry1 = QueueEntry.create(
        "req-1", "tenant-a", priority=0, timeout_seconds=0
    )
    entry2 = QueueEntry.create("req-2", "tenant-a", priority=0)
    entry3 = QueueEntry.create("req-3", "tenant-a", priority=0)

    queue.enqueue(entry1)
    queue.enqueue(entry2)
    queue.enqueue(entry3)

    released_count = processor.dispatch_cycle()

    assert released_count == 2

    with pytest.raises(QueueTimeoutError):
        await entry1.release_future

    assert entry2.release_future.done()
    assert entry3.release_future.done()
    assert queue.is_empty()
    assert detector.is_saturated()

    # Check the expired entry's lifecycle.
    assert entry1.outcome == QueueOutcome.TIMED_OUT
    assert entry1.removed_at is not None
    assert entry1.queue_wait_seconds is not None
    assert entry1.queue_wait_seconds >= 0

    assert entry2.outcome == QueueOutcome.RELEASED
    assert entry3.outcome == QueueOutcome.RELEASED
