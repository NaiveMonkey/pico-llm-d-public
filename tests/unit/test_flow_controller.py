import asyncio

import pytest

from pico_llm_d.flow_control.controller import FlowController
from pico_llm_d.flow_control.entry import QueueOutcome
from pico_llm_d.flow_control.exceptions import QueueFullError, QueueTimeoutError
from pico_llm_d.flow_control.policies.fairness import FairnessPolicy
from pico_llm_d.flow_control.policies.priority import PriorityPolicy
from pico_llm_d.flow_control.processor import Processor
from pico_llm_d.flow_control.queue import RequestQueue
from pico_llm_d.flow_control.saturation_detector import SaturationDetector
from pico_llm_d.observability.metrics import GatewayMetrics


@pytest.fixture
def flow_control_factory():
    def create(queue_timeout_seconds=None):
        queue = RequestQueue()
        detector = SaturationDetector(max_concurrency=1)

        processor = Processor(
            queue=queue,
            saturation_detector=detector,
            priority_policy=PriorityPolicy(),
            fairness_policy=FairnessPolicy(),
        )

        controller = FlowController(
            processor=processor,
            max_queue_size=2,
            metrics=GatewayMetrics().flow_control,
            queue_timeout_seconds=queue_timeout_seconds,
        )

        return controller, queue, detector

    return create


@pytest.fixture
def flow_control(flow_control_factory):
    return flow_control_factory()


async def enqueue(controller, request_id, results):
    await controller.enqueue_and_wait(
        request_id=request_id,
        tenant_id="tenant-a",
        priority=0,
        on_queue_exit=lambda outcome, duration: results.update(
            {request_id: (outcome, duration)}
        ),
    )


def assert_queue_result(results, request_id, expected_outcome):
    duration, outcome = results[request_id]

    assert outcome == expected_outcome
    assert duration is not None
    assert duration >= 0


@pytest.mark.asyncio
async def test_capacity_limited_dispatch(flow_control):
    controller, queue, detector = flow_control
    results = {}

    await enqueue(controller, "req-1", results)

    assert detector.is_saturated()
    assert queue.is_empty()
    assert_queue_result(results, "req-1", QueueOutcome.RELEASED)

    task = asyncio.create_task(
        enqueue(controller, "req-2", results)
    )
    await asyncio.sleep(0)

    assert not task.done()
    assert detector.is_saturated()
    assert queue.size() == 1
    assert "req-2" not in results

    controller.release_dispatch("req-1")
    await asyncio.wait_for(task, timeout=1)

    assert task.done()
    assert detector.is_saturated()
    assert queue.is_empty()
    assert_queue_result(results, "req-2", QueueOutcome.RELEASED)

    controller.release_dispatch("req-2")

    assert not detector.is_saturated()
    assert queue.is_empty()


@pytest.mark.asyncio
async def test_queue_full_rejection(flow_control):
    controller, queue, detector = flow_control
    results = {}

    await enqueue(controller, "req-1", results)

    task2 = asyncio.create_task(
        enqueue(controller, "req-2", results)
    )
    task3 = asyncio.create_task(
        enqueue(controller, "req-3", results)
    )
    await asyncio.sleep(0)

    assert detector.is_saturated()
    assert queue.size() == 2
    assert not task2.done()
    assert not task3.done()

    with pytest.raises(QueueFullError):
        await enqueue(controller, "req-4", results)

    assert detector.is_saturated()
    assert queue.size() == 2
    assert "req-4" not in results

    task2.cancel()
    task3.cancel()

    await asyncio.gather(
        task2,
        task3,
        return_exceptions=True,
    )

    assert_queue_result(results, "req-2", QueueOutcome.CANCELED)
    assert_queue_result(results, "req-3", QueueOutcome.CANCELED)

    controller.release_dispatch("req-1")

    assert not detector.is_saturated()
    assert queue.is_empty()


@pytest.mark.asyncio
async def test_queue_timeout(flow_control_factory):
    controller, queue, detector = flow_control_factory(
        queue_timeout_seconds=0.1,
    )
    results = {}

    await enqueue(controller, "req-1", results)

    with pytest.raises(QueueTimeoutError):
        await enqueue(controller, "req-2", results)

    assert queue.is_empty()
    assert detector.is_saturated()
    assert_queue_result(results, "req-2", QueueOutcome.TIMED_OUT)

    controller.release_dispatch("req-1")

    assert not detector.is_saturated()
    assert queue.is_empty()


@pytest.mark.asyncio
async def test_cancellation_while_queued(flow_control):
    controller, queue, detector = flow_control
    results = {}

    await enqueue(controller, "req-1", results)

    task = asyncio.create_task(
        enqueue(controller, "req-2", results)
    )
    await asyncio.sleep(0)

    assert detector.is_saturated()
    assert queue.size() == 1
    assert not task.done()

    task.cancel()

    with pytest.raises(asyncio.CancelledError):
        await task

    assert task.cancelled()
    assert queue.is_empty()
    assert detector.is_saturated()
    assert_queue_result(results, "req-2", QueueOutcome.CANCELED)

    controller.release_dispatch("req-1")

    assert not detector.is_saturated()
    assert queue.is_empty()


@pytest.mark.asyncio
async def test_cancellation_after_release(flow_control):
    controller, queue, detector = flow_control
    results = {}

    await enqueue(controller, "req-1", results)

    task = asyncio.create_task(
        enqueue(controller, "req-2", results)
    )
    await asyncio.sleep(0)

    assert detector.is_saturated()
    assert queue.size() == 1
    assert not task.done()

    controller.release_dispatch("req-1")

    assert not task.done()
    assert queue.is_empty()
    assert detector.is_saturated()
    assert "req-2" not in results

    task.cancel()

    with pytest.raises(asyncio.CancelledError):
        await task

    assert task.cancelled()
    assert queue.is_empty()
    assert not detector.is_saturated()

    # Queue release already succeeded.
    assert_queue_result(results, "req-2", QueueOutcome.RELEASED)
