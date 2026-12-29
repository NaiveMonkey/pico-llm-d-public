from pico_llm_d.data_layer.inflight_request_tracker import (
    InflightRequestTracker,
)
from pico_llm_d.data_layer.worker import WorkerRole


def test_register_requests():
    tracker = InflightRequestTracker()

    assert tracker.register("req-1", "worker-1") is True
    assert tracker.register("req-2", "worker-1") is True
    assert tracker.register("req-3", "worker-2") is True

    assert tracker.get_count("worker-1") == 2
    assert tracker.get_count("worker-2") == 1
    assert tracker.get_count("worker-3") == 0
    assert tracker.get_total_count() == 3


def test_duplicate_registration():
    tracker = InflightRequestTracker()

    assert tracker.register("req-1", "worker-1") is True

    assert tracker.register("req-1", "worker-1") is False
    assert tracker.register("req-1", "worker-2") is False

    assert tracker.get_count("worker-1") == 1
    assert tracker.get_count("worker-2") == 0
    assert tracker.get_total_count() == 1


def test_release_requests():
    tracker = InflightRequestTracker()

    tracker.register("req-1", "worker-1")
    tracker.register("req-2", "worker-1")
    tracker.register("req-3", "worker-2")

    tracker.release("req-1")

    assert tracker.get_count("worker-1") == 1
    assert tracker.get_total_count() == 2

    tracker.release("req-1")
    tracker.release("unknown-request")

    assert tracker.get_count("worker-1") == 1
    assert tracker.get_total_count() == 2

    tracker.release("req-2")
    tracker.release("req-3")

    assert tracker.get_count("worker-1") == 0
    assert tracker.get_count("worker-2") == 0
    assert tracker.get_total_count() == 0


def test_reserve_pd_workers():
    tracker = InflightRequestTracker()
    targets = {
        WorkerRole.PREFILL: "p1",
        WorkerRole.DECODE: "d1",
    }

    assert tracker.try_reserve("r1", targets, 2)

    assert tracker.get_count("p1") == 1
    assert tracker.get_count("d1") == 1
    assert tracker.get_total_count() == 1

    # Prevent duplicate reservations.
    assert not tracker.try_reserve("r1", targets, 2)
    assert tracker.get_count("p1") == 1
    assert tracker.get_count("d1") == 1


def test_reservation_failure_is_atomic():
    tracker = InflightRequestTracker()

    tracker.try_reserve(
        "r1",
        {
            WorkerRole.PREFILL: "p2",
            WorkerRole.DECODE: "d1",
        },
        1,
    )

    # The decode worker d1 is already saturated.
    assert not tracker.try_reserve(
        "r2",
        {
            WorkerRole.PREFILL: "p1",
            WorkerRole.DECODE: "d1",
        },
        1,
    )

    # The prefill worker p1 must not be reserved either.
    assert tracker.get_count("p1") == 0
    assert tracker.get_count("d1") == 1
    assert tracker.get_total_count() == 1


def test_partial_and_full_release():
    tracker = InflightRequestTracker()

    tracker.try_reserve(
        "r1",
        {
            WorkerRole.PREFILL: "p1",
            WorkerRole.DECODE: "d1",
        },
        2,
    )

    tracker.release_leg("r1", WorkerRole.PREFILL)

    assert tracker.get_count("p1") == 0
    assert tracker.get_count("d1") == 1
    assert tracker.get_total_count() == 1

    tracker.release("r1")

    assert tracker.get_count("d1") == 0
    assert tracker.get_total_count() == 0

    # Repeated release must be safe.
    tracker.release("r1")
    tracker.release_leg("r1", WorkerRole.PREFILL)

    assert tracker.get_total_count() == 0
