import time

import pytest
from prometheus_client import CollectorRegistry

from pico_llm_d.config import DeploymentMode
from pico_llm_d.data_layer.inflight_request_tracker import (
    InflightRequestTracker,
)
from pico_llm_d.data_layer.prefix_cache.index import KVBlockIndex
from pico_llm_d.data_layer.prefix_cache.prefix_matcher import PrefixMatcher
from pico_llm_d.data_layer.worker import Worker, WorkerRole
from pico_llm_d.data_layer.worker_registry import WorkerRegistry
from pico_llm_d.data_layer.worker_snapshot import WorkerSnapshot
from pico_llm_d.data_layer.worker_snapshot_store import (
    WorkerSnapshotStore,
)
from pico_llm_d.observability.scheduler_metrics import SchedulerMetrics
from pico_llm_d.request_handler.exceptions import (
    NoAvailableWorkerError,
)
from pico_llm_d.scheduler.filters import EligibilityFilter
from pico_llm_d.scheduler.picker import MaxScorePicker
from pico_llm_d.scheduler.scheduler import Scheduler
from pico_llm_d.scheduler.scorers import (
    KVCacheScorer,
    LoadScorer,
    PrefixCacheScorer,
    WeightedScorer,
)


@pytest.fixture
def metrics_registry():
    return CollectorRegistry()


@pytest.fixture
def setup_scheduler(metrics_registry):
    registry = WorkerRegistry()
    snapshot_store = WorkerSnapshotStore()
    tracker = InflightRequestTracker()
    kv_block_index = KVBlockIndex()
    prefix_matcher = PrefixMatcher(index=kv_block_index)

    scheduler = Scheduler(
        worker_registry=registry,
        snapshot_store=snapshot_store,
        inflight_tracker=tracker,
        eligibility_filter=EligibilityFilter(
            max_snapshot_age_seconds=3.0,
            max_kv_cache_usage=0.9,
            max_inflight_requests=2,
        ),
        prefix_matcher=prefix_matcher,
        scorer=LoadScorer(),
        picker=MaxScorePicker(),
        metrics=SchedulerMetrics(metrics_registry)
    )

    return scheduler, registry, snapshot_store, tracker


def add_worker(
        registry,
        snapshot_store,
        worker_id,
        running=0,
        waiting=0,
        kv_usage=0.1,
        role=WorkerRole.COLOCATED,
):
    worker = Worker(
        id=worker_id,
        base_url=f"http://{worker_id}:8000",
        role=role,
    )

    registry.register(worker)

    snapshot_store.update(
        WorkerSnapshot(
            worker_id=worker_id,
            running_requests=running,
            waiting_requests=waiting,
            kv_cache_usage=kv_usage,
            observed_at=time.monotonic(),
        )
    )

    return worker


def assert_scheduling_failure(
        metrics_registry,
        reason,
        phase,
):
    assert metrics_registry.get_sample_value(
        "pico_llm_d_scheduling_outcomes_total",
        {
            "outcome": "failure",
            "reason": reason,
            "phase": phase,
        },
    ) == 1


def test_select_least_loaded_worker(setup_scheduler):
    scheduler, registry, store, tracker = setup_scheduler

    add_worker(registry, store, "worker-1", running=5)
    add_worker(registry, store, "worker-2", running=1)

    result = scheduler.schedule("request-1")

    assert result.target_worker.id == "worker-2"
    assert result.prefill_worker is None
    assert not result.is_disaggregated


def test_schedule_reserves_inflight(setup_scheduler):
    scheduler, registry, store, tracker = setup_scheduler

    add_worker(registry, store, "worker-1")

    scheduler.schedule("request-1")

    assert tracker.get_count("worker-1") == 1
    assert tracker.get_total_count() == 1


def test_reservation_prevents_capacity_overflow(
        setup_scheduler,
):
    scheduler, registry, store, tracker = setup_scheduler

    add_worker(registry, store, "worker-1")
    add_worker(registry, store, "worker-2")

    tracker.register("existing-1", "worker-1")
    tracker.register("existing-2", "worker-2")
    tracker.register("existing-3", "worker-2")

    result = scheduler.schedule("request-1")

    assert result.target_worker.id == "worker-1"
    assert tracker.get_count("worker-1") == 2

    with pytest.raises(NoAvailableWorkerError):
        scheduler.schedule("request-2")

    assert tracker.get_total_count() == 4


def test_release_restores_capacity(setup_scheduler):
    scheduler, registry, store, tracker = setup_scheduler

    add_worker(registry, store, "worker-1")

    scheduler.schedule("request-1")
    scheduler.schedule("request-2")

    with pytest.raises(NoAvailableWorkerError):
        scheduler.schedule("request-3")

    tracker.release("request-1")

    result = scheduler.schedule("request-3")

    assert result.target_worker.id == "worker-1"
    assert tracker.get_count("worker-1") == 2


def test_no_available_worker(setup_scheduler, metrics_registry):
    scheduler, registry, store, tracker = setup_scheduler

    add_worker(
        registry,
        store,
        "worker-1",
    )
    store.remove("worker-1")

    add_worker(
        registry,
        store,
        "worker-2",
        kv_usage=0.95,
    )

    with pytest.raises(NoAvailableWorkerError):
        scheduler.schedule("request-1")

    assert tracker.get_total_count() == 0

    assert_scheduling_failure(
        metrics_registry,
        reason="all_filtered",
        phase="select_colocated",
    )


def test_only_colocated_workers_are_selected(
        setup_scheduler,
):
    scheduler, registry, store, tracker = setup_scheduler

    add_worker(
        registry,
        store,
        "prefill-1",
        role=WorkerRole.PREFILL,
    )

    add_worker(
        registry,
        store,
        "decode-1",
        role=WorkerRole.DECODE,
    )

    add_worker(
        registry,
        store,
        "colocated-1",
        running=5,
    )

    result = scheduler.schedule("request-1")

    assert result.target_worker.id == "colocated-1"
    assert tracker.get_count("prefill-1") == 0
    assert tracker.get_count("decode-1") == 0
    assert tracker.get_count("colocated-1") == 1


def test_duplicate_request_registration(setup_scheduler, metrics_registry):
    scheduler, registry, store, tracker = setup_scheduler

    add_worker(registry, store, "worker-1")

    scheduler.schedule("request-1")

    with pytest.raises(NoAvailableWorkerError, match="reservation_failed"):
        scheduler.schedule("request-1")

    assert tracker.get_count("worker-1") == 1
    assert tracker.get_total_count() == 1

    assert_scheduling_failure(
        metrics_registry,
        reason="reservation_failed",
        phase="reserve_single",
    )


@pytest.fixture
def setup_pd_scheduler(metrics_registry):
    registry = WorkerRegistry()
    snapshot_store = WorkerSnapshotStore()
    tracker = InflightRequestTracker()
    kv_block_index = KVBlockIndex()

    scheduler = Scheduler(
        worker_registry=registry,
        snapshot_store=snapshot_store,
        inflight_tracker=tracker,
        eligibility_filter=EligibilityFilter(
            max_snapshot_age_seconds=3.0,
            max_kv_cache_usage=0.9,
            max_inflight_requests=2,
        ),
        prefix_matcher=PrefixMatcher(index=kv_block_index),
        scorer=WeightedScorer([
            (LoadScorer(), 1.0),
            (KVCacheScorer(), 1.0),
            (PrefixCacheScorer(), 2.0),
        ]),
        picker=MaxScorePicker(),
        metrics=SchedulerMetrics(metrics_registry),
        deployment_mode=DeploymentMode.DISAGGREGATED,
        decode_scorer=WeightedScorer([
            (LoadScorer(), 1.0),
            (KVCacheScorer(), 1.0),
        ]),
    )

    return scheduler, registry, snapshot_store, tracker, kv_block_index


def test_schedule_pd_pair(setup_pd_scheduler):
    scheduler, registry, store, tracker, _ = setup_pd_scheduler

    add_worker(
        registry, store, "p1",
        role=WorkerRole.PREFILL,
    )

    add_worker(
        registry, store, "d1",
        running=3,
        role=WorkerRole.DECODE,
    )

    add_worker(
        registry, store, "d2",
        running=0,
        role=WorkerRole.DECODE,
    )

    result = scheduler.schedule("request-1")

    assert result.is_disaggregated
    assert result.prefill_worker.id == "p1"
    assert result.target_worker.id == "d2"

    assert tracker.get_count("p1") == 1
    assert tracker.get_count("d1") == 0
    assert tracker.get_count("d2") == 1
    assert tracker.get_total_count() == 1

    scheduler.release("request-1")

    assert tracker.get_count("p1") == 0
    assert tracker.get_count("d2") == 0
    assert tracker.get_total_count() == 0


def test_prefix_locality_applies_to_prefill_not_decode(setup_pd_scheduler):
    scheduler, registry, store, _, index = setup_pd_scheduler
    for role, worker_ids in [(WorkerRole.PREFILL, ("p1", "p2")), (WorkerRole.DECODE, ("d1", "d2"))]:
        for worker_id in worker_ids:
            add_worker(registry, store, worker_id, running=int(worker_id == "d2"), role=role)
    for worker_id in ("p1", "d2"):
        index.add(worker_id, (7,), ("prefix",))

    result = scheduler.schedule("pd-request", request_keys=("prefix",))
    assert result.prefill_worker.id == "p1"
    assert result.target_worker.id == "d1"


def test_schedule_pd_prefill_unavailable(setup_pd_scheduler, metrics_registry):
    scheduler, registry, store, tracker, _ = setup_pd_scheduler

    add_worker(
        registry, store, "p1",
        kv_usage=0.95,
        role=WorkerRole.PREFILL,
    )

    add_worker(
        registry, store, "d1",
        role=WorkerRole.DECODE,
    )

    with pytest.raises(NoAvailableWorkerError, match="all_filtered"):
        scheduler.schedule("request-1")

    assert tracker.get_count("p1") == 0
    assert tracker.get_count("d1") == 0
    assert tracker.get_total_count() == 0

    assert_scheduling_failure(
        metrics_registry,
        reason="all_filtered",
        phase="select_prefill",
    )


def test_schedule_pd_decode_unavailable(
        setup_pd_scheduler,
        metrics_registry,
):
    scheduler, registry, store, tracker, _ = setup_pd_scheduler

    add_worker(
        registry, store, "p1",
        role=WorkerRole.PREFILL,
    )

    add_worker(
        registry, store, "d1",
        kv_usage=0.95,
        role=WorkerRole.DECODE,
    )

    with pytest.raises(NoAvailableWorkerError, match="all_filtered"):
        scheduler.schedule("request-1")

    assert tracker.get_total_count() == 0

    assert_scheduling_failure(
        metrics_registry,
        reason="all_filtered",
        phase="select_decode",
    )


def test_schedule_pd_duplicate_reservation(
        setup_pd_scheduler,
        metrics_registry,
):
    scheduler, registry, store, tracker, _ = setup_pd_scheduler

    add_worker(
        registry, store, "p1",
        role=WorkerRole.PREFILL,
    )

    add_worker(
        registry, store, "d1",
        role=WorkerRole.DECODE,
    )

    scheduler.schedule("request-1")

    with pytest.raises(
            NoAvailableWorkerError,
            match="reservation_failed",
    ):
        scheduler.schedule("request-1")

    assert tracker.get_count("p1") == 1
    assert tracker.get_count("d1") == 1
    assert tracker.get_total_count() == 1

    assert_scheduling_failure(
        metrics_registry,
        reason="reservation_failed",
        phase="reserve_pair",
    )

    for role, worker_id in (
            ("prefill", "p1"),
            ("decode", "d1"),
    ):
        assert metrics_registry.get_sample_value(
            "pico_llm_d_scheduler_worker_selections_total",
            {
                "worker_id": worker_id,
                "role": role,
            },
        ) == 1
