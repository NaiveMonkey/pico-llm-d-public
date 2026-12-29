import time
from dataclasses import replace

import pytest

from pico_llm_d.data_layer.worker import Worker
from pico_llm_d.data_layer.worker_snapshot import WorkerSnapshot
from pico_llm_d.scheduler.candidate import SchedulingCandidate
from pico_llm_d.scheduler.filters import EligibilityFilter


@pytest.fixture
def eligibility_filter():
    return EligibilityFilter(
        max_snapshot_age_seconds=3.0,
        max_kv_cache_usage=0.9,
        max_inflight_requests=8
    )


def make_candidate(
        worker_id: str = "worker-1",
        *,
        age_seconds: float = 0.0,
        kv_cache_usage: float = 0.0,
        inflight_count: int = 0,
        missing_snapshot: bool = False,
) -> SchedulingCandidate:
    worker = Worker(
        id=worker_id,
        base_url="http://localhost:8001"
    )

    snapshot = None if missing_snapshot else WorkerSnapshot(
        worker_id=worker_id,
        running_requests=0,
        waiting_requests=0,
        kv_cache_usage=kv_cache_usage,
        observed_at=time.monotonic() - age_seconds
    )

    return SchedulingCandidate(
        worker=worker,
        snapshot=snapshot,
        inflight_count=inflight_count,
    )


@pytest.mark.parametrize(
    "overrides",
    [
        {"missing_snapshot": True},
        {"age_seconds": 4.0},
        {"kv_cache_usage": 0.9},
        {"inflight_count": 8},
    ],
    ids=[
        "missing_snapshot",
        "stale-snapshot",
        "kv-capacity-exhausted",
        "inflight-capacity-exhausted",
    ]
)
def text_exclude_ineligible_candidate(eligibility_filter, overrides):
    candidate = make_candidate(*overrides)
    assert eligibility_filter.filter([candidate]) == []


def test_filter_mixed_candidates(eligibility_filter):
    candidates = [
        make_candidate("worker-1"),
        replace(
            make_candidate("worker-2"),
            snapshot=None,
        ),
        make_candidate("worker-3", inflight_count=8),
        make_candidate("worker-4", kv_cache_usage=0.5),
    ]

    results = eligibility_filter.filter(candidates)

    assert results == [candidates[0], candidates[3]]
    assert len(candidates) == 4
