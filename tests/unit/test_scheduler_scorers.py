import time

import pytest

from pico_llm_d.data_layer.worker import Worker
from pico_llm_d.data_layer.worker_snapshot import WorkerSnapshot
from pico_llm_d.scheduler.candidate import SchedulingCandidate
from pico_llm_d.scheduler.scorers import KVCacheScorer, LoadScorer, WeightedScorer


def make_candidate(
        worker_id: str,
        *,
        running: int = 0,
        waiting: int = 0,
        inflight: int = 0,
        kv_usage: float = 0.0,
) -> SchedulingCandidate:
    return SchedulingCandidate(
        worker=Worker(
            id=worker_id,
            base_url="http://localhost:8001",
        ),
        snapshot=WorkerSnapshot(
            worker_id=worker_id,
            running_requests=running,
            waiting_requests=waiting,
            kv_cache_usage=kv_usage,
            observed_at=time.monotonic(),
        ),
        inflight_count=inflight,
    )


def test_load_scorer_normalization():
    candidates = [
        make_candidate("w1", running=1, inflight=2),
        make_candidate("w2", running=3, waiting=1),
        make_candidate("w3", running=2, inflight=6),
    ]

    scores = LoadScorer().score(candidates)

    assert scores == {
        "w1": 1.0,  # (6-2) / (6-2)
        "w2": 0.5,  # (6-4) / (6-2)
        "w3": 0.0,  # (6-6) / (6-2)
    }


def test_load_scorer_equal_load():
    candidates = [
        make_candidate("w1", running=2),
        make_candidate("w2", inflight=2),
    ]

    assert LoadScorer().score(candidates) == {
        "w1": 1.0,
        "w2": 1.0,
    }


def test_kv_cache_scorer():
    candidates = [
        make_candidate("w1", kv_usage=0.2),
        make_candidate("w2", kv_usage=0.8),
    ]

    assert KVCacheScorer().score(candidates) == pytest.approx({
        "w1": 0.8,
        "w2": 0.2,
    })


def test_weighted_scorer():
    candidates = [
        make_candidate("w1", inflight=2, kv_usage=0.7),
        make_candidate("w2", inflight=4, kv_usage=0.2),
        make_candidate("w3", inflight=6, kv_usage=0.4),
    ]

    scorer = WeightedScorer([
        (LoadScorer(), 2.0),
        (KVCacheScorer(), 1.0),
    ])

    assert scorer.score(candidates) == pytest.approx({
        "w1": 2.3,  # 1.0, 0.3 => 1.0 * 2 + 0.3
        "w2": 1.8,  # 0.5, 0.8 => 0.5 * 2 + 0.8
        "w3": 0.6,  # 0.0, 0.6 => 0.0 * 2 + 0.6
    })


def test_weighted_scorer_clamping():
    class FakeScorer:
        def score(self, candidates):
            return {
                "w1": 1.5,
                "w2": -0.5,
            }

    candidates = [
        make_candidate("w1"),
        make_candidate("w2"),
    ]

    scorer = WeightedScorer([
        (FakeScorer(), 2.0),
    ])

    assert scorer.score(candidates) == {
        "w1": 2.0,  # 1.5 -> 1.0 * 2 = 2.0
        "w2": 0.0,  # -0.5 -> 0.0 * 2 = 0.0
    }


@pytest.mark.parametrize(
    "weight",
    [-1.0, float("nan"), float("inf")],
)
def test_invalid_weight(weight):
    with pytest.raises(ValueError):
        WeightedScorer([
            (LoadScorer(), weight),
        ])


def test_empty_candidates():
    assert LoadScorer().score([]) == {}
    assert KVCacheScorer().score([]) == {}

    scorer = WeightedScorer([
        (LoadScorer(), 1.0),
        (KVCacheScorer(), 1.0),
    ])

    assert scorer.score([]) == {}
