import pytest

from pico_llm_d.data_layer.prefix_cache.match_info import (
    PrefixCacheMatchInfo,
)
from pico_llm_d.data_layer.worker import Worker
from pico_llm_d.scheduler.candidate import SchedulingCandidate
from pico_llm_d.scheduler.scorers import PrefixCacheScorer


def make_candidate(
        worker_id: str,
        matched_blocks: int,
        total_blocks: int,
) -> SchedulingCandidate:
    return SchedulingCandidate(
        worker=Worker(
            id=worker_id,
            base_url="http://localhost:8000",
        ),
        snapshot=None,
        inflight_count=0,
        prefix_match_info=PrefixCacheMatchInfo(
            matched_blocks=matched_blocks,
            total_blocks=total_blocks,
            block_size=16,
        ),
    )


@pytest.mark.parametrize(
    ("matched_blocks", "total_blocks", "expected"),
    [
        (22, 22, 1.0),
        (11, 22, 0.5),
        (0, 22, 0.0),
        (0, 0, 0.0),
        (21, 22, 21 / 22),
    ],
)
def test_prefix_match_score(
        matched_blocks,
        total_blocks,
        expected,
):
    scorer = PrefixCacheScorer()
    candidate = make_candidate(
        "worker-1", matched_blocks, total_blocks
    )

    assert scorer.score([candidate]) == {
        "worker-1": pytest.approx(expected),
    }


def test_missing_prefix_match_info():
    scorer = PrefixCacheScorer()
    candidate = SchedulingCandidate(
        worker=Worker(
            id="worker-1",
            base_url="http://localhost:8000",
        ),
        snapshot=None,
        inflight_count=0,
    )

    assert scorer.score([candidate]) == {
        "worker-1": 0.0,
    }


def test_multiple_candidates():
    scorer = PrefixCacheScorer()

    candidates = [
        make_candidate("worker-1", 22, 22),
        make_candidate("worker-2", 11, 22),
        make_candidate("worker-3", 0, 22),
    ]

    assert scorer.score(candidates) == {
        "worker-1": 1.0,
        "worker-2": 0.5,
        "worker-3": 0.0,
    }


def test_scores_are_not_relative_to_candidates():
    scorer = PrefixCacheScorer()

    candidates = [
        make_candidate("worker-1", 5, 10),
        make_candidate("worker-2", 2, 10),
    ]

    assert scorer.score(candidates) == {
        "worker-1": 0.5,
        "worker-2": 0.2,
    }


def test_empty_candidates():
    assert PrefixCacheScorer().score([]) == {}
