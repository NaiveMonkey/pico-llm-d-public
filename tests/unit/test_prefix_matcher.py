import pytest

from pico_llm_d.data_layer.prefix_cache.index import KVBlockIndex
from pico_llm_d.data_layer.prefix_cache.prefix_matcher import PrefixMatcher


@pytest.fixture
def index():
    return KVBlockIndex()


@pytest.fixture
def matcher(index):
    return PrefixMatcher(index)


def test_full_prefix_match(index, matcher):
    index.add(
        worker_id="worker-1",
        engine_keys=(100, 101, 102),
        request_keys=("a", "b", "c"),
    )

    result = matcher.match(
        ("a", "b", "c"),
        {"worker-1"},
    )

    assert result == {"worker-1": 3}


def test_partial_prefix_match(index, matcher):
    index.add(
        worker_id="worker-1",
        engine_keys=(100, 101),
        request_keys=("a", "b"),
    )

    result = matcher.match(
        ("a", "b", "c"),
        {"worker-1"},
    )

    assert result == {"worker-1": 2}


def test_non_contiguous_blocks(index, matcher):
    index.add(
        worker_id="worker-1",
        engine_keys=(100, 102),
        request_keys=("a", "c"),
    )

    result = matcher.match(
        ("a", "b", "c"),
        {"worker-1"},
    )

    assert result == {"worker-1": 1}


def test_multiple_workers(index, matcher):
    index.add(
        worker_id="worker-1",
        engine_keys=(100, 101, 102),
        request_keys=("a", "b", "c"),
    )

    index.add(
        worker_id="worker-2",
        engine_keys=(200, 201, 203),
        request_keys=("a", "b", "d"),
    )

    result = matcher.match(
        ("a", "b", "c", "d"),
        {"worker-1", "worker-2", "worker-3"},
    )

    assert result == {
        "worker-1": 3,
        "worker-2": 2,
        "worker-3": 0,
    }


def test_missing_first_block(index, matcher):
    index.add(
        worker_id="worker-1",
        engine_keys=(101, 102),
        request_keys=("b", "c"),
    )

    result = matcher.match(
        ("a", "b", "c"),
        {"worker-1"},
    )

    assert result == {"worker-1": 0}


def test_excludes_non_candidate_workers(index, matcher):
    index.add(
        worker_id="worker-1",
        engine_keys=(100,),
        request_keys=("a",),
    )

    index.add(
        worker_id="worker-2",
        engine_keys=(200,),
        request_keys=("a",),
    )

    result = matcher.match(
        ("a",),
        {"worker-1"},
    )

    assert result == {"worker-1": 1}


def test_empty_request_keys(matcher):
    result = matcher.match(
        (),
        {"worker-1", "worker-2"},
    )

    assert result == {
        "worker-1": 0,
        "worker-2": 0,
    }


def test_empty_worker_ids(matcher):
    result = matcher.match(
        ("a", "b"),
        set(),
    )

    assert result == {}


def test_does_not_mutate_worker_ids(index, matcher):
    index.add(
        worker_id="worker-1",
        engine_keys=(100,),
        request_keys=("a",),
    )

    worker_ids = {"worker-1", "worker-2"}

    matcher.match(("a",), worker_ids)

    assert worker_ids == {"worker-1", "worker-2"}


def test_match_after_eviction(index, matcher):
    index.add(
        worker_id="worker-1",
        engine_keys=(100, 101, 102),
        request_keys=("a", "b", "c"),
    )

    assert matcher.match(
        ("a", "b", "c"),
        {"worker-1"},
    ) == {"worker-1": 3}

    index.evict(
        worker_id="worker-1",
        engine_keys=(101,),
    )

    assert matcher.match(
        ("a", "b", "c"),
        {"worker-1"},
    ) == {"worker-1": 1}
