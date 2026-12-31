import pytest

from pico_llm_d.data_layer.prefix_cache.index import KVBlockIndex


@pytest.fixture
def index() -> KVBlockIndex:
    return KVBlockIndex()


def test_add_and_get_request_key(index):
    index.add("worker-1", (100, 200), ("key-a", "key-b"))

    assert index.get_request_key("worker-1", 100) == "key-a"
    assert index.get_request_key("worker-1", 200) == "key-b"

    assert index.lookup("key-a") == {"worker-1"}
    assert index.lookup("key-b") == {"worker-1"}


def test_add_with_mismatched_lengths(index):
    with pytest.raises(ValueError):
        index.add("worker-1", (100, 200), ("key-a",))


def test_multiple_workers_share_request_key(index):
    index.add("worker-1", (100,), ("key-a",))
    index.add("worker-2", (900,), ("key-a",))

    assert index.lookup("key-a") == {"worker-1", "worker-2"}


def test_same_engine_key_on_different_workers(index):
    index.add("worker-1", (100,), ("key-a",))
    index.add("worker-2", (100,), ("key-b",))

    assert index.get_request_key("worker-1", 100) == "key-a"
    assert index.get_request_key("worker-2", 100) == "key-b"


def test_duplicate_mapping_is_idempotent(index):
    index.add("worker-1", (100,), ("key-a",))
    index.add("worker-1", (100,), ("key-a",))

    index.evict("worker-1", (100,))

    assert index.lookup("key-a") == set()
    assert index.get_request_key("worker-1", 100) is None


def test_conflicting_engine_key_mapping(index):
    index.add("worker-1", (100,), ("key-a",))

    with pytest.raises(ValueError):
        index.add("worker-1", (100,), ("key-b",))

    assert index.get_request_key("worker-1", 100) == "key-a"
    assert index.lookup("key-a") == {"worker-1"}
    assert index.lookup("key-b") == set()


def test_unknown_keys(index):
    assert index.get_request_key("worker-1", 100) is None
    assert index.lookup("unknown") == set()


def test_lookup_returns_independent_set(index):
    index.add("worker-1", (100,), ("key-a",))

    workers = index.lookup("key-a")
    workers.add("worker-2")

    assert index.lookup("key-a") == {"worker-1"}


def test_evict_preserves_other_workers(index):
    index.add("worker-1", (100,), ("key-a",))
    index.add("worker-2", (900,), ("key-a",))

    index.evict("worker-1", (100,))

    assert index.get_request_key("worker-1", 100) is None
    assert index.get_request_key("worker-2", 900) == "key-a"
    assert index.lookup("key-a") == {"worker-2"}


def test_evict_preserves_remaining_references(index):
    index.add("worker-1", (100, 200), ("key-a", "key-a"))

    index.evict("worker-1", (100,))

    assert index.get_request_key("worker-1", 100) is None
    assert index.get_request_key("worker-1", 200) == "key-a"
    assert index.lookup("key-a") == {"worker-1"}

    index.evict("worker-1", (200,))

    assert index.lookup("key-a") == set()


def test_evict_unknown_engine_key(index):
    index.add("worker-1", (100,), ("key-a",))

    index.evict("worker-1", (999,))

    assert index.lookup("key-a") == {"worker-1"}


def test_duplicate_eviction_is_idempotent(index):
    index.add("worker-1", (100,), ("key-a",))

    index.evict("worker-1", (100,))
    index.evict("worker-1", (100,))

    assert index.lookup("key-a") == set()


def test_clear_worker(index):
    index.add(
        "worker-1",
        (100, 200, 300),
        ("key-a", "key-a", "key-b"),
    )
    index.add(
        "worker-2",
        (900, 901),
        ("key-a", "key-c"),
    )

    index.clear("worker-1")

    assert index.get_request_key("worker-1", 100) is None
    assert index.get_request_key("worker-1", 200) is None
    assert index.get_request_key("worker-1", 300) is None

    assert index.lookup("key-a") == {"worker-2"}
    assert index.lookup("key-b") == set()
    assert index.lookup("key-c") == {"worker-2"}

    assert index.get_request_key("worker-2", 900) == "key-a"


def test_clear_unknown_worker(index):
    index.add("worker-1", (100,), ("key-a",))

    index.clear("unknown-worker")

    assert index.lookup("key-a") == {"worker-1"}


def test_evict_counts_only_mappings_actually_removed():
    index = KVBlockIndex()
    index.add("worker-1", (10, 20), ("a", "b"))
    index.add("worker-2", (10,), ("a",))
    assert index.evict("worker-1", (10, 10, 99)) == 1
    assert index.evict("worker-1", (10,)) == 0
    assert index.lookup("a") == {"worker-2"}
    assert index.lookup("b") == {"worker-1"}
