import pytest

from pico_llm_d.data_layer.kv_events.events import (
    AllBlocksClearedEvent,
    BlockRemovedEvent,
    BlockStoredEvent,
    KVEventBatch,
    KVEventMessage,
)
from pico_llm_d.data_layer.prefix_cache.index import KVBlockIndex
from pico_llm_d.data_layer.prefix_cache.indexer import Indexer
from pico_llm_d.data_layer.prefix_cache.token_processor import TokenProcessor

MODEL_NAME = "test-model"
BLOCK_SIZE = 16

TOKENS_A = tuple(range(16))
TOKENS_B = tuple(range(16, 32))
TOKENS_C = tuple(range(32, 48))


@pytest.fixture
def token_processor():
    return TokenProcessor(block_size=BLOCK_SIZE)


@pytest.fixture
def index():
    return KVBlockIndex()


@pytest.fixture
def indexer(token_processor, index):
    return Indexer(
        token_processor=token_processor,
        index=index,
        model_name=MODEL_NAME,
    )


def make_message(worker_id, *events):
    return KVEventMessage(
        worker_id=worker_id,
        topic="kv@",
        sequence=0,
        batch=KVEventBatch(
            timestamp=0.0,
            events=events,
            data_parallel_rank=0,
        ),
    )


def test_store_root_block(indexer, index, token_processor):
    indexer.process_event(
        make_message(
            "worker-1",
            BlockStoredEvent(
                block_hashes=(100,),
                parent_block_hash=None,
                token_ids=TOKENS_A,
                block_size=BLOCK_SIZE,
            ),
        )
    )

    expected_key, = token_processor.compute_block_keys(
        TOKENS_A, MODEL_NAME
    )

    assert index.get_request_key("worker-1", 100) == expected_key
    assert index.lookup(expected_key) == {"worker-1"}


def test_store_multiple_blocks(indexer, index, token_processor):
    tokens = TOKENS_A + TOKENS_B + TOKENS_C

    indexer.process_event(
        make_message(
            "worker-1",
            BlockStoredEvent(
                block_hashes=(100, 200, 300),
                parent_block_hash=None,
                token_ids=tokens,
                block_size=BLOCK_SIZE,
            ),
        )
    )

    expected_keys = token_processor.compute_block_keys(
        tokens, MODEL_NAME
    )

    for engine_key, request_key in zip(
            (100, 200, 300), expected_keys
    ):
        assert index.get_request_key(
            "worker-1", engine_key
        ) == request_key
        assert index.lookup(request_key) == {"worker-1"}


def test_store_child_block(indexer, index, token_processor):
    indexer.process_event(
        make_message(
            "worker-1",
            BlockStoredEvent(
                block_hashes=(100,),
                parent_block_hash=None,
                token_ids=TOKENS_A,
                block_size=BLOCK_SIZE,
            ),
        )
    )

    indexer.process_event(
        make_message(
            "worker-1",
            BlockStoredEvent(
                block_hashes=(200,),
                parent_block_hash=100,
                token_ids=TOKENS_B,
                block_size=BLOCK_SIZE,
            ),
        )
    )

    expected_keys = token_processor.compute_block_keys(
        TOKENS_A + TOKENS_B, MODEL_NAME
    )

    assert index.get_request_key(
        "worker-1", 100
    ) == expected_keys[0]

    assert index.get_request_key(
        "worker-1", 200
    ) == expected_keys[1]


def test_parent_and_child_in_same_batch(
        indexer, index, token_processor
):
    indexer.process_event(
        make_message(
            "worker-1",
            BlockStoredEvent(
                block_hashes=(100,),
                parent_block_hash=None,
                token_ids=TOKENS_A,
                block_size=BLOCK_SIZE,
            ),
            BlockStoredEvent(
                block_hashes=(200,),
                parent_block_hash=100,
                token_ids=TOKENS_B,
                block_size=BLOCK_SIZE,
            ),
        )
    )

    expected_keys = token_processor.compute_block_keys(
        TOKENS_A + TOKENS_B, MODEL_NAME
    )

    assert index.get_request_key(
        "worker-1", 200
    ) == expected_keys[1]


def test_unknown_parent_is_skipped(
        indexer, index, token_processor, caplog
):
    indexer.process_event(
        make_message(
            "worker-1",
            BlockStoredEvent(
                block_hashes=(200,),
                parent_block_hash=999,
                token_ids=TOKENS_B,
                block_size=BLOCK_SIZE,
            ),
        )
    )

    assert index.get_request_key("worker-1", 200) is None
    assert "parent_key_not_found" in caplog.text

    root_key, = token_processor.compute_block_keys(
        TOKENS_B, MODEL_NAME
    )

    assert index.lookup(root_key) == set()


def test_unknown_parent_does_not_stop_batch(indexer, index):
    index.add("worker-1", (100,), ("existing-key",))

    indexer.process_event(
        make_message(
            "worker-1",
            BlockStoredEvent(
                block_hashes=(200,),
                parent_block_hash=999,
                token_ids=TOKENS_B,
                block_size=BLOCK_SIZE,
            ),
            BlockRemovedEvent(block_hashes=(100,)),
            BlockStoredEvent(
                block_hashes=(300,),
                parent_block_hash=None,
                token_ids=TOKENS_C,
                block_size=BLOCK_SIZE,
            ),
        )
    )

    assert index.get_request_key("worker-1", 200) is None
    assert index.get_request_key("worker-1", 100) is None
    assert index.get_request_key("worker-1", 300) is not None


def test_same_prefix_on_multiple_workers(
        indexer, index, token_processor
):
    for worker_id, engine_hash in (
            ("worker-1", 100),
            ("worker-2", 900),
    ):
        indexer.process_event(
            make_message(
                worker_id,
                BlockStoredEvent(
                    block_hashes=(engine_hash,),
                    parent_block_hash=None,
                    token_ids=TOKENS_A,
                    block_size=BLOCK_SIZE,
                ),
            )
        )

    expected_key, = token_processor.compute_block_keys(
        TOKENS_A, MODEL_NAME
    )

    assert index.get_request_key(
        "worker-1", 100
    ) == expected_key

    assert index.get_request_key(
        "worker-2", 900
    ) == expected_key

    assert index.lookup(expected_key) == {
        "worker-1",
        "worker-2",
    }


def test_parent_lookup_is_worker_specific(indexer, index):
    index.add("worker-1", (100,), ("parent-key",))

    indexer.process_event(
        make_message(
            "worker-2",
            BlockStoredEvent(
                block_hashes=(200,),
                parent_block_hash=100,
                token_ids=TOKENS_B,
                block_size=BLOCK_SIZE,
            ),
        )
    )

    assert index.get_request_key("worker-2", 200) is None


def test_block_removed(indexer, index, caplog):
    caplog.set_level("INFO")
    index.add("worker-1", (100, 200), ("key-a", "key-b"))
    index.add("worker-2", (900,), ("key-a",))

    indexer.process_event(
        make_message(
            "worker-1",
            BlockRemovedEvent(block_hashes=(100,)),
        )
    )

    assert "kv_blocks_removed worker=worker-1 observed_blocks=1 sequence=0" in caplog.text
    assert index.get_request_key("worker-1", 100) is None
    assert index.lookup("key-a") == {"worker-2"}
    assert index.lookup("key-b") == {"worker-1"}


def test_all_blocks_cleared(indexer, index, caplog):
    caplog.set_level("INFO")
    index.add("worker-1", (100, 200), ("key-a", "key-b"))
    index.add("worker-2", (900,), ("key-a",))

    indexer.process_event(
        make_message(
            "worker-1",
            AllBlocksClearedEvent(),
        )
    )

    assert "kv_all_blocks_cleared worker=worker-1 sequence=0" in caplog.text
    assert "kv_blocks_removed" not in caplog.text
    assert index.get_request_key("worker-1", 100) is None
    assert index.get_request_key("worker-1", 200) is None

    assert index.lookup("key-a") == {"worker-2"}
    assert index.lookup("key-b") == set()

    assert index.get_request_key("worker-2", 900) == "key-a"


def test_duplicate_stored_event(indexer, index):
    message = make_message(
        "worker-1",
        BlockStoredEvent(
            block_hashes=(100,),
            parent_block_hash=None,
            token_ids=TOKENS_A,
            block_size=BLOCK_SIZE,
        ),
    )

    indexer.process_event(message)
    indexer.process_event(message)

    request_key = index.get_request_key("worker-1", 100)
    assert request_key is not None

    indexer.process_event(
        make_message(
            "worker-1",
            BlockRemovedEvent(block_hashes=(100,)),
        )
    )

    assert index.lookup(request_key) == set()
