import msgspec
import pytest

from pico_llm_d.data_layer.kv_events.decoder import KVEventsDecoder
from pico_llm_d.data_layer.kv_events.events import (
    BlockStoredEvent,
    BlockRemovedEvent,
    AllBlocksClearedEvent,
)


def make_frames(events, sequence=0, rank=0):
    payload = msgspec.msgpack.encode(
        [1234.5, events, rank]
    )

    return [
        b"kv@",
        sequence.to_bytes(8, "big"),
        payload,
    ]


@pytest.mark.parametrize("block_size", [16, 32, 64])
def test_decode_block_stored(block_size):
    decoder = KVEventsDecoder(expected_block_size=block_size)

    frames = make_frames([
        {
            "type": "BlockStored",
            "block_hashes": [100, 200],
            "parent_block_hash": None,
            "token_ids": list(range(2 * block_size)),
            "block_size": block_size,
        }
    ], sequence=3)

    message = decoder.decode("worker-1", frames)

    assert message.worker_id == "worker-1"
    assert message.topic == "kv@"
    assert message.sequence == 3
    assert message.batch.timestamp == 1234.5
    assert message.batch.data_parallel_rank == 0

    assert message.batch.events == (
        BlockStoredEvent(
            block_hashes=(100, 200),
            parent_block_hash=None,
            token_ids=tuple(range(2 * block_size)),
            block_size=block_size,
        ),
    )


@pytest.mark.parametrize("block_size", [16, 32, 64])
def test_decode_block_stored_with_parent(block_size):
    decoder = KVEventsDecoder(expected_block_size=block_size)

    frames = make_frames([
        {
            "type": "BlockStored",
            "block_hashes": [200],
            "parent_block_hash": 100,
            "token_ids": list(range(block_size)),
            "block_size": block_size,
        }
    ])

    message = decoder.decode("worker-1", frames)
    event = message.batch.events[0]

    assert isinstance(event, BlockStoredEvent)
    assert event.parent_block_hash == 100


def test_decode_block_removed():
    decoder = KVEventsDecoder(expected_block_size=16)

    frames = make_frames([
        {
            "type": "BlockRemoved",
            "block_hashes": [100, 200],
        }
    ])

    message = decoder.decode("worker-1", frames)

    assert message.batch.events == (
        BlockRemovedEvent(block_hashes=(100, 200)),
    )


def test_decode_all_blocks_cleared():
    decoder = KVEventsDecoder(expected_block_size=16)

    frames = make_frames([
        {"type": "AllBlocksCleared"}
    ])

    message = decoder.decode("worker-1", frames)

    assert message.batch.events == (
        AllBlocksClearedEvent(),
    )


@pytest.mark.parametrize("block_size", [16, 32, 64])
def test_decode_multiple_events(block_size):
    decoder = KVEventsDecoder(expected_block_size=block_size)

    frames = make_frames([
        {
            "type": "BlockStored",
            "block_hashes": [100],
            "parent_block_hash": None,
            "token_ids": list(range(block_size)),
            "block_size": block_size,
        },
        {
            "type": "BlockRemoved",
            "block_hashes": [100],
        },
        {
            "type": "AllBlocksCleared",
        },
    ])

    message = decoder.decode("worker-1", frames)
    events = message.batch.events

    assert len(events) == 3
    assert isinstance(events[0], BlockStoredEvent)
    assert isinstance(events[1], BlockRemovedEvent)
    assert isinstance(events[2], AllBlocksClearedEvent)


def test_decode_batch_without_dp_rank():
    decoder = KVEventsDecoder(expected_block_size=16)

    frames = [
        b"kv@",
        (0).to_bytes(8, "big"),
        msgspec.msgpack.encode([1234.5, []]),
    ]

    message = decoder.decode("worker-1", frames)

    assert message.batch.data_parallel_rank is None
    assert message.batch.events == ()


def test_invalid_frame_count():
    decoder = KVEventsDecoder(expected_block_size=16)

    with pytest.raises(ValueError):
        decoder.decode("worker-1", [b"kv@"])


def test_invalid_sequence_length():
    decoder = KVEventsDecoder(expected_block_size=16)

    frames = [b"kv@", b"\x00", b""]

    with pytest.raises(ValueError):
        decoder.decode("worker-1", frames)


def test_invalid_batch():
    decoder = KVEventsDecoder(expected_block_size=16)

    frames = [
        b"kv@",
        (0).to_bytes(8, "big"),
        msgspec.msgpack.encode([1234.5]),
    ]

    with pytest.raises(ValueError):
        decoder.decode("worker-1", frames)


@pytest.mark.parametrize("block_size", [16, 32, 64])
def test_invalid_token_count(block_size):
    decoder = KVEventsDecoder(expected_block_size=block_size)

    frames = make_frames([
        {
            "type": "BlockStored",
            "block_hashes": [100],
            "parent_block_hash": None,
            "token_ids": [1, 2, 3],
            "block_size": block_size,
        }
    ])

    with pytest.raises(ValueError, match="Token count"):
        decoder.decode("worker-1", frames)


def test_unsupported_event():
    decoder = KVEventsDecoder(expected_block_size=16)

    frames = make_frames([
        {"type": "UnknownEvent"}
    ])

    with pytest.raises(ValueError):
        decoder.decode("worker-1", frames)


@pytest.mark.parametrize("value", [True, False, 16.0, "16", 0, -1, None])
def test_invalid_expected_block_size(value):
    with pytest.raises(ValueError, match="positive integer"):
        KVEventsDecoder(expected_block_size=value)


@pytest.mark.parametrize("expected,received", [(16, 32), (32, 16), (64, 32)])
def test_self_consistent_store_at_wrong_size(expected, received):
    event = {
        "type": "BlockStored", "block_hashes": [100], "parent_block_hash": None,
        "token_ids": list(range(received)), "block_size": received,
    }
    with pytest.raises(ValueError, match=f"expected {expected}, received {received}"):
        KVEventsDecoder(expected).decode("worker-1", make_frames([event]))


@pytest.mark.parametrize("size", [1, 16, 32, 64])
@pytest.mark.parametrize("wire_type", [bool, float, str])
def test_wire_size_requires_integer(size, wire_type):
    event = {
        "type": "BlockStored", "block_hashes": [100], "parent_block_hash": None,
        "token_ids": list(range(size)), "block_size": wire_type(size),
    }
    with pytest.raises(ValueError, match=f"expected {size}, received {wire_type(size)!r}"):
        KVEventsDecoder(size).decode("worker-1", make_frames([event]))


@pytest.mark.parametrize("size", [16, 32, 64])
def test_empty_store_is_invalid(size):
    event = {
        "type": "BlockStored", "block_hashes": [], "parent_block_hash": None,
        "token_ids": [], "block_size": size,
    }
    with pytest.raises(ValueError, match="Block hashes must not be empty"):
        KVEventsDecoder(size).decode("worker-1", make_frames([event]))
