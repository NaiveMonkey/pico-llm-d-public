import asyncio
from dataclasses import replace
from unittest.mock import AsyncMock, Mock, call, patch

import msgspec
import pytest

from pico_llm_d.data_layer.kv_events.decoder import KVEventsDecoder
from pico_llm_d.data_layer.kv_events.events import KVEventMessage
from pico_llm_d.data_layer.kv_events.subscriber import KVEventSubscriber
from pico_llm_d.data_layer.prefix_cache.index import KVBlockIndex
from pico_llm_d.data_layer.prefix_cache.indexer import Indexer
from pico_llm_d.data_layer.prefix_cache.prefix_matcher import PrefixMatcher
from pico_llm_d.data_layer.prefix_cache.token_processor import TokenProcessor
from pico_llm_d.data_layer.worker import Worker


@pytest.fixture
def subscriber_factory():
    def create(worker_id="worker-1"):
        worker = Worker(
            id=worker_id,
            base_url="http://localhost:8000",
            kv_event_endpoint="tcp://localhost:5557",
        )

        decoder = Mock()
        on_event = Mock()
        on_reset = Mock()

        socket = Mock()
        context = Mock()
        context.socket.return_value = socket

        subscriber = KVEventSubscriber(
            worker=worker,
            decoder=decoder,
            on_event=on_event,
            on_reset=on_reset,
        )

        return subscriber, decoder, on_event, on_reset, socket, context

    return create


@pytest.fixture
def subscriber_setup(subscriber_factory):
    return subscriber_factory()


async def run_subscriber(subscriber, decoder, socket, context, sequences, worker_id="worker-1"):
    messages = [
        Mock(
            spec=KVEventMessage,
            worker_id=worker_id,
            sequence=sequence,
        )
        for sequence in sequences
    ]

    socket.recv_multipart = AsyncMock(
        side_effect=[
            *([b"mock-frame"] for _ in sequences),
            asyncio.CancelledError(),
        ]
    )

    decoder.decode.side_effect = messages

    with patch(
            "zmq.asyncio.Context.instance",
            return_value=context,
    ):
        with pytest.raises(asyncio.CancelledError):
            await subscriber.run()

    return messages


@pytest.mark.asyncio
async def test_first_event_is_processed(subscriber_setup):
    subscriber, decoder, on_event, on_reset, socket, context = subscriber_setup

    messages = await run_subscriber(
        subscriber, decoder, socket, context,
        sequences=[0],
    )

    on_event.assert_called_once_with(messages[0])
    on_reset.assert_not_called()
    socket.connect.assert_called_once_with("tcp://localhost:5557")
    socket.bind.assert_not_called()
    socket.close.assert_called_once_with(linger=0)


@pytest.mark.asyncio
async def test_loopback_publisher_connects_to_bound_subscriber(subscriber_setup):
    subscriber, decoder, on_event, on_reset, socket, context = subscriber_setup
    endpoint = "tcp://127.0.0.1:5557"
    subscriber._worker = replace(subscriber._worker, kv_event_endpoint=endpoint, kv_event_bind=True)

    messages = await run_subscriber(subscriber, decoder, socket, context, sequences=[0])

    socket.bind.assert_called_once_with(endpoint)
    socket.connect.assert_not_called()
    on_event.assert_called_once_with(messages[0])
    on_reset.assert_not_called()
    socket.close.assert_called_once_with(linger=0)


@pytest.mark.asyncio
async def test_contiguous_event_is_processed(subscriber_setup):
    # Sequence 0 → 1
    # Two events, no reset.
    subscriber, decoder, on_event, on_reset, socket, context = subscriber_setup

    await run_subscriber(
        subscriber, decoder, socket, context,
        sequences=[0, 1]
    )

    assert on_event.call_count == 2
    on_reset.assert_not_called()
    socket.close.assert_called_once_with(linger=0)


@pytest.mark.asyncio
async def test_duplicate_event_is_skipped(subscriber_setup):
    # Sequence 0 → 0
    # One event, no reset.
    subscriber, decoder, on_event, on_reset, socket, context = subscriber_setup

    messages = await run_subscriber(
        subscriber, decoder, socket, context,
        sequences=[0, 0]
    )

    on_event.assert_called_once_with(messages[0])
    on_reset.assert_not_called()


@pytest.mark.asyncio
async def test_sequence_gap_clears_worker_index(subscriber_setup):
    # Sequence 0 → 3
    # Reset worker-1 once.
    # Two events.
    subscriber, decoder, on_event, on_reset, socket, context = subscriber_setup

    await run_subscriber(
        subscriber, decoder, socket, context,
        sequences=[0, 3]
    )

    assert on_event.call_count == 2
    on_reset.assert_called_once_with("worker-1")


@pytest.mark.asyncio
async def test_sequence_reset_clears_worker_index(subscriber_setup):
    # Sequence 100 → 0
    # Reset worker-1 once.
    # Two events.
    subscriber, decoder, on_event, on_reset, socket, context = subscriber_setup

    await run_subscriber(
        subscriber, decoder, socket, context,
        sequences=[100, 0]
    )

    assert on_event.call_count == 2
    on_reset.assert_called_once_with("worker-1")


@pytest.mark.asyncio
async def test_index_is_cleared_before_event_processing(subscriber_setup):
    # Sequence 0 → 3
    # Expected order: event, reset, event.
    subscriber, decoder, on_event, on_reset, socket, context = subscriber_setup

    parent = Mock()
    parent.attach_mock(on_event, "on_event")
    parent.attach_mock(on_reset, "on_reset")

    messages = await run_subscriber(
        subscriber, decoder, socket, context,
        sequences=[0, 3]
    )

    assert parent.mock_calls == [
        call.on_event(messages[0]),
        call.on_reset("worker-1"),
        call.on_event(messages[1]),
    ]


@pytest.mark.asyncio
async def test_sequence_tracking_is_independent_per_worker(subscriber_factory):
    # Create separate subscribers.
    # Worker 1: Sequence 100 → 101
    # Worker 2: Sequence 0 → 1
    # Neither subscriber should reset.
    subscriber1, decoder1, on_event1, on_reset1, socket1, context1 = (
        subscriber_factory("worker-1")
    )

    subscriber2, decoder2, on_event2, on_reset2, socket2, context2 = (
        subscriber_factory("worker-2")
    )

    await run_subscriber(
        subscriber1, decoder1, socket1, context1,
        sequences=[100, 101],
        worker_id="worker-1",
    )

    await run_subscriber(
        subscriber2, decoder2, socket2, context2,
        sequences=[0, 1],
        worker_id="worker-2",
    )

    on_reset1.assert_not_called()
    on_reset2.assert_not_called()


async def run_subscriber_with_failure(
        subscriber,
        decoder,
        socket,
        context,
        sequences_before_failure,
        sequences_after_failure,
):
    recovered_socket = Mock()

    context.socket.side_effect = [
        socket,
        recovered_socket,
    ]

    socket.recv_multipart = AsyncMock(
        side_effect=[
            *([b"mock-frame"] for _ in sequences_before_failure),
            RuntimeError("Simulated subscriber failure"),
        ]
    )

    recovered_socket.recv_multipart = AsyncMock(
        side_effect=[
            *([b"mock-frame"] for _ in sequences_after_failure),
            asyncio.CancelledError(),
        ]
    )

    messages = [
        Mock(
            spec=KVEventMessage,
            worker_id="worker-1",
            sequence=sequence,
        )
        for sequence in (
                sequences_before_failure + sequences_after_failure
        )
    ]

    decoder.decode.side_effect = messages

    with patch(
            "zmq.asyncio.Context.instance",
            return_value=context,
    ):
        with patch(
                "asyncio.sleep",
                new_callable=AsyncMock,
        ) as retry_sleep:
            with pytest.raises(asyncio.CancelledError):
                await subscriber.run()

    return messages, recovered_socket, retry_sleep


@pytest.mark.asyncio
async def test_subscriber_retries_after_failure(subscriber_setup):
    # Reconnect with a new socket after a receive failure.
    subscriber, decoder, on_event, on_reset, socket, context = subscriber_setup

    messages, recovered_socket, retry_sleep = (
        await run_subscriber_with_failure(
            subscriber,
            decoder,
            socket,
            context,
            sequences_before_failure=[0, 1],
            sequences_after_failure=[10, 11],
        )
    )

    assert context.socket.call_count == 2
    assert on_event.call_count == 4

    socket.close.assert_called_once_with(linger=0)
    recovered_socket.close.assert_called_once_with(linger=0)

    retry_sleep.assert_awaited_once_with(1.0)


@pytest.mark.asyncio
async def test_subscriber_clears_index_after_failure(subscriber_setup):
    # Reset the affected worker on failure.
    subscriber, decoder, on_event, on_reset, socket, context = subscriber_setup

    await run_subscriber_with_failure(
        subscriber,
        decoder,
        socket,
        context,
        sequences_before_failure=[0, 1],
        sequences_after_failure=[10, 11],
    )

    on_reset.assert_called_once_with("worker-1")
    assert on_event.call_count == 4


@pytest.mark.asyncio
async def test_sequence_tracker_is_reset_after_failure(subscriber_setup):
    # Treat the first sequence after reconnect as FIRST.
    subscriber, decoder, on_event, on_reset, socket, context = subscriber_setup

    await run_subscriber_with_failure(
        subscriber,
        decoder,
        socket,
        context,
        sequences_before_failure=[100, 101],
        sequences_after_failure=[0, 1],
    )

    on_reset.assert_called_once_with("worker-1")
    assert on_event.call_count == 4


@pytest.mark.asyncio
async def test_subscriber_does_not_retry_on_cancellation(subscriber_setup):
    # Do not retry after cancellation.
    subscriber, decoder, on_event, on_reset, socket, context = subscriber_setup

    await run_subscriber(
        subscriber,
        decoder,
        socket,
        context,
        sequences=[0, 1],
    )

    assert context.socket.call_count == 1
    on_reset.assert_not_called()
    socket.close.assert_called_once_with(linger=0)


@pytest.mark.asyncio
async def test_subscriber_can_be_cancelled_during_retry_delay(subscriber_setup):
    # Allow shutdown during retry backoff.
    subscriber, decoder, on_event, on_reset, socket, context = subscriber_setup

    socket.recv_multipart = AsyncMock(
        side_effect=RuntimeError("Simulated subscriber failure")
    )

    with patch(
            "zmq.asyncio.Context.instance",
            return_value=context,
    ):
        with patch(
                "asyncio.sleep",
                new_callable=AsyncMock,
                side_effect=asyncio.CancelledError(),
        ) as retry_sleep:
            with pytest.raises(asyncio.CancelledError):
                await subscriber.run()

    assert context.socket.call_count == 1
    on_reset.assert_called_once_with("worker-1")
    on_event.assert_not_called()

    retry_sleep.assert_awaited_once_with(1.0)
    socket.close.assert_called_once_with(linger=0)


@pytest.mark.asyncio
async def test_missing_endpoint_is_not_retried():
    # Do not retry an invalid endpoint indefinitely.
    worker = Worker(
        id="worker-1",
        base_url="http://localhost:8000",
        kv_event_endpoint=None,
    )

    decoder = Mock()
    on_event = Mock()
    on_reset = Mock()

    subscriber = KVEventSubscriber(
        worker=worker,
        decoder=decoder,
        on_event=on_event,
        on_reset=on_reset,
    )

    with patch("zmq.asyncio.Context.instance") as context_instance:
        with pytest.raises(
                ValueError,
                match="Worker has no KV event endpoint",
        ):
            await subscriber.run()

    context_instance.assert_not_called()
    on_reset.assert_not_called()
    on_event.assert_not_called()


@pytest.fixture(params=[16, 32, 64])
def block_size(request):
    return request.param


def stored(block_size, hashes, tokens, parent=None):
    return {
        "type": "BlockStored",
        "block_size": block_size,
        "block_hashes": hashes,
        "parent_block_hash": parent,
        "token_ids": tokens,
    }


def wire_frames(sequence, *events):
    payload = msgspec.msgpack.encode([0.0, list(events)])
    return [b"kv@", sequence.to_bytes(8, "big"), payload]


def test_wire_events_match_request_keys(block_size):
    model = "test-model"
    decoder = KVEventsDecoder(expected_block_size=block_size)
    processor = TokenProcessor(block_size=block_size)
    index = KVBlockIndex()
    indexer = Indexer(processor, index, model)
    matcher = PrefixMatcher(index)
    workers = {"worker-1", "worker-2"}

    def deliver(worker, sequence, event):
        indexer.process_event(decoder.decode(worker, wire_frames(sequence, event)))

    def match(tokens):
        request_keys = processor.compute_block_keys(tuple(tokens), model)
        assert len(request_keys) == len(tokens) // block_size
        return matcher.match(request_keys, workers)

    deliver("worker-1", 0, stored(block_size, [100, 200], list(range(2 * block_size))))
    deliver(
        "worker-1", 1,
        stored(block_size, [300], list(range(2 * block_size, 3 * block_size)), parent=200),
    )
    deliver("worker-2", 0, stored(block_size, [100], list(range(block_size))))

    assert match(range(block_size - 1)) == {"worker-1": 0, "worker-2": 0}
    assert match(range(block_size)) == {"worker-1": 1, "worker-2": 1}
    assert match(range(3 * block_size + 1)) == {"worker-1": 3, "worker-2": 1}
    assert match(range(1, block_size + 1)) == {"worker-1": 0, "worker-2": 0}

    deliver("worker-1", 2, {"type": "BlockRemoved", "block_hashes": [200]})
    assert index.get_request_key("worker-1", 200) is None
    assert index.get_request_key("worker-1", 300) is not None
    assert match(range(3 * block_size + 1)) == {"worker-1": 1, "worker-2": 1}

    deliver("worker-1", 3, {"type": "AllBlocksCleared"})
    assert index.get_request_key("worker-1", 300) is None
    assert match(range(3 * block_size + 1)) == {"worker-1": 0, "worker-2": 1}


@pytest.mark.asyncio
@pytest.mark.parametrize("bad_count", [False, True], ids=["wrong-size", "wrong-count"])
async def test_rejected_wire_batch_clears_only_subscribed_worker(
        block_size, bad_count, caplog
):
    model = "test-model"
    worker = Worker(
        id="worker-1",
        base_url="http://localhost:8000",
        kv_event_endpoint="tcp://localhost:5557",
    )
    decoder = KVEventsDecoder(expected_block_size=block_size)
    processor = TokenProcessor(block_size=block_size)
    index = KVBlockIndex()
    indexer = Indexer(processor, index, model)
    matcher = PrefixMatcher(index)
    request_keys = processor.compute_block_keys(tuple(range(2 * block_size)), model)
    workers = {worker.id, "worker-2"}

    root_tokens = list(range(block_size))
    child_tokens = list(range(block_size, 2 * block_size))
    root = stored(block_size, [100], root_tokens)
    child = stored(block_size, [200], child_tokens, parent=100)
    indexer.process_event(decoder.decode("worker-2", wire_frames(0, root)))

    bad_size = block_size if bad_count else {16: 32, 32: 16, 64: 32}[block_size]
    bad_tokens = list(range(block_size - 1 if bad_count else bad_size))
    valid_in_rejected_batch = stored(block_size, [300], root_tokens)
    invalid = stored(bad_size, [400], bad_tokens)
    socket = Mock()
    socket.recv_multipart = AsyncMock(side_effect=[
        wire_frames(100, root),
        wire_frames(102, valid_in_rejected_batch, invalid),
    ])
    recovered_socket = Mock()
    recovered_socket.recv_multipart = AsyncMock(side_effect=[
        wire_frames(0, child),
        wire_frames(1, root),
        asyncio.CancelledError(),
    ])
    context = Mock()
    context.socket.side_effect = [socket, recovered_socket]
    delivered = []

    def on_event(message):
        indexer.process_event(message)
        delivered.append(message.sequence)
        if message.sequence == 0:
            assert index.get_request_key(worker.id, 200) is None
            assert matcher.match(request_keys, workers) == {worker.id: 0, "worker-2": 1}

    def clear_worker(worker_id):
        socket.close.assert_called_once_with(linger=0)
        assert delivered == [100]
        assert index.get_request_key(worker.id, 300) is None
        assert index.get_request_key(worker.id, 400) is None
        assert matcher.match(request_keys, workers) == {worker.id: 1, "worker-2": 1}
        indexer.clear_worker(worker_id)
        assert matcher.match(request_keys, workers) == {worker.id: 0, "worker-2": 1}

    on_reset = Mock(side_effect=clear_worker)
    subscriber = KVEventSubscriber(worker, decoder, on_event, on_reset)
    tracker = subscriber._sequence_tracker
    with (
        patch("zmq.asyncio.Context.instance", return_value=context),
        patch("asyncio.sleep", new_callable=AsyncMock) as retry_sleep,
        patch.object(tracker, "observe", wraps=tracker.observe) as observe,
        pytest.raises(asyncio.CancelledError),
    ):
        await subscriber.run()

    assert delivered == [100, 0, 1]
    assert observe.call_args_list == [call(100), call(0), call(1)]
    on_reset.assert_called_once_with(worker.id)
    retry_sleep.assert_awaited_once_with(1.0)
    assert context.socket.call_count == 2
    recovered_socket.connect.assert_called_once_with(worker.kv_event_endpoint)
    recovered_socket.close.assert_called_once_with(linger=0)
    assert "kv_event_subscriber_failed" in caplog.text
    expected_error = (
        "Token count does not match block count"
        if bad_count
        else f"expected {block_size}, received {bad_size}"
    )
    assert expected_error in caplog.text
    assert "parent_key_not_found" in caplog.text
    assert matcher.match(request_keys, workers) == {worker.id: 1, "worker-2": 1}
