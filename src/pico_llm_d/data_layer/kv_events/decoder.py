import msgspec

from pico_llm_d.data_layer.kv_events.events import KVEventMessage, KVEventBatch, KVEvent, BlockStoredEvent, \
    BlockRemovedEvent, AllBlocksClearedEvent


class KVEventsDecoder:

    def __init__(self, expected_block_size: int):
        if type(expected_block_size) is not int or expected_block_size <= 0:
            raise ValueError("expected_block_size must be a positive integer")
        self._expected_block_size = expected_block_size

    def decode(self, worker_id: str, frames: list[bytes]) -> KVEventMessage:
        if len(frames) != 3:
            raise ValueError("Expected exactly 3 frames")

        if len(frames[1]) != 8:
            raise ValueError("Sequence must be 8 bytes")

        topic = frames[0].decode("utf-8")
        sequence = int.from_bytes(frames[1], "big")
        payload = frames[2]
        batch = self._decode_batch(payload)

        return KVEventMessage(
            worker_id=worker_id,
            topic=topic,
            sequence=sequence,
            batch=batch
        )

    def _decode_batch(self, payload: bytes) -> KVEventBatch:
        decoded = msgspec.msgpack.decode(payload)

        if not isinstance(decoded, list) or len(decoded) not in (2, 3):
            raise ValueError("Invalid KV event batch")

        timestamp = decoded[0]
        raw_events = decoded[1]
        data_parallel_rank = decoded[2] if len(decoded) == 3 else None

        if not isinstance(raw_events, list):
            raise ValueError("Events must be a list")

        events = tuple(
            self._decode_event(event)
            for event in raw_events
        )

        return KVEventBatch(
            timestamp=timestamp,
            events=events,
            data_parallel_rank=data_parallel_rank
        )

    def _decode_event(self, event: dict) -> KVEvent:
        match event["type"]:
            case "BlockStored":
                block_hashes = tuple(event["block_hashes"])
                parent_block_hash = event["parent_block_hash"]
                token_ids = tuple(event["token_ids"])
                block_size = event["block_size"]

                if not block_hashes:
                    raise ValueError("Block hashes must not be empty")

                if type(block_size) is not int or block_size != self._expected_block_size:
                    raise ValueError(
                        f"Invalid block size: expected {self._expected_block_size}, received {block_size!r}"
                    )

                if len(token_ids) != len(block_hashes) * block_size:
                    raise ValueError("Token count does not match block count")

                return BlockStoredEvent(
                    block_hashes=block_hashes,
                    parent_block_hash=parent_block_hash,
                    token_ids=token_ids,
                    block_size=block_size,
                )

            case "BlockRemoved":
                block_hashes = tuple(event["block_hashes"])

                if not block_hashes:
                    raise ValueError("Block hashes must not be empty")

                return BlockRemovedEvent(
                    block_hashes=block_hashes,
                )

            case "AllBlocksCleared":
                return AllBlocksClearedEvent()

            case _:
                raise ValueError("Unsupported KV event type")
