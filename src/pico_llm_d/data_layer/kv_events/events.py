from dataclasses import dataclass


@dataclass(frozen=True)
class BlockStoredEvent:
    block_hashes: tuple[int, ...]
    parent_block_hash: int | None
    token_ids: tuple[int, ...]
    block_size: int


@dataclass(frozen=True)
class BlockRemovedEvent:
    block_hashes: tuple[int, ...]


@dataclass(frozen=True)
class AllBlocksClearedEvent:
    pass


type KVEvent = (
        BlockStoredEvent
        | BlockRemovedEvent
        | AllBlocksClearedEvent
)


@dataclass(frozen=True)
class KVEventBatch:
    timestamp: float
    events: tuple[KVEvent, ...]
    data_parallel_rank: int | None


@dataclass(frozen=True)
class KVEventMessage:
    worker_id: str
    topic: str
    sequence: int
    batch: KVEventBatch
