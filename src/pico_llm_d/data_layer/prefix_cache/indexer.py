import logging

from pico_llm_d.data_layer.kv_events.events import (
    AllBlocksClearedEvent,
    BlockRemovedEvent,
    BlockStoredEvent,
    KVEventMessage,
)
from pico_llm_d.data_layer.prefix_cache.index import KVBlockIndex
from pico_llm_d.data_layer.prefix_cache.token_processor import TokenProcessor

logger = logging.getLogger(__name__)


class Indexer:

    def __init__(
            self,
            token_processor: TokenProcessor,
            index: KVBlockIndex,
            model_name: str
    ):
        self._token_processor = token_processor
        self._index = index
        self._model_name = model_name

    def process_event(self, message: KVEventMessage):
        for event in message.batch.events:
            match event:
                case BlockStoredEvent():
                    parent_key = None

                    if event.parent_block_hash is not None:
                        parent_key = self._index.get_request_key(
                            worker_id=message.worker_id,
                            engine_key=event.parent_block_hash,
                        )

                        if parent_key is None:
                            logger.warning(
                                "parent_key_not_found worker_id=%s parent_block_hash=%s",
                                message.worker_id,
                                event.parent_block_hash,
                            )
                            continue

                    request_keys = self._token_processor.compute_block_keys(
                        token_ids=event.token_ids,
                        model_name=self._model_name,
                        parent_key=parent_key
                    )
                    self._index.add(
                        worker_id=message.worker_id,
                        engine_keys=event.block_hashes,
                        request_keys=request_keys,
                    )

                case BlockRemovedEvent():
                    removed = self._index.evict(
                        worker_id=message.worker_id,
                        engine_keys=event.block_hashes,
                    )
                    logger.info(
                        "kv_blocks_removed worker=%s observed_blocks=%d sequence=%s indexed_blocks_removed=%d",
                        message.worker_id, len(event.block_hashes), message.sequence, removed,
                    )
                case AllBlocksClearedEvent():
                    logger.info(
                        "kv_all_blocks_cleared worker=%s sequence=%s",
                        message.worker_id, message.sequence,
                    )
                    self._index.clear(worker_id=message.worker_id)

    def clear_worker(self, worker_id: str):
        self._index.clear(worker_id=worker_id)
