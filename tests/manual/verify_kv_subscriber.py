import asyncio

from pico_llm_d.config import load_config
from pico_llm_d.data_layer.kv_events.decoder import KVEventsDecoder
from pico_llm_d.data_layer.kv_events.events import (
    KVEventMessage,
    BlockStoredEvent,
    BlockRemovedEvent,
    AllBlocksClearedEvent,
)
from pico_llm_d.data_layer.kv_events.subscriber import KVEventSubscriber
from pico_llm_d.data_layer.worker import Worker


def on_event(message: KVEventMessage) -> None:
    print(
        f"[{message.worker_id}] "
        f"topic={message.topic} "
        f"sequence={message.sequence} "
        f"events={len(message.batch.events)}",
        flush=True,
    )

    for event in message.batch.events:
        match event:
            case BlockStoredEvent():
                print(
                    f"  BlockStored: "
                    f"blocks={len(event.block_hashes)}, "
                    f"tokens={len(event.token_ids)}, "
                    f"parent={event.parent_block_hash}, "
                    f"block_size={event.block_size}"
                )

            case BlockRemovedEvent():
                print(
                    f"  BlockRemoved: "
                    f"blocks={len(event.block_hashes)}"
                )

            case AllBlocksClearedEvent():
                print("  AllBlocksCleared")


def on_reset(worker_id: str) -> None:
    print(f"[{worker_id}] KV event stream reset", flush=True)


async def main():
    config = load_config()
    decoder = KVEventsDecoder(expected_block_size=config.engine.block_size)
    subscribers = [
        KVEventSubscriber(
            worker=Worker(
                id=worker.id,
                base_url=str(worker.base_url),
                role=worker.role,
                kv_event_endpoint=worker.kv_event_endpoint,
                kv_event_bind=worker.kv_event_bind,
            ),
            decoder=decoder,
            on_event=on_event,
            on_reset=on_reset,
        )
        for worker in config.workers if worker.kv_event_endpoint is not None
    ]
    if not subscribers:
        raise SystemExit("No KV event endpoints in the selected gateway config")

    print("Starting KV event subscribers...", flush=True)

    await asyncio.gather(
        *(subscriber.run() for subscriber in subscribers)
    )


if __name__ == "__main__":
    asyncio.run(main())
