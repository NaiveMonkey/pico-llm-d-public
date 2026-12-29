import asyncio
from collections.abc import Callable

from pico_llm_d.data_layer.kv_events.decoder import KVEventsDecoder
from pico_llm_d.data_layer.kv_events.events import KVEventMessage
from pico_llm_d.data_layer.kv_events.subscriber import KVEventSubscriber
from pico_llm_d.data_layer.worker import Worker


class KVEventSubscriberManager:

    def __init__(
            self,
            decoder: KVEventsDecoder,
            on_event: Callable[[KVEventMessage], None],
            on_reset: Callable[[str], None],
    ):
        self._decoder = decoder
        self._on_event = on_event
        self._on_reset = on_reset
        self._tasks: dict[str, asyncio.Task[None]] = {}

    def start(self, workers: list[Worker]):
        for worker in workers:
            if worker.kv_event_endpoint is None:
                continue

            if worker.id in self._tasks:
                continue

            subscriber = KVEventSubscriber(
                worker=worker,
                decoder=self._decoder,
                on_event=self._on_event,
                on_reset=self._on_reset,
            )

            task = asyncio.create_task(
                subscriber.run(),
                name=f"kv-subscriber-{worker.id}",
            )

            self._tasks[worker.id] = task

    async def stop(self):
        for task in self._tasks.values():
            task.cancel()

        await asyncio.gather(
            *self._tasks.values(),
            return_exceptions=True,
        )
        self._tasks.clear()
