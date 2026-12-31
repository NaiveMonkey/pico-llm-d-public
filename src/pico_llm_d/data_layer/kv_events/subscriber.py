import asyncio
import logging
from collections.abc import Callable

import zmq.asyncio

from pico_llm_d.data_layer.kv_events.decoder import KVEventsDecoder
from pico_llm_d.data_layer.kv_events.events import KVEventMessage
from pico_llm_d.data_layer.kv_events.sequence_tracker import SequenceTracker, SequenceStatus
from pico_llm_d.data_layer.worker import Worker

logger = logging.getLogger(__name__)


class KVEventSubscriber:

    def __init__(
            self,
            worker: Worker,
            decoder: KVEventsDecoder,
            on_event: Callable[[KVEventMessage], None],
            on_reset: Callable[[str], None],
            topic: str = "kv@",
            retry_delay_seconds: float = 1.0
    ):
        self._worker = worker
        self._decoder = decoder
        self._on_event = on_event
        self._on_reset = on_reset
        self._topic = topic
        self._retry_delay_seconds = retry_delay_seconds
        self._sequence_tracker = SequenceTracker()

    async def run(self):
        endpoint = self._worker.kv_event_endpoint

        if endpoint is None:
            raise ValueError("Worker has no KV event endpoint")

        while True:
            try:
                await self._run_subscriber(endpoint)

            except asyncio.CancelledError:
                raise

            except Exception:
                logger.exception(
                    "kv_event_subscriber_failed worker_id=%s retry_delay_seconds=%s",
                    self._worker.id,
                    self._retry_delay_seconds,
                )
                self._on_reset(self._worker.id)
                self._sequence_tracker.reset()
                await asyncio.sleep(self._retry_delay_seconds)

    async def _run_subscriber(self, endpoint: str):
        context = zmq.asyncio.Context.instance()
        socket = context.socket(zmq.SUB)

        try:
            socket.setsockopt_string(zmq.SUBSCRIBE, self._topic, )
            if self._worker.kv_event_bind:
                socket.bind(endpoint)
            else:
                socket.connect(endpoint)

            while True:
                frames = await socket.recv_multipart()
                message = self._decoder.decode(self._worker.id, frames)
                status = self._sequence_tracker.observe(message.sequence)

                if status == SequenceStatus.DUPLICATE:
                    continue

                if status in (SequenceStatus.GAP, SequenceStatus.RESET):
                    logger.warning(
                        "kv_event_sequence_discontinuity worker_id=%s sequence=%s status=%s",
                        message.worker_id,
                        message.sequence,
                        status.value,
                    )
                    self._on_reset(message.worker_id)

                self._on_event(message)

        finally:
            socket.close(linger=0)
