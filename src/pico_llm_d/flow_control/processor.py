# Select and release the next request.
import time

from pico_llm_d.flow_control.entry import QueueOutcome
from pico_llm_d.flow_control.exceptions import QueueTimeoutError
from pico_llm_d.flow_control.policies.fairness import FairnessPolicy
from pico_llm_d.flow_control.policies.priority import PriorityPolicy
from pico_llm_d.flow_control.queue import RequestQueue
from pico_llm_d.flow_control.saturation_detector import SaturationDetector


class Processor:

    def __init__(
            self,
            queue: RequestQueue,
            saturation_detector: SaturationDetector,
            priority_policy: PriorityPolicy,
            fairness_policy: FairnessPolicy,
    ):
        self._queue = queue
        self._saturation_detector = saturation_detector
        self._priority_policy = priority_policy
        self._fairness_policy = fairness_policy

    @property
    def queue(self) -> RequestQueue:
        return self._queue

    @property
    def saturation_detector(self) -> SaturationDetector:
        return self._saturation_detector

    def dispatch_cycle(self) -> int:
        released_count = 0

        while not self._queue.is_empty() and not self._saturation_detector.is_saturated():
            keys = self._queue.get_flow_keys()
            priority_keys = self._priority_policy.select(keys)
            selected_key = self._fairness_policy.select(priority_keys)
            if selected_key is None:
                break

            # Inspect the entry before reserving capacity.
            # Popping first would lose the request if reservation fails.
            # peek → reserve → pop → release
            entry = self._queue.peek(selected_key)
            if entry is None:
                break

            # Skip a release future that already completed or was cancelled.
            # Continue with the next request instead.
            # Calling set_result on a completed future raises InvalidStateError.
            if entry.release_future.done():
                self._queue.pop(selected_key, QueueOutcome.CANCELED)
                continue

            if entry.deadline is not None and entry.deadline <= time.monotonic():
                self._queue.pop(selected_key, QueueOutcome.TIMED_OUT)
                entry.release_future.set_exception(QueueTimeoutError())
                continue

            if not self._saturation_detector.reserve_dispatch(entry.request_id):
                break

            self._queue.pop(selected_key, QueueOutcome.RELEASED)
            entry.release_future.set_result(None)
            self._priority_policy.record_release(entry.priority)
            released_count += 1

        return released_count
