# Store, inspect and remove queued requests.
from collections import deque, defaultdict

from pico_llm_d.flow_control.entry import FlowKey, QueueEntry, QueueOutcome


class RequestQueue:
    def __init__(self):
        self.flows: dict[FlowKey, deque[QueueEntry]] = defaultdict(deque)

    def enqueue(self, entry: QueueEntry):
        entry.mark_enqueued()
        self.flows[entry.flow_key].append(entry)

    def peek(self, key: FlowKey) -> QueueEntry | None:
        if key not in self.flows:
            return None

        return self.flows[key][0]

    def pop(self, key: FlowKey, outcome: QueueOutcome) -> QueueEntry | None:
        if key not in self.flows:
            return None

        entry = self.flows[key].popleft()
        entry.mark_removed(outcome)
        if not self.flows[key]:
            del self.flows[key]

        return entry

    def get_flow_keys(self) -> list[FlowKey]:
        return list(self.flows.keys())

    def remove(self, request_id: str, outcome: QueueOutcome) -> QueueEntry | None:
        for key, entries in self.flows.items():
            for entry in entries:
                if entry.request_id == request_id:
                    entries.remove(entry)
                    entry.mark_removed(outcome)

                    if not entries:
                        del self.flows[key]

                    return entry
        return None

    def size(self) -> int:
        return sum(len(entries) for entries in self.flows.values())

    def is_empty(self) -> bool:
        return not self.flows
