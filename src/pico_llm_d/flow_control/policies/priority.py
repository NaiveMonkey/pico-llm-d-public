"""
Aging: raise priority over time.
Weighted round robin: allocate a share to each priority.
Burst limit: bound consecutive high-priority releases.
Reserved capacity: protect capacity for low-priority requests.
"""

from pico_llm_d.flow_control.entry import FlowKey


class PriorityPolicy:
    def __init__(self, max_interactive_burst: int = 5):
        if max_interactive_burst <= 0:
            raise ValueError("max_interactive_burst must be positive")

        self._max_interactive_burst = max_interactive_burst
        self.interactive_streak = 0

    def select(self, flow_keys: list[FlowKey]) -> list[FlowKey]:
        if not flow_keys:
            return []

        interactive_keys = [key for key in flow_keys if key.priority == 0]
        batch_keys = [key for key in flow_keys if key.priority == 1]

        if self.interactive_streak < self._max_interactive_burst:
            return interactive_keys or batch_keys
        else:
            return batch_keys or interactive_keys

    def record_release(self, priority: int):
        if priority == 0:
            self.interactive_streak += 1
        elif priority == 1:
            self.interactive_streak = 0
