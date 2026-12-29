from enum import StrEnum


class SequenceStatus(StrEnum):
    FIRST = "first"
    CONTIGUOUS = "contiguous"
    DUPLICATE = "duplicate"
    GAP = "gap"
    RESET = "reset"


class SequenceTracker:
    def __init__(self):
        self._last_sequence: int | None = None

    def observe(self, sequence: int) -> SequenceStatus:
        previous = self._last_sequence
        self._last_sequence = sequence

        if previous is None:
            return SequenceStatus.FIRST

        if sequence == previous:
            return SequenceStatus.DUPLICATE

        if sequence == previous + 1:
            return SequenceStatus.CONTIGUOUS

        if sequence > previous + 1:
            return SequenceStatus.GAP

        return SequenceStatus.RESET

    def reset(self):
        self._last_sequence = None
