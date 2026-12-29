from dataclasses import dataclass
from enum import StrEnum


class OverflowAction(StrEnum):
    STAY = "stay"
    LEAVE = "leave"


@dataclass(frozen=True)
class OverflowDecision:
    action: OverflowAction
    reason: str
    target_model: str | None = None
