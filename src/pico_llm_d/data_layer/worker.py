from dataclasses import dataclass
from enum import StrEnum


class WorkerRole(StrEnum):
    COLOCATED = "colocated"
    PREFILL = "prefill"
    DECODE = "decode"


@dataclass(frozen=True)
class Worker:
    id: str
    base_url: str
    role: WorkerRole = WorkerRole.COLOCATED
    kv_event_endpoint: str | None = None
    kv_event_bind: bool = False
