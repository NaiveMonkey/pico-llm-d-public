from dataclasses import dataclass

import httpx

from pico_llm_d.data_layer.worker import WorkerRole


@dataclass(frozen=True)
class StreamTiming:
    role: WorkerRole
    started_at: float


@dataclass
class DispatchResult:
    response: httpx.Response
    stream_timing: StreamTiming | None = None
