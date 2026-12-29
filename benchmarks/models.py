from dataclasses import dataclass


@dataclass(frozen=True)
class WorkloadSpec:
    name: str
    input_tokens: int
    output_tokens: int
    priority: int = 0
    prefix_group: str | None = None
    shared_prefix_tokens: int = 0


@dataclass(frozen=True)
class BenchmarkRequest:
    request_id: str
    workload_name: str
    prompt: str
    input_tokens: int
    output_tokens: int
    tenant_id: str
    priority: int


@dataclass
class BenchmarkResult:
    request_id: str
    workload_name: str
    target_output_tokens: int
    input_tokens: int
    status: int | None = None
    error: str | None = None
    latency: float | None = None
    ttft: float | None = None
    completion_tokens: int | None = None
    prompt_tokens: int | None = None
    cached_tokens: int | None = None
    tpot: float | None = None
    chunk_gaps: list[float] | None = None
