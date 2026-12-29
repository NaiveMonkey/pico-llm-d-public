import time
from dataclasses import dataclass


@dataclass(frozen=True)
class WorkerSnapshot:
    worker_id: str
    running_requests: int
    waiting_requests: int
    kv_cache_usage: float
    observed_at: float
    prefix_cache_queries_created: float | None = None
    prefix_cache_queries_total: int | None = None

    def is_stale(self, max_age_seconds: float) -> bool:
        age = time.monotonic() - self.observed_at
        return max_age_seconds <= age
