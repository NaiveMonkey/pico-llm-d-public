from dataclasses import dataclass

from pico_llm_d.admission.rate_limiter import TenantRateLimiter
from pico_llm_d.data_layer.worker_snapshot import WorkerSnapshot


@dataclass(frozen=True)
class AdmissionDecision:
    allowed: bool
    status_code: int | None = None
    reason: str | None = None
    retry_after: float | None = None


class AdmissionController:
    def __init__(
            self,
            rate_limiter: TenantRateLimiter,
            max_kv_cache_usage: float,
            max_snapshot_age_seconds: float = 3.0,
    ):
        self._rate_limiter = rate_limiter
        self._max_kv_cache_usage = max_kv_cache_usage
        self._max_snapshot_age_seconds = max_snapshot_age_seconds

    def should_shed(self, tenant_id: str, snapshots: list[WorkerSnapshot]) -> AdmissionDecision:
        fresh_workers = [
            snapshot
            for snapshot in snapshots
            if not snapshot.is_stale(self._max_snapshot_age_seconds)
        ]

        if not fresh_workers:
            return AdmissionDecision(allowed=False, status_code=503, reason="no_fresh_snapshot")

        has_capacity = any(
            snapshot.kv_cache_usage < self._max_kv_cache_usage
            for snapshot in fresh_workers
        )

        if not has_capacity:
            return AdmissionDecision(allowed=False, status_code=503, reason="kv_capacity_exhausted")

        allowed, retry_after = self._rate_limiter.try_acquire(tenant_id)

        if not allowed:
            return AdmissionDecision(
                allowed=False,
                status_code=429,
                reason="tenant_rate_limit_exceeded",
                retry_after=retry_after
            )

        return AdmissionDecision(allowed=True)
