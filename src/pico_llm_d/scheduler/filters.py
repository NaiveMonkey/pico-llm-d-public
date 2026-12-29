import logging

from pico_llm_d.scheduler.candidate import SchedulingCandidate

logger = logging.getLogger(__name__)


class EligibilityFilter:

    def __init__(
            self,
            max_snapshot_age_seconds: float,
            max_kv_cache_usage: float,
            max_inflight_requests: int
    ):
        if max_snapshot_age_seconds <= 0:
            raise ValueError("max_snapshot_age_seconds must be positive")

        if not 0 < max_kv_cache_usage <= 1:
            raise ValueError("max_kv_cache_usage must be in (0, 1]")

        if max_inflight_requests <= 0:
            raise ValueError("max_inflight_requests must be positive")

        self._max_snapshot_age_seconds = max_snapshot_age_seconds
        self._max_kv_cache_usage = max_kv_cache_usage
        self._max_inflight_requests = max_inflight_requests

    @property
    def max_inflight_requests(self) -> int:
        return self._max_inflight_requests

    def filter(self, candidates: list[SchedulingCandidate]) -> list[SchedulingCandidate]:
        eligible_candidates = []
        for candidate in candidates:
            if candidate.snapshot is None:
                self._log_exclusion(candidate, "missing_snapshot")
                continue

            if candidate.snapshot.is_stale(self._max_snapshot_age_seconds):
                self._log_exclusion(candidate, "stale_snapshot")
                continue

            if self._max_kv_cache_usage <= candidate.snapshot.kv_cache_usage:
                self._log_exclusion(candidate, "kv_capacity_exhausted")
                continue

            if self._max_inflight_requests <= candidate.inflight_count:
                self._log_exclusion(candidate, "inflight_capacity_exhausted")
                continue

            eligible_candidates.append(candidate)

        return eligible_candidates

    def _log_exclusion(self, candidate: SchedulingCandidate, reason: str):
        logger.debug(
            "scheduling_candidate_excluded worker_id=%s reason=%s",
            candidate.worker.id,
            reason,
        )
