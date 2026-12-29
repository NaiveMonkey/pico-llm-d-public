import logging
import time
from dataclasses import replace

from pico_llm_d.config import DeploymentMode
from pico_llm_d.data_layer.inflight_request_tracker import InflightRequestTracker
from pico_llm_d.data_layer.prefix_cache.match_info import PrefixCacheMatchInfo
from pico_llm_d.data_layer.prefix_cache.prefix_matcher import PrefixMatcher
from pico_llm_d.data_layer.worker import Worker, WorkerRole
from pico_llm_d.data_layer.worker_registry import WorkerRegistry
from pico_llm_d.data_layer.worker_snapshot_store import WorkerSnapshotStore
from pico_llm_d.observability.scheduler_metrics import SchedulerMetrics
from pico_llm_d.request_handler.exceptions import NoAvailableWorkerError
from pico_llm_d.scheduler.candidate import SchedulingCandidate
from pico_llm_d.scheduler.filters import EligibilityFilter
from pico_llm_d.scheduler.picker import MaxScorePicker
from pico_llm_d.scheduler.result import SchedulingResult
from pico_llm_d.scheduler.scorers import Scorer

logger = logging.getLogger(__name__)


class Scheduler:

    def __init__(
            self,
            worker_registry: WorkerRegistry,
            snapshot_store: WorkerSnapshotStore,
            inflight_tracker: InflightRequestTracker,
            eligibility_filter: EligibilityFilter,
            prefix_matcher: PrefixMatcher,
            scorer: Scorer,
            picker: MaxScorePicker,
            metrics: SchedulerMetrics,
            block_size: int = 16,
            deployment_mode: DeploymentMode = DeploymentMode.COLOCATED,
            decode_scorer: Scorer | None = None
    ):
        if (
                deployment_mode == DeploymentMode.DISAGGREGATED
                and decode_scorer is None
        ):
            raise ValueError(
                "decode_scorer is required in disaggregated mode"
            )

        self._worker_registry = worker_registry
        self._snapshot_store = snapshot_store
        self._inflight_tracker = inflight_tracker
        self._eligibility_filter = eligibility_filter
        self._prefix_matcher = prefix_matcher
        self._scorer = scorer
        self._picker = picker
        self._metrics = metrics
        self._block_size = block_size
        self._deployment_mode = deployment_mode
        self._decode_scorer = decode_scorer

    def schedule(
            self,
            request_id: str,
            request_keys: tuple[str, ...] | None = None
    ) -> SchedulingResult:
        started_at = time.monotonic()
        self._metrics.record_attempt()
        failure_reason = "internal_error"
        phase = (
            "select_colocated"
            if self._deployment_mode == DeploymentMode.COLOCATED
            else "select_decode"
        )

        try:
            if self._deployment_mode == DeploymentMode.COLOCATED:
                worker = self._select_worker(
                    request_id=request_id,
                    role=WorkerRole.COLOCATED,
                    scorer=self._scorer,
                    request_keys=request_keys,
                )

                result = SchedulingResult(
                    target_worker=worker
                )

                targets = {
                    WorkerRole.COLOCATED: worker.id,
                }

            else:
                assert self._decode_scorer is not None

                decode_worker = self._select_worker(
                    request_id=request_id,
                    role=WorkerRole.DECODE,
                    scorer=self._decode_scorer,
                )

                phase = "select_prefill"

                prefill_worker = self._select_worker(
                    request_id=request_id,
                    role=WorkerRole.PREFILL,
                    scorer=self._scorer,
                    request_keys=request_keys,
                )

                result = SchedulingResult(
                    target_worker=decode_worker,
                    prefill_worker=prefill_worker,
                )

                targets = {
                    WorkerRole.PREFILL: prefill_worker.id,
                    WorkerRole.DECODE: decode_worker.id,
                }

            phase = (
                "reserve_single"
                if self._deployment_mode == DeploymentMode.COLOCATED
                else "reserve_pair"
            )

            is_reserved = self._inflight_tracker.try_reserve(
                request_id=request_id,
                targets=targets,
                max_inflight_requests=(
                    self._eligibility_filter.max_inflight_requests
                ),
            )

            if not is_reserved:
                raise NoAvailableWorkerError("reservation_failed")

        except Exception as exc:
            if isinstance(exc, NoAvailableWorkerError):
                failure_reason = exc.reason

            self._metrics.record_failure(
                duration=time.monotonic() - started_at,
                reason=failure_reason,
                phase=phase,
            )
            raise

        else:
            logger.debug(
                "scheduling_selected request_id=%s targets=%s "
                "total_inflight=%d",
                request_id,
                targets,
                self._inflight_tracker.get_total_count(),
            )

            self._metrics.record_success(
                duration=time.monotonic() - started_at,
                targets=targets,
            )
            return result

    def release(self, request_id: str):
        self._inflight_tracker.release(request_id)

        logger.debug(
            "inflight_released request_id=%s total=%d",
            request_id,
            self._inflight_tracker.get_total_count(),
        )

    def release_leg(
            self,
            request_id: str,
            role: WorkerRole,
    ):
        self._inflight_tracker.release_leg(request_id, role)

        logger.debug(
            "scheduler_leg_released request_id=%s role=%s",
            request_id,
            role.value,
        )

    def _select_worker(
            self,
            request_id: str,
            role: WorkerRole,
            scorer: Scorer,
            request_keys: tuple[str, ...] | None = None,
    ) -> Worker:
        candidates = self._build_candidates(role)

        logger.debug(
            "scheduling_candidates request_id=%s role=%s candidate_count=%d",
            request_id,
            role,
            len(candidates),
        )

        for candidate in candidates:
            logger.debug(
                "scheduling_candidate request_id=%s worker_id=%s "
                "snapshot=%s inflight_count=%d",
                request_id,
                candidate.worker.id,
                candidate.snapshot,
                candidate.inflight_count,
            )

        self._metrics.record_candidates_before_filter(len(candidates))

        eligible_candidates = self._eligibility_filter.filter(candidates)

        logger.debug(
            "scheduling_eligible_candidates request_id=%s role=%s eligible_count=%d",
            request_id,
            role,
            len(eligible_candidates),
        )

        self._metrics.record_candidates_after_filter(len(eligible_candidates))

        if not eligible_candidates:
            raise NoAvailableWorkerError("all_filtered")

        if request_keys is not None:
            matched_blocks = self._prefix_matcher.match(
                request_keys=request_keys,
                worker_ids=set(c.worker.id for c in eligible_candidates),
            )

            eligible_candidates = [
                replace(
                    candidate,
                    prefix_match_info=PrefixCacheMatchInfo(
                        matched_blocks=matched_blocks[candidate.worker.id],
                        total_blocks=len(request_keys),
                        block_size=self._block_size
                    )
                )
                for candidate in eligible_candidates
            ]

        scores = scorer.score(eligible_candidates)

        logger.debug(
            "scheduling_scores request_id=%s role=%s scores=%s",
            request_id,
            role,
            scores,
        )

        worker_id = self._picker.pick(scores)

        if worker_id is None:
            raise NoAvailableWorkerError("no_worker_selected")

        selected_candidate = next(
            (
                candidate
                for candidate in eligible_candidates
                if candidate.worker.id == worker_id
            ),
            None,
        )

        if selected_candidate is None:
            raise RuntimeError(f"Unknown selected worker: {worker_id}")

        return selected_candidate.worker

    def _build_candidates(self, role: WorkerRole) -> list[SchedulingCandidate]:
        candidates = []
        workers = self._worker_registry.get_by_role(role)

        for worker in workers:
            candidates.append(
                SchedulingCandidate(
                    worker=worker,
                    snapshot=self._snapshot_store.get(worker.id),
                    inflight_count=self._inflight_tracker.get_count(worker.id)
                )
            )

        return candidates
