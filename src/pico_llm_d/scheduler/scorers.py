import logging
import math
from typing import Protocol

from pico_llm_d.scheduler.candidate import SchedulingCandidate

logger = logging.getLogger(__name__)


class Scorer(Protocol):

    def score(self, candidates: list[SchedulingCandidate]) -> dict[str, float]:
        ...


class LoadScorer:
    def score(self, candidates: list[SchedulingCandidate]) -> dict[str, float]:
        effective_loads: dict[str, int] = {}

        for candidate in candidates:
            if candidate.snapshot is None:
                raise ValueError("Candidate must have a snapshot")

            load = max(
                candidate.snapshot.running_requests + candidate.snapshot.waiting_requests,
                candidate.inflight_count
            )

            effective_loads[candidate.worker.id] = load

        if not effective_loads:
            return {}

        min_load = min(effective_loads.values())
        max_load = max(effective_loads.values())

        scores: dict[str, float] = {}

        for worker_id, load in effective_loads.items():
            if min_load == max_load:
                score = 1.0
            else:
                score = (max_load - load) / (max_load - min_load)

            scores[worker_id] = score

        return scores


class KVCacheScorer:

    def score(self, candidates: list[SchedulingCandidate]) -> dict[str, float]:
        scores: dict[str, float] = {}

        for candidate in candidates:
            if candidate.snapshot is None:
                raise ValueError("Candidate must have a snapshot")

            scores[candidate.worker.id] = 1.0 - candidate.snapshot.kv_cache_usage

        return scores


class PrefixCacheScorer:

    def score(self, candidates: list[SchedulingCandidate]) -> dict[str, float]:
        scores: dict[str, float] = {}
        for candidate in candidates:
            match_info = candidate.prefix_match_info
            if match_info is None:
                scores[candidate.worker.id] = 0.0
                continue

            if match_info.total_blocks == 0:
                scores[candidate.worker.id] = 0.0
                continue

            scores[candidate.worker.id] = match_info.matched_blocks / match_info.total_blocks

        return scores


class WeightedScorer:

    def __init__(self, scorers: list[tuple[Scorer, float]]):
        if any(
                weight < 0 or not math.isfinite(weight)
                for _, weight in scorers
        ):
            raise ValueError("Weight must be finite and non-negative")

        self._scorers = tuple(scorers)

    def score(self, candidates: list[SchedulingCandidate]) -> dict[str, float]:
        total_scores: dict[str, float] = {}

        for candidate in candidates:
            total_scores[candidate.worker.id] = 0.0

        for scorer, weight in self._scorers:
            scores = scorer.score(candidates)

            logger.debug(
                "scheduling_scorer_result scorer=%s weight=%s scores=%s",
                type(scorer).__name__,
                weight,
                scores,
            )

            for worker_id, score in scores.items():
                normalized_score = max(0.0, min(1.0, score))
                weighted_score = normalized_score * weight

                total_scores[worker_id] += weighted_score

                logger.debug(
                    "scheduling_score_contribution "
                    "scorer=%s worker_id=%s raw_score=%.4f "
                    "normalized_score=%.4f weight=%.4f "
                    "weighted_score=%.4f",
                    type(scorer).__name__,
                    worker_id,
                    score,
                    normalized_score,
                    weight,
                    weighted_score,
                )

        return total_scores
