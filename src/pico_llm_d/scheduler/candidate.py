from dataclasses import dataclass

from pico_llm_d.data_layer.prefix_cache.match_info import PrefixCacheMatchInfo
from pico_llm_d.data_layer.worker import Worker
from pico_llm_d.data_layer.worker_snapshot import WorkerSnapshot


@dataclass(frozen=True)
class SchedulingCandidate:
    worker: Worker
    snapshot: WorkerSnapshot | None
    inflight_count: int
    prefix_match_info: PrefixCacheMatchInfo | None = None
