from dataclasses import dataclass

from pico_llm_d.data_layer.worker import Worker


@dataclass(frozen=True)
class SchedulingResult:
    target_worker: Worker
    prefill_worker: Worker | None = None

    @property
    def is_disaggregated(self) -> bool:
        return self.prefill_worker is not None
