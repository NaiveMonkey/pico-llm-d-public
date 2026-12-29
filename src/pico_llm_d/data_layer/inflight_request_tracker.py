from pico_llm_d.data_layer.worker import WorkerRole


class InflightRequestTracker:
    def __init__(self):
        self._requests: dict[str, dict[WorkerRole, str]] = {}  # request_id → worker_id
        self._worker_counts: dict[str, int] = {}  # worker_id → inflight_count

    def register(self, request_id: str, worker_id: str) -> bool:
        if request_id in self._requests:
            return False

        self._requests[request_id] = {WorkerRole.COLOCATED: worker_id}
        self._worker_counts[worker_id] = self._worker_counts.get(worker_id, 0) + 1
        return True

    def release(self, request_id: str):
        if request_id not in self._requests:
            return

        roles = list(self._requests[request_id].keys())

        for role in roles:
            self.release_leg(request_id, role)

    def get_count(self, worker_id: str) -> int:
        return self._worker_counts.get(worker_id, 0)

    def get_total_count(self) -> int:
        return len(self._requests)

    def try_reserve(
            self,
            request_id: str,
            targets: dict[WorkerRole, str],
            max_inflight_requests: int,
    ) -> bool:
        if request_id in self._requests:
            return False

        if not targets:
            return False

        worker_ids = list(targets.values())

        if len(worker_ids) != len(set(worker_ids)):
            return False

        for worker_id in worker_ids:
            if self.get_count(worker_id) >= max_inflight_requests:
                return False

        self._requests[request_id] = targets.copy()

        for worker_id in worker_ids:
            self._worker_counts[worker_id] = self.get_count(worker_id) + 1

        return True

    def release_leg(
            self,
            request_id: str,
            role: WorkerRole,
    ):
        if request_id not in self._requests:
            return

        if self._requests[request_id].get(role) is None:
            return

        worker_id = self._requests[request_id].pop(role)

        self._worker_counts[worker_id] -= 1

        if self._worker_counts[worker_id] == 0:
            del self._worker_counts[worker_id]

        if not self._requests[request_id]:
            del self._requests[request_id]
