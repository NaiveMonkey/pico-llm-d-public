from pico_llm_d.data_layer.worker import Worker, WorkerRole


class WorkerRegistry:

    def __init__(self):
        self._workers: dict[str, Worker] = {}

    def register(self, worker: Worker):
        self._workers[worker.id] = worker

    def unregister(self, worker_id: str):
        self._workers.pop(worker_id, None)

    def get(self, worker_id: str) -> Worker | None:
        return self._workers.get(worker_id)

    def get_all(self) -> list[Worker]:
        return list(self._workers.values())

    def get_by_role(self, role: WorkerRole) -> list[Worker]:
        return [worker for worker in self._workers.values() if worker.role == role]
