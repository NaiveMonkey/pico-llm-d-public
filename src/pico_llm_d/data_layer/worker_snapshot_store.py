# Store and retrieve snapshots.
from pico_llm_d.data_layer.worker_snapshot import WorkerSnapshot


class WorkerSnapshotStore:
    def __init__(self):
        self.snapshots: dict[str, WorkerSnapshot] = {}

    def update(self, snapshot: WorkerSnapshot):
        self.snapshots[snapshot.worker_id] = snapshot

    def get(self, worker_id: str) -> WorkerSnapshot | None:
        return self.snapshots.get(worker_id)

    def get_all(self) -> list[WorkerSnapshot]:
        return list(self.snapshots.values())

    def remove(self, worker_id: str):
        self.snapshots.pop(worker_id, None)
