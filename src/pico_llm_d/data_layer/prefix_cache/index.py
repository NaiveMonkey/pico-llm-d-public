class KVBlockIndex:

    def __init__(self):
        self._engine_to_request: dict[tuple[str, int], str] = {}
        self._request_to_workers: dict[str, dict[str, int]] = {}

    def add(
            self,
            worker_id: str,
            engine_keys: tuple[int, ...],
            request_keys: tuple[str, ...],
    ):
        if len(engine_keys) != len(request_keys):
            raise ValueError("engine_keys and request_keys must have same length")

        for engine_key, request_key in zip(engine_keys, request_keys):
            existing_key = self._engine_to_request.get((worker_id, engine_key))

            if existing_key is not None and existing_key == request_key:
                continue

            if existing_key is not None and existing_key != request_key:
                raise ValueError("conflicting engine key mapping")

            self._engine_to_request[(worker_id, engine_key)] = request_key
            workers = self._request_to_workers.setdefault(request_key, {})
            workers[worker_id] = workers.get(worker_id, 0) + 1

    def get_request_key(
            self,
            worker_id: str,
            engine_key: int
    ) -> str | None:
        return self._engine_to_request.get((worker_id, engine_key), None)

    def lookup(self, request_key: str) -> set[str]:
        return set(
            self._request_to_workers.get(request_key, dict())
        )

    def evict(
            self,
            worker_id: str,
            engine_keys: tuple[int, ...],
    ) -> int:
        removed = 0
        for engine_key in engine_keys:
            request_key = self._engine_to_request.pop((worker_id, engine_key), None)

            if request_key is None:
                continue

            removed += 1
            workers = self._request_to_workers[request_key]
            workers[worker_id] -= 1

            if workers[worker_id] == 0:
                del workers[worker_id]

            if not workers:
                del self._request_to_workers[request_key]

        return removed

    def clear(self, worker_id: str):
        engine_keys = tuple(
            engine_key
            for w_id, engine_key in self._engine_to_request.keys()
            if w_id == worker_id
        )

        self.evict(worker_id, engine_keys)
