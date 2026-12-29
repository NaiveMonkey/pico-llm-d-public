# Check pool saturation and reserve release capacity.
class SaturationDetector:

    def __init__(self, max_concurrency):
        if max_concurrency <= 0:
            raise ValueError("max_concurrency must be positive")

        self._max_concurrency = max_concurrency
        self._active_requests: set[str] = set()

    def is_saturated(self) -> bool:
        return self._max_concurrency <= len(self._active_requests)

    def reserve_dispatch(self, request_id: str) -> bool:
        if request_id in self._active_requests or self.is_saturated():
            return False

        self._active_requests.add(request_id)
        return True

    def release_dispatch(self, request_id: str):
        self._active_requests.discard(request_id)

    def get_active_count(self) -> int:
        return len(self._active_requests)
