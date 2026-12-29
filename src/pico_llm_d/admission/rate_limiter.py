import time
from collections import deque, defaultdict


class TenantRateLimiter:
    def __init__(self, max_requests: int, window_seconds: float):
        if max_requests <= 0:
            raise ValueError("max_requests must be positive")

        if window_seconds <= 0:
            raise ValueError("window_seconds must be positive")

        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self.requests: dict[str, deque[float]] = defaultdict(deque)

    def try_acquire(self, tenant_id: str) -> tuple[bool, float | None]:
        now = time.monotonic()
        timestamps = self.requests[tenant_id]

        while timestamps and now - timestamps[0] >= self.window_seconds:
            timestamps.popleft()

        if len(timestamps) >= self.max_requests:
            retry_after = timestamps[0] + self.window_seconds - now
            return False, retry_after

        timestamps.append(now)

        return True, None
