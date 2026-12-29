from pico_llm_d.data_layer.prefix_cache.index import KVBlockIndex


class PrefixMatcher:

    def __init__(self, index: KVBlockIndex):
        self._index = index

    def match(self, request_keys: tuple[str, ...], worker_ids: set[str]) -> dict[str, int]:
        matches = {worker_id: 0 for worker_id in worker_ids}
        active_workers = worker_ids.copy()

        for request_key in request_keys:
            cached_workers = self._index.lookup(request_key)
            active_workers &= cached_workers

            if not active_workers:
                break

            for worker in active_workers:
                matches[worker] += 1

        return matches
