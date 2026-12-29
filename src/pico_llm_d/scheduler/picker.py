class MaxScorePicker:

    def __init__(self):
        self._counter = 0

    def pick(self, scores: dict[str, float]) -> str | None:
        if not scores:
            return None

        max_score = max(scores.values())
        top_worker_ids = [worker_id for worker_id, score in scores.items() if score == max_score]
        top_worker_ids.sort()
        index = self._counter % len(top_worker_ids)
        self._counter += 1
        return top_worker_ids[index]
