# Extract worker signals from Prometheus text.
from dataclasses import dataclass
from typing import Final

from prometheus_client.parser import text_string_to_metric_families

RUNNING_REQUESTS_METRIC: Final[str] = "vllm:num_requests_running"
WAITING_REQUESTS_METRIC: Final[str] = "vllm:num_requests_waiting"
KV_CACHE_USAGE_METRIC: Final[str] = "vllm:kv_cache_usage_perc"
PREFIX_CACHE_QUERIES_CREATED_METRIC: Final[str] = "vllm:prefix_cache_queries_created"
PREFIX_CACHE_QUERIES_TOTAL_METRIC: Final[str] = "vllm:prefix_cache_queries_total"


@dataclass(frozen=True)
class WorkerMetrics:
    running_requests: int
    waiting_requests: int
    kv_cache_usage: float
    prefix_cache_queries_created: float | None = None
    prefix_cache_queries_total: int | None = None


class MetricsParser:
    def parse(self, metrics_text: str) -> WorkerMetrics:
        metrics: dict[str, list[float]] = {
            RUNNING_REQUESTS_METRIC: [],
            WAITING_REQUESTS_METRIC: [],
            KV_CACHE_USAGE_METRIC: [],
        }
        prefix_cache_queries_created: float | None = None
        prefix_cache_queries_total: int | None = None

        for family in text_string_to_metric_families(metrics_text):
            for sample in family.samples:
                if sample.name in (RUNNING_REQUESTS_METRIC, WAITING_REQUESTS_METRIC):
                    if sample.value < 0 or not float(sample.value).is_integer():
                        raise ValueError(f"Invalid {sample.name}: {sample.value}")

                    metrics[sample.name].append(sample.value)

                elif sample.name == KV_CACHE_USAGE_METRIC:
                    if not (0.0 <= sample.value <= 1.0):
                        raise ValueError(f"Invalid {sample.name}: {sample.value}")

                    metrics[sample.name].append(sample.value)

                elif sample.name == PREFIX_CACHE_QUERIES_CREATED_METRIC:
                    prefix_cache_queries_created = float(sample.value)

                elif sample.name == PREFIX_CACHE_QUERIES_TOTAL_METRIC:
                    if sample.value < 0 or not float(sample.value).is_integer():
                        raise ValueError(f"Invalid {sample.name}: {sample.value}")

                    prefix_cache_queries_total = int(sample.value)

        for name, values in metrics.items():
            if not values:
                raise ValueError(f"Missing required metric: {name}")

        return WorkerMetrics(
            running_requests=int(sum(metrics[RUNNING_REQUESTS_METRIC])),
            waiting_requests=int(sum(metrics[WAITING_REQUESTS_METRIC])),
            kv_cache_usage=max(metrics[KV_CACHE_USAGE_METRIC]),
            prefix_cache_queries_created=prefix_cache_queries_created,
            prefix_cache_queries_total=prefix_cache_queries_total,
        )
