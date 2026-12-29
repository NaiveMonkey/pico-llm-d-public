from prometheus_client import CollectorRegistry

from pico_llm_d.observability.data_layer_metrics import DataLayerMetrics
from pico_llm_d.observability.flow_control_metrics import FlowControlMetrics
from pico_llm_d.observability.overflow_metrics import OverflowMetrics
from pico_llm_d.observability.request_metrics import RequestMetrics
from pico_llm_d.observability.scheduler_metrics import SchedulerMetrics


class GatewayMetrics:
    def __init__(self):
        self.registry = CollectorRegistry()
        self.request = RequestMetrics(self.registry)
        self.flow_control = FlowControlMetrics(self.registry)
        self.data_layer = DataLayerMetrics(self.registry)
        self.scheduler = SchedulerMetrics(self.registry)
        self.overflow = OverflowMetrics(self.registry)
