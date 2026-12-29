import pytest

from pico_llm_d.data_layer.metrics_parser import MetricsParser


def test_parse_metrics():
    METRICS_TEXT = """
    # TYPE vllm:num_requests_running gauge
    vllm:num_requests_running{engine="0"} 3.0
    vllm:num_requests_running{engine="1"} 5.0

    # TYPE vllm:num_requests_waiting gauge
    vllm:num_requests_waiting{engine="0"} 2.0
    vllm:num_requests_waiting{engine="1"} 4.0

    # TYPE vllm:kv_cache_usage_perc gauge
    vllm:kv_cache_usage_perc{engine="0"} 0.4
    vllm:kv_cache_usage_perc{engine="1"} 0.9
    """

    parser = MetricsParser()
    metrics = parser.parse(METRICS_TEXT)

    assert metrics.running_requests == 8
    assert metrics.waiting_requests == 6
    assert metrics.kv_cache_usage == 0.9


def test_parse_zero_metrics():
    METRICS_TEXT = """
    # TYPE vllm:num_requests_running gauge
    vllm:num_requests_running{engine="0"} 0.0
    vllm:num_requests_running{engine="1"} 0.0

    # TYPE vllm:num_requests_waiting gauge
    vllm:num_requests_waiting{engine="0"} 0.0
    vllm:num_requests_waiting{engine="1"} 0.0

    # TYPE vllm:kv_cache_usage_perc gauge
    vllm:kv_cache_usage_perc{engine="0"} 0.0
    vllm:kv_cache_usage_perc{engine="1"} 0.0
    """

    parser = MetricsParser()
    metrics = parser.parse(METRICS_TEXT)

    assert metrics.running_requests == 0
    assert metrics.waiting_requests == 0
    assert metrics.kv_cache_usage == 0.0


def test_missing_metric():
    METRICS_TEXT = """
    # TYPE vllm:num_requests_running gauge
    vllm:num_requests_running{engine="0"} 0.0
    vllm:num_requests_running{engine="1"} 0.0

    # TYPE vllm:kv_cache_usage_perc gauge
    vllm:kv_cache_usage_perc{engine="0"} 0.0
    vllm:kv_cache_usage_perc{engine="1"} 0.0
    """

    parser = MetricsParser()

    with pytest.raises(ValueError):
        parser.parse(METRICS_TEXT)


def test_invalid_metric_value():
    METRICS_TEXT = """
    # TYPE vllm:num_requests_running gauge
    vllm:num_requests_running{engine="0"} 1.5
    vllm:num_requests_running{engine="1"} 0.0

    # TYPE vllm:num_requests_waiting gauge
    vllm:num_requests_waiting{engine="0"} 0.0
    vllm:num_requests_waiting{engine="1"} 0.0

    # TYPE vllm:kv_cache_usage_perc gauge
    vllm:kv_cache_usage_perc{engine="0"} 0.0
    vllm:kv_cache_usage_perc{engine="1"} 0.0
    """

    parser = MetricsParser()
    with pytest.raises(ValueError):
        parser.parse(METRICS_TEXT)

    METRICS_TEXT = """
    # TYPE vllm:num_requests_running gauge
    vllm:num_requests_running{engine="0"} 0.0
    vllm:num_requests_running{engine="1"} 1.0

    # TYPE vllm:num_requests_waiting gauge
    vllm:num_requests_waiting{engine="0"} -1.0
    vllm:num_requests_waiting{engine="1"} 0.0

    # TYPE vllm:kv_cache_usage_perc gauge
    vllm:kv_cache_usage_perc{engine="0"} 0.0
    vllm:kv_cache_usage_perc{engine="1"} 0.0
    """
    with pytest.raises(ValueError):
        parser.parse(METRICS_TEXT)

    METRICS_TEXT = """
    # TYPE vllm:num_requests_running gauge
    vllm:num_requests_running{engine="0"} 0.0
    vllm:num_requests_running{engine="1"} 1.0

    # TYPE vllm:num_requests_waiting gauge
    vllm:num_requests_waiting{engine="0"} 0.0
    vllm:num_requests_waiting{engine="1"} 0.0

    # TYPE vllm:kv_cache_usage_perc gauge
    vllm:kv_cache_usage_perc{engine="0"} 0.5
    vllm:kv_cache_usage_perc{engine="1"} 1.01
    """

    with pytest.raises(ValueError):
        parser.parse(METRICS_TEXT)
