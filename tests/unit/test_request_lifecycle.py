import pytest

from pico_llm_d.observability.metrics import GatewayMetrics
from pico_llm_d.request_handler.context import RequestStatus
from pico_llm_d.request_handler.lifecycle import RequestLifecycle


@pytest.fixture
def metrics():
    return GatewayMetrics()


@pytest.fixture
def lifecycle(metrics):
    return RequestLifecycle(metrics.request)


@pytest.mark.parametrize(
    "status",
    [
        RequestStatus.COMPLETED,
        RequestStatus.FAILED,
        RequestStatus.TIMED_OUT,
        RequestStatus.CANCELED,
    ],
)
def test_dispatch_duration_recorded_after_dispatch(
        lifecycle,
        metrics,
        status,
):
    context = lifecycle.start()

    lifecycle.mark_queued(context)
    lifecycle.mark_dispatched(context, "worker-1")
    lifecycle.finish(context, status)

    registry = metrics.registry
    labels = {"status": status.value}

    assert registry.get_sample_value(
        "pico_llm_d_dispatch_duration_seconds_count",
        labels,
    ) == 1

    assert registry.get_sample_value(
        "pico_llm_d_dispatch_duration_seconds_sum",
        labels,
    ) == context.dispatch_duration_seconds


@pytest.mark.parametrize(
    ("queued", "status"),
    [
        (False, RequestStatus.FAILED),
        (True, RequestStatus.TIMED_OUT),
        (True, RequestStatus.CANCELED),
    ],
)
def test_dispatch_duration_not_recorded_before_dispatch(
        lifecycle,
        metrics,
        queued,
        status,
):
    context = lifecycle.start()

    if queued:
        lifecycle.mark_queued(context)

    lifecycle.finish(context, status)

    registry = metrics.registry
    labels = {"status": status.value}

    assert context.dispatch_duration_seconds is None

    assert registry.get_sample_value(
        "pico_llm_d_dispatch_duration_seconds_count",
        labels,
    ) is None

    assert registry.get_sample_value(
        "pico_llm_d_request_duration_seconds_count",
        labels,
    ) == 1


def test_dispatch_duration_recorded_only_once(
        lifecycle,
        metrics,
):
    context = lifecycle.start()

    lifecycle.mark_queued(context)
    lifecycle.mark_dispatched(context, "worker-1")

    lifecycle.finish(context, RequestStatus.COMPLETED)
    lifecycle.finish(context, RequestStatus.COMPLETED)

    assert metrics.registry.get_sample_value(
        "pico_llm_d_dispatch_duration_seconds_count",
        {"status": "completed"},
    ) == 1


def test_terminal_log_includes_priority_and_queue_wait(lifecycle, caplog):
    caplog.set_level("INFO")
    context = lifecycle.start(priority=1)
    lifecycle.mark_queued(context)
    context.queue_wait_seconds = 0.012
    lifecycle.finish(context, RequestStatus.TIMED_OUT)
    assert f"request_finished request_id={context.request_id} " in caplog.text
    assert "queue_wait_ms=12.000" in caplog.text
    assert "priority=1" in caplog.text
