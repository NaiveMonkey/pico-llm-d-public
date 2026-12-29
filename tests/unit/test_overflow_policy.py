import pytest

from pico_llm_d.admission.rate_limiter import TenantRateLimiter
from pico_llm_d.overflow.decision import OverflowAction
from pico_llm_d.overflow.policy import OverflowPolicy


@pytest.fixture
def policy() -> OverflowPolicy:
    return OverflowPolicy(
        enabled=True,
        model_mapping={
            "test-model": "fake-overflow-model",
        },
        rate_limiter=TenantRateLimiter(
            max_requests=2,
            window_seconds=60,
        ),
    )


@pytest.mark.parametrize("status_code", [503, 529])
def test_eligible_status_allows_overflow(policy, status_code):
    decision = policy.evaluate(
        tenant_id="tenant-a",
        model="test-model",
        status_code=status_code,
        reason="local_unavailable",
    )

    assert decision.action == OverflowAction.LEAVE
    assert decision.reason == "overflow_allowed"
    assert decision.target_model == "fake-overflow-model"


@pytest.mark.parametrize(
    "status_code",
    [400, 404, 429, 500, 504],
)
def test_ineligible_status_stays_local(policy, status_code):
    decision = policy.evaluate(
        tenant_id="tenant-a",
        model="test-model",
        status_code=status_code,
        reason="local_failure",
    )

    assert decision.action == OverflowAction.STAY
    assert decision.reason == "status_not_eligible"
    assert decision.target_model is None


@pytest.mark.parametrize(
    "overrides, expected_reason",
    [
        (
                {"reason": "slice_oom"},
                "slice_oom_protected",
        ),
        (
                {"response_started": True},
                "response_already_started",
        ),
        (
                {"already_attempted": True},
                "overflow_already_attempted",
        ),
        (
                {"model": "unknown-model"},
                "model_not_mapped",
        ),
    ],
)
def test_overflow_protection(
        policy,
        overrides,
        expected_reason,
):
    params = {
        "tenant_id": "tenant-a",
        "model": "test-model",
        "status_code": 503,
        "reason": "local_unavailable",
    }
    params.update(overrides)

    decision = policy.evaluate(**params)

    assert decision.action == OverflowAction.STAY
    assert decision.reason == expected_reason
    assert decision.target_model is None


def test_overflow_disabled():
    policy = OverflowPolicy(
        enabled=False,
        model_mapping={
            "test-model": "fake-overflow-model",
        },
        rate_limiter=TenantRateLimiter(
            max_requests=2,
            window_seconds=60,
        ),
    )

    decision = policy.evaluate(
        tenant_id="tenant-a",
        model="test-model",
        status_code=503,
        reason="local_unavailable",
    )

    assert decision.action == OverflowAction.STAY
    assert decision.reason == "overflow_disabled"
    assert decision.target_model is None


def test_overflow_rate_limit_and_tenant_isolation(policy):
    params = {
        "model": "test-model",
        "status_code": 503,
        "reason": "local_unavailable",
    }

    first = policy.evaluate(tenant_id="tenant-a", **params)
    second = policy.evaluate(tenant_id="tenant-a", **params)
    third = policy.evaluate(tenant_id="tenant-a", **params)

    assert first.action == OverflowAction.LEAVE
    assert second.action == OverflowAction.LEAVE

    assert third.action == OverflowAction.STAY
    assert third.reason == "overflow_rate_limited"
    assert third.target_model is None

    other_tenant = policy.evaluate(
        tenant_id="tenant-b",
        **params,
    )

    assert other_tenant.action == OverflowAction.LEAVE


def test_rejected_requests_do_not_consume_quota(policy):
    for _ in range(5):
        decision = policy.evaluate(
            tenant_id="tenant-a",
            model="test-model",
            status_code=429,
            reason="tenant_rate_limit_exceeded",
        )

        assert decision.action == OverflowAction.STAY

    for _ in range(2):
        decision = policy.evaluate(
            tenant_id="tenant-a",
            model="test-model",
            status_code=503,
            reason="no_available_worker",
        )

        assert decision.action == OverflowAction.LEAVE

    decision = policy.evaluate(
        tenant_id="tenant-a",
        model="test-model",
        status_code=503,
        reason="no_available_worker",
    )

    assert decision.action == OverflowAction.STAY
    assert decision.reason == "overflow_rate_limited"
