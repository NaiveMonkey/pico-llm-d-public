import pytest

from pico_llm_d.guardrails.guardrails import Guardrails


@pytest.mark.parametrize("field", ["max_tokens", "max_completion_tokens"])
def test_configured_output_limit(field):
    guard = Guardrails({"test-model"}, max_output_tokens=128)
    assert guard.inspect({"model": "test-model", field: 128}).allowed
    decision = guard.inspect({"model": "test-model", field: 129})
    assert not decision.allowed
    assert decision.status_code == 400
    assert decision.reason == "max_output_tokens_exceeded"


@pytest.mark.parametrize("other", [128, 256, 4097])
def test_two_output_limits_are_ambiguous(other):
    guard = Guardrails({"test-model"}, max_output_tokens=4096)
    decision = guard.inspect(
        {"model": "test-model", "max_tokens": 128, "max_completion_tokens": other}
    )
    assert not decision.allowed
    assert decision.status_code == 400
    assert decision.reason == "conflicting_output_token_limits"
