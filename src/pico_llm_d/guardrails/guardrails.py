from dataclasses import dataclass


@dataclass(frozen=True)
class GuardDecision:
    allowed: bool
    status_code: int | None = None
    reason: str | None = None


class Guardrails:

    def __init__(self, allowed_models: set[str], max_output_tokens: int):
        self.allowed_models = allowed_models
        self.max_output_tokens = max_output_tokens

    def inspect(self, payload: dict) -> GuardDecision:
        if payload["model"] not in self.allowed_models:
            return GuardDecision(allowed=False, status_code=404, reason="model_not_allowed")

        max_tokens = payload.get("max_tokens")
        max_completion_tokens = payload.get("max_completion_tokens")
        if max_tokens is not None and max_completion_tokens is not None:
            return GuardDecision(allowed=False, status_code=400, reason="conflicting_output_token_limits")

        limit = max_completion_tokens if max_completion_tokens is not None else max_tokens
        if limit is not None and limit > self.max_output_tokens:
            return GuardDecision(allowed=False, status_code=400, reason="max_output_tokens_exceeded")

        return GuardDecision(allowed=True)
