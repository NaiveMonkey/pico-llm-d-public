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
        if isinstance(max_tokens, int) and max_tokens > self.max_output_tokens:
            return GuardDecision(allowed=False, status_code=400, reason="max_output_tokens_exceeded")

        return GuardDecision(allowed=True)
