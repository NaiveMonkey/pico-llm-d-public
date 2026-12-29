from pico_llm_d.admission.rate_limiter import TenantRateLimiter
from pico_llm_d.overflow.decision import OverflowDecision, OverflowAction


class OverflowPolicy:

    def __init__(
            self,
            enabled: bool,
            model_mapping: dict[str, str],
            rate_limiter: TenantRateLimiter
    ):
        self._enabled = enabled
        self._model_mapping = dict(model_mapping)
        self._rate_limiter = rate_limiter

    def evaluate(
            self,
            tenant_id: str,
            model: str,
            status_code: int,
            reason: str,
            response_started: bool = False,
            already_attempted: bool = False,
    ) -> OverflowDecision:
        if response_started:
            return OverflowDecision(
                action=OverflowAction.STAY,
                reason="response_already_started",
            )

        if already_attempted:
            return OverflowDecision(
                action=OverflowAction.STAY,
                reason="overflow_already_attempted",
            )

        if reason == "slice_oom":
            return OverflowDecision(
                action=OverflowAction.STAY,
                reason="slice_oom_protected",
            )

        if status_code not in {503, 529}:
            return OverflowDecision(
                action=OverflowAction.STAY,
                reason="status_not_eligible"
            )

        if not self._enabled:
            return OverflowDecision(
                action=OverflowAction.STAY,
                reason="overflow_disabled"
            )

        if model not in self._model_mapping:
            return OverflowDecision(
                action=OverflowAction.STAY,
                reason="model_not_mapped"
            )

        allowed, _ = self._rate_limiter.try_acquire(tenant_id)

        if not allowed:
            return OverflowDecision(
                action=OverflowAction.STAY,
                reason="overflow_rate_limited"
            )

        return OverflowDecision(
            action=OverflowAction.LEAVE,
            reason="overflow_allowed",
            target_model=self._model_mapping[model],
        )
