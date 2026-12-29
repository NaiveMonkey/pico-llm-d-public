from pico_llm_d.admission.controller import AdmissionDecision
from pico_llm_d.guardrails.guardrails import GuardDecision


class NoAvailableWorkerError(Exception):
    def __init__(self, reason: str = "no_available_worker"):
        self.reason = reason
        super().__init__(reason)


class GuardRejectedError(Exception):
    def __init__(self, decision: GuardDecision):
        if (
                decision.allowed
                or decision.reason is None
                or decision.status_code is None
        ):
            raise ValueError("Invalid guard rejection decision")
        self.reason: str = decision.reason
        self.status_code: int = decision.status_code

        super().__init__(decision.reason)


class AdmissionRejectedError(Exception):
    def __init__(self, decision: AdmissionDecision):
        if (
                decision.allowed
                or decision.reason is None
                or decision.status_code is None
        ):
            raise ValueError("Invalid admission rejection decision")
        self.reason: str = decision.reason
        self.status_code: int = decision.status_code
        self.retry_after: float | None = decision.retry_after

        super().__init__(decision.reason)
