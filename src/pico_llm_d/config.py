import os
import re
from enum import StrEnum
from pathlib import Path
from typing import Annotated, Self

from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    HttpUrl,
    NonNegativeFloat,
    PositiveFloat,
    PositiveInt,
    ValidationError,
    model_validator,
)

from pico_llm_d.data_layer.worker import WorkerRole


class DeploymentMode(StrEnum):
    COLOCATED = "colocated"
    DISAGGREGATED = "disaggregated"


class _Config(BaseModel):
    model_config = ConfigDict(
        strict=True, extra="forbid", allow_inf_nan=False, str_strip_whitespace=True
    )


Name = Annotated[str, Field(min_length=1)]


def _base_url(url: HttpUrl) -> HttpUrl:
    if url.query is not None or url.fragment is not None:
        raise ValueError("An HTTP base URL cannot contain a query or fragment")
    return url


BaseUrl = Annotated[HttpUrl, AfterValidator(_base_url)]


class DeploymentConfig(_Config):
    mode: DeploymentMode
    kv_connector: Name | None = None


class ModelConfig(_Config):
    id: Name
    render_base_url: BaseUrl


class EngineConfig(_Config):
    """Desired settings shared by all workers, not observed engine capacity."""

    block_size: PositiveInt
    max_model_len: PositiveInt | None = None
    max_num_seqs: PositiveInt | None = None
    max_num_batched_tokens: PositiveInt | None = None
    kv_cache_memory_bytes: PositiveInt | None = None
    tensor_parallel_size: PositiveInt | None = None
    dtype: Name | None = None
    quantization: Name | None = None


class WorkerConfig(_Config):
    id: Name
    role: WorkerRole
    base_url: BaseUrl
    kv_event_endpoint: Name | None = None
    kv_event_bind: bool = False

    @model_validator(mode="after")
    def validate_kv_event_bind(self) -> Self:
        if self.kv_event_bind:
            port = re.fullmatch(r"tcp://127\.0\.0\.1:([1-9][0-9]{0,4})", self.kv_event_endpoint or "")
            if not port or int(port[1]) > 65535:
                raise ValueError("kv_event_bind requires tcp://127.0.0.1:<port> with port 1–65535")
        return self


class RoutingConfig(_Config):
    load_weight: NonNegativeFloat
    kv_cache_weight: NonNegativeFloat
    prefix_cache_weight: NonNegativeFloat
    max_inflight_requests: PositiveInt
    max_snapshot_age_seconds: PositiveFloat


class RateLimitConfig(_Config):
    max_requests: PositiveInt
    window_seconds: PositiveFloat


class AdmissionConfig(_Config):
    tenant_rate_limit: RateLimitConfig
    max_kv_cache_usage: float = Field(gt=0, le=1)


class FlowControlConfig(_Config):
    max_concurrency: PositiveInt
    max_queue_size: PositiveInt
    queue_timeout_seconds: PositiveFloat
    max_interactive_burst: PositiveInt


class OverflowConfig(_Config):
    enabled: bool
    model_mapping: dict[Name, Name]
    rate_limit: RateLimitConfig


class GatewayConfig(_Config):
    deployment: DeploymentConfig
    model: ModelConfig
    engine: EngineConfig
    workers: list[WorkerConfig]
    max_output_tokens: PositiveInt
    routing: RoutingConfig
    admission: AdmissionConfig
    flow_control: FlowControlConfig
    overflow: OverflowConfig

    @model_validator(mode="after")
    def validate_worker_layout(self) -> Self:
        if len({worker.id for worker in self.workers}) != len(self.workers):
            raise ValueError("Worker IDs must be unique")
        roles = {worker.role for worker in self.workers}
        required = (
            {WorkerRole.COLOCATED}
            if self.deployment.mode == DeploymentMode.COLOCATED
            else {WorkerRole.PREFILL, WorkerRole.DECODE}
        )
        if roles != required:
            raise ValueError(
                f"{self.deployment.mode} mode requires exactly these worker roles: "
                + ", ".join(sorted(required))
            )
        return self


def load_config(path: str | Path | None = None) -> GatewayConfig:
    """Load an explicit path, PICO_CONFIG, or the packaged local Metal profile."""
    if path is None:
        path = os.environ.get(
            "PICO_CONFIG", Path(__file__).with_name("local-metal.json")
        )
    path = Path(path)
    try:
        return GatewayConfig.model_validate_json(path.read_bytes())
    except (OSError, ValidationError) as exc:
        raise ValueError(
            f"Cannot load Gateway configuration from {path}: {exc}"
        ) from exc
