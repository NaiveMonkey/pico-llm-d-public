import asyncio
import logging
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass

import httpx

from pico_llm_d.admission.controller import AdmissionController
from pico_llm_d.data_layer.prefix_cache.token_processor import TokenProcessor
from pico_llm_d.data_layer.prefix_cache.token_producer import TokenProducer
from pico_llm_d.data_layer.worker import WorkerRole
from pico_llm_d.data_layer.worker_snapshot_store import WorkerSnapshotStore
from pico_llm_d.dispatcher.dispatcher import Dispatcher
from pico_llm_d.dispatcher.exceptions import KVTransferMetadataError
from pico_llm_d.dispatcher.result import StreamTiming
from pico_llm_d.flow_control.controller import FlowController
from pico_llm_d.flow_control.exceptions import QueueFullError, QueueTimeoutError
from pico_llm_d.guardrails.guardrails import Guardrails
from pico_llm_d.observability.metrics import GatewayMetrics
from pico_llm_d.overflow.policy import OverflowPolicy
from pico_llm_d.request_handler.context import RequestContext, RequestStatus
from pico_llm_d.request_handler.exceptions import (
    AdmissionRejectedError,
    GuardRejectedError,
    NoAvailableWorkerError,
)
from pico_llm_d.request_handler.lifecycle import RequestLifecycle
from pico_llm_d.scheduler.scheduler import Scheduler

logger = logging.getLogger(__name__)


@dataclass
class RequestResult:
    context: RequestContext
    response: httpx.Response
    stream_timing: StreamTiming | None = None


class RequestHandler:
    def __init__(
            self,
            lifecycle: RequestLifecycle,
            token_producer: TokenProducer,
            token_processor: TokenProcessor,
            dispatcher: Dispatcher,
            guardrails: Guardrails,
            admission_controller: AdmissionController,
            snapshot_store: WorkerSnapshotStore,
            flow_controller: FlowController,
            scheduler: Scheduler,
            overflow_policy: OverflowPolicy,
            metrics: GatewayMetrics,
    ):
        self._lifecycle = lifecycle
        self._token_producer = token_producer
        self._token_processor = token_processor
        self._dispatcher = dispatcher
        self._guardrails = guardrails
        self._admission_controller = admission_controller
        self._snapshot_store = snapshot_store
        self._flow_controller = flow_controller
        self._scheduler = scheduler
        self._overflow_policy = overflow_policy
        self._metrics = metrics

    async def handle(self, payload: dict, tenant_id: str, stream: bool = False, priority: int = 0) -> RequestResult:
        # Request Received
        context = self._lifecycle.start(priority=priority)

        guard_decision = self._guardrails.inspect(payload)

        if not guard_decision.allowed:
            self._lifecycle.finish(context, RequestStatus.FAILED, guard_decision.reason)
            raise GuardRejectedError(guard_decision)

        admission_decision = self._admission_controller.should_shed(tenant_id, self._snapshot_store.get_all())

        if not admission_decision.allowed:
            if admission_decision.status_code == 429:
                self._evaluate_overflow(
                    context=context,
                    tenant_id=tenant_id,
                    model=payload["model"],
                    status_code=429,
                    reason="tenant_rate_limit_exceeded",
                )
            self._lifecycle.finish(context, RequestStatus.FAILED, admission_decision.reason)
            raise AdmissionRejectedError(admission_decision)

        try:
            request_keys = None
            prompt_tokens = None

            try:
                token_ids = await self._token_producer.produce(payload)

                prompt_tokens = len(token_ids)
                request_keys = self._token_processor.compute_block_keys(
                    token_ids=token_ids,
                    model_name=payload["model"],
                )

            except (httpx.HTTPError, ValueError, KeyError) as exc:
                logger.warning(
                    "prefix_tokenization_failed request_id=%s error=%s",
                    context.request_id,
                    exc,
                )

            self._lifecycle.mark_queued(context)

            await self._flow_controller.enqueue_and_wait(
                request_id=context.request_id,
                tenant_id=tenant_id,
                priority=priority,
                on_queue_exit=context.update_queue_lifecycle
            )
            context.dispatch_reserved = True

            scheduling_result = self._scheduler.schedule(
                request_id=context.request_id,
                request_keys=request_keys,
            )
            worker = scheduling_result.target_worker
            prefill_worker = scheduling_result.prefill_worker
            stream_timing = None

            self._lifecycle.mark_dispatched(context, worker.id)

            if prefill_worker is not None:
                dispatch_result = await self._dispatcher.dispatch_disaggregated(
                    prefill_worker=prefill_worker,
                    decode_worker=worker,
                    payload=payload,
                    request_id=context.request_id,
                    stream=stream,
                    prompt_tokens=prompt_tokens,
                    prefix_key=request_keys[-1] if request_keys else None,
                    on_prefill_finished=lambda: self._scheduler.release_leg(
                        context.request_id,
                        WorkerRole.PREFILL
                    )
                )
                response = dispatch_result.response
                stream_timing = dispatch_result.stream_timing

            elif stream:
                dispatch_result = await self._dispatcher.dispatch_stream(worker, payload)
                response = dispatch_result.response
                stream_timing = dispatch_result.stream_timing

            else:
                response = await self._dispatcher.dispatch(worker, payload)

            request_result = RequestResult(context, response, stream_timing)

            if response.status_code in {429, 500, 503, 529}:
                outcome = "internal_error"

                try:
                    reason = await self._classify_upstream_error(response)
                    outcome = "http_error"

                except asyncio.CancelledError:
                    outcome = "canceled"
                    raise

                except httpx.TimeoutException:
                    outcome = "timeout"
                    raise

                except httpx.HTTPError:
                    outcome = "transport_error"
                    raise

                finally:
                    self._finish_upstream_stream(request_result, outcome)

                    if outcome != "http_error":
                        await response.aclose()

                self._evaluate_overflow(
                    context=context,
                    tenant_id=tenant_id,
                    model=payload["model"],
                    status_code=response.status_code,
                    reason=reason,
                )

            return request_result

        except QueueFullError:
            self._release_dispatch(context)
            self._evaluate_overflow(
                context=context,
                tenant_id=tenant_id,
                model=payload["model"],
                status_code=503,
                reason="queue_full",
            )
            self._lifecycle.finish(context, RequestStatus.FAILED, "queue_full")
            raise

        except QueueTimeoutError:
            self._release_dispatch(context)
            self._lifecycle.finish(context, RequestStatus.TIMED_OUT, "queue_timeout")
            raise

        except httpx.TimeoutException:
            self._release_dispatch(context)
            self._lifecycle.finish(context, RequestStatus.TIMED_OUT, "upstream_timeout")
            raise

        except asyncio.CancelledError:
            self._release_dispatch(context)
            self._lifecycle.finish(context, RequestStatus.CANCELED, "client_canceled")
            raise

        except NoAvailableWorkerError:
            self._release_dispatch(context)
            self._evaluate_overflow(
                context=context,
                tenant_id=tenant_id,
                model=payload["model"],
                status_code=503,
                reason="no_available_worker",
            )
            self._lifecycle.finish(context, RequestStatus.FAILED, "no_available_worker")
            raise

        except httpx.HTTPError:
            self._release_dispatch(context)
            self._evaluate_overflow(
                context=context,
                tenant_id=tenant_id,
                model=payload["model"],
                status_code=500,
                reason="upstream_error",
            )
            self._lifecycle.finish(context, RequestStatus.FAILED, "upstream_error")
            raise

        except KVTransferMetadataError:
            self._release_dispatch(context)
            self._lifecycle.finish(context, RequestStatus.FAILED, "invalid_kv_transfer_metadata")
            raise

        except Exception:
            self._release_dispatch(context)
            self._lifecycle.finish(context, RequestStatus.FAILED, "internal_error")
            raise

    async def stream_response(self, result: RequestResult) -> AsyncIterator[bytes]:
        context = result.context
        response = result.response
        outcome = "internal_error"

        try:
            async for chunk in response.aiter_bytes():
                timing = result.stream_timing

                if (
                        timing is not None
                        and context.first_chunk_at is None
                        and response.is_success
                        and chunk
                ):
                    self._metrics.request.record_upstream_first_chunk_latency(
                        role=timing.role.value,
                        duration=time.monotonic() - timing.started_at,
                    )

                self._lifecycle.mark_first_chunk(context)
                yield chunk

            outcome = (
                "success"
                if response.is_success
                else "http_error"
            )

            self._lifecycle.finish(context, RequestStatus.COMPLETED)

        except (asyncio.CancelledError, GeneratorExit):
            outcome = "canceled"
            self._lifecycle.finish(context, RequestStatus.CANCELED, "client_canceled")
            raise

        except httpx.TimeoutException:
            outcome = "timeout"
            self._lifecycle.finish(context, RequestStatus.TIMED_OUT, "upstream_timeout")
            raise

        except httpx.HTTPError:
            outcome = "transport_error"
            self._lifecycle.finish(context, RequestStatus.FAILED, "upstream_error")
            raise

        except Exception:
            self._lifecycle.finish(context, RequestStatus.FAILED, "internal_error")
            raise

        finally:
            self._finish_upstream_stream(result, outcome)
            await self._cleanup_response(result)

    async def read_response(self, result: RequestResult) -> bytes:
        context = result.context
        response = result.response
        outcome = "internal_error"

        try:
            body = await response.aread()

            if response.is_success:
                outcome = "success"
                self._lifecycle.finish(context, RequestStatus.COMPLETED)

            else:
                outcome = "http_error"
                self._lifecycle.finish(context, RequestStatus.FAILED, "upstream_http_error")

            return body

        except asyncio.CancelledError:
            outcome = "canceled"
            self._lifecycle.finish(context, RequestStatus.CANCELED, "client_canceled")
            raise

        except httpx.TimeoutException:
            outcome = "timeout"
            self._lifecycle.finish(context, RequestStatus.TIMED_OUT, "upstream_timeout")
            raise

        except httpx.HTTPError:
            outcome = "transport_error"
            self._lifecycle.finish(context, RequestStatus.FAILED, "upstream_error")
            raise

        except Exception:
            self._lifecycle.finish(context, RequestStatus.FAILED, "internal_error")
            raise

        finally:
            self._finish_upstream_stream(result, outcome)
            await self._cleanup_response(result)

    async def cancel_result(self, result: RequestResult):
        try:
            self._lifecycle.finish(result.context, RequestStatus.CANCELED, "client_canceled")
        finally:
            self._finish_upstream_stream(result, "canceled")
            await self._cleanup_response(result)

    async def _cleanup_response(self, result: RequestResult) -> None:
        context = result.context
        response = result.response

        try:
            await response.aclose()
            logger.debug(
                "upstream_closed request_id=%s closed=%s",
                context.request_id,
                response.is_closed,
            )
        finally:
            self._release_dispatch(context)

    def _release_dispatch(self, context: RequestContext):
        if not context.dispatch_reserved:
            return

        context.dispatch_reserved = False

        self._scheduler.release(context.request_id)
        self._flow_controller.release_dispatch(context.request_id)

    def _evaluate_overflow(
            self,
            context: RequestContext,
            tenant_id: str,
            model: str,
            status_code: int,
            reason: str
    ):
        decision = self._overflow_policy.evaluate(
            tenant_id=tenant_id,
            model=model,
            status_code=status_code,
            reason=reason,
        )

        self._metrics.overflow.record_decision(
            decision=decision,
            local_status=status_code
        )

        logger.info(
            "overflow_decision request_id=%s model=%s "
            "local_status=%s local_reason=%s "
            "action=%s decision_reason=%s target_model=%s "
            "dispatched=false",
            context.request_id,
            model,
            status_code,
            reason,
            decision.action.value,
            decision.reason,
            decision.target_model,
        )

    async def _classify_upstream_error(
            self,
            response: httpx.Response,
    ) -> str:
        await response.aread()

        try:
            body = response.json()
        except ValueError:
            return "upstream_http_error"

        if not isinstance(body, dict):
            return "upstream_http_error"

        error = body.get("error")

        if isinstance(error, dict) and error.get("code") == "slice_oom":
            return "slice_oom"

        return "upstream_http_error"

    def _finish_upstream_stream(
            self,
            result: RequestResult,
            outcome: str,
    ) -> None:
        timing = result.stream_timing

        if timing is None:
            return

        result.stream_timing = None

        self._metrics.request.record_upstream_duration(
            role=timing.role.value,
            mode="stream",
            outcome=outcome,
            duration=time.monotonic() - timing.started_at,
        )
