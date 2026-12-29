import asyncio
import hashlib
import logging
import secrets
import time
from collections.abc import Callable

import httpx

from pico_llm_d.data_layer.worker import Worker
from pico_llm_d.dispatcher.exceptions import KVTransferMetadataError
from pico_llm_d.dispatcher.result import DispatchResult, StreamTiming
from pico_llm_d.observability.request_metrics import RequestMetrics

logger = logging.getLogger(__name__)
_prefix_salt = secrets.token_bytes(16)


class Dispatcher:
    def __init__(self, client: httpx.AsyncClient, metrics: RequestMetrics, kv_connector: str | None = None):
        self._kv_connector = kv_connector
        self._client = client
        self._metrics = metrics

    async def dispatch(
            self,
            worker: Worker,
            payload: dict,
            request_id: str | None = None,
    ) -> httpx.Response:
        started_at = time.monotonic()
        outcome = "internal_error"

        try:
            response = await self._client.post(
                url=f"{worker.base_url.rstrip('/')}/v1/chat/completions",
                headers=(
                    {"X-Request-Id": request_id}
                    if request_id is not None
                    else None
                ),
                json=payload,
            )

            outcome = (
                "success"
                if response.is_success
                else "http_error"
            )

            return response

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
            self._metrics.record_upstream_duration(
                role=worker.role.value,
                mode="buffered",
                outcome=outcome,
                duration=time.monotonic() - started_at,
            )

    async def dispatch_stream(
            self,
            worker: Worker,
            payload: dict,
            request_id: str | None = None,
    ) -> DispatchResult:
        started_at = time.monotonic()
        outcome = "internal_error"
        handed_off = False

        try:
            request = self._client.build_request(
                method="POST",
                url=f"{worker.base_url.rstrip('/')}/v1/chat/completions",
                headers=(
                    {"X-Request-Id": request_id}
                    if request_id is not None
                    else None
                ),
                json=payload,
            )

            response = await self._client.send(
                request,
                stream=True,
            )

            result = DispatchResult(
                response=response,
                stream_timing=StreamTiming(
                    role=worker.role,
                    started_at=started_at,
                ),
            )

            handed_off = True
            return result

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
            if not handed_off:
                self._metrics.record_upstream_duration(
                    role=worker.role.value,
                    mode="stream",
                    outcome=outcome,
                    duration=time.monotonic() - started_at,
                )

    async def dispatch_disaggregated(
            self,
            prefill_worker: Worker,
            decode_worker: Worker,
            payload: dict,
            request_id: str,
            stream: bool,
            on_prefill_finished: Callable[[], None],
            prompt_tokens: int | None = None,
            prefix_key: str | None = None,
    ) -> DispatchResult:
        prefill_payload = self._build_prefill_payload(payload)

        prefill_response = await self.dispatch(
            worker=prefill_worker,
            payload=prefill_payload,
            request_id=request_id,
        )

        try:
            if not prefill_response.is_success:
                return DispatchResult(response=prefill_response)

            kv_transfer_params = self._extract_kv_transfer_params(prefill_response)

        finally:
            try:
                await prefill_response.aclose()
            finally:
                on_prefill_finished()

        decode_payload = self._build_decode_payload(payload, kv_transfer_params)
        self._metrics.record_kv_metadata_event("forward_attempted")
        # Alias the longest complete block prefix within this gateway process.
        prefix_alias = (
            hashlib.blake2s(prefix_key.encode(), key=_prefix_salt, digest_size=8).hexdigest()
            if prefix_key else "unavailable"
        )
        logger.info(
            "pd_metadata_forward_attempted request_id=%s src=%s dst=%s "
            "prompt_tokens=%s prefix_alias=%s configured_connector=%s",
            request_id, prefill_worker.id, decode_worker.id,
            prompt_tokens if prompt_tokens is not None else "unavailable",
            prefix_alias, self._kv_connector or "unknown",
        )

        if stream:
            return await self.dispatch_stream(
                worker=decode_worker,
                payload=decode_payload,
                request_id=request_id,
            )
        else:
            decode_response = await self.dispatch(
                worker=decode_worker,
                payload=decode_payload,
                request_id=request_id,
            )

        return DispatchResult(response=decode_response)

    def _build_prefill_payload(self, payload: dict) -> dict:
        prefill_payload = payload.copy()

        prefill_payload["max_tokens"] = 1
        prefill_payload["stream"] = False

        prefill_payload.pop("min_tokens", None)
        prefill_payload.pop("stream_options", None)
        prefill_payload.pop("n", None)
        prefill_payload.pop("max_completion_tokens", None)

        prefill_payload["kv_transfer_params"] = {
            "do_remote_decode": True,
            "do_remote_prefill": False,
            "remote_engine_id": None,
            "remote_block_ids": None,
            "remote_host": None,
            "remote_port": None
        }

        return prefill_payload

    def _build_decode_payload(
            self,
            payload: dict,
            kv_transfer_params: dict,
    ) -> dict:
        decode_payload = payload.copy()
        decode_payload.pop("ec_transfer_params", None)
        decode_payload["kv_transfer_params"] = kv_transfer_params

        return decode_payload

    def _extract_kv_transfer_params(
            self,
            response: httpx.Response,
    ) -> dict:
        try:
            body = response.json()
        except ValueError as exc:
            self._metrics.record_kv_metadata_event("invalid")

            raise KVTransferMetadataError("Invalid prefill response JSON") from exc

        if not isinstance(body, dict):
            self._metrics.record_kv_metadata_event("invalid")

            raise KVTransferMetadataError("Invalid prefill response")

        if "kv_transfer_params" not in body:
            self._metrics.record_kv_metadata_event("missing")

            raise KVTransferMetadataError("Missing or invalid kv_transfer_params")

        kv_transfer_params = body["kv_transfer_params"]

        if not isinstance(kv_transfer_params, dict) or not kv_transfer_params:
            self._metrics.record_kv_metadata_event("invalid")

            raise KVTransferMetadataError("Missing or invalid kv_transfer_params")

        self._metrics.record_kv_metadata_event("extracted")

        return kv_transfer_params
