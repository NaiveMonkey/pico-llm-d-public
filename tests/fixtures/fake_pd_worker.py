"""Local fake P/D worker; simulates HTTP only, not an inference engine."""

import argparse
import asyncio
import json
import math
import time
from collections.abc import AsyncIterator
from hashlib import blake2s
from typing import Literal
from uuid import uuid4

import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import (
    JSONResponse,
    PlainTextResponse,
    Response,
    StreamingResponse,
)
from pydantic import StrictBool

from pico_llm_d.data_layer.metrics_parser import (
    KV_CACHE_USAGE_METRIC,
    RUNNING_REQUESTS_METRIC,
    WAITING_REQUESTS_METRIC,
)
from pico_llm_d.gateway.schemas import (
    ChatCompletionChoice,
    ChatCompletionChunk,
    ChatCompletionChunkChoice,
    ChatCompletionDelta,
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatMessage,
    Usage,
)

Role = Literal["prefill", "decode"]
PREFILL_503 = "__error_503__"
PREFILL_MISSING_METADATA = "__missing_kv_transfer_metadata__"
DECODE_TEXT = "Hello from fake decode!"


class PDRequest(ChatCompletionRequest):
    stream: StrictBool = False
    kv_transfer_params: dict | None = None


def synthetic_metadata(request_id: str) -> dict:
    block_id = int.from_bytes(
        blake2s(request_id.encode(), digest_size=4).digest(), "big"
    )
    return {
        "do_remote_decode": False,
        "do_remote_prefill": True,
        "remote_engine_id": "fake-prefill",
        "remote_request_id": request_id,
        "remote_block_ids": [block_id],
        "remote_host": "fake-prefill.invalid",
        "remote_port": 1,
    }


def error_response(message: str, status: int = 400) -> JSONResponse:
    return JSONResponse(
        status_code=status,
        content={
            "error": {
                "message": message,
                "type": "server_error" if status >= 500 else "invalid_request_error",
            },
        },
    )


async def simulate_delay(seconds: float, heartbeat: str) -> AsyncIterator[str]:
    deadline = time.monotonic() + seconds
    # The gateway HTTP client has an inactivity timeout even for buffered JSON.
    while deadline - time.monotonic() > 2.0:
        await asyncio.sleep(2.0)
        yield heartbeat
    await asyncio.sleep(max(0.0, deadline - time.monotonic()))


def create_app(role: Role, delay: float) -> FastAPI:
    app = FastAPI(title=f"Fake P/D {role} worker (simulated)")
    running = 0

    def record(event: str, request_id: str | None, **details) -> None:
        print(
            "fake_pd_event "
            + json.dumps(
                {
                    "role": role,
                    "event": event,
                    "request_id": request_id,
                    "monotonic_ns": time.monotonic_ns(),
                    **details,
                }
            ),
            flush=True,
        )

    @app.get("/health")
    async def health():
        return {"status": "ok", "role": role, "simulated": True}

    @app.get("/metrics")
    async def metrics():
        gauges = {
            RUNNING_REQUESTS_METRIC: (running, "running requests"),
            WAITING_REQUESTS_METRIC: (0, "waiting requests (the fake has no queue)"),
            KV_CACHE_USAGE_METRIC: (min(running * 0.1, 1.0), "KV cache usage fraction"),
        }
        return PlainTextResponse(
            "".join(
                f"# HELP {name} Simulated {description}.\n# TYPE {name} gauge\n{name} {value}\n"
                for name, (value, description) in gauges.items()
            )
        )

    @app.post("/v1/chat/completions/render")
    async def render(payload: ChatCompletionRequest):
        # Deterministic fake token IDs, not a model tokenizer.
        messages = [message.model_dump() for message in payload.messages]
        return {"token_ids": list(json.dumps(messages).encode())}

    @app.post("/v1/chat/completions")
    async def chat_completions(payload: PDRequest, request: Request) -> Response:
        nonlocal running
        request_id = request.headers.get("X-Request-Id")
        metadata = payload.kv_transfer_params
        record("arrival", request_id, kv_transfer_params=metadata)
        if not request_id:
            return error_response("An X-Request-Id header is required")

        fields = {
            "id": f"chatcmpl-{uuid4().hex}",
            "created": int(time.time()),
            "model": payload.model,
        }

        def completion(text: str) -> ChatCompletionResponse:
            return ChatCompletionResponse(
                **fields,
                choices=[
                    ChatCompletionChoice(
                        index=0,
                        message=ChatMessage(role="assistant", content=text),
                        finish_reason="stop",
                    )
                ],
                usage=Usage(prompt_tokens=0, completion_tokens=1, total_tokens=1),
            )

        if role == "prefill":
            if not (
                    payload.max_tokens == 1
                    and payload.stream is False
                    and "stream" in payload.model_fields_set
                    and metadata is not None
                    and metadata.get("do_remote_decode") is True
            ):
                record("completion", request_id, status=400)
                return error_response(
                    "Expected prefill max_tokens=1, stream=false and do_remote_decode=true"
                )

            running += 1
            try:
                await asyncio.sleep(delay)
            except asyncio.CancelledError:
                record("canceled", request_id)
                raise
            finally:
                running -= 1

            fault = payload.messages[-1].content
            if fault == PREFILL_503:
                record("completion", request_id, status=503)
                return error_response("Simulated prefill unavailability", status=503)

            response = completion("P").model_dump()
            if fault != PREFILL_MISSING_METADATA:
                response["kv_transfer_params"] = synthetic_metadata(request_id)
                record(
                    "completion",
                    request_id,
                    status=200,
                    kv_transfer_params=response["kv_transfer_params"],
                )
            else:
                record("completion", request_id, status=200)
            return JSONResponse(response)

        # Compare JSON so a bool or float cannot accidentally match an integer.
        if json.dumps(metadata, sort_keys=True) != json.dumps(
                synthetic_metadata(request_id), sort_keys=True
        ):
            record("completion", request_id, status=400)
            return error_response(
                "Invalid synthetic KV transfer metadata or mismatched X-Request-Id"
            )

        def chunk(
                delta: ChatCompletionDelta, finish_reason: Literal["stop"] | None = None
        ) -> str:
            event = ChatCompletionChunk(
                **fields,
                choices=[
                    ChatCompletionChunkChoice(
                        index=0, delta=delta, finish_reason=finish_reason
                    )
                ],
            )
            return f"data: {event.model_dump_json()}\n\n"

        async def decode() -> AsyncIterator[str]:
            nonlocal running
            running += 1
            finished = False
            try:
                record("metadata_validated", request_id, kv_transfer_params=metadata)
                if payload.stream:
                    yield chunk(ChatCompletionDelta(role="assistant"))
                    async for heartbeat in simulate_delay(
                            delay / 2, ": simulated decode\n\n"
                    ):
                        yield heartbeat
                    yield chunk(ChatCompletionDelta(content=DECODE_TEXT))
                    async for heartbeat in simulate_delay(
                            delay / 2, ": simulated decode\n\n"
                    ):
                        yield heartbeat
                    yield chunk(ChatCompletionDelta(), "stop")
                    yield "data: [DONE]\n\n"
                else:
                    # Leading whitespace keeps the connection alive and is valid JSON.
                    async for heartbeat in simulate_delay(delay, " "):
                        yield heartbeat
                    yield completion(DECODE_TEXT).model_dump_json()
                finished = True
            finally:
                running -= 1
                if finished:
                    record("completion", request_id, status=200)
                else:
                    record("canceled", request_id)

        return StreamingResponse(
            decode(),
            media_type="text/event-stream" if payload.stream else "application/json",
        )

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--role", choices=("prefill", "decode"), required=True)
    listener = parser.add_mutually_exclusive_group()
    listener.add_argument("--port", type=int)
    listener.add_argument("--fd", type=int)
    parser.add_argument(
        "--delay", type=float, help="Simulated processing time in seconds"
    )
    args = parser.parse_args()
    delay = (
        args.delay
        if args.delay is not None
        else (0.2 if args.role == "prefill" else 6.0)
    )
    if not math.isfinite(delay) or delay < 0:
        parser.error("--delay must be finite and nonnegative")
    port = (
        args.port
        if args.port is not None
        else (8000 if args.role == "prefill" else 8001)
    )
    uvicorn.run(create_app(args.role, delay), host="127.0.0.1", port=port, fd=args.fd)


if __name__ == "__main__":
    main()
