import asyncio
import os
import time
import uuid
from collections.abc import AsyncIterator

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import StreamingResponse, JSONResponse, PlainTextResponse

from pico_llm_d.gateway.schemas import (
    ChatCompletionResponse,
    ChatCompletionRequest,
    ChatCompletionChoice,
    ChatMessage,
    Usage, ChatCompletionChunk, ChatCompletionChunkChoice, ChatCompletionDelta, ErrorResponse, ErrorDetail,
)

WORKER_ID = os.getenv("WORKER_ID", "worker-1")
running_requests = 0

app = FastAPI(title="pico llm-d", version="0.0.1")


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
    error = exc.errors()[0]
    message = error["msg"]
    location = error["loc"]
    param = ".".join(str(part) for part in location[1:])

    response = ErrorResponse(
        error=ErrorDetail(
            message=message,
            type="invalid_request_error",
            param=param,
        )
    )

    return JSONResponse(status_code=400, content=response.model_dump())


@app.get("/health", status_code=200)
async def health():
    return {"status": "ok", "worker_id": WORKER_ID}


@app.post("/v1/chat/completions", response_model=ChatCompletionResponse)
async def chat_completions(request: ChatCompletionRequest) -> ChatCompletionResponse | StreamingResponse | JSONResponse:
    completion_id = f"chatcmpl-{uuid.uuid4().hex}"
    created = int(time.time())
    content = request.messages[-1].content

    if content == "__error_slice_oom__":
        return JSONResponse(
            status_code=503,
            content={
                "error": {
                    "message": "Simulated GPU slice OOM",
                    "type": "server_error",
                    "code": "slice_oom",
                }
            },
        )

    error_statuses = {
        "__error_500__": 500,
        "__error_503__": 503,
        "__error_529__": 529,
    }

    if content in error_statuses:
        return JSONResponse(
            status_code=error_statuses[content],
            content={
                "error": {
                    "message": "Simulated upstream error",
                    "type": "server_error",
                    "code": "simulated_error",
                }
            },
        )

    if request.stream:
        return StreamingResponse(
            generate_chat_completion_stream(request, completion_id, created),
            media_type="text/event-stream",
        )

    return ChatCompletionResponse(
        id=completion_id,
        created=created,
        model=request.model,
        choices=[
            ChatCompletionChoice(
                index=0,
                message=ChatMessage(role="assistant", content=f"Hello from {WORKER_ID}!"),
                finish_reason="stop"
            )
        ],
        usage=Usage(prompt_tokens=0, completion_tokens=0, total_tokens=0)
    )


async def generate_chat_completion_stream(
        request: ChatCompletionRequest,
        completion_id: str,
        created: int
) -> AsyncIterator[str]:
    global running_requests
    running_requests += 1

    try:
        role_chunk = ChatCompletionChunk(
            id=completion_id,
            created=created,
            model=request.model,
            choices=[
                ChatCompletionChunkChoice(
                    index=0,
                    delta=ChatCompletionDelta(
                        role="assistant",
                    )
                )
            ]
        )
        yield f"data: {role_chunk.model_dump_json()}\n\n"
        await asyncio.sleep(1.0)

        for content in ("Hello", " from", f" {WORKER_ID}!"):
            content_chunk = ChatCompletionChunk(
                id=completion_id,
                created=created,
                model=request.model,
                choices=[
                    ChatCompletionChunkChoice(
                        index=0,
                        delta=ChatCompletionDelta(
                            content=content,
                        )
                    )
                ]
            )
            yield f"data: {content_chunk.model_dump_json()}\n\n"
            await asyncio.sleep(1.0)

        stop_chunk = ChatCompletionChunk(
            id=completion_id,
            created=created,
            model=request.model,
            choices=[
                ChatCompletionChunkChoice(
                    index=0,
                    delta=ChatCompletionDelta(),
                    finish_reason="stop"
                )
            ]
        )
        yield f"data: {stop_chunk.model_dump_json()}\n\n"
        yield "data: [DONE]\n\n"
    except asyncio.CancelledError:
        print("Worker: generation canceled")
        raise
    finally:
        running_requests -= 1
        print("Worker: stream finished")


@app.get("/metrics")
async def metrics():
    metrics_text = f"""
    # TYPE vllm:num_requests_running gauge
    vllm:num_requests_running {running_requests}

    # TYPE vllm:num_requests_waiting gauge
    vllm:num_requests_waiting 0.0

    # TYPE vllm:kv_cache_usage_perc gauge
    vllm:kv_cache_usage_perc 0.0
    """
    return PlainTextResponse(metrics_text)
