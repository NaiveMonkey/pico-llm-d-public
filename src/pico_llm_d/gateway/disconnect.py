import asyncio
from collections.abc import Coroutine, Awaitable, Callable
from typing import Any

from fastapi import Request

from pico_llm_d.request_handler.context import RequestStatus
from pico_llm_d.request_handler.handler import RequestResult


async def wait_for_disconnect(request: Request):
    while True:
        message = await request.receive()
        if message["type"] == "http.disconnect":
            return


async def run_until_disconnect(
        request: Request,
        operation: Coroutine[Any, Any, RequestResult],
        on_cancel: Callable[[RequestResult], Awaitable[None]]
) -> RequestResult | None:
    request_task = asyncio.create_task(operation)
    disconnect_task = asyncio.create_task(wait_for_disconnect(request))

    try:
        done, pending = await asyncio.wait({request_task, disconnect_task}, return_when=asyncio.FIRST_COMPLETED)

        if disconnect_task in done:
            disconnect_task.result()

            if not request_task.done():
                request_task.cancel()
            try:
                result = await request_task
            except asyncio.CancelledError:
                pass
            else:
                await on_cancel(result)

            return None

        if request_task in done:
            disconnect_task.cancel()
            try:
                await disconnect_task

            except asyncio.CancelledError:
                pass

        return await request_task
    finally:
        for task in (request_task, disconnect_task):
            if not task.done():
                task.cancel()

        await asyncio.gather(request_task, disconnect_task, return_exceptions=True)
