from fastapi import Request

from pico_llm_d.observability.metrics import GatewayMetrics
from pico_llm_d.request_handler.handler import RequestHandler


async def get_request_handler(request: Request) -> RequestHandler:
    return request.app.state.handler


async def get_gateway_metrics(request: Request) -> GatewayMetrics:
    return request.app.state.metrics
