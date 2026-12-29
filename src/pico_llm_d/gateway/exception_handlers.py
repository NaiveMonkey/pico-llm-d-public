import math

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.exceptions import RequestValidationError

from pico_llm_d.dispatcher.exceptions import KVTransferMetadataError
from pico_llm_d.flow_control.exceptions import QueueFullError, QueueTimeoutError
from pico_llm_d.gateway.schemas import ErrorResponse, ErrorDetail
from pico_llm_d.request_handler.exceptions import NoAvailableWorkerError, GuardRejectedError, AdmissionRejectedError


def register_exception_handlers(app: FastAPI):
    # noinspection PyTypeChecker
    app.add_exception_handler(
        RequestValidationError,
        validation_exception_handler,
    )
    # noinspection PyTypeChecker
    app.add_exception_handler(
        NoAvailableWorkerError,
        no_available_worker_handler,
    )
    # noinspection PyTypeChecker
    app.add_exception_handler(
        GuardRejectedError,
        guard_rejected_handler,
    )
    # noinspection PyTypeChecker
    app.add_exception_handler(
        AdmissionRejectedError,
        admission_rejected_handler,
    )
    # noinspection PyTypeChecker
    app.add_exception_handler(
        QueueFullError,
        queue_full_exception_handler,
    )
    # noinspection PyTypeChecker
    app.add_exception_handler(
        QueueTimeoutError,
        queue_timeout_exception_handler,
    )

    # noinspection PyTypeChecker
    app.add_exception_handler(
        KVTransferMetadataError,
        kv_transfer_metadata_exception_handler,
    )


async def validation_exception_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
    error = exc.errors()[0]
    message = error["msg"]
    location = error["loc"]
    param = ".".join(str(part) for part in location[1:])

    print("Validation errors:", exc.errors())
    print("Request body:", exc.body)

    response = ErrorResponse(
        error=ErrorDetail(
            message=message,
            type="invalid_request_error",
            param=param,
        )
    )

    return JSONResponse(status_code=400, content=response.model_dump())


async def no_available_worker_handler(request: Request, exc: NoAvailableWorkerError) -> JSONResponse:
    response = ErrorResponse(
        error=ErrorDetail(
            message="No worker available",
            type="service_unavailable",
            code="no_available_worker",
        )
    )

    return JSONResponse(status_code=503, content=response.model_dump())


async def guard_rejected_handler(request: Request, exc: GuardRejectedError) -> JSONResponse:
    response = ErrorResponse(
        error=ErrorDetail(
            message=exc.reason,
            type="invalid_request_error",
            code=exc.reason
        )
    )

    return JSONResponse(
        status_code=exc.status_code,
        content=response.model_dump(),
    )


async def admission_rejected_handler(request: Request, exc: AdmissionRejectedError) -> JSONResponse:
    response = ErrorResponse(
        error=ErrorDetail(
            message=exc.reason,
            type="rate_limit_error" if exc.status_code == 429 else "service_unavailable",
            code=exc.reason
        )
    )
    headers = {}
    if exc.retry_after is not None:
        headers["Retry-After"] = str(math.ceil(exc.retry_after))

    return JSONResponse(
        status_code=exc.status_code,
        content=response.model_dump(),
        headers=headers,
    )


async def queue_full_exception_handler(request: Request, exc: QueueFullError) -> JSONResponse:
    response = ErrorResponse(
        error=ErrorDetail(
            message="queue_full",
            type="service_unavailable",
            code="queue_full"
        )
    )

    return JSONResponse(
        status_code=503,
        content=response.model_dump(),
    )


async def queue_timeout_exception_handler(request: Request, exc: QueueTimeoutError) -> JSONResponse:
    response = ErrorResponse(
        error=ErrorDetail(
            message="queue_timeout",
            type="service_unavailable",
            code="queue_timeout"
        )
    )

    return JSONResponse(
        status_code=503,
        content=response.model_dump(),
    )


async def kv_transfer_metadata_exception_handler(request: Request, exc: KVTransferMetadataError, ) -> JSONResponse:
    response = ErrorResponse(
        error=ErrorDetail(
            message=str(exc),
            type="upstream_error",
            code="invalid_kv_transfer_metadata",
        )
    )

    return JSONResponse(
        status_code=502,
        content=response.model_dump(),
    )
