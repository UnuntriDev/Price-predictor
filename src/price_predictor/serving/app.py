"""FastAPI app factory. The predictor is injected."""

from __future__ import annotations

import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from uuid import uuid4

import structlog
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from starlette.middleware.base import RequestResponseEndpoint

from price_predictor import __version__
from price_predictor.config import get_logger
from price_predictor.domain import (
    PredictionRequest,
    PredictionResult,
    PricePredictorError,
    ServingError,
)
from price_predictor.monitoring.metrics import (
    PREDICTION_LATENCY,
    PREDICTION_REQUESTS,
)
from price_predictor.serving.ports import PredictorService
from price_predictor.serving.schemas import HealthResponse

_log = get_logger(__name__)

_HTTP_SERVICE_UNAVAILABLE = 503
_HTTP_INTERNAL = 500
# Seconds a client is told to wait after a 503: a model load takes about this long.
_RETRY_AFTER = {"Retry-After": "5"}
_REQUEST_ID = "X-Request-ID"

_OUTCOMES = ("ok", "error", "invalid")


def create_app(predictor: PredictorService) -> FastAPI:
    """Wire the API around ``predictor``."""

    @asynccontextmanager
    async def _lifespan(_app: FastAPI) -> AsyncIterator[None]:
        # ADR 0011: only starts the load, so /health works right away.
        warmup = getattr(predictor, "warmup", None)
        if callable(warmup):
            warmup()
        yield

    app = FastAPI(title="PricePredictor API", version=__version__, lifespan=_lifespan)
    # Seed every label series so /metrics exposes them pre-traffic.
    for outcome in _OUTCOMES:
        PREDICTION_REQUESTS.labels(outcome=outcome)

    @app.middleware("http")
    async def _request_id(request: Request, call_next: RequestResponseEndpoint) -> Response:
        # One id per request, in every log line and in the answer. Kept from
        # a gateway that already set one, so it can be followed end to end.
        request_id = request.headers.get(_REQUEST_ID, "")[:64] or uuid4().hex
        structlog.contextvars.bind_contextvars(request_id=request_id)
        response = await call_next(request)
        response.headers[_REQUEST_ID] = request_id
        return response

    @app.get("/health", response_model=HealthResponse, tags=["ops"])
    async def health() -> HealthResponse:
        describe = getattr(predictor, "describe_model", None)
        info = describe() if callable(describe) else None
        return HealthResponse(status="ok", version=__version__, model_info=info)

    @app.get("/ready", tags=["ops"])
    async def ready() -> Response:
        # For a load balancer: /health stays 200 while the model is missing.
        describe = getattr(predictor, "describe_model", None)
        if callable(describe) and not describe().loaded:
            warmup = getattr(predictor, "warmup", None)
            if callable(warmup):
                warmup()  # A replica with no traffic would never retry a failed load.
            return _json_error(_HTTP_SERVICE_UNAVAILABLE, "model not loaded", _RETRY_AFTER)
        return Response(status_code=204)

    @app.get("/metrics", tags=["ops"])
    async def metrics() -> Response:
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    @app.post("/predict", response_model=PredictionResult, tags=["inference"])
    def predict(payload: PredictionRequest) -> PredictionResult:
        # Not async: this blocks, so FastAPI must run it in a worker thread.
        start = time.perf_counter()
        try:
            result = predictor.predict(payload)
        except Exception:
            PREDICTION_REQUESTS.labels(outcome="error").inc()
            raise
        finally:
            # Failures too: they are the slow ones, after a wait for the model.
            PREDICTION_LATENCY.observe(time.perf_counter() - start)
        PREDICTION_REQUESTS.labels(outcome="ok").inc()
        return result

    _register_error_handlers(app)
    return app


def _json_error(
    status_code: int, detail: str, headers: dict[str, str] | None = None
) -> JSONResponse:
    return JSONResponse(status_code=status_code, content={"detail": detail}, headers=headers)


def _register_error_handlers(app: FastAPI) -> None:
    """Map errors to HTTP status codes."""

    @app.exception_handler(RequestValidationError)
    async def _invalid(_request: Request, exc: RequestValidationError) -> JSONResponse:
        # FastAPI echoes the bad value by default, which fails for Infinity and NaN.
        errors = [{key: err[key] for key in ("loc", "msg", "type")} for err in exc.errors()]
        PREDICTION_REQUESTS.labels(outcome="invalid").inc()
        return JSONResponse(status_code=422, content={"detail": errors})

    @app.exception_handler(ServingError)
    async def _serving(_request: Request, exc: ServingError) -> JSONResponse:
        return _json_error(_HTTP_SERVICE_UNAVAILABLE, str(exc), _RETRY_AFTER)

    @app.exception_handler(PricePredictorError)
    async def _fallback(_request: Request, exc: PricePredictorError) -> JSONResponse:
        _log.error("unhandled.domain_error", error=str(exc))
        return _json_error(_HTTP_INTERNAL, "Internal error")

    @app.exception_handler(Exception)
    async def _unexpected(_request: Request, _exc: Exception) -> JSONResponse:
        # Starlette re-raises after this, so the server still logs the traceback.
        # This answer is built outside the middleware that adds the request id.
        request_id = structlog.contextvars.get_contextvars().get("request_id", "")
        return _json_error(_HTTP_INTERNAL, "Internal error", {_REQUEST_ID: request_id})
