"""FastAPI application entry point.

Run: uvicorn app.main:app --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response

from app.api.routes import request_version, router
from app.observability.logging import get_logger
from app.observability.tracing import current_trace_id, span
from app.operations import BaselineError, NotFoundError, OperationError
from app.rag.documents import DocumentValidationError
from app.security import AuthorizationError, RateLimiter, RateLimitExceeded
from app.services import Container, get_container

logger = get_logger(__name__)


def create_app(container_provider: Callable[[], Container] | None = None) -> FastAPI:
    provider = container_provider or get_container

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        provider()  # fail fast on configuration/database errors
        yield
        provider().langfuse.flush()

    app = FastAPI(
        title="RAG-MCP Observability Platform",
        version=request_version(),
        description="RAG retrieval, evaluation and quality-regression API. Administrative endpoints require "
        "`Authorization: Bearer <ADMIN_API_TOKEN>`.",
        lifespan=lifespan,
    )
    app.state.container_provider = provider
    app.state.rate_limiter = None
    app.include_router(router)

    @app.middleware("http")
    async def observability_middleware(request: Request, call_next: Callable) -> Response:  # type: ignore[type-arg]
        settings = provider().settings
        if app.state.rate_limiter is None:
            app.state.rate_limiter = RateLimiter(settings.rate_limit_per_minute)
        client = request.client.host if request.client else "unknown"
        if request.url.path != "/api/health":
            try:
                app.state.rate_limiter.check(client)
            except RateLimitExceeded as exc:
                return JSONResponse(
                    {"detail": str(exc)},
                    status_code=429,
                    headers={"Retry-After": str(int(exc.retry_after) + 1)},
                )
        start = time.perf_counter()
        with span("http.request", {"http.method": request.method, "http.route": request.url.path}) as s:
            try:
                response = await asyncio.wait_for(call_next(request), timeout=settings.request_timeout_seconds)
            except TimeoutError:
                s.set_attribute("http.status_code", 504)
                return JSONResponse({"detail": "Request timed out"}, status_code=504)
            s.set_attribute("http.status_code", response.status_code)
            trace_id = current_trace_id()
        if trace_id:
            response.headers["X-Trace-Id"] = trace_id
        response.headers["X-Response-Time-Ms"] = f"{(time.perf_counter() - start) * 1000:.1f}"
        return response

    @app.exception_handler(NotFoundError)
    async def _not_found(_: Request, exc: NotFoundError) -> JSONResponse:
        return JSONResponse({"detail": str(exc)}, status_code=404)

    @app.exception_handler(AuthorizationError)
    async def _unauthorized(_: Request, exc: AuthorizationError) -> JSONResponse:
        return JSONResponse({"detail": str(exc)}, status_code=401)

    @app.exception_handler(BaselineError)
    async def _baseline(_: Request, exc: BaselineError) -> JSONResponse:
        return JSONResponse({"detail": str(exc)}, status_code=409)

    @app.exception_handler(OperationError)
    @app.exception_handler(DocumentValidationError)
    async def _bad_request(_: Request, exc: Exception) -> JSONResponse:
        return JSONResponse({"detail": str(exc)}, status_code=400)

    @app.exception_handler(Exception)
    async def _unhandled(request: Request, exc: Exception) -> JSONResponse:
        logger.exception("unhandled API error", extra={"path": request.url.path})
        return JSONResponse({"detail": "Internal server error", "trace_id": current_trace_id()}, status_code=500)

    return app


app = create_app()
