"""OpenTelemetry tracing setup and helpers.

A single SDK ``TracerProvider`` is installed per process. Exporters are optional:
OTLP/HTTP when ``OTEL_EXPORTER_OTLP_ENDPOINT`` is set, the console when requested,
and a database exporter that feeds the observability dashboard. Spans are always
created (so trace IDs exist for correlation) even when no exporter is configured.
"""

from __future__ import annotations

import functools
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any, ParamSpec, TypeVar

from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import SpanProcessor, TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, ConsoleSpanExporter, SpanExporter
from opentelemetry.trace import Span, Status, StatusCode

from app.observability.logging import get_logger, redact

logger = get_logger(__name__)

P = ParamSpec("P")
R = TypeVar("R")

TRACER_NAME = "rag_mcp_observability"
_provider: TracerProvider | None = None


def setup_tracing(
    service_name: str,
    otlp_endpoint: str = "",
    console: bool = False,
    extra_exporters: list[SpanExporter] | None = None,
    environment: str = "development",
) -> TracerProvider:
    """Install the global tracer provider (idempotent: later calls only add exporters)."""
    global _provider
    if _provider is None:
        resource = Resource.create({"service.name": service_name, "deployment.environment": environment})
        provider = TracerProvider(resource=resource)
        if otlp_endpoint:
            try:
                from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

                endpoint = otlp_endpoint.rstrip("/")
                if not endpoint.endswith("/v1/traces"):
                    endpoint = f"{endpoint}/v1/traces"
                provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter(endpoint=endpoint)))
                logger.info("OTLP trace exporter enabled", extra={"endpoint": endpoint})
            except Exception as exc:  # observability must never break the app
                logger.warning("failed to configure OTLP exporter", extra={"error": str(exc)})
        if console:
            provider.add_span_processor(BatchSpanProcessor(ConsoleSpanExporter()))
        trace.set_tracer_provider(provider)
        _provider = provider
    for exporter in extra_exporters or []:
        _provider.add_span_processor(BatchSpanProcessor(exporter, schedule_delay_millis=1000))
    return _provider


def add_span_processor(processor: SpanProcessor) -> None:
    provider = _provider or setup_tracing("rag-mcp-observability")
    provider.add_span_processor(processor)


def force_flush(timeout_millis: int = 5000) -> None:
    if _provider is not None:
        _provider.force_flush(timeout_millis)


def get_tracer() -> trace.Tracer:
    return trace.get_tracer(TRACER_NAME)


def _clean_attributes(attributes: dict[str, Any] | None) -> dict[str, Any]:
    clean: dict[str, Any] = {}
    for key, value in (attributes or {}).items():
        if value is None:
            continue
        value = redact(value, key)
        if (
            isinstance(value, str | bool | int | float)
            or isinstance(value, list)
            and all(isinstance(v, str | bool | int | float) for v in value)
        ):
            clean[key] = value
        else:
            clean[key] = str(value)
    return clean


@contextmanager
def span(name: str, attributes: dict[str, Any] | None = None) -> Iterator[Span]:
    """Start a span, record duration and exceptions, and set error status on failure."""
    tracer = get_tracer()
    start = time.perf_counter()
    with tracer.start_as_current_span(name, record_exception=False, set_status_on_exception=False) as current:
        for key, value in _clean_attributes(attributes).items():
            current.set_attribute(key, value)
        try:
            yield current
        except Exception as exc:
            current.set_status(Status(StatusCode.ERROR, type(exc).__name__))
            current.set_attribute("error.type", type(exc).__name__)
            current.record_exception(exc, attributes={"exception.message": str(redact(str(exc)))})
            raise
        finally:
            current.set_attribute("duration_ms", round((time.perf_counter() - start) * 1000, 3))


def set_attributes(current: Span, attributes: dict[str, Any]) -> None:
    for key, value in _clean_attributes(attributes).items():
        current.set_attribute(key, value)


def traced(name: str, **static_attributes: Any) -> Callable[[Callable[P, R]], Callable[P, R]]:
    def decorator(func: Callable[P, R]) -> Callable[P, R]:
        @functools.wraps(func)
        def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
            with span(name, static_attributes):
                return func(*args, **kwargs)

        return wrapper

    return decorator


def current_trace_id() -> str | None:
    context = trace.get_current_span().get_span_context()
    return format(context.trace_id, "032x") if context.is_valid else None
