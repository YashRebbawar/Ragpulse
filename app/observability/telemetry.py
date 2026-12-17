"""Telemetry persistence and aggregation for the observability dashboard.

``DatabaseSpanExporter`` stores finished spans (no document contents, attributes
are redacted) in the relational database. It runs inside a ``BatchSpanProcessor``
worker thread, so database latency never blocks request handling.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from typing import Any

from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.sdk.trace.export import SpanExporter, SpanExportResult
from opentelemetry.trace import StatusCode
from sqlalchemy import func, select

from app.database.models import EvaluationRun, QueryLog, SpanRecord
from app.database.session import Database
from app.observability.logging import get_logger, redact

logger = get_logger(__name__)

MAX_ATTRIBUTE_LENGTH = 500


class DatabaseSpanExporter(SpanExporter):
    def __init__(self, database: Database) -> None:
        self._database = database
        self._shutdown = False

    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        if self._shutdown:
            return SpanExportResult.FAILURE
        try:
            records = []
            for s in spans:
                ctx = s.get_span_context()
                if ctx is None or s.start_time is None or s.end_time is None:
                    continue
                attributes = {
                    k: (v[:MAX_ATTRIBUTE_LENGTH] if isinstance(v, str) else v)
                    for k, v in redact(dict(s.attributes or {})).items()
                }
                records.append(
                    SpanRecord(
                        trace_id=format(ctx.trace_id, "032x"),
                        span_id=format(ctx.span_id, "016x"),
                        parent_span_id=format(s.parent.span_id, "016x") if s.parent else None,
                        name=s.name,
                        start_time=datetime.fromtimestamp(s.start_time / 1e9, tz=UTC),
                        duration_ms=(s.end_time - s.start_time) / 1e6,
                        status="ERROR" if s.status.status_code == StatusCode.ERROR else "OK",
                        attributes=attributes,
                    )
                )
            if records:
                with self._database.session() as session:
                    session.add_all(records)
            return SpanExportResult.SUCCESS
        except Exception as exc:  # never propagate telemetry failures
            logger.warning("span persistence failed", extra={"error": str(exc)})
            return SpanExportResult.FAILURE

    def shutdown(self) -> None:
        self._shutdown = True

    def force_flush(self, timeout_millis: int = 30000) -> bool:
        return True


class TelemetryRepository:
    """Read-only aggregations over persisted telemetry."""

    def __init__(self, database: Database) -> None:
        self._database = database

    def span_summary(self, since_hours: int = 24 * 7) -> list[dict[str, Any]]:
        since = datetime.now(UTC) - timedelta(hours=since_hours)
        with self._database.session() as session:
            rows = session.execute(
                select(
                    SpanRecord.name,
                    func.count(SpanRecord.id),
                    func.avg(SpanRecord.duration_ms),
                    func.max(SpanRecord.duration_ms),
                    func.sum((SpanRecord.status == "ERROR").cast(int_type())),
                )
                .where(SpanRecord.start_time >= since)
                .group_by(SpanRecord.name)
                .order_by(func.count(SpanRecord.id).desc())
            ).all()
        return [
            {
                "span": name,
                "count": int(count),
                "avg_ms": round(float(avg or 0), 2),
                "max_ms": round(float(mx or 0), 2),
                "errors": int(errors or 0),
                "error_rate": round(float(errors or 0) / count, 4) if count else 0.0,
            }
            for name, count, avg, mx, errors in rows
        ]

    def recent_spans(self, limit: int = 200, name: str | None = None) -> list[dict[str, Any]]:
        with self._database.session() as session:
            stmt = select(SpanRecord).order_by(SpanRecord.start_time.desc()).limit(limit)
            if name:
                stmt = stmt.where(SpanRecord.name == name)
            spans = session.scalars(stmt).all()
            return [
                {
                    "trace_id": s.trace_id,
                    "span_id": s.span_id,
                    "parent_span_id": s.parent_span_id,
                    "name": s.name,
                    "start_time": s.start_time,
                    "duration_ms": s.duration_ms,
                    "status": s.status,
                    "attributes": s.attributes,
                }
                for s in spans
            ]

    def trace(self, trace_id: str) -> list[dict[str, Any]]:
        with self._database.session() as session:
            spans = session.scalars(
                select(SpanRecord).where(SpanRecord.trace_id == trace_id).order_by(SpanRecord.start_time)
            ).all()
            return [
                {
                    "name": s.name,
                    "span_id": s.span_id,
                    "parent_span_id": s.parent_span_id,
                    "start_time": s.start_time,
                    "duration_ms": s.duration_ms,
                    "status": s.status,
                    "attributes": s.attributes,
                }
                for s in spans
            ]

    def query_stats(self) -> dict[str, Any]:
        with self._database.session() as session:
            row = session.execute(
                select(
                    func.count(QueryLog.id),
                    func.avg(QueryLog.retrieval_latency_ms),
                    func.avg(QueryLog.generation_latency_ms),
                    func.sum(QueryLog.prompt_tokens),
                    func.sum(QueryLog.completion_tokens),
                    func.sum((QueryLog.error.is_not(None)).cast(int_type())),
                )
            ).one()
            models = session.execute(select(QueryLog.model, func.count(QueryLog.id)).group_by(QueryLog.model)).all()
            eval_rows = session.execute(
                select(EvaluationRun.id, EvaluationRun.evaluator, EvaluationRun.duration_seconds)
                .where(EvaluationRun.duration_seconds.is_not(None))
                .order_by(EvaluationRun.created_at)
            ).all()
        total, avg_ret, avg_gen, prompt_tokens, completion_tokens, errors = row
        return {
            "total_queries": int(total or 0),
            "avg_retrieval_latency_ms": float(avg_ret) if avg_ret is not None else None,
            "avg_generation_latency_ms": float(avg_gen) if avg_gen is not None else None,
            "prompt_tokens": int(prompt_tokens or 0),
            "completion_tokens": int(completion_tokens or 0),
            "errors": int(errors or 0),
            "model_usage": {str(m): int(c) for m, c in models},
            "evaluation_durations": [{"run_id": r, "evaluator": e, "duration_seconds": d} for r, e, d in eval_rows],
        }


def int_type():  # small helper so SQL CASTs work on SQLite and PostgreSQL
    from sqlalchemy import Integer

    return Integer
