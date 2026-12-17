"""Tracing, span persistence, Langfuse fail-safety and log redaction."""

from __future__ import annotations

import io
import json
import logging

import pytest
from opentelemetry.trace import StatusCode

from app.evaluation.runner import EvaluationService
from app.observability.langfuse_client import LangfuseClient
from app.observability.logging import JsonFormatter, redact, redact_text
from app.observability.telemetry import DatabaseSpanExporter, TelemetryRepository
from app.observability.tracing import current_trace_id, span, traced
from app.services import Container
from tests.fixtures.fakes import FakeLangfuseSDK


def _names(spans) -> list[str]:  # type: ignore[no-untyped-def]
    return [s.name for s in spans.get_finished_spans()]


def test_pipeline_emits_expected_spans(indexed_container: Container, spans) -> None:  # type: ignore[no-untyped-def]
    indexed_container.pipeline.ask("How many vacation days do employees get?")
    names = _names(spans)
    for expected in (
        "rag.request",
        "rag.retrieval",
        "embedding.query",
        "vectorstore.query",
        "rag.rerank",
        "rag.context_assembly",
        "llm.generation",
    ):
        assert expected in names, expected
    finished = {s.name: s for s in spans.get_finished_spans()}
    request = finished["rag.request"]
    assert request.attributes["rag.channel"] and request.attributes["duration_ms"] > 0
    trace_ids = {s.context.trace_id for s in spans.get_finished_spans()}
    assert len(trace_ids) == 1  # one trace per request
    assert finished["llm.generation"].parent.span_id is not None


def test_ingestion_and_evaluation_spans(container: Container, spans) -> None:  # type: ignore[no-untyped-def]
    container.ensure_corpus_indexed()
    EvaluationService(container).run(limit=2)
    names = set(_names(spans))
    assert {"ingestion.document", "ingestion.chunking", "embedding.generate", "evaluation.run"} <= names


def test_span_error_status_and_redaction(spans) -> None:  # type: ignore[no-untyped-def]
    with pytest.raises(ValueError), span("unit.fail", {"api_key": "sk-abcdefghijklmnopqrstuvwxyz123456", "n": 1}):
        raise ValueError("boom")
    s = spans.get_finished_spans()[-1]
    assert s.status.status_code == StatusCode.ERROR
    assert s.attributes["api_key"] == "[REDACTED]" and s.attributes["n"] == 1

    @traced("unit.decorated", component="x")
    def f() -> str | None:
        return current_trace_id()

    assert f() is not None and spans.get_finished_spans()[-1].name == "unit.decorated"


def test_database_span_exporter_and_repository(container: Container, spans) -> None:  # type: ignore[no-untyped-def]
    with span("unit.parent", {"password": "hunter2", "long": "x" * 2000}), span("unit.child"):
        pass
    with pytest.raises(RuntimeError), span("unit.parent"):
        raise RuntimeError("x")
    exporter = DatabaseSpanExporter(container.database)
    assert exporter.export(spans.get_finished_spans()).name == "SUCCESS"
    repo = TelemetryRepository(container.database)
    summary = {row["span"]: row for row in repo.span_summary()}
    assert summary["unit.parent"]["count"] == 2 and summary["unit.parent"]["errors"] == 1
    assert summary["unit.parent"]["error_rate"] == 0.5
    recent = repo.recent_spans(name="unit.parent")
    stored = next(r for r in recent if r["status"] == "OK")
    assert stored["attributes"]["password"] == "[REDACTED]" and len(stored["attributes"]["long"]) == 500
    tree = repo.trace(stored["trace_id"])
    assert [t["name"] for t in tree] == ["unit.parent", "unit.child"] or len(tree) == 2
    exporter.shutdown()
    assert exporter.export(spans.get_finished_spans()).name == "FAILURE"


def test_exporter_never_raises(container: Container, spans, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    with span("unit.x"):
        pass

    def broken():  # type: ignore[no-untyped-def]
        raise RuntimeError("db down")

    monkeypatch.setattr(container.database, "session", broken)
    assert DatabaseSpanExporter(container.database).export(spans.get_finished_spans()).name == "FAILURE"


def test_query_stats(indexed_container: Container) -> None:
    indexed_container.pipeline.ask("How many vacation days do employees get?")
    indexed_container.pipeline.ask("What is the uptime SLA for the Enterprise plan?")
    stats = TelemetryRepository(indexed_container.database).query_stats()
    assert stats["total_queries"] == 2 and stats["errors"] == 0
    assert stats["avg_retrieval_latency_ms"] > 0 and stats["model_usage"] == {"extractive-v1": 2}


# ----------------------------------------------------------------------------- Langfuse
def test_langfuse_disabled_is_noop(settings) -> None:  # type: ignore[no-untyped-def]
    client = LangfuseClient(settings)
    assert not client.enabled and client.health() == {"enabled": False}
    with client.observation("x") as obs:
        obs.update(output="y")
        assert obs.trace_id is None
    client.score("m", 0.5)
    client.event("e")
    client.flush()


def test_langfuse_records_pipeline_and_scores(indexed_container: Container) -> None:
    fake = FakeLangfuseSDK()
    indexed_container._langfuse = LangfuseClient(indexed_container.settings, client=fake)
    answer = indexed_container.pipeline.ask("How many vacation days do employees get?")
    names = [o.name for o in fake.observations]
    assert {"rag-request", "retrieval", "generation"} <= set(names)
    assert answer.langfuse_trace_id is not None
    EvaluationService(indexed_container).run(limit=2)
    assert {s["name"] for s in fake.scores} >= {"faithfulness", "answer_correctness"}
    assert fake.flushed >= 1


def test_langfuse_failures_never_break_requests(indexed_container: Container) -> None:
    indexed_container._langfuse = LangfuseClient(indexed_container.settings, client=FakeLangfuseSDK(fail=True))
    answer = indexed_container.pipeline.ask("How many vacation days do employees get?")
    assert "25" in answer.answer
    indexed_container.langfuse.score("x", 1.0)
    indexed_container.langfuse.event("x")
    indexed_container.langfuse.flush()


def test_langfuse_observation_marks_errors() -> None:
    from app.config import Settings

    fake = FakeLangfuseSDK()
    client = LangfuseClient(Settings(_env_file=None), client=fake)  # type: ignore[call-arg]
    with pytest.raises(KeyError), client.observation("op"):
        raise KeyError("k")
    assert fake.observations[-1].updates[-1]["level"] == "ERROR"


# ----------------------------------------------------------------------------- logging
@pytest.mark.parametrize(
    "text, secret",
    [
        ("key sk-proj-abcdefghijklmnopqrstuvwx", "sk-proj-abcdefghijklmnopqrstuvwx"),
        ("Authorization: Bearer abc.def.ghi", "abc.def.ghi"),
        ("postgresql+psycopg://rag:supersecret@db:5432/rag", "supersecret"),
        ("pk-lf-1234567890abcdef", "pk-lf-1234567890abcdef"),
    ],
)
def test_redact_text(text: str, secret: str) -> None:
    assert secret not in redact_text(text)


def test_redact_nested() -> None:
    data = {"openai_api_key": "x", "nested": {"token": "t", "ok": [1, {"secret": "s"}]}, "query": "fine"}
    out = redact(data)
    assert out["openai_api_key"] == "[REDACTED]" and out["nested"]["token"] == "[REDACTED]"
    assert out["nested"]["ok"][1]["secret"] == "[REDACTED]" and out["query"] == "fine"


def test_json_formatter_redacts_extras() -> None:
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    handler.setFormatter(JsonFormatter())
    log = logging.getLogger("unit.json")
    log.addHandler(handler)
    log.propagate = False
    log.warning("connecting to postgresql://u:pw123@h/db", extra={"admin_token": "abc", "count": 3})
    record = json.loads(stream.getvalue())
    assert record["level"] == "WARNING" and record["count"] == 3
    assert record["admin_token"] == "[REDACTED]" and "pw123" not in record["message"]
