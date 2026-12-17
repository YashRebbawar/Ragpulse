"""Shared fixtures. Everything runs offline: in-memory SQLite, in-memory Qdrant,
hashing embeddings, extractive/fake LLMs. No paid API calls."""

from __future__ import annotations

import shutil
from collections.abc import Iterator
from pathlib import Path

import pytest
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from app.config import Settings
from app.observability.tracing import add_span_processor, setup_tracing
from app.services import Container

ROOT = Path(__file__).resolve().parent.parent
ADMIN_TOKEN = "test-admin-token-0123456789"


@pytest.fixture(scope="session")
def span_exporter() -> InMemorySpanExporter:
    setup_tracing("rag-mcp-observability-tests")
    exporter = InMemorySpanExporter()
    add_span_processor(SimpleSpanProcessor(exporter))
    return exporter


@pytest.fixture
def spans(span_exporter: InMemorySpanExporter) -> Iterator[InMemorySpanExporter]:
    span_exporter.clear()
    yield span_exporter
    span_exporter.clear()


def make_settings(tmp_path: Path, **overrides: object) -> Settings:
    docs = tmp_path / "documents"
    if not docs.exists():
        shutil.copytree(ROOT / "data" / "documents", docs)
    (tmp_path / "evaluation").mkdir(exist_ok=True)
    shutil.copy(ROOT / "data" / "evaluation" / "eval_dataset.json", tmp_path / "evaluation" / "eval_dataset.json")
    values: dict[str, object] = {
        "data_dir": tmp_path,
        "documents_dir": docs,
        "upload_dir": tmp_path / "uploads",
        "database_url": "sqlite:///:memory:",
        "qdrant_url": "",
        "qdrant_path": ":memory:",
        "embedding_provider": "hashing",
        "embedding_model": "hashing-v1",
        "embedding_dimensions": 384,
        "llm_provider": "extractive",
        "evaluator": "offline",
        "persist_spans": False,
        "otel_exporter_otlp_endpoint": "",
        "admin_api_token": ADMIN_TOKEN,
        "openai_api_key": None,
        "langfuse_public_key": None,
        "langfuse_secret_key": None,
        "eval_dataset_path": tmp_path / "evaluation" / "eval_dataset.json",
        "baseline_file": tmp_path / "baselines" / "approved_baseline.json",
        "thresholds_path": ROOT / "config" / "quality_thresholds.json",
        "rate_limit_per_minute": 10_000,
    }
    values.update(overrides)
    return Settings(_env_file=None, **values)  # type: ignore[call-arg]


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return make_settings(tmp_path)


@pytest.fixture
def container(settings: Settings, span_exporter: InMemorySpanExporter) -> Iterator[Container]:
    c = Container(settings, setup_observability=False)
    yield c
    c.close()


@pytest.fixture
def indexed_container(container: Container) -> Container:
    container.ensure_corpus_indexed()
    return container
