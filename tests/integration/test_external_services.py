"""Optional integration tests against real services.

Excluded by default (``-m 'not integration'``). Run with ``pytest -m integration`` after setting the
relevant variables. Each test is skipped when its service is not configured; these may incur API costs.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from app.config import Settings
from app.evaluation.base import EvalSample, EvaluationInput
from app.services import Container
from tests.conftest import make_settings

pytestmark = pytest.mark.integration


def _require(*names: str) -> None:
    missing = [n for n in names if not os.environ.get(n)]
    if missing:
        pytest.skip(f"not configured: {', '.join(missing)}")


def test_qdrant_server_round_trip(tmp_path: Path) -> None:
    _require("QDRANT_URL")
    container = Container(
        make_settings(tmp_path, qdrant_url=os.environ["QDRANT_URL"], qdrant_collection_prefix="itest"),
        setup_observability=False,
    )
    container.ensure_corpus_indexed()
    assert container.store.count() > 0
    results = container.retriever.retrieve("vacation days").chunks
    assert results and results[0].filename
    container.qdrant_client.delete_collection(container.store.collection_name)


def test_openai_generation(tmp_path: Path) -> None:
    _require("OPENAI_API_KEY")
    container = Container(
        make_settings(tmp_path, llm_provider="openai", openai_api_key=os.environ["OPENAI_API_KEY"]),
        setup_observability=False,
    )
    container.ensure_corpus_indexed()
    answer = container.pipeline.ask("How many vacation days do employees get?")
    assert "25" in answer.answer and answer.citations


def test_ragas_real_evaluation() -> None:
    _require("OPENAI_API_KEY")
    from app.evaluation.ragas_evaluator import RagasEvaluator

    settings = Settings(_env_file=None, openai_api_key=os.environ["OPENAI_API_KEY"])  # type: ignore[call-arg]
    sample = EvalSample(
        id="i1",
        question="How many vacation days?",
        reference="25 days of paid vacation per year.",
        reference_contexts=["Employees receive 25 days of paid vacation per year."],
    )
    result = RagasEvaluator(settings).evaluate(
        [EvaluationInput(sample, "Employees get 25 days of paid vacation per year. [1]", sample.reference_contexts)]
    )[0]
    assert result.scores["faithfulness"] is not None and result.scores["faithfulness"] > 0.5


def test_langfuse_connectivity(tmp_path: Path) -> None:
    _require("LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY")
    container = Container(
        make_settings(
            tmp_path,
            langfuse_public_key=os.environ["LANGFUSE_PUBLIC_KEY"],
            langfuse_secret_key=os.environ["LANGFUSE_SECRET_KEY"],
            langfuse_host=os.environ.get("LANGFUSE_HOST", "https://cloud.langfuse.com"),
        ),
        setup_observability=False,
    )
    assert container.langfuse.enabled
    container.ensure_corpus_indexed()
    answer = container.pipeline.ask("How many vacation days do employees get?")
    container.langfuse.flush()
    assert answer.langfuse_trace_id


def test_postgres_database(tmp_path: Path) -> None:
    _require("TEST_DATABASE_URL")
    container = Container(
        make_settings(tmp_path, database_url=os.environ["TEST_DATABASE_URL"]), setup_observability=False
    )
    assert container.database.ping() and container.database.dialect == "postgresql"
