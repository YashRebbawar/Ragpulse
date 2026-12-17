from __future__ import annotations

import json
from pathlib import Path

import pytest
from sqlalchemy import select

from app.config import Settings
from app.database.models import EvaluationMetric, EvaluationRun, EvaluationSampleResult
from app.evaluation.base import EvalSample, EvaluationError, EvaluationInput, Evaluator, SampleEvaluation
from app.evaluation.dataset import DatasetError, load_dataset
from app.evaluation.deepeval_evaluator import DeepEvalEvaluator
from app.evaluation.offline_evaluator import OfflineEvaluator
from app.evaluation.ragas_evaluator import RAGAS_METRICS, RagasEvaluator
from app.evaluation.runner import EvaluationService, create_evaluator, load_snapshot
from app.rag.prompts import INSUFFICIENT_EVIDENCE_MESSAGE
from app.services import Container
from tests.fixtures.fakes import FakeDeepEvalMetric, FakeRagasMetric

ROOT = Path(__file__).resolve().parents[2]

SAMPLE = EvalSample(
    id="s1",
    question="How many vacation days do employees get?",
    reference="Employees receive 25 days of paid vacation per year.",
    reference_contexts=["Full-time employees receive 25 days of paid vacation per calendar year."],
)
UNANSWERABLE = EvalSample(id="s2", question="Who is the CEO?", reference=INSUFFICIENT_EVIDENCE_MESSAGE)


# ----------------------------------------------------------------------------- dataset
def test_bundled_dataset_is_valid_and_diverse() -> None:
    ds = load_dataset(ROOT / "data" / "evaluation" / "eval_dataset.json")
    assert len(ds.samples) >= 30
    assert set(ds.categories) >= {"factual", "multi_document", "contextual", "ambiguous", "multi_chunk", "unanswerable"}
    assert len(ds.content_hash) == 64
    sub = ds.subset(5)
    assert len(sub.samples) == 5 and sub.content_hash != ds.content_hash
    assert ds.subset(None) is ds


@pytest.mark.parametrize(
    "payload, message",
    [
        ({"samples": []}, "non-empty"),
        ({"samples": [{"id": "a", "question": "q"}]}, "missing required field"),
        ({"samples": [{"id": "a", "question": "q", "reference": "r"}] * 2}, "Duplicate"),
        ({"samples": [{"id": "a", "question": " ", "reference": "r"}]}, "empty"),
    ],
)
def test_dataset_validation(tmp_path: Path, payload: dict, message: str) -> None:
    path = tmp_path / "d.json"
    path.write_text(json.dumps(payload))
    with pytest.raises(DatasetError, match=message):
        load_dataset(path)


def test_dataset_missing_and_invalid_json(tmp_path: Path) -> None:
    with pytest.raises(DatasetError, match="not found"):
        load_dataset(tmp_path / "nope.json")
    (tmp_path / "bad.json").write_text("{")
    with pytest.raises(DatasetError, match="Invalid"):
        load_dataset(tmp_path / "bad.json")


# ----------------------------------------------------------------------------- offline evaluator
def test_offline_evaluator_scores_good_answer_high() -> None:
    ev = OfflineEvaluator()
    good = EvaluationInput(
        SAMPLE, "Full-time employees receive 25 days of paid vacation per calendar year. [1]", SAMPLE.reference_contexts
    )
    bad = EvaluationInput(SAMPLE, "The office has a nice coffee machine. [1]", ["Parental leave is 20 weeks."])
    g, b = ev.evaluate([good, bad])
    for metric in ("faithfulness", "answer_correctness", "context_precision", "context_recall"):
        assert g.scores[metric] > b.scores[metric], metric
    assert g.scores["faithfulness"] == 1.0 and b.scores["faithfulness"] == 0.0
    assert all(0.0 <= v <= 1.0 for v in g.scores.values())


def test_offline_evaluator_unanswerable_semantics() -> None:
    ev = OfflineEvaluator()
    refused, hallucinated = ev.evaluate(
        [
            EvaluationInput(UNANSWERABLE, INSUFFICIENT_EVIDENCE_MESSAGE, []),
            EvaluationInput(UNANSWERABLE, "The CEO is Jane Doe. [1]", ["Some context."]),
        ]
    )
    assert refused.scores["answer_correctness"] == 1.0 and refused.scores["answer_relevancy"] == 1.0
    assert hallucinated.scores["answer_correctness"] == 0.0
    assert refused.not_applicable == ["context_precision", "context_recall"]
    wrong_refusal = ev.evaluate([EvaluationInput(SAMPLE, INSUFFICIENT_EVIDENCE_MESSAGE, [])])[0]
    assert wrong_refusal.scores["answer_correctness"] == 0.0 and wrong_refusal.scores["answer_relevancy"] == 0.0


def test_offline_context_precision_is_rank_aware() -> None:
    ev = OfflineEvaluator()
    rel, irr = SAMPLE.reference_contexts[0], "Unrelated content about dashboards."
    assert ev.context_precision([rel, irr], SAMPLE) == 1.0
    assert ev.context_precision([irr, rel], SAMPLE) == 0.5
    assert ev.context_precision([irr], SAMPLE) == 0.0


# ----------------------------------------------------------------------------- RAGAS adapter
def _ragas(settings: Settings, metrics: dict) -> RagasEvaluator:
    return RagasEvaluator(settings, metric_factory=lambda _s: metrics)


def test_ragas_evaluator_with_mocked_metrics(settings: Settings) -> None:
    fakes = {m: FakeRagasMetric(0.9) for m in RAGAS_METRICS}
    inputs = [EvaluationInput(SAMPLE, "25 days [1]", ["ctx"]), EvaluationInput(UNANSWERABLE, "refuse", [])]
    out = _ragas(settings, fakes).evaluate(inputs)
    assert out[0].scores == {m: 0.9 for m in RAGAS_METRICS}
    assert set(out[1].not_applicable) == {"context_precision", "context_recall"}
    call = fakes["context_recall"].calls[0]
    assert call == {"user_input": SAMPLE.question, "retrieved_contexts": ["ctx"], "reference": SAMPLE.reference}
    assert fakes["faithfulness"].calls[1]["retrieved_contexts"] == [""]  # empty contexts are padded
    assert fakes["answer_relevancy"].calls[0] == {"user_input": SAMPLE.question, "response": "25 days [1]"}


def test_ragas_per_metric_failures_are_isolated(settings: Settings) -> None:
    fakes = {m: FakeRagasMetric(0.5) for m in RAGAS_METRICS}
    fakes["faithfulness"] = FakeRagasMetric(error=TimeoutError("slow"))
    fakes["answer_relevancy"] = FakeRagasMetric(float("nan"))
    out = _ragas(settings, fakes).evaluate([EvaluationInput(SAMPLE, "a", ["c"])])[0]
    assert out.scores["faithfulness"] is None and "TimeoutError" in out.errors["faithfulness"]
    assert out.scores["answer_relevancy"] is None and "NaN" in out.errors["answer_relevancy"]
    assert out.scores["context_recall"] == 0.5


def test_ragas_total_failure_raises_evaluation_error(settings: Settings) -> None:
    fakes = {m: FakeRagasMetric(error=RuntimeError("401 invalid key")) for m in RAGAS_METRICS}
    with pytest.raises(EvaluationError, match="All RAGAS"):
        _ragas(settings, fakes).evaluate([EvaluationInput(SAMPLE, "a", ["c"])])

    def broken_factory(_s: Settings) -> dict:
        raise RuntimeError("cannot build")

    with pytest.raises(EvaluationError, match="initialise"):
        RagasEvaluator(settings, metric_factory=broken_factory).evaluate([EvaluationInput(SAMPLE, "a", ["c"])])


def test_ragas_without_api_key_fails_cleanly(settings: Settings) -> None:
    with pytest.raises(EvaluationError, match="OPENAI_API_KEY"):
        RagasEvaluator(settings).evaluate([EvaluationInput(SAMPLE, "a", ["c"])])


async def test_ragas_evaluator_inside_running_event_loop(settings: Settings) -> None:
    fakes = {m: FakeRagasMetric(0.7) for m in RAGAS_METRICS}
    out = _ragas(settings, fakes).evaluate([EvaluationInput(SAMPLE, "a", ["c"])])
    assert out[0].scores["faithfulness"] == 0.7


# ----------------------------------------------------------------------------- DeepEval adapter
def test_deepeval_adapter_with_mocked_metrics(settings: Settings) -> None:
    from app.evaluation.deepeval_evaluator import DEEPEVAL_METRICS

    factories = {m: (lambda: FakeDeepEvalMetric(0.6)) for m in DEEPEVAL_METRICS}
    factories["answer_correctness"] = lambda: FakeDeepEvalMetric(error=ValueError("bad json"))
    ev = DeepEvalEvaluator(settings, metric_factory=lambda _s: factories, test_case_factory=lambda item: item)
    out = ev.evaluate([EvaluationInput(SAMPLE, "a", ["c"]), EvaluationInput(UNANSWERABLE, "r", [])])
    assert out[0].scores["faithfulness"] == 0.6 and out[0].scores["contextual_relevancy"] == 0.6
    assert out[0].scores["answer_correctness"] is None and "ValueError" in out[0].errors["answer_correctness"]
    assert "context_recall" in out[1].not_applicable
    all_fail = {m: (lambda: FakeDeepEvalMetric(error=RuntimeError("x"))) for m in DEEPEVAL_METRICS}
    with pytest.raises(EvaluationError):
        DeepEvalEvaluator(settings, metric_factory=lambda _s: all_fail, test_case_factory=lambda i: i).evaluate(
            [EvaluationInput(SAMPLE, "a", ["c"])]
        )


def test_deepeval_without_key_fails_cleanly(settings: Settings) -> None:
    with pytest.raises(EvaluationError, match="OPENAI_API_KEY"):
        DeepEvalEvaluator(settings).evaluate([EvaluationInput(SAMPLE, "a", ["c"])])


def test_create_evaluator_switches_by_configuration(settings: Settings) -> None:
    assert create_evaluator(settings).name == "offline"
    assert create_evaluator(settings, "ragas").name == "ragas"
    assert create_evaluator(settings.with_overrides({"evaluator": "deepeval"})).name == "deepeval"


# ----------------------------------------------------------------------------- evaluation service
def test_evaluation_run_persists_results(indexed_container: Container) -> None:
    snapshot = EvaluationService(indexed_container).run(limit=12)
    assert snapshot.status == "completed" and snapshot.error is None
    assert snapshot.sample_count == 12 and snapshot.evaluator == "offline"
    for metric in (
        "faithfulness",
        "answer_relevancy",
        "context_precision",
        "context_recall",
        "answer_correctness",
        "retrieval_latency_ms",
        "generation_latency_ms",
        "total_tokens",
    ):
        assert snapshot.metrics[metric].mean is not None, metric
    assert set(snapshot.sample_scores) == {f"q{i:03d}" for i in range(1, 13)}
    with indexed_container.database.session() as s:
        run = s.get(EvaluationRun, snapshot.run_id)
        assert run is not None and run.completed_at is not None and run.duration_seconds > 0
        assert len(s.scalars(select(EvaluationMetric).where(EvaluationMetric.run_id == run.id)).all()) == 8
        assert len(s.scalars(select(EvaluationSampleResult)).all()) == 12
    results = indexed_container.settings.data_dir / "results"
    data = json.loads((results / f"{snapshot.run_id}.json").read_text())
    assert data["run"]["run_id"] == snapshot.run_id and len(data["samples"]) == 12
    csv_text = (results / f"{snapshot.run_id}.csv").read_text()
    assert csv_text.splitlines()[0].startswith("sample_id,category,question")
    assert len(csv_text.splitlines()) == 13
    assert "## Aggregate metrics" in (results / f"{snapshot.run_id}.md").read_text()
    loaded = load_snapshot(indexed_container, snapshot.run_id)
    assert loaded is not None and loaded.metrics["faithfulness"] == snapshot.metrics["faithfulness"]
    assert loaded.sample_scores["q001"]["faithfulness"] == snapshot.sample_scores["q001"]["faithfulness"]


class _FailingEvaluator(Evaluator):
    name = "ragas"
    version = "test"
    metrics = RAGAS_METRICS

    def evaluate(self, inputs: list[EvaluationInput]) -> list[SampleEvaluation]:
        raise EvaluationError("evaluation LLM unavailable")


def test_failed_evaluation_is_not_a_low_score(indexed_container: Container) -> None:
    snapshot = EvaluationService(indexed_container, evaluator=_FailingEvaluator()).run(limit=3)
    assert snapshot.status == "failed"
    assert snapshot.error == "evaluation LLM unavailable"
    assert snapshot.metrics == {}  # no fabricated or zero scores
    with indexed_container.database.session() as s:
        assert s.scalars(select(EvaluationMetric)).all() == []


def test_load_snapshot_missing(container: Container) -> None:
    assert load_snapshot(container, "missing") is None
