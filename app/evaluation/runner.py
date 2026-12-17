"""Evaluation orchestration.

load dataset -> make sure the corpus is indexed for this configuration -> run the
RAG pipeline for every sample -> score with the configured evaluator -> persist
(database + JSON/CSV) -> push scores to Langfuse.

An evaluation that cannot run (missing API key, evaluator crash) is stored with
``status=failed`` and *no* metric values: failures are never confused with low
quality scores.
"""

from __future__ import annotations

import statistics
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from sqlalchemy import select

from app.config import EvaluatorName, Settings
from app.database.models import (
    ConfigSnapshot,
    EvaluationMetric,
    EvaluationRun,
    EvaluationSampleResult,
)
from app.evaluation.base import EvalSample, EvaluationError, EvaluationInput, Evaluator, SampleEvaluation
from app.evaluation.dataset import EvalDataset, load_dataset
from app.evaluation.reports import render_evaluation_report, write_run_results
from app.observability.logging import get_logger
from app.observability.tracing import current_trace_id, set_attributes, span
from app.regression.fingerprint import fingerprint_config, git_commit
from app.regression.models import PERFORMANCE_METRICS, MetricSummary, RunSnapshot

if TYPE_CHECKING:
    from app.services import Container

logger = get_logger(__name__)


def new_run_id() -> str:
    import uuid

    return f"RAG-{datetime.now(UTC):%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:4]}"


def create_evaluator(settings: Settings, name: str | None = None) -> Evaluator:
    chosen = EvaluatorName(name or settings.evaluator)
    if chosen == EvaluatorName.RAGAS:
        from app.evaluation.ragas_evaluator import RagasEvaluator

        return RagasEvaluator(settings)
    if chosen == EvaluatorName.DEEPEVAL:
        from app.evaluation.deepeval_evaluator import DeepEvalEvaluator

        return DeepEvalEvaluator(settings)
    from app.evaluation.offline_evaluator import OfflineEvaluator

    return OfflineEvaluator()


@dataclass(slots=True)
class PipelineOutput:
    sample: EvalSample
    answer: str
    contexts: list[str]
    retrieval_latency_ms: float | None
    generation_latency_ms: float | None
    total_tokens: int | None
    trace_id: str | None
    error: str | None = None


def summarise(values: list[float | None], not_applicable: int = 0) -> MetricSummary:
    present = [v for v in values if v is not None]
    missing = len(values) - len(present)
    return MetricSummary(
        mean=round(statistics.fmean(present), 6) if present else None,
        std=round(statistics.pstdev(present), 6) if len(present) > 1 else (0.0 if present else None),
        count=len(present),
        missing=missing,
    )


class EvaluationService:
    def __init__(self, container: Container, evaluator: Evaluator | None = None) -> None:
        self.container = container
        self._evaluator = evaluator

    @property
    def settings(self) -> Settings:
        return self.container.settings

    def run(
        self,
        dataset_path: Path | None = None,
        evaluator: Evaluator | None = None,
        limit: int | None = None,
        experiment_id: str | None = None,
        run_id: str | None = None,
    ) -> RunSnapshot:
        settings = self.settings
        dataset = load_dataset(dataset_path or settings.eval_dataset_path).subset(limit)
        evaluator = evaluator or self._evaluator or create_evaluator(settings)
        run_id = run_id or new_run_id()
        config = {
            **settings.rag_config(),
            "eval_llm_model": settings.eval_llm_model if evaluator.name != "offline" else None,
            "eval_embedding_model": settings.eval_embedding_model if evaluator.name != "offline" else None,
            "dataset_version": dataset.version,
        }
        fingerprint = fingerprint_config(config, dataset.version)
        start = time.perf_counter()

        with span(
            "evaluation.run",
            {
                "evaluation.run_id": run_id,
                "evaluation.evaluator": evaluator.name,
                "evaluation.samples": len(dataset.samples),
            },
        ) as root:
            self._create_run(run_id, dataset, evaluator, fingerprint, config, experiment_id)
            error: str | None = None
            outputs: list[PipelineOutput] = []
            evaluations: list[SampleEvaluation] = []
            try:
                self.container.ensure_corpus_indexed()
                outputs = self._run_pipeline(dataset)
                inputs = [
                    EvaluationInput(sample=o.sample, answer=o.answer, contexts=o.contexts)
                    for o in outputs
                    if o.error is None
                ]
                with span("evaluation.scoring", {"evaluation.evaluator": evaluator.name}):
                    evaluations = evaluator.evaluate(inputs) if inputs else []
                if not inputs:
                    raise EvaluationError("RAG pipeline failed for every sample")
            except EvaluationError as exc:
                error = str(exc)
            except Exception as exc:
                logger.exception("evaluation run crashed", extra={"run_id": run_id})
                error = f"{type(exc).__name__}: {exc}"
            duration = time.perf_counter() - start
            snapshot = self._finalise(
                run_id,
                dataset,
                evaluator,
                fingerprint,
                config,
                outputs,
                evaluations,
                error,
                duration,
                current_trace_id(),
            )
            set_attributes(root, {"evaluation.status": snapshot.status, "evaluation.duration_s": duration})
        self._push_scores(outputs, evaluations, run_id)
        logger.info(
            "evaluation run finished",
            extra={"run_id": run_id, "status": snapshot.status, "duration_s": round(duration, 2)},
        )
        return snapshot

    # ------------------------------------------------------------------------------
    def _create_run(
        self,
        run_id: str,
        dataset: EvalDataset,
        evaluator: Evaluator,
        fingerprint: str,
        config: dict[str, Any],
        experiment_id: str | None,
    ) -> None:
        with self.container.database.session() as session:
            if session.get(ConfigSnapshot, fingerprint) is None:
                session.add(ConfigSnapshot(fingerprint=fingerprint, config=config))
            session.add(
                EvaluationRun(
                    id=run_id,
                    status="running",
                    evaluator=evaluator.name,
                    evaluator_version=evaluator.version,
                    dataset_name=dataset.name,
                    dataset_version=dataset.version,
                    dataset_hash=dataset.content_hash,
                    config_fingerprint=fingerprint,
                    git_commit=git_commit(),
                    sample_count=len(dataset.samples),
                    experiment_id=experiment_id,
                    trace_id=current_trace_id(),
                )
            )

    def _run_pipeline(self, dataset: EvalDataset) -> list[PipelineOutput]:
        pipeline = self.container.pipeline
        outputs = []
        for sample in dataset.samples:
            try:
                result = pipeline.ask(sample.question, channel="evaluation")
                gen = result.generation
                outputs.append(
                    PipelineOutput(
                        sample=sample,
                        answer=result.answer,
                        contexts=[c.text for c in result.contexts],
                        retrieval_latency_ms=result.retrieval_latency_ms,
                        generation_latency_ms=result.generation_latency_ms,
                        total_tokens=gen.total_tokens if gen else 0,
                        trace_id=result.langfuse_trace_id or result.trace_id,
                    )
                )
            except Exception as exc:
                logger.warning("pipeline failed for sample", extra={"sample_id": sample.id, "error": str(exc)})
                outputs.append(
                    PipelineOutput(sample, "", [], None, None, None, None, error=f"{type(exc).__name__}: {exc}")
                )
        return outputs

    def _finalise(
        self,
        run_id: str,
        dataset: EvalDataset,
        evaluator: Evaluator,
        fingerprint: str,
        config: dict[str, Any],
        outputs: list[PipelineOutput],
        evaluations: list[SampleEvaluation],
        error: str | None,
        duration: float,
        trace_id: str | None,
    ) -> RunSnapshot:
        by_id = {e.sample_id: e for e in evaluations}
        metric_names = list(evaluator.metrics)
        metrics: dict[str, MetricSummary] = {}
        sample_scores: dict[str, dict[str, float | None]] = {}
        failed_samples = sum(1 for o in outputs if o.error)

        if error is None:
            for metric in metric_names:
                values = []
                for o in outputs:
                    ev = by_id.get(o.sample.id)
                    if ev is not None and metric in ev.not_applicable:
                        continue
                    values.append(ev.scores.get(metric) if ev else None)
                metrics[metric] = summarise(values)
            for perf, attr in (
                ("retrieval_latency_ms", "retrieval_latency_ms"),
                ("generation_latency_ms", "generation_latency_ms"),
                ("total_tokens", "total_tokens"),
            ):
                metrics[perf] = summarise([getattr(o, attr) for o in outputs])
            for o in outputs:
                ev = by_id.get(o.sample.id)
                scores: dict[str, float | None] = dict(ev.scores) if ev else {}
                scores.update(
                    {
                        "retrieval_latency_ms": o.retrieval_latency_ms,
                        "generation_latency_ms": o.generation_latency_ms,
                        "total_tokens": float(o.total_tokens) if o.total_tokens is not None else None,
                    }
                )
                sample_scores[o.sample.id] = scores

        if error is not None:
            status = "failed"
        elif failed_samples or any(e.errors for e in evaluations):
            status = "partial"
        else:
            status = "completed"

        category: dict[str, dict[str, list[float]]] = {}
        for o in outputs:
            ev = by_id.get(o.sample.id)
            if not ev:
                continue
            for metric, value in ev.scores.items():
                if value is not None:
                    category.setdefault(o.sample.category, {}).setdefault(metric, []).append(value)
        breakdown = {cat: {m: round(statistics.fmean(v), 4) for m, v in vals.items()} for cat, vals in category.items()}

        summary = {
            "metrics": {k: v.model_dump() for k, v in metrics.items()},
            "category_breakdown": breakdown,
            "categories": dataset.categories,
            "duration_seconds": round(duration, 3),
        }
        completed_at = datetime.now(UTC)
        with self.container.database.session() as session:
            run = session.get(EvaluationRun, run_id)
            assert run is not None
            run.status = status
            run.error = error
            run.failed_sample_count = failed_samples
            run.duration_seconds = round(duration, 3)
            run.summary = summary
            run.completed_at = completed_at
            run.trace_id = run.trace_id or trace_id
            for name, m in metrics.items():
                session.add(
                    EvaluationMetric(run_id=run_id, name=name, mean=m.mean, std=m.std, count=m.count, missing=m.missing)
                )
            for o in outputs:
                ev = by_id.get(o.sample.id)
                session.add(
                    EvaluationSampleResult(
                        run_id=run_id,
                        sample_id=o.sample.id,
                        category=o.sample.category,
                        question=o.sample.question,
                        answer=o.answer,
                        reference=o.sample.reference,
                        contexts=o.contexts,
                        scores={
                            **(ev.scores if ev else {}),
                            **({"_errors": ev.errors} if ev and ev.errors else {}),
                            **({"_not_applicable": ev.not_applicable} if ev and ev.not_applicable else {}),
                        },
                        retrieval_latency_ms=o.retrieval_latency_ms,
                        generation_latency_ms=o.generation_latency_ms,
                        total_tokens=o.total_tokens,
                        error=o.error,
                    )
                )
            created_at = run.created_at

        snapshot = RunSnapshot(
            run_id=run_id,
            status=status,
            evaluator=evaluator.name,
            dataset_name=dataset.name,
            dataset_version=dataset.version,
            dataset_hash=dataset.content_hash,
            config_fingerprint=fingerprint,
            config=config,
            git_commit=git_commit(),
            created_at=_aware(created_at),
            sample_count=len(dataset.samples),
            failed_sample_count=failed_samples,
            metrics=metrics,
            sample_scores=sample_scores,
            error=error,
        )
        try:
            samples = [
                {
                    "sample_id": o.sample.id,
                    "category": o.sample.category,
                    "question": o.sample.question,
                    "reference": o.sample.reference,
                    "answer": o.answer,
                    "contexts": o.contexts,
                    "scores": (by_id[o.sample.id].scores if o.sample.id in by_id else {}),
                    "metric_errors": (by_id[o.sample.id].errors if o.sample.id in by_id else {}),
                    "retrieval_latency_ms": o.retrieval_latency_ms,
                    "generation_latency_ms": o.generation_latency_ms,
                    "total_tokens": o.total_tokens,
                    "error": o.error,
                }
                for o in outputs
            ]
            results_dir = self.settings.data_dir / "results"
            write_run_results(
                results_dir,
                snapshot,
                samples,
                {"category_breakdown": breakdown, "evaluator_version": evaluator.version},
            )
            (results_dir / f"{run_id}.md").write_text(render_evaluation_report(snapshot, breakdown))
        except OSError as exc:
            logger.warning("could not write evaluation result files", extra={"error": str(exc)})
        return snapshot

    def _push_scores(self, outputs: list[PipelineOutput], evaluations: list[SampleEvaluation], run_id: str) -> None:
        langfuse = self.container.langfuse
        if not langfuse.enabled:
            return
        by_id = {e.sample_id: e for e in evaluations}
        for o in outputs:
            ev = by_id.get(o.sample.id)
            if not ev or not o.trace_id:
                continue
            for metric, value in ev.scores.items():
                if value is not None:
                    langfuse.score(metric, value, trace_id=o.trace_id, comment=f"evaluation run {run_id}")
        langfuse.flush()


def _aware(value: datetime | None) -> datetime | None:
    """SQLite drops tzinfo; all stored timestamps are UTC."""
    if value is not None and value.tzinfo is None:
        return value.replace(tzinfo=UTC)
    return value


def load_snapshot(container: Container, run_id: str) -> RunSnapshot | None:
    with container.database.session() as session:
        run = session.get(EvaluationRun, run_id)
        if run is None:
            return None
        snapshot_config = session.get(ConfigSnapshot, run.config_fingerprint)
        metric_rows = session.scalars(select(EvaluationMetric).where(EvaluationMetric.run_id == run_id)).all()
        sample_rows = session.scalars(
            select(EvaluationSampleResult).where(EvaluationSampleResult.run_id == run_id)
        ).all()
        metrics = {m.name: MetricSummary(mean=m.mean, std=m.std, count=m.count, missing=m.missing) for m in metric_rows}
        sample_scores: dict[str, dict[str, float | None]] = {}
        for s in sample_rows:
            scores = {k: v for k, v in (s.scores or {}).items() if not k.startswith("_")}
            if run.status != "failed":
                scores["retrieval_latency_ms"] = s.retrieval_latency_ms
                scores["generation_latency_ms"] = s.generation_latency_ms
                scores["total_tokens"] = float(s.total_tokens) if s.total_tokens is not None else None
            sample_scores[s.sample_id] = scores
        return RunSnapshot(
            run_id=run.id,
            status=run.status,
            evaluator=run.evaluator,
            dataset_name=run.dataset_name,
            dataset_version=run.dataset_version,
            dataset_hash=run.dataset_hash,
            config_fingerprint=run.config_fingerprint,
            config=snapshot_config.config if snapshot_config else {},
            git_commit=run.git_commit,
            created_at=_aware(run.created_at),
            sample_count=run.sample_count,
            failed_sample_count=run.failed_sample_count,
            metrics=metrics,
            sample_scores=sample_scores,
            error=run.error,
        )


__all__ = ["PERFORMANCE_METRICS", "EvaluationService", "create_evaluator", "load_snapshot", "new_run_id"]
