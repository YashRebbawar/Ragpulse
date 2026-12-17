"""Application operations shared by the MCP tools and the REST API.

Each function takes the service :class:`Container` plus validated request data
and returns a response schema. Transport layers only translate errors.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from sqlalchemy import func, select

from app.api.schemas import (
    ApproveBaselineResponse,
    AskResponse,
    BaselineList,
    BaselineOut,
    ChunkResult,
    CitationOut,
    CompareRunsResponse,
    DocumentInfo,
    DocumentList,
    EvaluateRetrievalResponse,
    ExperimentList,
    ExperimentOut,
    IngestResponse,
    LatencyInfo,
    MetricComparisonOut,
    ModelInfo,
    RagMetricsResponse,
    RegressionRunResponse,
    RetrievalInfo,
    RunSummary,
    SearchResponse,
)
from app.database.models import Document, EvaluationRun, RegressionEvent
from app.evaluation.base import EvalSample, EvaluationError, EvaluationInput
from app.evaluation.runner import EvaluationService, create_evaluator, load_snapshot
from app.observability.tracing import current_trace_id
from app.rag.prompts import INSUFFICIENT_EVIDENCE_MESSAGE
from app.regression.baseline_manager import BaselineError, BaselineManager, baseline_to_dict
from app.regression.comparison_engine import compare_runs
from app.regression.experiment_tracker import ExperimentTracker
from app.regression.models import ComparisonResult, RegressionReport
from app.regression.quality_gate import QualityGate, latest_report
from app.regression.regression_detector import RegressionDetector
from app.security import verify_admin_token
from app.services import Container
from app.vectorstore.qdrant_store import ScoredChunk

__all__ = ["BaselineError", "NotFoundError", "OperationError"]


class NotFoundError(LookupError):
    pass


class OperationError(ValueError):
    pass


def _chunk_out(c: ScoredChunk, include_text: bool = True) -> ChunkResult:
    return ChunkResult(
        chunk_id=c.chunk_id,
        document_id=c.document_id,
        filename=c.filename,
        source=c.source,
        page_number=c.page_number,
        chunk_index=c.chunk_index,
        score=round(c.score, 6),
        dense_similarity=round(c.dense_score, 6) if c.dense_score is not None else None,
        rerank_score=round(c.rerank_score, 6) if c.rerank_score is not None else None,
        text=c.text if include_text else "",
        metadata=c.metadata,
    )


# ----------------------------------------------------------------------------- retrieval
def search_documents(
    container: Container,
    query: str,
    top_k: int = 5,
    score_threshold: float | None = None,
    metadata_filter: dict[str, Any] | None = None,
    offset: int = 0,
) -> SearchResponse:
    try:
        result = container.pipeline.search(query, top_k + offset, score_threshold, metadata_filter)
    except ValueError as exc:
        raise OperationError(str(exc)) from exc
    page = result.chunks[offset : offset + top_k]
    return SearchResponse(
        query=query,
        results=[_chunk_out(c) for c in page],
        total_results=len(result.chunks),
        offset=offset,
        limit=top_k,
        strategy=result.strategy,
        candidates_considered=result.candidates_considered,
        retrieval_duration_ms=result.duration_ms,
        trace_id=current_trace_id(),
    )


def ask_knowledge_base(
    container: Container,
    question: str,
    top_k: int = 5,
    include_sources: bool = True,
    metadata_filter: dict[str, Any] | None = None,
    channel: str = "api",
) -> AskResponse:
    try:
        result = container.pipeline.ask(question, top_k, metadata_filter, channel=channel)
    except ValueError as exc:
        raise OperationError(str(exc)) from exc
    gen = result.generation
    settings = container.settings
    return AskResponse(
        request_id=result.request_id,
        question=question,
        answer=result.answer,
        insufficient_evidence=result.insufficient_evidence,
        citations=[
            CitationOut(
                number=c.number,
                chunk_id=c.chunk_id,
                document_id=c.document_id,
                filename=c.filename,
                page_number=c.page_number,
                source=c.source,
                score=c.score,
            )
            for c in result.citations
        ],
        contexts=[_chunk_out(c) for c in result.contexts] if include_sources else [],
        retrieval=RetrievalInfo(
            strategy=result.retrieval.strategy,
            reranker=str(result.retrieval.details.get("reranker", "")),
            candidates_considered=result.retrieval.candidates_considered,
            returned=len(result.contexts),
            filtered_out=result.retrieval.filtered_out,
            collection=container.store.collection_name,
        ),
        model=ModelInfo(
            provider=gen.provider if gen else container.generator.provider,
            model=gen.model if gen else container.generator.model,
            prompt_version=settings.prompt_version,
            embedding_model=container.embedder.model,
            prompt_tokens=gen.prompt_tokens if gen else 0,
            completion_tokens=gen.completion_tokens if gen else 0,
            total_tokens=gen.total_tokens if gen else 0,
        ),
        latency=LatencyInfo(
            retrieval_ms=result.retrieval_latency_ms,
            generation_ms=result.generation_latency_ms,
            total_ms=result.total_latency_ms,
        ),
        flagged_sources=result.flagged_sources,
        trace_id=result.trace_id,
    )


# ----------------------------------------------------------------------------- documents
def _doc_out(d: Document) -> DocumentInfo:
    return DocumentInfo(
        document_id=d.id,
        filename=d.filename,
        document_type=d.document_type,
        status=d.status,
        chunk_count=d.chunk_count,
        size_bytes=d.size_bytes,
        page_count=d.page_count,
        ingested_at=d.created_at,
        updated_at=d.updated_at,
        collection=d.collection_name,
        metadata=d.metadata_json or {},
        error=d.error,
    )


def list_documents(container: Container, offset: int = 0, limit: int = 50, status: str | None = None) -> DocumentList:
    collection = container.store.collection_name
    with container.database.session() as session:
        stmt = select(Document).where(Document.collection_name == collection)
        count_stmt = select(func.count(Document.id)).where(Document.collection_name == collection)
        if status:
            stmt = stmt.where(Document.status == status)
            count_stmt = count_stmt.where(Document.status == status)
        total = session.scalar(count_stmt) or 0
        docs = session.scalars(stmt.order_by(Document.filename).offset(offset).limit(limit)).all()
        return DocumentList(documents=[_doc_out(d) for d in docs], total=int(total), offset=offset, limit=limit)


def get_document_metadata(container: Container, document_id: str) -> DocumentInfo:
    with container.database.session() as session:
        doc = session.get(Document, document_id)
        if doc is None:
            raise NotFoundError(f"Document {document_id} not found")
        return _doc_out(doc)


def ingest_document(container: Container, path: str, metadata: dict[str, Any] | None = None) -> IngestResponse:
    result = container.ingestion.ingest_path(path, metadata)
    return IngestResponse(
        status=result.status,  # type: ignore[arg-type]
        filename=result.filename,
        document_id=result.document_id,
        chunks_created=result.chunks_created,
        duration_ms=result.duration_ms,
        message=result.message,
        details=result.details,
    )


# ----------------------------------------------------------------------------- evaluation
def evaluate_retrieval(
    container: Container,
    question: str,
    expected_answer: str,
    relevant_contexts: list[str] | None = None,
    evaluator_name: str | None = None,
) -> EvaluateRetrievalResponse:
    evaluator = create_evaluator(container.settings, evaluator_name)
    answer = container.pipeline.ask(question, channel="evaluation")
    sample = EvalSample(
        id="adhoc",
        question=question,
        reference=expected_answer,
        reference_contexts=relevant_contexts or [],
        category="adhoc",
    )
    contexts = [c.text for c in answer.contexts]
    try:
        result = evaluator.evaluate([EvaluationInput(sample=sample, answer=answer.answer, contexts=contexts)])[0]
        status, error = "completed", None
    except EvaluationError as exc:
        result, status, error = None, "failed", str(exc)
    for metric, value in result.scores.items() if result else []:
        if value is not None and answer.langfuse_trace_id:
            container.langfuse.score(metric, value, trace_id=answer.langfuse_trace_id, comment="ad-hoc evaluation")
    return EvaluateRetrievalResponse(
        status=status,  # type: ignore[arg-type]
        evaluator=evaluator.name,
        evaluator_version=evaluator.version,
        metrics=result.scores if result else {},
        not_applicable=result.not_applicable if result else [],
        metric_errors=result.errors if result else {},
        answer=answer.answer,
        insufficient_evidence=answer.answer == INSUFFICIENT_EVIDENCE_MESSAGE,
        retrieved_contexts=[_chunk_out(c) for c in answer.contexts],
        error=error,
    )


def _run_summary(run: EvaluationRun, regression_status: str | None) -> RunSummary:
    metrics = {k: v.get("mean") for k, v in (run.summary or {}).get("metrics", {}).items()}
    return RunSummary(
        run_id=run.id,
        status=run.status,
        evaluator=run.evaluator,
        dataset=run.dataset_name,
        dataset_version=run.dataset_version,
        created_at=run.created_at,
        duration_seconds=run.duration_seconds,
        sample_count=run.sample_count,
        failed_sample_count=run.failed_sample_count,
        config_fingerprint=run.config_fingerprint,
        git_commit=run.git_commit,
        metrics=metrics,
        regression_status=regression_status,
        experiment_id=run.experiment_id,
        error=run.error,
    )


def get_rag_metrics(container: Container, offset: int = 0, limit: int = 20) -> RagMetricsResponse:
    with container.database.session() as session:
        total = session.scalar(select(func.count(EvaluationRun.id))) or 0
        runs = session.scalars(
            select(EvaluationRun).order_by(EvaluationRun.created_at.desc()).offset(offset).limit(limit)
        ).all()
        statuses: dict[str, str] = {}
        if runs:
            for event in session.scalars(
                select(RegressionEvent)
                .where(RegressionEvent.run_id.in_([r.id for r in runs]))
                .order_by(RegressionEvent.created_at)
            ).all():
                statuses[event.run_id] = event.status
        history = [_run_summary(r, statuses.get(r.id)) for r in runs]
        latest_ok = session.scalars(
            select(EvaluationRun)
            .where(EvaluationRun.status.in_(["completed", "partial"]))
            .order_by(EvaluationRun.created_at.desc())
        ).first()
        latest = _run_summary(latest_ok, statuses.get(latest_ok.id)) if latest_ok else None
    return RagMetricsResponse(latest=latest, history=history, total_runs=int(total), offset=offset, limit=limit)


def _resolve_dataset(container: Container, identifier: str | None) -> Path | None:
    if not identifier:
        return None
    root = container.settings.eval_dataset_path.parent.resolve()
    name = identifier if identifier.endswith(".json") else f"{identifier}.json"
    path = (root / name).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise NotFoundError(f"Evaluation dataset '{identifier}' not found")
    return path


def run_evaluation(
    container: Container,
    evaluation_dataset: str | None = None,
    evaluator_name: str | None = None,
    configuration: dict[str, Any] | None = None,
    limit: int | None = None,
) -> RunSummary:
    dataset_path = _resolve_dataset(container, evaluation_dataset)
    try:
        run_container = container.with_overrides(configuration)
    except ValueError as exc:
        raise OperationError(str(exc)) from exc
    evaluator = create_evaluator(run_container.settings, evaluator_name)
    snapshot = EvaluationService(run_container).run(dataset_path=dataset_path, evaluator=evaluator, limit=limit)
    with container.database.session() as session:
        run = session.get(EvaluationRun, snapshot.run_id)
        assert run is not None
        return _run_summary(run, None)


# ----------------------------------------------------------------------------- regression
def _comparisons_out(comparison: ComparisonResult | None) -> list[MetricComparisonOut]:
    if comparison is None:
        return []
    return [
        MetricComparisonOut(
            metric=c.metric,
            baseline=c.baseline,
            current=c.current,
            absolute_difference=c.absolute_difference,
            relative_difference=c.relative_difference,
            threshold=c.threshold,
            threshold_mode=c.threshold_mode,
            critical=c.critical,
            verdict=c.verdict.value,
            ci_low=c.ci_low,
            ci_high=c.ci_high,
            paired_samples=c.paired_samples,
            note=c.note,
        )
        for c in comparison.comparisons
    ]


def _report_out(report: RegressionReport, path: str | None) -> RegressionRunResponse:
    return RegressionRunResponse(
        report_id=report.report_id,
        run_id=report.run_id,
        baseline_id=report.baseline_id,
        status=report.status.value,
        equivalent=report.equivalent,
        summary=report.summary,
        metric_comparisons=_comparisons_out(report.comparison),
        regressions=report.failed_metrics,
        warnings=report.warnings,
        inconclusive_reasons=report.inconclusive_reasons,
        improvements=report.improvements,
        possible_causes=report.possible_causes,
        recommendations=report.recommendations,
        weighted_score_delta=report.comparison.weighted_score_delta if report.comparison else None,
        config_changes=report.comparison.config_changes if report.comparison else {},
        report_path=path,
    )


def run_quality_regression(
    container: Container,
    evaluation_dataset: str | None = None,
    baseline_id: str | None = None,
    configuration: dict[str, Any] | None = None,
    evaluator_name: str | None = None,
    limit: int | None = None,
) -> RegressionRunResponse:
    dataset_path = _resolve_dataset(container, evaluation_dataset)
    try:
        run_container = container.with_overrides(configuration)
    except ValueError as exc:
        raise OperationError(str(exc)) from exc
    evaluator = create_evaluator(run_container.settings, evaluator_name)
    snapshot = EvaluationService(run_container).run(dataset_path=dataset_path, evaluator=evaluator, limit=limit)
    try:
        gate = QualityGate(container).evaluate_run(snapshot, baseline_id)
    except ValueError as exc:
        raise NotFoundError(str(exc)) from exc
    return _report_out(gate.report, str(gate.markdown_path) if gate.markdown_path else None)


def _baseline_out(data: dict[str, Any]) -> BaselineOut:
    return BaselineOut(**{k: v for k, v in data.items() if k in BaselineOut.model_fields})


def get_quality_baseline(container: Container, baseline_id: str | None = None) -> BaselineOut:
    manager = BaselineManager(container)
    baseline = manager.get(baseline_id) if baseline_id else manager.active()
    if baseline is None:
        raise NotFoundError(f"Baseline {baseline_id} not found" if baseline_id else "No approved baseline exists yet")
    return _baseline_out(baseline_to_dict(baseline))


def list_baselines(container: Container) -> BaselineList:
    manager = BaselineManager(container)
    history = manager.history()
    active = next((b for b in history if b.status == "active"), None)
    return BaselineList(
        active=_baseline_out(baseline_to_dict(active)) if active else None,
        baselines=[_baseline_out(baseline_to_dict(b)) for b in history],
    )


def compare_evaluation_runs(container: Container, baseline_run_id: str, current_run_id: str) -> CompareRunsResponse:
    baseline = load_snapshot(container, baseline_run_id)
    current = load_snapshot(container, current_run_id)
    if baseline is None:
        raise NotFoundError(f"Evaluation run {baseline_run_id} not found")
    if current is None:
        raise NotFoundError(f"Evaluation run {current_run_id} not found")
    gate = QualityGate(container)
    classification = RegressionDetector(gate.thresholds).classify(baseline, current)
    comparison = classification.comparison or compare_runs(baseline, current, gate.thresholds)
    return CompareRunsResponse(
        baseline_run_id=baseline_run_id,
        current_run_id=current_run_id,
        status=classification.status.value,
        equivalent=comparison.equivalent,
        equivalence_issues=comparison.equivalence_issues
        + [r for r in classification.inconclusive_reasons if r not in comparison.equivalence_issues],
        metric_comparisons=_comparisons_out(comparison),
        config_changes=comparison.config_changes,
        weighted_score_delta=comparison.weighted_score_delta,
        regressions=classification.failed_metrics,
        warnings=classification.warnings,
    )


def get_regression_report(container: Container, run_id: str) -> dict[str, Any]:
    report = latest_report(container, run_id)
    if report is None:
        raise NotFoundError(f"No regression report for run {run_id}")
    return report


def approve_new_baseline(
    container: Container,
    evaluation_run_id: str,
    approval_reason: str,
    approved_by: str,
    admin_token: str | None,
    allow_regressed: bool = False,
) -> ApproveBaselineResponse:
    verify_admin_token(container.settings, admin_token)
    baseline, previous = BaselineManager(container).approve(
        evaluation_run_id, approval_reason, approved_by, allow_regressed
    )
    return ApproveBaselineResponse(
        baseline_id=baseline.id,
        approval_status="approved",
        evaluation_run_id=evaluation_run_id,
        previous_baseline_id=previous,
        approved_by=baseline.approved_by,
        approved_at=baseline.approved_at.isoformat() if baseline.approved_at else None,
    )


def list_experiments(container: Container, offset: int = 0, limit: int = 50) -> ExperimentList:
    items, total = ExperimentTracker(container).list(offset, limit)
    return ExperimentList(experiments=[ExperimentOut(**i) for i in items], total=total, offset=offset, limit=limit)


def run_experiment(
    container: Container,
    name: str,
    configuration: dict[str, Any],
    description: str | None = None,
    evaluator_name: str | None = None,
    limit: int | None = None,
) -> ExperimentOut:
    try:
        data = ExperimentTracker(container).run(name, configuration, description, limit, evaluator_name)
    except ValueError as exc:
        raise OperationError(str(exc)) from exc
    return ExperimentOut(**data)
