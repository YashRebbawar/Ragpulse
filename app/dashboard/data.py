"""Read-only data access for the dashboard.

Every value shown in the dashboard comes from these queries over the platform database; nothing is
synthesised. Functions return pandas DataFrames (empty when there is no data) so pages can render
explicit empty states.
"""

from __future__ import annotations

from typing import Any

import pandas as pd
from sqlalchemy import func, select

from app.database.models import (
    Baseline,
    Document,
    EvaluationMetric,
    EvaluationRun,
    EvaluationSampleResult,
    Experiment,
    QueryLog,
    RegressionEvent,
)
from app.observability.telemetry import TelemetryRepository
from app.regression.models import QUALITY_METRICS
from app.services import Container


class DashboardData:
    def __init__(self, container: Container) -> None:
        self.container = container
        self.db = container.database

    # ------------------------------------------------------------------ overview
    def counts(self) -> dict[str, int]:
        """Corpus counts are for the active configuration's collection (other chunkings live in their own)."""
        collection = self.container.store.collection_name
        indexed = (Document.status == "indexed") & (Document.collection_name == collection)
        with self.db.session() as s:
            return {
                "documents": int(s.scalar(select(func.count(Document.id)).where(indexed)) or 0),
                "chunks": int(s.scalar(select(func.sum(Document.chunk_count)).where(indexed)) or 0),
                "evaluation_runs": int(s.scalar(select(func.count(EvaluationRun.id))) or 0),
                "queries": int(s.scalar(select(func.count(QueryLog.id))) or 0),
                "experiments": int(s.scalar(select(func.count(Experiment.id))) or 0),
                "regression_checks": int(s.scalar(select(func.count(RegressionEvent.id))) or 0),
            }

    def documents(self) -> pd.DataFrame:
        with self.db.session() as s:
            rows = s.scalars(select(Document).order_by(Document.filename)).all()
            return pd.DataFrame(
                [
                    {
                        "document_id": d.id,
                        "collection": d.collection_name,
                        "filename": d.filename,
                        "type": d.document_type,
                        "status": d.status,
                        "chunks": d.chunk_count,
                        "pages": d.page_count,
                        "size_kb": round(d.size_bytes / 1024, 1),
                        "updated_at": d.updated_at,
                    }
                    for d in rows
                ]
            )

    # ---------------------------------------------------------------- evaluation
    def runs(self) -> pd.DataFrame:
        """One row per evaluation run, with metric means as columns and the latest regression status."""
        with self.db.session() as s:
            runs = s.scalars(select(EvaluationRun).order_by(EvaluationRun.created_at)).all()
            metrics = s.execute(select(EvaluationMetric.run_id, EvaluationMetric.name, EvaluationMetric.mean)).all()
            events = s.execute(
                select(RegressionEvent.run_id, RegressionEvent.status, RegressionEvent.created_at).order_by(
                    RegressionEvent.created_at
                )
            ).all()
            baseline_runs = {r: st for r, st in s.execute(select(Baseline.run_id, Baseline.status)).all()}
            rows = [
                {
                    "run_id": r.id,
                    "created_at": r.created_at,
                    "status": r.status,
                    "evaluator": r.evaluator,
                    "dataset": f"{r.dataset_name}@{r.dataset_version}",
                    "dataset_hash": r.dataset_hash[:12],
                    "fingerprint": r.config_fingerprint,
                    "samples": r.sample_count,
                    "failed_samples": r.failed_sample_count,
                    "duration_s": r.duration_seconds,
                    "experiment_id": r.experiment_id,
                    "git_commit": (r.git_commit or "")[:10],
                    "error": r.error,
                    "baseline": baseline_runs.get(r.id),
                }
                for r in runs
            ]
        df = pd.DataFrame(rows)
        if df.empty:
            return df
        metric_df = pd.DataFrame(metrics, columns=["run_id", "name", "mean"])
        if not metric_df.empty:
            wide = metric_df.pivot_table(index="run_id", columns="name", values="mean", aggfunc="first")
            df = df.merge(wide, left_on="run_id", right_index=True, how="left")
        status = {run_id: st for run_id, st, _ in events}  # latest wins (ordered by time)
        df["regression_status"] = df["run_id"].map(status)
        return df

    def samples(self, run_id: str) -> pd.DataFrame:
        with self.db.session() as s:
            rows = s.scalars(
                select(EvaluationSampleResult)
                .where(EvaluationSampleResult.run_id == run_id)
                .order_by(EvaluationSampleResult.sample_id)
            ).all()
            records: list[dict[str, Any]] = []
            for r in rows:
                rec: dict[str, Any] = {
                    "sample_id": r.sample_id,
                    "category": r.category,
                    "question": r.question,
                    "answer": r.answer,
                    "reference": r.reference,
                    "retrieval_ms": r.retrieval_latency_ms,
                    "generation_ms": r.generation_latency_ms,
                    "tokens": r.total_tokens,
                    "error": r.error,
                    "contexts": len(r.contexts or []),
                }
                for metric in QUALITY_METRICS:
                    rec[metric] = (r.scores or {}).get(metric)
                records.append(rec)
        return pd.DataFrame(records)

    # ---------------------------------------------------------------- regression
    def baselines(self) -> pd.DataFrame:
        with self.db.session() as s:
            rows = s.scalars(select(Baseline).order_by(Baseline.approved_at.desc())).all()
            return pd.DataFrame(
                [
                    {
                        "baseline_id": b.id,
                        "status": b.status,
                        "run_id": b.run_id,
                        "approved_by": b.approved_by,
                        "approved_at": b.approved_at,
                        "reason": b.approval_reason,
                        "evaluator": b.evaluator,
                        "dataset_version": b.dataset_version,
                        "fingerprint": b.config_fingerprint,
                        "previous": b.previous_baseline_id,
                        **{m: (b.metrics.get(m) or {}).get("mean") for m in QUALITY_METRICS},
                    }
                    for b in rows
                ]
            )

    def regression_events(self) -> pd.DataFrame:
        with self.db.session() as s:
            rows = s.scalars(select(RegressionEvent).order_by(RegressionEvent.created_at.desc())).all()
            return pd.DataFrame(
                [
                    {
                        "report_id": e.id,
                        "created_at": e.created_at,
                        "run_id": e.run_id,
                        "baseline_id": e.baseline_id,
                        "status": e.status,
                        "equivalent": e.equivalent,
                        "weighted_delta": e.weighted_score_delta,
                        "regressions": len(e.report.get("failed_metrics", [])),
                        "warnings": len(e.report.get("warnings", [])),
                    }
                    for e in rows
                ]
            )

    def regression_report(self, report_id: str) -> dict[str, Any] | None:
        with self.db.session() as s:
            event = s.get(RegressionEvent, report_id)
            return dict(event.report) if event else None

    # --------------------------------------------------------------- experiments
    def experiments(self) -> pd.DataFrame:
        with self.db.session() as s:
            rows = s.scalars(select(Experiment).order_by(Experiment.created_at.desc())).all()
            baseline_runs = set(s.scalars(select(Baseline.run_id)).all())
            return pd.DataFrame(
                [
                    {
                        "experiment_id": e.id,
                        "name": e.name,
                        "status": e.status,
                        "created_at": e.created_at,
                        "overrides": ", ".join(f"{k}={v}" for k, v in (e.config_overrides or {}).items()),
                        "fingerprint": e.config_fingerprint,
                        "run_id": e.run_id,
                        "promoted_to_baseline": e.run_id in baseline_runs if e.run_id else False,
                        "error": e.error,
                        **{m: ((e.results or {}).get(m) or {}).get("mean") for m in QUALITY_METRICS},
                        "retrieval_latency_ms": ((e.results or {}).get("retrieval_latency_ms") or {}).get("mean"),
                    }
                    for e in rows
                ]
            )

    # ------------------------------------------------------------- observability
    def queries(self, limit: int = 500) -> pd.DataFrame:
        with self.db.session() as s:
            rows = s.scalars(select(QueryLog).order_by(QueryLog.created_at.desc()).limit(limit)).all()
            return pd.DataFrame(
                [
                    {
                        "created_at": q.created_at,
                        "channel": q.channel,
                        "question": q.question,
                        "insufficient_evidence": q.insufficient_evidence,
                        "retrieved": q.retrieved_count,
                        "retrieval_ms": q.retrieval_latency_ms,
                        "generation_ms": q.generation_latency_ms,
                        "total_ms": q.total_latency_ms,
                        "model": q.model,
                        "tokens": (q.prompt_tokens or 0) + (q.completion_tokens or 0),
                        "trace_id": q.trace_id,
                        "error": q.error,
                    }
                    for q in rows
                ]
            )

    @property
    def telemetry(self) -> TelemetryRepository:
        return TelemetryRepository(self.db)
