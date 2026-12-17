"""RAG configuration experiments.

An experiment applies configuration overrides (chunking, embeddings, top-k,
retrieval strategy, reranker, ...) to a dedicated index, runs the evaluation and
stores the results. Experiments are never promoted automatically: promoting one
means explicitly approving its evaluation run as the baseline.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

from sqlalchemy import func, select

from app.database.models import Baseline, Experiment, new_id
from app.observability.logging import get_logger
from app.regression.fingerprint import fingerprint_config

if TYPE_CHECKING:
    from app.services import Container

logger = get_logger(__name__)

EXPERIMENT_KEYS = {
    "chunk_size",
    "chunk_overlap",
    "embedding_provider",
    "embedding_model",
    "embedding_dimensions",
    "top_k",
    "retrieval_strategy",
    "reranker",
    "similarity_threshold",
    "min_relevance_score",
    "llm_provider",
    "llm_model",
    "llm_temperature",
    "prompt_version",
    "candidate_multiplier",
    "max_context_chars",
}


def experiment_to_dict(e: Experiment, baseline_run_ids: set[str] | None = None) -> dict[str, Any]:
    return {
        "experiment_id": e.id,
        "name": e.name,
        "description": e.description,
        "status": e.status,
        "config_overrides": e.config_overrides,
        "config_fingerprint": e.config_fingerprint,
        "run_id": e.run_id,
        "results": e.results,
        "error": e.error,
        "created_at": e.created_at.isoformat() if e.created_at else None,
        "completed_at": e.completed_at.isoformat() if e.completed_at else None,
        "is_baseline": bool(baseline_run_ids and e.run_id in baseline_run_ids),
    }


class ExperimentTracker:
    def __init__(self, container: Container) -> None:
        self.container = container

    def run(
        self,
        name: str,
        overrides: dict[str, Any],
        description: str | None = None,
        limit: int | None = None,
        evaluator_name: str | None = None,
    ) -> dict[str, Any]:
        from app.evaluation.runner import EvaluationService, create_evaluator

        unknown = set(overrides) - EXPERIMENT_KEYS
        if unknown:
            raise ValueError(f"Unsupported experiment settings: {sorted(unknown)}")
        experiment_id = new_id("EXP")
        exp_container = self.container.with_overrides(overrides)
        fingerprint = fingerprint_config(exp_container.settings.rag_config())
        with self.container.database.session() as session:
            session.add(
                Experiment(
                    id=experiment_id,
                    name=name[:256],
                    description=description,
                    status="running",
                    config_overrides=overrides,
                    config_fingerprint=fingerprint,
                )
            )
        try:
            evaluator = create_evaluator(exp_container.settings, evaluator_name)
            snapshot = EvaluationService(exp_container).run(
                evaluator=evaluator, limit=limit, experiment_id=experiment_id
            )
            results = {k: v.model_dump() for k, v in snapshot.metrics.items()}
            status = "completed" if snapshot.status in ("completed", "partial") else "failed"
            error = snapshot.error
            run_id = snapshot.run_id
        except Exception as exc:
            logger.exception("experiment failed", extra={"experiment_id": experiment_id})
            results, status, error, run_id = {}, "failed", f"{type(exc).__name__}: {exc}", None
        with self.container.database.session() as session:
            exp = session.get(Experiment, experiment_id)
            assert exp is not None
            exp.status = status
            exp.results = results
            exp.error = error
            exp.run_id = run_id
            exp.completed_at = datetime.now(UTC)
            data = experiment_to_dict(exp)
        self._export(data)
        return data

    def list(self, offset: int = 0, limit: int = 50) -> tuple[list[dict[str, Any]], int]:
        with self.container.database.session() as session:
            total = session.scalar(select(func.count(Experiment.id))) or 0
            rows = session.scalars(
                select(Experiment).order_by(Experiment.created_at.desc()).offset(offset).limit(limit)
            ).all()
            baseline_runs = set(session.scalars(select(Baseline.run_id)).all())
            return [experiment_to_dict(e, baseline_runs) for e in rows], int(total)

    def _export(self, data: dict[str, Any]) -> None:
        import json

        try:
            directory = self.container.settings.data_dir / "experiments"
            directory.mkdir(parents=True, exist_ok=True)
            (directory / f"{data['experiment_id']}.json").write_text(json.dumps(data, indent=2, default=str))
        except OSError as exc:
            logger.warning("could not export experiment", extra={"error": str(exc)})
