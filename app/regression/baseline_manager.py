"""Approved-baseline management.

A baseline is created **only** through :meth:`BaselineManager.approve`, which
requires an explicit reason and approver. Runs whose evaluation failed can never
become baselines, and runs that failed the regression gate require an explicit
override flag. The active baseline is mirrored to a JSON file
(``data/baselines/approved_baseline.json``) so that CI — which starts with an
empty database — compares against the same reviewed, version-controlled baseline.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from sqlalchemy import select

from app.database.models import Baseline, RegressionEvent, new_id
from app.observability.logging import get_logger
from app.observability.tracing import span
from app.regression.models import MetricSummary, RegressionStatus, RunSnapshot

if TYPE_CHECKING:
    from app.services import Container

logger = get_logger(__name__)


class BaselineError(ValueError):
    pass


def baseline_to_dict(b: Baseline) -> dict[str, Any]:
    return {
        "baseline_id": b.id,
        "run_id": b.run_id,
        "status": b.status,
        "previous_baseline_id": b.previous_baseline_id,
        "approved_by": b.approved_by,
        "approval_reason": b.approval_reason,
        "approved_at": b.approved_at.isoformat() if b.approved_at else None,
        "created_at": b.created_at.isoformat() if b.created_at else None,
        "config_fingerprint": b.config_fingerprint,
        "config": b.config,
        "dataset_version": b.dataset_version,
        "dataset_hash": b.dataset_hash,
        "evaluator": b.evaluator,
        "git_commit": b.git_commit,
        "metrics": b.metrics,
    }


class BaselineManager:
    def __init__(self, container: Container) -> None:
        self.container = container

    @property
    def baseline_file(self) -> Path:
        return self.container.settings.baseline_file

    # -------------------------------------------------------------------- queries
    def active(self) -> Baseline | None:
        with self.container.database.session() as session:
            baseline = session.scalars(
                select(Baseline).where(Baseline.status == "active").order_by(Baseline.approved_at.desc())
            ).first()
        if baseline is not None:
            return baseline
        return self._import_from_file()

    def get(self, baseline_id: str) -> Baseline | None:
        with self.container.database.session() as session:
            found = session.get(Baseline, baseline_id)
        if found is None:
            active = self._import_from_file()
            if active is not None and active.id == baseline_id:
                return active
        return found

    def history(self) -> list[Baseline]:
        self.active()  # make sure a file-only baseline is imported
        with self.container.database.session() as session:
            return list(session.scalars(select(Baseline).order_by(Baseline.approved_at.desc())).all())

    def snapshot(self, baseline: Baseline) -> RunSnapshot:
        return RunSnapshot(
            run_id=baseline.run_id,
            status="completed",
            evaluator=baseline.evaluator,
            dataset_name=baseline.config.get("dataset_name", "baseline"),
            dataset_version=baseline.dataset_version,
            dataset_hash=baseline.dataset_hash,
            config_fingerprint=baseline.config_fingerprint,
            config={k: v for k, v in baseline.config.items() if k != "dataset_name"},
            git_commit=baseline.git_commit,
            created_at=baseline.approved_at,
            sample_count=int(baseline.metrics.get("_sample_count", 0)),
            failed_sample_count=int(baseline.metrics.get("_failed_sample_count", 0)),
            metrics={k: MetricSummary(**v) for k, v in baseline.metrics.items() if not k.startswith("_")},
            sample_scores=baseline.sample_scores,
        )

    # ------------------------------------------------------------------- approval
    def approve(
        self,
        run_id: str,
        reason: str,
        approved_by: str,
        allow_regressed: bool = False,
    ) -> tuple[Baseline, str | None]:
        """Explicitly approve an evaluation run as the new baseline."""
        from app.evaluation.runner import load_snapshot

        reason = (reason or "").strip()
        if len(reason) < 10:
            raise BaselineError("An approval reason of at least 10 characters is required")
        if not approved_by.strip():
            raise BaselineError("Approver identity is required")
        with span("regression.baseline_approval", {"evaluation.run_id": run_id}):
            snapshot = load_snapshot(self.container, run_id)
            if snapshot is None:
                raise BaselineError(f"Evaluation run {run_id} not found")
            if snapshot.status not in ("completed", "partial"):
                raise BaselineError(
                    f"Run {run_id} has status '{snapshot.status}'; only successful evaluations can be approved"
                )
            if not any(m.mean is not None for m in snapshot.metrics.values()):
                raise BaselineError(f"Run {run_id} has no metric values")
            with self.container.database.session() as session:
                latest_event = session.scalars(
                    select(RegressionEvent)
                    .where(RegressionEvent.run_id == run_id)
                    .order_by(RegressionEvent.created_at.desc())
                ).first()
                if (
                    latest_event is not None
                    and latest_event.status == RegressionStatus.FAILED.value
                    and not allow_regressed
                ):
                    raise BaselineError(
                        f"Run {run_id} failed the regression gate ({latest_event.id}); "
                        "approval requires an explicit override"
                    )
                existing = session.scalars(
                    select(Baseline).where(Baseline.run_id == run_id, Baseline.status == "active")
                ).first()
                if existing is not None:
                    raise BaselineError(f"Run {run_id} is already the active baseline ({existing.id})")

            previous = self.active()
            previous_id = previous.id if previous else None
            metrics: dict[str, Any] = {k: v.model_dump() for k, v in snapshot.metrics.items()}
            metrics["_sample_count"] = snapshot.sample_count
            metrics["_failed_sample_count"] = snapshot.failed_sample_count
            baseline = Baseline(
                id=new_id("BASELINE"),
                run_id=run_id,
                status="active",
                previous_baseline_id=previous_id,
                approved_by=approved_by.strip()[:128],
                approval_reason=reason[:2000],
                approved_at=datetime.now(UTC),
                config_fingerprint=snapshot.config_fingerprint,
                config={**snapshot.config, "dataset_name": snapshot.dataset_name},
                dataset_version=snapshot.dataset_version,
                dataset_hash=snapshot.dataset_hash,
                evaluator=snapshot.evaluator,
                git_commit=snapshot.git_commit,
                metrics=metrics,
                sample_scores=snapshot.sample_scores,
            )
            with self.container.database.session() as session:
                for old in session.scalars(select(Baseline).where(Baseline.status == "active")).all():
                    old.status = "superseded"
                session.add(baseline)
            self._write_file(baseline)
            self.container.langfuse.event(
                "baseline-approved", {"baseline_id": baseline.id, "run_id": run_id, "previous": previous_id}
            )
            logger.info(
                "baseline approved",
                extra={"baseline_id": baseline.id, "run_id": run_id, "previous_baseline_id": previous_id},
            )
            return baseline, previous_id

    # ---------------------------------------------------------------- file mirror
    def _write_file(self, baseline: Baseline) -> None:
        path = self.baseline_file
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {**baseline_to_dict(baseline), "sample_scores": baseline.sample_scores}
        path.write_text(json.dumps(payload, indent=2, default=str))
        history_dir = path.parent / "history"
        history_dir.mkdir(exist_ok=True)
        (history_dir / f"{baseline.id}.json").write_text(json.dumps(payload, indent=2, default=str))

    def _import_from_file(self) -> Baseline | None:
        path = self.baseline_file
        if not path.exists():
            return None
        try:
            data = json.loads(path.read_text())
            baseline = Baseline(
                id=data["baseline_id"],
                run_id=data["run_id"],
                status="active",
                previous_baseline_id=data.get("previous_baseline_id"),
                approved_by=data["approved_by"],
                approval_reason=data["approval_reason"],
                approved_at=datetime.fromisoformat(data["approved_at"]),
                config_fingerprint=data["config_fingerprint"],
                config=data.get("config", {}),
                dataset_version=data["dataset_version"],
                dataset_hash=data["dataset_hash"],
                evaluator=data["evaluator"],
                git_commit=data.get("git_commit"),
                metrics=data.get("metrics", {}),
                sample_scores=data.get("sample_scores", {}),
            )
        except (KeyError, ValueError, TypeError) as exc:
            logger.error("invalid baseline file", extra={"error": str(exc)})
            return None
        with self.container.database.session() as session:
            if session.get(Baseline, baseline.id) is None:
                if session.scalars(select(Baseline).where(Baseline.status == "active")).first() is not None:
                    return None
                session.add(baseline)
        return baseline
