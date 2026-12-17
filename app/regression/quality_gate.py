"""Quality-gate orchestration: evaluate (optional) -> compare with baseline -> classify -> report."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from sqlalchemy import select

from app.database.models import RegressionEvent
from app.observability.logging import get_logger
from app.observability.tracing import set_attributes, span
from app.regression.baseline_manager import BaselineManager
from app.regression.models import RegressionReport, RegressionStatus, RunSnapshot
from app.regression.regression_detector import RegressionDetector
from app.regression.report_generator import build_report, write_report
from app.regression.threshold_config import ThresholdConfig

if TYPE_CHECKING:
    from app.services import Container

logger = get_logger(__name__)


@dataclass(slots=True)
class GateResult:
    report: RegressionReport
    json_path: Path | None
    markdown_path: Path | None


class QualityGate:
    def __init__(self, container: Container, thresholds: ThresholdConfig | None = None) -> None:
        self.container = container
        self.thresholds = thresholds or ThresholdConfig.load(container.settings.thresholds_path)
        self.detector = RegressionDetector(self.thresholds)
        self.baselines = BaselineManager(container)

    def evaluate_run(self, current: RunSnapshot, baseline_id: str | None = None) -> GateResult:
        with span("regression.detection", {"evaluation.run_id": current.run_id}) as current_span:
            baseline_row = self.baselines.get(baseline_id) if baseline_id else self.baselines.active()
            if baseline_id and baseline_row is None:
                raise ValueError(f"Baseline {baseline_id} not found")
            baseline_snapshot = self.baselines.snapshot(baseline_row) if baseline_row else None
            classification = self.detector.classify(baseline_snapshot, current)
            report = build_report(classification, current, baseline_snapshot, baseline_row.id if baseline_row else None)
            json_path = md_path = None
            try:
                json_path, md_path = write_report(report, self.container.settings.data_dir / "regression_reports")
            except OSError as exc:
                logger.warning("could not write regression report", extra={"error": str(exc)})
            with self.container.database.session() as session:
                session.add(
                    RegressionEvent(
                        id=report.report_id,
                        run_id=current.run_id,
                        baseline_id=report.baseline_id,
                        status=report.status.value,
                        equivalent=report.equivalent,
                        weighted_score_delta=(report.comparison.weighted_score_delta if report.comparison else None),
                        report=report.model_dump(mode="json"),
                        report_path=str(md_path) if md_path else None,
                    )
                )
            set_attributes(
                current_span,
                {"regression.status": report.status.value, "regression.baseline_id": report.baseline_id},
            )
            self.container.langfuse.event(
                "regression-detection",
                {
                    "run_id": current.run_id,
                    "baseline_id": report.baseline_id,
                    "status": report.status.value,
                    "failed_metrics": report.failed_metrics,
                },
                level="ERROR" if report.status == RegressionStatus.FAILED else "DEFAULT",
            )
            self.container.langfuse.flush()
            logger.info(
                "regression detection finished",
                extra={"run_id": current.run_id, "regression_status": report.status.value},
            )
            return GateResult(report, json_path, md_path)


def latest_report(container: Container, run_id: str) -> dict[str, Any] | None:
    with container.database.session() as session:
        event = session.scalars(
            select(RegressionEvent).where(RegressionEvent.run_id == run_id).order_by(RegressionEvent.created_at.desc())
        ).first()
        return dict(event.report) if event else None
