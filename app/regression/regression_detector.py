"""Regression classification (PASS / IMPROVED / WARNING / FAILED / INCONCLUSIVE).

Rules, in priority order:

1. INCONCLUSIVE — no baseline, the current evaluation failed, the comparison is
   non-equivalent (different dataset or evaluator), too few samples, or too many
   missing observations for a critical metric.
2. FAILED — any *critical* metric regressed beyond its threshold (and, when per-
   sample data allows, the degradation is statistically significant). A strong
   weighted aggregate score can never mask such a failure.
3. WARNING — a metric is approaching its threshold, a breach is not significant,
   or a non-critical metric (latency, tokens) regressed.
4. IMPROVED — the weighted quality score improved by at least the improvement
   margin with at least one significantly improved metric and no warnings.
5. PASS — otherwise.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from app.regression.comparison_engine import compare_runs
from app.regression.models import (
    QUALITY_METRICS,
    ComparisonResult,
    MetricVerdict,
    RegressionStatus,
    RunSnapshot,
)
from app.regression.threshold_config import ThresholdConfig


@dataclass(slots=True)
class Classification:
    status: RegressionStatus
    comparison: ComparisonResult | None
    failed_metrics: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    inconclusive_reasons: list[str] = field(default_factory=list)
    improvements: list[str] = field(default_factory=list)


def _fmt(value: float | None, mode: str = "absolute") -> str:
    if value is None:
        return "n/a"
    return f"{value * 100:.1f}%" if mode == "relative" else f"{value:.4f}"


def _sample_problems(snapshot: RunSnapshot, thresholds: ThresholdConfig, label: str) -> list[str]:
    reasons = []
    if snapshot.sample_count < thresholds.min_samples:
        reasons.append(f"{label} run has {snapshot.sample_count} samples (minimum {thresholds.min_samples})")
    for metric in QUALITY_METRICS:
        cfg = thresholds.metrics.get(metric)
        summary = snapshot.metrics.get(metric)
        if cfg is None or not cfg.critical:
            continue
        if summary is None or summary.mean is None:
            reasons.append(f"{label} run has no values for critical metric '{metric}'")
            continue
        total = summary.count + summary.missing
        if total and summary.missing / total > thresholds.max_missing_ratio:
            reasons.append(
                f"{label} run is missing {summary.missing}/{total} observations of '{metric}' "
                f"(max {thresholds.max_missing_ratio:.0%})"
            )
    return reasons


class RegressionDetector:
    def __init__(self, thresholds: ThresholdConfig) -> None:
        self.thresholds = thresholds

    def classify(self, baseline: RunSnapshot | None, current: RunSnapshot) -> Classification:
        if current.status == "failed":
            return Classification(
                status=RegressionStatus.INCONCLUSIVE,
                comparison=None,
                inconclusive_reasons=[f"Current evaluation failed: {current.error or 'unknown error'}"],
            )
        if baseline is None:
            return Classification(
                status=RegressionStatus.INCONCLUSIVE,
                comparison=None,
                inconclusive_reasons=["No approved baseline exists; approve a run to establish one"],
            )

        comparison = compare_runs(baseline, current, self.thresholds)
        reasons = list(comparison.equivalence_issues)
        reasons += _sample_problems(current, self.thresholds, "Current")
        reasons += _sample_problems(baseline, self.thresholds, "Baseline")

        failed, warnings, improvements = [], [], []
        for c in comparison.comparisons:
            label = f"{c.metric}: {_fmt(c.baseline)} -> {_fmt(c.current)}"
            if c.verdict == MetricVerdict.REGRESSED:
                detail = (
                    f"{label} (degradation {_fmt(c.degradation, c.threshold_mode)} > "
                    f"threshold {_fmt(c.threshold, c.threshold_mode)})"
                )
                (failed if c.critical else warnings).append(detail)
            elif c.verdict == MetricVerdict.WARNING:
                warnings.append(f"{label} ({c.note or 'approaching threshold'})")
            elif c.verdict == MetricVerdict.IMPROVED:
                improvements.append(label)
            elif c.verdict == MetricVerdict.MISSING and c.critical and c.metric in QUALITY_METRICS:
                reasons.append(f"{c.metric}: {c.note}")

        if reasons:
            status = RegressionStatus.INCONCLUSIVE
        elif failed:
            status = RegressionStatus.FAILED
        elif warnings:
            status = RegressionStatus.WARNING
        elif (
            improvements
            and comparison.weighted_score_delta is not None
            and comparison.weighted_score_delta >= self.thresholds.improvement_margin
        ):
            status = RegressionStatus.IMPROVED
        else:
            status = RegressionStatus.PASS
        return Classification(
            status=status,
            comparison=comparison,
            failed_metrics=failed,
            warnings=warnings,
            inconclusive_reasons=reasons,
            improvements=improvements,
        )


# Exit codes used by the CI quality gate
EXIT_CODES = {
    RegressionStatus.PASS: 0,
    RegressionStatus.IMPROVED: 0,
    RegressionStatus.WARNING: 0,
    RegressionStatus.FAILED: 1,
    RegressionStatus.INCONCLUSIVE: 2,
}
EVALUATION_ERROR_EXIT_CODE = 3


def gate_exit_code(status: RegressionStatus, fail_on_inconclusive: bool, fail_on_warning: bool = False) -> int:
    if status == RegressionStatus.FAILED:
        return 1
    if status == RegressionStatus.INCONCLUSIVE:
        return 2 if fail_on_inconclusive else 0
    if status == RegressionStatus.WARNING and fail_on_warning:
        return 4
    return 0
