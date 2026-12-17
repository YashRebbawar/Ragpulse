"""Data models for the quality regression engine."""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field

QUALITY_METRICS = (
    "faithfulness",
    "answer_relevancy",
    "context_precision",
    "context_recall",
    "answer_correctness",
)
PERFORMANCE_METRICS = ("retrieval_latency_ms", "generation_latency_ms", "total_tokens")
ALL_METRICS = QUALITY_METRICS + PERFORMANCE_METRICS
LOWER_IS_BETTER = frozenset(PERFORMANCE_METRICS)


class RegressionStatus(StrEnum):
    PASS = "PASS"  # noqa: S105 - status label, not a password
    IMPROVED = "IMPROVED"
    WARNING = "WARNING"
    FAILED = "FAILED"
    INCONCLUSIVE = "INCONCLUSIVE"


class MetricVerdict(StrEnum):
    STABLE = "stable"
    IMPROVED = "improved"
    WARNING = "warning"
    REGRESSED = "regressed"
    MISSING = "missing"


class MetricSummary(BaseModel):
    mean: float | None
    std: float | None = None
    count: int = 0
    missing: int = 0


class RunSnapshot(BaseModel):
    """Everything needed to compare an evaluation run with another one."""

    run_id: str
    status: str
    evaluator: str
    dataset_name: str
    dataset_version: str
    dataset_hash: str
    config_fingerprint: str
    config: dict[str, Any] = Field(default_factory=dict)
    git_commit: str | None = None
    created_at: datetime | None = None
    sample_count: int = 0
    failed_sample_count: int = 0
    metrics: dict[str, MetricSummary] = Field(default_factory=dict)
    sample_scores: dict[str, dict[str, float | None]] = Field(default_factory=dict)
    error: str | None = None


class MetricComparison(BaseModel):
    metric: str
    baseline: float | None
    current: float | None
    absolute_difference: float | None
    relative_difference: float | None  # fraction, e.g. -0.12 == -12 %
    higher_is_better: bool
    degradation: float | None  # positive == worse, in the metric's threshold unit
    threshold: float | None
    threshold_mode: str
    critical: bool
    verdict: MetricVerdict
    paired_samples: int = 0
    ci_low: float | None = None  # CI of (current - baseline) mean paired difference
    ci_high: float | None = None
    significant: bool | None = None
    note: str | None = None


class ComparisonResult(BaseModel):
    baseline_run_id: str
    current_run_id: str
    equivalent: bool
    equivalence_issues: list[str] = Field(default_factory=list)
    comparisons: list[MetricComparison]
    baseline_weighted_score: float | None = None
    current_weighted_score: float | None = None
    config_changes: dict[str, dict[str, Any]] = Field(default_factory=dict)

    @property
    def weighted_score_delta(self) -> float | None:
        if self.baseline_weighted_score is None or self.current_weighted_score is None:
            return None
        return self.current_weighted_score - self.baseline_weighted_score

    def get(self, metric: str) -> MetricComparison | None:
        return next((c for c in self.comparisons if c.metric == metric), None)


class RegressionReport(BaseModel):
    report_id: str
    run_id: str
    baseline_id: str | None
    baseline_run_id: str | None
    status: RegressionStatus
    generated_at: datetime
    equivalent: bool
    summary: str
    comparison: ComparisonResult | None
    failed_metrics: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    inconclusive_reasons: list[str] = Field(default_factory=list)
    improvements: list[str] = Field(default_factory=list)
    possible_causes: list[str] = Field(default_factory=list)
    recommendations: list[str] = Field(default_factory=list)
    current_run: dict[str, Any] = Field(default_factory=dict)
    baseline_run: dict[str, Any] = Field(default_factory=dict)
