"""Metric-by-metric comparison of two evaluation runs.

For every metric we compute absolute and relative differences, the degradation in
the threshold's unit, and — when both runs have per-sample scores for the same
samples — a paired bootstrap confidence interval of the mean difference. The CI
lets the detector distinguish real regressions from evaluation noise (LLM
nondeterminism, small samples).
"""

from __future__ import annotations

import numpy as np

from app.regression.fingerprint import diff_configs
from app.regression.models import (
    ALL_METRICS,
    LOWER_IS_BETTER,
    QUALITY_METRICS,
    ComparisonResult,
    MetricComparison,
    MetricVerdict,
    RunSnapshot,
)
from app.regression.threshold_config import MetricThreshold, ThresholdConfig


def check_equivalence(baseline: RunSnapshot, current: RunSnapshot) -> list[str]:
    issues: list[str] = []
    if baseline.dataset_hash != current.dataset_hash or baseline.dataset_version != current.dataset_version:
        issues.append(
            f"Evaluation dataset differs (baseline {baseline.dataset_version}/{baseline.dataset_hash[:8]}, "
            f"current {current.dataset_version}/{current.dataset_hash[:8]})"
        )
    if baseline.evaluator != current.evaluator:
        issues.append(f"Evaluator differs (baseline '{baseline.evaluator}', current '{current.evaluator}')")
    eval_keys = ("eval_llm_model", "eval_embedding_model")
    for key in eval_keys:
        b, c = baseline.config.get(key), current.config.get(key)
        if baseline.evaluator == current.evaluator != "offline" and b != c:
            issues.append(f"Evaluation model '{key}' differs ({b} vs {c})")
    return issues


def paired_bootstrap_ci(
    differences: np.ndarray, confidence: float, iterations: int, seed: int = 1234
) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    n = len(differences)
    idx = rng.integers(0, n, size=(iterations, n))
    means = differences[idx].mean(axis=1)
    alpha = (1 - confidence) / 2
    return float(np.quantile(means, alpha)), float(np.quantile(means, 1 - alpha))


def weighted_score(snapshot: RunSnapshot, thresholds: ThresholdConfig) -> float | None:
    total_weight = 0.0
    acc = 0.0
    for metric in QUALITY_METRICS:
        cfg = thresholds.metrics.get(metric)
        summary = snapshot.metrics.get(metric)
        if cfg is None or cfg.weight <= 0:
            continue
        if summary is None or summary.mean is None:
            return None
        acc += cfg.weight * summary.mean
        total_weight += cfg.weight
    return acc / total_weight if total_weight else None


def _compare_metric(
    metric: str,
    baseline: RunSnapshot,
    current: RunSnapshot,
    cfg: MetricThreshold,
    thresholds: ThresholdConfig,
) -> MetricComparison:
    higher_is_better = metric not in LOWER_IS_BETTER
    b_summary = baseline.metrics.get(metric)
    c_summary = current.metrics.get(metric)
    b = b_summary.mean if b_summary else None
    c = c_summary.mean if c_summary else None
    base = MetricComparison(
        metric=metric,
        baseline=b,
        current=c,
        absolute_difference=None,
        relative_difference=None,
        higher_is_better=higher_is_better,
        degradation=None,
        threshold=cfg.max_degradation,
        threshold_mode=cfg.mode,
        critical=cfg.critical,
        verdict=MetricVerdict.MISSING,
    )
    if b is None or c is None:
        base.note = "Metric missing in " + ("baseline" if b is None else "current run")
        return base

    abs_diff = c - b
    rel_diff = abs_diff / abs(b) if b != 0 else None
    worse = -abs_diff if higher_is_better else abs_diff  # positive == worse
    if cfg.mode == "relative":
        degradation = (worse / abs(b)) if b != 0 else (0.0 if worse <= 0 else float("inf"))
    else:
        degradation = worse
    base.absolute_difference = round(abs_diff, 6)
    base.relative_difference = round(rel_diff, 6) if rel_diff is not None else None
    base.degradation = round(degradation, 6) if np.isfinite(degradation) else degradation

    # paired bootstrap over per-sample scores
    paired = [
        (bs[metric], current.sample_scores[sid][metric])
        for sid, bs in baseline.sample_scores.items()
        if sid in current.sample_scores
        and bs.get(metric) is not None
        and current.sample_scores[sid].get(metric) is not None
    ]
    base.paired_samples = len(paired)
    if len(paired) >= thresholds.min_samples:
        diffs = np.array([cur - bas for bas, cur in paired], dtype=float)
        lo, hi = paired_bootstrap_ci(diffs, thresholds.confidence_level, thresholds.bootstrap_iterations)
        base.ci_low, base.ci_high = round(lo, 6), round(hi, 6)
        if higher_is_better:
            base.significant = hi < 0 if worse > 0 else lo > 0
        else:
            base.significant = lo > 0 if worse > 0 else hi < 0

    # noise floor (absolute change too small to matter, e.g. 2 ms of latency)
    if abs(abs_diff) < cfg.noise_floor:
        base.verdict = MetricVerdict.STABLE
        base.note = "Change below noise floor"
        return base

    threshold = cfg.max_degradation
    if degradation > threshold:
        if thresholds.require_significance and base.significant is False:
            base.verdict = MetricVerdict.WARNING
            base.note = "Threshold exceeded but not statistically significant (CI includes zero)"
        else:
            base.verdict = MetricVerdict.REGRESSED
    elif degradation > thresholds.warning_ratio * threshold:
        base.verdict = MetricVerdict.WARNING
        base.note = "Approaching threshold"
    elif -degradation > (thresholds.improvement_margin if cfg.mode == "absolute" else threshold / 2):
        if base.significant is False and thresholds.require_significance:
            base.verdict = MetricVerdict.STABLE
            base.note = "Improvement not statistically significant"
        else:
            base.verdict = MetricVerdict.IMPROVED
    else:
        base.verdict = MetricVerdict.STABLE
    return base


def compare_runs(baseline: RunSnapshot, current: RunSnapshot, thresholds: ThresholdConfig) -> ComparisonResult:
    issues = check_equivalence(baseline, current)
    comparisons = [
        _compare_metric(metric, baseline, current, thresholds.metrics[metric], thresholds)
        for metric in ALL_METRICS
        if metric in thresholds.metrics
    ]
    return ComparisonResult(
        baseline_run_id=baseline.run_id,
        current_run_id=current.run_id,
        equivalent=not issues,
        equivalence_issues=issues,
        comparisons=comparisons,
        baseline_weighted_score=weighted_score(baseline, thresholds),
        current_weighted_score=weighted_score(current, thresholds),
        config_changes=diff_configs(baseline.config, current.config),
    )
