"""Regression engine tests: comparison, thresholds, classification, reports, gate exit codes."""

from __future__ import annotations

import json

import pytest

from app.regression.comparison_engine import check_equivalence, compare_runs, paired_bootstrap_ci, weighted_score
from app.regression.fingerprint import diff_configs, fingerprint_config, git_commit
from app.regression.models import MetricSummary, MetricVerdict, RegressionStatus, RunSnapshot
from app.regression.regression_detector import RegressionDetector, gate_exit_code
from app.regression.report_generator import build_report, render_markdown, write_report
from app.regression.threshold_config import MetricThreshold, ThresholdConfig

pytestmark = pytest.mark.regression

QUALITY = {
    "faithfulness": 0.90,
    "answer_relevancy": 0.91,
    "context_precision": 0.87,
    "context_recall": 0.88,
    "answer_correctness": 0.90,
}
PERF = {"retrieval_latency_ms": 100.0, "generation_latency_ms": 800.0, "total_tokens": 500.0}
CONFIG = {"embedding_model": "m1", "chunk_size": 600, "top_k": 5, "llm_model": "gpt", "prompt_version": "v1"}


def snap(
    run_id: str = "RUN-B",
    n: int = 30,
    overrides: dict | None = None,
    per_sample: bool = False,
    noise: float = 0.0,
    **kwargs: object,
) -> RunSnapshot:
    values = {**QUALITY, **PERF, **(overrides or {})}
    metrics = {
        k: MetricSummary(mean=v, std=0.05, count=n, missing=0) if v is not None else MetricSummary(mean=None)
        for k, v in values.items()
    }
    samples = {}
    if per_sample:
        for i in range(n):
            jitter = noise * (1 if i % 2 else -1)
            samples[f"s{i}"] = {k: (v + jitter if v is not None else None) for k, v in values.items()}
    base = dict(
        run_id=run_id,
        status="completed",
        evaluator="ragas",
        dataset_name="ds",
        dataset_version="1",
        dataset_hash="h" * 64,
        config_fingerprint="fp",
        config=dict(CONFIG),
        sample_count=n,
        metrics=metrics,
        sample_scores=samples,
    )
    base.update(kwargs)
    return RunSnapshot(**base)  # type: ignore[arg-type]


@pytest.fixture
def detector() -> RegressionDetector:
    return RegressionDetector(ThresholdConfig())


# ----------------------------------------------------------------------------- the spec examples
def test_faithfulness_drop_beyond_threshold_fails(detector: RegressionDetector) -> None:
    result = detector.classify(snap(), snap("RUN-C", overrides={"faithfulness": 0.82}))
    assert result.status == RegressionStatus.FAILED
    comp = result.comparison.get("faithfulness")  # type: ignore[union-attr]
    assert comp.verdict == MetricVerdict.REGRESSED
    assert comp.absolute_difference == pytest.approx(-0.08)
    assert comp.relative_difference == pytest.approx(-0.08 / 0.90, rel=1e-4)
    assert any("faithfulness" in f for f in result.failed_metrics)


def test_faithfulness_improvement_passes_or_improves(detector: RegressionDetector) -> None:
    result = detector.classify(snap(), snap("RUN-C", overrides={"faithfulness": 0.91}))
    assert result.status in (RegressionStatus.PASS, RegressionStatus.IMPROVED)
    assert result.comparison.get("faithfulness").verdict in (MetricVerdict.STABLE, MetricVerdict.IMPROVED)  # type: ignore[union-attr]


def test_clear_overall_improvement_is_improved(detector: RegressionDetector) -> None:
    better = {k: v + 0.05 for k, v in QUALITY.items()}
    assert detector.classify(snap(), snap("RUN-C", overrides=better)).status == RegressionStatus.IMPROVED


def test_identical_runs_pass(detector: RegressionDetector) -> None:
    assert detector.classify(snap(), snap("RUN-C")).status == RegressionStatus.PASS


# ----------------------------------------------------------------------------- warnings
def test_metric_approaching_threshold_warns(detector: RegressionDetector) -> None:
    result = detector.classify(snap(), snap("RUN-C", overrides={"context_precision": 0.87 - 0.04}))
    assert result.status == RegressionStatus.WARNING
    assert result.comparison.get("context_precision").verdict == MetricVerdict.WARNING  # type: ignore[union-attr]


def test_non_critical_latency_regression_warns(detector: RegressionDetector) -> None:
    result = detector.classify(snap(), snap("RUN-C", overrides={"retrieval_latency_ms": 150.0}))
    assert result.status == RegressionStatus.WARNING
    comp = result.comparison.get("retrieval_latency_ms")  # type: ignore[union-attr]
    assert comp.verdict == MetricVerdict.REGRESSED and not comp.critical
    assert comp.degradation == pytest.approx(0.5)


def test_latency_change_below_noise_floor_is_stable(detector: RegressionDetector) -> None:
    b = snap(overrides={"retrieval_latency_ms": 2.0})
    c = snap("RUN-C", overrides={"retrieval_latency_ms": 4.0})  # +100 % but only 2 ms
    assert detector.classify(b, c).comparison.get("retrieval_latency_ms").verdict == MetricVerdict.STABLE  # type: ignore[union-attr]


def test_critical_latency_threshold_can_fail() -> None:
    cfg = ThresholdConfig()
    cfg.metrics["generation_latency_ms"] = MetricThreshold(max_degradation=0.25, mode="relative", critical=True)
    result = RegressionDetector(cfg).classify(snap(), snap("C", overrides={"generation_latency_ms": 1200.0}))
    assert result.status == RegressionStatus.FAILED


# ----------------------------------------------------------------------------- aggregate cannot hide critical failure
def test_strong_aggregate_does_not_mask_critical_regression(detector: RegressionDetector) -> None:
    current = {k: min(1.0, v + 0.08) for k, v in QUALITY.items()}
    current["context_precision"] = 0.87 - 0.11
    result = detector.classify(snap(), snap("RUN-C", overrides=current))
    assert result.comparison.weighted_score_delta > 0  # type: ignore[union-attr]
    assert result.status == RegressionStatus.FAILED


# ----------------------------------------------------------------------------- statistics
def test_significance_downgrades_noisy_breach_to_warning(detector: RegressionDetector) -> None:
    base = snap(per_sample=True, noise=0.0)
    # large per-sample noise with a mean drop of 0.04 (> 0.03 threshold): CI includes zero
    cur = snap("RUN-C", per_sample=False, overrides={"faithfulness": 0.86})
    cur.sample_scores = {
        f"s{i}": {**{k: v for k, v in QUALITY.items()}, "faithfulness": 0.86 + (0.4 if i % 2 else -0.4)}
        for i in range(30)
    }
    comp = detector.classify(base, cur).comparison.get("faithfulness")  # type: ignore[union-attr]
    assert comp.ci_low is not None and comp.ci_low < 0 < comp.ci_high
    assert comp.significant is False and comp.verdict == MetricVerdict.WARNING


def test_significant_paired_drop_is_regression(detector: RegressionDetector) -> None:
    base = snap(per_sample=True)
    cur = snap("RUN-C", per_sample=True, overrides={"faithfulness": 0.80})
    comp = detector.classify(base, cur).comparison.get("faithfulness")  # type: ignore[union-attr]
    assert comp.paired_samples == 30 and comp.significant is True
    assert comp.ci_high < 0 and comp.verdict == MetricVerdict.REGRESSED


def test_paired_bootstrap_ci_is_deterministic() -> None:
    import numpy as np

    diffs = np.array([0.1, -0.05, 0.02, 0.0, 0.07] * 4)
    assert paired_bootstrap_ci(diffs, 0.95, 500) == paired_bootstrap_ci(diffs, 0.95, 500)
    lo, hi = paired_bootstrap_ci(diffs, 0.95, 500)
    assert lo <= diffs.mean() <= hi


# ----------------------------------------------------------------------------- inconclusive
def test_no_baseline_is_inconclusive(detector: RegressionDetector) -> None:
    result = detector.classify(None, snap())
    assert result.status == RegressionStatus.INCONCLUSIVE and "No approved baseline" in result.inconclusive_reasons[0]


def test_failed_evaluation_is_inconclusive(detector: RegressionDetector) -> None:
    result = detector.classify(snap(), snap("C", status="failed", error="API key invalid", metrics={}))
    assert result.status == RegressionStatus.INCONCLUSIVE and "API key invalid" in result.inconclusive_reasons[0]


def test_insufficient_samples_is_inconclusive(detector: RegressionDetector) -> None:
    result = detector.classify(snap(), snap("C", n=5, overrides={"faithfulness": 0.5}))
    assert result.status == RegressionStatus.INCONCLUSIVE
    assert any("minimum" in r for r in result.inconclusive_reasons)


def test_missing_metric_is_inconclusive(detector: RegressionDetector) -> None:
    result = detector.classify(snap(), snap("C", overrides={"context_recall": None}))
    assert result.status == RegressionStatus.INCONCLUSIVE
    assert result.comparison.get("context_recall").verdict == MetricVerdict.MISSING  # type: ignore[union-attr]


def test_too_many_missing_observations_is_inconclusive(detector: RegressionDetector) -> None:
    cur = snap("C")
    cur.metrics["faithfulness"] = MetricSummary(mean=0.9, count=20, missing=10)
    result = detector.classify(snap(), cur)
    assert result.status == RegressionStatus.INCONCLUSIVE
    assert any("missing 10/30" in r for r in result.inconclusive_reasons)


@pytest.mark.parametrize(
    "change, needle",
    [
        ({"dataset_hash": "x" * 64}, "dataset differs"),
        ({"dataset_version": "2"}, "dataset differs"),
        ({"evaluator": "offline"}, "Evaluator differs"),
    ],
)
def test_non_equivalent_comparisons_are_flagged(detector: RegressionDetector, change: dict, needle: str) -> None:
    result = detector.classify(snap(), snap("C", overrides={"faithfulness": 0.5}, **change))
    assert result.status == RegressionStatus.INCONCLUSIVE
    assert result.comparison is not None and not result.comparison.equivalent
    assert any(needle in r for r in result.inconclusive_reasons)


def test_eval_model_change_is_non_equivalent() -> None:
    b = snap(config={**CONFIG, "eval_llm_model": "gpt-4o-mini"})
    c = snap("C", config={**CONFIG, "eval_llm_model": "gpt-4o"})
    assert check_equivalence(b, c)


# ----------------------------------------------------------------------------- thresholds config
def test_threshold_config_loading(tmp_path) -> None:  # type: ignore[no-untyped-def]
    path = tmp_path / "t.json"
    path.write_text(json.dumps({"metrics": {"faithfulness": {"max_degradation": 0.1}}, "min_samples": 3}))
    cfg = ThresholdConfig.load(path)
    assert cfg.metrics["faithfulness"].max_degradation == 0.1
    assert cfg.metrics["context_recall"].max_degradation == 0.05  # defaults kept
    assert cfg.min_samples == 3
    assert ThresholdConfig.load(tmp_path / "missing.json").min_samples == 10
    with pytest.raises(ValueError):
        ThresholdConfig(metrics={"bogus": MetricThreshold(max_degradation=1)})


def test_threshold_configuration_changes_outcome() -> None:
    lenient = ThresholdConfig()
    lenient.metrics["faithfulness"] = MetricThreshold(max_degradation=0.2)
    result = RegressionDetector(lenient).classify(snap(), snap("C", overrides={"faithfulness": 0.82}))
    assert result.status != RegressionStatus.FAILED


def test_weighted_score() -> None:
    assert weighted_score(snap(), ThresholdConfig()) == pytest.approx(
        (0.25 * 0.90 + 0.2 * 0.91 + 0.2 * 0.87 + 0.2 * 0.88 + 0.15 * 0.90) / 1.0
    )
    assert weighted_score(snap(overrides={"faithfulness": None}), ThresholdConfig()) is None


# ----------------------------------------------------------------------------- fingerprint
def test_fingerprint_is_stable_and_sensitive() -> None:
    base = {"embedding_model": "a", "chunk_size": 600, "top_k": 5, "irrelevant": 1}
    fp = fingerprint_config(base, "1.0")
    assert fp == fingerprint_config(dict(reversed(list(base.items()))), "1.0")
    assert fp == fingerprint_config({**base, "irrelevant": 2}, "1.0")
    for key, value in (("embedding_model", "b"), ("chunk_size", 800), ("top_k", 3)):
        assert fingerprint_config({**base, key: value}, "1.0") != fp
    assert fingerprint_config(base, "2.0") != fp
    assert len(fp) == 16


def test_diff_configs_and_git_commit(monkeypatch: pytest.MonkeyPatch) -> None:
    assert diff_configs({"a": 1, "b": 2}, {"a": 1, "b": 3, "c": 4}) == {
        "b": {"baseline": 2, "current": 3},
        "c": {"baseline": None, "current": 4},
    }
    monkeypatch.setenv("GITHUB_SHA", "abc123")
    assert git_commit() == "abc123"


# ----------------------------------------------------------------------------- reports
def test_failed_report_contains_causes_and_recommendations(detector: RegressionDetector, tmp_path) -> None:  # type: ignore[no-untyped-def]
    baseline = snap()
    current = snap("RAG-2026-001", overrides={"context_precision": 0.76}, config={**CONFIG, "chunk_size": 1200})
    classification = detector.classify(baseline, current)
    report = build_report(classification, current, baseline, "BASELINE-001")
    assert report.status == RegressionStatus.FAILED
    assert "Chunk size changed (600 -> 1200)" in report.possible_causes
    assert any("retrieval configuration" in r for r in report.recommendations)
    md = render_markdown(report)
    assert "RAG QUALITY REGRESSION REPORT" in md and "Run ID:** RAG-2026-001" in md
    assert "| context_precision (critical) | 0.8700 | 0.7600 | -0.1100" in md
    assert "## REGRESSION DETECTED" in md and "| chunk_size | 600 | 1200 |" in md
    json_path, md_path = write_report(report, tmp_path)
    assert json.loads(json_path.read_text())["status"] == "FAILED" and md_path.read_text() == md


@pytest.mark.parametrize(
    "baseline, current, status, phrase",
    [
        (None, snap(), RegressionStatus.INCONCLUSIVE, "Approve a reviewed evaluation run"),
        (snap(), snap("C"), RegressionStatus.PASS, "safe to proceed"),
        (
            snap(),
            snap("C", overrides={k: v + 0.05 for k, v in QUALITY.items()}),
            RegressionStatus.IMPROVED,
            "explicitly approve",
        ),
        (snap(), snap("C", overrides={"context_precision": 0.83}), RegressionStatus.WARNING, "re-running"),
    ],
)
def test_report_recommendations_per_status(baseline, current, status, phrase, detector) -> None:  # type: ignore[no-untyped-def]
    report = build_report(detector.classify(baseline, current), current, baseline, None)
    assert report.status == status
    assert any(phrase in r for r in report.recommendations)
    assert render_markdown(report).count("# RAG QUALITY REGRESSION REPORT") == 1


def test_regression_without_config_change_mentions_nondeterminism(detector: RegressionDetector) -> None:
    current = snap("C", overrides={"faithfulness": 0.7})
    report = build_report(detector.classify(snap(), current), current, snap(), "B")
    assert any("No RAG configuration change" in c for c in report.possible_causes)


# ----------------------------------------------------------------------------- CI gate exit codes
@pytest.mark.parametrize(
    "status, strict, warn, code",
    [
        (RegressionStatus.PASS, False, False, 0),
        (RegressionStatus.IMPROVED, True, True, 0),
        (RegressionStatus.WARNING, False, False, 0),
        (RegressionStatus.WARNING, False, True, 4),
        (RegressionStatus.FAILED, False, False, 1),
        (RegressionStatus.INCONCLUSIVE, False, False, 0),
        (RegressionStatus.INCONCLUSIVE, True, False, 2),
    ],
)
def test_gate_exit_codes(status: RegressionStatus, strict: bool, warn: bool, code: int) -> None:
    assert gate_exit_code(status, strict, warn) == code


def test_compare_runs_reports_config_changes() -> None:
    comparison = compare_runs(snap(), snap("C", config={**CONFIG, "top_k": 8}), ThresholdConfig())
    assert comparison.config_changes == {"top_k": {"baseline": 5, "current": 8}}
    assert comparison.equivalent
