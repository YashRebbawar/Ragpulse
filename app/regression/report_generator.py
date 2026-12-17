"""Regression report generation (structured JSON + human-readable Markdown).

Every value in a report is taken from stored evaluation runs; causes and
recommendations are derived from the observed metric verdicts and the actual
configuration diff between the runs.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

from app.database.models import new_id
from app.regression.models import MetricVerdict, RegressionReport, RegressionStatus, RunSnapshot
from app.regression.regression_detector import Classification

_CAUSES_BY_CONFIG = {
    "chunk_size": "Chunk size changed ({baseline} -> {current})",
    "chunk_overlap": "Chunk overlap changed ({baseline} -> {current})",
    "embedding_model": "Embedding model changed ({baseline} -> {current})",
    "embedding_provider": "Embedding provider changed ({baseline} -> {current})",
    "embedding_dimensions": "Embedding dimensions changed ({baseline} -> {current})",
    "top_k": "Top-k changed ({baseline} -> {current})",
    "retrieval_strategy": "Retrieval strategy changed ({baseline} -> {current})",
    "reranker": "Reranker changed ({baseline} -> {current})",
    "similarity_threshold": "Similarity threshold changed ({baseline} -> {current})",
    "min_relevance_score": "Minimum relevance score changed ({baseline} -> {current})",
    "llm_model": "LLM model changed ({baseline} -> {current})",
    "llm_provider": "LLM provider changed ({baseline} -> {current})",
    "llm_temperature": "LLM temperature changed ({baseline} -> {current})",
    "prompt_version": "Prompt template version changed ({baseline} -> {current})",
}
_RETRIEVAL_KEYS = {
    "chunk_size",
    "chunk_overlap",
    "embedding_model",
    "embedding_provider",
    "embedding_dimensions",
    "top_k",
    "retrieval_strategy",
    "reranker",
    "similarity_threshold",
    "min_relevance_score",
}
_GENERATION_KEYS = {"llm_model", "llm_provider", "llm_temperature", "prompt_version"}
_RETRIEVAL_METRICS = {"context_precision", "context_recall", "retrieval_latency_ms"}
_GENERATION_METRICS = {
    "faithfulness",
    "answer_relevancy",
    "answer_correctness",
    "generation_latency_ms",
    "total_tokens",
}


def _run_info(snapshot: RunSnapshot | None) -> dict:
    if snapshot is None:
        return {}
    return {
        "run_id": snapshot.run_id,
        "status": snapshot.status,
        "evaluator": snapshot.evaluator,
        "dataset": f"{snapshot.dataset_name}@{snapshot.dataset_version}",
        "dataset_hash": snapshot.dataset_hash,
        "config_fingerprint": snapshot.config_fingerprint,
        "git_commit": snapshot.git_commit,
        "created_at": snapshot.created_at.isoformat() if snapshot.created_at else None,
        "samples": snapshot.sample_count,
        "failed_samples": snapshot.failed_sample_count,
    }


def build_report(
    classification: Classification,
    current: RunSnapshot,
    baseline: RunSnapshot | None,
    baseline_id: str | None,
) -> RegressionReport:
    comparison = classification.comparison
    causes: list[str] = []
    recommendations: list[str] = []
    changes = comparison.config_changes if comparison else {}

    bad_metrics = {
        c.metric
        for c in (comparison.comparisons if comparison else [])
        if c.verdict in (MetricVerdict.REGRESSED, MetricVerdict.WARNING)
    }
    for key, change in changes.items():
        template = _CAUSES_BY_CONFIG.get(key)
        if not template:
            continue
        relevant = (
            (key in _RETRIEVAL_KEYS and bad_metrics & _RETRIEVAL_METRICS)
            or (key in _GENERATION_KEYS and bad_metrics & _GENERATION_METRICS)
            or not bad_metrics
        )
        if relevant:
            causes.append(template.format(**change))
    if bad_metrics and not changes:
        causes.append(
            "No RAG configuration change detected: investigate code changes, index contents, "
            "or evaluation nondeterminism"
        )

    status = classification.status
    if status == RegressionStatus.FAILED:
        if bad_metrics & _RETRIEVAL_METRICS:
            recommendations.append(
                "Investigate retrieval configuration (chunking, embeddings, top-k, reranking) "
                "before approving deployment."
            )
        if bad_metrics & _GENERATION_METRICS:
            recommendations.append("Review prompt template and LLM configuration; inspect low-scoring samples.")
        recommendations.append("Do not approve this run as a baseline; the CI quality gate blocks the change.")
    elif status == RegressionStatus.WARNING:
        recommendations.append(
            "Review metrics approaching their thresholds; consider re-running the evaluation "
            "to rule out nondeterminism."
        )
    elif status == RegressionStatus.INCONCLUSIVE:
        recommendations.append(
            "Resolve the listed reasons (dataset/evaluator compatibility, sample size, "
            "evaluation errors) and re-run the evaluation."
        )
        if baseline is None:
            recommendations.append("Approve a reviewed evaluation run explicitly to create the first baseline.")
    elif status == RegressionStatus.IMPROVED:
        recommendations.append(
            "Quality improved. If the change is intended, a maintainer may explicitly approve "
            "this run as the new baseline."
        )
    else:
        recommendations.append("No unacceptable regression detected; safe to proceed.")

    if status == RegressionStatus.FAILED:
        summary = f"Critical quality regression detected in {len(classification.failed_metrics)} metric(s)."
    elif status == RegressionStatus.INCONCLUSIVE:
        summary = "Comparison is inconclusive: " + "; ".join(classification.inconclusive_reasons[:3])
    elif status == RegressionStatus.WARNING:
        summary = f"{len(classification.warnings)} metric(s) need attention; no critical regression."
    elif status == RegressionStatus.IMPROVED:
        summary = "Overall quality improved without critical metric degradation."
    else:
        summary = "No unacceptable regression detected."

    return RegressionReport(
        report_id=new_id("REG"),
        run_id=current.run_id,
        baseline_id=baseline_id,
        baseline_run_id=baseline.run_id if baseline else None,
        status=status,
        generated_at=datetime.now(UTC),
        equivalent=comparison.equivalent if comparison else False,
        summary=summary,
        comparison=comparison,
        failed_metrics=classification.failed_metrics,
        warnings=classification.warnings,
        inconclusive_reasons=classification.inconclusive_reasons,
        improvements=classification.improvements,
        possible_causes=causes,
        recommendations=recommendations,
        current_run=_run_info(current),
        baseline_run=_run_info(baseline),
    )


def _num(value: float | None, digits: int = 4) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"


def render_markdown(report: RegressionReport) -> str:
    lines = [
        "# RAG QUALITY REGRESSION REPORT",
        "",
        f"- **Run ID:** {report.run_id}",
        f"- **Baseline ID:** {report.baseline_id or 'none'}",
        f"- **Status:** {report.status.value}",
        f"- **Equivalent comparison:** {'yes' if report.equivalent else 'NO'}",
        f"- **Generated:** {report.generated_at.isoformat()}",
        "",
        f"> {report.summary}",
        "",
    ]
    if report.comparison:
        lines += [
            "## Metric comparison",
            "",
            "| Metric | Baseline | Current | Difference | Relative | Threshold | 95% CI (paired) | Verdict |",
            "|---|---:|---:|---:|---:|---:|---|---|",
        ]
        for c in report.comparison.comparisons:
            rel = "n/a" if c.relative_difference is None else f"{c.relative_difference * 100:+.1f}%"
            diff = "n/a" if c.absolute_difference is None else f"{c.absolute_difference:+.4f}"
            thr = f"{c.threshold * 100:.0f}%" if c.threshold_mode == "relative" else f"{c.threshold:.2f}"
            ci = "n/a" if c.ci_low is None else f"[{c.ci_low:+.4f}, {c.ci_high:+.4f}] (n={c.paired_samples})"
            crit = " (critical)" if c.critical else ""
            lines.append(
                f"| {c.metric}{crit} | {_num(c.baseline)} | {_num(c.current)} | {diff} | {rel} | {thr} | {ci} "
                f"| {c.verdict.value} |"
            )
        delta = report.comparison.weighted_score_delta
        lines += [
            "",
            f"Weighted quality score: baseline {_num(report.comparison.baseline_weighted_score)}, "
            f"current {_num(report.comparison.current_weighted_score)}, delta "
            f"{'n/a' if delta is None else f'{delta:+.4f}'}",
            "",
        ]
        if report.comparison.config_changes:
            lines += ["## Configuration changes", "", "| Setting | Baseline | Current |", "|---|---|---|"]
            for key, ch in report.comparison.config_changes.items():
                lines.append(f"| {key} | {ch['baseline']} | {ch['current']} |")
            lines.append("")
    sections = [
        ("REGRESSION DETECTED", report.failed_metrics),
        ("Warnings", report.warnings),
        ("Inconclusive reasons", report.inconclusive_reasons),
        ("Improvements", report.improvements),
        ("Possible causes", report.possible_causes),
        ("Recommendations", report.recommendations),
    ]
    for title, items in sections:
        if items:
            lines += [f"## {title}", ""] + [f"- {item}" for item in items] + [""]
    lines += [
        "## Runs",
        "",
        f"- Current: `{json.dumps(report.current_run, default=str)}`",
        f"- Baseline: `{json.dumps(report.baseline_run, default=str)}`",
        "",
    ]
    return "\n".join(lines)


def write_report(report: RegressionReport, directory: Path) -> tuple[Path, Path]:
    directory.mkdir(parents=True, exist_ok=True)
    json_path = directory / f"{report.run_id}.json"
    md_path = directory / f"{report.run_id}.md"
    json_path.write_text(report.model_dump_json(indent=2))
    md_path.write_text(render_markdown(report))
    return json_path, md_path
