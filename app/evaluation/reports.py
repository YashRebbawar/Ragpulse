"""Persist evaluation results as JSON and CSV, and render evaluation reports."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from app.regression.models import RunSnapshot


def write_run_results(
    directory: Path, snapshot: RunSnapshot, samples: list[dict[str, Any]], extra: dict[str, Any]
) -> tuple[Path, Path]:
    directory.mkdir(parents=True, exist_ok=True)
    json_path = directory / f"{snapshot.run_id}.json"
    csv_path = directory / f"{snapshot.run_id}.csv"
    payload = {
        "run": json.loads(snapshot.model_dump_json(exclude={"sample_scores"})),
        **extra,
        "samples": samples,
    }
    json_path.write_text(json.dumps(payload, indent=2, default=str))

    metric_names = sorted({m for s in samples for m in (s.get("scores") or {})})
    fields = [
        "sample_id",
        "category",
        "question",
        "answer",
        "retrieval_latency_ms",
        "generation_latency_ms",
        "total_tokens",
        "error",
        *metric_names,
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for s in samples:
            row = {k: s.get(k) for k in fields if k not in metric_names}
            row.update({m: (s.get("scores") or {}).get(m) for m in metric_names})
            writer.writerow(row)
    return json_path, csv_path


def render_evaluation_report(snapshot: RunSnapshot, category_breakdown: dict[str, dict[str, float]]) -> str:
    lines = [
        f"# Evaluation report — {snapshot.run_id}",
        "",
        f"- Status: **{snapshot.status}**",
        f"- Evaluator: `{snapshot.evaluator}`",
        f"- Dataset: `{snapshot.dataset_name}` version `{snapshot.dataset_version}` "
        f"(hash `{snapshot.dataset_hash[:12]}`)",
        f"- Configuration fingerprint: `{snapshot.config_fingerprint}`",
        f"- Git commit: `{snapshot.git_commit or 'unknown'}`",
        f"- Samples: {snapshot.sample_count} ({snapshot.failed_sample_count} failed)",
        "",
        "## Aggregate metrics",
        "",
        "| Metric | Mean | Std | Count | Missing |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, m in snapshot.metrics.items():
        mean = "n/a" if m.mean is None else f"{m.mean:.4f}"
        std = "n/a" if m.std is None else f"{m.std:.4f}"
        lines.append(f"| {name} | {mean} | {std} | {m.count} | {m.missing} |")
    if category_breakdown:
        metric_names = sorted({k for v in category_breakdown.values() for k in v})
        lines += [
            "",
            "## By category",
            "",
            "| Category | " + " | ".join(metric_names) + " |",
            "|---|" + "---:|" * len(metric_names),
        ]
        for cat, values in sorted(category_breakdown.items()):
            cells = [f"{values[m]:.3f}" if values.get(m) is not None else "n/a" for m in metric_names]
            lines.append(f"| {cat} | " + " | ".join(cells) + " |")
    lines += ["", "## Configuration", "", "```json", json.dumps(snapshot.config, indent=2), "```", ""]
    if snapshot.error:
        lines += ["## Error", "", snapshot.error, ""]
    return "\n".join(lines)
