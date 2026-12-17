"""RAG quality regression gate (used by CI).

Runs an evaluation (or loads an existing run), compares it with the approved
baseline, writes JSON/Markdown reports and exits with:

  0  PASS / IMPROVED / WARNING
  1  FAILED (critical regression) -> blocks CI
  2  INCONCLUSIVE (only with --fail-on-inconclusive)
  3  evaluation could not be executed (distinct from low quality)
  4  WARNING (only with --fail-on-warning)

Examples:
  python scripts/run_regression.py
  python scripts/run_regression.py --set chunk_size=300 --fail-on-inconclusive
  python scripts/run_regression.py --run-id RAG-20261217-101500-ab12
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import _cli

from app.evaluation.runner import EvaluationService, create_evaluator, load_snapshot
from app.regression.quality_gate import QualityGate
from app.regression.regression_detector import EVALUATION_ERROR_EXIT_CODE, gate_exit_code
from app.regression.report_generator import render_markdown
from app.services import Container


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-id", help="Use an existing evaluation run instead of running a new one")
    parser.add_argument("--baseline-id", help="Compare with this baseline instead of the active one")
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--evaluator", choices=["ragas", "deepeval", "offline"])
    parser.add_argument("--limit", type=int)
    parser.add_argument("--set", nargs="*", dest="overrides", help="Configuration overrides key=value")
    parser.add_argument("--fail-on-inconclusive", action="store_true")
    parser.add_argument("--fail-on-warning", action="store_true")
    parser.add_argument("--output", type=Path, help="Also write the JSON report to this path")
    args = parser.parse_args()

    base = Container()
    if args.run_id:
        snapshot = load_snapshot(base, args.run_id)
        if snapshot is None:
            print(f"Evaluation run {args.run_id} not found")
            return EVALUATION_ERROR_EXIT_CODE
    else:
        container = base.with_overrides(_cli.parse_overrides(args.overrides))
        evaluator = create_evaluator(container.settings, args.evaluator)
        snapshot = EvaluationService(container).run(dataset_path=args.dataset, evaluator=evaluator, limit=args.limit)

    gate = QualityGate(base).evaluate_run(snapshot, args.baseline_id)
    report = gate.report
    markdown = render_markdown(report)
    print(markdown)
    _cli.write_github_summary(markdown)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(report.model_dump_json(indent=2))
    print(
        json.dumps(
            {
                "run_id": report.run_id,
                "baseline_id": report.baseline_id,
                "status": report.status.value,
                "report": str(gate.markdown_path),
            }
        )
    )
    if snapshot.status == "failed":
        print(f"Evaluation execution failed: {snapshot.error}")
        return EVALUATION_ERROR_EXIT_CODE
    return gate_exit_code(report.status, args.fail_on_inconclusive, args.fail_on_warning)


if __name__ == "__main__":
    raise SystemExit(main())
