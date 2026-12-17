"""Run an evaluation of the RAG pipeline on the evaluation dataset.

Examples:
  python scripts/evaluate.py                          # configured evaluator (EVALUATOR env)
  python scripts/evaluate.py --evaluator ragas        # requires OPENAI_API_KEY
  python scripts/evaluate.py --set chunk_size=800 top_k=3 --limit 10
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import _cli

from app.evaluation.runner import EvaluationService, create_evaluator
from app.regression.regression_detector import EVALUATION_ERROR_EXIT_CODE
from app.services import Container


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", type=Path, help="Path to an evaluation dataset JSON file")
    parser.add_argument("--evaluator", choices=["ragas", "deepeval", "offline"])
    parser.add_argument("--limit", type=int, help="Only evaluate the first N samples")
    parser.add_argument("--set", nargs="*", dest="overrides", help="Configuration overrides key=value")
    args = parser.parse_args()

    container = Container().with_overrides(_cli.parse_overrides(args.overrides))
    evaluator = create_evaluator(container.settings, args.evaluator)
    snapshot = EvaluationService(container).run(dataset_path=args.dataset, evaluator=evaluator, limit=args.limit)
    print(
        json.dumps(
            {
                "run_id": snapshot.run_id,
                "status": snapshot.status,
                "evaluator": snapshot.evaluator,
                "dataset": f"{snapshot.dataset_name}@{snapshot.dataset_version}",
                "config_fingerprint": snapshot.config_fingerprint,
                "metrics": {k: v.mean for k, v in snapshot.metrics.items()},
                "error": snapshot.error,
                "results": str(container.settings.data_dir / "results" / f"{snapshot.run_id}.json"),
            },
            indent=2,
        )
    )
    return EVALUATION_ERROR_EXIT_CODE if snapshot.status == "failed" else 0


if __name__ == "__main__":
    raise SystemExit(main())
