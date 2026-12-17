"""Benchmark RAG configurations (chunking, overlap, top-k, embeddings, reranking, dense vs hybrid).

Every variant is run as a tracked experiment (separate index per index-affecting
configuration) and evaluated on the evaluation dataset. Results are persisted to
data/benchmarks/<timestamp>.{json,md} and to the experiments table. Nothing is
promoted automatically.

Examples:
  python scripts/benchmark.py                    # default matrix
  python scripts/benchmark.py --limit 12         # faster, first 12 samples
  python scripts/benchmark.py --matrix my.json   # custom {"name": {overrides}} JSON
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import UTC, datetime
from pathlib import Path

import _cli  # noqa: F401

from app.regression.experiment_tracker import ExperimentTracker
from app.services import Container

DEFAULT_MATRIX: dict[str, dict] = {
    "default": {},
    "chunk-300": {"chunk_size": 300, "chunk_overlap": 60},
    "chunk-1000": {"chunk_size": 1000, "chunk_overlap": 200},
    "overlap-0": {"chunk_overlap": 0},
    "top-k-3": {"top_k": 3},
    "top-k-8": {"top_k": 8},
    "dense-only": {"retrieval_strategy": "dense"},
    "sparse-only": {"retrieval_strategy": "sparse"},
    "no-reranker": {"reranker": "none"},
    "hashing-dim-128": {"embedding_dimensions": 128},
}
COLUMNS = [
    "faithfulness",
    "answer_relevancy",
    "context_precision",
    "context_recall",
    "answer_correctness",
    "retrieval_latency_ms",
    "total_tokens",
]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--matrix", type=Path, help="JSON object of variant name -> overrides")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--evaluator", choices=["ragas", "deepeval", "offline"])
    parser.add_argument("--only", nargs="*", help="Run only these variant names")
    args = parser.parse_args()
    matrix = json.loads(args.matrix.read_text()) if args.matrix else DEFAULT_MATRIX
    if args.only:
        matrix = {k: v for k, v in matrix.items() if k in args.only}

    container = Container()
    tracker = ExperimentTracker(container)
    rows = []
    for name, overrides in matrix.items():
        start = time.perf_counter()
        result = tracker.run(f"benchmark:{name}", overrides, "benchmark variant", args.limit, args.evaluator)
        metrics = {k: (v or {}).get("mean") for k, v in result["results"].items()}
        rows.append(
            {
                "variant": name,
                "overrides": overrides,
                "experiment_id": result["experiment_id"],
                "run_id": result["run_id"],
                "status": result["status"],
                "error": result["error"],
                "wall_seconds": round(time.perf_counter() - start, 2),
                "metrics": metrics,
            }
        )
        print(json.dumps(rows[-1]))

    out_dir = container.settings.data_dir / "benchmarks"
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    (out_dir / f"benchmark-{stamp}.json").write_text(json.dumps(rows, indent=2))
    lines = [
        f"# Benchmark {stamp}",
        "",
        f"Evaluator: `{args.evaluator or container.settings.evaluator}`; samples: {args.limit or 'all'}",
        "",
        "| Variant | " + " | ".join(COLUMNS) + " | status |",
        "|---|" + "---:|" * len(COLUMNS) + "---|",
    ]
    for row in rows:
        cells = [("n/a" if row["metrics"].get(c) is None else f"{row['metrics'][c]:.3f}") for c in COLUMNS]
        lines.append(f"| {row['variant']} | " + " | ".join(cells) + f" | {row['status']} |")
    (out_dir / f"benchmark-{stamp}.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0 if all(r["status"] == "completed" for r in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
