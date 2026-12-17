"""Ingest documents into the vector store.

Examples:
  python scripts/ingest.py                       # ingest data/documents
  python scripts/ingest.py --path api_reference.md --metadata team=platform
"""

from __future__ import annotations

import argparse
import json

import _cli  # noqa: F401  (adds project root to sys.path)

from app.services import Container


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--path", help="Single document (relative to the documents directory)")
    parser.add_argument("--metadata", nargs="*", help="key=value metadata for --path")
    args = parser.parse_args()
    container = Container()
    if args.path:
        metadata = _cli.parse_overrides(args.metadata)
        results = [container.ingestion.ingest_path(args.path, metadata)]
    else:
        results = container.ingestion.ingest_directory()
    for r in results:
        print(
            json.dumps(
                {
                    "status": r.status,
                    "filename": r.filename,
                    "document_id": r.document_id,
                    "chunks": r.chunks_created,
                    "duration_ms": r.duration_ms,
                    "message": r.message,
                }
            )
        )
    print(json.dumps({"collection": container.store.collection_name, **container.document_stats()}))
    return 0 if all(r.status in ("indexed", "duplicate") for r in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
