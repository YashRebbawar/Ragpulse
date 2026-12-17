"""Explicitly approve an evaluation run as the quality baseline (authorized operation).

Requires ADMIN_API_TOKEN to be configured and the same token to be passed via
--token or the BASELINE_APPROVAL_TOKEN environment variable.

Example:
  python scripts/approve_baseline.py --run-id RAG-... --reason "Initial reviewed baseline" --approved-by alice
"""

from __future__ import annotations

import argparse
import json
import os

import _cli  # noqa: F401

from app import operations
from app.regression.baseline_manager import BaselineError
from app.security import AuthorizationError
from app.services import Container


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--reason", required=True)
    parser.add_argument("--approved-by", required=True)
    parser.add_argument("--token", default=os.environ.get("BASELINE_APPROVAL_TOKEN"))
    parser.add_argument("--allow-regressed", action="store_true", help="Approve a run that FAILED the gate")
    args = parser.parse_args()
    try:
        result = operations.approve_new_baseline(
            Container(), args.run_id, args.reason, args.approved_by, args.token, args.allow_regressed
        )
    except (AuthorizationError, BaselineError) as exc:
        print(json.dumps({"approval_status": "rejected", "reason": str(exc)}, indent=2))
        return 1
    print(json.dumps(result.model_dump(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
