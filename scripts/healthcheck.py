"""Container health probe (stdlib only).

Usage: python scripts/healthcheck.py [URL]   (default: $HEALTHCHECK_URL or the API health endpoint)
Exit 0 when the endpoint answers with a status below 500 (and, for the API, reports status "ok").
"""

from __future__ import annotations

import json
import os
import sys
import urllib.error
import urllib.request


def main() -> int:
    url = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("HEALTHCHECK_URL", "http://127.0.0.1:8000/api/health")
    try:
        with urllib.request.urlopen(url, timeout=4) as response:  # noqa: S310 - fixed local URL
            body = response.read()
            if url.endswith("/api/health"):
                return 0 if json.loads(body).get("status") == "ok" else 1
            return 0
    except urllib.error.HTTPError as exc:
        return 0 if exc.code < 500 else 1  # e.g. the MCP endpoint answers 4xx to a plain GET
    except (urllib.error.URLError, TimeoutError, ValueError) as exc:
        print(f"unhealthy: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
