"""Authorization and rate limiting shared by the REST API and the MCP server."""

from __future__ import annotations

import hmac
import threading
import time
from collections import defaultdict, deque

from app.config import Settings


class AuthorizationError(PermissionError):
    pass


class RateLimitExceeded(RuntimeError):
    def __init__(self, retry_after: float) -> None:
        super().__init__(f"Rate limit exceeded; retry after {retry_after:.0f}s")
        self.retry_after = retry_after


def verify_admin_token(settings: Settings, provided: str | None) -> None:
    """Constant-time comparison against ``ADMIN_API_TOKEN``.

    Administrative operations are disabled entirely when no token is configured.
    """
    expected = settings.admin_api_token.get_secret_value() if settings.admin_api_token else ""
    if not expected:
        raise AuthorizationError("Administrative operations are disabled: ADMIN_API_TOKEN is not configured")
    if not provided or not hmac.compare_digest(provided.encode(), expected.encode()):
        raise AuthorizationError("Invalid or missing administrative token")


class RateLimiter:
    """Sliding-window limiter keyed by client identity (thread-safe, in-process)."""

    def __init__(self, limit_per_minute: int, window_seconds: float = 60.0) -> None:
        self.limit = limit_per_minute
        self.window = window_seconds
        self._hits: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def check(self, key: str) -> None:
        now = time.monotonic()
        with self._lock:
            hits = self._hits[key]
            while hits and now - hits[0] > self.window:
                hits.popleft()
            if len(hits) >= self.limit:
                raise RateLimitExceeded(self.window - (now - hits[0]))
            hits.append(now)
