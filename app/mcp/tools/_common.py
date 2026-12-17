"""Shared helpers for MCP tools: container access, rate limiting, error translation."""

from __future__ import annotations

import functools
from collections.abc import Callable
from typing import Any, ParamSpec, TypeVar

from fastmcp.exceptions import ToolError

from app.observability.logging import get_logger
from app.observability.tracing import span
from app.operations import BaselineError, NotFoundError, OperationError
from app.rag.documents import DocumentValidationError
from app.security import AuthorizationError, RateLimiter, RateLimitExceeded
from app.services import Container

logger = get_logger(__name__)

P = ParamSpec("P")
R = TypeVar("R")

ContainerProvider = Callable[[], Container]


class ToolContext:
    def __init__(self, provider: ContainerProvider) -> None:
        self._provider = provider
        self._limiter: RateLimiter | None = None

    @property
    def container(self) -> Container:
        return self._provider()

    def check_rate_limit(self) -> None:
        if self._limiter is None:
            self._limiter = RateLimiter(self.container.settings.rate_limit_per_minute)
        self._limiter.check("mcp")


def tool_handler(ctx: ToolContext, name: str) -> Callable[[Callable[P, R]], Callable[P, R]]:
    """Wrap a tool: rate limit, trace span, and convert domain errors into MCP tool errors.

    Unexpected exceptions are logged and returned as a generic message so that no
    internal details or secrets leak to the MCP client.
    """

    def decorator(func: Callable[P, R]) -> Callable[P, R]:
        @functools.wraps(func)
        def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
            try:
                ctx.check_rate_limit()
                with span("mcp.tool", {"mcp.tool.name": name}):
                    return func(*args, **kwargs)
            except RateLimitExceeded as exc:
                raise ToolError(str(exc)) from exc
            except AuthorizationError as exc:
                raise ToolError(f"Not authorized: {exc}") from exc
            except (NotFoundError, OperationError, BaselineError, DocumentValidationError, ValueError) as exc:
                raise ToolError(str(exc)) from exc
            except ToolError:
                raise
            except Exception as exc:
                logger.exception("mcp tool failed", extra={"tool": name})
                raise ToolError(f"Internal error while executing {name} ({type(exc).__name__})") from exc

        return wrapper

    return decorator


def dump(model: Any) -> Any:
    return model
