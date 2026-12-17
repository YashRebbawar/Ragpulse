"""Fail-safe Langfuse integration.

When Langfuse credentials are absent, or the SDK fails at any point, every
method degrades to a no-op and logs a warning: observability problems must never
break retrieval, generation or evaluation.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from app.config import Settings
from app.observability.logging import get_logger, redact

logger = get_logger(__name__)


class ObservationHandle:
    """Wraps a Langfuse observation; safe to use when Langfuse is disabled."""

    def __init__(self, observation: Any | None = None) -> None:
        self._observation = observation

    @property
    def trace_id(self) -> str | None:
        return getattr(self._observation, "trace_id", None)

    @property
    def id(self) -> str | None:
        return getattr(self._observation, "id", None)

    def update(self, **kwargs: Any) -> None:
        if self._observation is None:
            return
        try:
            self._observation.update(**kwargs)
        except Exception as exc:
            logger.warning("langfuse update failed", extra={"error": str(exc)})


class LangfuseClient:
    def __init__(self, settings: Settings, client: Any | None = None) -> None:
        self._client = client
        self.enabled = client is not None
        if client is None and settings.langfuse_enabled:
            try:
                from langfuse import Langfuse
                from opentelemetry.sdk.trace import TracerProvider

                assert settings.langfuse_public_key and settings.langfuse_secret_key
                self._client = Langfuse(
                    public_key=settings.langfuse_public_key.get_secret_value(),
                    secret_key=settings.langfuse_secret_key.get_secret_value(),
                    host=settings.langfuse_host,
                    environment=settings.environment,
                    # isolated provider: Langfuse receives only its own observations
                    tracer_provider=TracerProvider(),
                )
                self.enabled = True
                logger.info("langfuse enabled", extra={"host": settings.langfuse_host})
            except Exception as exc:
                logger.warning("langfuse initialisation failed; continuing without it", extra={"error": str(exc)})
                self._client = None
                self.enabled = False

    @contextmanager
    def observation(self, name: str, as_type: str = "span", **kwargs: Any) -> Iterator[ObservationHandle]:
        if not self.enabled or self._client is None:
            yield ObservationHandle()
            return
        try:
            manager = self._client.start_as_current_observation(
                name=name, as_type=as_type, **{k: redact(v, k) for k, v in kwargs.items()}
            )
            observation = manager.__enter__()
        except Exception as exc:
            logger.warning("langfuse observation failed", extra={"error": str(exc), "observation": name})
            yield ObservationHandle()
            return
        error: BaseException | None = None
        try:
            yield ObservationHandle(observation)
        except BaseException as exc:
            error = exc
            try:
                observation.update(level="ERROR", status_message=type(exc).__name__)
            except Exception as update_exc:
                logger.debug("langfuse error annotation failed", extra={"error": str(update_exc)})
            raise
        finally:
            try:
                if error is None:
                    manager.__exit__(None, None, None)
                else:
                    manager.__exit__(type(error), error, error.__traceback__)
            except Exception as exc:
                logger.warning("langfuse observation close failed", extra={"error": str(exc)})

    def score(
        self,
        name: str,
        value: float | str,
        trace_id: str | None = None,
        observation_id: str | None = None,
        comment: str | None = None,
        data_type: str | None = None,
    ) -> None:
        if not self.enabled or self._client is None or value is None:
            return
        try:
            self._client.create_score(
                name=name,
                value=value,
                trace_id=trace_id,
                observation_id=observation_id,
                comment=comment,
                data_type=data_type,
            )
        except Exception as exc:
            logger.warning("langfuse score failed", extra={"error": str(exc), "score": name})

    def event(self, name: str, metadata: dict[str, Any] | None = None, level: str = "DEFAULT") -> None:
        if not self.enabled or self._client is None:
            return
        try:
            self._client.create_event(name=name, metadata=redact(metadata or {}), level=level)
        except Exception as exc:
            logger.warning("langfuse event failed", extra={"error": str(exc), "event": name})

    def flush(self) -> None:
        if self.enabled and self._client is not None:
            try:
                self._client.flush()
            except Exception as exc:
                logger.warning("langfuse flush failed", extra={"error": str(exc)})

    def health(self) -> dict[str, Any]:
        return {"enabled": self.enabled}
