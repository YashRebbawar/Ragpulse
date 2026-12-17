"""Test doubles for external services (OpenAI, RAGAS metrics, DeepEval metrics, Langfuse)."""

from __future__ import annotations

from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any


class FakeChatCompletions:
    def __init__(self, content: str, prompt_tokens: int = 120, completion_tokens: int = 30) -> None:
        self.content = content
        self.prompt_tokens = prompt_tokens
        self.completion_tokens = completion_tokens
        self.calls: list[dict[str, Any]] = []

    def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        return SimpleNamespace(
            model=kwargs["model"],
            choices=[SimpleNamespace(message=SimpleNamespace(content=self.content))],
            usage=SimpleNamespace(prompt_tokens=self.prompt_tokens, completion_tokens=self.completion_tokens),
        )


class FakeOpenAI:
    def __init__(self, content: str, **kwargs: Any) -> None:
        self.chat = SimpleNamespace(completions=FakeChatCompletions(content, **kwargs))


class FakeRagasMetric:
    """Mimics ``ragas.metrics.collections`` metrics: ``await ascore(**kwargs) -> MetricResult``."""

    def __init__(self, value: float | None = 0.8, error: Exception | None = None) -> None:
        self.value = value
        self.error = error
        self.calls: list[dict[str, Any]] = []

    async def ascore(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        if self.error:
            raise self.error
        return SimpleNamespace(value=self.value)


class FakeDeepEvalMetric:
    def __init__(self, score: float | None = 0.7, error: Exception | None = None) -> None:
        self._score = score
        self.error = error
        self.score: float | None = None

    def measure(self, test_case: Any) -> float | None:
        if self.error:
            raise self.error
        self.score = self._score
        return self.score


@dataclass
class FakeObservation:
    name: str
    kwargs: dict[str, Any]
    updates: list[dict[str, Any]] = field(default_factory=list)
    trace_id: str = "lf-trace-1"
    id: str = "lf-obs-1"

    def update(self, **kwargs: Any) -> None:
        self.updates.append(kwargs)


class _Manager:
    def __init__(self, client: FakeLangfuseSDK, name: str, kwargs: dict[str, Any]) -> None:
        self.client = client
        self.observation = FakeObservation(name, kwargs)

    def __enter__(self) -> FakeObservation:
        self.client.observations.append(self.observation)
        return self.observation

    def __exit__(self, *exc: object) -> None:
        return None


class FakeLangfuseSDK:
    def __init__(self, fail: bool = False) -> None:
        self.fail = fail
        self.observations: list[FakeObservation] = []
        self.scores: list[dict[str, Any]] = []
        self.events: list[dict[str, Any]] = []
        self.flushed = 0

    def start_as_current_observation(self, *, name: str, **kwargs: Any) -> _Manager:
        if self.fail:
            raise RuntimeError("langfuse down")
        return _Manager(self, name, kwargs)

    def create_score(self, **kwargs: Any) -> None:
        if self.fail:
            raise RuntimeError("langfuse down")
        self.scores.append(kwargs)

    def create_event(self, **kwargs: Any) -> None:
        if self.fail:
            raise RuntimeError("langfuse down")
        self.events.append(kwargs)

    def flush(self) -> None:
        if self.fail:
            raise RuntimeError("langfuse down")
        self.flushed += 1
