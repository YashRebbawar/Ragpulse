"""Common evaluator interface shared by RAGAS, DeepEval and the offline evaluator."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

from app.rag.prompts import INSUFFICIENT_EVIDENCE_MESSAGE


class EvaluationError(RuntimeError):
    """The evaluation itself could not be executed (distinct from low scores)."""


@dataclass(slots=True)
class EvalSample:
    id: str
    question: str
    reference: str
    reference_contexts: list[str] = field(default_factory=list)
    category: str = "factual"
    source_documents: list[str] = field(default_factory=list)

    @property
    def answerable(self) -> bool:
        return self.reference.strip() != INSUFFICIENT_EVIDENCE_MESSAGE


@dataclass(slots=True)
class EvaluationInput:
    sample: EvalSample
    answer: str
    contexts: list[str]


@dataclass(slots=True)
class SampleEvaluation:
    sample_id: str
    scores: dict[str, float | None] = field(default_factory=dict)
    not_applicable: list[str] = field(default_factory=list)
    errors: dict[str, str] = field(default_factory=dict)


class Evaluator(ABC):
    name: str
    version: str
    metrics: tuple[str, ...]

    @abstractmethod
    def evaluate(self, inputs: list[EvaluationInput]) -> list[SampleEvaluation]:
        """Score every input. Per-metric failures are reported in ``errors``;
        raise :class:`EvaluationError` only if the evaluation cannot run at all."""

    @staticmethod
    def context_metric_applicable(sample: EvalSample) -> bool:
        # Context precision/recall are undefined when the knowledge base intentionally
        # holds no answer (reference is the insufficient-evidence message).
        return sample.answerable
