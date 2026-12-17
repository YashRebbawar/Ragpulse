"""Optional DeepEval adapter implementing the common evaluator interface.

Metric mapping (DeepEval -> platform name):
  FaithfulnessMetric -> faithfulness
  AnswerRelevancyMetric -> answer_relevancy
  ContextualPrecisionMetric -> context_precision
  ContextualRecallMetric -> context_recall
  ContextualRelevancyMetric -> contextual_relevancy (reported, not gated)
  GEval(correctness) -> answer_correctness
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from app.config import Settings
from app.evaluation.base import EvaluationError, EvaluationInput, Evaluator, SampleEvaluation

DEEPEVAL_METRICS = (
    "faithfulness",
    "answer_relevancy",
    "contextual_relevancy",
    "context_precision",
    "context_recall",
    "answer_correctness",
)
_CONTEXT_METRICS = {"context_precision", "context_recall", "contextual_relevancy"}


def build_deepeval_metrics(settings: Settings) -> dict[str, Callable[[], Any]]:  # pragma: no cover
    try:
        from deepeval.metrics import (
            AnswerRelevancyMetric,
            ContextualPrecisionMetric,
            ContextualRecallMetric,
            ContextualRelevancyMetric,
            FaithfulnessMetric,
            GEval,
        )

        try:
            from deepeval.test_case import SingleTurnParams as LLMTestCaseParams
        except ImportError:
            from deepeval.test_case import LLMTestCaseParams
    except ImportError as exc:
        raise EvaluationError("DeepEval is not installed. Install with: pip install '.[eval]'") from exc
    if not settings.openai_configured:
        raise EvaluationError("DeepEval evaluation requires OPENAI_API_KEY")
    model = settings.eval_llm_model
    common = {"model": model, "include_reason": False, "async_mode": False}
    return {
        "faithfulness": lambda: FaithfulnessMetric(**common),
        "answer_relevancy": lambda: AnswerRelevancyMetric(**common),
        "contextual_relevancy": lambda: ContextualRelevancyMetric(**common),
        "context_precision": lambda: ContextualPrecisionMetric(**common),
        "context_recall": lambda: ContextualRecallMetric(**common),
        "answer_correctness": lambda: GEval(
            name="Correctness",
            criteria="Determine whether the actual output is factually consistent with the expected output.",
            evaluation_params=[LLMTestCaseParams.ACTUAL_OUTPUT, LLMTestCaseParams.EXPECTED_OUTPUT],
            model=model,
            async_mode=False,
        ),
    }


def _default_test_case_factory(item: EvaluationInput) -> Any:  # pragma: no cover - needs deepeval
    from deepeval.test_case import LLMTestCase

    return LLMTestCase(
        input=item.sample.question,
        actual_output=item.answer,
        expected_output=item.sample.reference,
        retrieval_context=item.contexts or [""],
    )


class DeepEvalEvaluator(Evaluator):
    name = "deepeval"
    metrics = DEEPEVAL_METRICS

    def __init__(
        self,
        settings: Settings,
        metric_factory: Callable[[Settings], dict[str, Callable[[], Any]]] | None = None,
        test_case_factory: Callable[[EvaluationInput], Any] | None = None,
    ) -> None:
        self.settings = settings
        self._factory = metric_factory or build_deepeval_metrics
        self._test_case_factory = test_case_factory or _default_test_case_factory
        try:
            import deepeval

            self.version = f"deepeval-{getattr(deepeval, '__version__', 'unknown')}"
        except ImportError:
            self.version = "deepeval-unavailable"

    def evaluate(self, inputs: list[EvaluationInput]) -> list[SampleEvaluation]:
        try:
            factories = self._factory(self.settings)
        except EvaluationError:
            raise
        except Exception as exc:
            raise EvaluationError(f"Could not initialise DeepEval metrics: {exc}") from exc
        out: list[SampleEvaluation] = []
        attempted = failed = 0
        for item in inputs:
            result = SampleEvaluation(sample_id=item.sample.id)
            test_case = self._test_case_factory(item)
            for metric in self.metrics:
                if metric in _CONTEXT_METRICS and not self.context_metric_applicable(item.sample):
                    result.not_applicable.append(metric)
                    continue
                attempted += 1
                try:
                    metric_obj = factories[metric]()
                    metric_obj.measure(test_case)
                    score = metric_obj.score
                    result.scores[metric] = float(score) if score is not None else None
                    if score is None:
                        result.errors[metric] = "metric returned no score"
                        failed += 1
                except Exception as exc:
                    failed += 1
                    result.scores[metric] = None
                    result.errors[metric] = f"{type(exc).__name__}: {str(exc)[:300]}"
            out.append(result)
        if attempted and failed == attempted:
            raise EvaluationError("All DeepEval metric evaluations failed")
        return out
