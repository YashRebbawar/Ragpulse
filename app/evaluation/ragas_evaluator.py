"""RAGAS evaluator (primary framework) using the ``ragas.metrics.collections`` API.

Each metric is scored with ``await metric.ascore(...)``. Metric objects are
created from ``llm_factory``/``embedding_factory`` with an OpenAI client, or can
be injected (tests use fakes so no paid API call is required).
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from typing import Any

from app.config import Settings
from app.evaluation.base import EvaluationError, EvaluationInput, Evaluator, SampleEvaluation
from app.observability.logging import get_logger

logger = get_logger(__name__)

RAGAS_METRICS = (
    "faithfulness",
    "answer_relevancy",
    "context_precision",
    "context_recall",
    "answer_correctness",
)


def build_ragas_metrics(settings: Settings) -> dict[str, Any]:  # pragma: no cover - needs API key
    try:
        from openai import AsyncOpenAI
        from ragas.embeddings import embedding_factory
        from ragas.llms import llm_factory
        from ragas.metrics.collections import (
            AnswerCorrectness,
            AnswerRelevancy,
            ContextPrecision,
            ContextRecall,
            Faithfulness,
        )
    except ImportError as exc:
        raise EvaluationError("RAGAS is not installed. Install with: pip install '.[eval]'") from exc
    if not settings.openai_configured:
        raise EvaluationError("RAGAS evaluation requires OPENAI_API_KEY (evaluation LLM)")
    assert settings.openai_api_key is not None
    client = AsyncOpenAI(
        api_key=settings.openai_api_key.get_secret_value(),
        base_url=settings.openai_base_url,
        timeout=settings.llm_timeout_seconds,
        max_retries=settings.llm_max_retries,
    )
    llm = llm_factory(settings.eval_llm_model, client=client)
    embeddings = embedding_factory("openai", model=settings.eval_embedding_model, client=client)
    return {
        "faithfulness": Faithfulness(llm=llm),
        "answer_relevancy": AnswerRelevancy(llm=llm, embeddings=embeddings),
        "context_precision": ContextPrecision(llm=llm),
        "context_recall": ContextRecall(llm=llm),
        "answer_correctness": AnswerCorrectness(llm=llm, embeddings=embeddings),
    }


def _metric_kwargs(metric: str, item: EvaluationInput) -> dict[str, Any]:
    sample = item.sample
    contexts = item.contexts or [""]
    if metric == "faithfulness":
        return {"user_input": sample.question, "response": item.answer, "retrieved_contexts": contexts}
    if metric == "answer_relevancy":
        return {"user_input": sample.question, "response": item.answer}
    if metric == "context_precision":
        return {"user_input": sample.question, "reference": sample.reference, "retrieved_contexts": contexts}
    if metric == "context_recall":
        return {"user_input": sample.question, "retrieved_contexts": contexts, "reference": sample.reference}
    if metric == "answer_correctness":
        return {"user_input": sample.question, "response": item.answer, "reference": sample.reference}
    raise ValueError(metric)


class RagasEvaluator(Evaluator):
    name = "ragas"
    metrics = RAGAS_METRICS

    def __init__(
        self,
        settings: Settings,
        metric_factory: Callable[[Settings], dict[str, Any]] | None = None,
        concurrency: int | None = None,
    ) -> None:
        self.settings = settings
        self._factory = metric_factory or build_ragas_metrics
        self._concurrency = concurrency or settings.eval_concurrency
        try:
            import ragas

            self.version = f"ragas-{ragas.__version__}"
        except ImportError:
            self.version = "ragas-unavailable"

    async def _score(
        self, semaphore: asyncio.Semaphore, metric_obj: Any, metric: str, item: EvaluationInput
    ) -> tuple[str, str, float | None, str | None]:
        async with semaphore:
            try:
                result = await metric_obj.ascore(**_metric_kwargs(metric, item))
                value = getattr(result, "value", result)
                if value is None:
                    return item.sample.id, metric, None, "metric returned no value"
                value = float(value)
                if value != value:  # NaN
                    return item.sample.id, metric, None, "metric returned NaN"
                return item.sample.id, metric, value, None
            except Exception as exc:
                return item.sample.id, metric, None, f"{type(exc).__name__}: {str(exc)[:300]}"

    async def _evaluate(self, inputs: list[EvaluationInput]) -> list[SampleEvaluation]:
        try:
            metric_objs = self._factory(self.settings)
        except EvaluationError:
            raise
        except Exception as exc:
            raise EvaluationError(f"Could not initialise RAGAS metrics: {exc}") from exc
        semaphore = asyncio.Semaphore(self._concurrency)
        results = {i.sample.id: SampleEvaluation(sample_id=i.sample.id) for i in inputs}
        tasks = []
        for item in inputs:
            for metric in self.metrics:
                if metric in ("context_precision", "context_recall") and not self.context_metric_applicable(
                    item.sample
                ):
                    results[item.sample.id].not_applicable.append(metric)
                    continue
                tasks.append(self._score(semaphore, metric_objs[metric], metric, item))
        for sample_id, metric, value, error in await asyncio.gather(*tasks):
            results[sample_id].scores[metric] = value
            if error:
                results[sample_id].errors[metric] = error
        out = list(results.values())
        attempted = sum(len(r.scores) for r in out)
        failed = sum(len(r.errors) for r in out)
        if attempted and failed == attempted:
            first = next(iter(e for r in out for e in r.errors.values()), "unknown")
            raise EvaluationError(f"All RAGAS metric evaluations failed (first error: {first})")
        return out

    def evaluate(self, inputs: list[EvaluationInput]) -> list[SampleEvaluation]:
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(self._evaluate(inputs))
        # Called from inside an event loop (e.g. FastMCP / FastAPI): run in a worker thread.
        import concurrent.futures

        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            return pool.submit(asyncio.run, self._evaluate(inputs)).result()
