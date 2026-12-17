"""Offline, deterministic evaluator (no LLM calls).

Implements reference-based approximations of the five RAG metrics so that the
regression gate can run in ordinary CI without paid API calls. These are *not*
RAGAS scores: runs record ``evaluator=offline`` and the comparison engine flags
any comparison between different evaluators as non-equivalent.

Method (all scores in [0, 1]):
* faithfulness — share of answer sentences whose content tokens are >= 60 %
  covered by the retrieved contexts (a refusal makes no claims -> 1.0).
* answer_relevancy — 0.5 * question-token coverage of the answer + 0.5 * cosine
  similarity of question/answer embeddings; refusals score 1.0 only when the
  reference is also a refusal.
* context_precision — rank-weighted average precision of retrieved contexts,
  a context being relevant if it covers >= 50 % of a reference context or
  >= 30 % of the reference answer.
* context_recall — share of reference contexts (or reference sentences) whose
  content tokens are >= 60 % covered by the retrieved contexts.
* answer_correctness — 0.75 * token-F1(answer, reference) + 0.25 * embedding
  similarity (mirrors RAGAS' factuality/similarity weighting); abstention
  questions score 1.0 for a refusal and 0.0 otherwise.
"""

from __future__ import annotations

import re

import numpy as np

from app.evaluation.base import EvalSample, EvaluationInput, Evaluator, SampleEvaluation
from app.rag.chunking import split_sentences
from app.rag.embeddings import EmbeddingProvider, HashingEmbedder
from app.rag.generator import is_refusal
from app.rag.text import content_tokens, coverage, token_f1

_CITATION = re.compile(r"\s*\[\d{1,2}\]")


def _strip_citations(text: str) -> str:
    return _CITATION.sub("", text).strip()


class OfflineEvaluator(Evaluator):
    name = "offline"
    version = "offline-heuristic-v1"
    metrics = (
        "faithfulness",
        "answer_relevancy",
        "context_precision",
        "context_recall",
        "answer_correctness",
    )

    def __init__(self, embedder: EmbeddingProvider | None = None) -> None:
        self.embedder = embedder or HashingEmbedder(384)

    def _similarity(self, a: str, b: str) -> float:
        va, vb = self.embedder.embed_documents([a, b])
        x, y = np.asarray(va), np.asarray(vb)
        denom = float(np.linalg.norm(x) * np.linalg.norm(y))
        return max(0.0, float(x @ y) / denom) if denom else 0.0

    def _context_relevant(self, context: str, sample: EvalSample) -> bool:
        if any(coverage(ref, context) >= 0.5 for ref in sample.reference_contexts):
            return True
        return coverage(sample.reference, context) >= 0.3

    def faithfulness(self, answer: str, contexts: list[str]) -> float:
        if is_refusal(answer):
            return 1.0
        sentences = [s for s in split_sentences(_strip_citations(answer)) if content_tokens(s)]
        if not sentences:
            return 0.0
        joined = " ".join(contexts)
        supported = sum(1 for s in sentences if coverage(s, joined) >= 0.6)
        return supported / len(sentences)

    def answer_relevancy(self, question: str, answer: str, sample: EvalSample) -> float:
        if is_refusal(answer):
            return 1.0 if not sample.answerable else 0.0
        clean = _strip_citations(answer)
        return 0.5 * coverage(question, clean) + 0.5 * self._similarity(question, clean)

    def context_precision(self, contexts: list[str], sample: EvalSample) -> float:
        relevant_flags = [self._context_relevant(c, sample) for c in contexts]
        if not any(relevant_flags):
            return 0.0
        hits = 0
        acc = 0.0
        for k, rel in enumerate(relevant_flags, start=1):
            if rel:
                hits += 1
                acc += hits / k
        return acc / hits

    def context_recall(self, contexts: list[str], sample: EvalSample) -> float:
        joined = " ".join(contexts)
        targets = sample.reference_contexts or split_sentences(sample.reference)
        targets = [t for t in targets if content_tokens(t)]
        if not targets:
            return 0.0
        return sum(1 for t in targets if coverage(t, joined) >= 0.6) / len(targets)

    def answer_correctness(self, answer: str, sample: EvalSample) -> float:
        refusal = is_refusal(answer)
        if not sample.answerable:
            return 1.0 if refusal else 0.0
        if refusal:
            return 0.0
        clean = _strip_citations(answer)
        return 0.75 * token_f1(clean, sample.reference) + 0.25 * self._similarity(clean, sample.reference)

    def evaluate(self, inputs: list[EvaluationInput]) -> list[SampleEvaluation]:
        results = []
        for item in inputs:
            sample = item.sample
            result = SampleEvaluation(sample_id=sample.id)
            metric_fns = {
                "faithfulness": lambda i=item: self.faithfulness(i.answer, i.contexts),
                "answer_relevancy": lambda i=item: self.answer_relevancy(i.sample.question, i.answer, i.sample),
                "answer_correctness": lambda i=item: self.answer_correctness(i.answer, i.sample),
            }
            if self.context_metric_applicable(sample):
                metric_fns["context_precision"] = lambda i=item: self.context_precision(i.contexts, i.sample)
                metric_fns["context_recall"] = lambda i=item: self.context_recall(i.contexts, i.sample)
            else:
                result.not_applicable = ["context_precision", "context_recall"]
            for metric, fn in metric_fns.items():
                try:
                    result.scores[metric] = round(float(fn()), 6)
                except Exception as exc:  # isolate per-metric failures
                    result.scores[metric] = None
                    result.errors[metric] = f"{type(exc).__name__}: {exc}"
            results.append(result)
        return results
