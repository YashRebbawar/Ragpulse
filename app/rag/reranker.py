"""Rerankers: re-order retrieval candidates by query relevance."""

from __future__ import annotations

import math
from abc import ABC, abstractmethod

from app.config import RerankerName, Settings
from app.rag.text import content_tokens
from app.vectorstore.qdrant_store import ScoredChunk


class Reranker(ABC):
    name: str

    @abstractmethod
    def rerank(self, query: str, chunks: list[ScoredChunk]) -> list[ScoredChunk]: ...


class NoopReranker(Reranker):
    name = "none"

    def rerank(self, query: str, chunks: list[ScoredChunk]) -> list[ScoredChunk]:
        for c in chunks:
            c.rerank_score = c.score
        return chunks


class LexicalReranker(Reranker):
    """Blend of first-stage rank, dense similarity and query-term/bigram coverage.

    Dependency-free, deterministic and fast; a reasonable default when no
    cross-encoder model is available.
    """

    name = "lexical"

    def __init__(self, rank_weight: float = 0.3, dense_weight: float = 0.3, lexical_weight: float = 0.4) -> None:
        self.rank_weight = rank_weight
        self.dense_weight = dense_weight
        self.lexical_weight = lexical_weight

    def rerank(self, query: str, chunks: list[ScoredChunk]) -> list[ScoredChunk]:
        q_tokens = content_tokens(query)
        q_set = set(q_tokens)
        q_bigrams = set(zip(q_tokens, q_tokens[1:], strict=False))
        for rank, chunk in enumerate(chunks):
            c_tokens = content_tokens(chunk.text)
            c_set = set(c_tokens)
            term_cov = len(q_set & c_set) / len(q_set) if q_set else 0.0
            c_bigrams = set(zip(c_tokens, c_tokens[1:], strict=False))
            bigram_cov = len(q_bigrams & c_bigrams) / len(q_bigrams) if q_bigrams else 0.0
            lexical = 0.75 * term_cov + 0.25 * bigram_cov
            rank_score = 1.0 / (1.0 + math.log1p(rank))
            dense = max(0.0, chunk.dense_score or 0.0)
            chunk.rerank_score = (
                self.rank_weight * rank_score + self.dense_weight * dense + self.lexical_weight * lexical
            )
        return sorted(chunks, key=lambda c: c.rerank_score or 0.0, reverse=True)


class CrossEncoderReranker(Reranker):  # pragma: no cover - requires model download
    name = "cross-encoder"

    def __init__(self, model: str) -> None:
        try:
            from sentence_transformers import CrossEncoder
        except ImportError as exc:
            raise RuntimeError("Cross-encoder reranking requires: pip install '.[ml]'") from exc
        self._model = CrossEncoder(model)

    def rerank(self, query: str, chunks: list[ScoredChunk]) -> list[ScoredChunk]:
        if not chunks:
            return chunks
        scores = self._model.predict([(query, c.text) for c in chunks])
        for chunk, score in zip(chunks, scores, strict=True):
            chunk.rerank_score = float(1.0 / (1.0 + math.exp(-float(score))))
        return sorted(chunks, key=lambda c: c.rerank_score or 0.0, reverse=True)


def create_reranker(settings: Settings) -> Reranker:
    if settings.reranker == RerankerName.NONE:
        return NoopReranker()
    if settings.reranker == RerankerName.LEXICAL:
        return LexicalReranker()
    if settings.reranker == RerankerName.CROSS_ENCODER:
        return CrossEncoderReranker(settings.cross_encoder_model)
    raise ValueError(f"Unknown reranker: {settings.reranker}")
