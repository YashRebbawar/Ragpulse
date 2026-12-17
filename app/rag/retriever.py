"""Retrieval engine: dense / sparse / hybrid search, reranking, dedup and relevance filtering."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

from app.config import Settings
from app.observability.tracing import set_attributes, span
from app.rag.embeddings import EmbeddingProvider, sparse_vector
from app.rag.reranker import Reranker
from app.rag.text import content_tokens
from app.vectorstore.qdrant_store import QdrantVectorStore, ScoredChunk, build_filter


@dataclass(slots=True)
class RetrievalResult:
    query: str
    chunks: list[ScoredChunk]
    strategy: str
    candidates_considered: int
    duration_ms: float
    filtered_out: int = 0
    details: dict[str, Any] = field(default_factory=dict)


def relevance(query: str, chunk: ScoredChunk) -> float:
    """Query-chunk relevance in [0, 1] used for filtering and evidence gating."""
    q = set(content_tokens(query))
    coverage = len(q & set(content_tokens(chunk.text))) / len(q) if q else 0.0
    dense = max(0.0, min(1.0, chunk.dense_score or 0.0))
    return max(coverage, dense)


def _near_duplicate(a: str, b: str, threshold: float = 0.85) -> bool:
    ta, tb = set(content_tokens(a)), set(content_tokens(b))
    if not ta or not tb:
        return a.strip() == b.strip()
    return len(ta & tb) / len(ta | tb) >= threshold


class Retriever:
    def __init__(
        self, settings: Settings, embedder: EmbeddingProvider, store: QdrantVectorStore, reranker: Reranker
    ) -> None:
        self.settings = settings
        self.embedder = embedder
        self.store = store
        self.reranker = reranker

    def retrieve(
        self,
        query: str,
        top_k: int | None = None,
        score_threshold: float | None = None,
        metadata_filter: dict[str, Any] | None = None,
        strategy: str | None = None,
    ) -> RetrievalResult:
        start = time.perf_counter()
        top_k = top_k or self.settings.top_k
        strategy = strategy or str(self.settings.retrieval_strategy)
        threshold = score_threshold if score_threshold is not None else self.settings.similarity_threshold
        with span("rag.retrieval", {"retrieval.strategy": strategy, "retrieval.top_k": top_k}) as current:
            query_filter = build_filter(metadata_filter)
            with span("embedding.query", {"embedding.model": self.embedder.model}):
                dense_vector = self.embedder.embed_query(query) if strategy != "sparse" else None
            sparse = sparse_vector(query) if strategy != "dense" else None
            limit = top_k * self.settings.candidate_multiplier
            candidates = self.store.query(
                strategy,
                dense_vector,
                sparse,
                limit=limit,
                query_filter=query_filter,
                score_threshold=threshold if threshold > 0 else None,
            )
            considered = len(candidates)

            # explicit threshold on dense similarity (applies to every strategy)
            if threshold > 0:
                candidates = [c for c in candidates if c.dense_score is None or c.dense_score >= threshold]

            with span("rag.rerank", {"reranker": self.reranker.name, "candidates": len(candidates)}):
                ranked = self.reranker.rerank(query, candidates)

            deduped: list[ScoredChunk] = []
            for chunk in ranked:
                if any(_near_duplicate(chunk.text, kept.text) for kept in deduped):
                    continue
                deduped.append(chunk)

            relevant = [c for c in deduped if relevance(query, c) >= self.settings.min_relevance_score]
            final = relevant[:top_k]
            duration_ms = round((time.perf_counter() - start) * 1000, 3)
            set_attributes(
                current,
                {
                    "retrieval.candidates": considered,
                    "retrieval.result_count": len(final),
                    "retrieval.duration_ms": duration_ms,
                },
            )
            return RetrievalResult(
                query=query,
                chunks=final,
                strategy=strategy,
                candidates_considered=considered,
                duration_ms=duration_ms,
                filtered_out=len(deduped) - len(relevant),
                details={"deduplicated": len(ranked) - len(deduped), "reranker": self.reranker.name},
            )
