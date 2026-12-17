"""End-to-end RAG pipeline: retrieval -> context assembly -> generation -> citations."""

from __future__ import annotations

import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from app.config import Settings
from app.observability.langfuse_client import LangfuseClient
from app.observability.logging import get_logger
from app.observability.tracing import current_trace_id, set_attributes, span
from app.rag.generator import GenerationResult, Generator
from app.rag.prompts import INSUFFICIENT_EVIDENCE_MESSAGE, PromptSource, detect_injection
from app.rag.retriever import RetrievalResult, Retriever
from app.vectorstore.qdrant_store import ScoredChunk

logger = get_logger(__name__)


@dataclass(slots=True)
class Citation:
    number: int
    chunk_id: str
    document_id: str
    filename: str
    page_number: int | None
    source: str
    score: float


@dataclass(slots=True)
class RAGAnswer:
    request_id: str
    question: str
    answer: str
    insufficient_evidence: bool
    citations: list[Citation]
    contexts: list[ScoredChunk]
    retrieval: RetrievalResult
    generation: GenerationResult | None
    total_latency_ms: float
    trace_id: str | None
    flagged_sources: list[int] = field(default_factory=list)
    langfuse_trace_id: str | None = None

    @property
    def retrieval_latency_ms(self) -> float:
        return self.retrieval.duration_ms

    @property
    def generation_latency_ms(self) -> float:
        return self.generation.duration_ms if self.generation else 0.0


QueryRecorder = Callable[[RAGAnswer, str], None]


def assemble_context(chunks: list[ScoredChunk], max_chars: int) -> list[PromptSource]:
    """Number sources in rank order, respecting a total character budget."""
    sources: list[PromptSource] = []
    used = 0
    for chunk in chunks:
        remaining = max_chars - used
        if remaining <= 100:
            break
        text = chunk.text if len(chunk.text) <= remaining else chunk.text[:remaining].rsplit(" ", 1)[0] + " …"
        sources.append(
            PromptSource(
                number=len(sources) + 1,
                filename=chunk.filename,
                page_number=chunk.page_number,
                text=text,
                suspicious=detect_injection(chunk.text),
            )
        )
        used += len(text)
    return sources


class RAGPipeline:
    def __init__(
        self,
        settings: Settings,
        retriever: Retriever,
        generator: Generator,
        langfuse: LangfuseClient | None = None,
        recorder: QueryRecorder | None = None,
    ) -> None:
        self.settings = settings
        self.retriever = retriever
        self.generator = generator
        self.langfuse = langfuse
        self.recorder = recorder

    def search(
        self,
        query: str,
        top_k: int | None = None,
        score_threshold: float | None = None,
        metadata_filter: dict[str, Any] | None = None,
    ) -> RetrievalResult:
        return self.retriever.retrieve(query, top_k, score_threshold, metadata_filter)

    def ask(
        self,
        question: str,
        top_k: int | None = None,
        metadata_filter: dict[str, Any] | None = None,
        channel: str = "api",
    ) -> RAGAnswer:
        request_id = uuid.uuid4().hex
        start = time.perf_counter()
        lf = self.langfuse
        with (
            span("rag.request", {"request.id": request_id, "rag.channel": channel}) as root,
            (
                lf.observation(
                    "rag-request",
                    as_type="chain",
                    input={"question": question},
                    metadata={"request_id": request_id},
                )
                if lf
                else _null()
            ) as lf_root,
        ):
            try:
                with lf.observation("retrieval", as_type="retriever") if lf else _null() as lf_ret:
                    retrieval = self.retriever.retrieve(question, top_k, None, metadata_filter)
                    if lf_ret:
                        lf_ret.update(
                            output={"chunk_ids": [c.chunk_id for c in retrieval.chunks]},
                            metadata={"duration_ms": retrieval.duration_ms, "strategy": retrieval.strategy},
                        )
                with span("rag.context_assembly") as ctx_span:
                    sources = assemble_context(retrieval.chunks, self.settings.max_context_chars)
                    flagged = [s.number for s in sources if s.suspicious]
                    set_attributes(ctx_span, {"context.sources": len(sources), "context.flagged": len(flagged)})
                if flagged:
                    logger.warning("possible prompt injection in retrieved sources", extra={"sources": flagged})

                generation: GenerationResult | None = None
                if not sources:
                    answer_text, insufficient, cited = INSUFFICIENT_EVIDENCE_MESSAGE, True, []
                else:
                    with (
                        span(
                            "llm.generation",
                            {"llm.model": self.generator.model, "llm.provider": self.generator.provider},
                        ) as gen_span,
                        (
                            lf.observation(
                                "generation",
                                as_type="generation",
                                model=self.generator.model,
                                version=self.settings.prompt_version,
                                input={"question": question, "sources": len(sources)},
                            )
                            if lf
                            else _null()
                        ) as lf_gen,
                    ):
                        generation = self.generator.generate(question, sources)
                        set_attributes(
                            gen_span,
                            {
                                "llm.prompt_tokens": generation.prompt_tokens,
                                "llm.completion_tokens": generation.completion_tokens,
                                "llm.insufficient_evidence": generation.insufficient_evidence,
                            },
                        )
                        if lf_gen:
                            lf_gen.update(
                                output=generation.answer,
                                usage_details={
                                    "input": generation.prompt_tokens,
                                    "output": generation.completion_tokens,
                                },
                            )
                    answer_text = generation.answer
                    insufficient = generation.insufficient_evidence
                    cited = generation.cited_sources

                chunk_by_number = {i + 1: c for i, c in enumerate(retrieval.chunks[: len(sources)])}
                citations = [
                    Citation(
                        number=n,
                        chunk_id=chunk_by_number[n].chunk_id,
                        document_id=chunk_by_number[n].document_id,
                        filename=chunk_by_number[n].filename,
                        page_number=chunk_by_number[n].page_number,
                        source=chunk_by_number[n].source,
                        score=round(chunk_by_number[n].rerank_score or chunk_by_number[n].score, 4),
                    )
                    for n in cited
                    if n in chunk_by_number
                ]
                total_ms = round((time.perf_counter() - start) * 1000, 3)
                set_attributes(
                    root,
                    {
                        "rag.insufficient_evidence": insufficient,
                        "rag.citations": len(citations),
                        "rag.total_latency_ms": total_ms,
                    },
                )
                result = RAGAnswer(
                    request_id=request_id,
                    question=question,
                    answer=answer_text,
                    insufficient_evidence=insufficient,
                    citations=citations,
                    contexts=retrieval.chunks[: len(sources)],
                    retrieval=retrieval,
                    generation=generation,
                    total_latency_ms=total_ms,
                    trace_id=current_trace_id(),
                    flagged_sources=flagged,
                    langfuse_trace_id=lf_root.trace_id if lf_root else None,
                )
                if lf_root:
                    lf_root.update(output={"answer": answer_text, "insufficient_evidence": insufficient})
            except Exception as exc:
                logger.exception("rag request failed", extra={"request_id": request_id})
                self._record_failure(question, exc, channel)
                raise
        if self.recorder:
            try:
                self.recorder(result, channel)
            except Exception as exc:
                logger.warning("query recording failed", extra={"error": str(exc)})
        return result

    def _record_failure(self, question: str, exc: Exception, channel: str) -> None:
        if not self.recorder:
            return
        recorder_failure = getattr(self.recorder, "record_failure", None)
        if recorder_failure is not None:
            try:
                recorder_failure(question, exc, channel)
            except Exception as rec_exc:
                logger.warning("failure recording failed", extra={"error": str(rec_exc)})


class _null:
    """Context manager yielding None (used when Langfuse is not configured)."""

    def __enter__(self) -> None:
        return None

    def __exit__(self, *exc: object) -> None:
        return None
