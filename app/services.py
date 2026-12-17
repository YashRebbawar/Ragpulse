"""Service container (dependency injection root).

Builds and caches every component from :class:`Settings`. Tests and experiments
inject replacements (in-memory database, in-memory Qdrant, fake LLMs) through the
constructor, and :meth:`Container.with_overrides` derives a container for an
alternative RAG configuration that shares the database, Qdrant client and
observability clients.
"""

from __future__ import annotations

import threading
from functools import cached_property
from typing import Any

from qdrant_client import QdrantClient
from sqlalchemy import func, select

from app.config import Settings, get_settings
from app.database.models import Document, QueryLog
from app.database.session import Database
from app.observability.langfuse_client import LangfuseClient
from app.observability.logging import configure_logging, get_logger
from app.observability.telemetry import DatabaseSpanExporter, TelemetryRepository
from app.observability.tracing import setup_tracing
from app.rag.embeddings import EmbeddingProvider, create_embedder
from app.rag.generator import Generator, create_generator
from app.rag.ingestion import IngestionService
from app.rag.pipeline import RAGAnswer, RAGPipeline
from app.rag.reranker import Reranker, create_reranker
from app.rag.retriever import Retriever
from app.regression.fingerprint import fingerprint_config
from app.vectorstore.qdrant_store import QdrantVectorStore, collection_name_for, create_qdrant_client

logger = get_logger(__name__)


class QueryRecorder:
    """Persists RAG requests (without document contents) for the dashboard."""

    def __init__(self, database: Database) -> None:
        self.database = database

    def __call__(self, result: RAGAnswer, channel: str) -> None:
        gen = result.generation
        with self.database.session() as session:
            session.add(
                QueryLog(
                    question=result.question[:2000],
                    answer=result.answer[:4000],
                    insufficient_evidence=result.insufficient_evidence,
                    sources=[
                        {
                            "number": c.number,
                            "filename": c.filename,
                            "chunk_id": c.chunk_id,
                            "page_number": c.page_number,
                            "score": c.score,
                        }
                        for c in result.citations
                    ],
                    retrieved_count=len(result.contexts),
                    retrieval_latency_ms=result.retrieval_latency_ms,
                    generation_latency_ms=result.generation_latency_ms,
                    total_latency_ms=result.total_latency_ms,
                    model=gen.model if gen else None,
                    prompt_tokens=gen.prompt_tokens if gen else 0,
                    completion_tokens=gen.completion_tokens if gen else 0,
                    trace_id=result.trace_id,
                    channel=channel,
                )
            )

    def record_failure(self, question: str, exc: Exception, channel: str) -> None:
        with self.database.session() as session:
            session.add(QueryLog(question=question[:2000], channel=channel, error=type(exc).__name__))


class Container:
    def __init__(
        self,
        settings: Settings | None = None,
        *,
        database: Database | None = None,
        qdrant_client: QdrantClient | None = None,
        embedder: EmbeddingProvider | None = None,
        generator: Generator | None = None,
        reranker: Reranker | None = None,
        langfuse: LangfuseClient | None = None,
        setup_observability: bool = True,
    ) -> None:
        self.settings = settings or get_settings()
        self._database = database
        self._qdrant_client = qdrant_client
        self._embedder = embedder
        self._generator = generator
        self._reranker = reranker
        self._langfuse = langfuse
        self._index_lock = threading.Lock()
        self._corpus_checked = False
        # resources created here (not injected) are closed by close()
        self._owns_database = database is None
        self._owns_qdrant = qdrant_client is None
        if setup_observability:
            configure_logging(self.settings.log_level)
            exporters = [DatabaseSpanExporter(self.database)] if self.settings.persist_spans else []
            if self.settings.otel_enabled:
                setup_tracing(
                    self.settings.otel_service_name,
                    self.settings.otel_exporter_otlp_endpoint,
                    self.settings.otel_console_export,
                    exporters,
                    self.settings.environment,
                )

    # ------------------------------------------------------------------ infrastructure
    @property
    def database(self) -> Database:
        if self._database is None:
            self._database = Database(self.settings.resolved_database_url)
            self._database.init()
        return self._database

    @property
    def qdrant_client(self) -> QdrantClient:
        if self._qdrant_client is None:
            self._qdrant_client = create_qdrant_client(self.settings)
        return self._qdrant_client

    @property
    def langfuse(self) -> LangfuseClient:
        if self._langfuse is None:
            self._langfuse = LangfuseClient(self.settings)
        return self._langfuse

    # ------------------------------------------------------------------ RAG components
    @property
    def embedder(self) -> EmbeddingProvider:
        if self._embedder is None:
            self._embedder = create_embedder(self.settings)
        return self._embedder

    @property
    def generator(self) -> Generator:
        if self._generator is None:
            self._generator = create_generator(self.settings)
        return self._generator

    @property
    def reranker(self) -> Reranker:
        if self._reranker is None:
            self._reranker = create_reranker(self.settings)
        return self._reranker

    @cached_property
    def config_fingerprint(self) -> str:
        return fingerprint_config(self.settings.rag_config(), "n/a")

    @cached_property
    def store(self) -> QdrantVectorStore:
        name = collection_name_for(self.settings, self.embedder.identifier)
        return QdrantVectorStore(self.qdrant_client, name, self.embedder.dimensions)

    @cached_property
    def ingestion(self) -> IngestionService:
        return IngestionService(self.settings, self.database, self.embedder, self.store, self.config_fingerprint)

    @cached_property
    def retriever(self) -> Retriever:
        return Retriever(self.settings, self.embedder, self.store, self.reranker)

    @cached_property
    def pipeline(self) -> RAGPipeline:
        return RAGPipeline(self.settings, self.retriever, self.generator, self.langfuse, QueryRecorder(self.database))

    @cached_property
    def telemetry(self) -> TelemetryRepository:
        return TelemetryRepository(self.database)

    def close(self) -> None:
        """Release database connections and the Qdrant client owned by this container."""
        if self._owns_database and self._database is not None:
            self._database.dispose()
        if self._owns_qdrant and self._qdrant_client is not None:
            self._qdrant_client.close()
        self.langfuse.flush()

    # ------------------------------------------------------------------ derived containers
    def with_overrides(self, overrides: dict[str, Any] | None) -> Container:
        if not overrides:
            return self
        settings = self.settings.with_overrides(overrides)
        same_embedder = (
            settings.embedding_provider == self.settings.embedding_provider
            and settings.embedding_model == self.settings.embedding_model
            and settings.embedding_dimensions == self.settings.embedding_dimensions
        )
        same_generator = (
            settings.llm_provider == self.settings.llm_provider
            and settings.llm_model == self.settings.llm_model
            and settings.llm_temperature == self.settings.llm_temperature
            and settings.prompt_version == self.settings.prompt_version
        )
        return Container(
            settings,
            database=self.database,
            qdrant_client=self.qdrant_client,
            embedder=self._embedder if same_embedder else None,
            generator=self._generator if same_generator else None,
            reranker=self._reranker if settings.reranker == self.settings.reranker else None,
            langfuse=self.langfuse,
            setup_observability=False,
        )

    def ensure_corpus_indexed(self) -> None:
        """Index the bundled documents directory into this configuration's collection (idempotent)."""
        with self._index_lock:
            if self._corpus_checked:
                return
            results = self.ingestion.ingest_directory()
            failed = [r for r in results if r.status in ("failed", "rejected")]
            if failed:
                logger.warning(
                    "some corpus documents failed to index",
                    extra={"documents": [f"{r.filename}: {r.message}" for r in failed]},
                )
            self._corpus_checked = True

    # ------------------------------------------------------------------ catalog queries
    def document_stats(self) -> dict[str, int]:
        with self.database.session() as session:
            docs = session.scalar(
                select(func.count(Document.id)).where(
                    Document.collection_name == self.store.collection_name, Document.status == "indexed"
                )
            )
            chunks = session.scalar(
                select(func.sum(Document.chunk_count)).where(
                    Document.collection_name == self.store.collection_name, Document.status == "indexed"
                )
            )
        return {"documents": int(docs or 0), "chunks": int(chunks or 0)}


_default: Container | None = None
_default_lock = threading.Lock()


def get_container() -> Container:
    global _default
    with _default_lock:
        if _default is None:
            _default = Container()
        return _default


def set_container(container: Container | None) -> None:
    global _default
    with _default_lock:
        _default = container
