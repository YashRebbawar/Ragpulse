"""Document ingestion pipeline.

validate -> extract -> clean -> metadata -> chunk -> embed -> index -> track status

Duplicate detection is content-hash based per collection. Re-ingesting a changed
file with the same source path replaces its previous vectors.
"""

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from sqlalchemy import select

from app.config import Settings
from app.database.models import Document, IngestionRecord
from app.database.session import Database
from app.observability.logging import get_logger
from app.observability.tracing import set_attributes, span
from app.rag.chunking import chunk_document
from app.rag.documents import (
    DocumentExtractionError,
    DocumentValidationError,
    load_document,
    resolve_safe_path,
)
from app.rag.embeddings import EmbeddingProvider, sparse_vector
from app.vectorstore.qdrant_store import QdrantVectorStore

logger = get_logger(__name__)


@dataclass(slots=True)
class IngestionResult:
    status: str  # indexed | duplicate | failed | rejected
    filename: str
    document_id: str | None = None
    chunks_created: int = 0
    duration_ms: float = 0.0
    message: str = ""
    details: dict[str, Any] = field(default_factory=dict)


def document_id_for(content_hash: str, collection_name: str) -> str:
    return "DOC-" + hashlib.sha256(f"{content_hash}:{collection_name}".encode()).hexdigest()[:16]


class IngestionService:
    def __init__(
        self,
        settings: Settings,
        database: Database,
        embedder: EmbeddingProvider,
        store: QdrantVectorStore,
        config_fingerprint: str | None = None,
    ) -> None:
        self.settings = settings
        self.database = database
        self.embedder = embedder
        self.store = store
        self.config_fingerprint = config_fingerprint

    @property
    def allowed_roots(self) -> list[Path]:
        return [self.settings.documents_dir, self.settings.upload_dir]

    def ingest_path(self, path: str | Path, metadata: dict[str, Any] | None = None) -> IngestionResult:
        start = time.perf_counter()
        filename = Path(str(path)).name
        with span("ingestion.document", {"document.filename": filename}) as current:
            try:
                resolved = resolve_safe_path(path, self.allowed_roots)
                result = self._ingest(resolved, metadata or {})
            except DocumentValidationError as exc:
                result = IngestionResult(status="rejected", filename=filename, message=str(exc))
            except DocumentExtractionError as exc:
                result = IngestionResult(status="failed", filename=filename, message=str(exc))
            except Exception as exc:
                logger.exception("ingestion failed", extra={"document_filename": filename})
                result = IngestionResult(
                    status="failed",
                    filename=filename,
                    message=f"Internal ingestion error: {type(exc).__name__}",
                )
            result.duration_ms = round((time.perf_counter() - start) * 1000, 2)
            set_attributes(
                current,
                {
                    "ingestion.status": result.status,
                    "ingestion.chunks": result.chunks_created,
                    "document.id": result.document_id,
                },
            )
            self._record(result)
            logger.info(
                "document ingestion finished",
                extra={
                    "document_filename": result.filename,
                    "status": result.status,
                    "chunks": result.chunks_created,
                    "duration_ms": result.duration_ms,
                },
            )
            return result

    def ingest_directory(self, directory: Path | None = None) -> list[IngestionResult]:
        root = (directory or self.settings.documents_dir).resolve()
        results = []
        for path in sorted(root.rglob("*")):
            if path.is_file() and path.suffix.lower() in self.settings.allowed_extensions:
                results.append(self.ingest_path(path))
        return results

    # ------------------------------------------------------------------------------
    def _ingest(self, path: Path, metadata: dict[str, Any]) -> IngestionResult:
        safe_metadata = _sanitise_metadata(metadata)
        document = load_document(path, self.settings.allowed_extensions, self.settings.max_file_size_mb, safe_metadata)
        collection = self.store.collection_name
        document_id = document_id_for(document.content_hash, collection)

        with self.database.session() as session:
            existing = session.get(Document, document_id)
            if existing is not None and existing.status == "indexed":
                return IngestionResult(
                    status="duplicate",
                    filename=document.filename,
                    document_id=document_id,
                    chunks_created=0,
                    message="Identical document already indexed in this collection",
                    details={"existing_chunk_count": existing.chunk_count},
                )
            stale = session.scalars(
                select(Document).where(
                    Document.source_path == str(path),
                    Document.collection_name == collection,
                    Document.id != document_id,
                )
            ).all()
            stale_ids = [d.id for d in stale]
            if existing is None:
                existing = Document(
                    id=document_id,
                    filename=document.filename,
                    source_path=str(path),
                    document_type=document.document_type,
                    content_hash=document.content_hash,
                    size_bytes=document.size_bytes,
                    page_count=document.page_count,
                    collection_name=collection,
                    status="pending",
                    metadata_json=document.metadata,
                )
                session.add(existing)

        for stale_id in stale_ids:
            self.store.delete_document(stale_id)
            with self.database.session() as session:
                old = session.get(Document, stale_id)
                if old is not None:
                    session.delete(old)

        try:
            with span("ingestion.chunking") as s:
                chunks = chunk_document(document, document_id, self.settings.chunk_size, self.settings.chunk_overlap)
                s.set_attribute("chunk.count", len(chunks))
            if not chunks:
                raise DocumentExtractionError("Document produced no chunks")
            texts = [c.text for c in chunks]
            with span(
                "embedding.generate",
                {"embedding.model": self.embedder.model, "embedding.count": len(texts)},
            ):
                dense: list[list[float]] = []
                batch = self.settings.embedding_batch_size
                for i in range(0, len(texts), batch):
                    dense.extend(self.embedder.embed_documents(texts[i : i + batch]))
            sparse = [sparse_vector(t) for t in texts]
            self.store.ensure_collection()
            self.store.delete_document(document_id)  # idempotent re-index of partial failures
            self.store.upsert(chunks, dense, sparse)
        except Exception as exc:
            with self.database.session() as session:
                row = session.get(Document, document_id)
                if row is not None:
                    row.status = "failed"
                    row.error = str(exc)[:1000]
            raise

        with self.database.session() as session:
            row = session.get(Document, document_id)
            assert row is not None
            row.status = "indexed"
            row.error = None
            row.chunk_count = len(chunks)
        return IngestionResult(
            status="indexed",
            filename=document.filename,
            document_id=document_id,
            chunks_created=len(chunks),
            message="Document indexed",
            details={
                "document_type": document.document_type,
                "pages": document.page_count,
                "collection": collection,
                "replaced_documents": stale_ids,
            },
        )

    def _record(self, result: IngestionResult) -> None:
        try:
            with self.database.session() as session:
                doc_exists = bool(result.document_id) and session.get(Document, result.document_id) is not None
                session.add(
                    IngestionRecord(
                        document_id=result.document_id if doc_exists else None,
                        filename=result.filename,
                        status=result.status,
                        chunks_created=result.chunks_created,
                        duration_ms=result.duration_ms,
                        message=result.message[:2000],
                        config_fingerprint=self.config_fingerprint,
                    )
                )
        except Exception as exc:
            logger.warning("could not persist ingestion record", extra={"error": str(exc)})


def _sanitise_metadata(metadata: dict[str, Any]) -> dict[str, Any]:
    """Keep only flat, JSON-safe, reasonably sized metadata values."""
    clean: dict[str, Any] = {}
    for key, value in list(metadata.items())[:50]:
        key = str(key)[:64]
        if not key.replace("_", "").replace("-", "").isalnum():
            raise DocumentValidationError(f"Invalid metadata key: {key!r}")
        if isinstance(value, str):
            clean[key] = value[:1000]
        elif isinstance(value, bool | int | float) or value is None:
            clean[key] = value
        elif isinstance(value, list) and all(isinstance(v, str | int | float | bool) for v in value):
            clean[key] = value[:50]
        else:
            raise DocumentValidationError(f"Unsupported metadata value for {key!r}")
    return clean
