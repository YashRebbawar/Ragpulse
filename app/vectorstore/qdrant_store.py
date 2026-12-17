"""Qdrant vector store: dense + sparse named vectors per collection.

Collections are namespaced by an *index fingerprint* (embedding model, dimensions,
chunking parameters) so that changing any of these never mixes incompatible
vectors, and experiments can index the same corpus side by side.
"""

from __future__ import annotations

import hashlib
import json
import math
import uuid
import warnings
from dataclasses import dataclass
from typing import Any

from qdrant_client import QdrantClient, models

from app.config import Settings
from app.observability.logging import get_logger
from app.observability.tracing import traced
from app.rag.chunking import Chunk

logger = get_logger(__name__)

DENSE = "dense"
SPARSE = "sparse"


@dataclass(slots=True)
class ScoredChunk:
    chunk_id: str
    document_id: str
    text: str
    score: float
    filename: str
    source: str
    page_number: int | None
    chunk_index: int
    metadata: dict[str, Any]
    dense_score: float | None = None
    rerank_score: float | None = None

    @classmethod
    def from_payload(cls, payload: dict[str, Any], score: float) -> ScoredChunk:
        return cls(
            chunk_id=payload["chunk_id"],
            document_id=payload["document_id"],
            text=payload["text"],
            score=float(score),
            filename=payload.get("filename", ""),
            source=payload.get("source", ""),
            page_number=payload.get("page_number"),
            chunk_index=int(payload.get("chunk_index", 0)),
            metadata=dict(payload.get("metadata") or {}),
        )


def index_fingerprint(settings: Settings, embedder_identifier: str) -> str:
    data = {
        "embedder": embedder_identifier,
        "chunk_size": settings.chunk_size,
        "chunk_overlap": settings.chunk_overlap,
    }
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()[:12]


def collection_name_for(settings: Settings, embedder_identifier: str) -> str:
    return f"{settings.qdrant_collection_prefix}_{index_fingerprint(settings, embedder_identifier)}"


def create_qdrant_client(settings: Settings) -> QdrantClient:
    if settings.qdrant_url:
        api_key = (settings.qdrant_api_key.get_secret_value() if settings.qdrant_api_key else "") or None
        return QdrantClient(url=settings.qdrant_url, api_key=api_key, timeout=settings.qdrant_timeout_seconds)
    path = settings.resolved_qdrant_path
    if path == ":memory:":
        return QdrantClient(location=":memory:")
    return QdrantClient(path=path)


def _point_id(chunk_id: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, chunk_id))


_FILTERABLE = {"document_id", "filename", "page_number", "chunk_index"}


def build_filter(metadata_filter: dict[str, Any] | None) -> models.Filter | None:
    """Translate a simple ``{key: value | [values] | {"gte":..,"lte":..}}`` dict into a Qdrant filter.

    Top-level chunk fields (document_id, filename, page_number, chunk_index) are
    matched directly, any other key is matched inside ``metadata``.
    """
    if not metadata_filter:
        return None
    conditions: list[models.Condition] = []
    for key, value in metadata_filter.items():
        if not isinstance(key, str) or not key.replace("_", "").replace(".", "").isalnum():
            raise ValueError(f"Invalid filter key: {key!r}")
        field = key if key in _FILTERABLE else f"metadata.{key}"
        if isinstance(value, dict):
            allowed = {"gt", "gte", "lt", "lte"}
            if not set(value) <= allowed:
                raise ValueError(f"Unsupported range operators for {key}: {sorted(set(value) - allowed)}")
            conditions.append(models.FieldCondition(key=field, range=models.Range(**value)))
        elif isinstance(value, list):
            conditions.append(models.FieldCondition(key=field, match=models.MatchAny(any=value)))
        elif isinstance(value, str | int | bool):
            conditions.append(models.FieldCondition(key=field, match=models.MatchValue(value=value)))
        else:
            raise ValueError(f"Unsupported filter value for {key}")
    return models.Filter(must=conditions)


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=False))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


class QdrantVectorStore:
    def __init__(self, client: QdrantClient, collection_name: str, dimensions: int) -> None:
        self.client = client
        self.collection_name = collection_name
        self.dimensions = dimensions

    def ensure_collection(self) -> None:
        if self.client.collection_exists(self.collection_name):
            info = self.client.get_collection(self.collection_name)
            vectors = info.config.params.vectors
            size = vectors[DENSE].size if isinstance(vectors, dict) else None
            if size is not None and size != self.dimensions:
                raise RuntimeError(
                    f"Collection {self.collection_name} has dimension {size}, expected {self.dimensions}"
                )
            return
        self.client.create_collection(
            collection_name=self.collection_name,
            vectors_config={DENSE: models.VectorParams(size=self.dimensions, distance=models.Distance.COSINE)},
            sparse_vectors_config={SPARSE: models.SparseVectorParams(modifier=models.Modifier.IDF)},
        )
        for field, schema in (
            ("document_id", models.PayloadSchemaType.KEYWORD),
            ("filename", models.PayloadSchemaType.KEYWORD),
        ):
            try:
                with warnings.catch_warnings():  # local mode warns that payload indexes are no-ops
                    warnings.simplefilter("ignore")
                    self.client.create_payload_index(self.collection_name, field, schema)
            except Exception as exc:  # local mode ignores payload indexes
                logger.debug("payload index not created", extra={"field": field, "error": str(exc)})
        logger.info("created qdrant collection", extra={"collection": self.collection_name})

    @traced("vectorstore.upsert")
    def upsert(
        self,
        chunks: list[Chunk],
        dense_vectors: list[list[float]],
        sparse_vectors: list[tuple[list[int], list[float]]],
    ) -> None:
        points = [
            models.PointStruct(
                id=_point_id(chunk.chunk_id),
                vector={
                    DENSE: dense,
                    SPARSE: models.SparseVector(indices=sparse[0], values=sparse[1]),
                },
                payload=chunk.payload(),
            )
            for chunk, dense, sparse in zip(chunks, dense_vectors, sparse_vectors, strict=True)
        ]
        if points:
            self.client.upsert(self.collection_name, points=points, wait=True)

    @traced("vectorstore.query")
    def query(
        self,
        strategy: str,
        dense_vector: list[float] | None,
        sparse: tuple[list[int], list[float]] | None,
        limit: int,
        query_filter: models.Filter | None = None,
        score_threshold: float | None = None,
    ) -> list[ScoredChunk]:
        if not self.client.collection_exists(self.collection_name):
            return []
        sparse_query = models.SparseVector(indices=sparse[0], values=sparse[1]) if sparse else None
        if strategy == "dense" or (strategy == "hybrid" and not (sparse_query and sparse_query.indices)):
            response = self.client.query_points(
                self.collection_name,
                query=dense_vector,
                using=DENSE,
                limit=limit,
                query_filter=query_filter,
                score_threshold=score_threshold,
                with_payload=True,
            )
            return [self._to_chunk(p, dense_vector) for p in response.points]
        if strategy == "sparse":
            if not sparse_query or not sparse_query.indices:
                return []
            response = self.client.query_points(
                self.collection_name,
                query=sparse_query,
                using=SPARSE,
                limit=limit,
                query_filter=query_filter,
                with_payload=True,
                with_vectors=[DENSE],
            )
            return [self._to_chunk(p, dense_vector) for p in response.points]
        # hybrid: reciprocal rank fusion of dense and sparse candidate lists
        response = self.client.query_points(
            self.collection_name,
            prefetch=[
                models.Prefetch(
                    query=dense_vector,
                    using=DENSE,
                    limit=limit,
                    filter=query_filter,
                    score_threshold=score_threshold,
                ),
                models.Prefetch(query=sparse_query, using=SPARSE, limit=limit, filter=query_filter),
            ],
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            limit=limit,
            with_payload=True,
            with_vectors=[DENSE],
        )
        return [self._to_chunk(p, dense_vector) for p in response.points]

    @staticmethod
    def _to_chunk(point: models.ScoredPoint, query_vector: list[float] | None) -> ScoredChunk:
        chunk = ScoredChunk.from_payload(point.payload or {}, point.score)
        vector = point.vector.get(DENSE) if isinstance(point.vector, dict) else None
        if vector is not None and query_vector is not None:
            chunk.dense_score = _cosine(query_vector, vector)  # type: ignore[arg-type]
        elif point.vector is None and query_vector is not None:
            chunk.dense_score = float(point.score)
        return chunk

    def delete_document(self, document_id: str) -> None:
        if not self.client.collection_exists(self.collection_name):
            return
        self.client.delete(
            self.collection_name,
            points_selector=models.FilterSelector(
                filter=models.Filter(
                    must=[models.FieldCondition(key="document_id", match=models.MatchValue(value=document_id))]
                )
            ),
        )

    def count(self) -> int:
        if not self.client.collection_exists(self.collection_name):
            return 0
        return int(self.client.count(self.collection_name, exact=True).count)

    def ping(self) -> bool:
        try:
            self.client.get_collections()
            return True
        except Exception as exc:  # pragma: no cover - infrastructure dependent
            logger.warning("qdrant ping failed", extra={"error": str(exc)})
            return False
