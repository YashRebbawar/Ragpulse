"""Embedding providers behind a common interface.

* ``hashing`` — deterministic feature-hashing embeddings (word unigrams/bigrams and
  character trigrams). Needs no model download or network; used for CI and
  offline development. Lower semantic quality than neural models.
* ``sentence-transformers`` — local neural models (optional ``ml`` extra).
* ``openai`` — OpenAI embedding API.

Also provides sparse (BM25-style) term vectors used for hybrid retrieval in Qdrant.
"""

from __future__ import annotations

import hashlib
import math
from abc import ABC, abstractmethod
from collections import Counter

import numpy as np

from app.config import EmbeddingProviderName, Settings
from app.rag.text import content_tokens

SPARSE_DIM = 2**24


def _stable_hash(token: str) -> int:
    return int.from_bytes(hashlib.blake2b(token.encode(), digest_size=8).digest(), "little")


class EmbeddingProvider(ABC):
    name: str
    model: str
    dimensions: int

    @abstractmethod
    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]

    @property
    def identifier(self) -> str:
        return f"{self.name}:{self.model}:{self.dimensions}"


class HashingEmbedder(EmbeddingProvider):
    name = "hashing"

    def __init__(self, dimensions: int = 384, model: str = "hashing-v1") -> None:
        self.dimensions = dimensions
        self.model = model

    def _features(self, text: str) -> Counter[str]:
        tokens = content_tokens(text)
        feats: Counter[str] = Counter()
        for tok in tokens:
            feats[f"w:{tok}"] += 2.0
            # light stemming signal via prefix
            if len(tok) > 5:
                feats[f"p:{tok[:5]}"] += 1.0
            padded = f"#{tok}#"
            for i in range(len(padded) - 2):
                feats[f"c:{padded[i : i + 3]}"] += 0.5
        for a, b in zip(tokens, tokens[1:], strict=False):
            feats[f"b:{a}_{b}"] += 1.5
        return feats

    def _embed(self, text: str) -> list[float]:
        vec = np.zeros(self.dimensions, dtype=np.float64)
        for feat, weight in self._features(text).items():
            h = _stable_hash(feat)
            sign = 1.0 if (h >> 63) & 1 else -1.0
            vec[h % self.dimensions] += sign * (1.0 + math.log(weight))
        norm = np.linalg.norm(vec)
        if norm == 0:
            vec[0] = 1.0
            norm = 1.0
        return (vec / norm).tolist()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]


class SentenceTransformerEmbedder(EmbeddingProvider):  # pragma: no cover - requires model download
    name = "sentence-transformers"

    def __init__(self, model: str, batch_size: int = 32) -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise RuntimeError("sentence-transformers is not installed. Install with: pip install '.[ml]'") from exc
        self.model = model
        self._batch_size = batch_size
        self._model = SentenceTransformer(model)
        dim = self._model.get_sentence_embedding_dimension()
        if dim is None:
            raise RuntimeError(f"Could not determine embedding dimension for {model}")
        self.dimensions = int(dim)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        vectors = self._model.encode(
            texts, batch_size=self._batch_size, normalize_embeddings=True, show_progress_bar=False
        )
        return [v.tolist() for v in vectors]


class OpenAIEmbedder(EmbeddingProvider):  # pragma: no cover - requires network/API key
    name = "openai"

    def __init__(self, settings: Settings) -> None:
        from openai import OpenAI

        if not settings.openai_configured:
            raise RuntimeError("OPENAI_API_KEY is required for the openai embedding provider")
        assert settings.openai_api_key is not None
        self.model = settings.embedding_model
        self.dimensions = settings.embedding_dimensions
        self._batch_size = settings.embedding_batch_size
        self._client = OpenAI(
            api_key=settings.openai_api_key.get_secret_value(),
            base_url=settings.openai_base_url,
            timeout=settings.llm_timeout_seconds,
            max_retries=settings.llm_max_retries,
        )

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        out: list[list[float]] = []
        for i in range(0, len(texts), self._batch_size):
            batch = texts[i : i + self._batch_size]
            response = self._client.embeddings.create(model=self.model, input=batch, dimensions=self.dimensions)
            out.extend(item.embedding for item in sorted(response.data, key=lambda d: d.index))
        return out


def create_embedder(settings: Settings) -> EmbeddingProvider:
    provider = settings.embedding_provider
    if provider == EmbeddingProviderName.HASHING:
        return HashingEmbedder(settings.embedding_dimensions, settings.embedding_model)
    if provider == EmbeddingProviderName.SENTENCE_TRANSFORMERS:
        return SentenceTransformerEmbedder(settings.embedding_model, settings.embedding_batch_size)
    if provider == EmbeddingProviderName.OPENAI:
        return OpenAIEmbedder(settings)
    raise ValueError(f"Unknown embedding provider: {provider}")


def sparse_vector(text: str, k1: float = 1.2) -> tuple[list[int], list[float]]:
    """BM25-style saturated term frequencies over hashed content tokens.

    Qdrant applies the IDF component server-side (``Modifier.IDF``).
    """
    counts = Counter(content_tokens(text))
    weights: dict[int, float] = {}
    for token, tf in counts.items():
        idx = _stable_hash(f"s:{token}") % SPARSE_DIM
        weights[idx] = weights.get(idx, 0.0) + (tf * (k1 + 1)) / (tf + k1)
    indices = sorted(weights)
    return indices, [weights[i] for i in indices]
