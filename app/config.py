"""Centralised, environment-driven configuration.

Every tunable of the platform lives here. Values come from environment variables
(optionally a ``.env`` file). Secrets are typed as ``SecretStr`` so they are never
rendered by ``repr``/``model_dump`` and cannot leak through API or MCP responses.
"""

from __future__ import annotations

from enum import StrEnum
from functools import lru_cache
from pathlib import Path
from typing import Any

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class EmbeddingProviderName(StrEnum):
    HASHING = "hashing"
    SENTENCE_TRANSFORMERS = "sentence-transformers"
    OPENAI = "openai"


class LLMProviderName(StrEnum):
    OPENAI = "openai"
    EXTRACTIVE = "extractive"


class RetrievalStrategy(StrEnum):
    DENSE = "dense"
    SPARSE = "sparse"
    HYBRID = "hybrid"


class RerankerName(StrEnum):
    NONE = "none"
    LEXICAL = "lexical"
    CROSS_ENCODER = "cross-encoder"


class EvaluatorName(StrEnum):
    RAGAS = "ragas"
    DEEPEVAL = "deepeval"
    OFFLINE = "offline"


class Settings(BaseSettings):
    """Platform settings. See ``.env.example`` for documentation of each variable."""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore", case_sensitive=False)

    # --- general -----------------------------------------------------------------
    app_name: str = "rag-mcp-observability"
    environment: str = "development"
    log_level: str = "INFO"
    data_dir: Path = PROJECT_ROOT / "data"

    # --- persistence ---------------------------------------------------------------
    database_url: str = ""  # empty -> sqlite file in data_dir

    # --- qdrant -------------------------------------------------------------------
    qdrant_url: str = ""  # e.g. http://qdrant:6333 ; empty -> embedded local mode
    qdrant_path: str = ""  # local on-disk path; ":memory:" for ephemeral
    qdrant_api_key: SecretStr | None = None
    qdrant_collection_prefix: str = "rag_chunks"
    qdrant_timeout_seconds: int = 30

    # --- ingestion ----------------------------------------------------------------
    documents_dir: Path = PROJECT_ROOT / "data" / "documents"
    upload_dir: Path = PROJECT_ROOT / "data" / "uploads"
    chunk_size: int = Field(default=600, ge=100, le=8000)
    chunk_overlap: int = Field(default=120, ge=0, le=4000)
    max_file_size_mb: float = Field(default=20.0, gt=0, le=500)
    allowed_extensions: list[str] = [".pdf", ".txt", ".md", ".markdown", ".docx"]

    # --- embeddings ---------------------------------------------------------------
    embedding_provider: EmbeddingProviderName = EmbeddingProviderName.HASHING
    embedding_model: str = "hashing-v1"
    embedding_dimensions: int = Field(default=384, ge=8, le=8192)
    embedding_batch_size: int = Field(default=32, ge=1, le=2048)

    # --- retrieval ----------------------------------------------------------------
    retrieval_strategy: RetrievalStrategy = RetrievalStrategy.HYBRID
    top_k: int = Field(default=5, ge=1, le=50)
    candidate_multiplier: int = Field(default=4, ge=1, le=20)
    similarity_threshold: float = Field(default=0.0, ge=-1.0, le=1.0)
    min_relevance_score: float = Field(default=0.05, ge=0.0, le=1.0)
    reranker: RerankerName = RerankerName.LEXICAL
    cross_encoder_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    max_context_chars: int = Field(default=6000, ge=500, le=200_000)

    # --- generation ---------------------------------------------------------------
    llm_provider: LLMProviderName = LLMProviderName.EXTRACTIVE
    llm_model: str = "gpt-4o-mini"
    llm_temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    llm_max_tokens: int = Field(default=600, ge=16, le=16000)
    llm_timeout_seconds: float = Field(default=60.0, gt=0)
    llm_max_retries: int = Field(default=3, ge=0, le=10)
    openai_api_key: SecretStr | None = None
    openai_base_url: str | None = None
    prompt_version: str = "rag-answer-v1"

    # --- evaluation ---------------------------------------------------------------
    evaluator: EvaluatorName = EvaluatorName.OFFLINE
    eval_llm_model: str = "gpt-4o-mini"
    eval_embedding_model: str = "text-embedding-3-small"
    eval_dataset_path: Path = PROJECT_ROOT / "data" / "evaluation" / "eval_dataset.json"
    eval_concurrency: int = Field(default=4, ge=1, le=64)

    # --- regression ---------------------------------------------------------------
    thresholds_path: Path = PROJECT_ROOT / "config" / "quality_thresholds.json"
    baseline_file: Path = PROJECT_ROOT / "data" / "baselines" / "approved_baseline.json"

    # --- security -----------------------------------------------------------------
    admin_api_token: SecretStr | None = None
    rate_limit_per_minute: int = Field(default=120, ge=1)
    request_timeout_seconds: float = Field(default=120.0, gt=0)

    # --- observability ------------------------------------------------------------
    otel_enabled: bool = True
    otel_service_name: str = "rag-mcp-observability"
    otel_exporter_otlp_endpoint: str = ""  # e.g. http://otel-collector:4318
    otel_console_export: bool = False
    persist_spans: bool = True
    langfuse_public_key: SecretStr | None = None
    langfuse_secret_key: SecretStr | None = None
    langfuse_host: str = "https://cloud.langfuse.com"

    @field_validator("allowed_extensions", mode="before")
    @classmethod
    def _split_extensions(cls, value: Any) -> Any:
        if isinstance(value, str):
            return [v.strip().lower() for v in value.split(",") if v.strip()]
        return value

    @model_validator(mode="after")
    def _validate(self) -> Settings:
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")
        return self

    # ------------------------------------------------------------------------------
    @property
    def resolved_database_url(self) -> str:
        if self.database_url:
            return self.database_url
        return f"sqlite:///{(self.data_dir / 'ragpulse.db').as_posix()}"

    @property
    def resolved_qdrant_path(self) -> str:
        return self.qdrant_path or str(self.data_dir / "qdrant_local")

    @property
    def langfuse_enabled(self) -> bool:
        return bool(self.langfuse_public_key and self.langfuse_secret_key)

    @property
    def openai_configured(self) -> bool:
        return bool(self.openai_api_key and self.openai_api_key.get_secret_value())

    def rag_config(self) -> dict[str, Any]:
        """The configuration that defines RAG behaviour (used for fingerprints/snapshots)."""
        return {
            "embedding_provider": str(self.embedding_provider),
            "embedding_model": self.embedding_model,
            "embedding_dimensions": self.embedding_dimensions,
            "llm_provider": str(self.llm_provider),
            "llm_model": self.llm_model if self.llm_provider == LLMProviderName.OPENAI else "extractive-v1",
            "llm_temperature": self.llm_temperature,
            "chunk_size": self.chunk_size,
            "chunk_overlap": self.chunk_overlap,
            "retrieval_strategy": str(self.retrieval_strategy),
            "top_k": self.top_k,
            "similarity_threshold": self.similarity_threshold,
            "min_relevance_score": self.min_relevance_score,
            "reranker": str(self.reranker),
            "prompt_version": self.prompt_version,
        }

    def with_overrides(self, overrides: dict[str, Any] | None) -> Settings:
        """Return a validated copy with RAG configuration overrides applied."""
        if not overrides:
            return self
        allowed = set(type(self).model_fields)
        unknown = set(overrides) - allowed
        if unknown:
            raise ValueError(f"Unknown configuration keys: {sorted(unknown)}")
        data = self.model_dump()
        data.update(overrides)
        return type(self).model_validate(data)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
