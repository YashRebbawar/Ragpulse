"""Pydantic request/response schemas shared by the REST API and the MCP tools."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

MetadataFilter = dict[str, str | int | bool | list[str | int] | dict[str, float]]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


# ----------------------------------------------------------------------------- search
class ChunkResult(BaseModel):
    chunk_id: str
    document_id: str
    filename: str
    source: str
    page_number: int | None
    chunk_index: int
    score: float = Field(description="First-stage retrieval score (cosine or RRF)")
    dense_similarity: float | None = Field(default=None, description="Cosine similarity to the query")
    rerank_score: float | None = None
    text: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class SearchRequest(_Strict):
    query: str = Field(min_length=1, max_length=2000)
    top_k: int = Field(default=5, ge=1, le=50)
    score_threshold: float | None = Field(default=None, ge=-1.0, le=1.0)
    metadata_filter: MetadataFilter | None = None
    offset: int = Field(default=0, ge=0, le=1000)


class SearchResponse(BaseModel):
    query: str
    results: list[ChunkResult]
    total_results: int
    offset: int
    limit: int
    strategy: str
    candidates_considered: int
    retrieval_duration_ms: float
    trace_id: str | None = None


# ----------------------------------------------------------------------------- ask
class AskRequest(_Strict):
    question: str = Field(min_length=1, max_length=2000)
    top_k: int = Field(default=5, ge=1, le=20)
    include_sources: bool = True
    metadata_filter: MetadataFilter | None = None


class CitationOut(BaseModel):
    number: int
    chunk_id: str
    document_id: str
    filename: str
    page_number: int | None
    source: str
    score: float


class ModelInfo(BaseModel):
    provider: str
    model: str
    prompt_version: str
    embedding_model: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


class LatencyInfo(BaseModel):
    retrieval_ms: float
    generation_ms: float
    total_ms: float


class RetrievalInfo(BaseModel):
    strategy: str
    reranker: str
    candidates_considered: int
    returned: int
    filtered_out: int
    collection: str


class AskResponse(BaseModel):
    request_id: str
    question: str
    answer: str
    insufficient_evidence: bool
    citations: list[CitationOut]
    contexts: list[ChunkResult] = Field(default_factory=list)
    retrieval: RetrievalInfo
    model: ModelInfo
    latency: LatencyInfo
    flagged_sources: list[int] = Field(default_factory=list, description="Sources flagged for prompt injection")
    trace_id: str | None = None


# ----------------------------------------------------------------------------- documents
class DocumentInfo(BaseModel):
    document_id: str
    filename: str
    document_type: str
    status: str
    chunk_count: int
    size_bytes: int
    page_count: int | None
    ingested_at: datetime
    updated_at: datetime | None
    collection: str
    metadata: dict[str, Any]
    error: str | None = None


class DocumentList(BaseModel):
    documents: list[DocumentInfo]
    total: int
    offset: int
    limit: int


class IngestRequest(_Strict):
    path: str = Field(min_length=1, max_length=1024, description="Path relative to the documents directory")
    metadata: dict[str, str | int | float | bool | list[str]] | None = None


class IngestResponse(BaseModel):
    status: Literal["indexed", "duplicate", "failed", "rejected"]
    filename: str
    document_id: str | None
    chunks_created: int
    duration_ms: float
    message: str
    details: dict[str, Any] = Field(default_factory=dict)


# ----------------------------------------------------------------------------- evaluation
class EvaluateRetrievalRequest(_Strict):
    question: str = Field(min_length=1, max_length=2000)
    expected_answer: str = Field(min_length=1, max_length=5000)
    relevant_contexts: list[str] | None = Field(default=None, max_length=20)

    @field_validator("relevant_contexts")
    @classmethod
    def _limit_context_size(cls, value: list[str] | None) -> list[str] | None:
        if value and any(len(c) > 5000 for c in value):
            raise ValueError("each relevant context must be at most 5000 characters")
        return value


class EvaluateRetrievalResponse(BaseModel):
    status: Literal["completed", "failed"]
    evaluator: str
    evaluator_version: str
    metrics: dict[str, float | None]
    not_applicable: list[str] = Field(default_factory=list)
    metric_errors: dict[str, str] = Field(default_factory=dict)
    answer: str
    insufficient_evidence: bool
    retrieved_contexts: list[ChunkResult]
    error: str | None = None


class RunEvaluationRequest(_Strict):
    evaluation_dataset: str | None = Field(default=None, max_length=128)
    evaluator: Literal["ragas", "deepeval", "offline"] | None = None
    configuration: dict[str, Any] | None = None
    limit: int | None = Field(default=None, ge=1, le=1000)


class RunSummary(BaseModel):
    run_id: str
    status: str
    evaluator: str
    dataset: str
    dataset_version: str
    created_at: datetime
    duration_seconds: float | None
    sample_count: int
    failed_sample_count: int
    config_fingerprint: str
    git_commit: str | None
    metrics: dict[str, float | None]
    regression_status: str | None = None
    experiment_id: str | None = None
    error: str | None = None


class RagMetricsResponse(BaseModel):
    latest: RunSummary | None
    history: list[RunSummary]
    total_runs: int
    offset: int
    limit: int


# ----------------------------------------------------------------------------- regression
class RegressionRunRequest(_Strict):
    evaluation_dataset: str | None = Field(default=None, max_length=128)
    baseline_id: str | None = Field(default=None, max_length=64)
    configuration: dict[str, Any] | None = None
    evaluator: Literal["ragas", "deepeval", "offline"] | None = None
    limit: int | None = Field(default=None, ge=1, le=1000)


class MetricComparisonOut(BaseModel):
    metric: str
    baseline: float | None
    current: float | None
    absolute_difference: float | None
    relative_difference: float | None
    threshold: float | None
    threshold_mode: str
    critical: bool
    verdict: str
    ci_low: float | None = None
    ci_high: float | None = None
    paired_samples: int = 0
    note: str | None = None


class RegressionRunResponse(BaseModel):
    report_id: str
    run_id: str
    baseline_id: str | None
    status: str
    equivalent: bool
    summary: str
    metric_comparisons: list[MetricComparisonOut]
    regressions: list[str]
    warnings: list[str]
    inconclusive_reasons: list[str]
    improvements: list[str]
    possible_causes: list[str]
    recommendations: list[str]
    weighted_score_delta: float | None
    config_changes: dict[str, dict[str, Any]] = Field(default_factory=dict)
    report_path: str | None = None


class BaselineOut(BaseModel):
    baseline_id: str
    run_id: str
    status: str
    previous_baseline_id: str | None
    approved_by: str
    approval_reason: str
    approved_at: str | None
    config_fingerprint: str
    config: dict[str, Any]
    dataset_version: str
    dataset_hash: str
    evaluator: str
    git_commit: str | None
    metrics: dict[str, Any]


class BaselineList(BaseModel):
    active: BaselineOut | None
    baselines: list[BaselineOut]


class CompareRunsRequest(_Strict):
    baseline_run_id: str = Field(min_length=1, max_length=64)
    current_run_id: str = Field(min_length=1, max_length=64)


class CompareRunsResponse(BaseModel):
    baseline_run_id: str
    current_run_id: str
    status: str
    equivalent: bool
    equivalence_issues: list[str]
    metric_comparisons: list[MetricComparisonOut]
    config_changes: dict[str, dict[str, Any]]
    weighted_score_delta: float | None
    regressions: list[str]
    warnings: list[str]


class ApproveBaselineRequest(_Strict):
    evaluation_run_id: str = Field(min_length=1, max_length=64)
    approval_reason: str = Field(min_length=10, max_length=2000)
    approved_by: str = Field(default="api", min_length=1, max_length=128)
    allow_regressed: bool = False


class ApproveBaselineResponse(BaseModel):
    baseline_id: str
    approval_status: Literal["approved"]
    evaluation_run_id: str
    previous_baseline_id: str | None
    approved_by: str
    approved_at: str | None


class ExperimentRequest(_Strict):
    name: str = Field(min_length=1, max_length=256)
    description: str | None = Field(default=None, max_length=2000)
    configuration: dict[str, Any]
    evaluator: Literal["ragas", "deepeval", "offline"] | None = None
    limit: int | None = Field(default=None, ge=1, le=1000)


class ExperimentOut(BaseModel):
    experiment_id: str
    name: str
    description: str | None
    status: str
    config_overrides: dict[str, Any]
    config_fingerprint: str | None
    run_id: str | None
    results: dict[str, Any]
    error: str | None
    created_at: str | None
    completed_at: str | None
    is_baseline: bool


class ExperimentList(BaseModel):
    experiments: list[ExperimentOut]
    total: int
    offset: int
    limit: int


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    version: str
    checks: dict[str, Any]
