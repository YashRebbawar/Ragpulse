"""REST API routes (FastAPI)."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Annotated, Any

from fastapi import APIRouter, Depends, File, Form, Header, HTTPException, Query, Request, UploadFile, status
from fastapi.concurrency import run_in_threadpool

from app import operations
from app.api.schemas import (
    ApproveBaselineRequest,
    ApproveBaselineResponse,
    AskRequest,
    AskResponse,
    BaselineList,
    BaselineOut,
    CompareRunsRequest,
    CompareRunsResponse,
    DocumentInfo,
    DocumentList,
    EvaluateRetrievalRequest,
    EvaluateRetrievalResponse,
    ExperimentList,
    ExperimentOut,
    ExperimentRequest,
    HealthResponse,
    IngestRequest,
    IngestResponse,
    RagMetricsResponse,
    RegressionRunRequest,
    RegressionRunResponse,
    RunEvaluationRequest,
    RunSummary,
    SearchRequest,
    SearchResponse,
)
from app.security import AuthorizationError, verify_admin_token
from app.services import Container

router = APIRouter(prefix="/api")
_SAFE_NAME = re.compile(r"[^A-Za-z0-9._-]")


def get_app_container(request: Request) -> Container:
    return request.app.state.container_provider()


ContainerDep = Annotated[Container, Depends(get_app_container)]


def require_admin(request: Request, authorization: Annotated[str | None, Header()] = None) -> None:
    container: Container = request.app.state.container_provider()
    token = authorization.split(" ", 1)[1] if authorization and authorization.lower().startswith("bearer ") else None
    try:
        verify_admin_token(container.settings, token)
    except AuthorizationError as exc:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, str(exc), headers={"WWW-Authenticate": "Bearer"}) from exc


AdminDep = Depends(require_admin)


# ----------------------------------------------------------------------------- health
@router.get("/health", response_model=HealthResponse, tags=["system"])
def health(container: ContainerDep) -> HealthResponse:
    settings = container.settings
    checks: dict[str, Any] = {
        "database": {"ok": container.database.ping(), "dialect": container.database.dialect},
        "qdrant": {
            "ok": container.store.ping(),
            "mode": "server" if settings.qdrant_url else "embedded",
            "collection": container.store.collection_name,
            "points": container.store.count(),
        },
        "embeddings": {"provider": str(settings.embedding_provider), "model": settings.embedding_model},
        "llm": {
            "provider": str(settings.llm_provider),
            "configured": settings.llm_provider != "openai" or settings.openai_configured,
        },
        "evaluator": {
            "name": str(settings.evaluator),
            "configured": settings.evaluator == "offline" or settings.openai_configured,
        },
        "langfuse": container.langfuse.health(),
        "tracing": {"otlp_exporter": bool(settings.otel_exporter_otlp_endpoint)},
    }
    critical_ok = checks["database"]["ok"] and checks["qdrant"]["ok"] and checks["llm"]["configured"]
    return HealthResponse(status="ok" if critical_ok else "degraded", version=request_version(), checks=checks)


def request_version() -> str:
    from importlib.metadata import PackageNotFoundError, version

    try:
        return version("rag-mcp-observability")
    except PackageNotFoundError:  # pragma: no cover - source checkout without install
        return "dev"


# ----------------------------------------------------------------------------- documents
@router.get("/documents", response_model=DocumentList, tags=["documents"])
def list_documents(
    container: ContainerDep,
    offset: Annotated[int, Query(ge=0)] = 0,
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
    status_filter: Annotated[str | None, Query(alias="status", pattern="^(indexed|pending|failed)$")] = None,
) -> DocumentList:
    return operations.list_documents(container, offset, limit, status_filter)


@router.get("/documents/{document_id}", response_model=DocumentInfo, tags=["documents"])
def get_document(document_id: str, container: ContainerDep) -> DocumentInfo:
    return operations.get_document_metadata(container, document_id)


@router.post("/documents/ingest", response_model=IngestResponse, tags=["documents"], dependencies=[AdminDep])
async def ingest_document(body: IngestRequest, container: ContainerDep) -> IngestResponse:
    return await run_in_threadpool(operations.ingest_document, container, body.path, body.metadata)


@router.post("/documents/upload", response_model=IngestResponse, tags=["documents"], dependencies=[AdminDep])
async def upload_document(
    container: ContainerDep,
    file: Annotated[UploadFile, File()],
    title: Annotated[str | None, Form(max_length=256)] = None,
) -> IngestResponse:
    settings = container.settings
    name = _SAFE_NAME.sub("_", Path(file.filename or "upload").name)[:200]
    if Path(name).suffix.lower() not in settings.allowed_extensions:
        raise HTTPException(status.HTTP_415_UNSUPPORTED_MEDIA_TYPE, f"Unsupported file type: {Path(name).suffix}")
    settings.upload_dir.mkdir(parents=True, exist_ok=True)
    target = settings.upload_dir / name
    max_bytes = int(settings.max_file_size_mb * 1024 * 1024)
    written = 0
    with target.open("wb") as out:
        while chunk := await file.read(1024 * 1024):
            written += len(chunk)
            if written > max_bytes:
                out.close()
                target.unlink(missing_ok=True)
                raise HTTPException(status.HTTP_413_REQUEST_ENTITY_TOO_LARGE, "File exceeds maximum size")
            out.write(chunk)
    metadata = {"title": title} if title else None
    result = await run_in_threadpool(operations.ingest_document, container, str(target), metadata)
    if result.status in ("rejected", "failed"):
        target.unlink(missing_ok=True)
    return result


# ----------------------------------------------------------------------------- RAG
@router.post("/rag/search", response_model=SearchResponse, tags=["rag"])
async def search(body: SearchRequest, container: ContainerDep) -> SearchResponse:
    return await run_in_threadpool(
        operations.search_documents,
        container,
        body.query,
        body.top_k,
        body.score_threshold,
        body.metadata_filter,
        body.offset,
    )


@router.post("/rag/query", response_model=AskResponse, tags=["rag"])
async def query(body: AskRequest, container: ContainerDep) -> AskResponse:
    return await run_in_threadpool(
        operations.ask_knowledge_base,
        container,
        body.question,
        body.top_k,
        body.include_sources,
        body.metadata_filter,
        "api",
    )


# ----------------------------------------------------------------------------- evaluation
@router.post("/evaluation/retrieval", response_model=EvaluateRetrievalResponse, tags=["evaluation"])
async def evaluate_retrieval(body: EvaluateRetrievalRequest, container: ContainerDep) -> EvaluateRetrievalResponse:
    return await run_in_threadpool(
        operations.evaluate_retrieval, container, body.question, body.expected_answer, body.relevant_contexts
    )


@router.post("/evaluation/run", response_model=RunSummary, tags=["evaluation"], dependencies=[AdminDep])
async def run_evaluation(body: RunEvaluationRequest, container: ContainerDep) -> RunSummary:
    return await run_in_threadpool(
        operations.run_evaluation,
        container,
        body.evaluation_dataset,
        body.evaluator,
        body.configuration,
        body.limit,
    )


@router.get("/evaluation/results", response_model=RagMetricsResponse, tags=["evaluation"])
def evaluation_results(
    container: ContainerDep,
    offset: Annotated[int, Query(ge=0)] = 0,
    limit: Annotated[int, Query(ge=1, le=100)] = 20,
) -> RagMetricsResponse:
    return operations.get_rag_metrics(container, offset, limit)


# ----------------------------------------------------------------------------- regression
@router.post("/regression/run", response_model=RegressionRunResponse, tags=["regression"], dependencies=[AdminDep])
async def run_regression(body: RegressionRunRequest, container: ContainerDep) -> RegressionRunResponse:
    return await run_in_threadpool(
        operations.run_quality_regression,
        container,
        body.evaluation_dataset,
        body.baseline_id,
        body.configuration,
        body.evaluator,
        body.limit,
    )


@router.get("/regression/baselines", response_model=BaselineList, tags=["regression"])
def baselines(container: ContainerDep) -> BaselineList:
    return operations.list_baselines(container)


@router.get("/regression/baselines/{baseline_id}", response_model=BaselineOut, tags=["regression"])
def baseline(baseline_id: str, container: ContainerDep) -> BaselineOut:
    return operations.get_quality_baseline(container, baseline_id)


@router.post("/regression/compare", response_model=CompareRunsResponse, tags=["regression"])
def compare(body: CompareRunsRequest, container: ContainerDep) -> CompareRunsResponse:
    return operations.compare_evaluation_runs(container, body.baseline_run_id, body.current_run_id)


@router.get("/regression/reports/{run_id}", tags=["regression"])
def regression_report(run_id: str, container: ContainerDep) -> dict[str, Any]:
    return operations.get_regression_report(container, run_id)


@router.post(
    "/regression/approve-baseline",
    response_model=ApproveBaselineResponse,
    tags=["regression"],
)
def approve_baseline(
    body: ApproveBaselineRequest,
    request: Request,
    container: ContainerDep,
    authorization: Annotated[str | None, Header()] = None,
) -> ApproveBaselineResponse:
    token = authorization.split(" ", 1)[1] if authorization and authorization.lower().startswith("bearer ") else None
    try:
        return operations.approve_new_baseline(
            container,
            body.evaluation_run_id,
            body.approval_reason,
            body.approved_by,
            token,
            body.allow_regressed,
        )
    except AuthorizationError as exc:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, str(exc), headers={"WWW-Authenticate": "Bearer"}) from exc


# ----------------------------------------------------------------------------- experiments
@router.get("/experiments", response_model=ExperimentList, tags=["experiments"])
def experiments(
    container: ContainerDep,
    offset: Annotated[int, Query(ge=0)] = 0,
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
) -> ExperimentList:
    return operations.list_experiments(container, offset, limit)


@router.post("/experiments", response_model=ExperimentOut, tags=["experiments"], dependencies=[AdminDep])
async def create_experiment(body: ExperimentRequest, container: ContainerDep) -> ExperimentOut:
    return await run_in_threadpool(
        operations.run_experiment,
        container,
        body.name,
        body.configuration,
        body.description,
        body.evaluator,
        body.limit,
    )


__all__ = ["router"]
