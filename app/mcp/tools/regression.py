"""MCP tools for the quality regression engine."""

from __future__ import annotations

from typing import Annotated, Any, Literal

from fastmcp import FastMCP
from pydantic import Field

from app import operations
from app.api.schemas import (
    ApproveBaselineResponse,
    BaselineOut,
    CompareRunsResponse,
    ExperimentList,
    RegressionRunResponse,
)
from app.mcp.tools._common import ToolContext, tool_handler


def register(mcp: FastMCP, ctx: ToolContext) -> None:
    @mcp.tool(name="run_quality_regression", annotations={"readOnlyHint": False}, tags={"regression"})
    @tool_handler(ctx, "run_quality_regression")
    def run_quality_regression(
        evaluation_dataset: Annotated[
            str | None,
            Field(max_length=128, description="Dataset name in data/evaluation (default dataset if empty)"),
        ] = None,
        baseline_id: Annotated[str | None, Field(max_length=64, description="Baseline (default: active)")] = None,
        configuration: Annotated[
            dict[str, Any] | None,
            Field(description="RAG configuration overrides, e.g. {'chunk_size': 800, 'top_k': 3}"),
        ] = None,
        evaluator: Annotated[Literal["ragas", "deepeval", "offline"] | None, Field()] = None,
        limit: Annotated[int | None, Field(ge=1, le=1000, description="Evaluate only the first N samples")] = None,
    ) -> RegressionRunResponse:
        """Evaluate the RAG pipeline on the evaluation dataset and compare it with the approved baseline.

        Returns the run ID, baseline ID, regression status (PASS, IMPROVED, WARNING, FAILED,
        INCONCLUSIVE), per-metric comparisons, detected regressions and recommendations.
        Never changes the approved baseline."""
        return operations.run_quality_regression(
            ctx.container, evaluation_dataset, baseline_id, configuration, evaluator, limit
        )

    @mcp.tool(name="get_quality_baseline", annotations={"readOnlyHint": True}, tags={"regression"})
    @tool_handler(ctx, "get_quality_baseline")
    def get_quality_baseline(
        baseline_id: Annotated[str | None, Field(max_length=64, description="Default: the active baseline")] = None,
    ) -> BaselineOut:
        """Approved baseline with its evaluation metrics, model configuration, dataset version and timestamps."""
        return operations.get_quality_baseline(ctx.container, baseline_id)

    @mcp.tool(name="compare_evaluation_runs", annotations={"readOnlyHint": True}, tags={"regression"})
    @tool_handler(ctx, "compare_evaluation_runs")
    def compare_evaluation_runs(
        baseline_run_id: Annotated[str, Field(min_length=1, max_length=64)],
        current_run_id: Annotated[str, Field(min_length=1, max_length=64)],
    ) -> CompareRunsResponse:
        """Compare two evaluation runs metric by metric (absolute/relative differences, paired
        bootstrap confidence intervals, regression status, configuration changes)."""
        return operations.compare_evaluation_runs(ctx.container, baseline_run_id, current_run_id)

    @mcp.tool(name="get_regression_report", annotations={"readOnlyHint": True}, tags={"regression"})
    @tool_handler(ctx, "get_regression_report")
    def get_regression_report(run_id: Annotated[str, Field(min_length=1, max_length=64)]) -> dict[str, Any]:
        """Full regression report of an evaluation run: failed metrics, warnings, causes, recommendations."""
        return operations.get_regression_report(ctx.container, run_id)

    @mcp.tool(name="list_experiments", annotations={"readOnlyHint": True}, tags={"experiments"})
    @tool_handler(ctx, "list_experiments")
    def list_experiments(
        offset: Annotated[int, Field(ge=0)] = 0,
        limit: Annotated[int, Field(ge=1, le=200)] = 50,
    ) -> ExperimentList:
        """List RAG configuration experiments with their configuration, scores, status and baseline status."""
        return operations.list_experiments(ctx.container, offset, limit)

    @mcp.tool(
        name="approve_new_baseline",
        annotations={"readOnlyHint": False, "destructiveHint": False, "idempotentHint": False},
        tags={"regression", "admin"},
    )
    @tool_handler(ctx, "approve_new_baseline")
    def approve_new_baseline(
        evaluation_run_id: Annotated[str, Field(min_length=1, max_length=64)],
        approval_reason: Annotated[str, Field(min_length=10, max_length=2000)],
        admin_token: Annotated[str, Field(min_length=1, description="Administrative token (ADMIN_API_TOKEN)")],
        approved_by: Annotated[str, Field(min_length=1, max_length=128)] = "mcp-client",
        allow_regressed: Annotated[
            bool, Field(description="Explicitly allow approving a run that FAILED the regression gate")
        ] = False,
    ) -> ApproveBaselineResponse:
        """ADMIN: explicitly approve an evaluation run as the new quality baseline.

        Requires the administrative token. Failed evaluations can never be approved; runs that
        failed the regression gate need allow_regressed=true. Returns the new baseline ID and
        the previous baseline reference."""
        return operations.approve_new_baseline(
            ctx.container, evaluation_run_id, approval_reason, approved_by, admin_token, allow_regressed
        )
