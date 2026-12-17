"""MCP tools: evaluate_retrieval, get_rag_metrics."""

from __future__ import annotations

from typing import Annotated

from fastmcp import FastMCP
from pydantic import Field

from app import operations
from app.api.schemas import EvaluateRetrievalResponse, RagMetricsResponse
from app.mcp.tools._common import ToolContext, tool_handler


def register(mcp: FastMCP, ctx: ToolContext) -> None:
    @mcp.tool(name="evaluate_retrieval", annotations={"readOnlyHint": True}, tags={"evaluation"})
    @tool_handler(ctx, "evaluate_retrieval")
    def evaluate_retrieval(
        question: Annotated[str, Field(min_length=1, max_length=2000)],
        expected_answer: Annotated[str, Field(min_length=1, max_length=5000)],
        relevant_contexts: Annotated[
            list[str] | None,
            Field(max_length=20, description="Ground-truth passages that should be retrieved"),
        ] = None,
    ) -> EvaluateRetrievalResponse:
        """Run the RAG pipeline for one question and score it with the configured evaluator
        (RAGAS, DeepEval or offline). Evaluation failures are reported with status 'failed',
        never as low scores."""
        return operations.evaluate_retrieval(ctx.container, question, expected_answer, relevant_contexts)

    @mcp.tool(name="get_rag_metrics", annotations={"readOnlyHint": True}, tags={"evaluation"})
    @tool_handler(ctx, "get_rag_metrics")
    def get_rag_metrics(
        offset: Annotated[int, Field(ge=0)] = 0,
        limit: Annotated[int, Field(ge=1, le=100)] = 20,
    ) -> RagMetricsResponse:
        """Latest evaluation scores (faithfulness, answer relevancy, context precision, context recall,
        answer correctness, latency, tokens) and paginated historical evaluation runs."""
        return operations.get_rag_metrics(ctx.container, offset, limit)
