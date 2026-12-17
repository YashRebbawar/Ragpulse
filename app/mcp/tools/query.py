"""MCP tool: ask_knowledge_base."""

from __future__ import annotations

from typing import Annotated

from fastmcp import FastMCP
from pydantic import Field

from app import operations
from app.api.schemas import AskResponse
from app.mcp.tools._common import ToolContext, tool_handler


def register(mcp: FastMCP, ctx: ToolContext) -> None:
    @mcp.tool(name="ask_knowledge_base", annotations={"readOnlyHint": True, "openWorldHint": False}, tags={"rag"})
    @tool_handler(ctx, "ask_knowledge_base")
    def ask_knowledge_base(
        question: Annotated[str, Field(min_length=1, max_length=2000, description="Question to answer")],
        top_k: Annotated[int, Field(ge=1, le=20, description="Number of chunks used as context")] = 5,
        include_sources: Annotated[bool, Field(description="Include retrieved context chunks in the output")] = True,
    ) -> AskResponse:
        """Answer a question using retrieval-augmented generation over the indexed documents.

        Answers are grounded in the retrieved sources and cite them as [n]. If the
        documents do not contain enough information the answer is exactly:
        "I could not find sufficient supporting information in the indexed documents."
        Output includes citations, retrieved contexts, retrieval metadata, model
        information and latency.
        """
        return operations.ask_knowledge_base(ctx.container, question, top_k, include_sources, channel="mcp")
