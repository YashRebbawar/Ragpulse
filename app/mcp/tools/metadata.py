"""MCP tools: get_document_metadata, list_documents."""

from __future__ import annotations

from typing import Annotated, Literal

from fastmcp import FastMCP
from pydantic import Field

from app import operations
from app.api.schemas import DocumentInfo, DocumentList
from app.mcp.tools._common import ToolContext, tool_handler


def register(mcp: FastMCP, ctx: ToolContext) -> None:
    @mcp.tool(name="get_document_metadata", annotations={"readOnlyHint": True}, tags={"documents"})
    @tool_handler(ctx, "get_document_metadata")
    def get_document_metadata(
        document_id: Annotated[str, Field(min_length=1, max_length=64, description="Document identifier")],
    ) -> DocumentInfo:
        """Return filename, type, ingestion date, chunk count, metadata and processing status of a document."""
        return operations.get_document_metadata(ctx.container, document_id)

    @mcp.tool(name="list_documents", annotations={"readOnlyHint": True}, tags={"documents"})
    @tool_handler(ctx, "list_documents")
    def list_documents(
        offset: Annotated[int, Field(ge=0, description="Pagination offset")] = 0,
        limit: Annotated[int, Field(ge=1, le=200, description="Page size")] = 50,
        status: Annotated[
            Literal["indexed", "pending", "failed"] | None, Field(description="Filter by ingestion status")
        ] = None,
    ) -> DocumentList:
        """List indexed documents of the active configuration with identifiers, status and metadata (paginated)."""
        return operations.list_documents(ctx.container, offset, limit, status)
