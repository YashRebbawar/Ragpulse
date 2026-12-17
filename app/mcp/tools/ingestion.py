"""MCP tool: ingest_document."""

from __future__ import annotations

from typing import Annotated

from fastmcp import FastMCP
from pydantic import Field

from app import operations
from app.api.schemas import IngestResponse
from app.mcp.tools._common import ToolContext, tool_handler


def register(mcp: FastMCP, ctx: ToolContext) -> None:
    @mcp.tool(
        name="ingest_document",
        annotations={"readOnlyHint": False, "destructiveHint": False, "idempotentHint": True},
        tags={"documents"},
    )
    @tool_handler(ctx, "ingest_document")
    def ingest_document(
        path: Annotated[
            str,
            Field(
                min_length=1,
                max_length=1024,
                description="File path relative to the documents directory (PDF, DOCX, TXT or Markdown). "
                "Paths outside the documents/upload directories are rejected.",
            ),
        ],
        metadata: Annotated[
            dict[str, str | int | float | bool | list[str]] | None,
            Field(description="Optional flat metadata stored with every chunk"),
        ] = None,
    ) -> IngestResponse:
        """Validate, extract, chunk, embed and index a document. Identical documents are detected as duplicates."""
        return operations.ingest_document(ctx.container, path, metadata)
