"""MCP server tests through the in-memory FastMCP client (real protocol round-trips)."""

from __future__ import annotations

import pytest
from fastmcp import Client
from fastmcp.exceptions import ToolError

from app.mcp.server import TOOL_NAMES, create_server
from app.rag.prompts import INSUFFICIENT_EVIDENCE_MESSAGE
from app.services import Container
from tests.conftest import ADMIN_TOKEN, make_settings


@pytest.fixture
def server(indexed_container: Container):  # type: ignore[no-untyped-def]
    return create_server(lambda: indexed_container)


async def test_all_tools_registered_with_schemas(server) -> None:  # type: ignore[no-untyped-def]
    async with Client(server) as client:
        tools = {t.name: t for t in await client.list_tools()}
    assert set(tools) == set(TOOL_NAMES) and len(tools) == 13
    for tool in tools.values():
        assert tool.description, tool.name
        assert tool.inputSchema["type"] == "object"
        assert tool.outputSchema is not None, tool.name
    ask = tools["ask_knowledge_base"].inputSchema
    assert ask["required"] == ["question"]
    assert ask["properties"]["top_k"]["maximum"] == 20
    approve = tools["approve_new_baseline"].inputSchema
    assert {"evaluation_run_id", "approval_reason", "admin_token"} <= set(approve["required"])


async def test_search_and_ask(server) -> None:  # type: ignore[no-untyped-def]
    async with Client(server) as client:
        search = (await client.call_tool("search_documents", {"query": "vacation days", "top_k": 3})).structured_content
        ask = (
            await client.call_tool("ask_knowledge_base", {"question": "How many vacation days do employees get?"})
        ).structured_content
        refusal = (
            await client.call_tool("ask_knowledge_base", {"question": "What is the CEO's favourite colour?"})
        ).structured_content
    assert 0 < len(search["results"]) <= 3 and search["limit"] == 3
    assert all(r["score"] >= search["results"][-1]["score"] for r in search["results"])
    assert "25" in ask["answer"] and ask["citations"] and not ask["insufficient_evidence"]
    assert ask["citations"][0]["filename"]
    assert refusal["answer"] == INSUFFICIENT_EVIDENCE_MESSAGE and refusal["insufficient_evidence"]


async def test_documents_and_pagination(server) -> None:  # type: ignore[no-untyped-def]
    async with Client(server) as client:
        page1 = (await client.call_tool("list_documents", {"limit": 3})).structured_content
        page3 = (await client.call_tool("list_documents", {"offset": 6, "limit": 3})).structured_content
        meta = (
            await client.call_tool("get_document_metadata", {"document_id": page1["documents"][0]["document_id"]})
        ).structured_content
        with pytest.raises(ToolError, match="not found"):
            await client.call_tool("get_document_metadata", {"document_id": "DOC-missing"})
    assert page1["total"] == 8 and len(page1["documents"]) == 3 and len(page3["documents"]) == 2
    assert meta["chunk_count"] > 0 and meta["status"] == "indexed"


async def test_input_validation_errors(server) -> None:  # type: ignore[no-untyped-def]
    async with Client(server) as client:
        with pytest.raises(ToolError):
            await client.call_tool("search_documents", {"query": ""})
        with pytest.raises(ToolError):
            await client.call_tool("search_documents", {"query": "x", "top_k": 500})
        with pytest.raises(ToolError, match="Invalid filter key"):
            await client.call_tool("search_documents", {"query": "x", "metadata_filter": {"bogus field": 1}})


async def test_ingest_rejects_path_traversal(server, indexed_container: Container) -> None:  # type: ignore[no-untyped-def]
    async with Client(server) as client:
        result = (await client.call_tool("ingest_document", {"path": "../../etc/passwd"})).structured_content
        dup = (await client.call_tool("ingest_document", {"path": "security_policy.md"})).structured_content
    assert result["status"] == "rejected" and "outside" in result["message"]
    assert dup["status"] == "duplicate"


async def test_quality_tools_flow(server) -> None:  # type: ignore[no-untyped-def]
    async with Client(server) as client:
        with pytest.raises(ToolError, match="No approved baseline"):
            await client.call_tool("get_quality_baseline", {})
        first = (await client.call_tool("run_quality_regression", {"limit": 12})).structured_content
        assert first["status"] == "INCONCLUSIVE"
        with pytest.raises(ToolError, match="Not authorized"):
            await client.call_tool(
                "approve_new_baseline",
                {
                    "evaluation_run_id": first["run_id"],
                    "approval_reason": "Reviewed initial run",
                    "admin_token": "nope",
                },
            )
        approved = (
            await client.call_tool(
                "approve_new_baseline",
                {
                    "evaluation_run_id": first["run_id"],
                    "approval_reason": "Reviewed initial run",
                    "admin_token": ADMIN_TOKEN,
                    "approved_by": "tester",
                },
            )
        ).structured_content
        assert approved["approval_status"] == "approved"
        baseline = (await client.call_tool("get_quality_baseline", {})).structured_content
        assert baseline["baseline_id"] == approved["baseline_id"] and baseline["approved_by"] == "tester"
        second = (await client.call_tool("run_quality_regression", {"limit": 12})).structured_content
        # identical configuration: quality metrics are identical; only wall-clock latency may drift
        assert second["status"] in ("PASS", "WARNING") and second["baseline_id"] == approved["baseline_id"]
        assert all("latency" in w for w in second["warnings"]) and second["regressions"] == []
        report = (await client.call_tool("get_regression_report", {"run_id": second["run_id"]})).structured_content
        assert report["status"] == second["status"]
        comparison = (
            await client.call_tool(
                "compare_evaluation_runs", {"baseline_run_id": first["run_id"], "current_run_id": second["run_id"]}
            )
        ).structured_content
        assert comparison["equivalent"] and comparison["regressions"] == []
        metrics = (await client.call_tool("get_rag_metrics", {})).structured_content
        assert metrics["total_runs"] == 2 and metrics["latest"]["run_id"] == second["run_id"]
        experiments = (await client.call_tool("list_experiments", {})).structured_content
        assert experiments["total"] == 0
        evaluated = (
            await client.call_tool(
                "evaluate_retrieval",
                {
                    "question": "How many vacation days do employees get?",
                    "expected_answer": "Employees receive 25 days of paid vacation per year.",
                },
            )
        ).structured_content
        assert evaluated["status"] == "completed" and evaluated["metrics"]["faithfulness"] is not None
        with pytest.raises(ToolError, match="No regression report"):
            await client.call_tool("get_regression_report", {"run_id": "RAG-missing"})


async def test_admin_disabled_when_no_token_configured(tmp_path) -> None:  # type: ignore[no-untyped-def]
    container = Container(make_settings(tmp_path, admin_api_token=None), setup_observability=False)
    async with Client(create_server(lambda: container)) as client:
        with pytest.raises(ToolError, match="Not authorized"):
            await client.call_tool(
                "approve_new_baseline",
                {"evaluation_run_id": "RAG-x", "approval_reason": "a long enough reason", "admin_token": "anything"},
            )


async def test_rate_limit(tmp_path) -> None:  # type: ignore[no-untyped-def]
    container = Container(make_settings(tmp_path, rate_limit_per_minute=2), setup_observability=False)
    async with Client(create_server(lambda: container)) as client:
        await client.call_tool("list_documents", {})
        await client.call_tool("list_documents", {})
        with pytest.raises(ToolError, match="Rate limit"):
            await client.call_tool("list_documents", {})


async def test_unexpected_errors_are_generic(indexed_container: Container, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    from app import operations

    def boom(*_a, **_k):  # type: ignore[no-untyped-def]
        raise RuntimeError("secret connection string postgresql://u:p@h/db")

    monkeypatch.setattr(operations, "list_documents", boom)
    async with Client(create_server(lambda: indexed_container)) as client:
        with pytest.raises(ToolError) as info:
            await client.call_tool("list_documents", {})
    assert "postgresql" not in str(info.value) and "RuntimeError" in str(info.value)
