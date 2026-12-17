"""FastAPI endpoint tests (TestClient, offline container)."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from app.main import create_app
from app.rag.prompts import INSUFFICIENT_EVIDENCE_MESSAGE
from app.services import Container
from tests.conftest import ADMIN_TOKEN, make_settings

AUTH = {"Authorization": f"Bearer {ADMIN_TOKEN}"}


@pytest.fixture
def client(indexed_container: Container):  # type: ignore[no-untyped-def]
    with TestClient(create_app(lambda: indexed_container)) as c:
        yield c


def test_health(client: TestClient) -> None:
    r = client.get("/api/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok" and body["checks"]["database"]["ok"] and body["checks"]["qdrant"]["ok"]
    assert "X-Trace-Id" in r.headers and float(r.headers["X-Response-Time-Ms"]) >= 0
    assert ADMIN_TOKEN not in r.text


def test_query_with_citations_and_refusal(client: TestClient) -> None:
    r = client.post("/api/rag/query", json={"question": "How many vacation days do employees get?"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert "25" in body["answer"] and body["citations"] and body["latency"]["total_ms"] > 0
    assert body["model"]["embedding_model"] == "hashing-v1"
    r = client.post("/api/rag/query", json={"question": "Who won the 1998 football world cup?"})
    assert r.json()["answer"] == INSUFFICIENT_EVIDENCE_MESSAGE and r.json()["citations"] == []


def test_search_validation(client: TestClient) -> None:
    assert client.post("/api/rag/search", json={"query": ""}).status_code == 422
    assert client.post("/api/rag/search", json={"query": "x", "unknown": 1}).status_code == 422
    assert client.post("/api/rag/search", json={"query": "x", "metadata_filter": {"a b": 1}}).status_code == 400
    r = client.post("/api/rag/search", json={"query": "incident severity levels", "top_k": 2})
    assert r.status_code == 200 and len(r.json()["results"]) == 2


def test_documents(client: TestClient) -> None:
    listing = client.get("/api/documents", params={"limit": 5}).json()
    assert listing["total"] == 8 and len(listing["documents"]) == 5
    doc_id = listing["documents"][0]["document_id"]
    assert client.get(f"/api/documents/{doc_id}").json()["document_id"] == doc_id
    missing = client.get("/api/documents/DOC-nope")
    assert missing.status_code == 404 and "not found" in missing.json()["detail"]
    assert client.get("/api/documents", params={"limit": 0}).status_code == 422


def test_admin_endpoints_require_token(client: TestClient) -> None:
    for path, payload in [
        ("/api/documents/ingest", {"path": "security_policy.md"}),
        ("/api/evaluation/run", {"limit": 3}),
        ("/api/regression/run", {"limit": 3}),
        ("/api/experiments", {"name": "x", "configuration": {"top_k": 3}}),
    ]:
        r = client.post(path, json=payload)
        assert r.status_code == 401, path
        assert r.headers["WWW-Authenticate"] == "Bearer"
        assert client.post(path, json=payload, headers={"Authorization": "Bearer wrong"}).status_code == 401


def test_ingest_and_upload(client: TestClient) -> None:
    r = client.post("/api/documents/ingest", json={"path": "security_policy.md"}, headers=AUTH)
    assert r.status_code == 200 and r.json()["status"] == "duplicate"
    r = client.post("/api/documents/ingest", json={"path": "../secrets.txt"}, headers=AUTH)
    assert r.json()["status"] == "rejected"
    content = b"# Travel policy\n\nEmployees may book economy flights for trips shorter than six hours.\n"
    r = client.post("/api/documents/upload", headers=AUTH, files={"file": ("../../travel policy.md", content)})
    assert r.status_code == 200, r.text
    assert r.json()["status"] == "indexed" and r.json()["filename"] == "travel_policy.md"
    bad = client.post("/api/documents/upload", headers=AUTH, files={"file": ("malware.exe", b"MZ...")})
    assert bad.status_code == 415
    fake_pdf = client.post("/api/documents/upload", headers=AUTH, files={"file": ("x.pdf", b"not really a pdf")})
    assert fake_pdf.json()["status"] == "rejected"


def test_evaluation_regression_and_baseline_flow(client: TestClient) -> None:
    run = client.post("/api/evaluation/run", json={"limit": 12}, headers=AUTH)
    assert run.status_code == 200, run.text
    run_id = run.json()["run_id"]
    assert run.json()["status"] == "completed" and run.json()["metrics"]["faithfulness"] is not None
    results = client.get("/api/evaluation/results").json()
    assert results["latest"]["run_id"] == run_id and results["total_runs"] == 1
    assert client.get("/api/regression/baselines").json()["baselines"] == []

    denied = client.post(
        "/api/regression/approve-baseline",
        json={"evaluation_run_id": run_id, "approval_reason": "reviewed and accepted"},
    )
    assert denied.status_code == 401
    short = client.post(
        "/api/regression/approve-baseline", headers=AUTH, json={"evaluation_run_id": run_id, "approval_reason": "ok"}
    )
    assert short.status_code == 422
    approved = client.post(
        "/api/regression/approve-baseline",
        headers=AUTH,
        json={"evaluation_run_id": run_id, "approval_reason": "reviewed and accepted", "approved_by": "qa"},
    )
    assert approved.status_code == 200, approved.text
    baseline_id = approved.json()["baseline_id"]
    again = client.post(
        "/api/regression/approve-baseline",
        headers=AUTH,
        json={"evaluation_run_id": run_id, "approval_reason": "reviewed and accepted"},
    )
    assert again.status_code == 409

    degraded = client.post(
        "/api/regression/run",
        headers=AUTH,
        json={"limit": 12, "configuration": {"top_k": 1, "chunk_size": 200, "chunk_overlap": 20}},
    )
    assert degraded.status_code == 200, degraded.text
    body = degraded.json()
    assert body["baseline_id"] == baseline_id and body["status"] in ("FAILED", "WARNING")
    assert body["config_changes"]["top_k"] == {"baseline": 5, "current": 1}
    report = client.get(f"/api/regression/reports/{body['run_id']}")
    assert report.status_code == 200 and report.json()["status"] == body["status"]
    assert client.get("/api/regression/reports/RAG-none").status_code == 404
    assert client.get(f"/api/regression/baselines/{baseline_id}").json()["run_id"] == run_id
    cmp = client.post("/api/regression/compare", json={"baseline_run_id": run_id, "current_run_id": body["run_id"]})
    assert cmp.status_code == 200 and cmp.json()["config_changes"]
    # the baseline was not replaced by the regression run
    assert client.get("/api/regression/baselines").json()["active"]["baseline_id"] == baseline_id


def test_experiments(client: TestClient) -> None:
    r = client.post(
        "/api/experiments", headers=AUTH, json={"name": "top-k 3", "configuration": {"top_k": 3}, "limit": 10}
    )
    assert r.status_code == 200, r.text
    exp = r.json()
    assert exp["status"] == "completed" and exp["run_id"] and not exp["is_baseline"]
    assert exp["config_overrides"] == {"top_k": 3}
    listing = client.get("/api/experiments").json()
    assert listing["total"] == 1 and listing["experiments"][0]["experiment_id"] == exp["experiment_id"]
    bad = client.post("/api/experiments", headers=AUTH, json={"name": "bad", "configuration": {"nope": 1}})
    assert bad.status_code == 400


def test_rate_limiting(tmp_path) -> None:  # type: ignore[no-untyped-def]
    container = Container(make_settings(tmp_path, rate_limit_per_minute=3), setup_observability=False)
    with TestClient(create_app(lambda: container)) as c:
        codes = [c.get("/api/documents").status_code for _ in range(4)]
    assert codes[:3] == [200, 200, 200] and codes[3] == 429


def test_admin_disabled_without_configured_token(tmp_path) -> None:  # type: ignore[no-untyped-def]
    container = Container(make_settings(tmp_path, admin_api_token=None), setup_observability=False)
    with TestClient(create_app(lambda: container)) as c:
        r = c.post("/api/evaluation/run", json={"limit": 1}, headers={"Authorization": "Bearer anything"})
    assert r.status_code == 401 and "disabled" in r.json()["detail"].lower()
