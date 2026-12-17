# Final Report — RAG-MCP Observability Platform

Every number in this report comes from a command run in this repository on
2026-12-17. Where something was **not** run, the report says so.

## 1. Verification summary

| Check | Command | Result |
|---|---|---|
| Unit + regression + dashboard tests | `pytest -q --cov=app` | **165 passed**, 5 deselected (integration) |
| Coverage (core `app/`, dashboard UI excluded) | same | **95%** (3776 statements, 196 missed) |
| CLI end-to-end (subprocess) | `pytest -m slow` | 1 passed |
| Integration tests vs real services | `pytest -m integration` | 5 **skipped** (no service credentials in this environment) |
| Lint | `ruff check app scripts tests` | All checks passed |
| Format | `ruff format --check app scripts tests` | 97 files already formatted |
| Workflow lint | `actionlint` on the 3 workflows | No findings |
| Docker image | `docker build` (BuildKit, proxy CA secret) | Built; runs as uid 10001 `rag`; no secrets or proxy vars in image |
| Compose stack | `docker compose up -d` | api, mcp, dashboard, qdrant, postgres all **healthy** |
| API in container | `POST /api/rag/query` "What is the uptime SLA for the Enterprise plan?" | "The Enterprise plan guarantees 99.95 percent monthly uptime. [1]", cited `product_pricing_and_sla.md` |
| Admin protection in container | upload without token | HTTP 401 |
| MCP over HTTP in container | fastmcp client → `http://localhost:8765/mcp` | 13 tools listed; `ask_knowledge_base` answered with citation |
| Dashboard in container | `GET /_stcore/health` | 200; all 6 pages render (Streamlit AppTest, empty and populated) |
| Health endpoint | `GET /api/health` | ok, PostgreSQL + Qdrant server; no secrets in response |
| Prod compose | `docker compose -f docker-compose.yml -f docker-compose.prod.yml config` | Valid with secrets set; refuses to render without them (intended) |
| CI quality gate (simulated) | `scripts/run_regression.py` offline, fresh data dir | **INCONCLUSIVE** — "No approved baseline exists", exit 0 |

## 2. Benchmark (real run, offline evaluator, 36 samples)

Source: `data/benchmarks/benchmark-20261217-131742.{json,md}`. Scores come from the
offline heuristic evaluator. They compare configurations against each other and are
not comparable with RAGAS scores.

| Variant | Faithfulness | Answer relevancy | Context precision | Context recall | Answer correctness | Retrieval ms |
|---|---|---|---|---|---|---|
| default | 1.000 | 0.682 | 0.909 | 0.987 | 0.581 | 20.7 |
| chunk-300 | 1.000 | 0.668 | 0.918 | 0.970 | 0.587 | 10.7 |
| chunk-1000 | 1.000 | 0.682 | 0.917 | 1.000 | 0.568 | 16.7 |
| overlap-0 | 1.000 | 0.682 | 0.902 | 1.000 | 0.584 | 21.0 |
| top-k-3 | 1.000 | 0.666 | 0.930 | 0.971 | 0.569 | 9.1 |
| top-k-8 | 1.000 | 0.682 | 0.896 | 1.000 | 0.581 | 30.7 |
| dense-only | 1.000 | 0.665 | 0.894 | 0.987 | 0.572 | 21.1 |
| sparse-only | 1.000 | 0.683 | 0.929 | 0.987 | 0.578 | 7.5 |
| no-reranker | 1.000 | 0.680 | 0.901 | 0.987 | 0.582 | 19.8 |
| hashing-dim-128 | 1.000 | 0.676 | 0.914 | 0.987 | 0.583 | 20.6 |

Faithfulness is 1.000 everywhere because the extractive generator only quotes retrieved
text. That is a property of the offline generator, not evidence about an LLM generator.

## 3. Requirement status

Legend: ✅ verified here · 🟡 implemented, tested with fakes only · ⛔ not done (with reason)

| Requirement | Status | Evidence / note |
|---|---|---|
| Python 3.12+, FastAPI, Pydantic, Uvicorn, FastMCP, Qdrant | ✅ | Tests on 3.13; CI matrix 3.12/3.13 (not yet run on GitHub) |
| Ingestion PDF/TXT/MD/DOCX, validation | ✅ | `tests/unit/test_documents.py` (16 tests) |
| Hybrid retrieval, reranking, citations, exact refusal message | ✅ | `tests/unit/test_rag.py` (28 tests); container query above |
| Prompt-injection defence (retrieved text = untrusted) | ✅ | `app/rag/prompts.py`; injection tests in `test_rag.py` |
| 13 MCP tools | ✅ | `tests/unit/test_mcp.py`; HTTP check against container |
| 12 REST endpoints | ✅ | `tests/unit/test_api.py`; container checks |
| OpenAI provider behind abstraction | 🟡 | Mocked client; no API key here |
| Sentence-Transformers embeddings / cross-encoder | 🟡 | Model download host unreachable from sandbox |
| RAGAS primary evaluator, DeepEval optional | 🟡 | Adapters tested with fake scorers; real runs need an LLM key |
| Dataset ≥ 30 samples, JSON + CSV results | ✅ | 36 samples; `tests/unit/test_evaluation.py` |
| Regression thresholds (0.03/0.03/0.05/0.05/0.05, 20%/25%) | ✅ | `config/quality_thresholds.json`; `test_regression_engine.py` (40 tests) |
| PASS / IMPROVED / WARNING / FAILED / INCONCLUSIVE | ✅ | Same; e.g. 0.90→0.82 faithfulness = FAILED |
| Baselines, experiments, explicit approval only | ✅ | `test_baseline_lifecycle.py`: failed runs cannot be approved, baseline kept after failure |
| OpenTelemetry spans | ✅ | `test_observability.py` (16 tests); spans persisted and shown on dashboard |
| Langfuse | 🟡 | Fail-safe wrapper verified with a fake; not sent to a Langfuse server |
| Structured logging, no secrets/document text | ✅ | Redaction tests; health/MCP responses checked |
| SQLite dev / PostgreSQL prod, Alembic | ✅ | SQLite in tests; PostgreSQL in the compose stack |
| Streamlit + Plotly dashboard, 6 pages, status colours | ✅ | AppTest on all pages; screenshots reviewed |
| Docker + Compose | ✅ | See §4 for how `--build` was exercised |
| GitHub Actions: tests + RAG quality regression | 🟡 | Written and linted; gate simulated locally; not yet executed on GitHub |
| Benchmark script | ✅ | Real results in §2 |
| ≥ 80% coverage | ✅ | 95% |
| README (22 sections), ARCHITECTURE, plan, log, report | ✅ | This repository |
| Approved baseline shipped | ⛔ | Approving a baseline is a maintainer decision; see §5 |

## 4. Deviations and how things were run

- **`docker compose up --build`:** the sandbox's outbound HTTPS goes through a proxy with a private CA. The image was therefore built with `docker build --network host --secret id=ca_bundle,...`, followed by `docker compose up --no-build`. On a normal machine, `docker compose up --build` needs no extra flags, because the CA secret is optional.
- **Qdrant server pinned to v1.20.1:** this matches the 1.20 client. v1.16 was incompatible.
- **Offline defaults:** the hashing embedder, extractive generator and heuristic evaluator are the defaults, so that tests and CI make no paid calls. Setting `OPENAI_API_KEY` and the provider settings switches to the production path.
- **Upload endpoint:** `POST /api/documents/upload` (multipart) was added next to the specified `POST /api/documents/ingest`.

## 5. Baseline status (important)

- **The repository ships with no approved baseline.** Until a maintainer approves one, the PR quality gate reports INCONCLUSIVE (exit 0 by default).
- To approve one:
  1. Evaluate the default configuration on the full dataset.
  2. Run `scripts/approve_baseline.py`, or the protected `approve-baseline.yml` workflow, with the admin token, an approver name and a reason.
  3. Commit `data/baselines/approved_baseline.json`. The README section "16. Baseline management" has the exact commands.
- During development, one baseline was approved in the **local, gitignored** SQLite database to exercise the approval flow. It was never committed. That database exists only in the build sandbox.
- A later attempt by the agent to approve a shippable baseline was blocked by the session's permission policy, and was not retried.

## 6. Known limitations

- Real external services have not been exercised end to end: OpenAI, RAGAS or DeepEval with an LLM, Sentence-Transformers, the cross-encoder, Langfuse, and OTLP export. Opt-in integration tests are provided in `tests/integration/`.
- The offline answer-correctness and relevancy heuristics are lexical. Use RAGAS for real quality numbers.
- At pytest interpreter shutdown there are still ResourceWarnings from containers cached by dashboard AppTest. They do not affect results.
- The rate limiter is in-process, so each API replica has its own limits.
- The production compose override was validated, but not started.
