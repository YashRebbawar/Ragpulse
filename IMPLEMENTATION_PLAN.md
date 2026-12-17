# Implementation Plan — RAG-MCP Observability Platform

This plan tracks milestones and their verified status. A box is ticked only after
the item was executed and checked in this repository (see `DEVELOPMENT_LOG.md`
for evidence and `FINAL_REPORT.md` for the final verification run).

Legend: `[x]` executed and verified here · `[~]` implemented and tested with
fakes/mocks only, never run against the real external service · `[ ]` open.

## Environment findings (Phase 1)

| Item | Finding | Decision |
|---|---|---|
| Python | 3.13 available (3.12+ required) | Target `>=3.12`, CI on 3.12 |
| FastMCP | 4.2.x (`fastmcp` package, MCP SDK 2.x) | Use `FastMCP` + `@mcp.tool`, in-memory `Client` for tests |
| RAGAS | 0.4.4 — `ragas.metrics.collections` is the current (non-deprecated) metric API with `ascore()` | Use collections metrics + `llm_factory`/`embedding_factory` |
| DeepEval | 4.3.x — `FaithfulnessMetric`, `Contextual*Metric`, `LLMTestCase` | Optional adapter, lazy import |
| Qdrant | client 1.20 — local mode (`:memory:`/path) supports dense+sparse, IDF modifier, RRF fusion | Hybrid retrieval inside Qdrant; server via Docker |
| Langfuse | 5.x — OTel-based SDK (`start_as_current_observation`, `create_score`) | Wrapper with isolated tracer provider; no-op when unconfigured |
| Sentence Transformers | Needs model download from Hugging Face (not reachable from the build sandbox) | Optional extra; deterministic `hashing` embedder for offline/CI |
| OpenAI | No key in the build sandbox | Implemented; offline `extractive` generator for CI/tests |
| Docker | Daemon startable in sandbox | Validate `docker compose` build/up |

## Milestones

### Phase 1 — Discovery & planning
- [x] Inspect workspace (empty repository)
- [x] Verify library versions and current APIs
- [x] Architecture + plan documents

### Phase 2 — Foundation
- [x] Centralised settings (`app/config.py`, pydantic-settings)
- [x] Structured JSON logging with secret redaction
- [x] SQLAlchemy models (SQLite / PostgreSQL) + Alembic migration
- [x] Qdrant vector store wrapper
- [x] Document processing (PDF, DOCX, TXT, Markdown) with path/size validation

### Phase 3 — RAG engine
- [x] Chunking with overlap and page tracking
- [x] Hashing embedding provider (offline default)
- [~] Sentence-transformers and OpenAI embedding providers (no model download / API key in the build sandbox)
- [x] Dense, sparse and hybrid (RRF) retrieval, metadata filters, thresholds
- [x] Lexical reranker, dedup, relevance filtering
- [~] Cross-encoder reranker (needs a Hugging Face model download)
- [x] Prompt-injection-aware context assembly
- [x] Offline extractive generation with citations and insufficient-evidence refusal
- [~] OpenAI generation provider (mocked client in tests; no API key here)

### Phase 4 — MCP server
- [x] FastMCP server with 13 tools, Pydantic I/O, pagination, token-protected approval

### Phase 5 — Evaluation
- [x] Common evaluator interface and offline-heuristic evaluator
- [~] RAGAS (primary) and DeepEval (optional) adapters — exercised with fake scorers; real runs need an LLM key
- [x] 36-sample evaluation dataset over the bundled knowledge base
- [x] Persistence to DB + JSON/CSV results

### Phase 6 — Regression engine
- [x] Baseline management with explicit approval
- [x] Configuration fingerprinting, dataset compatibility checks
- [x] Metric comparison with paired bootstrap confidence intervals
- [x] Five-state classification and quality gate exit codes
- [x] Markdown/JSON regression reports, experiment tracking

### Phase 7 — Observability
- [x] OpenTelemetry tracing (OTLP optional) + span persistence for the dashboard
- [~] Langfuse integration (fail-safe; verified against an in-process fake, not a Langfuse server)

### Phase 8 — Dashboard
- [x] Streamlit multipage dashboard (6 pages) on real stored data

### Phase 9 — API
- [x] FastAPI routes, bearer-token admin auth, rate limiting, health checks

### Phase 10 — Testing
- [x] Unit, MCP, API, evaluation, regression, observability tests (mocked LLMs)
- [x] Coverage report

### Phase 11 — Deployment
- [x] Dockerfile, docker-compose (dev) — image built, all 5 services healthy, API/MCP/dashboard checked end to end
- [x] Production override validated with `docker compose config` (not started)
- [~] OTel collector profile (config written; profile not started here)
- [x] GitHub Actions workflows written and validated with actionlint; quality gate simulated locally
- [ ] Workflows executed on GitHub (first run happens on push/PR)

### Phase 12 — Final review
- [x] FINAL_REPORT.md with verified results
- [ ] First approved baseline — a maintainer action (see README §16 "Baseline management"); intentionally not done by the agent

## Resuming work

1. `python -m venv .venv && . .venv/bin/activate && pip install -e ".[dev,eval]"`
2. `pytest` — must stay green.
3. Read `DEVELOPMENT_LOG.md` "Known issues" before starting new work.
