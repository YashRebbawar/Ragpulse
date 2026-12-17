# RAG-MCP Observability Platform

A retrieval-augmented generation (RAG) service exposed as an **MCP server**, a **FastAPI** API and a
**Streamlit** dashboard. It answers questions over your documents with citations. It also measures
answer quality (RAGAS, plus an optional DeepEval adapter), and it **blocks quality regressions in CI**
by comparing every change against an explicitly approved baseline. Every stage is traced with
OpenTelemetry, with optional Langfuse support.

> Everything runs offline by default (hashing embeddings, an extractive answer generator, an offline
> evaluator, embedded Qdrant and SQLite), so you can install, test and use it without API keys.
> Configure OpenAI to switch to an LLM generator and real RAGAS scores.

## Contents

1. [Project overview](#1-project-overview)
2. [Architecture](#2-architecture)
3. [Technology stack](#3-technology-stack)
4. [Installation](#4-installation)
5. [Environment configuration](#5-environment-configuration)
6. [Document ingestion](#6-document-ingestion)
7. [Querying](#7-querying)
8. [MCP server configuration](#8-mcp-server-configuration)
9. [Claude Desktop integration](#9-claude-desktop-integration)
10. [Example MCP tool calls](#10-example-mcp-tool-calls)
11. [RAGAS evaluation](#11-ragas-evaluation)
12. [DeepEval (optional)](#12-deepeval-optional)
13. [Langfuse](#13-langfuse)
14. [OpenTelemetry](#14-opentelemetry)
15. [Regression testing](#15-regression-testing)
16. [Baseline management](#16-baseline-management)
17. [Experiment tracking](#17-experiment-tracking)
18. [Dashboard](#18-dashboard)
19. [Docker deployment](#19-docker-deployment)
20. [Testing](#20-testing)
21. [Benchmarking](#21-benchmarking)
22. [Known limitations](#22-known-limitations)

---

## 1. Project overview

| Capability | What it does |
|---|---|
| Ingestion | PDF, TXT, Markdown and DOCX files. Validates them, extracts and cleans text, splits it into overlapping sentence-aware chunks, embeds them and indexes them in Qdrant. Detects duplicates by content hash and tracks status. Blocks path traversal. |
| Retrieval | Dense, sparse (BM25-style) or hybrid search with reciprocal-rank fusion, plus top-k, a score threshold, metadata filters, reranking, near-duplicate removal and relevance filtering. |
| Answering | Grounded answers that cite sources as `[n]`. When the evidence is weak, it returns exactly *"I could not find sufficient supporting information in the indexed documents."* It treats retrieved text as untrusted and flags prompt-injection attempts. |
| Interfaces | 13 MCP tools (stdio or HTTP), a REST API and a six-page dashboard. |
| Evaluation | RAGAS (faithfulness, answer relevancy, context precision, context recall, answer correctness), a DeepEval adapter and a deterministic offline evaluator. The bundled dataset has 36 samples. Results are written to the database, JSON, CSV and Markdown. |
| Regression engine | Approved baselines, configurable thresholds, paired-bootstrap significance tests, equivalence checks (dataset and evaluator), PASS / IMPROVED / WARNING / FAILED / INCONCLUSIVE verdicts, reports with likely causes, and experiments. |
| Observability | OpenTelemetry spans for every stage, persisted for the dashboard and exportable over OTLP. Optional Langfuse traces and scores. JSON logs with secret redaction. |

The bundled corpus (`data/documents/`) describes a fictional company, *Helios Analytics*, across eight
documents in all four supported formats. One document (`vendor_notes.md`) deliberately contains a
prompt-injection line, so you can see the defence work.

## 2. Architecture

```mermaid
flowchart LR
    subgraph Clients
        CD[Claude Desktop / MCP clients]
        HTTP[REST clients]
        UI[Streamlit dashboard]
        CI[GitHub Actions]
    end
    subgraph Interfaces
        MCP[FastMCP server<br/>13 tools]
        API[FastAPI<br/>/api/*]
        CLI[scripts/*.py]
    end
    OPS[app/operations.py<br/>shared use-cases + auth + validation]
    subgraph RAG
        ING[Ingestion<br/>extract → clean → chunk]
        EMB[Embeddings<br/>hashing / ST / OpenAI]
        RET[Retriever<br/>dense+sparse RRF → rerank → filter]
        GEN[Generator<br/>OpenAI / extractive]
    end
    subgraph Quality
        EVAL[Evaluators<br/>RAGAS / DeepEval / offline]
        REG[Regression engine<br/>compare → classify → report]
        BASE[Baseline manager<br/>explicit approval]
        EXP[Experiment tracker]
    end
    QD[(Qdrant)]
    DB[(SQLite / PostgreSQL)]
    OTEL[[OpenTelemetry<br/>DB exporter · OTLP]]
    LF[[Langfuse]]

    CD --> MCP
    HTTP --> API
    CI --> CLI
    MCP & API & CLI --> OPS
    UI --> DB
    OPS --> ING & RET & EVAL & REG & BASE & EXP
    ING --> EMB --> QD
    RET --> QD
    RET --> GEN
    EVAL --> RET
    REG --> BASE
    ING & EVAL & REG & BASE & EXP --> DB
    RAG -.spans.-> OTEL
    Quality -.spans.-> OTEL
    GEN -.traces/scores.-> LF
```

Read [ARCHITECTURE.md](ARCHITECTURE.md) for the component design, data model, request flow and design
decisions.

## 3. Technology stack

| Area | Choice |
|---|---|
| Language | Python 3.12+ (tested on 3.13) |
| MCP | FastMCP 4.2 |
| API | FastAPI, Pydantic v2, Uvicorn |
| Vector database | Qdrant: embedded local mode, or a server in Docker |
| Embeddings | Modular: deterministic hashing (default, offline), Sentence Transformers, OpenAI |
| LLM | OpenAI behind a provider interface, plus an offline extractive generator |
| Evaluation | RAGAS 0.4 (primary), DeepEval 4.3 (optional), offline heuristic evaluator |
| Database | SQLAlchemy 2 and Alembic. SQLite in development, PostgreSQL in production |
| Observability | OpenTelemetry SDK with OTLP/HTTP, Langfuse 5, structured JSON logging |
| Dashboard | Streamlit and Plotly |
| Tests and quality | Pytest, pytest-cov, ruff |
| Deployment | Docker, Docker Compose, GitHub Actions |

## 4. Installation

```bash
git clone <your-fork-url> ragpulse
```

```bash
cd ragpulse
```

```bash
python -m venv .venv
```

```bash
source .venv/bin/activate
```

```bash
pip install -r requirements.txt
```

```bash
pip install -e ".[dev]"
```

Optional extras: `pip install -e ".[ml]"` installs Sentence Transformers (it downloads models from
Hugging Face on first use). The `eval` extra (`ragas`, `deepeval`) is already in `requirements.txt`.

Index the bundled documents and ask a question:

```bash
python scripts/ingest.py
```

```bash
uvicorn app.main:app --port 8000
```

```bash
curl -s localhost:8000/api/rag/query -H 'content-type: application/json' -d '{"question":"How many vacation days do employees get?"}'
```

## 5. Environment configuration

Settings come from environment variables or a `.env` file (copy [`.env.example`](.env.example)).
Every setting has a safe default. The ones you are most likely to change:

| Variable | Default | Meaning |
|---|---|---|
| `DATABASE_URL` | *(SQLite in `DATA_DIR`)* | e.g. `postgresql+psycopg://user:pass@host/db` |
| `QDRANT_URL` / `QDRANT_API_KEY` | *(embedded)* | Qdrant server URL and key |
| `EMBEDDING_PROVIDER` / `EMBEDDING_MODEL` | `hashing` / `hashing-v1` | `sentence-transformers` or `openai` |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | 600 / 120 | Characters |
| `RETRIEVAL_STRATEGY` | `hybrid` | `dense`, `sparse` or `hybrid` |
| `TOP_K`, `SIMILARITY_THRESHOLD`, `MIN_RELEVANCE_SCORE` | 5, 0.0, 0.05 | Retrieval controls |
| `RERANKER` | `lexical` | `none`, `lexical` or `cross-encoder` |
| `LLM_PROVIDER` / `LLM_MODEL` / `OPENAI_API_KEY` | `extractive` / `gpt-4o-mini` / – | Set `LLM_PROVIDER=openai` and add a key for LLM answers |
| `EVALUATOR` | `offline` | `ragas` or `deepeval` (both need `OPENAI_API_KEY`) |
| `ADMIN_API_TOKEN` | – | Required for admin operations. When empty, they are disabled |
| `OTEL_EXPORTER_OTLP_ENDPOINT` | – | e.g. `http://localhost:4318` |
| `LANGFUSE_PUBLIC_KEY` / `LANGFUSE_SECRET_KEY` / `LANGFUSE_HOST` | – | Enable Langfuse |

Secrets are typed as `SecretStr`. They are never logged and never returned by the API, the MCP tools
or the dashboard. Log records pass through a redactor that masks keys, tokens, `Bearer` headers and
database URL passwords.

## 6. Document ingestion

Supported file types: `.pdf`, `.txt`, `.md`, `.markdown` and `.docx`, up to `MAX_FILE_SIZE_MB` (20 by
default). Ingestion only reads files inside `DOCUMENTS_DIR` or `UPLOAD_DIR`. It resolves symlinks and
rejects `../` paths, and it checks file contents against the extension (PDF and DOCX magic bytes).

```bash
python scripts/ingest.py
```

```bash
python scripts/ingest.py --path security_policy.md --metadata team=security tier=internal
```

```bash
curl -s -X POST localhost:8000/api/documents/upload -H "Authorization: Bearer $ADMIN_API_TOKEN" -F file=@my-handbook.pdf
```

Each document gets an ID derived from its content hash and the collection name. Ingesting unchanged
content again returns `duplicate`. If a file's content changes, its old chunks are replaced. Every
attempt is recorded with one of the statuses `indexed`, `duplicate`, `failed` or `rejected`. Each
chunking or embedding configuration writes to its own Qdrant collection, named from a fingerprint of
that configuration, so experiments never corrupt the main index.

## 7. Querying

```bash
curl -s localhost:8000/api/rag/query -H 'content-type: application/json' -d '{"question": "What monthly uptime does the Enterprise plan guarantee?", "top_k": 5}'
```

The response contains `answer`, `citations` (file, page and score for each `[n]`),
`insufficient_evidence`, the retrieved chunks, latency per stage, token usage, model information and
the trace ID. `POST /api/rag/search` returns only the ranked chunks, and it accepts
`metadata_filter`, for example `{"document_type": "markdown"}`, `{"metadata.team": ["security", "it"]}`
or a range such as `{"page_number": {"gte": 2}}`.

| Endpoint | Auth | Purpose |
|---|---|---|
| `GET /api/health` | – | Database, Qdrant, LLM, evaluator, Langfuse and tracing status |
| `GET /api/documents`, `GET /api/documents/{id}` | – | Paginated listing and metadata |
| `POST /api/documents/ingest`, `POST /api/documents/upload` | admin | Ingest a file from the documents directory, or upload one |
| `POST /api/rag/query`, `POST /api/rag/search` | – | Answer or search |
| `POST /api/evaluation/run` | admin | Run an evaluation |
| `POST /api/evaluation/retrieval` | – | Evaluate one question |
| `GET /api/evaluation/results` | – | Latest run and history |
| `POST /api/regression/run` | admin | Evaluate and gate against the baseline |
| `GET /api/regression/baselines[/{id}]` | – | Active baseline and history |
| `GET /api/regression/reports/{run_id}` | – | Stored regression report |
| `POST /api/regression/compare` | – | Compare two runs ad hoc |
| `POST /api/regression/approve-baseline` | admin | Explicit approval with a reason |
| `GET /api/experiments`, `POST /api/experiments` | – / admin | List experiments, or run one |

Admin endpoints need `Authorization: Bearer <ADMIN_API_TOKEN>`. Requests are rate-limited
(`RATE_LIMIT_PER_MINUTE`) and time out after `REQUEST_TIMEOUT_SECONDS`. Every response carries the
`X-Trace-Id` and `X-Response-Time-Ms` headers. Interactive documentation is served at `/docs`.

## 8. MCP server configuration

```bash
python -m app.mcp.server
```

```bash
python -m app.mcp.server --transport http --host 127.0.0.1 --port 8765
```

The first command serves over stdio, which is what Claude Desktop uses. The second serves streamable
HTTP at `http://127.0.0.1:8765/mcp`. After `pip install -e .`, the `rag-mcp` console script does the
same thing. The server reads the same settings as the API.

| Tool | Purpose |
|---|---|
| `search_documents` | Ranked chunks. Supports filters and pagination (`offset`, `top_k`) |
| `ask_knowledge_base` | Grounded answer with citations, or the insufficient-evidence message |
| `get_document_metadata` / `list_documents` | Document inventory (paginated) |
| `ingest_document` | Ingest a file from the documents directory (traversal-safe) |
| `evaluate_retrieval` | Score one question against an expected answer |
| `get_rag_metrics` | Latest evaluation and history |
| `run_quality_regression` | Evaluate the current or overridden configuration and gate it |
| `get_quality_baseline` | Active baseline, or a given one |
| `compare_evaluation_runs` | Metric-by-metric comparison of two runs |
| `get_regression_report` | Stored report for a run |
| `list_experiments` | Experiments (paginated) |
| `approve_new_baseline` | **Admin**: needs `admin_token`, a reason (at least 10 characters) and an approver. Never automatic |

Tools validate their inputs with Pydantic and return structured output with a JSON schema. Errors
come back as MCP tool errors. Unexpected failures return a generic message, so internal details and
secrets never leak.

## 9. Claude Desktop integration

Add the server to `claude_desktop_config.json` (on macOS:
`~/Library/Application Support/Claude/claude_desktop_config.json`), using absolute paths:

```json
{
  "mcpServers": {
    "rag-knowledge-base": {
      "command": "/absolute/path/to/ragpulse/.venv/bin/rag-mcp",
      "env": {
        "DATA_DIR": "/absolute/path/to/ragpulse/data",
        "DOCUMENTS_DIR": "/absolute/path/to/ragpulse/data/documents",
        "LOG_LEVEL": "WARNING"
      }
    }
  }
}
```

Run `python scripts/ingest.py` once, with the same `DATA_DIR`, then restart Claude Desktop. Logs go to
stderr, so they never corrupt the stdio protocol. To use the Docker stack instead, connect an
HTTP-capable MCP client to `http://localhost:8765/mcp`.

## 10. Example MCP tool calls

```jsonc
// ask_knowledge_base
{"question": "How many vacation days do employees get?", "top_k": 5}
// →
{
  "answer": "Full-time employees receive 25 days of paid vacation per calendar year ... [1]",
  "insufficient_evidence": false,
  "citations": [{"number": 1, "filename": "employee_handbook.txt", "page_number": null, "score": 1.0, "...": "..."}],
  "latency": {"retrieval_ms": 14.2, "generation_ms": 0.8, "total_ms": 16.1},
  "model": {"llm_model": "extractive-v1", "embedding_model": "hashing-v1", "prompt_version": "rag-answer-v1"},
  "trace_id": "4bf9..."
}

// search_documents with a metadata filter and pagination
{"query": "incident severity levels", "top_k": 3, "offset": 0, "metadata_filter": {"document_type": "markdown"}}

// run_quality_regression: try a configuration without changing the deployment
{"configuration": {"top_k": 1, "chunk_size": 200, "chunk_overlap": 20}}
// → {"status": "FAILED", "regressions": ["answer_relevancy: 0.6681 -> 0.4304 ...", "..."],
//    "config_changes": {"top_k": {"baseline": 5, "current": 1}, "...": "..."}, "...": "..."}

// approve_new_baseline: explicit and authorised
{"evaluation_run_id": "RAG-<timestamp>-<id>", "approval_reason": "Reviewed: new hybrid config",
 "approved_by": "jane.doe", "admin_token": "<ADMIN_API_TOKEN>"}
```

(Numbers in these examples are illustrative of the shape. Measured results are in §21.)

## 11. RAGAS evaluation

The dataset in `data/evaluation/eval_dataset.json` (version 1.0.0) has 36 samples: factual (12),
contextual (6), multi-chunk (6), unanswerable/insufficient-evidence (5), multi-document (4) and
ambiguous (3). Each sample has a question, a reference answer, reference contexts and its source
documents.

```bash
EVALUATOR=ragas OPENAI_API_KEY=sk-... python scripts/evaluate.py
```

```bash
python scripts/evaluate.py --evaluator offline --limit 12 --set top_k=3
```

The RAGAS adapter uses the current `ragas.metrics.collections` API: Faithfulness, AnswerRelevancy,
ContextPrecision (with reference), ContextRecall and AnswerCorrectness. The evaluator models are
`EVAL_LLM_MODEL` and `EVAL_EMBEDDING_MODEL`. Scoring runs concurrently (`EVAL_CONCURRENCY`).

**Failures are not scores.** A metric that raises an error or returns NaN is recorded as an error for
that sample and excluded from the mean. A run where every metric fails is marked `failed` and gets no
metrics. A partially failed run is marked `partial`. Context metrics are *not applicable* to
unanswerable questions, so they are skipped there rather than counted as zero.

Each run writes `data/results/<run_id>.json`, `.csv` and `.md`, and stores the run, its configuration
snapshot and fingerprint, the dataset hash, the git commit, aggregate metrics, per-sample scores,
latency and tokens in the database.

The **offline evaluator** (the default) is a deterministic heuristic based on token overlap. It is not
RAGAS. Use it for CI and development without API costs. The regression engine never compares
offline-evaluator runs with RAGAS runs: it reports them as non-equivalent.

## 12. DeepEval (optional)

```bash
python scripts/evaluate.py --evaluator deepeval
```

This needs `OPENAI_API_KEY`. The adapter maps DeepEval's Faithfulness, AnswerRelevancy,
ContextualPrecision, ContextualRecall and ContextualRelevancy metrics, plus a GEval
answer-correctness metric, onto the same result model. DeepEval scores are only comparable with other
DeepEval runs.

## 13. Langfuse

Set `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY` and `LANGFUSE_HOST`. Each RAG request then becomes a
Langfuse trace (`rag-request` → `retrieval` → `generation`, with model, token usage and latency).
Evaluation runs attach per-sample scores to those traces, and baseline approvals and regression
verdicts are recorded as events. The client is fail-safe: if Langfuse is unreachable or misconfigured,
it logs a warning and never breaks a request. It uses its own tracer provider, so the platform's
OpenTelemetry pipeline is unaffected.

## 14. OpenTelemetry

The platform emits these spans: `mcp.tool`, `http.request`, `ingestion.document`,
`ingestion.chunking`, `embedding.generate`, `embedding.query`, `vectorstore.upsert`,
`vectorstore.query`, `rag.request`, `rag.retrieval`, `rag.rerank`, `rag.context_assembly`,
`llm.generation`, `evaluation.run`, `evaluation.scoring`, `regression.detection` and
`regression.baseline_approval`. Span attributes are redacted and never contain document text or
secrets. Spans are:

- persisted to the database (`PERSIST_SPANS=true`) for the dashboard's latency and trace views
- exported over OTLP/HTTP when `OTEL_EXPORTER_OTLP_ENDPOINT` is set

```bash
docker compose --profile observability up --build
```

```bash
docker compose logs -f otel-collector
```

The first command starts a collector that prints spans. Edit `docker/otel-collector-config.yaml` to
forward spans to Jaeger, Tempo, Honeycomb, Datadog or any other OTLP backend.

## 15. Regression testing

```bash
python scripts/run_regression.py
```

```bash
python scripts/run_regression.py --set chunk_size=1000 top_k=3
```

```bash
python scripts/run_regression.py --run-id RAG-... --fail-on-inconclusive
```

The first command evaluates the current configuration and gates it. The second tries a change
without deploying it. The third gates an existing run.

How a run is classified:

1. **INCONCLUSIVE** if the evaluation failed, if there is no baseline, if the dataset (hash or
   version) or the evaluator or evaluator models differ, if there are fewer than `min_samples`
   samples, if too many observations are missing, or if a critical metric is missing.
2. **FAILED** if any critical metric degraded beyond its threshold *and* the degradation is
   statistically significant (a 95 % paired-bootstrap confidence interval that excludes zero). A good
   aggregate score never hides this.
3. **WARNING** if a metric is approaching its threshold, if it breached the threshold without
   significance, or if a non-critical metric (for example latency) regressed.
4. **IMPROVED** if the weighted quality score rose by at least `improvement_margin` with no warnings.
   Otherwise the run is **PASS**.

Thresholds live in [`config/quality_thresholds.json`](config/quality_thresholds.json):

| Metric | Max degradation | Mode | Critical |
|---|---|---|---|
| faithfulness | 0.03 | absolute | yes |
| answer_relevancy | 0.03 | absolute | yes |
| context_precision | 0.05 | absolute | yes |
| context_recall | 0.05 | absolute | yes |
| answer_correctness | 0.05 | absolute | yes |
| retrieval_latency_ms | 20 % | relative | no |
| generation_latency_ms | 25 % | relative | no |
| total_tokens | 30 % | relative | no |

Latency metrics have a noise floor, so a change of a few milliseconds doesn't count. Reports go to
`data/regression_reports/<run_id>.json` and `.md`. They include a metric table with confidence
intervals, the configuration diff, likely causes (for example *"Chunk size changed (600 → 1200)"*)
and recommendations.

Exit codes for CI: `0` means PASS, IMPROVED or WARNING. `1` means FAILED. `2` means INCONCLUSIVE
(with `--fail-on-inconclusive`). `3` means the evaluation could not run, which is not a quality
result. `4` means WARNING (with `--fail-on-warning`).

**CI** ([`.github/workflows/rag-quality-regression.yml`](.github/workflows/rag-quality-regression.yml))
runs on pull requests that touch the RAG, evaluation or regression code, the configuration, the
documents, the dataset or the baseline. By default it uses the offline evaluator, so it is
deterministic and free. You can trigger it manually to run real RAGAS when the `OPENAI_API_KEY`
secret is set. If that secret is missing, the real-LLM run is reported as **skipped**, never as passed.
Reports are uploaded as artifacts.

## 16. Baseline management

A baseline records: the evaluation run ID, timestamps, approver and reason, the full configuration
and its fingerprint (embedding model, chunking, retrieval, reranker, LLM, prompt version and
evaluator models), the dataset version and hash, the evaluator, the git commit, aggregate metrics and
per-sample scores (for paired statistics).

**Baselines are never created or replaced automatically.** An approval requires:

- a completed or partial run that has metrics (failed runs are refused)
- an approver identity and a reason of at least 10 characters
- the admin token (API, MCP or CLI)
- `allow_regressed=true` if that run FAILED the gate, so the trade-off is an explicit, documented
  decision

The previous baseline is marked `superseded`, and its history is kept. The active baseline is also
written to `data/baselines/approved_baseline.json`. When that file is committed, CI and fresh
environments import it automatically.

```bash
python scripts/evaluate.py
```

```bash
python scripts/approve_baseline.py --run-id RAG-... --approved-by "Jane Doe" --reason "Reviewed new chunking; better recall" --token "$ADMIN_API_TOKEN"
```

In GitHub, the **approve-baseline** workflow runs only when triggered manually, under the
`baseline-approval` environment. Configure that environment with required reviewers. The workflow
uploads the new baseline as an artifact and does not push. You commit it through a pull request,
and CODEOWNERS protects `data/baselines/`.

> This repository ships **without** an approved baseline. Approving one is a maintainer decision, so
> the CI gate reports INCONCLUSIVE until you approve the first one. See
> [`data/baselines/README.md`](data/baselines/README.md).

## 17. Experiment tracking

An experiment evaluates a configuration variant without touching the deployment or the baseline:

```bash
curl -s -X POST localhost:8000/api/experiments -H "Authorization: Bearer $ADMIN_API_TOKEN" -H 'content-type: application/json' -d '{"name": "top-k 3", "configuration": {"top_k": 3}}'
```

The settings you can vary are chunk size and overlap, embedding provider, model and dimensions,
retrieval strategy, top-k, candidate multiplier, thresholds, reranker, LLM model and prompt version.
Each experiment stores its overrides, configuration fingerprint, evaluation run and metrics, and is
exported to `data/experiments/<id>.json`. Experiments are **never promoted automatically**. To make one
the reference, approve its run as a baseline.

## 18. Dashboard

```bash
streamlit run app/dashboard/app.py
```

The dashboard opens at <http://localhost:8501>. Every value comes from the platform database: nothing
is synthesised, and empty states explain how to produce the missing data.

| Page | Shows |
|---|---|
| Overview | Corpus size, latest gate status, active baseline, latest metrics with deltas, metric trend |
| RAG Evaluation | Run selector and filters, metric history, per-category scores, per-sample drill-down (question, answer, reference, latency), CSV export. Failed runs are shown as execution failures, not low scores |
| Query Explorer | Live questions and searches with citations, retrieved chunks, injection flags, latency per stage. Query log with a latency histogram and refusal rate |
| RAG Quality Regression | Gate history with status counts, full reports (regressions, causes, recommendations, confidence intervals, threshold chart), baselines, ad-hoc comparison of any two runs, thresholds |
| Experiment Tracker | Ranked variants for a chosen metric against the active baseline, and a table of all experiments |
| Observability | Exporter and Langfuse status, query statistics, average latency per operation, error rates, trace waterfall, model usage, evaluation durations |

Status colours: green for PASS and IMPROVED, yellow for WARNING, red for FAILED and grey for
INCONCLUSIVE. Every status also has an icon and a text label, so colour is never the only signal.

## 19. Docker deployment

```bash
cp .env.example .env
```

```bash
docker compose up --build
```

| Service | Port | Notes |
|---|---|---|
| `api` | 8000 | Indexes `data/documents` on start (idempotent), then serves FastAPI |
| `mcp` | 8765 | MCP over streamable HTTP (`/mcp`) |
| `dashboard` | 8501 | Streamlit |
| `postgres` | 127.0.0.1:5432 | PostgreSQL 17 with a named volume |
| `qdrant` | 127.0.0.1:6333 | Qdrant 1.20 with a named volume |
| `otel-collector` | 127.0.0.1:4318 | Only with `--profile observability` |

Every service has a healthcheck and a restart policy, and the app containers run as a non-root user.
Runtime data lives in the `rag-data` volume. In development, `data/documents` is mounted read-only and
`data/baselines` is mounted so that approvals update the tracked file for review.

For production-oriented settings (secrets required, no published database or Qdrant ports, a Qdrant
API key, resource limits, log rotation, two API workers):

```bash
docker compose -f docker-compose.yml -f docker-compose.prod.yml up -d --build
```

This needs `POSTGRES_PASSWORD`, `ADMIN_API_TOKEN` and `QDRANT_API_KEY` to be set. Put a TLS-terminating
reverse proxy in front of ports 8000, 8765 and 8501.

To build behind a TLS-inspecting proxy, pass its CA certificate as a build secret. It is not stored in
the image:

```bash
docker build --secret id=ca_bundle,src=/path/to/corporate-ca.crt -t rag-mcp-observability:1.0.0 .
```

## 20. Testing

```bash
pytest
```

```bash
pytest --cov=app --cov-report=term-missing
```

```bash
pytest -m regression
```

```bash
ruff check app scripts tests && ruff format --check app scripts tests
```

The first command runs every offline test, with no keys and no network. The others add coverage, run
only the regression-engine tests, and lint.

The suite covers ingestion and security, chunking, embeddings, retrieval, generation and refusal,
prompt-injection handling, the evaluators (RAGAS and DeepEval with mocked metrics, the offline
evaluator, failure semantics), the regression engine (every status, thresholds, significance,
equivalence, reports, CI exit codes), the baseline lifecycle, experiments, the MCP tools (through the
real protocol), the API, observability (spans, persistence, Langfuse fail-safety, redaction) and the
dashboard (headless page rendering). See [FINAL_REPORT.md](FINAL_REPORT.md) for the latest verified
results.

Integration tests against real services are excluded by default. Each one is skipped unless its
variables are set:

```bash
QDRANT_URL=http://localhost:6333 OPENAI_API_KEY=sk-... pytest -m integration
```

Other variables these tests read: `LANGFUSE_PUBLIC_KEY` and `LANGFUSE_SECRET_KEY` for Langfuse, and
`TEST_DATABASE_URL` for PostgreSQL.

## 21. Benchmarking

```bash
python scripts/benchmark.py
```

```bash
python scripts/benchmark.py --only default top-k-3 --evaluator ragas
```

```bash
python scripts/benchmark.py --matrix my_matrix.json --limit 20
```

Each variant runs as a tracked experiment. Results are written to
`data/benchmarks/benchmark-<timestamp>.json` and `.md`. Measured result (offline evaluator, all 36
samples, bundled corpus, from
[`data/benchmarks/benchmark-20261217-131742.md`](data/benchmarks/benchmark-20261217-131742.md)):

| Variant | faithfulness | answer_relevancy | context_precision | context_recall | answer_correctness | retrieval ms |
|---|---:|---:|---:|---:|---:|---:|
| default (hybrid, chunk 600/120, top-k 5, lexical rerank) | 1.000 | 0.682 | 0.909 | 0.987 | 0.581 | 20.7 |
| chunk-300 | 1.000 | 0.668 | 0.918 | 0.970 | 0.587 | 10.7 |
| chunk-1000 | 1.000 | 0.682 | 0.917 | 1.000 | 0.568 | 16.7 |
| overlap-0 | 1.000 | 0.682 | 0.902 | 1.000 | 0.584 | 21.0 |
| top-k-3 | 1.000 | 0.666 | 0.930 | 0.971 | 0.569 | 9.1 |
| top-k-8 | 1.000 | 0.682 | 0.896 | 1.000 | 0.581 | 30.7 |
| dense-only | 1.000 | 0.665 | 0.894 | 0.987 | 0.572 | 21.1 |
| sparse-only | 1.000 | 0.683 | 0.929 | 0.987 | 0.578 | 7.5 |
| no-reranker | 1.000 | 0.680 | 0.901 | 0.987 | 0.582 | 19.8 |
| hashing-dim-128 | 1.000 | 0.676 | 0.914 | 0.987 | 0.583 | 20.6 |

How to read this: the corpus is small (8 documents, 25 chunks), and the extractive generator only
copies source sentences, so faithfulness is 1.0 by construction and the differences between variants
are small. These are offline-heuristic scores, not RAGAS scores. Run with `--evaluator ragas` and
semantic embeddings for figures you can quote. The default matrix does not include Sentence
Transformers or OpenAI embeddings, because those need model downloads or API keys. Add them with
`--matrix`.

## 22. Known limitations

- **Offline defaults are a baseline, not state of the art.** Hashing embeddings have no semantics, and
  the extractive generator cannot paraphrase or synthesise across sentences: it refuses questions that
  use vocabulary absent from the documents. Use Sentence Transformers or OpenAI embeddings and
  `LLM_PROVIDER=openai` for real deployments.
- **The offline evaluator is a heuristic** (token overlap), not an LLM judge. It is good for
  detecting changes, not for absolute quality claims. RAGAS and DeepEval need an OpenAI key, and
  their scores carry the usual variance of LLM judges. The paired-significance test reduces, but
  doesn't remove, noise-driven verdicts.
- **No approved baseline ships with the repository.** CI reports INCONCLUSIVE until a maintainer
  approves one.
- **Latency comparisons depend on hardware.** CI runners differ from developer machines, so latency
  regressions are non-critical warnings by default.
- **Rate limiting is in-process.** With several API workers or replicas, use a gateway or a shared
  store (such as Redis) for global limits.
- **Admin authorisation is a single shared token.** Put an identity-aware proxy (OIDC) in front for
  per-user access control and auditing.
- **The cross-encoder reranker and Sentence Transformers** download models from Hugging Face on
  first use, so they don't work offline.
- **Embedded Qdrant** is single-process. Use the Qdrant server (Docker Compose) when the API, MCP
  server and dashboard run concurrently.
- **Prompt-injection defence is layered but heuristic:** pattern detection, sentence filtering,
  neutralised markup and system-prompt rules. It reduces risk but can't guarantee safety against a
  determined adversary.
