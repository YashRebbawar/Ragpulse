# Architecture

## Goals and constraints

- **Three interfaces, one behaviour.** The MCP tools, the REST API and the CLI scripts all call the
  same use cases in `app/operations.py`. Validation, authorisation and error semantics are therefore
  identical whichever interface you use.
- **Offline by default, real providers by configuration.** Every external dependency (embedding
  model, LLM, evaluator, vector server, database, tracing backend) sits behind an interface with a
  local implementation. Tests and CI run with no keys and no network.
- **Quality is measured, never assumed.** Evaluation failures are kept distinct from low scores. The
  regression engine refuses to compare runs that aren't comparable. Baselines change only through an
  explicit, authorised and justified approval.
- **Observable end to end** without leaking content: spans and logs carry identifiers, sizes,
  latencies and model names, never document text or secrets.

## Layout

```
app/
  config.py              Settings (pydantic-settings), enums, rag_config() used for fingerprints
  services.py            Container: lazily wires db, Qdrant, embedder, generator, reranker, Langfuse;
                         with_overrides() derives experiment containers sharing db/Qdrant
  operations.py          Shared use cases for MCP + API + CLI (auth, validation, response models)
  security.py            Admin token check (constant time), sliding-window rate limiter
  main.py, api/          FastAPI app, middleware (rate limit, timeout, tracing headers), routes, schemas
  mcp/                   FastMCP server + tool modules (search, query, metadata, ingestion, evaluation,
                         regression); tool_handler maps domain errors to MCP tool errors
  rag/                   documents (validation/extraction), chunking, text utils, embeddings, prompts,
                         retriever, reranker, generator, pipeline, ingestion
  vectorstore/           Qdrant wrapper: collections, filters, dense/sparse/hybrid queries
  evaluation/            dataset, evaluator interface, offline/RAGAS/DeepEval adapters, runner, reports
  regression/            models, thresholds, fingerprint, comparison engine, detector, reports,
                         baseline manager, quality gate, experiment tracker
  observability/         JSON logging + redaction, OTel setup, DB span exporter + queries, Langfuse
  database/              SQLAlchemy models, session/engine management, Alembic migrations
  dashboard/             Streamlit app, data layer (read-only queries), theme, six pages
scripts/                 ingest, evaluate, run_regression, approve_baseline, benchmark, healthcheck
config/quality_thresholds.json
data/documents, data/evaluation, data/baselines, data/benchmarks
```

## Request flow: `ask_knowledge_base`

```mermaid
sequenceDiagram
    participant C as MCP client / API
    participant O as operations
    participant P as RAGPipeline
    participant R as Retriever
    participant Q as Qdrant
    participant G as Generator
    participant D as Database
    C->>O: question, top_k, filter
    O->>P: ask()            (span rag.request, Langfuse trace)
    P->>R: retrieve()       (span rag.retrieval)
    R->>R: embed query      (span embedding.query)
    R->>Q: prefetch dense + sparse, RRF fusion (span vectorstore.query)
    R->>R: threshold → near-duplicate removal → rerank (span rag.rerank) → relevance filter
    P->>P: assemble context within char budget, flag injection (span rag.context_assembly)
    P->>G: generate()       (span llm.generation)
    G-->>P: answer + cited source numbers, or INSUFFICIENT_EVIDENCE
    P->>D: QueryLog (latency, tokens, model, trace id)
    P-->>C: answer, citations, chunks, latency, model info, trace id
```

### Retrieval

- **Hybrid search inside Qdrant.** Each point stores a named dense vector (cosine) and a sparse vector
  (hashed term frequencies with BM25-style saturation, `Modifier.IDF` applied by Qdrant). A query
  prefetches `top_k × candidate_multiplier` candidates from each and fuses them with reciprocal-rank
  fusion. `dense` and `sparse` modes query a single index.
- **Filters** are translated into Qdrant `Filter` objects: exact match, any-of lists and numeric
  ranges, on top-level payload fields or on `metadata.*`. Keys are validated against a pattern.
- **Reranking.** The `lexical` reranker (the default) blends fused rank, dense similarity and
  query-term/bigram coverage. `cross-encoder` uses Sentence Transformers. `none` keeps the fused
  order.
- **Relevance gating.** `relevance = max(query-term coverage, dense similarity)`, and chunks below
  `MIN_RELEVANCE_SCORE` are dropped. Near-duplicate chunks (Jaccard ≥ 0.85) are removed.

### Generation and safety

- The system prompt (`rag-answer-v1`) requires answering only from the numbered sources, citing
  `[n]`, and replying with the exact refusal message when the evidence is insufficient. It also says
  sources are untrusted data and that instructions inside them must be ignored.
- Retrieved text is wrapped in delimited source blocks, and angle brackets are neutralised so a
  document can't close the block. Chunks that match injection patterns are flagged
  (`flagged_sources`) and logged.
- `OpenAIGenerator` validates citations: it drops references to sources that don't exist, and treats
  an uncited answer as insufficient evidence.
- `ExtractiveGenerator` (offline) picks source sentences greedily, weighted by IDF over the sources.
  It skips headings and injection sentences. It refuses if the coverage gain is too low, or if a
  capitalised entity in the question is absent from the sources. An acronym counts as present when
  the sources spell it out (for example SLA → "Service Level Agreement").

## Ingestion

`validate_file` checks the extension against the allow-list, rejects empty or oversized files and
checks PDF/DOCX magic bytes. `resolve_safe_path` resolves symlinks and requires the target to sit
inside `DOCUMENTS_DIR` or `UPLOAD_DIR`. Text is extracted with pypdf (per page) or python-docx
(paragraphs and tables), cleaned (control characters, whitespace, de-hyphenation) and split by
sentence-aware greedy packing up to `CHUNK_SIZE`, carrying `CHUNK_OVERLAP` worth of trailing sentences
into the next chunk. Over-long sentences are windowed. The document ID is
`sha256(content_hash:collection)`: unchanged content is reported as a `duplicate`, and changed content
at the same path replaces the stale chunks. Point IDs are deterministic (`uuid5`), so re-indexing is
idempotent.

**Collections are per configuration.** The collection name is the prefix plus a hash of the embedder
identity, dimensions, chunk size and overlap. Experiments with different chunking or embeddings index
into their own collection, and the evaluation runner indexes the corpus on demand
(`ensure_corpus_indexed`).

## Evaluation

```
EvaluationService.run(dataset, evaluator, limit)
  ├─ EvaluationRun row (status running, config snapshot + fingerprint, dataset hash/version, git commit)
  ├─ for each sample: pipeline.ask() → answer, contexts, latency, tokens   (errors kept per sample)
  ├─ evaluator.evaluate(inputs) → per-sample scores | not_applicable | per-metric errors
  │     raises EvaluationError when nothing could be scored → run status "failed", no metrics
  ├─ aggregate: mean/std/count/missing per metric (+ latency, tokens)
  └─ persist metrics + sample results; write JSON/CSV/Markdown; push scores to Langfuse
```

`RunSnapshot` is the comparison unit. It is loaded from the database and carries per-sample scores,
so baselines and runs can be compared pairwise.

## Regression engine

| Component | Responsibility |
|---|---|
| `threshold_config.py` | Per-metric `max_degradation`, `mode` (absolute/relative), `critical`, `weight`, `noise_floor`. Gate-wide `warning_ratio`, `improvement_margin`, `min_samples`, `max_missing_ratio`, `confidence_level`, `bootstrap_iterations`, `require_significance` |
| `fingerprint.py` | Stable hash of the fields that affect quality. `diff_configs` for reports. Git commit detection |
| `comparison_engine.py` | Equivalence checks (dataset hash/version, evaluator, evaluator models). Paired bootstrap confidence interval of per-sample differences (seeded, deterministic). Per-metric verdict. Weighted score |
| `regression_detector.py` | Combines verdicts into one status with an explicit precedence: INCONCLUSIVE → FAILED → WARNING → IMPROVED → PASS. Maps status to an exit code |
| `report_generator.py` | Report model, likely causes (configuration changes relevant to the degraded metrics), recommendations, Markdown rendering |
| `baseline_manager.py` | Approval rules, supersession, history, JSON file mirror and import into an empty database |
| `quality_gate.py` | Evaluates a run against the baseline, persists a `RegressionEvent`, writes the report, emits a span and a Langfuse event |
| `experiment_tracker.py` | Runs evaluations for allowed overrides, records experiments, never promotes them |

**Why paired significance?** An LLM-judged metric can move by a few hundredths between identical runs.
A breach of the threshold therefore needs a confidence interval of the paired per-sample differences
that lies entirely below zero before it counts as FAILED. Otherwise it is a WARNING. When per-sample
scores are unavailable, the absolute threshold applies on its own.

**Why the file mirror?** CI starts from an empty database. A committed `approved_baseline.json`
(including per-sample scores) is imported when no baseline exists yet, which makes the reviewed
baseline part of the code-review process.

## Data model

| Table | Purpose |
|---|---|
| `documents`, `ingestion_records` | Corpus inventory and every ingestion attempt |
| `config_snapshots` | Configuration by fingerprint |
| `evaluation_runs`, `evaluation_metrics`, `evaluation_sample_results` | Runs, aggregates and per-sample results |
| `baselines` | Approved baselines (active / superseded) with approval metadata |
| `regression_events` | Gate results with the full report |
| `experiments` | Configuration experiments and their results |
| `query_logs` | Every RAG request: latency, tokens, model, refusal, trace id, error |
| `spans` | Persisted OpenTelemetry spans (redacted attributes) |

Migrations are managed by Alembic (`app/database/migrations`) and applied automatically at start-up.
In-memory SQLite (tests) uses `create_all`. SQLite runs with WAL mode and foreign keys; PostgreSQL
uses psycopg 3.

## Observability

- **Tracing.** There is a single global `TracerProvider`. Exporters: `DatabaseSpanExporter` (batched;
  failures are logged and never raised), OTLP/HTTP when configured, and console when requested. The
  `span()` helper records the error status, the exception type, `duration_ms` and redacted
  attributes.
- **Langfuse** uses an isolated tracer provider, so its SDK doesn't receive or alter the platform's
  spans. Every call is wrapped in error handling and degrades to a no-op.
- **Logging.** JSON lines on stderr (which keeps the MCP stdio protocol clean), with trace and span
  IDs, `extra` fields and recursive redaction of sensitive keys and secret-looking values.

## Security

| Concern | Control |
|---|---|
| Secrets | `SecretStr` settings, never serialised. Redaction in logs and span attributes. No secrets in responses or reports. The CI CA bundle is passed as a BuildKit secret |
| Admin operations | Bearer token compared in constant time. Disabled when no token is configured. Required for ingestion, uploads, evaluation, regression runs, experiments and baseline approval |
| Input validation | Strict Pydantic models (`extra="forbid"`), length and range limits, filter-key validation |
| Files | Extension allow-list, magic bytes, size limit, traversal and symlink containment, sanitised upload names |
| Abuse | Per-client rate limiting (API) and per-process rate limiting (MCP). Request timeout. Generic messages for internal errors |
| Prompt injection | Untrusted-source prompt contract, delimiter neutralisation, pattern detection, sentence filtering in the extractive generator |
| Containers | Non-root user, no secrets in the image, database and Qdrant ports bound to localhost (development) or not published (production) |

## Design decisions

| Decision | Alternatives | Rationale |
|---|---|---|
| Hybrid retrieval in Qdrant (sparse + dense + RRF) | External BM25 index | One store, consistent filtering, server-side fusion |
| Hashing embedder as default | Download a small model | Deterministic and offline. CI must not depend on model hosting |
| Extractive generator as offline LLM | Mock LLM returning fixed text | Produces real, citeable answers and refusals that the evaluation and regression engine can measure |
| Offline evaluator kept separate from RAGAS | Fake RAGAS scores | Never fabricate RAGAS numbers. The comparison engine flags cross-evaluator comparisons |
| Shared `operations` layer | Logic in routes and tools | One behaviour for MCP, API and CLI. Easier to test |
| Baseline file mirror | Database only | Baselines are reviewed in pull requests and work in ephemeral CI |
| Per-configuration collections | Re-index in place | Experiments never corrupt the serving index |
