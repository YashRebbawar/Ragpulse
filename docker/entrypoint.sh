#!/bin/sh
# Container roles. Ingestion is idempotent (content-hash duplicate detection), so running it on
# every API start only indexes new or changed documents.
set -eu

role="${1:-api}"
shift || true

case "$role" in
  api)
    # a failed document must not stop the API; failures are recorded and visible via /api/documents
    python /app/scripts/ingest.py || echo '{"level": "WARNING", "message": "initial ingestion reported failures"}' >&2
    exec uvicorn app.main:app --host 0.0.0.0 --port "${API_PORT:-8000}" \
      --workers "${API_WORKERS:-1}" --proxy-headers --no-server-header "$@"
    ;;
  mcp)
    exec python -m app.mcp.server --transport http --host 0.0.0.0 --port "${MCP_PORT:-8765}" "$@"
    ;;
  dashboard)
    exec streamlit run /app/app/dashboard/app.py --server.address 0.0.0.0 \
      --server.port "${DASHBOARD_PORT:-8501}" "$@"
    ;;
  ingest)
    exec python /app/scripts/ingest.py "$@"
    ;;
  evaluate)
    exec python /app/scripts/evaluate.py "$@"
    ;;
  regression)
    exec python /app/scripts/run_regression.py "$@"
    ;;
  *)
    exec "$role" "$@"
    ;;
esac
