# syntax=docker/dockerfile:1.7
# One image, several roles (api | mcp | dashboard | ingest | regression); see docker/entrypoint.sh.
FROM python:3.13-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# ---------------------------------------------------------------- dependencies
FROM base AS deps
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"
COPY requirements.txt /tmp/requirements.txt
# Behind a TLS-inspecting proxy, pass its CA without baking it into the image:
#   docker build --secret id=ca_bundle,src=/path/to/ca.crt .
RUN --mount=type=secret,id=ca_bundle,required=false \
    if [ -s /run/secrets/ca_bundle ]; then export PIP_CERT=/run/secrets/ca_bundle; fi; \
    pip install -r /tmp/requirements.txt

# ---------------------------------------------------------------- runtime
FROM base AS runtime
ARG APP_VERSION=1.0.0
LABEL org.opencontainers.image.title="rag-mcp-observability" \
      org.opencontainers.image.version="${APP_VERSION}"

RUN groupadd --system --gid 10001 rag && useradd --system --uid 10001 --gid rag --home-dir /app rag
COPY --from=deps /opt/venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH" \
    PYTHONPATH=/app \
    DATA_DIR=/var/lib/rag \
    UPLOAD_DIR=/var/lib/rag/uploads \
    DOCUMENTS_DIR=/app/data/documents \
    EVAL_DATASET_PATH=/app/data/evaluation/eval_dataset.json \
    BASELINE_FILE=/app/data/baselines/approved_baseline.json \
    THRESHOLDS_PATH=/app/config/quality_thresholds.json

WORKDIR /app
COPY --chown=rag:rag app ./app
COPY --chown=rag:rag scripts ./scripts
COPY --chown=rag:rag config ./config
COPY --chown=rag:rag .streamlit ./.streamlit
COPY --chown=rag:rag data/documents ./data/documents
COPY --chown=rag:rag data/evaluation ./data/evaluation
# the approved baseline (if a maintainer has committed one) ships with the image
COPY --chown=rag:rag data/baselines ./data/baselines
COPY --chown=rag:rag pyproject.toml ./
COPY --chown=rag:rag --chmod=0755 docker/entrypoint.sh /usr/local/bin/entrypoint.sh

RUN mkdir -p /var/lib/rag/uploads && chown -R rag:rag /var/lib/rag
USER rag
VOLUME ["/var/lib/rag"]
EXPOSE 8000 8501 8765

HEALTHCHECK --interval=30s --timeout=5s --start-period=40s --retries=3 \
  CMD python /app/scripts/healthcheck.py

ENTRYPOINT ["entrypoint.sh"]
CMD ["api"]
