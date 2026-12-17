"""Overview: corpus, latest evaluation, active baseline and latest gate status."""

from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

from app.dashboard.common import container, data, empty_state
from app.dashboard.theme import METRIC_COLORS, fmt, status_badge, style_figure
from app.regression.models import QUALITY_METRICS

st.title("RAG-MCP Observability Platform")
d = data()
settings = container().settings
counts = d.counts()

cols = st.columns(6)
for col, (label, key) in zip(
    cols,
    [
        ("Indexed documents", "documents"),
        ("Chunks", "chunks"),
        ("Evaluation runs", "evaluation_runs"),
        ("Logged queries", "queries"),
        ("Experiments", "experiments"),
        ("Regression checks", "regression_checks"),
    ],
    strict=True,
):
    col.metric(label, f"{counts[key]:,}")

st.caption(
    f"Embeddings `{settings.embedding_provider}:{settings.embedding_model}` · LLM `{settings.llm_provider}` · "
    f"retrieval `{settings.retrieval_strategy}` top-k {settings.top_k} · reranker `{settings.reranker}` · "
    f"chunk {settings.chunk_size}/{settings.chunk_overlap} · evaluator `{settings.evaluator}` · "
    f"config fingerprint `{container().config_fingerprint}`"
)

runs = d.runs()
baselines = d.baselines()
events = d.regression_events()

left, right = st.columns(2)
with left:
    st.subheader("Latest quality gate")
    if events.empty:
        empty_state(
            "No regression check has run yet.",
            "Run `python scripts/run_regression.py` or the `run_quality_regression` MCP tool.",
        )
    else:
        latest = events.iloc[0]
        st.markdown(status_badge(latest["status"]), unsafe_allow_html=True)
        st.write(
            f"Run `{latest['run_id']}` vs baseline `{latest['baseline_id'] or '—'}` · "
            f"{latest['regressions']} regression(s), {latest['warnings']} warning(s) · "
            f"{latest['created_at']:%Y-%m-%d %H:%M} UTC"
        )
with right:
    st.subheader("Active baseline")
    active = baselines[baselines["status"] == "active"] if not baselines.empty else baselines
    if active.empty:
        empty_state(
            "No approved baseline.",
            "Approve a reviewed run with `python scripts/approve_baseline.py --run-id ... --reason ...`.",
        )
    else:
        b = active.iloc[0]
        st.write(
            f"`{b['baseline_id']}` from run `{b['run_id']}` · approved by **{b['approved_by']}** "
            f"on {b['approved_at']:%Y-%m-%d} · evaluator `{b['evaluator']}` · dataset v{b['dataset_version']}"
        )
        st.caption(f"Reason: {b['reason']}")

st.subheader("Latest evaluation")
completed = runs[runs["status"].isin(["completed", "partial"])] if not runs.empty else runs
if completed.empty:
    empty_state(
        "No completed evaluation run.",
        "Run `python scripts/evaluate.py` (offline by default; `--evaluator ragas` with an OpenAI key).",
    )
else:
    last = completed.iloc[-1]
    prev = completed.iloc[-2] if len(completed) > 1 else None
    mcols = st.columns(len(QUALITY_METRICS))
    for col, metric in zip(mcols, QUALITY_METRICS, strict=True):
        value = last.get(metric)
        delta = None
        if prev is not None and value == value and prev.get(metric) == prev.get(metric):
            delta = f"{value - prev[metric]:+.4f}" if value is not None and prev.get(metric) is not None else None
        col.metric(metric.replace("_", " ").title(), fmt(value), delta)
    st.caption(
        f"Run `{last['run_id']}` · {last['evaluator']} · {last['dataset']} · {last['samples']} samples · "
        "delta vs previous completed run"
    )

    if len(completed) > 1:
        fig = go.Figure()
        for metric in QUALITY_METRICS:
            if metric in completed:
                fig.add_trace(
                    go.Scatter(
                        x=completed["created_at"],
                        y=completed[metric],
                        name=metric,
                        mode="lines+markers",
                        line={"width": 2, "color": METRIC_COLORS[metric]},
                        marker={"size": 8},
                    )
                )
        st.plotly_chart(style_figure(fig, y_title="score", y_range=[0, 1.02]))
    else:
        st.caption("A trend chart appears once there are at least two completed runs.")
