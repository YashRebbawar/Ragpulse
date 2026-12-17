"""Observability: persisted OpenTelemetry spans, latency by stage, errors, traces, token and model usage."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app.dashboard.common import container, data, empty_state
from app.dashboard.theme import SERIES, fmt, style_figure

st.title("Observability")
c = container()
d = data()
telemetry = d.telemetry
settings = c.settings

s1, s2, s3 = st.columns(3)
s1.metric("OTLP exporter", "configured" if settings.otel_exporter_otlp_endpoint else "not configured")
s2.metric("Langfuse", "enabled" if c.langfuse.enabled else "not configured")
s3.metric("Span persistence", "on" if settings.persist_spans else "off")

stats = telemetry.query_stats()
q1, q2, q3, q4, q5 = st.columns(5)
q1.metric("Queries", f"{stats['total_queries']:,}")
q2.metric("Avg retrieval", f"{fmt(stats['avg_retrieval_latency_ms'], 1)} ms")
q3.metric("Avg generation", f"{fmt(stats['avg_generation_latency_ms'], 1)} ms")
q4.metric("Tokens (prompt + completion)", f"{stats['prompt_tokens'] + stats['completion_tokens']:,}")
q5.metric("Failed requests", stats["errors"])

hours = st.select_slider(
    "Window",
    options=[1, 6, 24, 72, 168, 720],
    value=168,
    format_func=lambda h: f"last {h} h" if h < 72 else f"last {h // 24} d",
)
summary = pd.DataFrame(telemetry.span_summary(since_hours=hours))
if summary.empty:
    empty_state(
        "No spans recorded in this window.",
        "Spans are persisted when `PERSIST_SPANS=true` (default). Use the API, MCP tools or run an "
        "evaluation to generate traces. External backends (OTLP collector, Langfuse) receive them too.",
    )
else:
    ranked = summary.sort_values("avg_ms")
    fig = go.Figure(
        go.Bar(
            x=ranked["avg_ms"],
            y=ranked["span"],
            orientation="h",
            marker={"color": SERIES[0], "cornerradius": 4},
            customdata=ranked[["count", "max_ms", "errors"]].to_numpy(),
            hovertemplate="%{y}<br>avg %{x:.1f} ms · max %{customdata[1]:.1f} ms<br>"
            "%{customdata[0]} spans · %{customdata[2]} errors<extra></extra>",
        )
    )
    fig.update_layout(hovermode="closest", bargap=0.35)
    st.subheader("Average latency by operation")
    st.plotly_chart(style_figure(fig, x_title="average duration (ms)", height=120 + 26 * len(ranked)))
    st.dataframe(
        summary, hide_index=True, column_config={"error_rate": st.column_config.NumberColumn(format="percent")}
    )

    st.subheader("Trace explorer")
    span_names = ["(all)", *summary["span"].tolist()]
    pick = st.selectbox(
        "Root operation", span_names, index=span_names.index("rag.request") if "rag.request" in span_names else 0
    )
    recent = pd.DataFrame(telemetry.recent_spans(limit=100, name=None if pick == "(all)" else pick))
    if not recent.empty:
        trace_id = st.selectbox(
            "Trace",
            recent["trace_id"].unique().tolist(),
            format_func=lambda t: (
                f"{t[:16]}… · {recent[recent['trace_id'] == t].iloc[0]['name']} · "
                f"{recent[recent['trace_id'] == t].iloc[0]['start_time']:%Y-%m-%d %H:%M:%S}"
            ),
        )
        spans = pd.DataFrame(telemetry.trace(trace_id))
        if not spans.empty:
            spans["start_time"] = pd.to_datetime(spans["start_time"], utc=True)
            t0 = spans["start_time"].min()
            spans["offset_ms"] = (spans["start_time"] - t0).dt.total_seconds() * 1000
            colors = ["#dc3c3d" if s == "ERROR" else SERIES[0] for s in spans["status"]]
            labels = [f"{i:02d} {n}" for i, n in enumerate(spans["name"])]
            fig = go.Figure(
                go.Bar(
                    x=spans["duration_ms"],
                    base=spans["offset_ms"],
                    y=labels,
                    orientation="h",
                    marker={"color": colors, "cornerradius": 3},
                    customdata=spans["status"],
                    hovertemplate="%{y}<br>start +%{base:.1f} ms · %{x:.1f} ms · %{customdata}<extra></extra>",
                )
            )
            fig.update_layout(hovermode="closest", yaxis={"autorange": "reversed"}, bargap=0.3)
            st.plotly_chart(style_figure(fig, x_title="ms since trace start", height=100 + 24 * len(spans)))
            st.caption("Waterfall of one trace; red bars (also labelled ERROR on hover and in the table) failed.")
            st.dataframe(spans[["name", "offset_ms", "duration_ms", "status", "attributes"]], hide_index=True)

st.subheader("Model usage")
usage = stats["model_usage"]
if usage:
    st.dataframe([{"model": k, "queries": v} for k, v in usage.items()], hide_index=True)
else:
    st.caption("No model usage recorded yet.")
durations = pd.DataFrame(stats["evaluation_durations"])
if not durations.empty:
    st.subheader("Evaluation duration")
    fig = go.Figure(
        go.Bar(
            x=durations["run_id"],
            y=durations["duration_seconds"],
            marker={"color": SERIES[0], "cornerradius": 4},
            customdata=durations["evaluator"],
            hovertemplate="%{x} (%{customdata}): %{y:.1f} s<extra></extra>",
        )
    )
    fig.update_layout(hovermode="closest", bargap=0.35)
    st.plotly_chart(style_figure(fig, y_title="seconds", height=280))
