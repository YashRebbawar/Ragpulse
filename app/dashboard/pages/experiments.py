"""Experiment Tracker: configuration variants evaluated against the same dataset."""

from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

from app.dashboard.common import data, empty_state
from app.dashboard.theme import SERIES, fmt, style_figure
from app.regression.models import QUALITY_METRICS

st.title("Experiment Tracker")
d = data()
experiments = d.experiments()
if experiments.empty:
    empty_state(
        "No experiments yet.",
        "Run one with `POST /api/experiments` (admin), or compare many variants with "
        "`python scripts/benchmark.py`. Experiments are never promoted to the baseline automatically.",
    )
    st.stop()

baselines = d.baselines()
active = (
    baselines[baselines["status"] == "active"].iloc[0]
    if not baselines.empty and (baselines["status"] == "active").any()
    else None
)

metric = st.selectbox("Metric", [*QUALITY_METRICS, "retrieval_latency_ms"])
done = experiments[experiments["status"] == "completed"].dropna(subset=[metric])
if done.empty:
    st.caption(f"No completed experiment has a value for {metric}.")
else:
    ranked = done.sort_values(metric, ascending=metric.endswith("_ms"))
    labels = ranked["name"] + " (" + ranked["overrides"] + ")"
    fig = go.Figure(
        go.Bar(
            x=ranked[metric],
            y=labels,
            orientation="h",
            marker={"color": SERIES[0], "cornerradius": 4},
            customdata=ranked["experiment_id"],
            hovertemplate="%{customdata}<br>%{y}: %{x:.4f}<extra></extra>",
        )
    )
    if active is not None and metric in active and active[metric] == active[metric] and active[metric] is not None:
        fig.add_vline(
            x=active[metric],
            line={"color": "#666666", "width": 2},
            annotation_text=f"active baseline {fmt(active[metric])}",
            annotation_position="top",
        )
    fig.update_layout(hovermode="closest", bargap=0.35, yaxis={"autorange": "reversed"})
    st.plotly_chart(style_figure(fig, x_title=metric, height=120 + 36 * len(ranked)))
    st.caption(
        "Ranked best first. The grey line is the active baseline's value (same dataset required for a "
        "fair comparison — check the evaluator and dataset columns)."
    )

st.dataframe(experiments, hide_index=True)
failed = experiments[experiments["status"] == "failed"]
if not failed.empty:
    st.warning(f"{len(failed)} experiment(s) failed to evaluate; their scores are absent, not zero.")
