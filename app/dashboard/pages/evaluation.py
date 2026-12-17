"""RAG Evaluation: per-run metrics, history, per-category breakdown, per-sample drill-down."""

from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

from app.dashboard.common import data, empty_state
from app.dashboard.theme import METRIC_COLORS, SERIES, fmt, status_badge, style_figure
from app.regression.models import QUALITY_METRICS

st.title("RAG Evaluation")
d = data()
runs = d.runs()
if runs.empty:
    empty_state(
        "No evaluation runs yet.",
        "Run `python scripts/evaluate.py` or `POST /api/evaluation/run`. Results appear here automatically.",
    )
    st.stop()

# ----------------------------------------------------------------------------- filters (one row)
f1, f2, f3 = st.columns([2, 1, 1])
evaluators = sorted(runs["evaluator"].unique())
chosen_evaluators = f2.multiselect("Evaluator", evaluators, default=evaluators)
datasets = sorted(runs["dataset"].unique())
chosen_datasets = f3.multiselect("Dataset", datasets, default=datasets)
view = runs[runs["evaluator"].isin(chosen_evaluators) & runs["dataset"].isin(chosen_datasets)]
if view.empty:
    empty_state("No runs match the filters.", "Widen the evaluator or dataset selection.")
    st.stop()
labels = {r.run_id: f"{r.run_id} · {r.evaluator} · {r.status}" for r in view.itertuples()}
run_id = f1.selectbox("Run", list(reversed(list(labels))), format_func=labels.get)
run = view[view["run_id"] == run_id].iloc[0]

# ----------------------------------------------------------------------------- run summary
if run["status"] == "failed":
    st.error(
        f"Evaluation **failed** — this is an execution failure, not a low score. No metrics were recorded.\n\n"
        f"Error: `{run['error']}`"
    )
else:
    if run["status"] == "partial":
        st.warning(f"Partial run: {run['failed_samples']} sample(s) failed and are excluded from the means.")
    cols = st.columns(len(QUALITY_METRICS) + 1)
    for col, metric in zip(cols, QUALITY_METRICS, strict=False):
        col.metric(metric.replace("_", " ").title(), fmt(run.get(metric)))
    with cols[-1]:
        st.caption("Regression gate")
        gate = run.get("regression_status")
        st.markdown(status_badge(gate) if isinstance(gate, str) else "not checked", unsafe_allow_html=True)
st.caption(
    f"{run['evaluator']} · {run['dataset']} (hash {run['dataset_hash']}) · fingerprint `{run['fingerprint']}` · "
    f"{run['samples']} samples · {fmt(run['duration_s'], 1)} s · commit `{run['git_commit'] or '—'}`"
)

tab_hist, tab_cat, tab_samples, tab_runs = st.tabs(["History", "By category", "Samples", "All runs"])

with tab_hist:
    hist = view[view["status"].isin(["completed", "partial"])]
    if len(hist) < 2:
        st.caption("History appears once there are at least two completed runs for the selected filters.")
    else:
        fig = go.Figure()
        for metric in QUALITY_METRICS:
            if metric in hist:
                fig.add_trace(
                    go.Scatter(
                        x=hist["created_at"],
                        y=hist[metric],
                        name=metric,
                        mode="lines+markers",
                        line={"width": 2, "color": METRIC_COLORS[metric]},
                        marker={"size": 8},
                        customdata=hist["run_id"],
                        hovertemplate="%{customdata}: %{y:.4f}<extra>" + metric + "</extra>",
                    )
                )
        st.plotly_chart(style_figure(fig, y_title="score", y_range=[0, 1.02]))
        st.dataframe(
            hist[["run_id", "created_at", "evaluator", *[m for m in QUALITY_METRICS if m in hist]]], hide_index=True
        )

samples = d.samples(run_id)
with tab_cat:
    if samples.empty:
        st.caption("No per-sample results for this run.")
    else:
        metric = st.selectbox("Metric", QUALITY_METRICS, key="cat_metric")
        by_cat = samples.groupby("category")[metric].agg(["mean", "count"]).reset_index().dropna(subset=["mean"])
        if by_cat.empty:
            st.caption(f"{metric} is not applicable to any category in this run.")
        else:
            by_cat = by_cat.sort_values("mean")
            fig = go.Figure(
                go.Bar(
                    x=by_cat["mean"],
                    y=by_cat["category"],
                    orientation="h",
                    marker={"color": SERIES[0], "cornerradius": 4},
                    customdata=by_cat["count"],
                    hovertemplate="%{y}: %{x:.4f} (n=%{customdata})<extra></extra>",
                )
            )
            fig.update_layout(hovermode="closest", bargap=0.35)
            st.plotly_chart(style_figure(fig, x_title=f"mean {metric}", height=300))
            st.caption(
                "Categories where the metric is not applicable (e.g. context metrics for unanswerable "
                "questions) are omitted rather than shown as zero."
            )

with tab_samples:
    if samples.empty:
        st.caption("No per-sample results for this run.")
    else:
        c1, c2, c3 = st.columns(3)
        cats = c1.multiselect("Category", sorted(samples["category"].dropna().unique()))
        sort_metric = c2.selectbox("Sort by", QUALITY_METRICS, index=4)
        only_errors = c3.toggle("Only samples with errors")
        table = samples
        if cats:
            table = table[table["category"].isin(cats)]
        if only_errors:
            table = table[table["error"].notna()]
        table = table.sort_values(sort_metric, na_position="first")
        st.dataframe(
            table[["sample_id", "category", "question", *QUALITY_METRICS, "retrieval_ms", "error"]],
            hide_index=True,
            column_config={
                m: st.column_config.ProgressColumn(m, min_value=0, max_value=1, format="%.3f") for m in QUALITY_METRICS
            },
        )
        pick = st.selectbox("Inspect sample", table["sample_id"].tolist())
        if pick:
            row = samples[samples["sample_id"] == pick].iloc[0]
            st.markdown(f"**Question:** {row['question']}")
            st.markdown(f"**Answer:** {row['answer']}")
            st.markdown(f"**Reference:** {row['reference']}")
            st.caption(
                f"{row['contexts']} retrieved context(s) · retrieval {fmt(row['retrieval_ms'], 1)} ms · "
                f"generation {fmt(row['generation_ms'], 1)} ms"
            )

with tab_runs:
    st.dataframe(view.sort_values("created_at", ascending=False), hide_index=True)
    st.download_button("Download runs (CSV)", view.to_csv(index=False), "evaluation_runs.csv", "text/csv")
