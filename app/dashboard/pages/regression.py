"""RAG Quality Regression: baselines, gate history, report drill-down and run-vs-run comparison."""

from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

from app.dashboard.common import container, data, empty_state
from app.dashboard.theme import STATUS_STYLE, VERDICT_TO_STATUS, fmt, status_badge, status_label, style_figure
from app.evaluation.runner import load_snapshot
from app.regression.comparison_engine import compare_runs
from app.regression.regression_detector import RegressionDetector
from app.regression.threshold_config import ThresholdConfig

st.title("RAG Quality Regression")
d = data()
c = container()
thresholds = ThresholdConfig.load(c.settings.thresholds_path)

baselines = d.baselines()
events = d.regression_events()


def comparison_table(comparisons: list[dict], key: str) -> None:
    rows = [
        {
            "metric": f"{m['metric']}{' (critical)' if m.get('critical') else ''}",
            "baseline": m.get("baseline"),
            "current": m.get("current"),
            "difference": m.get("absolute_difference"),
            "relative": m.get("relative_difference"),
            "threshold": m.get("threshold"),
            "95% CI": (f"[{fmt(m.get('ci_low'))}, {fmt(m.get('ci_high'))}]" if m.get("ci_low") is not None else "—"),
            "verdict": status_label(VERDICT_TO_STATUS.get(m.get("verdict", ""), "INCONCLUSIVE"))
            + f" ({m.get('verdict')})",
        }
        for m in comparisons
    ]
    st.dataframe(
        rows,
        key=f"{key}-table",
        hide_index=True,
        column_config={
            "relative": st.column_config.NumberColumn(format="percent"),
            "difference": st.column_config.NumberColumn(format="%+.4f"),
        },
    )
    quality = [
        m for m in comparisons if m.get("absolute_difference") is not None and m.get("threshold_mode") == "absolute"
    ]
    if quality:
        names = [m["metric"] for m in quality]
        diffs = [m["absolute_difference"] for m in quality]
        colors = [STATUS_STYLE[VERDICT_TO_STATUS.get(m["verdict"], "INCONCLUSIVE")][0] for m in quality]
        fig = go.Figure(
            go.Bar(
                x=diffs,
                y=names,
                orientation="h",
                marker={"color": colors, "cornerradius": 4},
                customdata=[m["verdict"] for m in quality],
                hovertemplate="%{y}: %{x:+.4f} (%{customdata})<extra></extra>",
            )
        )
        for m in quality:
            if m.get("threshold"):
                fig.add_shape(
                    type="line",
                    x0=-m["threshold"],
                    x1=-m["threshold"],
                    y0=names.index(m["metric"]) - 0.4,
                    y1=names.index(m["metric"]) + 0.4,
                    line={"color": "#dc3c3d", "width": 2},
                )
        fig.add_vline(x=0, line={"color": "rgba(128,128,128,0.6)", "width": 1})
        fig.update_layout(hovermode="closest", bargap=0.4)
        st.plotly_chart(
            style_figure(
                fig, x_title="current − baseline (red tick = allowed degradation)", height=80 + 45 * len(quality)
            ),
            key=f"{key}-chart",
        )
        st.caption(
            "Bar colour shows the verdict (also labelled in the table): green pass/improved, "
            "yellow warning, red regressed, grey inconclusive."
        )


tab_gate, tab_base, tab_compare, tab_thr = st.tabs(["Gate history", "Baselines", "Compare runs", "Thresholds"])

with tab_gate:
    if events.empty:
        empty_state(
            "No regression checks yet.",
            "Run `python scripts/run_regression.py`; the first run without a baseline is INCONCLUSIVE.",
        )
    else:
        counts = events["status"].value_counts()
        cols = st.columns(5)
        for col, status in zip(cols, ["PASS", "IMPROVED", "WARNING", "FAILED", "INCONCLUSIVE"], strict=True):
            col.metric(status_label(status), int(counts.get(status, 0)))
        table = events.assign(status=events["status"].map(status_label))
        st.dataframe(table, hide_index=True)
        report_id = st.selectbox(
            "Report",
            events["report_id"].tolist(),
            format_func=lambda rid: (
                f"{rid} · {events.set_index('report_id').loc[rid, 'run_id']} · "
                f"{events.set_index('report_id').loc[rid, 'status']}"
            ),
        )
        report = d.regression_report(report_id) if report_id else None
        if report:
            st.markdown(status_badge(report["status"]), unsafe_allow_html=True)
            st.write(report.get("summary", ""))
            for label, key in [
                ("Regressions", "failed_metrics"),
                ("Warnings", "warnings"),
                ("Inconclusive because", "inconclusive_reasons"),
                ("Improvements", "improvements"),
                ("Possible causes", "possible_causes"),
                ("Recommendations", "recommendations"),
            ]:
                if report.get(key):
                    st.markdown(f"**{label}**")
                    st.markdown("\n".join(f"- {item}" for item in report[key]))
            comparison = report.get("comparison") or {}
            if comparison.get("comparisons"):
                comparison_table(comparison["comparisons"], key="report")
            if comparison.get("config_changes"):
                st.markdown("**Configuration changes vs baseline**")
                st.dataframe([{"setting": k, **v} for k, v in comparison["config_changes"].items()], hide_index=True)

with tab_base:
    if baselines.empty:
        empty_state(
            "No baseline has been approved.",
            "Baselines are never created automatically. Approve a reviewed run with "
            "`scripts/approve_baseline.py`, the `approve_new_baseline` MCP tool or "
            "`POST /api/regression/approve-baseline` (admin token + reason required).",
        )
    else:
        st.dataframe(baselines, hide_index=True)
        st.caption("Superseded baselines are kept for audit; only one baseline is active at a time.")

with tab_compare:
    runs = d.runs()
    usable = runs[runs["status"].isin(["completed", "partial"])] if not runs.empty else runs
    if len(usable) < 2:
        empty_state(
            "Need at least two completed evaluation runs to compare.",
            "Run another evaluation or an experiment with different settings.",
        )
    else:
        ids = list(reversed(usable["run_id"].tolist()))
        a, b = st.columns(2)
        base_id = a.selectbox("Baseline run", ids, index=min(1, len(ids) - 1))
        cur_id = b.selectbox("Current run", ids, index=0)
        if base_id == cur_id:
            st.caption("Choose two different runs.")
        else:
            base, cur = load_snapshot(c, base_id), load_snapshot(c, cur_id)
            if base and cur:
                result = RegressionDetector(thresholds).classify(base, cur)
                st.markdown(status_badge(result.status.value), unsafe_allow_html=True)
                if result.inconclusive_reasons:
                    st.markdown("\n".join(f"- {r}" for r in result.inconclusive_reasons))
                comparison = compare_runs(base, cur, thresholds)
                comparison_table([m.model_dump(mode="json") for m in comparison.comparisons], key="adhoc")
                if comparison.config_changes:
                    st.dataframe([{"setting": k, **v} for k, v in comparison.config_changes.items()], hide_index=True)
                st.caption("Ad-hoc comparison only: it is not persisted and never changes the baseline.")

with tab_thr:
    st.dataframe([{"metric": name, **t.model_dump()} for name, t in thresholds.metrics.items()], hide_index=True)
    st.caption(
        f"min samples {thresholds.min_samples} · max missing ratio {thresholds.max_missing_ratio:.0%} · "
        f"warning at {thresholds.warning_ratio:.0%} of the allowed degradation · "
        f"significance required: {thresholds.require_significance} "
        f"({thresholds.confidence_level:.0%} paired bootstrap) · source `{c.settings.thresholds_path}`"
    )
