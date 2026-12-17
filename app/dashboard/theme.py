"""Shared visual conventions for the dashboard (colour roles, status badges, Plotly layout)."""

from __future__ import annotations

from typing import Any

import plotly.graph_objects as go

# Categorical slots in fixed order (validated palette); a metric always keeps its slot.
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
METRIC_COLORS = {
    "faithfulness": SERIES[0],
    "answer_relevancy": SERIES[1],
    "context_precision": SERIES[2],
    "context_recall": SERIES[3],
    "answer_correctness": SERIES[4],
}
NEUTRAL = "#8c8c8c"

# Status colours are reserved for status and always shown with an icon + label.
STATUS_STYLE: dict[str, tuple[str, str]] = {
    "PASS": ("#0aac23", "✅"),
    "IMPROVED": ("#0aac23", "⬆️"),
    "WARNING": ("#fbb315", "⚠️"),
    "FAILED": ("#dc3c3d", "❌"),
    "INCONCLUSIVE": ("#8c8c8c", "❔"),
}
VERDICT_TO_STATUS = {
    "improved": "IMPROVED",
    "stable": "PASS",
    "warning": "WARNING",
    "regressed": "FAILED",
    "missing": "INCONCLUSIVE",
}


def _missing(value: Any) -> bool:
    return value is None or (isinstance(value, float) and value != value) or value == ""


def status_badge(status: str | None) -> str:
    """Markdown/HTML badge: colour + icon + text, so meaning never relies on colour alone."""
    if _missing(status) or not isinstance(status, str):
        return "—"
    color, icon = STATUS_STYLE.get(status.upper(), (NEUTRAL, "•"))
    text_color = "#0b0b0b" if status.upper() == "WARNING" else "#ffffff"
    return (
        f'<span style="background:{color};color:{text_color};padding:2px 10px;border-radius:10px;'
        f'font-weight:600;font-size:0.85rem">{icon} {status.upper()}</span>'
    )


def status_label(status: str | None) -> str:
    if _missing(status) or not isinstance(status, str):
        return "—"
    return f"{STATUS_STYLE.get(status.upper(), (NEUTRAL, '•'))[1]} {status.upper()}"


def style_figure(
    fig: go.Figure,
    *,
    height: int = 340,
    y_title: str | None = None,
    x_title: str | None = None,
    y_range: list[float] | None = None,
) -> go.Figure:
    """Recessive chrome: hairline solid grid, no plot border, legend above the plot."""
    layout: dict[str, Any] = {
        "height": height,
        "margin": {"l": 10, "r": 10, "t": 40, "b": 10},
        "legend": {"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "left", "x": 0, "title": None},
        "hovermode": "x unified",
        "plot_bgcolor": "rgba(0,0,0,0)",
        "paper_bgcolor": "rgba(0,0,0,0)",
    }
    fig.update_layout(**layout)
    fig.update_xaxes(showgrid=False, title=x_title, showline=True, linewidth=1, linecolor="rgba(128,128,128,0.35)")
    fig.update_yaxes(gridcolor="rgba(128,128,128,0.18)", gridwidth=1, zeroline=False, title=y_title, range=y_range)
    return fig


def fmt(value: Any, digits: int = 4) -> str:
    if value is None:
        return "—"
    try:
        if value != value:  # NaN
            return "—"
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return str(value)
