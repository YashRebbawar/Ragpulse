"""Streamlit entry point: ``streamlit run app/dashboard/app.py``."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:  # allow `streamlit run` from any directory
    sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402

st.set_page_config(page_title="RAG Observability", page_icon="📊", layout="wide")

PAGES = Path(__file__).parent / "pages"
navigation = st.navigation(
    [
        st.Page(PAGES / "overview.py", title="Overview", icon="🏠", default=True),
        st.Page(PAGES / "evaluation.py", title="RAG Evaluation", icon="🧪"),
        st.Page(PAGES / "query_explorer.py", title="Query Explorer", icon="🔎"),
        st.Page(PAGES / "regression.py", title="RAG Quality Regression", icon="🛡️"),
        st.Page(PAGES / "experiments.py", title="Experiment Tracker", icon="🧭"),
        st.Page(PAGES / "observability.py", title="Observability", icon="📡"),
    ]
)
navigation.run()
