"""Query Explorer: ask the knowledge base live and inspect retrieval, citations and latency."""

from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

from app.dashboard.common import container, data, empty_state
from app.dashboard.theme import SERIES, fmt, style_figure

st.title("Query Explorer")
c = container()

with st.form("ask"):
    question = st.text_input("Question", placeholder="e.g. How many vacation days do employees get?", max_chars=2000)
    a, b, m = st.columns(3)
    top_k = a.slider("top-k", 1, 20, c.settings.top_k)
    doc_type = b.selectbox("Document type filter", ["any", "markdown", "text", "pdf", "docx"])
    mode = m.radio("Mode", ["Answer", "Search only"], horizontal=True)
    submitted = st.form_submit_button("Run", type="primary")

if submitted and question.strip():
    flt = None if doc_type == "any" else {"document_type": doc_type}
    try:
        if mode == "Search only":
            result = c.pipeline.search(question, top_k=top_k, metadata_filter=flt)
            chunks = result.chunks
            st.caption(f"{len(chunks)} chunk(s) · strategy `{result.strategy}` · {fmt(result.latency_ms, 1)} ms")
        else:
            answer = c.pipeline.ask(question, top_k=top_k, metadata_filter=flt, channel="dashboard")
            if answer.insufficient_evidence:
                st.warning(answer.answer)
            else:
                st.success(answer.answer)
            if answer.flagged_sources:
                st.error(
                    f"{len(answer.flagged_sources)} retrieved source(s) contained instruction-like text and "
                    "were treated as untrusted data."
                )
            gen = answer.generation
            l1, l2, l3, l4 = st.columns(4)
            l1.metric("Retrieval", f"{fmt(answer.retrieval.duration_ms, 1)} ms")
            l2.metric("Generation", f"{fmt(gen.duration_ms, 1)} ms" if gen else "skipped")
            l3.metric("Total", f"{fmt(answer.total_latency_ms, 1)} ms")
            l4.metric("Tokens", f"{gen.total_tokens}" if gen else "0")
            for cit in answer.citations:
                st.markdown(
                    f"**[{cit.number}]** `{cit.filename}` {f'p.{cit.page_number}' if cit.page_number else ''}"
                    f" · score {cit.score:.3f}"
                )
            chunks = answer.retrieval.chunks
            st.caption(
                f"Trace `{answer.trace_id or '—'}` · model `{gen.model if gen else '—'}` · "
                f"{answer.retrieval.candidates_considered} candidates, "
                f"{answer.retrieval.filtered_out} filtered as irrelevant"
            )
        if chunks:
            st.subheader("Retrieved chunks")
            for i, ch in enumerate(chunks, 1):
                with st.expander(f"{i}. {ch.filename} · score {ch.score:.3f} · dense {fmt(ch.dense_score, 3)}"):
                    st.text(ch.text)
    except ValueError as exc:
        st.error(f"Invalid request: {exc}")

st.divider()
st.subheader("Query log")
queries = data().queries()
if queries.empty:
    empty_state("No queries logged yet.", "Ask a question above, through the API or through the MCP tools.")
else:
    fig = go.Figure(
        go.Histogram(
            x=queries["total_ms"].dropna(),
            marker={"color": SERIES[0]},
            nbinsx=30,
            hovertemplate="%{x} ms: %{y} queries<extra></extra>",
        )
    )
    fig.update_layout(bargap=0.08, hovermode="closest")
    st.plotly_chart(style_figure(fig, x_title="total latency (ms)", y_title="queries", height=260))
    refusal_rate = queries["insufficient_evidence"].mean()
    st.caption(
        f"{len(queries)} most recent queries · refusal rate {refusal_rate:.1%} · "
        f"p50 {queries['total_ms'].median():.1f} ms · p95 {queries['total_ms'].quantile(0.95):.1f} ms"
    )
    st.dataframe(queries, hide_index=True)
