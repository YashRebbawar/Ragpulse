"""Streamlit helpers shared by all pages."""

from __future__ import annotations

import streamlit as st

from app.dashboard.data import DashboardData
from app.services import Container


@st.cache_resource(show_spinner=False)
def _container() -> Container:
    return Container()  # initialises logging, tracing and the database (migrations)


def container() -> Container:
    return _container()


def data() -> DashboardData:
    return DashboardData(_container())


def empty_state(title: str, how_to: str) -> None:
    st.info(f"**{title}**\n\n{how_to}", icon="ℹ️")
