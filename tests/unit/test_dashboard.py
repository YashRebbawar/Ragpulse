"""Dashboard data layer and page smoke tests (pages rendered headlessly with Streamlit AppTest)."""

from __future__ import annotations

from pathlib import Path

import pytest

from app.dashboard.data import DashboardData
from app.dashboard.theme import status_badge, status_label
from app.evaluation.runner import EvaluationService
from app.regression.baseline_manager import BaselineManager
from app.regression.experiment_tracker import ExperimentTracker
from app.regression.quality_gate import QualityGate
from app.services import Container
from tests.conftest import make_settings

PAGES = Path(__file__).resolve().parents[2] / "app" / "dashboard" / "pages"


def _populate(container: Container) -> None:
    container.ensure_corpus_indexed()
    first = EvaluationService(container).run(limit=12)
    BaselineManager(container).approve(first.run_id, "reviewed initial baseline", "qa")
    second = EvaluationService(container.with_overrides({"top_k": 1})).run(limit=12)
    QualityGate(container).evaluate_run(second)
    ExperimentTracker(container).run("top-k 2", {"top_k": 2}, limit=12)
    container.pipeline.ask("How many vacation days do employees get?")


def test_empty_database_returns_empty_frames(container: Container) -> None:
    d = DashboardData(container)
    assert d.counts()["evaluation_runs"] == 0
    for frame in (d.runs(), d.baselines(), d.regression_events(), d.experiments(), d.queries(), d.samples("x")):
        assert frame.empty


def test_data_layer_reflects_database(indexed_container: Container) -> None:
    _populate(indexed_container)
    d = DashboardData(indexed_container)
    counts = d.counts()
    assert counts["documents"] == 8 and counts["evaluation_runs"] == 3 and counts["experiments"] == 1
    runs = d.runs()
    assert len(runs) == 3 and {"faithfulness", "answer_correctness"} <= set(runs.columns)
    assert runs["baseline"].tolist().count("active") == 1
    assert runs["regression_status"].notna().sum() == 1
    assert len(d.samples(runs.iloc[0]["run_id"])) == 12
    assert d.baselines().iloc[0]["status"] == "active"
    events = d.regression_events()
    report = d.regression_report(events.iloc[0]["report_id"])
    assert report is not None and report["status"] == events.iloc[0]["status"]
    exp = d.experiments().iloc[0]
    assert exp["overrides"] == "top_k=2" and not exp["promoted_to_baseline"]
    assert d.queries().iloc[0]["model"] == "extractive-v1"


@pytest.mark.parametrize("status", ["PASS", "IMPROVED", "WARNING", "FAILED", "INCONCLUSIVE"])
def test_status_badges_carry_label_not_only_colour(status: str) -> None:
    assert status in status_badge(status) and status in status_label(status)
    assert status_badge(None) == "—"


@pytest.mark.parametrize("populated", [False, True])
def test_pages_render_without_exceptions(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, populated: bool) -> None:
    from streamlit.testing.v1 import AppTest

    import app.config as config_module
    from app.dashboard import common

    settings = make_settings(
        tmp_path, database_url=f"sqlite:///{tmp_path / 'dash.db'}", qdrant_path=str(tmp_path / "qdrant")
    )
    if populated:
        seed = Container(settings, setup_observability=False)
        _populate(seed)
        seed.close()
    monkeypatch.setattr(config_module, "get_settings", lambda: settings)
    monkeypatch.setattr("app.services.get_settings", lambda: settings)
    common._container.clear()
    try:
        for page in sorted(PAGES.glob("*.py")):
            at = AppTest.from_file(str(page), default_timeout=120).run()
            assert not at.exception, (page.name, [e.value for e in at.exception])
            if not populated and page.name != "query_explorer.py":
                assert at.info or at.caption, page.name  # explicit empty states, no fabricated data
    finally:
        common._container.clear()
