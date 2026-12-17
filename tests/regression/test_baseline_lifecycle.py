"""End-to-end baseline lifecycle, quality gate and experiment tracking on the real (offline) pipeline."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
from sqlalchemy import select

from app.database.models import Baseline, RegressionEvent
from app.evaluation.runner import EvaluationService, load_snapshot
from app.regression.baseline_manager import BaselineError, BaselineManager
from app.regression.experiment_tracker import ExperimentTracker
from app.regression.models import RegressionStatus
from app.regression.quality_gate import QualityGate, latest_report
from app.services import Container
from tests.conftest import ADMIN_TOKEN, ROOT, make_settings

pytestmark = pytest.mark.regression
LIMIT = 12


def _run(container: Container, overrides: dict | None = None):  # type: ignore[no-untyped-def]
    target = container.with_overrides(overrides) if overrides else container
    return EvaluationService(target).run(limit=LIMIT)


def test_baseline_approval_rules(indexed_container: Container) -> None:
    manager = BaselineManager(indexed_container)
    assert manager.active() is None
    run = _run(indexed_container)
    with pytest.raises(BaselineError, match="at least 10"):
        manager.approve(run.run_id, "short", "qa")
    with pytest.raises(BaselineError, match="Approver"):
        manager.approve(run.run_id, "a sufficient reason", "  ")
    with pytest.raises(BaselineError, match="not found"):
        manager.approve("RAG-missing", "a sufficient reason", "qa")

    first, previous = manager.approve(run.run_id, "initial reviewed baseline", "qa")
    assert previous is None and manager.active().id == first.id  # type: ignore[union-attr]
    assert first.config_fingerprint == run.config_fingerprint and first.dataset_hash == run.dataset_hash
    with pytest.raises(BaselineError, match="already the active"):
        manager.approve(run.run_id, "initial reviewed baseline", "qa")

    file_data = json.loads(manager.baseline_file.read_text())
    assert file_data["baseline_id"] == first.id and file_data["sample_scores"]
    assert (manager.baseline_file.parent / "history" / f"{first.id}.json").exists()

    run2 = _run(indexed_container)
    second, previous = manager.approve(run2.run_id, "second reviewed baseline", "qa")
    assert previous == first.id and second.previous_baseline_id == first.id
    history = {b.id: b.status for b in manager.history()}
    assert history == {first.id: "superseded", second.id: "active"}
    snapshot = manager.snapshot(second)
    assert snapshot.metrics["faithfulness"].mean == run2.metrics["faithfulness"].mean
    assert "dataset_name" not in snapshot.config


def test_failed_run_cannot_be_approved(indexed_container: Container) -> None:
    from tests.unit.test_evaluation import _FailingEvaluator

    failed = EvaluationService(indexed_container, evaluator=_FailingEvaluator()).run(limit=2)
    with pytest.raises(BaselineError, match="only successful"):
        BaselineManager(indexed_container).approve(failed.run_id, "should never work", "qa")


def test_degraded_configuration_fails_gate_and_keeps_baseline(indexed_container: Container) -> None:
    manager = BaselineManager(indexed_container)
    good = _run(indexed_container)
    baseline, _ = manager.approve(good.run_id, "reviewed initial baseline", "qa")

    degraded = _run(indexed_container, {"top_k": 1, "chunk_size": 200, "chunk_overlap": 20})
    gate = QualityGate(indexed_container).evaluate_run(degraded)
    assert gate.report.status == RegressionStatus.FAILED
    assert gate.report.failed_metrics
    assert any("Chunk size changed" in c for c in gate.report.possible_causes)
    assert gate.markdown_path is not None and gate.markdown_path.exists()
    stored = latest_report(indexed_container, degraded.run_id)
    assert stored is not None and stored["status"] == "FAILED"
    with indexed_container.database.session() as s:
        event = s.scalars(select(RegressionEvent).where(RegressionEvent.run_id == degraded.run_id)).one()
        assert event.status == "FAILED" and event.baseline_id == baseline.id

    # never replaced automatically, and explicit approval requires an override
    assert manager.active().id == baseline.id  # type: ignore[union-attr]
    with pytest.raises(BaselineError, match="explicit override"):
        manager.approve(degraded.run_id, "trying to approve a regression", "qa")
    overridden, _ = manager.approve(degraded.run_id, "accepted trade-off, documented", "qa", allow_regressed=True)
    assert manager.active().id == overridden.id  # type: ignore[union-attr]


def test_identical_rerun_has_no_quality_regression(indexed_container: Container) -> None:
    manager = BaselineManager(indexed_container)
    manager.approve(_run(indexed_container).run_id, "reviewed initial baseline", "qa")
    gate = QualityGate(indexed_container).evaluate_run(_run(indexed_container))
    assert gate.report.status in (RegressionStatus.PASS, RegressionStatus.WARNING)
    assert gate.report.failed_metrics == []
    for comp in gate.report.comparison.comparisons:  # type: ignore[union-attr]
        if comp.metric in (
            "faithfulness",
            "answer_relevancy",
            "context_precision",
            "context_recall",
            "answer_correctness",
        ):
            assert comp.absolute_difference == 0


def test_baseline_file_is_imported_into_fresh_database(tmp_path: Path) -> None:
    c1 = Container(make_settings(tmp_path), setup_observability=False)
    c1.ensure_corpus_indexed()
    run = _run(c1)
    baseline, _ = BaselineManager(c1).approve(run.run_id, "reviewed initial baseline", "qa")

    # a new environment (e.g. CI) with an empty database but the committed baseline file
    c2 = Container(make_settings(tmp_path), setup_observability=False)
    imported = BaselineManager(c2).active()
    assert imported is not None and imported.id == baseline.id
    assert imported.sample_scores == baseline.sample_scores
    c2.ensure_corpus_indexed()
    gate = QualityGate(c2).evaluate_run(_run(c2))
    assert gate.report.baseline_id == baseline.id and gate.report.equivalent

    corrupt = tmp_path / "corrupt" / "approved_baseline.json"
    corrupt.parent.mkdir()
    corrupt.write_text('{"baseline_id": 1}')
    c3 = Container(make_settings(tmp_path, baseline_file=corrupt), setup_observability=False)
    assert BaselineManager(c3).active() is None


def test_experiment_tracking(indexed_container: Container) -> None:
    tracker = ExperimentTracker(indexed_container)
    exp = tracker.run("smaller top-k", {"top_k": 2}, description="probe", limit=LIMIT)
    assert exp["status"] == "completed" and exp["run_id"] and exp["results"]["faithfulness"]["mean"] is not None
    snapshot = load_snapshot(indexed_container, exp["run_id"])
    assert snapshot is not None and snapshot.config["top_k"] == 2
    assert snapshot.config_fingerprint != indexed_container.config_fingerprint
    assert (indexed_container.settings.data_dir / "experiments" / f"{exp['experiment_id']}.json").exists()
    with pytest.raises(ValueError, match="Unsupported"):
        tracker.run("bad", {"admin_api_token": "x"})
    items, total = tracker.list()
    assert total == 1 and items[0]["is_baseline"] is False
    # experiments are never promoted automatically
    assert BaselineManager(indexed_container).active() is None
    with indexed_container.database.session() as s:
        assert s.scalars(select(Baseline)).all() == []


@pytest.mark.slow
def test_regression_cli_exit_codes(tmp_path: Path) -> None:
    """Run the CI entry point as a subprocess: INCONCLUSIVE (0/2), approve, PASS, degraded FAILED (1)."""
    env_file = tmp_path / ".env"
    data = tmp_path / "data"
    data.mkdir()
    import shutil

    shutil.copytree(ROOT / "data" / "documents", data / "documents")
    (data / "evaluation").mkdir()
    shutil.copy(ROOT / "data" / "evaluation" / "eval_dataset.json", data / "evaluation" / "eval_dataset.json")
    env = {
        "PATH": "/usr/bin:/bin",
        "DATA_DIR": str(data),
        "DOCUMENTS_DIR": str(data / "documents"),
        "EVAL_DATASET_PATH": str(data / "evaluation" / "eval_dataset.json"),
        "BASELINE_FILE": str(data / "baselines" / "approved_baseline.json"),
        "THRESHOLDS_PATH": str(ROOT / "config" / "quality_thresholds.json"),
        "QDRANT_PATH": str(data / "qdrant"),
        "ADMIN_API_TOKEN": ADMIN_TOKEN,
        "OTEL_EXPORTER_OTLP_ENDPOINT": "",
        "LOG_LEVEL": "ERROR",
    }
    env_file.write_text("")

    def run(*args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, *args], cwd=ROOT, env=env, capture_output=True, text=True, timeout=300, check=False
        )

    first = run("scripts/run_regression.py", "--limit", str(LIMIT), "--output", str(tmp_path / "r1.json"))
    assert first.returncode == 0, first.stderr
    r1 = json.loads((tmp_path / "r1.json").read_text())
    assert r1["status"] == "INCONCLUSIVE"
    strict = run("scripts/run_regression.py", "--run-id", r1["run_id"], "--fail-on-inconclusive")
    assert strict.returncode == 2, strict.stderr
    approve = run(
        "scripts/approve_baseline.py",
        "--run-id",
        r1["run_id"],
        "--reason",
        "bootstrap for test",
        "--approved-by",
        "pytest",
        "--token",
        ADMIN_TOKEN,
    )
    assert approve.returncode == 0, approve.stdout + approve.stderr
    degraded = run(
        "scripts/run_regression.py", "--limit", str(LIMIT), "--set", "top_k=1", "chunk_size=200", "chunk_overlap=20"
    )
    assert degraded.returncode == 1, degraded.stdout + degraded.stderr
