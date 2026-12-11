"""Pipeline-level metrics are measured even when a run aborted.

A paired study that can only compare quality metrics answers 'not comparable'
when one arm never produced a manuscript -- which is precisely the outcome the
study exists to detect. completed, paper_produced and released come from files
the run wrote (or failed to write), so an aborted run reads as 0 rather than as
unmeasured.
"""
from __future__ import annotations

import json
from pathlib import Path

from src.evaluation import METRICS, compute_run_metrics


def _run(root: Path, *, state: str, pdf: bool = False, released: bool | None = None) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "checkpoint.json").write_text(
        json.dumps({"current_state": state}), encoding="utf-8"
    )
    if pdf:
        (root / "paper.pdf").write_bytes(b"%PDF-1.4 fake")
    if released is not None:
        (root / "run_status.json").write_text(
            json.dumps({"released": released}), encoding="utf-8"
        )
    return root


class TestPipelineMetrics:
    def test_the_three_outcomes_are_in_the_metric_set(self) -> None:
        for name in ("completed", "paper_produced", "released"):
            assert name in METRICS

    def test_an_aborted_run_is_zero_not_none(self, tmp_path: Path) -> None:
        metrics = compute_run_metrics(_run(tmp_path / "r", state="ABORTED"))
        assert metrics.values["completed"] == 0.0
        assert metrics.values["paper_produced"] == 0.0
        assert metrics.values["released"] == 0.0

    def test_a_completed_run_with_a_pdf_is_one(self, tmp_path: Path) -> None:
        run = _run(tmp_path / "r", state="COMPLETED", pdf=True, released=True)
        metrics = compute_run_metrics(run)
        assert metrics.values["completed"] == 1.0
        assert metrics.values["paper_produced"] == 1.0
        assert metrics.values["released"] == 1.0

    def test_a_completed_but_unreleased_run_is_not_released(self, tmp_path: Path) -> None:
        run = _run(tmp_path / "r", state="COMPLETED", pdf=True, released=False)
        assert compute_run_metrics(run).values["released"] == 0.0

    def test_a_missing_checkpoint_reads_as_not_completed(self, tmp_path: Path) -> None:
        metrics = compute_run_metrics(tmp_path)
        assert metrics.values["completed"] == 0.0

    def test_quality_metrics_stay_unmeasured_for_an_aborted_run(self, tmp_path: Path) -> None:
        metrics = compute_run_metrics(_run(tmp_path / "r", state="ABORTED"))
        assert metrics.values["blocking_findings"] is None
        assert "blocking_findings" in metrics.missing
