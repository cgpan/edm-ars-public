"""Phase 1i round-1: the analysis-output contract that feeds the ROC/PR figure.

Round-1 ho_pred blocked with required_display_missing for pred_fig1_roc_pr:
results.json recorded all_models metrics but neither results.roc_curves nor
results.test_predictions, so the host roc_pr_plot fallback (registered by the
display owner) had nothing to draw. The block was correct; the analysis output
was incomplete.

This module owns the producer-side record: exact instruction text for the
Analyst and the one classified display retry, structure checks, and a
production-path test that the recorded shape actually makes the fallback build
the figure with the selected model and the recorded partition n.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from src import analysis_output_contract as contract
from src import figure_contract

ROOT = Path(__file__).resolve().parents[1]

SPEC = {
    "task_type": "prediction",
    "research_question": "Which students are predicted to attend college?",
    "required_displays": [
        {"id": "pred_fig1_roc_pr", "kind": "figure", "required": True}
    ],
}

MODELS = {
    "LogisticRegression": {
        "auc": 0.780,
        "auc_ci_lower": 0.760,
        "auc_ci_upper": 0.800,
    },
    "StackingEnsemble": {
        "auc": 0.823,
        "auc_ci_lower": 0.798,
        "auc_ci_upper": 0.847,
    },
}


def _curve(auc: float) -> dict:
    return {
        "fpr": [0.0, 0.1, 0.3, 0.6, 1.0],
        "tpr": [0.0, 0.4, 0.7, 0.9, 1.0],
        "auc": auc,
        "auc_ci_lower": auc - 0.03,
        "auc_ci_upper": auc + 0.02,
        "precision": [0.8, 0.6, 0.4, 0.2],
        "recall": [0.0, 0.3, 0.7, 1.0],
        "pr_auc": 0.61,
    }


def _results(*, with_curves: bool) -> dict:
    results: dict = {
        "best_model": "StackingEnsemble",
        "best_single_model": "LogisticRegression",
        "primary_metric": "AUC",
        "best_metric_value": 0.823,
        "all_models": MODELS,
        "calibration": {
            "n": 400,
            "model": "StackingEnsemble",
            "prediction_scale": "calibrated",
            "base_rate": 0.243,
        },
    }
    if with_curves:
        results["roc_curves"] = {
            "LogisticRegression": _curve(0.780),
            "StackingEnsemble": _curve(0.823),
        }
    return results


def _run_dir(tmp_path: Path, *, with_curves: bool) -> Path:
    cell = tmp_path / "cell"
    cell.mkdir()
    (cell / "results.json").write_text(json.dumps(_results(with_curves=with_curves)), encoding="utf-8")
    (cell / "data_report.json").write_text(
        json.dumps({"n_test": 400, "n_train": 1600, "analytic_n": 2000}), encoding="utf-8"
    )
    (cell / "research_spec.json").write_text(json.dumps(SPEC), encoding="utf-8")
    return cell


class TestContractInstruction:
    def test_the_instruction_names_both_accepted_shapes(self) -> None:
        text = contract.roc_curves_instruction()
        assert "results['roc_curves']" in text
        assert "fpr" in text and "tpr" in text and "precision" in text and "recall" in text
        assert "test_predictions" in text
        assert "best_model" in text
        assert "REQUIRED" in text

    def test_the_display_retry_carries_the_shape_instruction(self) -> None:
        retry = {
            "instructions": "Record the missing result arrays for these displays.",
            "missing_arrays": {"pred_fig1_roc_pr": ["results.roc_curves|results.test_predictions"]},
        }
        text = contract.display_retry_instructions(retry)
        assert "results['roc_curves']" in text
        assert "sklearn.metrics.roc_curve" in text
        assert "Save results.json" in text


class TestContractProblems:
    def test_missing_curves_are_reported_for_a_prediction_cell(self) -> None:
        problems = contract.contract_problems(_results(with_curves=False))
        assert problems
        assert "roc_curves" in problems[0]
        assert "test_predictions" in problems[0]

    def test_recorded_curves_are_clean(self) -> None:
        assert contract.contract_problems(_results(with_curves=True)) == []

    def test_a_malformed_curve_record_is_not_usable(self) -> None:
        results = _results(with_curves=True)
        results["roc_curves"] = {"StackingEnsemble": {"auc": 0.9}}
        problems = contract.contract_problems(results)
        assert problems
        assert "no entry carries" in problems[0]


class TestFallbackBuildsFromTheRecordedShape:
    def test_the_required_roc_figure_is_built_from_the_recorded_curves(
        self, tmp_path: Path
    ) -> None:
        cell = _run_dir(tmp_path, with_curves=True)
        outcomes = figure_contract.generate_missing_displays(
            SPEC, _results(with_curves=True), str(cell)
        )
        roc = [item for item in outcomes if item.get("id") == "pred_fig1_roc_pr"]
        assert roc and roc[0]["generated"] is True, roc
        assert (cell / "pred_fig1_roc_pr.pdf").is_file()
        # The fallback draws the selected model and records the partition n
        # from data_report.n_test (never hardcoded): the shape contract must
        # feed it both, or the page check's "missing selected model" returns.
        sidecar = json.loads(
            (cell / "fig_pred_fig1_roc_pr.json").read_text(encoding="utf-8")
        )
        assert "Stacking ensemble" in sidecar["models"], sidecar["models"]
        assert sidecar["n"] == 400
        assert sidecar["partition"] == "test"

    def test_without_the_arrays_the_figure_is_not_fabricated(self, tmp_path: Path) -> None:
        cell = _run_dir(tmp_path, with_curves=False)
        outcomes = figure_contract.generate_missing_displays(
            SPEC, _results(with_curves=False), str(cell)
        )
        roc = [item for item in outcomes if item.get("id") == "pred_fig1_roc_pr"]
        assert roc and roc[0]["generated"] is False, roc
        assert not (cell / "pred_fig1_roc_pr.pdf").exists()

# ---------------------------------------------------------------------------
# Production path on the round-1 recorded artifacts (Lead item: the last
# producer item before round 2).
# ---------------------------------------------------------------------------

PAIRED_CELL = ROOT / "output" / "p1i_smoke_r1_paired_prediction_dropout_r1"
HO_PRED_CELL = ROOT / "output" / "p1i_smoke_r1_ho_pred_college_application_r1"


class TestRecordedRoundOneArtifacts:
    def test_paired_roc_curves_are_recovered_from_its_recorded_figure(self) -> None:
        if not (PAIRED_CELL / "fig_pred_fig1_roc_pr.json").is_file():
            pytest.skip("the round-1 recorded cells are not in this checkout")
        results = json.loads((PAIRED_CELL / "results.json").read_text(encoding="utf-8"))
        assert contract.recorded_roc_curves_problem(results) != ""
        recorded = contract.roc_curves_from_recorded_figure(str(PAIRED_CELL))
        assert len(recorded) == 4, sorted(recorded)
        for name, curve in recorded.items():
            assert curve["fpr"] and curve["tpr"]
            assert curve["precision"] and curve["recall"]
            assert isinstance(curve["auc"], float) and 0.0 <= curve["auc"] <= 1.0
        assert contract.record_roc_curves_from_figure(results, str(PAIRED_CELL)) is results
        assert contract.recorded_roc_curves_problem(results) == ""
        # Idempotent, and it never overwrites an analysis-recorded array.
        before = json.dumps(results["roc_curves"], sort_keys=True)
        contract.record_roc_curves_from_figure(results, str(PAIRED_CELL))
        assert json.dumps(results["roc_curves"], sort_keys=True) == before
        assert results["roc_curves_source"].startswith("recovered from the recorded figure")

    def test_the_paired_record_is_recovered_and_the_selected_model_gap_is_honest(
        self, tmp_path: Path
    ) -> None:
        if not (PAIRED_CELL / "results.json").is_file():
            pytest.skip("the round-1 recorded cells are not in this checkout")
        cell = tmp_path / "paired"
        cell.mkdir()
        for name in ("results.json", "data_report.json", "research_spec.json"):
            source = PAIRED_CELL / name
            if source.is_file():
                (cell / name).write_text(source.read_text(encoding="utf-8"), encoding="utf-8")
        results = json.loads((cell / "results.json").read_text(encoding="utf-8"))
        contract.record_roc_curves_from_figure(results, str(PAIRED_CELL))
        (cell / "results.json").write_text(json.dumps(results), encoding="utf-8")
        # The recovered coordinates are usable by the fallback's parser...
        curves, _derived, _single = figure_contract._curves_from_results(results)
        assert len(curves) == 4
        # ...but the recorded figure omitted the selected StackingEnsemble, so
        # the plot contract correctly refuses to redraw it from these curves:
        # the remaining gap is exactly the array the new REQUIRED contract
        # demands (best_model coordinates), not a missing figure producer.
        assert "StackingEnsemble" not in results["roc_curves"]
        spec = json.loads((cell / "research_spec.json").read_text(encoding="utf-8"))
        outcomes = figure_contract.generate_missing_displays(spec, results, str(cell))
        roc = [item for item in outcomes if item.get("id") == "pred_fig1_roc_pr"]
        assert roc and roc[0]["generated"] is False, roc
        assert "Stacking ensemble" in str(roc[0]["reason"])
        assert not (cell / "pred_fig1_roc_pr.pdf").exists()

    def test_ho_pred_has_no_recorded_curve_data_and_is_not_fabricated(
        self, tmp_path: Path
    ) -> None:
        if not (HO_PRED_CELL / "results.json").is_file():
            pytest.skip("the round-1 recorded cells are not in this checkout")
        results = json.loads((HO_PRED_CELL / "results.json").read_text(encoding="utf-8"))
        problems = contract.contract_problems(results)
        assert problems and "roc_curves" in problems[0]
        assert contract.roc_curves_from_recorded_figure(str(HO_PRED_CELL)) == {}
        # The frozen round-1 cell stays correctly blocked: no figure is drawn.
        cell = tmp_path / "ho_pred"
        cell.mkdir()
        for name in ("results.json", "data_report.json", "research_spec.json"):
            source = HO_PRED_CELL / name
            if source.is_file():
                (cell / name).write_text(source.read_text(encoding="utf-8"), encoding="utf-8")
        spec = json.loads((cell / "research_spec.json").read_text(encoding="utf-8"))
        outcomes = figure_contract.generate_missing_displays(spec, results, str(cell))
        roc = [item for item in outcomes if item.get("id") == "pred_fig1_roc_pr"]
        assert roc and roc[0]["generated"] is False, roc
        assert not (cell / "pred_fig1_roc_pr.pdf").exists()