"""Display plan, APA captions, host-side fallback and APA tables (Phase 1e section 3).

These tests pin the interfaces the assembler/gate call:
figure_contract.display_plan/display_entries/caption_* and
generate_missing_displays, plus tables.apa_table/validate_apa_table/
write_apa_tables/apa_table_status and the extended audit_tables.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from src import figure_contract as fc
from src import tables as tables_mod

pytest.importorskip("matplotlib")

SPEC = {
    "task_type": "prediction",
    "required_displays": [
        {
            "id": "pred_tab1_sample",
            "kind": "table",
            "title": "Sample and Outcome Rate",
            "required": True,
            "main_text": True,
        },
        {
            "id": "pred_fig3_attribution",
            "kind": "figure",
            "title": "Feature Attribution",
            "required": True,
            "main_text": True,
            "graphic": "pred_fig3_attribution.pdf",
            "helper": "attribution_plot",
            "estimand": "feature_importance",
        },
        {
            "id": "pred_fig_a1_shap_beeswarm",
            "kind": "figure",
            "title": "SHAP Value Distribution by Feature",
            "required": False,
            "main_text": False,
        },
    ],
}


def _sidecar(**overrides: Any) -> dict[str, Any]:
    payload = {
        "schema_version": "2.0",
        "id": "pred_fig3_attribution",
        "kind": "attribution",
        "file": "pred_fig3_attribution.pdf",
        "sidecar": "fig_pred_fig3_attribution.json",
        "model": "XGBoost",
        "estimand": "feature_importance",
        "sample": "held-out test split",
        "partition": "test",
        "n": 3530,
        "binning": None,
        "values": [{"feature": "Prior math achievement", "shap_mean_abs": 0.89}],
        "tick_labels": ["Prior math achievement"],
        "encodings": {"units": "log-odds"},
        "apa_title": "Feature Attribution for XGBoost",
        "note": "Bars show mean absolute SHAP values in log-odds units.",
        "caption": "Feature Attribution for XGBoost. Bars show mean absolute SHAP values in log-odds units.",
        "caption_plain": "Feature Attribution for XGBoost. Bars show mean absolute SHAP values in log-odds units.",
        "source": "plot_helpers",
        "recorded": True,
    }
    payload.update(overrides)
    return payload


class TestDisplayPlan:
    def test_required_and_missing_exclude_optional_appendix_entries(self) -> None:
        results = {"tables_generated": ["pred_tab1_sample"]}
        plan = fc.display_plan(SPEC, results)
        assert plan["required"] == ["pred_tab1_sample", "pred_fig3_attribution"]
        assert plan["missing"] == ["pred_fig3_attribution"]
        assert plan["present"] == ["pred_tab1_sample"]
        appendix_ids = [entry["id"] for entry in plan["appendix"]]
        assert "pred_fig_a1_shap_beeswarm" in appendix_ids

    def test_present_figures_come_from_sidecars(self) -> None:
        results = {
            "tables_generated": ["pred_tab1_sample"],
            "figure_sidecars": [_sidecar()],
        }
        plan = fc.display_plan(SPEC, results)
        assert plan["missing"] == []
        assert plan["present"] == ["pred_tab1_sample", "pred_fig3_attribution"]
        entry = plan["entries"]["pred_fig3_attribution"]
        assert entry["title"] == "Feature Attribution for XGBoost"
        assert entry["note"].startswith("Note.")
        assert entry["graphic"] == "pred_fig3_attribution.pdf"

    def test_assembler_shape_and_order(self) -> None:
        entries = fc.display_entries(SPEC)
        assert [entry["id"] for entry in entries] == ["pred_tab1_sample", "pred_fig3_attribution"]
        figure = entries[1]
        for key in ("kind", "id", "title", "note", "graphic", "required", "main_text", "order"):
            assert key in figure
        table = entries[0]
        assert table["file"] == "tables/pred_tab1_sample.tex"

    def test_main_text_limit_is_reported(self) -> None:
        plan = fc.display_plan({"task_type": "prediction"})
        assert plan["family"] == "prediction"
        assert len(plan["main_text"]) == 7
        assert plan["excess_main_text"] == []

    def test_family_defaults_exist_for_every_family(self) -> None:
        for family in fc.FAMILIES:
            plan = fc.default_plan(family)
            assert plan["main"], family
            ids = [entry["id"] for entry in plan["main"]]
            assert len(ids) == len(set(ids)), family


class TestCaptions:
    def test_title_and_note_come_from_the_sidecar(self) -> None:
        sidecar = _sidecar()
        assert fc.caption_title_for(sidecar) == "Feature Attribution for XGBoost"
        note = fc.caption_note_for(sidecar)
        assert note.startswith("Note. ")
        assert "log-odds" in note

    def test_apa_parts_have_the_bold_number_and_italic_title(self) -> None:
        parts = fc.apa_caption_parts(_sidecar(), 3)
        assert parts["label"] == "Figure 3"
        assert parts["title"] == "Feature Attribution for XGBoost"
        assert r"\textit{Feature Attribution for XGBoost}" == parts["title_tex"]
        assert r"\textbf{Figure 3.}" in parts["caption_tex"]
        assert parts["block_plain"].startswith("Figure 3")

    def test_caption_for_with_number_is_apa_and_without_is_legacy(self) -> None:
        apa = fc.caption_for(_sidecar(), number=2)
        assert apa.splitlines()[0] == "Figure 2"
        legacy_sidecar = {
            "file": "calibration_curve.png",
            "estimand": "calibration_curve",
            "model": "XGBoost",
            "n": 120,
            "binning": {"scheme": "equal_frequency", "n_bins": 10},
        }
        legacy = fc.caption_for(legacy_sidecar)
        assert "Calibration curve" in legacy
        assert "XGBoost" in legacy
        assert "(n = 120)" in legacy

    def test_a_legacy_sidecar_still_gets_an_apa_title(self) -> None:
        sidecar = {"file": "love_plot.png", "estimand": "other", "model": "XGBoost", "n": 10}
        title = fc.caption_title_for(sidecar)
        assert title
        assert not fc.caption_note_for(sidecar).startswith("Figure")

    def test_figure_numbers_follow_the_plan(self) -> None:
        mapping = fc.figure_number_map(SPEC)
        assert mapping["pred_fig3_attribution"]["number"] == 1
        assert mapping["pred_tab1_sample"]["number"] == 1


class TestFallbackGeneration:
    RESULTS = {
        "estimand": "ATT",
        "analytic_n": 6142,
        "n_treated": 3844,
        "n_control": 2298,
        "estimates": {
            "M1": {
                "method_name": "M1 regression-adjustment (conditional effect)",
                "point_estimate": 0.018,
                "se": 0.01,
                "ci_lower": -0.001,
                "ci_upper": 0.037,
                "n_treated": 3844,
                "n_control": 2298,
            },
            "M2": {
                "method_name": "M2 propensity-score-matching (ATT)",
                "point_estimate": 0.003,
                "se": 0.008,
                "ci_lower": -0.013,
                "ci_upper": 0.02,
                "n_treated": 3837,
                "n_control": 3837,
            },
        },
        "balance_diagnostics": {
            "M2": {
                "pre_adjustment_smd": {"X1SEX": 0.05, "X1SES": 0.4},
                "post_adjustment_smd": {"X1SEX": 0.01, "X1SES": 0.03},
            }
        },
    }
    SPEC = {
        "task_type": "causal_soo",
        "required_displays": [
            {
                "id": "cau_fig1_forest",
                "kind": "figure",
                "title": "Forest Plot of Effect Estimates",
                "required": True,
                "main_text": True,
                "helper": "forest_plot",
                "estimand": "average_treatment_effect",
            },
            {
                "id": "cau_fig2_love",
                "kind": "figure",
                "title": "Standardized Mean Differences Before and After Adjustment",
                "required": True,
                "main_text": True,
                "helper": "love_plot",
                "estimand": "standardized_mean_difference",
            },
            {
                "id": "cau_fig3_overlap",
                "kind": "figure",
                "title": "Propensity Score Overlap Before and After Trimming",
                "required": True,
                "main_text": True,
                "helper": "overlap_plot",
                "estimand": "propensity_score",
            },
        ],
    }

    def _run(self, tmp_path: Path, results: dict[str, Any] | None = None) -> Path:
        run = tmp_path / "run"
        run.mkdir(exist_ok=True)
        payload = self.RESULTS if results is None else results
        (run / "results.json").write_text(json.dumps(payload), encoding="utf-8")
        (run / "data_report.json").write_text(
            json.dumps(
                {
                    "dataset": "hsls09_public",
                    "analytic_n": 6142,
                    "n_train": 4914,
                    "n_test": 1228,
                    "outcome_type": "binary",
                    "class_balance": {"1": 0.85},
                }
            ),
            encoding="utf-8",
        )
        return run

    def test_forest_and_love_are_generated_with_recorded_sidecars(self, tmp_path: Path) -> None:
        run = self._run(tmp_path)
        records = fc.generate_missing_displays(self.SPEC, self.RESULTS, str(run))
        by_id = {record["id"]: record for record in records}
        assert by_id["cau_fig1_forest"]["generated"] is True
        assert by_id["cau_fig2_love"]["generated"] is True
        assert by_id["cau_fig3_overlap"]["generated"] is False
        assert "propensity" in by_id["cau_fig3_overlap"]["reason"]
        for display_id in ("cau_fig1_forest", "cau_fig2_love"):
            assert (run / f"{display_id}.pdf").is_file()
            sidecar = json.loads((run / f"fig_{display_id}.json").read_text())
            assert sidecar["recorded"] is True
            assert sidecar["values"]
            assert sidecar["apa_title"]

    def test_an_existing_recorded_figure_is_not_regenerated(self, tmp_path: Path) -> None:
        run = self._run(tmp_path)
        first = fc.generate_missing_displays(self.SPEC, self.RESULTS, str(run))
        assert sum(1 for record in first if record["generated"]) == 2
        second = fc.generate_missing_displays(self.SPEC, self.RESULTS, str(run))
        assert second[0]["generated"] is False
        assert "present" in second[0]["reason"]

    def test_missing_data_is_reported_not_fabricated(self, tmp_path: Path) -> None:
        run = self._run(tmp_path, {"estimates": {}, "analytic_n": 10})
        records = fc.generate_missing_displays(self.SPEC, {"estimates": {}, "analytic_n": 10}, str(run))
        assert all(record["generated"] is False for record in records)
        assert all(record["reason"] for record in records)

    def test_attribution_is_generated_from_top_features(self, tmp_path: Path) -> None:
        run = self._run(tmp_path)
        results = {
            "analytic_n": 3530,
            "n_test": 3530,
            "shap_model": "XGBoost",
            "top_features": [
                {"feature": "X1TXMTSCOR", "shap_mean_abs": 0.89},
                {"feature": "X1SES", "shap_mean_abs": 0.4},
            ],
        }
        spec = {
            "task_type": "prediction",
            "required_displays": [
                {
                    "id": "pred_fig3_attribution",
                    "kind": "figure",
                    "title": "Feature Attribution",
                    "required": True,
                    "main_text": True,
                    "helper": "attribution_plot",
                    "estimand": "feature_importance",
                }
            ],
        }
        records = fc.generate_missing_displays(spec, results, str(run))
        assert records[0]["generated"] is True
        sidecar = json.loads((run / "fig_pred_fig3_attribution.json").read_text())
        labels = [row["feature"] for row in sidecar["values"]]
        assert "X1TXMTSCOR" not in " ".join(labels), "raw codes must be replaced by registry labels"


class TestApaTables:
    RESULTS = {
        "best_model": "XGBoost",
        "decision_threshold": 0.5,
        "all_models": {
            "XGBoost": {
                "auc": 0.8,
                "auc_ci_lower": 0.77,
                "auc_ci_upper": 0.83,
                "pr_auc": 0.2,
                "brier": 0.04,
                "brier_skill": 0.001,
                "recall_positive": 0.7,
                "precision_positive": 0.1,
            },
            "RandomForest": {"auc": 0.79, "auc_ci_lower": 0.76, "auc_ci_upper": 0.82},
        },
        "calibration": {"model": "XGBoost", "calibration_intercept": 0.04, "calibration_slope": 0.91, "n": 3530},
        "estimates": {
            "M1": {
                "method_name": "M1 regression-adjustment (conditional effect)",
                "point_estimate": 0.018,
                "se": 0.01,
                "ci_lower": -0.001,
                "ci_upper": 0.037,
                "n_treated": 3844,
                "n_control": 2298,
            }
        },
        "balance_diagnostics": {
            "M2": {"pre_adjustment_smd": {"X1SEX": 0.05}, "post_adjustment_smd": {"X1SEX": 0.01}}
        },
        "analytic_n": 6142,
        "n_treated": 3844,
        "n_control": 2298,
        "estimand": "ATT",
    }

    def test_apa_table_layout_rules(self) -> None:
        text = tables_mod.apa_table(
            "Sample and Outcome Rate",
            "tab:pred_tab1_sample",
            ["Sample", "n"],
            [["Analytic sample", "6{,}142"]],
            notes=["Outcome rate is the proportion with the outcome."],
            display_id="pred_tab1_sample",
        )
        assert "\\toprule" in text and "\\midrule" in text and "\\bottomrule" in text
        assert "\\caption{Sample and Outcome Rate}" in text
        assert "\\label{tab:pred_tab1_sample}" in text
        assert "\\begin{tabular}{" in text
        spec = text.split("\\begin{tabular}{", 1)[1].split("}", 1)[0]
        assert "|" not in spec
        assert "\\textit{Note.}" in text

    def test_a_long_table_uses_longtable(self) -> None:
        rows = [[f"row {index}", f"{index}.000"] for index in range(35)]
        text = tables_mod.apa_table("Long", "tab:long", ["Label", "Value"], rows)
        assert "\\begin{longtable}" in text
        assert "\\endfirsthead" in text

    def test_validate_apa_table_catches_layout_defects(self) -> None:
        bad = tables_mod.apa_table(
            "Caption", "tab:bad", ["A", "B"], [["X1PAREDU", "1.0"], ["x", "1.00"]]
        )
        codes = {finding["code"] for finding in tables_mod.validate_apa_table(bad)}
        assert "TABLE_APA_RAW_CODE" in codes
        assert "TABLE_APA_DECIMAL_PRECISION" in codes
        vertical = tables_mod.apa_table("C", "tab:v", ["A", "B"], [["a", "b"]]).replace(
            "\\begin{tabular}{lr}", "\\begin{tabular}{l|r}"
        )
        assert "TABLE_APA_VERTICAL_RULE" in {
            finding["code"] for finding in tables_mod.validate_apa_table(vertical)
        }
        rounded = tables_mod.apa_table("C", "tab:ci", ["A", "B"], [["x", "(.1, .2)"]])
        assert "TABLE_APA_CI_NOT_BRACKETED" in {
            finding["code"] for finding in tables_mod.validate_apa_table(rounded)
        }

    def test_model_performance_table_is_filled_from_models(self) -> None:
        built = tables_mod.build_apa_table(
            "pred_tab2_model_performance",
            {"task_type": "prediction"},
            self.RESULTS,
            data_report={"dataset": "hsls09_public", "n_test": 3530, "outcome_type": "binary"},
        )
        assert built is not None
        assert "AUC" in built["header"]
        assert "Calibration intercept" in built["header"]
        assert any("best model" in row[0] for row in built["rows"])
        assert built["notes"]

    def test_estimates_table_is_filled_from_estimates(self) -> None:
        built = tables_mod.build_apa_table(
            "cau_tab2_estimates", {"task_type": "causal_soo"}, self.RESULTS, labels={"X1SEX": "Sex"}
        )
        assert built is not None
        # Phase 1i section 4.2 I23: estimator names come from the method
        # registry; a row never prints the internal M id.
        assert built["rows"][0][0] == "Regression adjustment"
        assert all(
            "M" + str(number) not in row[0]
            for row in built["rows"]
            for number in range(1, 11)
        )
        assert built["rows"][0][3] == "[-0.001, 0.037]"

    def test_writing_required_tables_and_status(self, tmp_path: Path) -> None:
        spec = {
            "task_type": "causal_soo",
            "required_displays": [
                {
                    "id": "cau_tab2_estimates",
                    "kind": "table",
                    "title": "Effect Estimates by Estimator",
                    "required": True,
                    "main_text": True,
                }
            ],
        }
        output = tmp_path / "run"
        output.mkdir()
        (output / "data_report.json").write_text(
            json.dumps({"dataset": "hsls09_public", "analytic_n": 6142}), encoding="utf-8"
        )
        written = tables_mod.write_apa_tables(spec, self.RESULTS, str(output))
        assert written["n_written"] == 1
        tex = (output / "tables" / "cau_tab2_estimates.tex").read_text()
        assert r"\label{tab:cau_tab2_estimates}" in tex
        metadata = json.loads((output / "tables" / "cau_tab2_estimates.json").read_text())
        assert metadata["display_id"] == "cau_tab2_estimates"
        assert metadata["note"]
        status = tables_mod.apa_table_status(spec, self.RESULTS, output_dir=str(output))
        assert status["n_available"] == 1
        assert status["missing"] == []

    def test_audit_tables_reports_apa_layout(self, tmp_path: Path) -> None:
        output = tmp_path / "audit_run"
        tables = output / "tables"
        tables.mkdir(parents=True)
        bad_tex = tables_mod.apa_table("Caption", "tab:bad", ["A", "B"], [["a", "b"]]).replace(
            "\\begin{tabular}{lr}", "\\begin{tabular}{l|r}"
        )
        (tables / "bad.tex").write_text(bad_tex, encoding="utf-8")
        (tables / "bad.json").write_text(json.dumps({"display_id": "bad", "apa": True}), encoding="utf-8")
        codes = {finding["code"] for finding in tables_mod.audit_tables(str(output))}
        assert "TABLE_APA_VERTICAL_RULE" in codes


class TestFallbackFromRecordedPredictions:
    """Fallbacks for displays whose data the Analyst records as numbers."""

    @staticmethod
    def _prediction_results() -> dict[str, Any]:
        import numpy as np

        rng = np.random.RandomState(7)
        y_prob = rng.beta(1.5, 6.0, 800)
        y_true = (rng.random(800) < y_prob).astype(float)
        return {
            "analytic_n": 800,
            "n_test": 800,
            "best_model": "XGBoost",
            "test_predictions": {
                "y_true": y_true.tolist(),
                "y_prob": y_prob.tolist(),
                "model": "XGBoost",
                "partition": "test",
            },
            "calibration": {
                "model": "XGBoost",
                "base_rate": float(y_true.mean()),
                "calibration_intercept": 0.02,
                "calibration_slope": 0.95,
            },
        }

    @staticmethod
    def _spec(helper: str, display_id: str, kind: str = "figure") -> dict[str, Any]:
        return {
            "task_type": "prediction" if helper in ("roc_pr_plot", "calibration_plot") else "causal_soo",
            "required_displays": [
                {
                    "id": display_id,
                    "kind": kind,
                    "title": display_id.replace("_", " ").title(),
                    "required": True,
                    "main_text": True,
                    "helper": helper,
                    "estimand": "roc_pr_curves"
                    if helper == "roc_pr_plot"
                    else ("calibration_curve" if helper == "calibration_plot" else "propensity_score"),
                }
            ],
        }

    @staticmethod
    def _write_run(tmp_path: Path, results: dict[str, Any]) -> Path:
        run = tmp_path / "pred_run"
        run.mkdir(exist_ok=True)
        (run / "results.json").write_text(json.dumps(results, default=str), encoding="utf-8")
        (run / "data_report.json").write_text(
            json.dumps(
                {
                    "dataset": "hsls09_public",
                    "analytic_n": results.get("analytic_n", 800),
                    "n_test": results.get("n_test", 800),
                    "outcome_type": "binary",
                }
            ),
            encoding="utf-8",
        )
        return run

    def test_roc_pr_from_recorded_test_predictions(self, tmp_path: Path) -> None:
        results = self._prediction_results()
        run = self._write_run(tmp_path, results)
        spec = self._spec("roc_pr_plot", "pred_fig1_roc_pr")
        records = fc.generate_missing_displays(spec, results, str(run))
        assert records[0]["generated"] is True, records[0]["reason"]
        sidecar = json.loads((run / "fig_pred_fig1_roc_pr.json").read_text())
        assert sidecar["recorded"] is True
        assert sidecar["values"]["models"]
        assert 0.0 <= sidecar["values"]["models"]["XGBoost"]["auc"] <= 1.0
        assert (run / "pred_fig1_roc_pr.pdf").is_file()

    def test_roc_pr_from_recorded_curves_prefers_the_curves(self, tmp_path: Path) -> None:
        results = self._prediction_results()
        model = {
            "fpr": [0.0, 0.1, 1.0],
            "tpr": [0.0, 0.6, 1.0],
            "auc": 0.81,
            "auc_ci_lower": 0.77,
            "auc_ci_upper": 0.85,
            "precision": [1.0, 0.5, 0.1],
            "recall": [0.0, 0.6, 1.0],
            "pr_auc": 0.22,
        }
        results["roc_curves"] = {"XGBoost": model, "RandomForest": dict(model, auc=0.79)}
        run = self._write_run(tmp_path, results)
        spec = self._spec("roc_pr_plot", "pred_fig1_roc_pr")
        records = fc.generate_missing_displays(spec, results, str(run))
        assert records[0]["generated"] is True, records[0]["reason"]
        sidecar = json.loads((run / "fig_pred_fig1_roc_pr.json").read_text())
        assert len(sidecar["values"]["models"]) == 2

    def test_calibration_from_recorded_test_predictions(self, tmp_path: Path) -> None:
        results = self._prediction_results()
        run = self._write_run(tmp_path, results)
        spec = self._spec("calibration_plot", "pred_fig2_calibration")
        records = fc.generate_missing_displays(spec, results, str(run))
        assert records[0]["generated"] is True, records[0]["reason"]
        sidecar = json.loads((run / "fig_pred_fig2_calibration.json").read_text())
        assert sidecar["populated_bins"] >= 5
        assert sidecar["binning"]["scheme"] == "equal_frequency"

    def test_overlap_from_recorded_propensity_scores(self, tmp_path: Path) -> None:
        import numpy as np

        rng = np.random.RandomState(3)
        results = {
            "analytic_n": 900,
            "estimates": {"M2": {"method_name": "M2 propensity-score-matching (ATT)"}},
            "positivity_diagnostics": {"trim_thresholds": [0.05, 0.95]},
            "propensity_scores": {
                "treated": rng.beta(2, 3, 400).tolist(),
                "comparison": rng.beta(3, 3, 500).tolist(),
            },
        }
        run = self._write_run(tmp_path, results)
        spec = self._spec("overlap_plot", "cau_fig3_overlap")
        records = fc.generate_missing_displays(spec, results, str(run))
        assert records[0]["generated"] is True, records[0]["reason"]
        sidecar = json.loads((run / "fig_cau_fig3_overlap.json").read_text())
        assert sidecar["recorded"] is True
        assert sidecar["values"]["group_n"]

    def test_an_invalid_prediction_record_is_reported_not_fabricated(self, tmp_path: Path) -> None:
        results = {"analytic_n": 800, "test_predictions": {"y_true": [0, 1], "y_prob": [0.1, 0.2]}}
        run = self._write_run(tmp_path, results)
        spec = self._spec("roc_pr_plot", "pred_fig1_roc_pr")
        records = fc.generate_missing_displays(spec, results, str(run))
        assert records[0]["generated"] is False
        assert records[0]["reason"]


class TestInvarianceLadderTable:
    def test_the_real_ladder_shape_is_rendered(self) -> None:
        results = {
            "measurement_results": {
                "P6_invariance": {
                    "X1SEX": {
                        "steps": {
                            "configural": {
                                "fit": {"chisq": 120.5, "df": 13, "cfi": 0.99, "rmsea": 0.03},
                                "converged": True,
                                "status": "ran",
                            },
                            "metric": {
                                "fit": {"chisq": 130.1, "df": 19, "cfi": 0.985, "rmsea": 0.04},
                                "converged": True,
                                "status": "ran",
                                "delta_cfi": 0.005,
                                "delta_rmsea": 0.01,
                                "holds": True,
                            },
                        },
                        "highest_level_held": "metric",
                        "stopped_at": "scalar",
                        "decision_rule": "delta CFI < .01 and delta RMSEA < .015",
                    }
                }
            }
        }
        built = tables_mod.build_apa_table(
            "psy_tab0_invariance",
            {"task_type": "psychometrics"},
            results,
            labels={"X1SEX": "Student sex"},
        )
        assert built is not None
        assert "Delta CFI" in built["header"]
        configural, metric = built["rows"][0], built["rows"][1]
        assert configural[1] == "configural"
        assert configural[6] == "--" and configural[7] == "--"
        assert configural[8] == "Reference"
        assert metric[6] == ".005"
        assert metric[8] == "Yes"
        joined_notes = " ".join(built["notes"])
        # Phase 1h 4.1: a table note is prose, so the ladder reports what it
        # found in words instead of the recorded rule-code form ("highest level
        # held = metric").  The facts the old expectation pinned are still
        # carried: the held level, the stop, and the decision rule.
        assert "highest level held was metric" in joined_notes
        assert "the ladder stopped at scalar" in joined_notes
        assert "highest level held =" not in joined_notes
        assert "Delta CFI is less than .01" in joined_notes
        assert "delta RMSEA is less than .015" in joined_notes

    def test_an_error_only_block_is_not_a_table(self) -> None:
        results = {
            "measurement_results": {
                "P6_invariance": {"X1SEX": {"error": "R script invariance_ladder.R error"}}
            }
        }
        assert (
            tables_mod.build_apa_table(
                "psy_tab0_invariance", {"task_type": "psychometrics"}, results
            )
            is None
        )


class TestInvarianceDisplayPlan:
    def test_the_invariance_family_uses_the_loadings_figure(self) -> None:
        # the calibration spec keeps the information figure; the invariance spec's
        # required mapping replaces it with the loadings figure (no IRT block there).
        plan = fc.default_plan("psychometric")
        entries = {entry["id"]: entry for entry in plan["main"]}
        assert "psy_fig1_information" in entries
        invariance = {
            entry["id"]: entry
            for entry in fc.REQUIRED_DISPLAYS_BY_SPEC["psy_hsls_matheff_invariance"]
        }
        assert "psy_fig1_loadings" in invariance
        assert "psy_fig1_information" not in invariance
        spec = {"task_type": "psychometrics"}
        assert "psy_fig1_information" in fc.required_display_ids(spec)

    def test_the_invariance_spec_plan_has_loadings_at_order_six(self) -> None:
        entries = fc.REQUIRED_DISPLAYS_BY_SPEC["psy_hsls_matheff_invariance"]
        by_id = {entry["id"]: entry for entry in entries}
        assert by_id["psy_fig1_loadings"]["helper"] == "loadings_dotplot"
        assert by_id["psy_fig1_loadings"]["order"] == 6
        assert by_id["psy_fig2_dif"]["order"] == 7
        assert "psy_fig1_information" not in by_id

