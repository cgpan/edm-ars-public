"""Phase 1j round four Part 6: per-model test predictions and one calculator.

Synthetic predictions for three models, ties included: the metric table's AUC
and the ROC figure's curve come from src.prediction_curves (one function), the
AUC agrees with sklearn's roc_auc_score, and the fallback (no per-model
predictions) keeps the analysis's recorded numbers and records whose they are.
No model call, no network.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from src import analysis_output_contract as contract
from src import figure_contract
from src import prediction_curves
from src import tables


def _synthetic_predictions() -> tuple[np.ndarray, dict[str, list[float]]]:
    # 60 test rows, twenty positives, three models, and deliberate ties: the
    # score arrays are rounded to quarter-ish steps so several rows share a score.
    # (The old figure fallback needs at least 50 rows.)
    y_true = np.array([1] * 20 + [0] * 40, dtype=float)
    rng = np.random.RandomState(11)

    def score(noise: float) -> list[float]:
        raw = y_true * 1.0 + rng.normal(0.0, noise, y_true.size)
        return [float(value) for value in np.round(raw * 4.0) / 4.0]

    return y_true, {
        "model_a": score(0.6),
        "model_b": score(1.0),
        "model_c": score(1.6),
    }


def _results(y_true, models, *, recorded_auc: float = 0.11,
             with_curves: bool = False) -> dict:
    results = {
        "best_model": "model_a",
        "primary_metric": "AUC",
        "test_predictions": {
            "y_true": [float(value) for value in y_true],
            "models": {name: list(values) for name, values in models.items()},
            "partition": "test",
        },
        "all_models": {
            name: {
                "auc": recorded_auc,
                "auc_ci_lower": 0.01,
                "auc_ci_upper": 0.21,
                "pr_auc": 0.3,
                "brier": 0.2,
                "brier_skill": 0.1,
            }
            for name in models
        },
        "calibration": {"model": "model_a", "brier": 0.2},
    }
    if with_curves:
        results["roc_curves"] = {
            "analyst_model": {
                "fpr": [0.0, 0.2, 1.0],
                "tpr": [0.0, 0.6, 1.0],
                "auc": 0.5,
                "precision": [1.0, 1.0, 0.25],
                "recall": [0.0, 0.6, 1.0],
                "pr_auc": 0.5,
            },
        }
    return results


def test_the_auc_agrees_with_sklearn_for_every_model_with_ties() -> None:
    y_true, models = _synthetic_predictions()
    # The synthetic scores really do contain ties.
    assert any(len(set(values)) < len(values) for values in models.values())
    curves = prediction_curves.per_model_curves(_results(y_true, models))
    assert curves is not None
    assert set(curves) == set(models)
    for name, scores in models.items():
        expected = roc_auc_score(y_true, scores)
        assert curves[name]["auc"] == pytest.approx(expected, abs=1e-12)
        # One curve point per distinct score: the trapezoid of the recorded
        # curve is the same rank AUC (the existing fallback's tie handling).
        fpr = np.asarray(curves[name]["fpr"])
        tpr = np.asarray(curves[name]["tpr"])
        trapezoid = getattr(np, "trapezoid", None) or getattr(np, "trapz")
        assert float(trapezoid(tpr, fpr)) == pytest.approx(expected, abs=1e-12)
        assert len(fpr) == len(tpr)
        assert fpr[0] == 0.0 and tpr[0] == 0.0


def test_the_ci_is_one_method_for_all_models_and_repeats() -> None:
    y_true, models = _synthetic_predictions()
    results = _results(y_true, models)
    curves = prediction_curves.per_model_curves(results, n_boot=60, seed=42)
    again = prediction_curves.per_model_curves(results, n_boot=60, seed=42)
    for name in models:
        assert curves[name]["auc_ci_lower"] is not None
        assert curves[name]["auc_ci_lower"] <= curves[name]["auc"] <= curves[name]["auc_ci_upper"]
        assert curves[name]["auc_ci_lower"] == pytest.approx(again[name]["auc_ci_lower"])
        assert curves[name]["auc_ci_upper"] == pytest.approx(again[name]["auc_ci_upper"])


def test_the_metric_table_prints_the_computed_auc_and_ci() -> None:
    y_true, models = _synthetic_predictions()
    results = _results(y_true, models, recorded_auc=0.11)
    curves = prediction_curves.per_model_curves(results)
    table = tables._build_prediction_performance(
        results, {"outcome_type": "binary", "n_test": 60}, {}, "prediction"
    )
    assert table is not None
    assert "AUC" in table["header"]
    auc_column = table["header"].index("AUC")
    ci_column = table["header"].index("AUC 95\\% CI")
    rows = {row[0].split(" (best model)")[0]: row for row in table["rows"]}
    for name in models:
        computed = curves[name]
        row = rows[tables._model_display(name)]
        expected_auc = tables._apa_number(computed["auc"], bounded=True)
        assert row[auc_column] == expected_auc
        assert row[auc_column] != tables._apa_number(0.11, bounded=True)
        expected_ci = tables._apa_ci(
            computed["auc_ci_lower"], computed["auc_ci_upper"], bounded=True
        )
        assert row[ci_column] == expected_ci
    notes = " ".join(table["notes"])
    assert "computed from the recorded per-model test predictions" in notes


def test_the_roc_figure_uses_the_same_computed_curves() -> None:
    y_true, models = _synthetic_predictions()
    results = _results(y_true, models)
    curves = prediction_curves.per_model_curves(results)
    figure_curves, derived, single_model = figure_contract._curves_from_results(results)
    assert derived is True
    assert single_model is None
    assert len(figure_curves) == 3
    names = [curve["name"] for curve in figure_curves]
    assert names == sorted(models, key=lambda name: -curves[name]["auc"])
    for curve in figure_curves:
        assert curve["auc"] == pytest.approx(curves[curve["name"]]["auc"])
        assert curve["fpr"] == curves[curve["name"]]["fpr"]
        assert curve["tpr"] == curves[curve["name"]]["tpr"]


def test_the_analysis_output_contract_accepts_the_per_model_shape() -> None:
    y_true, models = _synthetic_predictions()
    results = _results(y_true, models)
    assert contract.recorded_roc_curves_problem(results) == ""
    assert contract.prediction_display_array_gaps(results) == {}


def test_the_fallback_keeps_the_analysed_numbers_when_predictions_are_missing() -> None:
    y_true, models = _synthetic_predictions()
    with_curves = _results(y_true, models, with_curves=True)
    del with_curves["test_predictions"]
    assert prediction_curves.per_model_curves(with_curves) is None
    # The figure keeps today's behaviour: the Analyst's roc_curves are drawn.
    curves, derived, single = figure_contract._curves_from_results(with_curves)
    assert derived is False and single is None
    assert curves[0]["name"] == "analyst_model"
    assert curves[0]["auc"] == pytest.approx(0.5)
    # The table keeps today's behaviour and says the numbers are the Analyst's.
    table = tables._build_prediction_performance(
        with_curves, {"outcome_type": "binary", "n_test": 60}, {}, "prediction"
    )
    assert table is not None
    notes = " ".join(table["notes"])
    assert "the analysis's own recorded values" in notes
    auc_column = table["header"].index("AUC")
    rows = {row[0].split(" (best model)")[0]: row for row in table["rows"]}
    assert rows[tables._model_display("model_a")][auc_column] == tables._apa_number(0.11, bounded=True)


def test_the_round_one_single_model_shape_keeps_the_old_fallback() -> None:
    y_true, models = _synthetic_predictions()
    legacy = {
        "test_predictions": {
            "y_true": [float(value) for value in y_true],
            "y_prob": list(models["model_b"]),
            "model": "legacy_model",
            "partition": "test",
        },
        "all_models": {"legacy_model": {"auc": roc_auc_score(y_true, models["model_b"])}},
        "calibration": {"model": "legacy_model", "base_rate": float(y_true.mean())},
    }
    # A single-model record is not the per-model contract: the one calculator
    # leaves it alone, and the figure's existing fallback still reads it.
    assert prediction_curves.per_model_curves(legacy) is None
    curves, derived, single_model = figure_contract._curves_from_results(legacy)
    assert derived is True
    assert single_model == "legacy_model"
    assert curves[0]["auc"] == pytest.approx(roc_auc_score(y_true, models["model_b"]))


# ---------------------------------------------------------------------------
# Round five (2026-11-08): adoption makes the calculator's per-model numbers the
# citable ones (the Analyst's stay under *_analyst), the table's PR-AUC column
# comes from the same calculator, and a model that falls back is named in the
# note. No model call, no network.
# ---------------------------------------------------------------------------


def _adoption_orchestrator(tmp_path: Path):
    from types import SimpleNamespace

    from src.orchestrator import Orchestrator

    orch = object.__new__(Orchestrator)
    orch.ctx = SimpleNamespace(
        output_dir=str(tmp_path),
        research_spec={"task_type": "prediction", "primary_metric": "AUC"},
        data_report={"outcome_type": "binary", "n_test": 60},
        errors=[],
        log=[],
        results_object=None,
        primary_estimate_retried=False,
    )
    return orch


def test_adoption_makes_the_computed_auc_the_citable_number(tmp_path: Path) -> None:
    from src import numbers

    y_true, models = _synthetic_predictions()
    results = _results(y_true, models, recorded_auc=0.11)
    orch = _adoption_orchestrator(tmp_path)
    adopted = orch._adopt_analysis_result(copy.deepcopy(results))
    curves = prediction_curves.per_model_curves(adopted)
    assert curves is not None
    for name in models:
        row = adopted["all_models"][name]
        assert row["auc"] == pytest.approx(curves[name]["auc"])
        assert row["auc_ci_lower"] == pytest.approx(curves[name]["auc_ci_lower"])
        assert row["auc_ci_upper"] == pytest.approx(curves[name]["auc_ci_upper"])
        assert row["pr_auc"] == pytest.approx(curves[name]["pr_auc"])
        # The Analyst's recorded numbers are kept for audit, never citable.
        assert row["auc_analyst"] == pytest.approx(0.11)
        assert row["auc_ci_lower_analyst"] == pytest.approx(0.01)
        assert row["pr_auc_analyst"] == pytest.approx(0.3)
    inventory = {entry.source: entry for entry in numbers.inventory(adopted)}
    for name in models:
        cited = inventory["results.all_models." + name + ".auc"]
        assert cited.value == pytest.approx(curves[name]["auc"])
    assert not any("_analyst" in source for source in inventory)
    # The best model's citable value follows the computed numbers too.
    assert adopted["best_metric_value"] == pytest.approx(
        adopted["all_models"][adopted["best_model"]]["auc"]
    )
    # Idempotent: a second adoption changes nothing.
    again = orch._adopt_analysis_result(copy.deepcopy(adopted))
    assert json.dumps(again, sort_keys=True) == json.dumps(adopted, sort_keys=True)


def test_the_canonical_keys_follow_the_calculator_after_the_real_adoption_order(
    tmp_path: Path,
) -> None:
    from src import derived_metrics, numbers, writer_contract

    y_true, models = _synthetic_predictions()
    results = _results(y_true, models, recorded_auc=0.11)
    # The production order: enrich first, then adopt. The round-five tests called
    # _adopt_analysis_result without the enrichment step, which is why they
    # missed the stale canonical keys.
    enriched, _ = derived_metrics.enrich_artifacts(
        str(tmp_path), copy.deepcopy(results), {}
    )
    orch = _adoption_orchestrator(tmp_path)
    adopted = orch._adopt_analysis_result(enriched)
    # The two artifacts now agree: no conflicts, no critical findings, no
    # ALTERNATIVE line in the Writer's canonical block.
    assert derived_metrics.canonical_summary(adopted)["conflicts"] == []
    assert writer_contract.canonical_key_findings(adopted) == []
    block, _info = writer_contract.canonical_block(adopted)
    assert "ALTERNATIVE" not in block
    # The keys hold the calculator's numbers; the pre-adoption values are audit
    # keys only and were never moved to alternative_estimates.
    curves = prediction_curves.per_model_curves(adopted)
    best = adopted["best_model"]
    summary = derived_metrics.canonical_summary(adopted)
    assert adopted["best_model_ci_standard"] == pytest.approx(
        summary["intervals"]["best_model_ci_standard"]["canonical"]
    )
    assert adopted["best_single_model_ci_standard"] == pytest.approx(
        summary["intervals"]["best_single_model_ci_standard"]["canonical"]
    )
    assert adopted["best_model_ci_standard_analyst"] == [0.01, 0.21]
    assert adopted["best_single_model_ci_standard_analyst"] == [0.01, 0.21]
    assert adopted["best_metric_value"] == pytest.approx(curves[best]["auc"])
    assert adopted["best_metric_value_analyst"] == pytest.approx(0.11)
    alternatives = adopted.get("alternative_estimates") or {}
    assert not any(key.endswith("_ci_standard") for key in alternatives)
    # numbers.inventory holds one value for each bound of the best model's CI,
    # the calculator's, and no audit key.
    inventory = {entry.source: entry for entry in numbers.inventory(adopted)}
    for index, bound in enumerate(("auc_ci_lower", "auc_ci_upper")):
        entry = inventory["results.best_model_ci_standard." + str(index)]
        assert entry.value == pytest.approx(curves[best][bound])
    assert not any("_analyst" in source for source in inventory)
    # A second adoption changes nothing.
    again = _adoption_orchestrator(tmp_path)._adopt_analysis_result(copy.deepcopy(adopted))
    assert json.dumps(again, sort_keys=True) == json.dumps(adopted, sort_keys=True)
    # Without the per-model record, the adoption changes none of the canonical
    # keys (there is no calculator value to adopt).
    plain = copy.deepcopy({key: value for key, value in results.items()
                           if key != "test_predictions"})
    plain_enriched, _ = derived_metrics.enrich_artifacts(str(tmp_path), plain, {})
    before = copy.deepcopy(plain_enriched)
    plain_adopted = _adoption_orchestrator(tmp_path)._adopt_analysis_result(plain_enriched)
    for key in ("best_model", "best_single_model", "best_metric_value",
                "canonical_keys", "best_model_ci_standard",
                "best_single_model_ci_standard"):
        assert plain_adopted.get(key) == before.get(key)
    assert not any(key.endswith("_analyst") for key in plain_adopted)


def test_the_table_and_figure_agree_with_the_cited_auc_after_adoption(tmp_path: Path) -> None:
    from src import numbers

    y_true, models = _synthetic_predictions()
    adopted = _adoption_orchestrator(tmp_path)._adopt_analysis_result(
        copy.deepcopy(_results(y_true, models, recorded_auc=0.11))
    )
    curves = prediction_curves.per_model_curves(adopted)
    inventory = {entry.source: entry for entry in numbers.inventory(adopted)}
    table = tables._build_prediction_performance(
        adopted, {"outcome_type": "binary", "n_test": 60}, {}, "prediction"
    )
    assert table is not None
    auc_column = table["header"].index("AUC")
    pr_column = table["header"].index("PR-AUC")
    rows = {row[0].split(" (best model)")[0]: row for row in table["rows"]}
    for name in models:
        row = rows[tables._model_display(name)]
        cited = inventory["results.all_models." + name + ".auc"].value
        assert row[auc_column] == tables._apa_number(cited, bounded=True)
        assert row[pr_column] == tables._apa_number(curves[name]["pr_auc"], bounded=True)
        assert row[pr_column] != tables._apa_number(0.3, bounded=True)
    figure, derived, single_model = figure_contract._curves_from_results(adopted)
    assert derived is True and single_model is None
    figure_aucs = {curve["name"]: curve["auc"] for curve in figure}
    for name in models:
        assert figure_aucs[name] == pytest.approx(
            inventory["results.all_models." + name + ".auc"].value
        )


def test_adoption_leaves_the_recorded_numbers_without_per_model_predictions(
    tmp_path: Path,
) -> None:
    y_true, models = _synthetic_predictions()
    results = _results(y_true, models, recorded_auc=0.11)
    del results["test_predictions"]
    before = json.dumps(results, sort_keys=True)
    orch = _adoption_orchestrator(tmp_path)
    adopted = orch._adopt_computed_prediction_metrics(copy.deepcopy(results))
    assert json.dumps(adopted, sort_keys=True) == before


def test_a_fallback_model_is_named_in_the_table_note() -> None:
    y_true, models = _synthetic_predictions()
    results = _results(y_true, models)
    # model_c's score array is one row short: the calculator drops it and the
    # table prints the analysis's recorded AUC for that model.
    results["test_predictions"]["models"]["model_c"] = results["test_predictions"]["models"][
        "model_c"
    ][:-1]
    table = tables._build_prediction_performance(
        results, {"outcome_type": "binary", "n_test": 60}, {}, "prediction"
    )
    assert table is not None
    notes = " ".join(table["notes"])
    assert "No usable test predictions were recorded for model_c" in notes
    assert "their AUC and CI are the analysis's own recorded values" in notes
    assert "computed from the recorded per-model test predictions" in notes
