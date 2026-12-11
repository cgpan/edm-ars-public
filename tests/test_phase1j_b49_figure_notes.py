"""Batch 49 (49.2): figure notes say what was done, not who did it.

Round 110's prediction paper (p. 24; both readers, unsure; the host alone)
printed "Curves were recomputed by the host fallback from the test-set
predictions the analysis recorded; ..." and "sample: held-out test split
(test)", the partition's name a second time. The ROC note now reads "Curves
were computed from ...", names the bootstrap interval only when it is the
interval printed (the single-model path takes the metric table's interval when
the table's AUC is reproduced), and names the partition only when it is not the
test split, compared without regard to case. The calibration note's change is
preventive: no recorded sidecar carries its old text.

Every fixture is carried here; nothing reads or writes a recorded output folder.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

ROC_ENTRY = {"id": "pred_fig1_roc_pr", "kind": "figure", "title": "ROC and Precision-Recall Curves",
             "helper": "roc_pr_plot", "estimand": "roc_pr_curves", "required": True, "main_text": True}
CAL_ENTRY = {"id": "pred_fig2_calibration", "kind": "figure", "title": "Calibration of Predicted Probabilities",
             "helper": "calibration_plot", "estimand": "calibration_curve", "required": True, "main_text": True}
DATA_REPORT = {"dataset": "hsls09_public", "analytic_n": 4000, "n_train": 3200, "n_test": 800,
               "outcome_type": "binary", "outcome_variable": "applying to college"}

BOOTSTRAP_CLAUSE = (
    "; the AUC interval is a 95% percentile bootstrap over 200 resamples (seed 42) of the recorded predictions"
)
CALIBRATION_NOTE = (
    "Points show the observed outcome proportion within deciles of predicted risk; vertical lines are "
    "Wilson 95% confidence intervals. Bins and intervals were computed from the test-set predictions the "
    "analysis recorded; the lower panel is the distribution of the recorded predicted probabilities."
)


def _arrays():
    import numpy as np

    rng = np.random.RandomState(7)
    y_prob = rng.beta(1.5, 6.0, 800)
    y_true = (rng.random_sample(800) < y_prob).astype(float)
    other = np.clip(y_prob + rng.normal(0.0, 0.08, 800), 0.001, 0.999)
    return y_true, y_prob, other


def _single_model_results(partition: str = "test") -> dict:
    y_true, y_prob, _other = _arrays()
    return {
        "best_model": "XGBoost",
        "test_predictions": {"y_true": y_true.tolist(), "y_prob": y_prob.tolist(),
                             "model": "XGBoost", "partition": partition},
        "calibration": {"model": "XGBoost", "base_rate": float(y_true.mean())},
    }


def _per_model_results() -> dict:
    y_true, y_prob, other = _arrays()
    return {
        "best_model": "XGBoost",
        "test_predictions": {"y_true": y_true.tolist(),
                             "models": {"XGBoost": y_prob.tolist(), "LogisticRegression": other.tolist()},
                             "partition": "test"},
        "calibration": {"model": "XGBoost", "base_rate": float(y_true.mean())},
    }


def _roc_note(results: dict) -> str:
    from src.figure_contract import _fallback_roc_pr

    _helper, kwargs = _fallback_roc_pr(dict(ROC_ENTRY), results, dict(DATA_REPORT), {}, "prediction")
    return kwargs["note"]


def test_the_per_model_roc_note_word_for_word() -> None:
    note = _roc_note(_per_model_results())
    assert note == (
        "Curves were computed from the test-set predictions the analysis recorded" + BOOTSTRAP_CLAUSE + "."
        " Model: candidate classifiers; sample: held-out test split (n = 800)."
    )
    assert "host fallback" not in note and "(test)" not in note


def test_the_single_model_note_names_no_bootstrap_when_the_table_interval_is_printed() -> None:
    from src.figure_contract import _binary_curve_statistics

    results = _single_model_results()
    recorded = results["test_predictions"]
    auc = _binary_curve_statistics(recorded["y_true"], recorded["y_prob"])["auc"]
    results["all_models"] = {"XGBoost": {"auc": auc, "auc_ci_lower": 0.70, "auc_ci_upper": 0.80}}
    note = _roc_note(results)
    assert note == (
        "Curves were computed from the test-set predictions the analysis recorded."
        " Model: XGBoost; sample: held-out test split (n = 800)."
    )
    assert "bootstrap" not in note


@pytest.mark.parametrize("partition", ["test", "Test", "TEST", "test split", "Held-out test split"])
def test_the_single_model_note_names_the_bootstrap_and_no_test_partition(partition: str) -> None:
    note = _roc_note(_single_model_results(partition))
    assert note == (
        "Curves were computed from the test-set predictions the analysis recorded" + BOOTSTRAP_CLAUSE + "."
        " Model: XGBoost; sample: held-out test split (n = 800)."
    )


def test_a_validation_partition_is_named_by_the_partition() -> None:
    note = _roc_note(_single_model_results("validation"))
    assert note.endswith(" Model: XGBoost; sample: validation (n = 800).")
    assert "held-out test split (validation)" not in note and "test split" not in note


def test_the_note_sample_text_by_partition() -> None:
    from src import plot_helpers
    from src.figure_contract import _note_sample_text

    for partition in ("test", "Test", " TEST ", "test split", "Held-Out Test Split", "held out test split", "", None):
        assert _note_sample_text(partition, plot_helpers) == "held-out test split", partition
    assert _note_sample_text("train", plot_helpers) == "training split"
    assert _note_sample_text("Training", plot_helpers) == "training split"
    assert _note_sample_text("evaluation", plot_helpers) == "held-out evaluation split"
    assert _note_sample_text("validation", plot_helpers) == "validation"
    # A stub helper module without the partition words names the partition as recorded.
    assert _note_sample_text("validation", object()) == "validation"


def test_the_calibration_note_from_predictions_word_for_word() -> None:
    from src.figure_contract import _fallback_calibration_v2

    _helper, kwargs = _fallback_calibration_v2(dict(CAL_ENTRY), _single_model_results(), dict(DATA_REPORT), {}, "prediction")
    assert kwargs["note"] == CALIBRATION_NOTE
    assert "host fallback" not in kwargs["note"] and "not recorded by the analysis itself" not in kwargs["note"]


def test_the_drawn_sidecars_carry_the_notes(tmp_path: Path) -> None:
    from src.figure_contract import generate_missing_displays

    results = _single_model_results("Test")
    (tmp_path / "data_report.json").write_text(json.dumps(DATA_REPORT), encoding="utf-8")
    (tmp_path / "results.json").write_text(json.dumps(results), encoding="utf-8")
    spec = {"task_type": "prediction", "required_displays": [dict(ROC_ENTRY), dict(CAL_ENTRY)]}
    outcomes = {o["id"]: o for o in generate_missing_displays(spec, results, str(tmp_path))}
    assert outcomes["pred_fig1_roc_pr"]["generated"] is True, outcomes["pred_fig1_roc_pr"]
    assert outcomes["pred_fig2_calibration"]["generated"] is True, outcomes["pred_fig2_calibration"]
    roc = json.loads((tmp_path / "fig_pred_fig1_roc_pr.json").read_text(encoding="utf-8"))
    assert roc["note"] == (
        "Curves were computed from the test-set predictions the analysis recorded" + BOOTSTRAP_CLAUSE + "."
        " Model: XGBoost; sample: held-out test split (n = 800)."
    )
    assert roc["caption_override_rejected"] == []
    calibration = json.loads((tmp_path / "fig_pred_fig2_calibration.json").read_text(encoding="utf-8"))
    assert calibration["note"] == "Raw (uncalibrated) predicted probabilities. " + CALIBRATION_NOTE
    assert calibration["caption_override_rejected"] == []
    for sidecar in (roc, calibration):
        for key in ("note", "caption_plain"):
            assert "host fallback" not in sidecar[key] and "(test)" not in sidecar[key].lower()
