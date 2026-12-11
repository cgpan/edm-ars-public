"""Phase 1j, after batches 47 to 49 (2026-11-21): the model-performance table's
Brier note describes the Brier (raw) column only when the table prints it.

The project's suite after the apply of batches 47 to 49 failed one test,
tests/test_phase1g_tables.py::TestCleanRun::test_the_fixed_tables_pass_the_whole_battery:
the model-performance table the code builds from the 1f dropout cell's results
was 1.1pt too large for the page. Batch 47's true threshold sentence added a
line; the same note also said "Brier (raw) is the uncalibrated model output and
is labelled raw." over a header that holds no Brier (raw) column (a column
empty in every row is dropped), as eight recorded papers print it. The
sentence now follows the column.
"""
from src import tables

SPEC = {"task_type": "prediction", "display_plan": {"tables": ["pred_tab2_model_performance"]}}


def _results(with_raw: bool) -> dict:
    rows = {}
    for name, auc in (("XGBoost", 0.81), ("LogisticRegression", 0.78)):
        row = {
            "auc": auc,
            "auc_ci_lower": auc - 0.02,
            "auc_ci_upper": auc + 0.02,
            "pr_auc": 0.5,
            "recall": 0.6,
            "precision": 0.4,
        }
        if with_raw:
            row["brier"] = 0.11
        rows[name] = row
    return {
        "all_models": rows,
        "best_model": "XGBoost",
        "calibration": {
            "model": "XGBoost",
            "prediction_scale": "calibrated",
            "brier": 0.09,
            "brier_base_rate": 0.10,
            "brier_skill_score": 0.1,
            "calibration_intercept": 0.0,
            "calibration_slope": 1.0,
            "n": 100,
        },
    }


def _built(with_raw: bool) -> dict:
    built = tables.build_apa_table(
        "pred_tab2_model_performance", SPEC, _results(with_raw), data_report={"n_test": 100}
    )
    assert isinstance(built, dict)
    return built


def test_without_a_raw_brier_column_the_note_does_not_describe_one() -> None:
    built = _built(with_raw=False)
    assert "Brier (raw)" not in built["header"]
    notes = " ".join(built["notes"])
    assert "calibrated probability scale" in notes
    assert "Brier (raw)" not in notes
    assert "labelled raw" not in notes


def test_with_a_raw_brier_column_the_note_still_describes_it() -> None:
    built = _built(with_raw=True)
    assert "Brier (raw)" in built["header"]
    assert (
        "Brier (calibrated) and Brier skill (calibrated) describe the XGBoost on the "
        "calibrated probability scale, with the base-rate Brier (the constant predictor "
        "at the test base rate) beside them. Brier (raw) is the uncalibrated model "
        "output and is labelled raw."
    ) in built["notes"]


def test_without_a_raw_brier_column_the_whole_note_is_its_first_sentence() -> None:
    built = _built(with_raw=False)
    assert (
        "Brier (calibrated) and Brier skill (calibrated) describe the XGBoost on the "
        "calibrated probability scale, with the base-rate Brier (the constant predictor "
        "at the test base rate) beside them."
    ) in built["notes"]
