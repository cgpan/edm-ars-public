"""Batch 47.2: decision_threshold_from_training keeps its own record, inside a run folder only.

In dev round 110 the analysis kept this helper's threshold (0.2959) for
every model's thresholded metrics and then stored the calibration pipeline's
threshold block as results["decision_threshold"]: nothing that reached
results.json named the 0.2959's rule, its training base rate or whose
probabilities gave it. The helper now appends each call (with the model and
the scale of the training probabilities, as the caller states them) to
decision_threshold_record.json in the run folder, the folder that holds the
run's research_spec.json. Its return value does not change.

Each test fails on the module before the batch and passes after. The one
that checks nothing is written outside a run folder fails before only because
the old helper refuses the new model_name argument; the half that is new is
the record written inside the marked folder.
"""
from __future__ import annotations

import importlib.util
import json
import os
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _training_data():
    y = [1] * 80 + [0] * 20
    p = [0.2 + 0.006 * index for index in range(100)]
    return y, p


def test_the_helper_records_its_call_inside_a_run_folder(tmp_path: Path) -> None:
    from src.analysis_helpers import decision_threshold_from_training

    (tmp_path / "research_spec.json").write_text("{}", encoding="utf-8")
    y, p = _training_data()
    here = os.getcwd()
    os.chdir(tmp_path)
    try:
        record = decision_threshold_from_training(y, p, model_name="XGBoost", prediction_scope="in_sample")
        decision_threshold_from_training(y, p)
    finally:
        os.chdir(here)
    assert "model_name" not in record and "prediction_scope" not in record  # the return value is unchanged
    calls = json.loads((tmp_path / "decision_threshold_record.json").read_text(encoding="utf-8"))["calls"]
    assert len(calls) == 2
    assert calls[0]["threshold"] == record["threshold"]
    assert calls[0]["rule"] == record["rule"] == "training_quantile_at_training_base_rate"
    assert calls[0]["n_train"] == 100
    assert calls[0]["train_base_rate"] == record["train_base_rate"]
    assert calls[0]["flag_rate_train"] == record["flag_rate_train"]
    assert (calls[0]["model_name"], calls[0]["prediction_scope"]) == ("XGBoost", "in_sample")
    assert (calls[1]["model_name"], calls[1]["prediction_scope"]) == ("not stated", "not stated")


def test_the_helper_copied_into_a_run_folder_writes_beside_itself(tmp_path: Path) -> None:
    # A run: the sandbox imports the copy of the helpers beside the run's spec.
    import src.analysis_helpers as helpers

    run = tmp_path / "run"
    run.mkdir()
    shutil.copy(helpers.__file__, run / "analysis_helpers.py")
    (run / "research_spec.json").write_text("{}", encoding="utf-8")
    spec = importlib.util.spec_from_file_location("b47_run_helpers", run / "analysis_helpers.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    y, p = _training_data()
    module.decision_threshold_from_training(y, p, model_name="RandomForest", prediction_scope="out_of_fold")
    calls = json.loads((run / "decision_threshold_record.json").read_text(encoding="utf-8"))["calls"]
    assert (calls[-1]["model_name"], calls[-1]["prediction_scope"]) == ("RandomForest", "out_of_fold")


def test_the_helper_writes_nothing_outside_a_run_folder(tmp_path: Path) -> None:
    from src.analysis_helpers import decision_threshold_from_training

    y, p = _training_data()
    here = os.getcwd()
    os.chdir(tmp_path)
    try:
        decision_threshold_from_training(y, p, model_name="XGBoost")
    finally:
        os.chdir(here)
    assert list(tmp_path.iterdir()) == []
    assert not (ROOT / "decision_threshold_record.json").exists()
    assert not (ROOT / "src" / "decision_threshold_record.json").exists()


def test_the_record_keeps_the_newest_twenty_calls_and_a_failed_write_never_fails(tmp_path: Path) -> None:
    from src.analysis_helpers import decision_threshold_from_training

    (tmp_path / "research_spec.json").write_text("{}", encoding="utf-8")
    y, p = _training_data()
    here = os.getcwd()
    os.chdir(tmp_path)
    try:
        for index in range(25):
            decision_threshold_from_training(y, p, model_name="M" + str(index))
        calls = json.loads((tmp_path / "decision_threshold_record.json").read_text(encoding="utf-8"))["calls"]
        (tmp_path / "decision_threshold_record.json").unlink()
        (tmp_path / "decision_threshold_record.json").mkdir()  # the next write must fail
        record = decision_threshold_from_training(y, p, model_name="after")
    finally:
        os.chdir(here)
    assert len(calls) == 20
    assert calls[0]["model_name"] == "M5" and calls[-1]["model_name"] == "M24"
    assert record["rule"] == "training_quantile_at_training_base_rate"
