"""Batch 47.3 to 47.5: one key per threshold, each named with what it applies to.

Dev round 110's prediction analysis cut every model at the training
threshold (0.2959) and stored the calibration pipeline's criterion block
(Youden, 0.8696) as results.decision_threshold. Nothing named the 0.2959's
rule, the model-performance table's note named no threshold, and the Writer
was shown Youden's J (0.446) as a threshold: the paper printed "a fixed 0.45
cutoff".

- 47.3: the host moves a criterion block out of decision_threshold when the
  models share another threshold, and names both thresholds;
- 47.4: the Writer's labels and roles of the two blocks' leaves;
- 47.5: the table note and the confusion-matrix figure read a threshold the
  guarded way.

Each test fails on the modules before the batch and passes after, except the
ones marked as guards (they pin what must not change). After the batch's diff
review the step also names the record when nothing moves (the model and the
scale of the training probabilities from the recorded call, what each
threshold applies to and flags), leaves a conflicting calibrated block as it
was, and notes its own failure; those tests, at the end, fail on commit
eb3f35a's modules and pass after, but the guard.
"""
from __future__ import annotations

import copy
import json
import os
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
R110_PREDICTION = (
    Path(os.environ.get("EDM_ARS_OUTPUT_ROOT", ROOT / "output"))
    / "p1j_r110_ho_pred_college_application_r1"
)

# A small prediction record of round 110's shape: every model cut at 0.30 on
# its raw test scores; the calibration pipeline's criterion block (0.80) in
# decision_threshold and at probability_calibration.threshold.
Y_TRUE = [1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0]
SCORES = {
    "ModelA": [0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.35, 0.2, 0.45, 0.31, 0.1, 0.05],
    "ModelB": [0.95, 0.9, 0.85, 0.8, 0.75, 0.7, 0.65, 0.6, 0.55, 0.5, 0.45, 0.4],
}
SHARED = 0.3
# At 0.30, ModelA flags 9 of 12 (tp 7, fp 2, fn 1); ModelB flags all 12.
RECALL = {"ModelA": 7 / 8, "ModelB": 1.0}
PRECISION = {"ModelA": 7 / 9, "ModelB": 8 / 12}
FLAG_RATE = {"ModelA": 9 / 12, "ModelB": 1.0}


def _criterion_block(threshold: float = 0.8, criterion: str = "youden") -> dict:
    return {
        "threshold": threshold,
        "criterion": criterion,
        "value": 0.45,
        "sensitivity": 0.6,
        "specificity": 0.85,
        "precision": 0.95,
        "n": 100,
        "positive_rate": 0.8,
        "fit_scope": "validation_only",
    }


def _results(*, model_threshold=SHARED, block=None, calibration=True) -> dict:
    block = _criterion_block() if block is None else block
    results = {
        "best_model": "ModelA",
        "primary_metric": "auc",
        "all_models": {
            name: {
                "auc": 0.8,
                "recall": RECALL[name],
                "precision": PRECISION[name],
                "threshold": model_threshold,
            }
            for name in SCORES
        },
        "decision_threshold": copy.deepcopy(block),
        "test_predictions": {"y_true": list(Y_TRUE), "models": copy.deepcopy(SCORES), "partition": "test"},
        "calibration": {"model": "ModelA"},
    }
    if calibration:
        results["probability_calibration"] = {
            "n_train": 100,
            "threshold": copy.deepcopy(block),
            "test_at_threshold": {"threshold": block["threshold"], "tp": 5, "fp": 1, "tn": 3, "fn": 3},
            "calibration_record": {"model": "ModelA"},
        }
    return results


def _orchestrator(tmp_path: Path):
    from src.orchestrator import Orchestrator

    orchestrator = object.__new__(Orchestrator)
    orchestrator.ctx = SimpleNamespace(output_dir=str(tmp_path), data_report={}, errors=[], results_object=None)
    orchestrator.log = []
    orchestrator._log = lambda *args, **kwargs: orchestrator.log.append(" ".join(str(arg) for arg in args))
    return orchestrator


def _write_record(folder: Path, calls: list) -> None:
    (folder / "decision_threshold_record.json").write_text(
        json.dumps({"schema": "decision_threshold_record/1", "calls": calls}), encoding="utf-8"
    )


def _call(threshold: float = SHARED, n_train: int = 100) -> dict:
    return {
        "threshold": threshold,
        "rule": "training_quantile_at_training_base_rate",
        "n_train": n_train,
        "train_base_rate": 0.8,
        "flag_rate_train": 0.8,
        "capacity": None,
        "spec_reason": None,
        "model_name": "ModelA",
        "prediction_scope": "in_sample",
    }


def _has_digit(value) -> bool:
    if isinstance(value, dict):
        return any(_has_digit(item) for item in value.values())
    return any(char.isdigit() for char in str(value))


# --------------------------------------------------------------------------
# 47.3: the host names both thresholds
# --------------------------------------------------------------------------
def test_round_110_s_shape_moves_the_criterion_block_and_names_both(tmp_path: Path) -> None:
    orchestrator = _orchestrator(tmp_path)
    results = _results()
    original_block = copy.deepcopy(results["decision_threshold"])
    named = orchestrator._name_decision_thresholds(results)
    training = named["decision_threshold"]
    assert training["threshold"] == SHARED
    assert training["rule"] == "not recorded by the analysis"
    assert training["applies_to"] == "every model's thresholded metrics, on each model's raw test probabilities"
    assert training["test_flag_rate"] == pytest.approx(FLAG_RATE)
    # No recorded call: the record says so in words, and names no model or scale.
    assert training["recorded_call"] == (
        "matches no call of decision_threshold_from_training that the analysis recorded"
    )
    assert training["model_name"] == training["prediction_scope"] == "not recorded by the analysis"
    assert named["decision_threshold_analyst"] == original_block  # kept whole
    calibrated = named["probability_calibration"]["threshold"]
    assert {key: value for key, value in calibrated.items() if key not in ("applies_to", "test_flag_rate")} == original_block
    assert calibrated["applies_to"] == "the calibrated test probabilities of ModelA only"
    assert calibrated["test_flag_rate"] == pytest.approx(6 / 12)
    provenance = named["threshold_provenance"]
    assert "not recorded by the analysis" in provenance["decision_threshold"]
    assert not _has_digit(provenance)  # words only: nothing in it is citable
    assert results["decision_threshold"] == original_block  # the input is not changed
    assert any("Decision thresholds: moved" in line for line in orchestrator.log)


def test_a_recorded_helper_call_becomes_the_training_record(tmp_path: Path) -> None:
    _write_record(tmp_path, [_call(0.55), _call(SHARED + 4e-10)])
    named = _orchestrator(tmp_path)._name_decision_thresholds(_results())
    training = named["decision_threshold"]
    assert training["rule"] == "training_quantile_at_training_base_rate"
    assert training["model_name"] == "ModelA"
    assert training["prediction_scope"] == "in_sample"
    assert training["n_train"] == 100
    assert "recorded" in named["threshold_provenance"]["decision_threshold"]


def test_a_rounded_record_or_another_training_size_does_not_match(tmp_path: Path) -> None:
    _write_record(tmp_path, [_call(0.3001), _call(SHARED, n_train=99)])
    named = _orchestrator(tmp_path)._name_decision_thresholds(_results())
    assert named["decision_threshold"]["rule"] == "not recorded by the analysis"
    # Calls were recorded and none matches: said so (the second look's should B), no guess.
    assert named["decision_threshold"]["model_name"] == "not matched to a recorded call"
    assert named["decision_threshold"]["recorded_call"].startswith("matches no call")


def _host_keys_removed(block: dict) -> dict:
    return {key: value for key, value in block.items() if key not in ("applies_to", "test_flag_rate")}


def _not_moved(named: dict, results: dict) -> None:
    """Nothing moved: no replaced block, no words of a move, the Analyst's
    decision_threshold as it was but for the host's own keys."""
    assert "decision_threshold_analyst" not in named
    assert "threshold_provenance" not in named
    before = results["decision_threshold"]
    after = named["decision_threshold"]
    assert (_host_keys_removed(after) if isinstance(after, dict) else after) == before


def test_nothing_moves_when_the_models_share_the_criterion_block_s_threshold(tmp_path: Path) -> None:
    orchestrator = _orchestrator(tmp_path)
    results = _results(model_threshold=0.8 + 1e-12)
    named = orchestrator._name_decision_thresholds(copy.deepcopy(results))
    _not_moved(named, results)
    # The diff review's should 2: every model carries the block's threshold, so
    # the block says what it applies to and what it flags (no "raw": the
    # recorded metrics are not those of a cut at 0.80).
    assert named["decision_threshold"]["applies_to"] == "every model's thresholded metrics"
    assert named["decision_threshold"]["test_flag_rate"] == pytest.approx({"ModelA": 2 / 12, "ModelB": 4 / 12})
    assert any("not moved: the models' shared threshold is the criterion block's own" in line for line in orchestrator.log)


def test_nothing_moves_when_the_models_do_not_share_one_threshold(tmp_path: Path) -> None:
    orchestrator = _orchestrator(tmp_path)
    results = _results()
    results["all_models"]["ModelB"]["threshold"] = 0.4
    named = orchestrator._name_decision_thresholds(copy.deepcopy(results))
    _not_moved(named, results)
    assert "applies_to" not in named["decision_threshold"]  # not every model carries it
    del results["all_models"]["ModelB"]["threshold"]
    named = orchestrator._name_decision_thresholds(copy.deepcopy(results))
    _not_moved(named, results)
    assert "applies_to" not in named["decision_threshold"]
    assert sum("not moved: the models do not share one threshold" in line for line in orchestrator.log) == 2


def test_a_numeric_decision_threshold_is_left_as_it_stands(tmp_path: Path) -> None:
    # Fixtures cite \val{results.decision_threshold}; a number is never made a block.
    orchestrator = _orchestrator(tmp_path)
    results = _results()
    results["decision_threshold"] = 0.5
    named = orchestrator._name_decision_thresholds(copy.deepcopy(results))
    assert named["decision_threshold"] == 0.5
    _not_moved(named, results)
    assert any("not moved: decision_threshold is not a block" in line for line in orchestrator.log)


def test_no_probability_calibration_block_is_created(tmp_path: Path) -> None:
    results = _results(calibration=False)
    named = _orchestrator(tmp_path)._name_decision_thresholds(results)
    assert "probability_calibration" not in named
    assert named["decision_threshold_analyst"] == _criterion_block()
    assert named["decision_threshold"]["threshold"] == SHARED
    assert "none is created" in named["threshold_provenance"]["calibrated_threshold"]


def test_an_empty_calibrated_slot_gets_the_block_and_a_different_one_is_left(tmp_path: Path) -> None:
    results = _results()
    del results["probability_calibration"]["threshold"]
    named = _orchestrator(tmp_path)._name_decision_thresholds(results)
    assert named["probability_calibration"]["threshold"]["threshold"] == 0.8
    assert "which held none" in named["threshold_provenance"]["calibrated_threshold"]

    results = _results()
    results["probability_calibration"]["threshold"] = _criterion_block(0.7)
    named = _orchestrator(tmp_path)._name_decision_thresholds(results)
    # The diff review's should 3: left as it was, the host's keys included.
    assert named["probability_calibration"]["threshold"] == _criterion_block(0.7)
    assert named["decision_threshold_analyst"]["threshold"] == 0.8  # the replaced block, whole
    assert "conflict" in named["threshold_provenance"]["calibrated_threshold"]
    assert "left as it was" in named["threshold_provenance"]["calibrated_threshold"]


def test_a_block_reassigned_after_the_host_named_it_is_not_a_conflict(tmp_path: Path) -> None:
    # A retry whose analysis loaded the canonical results and stored the
    # calibration block again: the host's own keys on the stored block are
    # ignored, and its flag rate is set, never appended.
    orchestrator = _orchestrator(tmp_path)
    first = orchestrator._name_decision_thresholds(_results())
    retried = copy.deepcopy(first)
    retried["decision_threshold"] = _criterion_block()
    retried["probability_calibration"]["threshold"]["test_flag_rate"] = 0.99
    again = orchestrator._name_decision_thresholds(retried)
    assert "same block" in again["threshold_provenance"]["calibrated_threshold"]
    assert again["probability_calibration"]["threshold"]["test_flag_rate"] == pytest.approx(0.5)
    assert again == first


def test_a_second_pass_and_the_resume_path_change_nothing(tmp_path: Path) -> None:
    orchestrator = _orchestrator(tmp_path)
    for step in (
        "_flag_engine_method_disagreements",
        "_adopt_computed_prediction_metrics",
        "_canonicalise_probability_calibration",
        "_ensure_itr_contract",
        "_ensure_dif_n_consistent",
        "_ensure_measurement_rules",
        "_flag_estimator_se_anomalies",
        "_reconcile_positivity_diagnostics",
        "_check_reverse_coding",
        "_apply_decisions",
        "_sync_canonical_after_adoption",
    ):
        setattr(orchestrator, step, lambda value: value)
    orchestrator._run_analysis_engine = lambda value, resumed=False: value
    first = orchestrator._canonicalise_analysis_result(_results())
    assert first["decision_threshold"]["rule"] == "not recorded by the analysis"
    second = orchestrator._canonicalise_analysis_result(copy.deepcopy(first))
    resumed = orchestrator._canonicalise_analysis_result(copy.deepcopy(first), resumed=True)
    assert second == first
    assert resumed == first  # threshold_provenance is not rewritten to "nothing moved"


def test_the_scale_is_called_raw_only_when_the_recorded_metrics_re_score(tmp_path: Path) -> None:
    results = _results()
    results["all_models"]["ModelB"]["precision"] = 0.7  # not what the predictions give at 0.30
    named = _orchestrator(tmp_path)._name_decision_thresholds(results)
    assert named["decision_threshold"]["applies_to"] == "every model's thresholded metrics"
    results = _results()
    results["test_predictions"]["partition"] = "validation"
    named = _orchestrator(tmp_path)._name_decision_thresholds(results)
    assert named["decision_threshold"]["applies_to"] == "every model's thresholded metrics"
    assert "test_flag_rate" not in named["decision_threshold"]


@pytest.mark.skipif(not (R110_PREDICTION / "results.json").is_file(), reason="round 110's prediction run is not present")
def test_round_110_s_recorded_results_on_a_copy(tmp_path: Path) -> None:
    run = tmp_path / "run"
    run.mkdir()
    shutil.copy(R110_PREDICTION / "results.json", run / "results.json")
    results = json.loads((run / "results.json").read_text(encoding="utf-8"))
    orchestrator = _orchestrator(run)
    named = orchestrator._name_decision_thresholds(results)
    shared = results["all_models"]["XGBoost"]["threshold"]
    assert named["decision_threshold"]["threshold"] == shared
    assert named["decision_threshold"]["rule"] == "not recorded by the analysis"  # round 110 has no helper record
    assert named["probability_calibration"]["threshold"]["threshold"] == pytest.approx(0.8696267780251472)
    assert named["decision_threshold_analyst"] == results["decision_threshold"]
    rates = named["decision_threshold"]["test_flag_rate"]
    assert round(rates["XGBoost"], 3) == 0.867
    assert rates["StackingEnsemble"] == 1.0
    assert "raw test probabilities" in named["decision_threshold"]["applies_to"]
    assert named["decision_threshold"]["model_name"] == "not recorded by the analysis"
    assert named["decision_threshold"]["prediction_scope"] == "not recorded by the analysis"
    assert orchestrator._name_decision_thresholds(copy.deepcopy(named)) == named
    assert sorted(path.name for path in run.iterdir()) == ["results.json"]  # nothing written


# --------------------------------------------------------------------------
# 47.4: the Writer's labels and roles
# --------------------------------------------------------------------------
def _entry(entries, key):
    return next(entry for entry in entries if entry.key == key)


def test_the_criterion_s_value_is_labelled_a_statistic_not_a_cutoff() -> None:
    from src import numbers
    from src.fact_sheet import fact_role

    entries = numbers.inventory(_results(), {})
    for key in ("results.decision_threshold.value", "results.probability_calibration.threshold.value"):
        entry = _entry(entries, key)
        assert entry.label.endswith("[Youden index J (a statistic, not a cutoff)]"), entry.label
        assert fact_role(entry.source, entry.kind) == "other"
    for criterion, words in (
        ("f1", "F1 score at the chosen cutoff (a statistic, not a cutoff)"),
        ("balanced_accuracy", "balanced accuracy at the chosen cutoff (a statistic, not a cutoff)"),
    ):
        entries = numbers.inventory(_results(block=_criterion_block(criterion=criterion)), {})
        assert _entry(entries, "results.decision_threshold.value").label.endswith("[" + words + "]")


def test_each_threshold_label_says_what_it_applies_to() -> None:
    from src import numbers

    results = _results()
    results["decision_threshold"] = {"threshold": SHARED, "rule": "not recorded by the analysis"}
    entries = numbers.inventory(results, {})
    training = _entry(entries, "results.decision_threshold.threshold").label
    assert "cutoff behind every model's thresholded metrics, on each model's raw test probabilities" in training
    assert "rule not recorded by the analysis" in training
    calibrated = _entry(entries, "results.probability_calibration.threshold.threshold").label
    assert "cutoff on the calibrated test probabilities of ModelA only" in calibrated
    assert "the Youden criterion" in calibrated
    # The diff review's should 4: a rule is named as fact only when a matching
    # recorded call confirms it (the host step writes that in the record).
    results["decision_threshold"]["rule"] = "training_quantile_at_training_base_rate"
    entries = numbers.inventory(results, {})
    assert (
        "rule as the analysis states it (training quantile at training base rate), not matched "
        "to a recorded call of decision_threshold_from_training"
    ) in _entry(entries, "results.decision_threshold.threshold").label
    results["decision_threshold"]["recorded_call"] = (
        "matches a call of decision_threshold_from_training that the analysis recorded "
        "(compared: threshold, training size and rule)"
    )
    entries = numbers.inventory(results, {})
    assert "rule: training quantile at training base rate" in _entry(entries, "results.decision_threshold.threshold").label


def test_the_other_leaves_of_the_two_blocks_get_roles_by_what_they_are() -> None:
    from src import numbers
    from src.fact_sheet import fact_role

    results = _results()
    results["decision_threshold"] = {
        "threshold": SHARED,
        "rule": "training_quantile_at_training_base_rate",
        "n_train": 100,
        "train_base_rate": 0.8,
        "flag_rate_train": 0.8,
        "positive_label": 1,
        "test_flag_rate": {"ModelA": 0.75},
    }
    roles = {entry.key: fact_role(entry.source, entry.kind) for entry in numbers.inventory(results, {})}
    assert roles["results.decision_threshold.threshold"] == "threshold"
    assert roles["results.decision_threshold.n_train"] == "n"
    assert roles["results.decision_threshold.train_base_rate"] == "rate"
    assert roles["results.decision_threshold.flag_rate_train"] == "rate"
    assert roles["results.decision_threshold.test_flag_rate.ModelA"] == "rate"
    assert roles["results.decision_threshold.positive_label"] == "other"
    assert roles["results.probability_calibration.threshold.threshold"] == "threshold"
    assert roles["results.probability_calibration.threshold.n"] == "n"
    for leaf in ("sensitivity", "specificity", "precision", "positive_rate"):
        assert roles["results.probability_calibration.threshold." + leaf] == "rate"


def test_the_role_check_reads_j_called_a_cutoff() -> None:
    from src.fact_sheet import build_fact_sheet, role_findings

    facts = build_fact_sheet(_results(), {})
    called = role_findings(
        "We make no accuracy claim, because a fixed \\val{results.probability_calibration.threshold.value} "
        "cutoff is not defensible.",
        facts,
    )
    assert [item["code"] for item in called] == ["fact_role_mismatch"]
    assert called[0]["key"] == "results.probability_calibration.threshold.value"
    told = role_findings(
        "At that threshold the training sensitivity was "
        "\\val{results.probability_calibration.threshold.sensitivity}.",
        facts,
    )
    assert told == []


def test_guard_no_leaf_label_enters_the_identifier_map() -> None:
    # Guard (passes before and after): the labels live in numbers._writer_label,
    # never in name_labels, whose map feeds finalize's identifier repair.
    from src import name_labels

    assert "value" not in name_labels.RESULT_KEY_LABELS
    assert "threshold" not in name_labels.RESULT_KEY_LABELS
    labels = name_labels.identifier_labels(_results())
    assert all("Youden" not in str(label) for label in labels.values())


# --------------------------------------------------------------------------
# 47.5: the model-performance table names its threshold
# --------------------------------------------------------------------------
def _notes(results) -> list:
    from src import tables

    return tables._build_prediction_performance(results, {}, {}, "prediction")["notes"]


def _threshold_notes(results) -> list:
    return [note for note in _notes(results) if "decision threshold" in note]


def test_the_note_names_a_training_record_s_threshold_as_its_key_prints_it() -> None:
    results = _results()
    results["decision_threshold"] = {"threshold": SHARED, "rule": "training_quantile_at_training_base_rate"}
    assert _threshold_notes(results) == [
        "Recall and precision are computed at a decision threshold of 0.30, on each model's raw predictions."
    ]
    results["all_models"]["ModelB"]["precision"] = 0.7
    assert _threshold_notes(results) == ["Recall and precision are computed at a decision threshold of 0.30."]


def test_a_number_prints_as_its_key_prints_it() -> None:
    results = _results()
    results["decision_threshold"] = 0.5
    for row in results["all_models"].values():
        del row["threshold"]
    assert _threshold_notes(results) == ["Recall and precision are computed at a decision threshold of 0.50."]


def test_guard_a_criterion_block_or_a_record_not_every_model_carries_is_never_printed() -> None:
    # Guard (passes before and after): before, no block was read at all.
    from src import tables

    assert _threshold_notes(_results()) == []
    results = _results()
    results["decision_threshold"] = {"threshold": 0.25, "rule": "training_quantile_at_training_base_rate"}
    assert _threshold_notes(results) == []
    for row in results["all_models"].values():
        del row["threshold"]
    assert _threshold_notes(results) == []
    assert "Threshold" not in (tables.model_comparison(results) or "")
    results["decision_threshold"] = _criterion_block()
    assert "Threshold" not in (tables.model_comparison(results) or "")


def test_the_confusion_matrix_figure_reads_the_guarded_threshold() -> None:
    from src.figure_contract import build_sidecar

    results = _results()
    results["decision_threshold"] = {"threshold": SHARED, "rule": "training_quantile_at_training_base_rate"}
    assert build_sidecar("confusion_matrix.pdf", results, {})["threshold"] == SHARED
    assert build_sidecar("confusion_matrix.pdf", _results(), {})["threshold"] is None
    results["decision_threshold"] = 0.5
    assert build_sidecar("confusion_matrix.pdf", results, {})["threshold"] == 0.5


# --------------------------------------------------------------------------
# After the batch's diff review (reviews/n30/fresh_review_b47_diff.md): each
# fails on commit eb3f35a's modules and passes after, but the guard.
# --------------------------------------------------------------------------
def _training_record(threshold: float = SHARED) -> dict:
    """The record the helper returns, stored as 47.1 tells the Analyst to."""
    return {
        "n_train": 100,
        "train_base_rate": 0.8,
        "positive_label": 1,
        "capacity": None,
        "spec_reason": None,
        "threshold": threshold,
        "rule": "training_quantile_at_training_base_rate",
        "flag_rate_train": 0.8,
        "declaration": "One threshold, computed on the training set and applied to every model.",
    }


def _compliant_results(threshold: float = SHARED) -> dict:
    results = _results()
    results["decision_threshold"] = _training_record(threshold)
    return results


def test_must_1_a_matching_recorded_call_names_the_model_and_scale_without_a_move(tmp_path: Path) -> None:
    from src import numbers

    _write_record(tmp_path, [_call(0.55), dict(_call(SHARED), model_name="RandomForest", prediction_scope="out_of_fold")])
    orchestrator = _orchestrator(tmp_path)
    results = _compliant_results()
    named = orchestrator._name_decision_thresholds(copy.deepcopy(results))
    record = named["decision_threshold"]
    assert "decision_threshold_analyst" not in named and "threshold_provenance" not in named  # no move
    assert (record["model_name"], record["prediction_scope"]) == ("RandomForest", "out_of_fold")
    assert record["recorded_call"].startswith("matches a call of decision_threshold_from_training")
    assert all(record[key] == value for key, value in results["decision_threshold"].items())
    label = _entry(numbers.inventory(named, {}), "results.decision_threshold.threshold").label
    assert "rule: training quantile at training base rate" in label  # confirmed by the call
    assert orchestrator._name_decision_thresholds(copy.deepcopy(named)) == named  # set, never appended
    # The analysis's own differing word is kept beside it (never cited).
    results["decision_threshold"]["model_name"] = "XGBoost"
    named = orchestrator._name_decision_thresholds(copy.deepcopy(results))
    assert named["decision_threshold"]["model_name"] == "RandomForest"
    assert named["decision_threshold"]["model_name_analyst"] == "XGBoost"
    assert orchestrator._name_decision_thresholds(copy.deepcopy(named)) == named


def test_must_1_without_a_matching_call_the_record_says_so_in_words(tmp_path: Path) -> None:
    orchestrator = _orchestrator(tmp_path)
    results = _compliant_results()
    named = orchestrator._name_decision_thresholds(copy.deepcopy(results))  # the run holds no record
    record = named["decision_threshold"]
    assert record["recorded_call"] == (
        "matches no call of decision_threshold_from_training that the analysis recorded"
    )
    assert record["model_name"] == record["prediction_scope"] == "not recorded by the analysis"
    # Another rule, or the same threshold on another training size, is no match:
    # calls were recorded, so the record says none matched (the second look's should B).
    _write_record(tmp_path, [dict(_call(SHARED), rule="training_capacity_top_quantile"), _call(SHARED, n_train=99)])
    named = orchestrator._name_decision_thresholds(copy.deepcopy(results))
    assert named["decision_threshold"]["model_name"] == "not matched to a recorded call"
    # The analysis's own word is shown hedged, as an unconfirmed rule is, and kept beside.
    results["decision_threshold"]["model_name"] = "XGBoost"
    named = orchestrator._name_decision_thresholds(copy.deepcopy(results))
    assert named["decision_threshold"]["model_name"] == (
        "XGBoost (as the analysis states it, not matched to a recorded call)"
    )
    assert named["decision_threshold"]["model_name_analyst"] == "XGBoost"
    assert named["decision_threshold"]["prediction_scope"] == "not matched to a recorded call"
    assert named["decision_threshold"]["recorded_call"].startswith("matches no call")
    assert orchestrator._name_decision_thresholds(copy.deepcopy(named)) == named  # the hedge is not doubled


def test_must_1_the_skill_asks_for_the_model_and_scale_as_the_record_names_them() -> None:
    # Reads the skill on disk; its text at eb3f35a is checked in the build notes.
    text = (ROOT / "skills" / "methodology" / "class-imbalance-parity" / "SKILL.md").read_text(encoding="utf-8")
    flat = " ".join(text.split())
    assert (
        "only as the record names them (`decision_threshold.model_name`, "
        "`decision_threshold.prediction_scope`)"
    ) in flat
    # The second look's should B: the line names every word the record uses.
    assert (
        'Where the record says "not stated by the analysis", "not recorded by the analysis" '
        'or "not matched to a recorded call", the paper says so'
    ) in flat
    assert '"as the analysis states it, not matched to a recorded call"' in flat


def test_should_1_a_failure_of_the_step_is_noted_as_a_swallowed_host_error(tmp_path: Path) -> None:
    import src.decision_thresholds as module

    orchestrator = _orchestrator(tmp_path)
    results = _results()
    original = module.name_decision_thresholds

    def _broken(*args, **kwargs):
        raise RuntimeError("probe")

    module.name_decision_thresholds = _broken
    try:
        kept = orchestrator._name_decision_thresholds(results)
    finally:
        module.name_decision_thresholds = original
    assert kept is results  # the result is left as it was
    assert orchestrator.ctx.swallowed_host_errors == [
        {"where": "the decision threshold naming", "error": "RuntimeError: probe"}
    ]
    assert any(
        "SWALLOWED HOST ERROR (the decision threshold naming): RuntimeError: probe" in line
        for line in orchestrator.log
    )


def test_should_2_the_normal_path_says_what_each_threshold_applies_to_and_flags(tmp_path: Path) -> None:
    orchestrator = _orchestrator(tmp_path)
    named = orchestrator._name_decision_thresholds(_compliant_results())
    record = named["decision_threshold"]
    assert record["applies_to"] == "every model's thresholded metrics, on each model's raw test probabilities"
    assert record["test_flag_rate"] == pytest.approx(FLAG_RATE)
    calibrated = named["probability_calibration"]["threshold"]
    assert calibrated["applies_to"] == "the calibrated test probabilities of ModelA only"
    assert calibrated["test_flag_rate"] == pytest.approx(6 / 12)
    # Not every model carries the record's threshold: nothing is said of it.
    results = _compliant_results()
    results["all_models"]["ModelB"]["threshold"] = 0.4
    named = orchestrator._name_decision_thresholds(results)
    assert "applies_to" not in named["decision_threshold"]
    assert "test_flag_rate" not in named["decision_threshold"]
    assert named["probability_calibration"]["threshold"]["applies_to"] == "the calibrated test probabilities of ModelA only"


def test_should_4_the_hybrid_s_label_says_the_rule_is_the_analysis_s_word(tmp_path: Path) -> None:
    from src import numbers

    # Round 110's first replies: the helper's rule beside the Youden cutoff,
    # every model at that cutoff; the run's record holds the true training call.
    _write_record(tmp_path, [_call(SHARED)])
    results = _results(model_threshold=0.8)
    results["decision_threshold"] = _training_record(0.8)
    named = _orchestrator(tmp_path)._name_decision_thresholds(results)
    label = _entry(numbers.inventory(named, {}), "results.decision_threshold.threshold").label
    assert (
        "rule as the analysis states it (training quantile at training base rate), not matched "
        "to a recorded call of decision_threshold_from_training"
    ) in label
    assert "rule: training" not in label
    assert named["decision_threshold"]["model_name"] == "not matched to a recorded call"


def test_guard_should_8_the_replaced_block_stays_out_of_the_inventory_and_the_view(tmp_path: Path) -> None:
    # Guard (passes on eb3f35a too): "never cited, out of every view".
    from src import numbers
    from src.results_view import compact_results_view

    named = _orchestrator(tmp_path)._name_decision_thresholds(_results())
    assert "decision_threshold_analyst" in named
    keys = [entry.key for entry in numbers.inventory(named, {})]
    assert not any(key.startswith("results.decision_threshold_analyst") for key in keys)
    view = compact_results_view(named)
    assert isinstance(view["decision_threshold_analyst"], str)
    assert view["decision_threshold_analyst"].startswith("[omitted from this view")


def test_should_9_the_caption_prints_the_threshold_as_the_note_does() -> None:
    from src.figure_contract import build_sidecar

    results = _compliant_results()
    caption = build_sidecar("confusion_matrix.pdf", results, {})["caption"]
    assert "at a decision threshold of 0.30 on the held-out test split" in caption
    assert _threshold_notes(results) == [
        "Recall and precision are computed at a decision threshold of 0.30, on each model's raw predictions."
    ]
    recorded = build_sidecar(
        "confusion_matrix.pdf", results, {},
        metadata={"model": "ModelA", "estimand": "confusion_matrix", "threshold": SHARED},
    )["caption"]
    assert "at a decision threshold of 0.30 on the held-out test split" in recorded
    # A figure the analysis recorded at another threshold keeps the caption's format.
    other = build_sidecar(
        "confusion_matrix.pdf", results, {},
        metadata={"model": "ModelA", "estimand": "confusion_matrix", "threshold": 0.45},
    )["caption"]
    assert "at a decision threshold of .45 on the held-out test split" in other
    results["decision_threshold"] = 0.5
    for row in results["all_models"].values():
        del row["threshold"]
    assert "at a decision threshold of 0.50 on the held-out test split" in build_sidecar(
        "confusion_matrix.pdf", results, {}
    )["caption"]


# --------------------------------------------------------------------------
# After the diff review's second look (the same file, "Second look"): each
# fails on commit 32ef37c's modules and passes after.
# --------------------------------------------------------------------------
R2_DROPOUT = (
    Path(os.environ.get("EDM_ARS_OUTPUT_ROOT", ROOT / "output"))
    / "p1j_r2_paired_prediction_dropout_v1_r1"
)
FLAG_RATE_KEYS = {
    "results.decision_threshold.test_flag_rate.ModelA",
    "results.decision_threshold.test_flag_rate.ModelB",
    "results.probability_calibration.threshold.test_flag_rate",
}


def test_second_A_the_flag_rates_never_push_another_key_out_at_the_cap(tmp_path: Path) -> None:
    from src import numbers

    results = _compliant_results()
    results["extra"] = [{"value": float(index)} for index in range(700)]  # the inventory is at its cap
    before = {entry.key for entry in numbers.inventory(results, {})}
    named = _orchestrator(tmp_path)._name_decision_thresholds(results)
    assert FLAG_RATE_KEYS <= set(_flag_rate_leaves(named))  # the step set them
    after = {entry.key for entry in numbers.inventory(named, {})}
    assert len(before) == len(after) == numbers.MAX_MACROS
    assert after == before  # every key kept before is kept; the flag rates drop out first
    # With room under the cap the flag rates enter.
    roomy = _orchestrator(tmp_path)._name_decision_thresholds(_compliant_results())
    assert FLAG_RATE_KEYS <= {entry.key for entry in numbers.inventory(roomy, {})}


def _flag_rate_leaves(results: dict) -> list:
    keys = ["results.decision_threshold.test_flag_rate." + name for name in results["decision_threshold"].get("test_flag_rate", {})]
    if "test_flag_rate" in results["probability_calibration"]["threshold"]:
        keys.append("results.probability_calibration.threshold.test_flag_rate")
    return keys


@pytest.mark.skipif(not (R2_DROPOUT / "results.json").is_file(), reason="round 2's dropout run is not present")
def test_second_A_round_2_s_dropout_paper_keeps_its_cited_top_calibration_bin(tmp_path: Path) -> None:
    # The second look's case: paper.tex:445 cites the highest calibration bin's
    # predicted and observed values; set on every path, the flag rates pushed
    # both out of numbers.tex at the 600-key cap.
    from src import numbers

    def read(name: str) -> dict:
        return json.loads((R2_DROPOUT / name).read_text(encoding="utf-8"))

    results, data_report, spec = read("results.json"), read("data_report.json"), read("research_spec.json")
    required = numbers.primary_result_keys(spec)
    before = {entry.key for entry in numbers.inventory(results, data_report, required_keys=required)}
    named = _orchestrator(tmp_path)._name_decision_thresholds(results)
    after = {entry.key for entry in numbers.inventory(named, data_report, required_keys=required)}
    for key in ("results.calibration.bins.9.predicted", "results.calibration.bins.9.observed"):
        assert key in before and key in after
    assert after == before
    assert not any(key.startswith("results.decision_threshold.test_flag_rate.") for key in after)
    assert sorted(path.name for path in tmp_path.iterdir()) == []  # nothing written


def test_second_B_one_wording_for_an_unknown_or_unconfirmed_model_and_scale(tmp_path: Path) -> None:
    orchestrator = _orchestrator(tmp_path)
    # No call recorded at all.
    named = orchestrator._name_decision_thresholds(_compliant_results())
    assert named["decision_threshold"]["model_name"] == "not recorded by the analysis"
    # A matching call whose caller passed no model or scale.
    _write_record(tmp_path, [dict(_call(SHARED), model_name="not stated", prediction_scope="not stated")])
    named = orchestrator._name_decision_thresholds(_compliant_results())
    assert named["decision_threshold"]["model_name"] == "not stated by the analysis"
    assert named["decision_threshold"]["prediction_scope"] == "not stated by the analysis"
    # Calls recorded, none matching.
    _write_record(tmp_path, [_call(0.55)])
    named = orchestrator._name_decision_thresholds(_compliant_results())
    assert named["decision_threshold"]["model_name"] == "not matched to a recorded call"
    # The analysis's own word without a matching call: hedged, as an unconfirmed rule is.
    results = _compliant_results()
    results["decision_threshold"]["prediction_scope"] = "out_of_fold"
    named = orchestrator._name_decision_thresholds(results)
    assert named["decision_threshold"]["prediction_scope"] == (
        "out_of_fold (as the analysis states it, not matched to a recorded call)"
    )
    assert named["decision_threshold"]["prediction_scope_analyst"] == "out_of_fold"
    assert orchestrator._name_decision_thresholds(copy.deepcopy(named)) == named


def _recorded_call_words(tmp_path: Path, call: dict, *, n_train: bool, rule: str) -> tuple:
    from src import numbers

    _write_record(tmp_path, [call])
    results = _compliant_results()
    record = results["decision_threshold"]
    record["rule"] = rule
    if not n_train:
        del results["probability_calibration"]["n_train"]
        del record["n_train"]
    named = _orchestrator(tmp_path)._name_decision_thresholds(results)
    label = _entry(numbers.inventory(named, {}), "results.decision_threshold.threshold").label
    return named["decision_threshold"]["recorded_call"], label


def test_second_C_recorded_call_names_only_what_was_compared(tmp_path: Path) -> None:
    prefix = "matches a call of decision_threshold_from_training that the analysis recorded (compared: "
    rule = "training_quantile_at_training_base_rate"
    words, _ = _recorded_call_words(tmp_path, _call(SHARED), n_train=False, rule="")
    assert words == prefix + "threshold)"
    words, _ = _recorded_call_words(tmp_path, _call(SHARED), n_train=True, rule="")
    assert words == prefix + "threshold and training size)"
    words, label = _recorded_call_words(tmp_path, _call(SHARED), n_train=False, rule=rule)
    assert words == prefix + "threshold and rule)"
    assert "rule: training quantile at training base rate" in label
    words, label = _recorded_call_words(tmp_path, _call(SHARED), n_train=True, rule=rule)
    assert words == prefix + "threshold, training size and rule)"
    assert "rule: training quantile at training base rate" in label
    # The call holds no rule: the rule is not compared, and the label hedges it.
    no_rule = {key: value for key, value in _call(SHARED).items() if key != "rule"}
    words, label = _recorded_call_words(tmp_path, no_rule, n_train=True, rule=rule)
    assert words == prefix + "threshold and training size)"
    assert "rule as the analysis states it (training quantile at training base rate)" in label
