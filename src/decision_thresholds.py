"""Phase 1j batch 47: the two decision thresholds of a prediction run, each named.

Two helpers make two threshold records, and the Analyst was told to store both
under one key. analysis_helpers.decision_threshold_from_training makes the one
threshold every model's thresholded metrics use (a quantile of one model's
training probabilities); calibrated_probability_pipeline makes a second one,
chosen by a criterion (Youden's J by default) on the interpreted model's
calibrated out-of-fold predictions, which applies to that model's calibrated
probabilities only. Dev round 110's analysis cut every model at the first and
stored the second's block as results["decision_threshold"]: nothing in the
record named the first one's rule, the model-performance table's note named
no threshold, the Writer was shown the criterion's value (Youden's J) as a
threshold, and the paper printed J as "a fixed ... cutoff".

This module is the host's one reading of the two:

- name_decision_thresholds (Orchestrator._name_decision_thresholds, on every
  adopted Analyst result) moves a criterion block out of decision_threshold
  when the models share another threshold, keeps it whole under
  decision_threshold_analyst, and, moved or not, says what each threshold
  applies to and what it flags, and which model's training probabilities
  (in-sample or out-of-fold) the training threshold came from, as the
  helper's recorded call names them;
- global_threshold (the tables and the confusion-matrix figure) reads a
  decision_threshold block only when it is a training record that every
  model carries, never a criterion block;
- threshold_label (src/numbers.py) is the Writer's label for the two blocks'
  threshold and criterion-value leaves.

Nothing here chooses or changes a threshold. The flag rates and the scale
check are computed from the recorded test predictions and counts; the words
of a move carry no number.
"""
from __future__ import annotations

import copy
import json
import math
import os
import re
from typing import Any, Mapping, Optional

#: Two thresholds are one cutoff when they differ by no more than this.
TOLERANCE = 1e-9
#: The helper's record of its calls, in the run folder
#: (src.analysis_helpers.DECISION_THRESHOLD_RECORD).
RECORD_FILE = "decision_threshold_record.json"
#: The rule of a moved training record when no recorded call matches it.
NOT_RECORDED = "not recorded by the analysis"
#: Where a replaced criterion block is kept. A key ending in "_analyst" is
#: never cited and every agent's view shows a descriptor in its place
#: (src.results_view.SUPERSEDED_SUFFIX).
ANALYST_KEY = "decision_threshold_analyst"
#: The words of a move: what moved and why. Words only, so nothing in it is a
#: citable number.
PROVENANCE_KEY = "threshold_provenance"
#: The keys this module sets on a threshold block. A comparison of two blocks
#: leaves them out, so a block the host annotated is still the same block.
HOST_KEYS = ("applies_to", "test_flag_rate")
#: The fields of a recorded helper call that a moved training record keeps.
RECORD_FIELDS = (
    "threshold",
    "rule",
    "n_train",
    "train_base_rate",
    "flag_rate_train",
    "capacity",
    "spec_reason",
    "model_name",
    "prediction_scope",
)
#: The two blocks, as key paths.
TRAINING_BLOCK = ("results", "decision_threshold")
CALIBRATED_BLOCK = ("results", "probability_calibration", "threshold")
#: Batch 47 after its diff review: a training record says in words whether a
#: recorded call of the helper gave it. After the second look the words name
#: only what was compared: the threshold always, the training size when the
#: run records one, the rule when the record states one and the call holds
#: one. The Writer's label names the rule as fact only when it was compared.
RECORDED_CALL_KEY = "recorded_call"
CALL_MATCHED_PREFIX = "matches a call of decision_threshold_from_training that the analysis recorded"
CALL_NOT_MATCHED = "matches no call of decision_threshold_from_training that the analysis recorded"
#: What a matching call names for the record: the model whose training
#: probabilities gave the threshold, and whether they were in-sample or
#: out-of-fold. The skills tell the paper to state them as the record names them.
CALL_NAMES = ("model_name", "prediction_scope")
#: The helper's word for an argument its caller did not pass.
NOT_STATED = "not stated"
#: The record's words for a model or scale it cannot name (the second look's
#: should B): a matching call whose caller passed none; recorded calls, none
#: of which matches; no recorded call at all (NOT_RECORDED). A value the
#: analysis wrote itself, with no matching call, is shown with HEDGE, as an
#: unconfirmed rule is in the label.
NOT_STATED_BY_ANALYSIS = "not stated by the analysis"
NOT_MATCHED_TO_CALL = "not matched to a recorded call"
HEDGE = " (as the analysis states it, not matched to a recorded call)"
#: The suffix of an analysis's own value that a host record supersedes.
ANALYST_SUFFIX = "_analyst"
#: The host's test flag rates. They rank last at numbers.tex's cap and enter
#: only when room remains (src.numbers._within_cap; the second look's should A).
FLAG_RATE_KEYS = (
    "results.decision_threshold.test_flag_rate.",
    "results.probability_calibration.threshold.test_flag_rate",
)


def call_matched_words(training_size: bool, rule: bool) -> str:
    """recorded_call's words for a match, naming only what was compared."""
    compared = ["threshold"]
    if training_size:
        compared.append("training size")
    if rule:
        compared.append("rule")
    listed = compared[0] if len(compared) == 1 else ", ".join(compared[:-1]) + " and " + compared[-1]
    return CALL_MATCHED_PREFIX + " (compared: " + listed + ")"


def is_flag_rate_key(key: str) -> bool:
    """One of the host's test flag rates (a numbers.tex key)."""
    text = str(key or "")
    return text.startswith(FLAG_RATE_KEYS[0]) or text == FLAG_RATE_KEYS[1]

#: analysis_helpers.select_classification_threshold's criteria.
_CRITERION_NAMES = {
    "youden": "the Youden criterion",
    "f1": "the F1 criterion",
    "balanced_accuracy": "the balanced-accuracy criterion",
}
_CRITERION_STATISTICS = {
    "youden": "Youden index J (a statistic, not a cutoff)",
    "f1": "F1 score at the chosen cutoff (a statistic, not a cutoff)",
    "balanced_accuracy": "balanced accuracy at the chosen cutoff (a statistic, not a cutoff)",
}
_UNKNOWN_STATISTIC = "the criterion's value at the chosen cutoff (a statistic, not a cutoff)"


def _number(value: Any) -> Optional[float]:
    if value is None or isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def same_cutoff(first: Any, second: Any) -> bool:
    """Both are numbers within TOLERANCE of each other."""
    a, b = _number(first), _number(second)
    return a is not None and b is not None and abs(a - b) <= TOLERANCE


def is_criterion_block(block: Any) -> bool:
    """A select_classification_threshold block: it names its criterion."""
    return isinstance(block, Mapping) and "criterion" in block


def is_training_record(block: Any) -> bool:
    """A decision_threshold_from_training record: a rule, a threshold, no criterion."""
    return (
        isinstance(block, Mapping)
        and "criterion" not in block
        and "rule" in block
        and _number(block.get("threshold")) is not None
    )


def _criterion(block: Mapping) -> str:
    return str(block.get("criterion") or "").strip().lower()


def _without_host_keys(block: Any) -> Any:
    if not isinstance(block, Mapping):
        return block
    return {key: value for key, value in block.items() if key not in HOST_KEYS}


def _model_rows(results: Any) -> dict[str, Mapping]:
    models = results.get("all_models") if isinstance(results, Mapping) else None
    if not isinstance(models, Mapping):
        return {}
    return {str(name): row for name, row in models.items() if isinstance(row, Mapping)}


def _row_threshold(row: Mapping) -> Optional[float]:
    """A model row's own threshold, read as src.tables._resolve_threshold_row reads it."""
    return _number(row.get("threshold", row.get("decision_threshold")))


def common_model_threshold(results: Any) -> Optional[float]:
    """The one threshold every model row carries, or None (no rows, a row
    without one, or two that differ)."""
    rows = _model_rows(results)
    if not rows:
        return None
    values = [_row_threshold(row) for row in rows.values()]
    if any(value is None for value in values):
        return None
    first = values[0]
    if all(abs(value - first) <= TOLERANCE for value in values):
        return first
    return None


def every_model_at(results: Any, threshold: Any) -> bool:
    """Every model row carries this threshold (and there is at least one)."""
    value = _number(threshold)
    rows = _model_rows(results)
    if value is None or not rows:
        return False
    return all(same_cutoff(_row_threshold(row), value) for row in rows.values())


def _test_predictions(results: Any) -> Optional[dict]:
    """The per-model test predictions as src.prediction_curves reads them,
    when they are the test partition's."""
    try:
        from src.prediction_curves import per_model_predictions

        predictions = per_model_predictions(results)
    except Exception:  # noqa: BLE001 - a malformed record is no record
        return None
    if not predictions or predictions.get("partition") != "test":
        return None
    return predictions


def test_flag_rates(results: Any, threshold: Any) -> dict[str, float]:
    """Each model's share of test rows at or above the threshold, from
    results.test_predictions; {} when they are not recorded."""
    value = _number(threshold)
    predictions = _test_predictions(results) if value is not None else None
    if not predictions:
        return {}
    rates: dict[str, float] = {}
    for name in _model_rows(results):
        scores = predictions["models"].get(name)
        if scores is None:
            continue
        rates[name] = float((scores >= value).mean())
    return rates


def raw_scale_holds(results: Any, threshold: Any) -> bool:
    """True when every model's recall and precision, re-scored at this
    threshold from the recorded test predictions (each model's raw scores),
    equal its recorded values. Anything missing makes it False."""
    value = _number(threshold)
    rows = _model_rows(results)
    predictions = _test_predictions(results) if value is not None else None
    if not predictions or not rows:
        return False
    positive = predictions["y_true"] == 1.0
    for name, row in rows.items():
        scores = predictions["models"].get(name)
        recall = _number(row.get("recall_positive", row.get("recall")))
        precision = _number(row.get("precision_positive", row.get("precision")))
        if scores is None or recall is None or precision is None:
            return False
        flagged = scores >= value
        tp = float((flagged & positive).sum())
        fp = float((flagged & ~positive).sum())
        fn = float((~flagged & positive).sum())
        rescored_recall = tp / (tp + fn) if (tp + fn) else 0.0
        rescored_precision = tp / (tp + fp) if (tp + fp) else 0.0
        if abs(rescored_recall - recall) > TOLERANCE or abs(rescored_precision - precision) > TOLERANCE:
            return False
    return True


def training_scope(results: Any, threshold: Any) -> Optional[str]:
    """What a threshold every model carries applies to, or None when not every
    model carries it. "Raw" only when raw_scale_holds."""
    if not every_model_at(results, threshold):
        return None
    words = "every model's thresholded metrics"
    if raw_scale_holds(results, threshold):
        words += ", on each model's raw test probabilities"
    return words


def _calibration_model(results: Any) -> Optional[str]:
    candidates: list[Any] = []
    calibration = results.get("probability_calibration") if isinstance(results, Mapping) else None
    if isinstance(calibration, Mapping):
        for key in ("calibration_record", "calibration"):
            block = calibration.get(key)
            if isinstance(block, Mapping):
                candidates.append(block.get("model"))
    canonical = results.get("calibration") if isinstance(results, Mapping) else None
    if isinstance(canonical, Mapping):
        candidates.append(canonical.get("model"))
    for name in candidates:
        if isinstance(name, str) and name.strip():
            return name.strip()
    return None


def calibrated_scope(results: Any) -> str:
    """What the calibrated threshold applies to."""
    return (
        "the calibrated test probabilities of "
        + (_calibration_model(results) or "the interpreted model")
        + " only"
    )


def calibrated_flag_rate(results: Any) -> Optional[float]:
    """The share of test rows the calibrated threshold flags, from
    probability_calibration.test_at_threshold's counts at that threshold."""
    calibration = results.get("probability_calibration") if isinstance(results, Mapping) else None
    if not isinstance(calibration, Mapping):
        return None
    block = calibration.get("threshold")
    counts = calibration.get("test_at_threshold")
    if not is_criterion_block(block) or not isinstance(counts, Mapping):
        return None
    if not same_cutoff(counts.get("threshold"), block.get("threshold")):
        return None
    values = [_number(counts.get(key)) for key in ("tp", "fp", "tn", "fn")]
    if any(value is None or value < 0 or not value.is_integer() for value in values):
        return None
    total = sum(values)
    if not total:
        return None
    return (values[0] + values[1]) / total


def recorded_calls(output_dir: Any) -> list[Mapping]:
    """The helper's recorded calls in the run folder, oldest first; [] without a record."""
    if not output_dir:
        return []
    try:
        with open(os.path.join(str(output_dir), RECORD_FILE), encoding="utf-8") as handle:
            payload = json.load(handle)
    except (OSError, ValueError):
        return []
    calls = payload.get("calls") if isinstance(payload, Mapping) else None
    if not isinstance(calls, list):
        return []
    return [call for call in calls if isinstance(call, Mapping)]


def _run_n_train(results: Any, record: Any = None) -> Optional[int]:
    """The training split's size as the run records it: the calibration
    block's n_train, else the training record's own n_train."""
    calibration = results.get("probability_calibration") if isinstance(results, Mapping) else None
    candidates = [calibration.get("n_train") if isinstance(calibration, Mapping) else None]
    if is_training_record(record):
        candidates.append(record.get("n_train"))
    for candidate in candidates:
        value = _number(candidate)
        if value is not None and value > 0 and value.is_integer():
            return int(value)
    return None


def _call_rule(call: Mapping) -> Optional[str]:
    rule = call.get("rule")
    return rule if isinstance(rule, str) and rule.strip() else None


def matching_call(
    calls: list[Mapping], threshold: Any, n_train: Optional[int], rule: Optional[str] = None
) -> Optional[Mapping]:
    """The newest recorded call with this threshold (within TOLERANCE), the
    run's n_train when the run records it, and this rule when one is given
    and the call holds one."""
    for call in reversed(calls):
        if not same_cutoff(call.get("threshold"), threshold):
            continue
        if n_train is not None and _number(call.get("n_train")) != float(n_train):
            continue
        if rule is not None and _call_rule(call) is not None and _call_rule(call) != rule:
            continue
        return call
    return None


def _stated_rule(record: Mapping) -> Optional[str]:
    """A training record's rule, unless it says the rule was not recorded."""
    rule = record.get("rule")
    if not isinstance(rule, str) or not rule.strip() or rule.strip() == NOT_RECORDED:
        return None
    return rule.strip()


def _rule_confirmed(record: Mapping) -> bool:
    """recorded_call says a matching call was compared on the rule too."""
    return record.get(RECORDED_CALL_KEY) in (
        call_matched_words(False, True),
        call_matched_words(True, True),
    )


def _host_words(value: Any) -> bool:
    """A value the host wrote, not one the analysis did."""
    return isinstance(value, str) and (
        value in (NOT_RECORDED, NOT_MATCHED_TO_CALL, NOT_STATED_BY_ANALYSIS) or value.endswith(HEDGE)
    )


def _analysis_word(record: Mapping, key: str) -> Optional[str]:
    """The model or scale the analysis wrote itself, if it did: kept under
    <key>_analyst once the host has written the key, else the key's own value."""
    for candidate in (record.get(key + ANALYST_SUFFIX), record.get(key)):
        if isinstance(candidate, str) and candidate.strip() and not _host_words(candidate):
            return candidate.strip()
    return None


def _set_scope(block: dict, results: Any) -> Optional[str]:
    """Set (never append) applies_to and test_flag_rate on a block whose
    threshold every model carries; remove them when not every model does.
    Returns what it applies to, or None."""
    threshold = _number(block.get("threshold"))
    scope = training_scope(results, threshold)
    if scope is None:
        block.pop("applies_to", None)
        block.pop("test_flag_rate", None)
        return None
    block["applies_to"] = scope
    rates = test_flag_rates(results, threshold)
    if rates:
        block["test_flag_rate"] = rates
    else:
        block.pop("test_flag_rate", None)
    return scope


def _name_training_record(record: dict, results: Any, output_dir: Any) -> str:
    """The model and the scale of the training probabilities, from the
    matching recorded call (set, never appended), and what the record applies
    to and flags. Returns the log's words.

    The words (the second look's should B): a matching call whose caller
    passed no model or scale gives "not stated by the analysis"; with no
    matching call, "not matched to a recorded call" when the run recorded
    calls, "not recorded by the analysis" when it recorded none; a model or
    scale the analysis wrote itself, with no matching call, is shown with
    HEDGE (its own word kept under <key>_analyst). recorded_call names only
    what was compared (should C)."""
    calls = recorded_calls(output_dir)
    n_train = _run_n_train(results, record)
    rule = _stated_rule(record)
    call = matching_call(calls, record.get("threshold"), n_train, rule)
    if call is not None:
        record[RECORDED_CALL_KEY] = call_matched_words(
            n_train is not None, rule is not None and _call_rule(call) is not None
        )
        for key in CALL_NAMES:
            value = call.get(key)
            if not isinstance(value, str) or not value.strip() or value.strip() == NOT_STATED:
                value = NOT_STATED_BY_ANALYSIS
            own = _analysis_word(record, key)
            if own is not None and own != value and (key + ANALYST_SUFFIX) not in record:
                # The analysis's own differing word is kept, never cited.
                record[key + ANALYST_SUFFIX] = own
            record[key] = value
        words = "decision_threshold matches a recorded call (model and scale copied)"
    else:
        record[RECORDED_CALL_KEY] = CALL_NOT_MATCHED
        unknown = NOT_MATCHED_TO_CALL if calls else NOT_RECORDED
        for key in CALL_NAMES:
            own = _analysis_word(record, key)
            if own is None:
                record[key] = unknown
            else:
                record.setdefault(key + ANALYST_SUFFIX, own)
                record[key] = own + HEDGE
        words = "decision_threshold matches no recorded call (model and scale " + unknown + ")"
    if _set_scope(record, results) is not None:
        words += "; it is the cutoff behind every model's thresholded metrics"
    return words


def _name_calibrated_block(results: Any) -> bool:
    """Set (never append) applies_to and test_flag_rate on the calibrated
    threshold block, its rate from test_at_threshold's counts."""
    calibration = results.get("probability_calibration") if isinstance(results, Mapping) else None
    if not isinstance(calibration, dict):
        return False
    block = calibration.get("threshold")
    if not isinstance(block, dict) or not is_criterion_block(block):
        return False
    block["applies_to"] = calibrated_scope(results)
    rate = calibrated_flag_rate(results)
    if rate is None:
        block.pop("test_flag_rate", None)
    else:
        block["test_flag_rate"] = rate
    return True


def _why_not_moved(results: Mapping) -> Optional[str]:
    """Why decision_threshold stays where it is, or None when it moves."""
    if "decision_threshold" not in results:
        return "the result records no decision_threshold"
    block = results.get("decision_threshold")
    if not isinstance(block, Mapping):
        return "decision_threshold is not a block"
    if not is_criterion_block(block):
        return "decision_threshold holds no criterion block"
    common = common_model_threshold(results)
    if common is None:
        return "the models do not share one threshold"
    if same_cutoff(common, block.get("threshold")):
        return "the models' shared threshold is the criterion block's own"
    return None


def _move(moved: dict, output_dir: Any) -> tuple[str, bool]:
    """Move the criterion block out of decision_threshold, on the copy.
    Returns (the log's words, whether the calibrated slot holds a different
    block)."""
    block = moved["decision_threshold"]
    common = common_model_threshold(moved)
    analyst_block = copy.deepcopy(dict(block))
    moved[ANALYST_KEY] = analyst_block
    conflict = False
    calibration = moved.get("probability_calibration")
    if isinstance(calibration, dict):
        held = calibration.get("threshold")
        if held is None:
            calibration["threshold"] = copy.deepcopy(analyst_block)
            kept = "copied to probability_calibration.threshold, which held none"
        elif _without_host_keys(held) == _without_host_keys(analyst_block):
            kept = "already at probability_calibration.threshold (the same block)"
        else:
            conflict = True
            kept = (
                "in conflict with probability_calibration.threshold, which holds a different "
                "block and is left as it was; the replaced block is kept only under " + ANALYST_KEY
            )
    else:
        kept = (
            "not kept as a calibrated threshold: the run records no probability_calibration "
            "block and none is created; the replaced block is kept only under " + ANALYST_KEY
        )

    n_train = _run_n_train(moved)
    call = matching_call(recorded_calls(output_dir), common, n_train)
    if call is not None:
        training: dict[str, Any] = {
            key: copy.deepcopy(call[key]) for key in RECORD_FIELDS if key in call
        }
        source = (
            "the call of decision_threshold_from_training that the analysis recorded with "
            "this threshold"
            + (" and the run's training size" if n_train is not None else "")
        )
    else:
        training = {"threshold": common, "rule": NOT_RECORDED}
        source = (
            "no call of decision_threshold_from_training that the analysis recorded matches "
            "the models' shared threshold, so its rule is " + NOT_RECORDED
        )
    moved["decision_threshold"] = training
    moved[PROVENANCE_KEY] = {
        "moved": (
            "decision_threshold held a criterion block whose threshold is not the one "
            "threshold every model's thresholded metrics use; the block is kept whole "
            "under " + ANALYST_KEY + ", which is never cited"
        ),
        "decision_threshold": "the models' shared threshold: " + source,
        "calibrated_threshold": "the criterion block is " + kept,
    }
    words = (
        "moved: decision_threshold now holds the models' shared threshold (rule "
        + str(training.get("rule"))
        + "); the criterion block is kept under " + ANALYST_KEY + " and is " + kept
    )
    return words, conflict


def name_decision_thresholds(results: Any, output_dir: Any = None) -> tuple[Any, Optional[str]]:
    """(results, event): each decision threshold under its own key, named with
    what it applies to and what it flags, and a line for the run's log.

    The move. Nothing moves when decision_threshold is absent or a number
    (fixtures cite \\val{results.decision_threshold}), when it holds no
    criterion block, when the models do not share one threshold, or when their
    shared threshold is the block's own. A move keeps the Analyst's block whole
    under decision_threshold_analyst; copies it to
    probability_calibration.threshold only when that block exists and holds no
    threshold (probability_calibration is never created; a different block
    there is left as it was and named a conflict); makes decision_threshold the
    helper's newest recorded call whose threshold is the models' shared one
    (and whose n_train is the run's, when the run records it), or {threshold,
    rule: "not recorded by the analysis"} when no call matches; and writes the
    words of the move into threshold_provenance.

    The names, on every path, moved or not (batch 47 after its diff review):
    a training record gets the model and the scale of its training
    probabilities from the matching recorded call (its threshold within
    TOLERANCE, the run's n_train and its rule), or the words that no recorded
    call matches; a decision_threshold block whose threshold every model
    carries gets applies_to and test_flag_rate; the calibrated block gets them
    too, unless a move found a different block there. Everything is set,
    never appended.

    The input is never changed: the step works on a copy. A second call on the
    result changes nothing, so the step is idempotent.
    """
    if not isinstance(results, dict):
        return results, None
    calibration = results.get("probability_calibration")
    calibrated_present = isinstance(calibration, Mapping) and is_criterion_block(
        calibration.get("threshold")
    )
    if "decision_threshold" not in results and not calibrated_present:
        return results, None
    named = copy.deepcopy(results)
    reason = _why_not_moved(named)
    conflict = False
    if reason is None:
        words, conflict = _move(named, output_dir)
    else:
        words = "not moved: " + reason
    parts = [words]
    record = named.get("decision_threshold")
    if isinstance(record, dict) and is_training_record(record):
        parts.append(_name_training_record(record, named, output_dir))
    elif isinstance(record, dict) and is_criterion_block(record):
        if _set_scope(record, named) is not None:
            parts.append("the criterion block is the cutoff behind every model's thresholded metrics")
    if not conflict and _name_calibrated_block(named):
        parts.append("the calibrated threshold says what it applies to")
    if named == results:
        return results, words
    return named, "; ".join(parts)


def global_threshold(results: Any) -> Optional[tuple[float, str]]:
    """(value, key) of the one threshold behind every model's thresholded
    metrics, or None.

    A number under decision_threshold, classification_threshold, threshold or
    meta.decision_threshold is read as before. A decision_threshold block is
    read only when it is a training record (a rule, no criterion) and every
    model carries its threshold. A criterion block is never read: round 110's
    0.8696 would have been printed beside recall and precision at 0.2959.
    """
    if not isinstance(results, Mapping):
        return None
    for key in ("decision_threshold", "classification_threshold", "threshold"):
        value = results.get(key)
        number = _number(value)
        if number is not None:
            return number, "results." + key
        if key == "decision_threshold" and is_training_record(value):
            threshold = _number(value.get("threshold"))
            if threshold is not None and every_model_at(results, threshold):
                return threshold, "results.decision_threshold.threshold"
    meta = results.get("meta")
    if isinstance(meta, Mapping):
        number = _number(meta.get("decision_threshold"))
        if number is not None:
            return number, "results.meta.decision_threshold"
    return None


def printed_as_its_key(
    value: Any, key: str, results: Any = None, data_report: Any = None
) -> Optional[str]:
    """The threshold as numbers.tex prints its key (its kind and its format),
    or None when that is not a plain decimal. The table note and the
    confusion-matrix caption print it this way, so a paper shows one form."""
    number = _number(value)
    if number is None:
        return None
    try:
        from src import numbers as numbers_mod

        kind = numbers_mod._value_aware_kind_from_value(
            key, numbers_mod.classify_with_context(key, results, data_report), number
        )
        printed = numbers_mod._format(number, kind)
    except Exception:  # noqa: BLE001 - the caller keeps its own format
        return None
    if not isinstance(printed, str) or not re.fullmatch(r"\d*\.?\d+", printed):
        return None
    return printed


def global_threshold_printed(results: Any, data_report: Any, value: Any) -> Optional[str]:
    """printed_as_its_key for a value that is the guarded global threshold
    (within TOLERANCE), else None."""
    found = global_threshold(results)
    if found is None or not same_cutoff(found[0], value):
        return None
    return printed_as_its_key(found[0], found[1], results, data_report)


def threshold_label(raw_key: str, results: Any) -> Optional[str]:
    """The Writer's label for a threshold or criterion-value leaf of the two
    blocks, keyed on the full path and the block's criterion; None for any
    other key (its label is the usual one)."""
    segments = tuple(str(raw_key or "").split("."))
    if not isinstance(results, Mapping):
        return None
    if len(segments) == 3 and segments[:2] == TRAINING_BLOCK:
        block = results.get("decision_threshold")
        calibrated = False
    elif len(segments) == 4 and segments[:3] == CALIBRATED_BLOCK:
        calibration = results.get("probability_calibration")
        block = calibration.get("threshold") if isinstance(calibration, Mapping) else None
        calibrated = True
    else:
        return None
    if not isinstance(block, Mapping):
        return None
    leaf = segments[-1]
    criterion = _criterion(block) if is_criterion_block(block) else ""
    if leaf == "value":
        if not is_criterion_block(block):
            return None
        return _CRITERION_STATISTICS.get(criterion, _UNKNOWN_STATISTIC)
    if leaf != "threshold":
        return None
    applies = block.get("applies_to")
    applies = applies.strip() if isinstance(applies, str) and applies.strip() else None
    chosen_by = _CRITERION_NAMES.get(criterion, "its criterion")
    if calibrated:
        if not is_criterion_block(block):
            return None
        return (
            "cutoff on " + (applies or calibrated_scope(results)) + ", chosen by " + chosen_by
            + " on the calibrated out-of-fold training predictions"
        )
    if is_criterion_block(block):
        words = "cutoff chosen by " + chosen_by + " on held-out predictions"
        scope = applies or training_scope(results, block.get("threshold"))
        if scope:
            words += "; it is the cutoff behind " + scope
        return words
    if "rule" not in block:
        return None
    rule = _stated_rule(block)
    if rule is None:
        rule_words = "rule " + NOT_RECORDED
    elif _rule_confirmed(block):
        rule_words = "rule: " + rule.replace("_", " ")
    else:
        # Batch 47 after its diff review: a rule no recorded call confirms is
        # the analysis's word, not a fact (round 110's first replies wrote the
        # helper's rule beside the Youden cutoff).
        rule_words = (
            "rule as the analysis states it (" + rule.replace("_", " ")
            + "), not matched to a recorded call of decision_threshold_from_training"
        )
    scope = applies or training_scope(results, block.get("threshold"))
    if scope:
        return "cutoff behind " + scope + "; " + rule_words
    return (
        "cutoff set on the training data, which the models' rows do not all record as "
        "their threshold; " + rule_words
    )
