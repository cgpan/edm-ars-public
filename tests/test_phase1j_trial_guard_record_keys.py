"""The fix trial (2026-11-15): the key table says that the positivity guard's
own figures are the training split's.

The guard counts and measures on train_X and nothing else
(src.causal_data_contract.assess_causal_positivity), and the host writes its
record into the data report. The key table took each key's "describes" word
from its path, "analytic sample", and four of the record's keys had a note.
Dev round 102's x1mtheff_itr: n_rows 11,175 would read "analytic sample"
beside an analytic sample of 13,925. Since the same day the run's data report
keeps the record after a DataEngineer revision too, so these keys reach the
Writer in most causal runs. The two records below are round 102's, as the
host wrote them (texts cut).
"""
from __future__ import annotations

import copy

import pytest

from src import fact_position as fp
from src.numbers import inventory, verified_numbers_block

PREFIX = "data_report.positivity_guard."
# Dev round 102, x1mtheff_itr: an ATT with the treated-only common-support restriction.
X1_GUARD = {
    "schema": "causal-positivity-record",
    "abort_reason": None,
    "common_support_restriction": True,
    "common_support_source": "Q46 ATT default (treated-only common support)",
    "decision": "pass",
    "discard_rule": "treated students with propensity > 0.95 or above the largest control propensity are discarded",
    "estimand": "ATT",
    "estimand_source": "spec.estimand",
    "excluded_by_arm": {"treated": 0, "control": 0},
    "excluded_total": 0,
    "max_control_propensity": 0.9207825326753039,
    "n_control": 4517,
    "n_control_used": 4517,
    "n_discarded_above_0_95": 0,
    "n_discarded_above_max_control": 1,
    "n_discarded_outside_control_support": 1,
    "n_rows": 11175,
    "n_rows_restricted": 11174,
    "n_treated": 6658,
    "n_treated_above_0_95": 0,
    "n_treated_above_max_control": 1,
    "n_treated_pre_discard": 6658,
    "n_treated_used": 6657,
    "overlap_population": None,
    "overlap_population_source": "absent",
    "population_arm_floor": 500,
    "restricted_population": {
        "estimand": "ATT", "n_rows_pre_discard": 11175, "n_treated_pre_discard": 6658,
        "n_discarded_off_support": 1, "n_treated_used": 6657, "n_control_used": 4517,
        "n_rows_restricted": 11174, "max_control_propensity": 0.9207825326753039, "tail_high": 0.95,
    },
    "retained_by_arm": {"treated": 6658, "control": 4517},
    "tail_fraction_limit": 0.1,
    "tail_fraction_measured": 0.00015019525382997898,
    "tail_high": 0.95,
    "tail_low": 0.05,
}
X1_REPORT = {
    "original_n": 23503, "analytic_n": 13925, "n_train": 11175, "n_test": 2750,
    "treatment_variable": "X1MTHEFF",
    "class_balance": {"class_0": 3124 / 13925, "class_1": 10801 / 13925},
    "positivity_guard": X1_GUARD,
}
X1_RESULTS = {"analytic_n": 13925, "estimand": "ATT"}
# Dev round 102, ho_itr_apmath_college: an ATE with declared overlap bounds.
HO_GUARD = dict(
    X1_GUARD,
    common_support_restriction=False, common_support_source="absent", discard_rule=None, estimand="ATE",
    excluded_by_arm={"treated": 194, "control": 5057}, excluded_total=5251, max_control_propensity=None,
    n_control=10927, n_control_used=10927, n_discarded_above_max_control=0,
    n_discarded_outside_control_support=0, n_rows=13281, n_rows_restricted=13281, n_treated=2354,
    n_treated_above_max_control=0, n_treated_pre_discard=2354, n_treated_used=2354,
    overlap_population={"propensity_min": 0.05, "propensity_max": 0.95, "apply_before": "cate_surface_and_policy_value"},
    overlap_population_source="spec.overlap_population", restricted_population=None,
    retained_by_arm={"treated": 2160, "control": 5870}, tail_fraction_measured=0.0,
)
HO_REPORT = {
    "original_n": 23503, "analytic_n": 16487, "n_train": 13281, "n_test": 3206,
    "treatment_variable": "X3TCREDAPMTH",
    "class_balance": {"class_0": 4013 / 16487, "class_1": 12474 / 16487},
    "positivity_guard": HO_GUARD,
}
HO_RESULTS = {"analytic_n": 16487, "estimand": "ATE"}

DECLARED = (
    "tail_low", "tail_high", "tail_fraction_limit", "population_arm_floor",
    # The ATT record's nested block repeats the upper tail bound: declared there too.
    "restricted_population.tail_high",
)
X1_COUNTS = (
    "n_control", "n_control_used", "n_discarded_above_0_95", "n_discarded_above_max_control",
    "n_discarded_outside_control_support", "n_rows_restricted", "n_treated", "n_treated_above_0_95",
    "n_treated_above_max_control", "n_treated_pre_discard", "n_treated_used", "excluded_total",
    "excluded_by_arm.treated", "excluded_by_arm.control", "retained_by_arm.treated", "retained_by_arm.control",
    "restricted_population.n_treated_pre_discard", "restricted_population.n_discarded_off_support",
    "restricted_population.n_treated_used", "restricted_population.n_control_used",
    "restricted_population.n_rows_pre_discard", "restricted_population.n_rows_restricted",
)
X1_MEASURES = ("max_control_propensity", "tail_fraction_measured", "restricted_population.max_control_propensity")


def _tables(results: dict, report: dict) -> tuple[list, dict, dict]:
    results, report = copy.deepcopy(results), copy.deepcopy(report)
    entries = inventory(results, report)
    return entries, fp.position_notes(entries, results, report), fp.describes_overrides(entries, results, report)


def _guard_keys(entries: list) -> list[str]:
    return [str(entry.key) for entry in entries if str(entry.key).startswith(PREFIX)]


def test_the_two_recorded_shapes() -> None:
    assert fp._guard_report({"data_report": X1_REPORT}) is not None
    assert X1_REPORT["positivity_guard"]["n_rows"] == X1_REPORT["n_train"] != X1_REPORT["analytic_n"]
    assert HO_REPORT["positivity_guard"]["n_rows"] == HO_REPORT["n_train"] != HO_REPORT["analytic_n"]
    entries, _notes, _describes = _tables(X1_RESULTS, X1_REPORT)
    keys = _guard_keys(entries)
    for leaf in X1_COUNTS + X1_MEASURES + DECLARED + ("n_rows",):
        assert PREFIX + leaf in keys, leaf


TREATED_WORDS = "the training split's treated students"
CONTROL_WORDS = "the training split's control students"


def _words(leaf: str) -> str:
    """What the column says of a figure of the guard, by what its name says of the arm."""
    name = leaf.rsplit(".", 1)[-1]
    if name.startswith("n_discarded_") or "treated" in leaf:
        return TREATED_WORDS
    if "control" in leaf:
        return CONTROL_WORDS
    return "training split"


def test_every_figure_of_the_record_reads_training_split() -> None:
    entries, _notes, describes = _tables(X1_RESULTS, X1_REPORT)
    for leaf in X1_COUNTS + X1_MEASURES + ("n_rows",):
        assert describes[PREFIX + leaf] == _words(leaf), leaf
    # The words, key by key, for the keys that matter most.
    assert describes[PREFIX + "n_rows"] == "training split"
    assert describes[PREFIX + "n_rows_restricted"] == "training split"
    assert describes[PREFIX + "excluded_total"] == "training split"
    assert describes[PREFIX + "n_treated"] == TREATED_WORDS
    assert describes[PREFIX + "n_control_used"] == CONTROL_WORDS
    assert describes[PREFIX + "excluded_by_arm.control"] == CONTROL_WORDS
    assert describes[PREFIX + "max_control_propensity"] == CONTROL_WORDS
    # The discard counts are counts of treated students, whatever their name says.
    assert describes[PREFIX + "n_discarded_outside_control_support"] == TREATED_WORDS
    assert describes[PREFIX + "n_discarded_above_max_control"] == TREATED_WORDS
    assert describes[PREFIX + "n_treated_above_max_control"] == TREATED_WORDS
    # No figure of the record is left with a word for another sample.
    for key in _guard_keys(entries):
        if key[len(PREFIX):] not in DECLARED:
            assert "training split" in describes.get(key, ""), key
    entries, _notes, describes = _tables(HO_RESULTS, HO_REPORT)
    for leaf in ("n_rows", "n_treated", "n_control", "excluded_total", "excluded_by_arm.treated",
                 "excluded_by_arm.control", "retained_by_arm.treated", "retained_by_arm.control"):
        assert describes[PREFIX + leaf] == _words(leaf), leaf


def test_the_role_check_reads_the_discard_counts_as_counts_of_treated_students() -> None:
    from src.fact_sheet import POP_ANALYTIC, POP_CONTROL, POP_TREATED, fact_population

    for record in ("data_report.positivity_guard.", "results.positivity_diagnostics.",
                   "results.positivity_diagnostics.restricted_population."):
        for leaf in ("n_discarded_outside_control_support", "n_discarded_above_max_control",
                     "n_discarded_above_0_95", "n_discarded_off_support"):
            assert fact_population(record + leaf) == POP_TREATED, record + leaf
    # Only those names, and only in those two records: the rest reads as before.
    assert fact_population("data_report.positivity_guard.max_control_propensity") == POP_CONTROL
    assert fact_population("data_report.positivity_guard.n_control_used") == POP_CONTROL
    assert fact_population("data_report.positivity_guard.n_rows") == POP_ANALYTIC
    assert fact_population("data_report.n_discarded_missing_outcome") == POP_ANALYTIC
    assert fact_population("results.estimates.M1.n_discarded_control") == POP_CONTROL


def test_the_number_of_rows_says_what_it_is() -> None:
    _entries, notes, _describes = _tables(X1_RESULTS, X1_REPORT)
    assert fp.GUARD_ROWS_NOTE in notes[PREFIX + "n_rows"]
    assert "not the analytic sample's size" in notes[PREFIX + "n_rows"]
    assert "counted in the training split" not in notes[PREFIX + "n_rows"]


@pytest.mark.parametrize("leaf", X1_COUNTS)
def test_every_count_of_the_record_is_counted_in_the_training_split(leaf: str) -> None:
    _entries, notes, _describes = _tables(X1_RESULTS, X1_REPORT)
    assert (
        "counted in the training split, which has 11,175 students (key " + PREFIX + "n_rows)"
    ) in notes[PREFIX + leaf]


def test_the_other_runs_counts_name_its_own_split() -> None:
    _entries, notes, _describes = _tables(HO_RESULTS, HO_REPORT)
    for leaf in ("excluded_total", "excluded_by_arm.treated", "excluded_by_arm.control", "n_treated", "n_control"):
        assert "counted in the training split, which has 13,281 students" in notes[PREFIX + leaf], leaf


def test_a_measure_that_is_no_count_gets_the_word_and_no_count_note() -> None:
    _entries, notes, describes = _tables(X1_RESULTS, X1_REPORT)
    for leaf in X1_MEASURES:
        assert describes[PREFIX + leaf] == _words(leaf)
        assert "counted in the training split" not in notes.get(PREFIX + leaf, "")


def test_a_declared_constant_keeps_its_word_and_says_that_it_is_a_limit() -> None:
    entries, notes, describes = _tables(X1_RESULTS, X1_REPORT)
    for leaf in DECLARED:
        key = PREFIX + leaf
        assert key in _guard_keys(entries)
        assert key not in describes
        assert fp.GUARD_DECLARED_NOTE in notes[key]
        assert "training split" not in notes[key]
    assert fp.GUARD_DECLARED_NOTE == "a limit set for the positivity guard, not a count or a share of any sample"
    # The declared overlap bounds of the other run: the same.
    entries, notes, describes = _tables(HO_RESULTS, HO_REPORT)
    bounds = [key for key in _guard_keys(entries) if key.startswith(PREFIX + "overlap_population.")]
    assert len(bounds) == 2
    for key in bounds:
        assert key not in describes and fp.GUARD_DECLARED_NOTE in notes[key]
    # Without the host's record nothing is said of such a name.
    report = copy.deepcopy(X1_REPORT)
    report["positivity_guard"] = dict(X1_GUARD, schema="another")
    _e, notes_before, _d = _tables(X1_RESULTS, report)
    assert not any(fp.GUARD_DECLARED_NOTE in note for note in notes_before.values())


# --- the host's copy of the guard's figures in the result record -----------------------------

RESULT = "results.positivity_diagnostics."


def _reconciled(results: dict, report: dict) -> dict:
    """The results as the host leaves them after its overlay of the guard's record."""
    from src.orchestrator import _reconcile_positivity_diagnostics

    results = copy.deepcopy(results)
    results["positivity_diagnostics"] = {"n_trimmed": 0, "n_after_trim": 13925, "ps_min": 0.18, "ps_max": 0.94}
    return _reconcile_positivity_diagnostics(results, copy.deepcopy(report["positivity_guard"]))


def test_the_same_number_reads_the_same_in_both_records() -> None:
    """The review's case: 11,174 read "training split" in the data report and
    "analytic sample" in the results, in one table."""
    results = _reconciled(X1_RESULTS, X1_REPORT)
    entries, notes, describes = _tables(results, X1_REPORT)
    for leaf in ("restricted_population.n_rows_restricted", "restricted_population.n_rows_pre_discard",
                 "restricted_population.n_discarded_off_support", "restricted_population.n_treated_used",
                 "restricted_population.n_control_used", "n_discarded_outside_control_support"):
        assert describes[RESULT + leaf] == _words(leaf), leaf
        assert (
            "counted in the training split, which has 11,175 students (key " + RESULT + "n_training_split)"
        ) in notes[RESULT + leaf], leaf
    assert describes[RESULT + "restricted_population.n_rows_restricted"] == describes[PREFIX + "n_rows_restricted"]
    assert describes[RESULT + "n_discarded_outside_control_support"] == TREATED_WORDS
    for leaf in ("tail_fraction_measured", "extreme_tail_fraction"):
        assert describes[RESULT + leaf] == "training split", leaf
        assert "counted in the training split" not in notes.get(RESULT + leaf, "")
    # The two counts that had the note keep it, and the split's own size keeps its word.
    assert notes[RESULT + "n_treated_used"].endswith("which has 11,175 students (key " + RESULT + "n_training_split)")
    assert RESULT + "n_training_split" not in describes
    assert RESULT + "restricted_population.tail_high" not in describes


def test_the_analyses_own_figures_in_that_record_are_not_the_guards() -> None:
    results = _reconciled(X1_RESULTS, X1_REPORT)
    _entries, notes, describes = _tables(results, X1_REPORT)
    for leaf in ("n_trimmed", "n_after_trim", "ps_min", "ps_max", "analyst_extreme_tail_fraction"):
        assert RESULT + leaf not in describes, leaf
        assert "training split" not in notes.get(RESULT + leaf, ""), leaf


@pytest.mark.parametrize(
    "change",
    [
        lambda record: record.__setitem__("source", "analyst_pooled"),
        lambda record: record.pop("source"),
        lambda record: record.pop("n_training_split"),
        lambda record: record.__setitem__("n_training_split", 0),
        lambda record: record.__setitem__("n_training_split", 11175.0),
    ],
)
def test_a_result_record_the_overlay_did_not_write_gets_nothing(change) -> None:
    results = _reconciled(X1_RESULTS, X1_REPORT)
    change(results["positivity_diagnostics"])
    report = copy.deepcopy(X1_REPORT)
    report.pop("positivity_guard")
    _entries, notes, describes = _tables(results, report)
    assert not any(key.startswith(RESULT) for key in describes)
    assert not any("training split" in note for key, note in notes.items() if key.startswith(RESULT))


def test_a_copied_count_larger_than_the_split_gets_no_note() -> None:
    results = _reconciled(X1_RESULTS, X1_REPORT)
    results["positivity_diagnostics"]["restricted_population"]["n_rows_restricted"] = 20000
    _entries, notes, _describes = _tables(results, X1_REPORT)
    assert "counted in the training split" not in notes.get(RESULT + "restricted_population.n_rows_restricted", "")
    assert "counted in the training split" in notes[RESULT + "restricted_population.n_treated_used"]


def test_the_four_keys_that_had_a_note_keep_it_word_for_word() -> None:
    _entries, notes, _describes = _tables(HO_RESULTS, HO_REPORT)
    for leaf in ("n_treated_used", "n_control_used", "retained_by_arm.treated", "retained_by_arm.control"):
        assert notes[PREFIX + leaf].endswith(
            "counted in the training split, which has 13,281 students (key " + PREFIX + "n_rows)"
        ), leaf


@pytest.mark.parametrize(
    "record",
    [
        {"analytic_n": 13925, "population": "analytic_sample", "note": "computed by the Analyst"},  # round 102's agent record
        dict(X1_GUARD, schema="something-else"),
        {key: value for key, value in X1_GUARD.items() if key != "schema"},
        dict(X1_GUARD, n_rows=None),
        dict(X1_GUARD, n_rows=0),
        dict(X1_GUARD, n_rows=11175.0),
        dict(X1_GUARD, n_rows="11175"),
        dict(X1_GUARD, n_rows=True),
    ],
)
def test_a_record_that_is_not_the_hosts_gets_nothing(record: dict) -> None:
    report = copy.deepcopy(X1_REPORT)
    report["positivity_guard"] = record
    entries, notes, describes = _tables(X1_RESULTS, report)
    assert fp._guard_report({"data_report": report}) is None
    for key in _guard_keys(entries):
        assert key not in describes, key
        assert "training split" not in notes.get(key, ""), key


def test_a_count_larger_than_the_split_gets_no_note() -> None:
    report = copy.deepcopy(X1_REPORT)
    report["positivity_guard"]["excluded_total"] = 11176
    report["positivity_guard"]["n_rows_restricted"] = 11175
    _entries, notes, describes = _tables(X1_RESULTS, report)
    assert "counted in the training split" not in notes.get(PREFIX + "excluded_total", "")
    # A count equal to the split's size is still a count of it, and the
    # record's other keys keep their notes.
    assert "counted in the training split" in notes[PREFIX + "n_rows_restricted"]
    assert "counted in the training split" in notes[PREFIX + "n_treated_pre_discard"]
    assert describes[PREFIX + "n_rows"] == "training split"


def test_a_record_whose_arms_exceed_its_rows_gets_nothing() -> None:
    # 20,000 treated students in a split of 11,175: not a record of the guard
    # as it writes one, so no key of it is called the training split's.
    report = copy.deepcopy(X1_REPORT)
    report["positivity_guard"]["n_treated"] = 20000
    entries, notes, describes = _tables(X1_RESULTS, report)
    assert fp._guard_report({"data_report": report}) is None
    for key in _guard_keys(entries):
        assert key not in describes, key
        if key[len(PREFIX):] not in ("n_treated_used", "n_control_used", "retained_by_arm.treated",
                                     "retained_by_arm.control"):
            assert "training split" not in notes.get(key, ""), key


def test_a_run_without_the_record_is_what_it_was() -> None:
    report = copy.deepcopy(X1_REPORT)
    report.pop("positivity_guard")
    entries, notes, describes = _tables(X1_RESULTS, report)
    assert _guard_keys(entries) == []
    assert describes == {}
    assert not any("training split" in note for note in notes.values())


def test_the_keys_outside_the_record_are_what_they_were() -> None:
    with_record = _tables(X1_RESULTS, X1_REPORT)
    report = copy.deepcopy(X1_REPORT)
    report.pop("positivity_guard")
    without = _tables(X1_RESULTS, report)
    outside = [str(entry.key) for entry in without[0]]
    assert outside and not any(key.startswith(PREFIX) for key in outside)
    for key in outside:
        assert with_record[1].get(key) == without[1].get(key), key
        assert with_record[2].get(key) == without[2].get(key), key


def test_the_key_table_row_shows_the_word_and_the_note() -> None:
    entries, notes, describes = _tables(X1_RESULTS, X1_REPORT)
    block = verified_numbers_block(entries, notes=notes, describes=describes)
    row = next(line for line in block.splitlines() if line.startswith("| " + PREFIX + "n_rows |"))
    assert "| training split |" in row and "analytic sample |" not in row
    assert "not the analytic sample's size" in row
    row = next(line for line in block.splitlines() if line.startswith("| " + PREFIX + "n_rows_restricted |"))
    assert "| training split |" in row and "which has 11,175 students" in row
