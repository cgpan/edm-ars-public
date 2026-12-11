"""The trial, after run 6: the subgroup table's own note says what its rows leave out.

Dev round 96, ho_itr_apmath_college (released): Table 3 printed the helper's
ten rows. Four upper interval ends were printed as 1.000 because the helper
had cut them at the limit of a probability, and the race rows hold 9,871 of
the evaluation's 10,535 students (the sex rows 10,532). The helper's record
said both; no text of the paper did. The table's note said only "the recorded
95% confidence interval".

The two facts are now sentences of the table's note, written by code from the
contract's own record: the count of students in no row from estimates.M7.n and
the printed rows, the count of cut intervals from the helper's list, which the
contract copies beside the rows. Only when the rows are the helper's own.
"""
from __future__ import annotations

import copy

import pytest

from src import itr_contract, tables
from tests.test_phase1j_trial_itr_subgroups import HELPER_ROWS, a_call, adopt, helper_record, results_with

CUT = itr_contract.HELPER_INTERVAL_CUT_KEY
LABELS = {"X1SEX": "Student's sex", "X1RACE": "Student's race/ethnicity"}
#: Round 96's ho_itr rows, as the helper's fourth call recorded them (rounded).
ROUND_96_ROWS = {
    "X1SEX": {
        "Female": {"policy_value": 0.9719, "n": 5521, "n_positive": 4891, "ci_lower": 0.9550, "ci_upper": 0.9859},
        "Male": {"policy_value": 0.9483, "n": 5011, "n_positive": 4195, "ci_lower": 0.9293, "ci_upper": 0.9661},
    },
    "X1RACE": {
        "Amer. Indian/Alaska Native, non-Hispanic":
            {"policy_value": 0.9812, "n": 38, "n_positive": 30, "ci_lower": 0.9620, "ci_upper": 1.0},
        "Asian, non-Hispanic":
            {"policy_value": 0.9486, "n": 1291, "n_positive": 1164, "ci_lower": 0.9078, "ci_upper": 0.9810},
        "Black/African-American, non-Hispanic":
            {"policy_value": 0.9729, "n": 596, "n_positive": 539, "ci_lower": 0.9198, "ci_upper": 1.0},
        "Hispanic, no race specified":
            {"policy_value": 0.9068, "n": 155, "n_positive": 107, "ci_lower": 0.6719, "ci_upper": 1.0},
        "Hispanic, race specified":
            {"policy_value": 0.9669, "n": 1140, "n_positive": 955, "ci_lower": 0.9249, "ci_upper": 0.9978},
        "More than one race, non-Hispanic":
            {"policy_value": 0.9404, "n": 919, "n_positive": 771, "ci_lower": 0.8976, "ci_upper": 0.9772},
        "Native Hawaiian/Pacific Islander, non-Hispanic":
            {"policy_value": 0.9891, "n": 45, "n_positive": 39, "ci_lower": 0.9706, "ci_upper": 1.0},
        "White, non-Hispanic":
            {"policy_value": 0.9627, "n": 5687, "n_positive": 5005, "ci_lower": 0.9452, "ci_upper": 0.9785},
    },
}
ROUND_96_CUT = {
    "X1RACE": [
        "Amer. Indian/Alaska Native, non-Hispanic",
        "Black/African-American, non-Hispanic",
        "Hispanic, no race specified",
        "Native Hawaiian/Pacific Islander, non-Hispanic",
    ]
}
LEFT_OUT = (
    "The policy values were computed on 10{,}535 students; 664 of them are in no row of "
    "Student's race/ethnicity and 3 are in no row of Student's sex."
)
FOUR_CUT = "For 4 rows, an interval end that fell outside the range from 0 to 1 is printed at that limit."


def _round_96(**call_changes) -> dict:
    changes = {
        "n": 10535,
        "subgroup_value_parity": copy.deepcopy(ROUND_96_ROWS),
        "subgroup_levels_interval_truncated": copy.deepcopy(ROUND_96_CUT),
    }
    changes.update(call_changes)
    results = results_with({})
    adopt(results, helper_record(a_call(**changes)))
    return results


def _notes(results: dict) -> list[str]:
    table = tables._build_subgroup_values(results, {}, LABELS, "itr")
    assert table is not None
    return table["notes"]


def test_round_96s_table_says_who_is_in_no_row_and_how_many_ends_were_cut():
    results = _round_96()
    m7 = results["estimates"]["M7"]
    assert m7["n"] == 10535 and m7[CUT] == ROUND_96_CUT
    notes = _notes(results)
    assert notes[:2] == [
        "Policy values are subgroup-specific estimated probabilities of the favourable outcome under the learned rule.",
        "The interval is the recorded 95% confidence interval.",
    ]
    assert notes[2:] == [LEFT_OUT, FOUR_CUT]


def test_the_two_counts_are_the_helpers_own():
    """664 and 3 are what the helper's record gives as students without a single level."""
    assert 10535 - sum(row["n"] for row in ROUND_96_ROWS["X1RACE"].values()) == 664
    assert 10535 - sum(row["n"] for row in ROUND_96_ROWS["X1SEX"].values()) == 3
    cut_rows = [level for level, row in ROUND_96_ROWS["X1RACE"].items() if row["ci_upper"] == 1.0]
    assert sorted(cut_rows) == ROUND_96_CUT["X1RACE"]


def test_rows_that_hold_every_student_and_no_cut_end_add_nothing():
    """Round 96's x1mtheff_itr in shape: the sex rows add up, nothing was cut."""
    results = results_with({})
    adopt(results)                                         # HELPER_ROWS: 60 + 40 of n = 100
    m7 = results["estimates"]["M7"]
    assert CUT not in m7
    assert len(_notes(results)) == 2


def test_one_student_and_one_row_are_said_in_the_singular():
    rows = copy.deepcopy(HELPER_ROWS)
    rows["X1SEX"]["Male"]["n"] = 39
    rows["X1SEX"]["Male"]["ci_upper"] = 1.0
    results = results_with({})
    adopt(results, helper_record(a_call(
        subgroup_value_parity=rows, subgroup_levels_interval_truncated={"X1SEX": ["Male"]})))
    assert _notes(results)[2:] == [
        "The policy values were computed on 100 students; 1 of them is in no row of Student's sex.",
        "For one row, an interval end that fell outside the range from 0 to 1 is printed at that limit.",
    ]


def test_rows_of_the_analysis_code_get_neither_sentence():
    """Without the contract's source mark the rows' n and M7.n are not known to be one sample."""
    results = results_with(ROUND_96_ROWS, n=10535)
    results["estimates"]["M7"][CUT] = copy.deepcopy(ROUND_96_CUT)      # a mark nobody may trust
    assert "subgroup_value_parity_source" not in results["estimates"]["M7"]
    assert len(_notes(results)) == 2
    results["estimates"]["M7"]["subgroup_value_parity_source"] = "the analysis"
    assert len(_notes(results)) == 2


@pytest.mark.parametrize("total", [None, 0, -5, 10535.0, "10535", True])
def test_without_a_whole_number_of_students_nothing_is_subtracted(total):
    results = _round_96()
    results["estimates"]["M7"]["n"] = total
    assert _notes(results)[2:] == [FOUR_CUT]


def test_rows_that_add_up_to_more_than_the_sample_are_left_alone():
    results = _round_96()
    results["estimates"]["M7"]["n"] = 9000          # fewer than either attribute's rows hold
    assert _notes(results)[2:] == [FOUR_CUT]


def test_an_attribute_with_a_row_without_a_whole_number_n_is_left_out():
    results = _round_96()
    results["estimates"]["M7"]["subgroup_value_parity"]["X1SEX"]["Male"]["n"] = 5011.5
    assert _notes(results)[2] == (
        "The policy values were computed on 10{,}535 students; 664 of them are in no row of "
        "Student's race/ethnicity."
    )


def test_an_attribute_without_a_readable_label_is_not_counted():
    results = _round_96()
    table = tables._build_subgroup_values(results, {}, {"X1SEX": "Student's sex"}, "itr")
    assert table is not None
    notes = table["notes"]
    assert "The policy values were computed on 10{,}535 students; 3 of them are in no row of Student's sex." in notes
    assert not any("printed at that limit" in note for note in notes)      # the cut rows are not printed
    assert any("omitted because the registry has no readable label" in note for note in notes)


def test_the_cut_list_is_kept_to_rows_the_mapping_holds():
    recorded = {
        "X1RACE": ["Hispanic, no race specified", "A level without a row", 7, None],
        "X1SES": ["Q1"],
        "X1SEX": "Female",
        3: ["Male"],
    }
    results = _round_96(subgroup_levels_interval_truncated=recorded)
    assert results["estimates"]["M7"][CUT] == {"X1RACE": ["Hispanic, no race specified"]}
    assert _notes(results)[3] == (
        "For one row, an interval end that fell outside the range from 0 to 1 is printed at that limit."
    )


@pytest.mark.parametrize("recorded", [None, {}, [], "X1RACE", {"X1RACE": []}, {"X1RACE": None}])
def test_no_cut_interval_leaves_no_key_and_no_sentence(recorded):
    results = _round_96(subgroup_levels_interval_truncated=recorded)
    assert CUT not in results["estimates"]["M7"]
    assert _notes(results)[2:] == [LEFT_OUT]


def test_the_cut_list_goes_when_the_rows_go():
    """Withheld rows, a record that is gone, another fit: the list never outlives its rows."""
    results = _round_96()
    m7 = results["estimates"]["M7"]
    assert CUT in m7
    itr_contract.adopt_helper_subgroup_values(
        results, helper_record(a_call(n=10535, subgroup_value_parity={}, subgroup_note=None)))
    assert CUT not in m7 and m7["subgroup_value_parity"] == {}

    results = _round_96()
    m7 = results["estimates"]["M7"]
    itr_contract.adopt_helper_subgroup_values(results, None)
    assert CUT not in m7 and "subgroup_value_parity_source" not in m7

    results = _round_96()
    m7 = results["estimates"]["M7"]
    m7["policy_value"] = 0.5                                  # no call of the record matches now
    itr_contract.adopt_helper_subgroup_values(results, helper_record(a_call(n=10535)))
    assert CUT not in m7


def test_a_later_call_without_cut_ends_removes_the_list():
    results = _round_96()
    m7 = results["estimates"]["M7"]
    itr_contract.adopt_helper_subgroup_values(results, helper_record(a_call()))     # HELPER_ROWS, nothing cut
    assert CUT not in m7 and m7["subgroup_value_parity"] == HELPER_ROWS


def test_the_adoption_is_idempotent_with_the_list():
    results = _round_96()
    record = helper_record(a_call(
        n=10535, subgroup_value_parity=copy.deepcopy(ROUND_96_ROWS),
        subgroup_levels_interval_truncated=copy.deepcopy(ROUND_96_CUT)))
    once = copy.deepcopy(results)
    itr_contract.adopt_helper_subgroup_values(results, record)
    assert results == once


def test_the_list_holds_names_only_and_adds_no_number_to_the_key_list():
    from src.numbers import inventory

    with_cut = _round_96()
    without = _round_96(subgroup_levels_interval_truncated=None)
    keys_with = sorted(entry.key for entry in inventory(with_cut, {}))
    keys_without = sorted(entry.key for entry in inventory(without, {}))
    assert keys_with == keys_without
    for levels in with_cut["estimates"]["M7"][CUT].values():
        assert all(isinstance(level, str) for level in levels)


def test_no_interval_column_means_no_sentence_about_cut_ends():
    rows = copy.deepcopy(HELPER_ROWS)
    for row in rows["X1SEX"].values():
        row.pop("ci_lower"), row.pop("ci_upper")
    results = results_with({})
    adopt(results, helper_record(a_call(
        subgroup_value_parity=rows, subgroup_levels_interval_truncated={"X1SEX": ["Male"]})))
    notes = _notes(results)
    assert any("no interval column is printed" in note for note in notes)
    assert not any("printed at that limit" in note for note in notes)


def test_the_sentences_name_no_code_and_no_pipeline_part():
    for sentence in _notes(_round_96())[2:]:
        lowered = sentence.lower()
        for word in ("x1race", "x1sex", "helper", "record", "pipeline", "m7", "truncat"):
            assert word not in lowered


def test_the_sentence_does_not_use_the_name_another_table_gives_another_n():
    """Table 2 calls an n "the evaluation sample" and takes it from n_evaluated when the code records one."""
    results = _round_96()
    results["estimates"]["M7"]["n_evaluated"] = 3392
    policy = tables._build_policy_values(results, {"n_test": 3392}, {}, "itr")
    assert policy is not None and "Evaluation sample, n = 3{,}392." in " ".join(policy["notes"])
    sentence = _notes(results)[2]
    assert "evaluation sample" not in sentence.lower()
    assert sentence.startswith("The policy values were computed on 10{,}535 students; ")
