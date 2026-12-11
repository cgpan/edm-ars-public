"""The fix trial (2026-11-15): the flow record's outcome stage says what its
record knows.

When no outcome count is recorded the flow record puts the Data Engineer's
analytic n in the stage "outcome_observed" and the rest of the extract in its
"dropped". Its note read "the DataEngineer's analytic_n drops rows with a
missing outcome before any other selection; no finer outcome-drop key is
recorded". Dev round 102's x1mtheff_itr: dropped 9,578, of which 6,168 rows
have an empty outcome by the host's own count. The Writer is shown the record
many times, and the paper said "the remaining students are lost to Wave-4
unit non-response and are excluded before any other selection", against two
notes of the key table that said the opposite. The sizes below are that
run's. No number and no source changes.
"""
from __future__ import annotations

import copy
import json

import pytest

from src import fact_position as fp
from src import participant_flow as pf
from src.fact_sheet import code_sentences
from src.numbers import inventory

OUTCOME = "ever attended any postsecondary institution by the end of February 2016"
SOURCE = "data_report.analytic_n (defined on a non-missing outcome)"
OLD_WORDS = (
    "drops rows with a missing outcome",
    "before any other selection",
    "no finer outcome-drop key",
)
# Dev round 102, x1mtheff_itr.
REPORT = {
    "original_n": 23503,
    "analytic_n": 13925,
    "n_train": 11175,
    "n_test": 2750,
    "treatment_variable": "X1MTHEFF",
    "class_balance": {"class_0": 3124 / 13925, "class_1": 10801 / 13925},
}
RESULTS = {"analytic_n": 13925, "estimand": "ATT"}


def _flow(report: dict | None = None, results: dict | None = None, task: str = "causal_itr") -> dict:
    return pf.build_participant_flow(
        copy.deepcopy(REPORT if report is None else report),
        copy.deepcopy(RESULTS if results is None else results),
        task_type=task,
    )


def test_the_stage_says_what_its_record_knows() -> None:
    stage = _flow()["stages"]["outcome_observed"]
    assert stage == {
        "n": 13925,
        "applicable": True,
        "source": SOURCE,
        "dropped": 9578,
        "note": pf.ANALYTIC_N_STAGE_NOTE,
    }
    assert stage["note"] == (
        "this stage holds the DataEngineer's analytic_n, which is what data preparation "
        "kept; any row it left out lacks the outcome or was left out for another reason, "
        "and this stage's record does not separate the reasons"
    )


def test_the_old_words_are_nowhere_in_the_record() -> None:
    text = json.dumps(_flow())
    for words in OLD_WORDS:
        assert words not in text, words
    # Nor does the note give the order of the exclusions or a reason as a fact,
    # or speak for the run's other keys.
    note = " " + pf.ANALYTIC_N_STAGE_NOTE.lower() + " "
    for words in (" before ", " first ", " then ", " only ", " all of ", " every ", " no key "):
        assert words not in note, words


@pytest.mark.parametrize("task", ["causal_itr", "causal", "causal_soo", "causal_did", "prediction"])
def test_every_task_with_an_outcome_gets_the_same_note(task: str) -> None:
    report = copy.deepcopy(REPORT)
    if task == "prediction":
        report.pop("treatment_variable")
    stage = _flow(report, {"analytic_n": 13925}, task)["stages"]["outcome_observed"]
    assert stage["note"] == pf.ANALYTIC_N_STAGE_NOTE
    assert stage["source"] == SOURCE and stage["n"] == 13925 and stage["dropped"] == 9578


def test_without_the_extracts_size_the_note_is_the_same_and_no_count_is_made() -> None:
    report = copy.deepcopy(REPORT)
    report.pop("original_n")
    stage = _flow(report)["stages"]["outcome_observed"]
    assert "dropped" not in stage
    assert stage["note"] == pf.ANALYTIC_N_STAGE_NOTE


def test_the_numbers_and_keys_of_the_flow_are_what_they_were() -> None:
    flow = _flow()
    assert flow["keys"]["participant_flow.outcome_observed.n"] == 13925
    assert flow["keys"]["participant_flow.outcome_observed.dropped"] == 9578
    assert flow["keys"]["participant_flow.extract.n"] == 23503
    assert flow["stages"]["extract"]["n"] == 23503


def test_a_recorded_outcome_count_has_no_such_note() -> None:
    report = copy.deepcopy(REPORT)
    report["outcome_observed_n"] = 17335
    stage = _flow(report)["stages"]["outcome_observed"]
    assert stage["n"] == 17335 and stage["source"] == "data_report.outcome_observed_n"
    assert "note" not in stage


def test_the_other_branches_keep_their_notes() -> None:
    measurement = pf.build_participant_flow({"analytic_n": 500}, {}, task_type="psychometrics")
    assert measurement["stages"]["outcome_observed"]["note"] == "no outcome variable in a measurement study"
    report = copy.deepcopy(REPORT)
    report["missingness_summary"] = {"X1SES": {"pct_missing": 8.0, "imputation_method": "complete-case"}}
    stage = _flow(report)["stages"]["outcome_observed"]
    assert stage["n"] is None and stage["source"] == "not recorded (complete-case restriction)"
    assert stage["note"].startswith("the analytic sample is a complete-case restriction")
    # A variable that was imputed is no complete-case restriction: this note.
    report["missingness_summary"] = {"X1SES": {"pct_missing": 8.0, "imputation_method": "median"}}
    assert _flow(report)["stages"]["outcome_observed"]["note"] == pf.ANALYTIC_N_STAGE_NOTE


def test_the_key_tables_two_notes_still_read_the_stage_and_agree_with_it() -> None:
    results = copy.deepcopy(RESULTS)
    results["participant_flow"] = _flow()
    entries = inventory(copy.deepcopy(results), copy.deepcopy(REPORT))
    notes = fp.position_notes(entries, results, copy.deepcopy(REPORT))
    kept = notes["results.participant_flow.stages.outcome_observed.n"]
    left_out = notes["results.participant_flow.stages.outcome_observed.dropped"]
    assert kept.startswith("what data preparation kept")
    assert "for a missing outcome or for another reason" in left_out
    # The record's own note and the key table's now use the same words.
    assert "what data preparation kept" in pf.ANALYTIC_N_STAGE_NOTE
    assert "for another reason" in pf.ANALYTIC_N_STAGE_NOTE
    assert pf.ANALYTIC_N_STAGE_NOTE.endswith("this stage's record does not separate the reasons")
    assert left_out.endswith("this stage's record does not separate the reasons")


def test_the_note_stays_true_beside_keys_that_do_separate_the_reasons() -> None:
    """The review's case: round 102's reports hold counts the stage's record
    lacks (the outcome's empty rows, rows dropped for a missing treatment). The
    note speaks of this stage's record only, and it is true with no row left
    out as well."""
    report = copy.deepcopy(REPORT)
    report["n_after_outcome_drop"] = 17335
    report["treatment_missing_dropped"] = 3410
    assert _flow(report)["stages"]["outcome_observed"]["note"] == pf.ANALYTIC_N_STAGE_NOTE
    report = copy.deepcopy(REPORT)
    report["original_n"] = 13925
    stage = _flow(report)["stages"]["outcome_observed"]
    assert stage["dropped"] == 0 and stage["note"] == pf.ANALYTIC_N_STAGE_NOTE
    assert "any row it left out" in stage["note"]


def test_the_fixed_sentence_is_what_it_was() -> None:
    results = copy.deepcopy(RESULTS)
    results["participant_flow"] = _flow()
    entries = inventory(copy.deepcopy(results), copy.deepcopy(REPORT))
    sentence = code_sentences(results, copy.deepcopy(REPORT), entries, OUTCOME)["sample_flow"]
    assert "remained after data preparation, which excludes students with a missing outcome" in sentence
    assert "had an observed outcome" not in sentence
