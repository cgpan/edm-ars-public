"""The fix trial (2026-11-11): rows the policy-value evaluation did not form.

In dev round 95's ho_itr_apmath_college run the recorded M7 was the helper's
own call, and that call had formed no subgroup row. The contract then left
the analysis code's own mapping in place, and the paper's Table 3 printed its
ten rows as "estimated probabilities of the favourable outcome under the
learned rule": subgroup means of effect scores, .07 to .31, beside an overall
policy value of .96. The falsifier flagged the table; the paper itself said
the rows were not policy values.

When the recorded M7 is a helper call and the call formed no usable row, the
analysis code's rows are now withheld: kept for audit, out of the mapping the
table reads. The mapping is then empty, the structure check reports it, and
the required table is missing, as whenever no row was recorded.

These tests pin the withholding, that it stays when the record is gone later,
that a later adoption keeps the audit copy, which of several calls of one fit
is the evaluation's, what the record then says, and the table.
"""
from __future__ import annotations

import copy
import json

import pytest

from src import analysis_helpers, itr_contract, tables
from src.results_view import is_superseded_key
from tests.test_phase1j_trial_itr_subgroups import (
    HELPER_ROWS, HELPER_VALUES, IMPROVISED, a_call, adopt, call, helper_record, results_with, run_folder, small,
)

WITHHELD = itr_contract.HELPER_WITHHELD_KEY
#: Round 95's ho_itr rows, as its analysis code recorded them (two of the ten).
ROUND_95_ROWS = {
    "X1SEX": {
        "Male": {"policy_value": 0.13991050121242712, "n": 4989, "n_positive": 4181,
                 "ci_lower": 0.11644701362221953, "ci_upper": 0.15763347312400924},
        "Female": {"policy_value": 0.10031095457022439, "n": 5486, "n_positive": 4865,
                   "ci_lower": 0.0800769605804575, "ci_upper": 0.12009977336076681},
    }
}
NO_ROWS = a_call(subgroup_value_parity={}, subgroup_note=None)
LABELS = {"X1SEX": "Student's sex", "X1RACE": "Student's race/ethnicity"}


def test_the_code_s_rows_are_withheld_when_the_call_formed_none():
    results = results_with(ROUND_95_ROWS)
    assert tables._build_subgroup_values(results, {}, LABELS, "itr") is not None   # what round 95 printed
    m7 = adopt(results, helper_record(NO_ROWS))
    assert m7["subgroup_value_parity"] == {}
    assert m7["subgroup_value_parity_analyst"] == ROUND_95_ROWS
    assert m7[WITHHELD] == itr_contract.HELPER_WITHHELD_REASON
    assert "subgroup_value_parity_source" not in m7
    assert tables._build_subgroup_values(results, {}, LABELS, "itr") is None
    assert is_superseded_key("subgroup_value_parity_analyst")


def test_the_reason_is_plain_words():
    reason = itr_contract.HELPER_WITHHELD_REASON
    assert "_" not in reason and "." not in reason and "/" not in reason
    assert reason == reason.lower()


def test_the_contract_then_reports_the_missing_rows(tmp_path):
    (tmp_path / itr_contract.HELPER_RECORD_FILE).write_text(json.dumps(helper_record(NO_ROWS)), encoding="utf-8")
    results = results_with(ROUND_95_ROWS)
    itr_contract.ensure_itr_contract(results, {}, output_dir=str(tmp_path))
    m7 = results["estimates"]["M7"]
    assert m7["subgroup_value_parity"] == {}
    assert m7["subgroup_value_parity_problems"] == [itr_contract.HELPER_WITHHELD_PROBLEM]
    assert "the analysis recorded no subgroup values" not in " ".join(m7["subgroup_value_parity_problems"])
    assert not itr_contract.subgroup_value_parity_usable(m7["subgroup_value_parity"])
    assert m7[WITHHELD] == itr_contract.HELPER_WITHHELD_REASON
    plain = results_with({})
    itr_contract.ensure_itr_contract(plain, {}, output_dir=str(tmp_path))
    assert plain["estimates"]["M7"]["subgroup_value_parity_problems"] == itr_contract.subgroup_value_parity_problems({})


def test_withholding_twice_changes_nothing_more(tmp_path):
    (tmp_path / itr_contract.HELPER_RECORD_FILE).write_text(json.dumps(helper_record(NO_ROWS)), encoding="utf-8")
    results = results_with(ROUND_95_ROWS)
    itr_contract.ensure_itr_contract(results, {}, output_dir=str(tmp_path))
    once = copy.deepcopy(results)
    itr_contract.ensure_itr_contract(results, {}, output_dir=str(tmp_path))
    itr_contract.adopt_helper_subgroup_values(results, helper_record(NO_ROWS))
    assert results == once
    assert results["estimates"]["M7"]["subgroup_value_parity_analyst"] == ROUND_95_ROWS


@pytest.mark.parametrize("gone", [None, {}, {"schema": "other"}, "absent"])
def test_a_record_that_is_gone_later_does_not_put_the_rows_back(gone):
    """The fresh review: with the record absent on a later pass the round-95 table printed again."""
    results = results_with(ROUND_95_ROWS)
    adopt(results, helper_record(NO_ROWS))
    withheld = copy.deepcopy(results)
    other = helper_record(a_call(values=dict(HELPER_VALUES, policy_value=0.5))) if gone == "absent" else gone
    itr_contract.adopt_helper_subgroup_values(results, other)
    assert results == withheld
    assert results["estimates"]["M7"]["subgroup_value_parity"] == {}
    assert results["estimates"]["M7"]["subgroup_value_parity_analyst"] == ROUND_95_ROWS
    assert tables._build_subgroup_values(results, {}, LABELS, "itr") is None


def test_a_fresh_result_without_the_mark_is_judged_afresh():
    """A new analysis cycle writes the result anew: no mark, so the record alone decides."""
    results = results_with(ROUND_95_ROWS)
    adopt(results, helper_record(NO_ROWS))
    fresh = results_with(ROUND_95_ROWS)
    before = copy.deepcopy(fresh)
    itr_contract.adopt_helper_subgroup_values(fresh, None)
    assert fresh == before


# --------------------------------------------------------------------------
# several calls of one fit
# --------------------------------------------------------------------------
def test_a_second_call_of_the_fit_without_rows_does_not_withhold_the_helpers_rows():
    """The fresh review: the same fit run again on a frame without the group columns won the tie."""
    record = helper_record(a_call(), NO_ROWS)                 # rows first, then the same values with none
    m7 = adopt(results_with(copy.deepcopy(HELPER_ROWS)), record)
    assert m7["subgroup_value_parity"] == HELPER_ROWS
    assert m7["subgroup_value_parity_source"] == itr_contract.HELPER_SUBGROUP_SOURCE and WITHHELD not in m7
    m7 = adopt(results_with(ROUND_95_ROWS), helper_record(NO_ROWS, a_call(n_boot=2), NO_ROWS))
    assert m7["subgroup_value_parity"] == HELPER_ROWS         # fewer draws, but the only call with rows
    assert m7["subgroup_value_parity_analyst"] == ROUND_95_ROWS


def test_the_real_helper_called_twice_the_second_time_without_the_group_columns(tmp_path, monkeypatch):
    folder = run_folder(tmp_path, monkeypatch)
    df = small()
    first = call(df, n_boot=5)
    bare = df.rename(columns={name: "c" + str(i) for i, name in enumerate(
        ["X1SEX_Female", "X1SEX_Male", "X1RACE_A", "X1RACE_B", "X1RACE_C"])})
    second = analysis_helpers.itr_crossfit_policy_value(
        bare, "T", "Y", ["x1", "x2", "c1", "c3", "c4"], ["x1", "x2"], groups=bare["_school_id"].to_numpy(), n_boot=5)
    assert dict(second) == dict(first) and second["subgroup_value_parity"] == {}
    m7 = {key: second[key] for key in second}
    m7["subgroup_value_parity"] = first["subgroup_value_parity"]
    results = {"estimates": {"M7": m7}}
    itr_contract.ensure_itr_contract(results, {}, output_dir=str(folder))
    assert m7["subgroup_value_parity"] == first["subgroup_value_parity"]
    assert m7["subgroup_value_parity_source"] == itr_contract.HELPER_SUBGROUP_SOURCE and WITHHELD not in m7


def test_after_an_adoption_a_record_with_only_a_rowless_call_keeps_the_codes_audit_copy():
    results = results_with(IMPROVISED, subgroup_value_parity_note="the code's own note")
    m7 = adopt(results, helper_record(a_call(subgroup_note="the helper's note")))
    assert m7["subgroup_value_parity"] == HELPER_ROWS and m7["subgroup_value_parity_note"] == "the helper's note"
    m7 = adopt(results, helper_record(NO_ROWS))
    assert m7["subgroup_value_parity"] == {}
    assert m7["subgroup_value_parity_analyst"] == IMPROVISED            # not the helper's earlier rows
    assert m7["subgroup_value_parity_note"] == "the code's own note"    # not the earlier call's note
    assert "subgroup_value_parity_note_analyst" not in m7 and "subgroup_value_parity_source" not in m7
    assert m7[WITHHELD] == itr_contract.HELPER_WITHHELD_REASON


def test_a_later_call_with_rows_is_adopted_and_the_audit_copy_stays():
    results = results_with(ROUND_95_ROWS)
    adopt(results, helper_record(NO_ROWS))
    m7 = adopt(results, helper_record(NO_ROWS, a_call()))
    assert m7["subgroup_value_parity"] == HELPER_ROWS
    assert m7["subgroup_value_parity_analyst"] == ROUND_95_ROWS
    assert m7["subgroup_value_parity_source"] == itr_contract.HELPER_SUBGROUP_SOURCE
    assert WITHHELD not in m7


def test_an_adoption_followed_by_a_call_without_rows_withholds_nothing_of_the_helper():
    """The mapping then holds the helper's earlier rows; they are no longer this record's call's."""
    results = results_with(IMPROVISED)
    m7 = adopt(results)                                   # the call has rows: adopted
    assert m7["subgroup_value_parity"] == HELPER_ROWS
    m7 = adopt(results, helper_record(NO_ROWS))            # the record now holds a call without rows
    assert m7["subgroup_value_parity"] == {}
    assert "subgroup_value_parity_source" not in m7
    assert m7[WITHHELD] == itr_contract.HELPER_WITHHELD_REASON


@pytest.mark.parametrize("empty", [{}, None])
def test_nothing_is_withheld_when_the_code_recorded_no_row(empty):
    results = results_with(empty)
    m7 = adopt(results, helper_record(NO_ROWS))
    assert m7["subgroup_value_parity"] == empty
    assert WITHHELD not in m7 and "subgroup_value_parity_analyst" not in m7
    assert "subgroup_value_parity_source" not in m7


def test_a_fit_the_helper_did_not_make_is_left_as_the_code_wrote_it():
    results = results_with(ROUND_95_ROWS, policy_value=0.9646152334563624)
    before = copy.deepcopy(results)
    adopt(results, helper_record(NO_ROWS))
    assert results == before


def test_the_real_helper_without_a_group_and_the_real_contract(tmp_path, monkeypatch):
    """A run folder whose records name no group: the call has no row, the code's rows are withheld."""
    folder = run_folder(tmp_path, monkeypatch, header=None)
    out = call(small(), n_boot=5)
    assert out["subgroup_value_parity"] == {}
    m7 = {key: out[key] for key in out}
    m7["subgroup_value_parity"] = copy.deepcopy(ROUND_95_ROWS)
    results = {"estimates": {"M7": m7}}
    itr_contract.ensure_itr_contract(results, {}, output_dir=str(folder))
    assert m7["subgroup_value_parity"] == {}
    assert m7["subgroup_value_parity_analyst"] == ROUND_95_ROWS
    assert m7[WITHHELD] == itr_contract.HELPER_WITHHELD_REASON
    assert m7["subgroup_value_parity_problems"]
    assert tables._build_subgroup_values(results, {}, LABELS, "itr") is None


def test_the_real_helper_with_a_group_and_the_rows_it_handed_over(tmp_path, monkeypatch):
    """The analysis code records result["subgroup_value_parity"]: the adoption finds nothing to change."""
    folder = run_folder(tmp_path, monkeypatch)
    out = call(small(), n_boot=5)
    m7 = {key: out[key] for key in out}
    m7["subgroup_value_parity"] = out["subgroup_value_parity"]
    results = {"estimates": {"M7": m7}}
    itr_contract.ensure_itr_contract(results, {}, output_dir=str(folder))
    assert m7["subgroup_value_parity"] == out["subgroup_value_parity"]
    assert m7["subgroup_value_parity_source"] == itr_contract.HELPER_SUBGROUP_SOURCE
    assert m7["subgroup_value_parity_analyst"] is None and WITHHELD not in m7
    assert "subgroup_value_parity_problems" not in m7
    assert analysis_helpers.ITR_SUBGROUP_ROWS_KEY == "subgroup_value_parity"
