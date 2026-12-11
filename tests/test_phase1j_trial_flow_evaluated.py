"""The fix trial (2026-11-13, after run 10): the evaluated stage of a
treatment-rule run holds the policy-value evaluation's own number of rows.

Dev round 99, ho_itr_apmath_college: the analysis code gave the policy-value
evaluation all 17,335 rows (estimates.M7.n, which the rule contract writes
from the evaluation's own record of its call) and the regression comparator
the 10,096 rows left after trimming. The flow record's evaluated stage said
10,096, "the sample the policy tree and the cross-fitted policy value were
computed on". The numbers below are that run's.

Only an n the contract took from the evaluation's own record is read: the
contract leaves a mark when it matched a call, and without the mark the n is
whatever the analysis code wrote.
"""
from __future__ import annotations

import copy

import pytest

from src import itr_contract as ic
from src import participant_flow as pf

REPORT = {
    "original_n": 23503,
    "analytic_n": 17335,
    "n_train": 13938,
    "n_test": 3397,
    "split_info": {"split_method": "StratifiedGroupKFold", "group_aware": True},
    "treatment_variable": "X3TCREDAPMTH",
}
RESULTS = {
    "analytic_n": 17335,
    "estimand": "ATE",
    "positivity_diagnostics": {
        "n_trimmed": 7239,
        "n_after_trim": 10096,
        "trim_thresholds": [0.05, 0.95],
        "decision": "pass",
    },
    "estimates": {
        "M1": {"n": 10096, "n_treated": 2651, "n_control": 7445},
        "M6": {"status": "degenerate", "share_treated_by_rule": None, "n_treated_by_rule": None},
        # The mark the rule contract leaves when the record is one of the
        # evaluation's own calls (src.itr_contract.adopt_helper_subgroup_values).
        "M7": {
            "policy_value": 0.8977461468281166, "n_folds": 5, "n": 17335,
            "subgroup_value_parity_source": ic.HELPER_SUBGROUP_SOURCE,
        },
    },
}
SPEC = {"task_type": "causal_itr"}


def _flow(results: dict) -> dict:
    return pf.build_participant_flow(copy.deepcopy(REPORT), results, spec=SPEC)


def _with_m7_n(value) -> dict:
    results = copy.deepcopy(RESULTS)
    if value is _ABSENT:
        results["estimates"]["M7"].pop("n")
    else:
        results["estimates"]["M7"]["n"] = value
    return results


_ABSENT = object()


def test_the_evaluated_stage_holds_the_policy_values_own_rows_when_they_are_not_the_trimmed_sample() -> None:
    flow = _flow(copy.deepcopy(RESULTS))
    stages = flow["stages"]
    assert stages["trimmed"]["n"] == 10096
    evaluated = stages["evaluated"]
    assert evaluated["n"] == 17335
    assert evaluated["kind"] == pf.POLICY_VALUE_ROWS_KIND
    assert evaluated["source"] == pf.POLICY_VALUE_ROWS_SOURCE
    assert evaluated["headline_denominator"] == 17335
    assert evaluated["headline_denominator_source"] == pf.POLICY_VALUE_ROWS_SOURCE
    assert flow["sources"]["evaluated"] == pf.POLICY_VALUE_ROWS_SOURCE


def test_the_stage_no_longer_says_the_policy_value_was_computed_on_the_trimmed_sample() -> None:
    evaluated = _flow(copy.deepcopy(RESULTS))["stages"]["evaluated"]
    assert "were computed on" not in evaluated["source"]
    assert "not the positivity-trimmed analysis sample" in evaluated["source"]
    assert "results.estimates.M7.n" in evaluated["source"]
    assert "evaluation's own record of its call" in evaluated["source"]


def test_an_n_the_analysis_code_wrote_on_its_own_is_not_taken() -> None:
    # No mark: the contract matched no call of the evaluation, so the n is an
    # agent's number (round 1's x1mtheff_itr, which has no record of a call).
    results = copy.deepcopy(RESULTS)
    results["estimates"]["M7"].pop("subgroup_value_parity_source")
    evaluated = _flow(results)["stages"]["evaluated"]
    assert evaluated == _flow(_with_m7_n(_ABSENT))["stages"]["evaluated"]
    assert evaluated["n"] == 10096 and evaluated["kind"] == "overlap_rule_sample"
    # Another text under the mark's key is not the mark.
    results["estimates"]["M7"]["subgroup_value_parity_source"] = "the analysis code"
    assert _flow(results)["stages"]["evaluated"]["n"] == 10096


def test_the_withheld_mark_alone_confirms_nothing() -> None:
    # The contract keeps that mark after its call is gone (a withheld mapping
    # stays withheld), so it does not say the record is a call's now.
    results = copy.deepcopy(RESULTS)
    results["estimates"]["M7"].pop("subgroup_value_parity_source")
    results["estimates"]["M7"][ic.HELPER_WITHHELD_KEY] = ic.HELPER_WITHHELD_REASON
    assert ic.helper_rows_confirmed(results) is False
    assert _flow(results)["stages"]["evaluated"]["n"] == 10096


def test_the_contract_removes_the_mark_when_no_call_matches() -> None:
    # The mark the stage reads goes with the call: values that are no call's
    # any more lose it, and the stage is the trimmed sample's again.
    call = {
        "values": {"policy_value": 0.8977461468281166, "value_treat_all": 0.8991274247852893,
                   "value_treat_none": 0.7410930312785464},
        "n": 17335, "n_boot": 200,
        "subgroup_value_parity": {"X1SEX": {"Male": {"policy_value": 0.89, "n": 8700}}},
    }
    record = {"schema": ic.HELPER_RECORD_SCHEMA, "calls": [call]}
    results = copy.deepcopy(RESULTS)
    results["estimates"]["M7"] = {
        "policy_value": 0.8977461468281166, "value_treat_all": 0.8991274247852893,
        "value_treat_none": 0.7410930312785464, "n_folds": 5, "n": 10096,
    }
    results = ic.adopt_helper_subgroup_values(results, record)
    assert results["estimates"]["M7"]["n"] == 17335
    assert ic.helper_rows_confirmed(results) is True
    assert _flow(results)["stages"]["evaluated"]["n"] == 17335
    results["estimates"]["M7"]["policy_value"] = 0.9   # edited after the call
    results = ic.adopt_helper_subgroup_values(results, record)
    assert ic.helper_rows_confirmed(results) is False
    assert _flow(results)["stages"]["evaluated"]["n"] == 10096


@pytest.mark.parametrize("results", [None, {}, {"estimates": None}, {"estimates": {"M7": "x"}}, {"estimates": {"M7": {"n": 5}}}])
def test_nothing_is_confirmed_without_a_mark(results) -> None:
    assert ic.helper_rows_confirmed(results) is False


def test_the_evidence_names_both_counts() -> None:
    evidence = _flow(copy.deepcopy(RESULTS))["stages"]["evaluated"]["evidence"]
    assert (
        "the policy-value evaluation's own record gives 17335 rows (results.estimates.M7.n); "
        "the trimmed analysis sample has 10096"
    ) in evidence
    # What the stage said before about the split is still said, of the trimmed sample.
    assert any("split total 17335 != trimmed analysis sample 10096" in line for line in evidence)


def test_the_flat_keys_carry_the_evaluations_own_count_and_keep_the_trimmed_one() -> None:
    keys = _flow(copy.deepcopy(RESULTS))["keys"]
    assert keys["participant_flow.evaluated.n"] == 17335
    assert keys["participant_flow.evaluated.headline_denominator"] == 17335
    assert keys["participant_flow.trimmed.n"] == 10096


def test_a_count_that_is_the_trimmed_sample_leaves_the_stage_as_it_was() -> None:
    same = _flow(_with_m7_n(10096))["stages"]["evaluated"]
    none = _flow(_with_m7_n(_ABSENT))["stages"]["evaluated"]
    assert same == none
    assert same["n"] == 10096
    assert same["kind"] == "overlap_rule_sample"
    assert same["source"] == (
        "the positivity-trimmed analysis sample (the sample the policy tree "
        "and the cross-fitted policy value were computed on)"
    )
    assert not any("policy-value evaluation's own record" in line for line in same["evidence"])


@pytest.mark.parametrize("value", [None, True, False, 0, -5, 17335.5, "17335", float("nan"), [17335]])
def test_what_is_not_a_count_of_rows_is_not_taken(value) -> None:
    taken = _flow(_with_m7_n(value))["stages"]["evaluated"]
    assert taken["n"] == 10096
    assert taken["kind"] == "overlap_rule_sample"


def test_a_whole_number_written_as_a_float_is_a_count() -> None:
    assert _flow(_with_m7_n(17335.0))["stages"]["evaluated"]["n"] == 17335


def test_a_smaller_count_is_taken_too() -> None:
    # An evaluation on the held-out split alone is as much another sample.
    evaluated = _flow(_with_m7_n(3397))["stages"]["evaluated"]
    assert evaluated["n"] == 3397
    assert evaluated["kind"] == pf.POLICY_VALUE_ROWS_KIND


def test_a_run_without_trimming_compares_with_the_stage_before() -> None:
    results = copy.deepcopy(RESULTS)
    results.pop("positivity_diagnostics")
    results["estimates"]["M7"]["n"] = 17335
    flow = pf.build_participant_flow(copy.deepcopy(REPORT), results, spec=SPEC)
    evaluated = flow["stages"]["evaluated"]
    # No trimming recorded: the parent sample is the 17,335 and the count agrees.
    assert evaluated["n"] == 17335
    assert evaluated["kind"] == "overlap_rule_sample"
    results["estimates"]["M7"]["n"] = 13925
    evaluated = pf.build_participant_flow(copy.deepcopy(REPORT), results, spec=SPEC)["stages"]["evaluated"]
    assert evaluated["n"] == 13925
    assert evaluated["kind"] == pf.POLICY_VALUE_ROWS_KIND


def test_other_task_types_do_not_read_the_key() -> None:
    for task in ("causal_soo", "prediction", "psychometrics"):
        with_n = pf.build_participant_flow(copy.deepcopy(REPORT), copy.deepcopy(RESULTS), spec={"task_type": task})
        without = pf.build_participant_flow(copy.deepcopy(REPORT), _with_m7_n(_ABSENT), spec={"task_type": task})
        assert with_n["stages"]["evaluated"] == without["stages"]["evaluated"], task


def test_the_share_check_reads_the_new_denominator() -> None:
    # The shape of round 1's x1mtheff_itr (16,764 of a share .9670608595327372
    # is 17,335; the trimmed sample was 16,638), here with a matched call.
    results = copy.deepcopy(RESULTS)
    results["positivity_diagnostics"] = {"n_trimmed": 697, "n_after_trim": 16638}
    results["estimates"]["M6"] = {
        "status": "ok", "n_treated_by_rule": 16764, "share_treated_by_rule": 0.9670608595327372,
    }
    evaluated = _flow(results)["stages"]["evaluated"]
    assert evaluated["n"] == 17335
    assert evaluated["denominators"][0]["denominator"] == 17335
    assert evaluated["denominators"][0]["matches"] is True
    results["estimates"]["M7"].pop("n")
    before = _flow(results)["stages"]["evaluated"]
    assert before["n"] == 16638
    assert before["denominators"][0]["matches"] is False


def test_the_rule_figures_n_is_the_trimmed_sample_as_before() -> None:
    # The rebuilt policy-tree figure reads this stage when the rule records no
    # n of its own. The evaluation's rows are not the rule's: its n stays the
    # trimmed analysis sample's, as before this change.
    from src.figure_contract import _flow_evaluated_n

    results = copy.deepcopy(RESULTS)
    results["participant_flow"] = _flow(copy.deepcopy(RESULTS))
    assert results["participant_flow"]["stages"]["evaluated"]["n"] == 17335
    assert _flow_evaluated_n(results, "M6") == 10096
    # The evaluation's own figure takes its own n and does not read the stage.
    assert _flow_evaluated_n(results, "M7") is None
    # Without trimming on record the stage before it is what the stage held.
    untrimmed = copy.deepcopy(RESULTS)
    untrimmed.pop("positivity_diagnostics")
    untrimmed["estimates"]["M7"]["n"] = 13925
    untrimmed["participant_flow"] = pf.build_participant_flow(copy.deepcopy(REPORT), untrimmed, spec=SPEC)
    assert untrimmed["participant_flow"]["stages"]["evaluated"]["kind"] == pf.POLICY_VALUE_ROWS_KIND
    assert _flow_evaluated_n(untrimmed, "M6") == 17335
    # And a run whose evaluation ran on the trimmed sample reads the stage as before.
    same = _with_m7_n(10096)
    same["participant_flow"] = _flow(_with_m7_n(10096))
    assert _flow_evaluated_n(same, "M6") == 10096


def test_the_flow_checks_see_the_count_that_exceeds_the_trimmed_sample() -> None:
    codes = {finding["code"] for finding in pf.check_flow(_flow(copy.deepcopy(RESULTS)))}
    assert "FLOW_EVALUATED_EXCEEDS_PARENT" in codes
    codes = {finding["code"] for finding in pf.check_flow(_flow(_with_m7_n(10096)))}
    assert "FLOW_EVALUATED_EXCEEDS_PARENT" not in codes
