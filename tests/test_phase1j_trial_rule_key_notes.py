"""The fix trial (2026-11-13, after run 10): keys of a treatment-rule run say
what they are in the Writer's key table.

1. The learned rule's share, count and policy value (estimates.M6). Round 97
   printed "16,768 of 16,768 students", round 98 "13,473 of .97 students";
   rounds 95 and 99 printed the policy value as the treated share.
2. A value gain and the ends of its interval, in percentage points.
   x1mtheff_itr's interval ended at .0005 and three of its papers called that
   "half a percentage point".
3. The rows of the policy-value evaluation where they are not the trimmed
   analysis sample (round 99: 17,335 and 10,096).

No number, key, check or record changes. The records below are round 98's
x1mtheff_itr and round 99's ho_itr_apmath_college (short fields only).
"""
from __future__ import annotations

import copy

import pytest

from src import fact_position as fp
from src import itr_contract as ic
from src import participant_flow as pf
from src.numbers import inventory, verified_numbers_block

MESSAGE = (
    "degenerate policy rule: share_treated=0.988; report 'no meaningful targeting rule' "
    "per the M6 skill instead of shipping a treat-all/none rule"
)
SPEC = {"task_type": "causal_itr"}

X1_REPORT = {
    "original_n": 23503,
    "analytic_n": 13925,
    "class_balance": {"1": 0.7756552962298026, "0": 0.2243447037701975},
    "treatment_variable": "X1MTHEFF",
}
X1_RESULTS = {
    "analytic_n": 13925,
    "estimand": "ATE",
    "estimates": {
        "M6": {
            "method_name": "M6 doubly-robust policy learning",
            "tree_depth": 2,
            "n_treated_by_rule": 13473,
            "share_treated_by_rule": 0.96754039497307,
            "policy_value": 0.7864395987678764,
            "value_gain_treat_all": -0.002529176943854128,
            "value_gain_treat_none": 0.026950301283961697,
            "status": "ok",
        },
        "M7": {
            "policy_value": 0.7864395987678764,
            "value_treat_all": 0.7889687757117305,
            "value_treat_none": 0.7594892974839147,
            "value_gain_vs_best_constant": -0.002529176943854128,
            "gain_ci_lower": -0.005566228885732871,
            "gain_ci_upper": 0.0004856597331910969,
            "n_folds": 5,
            "n": 13925,
        },
    },
}
HO_REPORT = {
    "original_n": 23503,
    "analytic_n": 17335,
    "n_train": 13938,
    "n_test": 3397,
    "class_balance": {"1": 0.753, "0": 0.247},
    "treatment_variable": "X3TCREDAPMTH",
}
HO_RESULTS = {
    "analytic_n": 17335,
    "estimand": "ATE",
    "positivity_diagnostics": {"n_trimmed": 7239, "n_after_trim": 10096, "trim_thresholds": [0.05, 0.95]},
    "estimates": {
        "M1": {"att": 0.06309156983555635, "n": 10096, "n_treated": 2651, "n_control": 7445},
        "M6": {
            "method_name": "M6 doubly-robust policy learning",
            "status": "degenerate",
            "tree_depth": None,
            "n_treated_by_rule": None,
            "share_treated_by_rule": None,
            "policy_value": 0.8977461468281166,
            "value_gain_treat_all": -0.0013812779571726885,
            "value_gain_treat_none": 0.15665311554957018,
            "notes": "Degenerate rule: " + MESSAGE + ".",
        },
        "M7": {
            "policy_value": 0.8977461468281166,
            "value_treat_all": 0.8991274247852893,
            "value_treat_none": 0.7410930312785464,
            "value_gain_vs_best_constant": -0.0013812779571726885,
            "gain_ci_lower": -0.00645633227045235,
            "gain_ci_upper": 0.0050415540137114315,
            "n_folds": 5,
            "n": 17335,
            # The rule contract's mark: this record is one of the evaluation's own calls.
            "subgroup_value_parity_source": ic.HELPER_SUBGROUP_SOURCE,
        },
    },
    "warnings": ["M6 policy tree degenerate: " + MESSAGE],
}


def _run(results: dict, report: dict, contract: bool = True, spec: dict | None = None):
    """The run as the Writer meets it: contract, flow record, inventory, notes."""
    results = copy.deepcopy(results)
    report = copy.deepcopy(report)
    if contract:
        results = ic.ensure_itr_contract(results, spec or SPEC)
    results["participant_flow"] = pf.build_participant_flow(report, results, spec=spec or SPEC)
    entries = inventory(results, report)
    return results, report, entries, fp.position_notes(entries, results, report)


def _x1():
    return _run(X1_RESULTS, X1_REPORT)


def _ho():
    return _run(HO_RESULTS, HO_REPORT)


M6 = "results.estimates.M6."
M7 = "results.estimates.M7."
STAGES = "results.participant_flow.stages."


def test_the_rules_share_says_it_is_a_share() -> None:
    _, _, _, notes = _x1()
    assert notes[M6 + "share_treated_by_rule"] == fp.RULE_SHARE_NOTE
    assert "not a count" in fp.RULE_SHARE_NOTE and "not a share within a subgroup" in fp.RULE_SHARE_NOTE


def test_the_rules_count_says_it_is_a_count_and_out_of_how_many() -> None:
    results, _, entries, notes = _x1()
    assert results["participant_flow"]["denominators"][0]["denominator"] == 13925
    note = notes[M6 + "n_treated_by_rule"]
    assert note.startswith(
        "the number of students the learned rule treats; a count, not a share, out of 13,925 "
        "students (this count divided by the recorded share)"
    )
    key = "results.participant_flow.denominators.0.denominator"
    if key in {entry.key for entry in entries}:
        assert note.endswith("(key " + key + ")")
    else:
        assert "(key " not in note


def test_the_rules_policy_value_says_it_is_not_the_share() -> None:
    for build in (_x1, _ho):
        _, _, _, notes = build()
        assert notes[M6 + "policy_value"] == fp.RULE_POLICY_VALUE_NOTE
    # The evaluation's policy value sits beside no share and takes no such note.
    _, _, _, notes = _ho()
    assert fp.RULE_POLICY_VALUE_NOTE not in notes.get(M7 + "policy_value", "")


def test_a_degenerate_rules_share_is_in_the_table_with_its_own_note() -> None:
    results, report, entries, notes = _ho()
    by_key = {entry.key: entry for entry in entries}
    assert M6 + "share_treated_by_rule" in by_key
    assert notes[M6 + "share_treated_by_rule"] == fp.RULE_SHARE_DEGENERATE_NOTE
    assert M6 + "n_treated_by_rule" not in by_key
    block = verified_numbers_block(entries, notes=notes)
    row = next(line for line in block.splitlines() if line.startswith("| " + M6 + "share_treated_by_rule |"))
    assert "refused the rule as degenerate" in row
    assert ".99" in row


def test_without_the_contract_the_degenerate_share_has_no_row() -> None:
    _, _, entries, notes = _run(HO_RESULTS, HO_REPORT, contract=False)
    assert M6 + "share_treated_by_rule" not in {entry.key for entry in entries}
    assert M6 + "share_treated_by_rule" not in notes


def test_a_share_that_is_not_one_takes_no_note() -> None:
    for wrong in (1.4, -0.2, "0.97"):
        results = copy.deepcopy(X1_RESULTS)
        results["estimates"]["M6"]["share_treated_by_rule"] = wrong
        _, _, _, notes = _run(results, X1_REPORT)
        assert fp.RULE_SHARE_NOTE not in notes.get(M6 + "share_treated_by_rule", "")


def test_a_count_without_the_flow_records_division_names_no_size() -> None:
    results = copy.deepcopy(X1_RESULTS)
    results["estimates"]["M6"]["share_treated_by_rule"] = None
    _, _, _, notes = _run(results, X1_REPORT)
    assert notes[M6 + "n_treated_by_rule"] == fp.RULE_COUNT_NOTE


@pytest.mark.parametrize("share", [0.968, 0.97, 0.9675, 0.96754])
def test_a_share_recorded_to_a_few_decimals_names_no_size(share: float) -> None:
    # 13,473 by .968 is 13,918 and by .97 is 13,890; the sample was 13,925.
    results = copy.deepcopy(X1_RESULTS)
    results["estimates"]["M6"]["share_treated_by_rule"] = share
    _, _, _, notes = _run(results, X1_REPORT)
    assert notes[M6 + "n_treated_by_rule"] == fp.RULE_COUNT_NOTE


def test_a_size_the_flow_record_did_not_find_in_its_own_stages_is_not_named() -> None:
    results, report, entries, _ = _x1()
    assert results["participant_flow"]["denominators"][0]["matches"] is True
    for found in (False, None):
        results["participant_flow"]["denominators"][0]["matches"] = found
        notes = fp.position_notes(entries, results, report)
        assert notes[M6 + "n_treated_by_rule"] == fp.RULE_COUNT_NOTE, found


def test_a_division_of_another_count_is_not_this_counts() -> None:
    results, report, entries, _ = _x1()
    results["participant_flow"]["denominators"][0]["numerator"] = 13000
    notes = fp.position_notes(entries, results, report)
    assert notes[M6 + "n_treated_by_rule"] == fp.RULE_COUNT_NOTE
    results["participant_flow"]["denominators"][0]["numerator"] = 13473
    results["participant_flow"]["denominators"][0]["numerator_key"] = "estimates.M7.n"
    notes = fp.position_notes(entries, results, report)
    assert notes[M6 + "n_treated_by_rule"] == fp.RULE_COUNT_NOTE


def test_a_gain_and_its_interval_are_given_in_percentage_points() -> None:
    _, _, _, notes = _x1()
    assert notes[M7 + "gain_ci_upper"] == fp.GAIN_SCALE_NOTE + "0.049"
    assert notes[M7 + "gain_ci_lower"] == fp.GAIN_SCALE_NOTE + "-0.56"
    assert notes[M7 + "value_gain_vs_best_constant"] == fp.GAIN_SCALE_NOTE + "-0.25"
    assert notes[M6 + "value_gain_treat_all"] == fp.GAIN_SCALE_NOTE + "-0.25"
    assert notes[M6 + "value_gain_treat_none"] == fp.GAIN_SCALE_NOTE + "2.7"
    _, _, _, notes = _ho()
    assert notes[M7 + "gain_ci_upper"] == fp.GAIN_SCALE_NOTE + "0.5"
    assert notes[M6 + "value_gain_treat_none"] == fp.GAIN_SCALE_NOTE + "16"


@pytest.mark.parametrize(
    "value, text",
    [(0.0004856597331910969, "0.049"), (0.0005, "0.05"), (0.005, "0.5"), (-0.0025, "-0.25"), (0.0, "0"),
     (-0.0, "0"), (1.0, "1e+02"), (0.00000012, "0.000012"), (0.1234, "12"), (-0.000004, "-0.0004")],
)
def test_percentage_points_are_two_significant_digits_in_plain_decimals(value: float, text: str) -> None:
    if text == "1e+02":
        text = "100"
    assert fp._percentage_points(value) == text
    assert "e" not in fp._percentage_points(value)


def test_no_scale_note_without_two_recorded_outcome_classes() -> None:
    for balance in (None, {}, {"1": 0.78}, {"mean": 0.4, "sd": 1.0}, "0.78"):
        report = copy.deepcopy(X1_REPORT)
        report["class_balance"] = balance
        _, _, _, notes = _run(X1_RESULTS, report)
        assert not any(fp.GAIN_SCALE_NOTE in note for note in notes.values()), balance
    report = copy.deepcopy(X1_REPORT)
    report["class_balance"] = {"class_1": 0.78, "class_0": 0.22}
    _, _, _, notes = _run(X1_RESULTS, report)
    assert notes[M7 + "gain_ci_upper"] == fp.GAIN_SCALE_NOTE + "0.049"


def test_no_scale_note_for_a_value_that_is_not_a_difference_of_probabilities() -> None:
    results = copy.deepcopy(X1_RESULTS)
    results["estimates"]["M7"]["gain_ci_upper"] = 1.7
    _, _, _, notes = _run(results, X1_REPORT)
    assert fp.GAIN_SCALE_NOTE not in notes.get(M7 + "gain_ci_upper", "")
    assert notes[M7 + "gain_ci_lower"].startswith(fp.GAIN_SCALE_NOTE)
    # The policy values themselves are probabilities, not differences.
    assert fp.GAIN_SCALE_NOTE not in notes.get(M7 + "policy_value", "")
    assert fp.GAIN_SCALE_NOTE not in notes.get(M7 + "value_treat_all", "")


def test_the_evaluations_rows_and_the_trimmed_sample_name_each_other() -> None:
    results, _, entries, notes = _ho()
    stages = results["participant_flow"]["stages"]
    assert stages["evaluated"]["n"] == 17335 and stages["trimmed"]["n"] == 10096
    keys = {entry.key for entry in entries}
    said = fp.EVALUATED_ROWS_NOTE + "10,096 students"
    for key in (STAGES + "evaluated.n", M7 + "n"):
        if key in keys:
            assert notes[key].startswith(said), key
            if STAGES + "trimmed.n" in keys:
                assert notes[key].endswith("(key " + STAGES + "trimmed.n)"), key
    assert STAGES + "trimmed.n" in keys
    assert notes[STAGES + "trimmed.n"].startswith(fp.TRIMMED_ROWS_NOTE + "17,335")
    # The comparator's own n is the trimmed sample's and takes no such note.
    assert fp.EVALUATED_ROWS_NOTE not in notes.get("results.estimates.M1.n", "")
    # The positivity record holds the trimmed count too (round 99's paper put
    # the policy value "on" it): it says the same as the trimmed stage.
    after_trim = "results.positivity_diagnostics.n_after_trim"
    assert after_trim in keys
    assert notes[after_trim].startswith(fp.TRIMMED_ROWS_NOTE + "17,335")
    assert notes[after_trim].endswith("(key " + STAGES + "evaluated.n)")
    # The flow record's flat list holds the same counts again; its rows say the same.
    flat = "results.participant_flow.keys.participant_flow."
    for key, text in ((flat + "evaluated.n", said), (flat + "evaluated.headline_denominator", said),
                      (flat + "trimmed.n", fp.TRIMMED_ROWS_NOTE + "17,335")):
        if key in keys:
            assert notes[key].startswith(text), key
    assert sum(1 for note in notes.values() if fp.EVALUATED_ROWS_NOTE in note) >= 2
    assert sum(1 for note in notes.values() if fp.TRIMMED_ROWS_NOTE in note) >= 1


def test_no_rows_note_when_the_evaluation_ran_on_the_trimmed_sample() -> None:
    results = copy.deepcopy(HO_RESULTS)
    results["estimates"]["M7"]["n"] = 10096
    _, _, _, notes = _run(results, HO_REPORT)
    assert not any(fp.EVALUATED_ROWS_NOTE in note or fp.TRIMMED_ROWS_NOTE in note for note in notes.values())
    # Nor when the n is the analysis code's own (no mark of a matched call).
    results = copy.deepcopy(HO_RESULTS)
    results["estimates"]["M7"].pop("subgroup_value_parity_source")
    _, _, _, notes = _run(results, HO_REPORT)
    assert not any(fp.EVALUATED_ROWS_NOTE in note or fp.TRIMMED_ROWS_NOTE in note for note in notes.values())
    # An n_after_trim that is not the trimmed stage's count takes no note.
    results = copy.deepcopy(HO_RESULTS)
    built, report, entries, _ = _run(results, HO_REPORT)
    built["positivity_diagnostics"]["n_after_trim"] = 9000
    notes = fp.position_notes(entries, built, report)
    assert fp.TRIMMED_ROWS_NOTE not in notes.get("results.positivity_diagnostics.n_after_trim", "")
    _, _, _, notes = _x1()
    assert not any(fp.EVALUATED_ROWS_NOTE in note or fp.TRIMMED_ROWS_NOTE in note for note in notes.values())


def test_another_task_type_takes_none_of_these_notes() -> None:
    new = (fp.RULE_POLICY_VALUE_NOTE, fp.RULE_SHARE_NOTE, fp.RULE_SHARE_DEGENERATE_NOTE, fp.RULE_COUNT_NOTE,
           fp.GAIN_SCALE_NOTE, fp.EVALUATED_ROWS_NOTE, fp.TRIMMED_ROWS_NOTE)
    for task in ("causal_soo", "prediction"):
        for results, report in ((X1_RESULTS, X1_REPORT), (HO_RESULTS, HO_REPORT)):
            _, _, _, notes = _run(results, report, spec={"task_type": task})
            assert not any(text in note for note in notes.values() for text in new), task
    # And a run whose results hold no flow record at all.
    results = ic.ensure_itr_contract(copy.deepcopy(X1_RESULTS), SPEC)
    entries = inventory(results, copy.deepcopy(X1_REPORT))
    notes = fp.position_notes(entries, results, copy.deepcopy(X1_REPORT))
    assert not any(text in note for note in notes.values() for text in new)


def test_the_notes_reach_the_table_and_change_no_value() -> None:
    results, report, entries, notes = _x1()
    with_notes = verified_numbers_block(entries, notes=notes)
    without = verified_numbers_block(entries)

    def cells(block: str) -> dict:
        rows = {}
        for line in block.splitlines():
            if line.startswith("| results.") or line.startswith("| data_report."):
                parts = [part.strip() for part in line.strip("|").split("|")]
                rows[parts[0]] = parts[1:6]
        return rows

    assert cells(with_notes) == cells(without)
    row = next(line for line in with_notes.splitlines() if line.startswith("| " + M7 + "gain_ci_upper |"))
    assert "in percentage points it is 0.049" in row
    assert "A numeral inside a note is there for your reading" in with_notes


def test_the_note_texts_are_plain_words() -> None:
    for text in (fp.RULE_POLICY_VALUE_NOTE, fp.RULE_SHARE_NOTE, fp.RULE_SHARE_DEGENERATE_NOTE, fp.RULE_COUNT_NOTE,
                 fp.GAIN_SCALE_NOTE, fp.EVALUATED_ROWS_NOTE, fp.TRIMMED_ROWS_NOTE):
        assert "src." not in text and "_" not in text and "|" not in text, text
