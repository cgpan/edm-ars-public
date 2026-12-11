"""The fix trial (2026-11-13, after run 10): a degenerate rule's treated share
is at its key, from the tree-fitting helper's own message.

analysis_helpers.itr_learn_policy_tree raises on a degenerate rule and says
the share it measured in the message. Five of the eight recorded runs of
ho_itr_apmath_college are degenerate: four recorded share_treated_by_rule as
null, one as 0.0, and all five hold the message in estimates.M6.notes. Rounds
95 and 99 printed the policy value as the share; round 94 printed "share .00,
number treated 0" of a rule that treats everyone. The records below are
round 99's and round 94's own (short fields only).
"""
from __future__ import annotations

import copy

import pytest

from src import analysis_helpers
from src import itr_contract as ic

MESSAGE_988 = (
    "degenerate policy rule: share_treated=0.988; report 'no meaningful targeting rule' "
    "per the M6 skill instead of shipping a treat-all/none rule"
)
MESSAGE_1000 = MESSAGE_988.replace("0.988", "1.000")
R99 = {
    "estimates": {
        "M6": {
            "method_name": "M6 doubly-robust policy learning",
            "status": "degenerate",
            "policy_rule_text": "",
            "tree_depth": None,
            "n_treated_by_rule": None,
            "share_treated_by_rule": None,
            "policy_value": 0.8977461468281166,
            "value_gain_treat_all": -0.0013812779571726885,
            "value_gain_treat_none": 0.15665311554957018,
            "notes": (
                "Degenerate rule: " + MESSAGE_988 + ". The learned rule is effectively constant and "
                "does not constitute targeting. Required keys recorded from M7's cross-fitted policy value."
            ),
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
        },
    },
    "warnings": ["M6 policy tree degenerate: " + MESSAGE_988],
}
R94_M6 = {
    "method_name": "M6 doubly-robust policy learning",
    "status": "degenerate",
    "policy_rule_text": "no meaningful targeting rule",
    "tree_depth": 0,
    "n_treated_by_rule": 0,
    "share_treated_by_rule": 0.0,
    "policy_value": 0.9625325295741894,
    "value_gain_treat_all": -0.004213924857172979,
    "value_gain_treat_none": 0.11771749980344348,
    "notes": MESSAGE_1000,
}


def _r99() -> dict:
    return copy.deepcopy(R99)


def _r94() -> dict:
    results = copy.deepcopy(R99)
    results["estimates"]["M6"] = copy.deepcopy(R94_M6)
    results["warnings"] = ["M6 policy tree degenerate: " + MESSAGE_1000]
    return results


def test_the_helpers_message_is_the_text_the_contract_reads() -> None:
    import numpy as np
    import pandas as pd

    rng = np.random.default_rng(3)
    frame = pd.DataFrame({"a": rng.normal(size=600), "b": rng.normal(size=600)})
    with pytest.raises(ValueError) as caught:
        analysis_helpers.itr_learn_policy_tree(frame, np.ones(600), ["a", "b"])
    found = ic.DEGENERATE_SHARE_MESSAGE.findall(str(caught.value))
    assert found == ["1.000"]


def test_a_null_share_becomes_the_helpers_share() -> None:
    results = ic.ensure_degenerate_rule_share(_r99())
    m6 = results["estimates"]["M6"]
    assert m6["share_treated_by_rule"] == 0.988
    assert m6["share_treated_by_rule_source"] == ic.DEGENERATE_SHARE_SOURCE
    assert "share_treated_by_rule_analyst" not in m6
    # No count is derived from a share of three decimals.
    assert m6["n_treated_by_rule"] is None
    assert "n_treated_by_rule_analyst" not in m6
    # Nothing else of the record changes.
    before = R99["estimates"]["M6"]
    for key, value in before.items():
        if key != "share_treated_by_rule":
            assert m6[key] == value, key
    assert results["estimates"]["M7"] == R99["estimates"]["M7"]


def test_a_share_that_contradicts_the_message_is_kept_aside_with_its_count() -> None:
    m6 = ic.ensure_degenerate_rule_share(_r94())["estimates"]["M6"]
    assert m6["share_treated_by_rule"] == 1.0
    assert m6["share_treated_by_rule_analyst"] == 0.0
    assert m6["n_treated_by_rule"] is None
    assert m6["n_treated_by_rule_analyst"] == 0
    assert m6["share_treated_by_rule_source"] == ic.DEGENERATE_SHARE_SOURCE
    assert m6["tree_depth"] == 0


def test_a_recorded_share_that_is_the_messages_share_stays_as_recorded() -> None:
    results = _r99()
    results["estimates"]["M6"]["share_treated_by_rule"] = 0.98774
    results["estimates"]["M6"]["n_treated_by_rule"] = 9972
    before = copy.deepcopy(results)
    assert ic.ensure_degenerate_rule_share(results) == before


@pytest.mark.parametrize("recorded", [0.9886, 0.9874, 0.5, 1.0])
def test_a_recorded_share_further_than_the_third_decimal_is_another_share(recorded: float) -> None:
    results = _r99()
    results["estimates"]["M6"]["share_treated_by_rule"] = recorded
    m6 = ic.ensure_degenerate_rule_share(results)["estimates"]["M6"]
    assert m6["share_treated_by_rule"] == 0.988
    assert m6["share_treated_by_rule_analyst"] == recorded


def test_it_is_idempotent() -> None:
    for build in (_r99, _r94):
        once = ic.ensure_degenerate_rule_share(build())
        twice = ic.ensure_degenerate_rule_share(copy.deepcopy(once))
        assert twice == once


@pytest.mark.parametrize("status", ["ok", "", None, "not_run", "error", "skipped", "refused"])
def test_only_a_record_that_says_degenerate_or_failed_is_read(status) -> None:
    results = _r99()
    results["estimates"]["M6"]["status"] = status
    before = copy.deepcopy(results)
    assert ic.ensure_degenerate_rule_share(results) == before


# Dev round 101, ho_itr_apmath_college: the Analyst recorded the refused rule
# as "failed" (its prompt allows both words), with the helper's message in
# the run's warnings and not in the record.
R101_M6 = {
    "method_name": "M6 doubly-robust policy learning",
    "status": "failed",
    "policy_rule_text": "no meaningful targeting rule",
    "tree_depth": None,
    "n_treated_by_rule": None,
    "share_treated_by_rule": None,
    "policy_value": 0.9629456914189684,
    "value_gain_treat_all": -0.0017672004467608193,
    "value_gain_treat_none": 0.12480732084662095,
    "notes": (
        "Doubly-robust policy learning on the overlap population. Rule covariates restricted to "
        "pre-treatment ninth-grade characteristics. Rule fit status: failed. Learned rule underperforms "
        "the best constant policy (negative gain)."
    ),
}


def _r101() -> dict:
    results = copy.deepcopy(R99)
    results["estimates"]["M6"] = copy.deepcopy(R101_M6)
    results["warnings"] = [
        "M6 policy learning failed: " + MESSAGE_1000,
        "4 figure(s) were on disk but absent from figures_generated and have been added so the Writer can use them",
    ]
    return results


def test_round_101s_failed_rule_takes_the_helpers_share_from_the_warnings() -> None:
    before = _r101()
    m6 = ic.ensure_degenerate_rule_share(_r101())["estimates"]["M6"]
    assert m6["share_treated_by_rule"] == 1.0
    assert m6["share_treated_by_rule_source"] == ic.DEGENERATE_SHARE_SOURCE
    assert m6["n_treated_by_rule"] is None and "n_treated_by_rule_analyst" not in m6
    assert "share_treated_by_rule_analyst" not in m6
    # Nothing else of the record changes: the status, the policy value, the notes.
    for key, value in before["estimates"]["M6"].items():
        if key != "share_treated_by_rule":
            assert m6[key] == value, key
    assert ic.DEGENERATE_STATUSES == frozenset({"degenerate", "failed"})


def test_a_failed_record_without_the_helpers_message_is_left_alone() -> None:
    # "failed" alone is no evidence of a refused rule: only the message is.
    results = _r101()
    results["warnings"] = ["M6 policy learning failed: singular matrix in the outcome model"]
    before = copy.deepcopy(results)
    assert ic.ensure_degenerate_rule_share(results) == before
    results = _r101()
    results.pop("warnings")
    before = copy.deepcopy(results)
    assert ic.ensure_degenerate_rule_share(results) == before


@pytest.mark.parametrize(
    "share, count",
    [(0.63, 10921), (0.0, 0), (1.0, None), (None, 10921), ("n/a", None), (0.63, None)],
)
def test_a_failed_record_that_holds_a_share_or_a_count_is_left_as_recorded(share, count) -> None:
    # "failed" is a wider word than "degenerate": the rule may have failed
    # for another reason after an earlier call was refused, and then the
    # record's own share is the rule's. Only an empty share and count are filled.
    results = _r101()
    results["estimates"]["M6"]["share_treated_by_rule"] = share
    results["estimates"]["M6"]["n_treated_by_rule"] = count
    before = copy.deepcopy(results)
    assert ic.ensure_degenerate_rule_share(results) == before
    # The same record under the word "degenerate" is treated as run 11 treats it.
    results["estimates"]["M6"]["status"] = "degenerate"
    m6 = ic.ensure_degenerate_rule_share(results)["estimates"]["M6"]
    assert m6["share_treated_by_rule"] == 1.0


def test_for_a_failed_record_a_warning_counts_only_when_it_names_the_rule() -> None:
    # A refusal of another tree (a subgroup's) says nothing about this record.
    results = _r101()
    results["warnings"] = ["Subgroup tree for X1SEX=Female refused: " + MESSAGE_1000.replace("1.000", "0.000")]
    before = copy.deepcopy(results)
    assert ic.ensure_degenerate_rule_share(results) == before
    # Beside the rule's own warning it is one more share: two shares say nothing.
    results["warnings"].append("M6 policy learning failed: " + MESSAGE_1000)
    m6 = ic.ensure_degenerate_rule_share(results)["estimates"]["M6"]
    assert m6["share_treated_by_rule"] == 1.0      # only the warning that names M6 is read
    # Naming M6 in passing, or a subgroup under M6's name, is not the rule's refusal.
    for warning in ("M5 forest ok; M6 skipped. Subgroup tree: " + MESSAGE_1000.replace("1.000", "0.000"),
                    "M6 subgroup tree X1SEX=Female: " + MESSAGE_1000.replace("1.000", "0.000"),
                    "Policy learning (M6) failed: " + MESSAGE_1000):
        results = _r101()
        results["warnings"] = [warning]
        before = copy.deepcopy(results)
        assert ic.ensure_degenerate_rule_share(results) == before, warning
    # Leading blanks before the name are no other opening.
    results = _r101()
    results["warnings"] = ["  M6 policy learning failed: " + MESSAGE_1000]
    assert ic.ensure_degenerate_rule_share(results)["estimates"]["M6"]["share_treated_by_rule"] == 1.0
    # The record's own text needs no name: it is the rule's record.
    results = _r101()
    results["warnings"] = []
    results["estimates"]["M6"]["notes"] = "Rule fit status: failed. " + MESSAGE_988
    assert ic.ensure_degenerate_rule_share(results)["estimates"]["M6"]["share_treated_by_rule"] == 0.988
    # A record that says "degenerate" reads every warning, as before.
    results = _r99()
    results["estimates"]["M6"]["notes"] = "The learned rule is effectively constant."
    results["warnings"] = ["policy tree degenerate: " + MESSAGE_988]
    assert ic.ensure_degenerate_rule_share(results)["estimates"]["M6"]["share_treated_by_rule"] == 0.988


def test_the_filled_share_of_a_failed_rule_reaches_the_key_table_with_its_note() -> None:
    from src import fact_position as fp
    from src.numbers import inventory, verified_numbers_block

    results = ic.ensure_degenerate_rule_share(_r101())
    results["participant_flow"] = {"task_type": "causal_itr", "stages": {}}
    report = {"analytic_n": 17335, "original_n": 23503}
    entries = inventory(results, report)
    notes = fp.position_notes(entries, results, report)
    block = verified_numbers_block(entries, notes=notes)
    row = next(line for line in block.splitlines() if line.startswith("| results.estimates.M6.share_treated_by_rule |"))
    assert "| 1.00 |" in row, row
    assert fp.RULE_SHARE_DEGENERATE_NOTE in row
    # Before the contract ran there was no such row: the share was empty.
    before = _r101()
    before["participant_flow"] = {"task_type": "causal_itr", "stages": {}}
    plain = verified_numbers_block(inventory(before, report))
    assert "| results.estimates.M6.share_treated_by_rule |" not in plain


def test_the_status_is_read_whatever_its_case() -> None:
    results = _r99()
    results["estimates"]["M6"]["status"] = " Degenerate "
    assert ic.ensure_degenerate_rule_share(results)["estimates"]["M6"]["share_treated_by_rule"] == 0.988


def test_without_the_message_nothing_changes() -> None:
    results = _r99()
    results["estimates"]["M6"]["notes"] = "The learned rule is effectively constant."
    results["warnings"] = ["the rule is degenerate"]
    before = copy.deepcopy(results)
    assert ic.ensure_degenerate_rule_share(results) == before


def test_the_warnings_are_read_only_when_the_record_has_no_message() -> None:
    results = _r99()
    results["estimates"]["M6"]["notes"] = "The learned rule is effectively constant."
    m6 = ic.ensure_degenerate_rule_share(results)["estimates"]["M6"]
    assert m6["share_treated_by_rule"] == 0.988
    # The record's own message wins over another one in the warnings.
    results = _r99()
    results["warnings"] = ["M6 policy tree degenerate: " + MESSAGE_1000]
    assert ic.ensure_degenerate_rule_share(results)["estimates"]["M6"]["share_treated_by_rule"] == 0.988


def test_two_messages_with_two_shares_say_nothing() -> None:
    results = _r99()
    results["estimates"]["M6"]["notes"] += " Earlier: " + MESSAGE_1000
    before = copy.deepcopy(results)
    assert ic.ensure_degenerate_rule_share(results) == before
    results = _r99()
    results["estimates"]["M6"]["notes"] = ""
    results["warnings"] = ["a: " + MESSAGE_988, "b: " + MESSAGE_1000]
    before = copy.deepcopy(results)
    assert ic.ensure_degenerate_rule_share(results) == before


def test_the_same_share_said_twice_is_one_share() -> None:
    results = _r99()
    results["estimates"]["M6"]["error"] = MESSAGE_988
    assert ic.ensure_degenerate_rule_share(results)["estimates"]["M6"]["share_treated_by_rule"] == 0.988


@pytest.mark.parametrize("said", ["1e-05", "0.9880001", "0.99", "1", "1.0", ".988", "0.988 "])
def test_a_share_not_written_as_the_helper_writes_it_is_not_read(said: str) -> None:
    # The helper prints three decimals and a semicolon. A longer number read
    # by its first digits would be another share (0.9880001 read as 0).
    results = _r99()
    results["estimates"]["M6"]["notes"] = MESSAGE_988.replace("0.988", said)
    results["warnings"] = []
    assert ic.DEGENERATE_SHARE_MESSAGE.findall(results["estimates"]["M6"]["notes"]) == []
    before = copy.deepcopy(results)
    assert ic.ensure_degenerate_rule_share(results) == before


def test_a_count_recorded_beside_a_filled_share_goes_aside() -> None:
    # A count that did not come with the helper's share: 10,096 by .988 would
    # make the flow record find a sample of 10,219 that exists nowhere.
    from src import participant_flow as pf

    for count in (10096, 0, 17335):
        results = _r99()
        results["estimates"]["M6"]["n_treated_by_rule"] = count
        m6 = ic.ensure_degenerate_rule_share(results)["estimates"]["M6"]
        assert m6["share_treated_by_rule"] == 0.988
        assert m6["n_treated_by_rule"] is None
        assert m6["n_treated_by_rule_analyst"] == count
        assert "share_treated_by_rule_analyst" not in m6
        flow = pf.build_participant_flow(
            {"analytic_n": 17335, "original_n": 23503}, results, spec={"task_type": "causal_itr"}
        )
        assert flow["denominators"] == []
        assert "rule_sample" not in flow["analysis_samples"]


def test_what_is_kept_aside_is_in_no_key_table() -> None:
    from src.numbers import inventory

    for build in (_r94, _r99):
        results = ic.ensure_degenerate_rule_share(build())
        keys = {entry.key for entry in inventory(results, {})}
        assert "results.estimates.M6.share_treated_by_rule" in keys
        assert not any(key.endswith("_analyst") for key in keys)
        assert not any("share_treated_by_rule_source" in key for key in keys)


@pytest.mark.parametrize("said", ["0.500", "0.021", "0.979", "1.500"])
def test_a_share_the_helper_would_not_have_refused_is_not_taken(said: str) -> None:
    results = _r99()
    results["estimates"]["M6"]["notes"] = MESSAGE_988.replace("0.988", said)
    results["warnings"] = []
    before = copy.deepcopy(results)
    assert ic.ensure_degenerate_rule_share(results) == before


@pytest.mark.parametrize("said, share", [("0.980", 0.98), ("0.020", 0.02), ("0.000", 0.0), ("1.000", 1.0), ("0.004", 0.004)])
def test_the_shares_the_helper_refuses_are_taken(said: str, share: float) -> None:
    results = _r99()
    results["estimates"]["M6"]["notes"] = MESSAGE_988.replace("0.988", said)
    results["warnings"] = []
    assert ic.ensure_degenerate_rule_share(results)["estimates"]["M6"]["share_treated_by_rule"] == share


@pytest.mark.parametrize("recorded", ["0.988", True, float("nan"), [0.988]])
def test_what_is_not_a_number_is_replaced_without_an_aside(recorded) -> None:
    results = _r99()
    results["estimates"]["M6"]["share_treated_by_rule"] = recorded
    m6 = ic.ensure_degenerate_rule_share(results)["estimates"]["M6"]
    assert m6["share_treated_by_rule"] == 0.988
    assert "share_treated_by_rule_analyst" not in m6


@pytest.mark.parametrize("results", [None, {}, {"estimates": None}, {"estimates": {"M6": "failed"}}, {"estimates": {}}])
def test_a_result_without_the_record_is_returned_as_it_is(results) -> None:
    before = copy.deepcopy(results)
    assert ic.ensure_degenerate_rule_share(results) == before


def test_the_contract_seam_fills_the_share_and_keeps_the_rest() -> None:
    results = ic.ensure_itr_contract(_r99(), {"task_type": "causal_itr"})
    m6 = results["estimates"]["M6"]
    assert m6["share_treated_by_rule"] == 0.988
    assert m6["policy_value"] == 0.8977461468281166
    assert m6["status"] == "degenerate"
    # The primary-analysis keys were recorded; the contract derives none.
    assert "primary_analysis_keys_derived" not in m6


def test_the_mark_is_plain_words() -> None:
    assert "src." not in ic.DEGENERATE_SHARE_SOURCE and "_" not in ic.DEGENERATE_SHARE_SOURCE
    assert ic.DEGENERATE_SHARE_MESSAGE.search(ic.DEGENERATE_SHARE_SOURCE) is None


def test_the_flow_record_divides_nothing_by_a_share_without_a_count() -> None:
    from src import participant_flow as pf

    results = ic.ensure_degenerate_rule_share(_r99())
    flow = pf.build_participant_flow({"analytic_n": 17335, "original_n": 23503}, results, spec={"task_type": "causal_itr"})
    assert flow["denominators"] == []
    results = ic.ensure_degenerate_rule_share(_r94())
    flow = pf.build_participant_flow({"analytic_n": 17335, "original_n": 23503}, results, spec={"task_type": "causal_itr"})
    assert flow["denominators"] == []
