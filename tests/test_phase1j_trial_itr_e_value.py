"""2026-11-17: the E-value of a treatment-rule run is the host's, or none that contradicts its interval.

The analysis engine computes the E-value of a causal_soo run. In a causal_itr
run the analysis code's own figure stood unchecked. Dev round 103:

* ho_itr_apmath_college: the code computed the "E-value" from the policy-value
  gain and recorded 1.0 / 1.0. The paper printed 1.00 for "the
  regression-adjusted contrast", an ATT of 0.0729 with the interval 0.0630 to
  0.0828. An interval that excludes no effect has no E-value of 1.
* x1mtheff_itr: the code computed it from the ATT with the overall outcome
  rate as the baseline (1.2708 / 1.2198).

The estimates and the analysis code's pairs below are those two runs' own
(results.json, four decimals). The treated groups' outcome rates used as
baselines (0.9696, 0.8171) are counted from the runs' recorded frames; for
ho_itr_apmath_college that is the whole frame's rate, the estimate's own
trimmed sample not being recorded, so its figures here are "about".
"""
from __future__ import annotations

import copy
import json
import math

import numpy as np
import pandas as pd
import pytest

from src import analysis_helpers
from src import itr_contract as ic
from src.analysis_engine import e_values
from src.jargon import detect_jargon
from src.results_view import is_superseded_key

SPEC = {"task_type": "causal_itr", "primary_method": "M6", "comparator_method": "M1"}
HO = {
    "estimand": "POLICY_VALUE",
    "estimates": {"M1": {"att": 0.0729, "ci_lower": 0.0630, "ci_upper": 0.0828, "se": 0.0051, "n": 10526}},
    "sensitivity": {"e_value_point": 1.0, "e_value_ci": 1.0, "rosenbaum_gamma_critical": None},
}
X1 = {
    "estimand": "POLICY_VALUE",
    "estimates": {"M1": {"att": 0.0358, "ci_lower": 0.0253, "ci_upper": 0.0464, "se": 0.0054, "n": 17335}},
    "sensitivity": {"e_value_point": 1.2708, "e_value_ci": 1.2198},
}


def _record(tmp_path, *calls):
    (tmp_path / ic.ATT_RECORD_FILE).write_text(json.dumps({
        "schema": ic.ATT_RECORD_SCHEMA, "helper": "analysis_helpers.regression_adjustment_att", "calls": list(calls),
    }), encoding="utf-8")


def _call(result, **more):
    call = {key: result["estimates"]["M1"][key] for key in ("att", "ci_lower", "ci_upper")}
    call.update(more)
    return call


# --- what an E-value pair may be -------------------------------------------------------------


@pytest.mark.parametrize("point,bound,lower,upper,word", [
    (1.0, 1.0, 0.0630, 0.0828, "an E-value of 1 for an estimate whose interval excludes no effect"),
    (1.37, 1.0, 0.0630, 0.0828, "an interval E-value of 1 for an interval that excludes no effect"),
    (1.2, 1.1, -0.01, 0.05, "an interval E-value above 1 for an interval that includes no effect"),
    (1.2, 1.3, 0.01, 0.05, "an interval E-value above the estimate's own"),
    (0.8, 1.0, -0.01, 0.05, "an E-value is never below 1"),
    (1.0, 1.0, -0.0828, -0.0630, "an E-value of 1 for an estimate whose interval excludes no effect"),
])
def test_a_pair_that_cannot_describe_the_interval_is_named(point, bound, lower, upper, word):
    assert ic.e_value_contradiction(point, bound, lower, upper) == word


def test_no_text_the_writer_can_read_is_on_the_jargon_list():
    # The Writer may repeat these, and the jargon pass rewrites a listed phrase in a paper
    # ("the pipeline" is one: the first wording of these texts had it).
    assert detect_jargon("computed by the pipeline") != []
    assert detect_jargon(ic.E_VALUE_SOURCE_HOST) == []
    for case in (
        (1.0, 1.0, 0.0630, 0.0828), (1.37, 1.0, 0.0630, 0.0828), (1.2, 1.1, -0.01, 0.05),
        (1.2, 1.3, 0.01, 0.05), (0.8, 1.0, -0.01, 0.05),
    ):
        reason = ic.e_value_contradiction(*case)
        assert reason
        assert detect_jargon(ic.E_VALUE_SOURCE_WITHHELD + reason + ic.E_VALUE_SOURCE_WITHHELD_END) == []
    for text in (ic.E_VALUE_SOURCE_HOST, ic.E_VALUE_SOURCE_WITHHELD, ic.E_VALUE_SOURCE_WITHHELD_END,
                 ic.E_VALUE_SOURCE_NOT_A_PAIR):
        assert "src." not in text and "_" not in text and "analysis code" not in text
    for reason in ("an interval E-value above the estimate's own", "an E-value is never below 1"):
        assert detect_jargon(ic.E_VALUE_SOURCE_NOT_A_PAIR + reason + ic.E_VALUE_SOURCE_WITHHELD_END) == []


@pytest.mark.parametrize("point,bound,lower,upper", [
    (1.2708, 1.2198, 0.0253, 0.0464),
    (1.2, 1.0, -0.01, 0.05),
    (1.0, 1.0, -0.01, 0.01),
    (None, None, 0.0630, 0.0828),
    (1.4, None, 0.0630, 0.0828),
    (1.4, 1.2, None, None),
])
def test_a_pair_that_can_is_not(point, bound, lower, upper):
    assert ic.e_value_contradiction(point, bound, lower, upper) == ""


# --- without the helper's record: withhold what contradicts, leave what does not --------------


def test_round_103s_one_point_zero_is_withheld_and_kept_for_audit():
    results = ic.ensure_comparator_e_value(copy.deepcopy(HO), SPEC, None)
    sensitivity = results["sensitivity"]
    assert sensitivity["e_value_point"] is None and sensitivity["e_value_ci"] is None
    assert sensitivity["e_value_analyst"] == {"e_value_point": 1.0, "e_value_ci": 1.0}
    assert sensitivity["e_value_scale"] is None
    assert sensitivity[ic.E_VALUE_SOURCE_KEY] == (
        "no E-value is reported: the recorded figure is not consistent with the confidence interval of the "
        "regression-adjusted contrast (an E-value of 1 for an estimate whose interval excludes no effect)"
    )
    assert detect_jargon(sensitivity[ic.E_VALUE_SOURCE_KEY]) == []
    # Nothing else of the record moved.
    assert results["estimates"] == HO["estimates"]
    assert sensitivity["rosenbaum_gamma_critical"] is None
    # The kept pair is superseded: no number list reads it.
    assert is_superseded_key("e_value_analyst")


def test_it_is_idempotent_and_runs_inside_the_contract():
    once = ic.ensure_itr_contract(copy.deepcopy(HO), SPEC)
    twice = ic.ensure_itr_contract(copy.deepcopy(once), SPEC)
    assert twice == once
    assert once["sensitivity"]["e_value_point"] is None
    assert once["sensitivity"]["e_value_analyst"] == {"e_value_point": 1.0, "e_value_ci": 1.0}


def test_a_pair_the_host_cannot_fault_and_cannot_compute_is_left_as_it_is():
    results = ic.ensure_comparator_e_value(copy.deepcopy(X1), SPEC, None)
    assert results == X1


def test_only_a_treatment_rule_run_and_only_its_comparator():
    for spec in (None, {}, {"task_type": "causal_soo"}, {"task_type": "prediction"}):
        assert ic.ensure_comparator_e_value(copy.deepcopy(HO), spec, None) == HO
    # No comparator estimate with an interval: no interval to check against, and a pair that is
    # a possible pair of E-values stands.
    bare = copy.deepcopy(X1)
    bare["estimates"]["M1"] = {"att": 0.0358}
    assert ic.ensure_comparator_e_value(copy.deepcopy(bare), SPEC, None) == bare
    other = copy.deepcopy(X1)
    other["estimates"] = {"M2": X1["estimates"]["M1"]}
    assert ic.ensure_comparator_e_value(copy.deepcopy(other), SPEC, None) == other
    # 1.0 and 1.0 is a possible pair too; without an interval nothing says it is wrong.
    unknown = copy.deepcopy(HO)
    unknown["estimates"]["M1"] = {"ate": 0.0729}
    assert ic.ensure_comparator_e_value(copy.deepcopy(unknown), SPEC, None) == unknown
    # A sensitivity block that is not a mapping is not touched.
    odd = copy.deepcopy(HO)
    odd["sensitivity"] = "see notes"
    assert ic.ensure_comparator_e_value(copy.deepcopy(odd), SPEC, None) == odd


def test_without_an_interval_a_pair_that_is_no_pair_of_e_values_is_still_withheld():
    # Dev round 96, x1mtheff_itr: no comparator ATT with an interval in the record, and an
    # interval E-value above the estimate's own (results.json, four decimals).
    # The run's record has no M1 at all.
    r96 = {"estimates": {"M6": {"status": "ok"}}, "sensitivity": {"e_value_point": 1.0600, "e_value_ci": 1.0917}}
    out = ic.ensure_comparator_e_value(copy.deepcopy(r96), SPEC, None)
    assert out["sensitivity"]["e_value_point"] is None and out["sensitivity"]["e_value_ci"] is None
    assert out["sensitivity"]["e_value_analyst"] == {"e_value_point": 1.0600, "e_value_ci": 1.0917}
    assert out["sensitivity"][ic.E_VALUE_SOURCE_KEY] == (
        "no E-value is reported: the recorded pair is not a possible pair of E-values "
        "(an interval E-value above the estimate's own)"
    )
    assert detect_jargon(out["sensitivity"][ic.E_VALUE_SOURCE_KEY]) == []
    assert ic.ensure_comparator_e_value(copy.deepcopy(out), SPEC, None) == out
    below = {"estimates": {}, "sensitivity": {"e_value_point": 0.9, "e_value_ci": None}}
    out = ic.ensure_comparator_e_value(copy.deepcopy(below), SPEC, None)
    assert out["sensitivity"]["e_value_point"] is None
    assert out["sensitivity"][ic.E_VALUE_SOURCE_KEY].endswith("(an E-value is never below 1)")
    # No estimates block at all, and nothing recorded: nothing to do.
    empty = {"sensitivity": {"rosenbaum_gamma_critical": None}}
    assert ic.ensure_comparator_e_value(copy.deepcopy(empty), SPEC, None) == empty


def test_a_known_false_alarm_of_the_order_rule_is_left_as_it_is():
    # Analysis code that rounds the same figure unevenly (1.40 and 1.4010) records a pair the rule
    # refuses. A tolerance for it would loosen the rule, and is not added here; the case is the
    # owner's to decide. No recorded run holds such a pair (the nearest: 1.4010 and 1.4010).
    assert ic.e_value_contradiction(1.40, 1.4010, None, None) == "an interval E-value above the estimate's own"
    assert ic.e_value_contradiction(1.4010, 1.4010, 0.0631, 0.0829) == ""


def test_the_two_rules_that_need_no_interval():
    assert ic.e_value_contradiction(1.06, 1.0917, None, None) == "an interval E-value above the estimate's own"
    assert ic.e_value_contradiction(0.9, None, None, None) == "an E-value is never below 1"
    assert ic.e_value_contradiction(1.0, 1.0, None, None) == ""
    assert ic.e_value_contradiction(1.5, 1.2, None, None) == ""


# --- with the helper's record: the engine's own function on the helper's baseline --------------


def test_with_the_helpers_call_the_host_computes_it(tmp_path):
    _record(tmp_path, _call(HO, outcome_binary=True, treated_outcome_mean=0.9696, outcome_sd=0.3))
    results = ic.ensure_comparator_e_value(copy.deepcopy(HO), SPEC, str(tmp_path))
    sensitivity = results["sensitivity"]
    expected = e_values(0.0729, 0.0630, 0.0828, outcome_binary=True, baseline=0.9696 - 0.0729)
    assert sensitivity["e_value_point"] == expected["e_value_point"]
    assert sensitivity["e_value_ci"] == expected["e_value_ci"]
    assert round(sensitivity["e_value_point"], 2) == 1.38 and round(sensitivity["e_value_ci"], 2) == 1.34
    assert sensitivity["e_value_scale"] == "risk difference to risk ratio"
    assert sensitivity["e_value_analyst"] == {"e_value_point": 1.0, "e_value_ci": 1.0}
    assert sensitivity[ic.E_VALUE_SOURCE_KEY] == ic.E_VALUE_SOURCE_HOST == (
        "the E-value of the regression-adjusted contrast (the comparator's ATT), computed from that estimate, "
        "its confidence interval and the treated group's observed outcome in the same sample"
    )
    # A second pass keeps the analysis code's pair where it is.
    again = ic.ensure_comparator_e_value(copy.deepcopy(results), SPEC, str(tmp_path))
    assert again == results


def test_the_hosts_figure_replaces_one_the_code_computed_on_another_baseline(tmp_path):
    # x1mtheff_itr: the treated group's rate was 0.8171, the code used the overall 0.753.
    _record(tmp_path, _call(X1, outcome_binary=True, treated_outcome_mean=0.8171, outcome_sd=0.4))
    results = ic.ensure_comparator_e_value(copy.deepcopy(X1), SPEC, str(tmp_path))
    sensitivity = results["sensitivity"]
    assert round(sensitivity["e_value_point"], 2) == 1.26 and round(sensitivity["e_value_ci"], 2) == 1.22
    assert sensitivity["e_value_analyst"] == {"e_value_point": 1.2708, "e_value_ci": 1.2198}


def test_a_continuous_outcome_uses_the_outcomes_spread(tmp_path):
    results = {"estimates": {"M1": {"att": 0.30, "ci_lower": 0.10, "ci_upper": 0.50}}}
    _record(tmp_path, _call(results, outcome_binary=False, treated_outcome_mean=2.0, outcome_sd=1.5))
    out = ic.ensure_comparator_e_value(copy.deepcopy(results), SPEC, str(tmp_path))
    expected = e_values(0.30, 0.10, 0.50, outcome_binary=False, baseline=1.5)
    assert out["sensitivity"]["e_value_point"] == expected["e_value_point"]
    assert out["sensitivity"]["e_value_ci"] == expected["e_value_ci"]
    assert out["sensitivity"]["e_value_analyst"] == {"e_value_point": None, "e_value_ci": None}


def test_a_call_of_another_fit_is_not_this_estimates(tmp_path):
    other = {"att": 0.0700, "ci_lower": 0.0600, "ci_upper": 0.0800, "outcome_binary": True, "treated_outcome_mean": 0.97}
    _record(tmp_path, other)
    results = ic.ensure_comparator_e_value(copy.deepcopy(HO), SPEC, str(tmp_path))
    # No baseline of this estimate: the contradiction rule decides, and withholds.
    assert results["sensitivity"]["e_value_point"] is None
    assert results["sensitivity"][ic.E_VALUE_SOURCE_KEY].startswith("no E-value is reported")


def test_the_newest_matching_call_is_taken_and_code_that_rounds_still_matches(tmp_path):
    exact = dict(att=0.07290012, ci_lower=0.06300049, ci_upper=0.08279951)
    _record(
        tmp_path,
        dict(exact, outcome_binary=True, treated_outcome_mean=0.90),
        dict(exact, outcome_binary=True, treated_outcome_mean=0.9696),
    )
    rounded = copy.deepcopy(HO)
    rounded["estimates"]["M1"].update(att=0.072900, ci_lower=0.063000, ci_upper=0.082800)
    out = ic.ensure_comparator_e_value(rounded, SPEC, str(tmp_path))
    expected = e_values(0.0729, 0.063, 0.0828, outcome_binary=True, baseline=0.9696 - 0.0729)
    assert out["sensitivity"]["e_value_point"] == pytest.approx(expected["e_value_point"], abs=1e-12)


@pytest.mark.parametrize("call", [
    {"outcome_binary": True, "treated_outcome_mean": None},
    {"outcome_binary": True, "treated_outcome_mean": 0.02},      # a baseline below zero (0.02 - 0.0358)
    {"outcome_binary": True, "treated_outcome_mean": 1.2},       # a baseline above one
    {"outcome_binary": False, "outcome_sd": 0.0},
    {"treated_outcome_mean": 0.9696},                             # the scale is not recorded
])
def test_without_a_usable_baseline_the_host_computes_nothing(tmp_path, call):
    _record(tmp_path, _call(X1, **call))
    assert ic.ensure_comparator_e_value(copy.deepcopy(X1), SPEC, str(tmp_path)) == X1


def test_an_unreadable_record_is_no_record(tmp_path):
    (tmp_path / ic.ATT_RECORD_FILE).write_text("{not json", encoding="utf-8")
    assert ic.read_att_record(str(tmp_path)) is None
    (tmp_path / ic.ATT_RECORD_FILE).write_text(json.dumps({"schema": "other/1", "calls": []}), encoding="utf-8")
    assert ic.read_att_record(str(tmp_path)) is None
    assert ic.read_att_record(None) is None
    assert ic.ensure_comparator_e_value(copy.deepcopy(X1), SPEC, str(tmp_path)) == X1


# --- the helper writes the record, in a run folder only ----------------------------------------


def _frame(n: int = 600) -> pd.DataFrame:
    rng = np.random.default_rng(20261117)
    x = rng.normal(size=n)
    z = rng.normal(size=n)
    treated = (x + rng.normal(size=n) > 0).astype(int)
    p = 1.0 / (1.0 + np.exp(-(-0.2 + 0.8 * treated + 0.5 * x - 0.3 * z)))
    y = (rng.uniform(size=n) < p).astype(int)
    return pd.DataFrame({"T": treated, "Y": y, "x": x, "z": z})


def test_the_helper_records_its_call_in_a_run_folder_and_the_host_reads_it(tmp_path, monkeypatch):
    (tmp_path / analysis_helpers.ITR_FRAME_RECORD).write_text("{}", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    frame = _frame()
    result = analysis_helpers.regression_adjustment_att(frame, "T", "Y", ["x", "z"], family="binomial")
    record = json.loads((tmp_path / analysis_helpers.ATT_RECORD).read_text(encoding="utf-8"))
    assert analysis_helpers.ATT_RECORD == ic.ATT_RECORD_FILE
    assert record["schema"] == analysis_helpers.ATT_RECORD_SCHEMA == ic.ATT_RECORD_SCHEMA
    assert len(record["calls"]) == 1
    call = record["calls"][0]
    assert call["att"] == result["att"] and call["ci_lower"] == result["ci_lower"]
    assert call["ci_upper"] == result["ci_upper"]
    assert call["n"] == 600 and call["n_treated"] == int(frame["T"].sum())
    assert call["outcome_binary"] is True
    assert call["treated_outcome_mean"] == pytest.approx(float(frame.loc[frame["T"] == 1, "Y"].mean()), abs=1e-12)
    assert call["outcome_sd"] == pytest.approx(float(frame["Y"].std()), abs=1e-12)
    # The helper's result is what it was: the record is beside it, not in it.
    assert "treated_outcome_mean" not in result

    # The analysis code records the estimate and an "E-value" of its own making.
    results = {
        "estimates": {"M1": {key: result[key] for key in ("att", "se", "ci_lower", "ci_upper", "n")}},
        "sensitivity": {"e_value_point": 1.0, "e_value_ci": 1.0},
    }
    out = ic.ensure_itr_contract(results, SPEC, output_dir=str(tmp_path))
    expected = e_values(
        result["att"], result["ci_lower"], result["ci_upper"], outcome_binary=True,
        baseline=call["treated_outcome_mean"] - result["att"],
    )
    assert out["sensitivity"]["e_value_point"] == expected["e_value_point"]
    assert out["sensitivity"]["e_value_ci"] == expected["e_value_ci"]
    assert math.isfinite(out["sensitivity"]["e_value_point"]) and out["sensitivity"]["e_value_point"] >= 1.0
    assert out["sensitivity"]["e_value_analyst"] == {"e_value_point": 1.0, "e_value_ci": 1.0}

    # A second call adds a call; the record keeps the newest few.
    analysis_helpers.regression_adjustment_att(frame, "T", "Y", ["x"], family="binomial")
    record = json.loads((tmp_path / analysis_helpers.ATT_RECORD).read_text(encoding="utf-8"))
    assert len(record["calls"]) == 2
    monkeypatch.setattr(analysis_helpers, "ATT_RECORD_CALLS", 2)
    analysis_helpers.regression_adjustment_att(frame, "T", "Y", ["z"], family="binomial")
    record = json.loads((tmp_path / analysis_helpers.ATT_RECORD).read_text(encoding="utf-8"))
    assert len(record["calls"]) == 2


def test_outside_a_run_folder_the_helper_writes_nothing(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    result = analysis_helpers.regression_adjustment_att(_frame(), "T", "Y", ["x", "z"], family="binomial")
    assert math.isfinite(result["att"])
    assert list(tmp_path.iterdir()) == []


def test_the_record_keeps_enough_calls_for_a_script_that_estimates_many_atts():
    assert analysis_helpers.ATT_RECORD_CALLS == 200


def test_a_summary_that_cannot_be_computed_never_blocks_the_estimate(tmp_path, monkeypatch):
    (tmp_path / analysis_helpers.ITR_FRAME_RECORD).write_text("{}", encoding="utf-8")
    monkeypatch.chdir(tmp_path)

    def refuse(call):
        raise RuntimeError("no record today")

    monkeypatch.setattr(analysis_helpers, "_att_write_record", refuse)
    result = analysis_helpers.regression_adjustment_att(_frame(), "T", "Y", ["x", "z"], family="binomial")
    assert math.isfinite(result["att"])


def test_a_record_that_cannot_be_written_never_blocks_the_estimate(tmp_path, monkeypatch):
    (tmp_path / analysis_helpers.ITR_FRAME_RECORD).write_text("{}", encoding="utf-8")
    monkeypatch.chdir(tmp_path)

    def refuse(*args, **kwargs):
        raise OSError("read-only")

    monkeypatch.setattr(analysis_helpers.os, "replace", refuse)
    result = analysis_helpers.regression_adjustment_att(_frame(), "T", "Y", ["x", "z"], family="binomial")
    assert math.isfinite(result["att"])
    assert not (tmp_path / analysis_helpers.ATT_RECORD).exists()
