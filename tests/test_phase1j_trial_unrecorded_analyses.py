"""The fix trial (2026-11-13, after run 10, class B): the Writer is told which
planned analyses a treatment-rule study's results hold no estimate for.

Dev round 99's ho_itr_apmath_college stated the result of a sensitivity
analysis under the spec's sensitivity adjustment set, of a rerun without two
high-missingness variables and of a conditional-effect surface. The results
hold estimates for M1, M6 and M7 and no key for any of the three. The spec and
the results below are that run's (short fields only); the three shares of
missing values are the ones its data report's warnings give.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from src import unrecorded_analyses as ua

SPEC = {
    "task_type": "causal_itr",
    "primary_method": "M6",
    "comparator_method": "M1",
    "secondary_methods": ["M2", "M3", "M4", "M5", "M7"],
    "exclude_methods": [],
    "adjustment_set": [
        "X1SES", "X1TXMTSCOR", "X1SEX", "X1RACE", "X1PAREDU", "X1LOCALE", "X1CONTROL", "X1STUEDEXPCT",
    ],
    "rule_covariates": ["X1SES", "X1TXMTSCOR", "X1SEX", "X1PAREDU", "X1STUEDEXPCT"],
    "heterogeneity_subgroups": ["X1TXMTSCOR", "X1SES"],
    "sensitivity_adjustment_set": ["X1MTHINT", "X1MTHID", "X1MTHEFF", "X1MTHUTI"],
}
RESULTS = {
    "analytic_n": 17335,
    "estimand": "ATE",
    "estimates": {
        "M6": {"status": "degenerate", "policy_value": 0.8977461468281166},
        "M7": {"policy_value": 0.8977461468281166, "n": 17335},
        "M1": {"att": 0.06309156983555635, "n": 10096},
    },
    "sensitivity": {
        "e_value_point": 1.3,
        "e_value_ci": 1.2,
        "dowhy_refuters": {"placebo": {"p_value": 0.5}},
        "rosenbaum_gamma_critical": None,
        "rosenbaum_applicable_methods": [],
    },
    "warnings": [],
    "participant_flow": {"task_type": "causal_itr", "stages": {}, "keys": {"sensitivity_adjustment_set_n": 1}},
}
REPORT = {
    "original_n": 23503,
    "analytic_n": 17335,
    "class_balance": {"1": 0.753, "0": 0.247},
    "treatment_variable": "X3TCREDAPMTH",
    "missingness_summary": {
        "X1SES": {"pct_missing": 8.8},
        "X1PAREDU": {"pct_missing": 24.2},
        "X1STUEDEXPCT": {"pct_missing": 27.4},
        "X1MTHINT": {"pct_missing": 20.4},
        "X1TXMTSCOR": {"pct_missing": 0.0},
    },
}
BLOCK = "\n".join([
    "## Planned analyses and what the results hold",
    "Computed from the research spec, the data report and the results. Among the results' method "
    "records, these hold a number: Doubly-robust policy learning, Cross-fitted policy-value evaluation, "
    "Regression adjustment.",
    "- Planned, and with no estimate in a method record of its own in the results: "
    "Propensity-score matching; Inverse-probability weighting; AIPW / TMLE; Causal forest, the "
    "method of the conditional-effect (CATE) estimates.",
    "- The plan names a sensitivity adjustment set (X1MTHINT, X1MTHID, X1MTHEFF, X1MTHUTI). "
    "The results name neither that set nor a variable that only that set holds.",
    "- A rerun without the high-missingness variables has nothing recorded where its rule records "
    "one; the data report gives more than 20% missing for X1PAREDU, X1STUEDEXPCT.",
    "Report a result of an analysis named here only if one of the verified numbers above is that "
    "result. If none is, the paper has no result of it to report: state no result, direction, comparison or "
    "conclusion for it, and do not write that it gave, showed or confirmed anything. Where the paper "
    "names such an analysis, call it by its name as given here, never by a code, and say that it was "
    "planned and that no estimate from it is reported. A rule elsewhere in this prompt that asks for "
    "such an analysis asks for it only when the results hold it.",
])


def _record(spec: dict | None = None, results: dict | None = None, report: dict | None = None) -> dict:
    return ua.unrecorded_analyses(
        copy.deepcopy(SPEC if spec is None else spec),
        copy.deepcopy(RESULTS if results is None else results),
        copy.deepcopy(REPORT if report is None else report),
    )


def _results(**changes) -> dict:
    results = copy.deepcopy(RESULTS)
    results.update(changes)
    return results


def _without_line(block: str) -> str:
    """The block's line on the planned methods with no estimate, or ""."""
    return next((line for line in block.splitlines() if line.startswith("- Planned, and with no estimate")), "")


def test_round_99s_record() -> None:
    record = _record()
    assert record["schema"] == ua.SCHEMA
    assert record["applies"] is True
    assert record["estimates_held"] == ["M6", "M7", "M1"]
    assert record["estimates_with_a_number"] == ["M6", "M7", "M1"]
    assert record["methods_without_estimate"] == [
        {"id": "M2", "state": "absent"}, {"id": "M3", "state": "absent"},
        {"id": "M4", "state": "absent"}, {"id": "M5", "state": "absent"},
    ]
    assert record["sensitivity_set"] == {
        "variables": ["X1MTHINT", "X1MTHID", "X1MTHEFF", "X1MTHUTI"],
        "sensitivity_keys": [
            "dowhy_refuters", "e_value_ci", "e_value_point",
            "rosenbaum_applicable_methods", "rosenbaum_gamma_critical",
        ],
        "without_estimate": True,
    }
    assert record["rerun_without_high_missingness"] == {
        "key": "results.sensitivity_analysis", "state": "absent",
        # X1MTHINT is above 20% too, and is not in the adjustment set: a rerun
        # of the analysis would not be without it.
        "variables_above_20_percent": ["X1PAREDU", "X1STUEDEXPCT"],
        "without_record": True,
    }


def test_round_99s_block_word_for_word() -> None:
    assert ua.unrecorded_analyses_block(_record()) == BLOCK


def test_the_block_names_no_module_and_no_run() -> None:
    assert "src." not in BLOCK
    # Words a paper may not print (pipeline vocabulary) are not offered for copying.
    lowered = BLOCK.lower()
    for word in ("this run", "the run", "pipeline", "analyst", "helper"):
        assert word not in lowered, word
    # The only numerals are the rule's 20% and the variable names'.
    body = BLOCK.replace("more than 20% missing", "")
    for name in SPEC["sensitivity_adjustment_set"] + ["X1PAREDU", "X1STUEDEXPCT"]:
        body = body.replace(name, "")
    assert not any(character.isdigit() for character in body)


def test_the_block_offers_no_method_code_and_no_word_for_a_key_to_copy() -> None:
    # Dev round 100's papers printed "(M2, M3, M4) were planned" and "the
    # results hold no key for it", both lifted from the block's first wording.
    import re

    assert re.search(r"\bM\d+\b", BLOCK) is None
    assert re.search(r"\bkeys?\b", BLOCK, re.IGNORECASE) is None
    # Nor a word for the Writer's own table of numbers: "no row of the table
    # above holds it" in a paper would read as a claim about the paper's table.
    assert re.search(r"\b(rows?|entry|entries|tables?)\b", BLOCK, re.IGNORECASE) is None
    assert "`" not in BLOCK and re.search(r"results\.[a-z_]", BLOCK) is None
    # Every method the plan or the results name is given by its reader's name.
    for name in ("Doubly-robust policy learning", "Cross-fitted policy-value evaluation", "Regression adjustment",
                 "Propensity-score matching", "Inverse-probability weighting", "AIPW / TMLE", "Causal forest"):
        assert BLOCK.count(name) == 1, name
    assert "never by a code" in ua.CLOSING


def test_a_method_is_not_said_to_have_an_estimate_and_to_have_none() -> None:
    results = _results()
    results["estimates"]["M1"] = {"status": "failed", "error": "singular matrix"}
    block = ua.unrecorded_analyses_block(_record(results=results))
    held = "Among the results' method records, these hold a number: "
    assert held + "Doubly-robust policy learning, Cross-fitted policy-value evaluation." in block
    assert "Regression adjustment [its record says failed]" in block
    assert block.count("Regression adjustment") == 1
    # With every held record failed and empty, no method is said to hold a number.
    results["estimates"] = {"M6": {"status": "failed"}}
    block = ua.unrecorded_analyses_block(_record(results=results))
    assert block.splitlines()[1] == ua.OPENING and "hold a number" not in block


@pytest.mark.parametrize("status", ["degenerate", "refused", "pending", ""])
def test_a_record_without_a_number_is_not_said_to_hold_one(status: str) -> None:
    # The primary method's record with a status and no number: not a method
    # "without an estimate" by the statuses this module knows, and not one
    # that "holds a number" either.
    results = _results()
    results["estimates"]["M6"] = {"status": status, "notes": "no rule was fitted"}
    record = _record(results=results)
    assert record["estimates_held"] == ["M6", "M7", "M1"]
    assert record["estimates_with_a_number"] == ["M7", "M1"]
    block = ua.unrecorded_analyses_block(record)
    assert "these hold a number: Cross-fitted policy-value evaluation, Regression adjustment." in block
    assert "Doubly-robust policy learning" not in block


def test_a_record_the_tables_have_no_name_for_is_counted_and_its_key_is_not_printed() -> None:
    results = _results()
    results["estimates"]["M5_cate"] = {"status": "failed", "error": "no forest"}
    block = ua.unrecorded_analyses_block(_record(results=results))
    assert "M5_cate" not in block and "M5" not in block
    assert "these hold a number: Doubly-robust policy learning, Cross-fitted policy-value evaluation, Regression adjustment." in block
    # With a number, it is one more record that holds one; still not printed.
    results["estimates"]["M5_cate"] = {"cate_mean": 0.02}
    results["estimates"]["forest"] = {"cate_mean": 0.03}
    block = ua.unrecorded_analyses_block(_record(results=results))
    assert "M5_cate" not in block and "forest" not in block.replace("Causal forest", "")
    assert block.splitlines()[1].endswith("Regression adjustment, 2 other method records.")


def test_the_lines_say_no_more_than_was_compared() -> None:
    # A conditional-effect summary outside the method records and a rerun
    # recorded under another name are not compared here; the lines are still
    # written, and their words do not deny either.
    results = _results(cate_summary={"mean": 0.02}, missingness_rerun={"att": 0.05})
    block = ua.unrecorded_analyses_block(_record(results=results))
    assert "with no estimate in a method record of its own in the results: " in block
    assert "has nothing recorded where its rule records one" in block
    for wider in ("no estimate in the results:", "The results hold no", "hold estimates for"):
        assert wider not in block, wider


def test_the_closing_forbids_only_what_no_verified_number_is() -> None:
    assert ua.CLOSING.startswith(
        "Report a result of an analysis named here only if one of the verified numbers above is that result."
    )
    assert "If none is, the paper has no result of it to report" in ua.CLOSING
    # It does not say an analysis was not carried out: a record under a name
    # this module does not know stays reportable through its key.
    for claim in ("was not run", "not run", "did not produce", "was not carried out"):
        assert claim not in ua.CLOSING


@pytest.mark.parametrize("status", ["failed", "not_run", "error", "skipped", " Not_Run "])
def test_a_method_recorded_as_failed_or_not_run_without_a_number_has_no_estimate(status: str) -> None:
    results = _results()
    results["estimates"]["M5"] = {"status": status, "reason": "econml is not installed here"}
    record = _record(results=results)
    assert {"id": "M5", "state": status.strip().lower()} in record["methods_without_estimate"]
    block = ua.unrecorded_analyses_block(record)
    assert "Causal forest, the method of the conditional-effect (CATE) estimates [its record says " in block


@pytest.mark.parametrize("status", ["failed", "error", "not_run"])
def test_a_record_that_says_failed_and_holds_a_number_is_not_listed(status: str) -> None:
    # The Analyst's contract records a degenerate rule as "degenerate" or
    # "failed" and still fills its policy value, which the key table shows.
    results = _results()
    results["estimates"]["M6"] = {"status": status, "policy_value": 0.8977461468281166, "notes": "x"}
    record = _record(results=results)
    assert "M6" not in [entry["id"] for entry in record["methods_without_estimate"]]
    results["estimates"]["M6"] = {"status": status, "detail": {"values": [None, 0.5]}}
    assert "M6" not in [entry["id"] for entry in _record(results=results)["methods_without_estimate"]]
    results["estimates"]["M6"] = {"status": status, "ok": True, "detail": {"values": [None, float("nan")]}}
    assert "M6" in [entry["id"] for entry in _record(results=results)["methods_without_estimate"]]


def test_a_method_with_a_record_is_not_listed() -> None:
    results = _results()
    results["estimates"]["M5"] = {"status": "ok", "ate": 0.05}
    record = _record(results=results)
    assert [entry["id"] for entry in record["methods_without_estimate"]] == ["M2", "M3", "M4"]
    assert "Causal forest" not in _without_line(ua.unrecorded_analyses_block(record))
    # A degenerate rule is a recorded result, not a method without one.
    assert "M6" not in [entry["id"] for entry in record["methods_without_estimate"]]


def test_a_method_whose_record_is_not_a_mapping_has_none() -> None:
    for held in ("failed", None, [], ["not run"], True):
        results = _results()
        results["estimates"]["M2"] = held
        assert {"id": "M2", "state": "no record"} in _record(results=results)["methods_without_estimate"], held


@pytest.mark.parametrize("held", [0.05, [{"level": "low", "cate": 0.02}], [0.01, 0.02], 3])
def test_a_number_under_the_methods_key_is_an_estimate_whatever_its_shape(held) -> None:
    # A bare number or a list of rows under results.estimates.M5 is in the key table.
    results = _results()
    results["estimates"]["M5"] = held
    record = _record(results=results)
    assert "M5" not in [entry["id"] for entry in record["methods_without_estimate"]]
    assert "Causal forest" not in _without_line(ua.unrecorded_analyses_block(record))


@pytest.mark.parametrize("key", ["M5_cate", "M5-forest", "M5 causal forest", "M5b"])
def test_a_key_that_starts_with_the_methods_id_leaves_the_method_unlisted(key: str) -> None:
    results = _results()
    results["estimates"][key] = {"ate": 0.05}
    record = _record(results=results)
    assert [entry["id"] for entry in record["methods_without_estimate"]] == ["M2", "M3", "M4"]
    # Another id that only begins with the same digits is another method.
    results = _results()
    results["estimates"]["M50"] = {"ate": 0.05}
    assert "M5" in [entry["id"] for entry in _record(results=results)["methods_without_estimate"]]
    spec = copy.deepcopy(SPEC)
    spec["secondary_methods"] = ["M7", "M10"]
    listed = [entry["id"] for entry in _record(spec=spec)["methods_without_estimate"]]
    assert listed == ["M10"]   # M1 is held; M10 is not M1's key


def test_the_plan_is_the_specs_own_less_what_it_excludes() -> None:
    spec = copy.deepcopy(SPEC)
    spec["exclude_methods"] = ["M3", "M4"]
    assert [entry["id"] for entry in _record(spec=spec)["methods_without_estimate"]] == ["M2", "M5"]
    spec = copy.deepcopy(SPEC)
    spec["secondary_methods"] = ["M2", "M2", " M7 ", 5, None]
    assert [entry["id"] for entry in _record(spec=spec)["methods_without_estimate"]] == ["M2"]
    spec = copy.deepcopy(SPEC)
    spec["comparator_method"] = "M3"
    spec["secondary_methods"] = ["M7"]
    assert [entry["id"] for entry in _record(spec=spec)["methods_without_estimate"]] == ["M3"]


def test_a_planned_method_without_a_readers_name_is_counted_and_its_id_is_not_printed() -> None:
    spec = copy.deepcopy(SPEC)
    spec["secondary_methods"] = ["M7", "MX"]
    block = ua.unrecorded_analyses_block(_record(spec=spec))
    assert "- Planned, and with no estimate in a method record of its own in the results: 1 planned method." in block
    assert "MX" not in block
    spec["secondary_methods"] = ["M7", "M2", "MX", "MY"]
    block = ua.unrecorded_analyses_block(_record(spec=spec))
    assert "in the results: Propensity-score matching; 2 other planned methods." in block


@pytest.mark.parametrize(
    "change",
    [
        {"sensitivity": {"e_value_point": 1.3, "att_sensitivity_set": 0.05}},
        {"sensitivity": {"e_value_point": 1.3, "alt": {"att": 0.05}}},
        {"sensitivity": [1, 2]},
        {"sensitivity_adjustment_result": {"att": 0.05}},
        {"robustness": {"alternative_adjustment": {"att": 0.05}}},
    ],
)
def test_the_set_line_is_written_only_when_its_statement_is_certain(change: dict) -> None:
    record = _record(results=_results(**change))
    assert record["sensitivity_set"]["without_estimate"] is False
    assert "sensitivity adjustment set" not in ua.unrecorded_analyses_block(record)


def test_an_estimate_under_an_unplanned_name_makes_the_set_uncertain() -> None:
    results = _results()
    results["estimates"]["M1_alt"] = {"att": 0.05}
    record = _record(results=results)
    assert record["sensitivity_set"]["without_estimate"] is False
    # Nested key names are searched too.
    results = _results()
    results["estimates"]["M1"]["sensitivity_set_att"] = 0.05
    assert _record(results=results)["sensitivity_set"]["without_estimate"] is False


@pytest.mark.parametrize(
    "change",
    [
        {"robustness": {"extended_adjustment": {"covariates": ["X1SES", "X1MTHID"], "att": 0.05}}},
        {"notes": "ATT with X1MTHUTI and X1MTHEFF added: 0.05"},
        {"balance_diagnostics": {"M1": {"smd": {"X1MTHINT": 0.03}}}},
        {"warnings": ["X1MTHID was added to the adjustment in a second fit"]},
        # Whatever the case of the name.
        {"robustness": {"att_adjusting_for_x1mthint_x1mthid": 0.05}},
        {"notes": "a second fit added x1mthuti"},
        # And in a key of results.sensitivity itself, though it starts like an E-value.
        {"sensitivity": {"e_value_point": 1.3, "e_value_point_with_X1MTHINT_X1MTHID": 1.1}},
        # The set itself, named in a text in a reader's words.
        {"warnings": ["The sensitivity adjustment set was fitted as a robustness check"]},
        {"notes": "Re-estimated under the alternative (sensitivity) adjustment set"},
        {"robustness": {"label": "an Alternative adjustment was tried", "ok": True}},
    ],
)
def test_a_variable_only_the_set_holds_named_anywhere_makes_the_set_uncertain(change: dict) -> None:
    record = _record(results=_results(**change))
    assert record["sensitivity_set"]["without_estimate"] is False
    assert "sensitivity adjustment set" not in ua.unrecorded_analyses_block(record)


@pytest.mark.parametrize(
    "text",
    [
        "the adjustment set holds eight variables",
        "E-value: sensitivity to an unmeasured confounder",
        "covariate-adjusted difference in means",
    ],
)
def test_a_text_that_names_only_the_main_adjustment_or_only_a_sensitivity_bound_is_no_sign_of_the_set(text: str) -> None:
    assert _record(results=_results(notes=text))["sensitivity_set"]["without_estimate"] is True


def test_a_variable_the_main_analysis_uses_too_is_no_sign_of_the_set() -> None:
    # dev round 99's other spec lists X1STUEDEXPCT in its sensitivity set and
    # in its rule covariates: the rule's text names it in every run.
    spec = copy.deepcopy(SPEC)
    spec["sensitivity_adjustment_set"] = ["X1MTHID", "X1STUEDEXPCT"]
    results = _results(notes="the rule splits on X1STUEDEXPCT and X1SES")
    assert _record(spec=spec, results=results)["sensitivity_set"]["without_estimate"] is True
    results = _results(notes="the rule splits on X1STUEDEXPCT; X1MTHID was added")
    assert _record(spec=spec, results=results)["sensitivity_set"]["without_estimate"] is False


def test_the_flow_records_own_key_names_are_not_searched() -> None:
    # RESULTS holds participant_flow.keys.sensitivity_adjustment_set_n: the host's, not an estimate.
    assert _record()["sensitivity_set"]["without_estimate"] is True


def test_no_set_in_the_spec_no_line() -> None:
    for value in (None, [], "X1MTHINT", [None, ""]):
        spec = copy.deepcopy(SPEC)
        spec["sensitivity_adjustment_set"] = value
        record = _record(spec=spec)
        assert record["sensitivity_set"]["without_estimate"] is False
        assert "sensitivity adjustment set" not in ua.unrecorded_analyses_block(record)


def test_results_without_a_sensitivity_block_get_the_same_line() -> None:
    results = _results()
    results.pop("sensitivity")
    block = ua.unrecorded_analyses_block(_record(results=results))
    assert "The results name neither that set nor a variable that only that set holds." in block


def test_the_rerun_line_follows_the_key() -> None:
    record = _record(results=_results(sensitivity_analysis=None))
    assert record["rerun_without_high_missingness"]["state"] == "null"
    assert (
        "- A rerun without the high-missingness variables has nothing recorded where its rule records one; "
        "the data report gives"
    ) in ua.unrecorded_analyses_block(record)
    for held in ({"excluded_variables": ["X1PAREDU"]}, {"error": "too few columns"}):
        record = _record(results=_results(sensitivity_analysis=held))
        assert record["rerun_without_high_missingness"]["state"] == "present"
        assert record["rerun_without_high_missingness"]["without_record"] is False
        assert "rerun" not in ua.unrecorded_analyses_block(record)


@pytest.mark.parametrize(
    "summary",
    [
        None,
        {},
        "X1PAREDU 24.2",
        # Dev round 98's x1mtheff_itr: no variable above 20% (its report holds shares).
        {"X1SES": {"pct_missing": 0.0089}, "X1PAREDU": {"pct_missing": 0.19}},
        {"X1PAREDU": {"pct_missing": 20.0}, "X1SES": {"pct_missing": 19.99}},
        {"X1PAREDU": {"pct_missing": "24.2"}, "X1SES": {"n_missing": 5000}, "X1X": 24.2},
        {"X1PAREDU": {"pct_missing": True}, "X1SES": {"pct_missing": float("nan")}},
        {"X1PAREDU": {"pct_missing": 2420.0}},
    ],
)
def test_no_rerun_line_unless_the_data_report_gives_a_variable_above_20_percent(summary) -> None:
    # The rule asks for the rerun only then, and sets the key to null otherwise.
    report = copy.deepcopy(REPORT)
    report["missingness_summary"] = summary
    for results in (_results(), _results(sensitivity_analysis=None)):
        record = _record(results=results, report=report)
        assert record["rerun_without_high_missingness"]["variables_above_20_percent"] == []
        assert record["rerun_without_high_missingness"]["without_record"] is False
        assert "rerun" not in ua.unrecorded_analyses_block(record)
    record = ua.unrecorded_analyses(copy.deepcopy(SPEC), copy.deepcopy(RESULTS))   # no data report at all
    assert record["rerun_without_high_missingness"]["without_record"] is False


def test_the_rerun_line_names_adjustment_variables_in_the_adjustment_sets_order() -> None:
    report = copy.deepcopy(REPORT)
    report["missingness_summary"] = {
        "X1STUEDEXPCT": {"pct_missing": 20.01}, "X1SES": {"pct_missing": 100.0}, "X1SEX": {"pct_missing": 3},
    }
    block = ua.unrecorded_analyses_block(_record(report=report))
    assert "the data report gives more than 20% missing for X1SES, X1STUEDEXPCT." in block


def test_indicator_columns_count_for_their_variable_once() -> None:
    # dev round 94's data report lists every indicator column of two variables.
    report = copy.deepcopy(REPORT)
    report["missingness_summary"] = {
        "X1PAREDU_Associate's degree": {"pct_missing": 24.17},
        "X1PAREDU_Bachelor's degree": {"pct_missing": 24.17},
        "X1STUEDEXPCT_Start a Master's degree": {"pct_missing": 27.36},
        "X1STUEDEXPCT_Start an Associate's degree": {"pct_missing": 27.36},
        "X1SEX_Male": {"pct_missing": 0.0},
    }
    record = _record(report=report)
    assert record["rerun_without_high_missingness"]["variables_above_20_percent"] == ["X1PAREDU", "X1STUEDEXPCT"]
    assert "more than 20% missing for X1PAREDU, X1STUEDEXPCT." in ua.unrecorded_analyses_block(record)
    # A name that only begins like a variable is not its column.
    report["missingness_summary"] = {"X1SESQ5": {"pct_missing": 40.0}}
    assert _record(report=report)["rerun_without_high_missingness"]["variables_above_20_percent"] == []


def test_a_listed_variable_is_judged_by_its_own_figure_only() -> None:
    # X1SES_U is another variable, not a column of X1SES: with X1SES itself in
    # the report at 8.9%, nothing says X1SES is above 20%.
    report = copy.deepcopy(REPORT)
    report["missingness_summary"] = {"X1SES": {"pct_missing": 8.9}, "X1SES_U": {"pct_missing": 31.0}}
    record = _record(report=report)
    assert record["rerun_without_high_missingness"]["variables_above_20_percent"] == []
    assert "rerun" not in ua.unrecorded_analyses_block(record)
    report["missingness_summary"] = {
        "X1SEX": {"pct_missing": 0.0}, "X1SEX_missing_flag": {"pct_missing": 31.0},
        "X1PAREDU": {"pct_missing": 24.17}, "X1PAREDU_Bachelor's degree": {"pct_missing": 0.0},
    }
    assert _record(report=report)["rerun_without_high_missingness"]["variables_above_20_percent"] == ["X1PAREDU"]
    # A listed variable without a figure is not above anything, whatever its columns say.
    report["missingness_summary"] = {"X1SES": {"n_missing": 12}, "X1SES_low": {"pct_missing": 31.0}}
    assert _record(report=report)["rerun_without_high_missingness"]["variables_above_20_percent"] == []


def test_a_variable_outside_the_adjustment_set_asks_for_no_rerun() -> None:
    # dev round 93's x1mtheff_itr: the treatment and a sensitivity-set variable
    # are above 20%, no adjustment variable is.
    report = copy.deepcopy(REPORT)
    report["missingness_summary"] = {"X1MTHEFF": {"pct_missing": 33.97}, "X1MTHINT": {"pct_missing": 20.67}}
    record = _record(report=report)
    assert record["rerun_without_high_missingness"]["without_record"] is False
    assert "rerun" not in ua.unrecorded_analyses_block(record)
    spec = copy.deepcopy(SPEC)
    spec.pop("adjustment_set")
    assert _record(spec=spec)["rerun_without_high_missingness"]["without_record"] is False


def test_a_long_list_of_variables_is_cut_in_the_block_and_kept_in_the_record() -> None:
    report = copy.deepcopy(REPORT)
    report["missingness_summary"] = {name: {"pct_missing": 27.36} for name in SPEC["adjustment_set"]}
    record = _record(report=report)
    assert record["rerun_without_high_missingness"]["variables_above_20_percent"] == SPEC["adjustment_set"]
    block = ua.unrecorded_analyses_block(record)
    assert "more than 20% missing for X1SES, X1TXMTSCOR, X1SEX, X1RACE, X1PAREDU and 3 more." in block
    report["missingness_summary"] = {name: {"pct_missing": 30} for name in SPEC["adjustment_set"][:5]}
    assert "for X1SES, X1TXMTSCOR, X1SEX, X1RACE, X1PAREDU." in ua.unrecorded_analyses_block(_record(report=report))


@pytest.mark.parametrize("task", ["causal_soo", "causal_did", "prediction", "psychometrics", "", None])
def test_another_task_type_gets_no_block(task) -> None:
    spec = copy.deepcopy(SPEC)
    spec["task_type"] = task
    record = _record(spec=spec)
    assert record["applies"] is False
    assert ua.unrecorded_analyses_block(record) == ""


@pytest.mark.parametrize("results", [None, {}, {"estimates": None}, {"estimates": []}, "x"])
def test_without_estimates_nothing_is_said(results) -> None:
    record = ua.unrecorded_analyses(copy.deepcopy(SPEC), results, copy.deepcopy(REPORT))
    assert record["applies"] is False
    assert record["methods_without_estimate"] == []
    assert ua.unrecorded_analyses_block(record) == ""
    assert ua.unrecorded_analyses(None, copy.deepcopy(RESULTS), copy.deepcopy(REPORT))["applies"] is False


def test_a_study_whose_results_hold_everything_gets_no_block() -> None:
    results = _results(sensitivity_analysis={"excluded_variables": ["X1PAREDU"]})
    for method in ("M2", "M3", "M4", "M5"):
        results["estimates"][method] = {"ate": 0.05}
    spec = copy.deepcopy(SPEC)
    spec["sensitivity_adjustment_set"] = []
    record = _record(spec=spec, results=results)
    assert record["applies"] is True
    assert ua.unrecorded_analyses_block(record) == ""
    assert ua.unrecorded_analyses_block(None) == ""


def test_the_inputs_are_not_changed() -> None:
    spec, results, report = copy.deepcopy(SPEC), copy.deepcopy(RESULTS), copy.deepcopy(REPORT)
    ua.unrecorded_analyses_block(ua.unrecorded_analyses(spec, results, report))
    assert spec == SPEC and results == RESULTS and report == REPORT


def test_the_record_file_holds_the_comparison_and_the_text(tmp_path: Path) -> None:
    record = _record()
    path = ua.write_unrecorded_analyses(tmp_path, record, block=BLOCK)
    assert path.name == ua.FILE_NAME
    written = json.loads(path.read_text(encoding="utf-8"))
    assert written["block"] == BLOCK
    assert written["methods_without_estimate"] == record["methods_without_estimate"]
    assert "error" not in written
    # A later cycle with nothing to say replaces the file.
    empty = ua.unrecorded_analyses({"task_type": "prediction"}, {})
    ua.write_unrecorded_analyses(tmp_path, empty, block="", error="x")
    written = json.loads(path.read_text(encoding="utf-8"))
    assert written["applies"] is False and written["block"] == "" and written["error"] == "x"


# --- the Writer shows the block after its key table, in every section ----------------

def _writer_stub(tmp_path: Path, spec: dict) -> SimpleNamespace:
    return SimpleNamespace(
        ctx=SimpleNamespace(
            output_dir=str(tmp_path), log=[], errors=[],
            research_spec=copy.deepcopy(spec), locked_research_spec={},
        ),
        agent_name="writer",
    )


def test_the_writer_shows_the_block_after_the_key_table(tmp_path: Path) -> None:
    from src.agents.writer import Writer

    stub = _writer_stub(tmp_path, SPEC)
    block = Writer._write_numbers_tex(stub, copy.deepcopy(REPORT), copy.deepcopy(RESULTS))
    assert stub.ctx.errors == []
    assert block.endswith(BLOCK)
    assert block.index("## Verified numbers") < block.index(ua.HEADING)
    assert block.count(ua.HEADING) == 1
    written = json.loads((tmp_path / ua.FILE_NAME).read_text(encoding="utf-8"))
    assert written["block"] == BLOCK
    assert (tmp_path / "numbers.tex").is_file()


def test_every_sections_table_carries_the_block(tmp_path: Path) -> None:
    from src.agents.writer import Writer

    stub = _writer_stub(tmp_path, SPEC)
    Writer._write_numbers_tex(stub, copy.deepcopy(REPORT), copy.deepcopy(RESULTS))
    stub._section_key_filter = lambda name, entries: entries
    for section in ("Methods", "Results", "Discussion"):
        block, _ = Writer._section_numbers_block(stub, section, stub._numbers_entries)
        assert block.endswith(BLOCK), section
        assert block.count(ua.HEADING) == 1


def test_a_run_of_another_task_type_is_shown_no_block_and_the_file_says_so(tmp_path: Path) -> None:
    from src.agents.writer import Writer

    before = _writer_stub(tmp_path, SPEC)
    Writer._write_numbers_tex(before, copy.deepcopy(REPORT), copy.deepcopy(RESULTS))  # an earlier cycle
    spec = copy.deepcopy(SPEC)
    spec["task_type"] = "causal_soo"
    stub = _writer_stub(tmp_path, spec)
    block = Writer._write_numbers_tex(stub, copy.deepcopy(REPORT), copy.deepcopy(RESULTS))
    assert ua.HEADING not in block
    assert stub._unrecorded_block == ""
    written = json.loads((tmp_path / ua.FILE_NAME).read_text(encoding="utf-8"))
    assert written["applies"] is False and written["block"] == ""
    stub._section_key_filter = lambda name, entries: entries
    section, _ = Writer._section_numbers_block(stub, "Results", stub._numbers_entries)
    assert ua.HEADING not in section


def test_the_key_table_is_what_it_was(tmp_path: Path) -> None:
    from src.agents.writer import Writer

    with_spec = _writer_stub(tmp_path / "a", SPEC)
    without = _writer_stub(tmp_path / "b", {})
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    shown = Writer._write_numbers_tex(with_spec, copy.deepcopy(REPORT), copy.deepcopy(RESULTS))
    plain = Writer._write_numbers_tex(without, copy.deepcopy(REPORT), copy.deepcopy(RESULTS))
    assert shown == plain + "\n\n" + BLOCK
    assert (tmp_path / "a" / "numbers.tex").read_text() == (tmp_path / "b" / "numbers.tex").read_text()


def test_a_failure_to_build_the_list_costs_no_paper(tmp_path: Path, monkeypatch) -> None:
    from src.agents.writer import Writer

    def broken(*args, **kwargs):
        raise RuntimeError("boom")

    earlier = _writer_stub(tmp_path, SPEC)
    Writer._write_numbers_tex(earlier, copy.deepcopy(REPORT), copy.deepcopy(RESULTS))  # an earlier cycle
    assert json.loads((tmp_path / ua.FILE_NAME).read_text(encoding="utf-8"))["block"] == BLOCK
    monkeypatch.setattr(ua, "unrecorded_analyses", broken)
    stub = _writer_stub(tmp_path, SPEC)
    block = Writer._write_numbers_tex(stub, copy.deepcopy(REPORT), copy.deepcopy(RESULTS))
    assert "## Verified numbers" in block and ua.HEADING not in block
    assert stub._unrecorded_block == ""
    assert stub.ctx.errors == ["Writer could not list the analyses without a record: boom"]
    # The earlier cycle's text does not stay in the record: no block was shown.
    written = json.loads((tmp_path / ua.FILE_NAME).read_text(encoding="utf-8"))
    assert written == {**ua.empty_record(), "block": "", "error": "boom"}
