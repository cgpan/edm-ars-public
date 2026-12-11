"""The fix trial (2026-11-11): the evaluation sample in Table 2's note.

The note of a treatment-rule paper's policy-value table took the evaluation
sample from the test split when M7 recorded no n of its own. The cross-fitted
value is computed on the whole evaluated sample, which the flow record holds
(dev round 94, ho_itr: the note said 3,686 and Figure 1 said 10,871).
"""
from __future__ import annotations

import pytest

from src import tables


def policy_note(m7: dict, results_extra: dict | None = None, data_report: dict | None = None) -> str:
    base = {"policy_value": 0.9625, "value_treat_all": 0.9667, "value_treat_none": 0.8448,
            "value_gain_vs_best_constant": -0.0042, "gain_ci_lower": -0.0078, "gain_ci_upper": -0.0019, "n_folds": 5}
    base.update(m7)
    results = {"estimates": {"M7": base}}
    results.update(results_extra or {})
    table = tables._build_policy_values(results, data_report if data_report is not None else {"n_test": 3686}, {}, "itr")
    assert table is not None
    return " ".join(table["notes"])


def flow(n, **stage) -> dict:
    return {"participant_flow": {"stages": {"evaluated": dict({"n": n, "applicable": True}, **stage)}}}


def test_the_flow_records_evaluated_n_comes_before_the_test_splits():
    note = policy_note({}, flow(10871))
    assert "Evaluation sample, n = 10{,}871." in note and "3{,}686" not in note


def test_the_methods_own_n_still_comes_first():
    assert "Evaluation sample, n = 13{,}925." in policy_note({"n": 13925}, flow(10871))
    assert "Evaluation sample, n = 12{,}000." in policy_note({"n_evaluated": 12000, "n": 13925}, flow(10871))


@pytest.mark.parametrize("extra", [
    None, {"participant_flow": None}, {"participant_flow": {"stages": {}}},
    flow(None), flow(0), flow(-5), flow(10871.5), flow("10871"), flow(True), flow(10871, applicable=False),
])
def test_without_a_usable_evaluated_n_the_note_is_as_before(extra):
    assert "Evaluation sample, n = 3{,}686." in policy_note({}, extra)


def test_with_no_count_anywhere_the_note_names_no_sample():
    assert "Evaluation sample" not in policy_note({}, None, data_report={})


def test_the_note_reads_a_flow_record_the_pipeline_itself_builds():
    """Not a hand-typed stage: the flow record as src.participant_flow builds it."""
    from src import participant_flow

    data_report = {"original_n": 23503, "analytic_n": 17335, "n_train": 13649, "n_test": 3686}
    results = {
        "analytic_n": 10871,
        "positivity_diagnostics": {"n_trimmed": 6464, "trim_thresholds": [0.05, 0.95]},
        "estimates": {"M7": {"policy_value": 0.9625, "value_treat_all": 0.9667, "value_treat_none": 0.8448,
                             "value_gain_vs_best_constant": -0.0042, "gain_ci_lower": -0.0078,
                             "gain_ci_upper": -0.0019, "n_folds": 5}},
    }
    results["participant_flow"] = participant_flow.build_participant_flow(data_report, results, task_type="causal_itr")
    assert results["participant_flow"]["stages"]["evaluated"]["n"] == 10871
    assert tables._flow_evaluated_count(results) == 10871
    table = tables._build_policy_values(results, data_report, {}, "itr")
    assert "Evaluation sample, n = 10{,}871." in " ".join(table["notes"])
