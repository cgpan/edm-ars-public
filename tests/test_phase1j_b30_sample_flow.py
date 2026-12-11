"""Batch 30: the sample flow says who is analysed, and why the others are not.

Until this batch the flow's outcome stage held the Data Engineer's analytic n
whenever no outcome count was recorded, and the treatment stage repeated it.
With the treatment rule the analytic n is the count of students with an
outcome AND a treatment value, so the old derivation would print that count
as the number of students with an observed outcome (14,042 for 17,335) and
would book the 3,293 students with no treatment value under "left out for a
missing outcome or for another reason".

The host has counted both groups from its own extraction
(data_manifest.json, treatment_facts). The flow takes those two counts,
computes what each stage leaves out, and carries the reasons with their
numbers; the code-written sample-flow sentence says them, each number by its
own key.
"""
from __future__ import annotations

FACTS = {
    "schema": "treatment-facts/1",
    "countable": True,
    "treatment_variable": "X1MTHEFF",
    "source_column": "X1MTHEFF",
    "outcome_variable": "X4EVRATNDCLG",
    "n_rows": 23503,
    "n_with_outcome": 17335,
    "n_with_outcome_and_treatment_value": 14042,
    "n_with_outcome_no_treatment_value": 3293,
    "no_treatment_value_by_reason": [
        # The codebook's general words for each code, as the extraction of
        # the public-use file gives them (src.data_extraction.RESERVED_CODE_WORDS).
        {"code": "-9", "n": 391, "label": "missing"},
        {"code": "-8", "n": 1426, "label": "unit non-response"},
        {"code": "-7", "n": 1476, "label": "item legitimate skip or not applicable"},
    ],
    "arms": {"known": True, "median": 0.1, "n_treated": 8247, "n_control": 5795},
}
# The Data Engineer's own figure for the extract is deliberately another
# number here: with the host's count the flow takes the host's.
REPORT = {"original_n": 23000, "analytic_n": 14042, "n_train": 11233, "n_test": 2809}
SPEC = {"task_type": "causal_itr"}
BASE = "results.participant_flow.stages."


def _flow(host=FACTS, report=REPORT):
    from src.participant_flow import build_participant_flow

    return build_participant_flow(dict(report), {}, spec=SPEC, host_treatment_facts=host)


def test_the_two_stages_take_the_hosts_counts_and_what_each_leaves_out() -> None:
    from src.participant_flow import HOST_COUNT_SOURCE, check_flow

    flow = _flow()
    outcome = flow["stages"]["outcome_observed"]
    treatment = flow["stages"]["treatment_observed"]
    assert (flow["stages"]["extract"]["n"], flow["stages"]["extract"]["source"]) == (23503, HOST_COUNT_SOURCE)
    assert (outcome["n"], outcome["dropped"], outcome["source"]) == (17335, 6168, HOST_COUNT_SOURCE)
    assert (treatment["n"], treatment["dropped"], treatment["source"]) == (14042, 3293, HOST_COUNT_SOURCE)
    # Each code with its words, the larger reason first.
    assert treatment["dropped_by_reason"] == [
        {"reason": "item legitimate skip or not applicable", "n": 1476},
        {"reason": "unit non-response", "n": 1426},
        {"reason": "missing", "n": 391},
    ]
    # Two codes with the same words are one reason.
    same_words = dict(
        FACTS,
        no_treatment_value_by_reason=[
            {"code": "-9", "n": 391, "label": "no response"},
            {"code": "-8", "n": 1426, "label": "no response"},
            {"code": "-7", "n": 1476, "label": "not asked"},
        ],
    )
    assert _flow(host=same_words)["stages"]["treatment_observed"]["dropped_by_reason"] == [
        {"reason": "no response", "n": 1817},
        {"reason": "not asked", "n": 1476},
    ]
    keys = flow["keys"]
    assert keys["participant_flow.outcome_observed.n"] == 17335
    assert keys["participant_flow.outcome_observed.dropped"] == 6168
    assert keys["participant_flow.treatment_observed.n"] == 14042
    assert keys["participant_flow.treatment_observed.dropped"] == 3293
    # The stages add up: the flow's own check finds nothing.
    assert [finding for finding in check_flow(flow) if finding.get("severity") == "critical"] == []


def test_without_the_hosts_count_the_flow_is_derived_as_before() -> None:
    from src.participant_flow import build_participant_flow

    before = build_participant_flow(dict(REPORT), {}, spec=SPEC)
    assert _flow(host={"countable": False, "why_not": "x"}) == before
    # As the code before this batch derived it, field by field: the extract
    # from the data report, and both stages from its analytic n.
    stages = before["stages"]
    assert (stages["extract"]["n"], stages["extract"]["source"]) == (23000, "data_report.original_n")
    outcome = stages["outcome_observed"]
    assert (outcome["n"], outcome["dropped"]) == (14042, 23000 - 14042)
    assert outcome["source"] == "data_report.analytic_n (defined on a non-missing outcome)"
    treatment = stages["treatment_observed"]
    assert treatment["n"] == 14042 and "dropped" not in treatment and "dropped_by_reason" not in treatment
    assert treatment["source"].startswith("data_report.analytic_n (treatment assumed complete")


def test_reasons_that_do_not_add_up_are_not_given() -> None:
    from src.participant_flow import host_counts

    broken = dict(FACTS, no_treatment_value_by_reason=[{"code": "-7", "n": 1476, "label": "x"}])
    assert host_counts(broken)["reasons"] == []
    assert host_counts(None) is None
    assert host_counts(dict(FACTS, n_with_outcome_and_treatment_value=20000)) is None
    # A code with no words in the registry is named by its code.
    coded = dict(
        FACTS,
        n_with_outcome_and_treatment_value=16487,
        no_treatment_value_by_reason=[{"code": "-8", "n": 848, "label": None}],
    )
    assert host_counts(coded)["reasons"] == [{"reason": "reserved code -8", "n": 848}]


def _sentence(flow):
    from src.fact_sheet import build_fact_sheet, sample_flow_sentence

    results = {"participant_flow": flow}
    facts = {fact.id: fact for fact in build_fact_sheet(results, dict(REPORT))}
    return sample_flow_sentence(results, facts), facts


def test_the_code_written_sentence_says_who_is_analysed_and_why_the_others_are_not() -> None:
    sentence, facts = _sentence(_flow())
    assert sentence == (
        "Of the \\val{" + BASE + "extract.n} students in the extract, \\val{" + BASE
        + "outcome_observed.n} had an observed outcome; \\val{" + BASE
        + "treatment_observed.n} of them had a value of the treatment variable; "
        "the other \\val{" + BASE + "treatment_observed.dropped} had none (\\val{" + BASE
        + "treatment_observed.dropped_by_reason.0.n}: item legitimate skip or not applicable; \\val{"
        + BASE + "treatment_observed.dropped_by_reason.1.n}: unit non-response; \\val{" + BASE
        + "treatment_observed.dropped_by_reason.2.n}: missing); "
        "the sample was split into \\val{" + BASE + "split.train} training and \\val{" + BASE
        + "split.test} test students."
    )
    # Each number of the sentence is a key of the run with its value.
    for key, value in (
        ("extract.n", 23503), ("outcome_observed.n", 17335), ("treatment_observed.n", 14042),
        ("treatment_observed.dropped", 3293),
        ("treatment_observed.dropped_by_reason.0.n", 1476),
        ("treatment_observed.dropped_by_reason.1.n", 1426),
        ("treatment_observed.dropped_by_reason.2.n", 391),
    ):
        assert facts[BASE + key].value == value, key


def test_the_sentence_never_calls_a_student_analysed_who_was_left_out_for_a_covariate() -> None:
    """A complete-case sample, which the locked AP/IB spec declares.

    The first cut said "N of them had a value of the treatment variable and
    are analysed" and then split a smaller sample; the students left out for
    a covariate were never mentioned.
    """
    report = dict(REPORT, analytic_n=11473, n_train=9178, n_test=2295, rows_dropped_missing_covariates=2569)
    sentence, facts = _sentence(_flow(report=report))
    assert "and are analysed" not in sentence
    assert (
        "\\val{" + BASE + "covariates_complete.n} remained after \\val{" + BASE
        + "covariates_complete.dropped} students with a covariate that has no value were left out"
    ) in sentence
    assert facts[BASE + "covariates_complete.n"].value == 11473
    assert facts[BASE + "covariates_complete.dropped"].value == 2569
    # Without such a drop the clause is not there.
    plain, _facts = _sentence(_flow())
    assert "covariate that has no value" not in plain


def test_a_report_that_says_complete_case_in_words_gets_the_same_clause() -> None:
    """The flow took another branch for such a report and recorded no count.

    The sentence then went from the students with a treatment value to a
    split of fewer, with no word on the difference. With the host's count as
    the stage before, the difference is counted: these students had an
    outcome and a treatment value and lacked a covariate.
    """
    report = dict(
        REPORT, analytic_n=11473, n_train=9178, n_test=2295, rows_dropped_missing_covariates=2569,
        missingness_summary={"X1SES": {"pct_missing": 8.8, "imputation_method": "complete-case deletion"}},
    )
    flow = _flow(report=report)
    stage = flow["stages"]["covariates_complete"]
    assert (stage["n"], stage["dropped"]) == (11473, 2569)
    assert "had an outcome and a treatment value by the host's count" in stage["note"]
    sentence, facts = _sentence(flow)
    assert "students with a covariate that has no value were left out" in sentence
    assert facts[BASE + "covariates_complete.dropped"].value == 2569
    # Without the host's count that branch is as it was: no count is made up.
    plain = _flow(host=None, report=report)["stages"]["covariates_complete"]
    assert plain["n"] == 11473 and "dropped" not in plain


def test_the_key_table_says_what_the_numbers_of_the_two_stages_count() -> None:
    """By its path a key of the treatment stage read "treated" and one of the
    outcome stage "analytic sample": 14,042 students with a treatment value
    are not the treated arm, and 17,335 with an outcome are not the analysed."""
    from src import numbers as numbers_mod
    from src.fact_position import _host_flow_note, describes_overrides

    flow = _flow()
    results = {"participant_flow": flow}
    entries = numbers_mod.inventory(results, dict(REPORT))
    words = describes_overrides(entries, results, dict(REPORT))
    for leaf in ("outcome_observed.n", "outcome_observed.dropped"):
        assert words[BASE + leaf] == "the extract", leaf
    for leaf in (
        "treatment_observed.n", "treatment_observed.dropped",
        "treatment_observed.dropped_by_reason.0.n", "treatment_observed.dropped_by_reason.1.n",
        "treatment_observed.dropped_by_reason.2.n",
    ):
        assert words[BASE + leaf] == "students with an observed outcome", leaf
    # The extract's own size is the host's count too, whatever the data
    # report gave (23,000 here), and it is not "the analytic sample".
    assert words[BASE + "extract.n"] == "the extract"
    # The students left out for a covariate are counted from the students
    # with a treatment value; they are no part of the analytic sample.
    short = dict(REPORT, analytic_n=11473, n_train=9178, n_test=2295, rows_dropped_missing_covariates=2569)
    short_results = {"participant_flow": _flow(report=short)}
    short_words = describes_overrides(numbers_mod.inventory(short_results, dict(short)), short_results, dict(short))
    assert short_words[BASE + "covariates_complete.dropped"] == "students with a treatment value"
    assert short_words.get(BASE + "covariates_complete.n") != "students with a treatment value"
    # The flat copies of the same numbers say the same, in both columns.
    flat = "results.participant_flow.keys.participant_flow."
    assert words[flat + "treatment_observed.n"] == "students with an observed outcome"
    assert words[flat + "outcome_observed.n"] == "the extract"
    roots = {"results": results, "data_report": dict(REPORT)}
    note = _host_flow_note(
        roots, ("results", "participant_flow", "keys", "participant_flow.treatment_observed.dropped")
    )
    assert "not lost for a missing outcome" in note
    # A flow the host did not count gets none of these words.
    plain = {"participant_flow": _flow(host=None)}
    plain_words = describes_overrides(numbers_mod.inventory(plain, dict(REPORT)), plain, dict(REPORT))
    assert BASE + "treatment_observed.n" not in plain_words


def test_the_sentence_is_as_before_where_the_host_gave_no_count() -> None:
    sentence, _facts = _sentence(_flow(host=None))
    assert "had a value of the treatment variable" not in sentence
    assert "remained after data preparation, which excludes students with a missing outcome" in sentence


def test_each_number_of_the_two_stages_says_what_it_counts() -> None:
    from src.fact_position import _host_flow_note

    flow = _flow()
    roots = {"results": {"participant_flow": flow}, "data_report": dict(REPORT)}
    path = ("results", "participant_flow", "stages")

    def note(*leaf):
        return _host_flow_note(roots, path + leaf)

    assert note("outcome_observed", "n") == "students of the extract with an observed outcome, counted by the host"
    assert "no outcome value" in note("outcome_observed", "dropped")
    assert "have a treatment value" in note("treatment_observed", "n")
    assert "not lost for a missing outcome" in note("treatment_observed", "dropped")
    assert note("treatment_observed", "dropped_by_reason", "1", "n") == (
        "of the students with no treatment value: unit non-response"
    )
    # Nothing is said of a flow the host did not count.
    plain = {"results": {"participant_flow": _flow(host=None)}, "data_report": dict(REPORT)}
    assert _host_flow_note(plain, path + ("outcome_observed", "n")) == ""
    assert _host_flow_note(plain, path + ("treatment_observed", "dropped")) == ""


def test_the_orchestrator_hands_the_manifests_count_to_the_flow(tmp_path) -> None:
    import json

    from src.context import PipelineContext
    from src.orchestrator import Orchestrator

    orch = object.__new__(Orchestrator)
    orch.ctx = PipelineContext(dataset_name="hsls09_public", raw_data_path="", output_dir=str(tmp_path))
    assert orch._host_treatment_facts() is None  # no manifest
    (tmp_path / "data_manifest.json").write_text(json.dumps({"columns": {}}), encoding="utf-8")
    assert orch._host_treatment_facts() is None  # a manifest of a run that is not causal
    (tmp_path / "data_manifest.json").write_text(
        json.dumps({"columns": {}, "treatment_facts": FACTS}), encoding="utf-8"
    )
    assert orch._host_treatment_facts() == FACTS
