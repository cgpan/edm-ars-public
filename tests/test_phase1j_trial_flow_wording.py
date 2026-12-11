"""The fix trial (2026-11-11, class B): what the flow sentence calls its second number.

Code writes the sentence "Of the N students in the extract, M had an observed
outcome; ..." (src/fact_sheet.sample_flow_sentence). When the data report
records no outcome count, the flow record fills the outcome stage with the
Data Engineer's analytic n and says so in the stage's source. That n also
leaves out rows dropped for a missing treatment, so the sentence understated
the count of observed outcomes (x1mtheff_itr, dev round 94: "13,925 had an
observed outcome"; 17,335 had). The sentence now says what the record knows
about the number: data preparation kept it, and data preparation excludes a
missing outcome. No number and no key changes.
"""
from __future__ import annotations

import pytest

from src import fact_sheet

BASE = "results.participant_flow.stages."
ANALYTIC_SOURCE = "data_report.analytic_n (defined on a non-missing outcome)"
NEW_WORDS = "remained after data preparation, which excludes students with a missing outcome"


def results(source: str, **stages) -> dict:
    record = {
        "extract": {"n": 23503, "applicable": True, "source": "data_report.original_n"},
        "outcome_observed": {"n": 13925, "applicable": True, "source": source},
    }
    record.update(stages)
    return {"participant_flow": {"stages": record}}


def facts(*names: str) -> dict:
    return {BASE + name: object() for name in names}


def test_a_stage_filled_with_the_analytic_n_is_not_called_an_outcome_count():
    sentence = fact_sheet.sample_flow_sentence(results(ANALYTIC_SOURCE), facts("extract.n", "outcome_observed.n"))
    assert sentence == (
        "Of the \\val{" + BASE + "extract.n} students in the extract, \\val{" + BASE + "outcome_observed.n} "
        + NEW_WORDS + "."
    )
    assert "had an observed outcome" not in sentence


@pytest.mark.parametrize("source", [
    "data_report.outcome_observed_n", "data_report.n_outcome_observed", "results.n_outcome_observed", "recorded",
])
def test_a_recorded_outcome_count_reads_as_before(source):
    sentence = fact_sheet.sample_flow_sentence(results(source), facts("extract.n", "outcome_observed.n"))
    assert sentence == (
        "Of the \\val{" + BASE + "extract.n} students in the extract, \\val{" + BASE
        + "outcome_observed.n} had an observed outcome."
    )


@pytest.mark.parametrize("source", [None, 7, "", "not recorded", "the data_report.analytic_n"])
def test_any_other_source_reads_as_before(source):
    sentence = fact_sheet.sample_flow_sentence(results(source), facts("extract.n", "outcome_observed.n"))
    assert sentence.endswith("had an observed outcome.") and NEW_WORDS not in sentence


def test_the_rest_of_the_sentence_is_unchanged():
    stages = {
        "trimmed": {"n": 13925, "applicable": True},
        "split": {"n": 13925, "applicable": True, "train": 11166, "test": 2759},
    }
    names = ("extract.n", "outcome_observed.n", "trimmed.n", "split.train", "split.test")
    new = fact_sheet.sample_flow_sentence(results(ANALYTIC_SOURCE, **stages), facts(*names))
    old = fact_sheet.sample_flow_sentence(results("recorded", **stages), facts(*names))
    assert new.replace(NEW_WORDS, "had an observed outcome") == old
    assert new.count("\\val{") == old.count("\\val{") == 5
    assert "remained after students outside the propensity-score overlap region were trimmed" in new


def test_no_extract_count_or_no_outcome_stage_is_as_before():
    assert fact_sheet.sample_flow_sentence(results(ANALYTIC_SOURCE), facts("outcome_observed.n")) is None
    not_applicable = results(ANALYTIC_SOURCE)
    not_applicable["participant_flow"]["stages"]["outcome_observed"]["applicable"] = False
    assert fact_sheet.sample_flow_sentence(not_applicable, facts("extract.n", "outcome_observed.n")) is None


def flow_from_the_pipeline(data_report: dict, results: dict, task_type: str) -> tuple[dict, dict]:
    """The flow record as src.participant_flow builds it, and a fact for each count in it."""
    from src import participant_flow

    record = participant_flow.build_participant_flow(data_report, results, task_type=task_type)
    names = []
    for stage, content in record["stages"].items():
        for key in ("n", "train", "test"):
            if isinstance(content.get(key), int):
                names.append(stage + "." + key)
    return {"participant_flow": record}, facts(*names)


def test_a_flow_record_the_pipeline_builds_without_an_outcome_count():
    """The source text this fix reads is the one the pipeline writes: not hand-typed here."""
    data_report = {"original_n": 23503, "analytic_n": 13925, "n_train": 11166, "n_test": 2759}
    results, known = flow_from_the_pipeline(data_report, {"analytic_n": 13925}, "causal_itr")
    stage = results["participant_flow"]["stages"]["outcome_observed"]
    assert stage["n"] == 13925 and fact_sheet._stage_holds_the_analytic_n(stage)
    sentence = fact_sheet.sample_flow_sentence(results, known)
    assert sentence.startswith(
        "Of the \\val{" + BASE + "extract.n} students in the extract, \\val{" + BASE + "outcome_observed.n} "
        + NEW_WORDS)
    assert "had an observed outcome" not in sentence


def test_a_flow_record_the_pipeline_builds_with_an_outcome_count():
    data_report = {"original_n": 23503, "analytic_n": 13925, "outcome_observed_n": 17335,
                   "n_train": 11166, "n_test": 2759}
    results, known = flow_from_the_pipeline(data_report, {"analytic_n": 13925}, "causal_itr")
    stage = results["participant_flow"]["stages"]["outcome_observed"]
    assert stage["n"] == 17335 and not fact_sheet._stage_holds_the_analytic_n(stage)
    sentence = fact_sheet.sample_flow_sentence(results, known)
    assert "\\val{" + BASE + "outcome_observed.n} had an observed outcome" in sentence
    assert NEW_WORDS not in sentence


def test_the_wording_claims_nothing_about_exclusions_a_later_stage_makes():
    """The review's case: the analytic n still holds rows a later stage drops (a missing
    treatment). The sentence may not say every exclusion is behind it."""
    sentence = fact_sheet.sample_flow_sentence(results(ANALYTIC_SOURCE), facts("extract.n", "outcome_observed.n"))
    for claim in ("other missing", "required data", "complete", "all exclusions", "treatment"):
        assert claim not in sentence
