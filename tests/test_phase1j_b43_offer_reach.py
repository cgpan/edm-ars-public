"""Phase 1j batch 43: the causes of dev round 109's stops.

1. "the maximum control weight is 12.29" was never offered
   results.estimates.M3.max_weight, for two reasons: the key's word "max" was
   matched only by "max", and a member's key (M3's) was offered only when the
   sentence named "M3"; the sentence named the estimator as
   "inverse-probability weighting". A key word is now matched by its plural
   and by the long forms of WORD_FORMS, and a statistic only one member of
   the run has needs no member named; a statistic any estimator can report
   (ESTIMATE_STATISTICS) or several members have still does.
2. "the propensity clipped to the interval from 0.01 to 0.99" went to the
   Writer and came back as "a bounded interval": a setting's interval is now
   a rule, kept as typed.
3. The kept caliper 0.0279 was recorded as differing from the trimming bound
   .95; it is the record's caliper_used (printed 0.03). The verdict compares
   each scale at its own precision.
4. A revision cycle wrote train_X.csv again after the collinearity guard, and
   the guard did not run on it (22 of 26); it now runs before every Analyst
   run of a revision cycle, as before the first analysis, and not right after
   the data stage, where the host rewrites none of its files (the host's
   self-test, batch 31).
"""
from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest

from src import number_keys as K


def _entry(rendered: str, value: float, kind: str = "general") -> dict:
    return {"kind": kind, "label": "", "rendered": rendered, "value": value}


ENTRIES = {
    "results.estimates.M1.point_estimate": _entry("0.03", 0.03),
    "results.estimates.M2.point_estimate": _entry("0.03", 0.03),
    "results.estimates.M3.point_estimate": _entry("0.03", 0.03),
    "results.estimates.M1.se": _entry("0.01", 0.01),
    "results.estimates.M2.se": _entry("0.01", 0.01),
    "results.estimates.M3.se": _entry("0.01", 0.01),
    "results.estimates.M3.max_weight": _entry("12.29", 12.29),
    "results.estimates.M2.caliper_used": _entry("0.03", 0.03),
    "results.engine.population.propensity_bound": _entry(".95", 0.95, "bounded"),
    "results.diagnostics.vif_threshold": _entry("10", 10.0, "bounded"),
}

#: The shape of the treatment-rule runs (the batch's review): only M1 has the
#: headline statistics; the other members have statistics of their own.
TREATMENT_RULE_ENTRIES = {
    "results.estimates.M1.se": _entry("0.01", 0.01),
    "results.estimates.M1.att": _entry("0.03", 0.03),
    "results.estimates.M1.ci_lower": _entry("0.02", 0.02),
    "results.estimates.M2.value_gain": _entry("0.05", 0.05),
    "results.estimates.M3.policy_value": _entry("0.61", 0.61),
}

IPW = (
    "Inverse-probability weighting uses ATT weights, with treated students weighted one and "
    "control students weighted $e(X)/(1-e(X))$; the maximum control weight is 12.29 and the "
    "control effective sample size is 4,000."
)


def _offer(sentence: str, number: str, entries: dict | None = None) -> list[str]:
    at = sentence.rfind(number)
    return [item["key"] for item in K.offered_keys(sentence, at, at + len(number), entries or ENTRIES)["offered"]]


def test_the_maximum_weight_is_offered_its_key() -> None:
    assert _offer(IPW, "12.29") == ["results.estimates.M3.max_weight"]


def test_a_statistic_several_members_have_still_needs_its_member_named() -> None:
    # "SE" names the key word "se" (the review: "standard error" never did).
    assert _offer("The SE is 0.01 for the matched estimate.", "0.01") == []


def test_an_estimate_statistic_of_one_member_still_needs_its_member_named() -> None:
    sentence = "For the policy tree, the bootstrap SE of the value gain is 0.01."
    assert _offer(sentence, "0.01", TREATMENT_RULE_ENTRIES) == []


def test_a_statistic_outside_the_list_that_two_members_hold_still_needs_its_member_named() -> None:
    # The shared branch, apart from the closed list (the batch's second look).
    entries = dict(ENTRIES)
    entries["results.estimates.M2.max_weight"] = _entry("12.29", 12.29)
    assert _offer(IPW, "12.29", entries) == []


def test_a_sentence_naming_another_member_is_not_offered_this_ones_key() -> None:
    sentence = "M2 reaches a maximum weight of 12.29 in the matched sample."
    assert _offer(sentence, "12.29") == []


@pytest.mark.parametrize(
    "word,token,expected",
    [
        ("max", "maximum", True),
        ("min", "minimum", True),
        ("weight", "weights", True),
        ("probability", "probabilities", True),
        ("clip", "clipped", False),
        ("weight", "weighted", False),
        ("min", "minutes", False),
        ("min", "mind", False),
        ("min", "mining", False),
        ("mean", "meaning", False),
        ("stat", "stated", False),
        ("se", "sex", False),
        ("rate", "ratio", False),
        # "-es" only after s, x, z, ch, sh on a word of four letters or more
        # (the batch's second look).
        ("class", "classes", True),
        ("match", "matches", True),
        ("se", "sees", False),
        ("stat", "states", False),
        ("pos", "poses", False),
    ],
)
def test_a_key_word_is_matched_by_its_plural_and_long_forms_only(word: str, token: str, expected: bool) -> None:
    assert K.word_matches(word, token) is expected


CLIP = "A causal forest estimates the ATT through a cross-fitted augmented score, with the propensity clipped to the interval from 0.01 to 0.99."


@pytest.mark.parametrize("number", ["0.01", "0.99"])
def test_a_settings_interval_is_a_rule(number: str) -> None:
    at = CLIP.rfind(number)
    assert K.number_role(CLIP, at, at + len(number)) == "rule"


@pytest.mark.parametrize(
    "sentence,number",
    [
        ("Between 0.20 and 0.40 of the sample reported a plan.", "0.40"),
        ("The analysis was restricted to 2855 students with a score.", "2855"),
    ],
)
def test_a_range_or_a_restriction_without_a_setting_word_stays_observed(sentence: str, number: str) -> None:
    at = sentence.rfind(number)
    assert K.number_role(sentence, at, at + len(number)) == "observed"


CALIPER = "Matched pairs are formed within a caliper of 0.0279 on the propensity scale."


def _verdict(sentence: str, number: str) -> tuple[str, list[str]]:
    at = sentence.rfind(number)
    offer = K.offered_keys(sentence, at, at + len(number), ENTRIES)
    named = K.named_rule_keys(sentence, at, at + len(number), ENTRIES)
    return K.rule_number_verdict(number, offer, named)[0], [item["key"] for item in named]


def test_the_kept_caliper_is_read_against_the_caliper_and_does_not_differ() -> None:
    verdict, named = _verdict(CALIPER, "0.0279")
    assert named == ["results.estimates.M2.caliper_used"]
    assert verdict != "differs"


def test_a_threshold_that_truly_differs_still_differs() -> None:
    verdict, _named = _verdict("Treated students with a propensity bound above 0.90 were trimmed.", "0.90")
    assert verdict == "differs"


def test_a_coarse_print_does_not_hide_a_true_difference() -> None:
    # The review's constructed case: a rule key printed with no decimal place.
    verdict, named = _verdict("The VIF threshold of 0.30 was applied to every column.", "0.30")
    assert named == ["results.diagnostics.vif_threshold"]
    assert verdict == "differs"


def _revision_host(tmp_path: Path):
    from src.config import load_config
    from src.context import PipelineContext
    from src.orchestrator import Orchestrator
    from tests.test_phase1j_b31_design_check import _spec, _write_design

    config_path = str(Path(__file__).parent.parent / "config.yaml")
    ctx = PipelineContext(
        dataset_name="hsls09_public", raw_data_path="data/raw/nonexistent.csv", output_dir=str(tmp_path)
    )
    orch = Orchestrator(ctx, load_config(config_path), config_path=config_path)
    orch.findings_memory = MagicMock()
    orch.ctx.research_spec = _spec("causal_soo")
    orch.ctx.revision_cycle = 1

    def data_stage(**_kwargs):
        _write_design(tmp_path)
        return {"validation_passed": True, "analytic_n": 1200, "n_train": 900, "n_test": 300}

    orch.data_engineer.run = data_stage
    # The second look: the order is pinned by the design the Analyst is
    # handed, read at the moment it is called.
    orch.analyst_saw = []

    def analyst(**_kwargs):
        orch.analyst_saw.append(_rank_with_intercept(tmp_path))
        return {"stub": True}

    orch.analyst.run = analyst
    orch._adopt_analysis_result = lambda result: result
    orch._declared_primary_retry = lambda result, *_args, **_kwargs: result
    return orch


def _rank_with_intercept(folder: Path) -> tuple[int, int]:
    design = pd.read_csv(folder / "train_X.csv")
    matrix = np.column_stack([np.ones(len(design))] + [design[name].astype(float).to_numpy() for name in design.columns])
    return int(np.linalg.matrix_rank(matrix)), matrix.shape[1]


def test_a_revision_cycles_design_passes_the_guard_before_its_analyst(tmp_path: Path) -> None:
    """Through _run_agent on the host as a run builds it: the data stage's
    files stay as written until the cycle's Analyst is about to read them."""
    from src.context import PipelineState

    orch = _revision_host(tmp_path)
    orch._run_agent("DataEngineer", revision_instructions="write the files again")
    assert orch.ctx.current_state != PipelineState.ABORTED, orch.ctx.terminal_reason
    rank, width = _rank_with_intercept(tmp_path)
    assert rank < width, "the host rewrote the data stage's design right after the data stage"
    orch._run_agent("Analyst", revision_instructions="fit again")
    assert len(orch.analyst_saw) == 1
    rank, width = orch.analyst_saw[0]
    assert rank == width, "the cycle's Analyst was handed a design the guard had not seen"
    report = json.loads((tmp_path / "collinearity_report.json").read_text(encoding="utf-8"))
    assert report["where"] == "revision cycle 1, before the Analyst"
    assert report["dropped"], "the guard dropped nothing from a design with three complete dummy groups"


def test_a_cycle_that_reruns_only_the_analyst_keeps_the_guards_record(tmp_path: Path) -> None:
    """The second look: a second run of the guard on the files it already
    guarded would drop nothing and say so, while its drops still stand."""
    orch = _revision_host(tmp_path)
    orch._run_agent("DataEngineer", revision_instructions="write the files again")
    orch._run_agent("Analyst", revision_instructions="fit again")
    before = (tmp_path / "collinearity_report.json").read_text(encoding="utf-8")
    orch.ctx.revision_cycle = 2
    orch._run_agent("Analyst", revision_instructions="fit once more")
    assert (tmp_path / "collinearity_report.json").read_text(encoding="utf-8") == before
    record = json.loads(before)
    assert record["dropped"] and record["where"] == "revision cycle 1, before the Analyst"
    assert any("its record stands" in str(entry.get("message")) for entry in orch.ctx.log)


def test_the_guards_record_keeps_its_earlier_runs(tmp_path: Path) -> None:
    from src.collinearity import check_and_repair
    from tests.test_phase1j_b31_design_check import _write_design

    _write_design(tmp_path)
    first = check_and_repair(str(tmp_path), protected=("X1MTHEFF_binary",), where="before the analysis")
    assert first is not None and first.dropped
    second = check_and_repair(str(tmp_path), protected=("X1MTHEFF_binary",), where="revision cycle 1, before the Analyst")
    assert second is not None and not second.dropped
    report = json.loads((tmp_path / "collinearity_report.json").read_text(encoding="utf-8"))
    assert report["where"] == "revision cycle 1, before the Analyst"
    assert [item["where"] for item in report["earlier"]] == ["before the analysis"]
    assert report["earlier"][0]["dropped"] == [item["column"] for item in first.dropped]
