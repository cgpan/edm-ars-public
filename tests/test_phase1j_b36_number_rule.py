"""Phase 1j batch 36: the number rule, built to its reviewed design.

docs/number_rule_design.md (2026-11-17) and its review: the host marks each
unsupported number, offers only keys it can tie to the sentence, the Writer
picks a letter or "none" (and rewords for "none") or answers DELETE, and the
host writes the key. Host text and research questions are never deleted by
this rule; the loop goes on past what it cannot cut.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from src import finalize as F
from src.number_keys import key_words, number_role, offered_keys
from src.number_rewrite import (
    check_marks,
    mark_id,
    number_prompt,
    parse_number_reply,
    write_keys,
)


def _entry(rendered: str, value: float, kind: str = "general", label: str = "") -> dict:
    return {"rendered": rendered, "value": value, "kind": kind, "label": label or rendered}


FIT = {
    "results.measurement_results.P3_cfa.fit_rule.thresholds.cfi": _entry(".95", 0.95, label="CFI threshold"),
    "results.measurement_results.P3_cfa.fit_rule.thresholds.tli": _entry(".95", 0.95, label="TLI threshold"),
    "results.measurement_results.P3_cfa.fit_rule.thresholds.rmsea": _entry(".06", 0.06, label="RMSEA threshold"),
    "results.measurement_results.P3_cfa.fit.rmsea": _entry(".06", 0.06, label="RMSEA"),
    "results.measurement_results.P3_cfa.fit.cfi": _entry(".97", 0.97, label="CFI"),
}


def _span(sentence: str, needle: str, nth: int = 0) -> tuple[int, int]:
    start = -1
    for _ in range(nth + 1):
        start = sentence.index(needle, start + 1)
    return start, start + len(needle)


# -- which keys are offered ---------------------------------------------------

def test_a_threshold_is_offered_its_rule_key_not_the_observed_value_of_equal_size() -> None:
    sentence = "Fit is judged by CFI at or above .97 and RMSEA at or below .06."
    start, end = _span(sentence, ".06")
    record = offered_keys(sentence, start, end, FIT)
    assert record["role"] == "rule"
    assert [item["key"] for item in record["offered"]] == [
        "results.measurement_results.P3_cfa.fit_rule.thresholds.rmsea"
    ]


def test_an_observed_value_is_offered_its_own_key_not_the_rule() -> None:
    sentence = "The model reached an RMSEA of .06 on the test sample."
    start, end = _span(sentence, ".06")
    record = offered_keys(sentence, start, end, FIT)
    assert record["role"] == "observed"
    assert [item["key"] for item in record["offered"]] == [
        "results.measurement_results.P3_cfa.fit.rmsea"
    ]


def test_two_equal_numbers_each_get_the_key_named_nearest() -> None:
    sentence = (
        "against a comparative fit index of at least .95, a Tucker-Lewis index "
        "of at least .95, and an RMSEA of at most .06."
    )
    first = offered_keys(sentence, *_span(sentence, ".95", 0), FIT)
    second = offered_keys(sentence, *_span(sentence, ".95", 1), FIT)
    assert [i["key"] for i in first["offered"]] == [
        "results.measurement_results.P3_cfa.fit_rule.thresholds.cfi"
    ]
    assert [i["key"] for i in second["offered"]] == [
        "results.measurement_results.P3_cfa.fit_rule.thresholds.tli"
    ]


def test_a_key_the_sentence_does_not_name_is_never_offered() -> None:
    # Round 107: "The conventional threshold is an absolute standardized
    # difference of .10." Six keys print 0.1; none is the balance convention.
    entries = {
        "data_report.treatment.median": _entry("0.1", 0.1, label="treatment median"),
        "results.ipw_missingness.unweighted_att": _entry("0.1", 0.1, label="unweighted ATT"),
    }
    sentence = "The conventional threshold is an absolute standardized difference of .10."
    record = offered_keys(sentence, *_span(sentence, ".10"), entries)
    assert record["equal_value"] == 2
    assert record["offered"] == []


def test_a_typed_decimal_is_never_offered_a_count_or_a_grid_member() -> None:
    # Round 107's Rosenbaum grid: the grid's members print 1 (p-values, counts).
    entries = {
        "results.sensitivity.rosenbaum_gamma_critical": _entry("1", 1.0, kind="count"),
        "results.sensitivity.rosenbaum_gamma_grid.1.0": _entry("1", 1.0, kind="general"),
    }
    sentence = "Rosenbaum bounds give the factor; we evaluate the bound over a grid from 1.0 to 3.0."
    record = offered_keys(sentence, *_span(sentence, "1.0"), entries)
    assert record["offered"] == []


def test_a_key_of_one_group_is_never_offered() -> None:
    # p1j_r101 and r96: 0.95 sat beside "policy-value" and two subgroups'
    # policy values printed 0.95.
    entries = {
        "results.estimates.M7.subgroup_value_parity.X1SEX.Male.policy_value": _entry("0.95", 0.95),
    }
    sentence = "keeping students whose propensity lies between 0.05 and 0.95, applied before any policy-value computation."
    record = offered_keys(sentence, *_span(sentence, "0.95"), entries)
    assert record["offered"] == []


def test_a_superseded_key_is_never_offered() -> None:
    entries = {"results.positivity_diagnostics.trim_thresholds_upper": _entry(".95", 0.95)}
    sentence = "treated students whose propensity score exceeds .95 are trimmed."
    record = offered_keys(
        sentence, *_span(sentence, ".95"), entries,
        superseded=lambda key: key.startswith("results.positivity_diagnostics"),
    )
    assert record["offered"] == []


def test_the_e_value_is_offered_its_key_by_its_name() -> None:
    # Round 107's deleted sentence; the key prints 1.21.
    entries = {"results.sensitivity.e_value_point": _entry("1.21", 1.2078796488182784)}
    sentence = (
        "But the E-value is small: an unmeasured confounder associated with both the "
        "treatment and the outcome by a risk ratio of only about 1.21 would suffice "
        "to explain away the point estimate."
    )
    record = offered_keys(sentence, *_span(sentence, "1.21"), entries)
    assert [i["key"] for i in record["offered"]] == ["results.sensitivity.e_value_point"]


def test_key_words_and_roles() -> None:
    assert key_words("results.sensitivity.e_value_point") == ["evalue", "point"]
    assert key_words("results.measurement_results.P3_cfa.fit_rule.thresholds.tli_adequate") == ["tli", "adequate"]
    assert key_words("results.sensitivity.rosenbaum_gamma_grid.1.5") == []
    assert number_role("CFI at or above .95", 16, 19) == "rule"
    assert number_role("the .06 threshold", 4, 7) == "rule"
    assert number_role("an AUC of .81", 10, 13) == "observed"


# -- the Writer's reply --------------------------------------------------------

def test_delete_is_read_before_anything_else() -> None:
    assert parse_number_reply("DELETE", ["«na»"])["delete"] is True
    assert parse_number_reply("  delete. ", ["«na»"])["delete"] is True


def test_a_reply_picks_a_letter_or_none_per_mark() -> None:
    reply = parse_number_reply(
        'Here: {"choices": {"na": "a", "nb": "none"}, "sentence": "x «na» y."}',
        ["«na»", "«nb»"],
    )
    assert reply["error"] is None
    assert reply["choices"] == {"na": "A", "nb": "none"}
    assert reply["sentence"] == "x «na» y."
    bad = parse_number_reply('{"choices": {"na": "Z"}}', ["«na»"])
    assert bad["error"]


def test_a_reworded_sentence_keeps_its_keyed_marks_and_loses_its_none_marks() -> None:
    masked = "CFI at or above «na» and a drop of «nb» on every item."
    good = "CFI at or above «na» and a small drop on every item."
    assert check_marks(masked, good, ["na"], ["nb"]) == []
    kept_none = "CFI at or above «na» and a drop of «nb» on each item."
    assert check_marks(masked, kept_none, ["na"], ["nb"])
    lost_key = "CFI was adequate and a small drop on every item."
    assert check_marks(masked, lost_key, ["na"], ["nb"])
    joined = "CFI at or above«na» and a small drop on every item."
    assert check_marks(masked, joined, ["na"], ["nb"])


def test_a_number_merely_removed_and_new_number_words_are_refused() -> None:
    masked = "the drop was «na» on every item."
    assert check_marks(masked, "the drop was  on every item.", [], ["na"])
    assert check_marks(masked, "the drop was half a point on every item.", [], ["na"])
    assert check_marks(masked, "the drop was small on every item.", [], ["na"]) == []


def test_the_host_writes_the_key() -> None:
    assert write_keys("at or above «na».", {"na": "results.x.cfi"}) == "at or above \\val{results.x.cfi}."


def test_the_prompt_lists_offers_by_letter_and_says_the_host_prints_them() -> None:
    marks = [{"id": mark_id(1), "number": ".95"}, {"id": mark_id(2), "number": ".10"}]
    offers = [
        {"offered": [{"key": "k.cfi", "label": "CFI threshold", "rendered": ".95"}]},
        {"offered": []},
    ]
    prompt = number_prompt("CFI at or above «na»; SMD below «nb».", marks, offers)
    assert "A: CFI threshold (prints .95)" in prompt
    assert 'answer "none" for «nb»' in prompt
    assert "you never type a number" in prompt
    assert "DELETE" in prompt


# -- the rule in finalize, with a scripted Writer --------------------------------

_NUMBERS = "\n".join([
    "% results.measurement_results.P3_cfa.fit_rule.thresholds.cfi  [general]  (CFI threshold)",
    "\\expandafter\\newcommand\\csname num@results.measurement_results.P3_cfa.fit_rule.thresholds.cfi\\endcsname{.95}",
    "% results.measurement_results.P3_cfa.fit.cfi  [general]  (CFI)",
    "\\expandafter\\newcommand\\csname num@results.measurement_results.P3_cfa.fit.cfi\\endcsname{.97}",
    "% data_report.treatment.median  [general]  (treatment median)",
    "\\expandafter\\newcommand\\csname num@data_report.treatment.median\\endcsname{0.1}",
]) + "\n"


class _ScriptedWriter:
    """Stands in for src.agents.writer.Writer: answers from a script, in order."""

    script: list[str] = []
    prompts: list[str] = []

    def __init__(self, *_args: Any, **_kwargs: Any) -> None:
        pass

    def call_llm(self, prompt: str, **_kwargs: Any) -> str:
        type(self).prompts.append(prompt)
        if not type(self).script:
            raise RuntimeError("the script is empty")
        return type(self).script.pop(0)


def _run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, body: str, script: list[str]) -> tuple[str, dict]:
    out = tmp_path / "run"
    out.mkdir(exist_ok=True)
    (out / "numbers.tex").write_text(_NUMBERS, encoding="utf-8")
    tex = "\\begin{document}\n\n" + body + "\n\n\\end{document}\n"
    (out / "paper.tex").write_text(tex, encoding="utf-8")
    import src.agents.writer as writer_module

    _ScriptedWriter.script = list(script)
    _ScriptedWriter.prompts = []
    monkeypatch.setattr(writer_module, "Writer", _ScriptedWriter)
    ctx = type("Ctx", (), {"output_dir": str(out)})()
    logs: list[str] = []
    rewrite_numbers = F._make_number_rewriter(ctx, {}, logs.append)
    return F._apply_prose_decimal_rule(tex, str(out), {}, None, logs.append, rewrite_numbers=rewrite_numbers)


def test_a_chosen_key_is_written_by_the_host(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Batch 40: a threshold (".95" after "at or above") is no longer sent; an
    # observed value with a key of its own is.
    body = "The comparative fit index reached .97 for the model.\n"
    tex, record = _run(tmp_path, monkeypatch, body, ['{"choices": {"na": "A"}}'])
    assert "reached \\val{results.measurement_results.P3_cfa.fit.cfi} for" in tex
    assert record["keyed_numbers"] == 1 and record["keyed_sentences"] == 1
    assert record["deleted"] == 0
    assert "you never type a number" in _ScriptedWriter.prompts[0]


def test_a_number_with_no_key_is_worded_away_after_the_judge(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    body = "The conventional threshold is an absolute standardized difference of .10 in this field.\n"
    judge_ok = '{"claims_added": [], "claims_dropped": [], "claims_strengthened": []}'
    reply = '{"choices": {"na": "none"}, "sentence": "The conventional threshold is a small absolute standardized difference in this field."}'
    tex, record = _run(tmp_path, monkeypatch, body, [reply, judge_ok])
    assert "a small absolute standardized difference in this field." in tex
    assert ".10" not in tex
    assert record["worded_sentences"] == 1 and record["deleted"] == 0
    judge_prompt = _ScriptedWriter.prompts[1]
    assert "[removed number]" in judge_prompt and "Do not report the absence" in judge_prompt


def test_delete_on_a_research_question_keeps_the_question(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    body = "RQ1: does the model reach a comparative fit index of .90 or better?\n"
    tex, record = _run(tmp_path, monkeypatch, body, ["DELETE", "DELETE"])
    assert "RQ1: does the model reach" in tex
    assert record["kept_questions"] and record["deleted"] == 0


def test_host_text_is_never_sent_and_never_deleted(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    body = (
        "\\begin{table}\n\\caption{Balance.}\n\\begin{tablenotes}\n"
        "Rows are grouped by family; the dashed 0.1 balance threshold is marked in the plot.\n"
        "\\end{tablenotes}\n\\end{table}\n"
    )
    tex, record = _run(tmp_path, monkeypatch, body, [])
    assert "the dashed 0.1 balance threshold" in tex
    assert _ScriptedWriter.prompts == []
    assert record["deleted"] == 0


def test_after_a_failed_turn_the_sentence_is_deleted_as_before(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    body = "Loadings dropped by roughly .04 on every item. The model was kept.\n"
    tex, record = _run(tmp_path, monkeypatch, body, ["not json", "still not json"])
    assert "Loadings dropped" not in tex
    assert "The model was kept." in tex
    assert record["deleted_after_failure"] == 1


def test_the_rule_stops_calling_the_model_at_its_cap(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(F, "NUMBER_RULE_MAX_CALLS", 1)
    # Batch 40: ".03" after "stayed below" would be a threshold and kept; an
    # observed value keeps the second sentence's turn.
    body = "Loadings dropped by .04 on every item. Residuals averaged .03 for all items.\n"
    tex, record = _run(tmp_path, monkeypatch, body, ["not json"])
    assert record["calls"] == 1
    assert record["cap_reached"] is True


def test_the_first_sentence_after_a_heading_is_handled_without_the_heading() -> None:
    tex = "\\section{Results}\nThe comparative fit index reached .97 for the model.\n"
    start = tex.index(".97")
    bounds = F._sentence_bounds(tex, start, start + 3)
    assert bounds is not None
    sentence, s, e = bounds
    assert sentence.startswith("The comparative fit index")
    assert "\\section" not in sentence


def test_a_key_that_prints_its_own_percent_sign_is_not_set_beside_a_typed_one() -> None:
    entries = {"results.calibration.share_applied": _entry("8.4\\%", 8.4, label="share applied")}
    sentence = "The share applied rose to 8.4% among the treated."
    record = offered_keys(sentence, *_span(sentence, "8.4"), entries)
    assert record["offered"] == []
    plain = "The share applied rose to 8.4 among the treated."
    record = offered_keys(plain, *_span(plain, "8.4"), entries)
    assert [i["key"] for i in record["offered"]] == ["results.calibration.share_applied"]


# -- after the review of batch 36 (reviews/n30/fresh_review_b36.md) -------------

from src.number_rewrite import check_reply  # noqa: E402

_FIT_RULES = "\n".join([
    "% results.measurement_results.P3_cfa.fit_rule.thresholds.cfi  [general]  (CFI threshold)",
    "\\expandafter\\newcommand\\csname num@results.measurement_results.P3_cfa.fit_rule.thresholds.cfi\\endcsname{.95}",
    "% results.measurement_results.P3_cfa.fit_rule.thresholds.rmsea  [general]  (RMSEA threshold)",
    "\\expandafter\\newcommand\\csname num@results.measurement_results.P3_cfa.fit_rule.thresholds.rmsea\\endcsname{.06}",
]) + "\n"


def _run_numbers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, body: str, script: list[str], numbers: str):
    global _NUMBERS
    saved = _NUMBERS
    _NUMBERS = numbers
    try:
        return _run(tmp_path, monkeypatch, body, script)
    finally:
        _NUMBERS = saved


_FIT_OBSERVED = "\n".join([
    "% results.measurement_results.P3_cfa.fit.cfi  [general]  (CFI)",
    "\\expandafter\\newcommand\\csname num@results.measurement_results.P3_cfa.fit.cfi\\endcsname{.97}",
    "% results.measurement_results.P3_cfa.fit.rmsea  [general]  (RMSEA)",
    "\\expandafter\\newcommand\\csname num@results.measurement_results.P3_cfa.fit.rmsea\\endcsname{.04}",
]) + "\n"


def test_a_reworded_sentence_may_not_swap_its_keyed_marks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Batch 40: thresholds are no longer sent, so the two keyed marks are
    # observed values with keys of their own (the property tested is the same).
    body = (
        "The comparative fit index was .97 for every model and the root mean square error of "
        "approximation was .04 for every model, and loadings dropped by .02 on every item.\n"
    )
    swapped = json.dumps({
        "choices": {"na": "A", "nb": "A", "nc": "none"},
        "sentence": (
            "The comparative fit index was «nb» for every model and the root mean square error of "
            "approximation was «na» for every model, and loadings dropped slightly on every item."
        ),
    })
    tex, record = _run_numbers(tmp_path, monkeypatch, body, [swapped, swapped], _FIT_OBSERVED)
    assert "index was \\val{results.measurement_results.P3_cfa.fit.rmsea}" not in tex
    assert record["sentences"][0]["outcome"] == "failed"
    assert any("order" in reason or "no longer ties" in reason for reason in record["sentences"][0]["reasons"])


def test_a_removed_number_may_not_come_back_in_words() -> None:
    masked = "Loadings dropped by «na» on every item."
    for worded in (
        "Loadings dropped by four hundredths on every item.",
        "Loadings dropped by ninety-five thousandths on every item.",
        "Loadings dropped by one in twenty on every item.",
        "Loadings dropped by five percent on every item.",
        "Loadings dropped by a fifth on every item.",
    ):
        assert check_reply(masked, worded, []), worded
    assert check_reply(masked, "Loadings dropped slightly on every item.", []) == []


def test_an_undoubled_backslash_and_a_changed_command_are_refused() -> None:
    reply = parse_number_reply(
        '{"choices": {"na": "none"}, "sentence": "A \\textit{post hoc} comparison held."}',
        ["«na»"],
    )
    assert "\t" in reply["sentence"]
    assert check_reply("A \\textit{post hoc} comparison held at «na».", reply["sentence"], [])
    assert check_reply("A \\textit{post hoc} comparison held at «na».", "A post hoc comparison held.", [])


def test_a_sentence_with_no_turn_or_a_turn_cut_short_is_left_not_deleted(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Second look, finding 3: the cap falls between the two attempts of the
    # first sentence's turn (one refused reply, then no call): cut short, left.
    monkeypatch.setattr(F, "NUMBER_RULE_MAX_CALLS", 1)
    # Batch 40: an observed value in the second sentence, as in the cap test.
    body = "Loadings dropped by .04 on every item. Residuals averaged .03 for all items.\n"
    tex, record = _run(tmp_path, monkeypatch, body, ["not json"])
    assert "Loadings dropped by .04 on every item." in tex
    assert "Residuals averaged .03 for all items." in tex
    assert record["deleted"] == 0
    assert record["sentences"][0]["outcome"] == "cut_short"
    assert len(record["left_without_turn"]) == 2


def test_a_range_the_marks_cannot_split_is_left_with_no_call(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    body = "Loadings ranged from .62--.88 across the items.\n"
    tex, record = _run(tmp_path, monkeypatch, body, [])
    assert "Loadings ranged from .62--.88 across the items." in tex
    assert record["calls"] == 0
    assert record["deleted"] == 0


def test_a_question_label_in_the_heading_keeps_the_sentence(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Batch 40: ".01" after "no more than" would be a threshold and kept; an
    # observed value keeps the turn whose DELETE the label must refuse.
    body = (
        "\\paragraph{RQ2: Measurement invariance.} We test whether the comparative fit index, "
        ".97 in the configural model, drops when loadings are constrained across groups.\n"
    )
    tex, record = _run(tmp_path, monkeypatch, body, ["DELETE", "DELETE"])
    assert "We test whether the comparative fit index" in tex
    assert record["kept_questions"] and record["deleted"] == 0


def test_a_models_key_is_offered_only_when_the_sentence_names_that_model() -> None:
    entries = {
        "results.all_models.RandomForest.auc": _entry(".80", 0.80),
        "results.all_models.StackingEnsemble.auc": _entry(".80", 0.80),
        "results.all_models.XGBoost.auc": _entry(".81", 0.81),
        "results.estimates.M1.se": _entry("0.01", 0.01),
        "results.estimates.M4.se": _entry("0.02", 0.02),
    }
    sentence = "XGBoost reached the highest AUC, .81, while the stacking ensemble reached .80."
    first = offered_keys(sentence, *_span(sentence, ".81"), entries)
    second = offered_keys(sentence, *_span(sentence, ".80"), entries)
    assert [i["key"] for i in first["offered"]] == ["results.all_models.XGBoost.auc"]
    assert [i["key"] for i in second["offered"]] == ["results.all_models.StackingEnsemble.auc"]
    forest = "The random forest reached an AUC of .81 on the test data."
    assert offered_keys(forest, *_span(forest, ".81"), entries)["offered"] == []
    se = "The doubly robust estimate (M4) was small (SE = 0.01)."
    assert offered_keys(se, *_span(se, "0.01"), entries)["offered"] == []


def test_a_key_whose_name_holds_a_dataset_variable_is_never_offered() -> None:
    entries = {
        "results.subgroup_difference.X1RACE_White-non-Hispanic_vs_Hispanic-race-specified.difference": _entry(".05", 0.05),
    }
    sentence = "The largest standardized mean difference after weighting was .05, for parental education."
    assert offered_keys(sentence, *_span(sentence, ".05"), entries)["offered"] == []


# -- after the second look (reviews/n30/fresh_review_b36_second_look.md) --------

def test_failed_calls_cut_the_turn_short_and_leave_the_sentence(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    body = "Loadings dropped by .04 on every item.\n"
    tex, record = _run(tmp_path, monkeypatch, body, [])  # every call raises: an outage
    assert "Loadings dropped by .04 on every item." in tex
    assert record["sentences"][0]["outcome"] == "cut_short"
    assert record["deleted"] == 0


def test_a_moved_single_key_is_refused_by_the_tie_run_again(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Batch 40: a threshold is no longer marked, so the keyed mark is an
    # observed value with a key of its own; moved away from the words that
    # name it, it no longer ties.
    body = "The comparative fit index reached .97, and loadings dropped by .04 on every item.\n"
    moved = json.dumps({
        "choices": {"na": "A", "nb": "none"},
        "sentence": "Fit was high on every item, and loadings dropped slightly by \u00abna\u00bb.",
    })
    tex, record = _run_numbers(tmp_path, monkeypatch, body, [moved, moved], _FIT_OBSERVED)
    assert record["sentences"][0]["outcome"] == "failed"
    assert any("no longer ties" in reason for reason in record["sentences"][0]["reasons"])


def test_the_model_named_nearest_before_the_number_decides() -> None:
    entries = {
        "results.all_models.ElasticNet.auc": _entry(".78", 0.78),
        "results.all_models.LogisticRegression.auc": _entry(".79", 0.79),
        "results.all_models.RandomForest.auc": _entry(".80", 0.80),
        "results.all_models.XGBoost.auc": _entry(".81", 0.81),
        "results.estimates.M1.se": _entry("0.01", 0.01),
        "results.estimates.M4.se": _entry("0.02", 0.02),
        "results.roc_curves.XGBoost.auc": _entry(".81", 0.81),
    }
    for sentence, number in (
        ("The elastic net's AUC was .79, close to the logistic regression.", ".79"),
        ("Compared with XGBoost, the random forest reached an AUC of .81.", ".81"),
        ("Unlike M1, the M4 estimate was imprecise (SE = 0.01).", "0.01"),
    ):
        assert offered_keys(sentence, *_span(sentence, number), entries)["offered"] == [], sentence
    named = "XGBoost reached an AUC of .81 on the test data."
    keys = [i["key"] for i in offered_keys(named, *_span(named, ".81"), entries)["offered"]]
    assert keys == ["results.all_models.XGBoost.auc", "results.roc_curves.XGBoost.auc"]


def test_backslash_sequences_added_doubled_or_lost_are_refused() -> None:
    masked = "A \\textit{post hoc} comparison held at \u00abna\u00bb."
    assert check_reply(masked, "A \\textit{post hoc} comparison held.", [], ["na"]) == []
    assert check_reply(masked, "A \\\\textit{post hoc} comparison held.", [], ["na"])
    assert check_reply(masked, "A post hoc comparison held.", [], ["na"])
    near = "Scores fell by \\ensuremath{-}\u00abna\u00bb points."
    assert check_reply(near, "Scores fell by a few points.", [], ["na"]) == []


def test_more_number_words_are_refused() -> None:
    masked = "Loadings dropped by \u00abna\u00bb on every item."
    for word in ("a fourth", "one-fourth", "\u00bd", "twofold", "hundreds"):
        assert check_reply(masked, "Loadings dropped by " + word + " on every item.", [], ["na"]), word


# -- batch 37: round 108's design review, finding 2 ------------------------------

def test_a_percent_sign_dropped_with_its_number_is_not_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # A recorded causal sentence's shape: the "\%" goes with each removed number.
    body = "Among the treated, 97.5\\% applied, against 79.5\\% among the controls.\n"
    judge_ok = '{"claims_added": [], "claims_dropped": [], "claims_strengthened": []}'
    reply = json.dumps({
        "choices": {"na": "none", "nb": "none"},
        "sentence": "Among the treated, most applied, against fewer among the controls.",
    })
    tex, record = _run(tmp_path, monkeypatch, body, [reply, judge_ok])
    assert "Among the treated, most applied, against fewer among the controls." in tex
    assert record["sentences"][0]["outcome"] == "worded"
    assert record["deleted"] == 0


# -- batch 37's review (reviews/n30/fresh_review_b37.md) -------------------------

def test_a_number_cut_out_with_its_percent_sign_is_merely_removed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    body = (
        "Of those who earned AP credit, 97.5\\% had attended college, against 79.5\\% "
        "of students who earned none.\n"
    )
    cut = json.dumps({
        "choices": {"na": "none", "nb": "none"},
        "sentence": "Of those who earned AP credit, had attended college, against of students who earned none.",
    })
    judge_ok = '{"claims_added": [], "claims_dropped": [], "claims_strengthened": []}'
    _tex, record = _run(tmp_path, monkeypatch, body, [cut, judge_ok, cut, judge_ok])
    assert record["sentences"][0]["outcome"] == "failed"
    assert any("merely removed" in reason for reason in record["sentences"][0]["reasons"])


def test_a_kept_numbers_percent_sign_must_stay() -> None:
    masked = "Applied rates were ⟦0⟧\\% and «na»\\% in the two groups."
    assert check_reply(masked, "Applied rates were ⟦0⟧ and lower in the two groups.", [], ["na"])
    assert check_reply(masked, "Applied rates were ⟦0⟧\\% and lower in the two groups.", [], ["na"]) == []


def test_a_special_character_without_its_backslash_is_refused() -> None:
    masked = "Rates rose \\& fell by «na» across waves."
    assert check_reply(masked, "Rates rose & fell slightly across waves.", [], ["na"])
    assert check_reply(masked, "Rates rose \\& fell slightly across waves.", [], ["na"]) == []
