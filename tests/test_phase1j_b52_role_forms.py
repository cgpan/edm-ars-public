"""Batch 52.1 (2026-11-21) & Batch 73 (2026-12-06): the number rule's role test
reads the forms the recorded rule numbers it read as observed need, and only
those (class B: the reach of a rule).

The number rule (src/finalize.py, _apply_prose_decimal_rule) keeps a typed
number whose role is "rule" as the Writer typed it and sends the others to
the Writer to be keyed or reworded. The role test (src/number_keys.py,
number_role) also reads: "conventional" right before the number; "the
conventional threshold is" and "threshold is not", each with an optional "an
absolute value of"; "fixed at"; "set at"; "significance level" right after;
conjunctive preposition + article ("above/below/under/over/within/outside
a/an/the") paired with a rule noun ("balance criterion", "threshold", "cutoff",
"floor", "ceiling"); the same number earlier in the sentence with the role
"rule"; and both ends of a range ("X to Y", "from X to Y", "between X and Y")
when one of these forms keeps one end.

Nothing is written into a recorded output/ folder; the finalize tests write
only into their tmp_path.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from src import finalize, number_keys


def _span(sentence: str, number: str, nth: int = 0) -> tuple[int, int]:
    start = -1
    for _ in range(nth + 1):
        start = sentence.index(number, start + 1)
    return start, start + len(number)


def _role(sentence: str, number: str, nth: int = 0) -> str:
    return number_keys.number_role(sentence, *_span(sentence, number, nth))


# p1j_r110_ho_psy_efficacy_calibration_r1, chain step 05, line 496
R110_PSY_L496 = (
    'The tests item has an overall p-value of '
    '\\val{results.measurement_results.P5_dif.X1CONTROL.items.0.p_overall} and the '
    'teacher-presentation item '
    '\\val{results.measurement_results.P5_dif.X1CONTROL.items.2.p_overall}, both below '
    'the conventional .05 line and both above the '
    '\\val{results.measurement_results.P5_dif.X1CONTROL.rule.thresholds.p_overall} '
    'gate the joint rule requires.'
)

# p1j_r110_x1mtheff_x4college_r1, chain step 05, line 351
R110_CAUSAL_L351 = 'The conventional threshold is 0.10.'

# p1j_r111_x1mtheff_x4college_r1, chain step 05, line 395
R111_CAUSAL_L395 = 'The conventional threshold is an absolute value of 0.10.'

# p1j_r111_ho_pred_college_application_r1, chain step 05, line 327
R111_PRED_L327 = (
    'That training threshold is not 0.50, and 0.50 would not be defensible at this '
    'base rate: a model that assigned every student a probability near the base rate '
    'would already sit far above 0.50, and a 0.50 cutoff would classify almost every '
    'student as a positive case.'
)

# p1j_r111_ho_pred_college_application_r1, chain step 05, line 193
R111_PRED_L193 = (
    'A rule that predicts "applied or registered" for every student would be right '
    'most of the time, and a decision threshold fixed at .50 on a model whose '
    'probabilities cluster well above that value would classify nearly everyone as '
    'positive.'
)

# p1j_r107_ho_pred_college_application_r1, chain step 05, line 302
R107_PRED_L302 = (
    'The classification threshold was chosen separately, on the calibrated out-of-fold '
    "predictions, by Youden's criterion; it is not fixed at 0.50, which is not a "
    'defensible threshold at this base rate.'
)

# p1j_r3_paired_prediction_dropout_v1_r1, step 05: deleted before Batch 73
R3_PAIRED_PRED = 'Neither threshold was chosen on the test set, and neither is fixed at .50.'

# p1j_r3_ho_cau_apmath_college_r1, step 05: deleted before Batch 73
R3_HO_CAU_BALANCE = (
    'The Asian, non-Hispanic indicator retains a post-match standardized difference of '
    '\\val{results.balance_table.2.smd_post}, marginally above the 0.10 balance '
    'criterion, and the White, non-Hispanic indicator sits at '
    '\\val{results.balance_table.5.smd_post}.'
)

# p1j_r94_psy_els_mathse_calibration_r1, chain step 05, line 327
R94_ELS_L327 = (
    'An item is flagged if and only if the overall test has p < .01 and the McFadden '
    'delta pseudo-R-squared is at least .02, with .05 marking a large effect; the '
    'bands are on the McFadden scale, which is more conservative than the Cox-Snell or '
    'Nagelkerke scales and is why the flagging threshold is set at .02 rather than at '
    'a conventional R-squared value.'
)

# p1j_r92_ho_psy_efficacy_calibration_r1, chain step 05, line 219
R92_PSY_L219 = (
    'Do the four items function equivalently for students in public schools and '
    'students in Catholic or other private schools, with an item flagged only when its '
    'overall DIF test reaches the .01 significance level and its McFadden delta '
    'pseudo-$R^2$ reaches .02, the moderate band on the McFadden scale?'
)

# p1j_r105_ho_cau_apmath_college_r1, chain step 05, line 472
R105_CAUSAL_AP_L472 = (
    'Every covariate falls below the conventional 0.10 balance threshold after '
    'matching, but the balance table computed on the full covariate set records a '
    'maximum post-adjustment standardized difference of '
    '\\val{results.balance_table.28.smd_post} for the expectation of a high school '
    'diploma or GED, which places that one level in the 0.10 to 0.25 band that the '
    'balance diagnostics flag as an imbalance rather than as balanced.'
)

# p1i_ho_cau_apmath_college_r2, chain step 05, line 450
P1I_CAUSAL_AP_R2_L450 = (
    'A standardized difference below 0.10 is treated as balanced, between 0.10 and '
    '0.25 as an imbalance flag, and at or above 0.25 as severe imbalance.'
)

# p1i_smoke_r4_psy_hsls_matheff_invariance_r1, chain step 05, line 238
P1I_SMOKE_R4_HSLS_L238 = (
    'The McFadden pseudo-$R^2$ change from an ordinal logistic model is one such band, '
    'with values below .02 treated as negligible, values from .02 to .05 as moderate, '
    'and values at or above .05 as large.'
)

# p1j_r1_ho_cau_apmath_college_r1, chain step 05, line 438 (a result typed on record)
R1_CAUSAL_AP_L438 = (
    'The inverse-probability-weighted balance reached a maximum post-adjustment '
    'standardized difference of 0.148, above the conventional 0.10 threshold; the '
    'covariates that remain least balanced under weighting are the '
    'socioeconomic-status composite, the expectation of completing only a high school '
    'diploma or GED, and the city-locale indicator.'
)


@pytest.mark.parametrize(
    "case, sentence, number, nth",
    [
        ("r110 L496, the conventional .05 line", R110_PSY_L496, ".05", 0),
        ("r105 causal AP L472, the conventional 0.10 balance threshold", R105_CAUSAL_AP_L472, "0.10", 0),
        ("r110 causal L351", R110_CAUSAL_L351, "0.10", 0),
        ("r111 causal L395", R111_CAUSAL_L395, "0.10", 0),
        ("r111 prediction L327, threshold is not 0.50", R111_PRED_L327, "0.50", 0),
        ("r111 prediction L327, and 0.50 would not be defensible", R111_PRED_L327, "0.50", 1),
        ("r111 prediction L193, a decision threshold fixed at .50", R111_PRED_L193, ".50", 0),
        ("r107 prediction L302, not fixed at 0.50", R107_PRED_L302, "0.50", 0),
        ("r3 paired prediction, neither is fixed at .50", R3_PAIRED_PRED, ".50", 0),
        ("r3 ho_cau, marginally above the 0.10 balance criterion", R3_HO_CAU_BALANCE, "0.10", 0),
        ("r94 ELS L327, the flagging threshold is set at .02", R94_ELS_L327, ".02", 1),
        ("r92 L219, the .01 significance level", R92_PSY_L219, ".01", 0),
    ],
)
def test_a_recorded_rule_number_in_a_batch_52_form_is_kept(
    case: str, sentence: str, number: str, nth: int
) -> None:
    assert _role(sentence, number, nth) == "rule", case


@pytest.mark.parametrize(
    "case, sentence, number, nth",
    [
        ("r105 causal AP L472, the 0.10 of the band", R105_CAUSAL_AP_L472, "0.10", 1),
        ("r105 causal AP L472, the 0.25 of the band", R105_CAUSAL_AP_L472, "0.25", 0),
        ("p1i causal AP r2 L450, between 0.10", P1I_CAUSAL_AP_R2_L450, "0.10", 1),
        ("p1i causal AP r2 L450, and 0.25", P1I_CAUSAL_AP_R2_L450, "0.25", 0),
        ("p1i smoke r4 HSLS L238, from .02", P1I_SMOKE_R4_HSLS_L238, ".02", 1),
        ("p1i smoke r4 HSLS L238, to .05", P1I_SMOKE_R4_HSLS_L238, ".05", 0),
    ],
)
def test_both_ends_of_a_recorded_range_are_kept_together(
    case: str, sentence: str, number: str, nth: int
) -> None:
    assert _role(sentence, number, nth) == "rule", case


def test_a_range_s_first_end_goes_with_its_second() -> None:
    sentence = "The conventional threshold is 0.25; the band runs from 0.10 to 0.25."
    assert _role(sentence, "0.25", 1) == "rule"
    assert _role(sentence, "0.10", 0) == "rule"


def test_the_repeat_keeps_a_result_equal_to_a_rule_number_the_known_risk() -> None:
    sentence = (
        "The conventional threshold is 0.10, and the largest standardized difference "
        "after weighting was 0.10."
    )
    assert _role(sentence, "0.10", 1) == "rule"


@pytest.mark.parametrize(
    "case, sentence, number",
    [
        ("r108 psychometric L456",
         "Only the extremes separate: the top threshold is 1.12 for the textbook item.", "1.12"),
        ("r103 x1mtheff ITR L346",
         "No student fell outside the overlap region: the number discarded above the upper "
         "threshold is 0, and the total is small.", "0"),
        ("p1h smoke r1 prediction L384",
         "Accuracy at this threshold was .33, well below the base rate, because the threshold "
         "was set to trade specificity for sensitivity rather than to maximize raw accuracy.", ".33"),
        ("r105 prediction L547",
         "The model is worse than predicting the base rate for every student on the probability "
         "scale, and the expected calibration error of .21 is large enough that an individual "
         "predicted probability would mislead a counselor who read it literally.", ".21"),
        ("r1 causal AP L438", R1_CAUSAL_AP_L438, "0.148"),
        ("paired preposition-article negative pin without rule noun",
         "Students scored above the 0.80 group mean and below the 0.25 quartile.", "0.80"),
        ("paired preposition-article negative pin second number",
         "Students scored above the 0.80 group mean and below the 0.25 quartile.", "0.25"),
        ("integer token does not match fractional part of earlier decimal rule number",
         "Above the 0.10 balance criterion, 10 covariates exceeded the bound.", "10"),
    ],
)
def test_a_result_near_the_forms_is_still_sent_pin(case: str, sentence: str, number: str) -> None:
    assert _role(sentence, number) == "observed", case


_NUMBERS = "\n".join([
    "% results.decision_threshold.threshold  [general]  (decision threshold)",
    "\\expandafter\\newcommand\\csname num@results.decision_threshold.threshold\\endcsname{0.30}",
]) + "\n"


def _rule(tmp_path: Path, body: str):
    out = tmp_path / "run"
    out.mkdir(exist_ok=True)
    (out / "numbers.tex").write_text(_NUMBERS, encoding="utf-8")
    tex = "\\begin{document}\n\n" + body + "\n\n\\end{document}\n"
    (out / "paper.tex").write_text(tex, encoding="utf-8")
    sent: list = []

    def rewrite_numbers(sentence, rel, offers, budget, entries=None, superseded=None):
        sent.append([sentence[a:b] for a, b in rel])
        return {"outcome": "failed", "text": "", "calls": 1, "reasons": ["a stand-in Writer"]}

    new_tex, record = finalize._apply_prose_decimal_rule(
        tex, str(out), {}, None, lambda message: None, rewrite_numbers=rewrite_numbers
    )
    return new_tex, record, sent


def test_round_111_s_contradicting_sentence_is_kept_whole_with_no_turn(tmp_path: Path) -> None:
    tex, record, sent = _rule(tmp_path, R111_PRED_L327)
    assert sent == []
    assert R111_PRED_L327 in tex
    assert [item["number"] for item in record["kept_rule_numbers"]] == ["0.50"] * 4
    assert [entry["outcome"] for entry in record["sentences"]] == ["kept"]
    assert record["deleted"] == 0


def test_a_kept_fixed_at_number_carries_its_verdict(tmp_path: Path) -> None:
    tex, record, sent = _rule(tmp_path, R111_PRED_L193)
    assert sent == []
    assert R111_PRED_L193 in tex
    (item,) = record["kept_rule_numbers"]
    assert (item["number"], item["verdict"]) == (".50", "differs")
    assert item["named"] == [{"key": "results.decision_threshold.threshold", "rendered": "0.30"}]


def test_the_tie_check_reads_the_role_of_a_moved_key() -> None:
    entries = {
        "results.calibration.ece": {"kind": "bounded", "label": "ECE", "rendered": ".21", "value": 0.21},
    }
    marks = [{"id": "\u00abna\u00bb", "number": ".21"}]
    keys = {"na": "results.calibration.ece"}
    plain = finalize._keys_still_tied(
        "The expected calibration error of \u00abna\u00bb is large.", marks, keys, entries, None,
        number_keys.offered_keys,
    )
    moved = finalize._keys_still_tied(
        "The expected calibration error, fixed at \u00abna\u00bb, is large.", marks, keys, entries, None,
        number_keys.offered_keys,
    )
    assert plain == []
    assert moved == ["a mark with a chosen key no longer ties to it where it stands: na"]
