"""Batch 49 (49.3): "Across the Battery" is replaced in its heading form only.

repair_pipeline_vocabulary matched the "Across the Battery" entry without regard
to case, so a mid-sentence "across the battery" became "Across the Estimators"
(round 110's psychometric paper, p. 25: "the analysed samples differ Across the
Estimators"; 8 mid-sentence hits in 7 recorded papers). In 2 of those 8 the
battery is the survey's items, where a fluent "across the estimators" would state
a false claim. The entry is now case-sensitive and matches its heading form only;
a mid-sentence "across the battery" is left as written (the observed, non-blocking
pipeline_vocabulary fact still counts it). _keep_case and every other entry are
unchanged.

The sentences below are carried here: round 110's (cut after its key), two
recorded instrument-sense sentences (p1i_psy_els_mathse_calibration_r3, cut after
its key; p1j_r94_ho_psy_efficacy_calibration_r1), the project's own instrument
sentence (tests/test_phase1h_prose.py) and one sentence-initial form I wrote.
"""
from __future__ import annotations

import re

import pytest

LEFT_AS_WRITTEN = [
    "Third, the analysed samples differ across the battery: the classical and graded-response analyses use "
    "the \\val{results.measurement_results.P1_ctt.n_persons} students.",
    "Missingness rises across the battery, from \\val{data_report.missingness_summary.BYS89A.pct_missing} "
    "for the math tests item.",
    "No item is reverse-keyed, so the scoring direction is uniform across the battery and no recoding was required.",
    "Endorsement is moderate across the battery, with item means ranging from 2.37 to 2.67.",
    "Across the battery, item means range from 2.37 to 2.67.",
]


@pytest.mark.parametrize("sentence", LEFT_AS_WRITTEN)
def test_a_mid_sentence_across_the_battery_is_left_as_written(sentence: str) -> None:
    from src.prose_checks import repair_pipeline_vocabulary

    text, record = repair_pipeline_vocabulary(sentence)
    assert text == sentence
    assert "Estimators" not in text and record["replaced"] == 0


@pytest.mark.parametrize("phrase", ["ACROSS THE BATTERY", "across the Battery", "Across The Battery"])
def test_other_case_forms_are_not_the_heading_form(phrase: str) -> None:
    from src.prose_checks import repair_pipeline_vocabulary

    sentence = "\\subsection{Agreement " + phrase + "}"
    assert repair_pipeline_vocabulary(sentence)[0] == sentence


def test_the_heading_form_is_replaced_as_before() -> None:
    from src.prose_checks import repair_pipeline_vocabulary

    # p1j_r2_x1mtheff_x4college_r1's recorded heading.
    heading = "\\subsection{Five Estimators, One Story: Convergence Across the Battery}"
    text, record = repair_pipeline_vocabulary(heading)
    assert text == "\\subsection{Five Estimators, One Story: Convergence Across the Estimators}"
    assert record["replaced"] == 1


def _sample(pattern: str) -> str:
    """One phrase the table entry matches: optional parts left out, the first alternative taken."""
    text = pattern.replace(r"\b", "")
    text = re.sub(r"\(\?:[^()]*\)\?", "", text)
    text = re.sub(r"\(\?:([^|()]*)(?:\|[^()]*)?\)", r"\1", text)
    text = text.replace(r"[-\s]", " ").replace("[- ]", " ")
    text = re.sub(r"(\S)\?", "", text)
    return re.sub(r"\s+", " ", text).strip()


def _reference(text: str, table) -> str:
    """b116's rule over the module's table: every entry without regard to case, the first letter kept upper."""
    for pattern, replacement in table:
        def _keep(match: re.Match[str], _replacement: str = replacement) -> str:
            out = match.expand(_replacement)
            if match.group(0)[:1].isupper() and out[:1].islower():
                out = out[:1].upper() + out[1:]
            return out

        text = re.sub(pattern, _keep, text, flags=re.IGNORECASE)
    return text


def test_every_other_entry_keeps_its_case_behaviour() -> None:
    """A run over the table's entries: each other entry, lower-case mid-sentence and capitalized at a
    sentence start, gives what b116's rule gives. (The entry "the gate <verb>" writes a control
    character for its "\\1"; recorded in batch 49's notes, not changed here.)"""
    from src.prose_checks import _VOCABULARY_REWRITES, repair_pipeline_vocabulary

    others = [(p, r) for p, r in _VOCABULARY_REWRITES if "Across the Battery" not in p]
    assert len(others) == len(_VOCABULARY_REWRITES) - 1
    for pattern, _replacement in others:
        phrase = _sample(pattern)
        assert re.fullmatch(pattern, phrase, re.IGNORECASE), (pattern, phrase)
        lower = phrase[:1].lower() + phrase[1:]
        upper = phrase[:1].upper() + phrase[1:]
        for text in ("We note that " + lower + " here.", upper + " here."):
            assert "across the battery" not in text.lower()
            repaired, _record = repair_pipeline_vocabulary(text)
            assert repaired == _reference(text, _VOCABULARY_REWRITES), (pattern, text, repaired)
            assert repaired != text, (pattern, text)
