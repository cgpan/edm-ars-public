"""The fix trial (2026-11-10), repair 6: "the placebo refuter" is rewritten too.

Round 2's x1mtheff_itr was blocked by code_identifier_in_prose: "software-
runtime talk printed in prose: 'The placebo refuter'". The reader-prose repair
(src/name_labels.replace_runtime_terms_in_prose) rewrote "the placebo-treatment
refuter" but not the shorter form, while the release check
(src/manuscript_checks.check_code_identifiers) names both. With the new entry
the repair covers every form that check's pattern names. The check is
unchanged.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.manuscript_checks import check_code_identifiers  # noqa: E402
from src.name_labels import replace_runtime_terms_in_prose  # noqa: E402

#: The sentence of the recorded run (paper.tex L524), with its \val keys.
RECORDED = (
    "The random-common-cause analysis returned a new effect of "
    "\\val{results.sensitivity.dowhy_refuters.random_common_cause.new_effect} with a "
    "p-value of \\val{results.sensitivity.dowhy_refuters.random_common_cause.p_value}, "
    "consistent with a null. The placebo refuter returned an implausible new effect of "
    "\\val{results.sensitivity.dowhy_refuters.placebo_treatment_refuter.new_effect}, "
    "which we do not interpret."
)


def _runtime_findings(tex: str) -> list:
    return [
        finding for finding in check_code_identifiers(tex, [])
        if "software-runtime talk" in str(getattr(finding, "message", finding))
    ]


def test_the_recorded_sentence_is_rewritten_and_no_longer_flagged() -> None:
    assert len(_runtime_findings(RECORDED)) == 1  # what blocked the run
    repaired, record = replace_runtime_terms_in_prose(RECORDED)
    assert "A placebo-treatment sensitivity analysis returned an implausible" in repaired
    assert "placebo refuter" not in repaired.lower()
    assert record["n_replaced"] == 1
    assert _runtime_findings(repaired) == []
    # The \val keys are untouched, the one that carries the word included.
    assert (
        "\\val{results.sensitivity.dowhy_refuters.placebo_treatment_refuter.new_effect}"
        in repaired
    )
    assert repaired.count("\\val{") == RECORDED.count("\\val{")


def test_the_short_form_is_rewritten_in_the_middle_of_a_sentence() -> None:
    text = "In both models the placebo refuters agreed with the primary estimate."
    repaired, record = replace_runtime_terms_in_prose(text)
    assert repaired == (
        "In both models a placebo-treatment sensitivity analysis agreed with the"
        " primary estimate."
    )
    assert record["n_replaced"] == 1


@pytest.mark.parametrize("kind", [
    "sensitivity", "placebo", "random-common-cause", "data-subset",
    "unobserved-confounding",
])
def test_every_form_the_check_names_is_rewritten_by_the_repair(kind: str) -> None:
    text = "The estimate held. The " + kind + " refuter returned the same sign."
    assert len(_runtime_findings(text)) == 1
    repaired, record = replace_runtime_terms_in_prose(text)
    assert record["n_replaced"] == 1
    assert "refuter" not in repaired.lower()
    assert _runtime_findings(repaired) == []


def test_the_longer_form_keeps_its_own_rewrite_and_the_step_is_idempotent() -> None:
    text = "The placebo-treatment refuter also fails to move the estimate."
    repaired, record = replace_runtime_terms_in_prose(text)
    assert repaired == (
        "A placebo-treatment sensitivity analysis also fails to move the estimate."
    )
    assert record["n_replaced"] == 1
    again, second = replace_runtime_terms_in_prose(repaired)
    assert again == repaired and second["n_replaced"] == 0
    twice, _ = replace_runtime_terms_in_prose(
        replace_runtime_terms_in_prose(RECORDED)[0]
    )
    assert twice == replace_runtime_terms_in_prose(RECORDED)[0]


# --- the fresh-context review of 2026-11-10, findings 2 and 3 ----------------------
#
# 2. The capital was kept only after a full stop. After a heading, a table, an
#    item or a blank line "The placebo refuter returned ..." became a sentence
#    that starts in lower case, which the release check blocks
#    (citation_subject_missing is fail-closed).
# 3. The protected ranges were taken once, before the loop over the phrases.
#    After two earlier rewrites the offsets no longer fit the text, and a later
#    "placebo refuter" beside its \val key was read as protected and left.

_HEAD = "\\documentclass{article}\n\\begin{document}\n"
_TAIL = "\n\\end{document}\n"
_SENTENCE = "The placebo refuter returned a null effect."
_REWRITTEN = "A placebo-treatment sensitivity analysis returned a null effect."


@pytest.mark.parametrize("before", [
    "The estimate is small. ",
    "\\subsection{Sensitivity}\n",
    "\\subsection{Sensitivity}\n\n",
    "\\paragraph{Placebo.} ",
    "\\end{table}\n\n",
    "\\begin{itemize}\n\\item ",
    "",
])
def test_the_sentence_capital_is_kept_wherever_the_sentence_starts(before: str) -> None:
    from src.latex_sentence_checks import lowercase_sentence_starts

    tex = _HEAD + before + _SENTENCE + _TAIL
    repaired, record = replace_runtime_terms_in_prose(tex)
    assert before + _REWRITTEN in repaired
    assert record["n_replaced"] == 1
    assert lowercase_sentence_starts(repaired) == []
    assert _runtime_findings(repaired) == []


def test_a_phrase_inside_a_sentence_still_gets_no_capital() -> None:
    text = "After the heading, the placebo refuter agreed with the estimate."
    repaired, _ = replace_runtime_terms_in_prose(text)
    assert "heading, a placebo-treatment sensitivity analysis agreed" in repaired


@pytest.mark.parametrize("n_earlier", [0, 1, 2, 3, 4, 7])
def test_a_later_phrase_is_rewritten_after_any_number_of_earlier_rewrites(
    n_earlier: int,
) -> None:
    key = "\\val{results.sensitivity.dowhy_refuters.placebo_treatment_refuter.new_effect}"
    earlier = " ".join(["We also ran the random-common-cause refuter."] * n_earlier)
    text = (earlier + " The placebo refuter returned " + key + ", near zero.").strip()
    repaired, record = replace_runtime_terms_in_prose(_HEAD + text + _TAIL)
    assert "placebo refuter" not in repaired.lower()
    assert "random-common-cause refuter" not in repaired.lower()
    assert record["n_replaced"] == n_earlier + 1
    assert key in repaired                      # the key that carries the word
    assert _runtime_findings(repaired) == []
    again, second = replace_runtime_terms_in_prose(repaired)
    assert again == repaired and second["n_replaced"] == 0


def test_a_protected_span_is_still_left_alone_after_earlier_rewrites() -> None:
    # The ranges must follow the text: a phrase inside a verbatim block stays,
    # however many rewrites came before it.
    earlier = " ".join(["We also ran the random-common-cause refuter."] * 3)
    block = "\\begin{verbatim}\nthe placebo refuter\n\\end{verbatim}"
    repaired, record = replace_runtime_terms_in_prose(
        _HEAD + earlier + "\n" + block + "\nThe placebo refuter agreed." + _TAIL
    )
    assert block in repaired
    assert "A placebo-treatment sensitivity analysis agreed." in repaired
    assert record["n_replaced"] == 4
