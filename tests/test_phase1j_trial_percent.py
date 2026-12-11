"""Phase 1j trial: the E-value repair's inserted sentence must be safe LaTeX.

``ensure_evalue_method_citation`` inserts the standard E-value interpretation
into paper.tex. The sentence comes from the 1e template as plain text and holds
"95%". A bare percent sign starts a LaTeX comment, so the PDF lost the rest of
the line: 366 to 1,028 characters in four of the 26 recorded 1j papers, the
sentence with the E-value's numbers among them (round 92's x1mtheff_itr lost
770). The repair now escapes the sentence when it inserts it. The template and
the plain sentence are unchanged.
"""

from __future__ import annotations

import re

BARE_PERCENT = re.compile(r"(?<!\\)%")

BIB = """@article{seed_vanderweele_ding2017,
  author    = {VanderWeele, Tyler J. and Ding, Peng},
  title     = {Sensitivity analysis in observational research: Introducing the E-value},
  year      = {2017},
  journal   = {Annals of Internal Medicine},
  doi       = {10.7326/m16-2607},
}
"""

TAIL = (
    "An unmeasured confounder would need to be associated with both the "
    "contrast and the outcome by a risk ratio of about "
    r"\val{results.sensitivity.e_value_point} to explain away the point "
    r"estimate, and by about \val{results.sensitivity.e_value_ci} to move the "
    "interval bound to the null."
)

# One paragraph on one line, as the Writer delivers it: the E-value sentence,
# then the sentence with the two numbers.
TEX = (
    "\\section{Results}\n"
    "The E-value for the point estimate is "
    r"\val{results.sensitivity.e_value_point} and it is "
    r"\val{results.sensitivity.e_value_ci} at the confidence bound. "
    + TAIL
    + "\n\n\\section{Discussion}\nThe estimate is descriptive.\n"
)


def _what_latex_typesets(tex: str) -> str:
    """The text left once LaTeX has dropped every comment."""
    return "\n".join(BARE_PERCENT.split(line, 1)[0] for line in tex.splitlines())


def _repair(tex: str = TEX):
    from src.bibliography import ensure_evalue_method_citation

    return ensure_evalue_method_citation(tex, BIB)


def test_the_repair_inserts_the_interpretation_in_this_paragraph():
    tex, _bib, record = _repair()
    assert record["fired"] is True
    assert record["interpretation_present"] is False
    assert record["interpretation_inserted"] is True
    assert "minimum strength of association" in tex
    assert "not a verdict that a result is fragile." in tex


def test_the_inserted_sentence_holds_no_bare_percent_sign():
    tex, _bib, _record = _repair()
    assert BARE_PERCENT.search(tex) is None
    assert r"the limit of its 95\% confidence interval." in tex


def test_the_text_after_the_inserted_sentence_is_still_typeset():
    tex, _bib, _record = _repair()
    typeset = _what_latex_typesets(tex)
    assert "It is a sensitivity quantity, not a verdict that a result is fragile." in typeset
    assert TAIL in typeset
    assert typeset.count(r"\val{results.sensitivity.e_value_point}") == 2
    assert typeset.count(r"\val{results.sensitivity.e_value_ci}") == 2


def test_nothing_but_the_citation_and_the_sentence_is_added():
    from src.bibliography import latex_escape_text
    from src.literature_seeds import evalue_interpretation_sentence

    tex, _bib, record = _repair()
    cite = " \\parencite{" + record["key"] + "}"
    sentence = " " + latex_escape_text(evalue_interpretation_sentence())
    assert tex.count(cite) == record["inserted"] == 1
    assert tex.count(sentence) == 1
    assert tex.replace(sentence, "", 1).replace(cite, "", 1) == TEX


def test_the_template_and_the_plain_sentence_are_unchanged():
    from src.literature_seeds import evalue_interpretation_sentence
    from src.methods_checks import E_VALUE_TEMPLATE

    assert "the limit of its 95% confidence interval. " in E_VALUE_TEMPLATE
    sentence = evalue_interpretation_sentence()
    assert "the limit of its 95% confidence interval." in sentence
    assert "\\" not in sentence


def test_a_paper_that_already_states_the_interpretation_is_left_alone():
    stated = TEX.replace(
        "\\section{Discussion}",
        "The E-value is the minimum strength of association that an "
        "unmeasured confounder would need to explain away the estimate."
        "\n\n\\section{Discussion}",
    )
    tex, _bib, record = _repair(stated)
    assert record["interpretation_present"] is True
    assert record["interpretation_inserted"] is False
    assert "not a verdict that a result is fragile" not in tex
