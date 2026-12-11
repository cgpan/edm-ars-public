"""Batch 47.6: the abstract's bare-numeral check reads notation as notation.

In dev round 110's psychometric run the "2" of $\\Delta R^2$ counted as a
typed numeral: the one rewrite returned the abstract unchanged, the sentence
holding the DIF result was deleted, and its record said "after two rewrites".
The same check in numbers.abstract_bare_numeral_findings masks math since an
earlier round; that fix never reached src/key_validation.py. The new mask is
narrower on purpose: only sub- and superscripts of notation, so a number typed
elsewhere inside math still counts. After the batch's diff review a script is
notation only when it holds at most one digit or letter ($F_{2, 1450}$,
$t_{412}$ and $e^{0.45}$ still count), and an unclosed group hides nothing
after it.

Each test fails on the modules before the batch (or, for the follow-up's
cases, on commit eb3f35a's) and passes after, except the ones marked as
guards (they pin what must not change).
"""
from __future__ import annotations

from types import SimpleNamespace


def _bare(text: str) -> list:
    from src.key_validation import validate_section

    return validate_section(text, ["k"], abstract=True).bare_numerals


def test_sub_and_superscripts_of_notation_are_not_typed_numerals() -> None:
    assert _bare("Every McFadden $\\Delta R^2$ fell at or below \\val{k}.") == []
    assert _bare("R\\textsuperscript{2} was \\val{k} and x\\textsubscript{1} rose.") == []
    assert _bare("Pseudo-\\ensuremath{R^{2}} was \\val{k}.") == []
    assert _bare("Display \\[ R^2 = \\val{k} \\] and $$x_1 + y^{2}$$ end.") == []
    assert _bare("Inline \\( x_{i} \\) was \\val{k}.") == []


def test_guard_numbers_typed_elsewhere_still_count() -> None:
    # Guard (passes before and after): the mask is narrower than numbers.py's.
    assert _bare("The model reached AUC = 0.81 in 2016.") == ["0.81"]
    assert _bare("The test gave $p = .03$ overall.") == ["03"]
    assert _bare("The sample was $N = 412$ students.") == ["412"]
    assert _bare("It cost \\$5 to run.") == ["5"]
    assert _bare("It cost \\$5 and $R^2$ rose.") == ["5"]


def test_guard_one_digit_or_letter_scripts_are_notation() -> None:
    # Guard (passes before and after the diff review's narrowing): the
    # review's three notation cases.
    assert _bare("Every $R^2$ was \\val{k}.") == []
    assert _bare("The $\\chi^2$ test gave \\val{k}.") == []
    assert _bare("The weight $\\beta_1$ was \\val{k}.") == []


def test_a_script_of_more_than_one_digit_or_letter_still_counts() -> None:
    # Batch 47 after its diff review: a study number typed as a script is not
    # notation (degrees of freedom, an estimate in an exponent).
    assert _bare("The test gave $F_{2, 1450}$ here.") == ["2,", "1450"]
    assert _bare("The test gave $t_{412}$ here.") == ["412"]
    assert _bare("The odds were $e^{0.45}$ here.") == ["0.45"]
    assert _bare("Inline \\( x_{12} \\) was \\val{k}.") == ["12"]
    assert _bare("R\\textsuperscript{12} was \\val{k}.") == ["12"]


def test_an_unclosed_group_hides_nothing_after_it() -> None:
    assert _bare("A broken $R^{2 = .45$ group.") == ["2", "45"]
    assert _bare("A broken R\\textsuperscript{2 = .45 group.") == ["2", "45"]


def test_the_deletion_takes_the_sentence_the_check_found_and_counts_the_rewrites() -> None:
    from src.agents.writer import Writer

    # The "2" of the superscript and the ".2." of a key path come before the
    # typed 2. The deletion used to search the raw abstract and took the first
    # two sentences before the third.
    body = (
        "First, every $\\Delta R^2$ was at most \\val{results.a}. "
        "Second, item \\val{results.items.2.x} was kept. "
        "Third, 2 items were dropped."
    )
    stub = SimpleNamespace(
        ctx=SimpleNamespace(unknown_key_rewrites=0, log=[], deleted_sentences=[]),
        agent_name="writer",
        max_tokens=0,
        _icc_keys=Writer._icc_keys,
        _extract_latex=Writer._extract_latex,
        _call_llm_recovering=lambda prompt, **kwargs: body,  # the rewrite changes nothing
    )
    entries = [SimpleNamespace(key="results.a"), SimpleNamespace(key="results.items.2.x")]
    kept = Writer._revise_until_valid(
        stub, name="Abstract", body=body, allowed=[], entries=entries, abstract=True
    )
    assert "First, every" in kept and "Second, item" in kept
    assert "Third" not in kept
    assert [item["sentence"] for item in stub.ctx.deleted_sentences] == ["Third, 2 items were dropped."]
    assert stub.ctx.deleted_sentences[0]["reason"] == (
        "abstract sentence kept an unkeyed numeral after 1 rewrite"
    )
    assert any("read as notation" in str(item.get("message")) for item in stub.ctx.log)
