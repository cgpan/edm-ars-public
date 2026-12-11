"""The fix trial (2026-11-13, after run 10): the jargon rule for
"preregistered" writes a word that fits where the matched word stood.

The rule wrote "based on an analysis plan fixed before the analysis", which
fits only after a verb. Seven recorded 1j papers hold it before a noun, 26
times; dev round 99's paper has "with a based on an analysis plan fixed
before the analysis value-gain threshold". The sentences below are shaped
like the recorded ones.
"""
from __future__ import annotations

import pytest

from src.jargon import rewrite_jargon

OLD = "based on an analysis plan fixed before the analysis"


@pytest.mark.parametrize(
    "before, after",
    [
        (
            "The second is to evaluate the rule on a held-out cohort with a preregistered value-gain threshold.",
            "The second is to evaluate the rule on a held-out cohort with a pre-specified value-gain threshold.",
        ),
        (
            "A preregistered margin of half a percentage point would make the statement a test.",
            "A pre-specified margin of half a percentage point would make the statement a test.",
        ),
        ("The preregistered rule flags no item.", "The pre-specified rule flags no item."),
        ("We apply the pre-registered fit criteria.", "We apply the pre-specified fit criteria."),
        ("No preregistered fairness threshold exists.", "No pre-specified fairness threshold exists."),
    ],
)
def test_before_a_noun_the_sentence_still_reads(before: str, after: str) -> None:
    out, changed = rewrite_jargon(before)
    assert out == after
    assert OLD not in out
    assert [item["count"] for item in changed] == [1]
    assert changed[0]["why"] == "a public registration is claimed without one"
    assert changed[0]["replacement"] == "pre-specified"


@pytest.mark.parametrize(
    "before, after",
    [
        ("The analysis was pre-registered.", "The analysis was pre-specified."),
        ("The thresholds were preregistered before estimation.", "The thresholds were pre-specified before estimation."),
    ],
)
def test_after_a_verb_it_reads_as_before(before: str, after: str) -> None:
    out, _ = rewrite_jargon(before)
    assert out == after


@pytest.mark.parametrize(
    "before, after",
    [
        ("The threshold was not preregistered.", "The threshold was not publicly registered."),
        ("The thresholds were pre-specified but not preregistered.",
         "The thresholds were pre-specified but not publicly registered."),
        ("The analysis plan was specified before the analysis; it was not pre-registered.",
         "The analysis plan was specified before the analysis; it was not publicly registered."),
        ("The margin was never preregistered.", "The margin was never publicly registered."),
        ("It was neither published nor preregistered.", "It was neither published nor publicly registered."),
        ("This is a non-preregistered analysis.", "This is a non-registered analysis."),
        ("A nonpreregistered margin was used.", "A non-registered margin was used."),
        ("An unpreregistered margin was used.", "An unregistered margin was used."),
        ("Unpre-registered margins were used.", "Unregistered margins were used."),
        ("An un-preregistered margin was used.", "An unregistered margin was used."),
        ("The plan has not been preregistered.", "The plan has not been publicly registered."),
        ("The plan is not yet pre-registered.", "The plan is not yet publicly registered."),
        ("The thresholds weren't preregistered.", "The thresholds weren't publicly registered."),
        ("The thresholds weren’t preregistered.", "The thresholds weren’t publicly registered."),
        ("It was neither preregistered nor published.", "It was neither publicly registered nor published."),
        ("It has never been preregistered.", "It has never been publicly registered."),
        ("The plan has not yet been preregistered.", "The plan has not yet been publicly registered."),
        ("The plan isn't yet preregistered.", "The plan isn't yet publicly registered."),
        ("The plan hadn’t been pre-registered.", "The plan hadn’t been publicly registered."),
    ],
)
def test_a_denied_registration_stays_a_denial(before: str, after: str) -> None:
    # "not pre-specified" would deny that anything was fixed in advance, and
    # beside "pre-specified" it would contradict its own sentence. The two
    # prefixed forms keep their first sound, so "a" and "an" still fit.
    out, changed = rewrite_jargon(before)
    assert out == after
    assert "pre-specified" not in out.replace("were pre-specified but", "")
    assert "not pre-specified" not in out and "never pre-specified" not in out
    assert all(item["why"] == "a public registration is denied, not claimed" for item in changed)


def test_what_is_no_denial_is_not_taken_for_one() -> None:
    out, _ = rewrite_jargon("It was not only preregistered but also published.")
    assert out == "It was not only pre-specified but also published."
    # After "didn't" the word is no predicate: "publicly registered thresholds"
    # would claim the registration the rule exists to keep out.
    out, _ = rewrite_jargon("Why didn't preregistered thresholds prevent this?")
    assert out == "Why didn't pre-specified thresholds prevent this?"
    out, _ = rewrite_jargon("They cannot be preregistered now.")
    assert "publicly registered" not in out
    # A second pass changes nothing: the rules do not feed each other.
    for text in ("The threshold was not preregistered.", "A preregistered margin.", "An unpreregistered margin."):
        once, _ = rewrite_jargon(text)
        twice, changed = rewrite_jargon(once)
        assert twice == once and changed == []


def test_a_sentence_that_starts_with_the_word_keeps_its_capital() -> None:
    out, _ = rewrite_jargon("It held. Preregistered thresholds were used. PREREGISTERED rules too.")
    assert out == "It held. Pre-specified thresholds were used. Pre-specified rules too."


def test_no_public_registration_is_claimed() -> None:
    out, _ = rewrite_jargon("A preregistered, pre-registered and Preregistered plan.")
    assert "regist" not in out.lower()


def test_the_noun_rule_is_what_it_was() -> None:
    out, changed = rewrite_jargon("The margin comes from preregistration.")
    assert out == "The margin comes from a pre-specified internal analysis plan."
    assert changed[0]["replacement"] == "a pre-specified internal analysis plan"


def test_a_word_that_only_holds_the_letters_is_not_touched() -> None:
    text = "The preregisteredness index and the registered trial were not registered."
    out, changed = rewrite_jargon(text)
    assert out == text and changed == []
