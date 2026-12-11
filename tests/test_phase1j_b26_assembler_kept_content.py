"""Batch 26: a duplicate heading inside its own section loses the heading, not the text.

``enforce_single_sections`` leaves one Limitations section and at most one
Future Directions section. When a second heading of the same type sits INSIDE
the unique section, the code's own comment says "drop the heading, keep its
content where it is" and its record says "content kept in the unique section".
Until this batch the call removed the heading's whole block: 54 such actions in
47 of the 60 recorded Phase 1j runs, 332 sentences in those blocks before the
step and 3 after it.

The Phase 1f fixtures (tests/test_phase1f_style.py) already held this case and
no test asserted the text under the nested heading, which is how the defect
lived. These tests assert the text: the exact body that is left, where the kept
text then stands, what becomes of a sentence standing word for word in a stray
passage and in the kept block (batch 28 changed that: it stays in both), and
that the counts the enforcement exists for are unchanged.
"""
from __future__ import annotations

from typing import Any

from src import assembler

SHARED = "The first is the invariance ladder across sex."


def _paper() -> list[dict[str, Any]]:
    """A Discussion with its own Limitations and Future Work subsections, and the dedicated section.

    The headings are those of the recorded psychometric papers of dev round
    105. The sentence SHARED stands word for word in both future-work passages;
    that is this fixture's construction, not a property of a recorded paper.
    """
    return [
        {
            "name": "Discussion",
            "body": (
                "\\section{Discussion}\n\n"
                "\\subsection{Implications}\n\n"
                "The five items can be scored as a single scale.\n\n"
                "\\subsection{Limitations}\n\n"
                "The analytic population is tenth graders who answered the items. "
                "Item missingness is small and was not imputed.\n\n"
                "\\subsection{Future Work}\n\n"
                "Three studies would close the gaps this one leaves open. "
                + SHARED
                + " Estimating configural, metric, and scalar models would show "
                "whether latent means can be compared.\n"
            ),
        },
        {
            "name": "Limitations and Future Work",
            "body": (
                "\\section{Limitations and Future Work}\n\n"
                "The design has boundaries that the reader should hold in view.\n\n"
                "\\subsection{Future Work}\n\n"
                "Three studies would extend this one. "
                + SHARED
                + " The second is a longitudinal follow-up of the same students. "
                "The third is a replication in a later cohort.\n"
            ),
        },
    ]


def _text(sections: list[dict[str, Any]]) -> str:
    return "\n\n".join(str(section["body"]).strip() for section in sections)


def _actions(record: dict[str, Any]) -> list[str]:
    return [str(item.get("action")) for item in record["merged_headings"]]


def test_the_block_under_a_duplicate_heading_stays_in_its_section() -> None:
    enforced, record = assembler.enforce_single_sections(_paper())
    text = _text(enforced)
    assert record["limitations_after"] == 1, record
    assert record["future_directions_after"] == 1, record
    # The nested Future Work heading is gone ...
    assert "\\subsection{Future Work}" not in text
    assert any("content kept" in action for action in _actions(record)), record
    # ... and every sentence that stood under it is still in the paper.
    for sentence in (
        "Three studies would extend this one.",
        "The second is a longitudinal follow-up of the same students.",
        "The third is a replication in a later cohort.",
    ):
        assert sentence in text, sentence


def test_a_sentence_standing_word_for_word_in_both_passages_stays_in_both() -> None:
    """Changed by batch 28; until then this test pinned "survives once".

    In batch 26 the Discussion's Future Work passage was moved into the
    section and the sentence it shared with the section's own passage was
    dropped from it, which left that passage with a hole. From batch 28 a
    stray Future passage stays where the Writer put it, whole, and the host
    takes no sentence out of a paragraph: the sentence stands in both.
    """
    enforced, record = assembler.enforce_single_sections(_paper())
    text = _text(enforced)
    assert record["n_duplicate_sentences_dropped"] == 0, record
    assert text.count(SHARED) == 2, text


def test_a_limitations_subsection_inside_the_limitations_section_keeps_its_text() -> None:
    sections = [
        {"name": "Discussion", "body": "\\section{Discussion}\n\nThe rule gains nothing over treating all.\n"},
        {
            "name": "Limitations",
            "body": (
                "\\section{Limitations}\n\n"
                "Four boundaries apply.\n\n"
                "\\subsection{Statistical and Design Limitations}\n\n"
                "The estimates are unweighted. School identifiers are reconstructed. "
                "A single imputation understates uncertainty.\n\n"
                "\\subsection{Scope}\n\n"
                "The findings describe one cohort.\n"
            ),
        },
    ]
    enforced, record = assembler.enforce_single_sections(sections)
    text = _text(enforced)
    assert record["limitations_after"] == 1, record
    assert "\\subsection{Statistical and Design Limitations}" not in text
    for sentence in (
        "The estimates are unweighted.",
        "School identifiers are reconstructed.",
        "A single imputation understates uncertainty.",
        "The findings describe one cohort.",
        "Four boundaries apply.",
    ):
        assert sentence in text, sentence
    assert "\\subsection{Scope}" in text


def test_two_future_headings_in_one_section_and_no_future_section() -> None:
    sections = [
        {
            "name": "Discussion",
            "body": (
                "\\section{Discussion}\n\n"
                "The scale works as intended.\n\n"
                "\\subsection{Future Work}\n\n"
                "A follow-up should test invariance over time.\n\n"
                "\\subsection{Future Research on Fairness}\n\n"
                "A second study should test differential functioning by language.\n"
            ),
        },
        {"name": "Limitations", "body": "\\section{Limitations}\n\nThe sample is one cohort.\n"},
    ]
    enforced, record = assembler.enforce_single_sections(sections)
    text = _text(enforced)
    assert record["future_directions_after"] == 1, record
    assert "A follow-up should test invariance over time." in text
    assert "A second study should test differential functioning by language." in text
    assert "\\subsection{Future Research on Fairness}" not in text
    assert "\\subsection{Future Work}" in text


def test_a_deeper_heading_under_the_removed_one_is_untouched() -> None:
    sections = [
        {
            "name": "Limitations and Future Work",
            "body": (
                "\\section{Limitations and Future Work}\n\n"
                "The design is observational.\n\n"
                "\\subsection{Future Work}\n\n"
                "Two lines of work follow.\n\n"
                "\\subsubsection{Measurement}\n\n"
                "New items should be written for the identity facet.\n"
            ),
        }
    ]
    enforced, record = assembler.enforce_single_sections(sections)
    text = _text(enforced)
    assert "\\subsection{Future Work}" not in text
    assert "Two lines of work follow." in text
    assert "\\subsubsection{Measurement}" in text
    assert "New items should be written for the identity facet." in text
    assert record["future_directions_after"] == 1, record


def test_enforcement_stays_idempotent_and_loses_no_word_on_the_second_pass() -> None:
    once, _record = assembler.enforce_single_sections(_paper())
    twice, record2 = assembler.enforce_single_sections(once)
    assert _text(once) == _text(twice)
    assert record2["merged_headings"] == []
    assert record2["n_duplicate_sentences_dropped"] == 0


def test_the_body_left_is_the_input_less_the_heading_command() -> None:
    """Nothing but the heading command goes: the exact body is pinned."""
    sections = [
        {
            "name": "Limitations and Future Work",
            "body": (
                "\\section{Limitations and Future Work}\n\n"
                "The design is observational.\n\n"
                "\\subsection{Future Work}\n\n"
                "Two lines of work follow.\n"
            ),
        }
    ]
    enforced, record = assembler.enforce_single_sections(sections)
    assert enforced[0]["body"] == (
        "\\section{Limitations and Future Work}\n\n"
        "The design is observational.\n\n"
        "Two lines of work follow.\n"
    )
    assert record["merged_headings"] == [
        {
            "heading": "\\subsection{Future Work}",
            "action": "duplicate heading removed; content kept in the unique section",
        }
    ]
    assert record["moved_paragraphs"] == 0 and record["n_duplicate_sentences_dropped"] == 0


def test_the_kept_text_then_stands_under_the_heading_before_it() -> None:
    """Where "kept where it is" leaves the text when an unrelated subsection precedes.

    In 45 of the 46 recorded actions on a Future heading the section's own
    future work then stands, with no heading of its own, at the end of the
    subsection before it ("Threats to Identification", "What Was Not Tested").
    That is what the comment and the record have always said happens. It is
    pinned here so that a change of it is seen, not because it reads well.
    """
    sections = [
        {
            "name": "Limitations and Future Work",
            "body": (
                "\\section{Limitations and Future Work}\n\n"
                "\\subsection{Threats to Identification}\n\n"
                "Selection on observables is assumed.\n\n"
                "\\subsection{Future Work}\n\n"
                "A randomized design would remove the assumption.\n"
            ),
        }
    ]
    enforced, _record = assembler.enforce_single_sections(sections)
    assert enforced[0]["body"] == (
        "\\section{Limitations and Future Work}\n\n"
        "\\subsection{Threats to Identification}\n\n"
        "Selection on observables is assumed.\n\n"
        "A randomized design would remove the assumption.\n"
    )


def test_a_label_after_the_removed_heading_stays() -> None:
    """A \\label keeps its place so that a \\ref to it still resolves (to the unit it now stands in)."""
    sections = [
        {
            "name": "Limitations and Future Work",
            "body": (
                "\\section{Limitations and Future Work}\n\n"
                "The design is observational.\n\n"
                "\\subsection{Future Work}\\label{sec:future}\n\n"
                "Two lines of work follow.\n"
            ),
        }
    ]
    enforced, _record = assembler.enforce_single_sections(sections)
    assert enforced[0]["body"] == (
        "\\section{Limitations and Future Work}\n\n"
        "The design is observational.\n\n"
        "\\label{sec:future}\n\n"
        "Two lines of work follow.\n"
    )
