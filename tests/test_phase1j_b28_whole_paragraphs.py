"""Batch 28: the step that merges sections takes no sentence out of a paragraph.

Step 04 of finalize, ``assembler.enforce_single_sections``, calls no model. A
stray Limitations or Future passage was moved into the unique section with the
sentences that "restate" something there dropped one by one: 559 sentences in
the 60 recorded Phase 1j runs, leaving 285 paragraphs with holes. What stayed
could open on a word that pointed at the sentence removed ("Two further
limitations bound the claim. And the run was configured ...").

From this batch a stray paragraph moves whole or is left out, and it is left
out only when every sentence of it stands word for word in the section; a
placeholder is never read as a sentence; and a stray passage that names only
future work stays where the Writer put it. These tests pin the text.
"""
from __future__ import annotations

from typing import Any

from src import assembler


def _text(sections: list[dict[str, Any]]) -> str:
    return "\n\n".join(str(section["body"]).strip() for section in sections)


def _body(sections: list[dict[str, Any]], name: str) -> str:
    return next(str(s["body"]) for s in sections if s["name"] == name)


def _actions(record: dict[str, Any]) -> list[str]:
    return [str(item.get("action")) for item in record["merged_headings"]]


STRAY = (
    "Two further limitations bound the claim. "
    "The estimates are unweighted, so they describe the analytic sample. "
    "And the run was configured for one estimator only."
)


def _limitations_paper(stray: str = STRAY) -> list[dict[str, Any]]:
    return [
        {
            "name": "Discussion",
            "body": (
                "\\section{Discussion}\n\n"
                "\\subsection{Implications}\n\n"
                "The scale can be scored as one dimension.\n\n"
                "\\subsection{Limitations}\n\n" + stray + "\n"
            ),
        },
        {
            "name": "Limitations and Future Work",
            "body": (
                "\\section{Limitations and Future Work}\n\n"
                "The estimates are unweighted and describe the analytic sample only. "
                "School identifiers are reconstructed.\n"
            ),
        },
    ]


# ---------------------------------------------------------------------------
# Step 04: a stray paragraph moves whole or is not moved
# ---------------------------------------------------------------------------


def test_a_stray_paragraph_moves_whole_with_its_restating_sentence() -> None:
    enforced, record = assembler.enforce_single_sections(_limitations_paper())
    section = _body(enforced, "Limitations and Future Work")
    # The whole paragraph, as written: its second sentence restates the
    # section's first and stays, so that "Two further limitations" still has
    # two and "And the run ..." still follows something.
    assert STRAY in section, section
    assert record["moved_paragraphs"] == 1, record
    assert record["n_restating_sentences_kept"] == 1, record
    assert record["n_duplicate_sentences_dropped"] == 0, record
    assert record["n_paragraphs_left_out"] == 0, record
    assert "\\subsection{Limitations}" not in _text(enforced)
    assert record["limitations_after"] == 1, record


def test_the_section_is_exactly_its_own_text_then_the_moved_paragraph() -> None:
    enforced, _record = assembler.enforce_single_sections(_limitations_paper())
    assert _body(enforced, "Limitations and Future Work") == (
        "\\section{Limitations and Future Work}\n\n"
        "The estimates are unweighted and describe the analytic sample only. "
        "School identifiers are reconstructed.\n\n" + STRAY + "\n"
    )
    assert _body(enforced, "Discussion") == (
        "\\section{Discussion}\n\n"
        "\\subsection{Implications}\n\n"
        "The scale can be scored as one dimension.\n"
    )


def test_a_paragraph_that_stands_word_for_word_in_the_section_is_left_out() -> None:
    repeat = (
        "The estimates are unweighted and describe the analytic sample only. "
        "School identifiers are reconstructed."
    )
    enforced, record = assembler.enforce_single_sections(_limitations_paper(repeat))
    section = _body(enforced, "Limitations and Future Work")
    assert section.count("School identifiers are reconstructed.") == 1, section
    assert record["n_paragraphs_left_out"] == 1, record
    assert record["moved_paragraphs"] == 0, record
    assert record["n_duplicate_sentences_dropped"] == 2, record
    assert record["paragraphs_left_out"] == [
        {"n_sentences": 2, "text": repeat}
    ], record
    assert record["n_restating_sentences_kept"] == 0, record


def test_a_paragraph_that_restates_in_other_words_moves_whole() -> None:
    # Every sentence here "restates" the section by the step's weak test (65
    # percent of the content words of the shorter sentence), and the second
    # says something the section does not. Until this batch the weak test
    # decided: the whole paragraph went, and the paper lost the clause.
    reworded = (
        "The estimates are unweighted, so they describe the analytic sample. "
        "School identifiers are reconstructed here and the study makes no causal claim."
    )
    enforced, record = assembler.enforce_single_sections(_limitations_paper(reworded))
    section = _body(enforced, "Limitations and Future Work")
    assert reworded in section, section
    assert "the study makes no causal claim" in section
    assert record["n_paragraphs_left_out"] == 0, record
    assert record["n_restating_sentences_kept"] == 2, record
    assert record["n_duplicate_sentences_dropped"] == 0, record


def test_a_sentence_with_another_number_key_is_another_sentence() -> None:
    # The recorded case (r93_x1mtheff_itr): the stray paragraph gives the
    # maximum, the section the minimum. The weak test strips every key and
    # called the two the same sentence.
    sections = _limitations_paper(
        "Clusters hold a median of \\val{a.median} students and a maximum of \\val{a.max}."
    )
    sections[1]["body"] = (
        "\\section{Limitations and Future Work}\n\n"
        "Clusters hold a median of \\val{a.median} students and a minimum of \\val{a.min}.\n"
    )
    enforced, record = assembler.enforce_single_sections(sections)
    section = _body(enforced, "Limitations and Future Work")
    assert "a maximum of \\val{a.max}." in section, section
    assert "a minimum of \\val{a.min}." in section, section
    assert record["n_paragraphs_left_out"] == 0, record
    assert record["moved_paragraphs"] == 1, record


def test_the_same_sentence_with_the_same_key_is_left_out() -> None:
    sentence = "Clusters hold a median of \\val{a.median} students and a minimum of \\val{a.min}."
    sections = _limitations_paper(sentence)
    sections[1]["body"] = "\\section{Limitations and Future Work}\n\n" + sentence + "\n"
    enforced, record = assembler.enforce_single_sections(sections)
    section = _body(enforced, "Limitations and Future Work")
    assert section.count(sentence) == 1, section
    assert record["n_paragraphs_left_out"] == 1, record


def test_a_paragraph_with_display_math_that_is_not_in_the_section_moves_as_written() -> None:
    # Display math gives a paragraph no rule of its own: it moves because its
    # sentence is not in the section, and the test pins that the math comes
    # through byte for byte. (The same paragraph standing word for word in
    # the section would be left out like any other.)
    stray = "The estimand is \\[ \\tau = E[Y(1) - Y(0)] \\] and it is identified only under overlap."
    enforced, record = assembler.enforce_single_sections(_limitations_paper(stray))
    assert stray in _body(enforced, "Limitations and Future Work")
    assert record["n_paragraphs_left_out"] == 0, record


def test_one_new_sentence_is_enough_to_move_the_whole_paragraph() -> None:
    mixed = (
        "The estimates are unweighted and describe the analytic sample only. "
        "School identifiers are reconstructed. "
        "No sensitivity analysis was run."
    )
    enforced, record = assembler.enforce_single_sections(_limitations_paper(mixed))
    section = _body(enforced, "Limitations and Future Work")
    assert mixed in section, section
    assert record["n_paragraphs_left_out"] == 0, record
    assert record["n_restating_sentences_kept"] == 2, record
    assert record["n_duplicate_sentences_dropped"] == 0, record


def test_a_later_stray_paragraph_is_compared_with_one_moved_before_it() -> None:
    twice = STRAY + "\n\n" + STRAY
    enforced, record = assembler.enforce_single_sections(_limitations_paper(twice))
    section = _body(enforced, "Limitations and Future Work")
    assert section.count("Two further limitations bound the claim.") == 1, section
    assert record["moved_paragraphs"] == 1, record
    assert record["n_paragraphs_left_out"] == 1, record


def test_a_placeholder_is_never_a_sentence() -> None:
    # The words of the id ("figure", "ladder") stand in a sentence of the
    # section. Read as a sentence, the placeholder "restated" it and was
    # dropped: 7 of the 18 paragraphs the old step dropped whole.
    sections = _limitations_paper("The ladder was fitted once.\n\n[[FIGURE:ladder_fit]]")
    sections[1]["body"] = (
        "\\section{Limitations and Future Work}\n\n"
        "The figure of the ladder shows one fit.\n"
    )
    enforced, record = assembler.enforce_single_sections(sections)
    section = _body(enforced, "Limitations and Future Work")
    assert "[[FIGURE:ladder_fit]]" in section, section
    assert "The ladder was fitted once." in section, section
    assert record["n_paragraphs_left_out"] == 0, record
    assert record["n_duplicate_sentences_dropped"] == 0, record


def test_the_placeholder_of_a_paragraph_left_out_is_moved_alone() -> None:
    stray = "School identifiers are reconstructed.\n[[TABLE:tab1_sample]]"
    sections = _limitations_paper(stray)
    sections[1]["body"] = (
        "\\section{Limitations and Future Work}\n\n"
        "School identifiers are reconstructed. The sample table lists them.\n"
    )
    enforced, record = assembler.enforce_single_sections(sections)
    section = _body(enforced, "Limitations and Future Work")
    assert record["n_paragraphs_left_out"] == 1, record
    assert section.count("School identifiers are reconstructed.") == 1, section
    assert section.count("[[TABLE:tab1_sample]]") == 1, section
    assert "[[TABLE:tab1_sample]]" not in _body(enforced, "Discussion")
    # Only the paragraph's sentence was compared; the placeholder was not.
    assert record["n_duplicate_sentences_dropped"] == 1, record
    assert record["moved_paragraphs"] == 0, record


def test_a_paragraph_with_a_display_block_moves_whole() -> None:
    stray = (
        "The estimand is the contrast\n"
        "\\begin{equation}\n\\tau = E[Y(1) - Y(0)]\n\\end{equation}\n"
        "which is identified only under overlap."
    )
    enforced, record = assembler.enforce_single_sections(_limitations_paper(stray))
    section = _body(enforced, "Limitations and Future Work")
    assert stray in section, section
    assert record["warnings"] == [], record
    assert record["moved_paragraphs"] == 1, record


# ---------------------------------------------------------------------------
# Step 04: a stray Future passage stays where the Writer put it
# ---------------------------------------------------------------------------

SHARED = "The first is the invariance ladder across sex."


def _future_paper() -> list[dict[str, Any]]:
    return [
        {
            "name": "Discussion",
            "body": (
                "\\section{Discussion}\n\n"
                "\\subsection{Implications}\n\n"
                "The five items can be scored as a single scale.\n\n"
                "\\subsection{Future Work}\n\n"
                "Three studies would close the gaps this one leaves open. "
                + SHARED
                + " Estimating scalar models would show whether means can be compared.\n"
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
                + " The second is a longitudinal follow-up of the same students.\n"
            ),
        },
    ]


def test_a_stray_future_passage_keeps_its_place_and_loses_its_heading() -> None:
    enforced, record = assembler.enforce_single_sections(_future_paper())
    assert _body(enforced, "Discussion") == (
        "\\section{Discussion}\n\n"
        "\\subsection{Implications}\n\n"
        "The five items can be scored as a single scale.\n\n"
        "Three studies would close the gaps this one leaves open. "
        + SHARED
        + " Estimating scalar models would show whether means can be compared.\n"
    )
    assert _body(enforced, "Limitations and Future Work") == (
        "\\section{Limitations and Future Work}\n\n"
        "The design has boundaries that the reader should hold in view.\n\n"
        "Three studies would extend this one. "
        + SHARED
        + " The second is a longitudinal follow-up of the same students.\n"
    )
    assert record["future_directions_after"] == 1, record
    assert record["limitations_after"] == 1, record
    assert record["moved_paragraphs"] == 0, record
    assert record["n_duplicate_sentences_dropped"] == 0, record
    assert (
        "stray Future Directions heading removed; content kept where it stands"
        in _actions(record)
    ), record


def test_a_stray_heading_that_names_both_still_moves_into_the_section() -> None:
    sections = _future_paper()
    sections[0]["body"] = sections[0]["body"].replace(
        "\\subsection{Future Work}", "\\subsection{Limitations and Future Work}"
    )
    enforced, record = assembler.enforce_single_sections(sections)
    discussion = _body(enforced, "Discussion")
    section = _body(enforced, "Limitations and Future Work")
    assert "Three studies would close the gaps" not in discussion, discussion
    assert (
        "Three studies would close the gaps this one leaves open. "
        + SHARED
        + " Estimating scalar models would show whether means can be compared."
    ) in section, section
    assert record["moved_paragraphs"] == 1, record
    assert record["limitations_after"] == 1 and record["future_directions_after"] == 1
    # The whole section, pinned: its own opening, the moved passage, then its
    # own list of future work with the heading gone. Two lists stand side by
    # side; that is the Writer's doubling, kept whole and not hidden.
    assert section == (
        "\\section{Limitations and Future Work}\n\n"
        "The design has boundaries that the reader should hold in view.\n\n"
        "Three studies would close the gaps this one leaves open. "
        + SHARED
        + " Estimating scalar models would show whether means can be compared.\n\n"
        "Three studies would extend this one. "
        + SHARED
        + " The second is a longitudinal follow-up of the same students.\n"
    )


def test_two_future_subsections_and_no_future_section_both_keep_their_place() -> None:
    sections = [
        {
            "name": "Discussion",
            "body": (
                "\\section{Discussion}\n\nThe scale holds.\n\n"
                "\\subsection{Future Work}\n\nA longer panel would help.\n"
            ),
        },
        {
            "name": "Limitations",
            "body": (
                "\\section{Limitations}\n\nThe sample is one cohort.\n\n"
                "\\subsection{Future Research}\n\nA second cohort would test this.\n"
            ),
        },
    ]
    enforced, record = assembler.enforce_single_sections(sections)
    assert _body(enforced, "Discussion") == (
        "\\section{Discussion}\n\nThe scale holds.\n\n"
        "\\subsection{Future Work}\n\nA longer panel would help.\n"
    )
    assert _body(enforced, "Limitations") == (
        "\\section{Limitations}\n\nThe sample is one cohort.\n\n"
        "A second cohort would test this.\n"
    )
    assert record["future_directions_after"] == 1, record
