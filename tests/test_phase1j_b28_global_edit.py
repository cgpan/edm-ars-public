"""Batch 28: the style pass's model-free edit takes nothing out of the paper.

Step 12 of finalize begins with ``style_pass.global_edit``, which calls no
model. It looked for a sentence that stands three times and for a limitation
that is stated in more than two sections, and until this batch it removed
them from wherever they stood: 92 sentences in the 60 recorded Phase 1j runs.
What stayed could open on a word that pointed at the sentence removed ("Of
the N students in the extract, ..." taken out, the paragraph then opening
"The split was drawn before trimming, so ..."). Where the repeat was a
paragraph of its own, the paragraph after it was left opening its subsection
the same way.

From this batch the edit removes no sentence and no paragraph. It counts what
it found and logs each one as kept in place.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.style_pass import global_edit, split_tex_document

CAVEAT = "The invariance ladder did not execute for either grouping variable in this study."

REPEATS_TEX = (
    "\\documentclass{article}\n\\begin{document}\n"
    "\\section{Method}\n"
    "We fit the measurement models with a clustered estimator. " + CAVEAT + "\n\n"
    "\\section{Results}\n"
    + CAVEAT + " It was planned for sex and for race, and both are reported as not run.\n\n"
    "\\section{Discussion}\n"
    "The design bounds what the estimates can say. " + CAVEAT + "\n\n"
    "\\section{Limitations}\n"
    + CAVEAT + "\n\n"
    "\\section{Conclusion}\n"
    + CAVEAT + "\n"
    "\\end{document}\n"
)


def _edit(tmp_path: Path, tex: str) -> tuple[dict[str, Any], str, list[dict[str, Any]]]:
    document = split_tex_document(tex)
    log_path = tmp_path / "rewrites.json"
    record = global_edit(document, log=lambda message: None, rewrites_path=str(log_path))
    attempts = json.loads(log_path.read_text())["attempts"] if log_path.exists() else []
    return record, document.serialise(), attempts


def test_a_repeated_limitation_stays_wherever_it_stands(tmp_path: Path) -> None:
    record, text, attempts = _edit(tmp_path, REPEATS_TEX)
    assert text == REPEATS_TEX
    # Found in five sections: kept where it arises (Method) and in
    # Limitations by the rule; the three others are the restatements the old
    # edit removed.
    assert record["n_limitation_themes"] >= 1, record
    assert record["n_limitation_mentions_kept_in_place"] == 3, record
    assert record["n_limitation_mentions_dropped"] == 0, record
    logged = [a for a in attempts if a["kind"] == "global_edit_duplicate_limitation"]
    assert len(logged) == 3, attempts
    assert all(a["accepted"] is False for a in logged), logged
    assert all("kept in place" in " ".join(a["reasons"]) for a in logged), logged
    assert all(a["output"] == a["original"] for a in logged), logged


def test_a_sentence_standing_three_times_stays_three_times(tmp_path: Path) -> None:
    fact = "The sample covers the ninth-grade cohort of the survey in full."
    tex = (
        "\\begin{document}\n"
        "\\section{Method}\n" + fact + " It was drawn in two stages.\n\n"
        "\\section{Results}\n" + fact + " It has two strata.\n\n"
        "\\section{Discussion}\n" + fact + "\n"
        "\\end{document}\n"
    )
    record, text, attempts = _edit(tmp_path, tex)
    assert text == tex
    assert record["n_duplicate_sentence_groups"] == 1, record
    assert record["n_duplicate_sentences_kept_in_place"] == 2, record
    assert record["n_duplicate_sentences_dropped"] == 0, record
    logged = [a for a in attempts if a["kind"] == "global_edit_duplicate_sentence"]
    assert len(logged) == 2 and not any(a["accepted"] for a in logged), attempts


def test_a_repeat_that_opens_a_subsection_stays_before_the_paragraph_that_points_at_it(
    tmp_path: Path,
) -> None:
    # The recorded shape (r97_ho_itr_apmath_college, Results): the repeat was
    # a paragraph of its own, the old edit removed it, and the subsection then
    # opened "The split was drawn before trimming, so ...".
    flow = "Of the students in the extract, most remained after data preparation in this study."
    tex = (
        "\\begin{document}\n"
        "\\section{Method}\n" + flow + " The sample is one cohort.\n\n"
        "\\section{Results}\n\\subsection{Sample and Evaluation Split}\n" + flow + "\n\n"
        "The split was drawn before trimming, so the two partitions are subsets of them.\n\n"
        "\\section{Limitations}\n" + flow + " Attrition is not random.\n"
        "\\end{document}\n"
    )
    record, text, _attempts = _edit(tmp_path, tex)
    assert text == tex
    assert (
        "\\subsection{Sample and Evaluation Split}\n" + flow + "\n\nThe split was drawn"
    ) in text
    assert record["n_duplicate_sentences_kept_in_place"] == 2, record
