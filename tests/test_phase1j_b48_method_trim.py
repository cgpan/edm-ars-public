"""Batch 48.2 (2026-11-20): a Method sentence keeps its words when its unsupported
parenthetical citation goes (the citation-fidelity step only).

Round 110's psychometric Method lost its statement of the primary analysis ("A
graded-response model \\parencite{seed_chalmers2012} is fitted to the four items
...") when the judge found the citation unsupported: WP2 deletes a sentence whose
only citation leaves. The same sentence cited to Chalmers (2012) went in rounds
92, 93, 94 and 105 too. In the fidelity step a sentence under the top-level
Method heading whose citations of the unsupported key are all parenthetical now
loses the key and keeps its words, recorded under trimmed_method_sentence. A
narrative citation, and every sentence outside the Method, follow WP2 as before;
WP2's other callers are unchanged.

The fixtures are excerpts of the recorded runs carried here (the copy has no
round-110 folder). The abstracts are stand-ins written for these tests, not the
published texts. Nothing is written into a recorded output/ folder.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from src.citation_fidelity import (
    apply_citation_drops,
    collect_citing_sentences,
    run_citation_fidelity,
)
from src.citations import (
    _normalized_sentence,
    reconcile_citations,
    remove_citations_by_sentence,
)

DOC = "\\documentclass{apa7}\n\\begin{document}\n{body}\n\\end{document}\n"
THETA_0 = "results.measurement_results.P4_grm.theta_grid.0"
THETA_24 = "results.measurement_results.P4_grm.theta_grid.24"

CHALMERS_TITLE = "Stand-in title for the R package seed_chalmers2012"
CHEN_TITLE = "Stand-in title for seed_chen2007"
MILLSAP_TITLE = "Stand-in title for seed_millsap2011"
WORKS = [
    {"paperId": "seed_chalmers2012", "title": CHALMERS_TITLE, "authors": ["R. P. Chalmers"],
     "year": 2012, "abstract": "Stand-in abstract: software for item response models in R."},
    {"paperId": "seed_chen2007", "title": CHEN_TITLE, "authors": ["F. F. Chen"],
     "year": 2007, "abstract": "Stand-in abstract: change-in-fit indexes under invariance."},
    {"paperId": "seed_millsap2011", "title": MILLSAP_TITLE, "authors": ["R. E. Millsap"],
     "year": 2011, "abstract": "Stand-in abstract: statistical approaches to invariance."},
]

# Round 110, the psychometric run: its Introduction sentence (deleted whole in
# the run) and its Method's graded-response sentence (chain step 07, line 324).
INTRO_SENTENCE = (
    "Item response theory supplies the complementary view: a graded-response model "
    "estimates how sharply each item separates students near its thresholds and yields a "
    "test information curve that says exactly where the instrument is precise and where it "
    "is not \\parencite{seed_chalmers2012}."
)
GRM_SENTENCE = (
    "A graded-response model \\parencite{seed_chalmers2012} is fitted to the four items, "
    "yielding a discrimination parameter and three category thresholds per item, a test "
    "information function evaluated on a grid of \\val{" + THETA_0 + "} to \\val{" + THETA_24
    + "} in steps of a quarter, and a marginal reliability obtained by integrating the test "
    "information over the assumed latent distribution."
)
GRM_KEPT = GRM_SENTENCE.replace(" \\parencite{seed_chalmers2012}", "")
METHOD = (
    "\\section{Method}\n\\subsection{Analytic Strategy}\n"
    "\\subsubsection{Graded-response calibration}\n\n"
    "The fourth procedure is the primary analysis. " + GRM_SENTENCE
    + " Convergence is checked and reported.\n\n"
)
# Round 1 (p1j_r1_ho_psy_interest_identity_invariance_r1): a Results sentence
# deleted with its only, parenthetical citation.
RESULTS_SENTENCE = (
    "Every step in both ladders satisfies the decision rule that a step holds if and only "
    "if the change in CFI is at least $-0.01$ and the change in RMSEA is at most $0.015$ "
    "\\parencite{seed_chen2007}."
)
# Round 105 (p1j_r105_psy_hsls_matheff_invariance_r1): a Method sentence with a
# narrative citation.
NARRATIVE_SENTENCE = (
    "A step holds if and only if the change in CFI is at least $-0.01$ and the change in "
    "RMSEA is at most $0.015$ relative to the preceding step, the change-in-fit criteria of "
    "\\textcite{seed_chen2007}."
)


def _doc(body: str) -> str:
    return DOC.replace("{body}", body)


class _Judge:
    """A stub judge: records each judge prompt, labels a work by its title."""

    def __init__(self, labels: dict[str, str]) -> None:
        self.labels = labels
        self.prompts: list[str] = []

    def __call__(self, prompt: str) -> str:
        # The step's rewrite path sends the bare sentence to this callable as
        # if it were a writer (src/rewrite_contract.py); only judge prompts
        # count, and the rewrite fails as it does in the recorded runs.
        if not prompt.startswith("You are a citation-fidelity judge"):
            raise RuntimeError("not a judge prompt")
        self.prompts.append(prompt)
        title = re.search(r"^Title: (.*)$", prompt, re.M).group(1)
        return json.dumps({"label": self.labels.get(title, "supported"), "reason": "stub"})


def _run(tmp_path: Path, body: str) -> Path:
    run = tmp_path / "run"
    run.mkdir()
    (run / "paper.tex").write_text(_doc(body), encoding="utf-8")
    (run / "literature_context.json").write_text(json.dumps({"papers": WORKS}), encoding="utf-8")
    return run


def test_a_method_sentence_keeps_its_words_when_its_parenthetical_citation_goes(tmp_path: Path) -> None:
    body = (
        "\\section{Introduction}\n" + INTRO_SENTENCE + " The scale has four items.\n\n"
        + METHOD
        + "\\section{Results}\n\\subsection{Scalar Invariance Holds}\n"
        + RESULTS_SENTENCE + " The ladder is complete.\n"
    )
    run = _run(tmp_path, body)
    judge = _Judge({CHALMERS_TITLE: "unsupported", CHEN_TITLE: "unsupported"})
    report = run_citation_fidelity(run, None, None, judge)
    tex = (run / "paper.tex").read_text(encoding="utf-8")
    # The Method keeps its statement of the primary analysis, without the citation
    # and with no double space where it stood.
    assert "The fourth procedure is the primary analysis. " + GRM_KEPT + " Convergence" in tex
    assert "A graded-response model is fitted to the four items" in tex
    assert "seed_chalmers2012" not in tex
    # Outside the Method the rule is WP2's: the sentence goes whole.
    assert "Item response theory supplies" not in tex and "The scale has four items." in tex
    assert "Every step in both ladders" not in tex and "The ladder is complete." in tex
    removals = report["citation_removals"]
    trims = [entry for removal in removals for entry in removal["trimmed_method_sentence"]]
    deleted = [entry["sentence"] for removal in removals for entry in removal["deleted"]]
    assert len(trims) == 1
    (trim,) = trims
    assert trim["top_section"] == "Method" and trim["section"] == "Graded-response calibration"
    assert trim["keys"] == ["seed_chalmers2012"]
    assert trim["action"] == "method_sentence_citation_trimmed"
    assert "A graded-response model is fitted" in trim["sentence"]
    assert "\\parencite{seed_chalmers2012}" in trim["before"]
    assert "Method" in trim["reason"] and "parenthetical" in trim["reason"]
    assert len(deleted) == 2
    assert any(text.startswith("Item response theory") for text in deleted)
    assert any(text.startswith("Every step in both ladders") for text in deleted)
    assert report["dropped_keys"] == ["seed_chalmers2012", "seed_chen2007"]
    assert report["pass"] is True and report["n_drop_not_applied"] == 0


def test_a_narrative_citation_in_the_method_still_takes_its_sentence(tmp_path: Path) -> None:
    body = (
        "\\section{Method}\n\\subsection{Measurement Invariance}\n"
        "Invariance is tested in steps. " + NARRATIVE_SENTENCE + " Partial invariance is not used.\n"
    )
    run = _run(tmp_path, body)
    report = run_citation_fidelity(run, None, None, _Judge({CHEN_TITLE: "unsupported"}))
    tex = (run / "paper.tex").read_text(encoding="utf-8")
    assert "change-in-fit criteria" not in tex and "Partial invariance is not used." in tex
    (removal,) = report["citation_removals"]
    assert removal["trimmed_method_sentence"] == []
    assert [entry["sentence"][:12] for entry in removal["deleted"]] == ["A step holds"]


def test_the_first_sentence_under_the_method_heading_is_read_as_method() -> None:
    # Its span begins before \section{Method}; the citation's position is read.
    tex = _doc(
        "\\section{Literature}\nPrior work is mixed.\n\n\\section{Method}\n"
        "The calibration of record is a graded-response model for the four ordered items "
        "\\parencite{seed_chalmers2012}.\nThe items are coded zero to three.\n"
    )
    out, record = remove_citations_by_sentence(
        tex, ["seed_chalmers2012"], reason="unsupported", method_section="Method"
    )
    assert (
        "\\section{Method}\nThe calibration of record is a graded-response model for the four "
        "ordered items.\nThe items are coded zero to three." in out
    )
    assert "Prior work is mixed." in out
    assert record["deleted"] == [] and len(record["trimmed_method_sentence"]) == 1
    assert record["trimmed_method_sentence"][0]["section"] == "Method"


def test_lists_and_narrative_sources_of_other_keys_in_a_method_sentence() -> None:
    tex = _doc(
        "\\section{Method}\n"
        "The model is fitted in mirt \\parencite{bad1} and checked with lavaan "
        "\\parencite{good1, bad2}, as \\textcite{good2} recommend.\n"
    )
    out, record = remove_citations_by_sentence(
        tex, ["bad1", "bad2"], reason="unsupported", method_section="Method"
    )
    assert (
        "The model is fitted in mirt and checked with lavaan \\parencite{good1}, as "
        "\\textcite{good2} recommend." in out
    )
    assert record["deleted"] == [] and record["trimmed"] == []
    assert record["trimmed_method_sentence"][0]["keys"] == ["bad1", "bad2"]
    assert record["n_citations_removed"] == 2


def test_the_method_trim_is_the_fidelity_step_s_alone() -> None:
    tex = _doc(
        "\\section{Introduction}\nInvariance matters \\parencite{seed_millsap2011}.\n\n" + METHOD
    )
    (span,) = [s for s in collect_citing_sentences(tex) if "seed_chalmers2012" in s["keys"]]
    sentence = _normalized_sentence(tex[span["sentence_start"]:span["sentence_end"]])
    # The fidelity step's call keeps the words.
    kept, removals, dropped, _groups, failed = apply_citation_drops(
        tex, [(sentence, "seed_chalmers2012")]
    )
    assert GRM_KEPT in kept and dropped == ["seed_chalmers2012"] and failed == []
    assert len(removals[0]["trimmed_method_sentence"]) == 1
    # WP2's other callers: the same sentence goes whole, and the record is as before.
    out, record = remove_citations_by_sentence(tex, ["seed_chalmers2012"], reason="invented key")
    assert "A graded-response model" not in out and len(record["deleted"]) == 1
    assert "trimmed_method_sentence" not in record
    # reconcile_citations: seed_chalmers2012 is in neither the pool nor the bib.
    millsap = {"paperId": "seed_millsap2011", "title": MILLSAP_TITLE, "year": 2011}
    out, _bib, stats = reconcile_citations(tex, "", [millsap])
    assert stats["invented_keys"] == ["seed_chalmers2012"]
    assert "A graded-response model" not in out
    assert "trimmed_method_sentence" not in stats["citation_removal"]


# ---------------------------------------------------------------------------
# After the diff review (reviews/n30/fresh_review_b48_diff.md)
# ---------------------------------------------------------------------------

# Must 1: a citation in a braced structure under the Method is not running prose.
# WP2 defers such a sentence; the key's drop is not applied and release blocks.
BRACED_UNDER_METHOD = {
    "caption": (
        "\\section{Method}\nThe scale has four items.\n\n"
        "\\begin{figure}\n\\centering\n"
        "\\caption{Test information of the four-item scale \\parencite{seed_chalmers2012}.}\n"
        "\\end{figure}\n\nThe items are coded zero to three.\n"
    ),
    "table cell": (
        "\\section{Method}\nThe scale has four items.\n\n"
        "\\begin{table}\n\\caption{Instruments.}\n\\begin{tabular}{ll}\n"
        "Scale & Calibration software \\\\\n"
        "Self-efficacy & \\parencite{seed_chalmers2012} \\\\\n"
        "\\end{tabular}\n\\end{table}\n\nThe items are coded zero to three.\n"
    ),
    "footnote": (
        "\\section{Method}\nThe scale has four items.\\footnote{The calibration "
        "follows \\parencite{seed_chalmers2012}.} The items are coded zero to three.\n"
    ),
}


@pytest.mark.parametrize("structure", sorted(BRACED_UNDER_METHOD))
def test_a_braced_structure_under_the_method_is_deferred_and_blocks_as_before(
    tmp_path: Path, structure: str
) -> None:
    body = BRACED_UNDER_METHOD[structure]
    run = _run(tmp_path, body)
    report = run_citation_fidelity(run, None, None, _Judge({CHALMERS_TITLE: "unsupported"}))
    # As on b115: the citation is left where it is, its drop is not applied,
    # and the report does not pass.
    assert (run / "paper.tex").read_text(encoding="utf-8") == _doc(body)
    assert report["drop_not_applied"] == ["seed_chalmers2012"]
    assert report["pass"] is False
    (removal,) = report["citation_removals"]
    assert len(removal["deferred"]) == 1 and removal["deleted"] == []
    assert removal.get("trimmed_method_sentence", []) == []


# Should 1: a trimmed sentence must pass WP2's own test for a rewritten one.
@pytest.mark.parametrize(
    "sentence, gone",
    [
        # A parenthetical command used as the subject: the trim would leave
        # "provides the estimator for them." (a lowercase start).
        ("\\parencite{seed_chalmers2012} provides the estimator for them.", "provides the estimator"),
        # A bare \cite in the Writer's own parentheses: the trim would leave
        # "mirt  to" (a double space).
        ("The model is fitted in mirt (\\cite{seed_chalmers2012}) to the four items.", "fitted in mirt"),
    ],
)
def test_a_trim_wp2_would_not_accept_as_a_rewrite_falls_back_to_wp2(sentence: str, gone: str) -> None:
    tex = _doc(
        "\\section{Method}\nThe items are ordinal. " + sentence + " The scale has four items.\n"
    )
    out, record = remove_citations_by_sentence(
        tex, ["seed_chalmers2012"], reason="unsupported", method_section="Method"
    )
    assert gone not in out and "seed_chalmers2012" not in out
    assert "The items are ordinal. The scale has four items." in out
    assert len(record["deleted"]) == 1 and record["trimmed_method_sentence"] == []


# Should 2: round 105's shape (p1j_r105_ho_psy_efficacy_calibration_r1): the
# sentence's span begins with a table's end and a heading.
TABLE_THEN_HEADING = (
    "\\section{Method}\nThe four items are listed in the table.\n\n"
    "\\begin{table}\n\\begin{threeparttable}\n\\caption{Standardized loadings.}\n"
    "\\begin{tabular}{lr}\nItem & Loading \\\\\n\\end{tabular}\n"
    "\\begin{tablenotes}\\footnotesize\n\\item \\textit{Note.} Loadings are standardized.\n"
    "\\end{tablenotes}\n\\end{threeparttable}\n\\end{table}\n\n"
    "\\subsection{Graded-Response Calibration}\n\n"
    "The calibration of record is a graded response model \\parencite{seed_chalmers2012}, "
    "the item response model for ordered polytomous items. For each item the model "
    "estimates a discrimination parameter.\n"
)


def test_the_trim_edits_and_records_the_sentence_alone_not_the_table_or_heading() -> None:
    tex = _doc(TABLE_THEN_HEADING)
    out, record = remove_citations_by_sentence(
        tex, ["seed_chalmers2012"], reason="unsupported", method_section="Method"
    )
    assert TABLE_THEN_HEADING.replace(" \\parencite{seed_chalmers2012}", "") in out
    (trim,) = record["trimmed_method_sentence"]
    assert trim["before"] == (
        "The calibration of record is a graded response model \\parencite{seed_chalmers2012}, "
        "the item response model for ordered polytomous items."
    )
    assert trim["sentence"] == (
        "The calibration of record is a graded response model, the item response model "
        "for ordered polytomous items."
    )
    assert trim["section"] == "Graded-Response Calibration"


# The diff review's second look: must 1's second half. The first unsupported
# citation is running prose, so _prose_span accepts the sentence; a second one,
# the same key, sits in a footnote. 75a849d trimmed both and left
# "\footnote{The calibration follows.}"; b115 deletes the sentence whole.
PROSE_THEN_FOOTNOTE = (
    "\\section{Method}\nThe items are ordinal. A graded-response model "
    "\\parencite{seed_chalmers2012} is fitted to the four items, as in the software's "
    "manual\\footnote{The calibration follows \\parencite{seed_chalmers2012}.}. "
    "The scale has four items.\n"
)


def test_a_later_unsupported_citation_in_a_footnote_sends_the_sentence_to_wp2(
    tmp_path: Path,
) -> None:
    run = _run(tmp_path, PROSE_THEN_FOOTNOTE)
    report = run_citation_fidelity(run, None, None, _Judge({CHALMERS_TITLE: "unsupported"}))
    tex = (run / "paper.tex").read_text(encoding="utf-8")
    # As on b115: the sentence goes whole, its footnote with it.
    assert "seed_chalmers2012" not in tex
    assert "\\footnote{The calibration follows.}" not in tex and "\\footnote" not in tex
    assert "\\section{Method}\nThe items are ordinal. The scale has four items." in tex
    (removal,) = report["citation_removals"]
    assert len(removal["deleted"]) == 1 and removal["deferred"] == []
    assert removal.get("trimmed_method_sentence", []) == []
    assert report["drop_not_applied"] == [] and report["pass"] is True
