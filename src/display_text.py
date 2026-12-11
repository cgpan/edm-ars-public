"""Phase 1h section 4.3 (J13): reader sentences that cite a display.

The 1g assembler wrote "Table 2 reports college-Attendance Probabilities for
Alternative Assignment Rules": it took the display's title-case title and
lower-cased only its first character (src/figure_contract.py, the
display_citation_for fallback). 16 of the 24 such sentences in the four 1g
drafts and 77 of the 110 in the 18 released 1f papers had that case bug.

This module owns the reader-facing text for a display citation:

* sentence_case() turns a title-case display title into a sentence-case noun
  phrase while keeping acronyms, mixed-case names (McFadden, XGBoost) and
  tokens with digits as they are;
* CITATION_BY_DISPLAY_ID is the registry of explicit noun phrases for the
  displays the dev specs require. A display entry may also carry its own
  "citation" field; that wins over the title fallback;
* table_citation_sentence() / figure_citation_sentence() build the whole
  sentence, either with a number ("Table 2 reports ...") or with a LaTeX
  reference ("Table~\ref{tab:id} reports ...").

The assembler (src/assembler.py) is the caller in the release path. The
figure-contract display plan may call citation_phrase() when it needs the
subject without a sentence. Keep this module free of figure_contract and
assembler (it must not import either). Since batch 56a-2b it imports only
src.dataset_texts, for a run with its own registry, and that module imports
neither.
"""
from __future__ import annotations

import re
from typing import Any, Iterable, Optional

from src import dataset_texts

#: Small words that are lower case mid-title (title case already lower-cases
#: them usually; the set keeps the function stable on odd input).
SMALL_WORDS: frozenset[str] = frozenset(
    {
        "a", "an", "and", "as", "at", "but", "by", "for", "from", "in", "into",
        "of", "on", "or", "the", "to", "with", "vs", "via", "per",
    }
)

#: Explicit reader noun phrases, keyed by the stable display id of the dev
#: specs. A noun phrase follows "reports"/"shows" directly, so it starts with
#: an article ("the ...") or a plural noun. Where a table's printed columns
#: are narrower than its title (the 1g ITR Table 2 case), the phrase names
#: what the table prints, not what its title promised.
CITATION_BY_DISPLAY_ID: dict[str, str] = {
    # prediction family
    "pred_tab1_sample": "the analytic sample, the training and test partitions, and the positive outcome rate",
    "pred_tab2_model_performance": "the discrimination and calibration of each planned model on the held-out test set",
    "pred_tab3_increment": "the gain in discrimination from the added covariate block",
    "pred_tab4_subgroup": "discrimination by subgroup",
    "pred_fig1_roc_pr": "the receiver operating characteristic and precision-recall curves by model",
    "pred_fig2_calibration": "the calibration of the predicted probabilities",
    "pred_fig3_attribution": "the feature attributions as mean absolute SHAP values",
    # causal family
    # Phase 1i section 4.3: the table prints |SMD| before and after adjustment,
    # not group means/percentages; the citation sentence names what the rows
    # print (the r2 x4college paper said "the baseline characteristics of the
    # treatment groups and their standardized mean differences").
    "cau_tab1_balance": "the standardized mean differences of the treatment groups before and after matching",
    "cau_tab2_estimates": "the effect estimate, standard error, confidence interval, and sample size of each estimator",
    "cau_fig1_forest": "the effect estimates with confidence intervals by estimator",
    "cau_fig2_love": "the standardized mean differences before and after adjustment",
    "cau_fig3_overlap": "the distribution of estimated propensity scores by group",
    # ITR family
    "itr_tab1_sample": "the analytic sample, the training and evaluation splits, and the outcome rate",
    "itr_tab2_policy_values": "the estimated college-attendance probability under each assignment rule and the value gain",
    # The fix trial (2026-11-11): the table prints a policy value for each
    # level, not a difference between levels. The old phrase ("the subgroup
    # differences in value") stood above the table in 8 of the 10 recorded 1j
    # treatment-rule papers; round 95's falsifier read flagged it.
    "itr_tab3_subgroups": "the estimated policy value in each subgroup",
    # Phase 1i round 3 (ho_itr released paper, page rows): the citation-sentence
    # subject must name what the display actually draws/titles. The old phrases
    # named quantities the titles do not ("probabilities by assignment rule" vs
    # "Estimated Policy Values"; "the learned treatment rule" vs "Learned Policy
    # Tree"), which the page check correctly flagged as a subject mismatch.
    "itr_fig1_policy_values": "the estimated policy values",
    "itr_fig2_policy_tree": "the learned policy tree",
    # psychometric family
    "psy_tab0_invariance": "the measurement-invariance ladder for each grouping variable",
    "psy_tab1_items": "the item wording, response distributions, and item statistics",
    "psy_tab2_fit": "the fit statistics of each model",
    "psy_tab3_loadings": "the standardized loadings and the reliability coefficients",
    "psy_tab4_dif": "the differential item functioning effect size for each item and grouping variable",
    # Phase 1i round 2: the figure draws the test-information curve only (the
    # conditional standard error is not plotted); the citation sentence subject
    # must match the display title, or the page check's sentence-subject rule
    # fires on a display that is drawn correctly.
    "psy_fig1_information": "the test information curve",
    "psy_fig2_dif": "the DIF effect sizes against the flagging thresholds",
    "psy_fig1_loadings": "the standardized loadings with confidence intervals",
    "psy_fig_a1_loadings": "the standardized loadings with confidence intervals",
    "psy_fig_a2_information_by_group": "the test information by group",
}

_WORD_SPLIT = re.compile(r"([\s]+)")

#: Display-plan keys that are pipeline machinery, not something the Writer may
#: read in its research_spec context. Phase 1h section 4.3 (J13): the rendered
#: Writer prompt carried the full spec JSON, whose required_displays entries
#: print "helper" (a plot-helper name) and "sidecar" (a figure-metadata file
#: name) next to every display, and the Writer copied that vocabulary into
#: prose. The Writer needs the display id, kind, title and the reader citation,
#: never the producer's keys.
_INTERNAL_DISPLAY_KEYS: tuple[str, ...] = (
    "helper",
    "sidecar",
    "file",
    "graphic",
    "stipend",
    "estimand",
    "order",
    "note",
)


def display_entry_for_writer(
    entry: dict[str, Any],
    dataset_name: Any = None,
) -> dict[str, Any]:
    """One required_displays entry as the Writer may see it (no producer keys)."""
    view = {
        key: value
        for key, value in (entry if isinstance(entry, dict) else {}).items()
        if key not in _INTERNAL_DISPLAY_KEYS
    }
    phrase = citation_phrase(entry, dataset_name=dataset_name)
    if phrase:
        view["citation"] = phrase
    return view


def spec_for_writer(spec: dict[str, Any], *, leave_out: Iterable[str] = ()) -> dict[str, Any]:
    """The research spec as the Writer may read it: display entries are reader-facing.

    A copy is returned (the pipeline's dict is never mutated). Only
    required_displays changes; every analysis field is passed through
    unchanged, because the Writer must report the same plan the Analyst ran.

    Batch 49 (49.1): a display whose id is in ``leave_out`` is left out. The
    caller passes the displays the build path will not build
    (figure_contract.display_build_gate; this module does not import it), so
    the Writer is never told of a figure the paper cannot have.
    """
    if not isinstance(spec, dict):
        return {}
    view = dict(spec)
    dataset_name = spec.get("dataset")
    displays = spec.get("required_displays")
    omitted = {str(item) for item in (leave_out or ())}
    if isinstance(displays, list):
        view["required_displays"] = [
            display_entry_for_writer(entry, dataset_name=dataset_name)
            for entry in displays
            if isinstance(entry, dict) and str(entry.get("id")) not in omitted
        ]
    return view



def _is_protected_word(core: str) -> bool:
    """True for acronyms, mixed-case names and tokens with digits."""
    if not core:
        return False
    if any(char.isdigit() for char in core):
        return True
    letters = [char for char in core if char.isalpha()]
    if not letters:
        return False
    if len(letters) >= 2 and all(char.isupper() for char in letters):
        return True
    # Internal capitals: McFadden, XGBoost, DoWhy, LaTeX.
    return any(char.isupper() for char in letters[1:])


def _case_piece(piece: str, *, first: bool) -> str:
    """Lower-case one title-case piece, keeping punctuation and protected words."""
    match = re.match(r"^([^\w]*)(.*?)([^\w]*)$", piece, re.DOTALL)
    if not match:
        return piece
    lead, core, trail = match.group(1), match.group(2), match.group(3)
    if not core:
        return piece
    if _is_protected_word(core):
        return lead + core + trail
    if first:
        return lead + core[0].upper() + core[1:] + trail
    return lead + core.lower() + trail


def sentence_case(text: str) -> str:
    r"""Sentence-case a display title as a noun phrase.

    "College-Attendance Probabilities for Alternative Assignment Rules" ->
    "college-attendance probabilities for alternative assignment rules".
    Acronyms (ROC, DIF, CFA), mixed-case names (McFadden, XGBoost) and tokens
    with digits keep their case. The phrase always follows "reports"/"shows",
    so even its first word is lower case unless it is protected.
    """
    value = re.sub(r"\s+", " ", str(text or "").strip()).rstrip(".")
    if not value:
        return ""
    pieces = _WORD_SPLIT.split(value)
    output: list[str] = []
    for piece in pieces:
        if not piece:
            continue
        if piece.isspace():
            output.append(" ")
            continue
        # Hyphen/slash compounds are title-cased piece by piece.
        sub_pieces = re.split(r"([-/])", piece)
        rebuilt: list[str] = []
        for sub in sub_pieces:
            if sub in ("-", "/"):
                rebuilt.append(sub)
                continue
            if not sub:
                continue
            rebuilt.append(_case_piece(sub, first=False))
        output.append("".join(rebuilt))
    return "".join(output).strip()


def citation_phrase(display: dict[str, Any], dataset_name: Any = None) -> str:
    """The reader noun phrase for one display entry.

    Precedence: the entry's own "citation" field (set by the display plan from
    the locked spec), then the registry phrase for the display id, then a
    sentence-cased title. A title is a fallback, never the release-path answer
    for a dev-spec display.
    """
    display = display if isinstance(display, dict) else {}
    display_id = str(display.get("id") or "").strip()
    explicit = str(display.get("citation") or "").strip()
    if explicit:
        # Batch 56a-2b: an explicit citation that is exactly its id's phrase (one
        # taken over from a default plan) gets a generated run's words, as the
        # phrase itself does; any other explicit citation is used as it is.
        if display_id and explicit == CITATION_BY_DISPLAY_ID.get(display_id):
            explicit = dataset_texts.substitute_fixed(
                "phrase:" + display_id, explicit, dataset_name
            )
        return sentence_case(explicit) if explicit[:1].isupper() else explicit
    phrase = CITATION_BY_DISPLAY_ID.get(display_id)
    if phrase:
        return dataset_texts.substitute_fixed("phrase:" + display_id, phrase, dataset_name)
    title = str(display.get("title") or "").strip().rstrip(".")
    if title:
        return sentence_case(title)
    return "the results"


def display_citation_sentence(
    display: dict[str, Any],
    *,
    number: Optional[int] = None,
    reference: Optional[str] = None,
) -> str:
    """One sentence naming what the display reports.

    reference is a prepared LaTeX reference ("Table~\\ref{tab:pred_tab1_sample}")
    and wins over number; otherwise the sentence uses "Table N"/"Figure N".
    """
    display = display if isinstance(display, dict) else {}
    kind = str(display.get("kind") or "").strip().lower()
    label = "Figure" if kind == "figure" else "Table"
    target = reference or (label + (" " + str(int(number)) if number is not None else ""))
    verb = "shows" if kind == "figure" else "reports"
    return target + " " + verb + " " + citation_phrase(display) + "."


def table_citation_sentence(
    display: dict[str, Any],
    *,
    number: Optional[int] = None,
    reference: Optional[str] = None,
) -> str:
    """A table citation sentence ("Table N reports ...")."""
    view = dict(display if isinstance(display, dict) else {})
    view["kind"] = "table"
    return display_citation_sentence(view, number=number, reference=reference)


def figure_citation_sentence(
    display: dict[str, Any],
    *,
    number: Optional[int] = None,
    reference: Optional[str] = None,
) -> str:
    """A figure citation sentence ("Figure N shows ...")."""
    view = dict(display if isinstance(display, dict) else {})
    view["kind"] = "figure"
    return display_citation_sentence(view, number=number, reference=reference)
