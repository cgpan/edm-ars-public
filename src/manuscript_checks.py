"""Phase 1d §2.5/§2.6: deterministic prose and structure checks with recall.

Why this module exists
----------------------
The released p1j dropout paper passed every check the pipeline had while a
reader could see 28 kinds of defect (PHASE1D_INSTRUCTIONS §0).  A check that
reports zero is worthless until it has been shown to catch the defect it is
named after, so every finding here is designed to fire on a labelled fixture
item and to be quiet on a cleaned copy (see tests/fixtures/p1j_dropout_r1).

The check is pure and read-only: no model, no network, no file writes.  It is
called from VERIFYING (src/finalize.py) on the pipeline's own output and its
result is recorded; promotion to a release signal is the release track's
decision (src/release.py), and only the two approved fail-closed codes below
are mapped to signals.

Stable codes (do not rename; the release mapping and the fixture refer to
them).  Codes marked *fail-closed* map to the approved release signals named
in §1 of PHASE1D_INSTRUCTIONS.

    code                                  severity  fixture  meaning
    ---------------------------------------------------------------------
    placeholder_text                      error     F3       *fail-closed*
        "Author, U.", "Author (", "Unknown (year)", "TODO", "TBD", "XXX"
        outside the Author Note.  A reader must never see a placeholder
        author or an unfinished marker.
    figure_caption_mismatch               error     F10/F11  *fail-closed*
        A figure sidecar (fig_*.json) names a different model, estimand or
        binning than the figure's caption, or than the text that names the
        figure.  Only fires on an observed disagreement; a missing sidecar is
        MS_FIGURE_SIDECAR_MISSING and cannot fail-close, because absence of
        metadata is not evidence of a wrong caption.
    MS_PIPELINE_JARGON                    error     F7
        Pipeline vocabulary readable in the manuscript: agent names, states,
        config keys, artifact file names, quality gate/registry/stored/run
        phrases.  Matched through src/jargon.py so the finding and the rewrite
        pass share one vocabulary; the Author Note is exempt (§2.5).
    MS_VARIABLE_NAME_IN_PROSE             error     F8
        A survey variable name (X1MTHEFF, X1RACE ...) outside the one place
        §2.5 allows it: a first-mention parenthetical in Measures, or a
        variables table.  Row labels and running text use registry labels.
    MS_PIPELINE_DERIVED_NAME              error     F8
        A pipeline-derived identifier (dropout_derived, ...) anywhere in
        reader-visible prose.  Use the registry label ("high school
        non-completion") instead.
    MS_SENTENCE_LOWERCASE_START           error     F2
        A sentence that begins with a lower-case word after a period -- the
        fingerprint of a deleted citation token ("Fairness complicates the
        picture further. examine ...").
    MS_MISATTRIBUTED_CLAIM                error     F2
        A sentence that used to cite a removed reference now attributes that
        reference's claim to a surviving citation.  Deterministic from the
        run's own evidence: references_removed.json names the dropped keys and
        paper.tex.orig-latex preserves the pre-repair sentence, so the check
        can quote exactly which citation inherited the claim.
    MS_COLLEAGUES_NO_AUTHOR               error     F2
        "and colleagues'" with no named author before it ("... accuracy. and
        colleagues' point generalizes").
    MS_DUPLICATE_SECTION                  error     F9
        A duplicate heading, or a second Limitations / Future Directions
        heading at section or subsection level (p1j had both).
    MS_RUNNING_HEAD                       error     F9
        Running head over 50 characters or truncated with an ellipsis
        ("SMALL BUT RELIABLE: THE INCREMENTAL PREDICTIVE...").
    MS_BEST_MODEL_UNNAMED                 error     F10
        "the best model"/"the best-performing model" in a sentence or caption
        that never names the model.  §2.3: the name is mandatory.
    MS_TABLE_COLUMN_MISMATCH              error     F12
        Text that describes a table column the table does not have (p1j:
        "balanced-accuracy and positive-class columns" for a table carrying
        only AUC, Accuracy, AUC CI).
    MS_SUBGROUP_CLAIM_NO_INTERVAL         warning   F19
        A subgroup/comparative claim ("lower for Black and Hispanic students
        than for White and Asian students") with no interval in the sentence.
        The P1 methods track owns the underlying estimands; this is the prose
        safety net.
    MS_STUDY_OVERUSE                      warning   F9
        The same study (citation key) summarized in three or more top-level
        sections; later mentions should become back-references.
    MS_FIGURE_SIDECAR_MISSING             warning   (F10/F11)
        A figure has no fig_*.json sidecar, so model/estimand/caption
        agreement cannot be checked yet.
    MS_CLUSTER_SIZE_MISMATCH              warning   F14
        The ICC's n / n_clusters arithmetic in the artifacts or prose does not
        reconcile with the stated average cluster size (3,576 / 186 = 19.2,
        not 15.60).
    MS_CELL_SIZE_CONTRADICTION            warning   F16
        A cell called "too small to support inference" is at least as large
        as the stated minimum cell size.
    MS_GARBLED_NUMBER_PHRASE              warning   F17
        Number phrases that do not mean anything a reader can use: a reversed
        range ("a spread of .92 to .71"), "70-scale cell", a count printed as
        a decimal ("0.00 group overlap").
    MS_ESTIMAND_DESCRIPTION_CONFLICT      warning   F15
        The same tested interaction described with a continuous moderator in
        one place and a tertile in another.
    MS_SAME_QUANTITY_DIFFERENT_VALUES     warning   F13
        Two different intervals reported for the best model's standard
        bootstrap interval.
    MS_EMPTY_METRIC_COLUMNS               error     F18
        A table column whose every data cell is a dash (p1j's RMSE/MAE in a
        classification paper).  Produced by src.tables.empty_metric_columns.
    MS_THOUSANDS_SEPARATOR_MISSING         warning   F18
        A count of 4+ digits printed without a thousands separator (p1j:
        "1895", "1849").  Produced by src.tables.thousands_separator_missing.
    MS_INTERNAL_INCONSISTENCY             warning   (generic)
        Reserved for structural arithmetic conflicts a check can state
        exactly; currently unused, kept stable so the fixture can name it.

Public API
----------
run_manuscript_checks(output_dir, *, config=None, tex=None) -> dict
    keys: findings (list of {code, severity, message, where, snippet}),
          counts (total/error/warning/by_code), ok (no error findings),
          fail_closed ({"placeholder_text": bool,
                        "figure_caption_mismatch": bool}),
          pdf_found, tex_path, pages.

FAIL_CLOSED_CODES is the set the release track maps to fail-closed signals.
Nothing here edits the manuscript; a finding is routed to a targeted rewrite
by the caller.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Optional

from src import jargon
from src import raw_codes
from src.journal_format import (
    RUNNING_HEAD_MAX_CHARS,
    find_duplicate_sections,
    find_study_overuse,
    running_head,
    strip_tex_commands,
)
from src.pdf_integrity import extract_pdf_pages
from src.tables import empty_metric_columns, thousands_separator_missing

ERROR = "error"
WARNING = "warning"

#: The only codes the release track maps to approved fail-closed signals
#: (§1: placeholder_text, figure_caption_mismatch).
FAIL_CLOSED_CODES: frozenset[str] = frozenset(
    {
        # Phase 1d §1
        "placeholder_text",
        "figure_caption_mismatch",
        # Phase 1e §1 owner-approved facts (2026-11-02).  Each is an observed
        # fact about the finished manuscript; the release mapping lives in
        # src/release.py and this set is what finalize reads as fail_closed.
        "assistant_text",
        "abstract_missing_primary_result",
        "code_identifier_in_prose",
        "citation_outside_bibliography",
        "figure_metadata_missing",
    }
)

#: Stable code -> severity.  The fixture and the release mapping read this.
CODE_SEVERITY: dict[str, str] = {
    "placeholder_text": ERROR,
    "figure_caption_mismatch": ERROR,
    "MS_PIPELINE_JARGON": ERROR,
    "MS_VARIABLE_NAME_IN_PROSE": ERROR,
    "MS_PIPELINE_DERIVED_NAME": ERROR,
    "MS_SENTENCE_LOWERCASE_START": ERROR,
    "MS_COLLEAGUES_NO_AUTHOR": ERROR,
    "MS_MISATTRIBUTED_CLAIM": ERROR,
    "MS_DUPLICATE_SECTION": ERROR,
    "MS_RUNNING_HEAD": ERROR,
    "MS_BEST_MODEL_UNNAMED": ERROR,
    "MS_TABLE_COLUMN_MISMATCH": ERROR,
    "MS_SUBGROUP_CLAIM_NO_INTERVAL": WARNING,
    "MS_STUDY_OVERUSE": WARNING,
    "MS_FIGURE_SIDECAR_MISSING": WARNING,
    "MS_CLUSTER_SIZE_MISMATCH": WARNING,
    "MS_CELL_SIZE_CONTRADICTION": WARNING,
    "MS_GARBLED_NUMBER_PHRASE": WARNING,
    "MS_ESTIMAND_DESCRIPTION_CONFLICT": WARNING,
    "MS_SAME_QUANTITY_DIFFERENT_VALUES": WARNING,
    "MS_EMPTY_METRIC_COLUMNS": ERROR,
    "MS_THOUSANDS_SEPARATOR_MISSING": WARNING,
    "MS_INTERNAL_INCONSISTENCY": WARNING,
    # Phase 1e §1 facts (fail-closed codes) and their advisory companions.
    "assistant_text": ERROR,
    "abstract_missing_primary_result": ERROR,
    "code_identifier_in_prose": ERROR,
    "citation_outside_bibliography": ERROR,
    "figure_metadata_missing": ERROR,
    "MS_PLAIN_TEXT_CITATION": WARNING,
    # Phase 1f H12: the E-value source rule is advisory (see check_citation...)
    "MS_EVALUE_UNCITED": WARNING,
    "MS_ABSTRACT_CONTRACT": WARNING,
    "MS_ABSTRACT_POLICY_LANGUAGE": WARNING,
    # Phase 1e section 2.6 bibliography hygiene (G3.4/G3.5): recorded as
    # findings; the owner section 1 approved fact list does not promote them.
    "bibliography_name_format": WARNING,
    "bibliography_metadata_format": WARNING,
    # Phase 1e section 8 canon / section 6.3 population claim: ADVISORY only
    # (Lead ruling 2026-11-02); not owner-approved release facts.
    "national_representative_claim": WARNING,
    "reference_canon_missing": WARNING,
}

#: Human-readable one-line description of each code (documented contract).
CODE_DESCRIPTIONS: dict[str, str] = {
    "placeholder_text": "placeholder author or unfinished marker visible to a reader",
    "figure_caption_mismatch": "figure metadata disagrees with its caption or the text",
    "MS_PIPELINE_JARGON": "pipeline vocabulary leaked into the manuscript",
    "MS_VARIABLE_NAME_IN_PROSE": "survey variable name outside Measures parenthetical or variables table",
    "MS_PIPELINE_DERIVED_NAME": "pipeline-derived identifier in reader-visible prose",
    "MS_SENTENCE_LOWERCASE_START": "sentence begins with a lower-case word after a period",
    "MS_COLLEAGUES_NO_AUTHOR": "and colleagues' with no named author",
    "MS_MISATTRIBUTED_CLAIM": "claim from a removed reference attributed to a surviving citation",
    "MS_DUPLICATE_SECTION": "duplicate heading or second Limitations/Future Directions section",
    "MS_RUNNING_HEAD": "running head over 50 characters or truncated",
    "MS_BEST_MODEL_UNNAMED": "best model named nowhere in the sentence",
    "MS_TABLE_COLUMN_MISMATCH": "text describes a column the table does not have",
    "MS_SUBGROUP_CLAIM_NO_INTERVAL": "subgroup or comparative claim without an interval",
    "MS_STUDY_OVERUSE": "study summarized in three or more sections",
    "MS_FIGURE_SIDECAR_MISSING": "figure has no sidecar to verify caption/model agreement",
    "MS_CLUSTER_SIZE_MISMATCH": "ICC cluster arithmetic does not reconcile",
    "MS_CELL_SIZE_CONTRADICTION": "cell called too small is at least the stated minimum",
    "MS_GARBLED_NUMBER_PHRASE": "number phrase that cannot be interpreted",
    "MS_ESTIMAND_DESCRIPTION_CONFLICT": "same interaction described with different moderators",
    "MS_SAME_QUANTITY_DIFFERENT_VALUES": "one quantity reported with two values",
    "MS_EMPTY_METRIC_COLUMNS": "table column whose every cell is a dash",
    "MS_THOUSANDS_SEPARATOR_MISSING": "count with four or more digits printed without separators",
    "MS_INTERNAL_INCONSISTENCY": "internal numeric inconsistency",
    "assistant_text": "text addressed to a user/editor or about a rewrite (§1 fact)",
    "abstract_missing_primary_result": "abstract does not state the primary estimate and interval (§1 fact)",
    "code_identifier_in_prose": "code identifier or R/Python error string in prose (§1 fact)",
    "citation_outside_bibliography": "author-year citation with no bibliography entry (§1 fact)",
    "figure_metadata_missing": "figure sidecar records no model/estimand/sample/n/values (§1 fact)",
    "MS_PLAIN_TEXT_CITATION": "plain-text citation that should be a citation key (§2.6)",
    "MS_EVALUE_UNCITED": "E-value discussed without its method citation (advisory; auto-cite fixes it)",
    "MS_ABSTRACT_CONTRACT": "abstract contract beyond the primary result (250 words/order)",
    "MS_ABSTRACT_POLICY_LANGUAGE": "policy/intervention language without a manipulable treatment",
    "bibliography_name_format": "bibliography author name not normalized (all-caps or split compound surname)",
    "bibliography_metadata_format": "bibliography prints bracketed metadata (e.g. a book publisher in brackets)",
    "national_representative_claim": "national-population claim without a weighted (BRR) analysis",
    "reference_canon_missing": "bibliography cites fewer than 5 topic-canon / 3 methods-canon works",
}

#: Common model names; extended from the run's own results.json at call time.
DEFAULT_MODEL_NAMES: tuple[str, ...] = (
    "StackingEnsemble",
    "Stacking Ensemble",
    "RandomForest",
    "Random Forest",
    "LogisticRegression",
    "Logistic Regression",
    "ElasticNet",
    "Elastic Net",
    "XGBoost",
    "GradientBoosting",
    "Gradient Boosting",
    "LightGBM",
    "DecisionTree",
    "Decision Tree",
    "Support Vector Machine",
    "SVM",
    "Neural Network",
    "MLP",
    # "Baseline" was here until Phase 1h: it is a comparison label, not a model
    # family, and the case-insensitive matcher fired it on ordinary prose
    # ("baseline characteristics"), contributing to the figure_caption_mismatch
    # false positive the auditor labelled. A run that really has a model named
    # Baseline still gets it from results.all_models in _model_names().
)

#: Abbreviations that are not sentence ends (protect before splitting).
_ABBREVIATIONS: tuple[str, ...] = (
    "et al.",
    "e.g.",
    "i.e.",
    "U.S.",
    "vs.",
    "Fig.",
    "Figs.",
    "No.",
    "Nos.",
    "pp.",
    "p.",
    "cf.",
    "ca.",
    "approx.",
    "Dr.",
    "Mr.",
    "Ms.",
    "Mrs.",
    "Prof.",
    "St.",
    "Jr.",
    "Sr.",
    "vol.",
    "Vol.",
    "ch.",
    "Ch.",
    "sec.",
    "Sec.",
    "eq.",
    "Eq.",
    "Eqs.",
)

_MARK = "\u0001"


@dataclass(frozen=True)
class Sentence:
    """One sentence after PDF page cleaning and de-abbreviation."""

    page: int
    index: int
    text: str


@dataclass
class Finding:
    """One deterministic prose/structure finding."""

    code: str
    severity: str
    message: str
    where: str = ""
    snippet: str = ""

    def to_dict(self) -> dict[str, str]:
        return {
            "code": self.code,
            "severity": self.severity,
            "message": self.message,
            "where": self.where,
            "snippet": self.snippet,
        }


def _add(
    findings: list[Finding],
    code: str,
    message: str,
    where: str = "",
    snippet: str = "",
) -> None:
    """Append one finding, de-duplicating the exact same (code, where, message)."""
    for existing in findings:
        if existing.code == code and existing.where == where and existing.message == message:
            return
    findings.append(
        Finding(
            code=code,
            severity=CODE_SEVERITY.get(code, WARNING),
            message=message,
            where=where,
            snippet=snippet[:400],
        )
    )


def _read_text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""


def _load_json(path: Path) -> dict[str, Any]:
    try:
        loaded = json.loads(path.read_text(encoding="utf-8", errors="replace"))
    except (OSError, json.JSONDecodeError):
        return {}
    return loaded if isinstance(loaded, dict) else {}


def _first_tex(out_dir: Path) -> Optional[Path]:
    for name in ("paper.tex", "manuscript.tex"):
        candidate = out_dir / name
        if candidate.exists():
            return candidate
    matches = sorted(out_dir.glob("*.tex"))
    return matches[0] if matches else None


def _looks_like_running_head(line: str) -> bool:
    """A repeated page header: mostly upper-case, no lower-case words, often
    with a trailing page number and an ellipsis."""
    stripped = line.strip()
    if len(stripped) < 12:
        return False
    stripped = re.sub(r"\s+\d{1,4}\s*$", "", stripped)
    stripped = re.sub(r"^\d{1,4}\s+", "", stripped)
    letters = [c for c in stripped if c.isalpha()]
    if len(letters) < 8:
        return False
    upper = sum(1 for c in letters if c.isupper())
    if upper / len(letters) < 0.8:
        return False
    return not re.search(r"[a-z]{2,}", stripped)


def _strip_author_note(page_text: str) -> str:
    """Remove the Author Note, where pipeline vocabulary is allowed (§2.5)."""
    return re.sub(
        r"(?:Author\s+Note|AUTHOR\s+NOTE|author\s+note).*?(?=Abstract|ABSTRACT|\Z)",
        " ",
        page_text,
        flags=re.DOTALL,
    )


_STANDALONE_TABLE_FLOAT_RE = re.compile(
    r"(?ms)^[ \t]*Table\s+\d+\.?[ \t]*\n"
    r"(?:(?!^[ \t]*(?:Table|Figure)\s+\d+\.?[ \t]*$).)*?"
    r"^[ \t]*Note\.(?:(?!\n[ \t]*\n).)*(?:\n[ \t]*\n|\n?\Z)"
)


def _extract_command_arg_balanced(text: str, command: str) -> Optional[str]:
    """Return the first balanced-brace argument of ``\\<command>{...}``, or None."""
    pattern = re.compile(r"\\" + re.escape(command) + r"\s*(?:\[[^\]]*\])?\s*\{")
    match = pattern.search(text or "")
    if not match:
        return None
    start = match.end()
    depth = 1
    idx = start
    n_chars = len(text)
    while idx < n_chars and depth > 0:
        ch = text[idx]
        if ch == "\\" and idx + 1 < n_chars:
            idx += 2
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
        idx += 1
    if depth != 0:
        return None
    return text[start : idx - 1]


def clean_page_text(page_text: str, captions: Iterable[str] = ()) -> str:
    """Reader text for one page: no running head, page number, Author Note.

    Captions generated elsewhere in the document are removed too: pdftotext
    interleaves a figure or table float with the body sentence around it, and
    a caption ending in a period inside that run reads as a sentence boundary
    (p1j p.28: "... in absolute Figure 2 ... split. absolute terms:").
    Standalone APA table floats (Table N ... Note. ...) placed mid-sentence
    across a page boundary are stripped before collapsing lines so table
    headers cannot splice into a figure reference sentence.
    """
    text = _strip_author_note(page_text or "")
    text = _STANDALONE_TABLE_FLOAT_RE.sub("\n\n", text)
    lines = [line.strip() for line in text.splitlines()]
    kept_lines = []
    meaningful = [(i, line) for i, line in enumerate(lines) if line]
    for position, (index, line) in enumerate(meaningful):
        if re.fullmatch(r"(?:Figure|Table)\s+\d+\.?", line):
            continue
        if re.fullmatch(r"\d{1,4}", line):
            continue
        if position < 2 or position >= len(meaningful) - 2:
            if _looks_like_running_head(line):
                continue
        kept_lines.append(line)
    joined = re.sub(r"\s+", " ", " ".join(kept_lines)).strip()
    for caption in captions:
        words = caption.split()
        if len(words) < 4:
            continue
        pattern = r"\s+".join(re.escape(word) for word in words)
        joined = re.sub(pattern, " ", joined, flags=re.IGNORECASE)
    return re.sub(r"\s+", " ", joined).strip()


#: Abbreviations matched only at the START of a word (Phase 1h): the Phase 1d
#: code used plain str.replace, so the "p." abbreviation matched the last two
#: characters of any word ending in p ("Group." -> "Grou" + "p."), suppressed
#: that sentence boundary, and glued two sentences together. The joined
#: sentence then attributed Table 1's word "Baseline" to Figure 1 and produced
#: a false figure_caption_mismatch in the released x4college cells (the
#: independent label auditor's 2/2 false sample). A look-behind for a letter
#: keeps "p." in "p. 3" and stops "Group." from matching.
_ABBREVIATION_RE = re.compile(
    r"(?<![A-Za-z])("
    + "|".join(
        re.escape(abbreviation)
        for abbreviation in sorted(_ABBREVIATIONS, key=len, reverse=True)
    )
    + r")"
)


def _split_sentences_with_offsets(text: str) -> list[tuple[int, int, str]]:
    protected = _ABBREVIATION_RE.sub(
        lambda match: match.group(1).replace(".", _MARK), text
    )
    protected = re.sub(
        r"\b([A-Z])\.", lambda match: match.group(1) + _MARK, protected
    )
    pieces: list[tuple[int, int, str]] = []
    start = 0
    for match in re.finditer(r"(?<=[.!?])\s+", protected):
        end = match.start()
        piece = protected[start:end].strip()
        if piece:
            offset = start + len(protected[start:end]) - len(
                protected[start:end].lstrip()
            )
            pieces.append((offset, offset + len(piece), piece.replace(_MARK, ".")))
        start = match.end()
    tail = protected[start:].strip()
    if tail:
        offset = start + len(protected[start:]) - len(protected[start:].lstrip())
        pieces.append((offset, offset + len(tail), tail.replace(_MARK, ".")))
    return pieces


def _split_sentences(text: str) -> list[str]:
    return [piece for _, _, piece in _split_sentences_with_offsets(text)]


def reference_start_page(pages: Iterable[str]) -> int:
    """1-based page where the reference list starts, or 0 when not found."""
    for page_number, page_text in enumerate(pages, start=1):
        text = _strip_author_note(page_text or "")
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        for line in lines[:4]:
            if re.fullmatch(
                r"(?:References|REFERENCES|Bibliography|BIBLIOGRAPHY)", line
            ):
                return page_number
    return 0


def sentences_from_pages(
    pages: Iterable[str], captions: Iterable[str] = (), reference_page: int = 0
) -> list[Sentence]:
    """Every sentence with the PDF page it starts on (1-based).

    Pages are cleaned and then concatenated before splitting, so a sentence
    broken across a page boundary is one sentence, not a lower-case fragment
    (p1j p.8 starts "least well for the students ...").  A lower-case chunk
    that starts in the first 80 characters of a page is a page continuation
    and is dropped rather than reported as a sentence-integrity defect.
    """
    caption_list = [caption for caption in captions if caption]
    cleaned = [clean_page_text(text, caption_list) for text in pages]
    if reference_page:
        cleaned = cleaned[: max(0, reference_page - 1)]
    combined_parts: list[str] = []
    page_starts: list[tuple[int, int]] = []
    offset = 0
    for page_number, text in enumerate(cleaned, start=1):
        page_starts.append((offset, page_number))
        combined_parts.append(text)
        offset += len(text) + 1
    combined = " ".join(combined_parts)
    start_index = 0
    sentences: list[Sentence] = []
    first_chunk_of_page: dict[int, bool] = {}
    for char_offset, end, piece in _split_sentences_with_offsets(combined):
        while (
            start_index + 1 < len(page_starts)
            and page_starts[start_index + 1][0] <= char_offset
        ):
            start_index += 1
        sentence_page = page_starts[start_index][1]
        is_first = not first_chunk_of_page.get(sentence_page, False)
        first_chunk_of_page[sentence_page] = True
        # A page that starts mid-sentence continues the previous page; only
        # the first chunk after a page break is exempt, never a later
        # lower-case start on the same page (that is the F2 defect).
        if piece[:1].islower() and is_first:
            continue
        sentences.append(
            Sentence(
                page=sentence_page,
                index=len(sentences),
                text=piece,
            )
        )
    return sentences


def _snippet(text: str, limit: int = 220) -> str:
    collapsed = re.sub(r"\s+", " ", text or "").strip()
    return collapsed[:limit] + ("..." if len(collapsed) > limit else "")


def _page_where(page: int) -> str:
    return f"paper.pdf p.{page}"


# ==== SECTION: STRUCTURE AND RUNNING HEAD ====


def _bib_path(out_dir: Path) -> Optional[Path]:
    for name in ("references.bib", "paper.bib", "bibliography.bib"):
        candidate = out_dir / name
        if candidate.exists():
            return candidate
    matches = sorted(out_dir.glob("*.bib"))
    return matches[0] if matches else None


def check_structure(tex: str, bib: Optional[str]) -> list[Finding]:
    """F9: duplicate sections and the truncated running head."""
    findings: list[Finding] = []
    structure = find_duplicate_sections(tex)
    for duplicate in structure["duplicates"]:
        where = "; ".join(
            heading["command"] + " at L" + str(heading["line"])
            for heading in duplicate["headings"]
        )
        _add(
            findings,
            "MS_DUPLICATE_SECTION",
            "duplicate heading " + repr(duplicate["title"]) + " appears "
            + str(duplicate["count"]) + " times (" + where + ")",
            where="paper.tex",
            snippet=_snippet(where),
        )
    if len(structure["limitations"]) >= 2:
        _add(
            findings,
            "MS_DUPLICATE_SECTION",
            "second Limitations section: "
            + "; ".join(
                repr(h["title"]) + " (" + h["command"] + ", L" + str(h["line"]) + ")"
                for h in structure["limitations"]
            ),
            where="paper.tex",
            snippet=_snippet(
                " | ".join(h["title"] for h in structure["limitations"])
            ),
        )
    if len(structure["futures"]) >= 2:
        _add(
            findings,
            "MS_DUPLICATE_SECTION",
            "second Future Directions section: "
            + "; ".join(
                repr(h["title"]) + " (" + h["command"] + ", L" + str(h["line"]) + ")"
                for h in structure["futures"]
            ),
            where="paper.tex",
            snippet=_snippet(" | ".join(h["title"] for h in structure["futures"])),
        )
    head = running_head(tex)
    # Phase 1f section 4.6: the short title is its own field, at most 50
    # characters of whole words, not a cut prefix of a longer full title, and
    # "HSLS:09" stays as written. The 1e detector missed the released H18 case
    # ("Measurement Invariance of the HSLS 09 Mathematics": 46 chars, no
    # ellipsis, but the colon was lost and the title is a truncation).
    title_match = re.search(r"\\title\s*\{([^{}]*)\}", re.sub(r"(?<!\\)%.*", "", tex or ""))
    full_title = strip_tex_commands(title_match.group(1)) if title_match else ""
    if head.get("raw"):
        try:
            from src.assembler import validate_short_title as _validate_short_title

            short_title_errors = _validate_short_title(head.get("raw"), full_title)
        except Exception:  # noqa: BLE001 - the check must not crash on an import
            short_title_errors = []
        for problem in short_title_errors:
            _add(
                findings,
                "MS_RUNNING_HEAD",
                problem,
                where="paper.tex \\shorttitle",
                snippet=head.get("raw"),
            )
    if head["truncated"]:
        _add(
            findings,
            "MS_RUNNING_HEAD",
            "running head is truncated with an ellipsis at "
            + str(head["chars"])
            + " characters ("
            + repr(head["raw"])
            + "); generate one of "
            + str(RUNNING_HEAD_MAX_CHARS)
            + " characters or fewer and never truncate",
            where="paper.tex \\shorttitle",
            snippet=head["raw"],
        )
    if head["too_long"]:
        _add(
            findings,
            "MS_RUNNING_HEAD",
            "running head is "
            + str(head["chars"])
            + " characters, over the "
            + str(RUNNING_HEAD_MAX_CHARS)
            + "-character APA limit",
            where="paper.tex \\shorttitle",
            snippet=head["text"],
        )
    for row in find_study_overuse(tex, bib)[:10]:
        author = (row["author"] + " et al. ") if row["author"] else ""
        _add(
            findings,
            "MS_STUDY_OVERUSE",
            author
            + "("
            + row["key"]
            + ") is summarized in "
            + str(row["count"])
            + " top-level sections ("
            + ", ".join(row["sections"])
            + "); later mentions should become back-references",
            where="paper.tex",
            snippet=_snippet(", ".join(row["sections"])),
        )
    return findings


# ==== SECTION: BEST MODEL AND TABLE COLUMNS ====


def _model_names(results: dict[str, Any]) -> list[str]:
    names: set[str] = set(DEFAULT_MODEL_NAMES)
    models = results.get("all_models")
    if isinstance(models, dict):
        names.update(str(key) for key in models)
    for key in ("best_model", "best_single_model", "shap_model"):
        value = results.get(key)
        if isinstance(value, str) and value:
            names.add(value)
    expanded: set[str] = set()
    for name in names:
        clean = name.replace("-", " ").replace("_", " ").strip()
        expanded.add(clean)
        # RandomForest -> Random Forest, StackingEnsemble -> Stacking Ensemble
        spaced = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", clean)
        expanded.add(spaced)
        expanded.add(clean.replace(" ", ""))
    return sorted((name for name in expanded if name), key=len, reverse=True)


_BEST_MODEL_RE = re.compile(
    r"\b(?:the\s+)?best[\s-]+(?:performing\s+|performing-)?(?:single\s+)?model"
    r"(?:'s|\u2019s)?\b",
    re.IGNORECASE,
)


def _names_model(sentence: str, models: list[str]) -> bool:
    lowered = sentence.lower()
    if re.search(r"\\val\{[^}]*best_model[^}]*\}", sentence):
        return True
    for name in models:
        if len(name) < 3:
            continue
        if re.search(
            r"(?<![A-Za-z0-9_])" + re.escape(name.lower()) + r"(?![A-Za-z0-9_])",
            lowered,
        ):
            return True
    return False


def check_best_model(
    tex: Optional[str], sentences: list[Sentence], results: dict[str, Any]
) -> list[Finding]:
    """F10: "the best model" never appears without the model's name (§2.3)."""
    findings: list[Finding] = []
    models = _model_names(results)
    for sentence in sentences:
        for match in _BEST_MODEL_RE.finditer(sentence.text):
            if _names_model(sentence.text, models):
                continue
            prefix = sentence.text[max(0, match.start() - 16):match.start()]
            if re.search(
                r"\b(?:their|its|his|her|other|prior|previous|authors['\u2019])\s*$",
                prefix,
                re.IGNORECASE,
            ):
                continue
            _add(
                findings,
                "MS_BEST_MODEL_UNNAMED",
                "sentence says "
                + repr(match.group(0))
                + " but never names the model; results.best_model is "
                + repr(results.get("best_model") or "unknown"),
                where=_page_where(sentence.page),
                snippet=_snippet(sentence.text),
            )
            break
    if tex:
        for match in re.finditer(
            r"\\caption\s*\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}", tex
        ):
            caption = strip_tex_commands(match.group(1))
            if not _BEST_MODEL_RE.search(caption):
                continue
            if _names_model(caption, models):
                continue
            _add(
                findings,
                "MS_BEST_MODEL_UNNAMED",
                "caption says 'the best (performing) model' but never names the "
                "model; results.best_model is "
                + repr(results.get("best_model") or "unknown"),
                where="paper.tex caption",
                snippet=_snippet(caption),
            )
    return findings


def _header_cells(block: str) -> list[str]:
    """The first data row of a table: its column labels."""
    match = re.search(
        r"\\begin\{tabular\*?\}\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}(.*?)\\end\{tabular\*?\}",
        block,
        re.DOTALL,
    )
    if match:
        body = match.group(1)
    else:
        match = re.search(
            r"\\begin\{longtable\}\{[^{}]*\}(.*?)\\end\{longtable\}",
            block,
            re.DOTALL,
        )
        if not match:
            return []
        body = match.group(1)
    rule = re.search(r"\\(?:toprule|midrule|hline|bottomrule)\b", body)
    if rule:
        body = body[rule.end():]
    row = re.split(r"\\\\", body, maxsplit=1)[0]
    cells = [strip_tex_commands(cell) for cell in row.split("&")]
    return [cell for cell in cells if cell and not cell.startswith("rule")]


def collect_tables(out_dir: Path, tex: str) -> list[dict[str, Any]]:
    """Every table in document order with its caption and column labels."""
    entries: list[dict[str, Any]] = []
    for match in re.finditer(
        r"\\begin\{table\*?\}(.*?)\\end\{table\*?\}", tex, re.DOTALL
    ):
        block = match.group(1)
        raw_caption = _extract_command_arg_balanced(block, "caption")
        caption = strip_tex_commands(raw_caption) if raw_caption else ""
        entries.append(
            {
                "position": match.start(),
                "caption": caption,
                "headers": _header_cells(block),
                "source": "paper.tex",
            }
        )
    for match in re.finditer(r"\\input\{(tables/[^}]+)\}", tex):
        name = match.group(1)
        path = out_dir / (name if name.endswith(".tex") else name + ".tex")
        if not path.exists():
            continue
        content = _read_text(path)
        raw_caption = _extract_command_arg_balanced(content, "caption")
        caption = strip_tex_commands(raw_caption) if raw_caption else ""
        entries.append(
            {
                "position": match.start(),
                "caption": caption,
                "headers": _header_cells(content),
                "source": name,
            }
        )
    entries.sort(key=lambda entry: entry["position"])
    for index, entry in enumerate(entries, start=1):
        entry["number"] = index
    return entries


#: concept -> (trigger patterns in prose, header token alternatives that
#: demonstrate the column exists)
_METRIC_CONCEPTS: dict[str, tuple[tuple[re.Pattern[str], ...], tuple[tuple[str, ...], ...]]] = {
    "balanced accuracy": (
        (re.compile(r"balanced[\s-]*accuracy", re.IGNORECASE),),
        (("balanced", "accuracy"), ("balanced", "acc")),
    ),
    "positive-class metric": (
        (re.compile(r"positive[\s-]*class", re.IGNORECASE),),
        (("positive",), ("recall",), ("precision",)),
    ),
    "precision": (
        (re.compile(r"\bprecision\b", re.IGNORECASE),),
        (("precision",),),
    ),
    "recall": (
        (re.compile(r"\brecall\b", re.IGNORECASE),),
        (("recall",),),
    ),
    "PR-AUC": (
        (
            re.compile(r"\bPR[\s-]*AUC\b", re.IGNORECASE),
            re.compile(r"precision[\s-]*recall", re.IGNORECASE),
            re.compile(r"\baverage precision\b", re.IGNORECASE),
        ),
        (("pr auc",), ("pr auc",), ("precision recall",), ("average precision",)),
    ),
    "Brier score": (
        (re.compile(r"\bBrier\b", re.IGNORECASE),),
        (("brier",),),
    ),
    "F1": (
        (re.compile(r"\bF1\b", re.IGNORECASE),),
        (("f1",), ("f1 score",)),
    ),
    "RMSE": (
        (re.compile(r"\bRMSE\b", re.IGNORECASE),),
        (("rmse",), ("root mean square",)),
    ),
    "MAE": (
        (re.compile(r"\bMAE\b", re.IGNORECASE),),
        (("mae",), ("mean absolute",)),
    ),
}

_TABLE_REF_RE = re.compile(r"\bTable\s+(\d+)\b")


def _normalized_header(header: str) -> str:
    text = header.lower().replace("-", " ").replace("_", " ")
    text = text.replace("%", " ")
    return re.sub(r"[^a-z0-9 ]+", " ", text)


def _concept_in_headers(
    concept: str, headers: list[str]
) -> bool:
    normalized = [_normalized_header(header) for header in headers]
    joined = " | ".join(normalized)
    for alternatives in _METRIC_CONCEPTS[concept][1]:
        if all(word in joined for word in alternatives):
            return True
    return False


def check_table_columns(
    tex: Optional[str], sentences: list[Sentence], out_dir: Path
) -> list[Finding]:
    """F12: text describing a table column the table does not have."""
    findings: list[Finding] = []
    if not tex:
        return findings
    tables = collect_tables(out_dir, tex)
    if not tables:
        return findings
    last_table: Optional[dict[str, Any]] = None
    for sentence in sentences:
        explicit = _TABLE_REF_RE.search(sentence.text)
        target: Optional[dict[str, Any]] = None
        if explicit:
            number = int(explicit.group(1))
            matched = [table for table in tables if table["number"] == number]
            if matched:
                target = matched[0]
                last_table = matched[0]
            else:
                continue
        columns_word = bool(re.search(r"\bcolumns?\b", sentence.text, re.IGNORECASE))
        reports_word = bool(re.search(r"\breports?\b", sentence.text, re.IGNORECASE))
        if target is None:
            if not columns_word or last_table is None:
                continue
            target = last_table
        elif not (columns_word or reports_word):
            continue
        absent: list[str] = []
        for concept, (triggers, _) in _METRIC_CONCEPTS.items():
            if not any(trigger.search(sentence.text) for trigger in triggers):
                continue
            if not _concept_in_headers(concept, target["headers"]):
                absent.append(concept)
        if not absent:
            continue
        _add(
            findings,
            "MS_TABLE_COLUMN_MISMATCH",
            "text describes "
            + ", ".join(absent)
            + " column(s) of "
            + repr(target["caption"] or "Table " + str(target["number"]))
            + "; that table has only: "
            + (", ".join(target["headers"]) or "(no parseable header row)"),
            where=_page_where(sentence.page),
            snippet=_snippet(sentence.text),
        )
    return findings


# ==== SECTION: MISATTRIBUTED CLAIMS (F2, run evidence) ====

_CITE_ANY_RE = re.compile(
    r"\\(?:textcite|parencite|cite|citep|citet|autocite)\*?(?:\[[^\]]*\])*\{([^{}]+)\}"
)


def _norm_evidence(text: str) -> str:
    """Lower-case, punctuation-free form for matching prose across artifacts."""
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9]+", " ", (text or "").lower())).strip()


def check_misattributed_claims(
    pages: list[str], out_dir: Path
) -> list[Finding]:
    """F2: a removed reference's claim survives under a different citation.

    The Phase 1c bug deleted citation tokens instead of rewriting the sentence,
    so a claim that belonged to a removed work stayed in the sentence next to a
    citation that did not make it ("... Rajabiyazdi et al. (2026) reported
    engagement lessons ..., argued for asymptotic reasoning in high school
    physics, and reviewed psychological determinants ...").

    The run kept both halves of the evidence: references_removed.json lists the
    dropped keys and paper.tex.orig-latex is the pre-repair source.  A sentence
    that contained BOTH a dropped key and a surviving citation is rebuilt with
    the dropped citation removed; if that exact prose is in the rendered PDF,
    the surviving citation now owns the dropped claim.
    """
    findings: list[Finding] = []
    removed_path = out_dir / "references_removed.json"
    removed_data = _load_json(removed_path)
    dropped = {str(key) for key in (removed_data.get("dropped_keys") or [])}
    if not dropped:
        return findings
    orig_path: Optional[Path] = None
    for name in ("paper.tex.orig-latex", "paper.tex.orig", "paper.tex.bak"):
        candidate = out_dir / name
        if candidate.exists():
            orig_path = candidate
            break
    if orig_path is None:
        return findings
    orig = _read_text(orig_path)
    page_norm = [_norm_evidence(text) for text in pages]

    for sentence in _split_sentences(orig):
        commands = list(_CITE_ANY_RE.finditer(sentence))
        keys = [
            key.strip()
            for match in commands
            for key in match.group(1).split(",")
        ]
        dropped_here = [key for key in keys if key in dropped]
        surviving = [key for key in keys if key not in dropped]
        if not dropped_here or not surviving:
            continue
        # Each citation governs the clause that follows it.  The clause after
        # a removed key is the claim that is now homeless; if the rendered PDF
        # still prints it, a surviving citation in the same sentence owns it.
        for position, command in enumerate(commands):
            command_keys = [key.strip() for key in command.group(1).split(",")]
            if not any(key in dropped for key in command_keys):
                continue
            end = (
                commands[position + 1].start()
                if position + 1 < len(commands)
                else len(sentence)
            )
            clause = sentence[command.end():end]
            clause = re.sub(r"^\s*,?\s*(?:and\s+)?", "", clause).strip()
            clause = clause.rstrip(" .;,:")
            if len(_norm_evidence(clause)) < 25:
                continue
            page_number = 0
            for index, text in enumerate(page_norm, start=1):
                if _norm_evidence(clause) in text:
                    page_number = index
                    break
            if not page_number:
                continue
            _add(
                findings,
                "MS_MISATTRIBUTED_CLAIM",
                "the claim "
                + repr(_snippet(clause, 120))
                + " came from removed reference(s) "
                + ", ".join(repr(key) for key in dropped_here)
                + " but the sentence now cites only "
                + ", ".join(repr(key) for key in surviving)
                + "; rewrite the sentence and drop the claim",
                where=_page_where(page_number),
                snippet=_snippet(clause),
            )
    return findings


# ==== SECTION: FIGURES, SIDECARS, SUBGROUP CLAIMS ====


def collect_figures(tex: str) -> list[dict[str, Any]]:
    """Every figure float in document order with its caption and alt text."""
    figures: list[dict[str, Any]] = []
    for index, match in enumerate(
        re.finditer(r"\\begin\{figure\*?\}(.*?)\\end\{figure\*?\}", tex, re.DOTALL),
        start=1,
    ):
        block = match.group(1)
        graphic_match = re.search(
            r"\\includegraphics\s*(?:\[[^\]]*\])?\s*\{([^}]*)\}", block
        )
        raw_caption = _extract_command_arg_balanced(block, "caption")
        raw_alt = _extract_command_arg_balanced(block, "Description")
        alt_text = ""
        if raw_alt is not None:
            alt_text = strip_tex_commands(raw_alt)
        else:
            alt_lines = re.findall(r"%\s*alt text[^\n]*", block, re.IGNORECASE)
            alt_text = strip_tex_commands(" ".join(alt_lines))
        figures.append(
            {
                "number": index,
                "graphic": (graphic_match.group(1) if graphic_match else "").strip(),
                "caption": strip_tex_commands(raw_caption) if raw_caption else "",
                "alt_text": alt_text,
                "block": block,
                "position": match.start(),
            }
        )
    return figures


def load_sidecars(out_dir: Path) -> list[dict[str, Any]]:
    """Every figure sidecar the run wrote (fig_*.json, optionally figures/)."""
    paths = sorted(out_dir.glob("fig_*.json"))
    figures_dir = out_dir / "figures"
    if figures_dir.is_dir():
        paths.extend(sorted(figures_dir.glob("*.json")))
    sidecars = []
    for path in paths:
        data = _load_json(path)
        if data:
            sidecars.append({"path": path, "data": data})
    return sidecars


def _match_sidecar(
    figure: dict[str, Any], sidecars: list[dict[str, Any]]
) -> Optional[dict[str, Any]]:
    graphic = Path(figure["graphic"]).name.lower() if figure["graphic"] else ""
    for sidecar in sidecars:
        data = sidecar["data"]
        for key in ("file", "figure", "path", "image", "graphic", "filename"):
            value = data.get(key)
            if isinstance(value, str) and Path(value).name.lower() == graphic:
                return sidecar
        for key in ("figure_number", "number", "index"):
            value = data.get(key)
            if isinstance(value, int) and value == figure["number"]:
                return sidecar
        stem = sidecar["path"].stem
        match = re.match(r"fig(?:ure)?[_-]?(\d+)$", stem, re.IGNORECASE)
        if match and int(match.group(1)) == figure["number"]:
            return sidecar
    if len(sidecars) == len(figures_ref_cache.get("figures", [])):
        try:
            return sidecars[figure["number"] - 1]
        except IndexError:
            return None
    return None


figures_ref_cache: dict[str, Any] = {}


def _sidecar_is_certified(data: dict[str, Any]) -> bool:
    """A sidecar a helper actually recorded (Phase 1f one-route rule).

    Kept as a classifier for reporting only. The Phase 1g owner reverted the
    907ca27 narrowing: the metadata-vs-caption comparisons run on EVERY sidecar
    again, because a legacy recorded=false sidecar can still be reader-visible.
    A legacy-sidecar hit is recorded by the release-path audit
    (work/phase1g_sidecar_fp.json) rather than silently skipped.
    """
    if data.get("recorded") is not True:
        return False
    return str(data.get("source") or "") in ("", "plot_helpers")


def _sidecar_model(data: dict[str, Any]) -> str:
    for key in ("model", "model_name", "best_model", "fitted_model"):
        value = data.get(key)
        if isinstance(value, str) and value:
            return value
    return ""


def _sidecar_estimand(data: dict[str, Any]) -> str:
    for key in ("estimand", "metric", "kind", "plot", "type"):
        value = data.get(key)
        if isinstance(value, str) and value:
            return value
    return ""


def _sidecar_binning(data: dict[str, Any]) -> str:
    for key in ("binning", "bin_method", "bins_method"):
        value = data.get(key)
        if isinstance(value, str) and value:
            return value
    value = data.get("bins")
    if isinstance(value, str):
        return value
    return ""


def _sidecar_values(data: dict[str, Any]) -> list[dict[str, float]]:
    for key in (
        "bins",
        "calibration_bins",
        "calibration",
        "values",
        "points",
        "curve",
    ):
        value = data.get(key)
        if not isinstance(value, list) or len(value) < 2:
            continue
        rows: list[dict[str, float]] = []
        for item in value:
            if isinstance(item, dict):
                predicted = next(
                    (
                        item[k]
                        for k in (
                            "predicted",
                            "mean_predicted",
                            "predicted_probability",
                            "x",
                            "prob",
                        )
                        if isinstance(item.get(k), (int, float))
                    ),
                    None,
                )
                observed = next(
                    (
                        item[k]
                        for k in (
                            "observed",
                            "fraction_positive",
                            "observed_rate",
                            "y",
                        )
                        if isinstance(item.get(k), (int, float))
                    ),
                    None,
                )
                if predicted is not None and observed is not None:
                    rows.append(
                        {"predicted": float(predicted), "observed": float(observed)}
                    )
        if len(rows) == len(value):
            return rows
    return []


def _norm_model(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", (name or "").lower())


def _models_named_in(text: str, models: list[str]) -> list[str]:
    lowered = text.lower()
    found = []
    for name in models:
        if len(_norm_model(name)) < 3:
            continue
        if re.search(
            r"(?<![A-Za-z0-9_])" + re.escape(name.lower()) + r"(?![A-Za-z0-9_])",
            lowered,
        ):
            found.append(name)
    return found


_MODEL_NEGATION_PREFIX_RE = re.compile(
    r"(?:not(?:\s+for|\s+of)?|rather\s+than(?:\s+for)?|instead\s+of(?:\s+for)?"
    r"|unlike|differ(?:s|ed|ing)?\s+from|versus|vs\.?|against|compared\s+with"
    r"|omit(?:s|ted|ting)?|exclud(?:e|es|ed|ing)|without|except(?:\s+for)?"
    r"|other\s+than|apart\s+from|leaving\s+out)"
    r"\s+(?:the\s+)?$",
    re.IGNORECASE,
)
_SUBORDINATE_CONTRAST_HEAD_RE = re.compile(
    r"^\s*(?:while|although|whereas|though)\b", re.IGNORECASE
)


def _is_negated_span(text: str, start: int) -> bool:
    window = text[max(0, start - 48) : start]
    return bool(_MODEL_NEGATION_PREFIX_RE.search(window))


def _non_negated_models_named_in(text: str, models: list[str]) -> list[str]:
    lowered = text.lower()
    found: list[str] = []
    for name in models:
        if len(_norm_model(name)) < 3:
            continue
        pat = re.compile(
            r"(?<![A-Za-z0-9_])" + re.escape(name.lower()) + r"(?![A-Za-z0-9_])"
        )
        matches = list(pat.finditer(lowered))
        if matches and any(not _is_negated_span(text, m.start()) for m in matches):
            found.append(name)
    return found


def _has_positive_conjoined_non_sidecar(
    text: str, models: list[str], allowed_sidecar_norms: set[str]
) -> bool:
    """Reject positive '<other_model> and <sidecar_model>' conjunctions on 1-model figures."""
    lowered = text.lower()
    raw_spans: list[tuple[int, int, int, str]] = []
    for name in models:
        norm = _norm_model(name)
        if len(norm) < 3:
            continue
        pat = re.compile(
            r"(?<![A-Za-z0-9_])" + re.escape(name.lower()) + r"(?![A-Za-z0-9_])"
        )
        for m in pat.finditer(lowered):
            if _is_negated_span(text, m.start()):
                continue
            raw_spans.append((m.start(), -m.end(), m.end(), norm))
    raw_spans.sort()
    pos_spans: list[tuple[int, int, str]] = []
    last_end = -1
    for s_pos, _neg_e, e_pos, norm in raw_spans:
        if s_pos < last_end:
            continue
        pos_spans.append((s_pos, e_pos, norm))
        last_end = e_pos
    for idx in range(len(pos_spans) - 1):
        _s1, e1, n1 = pos_spans[idx]
        s2, _e2, n2 = pos_spans[idx + 1]
        if (s2 - e1) <= 64 and (n1 in allowed_sidecar_norms) != (
            n2 in allowed_sidecar_norms
        ):
            bridge = text[e1:s2]
            if re.fullmatch(
                r"\s*(?:\([^()]{0,35}\)\s*)?(?:,?\s*and|&|or)\s*(?:the\s+)?",
                bridge,
                re.IGNORECASE,
            ):
                return True
    return False


def _sentence_calls_figure_best_model(
    sentence_text: str,
    *,
    pattern: re.Pattern[str],
    allowed_sidecar_norms: set[str],
    ref_best_model: str,
    models: list[str],
    figure_number: int,
) -> bool:
    matches = list(pattern.finditer(sentence_text))
    if not matches:
        return False
    ref_norm = _norm_model(ref_best_model)
    if not ref_norm or ref_norm in allowed_sidecar_norms:
        return True
    non_negated = _non_negated_models_named_in(sentence_text, models)
    if not any(_norm_model(m) in allowed_sidecar_norms for m in non_negated):
        return True
    if _has_positive_conjoined_non_sidecar(
        sentence_text, models, allowed_sidecar_norms
    ):
        return True
    ref_aliases = [
        m for m in models if _norm_model(m) == ref_norm and len(_norm_model(m)) >= 3
    ]
    alias_tag_res = [
        (
            alias,
            re.compile(
                r"(?<![A-Za-z0-9_])"
                + re.escape(alias)
                + r"\s*\(\s*(?:the\s+)?$",
                re.IGNORECASE,
            ),
        )
        for alias in ref_aliases
    ]
    fig_match = re.search(
        r"\bFigure\s+" + str(figure_number) + r"\b", sentence_text, re.IGNORECASE
    )
    fig_pos = fig_match.start() if fig_match else 0
    has_subord_head = bool(_SUBORDINATE_CONTRAST_HEAD_RE.search(sentence_text[:64]))
    for bm in matches:
        if _is_negated_span(sentence_text, bm.start()):
            continue
        tagged_contrasted_alias = False
        for alias, tag_re in alias_tag_res:
            win_lo = max(0, bm.start() - len(alias) - 24)
            prefix_slice = sentence_text[win_lo : bm.start()]
            tm = tag_re.search(prefix_slice)
            if tm is not None:
                alias_start = win_lo + tm.start()
                if _is_negated_span(sentence_text, alias_start) or (
                    alias_start < fig_pos and has_subord_head
                ):
                    tagged_contrasted_alias = True
                    break
        if not tagged_contrasted_alias:
            return True
    return False


_BEST_MODEL_PHRASE_RE = re.compile(
    r"\bbest[\s-]+(?:performing\s+|performing-)?(?:single\s+)?model"
    r"(?:'s|\u2019s)?\b",
    re.IGNORECASE,
)
_BEST_SINGLE_MODEL_PHRASE_RE = re.compile(
    r"\bbest[\s-]+(?:performing\s+|performing-)?single\s+model"
    r"(?:'s|\u2019s)?\b",
    re.IGNORECASE,
)
_BEST_OVERALL_MODEL_PHRASE_RE = re.compile(
    r"\bbest[\s-]+(?:performing\s+|performing-)?model"
    r"(?:'s|\u2019s)?\b",
    re.IGNORECASE,
)


def _estimand_kinds(text: str) -> set[str]:
    lowered = (text or "").lower()
    kinds: set[str] = set()
    if "confusion" in lowered:
        kinds.add("confusion")
    if "calibration" in lowered or "reliability" in lowered:
        kinds.add("calibration")
    if "roc" in lowered or "receiver operating" in lowered:
        kinds.add("roc")
    if ("precision" in lowered and "recall" in lowered) or "pr_curve" in lowered or "pr curve" in lowered:
        kinds.add("precision_recall")
    return kinds


def _estimand_kind(text: str) -> Optional[str]:
    lowered = (text or "").lower()
    if "confusion" in lowered:
        return "confusion"
    if "calibration" in lowered or "reliability" in lowered:
        return "calibration"
    if "roc" in lowered or "receiver operating" in lowered:
        return "roc"
    if "precision" in lowered and "recall" in lowered:
        return "precision_recall"
    return None


def _binning_kind(text: str) -> Optional[str]:
    lowered = (text or "").lower()
    if re.search(r"equal[\s-]*width|uniform[\s-]*width", lowered):
        return "equal_width"
    if re.search(r"decile|quantile|percentile|equal[\s-]*frequency", lowered):
        return "quantile"
    return None


def check_figures(
    tex: Optional[str],
    sentences: list[Sentence],
    out_dir: Path,
    results: dict[str, Any],
) -> list[Finding]:
    """F10/F11: figure metadata, caption and text must agree (§2.3).

    The sidecar is the single source of truth for a figure's model, estimand
    and binning.  This check compares it with the caption and with the
    sentences that name the figure, and with results.best_model when the
    caption falls back to "the best model".  It only fires on an observed
    disagreement; no sidecar produces MS_FIGURE_SIDECAR_MISSING instead.
    """
    findings: list[Finding] = []
    if not tex:
        return findings
    figures = collect_figures(tex)
    if not figures:
        return findings
    figures_ref_cache["figures"] = figures
    sidecars = load_sidecars(out_dir)
    # Missing-sidecar is only meaningful for a full run directory: a compile
    # set (e.g. the fixture's hand-cleaned copy) has no run artifacts at all,
    # and "no sidecar" there is not evidence about the figure.
    full_run = any(
        (out_dir / name).exists()
        for name in ("results.json", "run_status.json", "data_report.json")
    )
    models = _model_names(results)
    best_model = str(results.get("best_model") or "")
    for figure in figures:
        sidecar = _match_sidecar(figure, sidecars)
        label = "Figure " + str(figure["number"])
        graphic = Path(figure["graphic"]).name if figure["graphic"] else ""
        if sidecar is None:
            if not full_run:
                continue
            _add(
                findings,
                "MS_FIGURE_SIDECAR_MISSING",
                label
                + " ("
                + (graphic or "no image")
                + ") has no fig_*.json sidecar; its model, estimand and binning "
                "cannot be checked against the caption",
                where="paper.tex figure " + str(figure["number"]),
                snippet=_snippet(figure["caption"]),
            )
            continue
        data = sidecar["data"]
        source = sidecar["path"].name
        # Phase 1g: the 907ca27 certification narrowing is reverted (I40).
        # Every sidecar is compared; an uncertified sidecar that disagrees with
        # the text is a finding, not a skip. Its certified/unrecorded class is
        # carried in the finding so the release-path audit can count the
        # legacy-sidecar false positives for the owner (Q39).
        sidecar_certified = _sidecar_is_certified(data)
        start_index = len(findings)
        caption = figure["caption"]
        alt_text = figure["alt_text"]
        text_refs = [
            sentence
            for sentence in sentences
            if re.search(
                r"\bFigure\s+" + str(figure["number"]) + r"\b", sentence.text
            )
        ]
        context_text = " ".join(
            [caption, alt_text] + [sentence.text for sentence in text_refs]
        )
        sidecar_model = _sidecar_model(data)
        norm_sidecar_model = _norm_model(sidecar_model)
        known_model_norms = {_norm_model(m) for m in models if _norm_model(m)}
        multi_models = [
            _norm_model(m_name)
            for m_name in (data.get("models") or ())
            if isinstance(m_name, str)
            and _norm_model(m_name)
            and _norm_model(m_name) in known_model_norms
        ]
        allowed_sidecar_norms = (
            ({norm_sidecar_model} if norm_sidecar_model else set())
            | set(multi_models)
        )
        # A learned policy-tree diagram IS a decision tree; do not treat the
        # prose phrase "decision tree" as a competing ML classifier name on
        # ITR policy_tree figures.
        sidecar_kind = str(data.get("kind") or "").strip().lower()
        sidecar_est = str(data.get("estimand") or "").strip().lower()
        if sidecar_kind == "policy_tree" or (
            sidecar_est == "policy_rule" and "tree" in source.lower()
        ):
            allowed_sidecar_norms.add(_norm_model("Decision Tree"))
        best_single_model = str(results.get("best_single_model") or "")
        caption_models = _models_named_in(caption, models)
        non_negated_caption_models = _non_negated_models_named_in(caption, models)
        # -- model ------------------------------------------------------
        if sidecar_model and caption_models:
            bad_cap_models = (
                [
                    name
                    for name in non_negated_caption_models
                    if _norm_model(name) not in allowed_sidecar_norms
                ]
                if len(multi_models) >= 2
                else (
                    []
                    if any(
                        _norm_model(name) in allowed_sidecar_norms
                        for name in caption_models
                    )
                    else non_negated_caption_models
                )
            )
            if bad_cap_models:
                _add(
                    findings,
                    "figure_caption_mismatch",
                    label
                    + " caption names "
                    + repr(bad_cap_models[0])
                    + " but "
                    + source
                    + " names model "
                    + repr(sidecar_model),
                    where="paper.tex caption ("
                    + _snippet(caption, 70)
                    + ") vs "
                    + source,
                    snippet="CAPTION: "
                    + _snippet(caption, 140)
                    + " | SIDECAR: model="
                    + sidecar_model,
                )
        ref_best_single_val = best_single_model or best_model
        best_mismatch_sentences: set[int] = set()
        for idx_ref, sentence in enumerate(text_refs):
            calls_overall = _sentence_calls_figure_best_model(
                sentence.text,
                pattern=_BEST_OVERALL_MODEL_PHRASE_RE,
                allowed_sidecar_norms=allowed_sidecar_norms,
                ref_best_model=best_model,
                models=models,
                figure_number=int(figure["number"]),
            )
            calls_single = _sentence_calls_figure_best_model(
                sentence.text,
                pattern=_BEST_SINGLE_MODEL_PHRASE_RE,
                allowed_sidecar_norms=allowed_sidecar_norms,
                ref_best_model=ref_best_single_val,
                models=models,
                figure_number=int(figure["number"]),
            )
            if (
                calls_overall
                and best_model
                and _norm_model(best_model) not in allowed_sidecar_norms
            ) or (
                calls_single
                and ref_best_single_val
                and _norm_model(ref_best_single_val) not in allowed_sidecar_norms
            ):
                best_mismatch_sentences.add(idx_ref)
        has_overall_best_phrase = (
            bool(_BEST_OVERALL_MODEL_PHRASE_RE.search(caption))
            or bool(_BEST_OVERALL_MODEL_PHRASE_RE.search(alt_text))
            or any(
                _sentence_calls_figure_best_model(
                    sentence.text,
                    pattern=_BEST_OVERALL_MODEL_PHRASE_RE,
                    allowed_sidecar_norms=allowed_sidecar_norms,
                    ref_best_model=best_model,
                    models=models,
                    figure_number=int(figure["number"]),
                )
                for sentence in text_refs
            )
        )
        has_single_best_phrase = (
            bool(_BEST_SINGLE_MODEL_PHRASE_RE.search(caption))
            or bool(_BEST_SINGLE_MODEL_PHRASE_RE.search(alt_text))
            or any(
                _sentence_calls_figure_best_model(
                    sentence.text,
                    pattern=_BEST_SINGLE_MODEL_PHRASE_RE,
                    allowed_sidecar_norms=allowed_sidecar_norms,
                    ref_best_model=ref_best_single_val,
                    models=models,
                    figure_number=int(figure["number"]),
                )
                for sentence in text_refs
            )
        )
        if (
            sidecar_model
            and best_model
            and has_overall_best_phrase
            and _norm_model(best_model) not in allowed_sidecar_norms
        ):
            _add(
                findings,
                "figure_caption_mismatch",
                label
                + " is called the best model in the caption/text but "
                + source
                + " names "
                + repr(sidecar_model)
                + "; results.best_model is "
                + repr(best_model),
                where="paper.tex caption/text "
                + label
                + " vs "
                + source,
                snippet="CAPTION: "
                + _snippet(caption, 120)
                + " | SIDECAR: model="
                + sidecar_model
                + " | results.best_model="
                + best_model,
            )
        elif (
            sidecar_model
            and has_single_best_phrase
            and (best_single_model or best_model)
            and _norm_model(best_single_model or best_model)
            not in allowed_sidecar_norms
        ):
            ref_best_single = best_single_model or best_model
            _add(
                findings,
                "figure_caption_mismatch",
                label
                + " is called the best single model in the caption/text but "
                + source
                + " names "
                + repr(sidecar_model)
                + "; results.best_single_model is "
                + repr(ref_best_single),
                where="paper.tex caption/text "
                + label
                + " vs "
                + source,
                snippet="CAPTION: "
                + _snippet(caption, 120)
                + " | SIDECAR: model="
                + sidecar_model
                + " | results.best_single_model="
                + ref_best_single,
            )
        for idx_ref, sentence in enumerate(text_refs):
            if idx_ref in best_mismatch_sentences:
                continue  # handled above as the best-model disagreement
            if (
                _BEST_MODEL_PHRASE_RE.search(sentence.text)
                and _norm_model(best_model) in allowed_sidecar_norms
                and not _models_named_in(sentence.text, models)
            ):
                continue
            named = _models_named_in(sentence.text, models)
            if sidecar_model and named:
                non_negated_named = _non_negated_models_named_in(sentence.text, models)
                has_bad_conj = _has_positive_conjoined_non_sidecar(
                    sentence.text, models, allowed_sidecar_norms
                )
                bad_sent_models = (
                    [
                        name
                        for name in non_negated_named
                        if _norm_model(name) not in allowed_sidecar_norms
                    ]
                    if len(multi_models) >= 2
                    else (
                        []
                        if (
                            not has_bad_conj
                            and any(
                                _norm_model(name) in allowed_sidecar_norms
                                for name in non_negated_named
                            )
                        )
                        else [
                            name
                            for name in non_negated_named
                            if _norm_model(name) not in allowed_sidecar_norms
                        ]
                        or (
                            []
                            if not non_negated_named
                            else [
                                name
                                for name in named
                                if _norm_model(name) not in allowed_sidecar_norms
                            ]
                            or named
                        )
                    )
                )
                if bad_sent_models:
                    _add(
                        findings,
                        "figure_caption_mismatch",
                        "text names " + repr(bad_sent_models[0]) + " for " + label
                        + " but " + source + " names model " + repr(sidecar_model),
                        where=_page_where(sentence.page) + " vs " + source,
                        snippet="TEXT: "
                        + _snippet(sentence.text, 140)
                        + " | SIDECAR: model="
                        + sidecar_model,
                    )
        # -- estimand ---------------------------------------------------
        sidecar_kinds = _estimand_kinds(_sidecar_estimand(data))
        if sidecar_kinds:
            units: list[tuple[str, str]] = [
                (
                    "paper.tex caption (" + _snippet(caption, 80) + ") vs " + source,
                    " ".join(part for part in (caption, alt_text) if part),
                )
            ]
            for sentence in text_refs:
                fig_nums = {
                    int(num_s)
                    for num_s in re.findall(
                        r"\bFigure\s+(\d+)\b", sentence.text, re.IGNORECASE
                    )
                }
                if len(fig_nums) <= 1 and not re.search(
                    r"\bFigures\s+\d", sentence.text, re.IGNORECASE
                ):
                    units.append(
                        (_page_where(sentence.page) + " vs " + source, sentence.text)
                    )
            for unit_where, unit_text in units:
                unit_kinds = _estimand_kinds(unit_text)
                if unit_kinds and not (sidecar_kinds & unit_kinds):
                    mismatch_kind = _estimand_kind(unit_text) or sorted(unit_kinds)[0]
                    snip_head = (
                        "CAPTION: " + _snippet(caption, 140)
                        if unit_where.startswith("paper.tex caption")
                        else "TEXT: " + _snippet(unit_text, 140)
                    )
                    _add(
                        findings,
                        "figure_caption_mismatch",
                        label
                        + " is described as a "
                        + mismatch_kind
                        + " figure but "
                        + source
                        + " says estimand "
                        + repr(_sidecar_estimand(data)),
                        where=unit_where,
                        snippet=snip_head
                        + " | SIDECAR estimand="
                        + repr(_sidecar_estimand(data)),
                    )
                    break
        # -- binning ----------------------------------------------------
        sidecar_binning = _binning_kind(_sidecar_binning(data))
        context_binning = _binning_kind(context_text)
        if (
            sidecar_binning
            and context_binning
            and sidecar_binning != context_binning
        ):
            _add(
                findings,
                "figure_caption_mismatch",
                label
                + " caption/text says "
                + context_binning
                + " bins but "
                + source
                + " says "
                + repr(_sidecar_binning(data)),
                where="paper.tex caption ("
                + _snippet(caption, 80)
                + ") vs "
                + source,
                snippet="CAPTION: "
                + _snippet(caption, 140)
                + " | SIDECAR binning="
                + repr(_sidecar_binning(data)),
            )
        # -- a text claim about where the calibration gap is largest ----
        values = _sidecar_values(data)
        if values and text_refs:
            gaps = [
                abs(row["observed"] - row["predicted"]) for row in values
            ]
            largest = max(range(len(gaps)), key=lambda index: gaps[index])
            predicted = sorted(row["predicted"] for row in values)
            median = predicted[len(predicted) // 2]
            claim_low = any(
                re.search(r"low[\s-]*probability|lowest[\s-]*probability", sentence.text)
                and re.search(r"largest|biggest|widest", sentence.text)
                for sentence in text_refs
            )
            claim_high = any(
                re.search(r"high[\s-]*probability|highest[\s-]*probability", sentence.text)
                and re.search(r"largest|biggest|widest", sentence.text)
                for sentence in text_refs
            )
            at_high = values[largest]["predicted"] > median
            if (claim_low and at_high) or (claim_high and not at_high):
                sentence = next(
                    sentence
                    for sentence in text_refs
                    if re.search(r"largest|biggest|widest", sentence.text)
                )
                _add(
                    findings,
                    "figure_caption_mismatch",
                    label
                    + " text says the largest departure is in the "
                    + ("low" if claim_low else "high")
                    + "-probability bins, but "
                    + source
                    + " places it at predicted="
                    + format(values[largest]["predicted"], ".2f")
                    + " (bin "
                    + str(largest + 1)
                    + " of "
                    + str(len(values))
                    + ")",
                    where=_page_where(sentence.page) + " vs " + source,
                    snippet="TEXT: "
                    + _snippet(sentence.text, 140)
                    + " | SIDECAR largest gap: predicted="
                    + format(values[largest]["predicted"], ".2f")
                    + ", observed="
                    + format(values[largest]["observed"], ".2f"),
                )
        if not sidecar_certified and len(findings) > start_index:
            # The certification narrowing is reverted (I40), but the class is
            # kept auditable: the owner asked for the uncertified-sidecar
            # counts/snippets (Q39), never for a silent skip.
            for index in range(start_index, len(findings)):
                findings[index].message += " [uncertified sidecar]"
    return findings


#: Subgroup / comparative vocabulary for the interval rule (§2.6, F19).
_SUBGROUP_RE = re.compile(
    r"\b(?:Black|Hispanic|White|Asian|female|male|sex|race|ethnicity|subgroup)"
    r"\w*\b",
    re.IGNORECASE,
)
_COMPARATIVE_RE = re.compile(
    r"\b(?:lower|higher|greater|larger|smaller|better|worse|less accurately|"
    r"more accurately|below|above)\b[^.]{0,120}?\bthan\b",
    re.IGNORECASE,
)
_INTERVAL_RE = re.compile(
    r"\[\s*[-\u2212]?\.?\d[\d.]*\s*,\s*[-\u2212]?\.?\d[\d.]*\s*\]"
    r"|95\s*%\s*(?:CI|confidence interval)"
    r"|\bconfidence interval\b|\bCI\b|\bintervals?\b|\u00b1",
    re.IGNORECASE,
)


def check_subgroup_claims(sentences: list[Sentence]) -> list[Finding]:
    """F19: a subgroup/comparative claim that carries no interval."""
    findings: list[Finding] = []
    for sentence in sentences:
        text = sentence.text
        if not _SUBGROUP_RE.search(text) or not _COMPARATIVE_RE.search(text):
            continue
        if _INTERVAL_RE.search(text):
            continue
        _add(
            findings,
            "MS_SUBGROUP_CLAIM_NO_INTERVAL",
            "subgroup/comparative claim without an interval; report a CI for "
            "the difference and state it only if the CI excludes zero",
            where=_page_where(sentence.page),
            snippet=_snippet(text),
        )
    return findings


# ==== SECTION: INTERNAL NUMERIC CONFLICTS ====

_NUMBER_WORDS: dict[str, int] = {
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
    "sixteen": 16,
    "seventeen": 17,
    "eighteen": 18,
    "nineteen": 19,
    "twenty": 20,
    "thirty": 30,
    "forty": 40,
    "fifty": 50,
    "sixty": 60,
    "seventy": 70,
    "eighty": 80,
    "ninety": 90,
}


def _word_to_int(text: str) -> Optional[int]:
    lowered = text.strip().lower().replace(",", "")
    if lowered.isdigit():
        return int(lowered)
    if lowered in _NUMBER_WORDS:
        return _NUMBER_WORDS[lowered]
    parts = re.split(r"[-\s]+", lowered)
    if len(parts) == 2 and parts[0] in _NUMBER_WORDS and parts[1] in _NUMBER_WORDS:
        if _NUMBER_WORDS[parts[1]] < 10:
            return _NUMBER_WORDS[parts[0]] + _NUMBER_WORDS[parts[1]]
    return None


def _numeric(value: Any) -> Optional[float]:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    return None


def _fmt(value: float) -> str:
    if abs(value - round(value)) < 1e-9:
        return str(int(round(value)))
    return format(value, ".2f")


def check_internal_numbers(
    sentences: list[Sentence],
    results: dict[str, Any],
    data_report: dict[str, Any],
) -> list[Finding]:
    """F13/F14/F15/F16/F17: internal inconsistencies a reader can verify.

    Each finding quotes the two conflicting spans (or the artifact value and
    the prose value) so the rewrite can be targeted.
    """
    findings: list[Finding] = []

    # -- F14: ICC arithmetic ------------------------------------------
    icc = results.get("icc") if isinstance(results.get("icc"), dict) else {}
    n_clusters = _numeric(icc.get("n_clusters"))
    avg_size = _numeric(icc.get("avg_cluster_size"))
    n_test = _numeric(
        (results.get("incremental_validity") or {}).get("n_test")
        if isinstance(results.get("incremental_validity"), dict)
        else None
    ) or _numeric(data_report.get("n_test")) or _numeric(results.get("n_test"))
    if n_clusters and n_test and avg_size:
        expected = n_test / n_clusters
        if abs(expected - avg_size) > max(1.0, 0.05 * expected):
            _add(
                findings,
                "MS_CLUSTER_SIZE_MISMATCH",
                "results.json says the ICC used "
                + _fmt(n_clusters)
                + " test clusters with an average of "
                + _fmt(avg_size)
                + " students, but n_test / n_clusters = "
                + _fmt(n_test)
                + " / "
                + _fmt(n_clusters)
                + " = "
                + format(expected, ".2f")
                + " students per cluster",
                where="results.json (icc.n_clusters, icc.avg_cluster_size, n_test)",
                snippet="icc.n_clusters="
                + _fmt(n_clusters)
                + " icc.avg_cluster_size="
                + _fmt(avg_size)
                + " n_test="
                + _fmt(n_test),
            )
    for sentence in sentences:
        text = sentence.text
        if re.search(r"average|mean", text, re.IGNORECASE) and re.search(
            r"cluster", text, re.IGNORECASE
        ):
            avg_match = re.search(
                r"(?:average|mean)\s+of\s+(\d+(?:\.\d+)?)\s+students", text, re.IGNORECASE
            )
            clusters_match = re.search(
                r"(\d[\d,]*)\s+(?:reconstructed\s+)?(?:test\s+)?clusters", text
            )
            if avg_match and clusters_match and n_test:
                stated_avg = float(avg_match.group(1))
                stated_clusters = float(clusters_match.group(1).replace(",", ""))
                if stated_clusters > 0:
                    expected = n_test / stated_clusters
                    if abs(expected - stated_avg) > max(1.0, 0.05 * expected):
                        _add(
                            findings,
                            "MS_CLUSTER_SIZE_MISMATCH",
                            "sentence states an average cluster size of "
                            + _fmt(stated_avg)
                            + " over "
                            + _fmt(stated_clusters)
                            + " clusters, but n_test / clusters = "
                            + format(expected, ".2f"),
                            where=_page_where(sentence.page),
                            snippet=_snippet(text),
                        )

    # -- F16: minimum cell size vs "too small" ------------------------
    threshold: Optional[int] = None
    threshold_sentence: Optional[Sentence] = None
    for sentence in sentences:
        match = re.search(
            r"minimum(?:\s+cell\s+size)?(?:\s+for\s+interpretation)?\s+"
            r"(?:of|is|at|=\s*n\s*=)\s*(?:n\s*=\s*)?([A-Za-z\-]+|\d+)",
            sentence.text,
            re.IGNORECASE,
        )
        if match:
            value = _word_to_int(match.group(1))
            if value is not None:
                threshold = value
                threshold_sentence = sentence
                break
    if threshold is not None and threshold_sentence is not None:
        for sentence in sentences:
            if not re.search(
                r"too\s+small\s+to\s+(?:support|interpret|support inference)", sentence.text
            ):
                continue
            cells = [
                int(value.replace(",", ""))
                for value in re.findall(
                    r"(?:cell\s+of|cell\s+contains|on\s+a\s+cell\s+of|\bn\s*=\s*)"
                    r"\s*(\d[\d,]*)",
                    sentence.text,
                )
            ]
            if not cells:
                continue
            cell = max(cells)
            if cell >= threshold:
                _add(
                    findings,
                    "MS_CELL_SIZE_CONTRADICTION",
                    "a cell of n = "
                    + str(cell)
                    + " is called too small to support inference, but the "
                    + "stated minimum cell size for interpretation is n = "
                    + str(threshold),
                    where=_page_where(sentence.page)
                    + " vs "
                    + _page_where(threshold_sentence.page),
                    snippet="MINIMUM: "
                    + _snippet(threshold_sentence.text, 120)
                    + " | TOO SMALL: "
                    + _snippet(sentence.text, 120),
                )

    # -- F17: number phrases that cannot be interpreted ---------------
    for sentence in sentences:
        text = sentence.text
        reversed_range = re.search(
            r"spread\s+of\s+(\.?\d+(?:\.\d+)?)\s+to\s+(\.?\d+(?:\.\d+)?)", text
        )
        if reversed_range and float(reversed_range.group(1)) > float(
            reversed_range.group(2)
        ):
            _add(
                findings,
                "MS_GARBLED_NUMBER_PHRASE",
                "a spread is stated from "
                + reversed_range.group(1)
                + " to "
                + reversed_range.group(2)
                + " (high to low); state the range in order and give the "
                + "spread as a single number",
                where=_page_where(sentence.page),
                snippet=_snippet(text),
            )
        for scale_match in re.finditer(r"\b(\d+)([\s-]*)scale\b", text):
            digits = scale_match.group(1)
            sep = scale_match.group(2)
            # Exempt plain 4-digit survey years ("PISA 2022 scale", "ELS 2002 scale");
            # keep hyphenated or glued tokens ("70-scale", "2022-scale", "70scale").
            if sep and "-" not in sep and re.fullmatch(r"(?:19|20)\d{2}", digits):
                continue
            _add(
                findings,
                "MS_GARBLED_NUMBER_PHRASE",
                repr(scale_match.group(0))
                + " is not a name a reader can interpret; name the variable "
                + "or cell size explicitly",
                where=_page_where(sentence.page),
                snippet=_snippet(text),
            )
        overlap = re.search(
            r"(\d+\.\d+)\s+(?:group\s+)?overlap", text, re.IGNORECASE
        )
        if overlap:
            _add(
                findings,
                "MS_GARBLED_NUMBER_PHRASE",
                "group overlap is a count, not a decimal: "
                + repr(overlap.group(1) + " group overlap"),
                where=_page_where(sentence.page),
                snippet=_snippet(text),
            )

    # -- F15: the same interaction described with different moderators --
    continuous: Optional[Sentence] = None
    tertile: Optional[Sentence] = None
    for sentence in sentences:
        text = sentence.text
        if (
            re.search(r"\binteraction\b|\bproduct\s+terms?\b", text, re.IGNORECASE)
            and re.search(r"\bcontinuous\b", text, re.IGNORECASE)
        ):
            continuous = continuous or sentence
        if (
            re.search(
                r"\binteraction\b[^.]{0,80}?\b(?:between|with)\b[^.]{0,80}?\btertile",
                text,
                re.IGNORECASE,
            )
            or re.search(
                r"\btertile\b[^.]{0,60}?\binteraction\b", text, re.IGNORECASE
            )
        ):
            if not re.search(r"\bcontinuous\b", text, re.IGNORECASE):
                tertile = tertile or sentence
    if continuous is not None and tertile is not None:
        _add(
            findings,
            "MS_ESTIMAND_DESCRIPTION_CONFLICT",
            "the moderation test is described with the continuous achievement "
            "score in one place and as an interaction with achievement tertile "
            "in another; state one estimand consistently",
            where=_page_where(continuous.page)
            + " vs "
            + _page_where(tertile.page),
            snippet="CONTINUOUS: "
            + _snippet(continuous.text, 130)
            + " | TERTILE: "
            + _snippet(tertile.text, 130),
        )

    # -- F13: the best model's standard interval has two values --------
    best_model = _norm_model(str(results.get("best_model") or ""))
    pairs: dict[str, list[tuple[Sentence, tuple[float, float]]]] = {}
    context = ""
    context_age = 0
    for sentence in sentences:
        text = sentence.text
        lowered = text.lower()
        models_here = _models_named_in(text, _model_names(results))
        if any(_norm_model(name) == best_model and best_model for name in models_here):
            context = "best"
            context_age = 0
        elif _BEST_MODEL_PHRASE_RE.search(text):
            context = "best"
            context_age = 0
        else:
            context_age += 1
            if context_age > 2:
                context = ""
        if context != "best":
            continue
        standard_match = re.search(
            r"(?:standard|95\s*%)\s*(?:row-level\s+|percentile\s+)?(?:bootstrap\s+)?"
            r"interval[^.]{0,40}?\[\s*([\d.]+)\s*,\s*([\d.]+)\s*\]",
            text,
            re.IGNORECASE,
        )
        if not standard_match:
            continue
        pair = (float(standard_match.group(1)), float(standard_match.group(2)))
        pairs.setdefault("best_standard_bootstrap_interval", []).append((sentence, pair))
    for quantity, entries in pairs.items():
        distinct = sorted({pair for _, pair in entries})
        if len(distinct) < 2:
            continue
        first = entries[0]
        second = next(entry for entry in entries[1:] if entry[1] != first[1])
        _add(
            findings,
            "MS_SAME_QUANTITY_DIFFERENT_VALUES",
            "the best model's standard bootstrap interval is reported with two "
            "values: ["
            + format(distinct[0][0], ".2f")
            + ", "
            + format(distinct[0][1], ".2f")
            + "] and ["
            + format(distinct[1][0], ".2f")
            + ", "
            + format(distinct[1][1], ".2f")
            + "]",
            where=_page_where(first[0].page) + " vs " + _page_where(second[0].page),
            snippet="FIRST: "
            + _snippet(first[0].text, 140)
            + " | SECOND: "
            + _snippet(second[0].text, 140),
        )
    return findings


# ==== SECTION: JARGON, VARIABLES, PLACEHOLDERS, SENTENCES ====


def check_jargon(tex: Optional[str], pages: list[str]) -> list[Finding]:
    """F7: internal pipeline vocabulary a reader can see.

    The vocabulary lives in src/jargon.py (curated §2.5 list plus terms read
    from the codebase).  Here we only report what survived the rewrite pass,
    with the tex line or the PDF page.  Author Note hits are already excluded
    by the shared splitter.
    """
    findings: list[Finding] = []
    if tex:
        for hit in jargon.detect_jargon(tex):
            _add(
                findings,
                "MS_PIPELINE_JARGON",
                "internal pipeline vocabulary in prose: "
                + repr(hit.term)
                + " (" + hit.category + "); rewrite to "
                + repr(hit.replacement),
                where=f"paper.tex L{hit.line}",
                snippet=hit.context,
            )
    else:
        for page_number, page_text in enumerate(pages, start=1):
            cleaned = clean_page_text(page_text)
            for hit in jargon.detect_jargon(cleaned):
                _add(
                    findings,
                    "MS_PIPELINE_JARGON",
                    "internal pipeline vocabulary in prose: "
                    + repr(hit.term)
                    + " (" + hit.category + "); rewrite to "
                    + repr(hit.replacement),
                    where=_page_where(page_number),
                    snippet=hit.context,
                )
    return findings


#: HSLS:09 / NCES variable names: X1MTHEFF, X1RACE, X1SES, X2TXMTSC ...
_VARIABLE_RE = re.compile(r"(?<![A-Za-z0-9_])(X\d[A-Z][A-Z0-9_]{2,})(?![A-Za-z0-9_])")
#: Phase 1i I17 (K7): the other NCES survey-variable forms (BYSES1, BYS89A,
#: X4EVRATNDCLG ...). They are registry variables with a reader
#: label, so the Phase 1d Measures first-mention parenthetical allowance
#: applies to them exactly as it does to X1MTHEFF. Kept separate from
#: _VARIABLE_RE so the X-wave pattern's meaning stays as the 1d code defined it.
_SURVEY_VARIABLE_EXTRA_RE = re.compile(
    r"(?<![A-Za-z0-9_])((?:W\d[A-Z]|BY[A-Z]|F\d[A-Z])[A-Z0-9_]{2,})(?![A-Za-z0-9_])"
)
#: Phase 1i I17 (K7): item-bank codes (S1MTESTS, S1MUSECLG, T1...). An item
#: code is not a registry variable and has no registry label: its reader label
#: is the item wording, which the Writer writes before the code. The 1d
#: allowance is a survey variable-name allowance, so an item code is a raw
#: reader-visible identifier wherever it appears. The paired round-2 psy_hsls
#: paper prints the seven S1M item codes in the Measures parentheticals and two
#: of them again in Results; F8 saw none of them before this pattern.
_ITEM_CODE_RE = re.compile(
    r"(?<![A-Za-z0-9_])([ST]\d[A-Z][A-Z0-9_]{2,})(?![A-Za-z0-9_])"
)
_SNAKE_CASE_RE = re.compile(
    r"(?<![A-Za-z0-9_])([a-z][a-z0-9]*(?:_[a-z0-9]+)+)(?![A-Za-z0-9_])"
)
_COMMENT_RE = re.compile(r"(?<!\\)%.*")
_MATH_SPANS: tuple[re.Pattern[str], ...] = (
    # Display-math $$...$$ MUST precede single-$ matching so opening/closing
    # '$$' pairs are never consumed as empty inline math spans (leaving
    # equations such as $$y_{ij}^* = \lambda_j \eta_i + \varepsilon_{ij}$$
    # exposed to code_identifier_in_prose).
    re.compile(r"\$\$.*?\$\$", re.DOTALL),
    re.compile(r"\$[^$]*\$", re.DOTALL),
    re.compile(r"\\\[.*?\\\]", re.DOTALL),
    re.compile(r"\\\(.*?\\\)", re.DOTALL),
    # Display-math environments are inline math too: a \lambda_1 inside an
    # equation is a symbol, not a code identifier. Found on the hand-cleaned
    # fixture: code_identifier_in_prose (fail-closed) flagged LaTeX math
    # subscripts lambda_1..7 because these environments were not blanked.
    re.compile(
        r"\\begin\{(?:equation|align|gather|multline|eqnarray|displaymath|"
        r"math|split|aligned|matrix|array|alignedat|cases)\*?\}"
        r".*?"
        r"\\end\{(?:equation|align|gather|multline|eqnarray|displaymath|"
        r"math|split|aligned|matrix|array|alignedat|cases)\*?\}",
        re.DOTALL,
    ),
)
_INVISIBLE_ARG_COMMANDS: tuple[str, ...] = (
    # \val{results.x.y} and friends render only the value; the key is never
    # reader-visible, so a key string there is not a prose defect.
    "val",
    "value",
    "num",
    "stat",
    "key",
    "label",
    "ref",
    "eqref",
    "pageref",
    "cite",
    "citep",
    "citet",
    "textcite",
    "parencite",
    "autocite",
    "url",
    "href",
    "input",
    "include",
    "includegraphics",
    "bibliography",
    "addbibresource",
)
_INVISIBLE_ARG_RE = re.compile(
    r"\\(?:" + "|".join(_INVISIBLE_ARG_COMMANDS) + r")\*?\s*(?:\[[^\]]*\])?\s*\{[^{}]*\}",
    re.DOTALL,
)


def _blank(text: str, spans: list[tuple[int, int]]) -> str:
    """Replace span contents with spaces, preserving newlines and positions."""
    chars = list(text)
    for left, right in spans:
        for index in range(max(0, left), min(len(chars), right)):
            if chars[index] != "\n":
                chars[index] = " "
    return "".join(chars)


def _invisible_spans(tex: str) -> list[tuple[int, int]]:
    """Ranges a reader never sees (comments, math, key/URL arguments).

    The passes run on a blanked copy: a $ dollar sign inside a LaTeX comment
    would otherwise open a "math span" to the next dollar sign thousands of
    characters later, hiding real prose from every check (found while
    measuring F8 recall on p1j).
    """
    spans: list[tuple[int, int]] = []
    comments = [(match.start(), match.end()) for match in _COMMENT_RE.finditer(tex)]
    spans.extend(comments)
    blanked = _blank(tex, comments)
    math_spans: list[tuple[int, int]] = []
    for pattern in _MATH_SPANS:
        step_spans: list[tuple[int, int]] = []
        for match in pattern.finditer(blanked):
            span = (match.start(), match.end())
            spans.append(span)
            math_spans.append(span)
            step_spans.append(span)
        if step_spans:
            blanked = _blank(blanked, step_spans)
    for match in _INVISIBLE_ARG_RE.finditer(blanked):
        spans.append((match.start(), match.end()))
    spans.sort()
    return spans


def _is_visible(spans: list[tuple[int, int]], start: int, end: int) -> bool:
    for left, right in spans:
        if left >= end:
            break
        if right <= start:
            continue
        return False
    return True


def _blank_authornote(tex: str) -> str:
    """Replace the Author Note argument with spaces (positions preserved).

    The Author Note is allowed to name the run (§2.5), so every prose scan
    must not see it.  The whole balanced-brace argument is blanked, not just
    the command token: a protected-chunk walk blanks "\authornote" but leaves
    its argument visible (found by the placeholder test).
    """
    chars = list(tex)
    for match in re.finditer(r"\\authornote\s*", tex):
        index = match.end()
        if index >= len(tex) or tex[index] != "{":
            continue
        depth = 0
        while index < len(tex):
            char = tex[index]
            if char == "{":
                depth += 1
            elif char == "}":
                depth -= 1
                if depth == 0:
                    break
            if char != "\n":
                chars[index] = " "
            index += 1
    return "".join(chars)


def _authored_visible_tex(tex: str) -> str:
    r"""The tex with the Author Note and the preamble blanked.

    Positions are preserved. Package loads and guards such as
    \IfFileExists{placeins.sty} are LaTeX setup, not reader-visible prose, and
    the code-identifier fact (fail-closed) must not fire on them.
    """
    visible = _blank_authornote(tex)
    begin = visible.find("\\begin{document}")
    if begin > 0:
        visible = _blank(visible, [(0, begin)])
    return visible


def _section_title_at(tex: str, offset: int) -> str:
    """Section path for a tex offset: "Method / Measures" (F8 needs the
    subsection, because the Measures allowance lives at subsection level)."""
    prefix = tex[:offset]
    title = "front matter"
    section_start = 0
    for match in re.finditer(r"\\section\*?\s*\{([^{}]*)\}", prefix):
        title = strip_tex_commands(match.group(1))
        section_start = match.start()
    subsection = ""
    for match in re.finditer(
        r"\\subsection\*?\s*\{([^{}]*)\}", prefix[section_start:]
    ):
        subsection = strip_tex_commands(match.group(1))
    return title + (" / " + subsection if subsection else "")


def _table_at(tex: str, offset: int) -> Optional[dict[str, Any]]:
    """The table environment containing this offset, if any."""
    for match in re.finditer(
        r"\\begin\{table\*?\}(.*?)\\end\{table\*?\}", tex, re.DOTALL
    ):
        if match.start() <= offset < match.end():
            caption_match = re.search(r"\\caption\s*\{([^{}]*)\}", match.group(1))
            caption = strip_tex_commands(caption_match.group(1)) if caption_match else ""
            return {
                "start": match.start(),
                "end": match.end(),
                "caption": caption,
                "variables_table": bool(
                    re.search(r"\bvariables?\b", caption, re.IGNORECASE)
                ),
            }
    return None


def _inside_first_mention_parenthetical(tex: str, start: int, end: int) -> bool:
    """True when the variable token sits inside a parenthetical.

    Handles the wrapped forms the Writer produces -- (X1MTHEFF),
    (\\varname{X1MTHEFF}), (\\texttt{X1SES}) -- and a parenthetical list such
    as (X1TXMTSCOR, X1SES), where the token is followed by a comma, not ")".
    """
    depth = 0
    open_index = -1
    index = start - 1
    while index >= 0 and start - index <= 160:
        char = tex[index]
        if char == ")":
            depth += 1
        elif char == "(":
            if depth == 0:
                open_index = index
                break
            depth -= 1
        elif char == "\n" and start - index > 120:
            break
        index -= 1
    if open_index < 0:
        return False
    depth = 1
    index = start
    while index < len(tex) and index - start <= 200:
        char = tex[index]
        if char == "(":
            depth += 1
        elif char == ")":
            depth -= 1
            if depth == 0:
                return True
        index += 1
    return False


def _prose_code_matches(text: str) -> list[tuple[str, int, int, bool]]:
    """(token, start, end, is_item_code) for every raw-code form F8 must see.

    Phase 1i I17 (K7): the Phase 1d check scanned the X-wave form only. A
    survey variable of another NCES form is still a survey variable (the 1d
    allowance applies); an item-bank code is never a survey variable (the
    allowance does not apply, because the item's reader label is its wording).
    Phase 1j batch 58 (J8): while a generated run registry is active, every
    code-shaped survey variable or item-bank code declared by that registry is
    scanned too (item-bank codes win on overlap).
    Matches are returned in document order so occurrence counting (first
    mention) is unchanged.
    """
    found: list[tuple[str, int, int, bool]] = [
        (match.group(1), match.start(), match.end(), False)
        for match in _VARIABLE_RE.finditer(text)
    ]
    found.extend(
        (match.group(1), match.start(), match.end(), False)
        for match in _SURVEY_VARIABLE_EXTRA_RE.finditer(text)
    )
    found.extend(
        (match.group(1), match.start(), match.end(), True)
        for match in _ITEM_CODE_RE.finditer(text)
    )
    active = raw_codes.active_code_set()
    if active is None:
        found.sort(key=lambda entry: entry[1])
        return found

    by_span: dict[tuple[int, int], tuple[str, int, int, bool]] = {}
    for entry in found:
        span = (entry[1], entry[2])
        prev = by_span.get(span)
        if prev is None or (entry[3] and not prev[3]):
            by_span[span] = entry
    if active.survey_pattern is not None:
        for match in active.survey_pattern.finditer(text):
            span = (match.start(), match.end())
            # An active registry's own survey-variable declaration wins over
            # NCES item-code heuristics (survey_codes is disjoint from item_codes).
            by_span[span] = (match.group(1), span[0], span[1], False)
    if active.item_pattern is not None:
        for match in active.item_pattern.finditer(text):
            span = (match.start(), match.end())
            by_span[span] = (match.group(1), span[0], span[1], True)

    merged = list(by_span.values())
    merged.sort(key=lambda entry: (entry[1], -(entry[2] - entry[1])))
    return merged


def check_variable_names(
    tex: str, pages: list[str], out_dir: Optional[Path] = None
) -> list[Finding]:
    """F8: survey variable names and pipeline-derived names in prose.

    §2.5 allows a survey variable name in exactly two places:
    * Measures, as a parenthetical at first mention ("math self-efficacy
      (X1MTHEFF)");
    * a variables table.
    Everything else -- RQ wording, results prose, subgroup tables' row labels
    -- uses the registry label.  A pipeline-derived name (dropout_derived) is
    never allowed; it is not a published variable.

    Phase 1i I17 (K7): the raw-code set is every uppercase NCES identifier
    form, not only the X-wave one, and it includes item-bank codes
    (S1MTESTS). The Measures first-mention parenthetical allowance covers
    survey variable names only; an item code is a reader-visible identifier
    wherever it is printed (the item's label is its wording, not a code).
    """
    findings: list[Finding] = []
    if not tex:
        active = raw_codes.active_code_set()
        for page_number, page_text in enumerate(pages, start=1):
            cleaned = clean_page_text(page_text)
            seen_pdf: set[str] = set()
            for token, start, end, is_item in _prose_code_matches(cleaned):
                seen_pdf.add(token)
                kind = (
                    "item-bank code " + repr(token)
                    + " (use the item wording)"
                    if is_item
                    else "survey variable name " + repr(token)
                    + " (use the registry label)"
                )
                _add(
                    findings,
                    "MS_VARIABLE_NAME_IN_PROSE",
                    kind + " in reader-visible prose",
                    where=_page_where(page_number),
                    snippet=_snippet(cleaned[max(0, start - 80):end + 80]),
                )
            for match in _SNAKE_CASE_RE.finditer(cleaned):
                token = match.group(1)
                if active is not None and token in seen_pdf:
                    continue
                tail = cleaned[match.end():match.end() + 6]
                if re.match(r"\.[a-z]{2,4}\b", tail):
                    continue
                _add(
                    findings,
                    "MS_PIPELINE_DERIVED_NAME",
                    "pipeline-derived identifier " + repr(token)
                    + " in reader-visible prose; use the registry label",
                    where=_page_where(page_number),
                    snippet=_snippet(cleaned[max(0, match.start() - 80):match.end() + 80]),
                )
            if active is not None and active.encoded_pattern is not None:
                for match in active.encoded_pattern.finditer(cleaned):
                    token = match.group(1)
                    if (
                        token in active.all_codes
                        or token in seen_pdf
                        or _SNAKE_CASE_RE.fullmatch(token)
                    ):
                        continue
                    tail = cleaned[match.end():match.end() + 6]
                    if re.match(r"\.[a-z]{2,4}\b", tail):
                        continue
                    _add(
                        findings,
                        "MS_PIPELINE_DERIVED_NAME",
                        "pipeline-derived identifier " + repr(token)
                        + " in reader-visible prose; use the registry label",
                        where=_page_where(page_number),
                        snippet=_snippet(cleaned[max(0, match.start() - 80):match.end() + 80]),
                    )
        return findings

    active = raw_codes.active_code_set()
    visible_tex = _authored_visible_tex(tex)
    if active is not None:
        # Unescape LaTeX underscores so W\_FSTUWT and ST004D01T\_Female are
        # matched whole while preserving exact line numbers and keeping
        # hand-written runs byte-identical.
        visible_tex = visible_tex.replace("\\_", "_")
    invisible = _invisible_spans(visible_tex)
    sections = list(re.finditer(r"\\section\*?\s*\{([^{}]*)\}", visible_tex))
    measures_titles = ("measures", "measurement", "variables", "instrument")
    first_occurrence: dict[str, int] = {}
    table_flagged: set[tuple[str, int]] = set()
    seen_occurrence: dict[str, int] = {}
    for token, start, end, is_item in _prose_code_matches(visible_tex):
        if not _is_visible(invisible, start, end):
            continue
        occurrence = seen_occurrence.get(token, 0) + 1
        seen_occurrence[token] = occurrence
        section = _section_title_at(visible_tex, start)
        table = _table_at(visible_tex, start)
        if table is not None:
            if table["variables_table"]:
                continue
            key = (token, table["start"])
            if key in table_flagged:
                continue
            table_flagged.add(key)
            _add(
                findings,
                "MS_VARIABLE_NAME_IN_PROSE",
                "table " + repr(table["caption"] or "table")
                + (" uses item-bank code " if is_item else " uses survey variable name ")
                + repr(token)
                + " where the reader label belongs (variables tables only)",
                where=f"paper.tex L{visible_tex.count(chr(10), 0, start) + 1}",
                snippet=_snippet(visible_tex[max(0, start - 100):end + 100]),
            )
            continue
        in_measures = any(
            re.search(r"\b" + word, section, re.IGNORECASE)
            for word in measures_titles
        )
        first = first_occurrence.get(token, 0) == 0
        first_occurrence[token] = occurrence
        if (
            not is_item
            and first
            and in_measures
            and _inside_first_mention_parenthetical(visible_tex, start, end)
        ):
            continue
        if is_item:
            reason = (
                "the 1d allowance covers survey variable names, so an item "
                "code is raw even in a Measures parenthetical; use the item wording"
            )
            subject = "item-bank code " + repr(token)
        else:
            reason = (
                "outside the Measures first-mention parenthetical"
                if not in_measures
                else "not a first-mention parenthetical in Measures"
            ) + "; use the registry label"
            subject = "survey variable name " + repr(token)
        _add(
            findings,
            "MS_VARIABLE_NAME_IN_PROSE",
            subject + " appears in " + repr(section) + " (" + reason + ")",
            where=f"paper.tex L{visible_tex.count(chr(10), 0, start) + 1}",
            snippet=_snippet(visible_tex[max(0, start - 100):end + 100]),
        )

    # Pipeline-derived identifiers never belong in the manuscript.
    for match in _SNAKE_CASE_RE.finditer(visible_tex):
        token = match.group(1)
        start, end = match.start(), match.end()
        if not _is_visible(invisible, start, end):
            continue
        tail = visible_tex[end:end + 8]
        if re.match(r"\.[a-z]{2,4}\b", tail):
            continue
        if token in seen_occurrence:
            continue
        _add(
            findings,
            "MS_PIPELINE_DERIVED_NAME",
            "pipeline-derived identifier " + repr(token)
            + " in reader-visible prose; name the quantity with the registry label",
            where=f"paper.tex L{visible_tex.count(chr(10), 0, start) + 1}",
            snippet=_snippet(visible_tex[max(0, start - 100):end + 100]),
        )
    if active is not None and active.encoded_pattern is not None:
        for match in active.encoded_pattern.finditer(visible_tex):
            token = match.group(1)
            start, end = match.start(), match.end()
            if token in active.all_codes or _SNAKE_CASE_RE.fullmatch(token):
                continue
            if not _is_visible(invisible, start, end):
                continue
            tail = visible_tex[end:end + 8]
            if re.match(r"\.[a-z]{2,4}\b", tail):
                continue
            if token in seen_occurrence:
                continue
            _add(
                findings,
                "MS_PIPELINE_DERIVED_NAME",
                "pipeline-derived identifier " + repr(token)
                + " in reader-visible prose; name the quantity with the registry label",
                where=f"paper.tex L{visible_tex.count(chr(10), 0, start) + 1}",
                snippet=_snippet(visible_tex[max(0, start - 100):end + 100]),
            )

    # Batch 68.1 (B68-2 / M1): when an active generated run registry is loaded,
    # also scan math spans for active survey/item codes and lavaan factor LHS
    # codes (e.g. MATHANX =~ ST292Q01JA + ...) that _invisible_spans blanks.
    if active is not None:
        math_safe_acronyms = raw_codes.SAFE_PROSE_ACRONYMS | frozenset(
            {
                "AIC", "BIC", "CFI", "TLI", "SRMR", "RMSEA", "FIML", "MLR",
                "SEM", "CFA", "EFA", "IRT", "GRM", "DIF", "LRT", "MAX", "MIN",
                "VAR", "COV", "COR", "EXP", "LOG", "SIN", "COS", "TAN", "SUP",
                "INF", "LIM", "SUM", "PROD", "ARG", "DET", "DIAG", "SE", "SD",
                "DF", "CI", "OR", "HR", "RR",
            }
        )
        spec_factor_codes: set[str] = set()
        if out_dir is not None:
            spec_obj = _load_json(Path(out_dir) / "research_spec.json")
            raw_sn = spec_obj.get("scale_name")
            if (
                isinstance(raw_sn, str)
                and re.fullmatch(r"[A-Z][A-Z0-9_]{3,}", raw_sn.strip())
                and raw_sn.strip() not in math_safe_acronyms
            ):
                spec_factor_codes.add(raw_sn.strip())
            raw_fm = spec_obj.get("factor_model")
            if isinstance(raw_fm, str) and raw_fm.strip():
                for fm_m in re.finditer(
                    r"(?<![\\A-Za-z0-9_])([A-Z][A-Z0-9_]{2,})\s*(?:=~|=\s*\\sim\b)",
                    raw_fm,
                ):
                    if fm_m.group(1) not in math_safe_acronyms:
                        spec_factor_codes.add(fm_m.group(1))
        comment_blanked = _blank(
            visible_tex, [(m.start(), m.end()) for m in _COMMENT_RE.finditer(visible_tex)]
        )
        inv_arg_spans = [
            (m.start(), m.end()) for m in _INVISIBLE_ARG_RE.finditer(comment_blanked)
        ]
        raw_math_spans: list[tuple[int, int]] = []
        for m_pat in _MATH_SPANS:
            for m_sp in m_pat.finditer(comment_blanked):
                raw_math_spans.append((m_sp.start(), m_sp.end()))
        raw_math_spans.sort(key=lambda sp: (sp[0], -(sp[1] - sp[0])))
        dedup_math_spans: list[tuple[int, int]] = []
        for m_lo, m_hi in raw_math_spans:
            if dedup_math_spans and m_hi <= dedup_math_spans[-1][1]:
                continue
            dedup_math_spans.append((m_lo, m_hi))
        for m_lo, m_hi in dedup_math_spans:
            m_slice = comment_blanked[m_lo:m_hi]
            local_fc = set(spec_factor_codes)
            for lm in re.finditer(
                r"(?<![\\A-Za-z0-9_])([A-Z][A-Z0-9_]{2,})(?:\s*\})?\s*(?:=~|=\s*\\sim\b)",
                m_slice,
            ):
                if lm.group(1) not in math_safe_acronyms:
                    local_fc.add(lm.group(1))
            math_hits: dict[tuple[int, int], tuple[str, bool]] = {}
            if active.survey_pattern is not None:
                for sm in active.survey_pattern.finditer(m_slice):
                    abs_s, abs_e = m_lo + sm.start(), m_lo + sm.end()
                    if (abs_s == 0 or comment_blanked[abs_s - 1] != "\\") and _is_visible(
                        inv_arg_spans, abs_s, abs_e
                    ):
                        math_hits[(abs_s, abs_e)] = (sm.group(1), False)
            if active.item_pattern is not None:
                for im in active.item_pattern.finditer(m_slice):
                    abs_s, abs_e = m_lo + im.start(), m_lo + im.end()
                    if (abs_s == 0 or comment_blanked[abs_s - 1] != "\\") and _is_visible(
                        inv_arg_spans, abs_s, abs_e
                    ):
                        math_hits[(abs_s, abs_e)] = (im.group(1), True)
            for fc_tok in sorted(local_fc):
                fc_re = re.compile(
                    r"(?<![\\A-Za-z0-9_])(" + re.escape(fc_tok) + r")(?![A-Za-z0-9_])"
                )
                for fcm in fc_re.finditer(m_slice):
                    abs_s, abs_e = m_lo + fcm.start(), m_lo + fcm.end()
                    if _is_visible(inv_arg_spans, abs_s, abs_e):
                        math_hits.setdefault((abs_s, abs_e), (fcm.group(1), False))
            for (abs_s, abs_e), (m_tok, m_is_item) in sorted(math_hits.items()):
                m_sec = _section_title_at(visible_tex, abs_s)
                m_subj = (
                    "item-bank code " + repr(m_tok)
                    if m_is_item
                    else "survey or factor code " + repr(m_tok)
                )
                _add(
                    findings,
                    "MS_VARIABLE_NAME_IN_PROSE",
                    m_subj
                    + " appears inside math in "
                    + repr(m_sec)
                    + " (use mathematical notation or reader labels, never raw codes)",
                    where=f"paper.tex L{visible_tex.count(chr(10), 0, abs_s) + 1}",
                    snippet=_snippet(visible_tex[max(0, abs_s - 100) : abs_e + 100]),
                )

    # Tables pulled in with \input live in their own files; Table 2's row
    # labels are exactly where F8's variable names hid from a tex-only scan.
    if out_dir is not None:
        for include in re.finditer(r"\\input\{(tables/[^}]+)\}", visible_tex):
            name = include.group(1)
            path = out_dir / (name if name.endswith(".tex") else name + ".tex")
            if not path.exists():
                continue
            content = _read_text(path)
            if active is not None:
                content = content.replace("\\_", "_")
            caption_match = re.search(r"\\caption\s*\{([^{}]*)\}", content)
            caption = (
                strip_tex_commands(caption_match.group(1)) if caption_match else ""
            )
            if re.search(r"\bvariables?\b", caption, re.IGNORECASE):
                continue
            flagged: set[str] = set()
            for token, match_start, match_end, is_item in _prose_code_matches(content):
                if token in flagged:
                    continue
                flagged.add(token)
                _add(
                    findings,
                    "MS_VARIABLE_NAME_IN_PROSE",
                    "table " + repr(caption or name)
                    + (" uses item-bank code " if is_item else " uses survey variable name ")
                    + repr(token)
                    + " where the reader label belongs (variables tables only)",
                    where=name,
                    snippet=_snippet(content[max(0, match_start - 80):match_end + 80]),
                )
            if active is not None and active.encoded_pattern is not None:
                for match in active.encoded_pattern.finditer(content):
                    token = match.group(1)
                    if token in active.all_codes or token in flagged:
                        continue
                    flagged.add(token)
                    _add(
                        findings,
                        "MS_PIPELINE_DERIVED_NAME",
                        "table " + repr(caption or name)
                        + " uses pipeline-derived identifier "
                        + repr(token)
                        + " where the reader label belongs",
                        where=name,
                        snippet=_snippet(content[max(0, match.start() - 80):match.end() + 80]),
                    )
    return findings


#: Phase 1i I17: the release fact F8's reader-visible raw identifiers map to.
#: It is an OBSERVED fact (recorded and reported; non-blocking until the
#: section-1 measurement rule is met). One producer: this module's
#: raw_identifier_findings(), which folds the two Phase 1d finding codes into
#: the one reader-visible fact a release record stores.
RAW_IDENTIFIER_IN_PROSE = "raw_identifier_in_prose"

RAW_IDENTIFIER_CHECK_CODES: tuple[str, ...] = (
    "MS_VARIABLE_NAME_IN_PROSE",
    "MS_PIPELINE_DERIVED_NAME",
)


def raw_identifier_findings(
    tex: Optional[str],
    pages: Optional[list[str]] = None,
    out_dir: Any = None,
    *,
    source: str = "manuscript_checks",
) -> list[dict[str, Any]]:
    """F8 as one release fact: raw identifiers a reader can see.

    Phase 1i I17 (K7): F8 detected uppercase NCES codes and pipeline-derived
    names but its findings stopped at finalize's ``findings`` list and never
    reached the release record, because ``MS_VARIABLE_NAME_IN_PROSE`` is not a
    fail-closed fact. This producer maps every F8 hit (survey variable names,
    check ``MS_VARIABLE_NAME_IN_PROSE``; pipeline-derived names, check
    ``MS_PIPELINE_DERIVED_NAME``; item-bank codes are reported by the first
    code) to the observed fact ``raw_identifier_in_prose`` in the release
    collector shape ``{code, severity, message, where, snippet, source}``.

    Pure over its arguments except for the optional ``out_dir`` input-table
    read: the same call the release battery makes on the released paper.tex.
    """
    from pathlib import Path as _Path

    resolved: Optional[_Path] = None
    if out_dir is not None:
        resolved = out_dir if isinstance(out_dir, _Path) else _Path(str(out_dir))
    check_findings = check_variable_names(tex or "", list(pages or []), resolved)
    fact_findings: list[dict[str, Any]] = []
    for finding in check_findings:
        if finding.code not in RAW_IDENTIFIER_CHECK_CODES:
            continue
        fact_findings.append(
            {
                "code": RAW_IDENTIFIER_IN_PROSE,
                "severity": "major",
                "message": finding.message,
                "where": finding.where,
                "snippet": finding.snippet,
                "source": source,
                "check": finding.code,
            }
        )
    return fact_findings


#: Approved placeholder facts (§1): "Author, U.", "Author (", "Unknown",
#: "TODO", "TBD", "XXX".  The patterns are narrow on purpose: "the authors
#: declare" and the Author Note's generated-by disclosure are not placeholders.
_PLACEHOLDER_PATTERNS: tuple[tuple[str, str, bool], ...] = (
    (r"(?<![A-Za-z])Author,\s*[A-Z]\.", "placeholder author 'Author, U.'", False),
    (r"(?<![A-Za-z])Author\s*\((?:19|20)\d{2}\)", "placeholder author 'Author (Year)'", False),
    (r"\bUnknown\s*\((?:19|20)\d{2}\)", "placeholder author 'Unknown (Year)'", False),
    (r"(?m)^\s*Unknown\s*$", "placeholder name 'Unknown'", False),
    (r"\bTODO\b", "'TODO' placeholder left in the manuscript", True),
    (r"\bTBD\b", "'TBD' placeholder left in the manuscript", True),
    (r"\bXXX\b", "'XXX' placeholder left in the manuscript", True),
    # PHASE1G_INSTRUCTIONS section 6.1: any bracket token that survives into
    # the manuscript or the PDF is an unresolved placeholder -- a real locked
    # token is \u27e6digits\u27e7, but a leaked "\u27e6number\u27e7" /
    # "\u27e6citation\u27e7" is just as much a defect (I10). The 1f check
    # pattern list had no bracket form at all, so 8 leaked rewrites passed it.
    (r"\u27e6[^\u27e7\n]*\u27e7", "unresolved placeholder token '\u27e6...\u27e7'", True),
)


def check_placeholders(tex: Optional[str], pages: list[str]) -> list[Finding]:
    """F3: placeholder author and unfinished markers (fail-closed fact)."""
    findings: list[Finding] = []
    for page_number, page_text in enumerate(pages, start=1):
        text = _strip_author_note(page_text)
        for pattern, label, _ in _PLACEHOLDER_PATTERNS:
            for match in re.finditer(pattern, text):
                _add(
                    findings,
                    "placeholder_text",
                    label,
                    where=_page_where(page_number),
                    snippet=_snippet(text[max(0, match.start() - 100):match.end() + 120]),
                )
    if tex:
        visible_tex = _authored_visible_tex(tex)
        invisible = _invisible_spans(visible_tex)
        for pattern, label, _ in _PLACEHOLDER_PATTERNS:
            for match in re.finditer(pattern, visible_tex):
                if not _is_visible(invisible, match.start(), match.end()):
                    continue
                _add(
                    findings,
                    "placeholder_text",
                    label,
                    where=f"paper.tex L{visible_tex.count(chr(10), 0, match.start()) + 1}",
                    snippet=_snippet(
                        visible_tex[max(0, match.start() - 100):match.end() + 120]
                    ),
                )
    return findings


_LOWER_START_EXEMPT: frozenset[str] = frozenset(
    {
        "et",
        "al",
        "e",
        "g",
        "i",
        "vs",
        "cf",
        "p",
        "pp",
        "fig",
        "figs",
        "no",
        "nos",
        "vol",
        "ch",
        "sec",
        "eq",
        "eqs",
        "ref",
        "refs",
        "dr",
        "mr",
        "ms",
        "mrs",
        "prof",
        "st",
        "jr",
        "sr",
        "u",
        "s",
        "d",
        "c",
        "approx",
        "ca",
    }
)

_COLLEAGUES_RE = re.compile(
    r"\b(?:and\s+)?colleagues['\u2019]\s+"
    r"(?:point|work|study|studies|finding|findings|research|argument|claim|claims|"
    r"results?|analysis|view|framework|model|approach|dataset|sample|estimate|"
    r"conclusion|conclusions)\b",
    re.IGNORECASE,
)


def _named_author_before(text: str, start: int) -> bool:
    prefix = text[max(0, start - 90):start]
    return bool(
        re.search(
            r"(?:\b[A-Z][A-Za-z\-]+(?:\s+(?:et\s+al\.?|and\s+[A-Z][A-Za-z\-]+))*"
            r"|\bet\s+al\.?)\s*$",
            prefix,
        )
    )


def check_sentence_integrity(
    sentences: list[Sentence], tex: Optional[str] = None
) -> list[Finding]:
    """F2: broken sentences left by citation-token deletion.

    Two reader-visible fingerprints: a lower-case word after a period (the
    deleted citation was the sentence's subject) and "and colleagues'" with
    no named author before it (the deleted token was the surname).

    Phase 1j WP2: when the manuscript source is available the lower-case
    check reads the LaTeX sentence structure (src/latex_sentence_checks.py),
    not the PDF text. pdftotext breaks sentences at every line wrap, page and
    float, so the PDF check reported continuation lines as sentences; on the
    21 released 1i batch papers the LaTeX check caught every deleted-author
    sentence and none of those fragments (runs/phase1j_sentence_replay.md).
    """
    findings: list[Finding] = []
    if tex is not None:
        from src.latex_sentence_checks import lowercase_sentence_starts

        for item in lowercase_sentence_starts(tex):
            _add(
                findings,
                "MS_SENTENCE_LOWERCASE_START",
                "sentence begins with the lower-case word "
                + repr(item["word"])
                + " after a period; a citation token was probably deleted",
                where="paper.tex " + str(item.get("where") or "body") + " offset " + str(item["offset"]),
                snippet=_snippet(item["snippet"]),
            )
    for sentence in sentences:
        text = sentence.text.strip()
        if not text:
            continue
        first = text[0]
        if first.islower() and tex is None:
            head = re.split(r"[^A-Za-z]+", text)[0].lower()
            # "da Silva et al. (2026)" begins a sentence mid-sentence in the
            # source; a lower-case particle before a capitalised surname is
            # not a broken sentence.
            particle_name = bool(re.match(r"^[a-z]{1,4}\s+[A-Z][a-z]+\b", text))
            if (
                head not in _LOWER_START_EXEMPT
                and len(text) > 6
                and not particle_name
            ):
                if not _COLLEAGUES_RE.match(text):
                    _add(
                        findings,
                        "MS_SENTENCE_LOWERCASE_START",
                        "sentence begins with the lower-case word "
                        + repr(head)
                        + " after a period; a citation token was probably deleted",
                        where=_page_where(sentence.page),
                        snippet=_snippet(text),
                    )
        for match in _COLLEAGUES_RE.finditer(text):
            if not _named_author_before(text, match.start()):
                _add(
                    findings,
                    "MS_COLLEAGUES_NO_AUTHOR",
                    "'and colleagues' has no named author before it; the cited "
                    "surname was probably deleted",
                    where=_page_where(sentence.page),
                    snippet=_snippet(text),
                )
    return findings


# ==== SECTION: TABLE FORMAT (F18, src/tables.py producers) ====


def check_table_format(tex: Optional[str], out_dir: Path) -> list[Finding]:
    """F18: empty metric columns and counts without thousands separators.

    The table-format producers live in src/tables.py (one deterministic
    producer for table defects); this check only routes their output into the
    manuscript finding list, quoting the table file so the rewrite is targeted.
    """
    findings: list[Finding] = []
    if not tex:
        return findings
    sources: list[tuple[str, str]] = []
    for match in re.finditer(
        r"\\begin\{table\*?\}(.*?)\\end\{table\*?\}", tex, re.DOTALL
    ):
        sources.append(("paper.tex table", match.group(1)))
    for include in re.finditer(r"\\input\{(tables/[^}]+)\}", tex):
        name = include.group(1)
        path = out_dir / (name if name.endswith(".tex") else name + ".tex")
        if path.exists():
            sources.append((name, _read_text(path)))
    for label, raw in sources:
        empty = empty_metric_columns(raw)
        if empty:
            _add(
                findings,
                "MS_EMPTY_METRIC_COLUMNS",
                "empty metric column(s) " + ", ".join(repr(name) for name in empty)
                + " in " + label
                + ": every data cell is a dash, which tells a reader nothing",
                where=label,
                snippet="empty columns: " + ", ".join(empty),
            )
        missing = thousands_separator_missing(raw)
        if missing:
            _add(
                findings,
                "MS_THOUSANDS_SEPARATOR_MISSING",
                "count(s) printed without a thousands separator in " + label
                + ": " + ", ".join(repr(token) for token in missing)
                + "; render counts as integers with separators",
                where=label,
                snippet=", ".join(missing),
            )
    return findings


# ==== SECTION: PUBLIC API ====


# ---------------------------------------------------------------------------
# PHASE 1e READER-VISIBLE FACTS (owner §0 G1-G8, §1 approvals, §2.3-§2.6)
# ---------------------------------------------------------------------------
#
# Each fact below is produced by exactly one function in this section and is
# mapped to one release signal in src/release.py.  The producer decides only
# whether the observed defect exists; the release mapping is release.py's job.

#: Assistant text: text addressed to a user or an editor, or text about a
#: rewrite (owner §1 approval, 2026-11-02).  Patterns are the owner's own list
#: plus the neighbouring first-person forms; every pattern requires a phrase a
#: researcher does not write in a paper, so the fact is fail-closed.
_ASSISTANT_TEXT_PATTERNS: tuple[tuple[str, str], ...] = (
    (r"\bI (?:need|want|have|will|can|would|am going|must) to\b", "first-person instruction ('I need to ...')"),
    (r"\bI(?:'ll|'ve|'m)\b", "first-person contraction ('I'll', 'I've', 'I'm')"),
    (r"\b(?:you provided|you asked|you gave|your (?:paper|manuscript|text|sentence)|please provide|please note|please find)\b", "text addressed to a user or editor"),
    (r"\bhere (?:is|are) the (?:rewritten|revised|sentence|paragraph|text|summary|answer|output|data)\b", "assistant preamble ('here is the ...')"),
    (r"\bSPAN\b", "rewrite instruction token 'SPAN'"),
    (r"\bSENTENCE\b", "rewrite instruction token 'SENTENCE'"),
    (r"\b(?:I (?:have |had )?rewritten|we (?:have |had )?rewritten|the rewritten (?:sentence|version|text|paragraph))\b", "text about a rewrite ('rewritten')"),
    # H10 (Phase 1f): "as a model" is ordinary research English ("a
    # triangulation check rather than as a model competition", "the scale is
    # used as a model feature"). It produced 2 production hits, both false.
    (r"\b(?:as an AI|language model|the assistant)\b", "assistant self-reference"),
    (r"\b(?:let me know|I hope this|hope this helps|feel free to)\b", "assistant closing"),
    (r"\b(?:here is the|here is a) (?:revised|updated|rewritten)\b", "assistant preamble"),
)

#: Bracketed metadata notes the owner saw printed in released papers
#: ("[Venue metadata unavailable]", any "[... unavailable]" / "[... missing]").
#: "[not estimable]" is legitimate table content and is excluded.
_PLACEHOLDER_BRACKET_RE = re.compile(
    r"\[\s*[^\[\]]{0,120}?\b(?:unavailable|missing|not available|to be added|"
    r"to be determined|TBD|placeholder)\b[^\[\]]{0,120}?\s*\]",
    re.IGNORECASE | re.DOTALL,
)
#: An affiliation word printed where an author surname belongs: the owner's
#: examples are "University, S. Y. N. C. S., ..." and "University, I.".
_AFFILIATION_AUTHOR_RE = re.compile(
    r"\b(?:University|Institute|Department|College|School of)\s*,\s*(?:[A-Z]\.\s*){1,6}",
)
#: A single-letter family name in an author list: "& C., L. G.".
_SINGLE_LETTER_SURNAME_RE = re.compile(
    r"(?:&|;|,)\s*[A-Z]\s*\.?\s*,\s*(?:[A-Z]\.\s*){1,6}"
)
#: A lower-case initial after a surname ("Na, i. N. M.") is a misparsed
#: author list, never a legitimate reference.
_LOWER_INITIAL_RE = re.compile(r"\b[A-Z][A-Za-z'’-]+,\s+[a-z]\.\s*[A-Z]\.")

#: Sentence-level exemption for software paragraphs: the owner's exception is
#: "a Software paragraph that lists packages and versions" (§1).
_SOFTWARE_SENTENCE_RE = re.compile(
    r"\bsoftware\b|\bpackages?\b.*\bversions?\b|\bversions?\b.*\bpackages?\b",
    re.IGNORECASE,
)

#: Software-runtime talk in reader-visible prose: a package was missing, a
#: refuter could not run, a module failed.  These are code identifiers / error
#: strings under section 1 even when no snake_case token appears.
_SOFTWARE_RUNTIME_PATTERNS: tuple[str, ...] = (
    r"\b(?:the )?(?:sensitivity|robustness|identification|matching) package "
    r"that (?:this|the) run could not\b",
    r"\b(?:module|package|library) (?:was|were|is|are) (?:unavailable|missing|not importable)\b",
    r"\b(?:DoWhy|dowhy|EconML|econml) (?:refuters?|library|module|package)\b",
    r"\bthe (?:sensitivity|placebo|random-common-cause|data-subset|"
    r"unobserved-confounding) refuters?\b",
    r"\b(?:could|can|did|does) not (?:be )?import(?:ed|able)?\b",
)

#: R and Python error strings are code, not prose (§1: "R or Python error
#: strings").
_ERROR_STRING_PATTERNS: tuple[str, ...] = (
    r"missing value where (?:TRUE/FALSE|a TRUE/FALSE) needed",
    r"\bError in [a-z_][a-z0-9_]*\s*\(",
    r"\berror: [a-z_][a-z0-9_]*",
    r"object '[^']+' not found",
    r"could not find function \"?[a-z_][a-z0-9_.]*\"?",
    r"subscript out of bounds",
    r"non-numeric argument to",
    r"\bTraceback \(most recent call last\)",
    r"\b(?:KeyError|ValueError|TypeError|RuntimeError|AttributeError|ImportError|"
    r"NameError|IndexError|ZeroDivisionError|LinAlgError)\b",
    r"\binfinite or missing values\b",
    # Phase 1i I9 (K8): the ITR cell's policy-tree walk failed with numpy's
    # "The truth value of an array with more than one element is ambiguous.
    # Use a.any() or a.all()" and the Writer quoted it in the paper. The old
    # list caught it only by accident ("a.any"/"a.all" look like dotted names);
    # the error itself is the code string.
    r"\btruth value of (?:an array|a sequence|a Series)\b[^.]{0,120}?\bambiguous\b",
)

#: A generic "error: ..." match is only code when the surrounding text cues a
#: runtime (the Writer's ordinary phrase "coding error: the CFA recovers ..." is
#: prose, not an R/Python error string).  Runtime cue words keep the true
#: positives ("the pipeline returned error: missing_data").
_RUNTIME_ERROR_CUE_RE = re.compile(
    r"\b(?:r|python|runtime|traceback|console|stderr|execution|sandbox|tool|"
    r"returned|raised|printed|threw|aborted)\b",
    re.IGNORECASE,
)


def _generic_error_string_is_runtime(text: str, match: re.Match[str]) -> bool:
    """Whether a generic "error: ..." match is a runtime error string."""
    if not match.group(0).lower().startswith("error: "):
        return True
    window = str(text)[max(0, match.start() - 100): match.end() + 100].lower()
    if "coding error" in window:
        return False
    return bool(_RUNTIME_ERROR_CUE_RE.search(window))

#: Pipeline-internal helper/module names the owner saw in released prose
#: (G6: "certified analysis_helpers.psy_cfa wrapper", "the psy_invariance
#: wrapper", "scale_pos_weight", "a sample_weight argument").  The list is
#: extended from the code base at call time by _code_identifiers().
_BUILTIN_CODE_IDENTIFIERS: tuple[str, ...] = (
    "analysis_helpers",
    "psy_cfa",
    "psy_invariance",
    "psy_ctt",
    "psy_dif",
    "psy_reliability",
    "scale_pos_weight",
    "sample_weight",
    "class_weight",
    "max_depth",
    "min_samples_leaf",
    "min_samples_split",
    "n_estimators",
    "learning_rate",
    "r_bridge",
)

_CODE_IDENTIFIER_CACHE: dict[str, tuple[str, ...]] = {}


def _code_identifiers() -> tuple[str, ...]:
    """Identifiers from this code base, cached for the process.

    §2.6: "build the identifier list for code_identifier_in_prose from the
    code base (function, module and helper names) and from R and Python error
    formats".  Only names that are unambiguously code are included: module
    stems that contain an underscore or end in _checks/_helpers/_bridge, and
    function/class names that contain an underscore.  Generic English words
    ("run", "main", "context") are deliberately left out; the snake_case
    pattern catches any other code-shaped token in prose.
    """
    cached = _CODE_IDENTIFIER_CACHE.get("identifiers")
    if cached is not None:
        return cached
    names: set[str] = set(_BUILTIN_CODE_IDENTIFIERS)
    repo_root = Path(__file__).resolve().parent.parent
    for folder in (repo_root / "src", repo_root / "r_helpers"):
        if not folder.is_dir():
            continue
        for path in sorted(folder.glob("*.py")):
            stem = path.stem
            if "_" in stem or stem.endswith(("_checks", "_helpers", "_bridge")):
                names.add(stem)
        for path in sorted(folder.glob("*.R")):
            try:
                content = path.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            for match in re.finditer(
                r"(?m)^\s*([A-Za-z][A-Za-z0-9_.]*)\s*<-\s*function", content
            ):
                name = match.group(1)
                if "_" in name:
                    names.add(name)
    helper = repo_root / "src" / "analysis_helpers.py"
    if helper.is_file():
        try:
            content = helper.read_text(encoding="utf-8", errors="replace")
        except OSError:
            content = ""
        for match in re.finditer(
            r"(?m)^\s*(?:def|class)\s+([A-Za-z_][A-Za-z0-9_]*)", content
        ):
            name = match.group(1)
            if "_" in name:
                names.add(name)
    result = tuple(sorted(names))
    _CODE_IDENTIFIER_CACHE["identifiers"] = result
    return result


#: Phase 1g section 5.5 / I5: a survey item printed in quotation marks is an
#: instrument quotation, not assistant text. The first-person pattern caught
#: the verbatim ELS item "I'm confident I can do an excellent job on math
#: tests" and blocked rev2_CAL_r2 for a data quote. Only quoted spans that
#: look like instrument wording are excluded; an unquoted first-person
#: self-reference from the model stays a finding.
_QUOTED_SPAN_RE = re.compile(
    r'(?:\u201c|\u2018\u2018|")([^\u201d"`]{0,600}?)(?:\u201d|\u2019\u2019|")',
    re.DOTALL,
)
#: The approved I5 exclusion: instrument wording as printed. Phase 1h (J28)
#: removed the blanket "I'm confident/certain ..." sentence rule (it excused
#: real assistant text); the exclusion is now the exact item-bank wording,
#: quoted in prose or printed as a figure's facet label. The first five are
#: the original I5 list; the rest are the ELS math self-efficacy stems the
#: 1f CAL DIF figure printed (recorded in that run's data_report.item_labels).
_ITEM_BANK_PHRASES: tuple[str, ...] = (
    "for what i want to do after high school",
    "i'm confident i can do an excellent job",
    "i am confident i can do an excellent job",
    "i'm certain i can understand",
    "i am certain i can understand",
    "i'm confident i can do an excellent job on math tests",
    "i'm certain i can understand the most difficult math material",
    "i'm confident i can understand the most complex math material",
    "i'm confident i can do an excellent job on math assignments",
    "i'm certain i can master the skills taught in math class",
)
_QUOTED_INSTRUMENT_START_RE = re.compile(
    r"(?i)^\W*(?:i(?:[’']m| am| [’']ll| will| have| can)\b|"
    r"for what i want to do\b|my |we )"
)
def _active_item_phrase_regex(phrase: str) -> str:
    words = phrase.split()
    escaped = [
        re.escape(w).replace(r"\-", r"(?:-|\u2010|\u2013)") for w in words
    ]
    lead = (
        r"(?<![A-Za-z0-9_])"
        if (words[0][:1].isalnum() or words[0][:1] == "_")
        else ""
    )
    tail = (
        r"(?![A-Za-z0-9_])"
        if (words[-1][-1:].isalnum() or words[-1][-1:] == "_")
        else ""
    )
    return lead + r"\s+".join(escaped) + tail


def _preserve_newlines(match: re.Match[str]) -> str:
    return " " + "\n" * match.group(0).count("\n")


def _strip_quoted_instrument_text(text: str) -> str:
    """Remove quoted survey-item wording before the assistant-text scan.

    Two shapes are excluded (owner I5): a quotation whose content begins like
    a first-person instrument item (``I'm confident ...'') and the item-bank
    wording "For what I want to do after high school" used as a table cell.
    Everything else, including unquoted first-person prose, is left for the
    existing patterns.

    Phase 1h section 4.3 undo (J28): the Phase 1g exclusion ALSO stripped every
    unquoted sentence beginning "I'm confident/certain ...", which silently
    excused real assistant text: "I'm confident this revision addresses the
    reviewer's concerns." did not fire. The owner's rule is quoted instrument
    text only; the exact item-bank wordings are still excluded because they
    print as table cells and facet labels.
    """
    if not text:
        return text
    active = raw_codes.active_code_set()
    if active is None:
        def repl(match: re.Match[str]) -> str:
            inner = match.group(1) or ""
            # PDF text extraction gives typographic apostrophes; the wording rules
            # are written with the straight form.
            plain = inner.replace("\u2019", "'").replace("\u2018", "'")
            lowered = re.sub(r"\s+", " ", plain).strip().lower()
            if _QUOTED_INSTRUMENT_START_RE.search(plain) or any(
                phrase in lowered for phrase in _ITEM_BANK_PHRASES
            ):
                return " "
            return match.group(0)

        stripped = _QUOTED_SPAN_RE.sub(repl, text)
        stripped = stripped.replace("\u2019", "'").replace("\u2018", "'")
        # Figure tick labels and table cells carry item-bank wording without
        # quotes; only the exact bank phrases are excluded (Phase 1h J28), never a
        # general "I'm confident ..." sentence: the reviewer-addressed sentence
        # must stay a finding.
        for phrase in _ITEM_BANK_PHRASES:
            stripped = re.sub(re.escape(phrase), " ", stripped, flags=re.IGNORECASE)
        return stripped

    extra_phrases = active.item_phrases

    def repl_active(match: re.Match[str]) -> str:
        inner = match.group(1) or ""
        plain = (
            inner.replace("\u2019", "'")
            .replace("\u2018", "'")
            .replace("\u2010", "-")
            .replace("\u2013", "-")
        )
        lowered = re.sub(r"\s+", " ", plain).strip().lower()
        if (
            _QUOTED_INSTRUMENT_START_RE.search(plain)
            or any(phrase in lowered for phrase in _ITEM_BANK_PHRASES)
            or any(phrase in lowered for phrase in extra_phrases)
        ):
            return _preserve_newlines(match)
        return match.group(0)

    stripped = _QUOTED_SPAN_RE.sub(repl_active, text)
    stripped = stripped.replace("\u2019", "'").replace("\u2018", "'")
    for phrase in _ITEM_BANK_PHRASES:
        stripped = re.sub(re.escape(phrase), " ", stripped, flags=re.IGNORECASE)
    for phrase in extra_phrases:
        stripped = re.sub(
            _active_item_phrase_regex(phrase),
            _preserve_newlines,
            stripped,
            flags=re.IGNORECASE,
        )
    if active.item_wrapped_pattern is not None:
        stripped = active.item_wrapped_pattern.sub(_preserve_newlines, stripped)
    return stripped


def check_assistant_text(tex: Optional[str], pages: list[str]) -> list[Finding]:
    """§1 fact: assistant text addressed to a user/editor or about a rewrite.

    Quoted instrument wording is excluded first (I5, section 5.5); a real
    model self-reference is still a finding.
    """
    findings: list[Finding] = []

    def scan(text: str, where: str) -> None:
        for pattern, label in _ASSISTANT_TEXT_PATTERNS:
            for match in re.finditer(pattern, text):
                _add(
                    findings,
                    "assistant_text",
                    label + ": " + repr(_snippet(match.group(0), 120)),
                    where=where,
                    snippet=_snippet(
                        text[max(0, match.start() - 140): match.end() + 160]
                    ),
                )

    for page_number, page_text in enumerate(pages, start=1):
        scan(
            re.sub(
                r"\s+",
                " ",
                _strip_quoted_instrument_text(_strip_author_note(page_text or "")),
            ),
            _page_where(page_number),
        )
    if tex:
        visible = _strip_author_note(_authored_visible_tex(tex))
        visible = _strip_quoted_instrument_text(visible)
        invisible = _invisible_spans(visible)
        for pattern, label in _ASSISTANT_TEXT_PATTERNS:
            for match in re.finditer(pattern, visible):
                if not _is_visible(invisible, match.start(), match.end()):
                    continue
                _add(
                    findings,
                    "assistant_text",
                    label + ": " + repr(_snippet(match.group(0), 120)),
                    where=f"paper.tex L{visible.count(chr(10), 0, match.start()) + 1}",
                    snippet=_snippet(
                        visible[max(0, match.start() - 140): match.end() + 160]
                    ),
                )
    return findings


def _scan_reference_region(
    pages: list[str], pattern: re.Pattern[str], label: str, code: str
) -> list[Finding]:
    """Scan the reference list for a bibliography defect.

    Affiliations and single-letter family names are defects of the printed
    reference list, so the scan starts at the References heading (and the
    title page's author block); the same words in body prose ("the University
    of ... sample") are legitimate.  When no References heading is found, the
    last ten pages are used: a reference list that does not print its heading
    is itself not a normal paper.
    """
    findings: list[Finding] = []
    start = reference_start_page(pages)
    if start > 1:
        targets = [1] + list(range(start, len(pages) + 1))
    elif start == 1:
        targets = list(range(1, len(pages) + 1))
    else:
        first = max(1, len(pages) - 9)
        targets = [1] + list(range(first, len(pages) + 1))
    for page_number in sorted(set(targets)):
        if page_number < 1 or page_number > len(pages):
            continue
        page_text = re.sub(
            r"\s+", " ", _strip_author_note(pages[page_number - 1] or "")
        )
        for match in pattern.finditer(page_text):
            _add(
                findings,
                code,
                label + ": " + repr(_snippet(match.group(0), 120)),
                where=_page_where(page_number),
                snippet=_snippet(
                    page_text[max(0, match.start() - 120): match.end() + 160]
                ),
            )
    return findings


def check_placeholders_extended(tex: Optional[str], pages: list[str]) -> list[Finding]:
    """§1 fact, extended: bracketed metadata notes and broken author metadata.

    The Phase 1d placeholder check saw "Author, U."; it could not see
    "[Venue metadata unavailable]" (printed 11 times across the released
    papers), affiliations printed as authors, or single-letter family names.
    Those are the same reader-visible fact, so they share the same fail-closed
    code and are produced here.
    """
    findings: list[Finding] = []
    for page_number, page_text in enumerate(pages, start=1):
        text = re.sub(r"\s+", " ", _strip_author_note(page_text or ""))
        for match in _PLACEHOLDER_BRACKET_RE.finditer(text):
            _add(
                findings,
                "placeholder_text",
                "bracketed metadata placeholder: "
                + repr(_snippet(match.group(0), 120)),
                where=_page_where(page_number),
                snippet=_snippet(text[max(0, match.start() - 140): match.end() + 160]),
            )
    if tex:
        visible = _strip_author_note(_authored_visible_tex(tex))
        invisible = _invisible_spans(visible)
        for match in _PLACEHOLDER_BRACKET_RE.finditer(visible):
            if not _is_visible(invisible, match.start(), match.end()):
                continue
            _add(
                findings,
                "placeholder_text",
                "bracketed metadata placeholder: "
                + repr(_snippet(match.group(0), 120)),
                where=f"paper.tex L{visible.count(chr(10), 0, match.start()) + 1}",
                snippet=_snippet(visible[max(0, match.start() - 140): match.end() + 160]),
            )
    findings.extend(
        _scan_reference_region(
            pages,
            _AFFILIATION_AUTHOR_RE,
            "affiliation word printed as an author name",
            "placeholder_text",
        )
    )
    findings.extend(
        _scan_reference_region(
            pages,
            _SINGLE_LETTER_SURNAME_RE,
            "single-letter family name in an author list",
            "placeholder_text",
        )
    )
    findings.extend(
        _scan_reference_region(
            pages,
            _LOWER_INITIAL_RE,
            "misparsed author name (lower-case initial)",
            "placeholder_text",
        )
    )
    return findings


#: An all-caps family name in the printed reference list: "BALFANZ, R." or
#: "IVER, D. J. M.". APA normalizes names; an all-caps surname is the
#: reader-visible defect G3.4 (the compound surname "Mac Iver" was split into
#: a particle and "IVER" by the bib pipeline).
_BIB_ALL_CAPS_SURNAME_RE = re.compile(
    r"\b[A-Z][A-Z'\u2019-]{2,}(?:,\s*(?:[A-Z]\.\s*){1,4})"
)
#: Bracketed publication metadata printed after a reference: the owner's
#: example is "Bandura, A. (1997). Self-efficacy: The exercise of control
#: [W. H. Freeman]."  "[Venue metadata unavailable]" is the placeholder fact
#: and is excluded here; "[not estimable]" is legitimate table content.
_BIB_BRACKET_METADATA_RE = re.compile(
    r"\[\s*(?:(?!unavailable|missing|not estimable)[A-Z][A-Za-z&.'\u2019 -]{2,60}?)"
    r"\s*\]"
)


def check_bibliography_format(pages: list[str]) -> list[Finding]:
    """G3.4/G3.5: printed bibliography names and bracketed metadata (section 2.6).

    The owner's examples: "BALFANZ, R., HERZOG, L., & IVER, D. J. M." for the
    author whose surname is Mac Iver, and "[W. H. Freeman]" after a book
    title.  Both are reader-visible defects of the printed reference list, so
    only pages from the References heading onward are scanned.  These are
    findings, not approved fail-closed facts (section 1 list).
    """
    findings: list[Finding] = []
    start = reference_start_page(pages)
    if start <= 0:
        start = max(1, len(pages) - 9)
    for page_number in range(start, len(pages) + 1):
        text = re.sub(
            r"\s+", " ", _strip_author_note(pages[page_number - 1] or "")
        )
        for match in _BIB_ALL_CAPS_SURNAME_RE.finditer(text):
            # A title in all caps can look like this; require a year within
            # the next 160 characters so a journal name in caps is not flagged.
            if not re.search(
                r"\((?:19|20)\d{2}\)", text[match.end(): match.end() + 160]
            ):
                continue
            _add(
                findings,
                "bibliography_name_format",
                "all-caps family name in the reference list ("
                + match.group(0)
                + "); names are normalized per APA (G3.4)",
                where=_page_where(page_number),
                snippet=_snippet(text[max(0, match.start() - 80): match.end() + 80]),
            )
        for match in _BIB_BRACKET_METADATA_RE.finditer(text):
            # The bracketed-metadata placeholder is the placeholder_text fact,
            # not a bibliography-format defect.
            if re.search(
                r"unavailable|missing|not estimable",
                match.group(0),
                re.IGNORECASE,
            ):
                continue
            before = text[max(0, match.start() - 220): match.start()]
            if not re.search(r"\((?:19|20)\d{2}\)\..*", before):
                continue
            _add(
                findings,
                "bibliography_metadata_format",
                "bracketed publication metadata printed in the reference list ("
                + _snippet(match.group(0), 60)
                + "); a book prints its publisher after the title, without "
                "brackets (G3.5)",
                where=_page_where(page_number),
                snippet=_snippet(text[max(0, match.start() - 100): match.end() + 100]),
            )
    return findings


#: A population claim that needs a weighted analysis to be honest (owner G19.3).
_NATIONAL_CLAIM_RE = re.compile(
    r"(?i)\b(?:nationally representative|national(?:ly)? population|"
    r"representative of the national|national probability sample)\b"
)
#: A weighted-analysis artifact: BRR replicate weights, survey weights, or a
#: weighted estimate block.  A file path or key fragment is enough: the claim
#: check only asks whether a weighted analysis exists at all.
_WEIGHTED_ARTIFACT_RE = re.compile(
    r"(?i)(?:brr|replicate[_ -]?weight|survey[_ -]?weight|"
    r"poststrat|design[_ -]?weight|weighted[_ -]?estimate|"
    r"wls[_ -]?weight|stratum|strata)"
)
#: The narrower marker that a *primary estimate* was weighted (section 5.5).
#: A descriptive Table 1 BRR block is not enough: the claim is about the
#: estimate, so the estimate block itself must record the weighted analysis.
_WEIGHTED_ESTIMATE_RE = re.compile(
    r"(?i)(?:weighted[_ -]?(?:estimate|result|analysis|point|effect|att|ate|"
    r"auc|metric)|survey[_ -]?weighted|design[_ -]?weighted|"
    r"weighted[_ -]?(?:by|using|with)|analysis[_ -]?weights?|"
    r"wls[_ -]?weight|ipw[_ -]?weight|sampling[_ -]?weight)"
)


def _walk_keys(node: Any, prefix: str = "") -> Iterable[str]:
    if isinstance(node, dict):
        for key, value in node.items():
            path = prefix + "." + str(key) if prefix else str(key)
            yield path
            yield from _walk_keys(value, path)
    elif isinstance(node, list):
        for index, value in enumerate(node[:20]):
            yield from _walk_keys(value, prefix + "." + str(index))


def check_national_representative_claim(
    tex: Optional[str], results: Optional[dict[str, Any]]
) -> list[Finding]:
    """Section 6.3 / owner G19.3: a national claim with no weighted analysis.

    ADVISORY finding (Lead ruling 2026-11-02): the owner-approved fail-closed
    list does not include it.  The owner's example: CAU says "a nationally
    representative United States cohort" while the analytic sample is 26% of
    the cohort and unweighted.
    """
    findings: list[Finding] = []
    if not tex:
        return findings
    visible = _authored_visible_tex(tex)
    invisible = _invisible_spans(visible)
    from src import registry_resolver

    gen_active = registry_resolver.active() is not None
    claims: list[tuple[int, str]] = []
    for match in _NATIONAL_CLAIM_RE.finditer(visible):
        if not _is_visible(invisible, match.start(), match.end()):
            continue
        if gen_active:
            from src.design_conformance import is_exempt_generated_weight_sentence

            if is_exempt_generated_weight_sentence(visible, match.start(), match.end()):
                continue
        claims.append((match.start(), match.group(0)))
    if not claims:
        return findings
    weighted_evidence = ""
    for keys in (results or {},):
        for key in _walk_keys(keys):
            if _WEIGHTED_ARTIFACT_RE.search(key):
                weighted_evidence = key
                break
        if weighted_evidence:
            break
    # Phase 1g section 5.5: any weighted artefact anywhere no longer exempts
    # every claim. The 1f check returned zero findings on rev2_DRP_r2 even
    # though it prints "a nationally representative longitudinal cohort" three
    # times, simply because results.json carries a table1_brr block (BRR SEs
    # for *descriptive* Table 1). The rule is about the PRIMARY estimate: a
    # claim is excused only when the estimate block itself records a weighted
    # analysis. A descriptive table can never license a population claim.
    primary_weighted = ""
    for key in _walk_keys(results or {}):
        lowered = key.lower()
        if lowered.startswith("table1_brr") or ".table1_brr" in lowered:
            continue
        if _WEIGHTED_ESTIMATE_RE.search(key):
            primary_weighted = key
            break
    if weighted_evidence and primary_weighted:
        return findings
    for start, phrase in claims:
        _add(
            findings,
            "national_representative_claim",
            "the manuscript claims a national population ("
            + repr(phrase)
            + ") but the results carry no weighted/BRR analysis; drop the "
            "claim or report the unweighted sample honestly (G19.3)",
            where=f"paper.tex L{visible.count(chr(10), 0, start) + 1}",
            snippet=_snippet(visible[max(0, start - 120): start + 200]),
        )
    return findings


def _norm_title(text: str) -> str:
    text = str(text or "").lower()
    text = text.replace("\u2019", "'")
    return " ".join(re.findall(r"[a-z0-9]+", text))


def _title_similar(a: str, b: str) -> bool:
    left = _norm_title(a)
    right = _norm_title(b)
    if not left or not right:
        return False
    if left == right or (len(left) > 20 and (left in right or right in left)):
        return True
    left_tokens = set(left.split())
    right_tokens = set(right.split())
    if not left_tokens or not right_tokens:
        return False
    jaccard = len(left_tokens & right_tokens) / len(left_tokens | right_tokens)
    return jaccard >= 0.8


def _bib_reference_titles(bib: Optional[str]) -> list[tuple[str, Optional[int]]]:
    """(title, year) for every bibliography entry."""
    entries: list[tuple[str, Optional[int]]] = []
    text = bib or ""
    starts = [match.start() for match in _BIB_ENTRY_RE.finditer(text)]
    for position, start in enumerate(starts):
        end = starts[position + 1] if position + 1 < len(starts) else len(text)
        block = text[start:end]
        fields: dict[str, str] = {}
        for field_match in _BIB_FIELD_RE.finditer(block):
            fields[field_match.group(1).lower()] = field_match.group(2)
        title = fields.get("title") or ""
        year_match = re.search(r"((?:19|20)\d{2})", fields.get("year", "") or fields.get("date", ""))
        if title:
            entries.append((title, int(year_match.group(1)) if year_match else None))
    return entries


def check_reference_canon(
    bib: Optional[str], spec: Optional[dict[str, Any]] = None
) -> list[Finding]:
    """Section 5.1/8 / owner G21: the bibliography must cite the methods canon.

    ADVISORY (Lead ruling 2026-11-02): counts topic-canon and methods-canon
    works against data_registry/literature_seeds.yaml; the requirement is
    >= 5 topic-canon and >= 3 methods-canon distinct works (owner section 8).
    A registry that cannot be read is recorded, not treated as a violation.
    """
    findings: list[Finding] = []
    if not bib:
        return findings
    try:
        from src.literature_seeds import TOPIC_CANON_MIN, METHODS_CANON_MIN, load_seeds
    except Exception:  # noqa: BLE001 - literature track absent: no finding
        return findings
    try:
        seeds = load_seeds()
    except Exception:  # noqa: BLE001 - unreadable registry is not a violation
        return findings
    works: list[dict[str, Any]] = []
    for topic in seeds.get("topics") or []:
        if not isinstance(topic, dict):
            continue
        for work in topic.get("works") or []:
            if isinstance(work, dict):
                works.append(work)
    references = _bib_reference_titles(bib)
    if not references:
        return findings
    topic_hits = 0
    methods_hits = 0
    for work in works:
        title = str(work.get("title") or "")
        family = (work.get("author_families") or [""])[0]
        for ref_title, ref_year in references:
            if not _title_similar(title, ref_title):
                continue
            work_year = work.get("year")
            if isinstance(work_year, int) and isinstance(ref_year, int) and abs(work_year - ref_year) > 1:
                continue
            canon_role = str(work.get("canon_role") or "topic").lower()
            if canon_role == "methods":
                methods_hits += 1
            else:
                topic_hits += 1
            break
    if topic_hits >= TOPIC_CANON_MIN and methods_hits >= METHODS_CANON_MIN:
        return findings
    _add(
        findings,
        "reference_canon_missing",
        "the bibliography cites "
        + str(topic_hits)
        + " topic-canon and "
        + str(methods_hits)
        + " methods-canon works; the requirement is "
        + str(TOPIC_CANON_MIN)
        + " and "
        + str(METHODS_CANON_MIN)
        + " (G21, section 5.1)",
        where="references.bib",
        snippet=", ".join(title for title, _year in references[:3]),
    )
    return findings


def _software_paragraph_spans(visible_tex: str) -> list[tuple[int, int]]:
    """Ranges of paragraphs that list software packages and versions (§1)."""
    spans: list[tuple[int, int]] = []
    for match in re.finditer(
        r"(?s)(?:^|\n)([^\n].*?)(?=\n\s*\n|\\section|\\subsection|\\begin\{)",
        visible_tex,
    ):
        paragraph = match.group(1)
        if not _SOFTWARE_SENTENCE_RE.search(paragraph):
            continue
        if not re.search(r"\b\d+\.\d+", paragraph):
            continue
        spans.append((match.start(), match.end()))
    return spans


def check_code_identifiers(tex: Optional[str], pages: list[str]) -> list[Finding]:
    """§1 fact: code identifiers and R/Python error strings in prose.

    The owner's G6 examples: "the certified analysis_helpers.psy_cfa wrapper",
    "The psy_invariance wrapper failed", "run the DoWhy refuters",
    "scale_pos_weight", "a sample_weight argument", and the R error string
    "missing value where TRUE/FALSE needed".  A Software paragraph that lists
    packages and versions is the one place package names are allowed.
    """
    findings: list[Finding] = []
    known = _code_identifiers()
    known_pattern = re.compile(
        r"\b(?:" + "|".join(re.escape(name) for name in known) + r")\b"
    )
    tokens: list[tuple[re.Pattern[str], str]] = [
        (_SNAKE_CASE_RE, "snake_case identifier"),
        (
            re.compile(r"\b[a-z][a-z0-9_]*(?:\.[a-z][a-z0-9_]+)+\b"),
            "dotted code identifier",
        ),
        (known_pattern, "helper/module name from the code base"),
    ]
    error_patterns = [re.compile(pattern) for pattern in _ERROR_STRING_PATTERNS]

    if tex:
        visible = _authored_visible_tex(tex).replace("\\_", "_")
        invisible = _invisible_spans(visible)
        software = _software_paragraph_spans(visible)
        seen: set[str] = set()
        for pattern, label in tokens:
            for match in pattern.finditer(visible):
                start, end = match.start(), match.end()
                if not _is_visible(invisible, start, end):
                    continue
                if any(left <= start < right for left, right in software):
                    continue
                token = match.group(0)
                if token in seen:
                    continue
                seen.add(token)
                _add(
                    findings,
                    "code_identifier_in_prose",
                    label
                    + " "
                    + repr(token)
                    + " in reader-visible prose; name the quantity in words",
                    where=f"paper.tex L{visible.count(chr(10), 0, start) + 1}",
                    snippet=_snippet(visible[max(0, start - 120): end + 140]),
                )
        for pattern in error_patterns:
            for match in pattern.finditer(visible):
                if not _generic_error_string_is_runtime(visible, match):
                    continue
                start, end = match.start(), match.end()
                if not _is_visible(invisible, start, end):
                    continue
                _add(
                    findings,
                    "code_identifier_in_prose",
                    "R/Python error string printed in prose: "
                    + repr(_snippet(match.group(0), 120)),
                    where=f"paper.tex L{visible.count(chr(10), 0, start) + 1}",
                    snippet=_snippet(visible[max(0, start - 120): end + 140]),
                )
        for pattern in _SOFTWARE_RUNTIME_PATTERNS:
            for match in re.finditer(pattern, visible, re.IGNORECASE):
                start, end = match.start(), match.end()
                if not _is_visible(invisible, start, end):
                    continue
                _add(
                    findings,
                    "code_identifier_in_prose",
                    "software-runtime talk printed in prose: "
                    + repr(_snippet(match.group(0), 120)),
                    where=f"paper.tex L{visible.count(chr(10), 0, start) + 1}",
                    snippet=_snippet(visible[max(0, start - 120): end + 140]),
                )
        return findings

    for page_number, page_text in enumerate(pages, start=1):
        text = re.sub(r"\s+", " ", clean_page_text(page_text))
        seen: set[str] = set()
        for pattern, label in tokens:
            for match in pattern.finditer(text):
                token = match.group(0)
                if token in seen:
                    continue
                if _SOFTWARE_SENTENCE_RE.search(
                    re.sub(r"\s+", " ", page_text or "")
                ):
                    continue
                seen.add(token)
                _add(
                    findings,
                    "code_identifier_in_prose",
                    label
                    + " "
                    + repr(token)
                    + " in reader-visible prose",
                    where=_page_where(page_number),
                    snippet=_snippet(text[max(0, match.start() - 120): match.end() + 140]),
                )
        for pattern in error_patterns:
            for match in pattern.finditer(text):
                if not _generic_error_string_is_runtime(text, match):
                    continue
                _add(
                    findings,
                    "code_identifier_in_prose",
                    "R/Python error string printed in prose: "
                    + repr(_snippet(match.group(0), 120)),
                    where=_page_where(page_number),
                    snippet=_snippet(text[max(0, match.start() - 120): match.end() + 140]),
                )
    return findings


#: Author-year plain-text citation: "Chen (2007)", "Meredith and Lance (2000)".
_PLAIN_CITATION_RE = re.compile(
    r"\b(?P<author>[A-Z][A-Za-z'’-]+)"
    r"(?:\s+(?:et al\.|and|&)\s+(?P<second>[A-Z][A-Za-z'’-]+))?"
    r"\s*\((?P<year>(?:19|20)\d{2})\)"
)
#: Any real citation command, used to tell a plain-text citation from a
#: citation inside the system.
_CITE_COMMAND_RE = re.compile(
    r"\\(?:[A-Za-z]*cite[A-Za-z]*|Citep?|Textcite)\*?(?:\[[^\]]*\])*\{[^{}]*\}"
)
_BIB_ENTRY_RE = re.compile(r"@\w+\s*\{\s*([^,\s]+)\s*,", re.DOTALL)
_BIB_FIELD_RE = re.compile(
    r"\b(author|year|date|title)\s*=\s*[{\"](.*?)[}\"]\s*(?=[,}])",
    re.DOTALL | re.IGNORECASE,
)


def _bib_author_year_index(bib: Optional[str]) -> dict[str, set[int]]:
    """surname(lower) -> set of years, from the bibliography source."""
    index: dict[str, set[int]] = {}
    text = bib or ""
    starts = [match.start() for match in _BIB_ENTRY_RE.finditer(text)]
    for position, start in enumerate(starts):
        end = starts[position + 1] if position + 1 < len(starts) else len(text)
        entry = text[start:end]
        fields: dict[str, str] = {}
        for field_match in _BIB_FIELD_RE.finditer(entry):
            fields[field_match.group(1).lower()] = field_match.group(2)
        years: set[int] = set()
        for value in (fields.get("year", ""), fields.get("date", "")):
            year_match = re.search(r"((?:19|20)\d{2})", value or "")
            if year_match:
                years.add(int(year_match.group(1)))
        if not years:
            continue
        author_text = fields.get("author") or ""
        for name in re.split(r"\s+and\s+", author_text):
            name = name.strip()
            if not name:
                continue
            surname = name.split(",")[0].strip() if "," in name else name.split()[-1]
            surname = re.sub(r"[{}]", "", surname).strip()
            if surname:
                index.setdefault(surname.lower(), set()).update(years)
    return index


def check_citation_outside_bibliography(
    tex: Optional[str],
    pages: list[str],
    bib: Optional[str],
    out_dir: Optional[Path] = None,
) -> list[Finding]:
    """§1 fact: an author-year citation with no bibliography entry (§2.6).

    INV printed "the Chen (2007) criteria" with no Chen (2007) in its
    references.  The same surface form with an existing entry is a style
    defect (MS_PLAIN_TEXT_CITATION, advisory): §2.6 says a plain-text citation
    becomes a citation key or is rewritten.
    """
    findings: list[Finding] = []
    index = _bib_author_year_index(bib)
    if bib is None and out_dir is not None:
        path = _bib_path(out_dir)
        index = _bib_author_year_index(
            _read_text(path) if path is not None else None
        )

    def scan(text: str, where: str) -> None:
        for match in _PLAIN_CITATION_RE.finditer(text):
            author = match.group("author")
            year = int(match.group("year"))
            if author in {
                "Figure",
                "Table",
                "Appendix",
                "Section",
                "Model",
                "Panel",
                "Note",
                "Equation",
                "Chapter",
            }:
                continue
            years = index.get(author.lower())
            if years and year in years:
                _add(
                    findings,
                    "MS_PLAIN_TEXT_CITATION",
                    "plain-text citation "
                    + repr(_snippet(match.group(0), 80))
                    + " should be a citation key (§2.6)",
                    where=where,
                    snippet=_snippet(
                        text[max(0, match.start() - 100): match.end() + 100]
                    ),
                )
                continue
            _add(
                findings,
                "citation_outside_bibliography",
                "author-year citation "
                + repr(_snippet(match.group(0), 80))
                + " has no bibliography entry",
                where=where,
                snippet=_snippet(
                    text[max(0, match.start() - 120): match.end() + 140]
                ),
            )

    if tex:
        # Real citations are commands whose arguments the invisible-span mask
        # hides; the mask being non-empty is not a precondition for scanning.
        visible = _authored_visible_tex(tex)
        scan(visible, "paper.tex")
        # G8.2: a named method discussed with no citation at all.  Narrow on
        # purpose (E-value is the owner's example and its source is fixed), so
        # the finding is attributable rather than a generic citation heuristic.
        for paragraph in re.split(r"\n\s*\n", visible):
            if not re.search(r"\bE[- ]?value\b", paragraph, re.IGNORECASE):
                continue
            if _CITE_COMMAND_RE.search(paragraph):
                continue
            # Phase 1f H12: this rule is ADVISORY. All six Phase 1e production
            # hits of citation_outside_bibliography were this rule firing on
            # methods prose that makes no author-year citation at all, so it
            # was writing a fail-closed fact's scope without approval. The
            # approved fix is the automatic VanderWeele & Ding (2017) citation
            # from the verified seeds; until that runs, an uncited E-value is a
            # warning for the methods track, not a release fact.
            _add(
                findings,
                "MS_EVALUE_UNCITED",
                "the E-value is discussed with no citation; the method source "
                "(VanderWeele & Ding, 2017) should be cited automatically",
                where="paper.tex",
                snippet=_snippet(paragraph, 200),
            )
    else:
        for page_number, page_text in enumerate(pages, start=1):
            scan(clean_page_text(page_text), _page_where(page_number))
    return findings


#: The required sidecar fields for figure_metadata_missing (§1 approval).
_REQUIRED_SIDECAR_FIELDS: tuple[str, ...] = ("model", "estimand", "n")
_REQUIRED_SIDECAR_GROUPS: tuple[tuple[str, ...], ...] = (
    ("sample", "partition", "sample_id", "partition_id", "data"),
    ("values", "points", "data_points", "plotted_values", "series"),
)


def check_figure_metadata(tex: Optional[str], out_dir: Optional[Path]) -> list[Finding]:
    """§1 fact: a figure whose sidecar records no metadata (G15).

    Every released 1d figure sidecar has recorded=false with null model,
    estimand, binning and values, so figure_caption_mismatch could not fire.
    The owner approved a separate fail-closed fact: a figure whose sidecar
    does not record the model, the estimand, the sample/partition, n and the
    plotted values blocks release.
    """
    if out_dir is None:
        return []
    findings: list[Finding] = []
    figures = collect_figures(tex or "")
    placeholders = [
        match.group(1) for match in re.finditer(r"\[\[FIGURE:([^\]]+)\]\]", tex or "")
    ]
    sidecars = load_sidecars(out_dir)
    entries: list[tuple[str, Optional[dict[str, Any]], str]] = []
    for figure in figures:
        graphic = Path(figure["graphic"]).name if figure["graphic"] else ""
        label = graphic or ("Figure " + str(figure["number"]))
        sidecar = None
        for candidate in sidecars:
            data = candidate["data"]
            if graphic and any(
                isinstance(data.get(key), str)
                and Path(str(data[key])).name == graphic
                for key in ("file", "figure", "path", "image", "graphic", "filename")
            ):
                sidecar = candidate
                break
        entries.append((label, sidecar, "Figure " + str(figure["number"])))
    for identifier in placeholders:
        sidecar = None
        for candidate in sidecars:
            data = candidate["data"]
            if str(data.get("id") or "") == identifier or candidate["path"].stem in (
                "fig_" + identifier,
                "figure_" + identifier,
                identifier,
            ):
                sidecar = candidate
                break
        entries.append((identifier, sidecar, "Figure " + identifier))
    for label, sidecar, printed in entries:
        if sidecar is None:
            _add(
                findings,
                "figure_metadata_missing",
                "figure "
                + repr(label)
                + " has no sidecar recording model, estimand, "
                "sample/partition, n and plotted values",
                where=printed,
            )
            continue
        data = sidecar["data"]
        missing: list[str] = []
        for field_name in _REQUIRED_SIDECAR_FIELDS:
            if data.get(field_name) in (None, "", [], {}):
                missing.append(field_name)
        for group in _REQUIRED_SIDECAR_GROUPS:
            if not any(data.get(key) not in (None, "", [], {}) for key in group):
                missing.append(group[0])
        if data.get("recorded") is False:
            missing.append("recorded=false")
        if missing:
            _add(
                findings,
                "figure_metadata_missing",
                "figure "
                + repr(label)
                + " sidecar does not record: "
                + ", ".join(sorted(set(missing))),
                where=str(sidecar["path"].name),
                snippet=_snippet(
                    json.dumps(
                        {
                            key: data.get(key)
                            for key in ("id", "model", "estimand", "recorded")
                        },
                        default=str,
                    )
                ),
            )
    return findings


#: Abstract word-count range (§2.3).
ABSTRACT_MIN_WORDS = 150
ABSTRACT_MAX_WORDS = 250
#: Batch 66 (O3(c)): a generated run's Writer is asked for 115-135 words
#: (src/dataset_texts.py, Batch 65 Commit 3) under the AERA Open cap of 150
#: (journal_format abstract_words_max), so its contract is 115-150.
GENERATED_ABSTRACT_MIN_WORDS = 115
GENERATED_ABSTRACT_MAX_WORDS = 150

#: Bounded interval markers in a numbers key: the primary-result sentence must
#: carry the interval, so at least one \val key must name one of these.
_INTERVAL_KEY_MARKERS: tuple[str, ...] = (
    "ci",
    "interval",
    "conf_int",
    "lower",
    "upper",
    "bound",
)
#: Bounded estimate-key markers (the estimate the abstract must state).  A
#: marker matches a whole key segment, never a substring: "category_counts"
#: is not an "ate".
_ESTIMATE_KEY_MARKERS: tuple[str, ...] = (
    "estimate",
    "ate",
    "att",
    "atc",
    "coef",
    "beta",
    "policy_value",
    "value_gain",
    "gain",
    "auc",
    "accuracy",
    "f1",
    "loading",
    "correlation",
    "effect",
    "mean_difference",
    "difference",
)
#: A psychometric or invariance abstract states a fit index or an invariance
#: level instead of a scalar estimate; those results are valid primary
#: results and the interval is not required (fit indices carry no CI in the
#: APA abstract convention).
_FIT_KEY_MARKERS: tuple[str, ...] = (
    "cfi",
    "tli",
    "rmsea",
    "srmr",
    "chi2",
    "chisq",
    "df",
    "invariance",
    "level",
    "configural",
    "metric",
    "scalar",
)


def _segment_markers(key: str, markers: Iterable[str]) -> list[str]:
    """Markers that match a whole segment of the dotted key."""
    segments = re.split(r"[._-]", key.lower())
    return [marker for marker in markers if marker in segments]


def _abstract_span(tex: str) -> Optional[tuple[int, int]]:
    """(start, end) of the abstract body, env form or \abstract{...} command.

    The APA journal template uses the command form, and its balanced-brace
    argument contains \val{...} calls: a non-greedy regex ends the abstract at
    the first inner closing brace, so the brace walk is the only correct read.
    """
    environment = re.search(
        r"\\begin\{abstract\}(.*?)\\end\{abstract\}", tex or "", re.DOTALL
    )
    if environment is not None:
        return environment.start(1), environment.end(1)
    command = re.search(r"\\abstract\s*\{", tex or "")
    if command is None:
        return None
    index = command.end() - 1
    depth = 0
    position = index
    while position < len(tex):
        character = tex[position]
        if character == "\\":
            position += 2
            continue
        if character == "{":
            depth += 1
        elif character == "}":
            depth -= 1
            if depth == 0:
                return index + 1, position
        position += 1
    return None


def _abstract_text(tex: str) -> Optional[str]:
    span = _abstract_span(tex)
    if span is None:
        return None
    return tex[span[0]: span[1]]


def _abstract_val_keys(abstract_tex: str) -> list[str]:
    return [
        match.group(1).strip()
        for match in re.finditer(r"\\val\s*\{([^{}]*)\}", abstract_tex)
    ]


def _primary_result_keys(abstract_tex: str) -> tuple[list[str], list[str]]:
    """(primary keys, interval keys) referenced by the abstract's \\val uses.

    A primary key is an estimate or, for a psychometric/invariance paper, a
    fit index or the invariance level.  Interval keys are separate; the
    contract requires the interval only when the primary result is an
    estimate (fit indices are reported without a CI in the abstract
    convention).
    """
    estimate: list[str] = []
    interval: list[str] = []
    for key in _abstract_val_keys(abstract_tex):
        leaf = key.lower()
        if _segment_markers(leaf, _INTERVAL_KEY_MARKERS):
            interval.append(key)
        elif _segment_markers(leaf, _ESTIMATE_KEY_MARKERS) or _segment_markers(
            leaf, _FIT_KEY_MARKERS
        ):
            estimate.append(key)
    return estimate, interval


def check_abstract_contract(
    tex: Optional[str], spec: Optional[dict[str, Any]] = None
) -> list[Finding]:
    """§2.3 abstract contract; §1 fact abstract_missing_primary_result.

    Required by §2.3: 150-250 words, ordered question -> data and sample n ->
    design and estimator -> primary estimate with its interval -> main
    secondary -> scope.  Only the primary-result requirement is fail-closed
    (§1 approval): a released ITR abstract said "We report this null as the
    contribution" and stated no data, method, estimate or interval.

    The remaining contract items are recorded as advisory findings so the
    Writer/rewrite pass can act on them; they do not block on their own.
    """
    findings: list[Finding] = []
    if not tex:
        return findings
    abstract_tex = _abstract_text(tex)
    if abstract_tex is None:
        _add(
            findings,
            "abstract_missing_primary_result",
            "no abstract environment found, so the primary estimate and "
            "interval cannot be stated",
            where="paper.tex",
        )
        return findings
    plain = strip_tex_commands(abstract_tex)
    words = len(re.findall(r"\b[\w'’.-]+\b", plain))
    from src import dataset_texts, registry_resolver

    min_words, max_words = ABSTRACT_MIN_WORDS, ABSTRACT_MAX_WORDS
    if registry_resolver.active() is not None or dataset_texts.is_generated(
        (spec or {}).get("dataset") if isinstance(spec, dict) else None
    ):
        min_words, max_words = GENERATED_ABSTRACT_MIN_WORDS, GENERATED_ABSTRACT_MAX_WORDS
    if words < min_words or words > max_words:
        _add(
            findings,
            "MS_ABSTRACT_CONTRACT",
            "abstract is "
            + str(words)
            + " words; the contract is "
            + str(min_words)
            + "-"
            + str(max_words),
            where="paper.tex abstract",
            snippet=_snippet(plain, 160),
        )
    # Phase 1g 7.2 I34: accepted markers derive from the TYPE of the spec's
    # declared primary key (reliability / information / loadings / fit /
    # effect-with-interval) and match on word stems; an interval is required
    # only for an effect, and only from the matched key's own parent.
    from src.abstract_fallback import abstract_primary_state

    state = abstract_primary_state(tex, spec)
    if not state["satisfied"]:
        missing = list(state.get("missing") or [])
        if not missing:
            missing = [
                "a primary result key of type "
                + "/".join(state.get("types") or ["effect"])
            ]
        _add(
            findings,
            "abstract_missing_primary_result",
            "the abstract does not state the primary result the spec declares "
            "(types "
            + "/".join(state.get("types") or [])
            + "; missing "
            + " or ".join(missing)
            + "); §2.3 requires the declared primary result, with its "
            "interval when the primary key is an effect",
            where="paper.tex abstract",
            snippet=_snippet(plain, 220),
        )
        return findings
    if not re.search(r"\b\d[\d,]{2,}\b", plain):
        _add(
            findings,
            "MS_ABSTRACT_CONTRACT",
            "the abstract states no sample size (n)",
            where="paper.tex abstract",
            snippet=_snippet(plain, 160),
        )
    if not re.search(
        r"(?i)\b(?:design|estimator|model|regression|matching|weighting|"
        r"difference-in-differences|instrument|cfa|sem|tree|forest|"
        r"classification|prediction)\b",
        plain,
    ):
        _add(
            findings,
            "MS_ABSTRACT_CONTRACT",
            "the abstract names no design or estimator",
            where="paper.tex abstract",
            snippet=_snippet(plain, 160),
        )
    manipulable = False
    if isinstance(spec, dict):
        task_type = str(spec.get("task_type") or "").lower()
        treatment = spec.get("treatment") or spec.get("intervention")
        manipulable = bool(
            spec.get("manipulable_treatment")
            or spec.get("treatment_manipulable")
            or (task_type.startswith("causal") and bool(treatment))
        )
    policy_words = re.findall(
        r"(?i)\b(?:interventions?|policy|policy-makers?|treatment effect|"
        r"program(?:me)?s?)\b",
        plain,
    )
    if policy_words and not manipulable:
        _add(
            findings,
            "MS_ABSTRACT_POLICY_LANGUAGE",
            "the abstract uses policy/intervention language ("
            + ", ".join(sorted({word.lower() for word in policy_words}))
            + ") but the spec declares no manipulable treatment",
            where="paper.tex abstract",
            snippet=_snippet(plain, 200),
        )
    return findings


#: PHASE1G_INSTRUCTIONS section 5.5: a group author must print as the
#: group's name. I28 fixture: rev2_DRP_r2 prints "(initiative et al., 2019)"
#: and the reference list entry "initiative, O. b. o. T. G. E. d. t., ...",
#: both produced by a malformed references.bib author field that began
#: "initiative, On behalf of Topic Group ...".
_GROUP_AUTHOR_ENTRY_RE = re.compile(r"(?i)^\s*(?:on\s+behalf\s+of|initiative)\b")
_GROUP_AUTHOR_CITE_RE = re.compile(
    r"\b(?:initiative|topic\s+group|on\s+behalf\s+of|stratos)\b[^;)]{0,80}?"
    r"(?:et\s+al\.,?\s*)?\(?(?:19|20)\d{2}",
    re.IGNORECASE,
)


def check_group_authors(
    tex: Optional[str], bib: Optional[str], pages: list[str]
) -> list[Finding]:
    """§5.5: a group author is printed as the group's name (I28).

    ADVISORY: it is recorded as a finding and named for the owner; promotion
    to fail-closed follows the section 1 measurement rule. Both surfaces are
    checked: the in-text parenthetical citation and the references.bib author
    field, which is where the malformed group name entered in rev2_DRP_r2.
    """
    findings: list[Finding] = []
    seen: set[str] = set()
    for page_number, page_text in enumerate(pages or [], start=1):
        text = re.sub(r"\s+", " ", _strip_author_note(page_text or ""))
        for match in _GROUP_AUTHOR_CITE_RE.finditer(text):
            snippet = _snippet(text[max(0, match.start() - 120): match.end() + 160])
            if snippet in seen:
                continue
            seen.add(snippet)
            _add(
                findings,
                "group_author_malformed",
                "a group author is printed as a person fragment: "
                + repr(_snippet(match.group(0), 120)),
                where=_page_where(page_number),
                snippet=snippet,
            )
    if bib:
        for match in re.finditer(
            r"@\w+\s*\{\s*([^,\s]+)\s*,(.*?)(?=\n@|\Z)", bib, re.DOTALL
        ):
            key, body = match.group(1), match.group(2)
            author = re.search(r"\bauthor\s*=\s*\{(.*?)\}", body, re.DOTALL)
            if author is None or not _GROUP_AUTHOR_ENTRY_RE.search(author.group(1)):
                continue
            _add(
                findings,
                "group_author_malformed",
                "references.bib entry "
                + repr(key)
                + " begins with a group/topic-group fragment instead of an "
                "author or group name",
                where="references.bib",
                snippet=_snippet(author.group(0), 200),
            )
    if tex:
        visible = _authored_visible_tex(tex)
        for match in _GROUP_AUTHOR_CITE_RE.finditer(visible):
            start = match.start()
            line = visible.count(chr(10), 0, start) + 1
            snippet = _snippet(
                visible[max(0, start - 120): match.end() + 160]
            )
            if snippet in seen:
                continue
            seen.add(snippet)
            _add(
                findings,
                "group_author_malformed",
                "a group author is printed as a person fragment: "
                + repr(_snippet(match.group(0), 120)),
                where=f"paper.tex L{line}",
                snippet=snippet,
            )
    return findings


def _run_check(
    name: str,
    callable_: Any,
    findings: list[Finding],
    errors: list[str],
) -> None:
    """Run one check; a crashed check is recorded, never silently dropped."""
    try:
        findings.extend(callable_())
    except Exception as exc:  # noqa: BLE001 - a crash must be visible
        errors.append(name + ": " + type(exc).__name__ + ": " + str(exc)[:300])


def run_manuscript_checks(
    output_dir: str,
    *,
    config: dict | None = None,
    tex: str | None = None,
) -> dict[str, Any]:
    """Run every deterministic prose/structure check on one run's output.

    Args:
        output_dir: a run directory (paper.tex, paper.pdf, results.json,
            data_report.json, tables/, references.bib, fig_*.json sidecars).
            Read-only; nothing is written.
        config: the pipeline config, for callers that have it.  The checks are
            deterministic and need no settings today; kept in the signature so
            finalize.py can pass the run config without a later break.
        tex: optional manuscript source override; when omitted paper.tex is
            read from output_dir.

    Returns:
        {
          "findings": [{"code","severity","message","where","snippet"}, ...],
          "counts": {"total","error","warning","by_code"},
          "ok": bool,                 # no error findings and no check crashed
          "fail_closed": {"placeholder_text": bool,
                          "figure_caption_mismatch": bool},
          "errors": [str],            # checks that crashed (release battery_error)
          "pdf_found": bool, "tex_path": str, "pages": int,
        }

    Fail-closed codes are the Phase 1d §1 facts (placeholder_text,
    figure_caption_mismatch) plus the Phase 1e §1 owner-approved facts
    (assistant_text, abstract_missing_primary_result,
    code_identifier_in_prose, citation_outside_bibliography,
    figure_metadata_missing).  running_head_invalid is recorded but stays
    advisory per the Lead ruling of 2026-11-02.  No code fires without an
    observed defect.
    """
    del config  # deterministic checks need no configuration today
    out_dir = Path(output_dir)
    findings: list[Finding] = []
    errors: list[str] = []

    tex_path = _first_tex(out_dir)
    tex_text = tex
    if tex_text is None and tex_path is not None:
        tex_text = _read_text(tex_path)
    pdf_path = out_dir / "paper.pdf"
    pdf_found = pdf_path.exists()
    pages: list[str] = []
    if pdf_found:
        try:
            pages = extract_pdf_pages(pdf_path)
        except Exception as exc:  # noqa: BLE001 - an unreadable PDF is recorded
            errors.append(
                "pdf extraction: " + type(exc).__name__ + ": " + str(exc)[:300]
            )
    figures = collect_figures(tex_text) if tex_text else []
    tables = collect_tables(out_dir, tex_text) if tex_text else []
    captions = [figure["caption"] for figure in figures] + [
        table["caption"] for table in tables
    ]
    reference_page = reference_start_page(pages)
    sentences = (
        sentences_from_pages(pages, captions, reference_page) if pages else []
    )
    results = _load_json(out_dir / "results.json")
    data_report = _load_json(out_dir / "data_report.json")
    bib_path = _bib_path(out_dir)
    bib = _read_text(bib_path) if bib_path is not None else None
    spec = _load_json(out_dir / "research_spec.json")

    _run_check(
        "jargon",
        lambda: check_jargon(tex_text, pages),
        findings,
        errors,
    )
    if tex_text is not None:
        _run_check(
            "variable_names",
            lambda: check_variable_names(tex_text, pages, out_dir),
            findings,
            errors,
        )
    _run_check(
        "placeholders",
        lambda: check_placeholders(tex_text, pages),
        findings,
        errors,
    )
    # Phase 1e §1 facts: reader-visible defects the 1d battery could not see.
    _run_check(
        "placeholders_extended",
        lambda: check_placeholders_extended(tex_text, pages),
        findings,
        errors,
    )
    _run_check(
        "assistant_text",
        lambda: check_assistant_text(tex_text, pages),
        findings,
        errors,
    )
    _run_check(
        "group_authors",
        lambda: check_group_authors(tex_text, bib, pages),
        findings,
        errors,
    )
    _run_check(
        "code_identifiers",
        lambda: check_code_identifiers(tex_text, pages),
        findings,
        errors,
    )
    _run_check(
        "citation_outside_bibliography",
        lambda: check_citation_outside_bibliography(tex_text, pages, bib, out_dir),
        findings,
        errors,
    )
    _run_check(
        "figure_metadata",
        lambda: check_figure_metadata(tex_text, out_dir),
        findings,
        errors,
    )
    _run_check(
        "abstract_contract",
        lambda: check_abstract_contract(tex_text, spec),
        findings,
        errors,
    )
    _run_check(
        "sentence_integrity",
        lambda: check_sentence_integrity(sentences, tex_text),
        findings,
        errors,
    )
    _run_check(
        "misattributed_claims",
        lambda: check_misattributed_claims(pages, out_dir),
        findings,
        errors,
    )
    if tex_text is not None:
        _run_check(
            "structure",
            lambda: check_structure(tex_text, bib),
            findings,
            errors,
        )
        _run_check(
            "best_model",
            lambda: check_best_model(tex_text, sentences, results),
            findings,
            errors,
        )
        _run_check(
            "table_columns",
            lambda: check_table_columns(tex_text, sentences, out_dir),
            findings,
            errors,
        )
        _run_check(
            "table_format",
            lambda: check_table_format(tex_text, out_dir),
            findings,
            errors,
        )
        _run_check(
            "figures",
            lambda: check_figures(tex_text, sentences, out_dir, results),
            findings,
            errors,
        )
    _run_check(
        "bibliography_format",
        lambda: check_bibliography_format(pages),
        findings,
        errors,
    )
    _run_check(
        "reference_canon",
        lambda: check_reference_canon(bib, spec),
        findings,
        errors,
    )
    _run_check(
        "national_representative_claim",
        lambda: check_national_representative_claim(tex_text, results),
        findings,
        errors,
    )
    _run_check(
        "subgroup_claims",
        lambda: check_subgroup_claims(sentences),
        findings,
        errors,
    )
    _run_check(
        "internal_numbers",
        lambda: check_internal_numbers(sentences, results, data_report),
        findings,
        errors,
    )

    severity_rank = {ERROR: 0, WARNING: 1}
    findings.sort(
        key=lambda finding: (
            severity_rank.get(finding.severity, 2),
            finding.code,
            finding.where,
            finding.message,
        )
    )
    counts: dict[str, Any] = {
        "total": len(findings),
        "error": sum(1 for finding in findings if finding.severity == ERROR),
        "warning": sum(1 for finding in findings if finding.severity == WARNING),
        "by_code": {},
    }
    for finding in findings:
        counts["by_code"][finding.code] = counts["by_code"].get(finding.code, 0) + 1

    fail_closed = {
        code: any(
            finding.code == code and finding.severity == ERROR
            for finding in findings
        )
        for code in FAIL_CLOSED_CODES
    }
    # G7: the running head check exists and is measured; it stays ADVISORY
    # (Lead ruling 2026-11-02: the owner's §1 approved list is explicit and a
    # new blocking fact needs approval).  The flag is recorded so the
    # mutation harness can report detection, and release.py keeps the signal
    # advisory unless the owner promotes it.
    fail_closed["running_head_invalid"] = any(
        finding.code == "MS_RUNNING_HEAD" and finding.severity == ERROR
        for finding in findings
    )
    return {
        "findings": [finding.to_dict() for finding in findings],
        "counts": counts,
        "ok": not counts["error"] and not errors,
        "fail_closed": fail_closed,
        "errors": errors,
        "pdf_found": pdf_found,
        "tex_path": str(tex_path) if tex_path is not None else "",
        "pages": len(pages),
        "sentences": len(sentences),
    }


def main(argv: Optional[list[str]] = None) -> int:
    """CLI: run the checks on a run directory and print the JSON report."""
    import argparse
    import sys

    parser = argparse.ArgumentParser(description="Phase 1d manuscript prose checks")
    parser.add_argument("output_dir", help="run output directory")
    parser.add_argument("--tex", default=None, help="manuscript .tex override")
    parser.add_argument(
        "--json", action="store_true", help="print the full report as JSON"
    )
    args = parser.parse_args(argv)
    report = run_manuscript_checks(args.output_dir, tex=args.tex)
    if args.json:
        print(json.dumps(report, indent=2))
        return 0 if report["ok"] else 1
    print(
        "manuscript checks: "
        + str(report["counts"]["error"])
        + " error(s), "
        + str(report["counts"]["warning"])
        + " warning(s); ok="
        + str(report["ok"])
    )
    for finding in report["findings"]:
        print(
            "  ["
            + finding["severity"]
            + "] "
            + finding["code"]
            + " ("
            + finding["where"]
            + "): "
            + finding["message"][:160]
        )
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    import sys

    sys.exit(main())
