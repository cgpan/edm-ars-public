"""Phase 1e section 4.3/4.4: the prose style pass.

Runs after the Writer and the post-write consistency review, and before the
check battery. It repairs the prose paragraph by paragraph under the section
2.4 rewrite contract (src/rewrite_contract.py, gate track), then applies the
global edit that states each limitation once. Every accepted change is logged
in style_pass.json; every rewrite attempt is logged in rewrites.json by the
contract itself.

What the pass does
------------------
1. Global edit (section 4.4), deterministic, no model:
   - sentences that recur 3+ times at token Jaccard >= .8, and limitation
     sentences that state the same caveat in more than two sections, are
     counted and logged. Until Phase 1j batch 28 they were dropped from where
     they stood; the drops left paragraphs with holes, so the edit now takes
     no sentence and no paragraph out of the paper;
   - more than one Limitations (or Future Directions) section is consolidated
     to one by removing the extra headings (their content stays in place).
   Every finding is logged to rewrites.json with a kind that begins
   "global_edit".
2. Paragraph repair (section 4.3), DeepSeek at temperature 0:
   - paragraphs of at least min_words words are scored with the deterministic
     detector (src/prose_style.py) over the EDM-ARS tic and humanizer patterns;
   - up to max_paragraphs paragraphs with a positive score are rewritten, in
     descending score order;
   - a rewrite is accepted only if the rewrite contract accepts it AND the
     paragraph's deterministic style score drops. Otherwise the original stays.
3. Whole-paper guard: the edited source must keep balanced braces and
   begin/end environments and stay within 80-120 percent of the original body
   word count; otherwise the pass rolls back and says so.

Style is not fail-closed: this module never raises into finalize. It returns a
JSON-ready record, and returns with ran=False and a reason when it cannot run
(disabled, no paper.tex, rewrite contract unavailable, no model).

Public API::

    run_style_pass(ctx, config, log) -> dict

ctx is the orchestrator context (uses ctx.output_dir); config is the pipeline
config dict; log is the finalize log callable. Tests inject llm_call/judge_call
to stay offline.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any

from src import prose_style
from src.prose_style import (
    LIMITATION_JACCARD,
    composite_style_score,
    count_words,
    is_limitation_sentence,
    limitation_theme_groups,
    load_calibration,
    paper_profile,
    repeated_sentence_groups,
    split_sentences,
    strip_tex_fragment,
)

SCHEMA_VERSION = "1.0"


class StylePassConfigurationError(RuntimeError):
    """A configured detector artifact is missing or invalid.

    Phase 1h section 5.3 (J15): a configured path that does not exist stops the
    run. The production preflight stops before the first LLM call; this class is
    deliberately re-raised by run_style_pass instead of being recorded as a
    non-fatal style failure, so a bypassed start-up check cannot silently ship a
    paper with no detector calibration.
    """


DEFAULT_MAX_PARAGRAPHS = 40
DEFAULT_MAX_TOKENS = 1200
DEFAULT_MIN_WORDS = 25
DEFAULT_MAX_ATTEMPTS = 2
DEFAULT_JUDGE_MAX_TOKENS = 600
DEFAULT_MIN_SCORE = 1
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
#: Phase 1h section 5.3 (J15): the style pass requires its FROZEN detector
#: calibration. The 1g config named runs/phase1g_prose_style_calibration.json,
#: which never existed, and the pass silently continued with composite scores
#: null on every cell. The default is the phase1g frozen detector artifact;
#: config.yaml sets the same path explicitly and a missing file stops the run.
DEFAULT_CALIBRATION_PATH = os.path.join("runs", "phase1g_detector_calibration.json")
DEFAULT_DETECTOR_FREEZE_PATH = os.path.join("runs", "phase1g_detector_freeze.json")

#: Patterns the style pass removes from a paragraph. This is the EDM-ARS tic
#: list of PHASE1E_INSTRUCTIONS section 4.2 plus the humanizer patterns that the
#: anchor calibration shows separate machine drafts from human papers
#: (single-pattern AUC > .5 in runs/phase1e_prose_style_calibration.json).
#: Patterns humans use MORE than the released machine papers (dashes, forced
#: triads, "associated with") are deliberately absent: a rewrite would move the
#: paper away from the human reference.
TARGET_PATTERNS: tuple[str, ...] = (
    "t_license_claims",
    # Phase 1h section 5.3 (J16): score the merged contrast family, not its
    # members. t_rather_than and t_rather_than_excess are diagnostics now.
    "t_contrast_family",
    "t_not_x_it_is_y",
    "t_paper_self_reference",
    "t_well_estimated_unbounded",
    "t_what_x_rules_out",
    "t_plainly_honest",
    "t_informative_rather_than_empty",
    "t_staged_opener",
    "t_short_dramatic_sentence",
    "h02_one_line_closers",
    "h25_document_about_itself",
    "h01_not_x_but_y",
    "h03_sayings",
    "h04_staged_runup",
    "h05_arguing_no_one",
    "h07_repeated_openings",
    "h13_inflated_significance",
    "h15_ing_riders",
    "h18_copula_avoidance",
    "h22_chatbot_residue",
    "h23_knowledge_limit",
)

_PROTECTED_ENVS: tuple[str, ...] = (
    "figure",
    "figure*",
    "table",
    "table*",
    "longtable",
    "tabular",
    "tabular*",
    "equation",
    "equation*",
    "align",
    "align*",
    "eqnarray",
    "eqnarray*",
    "displaymath",
    "math",
    "verbatim",
    "lstlisting",
    "algorithm",
    "algorithmic",
    "tikzpicture",
)
_PROTECTED_BEGIN_RE = re.compile(
    r"\\begin\{(" + "|".join(re.escape(env) for env in _PROTECTED_ENVS) + r")\}"
)
_HEADING_RE = re.compile(
    r"\s*\\(section|subsection|subsubsection|paragraph)\*?\s*(?:\[[^\]]*\])?\s*\{"
)
_COMMAND_ONLY_PREFIXES = (
    "\\FloatBarrier",
    "\\input",
    "\\maketitle",
    "\\label",
    "\\vspace",
    "\\hspace",
    "\\newpage",
    "\\clearpage",
    "\\bibliography",
    "\\printbibliography",
    "\\centering",
    "\\begin{",
    "\\end{",
    "\\noindent\\",
    "\\item",
    "\\appendix",
    "\\setlength",
    "\\thispagestyle",
    "\\pagestyle",
)
_REWRITE_PROMPT = """You are editing one paragraph of a finished empirical research paper. Rewrite it so it reads like a careful researcher wrote it, without changing what it says.

Hard rules:
- Return ONLY the rewritten paragraph. No preface, no explanation, no quotation marks, no code fence.
- Keep every placeholder token exactly as it appears: an integer between the two bracket characters, e.g. \u27e60\u27e7 or \u27e612\u27e7. The digits inside are an index and never a value. Copy each token once, unchanged, and never add, drop, retype or "fix" one. These tokens stand for locked numbers, citations, references, math and spelled-out numbers that you must not recreate.
- Do not type any number. Numbers appear only inside placeholders.
- Keep every claim, its direction and its strength, and every citation. Do not add, drop or strengthen a claim.
- Do not make hedging weaker or causal language stronger.
- The rewrite must be no longer than the original paragraph: 60-100 percent of its words, never more. Removing a construction must not add new words.
- Keep every mathematical expression, display equation and its delimiters exactly as they are; never rewrite inside math mode or leave a delimiter unbalanced.
- Remove the patterns listed under "Patterns to remove". State each point once, directly. Vary sentence length. Do not add a new aside, example or conclusion.
- Do not trade one contrastive construction for another; the swap is rejected.

Patterns to remove (from the deterministic style detector):
{issues}

Paragraph to rewrite:
{paragraph}
"""
_JUDGE_INSTRUCTIONS = (
    "You compare two versions of one paragraph of an academic manuscript. "
    "The rewrite must not change meaning. Return ONLY valid JSON with keys "
    '"claims_added", "claims_dropped", "claims_strengthened" (lists of short '
    "strings). Placeholders such as \u27e60\u27e7 or \u27e612\u27e7 stand for locked numbers or "
    "citations that are identical in both versions; never report them as "
    "changed. Return empty lists when the meaning is unchanged."
)
_FENCE = chr(96) * 3


# ---------------------------------------------------------------------------
# LaTeX document model
# ---------------------------------------------------------------------------


@dataclass
class TexElement:
    """One contiguous piece of the source: preamble, raw gap, heading, paragraph."""

    kind: str
    text: str
    level: str = ""
    heading: str = ""
    section: str = ""
    nearest_heading: str = ""
    original_index: int = 0
    changed: bool = False

    @property
    def is_paragraph(self) -> bool:
        return self.kind == "paragraph"

    @property
    def is_heading(self) -> bool:
        return self.kind == "heading"


@dataclass
class TexDocument:
    """The source split into elements that concatenate back to the original."""

    elements: list[TexElement] = field(default_factory=list)

    def serialise(self) -> str:
        return "".join(element.text for element in self.elements)

    def paragraphs(self) -> list[TexElement]:
        return [element for element in self.elements if element.is_paragraph]

    def headings(self) -> list[TexElement]:
        return [element for element in self.elements if element.is_heading]


def _brace_end(text: str, open_index: int) -> int:
    """Index just past the matching close brace of the brace at open_index."""
    depth = 0
    index = open_index
    while index < len(text):
        character = text[index]
        if character == "\\":
            index += 2
            continue
        if character == "{":
            depth += 1
        elif character == "}":
            depth -= 1
            if depth == 0:
                return index + 1
        index += 1
    return len(text)


def _normalise_paragraph(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").replace("\u00ad", "")).strip()


def _protected_spans(tex: str, start: int, end: int) -> dict[int, int]:
    """Map begin-offset -> end-offset for floats, tables, math and verbatim."""
    spans: dict[int, int] = {}
    position = start
    while position < end:
        match = _PROTECTED_BEGIN_RE.search(tex, position, end)
        if not match:
            break
        env = match.group(1)
        closing = re.compile(r"\\end\{" + re.escape(env) + r"\}")
        close_match = closing.search(tex, match.end(), end)
        if not close_match:
            break
        spans[match.start()] = close_match.end()
        position = close_match.end()
    return spans


def _heading_at(tex: str, position: int) -> tuple[int, str, str] | None:
    """Parse a heading command at this position; return (end, level, title)."""
    match = _HEADING_RE.match(tex, position)
    if not match:
        return None
    brace = tex.find("{", match.end() - 1)
    if brace < 0:
        return None
    end = _brace_end(tex, brace)
    title = re.sub(r"\s+", " ", strip_tex_fragment(tex[brace + 1 : end - 1])).strip()
    return end, match.group(1), title


def _is_command_only(line: str) -> bool:
    stripped = line.strip()
    if not stripped:
        return False
    return any(stripped.startswith(prefix) for prefix in _COMMAND_ONLY_PREFIXES)


def split_tex_document(tex: str) -> TexDocument:
    """Split a LaTeX source into contiguous elements covering every character.

    Preamble and postamble stay raw; floats, tables, math and verbatim
    environments stay raw; headings are their own elements; body text is grouped
    into paragraphs on blank lines. The concatenation of the elements is exactly
    the input string.
    """
    document_start = tex.find("\\begin{document}")
    body_start = document_start + len("\\begin{document}") if document_start >= 0 else 0
    body_end = len(tex)
    for marker in ("\\printbibliography", "\\bibliography{", "\\end{document}"):
        index = tex.find(marker, body_start)
        if index >= 0:
            body_end = index
            break

    spans = _protected_spans(tex, body_start, body_end)

    elements: list[TexElement] = []
    if body_start > 0:
        elements.append(TexElement(kind="preamble", text=tex[:body_start]))

    position = body_start
    while position < body_end:
        if position in spans:
            end = spans[position]
            elements.append(TexElement(kind="protected", text=tex[position:end]))
            position = end
            continue
        line_end = tex.find("\n", position, body_end)
        if line_end < 0:
            line_end = body_end
        line = tex[position:line_end]
        stripped = line.strip()
        if not stripped:
            elements.append(
                TexElement(kind="raw", text=tex[position : min(line_end + 1, body_end)])
            )
            position = min(line_end + 1, body_end)
            continue
        heading = _heading_at(tex, position)
        if heading is not None:
            end, level, title = heading
            elements.append(
                TexElement(kind="heading", text=tex[position:end], level=level, heading=title)
            )
            position = end
            continue
        if _is_command_only(line):
            elements.append(
                TexElement(kind="raw", text=tex[position : min(line_end + 1, body_end)])
            )
            position = min(line_end + 1, body_end)
            continue
        start = position
        last_content_end = line_end
        position = line_end
        while position < body_end:
            next_start = (
                position + 1
                if position < body_end and tex[position] == "\n"
                else position
            )
            if next_start >= body_end:
                break
            if next_start in spans:
                break
            next_line_end = tex.find("\n", next_start, body_end)
            if next_line_end < 0:
                next_line_end = body_end
            next_line = tex[next_start:next_line_end]
            if not next_line.strip():
                break
            if _heading_at(tex, next_start) is not None:
                break
            if _is_command_only(next_line):
                break
            last_content_end = next_line_end
            position = next_line_end
        elements.append(TexElement(kind="paragraph", text=tex[start:last_content_end]))
        position = last_content_end
        if position < body_end and tex[position] == "\n":
            newline_end = position + 1
            elements.append(TexElement(kind="raw", text=tex[position:newline_end]))
            position = newline_end

    if body_end < len(tex):
        elements.append(TexElement(kind="postamble", text=tex[body_end:]))
    if not elements:
        elements.append(TexElement(kind="raw", text=tex))

    current_section = ""
    current_heading = ""
    for index, element in enumerate(elements):
        element.original_index = index
        if element.is_heading:
            if element.level == "section":
                current_section = element.heading
            current_heading = element.heading
        elif element.is_paragraph:
            element.section = current_section
            element.nearest_heading = current_heading
    return TexDocument(elements=elements)


# ---------------------------------------------------------------------------
# Sentence surgery inside a paragraph
# ---------------------------------------------------------------------------

_SENTENCE_MASK_PATTERNS = (
    re.compile(r"\\[A-Za-z]+\*?(?:\[[^\]]*\])?\{"),
    re.compile(r"\\[A-Za-z]+"),
    re.compile(r"\$[^$]*\$"),
    re.compile(r"\\\(.*?\\\)"),
    re.compile(r"\\\[.*?\\\]"),
    re.compile(r"https?://\S+"),
)


def _mask_tex_for_sentences(normalised: str) -> tuple[str, list[int]]:
    """Mask commands/math/URLs with a period-free sentinel; keep an offset map."""
    masked: list[str] = []
    index_map: list[int] = []
    position = 0
    while position < len(normalised):
        chosen: re.Match[str] | None = None
        for pattern in _SENTENCE_MASK_PATTERNS:
            match = pattern.match(normalised, position)
            if match and (chosen is None or match.end() > chosen.end()):
                chosen = match
        if chosen is None:
            masked.append(normalised[position])
            index_map.append(position)
            position += 1
            continue
        end = chosen.end()
        if chosen.group(0).endswith("{"):
            end = _brace_end(normalised, chosen.end() - 1)
        masked.append("\u0001")
        index_map.append(chosen.start())
        position = end
    return "".join(masked), index_map


def sentence_spans(normalised_paragraph: str) -> list[tuple[int, int, str]]:
    """Return (start, end, text) sentence spans in a normalised paragraph."""
    if not normalised_paragraph:
        return []
    masked, index_map = _mask_tex_for_sentences(normalised_paragraph)
    sentences = split_sentences(masked)
    spans: list[tuple[int, int, str]] = []
    cursor = 0
    for sentence in sentences:
        found = masked.find(sentence, cursor)
        if found < 0:
            continue
        start = index_map[found]
        last = min(found + len(sentence) - 1, len(index_map) - 1)
        end = index_map[last] + 1
        spans.append((start, end, normalised_paragraph[start:end]))
        cursor = found + len(sentence)
    return spans


# ---------------------------------------------------------------------------
# Scoring and prompt helpers
# ---------------------------------------------------------------------------


def _pattern_counts(plain_paragraph: str) -> dict[str, int]:
    profile = paper_profile(plain_paragraph)
    return {
        pattern_id: int(profile["patterns"][pattern_id]["count"])
        for pattern_id in TARGET_PATTERNS
    }


def paragraph_style_score(plain_paragraph: str) -> tuple[int, dict[str, int]]:
    """Deterministic style score of one paragraph: number of target tics."""
    counts = _pattern_counts(plain_paragraph)
    return int(sum(counts.values())), counts


_PATTERN_LABELS: dict[str, str] = {
    spec.id: spec.label for spec in prose_style.PATTERN_SPECS
}


def _describe_counts(counts: dict[str, int]) -> str:
    parts = [
        _PATTERN_LABELS.get(pattern_id, pattern_id) + " x" + str(count)
        for pattern_id, count in sorted(counts.items())
        if count
    ]
    return "; ".join(parts)


def _clean_model_output(text: str) -> str:
    output = (text or "").strip()
    if output.startswith(_FENCE):
        output = re.sub(r"^" + _FENCE + r"[A-Za-z]*\s*", "", output)
        output = re.sub(r"\s*" + _FENCE + r"$", "", output)
    output = output.strip().strip('"').strip()
    return re.sub(r"[ \t]+", " ", output)


def _resolve_model(config: dict) -> str | None:
    """Model id for the style pass and judge, from config.yaml (never hardcoded)."""
    block = ((config or {}).get("verification") or {}).get("style_pass") or {}
    if isinstance(block, dict) and block.get("model"):
        return str(block["model"])
    provider = str((config or {}).get("llm_provider") or "deepseek")
    provider_block = (config or {}).get(provider) or {}
    models = provider_block.get("models") if isinstance(provider_block, dict) else None
    if isinstance(models, dict) and models.get("writer"):
        return str(models["writer"])
    models = (config or {}).get("models") or {}
    if isinstance(models, dict) and models.get("writer"):
        return str(models["writer"])
    return None


def _resolve_path(path_value: str) -> str:
    if os.path.isabs(path_value):
        return path_value
    return os.path.join(REPO_ROOT, path_value)


def style_pass_config(config: dict) -> dict[str, Any]:
    """verification.style_pass block with defaults."""
    block: Any = ((config or {}).get("verification") or {}).get("style_pass")
    if not isinstance(block, dict):
        block = {}
    def _int(name: str, default: int) -> int:
        value = block.get(name)
        return default if value is None else int(value)

    def _float(name: str, default: float) -> float:
        value = block.get(name)
        return default if value is None else float(value)

    return {
        "enabled": bool(block.get("enabled", True)),
        "calibration_path": str(
            block.get("calibration_path") or DEFAULT_CALIBRATION_PATH
        ),
        # Phase 1h section 5.3 (J15): config.yaml sets this to the frozen
        # detector record; when it is configured, the calibration must match
        # the record by hash. An empty value means "no freeze check" (tests and
        # non-production callers); production config always sets it.
        "detector_freeze_path": str(block.get("detector_freeze_path") or ""),
        "max_paragraphs": _int("max_paragraphs", DEFAULT_MAX_PARAGRAPHS),
        "max_tokens": _int("max_tokens", DEFAULT_MAX_TOKENS),
        "min_words": _int("min_words", DEFAULT_MIN_WORDS),
        "max_attempts": _int("max_attempts", DEFAULT_MAX_ATTEMPTS),
        "judge_max_tokens": _int("judge_max_tokens", DEFAULT_JUDGE_MAX_TOKENS),
        "min_score": _int("min_score", DEFAULT_MIN_SCORE),
        "min_word_ratio": _float("min_word_ratio", 0.8),
        # Phase 1i I31: a style-pass rewrite removes words; it never adds.
        "max_word_ratio": _float("max_word_ratio", 1.0),
        # Phase 1f section 5.4: targeted repair of the strong patterns that the
        # paragraph pass left above twice their anchor P90.
        "targeted_repair": bool(block.get("targeted_repair", True)),
        "targeted_repair_max_sentences": _int("targeted_repair_max_sentences", 25),
        "targeted_repair_rate_ratio": _float("targeted_repair_rate_ratio", 2.0),
    }


# ---------------------------------------------------------------------------
# Global edit (section 4.4)
# ---------------------------------------------------------------------------


def _sentence_records(document: TexDocument) -> list[dict[str, Any]]:
    """One record per sentence of every prose paragraph, in document order."""
    records: list[dict[str, Any]] = []
    for element in document.paragraphs():
        normalised = _normalise_paragraph(element.text)
        if not normalised:
            continue
        plain = strip_tex_fragment(normalised)
        if count_words(plain) < 3:
            continue
        for start, end, sentence in sentence_spans(normalised):
            plain_sentence = strip_tex_fragment(sentence).strip()
            if not plain_sentence:
                continue
            records.append(
                {
                    "element": element,
                    "element_index": element.original_index,
                    "start": start,
                    "end": end,
                    "sentence": sentence,
                    "plain": plain_sentence,
                    "section": element.section,
                }
            )
    return records


def _keep_sentence_occurrences(
    records: Sequence[dict[str, Any]],
    positions: Iterable[int],
    *,
    kind: str,
    reason: str,
    log: Callable[[str], None],
    rewrites_path: str,
) -> int:
    """Log each repeat the global edit found and leave it where it stands.

    Returns the number of sentences kept in place.

    Phase 1j batch 28. Until this batch the edit removed these sentences
    (_drop_sentence_occurrences): 92 in the 60 recorded 1j runs, leaving 83
    paragraphs with a hole on the text those runs handed to this step. What
    stayed could open on a word that pointed at the sentence removed ("Of the
    N students in the extract, ..." taken out, the paragraph then opening
    "The split was drawn before trimming, so ..."). A repeat that was a
    paragraph of its own was removed whole, and in three of the four recorded
    cases the paragraph after it then opened the subsection on such a word.

    So the edit removes no sentence and no paragraph. It counts what it
    found and logs each one in rewrites.json as not accepted, with the rule's
    reason and "kept in place". The style profile's two warnings (a sentence
    standing three times; a limitation stated in more than two sections)
    report the same repeats and are unchanged.
    """
    import src.rewrite_contract as contract

    kept = 0
    for position in sorted(set(positions)):
        record = records[position]
        element = record["element"]
        kept += 1
        try:
            contract.append_rewrite_log(
                rewrites_path,
                {
                    "kind": kind,
                    "where": "paragraph "
                    + str(element.original_index)
                    + " ("
                    + (element.section or "body")
                    + ")",
                    "attempt": 1,
                    "accepted": False,
                    "reasons": [
                        reason,
                        "kept in place: the edit takes no sentence and no "
                        "paragraph out of the paper",
                    ],
                    "original": record["sentence"],
                    "output": record["sentence"],
                },
            )
        except Exception as exc:  # noqa: BLE001 - logging never blocks the edit
            log("Style pass: could not write rewrite log entry: " + str(exc))
    if kept:
        log(
            "Style pass (global edit): found "
            + str(kept)
            + " sentences of kind "
            + kind
            + " and kept them in place"
        )
    return kept


def global_edit(
    document: TexDocument,
    *,
    log: Callable[[str], None],
    rewrites_path: str,
) -> dict[str, Any]:
    """Apply section 4.4 to the document in memory; return a record."""
    record: dict[str, Any] = {
        "n_duplicate_sentence_groups": 0,
        "n_duplicate_sentences_dropped": 0,
        "n_duplicate_sentences_kept_in_place": 0,
        "n_limitation_themes": 0,
        "n_limitation_mentions_dropped": 0,
        "n_limitation_mentions_kept_in_place": 0,
        "n_limitation_mentions_kept_with_extra_content": 0,
        "limitations_sections_before": 0,
        "limitations_sections_after": 0,
        "future_directions_sections_before": 0,
        "future_directions_sections_after": 0,
        "n_sections_merged": 0,
    }
    records = _sentence_records(document)
    if not records:
        return record

    groups = repeated_sentence_groups([record["plain"] for record in records])
    record["n_duplicate_sentence_groups"] = len(groups)
    drop_positions: list[int] = []
    for group in groups:
        for position in group[1:]:
            # A repeated caveat is a limitation before it is a repeated
            # sentence: the limitation rule (b) keeps it where it arises and
            # once in Limitations, which is the section 4.4 rule for caveats.
            if is_limitation_sentence(records[position]["plain"]):
                continue
            drop_positions.append(position)
    record["n_duplicate_sentences_kept_in_place"] = _keep_sentence_occurrences(
        records,
        drop_positions,
        kind="global_edit_duplicate_sentence",
        reason=(
            "global edit section 4.4: sentence recurs 3+ times at token "
            "Jaccard >= .8"
        ),
        log=log,
        rewrites_path=rewrites_path,
    )

    themes = limitation_theme_groups([record["plain"] for record in records])
    record["n_limitation_themes"] = len(themes)
    limitation_drops: list[int] = []
    for theme in themes:
        members = sorted(theme)
        sections = {records[position]["section"] for position in members}
        if len(sections) <= 2:
            continue
        keep: list[int] = [members[0]]
        for position in members[1:]:
            if "limitation" in records[position]["section"].lower():
                keep.append(position)
                break
        kept_tokens = [
            frozenset(prose_style._tokens(records[position]["plain"])) for position in keep
        ]
        for position in members:
            if position in keep:
                continue
            candidate = frozenset(prose_style._tokens(records[position]["plain"]))
            if not candidate:
                continue
            overlaps = [
                len(candidate & kept) / min(len(candidate), len(kept))
                if kept
                else 0.0
                for kept in kept_tokens
            ]
            if max(overlaps, default=0.0) >= LIMITATION_JACCARD:
                limitation_drops.append(position)
            else:
                record["n_limitation_mentions_kept_with_extra_content"] += 1
    record["n_limitation_mentions_kept_in_place"] = _keep_sentence_occurrences(
        records,
        limitation_drops,
        kind="global_edit_duplicate_limitation",
        reason=(
            "global edit section 4.4: this limitation is stated in more than two "
            "sections; this is a restatement beyond the one where it arises "
            "and the one in Limitations"
        ),
        log=log,
        rewrites_path=rewrites_path,
    )

    import src.rewrite_contract as contract

    def _top_sections() -> list[TexElement]:
        return [
            element
            for element in document.headings()
            if element.level == "section" and element.text.strip()
        ]

    def _matching(keywords: Sequence[str]) -> list[TexElement]:
        return [
            element
            for element in _top_sections()
            if any(keyword in element.heading.lower() for keyword in keywords)
        ]

    limitations = _matching(("limitation",))
    record["limitations_sections_before"] = len(limitations)
    record["future_directions_sections_before"] = len(
        _matching(("future direction", "future research", "future work"))
    )
    for extra in limitations[1:]:
        contract.append_rewrite_log(
            rewrites_path,
            {
                "kind": "global_edit_section_merge",
                "where": "Limitations section",
                "attempt": 1,
                "accepted": True,
                "reasons": [
                    (
                        "section 4.4: exactly one Limitations section; this "
                        "extra heading is removed and its content stays in place"
                    )
                ],
                "original": extra.text,
                "output": "",
            },
        )
        extra.text = ""
        extra.changed = True
        record["n_sections_merged"] += 1
    # A Limitations heading may also have counted as a Future Directions one;
    # recompute after the merge so the surviving first heading is kept.
    future = _matching(("future direction", "future research", "future work"))
    for extra in future[1:]:
        contract.append_rewrite_log(
            rewrites_path,
            {
                "kind": "global_edit_section_merge",
                "where": "Future Directions section",
                "attempt": 1,
                "accepted": True,
                "reasons": [
                    (
                        "section 4.4: at most one Future Directions section; "
                        "this extra heading is removed and its content stays in place"
                    )
                ],
                "original": extra.text,
                "output": "",
            },
        )
        extra.text = ""
        extra.changed = True
        record["n_sections_merged"] += 1
    record["limitations_sections_after"] = len(_matching(("limitation",)))
    record["future_directions_sections_after"] = len(
        _matching(("future direction", "future research", "future work"))
    )
    if record["limitations_sections_before"] > 1:
        log(
            "Style pass (global edit): consolidated "
            + str(record["limitations_sections_before"])
            + " Limitations headings to "
            + str(record["limitations_sections_after"])
        )
    if record["future_directions_sections_before"] > 1:
        log(
            "Style pass (global edit): consolidated "
            + str(record["future_directions_sections_before"])
            + " Future Directions headings to "
            + str(record["future_directions_sections_after"])
        )
    return record


# ---------------------------------------------------------------------------
# Paragraph rewriting (section 4.3)
# ---------------------------------------------------------------------------


def _writer_agent(ctx: Any, config: dict, log: Callable[[str], None]) -> Any:
    cached = getattr(ctx, "_style_pass_writer_agent", None)
    if cached is not None:
        return cached
    from src.agents.writer import Writer

    agent = Writer(ctx, "writer", config)
    try:
        ctx._style_pass_writer_agent = agent
    except Exception as exc:  # noqa: BLE001 - caching is optional
        log("Style pass: could not cache the writer agent: " + str(exc))
    return agent


def _make_llm_call(
    ctx: Any,
    config: dict,
    log: Callable[[str], None],
    cfg: dict[str, Any],
) -> Callable[[str], str]:
    writer = _writer_agent(ctx, config, log)

    def call(masked_paragraph: str) -> str:
        profile = paper_profile(masked_paragraph)
        counts = {
            pattern_id: int(profile["patterns"][pattern_id]["count"])
            for pattern_id in TARGET_PATTERNS
            if profile["patterns"][pattern_id]["count"]
        }
        issues = _describe_counts(counts) or "none detected; keep the prose plain"
        prompt = _REWRITE_PROMPT.replace("{issues}", issues).replace(
            "{paragraph}", masked_paragraph
        )
        output = writer.call_llm(
            prompt,
            max_tokens=int(cfg["max_tokens"]),
            temperature_override=0.0,
        )
        return _clean_model_output(output)

    return call


def _make_judge_call(
    ctx: Any,
    config: dict,
    log: Callable[[str], None],
    cfg: dict[str, Any],
) -> Callable[[str, str], dict[str, list[str]]]:
    from src.rewrite_contract import parse_judge_payload

    writer = _writer_agent(ctx, config, log)

    def judge(original: str, rewritten: str) -> dict[str, list[str]]:
        prompt = (
            _JUDGE_INSTRUCTIONS
            + "\n\nORIGINAL:\n"
            + original
            + "\n\nREWRITTEN:\n"
            + rewritten
            + "\n\nReturn only the JSON object."
        )
        raw = writer.call_llm(
            prompt,
            max_tokens=int(cfg["judge_max_tokens"]),
            temperature_override=0.0,
        )
        return parse_judge_payload(raw)

    return judge


def _rewrite_one_paragraph(
    original: str,
    *,
    llm_call: Callable[[str], str],
    judge_call: Callable[[str, str], Any],
    cfg: dict[str, Any],
    where: str,
    rewrites_path: str,
) -> dict[str, Any]:
    """Run one paragraph through the section 2.4 contract; return its record."""
    import src.rewrite_contract as contract

    result = contract.rewrite_with_contract(
        original,
        llm_call=llm_call,
        judge_call=judge_call,
        max_attempts=int(cfg["max_attempts"]),
        mode="paragraph",
        allow_multiset_change=False,
        kind="style_pass",
        where=where,
        log_path=rewrites_path,
    )
    if result.get("accepted"):
        new_text = contract.unmask(result["text"], result["mapping"])
    else:
        new_text = original
    return {
        "accepted": bool(result.get("accepted")),
        "text": new_text,
        "attempts": result.get("attempts"),
        "rejection_reasons": list(result.get("rejection_reasons") or []),
        "judge": result.get("judge"),
    }


# ---------------------------------------------------------------------------
# Profile summary and guards
# ---------------------------------------------------------------------------


#: Phase 1j batch 38: words that negate or set aside what follows them. The
#: style pass removes contrast tics; a rewrite that drops one of these words
#: while keeping the words it negated reverses the sentence. The readers by the
#: owner's standard caught such reversals in two rounds ("the ordering is what
#: the estimators imply rather than a sign of disagreement" became "..., a sign
#: of disagreement"; "as a block rather than one scale at a time" became "as a
#: block, one scale at a time"), and the equivalence judge passed all four.
#: "not only" and "not just" add rather than negate: dropping them removes a
#: tic and reverses nothing.
_NEGATION_RE = re.compile(
    r"\b(?:rather\s+than|instead\s+of|in\s+place\s+of|not(?!\s+(?:only|just)\b)|"
    r"no|never|nor|neither|without|unlike|cannot|none|nothing|nowhere|"
    r"versus|vs|instead|aside|outside|absent|seldom|rarely|little|whereas|but|yet|"
    r"elsewhere|excluding|independent\s+of|away\s+from|apart\s+from|"
    r"omit\w*|lack\w*|non-\w+|un(?:tested|addressed|examined|settled|answered|"
    r"touched|explained|resolved|supported|known|clear|certain))\b|n't\b",
    re.IGNORECASE,
)
#: The words above are counted the same way in the original sentence and in its
#: rewrite: one present in both cancels out, so only a negating word that went
#: away while what it negated stayed can trip the guard. A rewrite that trades
#: "rather than Y" for "outside Y", "excluding Y" or "yet lacks Y" keeps a
#: negation and passes; "X rather than Y" made "X, Y" or "X and Y" does not.
#: Only a strong negation can trigger a refusal (the batch's review): "but", a
#: bare "instead" and "non-..." still count on both sides, so "small but not
#: negligible" made "small yet non-negligible" passes, but dropping one of them
#: alone reverses nothing.
_NEGATION_TRIGGER_RE = re.compile(
    r"\b(?:rather\s+than|instead\s+of|in\s+place\s+of|not(?!\s+(?:only|just)\b)|"
    r"no|never|nor|neither|without|unlike|cannot|none|nothing|nowhere|versus|vs|"
    r"excluding|independent\s+of|away\s+from|apart\s+from|"
    r"outside|absent|omit\w*|lack\w*|un(?:tested|addressed|examined|settled|answered|"
    r"touched|explained|resolved|supported|known|clear|certain))\b|n't\b",
    re.IGNORECASE,
)
#: "outside", "absent", "omit...", "lack..." and the "un-" words trigger too (the
#: second look): "lacks" made "has", "untested" made "tested" and "outside" made
#: "inside" are reversals, and on the recorded rewrites they add no refusal.
#: "non-..." does not trigger: "non-significant" made "significant" passes (a
#: known pass), since as a trigger it refused three faithful recorded rewrites.
_NEGATED_PHRASE_END = re.compile(r"[,.;:!?)]")
_NEGATION_STOPWORDS = frozenset(
    "a an the of on in at to for by with and or as is are was were be been it "
    "its this that these those than then their there from into over under per "
    "one each does did do has have had can could would should will may might "
    "must which what when where".split()
)
#: A rewritten sentence is compared with the original sentence it shares most
#: content words with, and only when they share at least this much of them.
_NEGATION_MIN_OVERLAP = 0.5
#: How far after the word before the negation the negated words must stand.
_NEGATION_REACH = 80
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\\(])")


def _negation_content_words(text: str) -> list[str]:
    return [
        word
        for word in re.findall(r"[a-z][a-z'-]+", text.lower())
        if word not in _NEGATION_STOPWORDS and len(word) >= 4
    ]


def _closest_sentence(sentence: str, candidates: list[str]) -> str | None:
    words = set(_negation_content_words(sentence))
    if not words:
        return None
    best, best_overlap = None, 0.0
    for candidate in candidates:
        other = set(_negation_content_words(candidate))
        if not other:
            continue
        overlap = len(words & other) / len(words | other)
        if overlap > best_overlap:
            best, best_overlap = candidate, overlap
    return best if best_overlap >= _NEGATION_MIN_OVERLAP else None


def negation_kept(before_plain: str, after_plain: str) -> tuple[bool, str]:
    """Does a rewrite keep every negation whose negated words it keeps? (batch 38)

    Returns (True, "") or (False, reason). Sentence by sentence: an original
    sentence with a strong negation is compared with the rewritten sentence it
    shares most content words with. A negation may go when the words it negated
    go with it ("X rather than Y" -> "X"), or when another negating word takes
    its place ("rather than Y" -> "instead of Y", "does not ... any group" ->
    "... no group"). It may not go while the words it negated stay right after
    the word that preceded it ("X rather than Y" -> "X, Y"). Every occurrence of
    that word in the rewrite is looked at: one that still has a negation before
    the negated words keeps it. A sentence rewritten past recognition is left
    to the equivalence judge.
    """
    after_sentences = [s for s in _SENTENCE_SPLIT.split(after_plain) if s.strip()]
    for sentence in _SENTENCE_SPLIT.split(before_plain):
        hits = list(_NEGATION_TRIGGER_RE.finditer(sentence))
        if not hits:
            continue
        twin = _closest_sentence(sentence, after_sentences)
        if twin is None:
            continue
        if len(_NEGATION_RE.findall(twin)) >= len(_NEGATION_RE.findall(sentence)):
            continue
        twin_lower = twin.lower()
        for match in hits:
            tail = sentence[match.end():]
            stop = _NEGATED_PHRASE_END.search(tail)
            phrase = tail[: stop.start()] if stop else tail
            words = _negation_content_words(phrase)[:3]
            if not words:
                continue
            lead = _negation_content_words(sentence[: match.start()])
            if lead:
                starts = [
                    found.end()
                    for found in re.finditer(r"\b" + re.escape(lead[-1]) + r"\b", twin_lower)
                ]
            else:
                starts = [0]
            lost = kept = False
            for start in starts:
                window = twin_lower[start:start + _NEGATION_REACH]
                positions = [
                    re.search(r"\b" + re.escape(word) + r"\b", window) for word in words
                ]
                if any(position is None for position in positions):
                    continue
                first = min(position.start() for position in positions if position)
                if _NEGATION_RE.search(twin[start:start + first]):
                    kept = True
                else:
                    lost = True
            if lost and not kept:
                marker = " ".join(match.group(0).split())
                return False, (
                    "negation_dropped: the rewrite keeps '"
                    + " ".join(phrase.split()[:8])
                    + "' without the '"
                    + marker
                    + "' that negated it"
                )
    return True, ""


def _slim_profile(profile: dict[str, Any]) -> dict[str, Any]:
    return {
        "n_words": profile.get("n_words"),
        "n_sentences": profile.get("n_sentences"),
        "n_paragraphs": profile.get("n_paragraphs"),
        "mean_sentence_length": profile.get("mean_sentence_length"),
        "sd_sentence_length": profile.get("sd_sentence_length"),
        "rate_per_1000": {
            pattern_id: profile["patterns"][pattern_id]["rate_per_1000"]
            for pattern_id in TARGET_PATTERNS
        },
        "count": {
            pattern_id: profile["patterns"][pattern_id]["count"]
            for pattern_id in TARGET_PATTERNS
        },
        "repeated_sentences": {
            "n_groups": profile["repeated_sentences"]["n_groups"],
            "n_sentences_in_groups": profile["repeated_sentences"][
                "n_sentences_in_groups"
            ],
        },
        "limitations": {
            "limitations_section_count": profile["limitations"][
                "limitations_section_count"
            ],
            "future_directions_section_count": profile["limitations"][
                "future_directions_section_count"
            ],
            "n_repeated_themes_over_two_sections": profile["limitations"][
                "n_repeated_themes_over_two_sections"
            ],
        },
    }


def _profile_tex(tex: str) -> dict[str, Any]:
    extracted = prose_style.extract_tex(tex)
    return paper_profile(
        extracted["text"],
        sections=extracted["sections"],
        label=str(extracted.get("label") or "paper.tex"),
    )


_COMMENT_RE = re.compile(r"(?<!\\)%[^\n]*")
_VERBATIM_BODY_RE = re.compile(
    r"\\begin\{(verbatim\*?|lstlisting|minted)\}"
    r".*?"
    r"\\end\{\1\}",
    re.DOTALL,
)
_BEGIN_ENV_RE = re.compile(r"\\begin\{")
_END_ENV_RE = re.compile(r"\\end\{")


def _strip_tex_noise(tex: str) -> str:
    """Remove what LaTeX itself ignores: comments and verbatim-like bodies.

    The manuscript template carries a comment that quotes the string
    \\end{table} ("minipage ... ended by \\end{table}"). Counting braces and
    environments over the raw source therefore reports an environment
    imbalance that does not exist in the document LaTeX compiles. Phase 1e's
    pass treated that comment as a real imbalance and rolled every manuscript
    back (H2), so the guard must look at the source the way LaTeX does.
    """
    text = _VERBATIM_BODY_RE.sub("", tex or "")
    return _COMMENT_RE.sub("", text)


def _balance_signature(tex: str) -> tuple[int, int]:
    """(brace excess, environment begin-minus-end excess) of LaTeX-live text."""
    stripped = _strip_tex_noise(tex)
    braces = stripped.count("{") - stripped.count("}")
    environments = len(_BEGIN_ENV_RE.findall(stripped)) - len(
        _END_ENV_RE.findall(stripped)
    )
    return braces, environments


def _balanced(tex: str, reference: str | None = None) -> bool:
    """True when the source is (still) as balanced as the reference source.

    Phase 1f H2: the Writer's template carries comments that mention the
    string \\end{table} and are not part of the compiled document. The guard
    must not require absolute balance, and it must not fail a document whose
    own template is already unbalanced. It requires the edited text to have
    the same comment/verbatim-stripped imbalance as the original: a paragraph
    rewrite cannot add or remove a live brace or environment.
    """
    signature = _balance_signature(tex)
    if reference is None:
        return signature == (0, 0)
    return signature == _balance_signature(reference)


def _write_text_atomic(path: str, text: str) -> None:
    directory = os.path.dirname(path) or "."
    os.makedirs(directory, exist_ok=True)
    temporary = ""
    try:
        with tempfile.NamedTemporaryFile(
            "w", encoding="utf-8", dir=directory, delete=False, suffix=".tmp"
        ) as handle:
            temporary = handle.name
            handle.write(text)
        os.replace(temporary, path)
    except Exception:
        if temporary and os.path.exists(temporary):
            try:
                os.unlink(temporary)
            except OSError:
                pass
        raise


def _sha256_text(text: str) -> str:
    return hashlib.sha256((text or "").encode("utf-8")).hexdigest()


def _read_text(path: str) -> str:
    try:
        with open(path, encoding="utf-8") as handle:
            return handle.read()
    except OSError:
        return ""


def _write_json(path: str, payload: dict[str, Any]) -> None:
    _write_text_atomic(path, json.dumps(payload, indent=2, default=str) + "\n")




# ---------------------------------------------------------------------------
# Phase 1f section 5.4: targeted repair of the remaining strong patterns
# ---------------------------------------------------------------------------
_TARGETED_PROMPT = """You are editing ONE sentence of a finished empirical research paper. Rewrite it so it reads like a careful researcher wrote it, without changing what it says.

Hard rules:
- Return ONLY the rewritten sentence. No preface, no explanation, no quotation marks, no code fence.
- Keep every placeholder token exactly as it appears: an integer between the two bracket characters, e.g. \u27e60\u27e7 or \u27e612\u27e7. The digits inside are an index and never a value. Copy each token once, unchanged, and never add, drop, retype or "fix" one. These tokens stand for locked numbers, citations, references, math and spelled-out numbers that you must not recreate.
- Do not type any number. Numbers appear only inside placeholders.
- Keep every claim, its direction and its strength, and every citation. Do not add, drop or strengthen a claim.
- Keep the length between 60 and 100 percent of the original sentence: the rewrite is never longer than the text it replaces.

Fix this specific problem: {instruction}

Sentence to rewrite:
{sentence}
"""
_TARGETED_PARAGRAPH_PROMPT = """You are editing ONE paragraph of a finished empirical research paper. Rewrite it so it reads like a careful researcher wrote it, without changing what it says.

Hard rules:
- Return ONLY the rewritten paragraph. No preface, no explanation, no quotation marks, no code fence.
- Keep every placeholder token exactly as it appears: an integer between the two bracket characters, e.g. \u27e60\u27e7 or \u27e612\u27e7. The digits inside are an index and never a value. Copy each token once, unchanged, and never add, drop, retype or "fix" one. These tokens stand for locked numbers, citations, references, math and spelled-out numbers that you must not recreate.
- Do not type any number. Numbers appear only inside placeholders.
- Keep every claim, its direction and its strength, and every citation. Do not add, drop or strengthen a claim.
- The rewrite must be no longer than the original paragraph: 60-100 percent of its words, never more.

Fix this specific problem: {instruction}

Paragraph to rewrite:
{paragraph}
"""
_TARGETED_INSTRUCTIONS: dict[str, str] = {
    # The instruction names the detector pattern by id and describes the
    # construction abstractly: Phase 1i I30/K23 keeps every Writer-facing
    # prompt free of the constructions it asks the model to remove, so the
    # prompt never models the tic it is fixing.
    "t_contrast_family": (
        "Remove the contrastive construction (pattern t_contrast_family in "
        "src/prose_style.py) and state the positive claim directly. Do not "
        "trade one member of that family for another."
    ),
    "t_license_claims": (
        "Replace claim-permission vocabulary (pattern t_license_claims) with "
        "the claim or the limit itself."
    ),
    "t_staged_opener": (
        "The paragraph opens with a short dramatic sentence that carries no "
        "information. Remove it and start with the substantive claim (merge it "
        "into the first real sentence if needed)."
    ),
    "t_not_x_it_is_y": (
        "Replace the staged negative construction (pattern t_not_x_it_is_y) "
        "with one direct positive statement."
    ),
    "t_paper_self_reference": (
        "Remove paper-self-reference and pipeline-run self-reference (pattern "
        "t_paper_self_reference); state the result or limitation itself."
    ),
    "t_plainly_honest": (
        "Remove candour commentary about the paper's own presentation (pattern "
        "t_plainly_honest); state the fact itself."
    ),
    "h02_one_line_closers": (
        "The paragraph ends with a short fragment. Merge it into the preceding "
        "sentence or drop it; do not add a new closing sentence."
    ),
}
_PARAGRAPH_SCOPED_PATTERNS = frozenset({"t_staged_opener", "h02_one_line_closers"})


def _targeted_instruction(patterns: Sequence[str]) -> str:
    return " ".join(
        _TARGETED_INSTRUCTIONS[pattern]
        for pattern in patterns
        if pattern in _TARGETED_INSTRUCTIONS
    )


def _make_targeted_llm_call(
    ctx: Any,
    config: dict,
    log: Callable[[str], None],
    cfg: dict[str, Any],
    instruction: str,
    mode: str,
) -> Callable[[str], str]:
    writer = _writer_agent(ctx, config, log)
    template = _TARGETED_PARAGRAPH_PROMPT if mode == "paragraph" else _TARGETED_PROMPT
    placeholder = "{paragraph}" if mode == "paragraph" else "{sentence}"

    def call(masked_text: str) -> str:
        prompt = (
            template.replace("{instruction}", instruction).replace(
                placeholder, masked_text
            )
        )
        output = writer.call_llm(
            prompt,
            max_tokens=int(cfg["max_tokens"]),
            temperature_override=0.0,
        )
        return _clean_model_output(output)

    return call


def _run_targeted_repair(
    document: TexDocument,
    *,
    calibration: dict[str, Any] | None,
    effective_llm: Callable[[str], str] | None,
    effective_judge: Callable[[str, str], Any] | None,
    cfg: dict[str, Any],
    log: Callable[[str], None],
    rewrites_path: str,
    make_llm: Callable[[str, str], Callable[[str], str]],
    reference_tex: str,
) -> dict[str, Any]:
    """Section 5.4: one targeted rewrite per sentence still over twice P90."""
    record: dict[str, Any] = {
        "ran": False,
        "why": "",
        "enabled": bool(cfg.get("targeted_repair", True)),
        "trigger_ratio": float(cfg.get("targeted_repair_rate_ratio", 2.0)),
        "thresholds": {},
        "patterns": {},
        "n_sentences_attempted": 0,
        "n_rejected_by_negation": 0,
        "sentences": [],
    }
    if calibration is None:
        record["why"] = "no calibration: strong-pattern thresholds unavailable"
        return record
    if effective_llm is None or effective_judge is None:
        record["why"] = "no model or no equivalence judge"
        return record
    if not record["enabled"]:
        record["why"] = "disabled by verification.style_pass.targeted_repair"
        return record
    record["ran"] = True
    ratio = float(record["trigger_ratio"])
    before_profile = _profile_tex(document.serialise())
    before_words = int(before_profile.get("n_words") or 0)
    triggered: dict[str, dict[str, Any]] = {}
    for pattern_id in prose_style.STRONG_PATTERN_IDS:
        p90 = float(
            ((calibration.get("patterns") or {}).get(pattern_id) or {}).get(
                "p90_per_1000", 0.0
            )
        )
        pattern = before_profile["patterns"].get(pattern_id) or {}
        rate = float(pattern.get("rate_per_1000") or 0.0)
        count = int(pattern.get("count") or 0)
        limit = ratio * p90
        active = bool(count) and rate > limit
        record["thresholds"][pattern_id] = {
            "anchor_p90_per_1000": round(p90, 4),
            "trigger_limit_per_1000": round(limit, 4),
            "paper_rate_per_1000": round(rate, 4),
            "paper_count": count,
            "triggered": active,
        }
        if active:
            triggered[pattern_id] = record["thresholds"][pattern_id]
    if not triggered:
        record["why"] = "no strong pattern above twice its anchor P90"
        return record
    for pattern_id in triggered:
        record["patterns"][pattern_id] = {
            "threshold": triggered[pattern_id],
            "attempts": 0,
            "accepted": 0,
            "rejections": [],
            "sentences": 0,
            "removed_sentences": 0,
        }
    import src.rewrite_contract as contract

    max_sentences = int(cfg.get("targeted_repair_max_sentences", 25))
    attempted = 0
    reverted = 0
    for element in document.paragraphs():
        if attempted >= max_sentences:
            break
        normalised = _normalise_paragraph(element.text)
        if not normalised:
            continue
        plain = strip_tex_fragment(normalised)
        if count_words(plain) < 5:
            continue
        spans = sentence_spans(normalised)
        if len(spans) < 1:
            continue
        plain_sentences = [strip_tex_fragment(span[2]) for span in spans]
        positions = prose_style.paragraph_strong_pattern_positions(plain_sentences)
        if not positions:
            continue
        for occurrence in reversed(positions):
            patterns = [
                pattern
                for pattern in occurrence["patterns"]
                if pattern in triggered
            ]
            if not patterns:
                continue
            if attempted >= max_sentences:
                break
            sentence_index = int(occurrence["sentence_index"])
            current = _normalise_paragraph(element.text)
            current_spans = sentence_spans(current)
            if sentence_index >= len(current_spans):
                continue
            start, end, tex_sentence = current_spans[sentence_index]
            paragraph_scoped = [
                pattern
                for pattern in patterns
                if pattern in _PARAGRAPH_SCOPED_PATTERNS
            ]
            mode = "paragraph" if paragraph_scoped else "sentence"
            target_text = current if mode == "paragraph" else tex_sentence
            instruction = _targeted_instruction(patterns)
            where = (
                "paragraph "
                + str(element.original_index)
                + " ("
                + (element.section or element.nearest_heading or "body")
                + "), sentence "
                + str(sentence_index + 1)
                + ", pattern "
                + "+".join(patterns)
            )
            if mode == "paragraph":
                llm = make_llm(instruction, "paragraph")
            else:
                llm = make_llm(instruction, "sentence")
            outcome = contract.rewrite_with_contract(
                target_text,
                llm_call=llm,
                judge_call=effective_judge,
                max_attempts=1,
                mode=mode,
                allow_multiset_change=False,
                kind="targeted_repair",
                where=where,
                log_path=rewrites_path,
            )
            attempted += 1
            for pattern in patterns:
                record["patterns"][pattern]["attempts"] += 1
            rejection_reasons = list(outcome.get("rejection_reasons") or [])
            accepted = bool(outcome.get("accepted"))
            new_text = (
                contract.unmask(outcome["text"], outcome["mapping"])
                if accepted
                else target_text
            )
            # Phase 1i I31/K9: the targeted rewrite removes words and never
            # adds; math must survive intact.
            words_ok = count_words(" ".join(new_text.split())) <= count_words(
                " ".join(target_text.split())
            )
            math_ok, math_reasons = contract.validate_math_preserved(
                target_text, new_text
            )
            if accepted and not words_ok:
                accepted = False
                rejection_reasons = rejection_reasons + [
                    "rewrite_adds_words: the rewrite is longer than the text "
                    "it replaces"
                ]
            if accepted and not math_ok:
                accepted = False
                rejection_reasons = rejection_reasons + list(math_reasons)
            # Phase 1j batch 38: the paragraph pass's negation guard, applied
            # to the targeted repair's rewrite as well.
            negation_ok, negation_reason = negation_kept(
                strip_tex_fragment(target_text), strip_tex_fragment(new_text)
            )
            if accepted and not negation_ok:
                accepted = False
                record["n_rejected_by_negation"] += 1
                rejection_reasons = rejection_reasons + [negation_reason]
            applied = False
            # Phase 1h section 5.3 (J16): score the rewrite on the merged
            # contrast family; a member-to-member move is not a repair.
            family_trade, family_reason = prose_style.contrast_family_trade(
                target_text, new_text
            )
            if accepted and family_trade:
                accepted = False
                rejection_reasons = rejection_reasons + [family_reason]
            if accepted:
                if mode == "paragraph":
                    candidate_para = new_text
                else:
                    candidate_para = current[:start] + new_text + current[end:]
                candidate_sig = _balance_signature(candidate_para)
                current_sig = _balance_signature(current)
                if abs(candidate_sig[0]) + abs(candidate_sig[1]) <= abs(
                    current_sig[0]
                ) + abs(current_sig[1]):
                    element.text = candidate_para
                    element.changed = True
                    applied = True
                else:
                    rejected = (
                        "reverted: the rewrite added live braces or environments"
                    )
                    rejection_reasons = rejection_reasons + [rejected]
                    for pattern in patterns:
                        record["patterns"][pattern]["rejections"].append(rejected)
            for pattern in patterns:
                entry = record["patterns"][pattern]
                if applied:
                    entry["accepted"] += 1
                else:
                    entry["rejections"].append(
                        "; ".join(rejection_reasons)[:240] or "rejected by the contract"
                    )
            if applied:
                for pattern in patterns:
                    record["patterns"][pattern]["sentences"] += 1
            record["sentences"].append(
                {
                    "element_index": element.original_index,
                    "sentence_index": sentence_index,
                    "mode": mode,
                    "patterns": patterns,
                    "before": " ".join(target_text.split())[:400],
                    "after": " ".join(new_text.split())[:400],
                    "accepted": applied,
                    "attempts": int(outcome.get("attempts") or 0),
                    "rejection_reasons": rejection_reasons,
                }
            )
            log(
                "Style pass (targeted repair): "
                + ("accepted" if applied else "kept")
                + " sentence "
                + str(sentence_index + 1)
                + " for "
                + "+".join(patterns)
            )
    record["n_sentences_attempted"] = attempted
    # Removal rate is measured at paper level on the profile actually produced.
    after_tex = document.serialise()
    after_profile = _profile_tex(after_tex)
    after_words = int(after_profile.get("n_words") or 0)
    for pattern_id, entry in record["patterns"].items():
        before_rate = float(
            (before_profile["patterns"].get(pattern_id) or {}).get(
                "rate_per_1000", 0.0
            )
        )
        after_rate = float(
            (after_profile["patterns"].get(pattern_id) or {}).get(
                "rate_per_1000", 0.0
            )
        )
        entry["paper_rate_before_per_1000"] = round(before_rate, 4)
        entry["paper_rate_after_per_1000"] = round(after_rate, 4)
        entry["removal_rate"] = (
            round((before_rate - after_rate) / before_rate, 4)
            if before_rate
            else None
        )
        entry["removal_rate_accepted"] = (
            round(entry["accepted"] / entry["attempts"], 4)
            if entry["attempts"]
            else None
        )
    record["n_sentences_applied"] = sum(
        1 for item in record["sentences"] if item.get("accepted")
    )
    record["before_words"] = before_words
    record["after_words"] = after_words
    return record

# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def _noop_log(message: str) -> None:
    return None


def _usage_row_count(path: str) -> int:
    """How many token rows the run's usage file holds now (0 when missing)."""
    if not path:
        return 0
    try:
        with open(path, encoding="utf-8", errors="replace") as handle:
            return sum(1 for line in handle if line.strip())
    except OSError:
        return 0


def _calls_since(path: str, rows_before: int) -> dict:
    """The style pass's own calls and tokens, from the rows it appended.

    The style pass calls the model through a Writer agent, whose rows land in
    the run's token_usage.jsonl. Capturing the row count before the step and
    summing the rows appended during it attributes exactly this step's calls
    and tokens, without changing how any other step records them (round eight,
    N9 Part 4 item 2). No reader of token_usage.jsonl changes.
    """
    record = {
        "source": "token_usage.jsonl rows appended during this style pass",
        "rows_before": rows_before,
        "n_calls": 0,
        "prompt_tokens": 0,
        "cached_prompt_tokens": 0,
        "completion_tokens": 0,
        "by_agent_stage": {},
    }
    if not path:
        return record
    try:
        with open(path, encoding="utf-8", errors="replace") as handle:
            lines = [line for line in handle if line.strip()]
    except OSError as exc:
        record["error"] = type(exc).__name__ + ": " + str(exc)
        return record
    for line in lines[rows_before:]:
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if not isinstance(row, dict):
            continue
        record["n_calls"] += 1
        record["prompt_tokens"] += int(row.get("prompt_tokens") or 0)
        record["cached_prompt_tokens"] += int(row.get("cached_prompt_tokens") or 0)
        record["completion_tokens"] += int(row.get("completion_tokens") or 0)
        agent = str(row.get("agent") or "?")
        stage = str(row.get("stage") or "?")
        bucket = record["by_agent_stage"].setdefault(
            agent + " " + stage, {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0}
        )
        bucket["calls"] += 1
        bucket["prompt_tokens"] += int(row.get("prompt_tokens") or 0)
        bucket["completion_tokens"] += int(row.get("completion_tokens") or 0)
    return record


def run_style_pass(
    ctx: Any,
    config: dict,
    log: Callable[[str], None] | None = None,
    *,
    llm_call: Callable[[str], str] | None = None,
    judge_call: Callable[[str, str], Any] | None = None,
) -> dict[str, Any]:
    """Repair the manuscript's prose in place; return a JSON-ready record.

    Called by finalize after the post-write consistency review and before the
    check battery. Reads and writes <run_dir>/paper.tex, writes
    <run_dir>/style_pass.json, and appends every attempted rewrite to
    <run_dir>/rewrites.json through the rewrite contract. Never raises: a
    failure is recorded in the returned dict so the rest of finalize proceeds
    and the report can say the pass did not run.
    """
    log = log or _noop_log
    cfg = style_pass_config(config)
    output_dir = str(getattr(ctx, "output_dir", "") or "")
    record: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "ran": False,
        "why": "",
        "error": None,
        "output_dir": output_dir,
        "model": None,
        "calibration_path": None,
        "config": cfg,
        "n_paragraphs": 0,
        "n_paragraphs_eligible": 0,
        "n_paragraphs_attempted": 0,
        "n_rewrites_accepted": 0,
        "n_rewrites_rejected": 0,
        "n_rewrites_kept_by_score": 0,
        "n_rewrites_rejected_by_balance": 0,
        "n_rewrites_rejected_by_substitute_trade": 0,
        "n_rewrites_reverted_by_guard": 0,
        "n_rewrites_rejected_by_negation": 0,
        "n_rewrites_accepted_then_rolled_back": 0,
        "paper_tex_sha256_before": None,
        "paper_tex_sha256_after": None,
        "composite_after_measured_on": "paper.tex (the released text)",
        "global_edit": {},
        "targeted_repair": {},
        "paragraphs": [],
        "profile_before": {},
        "profile_after": {},
        "composite_before": None,
        "composite_after": None,
        "rolled_back": False,
        "style_pass_path": "",
        "calls": {},
        "duration_s": 0.0,
    }
    started = time.time()
    loaded_calibration: dict[str, Any] | None = None
    style_pass_path = os.path.join(output_dir, "style_pass.json") if output_dir else ""
    record["style_pass_path"] = style_pass_path
    usage_path = (
        os.path.join(output_dir, "token_usage.jsonl") if output_dir else ""
    )
    usage_rows_before = _usage_row_count(usage_path)
    try:
        if not cfg["enabled"]:
            record["why"] = "disabled by verification.style_pass.enabled"
            log("Style pass: skipped (" + record["why"] + ")")
            return record
        if not output_dir or not os.path.isdir(output_dir):
            record["why"] = "output directory missing"
            return record
        tex_path = os.path.join(output_dir, "paper.tex")
        if not os.path.isfile(tex_path):
            record["why"] = "no paper.tex"
            return record
        try:
            import src.rewrite_contract  # noqa: F401
        except Exception as exc:  # noqa: BLE001
            record["why"] = "rewrite contract unavailable: " + str(exc)
            log("Style pass: skipped (" + record["why"] + ")")
            return record
        model = _resolve_model(config)
        if model is None:
            record["why"] = "no model id in config.yaml"
            log("Style pass: skipped (" + record["why"] + ")")
            return record
        record["model"] = model

        with open(tex_path, encoding="utf-8") as handle:
            original_tex = handle.read()
        calibration: dict[str, Any] | None = None
        calibration_path = _resolve_path(cfg["calibration_path"])
        record["calibration_path"] = calibration_path
        # Phase 1h section 5.3 (J15): a configured path that does not exist
        # STOPS the run. The production preflight stops before the first LLM
        # call; this raise is the second line of defence so a bypassed start-up
        # check can never let a style pass run without its frozen detector.
        if not os.path.isfile(calibration_path):
            raise StylePassConfigurationError(
                "style pass requires its frozen calibration; "
                + "verification.style_pass.calibration_path is missing: "
                + calibration_path
            )
        try:
            calibration = load_calibration(calibration_path)
            loaded_calibration = calibration
        except (OSError, ValueError) as exc:
            raise StylePassConfigurationError(
                "style pass calibration is unreadable: "
                + calibration_path
                + " ("
                + str(exc)
                + ")"
            ) from exc
        # The freeze by hash is what makes "frozen" checkable: a calibration
        # file that does not match the frozen record aborts rather than scoring
        # papers against a detector nobody validated.
        freeze_path = (
            _resolve_path(cfg["detector_freeze_path"])
            if cfg.get("detector_freeze_path")
            else ""
        )
        record["detector_freeze_path"] = freeze_path
        if not freeze_path:
            record["freeze_check"] = "not configured"
        elif os.path.isfile(freeze_path):
            try:
                freeze = json.loads(
                    open(freeze_path, encoding="utf-8").read()
                )
            except (OSError, ValueError) as exc:
                raise StylePassConfigurationError(
                    "detector freeze record is unreadable: "
                    + freeze_path
                    + " ("
                    + str(exc)
                    + ")"
                ) from exc
            expected = (
                ((freeze or {}).get("files") or {}).get("calibration") or {}
            ).get("sha256")
            import hashlib

            actual = hashlib.sha256(
                open(calibration_path, "rb").read()
            ).hexdigest()
            record["calibration_sha256"] = actual
            if expected and expected != actual:
                raise StylePassConfigurationError(
                    "style pass calibration does not match the frozen record: "
                    + calibration_path
                    + " sha256 "
                    + actual
                    + " != "
                    + str(expected)
                )
        else:
            raise StylePassConfigurationError(
                "style pass requires its detector freeze record; "
                + "verification.style_pass.detector_freeze_path is missing: "
                + freeze_path
            )
        profile_before = _profile_tex(original_tex)
        record["profile_before"] = _slim_profile(profile_before)
        # Full per-pattern rates of the pre-pass source, for the report's
        # before/after held-out comparison (section 5.5). The slim profile only
        # carries the patterns the pass targets.
        record["profile_before_full_rates"] = {
            pattern_id: {
                "rate_per_1000": profile_before["patterns"][pattern_id][
                    "rate_per_1000"
                ],
                "count": profile_before["patterns"][pattern_id]["count"],
            }
            for pattern_id in profile_before["patterns"]
        }
        record["profile_before_measured_on"] = (
            "paper.tex (the source text before the style pass)"
        )
        if calibration is not None:
            record["composite_before"] = composite_style_score(
                profile_before, calibration
            )

        document = split_tex_document(original_tex)
        rewrites_path = os.path.join(output_dir, "rewrites.json")
        record["ran"] = True

        record["global_edit"] = global_edit(
            document,
            log=log,
            rewrites_path=rewrites_path,
        )

        paragraphs = document.paragraphs()
        record["n_paragraphs"] = len(paragraphs)
        scored: list[tuple[int, TexElement, str, dict[str, int]]] = []
        for element in paragraphs:
            normalised = _normalise_paragraph(element.text)
            if not normalised:
                continue
            plain = strip_tex_fragment(normalised)
            if count_words(plain) < int(cfg["min_words"]):
                continue
            score, counts = paragraph_style_score(plain)
            if score < int(cfg["min_score"]):
                continue
            scored.append((score, element, plain, counts))
        scored.sort(key=lambda item: (-item[0], item[1].original_index))
        record["n_paragraphs_eligible"] = len(scored)

        effective_llm: Callable[[str], str] | None = llm_call
        effective_judge: Callable[[str, str], Any] | None = judge_call
        if effective_llm is None:
            try:
                effective_llm = _make_llm_call(ctx, config, log, cfg)
                effective_judge = _make_judge_call(ctx, config, log, cfg)
            except Exception as exc:  # noqa: BLE001 - no model, no rewrites
                record["why"] = "model client unavailable: " + str(exc)
                log("Style pass: no paragraph rewrites (" + record["why"] + ")")
                effective_llm = None
        if effective_llm is not None and effective_judge is None:
            record["why"] = "no equivalence judge; paragraph rewrites skipped (fail closed)"
            log("Style pass: " + record["why"])
            effective_llm = None

        attempted = 0
        accepted_paragraphs: list[tuple[TexElement, str, dict[str, Any]]] = []
        for score, element, plain, counts in scored:
            if attempted >= int(cfg["max_paragraphs"]):
                break
            assert effective_llm is not None and effective_judge is not None
            attempted += 1
            normalised = _normalise_paragraph(element.text)
            where = (
                "paragraph "
                + str(element.original_index)
                + " ("
                + (element.section or element.nearest_heading or "body")
                + ")"
            )
            outcome = _rewrite_one_paragraph(
                normalised,
                llm_call=effective_llm,
                judge_call=effective_judge,
                cfg=cfg,
                where=where,
                rewrites_path=rewrites_path,
            )
            new_normalised = _normalise_paragraph(outcome["text"])
            new_plain = strip_tex_fragment(new_normalised)
            new_score, new_counts = paragraph_style_score(new_plain)
            score_dropped = new_score < score
            # Per-paragraph guard: one rewrite must not make the letter's live
            # brace/environment balance worse. A rewrite that keeps or reduces
            # the paragraph's imbalance is admissible (the whole-document guard
            # below is the authority); one that adds imbalance is rejected so a
            # single bad rewrite cannot sink the manuscript (H2).
            paragraph_before_signature = _balance_signature(normalised)
            paragraph_after_signature = _balance_signature(new_normalised)
            balance_ok = (
                abs(paragraph_after_signature[0])
                + abs(paragraph_after_signature[1])
                <= abs(paragraph_before_signature[0])
                + abs(paragraph_before_signature[1])
            )
            # Phase 1h section 5.3 (J16): a rewrite is scored on the merged
            # contrast family; a swap of one member for another has not removed
            # the tic and is rejected. The counter keeps its historical name so
            # the 1f/1g style records stay comparable; the message names the
            # family.
            family_trade, family_reason = prose_style.contrast_family_trade(
                plain, new_plain
            )
            if outcome["accepted"] and family_trade:
                record["n_rewrites_rejected_by_substitute_trade"] += 1
                outcome["rejection_reasons"] = list(
                    outcome["rejection_reasons"] or []
                ) + [family_reason]
            # Phase 1i I31: a style-pass rewrite removes; it never adds words.
            # Phase 1i K9: math is protected a second time here (the rewrite
            # contract is the first line of defence): a rewrite that changes a
            # math span or unbalances a delimiter is rejected before it can be
            # spliced into the document.
            words_before = count_words(plain)
            words_after = count_words(new_plain)
            words_ok = words_after <= words_before
            from src.rewrite_contract import validate_math_preserved

            math_ok, math_reasons = validate_math_preserved(
                normalised, new_normalised
            )
            if outcome["accepted"] and not words_ok:
                outcome["rejection_reasons"] = list(
                    outcome["rejection_reasons"] or []
                ) + [
                    "rewrite_adds_words: the rewrite is longer than the "
                    "paragraph it replaces ("
                    + str(words_after)
                    + " > "
                    + str(words_before)
                    + ")"
                ]
            if outcome["accepted"] and not math_ok:
                outcome["rejection_reasons"] = list(
                    outcome["rejection_reasons"] or []
                ) + list(math_reasons)
            # Phase 1j batch 38: a rewrite that drops a negation while keeping
            # what it negated reverses the sentence (four reversals in rounds
            # 107 and 108 passed the equivalence judge).
            negation_ok, negation_reason = negation_kept(plain, new_plain)
            if outcome["accepted"] and not negation_ok:
                record["n_rewrites_rejected_by_negation"] += 1
                outcome["rejection_reasons"] = list(
                    outcome["rejection_reasons"] or []
                ) + [negation_reason]
            accepted = bool(
                outcome["accepted"]
                and score_dropped
                and balance_ok
                and words_ok
                and math_ok
                and negation_ok
                and not family_trade
            )
            if outcome["accepted"] and score_dropped and not balance_ok:
                record["n_rewrites_rejected_by_balance"] += 1
                outcome["rejection_reasons"] = list(
                    outcome["rejection_reasons"] or []
                ) + [
                    "latex_balance: the rewrite added live braces/environments "
                    "to the paragraph"
                ]
            paragraph_record = {
                "element_index": element.original_index,
                "section": element.section,
                "nearest_heading": element.nearest_heading,
                "words_before": count_words(plain),
                "words_after": count_words(new_plain),
                "score_before": score,
                "score_after": new_score,
                "hits_before": counts,
                "hits_after": new_counts,
                "contract_accepted": bool(outcome["accepted"]),
                "balance_ok": balance_ok,
                "accepted": accepted,
                "rejection_reasons": outcome["rejection_reasons"],
                "attempts": outcome["attempts"],
                "before": normalised,
                "after": new_normalised if accepted else normalised,
            }
            if not outcome["accepted"]:
                record["n_rewrites_rejected"] += 1
            elif not score_dropped:
                record["n_rewrites_kept_by_score"] += 1
            if accepted:
                element.text = new_normalised
                element.changed = True
                record["n_rewrites_accepted"] += 1
                accepted_paragraphs.append(
                    (element, normalised, paragraph_record)
                )
            record["paragraphs"].append(paragraph_record)
        record["n_paragraphs_attempted"] = attempted

        # Phase 1f section 5.4: after the paragraph pass, give every sentence
        # that still carries a strong pattern above twice its anchor P90 one
        # targeted rewrite, under the same rewrite contract.
        if calibration is not None and effective_llm is not None:
            def _targeted_llm_factory(
                instruction: str, mode: str
            ) -> Callable[[str], str]:
                if llm_call is not None:
                    return effective_llm  # an injected test model ignores the prompt
                return _make_targeted_llm_call(
                    ctx, config, log, cfg, instruction, mode
                )

            try:
                record["targeted_repair"] = _run_targeted_repair(
                    document,
                    calibration=calibration,
                    effective_llm=effective_llm,
                    effective_judge=effective_judge,
                    cfg=cfg,
                    log=log,
                    rewrites_path=rewrites_path,
                    make_llm=_targeted_llm_factory,
                    reference_tex=original_tex,
                )
            except Exception as exc:  # noqa: BLE001 - targeted repair is never fatal
                record["targeted_repair"] = {
                    "ran": False,
                    "error": type(exc).__name__ + ": " + str(exc),
                }
                log("Style pass (targeted repair) failed: " + str(exc))

        edited_tex = document.serialise()
        guard_ok = _balanced(edited_tex, reference=original_tex)
        # Phase 1i K9: the document's math delimiter profile must be exactly
        # what it was before the pass. A rewrite that leaves a display
        # unclosed (the ho_psy_interest defect) fails here even if every
        # paragraph-level check passed.
        from src import rewrite_contract as _math_contract

        math_imbalance_before = _math_contract.math_delimiter_imbalance(
            original_tex
        )
        math_imbalance_after = _math_contract.math_delimiter_imbalance(
            edited_tex
        )
        math_balance_ok = math_imbalance_after == math_imbalance_before
        record["math_delimiter_imbalance"] = {
            "before": math_imbalance_before,
            "after": math_imbalance_after,
            "ok": math_balance_ok,
        }
        if (not guard_ok or not math_balance_ok) and accepted_paragraphs:
            # Something later broke the balance. Revert accepted paragraph
            # rewrites newest-first until the document is as balanced as its
            # input, so one bad rewrite cannot sink the whole pass (H2).
            for element, before_text, paragraph_record in reversed(
                accepted_paragraphs
            ):
                element.text = before_text
                element.changed = False
                candidate = document.serialise()
                paragraph_record["accepted"] = False
                paragraph_record["after"] = paragraph_record["before"]
                paragraph_record["rejection_reasons"] = list(
                    paragraph_record.get("rejection_reasons") or []
                ) + [
                    "reverted_by_guard: accepting it changed the document's "
                    "live brace/environment balance"
                ]
                record["n_rewrites_reverted_by_guard"] += 1
                record["n_rewrites_accepted"] -= 1
                if _balanced(
                    candidate, reference=original_tex
                ) and _math_contract.math_delimiter_imbalance(
                    candidate
                ) == math_imbalance_before:
                    edited_tex = candidate
                    guard_ok = True
                    math_balance_ok = True
                    break
        profile_after = _profile_tex(edited_tex)
        before_words = int(profile_before.get("n_words") or 0)
        after_words = int(profile_after.get("n_words") or 0)
        word_ratio = (after_words / before_words) if before_words else 1.0
        record["word_ratio"] = round(word_ratio, 4)
        min_ratio = float(cfg.get("min_word_ratio", 0.8))
        max_ratio = float(cfg.get("max_word_ratio", 1.2))
        if not guard_ok or not (min_ratio <= word_ratio <= max_ratio):
            record["rolled_back"] = True
            record["why"] = (
                "guard failed (balanced="
                + str(guard_ok)
                + ", word ratio="
                + str(round(word_ratio, 4))
                + "); the style pass kept the original paper.tex"
            )
            log("Style pass: " + record["why"])
            # The released text is the input again. Keep the record consistent
            # with the transformation hash chain: n_rewrites_accepted counts the
            # rewrites that are in the released text, which is none.
            record["n_rewrites_accepted_then_rolled_back"] = record[
                "n_rewrites_accepted"
            ]
            record["n_rewrites_accepted"] = 0
            for paragraph_record in record["paragraphs"]:
                if paragraph_record.get("accepted"):
                    paragraph_record["accepted"] = False
                    paragraph_record["rolled_back"] = True
            targeted = record.get("targeted_repair") or {}
            if targeted.get("n_sentences_applied"):
                targeted["n_sentences_applied_then_rolled_back"] = targeted[
                    "n_sentences_applied"
                ]
                targeted["n_sentences_applied"] = 0
                targeted["rolled_back"] = True
                for sentence_record in targeted.get("sentences") or []:
                    if sentence_record.get("accepted"):
                        sentence_record["accepted"] = False
                        sentence_record["rolled_back"] = True
            edited_tex = original_tex
            profile_after = profile_before
        record["paper_tex_sha256_before"] = _sha256_text(original_tex)
        record["paper_tex_sha256_after"] = _sha256_text(edited_tex)
        _write_text_atomic(tex_path, edited_tex)
        if record["global_edit"]:
            record["global_edit"]["applied"] = not record["rolled_back"]
        # Section 5.1: composite_after is measured on the text that is actually
        # released, by reading back the released paper.tex, not on an
        # intermediate buffer.
        released_tex = _read_text(tex_path)
        if released_tex != edited_tex:
            record["post_write_text_mismatch"] = True
            log(
                "Style pass: released paper.tex differs from the text this step "
                "wrote; measuring composite_after on the released text"
            )
            edited_tex = released_tex
            profile_after = (
                profile_before if record["rolled_back"] else _profile_tex(released_tex)
            )
        record["paper_tex_sha256_after"] = _sha256_text(edited_tex)
        record["profile_after"] = _slim_profile(profile_after)
        if calibration is not None:
            record["composite_after"] = composite_style_score(
                profile_after, calibration
            )
        log(
            "Style pass: "
            + str(record["n_rewrites_accepted"])
            + " paragraph rewrites accepted, "
            + str(record["n_rewrites_rejected"])
            + " rejected by the contract, "
            + str(record["n_rewrites_kept_by_score"])
            + " rejected because the score did not drop; "
            + str(record["global_edit"].get("n_duplicate_sentences_kept_in_place"))
            + " repeated sentences and "
            + str(record["global_edit"].get("n_limitation_mentions_kept_in_place"))
            + " repeated limitation mentions found and kept in place"
        )
    except StylePassConfigurationError:
        # Phase 1h J15: a missing/mismatched frozen detector stops the run; it
        # is not a style no-op. style_pass.json still records the attempt in the
        # finally block, then the error propagates to the caller.
        raise
    except Exception as exc:  # noqa: BLE001 - style is never fail-closed
        record["error"] = type(exc).__name__ + ": " + str(exc)
        record["why"] = record["why"] or "style pass failed"
        log("Style pass: FAILED: " + record["error"])
    finally:
        record["duration_s"] = round(time.time() - started, 2)
        # Phase 1i I28/K21: style_pass.json used to report only paper.tex
        # numbers while the calibration is on PDF text. Record the same numbers
        # on the PDF that exists at this point (the Writer-stage render), through
        # the one PDF-text producer; the post-pass final PDF is measured by
        # scripts/phase1i_prose_measure.py. A PDF/reporting failure is never a
        # paper failure.
        if (
            record["style_pass_path"]
            and loaded_calibration is not None
            and output_dir
        ):
            try:
                pdf_path = os.path.join(output_dir, "paper.pdf")
                if os.path.isfile(pdf_path):
                    record["pdf_text"] = prose_style.measure_pdf_text_style(
                        pdf_path,
                        loaded_calibration,
                        label="paper.pdf",
                    )
                    record["pdf_text"]["measured_when"] = (
                        "style_pass (the PDF on disk at style-pass time: the "
                        "Writer-stage render)"
                    )
                    record["pdf_text"]["medium_note"] = (
                        "Phase 1i I28/K21: measured on PDF text, the "
                        "calibration's medium, not on paper.tex. The post-pass "
                        "final PDF is measured by scripts/phase1i_prose_measure.py"
                    )
            except Exception as exc:  # noqa: BLE001 - reporting never fails the pass
                record["pdf_text_error"] = type(exc).__name__ + ": " + str(exc)
        record["calls"] = _calls_since(usage_path, usage_rows_before)
        if record["style_pass_path"]:
            try:
                _write_json(record["style_pass_path"], record)
            except OSError as exc:
                log("Style pass: could not write style_pass.json: " + str(exc))
    return record
