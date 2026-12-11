"""Deterministic prose-style profiler for Phase 1e (PHASE1E_INSTRUCTIONS section 4.5).

The module measures, with no model and no network, how much a paper's body
prose looks like the machine-written EDM-ARS drafts the owner flagged in
section 0 (G16-G19) and how much it looks like the human journal anchors LSAR
is calibrated against.

Two extraction paths feed one profiler:

* extract_pdf reads a PDF with PyMuPDF (the 'fitz' host package; falls back to
  pdftotext if PyMuPDF is unavailable), strips running heads and page numbers,
  and cuts the reference list.
* extract_tex reads a LaTeX source, drops the preamble, floats, tables and
  display math, and keeps the prose of the document body.

paper_profile then computes, per paper:

* the count and per-1,000-word rate of every measurable humanizer pattern
  (blader/humanizer v3.1.0 sections 1-25, adapted: see
  skills/writing/humanizer/SKILL.md for the overrides) and of every EDM-ARS
  tic named in PHASE1E_INSTRUCTIONS section 4.2;
* repeated sentences: groups of three or more sentences at token
  Jaccard >= 0.8;
* limitation repetition: limitation sentences clustered across sections, plus
  the number of Limitations / Future Directions sections;
* the mean and standard deviation of sentence length, and dash connectors.

Rates are per 1,000 words unless stated otherwise. A *word* is an alphabetic
token ([A-Za-z][A-Za-z'-]*); numbers and citation keys are not words. A
*sentence* is a run of text ending in ., ! or ? with common abbreviations,
decimals and initials protected from the splitter. These definitions are
fixed so that the same text always produces the same profile.

The detector is a measurement tool, not a gate. composite_style_score compares
a profile against the anchor calibration written by
scripts/prose_style_calibrate.py; style becomes an exit criterion only if that
calibration separates human anchors from the released 1d papers at
AUC >= .90 (PHASE1E_INSTRUCTIONS section 4.5).

CLI::

    python -m src.prose_style paper.pdf
    python -m src.prose_style paper.tex --calibration runs/phase1e_prose_style_calibration.json

prints the profile as JSON on stdout.
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import re
import statistics
import subprocess
import sys
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

SCHEMA_VERSION = "1.0"

#: Sentence groups at or above this token Jaccard count as repeats (section 4.4).
REPEAT_SENTENCE_JACCARD = 0.8
#: A repeated-sentence group needs at least this many occurrences (section 4.4).
REPEAT_SENTENCE_MIN_OCCURRENCES = 3
#: Limitation sentences at or above this token overlap are the same caveat (section 4.4).
LIMITATION_JACCARD = 0.6
#: Shortest tokenisable sentence used in repeat detection (avoids "We agree.").
MIN_REPEAT_TOKENS = 5
#: Numerical floor used when an anchor P90 is zero (documented in calibration).
ZERO_P90_FLOOR_PER_1000 = 0.25
#: Per-pattern excess ratio cap in the composite score.
COMPOSITE_EXCESS_CAP = 3.0

# ---------------------------------------------------------------------------
# Word and sentence tokenisation
# ---------------------------------------------------------------------------

_WORD_RE = re.compile(r"[A-Za-z][A-Za-z'\u2019-]*")
_ALPHA_TOKEN_RE = re.compile(r"[a-z][a-z'\u2019-]*")

_STOPWORDS = frozenset(
    ["a", "an", "the", "this", "that", "these", "those", "it", "its", "they", "them", "their", "we", "our", "us", "you", "your", "i", "he", "she", "his", "her", "him", "hers", "who", "whom", "whose", "which", "what", "when", "where", "why", "how", "and", "or", "but", "nor", "so", "yet", "for", "because", "although", "though", "while", "whereas", "if", "then", "than", "as", "of", "in", "on", "at", "by", "to", "from", "with", "without", "within", "into", "onto", "over", "under", "about", "between", "among", "across", "through", "during", "before", "after", "above", "below", "up", "down", "out", "off", "again", "further", "once", "here", "there", "all", "any", "both", "each", "few", "more", "most", "other", "some", "such", "no", "not", "only", "own", "same", "too", "very", "can", "will", "just", "should", "now", "is", "are", "was", "were", "be", "been", "being", "has", "have", "had", "do", "does", "did", "doing", "done", "also", "may", "might", "must", "shall", "would", "could", "however", "therefore", "thus", "hence", "moreover", "furthermore", "additionally", "nevertheless", "nonetheless", "consequently"]
)

#: Abbreviations whose final period is not a sentence boundary.
_ABBREVIATIONS: tuple[str, ...] = (
    "e.g.", "i.e.", "et al.", "cf.", "vs.", "viz.", "p.", "pp.", "no.", "nos.",
    "fig.", "figs.", "eq.", "eqs.", "dr.", "mr.", "mrs.", "ms.", "prof.", "jr.",
    "sr.", "st.", "u.s.", "u.k.", "d.c.", "approx.", "ca.", "ed.", "eds.",
    "vol.", "vols.", "ch.", "sec.", "suppl.", "inc.", "ltd.", "co.", "corp.",
    "al.",
)

_ABBREV_PROTECT = {
    abbrev: abbrev.replace(".", "\u25c6") for abbrev in _ABBREVIATIONS
}
#: The lookbehind is essential: without it "al." also matches the end of any
#: word ending in "al" ("interval.", "total.", "several."), and every such
#: sentence would silently lose its boundary.
_ABBREV_RE = re.compile(
    r"(?<![A-Za-z])(?:"
    + "|".join(
        re.escape(abbrev) for abbrev in sorted(_ABBREVIATIONS, key=len, reverse=True)
    )
    + r")",
    re.IGNORECASE,
)
_SENTENCE_SPLIT_SENTINEL = "\u25cf"


def _protect_sentence_boundaries(text: str) -> str:
    """Mask periods that do not end a sentence.

    Protects common abbreviations (et al., e.g., U.S.), decimals, single
    initials (J. Smith) and ellipses so that split_sentences only fires on real
    terminal punctuation.
    """
    out = _ABBREV_RE.sub(lambda match: _ABBREV_PROTECT[match.group(0).lower()], text)
    out = re.sub(r"(?<=\d)\.(?=\d)", "\u25c6", out)
    out = re.sub(r"\b([A-Z])\.(?=\s+[A-Z])", "\u25c6", out)
    out = out.replace("\u2026", "\u25c6\u25c6\u25c6")
    return out


def split_sentences(paragraph: str) -> list[str]:
    """Split one paragraph into sentences.

    Deterministic and dependency-free. A sentence boundary is terminal
    punctuation (., ! or ?), optional closing quote/bracket, then whitespace,
    then the opening character of the next sentence (capital, digit, quote or
    opening bracket).
    """
    text = paragraph.strip().replace("\n", " ")
    if not text:
        return []
    protected = _protect_sentence_boundaries(text)
    protected = re.sub(
        r'(?<=[.!?][)"\u201d\u2019\]])(\s+)(?=[A-Z0-9"\u201c(\[\u2018])',
        _SENTENCE_SPLIT_SENTINEL,
        protected,
    )
    protected = re.sub(
        r'(?<=[.!?])(\s+)(?=[A-Z0-9"\u201c(\[\u2018])',
        _SENTENCE_SPLIT_SENTINEL,
        protected,
    )
    parts = re.split(_SENTENCE_SPLIT_SENTINEL, protected)
    sentences: list[str] = []
    for part in parts:
        sentence = part.replace("\u25c6", ".").strip()
        if sentence:
            sentences.append(sentence)
    return sentences


def split_paragraphs(text: str) -> list[str]:
    """Split body text into paragraphs on blank lines."""
    blocks = re.split(r"\n\s*\n", text or "")
    return [re.sub(r"[ \t]+", " ", block).strip() for block in blocks if block.strip()]


def count_words(text: str) -> int:
    """Count alphabetic words (see module docstring)."""
    return sum(1 for _ in _WORD_RE.finditer(text or ""))


def sentence_word_count(sentence: str) -> int:
    """Count alphabetic words in one sentence."""
    return sum(1 for _ in _WORD_RE.finditer(sentence))


def _tokens(sentence: str) -> list[str]:
    return _ALPHA_TOKEN_RE.findall((sentence or "").lower())


def _content_words(text: str) -> set[str]:
    return {
        word for word in _tokens(text) if word not in _STOPWORDS and len(word) > 2
    }


# ---------------------------------------------------------------------------
# Repeated-item clustering (shared by repeated sentences and limitations)
# ---------------------------------------------------------------------------


def _jaccard(a: frozenset[str], b: frozenset[str]) -> float:
    if not a or not b:
        return 0.0
    union = a | b
    if not union:
        return 0.0
    return len(a & b) / len(union)


def _overlap(a: frozenset[str], b: frozenset[str]) -> float:
    """Intersection over the smaller set.

    Used for limitation themes, where the same caveat is reworded from
    section to section ("The invariance ladder did not execute for either
    grouping variable" vs "The P6 invariance ladder did not execute"). Jaccard
    punishes the length difference; the overlap coefficient does not.
    """
    if not a or not b:
        return 0.0
    return len(a & b) / min(len(a), len(b))


def _similarity_clusters(
    sentences: Sequence[str],
    *,
    threshold: float,
    min_tokens: int,
    metric: str = "jaccard",
) -> tuple[list[list[int]], list[set[int]]]:
    """Union-find clusters (connected components) at token similarity threshold.

    Returns (clusters, sets of indexes). Clusters with fewer than two members
    are dropped. Deterministic: the output is ordered by the lowest member
    index.
    """
    token_sets: list[frozenset[str] | None] = []
    for sentence in sentences:
        tokens = _tokens(sentence)
        token_sets.append(frozenset(tokens) if len(tokens) >= min_tokens else None)
    indexes = [index for index, value in enumerate(token_sets) if value is not None]
    parent = {index: index for index in indexes}

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    def union(left: int, right: int) -> None:
        left_root, right_root = find(left), find(right)
        if left_root != right_root:
            if left_root < right_root:
                parent[right_root] = left_root
            else:
                parent[left_root] = right_root

    similarity = _jaccard if metric == "jaccard" else _overlap
    for position, left in enumerate(indexes):
        left_set = token_sets[left]
        if left_set is None:
            continue
        for right in indexes[position + 1 :]:
            right_set = token_sets[right]
            if right_set is None:
                continue
            if similarity(left_set, right_set) >= threshold:
                union(left, right)
    grouped: dict[int, list[int]] = {}
    for index in indexes:
        grouped.setdefault(find(index), []).append(index)
    clusters = [
        sorted(members) for members in grouped.values() if len(members) >= 2
    ]
    clusters.sort(key=lambda members: members[0])
    span_sets = [set(members) for members in clusters]
    return clusters, span_sets


def cluster_similar_sentences(
    sentences: Sequence[str],
    *,
    threshold: float,
    min_tokens: int = MIN_REPEAT_TOKENS,
) -> list[list[int]]:
    """Greedy clusters of sentences whose token Jaccard >= threshold.

    Returns clusters (lists of indexes into sentences) with two or more
    members, in first-occurrence order. Sentences shorter than min_tokens are
    ignored. Deterministic: a sentence joins the first cluster whose
    representative it matches at or above the threshold.
    """
    token_sets: list[frozenset[str] | None] = []
    for sentence in sentences:
        tokens = _tokens(sentence)
        token_sets.append(frozenset(tokens) if len(tokens) >= min_tokens else None)
    clusters: list[list[int]] = []
    representatives: list[frozenset[str]] = []
    for index, token_set in enumerate(token_sets):
        if token_set is None:
            continue
        for cluster_index, representative in enumerate(representatives):
            if _jaccard(token_set, representative) >= threshold:
                clusters[cluster_index].append(index)
                break
        else:
            clusters.append([index])
            representatives.append(token_set)
    return [cluster for cluster in clusters if len(cluster) >= 2]


# ---------------------------------------------------------------------------
# Public grouping helpers for the style pass (section 4.3/4.4)
# ---------------------------------------------------------------------------


def repeated_sentence_groups(
    sentences: Sequence[str],
) -> list[list[int]]:
    """Index groups of 3+ sentences at token Jaccard >= 0.8 (section 4.4)."""
    clusters, _ = _similarity_clusters(
        sentences,
        threshold=REPEAT_SENTENCE_JACCARD,
        min_tokens=MIN_REPEAT_TOKENS,
        metric="jaccard",
    )
    return [
        cluster
        for cluster in clusters
        if len(cluster) >= REPEAT_SENTENCE_MIN_OCCURRENCES
    ]


def is_limitation_sentence(sentence: str) -> bool:
    """True when a sentence states a limitation, caveat or failed analysis."""
    return bool(_LIMITATION_RE.search(sentence or ""))


def limitation_theme_groups(sentences: Sequence[str]) -> list[list[int]]:
    """Index groups of limitation sentences that state the same caveat.

    Members are near-rewordings at token overlap >= 0.6; groups of two or more
    are returned (the >2-section rule is applied by the caller that knows the
    section each sentence belongs to).
    """
    flagged = [
        index for index, sentence in enumerate(sentences) if is_limitation_sentence(sentence)
    ]
    if not flagged:
        return []
    clusters, _ = _similarity_clusters(
        [sentences[index] for index in flagged],
        threshold=LIMITATION_JACCARD,
        min_tokens=MIN_REPEAT_TOKENS,
        metric="overlap",
    )
    return [[flagged[member] for member in cluster] for cluster in clusters]


def strip_tex_fragment(text: str) -> str:
    """Public wrapper: convert a LaTeX fragment to plain prose (no commands)."""
    return _strip_tex_commands(text)


# ---------------------------------------------------------------------------
# Pattern catalogue
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PatternSpec:
    """One measurable style pattern.

    family is 'humanizer' (a blader/humanizer pattern, possibly adapted),
    'edmars_tic' (a Phase 1e section 4.2 tic) or 'rhythm' (a structural
    measure). composite marks the patterns that enter the composite style
    score. note records an adaptation: why a pattern is measured but kept out
    of the composite, or what it replaces.
    """

    id: str
    label: str
    family: str
    humanizer_section: int | None
    unit: str
    composite: bool
    note: str = ""
    phrases: tuple[str, ...] = field(default_factory=tuple)


def _phrases(*items: str) -> tuple[str, ...]:
    return items


#: The "not X but Y" family (humanizer section 1).  Phase 1g section 6.3
#: folds it into the contrast family, so it stays measured but is no longer a
#: composite pattern of its own.
_NOT_X_BUT_Y_PHRASES: tuple[str, ...] = _phrases(
    r"\bnot\s+(?:just|only|merely|simply)\b[^.!?;]{0,100}\bbut\b",
    r"\b(?:it|this|that)(?:'s|\s+is|\s+was)\s+not\s+(?:just\s+|only\s+|merely\s+)?(?:a|an|the)?\s*[^.!?;]{1,100}[;,]\s*(?:it|this|that)(?:'s|\s+is|\s+was)\b",
    r"\b(?:is|are|was|were)\s+not\s+(?:a|an|the)\s+[^.!?;]{1,100}[;,]\s*(?:it|this|that|they)\s+(?:is|are|was|were)\b",
    r"\bnot\s+(?:a|an|the)?\s*[^.!?;]{1,90},\s*and\s+(?:it|this|that)\s+is\s+not\b",
    r"\b(?:does|do|did)\s+not\s+mean\s+[^.!?]{1,140}[.!?]\s+(?:It|This|That)\s+means\b",
)

#: Phase 1g section 6.3: the contrast family.  These members are ONE pattern.
#: A rewrite that trades one member for another ("rather than" ->
#: ", not") has not lowered the family's rate, so the detector must count the
#: merged family, not only the member the current style pass targets.  The
#: per-member counts are kept for reporting and diagnostics.
#:
#: Phase 1i section 5.3 (I29 / K22): "but not" belongs to the family. Phase 1h
#: changed the phase-1e fixture from "rather than" -> "and not" to
#: "rather than" -> "but not"; "but not" was not a member, so the rewrite
#: dropped the family count from 1 to 0 and was accepted. It is a member now,
#: so the same rewrite is a family trade and is rejected.
CONTRAST_FAMILY_MEMBERS: dict[str, tuple[str, ...]] = {
    "rather_than": _phrases(r"\brather than\b"),
    "comma_not": _phrases(r",\s*not\b"),
    "and_not": _phrases(r"\band not\b"),
    "but_not": _phrases(r"\bbut not\b"),
    "not_x_but_y": _NOT_X_BUT_Y_PHRASES,
    "instead_of": _phrases(r"\binstead of\b"),
    "as_opposed_to": _phrases(r"\bas opposed to\b"),
}
_CONTRAST_FAMILY_PHRASES: tuple[str, ...] = tuple(
    pattern
    for patterns in CONTRAST_FAMILY_MEMBERS.values()
    for pattern in patterns
)

PATTERN_SPECS: tuple[PatternSpec, ...] = (
    # ---- humanizer section A: staging --------------------------------------
    PatternSpec(
        "h01_not_x_but_y",
        "Not X but Y (incl. split form)",
        "humanizer",
        1,
        "occurrence",
        False,
        "Phase 1g section 6.3: measured for diagnostics; it is one member of "
        "the contrast family (t_contrast_family), which is the composite "
        "pattern. Counting both would double-count the rhetorical pair.",
        _NOT_X_BUT_Y_PHRASES,
    ),
    PatternSpec(
        "h02_one_line_closers",
        "One-line paragraph closers / dramatic fragments",
        "humanizer",
        2,
        "paragraph",
        True,
        "A paragraph of 2+ sentences whose last sentence is <= 10 words and "
        "carries no number, citation or colon list.",
    ),
    PatternSpec(
        "h03_sayings",
        "Sayings that sound deep",
        "humanizer",
        3,
        "occurrence",
        True,
        "",
        _phrases(
            r"\bthe real question\b",
            r"\bat its core\b",
            r"\bin reality\b",
            r"\bwhat really matters\b",
            r"\bthe deeper issue\b",
            r"\bthe heart of the matter\b",
            r"\bthe bottom line\b",
            r"\bwhat matters more\b",
            r"\bis a mirror\b",
            r"\bbecomes a trap\b",
            r"\bthe language of\b",
            r"\bthe currency of\b",
            r"\bthe architecture of\b",
            r"\bmatters more than\b",
        ),
    ),
    PatternSpec(
        "h04_staged_runup",
        "Staged run-up before the point",
        "humanizer",
        4,
        "occurrence",
        True,
        "",
        _phrases(
            r"\blet us\b",
            r"\blet's\b",
            r"\bhere(?:'s| is)\b",
            r"\bin this section,? we\b",
            r"\bbefore turning to\b",
            r"\bwe begin by\b",
            r"\bnow let\b",
            r"\bquick note\b",
            r"\bto be honest\b",
        ),
    ),
    PatternSpec(
        "h05_arguing_no_one",
        "Arguing with no one",
        "humanizer",
        5,
        "occurrence",
        True,
        "",
        _phrases(
            r"\bthis is not to say\b",
            r"\bto be clear\b",
            r"\bdon't get me wrong\b",
            r"\bsome (?:might|may|would) (?:say|argue|object)\b",
            r"\bone might be tempted\b",
            r"\bit would be easy to\b",
            r"\bit is tempting to\b",
            r"\ba natural objection\b",
            r"\bcritics might\b",
            r"\bi am not (?:saying|arguing)\b",
        ),
    ),
    PatternSpec(
        "h06_forced_triads",
        "Forced triads",
        "humanizer",
        6,
        "occurrence",
        False,
        "Measured for the report but kept out of the composite: three-item "
        "lists are ordinary in empirical prose, so the anchor P90 absorbs them.",
    ),
    PatternSpec(
        "h07_repeated_openings",
        "Repeated sentence openings (3+ run)",
        "humanizer",
        7,
        "occurrence",
        True,
        "",
    ),
    PatternSpec(
        "h08_dash_connectors",
        "Dashes as connectors",
        "humanizer",
        8,
        "occurrence",
        True,
        "Em dashes, en dashes outside numeric ranges, and ' -- '.",
    ),
    PatternSpec(
        "h09_stacked_qualifiers",
        "Stacked qualifiers",
        "humanizer",
        9,
        "sentence",
        False,
        "Override section 4.1: inferential hedges are kept. Measured as "
        "sentences with two or more vague qualifiers; never a composite gate.",
    ),
    # ---- humanizer section C: inflation ------------------------------------
    PatternSpec(
        "h12_ai_words",
        "Overused AI words",
        "humanizer",
        12,
        "occurrence",
        True,
        "Technical uses of 'robust', 'landscape', 'gating', 'key' are not "
        "counted; the list holds words that are tells wherever they appear.",
        _phrases(
            r"\bdelv(?:e|es|ed|ing)\b",
            r"\bunderscor(?:e|es|ed|ing)\b",
            r"\bpivotal\b",
            r"\bcrucial\b",
            r"\bshowcas(?:e|es|ed|ing)\b",
            r"\btapestr(?:y|ies)\b",
            r"\btestament\b",
            r"\bintricat(?:e|es|ely)\b",
            r"\bvibrant\b",
            r"\bmeticulous(?:ly)?\b",
            r"\bseamless(?:ly)?\b",
            r"\bfoster(?:s|ed|ing)?\b",
            r"\bgarner(?:s|ed|ing)?\b",
            r"\binterplay\b",
            r"\bholistic\b",
            r"\bmultifaceted\b",
            r"\bparamount\b",
            r"\benduring\b",
            r"\bboasts?\b",
            r"\brealm\b",
            r"\bleverag(?:e|es|ed|ing)\b",
            r"\binsightful\b",
            r"\bcomprehensive\b",
        ),
    ),
    PatternSpec(
        "h13_inflated_significance",
        "Inflated significance",
        "humanizer",
        13,
        "occurrence",
        True,
        "",
        _phrases(
            r"\bpivotal moment\b",
            r"\ba testament to\b",
            r"\bunderscores? the importance\b",
            r"\bplays? a key role\b",
            r"\bplaying a key role\b",
            r"\bsetting the stage\b",
            r"\bevolving landscape\b",
            r"\bsheds? light on\b",
            r"\bshed light on\b",
            r"\bpaves? the way\b",
            r"\bpaving the way\b",
            r"\bmarks? a critical\b",
            r"\bat the forefront\b",
            r"\bopens? new avenues\b",
            r"\bthe future looks bright\b",
            r"\ba step in the right direction\b",
            r"\bof paramount importance\b",
            r"\bbridges? the gap\b",
        ),
    ),
    PatternSpec(
        "h14_vague_connection",
        "Vague connection / association",
        "humanizer",
        14,
        "occurrence",
        False,
        "Override section 4.1: 'associated with' is the correct verb for a "
        "non-causal statistical result, so this pattern is measured but "
        "excluded from the composite and is never a rewrite target for the "
        "style pass.",
        _phrases(
            r"\bassociated with\b",
            r"\blinked to\b",
            r"\bconnected to\b",
            r"\btied to\b",
            r"\bin connection with\b",
        ),
    ),
    PatternSpec(
        "h15_ing_riders",
        "Shallow -ing riders",
        "humanizer",
        15,
        "occurrence",
        True,
        "",
        _phrases(
            r",\s+(?:highlighting|underscoring|emphasizing|ensuring|reflecting|symbolizing|contributing to|cultivating|fostering|encompassing|showcasing|signaling|mirroring)\b",
        ),
    ),
    PatternSpec(
        "h16_sales_language",
        "Sales / promotional language",
        "humanizer",
        16,
        "occurrence",
        False,
        "Measured only; EDM journal prose rarely sells, so the pattern is "
        "uninformative here and stays out of the composite.",
        _phrases(
            r"\bprofound(?:ly)?\b",
            r"\bexemplif(?:y|ies|ied)\b",
            r"\bgroundbreaking\b",
            r"\brenowned\b",
            r"\bbreathtaking\b",
            r"\bmust-visit\b",
            r"\bstunning\b",
            r"\bnestled\b",
            r"\bin the heart of\b",
            r"\bdiverse array\b",
        ),
    ),
    PatternSpec(
        "h18_copula_avoidance",
        "Copula avoidance (serves as / stands as)",
        "humanizer",
        18,
        "occurrence",
        True,
        "",
        _phrases(
            r"\bserves? as\b",
            r"\bstands? as\b",
            r"\bfunctions? as\b",
            r"\boperates? as\b",
            r"\brepresents? a\b",
            r"\bboasts?\b",
            r"\bfeatures?(?: a| an)\b",
        ),
    ),
    # ---- humanizer section E: leftovers ------------------------------------
    PatternSpec(
        "h22_chatbot_residue",
        "Chatbot residue",
        "humanizer",
        22,
        "occurrence",
        True,
        "",
        _phrases(
            r"\bi hope this helps\b",
            r"\bgreat question\b",
            r"\bcertainly[!.]",
            r"\bof course[!.]",
            r"\blet me know\b",
            r"\bwould you like\b",
            r"\bshould i continue\b",
            r"\bhere is (?:the|a|an)\b",
            r"\byou're absolutely right\b",
            r"\bhere's what\b",
        ),
    ),
    PatternSpec(
        "h23_knowledge_limit",
        "Knowledge-limit disclaimers and guesses",
        "humanizer",
        23,
        "occurrence",
        True,
        "",
        _phrases(
            r"\bas of (?:my|the) (?:last|latest)\b",
            r"\bup to my last\b",
            r"\bbased on (?:the )?available information\b",
            r"\bwhile (?:specific )?details are limited\b",
            r"\bnot publicly available\b",
            r"\bin the provided (?:sources|text)\b",
            r"\bit is believed that\b",
            r"\blikely (?:grew|studied|began)\b",
        ),
    ),
    PatternSpec(
        "h24_heading_repeat",
        "Heading repeated in the first sentence",
        "humanizer",
        24,
        "section",
        True,
        "Requires section structure; PDF heading detection is heuristic. "
        "Exact for LaTeX sources.",
    ),
    PatternSpec(
        "h25_document_about_itself",
        "Writing about the document instead of its subject",
        "humanizer",
        25,
        "occurrence",
        True,
        "",
        _phrases(
            r"\bthis (?:paper|manuscript) reports this plainly\b",
            r"\bdressing (?:it|this) up\b",
            r"\bwhat this (?:paper|study) does and does not\b",
            r"\bthis run\b",
            r"\bthe run recorded\b",
            r"\bthe present (?:paper|manuscript) reports\b",
            r"\bthis (?:paper|manuscript) (?:is|was) (?:organized|structured)\b",
            r"\bthe (?:table|figure) below (?:compares|shows|reports)\b",
        ),
    ),
    # ---- Phase 1g section 6.4: genuinely held-out patterns -----------------
    # These are measured and reported but are NOT in the style pass's target
    # list, prompt, or examples.  They are frozen by hash in
    # runs/phase1g_heldout_patterns.json before any style-pass change, and E5's
    # third condition is "no higher than before" on them.
    PatternSpec(
        "h26_roadmap_lists",
        "Enumerated roadmap sentences ('First, ... Second, ...')",
        "humanizer",
        None,
        "occurrence",
        False,
        "Phase 1g section 6.4 held-out pattern: the paper announces its own "
        "structure with an enumerated roadmap instead of stating the content.",
        _phrases(
            r"(?:^|[.!?]\s+|\n)(?:First|Second|Third|Fourth|Finally)\s*,",
        ),
    ),
    PatternSpec(
        "h27_formulaic_summaries",
        "Formulaic summary transitions ('Taken together', 'In sum', ...)",
        "humanizer",
        None,
        "occurrence",
        False,
        "Phase 1g section 6.4 held-out pattern: a stock summary transition in "
        "place of the finding itself.",
        _phrases(
            r"\btaken together\b",
            r"\bin sum\b",
            r"\bin summary\b",
            r"\bto sum up\b",
            r"\ball told\b",
        ),
    ),
    PatternSpec(
        "h28_it_clefts",
        "It-cleft emphasis ('It is ... that ...')",
        "humanizer",
        None,
        "occurrence",
        False,
        "Phase 1g section 6.4 held-out pattern: a cleft that stages emphasis "
        "instead of stating the claim. A technical 'it is ... that' with a "
        "non-emphatic reading is rare in these papers.",
        _phrases(
            r"\bIt (?:is|was)\b[^.!?]{0,100}\bthat\b",
        ),
    ),
    # ---- EDM-ARS tics (section 4.2) ---------------------------------------
    PatternSpec(
        "t_license_claims",
        "'license' used of claims",
        "edmars_tic",
        None,
        "occurrence",
        True,
        "Sentences where license/licensed/licensing co-occurs with a claim, "
        "inference, causal, comparison or interpretation word.",
    ),
    PatternSpec(
        "t_rather_than",
        "'rather than' (raw occurrences)",
        "edmars_tic",
        None,
        "occurrence",
        False,
        "Phase 1g section 6.3: measured for diagnostics; it is one member of "
        "the contrast family (t_contrast_family), which is the composite and "
        "strong pattern. Counting the member separately would reward a swap "
        "to ', not' with a lower composite.",
    ),
    PatternSpec(
        "t_rather_than_excess",
        "Paragraphs with more than one 'rather than'",
        "edmars_tic",
        None,
        "paragraph",
        False,
        "Phase 1h section 5.3 (J16): out of the composite. Its anchor P90 is 0, "
        "so a rewrite that traded one contrast member for another lowered this "
        "member's rate and the composite with it even though the family count "
        "was unchanged. The family (t_contrast_family) is the scored pattern; "
        "the paragraph excess is kept for diagnostics only.",
    ),
    PatternSpec(
        "t_contrast_family",
        "Contrast family ('rather than', ', not', 'and not', 'but not', "
        "'not X but Y', 'instead of', 'as opposed to')",
        "edmars_tic",
        None,
        "occurrence",
        True,
        "Phase 1g section 6.3: the family is ONE pattern. The count is the "
        "number of merged family spans, so replacing one member with another "
        "does not lower the rate. Per-member counts are recorded for "
        "diagnostics.",
        _CONTRAST_FAMILY_PHRASES,
    ),
    PatternSpec(
        "t_not_x_it_is_y",
        "Staged 'not X; it is Y' contrasts",
        "edmars_tic",
        None,
        "occurrence",
        False,
        "Phase 1g section 6.3: measured for diagnostics; the contrast family "
        "(t_contrast_family) is the composite pattern.",
    ),
    PatternSpec(
        "t_paper_self_reference",
        "'the realized contribution' / 'this run' / 'the run recorded'",
        "edmars_tic",
        None,
        "occurrence",
        True,
        "",
        _phrases(
            r"\bthe realized contribution\b",
            r"\bthis run\b",
            r"\bthe run recorded\b",
            r"\bwe report this null as the contribution\b",
            r"\bthe contribution we report\b",
        ),
    ),
    PatternSpec(
        "t_well_estimated_unbounded",
        "'well-estimated' null without an equivalence bound",
        "edmars_tic",
        None,
        "sentence",
        True,
        "A sentence saying well-/precisely-estimated whose sentence and "
        "adjacent sentence carry no equivalence-bound language.",
    ),
    PatternSpec(
        "t_what_x_rules_out",
        "'what X does and does not rule out'",
        "edmars_tic",
        None,
        "occurrence",
        True,
        "",
    ),
    PatternSpec(
        "t_plainly_honest",
        "'plainly' / 'honest'",
        "edmars_tic",
        None,
        "occurrence",
        True,
        "",
    ),
    PatternSpec(
        "t_informative_rather_than_empty",
        "'informative rather than empty'",
        "edmars_tic",
        None,
        "occurrence",
        True,
        "",
    ),
    PatternSpec(
        "t_staged_opener",
        "Staged openers",
        "edmars_tic",
        None,
        "paragraph",
        True,
        "A paragraph of 2+ sentences whose first sentence is <= 8 words and "
        "carries no number or citation ('The stakes are concrete.').",
    ),
    PatternSpec(
        "t_short_dramatic_sentence",
        "Short dramatic sentences",
        "edmars_tic",
        None,
        "sentence",
        True,
        "Sentences of <= 6 words with no number, estimate or citation.",
    ),
)

_PATTERN_BY_ID: dict[str, PatternSpec] = {spec.id: spec for spec in PATTERN_SPECS}

_COMPOSITE_PATTERN_IDS: tuple[str, ...] = tuple(
    spec.id for spec in PATTERN_SPECS if spec.composite
)

_COMPILED_PHRASES: dict[str, re.Pattern[str]] = {
    spec.id: re.compile("|".join(spec.phrases), re.IGNORECASE)
    for spec in PATTERN_SPECS
    if spec.phrases
}

_TRIAD_RE = re.compile(
    r"\b[a-z][a-z'-]{2,14}(?:\s+[a-z][a-z'-]{2,14})?,\s+"
    r"[a-z][a-z'-]{2,14}(?:\s+[a-z][a-z'-]{2,14})?,\s+"
    r"(?:and|or)\s+[a-z][a-z'-]{2,14}(?:\s+[a-z][a-z'-]{2,14})?\b"
)
_SENTENCE_START_RE = re.compile(r"^[A-Za-z]+")
_CITATION_RE = re.compile(
    r"\([^)]*(?:19|20)\d{2}[a-z]?\)|et al\.|\b(?:Table|Figure|Fig\.|Eq\.)\s*\d",
    re.IGNORECASE,
)
_NUMERIC_RE = re.compile(r"\d")
_COLON_LIST_RE = re.compile(r":\s")

_LICENSE_RE = re.compile(r"\b(?:un)?licens(?:e|es|ed|ing)\b", re.IGNORECASE)
_LICENSE_CONTEXT_RE = re.compile(
    r"\bclaim|causal|infer|conclusion|comparison|interpret|justif|generaliz|"
    r"read(?:ing)?\b|warrant|support",
    re.IGNORECASE,
)
_RATHER_THAN_RE = re.compile(r"\brather than\b", re.IGNORECASE)
_WELL_ESTIMATED_RE = re.compile(
    r"\b(?:well[- ]estimated|precisely[- ]estimated|well estimated|"
    r"precisely estimated)\b",
    re.IGNORECASE,
)
_EQUIVALENCE_RE = re.compile(
    r"\bequivalence (?:bound|bounds|test|margin|region|interval)\b|"
    r"\bsmallest effect size of interest\b|\bSESOI\b|\bROPE\b|"
    r"\bregion of practical equivalence\b|\bequivalent to zero\b|"
    r"\bequivalence bound\b",
    re.IGNORECASE,
)
_EQUIVALENCE_NEGATED_RE = re.compile(
    r"\b(?:no|without|not|never)\b[^.;]{0,60}equivalen|"
    r"equivalen[^.;]{0,60}\b(?:was|were|is|are)\s+not\b|"
    r"\bnot (?:pre-?specified|defined|stated)\b",
    re.IGNORECASE,
)


def _has_equivalence_bound(text: str) -> bool:
    """True when a text states a positive equivalence bound.

    A sentence that says there is no equivalence bound, or that none was
    pre-specified, is the opposite of a bound and must not excuse a
    'well-estimated' claim.
    """
    if not _EQUIVALENCE_RE.search(text or ""):
        return False
    return not bool(_EQUIVALENCE_NEGATED_RE.search(text or ""))
_RULES_OUT_RE = re.compile(
    r"\bwhat (?:the|this|these|it|the null|the analysis|the study|the data|"
    r"the result|the design|our)\b[^.!?]{0,40}\brule[sd]? out\b|"
    r"\bwhat [^.!?]{0,60} does and does not (?:rule out|show)\b",
    re.IGNORECASE,
)
_PLAINLY_HONEST_RE = re.compile(
    r"\bplain(?:ly)?\b|\bhonest(?:ly)?\b|\bunvarnished\b|\bcandid(?:ly)?\b|"
    r"\bdressing (?:it|this) up\b",
    re.IGNORECASE,
)
_INFORMATIVE_RATHER_RE = re.compile(
    r"\binformative rather than empty\b|\brather than empty\b|"
    r"\binformative rather than (?:a )?(?:failure|disappointment)\b|"
    r"\bempty rather than informative\b",
    re.IGNORECASE,
)
_STAGED_OPENER_EXCLUDE_RE = re.compile(r"^(?:we|this paper|the paper)\b", re.IGNORECASE)

_DASH_RE = re.compile(r"\u2014|\u2013|\s--\s")
_EN_DASH_RANGE_RE = re.compile(r"(?<=\d)\u2013(?=\d)")

# ---------------------------------------------------------------------------
# Phase 1f section 5.4/5.5: strong-pattern targeting, substitute counting
# ---------------------------------------------------------------------------
#: The strong patterns of sections 5.4/6.3/6.5: after the paragraph pass, a
#: paper whose rate for one of these is still above twice its anchor P90 gets
#: one targeted sentence rewrite per offending sentence.  Phase 1g section 6.3
#: replaces the two contrast members with the ONE contrast family, so a swap
#: from "rather than" to ", not" cannot lower the strong-pattern rate.
STRONG_PATTERN_IDS: tuple[str, ...] = (
    "t_contrast_family",
    "t_license_claims",
    "t_staged_opener",
    "t_paper_self_reference",
    "t_plainly_honest",
    "h02_one_line_closers",
)

#: Phase 1g section 6.4: the genuinely held-out patterns.  Every id here is
#: absent from the style pass's target list (src/style_pass.py TARGET_PATTERNS),
#: its prompt and its examples, and is frozen by hash in
#: runs/phase1g_heldout_patterns.json before any style-pass change.  E5's third
#: condition is "no higher than before" on these patterns, on one medium.
#:
#: Deliberately NOT held out:
#:   h13, h15, h18  -- they are in the style pass target list (I8);
#:   h12            -- held out in 1f but its rate is 0 in every paper, so it
#:                     cannot detect a regression;
#:   h09, h14, h16  -- 0 before/after in the 1f corpus (h14 is a deliberately
#:                     kept pattern: "associated with" is correct for an
#:                     observational result).
HELD_OUT_PATTERN_IDS: tuple[str, ...] = (
    "h06_forced_triads",
    "h08_dash_connectors",
    "h24_heading_repeat",
    "h26_roadmap_lists",
    "h27_formulaic_summaries",
    "h28_it_clefts",
)



#: Plain-word names a style prompt might use to name each held-out pattern.
#: Phase 1h section 5.3 (J17): the 1g test only checked the pattern id, the
#: label and one made-up example, so a prompt line that named all six patterns
#: in plain words passed it. These probes are the plain-word forms the test
#: (and the freeze script) must detect.
HELD_OUT_PLAIN_WORDS: dict[str, tuple[str, ...]] = {
    "h06_forced_triads": (
        "rule of three",
        "forced triad",
        "three-item list",
        "clear, concise, and compelling",
    ),
    "h08_dash_connectors": (
        "em dash",
        "dash connector",
        "connective dashes",
        "parenthetical dash",
    ),
    "h24_heading_repeat": (
        "repeated heading",
        "heading repeat",
        "the stakes are concrete",
    ),
    "h26_roadmap_lists": (
        "enumerated roadmap",
        "roadmap sentence",
        "first, second, and finally",
        "First, ... Second, ...",
    ),
    "h27_formulaic_summaries": (
        "taken together",
        "in sum,",
        "formulaic summary",
        "stock summary transition",
    ),
    "h28_it_clefts": (
        "it-cleft",
        "cleft emphasis",
        "it is ... that ...",
        "it is the design that",
    ),
}


def heldout_pattern_leaks(prompt_text: str) -> list[dict[str, str]]:
    """Every held-out pattern a style prompt names, in any form.

    Used by the held-out-pattern test and by the freeze evidence: a prompt is
    clean only when it names no held-out pattern by id, label, plain word or
    example. The function is what the test calls, so the test can fail: a
    prompt that says "avoid first, second, and finally; taken together; it is
    ... that ..." is a leak, not a clean prompt.
    """
    text = str(prompt_text or "").lower()
    if not text:
        return []
    by_id = {spec.id: spec for spec in PATTERN_SPECS}
    leaks: list[dict[str, str]] = []
    for pattern_id in HELD_OUT_PATTERN_IDS:
        spec = by_id.get(pattern_id)
        probes: list[str] = [pattern_id]
        if spec is not None:
            probes.append(spec.label)
        probes.extend(HELD_OUT_PLAIN_WORDS.get(pattern_id, ()))
        for probe in probes:
            if probe and probe.lower() in text:
                leaks.append({"pattern": pattern_id, "probe": probe})
    return leaks


#: Section 5.5 substitutes: a pass that trades "rather than" for these has not
#: removed the tic, so they are counted alongside it.
SUBSTITUTE_PATTERNS: dict[str, str] = {
    "instead_of": r"\binstead of\b",
    "as_opposed_to": r"\bas opposed to\b",
}
_SUBSTITUTE_COMPILED = {
    name: re.compile(pattern, re.IGNORECASE)
    for name, pattern in SUBSTITUTE_PATTERNS.items()
}

#: Phase 1g section 6.3: compiled member patterns of the contrast family.  The
#: family total below merges overlapping spans, so a phrase that belongs to two
#: members is counted once.
_CONTRAST_MEMBER_COMPILED: dict[str, tuple[re.Pattern[str], ...]] = {
    name: tuple(re.compile(pattern, re.IGNORECASE) for pattern in patterns)
    for name, patterns in CONTRAST_FAMILY_MEMBERS.items()
}


def contrast_family_member_counts(text: str) -> dict[str, int]:
    """Per-member counts of the contrast family (diagnostics/reporting)."""
    return {
        name: _count_merged_matches(str(text or ""), patterns)
        for name, patterns in _CONTRAST_MEMBER_COMPILED.items()
    }


def contrast_family_counts(text: str) -> dict[str, Any]:
    """The contrast family (Phase 1g section 6.3) as ONE pattern.

    Returns {"total": merged-span count, "members": {member: count}}.  The
    total counts overlapping member spans once, and every member counts as the
    same occurrence, so a rewrite that trades "rather than" for ", not" leaves
    the total unchanged.
    """
    value = str(text or "")
    spans: list[tuple[int, int]] = []
    for patterns in _CONTRAST_MEMBER_COMPILED.values():
        for pattern in patterns:
            for match in pattern.finditer(value):
                spans.append((match.start(), match.end()))
    total = 0
    if spans:
        spans.sort()
        total = 1
        current_end = spans[0][1]
        for start, end in spans[1:]:
            if start >= current_end:
                total += 1
                current_end = end
            elif end > current_end:
                current_end = end
    return {"total": total, "members": contrast_family_member_counts(value)}


def substitute_counts(text: str) -> dict[str, int]:
    """Count the 'rather than' substitutes of section 5.5 in a text."""
    return {
        name: len(regex.findall(str(text or "")))
        for name, regex in _SUBSTITUTE_COMPILED.items()
    }


def contrast_family_trade(before: str, after: str) -> tuple[bool, str]:
    """Whether a rewrite moved contrast-family occurrences between members.

    Phase 1h section 5.3 (J16): a rewrite that swaps "rather than" for ", not"
    (or "instead of"/"as opposed to") has not removed the tic. The style pass
    rejected only two substitutes; it now scores the merged family and rejects:

    * a rewrite that adds a family occurrence; and
    * a rewrite whose family total is unchanged while the member composition
      changed -- a member-to-member move.

    A rewrite that reduces the family total, or leaves it unchanged without
    changing the members, is not a trade (the caller still judges the rest).
    """
    left = contrast_family_counts(before)
    right = contrast_family_counts(after)
    if right["total"] > left["total"]:
        return True, "contrast_family_trade: the rewrite added a contrast-family occurrence"
    if (
        left["total"] > 0
        and right["total"] == left["total"]
        and right["members"] != left["members"]
    ):
        return True, (
            "contrast_family_trade: the rewrite moved the contrast family "
            "from one member to another ("
            + str(left["members"])
            + " -> "
            + str(right["members"])
            + ")"
        )
    return False, ""


def sentence_strong_pattern_hits(sentence: str) -> dict[str, int]:
    """Counts of the sentence-scoped strong patterns in one sentence."""
    text = str(sentence or "")
    return {
        "t_contrast_family": int(contrast_family_counts(text)["total"]),
        "t_license_claims": int(
            bool(_LICENSE_RE.search(text) and _LICENSE_CONTEXT_RE.search(text))
        ),
        "t_not_x_it_is_y": _count_merged_matches(text, _T_NOT_X_COMPILED),
        "t_paper_self_reference": _count_phrase_matches(
            text, _COMPILED_PHRASES["t_paper_self_reference"]
        ),
        "t_plainly_honest": _count_phrase_matches(text, _PLAINLY_HONEST_RE),
    }


def paragraph_strong_pattern_positions(
    sentences: Sequence[str],
) -> list[dict[str, Any]]:
    """Strong-pattern occurrences for an already-split list of plain sentences.

    Returns one record per offending sentence, in sentence order:
    {"sentence_index", "sentence", "patterns": [ids], "hits": {id: count}}.
    Paragraph-scoped patterns (a staged opening sentence, a one-line closer) are
    attributed to the sentence they describe.
    """
    records: list[dict[str, Any]] = []
    for index, sentence in enumerate(sentences):
        hits = {
            pattern_id: count
            for pattern_id, count in sentence_strong_pattern_hits(sentence).items()
            if count
        }
        if len(sentences) >= 2:
            if index == 0 and (
                _is_short_without_evidence(sentence, 8)
                and not _STAGED_OPENER_EXCLUDE_RE.match(sentence)
                and not sentence.rstrip().endswith(":")
            ):
                hits["t_staged_opener"] = hits.get("t_staged_opener", 0) + 1
            if (
                index == len(sentences) - 1
                and _is_short_without_evidence(sentence, 10)
                and not _COLON_LIST_RE.search(sentence)
            ):
                hits["h02_one_line_closers"] = hits.get("h02_one_line_closers", 0) + 1
        if hits:
            records.append(
                {
                    "sentence_index": index,
                    "sentence": sentence,
                    "patterns": sorted(hits),
                    "hits": hits,
                }
            )
    return records


def strong_pattern_sentences(paragraph: str) -> list[dict[str, Any]]:
    """Every sentence of a paragraph that carries a section 5.4 strong pattern."""
    sentences = [
        sentence
        for sentence in split_sentences(_clean_prose_for_stats(paragraph))
        if sentence_word_count(sentence) > 0
    ]
    return paragraph_strong_pattern_positions(sentences)




def strong_pattern_rates(profile: dict[str, Any]) -> dict[str, float]:
    """Per-1,000-word rate of each strong pattern in a paper profile."""
    return {
        pattern_id: float(
            (profile.get("patterns") or {}).get(pattern_id, {}).get(
                "rate_per_1000", 0.0
            )
        )
        for pattern_id in STRONG_PATTERN_IDS
    }

_LIMITATION_RE = re.compile(
    r"\blimitation(?:s)?\b|\bcaveat(?:s)?\b|\bwe cannot\b|\bcannot be\b|"
    r"\bcannot rule out\b|\bdoes not rule out\b|\bdo not rule out\b|"
    r"\bnot identified\b|\bshould be interpreted with caution\b|"
    r"\bcaution in interpreting\b|\bunmeasured confounding\b|"
    r"\bobservational design\b|\bnot randomly assigned\b|"
    r"\bno causal claim\b|\bcausal claims? (?:are|is) (?:not|limited)\b|"
    r"\bsuppressed\b|\bdid not execute\b|\bfailed to execute\b|"
    r"\bfailed to run\b|\bcould not be estimated\b|\bnot estimable\b|"
    r"\brestricted to\b|\bnot representative\b|\bgeneraliz(?:e|ability)\b|"
    r"\bsingle (?:dataset|cohort|sample)\b|\bonly one (?:dataset|cohort)\b|"
    r"\bdoes not establish\b|\bdoes not identify\b|\bmay not generalize\b|"
    r"\bwe do not claim\b|\bno weights? (?:is|was|are|were) applied\b",
    re.IGNORECASE,
)

#: Heading vocabulary used to split PDF body text into sections.
_SECTION_HEADINGS: tuple[str, ...] = (
    "abstract",
    "introduction",
    "introduction and rationale",
    "background",
    "prior literature",
    "review of literature",
    "literature review",
    "related work",
    "theoretical framework",
    "conceptual framework",
    "framework",
    "method",
    "methods",
    "methodology",
    "materials and methods",
    "data",
    "data and methods",
    "data and measures",
    "measures",
    "variables",
    "analytic strategy",
    "analysis",
    "analysis strategy",
    "results",
    "findings",
    "discussion",
    "discussion and conclusion",
    "discussion and conclusions",
    "limitations",
    "limitations and future directions",
    "conclusion",
    "conclusions",
    "conclusion and future directions",
    "implications",
    "future directions",
    "references",
    "bibliography",
    "literature cited",
    "works cited",
    "appendix",
    "appendices",
    "relevant literature",
    "research context",
    "context",
    "participants",
    "procedure",
    "data collection",
    "analytic approach",
    "methods and data",
    "data and sample",
    "sample",
    "measures and data",
    "variables and measures",
    "estimation strategy",
    "findings and discussion",
    "discussion and implications",
    "implications for practice",
    "conclusions and implications",
    "study limitations",
    "future research",
)
_SECTION_HEADING_SET = frozenset(_SECTION_HEADINGS)
_SECTION_HEADING_RE = re.compile(
    r"^(?:(?:(?:\d+|[IVX]+)\.?\s+)|(?:\d+\.\d+\.?\s+))?"
    r"([A-Za-z][A-Za-z ,&'\u2019-]{1,60})$"
)
_REFERENCES_HEADING_RE = re.compile(
    r"^(?:references|bibliography|literature cited|works cited)$", re.IGNORECASE
)
_RUNNING_LINE_CUTOFF = 0.3


def _normalise_heading(line: str) -> str | None:
    """Return the canonical heading token for a PDF line, else None."""
    stripped = line.strip().rstrip(":").strip()
    if not stripped or len(stripped) > 64:
        return None
    match = _SECTION_HEADING_RE.match(stripped)
    if not match:
        return None
    candidate = re.sub(r"\s+", " ", match.group(1)).strip().lower()
    if candidate in _SECTION_HEADING_SET:
        return candidate
    return None


# ---------------------------------------------------------------------------
# Text extraction: PDF
# ---------------------------------------------------------------------------

_HEADING_LINE_MARKER = "@@HEAD@@"


@dataclass(frozen=True)
class _PdfLine:
    """One rendered text line with its layout box and font information."""

    x0: float
    y0: float
    y1: float
    text: str
    block_index: int
    size: float = 0.0
    bold: bool = False


def _read_pdf_lines(path: str) -> list[list[_PdfLine]]:
    """Read per-page text lines with layout boxes (PyMuPDF) or plain text."""
    pymupdf_module: Any = None
    try:
        import pymupdf as pymupdf_module  # type: ignore[import-untyped]
    except ImportError:  # pragma: no cover - environment fallback
        try:
            import fitz as pymupdf_module  # type: ignore[import-untyped,no-redef]
        except ImportError:
            pymupdf_module = None
    if pymupdf_module is not None:
        try:
            doc = pymupdf_module.open(path)
            pages: list[list[_PdfLine]] = []
            try:
                for page in doc:
                    layout = page.get_text("dict")
                    lines: list[_PdfLine] = []
                    for block_index, block in enumerate(layout.get("blocks") or []):
                        if block.get("type") != 0:
                            continue
                        for line in block.get("lines") or []:
                            spans = line.get("spans") or []
                            text = "".join(
                                span.get("text", "") for span in spans
                            ).strip()
                            if not text:
                                continue
                            bbox = line.get("bbox") or (0.0, 0.0, 0.0, 0.0)
                            size = max(
                                (float(span.get("size") or 0.0) for span in spans),
                                default=0.0,
                            )
                            bold = any(
                                "bold" in str(span.get("font") or "").lower()
                                or (int(span.get("flags") or 0) & 16)
                                for span in spans
                            )
                            lines.append(
                                _PdfLine(
                                    float(bbox[0]),
                                    float(bbox[1]),
                                    float(bbox[3]),
                                    text,
                                    int(block_index),
                                    size,
                                    bold,
                                )
                            )
                    pages.append(lines)
            finally:
                doc.close()
            return pages
        except Exception:  # noqa: BLE001 - fall back to pdftotext
            pymupdf_module = None
    try:
        completed = subprocess.run(
            ["pdftotext", path, "-"], check=True, capture_output=True, text=True
        )
    except (OSError, subprocess.CalledProcessError) as exc:  # pragma: no cover
        raise RuntimeError(
            "cannot extract PDF text from " + path + ": " + str(exc)
        ) from exc
    fallback_pages: list[list[_PdfLine]] = []
    for page_text in completed.stdout.split("\f"):
        fallback_pages.append(
            [
                _PdfLine(0.0, 0.0, 0.0, line.strip(), 0)
                for line in page_text.splitlines()
                if line.strip()
            ]
        )
    return fallback_pages


def _line_key(line: _PdfLine) -> str:
    return re.sub(r"\s+", " ", line.text).strip().lower()


def _drop_running_lines(pages: list[list[_PdfLine]]) -> list[list[_PdfLine]]:
    """Drop page numbers and lines repeated on many pages (running heads)."""
    counts: dict[str, int] = {}
    for lines in pages:
        seen: set[str] = set()
        for line in lines:
            key = _line_key(line)
            if not key or key in seen:
                continue
            seen.add(key)
            counts[key] = counts.get(key, 0) + 1
    n_pages = max(1, len(pages))
    repeated = {
        key
        for key, count in counts.items()
        if count >= max(3, round(n_pages * _RUNNING_LINE_CUTOFF)) and len(key) < 120
    }
    cleaned: list[list[_PdfLine]] = []
    for lines in pages:
        kept: list[_PdfLine] = []
        for line in lines:
            key = _line_key(line)
            if not key:
                continue
            if key in repeated:
                continue
            if re.fullmatch(r"[\divxlcdm]{1,6}", key):
                continue
            kept.append(line)
        cleaned.append(kept)
    return cleaned


def _cut_front_matter(pages: list[list[_PdfLine]]) -> list[list[_PdfLine]]:
    """Drop the title page front matter: metadata, title, authors, abstract.

    Two rules, applied in order:

    1. If an 'Abstract' heading exists in the first three pages, the body
       starts there (apa7 manuscripts put the title page first).
    2. Otherwise (journal PDFs often print no Abstract heading), drop lines on
       the first page until the first long, body-sized, non-bold prose line:
       that is where the article text begins. Metadata lines typed smaller or
       larger than the body font, and bold title/author lines, are dropped.

    Losing a cover-page abstract from the *PDF* profile is deliberate: the
    calibration compares the same body-only extractor on both corpora, and the
    style-report profiles the .tex source (which includes the abstract).
    """
    for page_index, lines in enumerate(pages[:3]):
        for line_index, line in enumerate(lines):
            if _line_key(line) in {"abstract", "abstract:"}:
                return [lines[line_index:]] + pages[page_index + 1 :]
    if not pages:
        return pages
    first_page = pages[0]
    sizes = [line.size for line in first_page if line.size > 0 and len(line.text) > 40]
    page_body_size = statistics.median(sizes) if sizes else 0.0
    keep_from = 0
    for index, line in enumerate(first_page):
        if (
            len(line.text) > 40
            and not line.bold
            and page_body_size > 0
            and abs(line.size - page_body_size) <= 0.6
        ):
            keep_from = index
            break
    kept: list[_PdfLine] = []
    for line in first_page[keep_from:]:
        if (
            page_body_size > 0
            and line.size > 0
            and (
                line.size < page_body_size - 1.5
                or line.size > page_body_size + 2.0
            )
        ):
            continue
        kept.append(line)
    return [kept] + pages[1:]


def _column_baselines(lines: Sequence[_PdfLine]) -> list[float]:
    """Cluster left edges into column body margins (returns sorted baselines)."""
    values = sorted({round(line.x0, 1) for line in lines if len(line.text) > 12})
    if not values:
        return [0.0]
    baselines = [values[0]]
    for value in values[1:]:
        if value - baselines[-1] > 40.0:
            baselines.append(value)
    return baselines


def _median_line_gap(lines: Sequence[_PdfLine]) -> float:
    gaps: list[float] = []
    for previous, current in itertools.pairwise(lines):
        gap = current.y0 - previous.y1
        if 0.0 < gap < 60.0:
            gaps.append(gap)
    if not gaps:
        return 0.0
    return statistics.median(gaps)


def _body_font_size(lines: Sequence[_PdfLine]) -> float:
    sizes = [line.size for line in lines if line.size > 0 and len(line.text) > 25]
    if not sizes:
        return 0.0
    return statistics.median(sizes)


def _line_is_heading(line: _PdfLine, body_size: float) -> bool:
    """True when the line is a section heading rather than body prose.

    Known heading vocabulary always counts. Otherwise a short line set larger
    than the body font, or a short bold line, is a heading; this catches the
    journal subsections and run-in titles that a vocabulary list misses.
    """
    text = line.text.strip()
    if not text:
        return False
    if _normalise_heading(text) is not None:
        return True
    words = len(text.split())
    if words > 14 or text.endswith((",", ";", ":")):
        return False
    if body_size > 0 and line.size > body_size + 0.5:
        return True
    if line.bold and words <= 12 and not text.rstrip().endswith("."):
        return True
    return bool(
        line.bold
        and words <= 10
        and text.rstrip().endswith(".")
        and text[:1].isupper()
    )


def _page_paragraphs(
    lines: Sequence[_PdfLine], body_size: float
) -> list[tuple[bool, str]]:
    """Reconstruct paragraphs; returns (is_heading, text) blocks.

    A new paragraph starts when a line is indented past its column margin, when
    the vertical gap exceeds the page's median line gap, when the page layout
    jumps backwards (new column), or at a heading. A line ending in a hyphen
    joins the next lowercase line without a space (PDF hyphenation).
    """
    if not lines:
        return []
    baselines = _column_baselines(lines)
    median_gap = _median_line_gap(lines)
    blocks: list[tuple[bool, str]] = []
    buffer = ""

    def flush() -> None:
        nonlocal buffer
        text = re.sub(r"\s+", " ", buffer).strip()
        if text:
            blocks.append((False, text))
        buffer = ""

    previous: _PdfLine | None = None
    for line in lines:
        text = line.text.strip()
        if not text:
            continue
        heading = _line_is_heading(line, body_size)
        if heading:
            flush()
            heading_text = re.sub(r"\s+", " ", text).strip()
            if blocks and blocks[-1][0]:
                blocks[-1] = (True, blocks[-1][1] + " " + heading_text)
            else:
                blocks.append((True, heading_text))
            previous = line
            continue
        new_paragraph = False
        if not buffer:
            new_paragraph = False
        elif previous is not None:
            if line.y0 < previous.y1 - 2.0:
                new_paragraph = True
            else:
                baseline = min(baselines, key=lambda value: abs(value - line.x0))
                if line.x0 - baseline > 8.0 or (
                    median_gap > 0
                    and (line.y0 - previous.y1) > 1.35 * median_gap + 2.0
                ):
                    new_paragraph = True
        if new_paragraph:
            flush()
        if buffer:
            if buffer.endswith("-") and text[:1].islower():
                buffer = buffer[:-1] + text
            else:
                buffer = buffer + " " + text
        else:
            buffer = text
        previous = line
    flush()
    return blocks


def _join_pages(page_blocks: list[list[tuple[bool, str]]]) -> str:
    """Join pages into raw text; headings keep their marker for the splitter."""
    blocks: list[str] = []
    previous_prose = ""
    for page_index, page in enumerate(page_blocks):
        prose_seen_on_page = False
        for index, (is_heading, text) in enumerate(page):
            if is_heading:
                blocks.append(_HEADING_LINE_MARKER + text)
                previous_prose = ""
                continue
            if (
                page_index > 0
                and index == 0
                and not prose_seen_on_page
                and blocks
                and previous_prose
                and previous_prose.rstrip()[-1:] not in ".!?:"
                and text[:1].islower()
            ):
                blocks[-1] = blocks[-1] + " " + text
                previous_prose = blocks[-1]
                prose_seen_on_page = True
                continue
            blocks.append(text)
            previous_prose = text
            prose_seen_on_page = True
    return "\n\n".join(block for block in blocks if block.strip())


_METADATA_LINE_RE = re.compile(
    r"^(?:\d{6,}|doi[: ]|https?://|\u00a9|article reuse|received|accepted|"
    r"published|vol\.?\s*\d|copyright|all rights reserved|correspondence|"
    r"e-?mail|keywords?\b|key words\b)",
    re.IGNORECASE,
)


def _clean_pdf_text(text: str) -> str:
    lines: list[str] = []
    for line in text.splitlines():
        if _METADATA_LINE_RE.match(line.strip()):
            continue
        lines.append(line)
    return "\n".join(lines)


def _cut_references(raw: str) -> str:
    """Cut the reference list: the first References-type heading in the last half.

    Heading blocks produced by _join_pages carry _HEADING_LINE_MARKER; strip it
    before matching.  Without that, a PDF's reference list was never cut and its
    entries were counted as prose (the I8 defect: dashes in the reference list).
    """
    lines = raw.splitlines()
    candidates = [
        index
        for index, line in enumerate(lines)
        if _is_references_heading(line) and index > len(lines) * 0.5
    ]
    if not candidates:
        return raw
    return "\n".join(lines[: candidates[0]])


def _is_references_heading(line: str) -> bool:
    stripped = str(line or "").strip()
    if stripped.startswith(_HEADING_LINE_MARKER):
        stripped = stripped[len(_HEADING_LINE_MARKER) :].strip()
    return bool(_REFERENCES_HEADING_RE.match(stripped.rstrip(":").strip()))


def _split_heading_sections(raw: str) -> tuple[str, list[dict[str, str]]]:
    """Split body text into heading sections; return (prose_text, sections)."""
    lines = raw.splitlines()
    sections: list[dict[str, str]] = []
    current_heading = ""
    current_lines: list[str] = []
    preamble_lines: list[str] = []

    def flush() -> None:
        nonlocal current_lines, current_heading
        body = "\n".join(current_lines).strip()
        if current_heading or body:
            sections.append({"heading": current_heading, "text": body})
        current_lines = []

    for line in lines:
        stripped = line.strip()
        if stripped.startswith(_HEADING_LINE_MARKER):
            flush()
            heading_text = stripped[len(_HEADING_LINE_MARKER) :].strip()
            canonical = _normalise_heading(heading_text)
            current_heading = canonical or heading_text.lower()
            continue
        heading = _normalise_heading(line)
        if heading is not None:
            flush()
            current_heading = heading
        elif current_heading:
            current_lines.append(line)
        else:
            preamble_lines.append(line)
    flush()

    parts: list[str] = []
    preamble = "\n".join(preamble_lines).strip()
    if preamble:
        parts.append(preamble)
    for section in sections:
        if section["text"].strip():
            parts.append(section["text"])
    return "\n\n".join(parts), sections


_TABLE_CAPTION_RE = re.compile(r"^Table\s+\d+$", re.IGNORECASE)
_TABLE_NOTE_RE = re.compile(r"^Note\.", re.IGNORECASE)
_TABLE_NOTE_ANY_RE = re.compile(r"Note\.", re.IGNORECASE)
_FIGURE_CAPTION_RE = re.compile(r"^Figure\s+\d+$", re.IGNORECASE)
#: Every generated figure note ends with the sample clause "sample: ... (n = N)".
#: That is the end of the figure float's generated text.
_FIGURE_NOTE_END_RE = re.compile(r"sample\s*:", re.IGNORECASE)


def _drop_table_blocks(
    page_blocks: list[list[tuple[bool, str]]],
) -> list[list[tuple[bool, str]]]:
    """Drop display floats from reconstructed PDF blocks (Phase 1g section 6.2).

    The "before" medium is the Writer-stage render, which has no assembled
    displays; the "after" medium is the released PDF, which does.  Display text
    must not enter the prose measurement, so both floats are dropped:

    * a table caption is a heading block "Table N"; the float ends at the block
      that starts "Note." (APA table note), dropped with the float.  Table cells
      are display text, not prose: an empty cell is often an em dash, and
      counting those dashes as prose was the I8 defect.  The caption/title
      blocks must not become section headings either, or h24_heading_repeat
      would fire on a table title;
    * a figure caption is a heading block "Figure N"; the generated note ends
      with the sample clause "sample: ... (n = N)", so the float ends at the
      first block containing "sample:" and ")".  If that block is not found
      within 8 blocks (a hand-made or wrapped note), the float ends there and
      the remaining blocks are kept, so body prose is never swallowed.

    Long tables continue across page breaks until their note.  A figure float
    does not continue across a page break.
    """
    def prose_like(text: str) -> bool:
        """A block that reads as body prose, not as a table cell/row."""
        value = text.strip()
        if len(value) < 40:
            return False
        if not re.search(r"[.!?]\W*$", value):
            return False
        return len(value.split()) >= 6

    def display_fragment(text: str) -> bool:
        """A figure label/axis/legend fragment (no sentence-final punctuation)."""
        value = text.strip()
        if not value:
            return True
        return not bool(re.search(r"[.!?]\W*$", value))

    cleaned: list[list[tuple[bool, str]]] = []
    mode: str | None = None
    consumed = 0
    for page in page_blocks:
        new_page: list[tuple[bool, str]] = []
        for is_heading, text in page:
            stripped = str(text or "").strip()
            if mode == "figure":
                consumed += 1
                if _TABLE_NOTE_ANY_RE.search(stripped) or (
                    _FIGURE_NOTE_END_RE.search(stripped) and ")" in stripped
                ):
                    mode = None
                    continue
                if consumed > 8:
                    mode = None
                    new_page.append((is_heading, text))
                continue
            if mode == "table":
                consumed += 1
                # A table note can be merged into the last cell/row block; when
                # "Note." appears anywhere the whole block is display text.
                if _TABLE_NOTE_ANY_RE.search(stripped):
                    mode = None
                    continue
                if not is_heading and prose_like(stripped):
                    mode = None
                    new_page.append((is_heading, text))
                    continue
                if is_heading and " " in stripped and _normalise_heading(stripped) is not None:
                    mode = None
                    new_page.append((is_heading, text))
                    continue
                if consumed > 120:
                    mode = None
                    new_page.append((is_heading, text))
                continue
            if is_heading and _TABLE_CAPTION_RE.match(stripped):
                mode = "table"
                consumed = 0
                continue
            if is_heading and _FIGURE_CAPTION_RE.match(stripped):
                # The caption sits below the figure in APA; drop the labels,
                # ticks and legend fragments that precede it on this page.
                while (
                    new_page
                    and not new_page[-1][0]
                    and display_fragment(new_page[-1][1])
                ):
                    new_page.pop()
                mode = "figure"
                consumed = 0
                continue
            new_page.append((is_heading, text))
        if mode == "figure":
            mode = None
        cleaned.append(new_page)
    return cleaned


def extract_pdf(path: str) -> dict[str, Any]:
    """Extract body prose and sections from a PDF.

    Returns a dict with label, source, text, sections and n_pages. References,
    the title page front matter, running heads, page numbers, heading lines and
    table floats are excluded from the prose (Phase 1g section 6.2: one medium,
    table cells and the reference list out of the prose patterns).  Sections
    are heuristic (heading vocabulary and typography); exact section structure
    comes from LaTeX sources.
    """
    pages = _read_pdf_lines(path)
    pages = _drop_running_lines(pages)
    pages = _cut_front_matter(pages)
    all_sizes = [
        line.size for lines in pages for line in lines if line.size > 0 and len(line.text) > 25
    ]
    body_size = statistics.median(all_sizes) if all_sizes else 0.0
    page_blocks = [_page_paragraphs(lines, body_size) for lines in pages]
    page_blocks = _drop_table_blocks(page_blocks)
    raw = _join_pages(page_blocks)
    raw = _clean_pdf_text(raw)
    raw = _cut_references(raw)
    prose, sections = _split_heading_sections(raw)
    return {
        "label": os.path.basename(path),
        "source": path,
        "text": prose,
        "sections": sections,
        "n_pages": len(pages),
    }


# ---------------------------------------------------------------------------
# Text extraction: LaTeX
# ---------------------------------------------------------------------------

_TEX_FLOAT_ENVS = (
    "figure", "figure*", "table", "table*", "longtable", "tabular",
    "tabular*", "equation", "equation*", "align", "align*", "eqnarray",
    "eqnarray*", "displaymath", "math", "verbatim", "lstlisting", "algorithm",
    "algorithmic", "thebibliography",
)


def _extract_braced(text: str, open_index: int) -> tuple[str, int]:
    """Return (content, index after the matching close brace)."""
    depth = 0
    start = open_index
    index = open_index
    while index < len(text):
        character = text[index]
        if character == "\\":
            index += 2
            continue
        if character == "{":
            depth += 1
            if depth == 1:
                start = index + 1
        elif character == "}":
            depth -= 1
            if depth == 0:
                return text[start:index], index + 1
        index += 1
    return text[start:], len(text)


_TEX_FLOAT_PATTERN = re.compile(
    r"\\begin\{(" + "|".join(re.escape(env) for env in _TEX_FLOAT_ENVS) + r")\}"
    r".*?\\end\{\1\}",
    re.DOTALL,
)


def _strip_tex_floats(tex: str) -> str:
    previous = None
    out = tex
    while previous != out:
        previous = out
        out = _TEX_FLOAT_PATTERN.sub(" ", out)
    return out


_TEX_TEXT_COMMANDS = (
    "emph", "textbf", "textit", "textsc", "texttt", "textrm", "text",
)
_TEX_DROP_COMMANDS = (
    "val", "var", "ref", "label", "textcite", "parencite", "citep", "citet",
    "cite", "autocite", "footcite", "input", "include", "includegraphics",
    "caption", "captionof", "hspace", "vspace", "setlength", "FloatBarrier",
    "abstract", "title", "author", "date", "keywords", "affiliation", "email",
)


def _strip_tex_commands(text: str) -> str:
    """Convert a LaTeX body fragment to plain prose."""
    text = re.sub(r"(?<!\\)%.*$", "", text, flags=re.MULTILINE)
    text = _strip_tex_floats(text)
    text = re.sub(r"\$\$.*?\$\$", " MATH ", text, flags=re.DOTALL)
    text = re.sub(r"\$[^$]*\$", " MATH ", text)
    text = re.sub(r"\\\[.*?\\\]", " MATH ", text, flags=re.DOTALL)
    text = re.sub(r"\\\(.*?\\\)", " MATH ", text, flags=re.DOTALL)
    for command in _TEX_TEXT_COMMANDS:
        pattern = re.compile(r"\\" + command + r"\{")
        while True:
            match = pattern.search(text)
            if not match:
                break
            content, end = _extract_braced(text, match.end() - 1)
            text = text[: match.start()] + content + text[end:]
    for command in _TEX_DROP_COMMANDS:
        pattern = re.compile(r"\\" + command + r"\*?(?:\[[^\]]*\])?\{")
        while True:
            match = pattern.search(text)
            if not match:
                break
            _, end = _extract_braced(text, match.end() - 1)
            text = text[: match.start()] + " " + text[end:]
    text = re.sub(r"\\[A-Za-z]+\*?(?:\[[^\]]*\])?", " ", text)
    text = re.sub(r"\\[^A-Za-z]", " ", text)
    text = text.replace("---", "\u2014").replace("--", "\u2013")
    text = (
        text.replace("\\%", "%")
        .replace("\\&", "&")
        .replace("\\_", "_")
        .replace("\\#", "#")
        .replace("\\$", "$")
        .replace("~", " ")
        .replace("{", " ")
        .replace("}", " ")
    )
    return re.sub(r"[ \t]+", " ", text)


def _tex_balanced_argument(tex: str, command: str) -> str:
    match = re.search(r"\\" + command + r"\*?\{", tex)
    if not match:
        return ""
    content, _ = _extract_braced(tex, match.end() - 1)
    return _strip_tex_commands(content).strip()


_HEADING_MARKER = "\u00b6HEADING\u00b6"


def extract_tex(tex: str) -> dict[str, Any]:
    """Extract body prose and sections from a LaTeX source string.

    Drops the preamble, floats, tables, display math and the bibliography;
    keeps the abstract, headings and body paragraphs. sections carry the exact
    section/subsection heading and their prose.
    """
    document_start = tex.find("\\begin{document}")
    body = (
        tex[document_start + len("\\begin{document}") :]
        if document_start >= 0
        else tex
    )
    cutoff = len(body)
    for marker in ("\\printbibliography", "\\bibliography{", "\\end{document}"):
        index = body.find(marker)
        if 0 <= index < cutoff:
            cutoff = index
    body = body[:cutoff]
    body = body.replace("\\begin{abstract}", " ").replace("\\end{abstract}", " ")

    abstract = _tex_balanced_argument(body, "abstract")
    title = _tex_balanced_argument(body, "title")

    headings: list[tuple[str, str]] = []
    heading_pattern = re.compile(r"\\(section|subsection|subsubsection)\*?\{")

    def _replace_heading(match: re.Match[str]) -> str:
        content, _ = _extract_braced(match.string, match.end() - 1)
        headings.append((match.group(1), _strip_tex_commands(content).strip()))
        return "\n\n" + _HEADING_MARKER + "\n\n"

    marked = heading_pattern.sub(_replace_heading, body)
    marked = _strip_tex_commands(marked)
    blocks = marked.split(_HEADING_MARKER)

    sections: list[dict[str, str]] = []
    if abstract:
        sections.append({"heading": "abstract", "text": abstract})
    preface = blocks[0].strip()
    if preface:
        sections.append({"heading": "preamble", "text": preface})
    for index, block in enumerate(blocks[1:]):
        heading = headings[index][1] if index < len(headings) else ""
        sections.append({"heading": heading, "text": block.strip()})
    prose = "\n\n".join(
        section["text"] for section in sections if section["text"].strip()
    )
    return {
        "label": "paper.tex",
        "source": "paper.tex",
        "text": prose,
        "sections": sections,
        "title": title,
        "abstract": abstract,
    }


def extract_file(path: str) -> dict[str, Any]:
    """Extract a PDF or a LaTeX source; return the extract dict."""
    lowered = path.lower()
    if lowered.endswith(".pdf"):
        return extract_pdf(path)
    if lowered.endswith((".tex", ".latex")):
        with open(path, encoding="utf-8") as handle:
            result = extract_tex(handle.read())
        result["label"] = os.path.basename(path)
        result["source"] = path
        return result
    raise ValueError("unsupported file type: " + path)


# ---------------------------------------------------------------------------
# Profile computation
# ---------------------------------------------------------------------------


def _clean_prose_for_stats(text: str) -> str:
    return re.sub(r"[ \t]+", " ", (text or "").replace("\u00ad", ""))


def _paragraph_sentences(paragraph: str) -> list[str]:
    return split_sentences(_clean_prose_for_stats(paragraph))


def _count_phrase_matches(text: str, regex: re.Pattern[str]) -> int:
    return sum(1 for _ in regex.finditer(text))


def _count_merged_matches(text: str, patterns: Sequence[re.Pattern[str]]) -> int:
    spans: list[tuple[int, int]] = []
    for pattern in patterns:
        for match in pattern.finditer(text):
            spans.append((match.start(), match.end()))
    if not spans:
        return 0
    spans.sort()
    merged = 1
    current_end = spans[0][1]
    for start, end in spans[1:]:
        if start >= current_end:
            merged += 1
            current_end = end
        else:
            current_end = max(current_end, end)
    return merged


_H01_COMPILED: tuple[re.Pattern[str], ...] = tuple(
    re.compile(pattern, re.IGNORECASE)
    for pattern in _PATTERN_BY_ID["h01_not_x_but_y"].phrases
)
_T_NOT_X_COMPILED: tuple[re.Pattern[str], ...] = tuple(
    re.compile(pattern, re.IGNORECASE)
    for pattern in (
        r"\bnot\s+(?:a|an|the)\s+[^.!?;]{1,90};\s*it is\b",
        r"\bnot\s+(?:a|an|the)?\s*[^.!?;]{1,90},\s*and\s+(?:it|this|that)\s+is\s+not\b",
        r"\bnot\s+(?:a|an|the)?\s*[^.!?;]{1,90}\.\s+(?:It is|It is the)\b",
        r"\bis\s+not\s+a\s+(?:finding|claim|result|statement|theory|demonstration)\b[^.!?]{0,120}[;.]\s*(?:it|this)\s+is\b",
        r"\bthe absence of the evidence\b",
    )
)


def is_prose_paragraph(paragraph: str) -> bool:
    """True when a paragraph is running prose, not a table/caption fragment.

    Sentence-length and paragraph-level TIC statistics only count paragraphs of
    at least 8 alphabetic words in which alphabetic words are at least 55% of
    whitespace tokens. Table rows, figure tick labels and page furniture fail
    both tests; ordinary prose passes.
    """
    words = _WORD_RE.findall(paragraph or "")
    if len(words) < 8:
        return False
    tokens = (paragraph or "").split()
    if not tokens or len(words) / len(tokens) < 0.55:
        return False
    first = words[0].lower()
    return first not in {"table", "figure", "note", "keywords", "doi", "source"}


def _is_short_without_evidence(sentence: str, max_words: int) -> bool:
    return (
        sentence_word_count(sentence) <= max_words
        and not _NUMERIC_RE.search(sentence)
        and not _CITATION_RE.search(sentence)
    )


def _count_dash_connectors(text: str) -> int:
    total = 0
    for match in _DASH_RE.finditer(text):
        token = match.group(0)
        if token == "\u2013" and _EN_DASH_RANGE_RE.match(text, match.start()):
            continue
        total += 1
    return total


def _repeated_sentence_stats(sentences: Sequence[str]) -> dict[str, Any]:
    clusters, _ = _similarity_clusters(
        sentences,
        threshold=REPEAT_SENTENCE_JACCARD,
        min_tokens=MIN_REPEAT_TOKENS,
        metric="jaccard",
    )
    repeated = [
        cluster
        for cluster in clusters
        if len(cluster) >= REPEAT_SENTENCE_MIN_OCCURRENCES
    ]
    examples = []
    for cluster in repeated[:10]:
        indexes = sorted(cluster)
        examples.append(
            {
                "count": len(cluster),
                "sentence": re.sub(r"\s+", " ", sentences[indexes[0]]).strip()[:280],
                "positions": indexes[:10],
            }
        )
    return {
        "n_groups": len(repeated),
        "n_sentences_in_groups": sum(len(cluster) for cluster in repeated),
        "threshold_jaccard": REPEAT_SENTENCE_JACCARD,
        "min_occurrences": REPEAT_SENTENCE_MIN_OCCURRENCES,
        "examples": examples,
    }


def _limitation_stats(sections: Sequence[dict[str, str]]) -> dict[str, Any]:
    """Cluster limitation sentences across sections.

    A limitation that appears in more than two sections is the section 4.4
    defect: the same caveat repeated instead of stated once where it arises
    and once in Limitations.
    """
    flagged_sentences: list[tuple[int, str]] = []
    limitations_sections: list[str] = []
    future_sections: list[str] = []
    for index, section in enumerate(sections):
        heading = str(section.get("heading") or "")
        lowered = heading.lower()
        if "limitation" in lowered:
            limitations_sections.append(heading)
        if "future direction" in lowered or "future research" in lowered:
            future_sections.append(heading)
        for paragraph in split_paragraphs(str(section.get("text") or "")):
            if not is_prose_paragraph(paragraph):
                continue
            for sentence in split_sentences(paragraph):
                if _LIMITATION_RE.search(sentence):
                    flagged_sentences.append((index, sentence))

    sentences_only = [sentence for _, sentence in flagged_sentences]
    clusters, _ = _similarity_clusters(
        sentences_only,
        threshold=LIMITATION_JACCARD,
        min_tokens=MIN_REPEAT_TOKENS,
        metric="overlap",
    )
    cluster_sections: list[set[int]] = []
    for members in clusters:
        cluster_sections.append(
            {flagged_sentences[position][0] for position in members}
        )

    heads = [
        str(section.get("heading") or "") or "section-" + str(index)
        for index, section in enumerate(sections)
    ]
    repeated_themes: list[dict[str, Any]] = []
    for cluster, section_indexes in zip(clusters, cluster_sections):
        if len(section_indexes) <= 2:
            continue
        first = flagged_sentences[cluster[0]][1]
        repeated_themes.append(
            {
                "n_sections": len(section_indexes),
                "sections": [heads[i] for i in sorted(section_indexes)],
                "example": re.sub(r"\s+", " ", first).strip()[:280],
                "n_mentions": len(cluster),
            }
        )
    repeated_themes.sort(key=lambda theme: (-theme["n_sections"], theme["example"]))
    return {
        "n_sections": len(sections),
        "n_sections_with_limitation_statement": len(
            {index for index, _ in flagged_sentences}
        ),
        "n_limitation_sentences": len(flagged_sentences),
        "n_repeated_themes_over_two_sections": len(repeated_themes),
        "max_sections_for_one_theme": max(
            (theme["n_sections"] for theme in repeated_themes), default=0
        ),
        "limitations_section_count": len(limitations_sections),
        "limitations_section_headings": limitations_sections,
        "future_directions_section_count": len(future_sections),
        "future_directions_section_headings": future_sections,
        "repeated_themes": repeated_themes[:10],
        "similarity_metric": "token overlap coefficient",
        "similarity_threshold": LIMITATION_JACCARD,
    }


def _sentence_length_stats(sentences: Sequence[str]) -> dict[str, float]:
    lengths = [sentence_word_count(sentence) for sentence in sentences]
    lengths = [length for length in lengths if length > 0]
    if not lengths:
        return {
            "n_sentences": 0,
            "mean": 0.0,
            "sd": 0.0,
            "p90": 0.0,
            "short_share": 0.0,
            "long_share": 0.0,
        }
    mean = statistics.fmean(lengths)
    sd = statistics.stdev(lengths) if len(lengths) > 1 else 0.0
    ordered = sorted(lengths)
    p90 = ordered[min(len(ordered) - 1, round(0.9 * (len(ordered) - 1)))]
    return {
        "n_sentences": len(lengths),
        "mean": round(mean, 4),
        "sd": round(sd, 4),
        "p90": float(p90),
        "short_share": round(
            sum(1 for length in lengths if length < 8) / len(lengths), 4
        ),
        "long_share": round(
            sum(1 for length in lengths if length > 35) / len(lengths), 4
        ),
    }


def _heading_repeat_count(sections: Sequence[dict[str, str]]) -> int:
    count = 0
    for section in sections:
        heading = str(section.get("heading") or "").strip()
        if not heading or heading.lower() in {"abstract", "preamble", "references"}:
            continue
        heading_words = _content_words(heading)
        if not heading_words:
            continue
        paragraphs = split_paragraphs(str(section.get("text") or ""))
        if not paragraphs:
            continue
        first_sentences = split_sentences(paragraphs[0])
        if not first_sentences:
            continue
        first = first_sentences[0]
        if sentence_word_count(first) > 14:
            continue
        sentence_words = _content_words(first)
        if not sentence_words:
            continue
        if len(heading_words & sentence_words) / len(heading_words) >= 0.5:
            count += 1
    return count


def paper_profile(
    text: str,
    *,
    sections: Sequence[dict[str, str]] | None = None,
    label: str = "",
) -> dict[str, Any]:
    """Profile body prose; returns a JSON-able dict.

    text must be prose only (references excluded; heading lines removed).
    sections supplies section structure for the limitation and heading
    detectors; if omitted, the whole text is one unnamed section.
    """
    prose = _clean_prose_for_stats(text or "")
    paragraphs = split_paragraphs(prose)
    prose_paragraphs = [
        paragraph for paragraph in paragraphs if is_prose_paragraph(paragraph)
    ]
    n_words = count_words(prose)
    if sections is None:
        sections = [{"heading": "", "text": prose}]
    sections = [
        {
            "heading": str(section.get("heading") or ""),
            "text": str(section.get("text") or ""),
        }
        for section in sections
    ]
    sentences: list[str] = []
    for paragraph in prose_paragraphs:
        sentences.extend(_paragraph_sentences(paragraph))
    sentences = [sentence for sentence in sentences if sentence_word_count(sentence) > 0]

    counts: dict[str, int] = {spec.id: 0 for spec in PATTERN_SPECS}

    for pattern_id, regex in _COMPILED_PHRASES.items():
        counts[pattern_id] = _count_phrase_matches(prose, regex)
    counts["h01_not_x_but_y"] = _count_merged_matches(prose, _H01_COMPILED)
    counts["t_not_x_it_is_y"] = _count_merged_matches(prose, _T_NOT_X_COMPILED)
    # Phase 1g section 6.3: the contrast family is counted as one merged
    # pattern; per-member counts are diagnostics only.
    contrast_family = contrast_family_counts(prose)
    counts["t_contrast_family"] = int(contrast_family["total"])

    for paragraph in prose_paragraphs:
        paragraph_sentences = _paragraph_sentences(paragraph)
        if len(paragraph_sentences) >= 2:
            last = paragraph_sentences[-1]
            if _is_short_without_evidence(last, 10) and not _COLON_LIST_RE.search(last):
                counts["h02_one_line_closers"] += 1
            first = paragraph_sentences[0]
            if (
                _is_short_without_evidence(first, 8)
                and not _STAGED_OPENER_EXCLUDE_RE.match(first)
                and not first.rstrip().endswith(":")
            ):
                counts["t_staged_opener"] += 1
        if len(_RATHER_THAN_RE.findall(paragraph)) > 1:
            counts["t_rather_than_excess"] += 1

    counts["h06_forced_triads"] = len(_TRIAD_RE.findall(prose.lower()))

    runs = 0
    run_length = 1
    previous_start = None
    for sentence in sentences:
        match = _SENTENCE_START_RE.match(sentence.strip())
        start = match.group(0).lower() if match else None
        if (
            start is not None
            and start == previous_start
            and start not in _STOPWORDS
            and len(start) > 2
        ):
            run_length += 1
        else:
            if run_length >= 3:
                runs += 1
            run_length = 1
            previous_start = start
    if run_length >= 3:
        runs += 1
    counts["h07_repeated_openings"] = runs

    counts["h08_dash_connectors"] = _count_dash_connectors(prose)

    qualifier_phrases = (
        "could potentially",
        "might possibly",
        "might arguably",
        "to be fair",
        "it is also possible",
        "it could be argued",
        "in some cases it may",
        "to some extent",
        "relatively",
        "somewhat",
        "fairly",
    )
    stacked = 0
    for sentence in sentences:
        lowered = sentence.lower()
        if sum(1 for phrase in qualifier_phrases if phrase in lowered) >= 2:
            stacked += 1
    counts["h09_stacked_qualifiers"] = stacked

    counts["h24_heading_repeat"] = _heading_repeat_count(sections)

    for sentence in sentences:
        if _LICENSE_RE.search(sentence) and _LICENSE_CONTEXT_RE.search(sentence):
            counts["t_license_claims"] += 1
    counts["t_rather_than"] = len(_RATHER_THAN_RE.findall(prose))

    for index, sentence in enumerate(sentences):
        if not _WELL_ESTIMATED_RE.search(sentence):
            continue
        window = [sentence]
        if index > 0:
            window.append(sentences[index - 1])
        if index + 1 < len(sentences):
            window.append(sentences[index + 1])
        if not any(_has_equivalence_bound(item) for item in window):
            counts["t_well_estimated_unbounded"] += 1

    counts["t_what_x_rules_out"] = _count_phrase_matches(prose, _RULES_OUT_RE)
    counts["t_plainly_honest"] = _count_phrase_matches(prose, _PLAINLY_HONEST_RE)
    counts["t_informative_rather_than_empty"] = _count_phrase_matches(
        prose, _INFORMATIVE_RATHER_RE
    )
    counts["t_short_dramatic_sentence"] = sum(
        1 for sentence in sentences if _is_short_without_evidence(sentence, 6)
    )

    patterns: dict[str, dict[str, Any]] = {}
    for spec in PATTERN_SPECS:
        count = int(counts.get(spec.id, 0))
        rate = round(1000.0 * count / n_words, 4) if n_words else 0.0
        patterns[spec.id] = {
            "label": spec.label,
            "family": spec.family,
            "humanizer_section": spec.humanizer_section,
            "unit": spec.unit,
            "composite": spec.composite,
            "note": spec.note,
            "count": count,
            "rate_per_1000": rate,
        }

    sentence_stats = _sentence_length_stats(sentences)
    repeated = _repeated_sentence_stats(sentences)
    limitations = _limitation_stats(sections)
    dash_count = patterns["h08_dash_connectors"]["count"]

    return {
        "schema_version": SCHEMA_VERSION,
        "label": label,
        "n_words": n_words,
        "n_sentences": sentence_stats["n_sentences"],
        "n_paragraphs": len(prose_paragraphs),
        "n_sections": len(sections),
        "section_headings": [str(section.get("heading") or "") for section in sections],
        "patterns": patterns,
        "contrast_family": contrast_family,
        "mean_sentence_length": sentence_stats["mean"],
        "sd_sentence_length": sentence_stats["sd"],
        "sentence_length": {
            "mean": sentence_stats["mean"],
            "sd": sentence_stats["sd"],
            "p90": sentence_stats["p90"],
            "short_share": sentence_stats["short_share"],
            "long_share": sentence_stats["long_share"],
        },
        "dash_connectors": {
            "count": dash_count,
            "rate_per_1000": patterns["h08_dash_connectors"]["rate_per_1000"],
        },
        "repeated_sentences": repeated,
        "limitations": limitations,
        "total_pattern_count": int(sum(counts.values())),
        "total_pattern_rate_per_1000": (
            round(1000.0 * sum(counts.values()) / n_words, 4) if n_words else 0.0
        ),
    }


def profile_extracted(extracted: dict[str, Any]) -> dict[str, Any]:
    """Profile an extract_pdf / extract_tex result."""
    return paper_profile(
        str(extracted.get("text") or ""),
        sections=extracted.get("sections"),
        label=str(extracted.get("label") or extracted.get("source") or ""),
    )


def profile_pdf(path: str) -> dict[str, Any]:
    """Extract and profile a PDF."""
    return profile_extracted(extract_pdf(path))


def profile_tex(tex: str) -> dict[str, Any]:
    """Extract and profile a LaTeX source string."""
    return profile_extracted(extract_tex(tex))


def profile_tex_file(path: str) -> dict[str, Any]:
    """Extract and profile a LaTeX file."""
    return profile_extracted(extract_file(path))


# ---------------------------------------------------------------------------
# Composite score against the anchor calibration
# ---------------------------------------------------------------------------


def roc_auc(negative_scores: Sequence[float], positive_scores: Sequence[float]) -> float:
    """Probability a positive scores above a negative (ties count 1/2).

    positive scores are the machine-written papers (expected higher),
    negative the human anchors. Implemented directly (Mann-Whitney U) so the
    calibration is testable without scikit-learn.
    """
    n_pos = len(positive_scores)
    n_neg = len(negative_scores)
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    wins = 0.0
    for positive in positive_scores:
        for negative in negative_scores:
            if positive > negative:
                wins += 1.0
            elif positive == negative:
                wins += 0.5
    return wins / (n_pos * n_neg)


def _pattern_threshold(calibration: dict[str, Any], pattern_id: str) -> float:
    patterns = calibration.get("patterns") or {}
    entry = patterns.get(pattern_id) or {}
    value = entry.get("p90_per_1000")
    if value is None:
        return 0.0
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def strong_pattern_limit_per_1000(
    calibration: dict[str, Any], pattern_id: str
) -> float:
    """The E5 strong-pattern limit for one pattern, Phase 1i K20.

    Two times the anchors' P90; where the P90 is 0 the limit is 0 (the owner's
    rule: no strong pattern above twice its P90, and twice zero is zero), so a
    single occurrence on a zero-P90 pattern is a violation. The old consumer
    skipped zero-P90 patterns entirely, which let "license", "plainly"/"honest"
    and the paper-self-reference patterns through.
    """
    p90 = _pattern_threshold(calibration, pattern_id)
    return 2.0 * p90 if p90 > 0 else 0.0


def strong_pattern_violations(
    profile: dict[str, Any], calibration: dict[str, Any]
) -> list[dict[str, Any]]:
    """Every strong pattern above its E5 limit, on one measured profile.

    Phase 1i I28/K20: one function is the producer for the E5 second
    condition, so the round baseline, the round records and the report cannot
    disagree about the limit. A rate of exactly 0 never violates a zero limit
    (0 > 0 is false).
    """
    patterns = profile.get("patterns") or {}
    violations: list[dict[str, Any]] = []
    for pattern_id in STRONG_PATTERN_IDS:
        p90 = _pattern_threshold(calibration, pattern_id)
        limit = strong_pattern_limit_per_1000(calibration, pattern_id)
        entry = patterns.get(pattern_id) or {}
        rate = float(entry.get("rate_per_1000") or 0.0)
        if rate > limit:
            violations.append(
                {
                    "pattern": pattern_id,
                    "label": entry.get("label"),
                    "count": int(entry.get("count") or 0),
                    "rate_per_1000": round(rate, 4),
                    "p90_per_1000": round(p90, 4),
                    "limit_per_1000": round(limit, 4),
                    "ratio": round(rate / limit, 4) if limit > 0 else 0.0,
                    "violated": True,
                }
            )
    return violations


def composite_style_score(
    profile: dict[str, Any],
    calibration: dict[str, Any],
) -> dict[str, Any]:
    """Score a profile against anchor P90 thresholds.

    The composite is the mean capped excess ratio over the composite
    patterns::

        composite = mean_p min(cap, max(0, rate_p / max(P90_p, floor) - 1))

    where floor is the numerical floor for patterns whose anchor P90 is zero
    (a zero denominator is undefined; the floor is documented in the
    calibration file and is not a policy threshold). The score is 0 for a
    paper at or below every anchor P90 and rises with the number and size of
    exceeded thresholds. A second, count-based score (number of patterns above
    threshold) is reported for interpretation.
    """
    patterns = profile.get("patterns") or {}
    pattern_ids = list(calibration.get("composite", {}).get("patterns") or [])
    if not pattern_ids:
        pattern_ids = list(_COMPOSITE_PATTERN_IDS)
    floor = float(
        (calibration.get("composite") or {}).get(
            "zero_p90_floor_per_1000", ZERO_P90_FLOOR_PER_1000
        )
    )
    cap = float(
        (calibration.get("composite") or {}).get("excess_cap", COMPOSITE_EXCESS_CAP)
    )
    excesses: list[float] = []
    over: list[dict[str, Any]] = []
    for pattern_id in pattern_ids:
        entry = patterns.get(pattern_id) or {}
        rate = float(entry.get("rate_per_1000") or 0.0)
        p90 = _pattern_threshold(calibration, pattern_id)
        threshold = max(p90, floor) if p90 <= 0 else p90
        ratio = rate / threshold if threshold > 0 else 0.0
        excess = min(cap, max(0.0, ratio - 1.0))
        excesses.append(excess)
        if rate > threshold:
            over.append(
                {
                    "pattern": pattern_id,
                    "label": entry.get("label"),
                    "count": entry.get("count"),
                    "rate_per_1000": rate,
                    "p90_per_1000": p90,
                    "ratio": round(ratio, 4),
                }
            )
    composite = round(statistics.fmean(excesses), 4) if excesses else 0.0
    anchors_p90 = (calibration.get("composite") or {}).get("anchors_p90_composite")
    validated = bool((calibration.get("composite") or {}).get("validated", False))
    # Phase 1i K20: the second E5 condition is the shared producer, so a
    # zero-P90 strong pattern is a violation at any positive rate.
    strong_violations = strong_pattern_violations(profile, calibration)
    at_or_below = None
    if isinstance(anchors_p90, (int, float)):
        at_or_below = composite <= float(anchors_p90)
    return {
        "composite": composite,
        "n_patterns_over_threshold": len(over),
        "patterns_over_threshold": over,
        "strong_pattern_violations": strong_violations,
        "n_strong_pattern_violations": len(strong_violations),
        "anchors_p90_composite": anchors_p90,
        "at_or_below_anchors_p90": at_or_below,
        "validated": validated,
        "scoring": {
            "formula": (
                "mean over composite patterns of min(cap, max(0, "
                "rate/max(P90, floor) - 1))"
            ),
            "n_patterns": len(pattern_ids),
            "zero_p90_floor_per_1000": floor,
            "excess_cap": cap,
        },
    }


def measure_pdf_text_style(
    pdf_path: str,
    calibration: dict[str, Any],
    *,
    label: str = "",
) -> dict[str, Any]:
    """Measure one PDF on the calibration's own medium (Phase 1i I28/K21).

    The calibration is on PDF text, so every consumer that reports a prose
    number (the round baseline, runs/phase1i_rounds/.../prose_measurements.json,
    style_pass.json's pdf_text block) measures PDF text through this one
    function: extract_pdf -> paper_profile -> composite_style_score, plus the
    contrast-family rate, every strong pattern with its K20 limit, and every
    held-out pattern's rate. Returns JSON-able data only.
    """
    extracted = extract_pdf(str(pdf_path))
    profile = paper_profile(
        extracted.get("text") or "",
        sections=extracted.get("sections") or [],
        label=str(extracted.get("label") or ""),
    )
    score = composite_style_score(profile, calibration)
    family = (profile.get("patterns") or {}).get("t_contrast_family") or {}
    strong: list[dict[str, Any]] = []
    violations = {
        str(item.get("pattern")): item
        for item in strong_pattern_violations(profile, calibration)
    }
    for pattern_id in STRONG_PATTERN_IDS:
        entry = (profile.get("patterns") or {}).get(pattern_id) or {}
        p90 = _pattern_threshold(calibration, pattern_id)
        limit = strong_pattern_limit_per_1000(calibration, pattern_id)
        rate = float(entry.get("rate_per_1000") or 0.0)
        strong.append(
            {
                "id": pattern_id,
                "rate_per_1000": round(rate, 4),
                "limit_per_1000": round(limit, 4),
                "p90_per_1000": round(p90, 4),
                "count": int(entry.get("count") or 0),
                "violated": pattern_id in violations,
            }
        )
    held_out: dict[str, float] = {}
    for pattern_id in HELD_OUT_PATTERN_IDS:
        entry = (profile.get("patterns") or {}).get(pattern_id) or {}
        held_out[pattern_id] = round(float(entry.get("rate_per_1000") or 0.0), 4)
    return {
        "label": str(label or extracted.get("label") or ""),
        "source": str(pdf_path),
        "medium": "pdf",
        "n_pages": int(extracted.get("n_pages") or 0),
        "words": int(profile.get("n_words") or 0),
        "composite": float(score.get("composite") or 0.0),
        "at_or_below_anchors_p90": score.get("at_or_below_anchors_p90"),
        "anchors_p90_composite": score.get("anchors_p90_composite"),
        "contrast_family_per_1000": round(
            float(family.get("rate_per_1000") or 0.0), 4
        ),
        "contrast_family_count": int(family.get("count") or 0),
        "strong_patterns": strong,
        "strong_pattern_violations": sorted(violations),
        "held_out_patterns_per_1000": held_out,
    }


def load_calibration(path: str) -> dict[str, Any]:
    """Load a calibration JSON written by scripts/prose_style_calibrate.py."""
    with open(path, encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict) or "patterns" not in payload:
        raise ValueError("not a prose-style calibration file: " + path)
    return payload


def profile_warnings(profile: dict[str, Any]) -> list[str]:
    """Human-readable warnings for a profile (used by the CLI and reports)."""
    warnings: list[str] = []
    limitations = profile.get("limitations") or {}
    if limitations.get("limitations_section_count", 0) == 0:
        warnings.append("no Limitations section detected")
    elif limitations.get("limitations_section_count", 0) > 1:
        warnings.append(
            "more than one Limitations section: "
            + str(limitations.get("limitations_section_headings"))
        )
    if limitations.get("future_directions_section_count", 0) > 1:
        warnings.append("more than one Future Directions section")
    if limitations.get("n_repeated_themes_over_two_sections", 0) > 0:
        warnings.append(
            "limitation repeated in >2 sections: "
            + str(limitations.get("max_sections_for_one_theme"))
            + " sections for one theme"
        )
    repeated = profile.get("repeated_sentences") or {}
    if repeated.get("n_groups", 0) > 0:
        warnings.append(
            "repeated sentences (3+ at Jaccard "
            + str(repeated.get("threshold_jaccard"))
            + "): "
            + str(repeated.get("n_groups"))
            + " groups"
        )
    return warnings


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _profile_cli_payload(path: str, calibration_path: str | None) -> dict[str, Any]:
    extracted = extract_file(path)
    profile = profile_extracted(extracted)
    payload: dict[str, Any] = {
        "profile": profile,
        "warnings": profile_warnings(profile),
    }
    if calibration_path:
        payload["score"] = composite_style_score(
            profile, load_calibration(calibration_path)
        )
    return payload


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Deterministic prose-style profile of a paper (PDF or .tex)."
    )
    parser.add_argument("path", help="paper.pdf or paper.tex")
    parser.add_argument(
        "--calibration",
        default=None,
        help="calibration JSON (runs/phase1e_prose_style_calibration.json)",
    )
    parser.add_argument(
        "--out",
        default=None,
        help="also write the JSON payload to this path",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)
    payload = _profile_cli_payload(args.path, args.calibration)
    text = json.dumps(payload, indent=2)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as handle:
            handle.write(text + "\n")
    print(text)
    return 0


if __name__ == "__main__":  # pragma: no cover - CLI entry point
    sys.exit(main())
