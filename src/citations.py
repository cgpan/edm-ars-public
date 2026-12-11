"""Arc P3 — deterministic citation reconciliation and literature-pool depth.

Three problems this module fixes, all found by the Arc P1 linter on real
shipped manuscripts:

1. **Bib drift** (F-E2A-SECTIONWISE-BIB-DRIFT). Journal manuscripts are
   written section by section; each section cites freely, while
   ``references.bib`` came from a separate LLM call that never saw the
   sections. Result: 22 cited keys with no bib entry, rendering as
   ``[?]`` in the PDF.
2. **Fabricated venues**. ``venue`` was never requested from Semantic
   Scholar, so every non-arXiv entry was stamped
   ``@inproceedings ... booktitle = {Proceedings of the Educational Data
   Mining Conference}`` — 29 such entries across shipped papers.
3. **Citation depth**. The ProblemFormulator retrieves ~100 papers and
   persists only the 8-12 the LLM echoes, so manuscripts carry 4-26
   references against venue norms of 15 (EDM) / 47 (JLA) / 54 (JEDM).

Everything above is deterministic: no LLM calls, no network. That is
deliberate — a reference list is a factual artifact, and the generative
path is exactly what produced the fabrications above.

PHASE1D_INSTRUCTIONS.md section 2.4 adds one stage to this module:
verify_and_fix_references. It verifies every reference against public
metadata (certifi TLS, retries, Crossref -> OpenAlex -> S2 -> arXiv) and,
when a reference is genuinely not_found or has a placeholder author, it
rewrites the sentences that cite it (up to two targeted rewrites), then
deletes the sentence and its claim and records the deletion. A transient
failure (HTTP 429/5xx/timeout) is never a reason to edit prose. It never
deletes only a citation token: that is exactly what produced the Phase 1c
fragments (fixture F2). The network transport and the sentence rewriter are
injected, so the whole rule is testable offline.
"""
from __future__ import annotations

import json
import math
import re
import statistics
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Iterable, Optional

# Reuse the linter's extraction primitives so the producer and the
# checker can never disagree about what counts as a citation.
from src.bibliography import (
    build_bibliography,
    enrich_with_crossref,
    format_bibliography_block,
    load_protected_terms,
)
from src.key_validation import _sentence_spans
from src.manuscript_linter import _BIB_ENTRY, _CITE_CMD, cited_keys
from src.reference_resolver import (
    NOT_FOUND,
    RESOLVED,
    UNRESOLVED,
    UNRESOLVED_TRANSIENT,
    Reference,
    Transport,
    make_network_transport,
    parse_bibtex,
    verify_references,
)

# Written verbatim when there is no real literature to cite; pinned by
# tests/test_writer.py (S2-failure path must stay honest, not invent).
# Kept byte-identical to writer._S2_FAILURE_BIB_COMMENT.
S2_FAILURE_BIB_COMMENT = (
    "% Semantic Scholar API was unavailable; citations are placeholders only.\n"
)


# ---------------------------------------------------------------------------
# BibTeX construction from real retrieved metadata
# ---------------------------------------------------------------------------


def sanitize_key(raw_id: str) -> str:
    """BibTeX-safe citation key (``arxiv:2401.1`` -> ``arxiv_2401.1``)."""
    return (raw_id or "unknown").replace(":", "_")


# --- venue classification --------------------------------------------------
#
# F-P5-VENUE-TYPE-MISLABEL: the previous heuristic asked only whether the
# venue string contained one of five journal words, so every journal whose
# title lacks them was stamped ``@inproceedings ... booktitle = {PLoS ONE}``
# and rendered as "In: Proceedings of PLoS ONE." — 23 of 34 @inproceedings
# entries on a shipped manuscript. The cascade below prefers explicit
# metadata (Semantic Scholar ``publicationTypes``), then unambiguous venue
# wording, then the DOI registrant, and falls back to ``@misc`` rather than
# claiming a proceedings that may not exist.

_CONFERENCE_VENUE_RE = re.compile(
    r"(?:\bproceedings\b|\bproc\.|\bconference\b|\bconf\.|\bworkshop\b|"
    r"\bsymposium\b|\bannual meeting\b|\bcongress\b|\bcolloquium\b)",
    re.IGNORECASE,
)
_JOURNAL_VENUE_RE = re.compile(
    r"(?:\bjournal\b|\bjournals\b|(?:^|\s)j\.|\btransactions\b|\breviews?\b|"
    r"\bquarterly\b|\bannals\b|\bbulletin\b|\bletters\b|\bacta\b|"
    r"\barchives\b|\bmagazine\b)",
    re.IGNORECASE,
)

# S2 ``publicationTypes`` values that identify a serial article.
_JOURNAL_PUB_TYPES = frozenset({"journalarticle", "review", "metaanalysis"})
_CONFERENCE_PUB_TYPES = frozenset({"conference"})
_BOOK_PUB_TYPES = frozenset({"book", "booksection"})

# DOI registrants that publish journals only (or effectively only). ACM
# (10.1145), IEEE (10.1109) and ACL (10.18653) are deliberately ABSENT:
# they register both proceedings and journals, so the prefix proves
# nothing and guessing from it is what produced the defect.
_JOURNAL_DOI_PREFIXES = frozenset({
    "10.1001", "10.1002", "10.1016", "10.1017", "10.1037", "10.1057",
    "10.1073", "10.1080", "10.1093", "10.1097", "10.1098", "10.1108",
    "10.1111", "10.1126", "10.1136", "10.1155", "10.1158", "10.1177",
    "10.1186", "10.1207", "10.1371", "10.1590", "10.18608", "10.2307",
    "10.3102", "10.3389", "10.3390", "10.5951",
})
# Nature Portfolio: journals (Scientific Reports, npj *) share 10.1038.
_JOURNAL_DOI_PREFIXES = _JOURNAL_DOI_PREFIXES | {"10.1038"}
# Springer/Kluwer register journals as 10.1007/s… and 10.1023/A…; their
# conference proceedings (LNCS) are ISBN-derived, 10.1007/978-… .
_SPRINGER_JOURNAL_PREFIXES = ("10.1007", "10.1023")


def normalize_doi(raw: Any) -> str:
    """Bare DOI (``10.x/y``) from whatever form the record carries."""
    doi = str(raw or "").strip()
    if not doi:
        return ""
    doi = re.sub(r"^(?:https?://)?(?:dx\.)?doi\.org/", "", doi, flags=re.I)
    doi = re.sub(r"^doi:\s*", "", doi, flags=re.I)
    doi = doi.strip().rstrip(".")
    return doi if doi.lower().startswith("10.") else ""


def _doi_suggests_journal(doi: str) -> bool:
    if not doi:
        return False
    prefix = doi.split("/", 1)[0]
    if prefix in _JOURNAL_DOI_PREFIXES:
        return True
    if prefix in _SPRINGER_JOURNAL_PREFIXES:
        suffix = doi.split("/", 1)[1] if "/" in doi else ""
        # 10.1007/s11162-… journal article; 10.1007/978-3-… book/proceedings.
        return bool(re.match(r"^[sA-Z]\d", suffix))
    return False


def classify_entry(paper: dict) -> tuple[str, str, str]:
    """``(entry_type, venue_field, venue_value)`` for one record.

    Never guesses a proceedings name. When nothing on the record
    identifies the publication channel, the venue is reported verbatim on
    an ``@misc`` entry — naming where the work appeared without asserting
    what kind of thing it is.
    """
    raw_id = str(paper.get("paperId") or "unknown")
    venue = str(paper.get("venue") or "").strip()
    is_arxiv = (
        raw_id.startswith("arxiv:")
        or raw_id.startswith("arxiv_")
        or paper.get("source") == "arxiv"
    )
    if is_arxiv:
        return "misc", "note", "arXiv preprint"
    if not venue:
        # No venue metadata. Never print a bracketed placeholder (owner rule:
        # the bibliography never prints a placeholder); an @misc entry with an
        # empty note prints author, year, title and DOI only.
        return "misc", "note", ""

    types = {
        str(t).strip().lower().replace(" ", "")
        for t in (paper.get("publicationTypes") or [])
        if str(t).strip()
    }
    venue_says_conference = bool(_CONFERENCE_VENUE_RE.search(venue))

    # 1. Explicit metadata first.
    if types & _CONFERENCE_PUB_TYPES and types & _JOURNAL_PUB_TYPES:
        # S2 tags both (journal special issues of a conference). The venue
        # string is the tie-breaker; default to the journal reading.
        if venue_says_conference:
            return "inproceedings", "booktitle", venue
        return "article", "journal", venue
    if types & _CONFERENCE_PUB_TYPES:
        return "inproceedings", "booktitle", venue
    if types & _JOURNAL_PUB_TYPES:
        return "article", "journal", venue
    if types & _BOOK_PUB_TYPES:
        # A book or chapter is neither; name the venue, claim nothing.
        return "misc", "note", venue

    # 2. Unambiguous venue wording.
    if venue_says_conference:
        return "inproceedings", "booktitle", venue
    if _JOURNAL_VENUE_RE.search(venue):
        return "article", "journal", venue

    # 3. DOI registrant (journal-only registrants).
    if _doi_suggests_journal(normalize_doi(paper.get("doi"))):
        return "article", "journal", venue

    # 4. Unknown channel: @misc rather than a fabricated proceedings.
    return "misc", "note", venue


def build_bib_entry(paper: dict) -> str:
    """Render ONE BibTeX entry from a retrieved paper record.

    Honesty rule: when the venue is genuinely unknown we emit ``@misc``
    with an explicit note. We never guess a proceedings name — a
    fabricated venue is a citation-integrity defect that survives into
    the PDF and misleads readers and reviewers alike.

    The DOI is emitted whenever the record carries one (F-P5-BIB-NO-DOI:
    0 of 62 shipped entries had a DOI against 61 of 62 source records
    that did). A ``url`` is emitted only when the record supplies one and
    there is no DOI — never synthesised.
    """
    key = sanitize_key(str(paper.get("paperId") or "unknown"))
    title = paper.get("title") or "Unknown Title"
    year = paper.get("year") or ""
    # Phase 1f H11: the Writer's FIRST bibliography must already carry
    # canonical "Family, Given" authors. The finalize Crossref rebuild is fixed
    # in src/bibliography.py, but an offline finalize must not be able to
    # re-introduce an affiliation token as an author through this path.
    try:
        from src.bibliography import format_author_list

        author_str = format_author_list(paper.get("authors") or []) or "Unknown Author"
    except Exception:  # noqa: BLE001 - never lose the bibliography over a format helper
        authors = paper.get("authors") or []
        author_str = " and ".join(authors) if authors else "Unknown Author"
    entry_type, venue_key, venue_val = classify_entry(paper)

    lines = [
        f"@{entry_type}{{{key},",
        f"  author    = {{{author_str}}},",
        f"  title     = {{{title}}},",
        f"  year      = {{{year}}},",
        f"  {venue_key} = {{{venue_val}}},",
    ]
    doi = normalize_doi(paper.get("doi"))
    if doi:
        lines.append(f"  doi       = {{{doi}}},")
    else:
        url = str(paper.get("url") or "").strip()
        if url.startswith("http"):
            lines.append(f"  url       = {{{url}}},")
    lines.append("}")
    return "\n".join(lines)


def build_bibtex(papers: Optional[Iterable[dict]]) -> str:
    """Render a full ``references.bib`` from retrieved papers."""
    entries = [build_bib_entry(p) for p in (papers or [])]
    if not entries:
        return S2_FAILURE_BIB_COMMENT
    return "\n\n".join(entries) + "\n"


# ---------------------------------------------------------------------------
# Pool expansion (citation depth)
# ---------------------------------------------------------------------------


def _title_tokens(title: str) -> set[str]:
    return {t for t in re.findall(r"[a-z0-9]+", (title or "").lower()) if len(t) > 2}


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


# --- recency-aware composition (F-P5-DEPTH-RECENCY-SKEW) -------------------
#
# Arc P3 raised HOW MANY references reach the manuscript without
# constraining WHICH, and the retrieval pool was sorted year-descending,
# so a shipped bibliography had 62/62 references from 2024-2026. A
# reference list is a *composition* with a target age distribution, not a
# filter over individual papers. Bins and profiles are measured on 34 LSAR
# anchors / 1,769 dated references (the citation-recency specification (internal) §1).
#
# The bins live in ``manuscript_linter`` (docs §4) so the producer and the
# checker cannot disagree about what "old" means — the same rule that
# already governs ``_BIB_ENTRY``/``_CITE_CMD``. The fallback exists only so
# this module still imports against a linter that predates the recency
# block; the values are identical and a test pins that they agree.
try:
    from src.manuscript_linter import (  # noqa: F401
        AGE_BUCKETS,
        DEFAULT_REF_AGE_PROFILE,
        FILL_ORDER,
        bucket_of_age,
    )
except ImportError:  # pragma: no cover - linter recency block not present
    AGE_BUCKETS = ("le2", "3_5", "6_10", "11_20", "gt20")  # type: ignore[no-redef]
    # Scarcest bin first: a tight budget must protect the historical tail
    # rather than the abundant new work.
    FILL_ORDER = ("gt20", "11_20", "6_10", "3_5", "le2")  # type: ignore[no-redef]
    DEFAULT_REF_AGE_PROFILE = {  # type: ignore[no-redef]
        "le2": 0.246, "3_5": 0.237, "6_10": 0.241, "11_20": 0.170, "gt20": 0.106,
    }

    def bucket_of_age(age: int) -> str:  # type: ignore[no-redef]
        """Age (years) -> fixed bin id."""
        if age <= 2:
            return "le2"
        if age <= 5:
            return "3_5"
        if age <= 10:
            return "6_10"
        if age <= 20:
            return "11_20"
        return "gt20"


# Producer-side targets, measured on the same 34 anchors (docs §1.1). The
# linter's ``venue_age_profile`` is the CHECKER-side lookup: it returns
# (profile, tolerance, source) and, until venue_norms.yaml gains ``ref_age``
# blocks (P5.1), always answers with the pooled default. Both read the same
# YAML block once it exists, so they converge; until then every per-venue
# value below sits inside the linter's ±10-12 pp tolerance.
VENUE_REF_AGE_PROFILES: dict[str, dict[str, float]] = {
    "EDM": {"le2": 0.239, "3_5": 0.239, "6_10": 0.236, "11_20": 0.185, "gt20": 0.100},
    "JEDM": {"le2": 0.312, "3_5": 0.235, "6_10": 0.190, "11_20": 0.148, "gt20": 0.116},
    "JLA": {"le2": 0.169, "3_5": 0.238, "6_10": 0.314, "11_20": 0.180, "gt20": 0.099},
}

# Topicality signals. A pool assembled from broad keyword queries picks up
# clinical-medicine hits (six oncology/cardiology papers reached a shipped
# bibliography); those are rejected outright rather than merely ranked low.
ONTOPIC_VENUE_TERMS = frozenset({
    "educational data mining", "learning analytics",
    "artificial intelligence in education", "computers & education",
    "computers and education", "educational technology", "learning at scale",
    "user modeling", "intelligent tutoring", "educational measurement",
    "psychometrika", "applied psychological measurement",
    "educational psychology", "educational researcher",
    "review of educational research", "learning technologies", "aied",
    "lak", "edm", "jedm", "jla",
})
OFFTOPIC_VENUE_TERMS = frozenset({
    "oncology", "cancer", "cardiovascular", "cardiology", "clinical",
    "diabetes", "transplant", "surgery", "radiology", "nursing",
    "psychiatry", "npj", "lancet", "bmj",
})
ONTOPIC_FIELDS = frozenset({
    "education", "computer science", "psychology", "mathematics",
    "sociology", "linguistics", "economics",
})


def composition_age_profile(
    venue: Optional[str], norms: Optional[dict] = None
) -> dict[str, float]:
    """Target age distribution for ``venue``; pooled default when unknown.

    This is the **producer** side of the recency contract — the thing
    :func:`expand_literature_pool` aims at — deliberately named apart from
    the linter's checker-side ``venue_age_profile`` because that one
    returns ``(profile, tolerance, source)``.

    Prefers a mined ``ref_age.buckets`` block from ``venue_norms.yaml``
    when one exists (P5.1 writes it); otherwise falls back to the values
    pinned in docs §1.1.
    """
    block = ((norms or {}).get(venue or "") or {}).get("ref_age") or {}
    buckets = block.get("buckets") or {}
    if isinstance(buckets, dict) and all(b in buckets for b in AGE_BUCKETS):
        return {b: float(buckets[b]) for b in AGE_BUCKETS}
    return dict(VENUE_REF_AGE_PROFILES.get(venue or "", DEFAULT_REF_AGE_PROFILE))


def allocate_age_slots(target: int, profile: dict[str, float]) -> dict[str, int]:
    """Largest-remainder slot allocation; ties go to the OLDER bin.

    ``sum(result) == target`` for every non-negative ``target``.
    """
    if target <= 0:
        return {b: 0 for b in AGE_BUCKETS}
    exact = {b: target * float(profile.get(b, 0.0)) for b in AGE_BUCKETS}
    slots = {b: int(exact[b]) for b in AGE_BUCKETS}
    short = target - sum(slots.values())
    order = sorted(
        AGE_BUCKETS,
        key=lambda b: (-(exact[b] - int(exact[b])), -AGE_BUCKETS.index(b)),
    )
    for b in order[:max(0, short)]:
        slots[b] += 1
    return slots


def _year_of(paper: dict) -> Optional[int]:
    raw = paper.get("year")
    if raw is None or isinstance(raw, bool):
        return None
    try:
        return int(raw)
    except (TypeError, ValueError):
        match = re.search(r"(?:19|20)\d{2}", str(raw))
        return int(match.group(0)) if match else None


def _topicality(paper: dict) -> float:
    """``-1.0`` rejects the record; otherwise a small on-topic bonus."""
    fields = [str(f).strip().lower() for f in (paper.get("fieldsOfStudy") or [])]
    if fields and not any(f in ONTOPIC_FIELDS for f in fields):
        return -1.0
    venue = (paper.get("venue") or "").lower()
    on = any(term in venue for term in ONTOPIC_VENUE_TERMS)
    off = any(term in venue for term in OFFTOPIC_VENUE_TERMS)
    if off and not on:
        return -1.0
    return 0.25 if on else 0.0


def _retrieval_rank(paper: dict) -> Optional[int]:
    rank = paper.get("retrieval_rank")
    if isinstance(rank, bool) or not isinstance(rank, (int, float)):
        return None
    return int(rank)


def rank_pool(
    pool: Optional[Iterable[dict]], now_year: int
) -> tuple[list[dict], list[str]]:
    """Score pool records for the quota fill. Returns ``(scored, degraded)``.

    Every signal degrades independently, because pools persisted before
    Arc P5 carry only seven keys:

    * ``retrieval_rank`` absent pool-wide -> constant relevance, the term
      drops out of the ordering;
    * citation counts absent for one record (arXiv) -> the pool MEDIAN,
      never 0, since 0 systematically ranks every preprint last; absent
      pool-wide -> constant, the term drops out;
    * ``fieldsOfStudy``/``venue`` absent -> neutral topicality, not
      rejection;
    * no ``year`` -> ineligible (an undated reference is not citable).

    Scored records are COPIES carrying ``_score``/``_bucket``/``_age`` and
    an ``_orig`` handle on the untouched pool record.
    """
    pool_list = list(pool or [])
    degraded: list[str] = []
    if not any(_retrieval_rank(p) is not None for p in pool_list):
        degraded.append("retrieval_rank")

    raw_influence: list[Optional[float]] = []
    for paper in pool_list:
        influence = paper.get("influentialCitationCount")
        if influence is None and paper.get("citationCount") is not None:
            try:
                influence = float(paper["citationCount"]) / 10.0
            except (TypeError, ValueError):
                influence = None
        try:
            raw_influence.append(
                math.log1p(float(influence)) if influence is not None else None
            )
        except (TypeError, ValueError):
            raw_influence.append(None)
    known = [v for v in raw_influence if v is not None]
    if known:
        median_influence = statistics.median(known)
        hi = max(known) or 1.0
    else:
        degraded.append("influentialCitationCount")
        median_influence, hi = 0.5, 1.0

    scored: list[dict] = []
    for index, paper in enumerate(pool_list):
        year = _year_of(paper)
        if not paper.get("title") or year is None:
            continue
        topic = _topicality(paper)
        if topic < 0:
            continue
        rank = _retrieval_rank(paper)
        relevance = 60.0 / (60 + rank) if rank is not None else 0.5
        if known:
            value = raw_influence[index]
            influence = (value if value is not None else median_influence) / hi
        else:
            influence = 0.5
        age = max(0, now_year - year)
        scored.append({
            **paper,
            "_orig": paper,
            "_age": age,
            "_bucket": bucket_of_age(age),
            "_rel": relevance,
            "_infl": influence,
            "_topic": topic,
            "_rank": rank,
            # Weights sum to 1.0. `+ topic` (not `* topic`) was a typo:
            # _topicality returns 0.25, so the "small on-topic bonus"
            # its own docstring promises was landing at 6.7x intent —
            # ~72% of the whole relevance range, enough for a mediocre
            # paper with an on-topic venue to outrank a highly relevant
            # one. As a weighted term it is the tiebreaker intended.
            "_score": 0.55 * relevance + 0.30 * influence + 0.15 * topic,
        })
    return scored, degraded


def _sort_key(paper: dict) -> tuple:
    """Total order -> no ties -> deterministic under input permutation."""
    rank = paper.get("_rank")
    return (
        -round(float(paper["_score"]), 9),
        -round(float(paper["_infl"]), 9),
        rank if rank is not None else 10 ** 6,
        -int(paper["_age"]),                      # prefer the OLDER paper
        str(paper.get("paperId") or ""),
        str(paper.get("title") or ""),
    )


def _place_selected(
    selected: Optional[Iterable[dict]], pool: list[dict]
) -> tuple[list[dict], set[str], list[set[str]]]:
    """Selected block, unchanged in order, with pool metadata substituted."""
    pool_by_key: dict[str, dict] = {}
    for paper in pool:
        pool_by_key.setdefault(sanitize_key(paper.get("paperId", "")), paper)

    out: list[dict] = []
    seen_keys: set[str] = set()
    seen_titles: list[set[str]] = []
    for paper in selected or []:
        key = sanitize_key(paper.get("paperId", ""))
        authoritative = pool_by_key.get(key)
        out.append(authoritative if authoritative is not None else paper)
        seen_keys.add(key)
        # Dedup against BOTH titles when a record is substituted: the echo
        # and the pool record describe the same work, so either spelling
        # must still block a near-duplicate later in the pool.
        seen_titles.append(_title_tokens(paper.get("title", "")))
        if authoritative is not None:
            seen_titles.append(_title_tokens(authoritative.get("title", "")))
    return out, seen_keys, seen_titles


def expand_literature_pool(
    selected: Optional[Iterable[dict]],
    pool: Optional[Iterable[dict]],
    target: int,
    dedup_threshold: float = 0.80,
    profile: Optional[dict[str, float]] = None,
    now_year: Optional[int] = None,
    stats: Optional[dict[str, Any]] = None,
) -> list[dict]:
    """Top the LLM-selected papers back up from the retrieved pool.

    ``selected`` (the 8-12 the ProblemFormulator kept, most relevant,
    order preserved) come first; pool papers are appended until
    ``target`` is reached. Dedup is by sanitized paperId, then by title
    Jaccard so the same work retrieved from both S2 and arXiv is not
    cited twice.

    **Metadata always comes from the pool, never from the echo.**
    ``selected`` is the model's *transcription* of records it was shown;
    ``pool`` is what Semantic Scholar actually returned. A selected paper
    whose id is in the pool is therefore emitted as the POOL record —
    only its *position* is taken from ``selected``, because that ordering
    is the LLM-judged relevance we want to keep. Measured on
    ``runs/arc_p_validation_20260711``: the 10 echoed papers carried 0/10
    DOIs against 97/100 in the pool, and any dropped ``venue`` silently
    downgrades a real reference to ``@misc / Venue metadata unavailable``.
    Papers absent from the pool (title-only verification matches) pass
    through untouched.

    With ``profile`` supplied (see :func:`composition_age_profile`) the append
    path becomes a **composition**: slots are allocated across the five
    age bins by largest remainder, the papers already selected consume
    their own bin's slots, and the remainder is filled oldest-bin-first
    from the ranked pool. Unfillable quota spills — again oldest-first —
    so a pool with no historical work still returns a full list instead of
    crashing or looping. ``profile=None`` keeps the exact legacy
    behaviour, so a caller can opt out and old snapshots reproduce.

    Pure set arithmetic over already-retrieved records — no network.
    """
    pool_list = list(pool or [])
    out, seen_keys, seen_titles = _place_selected(selected, pool_list)
    n_selected = len(out)

    def _finish(result: list[dict], degraded: list[str], rejected: int) -> list[dict]:
        if stats is not None:
            years = [y for y in (_year_of(p) for p in pool_list) if y is not None]
            achieved: dict[str, int] = {b: 0 for b in AGE_BUCKETS}
            if now_year_value is not None:
                for paper in result:
                    year = _year_of(paper)
                    if year is not None:
                        achieved[bucket_of_age(max(0, now_year_value - year))] += 1
            stats.update({
                "target": target,
                "n_selected": n_selected,
                "n_appended": len(result) - n_selected,
                "n_total": len(result),
                "degraded_signals": degraded,
                "n_offtopic_rejected": rejected,
                "pool_n": len(pool_list),
                "pool_year_min": min(years) if years else None,
                "pool_year_max": max(years) if years else None,
                "achieved_buckets": achieved if now_year_value is not None else None,
                "target_slots": target_slots,
                "now_year": now_year_value,
            })
        return result

    now_year_value: Optional[int] = None
    target_slots: Optional[dict[str, int]] = None

    if target <= len(out) or profile is None:
        if profile is not None:
            now_year_value = int(now_year) if now_year else datetime.utcnow().year
            target_slots = allocate_age_slots(target, profile)
        if target <= len(out):
            return _finish(out, [], 0)

        # Legacy path: relevance order, no age composition.
        for paper in pool_list:
            if len(out) >= target:
                break
            key = sanitize_key(paper.get("paperId", ""))
            if key in seen_keys:
                continue
            toks = _title_tokens(paper.get("title", ""))
            if any(_jaccard(toks, prev) >= dedup_threshold for prev in seen_titles):
                continue
            # A citable reference needs at minimum a title and a year.
            if not paper.get("title") or not paper.get("year"):
                continue
            out.append(paper)
            seen_keys.add(key)
            seen_titles.append(toks)
        return _finish(out, [], 0)

    # --- composition path --------------------------------------------------
    now_year_value = int(now_year) if now_year else datetime.utcnow().year
    slots = allocate_age_slots(target, profile)
    target_slots = dict(slots)
    for paper in out:
        year = _year_of(paper)
        if year is not None:
            bucket = bucket_of_age(max(0, now_year_value - year))
            slots[bucket] = max(0, slots[bucket] - 1)

    ranked, degraded = rank_pool(pool_list, now_year_value)
    rejected = sum(1 for p in pool_list if _topicality(p) < 0)

    by_bucket: dict[str, list[dict]] = {b: [] for b in AGE_BUCKETS}
    for paper in sorted(ranked, key=_sort_key):
        key = sanitize_key(paper.get("paperId", ""))
        if key in seen_keys:
            continue
        toks = _title_tokens(paper.get("title", ""))
        if any(_jaccard(toks, prev) >= dedup_threshold for prev in seen_titles):
            continue
        seen_keys.add(key)
        seen_titles.append(toks)
        by_bucket[paper["_bucket"]].append(paper)

    budget = target - len(out)
    appended: list[dict] = []
    # PASS 1 — honour quotas, OLDEST BIN FIRST so a tight budget protects
    # the scarce historical tail rather than the abundant new work.
    for bucket in FILL_ORDER:
        take = min(slots[bucket], budget - len(appended), len(by_bucket[bucket]))
        if take > 0:
            appended += by_bucket[bucket][:take]
            by_bucket[bucket] = by_bucket[bucket][take:]
    # PASS 2 — spill unfilled quota, again OLDEST FIRST. This is the rule
    # that stops a pool with no old work from silently re-skewing to le2.
    for bucket in FILL_ORDER:
        take = min(budget - len(appended), len(by_bucket[bucket]))
        if take > 0:
            appended += by_bucket[bucket][:take]
            by_bucket[bucket] = by_bucket[bucket][take:]

    # Emit the untouched pool records, not the scored copies.
    return _finish(out + [p["_orig"] for p in appended], degraded, rejected)


def venue_citation_target(
    venue: Optional[str],
    norms: Optional[dict] = None,
    statistic: str = "median",
) -> Optional[int]:
    """Reference-count target for a venue, from the mined anchor norms.

    Defaults to the anchor MEDIAN (not P25) so the linter's P25 floor has
    headroom — aiming exactly at the floor means half of runs land under it.
    """
    if not venue:
        return None
    if norms is None:
        from src.manuscript_linter import load_venue_norms

        norms = load_venue_norms()
    block = (norms or {}).get(venue) or {}
    refs = block.get("refs") or {}
    value = refs.get(statistic)
    return int(round(value)) if isinstance(value, (int, float)) else None


# ---------------------------------------------------------------------------
# Reconciliation
# ---------------------------------------------------------------------------


def _rewrite_cite_commands(tex: str, drop: set[str]) -> tuple[str, int]:
    """Remove ``drop`` keys from every citation command in ``tex``.

    Multi-key commands keep their surviving keys; a command whose keys
    are all dropped is removed entirely, and a resulting space before
    punctuation is collapsed so the sentence still reads cleanly.
    """
    n_removed = 0

    def repl(match: re.Match) -> str:
        nonlocal n_removed
        whole = match.group(0)
        keys = [k.strip() for k in match.group(1).split(",") if k.strip()]
        kept = [k for k in keys if k not in drop]
        if len(kept) == len(keys):
            return whole
        n_removed += len(keys) - len(kept)
        if not kept:
            return ""
        return whole.replace(match.group(1), ", ".join(kept))

    out = _CITE_CMD.sub(repl, tex)
    if n_removed:
        # A space before punctuation is collapsed only when the punctuation is
        # not a decimal point: "." followed by a digit begins a bounded
        # statistic printed without a leading zero (".80"), and collapsing its
        # leading space joins the preceding word to the number ("of.80").
        # That single over-broad pattern wrote the Phase 1f I24 defect -- 65
        # word.decimal joins in four released psychometric papers -- because
        # every citation reconciliation pass rewrote " .NN" -> ".NN" across the
        # whole manuscript (the four cells stripped 3/11/11 invented keys and
        # had 0/33/14/17 joins; the one cell with 0 strips had 0 joins).
        out = re.sub(r"[ \t]+([,;:)])", r"\1", out)
        out = re.sub(r"[ \t]+\.(?!\d)", ".", out)
        out = re.sub(r"\(\s*\)", "", out)
    return out, n_removed


def _map_citation_keys(tex: str, mapping: dict[str, str]) -> tuple[str, int]:
    """Rewrite the given keys inside citation commands; count the rewritten keys."""
    if not mapping:
        return tex, 0
    n_mapped = 0

    def repl(match: re.Match) -> str:
        nonlocal n_mapped
        keys = [k.strip() for k in match.group(1).split(",") if k.strip()]
        mapped = [mapping.get(k, k) for k in keys]
        if mapped == keys:
            return match.group(0)
        n_mapped += sum(1 for before, after in zip(keys, mapped) if before != after)
        return match.group(0).replace(match.group(1), ", ".join(mapped))

    return _CITE_CMD.sub(repl, tex), n_mapped


def reconcile_citations(
    paper_tex: str,
    bibtex: str,
    papers: Optional[Iterable[dict]] = None,
    *,
    log: Optional[Callable[[str], None]] = None,
) -> tuple[str, str, dict[str, Any]]:
    """Make ``references.bib`` and the prose agree. Deterministic.

    Policy:

    * cited key present in the retrieved pool but missing from the bib
      -> **append** the real entry (never fabricate);
    * cited key in neither -> **strip** that key from the citation
      command (the model invented it);
    * ``placeholder*`` keys, when real papers exist -> strip;
    * no real papers at all -> return unchanged, preserving the honest
      S2-failure comment.

    Returns ``(tex, bib, stats)``.
    """
    papers = list(papers or [])
    stats: dict[str, Any] = {
        "cited": 0, "backfilled": 0, "stripped": 0,
        "invented_keys": [], "bib_entries": 0, "skipped": None,
        "seed_mapped": {},
    }
    if not paper_tex:
        stats["skipped"] = "no paper text"
        return paper_tex, bibtex, stats

    cited = cited_keys(paper_tex)
    stats["cited"] = len(cited)

    if not papers:
        # S2 failure path: nothing verified to reconcile against. Leave
        # the manuscript and its honest failure comment alone.
        stats["skipped"] = "no retrieved papers"
        stats["bib_entries"] = len(set(_BIB_ENTRY.findall(bibtex or "")))
        return paper_tex, bibtex, stats

    pool_by_key = {sanitize_key(p.get("paperId", "")): p for p in papers}
    bib_keys = set(_BIB_ENTRY.findall(bibtex or ""))

    # Round ten (2026-11-09, N11 Part 4 item 1): the Writer sometimes writes a
    # pool key without its resolver seed_ prefix (round-1 ho_pred did for six
    # works). Before a cited key is stripped as invented, map it to
    # "seed_" + key when exactly that key is in the run's pool, and log the
    # mapping. The rest of the reconciliation then runs unchanged on the
    # mapped key.
    seed_mapped: dict[str, str] = {}
    for candidate in sorted(cited):
        mapped = "seed_" + candidate
        if (
            candidate not in pool_by_key
            and candidate not in bib_keys
            and mapped in pool_by_key
        ):
            seed_mapped[candidate] = mapped
    if seed_mapped:
        paper_tex, n_mapped = _map_citation_keys(paper_tex, seed_mapped)
        cited = cited_keys(paper_tex)
        stats["cited"] = len(cited)
        stats["seed_mapped"] = dict(sorted(seed_mapped.items()))
        stats["seed_keys_mapped"] = n_mapped
        for candidate, mapped in sorted(seed_mapped.items()):
            if callable(log):
                log(
                    "Bib reconciliation: mapped citation key "
                    + repr(candidate) + " to the retrieved pool key "
                    + repr(mapped)
                    + " (the Writer wrote it without the seed_ prefix)"
                )

    missing = {k for k in cited if k not in bib_keys}
    backfill = sorted(k for k in missing if k in pool_by_key)
    invented = sorted(
        k for k in missing
        if k not in pool_by_key or k.startswith("placeholder")
    )
    invented += sorted(
        k for k in cited
        if k.startswith("placeholder") and k not in invented
    )
    invented = sorted(set(invented))

    # Guard: never strip every citation out of a manuscript that has real
    # literature available — an empty bibliography is a worse defect than
    # a dangling key, and it would silently gut the Related Work section.
    survivors = cited - set(invented)
    if not survivors and not backfill:
        stats["skipped"] = "would remove all citations"
        return paper_tex, bibtex, stats

    out_tex = paper_tex
    if invented:
        # Phase 1j WP2: an invented key leaves with its whole sentence (or only
        # from a parenthetical list that keeps another source), never as a
        # token that takes the sentence's subject with it.
        out_tex, removal = remove_citations_by_sentence(
            out_tex,
            invented,
            reason="key is in neither the retrieved pool nor the bibliography",
        )
        stats["stripped"] = removal["n_citations_removed"]
        stats["invented_keys"] = invented
        stats["sentences_deleted"] = len(removal["deleted"])
        stats["sentences_deferred"] = len(removal["deferred"])
        stats["citation_removal"] = removal

    out_bib = bibtex or ""
    if backfill:
        new_entries = [build_bib_entry(pool_by_key[k]) for k in backfill]
        joiner = "" if out_bib.endswith("\n") else "\n"
        out_bib = out_bib + joiner + "\n" + "\n\n".join(new_entries) + "\n"
        stats["backfilled"] = len(new_entries)

    stats["bib_entries"] = len(set(_BIB_ENTRY.findall(out_bib)))
    return out_tex, out_bib, stats


def format_citation_key_block(
    papers: Optional[Iterable[dict]],
    target: Optional[int] = None,
    max_listed: int = 120,
) -> str:
    """Prompt block enumerating the only citation keys the model may use.

    The sectionwise writer previously received the literature context as
    a JSON blob with no statement of which keys were legal, which is how
    invented keys entered the prose in the first place.

    The target is a depth guideline, not a quota over the retrieved pool:
    the Writer cites a work where it supports a sentence, and is never
    required to cite every retrieved item (fixture F25).
    """
    papers = list(papers or [])
    if not papers:
        return ""
    lines = [
        "## Available Citation Keys",
        "",
        "Cite ONLY these keys. Never invent a citation key: any key not "
        "listed here is deleted from the manuscript automatically, taking "
        "your sentence's support with it.",
    ]
    if target:
        lines.append(
            f"Target for this venue: cite at least {target} distinct keys "
            "across the manuscript, concentrated in Introduction, Related "
            "Work, and Discussion."
        )
    lines.append(
        "This is a depth guideline, not an instruction to cite every "
        "retrieved item: cite a work only where it supports the sentence. "
        "The reference list contains only the works you cite."
    )
    lines.append("")
    for p in papers[:max_listed]:
        key = sanitize_key(p.get("paperId", ""))
        year = p.get("year") or "n.d."
        title = (p.get("title") or "")[:95]
        lines.append(f"- {key} | {year} | {title}")
    if len(papers) > max_listed:
        lines.append(f"- ... and {len(papers) - max_listed} more in the JSON above")
    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# PHASE 1d section 2.4: references are fixed by rewriting sentences, never by
# deleting citation tokens
# ---------------------------------------------------------------------------
#
# The Phase 1c post-processing deleted citation TOKENS after the run; that
# step has been removed (PHASE1D_INSTRUCTIONS.md section 1). It produced the
# fragment defects in the fixture (F2):
#
#   "Fairness complicates the picture further.  examine accuracy-fairness ..."
#   "... compared eight tree-based algorithms ..., and  trained several ..."
#   "... journalistic context.  and colleagues' point generalizes ..."
#
# A citation token is not a removable word: the sentence around it carries the
# claim. This section therefore removes the reference from the allowed list,
# gives the sentence up to two targeted rewrites, and only then deletes the
# whole sentence and records it. The two phases are separated so the rewrite
# callback (the Writer's LLM) is an injected dependency and every rule below is
# testable with no model and no network.

#: Commands whose braces hold citation keys. Mirrors the linter's _CITE_CMD.
_CITE_COMMAND_NAMES = frozenset(
    {
        "cite", "citep", "citet", "parencite", "textcite", "autocite",
        "citeauthor", "citeyear", "citealp", "citealt", "nocite",
    }
)

#: Block-level structure that must never be deleted or replaced together with
#: a sentence: a section heading is not prose, and an environment boundary is
#: not a claim.
_BLOCK_COMMAND_RE = re.compile(
    r"\\(?:section|subsection|subsubsection|paragraph|subparagraph|label|"
    r"begin|end|caption|item|noindent|centering|raggedright|vspace|hspace)"
    r"\b"
)

#: A block command anywhere inside the candidate deletion span makes the span
#: unsafe to edit as one unit. The fix defers it and reports the deferral
#: rather than corrupting LaTeX structure.
_UNSAFE_SPAN_RE = re.compile(
    r"\\(?:section|subsection|subsubsection|paragraph|subparagraph|begin|end|"
    r"label|caption|item)\b"
)

_LEADING_BLOCK_RE = re.compile(
    r"\\(?:section|subsection|subsubsection|paragraph|subparagraph|label|"
    r"begin|end|caption|item|noindent|centering|vspace|hspace)"
    r"\*?(?:\[[^\]]*\])?(?:\{[^{}]*\})"
)

#: \maketitle carries no braced argument, so the block pattern above (which
#: needs one) never matches it. Round twelve Part 2 trims it like a heading so
#: the paper's first sentence can be rewritten or deleted instead of deferred
#: as structure (`_prose_span`).
_LEADING_MAKETITLE_RE = re.compile(r"\\maketitle\b(?:\[[^\]]*\])?")

#: \FloatBarrier carries no argument either, and the assembler writes it
#: after every section's body (src/assembler.py), so the span of the first
#: sentence of a later section begins with it. It was not trimmed, the
#: heading behind it then counted as structure inside the span, and a citation
#: in such a sentence could be neither rewritten nor deleted: in dev round 105
#: psy_hsls_matheff_invariance kept a dropped reference's key in the first
#: sentence of its literature section and was blocked for it (2026-11-17).
#: Not covered: when the section before ends in a float, the float stands in
#: front of the sentence too, and the sentence is deferred as before (a skip
#: of the float was tried and taken out: the float pattern ends at the first
#: \end of any float name, inside a table that holds a tabular).
_LEADING_FLOATBARRIER_RE = re.compile(r"\\FloatBarrier\b")

_PLACEHOLDER_TEXT_RE = re.compile(
    r"\bAuthor\s*[,(]|"
    r"\bAuthor,\s*U\.|"
    r"\bUnknown\s+Author\b|"
    r"\bTODO\b|\bTBD\b|\bXXX\b"
)

_DOUBLE_SPACE_TEXT_RE = re.compile(r"(?<=\S)[ \t]{2,}(?=\S)")
_SPACE_BEFORE_PUNCT_RE = re.compile(r"[ \t]+[,.;:](?=\s|$)")
_EMPTY_CITATION_SLOT_RE = re.compile(
    r"\(\s*\)|\[\s*\]|\\(?:[A-Za-z]*cite[A-Za-z]*)\*?(?:\[[^\]]*\])*\{\s*\}"
)
_ENVIRONMENT_RE = re.compile(
    r"\\begin\{(?:table|figure|tabular|longtable|algorithm|lstlisting|verbatim)"
    r"\*?\}.*?\\end\{(?:table|figure|tabular|longtable|algorithm|lstlisting|"
    r"verbatim)\*?\}",
    re.DOTALL,
)


def _normalized_sentence(text: str, limit: int = 500) -> str:
    """One-line, length-capped sentence text for a log record."""
    return " ".join(str(text or "").split())[:limit]


def _mask_comments(tex: str) -> str:
    """Blank out LaTeX comments without changing any offset.

    The sentence splitter tracks math mode on "$"; a comment containing the
    words "Missing $ inserted" therefore opens math mode for the rest of the
    document and collapses every later sentence into one span (exactly the bug
    that deferred the 4436 fix on the fixture). Replacing comment bodies with
    spaces keeps byte offsets identical while the splitter sees only prose.
    """
    chars = list(tex or "")
    index = 0
    length = len(chars)
    while index < length:
        char = chars[index]
        if char == "\\" and index + 1 < length:
            index += 2
            continue
        if char == "%":
            end = index
            while end < length and chars[end] != "\n":
                chars[end] = " "
                end += 1
            index = end
            continue
        index += 1
    return "".join(chars)


def analyzed_tex(tex: str) -> str:
    """The manuscript restricted to the document body, with comments masked.

    Text before \begin{document} is preamble, not prose: sentence starts and
    citation commands there are LaTeX syntax, not claims. Offsets are preserved
    exactly, so every span found here can edit the original text.
    """
    masked = _mask_comments(tex)
    body = masked.find("\\begin{document}")
    if body < 0:
        return masked
    head = list(masked[:body])
    for index, char in enumerate(head):
        if char != "\n":
            head[index] = " "
    return "".join(head) + masked[body:]


#: Abbreviations whose period is not a sentence end. This list is applied
#: case-insensitively to the end of the previous span; the shared splitter in
#: key_validation compares a lowercased tail against a mixed-case tuple, so
#: "U.S." was never in the match set and every such sentence was torn in two.
_PROSE_ABBREVIATIONS = (
    "e.g.", "i.e.", "et al.", "vs.", "cf.", "dr.", "mr.", "ms.", "mrs.",
    "no.", "fig.", "figs.", "table.", "eq.", "eqs.", "approx.", "vol.",
    "vols.", "pp.", "p.", "al.", "u.s.", "u.k.", "u.n.", "st.", "jr.", "sr.",
)
_DOTTED_ACRONYM_RE = re.compile(r"(?:^|\s)(?:[A-Za-z]\.){2,}$")


def _ends_with_abbreviation(text: str) -> bool:
    tail = text.rstrip()
    if not tail.endswith("."):
        return False
    lowered = tail.lower()
    for abbreviation in _PROSE_ABBREVIATIONS:
        if lowered.endswith(abbreviation):
            # Phase 1j WP2: the abbreviation must be a whole token. "group."
            # ends with "p." and "algorithms." with "ms."; matching those as
            # abbreviations glued two sentences into one span (ho_pred r2).
            before = lowered[: len(lowered) - len(abbreviation)]
            if not before or not before[-1].isalpha():
                return True
    return bool(_DOTTED_ACRONYM_RE.search(tail))


def sentence_spans(tex: str) -> list[tuple[int, int]]:
    """Sentence spans over the analyzable body (offsets match *tex*)."""
    masked = analyzed_tex(tex)
    spans = _sentence_spans(masked)
    merged: list[tuple[int, int]] = []
    for start, end in spans:
        if merged:
            previous_start, previous_end = merged[-1]
            if _ends_with_abbreviation(masked[previous_start:previous_end]):
                merged[-1] = (previous_start, end)
                continue
        merged.append((start, end))
    return merged


def citation_occurrences(tex: str) -> list[dict[str, Any]]:
    """Every citation command with its keys and the sentence that carries it."""
    occurrences: list[dict[str, Any]] = []
    text = tex or ""
    spans = sentence_spans(text)
    for match in _CITE_CMD.finditer(text):
        keys = [key.strip() for key in match.group(1).split(",") if key.strip()]
        if not keys:
            continue
        position = match.start()
        start, end = 0, len(text)
        for span_start, span_end in spans:
            if span_start <= position < span_end:
                start, end = span_start, span_end
                break
            if span_start > position:
                break
        occurrences.append(
            {
                "command_start": match.start(),
                "command_end": match.end(),
                "keys": keys,
                "sentence_start": start,
                "sentence_end": end,
            }
        )
    return occurrences


def sentences_citing_keys(tex: str, keys: Iterable[str]) -> list[dict[str, Any]]:
    """Sentences that cite any of *keys*, one entry per sentence.

    Each entry carries the sentence span, the first bad citation position (so
    the caller can test whether the citation sits inside a braced environment)
    and the bad keys that sentence cites. Deterministic order: source order.
    """
    wanted = {str(key).strip() for key in keys if str(key).strip()}
    if not wanted:
        return []
    grouped: dict[tuple[int, int], dict[str, Any]] = {}
    for occurrence in citation_occurrences(tex):
        bad = [key for key in occurrence["keys"] if key in wanted]
        if not bad:
            continue
        span = (occurrence["sentence_start"], occurrence["sentence_end"])
        entry = grouped.get(span)
        if entry is None:
            entry = {
                "sentence_start": span[0],
                "sentence_end": span[1],
                "cite_start": occurrence["command_start"],
                "keys": [],
                "bad_keys": [],
            }
            grouped[span] = entry
        for key in occurrence["keys"]:
            if key not in entry["keys"]:
                entry["keys"].append(key)
        for key in bad:
            if key not in entry["bad_keys"]:
                entry["bad_keys"].append(key)
    return [grouped[span] for span in sorted(grouped)]


def section_at(tex: str, position: int) -> str:
    """The last section heading before *position*, for the deletion log."""
    heading = ""
    for match in re.finditer(
        r"\\(?:section|subsection|subsubsection|paragraph)\*?\{([^{}]*)\}",
        tex or "",
    ):
        if match.start() > position:
            break
        heading = " ".join(match.group(1).split())
    return heading or "document"


def _skip_braced(text: str, index: int) -> int:
    """Index just past a balanced {...} group starting at *index*."""
    depth = 0
    i = index
    while i < len(text):
        char = text[i]
        if char == "\\" and i + 1 < len(text):
            i += 2
            continue
        if char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return i + 1
        i += 1
    return len(text)


def _skip_bracket(text: str, index: int) -> int:
    end = text.find("]", index + 1)
    return len(text) if end == -1 else end + 1


#: Commands whose rendered output begins with a token or number, not a word
#: whose case can be judged from the LaTeX source.
_UNKNOWABLE_START_COMMANDS = frozenset(
    {
        "varname", "varpath", "code", "val", "ref", "eqref", "autoref",
        "cref", "Cref", "label", "cite", "citep", "citet", "parencite",
        "textcite", "autocite", "citeauthor", "citeyear", "textbf", "textit",
        "emph", "texttt", "url", "href", "doi",
    }
)


def _leading_shape(text: str) -> tuple[Optional[str], bool]:
    """(first prose character, starts with a citation command).

    LaTeX commands are skipped so "\\textcite{key} compared ..." is judged on
    the word after the command. A leading citation command renders as an author
    name whose casing is unknowable from the source, so the start-case rule is
    not applied to such a sentence. A leading value/formatting/control command
    (\\varname, \\val, \\ref, \\emph, ...) renders as a token or number, so the
    sentence start cannot be judged from the source either: (None, ...) is
    returned and the caller skips the start-case check.
    """
    index = 0
    length = len(text)
    starts_with_citation = False
    while index < length:
        char = text[index]
        if char.isspace():
            index += 1
            continue
        if char == "\\":
            match = re.match(r"\\([A-Za-z@]+)\*?", text[index:])
            if not match:
                index += 2
                continue
            command = match.group(1)
            index += match.end()
            if command in _CITE_COMMAND_NAMES:
                starts_with_citation = True
            elif command in _UNKNOWABLE_START_COMMANDS:
                return None, starts_with_citation
            while index < length:
                if text[index] == "[":
                    index = _skip_bracket(text, index)
                elif text[index] == "{":
                    index = _skip_braced(text, index)
                else:
                    break
            continue
        if char == "$":
            closing = text.find("$", index + 1)
            index = length if closing == -1 else closing + 1
            continue
        if char in "\"'([{\u201c\u2018\u2014":
            index += 1
            continue
        return char, starts_with_citation
    return None, starts_with_citation


def _braces_balanced(text: str) -> bool:
    depth = 0
    index = 0
    while index < len(text):
        char = text[index]
        if char == "\\" and index + 1 < len(text):
            index += 2
            continue
        if char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth < 0:
                return False
        index += 1
    return depth == 0


def _brace_depth_before(tex: str, start: int, position: int) -> int:
    """Curly-brace depth at *position*, scanning from *start*."""
    depth = 0
    index = start
    while index < position:
        char = tex[index]
        if char == "\\" and index + 1 < len(tex):
            index += 2
            continue
        if char == "{":
            depth += 1
        elif char == "}":
            depth = max(0, depth - 1)
        index += 1
    return depth


def _prose_span(
    tex: str, sentence_start: int, sentence_end: int, cite_start: int
) -> Optional[tuple[int, int, str]]:
    """The editable prose inside a sentence span, or None when unsafe.

    A sentence span routinely starts with the previous sentence's terminator
    and then a section heading ("... last sentence.\n\n\\section{RQ1}\n\n..."),
    so the leading block structure is trimmed first. A citation inside a braced
    argument (a caption, a table cell) is not prose: replacing that span would
    corrupt the document, so the caller defers it and reports the deferral.
    """
    # Phase 1j WP2: the preamble is masked too (analyzed_tex), as in the
    # sentence splitter; the first body sentence's span starts at offset 0
    # and was refused as structure because \\documentclass sat in it.
    masked = analyzed_tex(tex)
    start = sentence_start
    while start < sentence_end:
        whitespace = re.compile(r"\s+").match(masked, start)
        if whitespace:
            start = whitespace.end()
            continue
        block = _LEADING_BLOCK_RE.match(masked, start)
        if block is None:
            block = _LEADING_MAKETITLE_RE.match(masked, start)
        if block is None:
            block = _LEADING_FLOATBARRIER_RE.match(masked, start)
        if block:
            start = block.end()
            continue
        break
    end = sentence_end
    while end > start and masked[end - 1].isspace():
        end -= 1
    if start >= end or not (start <= cite_start < end):
        return None
    segment = masked[start:end]
    if not segment.strip():
        return None
    original = tex[start:end]
    # A comment inside the span is not prose: editing around it is unsafe
    # (and deleting the sentence would delete the comment with it).
    if " ".join(original.split()) != " ".join(segment.split()):
        return None
    if _UNSAFE_SPAN_RE.search(segment):
        return None
    if "&" in segment:
        # A table alignment character: deleting text around it breaks columns.
        return None
    if _brace_depth_before(masked, start, cite_start) != 0:
        return None
    return start, end, original


def _as_rewritten_text(value: Any) -> Optional[str]:
    if isinstance(value, str):
        text = value.strip()
        return text or None
    return None


def call_sentence_rewriter(
    rewriter: Optional[Callable[..., Any]],
    sentence: str,
    bad_keys: Iterable[str],
) -> Optional[str]:
    """Call the injected rewriter, tolerating the two documented signatures.

    Canonical API (release track): rewrite_sentences(sentence, bad_keys) -> str.
    A batch API rewrite_sentences([sentences], bad_keys) -> list[str] or
    dict[sentence, rewritten] is also accepted so the two tracks cannot drift.
    """
    if not callable(rewriter):
        return None
    keys = [str(key) for key in bad_keys]
    try:
        result = rewriter(sentence, keys)
    except TypeError:
        try:
            result = rewriter([sentence], keys)
        except Exception:  # noqa: BLE001 - a failed rewrite is not fatal
            return None
    except Exception:  # noqa: BLE001 - a failed rewrite is not fatal
        return None
    if isinstance(result, dict):
        if sentence in result:
            return _as_rewritten_text(result[sentence])
        if len(result) == 1:
            return _as_rewritten_text(next(iter(result.values())))
        return None
    if isinstance(result, (list, tuple)):
        return _as_rewritten_text(result[0]) if result else None
    return _as_rewritten_text(result)


def sentence_is_acceptable(candidate: str, bad_keys: Iterable[str] = ()) -> tuple[bool, str]:
    """Whether a rewritten sentence may replace the original.

    Rejecting a bad rewrite is the difference between fixing F2 and reproducing
    it: a candidate that still cites the removed reference, starts lowercase,
    carries placeholder author text or contains a double space would recreate
    the exact fragment the fixture shows.
    """
    text = str(candidate or "").strip()
    if len(text) < 8:
        return False, "rewritten sentence is empty or too short"
    forbidden = {str(key) for key in bad_keys}
    cited = set()
    for group in _CITE_CMD.findall(text):
        cited.update(key.strip() for key in group.split(",") if key.strip())
    if cited & forbidden:
        return False, "rewritten sentence still cites a forbidden reference"
    if _PLACEHOLDER_TEXT_RE.search(text):
        return False, "rewritten sentence carries placeholder author text"
    if _DOUBLE_SPACE_TEXT_RE.search(text):
        return False, "rewritten sentence has a double space"
    if not _braces_balanced(text):
        return False, "rewritten sentence has unbalanced braces"
    if "\n\n" in text:
        return False, "rewritten sentence spans a paragraph break"
    first, starts_with_citation = _leading_shape(text)
    if first is not None and first in ".,;:)]}":
        return False, "rewritten sentence starts with punctuation"
    if (
        first is not None
        and first.isalpha()
        and first.islower()
        and not starts_with_citation
    ):
        return False, "rewritten sentence starts lowercase"
    return True, ""


def _delete_prose_span(tex: str, start: int, end: int) -> str:
    """Delete [start, end) and keep the sentence boundary readable.

    Round twelve Part 2: the newline collapse runs only on the run of newlines
    at the junction this deletion makes. Collapsing every run of three or more
    newlines in the document shortened text ABOVE a still-pending earlier
    deletion, so that sentence's stored offsets no longer named it and the edit
    cut into the sentence after it (" T" from "The HSLS:09"; with a longer run,
    into a subsection heading).
    """
    before = tex[:start].rstrip(" \t")
    after = tex[end:].lstrip(" \t")
    if not before:
        joined = after.lstrip()
    elif not after:
        joined = before.rstrip()
    elif after[0] in "\n.,;:!?)]}\"'" or before[-1] in "([{\"'":
        joined = before + after
    else:
        joined = before + " " + after
    junction = min(len(before), len(joined))
    start_run = junction
    while start_run > 0 and joined[start_run - 1] == "\n":
        start_run -= 1
    end_run = junction
    while end_run < len(joined) and joined[end_run] == "\n":
        end_run += 1
    if end_run - start_run >= 3:
        return joined[:start_run] + "\n\n" + joined[end_run:]
    return joined


def _fix_reference_sentences(
    tex: str,
    bad_keys: dict[str, str],
    rewriter: Optional[Callable[..., Any]],
    log: Callable[[str], None],
    occurrences: Optional[list[dict[str, Any]]] = None,
) -> tuple[str, list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Rewrite or delete every sentence that cites a bad reference.

    Returns (tex, rewritten, deleted, deferred). Processing runs from the last
    sentence to the first so a rewrite never invalidates an earlier offset.
    """
    rewritten: list[dict[str, Any]] = []
    deleted: list[dict[str, Any]] = []
    deferred: list[dict[str, Any]] = []
    if occurrences is None:
        occurrences = sentences_citing_keys(tex, bad_keys)
    for occurrence in sorted(
        occurrences, key=lambda item: item["sentence_start"], reverse=True
    ):
        span = _prose_span(
            tex,
            occurrence["sentence_start"],
            occurrence["sentence_end"],
            occurrence["cite_start"],
        )
        bad_in_sentence = sorted(occurrence["bad_keys"])
        section = section_at(tex, occurrence["sentence_start"])
        if span is None:
            # Structure is in the way. Do not corrupt it; report the deferral
            # so the release gate can fail closed.
            deferred.append(
                {
                    "section": section,
                    "key": ",".join(bad_in_sentence),
                    "sentence": _normalized_sentence(
                        tex[occurrence["sentence_start"]: occurrence["sentence_end"]]
                    ),
                    "reason": (
                        "citation sits inside a braced/block LaTeX structure; "
                        "the sentence cannot be rewritten or deleted without "
                        "corrupting the document"
                    ),
                }
            )
            log(
                "Deferred citation fix in a structured context: "
                + ", ".join(bad_in_sentence)
            )
            continue
        start, end, sentence = span
        attempts = 0
        replacement: Optional[str] = None
        current = sentence
        last_reason = "no rewriter available"
        if callable(rewriter):
            for _attempt in range(2):
                candidate = call_sentence_rewriter(rewriter, current, bad_in_sentence)
                attempts += 1
                if candidate is None:
                    last_reason = "rewriter returned no sentence"
                    continue
                acceptable, reason = sentence_is_acceptable(candidate, bad_keys)
                if acceptable:
                    replacement = candidate
                    break
                last_reason = reason
                current = candidate
        if replacement is not None:
            if not re.search(r"[.!?][\"'\u201d\u2019)\]]*$", replacement):
                replacement = replacement.rstrip() + "."
            tex = tex[:start] + replacement + tex[end:]
            rewritten.append(
                {
                    "section": section,
                    "key": ",".join(bad_in_sentence),
                    "bad_keys": bad_in_sentence,
                    "sentence": _normalized_sentence(sentence),
                    "rewritten": _normalized_sentence(replacement),
                    "attempts": attempts,
                    "action": "rewritten",
                }
            )
            log(
                "Rewrote a sentence citing unverifiable reference(s) "
                + ", ".join(bad_in_sentence)
            )
            continue
        tex = _delete_prose_span(tex, start, end)
        deleted.append(
            {
                "section": section,
                "key": ",".join(bad_in_sentence),
                "bad_keys": bad_in_sentence,
                "sentence": _normalized_sentence(sentence),
                "claim": _normalized_sentence(sentence),
                "reason": (
                    "sentence cited unverifiable reference(s) "
                    + ", ".join(bad_in_sentence)
                    + " after "
                    + str(attempts)
                    + " rewrite attempt(s)"
                    + (": " + last_reason if last_reason else "")
                ),
                "attempts": attempts,
                "action": "deleted",
            }
        )
        log(
            "Deleted a sentence citing unverifiable reference(s) "
            + ", ".join(bad_in_sentence)
            + " (rewrite attempts: "
            + str(attempts)
            + ")"
        )
    return tex, rewritten, deleted, deferred


# ---------------------------------------------------------------------------
# Phase 1j WP2: a citation leaves a sentence only with the whole sentence
# ---------------------------------------------------------------------------

#: Citation commands whose printed author is part of the sentence's grammar
#: (its subject, an object, "X and Y show ..."). Removing one, or one of its
#: keys, changes the words of the sentence.
_NARRATIVE_CITE_RE = re.compile(
    r"\\(?:[Tt]extcite|[Cc]itet|[Cc]iteauthor|[Cc]itealt|[Cc]iteyear)\*?\s*(?:\[[^\]]*\]\s*)*\{"
)


def _parenthetical_only(tex: str, start: int, end: int, keys: Iterable[str]) -> bool:
    """True when taking ``keys`` out of tex[start:end] changes no word of it.

    That holds when every citation command in the span that cites one of the
    keys is parenthetical (\\parencite, \\cite, \\autocite, \\citep) and keeps
    at least one other key: the printed source list gets shorter, the sentence
    keeps a citation and its words stay as the Writer wrote them.
    """
    drop = {str(key).strip() for key in keys if str(key).strip()}
    touched = False
    for match in _CITE_CMD.finditer(tex, start, end):
        cited = [key.strip() for key in match.group(1).split(",") if key.strip()]
        if not drop.intersection(cited):
            continue
        touched = True
        if _NARRATIVE_CITE_RE.match(match.group(0)):
            return False
        if not [key for key in cited if key not in drop]:
            return False
    return touched


def _count_citations(tex: str, keys: set[str]) -> int:
    return sum(
        1
        for match in _CITE_CMD.finditer(tex or "")
        for key in match.group(1).split(",")
        if key.strip() in keys
    )


#: Batch 48.2 (2026-11-20): a top-level heading, \section{...} or
#: \section*{...}; subsections are read through it.
_TOP_SECTION_RE = re.compile(r"\\section\*?\{([^{}]*)\}")

#: Batch 48.2: one citation command with the spaces (or tie) in front of it.
#: Group 1 is the command, group 2 its keys.
_SPACED_CITE_CMD = re.compile(r"[ \t~]+(" + _CITE_CMD.pattern + r")")

#: Batch 48.2: why a Method sentence kept its words (the record's reason).
METHOD_TRIM_REASON = (
    "the sentence is running prose under the top-level Method heading, every "
    "citation of the unsupported key(s) in it is parenthetical, and the trimmed "
    "sentence passes WP2's test for a rewritten sentence: the key(s) leave and "
    "its words stay (batch 48.2, the citation-fidelity step only)"
)

#: Batch 68.1: RQ / hypothesis label prefix (RQ4., \textbf{RQ4.}, RQ4 (invariance).).
_RQ_HYP_LABEL_CORE = (
    r"(?:\\(?:textbf|emph|textit)[ \t]*\{)?[ \t]*"
    r"(?:RQ|Research[ \t]+Question|H|Hypothesis)[ \t]*\d+[a-z]?"
    r"(?:[ \t]*\([^()\n]{1,40}\))?[ \t]*[.:]?[ \t]*\}?[ \t]*[.:]?"
)
_RQ_HYP_ONLY_RE = re.compile(r"^[ \t]*" + _RQ_HYP_LABEL_CORE + r"[ \t]*$", re.IGNORECASE)
_RQ_HYP_PREFIX_RE = re.compile(r"^[ \t]*" + _RQ_HYP_LABEL_CORE + r"(?=\s)", re.IGNORECASE)
_RQ_HEADING_OPEN_RE = re.compile(r"\\(?:(?:sub)*section|paragraph)\*?\s*(?:\[[^\[\]]*\]\s*)?\{")


def _has_rq_label_punct(label: str) -> bool:
    return bool(re.search(r"[.:]", re.sub(r"\([^()\n]*\)", "", label)))


def _is_rq_or_hypothesis_span(tex: str, p_start: int, p_end: int) -> bool:
    """True when tex[p_start:p_end] is the question body of an RQ or hypothesis paragraph."""
    s_trim = p_start
    while s_trim < p_end and tex[s_trim].isspace():
        s_trim += 1
    if s_trim >= p_end:
        return False
    seg = tex[s_trim:p_end]
    m_pref = _RQ_HYP_PREFIX_RE.match(seg)
    if m_pref is not None and _has_rq_label_punct(m_pref.group(0)):
        return True
    p_floor = 0
    pre_tex = tex[:s_trim]
    for bm in re.finditer(r"\n[ \t]*\n|\n\\par\b", pre_tex):
        p_floor = max(p_floor, bm.end())
    for hm in _RQ_HEADING_OPEN_RE.finditer(pre_tex):
        h_end = _skip_braced(pre_tex, hm.end() - 1)
        if h_end <= s_trim and h_end > hm.end() and pre_tex[h_end - 1] == "}":
            lbl_m = re.match(r"(?:\s*\\label[ \t]*\{[^{}\n]*\})+", pre_tex[h_end:])
            if lbl_m is not None:
                h_end += lbl_m.end()
            if h_end <= s_trim:
                p_floor = max(p_floor, h_end)
    prefix = pre_tex[p_floor:s_trim].strip()
    if prefix and _RQ_HYP_ONLY_RE.match(prefix) and _has_rq_label_punct(prefix):
        return True
    return False


def top_section_at(tex: str, position: int) -> str:
    """The last top-level \\section heading at or before *position* ("" if none).

    Batch 48.2. section_at names the last heading of any level ("Graded-response
    calibration" for a sentence under \\section{Method}, \\subsection{Analytic
    Strategy} and that \\subsubsection); this one names the top-level section.
    Comments and the preamble are masked first (analyzed_tex keeps every
    offset), so a heading in a comment is not read.
    """
    heading = ""
    for match in _TOP_SECTION_RE.finditer(analyzed_tex(tex or "")):
        if match.start() > position:
            break
        heading = " ".join(match.group(1).split())
    return heading


def _affected_citations_parenthetical(
    tex: str, start: int, end: int, keys: Iterable[str]
) -> bool:
    """True when every command in tex[start:end] citing one of ``keys`` is parenthetical.

    Batch 48.2. The command kinds are WP2's (_NARRATIVE_CITE_RE is narrative,
    every other citation command parenthetical); unlike _parenthetical_only, a
    command may lose every key it cites.
    """
    drop = {str(key).strip() for key in keys if str(key).strip()}
    touched = False
    for match in _CITE_CMD.finditer(tex, start, end):
        cited = [key.strip() for key in match.group(1).split(",") if key.strip()]
        if not drop.intersection(cited):
            continue
        touched = True
        if _NARRATIVE_CITE_RE.match(match.group(0)):
            return False
    return touched


def _without_space_before_emptied_commands(segment: str, drop: set[str]) -> str:
    """Remove the spaces (or tie) in front of each command ``drop`` empties.

    Batch 48.2. The Method trim then takes the keys out with
    _rewrite_cite_commands inside remove_citations_by_sentence (a list keeps
    its other keys, a command left with no key goes, a space before
    punctuation is collapsed). Without this a command that goes leaves a
    double space where it stood ("model  is fitted"), the shape
    validate_post_fix reports as leftover_double_space; with it the sentence
    reads "model is fitted". Nothing else in the segment changes.
    """

    def _without_space(match: re.Match) -> str:
        cited = [key.strip() for key in match.group(2).split(",") if key.strip()]
        if cited and all(key in drop for key in cited):
            return match.group(1)
        return match.group(0)

    return _SPACED_CITE_CMD.sub(_without_space, segment)


def _unsupported_citations_in_prose(
    tex: str,
    start: int,
    end: int,
    prose_start: int,
    prose_end: int,
    keys: Iterable[str],
) -> bool:
    """True when every command in tex[start:end] citing one of ``keys`` is running prose.

    Batch 48.2, after its diff review (must 1): each such command stands inside
    the prose span [prose_start, prose_end) that _prose_span gives, at brace
    depth 0 of it. _prose_span reads the depth of the first unsupported citation
    only; a second one in a footnote, a caption or another braced argument of
    the same sentence is not running prose either, and such a sentence is left
    to WP2.
    """
    drop = {str(key).strip() for key in keys if str(key).strip()}
    masked = analyzed_tex(tex)
    for match in _CITE_CMD.finditer(tex, start, end):
        cited = [key.strip() for key in match.group(1).split(",") if key.strip()]
        if not drop.intersection(cited):
            continue
        if match.start() < prose_start or match.end() > prose_end:
            return False
        if _brace_depth_before(masked, prose_start, match.start()) != 0:
            return False
    return True


def remove_citations_by_sentence(
    tex: str,
    keys: Iterable[str],
    *,
    reason: str,
    rewriter: Optional[Callable[..., Any]] = None,
    log: Optional[Callable[[str], None]] = None,
    spans: Optional[Iterable[tuple[int, int]]] = None,
    method_section: Optional[str] = None,
) -> tuple[str, dict[str, Any]]:
    """Take ``keys`` out of the manuscript without leaving a broken sentence.

    Phase 1j WP2. Before 1j four steps after the Writer removed citation
    TOKENS: invented keys (reconcile_citations), incomplete bibliography
    entries (completeness_gate), citations the fidelity judge found
    unsupported (citation_fidelity) and empty commands (finalize). Removing a
    narrative citation removed the sentence's subject and left its verb ("...
    achievement. show with New York City administrative data that ..."): at
    least 7 of the 10 batch papers that passed the 1i page check carried one.

    Rule, per sentence that cites one of ``keys`` (last sentence first, so an
    edit never moves an offset still to be used):

    - if every affected command is parenthetical and keeps another key, the
      keys leave the parenthetical list and no word of the sentence changes;
    - otherwise the whole sentence is rewritten by ``rewriter`` (when given,
      and only if the new sentence passes sentence_is_acceptable) or deleted
      whole, through the path the reference check has used since Phase 1e
      (_fix_reference_sentences);
    - a sentence inside a braced structure (caption, table cell) cannot be
      deleted safely; it is left as it is and reported as deferred, so the
      unresolved citation stays visible to the release checks.

    ``spans`` restricts the rule to the sentences that hold the given offsets
    (the fidelity step judges a key per sentence, not per manuscript).

    ``method_section`` (batch 48.2, 2026-11-20) is given by the citation-
    fidelity step only (src/citation_fidelity.py passes "Method"); every other
    caller leaves it None and the rule above is unchanged for it, record
    included. When it is given, a sentence the rule would rewrite or delete
    loses the keys and keeps its words when all of these hold:

    - its first unsupported citation stands under the top-level \\section of
      that title;
    - every citation of the keys in it is parenthetical;
    - it is running prose: _prose_span gives its prose span, and every command
      citing the keys stands in that span at brace depth 0 (after the diff
      review, must 1);
    - the trimmed prose passes sentence_is_acceptable, the test WP2 puts to a
      rewritten sentence (after the diff review, should 1).

    Otherwise the sentence follows the rule above, as without the keyword. A
    sentence whose first unsupported citation sits in a caption, a table cell,
    a footnote or another braced structure is deferred (and the drop not
    applied blocks release). A sentence whose first unsupported citation is
    running prose but a later one sits in a footnote, or in any other braced
    structure, is deleted whole by WP2, footnote included (the diff review's
    second look). A trim that would leave a sentence starting lowercase
    ("\\parencite{x} shows ..."), a double space ("mirt (\\cite{x}) to") or
    another shape WP2 refuses is deleted whole. Only the prose span is edited
    and recorded, never a heading or a table end in front of it (after the
    diff review, should 2).

    Such a sentence mostly states the study's own procedure and cites its
    source in passing: all 10 recorded Method deletions of this kind in the
    1j rounds did (round 110: "A graded-response model
    \\parencite{seed_chalmers2012} is fitted to the four items ..." went whole
    and the Method lost its statement of the primary analysis). The risk
    taken: a methodological claim stated there keeps its words without its
    source (3 of 6 such sentences in a replay of the runs before WP2). It is
    recorded under trimmed_method_sentence with its reason. A narrative
    citation, and every sentence outside that section, follow the rule above.

    Returns (tex, record); the record lists every trimmed, rewritten, deleted
    and deferred sentence (and, with ``method_section``, every trimmed Method
    sentence).
    """
    wanted = {str(key).strip() for key in keys if str(key).strip()}
    record: dict[str, Any] = {
        "rule": "whole-sentence citation removal (Phase 1j WP2)",
        "reason": reason,
        "keys": sorted(wanted),
        "n_citations_removed": 0,
        "trimmed": [],
        "rewritten": [],
        "deleted": [],
        "deferred": [],
    }
    if method_section is not None:
        record["trimmed_method_sentence"] = []
    text = tex or ""
    if not wanted or not text:
        return text, record
    logger = log or (lambda _message: None)
    allowed = [(int(s), int(e)) for s, e in spans] if spans is not None else None
    before = _count_citations(text, wanted)
    occurrences = sentences_citing_keys(text, wanted)
    if allowed is not None:
        occurrences = [
            occ for occ in occurrences
            if any(s < occ["sentence_end"] and occ["sentence_start"] < e for s, e in allowed)
        ]
    reasons = {key: reason for key in wanted}
    for occ in sorted(occurrences, key=lambda item: item["sentence_start"], reverse=True):
        start, end = occ["sentence_start"], occ["sentence_end"]
        bad = set(occ["bad_keys"])
        if _parenthetical_only(text, start, end, bad):
            segment, removed = _rewrite_cite_commands(text[start:end], bad)
            if removed:
                text = text[:start] + segment + text[end:]
                record["trimmed"].append(
                    {
                        "section": section_at(text, start),
                        "keys": sorted(bad),
                        "sentence": _normalized_sentence(segment),
                        "action": "parenthetical_list_shortened",
                    }
                )
                continue
        # Batch 48.2: the position read is the first unsupported citation's, not
        # the span's start: the first sentence under a heading has a span that
        # begins before the heading.
        cite_at = int(occ["cite_start"])
        cand_prose = (
            _prose_span(text, start, end, cite_at)
            if (
                method_section is not None
                and _affected_citations_parenthetical(text, start, end, bad)
            )
            else None
        )
        top_sec = top_section_at(text, cite_at) if cand_prose is not None else ""
        allow_trim = cand_prose is not None and top_sec == method_section
        if not allow_trim and cand_prose is not None:
            from src import registry_resolver as _rr_b68

            if _rr_b68.active() is not None and _is_rq_or_hypothesis_span(
                text, cand_prose[0], cand_prose[1]
            ):
                allow_trim = True
        prose = cand_prose if allow_trim else None
        # After the diff review: running prose only (must 1), the prose span
        # alone edited and recorded (should 2), and a trimmed sentence WP2
        # would accept as a rewrite (should 1); anything else goes to WP2.
        if prose is not None and _unsupported_citations_in_prose(
            text, start, end, prose[0], prose[1], bad
        ):
            prose_start, prose_end, original = prose
            section = section_at(text, cite_at)
            segment, removed = _rewrite_cite_commands(
                _without_space_before_emptied_commands(original, bad), bad
            )
            acceptable, _why_not = sentence_is_acceptable(segment, bad)
            if removed and acceptable:
                text = text[:prose_start] + segment + text[prose_end:]
                record["trimmed_method_sentence"].append(
                    {
                        "section": section,
                        "top_section": (top_sec or method_section) if top_sec != method_section else method_section,
                        "keys": sorted(bad),
                        "sentence": _normalized_sentence(segment),
                        "before": _normalized_sentence(original),
                        "action": "method_sentence_citation_trimmed",
                        "reason": METHOD_TRIM_REASON,
                    }
                )
                logger(
                    "Kept a Method sentence and removed its parenthetical "
                    "citation(s) of " + ", ".join(sorted(bad))
                )
                continue
        text, rewritten, deleted, deferred = _fix_reference_sentences(
            text, {key: reasons[key] for key in bad}, rewriter, logger, occurrences=[occ]
        )
        record["rewritten"].extend(rewritten)
        record["deleted"].extend(deleted)
        record["deferred"].extend(deferred)
    record["n_citations_removed"] = before - _count_citations(text, wanted)
    return text, record


def _strip_tex_comments(tex: str) -> str:
    """Remove LaTeX comments for prose validation (never for rewriting)."""
    return re.sub(r"(?<!\\)%[^\n]*", "", tex or "")


def _overlaps(span: tuple[int, int], masked: list[tuple[int, int]]) -> bool:
    start, end = span
    return any(start < other_end and other_start < end for other_start, other_end in masked)


def validate_post_fix(
    tex: str,
    forbidden_keys: Iterable[str] = (),
    *,
    max_findings: int = 100,
) -> list[dict[str, Any]]:
    r"""Deterministic post-fix validation of the manuscript prose.

    Flags exactly the fragment shapes the Phase 1c token deletion produced:

    * leftover_double_space -- two spaces where a removal happened;
    * leftover_double_space_boundary -- a sentence that begins with a run of
      spaces after a terminator ("further.  examine");
    * sentence_starts_lowercase -- the second half of a split sentence;
    * sentence_starts_punctuation -- a fragment starting with a comma/period;
    * dangling_colleagues -- "and colleagues'" with no named author before it;
    * placeholder_author_text -- "Author (", "Unknown Author", TODO/TBD/XXX;
    * empty_citation_slot -- "()" or "\cite{}";
    * space_before_punctuation -- "word ." left by a removal;
    * forbidden_key_remaining -- a bad reference is still cited.

    It only reports; the release gate decides what blocks. The report is limited
    to max_findings and is deterministic (source order).
    """
    cleaned = analyzed_tex(tex)
    masked = [(match.start(), match.end()) for match in _ENVIRONMENT_RE.finditer(cleaned)]
    forbidden = {str(key) for key in forbidden_keys}
    findings: list[dict[str, Any]] = []

    def add(code: str, message: str, snippet: str, position: int) -> None:
        if len(findings) >= max_findings:
            return
        findings.append(
            {
                "code": code,
                "message": message,
                "snippet": _normalized_sentence(snippet, limit=280),
                "position": position,
            }
        )

    for span in sentence_spans(tex):
        if _overlaps(span, masked):
            continue
        raw = cleaned[span[0]:span[1]]
        sentence = raw.strip()
        if not sentence or not re.search(r"[A-Za-z]", sentence):
            continue
        first, starts_with_citation = _leading_shape(sentence)
        if first is not None and first.isalpha() and first.islower() and not starts_with_citation:
            add(
                "sentence_starts_lowercase",
                "a sentence starts with a lowercase word; it is probably the "
                "remainder of a sentence whose citation token was removed",
                sentence,
                span[0],
            )
        if sentence[:1] in ".,;:)]}":
            add(
                "sentence_starts_punctuation",
                "a sentence starts with punctuation; it is a fragment",
                sentence,
                span[0],
            )
        if _DOUBLE_SPACE_TEXT_RE.search(sentence):
            add(
                "leftover_double_space",
                "a sentence contains a double space where text was removed",
                sentence,
                span[0],
            )
        leading = len(raw) - len(raw.lstrip(" \t"))
        if leading >= 2 and span[0] > 0 and cleaned[span[0] - 1] in ".!?":
            add(
                "leftover_double_space_boundary",
                "a sentence begins with a run of spaces after a terminator",
                raw,
                span[0],
            )
        if _SPACE_BEFORE_PUNCT_RE.search(sentence):
            add(
                "space_before_punctuation",
                "a space before punctuation remains after a removal",
                sentence,
                span[0],
            )
        if _EMPTY_CITATION_SLOT_RE.search(sentence):
            add(
                "empty_citation_slot",
                "an empty citation slot remains ((), [] or a citation command "
                "with no key)",
                sentence,
                span[0],
            )
        if _PLACEHOLDER_TEXT_RE.search(sentence):
            add(
                "placeholder_author_text",
                "placeholder author text appears in the prose",
                sentence,
                span[0],
            )
        for match in re.finditer(r"\bcolleagues['\u2019]", sentence):
            before = sentence[max(0, match.start() - 90): match.start()]
            if re.search(r"[A-Z][A-Za-z.'-]+(?:\s+et\s+al\.)?\s+and\s+$", before):
                continue
            add(
                "dangling_colleagues",
                "and colleagues' has no named author before it",
                sentence,
                span[0] + match.start(),
            )
        for key in forbidden:
            pattern = (
                r"\\(?:[A-Za-z]*cite[A-Za-z]*)\*?(?:\[[^\]]*\])*\{[^}]*"
                r"\b" + re.escape(key) + r"\b[^}]*\}"
            )
            if key and re.search(pattern, sentence):
                add(
                    "forbidden_key_remaining",
                    "the sentence still cites the bad reference " + key,
                    sentence,
                    span[0],
                )
    return findings



def _placeholder_sentences(
    tex: str,
) -> list[tuple[int, int, str, str]]:
    """(start, end, section, sentence) for prose sentences with placeholder text.

    A citation-token deletion elsewhere can leave the placeholder author in the
    prose with no citation left to rewrite ("Author (2025) compared ..."). This
    sweep runs after the citation fix and deletes only whole, structurally safe
    sentences; it never edits a caption or a table cell.
    """
    cleaned = analyzed_tex(tex)
    masked = [(match.start(), match.end()) for match in _ENVIRONMENT_RE.finditer(cleaned)]
    found: list[tuple[int, int, str, str]] = []
    for start, end in sentence_spans(tex):
        if _overlaps((start, end), masked):
            continue
        raw = cleaned[start:end]
        sentence = raw.strip()
        if not sentence or not _PLACEHOLDER_TEXT_RE.search(sentence):
            continue
        safe_start = start
        while safe_start < end:
            whitespace = re.compile(r"\s+").match(cleaned, safe_start)
            if whitespace:
                safe_start = whitespace.end()
                continue
            block = _LEADING_BLOCK_RE.match(cleaned, safe_start)
            if block:
                safe_start = block.end()
                continue
            break
        safe_end = end
        while safe_end > safe_start and cleaned[safe_end - 1].isspace():
            safe_end -= 1
        segment = cleaned[safe_start:safe_end]
        if not segment.strip():
            continue
        if _UNSAFE_SPAN_RE.search(segment) or "&" in segment:
            continue
        found.append(
            (safe_start, safe_end, section_at(cleaned, safe_start), segment)
        )
    return found


def _delete_placeholder_prose(
    tex: str, log: Callable[[str], None]
) -> tuple[str, list[dict[str, Any]]]:
    """Delete sentences that still carry placeholder author text."""
    deleted: list[dict[str, Any]] = []
    for start, end, section, sentence in sorted(
        _placeholder_sentences(tex), key=lambda item: item[0], reverse=True
    ):
        tex = _delete_prose_span(tex, start, end)
        deleted.append(
            {
                "section": section,
                "key": "<placeholder-author>",
                "bad_keys": [],
                "sentence": _normalized_sentence(sentence),
                "claim": _normalized_sentence(sentence),
                "reason": (
                    "placeholder author text remained in the prose after "
                    "reference verification"
                ),
                "attempts": 0,
                "action": "deleted",
            }
        )
        log("Deleted a sentence carrying placeholder author text")
    return tex, deleted


def remove_bib_entries(bib_text: str, keys: Iterable[str]) -> tuple[str, int]:
    """Remove whole bibliography entries for *keys*. Never edits a field."""
    text = bib_text or ""
    removed = 0
    for key in sorted({str(key) for key in keys if str(key).strip()}):
        pattern = re.compile(
            r"@\w+\s*\{\s*" + re.escape(key) + r"\s*,.*?(?=\n@|\Z)", re.DOTALL
        )
        text, count = pattern.subn("", text)
        removed += count
    return text.strip() + "\n" if text.strip() else "", removed


def completeness_gate(
    bib_text: str,
    tex: str,
    *,
    log: Optional[Callable[[str], None]] = None,
) -> tuple[str, str, dict[str, Any]]:
    """Drop bibliography entries a reader cannot check, and their citations.

    PHASE1I section 5.4 (I33/K17): a work that cannot be completed -- no venue
    or DOI beyond author/title/year, or an entry marked "UNVERIFIED ... all
    fields" -- is not cited. The entry is removed from references.bib and its
    key is stripped from the prose; the record says how many of each. This is
    the producer-side gate: the release path re-reads the bibliography after it
    and fails closed if an incomplete entry survived.
    """
    from src.bibliography import bibliography_completeness

    logger = log if callable(log) else (lambda message: None)
    before = bibliography_completeness(bib_text or "")
    record: dict[str, Any] = {
        "n_entries_before": before["n_entries"],
        "n_incomplete": before["n_incomplete"],
        "incomplete": before["incomplete"][:60],
        "definition": before["definition"],
        "entries_removed": 0,
        "citations_removed": 0,
        "remaining_incomplete": [],
    }
    keys = [
        str(item.get("key"))
        for item in before["incomplete"]
        if str(item.get("key") or "").strip()
    ]
    if not keys:
        return bib_text or "", tex or "", record
    gated_bib, entries_removed = remove_bib_entries(bib_text or "", keys)
    # remove_bib_entries strips the entry; a completeness marker sits on the
    # comment line ABOVE it, so strip that too.
    for key in keys:
        gated_bib = re.sub(
            r"(?m)^\s*%\s*UNVERIFIED\s*\(" + re.escape(key) + r"\).*$\n?",
            "",
            gated_bib,
        )
    # Phase 1j WP2: whole-sentence removal, never a citation token.
    gated_tex, removal = remove_citations_by_sentence(
        tex or "", keys, reason="incomplete bibliography entry (completeness gate)"
    )
    citations_removed = removal["n_citations_removed"]
    record["entries_removed"] = entries_removed
    record["citations_removed"] = citations_removed
    record["sentences_deleted"] = len(removal["deleted"])
    record["sentences_deferred"] = len(removal["deferred"])
    record["citation_removal"] = removal
    after = bibliography_completeness(gated_bib)
    record["remaining_incomplete"] = after["incomplete"][:60]
    logger(
        "Completeness gate: dropped "
        + str(entries_removed)
        + " incomplete reference(s) and stripped "
        + str(citations_removed)
        + " citation key(s); "
        + str(len(after["incomplete"]))
        + " incomplete entrie(s) remain"
    )
    return gated_bib, gated_tex, record


def _reference_verification_config(config: Optional[dict[str, Any]]) -> dict[str, Any]:
    """The reference_verification block from config.yaml, or {}."""
    for key in ("reference_verification", "citation_verification"):
        block = (config or {}).get(key)
        if isinstance(block, dict):
            return dict(block)
    return {}


def _protected_terms(config: Optional[dict[str, Any]]) -> tuple[str, ...]:
    block = (config or {}).get("bibliography") or {}
    extra = block.get("protected_terms") if isinstance(block, dict) else None
    return load_protected_terms(extra if isinstance(extra, (list, tuple)) else None)


def _build_transport(
    config: Optional[dict[str, Any]], log: Callable[[str], None]
) -> tuple[Optional[Transport], str]:
    """Resolve the transport: injected for tests, production otherwise."""
    block = _reference_verification_config(config)
    injected = block.get("transport")
    if callable(injected):
        return injected, "injected"
    if block.get("offline") is True or block.get("enabled") is False:
        return None, "offline"
    try:
        transport = make_network_transport(
            config or {},
            session=block.get("session"),
            sleep=block.get("sleep"),
            clock=block.get("clock"),
            log=log,
        )
        return transport, "network"
    except Exception as exc:  # noqa: BLE001 - a verifier must not crash a run
        log(f"Reference verification transport unavailable: {exc}")
        return None, "unavailable"


def _verification_without_network(
    references: list[Reference], reason: str
) -> dict[str, Any]:
    """A summary that says honestly "not verified", not "all fine"."""
    resolutions = [
        {
            "key": reference.key,
            "title": reference.title,
            "status": UNRESOLVED_TRANSIENT,
            "source": "",
            "matched_title": "",
            "matched_id": "",
            "score": 0.0,
            "detail": reason,
            "attempts": [],
            "doi_verified": False,
            "doi_mismatch": False,
        }
        for reference in references
    ]
    n = len(references)
    return {
        "counts": {
            RESOLVED: 0,
            NOT_FOUND: 0,
            UNRESOLVED: 0,
            UNRESOLVED_TRANSIENT: n,
        },
        "n": n,
        "verified": 0,
        "unresolved": 0,
        "unresolved_transient": n,
        "unverified": n,
        "all_verified": False,
        "verified_share": 0.0,
        "not_found_keys": [],
        "unresolved_keys": [],
        "transient_keys": [reference.key for reference in references],
        "placeholder_authors": [
            reference.key for reference in references if reference.placeholder_author
        ],
        "doi_mismatches": [],
        "resolutions": resolutions,
    }


def _merge_run_status(
    run_dir: Path,
    deleted: list[dict[str, Any]],
    verification_summary: dict[str, Any],
) -> bool:
    """Append deleted-sentence records to run_status.json when it exists.

    The orchestrator writes the final run_status.json from the pipeline context;
    finalize.py also merges the returned records. Writing here as well is
    harmless (the later write is authoritative) and covers callers that do not
    consume the return value.
    """
    path = run_dir / "run_status.json"
    if not path.exists() or not deleted:
        return False
    try:
        status = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    if not isinstance(status, dict):
        return False
    existing = list(status.get("deleted_sentences") or [])
    known = {
        str(item.get("sentence", ""))
        for item in existing
        if isinstance(item, dict)
    }
    for item in deleted:
        if str(item.get("sentence", "")) not in known:
            existing.append(item)
            known.add(str(item.get("sentence", "")))
    status["deleted_sentences"] = existing
    status["references_verification"] = {
        key: verification_summary.get(key)
        for key in (
            "counts",
            "n",
            "verified",
            "not_found",
            "unresolved",
            "unresolved_transient",
            "verified_share",
        )
    }
    try:
        path.write_text(json.dumps(status, indent=2, default=str), encoding="utf-8")
    except OSError:
        return False
    return True


def verify_and_fix_references(
    run_dir: str,
    config: Optional[dict[str, Any]] = None,
    rewrite_sentences: Optional[Callable[[str, list[str]], str]] = None,
    log: Optional[Callable[[str], None]] = None,
) -> dict[str, Any]:
    """Verify the bibliography and fix the sentences that cite bad references.

    The section 2.4 pipeline stage, called from src/finalize.py at the start of
    VERIFYING, after numbers/tables are regenerated and before the invariant
    battery:

    1. read references.bib and paper.tex from run_dir;
    2. verify every reference (Crossref -> OpenAlex -> S2 -> arXiv, with the
       production transport's certifi TLS, retries, rate limits and cache);
    3. a reference is bad only when it is genuinely NOT_FOUND or carries a
       placeholder author. UNRESOLVED and UNRESOLVED_TRANSIENT are reported and
       left alone -- a busy source is not evidence about a citation;
    4. for every bad reference, remove it from the allowed list, rewrite each
       sentence that cites it with rewrite_sentences(sentence, bad_keys) up to
       twice, then delete the sentence and its claim, recording both in
       deleted_sentences style;
    5. rebuild references.bib from Crossref metadata for the works still cited
       (volume, issue, pages/article number, entities decoded, subtitles
       dropped, proper nouns protected), removing bad entries; a missing field
       is omitted and marked unverified, never invented;
    6. run the deterministic post-fix validator and write
       run_dir/references_verification.json.

    rewrite_sentences may be None (deterministic path: every affected sentence
    is deleted). It must return the rewritten sentence, or an empty string to
    ask for deletion. It may not introduce a citation to a bad reference; such
    a candidate is rejected and the sentence is rewritten again or deleted.

    Returns at least: ok, verified, not_found, unresolved, n, verified_share,
    rewritten, deleted, report_path. Never raises for a missing artifact or a
    dead network: those are recorded as skipped/unverified in the report.
    """
    run = Path(run_dir)
    config = config or {}
    logger = log if callable(log) else (lambda message: None)
    report: dict[str, Any] = {
        "ok": False,
        "skipped": None,
        "n": 0,
        "verified": 0,
        "not_found": 0,
        "unresolved": 0,
        "unresolved_transient": 0,
        "verified_share": 0.0,
        "verified_share_after": 0.0,
        "verified_share_before": 0.0,
        "target_share": 0.95,
        "min_share": 0.90,
        "below_target": True,
        "rewritten": 0,
        "deleted": 0,
        "placeholder_authors": [],
        "bad_keys": {},
        "bad_keys_remaining": [],
        "rewritten_sentences": [],
        "deleted_sentences": [],
        "deferred_sentences": [],
        "validation_findings": [],
        "validator_ok": True,
        "bibliography": {"rebuilt": False},
        "report_path": str(run / "references_verification.json"),
        "counts": {RESOLVED: 0, NOT_FOUND: 0, UNRESOLVED: 0, UNRESOLVED_TRANSIENT: 0},
        "resolutions": [],
        "network": {"mode": "none"},
        "run_status_updated": False,
    }

    tex_path = run / "paper.tex"
    bib_path = run / "references.bib"
    if not tex_path.exists():
        report["skipped"] = "no paper.tex in the run directory"
        logger("Reference verification skipped: " + report["skipped"])
        return report
    if not bib_path.exists():
        report["skipped"] = "no references.bib in the run directory"
        logger("Reference verification skipped: " + report["skipped"])
        return report
    tex = tex_path.read_text(encoding="utf-8", errors="replace")
    bib_text = bib_path.read_text(encoding="utf-8", errors="replace")
    references = parse_bibtex(bib_text)
    if not references:
        report["skipped"] = "references.bib parsed to zero entries"
        logger("Reference verification skipped: " + report["skipped"])
        return report

    block = _reference_verification_config(config)
    target_share = float(block.get("target_share", 0.95))
    min_share = float(block.get("min_share", 0.90))
    report["target_share"] = target_share
    report["min_share"] = min_share

    transport, transport_mode = _build_transport(config, logger)
    report["network"] = {"mode": transport_mode}
    if transport is None:
        verification = _verification_without_network(
            references,
            "reference verification is disabled or had no network transport",
        )
        logger(
            "Reference verification: no network transport; "
            + str(len(references))
            + " references unverified"
        )
    else:
        try:
            verification = verify_references(references, transport)
        except Exception as exc:  # noqa: BLE001 - a verifier must not abort a run
            verification = _verification_without_network(
                references, f"verification failed: {type(exc).__name__}: {exc}"
            )
            logger("Reference verification failed unexpectedly: " + str(exc))
        if hasattr(transport, "stats_dict"):
            try:
                report["network"].update(transport.stats_dict())
            except Exception:  # noqa: BLE001 - stats are diagnostics
                pass

    counts = verification.get("counts", {})
    n = int(verification.get("n", len(references)))
    resolved = int(verification.get("verified", counts.get(RESOLVED, 0)))
    transient = int(
        verification.get("unresolved_transient", counts.get(UNRESOLVED_TRANSIENT, 0))
    )
    unresolved = int(verification.get("unresolved", counts.get(UNRESOLVED, 0)))
    not_found = int(counts.get(NOT_FOUND, 0))
    share_before = round(resolved / n, 4) if n else 0.0
    report.update(
        {
            "n": n,
            "verified": resolved,
            "not_found": not_found,
            "unresolved": unresolved,
            "unresolved_transient": transient,
            "verified_share": share_before,
            "verified_share_before": share_before,
            "counts": counts,
            "resolutions": verification.get("resolutions", []),
            "placeholder_authors": verification.get("placeholder_authors", []),
        }
    )
    logger(
        "Reference verification: "
        + str(resolved)
        + "/"
        + str(n)
        + " verified ("
        + f"{share_before:.1%}"
        + "), "
        + str(not_found)
        + " not found, "
        + str(transient)
        + " transient, "
        + str(unresolved)
        + " unresolved"
    )

    resolution_by_key = {
        str(item.get("key")): item for item in verification.get("resolutions", [])
    }
    bad_keys: dict[str, str] = {}
    for key in verification.get("not_found_keys", []) or []:
        bad_keys[str(key)] = "not_found"
    for reference in references:
        if reference.placeholder_author:
            previous = bad_keys.get(reference.key)
            bad_keys[reference.key] = (
                "placeholder_author+not_found" if previous else "placeholder_author"
            )
    report["bad_keys"] = dict(sorted(bad_keys.items()))

    if bad_keys:
        tex, rewritten, deleted, deferred = _fix_reference_sentences(
            tex, bad_keys, rewrite_sentences, logger
        )
    else:
        rewritten, deleted, deferred = [], [], []
    tex, placeholder_deleted = _delete_placeholder_prose(tex, logger)
    deleted.extend(placeholder_deleted)

    findings = validate_post_fix(tex, forbidden_keys=bad_keys.keys())
    report.update(
        {
            "rewritten": len(rewritten),
            "deleted": len(deleted),
            "rewritten_sentences": rewritten,
            "deleted_sentences": deleted,
            "deferred_sentences": deferred,
            "validation_findings": findings,
            "validator_ok": not findings,
        }
    )

    final_cited = cited_keys(tex)
    final_cited.discard("*")
    remaining_bad = sorted(set(bad_keys) & final_cited)
    removable_bad = set(bad_keys) - set(remaining_bad)
    report["bad_keys_remaining"] = remaining_bad
    if remaining_bad:
        logger(
            "Reference fix left bad references cited (structured context): "
            + ", ".join(remaining_bad)
        )

    kept_references = [
        reference for reference in references if reference.key not in removable_bad
    ]
    cited_kept = [
        reference for reference in kept_references if reference.key in final_cited
    ]
    to_list = cited_kept or kept_references
    bibliography_report: dict[str, Any] = {
        "rebuilt": False,
        "n_entries": len(to_list),
    }
    terms = _protected_terms(config)
    rebuild_allowed = (
        transport is not None
        and resolved > 0
        and not remaining_bad
        and bool(block.get("rebuild_bibliography", True))
    )
    if rebuild_allowed:
        try:
            records, stats = enrich_with_crossref(
                to_list, transport, protected_terms=terms, log=logger
            )
            new_bib = build_bibliography(records, mark_unverified=True)
        except Exception as exc:  # noqa: BLE001 - fall back to the old entries
            logger(f"Bibliography rebuild failed: {type(exc).__name__}: {exc}")
            new_bib = ""
            records, stats = [], None
        if new_bib:
            bib_path.write_text(new_bib, encoding="utf-8")
            bibliography_report = {"rebuilt": True, "n_entries": len(records)}
            if stats is not None:
                bibliography_report.update(stats.to_dict())
            logger(
                "Bibliography rebuilt from Crossref metadata: "
                + str(len(records))
                + " entries"
            )
    if not bibliography_report["rebuilt"]:
        stripped_bib, removed_entries = remove_bib_entries(bib_text, removable_bad)
        if removed_entries:
            bib_path.write_text(stripped_bib, encoding="utf-8")
        bibliography_report["entries_removed"] = removed_entries
        logger(
            "Bibliography entries removed for unverifiable references: "
            + str(removed_entries)
        )
    report["bibliography"] = bibliography_report

    # PHASE1I section 5.4 (I33/K17): the completeness gate runs on the
    # bibliography the paper will actually carry, and drops any entry a reader
    # cannot check together with its citations. The release path re-checks the
    # written file and fails closed if an incomplete entry survived.
    final_bib_text = ""
    if bib_path.exists():
        final_bib_text = bib_path.read_text(encoding="utf-8", errors="replace")
    gated_bib, gated_tex, completeness = completeness_gate(
        final_bib_text, tex, log=logger
    )
    if completeness["entries_removed"] or gated_tex != tex:
        if gated_bib != final_bib_text:
            bib_path.write_text(gated_bib, encoding="utf-8")
        tex = gated_tex
    report["completeness"] = completeness

    tex_path.write_text(tex, encoding="utf-8", errors="replace")

    after_n = len(kept_references)
    after_verified = sum(
        1
        for reference in kept_references
        if str(resolution_by_key.get(reference.key, {}).get("status", "")) == RESOLVED
        and reference.key not in bad_keys
    )
    share_after = round(after_verified / after_n, 4) if after_n else 1.0
    report["verified_share_after"] = share_after
    report["verified_share"] = share_after
    report["below_target"] = share_after < target_share
    report["ok"] = (
        bool(not remaining_bad)
        and after_n > 0
        and share_after >= min_share
        and not any(
            finding.get("code") == "forbidden_key_remaining" for finding in findings
        )
    )
    # The completeness gate fails closed: an incomplete reference the paper
    # still carries is not a release-clean bibliography.
    if report.get("completeness", {}).get("remaining_incomplete"):
        report["ok"] = False

    report_doc = {
        key: report[key]
        for key in (
            "counts",
            "n",
            "verified",
            "not_found",
            "unresolved",
            "unresolved_transient",
            "verified_share",
            "verified_share_before",
            "verified_share_after",
            "target_share",
            "min_share",
            "below_target",
            "ok",
            "bad_keys",
            "bad_keys_remaining",
            "placeholder_authors",
            "rewritten_sentences",
            "deleted_sentences",
            "deferred_sentences",
            "validation_findings",
            "bibliography",
            "completeness",
            "network",
        )
    }
    report_doc["resolutions"] = report["resolutions"]
    report_doc["generated_by"] = "src.citations.verify_and_fix_references"
    report_doc["phase"] = "1d"
    report_path = run / "references_verification.json"
    try:
        report_path.write_text(
            json.dumps(report_doc, indent=2, default=str) + "\n", encoding="utf-8"
        )
        report["report_path"] = str(report_path)
    except OSError as exc:
        logger(f"Could not write references_verification.json: {exc}")

    rewrites_path = run / "reference_rewrites.json"
    if rewritten or deleted or deferred:
        try:
            rewrites_path.write_text(
                json.dumps(
                    {
                        "rewritten_sentences": rewritten,
                        "deleted_sentences": deleted,
                        "deferred_sentences": deferred,
                        "bad_keys": report["bad_keys"],
                    },
                    indent=2,
                    default=str,
                )
                + "\n",
                encoding="utf-8",
            )
        except OSError as exc:
            logger(f"Could not write reference_rewrites.json: {exc}")

    report["run_status_updated"] = _merge_run_status(run, deleted, report)
    if not report["ok"]:
        logger(
            "Reference verification is NOT release-clean: "
            + str(len(remaining_bad))
            + " bad reference(s) still cited, verified share "
            + f"{share_after:.1%} (min {min_share:.0%})"
        )
    return report


# ---------------------------------------------------------------------------
# Writer contract: cite only works retrieved and cited for this run
# ---------------------------------------------------------------------------


def cited_works(
    paper_tex: str, papers: Optional[Iterable[dict]]
) -> list[dict[str, Any]]:
    """The retrieved works this manuscript actually cites, in citation order.

    The Writer is never required to cite every retrieved item (fixture F25:
    eight off-domain keyword collisions were strung into the manuscript as
    "methodological context"). The bibliography and any prompt block list only
    works that appear in a citation command in the current text.
    """
    if not paper_tex:
        return []
    order: list[str] = []
    seen: set[str] = set()
    for match in _CITE_CMD.finditer(paper_tex):
        for raw_key in match.group(1).split(","):
            key = raw_key.strip()
            if not key or key == "*" or key in seen:
                continue
            seen.add(key)
            order.append(key)
    by_key = {
        sanitize_key(str(paper.get("paperId") or "")): paper
        for paper in (papers or [])
    }
    return [by_key[key] for key in order if key in by_key]


def writer_bibliography_entries(
    papers: Optional[Iterable[dict]],
) -> list[dict[str, Any]]:
    """Normalize retrieved paper records into bibliography entries.

    Used for the Writer prompt block: the exact citation keys and the
    formatted entry each key refers to, so the Writer cannot invent a key or a
    reference list entry.
    """
    entries: list[dict[str, Any]] = []
    for paper in papers or []:
        key = sanitize_key(str(paper.get("paperId") or ""))
        if not key or key == "unknown":
            continue
        authors = paper.get("authors") or []
        if isinstance(authors, str):
            authors = [authors]
        entries.append(
            {
                "key": key,
                "authors": tuple(str(author) for author in authors if str(author).strip()),
                "year": paper.get("year"),
                "title": str(paper.get("title") or ""),
                "container_title": str(paper.get("venue") or ""),
                "doi": normalize_doi(paper.get("doi")),
                "url": str(paper.get("url") or ""),
            }
        )
    return entries


def format_cited_works_block(papers: Optional[Iterable[dict]]) -> str:
    """Prompt block: the works this run may cite, with keys and entries.

    Wording is part of the contract: a work is cited because a sentence needs
    it, not because retrieval returned it.
    """
    entries = writer_bibliography_entries(papers)
    if not entries:
        return ""
    block = format_bibliography_block(entries)
    header = (
        "## Works Retrieved and Verified for This Run\n\n"
        "Cite only these works. A work is cited only where it supports the "
        "sentence; never add a citation because an item was retrieved, and "
        "never cite every retrieved item. The reference list contains exactly "
        "the works cited in the text.\n\n"
    )
    return header + block



# ---------------------------------------------------------------------------
# PHASE 1d section 2.1/2.4: reference-existence checks (fixture F24)
# ---------------------------------------------------------------------------
#
# F24 is a verifier lie, not a paper defect: the p1j report said 40 references
# were unresolved and the post-hoc cleanup deleted four real ones. The checks
# below make that failure visible from the artifact side and from the live side:
#
#   audit_verification_report(report_path)  -- read an existing
#       references_verification.json and return the defects it proves. This is
#       the deterministic, offline path the fixture-recall harness uses: the
#       fixture's old report has 40 unresolved (HTTP 429), 0 not_found.
#   check_reference_existence(bib_path)     -- verify a bibliography with the
#       production transport and report not_found/unresolved_transient honestly.
#
# Neither ever reports not_found for a transient (429/5xx/timeout/network)
# failure. That is the F24 contract.

#: A verification report whose share of resolved references is below this is
#: not a clean report. The section 2.4 target is 95%; the block floor is 90%.
_REPORT_MIN_SHARE = 0.90
_REPORT_TARGET_SHARE = 0.95
_TRANSIENT_DETAIL_RE = re.compile(
    r"HTTP (?:408|425|429|5\d\d)|timeout|timed out|Connection|connection "
    r"error|Temporary failure|rate.?limit|CERTIFICATE|SSL|socket",
    re.IGNORECASE,
)


def classify_verification_detail(detail: str) -> str:
    """Classify a verifier detail string: transient or a genuine verdict."""
    text = str(detail or "")
    if not text:
        return "unknown"
    if "CERTIFICATE" in text.upper() or "SSL" in text.upper():
        return "tls"
    if re.search(r"HTTP (?:408|425|429|5\d\d)", text):
        return "rate_limited" if "429" in text else "server_error"
    if re.search(r"timeout|timed out|Connection|socket|Temporary failure", text, re.I):
        return "network"
    return "ambiguous"


def audit_verification_report(report_path: Any) -> list[dict[str, Any]]:
    """Defects proved by an existing references_verification.json.

    Read-only, offline, deterministic. Used by the fixture-recall harness: the
    fixture's own report (resolved=22, unresolved=40, not_found=0, every
    unresolved detail an HTTP 429) must produce findings that fail the release.
    A transient failure is reported as reference_not_verified, never as a
    not_found verdict about the paper.

    Codes:
      reference_not_verified (kind rate_limited/server_error/network/tls/
        ambiguous) -- a source could not verify the reference;
      reference_not_verified (kind transient_misclassified_not_found) -- the
        old verifier recorded not_found although its own detail says 429/5xx;
      reference_not_found -- the report itself says a reference does not exist;
      reference_verified_share_low -- fewer than 90% resolved;
      reference_verification_incomplete -- all_verified is false;
      reference_verification_report_missing/invalid -- no readable report.
    """
    path = Path(report_path)
    if path.is_dir():
        path = path / "references_verification.json"
    findings: list[dict[str, Any]] = []

    def add(
        code: str, kind: str, key: str, snippet: str, message: str
    ) -> None:
        findings.append(
            {
                "code": code,
                "kind": kind,
                "key": str(key or ""),
                "where": str(path),
                "snippet": " ".join(str(snippet or "").split())[:240],
                "message": message,
            }
        )

    if not path.exists():
        add(
            "reference_verification_report_missing",
            "missing_report",
            "",
            "",
            "no references_verification.json to audit",
        )
        return findings
    try:
        report = json.loads(path.read_text(encoding="utf-8", errors="replace"))
    except (OSError, ValueError) as exc:
        add(
            "reference_verification_report_invalid",
            "invalid_report",
            "",
            str(exc),
            "references_verification.json is not readable JSON",
        )
        return findings
    if not isinstance(report, dict):
        add(
            "reference_verification_report_invalid",
            "invalid_report",
            "",
            "",
            "references_verification.json is not a JSON object",
        )
        return findings

    counts = report.get("counts") or {}
    resolutions = [
        item for item in (report.get("resolutions") or []) if isinstance(item, dict)
    ]
    n = int(report.get("n") or len(resolutions))
    resolved_count = int(counts.get(RESOLVED, report.get("verified", 0)) or 0)
    not_found_from_counts = int(counts.get(NOT_FOUND, 0) or 0)
    not_found_keys = {
        str(key) for key in (report.get("not_found_keys") or [])
    }

    saw_transient = False
    for entry in resolutions:
        status = str(entry.get("status") or "")
        if status == RESOLVED:
            continue
        detail = str(entry.get("detail") or "")
        attempts = " ".join(str(item) for item in (entry.get("attempts") or []))
        kind = classify_verification_detail(detail + " " + attempts)
        transient = kind in ("rate_limited", "server_error", "network", "tls")
        saw_transient = saw_transient or transient
        key = entry.get("key") or ""
        if status == NOT_FOUND:
            # A not_found whose own detail says 429/5xx is the F24 bug: a busy
            # source was converted into a verdict about the reference.
            if transient:
                add(
                    "reference_not_verified",
                    "transient_misclassified_not_found",
                    key,
                    detail or attempts,
                    "the report calls this reference not_found although its own "
                    "detail is a transient failure (" + kind + "); it is a "
                    "verifier failure, not a bad reference",
                )
            else:
                add(
                    "reference_not_found",
                    "not_found",
                    key,
                    detail,
                    "the report says this reference does not exist",
                )
            continue
        add(
            "reference_not_verified",
            kind,
            key,
            detail or attempts or status,
            "the reference could not be verified (" + kind + "); it must not "
            "count as not_found and it must not be assumed verified",
        )

    for key in sorted(not_found_keys):
        if not any(
            entry.get("key") == key and entry.get("code") == "reference_not_found"
            for entry in findings
        ):
            add(
                "reference_not_found",
                "not_found",
                key,
                "",
                "the report lists this reference as not_found",
            )

    share = (resolved_count / n) if n else 0.0
    if n and share < _REPORT_MIN_SHARE:
        add(
            "reference_verified_share_low",
            "verified_share_low",
            "",
            f"{resolved_count}/{n} resolved ({share:.1%})",
            "fewer than 90% of references are verified (target 95%): the "
            "release gate's reference_not_verified condition",
        )
    elif n and share < _REPORT_TARGET_SHARE:
        add(
            "reference_verified_share_low",
            "below_target_share",
            "",
            f"{resolved_count}/{n} resolved ({share:.1%})",
            "verified share is between the 90% block floor and the 95% target",
        )
    if report.get("all_verified") is False and (not n or share >= _REPORT_MIN_SHARE):
        add(
            "reference_verification_incomplete",
            "all_verified_false",
            "",
            "",
            "the report says all_verified is false",
        )
    if not_found_from_counts and not any(
        entry.get("code") == "reference_not_found" for entry in findings
    ):
        add(
            "reference_not_found",
            "not_found",
            "",
            str(not_found_from_counts) + " not_found entries in counts",
            "the report counts not_found references",
        )
    return findings


def check_reference_existence(
    bib_path_or_run_dir: Any,
    config: Optional[dict[str, Any]] = None,
    *,
    transport: Optional[Transport] = None,
    cache_dir: Optional[str] = None,
    min_share: float = _REPORT_MIN_SHARE,
) -> dict[str, Any]:
    """Verify a bibliography and report existence honestly (fixture F24).

    Returns a dict with code reference_existence_check, ok, n, verified,
    not_found, unresolved, unresolved_transient, verified_share and findings
    (reference_not_found / reference_not_verified). A transient failure is
    never reported as not_found.

    The production transport is used unless one is injected; with the disk
    cache warm this is a cached run, and with no network every reference is
    reported unresolved_transient rather than not_found.
    """
    source = Path(bib_path_or_run_dir)
    bib_path = source / "references.bib" if source.is_dir() else source
    result: dict[str, Any] = {
        "code": "reference_existence_check",
        "ok": False,
        "path": str(bib_path),
        "n": 0,
        "verified": 0,
        "not_found": 0,
        "unresolved": 0,
        "unresolved_transient": 0,
        "verified_share": 0.0,
        "findings": [],
    }
    if not bib_path.exists():
        result["findings"].append(
            {
                "code": "reference_not_verified",
                "kind": "missing_bibliography",
                "where": str(bib_path),
                "snippet": "",
                "message": "no references.bib to verify",
            }
        )
        return result
    references = parse_bibtex(
        bib_path.read_text(encoding="utf-8", errors="replace")
    )
    result["n"] = len(references)
    if not references:
        result["findings"].append(
            {
                "code": "reference_not_verified",
                "kind": "empty_bibliography",
                "where": str(bib_path),
                "snippet": "",
                "message": "references.bib parsed to zero entries",
            }
        )
        return result
    active = transport
    if active is None:
        active = make_network_transport(config, cache_dir=cache_dir)
    summary = verify_references(references, active)
    counts = summary.get("counts") or {}
    n = int(summary.get("n") or len(references))
    verified = int(summary.get("verified", counts.get(RESOLVED, 0)))
    not_found = int(counts.get(NOT_FOUND, 0))
    transient = int(
        summary.get("unresolved_transient", counts.get(UNRESOLVED_TRANSIENT, 0))
    )
    unresolved = int(summary.get("unresolved", counts.get(UNRESOLVED, 0)))
    share = round(verified / n, 4) if n else 0.0
    result.update(
        {
            "n": n,
            "verified": verified,
            "not_found": not_found,
            "unresolved": unresolved,
            "unresolved_transient": transient,
            "verified_share": share,
        }
    )
    findings = result["findings"]
    for key in summary.get("not_found_keys") or []:
        findings.append(
            {
                "code": "reference_not_found",
                "kind": "not_found",
                "key": key,
                "where": str(bib_path),
                "snippet": "",
                "message": "no public metadata source has this reference",
            }
        )
    for key in summary.get("transient_keys") or []:
        findings.append(
            {
                "code": "reference_not_verified",
                "kind": "transient",
                "key": key,
                "where": str(bib_path),
                "snippet": "",
                "message": "a source was rate-limited or unreachable; re-run "
                "later. This is not evidence that the reference is bad.",
            }
        )
    for key in summary.get("unresolved_keys") or []:
        findings.append(
            {
                "code": "reference_not_verified",
                "kind": "ambiguous",
                "key": key,
                "where": str(bib_path),
                "snippet": "",
                "message": "sources answered but none matched confidently",
            }
        )
    if share < min_share:
        findings.append(
            {
                "code": "reference_verified_share_low",
                "kind": "verified_share_low",
                "where": str(bib_path),
                "snippet": f"{verified}/{n} verified ({share:.1%})",
                "message": "fewer than 90% of references are verified "
                "(target 95%)",
            }
        )
    result["ok"] = (
        n > 0
        and not_found == 0
        and share >= min_share
    )
    return result

