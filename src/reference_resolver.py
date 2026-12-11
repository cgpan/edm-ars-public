r"""Every reference must resolve somewhere, or say that it did not.

Audit section 7: "Citation verification: every reference must resolve via
Semantic Scholar, Crossref or arXiv." The existing pipeline reconciles citation
KEYS against bib ENTRIES (src/citations.py) -- it can tell you that a \cite has
no entry, and nothing about whether the entry describes a real paper. A
fabricated reference with a plausible author list passes that check.

This module resolves each entry against the public metadata sources, in the
Phase 1d order required by PHASE1D_INSTRUCTIONS.md section 2.4:

    Crossref -> OpenAlex -> Semantic Scholar -> arXiv

and returns one of exactly three states per reference:

    resolved    -- a source returned a record whose title matches
    not_found   -- every source answered and none matched
    unresolved  -- a source failed (network, HTTP error, unparsable)

"unresolved" is not "not_found" and is never reported as a pass. A verification
run that could not reach the network must not look like a bibliography nobody
found fault with.

The Phase 1c failure on the fixture (40 "unresolved" references out of 62, all
of which exist) was rate limiting, not bad references: the committed
default_transport sent unauthenticated requests with no User-Agent, no retry
and no backoff, and the sources answered HTTP 429. Worse, the aggregation then
turned "Crossref was busy" plus "arXiv has no record" into not_found, and the
post-hoc cleanup deleted four REAL references. The fix is therefore two-part:
a polite transport (descriptive User-Agent, exponential backoff, Retry-After,
per-host rate limits, disk cache) and a fourth state, UNRESOLVED_TRANSIENT,
which a busy source can produce but NOT_FOUND cannot. certifi is still passed
explicitly because a python.org Python on macOS has no system CA store; that
is an environment guarantee, not the Phase 1c cause.

Transport is injected (a callable taking (url, params) and returning
(text, status)), so every rule below is testable offline with no network. The
production transport, ReferenceTransport, adds:

* the certifi CA bundle for TLS. A python.org Python on macOS has no system CA
  store, so CERTIFICATE_VERIFY_FAILED is an environment defect, not a fact
  about the reference. TLS is never disabled. (This was NOT the Phase 1c
  cause -- the system interpreter had the same certifi bundle requests uses --
  but it makes the environment failure impossible.);
* retries with exponential backoff on transport errors and HTTP 429/5xx,
  honouring Retry-After;
* a per-host rate limiter. arXiv asks for one request every three seconds and
  Semantic Scholar's unauthenticated pool is shared, so hammering them turns a
  verifiable bibliography into a report full of 429s;
* an on-disk response cache under .cache/references/ so re-verifying a
  released paper is free and deterministic.

Books and reports without a DOI are verified through OpenAlex title search, or
by ISBN when the bibliography carries one; DOIs resolve directly at Crossref
before any title search runs.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Optional
from urllib.parse import quote, urlsplit

import certifi
import requests

RESOLVED = "resolved"
NOT_FOUND = "not_found"
UNRESOLVED = "unresolved"
#: A source did not answer (HTTP 429/5xx, timeout, connection error). This is
#: NOT a verdict about the reference: the Phase 1c verifier turned 40 rate-
#: limited lookups into a bibliography nobody could verify, and the post-hoc
#: cleanup then deleted four REAL references because one source was merely
#: busy. A transient failure can never produce NOT_FOUND.
UNRESOLVED_TRANSIENT = "unresolved_transient"

#: Statuses that mean "the source could not answer". They are retried by the
#: transport and, when exhausted, reported as UNRESOLVED_TRANSIENT.

#: Title similarity above which two records are the same paper. 0.80 is the
#: same threshold src/citations.py uses for de-duplication, kept identical so
#: "the same paper" means the same thing in both places.
MATCH_THRESHOLD = 0.80

#: Author strings the pipeline writes when it has no author. A reference with
#: one of these is not citable: "Author, U. (2025)" is what the Phase 1d
#: fixture shows in the reference list, and "Author (2025)" in the prose.
PLACEHOLDER_AUTHOR_RE = re.compile(
    r"^(?:"
    r"author(?:\s*,?\s*u\.?)?"
    r"|unknown(?:\s+author)?"
    r"|anon(?:ymous)?"
    r"|todo|tbd|xxx"
    r"|[a-z]\.?\s*,?\s*[a-z]\.?"
    r")$",
    re.IGNORECASE,
)

Transport = Callable[[str, dict[str, Any]], tuple[str, int]]

#: Public metadata endpoints. All are unauthenticated public APIs; no API key
#: is ever sent or stored.
CROSSREF_WORK_URL = "https://api.crossref.org/works"
CROSSREF_SEARCH_URL = "https://api.crossref.org/works"
OPENALEX_WORKS_URL = "https://api.openalex.org/works"
SEMANTIC_SCHOLAR_SEARCH_URL = "https://api.semanticscholar.org/graph/v1/paper/search"
SEMANTIC_SCHOLAR_PAPER_URL = "https://api.semanticscholar.org/graph/v1/paper"
ARXIV_QUERY_URL = "https://export.arxiv.org/api/query"

#: Hosts we query, with the minimum interval between two requests. arXiv's
#: terms ask for one request every three seconds; the others are politeness
#: for shared unauthenticated pools. The limiter can only slow a caller down.
HOST_MIN_INTERVAL_S: dict[str, float] = {
    "export.arxiv.org": 3.0,
    "api.semanticscholar.org": 1.0,
    "api.openalex.org": 0.1,
    "api.crossref.org": 0.05,
}

RETRYABLE_STATUSES = frozenset({408, 425, 429, 500, 502, 503, 504})


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Reference:
    """One bibliography entry, reduced to what can be checked."""

    key: str
    title: str
    authors: tuple[str, ...] = ()
    year: Optional[int] = None
    doi: Optional[str] = None
    isbn: Optional[str] = None
    url: Optional[str] = None
    eprint: Optional[str] = None
    entry_type: str = ""
    #: Every field exactly as parsed from the .bib entry. The bibliography
    #: builder never has to invent a value the entry did not carry.
    raw: dict[str, str] = field(default_factory=dict)

    @property
    def usable(self) -> bool:
        return bool(self.title.strip())

    @property
    def placeholder_author(self) -> bool:
        """True when the entry cannot be attributed to a real author."""
        return has_placeholder_author(self.authors)


def has_placeholder_author(authors: Iterable[str]) -> bool:
    """Whether an author list is empty or made only of placeholder strings."""
    names = [str(a).strip() for a in (authors or ()) if str(a).strip()]
    if not names:
        return True
    if len(names) == 1 and not re.search(r"[A-Za-z]", names[0]):
        return True
    return all(PLACEHOLDER_AUTHOR_RE.match(name) for name in names)


def normalize_doi(raw: Any) -> str:
    """Bare DOI (10.x/y) from whatever form a record carries."""
    doi = str(raw or "").strip()
    if not doi:
        return ""
    # A Phase 1c escaping pass put a TeX-escaped underscore inside a DOI
    # (10.33009/fsop\_jpss137190). An identifier is not prose: unescape it
    # before matching, or the DOI looks wrong to Crossref and to the reader.
    doi = doi.replace("\\_", "_").replace("\\&", "&").replace("\\%", "%")
    doi = re.sub(r"^(?:https?://)?(?:dx\.)?doi\.org/", "", doi, flags=re.I)
    doi = re.sub(r"^doi:\s*", "", doi, flags=re.I)
    doi = doi.strip().rstrip(".")
    return doi if doi.lower().startswith("10.") else ""


def normalize_isbn(raw: Any) -> str:
    """ISBN-10/13 digits (and X), from whatever form a record carries."""
    text = re.sub(r"[^0-9Xx]", "", str(raw or ""))
    if len(text) == 10 and re.fullmatch(r"\d{9}[\dXx]", text):
        return text.upper()
    if len(text) == 13 and re.fullmatch(r"\d{13}", text):
        return text
    return ""


@dataclass
class Resolution:
    reference: Reference
    status: str
    source: str = ""
    matched_title: str = ""
    matched_id: str = ""
    score: float = 0.0
    detail: str = ""
    attempts: list[str] = field(default_factory=list)
    #: True when a DOI in the entry resolved at Crossref to the same work.
    doi_verified: bool = False
    #: A DOI was present but pointed at a different work (or nowhere).
    doi_mismatch: bool = False

    @property
    def verified(self) -> bool:
        return self.status == RESOLVED

    def to_dict(self) -> dict[str, Any]:
        return {
            "key": self.reference.key,
            "title": self.reference.title,
            "status": self.status,
            "source": self.source,
            "matched_title": self.matched_title,
            "matched_id": self.matched_id,
            "score": round(self.score, 3),
            "detail": self.detail,
            "attempts": list(self.attempts),
            "doi_verified": self.doi_verified,
            "doi_mismatch": self.doi_mismatch,
        }


# ---------------------------------------------------------------------------
# Title matching
# ---------------------------------------------------------------------------


def _tokens(title: str) -> set[str]:
    return {t for t in re.findall(r"[a-z0-9]+", (title or "").lower()) if len(t) > 2}


def title_similarity(a: str, b: str) -> float:
    """Jaccard similarity on content words, in [0, 1]."""
    ta, tb = _tokens(a), _tokens(b)
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


def _first_title(item: dict[str, Any]) -> str:
    titles = item.get("title") or item.get("display_name") or ""
    if isinstance(titles, list):
        return str(titles[0]) if titles else ""
    return str(titles)


def _http_failure_status(status: int) -> str:
    """The resolution status for a non-200 HTTP answer.

    A 429 or 5xx is a busy source, not a missing paper: it must never be
    reported as not_found. Only a 4xx that authoritatively rejects the query
    is a non-transient failure.
    """
    if status == 0 or status in RETRYABLE_STATUSES:
        return UNRESOLVED_TRANSIENT
    return UNRESOLVED


def _crossref_item(doi: str, transport: Transport) -> Optional[dict[str, Any]]:
    """The full Crossref record for doi, or None when Crossref has none."""
    url = CROSSREF_WORK_URL + "/" + quote(doi, safe="/")
    body, status = transport(url, {})
    if status == 404:
        return None
    if status != 200:
        raise _SourceError(f"Crossref DOI lookup HTTP {status}", transient=_is_transient_status(status))
    try:
        payload = json.loads(body)
    except (ValueError, TypeError):
        raise _SourceError("Crossref response was not JSON")
    message = payload.get("message") if isinstance(payload, dict) else None
    return message if isinstance(message, dict) else None


def _is_transient_status(status: int) -> bool:
    return status == 0 or status in RETRYABLE_STATUSES


class _SourceError(RuntimeError):
    """A source answered, but with an error rather than a record."""

    def __init__(self, message: str, *, transient: bool = False) -> None:
        super().__init__(message)
        self.transient = transient


# ---------------------------------------------------------------------------
# Source adapters. Each returns (status, matched_title, matched_id, detail).
# ---------------------------------------------------------------------------


def _crossref(reference: Reference, transport: Transport) -> tuple[str, str, str, str]:
    """Crossref: direct DOI first, then a bibliographic title search.

    The DOI is the strongest identifier a bibliography can carry. Resolving it
    first is both faster (one request, no fuzzy match) and safer: a title
    search can match a different paper with a similar title.
    """
    doi = normalize_doi(reference.doi)
    doi_note = ""
    if doi:
        try:
            item = _crossref_item(doi, transport)
        except _SourceError as exc:
            status = UNRESOLVED_TRANSIENT if exc.transient else UNRESOLVED
            return status, "", "", str(exc)
        if item is not None:
            title = _first_title(item)
            score = title_similarity(reference.title, title)
            if score >= MATCH_THRESHOLD:
                return RESOLVED, title, str(item.get("DOI") or doi), ""
            doi_note = f"DOI {doi} resolves to a different title"
        else:
            doi_note = f"DOI {doi} is not in Crossref"

    url = CROSSREF_SEARCH_URL
    params = {"query.bibliographic": reference.title, "rows": 3}
    body, status = transport(url, params)
    if status != 200:
        return _http_failure_status(status), "", "", f"Crossref HTTP {status}"
    try:
        items = (json.loads(body).get("message") or {}).get("items") or []
    except (ValueError, AttributeError):
        return UNRESOLVED, "", "", "Crossref response was not JSON"
    best = ("", 0.0, "")
    for item in items:
        title = _first_title(item)
        score = title_similarity(reference.title, title)
        if score > best[1]:
            best = (title, score, str(item.get("DOI") or ""))
    if best[1] >= MATCH_THRESHOLD:
        return RESOLVED, best[0], best[2], doi_note
    if not items:
        return NOT_FOUND, best[0], best[2], "Crossref has no record"
    detail = f"best Crossref title score {best[1]:.2f}"
    return UNRESOLVED, best[0], best[2], (doi_note + "; " + detail) if doi_note else detail


def _openalex(reference: Reference, transport: Transport) -> tuple[str, str, str, str]:
    """OpenAlex: ISBN filter for books, title search otherwise.

    OpenAlex is the section 2.4 fallback that keeps books and reports without a
    DOI verifiable: it indexes monographs and reports that Crossref does not.
    """
    isbn = normalize_isbn(reference.isbn)
    if isbn:
        url = OPENALEX_WORKS_URL
        params: dict[str, Any] = {
            "filter": f"isbn:{isbn}",
            "per-page": 3,
            "select": "id,doi,display_name",
        }
    else:
        if not reference.usable:
            return NOT_FOUND, "", "", "no title to search for"
        url = OPENALEX_WORKS_URL
        params = {
            "search": reference.title,
            "per-page": 3,
            "select": "id,doi,display_name",
        }
    body, status = transport(url, params)
    if status != 200:
        return _http_failure_status(status), "", "", f"OpenAlex HTTP {status}"
    try:
        results = json.loads(body).get("results") or []
    except (ValueError, AttributeError):
        return UNRESOLVED, "", "", "OpenAlex response was not JSON"
    best = ("", 0.0, "")
    for item in results:
        title = _first_title(item)
        score = title_similarity(reference.title, title)
        if score > best[1]:
            best = (
                title,
                score,
                str(item.get("doi") or item.get("id") or ""),
            )
    if best[1] >= MATCH_THRESHOLD:
        return RESOLVED, best[0], best[2], ""
    if not results:
        return NOT_FOUND, best[0], best[2], "OpenAlex has no record"
    return UNRESOLVED, best[0], best[2], f"best OpenAlex title score {best[1]:.2f}"


def _semantic_scholar(
    reference: Reference, transport: Transport
) -> tuple[str, str, str, str]:
    if not reference.usable:
        return NOT_FOUND, "", "", "no title to search for"
    url = SEMANTIC_SCHOLAR_SEARCH_URL
    params = {"query": reference.title, "limit": 3, "fields": "title,paperId"}
    body, status = transport(url, params)
    if status != 200:
        return _http_failure_status(status), "", "", f"Semantic Scholar HTTP {status}"
    try:
        data = json.loads(body).get("data") or []
    except (ValueError, AttributeError):
        return UNRESOLVED, "", "", "Semantic Scholar response was not JSON"
    best = ("", 0.0, "")
    for item in data:
        score = title_similarity(reference.title, item.get("title") or "")
        if score > best[1]:
            best = (item.get("title") or "", score, str(item.get("paperId") or ""))
    if best[1] >= MATCH_THRESHOLD:
        return RESOLVED, best[0], best[2], ""
    if not data:
        return NOT_FOUND, best[0], best[2], "Semantic Scholar has no record"
    return UNRESOLVED, best[0], best[2], f"best S2 title score {best[1]:.2f}"


def _arxiv(reference: Reference, transport: Transport) -> tuple[str, str, str, str]:
    """arXiv: the by-id lookup for an arxiv_ key, title phrase otherwise."""
    key = (reference.key or "").strip()
    id_match = re.fullmatch(r"arxiv_([0-9]{4}\.[0-9]{4,5})(?:v\d+)?", key, re.IGNORECASE)
    if id_match:
        return _arxiv_by_id(reference, transport, id_match.group(1))
    if not reference.usable:
        return NOT_FOUND, "", "", "no title to search for"
    url = ARXIV_QUERY_URL
    params = {"search_query": f'ti:"{reference.title}"', "max_results": 3}
    body, status = transport(url, params)
    if status != 200:
        return _http_failure_status(status), "", "", f"arXiv HTTP {status}"
    titles = re.findall(r"<title>(.*?)</title>", body, re.DOTALL)
    ids = re.findall(r"<id>(.*?)</id>", body, re.DOTALL)
    best = ("", 0.0, "")
    for index, raw in enumerate(titles[1:], start=1):  # first is the feed title
        title = re.sub(r"\s+", " ", raw).strip()
        score = title_similarity(reference.title, title)
        if score > best[1]:
            matched_id = ids[index] if index < len(ids) else ""
            best = (title, score, matched_id)
    if best[1] >= MATCH_THRESHOLD:
        return RESOLVED, best[0], best[2], ""
    if len(titles) <= 1:
        return NOT_FOUND, best[0], best[2], "arXiv has no record"
    return UNRESOLVED, best[0], best[2], f"best arXiv title score {best[1]:.2f}"


def _semantic_scholar_by_id(
    reference: Reference, transport: Transport
) -> tuple[str, str, str, str]:
    """Resolve an S2 paperId directly.

    The bibliography keys are Semantic Scholar paperIds (40 hex chars). A
    title search fails on short or generic titles ("Student Dropout
    Prediction") even when the record exists; the id endpoint does not.
    """
    key = (reference.key or "").strip()
    if not re.fullmatch(r"[0-9a-f]{40}", key):
        # This source does not apply. UNRESOLVED is the "not a verdict"
        # status; NOT_FOUND would override a real failure from the others.
        return UNRESOLVED, "", "", "not a Semantic Scholar paperId"
    url = f"{SEMANTIC_SCHOLAR_PAPER_URL}/{key}"
    body, status = transport(url, {"fields": "title,externalIds"})
    if status == 404:
        return NOT_FOUND, "", "", "Semantic Scholar has no record for this id"
    if status != 200:
        return _http_failure_status(status), "", "", f"Semantic Scholar id lookup HTTP {status}"
    try:
        item = json.loads(body)
    except (ValueError, AttributeError):
        return UNRESOLVED, "", "", "Semantic Scholar response was not JSON"
    title = item.get("title") or ""
    score = title_similarity(reference.title, title)
    if score >= MATCH_THRESHOLD:
        return RESOLVED, title, key, ""
    return UNRESOLVED, title, key, f"id record title score {score:.2f}"


def _arxiv_by_id(
    reference: Reference,
    transport: Transport,
    arxiv_id: Optional[str] = None,
) -> tuple[str, str, str, str]:
    """Resolve an arXiv id directly (from the key or an eprint field)."""
    key = (reference.key or "").strip()
    if arxiv_id is None:
        match = re.fullmatch(
            r"arxiv_([0-9]{4}\.[0-9]{4,5})(?:v\d+)?", key, re.IGNORECASE
        )
        if match:
            arxiv_id = match.group(1)
        else:
            eprint = str(reference.eprint or "").strip()
            candidate = re.sub(r"^arxiv:", "", eprint, flags=re.I)
            arxiv_id = candidate if re.fullmatch(
                r"[0-9]{4}\.[0-9]{4,5}(?:v\d+)?", candidate
            ) else None
    if not arxiv_id:
        return UNRESOLVED, "", "", "not an arXiv id"
    url = ARXIV_QUERY_URL
    body, status = transport(url, {"id_list": arxiv_id, "max_results": 1})
    if status != 200:
        return _http_failure_status(status), "", "", f"arXiv id lookup HTTP {status}"
    titles = re.findall(r"<title>(.*?)</title>", body, re.DOTALL)
    if len(titles) < 2:
        return NOT_FOUND, "", "", "arXiv has no record for this id"
    title = re.sub(r"\s+", " ", titles[1]).strip()
    score = title_similarity(reference.title, title)
    if score >= MATCH_THRESHOLD:
        return RESOLVED, title, "arxiv:" + arxiv_id, ""
    return UNRESOLVED, title, "arxiv:" + arxiv_id, f"id record title score {score:.2f}"


SOURCES: tuple[tuple[str, Callable[..., tuple[str, str, str, str]]], ...] = (
    ("crossref", _crossref),
    ("openalex", _openalex),
    ("semantic_scholar", _semantic_scholar),
    ("arxiv", _arxiv),
    ("semantic_scholar_id", _semantic_scholar_by_id),
    ("arxiv_id", _arxiv_by_id),
)

#: Adapters that only make sense for a particular shape of key. They are
#: skipped (as UNRESOLVED, never NOT_FOUND) when they do not apply.
_ID_SOURCES = frozenset({"semantic_scholar_id", "arxiv_id"})


def _source_applies(name: str, reference: Reference) -> bool:
    key = (reference.key or "").strip()
    if name == "semantic_scholar_id":
        return bool(re.fullmatch(r"[0-9a-f]{40}", key))
    if name == "arxiv_id":
        return bool(
            re.fullmatch(r"arxiv_[0-9]{4}\.[0-9]{4,5}(?:v\d+)?", key, re.IGNORECASE)
            or re.fullmatch(r"[0-9]{4}\.[0-9]{4,5}(?:v\d+)?", str(reference.eprint or ""))
        )
    return True


def resolve_reference(
    reference: Reference,
    transport: Transport,
    *,
    sources: Iterable[tuple[str, Callable[..., tuple[str, str, str, str]]]] = SOURCES,
) -> Resolution:
    """Try each source in order; stop at the first match.

    Four outcomes, and the distinction between the last two is the Phase 1d
    fix for fixture F24:

    * RESOLVED -- a source returned the work.
    * NOT_FOUND -- every applicable source answered authoritatively that the
      work does not exist. Used to rewrite or delete a citing sentence.
    * UNRESOLVED_TRANSIENT -- at least one source could not answer (429, 5xx,
      timeout, network error) and no source matched. NEVER evidence that the
      reference is bad; the caller must not remove it.
    * UNRESOLVED -- sources answered but none matched confidently; also not
      evidence that the reference is bad.
    """
    if not reference.usable:
        return Resolution(
            reference=reference,
            status=NOT_FOUND,
            detail="no title to search for",
        )

    attempts: list[str] = []
    saw_answer = False
    saw_transient = False
    saw_unresolved = False
    best_seen = ("", 0.0, "", "")
    doi = normalize_doi(reference.doi)
    doi_mismatch = False
    for name, adapter in sources:
        if name in _ID_SOURCES and not _source_applies(name, reference):
            continue
        try:
            status, title, matched_id, detail = adapter(reference, transport)
        except Exception as exc:  # noqa: BLE001 - a source is allowed to fail
            # A crashing adapter failed to answer; it did not disprove the
            # reference. Treat it as transient.
            attempts.append(f"{name}: error {type(exc).__name__}: {exc}")
            saw_transient = True
            continue
        attempts.append(f"{name}: {status}" + (f" ({detail})" if detail else ""))
        if status == RESOLVED:
            doi_verified = bool(doi) and normalize_doi(matched_id) == doi
            if doi and not doi_verified:
                doi_mismatch = True
            return Resolution(
                reference=reference,
                status=RESOLVED,
                source=name,
                matched_title=title,
                matched_id=matched_id,
                score=title_similarity(reference.title, title),
                detail=detail,
                attempts=attempts,
                doi_verified=doi_verified,
                doi_mismatch=doi_mismatch,
            )
        if status == NOT_FOUND:
            saw_answer = True
        elif status == UNRESOLVED_TRANSIENT:
            saw_transient = True
        elif status == UNRESOLVED:
            saw_unresolved = True
        if status in (NOT_FOUND, UNRESOLVED_TRANSIENT) and not best_seen[0]:
            best_seen = (title, title_similarity(reference.title, title), matched_id, name)
        if name == "crossref" and doi and (
            "resolves to a different title" in detail or "is not in Crossref" in detail
        ):
            doi_mismatch = True

    if saw_transient:
        # A busy source is not a verdict about the reference. This branch is
        # the direct fix for F24: a Crossref 429 plus an arXiv "no record"
        # used to produce not_found, and the post-hoc cleanup deleted a real
        # reference because of it.
        status = UNRESOLVED_TRANSIENT
    elif saw_answer:
        status = NOT_FOUND
    elif saw_unresolved:
        status = UNRESOLVED
    else:
        status = UNRESOLVED

    return Resolution(
        reference=reference,
        status=status,
        source=best_seen[3],
        matched_title=best_seen[0],
        matched_id=best_seen[2],
        score=best_seen[1],
        detail=attempts[-1] if attempts else "no sources configured",
        attempts=attempts,
        doi_mismatch=doi_mismatch,
    )


def crossref_metadata(doi: str, transport: Transport) -> Optional[dict[str, Any]]:
    """The Crossref message object for doi, or None when Crossref has none.

    Public metadata only. The caller decides what to do with a missing record;
    this function never invents one.
    """
    normalized = normalize_doi(doi)
    if not normalized:
        return None
    try:
        return _crossref_item(normalized, transport)
    except _SourceError:
        return None


def verify_references(
    references: Iterable[Reference],
    transport: Transport,
    **kwargs: Any,
) -> dict[str, Any]:
    """Resolve every reference and summarise.

    The summary separates NOT_FOUND from UNRESOLVED and from
    UNRESOLVED_TRANSIENT, because a bibliography a reader should not trust, a
    source that answered but did not match, and a source that was rate-limited
    are three different facts. Only NOT_FOUND may trigger the section 2.4
    sentence rewrite; a transient failure must be retried and reported, never
    converted into deletion.

    verified_share is the section 2.4 measurement (target 95%, block below
    90%); placeholder-author entries are counted separately because they are
    citable strings with no one to attribute the claim to.
    """
    resolutions = [resolve_reference(ref, transport, **kwargs) for ref in references]
    counts = {
        RESOLVED: 0,
        NOT_FOUND: 0,
        UNRESOLVED: 0,
        UNRESOLVED_TRANSIENT: 0,
    }
    for resolution in resolutions:
        counts[resolution.status] = counts.get(resolution.status, 0) + 1
    n = len(resolutions)
    resolved = counts[RESOLVED]
    unverified = n - resolved
    return {
        "counts": counts,
        "n": n,
        "verified": resolved,
        "unresolved": counts[UNRESOLVED],
        "unresolved_transient": counts[UNRESOLVED_TRANSIENT],
        "unverified": unverified,
        "all_verified": resolved == n and bool(resolutions),
        "verified_share": round(resolved / n, 4) if n else 0.0,
        "not_found_keys": [r.reference.key for r in resolutions if r.status == NOT_FOUND],
        "unresolved_keys": [r.reference.key for r in resolutions if r.status == UNRESOLVED],
        "transient_keys": [
            r.reference.key for r in resolutions if r.status == UNRESOLVED_TRANSIENT
        ],
        "placeholder_authors": [
            r.reference.key for r in resolutions if r.reference.placeholder_author
        ],
        "doi_mismatches": [r.reference.key for r in resolutions if r.doi_mismatch],
        "resolutions": [r.to_dict() for r in resolutions],
    }


# ---------------------------------------------------------------------------
# Production transport: certifi TLS, retries, rate limits, disk cache
# ---------------------------------------------------------------------------

#: Public endpoints only. The user agent identifies the tool, as Crossref's
#: polite pool asks; no credential is ever placed in a header.
DEFAULT_USER_AGENT = "EDM-ARS/6.0 (reference verifier; public metadata)"


@dataclass(frozen=True)
class TransportConfig:
    """Resolved verifier transport settings. Constructor defaults ship."""

    cache_dir: str = ".cache/references"
    cache_ttl_s: float = 7 * 24 * 3600.0
    timeout_s: float = 30.0
    max_attempts: int = 4
    backoff_base_s: float = 0.5
    backoff_max_s: float = 8.0
    user_agent: str = DEFAULT_USER_AGENT
    #: Crossref/OpenAlex polite-pool contact. Public, optional, never a key.
    mailto: str = ""

    @classmethod
    def from_config(cls, config: Optional[dict[str, Any]]) -> "TransportConfig":
        """Read the reference_verification block; defaults when absent."""
        raw = dict(config or {})
        block = raw.get("reference_verification") or raw.get("citation_verification") or {}
        known = set(cls.__dataclass_fields__)  # type: ignore[attr-defined]
        kwargs = {
            key: value
            for key, value in (block or {}).items()
            if key in known and value is not None
        }
        env_cache = os.environ.get("EDM_ARS_CACHE_DIR")
        if env_cache:
            kwargs["cache_dir"] = os.path.join(env_cache, "references")
        if isinstance(kwargs.get("cache_dir"), str) and kwargs["cache_dir"]:
            kwargs["cache_dir"] = str(kwargs["cache_dir"])
        return cls(**kwargs)


def ca_bundle() -> str:
    """The CA bundle every TLS connection must verify against."""
    return certifi.where()


def _cache_key(url: str, params: dict[str, Any]) -> str:
    raw = url + "?" + "&".join(f"{k}={params[k]}" for k in sorted(params))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:32]


class ReferenceTransport:
    """Cached, retried, rate-limited public-metadata transport.

    Callable as (url, params) -> (body, status) so the resolvers stay pure
    set arithmetic. TLS verification uses ca_bundle() and can never be turned
    off. Every successful request is cached on disk under .cache/references/
    so a second verification of a released paper is free.
    """

    #: Resolved at call time, so the offline test suite's no-op sleep applies.
    SLEEP: Callable[[float], None] = staticmethod(lambda seconds: time.sleep(seconds))
    CLOCK: Callable[[], float] = staticmethod(time.time)

    def __init__(
        self,
        config: Optional[TransportConfig] = None,
        *,
        session: Any = None,
        clock: Optional[Callable[[], float]] = None,
        sleep: Optional[Callable[[float], None]] = None,
        log: Optional[Callable[[str], None]] = None,
    ) -> None:
        self.config = config or TransportConfig()
        self.session = session if session is not None else requests
        self._clock = clock or ReferenceTransport.CLOCK
        self._sleep = sleep or ReferenceTransport.SLEEP
        self._log = log or (lambda message: None)
        self.ca_bundle = ca_bundle()
        self.stats: dict[str, Any] = {
            "hits": 0,
            "misses": 0,
            "requests": 0,
            "retries": 0,
            "errors": 0,
            "waits_s": 0.0,
            "error_messages": [],
        }
        self._last_request: dict[str, float] = {}
        if self.config.cache_dir:
            os.makedirs(self.config.cache_dir, exist_ok=True)

    # -- cache ---------------------------------------------------------
    def _cache_path(self, key: str) -> str:
        return os.path.join(self.config.cache_dir, key + ".json")

    def _read_cache(self, key: str) -> Optional[tuple[str, int]]:
        if not self.config.cache_dir:
            return None
        try:
            with open(self._cache_path(key), encoding="utf-8") as handle:
                payload = json.load(handle)
        except (OSError, json.JSONDecodeError):
            return None
        age = self._clock() - float(payload.get("stored_at", 0.0))
        if age > self.config.cache_ttl_s:
            return None
        body = payload.get("body")
        status = payload.get("status")
        if not isinstance(body, str) or not isinstance(status, int):
            return None
        return body, status

    def _write_cache(self, key: str, body: str, status: int) -> None:
        if not self.config.cache_dir:
            return
        payload = {"stored_at": self._clock(), "status": status, "body": body}
        try:
            fd, tmp = tempfile.mkstemp(dir=self.config.cache_dir, suffix=".tmp")
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(payload, handle)
            os.replace(tmp, self._cache_path(key))
        except OSError:  # pragma: no cover - a cache is best effort
            self.stats["errors"] += 1

    # -- rate limit ----------------------------------------------------
    def _min_interval(self, host: str) -> float:
        return HOST_MIN_INTERVAL_S.get(host, 0.0)

    def _wait_for_slot(self, host: str) -> None:
        interval = self._min_interval(host)
        if interval <= 0:
            return
        last = self._last_request.get(host)
        if last is not None:
            wait = last + interval - self._clock()
            if wait > 0:
                self.stats["waits_s"] += wait
                self._log(f"rate limit: waiting {wait:.2f}s before {host}")
                self._sleep(wait)
        self._last_request[host] = self._clock()

    # -- request/retry -------------------------------------------------
    def _request(self, url: str, params: dict[str, Any]) -> Any:
        kwargs: dict[str, Any] = {
            "params": params,
            "timeout": self.config.timeout_s,
            "headers": {"User-Agent": self.config.user_agent},
            "verify": self.ca_bundle,
        }
        return self.session.get(url, **kwargs)

    def _retry_delay(self, attempt: int, response: Any = None) -> float:
        retry_after = None
        headers = getattr(response, "headers", None) or {}
        try:
            raw = headers.get("Retry-After") if hasattr(headers, "get") else None
            if raw is not None:
                retry_after = float(str(raw).strip())
        except (TypeError, ValueError):
            retry_after = None
        base = self.config.backoff_base_s * (2 ** attempt)
        delay = min(self.config.backoff_max_s, base)
        if retry_after is not None and retry_after > 0:
            delay = min(self.config.backoff_max_s, max(delay, retry_after))
        return delay

    def __call__(self, url: str, params: dict[str, Any]) -> tuple[str, int]:
        effective = dict(params or {})
        if self.config.mailto and "mailto" not in effective:
            effective["mailto"] = self.config.mailto
        host = urlsplit(url).hostname or ""
        key = _cache_key(url, effective)
        cached = self._read_cache(key)
        if cached is not None:
            self.stats["hits"] += 1
            return cached
        self.stats["misses"] += 1

        last_body, last_status = "", 0
        last_error = ""
        for attempt in range(max(1, self.config.max_attempts)):
            self._wait_for_slot(host)
            try:
                response = self._request(url, effective)
            except Exception as exc:  # noqa: BLE001 - retried, then reported
                self.stats["errors"] += 1
                last_error = f"{type(exc).__name__}: {exc}"
                self.stats["error_messages"].append(last_error)
                if attempt < self.config.max_attempts - 1:
                    delay = self._retry_delay(attempt)
                    self.stats["retries"] += 1
                    self._log(
                        f"retry {attempt + 1}/{self.config.max_attempts} "
                        f"for {host} in {delay:.2f}s after {last_error}"
                    )
                    self._sleep(delay)
                    continue
                break
            self.stats["requests"] += 1
            status = int(getattr(response, "status_code", 0) or 0)
            body = getattr(response, "text", "") or ""
            last_body, last_status = body, status
            if status == 200:
                self._write_cache(key, body, status)
                return body, status
            if status in RETRYABLE_STATUSES and attempt < self.config.max_attempts - 1:
                delay = self._retry_delay(attempt, response)
                self.stats["retries"] += 1
                self._log(
                    f"retry {attempt + 1}/{self.config.max_attempts} "
                    f"for {host} in {delay:.2f}s after HTTP {status}"
                )
                self._sleep(delay)
                continue
            return body, status
        return last_body, last_status or 0

    def stats_dict(self) -> dict[str, Any]:
        return {
            "cache_dir": self.config.cache_dir,
            "ca_bundle": self.ca_bundle,
            "hits": self.stats["hits"],
            "misses": self.stats["misses"],
            "requests": self.stats["requests"],
            "retries": self.stats["retries"],
            "errors": self.stats["errors"],
            "waits_s": round(float(self.stats["waits_s"]), 3),
            "error_messages": list(self.stats["error_messages"])[-5:],
        }


def make_network_transport(
    config: Optional[dict[str, Any] | TransportConfig] = None,
    **overrides: Any,
) -> ReferenceTransport:
    """The production transport, with the section 2.4 TLS/retry/cache rules."""
    resolved = (
        config
        if isinstance(config, TransportConfig)
        else TransportConfig.from_config(config)
    )
    kwargs = {key: value for key, value in overrides.items() if value is not None}
    return ReferenceTransport(resolved, **kwargs)


def default_transport(url: str, params: dict[str, Any]) -> tuple[str, int]:
    """Single requests GET that verifies TLS against certifi.

    Kept as the low-level transport for callers that manage retries
    themselves; production callers use make_network_transport.
    """
    response = requests.get(
        url,
        params=params,
        timeout=30,
        headers={"User-Agent": DEFAULT_USER_AGENT},
        verify=ca_bundle(),
    )
    return response.text, response.status_code


# ---------------------------------------------------------------------------
# Reading references.bib
# ---------------------------------------------------------------------------

#: TeX escapes that appear in field values the pipeline wrote (titles, DOIs).
_BIB_UNESCAPES = (
    ("\\_", "_"),
    ("\\&", "&"),
    ("\\%", "%"),
    ("\\#", "#"),
    ("\\$", "$"),
    ("\\{", "{"),
    ("\\}", "}"),
)


def _unescape_bib_value(value: str) -> str:
    """Undo the single-level escapes a bibliography writer put in a field.

    The pipeline's own bibliography pass escaped "&" and "_" so pdflatex would
    compile; a reader of the value (verifier, rebuild) needs the underlying
    text. Escaped braces are unescaped last so they cannot be mistaken for
    field structure.
    """
    text = value
    for escaped, plain in _BIB_UNESCAPES[:-2]:
        text = text.replace(escaped, plain)
    for escaped, plain in _BIB_UNESCAPES[-2:]:
        text = text.replace(escaped, plain)
    return text


_ENTRY_RE = re.compile(r"@(\w+)\s*\{\s*([^,]+),", re.IGNORECASE)
_FIELD_RE = re.compile(r"(\w+)\s*=\s*(\{(?:[^{}]|\{[^{}]*\})*\}|\"[^\"]*\"|[^,\n]+)")


def parse_bibtex(text: str) -> list[Reference]:
    """Parse the fields this module checks; ignore the rest.

    A hand-rolled parser is deliberate: this runs on files this pipeline wrote
    and on files a model wrote, and a parse failure must not crash a
    verification run. Every parsed field is kept on Reference.raw so the
    bibliography builder can fall back to the entry's own metadata when a
    source does not answer.
    """
    references: list[Reference] = []
    for match in _ENTRY_RE.finditer(text or ""):
        entry_type = match.group(1).lower()
        key = match.group(2).strip()
        start = match.end()
        end = text.find("\n@", start)
        chunk = text[start: end if end != -1 else len(text)]
        fields: dict[str, str] = {}
        for field_match in _FIELD_RE.finditer(chunk):
            name = field_match.group(1).lower()
            value = field_match.group(2).strip()
            if value.startswith("{") and value.endswith("}"):
                value = value[1:-1]
            elif value.startswith('"') and value.endswith('"'):
                value = value[1:-1]
            fields[name] = _unescape_bib_value(value.strip())
        title = re.sub(r"[{}]", "", fields.get("title", "")).strip()
        authors = [
            a.strip()
            for a in re.split(r"\s+and\s+", fields.get("author", ""))
            if a.strip()
        ]
        year_match = re.search(r"\d{4}", fields.get("year", ""))
        references.append(
            Reference(
                key=key,
                title=title,
                authors=tuple(authors),
                year=int(year_match.group(0)) if year_match else None,
                doi=fields.get("doi") or None,
                isbn=fields.get("isbn") or None,
                url=fields.get("url") or None,
                eprint=fields.get("eprint") or None,
                entry_type=entry_type,
                raw=fields,
            )
        )
    return references


def querystring(params: dict[str, Any]) -> str:
    """Deterministic querystring, for logging which query was tried."""
    return "&".join(f"{k}={quote(str(v))}" for k, v in sorted(params.items()))


# ---------------------------------------------------------------------------
# PHASE 1f section 6 / H11: author names in the bibliography
# ---------------------------------------------------------------------------
#
# A reference list must never print an affiliation token as an author and must
# never hand biblatex a name it parses wrongly. The Phase 1e production papers
# printed "Dahal, P. P., & C., L. G. (2025)" (the compound family name
# "G. C." was parsed as a one-letter surname) and
# "Zhang, Y.-S., University, S. Y. N. C. S., ... & Beach, L. (2025)" (a
# Semantic Scholar record's author list carried institution names).
#
# The pipeline's retrieved-paper pool carries author names as free-text
# display names (Semantic Scholar "authors", OpenAlex authorships
# author.display_name). This block turns such a name into the canonical
# BibTeX form "Family, Given":
#
# * an institution phrase is stripped; a name that is only an institution is
#   not a person and is never emitted;
# * a trailing run of two or more initials is a compound family name
#   ("Laxmi G. C." -> "G. C., Laxmi"), which is the shape that defeated the
#   Phase 1e normalization;
# * lowercase surname particles ("van der", "von", "de la") stay with the
#   family name;
# * upper-case family names are normalized to name case.
#
# "Family, Given" is what biblatex consumes correctly for every one of those
# shapes; the legacy "Given Family" join only works when the family happens to
# be the last token. It is also what OpenAlex and Crossref hand back
# structured, so the authoritative-replacement path below never has to guess.

#: Words that denote an organisation, not a person.
_AFFILIATION_WORDS: frozenset[str] = frozenset(
    {
        "university", "universities", "college", "colleges", "institute",
        "institutes", "institution", "department", "departments", "dept",
        "faculty", "school", "schools", "centre", "centres", "center",
        "centers", "laboratory", "laboratories", "lab", "labs", "academy",
        "academies", "hospital", "hospitals", "consortium", "consortia",
        "foundation", "foundations", "council", "ministry", "bureau", "agency",
        "corporation", "corp", "incorporated", "inc", "ltd", "llc", "gmbh",
        "plc", "verlag", "universitat", "universite", "universidad",
        "universitaet", "hochschule",
    }
)

#: Place words that form the front of an institution phrase ("North Carolina
#: State University"). US states are included because the polluted Semantic
#: Scholar records carry them.
_PLACE_WORDS: frozenset[str] = frozenset(
    {
        "north", "south", "east", "west", "new", "northern", "southern",
        "eastern", "western", "central", "upper", "lower", "great",
        "alabama", "alaska", "arizona", "arkansas", "california", "carolina",
        "colorado", "connecticut", "dakota", "delaware", "florida", "georgia",
        "hawaii", "idaho", "illinois", "indiana", "iowa", "kansas", "kentucky",
        "louisiana", "maine", "maryland", "massachusetts", "michigan",
        "minnesota", "mississippi", "missouri", "montana", "nebraska",
        "nevada", "hampshire", "jersey", "mexico", "york", "ohio", "oklahoma",
        "oregon", "pennsylvania", "rhode", "island", "tennessee", "texas",
        "utah", "vermont", "virginia", "washington", "wisconsin", "wyoming",
        "columbia", "beach", "city", "county", "state",
    }
)

#: Family-name particles: a lowercase token after the first keeps the family
#: together ("Jan van der Berg" -> family "van der Berg").
_FAMILY_PARTICLES: frozenset[str] = frozenset(
    {
        "van", "von", "de", "del", "della", "der", "den", "des", "di", "da",
        "das", "dos", "du", "la", "le", "ter", "ten", "al", "el", "bin",
        "ibn", "mac", "mc", "o'",
    }
)

#: Honorifics a metadata source sometimes prefixes ("Dr.Yunshu Zhang").
#: The honorific is a whole word: a full stop or a space must follow it
#: (2026-11-17). Without that the pattern took the first letters of any name
#: that begins like one: "Drew A. Anderson" became "Anderson, ew A." (dev
#: round 105, psy_hsls_matheff_invariance: the reference list printed
#: "Anderson, e. A." and the run was blocked for a misparsed author), and
#: "Drasgow, Fritz", "Revelle, William", "Mroczek" or "Sirin" would lose
#: theirs. A name that is nothing but the honorific is still no person
#: ("Prof" alone returns ""), as before.
_HONORIFIC_RE = re.compile(
    r"^(?:professor|prof|mrs|mr|ms|mx|sir|dame|rev|dr)(?:\s*\.\s*|\s+|$)", re.IGNORECASE
)

#: Name suffixes kept after the given name ("Jr.", "III").
_NAME_SUFFIXES: frozenset[str] = frozenset(
    {"jr", "jr.", "sr", "sr.", "ii", "iii", "iv"}
)

#: An institution word ("North Carolina State University").
_INSTITUTION_WORD_RE = re.compile(
    r"\b(?:University|Universities|College|Institute|Institution|Department|"
    r"School|Faculty|Center|Centre|Laboratory|Academy|Hospital|Consortium|"
    r"Foundation|Council|Ministry|Bureau|Agency)\b",
    re.IGNORECASE,
)

#: Abbreviated institution tokens ("U. Maryland", "Univ. of X", "Dept. of X").
_INSTITUTION_ABBREVIATION_RE = re.compile(
    r"(?:\bU\.|\bUniv\.?|\bDept\.?)\s*(?:of\s+)?[A-Z]"
)


def _is_initials_token(token: str) -> bool:
    """True for a name token that is only initials ("P.", "JS")."""
    cleaned = token.strip().strip(",")
    if not cleaned or not cleaned[0].isupper():
        return False
    if len(cleaned) == 1:
        return True
    return bool(re.fullmatch(r"[A-Z]\.(?:[A-Z]\.?)?", cleaned))


def _has_initial(name: str) -> bool:
    return any(_is_initials_token(token) for token in str(name or "").split())


def _name_case(word: str) -> str:
    """Normalize an all-caps family/given token to name case."""
    if word.isupper() and len(word) > 1:
        return word.capitalize()
    return word


def _is_affiliation_word(token: str) -> bool:
    return token.strip(".,").lower() in _AFFILIATION_WORDS


def _strip_institution(name: str) -> tuple[str, bool, bool]:
    """Remove an institution phrase from a display name.

    Returns (person_part, had_institution, ambiguous). An empty person part
    means the value is an affiliation, not a person. Ambiguous is True when
    there are three or more tokens left before the institution wording, i.e.
    the split cannot tell an institution modifier ("Harvard") from a third
    name token ("Mary") -- the caller then replaces the record from an
    authoritative source instead of printing a guess.
    """
    text = " ".join(str(name or "").split())
    if not text:
        return "", False, False
    abbreviation = _INSTITUTION_ABBREVIATION_RE.search(text)
    if abbreviation:
        if abbreviation.start() == 0:
            return "", True, False
        return text[: abbreviation.start()].strip().strip(","), True, False
    match = _INSTITUTION_WORD_RE.search(text)
    if match is None:
        return text, False, False
    head_tokens = text[: match.start()].rstrip().split()
    cut = len(head_tokens)
    while cut > 0 and head_tokens[cut - 1].lower().strip(".,") in _PLACE_WORDS:
        cut -= 1
    person = " ".join(head_tokens[:cut]).strip().strip(",")
    # Whatever is left between the person and the institution word is a
    # modifier we cannot classify ("Harvard", "Boston"); refuse to guess and
    # let the authoritative lookup decide.
    ambiguous = bool(person) and len(person.split()) >= 3
    return person, True, ambiguous


def _canonical_author_name(name: str) -> str:
    """The ONE canonical BibTeX name form, from the shared bibliography helper.

    Lead round-3 arbitration: a three-part comma name is "von Last, Jr, First".
    src.bibliography.canonical_bibtex_author_name is the single implementation;
    the import is lazy because src.bibliography imports this module.
    """
    from src.bibliography import canonical_bibtex_author_name

    return canonical_bibtex_author_name(name)


def normalize_person_name(display_name: str) -> str:
    """Canonical BibTeX author name ("Family, Given"), or "" for a non-person.

    Never fabricates: an institution, a placeholder or a name that cannot be
    split confidently returns the empty string so the caller can replace the
    record from Crossref/OpenAlex or drop it
    (PHASE1F_INSTRUCTIONS section 6, H11).
    """
    text = " ".join(str(display_name or "").split())
    text = text.replace("{", "").replace("}", "").strip()
    if not text:
        return ""
    text = _HONORIFIC_RE.sub("", text).strip()
    if not text or PLACEHOLDER_AUTHOR_RE.match(text):
        return ""
    text, had_institution, ambiguous = _strip_institution(text)
    if not text or ambiguous:
        return ""
    if "," in text:
        family_raw, given_raw = text.split(",", 1)
        family = " ".join(family_raw.split()).strip()
        given = " ".join(given_raw.split()).strip()
        suffix = ""
        given_tokens = given.split()
        while given_tokens and given_tokens[-1].lower().strip(",") in _NAME_SUFFIXES:
            suffix = given_tokens.pop() + (", " + suffix if suffix else "")
        given = " ".join(given_tokens)
        # A suffix popped out of the given names leaves its comma behind
        # ("Engelhard, George, Jr." -> given "George,"), and BibTeX then reads
        # the author field as "Engelhard, George,, Jr."; biber refuses that
        # entry and every 	extcite to it is undefined (r3 psy_hsls and
        # ho_pred). Joining the remaining given tokens must drop the comma.
        given = given.strip().rstrip(",").strip()
        family_tokens = [_name_case(t) for t in family.split() if t.strip(".,")]
        if not family_tokens or any(_is_affiliation_word(t) for t in family_tokens):
            return ""
        # A leading initial in the family part ("D. Sousa, Comlan") is a
        # misparsed name: biblatex prints "D. Sousa, C." and the reader-visible
        # placeholder check correctly flags the ", C., D." single-letter family
        # pattern (r3 paired and ho_pred). Move the initial into the given
        # names, keeping every token: "Sousa, Comlan D.".
        # Only "initial + full surname" ("D. Sousa") is a misparse; a compound
        # family that is all initials ("G. C., Laxmi", the H11 fixture) is a
        # legitimate family name and must stay family-first.
        def _initial_token(token: str) -> bool:
            return re.fullmatch(r"[A-Za-z]\.?", str(token or "")) is not None

        while (
            len(family_tokens) == 2
            and _initial_token(family_tokens[0])
            and not _initial_token(family_tokens[1])
        ):
            moved = family_tokens.pop(0).strip(".").upper()
            given = (given + " " + moved + ".").strip() if given else moved + "."
            if not given:
                break
        if len(family_tokens) == 1 and len(family_tokens[0].strip(".")) <= 1:
            # A one-letter family name is what biblatex misprints as
            # "C., L. G."; it is a parsing failure, not a person.
            return ""
        family = " ".join(family_tokens)
        # ONE canonical form from the shared helper: "von Last, Jr, First".
        if not given:
            return _canonical_author_name(family + (", " + suffix if suffix else ""))
        return _canonical_author_name(family + ", " + given + (", " + suffix if suffix else ""))
    tokens = [token for token in text.split() if token]
    suffix = ""
    while tokens and tokens[-1].lower().strip(",") in _NAME_SUFFIXES:
        suffix = tokens.pop().strip(",")
    if not tokens:
        return ""
    if had_institution and len(tokens) < 2:
        return ""
    family_index: Optional[int] = None
    for index, token in enumerate(tokens):
        if index > 0 and token.lower() in _FAMILY_PARTICLES:
            family_index = index
            break
    initial_start = len(tokens)
    while initial_start > 1 and _is_initials_token(tokens[initial_start - 1]):
        initial_start -= 1
    if family_index is None and len(tokens) - initial_start >= 2:
        family_index = initial_start
    if family_index is None:
        family_index = len(tokens) - 1
    family_tokens = tokens[family_index:]
    given_tokens = tokens[:family_index]
    if not family_tokens:
        return ""
    if any(_is_affiliation_word(token) for token in family_tokens):
        return ""
    family = " ".join(_name_case(token) for token in family_tokens)
    if len(family_tokens) == 1 and len(family.strip(".")) <= 1:
        return ""
    given = " ".join(_name_case(token) for token in given_tokens)
    # Same shared canonical form as the comma branch: "von Last, Jr, First".
    if not given:
        return _canonical_author_name(family + (", " + suffix if suffix else ""))
    return _canonical_author_name(family + ", " + given + (", " + suffix if suffix else ""))


def normalize_author_list(authors: Iterable[str]) -> tuple[list[str], list[str]]:
    """Split a raw author list into (canonical names, non-person tokens).

    The second list is the audit trail: every affiliation fragment or
    unparsable value that was refused. An empty first list means the record
    cannot be attributed to people; the caller must replace it from an
    authoritative source or drop it (PHASE1F_INSTRUCTIONS section 6, H11).

    A run of institution-only values switches the parser into affiliation-tail
    mode: the remaining values are the tail of an affiliation ("... ,
    California State University" then "Long Beach"), so a following value with
    no initial is part of the institution, not a person.
    """
    normalized: list[str] = []
    rejected: list[str] = []
    affiliation_tail = 0
    for raw in authors or ():
        name = str(raw or "").strip()
        if not name:
            continue
        canonical = normalize_person_name(name)
        if not canonical:
            rejected.append(name)
            affiliation_tail += 1
            continue
        if affiliation_tail and not _has_initial(name):
            rejected.append(name)
            continue
        normalized.append(canonical)
        affiliation_tail = 0
    return normalized, rejected


def authors_need_repair(authors: Iterable[str]) -> bool:
    """True when the raw author list carries a non-person value or is empty."""
    names = [
        str(name or "").strip()
        for name in authors or ()
        if str(name or "").strip()
    ]
    if not names:
        return True
    _normalized, rejected = normalize_author_list(names)
    return bool(rejected)


def author_family_name(canonical: str) -> str:
    """Family part of a canonical "Family, Given" name (lowercase)."""
    text = str(canonical or "").strip()
    if not text:
        return ""
    family = text.split(",", 1)[0]
    return " ".join(re.findall(r"[a-z0-9]+", _fold_diacritics(family).lower()))


def _fold_diacritics(text: str) -> str:
    import unicodedata

    decomposed = unicodedata.normalize("NFKD", text or "")
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def own_author_families(authors: Iterable[str]) -> list[str]:
    """Family names of the raw author strings, for identity matching.

    Placeholder and institution values are dropped: they cannot identify a
    work, and matching on them would make a replacement look confident when it
    is not.
    """
    families: list[str] = []
    for raw in authors or ():
        canonical = normalize_person_name(str(raw or ""))
        if not canonical:
            continue
        family = author_family_name(canonical)
        if family and family not in families:
            families.append(family)
    return families

