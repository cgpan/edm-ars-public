"""Phase 1e section 5.1: literature seeds chosen per topic and method.

Phase 1d chose the foundational references per DATASET (hsls09_public ->
dropout theory), so a measurement-invariance paper received dropout seeds and
a causal paper received school-engagement seeds (PHASE1E_INSTRUCTIONS G20).
The registry is now keyed by TOPIC and METHOD, and every seed is verified
against Crossref and/or OpenAlex before it is stored (G21/G22):

* load_seeds reads data_registry/literature_seeds.yaml (schema
  literature_seeds_v2).
* LiteratureAPI is the polite, cached Crossref/OpenAlex client used by
  scripts/seed_references.py to verify a seed before it is stored. It has a
  per-run request budget, a minimum interval between requests, disk caching
  under .cache/literature/ and bounded retries with backoff. It never invents
  metadata: a seed is verified only when an API record title matches the seed
  title (token Jaccard >= TITLE_SIMILARITY_THRESHOLD), the publication year is
  within YEAR_TOLERANCE and the first-author family name matches. Unverified
  seeds are dropped by the script.
* select_seeds is the pipeline entry point: given a research spec and
  (optionally) results, it returns the verified seed records for that spec
  topic canon and methods canon, tagged so the Writer requirement
  (>= 5 topic-canon works, >= 3 methods-canon works) can be checked after
  the run. Selection uses only the stored YAML: no network call happens in a
  pipeline run.
* canon_counts counts the distinct canon works in a Writer pool, using the
  tags that select_seeds attaches (and that seed_to_paper in
  src/literature_relevance.py copies into each paper record).
* writer_requirement_text renders the exact Writer-side requirement block;
  the Lead owns agent_prompts/writer.yaml and src/agents/writer.py and wires
  it into the prompt.

The module is import-safe offline and typed; the API client is only used by
scripts and by tests that inject a fake transport.
"""
from __future__ import annotations

import hashlib
import json
import re
import time
import unicodedata
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Optional

# ---------------------------------------------------------------------------
# Paths and constants
# ---------------------------------------------------------------------------

REPO_ROOT = Path(__file__).resolve().parents[1]

#: The seed registry (topic/method keyed, schema literature_seeds_v2).
SEEDS_PATH = REPO_ROOT / "data_registry" / "literature_seeds.yaml"

#: Disk cache for Crossref/OpenAlex responses. Kept out of the repository
#: (the working folder owns .cache/) and overridable for tests.
DEFAULT_CACHE_DIR = REPO_ROOT.parent / ".cache" / "literature"

#: Minimum token-Jaccard title similarity for a seed to count as verified.
TITLE_SIMILARITY_THRESHOLD = 0.80

#: Absolute year tolerance for a verified record (online-first years differ).
YEAR_TOLERANCE = 1

#: Crossref endpoints.
CROSSREF_WORKS_URL = "https://api.crossref.org/works"

#: OpenAlex endpoints.
OPENALEX_WORKS_URL = "https://api.openalex.org/works"
OPENALEX_SOURCES_URL = "https://api.openalex.org/sources"

#: Open Library endpoints (PHASE1F Q31: ISBN verification for books).
OPENLIBRARY_BOOKS_URL = "https://openlibrary.org/api/books"

#: Fields requested from OpenAlex for an identifier lookup.
_OPENALEX_WORK_SELECT = (
    "id,title,publication_year,type,doi,authorships,primary_location,biblio"
)

#: Polite-pool identity; Crossref asks for a user agent with contact details.
#: Reserved example domain: a real address must never be baked into the repo.
DEFAULT_MAILTO = "edm-ars@example.org"

#: Per-request politeness. Crossref and OpenAlex both allow 10 req/s.
DEFAULT_MIN_INTERVAL_S = 0.15
DEFAULT_OPENALEX_MIN_INTERVAL_S = 0.15

#: Per-run request budget (about three requests per seed for a 60-work list).
DEFAULT_MAX_REQUESTS = 500

#: Verification status labels.
VERIFIED = "verified"
UNVERIFIED = "unverified"

#: Canon role of a work inside its topic list.
ROLE_TOPIC = "topic"
ROLE_METHODS = "methods"

#: Canon requirement from PHASE1E_INSTRUCTIONS section 8.
TOPIC_CANON_MIN = 5
METHODS_CANON_MIN = 3

#: Default number of seed records offered to one run. Deep enough for the canon
#: requirement with margin, small enough that the Writer is not asked to cite
#: everything. Overridable with literature.max_seed_injections.
DEFAULT_MAX_SEEDS = 18

_STOPWORDS = {
    "a", "an", "and", "the", "of", "in", "on", "for", "to", "with", "by",
    "from", "at", "as", "is", "are", "was", "were", "be", "its", "it",
    "this", "that", "these", "those", "into", "via", "using", "use",
    "new", "review", "study",
}

_TOKEN_RE = re.compile(r"[a-z0-9]+")


class LiteratureAPIError(RuntimeError):
    """A Crossref/OpenAlex request failed after retries."""


# ---------------------------------------------------------------------------
# Text helpers
# ---------------------------------------------------------------------------


def _strip_diacritics(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text or "")
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def normalize_title(text: str) -> str:
    """Lowercase, ASCII-fold and strip punctuation for title comparison."""
    return " ".join(_TOKEN_RE.findall(_strip_diacritics(str(text)).lower()))


def title_tokens(text: str) -> set[str]:
    """Content tokens of a title (stopwords and one-letter tokens out)."""
    return {
        tok
        for tok in _TOKEN_RE.findall(normalize_title(text))
        if tok not in _STOPWORDS and len(tok) > 1
    }


def title_similarity(left: str, right: str) -> float:
    """Token Jaccard similarity, the measure the citation verifier uses."""
    a = title_tokens(left)
    b = title_tokens(right)
    if not a or not b:
        return 0.0
    return round(len(a & b) / len(a | b), 3)


def title_match_quality(seed_title: str, candidate_title: str) -> dict[str, float]:
    """Jaccard + containment + intersection size for a title pair.

    OpenAlex/Crossref book records often carry only the main title ("Dropping
    Out") while the registry has the subtitle too. Containment over the
    smaller token set measures that case; the intersection count guards it so
    two generic words cannot match every record.
    """
    a = title_tokens(seed_title)
    b = title_tokens(candidate_title)
    inter = a & b
    union = a | b
    return {
        "jaccard": round(len(inter) / len(union), 3) if union else 0.0,
        "containment": round(len(inter) / min(len(a), len(b)), 3) if a and b else 0.0,
        "intersection": float(len(inter)),
        "seed_tokens": float(len(a)),
    }


#: Record types that denote a whole book rather than an article/chapter.
BOOK_TYPES = frozenset({"book", "monograph", "edited-book", "reference-book"})


def normalize_family(name: str) -> str:
    """Normalize an author family name (ASCII, lowercase, no punctuation)."""
    return " ".join(_TOKEN_RE.findall(_strip_diacritics(str(name or "")).lower()))


def record_year(record: Mapping[str, Any]) -> int | None:
    """Extract a year from Crossref (issued) or OpenAlex (publication_year)."""
    for key in ("publication_year", "year"):
        try:
            value = int(record.get(key))
        except (TypeError, ValueError):
            continue
        if 1500 <= value <= 2100:
            return value
    issued = record.get("issued") or record.get("published") or {}
    if isinstance(issued, Mapping):
        parts = issued.get("date-parts") or []
        if parts and parts[0]:
            try:
                return int(parts[0][0])
            except (TypeError, ValueError):
                return None
    return None


def crossref_authors(record: Mapping[str, Any]) -> list[str]:
    """Format Crossref authors as BibTeX-canonical Family, Given strings."""
    formatted: list[str] = []
    for author in record.get("author") or []:
        if not isinstance(author, Mapping):
            continue
        family = str(author.get("family") or "").strip()
        given = str(author.get("given") or "").strip()
        if family:
            formatted.append(f"{family}, {given}" if given else family)
        elif author.get("name"):
            formatted.append(str(author["name"]).strip())
    return formatted


def openalex_authors(record: Mapping[str, Any]) -> list[str]:
    """Format OpenAlex authorships as Family, Given strings."""
    formatted: list[str] = []
    for authorship in record.get("authorships") or []:
        if not isinstance(authorship, Mapping):
            continue
        author = authorship.get("author") or {}
        name = str(author.get("display_name") or "").strip()
        if not name:
            continue
        parts = name.rsplit(" ", 1)
        formatted.append(f"{parts[1]}, {parts[0]}" if len(parts) == 2 else name)
    return formatted


def crossref_venue(record: Mapping[str, Any]) -> str:
    """Journal/book venue from a Crossref record, never guessed."""
    container = record.get("container-title") or []
    if isinstance(container, str):
        container = [container]
    for value in container:
        text = str(value or "").strip()
        if text:
            return text
    return str(record.get("publisher") or "").strip()


def strip_jats(text: str) -> str:
    """Crossref abstracts carry JATS markup; keep the readable text."""
    without_tags = re.sub(r"<[^>]+>", " ", str(text or ""))
    return re.sub(r"\s+", " ", without_tags).strip()


def abstract_from_inverted_index(index: Any, limit: int = 2000) -> str:
    """Rebuild an abstract from an OpenAlex abstract_inverted_index."""
    if not isinstance(index, Mapping):
        return ""
    positions: list[tuple[int, str]] = []
    for word, spots in index.items():
        if not isinstance(spots, list):
            continue
        for spot in spots:
            try:
                positions.append((int(spot), str(word)))
            except (TypeError, ValueError):
                continue
    positions.sort()
    return " ".join(word for _, word in positions)[:limit]


def openalex_embedded_source(record: Mapping[str, Any]) -> Mapping[str, Any] | None:
    """The embedded source record of an OpenAlex work, when present."""
    primary = record.get("primary_location") or {}
    source = primary.get("source") if isinstance(primary, Mapping) else None
    if isinstance(source, Mapping) and source.get("id"):
        return source
    for location in record.get("locations") or []:
        candidate = (location or {}).get("source") if isinstance(location, Mapping) else None
        if isinstance(candidate, Mapping) and candidate.get("id"):
            return candidate
    return None


# ---------------------------------------------------------------------------
# Polite, cached Crossref / OpenAlex client
# ---------------------------------------------------------------------------


@dataclass
class APIStats:
    """Counters for one client instance (reported by seed_references.py)."""

    requests: int = 0
    cache_hits: int = 0
    failures: int = 0
    budget_exhausted: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "requests": self.requests,
            "cache_hits": self.cache_hits,
            "failures": self.failures,
            "budget_exhausted": self.budget_exhausted,
        }


class LiteratureAPI:
    """Polite Crossref/OpenAlex client with disk cache and a request budget.

    Parameters
    ----------
    transport:
        transport(url, params) -> (status, body); injected by tests so the
        suite is offline. The default transport uses requests with certifi TLS.
    cache_dir:
        Directory for the JSON response cache. None disables the cache.
    max_requests:
        Hard per-run budget; once spent, the client stops requesting and
        records budget_exhausted instead of hammering the API.
    retries:
        Bounded retries on 429, 5xx and transport errors with exponential
        backoff (1, 2, 4 s). A 429 from the shared OpenAlex free budget is
        retried once and then recorded as unavailable for that record; callers
        keep whatever Crossref verified.
    """

    def __init__(
        self,
        *,
        transport: Callable[[str, Mapping[str, Any]], tuple[int, str]] | None = None,
        cache_dir: Path | None = None,
        max_requests: int = DEFAULT_MAX_REQUESTS,
        min_interval_s: float = DEFAULT_MIN_INTERVAL_S,
        openalex_interval_s: float = DEFAULT_OPENALEX_MIN_INTERVAL_S,
        retries: int = 3,
        timeout_s: float = 40.0,
        mailto: str = DEFAULT_MAILTO,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self._transport = transport
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        self.max_requests = max(0, int(max_requests))
        self.min_interval_s = max(0.0, float(min_interval_s))
        self.openalex_interval_s = max(0.0, float(openalex_interval_s))
        self.retries = max(0, int(retries))
        self.timeout_s = timeout_s
        self.mailto = mailto
        self._sleep = sleep
        self._clock = clock
        self._last_request_at = 0.0
        self.stats = APIStats()
        self._memory_cache: dict[str, tuple[int, str]] = {}
        self.errors: list[str] = []
        if self.cache_dir is not None:
            self.cache_dir.mkdir(parents=True, exist_ok=True)

    # -- low level ---------------------------------------------------------

    def _cache_path(self, url: str, params: Mapping[str, Any]) -> Path | None:
        if self.cache_dir is None:
            return None
        payload = json.dumps({"url": url, "params": dict(params or {})}, sort_keys=True)
        digest = hashlib.sha1(payload.encode("utf-8")).hexdigest()
        return self.cache_dir / (digest + ".json")

    def _read_cache(self, path: Path | None) -> tuple[int, str] | None:
        if path is None or not path.exists():
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            return int(data["status"]), str(data["body"])
        except (OSError, ValueError, KeyError, TypeError):
            return None

    def _write_cache(
        self,
        path: Path | None,
        url: str,
        params: Mapping[str, Any],
        status: int,
        body: str,
    ) -> None:
        if path is None:
            return
        try:
            payload = {
                "url": url,
                "params": dict(params or {}),
                "status": status,
                "body": body,
                "fetched_at": datetime.now(UTC).isoformat(timespec="seconds"),
            }
            path.write_text(json.dumps(payload), encoding="utf-8")
        except OSError:
            return

    def _default_transport(self, url: str, params: Mapping[str, Any]) -> tuple[int, str]:
        import certifi
        import requests

        response = requests.get(
            url,
            params=dict(params or {}),
            timeout=self.timeout_s,
            verify=certifi.where(),
            headers={
                "User-Agent": f"edm-ars-phase1e/1.0 (mailto:{self.mailto})",
                "Accept": "application/json",
            },
        )
        return response.status_code, response.text

    def _pace(self, url: str) -> None:
        interval = (
            self.openalex_interval_s
            if "openalex.org" in url
            else self.min_interval_s
        )
        elapsed = self._clock() - self._last_request_at
        if elapsed < interval:
            self._sleep(interval - elapsed)
        self._last_request_at = self._clock()

    def _polite_params(self, url: str, params: Mapping[str, Any]) -> dict[str, Any]:
        merged = dict(params or {})
        if self.mailto and "mailto" not in merged:
            merged["mailto"] = self.mailto
        return merged

    def get_json(
        self,
        url: str,
        params: Mapping[str, Any] | None = None,
        *,
        allow_retry: bool = True,
    ) -> Any | None:
        """GET a JSON document using the cache and the request budget.

        Returns the decoded JSON on success and None when the request failed
        after retries, the budget is spent, or the body is not JSON. Every
        failed request is recorded in errors (never silently).
        """
        merged = self._polite_params(url, params or {})
        cache_path = self._cache_path(url, merged)
        cached = self._read_cache(cache_path)
        if cached is not None:
            self.stats.cache_hits += 1
            status, body = cached
        else:
            memory_key = json.dumps({"url": url, "params": merged}, sort_keys=True)
            if memory_key in self._memory_cache:
                self.stats.cache_hits += 1
                status, body = self._memory_cache[memory_key]
            else:
                if self.stats.requests >= self.max_requests:
                    self.stats.budget_exhausted = True
                    self.errors.append(f"budget exhausted before {url}")
                    return None
                status, body = self._fetch(url, merged, allow_retry=allow_retry)
                if status != 200:
                    return None
                self._memory_cache[memory_key] = (status, body)
                self._write_cache(cache_path, url, merged, status, body)
        if status != 200:
            self.errors.append(f"HTTP {status} for {url}")
            return None
        try:
            return json.loads(body)
        except ValueError:
            self.errors.append(f"unparsable JSON from {url}")
            return None

    def _fetch(
        self, url: str, params: Mapping[str, Any], *, allow_retry: bool
    ) -> tuple[int, str]:
        transport = self._transport or self._default_transport
        attempts = self.retries if allow_retry else 0
        status, body = 0, ""
        for attempt in range(attempts + 1):
            self._pace(url)
            self.stats.requests += 1
            try:
                status, body = transport(url, dict(params))
            except Exception as exc:  # noqa: BLE001 - network failure is data
                status, body = 0, ""
                self.errors.append(
                    f"transport error for {url}: {type(exc).__name__}"
                )
            if status == 200:
                return status, body
            self.stats.failures += 1
            if status == 429 or status >= 500 or status == 0:
                if attempt < attempts:
                    self._sleep(min(8.0, 2.0**attempt))
                    continue
            break
        return status, body

    # -- Crossref ----------------------------------------------------------

    def crossref_search(
        self,
        title: str,
        first_author_family: str = "",
        year: Optional[int] = None,
        rows: int = 5,
        filter_type: Optional[str] = None,
    ) -> list[dict[str, Any]]:
        """Search Crossref by bibliographic string; returns candidate records."""
        query = " ".join(
            part for part in (title, first_author_family, str(year or "")) if part
        )
        params: dict[str, Any] = {
            "query.bibliographic": query,
            "rows": str(rows),
            "select": ",".join(
                (
                    "DOI",
                    "title",
                    "author",
                    "issued",
                    "container-title",
                    "publisher",
                    "type",
                    "is-referenced-by-count",
                    "abstract",
                    "ISBN",
                )
            ),
        }
        if filter_type:
            params["filter"] = "type:" + filter_type
        document = self.get_json(CROSSREF_WORKS_URL, params)
        if not isinstance(document, Mapping):
            return []
        message = document.get("message") or {}
        items = message.get("items") if isinstance(message, Mapping) else None
        return [dict(item) for item in (items or []) if isinstance(item, Mapping)]

    def crossref_work(self, doi: str) -> dict[str, Any] | None:
        """Fetch one Crossref work by DOI."""
        cleaned = str(doi or "").strip().strip("/")
        if not cleaned:
            return None
        document = self.get_json(CROSSREF_WORKS_URL + "/" + cleaned)
        if not isinstance(document, Mapping):
            return None
        message = document.get("message")
        return dict(message) if isinstance(message, Mapping) else None

    # -- OpenAlex ----------------------------------------------------------

    def openalex_work(self, doi: str) -> dict[str, Any] | None:
        """Fetch one OpenAlex work by DOI (direct lookup, not a search)."""
        cleaned = str(doi or "").strip().strip("/")
        if not cleaned:
            return None
        return self.get_json(OPENALEX_WORKS_URL + "/doi:" + cleaned)

    def openalex_source(self, source_id: str) -> dict[str, Any] | None:
        """Fetch one OpenAlex source record (h-index, DOAJ, is_core, counts)."""
        cleaned = str(source_id or "").strip().rstrip("/")
        if not cleaned:
            return None
        short = cleaned.rsplit("/", 1)[-1]
        if not re.fullmatch(r"S[0-9A-Za-z]+", short):
            return None
        return self.get_json(OPENALEX_SOURCES_URL + "/" + short)

    def openalex_work_by_id(self, work_id: str) -> Optional[dict[str, Any]]:
        """One OpenAlex work by its id (Q31 approved verification method)."""
        short = re.sub(
            r"^https?://openalex\.org/", "", str(work_id or "").strip()
        ).lstrip("/")
        if not re.fullmatch(r"W[0-9A-Za-z]+", short):
            return None
        document = self.get_json(
            OPENALEX_WORKS_URL + "/" + short, {"select": _OPENALEX_WORK_SELECT}
        )
        return dict(document) if isinstance(document, Mapping) else None

    def openalex_isbn(self, isbn: str) -> list[dict[str, Any]]:
        """OpenAlex works matching an ISBN (Q31 approved method)."""
        cleaned = _isbn_digits(isbn)
        if not cleaned:
            return []
        document = self.get_json(
            OPENALEX_WORKS_URL,
            {
                "filter": "isbn:" + cleaned,
                "per-page": "3",
                "select": _OPENALEX_WORK_SELECT,
            },
        )
        if not isinstance(document, Mapping):
            return []
        return [dict(item) for item in (document.get("results") or []) if isinstance(item, Mapping)]

    def openlibrary_isbn(self, isbn: str) -> Optional[dict[str, Any]]:
        """Open Library edition for an ISBN, with title/subtitle/authors."""
        cleaned = _isbn_digits(isbn)
        if not cleaned:
            return None
        document = self.get_json(
            OPENLIBRARY_BOOKS_URL,
            {"bibkeys": "ISBN:" + cleaned, "format": "json", "jscmd": "details"},
        )
        if not isinstance(document, Mapping):
            return None
        entry = document.get("ISBN:" + cleaned)
        return dict(entry) if isinstance(entry, Mapping) else None

    def openlibrary_json(self, path: str) -> Optional[dict[str, Any]]:
        """One Open Library JSON document (work or author record)."""
        cleaned = str(path or "").strip()
        if not cleaned:
            return None
        url = "https://openlibrary.org" + (cleaned if cleaned.startswith("/") else "/" + cleaned)
        document = self.get_json(url)
        return dict(document) if isinstance(document, Mapping) else None

    def openlibrary_search(self, query: str, limit: int = 5) -> list[dict[str, Any]]:
        """Open Library search (used to find an ISBN for a book, not to verify)."""
        document = self.get_json(
            "https://openlibrary.org/search.json",
            {"q": str(query or "")[:200], "limit": str(max(1, limit))},
        )
        if not isinstance(document, Mapping):
            return []
        return [dict(item) for item in (document.get("docs") or []) if isinstance(item, Mapping)]

    def fetch_document(self, url: str) -> Optional[str]:
        """Raw text body of a publisher/catalogue page (Q31 third method).

        Used only for a URL recorded on a seed record; the caller checks the
        page content against the stored title before anything is verified.
        """
        cleaned = str(url or "").strip()
        if not cleaned.lower().startswith(("http://", "https://")):
            return None
        cache_path = self._cache_path(cleaned, {})
        cached = self._read_cache(cache_path)
        if cached is not None:
            self.stats.cache_hits += 1
            status, body = cached
        else:
            if self.stats.requests >= self.max_requests:
                self.stats.budget_exhausted = True
                return None
            status, body = self._fetch(cleaned, {}, allow_retry=True)
            if status == 200:
                self._write_cache(cache_path, cleaned, {}, status, body)
        if status != 200:
            self.errors.append(f"HTTP {status} for {cleaned}")
            return None
        return body

    def openalex_title_search(
        self, title: str, year: int | None = None
    ) -> list[dict[str, Any]]:
        """Last-resort title search (a paid OpenAlex search call).

        Used only for a seed Crossref could not resolve, so the number of
        paid searches stays small: the shared free OpenAlex budget is per IP.
        """
        filters = ["title.search:" + str(title or "")[:200]]
        if year:
            filters.append(f"publication_year:{int(year)}")
        document = self.get_json(
            OPENALEX_WORKS_URL,
            {"filter": ",".join(filters), "per-page": "5"},
        )
        if not isinstance(document, Mapping):
            return []
        results = document.get("results")
        return [dict(item) for item in (results or []) if isinstance(item, Mapping)]


# ---------------------------------------------------------------------------
# Verification record construction
# ---------------------------------------------------------------------------


def _isbn_digits(raw: Any) -> str:
    """ISBN-10/13 digits (and X) from whatever form a record carries."""
    text = re.sub(r"[^0-9Xx]", "", str(raw or ""))
    if len(text) == 10 and re.fullmatch(r"\d{9}[\dXx]", text):
        return text.upper()
    if len(text) == 13 and re.fullmatch(r"\d{13}", text):
        return text
    return ""


def _openlibrary_full_title(entry: Mapping[str, Any]) -> str:
    """Title + subtitle from an Open Library edition record."""
    details = entry.get("details") if isinstance(entry.get("details"), Mapping) else entry
    title = str((details or {}).get("title") or "").strip()
    subtitle = str((details or {}).get("subtitle") or "").strip()
    if title and subtitle:
        return title + ": " + subtitle
    return title or subtitle


def _openlibrary_work_author_names(
    entry: Mapping[str, Any], api: LiteratureAPI
) -> list[str]:
    """Author names from the catalogue work/author records for an edition.

    Some Open Library editions carry no author list (the Bandura 1997 edition
    is one). The work record links author records, which do carry names; the
    names are still catalogue data, never a guess.
    """
    details = (
        entry.get("details") if isinstance(entry.get("details"), Mapping) else entry
    )
    names: list[str] = []
    for work_ref in (details or {}).get("works") or []:
        if not isinstance(work_ref, Mapping):
            continue
        work_key = str(work_ref.get("key") or "").strip()
        if not work_key:
            continue
        work = api.openlibrary_json(work_key + ".json")
        for author_ref in (work or {}).get("authors") or []:
            if not isinstance(author_ref, Mapping):
                continue
            author_key = (author_ref.get("author") or {}).get("key")
            if not author_key:
                continue
            author = api.openlibrary_json(str(author_key) + ".json")
            name = str((author or {}).get("name") or "").strip()
            if name and name not in names:
                names.append(name)
    return names


def _openlibrary_authors(entry: Mapping[str, Any]) -> list[str]:
    details = entry.get("details") if isinstance(entry.get("details"), Mapping) else entry
    names: list[str] = []
    for author in (details or {}).get("authors") or []:
        if isinstance(author, Mapping) and author.get("name"):
            names.append(str(author["name"]))
    return names


def _openalex_display_names(work: Mapping[str, Any]) -> list[str]:
    names: list[str] = []
    for authorship in work.get("authorships") or []:
        if not isinstance(authorship, Mapping):
            continue
        author = authorship.get("author") or {}
        name = str(author.get("display_name") or "").strip()
        if name:
            names.append(name)
    return names


def _title_evidence(seed_title: str, candidate_title: str) -> dict[str, float]:
    """Title match quality for the identifier-verification paths.

    An identifier (ISBN / OpenAlex work id / catalogue URL) is exact, so the
    title check only guards against a registry record naming a different work;
    it accepts a title the cataloguing agency abbreviated (Open Library stores
    Bandura's 1997 book as "Self Efficacy: The Exercise of Control", and a
    record may carry only the main title).
    """
    quality = title_match_quality(seed_title, candidate_title)
    # An exact identifier plus at least two shared title words and a matching
    # first author is a confirmed record even when the catalogue truncated the
    # title ("Connecting Entrance and Departure" for the Neild et al. 2008
    # article); nothing weaker than that is accepted.
    quality["accepted"] = 1.0 if (
        quality["jaccard"] >= TITLE_SIMILARITY_THRESHOLD
        or (quality["containment"] >= 0.9 and quality["intersection"] >= 2)
    ) else 0.0
    return quality


def openalex_venue(record: Mapping[str, Any]) -> str:
    """Journal/book venue from an OpenAlex work record, never guessed."""
    primary = record.get("primary_location") or {}
    source = primary.get("source") if isinstance(primary, Mapping) else None
    if isinstance(source, Mapping) and source.get("display_name"):
        return str(source.get("display_name"))
    return ""


def _openlibrary_author_family_string(name: str) -> str:
    """Family-first author string from a catalogued display name."""
    text = " ".join(str(name or "").split())
    if not text:
        return ""
    parts = text.rsplit(" ", 1)
    if len(parts) == 2:
        return parts[1] + ", " + parts[0]
    return text


def _html_to_text(body: str) -> str:
    """Readable text of an HTML page for a publisher-catalogue title check."""
    text = re.sub(
        r"<script.*?</script>", " ", str(body or ""), flags=re.DOTALL | re.IGNORECASE
    )
    text = re.sub(
        r"<style.*?</style>", " ", text, flags=re.DOTALL | re.IGNORECASE
    )
    text = re.sub(r"<[^>]+>", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _author_evidence(work: Mapping[str, Any], candidate_names: Iterable[str]) -> dict[str, Any]:
    """First-author family agreement for an identifier-verified record."""
    seed_family = _seed_first_family(work)
    families = [
        normalize_family(str(name).rsplit(" ", 1)[-1])
        for name in candidate_names
        if str(name or "").strip()
    ]
    matched = (
        not seed_family
        or any(
            seed_family == family
            or seed_family in family
            or family in seed_family
            for family in families
        )
    )
    return {
        "seed_family": seed_family,
        "candidate_families": families[:8],
        "matched": bool(matched),
    }


def _seed_first_family(work: Mapping[str, Any]) -> str:
    families = [str(f) for f in (work.get("author_families") or []) if str(f).strip()]
    if families:
        return normalize_family(families[0])
    authors = work.get("authors") or []
    if authors:
        return normalize_family(str(authors[0]).split(",")[0])
    return ""


def _match_crossref(
    work: Mapping[str, Any], candidates: Iterable[Mapping[str, Any]]
) -> Optional[dict[str, Any]]:
    """Pick the Crossref candidate that matches title, year and first author.

    A journal article needs token Jaccard >= 0.8 against the registry title.
    A book record is accepted with high containment when its main title is a
    strict part of the registry title, the year matches exactly and the first
    author (when Crossref records one) matches: the "Dropping Out" vs
    "Dropping Out: Why Students Drop Out ..." case. Nothing is matched on a
    guess; the checks list records what was accepted.
    """
    seed_title = str(work.get("title") or "")
    seed_year = work.get("year")
    seed_family = _seed_first_family(work)
    best: Optional[tuple[float, Mapping[str, Any]]] = None
    for candidate in candidates:
        titles = candidate.get("title") or []
        if isinstance(titles, str):
            titles = [titles]
        candidate_title = str(titles[0]) if titles else ""
        quality = title_match_quality(seed_title, candidate_title)
        candidate_year = record_year(candidate)
        year_exact = (
            seed_year is not None
            and candidate_year is not None
            and int(candidate_year) == int(seed_year)
        )
        if (
            seed_year is not None
            and candidate_year is not None
            and abs(int(candidate_year) - int(seed_year)) > YEAR_TOLERANCE
        ):
            continue
        families = [
            normalize_family(str(author.get("family") or ""))
            for author in (candidate.get("author") or [])
            if isinstance(author, Mapping) and author.get("family")
        ]
        author_ok = not seed_family or any(
            seed_family == family or seed_family in family or family in seed_family
            for family in families
        )
        candidate_type = candidate.get("type")
        types = {
            str(item).strip().lower()
            for item in (
                candidate_type if isinstance(candidate_type, list) else [candidate_type]
            )
            if str(item).strip()
        }
        book_like = bool(types & BOOK_TYPES)
        if str(work.get("kind") or "").lower() == "book" and not book_like:
            # A book seed must be verified against the book, not against a
            # journal review that happens to carry the book's title (the
            # Bandura 1997 record in Choice Reviews is exactly that trap).
            continue
        if quality["jaccard"] >= TITLE_SIMILARITY_THRESHOLD:
            accepted = author_ok or not families
        elif (
            book_like
            and quality["containment"] >= 0.9
            and quality["intersection"] >= 2
        ):
            accepted = (author_ok or not families) and year_exact
        elif (
            not book_like
            and quality["containment"] >= 0.9
            and quality["intersection"] >= 5
        ):
            accepted = author_ok
        else:
            accepted = False
        if not accepted:
            continue
        score = (
            quality["jaccard"]
            + 0.5 * quality["containment"]
            + (0.05 if year_exact else 0.0)
            + (0.05 if author_ok else 0.0)
        )
        if best is None or score > best[0]:
            best = (score, candidate)
    return dict(best[1]) if best else None


def _match_openalex(
    work: Mapping[str, Any], candidates: Iterable[Mapping[str, Any]]
) -> Optional[dict[str, Any]]:
    """Pick the OpenAlex candidate that matches title, year and first author."""
    seed_title = str(work.get("title") or "")
    seed_year = work.get("year")
    seed_family = _seed_first_family(work)
    best: Optional[tuple[float, Mapping[str, Any]]] = None
    for candidate in candidates:
        candidate_title = str(
            candidate.get("title") or candidate.get("display_name") or ""
        )
        quality = title_match_quality(seed_title, candidate_title)
        candidate_year = record_year(candidate)
        if (
            seed_year is not None
            and candidate_year is not None
            and abs(int(candidate_year) - int(seed_year)) > YEAR_TOLERANCE
        ):
            continue
        year_exact = seed_year is not None and candidate_year == int(seed_year)
        families = []
        for authorship in candidate.get("authorships") or []:
            author = (authorship or {}).get("author") or {}
            name = str(author.get("display_name") or "").strip()
            if name:
                families.append(normalize_family(name.rsplit(" ", 1)[-1]))
        author_ok = not seed_family or any(
            seed_family == family or seed_family in family or family in seed_family
            for family in families
        )
        book_like = str(candidate.get("type") or "").lower() in BOOK_TYPES
        if str(work.get("kind") or "").lower() == "book" and not book_like:
            continue
        if quality["jaccard"] >= TITLE_SIMILARITY_THRESHOLD:
            accepted = author_ok or not families
        elif (
            book_like
            and quality["containment"] >= 0.9
            and quality["intersection"] >= 2
        ):
            accepted = (author_ok or not families) and year_exact
        elif (
            not book_like
            and quality["containment"] >= 0.9
            and quality["intersection"] >= 5
        ):
            accepted = author_ok
        else:
            accepted = False
        if not accepted:
            continue
        score = (
            quality["jaccard"]
            + 0.5 * quality["containment"]
            + (0.05 if year_exact else 0.0)
            + (0.05 if author_ok else 0.0)
        )
        if best is None or score > best[0]:
            best = (score, candidate)
    return dict(best[1]) if best else None


def _venue_record(
    source: Mapping[str, Any] | None, fetched: Mapping[str, Any] | None
) -> dict[str, Any]:
    """Build the stored venue record from OpenAlex source data."""
    if not source and not fetched:
        return {
            "openalex_source_id": None,
            "source_name": None,
            "is_core": None,
            "h_index": None,
            "is_in_doaj": None,
            "works_count": None,
            "two_yr_mean_citedness": None,
            "source_type": None,
            "availability": "unavailable",
        }
    merged: dict[str, Any] = {}
    if isinstance(source, Mapping):
        merged.update(source)
    if isinstance(fetched, Mapping):
        for key, value in fetched.items():
            if value is not None:
                merged[key] = value
    stats = merged.get("summary_stats") or {}
    return {
        "openalex_source_id": str(merged.get("id") or "") or None,
        "source_name": str(merged.get("display_name") or "") or None,
        "is_core": merged.get("is_core"),
        "h_index": stats.get("h_index"),
        "is_in_doaj": merged.get("is_in_doaj"),
        "works_count": merged.get("works_count"),
        "two_yr_mean_citedness": stats.get("2yr_mean_citedness"),
        "source_type": str(merged.get("type") or "") or None,
        "availability": "openalex",
    }


def _openalex_venue_record(
    record: Mapping[str, Any], api: LiteratureAPI
) -> dict[str, Any]:
    """Resolve and record the OpenAlex source of one work."""
    embedded = openalex_embedded_source(record)
    fetched: Mapping[str, Any] | None = None
    if embedded and embedded.get("id"):
        fetched = api.openalex_source(str(embedded["id"]))
    return _venue_record(embedded, fetched)


def _search_queries(title: str) -> list[str]:
    """Search strings tried in order: full title, main title, first tokens.

    Book records are often indexed under the main title only, and long
    subtitles hurt Crossref relevance. The same matcher validates every
    candidate, so a shorter query cannot introduce an unchecked record.
    """
    text = str(title or "").strip()
    queries: list[str] = []
    candidates = [
        text,
        re.split(r"[:(]", text)[0].strip(),
        " ".join(text.split()[:10]),
    ]
    for candidate in candidates:
        if len(title_tokens(candidate)) >= 2 and candidate not in queries:
            queries.append(candidate)
    return queries


def refresh_venue_record(work: dict[str, Any], api: LiteratureAPI) -> dict[str, Any]:
    """Fill a work venue_record (is_core, h_index, DOAJ) from OpenAlex.

    Called by scripts/seed_references.py --refresh-venues for works whose
    verification predates the OpenAlex venue step (or whose lookup was
    unavailable when the seed was stored). The stored title must still match
    the OpenAlex record: a refresh never swaps the work behind a seed.
    """
    doi = str(work.get("doi") or "").strip()
    if not doi:
        return work
    record = api.openalex_work(doi)
    if not isinstance(record, Mapping):
        return work
    similarity = title_similarity(
        str(work.get("title") or ""),
        str(record.get("title") or record.get("display_name") or ""),
    )
    if similarity < TITLE_SIMILARITY_THRESHOLD:
        return work
    venue = _openalex_venue_record(record, api)
    work["venue_record"] = venue
    if record.get("language"):
        work["language"] = str(record["language"])
    if record.get("cited_by_count") is not None:
        work["cited_by_count"] = record.get("cited_by_count")
    return work


def verify_seed_work(work: Mapping[str, Any], api: LiteratureAPI) -> dict[str, Any]:
    """Verify one seed work against Crossref and OpenAlex.

    A work is verified when Crossref OR OpenAlex returns a record whose title
    similarity is >= 0.8, whose year is within one year and (for Crossref)
    whose first-author family matches. The returned record carries the API
    metadata (never the search hint), the verification checks and the venue
    record (OpenAlex source is_core / h_index / DOAJ where available).

    The checks list is the audit trail: every consulted source and why it
    accepted or rejected the candidate.
    """
    seed_title = str(work.get("title") or "")
    seed_year = work.get("year")
    checks: list[dict[str, Any]] = []
    resolved: dict[str, Any] = {}

    seed_kind = str(work.get("kind") or "").strip().lower()
    # A Crossref type filter is a last resort, not the first attempt: books are
    # indexed as book, monograph or edited-book, and filtering on "book" hid
    # records that the unfiltered search finds (Imbens and Rubin 2015 is a
    # monograph, Rumberger 2011 an edited-book).
    attempts: list[tuple[str, Optional[str]]] = [
        (query, None) for query in _search_queries(seed_title)
    ]
    if seed_kind == "book":
        attempts.extend(
            (query, "book") for query in _search_queries(seed_title)
        )
    crossref_candidates: list[dict[str, Any]] = []
    crossref_match: Optional[dict[str, Any]] = None
    crossref_source = "crossref_search"
    # A DOI stored on the seed is an exact identifier: fetch it directly first.
    declared_doi = str(work.get("doi") or "").strip()
    if declared_doi:
        direct = api.crossref_work(declared_doi)
        if direct is not None:
            crossref_match = _match_crossref(work, [direct])
            if crossref_match is not None:
                crossref_source = "crossref_doi"
            else:
                checks.append(
                    {
                        "source": "crossref_doi",
                        "status": "mismatch",
                        "doi": declared_doi,
                    }
                )
    if crossref_match is None:
        for query, type_filter in attempts:
            crossref_candidates = api.crossref_search(
                query,
                _seed_first_family(work),
                seed_year,
                rows=8,
                filter_type=type_filter,
            )
            crossref_match = _match_crossref(work, crossref_candidates)
            if crossref_match:
                break
    crossref_doi = ""
    if crossref_match:
        crossref_doi = str(crossref_match.get("DOI") or "")
        titles = crossref_match.get("title") or [""]
        if isinstance(titles, str):
            titles = [titles]
        similarity = title_similarity(seed_title, str(titles[0]) if titles else "")
        checks.append(
            {
                "source": crossref_source,
                "status": "ok",
                "doi": crossref_doi,
                "title": str(titles[0]) if titles else "",
                "similarity": similarity,
                "year": record_year(crossref_match),
                "evidence_url": (
                    "https://doi.org/" + crossref_doi if crossref_doi else ""
                ),
            }
        )
        resolved["doi"] = crossref_doi
        resolved["title"] = str(titles[0]) if titles else seed_title
        resolved["year"] = record_year(crossref_match)
        resolved["venue"] = crossref_venue(crossref_match)
        resolved["authors"] = crossref_authors(crossref_match)
        resolved["type"] = str(crossref_match.get("type") or "")
        resolved["cited_by_count_crossref"] = crossref_match.get(
            "is-referenced-by-count"
        )
        abstract = strip_jats(str(crossref_match.get("abstract") or ""))
        if abstract:
            resolved["abstract"] = abstract[:2000]
    else:
        checks.append(
            {
                "source": "crossref_search",
                "status": "no_match",
                "candidates": len(crossref_candidates),
            }
        )

    openalex_matched = False
    if crossref_doi:
        oa_work = api.openalex_work(crossref_doi)
        if oa_work:
            oa_title = str(oa_work.get("title") or oa_work.get("display_name") or "")
            similarity = title_similarity(seed_title, oa_title)
            oa_year = record_year(oa_work)
            year_ok = True
            if seed_year is not None and oa_year is not None:
                year_ok = abs(int(oa_year) - int(seed_year)) <= YEAR_TOLERANCE
            if similarity >= TITLE_SIMILARITY_THRESHOLD and year_ok:
                openalex_matched = True
                checks.append(
                    {
                        "source": "openalex_doi",
                        "status": "ok",
                        "openalex_id": str(oa_work.get("id") or ""),
                        "similarity": similarity,
                        "year": oa_year,
                    }
                )
                resolved["openalex_id"] = str(oa_work.get("id") or "") or None
                resolved["language"] = str(oa_work.get("language") or "") or None
                resolved["cited_by_count"] = oa_work.get("cited_by_count")
                oa_abstract = abstract_from_inverted_index(
                    oa_work.get("abstract_inverted_index")
                )
                if oa_abstract and not resolved.get("abstract"):
                    resolved["abstract"] = oa_abstract
                resolved["venue_record"] = _openalex_venue_record(oa_work, api)
            else:
                checks.append(
                    {
                        "source": "openalex_doi",
                        "status": "mismatch",
                        "similarity": similarity,
                        "year": oa_year,
                    }
                )
        else:
            checks.append({"source": "openalex_doi", "status": "unavailable"})

    if not crossref_match:
        oa_match: Optional[dict[str, Any]] = None
        oa_source = "openalex_search"
        # PHASE 1f Q31: when the seed carries an OpenAlex work id, that exact
        # record is the approved verification method and is fetched first; the
        # title search is the fallback for seeds without one.
        declared_openalex_id = str(work.get("openalex_id") or "").strip()
        if declared_openalex_id:
            direct = api.openalex_work_by_id(declared_openalex_id)
            if direct is None:
                checks.append(
                    {
                        "source": "openalex_id",
                        "status": "unavailable",
                        "openalex_id": declared_openalex_id,
                    }
                )
            else:
                oa_match = _match_openalex(work, [direct])
                if oa_match is not None:
                    oa_source = "openalex_id"
                else:
                    checks.append(
                        {
                            "source": "openalex_id",
                            "status": "mismatch",
                            "openalex_id": declared_openalex_id,
                        }
                    )
        if oa_match is None:
            for query in _search_queries(seed_title):
                oa_match = _match_openalex(
                    work, api.openalex_title_search(query, seed_year)
                )
                if oa_match:
                    break
        if oa_match:
            openalex_matched = True
            similarity = title_similarity(seed_title, str(oa_match.get("title") or ""))
            checks.append(
                {
                    "source": oa_source,
                    "status": "ok",
                    "openalex_id": str(oa_match.get("id") or ""),
                    "title": str(oa_match.get("title") or ""),
                    "similarity": similarity,
                    "year": record_year(oa_match),
                    "authors": _author_evidence(
                        work, _openalex_display_names(oa_match)
                    ),
                    "evidence_url": (
                        str(oa_match.get("id") or "")
                        if oa_source == "openalex_id"
                        else ""
                    ),
                }
            )
            resolved["openalex_id"] = str(oa_match.get("id") or "") or None
            resolved["title"] = str(oa_match.get("title") or "")
            resolved["year"] = record_year(oa_match)
            resolved["authors"] = openalex_authors(oa_match)
            resolved["language"] = str(oa_match.get("language") or "") or None
            resolved["cited_by_count"] = oa_match.get("cited_by_count")
            resolved["abstract"] = abstract_from_inverted_index(
                oa_match.get("abstract_inverted_index")
            )
            resolved["venue_record"] = _openalex_venue_record(oa_match, api)
            doi = str(oa_match.get("doi") or "").replace("https://doi.org/", "")
            if doi:
                resolved["doi"] = doi
        else:
            checks.append({"source": "openalex_search", "status": "no_match"})

    # ---- PHASE 1f Q31: books and reports without a DOI -------------------
    # Approved methods: ISBN through Open Library, an OpenAlex work id, or the
    # publisher's catalogue page. Each path records the evidence URL. The
    # identifier is exact, so the title check only guards against a registry
    # record naming a different work; a catalogue's abbreviated title is
    # accepted only when it contains the stored title's words and the first
    # author family agrees.
    identifier_checks: list[dict[str, Any]] = []
    identifier_source = ""
    identifier_resolved: dict[str, Any] = {}
    if not (crossref_match or openalex_matched):
        isbn = _isbn_digits(work.get("isbn"))
        openalex_id = str(work.get("openalex_id") or "").strip()
        catalogue_url = str(work.get("publisher_catalogue_url") or "").strip()

        if isbn:
            for candidate in api.openalex_isbn(isbn):
                candidate_title = str(candidate.get("title") or "")
                quality = _title_evidence(seed_title, candidate_title)
                author_check = _author_evidence(
                    work, _openalex_display_names(candidate)
                )
                ok = bool(quality["accepted"]) and bool(author_check["matched"])
                identifier_checks.append(
                    {
                        "source": "openalex_isbn",
                        "status": "ok" if ok else "mismatch",
                        "isbn": isbn,
                        "title": candidate_title,
                        "similarity": quality["jaccard"],
                        "containment": quality["containment"],
                        "authors": author_check,
                        "evidence_url": str(candidate.get("id") or ""),
                    }
                )
                if not ok:
                    continue
                identifier_source = "openalex_isbn"
                identifier_resolved = {
                    "isbn": isbn,
                    "title": candidate_title,
                    "year": record_year(candidate),
                    "authors": openalex_authors(candidate),
                    "doi": str(candidate.get("doi") or "").replace(
                        "https://doi.org/", ""
                    ),
                    "openalex_id": str(candidate.get("id") or "") or None,
                    "venue": openalex_venue(candidate)
                    or str(work.get("venue") or ""),
                    "language": str(candidate.get("language") or "") or "en",
                    "venue_record": _openalex_venue_record(candidate, api),
                    "evidence_url": str(candidate.get("id") or "") or (
                        "https://openlibrary.org/isbn/" + isbn
                    ),
                }
                break
            if not identifier_source:
                entry = api.openlibrary_isbn(isbn)
                if entry is None:
                    identifier_checks.append(
                        {
                            "source": "openlibrary_isbn",
                            "status": "no_record",
                            "isbn": isbn,
                            "evidence_url": "https://openlibrary.org/isbn/" + isbn,
                        }
                    )
                else:
                    details = (
                        entry.get("details")
                        if isinstance(entry.get("details"), Mapping)
                        else entry
                    )
                    library_title = _openlibrary_full_title(entry)
                    catalogue_authors = _openlibrary_authors(entry)
                    if not catalogue_authors:
                        catalogue_authors = _openlibrary_work_author_names(
                            entry, api
                        )
                    author_check = _author_evidence(work, catalogue_authors)
                    quality = _title_evidence(seed_title, library_title)
                    # The ISBN is the identifier; the title check is the guard.
                    # An exact-title record is accepted even when the edition
                    # record carries no author list (some Open Library editions
                    # do not); an abbreviated title needs the author match.
                    exact_title = (
                        quality["jaccard"] >= TITLE_SIMILARITY_THRESHOLD
                    )
                    ok = exact_title or (
                        quality["containment"] >= 0.9
                        and quality["intersection"] >= 4
                        and bool(author_check["matched"])
                    )
                    publishers = [
                        str(item)
                        for item in (details or {}).get("publishers") or []
                        if str(item).strip()
                    ]
                    publish_date = str(
                        (details or {}).get("publish_date") or ""
                    )
                    evidence_url = "https://openlibrary.org/isbn/" + isbn
                    identifier_checks.append(
                        {
                            "source": "openlibrary_isbn",
                            "status": "ok" if ok else "mismatch",
                            "isbn": isbn,
                            "title": library_title,
                            "publisher": ", ".join(publishers),
                            "publish_date": publish_date,
                            "similarity": quality["jaccard"],
                            "containment": quality["containment"],
                            "authors": author_check,
                            "evidence_url": evidence_url,
                        }
                    )
                    if ok:
                        identifier_source = "openlibrary_isbn"
                        identifier_resolved = {
                            "isbn": isbn,
                            "title": library_title,
                            "authors": [
                                _openlibrary_author_family_string(item)
                                for item in catalogue_authors
                            ],
                            # The citation year is the edition the seed names;
                            # the catalogue publish_date is kept as evidence,
                            # not silently substituted (it is sometimes wrong).
                            "year": seed_year,
                            "venue": ", ".join(publishers),
                            "language": "en",
                            "venue_record": _venue_record(None, None),
                            "evidence_url": evidence_url,
                        }

        if openalex_id and not identifier_source:
            candidate = api.openalex_work_by_id(openalex_id)
            if candidate is None:
                identifier_checks.append(
                    {
                        "source": "openalex_id",
                        "status": "unavailable",
                        "openalex_id": openalex_id,
                    }
                )
            else:
                candidate_title = str(candidate.get("title") or "")
                quality = _title_evidence(seed_title, candidate_title)
                author_check = _author_evidence(
                    work, _openalex_display_names(candidate)
                )
                ok = bool(quality["accepted"]) and bool(author_check["matched"])
                identifier_checks.append(
                    {
                        "source": "openalex_id",
                        "status": "ok" if ok else "mismatch",
                        "openalex_id": openalex_id,
                        "title": candidate_title,
                        "similarity": quality["jaccard"],
                        "containment": quality["containment"],
                        "authors": author_check,
                        "evidence_url": openalex_id,
                    }
                )
                if ok:
                    identifier_source = "openalex_id"
                    identifier_resolved = {
                        # A catalogue can truncate the subtitle; the stored
                        # seed title is then the citable one.
                        "title": (
                            candidate_title
                            if quality["jaccard"] >= TITLE_SIMILARITY_THRESHOLD
                            else seed_title
                        ),
                        "year": record_year(candidate) or seed_year,
                        "authors": openalex_authors(candidate),
                        "doi": str(candidate.get("doi") or "").replace(
                            "https://doi.org/", ""
                        ),
                        "openalex_id": str(candidate.get("id") or openalex_id),
                        "venue": openalex_venue(candidate)
                        or str(work.get("venue") or ""),
                        "language": str(
                            candidate.get("language") or ""
                        ) or "en",
                        "venue_record": _openalex_venue_record(candidate, api),
                        "evidence_url": str(candidate.get("id") or openalex_id),
                    }

        if catalogue_url and not identifier_source:
            body = api.fetch_document(catalogue_url)
            if body is None:
                identifier_checks.append(
                    {
                        "source": "publisher_catalogue",
                        "status": "unavailable",
                        "url": catalogue_url,
                        "evidence_url": catalogue_url,
                    }
                )
            else:
                page_text = _html_to_text(body)
                quality = title_match_quality(seed_title, page_text)
                ok = (
                    quality["containment"] >= 0.9
                    and quality["intersection"] >= 4
                )
                identifier_checks.append(
                    {
                        "source": "publisher_catalogue",
                        "status": "ok" if ok else "mismatch",
                        "url": catalogue_url,
                        "containment": quality["containment"],
                        "intersection": quality["intersection"],
                        "evidence_url": catalogue_url,
                    }
                )
                if ok:
                    identifier_source = "publisher_catalogue"
                    identifier_resolved = {
                        "title": seed_title,
                        "year": seed_year,
                        "authors": list(work.get("authors") or []),
                        "venue": "",
                        "language": "en",
                        "venue_record": _venue_record(None, None),
                        "evidence_url": catalogue_url,
                    }
        checks.extend(identifier_checks)
        if identifier_source:
            resolved.update(
                {
                    key: value
                    for key, value in identifier_resolved.items()
                    if value not in (None, "", [], {})
                }
            )

    verified = (
        bool(crossref_match)
        or bool(openalex_matched)
        or bool(identifier_source)
    )
    evidence = [
        {
            "source": str(check.get("source")),
            "evidence_url": str(check.get("evidence_url") or ""),
            "title": str(check.get("title") or ""),
            "similarity": check.get("similarity"),
            "containment": check.get("containment"),
            "isbn": str(check.get("isbn") or ""),
            "openalex_id": str(check.get("openalex_id") or ""),
        }
        for check in checks
        if check.get("status") == "ok"
    ]
    result: dict[str, Any] = {
        "id": str(work.get("id") or ""),
        "checks": checks,
        "verification": {
            "status": VERIFIED if verified else UNVERIFIED,
            "sources": [
                str(check["source"])
                for check in checks
                if check.get("status") == "ok"
            ],
            "checked_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "title_similarity_threshold": TITLE_SIMILARITY_THRESHOLD,
            "year_tolerance": YEAR_TOLERANCE,
            "api_errors": list(api.errors[-5:]),
            "evidence": evidence,
            "verified_by": identifier_source
            or (str(evidence[0]["source"]) if evidence else ""),
            "evidence_url": (
                identifier_resolved.get("evidence_url")
                or (evidence[0]["evidence_url"] if evidence else "")
            ),
        },
    }
    if verified:
        year = resolved.get("year")
        result.update(
            {
                "title": resolved.get("title") or seed_title,
                "authors": resolved.get("authors") or [],
                "year": year if year is not None else seed_year,
                "venue": resolved.get("venue") or str(work.get("venue") or ""),
                "doi": resolved.get("doi") or None,
                "openalex_id": resolved.get("openalex_id") or None,
                "isbn": resolved.get("isbn") or _isbn_digits(work.get("isbn")),
                "language": resolved.get("language") or "en",
                "abstract": resolved.get("abstract") or "",
                "cited_by_count": resolved.get("cited_by_count")
                or resolved.get("cited_by_count_crossref"),
                "venue_record": resolved.get("venue_record")
                or _venue_record(None, None),
            }
        )
    else:
        result["title"] = seed_title
        result["year"] = seed_year
    return result


# ---------------------------------------------------------------------------
# Registry loading and selection
# ---------------------------------------------------------------------------


def _load_yaml(path: Path) -> dict[str, Any]:
    import yaml

    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{path} is not a YAML mapping")
    return data


_SEEDS_CACHE: dict[str, Any] = {}


def load_seeds(path: Path | None = None) -> dict[str, Any]:
    """Load and cache the seed registry.

    Raises ValueError when the file is absent or not schema
    literature_seeds_v2: selection must never silently fall back to an old
    per-dataset registry.
    """
    target = Path(path) if path is not None else SEEDS_PATH
    key = str(target.resolve())
    if key in _SEEDS_CACHE:
        return _SEEDS_CACHE[key]
    payload = _load_yaml(target)
    schema = str(payload.get("schema") or "")
    if schema != "literature_seeds_v2":
        raise ValueError(
            f"{target} has schema {schema!r}; expected 'literature_seeds_v2'"
        )
    _SEEDS_CACHE[key] = payload
    return payload


def clear_seeds_cache() -> None:
    """Drop the in-process registry cache (tests and the verification script)."""
    _SEEDS_CACHE.clear()


def canon_topics(payload: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """Topic id -> topic block, for every canon list in the registry."""
    topics: dict[str, dict[str, Any]] = {}
    for topic in payload.get("topics") or []:
        if isinstance(topic, Mapping) and topic.get("id"):
            topics[str(topic["id"])] = dict(topic)
    return topics


def iter_canon_works(
    payload: Mapping[str, Any],
) -> Iterable[tuple[dict[str, Any], dict[str, Any]]]:
    """Yield (topic, work) for every stored canon work."""
    for topic in payload.get("topics") or []:
        if not isinstance(topic, Mapping):
            continue
        for work in topic.get("works") or []:
            if isinstance(work, Mapping):
                yield dict(topic), dict(work)


def _family_configs(payload: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """Spec-family -> canon mapping, with code defaults if the YAML omits it."""
    configured = payload.get("spec_families") or {}
    families: dict[str, dict[str, Any]] = {}
    if isinstance(configured, Mapping):
        for name, block in configured.items():
            if isinstance(block, Mapping):
                families[str(name)] = dict(block)
    if families:
        return families
    all_topics = [
        str(topic["id"])
        for topic in payload.get("topics") or []
        if isinstance(topic, Mapping) and topic.get("id")
    ]
    return {
        "psychometric_measurement": {
            "task_types": ["psychometrics"],
            "topic_canon": ["self_efficacy_educational_choice", "measurement_invariance_irt"],
            "methods_canon": ["measurement_invariance_irt", "survey_design"],
        },
        "default": {"topic_canon": all_topics, "methods_canon": all_topics, "default": True},
    }


def _spec_text(
    spec: Mapping[str, Any], results: Mapping[str, Any] | None
) -> str:
    """Concatenated searchable text of a spec and its results (lowercase)."""
    parts = [
        str(spec.get("research_question") or ""),
        str(spec.get("task_type") or ""),
        str(spec.get("outcome_variable") or spec.get("outcome") or ""),
        str(spec.get("target_population") or ""),
        str(spec.get("design") or ""),
        str(spec.get("dataset") or ""),
    ]
    for key in (
        "predictor_set",
        "adjustment_set",
        "covariates",
        "constructs",
        "analyses",
        "analysis_plan",
    ):
        value = spec.get(key)
        if isinstance(value, (list, tuple)):
            parts.extend(str(item) for item in value)
        elif isinstance(value, str):
            parts.append(value)
    if isinstance(results, Mapping):
        for key in ("methods_used", "models", "analysis_methods", "estimators", "tasks"):
            value = results.get(key)
            if isinstance(value, (list, tuple)):
                parts.extend(str(item) for item in value)
            elif isinstance(value, str):
                parts.append(value)
    return " ".join(parts).lower()


def classify_spec(
    spec: Mapping[str, Any], results: Mapping[str, Any] | None = None
) -> str:
    """Return the spec family whose canon the paper must cite.

    Resolution order: the spec task_type (the locked specs declare one), then
    the family keyword lists (most hits wins), then the family marked
    default: true.
    """
    return _classify_spec(spec, results, load_seeds())


def _classify_spec(
    spec: Mapping[str, Any],
    results: Mapping[str, Any] | None,
    payload: Mapping[str, Any],
) -> str:
    """classify_spec against an explicit registry (fixture-safe)."""
    families = _family_configs(payload)
    task_type = str(spec.get("task_type") or "").strip().lower()
    for name, block in families.items():
        declared = [
            str(item).strip().lower() for item in (block.get("task_types") or [])
        ]
        if task_type and task_type in declared:
            return name
    text = _spec_text(spec, results)
    best_name = ""
    best_hits = 0
    for name, block in families.items():
        hits = sum(
            1
            for keyword in (block.get("match_keywords") or [])
            if str(keyword).lower() in text
        )
        if hits > best_hits:
            best_name, best_hits = name, hits
    if best_name:
        return best_name
    for name, block in families.items():
        if block.get("default"):
            return name
    return "default" if "default" in families else next(iter(families))


def _canon_match(
    work: Mapping[str, Any],
    topic_id: str,
    topic: Mapping[str, Any],
    family: Mapping[str, Any],
) -> dict[str, Any]:
    """Canon tags for one selected seed record."""
    topic_canon = topic_id in [str(t) for t in (family.get("topic_canon") or [])]
    methods_listed = topic_id in [str(t) for t in (family.get("methods_canon") or [])]
    role = str(work.get("canon_role") or topic.get("role") or ROLE_TOPIC)
    methods_canon = bool(topic_canon and methods_listed and role == ROLE_METHODS)
    return {
        "topic": bool(topic_canon),
        "methods": bool(methods_canon),
        "topics": [topic_id] if topic_canon else [],
        "role": role,
    }


def select_seeds(
    spec: Mapping[str, Any],
    results: Mapping[str, Any] | None = None,
    *,
    payload: Mapping[str, Any] | None = None,
    max_seeds: int | None = None,
    config: Mapping[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Select the verified seed records this spec must be able to cite.

    The selection is per TOPIC and METHOD, never per dataset: the spec family
    decides which canon lists apply; methods-canon works come first (so a
    Writer that cites the top of the list satisfies the methods minimum); each
    record is tagged with canon (topic/methods booleans and list ids) plus its
    verification and venue metadata.

    Parameters
    ----------
    spec:
        The locked research spec (task_type and question are read).
    results:
        Optional results mapping; used only for extra method keywords.
    payload:
        Registry override (tests pass a small fixture registry).
    max_seeds:
        Maximum records returned. Defaults to literature.max_seed_injections
        when that config key is set, else DEFAULT_MAX_SEEDS.
    """
    registry = dict(payload) if payload is not None else load_seeds()
    families = _family_configs(registry)
    family_name = _classify_spec(spec, results, registry)
    family = families.get(family_name) or families.get("default") or {}
    topics = canon_topics(registry)
    wanted_lists: list[str] = []
    for topic_id in list(family.get("methods_canon") or []) + list(
        family.get("topic_canon") or []
    ):
        if str(topic_id) not in wanted_lists:
            wanted_lists.append(str(topic_id))

    family_depth = family.get("max_seed_injections")
    if max_seeds is None:
        lit_cfg = (dict(config or {}).get("literature") or {}) if config else {}
        default_depth = int(lit_cfg.get("max_seed_injections", DEFAULT_MAX_SEEDS))
        # A spec family may set its own canon depth (PHASE1F section 6 dropout
        # retrieval: the recent retrieved pool otherwise dominates the
        # reference list, and a deeper canon list would push the median
        # reference age past the anchors' p90).
        try:
            depth = int(family_depth) if family_depth is not None else default_depth
        except (TypeError, ValueError):
            depth = default_depth
        max_seeds = depth
    limit = max(0, int(max_seeds))

    methods_records: list[dict[str, Any]] = []
    topic_records: list[dict[str, Any]] = []
    seen: set[str] = set()
    for topic_id in wanted_lists:
        topic = topics.get(topic_id)
        if topic is None:
            continue
        for work in topic.get("works") or []:
            if not isinstance(work, Mapping):
                continue
            verification = work.get("verification") or {}
            if str(verification.get("status") or "") != VERIFIED:
                continue
            seed_id = str(work.get("id") or "")
            if not seed_id or seed_id in seen:
                continue
            canon = _canon_match(work, topic_id, topic, family)
            if not canon["topic"]:
                continue
            seen.add(seed_id)
            seed = dict(work)
            seed["canon"] = canon
            seed["seed_topic"] = topic_id
            seed["language"] = str(seed.get("language") or "en")
            (methods_records if canon["methods"] else topic_records).append(seed)

    def _order(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return sorted(
            records,
            key=lambda record: (
                -float(record.get("cited_by_count") or 0),
                int(record.get("year") or 3000),
                str(record.get("id") or ""),
            ),
        )

    selected = _order(methods_records) + _order(topic_records)
    if limit:
        selected = selected[: max(limit, METHODS_CANON_MIN)]
    return selected


def canon_tags_by_id(
    payload: Mapping[str, Any],
    spec: Mapping[str, Any],
    results: Mapping[str, Any] | None = None,
) -> dict[str, dict[str, Any]]:
    """Canon tags for every stored verified work, keyed by work id.

    Used by the released-paper reference check to count the canon works a
    bibliography actually cites. The tags are the same ones select_seeds
    attaches, so the Writer requirement and the released check cannot
    disagree.
    """
    registry = dict(payload)
    families = _family_configs(registry)
    family = families.get(_classify_spec(spec, results, registry)) or families.get(
        "default"
    ) or {}
    tags: dict[str, dict[str, Any]] = {}
    for topic_id, topic in canon_topics(registry).items():
        for work in topic.get("works") or []:
            if not isinstance(work, Mapping):
                continue
            if str((work.get("verification") or {}).get("status") or "") != VERIFIED:
                continue
            work_id = str(work.get("id") or "")
            if not work_id:
                continue
            tags[work_id] = _canon_match(work, topic_id, topic, family)
    return tags


def _canon_of(record: Mapping[str, Any]) -> dict[str, Any]:
    """Canon tags of a seed record (handles seed records and pool papers)."""
    canon = record.get("canon") or record.get("seed_canon") or {}
    return dict(canon) if isinstance(canon, Mapping) else {}


def canon_counts(pool: Iterable[Mapping[str, Any]]) -> dict[str, int]:
    """Count distinct canon works in a Writer pool.

    A work counts as a topic-canon work when its record carries canon.topic
    (or seed_canon.topic); it counts as a methods-canon work when
    canon.methods is true. Records without canon tags (retrieved papers, or
    seeds from an older registry) count towards neither, so the count never
    overstates the requirement.
    """
    seen_topic: set[str] = set()
    seen_methods: set[str] = set()
    for record in pool or []:
        canon = _canon_of(record)
        if not canon:
            continue
        key = str(
            record.get("seed_id")
            or record.get("paperId")
            or record.get("id")
            or id(record)
        )
        if canon.get("topic"):
            seen_topic.add(key)
        if canon.get("methods"):
            seen_methods.add(key)
    return {"topic_canon": len(seen_topic), "methods_canon": len(seen_methods)}


def canon_requirement_met(pool: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """Check the section-8 canon requirement against a pool or bibliography."""
    counts = canon_counts(pool)
    return {
        "counts": counts,
        "required": {
            "topic_canon": TOPIC_CANON_MIN,
            "methods_canon": METHODS_CANON_MIN,
        },
        "met": counts["topic_canon"] >= TOPIC_CANON_MIN
        and counts["methods_canon"] >= METHODS_CANON_MIN,
    }


def writer_requirement_text(
    pool: Iterable[Mapping[str, Any]],
    spec: Mapping[str, Any] | None = None,
) -> str:
    """The exact Writer-side canon requirement block.

    The Lead owns agent_prompts/writer.yaml and wires this text into the
    prompt. pool is the tagged seed list from select_seeds (or
    literature_context.papers, whose seed records carry seed_canon). The
    returned text is deterministic and contains no invented numbers: the keys
    come from the selected records.
    """
    records = list(pool or [])
    methods_keys = [
        "seed_" + str(record.get("id") or "")
        for record in records
        if _canon_of(record).get("methods")
    ]
    topic_keys = [
        "seed_" + str(record.get("id") or "")
        for record in records
        if _canon_of(record).get("topic")
    ]
    family = ""
    if spec:
        try:
            family = classify_spec(spec)
        except (ValueError, OSError):
            family = ""
    lines = [
        "## Canon requirement (checked after you write)",
        "",
        "The previous phase released papers that cited none of the methods "
        "literature their design depends on. This paper must cite:",
        f"- at least {TOPIC_CANON_MIN} distinct topic-canon works from the "
        "Canonical References below;",
        f"- at least {METHODS_CANON_MIN} of those must be methods-canon works "
        "(the design, estimation or evaluation literature for this analysis).",
    ]
    if family:
        lines.append(f"Spec family: {family}.")
    lines.append(
        "Cite a canon work only where it supports the sentence. Cite the "
        "remainder of the reference list only for claims those works support; "
        "do not pad the bibliography."
    )
    if methods_keys:
        lines.append("")
        lines.append("Methods-canon keys: " + ", ".join(methods_keys))
    if topic_keys:
        lines.append("Topic-canon keys: " + ", ".join(topic_keys))
    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Registry verification (used by scripts/seed_references.py)
# ---------------------------------------------------------------------------


def verify_registry(
    payload: dict[str, Any],
    *,
    api: LiteratureAPI | None = None,
    only_ids: Iterable[str] | None = None,
    recheck: bool = False,
    drop_unverified: bool = True,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Verify every canon work against Crossref/OpenAlex, updating payload.

    For each work: if it already has verification.status == verified and
    recheck is false, the cached record is kept and the API is not called;
    otherwise verify_seed_work runs and the returned record (API metadata,
    verification, venue record) replaces the entry. With
    drop_unverified=True a work that cannot be verified is removed from its
    topic and appended to payload['dropped_seeds'] with its checks (it is
    never injected).

    Returns (payload, results) where results has one dict per work for the
    verification report.
    """
    client = api or LiteratureAPI()
    wanted = {str(item) for item in (only_ids or [])}
    results: list[dict[str, Any]] = []
    dropped: list[dict[str, Any]] = []
    for topic in payload.get("topics") or []:
        if not isinstance(topic, dict):
            continue
        topic_id = str(topic.get("id") or "")
        kept_works: list[dict[str, Any]] = []
        for work in topic.get("works") or []:
            if not isinstance(work, dict):
                continue
            work_id = str(work.get("id") or "")
            if wanted and work_id not in wanted:
                kept_works.append(work)
                continue
            cached_status = str((work.get("verification") or {}).get("status") or "")
            if cached_status == VERIFIED and not recheck:
                results.append(
                    {
                        "id": work_id,
                        "topic": topic_id,
                        "status": VERIFIED,
                        "cached": True,
                        "sources": (work.get("verification") or {}).get("sources"),
                    }
                )
                kept_works.append(work)
                continue
            record = verify_seed_work(work, client)
            status = str((record.get("verification") or {}).get("status") or UNVERIFIED)
            merged: dict[str, Any] = {
                key: work[key]
                for key in (
                    "id",
                    "canon_role",
                    "canon_source",
                    "search_title",
                    "kind",
                    "author_families",
                    "isbn",
                    "openalex_id",
                    "publisher_catalogue_url",
                    "title",
                    "year",
                    "authors",
                    "venue",
                )
                if key in work
            }
            merged.update(
                {key: value for key, value in record.items() if key not in ("id", "checks")}
            )
            merged["id"] = work_id
            merged["checks"] = record.get("checks") or []
            results.append(
                {
                    "id": work_id,
                    "topic": topic_id,
                    "status": status,
                    "cached": False,
                    "sources": (record.get("verification") or {}).get("sources"),
                    "checks": record.get("checks") or [],
                    "budget_exhausted": client.stats.budget_exhausted,
                }
            )
            if status == VERIFIED:
                kept_works.append(merged)
            else:
                dropped.append(
                    {
                        "id": work_id,
                        "topic": topic_id,
                        "title": str(work.get("title") or record.get("title") or ""),
                        "author_families": work.get("author_families") or [],
                        "year": work.get("year"),
                        "reason": "unverifiable: no Crossref/OpenAlex title match",
                        "checks": [
                            {key: check.get(key) for key in ("source", "status")}
                            for check in (record.get("checks") or [])
                        ],
                    }
                )
        if drop_unverified:
            topic["works"] = kept_works
    if dropped:
        payload.setdefault("dropped_seeds", [])
        payload["dropped_seeds"].extend(dropped)
    payload["updated"] = datetime.now(UTC).date().isoformat()
    return payload, results


def summarize_registry(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Counts used by the verification report and the quality evidence."""
    topics: dict[str, dict[str, int]] = {}
    total = verified = methods = 0
    for topic_id, topic in canon_topics(payload).items():
        works = [work for work in topic.get("works") or [] if isinstance(work, Mapping)]
        n_verified = sum(
            1
            for work in works
            if str((work.get("verification") or {}).get("status") or "") == VERIFIED
        )
        n_methods = sum(
            1
            for work in works
            if str(work.get("canon_role") or topic.get("role") or ROLE_TOPIC)
            == ROLE_METHODS
        )
        topics[topic_id] = {
            "n": len(works),
            "verified": n_verified,
            "methods": n_methods,
        }
        total += len(works)
        verified += n_verified
        methods += n_methods
    venue_available = 0
    for _topic, work in iter_canon_works(payload):
        record = work.get("venue_record")
        if isinstance(record, Mapping) and record.get("availability") == "openalex":
            venue_available += 1
    return {
        "schema": "literature_seeds_report_v1",
        "n_works": total,
        "n_verified": verified,
        "n_unverified": total - verified,
        "n_methods": methods,
        "n_venue_records": venue_available,
        "n_dropped": len(payload.get("dropped_seeds") or []),
        "topics": topics,
    }



# ---------------------------------------------------------------------------
# PHASE 1f section 6 / H12: the E-value method source
# ---------------------------------------------------------------------------
#
# Phase 1e shipped CAU papers that report an E-value while the source was only
# cited somewhere else in the paper (or not at all): the advisory claim rule
# required a paragraph-level citation, and the release fact inherited the
# rule. PHASE1F_INSTRUCTIONS section 6 approves the deterministic repair:
# wherever an E-value is reported, cite VanderWeele and Ding (2017)
# automatically from the verified seeds, and take the interpretation from the
# 1e section 6 template. This module owns the seed side of that repair: the
# record is only ever returned with verification.status == "verified", never
# from a search hint.

#: Registry id of the E-value method source (causal_inference methods canon).
EVALUE_METHOD_SEED_ID = "vanderweele_ding2017"

#: Bibliography key the pipeline gives a seed record (src.literature_relevance).
EVALUE_METHOD_BIB_KEY = "seed_" + EVALUE_METHOD_SEED_ID


def evalue_method_seed(
    payload: Optional[Mapping[str, Any]] = None,
) -> Optional[dict[str, Any]]:
    """The verified E-value method seed record, or None.

    Only a stored record whose verification.status is "verified" is returned;
    the repair never cites a work the registry could not verify
    (PHASE1F_INSTRUCTIONS Q31 rule: never inject an unverified work).
    """
    registry = dict(payload) if payload is not None else load_seeds()
    for topic in registry.get("topics") or []:
        if not isinstance(topic, Mapping):
            continue
        for work in topic.get("works") or []:
            if not isinstance(work, Mapping):
                continue
            if str(work.get("id") or "") != EVALUE_METHOD_SEED_ID:
                continue
            verification = work.get("verification") or {}
            if not isinstance(verification, Mapping):
                continue
            if str(verification.get("status") or "") != VERIFIED:
                continue
            return dict(work)
    return None


def evalue_method_bib_key(
    seed: Optional[Mapping[str, Any]] = None,
) -> str:
    """Bibliography key for the E-value method source ("" when unverified)."""
    record = seed if seed is not None else evalue_method_seed()
    if record is None:
        return ""
    return EVALUE_METHOD_BIB_KEY


def evalue_interpretation_sentence() -> str:
    """The standard E-value interpretation, derived from the 1e template.

    PHASE1F_INSTRUCTIONS section 6 says the interpretation is taken from the
    1e section 6 template (src.methods_checks.E_VALUE_TEMPLATE), so the repair
    paraphrases that template instead of writing new prose. The template's
    first two sentences are the reader-facing definition and the
    "sensitivity quantity, not a verdict" warning; the rest is an instruction
    to the writer. Derived deterministically, so the two cannot drift: a test
    pins the template's required phrases to this output.
    """
    from src.methods_checks import E_VALUE_TEMPLATE

    text = " ".join(str(E_VALUE_TEMPLATE or "").split())
    lowered = text.lower()
    if lowered.startswith("e-value:"):
        text = text[len("e-value:"):].strip()
        lowered = text.lower()
    stop = lowered.find("result is fragile.")
    if stop != -1:
        text = text[: stop + len("result is fragile.")]
    if not text:
        return ""
    return "The E-value is " + text.replace(" BOTH ", " both ")


def evalue_seed_evidence(
    seed: Optional[Mapping[str, Any]] = None,
) -> dict[str, Any]:
    """Audit trail of the E-value seed used by a repair (source + DOI)."""
    record = seed if seed is not None else evalue_method_seed()
    if record is None:
        return {"available": False}
    verification = record.get("verification") or {}
    return {
        "available": True,
        "seed_id": str(record.get("id") or ""),
        "title": str(record.get("title") or ""),
        "year": record.get("year"),
        "venue": str(record.get("venue") or ""),
        "doi": str(record.get("doi") or ""),
        "openalex_id": str(record.get("openalex_id") or ""),
        "verification_sources": list(verification.get("sources") or []),
        "verified_when": str(verification.get("checked_at") or ""),
    }

