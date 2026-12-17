"""Multi-source live literature scanner & local cross-domain dataset cataloger.

Extends ``src/research/scan.py`` (arXiv + OpenAlex) with:
- Semantic Scholar Graph API (using ``SEMANTIC_SCHOLAR_API_KEY`` when set)
- Crossref API (domain-aware quantitative methodology & domain statistics journals)
- Concise arXiv multi-term queries (avoiding exact-phrase 0-hit failure modes)
- Rich bibliographic metadata (authors, venue, DOI, arXiv ID, citation count)
  so every downstream NearestNeighbour and BibTeX entry is 100% grounded in
  live retrieved records (zero fabricated citations)
- Local dataset discovery over ``data_registry/datasets/*.yaml`` and ``data/raw/``
  across psychology, social science, biostatistics/trials, and education
  (strictly excluding sealed/heldout directories).

Fully testable offline via injected ``Transport`` callables.
"""
from __future__ import annotations

import json
import os
import re
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import requests
import yaml

from src.research.scan import (
    ARXIV_CATEGORIES,
    METHODS_JOURNALS,
    Query,
    Record,
    ScanResult,
    Transport,
)

EXTENDED_METHODS_JOURNALS: tuple[str, ...] = METHODS_JOURNALS + (
    "Behavior Research Methods",
    "Biometrical Journal",
    "Statistics in Medicine",
    "Biometrics",
    "Journal of the American Statistical Association",
    "Journal of Econometrics",
    "Sociological Methods & Research",
    "Journal of Educational Data Mining",
    "AERA Open",
)

SUPPORTED_DOMAINS: tuple[str, ...] = (
    "general",
    "psychology",
    "education",
    "biostatistics",
    "econometrics",
    "social_science",
    "epidemiology",
    "sociology",
    "economics",
    "public_policy",
)

# Verified print/electronic ISSNs for flagship quantitative-methods journals by domain
DOMAIN_METHODS_ISSNS: dict[str, tuple[str, ...]] = {
    "general": (
        "1082-989X",  # Psychological Methods
        "0033-3123",  # Psychometrika
        "1076-9986",  # JEBS
        "0027-3171",  # Multivariate Behavioral Research
        "1554-3528",  # Behavior Research Methods
        "0323-3847",  # Biometrical Journal
        "0277-6715",  # Statistics in Medicine
        "0162-1459",  # JASA
    ),
    "psychology": (
        "1082-989X",  # Psychological Methods
        "1939-1463",  # Psychological Methods (online)
        "0033-3123",  # Psychometrika
        "0027-3171",  # Multivariate Behavioral Research
        "1554-3528",  # Behavior Research Methods
        "1070-5511",  # Structural Equation Modeling
    ),
    "education": (
        "1076-9986",  # JEBS
        "0033-3123",  # Psychometrika
        "1082-989X",  # Psychological Methods
        "0027-3171",  # Multivariate Behavioral Research
        "2332-8584",  # AERA Open
    ),
    "biostatistics": (
        "0323-3847",  # Biometrical Journal
        "1521-4036",  # Biometrical Journal (online)
        "0277-6715",  # Statistics in Medicine
        "1097-0258",  # Statistics in Medicine (online)
        "0006-341X",  # Biometrics
        "1465-4644",  # Biostatistics
    ),
    "econometrics": (
        "0304-4076",  # Journal of Econometrics
        "0735-0015",  # Journal of Business & Economic Statistics
        "0883-7252",  # Journal of Applied Econometrics
        "0162-1459",  # JASA
    ),
    "social_science": (
        "0049-1241",  # Sociological Methods & Research
        "1082-989X",  # Psychological Methods
        "1076-9986",  # JEBS
        "0027-3171",  # Multivariate Behavioral Research
        "0162-1459",  # JASA
    ),
}

# Sealed paths that must NEVER be inspected or referenced by automated discovery
_FORBIDDEN_PATH_TOKENS: tuple[str, ...] = (
    "heldout",
    "prose_style",
    "prose_heldout_sealed",
    "style_pass",
    "LSAR-public",
)


@dataclass(frozen=True)
class EnrichedRecord:
    """Bibliographically complete retrieved paper record (convertible to ``scan.Record``)."""

    source: str
    title: str
    identifier: str = ""  # Canonical DOI, arXiv URL, or Semantic Scholar ID
    year: int | None = None
    abstract: str = ""
    authors: tuple[str, ...] = ()
    venue: str = ""
    doi: str = ""
    arxiv_id: str = ""
    citation_count: int | None = None

    def to_scan_record(self) -> Record:
        return Record(
            source=self.source,
            title=self.title,
            identifier=self.identifier or self.doi or self.arxiv_id,
            year=self.year,
            abstract=self.abstract,
        )

    def short_citation(self) -> str:
        yr = str(self.year) if self.year else "n.d."
        if not self.authors:
            lead = "Unknown"
        elif len(self.authors) == 1:
            lead = self.authors[0].split()[-1]
        elif len(self.authors) == 2:
            lead = f"{self.authors[0].split()[-1]} & {self.authors[1].split()[-1]}"
        else:
            lead = f"{self.authors[0].split()[-1]} et al."
        venue_part = f", {self.venue}" if self.venue else ""
        return f"{lead} ({yr}{venue_part})"

    def canonical_resolves(self) -> str:
        if self.doi:
            d = self.doi.removeprefix("https://doi.org/").removeprefix("http://dx.doi.org/")
            return f"doi:{d}"
        if self.arxiv_id:
            return f"arXiv:{self.arxiv_id.removeprefix('arXiv:')}"
        return self.identifier

    def to_dict(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "title": self.title,
            "identifier": self.identifier,
            "year": self.year,
            "abstract": self.abstract,
            "authors": list(self.authors),
            "venue": self.venue,
            "doi": self.doi,
            "arxiv_id": self.arxiv_id,
            "citation_count": self.citation_count,
            "short_citation": self.short_citation(),
            "resolves": self.canonical_resolves(),
        }


@dataclass
class MultiSourceScanResult:
    queries: list[Query] = field(default_factory=list)
    records: list[EnrichedRecord] = field(default_factory=list)
    failures: list[str] = field(default_factory=list)
    n_duplicates: int = 0

    def to_scan_result(self) -> ScanResult:
        return ScanResult(
            queries=list(self.queries),
            records=[r.to_scan_record() for r in self.records],
            failures=list(self.failures),
            n_duplicates=self.n_duplicates,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_queries": len(self.queries),
            "n_records": len(self.records),
            "n_duplicates": self.n_duplicates,
            "failures": list(self.failures),
            "queries": [q.to_dict() for q in self.queries],
            "records": [r.to_dict() for r in self.records],
        }


def _dedupe_enriched_key(rec: EnrichedRecord) -> str:
    if rec.doi:
        return "doi:" + rec.doi.lower().removeprefix("https://doi.org/").strip("/")
    if rec.arxiv_id:
        aid = re.sub(r"v\d+$", "", rec.arxiv_id.lower().removeprefix("arxiv:").strip())
        return "arxiv:" + aid
    return "title:" + re.sub(r"[^a-z0-9]+", "", rec.title.lower())


def build_multi_source_plan(
    queries_by_source: Mapping[str, Sequence[str]],
    *,
    years: tuple[int, int] = (2020, 2026),
    per_query: int = 12,
    include_openalex: bool = False,
    domain: str = "general",
    filter_crossref_issns: bool = True,
    foundational_start_year: int = 1975,
) -> list[Query]:
    """Construct deterministic multi-source API queries from structured search phrases.

    ``queries_by_source`` accepts keys: ``arxiv`` (concise 2-4 word phrases),
    ``semantic_scholar``, ``crossref``, and optionally ``openalex``.
    ``domain`` selects targeted quantitative-methods journal ISSN filters for Crossref.
    """
    norm_domain = (domain or "general").strip().lower()
    if norm_domain not in DOMAIN_METHODS_ISSNS:
        norm_domain = "general"
    domain_issns = DOMAIN_METHODS_ISSNS[norm_domain]
    plan: list[Query] = []

    for s2_idx, phrase in enumerate(queries_by_source.get("semantic_scholar") or ()):
        q = phrase.strip()
        if not q:
            continue
        s2_start = years[0] if s2_idx == 0 else min(years[0], foundational_start_year)
        plan.append(
            Query(
                source="semantic_scholar",
                purpose=f"Semantic Scholar literature scan: {q}",
                url="https://api.semanticscholar.org/graph/v1/paper/search",
                params={
                    "query": q,
                    "limit": min(per_query, 25),
                    "year": f"{s2_start}-{years[1]}",
                    "fields": "title,year,authors,venue,journal,abstract,citationCount,externalIds",
                },
            )
        )

    for phrase in queries_by_source.get("arxiv") or ():
        q = phrase.strip()
        if not q:
            continue
        # Join individual tokens with AND rather than brittle exact-phrase quoting
        tokens = [t for t in re.findall(r"[A-Za-z0-9-]+", q) if len(t) > 1][:5]
        if not tokens:
            continue
        term_expr = " AND ".join(f"all:{t}" for t in tokens)
        cat_expr = " OR ".join(f"cat:{c}" for c in ARXIV_CATEGORIES)
        plan.append(
            Query(
                source="arxiv",
                purpose=f"arXiv methods scan ({', '.join(ARXIV_CATEGORIES)}): {q}",
                url="https://export.arxiv.org/api/query",
                params={
                    "search_query": f"({cat_expr}) AND ({term_expr})",
                    "max_results": min(per_query, 20),
                    "sortBy": "relevance",
                    "sortOrder": "descending",
                },
            )
        )

    for cr_idx, phrase in enumerate(queries_by_source.get("crossref") or ()):
        q = phrase.strip()
        if not q:
            continue
        cr_start = years[0] if cr_idx == 0 else min(years[0], foundational_start_year)
        base_filter = f"from-pub-date:{cr_start}-01-01,type:journal-article"
        if filter_crossref_issns and domain_issns and cr_idx == 0:
            issn_clause = ",".join(f"issn:{issn}" for issn in domain_issns)
            cr_filter = f"{base_filter},{issn_clause}"
            purpose = f"Crossref {norm_domain} methods journals ISSN scan: {q}"
        else:
            cr_filter = base_filter
            purpose = f"Crossref journal literature scan: {q}"
        plan.append(
            Query(
                source="crossref",
                purpose=purpose,
                url="https://api.crossref.org/works",
                params={
                    "query.bibliographic": q,
                    "filter": cr_filter,
                    "rows": min(per_query, 15),
                    "sort": "relevance",
                },
            )
        )

    if include_openalex:
        for phrase in queries_by_source.get("openalex") or ():
            q = phrase.strip()
            if not q:
                continue
            plan.append(
                Query(
                    source="openalex",
                    purpose=f"OpenAlex methods scan: {q}",
                    url="https://api.openalex.org/works",
                    params={
                        "search": q,
                        "filter": f"from_publication_date:{years[0]}-01-01",
                        "per-page": min(per_query, 15),
                    },
                )
            )

    return plan


# ---------------------------------------------------------------------------
# Source Parsers
# ---------------------------------------------------------------------------
def parse_arxiv_enriched(body: str) -> list[EnrichedRecord]:
    out: list[EnrichedRecord] = []
    for entry in re.findall(r"<entry>(.*?)</entry>", body, re.DOTALL):
        tm = re.search(r"<title>(.*?)</title>", entry, re.DOTALL)
        if not tm:
            continue
        title = re.sub(r"\s+", " ", tm.group(1)).strip()
        im = re.search(r"<id>(.*?)</id>", entry, re.DOTALL)
        ident = im.group(1).strip() if im else ""
        aid = ""
        am = re.search(r"arxiv\.org/abs/([0-9]+\.[0-9]+(?:v\d+)?)", ident)
        if am:
            aid = am.group(1)
        sm = re.search(r"<summary>(.*?)</summary>", entry, re.DOTALL)
        abstract = re.sub(r"\s+", " ", sm.group(1)).strip() if sm else ""
        pm = re.search(r"<published>(\d{4})", entry)
        year = int(pm.group(1)) if pm else None
        authors = tuple(
            re.sub(r"\s+", " ", a).strip()
            for a in re.findall(r"<author>\s*<name>(.*?)</name>", entry, re.DOTALL)
        )
        out.append(
            EnrichedRecord(
                source="arxiv",
                title=title,
                identifier=ident or (f"arXiv:{aid}" if aid else ""),
                year=year,
                abstract=abstract,
                authors=authors[:8],
                venue="arXiv preprint",
                arxiv_id=aid,
            )
        )
    return out


def parse_semantic_scholar_enriched(body: str) -> list[EnrichedRecord]:
    try:
        payload = json.loads(body)
    except (ValueError, TypeError):
        return []
    out: list[EnrichedRecord] = []
    for item in payload.get("data") or []:
        if not isinstance(item, dict):
            continue
        title = str(item.get("title") or "").strip()
        if not title:
            continue
        ext = item.get("externalIds") or {}
        doi = str(ext.get("DOI") or "").strip()
        arxiv_id = str(ext.get("ArXiv") or "").strip()
        ident = f"https://doi.org/{doi}" if doi else (f"arXiv:{arxiv_id}" if arxiv_id else str(item.get("paperId") or ""))
        authors = tuple(
            str(a.get("name") or "").strip()
            for a in (item.get("authors") or [])
            if isinstance(a, dict) and a.get("name")
        )
        venue = str(item.get("venue") or "").strip()
        if not venue and isinstance(item.get("journal"), dict):
            venue = str(item["journal"].get("name") or "").strip()
        year_raw = item.get("year")
        year = int(year_raw) if isinstance(year_raw, int) else None
        cc_raw = item.get("citationCount")
        cc = int(cc_raw) if isinstance(cc_raw, int) else None
        out.append(
            EnrichedRecord(
                source="semantic_scholar",
                title=title,
                identifier=ident,
                year=year,
                abstract=str(item.get("abstract") or "").strip(),
                authors=authors[:8],
                venue=venue,
                doi=doi,
                arxiv_id=arxiv_id,
                citation_count=cc,
            )
        )
    return out


def parse_crossref_enriched(body: str) -> list[EnrichedRecord]:
    try:
        payload = json.loads(body)
    except (ValueError, TypeError):
        return []
    items = (payload.get("message") or {}).get("items") or []
    out: list[EnrichedRecord] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        titles = item.get("title") or []
        title = str(titles[0] if titles else "").strip()
        if not title:
            continue
        doi = str(item.get("DOI") or "").strip()
        authors_list: list[str] = []
        for a in (item.get("author") or [])[:8]:
            if not isinstance(a, dict):
                continue
            fam = str(a.get("family") or "").strip()
            giv = str(a.get("given") or "").strip()
            if fam:
                authors_list.append(f"{giv} {fam}".strip())
        ct = item.get("container-title") or []
        venue = str(ct[0] if ct else "").strip()
        yr_block = (
            item.get("published-print")
            or item.get("published-online")
            or item.get("issued")
            or {}
        )
        parts = yr_block.get("date-parts") or [[None]]
        year = int(parts[0][0]) if parts and parts[0] and isinstance(parts[0][0], int) else None
        raw_abs = str(item.get("abstract") or "")
        clean_abs = re.sub(r"<[^>]+>", " ", raw_abs)
        clean_abs = re.sub(r"\s+", " ", clean_abs).strip()
        cc_raw = item.get("is-referenced-by-count")
        cc = int(cc_raw) if isinstance(cc_raw, int) else None
        out.append(
            EnrichedRecord(
                source="crossref",
                title=title,
                identifier=f"https://doi.org/{doi}" if doi else "",
                year=year,
                abstract=clean_abs,
                authors=tuple(authors_list),
                venue=venue,
                doi=doi,
                citation_count=cc,
            )
        )
    return out


def parse_openalex_enriched(body: str) -> list[EnrichedRecord]:
    try:
        payload = json.loads(body)
    except (ValueError, TypeError):
        return []
    out: list[EnrichedRecord] = []
    for work in payload.get("results") or []:
        if not isinstance(work, dict):
            continue
        title = str(work.get("title") or work.get("display_name") or "").strip()
        if not title:
            continue
        doi = str(work.get("doi") or "").strip().removeprefix("https://doi.org/")
        ident = f"https://doi.org/{doi}" if doi else str(work.get("id") or "")
        yr = work.get("publication_year")
        year = int(yr) if isinstance(yr, int) else None
        authors = tuple(
            str((a.get("author") or {}).get("display_name") or "").strip()
            for a in (work.get("authorships") or [])[:8]
            if isinstance(a, dict) and (a.get("author") or {}).get("display_name")
        )
        venue = str(((work.get("primary_location") or {}).get("source") or {}).get("display_name") or "")
        cc = work.get("cited_by_count")
        out.append(
            EnrichedRecord(
                source="openalex",
                title=title,
                identifier=ident,
                year=year,
                authors=authors,
                venue=venue,
                doi=doi,
                citation_count=int(cc) if isinstance(cc, int) else None,
            )
        )
    return out


_ENRICHED_PARSERS: dict[str, Callable[[str], list[EnrichedRecord]]] = {
    "arxiv": parse_arxiv_enriched,
    "semantic_scholar": parse_semantic_scholar_enriched,
    "crossref": parse_crossref_enriched,
    "openalex": parse_openalex_enriched,
}


def make_live_http_transport(
    *,
    timeout: float = 20.0,
    delay_sec: float = 1.05,
    user_agent: str = "QMARS/8.0 (mailto:qmars-research@example.org)",
) -> Transport:
    """Create a polite live HTTP transport supporting Semantic Scholar API key & pacing."""
    s2_key = os.environ.get("SEMANTIC_SCHOLAR_API_KEY", "").strip()
    last_ts: dict[str, float] = {}

    def _transport(url: str, params: dict[str, Any]) -> tuple[str, int]:
        host = url.split("/")[2] if "://" in url else url
        now = time.time()
        gap = now - last_ts.get(host, 0.0)
        if gap < delay_sec:
            time.sleep(delay_sec - gap)
        headers = {"User-Agent": user_agent}
        if "semanticscholar.org" in host and s2_key:
            headers["x-api-key"] = s2_key
        resp = requests.get(url, params=params, headers=headers, timeout=timeout)
        last_ts[host] = time.time()
        return resp.text, int(resp.status_code)

    return _transport


def collect_multi_source(
    plan: Iterable[Query],
    transport: Transport,
    *,
    require_any: bool = True,
) -> MultiSourceScanResult:
    """Execute multi-source scan, merge/deduplicate preferring richer metadata (abstract+DOI)."""
    res = MultiSourceScanResult()
    raw_records: list[EnrichedRecord] = []

    for query in plan:
        res.queries.append(query)
        try:
            body, status = transport(query.url, query.params)
        except Exception as exc:  # noqa: BLE001
            res.failures.append(f"{query.source}: {type(exc).__name__}: {exc}")
            continue
        if status != 200:
            res.failures.append(f"{query.source}: HTTP {status} ({query.purpose[:60]})")
            continue
        parser = _ENRICHED_PARSERS.get(query.source)
        if parser is None:
            res.failures.append(f"{query.source}: no parser")
            continue
        raw_records.extend(parser(body))

    seen: dict[str, EnrichedRecord] = {}
    for rec in raw_records:
        key = _dedupe_enriched_key(rec)
        if key in seen:
            res.n_duplicates += 1
            old = seen[key]
            # Keep whichever copy has more bibliographic detail (abstract + DOI + authors)
            old_score = int(bool(old.abstract)) * 3 + int(bool(old.doi)) * 2 + int(bool(old.authors))
            new_score = int(bool(rec.abstract)) * 3 + int(bool(rec.doi)) * 2 + int(bool(rec.authors))
            if new_score > old_score:
                seen[key] = rec
            continue
        seen[key] = rec

    res.records = list(seen.values())
    if require_any and not res.records:
        raise RuntimeError(
            f"Multi-source literature scan returned 0 records across {len(res.queries)} queries "
            f"({'; '.join(res.failures[:4])})."
        )
    return res


# ---------------------------------------------------------------------------
# Local Educational Dataset Cataloger (Safe Read-Only Discovery)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class LocalDatasetEntry:
    dataset_id: str
    full_name: str
    local_path: str
    registered_yaml: str = ""
    structure: str = ""
    capabilities: tuple[str, ...] = ()
    notes: str = ""
    allowed_domains: tuple[str, ...] = ()
    disallowed_venues: tuple[str, ...] = ()
    access_tier: str = "public_use"
    pitfalls_summary: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "dataset_id": self.dataset_id,
            "full_name": self.full_name,
            "local_path": self.local_path,
            "registered_yaml": self.registered_yaml,
            "structure": self.structure,
            "capabilities": list(self.capabilities),
            "notes": self.notes,
            "allowed_domains": list(self.allowed_domains),
            "disallowed_venues": list(self.disallowed_venues),
            "access_tier": self.access_tier,
            "pitfalls_summary": self.pitfalls_summary,
        }


def discover_local_datasets(repo_root: str | Path) -> list[LocalDatasetEntry]:
    """Safely catalog registered datasets and raw folders without touching sealed paths."""
    root = Path(repo_root)
    entries: dict[str, LocalDatasetEntry] = {}

    reg_dir = root / "data_registry" / "datasets"
    if reg_dir.is_dir():
        for yp in sorted(reg_dir.glob("*.yaml")):
            if yp.name.endswith("_draft.yaml") or any(tok in str(yp) for tok in _FORBIDDEN_PATH_TOKENS):
                continue
            try:
                cfg = yaml.safe_load(yp.read_text(encoding="utf-8")) or {}
            except (OSError, yaml.YAMLError):
                continue
            ds_id = str(cfg.get("name") or yp.stem)
            full_name = str(cfg.get("full_name") or ds_id)
            struct = str(cfg.get("data_structure") or "tabular")
            caps: list[str] = []
            if "multilevel" in struct.lower() or "multi-site" in struct.lower():
                caps.append("multilevel")
            if cfg.get("waves") or "longitudinal" in full_name.lower() or "longitudinal" in struct.lower():
                caps.append("longitudinal")
            if "survival" in struct.lower() or "time-to-event" in struct.lower():
                caps.append("survival")
            if "randomized" in struct.lower():
                caps.append("rct")
            if cfg.get("plausible_values"):
                caps.append("plausible_values")
            sd = cfg.get("survey_design") or {}
            if isinstance(sd, dict) and (sd.get("weights") or {}).get("available"):
                rep_m = str(sd.get("replicate_method") or "").lower()
                caps.append(f"survey_weights_{rep_m}" if rep_m else "survey_weights")
            ml_note = str(cfg.get("multilevel_note") or "")
            if "suppressed" in ml_note.lower():
                caps.append("school_ids_suppressed")
            elif "multilevel" in struct.lower() or "multi-site" in struct.lower():
                caps.append("school_ids_observed")
            levels = cfg.get("levels") or {}
            lvl_str = ", ".join(f"{k}={v}" for k, v in levels.items()) if isinstance(levels, dict) else ""
            allowed_doms = tuple(str(x).lower() for x in (cfg.get("allowed_domains") or []))
            disallowed_vens = tuple(str(x).upper() for x in (cfg.get("disallowed_venues") or []))
            acc_tier = str(cfg.get("access_tier") or cfg.get("access") or "public_use")
            pitfalls = [
                str(p.get("id") or "")
                for p in (cfg.get("common_pitfalls") or [])
                if isinstance(p, Mapping) and p.get("id")
            ]
            raw_guess = root / "data" / "raw" / ds_id
            if ds_id == "hsls09_public":
                raw_guess = root / "data" / "raw" / "hsls_17_student_pets_sr_v1_0.csv"
            entries[ds_id] = LocalDatasetEntry(
                dataset_id=ds_id,
                full_name=full_name,
                local_path=str(raw_guess.relative_to(root)) if raw_guess.exists() else f"data/raw/{ds_id}",
                registered_yaml=str(yp.relative_to(root)),
                structure=struct,
                capabilities=tuple(sorted(set(caps))),
                notes=f"{lvl_str}. {ml_note[:200]}".strip(". "),
                allowed_domains=allowed_doms,
                disallowed_venues=disallowed_vens,
                access_tier=acc_tier,
                pitfalls_summary=", ".join(pitfalls),
            )

    raw_dir = root / "data" / "raw"
    known_raw_hints: dict[str, tuple[str, str, tuple[str, ...], str]] = {
        "TIMSS_2023": (
            "IEA TIMSS 2023 Grade 8 International Mathematics & Science Assessment",
            "multilevel_ilsa",
            ("multilevel", "school_ids_observed", "plausible_values", "survey_weights_jrr", "multi_country"),
            "47 Grade 8 country SPSS files with 5 plausible values, jackknife replicate weights, and school IDs.",
        ),
        "PISA_2022": (
            "OECD PISA 2022 International Student Assessment",
            "multilevel_ilsa",
            ("multilevel", "school_ids_observed", "plausible_values", "survey_weights_brr", "multi_country"),
            "International 15-year-old assessment with 10 plausible values, BRR weights, and school context.",
        ),
        "Project_STAR": (
            "Tennessee Project STAR Class-Size Randomized Controlled Trial",
            "cluster_rct",
            ("multilevel", "rct", "longitudinal", "school_ids_observed"),
            "Classic K-3 class-size randomized experiment with attrition and compliance.",
        ),
        "ECLS_K_1998_99": (
            "NCES Early Childhood Longitudinal Study (ECLS-K:1998-99)",
            "multilevel_longitudinal",
            ("multilevel", "longitudinal", "survey_weights"),
            "Multi-wave K-8 longitudinal educational cohort.",
        ),
        "Leiden_COVID19_EMA": (
            "Leiden COVID-19 Ecological Momentary Assessment (Intensive Longitudinal)",
            "intensive_longitudinal",
            ("longitudinal", "time_series", "ema", "multilevel"),
            "Repeated-measures intensive longitudinal EMA panel.",
        ),
        "ICCS_2016": (
            "IEA International Civic and Citizenship Education Study (ICCS 2016)",
            "multilevel_ilsa",
            ("multilevel", "plausible_values", "survey_weights_jrr", "multi_country"),
            "Large-scale civic assessment with plausible values and school clustering.",
        ),
        "ESS_Round_6_2012": (
            "European Social Survey Round 6 (2012)",
            "cross_national_survey",
            ("multi_country", "survey_weights", "psychometrics"),
            "Cross-national measurement invariance and well-being survey.",
        ),
    }

    if raw_dir.is_dir():
        existing_lower = {k.lower().replace("-", "_") for k in entries}
        for child in sorted(raw_dir.iterdir()):
            name = child.name
            if name.startswith(".") or name.endswith((".json", ".md")):
                continue
            if any(tok in name.lower() for tok in _FORBIDDEN_PATH_TOKENS):
                continue
            # Skip already registered via YAML (case-insensitive exact or hsls prefix)
            norm = name.lower().replace("-", "_")
            if norm in existing_lower or (norm.startswith("hsls_") and "hsls09_public" in existing_lower):
                continue
            if name in known_raw_hints:
                fn, st, caps, nt = known_raw_hints[name]
                entries[name] = LocalDatasetEntry(
                    dataset_id=name,
                    full_name=fn,
                    local_path=str(child.relative_to(root)),
                    structure=st,
                    capabilities=caps,
                    notes=nt,
                )
            elif child.is_dir():
                entries[name] = LocalDatasetEntry(
                    dataset_id=name,
                    full_name=name,
                    local_path=str(child.relative_to(root)),
                    structure="unregistered_local",
                    capabilities=("local_raw_files",),
                    notes="Unregistered raw dataset directory present locally.",
                )

    return sorted(entries.values(), key=lambda e: e.dataset_id.lower())


def validate_venue_dataset_compatibility(
    venue: str | None,
    dataset_id: str,
    repo_root: str | Path,
) -> tuple[bool, str]:
    """Verify whether `dataset_id` satisfies `venue`'s domain scope in `venue_norms_v10.yaml`."""
    if not venue or not dataset_id:
        return True, "ok"
    from src.research.venue_parity import (
        _DATASET_INTRINSIC_DOMAINS,
        _normalize_venue_key,
        load_venue_norms_v10,
    )

    root = Path(repo_root)
    vkey = _normalize_venue_key(venue)
    norms_p = root / "data_registry" / "venue_norms_v10.yaml"
    if not norms_p.is_file():
        return True, "ok"
    vnorms = (load_venue_norms_v10(norms_p).get("venues") or {}).get(vkey) or {}
    allowed_doms = {str(x).lower() for x in ((vnorms.get("rigor_contract") or {}).get("allowed_domains") or [])}
    if not allowed_doms:
        return True, "ok"

    # Load dataset YAML domains / disallowed_venues if registered
    ds_doms: set[str] = set()
    disallowed_vens: set[str] = set()
    reg_dir = root / "data_registry" / "datasets"
    for cand in (reg_dir / f"{dataset_id}.yaml", reg_dir / f"{dataset_id.lower()}.yaml"):
        if cand.is_file():
            try:
                y = yaml.safe_load(cand.read_text(encoding="utf-8")) or {}
            except (OSError, yaml.YAMLError):
                continue
            ds_doms = {str(x).lower() for x in (y.get("allowed_domains") or [])}
            disallowed_vens = {str(x).upper() for x in (y.get("disallowed_venues") or [])}
            break
    if not ds_doms:
        ds_doms = set(_DATASET_INTRINSIC_DOMAINS.get(dataset_id, set()))
    if vkey in disallowed_vens:
        return False, f"Dataset `{dataset_id}` is explicitly disallowed for venue `{vkey}`."
    if ds_doms and ds_doms.isdisjoint(allowed_doms):
        return (
            False,
            f"Dataset `{dataset_id}` domains {sorted(ds_doms)} do not overlap `{vkey}` allowed domains {sorted(allowed_doms)}.",
        )
    return True, "ok"


def filter_datasets_for_venue(
    datasets: Sequence[LocalDatasetEntry],
    venue: str | None,
    repo_root: str | Path,
) -> list[LocalDatasetEntry]:
    """Filter local datasets to those domain-compatible with `venue` (preferring registered Tier-1 contracts)."""
    if not venue:
        return list(datasets)
    compatible = [
        d for d in datasets
        if validate_venue_dataset_compatibility(venue, d.dataset_id, repo_root)[0]
        and d.structure != "unregistered_local"
    ]
    return compatible or list(datasets)


def select_default_dataset_for_venue(
    venue: str | None,
    datasets: Sequence[LocalDatasetEntry],
    repo_root: str | Path,
) -> str:
    """Choose a domain-valid default dataset for `venue` (preventing fallback to `hsls09_public` in biostatistics)."""
    from src.research.venue_parity import _normalize_venue_key

    vkey = _normalize_venue_key(venue) if venue else ""
    preferred_by_venue: dict[str, tuple[str, ...]] = {
        "STATISTICS_IN_MEDICINE": ("nhanes_clinical_survey", "pbc_clinical_trial", "colon_clinical_trial"),
        "BIOMETRICAL_JOURNAL": ("pbc_clinical_trial", "nhanes_clinical_survey", "colon_clinical_trial"),
        "AJE_EPIDEMIOLOGY": ("nhanes_clinical_survey", "pbc_clinical_trial", "colon_clinical_trial"),
        "PSYCHOMETRIKA": ("TIMSS_2023", "PISA_2022", "hsls09_public"),
        "MBR": ("Leiden_COVID19_EMA", "TIMSS_2023", "els_2002"),
        "JEBS": ("Project_STAR", "els_2002", "hsls09_public", "TIMSS_2023"),
        "PSYCHOLOGICAL_METHODS": ("Leiden_COVID19_EMA", "hsls09_public", "els_2002"),
        "BRM": ("els_2002", "Leiden_COVID19_EMA", "Project_STAR"),
        "SMR_SOCIOLOGY": ("ESS_Round_6_2012", "did_els_hsls_panel", "els_2002"),
        "AERA_OPEN": ("hsls09_public", "els_2002", "Project_STAR"),
    }
    valid = filter_datasets_for_venue(datasets, vkey or None, repo_root)
    valid_ids = {d.dataset_id for d in valid}
    for pref in preferred_by_venue.get(vkey, ()):
        if pref in valid_ids:
            return pref
    if valid:
        return valid[0].dataset_id
    return "hsls09_public"
