r"""The gap-discovery pipeline: a scan that produces a memo a human must sign.

Brief section 8: start with a trend scan (arXiv stat.ME / stat.ML / stat.AP /
econ.EM, plus OpenAlex or Crossref for Psychological Methods, MBR, JEBS,
Psychometrika, SEM and the Journal of Causal Inference), then run a
claim-level nearest-neighbour search and tabulate what each neighbour leaves
open. Nothing counts as a gap without that memo and the owner's sign-off.

This module is the mechanic half:

    plan     the queries to run, derived from a topic (deterministic)
    collect  records from those queries, via an INJECTED transport (offline)
    rank     nearest neighbours by lexical overlap with the candidate claim
    draft    a memo draft with sign-off PENDING and "leaves open" unset

The last step is deliberate: the pipeline can fill citations and titles, but
"leaves open" is a judgement about what a paper did not settle, and a machine
that filled it in would be inventing the evidence the memo exists to require.
The draft therefore refuses to become a memo until a human supplies it.

No network here. The transport is injected, exactly as in
src/reference_resolver.py, so the whole pipeline is testable offline.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Optional

from src.research.gap_discovery import (
    GapMemo,
    NearestNeighbour,
    coverage_replications,
)

#: arXiv categories the brief names for methods work.
ARXIV_CATEGORIES: tuple[str, ...] = ("stat.ME", "stat.ML", "stat.AP", "econ.EM")

#: Journals the brief names, searched through OpenAlex/Crossref because arXiv
#: covers only a small share of them.
METHODS_JOURNALS: tuple[str, ...] = (
    "Psychological Methods",
    "Multivariate Behavioral Research",
    "Journal of Educational and Behavioral Statistics",
    "Psychometrika",
    "Structural Equation Modeling",
    "Journal of Causal Inference",
)

#: Transport contract: (url, params) -> (body_text, status_code).
Transport = Callable[[str, dict[str, Any]], tuple[str, int]]


@dataclass(frozen=True)
class Query:
    source: str
    purpose: str
    url: str
    params: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "purpose": self.purpose,
            "url": self.url,
            "params": dict(self.params),
        }


@dataclass(frozen=True)
class Record:
    """One paper found by the scan."""

    source: str
    title: str
    identifier: str = ""
    year: Optional[int] = None
    abstract: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "title": self.title,
            "identifier": self.identifier,
            "year": self.year,
            "abstract": self.abstract,
        }


def _dedupe_key(record: Record) -> str:
    """Identity of a paper: its identifier when it has one, else its title."""
    if record.identifier:
        return record.identifier.lower().rstrip("/")
    return re.sub(r"[^a-z0-9]+", "", record.title.lower())


@dataclass
class ScanResult:
    queries: list[Query] = field(default_factory=list)
    records: list[Record] = field(default_factory=list)
    failures: list[str] = field(default_factory=list)
    #: Records dropped because the same paper answered several queries. The
    #: first draft returned one row per query, so a paper found by four arXiv
    #: categories appeared four times in the neighbour list.
    n_duplicates: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_queries": len(self.queries),
            "n_records": len(self.records),
            "n_duplicates": self.n_duplicates,
            "failures": list(self.failures),
            "queries": [q.to_dict() for q in self.queries],
        }


# ---------------------------------------------------------------------------
# 1. Plan
# ---------------------------------------------------------------------------


def build_query_plan(
    topic: str,
    *,
    years: tuple[int, int] = (2015, 2030),
    per_query: int = 25,
) -> list[Query]:
    """The queries a trend scan runs for a topic.

    Deterministic: the same topic produces the same plan, so a scan can be
    re-run and compared. One arXiv query per category plus one OpenAlex query
    per methods journal -- named sources, not a web search.
    """
    topic = (topic or "").strip()
    if not topic:
        raise ValueError("a scan needs a topic")
    plan: list[Query] = []
    for category in ARXIV_CATEGORIES:
        plan.append(
            Query(
                source="arxiv",
                purpose="methods trend in " + category,
                url="https://export.arxiv.org/api/query",
                params={
                    "search_query": 'cat:' + category + ' AND all:"' + topic + '"',
                    "max_results": per_query,
                    "sortBy": "submittedDate",
                    "sortOrder": "descending",
                },
            )
        )
    for journal in METHODS_JOURNALS:
        plan.append(
            Query(
                source="openalex",
                purpose="recent work in " + journal,
                url="https://api.openalex.org/works",
                params={
                    "filter": (
                        "primary_location.source.display_name.search:" + journal
                        + ",from_publication_date:" + str(years[0]) + "-01-01"
                    ),
                    "search": topic,
                    "per-page": per_query,
                },
            )
        )
    return plan


# ---------------------------------------------------------------------------
# 2. Collect
# ---------------------------------------------------------------------------


def _parse_arxiv(body: str) -> list[Record]:
    records: list[Record] = []
    for entry in re.findall(r"<entry>(.*?)</entry>", body, re.DOTALL):
        title = re.search(r"<title>(.*?)</title>", entry, re.DOTALL)
        if not title:
            continue
        ident = re.search(r"<id>(.*?)</id>", entry, re.DOTALL)
        summary = re.search(r"<summary>(.*?)</summary>", entry, re.DOTALL)
        published = re.search(r"<published>(\d{4})", entry)
        records.append(
            Record(
                source="arxiv",
                title=re.sub(r"\s+", " ", title.group(1)).strip(),
                identifier=(ident.group(1).strip() if ident else ""),
                year=int(published.group(1)) if published else None,
                abstract=(
                    re.sub(r"\s+", " ", summary.group(1)).strip() if summary else ""
                ),
            )
        )
    return records


def _parse_openalex(body: str) -> list[Record]:
    import json

    try:
        payload = json.loads(body)
    except (ValueError, TypeError):
        return []
    records: list[Record] = []
    for work in payload.get("results") or []:
        if not isinstance(work, dict):
            continue
        title = work.get("title") or work.get("display_name") or ""
        if not title:
            continue
        year = work.get("publication_year")
        records.append(
            Record(
                source="openalex",
                title=str(title).strip(),
                identifier=str(work.get("doi") or work.get("id") or ""),
                year=int(year) if isinstance(year, int) else None,
            )
        )
    return records


_PARSERS = {"arxiv": _parse_arxiv, "openalex": _parse_openalex}


def collect(
    plan: Iterable[Query],
    transport: Transport,
    *,
    require_any: bool = True,
) -> ScanResult:
    """Run the plan through the transport and collect records.

    A failed query is recorded in the failures list, never silently skipped: a
    scan that lost half its sources must not look like a scan that found
    little. require_any raises when nothing came back at all -- an empty scan is
    a fact about the network, not about the literature.
    """
    result = ScanResult()
    for query in plan:
        result.queries.append(query)
        try:
            body, status = transport(query.url, query.params)
        except Exception as exc:  # noqa: BLE001 - a source is allowed to fail
            result.failures.append(query.source + ": " + type(exc).__name__ + ": " + str(exc))
            continue
        if status != 200:
            result.failures.append(query.source + ": HTTP " + str(status))
            continue
        parser = _PARSERS.get(query.source)
        if parser is None:
            result.failures.append(query.source + ": no parser")
            continue
        result.records.extend(parser(body))
    seen: dict[str, Record] = {}
    for record in result.records:
        key = _dedupe_key(record)
        if key in seen:
            result.n_duplicates += 1
            continue
        seen[key] = record
    result.records = list(seen.values())

    if require_any and not result.records:
        raise RuntimeError(
            "the scan returned no records from "
            + str(len(result.queries))
            + " queries ("
            + "; ".join(result.failures[:4])
            + "). This is not evidence that the literature is empty."
        )
    return result


# ---------------------------------------------------------------------------
# 3. Rank nearest neighbours
# ---------------------------------------------------------------------------

_STOP = frozenset(
    "a an the of for and in on with to from using by is are we our this that "
    "study paper method methods approach model models data".split()
)


def _terms(text: str) -> set[str]:
    return {
        t
        for t in re.findall(r"[a-z0-9]+", (text or "").lower())
        if t not in _STOP and len(t) > 2
    }


def rank_neighbours(
    claim: str,
    records: Iterable[Record],
    *,
    top_k: int = 8,
) -> list[tuple[float, Record]]:
    """Records most lexically similar to the candidate claim.

    Lexical overlap is a coarse filter and is labelled as one: the output is a
    reading list for a human, not a judgement that those papers make the claim.
    """
    claim_terms = _terms(claim)
    if not claim_terms:
        return []
    scored: list[tuple[float, Record]] = []
    for record in records:
        overlap = claim_terms & _terms(record.title + " " + record.abstract)
        if not overlap:
            continue
        scored.append((len(overlap) / len(claim_terms), record))
    scored.sort(key=lambda pair: (-pair[0], pair[1].title))
    return scored[:top_k]


# ---------------------------------------------------------------------------
# 4. Draft (never approve)
# ---------------------------------------------------------------------------


@dataclass
class MemoDraft:
    """A gap memo with the part only a human can supply left blank."""

    candidate_contribution: str
    gap_type: str
    neighbours: list[tuple[float, Record]]
    scan: ScanResult
    missing: list[str] = field(default_factory=list)

    @property
    def complete(self) -> bool:
        return not self.missing

    def to_dict(self) -> dict[str, Any]:
        return {
            "candidate_contribution": self.candidate_contribution,
            "gap_type": self.gap_type,
            "complete": self.complete,
            "missing": list(self.missing),
            "scan": self.scan.to_dict(),
            "neighbours": [
                dict({"score": round(score, 3)}, **record.to_dict())
                for score, record in self.neighbours
            ],
        }

    def to_memo(self, **human_fields: Any) -> GapMemo:
        """Become a GapMemo, but only once a human supplies the judgement.

        Required: leaves_open (one entry per neighbour, keyed by identifier or
        title), estimand, assumptions, failure_evidence, the two study-outcome
        fields, success_criteria and kill_criteria. Anything missing raises
        rather than defaulting.
        """
        leaves_open = human_fields.get("leaves_open") or {}
        if len(leaves_open) < len(self.neighbours):
            raise ValueError(
                "every nearest neighbour needs what it leaves open; the scan "
                "cannot know that, so to_memo refuses until it is supplied"
            )
        contributions = human_fields.get("contributions") or {}
        neighbours = []
        for _, record in self.neighbours:
            key = record.identifier or record.title
            neighbours.append(
                NearestNeighbour(
                    citation=record.title,
                    contribution=contributions.get(record.title, "(to be summarised)"),
                    leaves_open=leaves_open[key],
                    resolves=record.identifier or None,
                )
            )
        return GapMemo(
            candidate_contribution=self.candidate_contribution,
            gap_type=self.gap_type,
            estimand=human_fields["estimand"],
            assumptions=tuple(human_fields["assumptions"]),
            failure_evidence=human_fields["failure_evidence"],
            nearest_neighbours=tuple(neighbours),
            what_simulation_would_show=human_fields["what_simulation_would_show"],
            what_real_data_would_show=human_fields["what_real_data_would_show"],
            success_criteria=tuple(human_fields["success_criteria"]),
            kill_criteria=tuple(human_fields["kill_criteria"]),
            when_the_new_method_should_not_win=tuple(
                human_fields.get("when_the_new_method_should_not_win", ())
            ),
        )


def draft_memo(
    claim: str,
    gap_type: str,
    scan: ScanResult,
    *,
    top_k: int = 8,
) -> MemoDraft:
    """Assemble the draft a human reviews before anything is called a gap."""
    neighbours = rank_neighbours(claim, scan.records, top_k=top_k)
    missing: list[str] = []
    if not neighbours:
        missing.append(
            "no nearby paper was found; a gap claim with no nearest neighbour "
            "is an assertion, not a memo"
        )
    if scan.failures:
        missing.append(
            str(len(scan.failures)) + " quer(ies) failed; the scan is incomplete"
        )
    return MemoDraft(
        candidate_contribution=claim,
        gap_type=gap_type,
        neighbours=neighbours,
        scan=scan,
        missing=missing,
    )


def replications_for(target_mcse: float, coverage: float = 0.95) -> int:
    """Re-exported so a scan report can state its study size."""
    return coverage_replications(target_mcse, coverage)
