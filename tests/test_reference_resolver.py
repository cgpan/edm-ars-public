"""Every reference resolves somewhere, or the report says it did not.

A fabricated reference with a plausible author list passes the existing
key/entry reconciliation. These tests pin the three states and, above all,
that a broken network is never reported as a verified bibliography.
"""
from __future__ import annotations

import json

from src.reference_resolver import (
    MATCH_THRESHOLD,
    NOT_FOUND,
    RESOLVED,
    UNRESOLVED,
    UNRESOLVED_TRANSIENT,
    Reference,
    parse_bibtex,
    resolve_reference,
    title_similarity,
    verify_references,
)

TITLE = "Predicting Student Achievement with Machine Learning"


def _ref(title: str = TITLE) -> Reference:
    return Reference(key="k1", title=title)


def _transport(responses: dict[str, tuple[str, int]]):
    """A transport that answers by URL substring."""
    calls: list[tuple[str, dict]] = []

    def _get(url: str, params: dict) -> tuple[str, int]:
        calls.append((url, params))
        for needle, response in responses.items():
            if needle in url:
                return response
        return "", 500

    _get.calls = calls  # type: ignore[attr-defined]
    return _get


def _crossref_body(titles: list[str]) -> str:
    return json.dumps(
        {"message": {"items": [{"title": [t], "DOI": "10.1/x"} for t in titles]}}
    )


def _empty_sources() -> dict[str, tuple[str, int]]:
    """Authoritative "no record" answers from every source but Crossref."""
    return {
        "openalex": (json.dumps({"results": []}), 200),
        "arxiv": ("<feed></feed>", 200),
        "semanticscholar": (json.dumps({"data": []}), 200),
    }


class TestSimilarity:
    def test_identical_titles(self) -> None:
        assert title_similarity(TITLE, TITLE) == 1.0

    def test_unrelated_titles(self) -> None:
        assert title_similarity(TITLE, "A History of Byzantium") < 0.2

    def test_empty_title_is_zero(self) -> None:
        assert title_similarity("", TITLE) == 0.0

    def test_the_threshold_is_the_shared_one(self) -> None:
        assert MATCH_THRESHOLD == 0.80


class TestResolved:
    def test_crossref_match(self) -> None:
        transport = _transport({"crossref": (_crossref_body([TITLE]), 200)})
        resolution = resolve_reference(_ref(), transport)
        assert resolution.status == RESOLVED
        assert resolution.source == "crossref"
        assert resolution.matched_id == "10.1/x"
        assert resolution.verified is True

    def test_it_stops_at_the_first_match(self) -> None:
        transport = _transport({"crossref": (_crossref_body([TITLE]), 200)})
        resolve_reference(_ref(), transport)
        assert len(transport.calls) == 1  # type: ignore[attr-defined]

    def test_arxiv_match_when_crossref_misses(self) -> None:
        atom = (
            '<feed xmlns="http://www.w3.org/2005/Atom">'
            "<title>feed</title>"
            f"<entry><id>http://arxiv.org/abs/2401.1</id><title>{TITLE}</title></entry>"
            "</feed>"
        )
        transport = _transport(
            {"crossref": (_crossref_body(["Something Else Entirely"]), 200),
             "arxiv": (atom, 200)}
        )
        resolution = resolve_reference(_ref(), transport)
        assert resolution.status == RESOLVED
        assert resolution.source == "arxiv"

    def test_semantic_scholar_last(self) -> None:
        body = json.dumps({"data": [{"title": TITLE, "paperId": "abc"}]})
        transport = _transport(
            {"crossref": (_crossref_body([]), 200),
             "arxiv": ("<feed></feed>", 200),
             "semanticscholar": (body, 200)}
        )
        resolution = resolve_reference(_ref(), transport)
        assert resolution.status == RESOLVED
        assert resolution.source == "semantic_scholar"


class TestNotFound:
    def test_nobody_has_it(self) -> None:
        transport = _transport(
            {"crossref": (_crossref_body([]), 200), **_empty_sources()}
        )
        resolution = resolve_reference(_ref("On the Imaginary Properties of Nothing"), transport)
        assert resolution.status == NOT_FOUND
        assert resolution.verified is False

    def test_a_near_miss_is_not_a_match(self) -> None:
        transport = _transport(
            {"crossref": (_crossref_body(["Predicting Student Dropout with Logistic Regression"]), 200),
             **_empty_sources()}
        )
        assert resolve_reference(_ref(), transport).status == NOT_FOUND

    def test_a_reference_without_a_title_cannot_be_resolved(self) -> None:
        transport = _transport({})
        resolution = resolve_reference(_ref(""), transport)
        assert resolution.status == NOT_FOUND
        assert transport.calls == []  # type: ignore[attr-defined]


class TestUnresolved:
    def test_every_source_failing_is_not_not_found(self) -> None:
        transport = _transport({})  # everything 500s
        resolution = resolve_reference(_ref(), transport)
        # A rate-limited/broken source is unresolved, never not_found.
        assert resolution.status == UNRESOLVED_TRANSIENT
        assert resolution.verified is False

    def test_a_busy_source_cannot_produce_a_not_found_verdict(self) -> None:
        # The Phase 1c failure, pinned: Crossref was rate-limited (429) while
        # another source answered "no record". The old aggregation called that
        # not_found, and the post-hoc cleanup deleted four REAL references.
        transport = _transport(
            {"crossref": ("", 429),
             "arxiv": ("<feed></feed>", 200),
             "semanticscholar": (json.dumps({"data": []}), 200),
             "openalex": (json.dumps({"results": []}), 200)}
        )
        resolution = resolve_reference(_ref("Nothing Like This Exists"), transport)
        assert resolution.status == UNRESOLVED_TRANSIENT
        assert resolution.status != NOT_FOUND
        assert resolution.verified is False

    def test_an_adapter_that_raises_does_not_crash_the_run(self) -> None:
        def boom(url: str, params: dict) -> tuple[str, int]:
            raise RuntimeError("socket closed")

        resolution = resolve_reference(_ref(), boom)
        assert resolution.status == UNRESOLVED_TRANSIENT
        assert all("error" in a for a in resolution.attempts)

    def test_unparsable_json_is_unresolved(self) -> None:
        # A 200 with an HTML body is a proxy page, not a bibliography answer.
        # The other sources answer but reject the query (403), so this is a
        # plain unresolved -- ambiguous, and neither transient nor not_found.
        transport = _transport(
            {"crossref": ("<html>not json</html>", 200),
             "openalex": ("", 403),
             "arxiv": ("", 403),
             "semanticscholar": ("", 403)}
        )
        assert resolve_reference(_ref(), transport).status == UNRESOLVED


class TestSummary:
    def test_counts_keep_the_three_states_apart(self) -> None:
        refs = [
            Reference(key="a", title=TITLE),
            Reference(key="b", title="Nothing Like This Exists At All"),
        ]
        transport = _transport(
            {"crossref": (_crossref_body([TITLE]), 200), **_empty_sources()}
        )
        summary = verify_references(refs, transport)
        assert summary["n"] == 2
        assert summary["counts"][RESOLVED] == 1
        assert summary["counts"][NOT_FOUND] == 1
        assert summary["counts"][UNRESOLVED_TRANSIENT] == 0
        assert summary["all_verified"] is False

    def test_an_empty_bibliography_is_not_verified(self) -> None:
        summary = verify_references([], _transport({}))
        assert summary["all_verified"] is False

    def test_the_summary_serialises(self) -> None:
        transport = _transport({"crossref": (_crossref_body([TITLE]), 200)})
        summary = verify_references([_ref()], transport)
        json.dumps(summary)


class TestBibtexParsing:
    def test_a_normal_entry(self) -> None:
        (ref,) = parse_bibtex(
            "@article{k1, title={A Study of X}, author={Doe, J. and Roe, R.}, year={2020}}"
        )
        assert ref.key == "k1"
        assert ref.title == "A Study of X"
        assert ref.authors == ("Doe, J.", "Roe, R.")
        assert ref.year == 2020

    def test_quoted_fields(self) -> None:
        (ref,) = parse_bibtex('@inproceedings{k2, title="Quoted Title", year="2019"}')
        assert ref.title == "Quoted Title"
        assert ref.year == 2019

    def test_braces_inside_the_title_are_stripped_for_matching(self) -> None:
        (ref,) = parse_bibtex("@article{k3, title={The {DIF} Problem}, year={2011}}")
        assert ref.title == "The DIF Problem"

    def test_multiple_entries(self) -> None:
        refs = parse_bibtex(
            "@article{a, title={One}}\n@article{b, title={Two}}"
        )
        assert [r.key for r in refs] == ["a", "b"]

    def test_garbage_is_ignored_not_fatal(self) -> None:
        assert parse_bibtex("not a bibtex file at all") == []
