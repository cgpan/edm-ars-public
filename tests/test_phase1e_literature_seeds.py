"""Offline tests for Phase 1e section 5.1: literature seeds per topic/method.

Every test here is hermetic: the Crossref/OpenAlex client receives a fake
transport built from recorded JSON fixtures in tests/fixtures/literature/.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from src.literature_seeds import (
    BOOK_TYPES,
    DEFAULT_MAX_SEEDS,
    LiteratureAPI,
    canon_counts,
    canon_requirement_met,
    canon_tags_by_id,
    classify_spec,
    iter_canon_works,
    load_seeds,
    select_seeds,
    title_match_quality,
    title_similarity,
    verify_registry,
    verify_seed_work,
    writer_requirement_text,
)

FIXTURES = Path(__file__).parent / "fixtures" / "literature"
REGISTRY_PATH = FIXTURES / "fixture_registry.yaml"


def _fixture(name: str) -> dict:
    return json.loads((FIXTURES / name).read_text(encoding="utf-8"))


def make_transport(
    *,
    crossref: dict[str, dict] | None = None,
    openalex_work: dict[str, dict] | None = None,
    openalex_source: dict[str, dict] | None = None,
    status: int = 200,
):
    """Fake Crossref/OpenAlex transport backed by recorded fixtures."""
    crossref = crossref or {}
    openalex_work = openalex_work or {}
    openalex_source = openalex_source or {}

    def transport(url: str, params: dict) -> tuple[int, str]:
        if "api.crossref.org/works" in url:
            query = str((params or {}).get("query.bibliographic") or "")
            for needle, fixture in crossref.items():
                if needle.lower() in query.lower():
                    return 200, json.dumps(fixture)
            return 200, json.dumps({"message": {"items": []}})
        if "api.openalex.org/works/doi:" in url:
            for needle, fixture in openalex_work.items():
                if needle.lower() in url.lower():
                    return 200, json.dumps(fixture)
            return 404, "{}"
        if "api.openalex.org/sources/" in url:
            for needle, fixture in openalex_source.items():
                if needle.lower() in url.lower():
                    return 200, json.dumps(fixture)
            return 404, "{}"
        if "api.openalex.org/works" in url:
            return 200, json.dumps({"meta": {"count": 0}, "results": []})
        return status, "{}"

    return transport


def make_api(tmp_path: Path, **kwargs) -> LiteratureAPI:
    return LiteratureAPI(
        transport=kwargs.pop("transport", make_transport()),
        cache_dir=tmp_path / "cache",
        sleep=lambda _seconds: None,
        clock=lambda: 0.0,
        **kwargs,
    )


MEREDITH_WORK = {
    "id": "meredith1993",
    "canon_role": "methods",
    "year": 1993,
    "title": "Measurement invariance, factor analysis and factorial invariance",
    "author_families": ["Meredith"],
    "kind": "article",
}


class TestFixtureRegistry:
    def test_registry_loads_and_schema_is_v2(self) -> None:
        payload = load_seeds(REGISTRY_PATH)
        assert payload["schema"] == "literature_seeds_v2"
        topics = {topic["id"] for topic in payload["topics"]}
        assert {"measurement_invariance_irt", "self_efficacy_educational_choice"} <= topics

    def test_wrong_schema_is_rejected(self, tmp_path: Path) -> None:
        path = tmp_path / "old.yaml"
        path.write_text("schema: literature_seeds_v1\ndatasets: {}\n", encoding="utf-8")
        with pytest.raises(ValueError):
            load_seeds(path)

    def test_fixture_registry_has_verified_and_pending_works(self) -> None:
        payload = load_seeds(REGISTRY_PATH)
        statuses = {
            work["verification"]["status"]
            for _topic, work in iter_canon_works(payload)
        }
        assert "verified" in statuses
        assert "pending" in statuses


class TestSelection:
    def test_psychometric_spec_selects_methods_canon_first(self) -> None:
        payload = load_seeds(REGISTRY_PATH)
        spec = {
            "task_type": "psychometrics",
            "research_question": "Is the self-efficacy scale measurement invariant?",
        }
        seeds = select_seeds(spec, payload=payload)
        assert seeds, "expected seed records"
        methods = [seed for seed in seeds if seed["canon"]["methods"]]
        assert len(methods) >= 3
        assert seeds[0]["canon"]["methods"] is True
        # Methods are ordered by citation count, then year (never by date asc).
        assert seeds[0]["id"] == "rosseel2012"
        unverified = [seed for seed in seeds if seed["verification"]["status"] != "verified"]
        assert unverified == []

    def test_canon_counts_meet_section_8_requirement(self) -> None:
        payload = load_seeds(REGISTRY_PATH)
        spec = {"task_type": "psychometrics", "research_question": "invariance"}
        seeds = select_seeds(spec, payload=payload)
        counts = canon_counts(seeds)
        assert counts["topic_canon"] >= 5
        assert counts["methods_canon"] >= 3
        assert canon_requirement_met(seeds)["met"] is True

    def test_dropout_spec_uses_dropout_canon(self) -> None:
        payload = load_seeds(REGISTRY_PATH)
        spec = {
            "task_type": "prediction",
            "research_question": "Do non-cognitive factors improve dropout prediction?",
        }
        assert classify_spec(spec) == "dropout_prediction"
        seeds = select_seeds(spec, payload=payload)
        assert {seed["id"] for seed in seeds} == {
            "bowers2013",
            "delong1988",
            "finn1989",
            "rumberger2011",
            "small_venue_method",
            "van_calster2019",
        }
        counts = canon_counts(seeds)
        assert counts["methods_canon"] == 4

    def test_max_seeds_never_cuts_below_methods_minimum(self) -> None:
        payload = load_seeds(REGISTRY_PATH)
        spec = {"task_type": "psychometrics", "research_question": "invariance"}
        seeds = select_seeds(spec, payload=payload, max_seeds=2)
        assert len(seeds) >= 3
        assert sum(1 for seed in seeds if seed["canon"]["methods"]) >= 3

    def test_public_seed_works_for_spec_returns_v2_canon(self) -> None:
        from src.literature_quality import seed_works_for_spec

        payload = load_seeds(REGISTRY_PATH)
        spec = {"task_type": "psychometrics", "research_question": "invariance"}
        works = seed_works_for_spec(spec, payload=payload)
        assert works, "seed_works_for_spec returned no seeds for a v2 registry"
        assert canon_counts(works)["topic_canon"] >= 5
        assert canon_counts(works)["methods_canon"] >= 3

    def test_duplicate_ids_count_once(self) -> None:
        counts = canon_counts(
            [
                {"seed_id": "a", "seed_canon": {"topic": True, "methods": True}},
                {"seed_id": "a", "seed_canon": {"topic": True, "methods": True}},
                {"seed_id": "b", "seed_canon": {"topic": True, "methods": False}},
            ]
        )
        assert counts == {"topic_canon": 2, "methods_canon": 1}

    def test_writer_requirement_text_names_the_requirement_and_keys(self) -> None:
        payload = load_seeds(REGISTRY_PATH)
        spec = {"task_type": "psychometrics", "research_question": "invariance"}
        seeds = select_seeds(spec, payload=payload)
        text = writer_requirement_text(seeds, spec)
        assert "at least 5 distinct topic-canon works" in text
        assert "at least 3 of those must be methods-canon works" in text
        assert "seed_meredith1993" in text
        assert "Spec family: psychometric_measurement" in text

    def test_canon_tags_by_id_matches_selection(self) -> None:
        payload = load_seeds(REGISTRY_PATH)
        spec = {"task_type": "psychometrics", "research_question": "invariance"}
        tags = canon_tags_by_id(payload, spec)
        assert tags["meredith1993"]["methods"] is True
        assert tags["bandura1997"]["topic"] is True
        assert tags["bandura1997"]["methods"] is False


class TestApiClient:
    def test_verify_seed_work_offline_with_fixtures(self, tmp_path: Path) -> None:
        transport = make_transport(
            crossref={"measurement invariance": _fixture("meredith_crossref_search.json")},
            openalex_work={"10.1007/bf02294825": _fixture("meredith_openalex_work.json")},
            openalex_source={"S186480540": _fixture("psychometrika_source.json")},
        )
        api = make_api(tmp_path, transport=transport)
        record = verify_seed_work(MEREDITH_WORK, api)
        assert record["verification"]["status"] == "verified"
        assert record["doi"] == "10.1007/BF02294825"
        assert record["title"].startswith("Measurement Invariance")
        assert record["venue"] == "Psychometrika"
        assert record["language"] == "en"
        assert "measurement invariance" in record["abstract"].lower()
        venue = record["venue_record"]
        assert venue["availability"] == "openalex"
        assert venue["is_core"] is True
        assert venue["h_index"] == 223
        assert venue["is_in_doaj"] is False
        assert record["verification"]["sources"] == ["crossref_search", "openalex_doi"]

    def test_book_seed_rejects_a_journal_review_with_the_same_title(self, tmp_path: Path) -> None:
        work = {
            "id": "bandura1997",
            "canon_role": "topic",
            "year": 1997,
            "title": "Self-efficacy - the exercise of control",
            "author_families": ["Bandura"],
            "kind": "book",
        }
        transport = make_transport(
            crossref={"self-efficacy": _fixture("bandura_crossref_search.json")},
        )
        record = verify_seed_work(work, make_api(tmp_path, transport=transport))
        assert record["verification"]["status"] == "unverified"

    def test_verified_metadata_comes_from_the_api_not_the_hint(self, tmp_path: Path) -> None:
        work = {
            "id": "hint",
            "year": 1993,
            "title": "Measurement invariance, factor analysis and factorial invariance",
            "author_families": ["Meredith"],
            "kind": "article",
        }
        transport = make_transport(
            crossref={"measurement invariance": _fixture("meredith_crossref_search.json")},
            openalex_work={"10.1007/bf02294825": _fixture("meredith_openalex_work.json")},
        )
        record = verify_seed_work(work, make_api(tmp_path, transport=transport))
        assert record["id"] == "hint"
        assert record["authors"] == ["Meredith, William"]
        assert record["venue"] == "Psychometrika"

    def test_cache_avoids_second_network_call(self, tmp_path: Path) -> None:
        transport = make_transport(
            crossref={"measurement invariance": _fixture("meredith_crossref_search.json")},
            openalex_work={"10.1007/bf02294825": _fixture("meredith_openalex_work.json")},
            openalex_source={"S186480540": _fixture("psychometrika_source.json")},
        )
        first = make_api(tmp_path, transport=transport)
        verify_seed_work(MEREDITH_WORK, first)
        assert first.stats.requests > 0
        second = make_api(tmp_path, transport=transport)
        verify_seed_work(MEREDITH_WORK, second)
        assert second.stats.requests == 0
        assert second.stats.cache_hits == first.stats.requests

    def test_transport_retries_on_429_then_succeeds(self, tmp_path: Path) -> None:
        calls = {"n": 0}

        def flaky(url: str, params: dict) -> tuple[int, str]:
            calls["n"] += 1
            if calls["n"] == 1:
                return 429, "rate limited"
            return 200, json.dumps({"ok": True})

        api = LiteratureAPI(
            transport=flaky,
            cache_dir=tmp_path / "cache",
            retries=2,
            sleep=lambda _seconds: None,
            clock=lambda: 0.0,
        )
        assert api.get_json("https://api.crossref.org/works") == {"ok": True}
        assert api.stats.requests == 2
        assert api.stats.failures == 1

    def test_request_budget_is_enforced(self, tmp_path: Path) -> None:
        api = LiteratureAPI(
            transport=lambda url, params: (200, "{}"),
            cache_dir=tmp_path / "cache",
            max_requests=1,
            sleep=lambda _seconds: None,
            clock=lambda: 0.0,
        )
        assert api.get_json("https://api.crossref.org/works", {"q": "1"}) == {}
        assert api.get_json("https://api.crossref.org/works", {"q": "2"}) is None
        assert api.stats.budget_exhausted is True

    def test_title_match_quality_handles_book_main_titles(self) -> None:
        quality = title_match_quality(
            "Dropping out - why students drop out of high school and what can be done about it",
            "Dropping Out",
        )
        assert quality["containment"] == 1.0
        assert quality["jaccard"] < 0.5
        assert title_similarity("The same title", "The same title") == 1.0


class TestVerificationRegistry:
    def test_verify_registry_drops_unverifiable_work_and_records_it(
        self, tmp_path: Path
    ) -> None:
        payload = {
            "schema": "literature_seeds_v2",
            "topics": [
                {
                    "id": "measurement_invariance_irt",
                    "role": "methods",
                    "works": [
                        {**MEREDITH_WORK, "verification": {"status": "pending"}},
                        {
                            "id": "phantom",
                            "year": 1993,
                            "title": "A work that does not exist",
                            "author_families": ["Nobody"],
                            "canon_role": "methods",
                            "kind": "article",
                            "verification": {"status": "pending"},
                        },
                    ],
                }
            ],
        }
        transport = make_transport(
            crossref={"measurement invariance": _fixture("meredith_crossref_search.json")},
            openalex_work={"10.1007/bf02294825": _fixture("meredith_openalex_work.json")},
        )
        payload, results = verify_registry(
            payload, api=make_api(tmp_path, transport=transport)
        )
        ids = [work["id"] for work in payload["topics"][0]["works"]]
        assert ids == ["meredith1993"]
        assert payload["dropped_seeds"][0]["id"] == "phantom"
        assert payload["dropped_seeds"][0]["reason"].startswith("unverifiable")
        assert {entry["id"]: entry["status"] for entry in results} == {
            "meredith1993": "verified",
            "phantom": "unverified",
        }

    def test_verify_registry_keeps_cached_verified_work_without_network(
        self, tmp_path: Path
    ) -> None:
        payload = {
            "schema": "literature_seeds_v2",
            "topics": [
                {
                    "id": "measurement_invariance_irt",
                    "role": "methods",
                    "works": [
                        {
                            **MEREDITH_WORK,
                            "verification": {
                                "status": "verified",
                                "sources": ["crossref_search"],
                            },
                        }
                    ],
                }
            ],
        }
        api = make_api(tmp_path, transport=lambda url, params: (500, "boom"))
        payload, results = verify_registry(payload, api=api)
        assert api.stats.requests == 0
        assert results[0]["cached"] is True
        assert payload["topics"][0]["works"][0]["verification"]["status"] == "verified"
