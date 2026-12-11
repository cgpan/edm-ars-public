"""Offline tests for Phase 1e sections 5.2-5.3.

Covers the venue rule, relevance/citation ranking, the released-paper reference
check, the filtered-pool citation-depth top-up and the citation-fidelity judge.
All network paths are stubbed: the judge is injected and the seeds come from a
small fixture registry.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest

from src import citations
from src.citation_fidelity import (
    PARTLY_SUPPORTED,
    SUPPORTED,
    UNSUPPORTED,
    CitationJudge,
    build_judge_prompt,
    citation_fidelity_findings,
    collect_citing_sentences,
    drop_citation_key,
    load_abstract_index,
    parse_judge_response,
    run_citation_fidelity,
)
from src.literature_quality import (
    PHASE1E_VENUE_RULE,
    assess_reference_venues,
    detect_non_english_title,
    expand_literature_for_depth_within_filtered_pool,
    filtered_literature_pool,
    parse_bibliography_entries,
    rank_by_relevance_and_citations,
    reference_age_profile,
    released_reference_audit,
)
from src.literature_seeds import load_seeds

FIXTURES = Path(__file__).parent / "fixtures" / "literature"
REGISTRY_PATH = FIXTURES / "fixture_registry.yaml"
RUN_CF = FIXTURES / "run_cf"
RUN_RELEASED = FIXTURES / "run_released"


def _fixture_payload() -> dict:
    return load_seeds(REGISTRY_PATH)


class TestRanking:
    def test_ranks_by_relevance_then_citations_never_by_date(self) -> None:
        papers = [
            {
                "title": "New relevant paper",
                "relevance": "relevant",
                "relevance_score": 0.5,
                "year": 2025,
                "citationCount": 0,
            },
            {
                "title": "Old relevant paper",
                "relevance": "relevant",
                "relevance_score": 0.5,
                "year": 2000,
                "citationCount": 100,
            },
            {
                "title": "Tangential paper",
                "relevance": "tangential",
                "relevance_score": 0.9,
                "year": 2010,
                "citationCount": 500,
            },
        ]
        ranked = rank_by_relevance_and_citations(papers)
        assert [paper["title"] for paper in ranked] == [
            "Old relevant paper",
            "New relevant paper",
            "Tangential paper",
        ]


class TestVenueRule:
    def _entry(self, **kwargs) -> dict:
        base = {"title": "A paper", "venue": "A Venue"}
        base.update(kwargs)
        return base

    def test_core_venue_passes(self) -> None:
        entries = [
            self._entry(venue_record={"availability": "openalex", "is_core": True, "h_index": 100})
            for _ in range(5)
        ]
        audit = assess_reference_venues(entries)
        assert audit["non_core_share"] == 0.0
        assert not [f for f in audit["findings"] if f["fail_closed"]]

    def test_non_core_share_above_cap_fails(self) -> None:
        entries = [
            self._entry(venue_record={"availability": "openalex", "is_core": False, "h_index": 30})
            for _ in range(2)
        ] + [
            self._entry(venue_record={"availability": "openalex", "is_core": True, "h_index": 100})
            for _ in range(3)
        ]
        audit = assess_reference_venues(entries)
        assert audit["non_core_share"] == pytest.approx(0.4)
        codes = {finding["code"] for finding in audit["findings"]}
        assert "non_core_share_exceeded" in codes
        finding = [f for f in audit["findings"] if f["code"] == "non_core_share_exceeded"][0]
        assert finding["fail_closed"] is True

    def test_h_index_floor_exception_is_recorded(self) -> None:
        entries = [
            self._entry(
                venue_record={"availability": "openalex", "is_core": True, "h_index": 2},
                h_index_floor_exception=True,
                h_index_exception_reason="only source for the method",
            )
        ] + [
            self._entry(venue_record={"availability": "openalex", "is_core": True, "h_index": 100})
            for _ in range(4)
        ]
        audit = assess_reference_venues(entries)
        assert audit["h_index_exceptions"]
        assert audit["h_index_floor_violations"] == []

    def test_h_index_floor_without_exception_fails(self) -> None:
        entries = [
            self._entry(venue_record={"availability": "openalex", "is_core": True, "h_index": 3})
            for _ in range(5)
        ]
        audit = assess_reference_venues(entries)
        codes = {finding["code"] for finding in audit["findings"]}
        assert "venue_h_index_below_floor" in codes

    def test_missing_venue_data_is_reported_not_invented(self) -> None:
        entries = [
            self._entry(venue_record={"availability": "unavailable"}) for _ in range(6)
        ]
        audit = assess_reference_venues(entries)
        assert audit["n_observed"] == 0
        assert audit["non_core_share"] is None
        codes = {finding["code"] for finding in audit["findings"]}
        assert "venue_data_unavailable" in codes
        assert "venue_rule_insufficient_observation" in codes
        assert "non_core_share_exceeded" not in codes

    def test_rule_constants_match_phase1e(self) -> None:
        assert PHASE1E_VENUE_RULE["non_core_share_max"] == 0.2
        assert PHASE1E_VENUE_RULE["h_index_min"] == 5


class TestReferenceProfile:
    def test_age_profile_relative_to_paper_year(self) -> None:
        papers = [{"year": 2010}, {"year": 2020}, {"year": 2025}, {"year": 2026}]
        profile = reference_age_profile(papers, paper_year=2026)
        assert profile["n"] == 4
        assert profile["median_age"] == pytest.approx(3.5)
        assert profile["share_older_than_10y"] == pytest.approx(0.25)
        assert profile["share_last_2y"] == pytest.approx(0.5)

    def test_age_profile_handles_missing_years(self) -> None:
        profile = reference_age_profile([{"year": "n.d."}], paper_year=2026)
        assert profile["n"] == 0
        assert profile["median_age"] is None
        assert profile["share_last_2y"] is None

    def test_bibliography_parser_keeps_balanced_brace_titles(self) -> None:
        bib = """@article{k1,
  author = {Author, A.},
  title = {{Deep} learning and {AI}},
  year = {2020},
  journal = {Journal of Tests},
  doi = {10.1000/k1},
}
"""
        entries = parse_bibliography_entries(bib)
        assert len(entries) == 1
        assert entries[0]["title"] == "{Deep} learning and {AI}"
        assert entries[0]["year"] == "2020"
        assert entries[0]["doi"] == "10.1000/k1"

    def test_non_english_title_detection_flags_indonesian(self) -> None:
        flagged = detect_non_english_title(
            "Self efficacy dalam pemecahan masalah matematis dan hasil belajar siswa"
        )
        assert flagged["non_english"] is True
        assert flagged["language"] == "id"
        english = detect_non_english_title(
            "Measurement invariance of the mathematics self-efficacy scale"
        )
        assert english["non_english"] is False


class TestReleasedReferenceAudit:
    def test_join_finds_offdomain_leak_canon_count_and_non_english(self) -> None:
        audit = released_reference_audit(RUN_RELEASED, seeds_payload=_fixture_payload())
        payload = _fixture_payload()
        # The off-domain join uses the run's OWN decisions.
        dropped = [
            row
            for row in audit["entries"]
            if row["filter_status"] == "dropped_by_run_filter"
        ]
        assert len(dropped) == 1
        assert "Autism" in dropped[0]["title"]
        codes = {finding["code"] for finding in audit["findings"]}
        assert "reference_from_offdomain_filter" in codes
        # The cited seed counts towards the canon (one methods work only).
        assert audit["n_joined_to_seeds"] == 1
        assert audit["canon_counts"] == {"topic_canon": 1, "methods_canon": 1}
        assert "canon_requirement_not_met" in codes
        assert "reference_non_english" in codes
        assert audit["ok"] is False

    def test_entry_outside_filtered_pool_is_advisory_not_silent(self) -> None:
        audit = released_reference_audit(RUN_RELEASED, seeds_payload=_fixture_payload())
        finding = [
            f for f in audit["findings"] if f["code"] == "reference_outside_filtered_pool"
        ][0]
        assert finding["n"] == 2
        assert finding["fail_closed"] is False

    def test_missing_bibliography_reports_empty_without_crashing(self, tmp_path: Path) -> None:
        audit = released_reference_audit(
            tmp_path, seeds_payload=_fixture_payload()
        )
        assert audit["n_bibliography_entries"] == 0
        assert audit["findings"] == []


class TestFilteredPool:
    def _ctx(self) -> SimpleNamespace:
        # In a real run literature_context.papers is already filtered; the
        # dropped title below comes from the filter report only.
        return SimpleNamespace(
            literature_context={"papers": [{"title": "Kept paper one", "year": 2020}]},
            literature_filter={
                "dropped": [{"title": "Autism rating scale psychometrics", "relevance": "off-domain"}]
            },
        )

    def test_pool_excludes_dropped_items(self) -> None:
        pool = filtered_literature_pool(self._ctx())
        assert [paper["title"] for paper in pool] == ["Kept paper one"]

    def test_top_up_passes_only_the_filtered_pool(self, monkeypatch) -> None:
        captured = {}

        def fake_expand(selected, pool, target, *, profile=None, now_year=None, stats=None):
            captured["pool"] = [dict(paper) for paper in pool]
            captured["target"] = target
            return list(selected) + [dict(pool[0])]

        monkeypatch.setattr(citations, "expand_literature_pool", fake_expand)
        stats: dict = {}
        expanded = expand_literature_for_depth_within_filtered_pool(
            self._ctx(), 40, now_year=2026, stats=stats
        )
        assert captured["target"] == 40
        assert [paper["title"] for paper in captured["pool"]] == ["Kept paper one"]
        assert stats["pool_source"] == "filtered_literature_pool"
        assert len(expanded) == 2


class TestCitationFidelityParsing:
    def test_parse_labels(self) -> None:
        assert parse_judge_response('{"label": "supported", "reason": "ok"}') == (
            SUPPORTED,
            "ok",
        )
        assert parse_judge_response(
            '{"label": "partly supported", "reason": "partial"}'
        ) == (PARTLY_SUPPORTED, "partial")
        assert parse_judge_response(
            '{"label": "not_supported", "reason": "no"}'
        ) == (UNSUPPORTED, "no")
        assert parse_judge_response("no json here")[0] is None

    def test_prompt_contains_abstract_and_sentence(self) -> None:
        prompt = build_judge_prompt(
            "The effect is large.",
            {"title": "A study", "authors": ["Smith, A."], "year": 2020, "abstract": "We find a large effect."},
        )
        assert "We find a large effect." in prompt
        assert "The effect is large." in prompt
        assert "partly_supported" in prompt

    def test_collect_citing_sentences_groups_multiple_keys(self) -> None:
        tex = (
            "\\begin{document}\n"
            "A claim with two citations \\citep{a, b} is one sentence.\n"
            "Another sentence has one \\citep{c}.\n"
            "\\end{document}\n"
        )
        sentences = collect_citing_sentences(tex)
        assert len(sentences) == 2
        assert sentences[0]["keys"] == ["a", "b"]
        assert sentences[1]["keys"] == ["c"]

    def test_drop_citation_key_is_scoped_to_the_sentence(self) -> None:
        tex = (
            "First sentence \\citep{key} stays later.\n"
            "Second sentence \\citep{key} is dropped.\n"
        )
        first = tex.index("First sentence")
        second = tex.index("Second sentence")
        start, end = second, len(tex)
        updated, removed = drop_citation_key(tex, start, end, "key")
        assert removed == 1
        assert "First sentence \\citep{key}" in updated
        assert "Second sentence  is dropped." in updated


class TestCitationFidelityRun:
    def _copy_run(self, tmp_path: Path) -> Path:
        run = tmp_path / "run_cf"
        shutil.copytree(RUN_CF, run)
        return run

    def test_unsupported_citation_is_dropped_and_recorded(self, tmp_path: Path) -> None:
        run = self._copy_run(tmp_path)

        def judge(prompt: str) -> str:
            if "A study of things" in prompt:
                return json.dumps({"label": "unsupported", "reason": "abstract does not support the claim"})
            return json.dumps({"label": "supported", "reason": "abstract supports it"})

        report = run_citation_fidelity(run, None, None, judge)
        assert report["status"] == "ran"
        assert report["summary"]["supported"] >= 1
        assert report["summary"]["unsupported"] >= 1
        assert report["pass"] is True
        assert "smith2020" in report["dropped_keys"]
        tex = (run / "paper.tex").read_text(encoding="utf-8")
        assert "smith2020" not in tex
        assert "jones2021" in tex
        assert (run / "citation_fidelity.json").exists()
        report_on_disk = json.loads((run / "citation_fidelity.json").read_text())
        assert report_on_disk["schema"] == "citation_fidelity_v1"

    def test_missing_abstract_is_not_judged(self, tmp_path: Path) -> None:
        run = self._copy_run(tmp_path)
        report = run_citation_fidelity(
            run,
            None,
            None,
            lambda prompt: json.dumps({"label": "supported", "reason": "x"}),
        )
        not_judged = [j for j in report["judgments"] if j["label"] == "not_judged"]
        assert len(not_judged) == 1
        assert "no abstract" in not_judged[0]["reason"]
        assert report["n_abstract_missing"] == 1

    def test_no_judge_records_unavailable_and_changes_nothing(self, tmp_path: Path) -> None:
        run = self._copy_run(tmp_path)
        before = (run / "paper.tex").read_text(encoding="utf-8")
        report = run_citation_fidelity(run, None, None, None)
        assert report["status"] == "judge_unavailable"
        assert report["pass"] is False
        assert (run / "paper.tex").read_text(encoding="utf-8") == before
        assert (run / "citation_fidelity.json").exists()

    def test_findings_report_unavailable_and_remaining(self, tmp_path: Path) -> None:
        run = self._copy_run(tmp_path)
        run_citation_fidelity(run, None, None, None)
        findings = citation_fidelity_findings(run)
        assert [finding["code"] for finding in findings] == [
            "citation_fidelity_judge_unavailable"
        ]
        (run / "citation_fidelity.json").write_text(
            json.dumps({"status": "ran", "unsupported_remaining": 2, "summary": {"partly_supported": 1}})
        )
        codes = {finding["code"] for finding in citation_fidelity_findings(run)}
        assert codes == {"citation_unsupported_remaining", "citation_partly_supported"}

    def test_abstract_index_reads_run_artifacts(self) -> None:
        index = load_abstract_index(RUN_CF)
        assert "smith2020" in index
        assert index["smith2020"]["abstract"].startswith("We estimate")

    def test_injected_judge_descriptor_is_recorded(self, tmp_path: Path) -> None:
        run = self._copy_run(tmp_path)
        judge = CitationJudge(
            lambda prompt: json.dumps({"label": "supported", "reason": "x"}),
            provider="fake",
            model="fake-model",
        )
        report = run_citation_fidelity(run, None, None, judge)
        assert report["judge"] == {
            "mode": "injected",
            "provider": "fake",
            "model": "fake-model",
        }



def test_the_judge_definitions_are_the_owner_approved_round_three_ones() -> None:
    """Round three (2026-11-07, review): only the three definitions changed."""
    from src import literature_relevance

    prompt = literature_relevance._JUDGE_SYSTEM
    assert "studies the same construct-outcome relationship" in prompt
    assert "in any population, country" in prompt
    assert "A different sample alone never makes a paper tangential" in prompt
    assert "adjacent context (a related construct or outcome)" in prompt
    assert "the same phenomenon in another population is relevant or" in prompt
    assert "tangential, never" in prompt
    assert "off-domain.\n\nKnown keyword collisions" in prompt
    assert "off-domain" in prompt
    # The owner kept these unchanged: the collision rules, the JSON shape and the
    # one-decision-per-candidate instruction.
    assert "Known keyword collisions to reject as off-domain" in prompt
    assert "neural-network regularisation" in prompt
    assert '"decisions": [{"index": 0' in prompt
    assert "Emit exactly one decision per candidate." in prompt
    built = literature_relevance.build_judge_prompt(
        [{"title": "A paper", "abstract": "text"}],
        "the question",
        ["math self-efficacy"],
    )
    assert "the question" in built
    assert "Definitions:" in built
