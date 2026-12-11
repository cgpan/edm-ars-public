"""Phase 1d section 5 literature tests: relevance judgment, seeds, venue quality, age.

Every test is offline. The default model/OpenAlex paths are disabled inside
pytest by src.literature_relevance.network_defaults_enabled; where a test
needs a model or an HTTP source it injects a deterministic fake.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from src.literature_quality import (
    DEFAULT_RELEVANCE_THRESHOLD,
    F27_VENUES,
    OPENALEX_VENUE_RULE,
    assess_reference_age,
    filter_and_annotate,
    load_literature_seeds,
    reference_age_distribution,
    reference_recency_flag,
    score_venue,
    score_venues,
    seed_works_for_spec,
    verify_seed_work,
    bottom_tier_venues,
)
from src.literature_relevance import (
    DEFAULT_TANGENTIAL_CAP,
    OFF_DOMAIN,
    RELEVANT,
    TANGENTIAL,
    build_judge_prompt,
    collision_judgment,
    filter_literature,
    make_llm_judge,
    network_defaults_enabled,
    parse_judge_response,
    seed_to_paper,
)

SEEDS_PATH = (
    Path(__file__).resolve().parents[1] / "data_registry" / "literature_seeds.yaml"
)

#: The eight off-domain references named in F25 (titles as they appear in the
#: p1j dropout r1 bibliography).
F25_TITLES = [
    "Enhancing Uncertainty Estimation in Semantic Segmentation via Monte-Carlo Frequency Dropout",
    "Engagement Prediction of Short Videos with Large Multimodal Models",
    "Challenges in Working Towards Patient Engagement in Developing Technology Prototypes",
    "Optimized Machine Learning Framework for Liver Disease Prediction Using Ensemble Learning",
    "A Comprehensive Review on Heart Disease Risk Prediction using Machine Learning and Deep Learning",
    "Improving Cloud Efficiency: A Machine Learning-Based Stacking Model for CPU Utilization Prediction",
    "MerLin: A Discovery Engine for Photonic and Hybrid Quantum Machine Learning",
    "Fourier Learning Machines: Nonharmonic Fourier-Based Neural Networks for Scientific Machine Learning",
]


def _paper(title, year=2025, venue="arXiv preprint", abstract="", **extra):
    return {"title": title, "year": year, "venue": venue, "abstract": abstract, **extra}


def _mock_judge(prompt: str) -> str:
    """Deterministic stand-in for the DeepSeek judge.

    Off-domain by keyword for the five F25 items that are not keyword
    collisions; tangential when the title says tangential; relevant otherwise.
    """
    decisions = []
    for match in re.finditer(r"^(\d+)\. (.*)$", prompt, re.M):
        index = int(match.group(1))
        title = match.group(2)
        lowered = title.lower()
        if any(
            keyword in lowered
            for keyword in (
                "liver", "heart disease", "cpu utilization", "photonic", "fourier",
            )
        ):
            label = "off-domain"
        elif "tangential" in lowered:
            label = "tangential"
        else:
            label = "relevant"
        decisions.append({"index": index, "relevance": label, "reason": "mock"})
    return json.dumps({"decisions": decisions})


class TestCollisionRules:
    def test_dropout_neural_collision_is_off_domain(self):
        judgment = collision_judgment(
            _paper("Monte-Carlo Frequency Dropout for semantic segmentation")
        )
        assert judgment is not None
        assert judgment.relevance == OFF_DOMAIN
        assert judgment.rule == "dropout_neural_collision"

    def test_school_dropout_is_not_a_collision(self):
        judgment = collision_judgment(
            _paper("Student dropout prediction in high school with neural networks")
        )
        assert judgment is None

    def test_short_video_engagement_is_off_domain(self):
        judgment = collision_judgment(
            _paper("Engagement Prediction of Short Videos with Large Multimodal Models")
        )
        assert judgment is not None
        assert judgment.rule == "engagement_non_school_collision"

    def test_patient_engagement_is_off_domain(self):
        judgment = collision_judgment(
            _paper("Challenges in Patient Engagement in Developing Technology Prototypes")
        )
        assert judgment is not None
        assert judgment.relevance == OFF_DOMAIN

    def test_school_engagement_is_not_a_collision(self):
        judgment = collision_judgment(
            _paper("School engagement and belonging predict high school completion")
        )
        assert judgment is None

    def test_f25_recall_is_eight_of_eight(self):
        items = [_paper(title) for title in F25_TITLES]
        result = filter_literature(
            "Does school belonging predict high school dropout?",
            ["school belonging", "dropout"],
            items,
            judge=_mock_judge,
            seeds=[],
        )
        off_domain = {
            decision["title"]
            for decision in result["decisions"]
            if decision["relevance"] == OFF_DOMAIN
        }
        assert len(off_domain) == len(items)
        assert result["report"]["n_off_domain"] == len(items)
        assert result["kept"] == []


class TestJudgeParsing:
    def test_parse_valid_json(self):
        text = json.dumps(
            {"decisions": [{"index": 0, "relevance": "off-domain", "reason": "x"}]}
        )
        decisions, problems = parse_judge_response(text, 1)
        assert decisions[0].relevance == OFF_DOMAIN
        assert problems == []

    def test_parse_json_in_code_fence(self):
        fence = chr(96) * 3
        text = fence + 'json\n{"decisions": [{"index": 0, "relevance": "relevant"}]}\n' + fence
        decisions, _ = parse_judge_response(text, 1)
        assert decisions[0].relevance == RELEVANT

    def test_parse_malformed_returns_problem(self):
        decisions, problems = parse_judge_response("not json at all", 2)
        assert decisions == {}
        assert problems

    def test_prompt_contains_rq_constructs_and_candidates(self):
        prompt = build_judge_prompt(
            [_paper("A title")], "Does engagement predict dropout?", ["engagement"]
        )
        assert "Does engagement predict dropout?" in prompt
        assert "engagement" in prompt
        assert "A title" in prompt


class TestJudgmentFilter:
    def test_off_domain_are_dropped_and_relevant_kept(self):
        items = [
            _paper("School belonging and dropout"),
            _paper("Liver disease prediction with ensembles"),
            _paper("Heart disease risk prediction"),
        ]
        result = filter_literature(
            "Does school belonging predict dropout?",
            ["school belonging"],
            items,
            judge=_mock_judge,
            seeds=[],
        )
        assert [paper["title"] for paper in result["kept"]] == [
            "School belonging and dropout"
        ]
        assert result["report"]["n_off_domain"] == 2
        assert result["report"]["n_kept"] == 1

    def test_tangential_items_are_capped(self):
        items = [_paper("Tangential context paper " + str(index)) for index in range(7)]
        result = filter_literature(
            "school dropout", ["dropout"], items, judge=_mock_judge, seeds=[]
        )
        assert result["report"]["n_tangential"] == 7
        assert result["report"]["n_tangential_kept"] == DEFAULT_TANGENTIAL_CAP

    def test_never_keep_junk_to_fill_an_empty_pool(self):
        items = [_paper("Liver disease prediction"), _paper("Heart disease prediction")]
        result = filter_literature(
            "school dropout", ["dropout"], items, judge=_mock_judge, seeds=[]
        )
        assert result["kept"] == []
        assert result["report"]["pool_empty"] is True

    def test_thin_pool_triggers_one_more_search(self):
        calls = []

        def search_again(rq, constructs, deficit):
            calls.append((rq, constructs, deficit))
            return [_paper("Relevant paper " + str(index)) for index in range(deficit)]

        items = [_paper("Relevant paper one"), _paper("Relevant paper two")]
        result = filter_literature(
            "school dropout",
            ["dropout"],
            items,
            judge=_mock_judge,
            seeds=[],
            search_again=search_again,
            min_relevant_pool=6,
        )
        assert len(calls) == 1
        assert calls[0][2] == 4
        assert result["report"]["searched_again"] is True
        assert result["report"]["n_from_second_search"] == 4
        assert len(result["kept"]) == 6

    def test_malformed_judge_response_falls_back_without_crashing(self):
        def bad_judge(prompt):
            return "I cannot answer that."

        items = [
            _paper("School belonging and high school dropout risk"),
            _paper("Liver disease prediction"),
        ]
        result = filter_literature(
            "Does school belonging predict high school dropout?",
            ["school belonging", "dropout"],
            items,
            judge=bad_judge,
            seeds=[],
        )
        assert result["report"]["n_semantic_fallback"] >= 1
        assert result["report"]["judge"]["mode"] == "llm"
        assert all("relevance" in paper for paper in result["kept"])

    def test_judge_exception_falls_back_without_crashing(self):
        def raising_judge(prompt):
            raise RuntimeError("provider down")

        result = filter_literature(
            "school dropout",
            ["dropout"],
            [_paper("School dropout prediction")],
            judge=raising_judge,
            seeds=[],
        )
        assert result["report"]["n_semantic_fallback"] >= 1
        assert result["report"]["judge_problems"]

    def test_batches_respect_batch_size(self):
        prompts = []

        def counting_judge(prompt):
            prompts.append(prompt)
            return _mock_judge(prompt)

        items = [_paper("Relevant paper " + str(index)) for index in range(5)]
        filter_literature(
            "school dropout",
            ["dropout"],
            items,
            judge=counting_judge,
            batch_size=2,
            seeds=[],
        )
        assert len(prompts) == 3

    def test_default_judge_is_disabled_inside_pytest(self):
        assert network_defaults_enabled() is False
        assert make_llm_judge() is None

    def test_return_shape(self):
        result = filter_literature(
            "school dropout", ["dropout"], [_paper("School dropout")],
            judge=_mock_judge, seeds=[],
        )
        for key in ("kept", "dropped", "decisions", "injected_seeds", "report"):
            assert key in result
        for key in ("n_in", "n_kept", "n_dropped", "threshold", "judge"):
            assert key in result["report"]


SEED_PAYLOAD = {
    "datasets": {
        "hsls09_public": {
            "topics": [
                {
                    "id": "dropout_noncompletion",
                    "keywords": ["dropout", "graduation"],
                    "seed_works": [
                        {
                            "id": "finn1989",
                            "title": "Withdrawing from School",
                            "authors": ["J. D. Finn"],
                            "year": 1989,
                            "venue": "Review of Educational Research",
                            "doi": "10.3102/00346543059002117",
                            "verification": {"status": "verified"},
                        },
                        {
                            "id": "unverified_report",
                            "title": "An unverified report",
                            "year": 2005,
                            "venue": "Report",
                            "verification": {"status": "unverifiable"},
                        },
                    ],
                }
            ]
        }
    }
}


class TestSeeds:
    def test_seed_works_are_dataset_and_topic_scoped(self):
        works = seed_works_for_spec(
            {"dataset": "hsls09_public", "research_question": "school dropout"},
            payload=SEED_PAYLOAD,
        )
        assert [work["id"] for work in works] == ["finn1989"]
        assert seed_works_for_spec(
            {"dataset": "els_2002", "research_question": "dropout"},
            payload=SEED_PAYLOAD,
        ) == []

    def test_only_verified_seeds_are_injected(self):
        result = filter_literature(
            "school dropout",
            ["dropout"],
            [_paper("School dropout prediction")],
            judge=_mock_judge,
            seeds=SEED_PAYLOAD["datasets"]["hsls09_public"]["topics"][0][
                "seed_works"
            ],
        )
        injected = result["report"]["injected_seeds"]
        assert injected == ["finn1989"]

    def test_seed_to_paper_is_a_valid_writer_record(self):
        paper = seed_to_paper(
            {
                "id": "finn1989",
                "title": "Withdrawing from School",
                "authors": ["J. D. Finn"],
                "year": 1989,
                "venue": "Review of Educational Research",
                "doi": "10.3102/00346543059002117",
            }
        )
        assert paper["paperId"] == "seed_finn1989"
        assert paper["verification_status"] == "SEED_VERIFIED"
        assert paper["externalIds"]["DOI"] == "10.3102/00346543059002117"

    @pytest.mark.skipif(not SEEDS_PATH.exists(), reason="seed registry not built")
    def test_repository_seed_registry_meets_section_5(self):
        """Phase 1e section 5.1: the shipped registry is topic/method keyed.

        Replaces the Phase 1d dataset-scoped assertion (approved by the Lead
        2026-11-02): seeds are chosen per topic and method, every stored seed
        is verified before it is injected, an unverifiable seed is recorded in
        dropped_seeds and never injected, and at least one spec family can meet
        the section-8 canon minimum (>= 5 topic-canon works, >= 3 methods).
        """
        from src.literature_quality import _merge_seed_works
        from src.literature_seeds import canon_counts, iter_canon_works, select_seeds

        payload = load_literature_seeds()
        assert payload.get("schema") == "literature_seeds_v2"
        works = list(iter_canon_works(payload))
        assert len(works) >= 40
        assert all(
            (work.get("verification") or {}).get("status") == "verified"
            for _topic, work in works
        )
        assert payload.get("dropped_seeds"), "unverifiable seeds must be recorded"
        spec = {
            "dataset": "hsls09_public",
            "research_question": "Does school belonging predict high school dropout?",
            "task_type": "prediction",
        }
        seeds = _merge_seed_works(payload, spec)
        assert seeds, "no seed selected for a dropout prediction spec"
        counts = canon_counts(seeds)
        assert counts["topic_canon"] >= 5
        assert counts["methods_canon"] >= 3
        assert len(payload.get("venue_substitutions") or []) >= 4

    def test_verify_seed_work_with_injected_http(self):
        def fake_http(url, params=None):
            if "api.crossref.org" in url:
                return 200, json.dumps(
                    {"message": {"title": ["Withdrawing from School"]}}
                )
            if "api.openalex.org/works/https://doi.org/" in url:
                return 200, json.dumps({"title": "Withdrawing from School"})
            return 404, ""

        verified = verify_seed_work(
            {
                "id": "finn1989",
                "title": "Withdrawing from School",
                "doi": "10.3102/00346543059002117",
            },
            http=fake_http,
        )
        assert verified["verification"]["status"] == "verified"
        assert verified["verification"]["similarity"] >= 0.8

    def test_verify_seed_work_marks_a_wrong_record_unverifiable(self):
        def fake_http(url, params=None):
            return 200, json.dumps(
                {"message": {"title": ["A Completely Different Article"]}}
            )

        verified = verify_seed_work(
            {"id": "x", "title": "Withdrawing from School", "doi": "10.1/x"},
            http=fake_http,
        )
        assert verified["verification"]["status"] == "unverifiable"


class TestVenueQuality:
    def _fetch(self, records):
        def fetch(name):
            return records.get(name)

        return fetch

    def test_f27_venues_are_all_bottom_tier(self):
        records = {
            F27_VENUES[0]: {
                "display_name": F27_VENUES[0],
                "id": "S1",
                "works_count": 11666,
                "is_in_doaj": False,
                "summary_stats": {"2yr_mean_citedness": 0.42, "h_index": 30},
            },
            F27_VENUES[1]: {
                "display_name": F27_VENUES[1],
                "id": "S2",
                "works_count": 207,
                "is_in_doaj": False,
                "summary_stats": {"2yr_mean_citedness": 1.20, "h_index": 13},
            },
            F27_VENUES[2]: {
                "display_name": F27_VENUES[2],
                "id": "S3",
                "works_count": 815,
                "is_in_doaj": False,
                "summary_stats": {"2yr_mean_citedness": 0.70, "h_index": 16},
            },
            F27_VENUES[3]: {
                "display_name": F27_VENUES[3],
                "id": "S4",
                "works_count": 102,
                "is_in_doaj": False,
                "summary_stats": {"2yr_mean_citedness": 0.50, "h_index": 8},
            },
        }
        scores = score_venues(F27_VENUES, fetch=self._fetch(records))
        assert len(scores) == 4
        assert all(score["bottom_tier"] for score in scores.values())
        assert bottom_tier_venues(scores)

    def test_strong_venue_passes_the_rule(self):
        fetch = self._fetch(
            {
                "Review of Educational Research": {
                    "display_name": "Review of Educational Research",
                    "id": "S9",
                    "works_count": 5000,
                    "is_in_doaj": True,
                    "summary_stats": {"2yr_mean_citedness": 3.2, "h_index": 70},
                }
            }
        )
        score = score_venue("Review of Educational Research", fetch=fetch)
        assert score["bottom_tier"] is False
        assert score["metrics"]["h_index"] == 70

    def test_missing_openalex_record_is_bottom_tier(self):
        score = score_venue("Unknown Venue", fetch=lambda name: None)
        assert score["bottom_tier"] is True
        assert "openalex_missing" in score["flags"]

    def test_rule_is_logged_and_serializable(self):
        score = score_venue(F27_VENUES[3], fetch=lambda name: None)
        assert score["rule"]["h_index_min"] == OPENALEX_VENUE_RULE["h_index_min"]
        json.dumps(score)


class TestReferenceAge:
    def test_recent_only_list_is_flagged(self):
        papers = [_paper("A", year=2024), _paper("B", year=2025), _paper("C", year=2025)]
        recency = reference_recency_flag(papers)
        assert recency["no_pre_2020_reference"] is True
        assert recency["n_before_cutoff"] == 0

    def test_pre_2020_list_is_not_flagged(self):
        papers = [_paper("A", year=1989), _paper("B", year=2025)]
        recency = reference_recency_flag(papers)
        assert recency["no_pre_2020_reference"] is False
        assert recency["n_before_cutoff"] == 1

    def test_distribution_counts_and_median(self):
        papers = [
            _paper("A", year=2024),
            _paper("B", year=2025),
            _paper("C", year=2025),
            _paper("D", year=2026),
        ]
        distribution = reference_age_distribution(papers)
        assert distribution["by_year"] == {2024: 1, 2025: 2, 2026: 1}
        assert distribution["pre_2020"] == 0
        assert distribution["oldest_year"] == 2024
        assert distribution["median_year"] == 2025

    def test_combined_assessment(self):
        result = assess_reference_age([_paper("A", year=2024)])
        assert "age" in result and "recency" in result


class TestPipelineWiring:
    def test_filter_and_annotate_delegates_when_judge_given(self):
        spec = {
            "research_question": "Does school belonging predict dropout?",
            "dataset": "hsls09_public",
        }
        papers = [
            _paper("School belonging and dropout"),
            _paper("Liver disease prediction"),
        ]
        kept, report = filter_and_annotate(
            papers,
            spec,
            judge=_mock_judge,
            config={"literature": {"venue_quality": False}},
            seed_payload={},
        )
        assert [paper["title"] for paper in kept] == ["School belonging and dropout"]
        assert report["judge"]["mode"] == "llm"
        assert "reference_age" in report
        assert "n_kept" in report and "n_in" in report and "threshold" in report

    def test_filter_and_annotate_legacy_threshold_path(self):
        spec = {"research_question": "Does school belonging predict dropout?"}
        papers = [
            _paper("School belonging and high school dropout"),
            _paper("Photonic quantum machine learning"),
        ]
        kept, report = filter_and_annotate(
            papers, spec, threshold=DEFAULT_RELEVANCE_THRESHOLD, seed_payload={}
        )
        assert len(kept) == 1
        assert report["judge"]["mode"] == "semantic"
        assert report["n_dropped"] == 1

    def test_seeded_title_is_kept_in_legacy_path(self):
        spec = {"research_question": "dropout prediction"}
        papers = [_paper("A classic study of school completion")]
        kept, _ = filter_and_annotate(
            papers, spec, threshold=0.9, seeds=["school completion"], seed_payload={}
        )
        assert len(kept) == 1 and kept[0]["seeded"]


class TestFixtureChecks:
    """F26/F27 must be deterministic findings a check can produce on the fixture."""

    FIXTURE = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "p1j_dropout_r1"

    @pytest.mark.skipif(
        not (FIXTURE / "references.bib").exists(), reason="fixture bibliography missing"
    )
    def test_fixture_f26_fires_with_year_histogram(self):
        from src.literature_quality import audit_references_file

        findings = audit_references_file(str(self.FIXTURE / "references.bib"))
        f26 = [f for f in findings if f.get("code") == "no_pre2020_references"]
        assert len(f26) == 1
        assert f26[0]["n"] >= 60
        assert f26[0]["oldest_year"] >= 2024
        assert f26[0]["by_year"].get(2025, 0) >= 40

    @pytest.mark.skipif(
        not (FIXTURE / "references.bib").exists(), reason="fixture bibliography missing"
    )
    def test_fixture_f27_fires_for_all_four_named_venues(self):
        from src.literature_quality import audit_references_file

        findings = audit_references_file(str(self.FIXTURE / "references.bib"))
        flagged = [
            f["venue"] for f in findings if f.get("code") == "low_visibility_venue"
        ]
        normalized = {venue.lower() for venue in flagged}
        for venue in F27_VENUES:
            assert venue.lower() in normalized

    @pytest.mark.skipif(
        not (FIXTURE / "clean" / "references.bib").exists(),
        reason="clean reference list missing",
    )
    def test_clean_copy_has_no_reference_findings(self):
        from src.literature_quality import audit_references_file

        assert audit_references_file(str(self.FIXTURE / "clean" / "references.bib")) == []

    def test_audit_on_synthetic_bib(self, tmp_path):
        from src.literature_quality import audit_references_file

        recent = tmp_path / "recent.bib"
        recent.write_text(
            "\n".join(
                "@article{k%d,\n  title = {Paper %d},\n  year = {2025},\n  journal = {Zambia ICT Journal},\n}"
                % (index, index)
                for index in range(6)
            )
            + "\n",
            encoding="utf-8",
        )
        findings = audit_references_file(str(recent))
        assert {f["code"] for f in findings} == {
            "no_pre2020_references",
            "low_visibility_venue",
        }

        mixed = tmp_path / "mixed.bib"
        mixed.write_text(
            "\n".join(
                "@article{k%d,\n  title = {Paper %d},\n  year = {%d},\n  journal = {Biometrics},\n}"
                % (index, index, 1989 + index)
                for index in range(6)
            )
            + "\n",
            encoding="utf-8",
        )
        assert audit_references_file(str(mixed)) == []


    def test_dataset_inferred_from_dict_predictor_set(self):
        payload = {
            "datasets": {
                "hsls09_public": {
                    "variable_prefixes": ["X1", "S1"],
                    "topics": [
                        {
                            "id": "dropout_noncompletion",
                            "keywords": ["dropout"],
                            "seed_works": [
                                {
                                    "id": "finn1989",
                                    "title": "Withdrawing from School",
                                    "year": 1989,
                                    "verification": {"status": "verified"},
                                }
                            ],
                        }
                    ],
                },
                "els_2002": {
                    "variable_prefixes": ["BY", "F1"],
                    "topics": [
                        {
                            "id": "dropout_noncompletion",
                            "keywords": ["dropout"],
                            "seed_works": [
                                {
                                    "id": "els_seed",
                                    "title": "ELS seed",
                                    "year": 2002,
                                    "verification": {"status": "verified"},
                                }
                            ],
                        }
                    ],
                },
            }
        }
        spec = {
            "research_question": "Does school belonging predict dropout?",
            "predictor_set": [{"variable": "X1MTHEFF"}, {"variable": "X1SCHOOLBEL"}],
        }
        assert [work["id"] for work in seed_works_for_spec(spec, payload=payload)] == [
            "finn1989"
        ]
        els_spec = {
            "research_question": "dropout",
            "predictor_set": [{"variable": "BYMATHSE"}],
        }
        assert [work["id"] for work in seed_works_for_spec(els_spec, payload=payload)] == [
            "els_seed"
        ]
