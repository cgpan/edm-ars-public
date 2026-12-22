"""Unit & integration tests for V11 author-year anchor citation retrieval, ranking, and grounding."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.research.auto_gap_discovery import (
    _rank_records_for_synthesis,
    discover_methodological_gaps,
)
from src.research.live_scan import (
    EnrichedRecord,
    build_multi_source_plan,
    extract_anchor_topic_terms,
    extract_author_year_anchors,
    parse_openalex_enriched,
    record_matches_anchor,
    run_live_literature_scan,
)
from src.research.llm_router import (
    V8_DEFAULT_PROFILE_PATH,
    Phase2BudgetTracker,
    Phase2LLMRouter,
    StageRoute,
)

REPO_ROOT = Path(__file__).resolve().parents[1]

BARE_19_WORD_PROMPT = (
    "How can we extend Suk et al. (2026) multilevel fairness-constrained CATE "
    "estimation from best linear projections to nonlinear settings?"
)


def test_extract_author_year_anchors_patterns_and_acronym_filtering() -> None:
    anchors = extract_author_year_anchors(BARE_19_WORD_PROMPT)
    assert len(anchors) == 1
    assert anchors[0].surnames == ("Suk",)
    assert anchors[0].year == 2026
    assert anchors[0].is_et_al is True
    assert anchors[0].short_label() == "Suk et al. (2026)"

    mixed = (
        "Building on Suk et al.'s (2026) estimator, Kim & Zubizarreta (2023), "
        "Suk, Park, Rivera, & Kim (2026), Rabe-Hesketh and Skrondal (2006), "
        "van der Laan (2011), and (Croon, 2002) on ELS (2002), TIMSS 2023, "
        "PISA (2022), Wave (2022), and Table (2024). In Psychology, Li & Ding (2017) "
        "established finite-population asymptotics."
    )
    parsed = extract_author_year_anchors(mixed)
    got = [(a.surnames, a.year, a.is_et_al) for a in parsed]
    assert got == [
        (("Suk",), 2026, True),
        (("Kim", "Zubizarreta"), 2023, False),
        (("Suk", "Park", "Rivera", "Kim"), 2026, False),
        (("Rabe-Hesketh", "Skrondal"), 2006, False),
        (("van der Laan",), 2011, False),
        (("Croon",), 2002, False),
        (("Li", "Ding"), 2017, False),
    ]


def test_build_multi_source_plan_adds_unfiltered_anchor_queries_and_openalex() -> None:
    anchors = extract_author_year_anchors(BARE_19_WORD_PROMPT)
    topic_terms = extract_anchor_topic_terms(BARE_19_WORD_PROMPT, anchors)
    assert "multilevel" in topic_terms
    assert "suk" not in topic_terms.lower()

    # Even under domain="biostatistics" (whose ISSNs omit Multivariate Behavioral Research),
    # the Crossref anchor query must NOT apply an ISSN lock.
    plan = build_multi_source_plan(
        {
            "semantic_scholar": ["nonlinear CATE multilevel"],
            "arxiv": ["fairness CATE multilevel"],
            "crossref": ["heterogeneous treatment effects multilevel"],
            "openalex": ["fairness constrained CATE multilevel"],
        },
        domain="biostatistics",
        include_openalex=True,
        anchor_citations=anchors,
        anchor_topic_terms=topic_terms,
    )

    cr_queries = [q for q in plan if q.source == "crossref"]
    assert len(cr_queries) == 2
    assert "issn:" in cr_queries[0].params["filter"]
    anchor_cr = cr_queries[1]
    assert "issn:" not in anchor_cr.params["filter"]
    assert anchor_cr.params["query.author"] == "Suk"
    assert "2025-01-01" in anchor_cr.params["filter"]
    assert "2027-12-31" in anchor_cr.params["filter"]

    oa_queries = [q for q in plan if q.source == "openalex"]
    assert len(oa_queries) == 2
    assert "Suk" in oa_queries[1].params["search"]


def test_rank_records_for_synthesis_places_abstractless_anchor_at_p1() -> None:
    # 40 well-cited generic CATE papers with full abstracts that would otherwise crowd out P1..P32
    competitors = [
        EnrichedRecord(
            source="semantic_scholar",
            title=f"Nonlinear Multilevel CATE Estimation and Best Linear Projections Study {i}",
            identifier=f"https://doi.org/10.1234/generic.{i:03d}",
            year=2024,
            abstract=(
                "We study multilevel fairness-constrained CATE estimation from best linear "
                "projections to nonlinear settings across clustered schools."
            ),
            authors=(f"Generic Author{i}", "Second Researcher"),
            venue="Journal of Educational and Behavioral Statistics",
            doi=f"10.1234/generic.{i:03d}",
            citation_count=250,
        )
        for i in range(1, 41)
    ]
    # Unrelated same-author 2026 paper to test topical tie-breaking among anchor hits
    unrelated_suk_2026 = EnrichedRecord(
        source="crossref",
        title="Log-File Response-Time Clustering in Digital Cognitive Assessments",
        identifier="https://doi.org/10.1080/00273171.2026.9999999",
        year=2026,
        abstract="",
        authors=("Youmi Suk", "Alice Zheng", "Bob Miller"),
        venue="Multivariate Behavioral Research",
        doi="10.1080/00273171.2026.9999999",
        citation_count=0,
    )
    # Real target anchor paper from Crossref (no abstract deposited, 0 citations)
    target_suk_2026 = EnrichedRecord(
        source="crossref",
        title="Fair and Robust Estimation of Heterogeneous Treatment Effects for Optimal Policies in Multilevel Studies",
        identifier="https://doi.org/10.1080/00273171.2026.2669081",
        year=2026,
        abstract="",
        authors=("Youmi Suk", "Chan Park", "Alex Rivera", "Kwangho Kim"),
        venue="Multivariate Behavioral Research",
        doi="10.1080/00273171.2026.2669081",
        citation_count=0,
    )

    anchors = extract_author_year_anchors(BARE_19_WORD_PROMPT)
    assert record_matches_anchor(target_suk_2026, anchors[0])

    ranked = _rank_records_for_synthesis(
        BARE_19_WORD_PROMPT,
        [*competitors, unrelated_suk_2026, target_suk_2026],
        max_records=32,
    )
    assert len(ranked) == 32
    assert ranked[0].doi == "10.1080/00273171.2026.2669081"


def test_discover_methodological_gaps_retrieves_and_grounds_anchor_end_to_end(
    tmp_path: Path,
) -> None:
    def _anchor_only_transport(url: str, params: dict[str, Any]) -> tuple[str, int]:
        if "crossref.org" in url and params.get("query.author") == "Suk":
            return (
                json.dumps(
                    {
                        "message": {
                            "items": [
                                {
                                    "DOI": "10.1080/00273171.2026.2669081",
                                    "title": [
                                        "Fair and Robust Estimation of Heterogeneous Treatment Effects for Optimal Policies in Multilevel Studies"
                                    ],
                                    "author": [
                                        {"given": "Youmi", "family": "Suk"},
                                        {"given": "Chan", "family": "Park"},
                                        {"given": "Alex", "family": "Rivera"},
                                        {"given": "Kwangho", "family": "Kim"},
                                    ],
                                    "container-title": ["Multivariate Behavioral Research"],
                                    "published-online": {"date-parts": [[2026, 1, 16]]},
                                    "is-referenced-by-count": 1,
                                }
                            ]
                        }
                    }
                ),
                200,
            )
        if "semanticscholar.org" in url:
            return (
                json.dumps(
                    {
                        "data": [
                            {
                                "paperId": "s2_kim_2023",
                                "title": "Fair and Robust Estimation of Heterogeneous Treatment Effects for Policy Learning",
                                "year": 2023,
                                "authors": [{"name": "Kwangho Kim"}, {"name": "Jose R. Zubizarreta"}],
                                "venue": "ICML",
                                "citationCount": 28,
                                "abstract": "Introduces fairness-constrained CATE projection in single-level i.i.d. studies.",
                                "externalIds": {"ArXiv": "2305.00001"},
                            },
                            {
                                "paperId": "s2_kennedy_2023",
                                "title": "Towards Optimal Doubly Robust Estimation of Heterogeneous Causal Effects",
                                "year": 2023,
                                "authors": [{"name": "Edward H. Kennedy"}],
                                "venue": "Electronic Journal of Statistics",
                                "citationCount": 310,
                                "abstract": "Analyzes DR-Learner pseudo-outcome regression for nonparametric CATE.",
                                "externalIds": {"DOI": "10.1214/23-EJS2157"},
                            },
                        ]
                    }
                ),
                200,
            )
        return json.dumps({"message": {"items": []}, "data": [], "results": []}), 200

    # Mock LLM deliberately omits "Suk" in query_planner AND omits P1 in gap_synthesizer
    # to verify deterministic anchor retrieval and grounding.
    def _mock_llm(stage: str, sys_p: str, usr_p: str, route: StageRoute) -> str:
        if stage == "query_planner":
            return json.dumps(
                {
                    "topic_summary": "Nonlinear fairness-constrained multilevel CATE estimation",
                    "semantic_scholar": ["fairness constrained CATE multilevel"],
                    "arxiv": ["fairness CATE"],
                    "crossref": ["heterogeneous treatment effects multilevel"],
                    "desired_dataset_capabilities": ["multilevel"],
                    "preferred_gap_types": ["assumption_relaxation"],
                }
            )
        if stage == "gap_synthesizer":
            assert "MATCHED PROMPT ANCHOR PAPERS" in usr_p
            assert "10.1080/00273171.2026.2669081" in usr_p
            return json.dumps(
                {
                    "candidates": [
                        {
                            "short_title": "Cluster-Cross-Fitted Nonlinear Fair CATE Projection",
                            "slug": "nonlinear_fair_multilevel_cate",
                            "gap_type": "assumption_relaxation",
                            "target_journal": "Psychological Methods",
                            "recommended_dataset": "els_2002",
                            "estimated_cpu_minutes": 8,
                            "candidate_contribution": "Extends linear fair BLP to nonlinear functional spaces.",
                            "estimand": "Fairness-constrained nonlinear CATE projection f*(W_ij).",
                            "assumptions": ["Multilevel conditional ignorability", "Positivity"],
                            "failure_evidence": "Linear BLP misses non-monotone treatment heterogeneity.",
                            "proposed_arms": ["Linear_Fair_BLP", "Spline_Fair_L2", "RF_Dual_Fair_L2"],
                            "nearest_neighbours": [
                                {
                                    "paper_id": "P2",
                                    "contribution": "Single-level fair CATE.",
                                    "leaves_open": "No multilevel cluster structure.",
                                }
                            ],
                            "what_simulation_would_show": "PEHE and parity gap across linear and nonlinear DGPs.",
                            "what_real_data_would_show": "Application to ELS:2002 school clusters.",
                            "success_criteria": ["Lower PEHE at matched parity gap under nonlinear CATE"],
                            "kill_criteria": ["Abort if linear BLP matches nonlinear PEHE within 2xMCSE"],
                            "when_the_new_method_should_not_win": ["Strictly linear CATE DGP"],
                        }
                    ]
                }
            )
        if stage == "gap_critic":
            return json.dumps(
                {
                    "evaluations": [
                        {
                            "candidate_id": 1,
                            "novelty_score": 8.9,
                            "feasibility_score": 9.0,
                            "rigor_score": 8.8,
                            "critic_summary": "Directly extends Suk et al. (2026) linear BLP.",
                            "critic_warnings": [],
                        }
                    ]
                }
            )
        return "{}"

    router = Phase2LLMRouter(
        profile_path=V8_DEFAULT_PROFILE_PATH,
        budget=Phase2BudgetTracker(total_cap_usd=5.0),
        mock_caller=_mock_llm,
    )
    session = discover_methodological_gaps(
        researcher_prompt=BARE_19_WORD_PROMPT,
        work_dir=tmp_path / "anchor_session",
        repo_root=REPO_ROOT,
        router=router,
        transport=_anchor_only_transport,
        n_candidates=1,
        include_openalex=True,
        domain="general",
    )
    assert session.query_plan_summary["anchor_citations"][0]["label"] == "Suk et al. (2026)"
    cand = session.candidates[0]
    nn_resolves = [nn.resolves for nn in cand.gap_memo.nearest_neighbours]
    assert "doi:10.1080/00273171.2026.2669081" in nn_resolves
    assert cand.verified_neighbours[0]["doi"] == "10.1080/00273171.2026.2669081"


def test_preprint_and_journal_versions_merge_preserving_journal_doi_and_preprint_abstract() -> None:
    from src.research.live_scan import collect_multi_source
    from src.research.scan import Query

    osf_and_mbr_crossref = json.dumps(
        {
            "message": {
                "items": [
                    {
                        "DOI": "10.31234/osf.io/xz3jw_v2",
                        "title": [
                            "Fair and Robust Estimation of Heterogeneous Treatment Effects for Optimal Policies in Multilevel Studies"
                        ],
                        "author": [
                            {"given": "Youmi", "family": "Suk"},
                            {"given": "Chan", "family": "Park"},
                            {"given": "Alex", "family": "Rivera"},
                            {"given": "Kwangho", "family": "Kim"},
                        ],
                        "container-title": [],
                        "issued": {"date-parts": [[2026, 1, 10]]},
                        "abstract": "<jats:p>We propose fairness-constrained CATE estimation in multilevel studies.</jats:p>",
                    },
                    {
                        "DOI": "10.1080/00273171.2026.2669081",
                        "title": [
                            "Fair and Robust Estimation of Heterogeneous Treatment Effects for Optimal Policies in Multilevel Studies"
                        ],
                        "author": [
                            {"given": "Youmi", "family": "Suk"},
                            {"given": "Chan", "family": "Park"},
                            {"given": "Alex", "family": "Rivera"},
                            {"given": "Kwangho", "family": "Kim"},
                        ],
                        "container-title": ["Multivariate Behavioral Research"],
                        "published-online": {"date-parts": [[2026, 1, 16]]},
                    },
                ]
            }
        }
    )
    q = Query(source="crossref", purpose="test", url="https://api.crossref.org/works", params={})
    res = collect_multi_source([q], lambda u, p: (osf_and_mbr_crossref, 200))
    assert len(res.records) == 1
    merged = res.records[0]
    assert merged.doi == "10.1080/00273171.2026.2669081"
    assert merged.venue == "Multivariate Behavioral Research"
    assert "fairness-constrained CATE estimation" in merged.abstract


def test_openalex_inverted_index_and_run_live_literature_scan_helper() -> None:
    oa_body = json.dumps(
        {
            "results": [
                {
                    "id": "https://openalex.org/W123",
                    "title": "Fairness-Constrained Multilevel CATE",
                    "doi": "https://doi.org/10.1080/00273171.2026.2669081",
                    "publication_year": 2026,
                    "authorships": [{"author": {"display_name": "Youmi Suk"}}],
                    "primary_location": {"source": {"display_name": "Multivariate Behavioral Research"}},
                    "cited_by_count": 2,
                    "abstract_inverted_index": {"Multilevel": [0], "fair": [1], "CATE": [2], "estimation.": [3]},
                }
            ]
        }
    )
    parsed = parse_openalex_enriched(oa_body)
    assert len(parsed) == 1
    assert parsed[0].abstract == "Multilevel fair CATE estimation."

    scan_dict = run_live_literature_scan(
        BARE_19_WORD_PROMPT,
        domain="general",
        transport=lambda url, params: (oa_body if "openalex.org" in url else "{}", 200),
        include_openalex=True,
    )
    assert scan_dict["n_records"] == 1
    assert scan_dict["anchor_citations"][0]["label"] == "Suk et al. (2026)"


def test_load_venue_and_parity_auto_infer_full_journal_titles(tmp_path: Path) -> None:
    from src.research.venue_parity import VenueParityComparator
    from src.venues import load_venue

    assert load_venue("Psychological Methods").name == "PSYCHOLOGICAL_METHODS"
    assert load_venue("Journal of Educational and Behavioral Statistics").name == "JEBS"
    assert load_venue("Multivariate Behavioral Research").name == "MBR"
    assert load_venue("Sociological Methods & Research").name == "SMR_SOCIOLOGY"
    assert load_venue("Journal of Research on Educational Effectiveness").name == "JREE"
    assert load_venue("Journal of Educational Measurement").name == "JEM"

    cdir = tmp_path / "candidates" / "candidate_01_auto_venue"
    cdir.mkdir(parents=True)
    (cdir / "frozen_protocol.json").write_text(
        json.dumps(
            {
                "protocol_sha256": "abc123",
                "protocol": {"extra": {"target_journal": "Multivariate Behavioral Research"}},
            }
        ),
        encoding="utf-8",
    )
    (cdir / "paper.tex").write_text("\\documentclass{apa7}\\begin{document}Hello\\end{document}\n", encoding="utf-8")
    rep = VenueParityComparator().evaluate(cdir)
    assert rep.venue == "MBR"
    assert rep.track == "methodology"
