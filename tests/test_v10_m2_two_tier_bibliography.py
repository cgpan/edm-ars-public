"""Milestone M2 tests: Canonical Seminal Citation KB & Two-Tier Bibliography Engine (`L1` fix)."""
from __future__ import annotations

import json
import re
from pathlib import Path

from qmars.research_loop import spawn_methodological_study_from_empirical
from src.research.canonical_bibliography import (
    CANONICAL_KB_PATH,
    load_canonical_citations,
    select_canonical_citations_for_study,
    write_two_tier_bibliography_bundle,
)
from src.research.live_scan import build_multi_source_plan
from src.research.methodology_display_first import write_verified_literature_context
from src.research.phase2_orchestrator import build_verified_references_bib
from src.research.venue_parity import _SEMINAL_ATTRIBUTION_RULES

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_canonical_kb_is_pure_ascii_and_comprehensive() -> None:
    raw = CANONICAL_KB_PATH.read_bytes()
    raw.decode("ascii")
    works = load_canonical_citations(REPO_ROOT)
    assert len(works) >= 60
    keys = [w["bib_key"] for w in works]
    assert len(keys) == len(set(keys)), "Duplicate bib_key in canonical_method_citations.yaml"
    years = [int(w["year"]) for w in works]
    assert min(years) <= 1960
    assert max(years) >= 2024
    # At least 50% of canonical KB must predate 2018 to break recency truncation
    assert sum(1 for y in years if y < 2018) >= int(0.5 * len(works))
    for w in works:
        assert w.get("authors") and len(w["authors"]) >= 1
        assert len(str(w.get("abstract") or "")) >= 40


def test_all_venue_parity_seminal_triggers_covered() -> None:
    sample_prompts = [
        "Croon bias-corrected factor score regression and SAM in ESS_Round_6_2012",
        "Plausible values pooling in TIMSS_2023 multilevel models",
        "Nickell dynamic panel bias and DSEM in Leiden_COVID19_EMA",
        "DuMouchel weight pretest and Pfeffermann informative sampling in nhanes_clinical_survey",
        "Bell-McCaffrey CR2 small-sample Satterthwaite variance in Project_STAR",
        "Callaway staggered difference-in-differences event-study",
    ]
    combined = "\n".join(sample_prompts)
    selected = select_canonical_citations_for_study(
        text_blob=combined,
        track="methodology",
        min_canonical=28,
        max_canonical=40,
        repo_root=REPO_ROOT,
    )
    authors_blob = " ".join(" ".join(w["authors"]).lower() for w in selected)
    for label, trigger_re, author_tokens in _SEMINAL_ATTRIBUTION_RULES:
        assert trigger_re.search(combined), f"Sample prompt did not exercise {label}"
        assert any(tok in authors_blob for tok in author_tokens), (
            f"Canonical selection missed seminal authors {author_tokens} for {label}"
        )


def test_two_tier_bundle_merges_full_literature_scan_and_syncs_context(tmp_path: Path) -> None:
    work_dir = tmp_path / "session"
    cdir = work_dir / "candidates" / "candidate_01"
    cdir.mkdir(parents=True)

    (work_dir / "session_state.json").write_text(
        json.dumps(
            {
                "track": "methodology",
                "domain": "psychometrics",
                "target_venue": "PSYCHOMETRIKA",
                "researcher_prompt": "Compare Croon factor-score regression, SAM, and plausible-value Rubin pooling on TIMSS_2023",
            }
        ),
        encoding="utf-8",
    )
    # 20 verified contemporary papers in work_dir/literature_scan.json (previously discarded!)
    scan_records = [
        {
            "title": f"Contemporary Psychometric Latent Score Study {i} on Plausible Values",
            "authors": [f"Author{i} Surname{i}"],
            "year": 2021 + (i % 5),
            "venue": "Psychometrika",
            "doi": f"10.1007/s11336-024-{1000 + i:04d}",
            "abstract": "Evaluates finite-sample latent variable estimation and measurement invariance.",
        }
        for i in range(1, 21)
    ]
    (work_dir / "literature_scan.json").write_text(
        json.dumps({"records": scan_records}),
        encoding="utf-8",
    )
    # 2 direct GapMemo neighbours
    (cdir / "verified_neighbours_metadata.json").write_text(
        json.dumps(
            [
                {
                    "title": "Comparing Factor Score Regressions in Multilevel Surveys",
                    "authors": ["Elena Alvarez"],
                    "year": 2023,
                    "venue": "Journal of Educational and Behavioral Statistics",
                    "doi": "10.3102/1076998623000111",
                    "abstract": "Examines multilevel factor score bias.",
                }
            ]
        ),
        encoding="utf-8",
    )

    bib_keys = build_verified_references_bib(cdir)
    lit_ctx = write_verified_literature_context(cdir)

    assert len(bib_keys) >= 38
    assert "morris2019ademp" in bib_keys
    assert "croon2002predicting" in bib_keys
    assert "rubin1987multiple" in bib_keys
    assert "mislevy1991randomization" in bib_keys
    # Legacy V8/V9 key compatibility for verified_neighbours_metadata.json
    assert "alvarez2023comparing" in bib_keys
    # Contemporary scan records merged in!
    assert any(k.startswith("surname") for k in bib_keys)

    bib_raw = (cdir / "references.bib").read_text(encoding="utf-8")
    parsed_bib_keys = set(re.findall(r"@\w+\{([^,]+),", bib_raw))
    ctx_keys = {str(r["bib_key"]) for r in lit_ctx}
    assert parsed_bib_keys == ctx_keys, "100% synchronization required between references.bib and literature_context.json"


def test_spawned_methodological_study_eliminates_4_ref_starvation(tmp_path: Path) -> None:
    emp_dir = tmp_path / "empirical_e1"
    emp_dir.mkdir(parents=True)
    (emp_dir / "research_spec.json").write_text(
        json.dumps({"study_id": "emp_hsls_01", "dataset_name": "hsls09_public", "task_type": "causal_soo"}),
        encoding="utf-8",
    )
    (emp_dir / "data_report.json").write_text(
        json.dumps(
            {
                "analytic_n": 16170,
                "n_clusters": 940,
                "cluster_size_cv": 0.92,
                "icc": 0.18,
                "missing_rate": 0.24,
                "treatment_prevalence": 0.31,
            }
        ),
        encoding="utf-8",
    )
    (emp_dir / "results.json").write_text(json.dumps({"primary_estimate": 0.21}), encoding="utf-8")
    (emp_dir / "references.bib").write_text(
        "@article{upstream2023stem,\n"
        "  author = {Jordan Patel},\n"
        "  title = {{STEM Coursework and Postsecondary Persistence}},\n"
        "  journal = {AERA Open},\n"
        "  year = {2023},\n"
        "  doi = {10.1177/2332858423000999}\n"
        "}\n",
        encoding="utf-8",
    )

    spawn_out = tmp_path / "spawned_m3_fixed"
    spawn_methodological_study_from_empirical(emp_dir, work_dir=spawn_out, hands_off=True)
    spawned_cdir = spawn_out / "candidates" / "candidate_01_spawned"
    assert (spawned_cdir / "verified_neighbours_metadata.json").is_file()
    assert (spawned_cdir / "references.bib").is_file()

    keys, records = write_two_tier_bibliography_bundle(spawned_cdir)
    assert len(keys) >= 35
    assert "upstream2023stem" in keys
    assert len(records) == len(keys)


def test_multisource_query_plan_widens_foundational_horizon_without_adding_queries() -> None:
    plan = build_multi_source_plan(
        {
            "semantic_scholar": ["recent estimator", "foundational variance"],
            "crossref": ["recent issn scan", "broad foundational scan"],
        },
        years=(2020, 2026),
        domain="psychometrics",
    )
    assert len(plan) == 4
    s2_queries = [q for q in plan if q.source == "semantic_scholar"]
    cr_queries = [q for q in plan if q.source == "crossref"]
    assert s2_queries[0].params["year"] == "2020-2026"
    assert s2_queries[1].params["year"] == "1975-2026"
    assert "from-pub-date:2020-01-01" in cr_queries[0].params["filter"]
    assert "from-pub-date:1975-01-01" in cr_queries[1].params["filter"]
