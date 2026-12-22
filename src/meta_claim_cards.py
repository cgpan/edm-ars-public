"""QMARS Version 12 (`v12.0.0`) Milestone M4: Deterministic Epistemic Claim Cards
for Quantitative Research Synthesis (`src/meta_claim_cards.py`).

Compiles `results.json`, `data_report.json`, `prisma_flow.json`, `numbers.tex`, and
`display_schemas.json` into 5 section-scoped `CLM_META_*` Claim Cards inside
`claim_ledger.json` (`$0.00` LLM spend):
  1. `CLM_META_PRISMA_SCOPE`
  2. `CLM_META_DEPENDENCE_CHE_CR2`
  3. `CLM_META_HETEROGENEITY_PI`
  4. `CLM_META_MODERATOR_ECOLOGICAL_BOUNDARY`
  5. `CLM_META_PUB_BIAS_TRIANGULATION`
"""
from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from qmars.kernel.contracts import utc_now_iso
from src import numbers as numbers_mod
from src.claim_ledger import _bind_vals, _build_val_index, _make_card


def compile_meta_claim_cards_from_objects(
    *,
    results: Mapping[str, Any],
    data_report: Mapping[str, Any],
    prisma_flow: Mapping[str, Any] | None = None,
    display_schemas: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Deterministically compile all 5 `CLM_META_*` Claim Cards (`$0.00`)."""
    entries = numbers_mod.inventory(dict(results), dict(data_report), max_macros=2000)
    val_index = _build_val_index(results, data_report, entries)
    mode = str(results.get("synthesis_mode") or "pairwise_che").lower()
    designs = str(data_report.get("primary_study_designs") or "mixed_primary_studies")
    non_randomized = any(tok in designs.lower() for tok in ("observational", "quasi", "cohort", "correlation"))

    cards: list[dict[str, Any]] = []

    # 1. CLM_META_PRISMA_SCOPE
    vk1, vr1 = _bind_vals(
        val_index,
        {
            "identified": "results.prisma_summary.identified_records_count",
            "screened": "results.prisma_summary.records_screened_count",
            "full_text": "results.prisma_summary.full_text_assessed_count",
            "k_studies": "results.corpus_summary.k_studies_count",
            "m_effects": "results.corpus_summary.m_effects_count",
            "n_flipped": "data_report.n_polarity_flipped_count",
        },
    )
    prohib_1 = [
        "NEVER invent or alter PRISMA stage denominators; report exact \\val{} counts for identified, screened, full-text assessed, included K studies, and included M effect sizes.",
        "NEVER extrapolate effect sizes from abstract-only or paywalled metadata.",
    ]
    if non_randomized:
        prohib_1.append(
            f"Primary corpus includes non-randomized designs ({designs}); NEVER claim pooled estimates establish definitive causal intervention efficacy."
        )
    cards.append(
        _make_card(
            claim_id="CLM_META_PRISMA_SCOPE",
            family="meta_analysis",
            section_scope=("abstract", "introduction", "methods", "results", "discussion"),
            estimand="PRISMA 2020 study flow, coding provenance, and primary-design inferential scope",
            population=str(data_report.get("full_name") or results.get("dataset_id") or "Synthesis Corpus"),
            sample_stage="included_synthesis_corpus",
            val_keys=vk1,
            val_rendered=vr1,
            printed_in="Table 1 (tab:meta_tab1), Figure 1 (fig:meta_fig1)",
            computed_facts={
                "synthesis_mode": mode,
                "input_regime": results.get("input_regime"),
                "primary_study_designs": designs,
                "includes_non_randomized_studies": non_randomized,
            },
            allowed_interpretation=(
                "Describe the synthesis corpus strictly using verified PRISMA 2020 stage counts and align causal versus associational phrasing with primary study designs."
            ),
            explicit_prohibitions=prohib_1,
        )
    )

    # 2. CLM_META_DEPENDENCE_CHE_CR2
    if mode == "pairwise_che":
        prim = results.get("primary_pooled") or {}
        csum = results.get("corpus_summary") or {}
        mods = results.get("moderators") or {}
        any_low_df = bool(prim.get("low_satterthwaite_df_flag")) or any(
            bool((m or {}).get("any_low_satterthwaite_df")) for m in mods.values() if isinstance(m, Mapping)
        )
        vk2, vr2 = _bind_vals(
            val_index,
            {
                "estimate": "results.primary_pooled.estimate",
                "se": "results.primary_pooled.se",
                "ci_lower": "results.primary_pooled.ci_lower",
                "ci_upper": "results.primary_pooled.ci_upper",
                "df_satt": "results.primary_pooled.df_satt",
                "p_value": "results.primary_pooled.p_value",
                "rho_default": "results.corpus_summary.rho_default",
            },
        )
        prohib_2 = [
            "NEVER describe nested within-study effect sizes (M > K) as statistically independent observations.",
            "Always report small-sample Satterthwaite degrees of freedom (df_Satt) alongside CR2 or HKSJ standard errors.",
        ]
        if any_low_df:
            prohib_2.append(
                "At least one primary or moderator contrast has Satterthwaite df_Satt < 4.0; MUST state explicit small-sample Type-I-error caution per Tanner-Smith and Tipton (2014)."
            )
        cards.append(
            _make_card(
                claim_id="CLM_META_DEPENDENCE_CHE_CR2",
                family="meta_analysis",
                section_scope=("methods", "results", "discussion"),
                estimand=str(prim.get("estimator") or "3-Level CHE + CR2 RVE Pooled Effect"),
                population=str(results.get("dataset_id")),
                sample_stage="primary_pooled_synthesis",
                val_keys=vk2,
                val_rendered=vr2,
                printed_in="Table 2 (tab:meta_tab2), Figure 2 (fig:meta_fig2)",
                computed_facts={
                    "is_multilevel": bool(csum.get("is_multilevel")),
                    "any_low_satterthwaite_df": any_low_df,
                },
                allowed_interpretation=(
                    "Report the pooled estimate with CR2/HKSJ uncertainty and working-covariance rho sensitivity."
                ),
                explicit_prohibitions=prohib_2,
            )
        )
    elif mode == "masem":
        vk2, vr2 = _bind_vals(
            val_index,
            {
                "chisq": "results.stage2_wls_fit.chisq",
                "df": "results.stage2_wls_fit.df_count",
                "cfi": "results.stage2_wls_fit.cfi",
                "rmsea": "results.stage2_wls_fit.rmsea",
                "srmr": "results.stage2_wls_fit.srmr",
            },
        )
        cards.append(
            _make_card(
                claim_id="CLM_META_DEPENDENCE_CHE_CR2",
                family="meta_analysis",
                section_scope=("methods", "results", "discussion"),
                estimand="Two-Stage MASEM WLS Structural Path Parameters With Asymptotic Covariance V_r",
                population=str(results.get("dataset_id")),
                sample_stage="stage2_wls_sem",
                val_keys=vk2,
                val_rendered=vr2,
                printed_in="Table 2 (tab:meta_tab2), Figure 3 (fig:meta_fig3)",
                computed_facts={"synthesis_mode": "masem"},
                allowed_interpretation="Interpret Stage 2 WLS structural paths weighted by Stage 1 asymptotic covariance V_r.",
                explicit_prohibitions=[
                    "NEVER treat cellwise univariate correlation pooling fed into maximum-likelihood SEM as equivalent to WLS with NACOV = V_r.",
                ],
            )
        )
    else:
        vk2, vr2 = _bind_vals(
            val_index,
            {
                "n_treatments": "results.corpus_summary.n_treatments_count",
                "q_between": "results.heterogeneity_and_inconsistency.q_between_designs",
                "q_between_p": "results.heterogeneity_and_inconsistency.q_between_pvalue",
            },
        )
        cards.append(
            _make_card(
                claim_id="CLM_META_DEPENDENCE_CHE_CR2",
                family="meta_analysis",
                section_scope=("methods", "results", "discussion"),
                estimand="Graph-Theoretical Frequentist Network Meta-Analysis Contrasts and P-Scores",
                population=str(results.get("dataset_id")),
                sample_stage="network_random_effects",
                val_keys=vk2,
                val_rendered=vr2,
                printed_in="Table 2 (tab:meta_tab2), Figure 2 (fig:meta_fig2), Figure 3 (fig:meta_fig3)",
                computed_facts={"synthesis_mode": "nma"},
                allowed_interpretation="Interpret multi-arm adjusted NMA contrasts alongside global design-by-treatment and local node-splitting consistency.",
                explicit_prohibitions=[
                    "NEVER interpret P-scores as effect-size magnitudes or probabilities of being the single best treatment without referencing uncertainty and consistency.",
                ],
            )
        )

    # 3. CLM_META_HETEROGENEITY_PI
    het = results.get("heterogeneity") or results.get("heterogeneity_and_inconsistency") or {}
    prim_p = results.get("primary_pooled") or {}
    vk3, vr3 = _bind_vals(
        val_index,
        {
            "tau": ("results.heterogeneity.tau", "results.stage1_pooled_correlations.tau", "results.heterogeneity_and_inconsistency.tau"),
            "omega": "results.heterogeneity.omega",
            "i2_total": ("results.heterogeneity.i2_total_pct", "results.heterogeneity_and_inconsistency.i2_total_pct"),
            "i2_between": "results.heterogeneity.i2_between_pct",
            "i2_within": "results.heterogeneity.i2_within_pct",
            "pi_lower": "results.primary_pooled.pi_lower",
            "pi_upper": "results.primary_pooled.pi_upper",
        },
    )
    cards.append(
        _make_card(
            claim_id="CLM_META_HETEROGENEITY_PI",
            family="meta_analysis",
            section_scope=("abstract", "results", "discussion"),
            estimand="True effect heterogeneity (tau, omega, multilevel I^2) and 95% Prediction Interval",
            population=str(results.get("dataset_id")),
            sample_stage="heterogeneity_decomposition",
            val_keys=vk3,
            val_rendered=vr3,
            printed_in="Table 2 (tab:meta_tab2), Figure 2 (fig:meta_fig2)",
            computed_facts={
                "pi_crosses_zero": bool(prim_p.get("pi_crosses_zero")),
                "tau": het.get("tau"),
            },
            allowed_interpretation=(
                "Distinguish the 95% confidence interval (precision of the grand mean) from the 95% prediction interval "
                "(range of true effects expected in a new study setting) and explain whether the 95% PI spans null or opposite-signed effects."
            ),
            explicit_prohibitions=[
                "NEVER state or imply that I^2 measures the absolute magnitude of heterogeneity (Borenstein et al., 2017); I^2 is strictly the proportion of observed variance due to true dispersion.",
                "NEVER omit the 95% Prediction Interval when interpreting random-effects synthesis findings.",
            ],
        )
    )

    # 4. CLM_META_MODERATOR_ECOLOGICAL_BOUNDARY
    cards.append(
        _make_card(
            claim_id="CLM_META_MODERATOR_ECOLOGICAL_BOUNDARY",
            family="meta_analysis",
            section_scope=("methods", "results", "discussion"),
            estimand="Study-level and effect-level mixed-effects meta-regression moderation",
            population=str(results.get("dataset_id")),
            sample_stage="moderator_meta_regression",
            val_keys={},
            val_rendered={},
            printed_in="Table 3 (tab:meta_tab3)",
            computed_facts={"moderators_evaluated": sorted((results.get("moderators") or {}).keys())},
            allowed_interpretation=(
                "Interpret meta-regression slopes as observational between-study or within-study associations subject to confounding across primary study features."
            ),
            explicit_prohibitions=[
                "ECOLOGICAL FALLACY PROHIBITION: NEVER interpret study-level aggregate moderators (e.g., mean age, percent female, publication year, site latitude) as individual-level participant interaction effects.",
                "NEVER claim causal moderation from meta-regression because moderator values are not randomized across primary studies.",
            ],
        )
    )

    # 5. CLM_META_PUB_BIAS_TRIANGULATION
    pb = results.get("publication_bias") or {}
    pp_caution = bool(((pb.get("pet_peese") or {}).get("high_heterogeneity_caution")))
    vk5, vr5 = _bind_vals(
        val_index,
        {
            "egger_slope": "results.publication_bias.pustejovsky_rodgers_egger.slope",
            "egger_p": "results.publication_bias.pustejovsky_rodgers_egger.slope_pvalue",
            "est_3psm": "results.publication_bias.vevea_hedges_3psm.estimate",
            "lrt_p_3psm": "results.publication_bias.vevea_hedges_3psm.lrt_pvalue",
            "est_pet_peese": "results.publication_bias.pet_peese.estimate",
            "est_nonaff": "results.publication_bias.mathur_vanderweele.nonaffirmative_estimate",
        },
    )
    prohib_5 = [
        "NEVER declare 'publication bias is absent' based on a single non-significant p > .05 funnel-asymmetry or selection-model test; synthesize across the full triangulation battery.",
        "NEVER regress standardized mean differences (Hedges g) on naive plug-in SE without acknowledging artifactual g-SE covariance (Pustejovsky & Rodgers, 2019).",
    ]
    if pp_caution:
        prohib_5.append(
            "High heterogeneity detected (I^2 > 75% or tau > 0.50); MUST explicitly note known PET-PEESE finite-sample downward/instability bias under severe heterogeneity."
        )
    cards.append(
        _make_card(
            claim_id="CLM_META_PUB_BIAS_TRIANGULATION",
            family="meta_analysis",
            section_scope=("results", "discussion"),
            estimand="Multi-method publication-bias triangulation and leave-one-study-out sensitivity",
            population=str(results.get("dataset_id")),
            sample_stage="publication_bias_sensitivity",
            val_keys=vk5,
            val_rendered=vr5,
            printed_in="Table 4 (tab:meta_tab4), Figure 3 (fig:meta_fig3), Figure 4 (fig:meta_fig4)",
            computed_facts={"pet_peese_high_heterogeneity_caution": pp_caution},
            allowed_interpretation=(
                "Compare unadjusted RE/CHE estimates jointly against Pustejovsky-Rodgers modified Egger, Vevea-Hedges 3PSM, PET-PEESE, and Mathur-VanderWeele non-affirmative attenuation."
            ),
            explicit_prohibitions=prohib_5,
        )
    )

    n_prohib = sum(len(c.get("explicit_prohibitions") or []) for c in cards)
    return {
        "schema_version": "v12-meta-claim-ledger/1",
        "generated_at": utc_now_iso(),
        "study_family": "meta_analysis",
        "n_claims": len(cards),
        "n_prohibitions": n_prohib,
        "claims": cards,
        "cards": cards,
    }


def compile_meta_claim_ledger(run_dir: str | Path) -> dict[str, Any]:
    """Read `results.json` & `data_report.json` in `run_dir` and write `claim_ledger.json`."""
    rdir = Path(run_dir)
    results = json.loads((rdir / "results.json").read_text(encoding="utf-8"))
    dr = json.loads((rdir / "data_report.json").read_text(encoding="utf-8"))
    pf = json.loads((rdir / "prisma_flow.json").read_text(encoding="utf-8")) if (rdir / "prisma_flow.json").is_file() else None
    ds = json.loads((rdir / "display_schemas.json").read_text(encoding="utf-8")) if (rdir / "display_schemas.json").is_file() else None
    payload = compile_meta_claim_cards_from_objects(
        results=results,
        data_report=dr,
        prisma_flow=pf,
        display_schemas=ds,
    )
    (rdir / "claim_ledger.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload
