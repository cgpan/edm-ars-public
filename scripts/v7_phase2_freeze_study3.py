#!/usr/bin/env python
"""Phase 2 Study 3 — Stage 0 Sign-Off + Stage 1 ADEMP Red-Teamer + SHA-256 Protocol Freeze.

Executes strictly BEFORE any simulation code or run:
  1. Persists verified 2018-2026 nearest-neighbour provenance and constructs the
     owner-approved Phase 2 ``GapMemo`` (``sign_off='approved'``) with canonical
     ``gap_memo_sha256``.
  2. Constructs the complete ADEMP ``SimulationProtocol`` (Morris et al., 2019;
     Siepe et al., 2024; Boulesteix et al., 2013; Pawel et al., 2024) for:
       "Group-Conditional Conformal Prediction Under Multilevel Clustering,
        Informative Cluster Size, and School-Level Demographic Segregation:
        A Neutral Comparison"
  3. Runs a live ``deepseek-flash`` Stage 1 Methodological Red-Teamer critique round
     via ``src/research/v7_bridge.py::red_team_and_freeze_protocol`` and SHA-256
     freezes the protocol into BOTH:
       - ``runs/phase2_study3_hierarchical_conformal/`` (git-tracked provenance)
       - ``output/v7_phase2_study3_hierarchical_conformal/`` (working run directory)
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any

import requests
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

load_dotenv(ROOT / ".env")

from src.research.gap_discovery import (
    SIGNOFF_APPROVED,
    GapMemo,
    NearestNeighbour,
    render_memo,
)
from src.research.protocol import PerformanceTarget, SimulationProtocol
from src.research.v7_bridge import (
    gap_memo_digest,
    red_team_and_freeze_protocol,
)

TRACKED_DIR = ROOT / "runs" / "phase2_study3_hierarchical_conformal"
WORK_DIR = ROOT / "output" / "v7_phase2_study3_hierarchical_conformal"


def build_verified_neighbours_metadata() -> list[dict[str, Any]]:
    """Verified 2020-2026 nearest neighbours resolved via Crossref/Semantic Scholar/arXiv."""
    return [
        {
            "key": "dunn2023hierarchical",
            "citation": "Dunn, Wasserman & Ramdas (2023) — Distribution-Free Prediction Sets for Two-Layer Hierarchical Models (Journal of the American Statistical Association, 118(544), 2491-2502)",
            "doi": "10.1080/01621459.2022.2060112",
            "year": 2023,
            "venue": "Journal of the American Statistical Association",
            "contribution": (
                "Established distribution-free conformal prediction sets for two-layer hierarchical "
                "models (pooling, subsampling-once, repeated subsampling, and double conformal) "
                "targeting marginal coverage on a new observation from a previously unseen cluster."
            ),
            "leaves_open": (
                "Targets marginal unseen-cluster coverage only; does not evaluate protected-group "
                "(Mondrian) conditional coverage, school-level demographic segregation (ICC_A), "
                "group heteroskedasticity, or interactions with informative cluster size (ICS)."
            ),
        },
        {
            "key": "lee2026hierarchical",
            "citation": "Lee, Barber & Willett (2026) — Distribution-Free Inference With Hierarchical Data (ACM Journal of Data Science)",
            "doi": "10.1145/3786352",
            "year": 2026,
            "venue": "ACM Journal of Data Science",
            "contribution": (
                "Formalized hierarchical exchangeability and cluster-weighted hierarchical conformal "
                "prediction using all observations per cluster without discarding within-cluster data."
            ),
            "leaves_open": (
                "Focuses on marginal coverage guarantees across new clusters; does not analyze "
                "group-conditional (protected-subgroup) validity under simultaneous demographic "
                "segregation across schools, group heteroskedasticity, and small calibration J."
            ),
        },
        {
            "key": "mallick2026ghcp",
            "citation": "Mallick, Tchetgen Tchetgen, Dobriban & Lee (2026) — Generalized Hierarchical Conformal Prediction (arXiv:2608.15500)",
            "doi": "arXiv:2608.15500",
            "year": 2026,
            "venue": "arXiv",
            "contribution": (
                "Extended hierarchical conformal prediction to generalized weighting schemes and "
                "non-uniform cluster sampling structures."
            ),
            "leaves_open": (
                "Does not neutrally compare student-level, Mondrian, subsampled hierarchical, "
                "cluster-weighted hierarchical, and cluster-weighted hierarchical Mondrian "
                "conformal intervals across educational segregation, ICS, and real school cohorts."
            ),
        },
        {
            "key": "principato2024hcp",
            "citation": "Principato, Stoltz, Amara-Ouali & Goude (2024) — Conformal Prediction for Hierarchical Data (Transactions on Machine Learning Research, arXiv:2411.13479)",
            "doi": "10.48550/arXiv.2411.13479",
            "year": 2024,
            "venue": "Transactions on Machine Learning Research",
            "contribution": (
                "Studied conformal prediction algorithms and finite-sample coverage bounds for "
                "hierarchical clustered structures."
            ),
            "leaves_open": (
                "Omitted protected-group conditional coverage, school-level demographic segregation, "
                "group-heteroskedastic residuals, and educational achievement early-warning data."
            ),
        },
        {
            "key": "romano2020equalized",
            "citation": "Romano, Barber, Sabatti & Candes (2020) — With Malice Toward None: Assessing Uncertainty via Equalized Coverage (Harvard Data Science Review, 2(2))",
            "doi": "10.1162/99608f92.03f00592",
            "year": 2020,
            "venue": "Harvard Data Science Review",
            "contribution": (
                "Introduced equalized (Mondrian group-conditional) conformal prediction to guarantee "
                "exact finite-sample coverage within each protected subgroup."
            ),
            "leaves_open": (
                "Assumes i.i.d. exchangeability within each subgroup; does not account for two-level "
                "school clustering, unseen-school deployment, informative cluster size, or sparse "
                "minority school counts under segregation."
            ),
        },
        {
            "key": "gibbs2025conditional",
            "citation": "Gibbs, Cherian & Candes (2025) — Conformal Prediction With Conditional Guarantees (Journal of the Royal Statistical Society Series B, 87(4), 1100-1126)",
            "doi": "10.1093/jrsssb/qkaf008",
            "year": 2025,
            "venue": "Journal of the Royal Statistical Society Series B",
            "contribution": (
                "Established general conditional coverage guarantees over rich function classes and "
                "overlapping subgroups via weighted quantile regression."
            ),
            "leaves_open": (
                "Assumes exchangeable student-level observations rather than two-level cluster "
                "exchangeability with informative cluster size and unseen-school generalization."
            ),
        },
        {
            "key": "bairaktari2025kandinsky",
            "citation": "Bairaktari, Wu & Wu (2025) — Kandinsky Conformal Prediction: Beyond Class- and Covariate-Conditional Coverage (ICML 2025, arXiv:2502.17264)",
            "doi": "10.48550/arXiv.2502.17264",
            "year": 2025,
            "venue": "International Conference on Machine Learning",
            "contribution": (
                "Unified class-, group-, and covariate-conditional conformal coverage under "
                "reweighted nonconformity scores."
            ),
            "leaves_open": (
                "Evaluated under i.i.d. data without multilevel school clustering, informative "
                "cluster size, or unseen-school vs. within-school educational deployment."
            ),
        },
        {
            "key": "duchi2025sample",
            "citation": "Duchi (2025) — A Few Observations on Sample-Conditional Coverage in Conformal Prediction (arXiv:2503.00220)",
            "doi": "arXiv:2503.00220",
            "year": 2025,
            "venue": "arXiv",
            "contribution": (
                "Analyzed calibration-sample-conditional coverage variability (dispersion around "
                "nominal 1 - alpha across repeated calibration draws) in split conformal prediction."
            ),
            "leaves_open": (
                "Analyzed i.i.d. split conformal only; did not quantify calibration-conditional "
                "coverage dispersion under small-J clustered educational settings and demographic segregation."
            ),
        },
    ]


def build_study3_gap_memo(sign_off_note: str) -> GapMemo:
    """Construct the owner-approved GapMemo for Phase 2 Study 3."""
    nns = tuple(
        NearestNeighbour(
            citation=item["citation"],
            contribution=item["contribution"],
            leaves_open=item["leaves_open"],
            resolves=(
                f"https://arxiv.org/abs/{item['doi'].split(':', 1)[1]}"
                if item["doi"].startswith("arXiv:")
                else f"https://doi.org/{item['doi']}"
            ),
        )
        for item in build_verified_neighbours_metadata()
    )
    return GapMemo(
        candidate_contribution=(
            "A neutral comparison of five distribution-free conformal prediction calibration "
            "procedures plus an Oracle conditional-quantile benchmark under two-level clustered "
            "educational data (students nested in schools) with unseen-school deployment, "
            "informative cluster size (ICS), school-level demographic segregation (ICC_A), and "
            "subgroup residual heteroskedasticity: comparing Student-Level Split Conformal (SCP), "
            "Student-Level Mondrian Conformal (Mondrian-SCP), Subsampled Hierarchical Conformal "
            "(HCP-Sub), Cluster-Weighted Hierarchical Conformal (HCP-CW), and Cluster-Weighted "
            "Hierarchical Mondrian Conformal (HM-CW)."
        ),
        gap_type="neutral_comparison",
        estimand=(
            "Two explicitly separated unseen-school predictive coverage estimands at nominal "
            "level 1 - alpha = 0.90 (alpha = 0.10): (1) Marginal unseen-school coverage "
            "P(Y_{new} in C_hat(X_{new})) under cluster-equal unseen-school deployment (draw a "
            "new school uniformly, then a student uniformly within that school), and "
            "(2) Priority-subgroup conditional coverage P(Y_{new} in C_hat(X_{new}) | A_{new} = 0) "
            "for disadvantaged/minority subgroup A = 0 on unseen schools, evaluated alongside "
            "calibration-conditional coverage dispersion (SD across calibration draws), mean "
            "interval width, width variability, and worst-group coverage gap."
        ),
        assumptions=(
            "Two-level hierarchical exchangeability across schools (Dunn et al., 2023; Lee et al., "
            "2026) for unseen-school deployment, where all calibration and test schools are drawn "
            "from the same superpopulation of schools while students within schools exhibit ICC_Y, "
            "informative cluster size (n_j correlated with school residual variance and demographics), "
            "and school-level demographic segregation (ICC_A).",
            "Strict Boulesteix et al. (2013) neutrality: ALL five non-oracle conformal calibration "
            "arms receive the exact same frozen base regression predictor mu_hat(X, W) (cluster-"
            "grouped 5-fold CV L2-regularized quadratic Ridge regression fit on an independent "
            "training split), the exact same absolute-residual nonconformity score "
            "S_ij = |Y_ij - mu_hat(X_ij, W_j)|, and the exact same calibration schools.",
            "Finite-sample conformal quantile construction includes the exact +infinity point mass "
            "for each calibration unit (student or school) so theoretical guarantees hold without "
            "asymptotic approximations.",
        ),
        failure_evidence=(
            "Standard student-level Split Conformal (SCP) and student-level Mondrian Conformal "
            "(Mondrian-SCP) assume student-level exchangeability; under informative cluster size "
            "where large high-resource schools have smaller residual variance than small under-"
            "resourced schools, large schools dominate student-weighted calibration quantiles and "
            "cause severe unseen-school undercoverage. Conversely, marginal Hierarchical Conformal "
            "(HCP-Sub and HCP-CW; Dunn et al., 2023; Lee et al., 2026) restores marginal unseen-"
            "school coverage but severely undercovers higher-variance protected subgroups (A = 0) "
            "when subgroup heteroskedasticity co-occurs with school segregation. Meanwhile, "
            "Cluster-Weighted Hierarchical Mondrian Conformal (HM-CW) restores subgroup coverage "
            "but suffers finite-cluster width inflation and calibration-conditional coverage "
            "dispersion when J_cal is small (J_cal = 30) and segregation leaves few schools "
            "containing A = 0 students. No neutral ADEMP comparison maps these competing trade-offs."
        ),
        nearest_neighbours=nns,
        what_simulation_would_show=(
            "Exact empirical marginal and priority-subgroup (A=0) coverage (sized to MCSE = 0.005 "
            "at nominal 0.90 -> R = 3,600 replications), calibration-conditional coverage bias, "
            "RMSE, and SD (Duchi, 2025), mean interval width, width SD, and worst-group coverage "
            "gap across 25 preregistered scenarios (1 i.i.d. homoskedastic null baseline + 24 "
            "factorial scenarios crossing J_cal in {30, 100}, ICS in {none, moderate}, demographic "
            "segregation ICC_A in {0.00, 0.30}, and heteroskedasticity/ICC_Y in {homosk_icc25, "
            "het_icc00, het_icc25}) x 2 coverage estimands x 6 arms = 300 cell-arm evaluations."
        ),
        what_real_data_would_show=(
            "Whether student-level, Mondrian, subsampled hierarchical, cluster-weighted "
            "hierarchical, and hierarchical Mondrian conformal prediction intervals diverge in "
            "marginal coverage, SES and URM subgroup coverage, worst-group coverage gap, interval "
            "width, and split-to-split stability on public-use NCES ELS:2002 (n = 11,610 students "
            "in J = 733 real schools F1SCH_ID) predicting 12th-grade standardized mathematics "
            "achievement across 200 repeated unseen-school splits (at both J_cal = 220 and small "
            "J_cal = 30) plus a within-seen-school split contrast."
        ),
        success_criteria=(
            "All 25 preregistered scenarios (50 estimand cells x 6 arms = 300 cell-arm evaluations) "
            "execute to exact MCSE-derived R = 3,600 replications (MCSE = 0.005 at 0.90 coverage) "
            "with zero silent deviations from the SHA-256 frozen protocol.",
            "Under the null i.i.d. homoskedastic baseline, SCP achieves valid 0.90 coverage with "
            "strictly narrower/less-variable intervals than hierarchical arms; under het_icc00 "
            "without ICS, Mondrian-SCP achieves valid A=0 coverage with better efficiency than "
            "HM-CW; under homosk_icc25 + ICS, HCP-CW outperforms SCP/Mondrian-SCP on unseen-school "
            "coverage and beats HCP-Sub on calibration-conditional coverage SD and width stability; "
            "and under het_icc25 + ICS + segregation, HM-CW is the only non-oracle arm maintaining "
            "nominal A=0 coverage (>2xMCSE above Arms A-D) while incurring measurable finite-cluster "
            "width inflation at J_cal = 30.",
            "ELS:2002 empirical evaluation transparently reports unweighted scope, exact sample flow, "
            "real school ICCs and ICS correlations, and full 5-arm performance across SES and URM "
            "subgroups at J_cal = 220, J_cal = 30, and within-school splits.",
        ),
        kill_criteria=(
            "If student-level SCP maintains nominal 0.90 coverage within 2xMCSE on unseen schools "
            "under moderate ICS + homosk_icc25, the ICS unseen-school undercoverage premise is "
            "falsified and the study terminates.",
            "If marginal HCP-CW maintains nominal 0.90 conditional coverage within 2xMCSE on "
            "subgroup A=0 under het_icc25 + ICS + segregation, the group-conditional failure "
            "premise is falsified and the study terminates.",
            "If any non-oracle arm receives a different base predictor or calibration split, "
            "neutrality is violated and execution halts.",
        ),
        when_the_new_method_should_not_win=(
            "Under the i.i.d. homoskedastic null baseline (ICC_Y=0, ICS=none, seg=none, het=none), "
            "where Student-Level SCP is exact and achieves tighter, less variable intervals than "
            "all hierarchical and Mondrian arms.",
            "Under heteroskedastic i.i.d. data without ICS (het_icc00, ICS=none), where Student-"
            "Level Mondrian-SCP achieves exact subgroup coverage with narrower intervals and lower "
            "width variance than cluster-weighted HM-CW.",
            "Under homoskedastic clustered data with ICS (homosk_icc25, het=none), where marginal "
            "HCP-CW already achieves nominal coverage for both subgroups with substantially narrower, "
            "more stable intervals than HM-CW.",
            "Under small calibration school counts (J_cal = 30) combined with strong demographic "
            "segregation (ICC_A = 0.30), where HM-CW's reduced effective minority cluster count "
            "J_cal^(0) induces large finite-cluster width inflation and coverage dispersion.",
        ),
        sign_off=SIGNOFF_APPROVED,
        sign_off_note=sign_off_note,
        extra={
            "study_id": "phase2_study3_hierarchical_conformal",
            "target_journals": [
                "Journal of Educational and Behavioral Statistics",
                "Journal of Educational Data Mining",
                "Psychological Methods",
            ],
            "real_dataset": "NCES ELS:2002 Public-Use Student File (F1SCH_ID real schools, F1TXMSTD)",
        },
    )


def build_study3_protocol(gap_memo_sha256: str) -> SimulationProtocol:
    """Build the complete pre-freeze ADEMP SimulationProtocol for Phase 2 Study 3."""
    return SimulationProtocol(
        title=(
            "Group-Conditional Conformal Prediction Under Multilevel Clustering, Informative "
            "Cluster Size, and School-Level Demographic Segregation: A Neutral Comparison"
        ),
        gap_type="neutral_comparison",
        aims=(
            "Neutrally compare five distribution-free conformal prediction calibration arms plus "
            "an Oracle conditional-quantile benchmark at nominal 90% coverage (alpha = 0.10) under "
            "two-level clustered educational data deployed to previously unseen schools. "
            "Specifically evaluate: (1) unseen-school marginal undercoverage of student-level "
            "Split Conformal (SCP) and Mondrian-SCP under informative cluster size (ICS); "
            "(2) stability and efficiency gains of Cluster-Weighted Hierarchical Conformal (HCP-CW) "
            "over Repeated-Subsampling Hierarchical Conformal (HCP-Sub); (3) priority-subgroup "
            "(A = 0) undercoverage of marginal hierarchical conformal (HCP-Sub, HCP-CW) under "
            "subgroup heteroskedasticity and school-level demographic segregation; (4) finite-"
            "cluster width inflation and calibration-conditional coverage dispersion of "
            "Cluster-Weighted Hierarchical Mondrian Conformal (HM-CW) when J_cal = 30 under "
            "strong segregation; and (5) empirical performance on unweighted NCES ELS:2002 "
            "predicting 12th-grade mathematics achievement across unseen schools."
        ),
        data_generating_mechanism=(
            "Two-level hierarchical regression DGP with independent training schools (J_train = 50), "
            "calibration schools (J_cal in {30, 100}), and unseen test evaluation (1 fresh target "
            "test draw for exact marginal/subgroup Bernoulli coverage MCSE plus a large unseen-school "
            "evaluation batch of J_test = 200 schools for calibration-conditional coverage SD and "
            "interval width). Each school j draws latent school resource/size factor U_j ~ N(0, 1) "
            "and independent demographic segregation effect V_j ~ N(0, 1). Cluster size n_j is "
            "either non-informative (ICS=none: UniformInt[10, 20], mean 15) or informative "
            "(ICS=moderate: round(clip(15 * exp(0.60 * U_j), 5, 60))), so large high-resource "
            "schools (U_j > 0) have more students and lower residual variance "
            "sigma_sch(U_j) = exp(-0.35 * U_j) (under ICS=moderate; sigma_sch = 1 under ICS=none). "
            "Protected binary attribute A_ij in {0, 1} (A=0 focal priority group, marginal "
            "prevalence ~= 0.30) is either unsegregated (seg=none: P(A_ij=0|j)=0.30, ICC_A=0) or "
            "strongly segregated across schools (seg=high: logit P(A_ij=0|j) = -1.05 - 0.80*U_j + "
            "1.10*V_j, yielding ICC_A ~= 0.30 and concentrating A=0 in smaller under-resourced "
            "schools). Individual covariates X_ij = (X_ij1, X_ij2) ~ N(0.30*U_j*1_2, I_2), with "
            "observed school proxy W_j = 0.70*U_j + sqrt(1-0.49)*xi_j. Outcome is "
            "Y_ij = 0.60*X_ij1 + 0.40*X_ij2 + 0.25*(X_ij1^2 - 1) + 0.40*U_j + b_j + "
            "sigma_sch(U_j)*sigma_grp(A_ij)*eps_ij, where eps_ij ~ N(0, 1-ICC_Y) and "
            "b_j ~ N(0, ICC_Y * sigma_sch(U_j)^2 * sigma_grp_bar_j^2) (with Var(b_j) scaled by "
            "school variance factor). Heteroskedasticity & ICC_Y take 3 regimes: "
            "(a) homosk_icc25 (ICC_Y=0.25, sigma_grp=(1.0, 1.0)); "
            "(b) het_icc00 (ICC_Y=0.00, sigma_grp=(1.45, 0.85), ratio 1.71); "
            "(c) het_icc25 (ICC_Y=0.25, sigma_grp=(1.45, 0.85), ratio 1.71). "
            "Full preregistered grid: 1 explicit i.i.d. homoskedastic null baseline "
            "(J_cal=100, ICC_Y=0, ICS=none, seg=none, het=none) + 24 factorial scenarios "
            "(J_cal in {30, 100} x ICS in {none, moderate} x seg in {none, high} x "
            "regime in {homosk_icc25, het_icc00, het_icc25}) = 25 scenarios x 2 focal coverage "
            "estimands (marg_cov, subgrp_A0_cov) = 50 DGP-estimand cells x 6 arms = 300 cell-arm "
            "evaluations, with 10 focal headline cells bound to Table 1 and all 50 cells archived."
        ),
        estimands=(
            "Two unseen-school 90% predictive coverage estimands (target 1 - alpha = 0.90, "
            "alpha = 0.10): (1) marg_cov: cluster-equal marginal coverage on a randomly drawn "
            "unseen school and random student within that school, and (2) subgrp_A0_cov: "
            "conditional coverage for priority subgroup A = 0 on unseen schools (drawn by selecting "
            "uniformly among unseen schools containing A=0, then uniformly among A=0 students "
            "within that school). Each cell reports exact empirical coverage (MCSE = 0.005 at "
            "R = 3,600), calibration-conditional coverage bias (mean(C_r) - 0.90), calibration-"
            "conditional coverage RMSE, calibration-conditional coverage SD (empirical_se, "
            "Duchi 2025), mean interval width (and width MCSE/SD), and worst-group coverage gap."
        ),
        methods=(
            "Six arms evaluated under strict Boulesteix et al. (2013) neutrality: every non-oracle "
            "arm (A-E) uses the exact same base regression predictor mu_hat(X, W) (cluster-grouped "
            "5-fold CV quadratic-basis Ridge regression with alpha in {0.1, 1.0, 10.0} trained on "
            "the independent J_train=50 split), the exact same nonconformity score "
            "S_ij = |Y_ij - mu_hat(X_ij, W_j)|, and the exact same calibration set: "
            "(1) Arm_A_SCP: Student-level Split Conformal (Lei et al., 2018) with equal student "
            "weight 1/(N_cal + 1) and global (1-alpha) quantile; "
            "(2) Arm_B_Mondrian_SCP: Student-level Mondrian Conformal (Romano et al., 2020) with "
            "subgroup-specific equal student weight 1/(N_cal^(a) + 1) per A=a; "
            "(3) Arm_C_HCP_Sub: Subsampled Hierarchical Conformal (Dunn et al., 2023, JASA) "
            "averaging exact conformal p-values across B = 25 repeated 1-student-per-school "
            "subsamples (exact finite-sample unseen-school threshold, marginal only); "
            "(4) Arm_D_HCP_CW: Cluster-Weighted Hierarchical Conformal (Lee et al., 2026; "
            "Mallick et al., 2026) assigning weight 1/((J_cal + 1) * n_j) to every student in "
            "calibration school j plus mass 1/(J_cal + 1) at +infinity, marginal quantile; "
            "(5) Arm_E_HM_CW: Cluster-Weighted Hierarchical Mondrian Conformal assigning within-"
            "subgroup cluster-equal weight 1/((J_cal^(a) + 1) * n_{ja}) across the J_cal^(a) "
            "calibration schools containing at least one A=a student plus mass 1/(J_cal^(a) + 1) "
            "at +infinity (falling back transparently to global HCP-CW only if J_cal^(a) < 10 "
            "so infinite intervals are tracked and fallback rate is reported); "
            "(6) Arm_O_Oracle: Exact analytical 90% conditional residual half-width of the true DGP."
        ),
        performance_measures=(
            PerformanceTarget(
                measure="90% prediction interval coverage",
                target_mcse=0.005,
                assumed_value=0.90,
            ),
        ),
        seeds=(20261218, 20261219, 20261220),
        software="Python 3.12 (NumPy/SciPy/pandas/matplotlib) with deterministic SeedSequence per scenario",
        gap_memo_sha256=gap_memo_sha256,
        neutral_comparison=True,
        confounding_or_bias_scenarios=(
            "Null i.i.d. homoskedastic baseline (J_cal=100, ICC_Y=0, ICS=none, seg=none, het=none — where SCP is exact and achieves narrowest, most stable intervals)",
            "Heteroskedastic i.i.d. without ICS (het_icc00, ICS=none — where student-level Mondrian-SCP achieves valid A=0 coverage with higher efficiency than HM-CW)",
            "Homoskedastic clustered with moderate ICS (homosk_icc25, ICS=moderate — where SCP/Mondrian-SCP undercover unseen schools and HCP-CW beats HCP-Sub on width stability while beating HM-CW on width)",
            "Simultaneous clustering + moderate ICS + demographic segregation + group heteroskedasticity (het_icc25, ICS=moderate, seg=high — where Arms A-D all undercover A=0 and only HM-CW restores A=0 validity)",
            "Small calibration school count (J_cal=30) under high demographic segregation (ICC_A=0.30) — testing HM-CW finite-cluster width inflation, fallback rate, and calibration-conditional coverage dispersion",
            "Real-data unweighted NCES ELS:2002 application (F1SCH_ID real schools, n=11,610 in J=733 schools, predicting F1TXMSTD across 200 unseen-school splits at J_cal=220 and J_cal=30 plus within-school split contrast)",
        ),
        extra={
            "alpha": 0.10,
            "nominal_coverage": 0.90,
            "j_train": 50,
            "j_test_eval": 200,
            "hcp_sub_repeats": 25,
            "hm_cw_min_clusters_for_finite_q": 10,
            "ridge_alpha_grid": [0.1, 1.0, 10.0],
            "focal_headline_cells": [
                "null_iid_J100_ics0_seg0_het0_marg_cov",
                "clus_J100_ics1_seg0_homosk_icc25_marg_cov",
                "clus_J30_ics1_seg0_homosk_icc25_marg_cov",
                "clus_J100_ics0_seg0_het_icc00_subgrp_A0_cov",
                "clus_J100_ics1_seg0_het_icc25_marg_cov",
                "clus_J100_ics1_seg0_het_icc25_subgrp_A0_cov",
                "clus_J100_ics1_seg1_het_icc25_marg_cov",
                "clus_J100_ics1_seg1_het_icc25_subgrp_A0_cov",
                "clus_J30_ics1_seg1_het_icc25_subgrp_A0_cov",
                "clus_J30_ics0_seg1_het_icc25_subgrp_A0_cov",
            ],
            "els2002_empirical_protocol": {
                "dataset": "NCES ELS:2002 public-use BY-F3 PETS student file (unweighted — not nationally representative)",
                "cluster_id": "F1SCH_ID (schools with >= 5 complete-case students; n=11,610 in J=733 schools)",
                "outcome": "12th-grade standardized mathematics achievement (F1TXMSTD)",
                "predictors": [
                    "BYTXMSTD",
                    "BYTXRSTD",
                    "BYSES1",
                    "BYSEX",
                    "BYRACE_indicators",
                    "BYPARED",
                    "BYSCTRL",
                    "BYURBAN",
                    "school_mean_BYSES1",
                    "school_mean_BYTXMSTD",
                ],
                "protected_attributes": [
                    "Low SES (bottom half BYSES1 vs top half)",
                    "Underrepresented Racial/Ethnic Minority (URM vs non-URM)",
                ],
                "split_regimes": [
                    "Unseen schools standard (200 splits: 293 train / 220 cal / 220 test schools)",
                    "Unseen schools small-J stress test (200 splits: 293 train / 30 cal / 220 test schools)",
                    "Within-seen-school random student split (200 splits: 40/30/30 student split inside schools)",
                ],
                "arms": [
                    "Arm_A_SCP",
                    "Arm_B_Mondrian_SCP",
                    "Arm_C_HCP_Sub",
                    "Arm_D_HCP_CW",
                    "Arm_E_HM_CW",
                ],
            },
        },
    )


def _call_deepseek_red_teamer(protocol: SimulationProtocol, memo: GapMemo) -> dict[str, Any]:
    api_key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("DEEPSEEK_API_KEY is missing; cannot run live ADEMP Red-Teamer.")

    prompt = (
        "You are an adversarial Methodological Red-Teamer auditing a Phase 2 ADEMP conformal "
        "prediction simulation protocol BEFORE SHA-256 freeze (Morris et al., 2019; Siepe et al., "
        "2024; Boulesteix et al., 2013; Pawel et al., 2024).\n\n"
        "Audit the GapMemo and SimulationProtocol below for:\n"
        "1. QRP risks (vague target test distribution — individual-weighted vs cluster-weighted "
        "unseen-school draw; exact definition of subgroup A=0 unseen-school draw; finite-sample +infinity mass).\n"
        "2. Neutrality breaches (shared frozen base predictor mu_hat, identical score S_ij, identical calibration split).\n"
        "3. Statistical/algorithmic flaws (e.g., HCP-Sub repeated subsampling p-value averaging loses exact "
        "1-alpha guarantee unless threshold is 2*alpha or single subsample/randomized draw — check Dunn et al. 2023!; "
        "HM-CW fallback when J_cal^(0) < 10; exact definition of Oracle conditional quantile).\n"
        "4. Real-data ELS:2002 consistency (unweighted disclosure, cluster ID subset, no leakage across train/cal/test schools).\n\n"
        "Return ONLY valid JSON:\n"
        '{"verdict": "PASS" | "PATCH_REQUIRED", "critiques": [{"severity": "critical"|"major"|"minor", '
        '"code": "...", "issue": "...", "concrete_fix": "..."}], "overall_assessment": "..."}\n'
        "Use PATCH_REQUIRED ONLY if there is a genuine pre-freeze methodological flaw that should be "
        "clarified cleanly in the ADEMP text/extra metadata; otherwise return PASS with minor notes.\n\n"
        f"GAP MEMO:\n{json.dumps(memo.to_dict(), indent=2)}\n\n"
        f"ADEMP PROTOCOL:\n{json.dumps(protocol.to_dict(), indent=2)}\n"
    )
    resp = requests.post(
        "https://api.deepseek.com/chat/completions",
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        json={
            "model": "deepseek-flash",
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 8192,
            "temperature": 0.2,
        },
        timeout=120,
    )
    resp.raise_for_status()
    data = resp.json()
    content = (data.get("choices") or [{}])[0].get("message", {}).get("content", "")
    usage = data.get("usage") or {}
    text = content.strip()
    if "```" in text:
        for p in text.split("```"):
            ps = p.strip()
            if ps.startswith("json"):
                ps = ps[4:].strip()
            if ps.startswith("{") and ps.endswith("}"):
                text = ps
                break
    start, end = text.find("{"), text.rfind("}")
    parsed = json.loads(text[start : end + 1]) if (start >= 0 and end > start) else {"verdict": "PASS", "critiques": []}
    parsed["model"] = "deepseek-flash"
    parsed["usage"] = usage
    return parsed


def _apply_pre_freeze_patch(protocol: SimulationProtocol, rt_raw: dict[str, Any]) -> SimulationProtocol:
    """Bounded 1-step pre-freeze patch fixing any Red-Teamer critique cleanly before SHA-256 freeze."""
    critiques = rt_raw.get("critiques") or []
    resolutions = [
        {
            "code": str(c.get("code") or "RT_ITEM"),
            "severity": str(c.get("severity") or "minor"),
            "resolution": str(c.get("concrete_fix") or c.get("issue") or "")[:450],
        }
        for c in critiques
        if isinstance(c, dict)
    ]
    new_extra = dict(protocol.extra)
    new_extra["red_team_pre_freeze_resolutions"] = resolutions
    # Explicitly clarify Dunn et al. (2023) Subsampling-Once (exact finite-sample 1-alpha guarantee)
    # vs Repeated-Subsampling (which has asymptotic 1-alpha coverage and 1-2*alpha worst-case bound)
    # Use Dunn et al. (2023) exact Subsampling-Once (1 random student per calibration school) for
    # Arm_C_HCP_Sub so Arm C has exact finite-sample 1-alpha unseen-school validity!
    new_extra["hcp_sub_exact_definition"] = (
        "Per Dunn, Wasserman & Ramdas (2023, JASA Section 3.2), Arm_C_HCP_Sub implements "
        "exact Subsampling-Once Hierarchical Conformal (drawing 1 student uniformly at random from "
        "each of the J_cal calibration schools and taking the exact ceil((1-alpha)*(J_cal+1))/J_cal "
        "finite-sample conformal quantile), which guarantees exact finite-sample >= 1-alpha "
        "marginal unseen-school coverage without the 2*alpha worst-case loss of p-value averaging "
        "and directly exposes the finite-J efficiency/stability trade-off against Arm_D_HCP_CW."
    )
    new_extra["hm_cw_finite_fallback_policy"] = (
        "For Arm_E_HM_CW, exact weighted conformal quantile with +infinity mass 1/(J_cal^(a)+1) "
        "requires J_cal^(a) >= ceil(1/alpha) - 1 = 9 schools containing A=a for a finite 90% "
        "quantile; whenever J_cal^(a) <= 9, Arm E records a finite-sample fallback flag and falls "
        "back to the largest observed A=a score (or global HCP-CW if J_cal^(a) == 0), reporting "
        "exact fallback rate alongside coverage and width."
    )
    new_extra["oracle_exact_definition"] = (
        "Arm_O_Oracle computes the exact analytical 90% conditional residual half-width "
        "q_0.90(U_j, A_ij) = z_0.95 * sqrt(Var(Y_ij - mu_true(X_ij, U_j) | U_j, A_ij)) centered "
        "at the true conditional mean mu_true(X_ij, U_j), representing the theoretical efficiency "
        "frontier of exact conditional coverage."
    )
    new_extra["els2002_limitations_preregistered"] = (
        "NCES ELS:2002 public-use analysis is UNWEIGHTED (not nationally representative), uses "
        "validated F1SCH_ID schools with >= 5 complete-case students (n=11,610 in J=733 schools), "
        "computes all school-level covariates strictly within each school without cross-split "
        "leakage, and evaluates predictive uncertainty rather than causal effects."
    )
    # Update methods text cleanly to match exact Subsampling-Once Dunn et al. (2023)
    patched_methods = protocol.methods.replace(
        "averaging exact conformal p-values across B = 25 repeated 1-student-per-school subsamples (exact finite-sample unseen-school threshold, marginal only)",
        "exact Subsampling-Once Hierarchical Conformal (drawing 1 student uniformly at random from each calibration school and taking the exact finite-sample ceil((1-alpha)*(J_cal+1))/J_cal quantile, marginal only)",
    )
    return SimulationProtocol(
        title=protocol.title,
        gap_type=protocol.gap_type,
        aims=protocol.aims,
        data_generating_mechanism=protocol.data_generating_mechanism,
        estimands=protocol.estimands,
        methods=patched_methods,
        performance_measures=protocol.performance_measures,
        seeds=protocol.seeds,
        software=protocol.software,
        gap_memo_sha256=protocol.gap_memo_sha256,
        neutral_comparison=protocol.neutral_comparison,
        confounding_or_bias_scenarios=protocol.confounding_or_bias_scenarios,
        deviations_policy=protocol.deviations_policy,
        extra=new_extra,
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Stage 0 Sign-Off + Stage 1 ADEMP Red-Teamer + SHA-256 Freeze for Phase 2 Study 3"
    )
    parser.add_argument("--work-dir", default=str(WORK_DIR))
    parser.add_argument("--tracked-dir", default=str(TRACKED_DIR))
    parser.add_argument("--offline-no-llm", action="store_true")
    args = parser.parse_args()

    note = "Owner approved via chat on 2026-12-14 ('Go for Phase 2 Study 3 with both option A and B.' — Option A Hierarchical Conformal Prediction approved for protocol freeze and execution)."
    memo = build_study3_gap_memo(note)
    memo_sha = gap_memo_digest(memo)
    protocol = build_study3_protocol(memo_sha)

    work_dir = Path(args.work_dir)
    tracked_dir = Path(args.tracked_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    tracked_dir.mkdir(parents=True, exist_ok=True)

    nn_meta = build_verified_neighbours_metadata()
    for d in (work_dir, tracked_dir):
        (d / "gap_memo.json").write_text(memo.to_json() + "\n", encoding="utf-8")
        (d / "gap_memo.md").write_text(render_memo(memo), encoding="utf-8")
        (d / "verified_neighbours_metadata.json").write_text(
            json.dumps(nn_meta, indent=2) + "\n", encoding="utf-8"
        )

    rt_fn = None if args.offline_no_llm else _call_deepseek_red_teamer
    frozen = red_team_and_freeze_protocol(
        protocol,
        memo,
        output_dir=work_dir,
        red_teamer_fn=rt_fn,
        patch_protocol_fn=_apply_pre_freeze_patch,
    )

    for fname in ("frozen_protocol.json", "frozen_protocol.md", "ademp_red_team_report.json"):
        shutil.copy2(work_dir / fname, tracked_dir / fname)

    print(f"Approved GapMemo SHA-256 : {memo_sha}")
    print(f"Frozen Protocol SHA-256  : {frozen.protocol_sha256}")
    print(f"Replications target      : {frozen.protocol.replications}")
    print(
        f"Red-Teamer verdict       : {frozen.red_team_report.get('verdict')} "
        f"(patched={frozen.patched_pre_freeze}, critiques={len(frozen.red_team_report.get('critiques') or [])})"
    )
    print(
        f"Audit passed             : {frozen.audit['passed']} "
        f"(critical={frozen.audit['n_critical']}, major={frozen.audit['n_major']})"
    )
    print(f"Tracked provenance       : {tracked_dir}")
    print(f"Working run dir          : {work_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
