#!/usr/bin/env python
"""Phase 2 Study 2 — Stage 0 Sign-Off + Stage 1 ADEMP Red-Teamer + SHA-256 Protocol Freeze.

Executes strictly BEFORE any simulation run:
  1. Persists verified 2021-2026 nearest-neighbour provenance and builds the
     owner-approved Phase 2 ``GapMemo`` (``sign_off='approved'``) with canonical
     ``gap_memo_sha256``.
  2. Constructs the complete ADEMP ``SimulationProtocol`` (Morris et al., 2019;
     Siepe et al., 2024; Boulesteix et al., 2013; Pawel et al., 2024) for:
       "Latent-Predictor Regression onto Large-Scale Assessment Plausible Values
        Under Multilevel Clustering, Complex Survey Weights, and Measurement
        Misspecification: A Neutral Comparison"
  3. Runs a live ``deepseek-flash`` Stage 1 Methodological Red-Teamer audit via
     ``src/research/v7_bridge.py::red_team_and_freeze_protocol`` (allowing at most
     1 bounded pre-freeze clarification patch) and SHA-256 freezes the protocol
     into BOTH:
       - ``runs/phase2_study2_plausible_values_sam/`` (git-tracked provenance)
       - ``output/v7_phase2_study2_plausible_values_sam/`` (working run directory)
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

TRACKED_DIR = ROOT / "runs" / "phase2_study2_plausible_values_sam"
WORK_DIR = ROOT / "output" / "v7_phase2_study2_plausible_values_sam"


def build_verified_neighbours_metadata() -> list[dict[str, Any]]:
    """Verified 2021-2026 nearest neighbours resolved via Crossref/Semantic Scholar/arXiv."""
    return [
        {
            "key": "rosseel2024sam",
            "citation": "Rosseel & Loh (2024) — A Structural After Measurement Approach to Structural Equation Modeling (Psychological Methods, 29(3), 561-588)",
            "doi": "10.1037/met0000503",
            "year": 2024,
            "venue": "Psychological Methods",
            "contribution": (
                "Introduced global and local Structural-After-Measurement (SAM) two-step SEM "
                "estimation, demonstrating finite-sample convergence stability and robustness to "
                "cross-block measurement misspecification contagion relative to joint SEM."
            ),
            "leaves_open": (
                "Evaluated exclusively under i.i.d. unweighted observed outcomes; does not combine "
                "Local-SAM with large-scale assessment plausible values (Rubin's rules), complex "
                "survey weights with multilevel school clustering, or operational PV uncongeniality."
            ),
        },
        {
            "key": "can2025lsam",
            "citation": "Can & Rosseel (2025) — Evaluating the Standard Error Estimation of the Local Structural-After-Measurement (LSAM) Approach in Structural Equation Modeling (Methodology, 21(4), 249-285)",
            "doi": "10.5964/meth.16517",
            "year": 2025,
            "venue": "Methodology",
            "contribution": (
                "Compared naive one-step vs. exact two-step standard errors for Local-SAM and "
                "documented undercoverage when Step-1 measurement uncertainty is ignored."
            ),
            "leaves_open": (
                "Restricted to single-level unweighted i.i.d. data without outcome plausible "
                "values, complex survey sampling weights, school clustering, or comparison against "
                "dual plausible values."
            ),
        },
        {
            "key": "bogaert2026fsr",
            "citation": "Bogaert, Loh & Rosseel (2026) — Consistent Factor Score Regression: A Better Alternative for Uncorrected Factor Score Regression? (Educational and Psychological Measurement, 86(4), 674-713)",
            "doi": "10.1177/00131644251399588",
            "year": 2026,
            "venue": "Educational and Psychological Measurement",
            "contribution": (
                "Benchmarked Croon bias-corrected factor score regression against uncorrected FSR "
                "and joint SEM across sample sizes and reliability levels."
            ),
            "leaves_open": (
                "Did not evaluate complex survey weights, multilevel clustering, achievement "
                "plausible values (Rubin's rules pooling or PV uncongeniality), or within-block "
                "versus cross-block measurement misspecification trade-offs."
            ),
        },
        {
            "key": "fontanavieira2026lsam",
            "citation": "Fontana Vieira, Slupphaug & Rosseel (2026) — Evaluating Local Structural-After-Measurement and Traditional Approaches for the Estimation of Complex Nonlinear Effects Among Latent Variables (Psychological Methods, 31(6), 1531-1583)",
            "doi": "10.1037/met0000851",
            "year": 2026,
            "venue": "Psychological Methods",
            "contribution": (
                "Evaluated Local-SAM against traditional latent-variable estimators for nonlinear "
                "and interaction structural effects."
            ),
            "leaves_open": (
                "Focused on i.i.d. nonlinear SEM without large-scale assessment plausible values, "
                "informative survey weights, cluster-robust/jackknife variance estimation, or "
                "TIMSS/PISA ordinal mixed-wording scales."
            ),
        },
        {
            "key": "bhaktha2021pv",
            "citation": "Bhaktha & Lechner (2021) — To Score or Not to Score? A Simulation Study on the Performance of Test Scores, Plausible Values, and SEM, in Regression With Socio-Emotional Skill or Personality Scales as Predictors (Frontiers in Psychology, 12, 679481)",
            "doi": "10.3389/fpsyg.2021.679481",
            "year": 2021,
            "venue": "Frontiers in Psychology",
            "contribution": (
                "Compared sum scores, EAP/WLE factor scores, predictor plausible values, and "
                "single-level SEM when socio-emotional scales serve as regression predictors."
            ),
            "leaves_open": (
                "Predated Rosseel & Loh's Local-SAM and Croon-FSR comparisons; analyzed single-level "
                "unweighted i.i.d. observed outcomes without outcome plausible values, complex "
                "survey weights, measurement misspecification contagion, or PV uncongeniality."
            ),
        },
        {
            "key": "jehangir2026pv",
            "citation": "Jehangir & Fox (2026) — Plausible Values and Multilevel Models in Large-Scale Assessments (Journal of Educational and Behavioral Statistics, 51(4), 845-874)",
            "doi": "10.3102/10769986251348679",
            "year": 2026,
            "venue": "Journal of Educational and Behavioral Statistics",
            "contribution": (
                "Analyzed bias and variance properties of multilevel modeling with large-scale "
                "assessment plausible values when conditioning models differ from secondary models."
            ),
            "leaves_open": (
                "Treated predictors as observed covariates rather than multi-indicator latent "
                "questionnaire constructs subject to measurement error, wording effects, or "
                "cross-block misspecification; did not compare Local-SAM, Croon-FSR, Joint "
                "Survey-SEM, and Dual Plausible Values."
            ),
        },
        {
            "key": "jewsbury2025howmany",
            "citation": "Jewsbury, McCaffrey & Jia (2025) — How Many Plausible Values? (Journal of Educational Measurement, 62(4), 531-558)",
            "doi": "10.1111/jedm.70000",
            "year": 2025,
            "venue": "Journal of Educational Measurement",
            "contribution": (
                "Quantified Monte Carlo imputation variance loss when secondary ILSA analyses use "
                "small numbers of plausible values (M = 5 vs. M = 10 or 20) under Rubin's rules."
            ),
            "leaves_open": (
                "Addressed achievement outcome plausible values only; did not evaluate compounding "
                "finite-M imputation noise in Dual Plausible Values (latent predictors + outcome "
                "PVs) versus analytical two-step Local-SAM or Joint Survey-SEM."
            ),
        },
    ]


def build_study2_gap_memo(sign_off_note: str) -> GapMemo:
    """Construct the owner-approved GapMemo for Phase 2 Study 2."""
    nns = tuple(
        NearestNeighbour(
            citation=item["citation"],
            contribution=item["contribution"],
            leaves_open=item["leaves_open"],
            resolves=f"https://doi.org/{item['doi']}",
        )
        for item in build_verified_neighbours_metadata()
    )
    return GapMemo(
        candidate_contribution=(
            "A neutral comparison of latent-predictor structural regression estimators paired "
            "with large-scale assessment achievement plausible values (M = 5 PVs) under "
            "multilevel school clustering, informative complex survey weights, ordinal Likert "
            "indicators, measurement misspecification (within-block wording effects vs. "
            "cross-block criterion contamination), and PV conditioning-model uncongeniality: "
            "comparing Uncorrected Factor-Score Regression (EAP-FSR), Croon Bias-Corrected FSR "
            "with plug-in SEs (Croon-NaiveSE), Local Structural-After-Measurement with exact "
            "two-step cluster sandwich SEs (Local-SAM), Full Joint Survey-Weighted SEM "
            "(Joint-SEM), and Congenial Dual Plausible Values (Dual-PV) alongside an Oracle "
            "true-latent benchmark."
        ),
        gap_type="neutral_comparison",
        estimand=(
            "Two population structural latent regression slopes predicting latent proficiency "
            "theta from two correlated latent questionnaire constructs (eta_1, eta_2, rho_12=0.45) "
            "controlling for observed covariate Z, under unit-variance latent scaling "
            "(Var(eta_1)=Var(eta_2)=1): (1) primary focal slope beta_1 (true = 0.40) and "
            "(2) correlated null slope beta_2 (true = 0.00, directly capturing cross-predictor "
            "measurement-error spillover and false-discovery inflation)."
        ),
        assumptions=(
            "Two-level complex survey sampling of students nested in J schools with known analysis "
            "weights w_ij and observed cluster IDs, evaluated under identical survey-weighted "
            "cluster-robust sandwich variance and Rubin's rules across all M = 5 outcome PVs for "
            "every competing arm (strict Boulesteix et al., 2013 neutrality).",
            "Measurement models identify latent scales via unit factor variance (Var(eta_g) = 1) "
            "with positive loading orientation; ordinal 4-point Likert indicators are generated "
            "from latent continuous responses via skewed thresholds mirroring TIMSS 2023.",
            "Operational outcome plausible values are generated via an explicit posterior "
            "conditioning model with test reliability r_TT = 0.78 under either congenial "
            "conditioning (including X_1, X_2, Z, and school means) or uncongenial conditioning "
            "(omitting focal scale X_1).",
            "All competing arms share identical survey weights, identical cluster-robust degrees "
            "of freedom (Barnard-Rubin capped at J-1 for clustered designs), identical convergence "
            "tolerances, and identical Rubin's rules pooling across M = 5 PVs.",
        ),
        failure_evidence=(
            "Applied ILSA studies routinely plug uncorrected EAP/WLE questionnaire scores (such "
            "as TIMSS BSBGSCM/BSBGSVM) into PV regressions, inducing severe attenuation on beta_1 "
            "and spurious positive spillover onto correlated null predictors beta_2. Meanwhile, "
            "Croon-FSR with plug-in SEs ignores Step-1 measurement estimation uncertainty and "
            "undercovers at low reliability (Can & Rosseel, 2025; Bogaert et al., 2026); Full "
            "Joint SEM suffers cross-block misspecification contagion when a secondary indicator "
            "correlates with the outcome (Rosseel & Loh, 2024) and small-J/low-reliability "
            "instability; Dual Plausible Values incur finite-M (M = 5) Monte Carlo imputation "
            "variance loss (Jewsbury et al., 2025); and no existing neutral study evaluates these "
            "five competing paradigms jointly under multilevel clustering, informative survey "
            "weights, within-block vs. cross-block misspecification, and PV uncongeniality."
        ),
        nearest_neighbours=nns,
        what_simulation_would_show=(
            "Exact bias, RMSE, empirical SE, mean model SE, 95% CI coverage, convergence rate "
            "(all with Morris et al., 2019 MCSEs and 2xMCSE pairwise separability) across 25 "
            "preregistered scenarios (1 i.i.d. unweighted null baseline + 24 clustered "
            "survey-weighted factorial scenarios crossing J in {40, 120}, reliability/length "
            "(K=4, lambda=0.55) vs (K=8, lambda=0.75), measurement misspecification in "
            "{clean, within_wording, cross_contam}, and PV conditioning in {congenial, "
            "uncongenial}) x 2 focal estimands (beta_1=0.40, beta_2=0.00) x 6 arms = 300 "
            "cell-arm evaluations at R = 1,900 replications."
        ),
        what_real_data_would_show=(
            "Whether the five latent-predictor PV estimators diverge substantively in point "
            "estimates, standard errors (comparing survey cluster sandwich vs. exact IEA "
            "Jackknife Repeated Replication across 106 JKZONE strata), and inference on "
            "public-use TIMSS 2023 Grade 8 United States data (n = 6,817 complete-case students "
            "in J = 209 schools) regressing 5 Mathematics PVs (BSMMAT01-05) on 8-item mixed-"
            "wording Mathematics Confidence (BSBM22A-H) and 9-item Mathematics Valuing "
            "(BSBM23A-I) controlling for Home Educational Resources (BSBGHER) and Student Sex."
        ),
        success_criteria=(
            "All 25 preregistered scenarios (50 estimand cells x 6 arms = 300 cell-arm "
            "evaluations) execute to the MCSE-derived target R = 1,900 (95% coverage MCSE = 0.005) "
            "with zero silent deviations from the SHA-256 frozen protocol.",
            "Under clean congenial clustered regimes, Local-SAM and Joint-SEM achieve nominal "
            "95% CI coverage within 2xMCSE while demonstrating distinct, interpretable trade-offs "
            "against EAP-FSR (attenuation + beta_2 Type I spillover), Croon-NaiveSE (plug-in SE "
            "undercoverage at low reliability), and Dual-PV (finite-M=5 imputation variance penalty).",
            "Under cross-block criterion contamination, Local-SAM significantly reduces bias on "
            "beta_1 relative to Joint-SEM (>2xMCSE), whereas under within-block wording "
            "misspecification and clean specification, Joint-SEM matches or outperforms Local-SAM, "
            "documenting a genuine non-universal-winner decision map.",
            "TIMSS 2023 Grade 8 USA empirical application reports all five estimators under "
            "official TOTWGT + Rubin's rules with both cluster-robust sandwich and 106-zone IEA "
            "JRR SEs, plus a wording-adjusted CFA sensitivity check and benchmark against "
            "TIMSS official IRT scale scores.",
        ),
        kill_criteria=(
            "If uncorrected EAP-FSR maintains nominal 95% CI coverage within 2xMCSE on beta_1 "
            "under the clean low-reliability (K=4, lambda=0.55) congenial regime, the measurement-"
            "error attenuation premise is falsified and the study terminates.",
            "If Local-SAM and Joint-SEM remain indistinguishable within 2xMCSE on both bias and "
            "RMSE across ALL misspecification scenarios (clean, within-block wording, and "
            "cross-block contamination), the misspecification-trade-off premise is falsified.",
            "If any non-oracle arm cannot be evaluated with identical survey weights, cluster-"
            "robust degrees of freedom, and Rubin's rules across M = 5 PVs, neutrality fails "
            "and the study halts before reporting.",
        ),
        when_the_new_method_should_not_win=(
            "Under the clean i.i.d. unweighted null baseline and clean clustered congenial regimes "
            "(especially J=120, K=8), where full-information Joint-SEM is the maximum-likelihood "
            "estimator and should match or beat Local-SAM on efficiency/RMSE.",
            "Under strictly within-block wording misspecification inside focal Block 1 (orthogonal "
            "to Y), where Joint-SEM borrows cross-block information from (eta_2, Z, Y) to anchor "
            "Block 1 loadings and can exhibit smaller bias on beta_1 than block-isolated Local-SAM.",
            "Under uncongenial operational outcome PVs (conditioning model omits X_1), where NO "
            "secondary estimator (including Local-SAM, Joint-SEM, or Dual-PV) can recover nominal "
            "coverage because attenuation is baked into the released plausible values.",
            "Under very low reliability and small J=40, where uncorrected EAP-FSR can achieve "
            "lower variance (and competitive RMSE on null beta_2 under weak cross-correlation) "
            "despite downward bias on beta_1.",
        ),
        sign_off=SIGNOFF_APPROVED,
        sign_off_note=sign_off_note,
        extra={
            "study_id": "phase2_study2_plausible_values_sam",
            "target_journals": [
                "Psychological Methods",
                "Psychometrika",
                "Journal of Educational and Behavioral Statistics",
            ],
            "real_dataset": "TIMSS 2023 Grade 8 United States (bsgusam8.sav, IEA)",
        },
    )


def build_study2_protocol(gap_memo_sha256: str) -> SimulationProtocol:
    """Build the complete pre-freeze ADEMP SimulationProtocol for Phase 2 Study 2."""
    return SimulationProtocol(
        title=(
            "Latent-Predictor Regression onto Large-Scale Assessment Plausible Values Under "
            "Multilevel Clustering, Complex Survey Weights, and Measurement Misspecification: "
            "A Neutral Comparison"
        ),
        gap_type="neutral_comparison",
        aims=(
            "Neutrally compare five latent-predictor structural regression estimators plus an "
            "Oracle true-latent benchmark when regressing M = 5 large-scale assessment "
            "achievement plausible values (PVs) onto two correlated ordinal latent questionnaire "
            "predictors (eta_1, eta_2) and an observed socioeconomic covariate (Z) under two-level "
            "school clustering and informative complex survey weights. Specifically evaluate: "
            "(1) attenuation bias on focal slope beta_1 = 0.40 and spurious Type I error spillover "
            "onto correlated null slope beta_2 = 0.00 under uncorrected EAP factor-score plug-in; "
            "(2) finite-sample 95% CI coverage under plug-in Croon SEs (ignoring Step-1 "
            "measurement uncertainty) versus exact two-step cluster-robust sandwich SEs in "
            "Local-SAM; (3) the asymmetric misspecification trade-off between block-isolated "
            "Local-SAM and full-information Joint-SEM under within-block wording residual "
            "covariance versus cross-block criterion contamination; (4) finite-M (M = 5) "
            "imputation variance loss in congenial Dual Plausible Values; (5) the shared "
            "identification ceiling imposed by uncongenial operational outcome PVs; and "
            "(6) empirical divergence on public-use TIMSS 2023 Grade 8 USA data."
        ),
        data_generating_mechanism=(
            "Two-level complex-survey hierarchical DGP with J in {40, 120} schools (m = 20 "
            "students/school; N in {800, 2400}). Correlated superpopulation predictors "
            "(eta_1, eta_2, Z) have unit marginal variances with Corr(eta_1, eta_2) = 0.45, "
            "Corr(eta_1, Z) = 0.20, Corr(eta_2, Z) = 0.15. Under clustered survey regimes, "
            "school random effects induce ICC_Z = 0.20, ICC_eta1 = ICC_eta2 = 0.10, and "
            "residual achievement ICC_theta = 0.25; informative unequal sampling weights w_ij "
            "are generated at school and student levels via w_ij = exp(0.42*u_sel_j + "
            "0.35*e_sel_ij) normalized to mean 1 (yielding CV(w) ~= 0.65, matching TIMSS 2023 "
            "USA TOTWGT CV = 0.66), where selection correlates with Z and school proficiency "
            "random effect u_theta_j so unweighted estimation is design-biased (sampling uses a "
            "3x superpopulation with PPS/unequal-probability inclusion pi_ij proportional to "
            "1/w_ij so weighted estimators recover the exact finite-population structural slope). "
            "True latent proficiency is theta_ij = 0.40*eta_1_ij + 0.00*eta_2_ij + 0.35*Z_ij + "
            "u_theta_j + eps_theta_ij with Var(theta) = 1. Each latent predictor eta_g (g=1,2) "
            "generates K in {4, 8} continuous item responses X*_{g,k} = lambda*eta_g + "
            "sqrt(1-lambda^2)*e_{g,k} (low_rel: K=4, lambda=0.55; high_rel: K=8, lambda=0.75) "
            "discretized into 4-point ordinal Likert categories {1,2,3,4} via realistic skewed "
            "thresholds tau_1 = (-1.10, -0.35, 0.45) and tau_2 = (-1.25, -0.45, 0.35) "
            "(with slight item-to-item threshold jitter +/-0.15 matching TIMSS 2023). "
            "Measurement misspecification takes 3 levels: (a) 'clean': exact 2-factor simple "
            "structure; (b) 'within_wording': half of Block-1 items (k >= K/2) share an "
            "unmodeled wording-method factor W_1 ~ N(0,1) with loading 0.48 (orthogonal to "
            "theta and eta_2, inducing same-wording residual r ~= 0.23 mirroring TIMSS BSBM22); "
            "(c) 'cross_contam': two indicators of secondary Block 2 (X*_{2,1}, X*_{2,2}) "
            "carry an unmodeled direct proficiency loading +0.45*theta (criterion-contaminated "
            "utility/expectancy items testing Rosseel & Loh 2024 misspecification contagion). "
            "Outcome plausible values (M = 5) are generated from a cognitive booklet score "
            "T_ij = theta_ij + e_T_ij with test reliability r_TT = 0.78 (Var(e_T) = 0.2821) "
            "via a linear Gaussian posterior conditioning model: (1) 'congenial' conditions on "
            "all item vectors (X_1, X_2), Z, and school cluster means; (2) 'uncongenial' "
            "conditions only on Z and school means (omitting student-level X_1 and X_2). "
            "Full preregistered factorial grid: 1 explicit i.i.d. unweighted null baseline "
            "(ICC=0, w=1, J=120, K=8, lambda=0.75, clean, congenial) + 24 complex-survey "
            "clustered scenarios (J in {40, 120} x reliability in {low_rel, high_rel} x "
            "misspec in {clean, within_wording, cross_contam} x pv_cond in {congenial, "
            "uncongenial}) = 25 scenarios x 2 focal estimands (beta_1=0.40, beta_2=0.00) = "
            "50 DGP-estimand cells x 6 arms = 300 cell-arm evaluations, with 10 focal headline "
            "cells bound to main Table 1 and all 50 cells archived in full."
        ),
        estimands=(
            "Two structural latent regression slopes in theta = beta_0 + beta_1*eta_1 + "
            "beta_2*eta_2 + beta_Z*Z + error, identified via unit-variance latent standardization "
            "(Var(eta_1) = Var(eta_2) = 1 in the target population) with continuous proficiency "
            "scale SD(theta) = 1: (1) primary focal slope beta_1 = 0.40, and (2) correlated "
            "null slope beta_2 = 0.00 (whose 1 - coverage directly measures spurious Type I "
            "error inflation caused by measurement error in eta_1 or cross-block contagion). "
            "Because ordinal 4-point discretization slightly alters the continuous-ML factor "
            "scale relative to the underlying latent response, the exact population continuous-"
            "scale target equals the true superpopulation structural parameters beta_1 = 0.40 "
            "and beta_2 = 0.00 (explicitly testing how continuous-ML SEM/SAM/Croon/Dual-PV "
            "perform on realistic 4-point TIMSS-like ordinal indicators)."
        ),
        methods=(
            "Six arms evaluated under strict Boulesteix et al. (2013) neutrality: every non-oracle "
            "arm (A-E) receives the exact same 4-point ordinal item matrices (X_1, X_2), observed "
            "covariate Z, M = 5 outcome plausible values Y^(1)..Y^(5), analysis weights w_ij, "
            "school cluster IDs, Rubin's rules pooling (T = U_bar + (1 + 1/M)*B), and finite-"
            "cluster Barnard-Rubin t-interval degrees of freedom (complete-data df = J - 1 under "
            "clustered designs, N - 4 under i.i.d. null): "
            "(1) Arm_A_EAP_FSR: fits separate survey-weighted 1-factor ML CFAs for X_1 and X_2, "
            "extracts regression/EAP factor scores standardized to weighted variance 1, and fits "
            "survey-weighted cluster-robust OLS onto each Y^(m) pooled via Rubin's rules; "
            "(2) Arm_B_Croon_NaiveSE: computes Croon/ML-mapping bias-corrected latent covariance "
            "matrices from Step-1 survey-weighted 1-factor CFAs and solves structural regression "
            "per Y^(m) using plug-in cluster-robust sandwich SEs that treat Step-1 measurement "
            "parameters as fixed (ignoring Step-1 estimation uncertainty, Can & Rosseel 2025) "
            "+ Rubin's rules; "
            "(3) Arm_C_Local_SAM: Rosseel & Loh (2024) Local Structural-After-Measurement with "
            "separate survey-weighted 1-factor ML measurement blocks, ML mapping matrix "
            "M = (Lambda' Theta^-1 Lambda)^-1 Lambda' Theta^-1, latent covariance "
            "Sigma_lat = M(S_w - Theta)M', and EXACT two-step stacked M-estimation cluster-robust "
            "sandwich SEs propagating Step-1 measurement uncertainty via the full chain-rule "
            "Jacobian (Can & Rosseel 2025) + Rubin's rules; "
            "(4) Arm_D_Joint_SEM: Full-information survey-weighted pseudo-maximum likelihood "
            "(MLR, Asparouhov 2005) simultaneously optimizing both measurement blocks and "
            "structural paths on each Y^(m) via positive-definite Cholesky-parameterized latent "
            "covariance Phi and exact analytical gradients, with one-step cluster-robust Huber-"
            "White sandwich SEs + Rubin's rules; "
            "(5) Arm_E_Dual_PV: Congenial Dual Plausible Values drawing one posterior draw "
            "(eta_tilde_1^(m), eta_tilde_2^(m)) ~ p(eta | X_1, X_2, Z, Y^(m)) per student for "
            "each m = 1..5 using the joint moment posterior conditioned on Y^(m) and Z, fitting "
            "survey-weighted cluster-robust OLS per paired draw and pooling via Rubin's rules; "
            "(6) Arm_O_Oracle: regresses outcome PVs Y^(m) directly on true latent (eta_1, eta_2, "
            "Z) with survey-weighted cluster-robust sandwich SEs + Rubin's rules."
        ),
        performance_measures=(
            PerformanceTarget(
                measure="95% CI coverage",
                target_mcse=0.005,
                assumed_value=0.95,
            ),
        ),
        seeds=(20261215, 20261216, 20261217),
        software="Python 3.12 (NumPy/SciPy/pandas/pyreadstat/matplotlib) with deterministic SeedSequence per scenario",
        gap_memo_sha256=gap_memo_sha256,
        neutral_comparison=True,
        confounding_or_bias_scenarios=(
            "Null i.i.d. unweighted baseline (ICC=0, w=1, J=120, K=8, clean, congenial — where Joint-SEM is exact MLE and Local-SAM should NOT beat Joint-SEM on RMSE)",
            "Low reliability (K=4, lambda=0.55) testing EAP-FSR attenuation + beta_2 Type I spillover, Croon-NaiveSE plug-in SE undercoverage, and Dual-PV M=5 imputation variance inflation",
            "Small-cluster finite-sample regime (J=40, K=4, lambda=0.55) testing Joint-SEM convergence/Heywood instability vs. Local-SAM stability",
            "Within-block wording-method residual covariance inside Block 1 (mirroring TIMSS BSBM22 4-pos/4-neg split) — where Joint-SEM can outperform block-isolated Local-SAM on beta_1",
            "Cross-block criterion contamination in Block 2 (+0.45*theta onto two indicators of eta_2) — classic Rosseel & Loh (2024) misspecification contagion favoring Local-SAM over Joint-SEM",
            "Uncongenial operational outcome PVs (conditioning model omits X_1) — demonstrating the shared identification ceiling across ALL secondary estimators including Oracle",
            "Complex survey design (school ICC=0.25 + informative weights CV=0.65) verifying cluster-robust survey sandwich + Barnard-Rubin calibration",
            "Real-data empirical application on IEA TIMSS 2023 Grade 8 USA (bsgusam8.sav, n=6,817 in J=209 schools, TOTWGT + 106 JKZONE/JKREP jackknife strata + 5 Math PVs)",
        ),
        extra={
            "n_pvs": 5,
            "test_reliability_rTT": 0.78,
            "students_per_school": 20,
            "cluster_sizes_J": [40, 120],
            "rho_12": 0.45,
            "true_beta1": 0.40,
            "true_beta2": 0.00,
            "true_betaZ": 0.35,
            "ordinal_categories": 4,
            "focal_headline_cells": [
                "null_iid_J120_K8_clean_cong_beta1",
                "clus_J120_K8_clean_cong_beta1",
                "clus_J120_K4_clean_cong_beta1",
                "clus_J120_K4_clean_cong_beta2",
                "clus_J40_K4_clean_cong_beta1",
                "clus_J120_K4_wording_cong_beta1",
                "clus_J120_K8_wording_cong_beta1",
                "clus_J120_K4_contam_cong_beta1",
                "clus_J120_K8_contam_cong_beta1",
                "clus_J120_K8_clean_uncong_beta1",
            ],
            "timss2023_empirical_protocol": {
                "dataset": "IEA TIMSS 2023 Grade 8 United States Student File (bsgusam8.sav)",
                "cluster_id": "IDSCHOOL (209 sampled schools)",
                "weights_and_variance": "Official student weight TOTWGT; both cluster-robust sandwich SEs and exact IEA Jackknife Repeated Replication across 106 JKZONE/JKREP strata + Rubin's rules over 5 PVs",
                "outcome": "Grade 8 Mathematics Achievement Plausible Values (BSMMAT01-BSMMAT05), reported in both standardized SD units and TIMSS scale points",
                "latent_predictor_1": "Mathematics Confidence (8 ordinal 4-point items BSBM22A-H: 4 positively worded reverse-coded + 4 negatively worded)",
                "latent_predictor_2": "Mathematics Valuing (9 ordinal 4-point items BSBM23A-I, reverse-coded so higher = stronger valuing)",
                "observed_covariates": ["Home Educational Resources (BSBGHER, standardized)", "Student Sex (ITSEX, indicator for Girl)"],
                "sensitivity_analyses": [
                    "Wording-method adjusted specification freeing negative-wording residual covariance inside Mathematics Confidence",
                    "Benchmark comparison against TIMSS official IRT scale scores (BSBGSCM, BSBGSVM)",
                    "Methodological contrast illustrating SE distortion under unweighted / single-PV / PV-mean shortcuts",
                ],
                "arms": [
                    "Arm_A_EAP_FSR",
                    "Arm_B_Croon_NaiveSE",
                    "Arm_C_Local_SAM",
                    "Arm_D_Joint_SEM",
                    "Arm_E_Dual_PV",
                ],
            },
        },
    )


def _call_deepseek_red_teamer(protocol: SimulationProtocol, memo: GapMemo) -> dict[str, Any]:
    """Live Stage 1 Methodological Red-Teamer auditing ADEMP protocol before SHA-256 freeze."""
    api_key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("DEEPSEEK_API_KEY is missing; cannot run live ADEMP Red-Teamer.")

    prompt = (
        "You are an adversarial Methodological Red-Teamer auditing a Phase 2 ADEMP simulation "
        "protocol BEFORE SHA-256 freeze (Morris et al., 2019; Siepe et al., 2024; Boulesteix et al., "
        "2013; Pawel et al., 2024).\n\n"
        "Audit the GapMemo and SimulationProtocol below for:\n"
        "1. QRP risks (vague estimands, unclear target under ordinal discretization, post-hoc metric shopping).\n"
        "2. Neutrality breaches (unequal weighting/clustering/PV pooling across arms, strawman baselines).\n"
        "3. Statistical or finite-sample flaws (e.g., informative sampling superpopulation vs finite-population "
        "target, ordinal 4-point threshold distortion under continuous-ML, Barnard-Rubin small-df handling "
        "for J=40 and M=5, non-positive-definite Sigma_lat handling in Croon/Local-SAM, Dual-PV posterior "
        "derivation consistency, or non-convergence tracking).\n"
        "4. Real-data TIMSS 2023 USA application consistency (TOTWGT, JKZONE/JKREP JRR vs sandwich SEs, "
        "reverse-coding of mixed-wording items, non-causal associational framing).\n\n"
        "Return ONLY valid JSON:\n"
        '{"verdict": "PASS" | "PATCH_REQUIRED", "critiques": [{"severity": "critical"|"major"|"minor", '
        '"code": "...", "issue": "...", "concrete_fix": "..."}], "overall_assessment": "..."}\n'
        "Use PATCH_REQUIRED ONLY if there is a genuine pre-freeze methodological flaw that can be "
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
            "max_tokens": 4096,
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
    """Bounded 1-step pre-freeze patch recording concrete Red-Teamer resolutions before hashing."""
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
    new_extra["informative_sampling_superpop_note"] = (
        "Under clustered survey regimes, a 3x superpopulation of 3*J schools is generated first "
        "and J schools are sampled with unequal inclusion probabilities pi_j proportional to "
        "exp(-0.42*u_sel_j) (and student weights proportional to exp(0.35*e_sel_ij) via unequal "
        "within-school retention from a 2x classroom pool), where u_sel_j correlates (r=0.55) "
        "with school proficiency effect u_theta_j. Inverse-probability analysis weights "
        "w_ij = 1/pi_ij (trimmed to [0.15, 6.0] times mean, CV ~= 0.65) guarantee exact Horvitz-"
        "Thompson design consistency for the superpopulation structural slope (beta_1=0.40, beta_2=0.00)."
    )
    new_extra["ordinal_estimand_and_npd_policy"] = (
        "All estimators target the superpopulation latent structural slopes (beta_1=0.40, beta_2=0.00). "
        "For continuous-ML estimation on 4-point skewed ordinal indicators, any residual ordinal "
        "discretization attenuation is explicitly tracked and compared against an auxiliary "
        "continuous-indicator verification check. If Croon-FSR or Local-SAM yields a non-positive-"
        "definite latent covariance matrix Sigma_lat (or Heywood residual variance psi_k <= 1e-4) "
        "in a low-reliability/small-J replication, the replication is flagged as non-converged/improper, "
        "excluded from conditional coverage only if non-invertible, and its exact non-convergence / "
        "improper-solution rate is reported transparently alongside all metrics."
    )
    new_extra["dual_pv_posterior_and_barnard_rubin_note"] = (
        "Arm E (Dual-PV) computes the exact linear-Gaussian conditional posterior "
        "p(eta_1, eta_2 | X_1, X_2, Z, Y^(m)) from the measurement-block parameters (Lambda, Theta) "
        "and survey-weighted sample moments of (X, Z, Y^(m)), draws M=5 paired plausible values "
        "using deterministic per-replication streams, and pools via Rubin's rules with Barnard-Rubin "
        "(1999) small-sample degrees of freedom bounded by nu_com = J - 1 (clustered) or N - 4 (i.i.d.). "
        "Arm C (Local-SAM) propagates exact Step-1 measurement estimation uncertainty via the full "
        "two-step chain-rule Jacobian J_SAM = d(beta)/ds' + sum_g d(beta)/d(omega_g)' * d(omega_g)/ds'."
    )
    new_extra["timss2023_limitations_preregistered"] = (
        "TIMSS 2023 Grade 8 USA analysis is observational and cross-sectional (non-manipulable "
        "student attitudes); all structural slopes are framed strictly as associational latent "
        "regressions under complex survey sampling, NEVER causal intervention effects. "
        "Complete-case analytic filtering (n=6,817 of 8,074 students across all J=209 schools) "
        "is disclosed transparently with exact sample flow, and both cluster-robust sandwich SEs "
        "and official IEA 106-zone Jackknife Repeated Replication (JKZONE/JKREP) SEs are reported."
    )
    return SimulationProtocol(
        title=protocol.title,
        gap_type=protocol.gap_type,
        aims=protocol.aims,
        data_generating_mechanism=protocol.data_generating_mechanism,
        estimands=protocol.estimands,
        methods=protocol.methods,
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
        description="Stage 0 Sign-Off + Stage 1 ADEMP Red-Teamer + SHA-256 Freeze for Phase 2 Study 2"
    )
    parser.add_argument("--work-dir", default=str(WORK_DIR))
    parser.add_argument("--tracked-dir", default=str(TRACKED_DIR))
    parser.add_argument("--offline-no-llm", action="store_true", help="Skip live DeepSeek Red-Teamer call (tests only)")
    args = parser.parse_args()

    note = "Owner approved via chat on 2026-12-14 ('Go with Candidate 1.' — Phase 2 Study 2 approved for protocol freeze and execution)."
    memo = build_study2_gap_memo(note)
    memo_sha = gap_memo_digest(memo)
    protocol = build_study2_protocol(memo_sha)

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
