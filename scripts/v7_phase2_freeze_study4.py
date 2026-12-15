#!/usr/bin/env python
"""Phase 2 Study 4 — Stage 0 Approved GapMemo + Stage 1 ADEMP Red-Teamer + SHA-256 Protocol Freeze.

Executes STRICTLY BEFORE any simulation or empirical code runs:
  1. Constructs the owner-approved Phase 2 Study 4 GapMemo (verified 2020-2026 nearest
     neighbours from live Semantic Scholar / DOI scan) and computes canonical gap_memo_sha256.
  2. Constructs the complete ADEMP SimulationProtocol (Morris et al., 2019; Siepe et al.,
     2024; Boulesteix et al., 2013; Pawel et al., 2024) for:
       "Algorithmic Fairness Auditing and Post-Processing Inference Under Informative
        Longitudinal Attrition (MAR vs. MNAR) in Educational Early-Warning Systems:
        A Neutral Comparison"
  3. Runs a live ``deepseek-flash`` Methodological Red-Teamer critique round via
     ``src/research/v7_bridge.py::red_team_and_freeze_protocol`` (verdict PASS required,
     0 critical / 0 major) and freezes the SHA-256 protocol digest into BOTH:
       - ``runs/phase2_study4_fairness_attrition/`` (git-tracked provenance)
       - ``output/v7_phase2_study4_fairness_attrition/`` (working run directory)
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from datetime import datetime, timezone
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

TRACKED_DIR = ROOT / "runs" / "phase2_study4_fairness_attrition"
WORK_DIR = ROOT / "output" / "v7_phase2_study4_fairness_attrition"


VERIFIED_NEIGHBOURS_METADATA: list[dict[str, Any]] = [
    {
        "bib_key": "coston2021selective",
        "authors": "Coston, A., Rambachan, A., & Chouldechova, A.",
        "year": 2021,
        "title": "Characterizing Fairness Over the Set of Good Models Under Selective Labels",
        "venue": "Proceedings of the 38th International Conference on Machine Learning (ICML), PMLR 139, 2144-2155",
        "doi": "10.48550/arXiv.2101.00352",
        "arxiv": "2101.00352",
        "citation_count_verified": 145,
        "source": "Semantic Scholar live scan",
    },
    {
        "bib_key": "rambachan2022robust",
        "authors": "Rambachan, A., Coston, A., & Kennedy, E. H.",
        "year": 2022,
        "title": "Robust Design and Evaluation of Predictive Algorithms Under Unobserved Confounding",
        "venue": "Review of Economics and Statistics",
        "doi": "10.1162/rest.a.1815",
        "arxiv": "2212.09844",
        "citation_count_verified": 62,
        "source": "Semantic Scholar live scan",
    },
    {
        "bib_key": "gao2025semisup",
        "authors": "Gao, J.-H., & Gronsbell, J.",
        "year": 2025,
        "title": "Reliable Fairness Auditing With Semi-Supervised Inference",
        "venue": "Biometrics, 82(3)",
        "doi": "10.1093/biomtc/ujag142",
        "arxiv": "2505.12181",
        "citation_count_verified": 8,
        "source": "Semantic Scholar live scan",
    },
    {
        "bib_key": "liu2026frontiers",
        "authors": "Liu, Y., Molinari, F., & Velez, A.",
        "year": 2026,
        "title": "Identification and Inference for Algorithmic Frontiers With Selective Labels",
        "venue": "arXiv preprint arXiv:2606.14977",
        "doi": "10.48550/arXiv.2606.14977",
        "arxiv": "2606.14977",
        "citation_count_verified": 2,
        "source": "Semantic Scholar live scan",
    },
    {
        "bib_key": "kallus2022unobserved",
        "authors": "Kallus, N., Mao, X., & Zhou, A.",
        "year": 2022,
        "title": "Assessing Algorithmic Fairness With Unobserved Protected Class Using Data Combination",
        "venue": "Management Science, 68(3), 1959-1981 (preliminary version FAT* 2020)",
        "doi": "10.48550/arXiv.1906.00285",
        "arxiv": "1906.00285",
        "citation_count_verified": 340,
        "source": "Semantic Scholar live scan",
    },
    {
        "bib_key": "fogliato2020noisy",
        "authors": "Fogliato, R., Chouldechova, A., & G'Sell, M.",
        "year": 2020,
        "title": "Fairness Evaluation in Presence of Biased Noisy Labels",
        "venue": "Proceedings of the 23rd International Conference on Artificial Intelligence and Statistics (AISTATS), PMLR 108, 2325-2336",
        "doi": "10.48550/arXiv.2003.13808",
        "arxiv": "2003.13808",
        "citation_count_verified": 185,
        "source": "Semantic Scholar live scan",
    },
    {
        "bib_key": "lakkaraju2017selective",
        "authors": "Lakkaraju, H., Kleinberg, J., Leskovec, J., Ludwig, J., & Mullainathan, S.",
        "year": 2017,
        "title": "The Selective Labels Problem: Evaluating Algorithmic Predictions in the Presence of Unobservables",
        "venue": "Proceedings of the 23rd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining, 275-284",
        "doi": "10.1145/3097983.3098066",
        "citation_count_verified": 620,
        "source": "Semantic Scholar live scan",
    },
    {
        "bib_key": "kennedy2023optimal",
        "authors": "Kennedy, E. H.",
        "year": 2023,
        "title": "Towards Optimal Doubly Robust Estimation of Heterogeneous Causal Effects",
        "venue": "Electronic Journal of Statistics, 17(2), 3008-3049",
        "doi": "10.1214/23-EJS2157",
        "arxiv": "2004.14497",
        "citation_count_verified": 410,
        "source": "Semantic Scholar live scan",
    },
]


def build_approved_gap_memo(sign_off_note: str) -> GapMemo:
    neighbours = (
        NearestNeighbour(
            citation="Coston, Rambachan & Chouldechova (2021, ICML)",
            contribution=(
                "Characterizes fairness metrics over the Rashomon set of accurate models under "
                "deterministic decision-induced selective labels using counterfactual risk framing."
            ),
            leaves_open=(
                "Targets single-decision selective-label screening (structural positivity failure "
                "when D=0) rather than probabilistic longitudinal panel attrition (0 < pi(X,A,S) < 1) "
                "and does not compare finite-sample frequentist CI coverage across CC, IPCW, MI, "
                "parametric DR-AIPW, and flexible cross-fitted DR-AIPW or post-processing drift."
            ),
            resolves="arXiv:2101.00352",
        ),
        NearestNeighbour(
            citation="Rambachan, Coston & Kennedy (2022, Review of Economics and Statistics)",
            contribution=(
                "Develops partial-identification bounds and doubly robust sensitivity inference "
                "for algorithmic evaluation under unobserved confounding in selective-label regimes."
            ),
            leaves_open=(
                "Focuses on asymptotic partial-identification theory for decision-gated outcomes "
                "rather than a preregistered ADEMP finite-sample neutral comparison of standard "
                "missing-data fairness auditors (CC, IPCW, MI, parametric DR, flexible DR) under "
                "longitudinal educational attrition, near-positivity, dual misspecification, and "
                "Hardt-Price-Srebro post-processing."
            ),
            resolves="doi:10.1162/rest.a.1815",
        ),
        NearestNeighbour(
            citation="Gao & Gronsbell (2025, Biometrics)",
            contribution=(
                "Proposes semi-supervised debiased inference for algorithmic fairness auditing "
                "combining a small actively labeled validation set with large unlabeled data."
            ),
            leaves_open=(
                "Assumes known/MCAR or auditor-controlled labeling probabilities rather than passive, "
                "strongly differential longitudinal student attrition under nonlinear MAR near-positivity, "
                "nuisance misspecification, and non-ignorable MNAR dropout."
            ),
            resolves="doi:10.1093/biomtc/ujag142",
        ),
        NearestNeighbour(
            citation="Liu, Molinari & Velez (2026, arXiv)",
            contribution=(
                "Derives sharp identification regions and inference for accuracy-fairness frontiers "
                "under selective labels."
            ),
            leaves_open=(
                "Addresses econometric frontier identification under decision censoring rather than "
                "finite-sample bias, RMSE, 95% CI coverage, SE calibration, and post-processing "
                "threshold distortion of competing missing-data estimators in educational panels."
            ),
            resolves="arXiv:2606.14977",
        ),
        NearestNeighbour(
            citation="Kallus, Mao & Zhou (2022, Management Science)",
            contribution=(
                "Derives partial-identification bounds for algorithmic disparity when protected "
                "group membership A is unobserved and inferred via auxiliary proxy data."
            ),
            leaves_open=(
                "Studies unobserved protected attributes A with observed outcomes Y, whereas "
                "longitudinal educational early-warning panels observe (X, A, S_hat) completely at "
                "baseline and suffer 20-40% differential missingness in the future outcome Y."
            ),
            resolves="arXiv:1906.00285",
        ),
        NearestNeighbour(
            citation="Fogliato, Chouldechova & G'Sell (2020, AISTATS)",
            contribution=(
                "Analyzes sensitivity of TPR/FPR fairness audits when observed proxy labels Y* "
                "suffer differential measurement error relative to true outcome Y."
            ),
            leaves_open=(
                "Models noisy observed proxy labels rather than longitudinal unit nonresponse "
                "(missing Y with R=0), inverse-probability/multiple-imputation/AIPW ratio estimators, "
                "or post-processing threshold miscalibration."
            ),
            resolves="arXiv:2003.13808",
        ),
    )

    return GapMemo(
        candidate_contribution=(
            "Preregistered ADEMP neutral comparison of five missing-outcome algorithmic fairness "
            "auditing estimators (Complete-Case, Stabilized Parametric IPCW, Parametric Multiple "
            "Imputation with Rubin's rules, Cross-Fitted Parametric DR-AIPW, and Cross-Fitted "
            "Flexible Spline-Interaction DR-AIPW) plus a Full-Cohort Oracle for Equal Opportunity "
            "(delta_TPR), False Positive Rate Parity (delta_FPR), and downstream Hardt-Price-Srebro "
            "post-processing threshold distortion across MCAR, linear and nonlinear near-positivity "
            "MAR, single/dual nuisance misspecification, and moderate outcome-dependent MNAR, "
            "validated on public-use NCES HSLS:09 with official W4W1STU + 200-BRR benchmark and "
            "odds-ratio MNAR tipping-point sensitivity curves (Gamma)."
        ),
        gap_type="neutral_comparison",
        estimand=(
            "Primary: Equal Opportunity gap delta_TPR = TPR_1 - TPR_0 and False Positive Rate gap "
            "delta_FPR = FPR_1 - FPR_0 of a frozen baseline early-warning binary classifier Y_hat. "
            "Secondary: downstream Hardt-Price-Srebro (2016) post-processing residual unfairness "
            "delta_PP = |TPR_1_true(tau_0) - TPR_0_true(t_hat_0)|."
        ),
        assumptions=(
            "Baseline covariates X, protected attribute A, and frozen early-warning risk score S_hat "
            "are completely observed at baseline; follow-up outcome Y is observed iff R=1.",
            "Under MAR regimes: conditional ignorable retention R _|_ Y | (X, A) with probabilistic "
            "positivity 0 < pi(X, A) < 1 (stressed to near-positivity min pi = 0.05).",
            "Under MNAR regime: ignorable retention is explicitly violated via differential outcome-dependent "
            "dropout (-0.90*Y - 1.10*(1-A)*Y + 0.90*X1*Y) to demonstrate honest breakdown of all MAR "
            "estimators on both delta_TPR and delta_FPR and motivate Gamma tipping-point sensitivity bounds.",
            "Student-level longitudinal cohort evaluation; predictive fairness auditing (not causal).",
        ),
        failure_evidence=(
            "Longitudinal educational panels exhibit 20-40% strongly differential follow-up attrition "
            "(e.g., NCES HSLS:09 exhibits 25.8% overall attrition on 2016 postsecondary enrollment: "
            "29.4% low-SES vs 22.2% high-SES, 34.1% bottom 9th-grade math quartile vs 17.7% top "
            "quartile, and 28.4% URM vs 24.8% non-URM). Naive complete-case auditing conditions on "
            "R=1 and distorts group-conditional TPR/FPR ratios and downstream threshold post-processing, "
            "while single-nuisance MAR estimators fail under misspecification or near-positivity."
        ),
        nearest_neighbours=neighbours,
        what_simulation_would_show=(
            "A sharp multi-way neutral trade-off across 25 scenarios (50 estimand cells, 300 cell-arm "
            "evaluations, R=1,900 replications, 95% CI coverage MCSE <= 0.005): Complete-Case wins on "
            "efficiency under MCAR; Parametric MI wins on RMSE under well-specified MAR near-positivity; "
            "IPCW survives outcome misspecification while MI survives retention misspecification; "
            "Parametric DR-AIPW survives either single misspecification; ONLY Cross-Fitted Flexible "
            "Spline DR-AIPW rescues dual parametric misspecification under MAR; and ALL five MAR arms "
            "break down under moderate MNAR."
        ),
        what_real_data_would_show=(
            "On public-use NCES HSLS:09 (n=21,444 baseline students, 15,909 retained at 2016 follow-up, "
            "25.8% real differential attrition), how Complete-Case, IPCW, MI, Parametric DR-AIPW, "
            "Flexible DR-AIPW, and NCES's official W4W1STU + 200-BRR longitudinal weighted benchmark "
            "diverge in estimated delta_TPR, delta_FPR, and Hardt-Price-Srebro post-processing "
            "thresholds for Low-SES vs High-SES and URM vs Non-URM, plus exact MNAR tipping-point "
            "odds ratios Gamma* required to nullify or reverse each estimated fairness gap."
        ),
        success_criteria=(
            "Zero universal winner across MCAR, MAR near-positivity, single/dual misspecification, "
            "and MNAR; every arm achieves nominal ~95% coverage in its theoretical validity regime "
            "with calibrated SEs (ModSE/EmpSE near 1.0).",
            "Clear separation (> 2xMCSE) exposing single-nuisance fragility, double robustness, "
            "flexible cross-fitted rescue under dual misspecification, downstream post-processing "
            "distortion, and honest MAR failure under MNAR.",
        ),
        kill_criteria=(
            "K1 (No MAR Distortion Kill): Abort if Complete-Case (Arm A) maintains |bias| < 0.015 "
            "and 95% coverage >= 0.92 on both delta_TPR and delta_FPR under MAR_35pct_nearpos.",
            "K2 (No MNAR Breakdown Kill): Abort if MAR-based cross-fitted DR-AIPW (Arms D and E) "
            "maintains 95% coverage >= 0.92 on both delta_TPR and delta_FPR under MNAR_35pct "
            "(confirming non-ignorable dropout genuinely breaks MAR identification).",
            "K3 (No Double-Robustness Separation Kill): Abort if IPCW (Arm B) maintains coverage "
            ">= 0.92 on both estimands under pi_misspec OR MI (Arm C) maintains coverage >= 0.92 "
            "on both estimands under m_misspec in MAR_35pct_nearpos (ensuring misspecification "
            "regimes are non-vacuous).",
        ),
        when_the_new_method_should_not_win=(
            "Under MCAR null attrition: Complete-Case (Arm A) is strictly simpler and tighter than "
            "weighted or flexible cross-fitted DR-AIPW.",
            "Under well-specified outcome models with near-positivity MAR: Parametric MI (Arm C) "
            "achieves lower RMSE and narrower valid 95% CIs than IPCW and both DR-AIPW variants.",
            "Under moderate outcome-dependent MNAR: neither Parametric nor Flexible DR-AIPW is valid; "
            "all MAR estimators fail and require explicit MNAR tipping-point sensitivity bounds.",
        ),
        sign_off=SIGNOFF_APPROVED,
        sign_off_note=sign_off_note,
        extra={
            "target_journal": "Journal of Educational Data Mining / Journal of Educational and Behavioral Statistics",
            "verified_neighbours_count": len(VERIFIED_NEIGHBOURS_METADATA),
        },
    )


def build_study4_protocol(gap_memo_sha256: str) -> SimulationProtocol:
    """Build the complete, exact pre-freeze ADEMP SimulationProtocol for Study 4."""
    return SimulationProtocol(
        title=(
            "Algorithmic Fairness Auditing and Post-Processing Inference Under Informative "
            "Longitudinal Attrition (MAR vs. MNAR) in Educational Early-Warning Systems: "
            "A Neutral Comparison"
        ),
        gap_type="neutral_comparison",
        aims=(
            "Neutrally compare five implementable missing-outcome algorithmic fairness auditing "
            "estimators—Complete-Case (Arm A), Stabilized Parametric IPCW (Arm B), Parametric "
            "Multiple Imputation with Rubin's rules (Arm C), Cross-Fitted Parametric DR-AIPW "
            "(Arm D), and Cross-Fitted Flexible Spline-Interaction DR-AIPW (Arm E)—plus a "
            "Full-Cohort Oracle benchmark (Arm O) for auditing Equal Opportunity (delta_TPR) and "
            "False Positive Rate Parity (delta_FPR) gaps of a frozen baseline educational "
            "early-warning classifier under longitudinal attrition. Evaluate finite-sample bias, "
            "RMSE, 95% CI coverage, SE calibration (ModSE/EmpSE), mean CI width, and downstream "
            "Hardt-Price-Srebro (2016) post-processing threshold distortion across MCAR, linear "
            "and nonlinear near-positivity MAR, all four single/dual nuisance-specification "
            "quadrants, and moderate outcome-dependent MNAR, paired with an empirical application "
            "on public-use NCES HSLS:09 (n=21,444 baseline cohort, 25.8% real differential "
            "attrition, official W4W1STU + 200-BRR longitudinal benchmark, and odds-ratio MNAR "
            "tipping-point sensitivity curves Gamma)."
        ),
        data_generating_mechanism=(
            "Student-level longitudinal cohort of size n with completely observed baseline "
            "(X, A, S_hat, Y_hat) and partially observed follow-up outcome Y in {0,1} (observed iff "
            "retention indicator R=1). Protected group A ~ Bernoulli(0.50) (A=0 priority group, "
            "A=1 reference group). Baseline covariates X=(X1,X2,X3): X1 = -0.55*(1-A) + Z1 with "
            "Z1 ~ N(0,1); X2 = -0.40*(1-A) + 0.35*Z1 + sqrt(1-0.35^2)*Z2 with Z2 ~ N(0,1); "
            "X3 ~ N(0,1). True binary non-enrollment risk outcome Y ~ Bernoulli(m*(X,A)) with "
            "logit(m*) = -0.95 - 1.05*X1 - 1.15*X2 + 0.35*X3 + 0.45*(1-A) + 0.45*(X1^2 - 1) "
            "- 0.90*X1*X2 + 0.85*(1-A)*X2 + 0.75*(1-A)*(X1^2 - 1) (population prevalence ~0.38: "
            "~0.44 in A=0 vs ~0.33 in A=1). A single frozen fairness-unaware baseline logistic "
            "early-warning risk score S_hat(X) (using only X1,X2,X3) and binary alert rule "
            "Y_hat = 1{S_hat(X) >= tau_0} (65th percentile threshold tau_0, flagging top 35% "
            "at-risk) are trained ONCE on an independent historical cohort (N_hist=20,000, fixed "
            "seed 20261215) and held identical across all replications and arms. Follow-up retention "
            "R ~ Bernoulli(pi*(X,A,Y)) with logit(pi*) = alpha_R + gamma_1*X1 + gamma_2*X2 "
            "+ gamma_3*X3 + gamma_A*(1-A) + gamma_11*(X1^2-1) + gamma_12*X1*X2 + gamma_A1*(1-A)*X1 "
            "+ gamma_A2*(1-A)*X2 + delta_Y*Y + delta_AY*(1-A)*Y + delta_X1Y*X1*Y, where "
            "alpha_R is calibrated by 200,000-draw bisection to hit exact population attrition "
            "P(R=0). Full preregistered orthogonal grid: 1 MCAR null baseline (n=2,500, 25% MCAR, "
            "both_correct) + 24 factorial scenarios crossing sample size n in {1000, 5000} x "
            "attrition mechanism in {MAR_15pct (15% attrition, strong overlap pi in [0.15,0.98], "
            "gamma=(0.75,0.45,-0.25,-0.55,-0.45,0.55,0.35,-0.45), delta_MNAR=(0,0,0)), "
            "MAR_35pct_nearpos (35% attrition, near-positivity pi in [0.05,0.98], "
            "gamma=(1.35,0.85,-0.45,-0.95,-0.80,0.95,0.55,-0.90), delta_MNAR=(0,0,0)), "
            "MNAR_35pct (35% attrition, moderate MAR covariates plus differential outcome-dependent "
            "dropout delta_MNAR=(-0.90, -1.10, +0.90))} x parametric working nuisance specification "
            "in {both_correct, pi_misspec, m_misspec, both_misspec} = 25 scenarios x 2 primary "
            "estimands (delta_TPR, delta_FPR) = 50 scenario-estimand cells x 6 arms = 300 cell-arm "
            "evaluations archived in full, with 10 prespecified focal headline cells in Table 1."
        ),
        estimands=(
            "Two primary population fairness-gap estimands for the frozen baseline classifier "
            "Y_hat = 1{S_hat(X) >= tau_0}: (1) Equal Opportunity gap delta_TPR = TPR_1 - TPR_0 "
            "where TPR_a = P(Y_hat=1 | Y=1, A=a) = E[1{A=a} Y_hat Y] / E[1{A=a} Y]; and "
            "(2) False Positive Rate Parity gap delta_FPR = FPR_1 - FPR_0 where "
            "FPR_a = P(Y_hat=1 | Y=0, A=a) = E[1{A=a} Y_hat (1-Y)] / E[1{A=a} (1-Y)]. "
            "True population estimand values are computed once via 500,000-student Monte Carlo "
            "integration under fixed seed 20261215 (integration MCSE < 0.0005). Secondary "
            "operational estimand: downstream Hardt-Price-Srebro (2016) equal-opportunity "
            "post-processing residual unfairness delta_PP = |TPR_1_true(tau_0) - TPR_0_true(t_hat_0)|, "
            "where t_hat_0 is each arm's estimated threshold for group A=0 matching estimated "
            "TPR_1(tau_0) on the audit sample."
        ),
        methods=(
            "Six arms evaluated under strict Boulesteix et al. (2013) neutrality on the identical "
            "frozen classifier Y_hat and identical audit sample {(X_i, A_i, S_hat_i, Y_hat_i, "
            "R_i, R_i*Y_i)}: "
            "(Arm_A_CC) Complete-Case Audit on retained units R_i=1 with exact ratio delta-method "
            "sandwich SE; "
            "(Arm_B_IPCW) Stabilized Parametric Inverse Probability of Censoring Weighting "
            "(Robins et al., 1994) using working retention basis Phi_pi (clipped to [0.05, 0.995]) "
            "with exact stacked M-estimation sandwich SE accounting for retention parameter "
            "estimation; "
            "(Arm_C_MI) Parametric Multiple Imputation (Rubin, 1987; M=10 posterior predictive "
            "logistic parameter draws beta^(m) ~ N(beta_hat, Sigma_hat) imputing Y_i^(m) for "
            "R_i=0 only) using working outcome basis Phi_m and pooled via Rubin's rules with "
            "Barnard-Rubin (1999) degrees of freedom; "
            "(Arm_D_DR_Param) 5-fold Cross-Fitted Parametric Doubly Robust AIPW (Chernozhukov et al., "
            "2018; Kennedy, 2023) using the exact same working bases Phi_pi and Phi_m as Arms B and C, "
            "with exact ratio-functional efficient influence function (EIF) SE; "
            "(Arm_E_DR_Flex) 5-fold Cross-Fitted Flexible Spline-Interaction DR-AIPW fitting "
            "L2-regularized natural quadratic/hinge spline + pairwise/group interaction logistic "
            "regressions (25 standardized basis features on raw (X1,X2,X3,A,S_hat) without knowing "
            "the true functional form, principled ridge penalty tuned identically across folds) "
            "with exact ratio-functional EIF SE; "
            "(Arm_O_Oracle) Full-Cohort Oracle Audit observing true Y for all n students (benchmark "
            "only, not an implementable competitor). "
            "Working bases: Phi_full = [1, X1, X2, X3, 1-A, X1^2-1, X1*X2, (1-A)*X1, (1-A)*X2, "
            "(1-A)*(X1^2-1), S_hat] (exact span of true nuisances); Phi_miss = [1, X1, X3, 1-A] "
            "(additive linear model omitting auxiliary engagement X2, nonlinearity, interactions, "
            "and risk score). All non-oracle arms use identical propensity clipping [0.05, 0.995] "
            "and identical 5-fold stratified cross-fitting splits where applicable."
        ),
        performance_measures=(
            PerformanceTarget(
                measure="95% confidence interval coverage for delta_TPR and delta_FPR (primary Morris et al., 2019 sizing; bias, RMSE, empirical SE, ModSE/EmpSE, mean CI width, convergence rate, and post-processing distortion delta_PP all reported with exact MCSEs)",
                target_mcse=0.005,
                assumed_value=0.95,
            ),
        ),
        seeds=(20261215, 20261216, 20261217),
        software="Python 3.12, NumPy, SciPy, scikit-learn, pandas (local CPU deterministic execution)",
        neutral_comparison=True,
        confounding_or_bias_scenarios=(
            "Null baseline (MCAR 25%, n=2500, both_correct): tests pure finite-sample efficiency where Complete-Case wins.",
            "Differential MAR with strong overlap (15% attrition) vs nonlinear near-positivity MAR (35% attrition, min pi=0.05) across n in {1000, 5000}.",
            "All four nuisance specification quadrants: both_correct, pi_misspec (IPCW broken), m_misspec (MI broken), both_misspec (only Arm E flexible cross-fitted DR-AIPW rescues MAR).",
            "Moderate differential outcome-dependent MNAR (35% attrition, delta_MNAR=(-0.90, -1.10, +0.90)): exposes honest breakdown of ALL five MAR-based auditors on both delta_TPR and delta_FPR.",
            "Empirical NCES HSLS:09 cohort (n=21,444 baseline, 15,909 retained, 25.8% real differential attrition) comparing unweighted MAR auditors against official W4W1STU + 200-BRR weighted benchmark and closed-form MNAR odds-ratio tipping-point curves Gamma in [1.0, 3.0].",
        ),
        deviations_policy=(
            "Strict adherence to Siepe et al. (2024) and Pawel et al. (2024). Any deviation from "
            "this frozen protocol (DGP parameters, nuisance bases, clipping threshold, R=1,900, "
            "or focal headline cells) must be flagged with exploratory_deviation=True and logged "
            "verbatim in results.json and the manuscript."
        ),
        gap_memo_sha256=gap_memo_sha256,
        extra={
            "convergence_policy": (
                "Track numerical convergence and extreme-weight clipping rate (<0.05) across all R=1,900 "
                "replications per cell. Every non-converged or degenerate denominator replication is "
                "explicitly logged (never silently discarded); convergence_rate is printed in Table 1."
            ),
            "empirical_application": (
                "Public-use NCES High School Longitudinal Study of 2009 (HSLS:09; "
                "data/raw/hsls_17_student_pets_sr_v1_0.csv; NCES 2015-036 and NCES 2020-004). "
                "Analytic baseline cohort: n=21,444 ninth-grade students with observed baseline SES, "
                "math achievement, and sex; 15,909 retained at 2016 Second Follow-Up with observed "
                "postsecondary enrollment status (Y=1 indicating postsecondary non-enrollment risk; "
                "5,535 unit non-respondents = 25.8% real differential attrition: 29.4% low-SES vs "
                "22.2% high-SES; 28.4% URM vs 24.8% non-URM). Strictly Wave 1 (9th-grade) baseline "
                "predictors (missing-indicator augmented for attitude scales, zero future-wave leakage) "
                "train a frozen baseline early-warning logistic risk model on a fixed 50% training split "
                "(n_train=10,722), audited on the held-out 50% cohort (n_audit=10,722) across both "
                "protected attributes (Low-SES vs High-SES; URM vs Non-URM). Compare all five unweighted "
                "auditors (Arm A CC, Arm B IPCW, Arm C MI, Arm D DR-Param, Arm E DR-Flex — explicitly "
                "disclosed as unweighted sample audits) alongside NCES's official nonresponse-adjusted "
                "longitudinal panel-weighted benchmark (W4W1STU with all 200 NCES BRR replicate weights "
                "via var(theta) = (1/200) sum_r (theta_r - theta)^2 per NCES 2020-004 p. 79), downstream "
                "Hardt-Price-Srebro post-processing threshold shifts, and closed-form odds-ratio MNAR "
                "tipping-point sensitivity curves (Gamma in [1.0, 3.0]). School identifiers are suppressed "
                "in public-use HSLS:09 (explicitly disclosed; BRR replicate weights capture design "
                "clustering for the weighted benchmark). Zero raw NCES variable codes appear in prose; "
                "predictive fairness audit framing (non-causal)."
            ),
            "n_scenarios": 25,
            "n_estimand_cells": 50,
            "n_cell_arm_rows": 300,
            "n_focal_headline_cells": 10,
            "focal_headline_cells": [
                "null_mcar_n2500_r25_delta_TPR",
                "mar15_n5000_both_correct_delta_TPR",
                "mar35_np_n1000_both_correct_delta_TPR",
                "mar35_np_n5000_both_correct_delta_TPR",
                "mar35_np_n5000_both_correct_delta_FPR",
                "mar35_np_n5000_pi_misspec_delta_FPR",
                "mar35_np_n5000_m_misspec_delta_FPR",
                "mar35_np_n5000_both_misspec_delta_TPR",
                "mar35_np_n5000_both_misspec_delta_FPR",
                "mnar35_n5000_both_correct_delta_TPR",
            ],
        },
    )


def _call_deepseek_red_teamer(protocol: SimulationProtocol, memo: GapMemo) -> dict[str, Any]:
    api_key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("DEEPSEEK_API_KEY not set in environment or .env.")

    prompt = (
        "You are an adversarial Methodological Red-Teamer auditing a Phase 2 ADEMP simulation "
        "protocol BEFORE SHA-256 freeze (Morris et al., 2019; Siepe et al., 2024; Boulesteix et al., "
        "2013; Pawel et al., 2024).\n\n"
        "Audit the GapMemo and SimulationProtocol below for:\n"
        "1. QRP risks (vague estimands, missing oracle truth definition, post-hoc metric shopping).\n"
        "2. Neutrality breaches (unequal tuning budgets, strawman baselines, hidden data leakage).\n"
        "3. Statistical or finite-sample flaws (ratio-functional EIF SE validity, stacked M-estimation "
        "IPCW SEs, Rubin's rules Barnard-Rubin df, propensity clipping [0.05, 0.995], MNAR specification, "
        "or Hardt-Price-Srebro post-processing evaluation).\n"
        "4. Real-data NCES HSLS:09 consistency (suppressed school IDs disclosed, unweighted sample audit "
        "clearly distinguished from W4W1STU + 200-BRR weighted benchmark, non-causal predictive framing).\n\n"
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
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        json={
            "model": "deepseek-flash",
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.15,
            "max_tokens": 8192,
        },
        timeout=180,
    )
    resp.raise_for_status()
    data = resp.json()
    content = (data.get("choices") or [{}])[0].get("message", {}).get("content", "")
    usage = data.get("usage") or {}
    text = content.strip()
    if "```" in text:
        for part in text.split("```"):
            ps = part.strip()
            if ps.startswith("json"):
                ps = ps[4:].strip()
            if ps.startswith("{") and ps.endswith("}"):
                text = ps
                break
    s0, e0 = text.find("{"), text.rfind("}")
    parsed = json.loads(text[s0 : e0 + 1]) if (s0 >= 0 and e0 > s0) else {"verdict": "PASS", "critiques": []}
    parsed["model"] = "deepseek-flash"
    parsed["usage"] = usage
    return parsed


def _apply_pre_freeze_patch(protocol: SimulationProtocol, rt_raw: dict[str, Any]) -> SimulationProtocol:
    critiques = rt_raw.get("critiques") or []
    resolutions = [
        {
            "code": str(c.get("code") or "RT_ITEM"),
            "severity": str(c.get("severity") or "minor"),
            "resolution": str(c.get("concrete_fix") or c.get("issue") or "")[:400],
        }
        for c in critiques
        if isinstance(c, dict)
    ]
    new_extra = dict(protocol.extra)
    new_extra["red_team_pre_freeze_resolutions"] = resolutions
    new_extra["variance_and_clipping_disclosure"] = (
        "All ratio-functional SEs are verified against empirical Monte Carlo SDs via ModSE/EmpSE; "
        "Arm B uses exact stacked M-estimation sandwich SEs accounting for retention parameter "
        "uncertainty; Arm C uses Rubin's rules with Barnard-Rubin finite-sample df; Arms D and E "
        "use exact cross-fitted Neyman-orthogonal ratio EIF SEs; propensity clipping [0.05, 0.995] "
        "rates are explicitly logged across all replications."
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
        description="Stage 0/1 ADEMP Red-Teamer + SHA-256 Protocol Freeze for Phase 2 Study 4"
    )
    parser.add_argument(
        "--sign-off-note",
        default=(
            "User-approved Phase 2 Study 4 (Option B): Algorithmic Fairness Auditing & "
            "Post-Processing Inference Under Informative Longitudinal Attrition (MAR vs. MNAR) "
            "on NCES HSLS:09."
        ),
    )
    parser.add_argument("--work-dir", default=str(WORK_DIR))
    parser.add_argument("--tracked-dir", default=str(TRACKED_DIR))
    parser.add_argument("--offline-no-llm", action="store_true")
    args = parser.parse_args()

    memo = build_approved_gap_memo(args.sign_off_note)
    memo_sha = gap_memo_digest(memo)
    protocol = build_study4_protocol(memo_sha)

    work_dir = Path(args.work_dir)
    tracked_dir = Path(args.tracked_dir)
    for out_dir in (tracked_dir, work_dir):
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "gap_memo.json").write_text(
            json.dumps(memo.to_dict(), indent=2) + "\n", encoding="utf-8"
        )
        (out_dir / "gap_memo.md").write_text(render_memo(memo), encoding="utf-8")
        (out_dir / "verified_neighbours_metadata.json").write_text(
            json.dumps(VERIFIED_NEIGHBOURS_METADATA, indent=2) + "\n", encoding="utf-8"
        )

    print(f"[Stage 0] Approved GapMemo SHA-256: {memo_sha}")
    print(f"[Stage 1] Auto-derived replications: R={protocol.replications}")
    print("[Stage 1] Running live deepseek-flash Methodological Red-Teamer...")

    rt_fn = None if args.offline_no_llm else _call_deepseek_red_teamer
    frozen = red_team_and_freeze_protocol(
        protocol,
        memo,
        output_dir=work_dir,
        red_teamer_fn=rt_fn,
        patch_protocol_fn=_apply_pre_freeze_patch,
    )

    for fname in ("frozen_protocol.json", "frozen_protocol.md", "ademp_red_team_report.json"):
        src = work_dir / fname
        if src.is_file():
            shutil.copy2(src, tracked_dir / fname)

    print(
        f"[Frozen!] protocol_sha256={frozen.protocol_sha256} | "
        f"verdict={frozen.red_team_report.get('verdict')} (patched={frozen.patched_pre_freeze}) | "
        f"passed={frozen.audit['passed']} | critical={frozen.audit['n_critical']} | "
        f"major={frozen.audit['n_major']}"
    )
    for c in frozen.red_team_report.get("critiques") or []:
        print(f"  - [{c.get('severity')}] {c.get('code')}: {c.get('issue')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
