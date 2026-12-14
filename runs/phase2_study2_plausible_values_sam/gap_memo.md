# Gap memo

**Gap type:** neutral_comparison  (verifiable success criterion)
**Sign-off:** approved - Owner approved via chat on 2026-12-14 ('Go with Candidate 1.' — Phase 2 Study 2 approved for protocol freeze and execution).

## Candidate contribution
A neutral comparison of latent-predictor structural regression estimators paired with large-scale assessment achievement plausible values (M = 5 PVs) under multilevel school clustering, informative complex survey weights, ordinal Likert indicators, measurement misspecification (within-block wording effects vs. cross-block criterion contamination), and PV conditioning-model uncongeniality: comparing Uncorrected Factor-Score Regression (EAP-FSR), Croon Bias-Corrected FSR with plug-in SEs (Croon-NaiveSE), Local Structural-After-Measurement with exact two-step cluster sandwich SEs (Local-SAM), Full Joint Survey-Weighted SEM (Joint-SEM), and Congenial Dual Plausible Values (Dual-PV) alongside an Oracle true-latent benchmark.

**Estimand:** Two population structural latent regression slopes predicting latent proficiency theta from two correlated latent questionnaire constructs (eta_1, eta_2, rho_12=0.45) controlling for observed covariate Z, under unit-variance latent scaling (Var(eta_1)=Var(eta_2)=1): (1) primary focal slope beta_1 (true = 0.40) and (2) correlated null slope beta_2 (true = 0.00, directly capturing cross-predictor measurement-error spillover and false-discovery inflation).

## Assumptions
- Two-level complex survey sampling of students nested in J schools with known analysis weights w_ij and observed cluster IDs, evaluated under identical survey-weighted cluster-robust sandwich variance and Rubin's rules across all M = 5 outcome PVs for every competing arm (strict Boulesteix et al., 2013 neutrality).
- Measurement models identify latent scales via unit factor variance (Var(eta_g) = 1) with positive loading orientation; ordinal 4-point Likert indicators are generated from latent continuous responses via skewed thresholds mirroring TIMSS 2023.
- Operational outcome plausible values are generated via an explicit posterior conditioning model with test reliability r_TT = 0.78 under either congenial conditioning (including X_1, X_2, Z, and school means) or uncongenial conditioning (omitting focal scale X_1).
- All competing arms share identical survey weights, identical cluster-robust degrees of freedom (Barnard-Rubin capped at J-1 for clustered designs), identical convergence tolerances, and identical Rubin's rules pooling across M = 5 PVs.

## Evidence that current methods fail
Applied ILSA studies routinely plug uncorrected EAP/WLE questionnaire scores (such as TIMSS BSBGSCM/BSBGSVM) into PV regressions, inducing severe attenuation on beta_1 and spurious positive spillover onto correlated null predictors beta_2. Meanwhile, Croon-FSR with plug-in SEs ignores Step-1 measurement estimation uncertainty and undercovers at low reliability (Can & Rosseel, 2025; Bogaert et al., 2026); Full Joint SEM suffers cross-block misspecification contagion when a secondary indicator correlates with the outcome (Rosseel & Loh, 2024) and small-J/low-reliability instability; Dual Plausible Values incur finite-M (M = 5) Monte Carlo imputation variance loss (Jewsbury et al., 2025); and no existing neutral study evaluates these five competing paradigms jointly under multilevel clustering, informative survey weights, within-block vs. cross-block misspecification, and PV uncongeniality.

## Nearest neighbours (what each leaves open)
- **Rosseel & Loh (2024) — A Structural After Measurement Approach to Structural Equation Modeling (Psychological Methods, 29(3), 561-588)** - Introduced global and local Structural-After-Measurement (SAM) two-step SEM estimation, demonstrating finite-sample convergence stability and robustness to cross-block measurement misspecification contagion relative to joint SEM.
  - leaves open: Evaluated exclusively under i.i.d. unweighted observed outcomes; does not combine Local-SAM with large-scale assessment plausible values (Rubin's rules), complex survey weights with multilevel school clustering, or operational PV uncongeniality.
  - https://doi.org/10.1037/met0000503
- **Can & Rosseel (2025) — Evaluating the Standard Error Estimation of the Local Structural-After-Measurement (LSAM) Approach in Structural Equation Modeling (Methodology, 21(4), 249-285)** - Compared naive one-step vs. exact two-step standard errors for Local-SAM and documented undercoverage when Step-1 measurement uncertainty is ignored.
  - leaves open: Restricted to single-level unweighted i.i.d. data without outcome plausible values, complex survey sampling weights, school clustering, or comparison against dual plausible values.
  - https://doi.org/10.5964/meth.16517
- **Bogaert, Loh & Rosseel (2026) — Consistent Factor Score Regression: A Better Alternative for Uncorrected Factor Score Regression? (Educational and Psychological Measurement, 86(4), 674-713)** - Benchmarked Croon bias-corrected factor score regression against uncorrected FSR and joint SEM across sample sizes and reliability levels.
  - leaves open: Did not evaluate complex survey weights, multilevel clustering, achievement plausible values (Rubin's rules pooling or PV uncongeniality), or within-block versus cross-block measurement misspecification trade-offs.
  - https://doi.org/10.1177/00131644251399588
- **Fontana Vieira, Slupphaug & Rosseel (2026) — Evaluating Local Structural-After-Measurement and Traditional Approaches for the Estimation of Complex Nonlinear Effects Among Latent Variables (Psychological Methods, 31(6), 1531-1583)** - Evaluated Local-SAM against traditional latent-variable estimators for nonlinear and interaction structural effects.
  - leaves open: Focused on i.i.d. nonlinear SEM without large-scale assessment plausible values, informative survey weights, cluster-robust/jackknife variance estimation, or TIMSS/PISA ordinal mixed-wording scales.
  - https://doi.org/10.1037/met0000851
- **Bhaktha & Lechner (2021) — To Score or Not to Score? A Simulation Study on the Performance of Test Scores, Plausible Values, and SEM, in Regression With Socio-Emotional Skill or Personality Scales as Predictors (Frontiers in Psychology, 12, 679481)** - Compared sum scores, EAP/WLE factor scores, predictor plausible values, and single-level SEM when socio-emotional scales serve as regression predictors.
  - leaves open: Predated Rosseel & Loh's Local-SAM and Croon-FSR comparisons; analyzed single-level unweighted i.i.d. observed outcomes without outcome plausible values, complex survey weights, measurement misspecification contagion, or PV uncongeniality.
  - https://doi.org/10.3389/fpsyg.2021.679481
- **Jehangir & Fox (2026) — Plausible Values and Multilevel Models in Large-Scale Assessments (Journal of Educational and Behavioral Statistics, 51(4), 845-874)** - Analyzed bias and variance properties of multilevel modeling with large-scale assessment plausible values when conditioning models differ from secondary models.
  - leaves open: Treated predictors as observed covariates rather than multi-indicator latent questionnaire constructs subject to measurement error, wording effects, or cross-block misspecification; did not compare Local-SAM, Croon-FSR, Joint Survey-SEM, and Dual Plausible Values.
  - https://doi.org/10.3102/10769986251348679
- **Jewsbury, McCaffrey & Jia (2025) — How Many Plausible Values? (Journal of Educational Measurement, 62(4), 531-558)** - Quantified Monte Carlo imputation variance loss when secondary ILSA analyses use small numbers of plausible values (M = 5 vs. M = 10 or 20) under Rubin's rules.
  - leaves open: Addressed achievement outcome plausible values only; did not evaluate compounding finite-M imputation noise in Dual Plausible Values (latent predictors + outcome PVs) versus analytical two-step Local-SAM or Joint Survey-SEM.
  - https://doi.org/10.1111/jedm.70000

## What the study would show
- Simulation: Exact bias, RMSE, empirical SE, mean model SE, 95% CI coverage, convergence rate (all with Morris et al., 2019 MCSEs and 2xMCSE pairwise separability) across 25 preregistered scenarios (1 i.i.d. unweighted null baseline + 24 clustered survey-weighted factorial scenarios crossing J in {40, 120}, reliability/length (K=4, lambda=0.55) vs (K=8, lambda=0.75), measurement misspecification in {clean, within_wording, cross_contam}, and PV conditioning in {congenial, uncongenial}) x 2 focal estimands (beta_1=0.40, beta_2=0.00) x 6 arms = 300 cell-arm evaluations at R = 1,900 replications.
- Real data: Whether the five latent-predictor PV estimators diverge substantively in point estimates, standard errors (comparing survey cluster sandwich vs. exact IEA Jackknife Repeated Replication across 106 JKZONE strata), and inference on public-use TIMSS 2023 Grade 8 United States data (n = 6,817 complete-case students in J = 209 schools) regressing 5 Mathematics PVs (BSMMAT01-05) on 8-item mixed-wording Mathematics Confidence (BSBM22A-H) and 9-item Mathematics Valuing (BSBM23A-I) controlling for Home Educational Resources (BSBGHER) and Student Sex.

## Success criteria
- All 25 preregistered scenarios (50 estimand cells x 6 arms = 300 cell-arm evaluations) execute to the MCSE-derived target R = 1,900 (95% coverage MCSE = 0.005) with zero silent deviations from the SHA-256 frozen protocol.
- Under clean congenial clustered regimes, Local-SAM and Joint-SEM achieve nominal 95% CI coverage within 2xMCSE while demonstrating distinct, interpretable trade-offs against EAP-FSR (attenuation + beta_2 Type I spillover), Croon-NaiveSE (plug-in SE undercoverage at low reliability), and Dual-PV (finite-M=5 imputation variance penalty).
- Under cross-block criterion contamination, Local-SAM significantly reduces bias on beta_1 relative to Joint-SEM (>2xMCSE), whereas under within-block wording misspecification and clean specification, Joint-SEM matches or outperforms Local-SAM, documenting a genuine non-universal-winner decision map.
- TIMSS 2023 Grade 8 USA empirical application reports all five estimators under official TOTWGT + Rubin's rules with both cluster-robust sandwich and 106-zone IEA JRR SEs, plus a wording-adjusted CFA sensitivity check and benchmark against TIMSS official IRT scale scores.

## Kill criteria
- If uncorrected EAP-FSR maintains nominal 95% CI coverage within 2xMCSE on beta_1 under the clean low-reliability (K=4, lambda=0.55) congenial regime, the measurement-error attenuation premise is falsified and the study terminates.
- If Local-SAM and Joint-SEM remain indistinguishable within 2xMCSE on both bias and RMSE across ALL misspecification scenarios (clean, within-block wording, and cross-block contamination), the misspecification-trade-off premise is falsified.
- If any non-oracle arm cannot be evaluated with identical survey weights, cluster-robust degrees of freedom, and Rubin's rules across M = 5 PVs, neutrality fails and the study halts before reporting.

## When the new method should NOT win
- Under the clean i.i.d. unweighted null baseline and clean clustered congenial regimes (especially J=120, K=8), where full-information Joint-SEM is the maximum-likelihood estimator and should match or beat Local-SAM on efficiency/RMSE.
- Under strictly within-block wording misspecification inside focal Block 1 (orthogonal to Y), where Joint-SEM borrows cross-block information from (eta_2, Z, Y) to anchor Block 1 loadings and can exhibit smaller bias on beta_1 than block-isolated Local-SAM.
- Under uncongenial operational outcome PVs (conditioning model omits X_1), where NO secondary estimator (including Local-SAM, Joint-SEM, or Dual-PV) can recover nominal coverage because attenuation is baked into the released plausible values.
- Under very low reliability and small J=40, where uncorrected EAP-FSR can achieve lower variance (and competitive RMSE on null beta_2 under weak cross-correlation) despite downward bias on beta_1.
