# Gap memo

**Gap type:** neutral_comparison  (verifiable success criterion)
**Sign-off:** approved - User-approved Phase 2 Study 4 (Option B): Algorithmic Fairness Auditing & Post-Processing Inference Under Informative Longitudinal Attrition (MAR vs. MNAR) on NCES HSLS:09.

## Candidate contribution
Preregistered ADEMP neutral comparison of five missing-outcome algorithmic fairness auditing estimators (Complete-Case, Stabilized Parametric IPCW, Parametric Multiple Imputation with Rubin's rules, Cross-Fitted Parametric DR-AIPW, and Cross-Fitted Flexible Spline-Interaction DR-AIPW) plus a Full-Cohort Oracle for Equal Opportunity (delta_TPR), False Positive Rate Parity (delta_FPR), and downstream Hardt-Price-Srebro post-processing threshold distortion across MCAR, linear and nonlinear near-positivity MAR, single/dual nuisance misspecification, and moderate outcome-dependent MNAR, validated on public-use NCES HSLS:09 with official W4W1STU + 200-BRR benchmark and odds-ratio MNAR tipping-point sensitivity curves (Gamma).

**Estimand:** Primary: Equal Opportunity gap delta_TPR = TPR_1 - TPR_0 and False Positive Rate gap delta_FPR = FPR_1 - FPR_0 of a frozen baseline early-warning binary classifier Y_hat. Secondary: downstream Hardt-Price-Srebro (2016) post-processing residual unfairness delta_PP = |TPR_1_true(tau_0) - TPR_0_true(t_hat_0)|.

## Assumptions
- Baseline covariates X, protected attribute A, and frozen early-warning risk score S_hat are completely observed at baseline; follow-up outcome Y is observed iff R=1.
- Under MAR regimes: conditional ignorable retention R _|_ Y | (X, A) with probabilistic positivity 0 < pi(X, A) < 1 (stressed to near-positivity min pi = 0.05).
- Under MNAR regime: ignorable retention is explicitly violated via differential outcome-dependent dropout (-0.90*Y - 1.10*(1-A)*Y + 0.90*X1*Y) to demonstrate honest breakdown of all MAR estimators on both delta_TPR and delta_FPR and motivate Gamma tipping-point sensitivity bounds.
- Student-level longitudinal cohort evaluation; predictive fairness auditing (not causal).

## Evidence that current methods fail
Longitudinal educational panels exhibit 20-40% strongly differential follow-up attrition (e.g., NCES HSLS:09 exhibits 25.8% overall attrition on 2016 postsecondary enrollment: 29.4% low-SES vs 22.2% high-SES, 34.1% bottom 9th-grade math quartile vs 17.7% top quartile, and 28.4% URM vs 24.8% non-URM). Naive complete-case auditing conditions on R=1 and distorts group-conditional TPR/FPR ratios and downstream threshold post-processing, while single-nuisance MAR estimators fail under misspecification or near-positivity.

## Nearest neighbours (what each leaves open)
- **Coston, Rambachan & Chouldechova (2021, ICML)** - Characterizes fairness metrics over the Rashomon set of accurate models under deterministic decision-induced selective labels using counterfactual risk framing.
  - leaves open: Targets single-decision selective-label screening (structural positivity failure when D=0) rather than probabilistic longitudinal panel attrition (0 < pi(X,A,S) < 1) and does not compare finite-sample frequentist CI coverage across CC, IPCW, MI, parametric DR-AIPW, and flexible cross-fitted DR-AIPW or post-processing drift.
  - arXiv:2101.00352
- **Rambachan, Coston & Kennedy (2022, Review of Economics and Statistics)** - Develops partial-identification bounds and doubly robust sensitivity inference for algorithmic evaluation under unobserved confounding in selective-label regimes.
  - leaves open: Focuses on asymptotic partial-identification theory for decision-gated outcomes rather than a preregistered ADEMP finite-sample neutral comparison of standard missing-data fairness auditors (CC, IPCW, MI, parametric DR, flexible DR) under longitudinal educational attrition, near-positivity, dual misspecification, and Hardt-Price-Srebro post-processing.
  - doi:10.1162/rest.a.1815
- **Gao & Gronsbell (2025, Biometrics)** - Proposes semi-supervised debiased inference for algorithmic fairness auditing combining a small actively labeled validation set with large unlabeled data.
  - leaves open: Assumes known/MCAR or auditor-controlled labeling probabilities rather than passive, strongly differential longitudinal student attrition under nonlinear MAR near-positivity, nuisance misspecification, and non-ignorable MNAR dropout.
  - doi:10.1093/biomtc/ujag142
- **Liu, Molinari & Velez (2026, arXiv)** - Derives sharp identification regions and inference for accuracy-fairness frontiers under selective labels.
  - leaves open: Addresses econometric frontier identification under decision censoring rather than finite-sample bias, RMSE, 95% CI coverage, SE calibration, and post-processing threshold distortion of competing missing-data estimators in educational panels.
  - arXiv:2606.14977
- **Kallus, Mao & Zhou (2022, Management Science)** - Derives partial-identification bounds for algorithmic disparity when protected group membership A is unobserved and inferred via auxiliary proxy data.
  - leaves open: Studies unobserved protected attributes A with observed outcomes Y, whereas longitudinal educational early-warning panels observe (X, A, S_hat) completely at baseline and suffer 20-40% differential missingness in the future outcome Y.
  - arXiv:1906.00285
- **Fogliato, Chouldechova & G'Sell (2020, AISTATS)** - Analyzes sensitivity of TPR/FPR fairness audits when observed proxy labels Y* suffer differential measurement error relative to true outcome Y.
  - leaves open: Models noisy observed proxy labels rather than longitudinal unit nonresponse (missing Y with R=0), inverse-probability/multiple-imputation/AIPW ratio estimators, or post-processing threshold miscalibration.
  - arXiv:2003.13808

## What the study would show
- Simulation: A sharp multi-way neutral trade-off across 25 scenarios (50 estimand cells, 300 cell-arm evaluations, R=1,900 replications, 95% CI coverage MCSE <= 0.005): Complete-Case wins on efficiency under MCAR; Parametric MI wins on RMSE under well-specified MAR near-positivity; IPCW survives outcome misspecification while MI survives retention misspecification; Parametric DR-AIPW survives either single misspecification; ONLY Cross-Fitted Flexible Spline DR-AIPW rescues dual parametric misspecification under MAR; and ALL five MAR arms break down under moderate MNAR.
- Real data: On public-use NCES HSLS:09 (n=21,444 baseline students, 15,909 retained at 2016 follow-up, 25.8% real differential attrition), how Complete-Case, IPCW, MI, Parametric DR-AIPW, Flexible DR-AIPW, and NCES's official W4W1STU + 200-BRR longitudinal weighted benchmark diverge in estimated delta_TPR, delta_FPR, and Hardt-Price-Srebro post-processing thresholds for Low-SES vs High-SES and URM vs Non-URM, plus exact MNAR tipping-point odds ratios Gamma* required to nullify or reverse each estimated fairness gap.

## Success criteria
- Zero universal winner across MCAR, MAR near-positivity, single/dual misspecification, and MNAR; every arm achieves nominal ~95% coverage in its theoretical validity regime with calibrated SEs (ModSE/EmpSE near 1.0).
- Clear separation (> 2xMCSE) exposing single-nuisance fragility, double robustness, flexible cross-fitted rescue under dual misspecification, downstream post-processing distortion, and honest MAR failure under MNAR.

## Kill criteria
- K1 (No MAR Distortion Kill): Abort if Complete-Case (Arm A) maintains |bias| < 0.015 and 95% coverage >= 0.92 on both delta_TPR and delta_FPR under MAR_35pct_nearpos.
- K2 (No MNAR Breakdown Kill): Abort if MAR-based cross-fitted DR-AIPW (Arms D and E) maintains 95% coverage >= 0.92 on both delta_TPR and delta_FPR under MNAR_35pct (confirming non-ignorable dropout genuinely breaks MAR identification).
- K3 (No Double-Robustness Separation Kill): Abort if IPCW (Arm B) maintains coverage >= 0.92 on both estimands under pi_misspec OR MI (Arm C) maintains coverage >= 0.92 on both estimands under m_misspec in MAR_35pct_nearpos (ensuring misspecification regimes are non-vacuous).

## When the new method should NOT win
- Under MCAR null attrition: Complete-Case (Arm A) is strictly simpler and tighter than weighted or flexible cross-fitted DR-AIPW.
- Under well-specified outcome models with near-positivity MAR: Parametric MI (Arm C) achieves lower RMSE and narrower valid 95% CIs than IPCW and both DR-AIPW variants.
- Under moderate outcome-dependent MNAR: neither Parametric nor Flexible DR-AIPW is valid; all MAR estimators fail and require explicit MNAR tipping-point sensitivity bounds.
