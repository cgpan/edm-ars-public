# Gap memo

**Gap type:** neutral_comparison  (verifiable success criterion)
**Sign-off:** approved - [B6] Owner-approved M5 6-domain benchmark execution

## Candidate contribution
Provides a neutral, factorial simulation-and-empirical comparison of three widely used strategies for separating within-person AR(1) carryover from between-person trait variance in short-T EMA panels with intermittent missing beeps: (A) person-mean-centered multilevel AR(1)/DSEM, (B) Nickell-bias-corrected within-person lag estimators (e.g., bias-corrected method-of-moments / dynamic-panel corrections), and (C) pooled uncentered autoregressive regression. The study quantifies bias, coverage, and variance-component recovery as a function of T, missingness mechanism, and centering choice, and illustrates the consequences on Leiden_COVID19_EMA.

**Estimand:** Within-person AR(1) carryover parameter phi_w (and between-person variance of phi_w) after separating stable between-person trait variance from within-person dynamics, plus the between-person intercept variance tau_0^2.

## Assumptions
- Stationary within-person AR(1) dynamics with person-specific intercepts and slopes
- Missing beeps are either MCAR or MAR conditional on observed history (with a structured-nonresponse stress arm)
- No unmodeled time-varying confounders beyond the lagged outcome
- Measurement error is either negligible or explicitly modeled in a sensitivity arm

## Evidence that current methods fail
Existing work documents Nickell bias in short-T dynamic panels (Breitung et al. (2021, Econometrics and Statistics)), missing-data effects on DSEM variance parameters (Fang & Wang (2024, Structural equation modeling : a multidisciplinary journal)), floor/skewness bias in multilevel AR(1) (Haqiqatkhah et al. (2023, Multivariate Behavioral Research)), and structured nonresponse sensitivity (Karnick (2026, Psychological Assessment)), but no study jointly compares person-mean-centered DSEM, Nickell-corrected within-person estimators, and pooled uncentered AR regression under short-T EMA with intermittent missing beeps.

## Nearest neighbours (what each leaves open)
- **Breitung et al. (2021, Econometrics and Statistics) — Bias-corrected method of moments estimators for dynamic panel data models** - Proposes bias-corrected method-of-moments estimators for dynamic panel data with fixed or growing T.
  - leaves open: Does not evaluate these corrections in short-T EMA settings with intermittent missing beeps or compare them against person-mean-centered DSEM and pooled uncentered AR regression.
  - doi:10.1016/J.ECOSTA.2021.07.001
- **Fang & Wang (2024, Structural equation modeling : a multidisciplinary journal) — Dynamic Structural Equation Models with Missing Data: Data Requirements on N and T** - Evaluates missing-data effects on two-level DSEM/VAR parameters as a function of N and T.
  - leaves open: Focuses on DSEM missingness requirements but does not compare centering strategies or Nickell-bias-corrected within-person estimators.
  - doi:10.1080/10705511.2023.2287967
- **Haqiqatkhah et al. (2023, Multivariate Behavioral Research) — Skewness and Staging: Does the Floor Effect Induce Bias in Multilevel AR(1) Models?** - Shows floor effects and skewness can bias multilevel AR(1) estimates.
  - leaves open: Does not address centering choice, Nickell bias, or intermittent missing beeps in short-T EMA.
  - doi:10.1080/00273171.2023.2254769
- **Schuurman (2023) — A "Within/Between Problem" Primer: About (Not) Separating Within-Person Variance and Between-Person Variance in Psychology.** - Primer on the within/between problem and the consequences of not separating variance components.
  - leaves open: Conceptual primer without a quantitative comparison of centering and bias-correction estimators under short-T missing EMA.
  - doi:10.31234/osf.io/7zgkx
- **Karnick (2026, Psychological Assessment) — When Do Missed Prompts Matter? A Simulation and Empirical Sensitivity Study of Structured Nonresponse in Intensive Longitudinal Assessment** - Simulation and empirical sensitivity study of structured nonresponse in intensive longitudinal assessment.
  - leaves open: Does not compare AR(1) centering/bias-correction estimators or provide guidance on separating carryover from trait variance.
  - doi:10.1037/pas0001513

## What the study would show
- Simulation: Under short T and high between-person variance, pooled uncentered AR regression will conflate trait variance with carryover, inflating phi; person-mean-centered DSEM will reduce but not eliminate bias when T is small and missingness is high; Nickell-corrected estimators will improve point estimation of phi_w but may have unstable variance/coverage at very short T and high missingness.
- Real data: On Leiden_COVID19_EMA, the three approaches will yield materially different within-person carryover estimates and between-person variance decompositions, with divergence largest for the shortest series and highest missingness strata; sensitivity to structured nonresponse will be visible in coverage and estimate shifts.

## Success criteria
- Quantify bias, RMSE, and CI coverage of phi_w across T, missingness rate, and mechanism for all three arms
- Demonstrate conditions under which centering and Nickell correction materially change substantive conclusions on Leiden_COVID19_EMA
- Provide actionable guidance on when each estimator is preferable in short-T EMA

## Kill criteria
- If all three arms produce indistinguishable phi_w estimates and coverage across the factorial grid, the comparison is uninformative
- If Nickell-corrected estimators fail to converge or have unusable variance estimates in >30% of short-T missingness cells
- If Leiden_COVID19_EMA lacks sufficient T or missingness variation to illustrate the divergence

## When the new method should NOT win
- When T is large (e.g., T >= 30) and missingness is low, simple person-mean-centered DSEM is adequate and Nickell correction adds unnecessary complexity
- When between-person variance is negligible, pooled uncentered AR regression may be nearly unbiased and simpler
- When missingness is MCAR and low, all methods converge and the simplest centering approach should be preferred
