# Gap memo

**Gap type:** neutral_comparison  (verifiable success criterion)
**Sign-off:** approved - [B3] Owner-approved M5 6-domain benchmark execution

## Candidate contribution
Provides a pre-registered, factorial finite-sample benchmark of complete-case analysis, chained-equations multiple imputation (MICE), inverse-probability attrition weighting (IPW), and doubly robust AIPW sensitivity estimators for two estimands (longitudinal outcome mean and subgroup gap) across MCAR, covariate-dependent MAR, and outcome-dependent MNAR attrition. Unlike existing reviews that focus on a single method or a single missingness mechanism, this study jointly varies missingness mechanism, missingness proportion, auxiliary-variable availability, and estimator variance specification, and reports bias, RMSE, CI coverage, and Monte Carlo error for each cell. It also quantifies the practical cost of using naive versus robust variance estimators for IPW/AIPW and the sensitivity of MICE to the number of imputations and auxiliary variables.

**Estimand:** Longitudinal outcome mean at the final wave and the subgroup gap in that mean between two pre-specified groups (e.g., first-generation vs. continuing-generation students), under a target population defined by the baseline survey weights.

## Assumptions
- Baseline covariates and auxiliary variables are fully observed or missing at a negligible rate.
- For MAR arms, attrition depends on observed baseline covariates and prior-wave outcomes included in the imputation/weighting models.
- For MNAR arms, the outcome-dependent missingness model is correctly specified up to a sensitivity parameter delta.
- The outcome regression model used in AIPW is correctly specified or the attrition model is correctly specified (double robustness).
- Subgroup membership is observed for all baseline respondents.

## Evidence that current methods fail
Existing comparative reviews (Si et al. (2022, arXiv preprint), Si et al. (2022, International Statistical Review)) illustrate nonresponse bias analysis on ECLS-K but do not provide a factorial finite-sample comparison across MCAR/MAR/MNAR for both means and subgroup gaps; Metten et al. (2022, BMC Medical Research Methodology) and Metten et al. (2021, arXiv preprint) show IPW can be unstable and variance-sensitive but do not compare against AIPW sensitivity estimators; Junaid et al. (2025, Population Health Metrics) documents MICE degradation at high missingness but not against IPW/AIPW under MNAR; Salih et al. (2026, Statistics, Optimization &amp; Information Computing) and Hsu et al. (2023, Statistics in Medicine) propose MNAR sensitivity analyses but do not benchmark them against CC/MICE/IPW in a common factorial design.

## Nearest neighbours (what each leaves open)
- **Si et al. (2022, arXiv preprint) — Nonresponse Bias Analysis in Longitudinal Studies: A Comparative Review with an Application to the Early Childhood Longitudinal Study** - Comparative review of nonresponse bias analysis approaches in longitudinal studies, illustrated on ECLS-K:2011.
  - leaves open: No factorial finite-sample comparison of CC, MICE, IPW, and AIPW across MCAR/MAR/MNAR for subgroup gaps, and no guidance on variance specification or sensitivity-parameter grids.
  - arXiv:2204.07105v5
- **Metten et al. (2022, BMC Medical Research Methodology) — Inverse probability weighting to handle attrition in cohort studies: some guidance and a call for caution** - Simulation study of IPW for attrition in cohort studies with guidance and caution on response-model specification.
  - leaves open: Does not compare IPW against MICE or AIPW sensitivity estimators, does not consider subgroup gaps, and does not vary MNAR severity systematically.
  - doi:10.1186/s12874-022-01533-9
- **Metten et al. (2021, arXiv preprint) — Reflection on modern methods: a note on variance estimation when using inverse probability weighting to handle attrition in cohort studies** - Note on variance estimation when using IPW to handle attrition, recommending robust variance estimators.
  - leaves open: Does not benchmark IPW variance choices against MICE or AIPW, and does not address outcome-dependent MNAR attrition.
  - arXiv:2105.01330v1
- **Junaid et al. (2025, Population Health Metrics) — How much missing data is too much to impute for longitudinal health indicators? A preliminary guideline for the choice of the extent of missing proportion to impute with multiple imputation by chained equations** - Guideline for the extent of missingness tolerable with MICE for longitudinal health indicators.
  - leaves open: Focuses only on MICE and does not compare against IPW/AIPW or consider subgroup-gap estimands and MNAR sensitivity.
  - doi:10.1186/s12963-025-00364-2
- **Salih et al. (2026, Statistics, Optimization &amp; Information Computing) — Sensitivity analysis for missing-not-at-random mechanisms in complex survey data using delta-adjusted multiple imputation** - Delta-adjusted multiple imputation sensitivity analysis for MNAR in complex survey data.
  - leaves open: Does not provide a head-to-head finite-sample comparison with CC, IPW, and AIPW, and does not evaluate subgroup gaps or variance coverage.
  - doi:10.19139/soic-2310-5070-3694

## What the study would show
- Simulation: Under MCAR, all methods are approximately unbiased but MICE and AIPW have lower RMSE than CC when auxiliary variables are strong. Under covariate-dependent MAR, CC is biased, IPW and MICE are approximately unbiased when models include the right covariates, and AIPW retains double robustness when one model is misspecified. Under outcome-dependent MNAR, CC, MICE, and IPW are biased in the direction of the delta parameter, while AIPW with a correctly specified sensitivity model reduces bias but has higher variance; naive IPW variance underestimates sampling variability and yields undercoverage, whereas robust variance restores nominal coverage.
- Real data: On hsls09_public, the four estimators will produce materially different final-wave outcome means and subgroup gaps, with the largest divergence between CC and AIPW under plausible MNAR deltas. The sensitivity grid will show how conclusions about the subgroup gap change as delta moves from 0 to 1 SD, and robust versus naive IPW variance will change CI width and coverage diagnostics.

## Success criteria
- All four estimators are implemented with reproducible code and Monte Carlo error reported for every factorial cell.
- Bias, RMSE, CI coverage, and CI width are reported for both the overall mean and the subgroup gap.
- The AIPW sensitivity grid is reported on hsls09_public with a clear interpretation of how conclusions change with delta.
- The study identifies at least one regime where a simpler method (CC or IPW) matches AIPW within Monte Carlo error.

## Kill criteria
- If MICE, IPW, and AIPW are indistinguishable in bias and coverage across all realistic attrition proportions (20-40%) and mechanisms, the comparative contribution is not publishable.
- If the MNAR sensitivity parameter cannot be varied in a way that produces detectable bias differences on hsls09_public, the real-data illustration fails.
- If the simulation cannot distinguish naive from robust IPW variance at the available sample size, the variance component should be dropped.

## When the new method should NOT win
- When attrition is below 5% and MCAR is plausible, complete-case analysis is simpler and has negligible bias.
- When the outcome regression model is clearly misspecified and the attrition model is correctly specified, IPW may outperform AIPW in finite samples.
- When the sample size is small and the number of auxiliary variables is large, MICE may be unstable and CC may have lower RMSE.
