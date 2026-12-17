# Gap memo

**Gap type:** neutral_comparison  (verifiable success criterion)
**Sign-off:** approved - [B1] Owner-approved M5 6-domain benchmark execution

## Candidate contribution
A factorial simulation and TIMSS 2023 empirical comparison of three secondary-regression estimators for ordinal multi-item scales under varying reliability, item skewness, and cluster ICC: (1) Croon bias-corrected two-step factor-score regression, (2) plausible-value imputation with Rubin pooling, and (3) uncorrected factor-score regression as a baseline. The study derives finite-sample bias and coverage conditions for each estimator when the measurement model is ordinal (WLSMV/polychoric) and the structural model includes school-level clustering, and provides practical decision rules for Psychometrika readers.

**Estimand:** Population structural regression coefficient beta relating a latent predictor eta to a latent outcome zeta (or observed outcome) in a two-level model with ordinal indicators, plus its standard error and 95% confidence-interval coverage.

## Assumptions
- Ordinal indicators follow a graded response / ordinal CFA model with configural invariance across clusters.
- Cluster-level latent means may vary; within-cluster measurement model is correctly specified.
- Plausible values are drawn from the posterior of the latent variable conditional on item responses and covariates.
- Croon correction uses consistent estimates of factor-score reliability and measurement-error covariance.

## Evidence that current methods fail
Existing work compares factor-score regression and SEM mostly for continuous indicators and single-level data (Bogaert et al. (2022, Educational and Psychological Measurement), Bogaert et al. (2026, Educational and Psychological Measurement), Williams et al. (2024, Clinical psychological science : a journal of the Association for Psychological Science)); multilevel factor-score regression (Devlieger & Rosseel (2020, Multivariate Behavioral Research)) and plausible-value generation for multilevel models (Zheng (2023, British Journal of Mathematical & Statistical Psychology)) are developed separately, and ordinal factor analysis identification/scaling issues (Merkle et al. (2025, arXiv preprint), Marôco (2024, Stats)) are not integrated into a unified comparison of secondary-regression estimators under clustering.

## Nearest neighbours (what each leaves open)
- **Bogaert et al. (2022, Educational and Psychological Measurement) — A Small Sample Correction for Factor Score Regression** - Small-sample correction for factor-score regression and comparison with Croon's method.
  - leaves open: Does not address ordinal indicators, clustering, or plausible-value imputation.
  - doi:10.1177/00131644221105505
- **Devlieger & Rosseel (2020, Multivariate Behavioral Research) — Multilevel Factor Score Regression** - Multilevel factor-score regression extending Croon's approach.
  - leaves open: Does not compare against plausible-value imputation or ordinal measurement models.
  - doi:10.1080/00273171.2019.1661817
- **Zheng (2023, British Journal of Mathematical & Statistical Psychology) — On generating plausible values for multilevel modelling with large-scale-assessment data.** - Plausible-value generation for multilevel modeling in large-scale assessments.
  - leaves open: Focuses on PV generation, not on head-to-head comparison with Croon-corrected two-step estimators under ordinality.
  - doi:10.1111/bmsp.12326
- **Bogaert et al. (2026, Educational and Psychological Measurement) — Consistent Factor Score Regression: A Better Alternative for Uncorrected Factor Score Regression?** - Consistent factor-score regression as an alternative to uncorrected FSR.
  - leaves open: Single-level, continuous-indicator focus; no ordinal or clustered comparison.
  - doi:10.1177/00131644251399588
- **Merkle et al. (2025, arXiv preprint) — Identification and Scaling of Latent Variables in Ordinal Factor Analysis** - Identification and scaling issues in ordinal factor analysis.
  - leaves open: Does not evaluate downstream structural regression estimators or clustering.
  - arXiv:2501.06094v3

## What the study would show
- Simulation: Bias, RMSE, and CI coverage of beta across reliability, skewness, and ICC; expected to show Croon correction removes attenuation bias at high reliability but degrades under severe skewness and high ICC, while PV imputation has higher variance but better coverage when the ordinal posterior is well approximated.
- Real data: On TIMSS 2023 Grade 8 mathematics, comparing school-context regression coefficients estimated via the three approaches using ordinal multi-item scales and 5 plausible values, quantifying practical differences in beta, SE, and substantive conclusions.

## Success criteria
- Simulation identifies clear regimes where each estimator achieves nominal 95% CI coverage.
- Empirical TIMSS 2023 illustration shows non-trivial differences among estimators that are explained by simulation findings.
- Decision rules are stated in terms of reliability, skewness, and ICC thresholds.

## Kill criteria
- All three estimators produce indistinguishable bias and coverage across the entire factorial grid.
- Croon correction fails to improve over uncorrected FSR even at high reliability.
- PV imputation cannot be implemented reliably for ordinal indicators in the available software.

## When the new method should NOT win
- When indicators are continuous and reliability is high, uncorrected FSR may be adequate and simpler.
- When ICC is near zero and sample size is large, single-level PV imputation may match Croon correction with less complexity.
- When the measurement model is misspecified, no two-step correction is guaranteed to outperform full-information SEM.
