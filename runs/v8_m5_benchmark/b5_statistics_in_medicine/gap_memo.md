# Gap memo

**Gap type:** neutral_comparison  (verifiable success criterion)
**Sign-off:** approved - [B5] Owner-approved M5 6-domain benchmark execution

## Candidate contribution
A neutral comparison of Taylor linearization sandwich SEs and delete-a-group jackknife replicate variance estimation for design-weighted regression, focusing on how the number of PSUs per stratum, stratification strength, and informative sampling affect SE calibration and CI coverage. The study identifies practical thresholds where sandwich SEs become unreliable and jackknife is necessary, using ESS Round 6 as a cross-national illustration.

**Estimand:** Design-based sampling variance of regression coefficients beta and coverage of 95% confidence intervals under stratified multistage sampling.

## Assumptions
- The survey design is stratified with clusters (PSUs) and unequal inclusion probabilities.
- Taylor sandwich SEs rely on asymptotic normality and correct linearization of the weighted regression estimator.
- Delete-a-group jackknife replicate weights are constructed by deleting groups of PSUs within strata.
- Informative sampling may induce correlation between weights and outcomes.

## Evidence that current methods fail
Zheng et al. (2026, Large-scale Assessments in Education) notes sandwich SE implementation challenges with stratification and weighting and that replicate methods are often misunderstood; Beaumont & Émond (2022, Stats) develops bootstrap variance for multistage designs but does not compare delete-a-group jackknife to sandwich SEs for regression; Smith et al. (2021, Health Services Research) uses jackknife repeated replication without a systematic comparison to sandwich SEs; no study quantifies PSU-count thresholds for sandwich SE reliability under informative sampling.

## Nearest neighbours (what each leaves open)
- **Zheng et al. (2026, Large-scale Assessments in Education) — When the sandwich makes you hesitate, replicate: on sampling variance estimation of multilevel models under complex sample design** - Discusses sandwich vs replicate variance estimation for multilevel models under complex designs.
  - leaves open: Does not provide a systematic comparison of sandwich SEs and delete-a-group jackknife for linear regression across PSU-count and stratification conditions.
  - doi:10.1186/s40536-026-00285-y
- **Beaumont & Émond (2022, Stats) — A Bootstrap Variance Estimation Method for Multistage Sampling and Two-Phase Sampling When Poisson Sampling Is Used at the Second Phase** - Develops bootstrap variance estimation for multistage and two-phase sampling.
  - leaves open: Does not compare delete-a-group jackknife to Taylor sandwich SEs or evaluate PSU-count thresholds.
  - doi:10.3390/stats5020019
- **Smith et al. (2021, Health Services Research) — Fitting marginalized two-part models to semicontinuous survey data arising from complex samples.** - Applies jackknife repeated replication to two-part models in complex surveys.
  - leaves open: Does not compare jackknife to sandwich SEs or study PSU-count effects on SE calibration.
  - doi:10.1111/1475-6773.13648
- **Gerber (2026) — Design-Based Variance Estimation for Modern Heterogeneity-Robust Difference-in-Differences Estimators** - Develops design-based variance estimation for heterogeneity-robust DiD estimators under complex surveys.
  - leaves open: Focuses on DiD estimators, not a neutral comparison of sandwich vs jackknife for regression under varying PSU counts.
  - arXiv:2605.04124

## What the study would show
- Simulation: With few PSUs per stratum, Taylor sandwich SEs undercover and can be unstable, while delete-a-group jackknife yields better-calibrated coverage; as PSU counts increase, sandwich and jackknife SEs converge; strong stratification amplifies sandwich SE miscalibration; informative sampling increases variance but affects both estimators similarly; G=20 jackknife improves stability over G=10 at higher cost.
- Real data: On ESS Round 6, countries with small PSU counts per stratum show larger discrepancies between sandwich and jackknife SEs; cross-national variation in design complexity illustrates when jackknife is necessary; regression coefficients are similar across arms but CI widths differ.

## Success criteria
- Simulation quantifies SE ratio and coverage across PSU-count and stratification conditions.
- Real-data analysis demonstrates practical differences between sandwich and jackknife SEs on ESS_Round_6_2012.
- Identification of PSU-count thresholds where sandwich SEs become unreliable.
- Reproducible implementation of delete-a-group jackknife for ESS design.

## Kill criteria
- If sandwich and jackknife SEs are nearly identical across all PSU-count conditions, the comparison is uninformative.
- If ESS_Round_6_2012 lacks sufficient design information to construct delete-a-group jackknife replicates, the candidate must be revised or killed.
- If coverage differences are negligible even with few PSUs, the study lacks practical impact.

## When the new method should NOT win
- When the number of PSUs per stratum is large, Taylor sandwich SEs are computationally simpler and asymptotically equivalent to jackknife.
- When the design is simple random sampling, model-based SEs are adequate and jackknife is unnecessary.
- When computational cost is prohibitive and PSU counts are moderate, sandwich SEs may be a reasonable compromise.
