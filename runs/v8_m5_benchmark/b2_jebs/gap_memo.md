# Gap memo

**Gap type:** neutral_comparison  (verifiable success criterion)
**Sign-off:** approved - [B2] Owner-approved M5 6-domain benchmark execution

## Candidate contribution
A pre-registered ADEMP simulation and Project_STAR illustration that jointly compares three estimator families—cluster-robust fixed-effects linear regression (FE-CRVE), multilevel empirical-Bayes shrinkage (EB-LMM), and cluster-weighted cross-fitted AIPW—for both individual-average (iATE) and cluster-average (cATE) treatment effects under informative cluster size (ICS). The study clarifies which estimator targets which estimand, quantifies bias/coverage trade-offs as a function of ICS strength, cluster-size dispersion, and number of clusters, and provides practical decision rules for JEBS readers.

**Estimand:** Pair of target estimands: iATE = E[Y(1)-Y(0)] equally weighting individuals, and cATE = E_cluster[E(Y(1)-Y(0)|cluster)] equally weighting clusters, under multi-site cluster randomization with ICS.

## Assumptions
- Cluster-level randomization with no interference across clusters
- ICS is captured by cluster size S being associated with potential outcomes and/or treatment effects
- Cross-fitting for AIPW keeps whole clusters in the same fold
- FE-CRVE uses cluster-robust variance with small-sample correction
- EB-LMM assumes exchangeable cluster random effects with approximately normal random-effect distribution

## Evidence that current methods fail
Lee et al. (2025, Lee et al. (2025, Statistical Methods in Medical Research)) and Blette et al. (2025, Blette et al. (2025, Statistics in Medicine)) show that standard LMM/GEE with exchangeable correlation can be biased for both iATE and cATE under ICS, and Lee et al. (2026, Lee et al. (2026)) show that conventional LMM/GEE coefficients may not correspond to either estimand; however, no neutral head-to-head ADEMP comparison of FE-CRVE, EB-shrinkage, and cluster-weighted cross-fitted AIPW exists for both estimands simultaneously.

## Nearest neighbours (what each leaves open)
- **Lee et al. (2025, Statistical Methods in Medical Research) — What is estimated in cluster randomized crossover trials with informative sizes? A survey of estimands and common estimators** - Defines iATE, cATE, cpATE, pATE estimands and forms of informative cluster size in cluster randomized crossover trials.
  - leaves open: Does not provide a neutral ADEMP comparison of FE-CRVE, EB-shrinkage, and cross-fitted AIPW for parallel multi-site trials with ICS.
  - doi:10.1177/09622802261470087
- **Lee et al. (2026) — Include an Interaction: simple and robust causal inference in cluster randomized trials with informative cluster sizes** - Shows conventional LMM/GEE coefficients can fail to target iATE or cATE under ICS and proposes an interaction-based robust estimator.
  - leaves open: Does not compare FE-CRVE, EB-shrinkage, and cluster-weighted cross-fitted AIPW across both estimands in a factorial ADEMP design.
  - arXiv:2608.28943
- **Blette et al. (2025, Statistics in Medicine) — Evaluating Informative Cluster Size in Cluster Randomized Trials** - Evaluates ICS in CRTs and demonstrates bias of mixed-effects models and GEEs for iATE and cATE.
  - leaves open: Does not include cluster-weighted cross-fitted AIPW or a neutral comparison with FE-CRVE and EB-shrinkage.
  - doi:10.1002/sim.70762
- **Karim (2026) — Finite-population inference for cross-fitted estimators of treatment contrasts in stratified multistage surveys** - Establishes finite-population inference for cross-fitted AIPW in stratified multistage surveys with whole-cluster cross-fitting.
  - leaves open: Focuses on survey sampling rather than multi-site randomized trials with ICS and does not compare against FE-CRVE or EB-shrinkage.
  - arXiv:2610.36402
- **Bannick et al. (2023, arXiv preprint) — A General Form of Covariate Adjustment in Randomized Clinical Trials** - Studies AIPW as a general covariate-adjustment form in randomized trials.
  - leaves open: Does not address cluster-level ICS, iATE vs cATE, or comparison with FE-CRVE and EB-shrinkage.
  - arXiv:2306.10213v2

## What the study would show
- Simulation: Under strong ICS and high cluster-size dispersion, FE-CRVE and EB-LMM will show estimand-dependent bias for cATE while cluster-weighted cross-fitted AIPW will be approximately unbiased for both iATE and cATE but with higher variance at small cluster counts; under no ICS, all three will be similar and EB-shrinkage will have the smallest MSE for cATE.
- Real data: Project_STAR will exhibit modest ICS due to class-size variation; the three estimators will produce similar iATE estimates but diverging cATE estimates, with cluster-weighted AIPW and FE-CRVE differing most in schools with highly variable class sizes.

## Success criteria
- Simulation shows clear estimand-specific bias patterns for each estimator under ICS
- Coverage of 95% intervals is reported for both iATE and cATE across all arms
- Project_STAR illustration reports all three estimators with cluster-robust and cross-fitted uncertainty
- Decision rules are stated for when each estimator is preferred

## Kill criteria
- If all three estimators have indistinguishable bias and coverage across all ICS levels, the comparison is uninformative
- If cluster-weighted cross-fitted AIPW fails to converge or has unstable variance in more than 20% of simulation replicates at 20 clusters
- If Project_STAR does not exhibit any measurable ICS, the real-data illustration cannot discriminate estimators

## When the new method should NOT win
- When there is no ICS and cluster sizes are equal, EB-shrinkage or FE-CRVE will be simpler and equally efficient
- When the number of clusters is very small (<15), cluster-weighted AIPW will be unstable and FE-CRVE with small-sample correction should be preferred
- When the outcome model is correctly specified and ICS is absent, standard LMM/GEE will be adequate
