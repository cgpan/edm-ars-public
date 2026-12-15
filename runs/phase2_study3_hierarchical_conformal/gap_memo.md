# Gap memo

**Gap type:** neutral_comparison  (verifiable success criterion)
**Sign-off:** approved - Owner approved via chat on 2026-12-14 ('Go for Phase 2 Study 3 with both option A and B.' — Option A Hierarchical Conformal Prediction approved for protocol freeze and execution).

## Candidate contribution
A neutral comparison of five distribution-free conformal prediction calibration procedures plus an Oracle conditional-quantile benchmark under two-level clustered educational data (students nested in schools) with unseen-school deployment, informative cluster size (ICS), school-level demographic segregation (ICC_A), and subgroup residual heteroskedasticity: comparing Student-Level Split Conformal (SCP), Student-Level Mondrian Conformal (Mondrian-SCP), Subsampled Hierarchical Conformal (HCP-Sub), Cluster-Weighted Hierarchical Conformal (HCP-CW), and Cluster-Weighted Hierarchical Mondrian Conformal (HM-CW).

**Estimand:** Two explicitly separated unseen-school predictive coverage estimands at nominal level 1 - alpha = 0.90 (alpha = 0.10): (1) Marginal unseen-school coverage P(Y_{new} in C_hat(X_{new})) under cluster-equal unseen-school deployment (draw a new school uniformly, then a student uniformly within that school), and (2) Priority-subgroup conditional coverage P(Y_{new} in C_hat(X_{new}) | A_{new} = 0) for disadvantaged/minority subgroup A = 0 on unseen schools, evaluated alongside calibration-conditional coverage dispersion (SD across calibration draws), mean interval width, width variability, and worst-group coverage gap.

## Assumptions
- Two-level hierarchical exchangeability across schools (Dunn et al., 2023; Lee et al., 2026) for unseen-school deployment, where all calibration and test schools are drawn from the same superpopulation of schools while students within schools exhibit ICC_Y, informative cluster size (n_j correlated with school residual variance and demographics), and school-level demographic segregation (ICC_A).
- Strict Boulesteix et al. (2013) neutrality: ALL five non-oracle conformal calibration arms receive the exact same frozen base regression predictor mu_hat(X, W) (cluster-grouped 5-fold CV L2-regularized quadratic Ridge regression fit on an independent training split), the exact same absolute-residual nonconformity score S_ij = |Y_ij - mu_hat(X_ij, W_j)|, and the exact same calibration schools.
- Finite-sample conformal quantile construction includes the exact +infinity point mass for each calibration unit (student or school) so theoretical guarantees hold without asymptotic approximations.

## Evidence that current methods fail
Standard student-level Split Conformal (SCP) and student-level Mondrian Conformal (Mondrian-SCP) assume student-level exchangeability; under informative cluster size where large high-resource schools have smaller residual variance than small under-resourced schools, large schools dominate student-weighted calibration quantiles and cause severe unseen-school undercoverage. Conversely, marginal Hierarchical Conformal (HCP-Sub and HCP-CW; Dunn et al., 2023; Lee et al., 2026) restores marginal unseen-school coverage but severely undercovers higher-variance protected subgroups (A = 0) when subgroup heteroskedasticity co-occurs with school segregation. Meanwhile, Cluster-Weighted Hierarchical Mondrian Conformal (HM-CW) restores subgroup coverage but suffers finite-cluster width inflation and calibration-conditional coverage dispersion when J_cal is small (J_cal = 30) and segregation leaves few schools containing A = 0 students. No neutral ADEMP comparison maps these competing trade-offs.

## Nearest neighbours (what each leaves open)
- **Dunn, Wasserman & Ramdas (2023) — Distribution-Free Prediction Sets for Two-Layer Hierarchical Models (Journal of the American Statistical Association, 118(544), 2491-2502)** - Established distribution-free conformal prediction sets for two-layer hierarchical models (pooling, subsampling-once, repeated subsampling, and double conformal) targeting marginal coverage on a new observation from a previously unseen cluster.
  - leaves open: Targets marginal unseen-cluster coverage only; does not evaluate protected-group (Mondrian) conditional coverage, school-level demographic segregation (ICC_A), group heteroskedasticity, or interactions with informative cluster size (ICS).
  - https://doi.org/10.1080/01621459.2022.2060112
- **Lee, Barber & Willett (2026) — Distribution-Free Inference With Hierarchical Data (ACM Journal of Data Science)** - Formalized hierarchical exchangeability and cluster-weighted hierarchical conformal prediction using all observations per cluster without discarding within-cluster data.
  - leaves open: Focuses on marginal coverage guarantees across new clusters; does not analyze group-conditional (protected-subgroup) validity under simultaneous demographic segregation across schools, group heteroskedasticity, and small calibration J.
  - https://doi.org/10.1145/3786352
- **Mallick, Tchetgen Tchetgen, Dobriban & Lee (2026) — Generalized Hierarchical Conformal Prediction (arXiv:2608.15500)** - Extended hierarchical conformal prediction to generalized weighting schemes and non-uniform cluster sampling structures.
  - leaves open: Does not neutrally compare student-level, Mondrian, subsampled hierarchical, cluster-weighted hierarchical, and cluster-weighted hierarchical Mondrian conformal intervals across educational segregation, ICS, and real school cohorts.
  - https://arxiv.org/abs/2608.15500
- **Principato, Stoltz, Amara-Ouali & Goude (2024) — Conformal Prediction for Hierarchical Data (Transactions on Machine Learning Research, arXiv:2411.13479)** - Studied conformal prediction algorithms and finite-sample coverage bounds for hierarchical clustered structures.
  - leaves open: Omitted protected-group conditional coverage, school-level demographic segregation, group-heteroskedastic residuals, and educational achievement early-warning data.
  - https://doi.org/10.48550/arXiv.2411.13479
- **Romano, Barber, Sabatti & Candes (2020) — With Malice Toward None: Assessing Uncertainty via Equalized Coverage (Harvard Data Science Review, 2(2))** - Introduced equalized (Mondrian group-conditional) conformal prediction to guarantee exact finite-sample coverage within each protected subgroup.
  - leaves open: Assumes i.i.d. exchangeability within each subgroup; does not account for two-level school clustering, unseen-school deployment, informative cluster size, or sparse minority school counts under segregation.
  - https://doi.org/10.1162/99608f92.03f00592
- **Gibbs, Cherian & Candes (2025) — Conformal Prediction With Conditional Guarantees (Journal of the Royal Statistical Society Series B, 87(4), 1100-1126)** - Established general conditional coverage guarantees over rich function classes and overlapping subgroups via weighted quantile regression.
  - leaves open: Assumes exchangeable student-level observations rather than two-level cluster exchangeability with informative cluster size and unseen-school generalization.
  - https://doi.org/10.1093/jrsssb/qkaf008
- **Bairaktari, Wu & Wu (2025) — Kandinsky Conformal Prediction: Beyond Class- and Covariate-Conditional Coverage (ICML 2025, arXiv:2502.17264)** - Unified class-, group-, and covariate-conditional conformal coverage under reweighted nonconformity scores.
  - leaves open: Evaluated under i.i.d. data without multilevel school clustering, informative cluster size, or unseen-school vs. within-school educational deployment.
  - https://doi.org/10.48550/arXiv.2502.17264
- **Duchi (2025) — A Few Observations on Sample-Conditional Coverage in Conformal Prediction (arXiv:2503.00220)** - Analyzed calibration-sample-conditional coverage variability (dispersion around nominal 1 - alpha across repeated calibration draws) in split conformal prediction.
  - leaves open: Analyzed i.i.d. split conformal only; did not quantify calibration-conditional coverage dispersion under small-J clustered educational settings and demographic segregation.
  - https://arxiv.org/abs/2503.00220

## What the study would show
- Simulation: Exact empirical marginal and priority-subgroup (A=0) coverage (sized to MCSE = 0.005 at nominal 0.90 -> R = 3,600 replications), calibration-conditional coverage bias, RMSE, and SD (Duchi, 2025), mean interval width, width SD, and worst-group coverage gap across 25 preregistered scenarios (1 i.i.d. homoskedastic null baseline + 24 factorial scenarios crossing J_cal in {30, 100}, ICS in {none, moderate}, demographic segregation ICC_A in {0.00, 0.30}, and heteroskedasticity/ICC_Y in {homosk_icc25, het_icc00, het_icc25}) x 2 coverage estimands x 6 arms = 300 cell-arm evaluations.
- Real data: Whether student-level, Mondrian, subsampled hierarchical, cluster-weighted hierarchical, and hierarchical Mondrian conformal prediction intervals diverge in marginal coverage, SES and URM subgroup coverage, worst-group coverage gap, interval width, and split-to-split stability on public-use NCES ELS:2002 (n = 11,610 students in J = 733 real schools F1SCH_ID) predicting 12th-grade standardized mathematics achievement across 200 repeated unseen-school splits (at both J_cal = 220 and small J_cal = 30) plus a within-seen-school split contrast.

## Success criteria
- All 25 preregistered scenarios (50 estimand cells x 6 arms = 300 cell-arm evaluations) execute to exact MCSE-derived R = 3,600 replications (MCSE = 0.005 at 0.90 coverage) with zero silent deviations from the SHA-256 frozen protocol.
- Under the null i.i.d. homoskedastic baseline, SCP achieves valid 0.90 coverage with strictly narrower/less-variable intervals than hierarchical arms; under het_icc00 without ICS, Mondrian-SCP achieves valid A=0 coverage with better efficiency than HM-CW; under homosk_icc25 + ICS, HCP-CW outperforms SCP/Mondrian-SCP on unseen-school coverage and beats HCP-Sub on calibration-conditional coverage SD and width stability; and under het_icc25 + ICS + segregation, HM-CW is the only non-oracle arm maintaining nominal A=0 coverage (>2xMCSE above Arms A-D) while incurring measurable finite-cluster width inflation at J_cal = 30.
- ELS:2002 empirical evaluation transparently reports unweighted scope, exact sample flow, real school ICCs and ICS correlations, and full 5-arm performance across SES and URM subgroups at J_cal = 220, J_cal = 30, and within-school splits.

## Kill criteria
- If student-level SCP maintains nominal 0.90 coverage within 2xMCSE on unseen schools under moderate ICS + homosk_icc25, the ICS unseen-school undercoverage premise is falsified and the study terminates.
- If marginal HCP-CW maintains nominal 0.90 conditional coverage within 2xMCSE on subgroup A=0 under het_icc25 + ICS + segregation, the group-conditional failure premise is falsified and the study terminates.
- If any non-oracle arm receives a different base predictor or calibration split, neutrality is violated and execution halts.

## When the new method should NOT win
- Under the i.i.d. homoskedastic null baseline (ICC_Y=0, ICS=none, seg=none, het=none), where Student-Level SCP is exact and achieves tighter, less variable intervals than all hierarchical and Mondrian arms.
- Under heteroskedastic i.i.d. data without ICS (het_icc00, ICS=none), where Student-Level Mondrian-SCP achieves exact subgroup coverage with narrower intervals and lower width variance than cluster-weighted HM-CW.
- Under homoskedastic clustered data with ICS (homosk_icc25, het=none), where marginal HCP-CW already achieves nominal coverage for both subgroups with substantially narrower, more stable intervals than HM-CW.
- Under small calibration school counts (J_cal = 30) combined with strong demographic segregation (ICC_A = 0.30), where HM-CW's reduced effective minority cluster count J_cal^(0) induces large finite-cluster width inflation and coverage dispersion.
