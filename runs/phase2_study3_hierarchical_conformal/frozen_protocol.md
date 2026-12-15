# Simulation protocol: Group-Conditional Conformal Prediction Under Multilevel Clustering, Informative Cluster Size, and School-Level Demographic Segregation: A Neutral Comparison

**Gap type:** neutral_comparison
**Neutral comparison:** yes
**Gap memo:** 45febd02b25238267106b9a53c508bc0c889fa2d7e7c6d38254a770108e80a09

## A - Aims
Neutrally compare five distribution-free conformal prediction calibration arms plus an Oracle conditional-quantile benchmark at nominal 90% coverage (alpha = 0.10) under two-level clustered educational data deployed to previously unseen schools. Specifically evaluate: (1) unseen-school marginal undercoverage of student-level Split Conformal (SCP) and Mondrian-SCP under informative cluster size (ICS); (2) stability and efficiency gains of Cluster-Weighted Hierarchical Conformal (HCP-CW) over Repeated-Subsampling Hierarchical Conformal (HCP-Sub); (3) priority-subgroup (A = 0) undercoverage of marginal hierarchical conformal (HCP-Sub, HCP-CW) under subgroup heteroskedasticity and school-level demographic segregation; (4) finite-cluster width inflation and calibration-conditional coverage dispersion of Cluster-Weighted Hierarchical Mondrian Conformal (HM-CW) when J_cal = 30 under strong segregation; and (5) empirical performance on unweighted NCES ELS:2002 predicting 12th-grade mathematics achievement across unseen schools.

## D - Data-generating mechanism
Two-level hierarchical regression DGP with independent training schools (J_train = 50), calibration schools (J_cal in {30, 100}), and unseen test evaluation (1 fresh target test draw for exact marginal/subgroup Bernoulli coverage MCSE plus a large unseen-school evaluation batch of J_test = 200 schools for calibration-conditional coverage SD and interval width). Each school j draws latent school resource/size factor U_j ~ N(0, 1) and independent demographic segregation effect V_j ~ N(0, 1). Cluster size n_j is either non-informative (ICS=none: UniformInt[10, 20], mean 15) or informative (ICS=moderate: round(clip(15 * exp(0.60 * U_j), 5, 60))), so large high-resource schools (U_j > 0) have more students and lower residual variance sigma_sch(U_j) = exp(-0.35 * U_j) (under ICS=moderate; sigma_sch = 1 under ICS=none). Protected binary attribute A_ij in {0, 1} (A=0 focal priority group, marginal prevalence ~= 0.30) is either unsegregated (seg=none: P(A_ij=0|j)=0.30, ICC_A=0) or strongly segregated across schools (seg=high: logit P(A_ij=0|j) = -1.05 - 0.80*U_j + 1.10*V_j, yielding ICC_A ~= 0.30 and concentrating A=0 in smaller under-resourced schools). Individual covariates X_ij = (X_ij1, X_ij2) ~ N(0.30*U_j*1_2, I_2), with observed school proxy W_j = 0.70*U_j + sqrt(1-0.49)*xi_j. Outcome is Y_ij = 0.60*X_ij1 + 0.40*X_ij2 + 0.25*(X_ij1^2 - 1) + 0.40*U_j + b_j + sigma_sch(U_j)*sigma_grp(A_ij)*eps_ij, where eps_ij ~ N(0, 1-ICC_Y) and b_j ~ N(0, ICC_Y * sigma_sch(U_j)^2 * sigma_grp_bar_j^2) (with Var(b_j) scaled by school variance factor). Heteroskedasticity & ICC_Y take 3 regimes: (a) homosk_icc25 (ICC_Y=0.25, sigma_grp=(1.0, 1.0)); (b) het_icc00 (ICC_Y=0.00, sigma_grp=(1.45, 0.85), ratio 1.71); (c) het_icc25 (ICC_Y=0.25, sigma_grp=(1.45, 0.85), ratio 1.71). Full preregistered grid: 1 explicit i.i.d. homoskedastic null baseline (J_cal=100, ICC_Y=0, ICS=none, seg=none, het=none) + 24 factorial scenarios (J_cal in {30, 100} x ICS in {none, moderate} x seg in {none, high} x regime in {homosk_icc25, het_icc00, het_icc25}) = 25 scenarios x 2 focal coverage estimands (marg_cov, subgrp_A0_cov) = 50 DGP-estimand cells x 6 arms = 300 cell-arm evaluations, with 10 focal headline cells bound to Table 1 and all 50 cells archived.

## E - Estimands
Two unseen-school 90% predictive coverage estimands (target 1 - alpha = 0.90, alpha = 0.10): (1) marg_cov: cluster-equal marginal coverage on a randomly drawn unseen school and random student within that school, and (2) subgrp_A0_cov: conditional coverage for priority subgroup A = 0 on unseen schools (drawn by selecting uniformly among unseen schools containing A=0, then uniformly among A=0 students within that school). Each cell reports exact empirical coverage (MCSE = 0.005 at R = 3,600), calibration-conditional coverage bias (mean(C_r) - 0.90), calibration-conditional coverage RMSE, calibration-conditional coverage SD (empirical_se, Duchi 2025), mean interval width (and width MCSE/SD), and worst-group coverage gap.

## M - Methods
Six arms evaluated under strict Boulesteix et al. (2013) neutrality: every non-oracle arm (A-E) uses the exact same base regression predictor mu_hat(X, W) (cluster-grouped 5-fold CV quadratic-basis Ridge regression with alpha in {0.1, 1.0, 10.0} trained on the independent J_train=50 split), the exact same nonconformity score S_ij = |Y_ij - mu_hat(X_ij, W_j)|, and the exact same calibration set: (1) Arm_A_SCP: Student-level Split Conformal (Lei et al., 2018) with equal student weight 1/(N_cal + 1) and global (1-alpha) quantile; (2) Arm_B_Mondrian_SCP: Student-level Mondrian Conformal (Romano et al., 2020) with subgroup-specific equal student weight 1/(N_cal^(a) + 1) per A=a; (3) Arm_C_HCP_Sub: Subsampled Hierarchical Conformal (Dunn et al., 2023, JASA) averaging exact conformal p-values across B = 25 repeated 1-student-per-school subsamples (exact finite-sample unseen-school threshold, marginal only); (4) Arm_D_HCP_CW: Cluster-Weighted Hierarchical Conformal (Lee et al., 2026; Mallick et al., 2026) assigning weight 1/((J_cal + 1) * n_j) to every student in calibration school j plus mass 1/(J_cal + 1) at +infinity, marginal quantile; (5) Arm_E_HM_CW: Cluster-Weighted Hierarchical Mondrian Conformal assigning within-subgroup cluster-equal weight 1/((J_cal^(a) + 1) * n_{ja}) across the J_cal^(a) calibration schools containing at least one A=a student plus mass 1/(J_cal^(a) + 1) at +infinity (falling back transparently to global HCP-CW only if J_cal^(a) < 10 so infinite intervals are tracked and fallback rate is reported); (6) Arm_O_Oracle: Exact analytical 90% conditional residual half-width of the true DGP.

## P - Performance measures
- 90% prediction interval coverage: target MCSE 0.005, assuming 0.9 -> 3600 replications

**Replications for the run:** 3600
**Seeds:** 20261218, 20261219, 20261220
**Software:** Python 3.12 (NumPy/SciPy/pandas/matplotlib) with deterministic SeedSequence per scenario

## Scenarios
- Null i.i.d. homoskedastic baseline (J_cal=100, ICC_Y=0, ICS=none, seg=none, het=none — where SCP is exact and achieves narrowest, most stable intervals)
- Heteroskedastic i.i.d. without ICS (het_icc00, ICS=none — where student-level Mondrian-SCP achieves valid A=0 coverage with higher efficiency than HM-CW)
- Homoskedastic clustered with moderate ICS (homosk_icc25, ICS=moderate — where SCP/Mondrian-SCP undercover unseen schools and HCP-CW beats HCP-Sub on width stability while beating HM-CW on width)
- Simultaneous clustering + moderate ICS + demographic segregation + group heteroskedasticity (het_icc25, ICS=moderate, seg=high — where Arms A-D all undercover A=0 and only HM-CW restores A=0 validity)
- Small calibration school count (J_cal=30) under high demographic segregation (ICC_A=0.30) — testing HM-CW finite-cluster width inflation, fallback rate, and calibration-conditional coverage dispersion
- Real-data unweighted NCES ELS:2002 application (F1SCH_ID real schools, n=11,610 in J=733 schools, predicting F1TXMSTD across 200 unseen-school splits at J_cal=220 and J_cal=30 plus within-school split contrast)

## Deviations
Any deviation is recorded in the run log with the frozen digest, and a deviation found after the first result makes the run exploratory.

## Frozen digest
d137998ae076fb3548849e28665381843ae5a229e44ae8d235a44c8c4c70d644

Any result reported under this protocol must record this digest. A protocol edited after the first run has a different one.
