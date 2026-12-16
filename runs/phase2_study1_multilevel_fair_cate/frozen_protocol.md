# Simulation protocol: Multilevel Fair CATE Estimators Under Cluster Confounding and Informative Cluster Size: A Neutral Comparison

**Gap type:** neutral_comparison
**Neutral comparison:** yes
**Gap memo:** a3fe04f9d774c29938f5b59193a60355a1f70f03015235b68404742e2b6c6273

## A - Aims
Neutrally compare four doubly robust fairness-constrained conditional average treatment effect (fair CATE) estimators plus an Oracle benchmark under two-level clustered observational educational data (students nested in J=60 schools) with varying intraclass correlation (ICC), mean cluster size, informative cluster size (ICS), unmeasured cluster-level confounding, and protected-group fairness constraints. Specifically evaluate: (1) whether i.i.d. fair-CATE inference (Kim & Zubizarreta, 2023) suffers monotonic 95% CI undercoverage as ICC rises from 0.05 to 0.30; (2) whether informative cluster size induces substantive divergence and estimand-mismatch bias between individual-weighted (i-CATE_fair) and cluster-weighted (c-CATE_fair) targets; (3) the bias-variance trade-off between cluster-weighted cross-fitted DR estimation (Arm C) and within-cluster fixed-effect DR estimation (Arm D) under low versus high unmeasured cluster-level confounding; and (4) empirical divergence on public-use ELS:2002 (F1SCH_ID).

## D - Data-generating mechanism
Two-level hierarchical observational DGP with J=60 clusters (schools). Each school j draws observed school covariate W_j ~ N(0,1) and independent unmeasured school confounder U_j ~ N(0,1). Cluster size n_j is either non-informative (ICS=none: UniformInt[round(0.7*m), round(1.3*m)]) or informative (ICS=moderate: round(clip(m * exp(0.45*(0.6*W_j + 0.8*U_j)), 6, 3*m))). Within school j, each student draws individual covariates X_ij = (X_ij1, X_ij2) ~ N(0.35*W_j*1_2, I_2), protected binary attribute A_ij ~ Bernoulli(expit(-0.20 + 0.45*W_j)), and need stratum R_ij = 1(X_ij1 < 0). Treatment T_ij ~ Bernoulli(e_ij) with propensity logit(e_ij) = 0.45*X_ij1 - 0.30*X_ij2 + 0.25*A_ij + 0.45*W_j + gamma_U*U_j clipped to [0.05, 0.95]. Heterogeneous CATE is tau_ij = 0.30 + 0.35*X_ij1 + 0.45*A_ij + 0.35*W_j + 0.45*U_j. Outcome is Y_ij = 0.60*X_ij1 + 0.40*X_ij2 + 0.25*(X_ij1^2 - 1) + 0.40*W_j + beta_U*U_j + tau_ij*T_ij + b_j + eps_ij with Var(b_j)=ICC and Var(eps_ij)=1-ICC. Full preregistered factorial grid: 24 clustered scenarios (ICC in {0.05, 0.15, 0.30} x mean cluster size m in {10, 30} x ICS in {none, moderate} x unmeasured cluster confounding in {low: gamma_U=0.15, beta_U=0.25; high: gamma_U=0.85, beta_U=0.95}) plus 1 explicit i.i.d. null baseline (ICC=0, m=20, ICS=none, low confounding) = 25 DGP scenarios x 3 fairness constraints x 2 estimands = 150 cells total, with 10 preregistered focal headline cells bound to main manuscript tables and all 150 cells archived in full.

## E - Estimands
Two explicitly separated estimands for the priority protected group (A=0), evaluated under each fairness constraint in {none, demographic_parity (tolerance delta=0.05), equalized_opportunity (tolerance delta=0.05 on need stratum R=1(X_1<0))}: (1) Individual-weighted fair CATE i-CATE_fair = E_{P_ind}[Pi_F(tau)(X,A) | A=0] (weight 1/N per student), and (2) Cluster-weighted fair CATE c-CATE_fair = E_{P_clu}[Pi_F(tau)(X,A) | A=0] (weight 1/(J*n_j) per student), where Pi_F is the exact L2(P) Kim & Zubizarreta (2023) fairness projection operator. Under equalized opportunity, both the overall A=0 fair CATE and need-stratum (A=0, R=1) fair CATE are recorded; primary evaluation targets the priority group functional. True oracle estimand values per scenario are computed by 200,000-cluster Monte Carlo integration under fixed seed 20261214 (MCSE < 0.0005).

## M - Methods
Five arms evaluated under strict Boulesteix et al. (2013) neutrality: all non-oracle arms (A-D) share the identical regularized quadratic-basis nuisance learner family (L2-penalized ridge outcome regressions m_0, m_1 and L2-penalized logistic propensity model e), identical 3-point inner cross-validation regularization grid alpha in {0.1, 1.0, 10.0}, identical 5-fold cross-fitting budget, identical [0.05, 0.95] propensity clipping, and the identical closed-form L2 fairness projection operator Pi_F: (1) Arm_A_IID: individual covariates (X, A) only, i.i.d. 5-fold CV, individual weights 1/N, i.i.d. influence-function SEs (Kim & Zubizarreta, 2023); (2) Arm_B_ClusterCov: augments nuisance basis with observed school covariates (W_j, cluster means Xbar_j), i.i.d. 5-fold CV, individual weights 1/N, i.i.d. SEs; (3) Arm_C_ClusterWeighted: cluster-grouped 5-fold CV with (X, A, W_j, Xbar_j, log n_j), estimand-aligned weights (1/N for i-CATE_fair, 1/(J*n_j) for c-CATE_fair), and cluster-robust stacked influence-function SEs with J/(J-1) finite-cluster correction and t_{J-1} critical values; (4) Arm_D_WithinClusterFE: within-cluster stratified 5-fold cross-fitting with regularized school fixed-effect intercepts in both outcome and propensity models (absorbing additive unmeasured cluster confounder U_j), estimand-aligned weights, and cluster-robust stacked influence-function SEs with t_{J-1} critical values; (5) Arm_O_Oracle: true DGP propensity and potential-outcome means with estimand-aligned weights and cluster-robust SEs.

## P - Performance measures
- 95% CI coverage: target MCSE 0.005, assuming 0.95 -> 1900 replications

**Replications for the run:** 1900
**Seeds:** 20261212, 20261213, 20261214
**Software:** Python 3.12 (NumPy/SciPy/pandas/matplotlib) with deterministic SeedSequence per scenario

## Scenarios
- Null i.i.d. baseline (ICC=0, m=20, ICS=none, low confounding — where cluster weighting and fixed effects should NOT beat Arm A/B on RMSE)
- Monotonic ICC sweep (ICC in {0.05, 0.15, 0.30}) testing i.i.d. Arm A/B undercoverage vs. cluster-robust Arm C/D
- Informative cluster size (ICS=moderate) inducing i-CATE_fair vs. c-CATE_fair divergence and Arm A/B estimand-mismatch bias
- High unmeasured cluster-level confounding (gamma_U=0.85, beta_U=0.95) testing Arm B/C breakdown vs. Arm D within-cluster FE recovery
- Small cluster size (m=10) under low unmeasured confounding where Arm D's 60 school intercepts incur a variance penalty relative to Arm C
- Real-data empirical application on NCES ELS:2002 (F1SCH_ID real school IDs, BYMATHSE -> F2EVRATT, protected attribute BYSEX / BYSES1_low)

## Deviations
Any deviation is recorded in the run log with the frozen digest, and a deviation found after the first result makes the run exploratory.

## Frozen digest
f94d81bdfbafc1602f710a1ea97fdb5381671f1dd1314f82ca6b289f0a9ddc53

Any result reported under this protocol must record this digest. A protocol edited after the first run has a different one.
