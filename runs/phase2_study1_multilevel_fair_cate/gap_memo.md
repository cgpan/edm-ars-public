# Gap memo

**Gap type:** neutral_comparison  (verifiable success criterion)
**Sign-off:** approved - Owner approved via chat on 2026-12-13 ('Go both in sequence' — Phase 2 Paper #1 approved for protocol freeze and execution).

## Candidate contribution
A neutral comparison of fairness-constrained conditional average treatment effect (fair CATE) estimators under clustered observational educational data with cluster-level confounding and informative cluster size (ICS): evaluating nominal 95% interval coverage, bias, RMSE, and 2xMCSE separability when students are nested in schools and when individual-weighted (i-CATE) and cluster-weighted (c-CATE) estimands diverge.

**Estimand:** Individual-weighted fair CATE (i-CATE_fair) and cluster-weighted fair CATE (c-CATE_fair), defined and reported separately across protected-group fairness constraints (none, demographic parity, equalized opportunity).

## Assumptions
- No unmeasured individual-level confounding conditional on observed individual covariates, observed school covariates, and latent/observed cluster structure (tested explicitly under violation via unmeasured cluster-level confounding scenarios).
- Positivity / overlap holds on [0.05, 0.95] across both individual and cluster propensity distributions.
- Cluster membership is observed (real school IDs such as ELS:2002 F1SCH_ID or reconstructed school clusters with explicit provenance).
- Every competing arm uses the same nuisance learner family and identical inner cross-validation tuning budget so comparison remains neutral (Boulesteix et al., 2013).

## Evidence that current methods fail
Kim & Zubizarreta (2023, arXiv:2306.03625) establish doubly robust sqrt(n) inference for fair CATE strictly under i.i.d. sampling; ignoring within-school correlation (ICC 0.05-0.30) underestimates standard errors and causes nominal 95% confidence intervals to undercover. Simultaneously, Blette et al. (2025, arXiv:2510.01127) and Lee, Harhay & Li (2026, arXiv:2608.28943) show that informative cluster size causes i-ATE and c-ATE to diverge and biases unweighted/exchangeable estimators for both estimands; no existing work evaluates how these two failures interact under fairness-constrained CATE estimation and observational cluster-level confounding.

## Nearest neighbours (what each leaves open)
- **Kim & Zubizarreta (2023) - Fair and Robust Estimation of Heterogeneous Treatment Effects for Policy Learning** - Nonparametric doubly robust estimation and sqrt(n) inference for fairness-constrained CATE and policy learning under i.i.d. data.
  - leaves open: Assumes i.i.d. observations; does not provide cluster-robust inference, does not distinguish individual- vs. cluster-weighted fair CATE under informative cluster size, and does not study cluster-level confounding.
  - http://arxiv.org/abs/2306.03625v2
- **Suk & Li (2026) - Causal Machine Learning for Multilevel Studies with Unmeasured Cluster-Level Covariates via Variational Autoencoders** - Proposes VAE-augmented R-learner (VAE-R) to infer unmeasured cluster-level confounders from within-cluster residuals for multilevel CATE/ATE.
  - leaves open: Targets unconstrained CATE/ATE only; does not impose fairness constraints, does not separate individual- vs. cluster-weighted fair CATE under ICS, and does not benchmark i.i.d. vs. cluster-robust fair-CATE interval coverage.
  - http://arxiv.org/abs/2611.11483v1
- **Li, Fang, Harhay et al. (2026) - Leveraging machine learning to estimate individualized treatment effects in cluster-randomized trials** - Defines ML-based CATE estimands in two-arm parallel cluster-randomized trials incorporating individual and cluster covariates while marginalizing over unobserved cluster heterogeneity.
  - leaves open: Restricted to randomized CRTs (no observational cluster-level confounding), continuous outcomes only, and omits fairness constraints and policy-fairness trade-offs.
  - http://arxiv.org/abs/2604.13406v1
- **Liu, Liu & Sasaki (2024) - Estimation and Inference for Causal Functions with Multiway Clustered Data** - Neyman-orthogonal two-step ML estimation and uniform inference for causal functions (including CATE) under multiway clustering.
  - leaves open: Studies unconstrained causal functions only; omits fairness-constrained CATE, informative cluster size weighting divergence (i-CATE vs. c-CATE), and multilevel educational confounding benchmarks.
  - http://arxiv.org/abs/2409.06654v1
- **Blette, Chen, Kahan et al. (2025) - Evaluating Informative Cluster Size in Cluster Randomized Trials** - Analyzes divergence between i-ATE and c-ATE under informative cluster size in CRTs and shows LMM/exchangeable GEE bias for both estimands.
  - leaves open: Limited to marginal average effects (i-ATE/c-ATE) in randomized CRTs; does not address heterogeneous/fair CATE estimation or observational cluster-level confounding.
  - http://arxiv.org/abs/2510.01127v1
- **Lee, Harhay & Li (2026) - Saturation in G: simple & robust causal inference in cluster randomized trials with informative cluster sizes** - Proposes cluster-size saturated g-computation (CS-g) for estimand-aligned i-ATE and c-ATE estimation under informative cluster size in CRTs.
  - leaves open: Addresses marginal CRT estimands rather than fairness-constrained CATE or observational multilevel confounding.
  - http://arxiv.org/abs/2608.28943v1

## What the study would show
- Simulation: Exact 95% CI coverage, bias, RMSE, and empirical SE (all with MCSEs and 2xMCSE pairwise separability) for 4 competing estimators (i.i.d. DR fair CATE, cluster-covariate DR fair CATE, cluster-weighted/cluster-bootstrap DR fair CATE, and cluster-residual adjusted learner + Oracle) across a factorial DGP varying ICC in {0.05, 0.15, 0.30}, cluster size in {10, 30}, informative cluster size in {none, moderate}, cluster confounding in {low, high}, and fairness constraint in {none, demographic parity, equalized opportunity}.
- Real data: Whether individual-weighted and cluster-weighted fair CATE estimates and resulting targeting rules diverge materially on public-use ELS:2002 (real school cluster ID F1SCH_ID) and/or HSLS:09 educational data.

## Success criteria
- All preregistered DGP x method cells run to the MCSE-derived replication target (R=1,900 for 0.005 coverage MCSE) with zero silent deviations.
- Cluster-robust weighted arm achieves nominal 95% coverage within 2xMCSE across low/moderate confounding cells while i.i.d. arm undercoverage scales monotonically with ICC.
- Real-data ELS:2002 application reports both i-CATE_fair and c-CATE_fair with cluster-robust intervals and quantifies policy-assignment disagreement.

## Kill criteria
- If the i.i.d. fair-CATE arm maintains nominal 95% coverage within 2xMCSE across ICC in {0.05, 0.15, 0.30}, the undercoverage premise is falsified and the study terminates.
- If the fairness constraint cannot be enforced identically across all competing arms under the shared nuisance learner budget, the comparison is not neutral and is abandoned.

## When the new method should NOT win
- Under i.i.d. data (ICC = 0) with non-informative cluster sizes, where cluster weighting adds variance without reducing bias.
- When cluster sizes are tiny/singletons or the number of clusters is too small for cluster-bootstrap asymptotic validity.
- When tight fairness constraints dominate variance across all arms so pairwise RMSE/coverage gaps lie inside 2xMCSE.
