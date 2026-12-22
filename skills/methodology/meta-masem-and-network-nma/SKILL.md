---
name: meta-masem-and-network-nma
layer: methodology
description: Two-Stage Meta-Analytic SEM (Cheung TSSEM via native metafor rcalc + lavaan WLS NACOV) and Frequentist Graph-Theoretical Network Meta-Analysis (netmeta).
trigger_keywords:
  - masem
  - tssem
  - rcalc
  - lavaan wls
  - network meta-analysis
  - nma
  - netmeta
  - node-splitting
applicable_task_types:
  - meta_analysis
  - simulation
applicable_datasets: []
applicable_stages:
  - Analyst
  - Writer
  - Verifier
priority: 3
references_skills: []
version: "1.0"
rule_severity: recommended
---

# Two-Stage MASEM (`metafor` + `lavaan` WLS) and Frequentist Network Meta-Analysis (`netmeta`)

1. **Two-Stage Meta-Analytic SEM (TSSEM / MASEM):**
   - **Stage 1:** Construct within-study Olkin-Finn asymptotic correlation covariance matrices via `metafor::rcalc()` (preserving studies with partially observed correlation cells) and fit multivariate random-effects `metafor::rma.mv()` to obtain pooled correlation matrix $\hat{\mathbf{R}}$ and asymptotic covariance matrix $\hat{\mathbf{V}}_r$.
   - **Stage 2:** Fit confirmatory path, mediation, or factor models in `lavaan::sem()` using weighted least squares (`estimator = "WLS"`) weighted by `NACOV = (N_total - 1) * V_full` and `WLS.V = solve(NACOV)` (avoiding `OpenMx` while reproducing Cheung 2015 TSSEM WLS inference). Report $\chi^2, df, p$, CFI, TLI, RMSEA, SRMR, and Monte Carlo 95% CIs for indirect (`a*b`) mediation paths.
2. **Frequentist Graph-Theoretical Network Meta-Analysis (`CRAN::netmeta`):**
   - Convert multi-arm trial counts/means via `netmeta::pairwise()` so shared-arm within-trial correlations are properly weighted in `netmeta::netmeta(..., random = TRUE, prediction = TRUE)`.
   - Always report network connectivity and geometry, global design-by-treatment inconsistency (`decomp.design()` $Q_{\mathrm{between\text{-}designs}}$), local direct-vs-indirect node-splitting (`netsplit()`), 95% prediction intervals, and Rucker-Schwarzer frequentist $P$-scores (clarifying that $P$-scores rank certainty of superiority rather than clinical magnitude).
