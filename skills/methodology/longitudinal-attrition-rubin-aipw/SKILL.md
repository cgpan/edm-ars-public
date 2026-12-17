---
name: longitudinal-attrition-rubin-aipw
layer: methodology
description: Rubin total-variance pooling, stabilized IPW/AIPW under MAR and MNAR dropout, and direct versus reduced-form multi-wave estimand reporting.
trigger_keywords:
  - attrition
  - missing
  - missingness
  - mcar
  - mar
  - mnar
  - mice
  - rubin
  - dropout
applicable_task_types:
  - simulation
  - methodology
applicable_datasets: []
applicable_stages:
  - Analyst
  - Writer
priority: 2
references_skills:
  - boulesteix-neutrality
  - mcse-two-sigma-reporting
resources: []
version: "1.0"
rule_severity: recommended
---

# Longitudinal Missing Data & Attrition Benchmarking (MCAR, MAR, MNAR)

1. **Rubin's Rules Total Variance:** Multiple imputation (`MICE`) standard errors must pool both within-imputation variance $\bar{U} = M^{-1}\sum_{m=1}^M \widehat{\text{Var}}(\hat{\theta}^{(m)})$ and between-imputation variance $B = (M-1)^{-1}\sum_{m=1}^M (\hat{\theta}^{(m)} - \bar{\theta})^2$ via $T = \bar{U} + (1 + M^{-1})B$ (never report between-imputation variance $B$ alone).
2. **Stabilized Propensity Weights & Hajek Normalization:** In IPW and doubly robust AIPW for nonresponse indicator $R_i \in \{0, 1\}$, clip estimated response probabilities $\hat{\pi}(X_i) \in [0.05, 0.99]$ and compute influence-function SEs accounting for weight normalization so model SEs match empirical SEs in MCAR/MAR validity baselines.
3. **Multi-Wave Direct vs. Reduced-Form Estimands:** In multi-wave longitudinal DGPs ($Y_0 \to Y_1$), explicitly distinguish direct wave-2 regression slopes from total reduced-form marginal means or subgroup gaps in both code truth calculations and manuscript prose, and compute empirical arm divergence strictly within comparable estimand families (mean vs. mean, gap vs. gap).
