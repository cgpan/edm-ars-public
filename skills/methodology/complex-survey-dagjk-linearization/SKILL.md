---
name: complex-survey-dagjk-linearization
layer: methodology
description: Design-weighted WLS sandwich linearization, cross-stratum delete-a-group jackknife replicate SEs, and informative-sampling Kish weight inflation.
trigger_keywords:
  - survey
  - jackknife
  - dagjk
  - taylor
  - linearization
  - sandwich
  - psu
  - stratification
  - weights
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

# Complex Survey Design & Replicate Variance Estimation

1. **Weighted Least Squares (WLS) Sandwich Bread Scaling:** `cluster_robust_ols_se(X, resid, cluster_id)` uses bread $(X^\top X)^{-1}$. For design-weighted WLS with weights $w_i > 0$, pass $\tilde{X} = \text{diag}(\sqrt{w})\,X$ and $\tilde{e} = \sqrt{w} \odot (y - X\hat{\beta}_w)$ into `cluster_robust_ols_se` (passing unweighted $X$ with $w \odot e$ corrupts the bread matrix and miscalibrates SEs by $2\times$--$4\times$).
2. **Cross-Stratum Delete-a-Group Jackknife (DAGJK):** When forming $G$ random jackknife replicate groups across $H$ strata of $m_h$ PSUs, assign PSUs using a global running modulo counter (`global_psu_idx % G`) after within-stratum shuffling (never reset `0..m_h-1` inside each stratum when $m_h < G$, which leaves $G - m_h$ groups empty), and multiply the jackknife SE by $t_{G-1, 1-\alpha/2} / 1.959964$ to reflect $G - 1$ replicate degrees of freedom.
3. **Prose Precision on Informative vs. Non-Informative Weights:** Note that under constant inclusion probabilities (equal design weights), WLS and unweighted OLS point estimates coincide algebraically and diverge only in informative-sampling cells where unequal weights trade Kish weight-variance inflation for design consistency; never claim all arms share the same point estimator when an unweighted OLS arm is included alongside weighted WLS arms.
