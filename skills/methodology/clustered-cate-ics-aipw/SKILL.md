---
name: clustered-cate-ics-aipw
layer: methodology
description: Individual-weighted (iATE) versus cluster-weighted (cATE) causal estimands, influence-function SEs, Empirical-Bayes GLS, and cross-fitted AIPW under informative cluster size.
trigger_keywords:
  - iate
  - cate
  - cluster
  - ics
  - informative
  - multilevel
  - aipw
  - crve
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

# Clustered Treatment Effects Under Informative Cluster Size (iATE vs. cATE)

1. **Target Estimand Alignment:** Distinguish individual-weighted $\text{iATE} = \mathbb{E}[\sum_{j=1}^J S_j \tau_j / \sum_{j=1}^J S_j]$ from equal-cluster-weighted $\text{cATE} = \mathbb{E}[J^{-1} \sum_{j=1}^J \tau_j]$. Under informative cluster size ($\text{Cov}(\tau_j, S_j) \neq 0$), $\text{iATE} \neq \text{cATE}$; evaluate every competing estimator arm against the exact population estimand it targets.
2. **Cluster-Level AIPW Scores & Standard Errors:** Given per-cluster doubly robust score $\psi_j = (\hat{\mu}_{1j} - \hat{\mu}_{0j}) + A_j(\bar{Y}_j - \hat{\mu}_{1j})/\hat{e}_j - (1 - A_j)(\bar{Y}_j - \hat{\mu}_{0j})/(1 - \hat{e}_j)$ on the outcome scale:
   - $\widehat{\text{cATE}} = J^{-1} \sum_{j=1}^J \psi_j$ with $\text{SE}_{\text{cATE}} = (\text{SD}(\psi) / \sqrt{J}) \cdot t_{J-1, 1-\alpha/2} / z_{1-\alpha/2}$ (never divide $\psi_j$ by $S_j$).
   - $\widehat{\text{iATE}} = \sum_{j=1}^J S_j \psi_j / \sum_{j=1}^J S_j$ with cluster influence score $\phi_j = (S_j / \bar{S})(\psi_j - \widehat{\text{iATE}})$ and $\text{SE}_{\text{iATE}} = (\text{SD}(\phi) / \sqrt{J}) \cdot t_{J-1, 1-\alpha/2} / z_{1-\alpha/2}$ (never divide by both $\sum S_j$ and $\sqrt{J}$).
3. **Closed-Form Empirical-Bayes GLS & Cross-Fitting Stability:** Estimate between/within variance components $(\hat{\tau}^2, \hat{\sigma}^2)$ in closed form via one-way ANOVA on cluster means (avoid slow `MixedLM` optimizers inside Monte Carlo loops) and fit precision-weighted GLS $w_j = (\hat{\tau}^2 + \hat{\sigma}^2 / S_j)^{-1}$ with $df = \max(J - 1, 2)$. In cross-fitted AIPW with small $J$, clip propensities $\hat{e}_j \in [0.05, 0.95]$ and guard every training fold against single-arm degeneracy to prevent finite-sample variance explosions.
4. **Fixed-Effects Labeling Honesty:** Only label an estimator `FE` (fixed effects) when within-cluster demeaning or cluster dummy projection is actually estimated; label pooled regression with cluster-robust sandwich variance `OLS-CRVE`.
