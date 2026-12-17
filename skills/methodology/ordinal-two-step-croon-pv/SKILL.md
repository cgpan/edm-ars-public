---
name: ordinal-two-step-croon-pv
layer: methodology
description: Identification, polychoric correlation estimation, Croon attenuation correction, and Rubin-proper plausible-value pooling for ordinal latent-variable structural regression.
trigger_keywords:
  - croon
  - plausible
  - ordinal
  - polychoric
  - factor
  - psychometric
  - latent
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

# Ordinal Two-Step Latent Regression, Croon Correction, and Plausible Values

1. **Latent Scale Identification:** When both exogenous ($\eta$) and endogenous ($\zeta = \beta \eta + u$) constructs are measured by ordinal probit indicators $Y^* = \sqrt{\rho}\,\xi + \sqrt{1-\rho}\,\varepsilon$ against standard normal thresholds, scale identification requires $\text{Var}(\eta) = 1$ and $\text{Var}(\zeta) = 1$ in the DGP ($\zeta = \beta \eta + \sqrt{1 - \beta^2}\,v$ with $\text{Var}(v) = 1$).
2. **Fast Vectorized Polychoric & Factor-Score Stage:** Avoid nested per-pair `scipy.stats.multivariate_normal.cdf` optimization inside Monte Carlo loops. Map observed ordinal categories $Y_{ik} \in \{1,\dots,C\}$ to empirical normal-ogive scores $m_c = (\phi(\alpha_{c-1}) - \phi(\alpha_c)) / p_c$ with attenuation $a_{1k} = \sum_c p_c m_c^2$, invert the 3-term Mehler-Hermite series via vectorized Newton steps to obtain $\hat{R}_{\text{poly}}$, and compute ULS regression factor scores standardized to unit SD with estimated construct reliabilities $\hat{r}^2_\eta, \hat{r}^2_\zeta \in [0.05, 0.999]$.
3. **Estimator Parity & Variance Propagation:**
   - **Uncorrected Factor-Score Regression (FSR):** Regresses standardized $\hat{f}_\zeta \sim 1 + \hat{f}_\eta$ with cluster-robust SEs.
   - **Two-Step Croon Estimator:** Divides $\hat{\beta}_{\text{FSR}}$ by joint construct attenuation $\sqrt{\hat{r}^2_\eta \hat{r}^2_\zeta}$ and propagates first-step reliability uncertainty via delta-method sandwich variance scaled by $t_{G-1}$ critical ratios.
   - **Rubin-Proper Bivariate Plausible Values ($M \ge 5$):** Draws structural prior parameter $\beta^{(m)} \sim \mathcal{N}(\hat{\beta}_{\text{Croon}}, \text{SE}_{\text{Croon}})$ per imputation $m$, samples $(\eta^{(m)}, \zeta^{(m)})$ from the conditional Gaussian posterior given observed factor scores, fits cluster-robust regression on each draw, and pools via Rubin's total variance $\bar{U} + (1 + 1/M)B$.
