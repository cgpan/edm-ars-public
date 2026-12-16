---
name: mcse-two-sigma-reporting
layer: methodology
description: Report Morris et al. (2019) Monte Carlo Standard Errors for all simulation performance metrics and prohibit winner claims when pairwise differences do not exceed 2 x paired MCSE.
trigger_keywords:
  - mcse
  - coverage
  - rmse
  - bias
  - pairwise
  - uncertainty
applicable_task_types:
  - simulation
  - methodology
applicable_datasets: []
applicable_stages:
  - Analyst
  - Critic
  - Writer
priority: 1
references_skills: []
resources: []
version: "1.0"
rule_severity: mandatory
---

# Morris et al. (2019) MCSE Formulas & Strict $2 \times \text{MCSE}$ Winner Discipline

## 1. Mandatory MCSE Reporting

Every Monte Carlo performance statistic reported in tables, figures, and manuscript prose must carry its Monte Carlo Standard Error (Morris et al., 2019) via locked `\val{}` macros:

- **Bias:** $\widehat{\text{Bias}} = \bar{\hat{\theta}} - \theta$, with $\text{MCSE}(\widehat{\text{Bias}}) = S_{\hat{\theta}} / \sqrt{R_{\text{conv}}}$.
- **Empirical SE:** $S_{\hat{\theta}} = \sqrt{\frac{1}{R_{\text{conv}}-1}\sum (\hat{\theta}_r - \bar{\hat{\theta}})^2}$, with $\text{MCSE}(S_{\hat{\theta}}) \approx S_{\hat{\theta}} / \sqrt{2(R_{\text{conv}}-1)}$.
- **RMSE:** Jackknife or delta-method $\text{MCSE}(\widehat{\text{RMSE}})$ over replicate squared errors $e_r^2 = (\hat{\theta}_r - \theta)^2$.
- **Coverage:** $\widehat{\text{Cov}} = \frac{1}{R_{\text{conv}}}\sum \mathbb{I}(\theta \in \text{CI}_r)$, with binomial $\text{MCSE}(\widehat{\text{Cov}}) = \sqrt{\widehat{\text{Cov}}(1 - \widehat{\text{Cov}}) / R_{\text{conv}}}$.

Do not attach MCSE parentheses to summary diagnostic columns that do not carry MCSEs (such as mean model SE or convergence proportion), and describe table notes accurately without overgeneralizing.

## 2. Paired $2 \times \text{MCSE}$ Dominance Rule

- When comparing Method A and Method B in any DGP cell, evaluate the paired difference $\hat{\Delta}_{AB}$ relative to its paired Monte Carlo standard error $\text{MCSE}(\hat{\Delta}_{AB})$ (or conservative $\sqrt{\text{MCSE}_A^2 + \text{MCSE}_B^2}$ when replicate-level pairing is unavailable).
- **Strict Prohibition:** Whenever $|\hat{\Delta}_{AB}| \le 2 \times \text{MCSE}(\hat{\Delta}_{AB})$, prose MUST describe the two methods as **statistically indistinguishable within Monte Carlo uncertainty** (a tie) and MUST NOT declare one method superior, better, or more accurate in that cell.
- Never extrapolate a method's advantage in specific stress cells to universal claims ("across all regimes" or "uniformly") unless every single cell in that regime exceeds $2 \times \text{MCSE}$.
