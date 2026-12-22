---
name: meta-publication-bias-triangulation
layer: methodology
description: Four-method publication-bias triangulation combining Pustejovsky-Rodgers modified Egger CR2, Vevea-Hedges 3PSM, PET-PEESE, and Mathur-VanderWeele s-values.
trigger_keywords:
  - publication bias
  - funnel plot
  - egger
  - 3psm
  - selmodel
  - pet-peese
  - mathur vanderweele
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

# Multi-Method Publication-Bias Triangulation

1. **Avoid Artifactual SMD Funnel Asymmetry:**
   - Standardized mean differences ($g$) covary algebraically with their plug-in sampling variances $v_g = \frac{n_1+n_2}{n_1 n_2} + \frac{g^2}{2(n_1+n_2)}$ whenever $\delta \neq 0$. Always use Pustejovsky & Rodgers (2019) sample-size modified precision $W_i^* = \sqrt{\frac{n_1+n_2}{n_1 n_2}}$ with CR2 RVE for small-study asymmetry regression and PET-PEESE.
2. **Synthesize Across Four Complementary Mechanisms:**
   - Triangulate small-study regression methods (Pustejovsky-Rodgers modified Egger and variance-stabilized PET-PEESE) with p-value selection-weight models (Vevea & Hedges 1995 3-parameter step-function `metafor::selmodel` on study-aggregated effects) and worst-case / selection-ratio sensitivity bounds (Mathur & VanderWeele 2020 non-affirmative pooled estimate $\hat{\mu}_{\mathrm{non\text{-}aff}}$ and $s$-value).
3. **Interpret Triangulation Without Single-Test Dichotomization:**
   - Never claim "publication bias is absent" solely because a single asymmetry or LRT p-value exceeds $.05$ (particularly when $K < 25$). Conversely, note that small-study effects can reflect genuine substantive heterogeneity (e.g., intensive small-sample pilots vs. scaled district trials) and explicitly flag PET-PEESE instability whenever $I^2_{\mathrm{total}} > 75\%$ or $\hat{\tau} > 0.50$.
