---
name: meta-multilevel-che-rve-cr2
layer: methodology
description: Correlated and Hierarchical Effects (CHE) three-level REML working models paired with clubSandwich CR2 small-sample Satterthwaite robust variance estimation.
trigger_keywords:
  - che
  - rve
  - cr2
  - clubsandwich
  - dependent effect sizes
  - multilevel meta-analysis
  - satterthwaite
applicable_task_types:
  - meta_analysis
  - simulation
applicable_datasets: []
applicable_stages:
  - Analyst
  - Writer
  - Verifier
priority: 2
references_skills: []
version: "1.0"
rule_severity: recommended
---

# Correlated and Hierarchical Effects (CHE) and CR2 Robust Variance Estimation

1. **Modeling Dependent Effect Sizes ($M > K$):**
   - Whenever primary studies contribute multiple effect sizes ($M > K$, e.g., multiple outcome subscales, follow-up waves, or shared-control contrasts), never pool all $M$ rows under naive independence (`rma.uni`), which deflates standard errors by $\sqrt{1 + (m - 1)\rho_{\mathrm{intra}}}$.
   - Construct a block-diagonal within-study sampling covariance matrix $V(\rho)$ (`clubSandwich::impute_covariance_matrix`, default $\rho = 0.60$) and fit a 3-level Correlated and Hierarchical Effects working model (`metafor::rma.mv(yi, V, random = ~ 1 | study_id / es_id, method = "REML")`, Pustejovsky & Tipton, 2022).
   - Conduct inference using bias-reduced linearization `clubSandwich::vcovCR(..., type = "CR2")` with Satterthwaite degrees of freedom (`coef_test`, `conf_int`) and Hotelling $T^2$-Z (`test = "HTZ"`) omnibus `Wald_test` for multi-category moderators.
2. **Mandatory $\rho$ Sensitivity & Small-Sample $df_{\mathrm{Satt}} < 4.0$ Rule:**
   - Sweep assumed intra-study sampling correlation across $\rho \in \{0.0, 0.2, 0.4, 0.6, 0.8\}$ to demonstrate stability of $\hat{\mu}$, CR2 $SE$, $\hat{\tau}$, and $\hat{\omega}$.
   - Flag every intercept or moderator slope with Satterthwaite $df_{\mathrm{Satt}} < 4.0$ (`low_satterthwaite_df_flag`) and warn readers that nominal Type I error control can be liberal when leverage concentrates in a handful of studies (Tanner-Smith & Tipton, 2014).
3. **Univariate $M = K$ Standard:**
   - When each study contributes exactly one independent effect ($M = K$), fit REML with Hartung-Knapp-Sidik-Jonkman small-sample $t$-adjustment (`test = "knha"`) and cross-check $\hat{\tau}^2$ with Paule-Mandel estimation.
