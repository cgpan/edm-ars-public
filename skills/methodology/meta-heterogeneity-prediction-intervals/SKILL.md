---
name: meta-heterogeneity-prediction-intervals
layer: methodology
description: Proper statistical reporting and substantive interpretation of tau, omega, multilevel I-squared, 95% Prediction Intervals, and ecological moderator boundaries.
trigger_keywords:
  - heterogeneity
  - prediction interval
  - i-squared
  - tau
  - meta-regression
  - ecological fallacy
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

# Heterogeneity Triad, 95% Prediction Intervals, and Ecological Moderator Boundaries

1. **Report the Full Heterogeneity Triad:**
   - Always report: (a) absolute standard deviations of true effects ($\hat{\tau}$ between studies and $\hat{\omega}$ within studies in multilevel CHE models), (b) the **95% Prediction Interval (PI)** $\hat{\mu} \pm t_{0.975, df}\sqrt{\widehat{SE}(\hat{\mu})^2 + \hat{\tau}^2 + \hat{\omega}^2}$, and (c) Cochran's $Q$ alongside Cheung (2014) projection-matrix multilevel $I^2_{\mathrm{between}}$ and $I^2_{\mathrm{within}}$.
2. **Never Misrepresent $I^2$ as Absolute Heterogeneity:**
   - Following Borenstein et al. (2017) and IntHout et al. (2016), explicitly distinguish $I^2$ (the percentage of observed variance reflecting true effect variation rather than within-study sampling noise, which approaches 100% whenever primary sample sizes $n_k$ grow large) from $\hat{\tau}$ and the 95% PI (the actual distribution of true effects expected across future populations or settings).
   - State clearly whether the 95% PI crosses zero into opposite-signed regions even when the 95% CI around $\hat{\mu}$ excludes zero.
3. **Ecological-Fallacy Guardrail on Study-Level Moderators:**
   - Frame study-level aggregate moderators (e.g., percentage female, average participant age, geographic latitude, publication year) strictly as between-study ecological associations that cannot establish individual-level treatment-by-participant causal moderation.
