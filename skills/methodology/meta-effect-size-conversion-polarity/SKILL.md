---
name: meta-effect-size-conversion-polarity
layer: methodology
description: Certified effect-size transformations (Hedges g, cluster-RCT ICC adjustment, Fisher z, log-OR/RR/HR) and mandatory outcome polarity harmonization.
trigger_keywords:
  - hedges g
  - effect size
  - escalc
  - polarity
  - fisher z
  - odds ratio
  - cluster rct
applicable_task_types:
  - meta_analysis
  - simulation
applicable_datasets: []
applicable_stages:
  - Analyst
  - Writer
  - Verifier
priority: 1
references_skills: []
version: "1.0"
rule_severity: mandatory
---

# Certified Effect-Size Calculus and Mandatory Outcome Polarity Guard

1. **Exact Small-Sample Unbiased Metrics:**
   - For continuous group contrasts, apply exact gamma-ratio bias correction $J(\mathrm{df})$ to convert Cohen's $d$ to Hedges' $g$ alongside `metafor::escalc` sampling variance $v_g$.
   - When primary studies are cluster-randomized trials analyzed at the individual level without cluster adjustment, inflate sampling variances by the intra-cluster correlation design effect $\mathrm{DEFF} = 1 + (\bar{m} - 1)\rho_{\mathrm{ICC}}$ per Hedges (2007).
   - Pool bivariate correlations on Fisher's variance-stabilized $z = \frac{1}{2}\ln\frac{1+r}{1-r}$ scale ($v_z = \frac{1}{n-3}$) before back-transforming via $\tanh(z)$ for reader interpretation (except in Stage 1 `metafor::rcalc` multivariate MASEM where raw correlations and Olkin-Finn asymptotic covariances are required).
   - For binary $2 \times 2$ outcomes with single-zero cells, pair Haldane-Anscombe $+0.5$ inverse-variance pooling (`to = "only0"`) with exact unconditional binomial-normal GLMM sensitivity (`metafor::rma.glmm`) requiring zero continuity constants.
2. **Mandatory Outcome Polarity Harmonization:**
   - Before pooling any multi-outcome corpus, verify explicit sign alignment (`higher_is_beneficial`) across all instruments. Reverse-code adverse raw scales (e.g., recidivism, error rate, anxiety, symptom severity) via $y_{\mathrm{harm}} = -y_{\mathrm{raw}}$ while leaving sampling variance $v_i$ unchanged, and disclose the exact count of polarity-harmonized rows.
