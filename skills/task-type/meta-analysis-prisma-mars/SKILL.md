---
name: meta-analysis-prisma-mars
layer: task-type
description: End-to-end PRISMA 2020 and APA MARS workflow for quantitative research synthesis across pairwise/multilevel CHE, MASEM, and Network Meta-Analysis.
trigger_keywords:
  - meta-analysis
  - research synthesis
  - systematic review
  - prisma
  - mars
applicable_task_types:
  - meta_analysis
applicable_datasets: []
applicable_stages:
  - Analyst
  - Writer
  - Verifier
priority: 1
references_skills:
  - meta-effect-size-conversion-polarity
  - meta-multilevel-che-rve-cr2
  - meta-heterogeneity-prediction-intervals
  - meta-publication-bias-triangulation
  - meta-forest-funnel-prisma-audit
version: "1.0"
rule_severity: recommended
---

# Quantitative Research Synthesis Workflow (PRISMA 2020 + APA MARS)

Follow this structured procedure when executing or writing a quantitative research synthesis (`task_type: meta_analysis`):

1. **Zero-Hallucination Provenance & PRISMA 2020 Conservation:**
   - Every pooled effect size must originate either from a registered/onboarded coded table or from verified full-text PDF pages carrying SHA-256 and verbatim quote provenance (`extraction_audit.json`). Never extrapolate primary-study statistics from abstract-only metadata.
   - Report exact PRISMA 2020 integer conservation from identification through deduplication, screening, retrieval, full-text exclusion reasons, and final included studies ($K$) and effect sizes ($M$).
2. **Primary-Design Inferential Alignment:**
   - Explicitly report the mix of primary study designs (randomized controlled trials, quasi-experiments, observational cohorts, or psychometric correlation matrices). Restrict causal efficacy claims to randomized subsets; use associational or prognostic language when observational cohorts are pooled.
3. **Four-Table & Four-Figure Display Standard:**
   - Reference all four `booktabs` tables (`Table 1` PRISMA & Corpus Characteristics, `Table 2` Primary Pooled Estimate & 95% Prediction Interval, `Table 3` Moderator Meta-Regression / Node-Splitting / Indirect Paths, `Table 4` Publication-Bias Triangulation & Sensitivity) and all four vector figures (`Figure 1` PRISMA 2020 Flow, `Figure 2` Forest Plot with 95% PI whiskers, `Figure 3` Contour Funnel / MASEM Path / NMA Evidence Graph, `Figure 4` Triangulation & Leave-One-Study-Out).
4. **Locked `\val{}` Macro Discipline:**
   - Bind every empirical count, effect size, standard error, confidence bound, prediction interval bound, $I^2$, $Q$, $df_{\mathrm{Satt}}$, and $p$-value strictly through `\val{...}` macros defined in `numbers.tex`.
