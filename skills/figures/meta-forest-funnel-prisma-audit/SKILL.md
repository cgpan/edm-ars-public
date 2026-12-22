---
name: meta-forest-funnel-prisma-audit
layer: methodology
description: Publication-grade vector layout and PyMuPDF visual geometry rules for PRISMA 2020 flowcharts, Forest plots with 95% PI whiskers, Contour Funnels, and NMA/MASEM displays.
trigger_keywords:
  - forest plot
  - funnel plot
  - prisma flow
  - prediction interval whiskers
  - figure pagination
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

# Synthesis Vector Graphics Grammar and PyMuPDF Visual Geometry Audit

1. **Mandatory Four-Figure Vector Suite (`figures/meta_fig1..4.pdf`):**
   - `meta_fig1_prisma.pdf`: Four-phase PRISMA 2020 vector flow diagram rendered directly from conservation-verified `prisma_flow.json`.
   - `meta_fig2_forest.pdf`: Forest plot with inverse-variance proportional squares, 95% CI horizontal bars, aligned right-hand `Estimate [95% CI]` text column, and bottom REML/CHE summary diamond **with outer dashed 95% Prediction Interval whiskers**.
   - `meta_fig3_funnel_contours.pdf`: Contour-enhanced funnel plot ($p > .10$, $.05 < p \le .10$, $.01 < p \le .05$, $p \le .01$ shaded significance regions around $0$ + RE/CHE pooled vertical line), or 2-panel Pooled Correlation + WLS Path display (MASEM), or Network Evidence Graph + $P$-Score Hierarchy (NMA).
   - `meta_fig4_sensitivity.pdf`: Two-panel Publication-Bias / $\rho$-Sensitivity Triangulation and Study-Level Leave-One-Out Caterpillar envelope.
2. **Collision-Free Pagination ($M > 40$) & PyMuPDF Gate:**
   - When total effect rows exceed 40 ($M > 40$), plot study-aggregated effects in main-text `meta_fig2_forest.pdf` and paginate 100% of individual effect sizes (`<= 34` rows/page) into `figures/meta_fig_a1_forest_p*.pdf` included inside `\appendix`.
   - Every generated vector PDF must pass `audit_pdf_visual_geometry` with `0` bounding-box collisions, `0` page-edge clipping errors, and `0` raw `snake_case` identifier leaks.
