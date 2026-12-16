---
name: boulesteix-neutrality
layer: methodology
description: Enforce Boulesteix et al. (2013) neutral comparison discipline with zero strawman baselines, tuning/input parity, and explicit non-win boundaries where simpler methods tie or win.
trigger_keywords:
  - neutrality
  - boulesteix
  - strawman
  - comparison
  - baseline
  - non-win
applicable_task_types:
  - simulation
  - methodology
applicable_datasets: []
applicable_stages:
  - ProblemFormulator
  - Analyst
  - Critic
  - Writer
priority: 1
references_skills: []
resources: []
version: "1.0"
rule_severity: mandatory
---

# Boulesteix Neutral Comparison & Anti-Strawman Discipline

All comparative methodological evaluations must satisfy strict neutrality criteria (Boulesteix, Lauer, & Eugster, 2013; Pawel et al., 2024):

## 1. Zero Strawman Baselines

- Equip every competing method with its canonical variance/SE formula (e.g., proper sandwich/cluster-robust or Rubin's rules variance where standard in practice) and identical observable covariate inputs.
- Never cripple a baseline estimator via miscalibrated hyperparameters, omitted intercept/scaling terms, or broken degrees-of-freedom corrections.
- Verify in the pre-run baseline validity cell that every non-misaligned method converges ($\ge 80\%$) and achieves well-calibrated model standard errors relative to empirical SE.

## 2. Mandatory Non-Win Boundary

- No methodological manuscript may claim or engineer universal dominance across all DGP cells.
- Explicitly design, test, and report the **non-win boundary**: the specific DGP regime(s) (such as well-specified homoskedastic, MCAR, or zero-ICC baselines, or small-sample high-variance regimes) where simpler classical estimators tie within $2 \times \text{MCSE}$ or outperform more complex estimators in RMSE or coverage.

## 3. Practitioner Decision Matrix

- Frame Discussion conclusions as a conditional regime-by-regime decision guide explaining *when* a practitioner should prefer simpler baselines versus complex or robust alternatives, alongside computational cost and assumption trade-offs.
