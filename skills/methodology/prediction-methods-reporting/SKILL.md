---
name: prediction-methods-reporting
layer: methodology
description: Table 1 and prose reporting contract for imbalanced prediction papers — every metric with its uncertainty, subgroup cells with n_positive and difference CIs, named models, and failed secondary analyses dropped rather than promoted.
trigger_keywords:
  - table-1
  - reporting
  - abstract
  - metrics
  - prose
  - claims
  - subgroup
  - fairness
applicable_task_types:
  - prediction
applicable_datasets: []
applicable_stages:
  - Writer
  - Critic
priority: 1
references_skills:
  - subgroup-fairness-analysis
  - calibration-reporting
  - class-imbalance-parity
  - train-only-preprocessing
  - survey-weights-brr-replicate
  - shap-explainer-selection
resources: []
version: "1.0"
rule_severity: recommended
---

# Prediction Methods Reporting Contract (Phase 1d section 4)

The table source of truth is `src/tables.py` (owned by the truth track): the
Writer receives each table's exact column list and may not describe a column
that is absent (F12). This skill supplies the required COLUMNS and the prose
rules that go with them.

## Table 1 — imbalanced classification (required columns)

| Column | Requirement |
|---|---|
| Model | The model's own name. Never "the best model" without the name (F10). |
| AUC | Held-out test AUC. |
| AUC 95% CI | Bootstrap 95% interval, cluster-aware when school ids exist. |
| PR-AUC | Precision-recall AUC — the informative discrimination metric at a low base rate. |
| Balanced accuracy | At `decision_threshold.threshold`, the one threshold for every model. |
| Recall (positive) | `recall_positive` at `decision_threshold.threshold`, the one threshold for every model; never an unnamed macro average (F12). |
| Precision (positive) | `precision_positive` at the same threshold. |
| Brier | Probability-scale error. |
| Brier skill score | `1 - Brier / Brier(base rate)`; negative means worse than a constant (F21). |
| n_test / n_positive | The test rows and positive cases behind the metrics. |

Caption states that threshold (`decision_threshold.threshold`), the base rate,
the CI method and the cluster/bootstrap unit. Rows are models; a "best" row must name the model.

## Subgroup table — required cells

For every protected attribute and level: `n`, `n_positive`, the metric WITH a
95% CI, and for any comparison a CI for the DIFFERENCE of the two subgroup
metrics. Cells with fewer than 10 positive cases are marked `not estimable`
and are excluded from prose and from the gap range (F19).

If the difference CI includes zero, the paper says the subgroups were not
distinguishable. The abstract may state a direction only when the difference
CI excludes zero. "Unambiguous" is not a substitute for an interval.

## Prose rules

1. **Every estimate carries its interval** in the sentence where it first
   appears; a table entry does not license an unqualified claim in the
   abstract.
2. **Name the model.** "The best model" is a key, not a description; every
   caption and sentence names the model the number belongs to (F10, F13).
3. **One estimand, one quantity.** If two artifacts hold the same number with
   different values, the Writer uses the canonical key and names the method
   when quoting the other.
4. **The estimand is not a program.** A median split of a measured
   construct is "above vs below median", never a per-unit intervention;
   state it once in Methods and never slip into "raises by".
5. **Probability-scale results need the base rate.** Brier without the
   base-rate reference is not reportable; class-weighted models report raw
   and calibrated versions or disclose the distortion.
6. **Survey weights.** Either the estimand is explicitly the analytic sample
   (unweighted), or a weighted sensitivity check is reported with the weight
   and the BRR interval. Never claim population representativeness from an
   unweighted analysis.
7. **A failed secondary analysis is not a finding.** If SHAP or another
   secondary analysis fails after the classified retry, drop it: one sentence
   in Methods ("the feature-attribution analysis did not complete and is not
   reported") plus a note in `results.warnings` and the review packet. It
   must not appear in Limitations at all, and never as "the most
   consequential limitation" (F23). A software error is not a property of
   the data.
8. **No unnamed comparisons.** "Outperformed" requires the paired difference
   with its interval and the two model names.

## Critic checklist rows

| ID | Item | Severity | Check |
|---|---|---|---|
| `rpt_01` | Table 1 columns complete | major | AUC+CI, PR-AUC, balanced accuracy, positive-class recall/precision at a stated threshold, Brier, Brier skill score, n/n_positive. |
| `rpt_02` | Subgroup uncertainty | critical | Every estimable subgroup cell has n_positive and a CI; comparisons have a difference CI; no claim from an estimable=false cell (F19). |
| `rpt_03` | Model naming | major | No "the best model" without a name; figure/caption/text model agree (F10). |
| `rpt_04` | Calibration claims | major | Brier skill score present; base rate stated; class-weight distortion disclosed or calibrated (F21). |
| `rpt_05` | Imbalance parity | critical | Methods states the mechanism for every model; no unweighted XGBoost beside weighted scikit-learn models (F20). |
| `rpt_06` | Failed secondary analysis | major | Dropped with one Methods sentence + packet note; absent from Limitations (F23). |
| `rpt_07` | Population language | major | Weighted claims carry weight + BRR interval; unweighted claims say "analytic sample". |
