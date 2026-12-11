---
name: calibration-reporting
layer: methodology
description: Probability-scale reporting for imbalanced predictors — Brier skill score against the base rate, and Platt/isotonic recalibration on OUT-OF-FOLD folds of the TRAINING split whenever class weights were used (Phase 1h section 4.4), with the classification threshold chosen separately.
trigger_keywords:
  - brier
  - pr-auc
  - isotonic
  - platt
  - recalibration
  - probability
applicable_task_types:
  - prediction
applicable_datasets: []
applicable_stages:
  - Analyst
  - Critic
  - Writer
priority: 2
references_skills: []
resources: []
version: "1.0"
rule_severity: mandatory
---

# Calibration Reporting (F21)

## MANDATORY: a Brier score alone is not a calibration result

A raw Brier score is unreadable without the base-rate predictor. At a 4.3%
base rate, predicting the base rate for every student scores about
`.043 x .957 = .041`; a model at .17 is roughly FOUR TIMES WORSE than a
constant, not "close to zero". F21: the released paper reported Brier .17,
never said this, and had not recalibrated anything even though it noted on
p.36 that class weights distort probabilities.

Every prediction run that reports any probability-scale metric MUST report:

- `brier` — the Brier score;
- `brier_base_rate` — the constant predictor's Brier, `p(1-p)`;
- `brier_skill_score` — `1 - brier / brier_base_rate` (positive = beats a
  constant; zero or negative = no better or worse);
- `ece`, `calibration_slope`, `calibration_intercept` (Cox diagnostics).

## Use the certified helpers

```python
import analysis_helpers

# Phase 1i I25 GOVERNING PATH: calibrate the model the paper interprets --
# the TUNED, FITTED best estimator -- with its own out-of-fold predictions;
# the model name is recorded in calibration.model.
block = analysis_helpers.calibrated_probability_pipeline(
    best_model,               # the fitted tuned interpreted model (cloned per fold)
    train_X, train_y_arr, test_X, test_y_arr,
    n_splits=5, method="platt",
    model_name=best_model_name,   # e.g. "XGBoost"; also derived from the class
)
# The canonical key IS the calibrated block (block["calibration"] ==
# block["calibration_record"]): model, prediction_scale="calibrated",
# brier_base_rate, calibrated bins, raw nested and labelled raw.
results["calibration"] = block["calibration"]
results["probability_calibration"] = block
# The calibrated threshold stays where the block puts it, results["probability_calibration"]["threshold"]; results["decision_threshold"] is the one training threshold of decision_threshold_from_training.
results["discrimination"] = block["discrimination"]
```

**NEVER assign a raw metrics block to `results["calibration"]`.** A round-1
ho_pred analysis did `results["calibration"] =
analysis_helpers.compute_calibration_metrics(y_true, raw_prob)` (fallback
after the first attempt failed): the canonical key then held brier .1825 with
`model = null`, while the calibrated block (brier .0921, model "XGBoost") sat
under `results.probability_calibration.calibration_record`. The Critic read the
canonical key and reported the model as worse than the base rate when the
calibrated model beat it (`calibration_block_confusion`). If the pipeline call
fails, report the failure; do not overwrite the canonical key with raw
numbers. The orchestration promotes a nested calibrated block if an older
results.json still has the raw shape (`analysis_helpers.
ensure_canonical_calibration`), but the Analyst must write it canonical in the
first place.

`calibrated_probability_pipeline` returns raw and calibrated sub-blocks (each
with its own Brier, ECE, slope, intercept and Brier skill score), the
tolerance-free `policy` (`fit_scope=out_of_fold_train_only`,
`threshold_policy=separate_validation_threshold`,
`test_labels_used_for=post_hoc_metrics_only`), the chosen threshold, the
discrimination block, and the figure data: `calibration_record["bins"]` holds
equal-frequency bins of the CALIBRATED test probabilities (predicted,
observed, n, Wilson CI) and `calibration_record["raw"]["bins"]` the raw bins,
labelled raw. The calibration figure and the model-performance table read the
calibrated block; never rebuild a figure from the raw probabilities.

The chosen threshold is the calibrated threshold: it is chosen on the
calibrated out-of-fold training predictions and applies to the interpreted
model's calibrated probabilities only. It is not the threshold behind every
model's thresholded metrics, which is `decision_threshold.threshold`, the one
threshold for every model, set on the training data by
`decision_threshold_from_training`.

## The calibration figure plots the calibrated series

The calibration figure is a picture of the calibrated probabilities. Record
the bins from the governing helper (`results.calibration["bins"]`, equal-
frequency deciles of the calibrated test probabilities) and pass
`prediction_scale="calibrated"` to the figure helper; the figure sidecar then
records `prediction_scale: "calibrated"`. The recorded field a note reads is
`results.calibration.prediction_scale` (`"calibrated"`), with the raw block
marked `results.calibration.raw.prediction_scale == "raw"`; raw bins are never
drawn as a calibration curve unless `prediction_scale="raw"`, which labels the
note raw.

**Calibrate the interpreted model.** Pass the tuned, fitted best estimator
(or a factory that rebuilds it with the recorded best_params and parity
parameters), never a fresh default estimator: calibrating a default XGBoost
instead of the tuned one produced a calibrated AUC of .738 where the paper
interpreted .8082. `calibration.model` must name the interpreted model --
the helper derives it from the estimator class when `model_name` is omitted.
The legacy `calibration_report` remains available for raw inspection, but its
in-sample `fit_scope=train_only` is superseded for probability claims by the
out-of-fold path above.

## When class weights were used

Class weights change what the model output means: the positive class is
inflated relative to the observed rate, so raw probabilities are not
calibrated probabilities for the population the reader has in mind. The
certified fix is

1. recalibrate on OUT-OF-FOLD predictions from the TRAINING split (Platt =
   logistic on log-odds; isotonic = monotone step function), then report BOTH
   the raw and calibrated versions and interpret the calibrated one; the
   calibration threshold is chosen separately on the calibrated out-of-fold
   predictions. Fitting the calibrator on in-sample training predictions
   overstates confidence, and fitting it on test labels or the full sample
   leaks the outcome into every probability-scale metric.

Removing class weights for the probability models is an alternative only if
the whole battery is refit that way; the parity rule in the
class-imbalance-parity skill still governs fitting and discrimination.

## Table 1 lines (coordinate with the table source of truth)

The model-performance table carries `Brier (calibrated)` and
`Brier skill (calibrated)` for the interpreted model with `Base-rate Brier`
beside them, next to AUC/PR-AUC and recall/precision at
`decision_threshold.threshold`, the one threshold for every model. A raw Brier
appears only in a column labelled `Brier (raw)`. The caption states that
threshold (`decision_threshold.threshold`) and the base rate. If the calibrated skill score is negative,
the prose says the model is worse than a constant; that sentence is mandatory,
not optional.

## Critic rows

| ID | Item | Severity | Check |
|---|---|---|---|
| `cal_01` | Brier skill score present | major | `results.calibration.brier_skill_score` exists whenever `brier` exists. |
| `cal_02` | Base-rate reference stated | major | The paper reports the base rate (or `brier_base_rate`) beside the Brier score. |
| `cal_03` | Weighted model recalibrated or disclosed | major | If class weights were used and anything probability-scale is reported, `calibrated` metrics exist or Methods states the raw probabilities are not calibrated. |
| `cal_04` | Fit scope | critical | Recalibration is fitted on OUT-OF-FOLD training predictions only (not in-sample training fits, not test labels, not the full sample). |
| `cal_05` | Threshold separate | critical | The classification threshold is chosen on calibrated out-of-fold predictions; it is not fixed at .50 on an imbalanced outcome and never chosen on test labels. |

Methods checker codes: `CALIBRATION_NO_SKILL_SCORE`,
`CALIBRATION_NOT_RECALIBRATED_WITH_WEIGHTS`.
