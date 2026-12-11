---
name: class-imbalance-parity
layer: methodology
description: One imbalance mechanism per model family with documented parity (F20), plus the Phase 1h probability rule — the probabilities the paper interprets are recalibrated on out-of-fold training predictions, the threshold is chosen separately, and discrimination is reported apart from calibration.
trigger_keywords:
  - scale_pos_weight
  - class_weight
  - smote
  - imbalance
  - pr-auc
  - minority
applicable_task_types:
  - prediction
applicable_datasets: []
applicable_stages:
  - Analyst
  - Critic
priority: 2
references_skills:
  - calibration-reporting
resources: []
version: "1.0"
rule_severity: mandatory
---

# Class-Imbalance Parity (F20)

## MANDATORY: the same imbalance handling for every model

A model comparison in which some models are class-weighted and one is not is
not a comparison. F20: the released dropout paper said in Methods that
imbalance was addressed "through balanced class weights during training", but
`class_weight="balanced"` was passed only to LogisticRegression,
RandomForest and ElasticNet. XGBoost was fitted as

```python
XGBClassifier(random_state=42, eval_metric="logloss", n_jobs=-1,
              use_label_encoder=False)          # no scale_pos_weight
```

and its positive-class recall at the default threshold was .0065 (1 of 154
positives). The Methods sentence was false for that model, and its "best"
accuracy (.957) was a majority-class artifact.

## The certified plan

Never hand-pick weights per model. Call the helper once and pass each model
its family parameters:

```python
import analysis_helpers

plan = analysis_helpers.imbalance_parity_plan(
    ["LogisticRegression", "RandomForest", "XGBoost", "ElasticNet", "StackingEnsemble"],
    train_y_arr,
)
# plan["parity"] must be True; plan["needs_attention"] must be empty
params = plan["models"]["XGBoost"]["params"]        # {"scale_pos_weight": neg/pos}
xgb = XGBClassifier(random_state=42, eval_metric="logloss", n_jobs=-1, **params)
results["imbalance_handling"] = plan
```

Per-family mapping (the helper implements it):

| Family | Mechanism |
|---|---|
| XGBoost / LightGBM | `scale_pos_weight = n_negative / n_positive` (LightGBM also accepts `is_unbalance`) |
| CatBoost | `auto_class_weights="Balanced"` |
| scikit-learn classifiers | `class_weight="balanced"` |
| MLP, GradientBoosting | no native mechanism: pass `sample_weight` to fit or tune the decision threshold, and say so |
| StackingEnsemble | base learners carry the mechanism; the meta-learner is fitted on their outputs |

These mechanisms apply to FITTING and to DISCRIMINATION. They do not make the
model's output a calibrated probability: class weighting inflates the positive
class relative to the observed rate, so a weighted model's raw Brier is not a
probability-scale result for the population (J14).

## MANDATORY: probability interpretation (Phase 1h section 4.4)

A prediction paper's probability claims must come from calibrated
probabilities. The fix can be either unweighted probability models or a
calibrator fitted on held-out folds of the TRAINING split; the project's
certified path is the latter so parity/discrimination evidence is unchanged:

```python
import analysis_helpers

block = analysis_helpers.calibrated_probability_pipeline(
    estimator_factory,          # returns the interpreted model, unfitted,
                                # with the parity params re-applied each fold
    train_X, train_y_arr, test_X, test_y_arr,
    n_splits=5, method="platt", # or "isotonic"
)
results["calibration"] = block["calibration"]                        # raw + calibrated
results["probability_calibration"] = block  # the calibrated threshold stays where the block puts it, results["probability_calibration"]["threshold"]; results["decision_threshold"] is the one training threshold of decision_threshold_from_training
results["probability_calibration_policy"] = block["policy"]
results["discrimination"] = block["discrimination"]                  # AUC, separate
```

Rules the helper enforces and the paper must state:

- the calibrator is fitted on OUT-OF-FOLD training predictions, never on test
  labels and never on in-sample training predictions;
- the paper names each threshold by what it is and what it applies to, and
  never calls either one "the" threshold without saying which. The calibrated
  threshold (`probability_calibration.threshold.threshold`) is chosen on the
  calibrated out-of-fold predictions and applies to the interpreted model's
  calibrated probabilities only. The training threshold
  (`decision_threshold.threshold`) is the one threshold behind every model's
  thresholded metrics, set on the training data by its rule
  (`decision_threshold.rule`). The paper states the model whose training
  probabilities set it, and whether they were in-sample or out-of-fold, only
  as the record names them (`decision_threshold.model_name`,
  `decision_threshold.prediction_scope`). Where the record says "not stated by
  the analysis", "not recorded by the analysis" or "not matched to a recorded
  call", the paper says so; a model or scale the record gives "as the analysis
  states it, not matched to a recorded call" is reported as the analysis's own
  statement, with that caveat. Neither threshold is fixed at .50 on an
  imbalanced outcome unless the locked spec says why, and neither is chosen on
  the test set;
- report the calibrated Brier, Brier skill score against the base-rate
  constant, ECE and Cox slope/intercept for the model the paper interprets;
- report discrimination (AUC/PR-AUC) separately; a monotone calibrator must not
  be used to claim a discrimination change.

## SMOTE is not a substitute under a group-aware split

`analysis_helpers.apply_smote` declines when `group_ids` is supplied: a
synthetic row has no school, and inventing one would leak a school across the
split. So on HSLS:09 (group-aware split mandatory) SMOTE is usually declined,
and class weights are the only parity mechanism. Do not write "SMOTE was
applied" because the call site exists — read `smote_meta["applied"]`. The
methods checker distinguishes a global resampling step that actually applied
from one that was declined (`results.warnings`).

## Reporting and verification

- Methods states the mechanism for EVERY model family, not a generic
  "we addressed imbalance", and states the Phase 1h probability policy for the
  interpreted model (out-of-fold calibration, a separately chosen calibrated
  threshold that applies to its calibrated probabilities only).
- Report `recall_positive` and `precision_positive` at
  `decision_threshold.threshold`, the one threshold for every model, plus
  PR-AUC and balanced accuracy. Accuracy alone is not a result on an
  imbalanced outcome.
- Report the interpreted model's calibrated calibration block (with
  `brier_base_rate` and `brier_skill_score`) beside its discrimination; never
  present a weighted model's raw Brier as a calibrated probability.
- `results.json` carries `imbalance_handling` (the plan), `calibration`
  (raw + calibrated), `decision_threshold`, `probability_calibration_policy`
  and `discrimination`.
- Critic: any imbalanced classification battery with a model family lacking
  its mechanism is a major issue; an unweighted XGBoost beside weighted
  scikit-learn models is critical (it invalidates the model comparison). A
  probability-scale claim from a weighted model without out-of-fold
  calibration, or a threshold chosen on test labels, is critical.
- Methods checker code: `ABSENT_CLASS_WEIGHT`.
