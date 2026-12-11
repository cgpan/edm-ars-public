---
name: train-only-preprocessing
layer: methodology
description: Imputation, scaling, encoding and resampling are fitted on TRAINING data only and applied to test — a leak checker reads the generated code for fit-before-split.
trigger_keywords:
  - imputer
  - scaler
  - leakage
  - pipeline
  - fit_transform
applicable_task_types: []
applicable_datasets: []
applicable_stages:
  - DataEngineer
  - Analyst
  - Critic
priority: 2
references_skills:
resources: []
version: "1.0"
rule_severity: mandatory
---

# Train-Only Preprocessing (section 4.4)

## MANDATORY: fit on training data only

Imputation statistics, scaling parameters, category mappings and resampling
must be fitted on the TRAINING rows and then applied to test. Fitting on the
combined frame leaks test information into training; it is silent
methodological invalidity — the metrics look fine and are not.

Fit-then-transform, never fit on the concatenated frame:

```python
import analysis_helpers

train_X, test_X, impute_report = analysis_helpers.fit_imputer(
    train_X, test_X, strategy="median")            # report["fit_scope"] == "train_only"
train_X, test_X, scale_report = analysis_helpers.fit_scaler(
    train_X, test_X, method="standard")

# One-hot encoding already fits on train only:
train_X, test_X, encoding_report = analysis_helpers.encode_categoricals(
    train_X, test_X, cat_cols)
```

## The standard pipeline order

1. Drop rows with a missing OUTCOME (before anything else; never impute the
   outcome).
2. Split train/test (group-aware on HSLS:09; `grouped_train_test_split`).
3. Fit every preprocessing object on train only, transform test with it.
4. Resample (SMOTE) only inside the training folds, and only when no
   group-aware split is in use.
5. Tune and cross-validate inside the training data; never on test.

## Violations the checker reports (PREPROCESSING_FIT_ON_FULL_DATA)

- `SimpleImputer/IterativeImputer/StandardScaler/....fit(...)` on `df` or
  `full_df` before `train_test_split`;
- `fit_transform` on the full frame followed by a split of the same frame;
- median/mean computed on the full frame and passed to `fillna`;
- SMOTE / `fit_resample` applied before the split;
- fitting a scaler on `train_X` and `test_X` concatenated, or on test.

## Reporting

Methods names what was imputed (variable, method, training-sample %) and
states that all preprocessing was fitted on training data only. If
`IterativeImputer` was used for high-missingness covariates, say so and say
that a single imputation does not propagate imputation uncertainty (that is a
limitation of the analysis, stated once).

Methods checker code: `PREPROCESSING_FIT_ON_FULL_DATA`.
