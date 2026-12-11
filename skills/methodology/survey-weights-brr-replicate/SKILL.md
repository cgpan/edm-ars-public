---
name: survey-weights-brr-replicate
layer: methodology
description: HSLS:09 public-use analysis weights and BRR replicate weights — weighted descriptives with design-based SEs, and a weighted sensitivity check for prediction metrics (registries corrected per F22).
trigger_keywords:
  - brr
  - replicate
  - survey
  - weighting
  - population
  - w1student
applicable_task_types: []
applicable_datasets:
  - hsls09_public
applicable_stages:
  - DataEngineer
  - Writer
priority: 2
references_skills:
resources: []
version: "1.0"
rule_severity: recommended
---

# Survey Weights and BRR Replicate Weights (F22)

## The extract HAS the weights (registry corrected in Phase 1d)

The HSLS:09 public-use extract carries 25 main analysis weights and 200 BRR
replicate weights for each weight family (`W1STUDENT001 ... W1STUDENT200`,
`W2STUDENT001 ...`, etc.). STRAT_ID, SCH_ID, X1NCESID and `psu` are
suppressed (all `-5`), but BRR variance does NOT need them: the replicate
weights encode the design, and NCES documents BRR as the supported public-use
variance method.

The old registry sentence — "weights cannot be used correctly without the
accompanying variance strata and PSUs" — was exactly backwards and is
retracted. Provenance: NCES 2015-036 student codebook (PDF pp. 988-1021) and
NCES 2020-004 section 5.3.2 / PDF pp. 78-79.

## Which weight

Match the weight to the wave and sample the quantity is measured on. Never
mix weights across waves.

| Quantity | Weight |
|---|---|
| Base-year (9th-grade) constructs, 2009 | `W1STUDENT` |
| First follow-up / 11th grade | `W2STUDENT` |
| Second follow-up / 12th grade | `W3STUDENT` |
| 2016 update panel | `W4STUDENT` (longitudinal panel weights: `W4W1W2W3STU`) |
| PETS-SR postsecondary records | `W5PSTRANS` / `W5PSRECORDS` |

If the outcome is Wave-4 college attendance and the analytic sample requires
Wave-4 response, the matching longitudinal weight (e.g. `W4W1W2W3STU`) is the
defensible choice; say which weight was used and which population it
describes.

## BRR variance

NCES 2020-004 eq. 5-1 (Wolter 2007):

```
var(theta) = (1/R) * sum_{r=1..R} (theta_r - theta)^2,  R = 200
```

where `theta` is the weighted estimate and `theta_r` the estimate computed
with replicate weight `r`. No Fay adjustment for HSLS:09 (`fay_k=0`).

```python
import analysis_helpers

# values: e.g. ever attended college; weights: W1STUDENT; replicate: (n, 200)
brr = analysis_helpers.weighted_mean_brr(
    values, weights, replicate_weights, weight_variable="W1STUDENT")
# brr = {estimate, se, ci_lower, ci_upper, n_replicates, method: "BRR", ...}
```

## Loading the weight and replicate columns in the sandbox

The extraction step copies the weight declared in the registry
(`W1STUDENT`) into `analytic_input.csv`. The 200 replicate columns are not
copied by default; the sandbox mounts the raw file read-only at
`RAW_DATA_PATH`, so generated code can load exactly the columns it needs:

```python
import os, pandas as pd
import analysis_helpers

base = "W1STUDENT"
names = analysis_helpers.replicate_weight_columns(base, 200)["columns"]
raw = pd.read_csv(os.environ["RAW_DATA_PATH"], usecols=["W1STUDENT"] + names)
# align to the analysis rows by STU_ID before merging; never assume row order.
```

If the analysis input was filtered (outcome non-missing, Wave-4 respondents),
align on `STU_ID` and report the number of rows dropped by the merge.

## Weighted sensitivity check for prediction metrics

Prediction papers keep the analytic-sample unweighted estimand and ADD a
weighted sensitivity check:

```python
weighted = analysis_helpers.weighted_prediction_metrics(
    y_true, y_prob, weights, weight_variable="W1STUDENT")
# weighted["unweighted"] vs weighted["weighted"]: auc, brier, prevalence
```

Report both columns in one sentence: "The unweighted test AUC was X; the
survey-weighted sensitivity estimate was Y (W1STUDENT; 200 BRR replicates for
the descriptive interval)." Neither replaces the other.

## Reporting rules

- Unweighted analysis: say the estimand is the analytic sample, not the
  national population; do not claim population representativeness.
- Weighted analysis: name the weight, the wave/population it represents, and
  the BRR replicate count; report design-based SEs from the replicate
  weights.
- Never say "no weighted estimate is computable from this file" — it is false.
- Survey weights are design variables, never predictors. The Tier-3 rules
  keep `^W[0-9]` out of the analytic predictor pool; that exclusion is about
  prediction, not availability.
