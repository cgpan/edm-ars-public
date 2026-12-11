---
name: shap-explainer-selection
layer: methodology
description: Pick the right SHAP explainer per model family; constrain KernelExplainer; never SHAP a stacking ensemble.
trigger_keywords:
  - shap
  - explainer
  - importance
  - interpretability
  - kernelexplainer
  - treeexplainer
applicable_task_types: []
applicable_datasets: []
applicable_stages:
  - Analyst
  - Critic
priority: 1
references_skills: []
resources: []
version: "1.0"
---

# SHAP Explainer Selection

Compute SHAP values for the **best individual model only**.
StackingEnsemble is excluded from SHAP regardless of performance.

## Explainer mapping (complete)

| Model family | SHAP explainer |
|---|---|
| `LogisticRegression`, `LinearRegression` | `shap.LinearExplainer` |
| `ElasticNet`, `SGDClassifier` (elasticnet) | `shap.LinearExplainer` |
| `RandomForestClassifier`, `RandomForestRegressor` | `shap.TreeExplainer` |
| `XGBClassifier`, `XGBRegressor`, `LGBMClassifier`, `LGBMRegressor` | `shap.TreeExplainer` |
| `MLPClassifier`, `MLPRegressor` | `shap.KernelExplainer` (with the constraints below) |
| `StackingClassifier`, `StackingRegressor` | **SKIP** — never compute SHAP for stacking |

## KernelExplainer constraints (MLP only)

`KernelExplainer` is acceptable **only** for MLP models, and only with all
of the following constraints. Without these, the call will silently grow
into a multi-hour computation.

- **Sample cap**: 1,000 rows from the test set (`random_state=42` if
  `n_test > 1000`).
- **Background**: `shap.kmeans(train_X, 100)`.
- **`nsamples`**: 500.
- **Hard timeout**: 600 seconds. Wrap the call in a subprocess or
  signal-based timeout.
- **Fallback on timeout**: skip SHAP for MLP and fall back to the
  next-best non-MLP individual model for ALL interpretability outputs
  (beeswarm, bar plot, PDPs, `feature_importance.csv`). Document the
  fallback in `results.warnings` with the name of the model used.

## Use the project's helper, not raw `shap` calls

Always go through `analysis_helpers` so list-vs-array edge cases and plot
formatting are handled consistently:

```python
import analysis_helpers
import numpy as np

# 1. Compute SHAP values — handles list-vs-array, Explanation objects, etc.
shap_vals = analysis_helpers.safe_shap_values(explainer, X_shap)
# shap_vals is always a clean 2D numpy array (n_samples, n_features)

# 2. Derive feature importance.
mean_abs_shap = np.abs(shap_vals).mean(axis=0)
top_feat_names = list(X_shap.columns[np.argsort(mean_abs_shap)[::-1]])

# 3. Save SHAP plots — returns ["shap_summary.png", "shap_importance.png"].
shap_figs = analysis_helpers.save_shap_plots(shap_vals, X_shap, output_dir)

# 4. Save partial dependence plots — returns list of filenames.
pdp_figs = analysis_helpers.save_pdp_plots(
    best_model, train_X, top_feat_names, output_dir
)

# 5. The attribution figure note must disclose BOTH numbers it draws:
#    n = shap_sample_n = the rows the SHAP values were actually computed on
#    (after any cap/subsample, e.g. 1,000), and
#    partition_n = the size of the plotted test partition (3,477 for the
#    round-1 paired cell). Record results["shap_sample_n"] BEFORE the figure
#    call; partition_n must come from len(test_y) / data_report["n_test"],
#    never from len(test_predictions) and never from the analytic n. The
#    round-1 page check failed the paired figure because its sidecar
#    recorded n = 1,000 and no partition_n (a "display_number_conflict" with
#    results.calibration.n = 3,477).
results["shap_sample_n"] = int(len(X_shap))
plot_helpers.attribution_plot(
    top_features, output_dir, id="pred_fig3_attribution",
    model=best_model_name, estimand="feature_attribution",
    sample="held-out test split", partition="test",
    n=results["shap_sample_n"],        # rows the attribution was computed on
    partition_n=len(test_y),           # plotted test partition size
)
```

Do **not** call `explainer.shap_values()` directly and do **not** call
`shap.summary_plot()` directly — both have list-vs-array gotchas the
helpers already smooth over.

## Interpretability output rule

All interpretability outputs come from the best individual model only.
StackingEnsemble is reported in `model_comparison.csv` but never used as
the SHAP source — even if it is the overall best model.

If the best individual model is MLP and KernelExplainer times out, the
fallback non-MLP individual model produces every interpretability output;
document the fallback in `results.warnings`.

## Verification rules (Critic)

The Critic must verify:

1. The model that produced the SHAP outputs has the correct explainer per
   the table above.
2. StackingEnsemble does NOT appear as the SHAP source.
3. If KernelExplainer was used, the model is MLP and the constraints
   (sample cap ≤ 1,000, `nsamples` ≤ 500) are satisfied.
4. If MLP timed out, the fallback model is documented in
   `results.warnings`.
5. If SHAP is absent because every model failed the quality gate, the
   warning is present and `shap_skipped: true` is set.

Each violation is a major issue.

## Phase 1d: certified SHAP handling and the failure rule (F23)

### The (n, p, 2) return shape

In the pinned sandbox (shap 0.46.0, scikit-learn 1.5.2) `TreeExplainer` on a
binary scikit-learn forest returns an ndarray of shape `(n, p, 2)` — class 0
and class 1 attributions on the last axis. Older shap returned a list of two
arrays; XGBoost and linear explainers differ again. `safe_shap_values` now
normalises ALL of these to the positive-class `(n, p)` matrix and raises a
clear error on a multiclass 3-D array instead of returning it.

Generated code MUST call the helper:

```python
shap_vals = analysis_helpers.safe_shap_values(explainer, X_shap)
# always 2-D (n_samples, n_features); downstream mean/argsort/index is safe
```

Never call `explainer.shap_values(...)` directly, never index class 1 by
hand, and never assume the return shape. The methods checker reports
`SHAP_ARRAY_SHAPE_UNHANDLED` when a raw call is present or when the copied
helper in the run directory lacks the 3-D branch.

### When SHAP fails: classified retry, then drop

1. Classify the failure (missing explainer for the model, array shape,
   timeout).
2. Retry once with the fix that matches the class: use the certified helper,
   correct explainer family per the table above, sample cap for
   KernelExplainer.
3. If it still fails, DROP the interpretability secondary analysis:
   - one sentence in Methods: "The feature-attribution analysis did not
     complete and is not reported.";
   - a note in `results.warnings` and the review packet;
   - nothing in Limitations. It must never become "the most consequential
     limitation". F23: that exact sentence turned a software bug into the
     paper's headline limitation and cost the study its interpretability
     contribution.

If SHAP is absent because every model failed the quality gate, the existing
rule stands: `shap_skipped: true` plus the warning.

## Source provenance

Canonical source: `agent_prompts/analyst.yaml` §"SHAP Interpretability
Protocol" (most complete prose with explainer table, KernelExplainer
constraints, helper-function guidance).

Merged content from:
- `data_registry/task_templates/prediction.yaml` §`shap_protocol`
  (machine-readable mapping including `XGBClassifier` vs `XGBRegressor`
  and `MLPClassifier` vs `MLPRegressor` variants)
- `data_registry/evaluation_rubrics/methodological_checklist.yaml` items
  `an_05`, `an_08`, `an_09`, `an_10` (Critic verification language and
  the StackingEnsemble exclusion + MLP fallback documentation rules)
