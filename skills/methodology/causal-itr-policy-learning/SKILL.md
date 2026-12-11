---
name: causal-itr-policy-learning
layer: methodology
description: M6 — doubly-robust policy learning; DR pseudo-outcomes + shallow sklearn policy tree restricted to rule_covariates; no econml dependency.
trigger_keywords:
  - policy
  - rule
  - targeting
  - regime
  - itr
  - treatment-rule
applicable_task_types:
  - causal_itr
applicable_datasets: []
applicable_stages:
  - Analyst
priority: 1
references_skills:
  - causal-itr-policy-value-evaluation
  - causal-forest-cate
  - causal-positivity-diagnostics
  - causal-data-engineer-contract
resources: []
version: "1.1"
rule_severity: mandatory
---

# Causal ITR Policy Learning (M6)

Learn an interpretable treatment rule π(x) ∈ {0, 1} that maximizes the
doubly-robust estimate of the population outcome, conditioning ONLY on
`research_spec.rule_covariates`.

## The recipe (sklearn only — econml is NOT installed in the sandbox)

1. **Cross-fitted nuisance models** (K = 5, `GroupKFold` on the
   school cluster IDs per D1; `random_state=42` everywhere):
   - Outcome models `μ̂₁(x)`, `μ̂₀(x)`: `GradientBoostingClassifier`
     (binary Y, use `predict_proba`) or `GradientBoostingRegressor`
     (continuous Y), fit separately on treated / control rows of the
     TRAINING folds, predicted on the held-out fold.
   - Propensity `ê(x)`: `LogisticRegression(max_iter=1000)` on the full
     adjustment set; clip to `[0.02, 0.98]`.
2. **DR pseudo-outcome (per unit, out-of-fold):**

   ```
   Γ_i = μ̂₁(x_i) − μ̂₀(x_i)
         + T_i · (Y_i − μ̂₁(x_i)) / ê(x_i)
         − (1 − T_i) · (Y_i − μ̂₀(x_i)) / (1 − ê(x_i))
   ```

3. **Policy tree via weighted classification**: fit
   `DecisionTreeClassifier(max_depth=2, min_samples_leaf=200,
   random_state=42)` on features = rule_covariates ONLY, labels =
   `(Γ_i > 0)`, `sample_weight = |Γ_i|`. This is the standard
   weighted-classification reduction of policy learning.
4. **Rule extraction**: walk the fitted tree and emit
   `policy_rule_text` as a human-readable conjunction per leaf (e.g.
   "treat if X1SES < -0.12 and X1TXMTSCOR < 51.3"). Depth > 3 is a
   contract violation — interpretability is the point.
5. Report `n_treated_by_rule` / `share_treated_by_rule` on the analytic
   sample. A rule that treats < 2% or > 98% of students is effectively
   constant — flag in warnings and let M7's best-constant comparison
   carry the story.

## Deterministic implementation (MANDATORY - R3-followup)

Do NOT re-implement the recipe: call the shipped helpers
(`import analysis_helpers`):

```python
gamma = analysis_helpers.itr_dr_pseudo_outcomes(df, T, Y, adjustment_cols, groups=school_ids)
tree, rule_text, share, rule_covariates_used = analysis_helpers.itr_learn_policy_tree(
    df, gamma, rule_covariate_cols
)
```

The helper returns FOUR values. `rule_covariates_used` is the list of
covariates the fitted tree actually splits on, read from the tree itself.
Report it verbatim in `estimates.M6.rule_covariates_used`; never report the
offered `rule_covariate_cols` as if they were used, and never walk
`tree.tree_` by hand (a hand-rolled walk tested `node.feature >= 0` on
numpy arrays and crashed with "truth value ... ambiguous").

`itr_learn_policy_tree` raises ValueError on a degenerate rule (share
outside [0.02, 0.98]) - catch it and report "no meaningful targeting
rule" honestly (F-R3-M6-SCALE-DEGENERATE-RULE was a live
treat-everyone rule with thresholds outside the covariate ranges from
a hand-rolled re-implementation).

## Hard constraints

- Rule features = `rule_covariates` (resolved via D1's
  `resolve_encoded_columns`) and NOTHING else. Using the full
  adjustment set in the tree is a violation: rule covariates are the
  variables a school could actually observe and act on at decision
  time.
- The tree is fit on out-of-fold Γ̂ — never refit nuisances in-sample.
- Positivity first: apply G3's trimming/overlap handling BEFORE
  computing Γ (clipped ê is a floor, not a substitute for the G3
  diagnostics).

## Output schema

`estimates.M6` per the causal_itr Analyst prompt: `policy_rule_text`,
`tree_depth`, `rule_covariates_used`, `n_treated_by_rule`,
`share_treated_by_rule`, `policy_value`, `value_gain_treat_all`,
`value_gain_treat_none`, `notes`.

### Required-keys contract (a released ITR paper cannot omit these)

These are the spec's declared primary-analysis keys; the round-1
ho_itr cell blocked with primary_analysis_failed because a degenerate
treat-all rule recorded status="failed" and omitted them.

- `estimates.M6.policy_value` = the recorded cross-fitted policy value.
- `estimates.M6.value_gain_treat_all` =
  `policy_value - estimates.M7.value_treat_all`.
- `estimates.M6.value_gain_treat_none` =
  `policy_value - estimates.M7.value_treat_none`.
- A degenerate rule is a FINDING, not a reason to omit keys: keep the keys,
  set `status` to "degenerate"/"failed", and say in `notes` that the rule
  does not beat the best constant. These are arithmetic on recorded M7
  numbers; never compute an M7 number the evaluation did not record. The
  deterministic seat belt `src.itr_contract.ensure_primary_analysis_keys`
  fills the same keys at ANALYZING, but the generated code must record them.

`estimates.M7.subgroup_value_parity` must be a NON-EMPTY
variable -> level -> `{policy_value, n, n_positive, ci_lower, ci_upper}`
mapping for the covered subgroups; `{}` means "no subgroup values" and the
required `itr_tab3_subgroups` table cannot be built. If a subgroup could not
be estimated, record the row with its n and put the reason in
`subgroup_value_parity_note` rather than dropping the mapping.

## Failures prevented

Rule-covariate leakage (conditioning on unactionable covariates);
in-sample policy evaluation; black-box uninterpretable regimes;
degenerate near-constant rules reported as "targeting".

## Phase 1d section 4: spec soundness and crash honesty

### The exposure must be manipulable, or the estimand hypothetical

A causal-ITR spec whose treatment is a median split of a measured
psychological construct (e.g. `X1MTHEFF` math self-efficacy) is not
estimating the effect of an intervention a school could assign. "Above vs
below median self-efficacy" is a naturally occurring state; the policy value
of "being above median" is not the effect of any counselling program.

Before planning M6/M7, the spec MUST contain ONE of:

```yaml
# Option A: an explicit hypothetical intervention
hypothetical_intervention:
  intervention: "assignment to a support program intended to raise math self-efficacy"
  definition: "the intervention shifts the latent factor score by the observed above-median vs below-median contrast"
  target_population: "HSLS:09 Wave-4 respondents, overlap population"
  assumptions: ["no unmeasured confounding", "consistency", "positivity"]
  estimand: "policy value of assigning the intervention by the learned rule"
```

or be reframed as a PREDICTION / associational heterogeneity question (which
subgroup has higher college attendance), with no policy-value language.

If neither is present, the methods checker reports
`NON_MANIPULABLE_EXPOSURE` and the run must reframe or add the block — the
prose cannot repair a spec that asks for unassignable effects.

### Helper call signature: column names OR aligned arrays

The ITR helpers accept a column name or an aligned 1-D array for
`treatment_col`/`outcome_col`:

```python
gamma = analysis_helpers.itr_dr_pseudo_outcomes(
    df, "X1MTHEFF_binary", "X4EVRATNDCLG", adj_cols, groups=school_ids)
# or: analysis_helpers.itr_dr_pseudo_outcomes(df, T, Y, adj_cols, groups=school_ids)
```

They validate the length and raise a clear error. The released ITR run passed
the treatment/outcome VECTORS into the column-name slots; the helper indexed
`df[array]`, raised `None of [Index([...])] are in the [columns]`, and BOTH M6
and M7 crashed. A default "no meaningful targeting rule" object was then
recorded and written up as a finding (FATAL in the LSAR review). After any
helper exception:

- record `estimates.M6.status = "failed"` / `estimates.M7 = nulls` — never a
  default object that looks like a learned rule;
- set `primary_estimate_present: false` and let the release gate see it;
- the paper may report the failed attempt in one Methods sentence and lead
  with the valid comparator (M1), never with "the rule collapses to a
  constant" as if it were learned.

## Source provenance

Authored in V3.1 Arc R (R1) per the causal-ITR scope note (internal). The
weighted-classification reduction follows the standard
policy-learning literature (offline evaluation via DR scoring); the
sklearn-only constraint comes from `requirements-sandbox.txt`.
