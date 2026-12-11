---
name: hsls09-csv-format-quirks
layer: dataset
description: HSLS:09 public-use CSV stores text labels for categorical variables, not numeric codes; never coerce all columns to numeric.
trigger_keywords:
  - hsls
  - hsls09
  - csv
  - categorical
  - label
  - labels
  - to_numeric
  - coerce
applicable_task_types: []
applicable_datasets:
  - hsls09_public
applicable_stages:
  - DataEngineer
priority: 1
references_skills: []
resources: []
version: "1.0"
rule_severity: mandatory
---

# HSLS:09 CSV Format Quirks

The HSLS:09 public-use CSV stores **text labels** for categorical
variables, NOT numeric codes. This is the single most error-prone
aspect of working with the file and has caused real pipeline failures
in the past.

## What the data actually looks like

| Variable | Sample values |
|---|---|
| `X1SEX` | `"Male"`, `"Female"` (not `1`, `2`) |
| `X1RACE` | `"White, non-Hispanic"`, `"Black/African-American, non-Hispanic"`, ... |
| `X1STUEDEXPCT` | `"Complete a Bachelor's degree"`, `"High school diploma or GED"`, ... |
| `X1PAREDU` | `"Bachelor's degree"`, `"High school diploma or GED"`, ... |
| `X4EVERDROP` | `"Yes"`, `"No"` (not `1`, `0`) |
| Missing values | `"Missing"`, `"Unit non-response"`, `"Item legitimate skip/NA"`, `"Data suppressed"`, `"Component not applicable"`, `"Don't know"` |

Some binary variables are **not** Yes/No. `X4EVRAPPCLG` is
`"Applied or registered"` / `"Never applied or registered"`. Always read the
variable's own labels (the user message's Value labels block and the registry
codebook) before recoding -- never assume Yes/No.

## NEVER do this

```python
# WRONG — silently nulls every categorical value, producing 100% missingness.
df = df.apply(lambda col: pd.to_numeric(col, errors="coerce"))
```

`pd.to_numeric(errors='coerce')` on a column of text labels turns every
non-numeric string into `NaN`. Apply it to all columns and you destroy
every categorical predictor in the dataset. The pipeline will continue
without raising, the imputer will fill the resulting NaNs, and the
final results will be junk.

## DO this instead

1. **First**, replace the documented missing labels (text) with `NaN`.
   Reserved numeric codes are per column, never one list for the whole
   frame (see `hsls09-missing-codes`: the host has already emptied `-8`,
   `-9` and every whole negative number below a continuous variable's
   range; `-1.00` is a real score of several scales):

   ```python
   missing_labels = [
       "Missing", "Unit non-response", "Item legitimate skip/NA",
       "Data suppressed", "Component not applicable", "Don't know",
   ]
   df = df.replace(missing_labels, pd.NA)
   ```

2. **For categorical predictors**, label-encode the remaining text
   values to integers before any numeric operation (e.g.,
   `IterativeImputer`):

   ```python
   from sklearn.preprocessing import LabelEncoder
   for col in categorical_columns:
       df[col] = LabelEncoder().fit_transform(df[col].astype(str))
   ```

3. **For binary/categorical recodes, map each variable from ITS OWN labels**
   (I33). The user message gives the observed label set per variable and the
   registry gives the codebook labels. Never apply a global
   `{"Yes": 1, "No": 0}` map: HSLS:09 outcomes include labels such as
   `"Applied or registered"` / `"Never applied or registered"`, and a wrong
   map silently turns every value into `NaN`.

   ```python
   # RIGHT -- per-variable mapping from the observed labels / registry codebook
   df[outcome] = df[outcome].map({
       "Applied or registered": 1,
       "Never applied or registered": 0,
   })
   ```

4. **Only call `pd.to_numeric()`** on columns you have already confirmed
   are continuous/numeric.

## Mandatory: a recode that leaves 0 rows is a hard error (I33)

Two rules, both enforced by the pipeline:

1. A binary or categorical recode takes its labels from **that variable's**
   observed values and registry codebook -> nowhere else. The user message
   prints the observed label set for every binary/categorical spec variable.
2. If the recode leaves 0 rows (or a single class for the outcome), **raise a
   `ValueError` that prints the observed label set**:

   ```python
   observed = df[outcome].value_counts(dropna=False)
   if len(df) == 0 or len(observed) < 2:
       raise ValueError(
           "Outcome recode left no usable rows; observed labels: "
           + observed.to_dict().__repr__()
       )
   ```

   The pipeline records the observed label sets in `data_report.json` and the
   DataEngineer retry prints them. An empty frame must never flow on to
   `train_test_split` as "With n_samples=0".

## Mandatory: Cardinality guard before one-hot encoding

`pd.get_dummies` and similar one-hot encoders produce **one column per
unique value**. When applied to a continuous variable with thousands of
unique decimal values (e.g. `X1TXMTSCOR` with values like 50.123,
50.456, 50.789), the result is a junk feature space with tens of
thousands of columns and no meaningful signal. The Phase 2c R3.5
OpenAI run hit exactly this — `train_X.csv` came back at 20,112
columns / 1.6 GB because the LLM-generated DE code applied
`pd.get_dummies` to `X1TXMTSCOR`.

**Required check before one-hot encoding any column:**

```python
# WRONG -- one-hots everything object-typed:
df_encoded = pd.get_dummies(df)

# WRONG -- one-hots high-cardinality columns:
df[col] = pd.get_dummies(df[col])  # if df[col].nunique() > 100, this is wrong

# WRONG -- mutating the list you are iterating. This one SHIPPED:
onehot_cols = categorical_cols.copy()
for col in onehot_cols:
    if train_X[col].nunique() > 100:
        onehot_cols.remove(col)   # skips the NEXT element every time
# roughly half the high-cardinality columns evade the guard

# RIGHT -- decide from the REGISTRY type, and build a new list:
CONTINUOUS_TYPES = {"continuous"}

def is_categorical(col, registry_types):
    # The registry is the source of truth. Do NOT use the pandas dtype:
    # replacing labelled sentinels ("Missing", "Unit non-response") with
    # NaN turns a numeric column into object dtype, which makes a
    # continuous theta score look categorical.
    return registry_types.get(col, "categorical") not in CONTINUOUS_TYPES

onehot_cols = [
    c for c in predictor_cols
    if is_categorical(c, registry_types) and train_X[c].nunique(dropna=False) <= 100
]
label_cols = [
    c for c in predictor_cols
    if is_categorical(c, registry_types) and train_X[c].nunique(dropna=False) > 100
]
# everything else stays numeric, untouched
```

**MANDATORY RULE — the ceiling is enforced, not advisory.** After
encoding, `train_X` must have **at most 500 columns**. The orchestrator
checks this after the DataEngineer stage and sends the stage back on a
violation.

This is not hypothetical. `X1TXMTSCOR` — a standardised maths theta score
with 20,741 distinct values — was one-hot encoded into **16,705 dummy
columns**. The design matrix reached 18,806 x 16,945 and 1.8 GB, no model
could train inside any timeout, and three consecutive runs failed while
being misdiagnosed as "slowness". A typical prediction spec (≤30 raw
variables) encodes to roughly 50 columns; anything in the thousands is
structural corruption, so abort with `validation_passed: false` and name
the offending column.

## Snapshot original labels before encoding (for subgroup analysis)

The Analyst's subgroup analysis needs the original text labels (e.g.
`"Male"`/`"Female"`, race/ethnicity names) to produce readable group
keys in `subgroup_performance.csv`. Capture them on the analytic
DataFrame BEFORE any encoding:

```python
subgroup_cols = research_spec.get("subgroup_analyses", [])
available_subgroup_cols = [c for c in subgroup_cols if c in df.columns]
subgroup_snapshot = df[available_subgroup_cols].copy()
# ... (later) align subgroup_snapshot to test indices and save as test_protected.csv
```

## Source provenance

Canonical source: `agent_prompts/data_engineer.yaml` §"CRITICAL: HSLS:09
CSV Format Warning".

Merged content from: none — single-sourced.
