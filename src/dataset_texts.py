"""One source of the dataset-supplied texts a run uses (Phase 1j batch 56a-1;
the dataset stage's part 8; class B).

A hand-written dataset keeps today's literal text at every site, so its
:class:`DatasetTexts` record carries its ``kind`` only and nothing is computed
from a hand-written registry. A run's own registry gives the rest, from the
registry step (a) checked.
"""
from __future__ import annotations

import dataclasses
import json
import os
import re
from dataclasses import dataclass
from typing import Any, Mapping, Optional

from src import registry_resolver
from src.spss_files import spss_kind

HAND_WRITTEN = "hand_written"
GENERATED = "generated"
CLUSTERS_DECLARED = "declared"
CLUSTERS_NONE = "none"

_SLOT_RE = re.compile(r"\{(cluster_id|dataset|sample_n|waves)\}")

#: Batch 56a-1's substitutions for a run with its own registry (class B; decided by the builder,
#: docs/b56_design.md, the block "Before 56a-1's second call"). Each source is "prompt:<file>" (the
#: system_prompt of agent_prompts/<file>, as yaml.safe_load gives it) or "skill:<name>" (the skill's
#: body, as src.skills.loader gives it). Each entry is (old, count, variants): `old` occurs exactly
#: `count` times in the source; `variants` is {"any": new} or {"declared": new, "none": new}, chosen by
#: the run registry's clusters. A "declared" text may hold the slot {cluster_id}, replaced by the
#: cluster column's name (step (a) allows only ASCII letters, digits and underscores in it).
#: A source may also be "template:conference" (the text the Writer's `_template_for_style` returns
#: for the conference style), and a text may hold the slot {dataset} in any variant (replaced by
#: `DatasetTexts.quoted_name()`, or the words "the dataset" when that is None).
#: A source may also be "task-template:<name>.yaml" (raw text of
#: data_registry/task_templates/<name>.yaml, substituted before yaml.safe_load)
#: or "rubric:<file>" (raw text of data_registry/evaluation_rubrics/<file>,
#: substituted before yaml.safe_load). Variants are {"any": new},
#: {"declared": new, "none": new}, or {"none": new} (leaving declared unchanged).
#: Slots {cluster_id} (declared only), {dataset}, {sample_n} (comma-formatted
#: levels.student), and {waves} (JSON/YAML flow list of temporal_order) are
#: expanded in a single pass.
#: A source may also be "display:<id>" (a display's registry citation), "phrase:<id>"
#: (`display_text.CITATION_BY_DISPLAY_ID[<id>]`) or "figure-label:policy_values_plot"
#: (`figure_contract.POLICY_VALUES_X_LABEL`); their entries hold one "any" variant and no slot, and
#: `substitute_fixed` applies them.
GENERATED_RUN_SUBSTITUTIONS = {
    "prompt:analyst_causal_soo.yaml": (
        (
            "G4 balance, G5 sensitivity, D1 hsls09 conventions) to the diagnostics you",
            1,
            {"any": "G4 balance, G5 sensitivity) to the diagnostics you"},
        ),
        (
            "- Standard error estimation where you compute an extra: cluster-robust at\n"
            "  the school level using the cluster IDs reconstructed by DataEngineer (per\n"
            "  D1). For matched designs, prefer cluster-aware bootstrap with cluster as\n"
            "  the resampling unit.",
            1,
            {
                "declared": "- Standard error estimation where you compute an extra: cluster-robust on\n"
                "  the dataset's cluster column `{cluster_id}`. For matched designs, prefer\n"
                "  cluster-aware bootstrap with cluster as the resampling unit.",
                "none": "- Standard error estimation where you compute an extra: heteroskedasticity-robust\n"
                "  (HC3, as the engine's regression adjustment uses). The dataset declares no cluster column, so say that clustering is\n"
                "  not accounted for. For matched designs, use the ordinary bootstrap.",
            },
        ),
        (
            "  - K-fold cross-validation that ignores school clustering. If you cross-fit\n"
            "    (M4 AIPW/TMLE), use GroupKFold(school) per D1.\n",
            1,
            {
                "declared": "  - K-fold cross-validation that ignores the dataset's clusters. If you\n"
                "    cross-fit (M4 AIPW/TMLE), use GroupKFold on `{cluster_id}`.\n",
                "none": "",
            },
        ),
        (
            "Your headline result is an ATE/ATT/ATC/CATE estimate with a cluster-robust\n"
            "95% CI, NOT an AUC, F1, RMSE, R\u00b2, or any classification/regression metric.",
            1,
            {
                "declared": "Your headline result is an ATE/ATT/ATC/CATE estimate with a cluster-robust\n"
                "95% CI (clustered on `{cluster_id}`), NOT an AUC, F1, RMSE, R\u00b2, or any\n"
                "classification/regression metric.",
                "none": "Your headline result is an ATE/ATT/ATC/CATE estimate with a 95% CI\n"
                "(heteroskedasticity-robust or bootstrap, since this dataset declares no\n"
                "cluster column), NOT an AUC, F1, RMSE, R\u00b2, or any classification/regression\n"
                "metric.",
            },
        ),
        (
            '      "se_method": "<cluster_robust|cluster_bootstrap|abadie_imbens|etc>",',
            1,
            {
                "declared": '      "se_method": "<cluster_robust|cluster_bootstrap_matched_pairs|cluster_robust_wls|influence_function_cluster_sums|etc>",',
                "none": '      "se_method": "<hc3|bootstrap_matched_pairs|robust_wls|influence_function|etc>",',
            },
        ),
    ),
    "prompt:analyst_causal_itr.yaml": (
        (
            "G4 balance, G5 sensitivity, D1 hsls09 conventions) plus M6 (policy",
            1,
            {"any": "G4 balance, G5 sensitivity) plus M6 (policy"},
        ),
        (
            "(resolved\n   via D1's encoded-column lookup)",
            1,
            {"any": "(each resolved\n   to its encoded columns by prefix match on `<varname>_`)"},
        ),
        (
            "4. Standard errors: cluster-aware bootstrap at the school level (per D1).",
            1,
            {
                "declared": "4. Standard errors: cluster-aware bootstrap over the dataset's cluster column\n"
                "   `{cluster_id}`.",
                "none": "4. Standard errors: the ordinary bootstrap. The dataset declares no cluster\n"
                "   column, so say that clustering is not accounted for.",
            },
        ),
        (
            "constant policy (treat-all / treat-none) with a cluster-aware 95% CI \u2014 NOT a",
            1,
            {
                "declared": "constant policy (treat-all / treat-none) with a cluster-aware 95% CI\n"
                "(clustered on `{cluster_id}`) \u2014 NOT a",
                "none": "constant policy (treat-all / treat-none) with a bootstrap 95% CI (this\n"
                "dataset declares no cluster column) \u2014 NOT a",
            },
        ),
        (
            '      "se_method": "cluster_bootstrap",',
            1,
            {
                "none": '      "se_method": "bootstrap",',
            },
        ),
        (
            '      "policy_rule_text": "<human-readable rule, e.g. \'treat if X1SES < -0.12 and X1TXMTSCOR < 51.3\'>",',
            1,
            {
                "any": '      "policy_rule_text": "<human-readable rule, e.g. \'treat if predictor_a < -0.12 and predictor_b < 51.3\'>",',
            },
        ),
    ),
    "prompt:problem_formulator_causal_soo.yaml": (
        (
            "(which prepares\nthe analytic dataset and reconstructs school clusters per D1)",
            1,
            {
                "declared": "(which prepares\nthe analytic dataset and its cluster column `{cluster_id}`)",
                "none": "(which prepares\nthe analytic dataset)",
            },
        ),
    ),
    "prompt:problem_formulator_causal_itr.yaml": (
        (
            "(which prepares\nthe analytic dataset and reconstructs school clusters per D1)",
            1,
            {
                "declared": "(which prepares\nthe analytic dataset and its cluster column `{cluster_id}`)",
                "none": "(which prepares\nthe analytic dataset)",
            },
        ),
    ),
    "skill:causal-aipw-tmle": (
        (
            "**Adjustment-set resolution:** apply D1's `resolve_encoded_columns` rule when constructing\n"
            "the design matrix for the propensity model and the outcome model. Do not look up original\n"
            "categorical names in `df.columns` directly — categorical adjustment variables (X1RACE,\n"
            "X1PAREDU, X1SEX, etc.) have been one-hot encoded by DataEngineer into `<varname>_<level>`\n"
            "columns. See `skills/dataset/hsls09-causal-conventions/SKILL.md` § Encoded-column lookup.",
            1,
            {
                "any": "**Adjustment-set resolution:** categorical and binary adjustment variables have been one-hot encoded\n"
                "by DataEngineer into `<varname>_<level>` columns. When constructing the design matrix for\n"
                "the propensity model and the outcome model, resolve each adjustment-set variable to the\n"
                "column of its own name if `df.columns` holds one, else to every column whose name begins\n"
                "with `<varname>_`, and stop with an error naming the variable when there is neither. Do\n"
                "not look up an original categorical name in `df.columns` directly."
            },
        ),
        (
            "- Fold assignments **must respect school clusters** — use\n"
            "  `GroupKFold(5)` with `groups=pseudo_school_id` from D1.",
            1,
            {
                "declared": "- Fold assignments **must respect the dataset's clusters** — use\n"
                "  `GroupKFold(5)` with `groups` from the cluster column `{cluster_id}`.",
                "none": "- Fold assignments: the dataset declares no cluster column, so use the\n"
                "  analysis engine's folds: `GroupKFold(5)` with each row its own group.",
            },
        ),
        (
            "When the data has clustering (HSLS:09 has school clustering — see D1), the standard",
            1,
            {
                "declared": "When the data has clustering (this dataset declares its clusters in `{cluster_id}`), the standard",
                "none": "When the data has clustering (this dataset declares no cluster column, so use the plain\n"
                "variance and say that clustering is not accounted for), the standard",
            },
        ),
        (
            "analyses on postsecondary outcomes (`X4*`, `X5*` outcomes per D1).",
            1,
            {"any": "analyses on an outcome from a later wave that some respondents did not answer."},
        ),
        (
            "Cross-fitting (K=5, cluster-respecting via `GroupKFold`) handles",
            1,
            {
                "declared": "Cross-fitting (K=5, cluster-respecting via `GroupKFold` on `{cluster_id}`) handles",
                "none": "Cross-fitting (K=5; row-level folds, since this dataset declares no cluster column) handles",
            },
        ),
        (
            'clusters = df["school_id"].values',
            1,
            {
                "declared": 'clusters = df["_school_id"].values  # carries {cluster_id} via analysis_frame.csv',
                "none": "clusters = np.arange(len(df))  # dataset declares no cluster column: observation-level IF",
            },
        ),
        (
            "comparator_ses = [se_m1, se_m2, se_m3]  # cluster-bootstrap or cluster-robust SEs",
            1,
            {
                "none": "comparator_ses = [se_m1, se_m2, se_m3]  # robust or bootstrap SEs",
            },
        ),
        (
            "- Cross-fitting fold assignments must respect school clusters\n"
            "  (use `GroupKFold` with school IDs as groups, **not** `KFold` \u2014\n"
            "  `KFold` will leak schools across folds and inflate the propensity\n"
            "  model's apparent CV score).",
            1,
            {
                "declared": "- Cross-fitting fold assignments must respect the dataset's clusters\n"
                "  (use `GroupKFold` with `{cluster_id}` as groups, **not** `KFold` \u2014\n"
                "  `KFold` will leak clusters across folds and inflate the propensity\n"
                "  model's apparent CV score).",
                "none": "- This dataset declares no cluster column, so cross-fitting uses the\n"
                "  engine's row-level folds (`GroupKFold(5)` with each row its own group).",
            },
        ),
        (
            "3. The cross-fitting K=5 mandate with cluster-respecting folds\n"
            "   (`GroupKFold` with school IDs) is present.",
            1,
            {
                "declared": "3. The cross-fitting K=5 mandate with cluster-respecting folds\n"
                "   (`GroupKFold` on `{cluster_id}`) is present.",
                "none": "3. The cross-fitting K=5 mandate (row-level folds, since no cluster\n"
                "   column is declared) is present.",
            },
        ),
        (
            "`LogisticRegression()` which underfits attendances on n=20K HSLS.",
            1,
            {
                "any": "`LogisticRegression()` which can underfit on larger survey datasets.",
            },
        ),
    ),
    "skill:causal-inverse-probability-weighting": (
        (
            "**Adjustment-set resolution:** apply D1's `resolve_encoded_columns` rule when constructing\n"
            "the design matrix for the propensity model. Do not look up original categorical names in\n"
            "`df.columns` directly — categorical adjustment variables (X1RACE, X1PAREDU, X1SEX, etc.)\n"
            "have been one-hot encoded by DataEngineer into `<varname>_<level>` columns. See\n"
            "`skills/dataset/hsls09-causal-conventions/SKILL.md` § Encoded-column lookup.",
            1,
            {
                "any": "**Adjustment-set resolution:** categorical and binary adjustment variables have been one-hot encoded\n"
                "by DataEngineer into `<varname>_<level>` columns. When constructing the design matrix for\n"
                "the propensity model, resolve each adjustment-set variable to the column of its own name\n"
                "if `df.columns` holds one, else to every column whose name begins with `<varname>_`, and\n"
                "stop with an error naming the variable when there is neither. Do not look up an original\n"
                "categorical name in `df.columns` directly."
            },
        ),
        (
            "with `weights=SW` and `cov_type='cluster'` on the\nschool pseudo-IDs from D1.",
            1,
            {
                "declared": "with `weights=SW` and `cov_type='cluster'` on the\ncluster column `{cluster_id}`.",
                "none": "with `weights=SW` and `cov_type='HC1'` (the dataset declares no\ncluster column).",
            },
        ),
        (
            "4. The cluster-robust SE rule references D1's pseudo-school-IDs.",
            1,
            {
                "declared": "4. The cluster-robust SE rule names the cluster column `{cluster_id}`.",
                "none": "4. The SE rule is HC1, since the dataset declares no cluster column.",
            },
        ),
        (
            "per G3's positivity rule; cluster-robust SEs come from a weighted\n"
            "regression on treatment with school-level clustering.",
            1,
            {
                "declared": "per G3's positivity rule; cluster-robust SEs come from a weighted\n"
                "regression on treatment clustered on `{cluster_id}`.",
                "none": "per G3's positivity rule; heteroskedasticity-robust SEs (`HC1` /\n"
                "`robust_wls`) come from a weighted regression on treatment (this dataset\n"
                "declares no cluster column, so say that clustering is not accounted for).",
            },
        ),
        (
            '  "se_method": "cluster_robust",',
            1,
            {
                "declared": '  "se_method": "cluster_robust_wls",',
                "none": '  "se_method": "robust_wls",',
            },
        ),
        (
            "**Primary library:** `statsmodels.regression.linear_model.WLS` or\n"
            "`statsmodels.GLM` with `freq_weights=stabilized_weights` and\n"
            "`cov_type='cluster'`. Mature, supports clustering.",
            1,
            {
                "declared": "**Primary library:** `statsmodels.regression.linear_model.WLS` or\n"
                "`statsmodels.GLM` with `freq_weights=stabilized_weights` and\n"
                "`cov_type='cluster'` on `{cluster_id}`. Mature, supports clustering.",
                "none": "**Primary library:** `statsmodels.regression.linear_model.WLS` or\n"
                "`statsmodels.GLM` with `freq_weights=stabilized_weights` and\n"
                "`cov_type='HC1'` (this dataset declares no cluster column).",
            },
        ),
        (
            "    cluster_col: str,",
            1,
            {
                "declared": '    cluster_col: str = "_school_id",  # carries {cluster_id} via analysis_frame.csv',
                "none": "    cluster_col: str | None = None,  # None: dataset declares no cluster column",
            },
        ),
        (
            "- `statsmodels` GLM does not always honor `cov_type='cluster'`\n"
            "  correctly with non-identity links; for binary outcomes, use a\n"
            "  linear probability model (`OLS` / `WLS` with binary Y) plus\n"
            "  clustered SE \u2014 then the ATE is the risk difference. Safer than\n"
            "  fighting GLM's link-function plumbing.",
            1,
            {
                "declared": "- `statsmodels` GLM does not always honor `cov_type='cluster'`\n"
                "  correctly with non-identity links; for binary outcomes, use a\n"
                "  linear probability model (`OLS` / `WLS` with binary Y) plus\n"
                "  clustered SE on `{cluster_id}` \u2014 then the ATE is the risk difference.\n"
                "  Safer than fighting GLM's link-function plumbing.",
                "none": "- For binary outcomes, use a linear probability model (`OLS` / `WLS` with\n"
                "  binary Y) plus `HC1` robust SE (`robust_wls`) \u2014 then the ATE is the risk\n"
                "  difference. Safer than fighting GLM's link-function plumbing.",
            },
        ),
    ),
    "skill:causal-propensity-score-matching": (
        (
            "**Adjustment-set resolution:** apply D1's `resolve_encoded_columns` rule when\n"
            "constructing the design matrix for the propensity model. Do not look up original\n"
            "categorical names in `df.columns` directly — categorical adjustment variables (X1RACE,\n"
            "X1PAREDU, X1SEX, etc.) have been one-hot encoded by DataEngineer into `<varname>_<level>`\n"
            "columns. See `skills/dataset/hsls09-causal-conventions/SKILL.md` § Encoded-column lookup.",
            1,
            {
                "any": "**Adjustment-set resolution:** categorical and binary adjustment variables have been one-hot encoded\n"
                "by DataEngineer into `<varname>_<level>` columns. When constructing the design matrix for\n"
                "the propensity model, resolve each adjustment-set variable to the column of its own name\n"
                "if `df.columns` holds one, else to every column whose name begins with `<varname>_`, and\n"
                "stop with an error naming the variable when there is neither. Do not look up an original\n"
                "categorical name in `df.columns` directly."
            },
        ),
        (
            "Cluster-aware bootstrap SEs aggregate matched pairs at the school\n"
            "level. Matching mechanics are explicitly locked below \u2014 the custom\n"
            "implementation is < 100 LOC and gives full control over caliper,\n"
            "replacement, and matched-pair tracking (needed for the cluster\n"
            "bootstrap).",
            1,
            {
                "declared": "Cluster-aware bootstrap SEs aggregate matched pairs by the dataset's\n"
                "cluster column `{cluster_id}`. Matching mechanics are explicitly locked\n"
                "below \u2014 the custom implementation is < 100 LOC and gives full control\n"
                "over caliper, replacement, and matched-pair tracking (needed for the\n"
                "cluster bootstrap).",
                "none": "This dataset declares no cluster column, so bootstrap SEs resample matched\n"
                "pairs as units (say that clustering is not accounted for). Matching\n"
                "mechanics are explicitly locked below \u2014 the custom implementation is\n"
                "< 100 LOC and gives full control over caliper, replacement, and\n"
                "matched-pair tracking (needed for the pair-level bootstrap).",
            },
        ),
        (
            "- **Default:** cluster-bootstrap on matched pairs (resample matched\n"
            "  pairs as units, with school-level clustering). Per **INF-02**, do\n"
            "  **NOT** bootstrap student rows independently \u2014 that destroys the\n"
            "  matched-pair structure.",
            1,
            {
                "declared": "- **Default:** cluster-bootstrap on matched pairs (resample matched\n"
                "  pairs grouped by `{cluster_id}`). Per **INF-02**, do **NOT** bootstrap\n"
                "  student rows independently \u2014 that destroys the matched-pair structure.",
                "none": "- **Default:** pair-level bootstrap on matched pairs (resample matched\n"
                "  pairs as units; this dataset declares no cluster column, so say that\n"
                "  clustering is not accounted for). Per **INF-02**, do **NOT** bootstrap\n"
                "  student rows independently \u2014 that destroys the matched-pair structure.",
            },
        ),
        (
            '  "se_method": "cluster_bootstrap_matched_pairs",',
            1,
            {
                "none": '  "se_method": "bootstrap_matched_pairs",',
            },
        ),
        (
            "    pair_cluster_ids: list[int],  # each pair's school cluster",
            1,
            {
                "declared": "    pair_cluster_ids: list[int],  # each pair's cluster from {cluster_id}",
                "none": "    pair_cluster_ids: list[int] | None,  # None when no cluster column is declared (resample pairs)",
            },
        ),
        (
            "- `pair_cluster_ids` for the cluster bootstrap should resolve via\n"
            "  the treated unit's school (matched controls inherit the treated\n"
            "  unit's cluster for resampling purposes \u2014 this matches the design\n"
            "  of the cluster bootstrap on pairs).",
            1,
            {
                "declared": "- `pair_cluster_ids` for the cluster bootstrap should resolve via\n"
                "  the treated unit's `{cluster_id}` (matched controls inherit the treated\n"
                "  unit's cluster for resampling purposes \u2014 this matches the design\n"
                "  of the cluster bootstrap on pairs).",
                "none": "- With no declared cluster column, resample matched pairs as units\n"
                "  (`bootstrap_matched_pairs`) rather than individual rows.",
            },
        ),
        (
            "3. The cluster-bootstrap-on-pairs SE rule is present (and the\n"
            '   "do NOT bootstrap student rows independently" warning).',
            1,
            {
                "declared": "3. The cluster-bootstrap-on-pairs SE rule on `{cluster_id}` is present\n"
                '   (and the "do NOT bootstrap student rows independently" warning).',
                "none": "3. The pair-level bootstrap SE rule is present (and the\n"
                '   "do NOT bootstrap student rows independently" warning).',
            },
        ),
        (
            '  marginal at HSLS scale (n ≈ 20K) and not worth the extra',
            1,
            {
                'any': '  marginal on large survey samples and not worth the extra',
            },
        ),
    ),
    "skill:causal-regression-adjustment": (
        (
            "**Adjustment-set resolution:** apply D1's `resolve_encoded_columns` rule when constructing\n"
            "the design matrix for the outcome model. Do not look up original categorical names in\n"
            "`df.columns` directly — categorical adjustment variables (X1RACE, X1PAREDU, X1SEX, etc.)\n"
            "have been one-hot encoded by DataEngineer into `<varname>_<level>` columns. See\n"
            "`skills/dataset/hsls09-causal-conventions/SKILL.md` § Encoded-column lookup.",
            1,
            {
                "any": "**Adjustment-set resolution:** categorical and binary adjustment variables have been one-hot encoded\n"
                "by DataEngineer into `<varname>_<level>` columns. When constructing the design matrix for\n"
                "the outcome model, resolve each adjustment-set variable to the column of its own name if\n"
                "`df.columns` holds one, else to every column whose name begins with `<varname>_`, and\n"
                "stop with an error naming the variable when there is neither. Do not look up an original\n"
                "categorical name in `df.columns` directly."
            },
        ),
        (
            "**Cluster-robust at school level** using the pseudo-school-IDs from\n"
            "D1 (`hsls09-causal-conventions`). `statsmodels` `cov_type='cluster'`\n"
            "with `groups=pseudo_school_id`.",
            1,
            {
                "declared": "**Cluster-robust at the dataset's cluster level** using the cluster column\n"
                "`{cluster_id}`: `statsmodels` `cov_type='cluster'` with `groups` from that column.",
                "none": "**Heteroskedasticity-robust** (`statsmodels` `cov_type='HC3'`): the dataset\n"
                "declares no cluster column, so say that clustering is not accounted for.",
            },
        ),
        (
            "3. The cluster-robust SE rule references D1's pseudo-school-IDs.",
            1,
            {
                "declared": "3. The cluster-robust SE rule names the cluster column `{cluster_id}`.",
                "none": "3. The SE rule is HC3, since the dataset declares no cluster column.",
            },
        ),
        (
            "- ATE (95% CI, cluster-robust)",
            1,
            {
                "declared": "- ATE (95% CI, cluster-robust on `{cluster_id}`)",
                "none": "- ATE (95% CI, heteroskedasticity-robust HC3)",
            },
        ),
        (
            '    "cluster_se_method": "cluster_robust",',
            1,
            {
                "none": '    "cluster_se_method": "hc3",',
            },
        ),
        (
            "**Primary library:** `statsmodels` (`OLS` / `GLM` with\n"
            "`cov_type='cluster'`). Clean, mature, supports clustering and\n"
            "weights. No causal-specific library needed for M1.",
            1,
            {
                "declared": "**Primary library:** `statsmodels` (`OLS` / `GLM` with\n"
                "`cov_type='cluster'` on `{cluster_id}`). Clean, mature, supports\n"
                "clustering and weights. No causal-specific library needed for M1.",
                "none": "**Primary library:** `statsmodels` (`OLS` / `GLM` with\n"
                "`cov_type='HC3'`; this dataset declares no cluster column). Clean,\n"
                "mature. No causal-specific library needed for M1.",
            },
        ),
        (
            'contract violation, and x4college showed why: a hand-rolled',
            1,
            {
                'any': 'contract violation, because a hand-rolled',
            },
        ),
    ),
    "skill:causal-forest-cate": (
        (
            "- **Cross-fitting K=5**, with folds respecting school clusters via\n"
            "  `GroupKFold(5)` and `groups=pseudo_school_id` from D1.",
            1,
            {
                "declared": "- **Cross-fitting K=5**, with folds respecting the dataset's clusters via\n"
                "  `GroupKFold(5)` and `groups` from the cluster column `{cluster_id}`.",
                "none": "- **Cross-fitting K=5** with econml's own split (`cv=5`, `random_state=42`): the\n"
                "  dataset declares no cluster column.",
            },
        ),
        (
            "    group_col=<school id column if present, else None>,",
            1,
            {
                "declared": '    group_col="_school_id",  # carries {cluster_id} via analysis_frame.csv',
                "none": "    group_col=None,",
            },
        ),
        (
            "- Cross-fitting folds must respect school clusters (use\n"
            "  `cv=GroupKFold(5)` with school IDs); `KFold` will leak schools\n"
            "  across folds.",
            1,
            {
                "declared": "- Cross-fitting folds must respect the dataset's clusters (use\n"
                "  `cv=GroupKFold(5)` with `{cluster_id}`); `KFold` will leak clusters\n"
                "  across folds.",
                "none": "- This dataset declares no cluster column, so cross-fitting uses\n"
                "  econml's own split (`cv=5`, `random_state=42`).",
            },
        ),
        (
            "5. The cluster-respecting cross-fitting (`GroupKFold(5)` with\n"
            "   school IDs) is named.",
            1,
            {
                "declared": "5. The cluster-respecting cross-fitting (`GroupKFold(5)` on\n"
                "   `{cluster_id}`) is named.",
                "none": "5. The K=5 cross-fitting (`cv=5`, since no cluster column is declared)\n"
                "   is named.",
            },
        ),
        (
            '- **CATE by subgroup**: `(X1SEX, X1RACE, X1SESQ5)` cells, with cell',
            1,
            {
                'any': "- **CATE by subgroup**: cells defined by the spec's subgroup variables, with cell",
            },
        ),
        (
            '- `n_estimators=100` is too few for n=20K HSLS; recommend',
            1,
            {
                'any': '- `n_estimators=100` can be too few on large samples; recommend',
            },
        ),
        (
            '- **Cluster-bootstrap variance for the ATE-on-overlap is\n'
            '  computationally expensive** — 1000 iterations × full forest fit\n'
            '  with `n_estimators=500` is on the order of hours at HSLS scale\n'
            '  (per audit Open Question #9). The default `inference="auto"` does\n'
            '  **not** cluster the variance; if a clustered SE on the\n'
            '  ATE-on-overlap is required, sample-down-and-bootstrap or\n'
            '  sub-sampling strategies should be considered. Document the\n'
            '  `inference="auto"` choice (and the absence of cluster-bootstrap\n'
            '  by default) in §Methods.',
            1,
            {
                'declared': '- **Cluster-bootstrap variance for the ATE-on-overlap is\n'
                '  computationally expensive** — 1000 iterations × full forest fit\n'
                '  with `n_estimators=500` can take hours on large samples. The\n'
                '  default `inference="auto"` does **not** cluster the variance; if\n'
                '  a clustered SE on `{cluster_id}` for the ATE-on-overlap is\n'
                '  required, sample-down-and-bootstrap or sub-sampling strategies\n'
                '  should be considered. Document the `inference="auto"` choice\n'
                '  (and the absence of cluster-bootstrap by default) in §Methods.',
                'none': '- **Bootstrap variance for the ATE-on-overlap is computationally\n'
                '  expensive** — 1000 iterations × full forest fit with\n'
                '  `n_estimators=500` can take hours on large samples. Document the\n'
                '  `inference="auto"` choice in §Methods.',
            },
        ),
    ),
    "skill:causal-data-engineer-contract": (
        (
            "   `research_spec.adjustment_set`, in encoded form per D1's\n"
            "   conventions (one-hot for categorical, raw for continuous; see D1\n"
            "   for HSLS:09 specifics). The Analyst applies `resolve_encoded_columns`\n"
            "   to look these up at analysis time.",
            1,
            {
                "any": "   `research_spec.adjustment_set`, in encoded form: a categorical\n"
                "   or binary variable (by its registry `type`) one-hot encoded into\n"
                "   `<varname>_<level>` columns, a continuous one as its raw value. The\n"
                "   Analyst finds them at analysis time by prefix match on `<varname>_`."
            },
        ),
        (
            "When the dataset declares cluster IDs (e.g., HSLS:09's reconstructed\n"
            "school IDs from `cluster-id-reconstruction-from-fingerprints`), the\n"
            "cluster ID column MUST be present in a sibling file (e.g.,\n"
            "`train_school_ids.csv`) so the Analyst can pass `groups=` to GroupKFold\n"
            "for cross-fitting and can compute cluster-aware standard errors.",
            1,
            {
                "declared": "This dataset declares its clusters in the column `{cluster_id}`. That\n"
                "cluster ID column MUST be present in a sibling file (e.g.,\n"
                "`train_school_ids.csv`) so the Analyst can pass `groups=` to GroupKFold\n"
                "for cross-fitting and can compute cluster-aware standard errors.",
                "none": "This dataset declares no cluster column, so no cluster ID file is written.",
            },
        ),
        (
            "operationalized form if applicable). Encoding categorical adjustment-set\n"
            "variables is per D1.",
            1,
            {
                "any": "operationalized form if applicable). Categorical and binary adjustment-set\n"
                "variables are one-hot encoded into `<varname>_<level>` columns."
            },
        ),
        (
            "`resolve_encoded_columns` (D1) because the column was never written to",
            1,
            {"any": "its encoded-column lookup because the column was never written to"},
        ),
        (
            '`research_spec.treatment.variable` (e.g., `X1MTHEFF`). This is NOT',
            1,
            {
                'any': '`research_spec.treatment.variable`. This is NOT',
            },
        ),
        (
            '**NEVER one-hot-encode the treatment column** (3b.23.7 attempt-2\n'
            '   failure shape: `X1MTHEFF_binary_0` + `X1MTHEFF_binary_1` dummy pair\n'
            '   instead of the single column).',
            1,
            {
                'any': '**NEVER one-hot-encode the treatment column** (do not emit a\n'
                '   `<treatment>_0` + `<treatment>_1` dummy pair instead of the single column).',
            },
        ),
    ),
    "skill:causal-estimand-definition": (
        (
            "| **Super-population** | An idealized infinite population beyond HSLS. **Out of scope for V3.0** "
            "— see `hsls09-causal-conventions`. |",
            1,
            {
                "any": "| **Super-population** | An idealized infinite population beyond the dataset's sampling "
                "frame. **Out of scope for V3.0.** |"
            },
        ),
        (
            "**HSLS-grounded ATT example:** for treatment `T = 1{X1MTHEFF >= median}`\n"
            "and outcome `Y = X4EVRATNDCLG`,\n"
            "\n"
            "> ATT = among students with above-median `X1MTHEFF` (`T = 1`), the expected\n"
            "> difference between their `X4EVRATNDCLG` outcome under above-median\n"
            "> `X1MTHEFF` and what it would have been under below-median `X1MTHEFF`:\n"
            "> `E[Y(1) - Y(0) | T=1]`.",
            1,
            {
                "any": "**ATT example:** for a binary treatment `T` and an outcome `Y`,\n"
                "\n"
                "> ATT = among the treated units, the expected difference between the outcome\n"
                "> under treatment and the outcome they would have had untreated:\n"
                "> `E[Y(1) - Y(0) | T=1]`."
            },
        ),
        (
            "| **HSLS analytic sample** | The rows surviving listwise deletion + analytic-sample filters. "
            "**V3.0 default** — no survey weights applied. |",
            1,
            {
                "any": "| **Analytic sample** | The rows surviving listwise deletion + analytic-sample filters. "
                "**V3.0 default** — no survey weights applied. |"
            },
        ),
        (
            "| **HSLS sampling-frame population** | The U.S. 9th-grade cohort of 2009. Estimating this requires "
            "applying `W4W1W2W3STU` survey weights. **Out of scope for V3.0.** |",
            1,
            {
                "any": "| **Sampling-frame population** | The population the sampling frame of {dataset} describes. "
                "Estimating it would need survey weights; this run applies none. "
                "**Out of scope for V3.0.** |"
            },
        ),
        (
            "- \"**in the HSLS analytic sample**\" — name the target population (or\n"
            "  the equivalent if a different population is targeted)",
            1,
            {
                "any": "- \"**in the analytic sample**\" — name the target population, here the\n"
                "  analytic sample of {dataset} (or the equivalent if a different population\n"
                "  is targeted)"
            },
        ),
        (
            "If V3.x or later wants population-marginal estimands, see audit\n"
            "Open Question #4 (`hsls09-survey-weights-causal-application` skill,\n"
            "deferred).",
            1,
            {
                "any": "If V3.x or later wants population-marginal estimands, they need survey\n"
                "weights, which this run does not apply (deferred)."
            },
        ),
        (
            "\"The effect of `X1MTHEFF`\" is not a sentence — `X1MTHEFF` is a\n"
            "continuous attitudinal scale (range −2.92 to 1.62); the contrast must\n"
            "spell out what 0/1 (or low/high, or +1 SD) means before a number can\n"
            "be produced.",
            1,
            {
                "any": "\"The effect of the treatment variable\" is not a sentence when that\n"
                "variable is a continuous scale; the contrast must spell out what 0/1 (or\n"
                "low/high, or +1 SD) means before a number can be produced."
            },
        ),
    ),
    "skill:causal-itr-policy-learning": (
        (
            "1. **Cross-fitted nuisance models** (K = 5, `GroupKFold` on the\n"
            "   school cluster IDs per D1; `random_state=42` everywhere):",
            1,
            {
                "declared": "1. **Cross-fitted nuisance models** (K = 5, `GroupKFold` on the\n"
                "   cluster column `{cluster_id}`; `random_state=42` everywhere):",
                "none": "1. **Cross-fitted nuisance models** (K = 5, `KFold` with shuffling, since\n"
                "   the dataset declares no cluster column; `random_state=42` everywhere):",
            },
        ),
        (
            "- Rule features = `rule_covariates` (resolved via D1's\n"
            "  `resolve_encoded_columns`) and NOTHING else.",
            1,
            {
                "any": "- Rule features = `rule_covariates` (each resolved to its encoded\n"
                "  columns by prefix match on `<varname>_`) and NOTHING else."
            },
        ),
        (
            "gamma = analysis_helpers.itr_dr_pseudo_outcomes(df, T, Y, adjustment_cols, groups=school_ids)",
            1,
            {
                "declared": 'gamma = analysis_helpers.itr_dr_pseudo_outcomes(df, T, Y, adjustment_cols, groups=df["_school_id"])  # carries {cluster_id} via analysis_frame.csv',
                "none": "gamma = analysis_helpers.itr_dr_pseudo_outcomes(df, T, Y, adjustment_cols, groups=None)",
            },
        ),
        (
            '`policy_rule_text` as a human-readable conjunction per leaf (e.g.\n'
            '   "treat if X1SES < -0.12 and X1TXMTSCOR < 51.3"). Depth > 3 is a',
            1,
            {
                'any': '`policy_rule_text` as a human-readable conjunction per leaf (e.g.\n'
                '   "treat if predictor_a < -0.12 and predictor_b < 51.3"). Depth > 3 is a',
            },
        ),
        (
            'A causal-ITR spec whose treatment is a median split of a measured\n'
            'psychological construct (e.g. `X1MTHEFF` math self-efficacy) is not',
            1,
            {
                'any': 'A causal-ITR spec whose treatment is a median split of a measured\n'
                'psychological construct (e.g. a self-efficacy scale) is not',
            },
        ),
        (
            '  target_population: "HSLS:09 Wave-4 respondents, overlap population"',
            1,
            {
                'any': '  target_population: "analytic sample respondents, overlap population"',
            },
        ),
        (
            'or be reframed as a PREDICTION / associational heterogeneity question (which\n'
            'subgroup has higher college attendance), with no policy-value language.',
            1,
            {
                'any': 'or be reframed as a PREDICTION / associational heterogeneity question (which\n'
                'subgroup has a higher outcome rate), with no policy-value language.',
            },
        ),
        (
            'gamma = analysis_helpers.itr_dr_pseudo_outcomes(\n'
            '    df, "X1MTHEFF_binary", "X4EVRATNDCLG", adj_cols, groups=school_ids)\n'
            '# or: analysis_helpers.itr_dr_pseudo_outcomes(df, T, Y, adj_cols, groups=school_ids)',
            1,
            {
                'declared': 'gamma = analysis_helpers.itr_dr_pseudo_outcomes(\n'
                '    df, "treatment_col", "outcome_col", adj_cols, groups=df["_school_id"])  # carries {cluster_id} via analysis_frame.csv\n'
                '# or: analysis_helpers.itr_dr_pseudo_outcomes(df, T, Y, adj_cols, groups=df["_school_id"])',
                'none': 'gamma = analysis_helpers.itr_dr_pseudo_outcomes(\n'
                '    df, "treatment_col", "outcome_col", adj_cols, groups=None)\n'
                '# or: analysis_helpers.itr_dr_pseudo_outcomes(df, T, Y, adj_cols, groups=None)',
            },
        ),
    ),
    "skill:causal-itr-policy-value-evaluation": (
        (
            "Cluster bootstrap (school as the resampling unit, per D1), 1000",
            1,
            {
                "declared": "Cluster bootstrap (the cluster column `{cluster_id}` as the resampling unit), 1000",
                "none": "Bootstrap (the student as the resampling unit, since the dataset declares no\n"
                "cluster column), 1000",
            },
        ),
        (
            "(via the D1 label snapshot): report per-level",
            1,
            {"any": "(by the levels the data hold): report per-level"},
        ),
        (
            "Call `analysis_helpers.itr_crossfit_policy_value(df, T, Y,\n"
            "adjustment_cols, rule_covariate_cols, groups=school_ids)` - it\n"
            "computes value, baselines, gain, and the cluster-bootstrap CI on the",
            1,
            {
                "declared": 'Call `analysis_helpers.itr_crossfit_policy_value(df, T, Y,\n'
                'adjustment_cols, rule_covariate_cols, groups=df["_school_id"])` (where\n'
                "`_school_id` in `analysis_frame.csv` carries `{cluster_id}`) - it\n"
                "computes value, baselines, gain, and the cluster-bootstrap CI on the",
                "none": "Call `analysis_helpers.itr_crossfit_policy_value(df, T, Y,\n"
                "adjustment_cols, rule_covariate_cols, groups=None)` - it\n"
                "computes value, baselines, gain, and the row-level bootstrap CI on the",
            },
        ),
        (
            "`gain_ci_lower/upper`, `se_method: cluster_bootstrap`, `n_folds`,",
            1,
            {
                "declared": "`gain_ci_lower/upper`, `se_method: cluster_bootstrap` (over `{cluster_id}`), `n_folds`,",
                "none": "`gain_ci_lower/upper`, `se_method: bootstrap` (row-level; dataset declares no cluster column), `n_folds`,",
            },
        ),
    ),
    "skill:bootstrap-confidence-intervals": (
        (
            "Compose this skill with `clustered-bootstrap-ci-and-icc` and report\n"
            "**both** standard and clustered CIs for the best model so reviewers can\n"
            "see the difference.",
            1,
            {
                "declared": "Resample whole clusters (the cluster column `{cluster_id}`) as well, and report\n"
                "**both** standard and clustered CIs for the best model so reviewers can\n"
                "see the difference.",
                "none": "This dataset declares no cluster column, so report the row-level CIs and\n"
                "say that clustering is not accounted for.",
            },
        ),
    ),
    "skill:prediction-research-question-design": (
        (
            "before the outcome's wave. See `hsls09-temporal-ordering`.",
            1,
            {"any": "before the outcome's wave, by the registry's `temporal_order`."},
        ),
        (
            "8. **Tier-3 exclusions**: never include weights, flags, IDs. See\n"
            "   `hsls09-tier3-exclusions`.",
            1,
            {"any": "8. **Tier-3 exclusions**: never include weights, flags or IDs."},
        ),
        (
            "**General rule:** if two variables have the same root prefix\n"
            "(everything before a trailing `_U`, `Q5`, `Q4`, `Q3`, `R`, `_STD`,\n"
            "`SCOR` modifier), include only one. Prefer the continuous form unless\n"
            "the research question specifically requires the binned form.\n"
            "\n"
            "**Validation checklist before emitting `research_spec.json`:**\n"
            "\n"
            '1. Build the set of "root prefixes" by stripping the suffixes above\n'
            "   from each variable name in `predictor_set`.\n"
            "2. Check that every root prefix appears at most once.\n"
            "3. If any pair shares a root prefix per the rule above, drop one and\n"
            "   document the choice in that predictor's `rationale` (e.g.,\n"
            '   "X1SESQ5 dropped in favor of continuous X1SES \u2014 see no-redundant-composites rule").',
            1,
            {
                "any": "**General rule:** if two variables measure the same construct in\n"
                "different forms (for example, a continuous score and its rescaled,\n"
                "standardized, or binned counterpart), include only one. Prefer the\n"
                "continuous form unless the research question specifically requires\n"
                "the binned form.\n"
                "\n"
                "**Validation checklist before emitting `research_spec.json`:**\n"
                "\n"
                "1. Scan `predictor_set` against the registry descriptions for pairs\n"
                "   that represent the same underlying construct (raw vs. standardized,\n"
                "   continuous vs. binned/quartile/quintile).\n"
                "2. Check that each construct appears in only one form.\n"
                "3. If any redundant pair appears, drop one and document the choice\n"
                "   in the kept predictor's `rationale`."
            },
        ),
        (
            "2. **Sample size**: estimated `analytic_n \u2265 10,000` after listwise\n"
            "   deletion based on registry `pct_missing` values. (Relaxed for\n"
            "   structural-MNAR outcomes \u2014 see `hsls09-structural-mnar-outcomes`.)",
            1,
            {
                "any": "2. **Sample size**: this run's subset holds {sample_n} students; the\n"
                "   10,000-student floor does not apply. The dataset-neutral floor of\n"
                "   `analytic_n \u2265 1,000` after listwise deletion (estimated from\n"
                "   registry `pct_missing` values) and the 10-per-predictor rule stay."
            },
        ),
        (
            '- "Can ML models predict college attendance from 9th-grade factors?"\n'
            '- "Can we predict dropout using HSLS:09 data?"',
            1,
            {
                'any': '- "Can ML models predict the outcome from baseline factors?"\n'
                '- "Can we predict the outcome using this dataset?"',
            },
        ),
        (
            '- "Do non-cognitive factors (math identity, school belonging) predict\n'
            '  college attendance BEYOND what academic achievement and SES explain?"\n'
            '  *(gap: prior work controls for achievement/SES but omits identity\n'
            '  constructs)*\n'
            '- "Is the relative importance of academic vs. motivational predictors\n'
            '  for STEM enrollment stable between 9th and 11th grade, or does it\n'
            '  shift?" *(gap: longitudinal shift in predictor importance is\n'
            '  unstudied)*\n'
            '- "Do models trained on the full HSLS:09 sample show differential\n'
            '  predictive validity for first-generation college students vs.\n'
            '  continuing-generation students?" *(gap: fairness evaluation\n'
            '  specifically for first-generation status)*',
            1,
            {
                'any': '- "Do non-cognitive factors (attitudes, belonging) predict the outcome\n'
                '  BEYOND what prior achievement and background explain?"\n'
                '  *(gap: prior work controls for achievement/background but omits\n'
                '  attitudinal constructs)*\n'
                '- "Is the relative importance of academic vs. motivational predictors\n'
                '  for the outcome stable across earlier and later waves, or does it\n'
                '  shift?" *(gap: cross-wave shift in predictor importance is\n'
                '  unstudied)*\n'
                '- "Do models trained on the full analytic sample show differential\n'
                '  predictive validity across documented demographic subgroups?"\n'
                '  *(gap: subgroup fairness evaluation is unstudied)*',
            },
        ),
        (
            'The `expected_contribution` field must state the gap explicitly. "This\n'
            'study adds to the literature by applying ML to HSLS:09" is **NOT** an\n'
            'acceptable contribution statement.',
            1,
            {
                'any': 'The `expected_contribution` field must state the gap explicitly. "This\n'
                'study adds to the literature by applying ML to this dataset" is **NOT** an\n'
                'acceptable contribution statement.',
            },
        ),
        (
            'are what differentiate longitudinal-survey datasets like HSLS:09 from\n'
            'administrative records — use them.',
            1,
            {
                'any': 'are what differentiate rich survey datasets from\n'
                'administrative records — use them.',
            },
        ),
        (
            '**Disallowed pairings (HSLS:09 specific examples):**\n'
            '\n'
            '- `X1SES` + `X1SES_U` — same construct, different scaling\n'
            '- `X1SES` + `X1SESQ5` — continuous + its quintile binning\n'
            '- `X1TXMTSC` + `X1TXMTSCOR` — raw vs IRT-scaled math score\n'
            '- Any continuous variable + its `*Q5`, `*Q4`, or `*Q3` quintile /\n'
            '  quartile / tertile counterpart\n'
            '- Any standardized score + its raw counterpart with the same root name',
            1,
            {
                'any': '**Disallowed pairings (examples):**\n'
                '\n'
                '- A continuous composite + its rescaled or standardized counterpart\n'
                '- A continuous score + its binned (quintile, quartile, or tertile) counterpart\n'
                '- A raw score + its IRT-scaled or transformed counterpart for the same construct',
            },
        ),
        (
            '6. **No redundant composites**: do not include both `X1SES` and\n'
            '   `X1SES_U` (one is a rescaling of the other).',
            1,
            {
                'any': '6. **No redundant composites**: do not include two rescaled, standardized,\n'
                '   or binned forms of the same underlying construct.',
            },
        ),
    ),
    "skill:prediction-critic-checklist": (
        (
            "Same-wave or future-wave → critical. See `hsls09-temporal-ordering`. |",
            1,
            {"any": "Same-wave or future-wave → critical. |"},
        ),
        (
            "- Temporal ordering → `hsls09-temporal-ordering`",
            1,
            {"any": "- Temporal ordering \u2192 the registry's `temporal_order`"},
        ),
        (
            "| `pf_06` | Feasibility: `analytic_n \u2265 10,000` | critical | From `data_report.analytic_n`. < 10,000 \u2192 critical (unless structural-MNAR exception applies \u2014 see `hsls09-structural-mnar-outcomes`, where the floor is 1,000). |",
            1,
            {
                "any": "| `pf_06` | Feasibility: `analytic_n \u2265 1,000` | critical | This run's subset holds {sample_n} students; the 10,000-student floor does not apply. From `data_report.analytic_n`: < 1,000 \u2192 critical (the dataset-neutral floor of 1,000 and the 10-per-predictor rule stay). |"
            },
        ),
        (
            "| `dp_06` | Train/test split stratified for classification | major | Binary/categorical outcomes: split is stratified (via `StratifiedGroupKFold` in the pilot). Documentation in `data_report.split_info` should confirm. |",
            1,
            {
                "declared": "| `dp_06` | Train/test split stratified for classification | major | Binary/categorical outcomes: split is stratified and group-aware on `{cluster_id}` (via `StratifiedGroupKFold`). Documentation in `data_report.split_info` should confirm. |",
                "none": "| `dp_06` | Train/test split stratified for classification | major | Binary/categorical outcomes: split is stratified (via `train_test_split(..., stratify=y)`; this dataset declares no cluster column). Documentation in `data_report.split_info` should confirm. |",
            },
        ),
        (
            "| `dp_07` | Multilevel limitation acknowledged in `data_report.warnings` | major | Semantic match for the multilevel-limitation string; absent \u2192 major. See `school-aware-train-test-split` for the canonical text. |",
            1,
            {
                "declared": '| `dp_07` | Multilevel limitation acknowledged in `data_report.warnings` | major | Semantic match for the multilevel-limitation string ("Any nesting of the units ... is not modeled. This is a limitation.", noting models omit random effects on `{cluster_id}`); absent \u2192 major. |',
                "none": '| `dp_07` | Multilevel limitation acknowledged in `data_report.warnings` | major | Semantic match for the multilevel-limitation string ("Any nesting of the units ... is not modeled. This is a limitation.", noting no cluster column is declared); absent \u2192 major. |',
            },
        ),
        (
            "| `dp_08` | Train/test split is school-aware (group-disjoint) | critical | No school may appear in both train and test. Verify `data_report.split_info.group_overlap == 0`. Missing `split_info` or `group_overlap > 0` \u2192 critical (school-level leakage). See `school-aware-train-test-split`. |",
            1,
            {
                "declared": "| `dp_08` | Train/test split is group-aware on `{cluster_id}` (group-disjoint) | critical | No cluster in `{cluster_id}` may appear in both train and test. Verify `data_report.split_info.group_overlap == 0`. Missing `split_info` or `group_overlap > 0` \u2192 critical (cluster-level leakage). |",
                "none": "| `dp_08` | Train/test split recorded (no declared cluster column) | critical | This dataset declares no cluster column; verify a plain train/test split (`split_info.group_aware == false`) with no fabricated cluster ID files. |",
            },
        ),
    ),
    "skill:prediction-quality-gate": (
        (
            "interpreted with caution. The `paper-writing-style-rules` and\n"
            "`hsls09-multilevel-limitations-paragraph` skills describe how this\n"
            "fits into the limitations narrative.",
            1,
            {
                "any": "interpreted with caution. The `paper-writing-style-rules` skill\n"
                "describes how this fits into the limitations narrative."
            },
        ),
    ),
    "skill:missingness-tiered-protocol": (
        (
            "\n\nDataset-layer extension (structural MNAR exception for postsecondary\n"
            "outcomes) lives in the HSLS dataset skill `hsls09-structural-mnar-outcomes`\n"
            "to keep this skill task- and dataset-agnostic.",
            1,
            {"any": ""},
        ),
        (
            'the manuscript repeated it — so five papers named a multivariate imputer\n'
            'and performed mean-fill, on variables missing 28–36% (`X1PAREDEXPCT`\n'
            '36.1%, `X1PAREDU` 28.6%).',
            1,
            {
                'any': 'the manuscript repeated it — naming a multivariate imputer while\n'
                'actually performing mean-fill on variables with 28–36% missingness.',
            },
        ),
        (
            '"X1TXMTSC":',
            1,
            {
                'any': '"predictor_a":',
            },
        ),
        (
            '"X1SCHOOLBEL":',
            1,
            {
                'any': '"predictor_b":',
            },
        ),
        (
            '"warnings": ["High missingness: X1PAREDU has 27.3% ..."]',
            1,
            {
                'any': '"warnings": ["High missingness: predictor_c has 27.3% ..."]',
            },
        ),
        (
            'Datasets with documented structural\n'
            '   missingness in the outcome (e.g., postsecondary outcomes only defined\n'
            '   for college attendees) override this floor — see the dataset-layer\n'
            '   skill for that extension.',
            1,
            {
                'any': 'Datasets with documented structural\n'
                '   missingness in the outcome may override this floor when the registry\n'
                '   documents that structural missingness.',
            },
        ),
    ),
    "skill:formulaic-construction-ban": (
        (
            "  boilerplate and must be rewritten (the HSLS limitation skills give\n"
            "  the study-specific content).",
            1,
            {"any": "  boilerplate and must be rewritten."},
        ),
    ),
    "template:conference": (
        (
            "This study was conducted using the High School Longitudinal Study of 2009 (HSLS:09)\n"
            "public-use data file, made available by the National Center for Education Statistics (NCES),\n"
            "U.S. Department of Education. ",
            1,
            {"any": ""},
        ),
    ),
    "prompt:writer_causal_soo.yaml": (
        (
            "   - HSLS:09 sample, treatment + outcome operationalization, adjustment set,\n"
            "     school-cluster reconstruction (per D1).",
            1,
            {
                "declared": "   - The sample of {dataset}, treatment + outcome operationalization, adjustment set,\n"
                "     and the clusters given by the dataset's column `{cluster_id}`.",
                "none": "   - The sample of {dataset}, treatment + outcome operationalization, adjustment set;\n"
                "     the dataset declares no cluster column.",
            },
        ),
        (
            "   - Standard-error strategy: cluster-robust at school (per D1) for\n"
            "     parametric methods; cluster-aware bootstrap for matched designs.",
            1,
            {
                "declared": "   - Standard-error strategy: cluster-robust on the cluster column `{cluster_id}` for\n"
                "     parametric methods; cluster-aware bootstrap for matched designs.",
                "none": "   - Standard-error strategy: heteroskedasticity-robust for parametric methods (the\n"
                "     type each method's record names) and the ordinary bootstrap for matched designs;\n"
                "     say that clustering is not accounted for, since the dataset declares no cluster column.",
            },
        ),
        (
            "     (per G2 INT-01) + 95% CI cluster-robust.",
            1,
            {
                "declared": "     (per G2 INT-01) + 95% CI cluster-robust on `{cluster_id}`.",
                "none": "     (per G2 INT-01) + 95% CI as each method's record gives it (not cluster-robust;\n"
                "     the dataset declares no cluster column).",
            },
        ),
        (
            "     MAR/MNAR for outcome attrition; multilevel structure not modeled at\n"
            "     the design level — clustered SE only; etc.).",
            1,
            {
                "declared": "     MAR/MNAR for outcome attrition; multilevel structure not modeled at\n"
                "     the design level — standard errors clustered on `{cluster_id}` only; etc.).",
                "none": "     MAR/MNAR for outcome attrition; no cluster column, so any clustering\n"
                "     of the units is not reflected in the standard errors; etc.).",
            },
        ),
    ),
    "prompt:writer_causal_itr.yaml": (
        (
            "   - HSLS:09 sample, treatment + outcome operationalization, adjustment set,\n"
            "     school-cluster reconstruction (per D1).",
            1,
            {
                "declared": "   - The sample of {dataset}, treatment + outcome operationalization, adjustment set,\n"
                "     and the clusters given by the dataset's column `{cluster_id}`.",
                "none": "   - The sample of {dataset}, treatment + outcome operationalization, adjustment set;\n"
                "     the dataset declares no cluster column.",
            },
        ),
        (
            "   - Standard-error strategy: cluster-robust at school (per D1) for\n"
            "     parametric methods; cluster-aware bootstrap for matched designs.",
            1,
            {
                "declared": "   - Standard-error strategy: cluster-robust on the cluster column `{cluster_id}` for\n"
                "     parametric methods; cluster-aware bootstrap for matched designs.",
                "none": "   - Standard-error strategy: heteroskedasticity-robust for parametric methods (the\n"
                "     type each method's record names) and the ordinary bootstrap for matched designs;\n"
                "     say that clustering is not accounted for, since the dataset declares no cluster column.",
            },
        ),
        (
            "     (per G2 INT-01) + 95% CI cluster-robust.",
            1,
            {
                "declared": "     (per G2 INT-01) + 95% CI cluster-robust on `{cluster_id}`.",
                "none": "     (per G2 INT-01) + 95% CI as each method's record gives it (not cluster-robust;\n"
                "     the dataset declares no cluster column).",
            },
        ),
        (
            "     MAR/MNAR for outcome attrition; multilevel structure not modeled at\n"
            "     the design level — clustered SE only; etc.).",
            1,
            {
                "declared": "     MAR/MNAR for outcome attrition; multilevel structure not modeled at\n"
                "     the design level — standard errors clustered on `{cluster_id}` only; etc.).",
                "none": "     MAR/MNAR for outcome attrition; no cluster column, so any clustering\n"
                "     of the units is not reflected in the standard errors; etc.).",
            },
        ),
    ),
    "prompt:writer_psychometrics.yaml": (
        (
            "   per-item missingness AND its source (e.g. legitimate skips = not\n"
            "   enrolled in the subject; say what population the results describe).",
            1,
            {
                "any": "   per-item missingness AND its source as data_report.json records it (where\n"
                "   it records none, say so and never infer one; say what population the\n"
                "   results describe; distinguish data_report.analytic_n for the single-group\n"
                "   models from P6_invariance.<group>.n_analyzed when\n"
                "   n_dropped_missing_group > 0, never stating that analytic_n requires a\n"
                "   non-missing grouping variable when missing-group rows remain in\n"
                "   analytic_n), and survey weights and clustering exactly as\n"
                "   data_report.json survey_design records them (cluster_in_extract,\n"
                "   cluster_in_analytic_file, cluster_modeled, weight_modeled, note),\n"
                "   stated identically in Method and Limitations without raw variable or\n"
                "   item-bank codes; when survey_design.weight_in_extract is false, say the\n"
                "   sampling weight is documented in the survey codebook and absent from\n"
                "   the data extract, never that the extract carries or documents it."
            },
        ),
        (
            "7. Limitations — missingness mechanism (legit skips → enrolled-in-\n"
            "   subject population), 4-point ordinal items in ML-family CFA\n"
            "   (robust estimator noted), single-wave design, public-use sample.",
            1,
            {
                "any": "7. Limitations — the missingness mechanism (as data_report.json records it;\n"
                "   where it records none, say that the data do not show it) and the population\n"
                "   the results describe, each block's exact estimator and missing-data\n"
                "   handling recorded in results.json (ordinal WLSMV pairwise polychoric vs\n"
                "   each numeric sensitivity block's own estimator field — MLR on\n"
                "   P3_cfa_numeric_sensitivity vs ML on P6_invariance_numeric_sensitivity),\n"
                "   unweighted or unclustered estimation as data_report.json survey_design\n"
                "   records it (cluster_in_extract, cluster_in_analytic_file,\n"
                "   cluster_modeled, weight_modeled, note — consistent with Method), and\n"
                "   the design and sample of {dataset}."
            },
        ),
        (
            "5. Results — item analysis table; reliability (alpha AND omega); CFA\n"
            "   fit + loadings table; GRM parameters + test information; DIF table\n"
            "   per grouping variable; the invariance ladder table with deltas and\n"
            "   the level reached.",
            1,
            {
                "any": "5. Results — item analysis table (psy_tab1_items prints response-category\n"
                "   percentages, not raw counts; read per-item modal categories from\n"
                "   P1_ctt.items.*.modal_category and P1_ctt.modal_category_counts, and verify\n"
                "   P1_ctt.category_extremes plus each item's label note before naming which\n"
                "   items have the largest or smallest share of any response category); reliability\n"
                "   (alpha AND omega); CFA fit + standardized loadings table (check the full\n"
                "   rank order across ALL items before claiming two estimators preserve loading\n"
                "   order, bind any universal loading floor with 'is at least' to the minimum\n"
                "   item loading rather than 'exceeds', qualify comparative-index pass claims\n"
                "   against P3_cfa.fit_robust when robust CFI or TLI fails, check actual pair\n"
                "   overlap on psy_fig_a1_loadings before claiming 95% CIs overlap substantially,\n"
                "   report the exact estimator and missing field from P3_cfa, e.g. WLSMV\n"
                "   with pairwise polychoric correlations — never call WLSMV FIML — and cite\n"
                "   P3_cfa.empirical_residual_corr_max_abs if discussing pairwise residual\n"
                "   correlations; note psy_tab2_fit holds single-group CFA fit rows only\n"
                "   whereas psy_tab0_invariance holds the multi-group invariance ladder);\n"
                "   GRM parameters + test information (verify response-scale and\n"
                "   theta polarity from response_labels, data_report.value_labels, and\n"
                "   data_report.reverse_coding: when 1 = Strongly agree to 4 = Strongly disagree\n"
                "   on negative-affect or anxiety items with no reverse coding, higher codes and\n"
                "   positive theta indicate lower anxiety / greater disagreement and negative\n"
                "   theta indicates higher anxiety, so refer to severe anxiety as the upper tail\n"
                "   of the anxiety distribution rather than the high end of the theta continuum;\n"
                "   read P4_grm.n_grid_points and\n"
                "   P4_grm.central_band_1p25sd_min_info, checking P4_grm.test_information at\n"
                "   both endpoints and every interior grid point before claiming information\n"
                "   exceeds a threshold across an interval; state P4_grm.converged explicitly\n"
                "   in Results, bind conditional SE peak or endpoint claims to\n"
                "   P4_grm.conditional_se_max, conditional_se_min, conditional_se_at_min_theta,\n"
                "   or conditional_se_at_max_theta rather than figure axis metadata, verify\n"
                "   exact min and max items on P4_grm.params.*.b.<k>, and scope any within-item\n"
                "   threshold-spacing comparison to the count of items satisfying it; the graded\n"
                "   response model has K - 1 thresholds per item, so state the count\n"
                "   len(P4_grm.params.*.b) records, and distinguish across-item parameter ranges from any single item's\n"
                "   thresholds -- no per-item GRM parameter table is built, so promise across-item\n"
                "   ranges rather than parameters for each item unless citing every item's .a and\n"
                "   .b keys; cite the P4_grm.theta_grid key via \\val (for example\n"
                "   results.measurement_results.P4_grm.theta_grid.21) for any trait\n"
                "   value where information crosses a bound, and write 'rounds to' -- never\n"
                "   'at or below' or 'below' when the unrounded value exceeds the two-decimal\n"
                "   rounded display); DIF table per grouping variable\n"
                "   (report P5_dif.<group>.method accurately — available_rest_mean vs\n"
                "   complete-case, never calling available_rest_mean listwise — name the exact\n"
                "   .01 alpha rule rather than conventional significance; when\n"
                "   P5_dif.<group>.method is null/absent, DIF uses complete-case rest-score\n"
                "   matching across all scale items and never uses available-item rest\n"
                "   score/mean, min_rest_items, or sparse-rest exclusions; when\n"
                "   P5_dif.<group>.method == \"available_rest_mean\", note\n"
                "   available_rest_mean requires min_rest_items observed rest items and\n"
                "   reconcile P5_dif.<group>.n with both n_dropped_missing_group and\n"
                "   n_dropped_sparse_rest relative to data_report.analytic_n --\n"
                "   P6_invariance.<group>.n_analyzed already excludes n_dropped_missing_group,\n"
                "   so P5_dif.<group>.n is smaller than P6_invariance.<group>.n_analyzed by\n"
                "   incomplete-item exclusions, or n_dropped_sparse_rest under\n"
                "   available_rest_mean (plus n_dropped_other_levels when more than two group\n"
                "   levels exist), write '$p < \\val...$' when stating P5_dif.<group>.rule.thresholds.p_overall\n"
                "   in the flagging rule, and note psy_tab4_dif\n"
                "   prints Delta R2, overall p, and Flag rather than separate uniform/non-uniform\n"
                "   p-values, so never claim uniform and non-uniform p-values are reported); and\n"
                "   the invariance ladder table with step fit indices (including\n"
                "   steps.*.fit.tli when recorded; select the largest step delta_cfi and\n"
                "   delta_rmsea by absolute magnitude abs(delta_*) rather than signed order,\n"
                "   and keep single-group P3_cfa.fit.* distinct from multi-group configural\n"
                "   P6_invariance.<group>.steps.0.fit.* -- never call P3_cfa 'the configural\n"
                "   model/CFA')\n"
                "   and Chen rule thresholds bound\n"
                "   strictly to measurement_results.invariance_rule.thresholds.* (delta_cfi,\n"
                "   delta_rmsea, configural_cfi), ordinal-vs-numeric comparisons checked against\n"
                "   vs_ordinal / vs_ordinal_configural (including SRMR, writing 'shrink to a\n"
                "   range of' when reporting attenuated numeric loadings, and distinguishing\n"
                "   numerical worsening across indices from actual fit-verdict flips on\n"
                "   fit_rule.*_pass), group labels from\n"
                "   data_report.value_labels.<var>.registry_codebook_codes when populated,\n"
                "   citation country/group scope checked against retrieved_literature before\n"
                "   calling a single-country study cross-national, and the invariance level reached\n"
                "   (check exact min and max across ALL P1_ctt.items.*.item_total_r_n / n_used\n"
                "   and ALL P5_dif.<group>.items.*.delta_pseudo_r2\n"
                "   entries including scientific-notation e-05 values before stating the smallest\n"
                "   or range of item sample sizes or DIF effect sizes; report p < .001 in math\n"
                "   mode rather than .000 when a p-value is below .001; check both highest-loading and lowest-loading\n"
                "   extreme-item ranks before claiming P3_cfa_numeric_sensitivity preserves\n"
                "   extreme-item order; write 'stays at or above' rather than strict 'stays\n"
                "   above' for P4_grm.central_band_*_min_info, place P4_grm.conditional_se_max\n"
                "   at the matching upper vs lower end of theta_grid, and state 'ranges of\n"
                "   discrimination and threshold parameters across items' when no per-item GRM\n"
                "   table is printed)."
            },
        ),
        (
            '- "The scale is valid" as a blanket claim — validity evidence is\n'
            "  specific (structural, invariance) and the paper says which.\n"
            "- p-value-only DIF language; always pair with the effect-size band.",
            1,
            {
                "any": '- Blanket "the scale is valid" claims (state which specific structural or\n'
                '  invariance evidence held) or calling RMSEA > .10 "marginal" / "marginally\n'
                "  fitting\" (RMSEA > .10 fails the <= .06 rule and exceeds .10 poor-fit\n"
                "  benchmarks, even if review notes call it marginal).\n"
                "- Writing lavaan `=~` model-syntax strings or raw survey/item/scale codes\n"
                "  inside display or inline math (use standard factor-model notation with\n"
                "  Greek symbols and subscripts only).\n"
                '- Describing WLSMV (`missing="pairwise"`) as FIML, describing\n'
                '  `method="available_rest_mean"` DIF as listwise deletion, or calling\n'
                '  `P6_invariance_numeric_sensitivity` `MLR` when its `estimator` is `"ML"`.\n'
                "- Binding Chen invariance-rule thresholds to observed `steps.*` deltas or\n"
                "  single-group `fit_rule` cutoffs instead of `invariance_rule.thresholds.*`,\n"
                "  inferring pairwise residual correlation bounds from `SRMR` alone when\n"
                "  `residual_cor` is empty, claiming numeric models fit worse or fail on every\n"
                "  index without checking `P3_cfa_numeric_sensitivity.fit.srmr` and\n"
                "  `vs_ordinal` / `vs_ordinal_configural`, calling a DIF effect 'an order of\n"
                "  magnitude below' the threshold unless the threshold is at least 10x the\n"
                "  effect size, claiming an unrecorded DIF hit rate or false-positive rate in\n"
                "  prose, saying the two fairness analyses reach different conclusions when\n"
                "  scalar invariance holds and zero DIF items flag, equating a high raw score\n"
                "  on an unreversed negative-affect scale with frequent anxiety, or mentioning\n"
                "  internal design evaluations or switching study designs.\n"
                "- p-value-only DIF claims; always pair exact p < .01 with the McFadden\n"
                "  effect-size band.\n"
                "- Presupposing 'the finding that the scale is unidimensional' when\n"
                "  `P3_cfa.fit_rule.overall_pass` is `false` (report the split fit verdict\n"
                "  directly), saying alpha or omega 'exceeds' its own `\\val` estimate, or\n"
                "  citing methodological seed references (`seed_chen2007`,\n"
                "  `seed_flora_curran2004`, `seed_wu_estabrook2016`) for empirical domain\n"
                "  claims beyond the statistical rule each seed paper defines.\n"
                "- Writing under 8,500 body words (target 8,500-9,400 body words so post-write\n"
                "  reference checks never drop the manuscript below the 8,000-word floor), never\n"
                "  write 'locked' in prose (say 'pre-specified' instead), never write 'battery'\n"
                "  or 'batteries' for the study's analyses (say 'analysis set' instead), never\n"
                "  call RMSEA 'exact fit' or CFI/SRMR 'approximate fit' (chi-square tests exact\n"
                "  fit while RMSEA indexes approximation error), never state unqualifiedly that\n"
                "  items were administered to all respondents when n_complete is 0 or\n"
                "  non-administration/routing is possible (write 'included in the student\n"
                "  questionnaire' or 'fielded' instead), never echo unkeyed pre-exclusion\n"
                "  percentages from research_spec.json that were not computed in\n"
                "  data_report.json or results.json, never attach 'the largest/smallest share'\n"
                "  to second_item on P1_ctt.category_extremes or group top-endorsed items under\n"
                "  a stem word missing from either item's label, and never say both invariance\n"
                "  change statistics are negative when delta_cfi >= 0 or describe negative\n"
                "  delta_cfi as a fit improvement (lower RMSEA improves approximation fit,\n"
                "  whereas negative delta_cfi is a slight CFI decrease); on mixed-keyed scales\n"
                "  with reverse-coded items, check codebook category polarity (when category 1\n"
                "  on positive anchors is strong agreement, reversing negative items aligns\n"
                "  lower numeric codes with greater construct endorsement -- never write that\n"
                "  higher codes point toward greater confidence), verify reverse-keyed item\n"
                "  ranges against every positive anchor on P1_ctt, P3_cfa, and P4_grm before\n"
                "  claiming reverse-keyed items carry the lowest parameters, sit below the\n"
                "  anchors, or converge on the same ordering, never attribute whole-scale\n"
                "  alpha-vs-omega differences specifically to reverse-keyed items, and pair\n"
                "  any group-comparison fairness takeaway with the misspecified-baseline and\n"
                "  unweighted sample caveats when P3_cfa.fit_rule.overall_pass is false."
            },
        ),
    ),
    "skill:paper-section-content-prediction": (
        (
            "1. Multilevel structure paragraph (reconstruction, ICC, clustered CIs\n"
            "   — see `hsls09-multilevel-limitations-paragraph`).\n"
            "2. Survey-weights paragraph (see\n"
            "   `hsls09-survey-weights-limitations-paragraph`).",
            1,
            {
                "declared": "1. Multilevel structure paragraph: the clusters given by the dataset's column\n"
                "   `{cluster_id}`, and the ICC and the clustered CIs where results.json records\n"
                "   them.\n"
                "2. Survey-weights paragraph: the estimates are unweighted; say what that means\n"
                "   for the population the results describe.",
                "none": "1. Multilevel structure paragraph: the dataset declares no cluster column, so\n"
                "   say that clustering is not accounted for.\n"
                "2. Survey-weights paragraph: the estimates are unweighted; say what that means\n"
                "   for the population the results describe.",
            },
        ),
        (
            "3. **When the split is school-aware (see the Results rule below),\n"
            "   the abstract may claim cross-context evaluation** \u2014 the headline\n"
            "   metric is then computed over students in schools\n"
            "   never seen during training, which is a cross-context\n"
            "   generalization estimate. Make this claim only when\n"
            "   `data_report.json` records a successful school reconstruction and\n"
            "   the school-aware split warning; never for a random split.",
            1,
            {
                "declared": "3. **When the split is group-aware on `{cluster_id}` (see the Results rule\n"
                "   below), the abstract may claim cross-context evaluation** \u2014 the headline\n"
                "   metric is then computed over students in clusters (`{cluster_id}`)\n"
                "   never seen during training, which is a cross-context generalization\n"
                "   estimate. Make this claim only when `data_report.json` records\n"
                "   `split_info.group_aware == true` and `group_overlap == 0`; never for a\n"
                "   random split.",
                "none": "3. **Do not claim cross-context (cluster-disjoint) evaluation:** this\n"
                "   dataset declares no cluster column, so the train/test split is a plain\n"
                "   split rather than a cluster-disjoint split.",
            },
        ),
        (
            "## Results \u2014 within/cross-context contrast (school-aware splits)\n"
            "\n"
            "When the train/test split is school-aware, the Results section states\n"
            "that the headline test metric is computed over students in schools\n"
            "not seen during training. When the results ALSO contain a\n"
            "within-context (random-split) estimate of the same metric (e.g. a\n"
            "split-contrast field in `results.json` or paired rows in\n"
            "`model_comparison.csv`), report both numbers side by side with their\n"
            "difference and its CI \u2014 the cross-context replication is\n"
            "invisible unless the contrast is printed. Never invent a comparison\n"
            "number the analysis did not compute; report only what the results\n"
            "artifacts contain.",
            1,
            {
                "declared": "## Results \u2014 within/cross-context contrast (group-aware splits)\n"
                "\n"
                "When the train/test split is group-aware on `{cluster_id}`, the Results\n"
                "section states that the headline test metric is computed over students in\n"
                "clusters (`{cluster_id}`) not seen during training. When the results ALSO\n"
                "contain a within-context (random-split) estimate of the same metric (e.g. a\n"
                "split-contrast field in `results.json` or paired rows in\n"
                "`model_comparison.csv`), report both numbers side by side with their\n"
                "difference and its CI \u2014 the cross-context replication is\n"
                "invisible unless the contrast is printed. Never invent a comparison\n"
                "number the analysis did not compute; report only what the results\n"
                "artifacts contain.",
                "none": "## Results \u2014 split reporting\n"
                "\n"
                "This dataset declares no cluster column, so the train/test split is not\n"
                "group-disjoint across clusters. Do not describe the held-out test metric\n"
                "as a cross-school or cross-cluster generalization estimate, and never\n"
                "invent a within/cross-context contrast that the analysis did not compute.",
            },
        ),
        (
            "Results within/cross-context contrast rule for school-aware splits",
            1,
            {
                "declared": "Results within/cross-context contrast rule for group-aware splits on `{cluster_id}`",
                "none": "Results split-reporting rule",
            },
        ),
        (
            'Name an actor, a decision, and what changes: "these results\n'
            '   suggest reweighting engagement indicators in ninth-grade advising\n'
            '   contexts", and never "these findings have implications for education".',
            1,
            {
                'any': 'Name an actor, a decision, and what changes (for example, naming the\n'
                '   educator or program decision and which indicator is reweighted), and\n'
                '   never write "these findings have implications for education".',
            },
        ),
    ),
    "display:itr_tab2_policy_values": (
        (
            "the estimated college-attendance probabilities for the assignment rules",
            1,
            {"any": "the estimated policy values for the assignment rules"},
        ),
    ),
    "display:itr_tab3_subgroups": (
        (
            "the estimated college-attendance probability in each subgroup",
            1,
            {"any": "the estimated policy value in each subgroup"},
        ),
    ),
    "display:itr_fig1_policy_values": (
        (
            "the estimated college-attendance probabilities for the assignment rules",
            1,
            {"any": "the estimated policy values for the assignment rules"},
        ),
    ),
    "phrase:itr_tab2_policy_values": (
        (
            "the estimated college-attendance probability under each assignment rule and the value gain",
            1,
            {"any": "the estimated policy value under each assignment rule and the value gain"},
        ),
    ),
    "figure-label:policy_values_plot": (
        (
            "Estimated policy value (probability of college attendance)",
            1,
            {"any": "Estimated policy value (mean outcome)"},
        ),
    ),
    "prompt:problem_formulator_psychometrics.yaml": (
        (
            "   - PSY-01: item missingness from legitimate skips is NOT MCAR — the\n"
            "     analytic population is \"students enrolled in the subject\"; the\n"
            "     question and conclusions must say so.",
            1,
            {
                "any": "   - PSY-01: item missingness need not be at random (items not administered\n"
                "     by design, or skipped by a routing rule); the question and conclusions\n"
                "     must name the population the analytic sample describes, as\n"
                "     data_report.json will record the missingness."
            },
        ),
        (
            "   - PSY-02: 4-point ordinal items in ML-family CFA — robust (MLR)\n"
            "     estimation noted; categorical estimators are future work.",
            1,
            {
                "any": "   - PSY-02: ordinal items in CFA/invariance — when estimator_plan.ordinal_items\n"
                '     is true, categorical WLSMV on polychoric correlations (missing="pairwise")\n'
                '     is primary and numeric MLR/ML (missing="fiml") is the labelled sensitivity;\n'
                "     note continuous-MLR ordinality as a limitation only when WLSMV is not used.\n"
                '     Treat any design report in the prompt as dataset context only; keep\n'
                '     task_type = "psychometrics" and never narrate switching designs.'
            },
        ),
    ),
    "prompt:data_engineer_psychometrics.yaml": (
        (
            "1. Reads the raw CSV from \"## Raw Data File Path\" in the user message.",
            1,
            {
                "any": "1. Reads analytic_input.csv, the host's extraction of the data (the raw\n"
                "   data file is not available to the script; the user message says so).\n"
                "   The host populates data_report.survey_design from the extract and\n"
                "   items_analytic.csv headers so cluster/weight presence is stated consistently."
            },
        ),
        (
            "   - If the spec carries `response_labels` (label→code map, e.g. HSLS\n"
            "     labeled CSVs), map labels via that dict; anything not in the map\n"
            "     (sentinel labels like \"Missing\", \"Unit non-response\",\n"
            "     \"Item legitimate skip/NA\") becomes NaN.\n"
            "   - If items are already numeric codes (e.g. ELS), coerce numeric and\n"
            "     set negative sentinel codes to NaN.",
            1,
            {
                "any": "   - If items in `analytic_input.csv` are text labels and the spec carries\n"
                "     `response_labels` (a label→code map), map those labels via that dict;\n"
                "     anything not in the map becomes NaN.\n"
                "   - If items are numeric codes, coerce numeric. The host has already\n"
                "     emptied the reserved codes stated by the user message's rule (listed\n"
                "     there by column); check the user message and the variable's registry\n"
                "     entry for any reserved code still present as a number and set only\n"
                "     those to NaN, keeping all valid response codes."
            },
        ),
        (
            '# Log-dataset mode (interaction logs, e.g. ASSISTments)',
            1,
            {
                'any': '# Log-dataset mode (interaction logs)',
            },
        ),
    ),
    "skill:r-bridge-execution": (
        (
            "(`scripts/psychometric_gates.py`: CFA loading error .016, GRM a-error\n"
            ".066, DIF hit rate 1.0 / false positives 0.0, invariance null honesty).\n"
            "\n"
            "## Data conventions at the bridge\n"
            "\n"
            "- Items go in as NUMERIC columns; NCES sentinels must already be NaN.",
            1,
            {
                "any": "(verified by internal software recovery checks; those synthetic unit\n"
                "checks are not empirical properties of the study sample and must never\n"
                "be reported in the manuscript).\n"
                "\n"
                "## Data conventions at the bridge\n"
                "\n"
                "- Items go in as NUMERIC columns; the dataset's reserved codes must\n"
                "  already be NaN."
            },
        ),
        (
            "- **Items are never imputed.** lavaan uses FIML (`missing=\"fiml\"`);\n"
            "  mirt handles NA natively; the ordinal-DIF models use listwise deletion\n"
            "  and report the analyzed n.",
            1,
            {
                "any": "- **Items are never imputed.** Under `ordered=...`, lavaan uses `WLSMV` with\n"
                "  pairwise polychoric correlations (`missing=\"pairwise\"`, never FIML), while\n"
                "  numeric `MLR`/`ML` uses `missing=\"fiml\"`; `mirt` handles `NA` natively in\n"
                "  observed-response likelihood; `psy_dif` uses complete-case rest-score (when\n"
                "  `method` is null/absent) or\n"
                "  available-item rest-mean (`method=\"available_rest_mean\"`) and reports `n`."
            },
        ),
        (
            "(`edm-ars-sandbox:r2`",
            1,
            {
                "any": "(`edm-ars-sandbox:r4`",
            },
        ),
    ),
    "skill:psychometrics-measurement-protocol": (
        (
            "MLR robust estimation for 4-point items (ordinality noted as a limitation) |\n"
            "| Calibration (P4) | GRM for Likert; report discrimination + thresholds + test information + marginal reliability; convergence stated |\n"
            "| DIF (P5) | flagged iff p_overall < .01 AND McFadden \u0394R\u00b2 \u2265 .02 (.05 large \u2014 McFadden-scaled bands; certified hit rate 1.0 / false positives 0.0) |\n"
            "| Invariance (P6) | ladder configural\u2192metric\u2192scalar; a step HOLDS iff \u0394CFI \u2265 \u2212.01 AND \u0394RMSEA \u2264 .015 (Chen 2007); report the full ladder table |\n"
            "\n"
            '| CDM (P7) | `analysis_helpers.psy_cdm(responses_df, q_matrix, attributes, model="compare")` fits DINA AND G-DINA (certified: guess/slip bias < .01):',
            1,
            {
                "any": 'when estimator_plan.ordinal_items is true, categorical WLSMV (missing="pairwise") is primary and numeric MLR/ML (missing="fiml") is the labelled sensitivity (otherwise MLR with missing="fiml" is primary) |\n'
                "| Calibration (P4) | GRM for Likert; report discrimination + thresholds + test information + conditional SE + marginal reliability; state convergence explicitly in Results |\n"
                "| DIF (P5) | flagged iff p_overall < .01 AND McFadden Delta R^2 >= .02 (.05 large -- McFadden-scaled bands; never claim an unrecorded hit rate or false-positive rate in prose) |\n"
                "| Invariance (P6) | ladder configural->metric->scalar; a step HOLDS iff Delta CFI >= -.01 AND Delta RMSEA <= .015 (Chen 2007); report the full ladder table |\n"
                "\n"
                '| CDM (P7) | `analysis_helpers.psy_cdm(responses_df, q_matrix, attributes, model="compare")` fits DINA AND G-DINA:'
            },
        ),
        (
            "Item missingness from \"legitimate skip\" codes means the student was not\n"
            "enrolled in the subject — the analytic population is *enrolled\n"
            "students*, and every measurement claim is about that population. The\n"
            "question, results, and limitations all say so.",
            1,
            {
                "any": "Item missingness need not be at random (for example, items not\n"
                "administered by design or skipped by a routing rule). Every measurement\n"
                "claim must name the population the analytic sample describes, with\n"
                "missingness reported as data_report.json records it (and never inferred\n"
                "where the data do not show its source). The question, results, and\n"
                "limitations all say so.\n"
                "\n"
                "Generated-run reporting precision: bind Chen invariance cutoffs to\n"
                "`results.measurement_results.invariance_rule.thresholds.*` (`delta_cfi`,\n"
                "`delta_rmsea`, `configural_cfi`), never to observed step deltas or CFA\n"
                "`fit_rule` thresholds; read `modal_category` / `modal_category_counts` on\n"
                "`P1_ctt` and `n_grid_points` / `central_band_1p25sd_min_info` on `P4_grm`;\n"
                "check each block's own `estimator` (`MLR` on `P3_cfa_numeric_sensitivity` vs\n"
                "`ML` on `P6_invariance_numeric_sensitivity`) and `vs_ordinal_configural`\n"
                "before comparing fit across indices; cite `empirical_residual_corr_max_abs`\n"
                "for any pairwise residual correlation bound (never infer pairwise bounds\n"
                "from `SRMR` alone); report `data_report.survey_design` consistently across\n"
                "Method and Limitations without raw variable or item-bank codes; and never\n"
                "mention internal design reports or switching designs."
            },
        ),
        (
            "| `psy_05` | Population framing (PSY-01) | major | Legit-skip missingness → enrolled-population claims, stated in question + limitations. |",
            1,
            {
                "any": "| `psy_05` | Population framing (PSY-01) | major | Missingness and the population the analytic sample describes stated honestly in question + results + limitations, as data_report.json records them. |"
            },
        ),
        (
            "| `psy_08` | Ordinality limitation | minor | MLR-on-4-point-items noted; categorical estimation named as future work. |",
            1,
            {
                "any": "| `psy_08` | Estimator & missingness honesty | minor | Primary estimator (`WLSMV` with `missing=\"pairwise\"` vs `MLR` with `missing=\"fiml\"`) and DIF `method` (`available_rest_mean` vs complete-case) match `results.json` verbatim. |"
            },
        ),
        (
            "2. **Items are never imputed.** FIML (CFA/invariance) and native-NA\n"
            "   (GRM) handle missingness; DIF models use listwise and report the\n"
            "   analyzed n. Only all-items-missing rows may be dropped.\n"
            "3. **A DIF figure names the analysed n it draws.** The DIF model is\n"
            "   listwise and may run on one subgroup, so its n is not the sample n.",
            1,
            {
                "any": "2. **Items are never imputed.** Categorical `WLSMV` CFA/invariance uses\n"
                "   pairwise polychoric correlations (`missing=\"pairwise\"`, never FIML),\n"
                "   numeric `MLR`/`ML` uses `missing=\"fiml\"`, `mirt` (GRM) models observed\n"
                "   responses natively, and `psy_dif` uses complete-case rest-score or\n"
                "   available-item rest-mean (`method=\"available_rest_mean\"`) reporting\n"
                "   overall `n` (and per-item `n_used` when `n_complete == 0`). Only\n"
                "   all-items-missing rows may be dropped.\n"
                "3. **A DIF figure names the analysed n it draws.** The DIF analysis\n"
                "   drops missing-group rows, restricts >2-level groupings to\n"
                "   `levels_used`, and either requires complete item responses across the\n"
                "   scale (when `method` is null/absent) or, only when\n"
                "   `method=\"available_rest_mean\"`, requires at least\n"
                "   `min(3, K - 1)` observed rest items (`min_rest_items`, i.e. at least\n"
                "   `min_observed_items` total observed items; `n_dropped_sparse_rest`\n"
                "   sparse-response rows excluded), so its `n` can be smaller\n"
                "   than both the analytic `n` and `P6_invariance.<group>.n_analyzed`."
            },
        ),
        (
            "the helper's n and groups table describe the listwise\n"
            "   rows the models actually analysed.",
            1,
            {
                "any": "the helper's n and groups table describe the\n"
                "   rows the DIF models actually analysed."
            },
        ),
        (
            'NEVER assign `dif["n"]` after the\n'
            '   helper returns - round-2 psy_hsls did (`dif["n"] = len(sub_items)`) and\n'
            '   the released paper printed 7,977 in the text and 7,694 in the figure\n'
            '   note for the same SES facet.\n'
            "   The helper derives each facet's n from the recorded analyses itself and\n"
            '   writes it into the note and sidecar; NEVER hand-assemble `facet_ns` from\n'
            '   the analytic n or the group-sum n (the round-1 psy_hsls figure recorded\n'
            '   n = 19,125 for both facets where the recorded analyses used 18,472 and\n'
            '   7,694).',
            1,
            {
                'any': 'NEVER assign `dif["n"]` after the\n'
                '   helper returns (e.g. setting it to `len(sub_items)` or the analytic n),\n'
                '   or the paper text and figure note will disagree on the analysed n.\n'
                "   The helper derives each facet's n from the recorded analyses itself and\n"
                '   writes it into the note and sidecar; NEVER hand-assemble `facet_ns` from\n'
                '   the analytic n or the group-sum n.',
            },
        ),
        (
            'again: a second recode flips them back (1i ho_psy_interest r2/r3 loaded\n'
            'the two reverse-keyed items at −.735/−.786, alpha .053). Grouping',
            1,
            {
                'any': 'again: a second recode flips them back and produces negative loadings and\n'
                'collapsed reliability. Grouping',
            },
        ),
    ),
    "task-template:prediction.yaml": (
        (
            "  - hsls09_public    # Phase 2: assistments, pisa2022",
            1,
            {"any": "  - {dataset}"},
        ),
        (
            '    description: "HSLS:09 variable name of the dependent variable"',
            1,
            {"any": '    description: "Dataset variable name of the dependent variable"'},
        ),
        (
            '        description: "HSLS:09 variable name (must exist in registry Tier 1 or Tier 2)"',
            1,
            {"any": '        description: "Dataset variable name (must exist in the registry predictors)"'},
        ),
        (
            "        values: [base_year, first_follow_up, second_follow_up, update_panel]",
            1,
            {"any": "        values: {waves}"},
        ),
        (
            '      - "No redundant composites (e.g., X1SES and X1SES_U together)"',
            1,
            {"any": '      - "No redundant composites (e.g., a continuous score and its rescaled or binned form together)"'},
        ),
        (
            '    description: "Description of the analytic sample (e.g., \'full HSLS:09 sample\')"',
            1,
            {
                "any": "    description: >-\n"
                "      Description of the analytic sample (e.g., the full analytic sample of\n"
                "      {dataset})"
            },
        ),
        (
            "    recommended: [X1SEX, X1RACE]",
            1,
            {"any": "    recommended: []"},
        ),
        (
            "      - raw data CSV path",
            1,
            {"any": "      - analytic_input.csv (extracted by the host from the raw data file)"},
        ),
        (
            "      - id: dp_01\n"
            "        name: load_raw_data\n"
            '        description: "Load raw CSV from configured raw_data path"\n'
            '        action: "pd.read_csv(raw_data_path)"',
            1,
            {
                "any": "      - id: dp_01\n"
                "        name: load_analytic_input\n"
                '        description: "Load analytic_input.csv extracted by the host from the raw data file"\n'
                '        action: "pd.read_csv(\'analytic_input.csv\')"'
            },
        ),
        (
            "      - id: dp_03\n"
            "        name: recode_nces_missing\n"
            "        description: >\n"
            "          Replace NCES skip/nonresponse codes with NaN.\n"
            "          Affected codes: -1 (legitimate skip), -4 (nonrespondent), -7 (missing),\n"
            "          -8 (unit nonresponse), -9 (missing by design).\n"
            '        action: "df.replace([-1, -4, -7, -8, -9], pd.NA)"',
            1,
            {
                "any": "      - id: dp_03\n"
                "        name: recode_missing_values\n"
                "        description: >\n"
                "          The host has already emptied the reserved missing codes declared in the\n"
                "          run's registry (listed by column in the user message). Check the user\n"
                "          message and the registry for any remaining reserved code or missing\n"
                "          label and replace only those with NaN.\n"
                '        action: "replace only remaining registry-declared reserved codes with pd.NA"'
            },
        ),
        (
            "      - id: dp_09\n"
            "        name: grouped_train_test_split\n"
            "        description: >\n"
            "          Split into ~80% train / ~20% test using school-aware splitting.\n"
            "          No school (pseudo_school_id) should appear in both train and test sets.\n"
            "          Classification: StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42),\n"
            "          take fold 0 as test.\n"
            "          Regression: GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42).\n"
            "          Use analysis_helpers.grouped_train_test_split().\n"
            '        action: "analysis_helpers.grouped_train_test_split(df, y, groups, stratify=is_classification)"',
            1,
            {
                "declared": "      - id: dp_09\n"
                "        name: grouped_train_test_split\n"
                "        description: >\n"
                "          Split into ~80% train / ~20% test using group-aware splitting on the\n"
                "          dataset's declared cluster column `{cluster_id}`.\n"
                "          No cluster in `{cluster_id}` should appear in both train and test sets.\n"
                "          Keep `{cluster_id}` out of train_X and test_X.\n"
                "          Classification: StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42),\n"
                "          take fold 0 as test.\n"
                "          Regression: GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42).\n"
                "          Use analysis_helpers.grouped_train_test_split().\n"
                '        action: "analysis_helpers.grouped_train_test_split(df, y, groups, stratify=is_classification)"',
                "none": "      - id: dp_09\n"
                "        name: train_test_split\n"
                "        description: >\n"
                "          Split into ~80% train / ~20% test. This dataset declares no cluster\n"
                "          column, so use a plain train/test split (stratified on y for\n"
                "          classification, random_state=42, test_size=0.2). Do not fabricate\n"
                "          cluster IDs or write cluster ID files.\n"
                '        action: "train_test_split(df, y, test_size=0.2, random_state=42, stratify=y if is_classification else None)"',
            },
        ),
        (
            "      - id: dp_12\n"
            "        name: add_multilevel_warning\n"
            "        description: >\n"
            "          Always append this exact string to data_report.warnings:\n"
            "          'Multilevel structure (students nested in schools) is partially addressed: train/test\n"
            "          split is school-aware (no school in both sets) and clustered bootstrap CIs account for\n"
            "          within-school correlation. However, models do not include school-level random effects.'",
            1,
            {
                "declared": "      - id: dp_12\n"
                "        name: add_multilevel_warning\n"
                "        description: >\n"
                "          Always append a multilevel limitation warning to data_report.warnings:\n"
                "          'Any nesting of the units (for example, students in schools) is not\n"
                "          modeled. This is a limitation.' Note that the train/test split is\n"
                "          grouped on `{cluster_id}` and clustered bootstrap CIs account for\n"
                "          within-cluster correlation, while models do not include random effects.",
                "none": "      - id: dp_12\n"
                "        name: add_multilevel_warning\n"
                "        description: >\n"
                "          Always append this string to data_report.warnings:\n"
                "          'Any nesting of the units (for example, students in schools) is not\n"
                "          modeled. This is a limitation.' Also note that this dataset declares no\n"
                "          cluster column, so clustering is not accounted for in splits or CIs.",
            },
        ),
        (
            '        description: "Train/test split is school-aware (no group overlap) and stratified for classification"',
            1,
            {
                "declared": '        description: "Train/test split is group-aware on {cluster_id} (no group overlap) and stratified for classification"',
                "none": '        description: "Train/test split is stratified for classification (dataset declares no cluster column)"',
            },
        ),
        (
            '        description: "analytic_n \u2265 10,000"',
            1,
            {
                "any": '        description: "analytic_n \u2265 1,000 (this run\'s subset holds {sample_n} students; the 10,000-student floor does not apply)"'
            },
        ),
        (
            '        description: "Complete-case retention \u2265 60% of original_n (23,503)"',
            1,
            {
                "any": '        description: "Complete-case retention \u2265 60% of original_n ({sample_n})"'
            },
        ),
    ),
    "rubric:methodological_checklist.yaml": (
        (
            "      with supervised ML on HSLS:09.",
            1,
            {"any": "      with supervised ML on {dataset}."},
        ),
        (
            "      [base_year, first_follow_up, second_follow_up, update_panel].\n"
            "      Example violations: X2 predictor with X2 outcome (same wave); X3 predictor\n"
            "      with X2 outcome (future predictor). Cross-reference the registry waves",
            1,
            {
                "any": "      {waves}.\n"
                "      Example violations: a predictor from the same wave as the outcome, or\n"
                "      from a later wave than the outcome. Cross-reference the registry waves"
            },
        ),
        (
            "      the analytic sample (e.g., 'full HSLS:09 public-use sample',\n"
            "      'STEM-interested students with complete 9th-grade data').",
            1,
            {
                "any": "      the analytic sample of {dataset} (for example, the full analytic sample\n"
                "      or a named respondent subgroup defined in the registry)."
            },
        ),
        (
            '    description: "Feasibility verified: analytic_n \u2265 10,000"\n'
            "    severity: critical\n"
            "    check: >\n"
            "      Read data_report.analytic_n. If < 10,000, this is a critical feasibility\n"
            "      failure. Note: if data_report is not yet available (Critic reviewing only\n"
            "      research_spec), use registry pct_missing values to estimate retention\n"
            "      and flag if estimated analytic_n < 10,000.",
            1,
            {
                "any": '    description: "Feasibility verified: analytic_n \u2265 1,000"\n'
                "    severity: critical\n"
                "    check: >\n"
                "      This run's subset holds {sample_n} students; the 10,000-student floor\n"
                "      does not apply. The dataset-neutral floor of 1,000 and the\n"
                "      10-per-predictor rule stay. Read data_report.analytic_n: if < 1,000,\n"
                "      this is a critical feasibility failure. Note: if data_report is not yet\n"
                "      available (Critic reviewing only research_spec), use registry pct_missing\n"
                "      values to estimate retention and flag if estimated analytic_n < 1,000."
            },
        ),
        (
            "      data_report.warnings must contain the string:\n"
            "      'Multilevel structure (students nested in schools) is not modeled. This is a limitation.'\n"
            "      Exact match not required; semantic match is sufficient. Flag as major if absent.",
            1,
            {
                "declared": "      data_report.warnings must acknowledge the multilevel limitation (for\n"
                "      example, 'Any nesting of the units (for example, students in schools) is\n"
                "      not modeled. This is a limitation.'). This dataset declares its clusters\n"
                "      in `{cluster_id}`; note that models still do not include cluster-level\n"
                "      random effects. Exact match not required; semantic match is sufficient.\n"
                "      Flag as major if absent.",
                "none": "      data_report.warnings must acknowledge the multilevel limitation (for\n"
                "      example, 'Any nesting of the units (for example, students in schools) is\n"
                "      not modeled. This is a limitation.'). This dataset declares no cluster\n"
                "      column, so clustering is not accounted for. Exact match not required;\n"
                "      semantic match is sufficient. Flag as major if absent.",
            },
        ),
        (
            "      simply finding that prior math score (X1TXMTSC) predicts future math score",
            1,
            {
                "any": "      simply finding that an earlier score predicts a later score on the same construct"
            },
        ),
    ),
    "prompt:data_engineer.yaml": (
        (
            "- `train_school_ids.csv`, `test_school_ids.csv` \u2014 pseudo-cluster IDs aligned to\n"
            "  each partition; consumed by the Analyst for group-aware CV and clustered CIs",
            1,
            {
                "declared": "- `train_school_ids.csv`, `test_school_ids.csv` \u2014 cluster IDs taken directly from\n"
                "  the dataset's declared cluster column `{cluster_id}` (do NOT reconstruct\n"
                "  cluster IDs, and keep `{cluster_id}` out of `train_X.csv` and `test_X.csv`),\n"
                "  aligned to each partition and split so no cluster appears in both train and\n"
                "  test; consumed by the Analyst for group-aware CV and clustered CIs",
                "none": "- No cluster ID files (`train_school_ids.csv` / `test_school_ids.csv`): this\n"
                "  dataset declares no cluster column, so do NOT reconstruct cluster IDs or\n"
                "  write cluster ID files; use a plain train/test split (stratified on y for\n"
                "  classification)",
            },
        ),
        (
            '  "school_reconstruction": {\n'
            '    "n_clusters": 0,\n'
            '    "expected_n_schools": 0,\n'
            '    "cluster_size_mean": 0.0,\n'
            '    "cluster_size_median": 0,\n'
            '    "validation_passed": true,\n'
            '    "validation_warnings": []\n'
            "  },\n",
            1,
            {"any": ""},
        ),
        (
            '    "split_method": "StratifiedGroupKFold|GroupShuffleSplit",\n'
            '    "group_aware": true,',
            1,
            {
                "none": '    "split_method": "train_test_split",\n'
                '    "group_aware": false,',
            },
        ),
        (
            "- `RAW_DATA_PATH` is **unset** and the raw CSV is **not mounted**; the raw",
            1,
            {
                "any": "- `RAW_DATA_PATH` is **unset** and the raw data file is **not mounted**; the raw"
            },
        ),
        (
            "to read the raw CSV or to choose a different column.",
            1,
            {"any": "to read the raw data file or to choose a different column."},
        ),
    ),
    "prompt:analyst.yaml": (
        (
            '  "icc": {"icc": 0.0, "interpretation": "small", "n_clusters": 0, "avg_cluster_size": 0.0},\n'
            '  "best_model_ci_standard": [0.0, 0.0],\n'
            '  "best_model_ci_clustered": [0.0, 0.0],',
            1,
            {
                "none": '  "icc": null,\n'
                '  "best_model_ci_standard": [0.0, 0.0],\n'
                '  "best_model_ci_clustered": null,',
            },
        ),
        (
            "- Paths to `train_X.csv`, `train_y.csv`, `test_X.csv`, `test_y.csv`,\n"
            "  `test_protected.csv`, `train_school_ids.csv`, `test_school_ids.csv`\n"
            "- `data_report.json` (outcome type, missingness summary, imbalance flag, school\n"
            "  reconstruction metadata, split info)",
            1,
            {
                "declared": "- Paths to `train_X.csv`, `train_y.csv`, `test_X.csv`, `test_y.csv`,\n"
                "  `test_protected.csv`, `train_school_ids.csv`, `test_school_ids.csv`\n"
                "  (cluster IDs from `{cluster_id}`)\n"
                "- `data_report.json` (outcome type, missingness summary, imbalance flag,\n"
                "  split info)",
                "none": "- Paths to `train_X.csv`, `train_y.csv`, `test_X.csv`, `test_y.csv`,\n"
                "  `test_protected.csv` (no cluster ID files; this dataset declares no\n"
                "  cluster column)\n"
                "- `data_report.json` (outcome type, missingness summary, imbalance flag,\n"
                "  split info)",
            },
        ),
        (
            'outcome variable** (e.g. `X4EVRATNDCLG`, `X3TGPAMAT`), NOT a generic name like',
            1,
            {
                'any': 'outcome variable** from research_spec, NOT a generic name like',
            },
        ),
    ),
    "prompt:problem_formulator.yaml": (
        (
            '"wave": "wave_id_from_dataset_skill"',
            1,
            {"any": '"wave": "wave_id_from_registry_temporal_order"'},
        ),
        (
            "above. In particular: scan `predictor_set` for **redundant composites**\n"
            "per the no-redundant-composites rule. Two variables sharing a root\n"
            "prefix (continuous + its `*Q5`/`*Q4`/`*Q3`/`_U`/`_STD`/`SCOR`\n"
            "counterpart) MUST NOT both appear in `predictor_set`. If you find such\n"
            "a pair, drop one and document the choice in that predictor's\n"
            "`rationale`. Do not emit a research_spec containing redundant\n"
            "composites.",
            1,
            {
                "any": "above. In particular: scan `predictor_set` for **redundant composites**\n"
                "per the no-redundant-composites rule. Do not include both a continuous\n"
                "measure and its rescaled, standardized, or binned counterpart in\n"
                "`predictor_set`. If you find such a pair in the registry, drop one and\n"
                "document the choice in that predictor's `rationale`. Do not emit a\n"
                "research_spec containing redundant composites."
            },
        ),
    ),
    "skill:prediction-workflow-overview": (
        (
            "| 1 | Data preparation | DataEngineer | `research_spec.json`, dataset registry, raw CSV path | `train_X.csv`, `train_y.csv`, `test_X.csv`, `test_y.csv`, `test_protected.csv`, `train_school_ids.csv`, `test_school_ids.csv`, `data_report.json` |",
            1,
            {
                "declared": "| 1 | Data preparation | DataEngineer | `research_spec.json`, dataset registry, `analytic_input.csv` | `train_X.csv`, `train_y.csv`, `test_X.csv`, `test_y.csv`, `test_protected.csv`, `train_school_ids.csv`, `test_school_ids.csv` (from `{cluster_id}`), `data_report.json` |",
                "none": "| 1 | Data preparation | DataEngineer | `research_spec.json`, dataset registry, `analytic_input.csv` | `train_X.csv`, `train_y.csv`, `test_X.csv`, `test_y.csv`, `test_protected.csv`, `data_report.json` |",
            },
        ),
        (
            "| 4 | Interpretation | Analyst (continues) | best individual model + test set + `test_protected.csv` | SHAP figures + `feature_importance.csv` + PDPs + `subgroup_performance.csv` + ICC + clustered CIs + sensitivity analysis |",
            1,
            {
                "declared": "| 4 | Interpretation | Analyst (continues) | best individual model + test set + `test_protected.csv` | SHAP figures + `feature_importance.csv` + PDPs + `subgroup_performance.csv` + ICC and clustered CIs (on `{cluster_id}`) + sensitivity analysis |",
                "none": "| 4 | Interpretation | Analyst (continues) | best individual model + test set + `test_protected.csv` | SHAP figures + `feature_importance.csv` + PDPs + `subgroup_performance.csv` + sensitivity analysis |",
            },
        ),
        (
            "| `dp_01` | `load_raw_data` | `pd.read_csv(raw_data_path)`. Path is provided in user message \u2014 see `core-data-engineer-role` for the exact convention. |\n"
            "| `dp_02` | `select_variables` | Keep predictor cols + outcome + subgroup cols + dataset-specific extras (e.g. school fingerprint vars for HSLS). |\n"
            "| `dp_03` | `recode_nces_missing` | Replace numeric sentinels and text labels with `NaN`. See dataset skills `hsls09-missing-codes`, `hsls09-csv-format-quirks`. |",
            1,
            {
                "declared": "| `dp_01` | `load_analytic_input` | `pd.read_csv('analytic_input.csv')`. Extracted by the host from the raw data file; the raw data file is not available to the script. |\n"
                "| `dp_02` | `select_variables` | Keep predictor cols + outcome + subgroup cols + declared cluster column `{cluster_id}` (kept out of `train_X`/`test_X`). |\n"
                "| `dp_03` | `recode_missing_values` | The host has already emptied the registry's reserved codes (listed by column in the user message); replace only any remaining declared reserved code with `NaN`. |",
                "none": "| `dp_01` | `load_analytic_input` | `pd.read_csv('analytic_input.csv')`. Extracted by the host from the raw data file; the raw data file is not available to the script. |\n"
                "| `dp_02` | `select_variables` | Keep predictor cols + outcome + subgroup cols. |\n"
                "| `dp_03` | `recode_missing_values` | The host has already emptied the registry's reserved codes (listed by column in the user message); replace only any remaining declared reserved code with `NaN`. |",
            },
        ),
        (
            "| `dp_07` | `school_cluster_reconstruction` | When the dataset suppresses cluster IDs (HSLS:09), recover pseudo-IDs via `cluster-id-reconstruction-from-fingerprints` + `hsls09-school-fingerprints`. |\n"
            "| `dp_08` | `grouped_train_test_split` | See `school-aware-train-test-split`. Run AFTER reconstruction, BEFORE encoding. |",
            1,
            {
                "declared": "| `dp_07` | `cluster_ids` | Read cluster IDs directly from the declared column `{cluster_id}` (do not reconstruct cluster IDs); save aligned `train_school_ids.csv` and `test_school_ids.csv`, and exclude `{cluster_id}` from `train_X`/`test_X`. |\n"
                "| `dp_08` | `grouped_train_test_split` | Group-aware 80/20 split on `{cluster_id}` (no cluster in both train and test; stratified for classification), BEFORE encoding. |",
                "none": "| `dp_07` | `cluster_ids` | This dataset declares no cluster column; do not reconstruct cluster IDs or write cluster ID files. |\n"
                "| `dp_08` | `train_test_split` | Plain 80/20 train/test split (stratified on y for classification, `random_state=42`), BEFORE encoding. |",
            },
        ),
        (
            "- ICC + clustered CIs (`clustered-bootstrap-ci-and-icc`).",
            1,
            {
                "declared": "- ICC + clustered CIs using `{cluster_id}` (`train_school_ids.csv` / `test_school_ids.csv`).",
                "none": "- Row-level bootstrap CIs (this dataset declares no cluster column; say that clustering is not accounted for).",
            },
        ),
    ),
    "skill:prediction-methods-reporting": (
        (
            "| AUC 95% CI | Bootstrap 95% interval, cluster-aware when school ids exist. |",
            1,
            {
                "declared": "| AUC 95% CI | Bootstrap 95% interval, clustered on `{cluster_id}`. |",
                "none": "| AUC 95% CI | Row-level bootstrap 95% interval (this dataset declares no cluster column). |",
            },
        ),
        (
            "6. **Survey weights.** Either the estimand is explicitly the analytic sample\n"
            "   (unweighted), or a weighted sensitivity check is reported with the weight\n"
            "   and the BRR interval. Never claim population representativeness from an\n"
            "   unweighted analysis.",
            1,
            {
                "any": "6. **Survey weights.** This run applies no survey or replicate weights, so\n"
                "   the estimand is explicitly the unweighted analytic sample. Never claim\n"
                "   population representativeness from an unweighted analysis."
            },
        ),
        (
            '| `rpt_07` | Population language | major | Weighted claims carry weight + BRR interval; unweighted claims say "analytic sample". |',
            1,
            {
                "any": '| `rpt_07` | Population language | major | This run is unweighted; claims say "analytic sample" and never claim population representativeness. |'
            },
        ),
    ),
    "skill:critic-checklist-causal-itr": (
        (
            '| `itr_04` | Gain CI present via cluster bootstrap | major | `gain_ci_lower/upper` non-null; `se_method == "cluster_bootstrap"`. |',
            1,
            {
                "declared": '| `itr_04` | Gain CI present via cluster bootstrap on `{cluster_id}` | major | `gain_ci_lower/upper` non-null; `se_method == "cluster_bootstrap"`. |',
                "none": '| `itr_04` | Gain CI present via bootstrap | major | `gain_ci_lower/upper` non-null; `se_method == "bootstrap"` (this dataset declares no cluster column). |',
            },
        ),
    ),
    "skill:subgroup-fairness-analysis": (
        (
            '    cluster_col: str = "school_id",',
            1,
            {
                "declared": '    cluster_col: str = "_school_id",  # carries {cluster_id} via analysis_frame.csv',
                "none": "    cluster_col: str | None = None,  # None: dataset declares no cluster column",
            },
        ),
        (
            "    Cluster-robust SEs use the same strategy as the main estimator (cluster_bootstrap\n"
            "    for M1/M2, cluster_robust for M3, cluster-aware IF for M4).",
            1,
            {
                "declared": "    Cluster-robust SEs on `{cluster_id}` use the same strategy as the main estimator\n"
                "    (cluster_robust for M1, cluster_bootstrap_matched_pairs for M2,\n"
                "    cluster_robust_wls for M3, cluster-aware IF for M4).",
                "none": "    Standard errors use the same strategy as the main estimator (hc3 for M1,\n"
                "    bootstrap_matched_pairs for M2, robust_wls for M3, observation-level IF for M4;\n"
                "    this dataset declares no cluster column).",
            },
        ),
        (
            'Critic short-circuits to ABORT via `pcc_05`. The Phase 2c R3.5 OpenAI run\n'
            'hit exactly this: `subgroup_performance: []` despite\n'
            '`subgroup_analyses: ["X1SEX", "X1RACE"]`.',
            1,
            {
                'any': 'Critic short-circuits to ABORT via `pcc_05`. Never emit\n'
                '`subgroup_performance: []` when `subgroup_analyses` is non-empty.',
            },
        ),
        (
            '"X1SEX":',
            1,
            {
                'any': '"subgroup_var":',
            },
        ),
        (
            'predictive performance. The protected-attribute groupings (X1SEX, X1RACE, X1PAREDU\n'
            'quartiles, etc.)',
            1,
            {
                'any': 'predictive performance. The protected-attribute groupings declared in the spec',
            },
        ),
        (
            'groups=test_protected["X1RACE"],       # pre-encoding labels\n'
            '    is_classification=True,\n'
            '    cluster_ids=test_school_ids,           # resample schools, not rows',
            1,
            {
                'declared': 'groups=test_protected[group_col],      # pre-encoding labels\n'
                '    is_classification=True,\n'
                '    cluster_ids=test_school_ids,           # resample clusters ({cluster_id}), not rows',
                'none': 'groups=test_protected[group_col],      # pre-encoding labels\n'
                '    is_classification=True,\n'
                '    cluster_ids=None,                      # no declared cluster column',
            },
        ),
        (
            '.setdefault("X1RACE",',
            1,
            {
                'any': '.setdefault(group_col,',
            },
        ),
        (
            'groups=test_protected["X1RACE"],\n'
            '    group_a="Black/African-American, non-Hispanic",\n'
            '    group_b="White, non-Hispanic",\n'
            '    cluster_ids=test_school_ids,',
            1,
            {
                'declared': 'groups=test_protected[group_col],\n'
                '    group_a=level_a,\n'
                '    group_b=level_b,\n'
                '    cluster_ids=test_school_ids,',
                'none': 'groups=test_protected[group_col],\n'
                '    group_a=level_a,\n'
                '    group_b=level_b,\n'
                '    cluster_ids=None,',
            },
        ),
    ),
    "skill:class-imbalance-parity": (
        (
            "`analysis_helpers.apply_smote` declines when `group_ids` is supplied: a\n"
            "synthetic row has no school, and inventing one would leak a school across the\n"
            "split. So on HSLS:09 (group-aware split mandatory) SMOTE is usually declined,\n"
            "and class weights are the only parity mechanism.",
            1,
            {
                "declared": "`analysis_helpers.apply_smote` declines when `group_ids` is supplied: a\n"
                "synthetic row has no cluster, and inventing one would leak a cluster\n"
                "(`{cluster_id}`) across the split. So under a group-aware split on\n"
                "`{cluster_id}`, SMOTE is declined and class weights are the parity mechanism.",
                "none": "`analysis_helpers.apply_smote` declines when `group_ids` is supplied: a\n"
                "synthetic row has no cluster, and inventing one would leak a cluster across\n"
                "the split. This dataset declares no cluster column, so check\n"
                '`smote_meta["applied"]` rather than assuming SMOTE was declined or applied.',
            },
        ),
    ),
    "skill:inner-cv-tuning-discipline": (
        (
            "## Group-aware inner CV\n"
            "\n"
            "```python\n"
            "from sklearn.model_selection import GroupKFold, StratifiedGroupKFold\n"
            "from sklearn.model_selection import GridSearchCV\n"
            "import pandas as pd\n"
            "\n"
            'train_school_ids = pd.read_csv("train_school_ids.csv")["pseudo_school_id"].values\n'
            "\n"
            "if is_classification:\n"
            "    inner_cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)\n"
            "    cv_splits = list(inner_cv.split(train_X, train_y, train_school_ids))\n"
            "else:\n"
            "    inner_cv = GroupKFold(n_splits=5)\n"
            "    cv_splits = list(inner_cv.split(train_X, train_y, train_school_ids))\n"
            "\n"
            "grid_search = GridSearchCV(\n"
            "    estimator,\n"
            "    param_grid,\n"
            "    cv=cv_splits,\n"
            "    scoring=scoring,\n"
            ")\n"
            "grid_search.fit(train_X, train_y)\n"
            "```\n"
            "\n"
            "If `train_school_ids.csv` does not exist, fall back to plain `cv=5`. The\n"
            "Analyst should log a warning when this fallback is taken so reviewers\n"
            "know clustering was not respected during tuning.",
            1,
            {
                "declared": "## Group-aware inner CV\n"
                "\n"
                "```python\n"
                "from sklearn.model_selection import GroupKFold, StratifiedGroupKFold\n"
                "from sklearn.model_selection import GridSearchCV\n"
                "import pandas as pd\n"
                "\n"
                'train_school_ids = pd.read_csv("train_school_ids.csv").iloc[:, 0].values  # cluster IDs from {cluster_id}\n'
                "\n"
                "if is_classification:\n"
                "    inner_cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)\n"
                "    cv_splits = list(inner_cv.split(train_X, train_y, train_school_ids))\n"
                "else:\n"
                "    inner_cv = GroupKFold(n_splits=5)\n"
                "    cv_splits = list(inner_cv.split(train_X, train_y, train_school_ids))\n"
                "\n"
                "grid_search = GridSearchCV(\n"
                "    estimator,\n"
                "    param_grid,\n"
                "    cv=cv_splits,\n"
                "    scoring=scoring,\n"
                ")\n"
                "grid_search.fit(train_X, train_y)\n"
                "```\n"
                "\n"
                "`train_school_ids.csv` carries the cluster IDs from `{cluster_id}` (read its\n"
                "first column by position via `.iloc[:, 0].values`, not by a fixed header name).\n"
                "If `train_school_ids.csv` is unexpectedly missing, fall back to plain `cv=5`\n"
                "and log a warning.",
                "none": "## Inner CV (no declared cluster column)\n"
                "\n"
                "```python\n"
                "from sklearn.model_selection import KFold, StratifiedKFold\n"
                "from sklearn.model_selection import GridSearchCV\n"
                "\n"
                "if is_classification:\n"
                "    inner_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)\n"
                "else:\n"
                "    inner_cv = KFold(n_splits=5, shuffle=True, random_state=42)\n"
                "\n"
                "grid_search = GridSearchCV(\n"
                "    estimator,\n"
                "    param_grid,\n"
                "    cv=inner_cv,\n"
                "    scoring=scoring,\n"
                ")\n"
                "grid_search.fit(train_X, train_y)\n"
                "```\n"
                "\n"
                "This dataset declares no cluster column and writes no `train_school_ids.csv`,\n"
                "so use plain 5-fold CV without logging a missing-cluster-file fallback warning.",
            },
        ),
    ),
    'prompt:analyst_psychometrics.yaml': (
        (
            'response_labels/response_codes declare four-category ordinal items), the',
            1,
            {
                'any': 'response_labels/response_codes declare ordered categorical items), the',
            },
        ),
        (
            '(e.g. "EFF =~ S1MTESTS + S1MTEXTBOOK + S1MSKILLS + S1MASSEXCL").',
            1,
            {
                'any': '(e.g. "SCALE =~ item_a + item_b + item_c + item_d").',
            },
        ),
        (
            '     import analysis_helpers\n'
            '     ctt = analysis_helpers.psy_ctt(items_df)                      # P1',
            1,
            {
                'any': '     import analysis_helpers\n'
                '     import plot_helpers  # psychometric_info_plot, dif_dotplot, loadings_dotplot live in plot_helpers (pass out_dir="." and required keyword-only model=..., estimand=..., sample=..., n=...; P6_invariance_numeric_sensitivity returns estimator="ML", label="ML numeric-scored sensitivity (not primary)")\n'
                '     ctt = analysis_helpers.psy_ctt(items_df)                      # P1 (CTT)',
            },
        ),
    ),
    'prompt:writer.yaml': (
        (
            '5e. Never print a raw survey or item-bank code in reader prose (e.g.\n'
            '    S1MTESTS or W1STUDENT); use the registry wording/label, without a code',
            1,
            {
                'any': '5e. Never print a raw survey or item-bank code in reader prose;\n'
                '    use the registry wording/label, without a code',
            },
        ),
        (
            'F1SCH_ID',
            1,
            {
                'any': 'study_var',
            },
        ),
    ),
    'prompt:critic.yaml': (
        (
            'descriptions (e.g. "Exclude X2TXMTSC from the predictor set — it is',
            1,
            {
                'any': 'descriptions (e.g. "Exclude predictor_late from the predictor set — it is',
            },
        ),
        (
            '"instruction": "State the analyzed n for the X1SEX DIF as 4,312 (2,118 + 2,194), not 11,540 — cases with a missing grouping value are excluded from that model.",',
            1,
            {
                'any': '"instruction": "State the analyzed n for the grouping-variable DIF as 4,312 (2,118 + 2,194), not 11,540 — cases with a missing grouping value are excluded from that model.",',
            },
        ),
    ),
    'skill:causal-balance-diagnostics': (
        (
            '- For **interaction terms** (e.g., `X1SES × X1RACE`): balance must be',
            1,
            {
                'any': '- For **interaction terms** (e.g., `cov_a × cov_b`): balance must be',
            },
        ),
    ),
    'skill:causal-positivity-diagnostics': (
        (
            '- `LogisticRegression(max_iter=100)` defaults are too low for n=20K\n'
            '  HSLS; use `max_iter=1000`.',
            1,
            {
                'any': '- `LogisticRegression(max_iter=100)` defaults are often too low on\n'
                '  survey samples; use `max_iter=1000`.',
            },
        ),
    ),
    'skill:causal-sensitivity-unmeasured-confounding': (
        (
            'The 3b.13 failure was\n'
            'exactly this confusion: the Analyst built a DOT graph with node IDs\n'
            '`T` and `Y` and human-readable labels (`label="X1MTHEFF\\n(median-\n'
            'split)"`), then called `CausalModel(treatment="X1MTHEFF_binary",\n'
            'graph=dot_string)`. DoWhy looked up the node `X1MTHEFF_binary` in the\n'
            "graph, didn't find it (because the node is named `T`), and threw a",
            1,
            {
                'any': 'For example, if the Analyst builds a DOT graph with node IDs\n'
                '`T` and `Y` and human-readable labels, then calls\n'
                '`CausalModel(treatment="treatment_col", graph=dot_string)`, DoWhy\n'
                'looks up `treatment_col` in the graph, does not find it (because\n'
                'the node is named `T`), and throws a',
            },
        ),
        (
            '**F-3b13-DOWHY-REFUTERS-GRAPH-FORMAT — node-name mismatch.** In the\n'
            '3b.13 run (`v3_0_smoketest_mtheff_college_20260501_3b11`), the\n'
            'Analyst built a DOT graph with node IDs `T` and `Y` (with human-\n'
            'readable `label=...` attributes) and then called\n'
            '`CausalModel(treatment="X1MTHEFF_binary", outcome="X4EVRATNDCLG",\n'
            'graph=dot_string)`. DoWhy could not reconcile the node ID `T` with\n'
            "the treatment argument `X1MTHEFF_binary`, the graph's edges named",
            1,
            {
                'any': '**Node-name mismatch in DoWhy refuters.** If the Analyst builds a DOT\n'
                'graph with node IDs `T` and `Y` (with human-readable `label=...`\n'
                'attributes) and then calls `CausalModel(treatment="treatment_col",\n'
                'outcome="outcome_col", graph=dot_string)`, DoWhy cannot reconcile the\n'
                "node ID `T` with the treatment argument `treatment_col`; the graph's\n"
                'edges name',
            },
        ),
        (
            'Phase 3b.13 (LSAR review of run\n'
            '`v3_0_smoketest_mtheff_college_20260502_3b13`) found',
            1,
            {
                'any': 'Earlier reviews found',
            },
        ),
        (
            '**F-3b15-DOWHY-PYGRAPHVIZ-DEPENDENCY-GAP — DOT-parser pygraphviz\n'
            'requirement.** In the 3b.15 run\n'
            '(`v3_0_smoketest_mtheff_college_20260502_3b15`), the Analyst followed\n'
            'the 3b.14 amendment verbatim — including the prescribed DOT-string\n'
            'graph format — with node names correctly matching the\n'
            '`treatment`/`outcome` arguments.',
            1,
            {
                'any': '**DOT-parser pygraphviz requirement.** Even when a DOT-string graph\n'
                'uses valid DOT syntax with node names matching the\n'
                '`treatment`/`outcome` arguments, passing a DOT string can fail.',
            },
        ),
    ),
    'skill:findings-memory-novelty-cross-run': (
        (
            '2. If prior runs surfaced strong predictors (e.g., "X1TXMTSCOR appeared\n'
            '   frequently"),',
            1,
            {
                'any': '2. If prior runs surfaced strong predictors (e.g., a prior-achievement\n'
                '   variable appeared frequently),',
            },
        ),
    ),
    'skill:literature-search-s2-arxiv': (
        (
            '("this study is novel because it uses ML on HSLS") is insufficient and',
            1,
            {
                'any': '("this study is novel because it applies ML to this dataset") is insufficient and',
            },
        ),
    ),
    'skill:model-logistic-regression': (
        (
            '| `max_iter` | 1000 (avoids ConvergenceWarning on most HSLS-scale problems) |',
            1,
            {
                'any': '| `max_iter` | 1000 (avoids ConvergenceWarning on most survey-scale problems) |',
            },
        ),
    ),
    'skill:model-random-forest': (
        (
            'needed for typical HSLS-scale test sets.',
            1,
            {
                'any': 'needed for typical survey-scale test sets.',
            },
        ),
    ),
    'skill:phase1e-manuscript-contract': (
        (
            '150-250 words, in this order:',
            1,
            {
                'any': '115-135 words (strictly under the 150-word journal cap), in this order:',
            },
        ),
        (
            '- Never print a raw survey or item-bank code in reader prose (S1MTESTS,\n'
            "  S1MPERSON1, BYS89A, W1STUDENT, ...). Use the item's registry wording or the\n"
            "  survey weight's registry label; an item's wording needs no code parenthetical.",
            1,
            {
                'any': '- Never print a raw survey or item-bank code in reader prose. Use the\n'
                "  variable's or item's registry wording/label; wording needs no code\n"
                '  parenthetical.\n'
                '- Refer to {dataset} in plain prose in the manuscript — never wrap a\n'
                '  dataset name in quotation marks (prompts quote names only to mark them\n'
                '  off, and straight double quotes do not render as LaTeX quotation marks).',
            },
        ),
        (
            'not produce (the round-2 psy_els sentence named "the test information and\n'
            'conditional standard error" for a one-panel "Test Information" figure).',
            1,
            {
                'any': 'not produce (for example, do not name a second curve on a one-panel figure).',
            },
        ),
    ),
    'skill:sensitivity-analysis-high-missingness': (
        (
            '    "excluded_variables": ["X1PAREDU"],',
            1,
            {
                'any': '    "excluded_variables": ["high_missing_var"],',
            },
        ),
    ),
    'skill:train-only-preprocessing': (
        (
            '2. Split train/test (group-aware on HSLS:09; `grouped_train_test_split`).',
            1,
            {
                'declared': '2. Split train/test (group-aware on `{cluster_id}`; `grouped_train_test_split`).',
                'none': '2. Split train/test (stratified on y for classification; this dataset declares no cluster column).',
            },
        ),
    ),
    'skill:prediction-evaluation-classification': (
        (
            '"shap_summary.png", "shap_importance.png", "pdp_X1TXMTSC.png", ...',
            1,
            {
                'any': '"shap_summary.png", "shap_importance.png", "pdp_top_feature.png", ...',
            },
        ),
    ),
    'skill:prediction-evaluation-regression': (
        (
            '"shap_summary.png", "shap_importance.png", "pdp_X1TXMTSC.png", ...',
            1,
            {
                'any': '"shap_summary.png", "shap_importance.png", "pdp_top_feature.png", ...',
            },
        ),
    ),
    'skill:prediction-rigor-extensions': (
        (
            '    focal_cols=[c for c in X_all.columns if c.startswith("BYSTEXP")],\n'
            '    moderator_col="BYSES1",',
            1,
            {
                'any': '    focal_cols=[c for c in X_all.columns if c.startswith("focal_var")],\n'
                '    moderator_col="moderator_var",',
            },
        ),
        (
            'Per-dummy SHAP values (`BYSTEXP_5.0`, `BYSTEXP_6.0`, ...) understate the',
            1,
            {
                'any': 'Per-dummy SHAP values (`focal_var_level_a`, `focal_var_level_b`, ...) understate the',
            },
        ),
        (
            '    y_true=test_y_arr, prob_a=a, prob_b=b, school_ids=test_school_ids,\n',
            1,
            {
                'declared': '    y_true=test_y_arr, prob_a=a, prob_b=b, school_ids=test_school_ids,  # from {cluster_id}\n',
                'none': '    y_true=test_y_arr, prob_a=a, prob_b=b, school_ids=None,  # dataset declares no cluster column\n',
            },
        ),
    ),
}


@dataclass(frozen=True)
class DatasetTexts:
    """One record of the texts a run's dataset supplies."""

    kind: str
    display_name: Optional[str] = None
    clusters: Optional[str] = None
    cluster_id: Optional[str] = None
    waves: tuple[str, ...] = ()
    file_kind: Optional[str] = None
    sample_n: Optional[int] = None

    @property
    def generated(self) -> bool:
        return self.kind == GENERATED

    def quoted_name(self) -> Optional[str]:
        if not self.display_name:
            return None
        return '"' + self.display_name + '"'


def is_generated(dataset_name: Any) -> bool:
    """True when ``dataset_name`` has the form of a run's own registry."""
    return (
        isinstance(dataset_name, str)
        and registry_resolver.NAME_FORM.fullmatch(dataset_name) is not None
    )


def raw_file_words(dataset_name: Any) -> str:
    """Return the raw-data phrase for ``dataset_name``."""
    return "raw data file" if is_generated(dataset_name) else "raw CSV"


def texts_for(
    dataset_name: Any,
    registry: Optional[Mapping[str, Any]] = None,
) -> DatasetTexts:
    """Build the :class:`DatasetTexts` record for ``dataset_name``."""
    if not is_generated(dataset_name):
        return DatasetTexts(kind=HAND_WRITTEN)
    if not isinstance(registry, Mapping):
        raise registry_resolver.RunRegistryError(
            "Dataset " + repr(dataset_name) + " is a run's own registry, and no "
            "registry was given for its texts."
        )
    found_name = registry.get("name")
    if found_name != dataset_name:
        raise registry_resolver.RunRegistryError(
            "The registry given for the texts of " + repr(dataset_name)
            + " is named " + repr(found_name) + "."
        )
    where = "given for the texts"
    registry_resolver.check_names(registry, where)
    registry_resolver.check_clusters(registry, where)

    raw_display = registry.get("display_name")
    display_name = raw_display if isinstance(raw_display, str) and raw_display else None

    design = registry.get("survey_design")
    cluster = design.get("cluster") if isinstance(design, Mapping) else None
    if isinstance(cluster, Mapping) and cluster.get("available") is True:
        clusters = CLUSTERS_DECLARED
        cluster_id = cluster.get("id_variable")
    else:
        clusters = CLUSTERS_NONE
        cluster_id = None

    temporal = registry.get("temporal_order")
    waves = tuple(str(item) for item in temporal) if isinstance(temporal, list) else ()

    data_file = registry.get("data_file")
    file_kind = spss_kind(data_file) if isinstance(data_file, (str, os.PathLike)) else None
    if file_kind is None and isinstance(data_file, str) and data_file.lower().endswith(".csv"):
        file_kind = "csv"

    levels = registry.get("levels")
    raw_student = levels.get("student") if isinstance(levels, Mapping) else None
    sample_n = (
        raw_student
        if not isinstance(raw_student, bool)
        and isinstance(raw_student, int)
        and raw_student > 0
        else None
    )

    return DatasetTexts(
        kind=GENERATED,
        display_name=display_name,
        clusters=clusters,
        cluster_id=cluster_id,
        waves=waves,
        file_kind=file_kind,
        sample_n=sample_n,
    )


def texts_for_run(ctx: Any) -> DatasetTexts:
    """Dataset texts for a site that holds the run's context."""
    return texts_for(
        getattr(ctx, "dataset_name", None),
        registry_resolver.registry_for_run(ctx),
    )


def texts_for_dataset(dataset_name: Any, *, output_dir: Any = None) -> DatasetTexts:
    """Dataset texts for a site asked by dataset name."""
    current = registry_resolver.active_for_name(dataset_name, output_dir=output_dir)
    if current is not None:
        return texts_for(current.name, current.content())
    return texts_for(dataset_name)


def substitute(
    source: str,
    text: str,
    dataset_name: Any,
    *,
    output_dir: Any = None,
) -> str:
    """Apply ``GENERATED_RUN_SUBSTITUTIONS`` for ``source`` on a generated run."""
    if not is_generated(dataset_name):
        return text
    entries = GENERATED_RUN_SUBSTITUTIONS.get(source)
    if not entries:
        return text
    texts = texts_for_dataset(dataset_name, output_dir=output_dir)
    ordered = sorted(entries, key=lambda entry: len(entry[0]), reverse=True)
    for old, count, variants in ordered:
        found = text.count(old)
        if found != count:
            raise registry_resolver.RunRegistryError(
                "The text of "
                + source
                + " holds "
                + repr(old[:60])
                + " "
                + str(found)
                + " times, and its words for a run with its own registry were written for "
                + str(count)
                + "; the prompt or skill changed after its words were written."
            )
        if "any" in variants:
            new = variants["any"]
        else:
            cluster_key = texts.clusters
            if cluster_key is None:
                raise registry_resolver.RunRegistryError(
                    "The dataset texts for "
                    + repr(dataset_name)
                    + " have no clusters value."
                )
            if cluster_key not in variants:
                continue
            new = variants[cluster_key]

        def _replace_slot(match: re.Match[str]) -> str:
            slot = match.group(1)
            if slot == "cluster_id":
                if texts.cluster_id is None:
                    raise registry_resolver.RunRegistryError(
                        "The dataset texts for "
                        + repr(dataset_name)
                        + " have no cluster_id."
                    )
                return texts.cluster_id
            if slot == "dataset":
                dataset_label = texts.quoted_name()
                return dataset_label if dataset_label is not None else "the dataset"
            if slot == "sample_n":
                if texts.sample_n is None:
                    raise registry_resolver.RunRegistryError(
                        "The dataset texts for "
                        + repr(dataset_name)
                        + " have no sample_n."
                    )
                return f"{texts.sample_n:,}"
            return json.dumps(list(texts.waves))

        new = _SLOT_RE.sub(_replace_slot, new)
        text = text.replace(old, new)
    return text


#: The source kinds whose texts substitute_fixed may change: the display texts
#: and the figure label (batch 56a-2b). Every other source goes through
#: substitute, which reads the run's registry.
FIXED_SOURCE_KINDS: tuple[str, ...] = ("display:", "phrase:", "figure-label:")


def substitute_fixed(
    source: str,
    text: str,
    dataset_name: Any,
) -> str:
    """Apply fixed ``GENERATED_RUN_SUBSTITUTIONS`` for ``source`` without a registry.

    Only entries whose variants are exactly ``{"any"}`` and whose replacement
    holds no ``{...}`` slot are allowed, so this function never reads a run
    registry and may run on recorded folders after the run finishes. Only the
    display sources (``FIXED_SOURCE_KINDS``) are accepted, for every run, so it
    can never stand in for ``substitute``'s registry check (the builder's change
    after the review's S1).
    """
    if not str(source).startswith(FIXED_SOURCE_KINDS):
        raise registry_resolver.RunRegistryError(
            "The text of "
            + str(source)
            + " is not a display text; its words for a run with its own registry "
            "need the run's registry (use substitute)."
        )
    if not is_generated(dataset_name):
        return text
    entries = GENERATED_RUN_SUBSTITUTIONS.get(source)
    if not entries:
        return text
    ordered = sorted(entries, key=lambda entry: len(entry[0]), reverse=True)
    for _old, _count, variants in ordered:
        if (
            set(variants) != {"any"}
            or not isinstance(variants["any"], str)
            or "{" in variants["any"]
            or "}" in variants["any"]
        ):
            raise registry_resolver.RunRegistryError(
                "The text of "
                + source
                + " has words that need the run's registry (use substitute)."
            )
    for old, count, variants in ordered:
        found = text.count(old)
        if found != count:
            raise registry_resolver.RunRegistryError(
                "The text of "
                + source
                + " holds "
                + repr(old[:60])
                + " "
                + str(found)
                + " times, and its words for a run with its own registry were written for "
                + str(count)
                + "; the prompt or skill changed after its words were written."
            )
        text = text.replace(old, variants["any"])
    return text


def substituted_skill(
    skill: Any,
    dataset_name: Any,
    *,
    output_dir: Any = None,
) -> Any:
    """Return ``skill`` with its body substituted for a generated run, or itself."""
    body = substitute(
        "skill:" + skill.name,
        skill.body,
        dataset_name,
        output_dir=output_dir,
    )
    if body is skill.body:
        return skill
    return dataclasses.replace(skill, body=body)
