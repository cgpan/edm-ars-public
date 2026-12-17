"""
analysis_helpers.py — Deterministic helpers for SHAP, subgroup analysis, and SMOTE.

This module is copied into the Analyst's output directory before code execution,
so LLM-generated code can `import analysis_helpers` without needing src.* access.

IMPORTANT: No imports from src.* — this file must run in an isolated subprocess
or Docker container where only stdlib + scientific Python packages are available.
"""
from __future__ import annotations

import os
import re
from collections.abc import Mapping
from typing import Callable

import matplotlib
matplotlib.use("Agg")  # headless backend; must be set before importing pyplot
import matplotlib.pyplot as plt
import warnings

import numpy as np
import pandas as pd
import shap


# ---------------------------------------------------------------------------
# dtype predicates (version-agnostic)
# ---------------------------------------------------------------------------


def is_categorical_column(col: "pd.Series") -> bool:
    """True for a label column, however this pandas version spells it.

    pandas 3 gave strings a real "str" dtype, so "col.dtype == object" is
    False for a CSV-loaded label column there -- which silently routed
    categorical covariates down the numeric branch. pd.api.types answers
    the question rather than the spelling.
    """
    from pandas.api.types import is_object_dtype, is_string_dtype

    dtype = col.dtype
    return bool(
        is_object_dtype(dtype)
        or is_string_dtype(dtype)
        or isinstance(dtype, pd.CategoricalDtype)
    )


# ---------------------------------------------------------------------------
# Class imbalance / SMOTE
# ---------------------------------------------------------------------------


def apply_smote(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    minority_threshold: float = 0.20,
    random_state: int = 42,
    k_neighbors: int = 5,
    group_ids: np.ndarray | None = None,
) -> tuple[pd.DataFrame, np.ndarray, dict]:
    """Conditionally apply SMOTE to the training set if minority class < threshold.

    Args:
        X_train: Training feature matrix.
        y_train: Training labels (1D array, binary 0/1).
        minority_threshold: Apply SMOTE when minority fraction < this value.
        random_state: Random seed for SMOTE reproducibility.
        k_neighbors: Number of nearest neighbours for SMOTE.
        group_ids: Cluster membership (e.g. school IDs) when a group-aware
            split or CV is in use. **If given, SMOTE is refused.**

    Returns:
        Tuple of ``(X_resampled, y_resampled, metadata)``.
        ``metadata`` contains: ``applied``, ``minority_pct_before``,
        ``minority_pct_after``, ``n_before``, ``n_after``, and ``reason``
        when SMOTE was declined.

    Note:
        SMOTE and group-aware cross-validation are incompatible, and not
        as a coding detail. At an 11% base rate SMOTE oversampled X and y
        to 33,266 rows and the original 18,717 school IDs were then passed
        to a grouped splitter::

            ValueError: Found input variables with inconsistent numbers of
            samples: [33266, 33266, 18717]

        Padding the group vector would be worse than the crash. A
        synthetic row interpolated between two students has no school: any
        label assigned to it is invented, and it would leak that school
        across the train/test boundary the grouped split exists to
        enforce. When grouping is active, prefer class weights, threshold
        tuning and PR-AUC, and say so in the Methods text.
    """
    from imblearn.over_sampling import SMOTE  # local import: sandbox has imblearn

    if group_ids is not None:
        n_groups = len(np.unique(np.asarray(group_ids)))
        return (
            X_train,
            np.asarray(y_train).ravel(),
            {
                "applied": False,
                "reason": (
                    "SMOTE declined: a group-aware split or CV is in use "
                    f"({n_groups} groups). A synthetic row has no cluster "
                    "membership, so there is no honest group label to give "
                    "it, and inventing one would leak a cluster across the "
                    "train/test boundary. Use class weights, threshold "
                    "tuning and PR-AUC for the imbalance instead, and state "
                    "that choice in Methods."
                ),
                "n_before": len(X_train),
                "n_after": len(X_train),
            },
        )

    y_arr = np.asarray(y_train).ravel()
    unique, counts = np.unique(y_arr, return_counts=True)
    class_dist = dict(zip(unique, counts))
    n_total = len(y_arr)

    minority_count = min(counts)
    minority_pct = minority_count / n_total

    metadata: dict = {
        "applied": False,
        "minority_pct_before": round(float(minority_pct), 4),
        "minority_pct_after": round(float(minority_pct), 4),
        "n_before": n_total,
        "n_after": n_total,
        "class_dist_before": {int(k): int(v) for k, v in class_dist.items()},
    }

    if minority_pct >= minority_threshold:
        # Balanced enough — return unchanged
        return X_train, y_arr, metadata

    smote = SMOTE(
        random_state=random_state,
        k_neighbors=k_neighbors,
    )
    X_res, y_res = smote.fit_resample(X_train, y_arr)

    # Preserve DataFrame structure (column names)
    X_res = pd.DataFrame(X_res, columns=X_train.columns)

    unique_after, counts_after = np.unique(y_res, return_counts=True)
    class_dist_after = dict(zip(unique_after, counts_after))
    minority_count_after = min(counts_after)
    n_after = len(y_res)

    metadata["applied"] = True
    metadata["minority_pct_after"] = round(float(minority_count_after / n_after), 4)
    metadata["n_after"] = n_after
    metadata["class_dist_after"] = {int(k): int(v) for k, v in class_dist_after.items()}

    return X_res, y_res, metadata


# ---------------------------------------------------------------------------
# Model quality gate
# ---------------------------------------------------------------------------


def model_quality_gate(
    all_models: dict,
    is_classification: bool,
    auc_floor: float = 0.60,
    r2_floor: float = 0.05,
) -> dict:
    """Assess each model and return a dict of model_name -> gate_result.

    gate_result = {
        "passed": bool,          # True if model passes quality floor
        "metric_name": str,      # "auc" or "r2"
        "metric_value": float,
        "floor": float,
        "shap_eligible": bool,   # True if model passes AND is not StackingEnsemble
    }

    For classification: a model passes if auc >= auc_floor.
    For regression: a model passes if r2 >= r2_floor.
    StackingEnsemble is never SHAP-eligible regardless of metric.

    Models that fail the gate:
    - Should still appear in the model comparison table
    - Must NOT have SHAP analysis run on them
    - Must be flagged in results.json warnings
    """
    results: dict = {}
    for model_name, metrics in all_models.items():
        if is_classification:
            metric_name = "auc"
            metric_value = float(metrics.get("auc", 0.0))
            floor = auc_floor
            passed = metric_value >= floor
        else:
            metric_name = "r2"
            metric_value = float(metrics.get("r2", 0.0))
            floor = r2_floor
            passed = metric_value >= floor

        is_stacking = model_name.lower().replace("_", "").replace(" ", "") in (
            "stackingensemble", "stacking",
        )
        shap_eligible = passed and not is_stacking

        results[model_name] = {
            "passed": passed,
            "metric_name": metric_name,
            "metric_value": round(metric_value, 4),
            "floor": floor,
            "shap_eligible": shap_eligible,
        }

    return results


# ---------------------------------------------------------------------------
# SHAP helpers
# ---------------------------------------------------------------------------


def _normalise_shap_output(vals: object) -> np.ndarray:
    """Normalise any SHAP return type to the positive class's (n, p) matrix.

    SHAP's return type for a binary classifier changed across versions and
    explainer families, and every form below has been observed in this
    project's sandbox (shap 0.46.0, scikit-learn 1.5.2):

    * a list of per-class arrays [class0_vals, class1_vals] -- TreeExplainer
      on a scikit-learn forest in older shap;
    * a numpy array of shape (n, p, 2) -- TreeExplainer on a binary
      scikit-learn forest in shap >= 0.45 (verified in the pinned image:
      shap 0.46.0 returns (60, 5, 2) for a 60-row forest);
    * a numpy array of shape (2, n, p) -- some legacy/multi-output explainers;
    * a shap.Explanation with a .values attribute (which may itself be the
      (n, p, 2) array or a list).

    Only the positive class carries the attribution a binary prediction
    paper writes about, so every branch selects class index 1. Returning the
    raw 3-D array is not an option: downstream code does
    np.abs(vals).mean(axis=0) -> (p, 2), np.argsort -> (p, 2), and then
    indexes a feature-name list with a 2-D array, which raises
    TypeError: only integer scalar arrays can be converted to a scalar index
    (F23; the recorded run error is byte-identical).
    """
    if isinstance(vals, tuple):
        vals = list(vals)
    if isinstance(vals, list):
        if not vals:
            raise ValueError("SHAP returned an empty list of per-class values")
        vals = vals[1] if len(vals) > 1 else vals[0]
    if hasattr(vals, "values"):
        vals = vals.values
    # Explanation.values can itself be a list for multi-output explainers.
    if isinstance(vals, list):
        if not vals:
            raise ValueError("SHAP Explanation carried an empty list of values")
        vals = vals[1] if len(vals) > 1 else vals[0]

    arr = np.asarray(vals, dtype=float)
    if arr.ndim == 3:
        if arr.shape[-1] == 2:
            # Standard shap >= 0.45 binary output: (n, p, 2).
            arr = arr[:, :, 1]
        elif arr.shape[0] == 2:
            # Legacy (2, n, p) orientation.
            arr = arr[1, :, :]
        else:
            raise ValueError(
                "SHAP returned a 3-D array with neither a length-2 class axis "
                f"nor a leading class axis of 2 (shape {arr.shape}). Binary "
                "classification is the only supported case; a multiclass model "
                "must select its class explicitly."
            )
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    if arr.ndim != 2:
        raise ValueError(
            "SHAP values must reduce to a 2-D (n_samples, n_features) array; "
            f"got shape {arr.shape}"
        )
    return arr


def safe_shap_values(explainer: object, X: pd.DataFrame) -> np.ndarray:
    """Call explainer.shap_values(X) and normalise to a single 2D array.

    Certified SHAP entry point. Generated Analyst code must call THIS helper,
    never explainer.shap_values(...) directly: the raw return type for a
    binary scikit-learn forest depends on the shap version (list in older
    shap, (n, p, 2) in shap >= 0.45), and a bare call has already taken the
    whole interpretability analysis down in a released run (F23). The failure
    there was then written into two Limitations sections as the study's "most
    consequential limitation" -- a software bug presented as a property of
    the data.

    Handles, in order:

    * shap.Explanation objects (.values attribute);
    * lists/tuples of per-class arrays (positive class, index 1);
    * (n, p, 2) arrays (positive class, last axis 1);
    * legacy (2, n, p) arrays (index 1);
    * 1-D arrays (one row -> 2-D).

    Args:
        explainer: A fitted SHAP explainer (TreeExplainer, LinearExplainer, etc.).
        X: The sample matrix to explain (same columns as training data).

    Returns:
        2D numpy array of SHAP values, shape (n_samples, n_features).
    """
    # Convert to numpy before calling shap_values to avoid SHAP 0.47 + NumPy 1.26
    # "Multi-dimensional indexing (obj[:, None]) is no longer supported" error
    X_input = X.values if hasattr(X, "values") else np.asarray(X)

    vals = explainer.shap_values(X_input)
    return _normalise_shap_output(vals)


def save_shap_plots(
    shap_vals: np.ndarray,
    X_shap: pd.DataFrame,
    output_dir: str,
) -> list[str]:
    """Save SHAP summary (beeswarm) and bar plots to *output_dir*.

    Args:
        shap_vals: 2D numpy array from :func:`safe_shap_values`.
        X_shap: The sample matrix used to compute shap_vals (same index/columns).
        output_dir: Directory where PNGs are written.

    Returns:
        List of filenames saved (relative, e.g. ``["shap_summary.png", ...]``).
    """
    feature_names = list(X_shap.columns)
    saved: list[str] = []

    # Beeswarm / summary plot
    shap.summary_plot(shap_vals, X_shap, feature_names=feature_names, show=False)
    path = os.path.join(output_dir, "shap_summary.png")
    plt.savefig(path, bbox_inches="tight", dpi=150)
    plt.close()
    saved.append("shap_summary.png")

    # Bar plot (mean |SHAP|)
    shap.summary_plot(
        shap_vals, X_shap, feature_names=feature_names, plot_type="bar", show=False
    )
    path = os.path.join(output_dir, "shap_importance.png")
    plt.savefig(path, bbox_inches="tight", dpi=150)
    plt.close()
    saved.append("shap_importance.png")

    return saved


def save_pdp_plots(
    model: object,
    X_train: pd.DataFrame,
    top_features: list[str],
    output_dir: str,
) -> list[str]:
    """Save partial dependence plots for up to the first 3 features in *top_features*.

    Args:
        model: A fitted sklearn-compatible model.
        X_train: Training feature matrix (used as the background distribution).
        top_features: Feature names ordered by importance (most important first).
        output_dir: Directory where PNGs are written.

    Returns:
        List of filenames saved.
    """
    from sklearn.inspection import PartialDependenceDisplay  # local import: only here

    saved: list[str] = []
    cols = list(X_train.columns)

    for feat in top_features[:3]:
        if feat not in cols:
            continue
        feat_idx = cols.index(feat)
        fig, ax = plt.subplots(figsize=(6, 4))
        try:
            PartialDependenceDisplay.from_estimator(model, X_train, [feat_idx], ax=ax)
            ax.set_title(f"Partial Dependence: {feat}")
        except Exception as exc:  # noqa: BLE001
            ax.set_title(f"PDP unavailable for {feat}: {exc}")

        # Sanitise feature name for use as a filename component
        safe_name = (
            feat.replace("/", "_")
            .replace(" ", "_")
            .replace(",", "")
            .replace("(", "")
            .replace(")", "")
        )
        fname = f"pdp_{safe_name}.png"
        fig.savefig(os.path.join(output_dir, fname), bbox_inches="tight", dpi=150)
        plt.close(fig)
        saved.append(fname)

    return saved


# ---------------------------------------------------------------------------
# Subgroup analysis
# ---------------------------------------------------------------------------


#: Above this many distinct values, a numeric protected attribute is a
#: measurement rather than a set of groups and must be binned.
MAX_SUBGROUP_LEVELS = 12

#: Quantile bins used for a continuous protected attribute. Quintiles match
#: the registry's own X1SESQ5 coding, so the reported bands line up with the
#: composite NCES already publishes.
SUBGROUP_QUANTILES = 5


def _grouping_series(column: "pd.Series") -> tuple["pd.Series", bool]:
    """Return the series to group by, and whether it had to be binned.

    Grouping a continuous protected attribute by raw value gives one group
    per distinct float. X1SES did exactly that in a live run: 3,126 groups
    of one or two students, every one of them skipped for being too small,
    a subgroup table with nothing in it, and a "performance gap > 5%" flag
    computed off the handful of bins that happened to clear the threshold.

    Quantile bins are what the Critic asked for by name after seeing the
    same failure: "using quartile or quintile bins, not raw continuous
    values".
    """
    import pandas as pd  # local import, matching this module's style

    distinct = column.nunique(dropna=True)
    numeric = pd.api.types.is_numeric_dtype(column)
    if not numeric or distinct <= MAX_SUBGROUP_LEVELS:
        return column, False

    try:
        # duplicates="drop": a skewed composite can share bin edges, and
        # raising there would lose the attribute entirely.
        binned = pd.qcut(
            column, SUBGROUP_QUANTILES, duplicates="drop", precision=2
        )
    except (ValueError, TypeError):
        return column, False

    if binned.nunique(dropna=True) < 2:
        return column, False

    # astype(str) alone turns missing values into the literal string "nan",
    # which groupby then treats as a band. A live run reported
    # X1SES="nan" (n=440, AUC 0.651) alongside five real quintiles, as
    # though "missing" were a socioeconomic group -- and fed it to the
    # disparity range. Restore the NaN so groupby drops those rows; the
    # caller reports how many were dropped.
    labels = binned.astype(str)
    labels[binned.isna()] = np.nan
    return labels, True


def _read_protected_csv(path: str) -> pd.DataFrame:
    """Read ``test_protected.csv`` without eating its first data column.

    This used to be ``pd.read_csv(path, index_col=0)`` followed by
    ``reset_index(drop=True)``. The DataEngineer writes the file with
    ``index=False``, so ``index_col=0`` consumed the first *protected
    attribute* as the index and ``reset_index(drop=True)`` then threw it
    away. The column was invariably ``X1SEX``, so every run silently lost
    sex from its fairness analysis and emitted "Subgroup attribute
    'X1SEX' not found in test_protected.csv" -- which two delivered
    papers then reported, four times over, as a *data limitation* of
    HSLS:09. It is not a data fact; it was this line.

    Read positionally, then drop a leading column only if it really is an
    unnamed positional index (pandas names it ``Unnamed: 0``), or if it is
    an unnamed column whose values are exactly ``0..n-1``.
    """
    df = pd.read_csv(path)
    if df.shape[1] < 2:
        return df
    first = df.columns[0]
    if not (isinstance(first, str) and first.startswith("Unnamed:")):
        return df
    col = df[first]
    looks_positional = False
    try:
        looks_positional = bool(
            pd.api.types.is_integer_dtype(col)
            and (col.to_numpy() == np.arange(len(col))).all()
        )
    except Exception:  # noqa: BLE001 - a weird dtype is simply not an index
        looks_positional = False
    return df.drop(columns=[first]) if looks_positional else df


def run_subgroup_analysis(
    model: object,
    test_X: pd.DataFrame,
    test_y: np.ndarray,
    test_protected_path: str,
    subgroup_attrs: list[str],
    is_classification: bool,
    warnings_list: list[str] | None = None,
    cluster_ids: np.ndarray | None = None,
    n_boot: int = 1000,
    random_state: int = 42,
    min_positive: int = 10,
) -> dict:
    """Compute the primary metric per group level for each protected attribute.

    Loads subgroup labels from *test_protected_path* (written by DataEngineer
    before one-hot encoding) rather than trying to reconstruct them from the
    one-hot encoded test_X.

    Each cell keeps its historical metric and n keys and adds n_positive, an
    estimable flag and a 95% bootstrap interval (cluster-aware when
    cluster_ids is given). A classification cell with n_positive <
    min_positive is marked estimable=False and carries no interval: AUC
    precision is governed by the number of positives, not by n (F19). The
    gap warning is computed over estimable cells only, so a cell with one
    positive cannot manufacture a disparity.

    Args:
        model: A fitted sklearn-compatible model.
        test_X: One-hot encoded test feature matrix.
        test_y: True labels / outcomes for the test set (1D numpy array).
        test_protected_path: Path to test_protected.csv (pre-encoding labels).
        subgroup_attrs: List of protected attribute column names (e.g. ["X1SEX"]).
        is_classification: True for AUC; False for RMSE.
        warnings_list: Optional list to append warning strings to.
        cluster_ids: Optional cluster membership for the test rows. When
            given, each subgroup's interval is a cluster bootstrap.
        n_boot: Bootstrap iterations for the per-cell 95% CI (default 1000).
        random_state: Seed for the bootstrap.
        min_positive: Minimum positive cases for a classification cell to be
            estimable (default 10).

    Returns:
        Nested dict: {attr: {group_label: {...}}} where each cell contains
        auc or rmse, n, n_positive, estimable, <metric>_ci_lower,
        <metric>_ci_upper and ci_method. If *test_protected_path* does not
        exist, returns {}.
    """
    from sklearn.metrics import mean_squared_error, roc_auc_score  # local import

    if warnings_list is None:
        warnings_list = []

    results: dict = {}

    if not os.path.exists(test_protected_path):
        warnings_list.append(
            f"test_protected.csv not found at {test_protected_path}; "
            "subgroup analysis skipped."
        )
        return results

    protected = _read_protected_csv(test_protected_path)

    # Both test_X and test_protected were produced by the same train/test split
    # and have matching positional order.  Reset both to 0-based integer index.
    protected = protected.reset_index(drop=True)
    test_X_pos = test_X.reset_index(drop=True)
    test_y_arr = np.asarray(test_y).ravel()

    # Compute predictions once (not per subgroup)
    try:
        if is_classification:
            y_pred_all = model.predict_proba(test_X_pos)[:, 1]
        else:
            y_pred_all = model.predict(test_X_pos).ravel()
    except Exception as exc:  # noqa: BLE001
        warnings_list.append(f"Could not generate predictions for subgroup analysis: {exc}")
        return results

    for attr in subgroup_attrs:
        if attr not in protected.columns:
            # Name the columns that ARE present. The bare form of this
            # message ("not found ... skipping") was transcribed into two
            # delivered papers as a *property of the data* -- "sex was not
            # carried into the protected-attributes file" -- when the file
            # held it all along and a reader bug had eaten it. A pipeline
            # warning about a missing column is a statement about this
            # run, never about the dataset, and it has to say so.
            warnings_list.append(
                f"PIPELINE: subgroup attribute '{attr}' is not a column of "
                f"test_protected.csv (columns present: "
                f"{', '.join(map(str, protected.columns))}); subgroup "
                f"analysis for '{attr}' skipped. This is a limitation of "
                f"this run's data preparation, NOT of the dataset."
            )
            continue

        results[attr] = {}

        grouping, binned = _grouping_series(protected[attr])
        if binned:
            warnings_list.append(
                f"Subgroup attribute '{attr}' is continuous "
                f"({protected[attr].nunique()} distinct values); grouped into "
                f"{grouping.nunique()} quantile bins for subgroup reporting."
            )
        n_missing = int(grouping.isna().sum())
        if n_missing:
            # Never silent: these rows are absent from every band, so the
            # subgroup n's will not sum to the test set and a reader is
            # entitled to know why.
            warnings_list.append(
                f"Subgroup attribute '{attr}': {n_missing} test row(s) have no "
                "value and are excluded from all subgroup bands."
            )

        too_small: list[str] = []
        non_estimable: list[str] = []
        for group_val, group_idx_labels in grouping.groupby(grouping).groups.items():
            # group_idx_labels are index labels in protected (0-based after reset_index)
            pos_idx = np.asarray(group_idx_labels, dtype=int)
            n = len(pos_idx)
            if n < 10:
                # Collected, not appended one-by-one. An unbinned continuous
                # attribute produced 3,126 of these in a single run, which
                # buried the three real warnings and bloated results.json.
                too_small.append(f"{group_val} (n={n})")
                continue

            gy_true = test_y_arr[pos_idx]
            gy_pred = y_pred_all[pos_idx]
            metric_key = "auc" if is_classification else "rmse"
            n_positive = int(np.sum(gy_true == 1)) if is_classification else None
            estimable = n >= 10 and (
                n_positive is None or n_positive >= int(min_positive)
            )
            entry: dict = {
                "n": n,
                "n_positive": n_positive,
                "estimable": bool(estimable),
            }
            try:
                if is_classification:
                    metric_val = float(roc_auc_score(gy_true, gy_pred))
                else:
                    metric_val = float(np.sqrt(mean_squared_error(gy_true, gy_pred)))
                entry[metric_key] = round(metric_val, 4)
            except Exception as exc:  # noqa: BLE001
                warnings_list.append(
                    f"Subgroup {attr}={group_val}: metric computation failed - {exc}"
                )
                continue

            if estimable:
                if is_classification:
                    metric_fn = roc_auc_score
                else:
                    def metric_fn(yt, yp):
                        return float(np.sqrt(mean_squared_error(yt, yp)))

                sub_clusters = None
                if cluster_ids is not None:
                    c_arr = np.asarray(cluster_ids).ravel()
                    if len(c_arr) == len(test_y_arr):
                        sub_clusters = c_arr[pos_idx]
                if sub_clusters is not None:
                    ci = clustered_bootstrap_ci(
                        gy_true, gy_pred, sub_clusters, metric_fn,
                        n_bootstrap=n_boot, random_state=random_state,
                    )
                    entry["ci_method"] = "cluster_bootstrap"
                else:
                    ci = bootstrap_ci(
                        gy_true, gy_pred, metric_fn,
                        n_iter=n_boot, random_state=random_state,
                    )
                    entry["ci_method"] = "bootstrap"
                entry[f"{metric_key}_ci_lower"] = round(float(ci[0]), 4)
                entry[f"{metric_key}_ci_upper"] = round(float(ci[1]), 4)
            else:
                entry[f"{metric_key}_ci_lower"] = None
                entry[f"{metric_key}_ci_upper"] = None
                entry["ci_method"] = None
                non_estimable.append(f"{group_val} (n_positive={n_positive}, n={n})")
            results[attr][str(group_val)] = entry

        if too_small:
            shown = ", ".join(too_small[:5])
            more = f" (+{len(too_small) - 5} more)" if len(too_small) > 5 else ""
            warnings_list.append(
                f"Subgroup {attr}: {len(too_small)} level(s) had fewer than 10 "
                f"samples and were skipped: {shown}{more}."
            )
        if non_estimable:
            shown = ", ".join(non_estimable[:5])
            more = (
                f" (+{len(non_estimable) - 5} more)"
                if len(non_estimable) > 5
                else ""
            )
            warnings_list.append(
                f"Subgroup {attr}: {len(non_estimable)} cell(s) are NOT "
                f"ESTIMABLE (fewer than {int(min_positive)} positive cases) "
                f"and carry no interval; no comparison or prose may rest on "
                f"them: {shown}{more}."
            )

        # Flag gaps > 5 % over ESTIMABLE cells only. A gap driven by a cell
        # with one positive case is a precision artifact, not a disparity
        # (F19: the n=22 cell with AUC .918).
        if results.get(attr):
            metric_key = "auc" if is_classification else "rmse"
            vals = [
                v[metric_key]
                for v in results[attr].values()
                if v.get("estimable", True) and metric_key in v
            ]
            if len(vals) >= 2:
                gap = max(vals) - min(vals)
                if gap > 0.05:
                    warnings_list.append(
                        f"Subgroup performance gap > 5% detected for {attr} "
                        "(estimable cells only): "
                        f"range = [{min(vals):.4f}, {max(vals):.4f}], gap = {gap:.4f}"
                    )

    return results

# ---------------------------------------------------------------------------
# Bootstrap confidence interval
# ---------------------------------------------------------------------------


def bootstrap_ci(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
    n_iter: int = 1000,
    random_state: int = 42,
    **kwargs: object,
) -> tuple[float, float]:
    """Compute a 95% bootstrap confidence interval for a scalar metric.

    Args:
        y_true: True labels / outcomes (1D array).
        y_pred: Predicted scores or values (1D array, same length).
        metric_fn: Callable ``(y_true, y_pred) -> float``.
        n_iter: Number of bootstrap iterations (default 1000).
        random_state: Random seed for reproducibility.

    Returns:
        ``(lower, upper)`` — the 2.5th and 97.5th percentile of bootstrap scores.

    Note:
        ``n_iterations`` is accepted as an alias for ``n_iter``. The
        mandatory skill documenting this helper specified ``n_iterations``
        for months, so Analyst code that followed it faithfully raised
        TypeError and took the entire model battery down with it — twice,
        seven weeks apart, each time leaving ``results.all_models`` empty
        while the manuscript went on to describe comparisons that never
        ran. A plausible synonym should cost a warning, not an analysis.
    """
    if "n_iterations" in kwargs:
        warnings.warn(
            "bootstrap_ci: 'n_iterations' is a deprecated alias for 'n_iter'; "
            "update the caller.",
            RuntimeWarning,
            stacklevel=2,
        )
        n_iter = int(kwargs.pop("n_iterations"))  # type: ignore[arg-type]
    if kwargs:
        raise TypeError(
            f"bootstrap_ci() got unexpected keyword arguments: {sorted(kwargs)}"
        )
    rng = np.random.RandomState(random_state)
    y_true = np.asarray(y_true).ravel()
    y_pred = np.asarray(y_pred).ravel()
    n = len(y_true)
    scores: list[float] = []
    for _ in range(n_iter):
        idx = rng.randint(0, n, n)
        try:
            scores.append(float(metric_fn(y_true[idx], y_pred[idx])))
        except Exception:  # noqa: BLE001
            pass  # skip invalid bootstrap samples (e.g. single-class AUC)
    if not scores:
        return (float("nan"), float("nan"))
    arr = np.array(scores)
    return float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))


# ---------------------------------------------------------------------------
# Sensitivity analysis (high-missingness variables)
# ---------------------------------------------------------------------------


def _find_columns_for_vars(
    columns: list[str],
    raw_vars: list[str],
) -> list[str]:
    """Map raw variable names to one-hot encoded column names.

    A raw variable ``X1RACE`` may appear as ``X1RACE`` (unchanged) or as one-hot
    encoded columns ``X1RACE_2.0``, ``X1RACE_3.0``, etc.  This helper finds all
    columns that either exactly match a raw variable name or start with ``{var}_``.
    """
    matched: list[str] = []
    for var in raw_vars:
        for col in columns:
            if col == var or col.startswith(f"{var}_"):
                matched.append(col)
    return matched


def run_sensitivity_analysis(
    best_model_class: type,
    best_model_params: dict,
    train_X: pd.DataFrame,
    train_y: np.ndarray,
    test_X: pd.DataFrame,
    test_y: np.ndarray,
    high_miss_vars: list[str],
    is_classification: bool,
    random_state: int = 42,
) -> dict:
    """Re-train the best model excluding high-missingness variables and compare metrics.

    Steps:
        1. Identify which columns in train_X/test_X correspond to *high_miss_vars*
           (handles one-hot encoded columns: ``{var}_*``).
        2. Drop those columns from copies of train_X and test_X.
        3. Re-train ``best_model_class(**best_model_params)`` on the reduced training set.
        4. Evaluate on the reduced test set.
        5. Compare: did the primary metric change by > 5%?

    Args:
        best_model_class: The class of the best individual model (e.g. ``XGBClassifier``).
        best_model_params: ``model.get_params()`` dict from the best model.
        train_X: Full training feature matrix.
        train_y: Training labels / outcomes.
        test_X: Full test feature matrix.
        test_y: Test labels / outcomes.
        high_miss_vars: Raw variable names with > 20% missingness.
        is_classification: True for AUC, False for RMSE/R².
        random_state: Random seed (injected into model params if applicable).

    Returns:
        Dict with keys: ``excluded_variables``, ``n_columns_dropped``,
        ``full_model_metric``, ``reduced_model_metric``, ``metric_name``,
        ``metric_change_pct``, ``significant_change``, ``full_model_top5``,
        ``reduced_model_top5``, ``top5_overlap``, ``conclusion``.
    """
    from sklearn.metrics import mean_squared_error, r2_score, roc_auc_score

    train_y = np.asarray(train_y).ravel()
    test_y = np.asarray(test_y).ravel()

    # Handle empty high_miss_vars
    if not high_miss_vars:
        return {
            "excluded_variables": [],
            "n_columns_dropped": 0,
            "full_model_metric": None,
            "reduced_model_metric": None,
            "metric_name": "AUC" if is_classification else "RMSE",
            "metric_change_pct": 0.0,
            "significant_change": False,
            "full_model_top5": [],
            "reduced_model_top5": [],
            "top5_overlap": None,
            "conclusion": "No high-missingness variables to exclude.",
        }

    all_cols = list(train_X.columns)
    cols_to_drop = _find_columns_for_vars(all_cols, high_miss_vars)

    if not cols_to_drop:
        return {
            "excluded_variables": high_miss_vars,
            "n_columns_dropped": 0,
            "full_model_metric": None,
            "reduced_model_metric": None,
            "metric_name": "AUC" if is_classification else "RMSE",
            "metric_change_pct": 0.0,
            "significant_change": False,
            "full_model_top5": [],
            "reduced_model_top5": [],
            "top5_overlap": None,
            "conclusion": (
                "High-missingness variables were not found in the encoded feature "
                "matrix (may have been excluded earlier)."
            ),
        }

    remaining_cols = [c for c in all_cols if c not in cols_to_drop]
    if len(remaining_cols) == 0:
        return {
            "excluded_variables": high_miss_vars,
            "n_columns_dropped": len(cols_to_drop),
            "full_model_metric": None,
            "reduced_model_metric": None,
            "metric_name": "AUC" if is_classification else "RMSE",
            "metric_change_pct": 0.0,
            "significant_change": False,
            "full_model_top5": [],
            "reduced_model_top5": [],
            "top5_overlap": None,
            "conclusion": "All columns would be dropped — sensitivity analysis not possible.",
        }

    train_X_reduced = train_X[remaining_cols].copy()
    test_X_reduced = test_X[remaining_cols].copy()

    # Evaluate the FULL model on test set
    params = dict(best_model_params)
    if "random_state" in params:
        params["random_state"] = random_state

    full_model = best_model_class(**params)
    full_model.fit(train_X, train_y)

    reduced_model = best_model_class(**params)
    reduced_model.fit(train_X_reduced, train_y)

    if is_classification:
        metric_name = "AUC"
        full_preds = full_model.predict_proba(test_X)[:, 1]
        reduced_preds = reduced_model.predict_proba(test_X_reduced)[:, 1]
        full_metric = float(roc_auc_score(test_y, full_preds))
        reduced_metric = float(roc_auc_score(test_y, reduced_preds))
    else:
        metric_name = "RMSE"
        full_preds = full_model.predict(test_X).ravel()
        reduced_preds = reduced_model.predict(test_X_reduced).ravel()
        full_metric = float(np.sqrt(mean_squared_error(test_y, full_preds)))
        reduced_metric = float(np.sqrt(mean_squared_error(test_y, reduced_preds)))

    if full_metric != 0:
        change_pct = round((reduced_metric - full_metric) / abs(full_metric) * 100, 2)
    else:
        change_pct = 0.0

    significant_change = abs(change_pct) > 5.0

    # SHAP on both models for top-5 comparison (best-effort)
    full_top5: list[str] = []
    reduced_top5: list[str] = []
    top5_overlap: int | None = None

    try:
        import shap

        # Full model SHAP
        if hasattr(full_model, "feature_importances_"):
            explainer_full = shap.TreeExplainer(full_model)
        else:
            explainer_full = shap.LinearExplainer(full_model, train_X)
        sv_full = safe_shap_values(explainer_full, test_X)
        mean_abs_full = np.abs(sv_full).mean(axis=0)
        full_top5 = [all_cols[i] for i in np.argsort(mean_abs_full)[::-1][:5]]

        # Reduced model SHAP
        if hasattr(reduced_model, "feature_importances_"):
            explainer_red = shap.TreeExplainer(reduced_model)
        else:
            explainer_red = shap.LinearExplainer(reduced_model, train_X_reduced)
        sv_red = safe_shap_values(explainer_red, test_X_reduced)
        mean_abs_red = np.abs(sv_red).mean(axis=0)
        reduced_top5 = [remaining_cols[i] for i in np.argsort(mean_abs_red)[::-1][:5]]

        top5_overlap = len(set(full_top5) & set(reduced_top5))
    except Exception:  # noqa: BLE001
        pass  # SHAP is best-effort

    # Conclusion
    if not significant_change:
        conclusion = (
            "Results are robust to exclusion of high-missingness variables. "
            f"Primary metric changed by {change_pct:+.1f}% (within 5% threshold)."
        )
    else:
        conclusion = (
            f"Excluding high-missingness variables changed the primary metric by "
            f"{change_pct:+.1f}% (exceeds 5% threshold). Findings may be sensitive "
            "to imputation of high-missingness predictors."
        )

    return {
        "excluded_variables": high_miss_vars,
        "n_columns_dropped": len(cols_to_drop),
        "full_model_metric": round(full_metric, 4),
        "reduced_model_metric": round(reduced_metric, 4),
        "metric_name": metric_name,
        "metric_change_pct": change_pct,
        "significant_change": significant_change,
        "full_model_top5": full_top5,
        "reduced_model_top5": reduced_top5,
        "top5_overlap": top5_overlap,
        "conclusion": conclusion,
    }


# ---------------------------------------------------------------------------
# School cluster reconstruction
# ---------------------------------------------------------------------------

_DEFAULT_FINGERPRINT_VARS: list[str] = [
    "X1SCHOOLCLI",
    "X1COUPERTEA",
    "X1COUPERCOU",
    "X1COUPERPRI",
    "X1CONTROL",
    "X1LOCALE",
    "X1REGION",
]


_UNSET_EXPECTED_SCHOOLS = object()
_GENERATED_DATASET_RE = re.compile(r"^gen_[a-z0-9_]{1,60}$")


def reconstruct_school_ids(
    df: pd.DataFrame,
    fingerprint_vars: list[str] | None = None,
    validate: bool = True,
    expected_n_schools: int | None = _UNSET_EXPECTED_SCHOOLS,  # type: ignore[assignment]
    tolerance: float = 0.15,
    dataset_name: str | None = None,
) -> tuple[pd.Series, dict]:
    """Reconstruct pseudo-school-IDs by grouping students with identical school-level variables.

    School-level variables in HSLS:09 (X1SCHOOLCLI, X1COUPERTEA, etc.) are continuous scales
    that are identical for all students within the same school.  Grouping on these variables
    reconstructs the nested structure without needing the suppressed SCH_ID.

    Args:
        df: Student-level DataFrame containing school-level columns.
        fingerprint_vars: Columns to use as the school fingerprint.  If None, uses the
            default list of 7 HSLS:09 school-level variables (or an empty list for a
            generated dataset ``gen_...``).
        validate: If True, run validation checks on reconstructed clusters.
        expected_n_schools: Expected number of schools (defaults to 944 for HSLS:09,
            or None for a generated dataset ``gen_...``).
        tolerance: Acceptable deviation from expected_n_schools (default 15%).
        dataset_name: Optional dataset name; generated names (``gen_...``) suppress
            HSLS-specific defaults and wording.

    Returns:
        Tuple of (school_ids Series, metadata dict).
    """
    is_gen = isinstance(dataset_name, str) and bool(
        _GENERATED_DATASET_RE.fullmatch(dataset_name)
    )
    if expected_n_schools is _UNSET_EXPECTED_SCHOOLS:
        resolved_expected: int | None = None if is_gen else 944
    else:
        resolved_expected = expected_n_schools

    if fingerprint_vars is None:
        fingerprint_vars = [] if is_gen else list(_DEFAULT_FINGERPRINT_VARS)

    # Determine which vars are actually present
    vars_used: list[str] = [v for v in fingerprint_vars if v in df.columns]
    vars_missing: list[str] = [v for v in fingerprint_vars if v not in df.columns]

    warnings: list[str] = []
    if vars_missing:
        warnings.append(
            f"Fingerprint variables not found in DataFrame: {vars_missing}. "
            "Using remaining variables for reconstruction."
        )

    if not vars_used:
        # No fingerprint vars at all — assign everyone to -1
        school_ids = pd.Series(-1, index=df.index, dtype=int)
        return school_ids, {
            "n_clusters": 0,
            "expected_n_schools": resolved_expected,
            "cluster_size_mean": 0.0,
            "cluster_size_median": 0.0,
            "cluster_size_min": 0,
            "cluster_size_max": 0,
            "fingerprint_vars_used": [],
            "fingerprint_vars_missing": vars_missing,
            "validation_passed": False,
            "validation_warnings": ["No fingerprint variables available for reconstruction."],
        }

    fp = df[vars_used]

    # Rows where ALL fingerprint vars are NaN → unassigned (-1)
    all_nan_mask = fp.isna().all(axis=1)

    # Build a tuple key for grouping (NaN-safe: convert to string repr)
    # We convert each row to a tuple of values; rows with identical tuples are same school.
    # For NaN handling: we use fillna with a sentinel so NaN == NaN within a column.
    fp_filled = fp.copy()
    for col in vars_used:
        fp_filled[col] = fp_filled[col].astype(str)

    group_keys = fp_filled.apply(tuple, axis=1)

    # Assign integer IDs via factorize
    codes, _uniques = pd.factorize(group_keys, sort=False)
    school_ids = pd.Series(codes, index=df.index, dtype=int)

    # Mark all-NaN rows as -1
    school_ids.loc[all_nan_mask] = -1

    # Compute cluster stats (excluding unassigned)
    assigned_mask = school_ids >= 0
    assigned_ids = school_ids[assigned_mask]

    if len(assigned_ids) == 0:
        n_clusters = 0
        sizes = pd.Series(dtype=int)
    else:
        sizes = assigned_ids.value_counts()
        n_clusters = len(sizes)

    validation_note = (
        (
            "Clusters were reconstructed from fingerprint variables and cannot "
            "be verified against ground-truth cluster membership. Claims of "
            "generalisation to unseen clusters are provisional on the "
            "reconstruction approximating true clustering."
        )
        if is_gen
        else (
            "School identifiers are suppressed in the public-use file, so "
            "this reconstruction cannot be verified against true school "
            "membership. Claims of generalisation to unseen schools are "
            "provisional on the reconstruction approximating it."
        )
    )

    meta: dict = {
        "n_clusters": n_clusters,
        "expected_n_schools": resolved_expected,
        "cluster_size_mean": round(float(sizes.mean()), 1) if len(sizes) > 0 else 0.0,
        "cluster_size_median": round(float(sizes.median()), 1) if len(sizes) > 0 else 0.0,
        "cluster_size_min": int(sizes.min()) if len(sizes) > 0 else 0,
        "cluster_size_max": int(sizes.max()) if len(sizes) > 0 else 0,
        # A10. The decisive credibility number, and the one nobody was
        # reporting. Reviewers called this reconstruction "not credible as
        # described" in four of five papers. A run recovered clusters of
        # which ~80% held a single student -- a "school-aware" split over
        # mostly-singleton clusters is close to a random split, and the
        # design claim it supports is close to empty. Cluster counts and
        # means hide that completely; the singleton share does not.
        "singleton_cluster_pct": (
            round(100.0 * float((sizes == 1).sum()) / len(sizes), 1)
            if len(sizes) > 0 else 0.0
        ),
        "n_clusters_vs_expected_ratio": (
            round(n_clusters / resolved_expected, 2)
            if resolved_expected is not None and resolved_expected > 0
            else None
        ),
        # Stated once, in the artifact, so a Writer cannot omit it by
        # accident: SCH_ID is suppressed, so there is nothing to check
        # the reconstruction against.
        "validated_against_ground_truth": False,
        "validation_note": validation_note,
        "fingerprint_vars_used": vars_used,
        "fingerprint_vars_missing": vars_missing,
        "validation_passed": True,
        "validation_warnings": list(warnings),
    }

    if validate and n_clusters > 0:
        # (a) n_clusters within tolerance of expected
        if resolved_expected is not None and resolved_expected > 0:
            deviation = abs(n_clusters - resolved_expected) / resolved_expected
            if deviation >= tolerance:
                meta["validation_warnings"].append(
                    f"Reconstructed {n_clusters} clusters vs {resolved_expected} expected "
                    f"(deviation={deviation:.1%}, tolerance={tolerance:.0%})."
                )
                meta["validation_passed"] = False

        # (b) No single cluster > 5% of total
        total_n = len(df)
        max_pct = int(sizes.max()) / total_n if total_n > 0 else 0.0
        if max_pct > 0.05:
            meta["validation_warnings"].append(
                f"Largest cluster contains {sizes.max()} students "
                f"({max_pct:.1%} of total) — possible school-fingerprint collision."
            )

        # (c) > 10% unassigned
        n_unassigned = int(all_nan_mask.sum())
        unassigned_pct = n_unassigned / total_n if total_n > 0 else 0.0
        if unassigned_pct > 0.10:
            meta["validation_warnings"].append(
                f"{n_unassigned} students ({unassigned_pct:.1%}) have all fingerprint "
                "variables missing and could not be assigned to a school cluster."
            )

    return school_ids, meta


# ---------------------------------------------------------------------------
# Group-aware (school-aware) train/test split
# ---------------------------------------------------------------------------


def grouped_train_test_split(
    df: pd.DataFrame,
    y: "pd.Series | np.ndarray",
    groups: "pd.Series | np.ndarray",
    test_size: float = 0.2,
    stratify: bool = False,
    random_state: int = 42,
) -> "tuple[np.ndarray, np.ndarray, dict]":
    """Split data into train/test sets respecting group (school) boundaries.

    Ensures that **no group (school) appears in both train and test sets**,
    preventing information leakage through shared school-level features.

    Parameters
    ----------
    df : pd.DataFrame
        The analytic DataFrame (used only for its length / index).
    y : array-like
        Outcome variable.  Used for stratification when *stratify=True*.
    groups : array-like
        Group labels (pseudo_school_id).  Students with ``groups == -1``
        (unassigned) are each given a unique synthetic ID so they split
        individually — they share no school information.
    test_size : float
        Target proportion of the dataset to include in the test split.
        Actual proportion may vary slightly due to group granularity.
    stratify : bool
        If *True* (classification tasks), use ``StratifiedGroupKFold`` to
        preserve approximate class balance.  If *False* (regression), use
        ``GroupShuffleSplit``.
    random_state : int
        Seed for reproducibility.

    Returns
    -------
    train_indices : np.ndarray
        Positional indices (iloc-style) for the training set.
    test_indices : np.ndarray
        Positional indices (iloc-style) for the test set.
    meta : dict
        Split metadata including method used, counts, and group overlap
        (should always be 0).
    """
    from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold

    n = len(df)
    y_arr = np.asarray(y)
    groups_arr = np.asarray(groups, dtype=np.int64 if np.issubdtype(np.asarray(groups).dtype, np.integer) else np.float64)

    # --- handle unassigned students (group == -1) -------------------------
    # Give each a unique negative ID so they act as singleton groups.
    unassigned_mask = groups_arr == -1
    n_unassigned = int(unassigned_mask.sum())
    if n_unassigned > 0:
        # Synthetic IDs: -2, -3, -4, …
        synthetic_ids = np.arange(-2, -2 - n_unassigned, -1)
        groups_arr = groups_arr.copy()
        groups_arr[unassigned_mask] = synthetic_ids

    # Ensure integer type after potential float conversion
    groups_arr = groups_arr.astype(np.int64)

    # --- perform the split -------------------------------------------------
    if stratify:
        # StratifiedGroupKFold with n_splits ≈ 1/test_size ensures each fold
        # is ~test_size of the data.  We take the first fold as the test set.
        n_splits = max(2, round(1.0 / test_size))
        sgkf = StratifiedGroupKFold(
            n_splits=n_splits, shuffle=True, random_state=random_state,
        )
        # Take the first split (fold 0 = test)
        train_idx, test_idx = next(sgkf.split(df, y_arr, groups_arr))
        method = "StratifiedGroupKFold"
    else:
        gss = GroupShuffleSplit(
            n_splits=1, test_size=test_size, random_state=random_state,
        )
        train_idx, test_idx = next(gss.split(df, y_arr, groups_arr))
        method = "GroupShuffleSplit"

    # --- validation --------------------------------------------------------
    train_groups = set(groups_arr[train_idx])
    test_groups = set(groups_arr[test_idx])
    # Only count overlap among real school IDs (>= 0)
    real_train = {g for g in train_groups if g >= 0}
    real_test = {g for g in test_groups if g >= 0}
    group_overlap = len(real_train & real_test)

    test_fraction = len(test_idx) / n if n > 0 else 0.0

    # Count unassigned in each split
    n_unassigned_train = int(np.sum(unassigned_mask[train_idx]))
    n_unassigned_test = int(np.sum(unassigned_mask[test_idx]))

    meta = {
        "split_method": method,
        "n_train": int(len(train_idx)),
        "n_test": int(len(test_idx)),
        "test_fraction": round(test_fraction, 4),
        "n_groups_train": len(real_train),
        "n_groups_test": len(real_test),
        "n_unassigned_train": n_unassigned_train,
        "n_unassigned_test": n_unassigned_test,
        "group_overlap": group_overlap,
    }

    return np.asarray(train_idx), np.asarray(test_idx), meta


# ---------------------------------------------------------------------------
# Clustered bootstrap confidence interval
# ---------------------------------------------------------------------------


def clustered_bootstrap_ci(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    cluster_ids: np.ndarray,
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
    n_bootstrap: int = 1000,
    ci_level: float = 0.95,
    random_state: int = 42,
) -> tuple[float, float]:
    """Compute confidence intervals using cluster-level bootstrap resampling.

    Instead of resampling individual observations (which ignores within-cluster correlation),
    this function resamples ENTIRE CLUSTERS with replacement, then computes the metric on
    all observations within the resampled clusters.

    Args:
        y_true: True labels/values.
        y_pred: Predicted probabilities or values.
        cluster_ids: Array of cluster (school) IDs aligned with y_true/y_pred.
        metric_fn: Metric function ``(y_true, y_pred) -> float``.
        n_bootstrap: Number of bootstrap iterations.
        ci_level: Confidence level (default 0.95).
        random_state: Random seed.

    Returns:
        Tuple of (ci_lower, ci_upper).
    """
    rng = np.random.RandomState(random_state)
    y_true = np.asarray(y_true).ravel()
    y_pred = np.asarray(y_pred).ravel()
    cluster_ids = np.asarray(cluster_ids).ravel()

    # Exclude unassigned students (cluster_id == -1)
    valid_mask = cluster_ids >= 0
    y_true = y_true[valid_mask]
    y_pred = y_pred[valid_mask]
    cluster_ids = cluster_ids[valid_mask]

    unique_clusters = np.unique(cluster_ids)
    n_clusters = len(unique_clusters)

    if n_clusters == 0:
        return (float("nan"), float("nan"))

    # Pre-compute index arrays per cluster for efficiency
    cluster_indices: dict[int, np.ndarray] = {}
    for cid in unique_clusters:
        cluster_indices[int(cid)] = np.where(cluster_ids == cid)[0]

    alpha = 1.0 - ci_level
    scores: list[float] = []

    for _ in range(n_bootstrap):
        # Resample cluster IDs with replacement
        sampled_cids = rng.choice(unique_clusters, size=n_clusters, replace=True)

        # Collect all observation indices for resampled clusters
        idx_parts: list[np.ndarray] = []
        for cid in sampled_cids:
            idx_parts.append(cluster_indices[int(cid)])
        boot_idx = np.concatenate(idx_parts)

        try:
            scores.append(float(metric_fn(y_true[boot_idx], y_pred[boot_idx])))
        except Exception:  # noqa: BLE001
            pass  # skip invalid bootstrap samples (e.g. single-class AUC)

    if not scores:
        return (float("nan"), float("nan"))

    arr = np.array(scores)
    return (
        float(np.percentile(arr, 100 * alpha / 2)),
        float(np.percentile(arr, 100 * (1 - alpha / 2))),
    )


# ---------------------------------------------------------------------------
# Intraclass correlation coefficient (ICC)
# ---------------------------------------------------------------------------


def compute_icc(
    y: np.ndarray,
    cluster_ids: np.ndarray,
) -> dict:
    """Compute the intraclass correlation coefficient (ICC) for a continuous or binary outcome.

    Uses one-way random effects ANOVA decomposition:
    - MSB = mean square between clusters
    - MSW = mean square within clusters
    - ICC = (MSB - MSW) / (MSB + (n0 - 1) * MSW)
      where n0 is the harmonic-mean cluster size for unbalanced designs.

    Args:
        y: Outcome values (continuous or binary 0/1).
        cluster_ids: Array of cluster IDs aligned with y.

    Returns:
        Dict with keys: icc, msb, msw, n_clusters, avg_cluster_size, interpretation.
    """
    y = np.asarray(y, dtype=float).ravel()
    cluster_ids = np.asarray(cluster_ids).ravel()

    # Exclude unassigned (cluster_id == -1)
    valid_mask = cluster_ids >= 0
    y = y[valid_mask]
    cluster_ids = cluster_ids[valid_mask]

    unique_clusters = np.unique(cluster_ids)
    k = len(unique_clusters)  # number of clusters

    if k <= 1:
        return {
            "icc": 0.0,
            "msb": 0.0,
            "msw": 0.0,
            "n_clusters": k,
            "avg_cluster_size": float(len(y)) if k == 1 else 0.0,
            "interpretation": "negligible",
        }

    n_total = len(y)
    grand_mean = np.mean(y)

    # Compute SS_between and SS_within
    ss_between = 0.0
    ss_within = 0.0
    cluster_sizes: list[int] = []

    for cid in unique_clusters:
        mask = cluster_ids == cid
        y_cluster = y[mask]
        n_j = len(y_cluster)
        cluster_sizes.append(n_j)
        cluster_mean = np.mean(y_cluster)
        ss_between += n_j * (cluster_mean - grand_mean) ** 2
        ss_within += np.sum((y_cluster - cluster_mean) ** 2)

    msb = ss_between / (k - 1)
    msw = ss_within / (n_total - k) if n_total > k else 0.0

    # Harmonic mean of cluster sizes (n0)
    sizes_arr = np.array(cluster_sizes, dtype=float)
    n0 = float(k / np.sum(1.0 / sizes_arr)) if np.all(sizes_arr > 0) else np.mean(sizes_arr)

    # ICC formula
    denom = msb + (n0 - 1) * msw
    if denom <= 0:
        icc_val = 0.0
    else:
        icc_val = (msb - msw) / denom

    # Clamp to [0, 1] — negative ICC values are possible but conventionally set to 0
    icc_val = max(0.0, min(1.0, icc_val))

    # Interpretation
    if icc_val < 0.05:
        interp = "negligible"
    elif icc_val < 0.15:
        interp = "small"
    elif icc_val < 0.30:
        interp = "moderate"
    else:
        interp = "large"

    return {
        "icc": round(icc_val, 4),
        "msb": round(msb, 4),
        "msw": round(msw, 4),
        "n_clusters": k,
        "avg_cluster_size": round(n0, 1),
        "interpretation": interp,
    }


def _resolve_vector(df, spec, parameter_name):
    """Resolve a column name OR an aligned array to a 1-D numpy array.

    The ITR helpers originally took column NAMES (treatment_col, outcome_col)
    and indexed df with them. Generated code reasonably read the parameter
    names as vector slots and passed arrays: the helper then ran df[array],
    raised None of [Index([...])] are in the [columns], and -- in the released
    ITR run -- both M6 and M7 crashed while a default "no meaningful targeting
    rule" object was recorded as if a tree had been learned. A parameter that
    is called treatment_col must accept the column, but refusing an aligned
    vector buys nothing: the array is unambiguous as long as its length
    matches df. Accept both, validate loudly, and never fall through to a
    pandas column lookup with arbitrary values.
    """
    import numpy as np

    if isinstance(spec, str):
        if spec not in df.columns:
            raise KeyError(
                f"{parameter_name}={spec!r} is not a column of df. Pass the "
                "column name or an aligned 1-D array."
            )
        return np.asarray(df[spec]).ravel()
    arr = np.asarray(spec).ravel()
    if len(arr) != len(df):
        raise ValueError(
            f"{parameter_name} has length {len(arr)} but df has {len(df)} rows"
        )
    return arr


# ---------------------------------------------------------------------------
# V3.1 Arc R (R3-followup) - deterministic ITR helpers (M6 + M7)
# ---------------------------------------------------------------------------
# The synthetic gate (scripts/itr_synthetic_gate.py) certified these
# recipes; R3's live run showed LLM re-implementations deviate
# (F-R3-M6-SCALE-DEGENERATE-RULE, F-R3-M7-CI-INCONSISTENT). Generated
# code must CALL these instead of re-implementing (per the M6/M7
# skills).

def itr_dr_pseudo_outcomes(df, treatment_col, outcome_col, adjustment_cols,
                           groups=None, n_folds=5, random_state=42):
    """Cross-fitted doubly-robust pseudo-outcomes (M6 recipe)."""
    import numpy as np
    from sklearn.ensemble import GradientBoostingRegressor
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold, KFold

    X = df[adjustment_cols].astype(float).to_numpy()
    t = _resolve_vector(df, treatment_col, "treatment_col").astype(float)
    y = _resolve_vector(df, outcome_col, "outcome_col").astype(float)
    gamma = np.zeros(len(df))
    if groups is not None:
        splits = GroupKFold(n_splits=n_folds).split(X, t, groups=np.asarray(groups))
    else:
        splits = KFold(n_splits=n_folds, shuffle=True,
                       random_state=random_state).split(X)
    for tr, te in splits:
        ps = LogisticRegression(max_iter=1000).fit(X[tr], t[tr])
        e = np.clip(ps.predict_proba(X[te])[:, 1], 0.02, 0.98)
        m1 = GradientBoostingRegressor(random_state=random_state).fit(
            X[tr][t[tr] == 1], y[tr][t[tr] == 1])
        m0 = GradientBoostingRegressor(random_state=random_state).fit(
            X[tr][t[tr] == 0], y[tr][t[tr] == 0])
        mu1, mu0 = m1.predict(X[te]), m0.predict(X[te])
        tt, yy = t[te], y[te]
        gamma[te] = (mu1 - mu0 + tt * (yy - mu1) / e
                     - (1 - tt) * (yy - mu0) / (1 - e))
    return gamma


def itr_learn_policy_tree(df, gamma, rule_covariate_cols,
                          max_depth=2, min_samples_leaf=200, random_state=42):
    """M6: shallow policy tree on RULE covariates.

    Returns (tree, rule_text, share_treated, rule_covariates_used). Raises
    ValueError on a degenerate rule (share outside [0.02, 0.98]) so callers
    must report the no-meaningful-rule case honestly
    (F-R3-M6-SCALE-DEGENERATE-RULE guard).

    Phase 1i section 3 (K8): the returned rule_covariates_used is the list of
    covariates the fitted tree ACTUALLY splits on, read from the tree's own
    feature array (sklearn stores -1 for a leaf). The recorded ITR cell walked
    tree.tree_ itself, tested node.feature >= 0 on numpy arrays and crashed
    with 'truth value ... ambiguous'; it then reported the offered covariates
    instead of the used ones. The helper now supplies both facts, so generated
    code never has to inspect the tree's internals (and the M6 skill and the
    ITR Critic ask for what this function returns).
    """
    import numpy as np
    from sklearn.tree import DecisionTreeClassifier, export_text

    rule_covariate_cols = [str(column) for column in (rule_covariate_cols or [])]
    feats = df[rule_covariate_cols].astype(float).to_numpy()
    tree = DecisionTreeClassifier(max_depth=max_depth,
                                  min_samples_leaf=min_samples_leaf,
                                  random_state=random_state)
    tree.fit(feats, (gamma > 0).astype(int), sample_weight=np.abs(gamma))
    share = float(tree.predict(feats).mean())
    rule_text = export_text(tree, feature_names=list(rule_covariate_cols))
    rule_covariates_used: list = []
    for feature_index in np.asarray(tree.tree_.feature).ravel():
        index = int(feature_index)
        if index >= 0 and rule_covariate_cols[index] not in rule_covariates_used:
            rule_covariates_used.append(rule_covariate_cols[index])
    if not (0.02 <= share <= 0.98):
        raise ValueError(
            "degenerate policy rule: share_treated={:.3f}; report "
            "'no meaningful targeting rule' per the M6 skill instead of "
            "shipping a treat-all/none rule".format(share))
    return tree, rule_text, share, rule_covariates_used


# ---------------------------------------------------------------------------
# The fix trial (2026-11-11): the subgroup rows of the policy-value evaluation
# ---------------------------------------------------------------------------
# estimates.M7.subgroup_value_parity had no helper: generated code wrote it by
# its own recipe. Of the eight recorded 1j treatment-rule runs two left it
# empty (round 94: both papers blocked on the missing subgroup table), and
# three printed "subgroup policy values" of .03 to .20 beside an overall
# policy value of .79 to .97 (two of the three on the test split's rows
# alone). The policy-value helper below now computes the rows itself, from the
# cross-fitted scores its policy value is the mean of, and keeps them in a
# record beside the run's analysis frame. The host's contract
# (src.itr_contract) puts them into the result when the recorded M7 is this
# helper's fit. The helper's return value is unchanged, and so is every number
# in it.
#
# An attribute gets rows only when the frame says without doubt which level a
# row has. Anything else is skipped with its reason, never guessed.

#: The helper's record of its policy-value calls, written in the run folder.
ITR_POLICY_VALUE_RECORD = "itr_policy_value_record.json"
#: The run's frame record: its presence is what marks a folder as a run folder.
ITR_FRAME_RECORD = "analysis_frame.json"
#: The pipeline's protected-attribute file; its header names the attributes.
ITR_PROTECTED_FILE = "test_protected.csv"
#: An attribute with more distinct values than this is not a set of levels.
ITR_SUBGROUP_MAX_LEVELS = 12
#: A level with fewer rows than this gets no row (a doubly-robust mean of a
#: handful of rows is not bounded and can leave the 0-1 range).
ITR_SUBGROUP_MIN_ROWS = 30
#: A level whose rows come from fewer clusters than this gets no interval (a
#: cluster bootstrap of one or two clusters has no spread to show).
ITR_SUBGROUP_MIN_CLUSTERS = 10
#: An attribute is skipped when more than this share of rows has no level.
ITR_SUBGROUP_MAX_UNLABELLED_SHARE = 0.10
#: A column is an indicator when at least this share of its values is 0 or 1.
ITR_INDICATOR_MIN_EXACT_SHARE = 0.90
#: The record keeps this many calls, newest last.
ITR_POLICY_VALUE_RECORD_CALLS = 50
#: The key of the frame record under which the host lists the dataset's
#: protected attributes (src.causal_frame, from the dataset adapter's
#: get_protected_attributes). Those names are candidates in every run. The
#: protected-attribute file, which each cycle of the data-preparation code
#: writes anew, can add a name and cannot remove one (in round 95 its last
#: cycle named two scores and neither sex nor race).
ITR_FRAME_ATTRIBUTES_KEY = "protected_attributes"
#: The data report. The host writes value_labels into it: for each variable
#: of the spec, the values of the extract's column with their counts, the
#: most common ITR_VALUE_LABELS_KEPT of them.
ITR_DATA_REPORT = "data_report.json"
ITR_VALUE_LABELS_KEPT = 10
ITR_VALUE_LABELS_MISSING = "<NA>"
#: The fix trial (2026-11-13). A level whose name is a code for "no value" is
#: not a subgroup: a row that carries it has no recorded level, like a row with
#: no indicator set. In dev round 97 the frame of x1mtheff_itr coded missing
#: race as a level named MISSING and the paper's table printed a race row with
#: that name for 696 students, while ho_itr_apmath_college, whose frame left
#: the same students without a level, said they are in no row. Compared after
#: stripping spaces and lowering the case. The names are the DIF helper's
#: (DIF_MISSING_GROUP_LABELS) without "none", and the data report's own code
#: (ITR_VALUE_LABELS_MISSING): "None" can be a real level's name (no
#: disability, no programme), and taking it for no value would remove that
#: level, or the whole attribute when it is common.
ITR_NO_LEVEL_NAMES = ("missing", "nan", "<na>", "")
#: The two sources of an attribute's level names, as a refusal names them.
ITR_FILE_SOURCE = "the protected file"
ITR_HOST_SOURCE = "the data report"


def _itr_run_dir():
    """The run folder: where the frame record is, beside this module or in the
    working directory. None anywhere else, so nothing is written outside a run."""
    for folder in (os.path.dirname(os.path.abspath(__file__)), os.getcwd()):
        if os.path.isfile(os.path.join(folder, ITR_FRAME_RECORD)):
            return folder
    return None


def _itr_listed_attributes(run_dir):
    """The dataset's protected attributes, as the host lists them in the frame record."""
    import json

    try:
        with open(os.path.join(run_dir, ITR_FRAME_RECORD), encoding="utf-8") as handle:
            record = json.load(handle)
    except (OSError, ValueError):
        return []
    listed = record.get(ITR_FRAME_ATTRIBUTES_KEY) if isinstance(record, dict) else None
    if not isinstance(listed, list):
        return []
    return [name for name in listed if isinstance(name, str) and name.strip()]


def _itr_subgroup_attributes(run_dir, excluded=(), columns=None):
    """The attribute names the subgroup rows are formed for.

    First the dataset's protected attributes, as the host lists them in the
    frame record, that the frame holds: a column of that name, or a column
    named <attribute>_<level>. columns is the frame's column names; without
    it, or without the list, none of them is a candidate. Then the names in
    the header of the run's protected-attribute file that are not among them
    and are not one of their columns. A file that cannot be read adds none.

    A name in excluded (the treatment and the outcome) is never an attribute.
    """
    import csv

    names = []
    held = [column for column in (columns if columns is not None else ()) if isinstance(column, str)]
    for name in _itr_listed_attributes(run_dir):
        if name in excluded or name in names:
            continue
        prefix = name + "_"
        if name in held or any(column.startswith(prefix) and len(column) > len(prefix) for column in held):
            names.append(name)
    from_the_list = list(names)
    path = os.path.join(run_dir, ITR_PROTECTED_FILE)
    if not os.path.isfile(path):
        return names
    try:
        with open(path, newline="", encoding="utf-8-sig") as handle:
            header = next(csv.reader(handle), [])
    except (OSError, ValueError, csv.Error):
        return names   # a file that cannot be read adds no name and takes none away
    for name in header:
        name = str(name).strip()
        if not name or name.startswith("Unnamed:") or name in excluded or name in names:
            continue
        if any(name.startswith(listed + "_") for listed in from_the_list):
            continue   # a listed attribute's own column (X1SEX_Female), not an attribute
        names.append(name)
    return names


def _itr_protected_levels(run_dir, attributes):
    """attribute -> the level names its column of the protected file holds.

    The file lists the protected attributes of the test split's rows by label.
    An attribute with no value, or with more distinct values than a set of
    levels can have, is left out (nothing is known about its levels).
    """
    import csv

    path = os.path.join(run_dir, ITR_PROTECTED_FILE)
    if not os.path.isfile(path):
        return {}
    levels = {}
    found = {}
    try:
        with open(path, newline="", encoding="utf-8-sig") as handle:
            reader = csv.reader(handle)
            header = [str(name).strip() for name in next(reader, [])]
            positions = {name: header.index(name) for name in attributes if name in header}
            found = {name: set() for name in positions}
            for row in reader:
                for name, position in positions.items():
                    if found[name] is None or position >= len(row):
                        continue
                    value = str(row[position]).strip()
                    if value:
                        found[name].add(value)
                        if len(found[name]) > ITR_SUBGROUP_MAX_LEVELS:
                            found[name] = None
    except (OSError, ValueError, csv.Error):
        return {}   # a file that cannot be read to its end names no level
    for name, values in found.items():
        if values:
            levels[name] = values
    return levels


def _itr_host_levels(run_dir, attributes):
    """attribute -> the level names the host recorded for it in the data report.

    data_report.json, value_labels.<attribute>.observed: the values of the
    extract's column with their counts. The host keeps the most common
    ITR_VALUE_LABELS_KEPT, so a record of that length may be cut short and is
    not used. The marker of a missing value is not a level.
    """
    import json

    path = os.path.join(run_dir, ITR_DATA_REPORT)
    if not os.path.isfile(path):
        return {}
    try:
        with open(path, encoding="utf-8") as handle:
            report = json.load(handle)
    except (OSError, ValueError):
        return {}
    labels = report.get("value_labels") if isinstance(report, dict) else None
    if not isinstance(labels, dict):
        return {}
    levels = {}
    for name in attributes:
        entry = labels.get(name)
        observed = entry.get("observed") if isinstance(entry, dict) else None
        if not isinstance(observed, dict) or len(observed) >= ITR_VALUE_LABELS_KEPT:
            continue
        values = {
            str(value).strip() for value in observed
            if str(value).strip() and str(value).strip() != ITR_VALUE_LABELS_MISSING
        }
        if values:
            levels[name] = values
    return levels


def _itr_level_sources(known_levels):
    """known_levels as (source, level names) pairs, one per source that names any.

    A mapping is source -> names (the protected file first, then the data
    report). Any other collection of names is the protected file's.
    """
    if not known_levels:
        return []
    if isinstance(known_levels, dict):
        return [(str(source), set(names)) for source, names in known_levels.items() if names]
    return [(ITR_FILE_SOURCE, set(known_levels))]


def _itr_indicator_family(df, attribute, attributes=()):
    """The 0/1 columns named attribute_<level>, as (level, values) pairs.

    A column that belongs to a longer attribute of the list (X1RACE_ETH_... when
    X1RACE_ETH is listed too) is that attribute's, not this one's. A column is
    an indicator when it holds numbers between 0 and 1 and nearly all of them
    are 0 or 1 exactly (an imputed row may hold a fraction; a scaled covariate
    that shares the prefix is not an indicator).
    """
    prefix = attribute + "_"
    longer = [other for other in attributes if other != attribute and other.startswith(prefix)]
    family = []
    for column in df.columns:
        if not isinstance(column, str) or not column.startswith(prefix) or len(column) == len(prefix):
            continue
        if any(column == other or column.startswith(other + "_") for other in longer):
            continue
        series = df[column]
        if getattr(series, "ndim", 1) != 1:
            continue
        values = pd.to_numeric(series, errors="coerce").to_numpy(dtype=float)
        if len(values) == 0 or np.isnan(values).any() or (values < 0).any() or (values > 1).any():
            continue
        if np.isin(values, (0.0, 1.0)).mean() < ITR_INDICATOR_MIN_EXACT_SHARE:
            continue
        family.append((column[len(prefix):], values))
    return family


def _itr_subgroup_labels(df, attribute, attributes=(), known_levels=None):
    """One label per row of df for an attribute, or the reason there is none.

    Returns (labels, None), labels an object array with None for a row without
    a level, or (None, reason).

    From indicator columns (two or more). A row with several indicators set
    means the columns are not levels (an interaction among them): skipped. A
    row with none set is either a row of a level that has no column (a
    reference level left out) or a row with no recorded level. It is taken
    for the second only when a source of level names (known_levels: the
    protected file's names, or a mapping source -> names with the protected
    file and the host's data report) names levels that all have their
    indicator column, and the host's record, where it names the columns'
    levels at all, names no level without one; otherwise the
    attribute is skipped, because a whole level could be missing from the
    rows. A row that holds a fraction is an imputed row and has no level.

    From a column of the attribute's own name: text, or whole numbers, with at
    most ITR_SUBGROUP_MAX_LEVELS distinct values.

    Either way the attribute is skipped when more than
    ITR_SUBGROUP_MAX_UNLABELLED_SHARE of the rows has no level.
    """
    family = _itr_indicator_family(df, attribute, attributes)
    labels = np.full(len(df), None, dtype=object)
    if len(family) >= 2:
        matrix = np.column_stack([values for _level, values in family])
        binary = np.isin(matrix, (0.0, 1.0)).all(axis=1)
        set_count = matrix.sum(axis=1)
        none_set = int((binary & (set_count == 0)).sum())
        several = int((binary & (set_count > 1)).sum())
        names = [level for level, _values in family]
        sources = _itr_level_sources(known_levels)
        named = set(names)
        every_level_has_a_column = any(not (levels - named) for _source, levels in sources)
        first_source = sources[0][0] if sources else ITR_FILE_SOURCE
        without_column = sorted(sources[0][1] - named) if sources else []
        for source, levels in sources:
            # The host's record of the whole extract overrules the file of the
            # test split's rows: when it names the columns' levels (it shares
            # a name with them) and one more, that level's column is missing.
            if source == ITR_HOST_SOURCE and (levels & named) and (levels - named):
                every_level_has_a_column = False
                first_source, without_column = source, sorted(levels - named)
        if several or (none_set and not every_level_has_a_column):
            reason = (
                "the indicator columns of " + attribute + " do not divide the rows into levels: "
                + str(none_set) + " rows have none set and " + str(several) + " have more than one"
            )
            if none_set and not several:
                reason += (
                    "; a level of " + first_source + " has no column (" + ", ".join(without_column) + ")"
                    if without_column else "; the protected file does not name its levels"
                )
            return None, reason
        position = matrix.argmax(axis=1)
        for row in np.flatnonzero(binary & (set_count == 1)):
            labels[row] = names[position[row]]
    elif len(family) == 1:
        return None, "only one indicator column of " + attribute + " is in the frame"
    elif attribute in df.columns:
        column = df[attribute]
        if getattr(column, "ndim", 1) != 1:
            return None, "the frame has more than one column named " + attribute
        present = column.notna().to_numpy()
        distinct = pd.unique(column[present])
        if len(distinct) == 0:
            return None, "the column " + attribute + " has no value"
        if len(distinct) > ITR_SUBGROUP_MAX_LEVELS:
            return None, (
                "the column " + attribute + " has " + str(len(distinct))
                + " distinct values, more than " + str(ITR_SUBGROUP_MAX_LEVELS)
            )
        whole_numbers = False
        if pd.api.types.is_bool_dtype(column):
            pass
        elif pd.api.types.is_numeric_dtype(column):
            numbers = column[present].to_numpy(dtype=float)
            if not np.all(numbers == np.round(numbers)):
                return None, "the column " + attribute + " holds numbers that are not whole: not a coded category"
            whole_numbers = True
        as_objects = column.astype(object).to_numpy()
        for row in np.flatnonzero(present):
            value = as_objects[row]
            labels[row] = str(int(value)) if whole_numbers else str(value).strip()
    else:
        return None, "the frame has neither indicator columns nor a column for " + attribute
    for row in range(len(labels)):
        if labels[row] is not None and str(labels[row]).strip().lower() in ITR_NO_LEVEL_NAMES:
            labels[row] = None
    without = int(sum(1 for label in labels if label is None))
    if without > ITR_SUBGROUP_MAX_UNLABELLED_SHARE * len(df):
        return None, str(without) + " of " + str(len(df)) + " rows have no single level of " + attribute
    return labels, None


def _itr_subgroup_masks(df, attributes, known_levels=None):
    """(attribute, level) -> row mask, plus what was skipped and left unlabelled."""
    masks = {}
    skipped = {}
    unlabelled = {}
    known_levels = known_levels or {}
    for attribute in attributes:
        labels, reason = _itr_subgroup_labels(df, attribute, attributes, known_levels.get(attribute))
        if labels is None:
            skipped[attribute] = reason
            continue
        unlabelled[attribute] = int(sum(1 for label in labels if label is None))
        for level in sorted({label for label in labels if label is not None}):
            masks[(attribute, level)] = np.fromiter((label == level for label in labels), dtype=bool, count=len(labels))
    return masks, skipped, unlabelled


def _itr_not_a_category(reason):
    """Whether a refusal says the column is a score, not a set of levels."""
    reason = str(reason or "")
    return " distinct values, more than " in reason or " holds numbers that are not whole" in reason


def _itr_subgroup_note(n, unlabelled, small, no_interval, skipped, truncated=None, out_of_range=None):
    """One plain note on what the rows leave out, or None when they leave out nothing."""
    parts = []
    for attribute, count in unlabelled.items():
        if count:
            parts.append(
                "{:,} of the {:,} students have no single recorded level of {} and are in no row.".format(
                    count, n, attribute)
            )
    if small:
        listed = "; ".join(
            attribute + ": " + ", ".join("{} (n = {:,})".format(level, count) for level, count in levels.items())
            for attribute, levels in small.items()
        )
        parts.append("Levels with fewer than {} students are not reported ({}).".format(ITR_SUBGROUP_MIN_ROWS, listed))
    if no_interval:
        listed = "; ".join(attribute + ": " + ", ".join(levels) for attribute, levels in no_interval.items())
        parts.append(
            "No interval is given for a level whose students come from fewer than {} clusters ({}).".format(
                ITR_SUBGROUP_MIN_CLUSTERS, listed)
        )
    # Level names hold commas ("Hispanic, race specified"): levels are set
    # apart by semicolons and attributes by a bar.
    if out_of_range:
        listed = " | ".join(
            attribute + ": " + "; ".join("{} (n = {:,})".format(level, count) for level, count in levels.items())
            for attribute, levels in out_of_range.items()
        )
        parts.append("A level whose value falls outside the range of a probability is not reported ({}).".format(listed))
    if truncated:
        listed = " | ".join(attribute + ": " + "; ".join(levels) for attribute, levels in truncated.items())
        parts.append("An interval end outside the range of a probability is given as 0 or 1 ({}).".format(listed))
    if skipped:
        parts.append("Not reported, because the analysis frame does not record its levels: " + ", ".join(skipped) + ".")
    return " ".join(parts) if parts else None


def _itr_json_default(value):
    """numpy scalars as plain numbers; anything else as its text."""
    if isinstance(value, np.generic):
        return value.item()
    return str(value)


def _itr_write_policy_value_record(run_dir, call):
    """Append one call to the run's record, keeping the newest few."""
    import json

    path = os.path.join(run_dir, ITR_POLICY_VALUE_RECORD)
    calls = []
    if os.path.isfile(path):
        try:
            with open(path, encoding="utf-8") as handle:
                existing = json.load(handle)
            if isinstance(existing, dict) and isinstance(existing.get("calls"), list):
                calls = [item for item in existing["calls"] if isinstance(item, dict)]
        except (OSError, ValueError):
            calls = []
    calls.append(call)
    record = {
        "schema": "itr_policy_value_record/1",
        "helper": "analysis_helpers.itr_crossfit_policy_value",
        "calls": calls[-ITR_POLICY_VALUE_RECORD_CALLS:],
    }
    temporary = path + ".tmp"
    try:
        with open(temporary, "w", encoding="utf-8") as handle:
            json.dump(record, handle, indent=1, default=_itr_json_default)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.remove(temporary)


#: The helper's record of its ATT calls (2026-11-17), written in the run folder
#: by regression_adjustment_att. The host computes the E-value of a
#: treatment-rule run's comparator estimate from it
#: (src.itr_contract.ensure_comparator_e_value): the E-value of a risk
#: difference needs the treated group's outcome rate on the rows the estimate
#: was computed on, and no record of a run held it (dev round 103: the paper
#: of ho_itr_apmath_college printed an E-value of 1.00 beside an ATT of 0.073
#: whose interval excludes zero).
ATT_RECORD = "regression_adjustment_att_record.json"
ATT_RECORD_SCHEMA = "regression_adjustment_att_record/1"
#: The record keeps this many calls, newest last. A call is eleven small
#: values; analysis code that estimates an ATT for each of many subgroups or
#: adjustment sets must not push the comparator's own call out.
ATT_RECORD_CALLS = 200


def _att_write_record(call):
    """Append one ATT call to the run's record, keeping the newest few.

    Written only in a run folder (_itr_run_dir), and never a reason for the
    estimate to fail: without the record the host has no baseline and reports
    no E-value of its own.
    """
    import json

    try:
        run_dir = _itr_run_dir()
        if run_dir is None:
            return
        path = os.path.join(run_dir, ATT_RECORD)
        calls = []
        if os.path.isfile(path):
            try:
                with open(path, encoding="utf-8") as handle:
                    existing = json.load(handle)
                if isinstance(existing, dict) and isinstance(existing.get("calls"), list):
                    calls = [item for item in existing["calls"] if isinstance(item, dict)]
            except (OSError, ValueError):
                calls = []
        calls.append(call)
        record = {
            "schema": ATT_RECORD_SCHEMA,
            "helper": "analysis_helpers.regression_adjustment_att",
            "calls": calls[-ATT_RECORD_CALLS:],
        }
        temporary = path + ".tmp"
        try:
            with open(temporary, "w", encoding="utf-8") as handle:
                json.dump(record, handle, indent=1, default=_itr_json_default)
            os.replace(temporary, path)
        finally:
            if os.path.exists(temporary):
                os.remove(temporary)
    except Exception:  # noqa: BLE001 - the record never blocks the estimate
        return


#: The gain's key in the result, and the two other names the analysis code
#: has read it under: 19 reads of "value_gain" and 2 of "gain" in the 30
#: recorded analysis cycles of the ten 1j treatment-rule runs (the display
#: contract itself said "value_gain" until 2026-11-11).
ITR_GAIN_KEY = "value_gain_vs_best_constant"
ITR_GAIN_ALIASES = ("value_gain", "gain")
#: The name under which the result hands over this call's subgroup rows.
ITR_SUBGROUP_ROWS_KEY = "subgroup_value_parity"


class ItrPolicyValues(dict):
    """What itr_crossfit_policy_value returns: the dict of its eight values,
    which also answers two more names without holding them as items.

    result["value_gain"] and result["gain"] give value_gain_vs_best_constant.
    In round 95 the analysis code read "value_gain", the KeyError was caught
    after the three values had been stored, and the run lost its interval.

    result["subgroup_value_parity"] gives the subgroup rows of this call's own
    scores, variable -> level -> {policy_value, n, n_positive, ci_lower,
    ci_upper}, a copy each time and {} when the call formed none. The analysis
    code cannot compute these rows itself: the scores stay inside the helper.

    Neither name is an item. keys(), items(), len(), equality with a dict and
    the JSON text are those of the eight values, so code that walks the result
    sees what it saw before. get(), "in", pop() and setdefault() answer the
    same names (and store or remove nothing for them), and copy() keeps them.
    A plain copy does not: dict(result), {**result} and other.update(result)
    hold the eight values only.
    """

    def __init__(self, values=(), subgroup_rows=None):
        super().__init__(values)
        self._subgroup_rows = subgroup_rows if isinstance(subgroup_rows, dict) else {}

    def _other_name(self, key):
        if isinstance(key, str):
            if key in ITR_GAIN_ALIASES and dict.__contains__(self, ITR_GAIN_KEY):
                return True, dict.__getitem__(self, ITR_GAIN_KEY)
            if key == ITR_SUBGROUP_ROWS_KEY:
                import copy

                return True, copy.deepcopy(self._subgroup_rows)
        return False, None

    def __missing__(self, key):
        found, value = self._other_name(key)
        if not found:
            raise KeyError(key)
        return value

    def get(self, key, default=None):
        if dict.__contains__(self, key):
            return dict.__getitem__(self, key)
        found, value = self._other_name(key)
        return value if found else default

    def __contains__(self, key):
        return dict.__contains__(self, key) or self._other_name(key)[0]

    def pop(self, key, *default):
        if not dict.__contains__(self, key):
            found, value = self._other_name(key)
            if found:
                return value
        return dict.pop(self, key, *default)

    def setdefault(self, key, default=None):
        if not dict.__contains__(self, key):
            found, value = self._other_name(key)
            if found:
                return value
        return dict.setdefault(self, key, default)

    def copy(self):
        return ItrPolicyValues(self, self._subgroup_rows)


def itr_crossfit_policy_value(df, treatment_col, outcome_col, adjustment_cols,
                              rule_covariate_cols, groups=None, n_folds=5,
                              n_boot=1000, random_state=42):
    """M7: cross-fitted policy value + gain over best constant, with a
    cluster-bootstrap CI computed on the SAME gain statistic
    (F-R3-M7-CI-INCONSISTENT guard).

    In a run folder it also records the subgroup rows of the same scores in
    itr_policy_value_record.json (see the block above). The eight values it
    returns do not change with that, and a failure of the record never fails
    the call. The result is an ItrPolicyValues: it also answers "value_gain"
    and "gain" with the gain, and "subgroup_value_parity" with the rows."""
    import numpy as np
    from sklearn.ensemble import GradientBoostingRegressor
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold, KFold
    from sklearn.tree import DecisionTreeClassifier

    X = df[adjustment_cols].astype(float).to_numpy()
    R = df[rule_covariate_cols].astype(float).to_numpy()
    t = _resolve_vector(df, treatment_col, "treatment_col").astype(float)
    y = _resolve_vector(df, outcome_col, "outcome_col").astype(float)
    n = len(df)
    gamma = itr_dr_pseudo_outcomes(df, treatment_col, outcome_col,
                                   adjustment_cols, groups, n_folds,
                                   random_state)
    mu0_hat = np.zeros(n)
    e_hat = np.zeros(n)
    pi_hat = np.zeros(n)
    if groups is not None:
        splits = GroupKFold(n_splits=n_folds).split(X, t, groups=np.asarray(groups))
    else:
        splits = KFold(n_splits=n_folds, shuffle=True,
                       random_state=random_state).split(X)
    for tr, te in splits:
        m0 = GradientBoostingRegressor(random_state=random_state).fit(
            X[tr][t[tr] == 0], y[tr][t[tr] == 0])
        mu0_hat[te] = m0.predict(X[te])
        ps = LogisticRegression(max_iter=1000).fit(X[tr], t[tr])
        e_hat[te] = np.clip(ps.predict_proba(X[te])[:, 1], 0.02, 0.98)
        fold_tree = DecisionTreeClassifier(max_depth=2, min_samples_leaf=200,
                                           random_state=random_state)
        fold_tree.fit(R[tr], (gamma[tr] > 0).astype(int),
                      sample_weight=np.abs(gamma[tr]))
        pi_hat[te] = fold_tree.predict(R[te])
    v0c = mu0_hat + (1 - t) * (y - mu0_hat) / (1 - e_hat)
    scores_rule = v0c + pi_hat * gamma
    scores_all = v0c + gamma
    scores_none = v0c
    v_rule = float(scores_rule.mean())
    v_all = float(scores_all.mean())
    v_none = float(scores_none.mean())
    gain = v_rule - max(v_all, v_none)
    # The subgroup rows (the fix trial): masks are prepared before the
    # bootstrap and the level means are taken from the bootstrap's own draws,
    # so the random stream, and with it the gain's interval, is what it was.
    run_dir = None
    subgroup_masks, subgroup_skipped, subgroup_unlabelled = {}, {}, {}
    subgroup_small = {}
    subgroup_listed = set()
    subgroup_error = None
    try:
        run_dir = _itr_run_dir()
        if run_dir is not None:
            subgroup_listed = set(_itr_listed_attributes(run_dir))
            never = [name for name in (treatment_col, outcome_col) if isinstance(name, str)]
            attributes = _itr_subgroup_attributes(run_dir, excluded=never, columns=list(df.columns))
            file_levels = _itr_protected_levels(run_dir, attributes)
            host_levels = _itr_host_levels(run_dir, attributes)
            known_levels = {}
            for attribute in attributes:
                sources = {}
                if file_levels.get(attribute):
                    sources[ITR_FILE_SOURCE] = file_levels[attribute]
                if host_levels.get(attribute):
                    sources[ITR_HOST_SOURCE] = host_levels[attribute]
                if sources:
                    known_levels[attribute] = sources
            subgroup_masks, subgroup_skipped, subgroup_unlabelled = _itr_subgroup_masks(
                df, attributes, known_levels)
            for key in [key for key, mask in subgroup_masks.items() if int(mask.sum()) < ITR_SUBGROUP_MIN_ROWS]:
                subgroup_small.setdefault(key[0], {})[key[1]] = int(subgroup_masks.pop(key).sum())
    except Exception as exc:  # noqa: BLE001 - the record never fails the helper
        subgroup_masks, subgroup_small = {}, {}
        subgroup_error = type(exc).__name__ + ": " + str(exc)
    level_weights = {key: mask.astype(float) for key, mask in subgroup_masks.items()}
    level_scores = {key: scores_rule * weight for key, weight in level_weights.items()}
    level_boots = {key: [] for key in level_weights}
    rng = np.random.default_rng(random_state)
    cluster_ids = np.asarray(groups) if groups is not None else np.arange(n)
    uniq = np.unique(cluster_ids)
    boots = []
    for _ in range(n_boot):
        take = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([np.where(cluster_ids == c)[0] for c in take])
        b_rule = scores_rule[idx].mean()
        b_best = max(scores_all[idx].mean(), scores_none[idx].mean())
        boots.append(b_rule - b_best)
        for key, weight in level_weights.items():
            rows_in_draw = weight[idx].sum()
            if rows_in_draw > 0:
                level_boots[key].append(level_scores[key][idx].sum() / rows_in_draw)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    values = {
        "policy_value": v_rule, "value_treat_all": v_all,
        "value_treat_none": v_none, "value_gain_vs_best_constant": gain,
        "gain_ci_lower": float(lo), "gain_ci_upper": float(hi),
        "se_method": "cluster_bootstrap" if groups is not None else "bootstrap", "n_folds": n_folds,
    }
    subgroup_rows = {}
    if run_dir is not None:
        try:
            binary_outcome = bool(np.isin(y, (0.0, 1.0)).all())
            parity = {}
            no_interval = {}
            truncated = {}
            out_of_range = {}
            for (attribute, level), mask in subgroup_masks.items():
                row = {"policy_value": float(scores_rule[mask].mean()), "n": int(mask.sum())}
                if binary_outcome and not 0.0 <= row["policy_value"] <= 1.0:
                    # A doubly-robust mean is not bounded. For a 0/1 outcome
                    # the table calls the value a probability, so a level
                    # whose value leaves that range gets no row.
                    out_of_range.setdefault(attribute, {})[level] = row["n"]
                    continue
                if binary_outcome:
                    row["n_positive"] = int(y[mask].sum())
                draws = level_boots.get((attribute, level)) or []
                if len(np.unique(cluster_ids[mask])) >= ITR_SUBGROUP_MIN_CLUSTERS and len(draws) >= 2:
                    level_lo, level_hi = (float(end) for end in np.percentile(draws, [2.5, 97.5]))
                    if binary_outcome and (level_lo < 0.0 or level_hi > 1.0):
                        # The value it bounds lies between 0 and 1, so the
                        # interval loses no coverage when an end is cut there
                        # (round 95's ho_itr frame gives ends up to 1.03).
                        level_lo, level_hi = min(max(level_lo, 0.0), 1.0), min(max(level_hi, 0.0), 1.0)
                        truncated.setdefault(attribute, []).append(level)
                    row["ci_lower"], row["ci_upper"] = level_lo, level_hi
                else:
                    no_interval.setdefault(attribute, []).append(level)
                parity.setdefault(attribute, {})[level] = row
            for attribute in subgroup_small:
                if attribute not in parity:
                    subgroup_skipped[attribute] = (
                        "no level of " + attribute + " has " + str(ITR_SUBGROUP_MIN_ROWS) + " rows")
            for attribute in out_of_range:
                if attribute not in parity:
                    subgroup_skipped[attribute] = (
                        "no level of " + attribute + " has a value inside the range of a probability")
            reported = {attribute: count for attribute, count in subgroup_unlabelled.items() if attribute in parity}
            small = {attribute: levels for attribute, levels in subgroup_small.items() if attribute in parity}
            subgroup_rows = parity
            _itr_write_policy_value_record(run_dir, {
                "values": dict(values),
                "n": int(n),
                "n_boot": int(n_boot),
                "random_state": random_state,
                "clustered": groups is not None,
                "subgroup_value_parity": parity,
                "subgroup_note": _itr_subgroup_note(
                    int(n), reported, small, no_interval,
                    # A score the host lists as protected is not a group; the
                    # record keeps why it has no row, the reader's note does not.
                    {attribute: reason for attribute, reason in subgroup_skipped.items()
                     if not (attribute in subgroup_listed and _itr_not_a_category(reason))},
                    truncated={attribute: levels for attribute, levels in truncated.items() if attribute in parity},
                    out_of_range={attribute: levels for attribute, levels in out_of_range.items() if attribute in parity},
                ),
                "subgroup_attributes_skipped": subgroup_skipped,
                "subgroup_rows_without_a_level": subgroup_unlabelled,
                "subgroup_levels_not_reported": subgroup_small,
                "subgroup_levels_without_interval": no_interval,
                "subgroup_levels_interval_truncated": truncated,
                "subgroup_levels_out_of_range": out_of_range,
                "subgroup_error": subgroup_error,
                "statistic": (
                    "per level: the mean of the cross-fitted doubly-robust scores "
                    "under the cross-fitted rule (the scores whose overall mean is "
                    "policy_value); interval: the 2.5th and 97.5th percentiles of "
                    "that mean over the "
                    + ("cluster-bootstrap" if groups is not None else "bootstrap")
                    + " draws used for the gain"
                ),
            })
        except Exception:  # noqa: BLE001 - the record never fails the helper
            pass
    return ItrPolicyValues(values, subgroup_rows)

# ---------------------------------------------------------------------------
# Phase B - deterministic cross-cohort DiD helpers (M8)
# ---------------------------------------------------------------------------
# Certified by scripts/quasi_experimental_gates.py (DiD bias 0.006,
# pretrend detection 1.0). Generated code must CALL these (the
# M1/M6/M7 lesson).

def did_gap_in_gaps(df, outcome_col, group_col, post_col, n_boot=1000,
                    random_state=42):
    """2x2 DiD on a cross-cohort student panel with a bootstrap CI on
    the SAME statistic: (gap in POST cohort) - (gap in PRE cohort)
    where gap = mean(outcome | group=1) - mean(outcome | group=0).
    Returns the estimates.M8 core dict."""
    import numpy as np

    y = df[outcome_col].astype(float).to_numpy()
    g = df[group_col].astype(float).to_numpy()
    p = df[post_col].astype(float).to_numpy()

    def _did(idx):
        yy, gg, pp = y[idx], g[idx], p[idx]
        def gap(post_val):
            m = pp == post_val
            return yy[m & (gg == 1)].mean() - yy[m & (gg == 0)].mean()
        return gap(1.0) - gap(0.0)

    import numpy as np
    all_idx = np.arange(len(df))
    point = float(_did(all_idx))
    rng = np.random.default_rng(random_state)
    boots = []
    # stratified bootstrap within the four cells to preserve the design
    cells = [(gv, pv) for gv in (0.0, 1.0) for pv in (0.0, 1.0)]
    cell_idx = {c: all_idx[(g == c[0]) & (p == c[1])] for c in cells}
    for _ in range(n_boot):
        take = np.concatenate([
            rng.choice(cell_idx[c], size=len(cell_idx[c]), replace=True)
            for c in cells
        ])
        boots.append(_did(take))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {
        "point_estimate": point, "ci_lower": float(lo), "ci_upper": float(hi),
        "se": float(np.std(boots)), "se_method": "stratified_bootstrap",
        "n": int(len(df)),
    }


def did_placebo_follow_wave(df, base_col, follow_col, group_col, post_col,
                            n_boot=500, random_state=42):
    """Stability probe: re-run the gap-in-gaps on the FOLLOW-wave ranks.
    A materially different estimate flags wave-instability of the gap
    change (the cross-cohort analogue of a pre-trend check; with only
    two cohorts a true pre-period does not exist and the paper must
    say so)."""
    base = did_gap_in_gaps(df.dropna(subset=[base_col]), base_col,
                           group_col, post_col, n_boot, random_state)
    fol = did_gap_in_gaps(df.dropna(subset=[follow_col]), follow_col,
                          group_col, post_col, n_boot, random_state)
    diverges = abs(base["point_estimate"] - fol["point_estimate"]) > (
        2 * max(base["se"], fol["se"]))
    return {"base_wave": base, "follow_wave": fol,
            "wave_instability_flag": bool(diverges)}


# ---------------------------------------------------------------------------
# Prediction rigor extensions (V4 stream-2, 2026-07-04)
# ---------------------------------------------------------------------------
# Deterministic implementations for the reviewer-named gaps: moderation
# analyses must be COMPUTED (not promised), dummy SHAP must be grouped by
# parent variable, best-model claims need a paired test, and calibration
# must be quantified. Generated code must CALL these.

def run_moderation_analysis(X, y, focal_cols, moderator_col, n_boot=200,
                            random_state=42):
    """Test whether the focal block's association with y varies with a
    continuous moderator.

    (a) Likelihood-ratio test of the focal x moderator interaction block
        in an unpenalized logistic model (inference model, fit on the
        full analytic sample - separate from the prediction models).
    (b) Descriptive gradient: incremental AUC of the focal block within
        moderator tertiles, with a bootstrap CI on the top-minus-bottom
        difference of increments.
    """
    import numpy as np
    import pandas as pd
    from scipy import stats
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score

    X = X.reset_index(drop=True).copy()
    y = np.asarray(y).astype(float)
    focal_cols = [c for c in focal_cols if c in X.columns]
    if not focal_cols or moderator_col not in X.columns:
        return {"status": "skipped",
                "reason": "focal or moderator columns absent"}

    inter = pd.DataFrame(
        {f"{c}__x__{moderator_col}": X[c] * X[moderator_col]
         for c in focal_cols},
        index=X.index,
    )
    X_full = pd.concat([X, inter], axis=1)
    base_cols = list(X.columns)

    def _loglik(frame, cols):
        m = LogisticRegression(penalty=None, max_iter=2000)
        m.fit(frame[cols], y)
        p = np.clip(m.predict_proba(frame[cols])[:, 1], 1e-12, 1 - 1e-12)
        return float(np.sum(y * np.log(p) + (1 - y) * np.log(1 - p)))

    ll_reduced = _loglik(X_full, base_cols)
    ll_full = _loglik(X_full, base_cols + list(inter.columns))
    lrt = max(0.0, 2.0 * (ll_full - ll_reduced))
    df = len(inter.columns)
    p_value = float(stats.chi2.sf(lrt, df))

    # (b) tertile incremental AUC of the focal block
    tert = pd.qcut(X[moderator_col], 3, labels=["low", "mid", "high"],
                   duplicates="drop")
    rng = np.random.default_rng(random_state)
    cols_wo = [c for c in X.columns if c not in focal_cols]

    def _inc_for(row_idx):
        Xi, yi = X.iloc[row_idx], y[row_idx]
        if yi.sum() < 10 or (1 - yi).sum() < 10:
            return None
        try:
            m_full = LogisticRegression(penalty=None, max_iter=2000).fit(Xi, yi)
            m_red = LogisticRegression(penalty=None, max_iter=2000).fit(
                Xi[cols_wo], yi)
            return (roc_auc_score(yi, m_full.predict_proba(Xi)[:, 1])
                    - roc_auc_score(yi, m_red.predict_proba(Xi[cols_wo])[:, 1]))
        except Exception:
            return None

    lev_idx = {lev: np.where((tert == lev).to_numpy())[0]
               for lev in ("low", "mid", "high")}
    tertile_inc = {lev: _inc_for(idx) for lev, idx in lev_idx.items()}

    diff = None
    ci = [None, None]
    if tertile_inc["low"] is not None and tertile_inc["high"] is not None:
        diff = tertile_inc["high"] - tertile_inc["low"]
        boots = []
        for _ in range(n_boot):
            bl = rng.choice(lev_idx["low"], len(lev_idx["low"]), replace=True)
            bh = rng.choice(lev_idx["high"], len(lev_idx["high"]), replace=True)
            il, ih = _inc_for(bl), _inc_for(bh)
            if il is not None and ih is not None:
                boots.append(ih - il)
        if len(boots) >= max(50, n_boot // 4):
            ci = [float(np.percentile(boots, 2.5)),
                  float(np.percentile(boots, 97.5))]

    return {
        "status": "computed",
        "lrt_stat": float(lrt), "lrt_df": int(df), "lrt_p": p_value,
        "tertile_incremental_auc": {
            k: (float(v) if v is not None else None)
            for k, v in tertile_inc.items()
        },
        "top_minus_bottom_diff": (float(diff) if diff is not None else None),
        "diff_ci": ci,
        "interpretation": (
            "interaction significant at alpha=0.05" if p_value < 0.05
            else "no detectable moderation (interaction LRT p >= 0.05)"
        ),
    }


def run_incremental_validity(train_X, train_y, test_X, test_y,
                             focal_cols, baseline_cols=None,
                             school_ids=None, n_boot=1000,
                             random_state=42):
    """Does the focal block add predictive power OVER a baseline block?

    This answers "does X predict Y above and beyond A and B", which is
    the contrast `prediction-research-question-design` asks formulators
    to pose. It is NOT the same question as moderation: moderation asks
    whether an effect varies with a third variable, incremental validity
    asks whether a block of predictors buys anything a baseline did not
    already have.

    Two nested models are fit on the TRAINING set only and compared on
    the HELD-OUT test set:
        baseline : baseline_cols            (default: everything but focal)
        full     : baseline_cols + focal_cols

    Returns the held-out AUC of each, their difference, and a bootstrap
    CI on that difference (cluster-aware when ``school_ids`` is given,
    since students are nested in schools and an iid interval would be
    too narrow).

    A SHAP ranking inside a single fitted model does not establish
    incremental validity -- a predictor can dominate a model's
    attributions while adding nothing over a baseline that already
    encodes the same information. Three EDM-ARS papers made exactly that
    inference, which is why this helper exists.
    """
    import numpy as np
    import pandas as pd
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.preprocessing import StandardScaler

    train_X = pd.DataFrame(train_X).reset_index(drop=True)
    test_X = pd.DataFrame(test_X).reset_index(drop=True)
    ytr = np.asarray(train_y).astype(float).ravel()
    yte = np.asarray(test_y).astype(float).ravel()

    focal = [c for c in focal_cols if c in train_X.columns]
    if not focal:
        return {"status": "skipped",
                "reason": "no focal column present in the design matrix",
                "focal_cols_requested": list(focal_cols)}

    if baseline_cols is None:
        base = [c for c in train_X.columns if c not in focal]
    else:
        base = [c for c in baseline_cols if c in train_X.columns]
    if not base:
        return {"status": "skipped",
                "reason": "baseline block is empty; nothing to add over"}

    if len(np.unique(yte)) < 2:
        return {"status": "skipped", "reason": "test outcome is constant"}

    def _auc(cols):
        scaler = StandardScaler()
        a = scaler.fit_transform(train_X[cols])
        b = scaler.transform(test_X[cols])
        model = LogisticRegression(max_iter=2000, random_state=random_state)
        model.fit(a, ytr)
        prob = model.predict_proba(b)[:, 1]
        return float(roc_auc_score(yte, prob)), prob

    auc_base, prob_base = _auc(base)
    auc_full, prob_full = _auc(base + focal)

    delta = bootstrap_auc_difference(
        yte, prob_full, prob_base,
        school_ids=school_ids, n_boot=n_boot, random_state=random_state,
    )

    return {
        "status": "ok",
        "baseline_auc": auc_base,
        "full_auc": auc_full,
        "delta_auc": delta["auc_diff"],
        "ci_lower": delta["ci_lower"],
        "ci_upper": delta["ci_upper"],
        "significant": delta["significant"],
        "se_method": delta["se_method"],
        "n_boot_effective": delta["n_boot_effective"],
        "n_focal_cols": len(focal),
        "n_baseline_cols": len(base),
        "focal_cols": focal,
        "interpretation": (
            "The focal block adds predictive power over the baseline."
            if delta["ci_lower"] > 0 else
            "The focal block does NOT add detectable predictive power "
            "over the baseline; any 'above and beyond' claim is "
            "unsupported by this comparison."
        ),
    }


def group_shap_by_parent(feature_names, shap_mean_abs, sep="_"):
    """Aggregate mean |SHAP| of one-hot dummy columns by parent variable.

    Parent = the token before the first ``sep``; columns without ``sep``
    are their own parent. Returns a list sorted by total mean |SHAP|,
    each entry {parent, total_shap_mean_abs, n_columns, columns}.
    """
    import numpy as np

    groups = {}
    for name, val in zip(feature_names, shap_mean_abs):
        s = str(name)
        parent = s.split(sep, 1)[0] if sep in s else s
        g = groups.setdefault(parent, {"parent": parent,
                                       "total_shap_mean_abs": 0.0,
                                       "n_columns": 0, "columns": []})
        g["total_shap_mean_abs"] += float(abs(val))
        g["n_columns"] += 1
        g["columns"].append(s)
    out = sorted(groups.values(), key=lambda d: -d["total_shap_mean_abs"])
    for d in out:
        d["total_shap_mean_abs"] = float(np.round(d["total_shap_mean_abs"], 6))
    return out


def bootstrap_auc_difference(y_true, prob_a, prob_b, school_ids=None,
                             n_boot=1000, random_state=42,
                             model_a=None, model_b=None):
    """Paired bootstrap test of AUC(a) - AUC(b) on the same test rows.

    Cluster-aware when ``school_ids`` is given (resamples clusters).
    Guards "the best model outperforms the baseline" claims.

    ``model_a`` and ``model_b`` name the two comparands and are written
    into the result. PASS THEM. They were not parameters at all until
    2026-09-20, so the returned dict carried a bare ``auc_diff`` and the
    identity of what had been compared existed nowhere in results.json.
    Two delivered papers independently named RandomForest as the tested
    runner-up; in one the difference was bit-for-bit XGBoost minus
    LogisticRegression, in the other LogisticRegression minus XGBoost.
    In both it was the only inferential test the paper reported. An
    unnamed comparison is an invitation to the Writer to guess, and it
    guessed wrong both times.
    """
    import numpy as np
    from sklearn.metrics import roc_auc_score

    y = np.asarray(y_true).astype(float)
    a = np.asarray(prob_a, dtype=float)
    b = np.asarray(prob_b, dtype=float)
    point = float(roc_auc_score(y, a) - roc_auc_score(y, b))
    rng = np.random.default_rng(random_state)
    boots = []
    if school_ids is not None:
        sid = np.asarray(school_ids)
        clusters = np.unique(sid)
        cluster_rows = {c: np.where(sid == c)[0] for c in clusters}
        for _ in range(n_boot):
            take = rng.choice(clusters, len(clusters), replace=True)
            idx = np.concatenate([cluster_rows[c] for c in take])
            if len(np.unique(y[idx])) < 2:
                continue
            boots.append(roc_auc_score(y[idx], a[idx])
                         - roc_auc_score(y[idx], b[idx]))
    else:
        n = len(y)
        for _ in range(n_boot):
            idx = rng.integers(0, n, n)
            if len(np.unique(y[idx])) < 2:
                continue
            boots.append(roc_auc_score(y[idx], a[idx])
                         - roc_auc_score(y[idx], b[idx]))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    out = {
        "auc_diff": point, "ci_lower": float(lo), "ci_upper": float(hi),
        "significant": bool(lo > 0 or hi < 0),
        "se_method": ("cluster_bootstrap" if school_ids is not None
                      else "bootstrap"),
        "n_boot_effective": len(boots),
        "model_a": None if model_a is None else str(model_a),
        "model_b": None if model_b is None else str(model_b),
    }
    if model_a is None or model_b is None:
        out["comparands_unnamed"] = True
        out["warning"] = (
            "bootstrap_auc_difference was called without model_a/model_b, so "
            "results.json does not record WHICH two models were compared. "
            "Any prose naming the comparands is a guess. Pass the names."
        )
    else:
        out["contrast"] = f"{model_a} - {model_b}"
    return out


def encode_categoricals(train_df, test_df, cat_cols, drop_first=True):
    """One-hot encode train and test under ONE category mapping fitted on train.

    Returns ``(train_encoded, test_encoded, encoding_report)``.

    ``encoding_report`` is the artifact that makes dummy columns
    writable-about. Per source column it records the reference category
    **by its label**, every dummy's category label, and per-split counts:

    .. code-block:: python

        {"X1RACE": {"reference_category": "White, non-Hispanic",
                    "reference_n_train": 6021, "reference_n_test": 1479,
                    "dummies": {"X1RACE_Asian, non-Hispanic":
                                {"category": "Asian, non-Hispanic",
                                 "n_train": 1412, "n_test": 353}}}}

    Encoding train and test *separately* and reconciling afterwards with
    ``reindex`` is the failure this replaces, and it does not fail loudly.
    ``get_dummies(drop_first=True)`` drops whichever category sorts first
    **within that frame**, so the two splits can drop different
    categories and every surviving column then means something different
    in test than it did in train. In one delivered paper the column named
    ``BYRACE_Multiracial`` held 1,479 White students and zero multiracial
    students; the paper built a substantive racial finding and a
    partial-dependence figure on it, with the direction also wrong. In
    another, ``X1SEX_1.0`` summed to zero across all 4,200 test rows
    while carrying 0.105 of the SHAP weight that made sex "the
    second-largest feature group".

    Raises ``ValueError`` on a dummy that is constant in either split --
    a column with no variance in test cannot carry test-set SHAP weight,
    so producing one means the encoding is wrong, not that the feature is
    uninteresting.
    """
    import pandas as pd

    tr = train_df.copy()
    te = test_df.copy()
    report: dict = {}
    made_train, made_test = [], []

    for col in cat_cols:
        if col not in tr.columns:
            raise ValueError(f"encode_categoricals: {col!r} is not a column of train_df")
        if col not in te.columns:
            raise ValueError(f"encode_categoricals: {col!r} is not a column of test_df")

        cats = pd.Index(sorted(pd.Series(tr[col]).dropna().unique(), key=str))
        if len(cats) < 2:
            raise ValueError(
                f"encode_categoricals: {col!r} has {len(cats)} category in train "
                "and cannot be one-hot encoded."
            )
        tr_c = pd.Categorical(tr[col], categories=cats)
        te_c = pd.Categorical(te[col], categories=cats)

        unseen = set(map(str, pd.Series(te[col]).dropna().unique())) - set(map(str, cats))
        d_tr = pd.get_dummies(tr_c, prefix=col, drop_first=drop_first, dtype=float)
        d_te = pd.get_dummies(te_c, prefix=col, drop_first=drop_first, dtype=float)
        # Identical categories both sides, so identical columns by construction.
        assert list(d_tr.columns) == list(d_te.columns), (col, list(d_tr.columns), list(d_te.columns))
        d_tr.index, d_te.index = tr.index, te.index

        ref = str(cats[0]) if drop_first else None
        entry = {
            "source_column": col,
            "categories_fitted_on_train": [str(c) for c in cats],
            "reference_category": ref,
            "drop_first": bool(drop_first),
            "dummies": {},
        }
        if ref is not None:
            entry["reference_n_train"] = int((pd.Series(tr_c.codes) == 0).sum())
            entry["reference_n_test"] = int((pd.Series(te_c.codes) == 0).sum())
        if unseen:
            entry["test_categories_unseen_in_train"] = sorted(unseen)

        offset = 1 if drop_first else 0
        for i, name in enumerate(d_tr.columns):
            n_tr = int(d_tr[name].sum())
            n_te = int(d_te[name].sum())
            if n_tr == 0 or n_tr == len(d_tr) or n_te == 0 or n_te == len(d_te):
                raise ValueError(
                    f"encode_categoricals: dummy {name!r} is constant "
                    f"(train sum {n_tr}/{len(d_tr)}, test sum {n_te}/{len(d_te)}). "
                    "A constant column carries no information and must not "
                    "reach a model or a SHAP ranking."
                )
            entry["dummies"][str(name)] = {
                "category": str(cats[i + offset]),
                "n_train": n_tr,
                "n_test": n_te,
            }
        report[col] = entry
        made_train.append(d_tr)
        made_test.append(d_te)

    tr = tr.drop(columns=list(cat_cols))
    te = te.drop(columns=list(cat_cols))
    if made_train:
        tr = pd.concat([tr] + made_train, axis=1)
        te = pd.concat([te] + made_test, axis=1)
    if list(tr.columns) != list(te.columns):
        raise ValueError(
            "encode_categoricals: train and test column lists diverged; "
            f"train-only={sorted(set(tr.columns) - set(te.columns))}, "
            f"test-only={sorted(set(te.columns) - set(tr.columns))}"
        )
    return tr, te, report


def classification_metrics(y_true, y_pred, positive_label=1):
    """Every classification metric, each under a name that says what it is.

    Returns both averagings explicitly, never a bare ``precision`` /
    ``recall`` / ``f1``:

    ``*_macro``
        unweighted mean over both classes (``average='macro'``).
    ``*_positive``
        the positive class alone (``average='binary'``). This is what a
        reader assumes "recall" means in an early-warning paper.

    The old contract stored the macro values under the bare names. Every
    downstream reader -- abstract, results, discussion -- read them as
    positive-class figures. In one delivered paper true positive-class
    precision was 0.212 while the paper reported 0.576 throughout, and
    the word "macro" appears in none of the five papers of that study.
    That single misreading produced 6 of one paper's 12 catalogued
    defects.

    ``recall_macro`` is mathematically identical to balanced accuracy, so
    a results.json whose ``recall`` equals its ``balanced_accuracy`` to
    the last bit is macro wearing a positive-class name. That identity is
    what :mod:`src.invariants` checks (``INV_MACRO_METRIC_MISLABEL``).
    """
    import numpy as np
    from sklearn.metrics import (
        accuracy_score,
        balanced_accuracy_score,
        confusion_matrix,
        f1_score,
        precision_score,
        recall_score,
    )

    y = np.asarray(y_true).ravel()
    p = np.asarray(y_pred).ravel()
    kw = dict(zero_division=0)
    out = {
        "accuracy": float(accuracy_score(y, p)),
        "balanced_accuracy": float(balanced_accuracy_score(y, p)),
        "precision_macro": float(precision_score(y, p, average="macro", **kw)),
        "recall_macro": float(recall_score(y, p, average="macro", **kw)),
        "f1_macro": float(f1_score(y, p, average="macro", **kw)),
        "precision_positive": float(
            precision_score(y, p, pos_label=positive_label, average="binary", **kw)
        ),
        "recall_positive": float(
            recall_score(y, p, pos_label=positive_label, average="binary", **kw)
        ),
        "f1_positive": float(
            f1_score(y, p, pos_label=positive_label, average="binary", **kw)
        ),
        "positive_label": positive_label,
        "metric_naming_contract": "explicit_macro_and_positive",
    }
    labels = sorted(set(np.unique(y)).union(np.unique(p)))
    if len(labels) == 2:
        tn, fp, fn, tp = confusion_matrix(y, p, labels=labels).ravel()
        out["confusion_matrix"] = {
            "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
            "labels": [_num_or_none(x) if not isinstance(x, (int, str)) else x
                       for x in labels],
        }
        out["n_positive_true"] = int(tp + fn)
        out["n_flagged"] = int(tp + fp)
    return out


def compute_calibration_metrics(y_true, y_prob, n_bins=10):
    """Brier score, ECE, Brier skill score and Cox calibration slope/intercept.

    The Brier skill score against the base-rate predictor is included because
    a raw Brier score is not interpretable on its own: at a 4.3% base rate the
    constant predictor already scores about .04, so a model at .17 is roughly
    four times worse than a constant, not "close to zero" (F21). Keep this
    function's original keys -- callers depend on brier/ece/slope/intercept --
    and read the new keys for reporting.
    """
    import numpy as np
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import brier_score_loss

    y = np.asarray(y_true).astype(float)
    p = np.clip(np.asarray(y_prob, dtype=float), 1e-12, 1 - 1e-12)
    if len(y) != len(p):
        raise ValueError("y_true and y_prob must have the same length")
    brier = float(brier_score_loss(y, p))
    base_rate = float(np.mean(y))
    brier_base = float(np.mean((base_rate - y) ** 2))
    bss = 1.0 - brier / brier_base if brier_base > 0 else float("nan")
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    which = np.digitize(p, bins[1:-1])
    ece = 0.0
    for b in range(n_bins):
        m = which == b
        if m.sum() == 0:
            continue
        ece += (m.mean() * abs(y[m].mean() - p[m].mean()))
    logit = np.log(p / (1 - p)).reshape(-1, 1)
    cal = LogisticRegression(penalty=None, max_iter=2000).fit(logit, y)
    return {
        "brier": brier,
        "ece": float(ece),
        "calibration_slope": float(cal.coef_[0][0]),
        "calibration_intercept": float(cal.intercept_[0]),
        "n_bins": int(n_bins),
        "n": int(len(y)),
        "base_rate": base_rate,
        "brier_base_rate": brier_base,
        "brier_skill_score": float(bss),
        "beats_base_rate": bool(bss > 0),
    }


# ---------------------------------------------------------------------------
# Stream-1 (2026-07-04): M9 composition-adjusted DiD + M10 ML heterogeneity
# ---------------------------------------------------------------------------
# Certified by scripts/quasi_experimental_gates.py::did_dr_gate /
# did_het_gate (replicated over seeds; see gate thresholds there).
# Generated code must CALL these.

def _did_design_matrix(df, covariate_cols):
    """Shared design-matrix builder for M9/M10.

    Object/categorical columns are one-hot encoded WITH an explicit
    "Missing" level (keeps n; composition adjustment stays honest about
    nonresponse). Continuous columns: NaN -> 0 plus a missing-flag
    column.
    """
    import numpy as np
    import pandas as pd

    parts = []
    for c in covariate_cols:
        col = df[c]
        if is_categorical_column(col):
            filled = col.astype(object).where(col.notna(), "Missing")
            parts.append(pd.get_dummies(filled, prefix=c, dtype=float))
        else:
            v = pd.to_numeric(col, errors="coerce")
            flag = v.isna().astype(float)
            parts.append(pd.DataFrame({c: v.fillna(0.0),
                                       f"{c}__missing": flag},
                                      index=df.index))
    X = pd.concat(parts, axis=1)
    # drop constant columns (e.g. a Missing level that never occurs)
    keep = [c for c in X.columns if X[c].nunique() > 1]
    return X[keep]


def did_dr_gap_change(df, outcome_col, group_col, post_col, covariate_cols,
                      n_boot=200, random_state=42, ps_clip=(0.02, 0.98)):
    """M9: composition-adjusted (AIPW) cross-cohort gap-in-gaps.

    Adjusts for COHORT compositional shift WITHIN each SES group: for
    each group g, standardizes both cohorts to the group's pooled
    covariate distribution via AIPW with a binary cohort propensity
    e_g(x) = P(post=1 | x, group=g), then differences the adjusted
    within-group changes:

        Delta_g = E_x~g[ mu_{g,1}(x) - mu_{g,0}(x) ]   (AIPW)
        tau     = Delta_1 - Delta_0

    Deliberately NOT a 4-cell standardization across groups: SES-band
    membership is near-deterministic given covariates that are
    components of the SES composite (e.g. parent education), so a
    cross-group propensity has structural positivity failure - and
    "holding fixed" a component of the group-defining construct would
    over-adjust. Cohort overlap within group is where positivity
    actually holds; clip counts are reported so the Critic can check.
    """
    import numpy as np
    from sklearn.linear_model import LinearRegression, LogisticRegression

    work = df.dropna(subset=[outcome_col]).reset_index(drop=True)
    y = work[outcome_col].astype(float).to_numpy()
    g = work[group_col].astype(int).to_numpy()
    p = work[post_col].astype(int).to_numpy()
    X = _did_design_matrix(work, covariate_cols)
    Xv = X.to_numpy(dtype=float)

    def _delta_for_group(idx_g):
        Xi, yi, pi_ = Xv[idx_g], y[idx_g], p[idx_g]
        e_model = LogisticRegression(max_iter=2000)
        e_model.fit(Xi, pi_)
        e = np.clip(e_model.predict_proba(Xi)[:, 1],
                    ps_clip[0], ps_clip[1])
        n_clip = int(np.sum((e <= ps_clip[0]) | (e >= ps_clip[1])))
        psis = {}
        for post_val in (0, 1):
            rows = pi_ == post_val
            mu = LinearRegression().fit(Xi[rows], yi[rows]).predict(Xi)
            denom = e if post_val == 1 else (1.0 - e)
            corr = np.where(rows, (yi - mu) / denom, 0.0)
            psis[post_val] = float(np.mean(mu + corr))
        return psis[1] - psis[0], n_clip

    def _tau(idx):
        gl = g[idx]
        d1, c1 = _delta_for_group(idx[gl == 1])
        d0, c0 = _delta_for_group(idx[gl == 0])
        return d1 - d0, d0, d1, c0 + c1

    all_idx = np.arange(len(work))
    point, delta_g0, delta_g1, n_clipped = _tau(all_idx)

    rng = np.random.default_rng(random_state)
    cell = g * 2 + p
    cell_idx = {c: all_idx[cell == c] for c in (0, 1, 2, 3)}
    boots = []
    for _ in range(n_boot):
        take = np.concatenate([
            rng.choice(cell_idx[c], size=len(cell_idx[c]), replace=True)
            for c in (0, 1, 2, 3)
        ])
        try:
            boots.append(_tau(take)[0])
        except Exception:
            continue
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {
        "point_estimate": float(point),
        "ci_lower": float(lo), "ci_upper": float(hi),
        "se": float(np.std(boots)),
        "se_method": "stratified_bootstrap",
        "adjusted_change_high_ses": float(delta_g0),
        "adjusted_change_low_ses": float(delta_g1),
        "covariates_used": list(covariate_cols),
        "n": int(len(work)),
        "n_ps_clipped": int(n_clipped),
        "estimator": "AIPW_within_group_cohort_standardization",
    }


def did_ml_heterogeneity(df, outcome_col, group_col, post_col,
                         covariate_cols, subgroup_cols,
                         n_boot=100, random_state=42):
    """M10: ML-based heterogeneity of the gap change.

    Fits a gradient-boosted outcome model per group x cohort cell and
    forms tau(x) = mu_11(x) - mu_01(x) - mu_10(x) + mu_00(x) on every
    student, then summarizes tau over interpretable subgroups with
    stratified-bootstrap CIs. Descriptive heterogeneity - no
    causal-forest asymptotics are claimed, and the paper must say so.
    """
    import numpy as np
    import pandas as pd
    from sklearn.ensemble import HistGradientBoostingRegressor

    work = df.dropna(subset=[outcome_col]).reset_index(drop=True)
    y = work[outcome_col].astype(float).to_numpy()
    g = work[group_col].astype(int).to_numpy()
    p = work[post_col].astype(int).to_numpy()
    X = _did_design_matrix(work, covariate_cols)
    Xv = X.to_numpy(dtype=float)
    cell = g * 2 + p

    def _tau_x(idx, predict_on):
        taus = np.zeros(len(predict_on))
        sign = {3: 1.0, 1: -1.0, 2: -1.0, 0: 1.0}
        for c in (0, 1, 2, 3):
            rows_c = idx[cell[idx] == c]
            m = HistGradientBoostingRegressor(
                max_iter=200, random_state=random_state)
            m.fit(Xv[rows_c], y[rows_c])
            taus += sign[c] * m.predict(Xv[predict_on])
        return taus

    all_idx = np.arange(len(work))
    tau = _tau_x(all_idx, all_idx)

    # subgroup summaries (levels of original columns; ses-style continuous
    # subgroup columns are tercile-cut)
    def _levels(colname):
        col = work[colname]
        if is_categorical_column(col):
            return col.astype(object).where(col.notna(), "Missing")
        v = pd.to_numeric(col, errors="coerce")
        if v.nunique() <= 6:  # binary / small-integer codes: use as-is
            return v.astype(object).where(v.notna(), "Missing")
        return pd.qcut(v, 3, labels=["low", "mid", "high"],
                       duplicates="drop").astype(object).where(
                           v.notna(), "Missing")

    rng = np.random.default_rng(random_state)
    cell_idx = {c: all_idx[cell == c] for c in (0, 1, 2, 3)}
    boot_taus = []
    for _ in range(n_boot):
        take = np.concatenate([
            rng.choice(cell_idx[c], size=len(cell_idx[c]), replace=True)
            for c in (0, 1, 2, 3)
        ])
        try:
            boot_taus.append(_tau_x(take, all_idx))
        except Exception:
            continue
    boot_taus = np.asarray(boot_taus) if boot_taus else None

    # Per-level ABSOLUTE tau means are descriptive only: boosted-model
    # regularization biases absolute levels in small cells (found in the
    # did_het_gate null runs). CONTRASTS - level minus overall, and
    # pairwise for two-level attributes - cancel the shared bias, so
    # inference (CIs) is reported on contrasts only.
    have_boot = boot_taus is not None and len(boot_taus) >= 25
    overall_dist = boot_taus.mean(axis=1) if have_boot else None
    subgroups = {}
    for sc in subgroup_cols:
        lv = _levels(sc)
        per_level = {}
        level_dists = {}
        for lev in pd.unique(lv):
            if str(lev) == "Missing":
                # nonresponse is not a substantive subgroup; estimation
                # keeps these rows, but reporting them invites artifact
                # readings (cohort-asymmetric missingness).
                continue
            m = (lv == lev).to_numpy()
            if m.sum() < 50:
                continue
            entry = {"tau_mean": float(np.mean(tau[m])), "n": int(m.sum())}
            if have_boot:
                dist = boot_taus[:, m].mean(axis=1)
                level_dists[str(lev)] = dist
                contrast = dist - overall_dist
                entry["contrast_vs_overall"] = float(np.mean(tau[m])
                                                     - np.mean(tau))
                entry["contrast_ci"] = [float(np.percentile(contrast, 2.5)),
                                        float(np.percentile(contrast, 97.5))]
            per_level[str(lev)] = entry
        block = {"levels": per_level}
        if have_boot and len(level_dists) == 2:
            (la, da), (lb, db) = sorted(level_dists.items())
            diff = db - da
            block["pairwise_difference"] = {
                "levels": [lb, la],
                "estimate": float(per_level[lb]["tau_mean"]
                                  - per_level[la]["tau_mean"]),
                "ci": [float(np.percentile(diff, 2.5)),
                       float(np.percentile(diff, 97.5))],
            }
        subgroups[sc] = block

    overall_ci = [None, None]
    if boot_taus is not None and len(boot_taus) >= 40:
        dist = boot_taus.mean(axis=1)
        overall_ci = [float(np.percentile(dist, 2.5)),
                      float(np.percentile(dist, 97.5))]

    return {
        "overall_tau_mean": float(np.mean(tau)),
        "overall_ci": overall_ci,
        "tau_sd_across_students": float(np.std(tau)),
        "subgroups": subgroups,
        "model": "HistGradientBoostingRegressor(max_iter=200) per cell",
        "se_method": "stratified_bootstrap_refit",
        "n": int(len(work)),
        "caveat": ("descriptive heterogeneity; no causal-forest "
                   "asymptotics claimed"),
    }


# ---------------------------------------------------------------------------
# V4 psychometrics wrappers (P1-P6) - 2026-07-08
# ---------------------------------------------------------------------------
# Certified by scripts/psychometric_gates.py. R-backed wrappers call the
# fixed r_helpers/ scripts through src.r_bridge; generated code calls
# THESE, never raw R and never the bridge directly.

def _items_payload(items_df):
    import numpy as np

    out = {}
    for c in items_df.columns:
        v = items_df[c]
        out[str(c)] = [None if (x is None or (isinstance(x, float) and
                                              np.isnan(x))) else float(x)
                       for x in v.tolist()]
    return out


def _num_or_none(x) -> float | None:
    """float(x) unless it is missing/non-finite - then None.

    CTT results are serialized into results.json; a bare NaN both breaks
    strict JSON and reads as a number that nobody can interpret. Every
    numeric field in psy_ctt goes through here.
    """
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if np.isfinite(v) else None


def psy_ctt(
    items_df: pd.DataFrame,
    *,
    min_pair_n: int = 30,
    min_item_n: int = 30,
    min_rest_items: int = 3,
) -> dict:
    """P1: classical test theory item analysis + Cronbach's alpha.

    Pure Python. Items = numeric columns (Likert categories or 0/1).

    PAIRWISE-PRESENT BY DEFAULT. Complete-case (listwise) CTT assumes a
    near-complete persons x items matrix. Intelligent-tutor logs are
    sparse BY DESIGN - a student only sees the items the skill path
    assigns - so listwise deletion can leave ZERO usable rows (observed:
    ASSISTments skill-builder, 1586 x 47 at 27.6% fill, max 45 items per
    student => n_complete = 0 and every statistic NaN). Item means and
    covariances are still perfectly estimable from the responses that
    exist, so this helper estimates them pairwise and carries the n
    behind every number.

    What is returned (never a bare NaN - non-estimable numbers are None):
      * ``estimable`` / ``method`` / ``not_estimable_reason`` - whether
        alpha could be defended on this matrix and, if not, why.
      * ``cronbach_alpha`` from the pairwise-present covariance matrix,
        every entry of which uses >= ``min_pair_n`` jointly-observed
        responses (items that cannot meet that are dropped from alpha
        and listed in ``items_excluded``).
      * ``alpha_listwise`` for comparability when complete cases exist.
      * per item: ``n_used``, ``item_total_r`` + ``item_total_r_n``,
        ``n_pair_min``, ``in_alpha``.
      * ``matrix_fill_rate``, ``n_complete``, ``pair_n`` summary,
        ``covariance_psd`` / ``min_eigenvalue``, ``caveats`` and a
        ``summary`` sentence that states the result truthfully.

    On a complete matrix this reproduces the classical listwise numbers
    exactly (mean-of-rest is a positive linear transform of sum-of-rest,
    and the covariance-matrix total equals the total-score variance).

    Args:
        items_df: persons x items frame; NaN = not administered/answered.
        min_pair_n: minimum jointly-observed responses for a covariance
            to enter alpha.
        min_item_n: minimum observed responses for an item to be usable.
        min_rest_items: minimum other items a person must have answered
            to contribute to a corrected item-total correlation (capped
            at the size of the rest pool, so short scales still work).

    Returns:
        dict as described above.
    """
    frame = pd.DataFrame(items_df)
    caveats: list[str] = []
    excluded: dict[str, str] = {}

    numeric_cols = []
    for c in frame.columns:
        # bool is numeric here: 0/1 items are legitimate CTT items
        if pd.api.types.is_numeric_dtype(frame[c]):
            numeric_cols.append(c)
        else:
            excluded[str(c)] = "non-numeric column; not treated as an item"
    X = frame[numeric_cols].astype(float)
    obs = X.notna()

    n_persons = int(len(frame))
    n_items = int(X.shape[1])
    cell_total = n_persons * n_items
    fill_rate = (float(obs.to_numpy().sum()) / cell_total) if cell_total else 0.0
    n_complete = int(obs.all(axis=1).sum()) if n_items else 0
    n_used = {c: int(obs[c].sum()) for c in numeric_cols}

    # ---- per-item descriptives (estimable from each item's own column)
    base: dict[str, dict] = {}
    for c in numeric_cols:
        col = X[c].dropna()
        mx = float(col.max()) if len(col) else float("nan")
        base[str(c)] = {
            "item": str(c),
            "n_used": n_used[c],
            "mean": _num_or_none(col.mean()) if len(col) else None,
            "sd": _num_or_none(col.std(ddof=1)) if len(col) > 1 else None,
            "max_observed": _num_or_none(mx),
            "difficulty": (_num_or_none(col.mean() / mx)
                           if len(col) and np.isfinite(mx) and mx else None),
            "item_total_r": None,
            "item_total_r_n": 0,
            "n_pair_min": None,
            "in_alpha": False,
            "excluded_reason": None,
        }

    # ---- eligibility: enough responses AND some variance
    eligible = []
    for c in numeric_cols:
        sd = base[str(c)]["sd"]
        if n_used[c] < min_item_n:
            excluded[str(c)] = (f"only {n_used[c]} observed responses "
                                f"(< min_item_n={min_item_n})")
        elif sd is None or sd <= 0:
            excluded[str(c)] = "zero variance among observed responses"
        else:
            eligible.append(c)

    # ---- corrected item-total r against the mean of each person's OTHER
    #      observed eligible items (sparse-safe analogue of the rest score)
    rest_needed = max(1, min(min_rest_items, max(len(eligible) - 1, 1)))
    if len(eligible) >= 2:
        E = X[eligible]
        e_obs = obs[eligible]
        row_sum = E.sum(axis=1, skipna=True)
        row_cnt = e_obs.sum(axis=1)
        for c in eligible:
            rest_sum = row_sum - E[c].fillna(0.0)
            rest_cnt = row_cnt - e_obs[c].astype(int)
            keep = e_obs[c] & (rest_cnt >= rest_needed)
            if int(keep.sum()) >= min_item_n:
                x = E.loc[keep, c].to_numpy(dtype=float)
                rest = (rest_sum[keep] / rest_cnt[keep]).to_numpy(dtype=float)
                if x.std() > 0 and rest.std() > 0:
                    r = float(np.corrcoef(x, rest)[0, 1])
                    base[str(c)]["item_total_r"] = _num_or_none(r)
                base[str(c)]["item_total_r_n"] = int(keep.sum())

    def _result(estimable: bool, alpha: float | None, method: str,
                kept: list, reason: str | None, pair_summary: dict,
                psd: bool | None, min_eig: float | None,
                alpha_listwise: float | None, summary: str) -> dict:
        for c in numeric_cols:
            base[str(c)]["in_alpha"] = c in kept
            base[str(c)]["excluded_reason"] = excluded.get(str(c))
        return {
            "estimable": bool(estimable),
            "method": method,
            "not_estimable_reason": reason,
            "cronbach_alpha": _num_or_none(alpha) if alpha is not None else None,
            "alpha_listwise": (_num_or_none(alpha_listwise)
                               if alpha_listwise is not None else None),
            "items": [base[str(c)] for c in numeric_cols],
            "items_excluded": [{"item": k, "reason": v}
                               for k, v in excluded.items()],
            "n_items": n_items,
            "n_items_in_alpha": len(kept),
            "n_persons": n_persons,
            "n_complete": n_complete,
            "matrix_fill_rate": _num_or_none(fill_rate),
            "pair_n": pair_summary,
            "covariance_psd": psd,
            "min_eigenvalue": (_num_or_none(min_eig)
                               if min_eig is not None else None),
            "caveats": caveats,
            "summary": summary,
        }

    sparse_note = (f"matrix fill rate {fill_rate:.3f} "
                   f"({n_persons} persons x {n_items} items, "
                   f"{n_complete} complete cases)")
    empty_pairs = {"n_pairs": 0, "min": None, "median": None, "max": None,
                   "threshold": int(min_pair_n)}

    if len(eligible) < 2:
        reason = (f"fewer than 2 usable items ({len(eligible)} of {n_items} "
                  f"had >= {min_item_n} observed responses and non-zero "
                  f"variance); Cronbach's alpha is undefined")
        return _result(False, None, "not_estimable", [], reason, empty_pairs,
                       None, None, None,
                       f"Cronbach's alpha is not estimable: {reason}. "
                       f"Item-level statistics come from each item's "
                       f"available responses ({sparse_note}).")

    # ---- pairwise co-observation counts, then prune items whose overlap
    #      with the rest is too thin for a defensible covariance
    o = obs[eligible].astype(float)
    counts = pd.DataFrame(o.T.to_numpy() @ o.to_numpy(),
                          index=eligible, columns=eligible)
    kept = list(eligible)
    while True:
        sub = counts.loc[kept, kept].to_numpy()
        thin = (sub < min_pair_n) & ~np.eye(len(kept), dtype=bool)
        if not thin.any():
            break
        if len(kept) <= 2:
            kept = []
            break
        per_item = thin.sum(axis=1)
        drop_i = min(range(len(kept)),
                     key=lambda i: (-int(per_item[i]), n_used[kept[i]],
                                    str(kept[i])))
        excluded[str(kept[drop_i])] = (
            f"{int(per_item[drop_i])} of {len(kept) - 1} item pairs had "
            f"< {min_pair_n} jointly-observed responses")
        kept = kept[:drop_i] + kept[drop_i + 1:]

    # min overlap of every eligible item with the retained alpha set
    for c in eligible:
        others = [o_ for o_ in kept if o_ != c]
        if others:
            base[str(c)]["n_pair_min"] = int(counts.loc[c, others].min())

    if len(kept) < 2:
        reason = (f"no set of >= 2 items has at least {min_pair_n} "
                  f"jointly-observed responses for every item pair; the "
                  f"persons x items matrix is too sparse for a defensible "
                  f"internal-consistency estimate")
        caveats.append("CTT assumes a near-complete persons x items matrix; "
                       "this one is structurally sparse (adaptive item "
                       "assignment). Use IRT/CDM, which model sparsity "
                       "natively, for reliability-type claims.")
        return _result(False, None, "not_estimable", [], reason, empty_pairs,
                       None, None, None,
                       f"Cronbach's alpha is not estimable: {reason} "
                       f"({sparse_note}). Item-level statistics below are "
                       f"computed from each item's available responses.")

    k = len(kept)
    sub = counts.loc[kept, kept].to_numpy()
    off = sub[np.triu_indices(k, k=1)]  # unordered item pairs
    pair_summary = {
        "n_pairs": int(off.size),
        "min": int(off.min()) if off.size else None,
        "median": _num_or_none(np.median(off)) if off.size else None,
        "max": int(off.max()) if off.size else None,
        "threshold": int(min_pair_n),
    }

    S = X[kept].cov(min_periods=min_pair_n)
    S_arr = S.to_numpy(dtype=float)
    if not np.isfinite(S_arr).all():
        reason = ("the pairwise covariance matrix has non-finite entries "
                  "even after pruning thin item pairs")
        return _result(False, None, "not_estimable", [], reason, pair_summary,
                       None, None, None,
                       f"Cronbach's alpha is not estimable: {reason} "
                       f"({sparse_note}).")

    item_var_sum = float(np.trace(S_arr))
    total_var = float(S_arr.sum())
    if not np.isfinite(total_var) or total_var <= 0:
        reason = (f"the implied total-score variance is {total_var:.4g} "
                  f"(<= 0), so alpha has no defensible value; pairwise "
                  f"covariances estimated on different subsamples need not "
                  f"form a valid covariance matrix")
        return _result(False, None, "not_estimable", [], reason, pair_summary,
                       None, None, None,
                       f"Cronbach's alpha is not estimable: {reason} "
                       f"({sparse_note}).")

    alpha = (k / (k - 1)) * (1.0 - item_var_sum / total_var)

    # PSD diagnostic: pairwise covariances come from different subsamples,
    # so the assembled matrix can be indefinite - alpha is then only an
    # approximation and the paper must say so.
    psd: bool | None = None
    min_eig: float | None = None
    d_sd = np.sqrt(np.diag(S_arr))
    if np.all(d_sd > 0):
        R = S_arr / np.outer(d_sd, d_sd)
        min_eig = float(np.linalg.eigvalsh((R + R.T) / 2.0).min())
        psd = bool(min_eig >= -1e-8)

    # listwise comparison over all numeric items, when it exists at all
    alpha_listwise: float | None = None
    if n_complete >= min_item_n and n_items > 1:
        d = X.dropna()
        tot = d.sum(axis=1)
        tv = float(tot.var(ddof=1))
        if np.isfinite(tv) and tv > 0:
            alpha_listwise = float((n_items / (n_items - 1))
                                   * (1.0 - float(d.var(ddof=1).sum()) / tv))

    dropped_for_alpha = [c for c in numeric_cols if c not in kept]
    if dropped_for_alpha:
        caveats.append(
            f"alpha is computed on {k} of {n_items} items; "
            f"{len(dropped_for_alpha)} were excluded (see items_excluded).")
    if k < 0.75 * n_items:
        caveats.append(
            f"alpha refers to a {k}-item subset, not the full {n_items}-item "
            f"instrument; do not report it as the reliability of the whole "
            f"scale.")
    if n_complete == 0:
        caveats.append(
            "no person answered every item, so listwise-complete CTT is "
            "impossible on this matrix; alpha is pairwise-present.")
    if fill_rate < 0.9:
        caveats.append(
            "pairwise covariances are estimated on different subsamples of "
            "students (who saw which items is not random under adaptive "
            "assignment), so alpha is conditional on that mechanism and may "
            "be biased if data are not missing at random.")
    if psd is False:
        caveats.append(
            f"the pairwise covariance matrix is not positive semi-definite "
            f"(minimum eigenvalue of the implied correlation matrix "
            f"{min_eig:.3f}); no single covariance structure fits all "
            f"pairwise estimates, so alpha is an approximation.")

    scope = f"{k} items" if k == n_items else f"{k} of {n_items} items"
    summary = (
        f"Cronbach's alpha = {alpha:.3f} across {scope}, estimated by "
        f"pairwise-present covariance ({sparse_note}); every covariance "
        f"uses at least {pair_summary['min']} jointly-observed responses "
        f"(median {pair_summary['median']:.0f})."
    )
    if n_complete == 0:
        summary += (" Listwise-complete estimation is impossible here: no "
                    "student answered all items.")
    elif alpha_listwise is not None:
        summary += (f" Listwise-complete alpha on {n_complete} students is "
                    f"{alpha_listwise:.3f}.")
    if psd is False:
        summary += (" The assembled pairwise covariance matrix is not "
                    "positive semi-definite, so treat the value as "
                    "approximate.")

    return _result(True, alpha, "pairwise_present", kept, None, pair_summary,
                   psd, min_eig, alpha_listwise, summary)


def psy_omega(cfa_result):
    """P2: McDonald's omega from a :func:`psy_cfa` result.

    Unidimensional model
        omega = (sum lambda)^2 / ((sum lambda)^2 + sum theta),
        with standardized loadings and theta_i = 1 - lambda_i^2.

    Multi-factor model
        omega_total = (1'L Phi L'1) / (1'L Phi L'1 + sum theta),
        which needs the standardized latent covariance matrix Phi.

    This function used to run the unidimensional formula unconditionally,
    pooling every loading in ``cfa_result["loadings"]`` into one sum and
    ignoring the ``factor`` key each row carries. On a two-factor scale
    that is the same as asserting Phi = all-ones, i.e. that the factors
    correlate 1.0. One delivered paper reported omega-total 0.922 for a
    two-factor model whose loadings and alpha bound it at [0.885, 0.904];
    0.9206 is exactly what the unidimensional formula returns on those
    loadings, and reaching 0.922 with two factors would require phi ~
    0.98 against an alpha-implied 0.42.

    So: per-factor omega is always reported. ``omega_total`` is reported
    only when it is actually computable -- one factor, or several with a
    Phi from ``cfa_result["factor_cor"]``. Otherwise it is ``None`` and
    ``omega_total_reason`` says why. A ``None`` here is a refusal to
    guess; it must be reported as "not computed", never dropped.
    """
    rows = cfa_result.get("loadings") or []
    if not rows:
        return {
            "omega_total": None,
            "omega_total_reason": "CFA result carried no loadings.",
            "omega_by_factor": {},
            "n_items": 0,
            "n_factors": 0,
            "from_loadings": [],
        }

    # `factor` is absent only on results from the pre-2026-09 helper.
    by_factor: dict = {}
    for row in rows:
        by_factor.setdefault(str(row.get("factor", "_unnamed")), []).append(
            float(row["est_std"])
        )
    factors = sorted(by_factor)
    lams_all = [float(r["est_std"]) for r in rows]
    theta_total = sum(1.0 - l * l for l in lams_all)

    omega_by_factor = {}
    for f in factors:
        lam = by_factor[f]
        s = sum(lam)
        th = sum(1.0 - x * x for x in lam)
        denom = s * s + th
        omega_by_factor[f] = (s * s / denom) if denom else None

    out = {
        "omega_by_factor": omega_by_factor,
        "n_items": len(lams_all),
        "n_factors": len(factors),
        "items_per_factor": {f: len(by_factor[f]) for f in factors},
        "from_loadings": lams_all,
    }

    # Correlated residuals break the diagonal-Theta assumption in both
    # formulas, so refuse rather than under-report.
    resid = cfa_result.get("residual_cor") or []
    if any(abs(float(r.get("est_std") or 0.0)) > 1e-8 for r in resid):
        out["omega_total"] = None
        out["omega_total_reason"] = (
            f"The model declares {len(resid)} correlated residual(s); "
            "omega assumes a diagonal residual matrix. Report per-factor "
            "omega, or compute omega from the model-implied covariance."
        )
        return out

    if len(factors) == 1:
        out["omega_total"] = omega_by_factor[factors[0]]
        out["omega_total_reason"] = "Unidimensional model."
        return out

    phi = _phi_matrix(cfa_result.get("factor_cor"), factors)
    if phi is None:
        out["omega_total"] = None
        out["omega_total_reason"] = (
            f"Model spans {len(factors)} factors ({', '.join(factors)}) and "
            "the CFA result carries no standardized factor covariances, so "
            "omega-total is not identified from the loadings alone. "
            "Per-factor omega is reported instead."
        )
        return out

    # 1'L Phi L'1 == sum_{j,k} (sum lambda in j)(sum lambda in k) phi_jk
    sums = {f: sum(by_factor[f]) for f in factors}
    common = 0.0
    for j in factors:
        for k in factors:
            common += sums[j] * sums[k] * phi[j][k]
    denom = common + theta_total
    out["omega_total"] = (common / denom) if denom else None
    out["omega_total_reason"] = (
        f"Multi-factor omega-total over {len(factors)} factors using the "
        "standardized factor covariance matrix."
    )
    out["factor_cor_used"] = {f"{j}~~{k}": phi[j][k] for j in factors for k in factors if j < k}
    return out


def _phi_matrix(factor_cor, factors):
    """Build a symmetric standardized Phi from ``factor_cor`` rows.

    Returns ``None`` if any off-diagonal pair is missing -- a partial Phi
    would have to be completed by assumption, and assuming is what
    produced the 0.922.
    """
    if not factor_cor:
        return None
    phi = {j: {k: (1.0 if j == k else None) for k in factors} for j in factors}
    for row in factor_cor:
        a, b = str(row.get("f1")), str(row.get("f2"))
        if a not in phi or b not in phi:
            continue
        try:
            v = float(row.get("est_std"))
        except (TypeError, ValueError):
            continue
        phi[a][b] = v
        phi[b][a] = v
    for j in factors:
        for k in factors:
            if phi[j][k] is None:
                return None
    return phi


def psy_cfa(items_df, model, estimator="MLR", ordered=None):
    """P3: single-group CFA (lavaan, FIML). Returns fit + std loadings.

    Phase 1e (approved spec revision, ordinal CFA with WLSMV primary): pass
    ordered=ITEM_COLUMNS when the locked spec declares ordinal items
    (estimator_plan.ordinal_items: true). cfa_fit.R then marks those
    indicators as ordered, fits WLSMV and reports the estimator it used in
    the "estimator" result key; estimator is otherwise the ML-family default
    (MLR) for the labelled numeric sensitivity analysis. The default is None,
    so existing callers are unchanged.
    """
    try:
        from src.r_bridge import run_r_script
    except ModuleNotFoundError:  # copied flat into a run output dir
        from r_bridge import run_r_script

    payload = {
        "items": _items_payload(items_df),
        "model": model,
        "estimator": estimator,
    }
    if ordered:
        payload["ordered"] = [str(name) for name in ordered]
    return run_r_script("cfa_fit.R", payload)


def psy_invariance(items_df, group, model, ordered=None):
    """P6: configural->metric->scalar ladder (lavaan, Chen 2007 rules).

    Phase 1e: pass ordered=ITEM_COLUMNS when the locked spec declares ordinal
    items (estimator_plan.ordinal_items: true). invariance_ladder.R then fits
    the ladder with WLSMV on thresholds (thresholds instead of intercepts at
    the scalar step), which is the approved primary analysis; the numeric/MLR
    ladder is the labelled sensitivity. The default is None, so existing
    callers are unchanged.

    Rows whose grouping value is missing are dropped, and how many were
    dropped is reported as ``n_dropped_missing_group`` alongside the
    surviving per-group counts.

    This used to be ``str(g)`` for every non-``None`` value. A float
    ``nan`` is not ``None``, so ``str(nan)`` produced the literal group
    label ``'nan'`` and lavaan fitted it as a real third group. One
    delivered paper's ladder ran with most of its cases inside that
    phantom group, and the paper attached its precision claim to the
    full-sample count rather than to the two substantive groups.
    """
    import math

    try:
        from src.r_bridge import run_r_script
    except ModuleNotFoundError:  # copied flat into a run output dir
        from r_bridge import run_r_script

    # Round-3 defensive contract: a caller that passes the COLUMN NAME instead
    # of the grouping values would otherwise iterate the letters of the name
    # and record a meaningless ladder. Name the mistake instead.
    if isinstance(group, str):
        raise ValueError(
            "psy_invariance: group must be the grouping Series or a sequence of "
            "labels, not the column name " + repr(group) + "; pass " + repr(group)
            + " column values (e.g. items_df.assign(group=raw[" + repr(group) + "])"
            "['group'] or raw[" + repr(group) + "])."
        )
    raw = list(group)

    def _missing(g) -> bool:
        if g is None:
            return True
        if isinstance(g, float) and math.isnan(g):
            return True
        # pandas NA / numpy nan / the string forms a CSV round-trip makes.
        try:
            if pd.isna(g):
                return True
        except (TypeError, ValueError):
            pass
        return str(g).strip().lower() in {"", "nan", "none", "<na>", "na"}

    keep = [i for i, g in enumerate(raw) if not _missing(g)]
    n_dropped = len(raw) - len(keep)
    labels = [str(raw[i]) for i in keep]

    kept_df = items_df.iloc[keep] if hasattr(items_df, "iloc") else items_df

    counts: dict = {}
    for lab in labels:
        counts[lab] = counts.get(lab, 0) + 1

    if len(counts) < 2:
        return {
            "error": (
                "invariance ladder needs at least 2 non-missing groups; got "
                f"{len(counts)} ({', '.join(sorted(counts)) or 'none'}) after "
                f"dropping {n_dropped} row(s) with a missing grouping value."
            ),
            "n_dropped_missing_group": n_dropped,
            "group_counts": counts,
            "n_analyzed": len(labels),
        }

    payload = {
        "items": _items_payload(kept_df),
        "group": labels,
        "model": model,
    }
    if ordered:
        payload["ordered"] = [str(name) for name in ordered]
    result = run_r_script("invariance_ladder.R", payload, timeout_s=1200)

    if isinstance(result, dict):
        result["n_dropped_missing_group"] = n_dropped
        result["group_counts"] = counts
        # The n the ladder actually ran on. Reporting the pre-drop n
        # beside these fit statistics is the defect this field exists to
        # make impossible.
        result["n_analyzed"] = len(labels)
        # Round-3 contract: invariance_ladder.R returns steps as a NAMED list
        # (a JSON object, i.e. a dict in Python). Generated analysis code has
        # repeatedly assumed a LIST of step dicts and iterated the dict's keys,
        # raising "'str' object has no attribute 'get'" (r3 ho_psy_interest:
        # P6_invariance stayed empty, which then made the required invariance
        # table unbuildable). Normalise to a LIST of step dicts, each carrying
        # its step name, and keep the named mapping under steps_by_name for
        # readers that prefer it. The table builder already accepts both.
        steps = result.get("steps")
        if isinstance(steps, dict):
            normalised: list = []
            for name, payload in steps.items():
                if isinstance(payload, dict):
                    entry = dict(payload)
                else:
                    entry = {"value": payload}
                entry.setdefault("step", str(name))
                normalised.append(entry)
            result["steps"] = normalised
            result["steps_by_name"] = {str(k): v for k, v in steps.items()}
        elif isinstance(steps, list):
            normalised = []
            for entry in steps:
                if isinstance(entry, dict):
                    normalised.append(entry)
                elif isinstance(entry, str):
                    normalised.append({"step": entry})
                else:
                    normalised.append({"value": entry})
            if any(isinstance(entry, str) for entry in steps):
                result["steps"] = normalised
    return result


def psy_grm(items_df, itemtype="graded"):
    """P4: IRT calibration (mirt GRM for Likert; "2PL" for binary)."""
    import numpy as np

    try:
        from src.r_bridge import run_r_script
    except ModuleNotFoundError:  # copied flat into a run output dir
        from r_bridge import run_r_script

    payload = {}
    for c in items_df.columns:
        v = items_df[c]
        payload[str(c)] = [None if (isinstance(x, float) and np.isnan(x))
                           else int(x) for x in v.tolist()]
    return run_r_script("irt_grm.R", {"items": payload,
                                      "itemtype": itemtype},
                        timeout_s=1200)


_MISSING_DIF_GROUP_STRINGS = frozenset({"", "nan", "none", "<na>", "na"})
_WHOLE_FLOAT_STR_RE = re.compile(r"^[+-]?\d+\.0+$")


def _canon_dif_group_label(value):
    """Canonicalize group labels for psy_dif (float 1.0 -> '1', missing -> None)."""
    import math

    if value is None or value is pd.NA:
        return None
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        number = float(value)
        if math.isnan(number) or not math.isfinite(number):
            return None
        return str(int(number)) if number.is_integer() else str(number)
    text = str(value).strip()
    if text.lower() in _MISSING_DIF_GROUP_STRINGS:
        return None
    if _WHOLE_FLOAT_STR_RE.fullmatch(text):
        return str(int(float(text)))
    return text


def psy_dif(items_df, group, levels=None):
    """P5: ordinal logistic DIF (McFadden-scaled effect bands .02/.05).

    levels: optional grouping levels to restrict the facet to (e.g. the two
    largest levels). The restriction is applied HERE, before the R model, so
    the returned n and groups table still describe the students the models
    actually analysed; a caller that instead pre-filters and then overwrites
    n with len(sub_items) records the pre-listwise subset size and publishes
    two n for one facet (round-2 psy_hsls: 7,977 text vs 7,694 note). The
    recorded block is the helper's own result; do not overwrite its "n".
    """
    import numpy as np

    try:
        from src.r_bridge import run_r_script
    except ModuleNotFoundError:  # copied flat into a run output dir
        from r_bridge import run_r_script

    canon_levels = None
    if levels is not None:
        canon_levels = [_canon_dif_group_label(level) for level in levels]
        wanted = {level for level in canon_levels if level is not None}
        labels = [_canon_dif_group_label(g) for g in list(group)]
        keep = [
            index
            for index, label in enumerate(labels)
            if label is not None and label in wanted
        ]
        if not keep:
            raise ValueError(
                "psy_dif: no row matches the requested levels "
                + repr(sorted(wanted))
            )
        items_df = items_df.iloc[keep].reset_index(drop=True)
        group = [labels[index] for index in keep]
    else:
        group = [_canon_dif_group_label(g) for g in list(group)]

    payload = {}
    for c in items_df.columns:
        v = items_df[c]
        payload[str(c)] = [None if (isinstance(x, float) and np.isnan(x))
                           else int(x) for x in v.tolist()]
    result = run_r_script("dif_ordinal.R", {
        "items": payload,
        "group": [None if g is None else str(g) for g in list(group)],
    }, timeout_s=1200)
    if canon_levels is not None and isinstance(result, dict):
        result["levels_used"] = [lv for lv in canon_levels if lv is not None]
    return result


def psy_cdm(responses_df, q_matrix, attributes, model="DINA"):
    """P7: cognitive diagnosis (DINA/GDINA via the R CDM package).

    responses_df: binary (0/1/NaN) student x item frame.
    q_matrix: {item_name: [1-based attribute indices]}.
    Structural sparsity (NaN) is handled natively - never impute.
    """
    import numpy as np

    try:
        from src.r_bridge import run_r_script
    except ModuleNotFoundError:  # copied flat into a run output dir
        from r_bridge import run_r_script

    payload = {}
    for c in responses_df.columns:
        v = responses_df[c]
        payload[str(c)] = [None if (isinstance(x, float) and np.isnan(x))
                           else int(x) for x in v.tolist()]
    return run_r_script("cdm_fit.R", {
        "responses": payload,
        "q_matrix": {str(k): list(v) for k, v in q_matrix.items()},
        "attributes": list(attributes),
        "model": model,
    }, timeout_s=1200)


# ---------------------------------------------------------------------------
# Design-based inference (audit issue 3, estimator side)
# ---------------------------------------------------------------------------
#
# The dataset registry declares what the sampling design can support
# (survey_design: weights / strata / PSU / replicate weights / cluster), and
# src/design_conformance.py checks a manuscript's claims against it. These are
# the estimators those claims would need, so a paper that IS allowed to claim a
# design-based result has a way to compute one.
#
# Everything here is dependency-free (numpy/pandas only) because this module is
# copied into the sandbox flat, where src.* imports do not exist.


def design_effect_factor(icc: float, mean_cluster_size: float) -> float:
    """Kish design effect 1 + (m - 1) * rho.

    The factor by which a variance computed as if observations were
    independent understates the true variance when they are clustered. It is
    the honest fallback when clusters exist but their identifiers do not: the
    point estimate is unaffected, the interval is not.

    floored at 1.0 -- under this model clustering can only inflate a variance.
    """
    if icc < 0:
        raise ValueError("icc must be non-negative")
    if mean_cluster_size < 1:
        raise ValueError("mean_cluster_size must be at least 1")
    return max(1.0, 1.0 + (float(mean_cluster_size) - 1.0) * float(icc))


def design_effect_ci(
    estimate: float,
    se_naive: float,
    icc: float,
    mean_cluster_size: float,
    alpha: float = 0.05,
) -> dict:
    """An interval inflated by the design effect, with its inputs recorded.

    Every returned field names where it came from, so a manuscript can state
    the ICC and the cluster size the interval rests on rather than quoting a
    number whose provenance is lost.
    """
    import numpy as np
    from scipy import stats

    deff = design_effect_factor(icc, mean_cluster_size)
    se = float(se_naive) * float(np.sqrt(deff))
    z = float(stats.norm.ppf(1.0 - alpha / 2.0))
    return {
        "estimate": float(estimate),
        "se_naive": float(se_naive),
        "se_design": se,
        "design_effect": deff,
        "ci_lower": float(estimate) - z * se,
        "ci_upper": float(estimate) + z * se,
        "alpha": alpha,
        "icc": float(icc),
        "mean_cluster_size": float(mean_cluster_size),
    }


def weighted_mean_ci(
    values,
    weights,
    alpha: float = 0.05,
    cluster_ids=None,
) -> dict:
    """Weighted mean with a design-based standard error.

    Uses the weighted variance and, when cluster identifiers are supplied, the
    design effect from the observed cluster structure. Without weights the
    result is the ordinary mean and its normal-approximation interval, so a
    caller that has no weights gets an unweighted answer that says so
    (weighted=False) rather than a silent one.
    """
    import numpy as np

    v = np.asarray(values, dtype=float)
    raw_w = None if weights is None else np.asarray(weights, dtype=float)
    # Length is checked BEFORE the NaN mask: masking first turns a caller's
    # length mistake into an IndexError, which reads like a library bug.
    if raw_w is not None and raw_w.shape[0] != v.shape[0]:
        raise ValueError("weights and values must have the same length")
    mask = ~np.isnan(v)
    v = v[mask]
    if v.size == 0:
        raise ValueError("values is empty after dropping NaN")
    w = None if raw_w is None else raw_w[mask]
    if w is not None:
        if np.any(np.isnan(w)):
            raise ValueError("weights must not contain NaN")
        if np.any(w < 0):
            raise ValueError("weights must be non-negative")
        if w.sum() <= 0:
            raise ValueError("weights must sum to a positive number")
        w_norm = w / w.sum()
        mean = float(np.sum(w_norm * v))
        var = float(np.sum(w_norm * (v - mean) ** 2))
        n_eff = float(1.0 / np.sum(w_norm**2))
    else:
        mean = float(v.mean())
        var = float(v.var(ddof=1)) if v.size > 1 else 0.0
        n_eff = float(v.size)

    se = float(np.sqrt(var / max(n_eff, 1.0)))
    out = {
        "mean": mean,
        "se": se,
        "n": int(v.size),
        "effective_n": n_eff,
        "weighted": w is not None,
    }

    if cluster_ids is not None and w is not None:
        ids = np.asarray(cluster_ids, dtype=object)[mask]
        n_clusters = int(np.unique(ids).size)
        if n_clusters > 1:
            m = v.size / n_clusters
            icc = compute_icc(v, ids).get("icc", 0.0) or 0.0
            deff = design_effect_factor(icc, m)
            out.update(
                {
                    "n_clusters": n_clusters,
                    "mean_cluster_size": m,
                    "icc": icc,
                    "design_effect": deff,
                    "se": se * float(np.sqrt(deff)),
                    "se_naive": se,
                }
            )

    try:
        from scipy import stats

        z = float(stats.norm.ppf(1.0 - alpha / 2.0))
        out["ci_lower"] = out["mean"] - z * out["se"]
        out["ci_upper"] = out["mean"] + z * out["se"]
        out["alpha"] = alpha
    except Exception:  # noqa: BLE001 - scipy absent in some sandboxes
        pass
    return out


def cluster_robust_ols_se(X, y, cluster_ids, add_intercept: bool = True) -> dict:
    """Cluster-robust (CR1) standard errors for ordinary least squares.

    The point estimates are the usual OLS ones; only the variance changes.
    This is the estimator a paper needs to say "cluster-robust standard
    errors" and mean it -- in particular for ELS:2002, whose F1SCH_ID is a real
    school identifier.

    Args:
        X: (n, p) predictors (a DataFrame or array).
        y: (n,) outcome.
        cluster_ids: (n,) cluster label per row.
        add_intercept: prepend a column of ones.

    Returns:
        dict with coefficients, CR1 standard errors, the naive OLS standard
        errors, the number of clusters, and the ratio between them (a large
        ratio is the evidence that clustering mattered).
    """
    import numpy as np

    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    ids = np.asarray(cluster_ids, dtype=object)
    if X.ndim != 2 or y.ndim != 1 or X.shape[0] != y.shape[0]:
        raise ValueError("X, y and cluster_ids must share a row count")
    if ids.shape[0] != y.shape[0]:
        raise ValueError("cluster_ids must have one entry per row")
    if add_intercept:
        X = np.column_stack([np.ones(X.shape[0]), X])

    keep = np.isfinite(y) & np.all(np.isfinite(X), axis=1)
    X, y, ids = X[keep], y[keep], ids[keep]
    n, p = X.shape
    if n <= p:
        raise ValueError(f"not enough rows ({n}) for {p} parameters")

    xtx_inv = np.linalg.pinv(X.T @ X)
    beta = xtx_inv @ X.T @ y
    resid = y - X @ beta

    meat = np.zeros((p, p), dtype=float)
    clusters = np.unique(ids)
    for cluster in clusters:
        rows = ids == cluster
        score = X[rows].T @ resid[rows]
        meat += np.outer(score, score)
    g = len(clusters)
    if g < 2:
        raise ValueError("cluster-robust SEs need at least two clusters")
    correction = (g / (g - 1.0)) * ((n - 1.0) / (n - p))
    cov_cr = correction * (xtx_inv @ meat @ xtx_inv)
    sigma2 = float(resid @ resid) / (n - p)
    cov_naive = sigma2 * xtx_inv

    se_cr = np.sqrt(np.clip(np.diag(cov_cr), 0.0, None))
    se_naive = np.sqrt(np.clip(np.diag(cov_naive), 0.0, None))
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(se_naive > 0, se_cr / se_naive, np.nan)
    return {
        "coefficients": beta.tolist(),
        "se_cluster_robust": se_cr.tolist(),
        "se_naive": se_naive.tolist(),
        "se_ratio": ratio.tolist(),
        "n": int(n),
        "n_clusters": int(g),
        "n_parameters": int(p),
    }


# ---------------------------------------------------------------------------
# M1 regression adjustment (certified helper)
# ---------------------------------------------------------------------------
# Phase 1h section 3 (J3): the causal-regression-adjustment skill shows
# regression_adjustment_ate as implementation guidance, and a 1g cell's
# generated code called analysis_helpers.regression_adjustment_ate, which did
# not exist ("module 'analysis_helpers' has no attribute
# 'regression_adjustment_ate'"). No certification existed for M1's regression
# adjustment although M1 is a declared method. This is that certified helper:
# a statsmodels outcome model with cluster-robust inference on the treatment
# coefficient. Generated code calls it; it does not re-implement M1.


def regression_adjustment_ate(
    df: pd.DataFrame,
    treatment_col: str,
    outcome_col: str,
    covariates,
    cluster_col=None,
    family="gaussian",
    #: DEFAULT_ALPHA is defined below this helper in the module; the value is
    #: the same 95% level (kept literal so the signature is evaluable here).
    alpha: float = 0.05,
):
    """M1 regression-adjustment average treatment effect (g-computation).

    Phase 1h J3: the generated ITR code calls this helper with
    (df, treatment_col=..., outcome_col=..., covariates=..., cluster_col=...,
    family=...). It fits ONE outcome model with the binary treatment plus the
    adjustment covariates, predicts each row's potential outcome under
    treatment 0 and treatment 1 on the same analytic sample, and reports the
    g-computation/regression-adjusted ATE = mean(pred1 - pred0). For the
    canonical linear (gaussian OLS) and identity-link binomial models the
    g-computation estimate equals the treatment coefficient; both are reported
    (ate and ate_coefficient) and a disagreement is a hard error, never a
    silent fallback.

    Inference: cluster-robust (cov_type='cluster') on the treatment
    coefficient when cluster_col is given, HC3 otherwise; se is reported with
    the CI at the alpha level. This is deterministic: no resampling and no
    random_state is needed or used.

    Fail-closed rules:
    - a missing treatment/outcome/covariate/cluster column is an error naming
      the column; a requested cluster_col that does not exist is never
      silently treated as unclustered;
    - a non-numeric covariate is a hard error that names the column (never
      silent coercion);
    - the treatment must be binary 0/1 with both classes present;
    - family must be gaussian or binomial;
    - an identity-link GLM failure propagates; it is not repaired with OLS.

    Returns the shape the causal-regression-adjustment skill's output schema
    names plus the certified additions:
    {"ate", "se", "ci_lower", "ci_upper", "cluster_se_method", "family",
     "ate_coefficient", "n", "n_treated", "n_control", "estimand",
     "model_diagnostics": {"outcome_model_r2", "residual_normality_p", "n",
     "n_covariates"}, "model_summary"}.
    """
    import numpy as np
    import statsmodels.api as sm
    from scipy import stats as _stats

    treatment_col = str(treatment_col)
    outcome_col = str(outcome_col)
    covariates = [str(column) for column in (covariates or [])]
    if not treatment_col or not outcome_col:
        raise ValueError("regression_adjustment_ate needs a treatment and an outcome column")
    for column in [treatment_col, outcome_col] + covariates:
        if column not in df.columns:
            raise ValueError(f"regression_adjustment_ate: column {column!r} is absent")
    family_key = str(family or "gaussian").lower()
    if family_key not in ("gaussian", "binomial"):
        raise ValueError(
            "regression_adjustment_ate: family must be 'gaussian' or 'binomial', "
            f"got {family!r}"
        )
    cluster_requested = cluster_col is not None and str(cluster_col) != ""
    if cluster_requested and str(cluster_col) not in df.columns:
        raise ValueError(
            "regression_adjustment_ate: cluster_col "
            + repr(str(cluster_col)) + " is absent; an unclustered interval is "
            "not a silent substitute for a requested cluster-robust interval"
        )
    select = [outcome_col, treatment_col] + covariates
    cluster_given = cluster_requested
    if cluster_given:
        select.append(str(cluster_col))
    frame = df[select].dropna().copy()
    if len(frame) < len(covariates) + 3:
        raise ValueError(
            "regression_adjustment_ate: too few complete rows after dropna "
            f"({len(frame)}) for {len(covariates) + 2} parameters"
        )
    try:
        numeric = frame[[outcome_col, treatment_col] + covariates].apply(
            pd.to_numeric, errors="raise"
        )
    except (ValueError, TypeError) as exc:
        bad_columns = []
        for column in [outcome_col, treatment_col] + covariates:
            try:
                pd.to_numeric(frame[column], errors="raise")
            except (ValueError, TypeError):
                bad_columns.append(column)
        raise ValueError(
            "regression_adjustment_ate: non-numeric values reached the model in "
            + ", ".join(bad_columns or [outcome_col])
            + f"; encode the covariate first ({exc})"
        ) from exc
    bad = list(numeric.columns[numeric.isna().any()])
    if bad:
        raise ValueError(
            "regression_adjustment_ate: non-numeric values reached the model in "
            + ", ".join(bad)
        )
    y = numeric[outcome_col].astype(float).to_numpy()
    treatment = numeric[treatment_col].astype(float).to_numpy()
    treatment_values = np.unique(treatment)
    if not np.array_equal(treatment_values, np.array([0.0, 1.0])):
        raise ValueError(
            "regression_adjustment_ate: treatment_col "
            + repr(treatment_col) + " must be binary 0/1 with both classes "
            "present for the regression-adjusted ATE; observed values: "
            + np.array2string(treatment_values)
        )
    X = numeric[[treatment_col] + covariates].astype(float)
    X = sm.add_constant(X, has_constant="add")
    groups = None
    if cluster_given:
        groups = frame[str(cluster_col)].to_numpy()
        if len(np.unique(groups)) < 2:
            raise ValueError(
                "regression_adjustment_ate: cluster_col has fewer than two clusters"
            )
    if family_key == "binomial":
        # Logit link, NOT the identity link the skill's pitfall section names:
        # an identity-link binomial GLM can predict probabilities outside [0,1]
        # and on real ELS/HSLS data returns a degenerate zero-SE interval. The
        # certified risk difference is the g-computation average marginal
        # effect below, with a delta-method interval on the cluster/HC3
        # covariance of the logit model.
        model = sm.GLM(y, X, family=sm.families.Binomial())
    else:
        model = sm.OLS(y, X)
    if groups is not None:
        fitted = model.fit(cov_type="cluster", cov_kwds={"groups": groups})
        se_method = "cluster_robust"
    else:
        fitted = model.fit(cov_type="HC3")
        se_method = "hc3"
    # G-computation on the analytic sample: predict each row's potential
    # outcome under treatment 0 and treatment 1 with the SAME fitted model.
    X0 = X.copy()
    X1 = X.copy()
    X0[treatment_col] = 0.0
    X1[treatment_col] = 1.0
    pred0 = np.asarray(fitted.predict(X0), dtype=float)
    pred1 = np.asarray(fitted.predict(X1), dtype=float)
    if not (np.isfinite(pred0).all() and np.isfinite(pred1).all()):
        raise RuntimeError(
            "regression_adjustment_ate: potential-outcome predictions are not finite"
        )
    ate_gcomp = float(np.mean(pred1 - pred0))
    se_method = "cluster_robust" if groups is not None else "hc3"
    if family_key == "binomial":
        # Delta-method SE for the average marginal risk difference on the
        # fitted (cluster-robust or HC3) logit covariance.
        cov = np.asarray(fitted.cov_params(), dtype=float)
        gradient = np.mean(
            (pred1 * (1.0 - pred1))[:, None] * X1.to_numpy(dtype=float)
            - (pred0 * (1.0 - pred0))[:, None] * X0.to_numpy(dtype=float),
            axis=0,
        )
        variance = float(gradient @ cov @ gradient)
        if not np.isfinite(variance) or variance <= 0:
            raise RuntimeError(
                "regression_adjustment_ate: the delta-method variance for the "
                "risk difference is not positive and finite"
            )
        se = float(np.sqrt(variance))
        z = float(_stats.norm.ppf(1.0 - alpha / 2.0))
        lower = ate_gcomp - z * se
        upper = ate_gcomp + z * se
        link_scale_coefficient = float(fitted.params[treatment_col])
    else:
        ate_coefficient = float(fitted.params[treatment_col])
        if abs(ate_gcomp - ate_coefficient) > 1e-6:
            raise RuntimeError(
                "regression_adjustment_ate: g-computation ate "
                + repr(ate_gcomp) + " disagrees with the treatment coefficient "
                + repr(ate_coefficient) + "; refusing to report a mixed estimand"
            )
        se = float(fitted.bse[treatment_col])
        if not np.isfinite(se) or se <= 0:
            raise RuntimeError(
                "regression_adjustment_ate: the model-based treatment SE is not "
                "positive and finite"
            )
        conf = fitted.conf_int(alpha=alpha)
        lower, upper = conf.loc[treatment_col]
    if not (np.isfinite(ate_gcomp) and np.isfinite(se)
            and np.isfinite(float(lower)) and np.isfinite(float(upper))):
        raise RuntimeError(
            "regression_adjustment_ate: the ATE, SE or CI is not finite"
        )
    if family_key == "binomial":
        null_deviance = float(getattr(fitted, "null_deviance", 0.0) or 0.0)
        deviance = float(getattr(fitted, "deviance", 0.0) or 0.0)
        r2 = 1.0 - deviance / null_deviance if null_deviance > 0 else float("nan")
        residual_normality_p = None
    else:
        r2 = float(getattr(fitted, "rsquared", float("nan")))
        resid = np.asarray(getattr(fitted, "resid", []), dtype=float)
        if resid.size >= 8:
            try:
                residual_normality_p = float(_stats.normaltest(resid).pvalue)
            except Exception:  # noqa: BLE001 - a diagnostic never blocks the estimate
                residual_normality_p = None
        else:
            residual_normality_p = None
    result = {
        "ate": ate_gcomp,
        "se": se,
        "ci_lower": float(lower),
        "ci_upper": float(upper),
        "cluster_se_method": se_method,
        "family": family_key,
        "link": "identity" if family_key == "gaussian" else "logit",
        "estimand": "ATE (g-computation, regression-adjusted)",
        "n": len(frame),
        "n_treated": int(np.sum(treatment == 1.0)),
        "n_control": int(np.sum(treatment == 0.0)),
        "model_diagnostics": {
            "outcome_model_r2": r2,
            "residual_normality_p": residual_normality_p,
            "n": len(frame),
            "n_covariates": len(covariates),
        },
        "model_summary": str(fitted.summary()),
    }
    if family_key == "binomial":
        result["link_scale_coefficient"] = link_scale_coefficient
    else:
        result["ate_coefficient"] = ate_coefficient
    return result


# ---------------------------------------------------------------------------
# M1 regression adjustment for the ATT (PHASE1I section 4.5, K2)
# ---------------------------------------------------------------------------
# K2: x4college's Table 2 printed regression adjustment as ATT .034 with
# SE .119 -- about 17x too large -- because the generated code hand-rolled a
# statsmodels OLS with cov_type="cluster" on a rank-deficient design. The
# certified helper covers the ATE only, so the model rewrote it. This is the
# shipped ATT estimator: marginal standardization over the TREATED, with
# cluster-robust (default) or cluster-bootstrap inference. Generated code calls
# it; it does not re-implement M1.


def _reference_code_dummy_groups(
    frame: "pd.DataFrame", covariates: list[str]
) -> tuple["pd.DataFrame", list[str], dict[str, str]]:
    """Round 3 K3: drop one reference level per FULL binary dummy group.

    The certified unpenalised estimators require a full-column-rank design and
    correctly refuse a pseudo-inverse. A generated analysis can hand them a
    frame carrying every level of a one-hot group (X1SEX_Female AND X1SEX_Male,
    all RACE levels, ...), which is rank-deficient because each complete group
    sums to one and duplicates the intercept. This helper reference-codes such
    groups deterministically BEFORE the estimator:

    * a group is the covariate-name prefix before the first underscore
      (X1SEX_Male -> X1SEX);
    * it is treated as a complete one-hot group only when it has >= 2 columns,
      every column is binary 0/1, and each row sums to exactly 1;
    * the reference level is the most frequent level in the frame (ties broken
      by column name), recorded so Methods can name it;
    * only covariates are touched; the treatment and outcome are never dropped.

    The fix trial (2026-11-10): when a prefix has no complete 0/1 group, the
    same test is made once more over its columns whose values all lie in
    [0, 1]. A generated frame can hold imputed fractions in a one-hot group --
    round 2's x1mtheff_itr carried the same six fractions in 2,923 of its
    15,518 rows of X1PAREDU, where the parent-education level was missing.
    Such a group still sums to one in every row, so it duplicates the
    intercept exactly as a 0/1 group does; the 0/1 condition alone skipped it
    and the design was refused (rank 21 of 22). The 0/1 test comes first and
    is unchanged, so every design it reference-coded before is coded the same
    way. A group whose rows do not all sum to one (a missing level left at all
    zeros) is untouched, as before: it is not collinear with the intercept.

    Returns (frame, remaining covariates, reference_levels mapping
    group-prefix -> dropped column). A frame without complete dummy groups is
    returned unchanged, so already-coded designs keep their old behaviour.
    """
    if not covariates:
        return frame, list(covariates), {}
    binary_groups: dict[str, list[str]] = {}
    unit_groups: dict[str, list[str]] = {}
    for column in covariates:
        if column not in frame.columns:
            continue
        values = pd.to_numeric(frame[column], errors="coerce").dropna()
        if values.empty:
            continue
        prefix = str(column).split("_", 1)[0]
        if set(values.unique().tolist()).issubset({0.0, 1.0}):
            binary_groups.setdefault(prefix, []).append(str(column))
        if float(values.min()) >= -1e-9 and float(values.max()) <= 1.0 + 1e-9:
            unit_groups.setdefault(prefix, []).append(str(column))

    def complete(columns: list[str]) -> bool:
        if len(columns) < 2:
            return False
        try:
            sums = frame[columns].sum(axis=1, skipna=False)
        except (TypeError, ValueError):
            return False
        return bool(((sums >= 1.0 - 1e-9) & (sums <= 1.0 + 1e-9)).all())

    reference_levels: dict[str, str] = {}
    for prefix, unit_columns in unit_groups.items():
        # The 0/1 columns first (the rule as it was), then every [0, 1] column.
        for columns in (binary_groups.get(prefix, []), unit_columns):
            if not complete(columns):
                continue
            counts = frame[columns].mean(numeric_only=True)
            maximum = counts.max()
            candidates = sorted(
                column for column in columns if counts[column] >= maximum - 1e-12
            )
            reference_levels[prefix] = candidates[0]
            break
    if not reference_levels:
        return frame, list(covariates), {}
    remaining = [
        column for column in covariates if column not in reference_levels.values()
    ]
    return frame, remaining, reference_levels


def regression_adjustment_att(
    df: pd.DataFrame,
    treatment_col: str,
    outcome_col: str,
    covariates,
    cluster_col=None,
    family="gaussian",
    alpha: float = 0.05,
    cluster_bootstrap=None,
    random_state: int = 42,
):
    """M1 regression-adjustment ATT: marginal standardization over the treated.

    Phase 1i section 4.5 (K2). A single outcome model is fitted on the analytic
    sample, Y ~ T + adjustment covariates, and the ATT is the mean, over the
    TREATED rows only, of the predicted potential-outcome difference:

        ATT_hat = mean_{i: T_i = 1} ( y_hat(T=1, X_i) - y_hat(T=0, X_i) )

    For the canonical linear (gaussian OLS) model the standardization equals
    the treatment coefficient; both are reported (att and att_coefficient) and
    a disagreement is a hard error, never a silent fallback. For a binary
    outcome the certified path is a logit GLM plus a delta-method interval on
    its (cluster-robust) covariance; the risk difference is the marginal
    standardization, not the log-odds coefficient.

    Inference:
      * cluster-robust on the fitted covariance when cluster_col is given
        (cov_type="cluster"), HC3 otherwise -- the delta-method SE for the
        ATT's standardization;
      * cluster-bootstrap percentile inference when cluster_bootstrap is an
        integer: that many cluster resamples, random_state fixed, failed
        replicates skipped and counted. A requested bootstrap that yields too
        few valid replicates is an error, never a silent fallback to the
        analytic SE.

    Fail-closed rules (the same discipline as regression_adjustment_ate):
      * a missing treatment/outcome/covariate/cluster column is an error naming
        the column; a requested cluster_col that does not exist is never
        silently treated as unclustered;
      * a non-numeric covariate is a hard error that names the column;
      * the treatment must be binary 0/1 with both classes present;
      * the design matrix the estimator receives must have full column rank.
        A rank-deficient matrix is a hard error that names the dependent
        columns (PHASE1I K3: reference-code the categorical covariates first);
        it is never fitted with a pseudo-inverse and reported as an estimate.

    Returns (the causal-regression-adjustment skill's estimate shape):
    {"att", "se", "ci_lower", "ci_upper", "cluster_se_method", "family",
     "link", "att_coefficient", "n", "n_treated", "n_control", "estimand",
     "model_diagnostics": {"outcome_model_r2", "residual_normality_p", "n",
     "n_covariates"}, "model_summary"}.
    """
    import numpy as np
    import statsmodels.api as sm
    from scipy import stats as _stats

    treatment_col = str(treatment_col)
    outcome_col = str(outcome_col)
    covariates = [str(column) for column in (covariates or [])]
    if not treatment_col or not outcome_col:
        raise ValueError(
            "regression_adjustment_att needs a treatment and an outcome column"
        )
    for column in [treatment_col, outcome_col] + covariates:
        if column not in df.columns:
            raise ValueError(
                f"regression_adjustment_att: column {column!r} is absent"
            )
    family_key = str(family or "gaussian").lower()
    if family_key not in ("gaussian", "binomial"):
        raise ValueError(
            "regression_adjustment_att: family must be 'gaussian' or "
            f"'binomial', got {family!r}"
        )
    cluster_requested = cluster_col is not None and str(cluster_col) != ""
    if cluster_requested and str(cluster_col) not in df.columns:
        raise ValueError(
            "regression_adjustment_att: cluster_col "
            + repr(str(cluster_col))
            + " is absent; an unclustered interval is not a silent substitute "
            "for a requested cluster-robust interval"
        )
    select = [outcome_col, treatment_col] + covariates
    if cluster_requested:
        select.append(str(cluster_col))
    frame = df[select].dropna().copy()
    if len(frame) < len(covariates) + 3:
        raise ValueError(
            "regression_adjustment_att: too few complete rows after dropna "
            f"({len(frame)}) for {len(covariates) + 2} parameters"
        )
    try:
        numeric = frame[[outcome_col, treatment_col] + covariates].apply(
            pd.to_numeric, errors="raise"
        )
    except (ValueError, TypeError) as exc:
        bad_columns = []
        for column in [outcome_col, treatment_col] + covariates:
            try:
                pd.to_numeric(frame[column], errors="raise")
            except (ValueError, TypeError):
                bad_columns.append(column)
        raise ValueError(
            "regression_adjustment_att: non-numeric values reached the model in "
            + ", ".join(bad_columns or [outcome_col])
            + f"; encode the covariate first ({exc})"
        ) from exc
    # Round-3 K3 contract: a generated frame may carry full one-hot groups;
    # reference-code them deterministically before the full-rank check so the
    # unpenalised estimator sees a rank-sufficient design instead of failing
    # (the check itself stays fatal for genuine collinearity).
    numeric, covariates, reference_coded = _reference_code_dummy_groups(
        numeric, covariates
    )
    y = numeric[outcome_col].astype(float).to_numpy()
    treatment = numeric[treatment_col].astype(float).to_numpy()
    treatment_values = np.unique(treatment)
    if not np.array_equal(treatment_values, np.array([0.0, 1.0])):
        raise ValueError(
            "regression_adjustment_att: treatment_col "
            + repr(treatment_col)
            + " must be binary 0/1 with both classes present; observed "
            "values: " + np.array2string(treatment_values)
        )
    design = numeric[[treatment_col] + covariates].astype(float)
    design = sm.add_constant(design, has_constant="add")
    design_values = design.to_numpy(dtype=float)
    n_parameters = design_values.shape[1]
    rank = int(np.linalg.matrix_rank(design_values))
    if rank < n_parameters:
        dependent: list[str] = []
        basis: list[int] = []
        current_rank = 0
        for index in range(n_parameters):
            candidate = basis + [index]
            candidate_rank = int(np.linalg.matrix_rank(design_values[:, candidate]))
            if candidate_rank > current_rank:
                basis = candidate
                current_rank = candidate_rank
            else:
                dependent.append(list(design.columns)[index])
        raise ValueError(
            "regression_adjustment_att: the design matrix is rank-deficient "
            f"(rank {rank} of {n_parameters} parameters); these columns add "
            "nothing: " + ", ".join(dependent[:12])
            + ". Reference-code the categorical covariates (one reference "
            "level per dummy group) before fitting; a pseudo-inverse "
            "coefficient is not an ATT."
        )
    groups = None
    if cluster_requested:
        groups = frame[str(cluster_col)].to_numpy()
        if len(np.unique(groups)) < 2:
            raise ValueError(
                "regression_adjustment_att: cluster_col has fewer than two "
                "clusters"
            )
    treated_mask = treatment == 1.0
    n_treated = int(treated_mask.sum())
    n_control = int((treatment == 0.0).sum())

    def fit_model(rows: np.ndarray | None = None) -> Any:
        y_fit = y if rows is None else y[rows]
        X_fit = design_values if rows is None else design_values[rows]
        X_fit = pd.DataFrame(X_fit, columns=list(design.columns))
        if family_key == "binomial":
            model = sm.GLM(y_fit, X_fit, family=sm.families.Binomial())
        else:
            model = sm.OLS(y_fit, X_fit)
        if groups is not None:
            group_values = groups if rows is None else groups[rows]
            return model.fit(cov_type="cluster", cov_kwds={"groups": group_values})
        return model.fit(cov_type="HC3")

    fitted = fit_model()
    treated_design = design_values[treated_mask]
    treated_frame = pd.DataFrame(treated_design, columns=list(design.columns))
    treated_frame[treatment_col] = 0.0
    pred0 = np.asarray(fitted.predict(treated_frame), dtype=float)
    treated_frame[treatment_col] = 1.0
    pred1 = np.asarray(fitted.predict(treated_frame), dtype=float)
    if not (np.isfinite(pred0).all() and np.isfinite(pred1).all()):
        raise RuntimeError(
            "regression_adjustment_att: potential-outcome predictions are not "
            "finite"
        )
    att_gcomp = float(np.mean(pred1 - pred0))

    def att_variance_gradient() -> Any:
        if family_key == "binomial":
            # The two counterfactual designs differ only in the treatment
            # column, so the t-th row's gradient uses X with T=1 for pred1 and
            # X with T=0 for pred0.
            treatment_index = list(design.columns).index(treatment_col)
            x1_rows = treated_design.copy()
            x1_rows[:, treatment_index] = 1.0
            x0_rows = treated_design.copy()
            x0_rows[:, treatment_index] = 0.0
            gradient = np.mean(
                (pred1 * (1.0 - pred1))[:, None] * x1_rows
                - (pred0 * (1.0 - pred0))[:, None] * x0_rows,
                axis=0,
            )
        else:
            # Identity link: the treatment column's coefficient IS the
            # standardization, so the delta-method gradient is its unit vector.
            gradient = np.zeros(n_parameters, dtype=float)
            gradient[list(design.columns).index(treatment_col)] = 1.0
        return gradient

    covariance = np.asarray(fitted.cov_params(), dtype=float)
    gradient = att_variance_gradient()
    se_method = "cluster_robust" if groups is not None else "hc3"
    bootstrap_draws: list[float] = []
    if cluster_bootstrap is not None:
        if not cluster_requested:
            raise ValueError(
                "regression_adjustment_att: cluster_bootstrap needs cluster_col "
                "(an iid bootstrap is not a cluster-bootstrap)"
            )
        n_boot = int(cluster_bootstrap)
        if n_boot < 20:
            raise ValueError(
                "regression_adjustment_att: cluster_bootstrap needs at least "
                f"20 resamples, got {n_boot}"
            )
        rng = np.random.RandomState(random_state)
        cluster_labels = np.unique(groups)
        for _ in range(n_boot):
            take = rng.choice(len(cluster_labels), len(cluster_labels), replace=True)
            row_indices = np.concatenate(
                [np.flatnonzero(groups == cluster_labels[index]) for index in take]
            )
            try:
                boot = fit_model(row_indices)
                boot_frame = pd.DataFrame(
                    design_values[row_indices], columns=list(design.columns)
                )
                boot_treated = treated_mask[row_indices]
                if not boot_treated.any():
                    continue
                subset = boot_frame[boot_treated].copy()
                subset[treatment_col] = 0.0
                b0 = np.asarray(boot.predict(subset), dtype=float)
                subset[treatment_col] = 1.0
                b1 = np.asarray(boot.predict(subset), dtype=float)
                if not (np.isfinite(b0).all() and np.isfinite(b1).all()):
                    continue
                bootstrap_draws.append(float(np.mean(b1 - b0)))
            except Exception:  # noqa: BLE001 - a failed replicate is counted, not fatal
                continue
        if len(bootstrap_draws) < 20:
            raise RuntimeError(
                "regression_adjustment_att: the cluster bootstrap produced "
                f"{len(bootstrap_draws)} valid replicate(s) of {n_boot}; too few "
                "for an interval (the analytic cluster-robust SE is not a "
                "silent substitute)"
            )
        draws = np.asarray(bootstrap_draws, dtype=float)
        se = float(np.std(draws, ddof=1))
        lower = float(np.percentile(draws, 100.0 * alpha / 2.0))
        upper = float(np.percentile(draws, 100.0 * (1.0 - alpha / 2.0)))
        se_method = "cluster_bootstrap"
    else:
        variance = float(gradient @ covariance @ gradient)
        if not np.isfinite(variance) or variance <= 0:
            raise RuntimeError(
                "regression_adjustment_att: the delta-method variance for the "
                "ATT is not positive and finite"
            )
        se = float(np.sqrt(variance))
        z = float(_stats.norm.ppf(1.0 - alpha / 2.0))
        lower = att_gcomp - z * se
        upper = att_gcomp + z * se
    if not (
        np.isfinite(att_gcomp)
        and np.isfinite(se)
        and np.isfinite(float(lower))
        and np.isfinite(float(upper))
    ):
        raise RuntimeError("regression_adjustment_att: the ATT, SE or CI is not finite")
    result = {
        "att": att_gcomp,
        "se": se,
        "ci_lower": float(lower),
        "ci_upper": float(upper),
        "cluster_se_method": se_method,
        "family": family_key,
        "link": "identity" if family_key == "gaussian" else "logit",
        "estimand": "ATT (g-computation, regression-adjusted, standardised over the treated)",
        "n": len(frame),
        "n_treated": n_treated,
        "n_control": n_control,
        "n_parameters": n_parameters,
        "reference_coded_covariates": dict(reference_coded),
        "model_diagnostics": {
            "outcome_model_r2": float(
                getattr(fitted, "rsquared", float("nan"))
            ) if family_key == "gaussian" else (
                1.0
                - float(getattr(fitted, "deviance", 0.0) or 0.0)
                / float(getattr(fitted, "null_deviance", 0.0) or 1.0)
            ),
            "residual_normality_p": None,
            "n": len(frame),
            "n_covariates": len(covariates),
            "reference_coded_covariates": dict(reference_coded),
        },
        "model_summary": str(fitted.summary()),
    }
    if family_key == "binomial":
        result["link_scale_coefficient"] = float(fitted.params[treatment_col])
    else:
        coefficient = float(fitted.params[treatment_col])
        if abs(att_gcomp - coefficient) > 1e-6:
            raise RuntimeError(
                "regression_adjustment_att: g-computation ATT "
                + repr(att_gcomp)
                + " disagrees with the treatment coefficient "
                + repr(coefficient)
                + "; refusing to report a mixed estimand"
            )
        result["att_coefficient"] = coefficient
        resid = np.asarray(getattr(fitted, "resid", []), dtype=float)
        if resid.size >= 8:
            try:
                result["model_diagnostics"]["residual_normality_p"] = float(
                    _stats.normaltest(resid).pvalue
                )
            except Exception:  # noqa: BLE001 - a diagnostic never blocks the estimate
                result["model_diagnostics"]["residual_normality_p"] = None
    # The outcome on the rows of this estimate, for the host's E-value (the
    # engine keeps the same three of its own estimation sample). Nothing here
    # may fail the estimate, the three summaries included.
    try:
        _att_write_record({
            "att": att_gcomp,
            "ci_lower": float(lower),
            "ci_upper": float(upper),
            "se": se,
            "family": family_key,
            "n": len(frame),
            "n_treated": n_treated,
            "n_control": n_control,
            "outcome_binary": bool(np.isin(y, (0.0, 1.0)).all()),
            "treated_outcome_mean": float(np.mean(y[treated_mask])),
            "outcome_sd": float(np.std(y, ddof=1)),
        })
    except Exception:  # noqa: BLE001 - the record never blocks the estimate
        pass
    return result


# ---------------------------------------------------------------------------
# Phase 1j N2 (decision M): the interacted M1
# ---------------------------------------------------------------------------
# The additive M1 above (regression_adjustment_att / regression_adjustment_ate)
# fits ONE outcome model, Y ~ T + X. Under a constant treatment effect that
# model is correctly specified; under heterogeneous effects the treatment
# coefficient is a variance-weighted average of the arm-specific effects (the
# weight is e(X)(1-e(X)), normalised), which is neither the ATT nor the ATE the
# spec declared. Decision M (PHASE1J_PLAN.md section 8.3) replaces the headline
# M1 with an interacted model:
#
#     Y ~ 1 + T + Xc + T:Xc        Xc = X - mean(X) over the estimation sample
#
# -- arm-specific intercepts and slopes -- and averages the predicted
# potential-outcome difference mu1(X) - mu0(X) over the plan's estimand
# population: the treated rows for the ATT, every estimation row for the ATE.
#
# Inference is ONE documented method: the delta method on the fully interacted
# model's HC3 sandwich (no cluster_col) or CR1 cluster-robust sandwich
# (cluster_col given), with a normal interval at the alpha level. The gradient
# is exact for both families:
#   * gaussian: mu1(X)-mu0(X) = beta_T + sum_j beta_Txj * Xc_j, so the
#     population average is beta_T + sum_j beta_Txj * mean_S(Xc_j);
#   * binomial: pi_t(X) = logistic(eta_t), and the gradient of the average
#     marginal risk difference is mean_S[pi1(1-pi1) d eta1 - pi0(1-pi0) d eta0].
# The estimator is a smooth function of the coefficient vector, so the delta
# method uses the model covariance the sandwich reports; a cluster-robust
# covariance is the unit of inference when the frame carries clusters.
#
# The old additive estimator is still computed, by analysis_engine's
# m1_regression_adjustment, as the M1_additive record: a labelled sensitivity
# ("variance-weighted average effect"), never the headline. Simulation and
# replay evidence: runs/phase1j_m1_interacted.md and
# runs/phase1j_engine_replay.md.


def _interacted_design(
    numeric: "pd.DataFrame", treatment_col: str, covariates: list[str]
) -> tuple["pd.DataFrame", "np.ndarray"]:
    """The centre-coded fully interacted design: [1, T, Xc, T:Xc]."""
    import numpy as np

    treatment = numeric[treatment_col].astype(float).to_numpy()
    values = numeric[covariates].astype(float).to_numpy()
    centred = values - values.mean(axis=0)
    design = {"const": np.ones(len(numeric)), "T": treatment}
    for index, column in enumerate(covariates):
        design[column] = centred[:, index]
    for index, column in enumerate(covariates):
        design["T_x_" + column] = treatment * centred[:, index]
    frame = pd.DataFrame(design)
    return frame, centred


def regression_adjustment_interacted(
    df: "pd.DataFrame",
    treatment_col,
    outcome_col,
    covariates,
    estimand="ATE",
    cluster_col=None,
    family="gaussian",
    alpha: float = 0.05,
):
    """M1 regression adjustment with arm-specific outcome models (interacted).

    Fits ONE fully interacted outcome model on the estimation sample,
    Y ~ 1 + T + Xc + T:Xc with the covariates centred on that sample's means
    (arm-specific intercepts and slopes), then reports the average predicted
    potential-outcome difference over the estimand population:

      * estimand="ATT": mean over the TREATED rows of (mu1(X_i) - mu0(X_i));
      * estimand="ATE": mean over every estimation row.

    Inference (one documented method): the delta method on the model's HC3
    sandwich (cluster_col absent) or CR1 cluster-robust sandwich
    (cluster_col given), with a two-sided normal interval at alpha. The
    returned se_method names the method.

    The point estimate under a constant treatment effect equals the additive
    treatment coefficient; under heterogeneous effects it is the requested
    population average, which the additive coefficient does not estimate.

    Fail-closed rules (the same discipline as the two additive helpers):
      * a missing treatment/outcome/covariate/cluster column is an error naming
        the column; a requested cluster_col that is absent is never silently
        treated as unclustered;
      * a non-numeric covariate is a hard error that names the column;
      * the treatment must be binary 0/1 with both classes present, and a
        binomial outcome must be binary;
      * at least one adjustment covariate is required (an unadjusted difference
        is not regression adjustment);
      * the interacted design must have full column rank. A treatment or
        main-effect column that is exactly aliased is a hard error that names it.
        An interaction column that is exactly aliased because its dummy group is
        complete within every arm (X1SEX_Female + X1SEX_Male = 1 inside each
        arm) is dropped deterministically and recorded in
        aliased_interaction_terms: it adds no column space, so no fitted value,
        prediction or estimand changes;
      * a non-finite estimate, SE or interval is an error, not a report.

    Returns (the causal-regression-adjustment skill's estimate shape plus the
    interaction diagnostics):
    {"att"|"ate", "estimate", "se", "ci_lower", "ci_upper", "se_method",
     "family", "link", "estimand", "estimator", "model_form", "centering",
     "interaction_terms", "aliased_interaction_terms", "population", "n",
     "n_population", "n_treated", "n_control", "n_parameters",
     "interacted_treatment_coefficient", "model_diagnostics", "model_summary"}.
    """
    import numpy as np
    import statsmodels.api as sm
    from scipy import stats as _stats

    treatment_col = str(treatment_col)
    outcome_col = str(outcome_col)
    covariates = [str(column) for column in (covariates or [])]
    estimand_key = str(estimand or "").upper()
    if estimand_key not in ("ATT", "ATE"):
        raise ValueError(
            "regression_adjustment_interacted: estimand must be 'ATT' or 'ATE', "
            f"got {estimand!r}"
        )
    if not treatment_col or not outcome_col:
        raise ValueError(
            "regression_adjustment_interacted needs a treatment and an outcome column"
        )
    if not covariates:
        raise ValueError(
            "regression_adjustment_interacted: at least one adjustment covariate "
            "is required; an unadjusted difference is not regression adjustment"
        )
    for column in [treatment_col, outcome_col] + covariates:
        if column not in df.columns:
            raise ValueError(
                f"regression_adjustment_interacted: column {column!r} is absent"
            )
    family_key = str(family or "gaussian").lower()
    if family_key not in ("gaussian", "binomial"):
        raise ValueError(
            "regression_adjustment_interacted: family must be 'gaussian' or "
            f"'binomial', got {family!r}"
        )
    cluster_requested = cluster_col is not None and str(cluster_col) != ""
    if cluster_requested and str(cluster_col) not in df.columns:
        raise ValueError(
            "regression_adjustment_interacted: cluster_col "
            + repr(str(cluster_col))
            + " is absent; an unclustered interval is not a silent substitute "
            "for a requested cluster-robust interval"
        )
    select = [outcome_col, treatment_col] + covariates
    if cluster_requested:
        select.append(str(cluster_col))
    frame = df[select].dropna().copy()
    n_parameters = 2 + 2 * len(covariates)
    if len(frame) < n_parameters + 2:
        raise ValueError(
            "regression_adjustment_interacted: too few complete rows after dropna "
            f"({len(frame)}) for {n_parameters} parameters"
        )
    try:
        numeric = frame[[outcome_col, treatment_col] + covariates].apply(
            pd.to_numeric, errors="raise"
        )
    except (ValueError, TypeError) as exc:
        bad_columns = []
        for column in [outcome_col, treatment_col] + covariates:
            try:
                pd.to_numeric(frame[column], errors="raise")
            except (ValueError, TypeError):
                bad_columns.append(column)
        raise ValueError(
            "regression_adjustment_interacted: non-numeric values reached the model "
            "in " + ", ".join(bad_columns or [outcome_col]) + f"; encode the covariate first ({exc})"
        ) from exc
    # Round-3 K3 contract, as in the ATT helper: reference-code full dummy groups
    # deterministically before the full-rank check so the unpenalised estimator
    # sees a rank-sufficient design (genuine collinearity stays fatal).
    numeric, covariates, reference_coded = _reference_code_dummy_groups(numeric, covariates)
    y = numeric[outcome_col].astype(float).to_numpy()
    treatment = numeric[treatment_col].astype(float).to_numpy()
    treatment_values = np.unique(treatment)
    if not np.array_equal(treatment_values, np.array([0.0, 1.0])):
        raise ValueError(
            "regression_adjustment_interacted: treatment_col "
            + repr(treatment_col)
            + " must be binary 0/1 with both classes present; observed values: "
            + np.array2string(treatment_values)
        )
    if family_key == "binomial":
        if not set(np.unique(y)) <= {0.0, 1.0}:
            raise ValueError(
                "regression_adjustment_interacted: a binomial outcome must be "
                "binary 0/1; observed values: " + np.array2string(np.unique(y))
            )
    design, _centred = _interacted_design(numeric, treatment_col, covariates)
    design_values = design.to_numpy(dtype=float)
    columns = list(design.columns)
    # A full-rank design is required, but one aliasing pattern is expected with
    # dummy groups and has a deterministic, record-keeping fix: a group that is
    # complete within every arm (its dummies sum to one inside the treated and
    # inside the control rows -- the ho_cau r2/r3 and x4college r2 frames carry
    # X1SEX_Female + X1SEX_Male = 1 for every treated row) makes the two
    # interaction columns differ only by a multiple of T. The two interaction
    # columns then span exactly the same space as T plus either one of them, so
    # dropping one changes no fitted value, no prediction and no estimand: the
    # fitted column space is identical. The dropped column is recorded in
    # aliased_interaction_terms. A dependent main effect or treatment column is
    # still a hard error: dropping it would change the adjustment set.
    retained: list[int] = []
    aliased_interactions: list[str] = []
    dependent_columns: list[str] = []
    current_rank = 0
    for index in range(design_values.shape[1]):
        candidate = retained + [index]
        candidate_rank = int(np.linalg.matrix_rank(design_values[:, candidate]))
        if candidate_rank > current_rank:
            retained.append(index)
            current_rank = candidate_rank
        elif columns[index].startswith("T_x_"):
            aliased_interactions.append(columns[index])
        else:
            dependent_columns.append(columns[index])
    if dependent_columns:
        raise ValueError(
            "regression_adjustment_interacted: the interacted design matrix is "
            f"rank-deficient (rank {current_rank} of {design_values.shape[1]} parameters); "
            "these non-interaction columns add nothing: " + ", ".join(dependent_columns[:12])
            + ". Reference-code the categorical covariates before fitting."
        )
    aliased_mains = [
        column for column in covariates if "T_x_" + column in set(aliased_interactions)
    ]
    design_values = design_values[:, retained]
    columns = [columns[index] for index in retained]
    groups = None
    if cluster_requested:
        groups = frame[str(cluster_col)].to_numpy()
        if len(np.unique(groups)) < 2:
            raise ValueError(
                "regression_adjustment_interacted: cluster_col has fewer than two clusters"
            )
    if family_key == "binomial":
        model = sm.GLM(y, design_values, family=sm.families.Binomial())
    else:
        model = sm.OLS(y, design_values)
    if groups is not None:
        fitted = model.fit(cov_type="cluster", cov_kwds={"groups": groups})
        se_method = "delta_method_cluster_robust_interacted"
    else:
        fitted = model.fit(cov_type="HC3")
        se_method = "delta_method_hc3_interacted"
    beta = np.asarray(fitted.params, dtype=float)
    position = {column: index for index, column in enumerate(columns)}
    population = treatment == 1.0 if estimand_key == "ATT" else np.ones(len(treatment), dtype=bool)
    n_population = int(population.sum())
    if n_population == 0:
        raise RuntimeError(
            "regression_adjustment_interacted: the estimand population is empty"
        )
    interval = float(_stats.norm.ppf(1.0 - alpha / 2.0))
    if family_key == "gaussian":
        estimate = float(beta[position["T"]])
        gradient = np.zeros(len(columns), dtype=float)
        gradient[position["T"]] = 1.0
        population_means: dict[str, float] = {}
        for column in covariates:
            key = "T_x_" + column
            if key not in position:
                continue
            mean = float(numeric.loc[population, column].mean() - numeric[column].mean())
            population_means[column] = mean
            estimate += float(beta[position[key]]) * mean
            gradient[position[key]] = mean
        coefficient = float(beta[position["T"]])
        r2 = float(getattr(fitted, "rsquared", float("nan")))
        residual_normality_p = None
        residual = np.asarray(getattr(fitted, "resid", []), dtype=float)
        if residual.size >= 8:
            try:
                residual_normality_p = float(_stats.normaltest(residual).pvalue)
            except Exception:  # noqa: BLE001 - a diagnostic never blocks the estimate
                residual_normality_p = None
    else:
        eta1 = np.array(design_values, copy=True)
        eta0 = np.array(design_values, copy=True)
        eta1[:, position["T"]] = 1.0
        eta0[:, position["T"]] = 0.0
        # The interaction columns are T * Xc in the fitted design; the
        # potential-outcome designs need T=1 with Xc and T=0 with zeros.
        for column in covariates:
            key = "T_x_" + column
            if key not in position:
                continue
            eta1[:, position[key]] = design_values[:, position[column]]
            eta0[:, position[key]] = 0.0
        linear1 = eta1 @ beta
        linear0 = eta0 @ beta
        p1 = 1.0 / (1.0 + np.exp(-np.clip(linear1, -30.0, 30.0)))
        p0 = 1.0 / (1.0 + np.exp(-np.clip(linear0, -30.0, 30.0)))
        estimate = float(np.mean((p1 - p0)[population]))
        weight1 = p1 * (1.0 - p1)
        weight0 = p0 * (1.0 - p0)
        gradient = np.zeros(len(columns), dtype=float)
        for index in range(len(columns)):
            gradient[index] = float(
                np.mean((weight1 * eta1[:, index] - weight0 * eta0[:, index])[population])
            )
        coefficient = None
        r2 = float("nan")
        residual_normality_p = None
    covariance = np.asarray(fitted.cov_params(), dtype=float)
    variance = float(gradient @ covariance @ gradient)
    if not np.isfinite(variance) or variance <= 0:
        raise RuntimeError(
            "regression_adjustment_interacted: the delta-method variance for the "
            "averaged effect is not positive and finite"
        )
    se = float(np.sqrt(variance))
    lower = estimate - interval * se
    upper = estimate + interval * se
    if not all(np.isfinite(value) for value in (estimate, se, lower, upper)):
        raise RuntimeError(
            "regression_adjustment_interacted: the estimate, SE or CI is not finite"
        )
    result = {
        "estimate": estimate,
        estimand_key.lower(): estimate,
        "se": se,
        "ci_lower": float(lower),
        "ci_upper": float(upper),
        "se_method": se_method,
        "family": family_key,
        "link": "identity" if family_key == "gaussian" else "logit",
        "estimand": estimand_key,
        "estimator": "regression_adjustment_interacted",
        "model_form": "Y ~ 1 + T + Xc + T:Xc (arm-specific outcome models)",
        "centering": "covariates centred on the estimation-sample mean",
        "interaction_terms": [
            "T_x_" + column for column in covariates if "T_x_" + column in position
        ],
        "aliased_interaction_terms": aliased_interactions,
        "aliased_main_effects": aliased_mains,
        "population": "treated rows (ATT)" if estimand_key == "ATT" else "estimation sample (ATE)",
        "n": int(len(frame)),
        "n_population": n_population,
        "n_treated": int(np.sum(treatment == 1.0)),
        "n_control": int(np.sum(treatment == 0.0)),
        "n_parameters": int(design_values.shape[1]),
        "reference_coded_covariates": dict(reference_coded),
        "model_diagnostics": {
            "outcome_model_r2": r2,
            "residual_normality_p": residual_normality_p,
            "n": len(frame),
            "n_covariates": len(covariates),
        },
        "model_summary": str(fitted.summary()),
    }
    if family_key == "gaussian":
        result["interacted_treatment_coefficient"] = coefficient
        result["population_mean_covariates"] = population_means
    else:
        result["link_scale_coefficient"] = float(beta[position["T"]])
    return result


# ---------------------------------------------------------------------------
# Phase 1d section 4: subgroup uncertainty (F19), calibration (F21),
# certified SHAP (F23, above), train-only preprocessing, imbalance parity,
# and replicate-weight inference (F22)
# ---------------------------------------------------------------------------
# Everything below is imported into the sandbox flat, so it must stay
# dependency-light: numpy/pandas at call time, scikit-learn only inside the
# function that needs it, no src.* imports.

#: A classification subgroup cell with fewer than this many positive cases is
#: not estimable. AUC precision depends on the number of positives, not on n:
#: at a 4.3% base rate a cell of 22 rows holds about one positive, and no
#: interval can rescue that (F19).
SUBGROUP_MIN_POSITIVE = 10

#: A subgroup cell with fewer rows than this is not estimable for any metric.
SUBGROUP_MIN_N = 10

#: Required confidence level for every interval reported from this module.
DEFAULT_ALPHA = 0.05


def _metric_value(y, score, is_classification, metric_fn) -> float:
    """One scalar metric on one aligned pair of vectors."""
    if metric_fn is not None:
        return float(metric_fn(y, score))
    if is_classification:
        from sklearn.metrics import roc_auc_score

        return float(roc_auc_score(y, score))
    from sklearn.metrics import mean_squared_error

    return float(np.sqrt(mean_squared_error(y, score)))


def _metric_label(is_classification, metric_fn) -> str:
    if metric_fn is not None:
        return str(getattr(metric_fn, "__name__", "metric"))
    return "auc" if is_classification else "rmse"


def _resample_metric_draws(
    y,
    score,
    is_classification,
    metric_fn,
    *,
    n_boot,
    random_state,
    alpha,
    unit_rows=None,
):
    """Percentile bootstrap draws of a metric, row- or cluster-resampled.

    Returns (lower, upper, n_valid, method). Non-estimable replicates (a
    single class after resampling, undefined metric) are skipped rather than
    coerced -- the same convention as bootstrap_ci.
    """
    import numpy as np

    rng = np.random.RandomState(random_state)
    method = "cluster_bootstrap" if unit_rows is not None else "bootstrap"
    draws = []
    if unit_rows is None:
        n = len(y)
        for _ in range(int(n_boot)):
            idx = rng.randint(0, n, n)
            try:
                draws.append(
                    _metric_value(y[idx], score[idx], is_classification, metric_fn)
                )
            except Exception:  # noqa: BLE001
                continue
    else:
        labels = list(unit_rows)
        if len(labels) < 2:
            return None, None, 0, method
        for _ in range(int(n_boot)):
            take = rng.choice(len(labels), len(labels), replace=True)
            idx = np.concatenate([unit_rows[labels[t]] for t in take])
            try:
                draws.append(
                    _metric_value(y[idx], score[idx], is_classification, metric_fn)
                )
            except Exception:  # noqa: BLE001
                continue
    if not draws:
        return None, None, 0, method
    arr = np.asarray(draws, dtype=float)
    return (
        float(np.percentile(arr, 100.0 * alpha / 2.0)),
        float(np.percentile(arr, 100.0 * (1.0 - alpha / 2.0))),
        int(arr.size),
        method,
    )


def subgroup_metrics(
    y_true,
    y_pred,
    groups,
    *,
    is_classification=True,
    cluster_ids=None,
    metric_fn=None,
    n_boot=1000,
    random_state=42,
    min_positive=SUBGROUP_MIN_POSITIVE,
    min_n=SUBGROUP_MIN_N,
    alpha=DEFAULT_ALPHA,
):
    """Per-subgroup metric with n, n_positive and a bootstrap 95% CI (F19).

    This is the certified replacement for a bare per-group metric. A subgroup
    table a reader can act on carries, for every cell:

    * n -- rows in the cell;
    * n_positive -- positive cases in the cell (classification);
    * the metric with a 95% bootstrap interval, cluster-aware when school
      (or other cluster) ids are supplied;
    * estimable -- False when n_positive < min_positive (or n < min_n). The
      cell may still be listed for completeness, with metric/CI set to None,
      but no comparison or prose may rest on it.

    The direction of a subgroup difference is not a finding until the
    difference has an interval: use subgroup_difference_ci.

    Args:
        y_true: True labels/outcomes (1-D).
        y_pred: Predicted probabilities (classification) or values (regression).
        groups: Pre-encoding subgroup label per row (1-D or pandas Series),
            aligned to y_true/y_pred. Missing labels are excluded and counted.
        is_classification: True for AUC, False for RMSE.
        cluster_ids: Optional cluster membership per row (e.g. school ids).
            When given, the bootstrap resamples clusters, not rows.
        metric_fn: Optional callable (y_true, y_pred) -> float, overriding AUC
            and RMSE.
        n_boot: Bootstrap iterations (1000 by default, deterministic seed).
        random_state: Seed.
        min_positive: Minimum positive cases for a classification cell to be
            estimable (default 10).
        min_n: Minimum rows for any cell to be estimable (default 10).
        alpha: Two-sided tail level (default 0.05 -> 95% CI).

    Returns:
        dict with groups (label -> cell dict), metric_name, ci_method,
        min_positive, n_total and n_excluded_missing_group.
    """
    import numpy as np
    import pandas as pd

    y = np.asarray(y_true).ravel().astype(float)
    score = np.asarray(y_pred).ravel().astype(float)
    group_arr = np.asarray(groups).ravel()
    if not (len(y) == len(score) == len(group_arr)):
        raise ValueError("y_true, y_pred and groups must have the same length")
    cluster_arr = None
    if cluster_ids is not None:
        cluster_arr = np.asarray(cluster_ids).ravel()
        if len(cluster_arr) != len(y):
            raise ValueError("cluster_ids must have one entry per row")

    missing_group = np.asarray(pd.isna(group_arr), dtype=bool)
    keep = np.isfinite(y) & np.isfinite(score) & ~missing_group
    n_excluded = int((~keep).sum())
    y, score, group_arr = y[keep], score[keep], group_arr[keep]
    if cluster_arr is not None:
        cluster_arr = cluster_arr[keep]

    labels_str = np.array([str(value) for value in group_arr])
    metric_name = _metric_label(is_classification, metric_fn)
    out = {}
    for label in sorted(set(labels_str.tolist())):
        idx = np.where(labels_str == label)[0]
        n = int(idx.size)
        n_positive = int(np.sum(y[idx] == 1.0)) if is_classification else None
        estimable = n >= int(min_n) and (
            n_positive is None or n_positive >= int(min_positive)
        )
        reason = None
        metric = None
        ci_lower = ci_upper = None
        ci_method = None
        n_boot_valid = 0
        if not estimable:
            if is_classification:
                reason = (
                    f"not estimable: n_positive={n_positive} < "
                    f"{int(min_positive)} at n={n}; AUC precision is governed by "
                    "the number of positives, not by n"
                )
            else:
                reason = f"not estimable: n={n} < {int(min_n)}"
        else:
            try:
                metric = _metric_value(
                    y[idx], score[idx], is_classification, metric_fn
                )
            except Exception as exc:  # noqa: BLE001
                estimable = False
                reason = f"metric undefined: {exc}"
        if estimable and metric is not None:
            unit_rows = None
            if cluster_arr is not None:
                sub_clusters = cluster_arr[idx]
                unit_rows = {
                    cluster: np.where(sub_clusters == cluster)[0]
                    for cluster in np.unique(sub_clusters)
                }
            ci_lower, ci_upper, n_boot_valid, ci_method = _resample_metric_draws(
                y[idx],
                score[idx],
                is_classification,
                metric_fn,
                n_boot=n_boot,
                random_state=random_state,
                alpha=alpha,
                unit_rows=unit_rows,
            )
            if ci_lower is None:
                reason = "interval unavailable: too few estimable bootstrap draws"

        cell = {
            "n": n,
            "n_positive": n_positive,
            "metric_name": metric_name,
            "metric": None if metric is None else round(float(metric), 6),
            metric_name: None if metric is None else round(float(metric), 6),
            "ci_lower": None if ci_lower is None else round(float(ci_lower), 6),
            "ci_upper": None if ci_upper is None else round(float(ci_upper), 6),
            "ci_method": ci_method,
            "n_boot_valid": int(n_boot_valid),
            "estimable": bool(estimable),
            "reason": reason,
        }
        cell[f"{metric_name}_ci_lower"] = cell["ci_lower"]
        cell[f"{metric_name}_ci_upper"] = cell["ci_upper"]
        out[label] = cell

    return {
        "groups": out,
        "metric_name": metric_name,
        "ci_method": (
            "cluster_bootstrap" if cluster_arr is not None else "bootstrap"
        ),
        "min_positive": int(min_positive),
        "min_n": int(min_n),
        "alpha": float(alpha),
        "n_total": int(keep.sum()),
        "n_excluded_missing_group": n_excluded,
    }


def subgroup_difference_ci(
    y_true,
    y_pred,
    groups,
    group_a,
    group_b,
    *,
    is_classification=True,
    cluster_ids=None,
    metric_fn=None,
    n_boot=1000,
    random_state=42,
    min_positive=SUBGROUP_MIN_POSITIVE,
    min_n=SUBGROUP_MIN_N,
    alpha=DEFAULT_ALPHA,
):
    """Paired bootstrap CI for metric(group_a) - metric(group_b) (F19).

    A comparison between two subgroups is a claim about a difference, so it
    needs an interval for the DIFFERENCE. Two non-overlapping per-group
    intervals are not that interval, and a point difference is a direction
    without uncertainty. claim_permitted is True only when the interval
    excludes zero; the abstract may state the difference only then.
    """
    import numpy as np
    import pandas as pd

    y = np.asarray(y_true).ravel().astype(float)
    score = np.asarray(y_pred).ravel().astype(float)
    group_arr = np.asarray(groups).ravel()
    if not (len(y) == len(score) == len(group_arr)):
        raise ValueError("y_true, y_pred and groups must have the same length")
    cluster_arr = None
    if cluster_ids is not None:
        cluster_arr = np.asarray(cluster_ids).ravel()
        if len(cluster_arr) != len(y):
            raise ValueError("cluster_ids must have one entry per row")

    missing_group = np.asarray(pd.isna(group_arr), dtype=bool)
    keep = np.isfinite(y) & np.isfinite(score) & ~missing_group
    y, score, group_arr = y[keep], score[keep], group_arr[keep]
    if cluster_arr is not None:
        cluster_arr = cluster_arr[keep]
    labels_str = np.array([str(value) for value in group_arr])
    mask_a = labels_str == str(group_a)
    mask_b = labels_str == str(group_b)
    if not mask_a.any() or not mask_b.any():
        raise ValueError(
            f"subgroup_difference_ci: group_a={group_a!r} or group_b={group_b!r} "
            "has no rows"
        )
    metric_name = _metric_label(is_classification, metric_fn)
    n_a, n_b = int(mask_a.sum()), int(mask_b.sum())
    n_positive_a = int(np.sum(y[mask_a] == 1.0)) if is_classification else None
    n_positive_b = int(np.sum(y[mask_b] == 1.0)) if is_classification else None
    estimable = (
        n_a >= int(min_n)
        and n_b >= int(min_n)
        and (
            not is_classification
            or (
                n_positive_a >= int(min_positive)
                and n_positive_b >= int(min_positive)
            )
        )
    )
    result = {
        "group_a": str(group_a),
        "group_b": str(group_b),
        "metric_name": metric_name,
        "difference": None,
        "ci_lower": None,
        "ci_upper": None,
        "ci_method": (
            "cluster_bootstrap" if cluster_arr is not None else "bootstrap"
        ),
        "n_a": n_a,
        "n_b": n_b,
        "n_positive_a": n_positive_a,
        "n_positive_b": n_positive_b,
        "estimable": bool(estimable),
        "claim_permitted": False,
        "n_boot_valid": 0,
        "alpha": float(alpha),
        "reason": None,
    }
    if not estimable:
        result["reason"] = (
            "not estimable: a cell has n_positive < "
            f"{int(min_positive)} (n_positive_a={n_positive_a}, "
            f"n_positive_b={n_positive_b}) or n < {int(min_n)}"
        )
        return result

    try:
        metric_a = _metric_value(y[mask_a], score[mask_a], is_classification, metric_fn)
        metric_b = _metric_value(y[mask_b], score[mask_b], is_classification, metric_fn)
    except Exception as exc:  # noqa: BLE001
        result["reason"] = f"metric undefined: {exc}"
        return result
    point = float(metric_a - metric_b)

    rng = np.random.RandomState(random_state)
    rows_a = np.where(mask_a)[0]
    rows_b = np.where(mask_b)[0]
    draws = []
    if cluster_arr is None:
        n = len(y)
        for _ in range(int(n_boot)):
            idx = rng.randint(0, n, n)
            try:
                metric_a_draw = _metric_value(
                    y[np.intersect1d(idx, rows_a)],
                    score[np.intersect1d(idx, rows_a)],
                    is_classification,
                    metric_fn,
                )
                metric_b_draw = _metric_value(
                    y[np.intersect1d(idx, rows_b)],
                    score[np.intersect1d(idx, rows_b)],
                    is_classification,
                    metric_fn,
                )
            except Exception:  # noqa: BLE001
                continue
            draws.append(metric_a_draw - metric_b_draw)
    else:
        clusters = np.unique(cluster_arr)
        cluster_rows = {c: np.where(cluster_arr == c)[0] for c in clusters}
        for _ in range(int(n_boot)):
            take = rng.choice(clusters, len(clusters), replace=True)
            idx = np.concatenate([cluster_rows[c] for c in take])
            try:
                metric_a_draw = _metric_value(
                    y[np.intersect1d(idx, rows_a)],
                    score[np.intersect1d(idx, rows_a)],
                    is_classification,
                    metric_fn,
                )
                metric_b_draw = _metric_value(
                    y[np.intersect1d(idx, rows_b)],
                    score[np.intersect1d(idx, rows_b)],
                    is_classification,
                    metric_fn,
                )
            except Exception:  # noqa: BLE001
                continue
            draws.append(metric_a_draw - metric_b_draw)

    result["difference"] = round(point, 6)
    result["n_boot_valid"] = len(draws)
    if len(draws) < max(20, int(0.05 * int(n_boot))):
        result["reason"] = (
            "interval unavailable: only "
            f"{len(draws)} estimable paired bootstrap draws"
        )
        return result
    draws_arr = np.asarray(draws, dtype=float)
    lower = float(np.percentile(draws_arr, 100.0 * alpha / 2.0))
    upper = float(np.percentile(draws_arr, 100.0 * (1.0 - alpha / 2.0)))
    result["ci_lower"] = round(lower, 6)
    result["ci_upper"] = round(upper, 6)
    result["claim_permitted"] = bool(lower > 0.0 or upper < 0.0)
    result["excludes_zero"] = result["claim_permitted"]
    return result


# ---------------------------------------------------------------------------
# Calibration (F21)
# ---------------------------------------------------------------------------


def brier_skill_score(y_true, y_prob) -> dict:
    """Brier score and its skill against the base-rate predictor (F21).

    Brier alone is unreadable: .17 sounds small until you notice that
    predicting the base rate for everyone scores p * (1 - p) -- about .04 at
    a 4.3% base rate. The Brier skill score rescales against that constant:

        BSS = 1 - Brier(model) / Brier(base rate)

    BSS > 0 means the model beats a constant; BSS <= 0 means it is worse than
    a constant, which is a fact a released paper must state (F21: Brier .17
    at a 4.3% base rate is about four times worse than a constant).
    """
    import numpy as np

    y = np.asarray(y_true).ravel().astype(float)
    p = np.clip(np.asarray(y_prob).ravel().astype(float), 1e-12, 1 - 1e-12)
    if len(y) != len(p):
        raise ValueError("y_true and y_prob must have the same length")
    if len(y) == 0:
        raise ValueError("y_true is empty")
    brier = float(np.mean((p - y) ** 2))
    base_rate = float(np.mean(y))
    brier_base = float(np.mean((base_rate - y) ** 2))
    bss = 1.0 - brier / brier_base if brier_base > 0 else float("nan")
    return {
        "brier": brier,
        "base_rate": base_rate,
        "brier_base_rate": brier_base,
        "brier_skill_score": float(bss),
        "beats_base_rate": bool(bss > 0),
        "n": int(len(y)),
    }


def calibrate_probabilities(
    y_prob_train,
    y_train,
    y_prob_test,
    *,
    method="platt",
    random_state=42,
    y_prob_apply=None,
):
    """Fit a probability calibrator on TRAIN data and apply it to TEST data.

    Class weights change what a model's output means: weighting the positive
    class inflates predicted probabilities for the positive class relative to
    the observed rate, so a Brier score or a calibration curve computed on raw
    weighted-model output is not a statement about probability calibration
    (F21; the released paper notes the distortion on p.36 and still reports
    Brier .17 with nothing recalibrated).

    Fit on training predictions only, then transform test predictions. The two
    certified methods are Platt scaling (a logistic regression on the
    log-odds) and isotonic regression (monotone, non-parametric). Never fit
    the calibrator on test labels: that would leak the outcome into every
    probability-scale metric.

    Args:
        y_prob_train: Training-set predicted probabilities (raw, pre-calibration).
        y_train: Training-set binary labels.
        y_prob_test: Test-set predicted probabilities to transform.
        method: platt or isotonic.
        random_state: Seed for the Platt logistic regression.
        y_prob_apply: Optional extra raw probabilities to transform with the
            SAME fitted calibrator (Phase 1h section 4.4: pass the out-of-fold
            training probabilities to get calibrated validation probabilities
            for a separately chosen threshold). Never pass test labels here.

    Returns:
        dict with calibrated (np.ndarray), method, fit_scope='train_only',
        n_train, positive_rate_train and Platt slope/intercept when applicable;
        calibrated_apply when y_prob_apply is supplied.
    """
    import numpy as np
    from sklearn.metrics import brier_score_loss

    method_key = str(method or "").lower()
    if method_key not in ("platt", "isotonic"):
        raise ValueError(f"calibrate_probabilities: unknown method {method!r}")
    pt = np.asarray(y_prob_train).ravel().astype(float)
    yt = np.asarray(y_train).ravel().astype(float)
    pe = np.asarray(y_prob_test).ravel().astype(float)
    if len(pt) != len(yt):
        raise ValueError("y_prob_train and y_train must have the same length")
    if len(pt) == 0:
        raise ValueError("y_prob_train is empty")
    classes = np.unique(yt[~np.isnan(yt)])
    if classes.size < 2:
        raise ValueError(
            "y_train has a single class; a calibrator cannot be fitted"
        )

    pt_clip = np.clip(pt, 1e-6, 1 - 1e-6)
    pe_clip = np.clip(pe, 1e-6, 1 - 1e-6)
    out = {
        "method": method_key,
        "fit_scope": "train_only",
        "n_train": int(len(yt)),
        "positive_rate_train": float(np.mean(yt)),
        "brier_train_raw": float(brier_score_loss(yt, pt_clip)),
        "random_state": int(random_state),
    }
    if method_key == "platt":
        from sklearn.linear_model import LogisticRegression

        logit_train = np.log(pt_clip / (1 - pt_clip)).reshape(-1, 1)
        logit_test = np.log(pe_clip / (1 - pe_clip)).reshape(-1, 1)
        model = LogisticRegression(penalty=None, max_iter=2000)
        model.fit(logit_train, yt)
        calibrated = model.predict_proba(logit_test)[:, 1]
        out["slope"] = float(model.coef_[0][0])
        out["intercept"] = float(model.intercept_[0])
    else:
        from sklearn.isotonic import IsotonicRegression

        model = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
        model.fit(pt_clip, yt)
        calibrated = model.predict(pe_clip)
    out["calibrated"] = np.clip(np.asarray(calibrated, dtype=float), 1e-6, 1 - 1e-6)
    out["calibration_model"] = method_key
    if y_prob_apply is not None:
        pa = np.clip(np.asarray(y_prob_apply, dtype=float).ravel(), 1e-6, 1 - 1e-6)
        if method_key == "platt":
            logit_apply = np.log(pa / (1 - pa)).reshape(-1, 1)
            applied = model.predict_proba(logit_apply)[:, 1]
        else:
            applied = model.predict(pa)
        out["calibrated_apply"] = np.clip(
            np.asarray(applied, dtype=float), 1e-6, 1 - 1e-6
        )
    return out


def calibration_report(
    y_true,
    y_prob,
    *,
    y_train=None,
    y_prob_train=None,
    method="platt",
    class_weights_used=False,
    n_bins=10,
):
    """Raw + calibrated probability-scale metrics, BSS and ECE in one block.

    When the models used class weights, pass the training predictions
    (y_prob_train/y_train) so the calibrator can be fitted on training data
    only; the returned block carries both the raw and the calibrated
    Brier/ECE/slope/intercept. recalibration_recommended states the rule the
    Methods section has to answer: class weights were used and nothing was
    recalibrated (F21).
    """
    raw = compute_calibration_metrics(y_true, y_prob, n_bins=n_bins)
    skill = brier_skill_score(y_true, y_prob)
    raw.update(
        {
            "brier_skill_score": skill["brier_skill_score"],
            "brier_base_rate": skill["brier_base_rate"],
            "base_rate": skill["base_rate"],
            "beats_base_rate": skill["beats_base_rate"],
        }
    )
    out = {
        "raw": raw,
        "calibrated": None,
        "recalibration_method": None,
        "fit_scope": None,
        "class_weights_used": bool(class_weights_used),
        "recalibration_recommended": bool(class_weights_used),
        "brier_skill_score": skill["brier_skill_score"],
        "notes": [],
    }
    if class_weights_used:
        out["notes"].append(
            "class weights were used: raw probabilities are not calibrated "
            "probabilities; recalibrate on training data (Platt/isotonic) or "
            "report the calibrated metrics beside the raw ones"
        )
    if y_train is not None and y_prob_train is not None:
        try:
            fit = calibrate_probabilities(
                y_prob_train, y_train, y_prob, method=method
            )
        except Exception as exc:  # noqa: BLE001
            out["notes"].append(f"recalibration failed: {exc}")
            return out
        calibrated = compute_calibration_metrics(
            y_true, fit["calibrated"], n_bins=n_bins
        )
        calibrated_skill = brier_skill_score(y_true, fit["calibrated"])
        calibrated.update(
            {
                "brier_skill_score": calibrated_skill["brier_skill_score"],
                "brier_base_rate": calibrated_skill["brier_base_rate"],
                "base_rate": calibrated_skill["base_rate"],
                "beats_base_rate": calibrated_skill["beats_base_rate"],
            }
        )
        calibrated["method"] = fit["method"]
        calibrated["fit_scope"] = fit["fit_scope"]
        out["calibrated"] = calibrated
        out["recalibration_method"] = fit["method"]
        out["fit_scope"] = fit["fit_scope"]
        out["recalibration_recommended"] = False
    return out


# ---------------------------------------------------------------------------
# Phase 1h section 4.4: calibrated probabilities from prediction models
# ---------------------------------------------------------------------------
#: The Phase 1h probability policy, recorded next to every calibrated block so
#: a Methods sentence and the release facts can read it.
PROBABILITY_CALIBRATION_POLICY = {
    "name": "phase1h-probability-calibration",
    "fit_scope": "out_of_fold_train_only",
    "threshold_policy": "separate_validation_threshold",
    "test_labels_used_for": "post_hoc_metrics_only",
    "class_weight_policy": (
        "class-imbalance parity still applies to fitting and discrimination; "
        "the probabilities the paper interprets are recalibrated on out-of-fold "
        "training predictions, never on test labels"
    ),
}


def out_of_fold_probabilities(
    estimator_factory,
    X_train,
    y_train,
    *,
    n_splits=5,
    random_state=42,
):
    """Out-of-fold predicted probabilities for the training split.

    Phase 1h section 4.4: a probability calibrator and the classification
    threshold must be fitted on held-out folds of the TRAINING split. Fitting
    on in-sample training predictions overstates confidence; fitting on test
    labels leaks the outcome. This helper runs StratifiedKFold over the
    training rows, fits a fresh estimator on each training fold and predicts
    the held-out fold, so every training row gets exactly one out-of-fold
    probability.

    estimator_factory is a zero-argument callable returning an UNFITTED sklearn
    estimator (so the class-imbalance parity parameters are re-applied to every
    fold).
    """
    import numpy as np
    from sklearn.model_selection import StratifiedKFold

    y = np.asarray(y_train).ravel()
    if len(y) == 0:
        raise ValueError("out_of_fold_probabilities: y_train is empty")
    classes = np.unique(y[~np.isnan(y.astype(float))])
    if classes.size < 2:
        raise ValueError(
            "out_of_fold_probabilities: y_train has a single class; "
            "out-of-fold probabilities cannot be estimated"
        )
    n_splits = int(n_splits)
    if n_splits < 2:
        raise ValueError("out_of_fold_probabilities: n_splits must be >= 2")
    splitter = StratifiedKFold(n_splits=n_splits, shuffle=True,
                               random_state=int(random_state))
    oof = np.full(len(y), np.nan, dtype=float)
    fold_positive_rates = []
    for train_index, holdout_index in splitter.split(np.zeros(len(y)), y):
        model = estimator_factory()
        model.fit(_take_rows(X_train, train_index), y[train_index])
        prob = _predict_positive_proba(model, _take_rows(X_train, holdout_index))
        oof[holdout_index] = prob
        fold_positive_rates.append(float(np.mean(y[train_index])))
    if not np.isfinite(oof).all():
        raise ValueError(
            "out_of_fold_probabilities: some training rows received no "
            "out-of-fold probability"
        )
    return {
        "oof_prob": np.clip(oof, 1e-6, 1 - 1e-6),
        "n_train": len(y),
        "n_splits": n_splits,
        "fold_positive_rates": [round(rate, 4) for rate in fold_positive_rates],
        "positive_rate_train": float(np.mean(y)),
        "fit_scope": "out_of_fold_train_only",
        "random_state": int(random_state),
    }


def _take_rows(X, index):
    """Row selection for DataFrames and arrays (helper for the CV loops)."""
    try:
        return X.iloc[index]
    except AttributeError:
        import numpy as np

        return np.asarray(X)[index]


def _predict_positive_proba(model, X):
    """Positive-class probabilities; a hard error when a model cannot emit them."""
    import numpy as np

    if hasattr(model, "predict_proba"):
        prob = model.predict_proba(X)
        prob = np.asarray(prob, dtype=float)
        if prob.ndim == 2 and prob.shape[1] >= 2:
            return prob[:, 1]
        raise ValueError(
            "model predict_proba returned no positive-class column; "
            "calibration needs probabilities, not labels"
        )
    raise ValueError(
        "the interpreted model exposes no predict_proba; a probability claim "
        "needs a probability model (fit unweighted or recalibrate a probability "
        "model), not decision_function"
    )


#: Estimator class -> the project display name used in results.json and tables.
_CALIBRATION_MODEL_DISPLAY = {
    "XGBClassifier": "XGBoost",
    "RandomForestClassifier": "RandomForest",
    "LogisticRegression": "LogisticRegression",
    "SGDClassifier": "ElasticNet",
    "StackingClassifier": "StackingEnsemble",
    "DecisionTreeClassifier": "DecisionTree",
    "GradientBoostingClassifier": "GradientBoosting",
}


def _calibration_model_name(estimator) -> str:
    """The display name a calibrated block records for an estimator."""
    name = type(estimator).__name__
    return _CALIBRATION_MODEL_DISPLAY.get(name, name)


def _calibration_factory(estimator_factory):
    """(zero-argument factory, derived model name) from a factory or a model.

    Phase 1i I25: the calibration must be fitted to the model the paper
    interprets. Accepting a FITTED estimator (the tuned best model) and cloning
    it for every fold makes that the easy call; the derived name is the model
    the record carries so calibration.model is never null.
    """
    from sklearn.base import clone

    if hasattr(estimator_factory, "fit") and hasattr(estimator_factory, "get_params"):
        fitted = estimator_factory
        return (lambda: clone(fitted)), _calibration_model_name(fitted)
    if callable(estimator_factory):
        probe = estimator_factory()
        if not hasattr(probe, "fit"):
            raise ValueError(
                "calibrated_probability_pipeline: estimator_factory returned an "
                "object without fit(); pass the interpreted model or its factory"
            )
        return estimator_factory, _calibration_model_name(probe)
    raise ValueError(
        "calibrated_probability_pipeline: pass the interpreted model (fitted) or "
        "a zero-argument factory returning an unfitted estimator"
    )


def _wilson_interval(successes: float, n: int, *, z: float = 1.96):
    """Wilson score interval for a binomial proportion (None, None when n == 0)."""
    import math

    if n <= 0:
        return None, None
    phat = float(successes) / float(n)
    denom = 1.0 + z * z / n
    center = (phat + z * z / (2.0 * n)) / denom
    half = z * math.sqrt(phat * (1.0 - phat) / n + z * z / (4.0 * n * n)) / denom
    return max(0.0, center - half), min(1.0, center + half)


def probability_calibration_bins(y_true, y_prob, *, n_bins=10) -> dict:
    """Equal-frequency bins of PREDICTED risk with observed rates and Wilson CIs.

    Phase 1i I25: the calibration figure must plot the CALIBRATED probabilities,
    so the block the figure reads is built from the calibrated test
    probabilities (never from the raw model output). Returns the per-bin rows
    the certified calibration figure consumes ({predicted, observed, n,
    ci_lower, ci_upper}) plus bin edges for the lower histogram panel.
    Equal-frequency deciles of the plotted risk, as the 1e/1h figures use;
    equal-width binning leaves most bins empty at a 5% base rate.
    """
    import numpy as np

    y = np.asarray(y_true).ravel().astype(float)
    p = np.clip(np.asarray(y_prob, dtype=float).ravel(), 0.0, 1.0)
    if len(y) != len(p):
        raise ValueError("probability_calibration_bins: length mismatch")
    if len(y) == 0:
        raise ValueError("probability_calibration_bins: y_true is empty")
    n_bins = int(n_bins)
    if n_bins < 2:
        raise ValueError("probability_calibration_bins: n_bins must be >= 2")
    order = np.argsort(p, kind="mergesort")
    chunks = np.array_split(order, n_bins)
    bins: list[dict] = []
    edges: list[float] = [float(p[order[0]])]
    for chunk in chunks:
        if len(chunk) == 0:
            continue
        predicted = float(np.mean(p[chunk]))
        observed = float(np.mean(y[chunk]))
        count = int(len(chunk))
        lower, upper = _wilson_interval(observed * count, count)
        bins.append(
            {
                "predicted": predicted,
                "observed": observed,
                "n": count,
                "ci_lower": lower,
                "ci_upper": upper,
            }
        )
        edges.append(float(np.max(p[chunk])))
    return {
        "bins": bins,
        "bin_edges": edges,
        "n_bins": len(bins),
        "scheme": "equal_frequency",
    }


def select_classification_threshold(y_true, y_prob, *, criterion="youden"):
    """Choose ONE classification threshold on held-out validation predictions.

    Phase 1h section 4.4: the threshold is chosen separately from the
    probability calibration, on validation predictions only (use the
    out-of-fold training probabilities), never on the test set and never at a
    fixed .50 on an imbalanced outcome. Criteria: youden (sensitivity +
    specificity - 1), f1 (positive class), balanced_accuracy.
    """
    import numpy as np

    y = np.asarray(y_true).ravel().astype(float)
    p = np.clip(np.asarray(y_prob, dtype=float).ravel(), 1e-12, 1 - 1e-12)
    if len(y) != len(p):
        raise ValueError("select_classification_threshold: length mismatch")
    if len(y) == 0:
        raise ValueError("select_classification_threshold: y_true is empty")
    classes = np.unique(y[~np.isnan(y)])
    if classes.size < 2:
        raise ValueError(
            "select_classification_threshold: validation labels have a single "
            "class; no threshold can be chosen"
        )
    key = str(criterion or "youden").lower()
    if key not in ("youden", "f1", "balanced_accuracy", "balanced-accuracy"):
        raise ValueError(
            f"select_classification_threshold: unknown criterion {criterion!r}"
        )
    key = "balanced_accuracy" if key == "balanced-accuracy" else key
    thresholds = np.unique(p)
    best = None
    for threshold in thresholds:
        predicted = p >= threshold
        tp = float(np.sum(predicted & (y == 1)))
        fp = float(np.sum(predicted & (y == 0)))
        tn = float(np.sum(~predicted & (y == 0)))
        fn = float(np.sum(~predicted & (y == 1)))
        sensitivity = tp / (tp + fn) if (tp + fn) else 0.0
        specificity = tn / (tn + fp) if (tn + fp) else 0.0
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        if key == "youden":
            value = sensitivity + specificity - 1.0
        elif key == "f1":
            value = 2 * precision * sensitivity / (precision + sensitivity) if (
                precision + sensitivity) else 0.0
        else:
            value = 0.5 * (sensitivity + specificity)
        candidate = {
            "threshold": float(threshold),
            "criterion": key,
            "value": float(value),
            "sensitivity": float(sensitivity),
            "specificity": float(specificity),
            "precision": float(precision),
            "n": len(y),
            "positive_rate": float(np.mean(y)),
            "fit_scope": "validation_only",
        }
        if best is None or candidate["value"] > best["value"]:
            best = candidate
    return best


def calibrated_probability_pipeline(
    estimator_factory,
    X_train,
    y_train,
    X_test,
    y_test,
    *,
    n_splits=5,
    method="platt",
    threshold_criterion="youden",
    random_state=42,
    n_bins=10,
    model_name=None,
):
    """The Phase 1h section 4.4 probability block for the interpreted model.

    One production call returns everything a prediction paper reports about
    probabilities, with the leakage rules enforced:

    1. out-of-fold training probabilities (held-out folds of the training
       split, never the test rows);
    2. a calibrator fitted on those out-of-fold training predictions;
    3. the same calibrator applied to the test predictions;
    4. a classification threshold chosen on the calibrated out-of-fold
       predictions only (the test labels are used afterwards for metrics only);
    5. raw and calibrated Brier/ECE/slope/intercept with the Brier skill score
       against the base-rate constant, and discrimination (AUC) reported
       SEPARATELY from calibration.

    Phase 1i I25: the model that is calibrated is the model the paper
    interprets. Pass the tuned, FITTED best estimator as estimator_factory and
    the helper clones it for the out-of-fold folds and for the test fit, so the
    calibrator, the threshold and the calibrated block describe that exact
    model (a fresh default estimator is a different model and used to produce a
    calibrated AUC .738 where the interpreted tuned XGBoost was .8082).
    calibration.model records the model name (derived from the estimator class
    when model_name is not passed), so a calibration block can never be
    anonymous.

    estimator_factory is either a fitted estimator (cloned per fold) or a
    zero-argument factory returning an unfitted estimator with predict_proba
    (class-imbalance parity parameters are re-applied to every fold).
    """
    import numpy as np
    from sklearn.metrics import roc_auc_score

    y = np.asarray(y_train).ravel()
    if len(y) == 0:
        raise ValueError("calibrated_probability_pipeline: y_train is empty")
    model_factory, derived_model_name = _calibration_factory(estimator_factory)
    resolved_model_name = str(model_name or derived_model_name or "").strip()
    if not resolved_model_name:
        raise ValueError(
            "calibrated_probability_pipeline: calibration.model must name the "
            "interpreted model; pass model_name or a fitted estimator"
        )
    oof = out_of_fold_probabilities(
        model_factory, X_train, y_train,
        n_splits=n_splits, random_state=random_state,
    )
    test_model = model_factory()
    test_model.fit(X_train, y)
    raw_test = _predict_positive_proba(test_model, X_test)
    fit = calibrate_probabilities(
        oof["oof_prob"], y, raw_test,
        method=method, random_state=random_state,
        y_prob_apply=oof["oof_prob"],
    )
    calibrated_test = fit["calibrated"]
    calibrated_oof = fit["calibrated_apply"]
    threshold = select_classification_threshold(
        y, calibrated_oof, criterion=threshold_criterion
    )
    y_test_arr = np.asarray(y_test).ravel().astype(float)
    # I25: the figure data are bins of the CALIBRATED test probabilities. The
    # raw bins are recorded separately and labelled raw; no display reads them
    # as a calibration curve.
    calibrated_bins = probability_calibration_bins(
        y_test_arr, calibrated_test, n_bins=n_bins
    )
    raw_bins = probability_calibration_bins(y_test_arr, raw_test, n_bins=n_bins)
    raw_metrics = compute_calibration_metrics(y_test_arr, raw_test, n_bins=n_bins)
    raw_metrics["prediction_scale"] = "raw"
    raw_metrics["bins"] = raw_bins["bins"]
    calibrated_metrics = compute_calibration_metrics(
        y_test_arr, calibrated_test, n_bins=n_bins
    )
    raw_skill = brier_skill_score(y_test_arr, raw_test)
    calibrated_skill = brier_skill_score(y_test_arr, calibrated_test)
    for metrics, skill in ((raw_metrics, raw_skill),
                           (calibrated_metrics, calibrated_skill)):
        metrics.update({
            "brier_skill_score": skill["brier_skill_score"],
            "brier_base_rate": skill["brier_base_rate"],
            "base_rate": skill["base_rate"],
            "beats_base_rate": skill["beats_base_rate"],
        })
    auc_raw = float(roc_auc_score(y_test_arr, raw_test))
    auc_calibrated = float(roc_auc_score(y_test_arr, calibrated_test))
    # Legacy-shaped view so the existing calibration figure/table producers keep
    # reading the same keys; the calibrated sub-block is the probability-scale
    # result the paper interprets (Phase 1h section 4.4).
    calibration_record = {
        "brier": calibrated_metrics["brier"],
        "ece": calibrated_metrics["ece"],
        "calibration_slope": calibrated_metrics["calibration_slope"],
        "calibration_intercept": calibrated_metrics["calibration_intercept"],
        "n": calibrated_metrics["n"],
        "base_rate": calibrated_metrics["base_rate"],
        "brier_base_rate": calibrated_metrics["brier_base_rate"],
        "brier_skill_score": calibrated_metrics["brier_skill_score"],
        "beats_base_rate": calibrated_metrics["beats_base_rate"],
        "model": resolved_model_name,
        "calibration_source": "calibrated_out_of_fold",
        "prediction_scale": "calibrated",
        "binning_scheme": "equal_frequency",
        "n_bins": calibrated_bins["n_bins"],
        "bins": calibrated_bins["bins"],
        "bin_edges": calibrated_bins["bin_edges"],
        "raw": raw_metrics,
        "calibrated": calibrated_metrics,
    }
    predicted = calibrated_test >= threshold["threshold"]
    tp = int(np.sum(predicted & (y_test_arr == 1)))
    fp = int(np.sum(predicted & (y_test_arr == 0)))
    tn = int(np.sum(~predicted & (y_test_arr == 0)))
    fn = int(np.sum(~predicted & (y_test_arr == 1)))
    return {
        "policy": dict(PROBABILITY_CALIBRATION_POLICY),
        "n_train": len(y),
        "n_test": len(y_test_arr),
        "base_rate_train": float(np.mean(y)),
        "base_rate_test": float(np.mean(y_test_arr)),
        "out_of_fold": {
            "n_splits": oof["n_splits"],
            "fold_positive_rates": oof["fold_positive_rates"],
            "fit_scope": oof["fit_scope"],
        },
        "calibrator": {
            "method": fit["method"],
            "fit_scope": fit["fit_scope"],
            "slope": float(fit.get("slope", float("nan"))),
            "intercept": float(fit.get("intercept", float("nan"))),
        },
        "threshold": threshold,
        # I25/round-1: BOTH natural assignments a generated Analyst writes --
        # results["calibration"] = block["calibration"] and
        # results["calibration"] = block["calibration_record"] -- produce the
        # SAME canonical CALIBRATED block (model, prediction_scale, base-rate
        # Brier, calibrated bins), with the raw block nested and labelled raw.
        # Before this, block["calibration"] was diagnostics-only; a generated
        # fallback that assigned it left results.calibration raw-looking
        # (brier .1825, model null) while the calibrated block sat under
        # results.probability_calibration.calibration_record (round-1 ho_pred
        # calibration_block_confusion).
        "calibration_record": calibration_record,
        "calibration": dict(
            calibration_record,
            fit_scope="out_of_fold_train_only",
            recalibration_recommended=False,
            notes=[
                ("class weights distort raw model outputs; the calibrated block "
                 "is the probability-scale result the paper interprets"),
                ("discrimination (AUC) is reported separately and is unchanged "
                 "by a monotone calibrator"),
            ],
        ),
        "discrimination": {
            "auc_raw": auc_raw,
            "auc_calibrated": auc_calibrated,
            "auc_delta": float(auc_calibrated - auc_raw),
            "n_test": len(y_test_arr),
        },
        "test_at_threshold": {
            "threshold": threshold["threshold"],
            "tp": tp, "fp": fp, "tn": tn, "fn": fn,
            "sensitivity": (tp / (tp + fn)) if (tp + fn) else None,
            "specificity": (tn / (tn + fp)) if (tn + fp) else None,
        },
    }


# ---------------------------------------------------------------------------
# Canonical calibration block promotion (Phase 1i round-1, I25/K24)
# ---------------------------------------------------------------------------
#: Keys a canonical calibrated block must carry.
CANONICAL_CALIBRATION_KEYS = (
    "brier",
    "brier_base_rate",
    "brier_skill_score",
    "model",
    "prediction_scale",
)


def _is_calibrated_block(block: Any) -> bool:
    """True when a block is the calibrated probability-scale result.

    A calibrated block names the interpreted model, says prediction_scale
    == "calibrated", and carries numeric Brier metrics. A raw or anonymous
    block is NOT a canonical probability-scale record.
    """
    if not isinstance(block, Mapping):
        return False
    if str(block.get("prediction_scale") or "").strip().lower() != "calibrated":
        return False
    if not str(block.get("model") or "").strip():
        return False
    brier = block.get("brier")
    return isinstance(brier, (int, float)) and not isinstance(brier, bool)


def _raw_labelled_block(block: Any) -> dict:
    """A raw probability-scale block, explicitly labelled raw."""
    raw = dict(block) if isinstance(block, Mapping) else {}
    raw["prediction_scale"] = "raw"
    if "model" not in raw:
        raw["model"] = None
    raw.setdefault("calibration_source", "raw_recorded")
    return raw


def ensure_canonical_calibration(results: dict) -> dict:
    """Make results["calibration"] the CALIBRATED block; keep raw labelled raw.

    Round-1 ho_pred: a generated analysis wrote the raw, anonymous block into
    the canonical key (brier = .1825, model = null) while the calibrated block
    sat under results["probability_calibration"]["calibration_record"] (brier
    = .0921, model = "XGBoost"). The Critic read the canonical key and reported
    the model as worse than a constant when the calibrated model beat the base
    rate. This producer-side promotion is idempotent and never fabricates:

    * calibrated canonical block -> left as is (raw nested and labelled raw);
    * raw canonical + calibrated block under probability_calibration -> the
      calibrated block is promoted, the old canonical block moves under
      results["calibration"]["raw"] labelled raw;
    * nothing calibrated anywhere -> the canonical block is labelled raw, so a
      reader can never mistake it for a calibrated result.

    Returns the same results dict (mutated) so a caller can chain it.
    """
    if not isinstance(results, dict):
        return results
    canonical = results.get("calibration")
    probability = results.get("probability_calibration")
    candidate = None
    source_key = ""
    if isinstance(probability, Mapping):
        for key in ("calibration_record", "calibration"):
            block = probability.get(key)
            if _is_calibrated_block(block):
                candidate = block
                source_key = "probability_calibration." + key
                break
    if _is_calibrated_block(canonical):
        # Already canonical: guarantee the raw block exists and is labelled raw.
        canonical.setdefault("model_source", "results.calibration")
        raw = canonical.get("raw")
        if isinstance(raw, Mapping):
            canonical["raw"] = _raw_labelled_block(raw)
        elif candidate is not None:
            raw_source = (candidate.get("raw") if isinstance(candidate, Mapping) else None)
            if isinstance(raw_source, Mapping):
                canonical["raw"] = _raw_labelled_block(raw_source)
        return results
    if candidate is not None:
        promoted = dict(candidate)
        promoted["prediction_scale"] = "calibrated"
        promoted["model_source"] = source_key
        previous = canonical if isinstance(canonical, Mapping) else {}
        if previous:
            promoted["raw"] = _raw_labelled_block(previous)
        elif not isinstance(promoted.get("raw"), Mapping):
            promoted["raw"] = _raw_labelled_block({})
        else:
            promoted["raw"] = _raw_labelled_block(promoted["raw"])
        results["calibration"] = promoted
        return results
    # Nothing calibrated was recorded: label what is there as raw, never
    # present it as a calibrated result.
    if isinstance(canonical, dict) and canonical:
        labelled = _raw_labelled_block(canonical)
        results["calibration"] = labelled
    return results


# ---------------------------------------------------------------------------
# DIF analysed-n consistency (Phase 1i round 2, psy_hsls released paper)
# ---------------------------------------------------------------------------
#: Group-table labels that mark students excluded from a restricted facet.
DIF_MISSING_GROUP_LABELS = ("nan", "none", "missing", "")


def dif_analysed_n(block: Any) -> Optional[int]:
    """The number of students a recorded DIF facet actually analysed.

    The authoritative n is the sum of the facet's recorded non-missing group
    counts: the R helper fits the models listwise and its group table counts
    exactly the rows used. A restricted facet (e.g. the SES extreme-quintile
    contrast) records the excluded middle quintiles as a "nan" group, which is
    students outside the analysis, not data. The block's own "n" is used only
    when no group table is recorded.

    Round-2 psy_hsls: the generated analysis overwrote the helper's n with the
    pre-listwise subset size (dif["n"] = len(sub_items)): X1SESQ5 recorded
    7,977 while the groups summed to 7,694, so the paper text printed 7,977
    and the figure note 7,694 for the same quantity.
    """
    if not isinstance(block, Mapping):
        return None
    groups = block.get("groups")
    if isinstance(groups, Mapping):
        counts = [
            int(value)
            for name, value in groups.items()
            if str(name).strip().lower() not in DIF_MISSING_GROUP_LABELS
            and isinstance(value, (int, float))
            and not isinstance(value, bool)
            and value > 0
        ]
        if counts:
            return int(sum(counts))
    n = block.get("n")
    if isinstance(n, (int, float)) and not isinstance(n, bool) and n > 0:
        return int(n)
    return None


def ensure_dif_n_consistent(results: dict) -> dict:
    """Make every recorded DIF facet's n the listwise-analysed n.

    A generated analysis may set dif["n"] after the helper returns (round-2
    psy_hsls: dif["n"] = len(sub_items), i.e. the rows carrying a non-missing
    group code before the DIF models drop students missing any item). The
    helper's own n and its groups table describe the students the models
    actually analysed; a reader seeing two different n for one facet is a
    release defect (PHASE1I page-check display_number_conflict class).

    This promotes the groups-table n (see dif_analysed_n) into the recorded
    n, keeps the discarded value under n_recorded_before, and records the
    correction in n_source. A facet whose recorded n is a per-group mapping
    (psy_els BYSEX) is left in its mapping shape when it already sums to the
    analysed n. Idempotent and never invents: a facet with no groups table
    and no numeric n is left untouched. Returns the same results dict.
    """
    if not isinstance(results, dict):
        return results
    measurement = results.get("measurement_results")
    if not isinstance(measurement, dict):
        return results
    corrections: list[dict] = []
    for key, block in measurement.items():
        if not str(key).lower().endswith("dif") or not isinstance(block, Mapping):
            continue
        for facet, record in block.items():
            if not isinstance(record, Mapping):
                continue
            analysed = dif_analysed_n(record)
            if analysed is None:
                continue
            recorded = record.get("n")
            if isinstance(recorded, Mapping):
                values = [
                    int(value)
                    for name, value in recorded.items()
                    if str(name).strip().lower() not in DIF_MISSING_GROUP_LABELS
                    and isinstance(value, (int, float))
                    and not isinstance(value, bool)
                    and value > 0
                ]
                if sum(values) == analysed:
                    continue
                record["n_recorded_before"] = dict(recorded)
                record["n"] = analysed
                record["n_source"] = "dif_analysed_groups_sum"
                corrections.append({
                    "block": str(key),
                    "facet": str(facet),
                    "recorded_n": dict(recorded),
                    "analysed_n": analysed,
                })
                continue
            if (isinstance(recorded, (int, float))
                    and not isinstance(recorded, bool)
                    and int(recorded) == analysed):
                continue
            record["n_recorded_before"] = recorded
            record["n"] = analysed
            record["n_source"] = "dif_analysed_groups_sum"
            corrections.append({
                "block": str(key),
                "facet": str(facet),
                "recorded_n": recorded,
                "analysed_n": analysed,
            })
    if corrections:
        existing = results.get("dif_n_corrections")
        if not isinstance(existing, list):
            existing = []
            results["dif_n_corrections"] = existing
        existing.extend(corrections)
    return results


# ---------------------------------------------------------------------------
# Train-only preprocessing (Phase 1d section 4.4)
# ---------------------------------------------------------------------------


PREPROCESSING_FIT_SCOPE = "train_only"


def fit_imputer(
    train_X,
    test_X,
    *,
    columns=None,
    strategy="median",
    random_state=42,
):
    """Impute train and test with statistics fitted on TRAIN rows only.

    Returns (train_imputed, test_imputed, report). report['fit_scope'] is
    'train_only' and the report names the strategy, the fit row count and the
    missing counts before/after, so a Methods sentence can say what was
    imputed and on what. Fitting the imputer on the combined frame leaks test
    information into training; it is a silent methodological invalidity
    (Phase 1d section 4.4, checker code PREPROCESSING_FIT_ON_FULL_DATA).

    strategy is one of median / mean / most_frequent / iterative.
    """
    import numpy as np
    import pandas as pd

    if not isinstance(train_X, pd.DataFrame) or not isinstance(test_X, pd.DataFrame):
        raise TypeError("fit_imputer expects pandas DataFrames")
    method = str(strategy or "median").lower()
    if method not in ("median", "mean", "most_frequent", "iterative"):
        raise ValueError(f"fit_imputer: unknown strategy {strategy!r}")
    cols = list(columns) if columns is not None else [
        c for c in train_X.columns if c in test_X.columns
    ]
    if not cols:
        raise ValueError("fit_imputer: no shared columns to impute")
    tr = train_X.copy()
    te = test_X.copy()
    missing_before_train = int(tr[cols].isna().sum().sum())
    missing_before_test = int(te[cols].isna().sum().sum())
    used_strategy = method
    if method == "iterative" and len(cols) > 1:
        from sklearn.experimental import enable_iterative_imputer  # noqa: F401
        from sklearn.impute import IterativeImputer

        imputer = IterativeImputer(max_iter=5, random_state=random_state)
        tr[cols] = imputer.fit_transform(tr[cols])
        te[cols] = imputer.transform(te[cols])
    else:
        from sklearn.impute import SimpleImputer

        used_strategy = "median" if method == "iterative" else method
        imputer = SimpleImputer(strategy=used_strategy)
        tr[cols] = imputer.fit_transform(tr[cols])
        te[cols] = imputer.transform(te[cols])
    report = {
        "operation": "imputer",
        "strategy": used_strategy,
        "fit_scope": PREPROCESSING_FIT_SCOPE,
        "fit_n": int(len(tr)),
        "columns": [str(c) for c in cols],
        "missing_before_train": missing_before_train,
        "missing_before_test": missing_before_test,
        "random_state": int(random_state),
    }
    return tr, te, report


def fit_scaler(train_X, test_X, *, columns=None, method="standard"):
    """Scale train and test with parameters fitted on TRAIN rows only.

    Companion to fit_imputer; returns the same report shape with
    operation='scaler' and fit_scope='train_only'.
    """
    import pandas as pd

    if not isinstance(train_X, pd.DataFrame) or not isinstance(test_X, pd.DataFrame):
        raise TypeError("fit_scaler expects pandas DataFrames")
    key = str(method or "standard").lower()
    if key not in ("standard", "minmax", "robust"):
        raise ValueError(f"fit_scaler: unknown method {method!r}")
    cols = list(columns) if columns is not None else [
        c for c in train_X.columns if c in test_X.columns
    ]
    if not cols:
        raise ValueError("fit_scaler: no shared columns to scale")
    from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler

    scaler_cls = {
        "standard": StandardScaler,
        "minmax": MinMaxScaler,
        "robust": RobustScaler,
    }[key]
    scaler = scaler_cls()
    tr = train_X.copy()
    te = test_X.copy()
    tr[cols] = scaler.fit_transform(tr[cols])
    te[cols] = scaler.transform(te[cols])
    report = {
        "operation": "scaler",
        "method": key,
        "fit_scope": PREPROCESSING_FIT_SCOPE,
        "fit_n": int(len(tr)),
        "columns": [str(c) for c in cols],
    }
    return tr, te, report


# ---------------------------------------------------------------------------
# Imbalance parity (F20)
# ---------------------------------------------------------------------------


def scale_pos_weight(y_train, positive_label=1) -> float:
    """The XGBoost scale_pos_weight value: negatives / positives.

    The same imbalance handling must be applied to every model family or the
    comparison is not a comparison (F20: balanced class weights were applied
    to scikit-learn models but not to XGBoost, whose positive-class recall at
    the default threshold was .01 and whose "best" accuracy was a
    majority-class artifact).
    """
    import numpy as np

    y = np.asarray(y_train).ravel()
    positive = int(np.sum(y == positive_label))
    negative = int(np.sum(y != positive_label))
    if positive == 0:
        raise ValueError("scale_pos_weight: no positive rows in y_train")
    return float(negative) / float(positive)


def imbalance_handling_for_model(model_name, y_train, *, positive_label=1) -> dict:
    """The certified imbalance-handling parameters for one model family.

    Returns a dict with strategy, params (to pass to the model constructor)
    and note. The contract is parity: every model in the battery gets its
    family's mechanism, and the Methods text says the same thing for every
    model. Families with no native mechanism (MLP, GradientBoosting) are told
    to use sample weights or threshold tuning rather than being left silently
    unweighted.
    """
    import numpy as np

    y = np.asarray(y_train).ravel()
    n_pos = int(np.sum(y == positive_label))
    n_neg = int(np.sum(y != positive_label))
    ratio = (float(n_neg) / float(n_pos)) if n_pos else None
    key = "".join(ch for ch in str(model_name).lower() if ch.isalnum())
    base = {
        "model": str(model_name),
        "n_positive": n_pos,
        "n_negative": n_neg,
        "class_ratio": ratio,
        "minority_pct": round(min(n_pos, n_neg) / max(len(y), 1), 4),
    }
    if "xgboost" in key or "xgb" in key:
        base.update(
            {
                "strategy": "scale_pos_weight",
                "params": {"scale_pos_weight": float(ratio) if ratio else 1.0},
                "note": "XGBoost does not accept class_weight; scale_pos_weight is its balanced-weight equivalent.",
            }
        )
    elif "lightgbm" in key or "lgbm" in key:
        base.update(
            {
                "strategy": "scale_pos_weight",
                "params": {"scale_pos_weight": float(ratio) if ratio else 1.0},
                "note": "LightGBM: scale_pos_weight (or is_unbalance=True) is its class-weight equivalent.",
            }
        )
    elif "catboost" in key:
        base.update(
            {
                "strategy": "auto_class_weights",
                "params": {"auto_class_weights": "Balanced"},
                "note": "CatBoost: auto_class_weights='Balanced'.",
            }
        )
    elif "mlp" in key or "gradientboosting" in key:
        base.update(
            {
                "strategy": "sample_weight_or_threshold",
                "params": {},
                "note": "No native class_weight: pass sample_weight to fit or tune the decision threshold, and say so in Methods.",
            }
        )
    elif "stacking" in key:
        base.update(
            {
                "strategy": "base_learners",
                "params": {},
                "note": "Weight the base learners; the meta-learner is fitted on their outputs.",
            }
        )
    else:
        base.update(
            {
                "strategy": "class_weight",
                "params": {"class_weight": "balanced"},
                "note": "scikit-learn API: class_weight='balanced' is the project default.",
            }
        )
    return base


def imbalance_parity_plan(models, y_train, *, positive_label=1) -> dict:
    """One documented imbalance-handling plan for the whole model battery.

    parity is False when any model would run unweighted while another is
    weighted -- the condition that made F20 possible. Generated analysis code
    should call this once and pass plan['models'][name]['params'] into every
    constructor, so the Methods sentence is true for every model.
    """
    import numpy as np

    model_list = [str(name) for name in (models or [])]
    plan = {}
    strategies = set()
    needs_attention = []
    for name in model_list:
        entry = imbalance_handling_for_model(
            name, y_train, positive_label=positive_label
        )
        plan[name] = entry
        strategies.add(entry["strategy"])
        if entry["strategy"] in ("sample_weight_or_threshold",):
            needs_attention.append(name)
    return {
        "models": plan,
        "strategies": sorted(strategies),
        "parity": not needs_attention,
        "needs_attention": needs_attention,
        "n": int(len(np.asarray(y_train).ravel())) if model_list else 0,
        "note": (
            "Apply the per-family parameter in models[name]['params'] to every "
            "model; do not rely on SMOTE when a group-aware split is in use."
        ),
    }


# ---------------------------------------------------------------------------
# Survey weights and BRR replicate weights (F22)
# ---------------------------------------------------------------------------


def replicate_weight_columns(
    base_variable,
    n_replicates,
    columns=None,
):
    """The column names of a BRR replicate-weight family.

    HSLS:09 public-use files name the 200 base-year student replicate weights
    W1STUDENT001 ... W1STUDENT200. The registry declares the pattern; this
    helper resolves it against an actual column list and reports any missing
    names instead of silently returning a short matrix.
    """
    names = [f"{base_variable}{index:03d}" for index in range(1, int(n_replicates) + 1)]
    out = {
        "base_variable": str(base_variable),
        "n_replicates": int(n_replicates),
        "columns": names,
        "missing": [],
    }
    if columns is not None:
        present = set(map(str, columns))
        out["missing"] = [name for name in names if name not in present]
        out["complete"] = not out["missing"]
    else:
        out["complete"] = None
    return out


def _as_replicate_matrix(replicate_weights, n_rows):
    """Coerce replicate weights to an (n, R) float matrix, or raise."""
    import numpy as np
    import pandas as pd

    if isinstance(replicate_weights, pd.DataFrame):
        matrix = replicate_weights.to_numpy(dtype=float)
    else:
        matrix = np.asarray(replicate_weights, dtype=float)
    if matrix.ndim == 1:
        matrix = matrix.reshape(-1, 1)
    if matrix.ndim != 2:
        raise ValueError(
            "replicate_weights must be an (n_rows, n_replicates) array or a "
            f"DataFrame; got shape {matrix.shape}"
        )
    if matrix.shape[0] != n_rows:
        raise ValueError(
            f"replicate_weights has {matrix.shape[0]} rows but values has {n_rows}"
        )
    if matrix.shape[1] < 2:
        raise ValueError("replicate_weights needs at least two replicate columns")
    return matrix


def weighted_mean_brr(
    values,
    weights,
    replicate_weights,
    *,
    alpha=DEFAULT_ALPHA,
    fay_k=0.0,
    weight_variable=None,
) -> dict:
    """Weighted mean with a BRR design-based standard error (F22).

    HSLS:09's public-use files support exactly this: the analysis weight
    (e.g. W1STUDENT) plus 200 BRR replicate weights (W1STUDENT001 ... 200).
    The BRR variance (NCES 2020-004 eq. 5-1; Wolter 2007) is

        var(theta) = 1/R * sum_r (theta_r - theta)^2

    where theta_r is the weighted mean computed with replicate weight r. Fay's
    adjustment divides by (1 - fay_k)^2; HSLS:09 uses standard BRR, so
    fay_k=0 is the default. Strata and PSU identifiers are NOT needed -- they
    are baked into the replicate weights, and for public-use HSLS:09 they are
    suppressed anyway (-5). This is why the old registry sentence ("weights
    cannot be used correctly without strata and PSUs") was exactly backwards
    (F22).

    values are the analysis variable (e.g. ever attended college); weights is
    the analysis weight; replicate_weights is an (n, R) array/DataFrame (see
    replicate_weight_columns).
    """
    import numpy as np

    v = np.asarray(values, dtype=float).ravel()
    w = np.asarray(weights, dtype=float).ravel()
    if len(v) != len(w):
        raise ValueError("values and weights must have the same length")
    matrix = _as_replicate_matrix(replicate_weights, len(v))
    keep = np.isfinite(v) & np.isfinite(w) & np.all(np.isfinite(matrix), axis=1)
    v, w, matrix = v[keep], w[keep], matrix[keep]
    if v.size == 0:
        raise ValueError("weighted_mean_brr: no finite rows")
    if np.any(w < 0) or w.sum() <= 0:
        raise ValueError("weights must be non-negative and sum to a positive number")

    def _wmean(weights_row, values):
        total = float(weights_row.sum())
        if total <= 0:
            raise ValueError("replicate weight column sums to zero")
        return float(np.sum(weights_row * values) / total)

    estimate = _wmean(w, v)
    theta_r = []
    for index in range(matrix.shape[1]):
        column = matrix[:, index]
        try:
            theta_r.append(_wmean(column, v))
        except ValueError:
            continue
    if len(theta_r) < 2:
        raise ValueError("weighted_mean_brr: fewer than two usable replicate weights")
    theta_r = np.asarray(theta_r, dtype=float)
    scale = 1.0 / ((1.0 - float(fay_k)) ** 2)
    variance = scale * float(np.mean((theta_r - estimate) ** 2))
    se = float(np.sqrt(max(variance, 0.0)))
    z = 1.959963984540054
    try:
        from scipy import stats

        z = float(stats.norm.ppf(1.0 - alpha / 2.0))
    except Exception:  # noqa: BLE001 - scipy absent in some sandboxes
        pass
    return {
        "estimate": estimate,
        "se": se,
        "ci_lower": estimate - z * se,
        "ci_upper": estimate + z * se,
        "n": int(v.size),
        "n_replicates": int(theta_r.size),
        "method": "BRR",
        "variance_formula": "var = 1/R * sum_r (theta_r - theta)^2",
        "fay_k": float(fay_k),
        "alpha": float(alpha),
        "weighted": True,
        "weight_variable": None if weight_variable is None else str(weight_variable),
    }


#: Phase 1j batch 47: the helper's record of its calls, written in the run
#: folder. In dev round 110 the analysis kept this helper's threshold (0.2959)
#: for every model's thresholded metrics and then stored the calibration
#: pipeline's threshold block as results["decision_threshold"]: nothing that
#: reached results.json named the 0.2959's rule, its training base rate or
#: whose probabilities gave it. The host reads this record when it names the
#: two thresholds (src.decision_thresholds). The return value is unchanged.
DECISION_THRESHOLD_RECORD = "decision_threshold_record.json"
DECISION_THRESHOLD_RECORD_SCHEMA = "decision_threshold_record/1"
#: A run folder holds the run's locked research spec. The record is written
#: only where this file sits (beside this module, as in a run, or in the
#: working directory), so a test or any other caller writes nothing.
DECISION_THRESHOLD_RUN_MARKER = "research_spec.json"
#: The record keeps this many calls, newest last (display retries and
#: revision cycles call the helper again).
DECISION_THRESHOLD_RECORD_CALLS = 20
#: What the record says of model_name or prediction_scope when the caller did
#: not pass it.
DECISION_THRESHOLD_NOT_STATED = "not stated"


def _decision_threshold_run_dir():
    """The run folder: where the research spec is, beside this module or in the
    working directory. None anywhere else, so nothing is written outside a run."""
    for folder in (os.path.dirname(os.path.abspath(__file__)), os.getcwd()):
        if os.path.isfile(os.path.join(folder, DECISION_THRESHOLD_RUN_MARKER)):
            return folder
    return None


def _decision_threshold_write_record(call):
    """Append one call to the run's record, keeping the newest few.

    Written only in a run folder, and never a reason for the helper to fail:
    without the record the host names the threshold's rule "not recorded by
    the analysis".
    """
    import json

    try:
        run_dir = _decision_threshold_run_dir()
        if run_dir is None:
            return
        path = os.path.join(run_dir, DECISION_THRESHOLD_RECORD)
        calls = []
        if os.path.isfile(path):
            try:
                with open(path, encoding="utf-8") as handle:
                    existing = json.load(handle)
                if isinstance(existing, dict) and isinstance(existing.get("calls"), list):
                    calls = [item for item in existing["calls"] if isinstance(item, dict)]
            except (OSError, ValueError):
                calls = []
        calls.append(call)
        record = {
            "schema": DECISION_THRESHOLD_RECORD_SCHEMA,
            "helper": "analysis_helpers.decision_threshold_from_training",
            "calls": calls[-DECISION_THRESHOLD_RECORD_CALLS:],
        }
        temporary = path + ".tmp"
        try:
            with open(temporary, "w", encoding="utf-8") as handle:
                json.dump(record, handle, indent=1, default=_itr_json_default)
            os.replace(temporary, path)
        finally:
            if os.path.exists(temporary):
                os.remove(temporary)
    except Exception:  # noqa: BLE001 - the record never blocks the threshold
        return


def decision_threshold_from_training(
    y_train,
    train_prob,
    *,
    capacity=None,
    positive_label=1,
    spec_reason=None,
    model_name=None,
    prediction_scope=None,
):
    """The ONE decision threshold every model uses, fixed on TRAINING data.

    Phase 1f section 6 (H20). The Phase 1e dropout paper thresholded at 0.50
    and reported "the stacking ensemble flagged 0 students" at a 4% base rate:
    at that base rate a 0.50 threshold tells the reader nothing, and each model
    could pick its own threshold without anyone noticing.

    Rule: the threshold is computed once, on the training set, and is the same
    for every model. The default is the training quantile that flags the
    training base rate; if the locked spec states a capacity (e.g. the top 10%
    of students), use that capacity instead. 0.50 is available only through
    spec_reason, which must say why.

    Phase 1j batch 47: model_name names the model whose training
    probabilities train_prob holds, and prediction_scope says whether they are
    in-sample ("in_sample": the model was fitted on these same training rows)
    or out-of-fold ("out_of_fold"). Both go into the run's record
    (DECISION_THRESHOLD_RECORD) as given, or as "not stated"; the record is
    written only inside a run folder and a failed write never fails the call.

    Returns a JSON-ready record; store it as results["decision_threshold"] and
    pass record["threshold"] to classification_metrics for every model.
    """
    import numpy as np

    y = np.asarray(y_train).ravel()
    p_raw = np.asarray(train_prob, dtype=float).ravel()
    finite = p_raw[np.isfinite(p_raw)]
    if finite.size and (finite.min() < 0.0 or finite.max() > 1.0):
        raise ValueError(
            "decision_threshold_from_training: train_prob must be predicted "
            "probabilities in [0, 1] (got "
            + str(float(finite.min()))
            + " .. "
            + str(float(finite.max()))
            + ")"
        )
    p = np.clip(p_raw, 1e-12, 1 - 1e-12)
    if len(y) != len(p):
        raise ValueError("y_train and train_prob must have the same length")
    keep = np.isfinite(p) & np.isfinite(y.astype(float))
    y = y[keep].astype(float)
    p = p[keep]
    if not len(y):
        raise ValueError("no finite training rows")
    base_rate = float(np.mean(y == positive_label))
    record = {
        "n_train": int(len(y)),
        "train_base_rate": round(base_rate, 6),
        "positive_label": positive_label,
        "capacity": None if capacity is None else float(capacity),
        "spec_reason": None if spec_reason is None else str(spec_reason),
    }
    if spec_reason:
        threshold = 0.5
        rule = "spec_declared_0.50"
    elif capacity is not None:
        rate = min(max(float(capacity), 1e-6), 0.999999)
        threshold = float(np.quantile(p, 1.0 - rate))
        rule = "training_capacity_top_quantile"
    else:
        rate = min(max(base_rate, 1e-6), 0.999999)
        threshold = float(np.quantile(p, 1.0 - rate))
        rule = "training_quantile_at_training_base_rate"
    flagged = p >= threshold
    record.update(
        {
            "threshold": float(threshold),
            "rule": rule,
            "flag_rate_train": round(float(np.mean(flagged)), 6),
            "declaration": (
                "One threshold, computed on the training set and applied to every "
                "model; stated in Methods. " + rule
            ),
        }
    )
    _decision_threshold_write_record(
        {
            "threshold": record["threshold"],
            "rule": record["rule"],
            "n_train": record["n_train"],
            "train_base_rate": record["train_base_rate"],
            "flag_rate_train": record["flag_rate_train"],
            "capacity": record["capacity"],
            "spec_reason": record["spec_reason"],
            "model_name": (
                DECISION_THRESHOLD_NOT_STATED
                if model_name is None or not str(model_name).strip()
                else str(model_name).strip()
            ),
            "prediction_scope": (
                DECISION_THRESHOLD_NOT_STATED
                if prediction_scope is None or not str(prediction_scope).strip()
                else str(prediction_scope).strip()
            ),
        }
    )
    return record


def fit_causal_forest(
    frame,
    treatment_col,
    outcome_col,
    covariates,
    *,
    n_estimators=500,
    honest=True,
    cv_folds=5,
    discrete_treatment=None,
    group_col=None,
    random_state=42,
    **forest_kwargs,
):
    """Fit econml's CausalForestDML correctly for a binary treatment (M5).

    Phase 1f: the Phase 1e skill body and generated code constructed
    CausalForestDML(model_t=GradientBoostingClassifier(...)) for a binary
    treatment WITHOUT discrete_treatment=True. econml 0.16.0 then raises
    AttributeError("Cannot use a classifier as a first stage model when the
    target is continuous!") at fit time, so M5 failed even once econml was
    installed (verified inside edm-ars-sandbox:r4). This helper derives
    discrete_treatment from the treatment values, picks a classifier or
    regressor first stage accordingly, respects school groups in the
    cross-fitting splits when a group column is given, and sets honest=True.

    Returns the fitted econml estimator. Import econml lazily so the host
    (which does not install it) can import this module.
    """
    import numpy as np

    from econml.dml import CausalForestDML
    from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor

    treatment = np.asarray(frame[treatment_col]).ravel()
    outcome = np.asarray(frame[outcome_col], dtype=float).ravel()
    design = frame[list(covariates)]
    if discrete_treatment is None:
        discrete_treatment = bool(
            treatment.dtype.kind in ("O", "U", "S", "b")
            or np.unique(treatment[np.isfinite(treatment.astype(float))]).size <= 2
        )
    model_t = (
        GradientBoostingClassifier(random_state=random_state)
        if discrete_treatment
        else GradientBoostingRegressor(random_state=random_state)
    )
    forest = CausalForestDML(
        model_y=GradientBoostingRegressor(random_state=random_state),
        model_t=model_t,
        discrete_treatment=bool(discrete_treatment),
        n_estimators=int(n_estimators),
        honest=bool(honest),
        cv=int(cv_folds),
        random_state=int(random_state),
        **forest_kwargs,
    )
    groups = None
    if group_col and group_col in frame.columns:
        groups = np.asarray(frame[group_col])
    forest.fit(outcome, treatment, X=design, groups=groups)
    forest.fit_treatment = bool(discrete_treatment)
    return forest


def table1_brr(
    frame,
    variables,
    *,
    weight_col,
    replicate_columns,
    group_col=None,
    categorical=None,
    alpha=DEFAULT_ALPHA,
):
    """Weighted population descriptives with BRR standard errors (Q30).

    Phase 1f section 6. The public-use extract documents 200 BRR replicate
    weights per family; the analytic input now carries the row key and the
    wave-matched family (data_manifest.json 'brr'), so a population descriptor
    can carry a design-based standard error instead of a model-based one.

    One row per (group, variable[, level]): the weighted estimate, its BRR SE
    and the alpha interval. Numeric variables are weighted means; categorical
    variables are weighted proportions (one row per observed level). The weight
    and the replicate family are recorded in the payload so Methods can state
    them and no unweighted sample is described as representative.

    The fix trial (2026-11-10): the payload is a RECORD. No display builder
    reads results['table1_brr'], so no table of the paper prints these rows
    (a causal paper's Table 1 is its balance table). The payload's
    "declaration" used to say "Table 1 reports weighted population
    descriptives with BRR ..."; both causal papers released in round 2 then
    wrote that Table 1 uses BRR replicate weights, and the falsifier called it
    an error three times. The declaration now says what the block is and that
    no table prints it. The function and the results key keep their names:
    other code reads them.
    """
    import numpy as np
    import pandas as pd

    replicate_columns = list(replicate_columns or [])
    if len(replicate_columns) < 2:
        raise ValueError(
            "table1_brr needs at least two replicate weight columns; the "
            "analytic input carries none (data_manifest.json 'brr')"
        )
    for column in [weight_col, *replicate_columns]:
        if column not in frame.columns:
            raise ValueError("table1_brr: column not in the analytic input: " + str(column))
    categorical = dict(categorical or {})
    groups = [("overall", frame)]
    effective_group_col: Optional[str] = None if not group_col else str(group_col)
    group_meta: dict[str, Any] = {}
    if group_col and group_col in frame.columns:
        n_levels = int(frame[group_col].dropna().nunique())
        if n_levels == 0:
            effective_group_col = None
            group_meta["group_variable_requested"] = str(group_col)
            group_meta["group_variable_skipped_reason"] = "all_na_overall_only (0 observed levels)"
        elif n_levels > MAX_SUBGROUP_LEVELS:
            bin_col = f"{group_col}_binary"
            bin_levels = int(frame[bin_col].dropna().nunique()) if bin_col in frame.columns else 0
            if 1 <= bin_levels <= MAX_SUBGROUP_LEVELS:
                effective_group_col = bin_col
                group_meta["group_variable_requested"] = str(group_col)
                group_meta["group_variable_fallback"] = bin_col
                groups = [
                    (str(name), block)
                    for name, block in frame.groupby(bin_col, dropna=True, observed=True)
                ]
            else:
                effective_group_col = None
                group_meta["group_variable_requested"] = str(group_col)
                group_meta["group_variable_skipped_reason"] = (
                    f"high_cardinality_overall_only ({n_levels} > {MAX_SUBGROUP_LEVELS})"
                )
        else:
            groups = [
                (str(name), block)
                for name, block in frame.groupby(group_col, dropna=True, observed=True)
            ]
    elif group_col:
        effective_group_col = None
        group_meta["group_variable_requested"] = str(group_col)
        group_meta["group_variable_skipped_reason"] = "missing_column_overall_only"
    rows = []
    for group_name, block in groups:
        for variable in variables:
            if variable not in block.columns:
                continue
            series = block[variable]
            declared = str(categorical.get(variable) or "").strip().lower()
            if declared in ("categorical", "factor", "binary") or (
                not declared and not pd.api.types.is_numeric_dtype(series)
            ):
                levels = sorted(
                    str(value) for value in series.dropna().astype(str).unique()
                )
                for level in levels:
                    indicator = (series.astype(str) == level).astype(float)
                    stats = weighted_mean_brr(
                        indicator,
                        block[weight_col],
                        block[replicate_columns],
                        alpha=alpha,
                        weight_variable=weight_col,
                    )
                    rows.append(
                        {
                            "group": group_name,
                            "variable": str(variable),
                            "level": level,
                            "estimate": stats["estimate"],
                            "se": stats["se"],
                            "ci_lower": stats["ci_lower"],
                            "ci_upper": stats["ci_upper"],
                            "n": stats["n"],
                        }
                    )
            else:
                stats = weighted_mean_brr(
                    pd.to_numeric(series, errors="coerce"),
                    block[weight_col],
                    block[replicate_columns],
                    alpha=alpha,
                    weight_variable=weight_col,
                )
                rows.append(
                    {
                        "group": group_name,
                        "variable": str(variable),
                        "level": None,
                        "estimate": stats["estimate"],
                        "se": stats["se"],
                        "ci_lower": stats["ci_lower"],
                        "ci_upper": stats["ci_upper"],
                        "n": stats["n"],
                    }
                )
    payload: dict[str, Any] = {
        "table": "table1_brr",
        "method": "BRR",
        "weight_variable": str(weight_col),
        "n_replicate_columns": int(len(replicate_columns)),
        "group_variable": effective_group_col,
        "alpha": float(alpha),
        "n_groups": len(groups),
        "rows": rows,
        "declaration": (
            "Weighted population descriptives with BRR design-based standard "
            "errors (the analytic input carries the source row key and the "
            "wave-matched replicate family). These descriptives are recorded "
            "in this block; no table of the paper prints them."
        ),
    }
    payload.update(group_meta)
    return payload


def weighted_prediction_metrics(
    y_true,
    y_prob,
    weights,
    *,
    threshold=0.5,
    positive_label=1,
    weight_variable=None,
) -> dict:
    """Weighted sensitivity check for prediction metrics (F22).

    The primary prediction analysis stays on the analytic sample, unweighted.
    This block reports the same metrics reweighted to the sample frame as a
    sensitivity check, so a reader can see whether the ranking/calibration
    story survives weighting:

    * weighted AUC (via roc_auc_score sample_weight);
    * weighted Brier;
    * weighted prevalence vs unweighted prevalence.

    Weighted metrics describe the weighted sample, not the population; the
    interval needs BRR (use weighted_mean_brr for a scalar) and the Methods
    text must say which weight and which population.
    """
    import numpy as np
    from sklearn.metrics import brier_score_loss, roc_auc_score

    y = np.asarray(y_true).ravel().astype(float)
    p = np.clip(np.asarray(y_prob).ravel().astype(float), 1e-12, 1 - 1e-12)
    w = np.asarray(weights, dtype=float).ravel()
    if not (len(y) == len(p) == len(w)):
        raise ValueError("y_true, y_prob and weights must have the same length")
    keep = np.isfinite(y) & np.isfinite(p) & np.isfinite(w) & (w >= 0)
    y, p, w = y[keep], p[keep], w[keep]
    if w.sum() <= 0:
        raise ValueError("weights must sum to a positive number")
    out = {
        "n": int(len(y)),
        "n_positive": int(np.sum(y == positive_label)),
        "weight_variable": None if weight_variable is None else str(weight_variable),
        "unweighted": {},
        "weighted": {},
    }
    try:
        out["unweighted"]["auc"] = float(roc_auc_score(y, p))
        out["weighted"]["auc"] = float(roc_auc_score(y, p, sample_weight=w))
    except Exception as exc:  # noqa: BLE001
        out["auc_error"] = str(exc)
    out["unweighted"]["brier"] = float(brier_score_loss(y, np.clip(p, 0, 1)))
    out["weighted"]["brier"] = float(
        np.sum(w * (np.clip(p, 0, 1) - y) ** 2) / np.sum(w)
    )
    out["unweighted"]["prevalence"] = float(np.mean(y))
    out["weighted"]["prevalence"] = float(np.sum(w * y) / np.sum(w))
    flagged = (p >= float(threshold)).astype(float)
    out["unweighted"]["flagged_rate"] = float(np.mean(flagged))
    out["weighted"]["flagged_rate"] = float(np.sum(w * flagged) / np.sum(w))
    out["threshold"] = float(threshold)
    out["note"] = (
        "weighted metrics are a sensitivity check on the weighted sample; the "
        "primary estimand stays the analytic-sample unweighted one unless the "
        "spec declares otherwise"
    )
    return out


# V9 M3: Certified empirical causal designs (Staggered DiD, RD, IV/2SLS).
# Guarded with flat-import fallback because analysis_helpers.py is copied flat
# into /workspace/ inside the Docker sandbox without the src/ package prefix.
try:
    from src.empirical_causal_designs import (  # noqa: E402, F401
        iv_2sls_battery,
        rd_local_linear_battery,
        staggered_did_att_gt,
    )
except ImportError:
    try:
        from empirical_causal_designs import (  # type: ignore[no-redef]  # noqa: E402, F401
            iv_2sls_battery,
            rd_local_linear_battery,
            staggered_did_att_gt,
        )
    except ImportError:
        pass
