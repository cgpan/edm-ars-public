"""Compute the numbers the Writer keeps reaching for -- before it writes.

The Phase 1c brief (section 2.1.6) names ICC, class balance, cluster counts
and cluster-size summaries, and split sizes. Some of these exist in a good
run's results.json and some do not; the paper that exposed the defect cited
results.icc.icc while the 240-key inventory cap had hidden that key from the
Writer, so the PDF printed the key as text. Computing them is not enough --
they must be in the inventory the Writer is given, and an ICC computed on
reconstructed pseudo-schools must carry validated=false so the Writer has to
say so.

This module only reads artifacts. It never fits a model and never invents a
value: when the outcome or the cluster ids are absent, it adds a
"not_computable" record instead of a number.

Phase 1d (section 2.3) adds three jobs the released paper proved were missing:

* **one estimand, one key.** The p1j results object held
  best_model=StackingEnsemble while best_model_ci_standard was the
  RandomForest's interval, so the same quantity appeared with two values
  (F13). derive_canonical_estimates() keeps one canonical key per quantity
  and moves any conflicting artifact value to alternative_estimates, labelled
  with the model it actually belongs to (found by exact value match, not by
  guessing).
* **the ICC's n.** The paper printed 186 reconstructed clusters and an
  average of 15.60 students; 3,576 test students / 186 clusters = 19.2 (F14).
  enrich_artifacts() always recomputes n_students and the average from the
  cluster artifact, and keeps a mismatching reported average as a labelled
  alternative rather than letting it stand.
* **the subgroup spread and the cells that could not be scored** (F17).
  compute_subgroup_spread() gives the Writer a keyed spread (range of the
  primary metric) and, for every level that is present in the test split but
  absent from results.subgroup_performance, its label, n and number of
  positives with the reason it could not be scored.
"""
from __future__ import annotations

import json
import os
import re
from typing import Any, Optional

import pandas as pd

#: The pre-specified minimum cell size for interpretation (F16 / section 4.1).
DEFAULT_MIN_CELL_N = 25

#: Non-ensemble model families. A "single" model is the best model whose class
#: is not an ensemble; the paper's Table 1 best model was a StackingEnsemble,
#: so best_model and best_single_model are different quantities (F10/F13).
_ENSEMBLE_TOKENS = ("stack", "ensemble", "blend", "vote", "bag", "boost_meta")

#: Metrics the canonical summary understands, and their direction.
_METRIC_DIRECTION = {
    "auc": "max",
    "auroc": "max",
    "pr_auc": "max",
    "accuracy": "max",
    "balanced_accuracy": "max",
    "f1": "max",
    "f1_macro": "max",
    "f1_positive": "max",
    "precision": "max",
    "recall": "max",
    "r2": "max",
    "rmse": "min",
    "mae": "min",
}


def _read_first_column(path: str) -> Optional[pd.Series]:
    try:
        frame = pd.read_csv(path)
    except Exception:  # noqa: BLE001 - a missing artifact is a fact
        return None
    if frame.empty or frame.shape[1] == 0:
        return None
    return frame.iloc[:, 0]


def _read_json(path: str) -> Any:
    try:
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return None


def _f(value: Any) -> Optional[float]:
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if number != number or number in (float("inf"), float("-inf")):
        return None
    return number


def _cluster_sizes(clusters: pd.Series) -> dict[str, Any]:
    sizes = clusters.dropna().astype(str).value_counts()
    if sizes.empty:
        return {}
    values = sizes.to_numpy(dtype=float)
    return {
        "n_clusters": int(len(values)),
        "n_students": int(values.sum()),
        "avg_cluster_size": float(values.mean()),
        "median_cluster_size": float(pd.Series(values).median()),
        "min_cluster_size": int(values.min()),
        "max_cluster_size": int(values.max()),
    }


def anova_icc(
    outcome: pd.Series,
    clusters: pd.Series,
    *,
    validated: bool = False,
    cluster_source: str = "reconstructed pseudo-school clusters (public-use file)",
) -> dict[str, Any]:
    """One-way random-effects ICC for a balanced-or-unbalanced design.

    The ANOVA estimator, not a mixed model: it needs no extra dependency and
    it is the same quantity a reader means by "the ICC". For a binary outcome
    it is the ANOVA approximation, which is why the result is labelled
    unvalidated on reconstructed clusters regardless.
    """
    frame = pd.DataFrame({"y": outcome, "cluster": clusters}).dropna()
    if frame.empty:
        return {"status": "not_computable", "reason": "no complete outcome/cluster rows"}
    frame["y"] = pd.to_numeric(frame["y"], errors="coerce")
    frame = frame.dropna(subset=["y"])
    if frame.empty:
        return {"status": "not_computable", "reason": "outcome is not numeric"}
    groups = frame.groupby("cluster", sort=False)["y"]
    k = int(groups.ngroups)
    n = int(len(frame))
    if k < 3 or n - k < 2:
        return {
            "status": "not_computable",
            "reason": f"too few clusters for an ICC (k={k}, n={n})",
        }
    grand = float(frame["y"].mean())
    sizes = groups.size().to_numpy(dtype=float)
    means = groups.mean().to_numpy(dtype=float)
    ss_between = float((sizes * (means - grand) ** 2).sum())
    ss_within = float(
        ((frame["y"] - frame.groupby("cluster")["y"].transform("mean")) ** 2).sum()
    )
    df_b = k - 1
    df_w = n - k
    if df_b <= 0 or df_w <= 0:
        return {"status": "not_computable", "reason": "zero degrees of freedom"}
    msb = ss_between / df_b
    msw = ss_within / df_w
    k_bar = (n - float((sizes**2).sum()) / n) / (k - 1)
    denominator = msb + (k_bar - 1.0) * msw
    if denominator <= 0:
        return {"status": "not_computable", "reason": "degenerate variance"}
    icc = (msb - msw) / denominator
    return {
        "status": "computed",
        "icc": float(icc),
        "msb": float(msb),
        "msw": float(msw),
        "n_clusters": k,
        "n_students": n,
        "avg_cluster_size": float(n / k),
        "k_bar": float(k_bar),
        "method": "one-way random-effects ANOVA estimator",
        "validated": bool(validated),
        "cluster_source": cluster_source,
    }


def _class_balance(outcome: pd.Series) -> Optional[dict[str, Any]]:
    values = pd.to_numeric(outcome, errors="coerce").dropna()
    if values.empty or not values.isin([0, 1]).all():
        return None
    n = len(values)
    positive = int((values == 1).sum())
    return {
        "class_0": float((n - positive) / n),
        "class_1": float(positive / n),
        "n_0": int(n - positive),
        "n_1": positive,
    }


# ---------------------------------------------------------------------------
# One estimand, one key (F13)
# ---------------------------------------------------------------------------


def _model_metrics(results: dict[str, Any]) -> dict[str, dict[str, Any]]:
    models = results.get("all_models")
    if not isinstance(models, dict):
        return {}
    return {name: row for name, row in models.items() if isinstance(row, dict)}


def _primary_metric(results: dict[str, Any]) -> str:
    """The primary metric key, lowercased: results.json may say "AUC"."""
    declared = results.get("primary_metric")
    if isinstance(declared, str) and declared.strip():
        return declared.strip().lower()
    models = _model_metrics(results)
    for candidate in ("auc", "pr_auc", "accuracy", "balanced_accuracy", "rmse", "mae", "r2"):
        if any(_f(row.get(candidate)) is not None for row in models.values()):
            return candidate
    return "auc"


def _is_ensemble(name: str) -> bool:
    lowered = str(name or "").lower()
    return any(token in lowered for token in _ENSEMBLE_TOKENS)


def _rank_models(results: dict[str, Any], names: list[str], metric: str) -> Optional[str]:
    models = _model_metrics(results)
    direction = _METRIC_DIRECTION.get(metric, "max")
    scored: list[tuple[float, str]] = []
    for name in names:
        value = _f(models.get(name, {}).get(metric))
        if value is not None:
            scored.append((value, name))
    if not scored:
        return None
    scored.sort(key=lambda item: item[0], reverse=(direction == "max"))
    return scored[0][1]


def best_model_name(results: dict[str, Any]) -> Optional[str]:
    """The canonical best model: the declared one, else the metric winner."""
    models = _model_metrics(results)
    declared = results.get("best_model")
    if isinstance(declared, str) and declared in models:
        return declared
    return _rank_models(results, sorted(models), _primary_metric(results))


def best_single_model_name(results: dict[str, Any]) -> Optional[str]:
    """The best non-ensemble model (different from best_model when it stacks)."""
    models = _model_metrics(results)
    if not models:
        return None
    single = [name for name in sorted(models) if not _is_ensemble(name)]
    winner = _rank_models(results, single, _primary_metric(results))
    if winner:
        return winner
    best = best_model_name(results)
    return best


def _interval_owner(results: dict[str, Any], pair: Any, method: str) -> Optional[str]:
    """The model whose reported CI is exactly *pair*, or None.

    Exact float identity, not a tolerance: the defect is one artifact holding
    another model's interval, so the signature is bit-equality.
    """
    if not isinstance(pair, (list, tuple)) or len(pair) != 2:
        return None
    low, high = _f(pair[0]), _f(pair[1])
    if low is None or high is None:
        return None
    suffix = "auc_ci" if method == "standard" else "auc_ci_clustered"
    for name, row in _model_metrics(results).items():
        row_low = _f(row.get(f"{suffix}_lower"))
        row_high = _f(row.get(f"{suffix}_upper"))
        if row_low == low and row_high == high:
            return name
    return None


def _canonical_interval(
    results: dict[str, Any], model: Optional[str], method: str
) -> Optional[list[float]]:
    if not model:
        return None
    row = _model_metrics(results).get(model)
    if not row:
        return None
    suffix = "auc_ci" if method == "standard" else "auc_ci_clustered"
    low = _f(row.get(f"{suffix}_lower"))
    high = _f(row.get(f"{suffix}_upper"))
    if low is None or high is None:
        return None
    return [low, high]


def canonical_summary(results: Optional[dict[str, Any]]) -> dict[str, Any]:
    """Pure view of the canonical keys, for the Writer contract and checks.

    Does not mutate. derive_canonical_estimates() applies the same rules to
    the artifact.
    """
    results = results if isinstance(results, dict) else {}
    models = _model_metrics(results)
    best = best_model_name(results)
    single = best_single_model_name(results)
    metric = _primary_metric(results)
    conflicts: list[dict[str, Any]] = []
    intervals: dict[str, dict[str, Any]] = {}
    for key, method, expected in (
        ("best_model_ci_standard", "standard", best),
        ("best_model_ci_clustered", "clustered", best),
        ("best_single_model_ci_standard", "standard", single),
        ("best_single_model_ci_clustered", "clustered", single),
    ):
        stored = results.get(key)
        canonical = _canonical_interval(results, expected, method)
        entry: dict[str, Any] = {
            "key": "results." + key,
            "model": expected,
            "method": method,
            "canonical": canonical,
            "stored": stored,
        }
        if canonical is not None and isinstance(stored, (list, tuple)) and len(stored) == 2:
            stored_pair = [_f(stored[0]), _f(stored[1])]
            if stored_pair != canonical:
                owner = _interval_owner(results, stored, method)
                entry["stored_model"] = owner
                entry["conflict"] = True
                conflicts.append(
                    {
                        "code": "CANONICAL_INTERVAL_CONFLICT",
                        "key": "results." + key,
                        "stored": stored_pair,
                        "stored_model": owner,
                        "canonical": canonical,
                        "canonical_model": expected,
                        "message": (
                            f"{key} holds "
                            f"[{_fmt(stored_pair[0])}, {_fmt(stored_pair[1])}], which "
                            f"belongs to {owner or 'no reported model'}, not to the "
                            f"canonical model {expected} "
                            f"([{_fmt(canonical[0])}, {_fmt(canonical[1])}])."
                        ),
                    }
                )
        intervals[key] = entry
    declared = results.get("best_model")
    if isinstance(declared, str) and best and declared in models and declared != best:
        conflicts.append(
            {
                "code": "CANONICAL_BEST_MODEL_CONFLICT",
                "key": "results.best_model",
                "stored": declared,
                "canonical": best,
                "message": (
                    f"results.best_model is {declared} but the primary metric "
                    f"({metric}) ranks {best} first."
                ),
            }
        )
    declared_single = results.get("best_single_model")
    if isinstance(declared_single, str) and single and declared_single != single:
        conflicts.append(
            {
                "code": "CANONICAL_BEST_SINGLE_MODEL_CONFLICT",
                "key": "results.best_single_model",
                "stored": declared_single,
                "canonical": single,
                "message": (
                    f"results.best_single_model is {declared_single} but the best "
                    f"non-ensemble model is {single}."
                ),
            }
        )
    metric_value = _f(results.get("best_metric_value"))
    canonical_value = _f(models.get(best, {}).get(metric)) if best else None
    if (
        metric_value is not None
        and canonical_value is not None
        and metric_value != canonical_value
    ):
        conflicts.append(
            {
                "code": "CANONICAL_BEST_METRIC_CONFLICT",
                "key": "results.best_metric_value",
                "stored": metric_value,
                "canonical": canonical_value,
                "canonical_model": best,
                "message": (
                    f"results.best_metric_value ({metric_value}) is not "
                    f"{best}.{metric} ({canonical_value})."
                ),
            }
        )
    calibration = results.get("calibration")
    calibration_model: Optional[str] = None
    calibration_source = "absent"
    if isinstance(calibration, dict):
        model = calibration.get("model")
        if isinstance(model, str) and model.strip():
            calibration_model = model.strip()
            calibration_source = str(calibration.get("model_source") or "results.calibration")
        else:
            figure_model = _figure_model_for_estimand(results, "calibration_curve")
            if figure_model:
                calibration_model = figure_model
                calibration_source = "figures_metadata"
            else:
                calibration_source = "unrecorded"
    declared_metric = results.get("primary_metric")
    return {
        "best_model": best,
        "best_single_model": single,
        "primary_metric": metric,
        "primary_metric_label": (
            declared_metric.strip()
            if isinstance(declared_metric, str) and declared_metric.strip()
            else metric.upper()
        ),
        "models": sorted(models),
        "declared_best_model": declared if isinstance(declared, str) else None,
        "intervals": intervals,
        "calibration": {
            "model": calibration_model,
            "source": calibration_source,
        },
        "conflicts": conflicts,
    }


def _fmt(value: Optional[float]) -> str:
    return "--" if value is None else f"{value:.4f}"


def _figure_model_for_estimand(
    results: dict[str, Any], estimand: str
) -> Optional[str]:
    raw = results.get("figures_metadata")
    records: list[dict[str, Any]] = []
    if isinstance(raw, list):
        records = [r for r in raw if isinstance(r, dict)]
    elif isinstance(raw, dict):
        records = [r for r in raw.values() if isinstance(r, dict)]
    for record in records:
        kind = str(record.get("estimand") or "").lower()
        if kind.startswith(estimand.split("_")[0]) or kind == estimand:
            model = record.get("model")
            if isinstance(model, str) and model.strip():
                return model.strip()
    return None


def derive_canonical_estimates(results: Optional[dict[str, Any]]) -> dict[str, Any]:
    """Apply the canonical-key rules to *results* (mutates) and return a summary.

    Rules, documented in one place because the paper's F13 was precisely two
    artifacts disagreeing about one quantity:

    1. results.best_model is the declared model if it is one of all_models,
       else the primary-metric winner.
    2. results.best_single_model is the primary-metric winner among models
       whose name is not an ensemble.
    3. A bootstrap-interval key that holds a different model's interval is
       moved to results.alternative_estimates under its original key, with the
       model it actually belongs to (exact value match) and its method; the
       canonical key then holds the canonical model's own interval.
    4. results.best_metric_value must equal all_models[best_model][metric].
    5. results.calibration.model is the recorded model, else the calibration
       figure's metadata model, else null with model_source="unrecorded" so
       the Writer cannot attribute the numbers to a model.
    """
    results = results if isinstance(results, dict) else {}
    if not results:
        return {}
    summary = canonical_summary(results)
    best = summary["best_model"]
    single = summary["best_single_model"]
    metric = summary["primary_metric"]
    if best:
        results["best_model"] = best
    if single:
        results["best_single_model"] = single
    alternatives = results.get("alternative_estimates")
    if not isinstance(alternatives, dict):
        alternatives = {}
    for interval in summary["intervals"].values():
        key = interval["key"].split(".", 1)[-1]
        canonical = interval.get("canonical")
        if canonical is None:
            continue
        if interval.get("conflict"):
            alternatives[key] = {
                "value": interval.get("stored"),
                "model": interval.get("stored_model"),
                "method": interval.get("method"),
                "reason": (
                    f"artifact held another model's interval; canonical key now holds "
                    f"{interval.get('model')}'s"
                ),
            }
            results[key] = canonical
        elif interval.get("stored") is None:
            results[key] = canonical
    if alternatives:
        results["alternative_estimates"] = alternatives
    canonical_value = _f(_model_metrics(results).get(best, {}).get(metric)) if best else None
    if canonical_value is not None:
        stored_value = _f(results.get("best_metric_value"))
        if stored_value is not None and stored_value != canonical_value:
            alt = results.setdefault("alternative_estimates", {})
            alt["best_metric_value"] = {
                "value": stored_value,
                "model": _interval_owner_of_value(results, stored_value, metric),
                "metric": metric,
                "reason": "artifact value did not belong to the canonical best model",
            }
            results["best_metric_value"] = canonical_value
        elif stored_value is None:
            results["best_metric_value"] = canonical_value
    if isinstance(results.get("calibration"), dict):
        calibration = results["calibration"]
        calibration.setdefault("model", summary["calibration"]["model"])
        calibration["model_source"] = summary["calibration"]["source"]
    if summary.get("models") or best or (
        "measurement_results" not in results and "estimates" not in results
    ):
        results.setdefault("primary_metric", summary.get("primary_metric_label") or metric)
    results["canonical_keys"] = _canonical_key_map(results, summary)
    return canonical_summary(results)


def sync_canonical_after_adoption(
    results: Optional[dict[str, Any]],
) -> dict[str, Any]:
    """Re-derive the canonical keys from all_models after engine adoption.

    Round six (2026-11-08): enrich_artifacts derives the canonical interval
    keys, best_metric_value and canonical_keys from the Analyst's recorded
    all_models before the adoption seam runs; the calculator then replaces a
    model's AUC and bootstrap intervals with its own, so the stored keys went
    stale while all_models, the metric table and the figure carried the
    calculator's numbers. canonical_summary reported that as
    CANONICAL_INTERVAL_CONFLICTs and the Writer contract turned them into
    critical findings (and an ALTERNATIVE line).

    This step writes the four canonical interval keys, best_model,
    best_single_model, best_metric_value and canonical_keys from
    canonical_summary's canonical values, always from all_models and
    idempotently. A value it replaces is kept for audit under the same key plus
    the *_analyst suffix (src.results_view.is_superseded_key and src.numbers
    never cite those); it is never written to alternative_estimates, whose
    entries the Writer is shown as another model's number. Missing canonical
    values are left alone, so a results object without a computable model is
    unchanged.
    """
    results = results if isinstance(results, dict) else {}
    if not results:
        return {}
    summary = canonical_summary(results)
    best = summary.get("best_model")
    single = summary.get("best_single_model")
    if isinstance(best, str) and best:
        results["best_model"] = best
    if isinstance(single, str) and single:
        results["best_single_model"] = single
    for key, entry in summary.get("intervals", {}).items():
        canonical = entry.get("canonical")
        if canonical is None:
            continue
        stored = results.get(key)
        held = None
        if isinstance(stored, (list, tuple)) and len(stored) == 2:
            held = [_f(stored[0]), _f(stored[1])]
        if held == canonical:
            continue
        if stored is not None:
            results[key + "_analyst"] = stored
        results[key] = canonical
    models = _model_metrics(results)
    metric = summary.get("primary_metric")
    if isinstance(best, str) and best in models and isinstance(metric, str):
        value = models[best].get(metric)
        if not isinstance(value, bool) and isinstance(value, (int, float)):
            stored_metric = results.get("best_metric_value")
            if _f(stored_metric) != _f(value):
                if stored_metric is not None:
                    results["best_metric_value_analyst"] = stored_metric
                results["best_metric_value"] = value
    fresh = canonical_summary(results)
    mapping = _canonical_key_map(results, fresh)
    if results.get("canonical_keys") != mapping:
        results["canonical_keys"] = mapping
    return results


def _interval_owner_of_value(
    results: dict[str, Any], value: float, metric: str
) -> Optional[str]:
    for name, row in _model_metrics(results).items():
        if _f(row.get(metric)) == value:
            return name
    return None


def _canonical_key_map(
    results: dict[str, Any], summary: dict[str, Any]
) -> dict[str, dict[str, Any]]:
    """The documented mapping the Writer contract renders (section 2.3)."""
    mapping: dict[str, dict[str, Any]] = {}
    best = summary.get("best_model")
    single = summary.get("best_single_model")
    metric = summary.get("primary_metric")
    if best:
        mapping["results.best_model"] = {
            "kind": "model",
            "value": best,
            "meaning": f"best model by {metric}",
            "canonical": True,
        }
    if single:
        mapping["results.best_single_model"] = {
            "kind": "model",
            "value": single,
            "meaning": f"best non-ensemble model by {metric}",
            "canonical": True,
        }
    for key, interval in summary.get("intervals", {}).items():
        if interval.get("canonical") is None:
            continue
        mapping["results." + key] = {
            "kind": "interval",
            "value": interval["canonical"],
            "model": interval.get("model"),
            "method": interval.get("method"),
            "canonical": True,
            "meaning": (
                f"{interval.get('method')} bootstrap AUC interval for "
                f"{interval.get('model')}"
            ),
        }
    for key in sorted((results.get("alternative_estimates") or {})):
        mapping["results.alternative_estimates." + key] = {
            "kind": "alternative",
            "value": results["alternative_estimates"][key],
            "canonical": False,
            "meaning": "labelled alternative; not the canonical quantity",
        }
    calibration = summary.get("calibration") or {}
    if isinstance(results.get("calibration"), dict):
        mapping["results.calibration"] = {
            "kind": "block",
            "model": calibration.get("model"),
            "model_source": calibration.get("source"),
            "canonical": True,
            "meaning": (
                "probability-scale metrics for "
                + (calibration.get("model") or "an unrecorded model")
            ),
        }
    return mapping


# ---------------------------------------------------------------------------
# Subgroup spread and cells that could not be scored (F17)
# ---------------------------------------------------------------------------


def _subgroup_metric(row: dict[str, Any], primary_metric: str) -> Optional[float]:
    for key in (primary_metric, "auc", "value"):
        value = _f(row.get(key))
        if value is not None:
            return value
    return None


def _test_frame(output_dir: str) -> tuple[Optional[pd.DataFrame], Optional[pd.Series]]:
    protected = None
    y = _read_first_column(os.path.join(output_dir, "test_y.csv"))
    path = os.path.join(output_dir, "test_protected.csv")
    try:
        protected = pd.read_csv(path)
    except Exception:  # noqa: BLE001 - a missing artifact is a fact
        protected = None
    return protected, y


def compute_subgroup_spread(
    results: Optional[dict[str, Any]],
    output_dir: str,
    data_report: Optional[dict[str, Any]] = None,
    *,
    min_cell_n: int = DEFAULT_MIN_CELL_N,
) -> dict[str, Any]:
    """The spread the Writer reached for, and the cells that could not be scored.

    F17: the paper said "a spread of .92 to .71 in point terms" and left the
    .21 without a key, and it described a cell that could not be scored by a
    number that belonged to another cell ("a further 70-scale cell"). Both are
    computed here: the range of the primary metric across levels of each
    subgroup, and per unscored cell its variable, level, label, n and
    positive count with the reason.
    """
    results = results if isinstance(results, dict) else {}
    data_report = data_report if isinstance(data_report, dict) else {}
    subgroups = results.get("subgroup_performance")
    if not isinstance(subgroups, dict) or not subgroups:
        return {}
    primary = _primary_metric(results)
    labels = _variable_labels(output_dir, data_report)
    protected, y = _test_frame(output_dir)
    outcome = None
    if isinstance(y, pd.Series):
        outcome = pd.to_numeric(y, errors="coerce")
    spread: dict[str, Any] = {}
    unscored: list[dict[str, Any]] = []
    for variable in sorted(subgroups):
        levels = subgroups[variable]
        if not isinstance(levels, dict):
            continue
        rows: list[dict[str, Any]] = []
        for level in sorted(levels, key=str):
            data = levels[level]
            if not isinstance(data, dict):
                continue
            value = _subgroup_metric(data, primary)
            if value is None:
                continue
            n = _f(data.get("n"))
            rows.append(
                {
                    "level": str(level),
                    "n": int(n) if n is not None else None,
                    "value": value,
                }
            )
        if not rows:
            continue
        maximum = max(rows, key=lambda item: item["value"])
        minimum = min(rows, key=lambda item: item["value"])
        interpretable = [
            row for row in rows if row["n"] is not None and row["n"] >= min_cell_n
        ]
        interpretable_range = None
        if len(interpretable) >= 2:
            interpretable_values = [row["value"] for row in interpretable]
            interpretable_range = max(interpretable_values) - min(interpretable_values)
        spread[variable] = {
            "label": labels.get(variable, variable),
            "metric": primary,
            "n_levels": len(rows),
            "min_auc": minimum["value"],
            "min_level": minimum["level"],
            "max_auc": maximum["value"],
            "max_level": maximum["level"],
            "delta_auc": maximum["value"] - minimum["value"],
            "min_cell_n": int(min_cell_n),
            "delta_auc_excluding_under_min_n": interpretable_range,
            "excluded_levels": [
                {"level": row["level"], "n": row["n"]}
                for row in rows
                if row["n"] is None or row["n"] < min_cell_n
            ],
        }
        # Cells present in the test split but absent from the reported table:
        # the Writer may say they could not be scored only if it can name the
        # cell's label, n and the reason.
        if protected is not None and variable in protected.columns and outcome is not None:
            frame = pd.DataFrame(
                {"level": protected[variable], "y": outcome.reindex(protected.index)}
            ).dropna(subset=["level"])
            grouped = frame.groupby("level")["y"].agg(["size", "sum"])
            reported = {str(level) for level in levels}
            for level, row in grouped.iterrows():
                level_name = str(level)
                if level_name in reported:
                    continue
                n = int(row["size"])
                n_positive = int(row["sum"])
                if n_positive <= 0 or n_positive >= n:
                    reason = (
                        "only one outcome class present in the test partition, "
                        "so the discrimination metric is not defined"
                    )
                else:
                    reason = "the analysis did not report a metric for this cell"
                entry = {
                    "variable": variable,
                    "variable_label": labels.get(variable, variable),
                    "level": level_name,
                    "n": n,
                    "n_positive": n_positive,
                    "reason": reason,
                }
                unscored.append(entry)
        under = [
            row["level"] for row in rows if row["n"] is not None and row["n"] < min_cell_n
        ]
        spread[variable]["unscored_levels"] = [
            entry for entry in unscored if entry["variable"] == variable
        ]
        spread[variable]["under_min_n_levels"] = under
    # A warning-only run still tells the Writer which cell and why; n stays
    # null rather than being borrowed from another cell.
    if not unscored:
        for entry in _unscored_from_warnings(results):
            entry["variable_label"] = labels.get(entry["variable"], entry["variable"])
            unscored.append(entry)
            bucket = spread.get(entry["variable"])
            if isinstance(bucket, dict):
                bucket.setdefault("unscored_levels", []).append(entry)
    return {
        "primary_metric": primary,
        "min_cell_n": int(min_cell_n),
        "variables": spread,
        "unscored_cells": unscored,
    }


def _variable_labels(output_dir: str, data_report: dict[str, Any]) -> dict[str, str]:
    """Registry display labels, via src.tables (single label source)."""
    try:
        from src.tables import variable_label_map

        return variable_label_map(output_dir, data_report)
    except Exception:  # noqa: BLE001 - labels are presentation, never fatal
        return {}


_SUBGROUP_WARNING = re.compile(
    r"Subgroup\s+(?P<variable>[A-Za-z0-9_]+)\s*=\s*(?P<level>.+?):\s*"
    r"metric computation failed\s*[\u2014-]\s*(?P<reason>[^.]*)",
)


def _unscored_from_warnings(results: dict[str, Any]) -> list[dict[str, Any]]:
    """Cells the Analyst could not score, recovered from its own warnings.

    The released run's results.json carried the fact in warnings
    ("Subgroup X1RACE=Native Hawaiian/Pacific Islander, non-Hispanic: metric
    computation failed -- Only one class present in y_true"), but the Writer
    had no structured key to cite, so the paper said "a further 70-scale
    cell" -- the size of a different cell (F17).
    """
    found: list[dict[str, Any]] = []
    warnings = results.get("warnings")
    if not isinstance(warnings, list):
        return found
    for message in warnings:
        if not isinstance(message, str):
            continue
        match = _SUBGROUP_WARNING.search(message)
        if not match:
            continue
        found.append(
            {
                "variable": match.group("variable"),
                "level": match.group("level").strip(),
                "reason": match.group("reason").strip(),
                "n": None,
                "n_positive": None,
            }
        )
    return found


def icc_n_check(
    results: Optional[dict[str, Any]],
    data_report: Optional[dict[str, Any]] = None,
    *,
    n_students: Optional[int] = None,
) -> dict[str, Any]:
    """Does the reported ICC average cluster size survive arithmetic? (F14)

    The released paper printed 186 reconstructed clusters with an average of
    15.60 students; 3,576 test students / 186 clusters = 19.2. The check needs
    the cluster count and the student count; the student count comes from the
    cluster artifact when the caller has it, else data_report.n_test (the ICC
    was reported on the test split).
    """
    results = results if isinstance(results, dict) else {}
    data_report = data_report if isinstance(data_report, dict) else {}
    icc = results.get("icc")
    if not isinstance(icc, dict):
        return {"status": "absent", "consistent": None}
    n_clusters = _f(icc.get("n_clusters"))
    if n_clusters is None or n_clusters <= 0:
        return {"status": "no_clusters", "consistent": None}
    if n_students is None:
        reported_students = _f(icc.get("n_students"))
        if reported_students is not None:
            n_students = int(reported_students)
        else:
            fallback = _f(data_report.get("n_test"))
            n_students = int(fallback) if fallback is not None else None
    computed_avg = (n_students / n_clusters) if n_students else None
    reported_avg = _f(icc.get("avg_cluster_size"))
    consistent = None
    delta = None
    if computed_avg is not None and reported_avg is not None:
        delta = reported_avg - computed_avg
        consistent = abs(delta) <= 0.05
    return {
        "status": "computed" if computed_avg is not None else "no_student_count",
        "n_clusters": int(n_clusters),
        "n_students": int(n_students) if n_students else None,
        "reported_avg_cluster_size": reported_avg,
        "computed_avg_cluster_size": computed_avg,
        "delta": delta,
        "consistent": consistent,
        "finding": (
            None
            if consistent is not False
            else {
                "code": "CANONICAL_ICC_CLUSTER_SIZE_CONFLICT",
                "message": (
                    f"ICC reported an average of {reported_avg:.2f} students over "
                    f"{int(n_clusters)} clusters, but {int(n_students or 0)} students / "
                    f"{int(n_clusters)} clusters = {computed_avg:.2f}"
                ),
                "reported_avg_cluster_size": reported_avg,
                "computed_avg_cluster_size": computed_avg,
            }
        ),
    }


def icc_discrepancy_findings(
    results: Optional[dict[str, Any]], data_report: Optional[dict[str, Any]] = None
) -> list[dict[str, Any]]:
    """The list-only form of icc_n_check() for a findings consumer."""
    check = icc_n_check(results, data_report)
    finding = check.get("finding")
    return [finding] if isinstance(finding, dict) else []


def _min_cell_n(output_dir: str) -> int:
    spec = _read_json(os.path.join(output_dir, "research_spec.json")) or {}
    for key in ("min_cell_size", "min_subgroup_n", "minimum_cell_size"):
        value = _f(spec.get(key)) if isinstance(spec, dict) else None
        if value is not None and value > 0:
            return int(value)
    return DEFAULT_MIN_CELL_N


# ---------------------------------------------------------------------------
# Enrichment
# ---------------------------------------------------------------------------


def _canonicalise_icc(
    icc_block: dict[str, Any],
    sizes: dict[str, Any],
    outcome: Optional[pd.Series],
    clusters: Optional[pd.Series],
    *,
    cluster_mode: Optional[str] = None,
    cluster_id: Optional[str] = None,
) -> None:
    """The ICC's n and average cluster size, recomputed from the clusters (F14).

    The released paper printed 186 clusters and an average of 15.60 students;
    3,576 / 186 = 19.2. The reported average is kept as a labelled
    alternative, never as the canonical value.
    """
    n_clusters = sizes.get("n_clusters")
    n_students = sizes.get("n_students")
    if not n_clusters or not n_students:
        return
    computed_avg = float(n_students) / float(n_clusters)
    icc_block.setdefault("n_students", int(n_students))
    reported_avg = _f(icc_block.get("avg_cluster_size"))
    if reported_avg is None:
        icc_block["avg_cluster_size"] = computed_avg
    elif abs(reported_avg - computed_avg) > 0.05:
        icc_block["avg_cluster_size_reported"] = reported_avg
        icc_block["avg_cluster_size"] = computed_avg
        alternatives = icc_block.setdefault("alternative_estimates", {})
        if isinstance(alternatives, dict):
            alternatives["avg_cluster_size_reported"] = {
                "value": reported_avg,
                "method": "as reported by the analysis",
                "reason": (
                    f"does not equal n_students / n_clusters = {n_students}/"
                    f"{n_clusters} = {computed_avg:.4f}"
                ),
            }
    reported_clusters = _f(icc_block.get("n_clusters"))
    if reported_clusters is not None and int(reported_clusters) != int(n_clusters):
        icc_block.setdefault("n_clusters_reported", int(reported_clusters))
        icc_block["n_clusters"] = int(n_clusters)
    icc_block["avg_cluster_size_basis"] = (
        f"{int(n_students)} students / {int(n_clusters)} clusters"
    )
    declared = cluster_mode == "declared"
    declared_source = (
        f"declared cluster column ({cluster_id})"
        if cluster_id
        else "declared cluster column"
    )
    if outcome is not None and clusters is not None:
        if declared:
            computed = anova_icc(
                outcome, clusters, validated=True, cluster_source=declared_source
            )
        else:
            computed = anova_icc(outcome, clusters)
        if computed.get("status") == "computed":
            if _f(icc_block.get("icc")) is None:
                icc_block.update(
                    {key: value for key, value in computed.items() if key != "status"}
                )
                icc_block["status"] = "computed"
            icc_block.setdefault("method", computed.get("method"))
    if declared:
        icc_block["validated"] = True
        icc_block["cluster_source"] = declared_source
    else:
        icc_block["validated"] = False
        icc_block.setdefault(
            "cluster_source", "reconstructed pseudo-school clusters (public-use file)"
        )


def ensure_design_constants(results: Any) -> Any:
    """The design constants the abstract must cite rather than type.

    A "95% CI" is not a result, but it is still a numeral in the abstract; a
    key makes it checkable and keeps the abstract-numeral target at zero. The
    Writer is told to write the level as \\val{results.meta.confidence_level}.
    Phase 1j batch 41: enrich_artifacts ran once, on the first analysis,
    and a later adoption (a revision cycle's, or a display retry's: the four
    psychometric runs that lost the key with no revision cycle each show the
    retry, the batch's review) replaced the record without it (10 of 72
    recorded runs' numbers.tex define the key; 18 abstract sentences were
    deleted for a typed numeral, 12 of them for the "95" of "95% CI"). Every
    adoption now enriches; this is also called after the canonical steps, as
    a guard only (no recorded run shows a canonical step dropping the key).
    Idempotent.
    """
    if not isinstance(results, dict):
        return results
    meta = results.setdefault("meta", {})
    if isinstance(meta, dict):
        meta.setdefault("confidence_level", 95)
        meta.setdefault("alpha", 0.05)
    return results


def enrich_artifacts(
    output_dir: str,
    results: Optional[dict[str, Any]],
    data_report: Optional[dict[str, Any]],
    *,
    cluster_mode: Optional[str] = None,
    cluster_id: Optional[str] = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Add the computed-and-caveated keys to results/data_report.

    Mutates both mappings (callers persist them). Returns them for chaining.
    """
    results = results if isinstance(results, dict) else {}
    data_report = data_report if isinstance(data_report, dict) else {}

    ensure_design_constants(results)

    test_y = _read_first_column(os.path.join(output_dir, "test_y.csv"))
    train_y = _read_first_column(os.path.join(output_dir, "train_y.csv"))
    if cluster_mode == "none":
        clusters = None
    else:
        clusters = _read_first_column(os.path.join(output_dir, "test_school_ids.csv"))
        if clusters is None:
            clusters = _read_first_column(os.path.join(output_dir, "train_school_ids.csv"))
        if clusters is None:
            clusters = _read_first_column(os.path.join(output_dir, "school_ids.csv"))

    outcome = test_y if test_y is not None else train_y

    if outcome is not None:
        balance = _class_balance(outcome)
        full_balance = (
            _class_balance(pd.Series(list(train_y) + list(test_y)))
            if (train_y is not None and test_y is not None)
            else None
        )
        train_balance = _class_balance(train_y) if train_y is not None else None
        test_balance = _class_balance(test_y) if test_y is not None else None
        split_candidates = [
            b for b in (full_balance, train_balance, test_balance) if isinstance(b, dict) and b
        ]
        if balance:
            existing = data_report.get("class_balance")
            if not isinstance(existing, dict) or not all(
                isinstance(existing.get(k), (int, float)) and not isinstance(existing.get(k), bool)
                for k in ("class_0", "class_1")
            ):
                data_report["class_balance"] = balance
            else:
                ex_c1 = float(existing["class_1"])
                if split_candidates and all(
                    abs(ex_c1 - float(cand["class_1"])) > 0.05 for cand in split_candidates
                ):
                    # DataEngineer recorded a non-outcome ratio (e.g. treatment share .1737
                    # instead of outcome rate .7618): archive under _analyst so numbers.tex
                    # skips it, and replace with the verified outcome balance.
                    data_report.setdefault("class_balance_analyst", dict(existing))
                    data_report["class_balance"] = dict(full_balance or balance)
                else:
                    matched_split = next(
                        (
                            cand
                            for cand in split_candidates
                            if abs(ex_c1 - float(cand["class_1"])) <= 1e-4
                        ),
                        None,
                    )
                    if matched_split is not None:
                        ex_n0 = existing.get("n_0")
                        ex_n1 = existing.get("n_1")
                        has_valid_counts = (
                            isinstance(ex_n0, (int, float))
                            and not isinstance(ex_n0, bool)
                            and isinstance(ex_n1, (int, float))
                            and not isinstance(ex_n1, bool)
                            and (float(ex_n0) + float(ex_n1)) > 0
                            and abs(ex_c1 - float(ex_n1) / (float(ex_n0) + float(ex_n1))) <= 1e-9
                        )
                        if not has_valid_counts:
                            existing["class_0"] = matched_split["class_0"]
                            existing["class_1"] = matched_split["class_1"]
                            existing["n_0"] = matched_split["n_0"]
                            existing["n_1"] = matched_split["n_1"]

    if test_y is not None:
        data_report.setdefault("n_test", int(len(test_y)))
    if train_y is not None:
        data_report.setdefault("n_train", int(len(train_y)))
    if test_y is not None and train_y is not None:
        data_report.setdefault("analytic_n", int(len(test_y) + len(train_y)))

    if cluster_mode == "none":
        results["icc"] = {
            "status": "not_computable",
            "reason": "dataset declares no cluster column",
        }
    else:
        sizes = _cluster_sizes(clusters) if clusters is not None else {}
        if sizes:
            icc_block = results.get("icc")
            if not isinstance(icc_block, dict):
                icc_block = {}
            # An ICC on reconstructed clusters is unvalidated whatever code
            # produced it; a declared cluster column is marked validated=True.
            # The n and average cluster size are recomputed from the cluster
            # artifact, because the released paper's did not add up.
            _canonicalise_icc(
                icc_block,
                sizes,
                outcome,
                clusters,
                cluster_mode=cluster_mode,
                cluster_id=cluster_id,
            )
            results["icc"] = icc_block
            if cluster_mode != "declared":
                reconstruction = data_report.get("school_reconstruction")
                if isinstance(reconstruction, dict):
                    reconstruction.setdefault("n_clusters", sizes["n_clusters"])
                    reconstruction.setdefault(
                        "n_students_per_cluster",
                        {
                            "mean": sizes["avg_cluster_size"],
                            "median": sizes["median_cluster_size"],
                            "min": sizes["min_cluster_size"],
                            "max": sizes["max_cluster_size"],
                        },
                    )
                    reconstruction["validated_against_ground_truth"] = False

    # One estimand, one key: the Writer must never meet two values for the
    # best model's interval (F13).
    derive_canonical_estimates(results)

    # The spread and the cells the paper described without a number (F17).
    spread = compute_subgroup_spread(
        results,
        output_dir,
        data_report,
        min_cell_n=_min_cell_n(output_dir),
    )
    if spread:
        results["subgroup_spread"] = spread["variables"]
        results["subgroup_unscored_cells"] = spread["unscored_cells"]
        results["min_cell_n"] = spread["min_cell_n"]

    return results, data_report


def persist(output_dir: str, results: dict[str, Any], data_report: dict[str, Any]) -> None:
    """Write the enriched artifacts back where the Writer reads them."""
    for name, payload in (("results.json", results), ("data_report.json", data_report)):
        path = os.path.join(output_dir, name)
        if not os.path.exists(path):
            continue
        try:
            with open(path, "w", encoding="utf-8") as fh:
                json.dump(payload, fh, indent=2, default=str)
        except OSError:
            pass
