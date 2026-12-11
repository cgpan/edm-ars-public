"""Phase 1j round four Part 6: one calculator for per-model test predictions.

The Analyst contract records the true label and every model's score on the same
held-out test split, row by row:

    results["test_predictions"] = {
        "y_true": [...], "models": {"<model>": [...], ...}, "partition": "test"
    }

This module is the ONE place that turns those arrays into every model's AUC,
its 95% CI and its ROC/PR curve; the metric table and the ROC figure both read
its output.

Tie handling is the existing fallback's: one ROC point per distinct score, so a
tied pair counts once and the trapezoid AUC equals the rank AUC. The CI method
is fixed for every model: the 2.5th/97.5th percentile of 200 paired bootstrap
resamples of the test rows (numpy RandomState(42)), the same method and the same
resamples for every model.

When the per-model record is absent, per_model_curves() returns None and the
consumers keep their previous behaviour: the metric table prints the analysis's
recorded all_models.<m>.auc and its CI, and the ROC figure keeps its old
precedence (the Analyst's roc_curves, then the round-1 single-model
test_predictions record). The table and figure notes then say the numbers are
the analysis's own.
"""
from __future__ import annotations

from typing import Any, Iterable, Mapping, Optional

import numpy as np

#: The CI method's settings: one bootstrap for every model.
BOOTSTRAP_RESAMPLES = 200
BOOTSTRAP_SEED = 42
BOOTSTRAP_MIN_RESAMPLES = 50


def _as_float_array(values: Any) -> Optional[np.ndarray]:
    try:
        array = np.asarray(list(values or ()), dtype=float)
    except (TypeError, ValueError):
        return None
    if array.size == 0 or not np.all(np.isfinite(array)):
        return None
    return array


def per_model_predictions(results: Mapping[str, Any]) -> Optional[dict[str, Any]]:
    """{y_true, models, partition} from the per-model results.test_predictions.

    Only the round-four per-model shape is read here (one shared y_true and one
    score array per model, on the same rows). The round-1 single-model shape
    ({y_true, y_prob, model, partition}) is NOT treated as per-model: the figure
    keeps its old fallback for it and the table keeps the analysis's numbers.
    The labels must be binary; a malformed score array is dropped, and no usable
    array means None.
    """
    payload = results.get("test_predictions") if isinstance(results, Mapping) else None
    if not isinstance(payload, Mapping) or not payload:
        return None
    recorded = payload.get("models")
    if not isinstance(recorded, Mapping) or not recorded:
        return None
    y_true = _as_float_array(payload.get("y_true"))
    if y_true is None or y_true.size < 2:
        return None
    if not set(np.unique(y_true).tolist()) <= {0.0, 1.0}:
        return None
    if y_true.min() == y_true.max():
        return None
    models: dict[str, np.ndarray] = {}
    for name, values in recorded.items():
        scores = _as_float_array(values)
        if scores is None or scores.size != y_true.size:
            continue
        models[str(name)] = scores
    if not models:
        return None
    return {
        "y_true": y_true,
        "models": models,
        "partition": str(payload.get("partition") or "test"),
    }


def _curve(y_true: np.ndarray, scores: np.ndarray) -> dict[str, Any]:
    """Tie-aware ROC/PR points and areas for one score array."""
    order = np.argsort(-scores, kind="mergesort")
    labels = y_true[order]
    ordered_scores = scores[order]
    positives = float(labels.sum())
    negatives = float(labels.size - positives)
    if positives <= 0 or negatives <= 0:
        raise ValueError("the recorded predictions hold only one outcome class")
    # One point per distinct score: tied students enter at one threshold, so a
    # tie counts one half and the trapezoid equals the rank AUC.
    distinct = np.r_[np.diff(ordered_scores) != 0, True]
    true_positive = np.cumsum(labels)[distinct]
    false_positive = np.cumsum(1.0 - labels)[distinct]
    tpr = np.concatenate(([0.0], true_positive / positives))
    fpr = np.concatenate(([0.0], false_positive / negatives))
    trapezoid = getattr(np, "trapezoid", None) or getattr(np, "trapz")
    auc = float(trapezoid(tpr, fpr))
    recall = np.concatenate(([0.0], true_positive / positives))
    denominator = true_positive + false_positive
    precision = np.concatenate(
        ([1.0], np.divide(true_positive, denominator, out=np.ones_like(true_positive), where=denominator > 0))
    )
    pr_auc = float(np.sum(np.diff(recall) * precision[1:]))
    return {"fpr": fpr, "tpr": tpr, "recall": recall, "precision": precision,
            "auc": auc, "pr_auc": pr_auc}


def _paired_bootstrap_auc_ci(
    y_true: np.ndarray,
    scores: np.ndarray,
    *,
    n_boot: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> tuple[Optional[float], Optional[float]]:
    rng = np.random.RandomState(seed)
    aucs: list[float] = []
    for _ in range(int(n_boot)):
        index = rng.randint(0, y_true.size, y_true.size)
        sampled = y_true[index]
        if sampled.min() == sampled.max():
            continue
        try:
            aucs.append(float(_curve(sampled, scores[index])["auc"]))
        except ValueError:
            continue
    if len(aucs) < BOOTSTRAP_MIN_RESAMPLES:
        return None, None
    low, high = np.percentile(np.asarray(aucs), [2.5, 97.5])
    return float(low), float(high)


def per_model_curves(
    results: Mapping[str, Any],
    *,
    n_boot: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> Optional[dict[str, dict[str, Any]]]:
    """{model: {name, auc, auc_ci_lower, auc_ci_upper, fpr, tpr, precision, recall, pr_auc}}.

    Every model's AUC, 95% CI and ROC/PR curve from the recorded per-model test
    predictions, by one function: the tie-aware rank AUC, the paired bootstrap
    percentile interval with the same resamples for all models, and the curve
    points. None when the per-model record is absent or unusable.
    """
    predictions = per_model_predictions(results)
    if predictions is None:
        return None
    y_true = predictions["y_true"]
    curves: dict[str, dict[str, Any]] = {}
    for name, scores in predictions["models"].items():
        try:
            stats = _curve(y_true, scores)
        except ValueError:
            continue
        low, high = _paired_bootstrap_auc_ci(y_true, scores, n_boot=n_boot, seed=seed)
        curves[name] = {
            "name": name,
            "auc": stats["auc"],
            "auc_ci_lower": low,
            "auc_ci_upper": high,
            "fpr": [float(value) for value in stats["fpr"]],
            "tpr": [float(value) for value in stats["tpr"]],
            "precision": [float(value) for value in stats["precision"]],
            "recall": [float(value) for value in stats["recall"]],
            "pr_auc": stats["pr_auc"],
        }
    return curves or None


def auc_ci_provenance(per_model: bool, fallback_models: Iterable[str] = ()) -> str:
    """The note consumers record, so a reader knows whose numbers they are.

    Round five (2026-11-08): a model whose recorded scores are unusable falls
    back to its own recorded AUC even when the other models' numbers are
    computed; the note names those models instead of claiming every number was
    computed.
    """
    if per_model:
        note = (
            "AUC and its 95% CI: computed from the recorded per-model test "
            "predictions (tie-aware rank AUC; paired bootstrap over "
            + str(BOOTSTRAP_RESAMPLES) + " resamples, seed " + str(BOOTSTRAP_SEED)
            + ", one method for every model)."
        )
        uncovered = sorted({str(name) for name in fallback_models if str(name)})
        if uncovered:
            note += (
                " No usable test predictions were recorded for "
                + ", ".join(uncovered)
                + "; their AUC and CI are the analysis's own recorded values."
            )
        return note
    return (
        "AUC and its 95% CI: the analysis's own recorded values (no per-model "
        "test predictions were recorded)."
    )
