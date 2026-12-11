"""Decision fields are computed from results, never written by a model.

Phase 1 shipped a paper whose LLM-written results.json.headline said scalar
invariance FAILED while the computed P6 block said it held at scalar
(delta-CFI -0.0048, delta-RMSEA -0.0098 against Chen's -0.010 / 0.015). The
Critic and the Writer both read the headline; nobody recomputed it.

The rule is simple and this module is where it lives: a field a reader will
treat as a decision is derived from the numeric results by code, using the
pre-specified rule, and the model's version of that field is overwritten and
recorded. Prose may describe a decision; it may not make one.

Computed here:
  * invariance_highest_level      from measurement_results.P*_invariance
  * group_mean_comparison_permitted  the same level, gated on scalar/strict
  * dif_flagged_items             the per-item flag the wrapper computed
  * primary_estimate_present      whether the primary estimand has a value
  * best_model                    argmax of the primary metric, ties by name

The LLM's own text for these fields is kept in decision_overwrites.json so the
difference is auditable rather than silent.
"""
from __future__ import annotations

import json
import math
import os
from typing import Any, Optional

#: Chen (2007) cut-offs, as the wrappers implement them: invariance holds at a
#: step iff dCFI >= -0.010 and dRMSEA <= 0.015.
CHEN_DCFI = -0.010
CHEN_DRMSEA = 0.015

#: The configural step holds iff its model converged and its CFI is at least
#: this (r_helpers/invariance_ladder.R, rule$configural_cfi_min).
CONFIGURAL_CFI_MIN = 0.90

#: The ladder's levels, lowest first. "none" is a result: the configural model
#: was fitted and evaluated and did not hold (the wrapper's own label for it).
_LEVEL_ORDER = ("none", "configural", "metric", "scalar", "strict")

#: Levels that license a comparison of latent means.
MEAN_COMPARISON_LEVELS = {"scalar", "strict"}

#: Metrics used to pick "best model", in preference order.
_PRIMARY_METRICS = ("auc", "roc_auc", "r2", "rmse", "mae", "accuracy", "f1")
_LOWER_IS_BETTER = {"rmse", "mae", "log_loss"}

#: Where an invariance block lives, per task type.
_INVARIANCE_KEYS = ("P6_invariance",)


def _invariance_blocks(results: dict[str, Any]) -> dict[str, dict[str, Any]]:
    measurement = results.get("measurement_results") or {}
    blocks: dict[str, dict[str, Any]] = {}
    for key in _INVARIANCE_KEYS:
        value = measurement.get(key)
        if isinstance(value, dict):
            for group, block in value.items():
                if isinstance(block, dict):
                    blocks[str(group)] = block
    return blocks


def _steps_by_name(steps: Any) -> dict[str, dict[str, Any]]:
    """The ladder's steps by name, from either recorded shape.

    invariance_ladder.R returns a named list (a dict); since 1i
    analysis_helpers.psy_invariance normalises it to a LIST of step dicts that
    carry their "step" name. Both shapes are in the records, and reading only
    the dict made every list-shaped ladder raise ("'list' object has no
    attribute 'get'"): the decisions were never recomputed for those runs.
    """
    if isinstance(steps, dict):
        return {str(name): info for name, info in steps.items() if isinstance(info, dict)}
    if isinstance(steps, list):
        return {
            str(info["step"]): info
            for info in steps
            if isinstance(info, dict) and info.get("step")
        }
    return {}


def _finite(value: Any) -> float | None:
    """value as a float when it is a finite number, else None."""
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def _failed(info: dict[str, Any]) -> bool:
    return info.get("status") == "error" or bool(info.get("error"))


def _level_from_steps(steps: dict[str, dict[str, Any]]) -> str | None:
    """The highest level the recorded steps support (the wrapper's rule).

    None when no level was established: the configural model is missing,
    errored, did not converge or has no CFI. "none" when it was evaluated and
    did not hold. Each later step holds iff its model converged and Chen's
    delta-CFI and delta-RMSEA rules hold; the ladder stops at the first step
    that does not.
    """
    configural = steps.get("configural")
    if not isinstance(configural, dict) or _failed(configural):
        return None
    cfi = _finite((configural.get("fit") or {}).get("cfi"))
    if not configural.get("converged", True) or cfi is None:
        return None
    if cfi < CONFIGURAL_CFI_MIN:
        return "none"
    level = "configural"
    for step in ("metric", "scalar", "strict"):
        info = steps.get(step) or {}
        dcfi = _finite(info.get("delta_cfi"))
        drmsea = _finite(info.get("delta_rmsea"))
        if (
            not _failed(info)
            and dcfi is not None
            and drmsea is not None
            and dcfi >= CHEN_DCFI
            and drmsea <= CHEN_DRMSEA
            and info.get("converged", True)
        ):
            level = step
        else:
            break
    return level


def highest_invariance_level(results: dict[str, Any]) -> Optional[str]:
    """The lowest level every group's invariance block reached, or None.

    "Every" matters: a scale that holds at scalar for one grouping and at
    metric for another does not license a scalar claim for the paper. A group
    whose ladder established no level (an errored or unevaluable ladder)
    leaves the scale without one: None, never a default "configural".
    """
    blocks = _invariance_blocks(results)
    if not blocks:
        return None
    reached: list[str] = []
    for block in blocks.values():
        # The steps are the evidence; the wrapper's label is a summary of it.
        # Recompute whenever the steps are present, because a stale label is
        # exactly the class of contradiction this module exists to remove.
        steps = _steps_by_name(block.get("steps"))
        if steps:
            level = _level_from_steps(steps)
        else:
            label = block.get("highest_level_held")
            level = label if isinstance(label, str) and label in _LEVEL_ORDER and not _failed(block) else None
        if level is None:
            return None
        reached.append(level)
    if not reached:
        return None
    return min(reached, key=_LEVEL_ORDER.index)


def dif_flagged_items(results: dict[str, Any]) -> list[str]:
    """Items the DIF wrapper flagged, in result order."""
    measurement = results.get("measurement_results") or {}
    dif = measurement.get("P5_dif") or {}
    flagged: list[str] = []
    for _group, block in dif.items():
        for item in (block or {}).get("items") or []:
            if isinstance(item, dict) and item.get("flagged") and item.get("item"):
                flagged.append(str(item["item"]))
    return sorted(set(flagged))


def _dif_items_evaluated(results: dict[str, Any]) -> bool:
    """True iff at least one group block in P5_dif carries an evaluated item dict."""
    measurement = results.get("measurement_results") or {}
    dif = measurement.get("P5_dif")
    if not isinstance(dif, dict):
        return False
    for block in dif.values():
        if not isinstance(block, dict) or block.get("error"):
            continue
        items = block.get("items") or []
        if any(isinstance(item, dict) and item.get("item") for item in items):
            return True
    return False


def _primary_metric_name(results: dict[str, Any]) -> Optional[str]:
    explicit = results.get("primary_metric")
    if isinstance(explicit, str) and explicit:
        return explicit.lower()
    models = results.get("all_models") or {}
    for candidate in models:
        for metric in (models[candidate] or {}).get("metrics", {}) or {}:
            if metric.lower() in _PRIMARY_METRICS:
                return metric.lower()
    return None


def best_model(results: dict[str, Any]) -> Optional[str]:
    """The model with the best primary metric, computed rather than asserted."""
    models = results.get("all_models") or {}
    metric = _primary_metric_name(results)
    if not models or not metric:
        return results.get("best_model") if isinstance(results.get("best_model"), str) else None
    scored: list[tuple[float, str]] = []
    for name, block in models.items():
        block = block or {}
        # Metrics live either in a "metrics" sub-dict or directly on the
        # model block; both shapes are in this pipeline's history.
        metrics = block.get("metrics")
        if not isinstance(metrics, dict):
            metrics = {k: v for k, v in block.items() if isinstance(v, (int, float))}
        value = metrics.get(metric)
        if isinstance(value, (int, float)):
            scored.append((float(value), str(name)))
    if not scored:
        return None
    lower = metric in _LOWER_IS_BETTER
    scored.sort(key=lambda pair: (pair[0] if lower else -pair[0], pair[1]))
    return scored[0][1]


def primary_estimate_present(results: dict[str, Any]) -> bool:
    """Whether the run produced any estimate at all.

    "Estimates" is deliberately broad: a psychometric study's estimate is a
    loading or an invariance level, a causal study's is an ATE. What it rules
    out is the Phase 1 case where the analysis crashed and every field below
    was empty or zero while a 9,194-word manuscript described the crash.
    """
    estimates = results.get("estimates")
    if isinstance(estimates, dict) and estimates:
        # Causal/prediction helpers name the same quantity differently: the
        # ITR helpers report policy_value / value_gain_*, the doubly robust
        # helpers report point_estimate, prediction reports ate/coef. The
        # decision is "did the analysis produce a primary estimate at all",
        # not "did it use one particular key name"; the old key list made an
        # x4college cell with a complete M1 ATE (point_estimate) report
        # primary_analysis_failed while the ITR cell had only policy_value.
        estimate_keys = (
            "ate",
            "estimate",
            "point_estimate",
            "coef",
            "beta",
            "itr_estimate",
            "policy_value",
            "value_gain_vs_best_constant",
            "gain",
            "att",
            "atc",
            "rd",
            "difference",
            "mean_difference",
        )
        for _name, block in estimates.items():
            if isinstance(block, dict):
                for key in estimate_keys:
                    value = block.get(key)
                    if isinstance(value, (int, float)) and value == value:
                        return True
    if results.get("best_model"):
        return True
    models = results.get("all_models") or {}
    for block in models.values():
        if not isinstance(block, dict):
            continue
        metrics = block.get("metrics") if isinstance(block.get("metrics"), dict) else block
        if any(isinstance(v, (int, float)) for v in metrics.values()):
            return True
    if highest_invariance_level(results) is not None:
        return True
    measurement = results.get("measurement_results") or {}
    if isinstance(measurement.get("P1_ctt"), dict) and measurement["P1_ctt"].get("cronbach_alpha") is not None:
        return True
    if isinstance(measurement.get("P3_cfa"), dict) and (measurement["P3_cfa"].get("fit") or {}):
        return True
    return False


def comparison_not_licensed(spec: dict[str, Any] | None) -> str | None:
    """Why the locked plan rules out a latent-mean comparison, or None.

    An invariance level is evidence; whether the paper may compare group means
    is also a matter of what the locked spec promised. The 1i ELS calibration
    spec has no P6 in its battery and a licence that says no comparison, yet
    els r3 ran a ladder anyway and recorded the comparison as permitted.
    """
    if not isinstance(spec, dict):
        return None
    battery = spec.get("method_battery")
    if isinstance(battery, list) and battery and not any(str(m).upper().startswith("P6") for m in battery):
        return "the locked battery has no P6 invariance ladder"
    licence = spec.get("invariance_and_comparison_license")
    if isinstance(licence, dict) and licence.get("group_mean_comparison_permitted") is False:
        return "the locked spec's invariance_and_comparison_license does not permit it"
    return None


def compute_decisions(results: dict[str, Any], spec: dict[str, Any] | None = None) -> dict[str, Any]:
    """The decision fields, derived from the numeric results (and the locked spec's licence)."""
    level = highest_invariance_level(results)
    decided: dict[str, Any] = {
        "invariance_highest_level": level,
        "group_mean_comparison_permitted": bool(
            level is not None and level in MEAN_COMPARISON_LEVELS
        ),
        "dif_flagged_items": dif_flagged_items(results),
        "best_model": best_model(results),
        "primary_estimate_present": primary_estimate_present(results),
    }
    reason = comparison_not_licensed(spec)
    if reason is not None:
        decided["group_mean_comparison_permitted"] = False
        decided["group_mean_comparison_not_licensed"] = reason
    return decided


def decision_sentences(
    decisions: dict[str, Any], *, dif_evaluated: bool = True
) -> dict[str, str]:
    """Deterministic prose for each decision, when prose is needed.

    The Writer is given these strings as facts. It may rephrase them; it may
    not re-decide them, and the fields above are what the pipeline uses.
    """
    level = decisions.get("invariance_highest_level")
    sentences: dict[str, str] = {}
    if level == "none":
        sentences["invariance_highest_level"] = (
            f"Configural invariance did not hold (configural CFI below {CONFIGURAL_CFI_MIN}), "
            "so no level of measurement invariance was established."
        )
        sentences["group_mean_comparison_permitted"] = (
            "Because no invariance level was established, a comparison of latent "
            "group means is not licensed."
        )
    elif level:
        sentences["invariance_highest_level"] = (
            f"Measurement invariance held at the {level} level "
            f"(delta-CFI >= {CHEN_DCFI} and delta-RMSEA <= {CHEN_DRMSEA} at "
            "every step, Chen 2007)."
        )
        if decisions.get("group_mean_comparison_not_licensed"):
            sentences["group_mean_comparison_permitted"] = (
                "A comparison of latent group means is not licensed: "
                + str(decisions["group_mean_comparison_not_licensed"]) + "."
            )
        elif decisions.get("group_mean_comparison_permitted"):
            sentences["group_mean_comparison_permitted"] = (
                "Because " + level + " invariance held, comparing latent group "
                "means is licensed."
            )
        else:
            sentences["group_mean_comparison_permitted"] = (
                f"Invariance stopped at the {level} level, so a comparison of "
                "latent group means is not licensed; the paper reports the "
                "weaker quantity it can support."
            )
    flagged = decisions.get("dif_flagged_items") or []
    if flagged:
        sentences["dif_flagged_items"] = (
            "Differential item functioning was flagged for: "
            + ", ".join(flagged)
            + "."
        )
    elif dif_evaluated:
        sentences["dif_flagged_items"] = (
            "No item was flagged for differential item functioning."
        )
    if decisions.get("best_model"):
        sentences["best_model"] = (
            f"{decisions['best_model']} had the best primary metric."
        )
    return sentences


def apply_decisions(
    results: dict[str, Any], output_dir: Optional[str] = None, spec: dict[str, Any] | None = None
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Overwrite the model-written decision fields with the computed ones.

    Returns the updated results and a diff of what was overwritten. The diff is
    written to decision_overwrites.json when an output directory is given, so a
    reader can see what the model asserted and what the numbers said. ``spec``
    (the locked plan) can rule a latent-mean comparison out.
    """
    decided = compute_decisions(results, spec)
    overwritten: dict[str, Any] = {}
    for field, value in decided.items():
        before = results.get(field, "<absent>")
        if field == "best_model" and value is None and before not in ("<absent>", None):
            # The computation could not rank the models (no shared metric);
            # the Analyst's answer stays, and it is left unrecorded rather
            # than replaced by None.
            continue
        if before != value:
            overwritten[field] = {"before": before, "after": value}
        results[field] = value

    # The headline is a model sentence that Phase 1 used to carry the decision
    # in. Replace it with the deterministic one so prose and numbers agree.
    sentences = decision_sentences(
        decided, dif_evaluated=_dif_items_evaluated(results)
    )
    if sentences.get("invariance_highest_level"):
        before = results.get("headline")
        computed = sentences["invariance_highest_level"]
        if before != computed:
            overwritten["headline"] = {"before": before, "after": computed}
        results["headline"] = computed

    if output_dir and overwritten:
        # Append-only: every adoption that overwrote a model-written field adds
        # one record, so a later adoption (a revision cycle) never erases what
        # an earlier Analyst asserted. A file in the pre-1j single-dict format
        # becomes the first record.
        path = os.path.join(output_dir, "decision_overwrites.json")
        history: list[Any] = []
        try:
            with open(path, encoding="utf-8") as fh:
                existing = json.load(fh)
            if isinstance(existing, list):
                history = existing
            elif isinstance(existing, dict) and existing:
                history = [{"overwritten": existing}]
        except (OSError, ValueError):
            history = []
        history.append({"overwritten": overwritten})
        try:
            with open(path, "w", encoding="utf-8") as fh:
                json.dump(history, fh, indent=2, default=str)
        except OSError:
            pass
    return results, overwritten

def analysis_result_is_complete(result: Any) -> bool:
    """Whether results.json shows an analysis stage that produced something.

    Used as the guard on classified retries: a retry that fixes a display but
    replaces a complete analysis with an empty one must not be adopted (smoke
    DRP cell: the display retry wrote a results.json with no models, the
    pre-critic guard then aborted the run on pcc_02).
    """
    if not isinstance(result, dict):
        return False
    for key in ("all_models", "models", "estimates", "measurement_results"):
        block = result.get(key)
        if isinstance(block, dict) and block:
            return True
        if isinstance(block, list) and block:
            return True
    if result.get("best_model") or result.get("primary_metric_value") is not None:
        return True
    return False
