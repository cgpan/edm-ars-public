"""V7 M3.2 — Stage 3 Diagnostics Self-Heal & 1-Step Adaptive Investigator.

Two tightly scoped Stage 3 capabilities:
1. **Diagnostics Self-Heal (bounded 1–2 turns):** When ``primary_analysis_failed``
   or ``EngineError`` triggers in ``Orchestrator._run_analyzing``, inspects
   ``collinearity_report.json`` / ``design_rank_check.json`` / ``engine_results.json``
   and picks from ``src.certified_probes.CERTIFIED_RECOVERY_ACTIONS`` (turn 1:
   lightweight ``analyst`` model; turn 2 escalation: ``investigator`` Sonnet
   model) before re-running the deterministic engine.
2. **1-Step Adaptive Investigator (1 Sonnet call when anomalies trigger):**
   After primary certified estimates succeed, checks deterministic anomaly
   triggers (``max_post_smd > 0.10``, ``rmsea > 0.08``, degenerate/null ITR
   policy tree, estimator disagreement > 2 SE, subgroup spread, calibration
   drift, class imbalance, dominant feature concentration) and selects
   **at most 2 probes** from ``src.certified_probes.CERTIFIED_PROBE_MENU``.
   Zero free-form LLM statistical code! Outputs append under
   ``results["adaptive_probes"]`` with ``role="adaptive_sensitivity"`` and
   ``headline_eligible=False`` so primary estimands stay immutable.
"""
from __future__ import annotations

import copy
import json
import os
import re
from datetime import datetime
from typing import Any, Callable, Mapping

from src import prompt_layout
from src.agents.base import BaseAgent, parse_llm_json
from src.certified_probes import (
    CERTIFIED_PROBE_MENU,
    CERTIFIED_RECOVERY_ACTIONS,
    SCHEMA_VERSION,
    _normalize_family,
    apply_certified_recovery_action,
    detect_diagnostic_anomalies,
    run_certified_probe,
)

SELF_HEAL_FILENAME = "diagnostics_self_heal.json"
PROBES_FILENAME = "adaptive_probes.json"

DIAGNOSTICS_SYSTEM_PROMPT = """You are a quantitative research diagnostics specialist recovering a failed primary statistical analysis using ONLY a fixed menu of pre-certified host recovery actions.

You NEVER write free-form Python or R code. You inspect the recorded error logs, collinearity/rank diagnostics, and frame metadata, and select the SINGLE best certified recovery action from the provided menu.

If the failure cannot be solved by any certified recovery action (e.g., missing package, missing outcome column, zero valid rows), choose `"noop_unrecoverable"`.

Return ONLY valid JSON inside a ```json code block:
```json
{
  "diagnosis": "1-2 sentence root-cause explanation citing the exact error or diagnostic file",
  "action_id": "<exact action_id from CERTIFIED_RECOVERY_ACTIONS>",
  "params": {},
  "rationale": "why this certified action fixes the failure without altering the primary estimand"
}
```
"""

INVESTIGATOR_SYSTEM_PROMPT = """You are a senior quantitative methodology investigator designing targeted post-hoc sensitivity probes after primary statistical estimates have succeeded.

You NEVER write statistical code. You inspect the deterministic anomaly triggers detected in results.json and select AT MOST TWO pre-certified probes from the provided family menu that best test the robustness or explain the detected anomaly.

STRICT RULES:
- Select ONLY exact `probe_id` values present in the provided menu.
- Select at most `max_probes` (default 2) distinct probes; choose 1 if only 1 is genuinely informative.
- Do NOT select probes unrelated to the detected anomalies.
- Every selected probe is a sensitivity analysis (`role: adaptive_sensitivity`) and NEVER replaces the primary pre-specified estimand.

Return ONLY valid JSON inside a ```json code block:
```json
{
  "rationale": "2-3 sentence scientific rationale linking detected anomalies to selected probes",
  "selected_probes": [
    {
      "probe_id": "<exact probe_id from menu>",
      "reason": "1 sentence linking this probe to a specific anomaly",
      "params": {}
    }
  ]
}
```
"""


def _extract_json(text: str) -> dict[str, Any]:
    source = str(text or "")
    matches = list(re.finditer(r"```json\s*\n(.*?)```", source, re.DOTALL))
    candidate = matches[-1].group(1).strip() if matches else source.strip()
    parsed = parse_llm_json(candidate)
    return parsed if isinstance(parsed, dict) else {}


def _read_json_safe(path: str) -> dict[str, Any]:
    if not os.path.isfile(path):
        return {}
    try:
        data = json.loads(open(path, encoding="utf-8").read())
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


class DiagnosticsAgent(BaseAgent):
    """Selects certified host recovery actions when primary analysis fails."""

    def __init__(
        self,
        context: Any,
        stage_key: str,
        config: dict,
        **kwargs: Any,
    ) -> None:
        super().__init__(context, stage_key, config, **kwargs)
        self.system_prompt = DIAGNOSTICS_SYSTEM_PROMPT
        self.skills = None

    def run(
        self,
        *,
        diagnostic_bundle: Mapping[str, Any],
        prior_attempts: list[dict[str, Any]] | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        parts = [
            "## Certified Host Recovery Action Menu (CHOOSE ONLY FROM THIS MENU)\n"
            + prompt_layout.json_block(CERTIFIED_RECOVERY_ACTIONS),
            "## Failure Diagnostics Bundle\n"
            + prompt_layout.json_block(dict(diagnostic_bundle)),
        ]
        if prior_attempts:
            parts.append(
                "## Prior Recovery Attempts (already tried — pick a different action or noop_unrecoverable)\n"
                + prompt_layout.json_block(prior_attempts)
            )
        parts.append(
            "## Task\n"
            "Select the single best certified recovery action_id from the menu above. "
            "Return ONLY valid JSON inside a ```json code block."
        )
        raw = self.call_llm(prompt_layout.compose_blocks(parts), max_tokens=1536)
        try:
            parsed = _extract_json(raw)
        except (ValueError, json.JSONDecodeError):
            parsed = {"action_id": "noop_unrecoverable", "diagnosis": "Failed to parse JSON."}
        action_id = str(parsed.get("action_id") or "noop_unrecoverable").strip()
        if action_id not in CERTIFIED_RECOVERY_ACTIONS:
            action_id = "noop_unrecoverable"
        return {
            "diagnosis": str(parsed.get("diagnosis") or "").strip(),
            "action_id": action_id,
            "params": parsed.get("params") if isinstance(parsed.get("params"), dict) else {},
            "rationale": str(parsed.get("rationale") or "").strip(),
            "model": getattr(self, "model", ""),
            "provider": getattr(self, "_provider", ""),
        }


class AdaptiveInvestigator(BaseAgent):
    """1-step investigator picking at most 2 pre-certified host sensitivity probes."""

    def __init__(
        self,
        context: Any,
        config: dict,
        **kwargs: Any,
    ) -> None:
        super().__init__(context, "investigator", config, **kwargs)
        self.system_prompt = INVESTIGATOR_SYSTEM_PROMPT
        self.skills = None

    def run(
        self,
        *,
        family: str,
        research_spec: Mapping[str, Any],
        anomalies: list[dict[str, Any]],
        results_summary: Mapping[str, Any],
        max_probes: int = 2,
        **kwargs: Any,
    ) -> dict[str, Any]:
        menu = CERTIFIED_PROBE_MENU.get(family, {})
        if not menu:
            return {"rationale": "No certified probe menu for family.", "selected_probes": []}

        cache_parts = [
            f"## Study Family\n{family}",
            "## Certified Probe Menu (SELECT ONLY FROM THESE probe_id KEYS)\n"
            + prompt_layout.json_block(menu),
            "## research_spec.json (compact)\n"
            + prompt_layout.json_block(
                {
                    k: research_spec.get(k)
                    for k in (
                        "task_type",
                        "dataset",
                        "research_question",
                        "treatment",
                        "outcome",
                        "outcome_variable",
                        "primary_method",
                        "target_estimand_hint",
                        "estimand",
                        "scale_name",
                        "item_columns",
                        "grouping_vars",
                        "reverse_items",
                        "rule_covariates",
                    )
                    if k in research_spec
                }
            ),
        ]
        suffix_parts = [
            "## Deterministic Anomalies Detected\n" + prompt_layout.json_block(anomalies),
            "## Primary Results Diagnostics Summary\n" + prompt_layout.json_block(dict(results_summary)),
            f"## Task\nSelect at most {max_probes} certified probe(s) from the menu above. "
            "Return ONLY valid JSON inside a ```json code block.",
        ]
        cache_prefix = prompt_layout.compose_blocks(cache_parts)
        suffix = prompt_layout.compose_blocks(suffix_parts)

        try:
            raw = self.call_llm(suffix, max_tokens=1536, cache_prefix=cache_prefix)
        except TypeError as exc:
            if "cache_prefix" in str(exc):
                raw = self.call_llm(f"{cache_prefix}\n\n{suffix}", max_tokens=1536)
            else:
                raise

        try:
            parsed = _extract_json(raw)
        except (ValueError, json.JSONDecodeError):
            parsed = {}

        raw_selected = parsed.get("selected_probes")
        if not isinstance(raw_selected, list):
            raw_selected = []

        valid_probes: list[dict[str, Any]] = []
        seen: set[str] = set()
        for item in raw_selected:
            if not isinstance(item, Mapping):
                continue
            pid = str(item.get("probe_id") or "").strip()
            if pid not in menu or pid in seen:
                continue
            seen.add(pid)
            valid_probes.append(
                {
                    "probe_id": pid,
                    "reason": str(item.get("reason") or "").strip(),
                    "params": item.get("params") if isinstance(item.get("params"), dict) else {},
                }
            )
            if len(valid_probes) >= max(1, int(max_probes)):
                break

        return {
            "rationale": str(parsed.get("rationale") or "").strip(),
            "selected_probes": valid_probes,
            "model": getattr(self, "model", ""),
            "provider": getattr(self, "_provider", ""),
        }


def _compact_diagnostics_bundle(
    output_dir: str,
    results_object: Mapping[str, Any] | None,
    research_spec: Mapping[str, Any] | None,
    data_report: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Assemble compact diagnostic evidence for Diagnostics Self-Heal."""
    res = results_object if isinstance(results_object, Mapping) else {}
    engine = res.get("engine") if isinstance(res.get("engine"), Mapping) else {}
    collinearity = _read_json_safe(os.path.join(output_dir, "collinearity_report.json"))
    rank_check = _read_json_safe(os.path.join(output_dir, "design_rank_check.json"))
    engine_file = _read_json_safe(os.path.join(output_dir, "engine_results.json"))
    frame_meta = _read_json_safe(os.path.join(output_dir, "analysis_frame.json"))

    return {
        "task_type": (research_spec or {}).get("task_type"),
        "primary_method": (research_spec or {}).get("primary_method"),
        "secondary_methods": (research_spec or {}).get("secondary_methods"),
        "estimand": (research_spec or {}).get("target_estimand_hint") or (research_spec or {}).get("estimand"),
        "engine_status": engine.get("status") or engine_file.get("status"),
        "engine_error": engine.get("error") or engine_file.get("error"),
        "engine_stderr_tail": str(engine.get("stderr_tail") or "")[-800:],
        "results_errors": list(res.get("errors") or [])[:10],
        "positivity_diagnostics": res.get("positivity_diagnostics"),
        "collinearity_report": {
            k: collinearity.get(k)
            for k in ("n_rows", "n_columns_in", "n_columns_out", "rank", "rank_deficient", "condition_number", "dropped")
            if k in collinearity
        },
        "design_rank_check": rank_check or None,
        "analysis_frame_meta": {
            k: frame_meta.get(k)
            for k in ("n", "treatment_col", "outcome_col", "group_col", "columns")
            if k in frame_meta
        },
        "data_report_summary": {
            k: (data_report or {}).get(k)
            for k in ("analytic_n", "n_features", "validation_passed")
            if isinstance(data_report, Mapping) and k in data_report
        },
    }


def _compact_results_for_investigator(
    family: str,
    results_object: Mapping[str, Any],
) -> dict[str, Any]:
    """Build a compact diagnostic snapshot of primary results for Investigator."""
    res = results_object
    out: dict[str, Any] = {
        "warnings": list(res.get("warnings") or [])[:8],
        "errors": list(res.get("errors") or [])[:5],
    }
    if family == "causal_soo":
        out["estimand"] = res.get("estimand")
        out["estimates"] = res.get("estimates")
        out["balance_diagnostics"] = res.get("balance_diagnostics")
        out["positivity_diagnostics"] = res.get("positivity_diagnostics")
        out["sensitivity"] = res.get("sensitivity")
        if isinstance(res.get("engine"), Mapping):
            out["method_disagreements"] = res["engine"].get("method_disagreements")
    elif family == "causal_itr":
        out["estimates"] = res.get("estimates")
        out["positivity_diagnostics"] = res.get("positivity_diagnostics")
    elif family == "psychometrics":
        mr = res.get("measurement_results") if isinstance(res.get("measurement_results"), Mapping) else {}
        out["P1_ctt"] = {
            k: v for k, v in (mr.get("P1_ctt") or {}).items() if k != "items"
        } if isinstance(mr.get("P1_ctt"), Mapping) else {}
        cfa = mr.get("P3_cfa") if isinstance(mr.get("P3_cfa"), Mapping) else {}
        out["P3_cfa"] = {
            k: cfa.get(k) for k in ("estimator", "fit", "fit_robust", "n", "converged", "loadings") if k in cfa
        }
        inv = mr.get("P6_invariance") if isinstance(mr.get("P6_invariance"), Mapping) else {}
        out["P6_invariance"] = {
            g: {k: blk.get(k) for k in ("highest_level_held", "stopped_at", "stop_reason", "n_analyzed") if k in blk}
            for g, blk in inv.items()
            if isinstance(blk, Mapping)
        }
        out["dif_flagged_items"] = res.get("dif_flagged_items")
    else:
        out["best_model"] = res.get("best_model")
        out["best_metric_value"] = res.get("best_metric_value")
        out["all_models"] = res.get("all_models")
        out["calibration"] = {
            k: v for k, v in (res.get("calibration") or {}).items() if k != "bins"
        } if isinstance(res.get("calibration"), Mapping) else {}
        out["top_features"] = (res.get("top_features") or [])[:8]
        out["subgroup_performance"] = res.get("subgroup_performance")
    return out


def run_diagnostics_self_heal(
    *,
    ctx: Any,
    config: dict,
    results_object: dict[str, Any],
    re_adopt_fn: Callable[[dict[str, Any]], dict[str, Any]],
    executor: Any = None,
    task_template: Any = None,
    dataset_adapter: Any = None,
    log_fn: Callable[[str], None] | None = None,
    diagnostics_cls: type[DiagnosticsAgent] = DiagnosticsAgent,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Bounded 1–2 turn Diagnostics Self-Heal on failed primary analysis / EngineError.

    Turn 1 uses ``analyst`` (Haiku); Turn 2 escalates to ``investigator`` (Sonnet).
    Applies ONLY pre-certified host recovery actions and re-runs ``re_adopt_fn``.
    """
    emit = log_fn or (lambda _m: None)
    v7_cfg = (config or {}).get("v7") or {}
    inv_cfg = v7_cfg.get("adaptive_investigator") if isinstance(v7_cfg.get("adaptive_investigator"), dict) else {}
    if not (
        v7_cfg.get("enabled", False)
        and inv_cfg.get("enabled", False)
        and inv_cfg.get("diagnostics_self_heal", True)
    ):
        return results_object, {"triggered": False, "reason": "disabled"}

    engine_failed = (
        isinstance(results_object.get("engine"), Mapping)
        and results_object["engine"].get("status") == "error"
    )
    primary_failed = bool(getattr(ctx, "primary_analysis_failed", False))
    if not (primary_failed or engine_failed):
        return results_object, {"triggered": False, "reason": "primary_healthy"}

    max_turns = max(1, min(2, int(inv_cfg.get("max_heal_turns", 2))))
    stage_escalation = ["analyst", "investigator"]
    attempts: list[dict[str, Any]] = []
    recovered = False
    current_results = results_object
    spec = copy.deepcopy(getattr(ctx, "research_spec", None) or {})
    output_dir = str(getattr(ctx, "output_dir", "") or "")

    emit(
        f"V7 Diagnostics Self-Heal triggered (primary_failed={primary_failed}, "
        f"engine_failed={engine_failed}, max_turns={max_turns})"
    )

    for turn in range(max_turns):
        stage_key = stage_escalation[min(turn, len(stage_escalation) - 1)]
        bundle = _compact_diagnostics_bundle(
            output_dir, current_results, spec, getattr(ctx, "data_report", None)
        )
        diag_agent = diagnostics_cls(
            ctx,
            stage_key,
            config,
            executor=executor,
            task_template=task_template,
            dataset_adapter=dataset_adapter,
        )
        decision = diag_agent.run(diagnostic_bundle=bundle, prior_attempts=attempts)
        action_id = decision["action_id"]
        outcome = apply_certified_recovery_action(
            action_id,
            output_dir=output_dir,
            research_spec=spec,
            params=decision.get("params"),
        )
        attempt_rec: dict[str, Any] = {
            "turn": turn + 1,
            "stage_key": stage_key,
            "model": decision.get("model", ""),
            "diagnosis": decision.get("diagnosis", ""),
            "action_id": action_id,
            "rationale": decision.get("rationale", ""),
            "applied": bool(outcome.get("applied")),
            "detail": outcome.get("detail") or outcome.get("reason") or outcome.get("error") or "",
        }
        attempts.append(attempt_rec)
        emit(
            f"V7 Diagnostics Self-Heal turn {turn + 1} ({stage_key}): "
            f"action={action_id}, applied={attempt_rec['applied']} ({attempt_rec['detail']})"
        )

        if action_id == "noop_unrecoverable":
            break
        if not outcome.get("applied"):
            continue

        if isinstance(outcome.get("updated_spec"), dict):
            spec = outcome["updated_spec"]
            ctx.research_spec = spec

        # Remove stale engine_results.json so re-adoption recomputes freshly
        stale_engine = os.path.join(output_dir, "engine_results.json")
        if os.path.isfile(stale_engine):
            try:
                os.remove(stale_engine)
            except OSError:
                pass

        current_results = re_adopt_fn(current_results)
        still_engine_err = (
            isinstance(current_results.get("engine"), Mapping)
            and current_results["engine"].get("status") == "error"
        )
        still_primary_failed = bool(getattr(ctx, "primary_analysis_failed", False))
        attempt_rec["post_heal_primary_failed"] = still_primary_failed
        attempt_rec["post_heal_engine_error"] = still_engine_err
        if not still_primary_failed and not still_engine_err:
            recovered = True
            emit(f"V7 Diagnostics Self-Heal RECOVERED on turn {turn + 1} via {action_id}")
            break

    report = {
        "schema_version": "v7-diagnostics-self-heal/1",
        "timestamp": datetime.utcnow().isoformat(),
        "triggered": True,
        "recovered": recovered,
        "n_turns": len(attempts),
        "attempts": attempts,
    }
    if isinstance(current_results, dict):
        current_results["diagnostics_self_heal"] = report
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        out_path = os.path.join(output_dir, SELF_HEAL_FILENAME)
        with open(out_path, "w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=2, default=str)
            fh.write("\n")
    return current_results, report


def run_adaptive_investigator(
    *,
    ctx: Any,
    config: dict,
    results_object: dict[str, Any],
    executor: Any = None,
    task_template: Any = None,
    dataset_adapter: Any = None,
    log_fn: Callable[[str], None] | None = None,
    investigator_cls: type[AdaptiveInvestigator] = AdaptiveInvestigator,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run deterministic anomaly triggers + 1-step Adaptive Investigator + host probes.

    Appends results under ``results_object["adaptive_probes"]`` with
    ``role="adaptive_sensitivity"`` and ``headline_eligible=False``.
    Never mutates primary estimates.
    """
    emit = log_fn or (lambda _m: None)
    v7_cfg = (config or {}).get("v7") or {}
    inv_cfg = v7_cfg.get("adaptive_investigator") if isinstance(v7_cfg.get("adaptive_investigator"), dict) else {}
    if not (
        v7_cfg.get("enabled", False)
        and inv_cfg.get("enabled", False)
        and inv_cfg.get("adaptive_probes", True)
    ):
        return results_object, {"skipped": True, "reason": "disabled"}

    if getattr(ctx, "primary_analysis_failed", False):
        return results_object, {"skipped": True, "reason": "primary_analysis_failed"}

    spec = getattr(ctx, "research_spec", None) or getattr(ctx, "locked_research_spec", None) or {}
    data_report = getattr(ctx, "data_report", None) or {}
    family = _normalize_family(getattr(ctx, "task_type", None) or spec.get("task_type"))
    max_probes = max(1, min(2, int(inv_cfg.get("max_probes", 2))))

    anomalies = detect_diagnostic_anomalies(
        task_type=family,
        results_object=results_object,
        research_spec=spec,
        data_report=data_report,
    )
    if not anomalies:
        record: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "timestamp": datetime.utcnow().isoformat(),
            "family": family,
            "role": "adaptive_sensitivity",
            "headline_eligible": False,
            "status": "no_anomalies_triggered",
            "anomalies_detected": [],
            "rationale": "All primary diagnostic thresholds passed; no adaptive probe needed.",
            "probes": {},
        }
        emit(f"V7 Adaptive Investigator ({family}): 0 anomalies detected -> skipped ($0)")
        return _persist_probes_record(ctx, results_object, record)

    emit(
        f"V7 Adaptive Investigator ({family}): {len(anomalies)} anomaly trigger(s) "
        f"({[a['anomaly_id'] for a in anomalies]}) -> selecting up to {max_probes} certified probe(s)"
    )

    investigator = investigator_cls(
        ctx,
        config,
        executor=executor,
        task_template=task_template,
        dataset_adapter=dataset_adapter,
    )
    selection = investigator.run(
        family=family,
        research_spec=spec,
        anomalies=anomalies,
        results_summary=_compact_results_for_investigator(family, results_object),
        max_probes=max_probes,
    )
    chosen = selection.get("selected_probes") or []

    executed_probes: dict[str, dict[str, Any]] = {}
    output_dir = str(getattr(ctx, "output_dir", "") or "")
    for item in chosen[:max_probes]:
        pid = item["probe_id"]
        probe_out = run_certified_probe(
            pid,
            output_dir=output_dir,
            research_spec=spec,
            results_object=results_object,
            data_report=data_report,
            params=item.get("params"),
            executor=executor,
        )
        probe_out["reason"] = item.get("reason", "")
        probe_out["role"] = "adaptive_sensitivity"
        probe_out["headline_eligible"] = False
        executed_probes[pid] = probe_out
        emit(
            f"V7 Certified Probe '{pid}': status={probe_out.get('status')} | "
            f"{str(probe_out.get('interpretation_note') or '')[:140]}"
        )

    record = {
        "schema_version": SCHEMA_VERSION,
        "timestamp": datetime.utcnow().isoformat(),
        "family": family,
        "role": "adaptive_sensitivity",
        "headline_eligible": False,
        "status": "ok" if any(p.get("status") == "ok" for p in executed_probes.values()) else "no_probes_succeeded",
        "model": selection.get("model", ""),
        "provider": selection.get("provider", ""),
        "anomalies_detected": anomalies,
        "rationale": selection.get("rationale", ""),
        "n_probes_executed": len(executed_probes),
        "probes": executed_probes,
    }
    return _persist_probes_record(ctx, results_object, record)


def _persist_probes_record(
    ctx: Any,
    results_object: dict[str, Any],
    record: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    if isinstance(results_object, dict):
        # Keep results.json lean (avoid bloating numbers.tex / prompts with raw
        # per-item or threshold-grid detail tables, which live in adaptive_probes.json).
        compact_probes: dict[str, Any] = {}
        raw_probes = record.get("probes") if isinstance(record.get("probes"), Mapping) else {}
        for pid, pval in raw_probes.items():
            if isinstance(pval, Mapping):
                compact_probes[str(pid)] = {
                    k: v for k, v in pval.items() if k != "detail"
                }
        results_object["adaptive_probes"] = {
            **record,
            "probes": compact_probes,
        }
    output_dir = str(getattr(ctx, "output_dir", "") or "")
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        out_path = os.path.join(output_dir, PROBES_FILENAME)
        tmp_path = out_path + ".tmp"
        with open(tmp_path, "w", encoding="utf-8") as fh:
            json.dump(record, fh, indent=2, default=str)
            fh.write("\n")
        os.replace(tmp_path, out_path)
    return results_object, record
