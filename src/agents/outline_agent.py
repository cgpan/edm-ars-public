"""OutlineAgent: generates a paper-specific outline before prose generation."""
from __future__ import annotations

import json
import math
import os
from collections.abc import Mapping
from datetime import datetime
from typing import Any

from src import dataset_texts
from src import prompt_layout
from src.agents.base import BaseAgent, load_prompt, parse_llm_json
from src.results_view import agent_data_report_view, agent_results_view


def _with_model_alias(config: dict, alias: str, source: str) -> dict:
    """Return a config copy where *alias* maps to the same model as *source*.

    This lets the OutlineAgent reuse the writer's model without adding a
    dedicated entry to config.yaml.
    """
    config = {**config}
    if "models" in config:
        models = dict(config["models"])
        if alias not in models and source in models:
            models[alias] = models[source]
        config["models"] = models
    if "minimax" in config:
        mm = dict(config["minimax"])
        mm_models = dict(mm.get("models", {}))
        if alias not in mm_models and source in mm_models:
            mm_models[alias] = mm_models[source]
        mm["models"] = mm_models
        config["minimax"] = mm
    return config


class OutlineAgent(BaseAgent):
    """Generates a paper-specific outline based on pipeline results."""

    def __init__(
        self,
        context: Any,
        agent_name: str,
        config: dict,
        **kwargs: Any,
    ) -> None:
        # OutlineAgent reuses the writer's model — inject mapping before
        # BaseAgent resolves it.
        prompt_data = load_prompt(agent_name, config)
        model_key = prompt_data.get("model_config_key", "writer")
        config = _with_model_alias(config, agent_name, model_key)
        super().__init__(context, agent_name, config, **kwargs)

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def run(
        self,
        research_spec: dict | None = None,
        data_report: dict | None = None,
        results_object: dict | None = None,
        **kwargs: Any,
    ) -> dict:
        """Generate a paper outline from pipeline results.

        Returns:
            The outline dict (also saved as ``paper_outline.json``).
        """
        spec = research_spec if research_spec is not None else self.ctx.research_spec
        report = data_report if data_report is not None else self.ctx.data_report
        results = results_object if results_object is not None else self.ctx.results_object

        triggers = self._detect_emphasis_triggers(
            results or {},
            report or {},
            dataset_name=getattr(getattr(self, "ctx", None), "dataset_name", None),
        )

        user_message = self._build_user_message(
            research_spec=spec,
            data_report=report,
            results_object=results,
            triggers=triggers,
        )

        llm_response = self.call_llm(user_message, max_tokens=self.max_tokens)
        outline = parse_llm_json(llm_response)

        # Persist to output directory
        outline_path = os.path.join(self.ctx.output_dir, "paper_outline.json")
        with open(outline_path, "w", encoding="utf-8") as f:
            json.dump(outline, f, indent=2)

        return outline

    # ------------------------------------------------------------------
    # Emphasis trigger detection
    # ------------------------------------------------------------------

    @staticmethod
    def _detect_emphasis_triggers(
        results: dict,
        data_report: dict,
        *,
        dataset_name: Any = None,
    ) -> dict:
        """Analyze results to find structural emphasis signals."""
        triggers: dict[str, Any] = {}

        # --- Model convergence ---
        all_models = results.get("all_models") or {}
        primary_metric = str(results.get("primary_metric") or "AUC").lower()
        metric_key = _metric_key(primary_metric)
        metrics = [
            val
            for m in (all_models.values() if isinstance(all_models, Mapping) else ())
            if isinstance(m, Mapping) and metric_key in m
            for val in (_first_finite_metric(m, (metric_key,)),)
            if val is not None
        ]
        if len(metrics) >= 2:
            metric_range = max(metrics) - min(metrics)
            triggers["models_similar"] = metric_range < 0.02
        else:
            triggers["models_similar"] = False

        # --- Surprising SHAP features ---
        if dataset_texts.is_generated(dataset_name):
            triggers["surprising_features"] = []
        else:
            obvious = {
                "X1TXMTSCOR", "X2TXMTSCOR", "X1SES", "X1SES_U",
                "X2STUEDEXPCT", "X1STUEDEXPCT", "X1PAREDU",
            }
            raw_top_features = results.get("top_features") or []
            top5 = [
                str(f["feature"])
                for f in (raw_top_features[:5] if isinstance(raw_top_features, list) else ())
                if isinstance(f, Mapping) and f.get("feature")
            ]
            # Strip one-hot suffixes (e.g. "X1RACE_3.0" → "X1RACE")
            raw_top5 = [f.split("_")[0] if "_" in f else f for f in top5]
            triggers["surprising_features"] = [
                feat for feat, raw in zip(top5, raw_top5) if raw not in obvious
            ]

        # --- Subgroup gaps > 5% ---
        subgroup_perf = results.get("subgroup_performance") or {}
        gaps: list[dict[str, Any]] = []
        if isinstance(subgroup_perf, Mapping):
            for attr, groups in subgroup_perf.items():
                if not isinstance(groups, Mapping):
                    continue
                vals = [
                    val
                    for g in groups.values()
                    if isinstance(g, Mapping)
                    for val in (_first_finite_metric(g, (metric_key, "auc", "rmse")),)
                    if val is not None
                ]
                if len(vals) >= 2:
                    gap = max(vals) - min(vals)
                    if gap > 0.05:
                        gaps.append({"attribute": attr, "gap": round(gap, 4)})
        seen_gap_attrs = {str(item.get("attribute")) for item in gaps}
        subgroup_att = results.get("subgroup_att") or {}
        if isinstance(subgroup_att, Mapping):
            for attr, groups in subgroup_att.items():
                if str(attr) in seen_gap_attrs or not isinstance(groups, Mapping):
                    continue
                att_vals: list[float] = []
                for gname, g in groups.items():
                    if not isinstance(g, Mapping):
                        continue
                    if g.get("estimable") is False or g.get("low_n") is True:
                        continue
                    if str(gname).strip().lower() in {"unknown", "missing", "na", "nan", "unobserved"}:
                        continue
                    n_tr = g.get("n_treated")
                    if isinstance(n_tr, (int, float)) and not isinstance(n_tr, bool) and float(n_tr) < 30:
                        continue
                    val = _first_finite_metric(g, ("att", "point_estimate", "estimate"))
                    if val is not None:
                        att_vals.append(val)
                if len(att_vals) >= 2:
                    gap = max(att_vals) - min(att_vals)
                    if gap > 0.05:
                        gaps.append({"attribute": attr, "gap": round(gap, 4)})
                        seen_gap_attrs.add(str(attr))
        triggers["subgroup_gaps_over_5pct"] = gaps

        # --- Sensitivity analysis significance ---
        sens = results.get("sensitivity_analysis")
        triggers["sensitivity_significant"] = bool(
            sens and sens.get("significant_change")
        )

        # --- ICC non-negligible ---
        # icc.get("icc", 0) is None-unsafe: the key exists with a null
        # value when ICC was not computable (1 school cluster), and
        # None >= 0.05 raised TypeError, killing the whole outline
        # (F-A3-OUTLINE-NONE-ICC, Phase A attempt 3).
        icc = results.get("icc") or {}
        triggers["icc_nonnegligible"] = (icc.get("icc") or 0) >= 0.05

        return triggers

    # ------------------------------------------------------------------
    # Message builder
    # ------------------------------------------------------------------

    def _build_user_message(
        self,
        research_spec: dict | None,
        data_report: dict | None,
        results_object: dict | None,
        triggers: dict,
    ) -> str:
        # Phase 1j WP-T T1: the run-shared blocks come first in a fixed order
        # (spec, compact results view, data report), then the per-call
        # emphasis triggers and the task brief last (src/prompt_layout.py).
        # The agent makes one call per run, so its cache value is cross-run:
        # two runs with the same head share a prefix the provider already has.
        task = (
            "Design a paper-specific outline for this study. "
            "Use the emphasis triggers to decide which findings deserve "
            "expanded treatment and which can be compressed. "
            "Output ONLY the outline JSON in a ```json code block."
        )
        parts = [
            "## research_spec.json\n"
            + prompt_layout.json_block(_outline_research_spec(research_spec, results=results_object)),
            "## results.json\n"
            # Phase 1j WP1: the compact view (per-unit arrays summarized out).
            + prompt_layout.json_block(agent_results_view(results_object or {})),
            "## data_report.json\n"
            + prompt_layout.data_report_block(agent_data_report_view(data_report or {}, results_object)),
            "## Emphasis Triggers (pre-computed)\n"
            + prompt_layout.json_block(triggers),
            "## Task\n" + task,
        ]
        return prompt_layout.compose_blocks(parts)


def _first_finite_metric(row: Mapping[str, Any], keys: tuple[str, ...]) -> float | None:
    """First finite numeric metric in *row* for *keys*, skipping non-estimable rows."""
    if row.get("estimable") is False:
        return None
    for key in keys:
        val = row.get(key)
        if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val)):
            return float(val)
    return None


def _outline_research_spec(research_spec: dict | None, results: dict | None = None) -> Any:
    """The research spec the OutlineAgent is shown (batch 49, after the diff review).

    A display the build path will not build is left out of required_displays,
    by the Writer's rule (writer._unbuilt_display_ids, keyed on
    figure_contract.display_build_gate and contract_not_estimable). The Writer
    gets the outline in full,
    and recorded outlines name the retired by-group figure: round 109's
    listed it in its display plan's appendix beside A1, and its Writer wrote
    "Two appendix figures support the main-text displays." Every other field
    and every other display entry is shown as before (a field's own prose that
    names the id is not edited); a spec with nothing to leave out is shown
    unchanged.
    """
    spec = research_spec or {}
    if not isinstance(spec, dict):
        return spec
    try:
        from src.agents.writer import _unbuilt_display_ids

        unbuilt = _unbuilt_display_ids(spec, results=results)
    except Exception:  # noqa: BLE001 - never lose the prompt over a displays module
        return spec
    if not unbuilt:
        return spec
    view = dict(spec)
    view["required_displays"] = [
        entry
        for entry in spec.get("required_displays") or []
        if not (isinstance(entry, dict) and str(entry.get("id")) in unbuilt)
    ]
    return view


def _metric_key(primary_metric: str) -> str:
    """Map primary metric name to the key used in all_models dicts."""
    mapping = {
        "auc": "auc",
        "auc-roc": "auc",
        "rmse": "rmse",
        "r2": "r2",
    }
    return mapping.get(primary_metric.lower(), primary_metric.lower())
