"""OutlineAgent: generates a paper-specific outline before prose generation."""
from __future__ import annotations

import json
import math
import os
import re
from collections.abc import Mapping
from datetime import datetime
from typing import Any

from src import dataset_texts
from src import prompt_layout
from src.agents.base import BaseAgent, load_prompt, parse_llm_json
from src.ideation import bradley_terry
from src.results_view import agent_data_report_view, agent_results_view

TOURNAMENT_SCHEMA_VERSION = "v7-outline-tournament/1"
TOURNAMENT_FILENAME = "outline_tournament.json"

#: Three distinct structural framing lenses guaranteeing architectural diversity
#: across candidate outlines even when temperature is omitted (Claude 5.5).
_TOURNAMENT_LENSES: tuple[tuple[str, str, str], ...] = (
    (
        "outline_A",
        "Empirical Discovery & Mechanism Arc",
        (
            "FRAMING LENS A — EMPIRICAL DISCOVERY ARC: Lead the manuscript with "
            "the sharpest empirical finding and practical magnitude, organizing "
            "Results cleanly from primary estimand -> adaptive sensitivity probes -> "
            "subgroup heterogeneity/equity, and structuring Discussion around what "
            "mechanism explains the observed pattern."
        ),
    ),
    (
        "outline_B",
        "Methodological Rigor & Boundary-Condition Arc",
        (
            "FRAMING LENS B — METHODOLOGICAL RIGOR ARC: Foreground the identification, "
            "psychometric measurement, or predictive calibration challenge, organizing "
            "Results around primary estimates, diagnostic stress tests (balance, fit, "
            "recalibration, adaptive probes), and explicit epistemic boundary conditions."
        ),
    ),
    (
        "outline_C",
        "Substantive Educational Tension & Rival-Explanation Arc",
        (
            "FRAMING LENS C — SUBSTANTIVE & POLICY ARC: Frame the Introduction around "
            "a live substantive debate or policy/practice tension in the target venue, "
            "anchor each Results subsection tightly to a specific research question, "
            "and devote Discussion to adjudicating rival explanations and realistic "
            "implications for educational practice."
        ),
    ),
)

OUTLINE_JUDGE_SYSTEM_PROMPT = """You are an experienced associate editor for top educational research journals (AERA Open, EDM, JEDM, JEBS) comparing TWO candidate paper outlines (LEFT vs. RIGHT) for the SAME empirical study.

Judge strictly on three criteria:
1. **Narrative coherence**: Clear, non-repetitive progression from Introduction/RQs -> Method -> Results -> Discussion without bloat or redundant summaries.
2. **RQ–Results alignment**: Every research question, verified primary estimate, adaptive sensitivity probe, and Critic writer obligation is mapped accurately to existing displays without overclaiming or referencing unbuilt displays.
3. **Venue fit**: Section emphasis, practical educational significance, rival-explanation depth, and framing match the target journal's standards.

Avoid length bias: a tighter, sharper outline beats a bloated generic one.
Return ONLY valid JSON inside a ```json code block:
```json
{
  "winner": "LEFT|RIGHT|TIE",
  "narrative_coherence_winner": "LEFT|RIGHT|TIE",
  "rq_results_alignment_winner": "LEFT|RIGHT|TIE",
  "venue_fit_winner": "LEFT|RIGHT|TIE",
  "rationale": "2-3 sentence comparison explaining the decision."
}
```
"""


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

        # V7 M3.4: Stage 5 Best-of-3 Outline Tournament with Bradley-Terry ranking.
        v7_cfg = (getattr(self, "config", None) or {}).get("v7") or {}
        ot_cfg = (
            v7_cfg.get("outline_tournament")
            if isinstance(v7_cfg.get("outline_tournament"), dict)
            else {}
        )
        if v7_cfg.get("enabled", False) and ot_cfg.get("enabled", False):
            outline = self._run_outline_tournament(
                research_spec=spec,
                data_report=report,
                results_object=results,
                triggers=triggers,
                tournament_cfg=ot_cfg,
                judge_cls=kwargs.get("judge_cls"),
            )
            outline_path = os.path.join(self.ctx.output_dir, "paper_outline.json")
            with open(outline_path, "w", encoding="utf-8") as f:
                json.dump(outline, f, indent=2)
            return outline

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
    # V7 M3.4: Best-of-3 Outline Tournament (Bradley-Terry pairwise ranking)
    # ------------------------------------------------------------------

    def _build_tournament_base_context(
        self,
        *,
        research_spec: dict | None,
        data_report: dict | None,
        results_object: dict | None,
        triggers: dict,
    ) -> str:
        """Build the run-constant cached prefix shared across all candidates & judge calls."""
        results_view = self._prepare_results_view(results_object)
        venue_name = str(((getattr(self, "config", None) or {}).get("writer") or {}).get("venue") or "AERA_OPEN")
        parts = [
            f"## Target Venue\n{venue_name}",
            "## research_spec.json\n"
            + prompt_layout.json_block(_outline_research_spec(research_spec, results=results_object)),
            "## results.json\n" + prompt_layout.json_block(results_view),
            "## data_report.json\n"
            + prompt_layout.data_report_block(agent_data_report_view(data_report or {}, results_object)),
            "## Emphasis Triggers (pre-computed)\n" + prompt_layout.json_block(triggers),
        ]

        # Include M2 Display Schemas summary + Critic writer_obligations when present
        display_schemas = getattr(self.ctx, "display_schemas", None)
        if isinstance(display_schemas, Mapping):
            compact_displays = {
                "tables": [
                    {"id": t.get("id"), "table_number": t.get("table_number"), "caption": t.get("caption")}
                    for t in (display_schemas.get("tables") or [])
                    if isinstance(t, Mapping)
                ],
                "figures": [
                    {"id": f.get("id"), "figure_number": f.get("figure_number"), "graphic_exists": f.get("graphic_exists")}
                    for f in (display_schemas.get("figures") or [])
                    if isinstance(f, Mapping)
                ],
            }
            parts.append("## Frozen Display Schemas\n" + prompt_layout.json_block(compact_displays))

        review_report = getattr(self.ctx, "review_report", None)
        if isinstance(review_report, Mapping):
            obligations = review_report.get("writer_obligations")
            if isinstance(obligations, list) and obligations:
                parts.append(
                    "## Critic Writer Obligations (outline MUST plan explicit coverage)\n"
                    + prompt_layout.json_block(obligations[:12])
                )
            sub_rev = review_report.get("substantive_review")
            if isinstance(sub_rev, Mapping) and sub_rev.get("rival_explanations"):
                parts.append(
                    "## Substantive Rival Explanations to Address\n"
                    + prompt_layout.json_block(sub_rev["rival_explanations"])
                )

        return prompt_layout.compose_blocks(parts)

    def _run_outline_tournament(
        self,
        *,
        research_spec: dict | None,
        data_report: dict | None,
        results_object: dict | None,
        triggers: dict,
        tournament_cfg: Mapping[str, Any],
        judge_cls: type[BaseAgent] | None = None,
    ) -> dict:
        """Generate N=3 diverse outlines via cached prefix, judge pairs, fit Bradley-Terry."""
        n_candidates = max(2, min(len(_TOURNAMENT_LENSES), int(tournament_cfg.get("n_candidates", 3))))
        double_orientation = bool(tournament_cfg.get("double_orientation", False))
        prior_sd = float(tournament_cfg.get("bt_prior_sd", 1.0))

        base_context = self._build_tournament_base_context(
            research_spec=research_spec,
            data_report=data_report,
            results_object=results_object,
            triggers=triggers,
        )

        candidates: dict[str, dict[str, Any]] = {}
        lens_meta: dict[str, str] = {}
        for idx in range(n_candidates):
            cid, lens_label, lens_prompt = _TOURNAMENT_LENSES[idx]
            suffix = (
                f"## Candidate Framing Directive ({cid}: {lens_label})\n"
                f"{lens_prompt}\n\n"
                "## Task\n"
                "Design a complete, paper-specific outline for this study following the "
                "framing directive above. Ensure every research question, verified primary "
                "estimate, adaptive sensitivity probe (if present), and Critic writer "
                "obligation is placed cleanly in the right section without referencing "
                "unbuilt displays. Output ONLY the outline JSON in a ```json code block."
            )
            try:
                raw = self.call_llm(
                    suffix,
                    max_tokens=self.max_tokens,
                    cache_prefix=base_context,
                )
            except TypeError as exc:
                if "cache_prefix" in str(exc):
                    raw = self.call_llm(f"{base_context}\n\n{suffix}", max_tokens=self.max_tokens)
                else:
                    raise
            try:
                parsed = _parse_outline_json(raw)
                if isinstance(parsed, dict) and parsed:
                    candidates[cid] = parsed
                    lens_meta[cid] = lens_label
            except (ValueError, json.JSONDecodeError) as exc:
                self.ctx.log.append(
                    {
                        "timestamp": datetime.utcnow().isoformat(),
                        "agent": self.agent_name,
                        "message": f"Outline tournament candidate {cid} parse failed ({exc}); skipping.",
                    }
                )

        if not candidates:
            # Graceful fallback: single-call legacy path
            user_message = self._build_user_message(
                research_spec=research_spec,
                data_report=data_report,
                results_object=results_object,
                triggers=triggers,
            )
            return _parse_outline_json(self.call_llm(user_message, max_tokens=self.max_tokens))

        cand_ids = list(candidates.keys())
        unbuilt = _safe_unbuilt_displays(research_spec, results_object)
        review_report = getattr(self.ctx, "review_report", None)
        prior_means = {
            cid: _outline_structural_prior(
                candidates[cid],
                unbuilt_displays=unbuilt,
                results_object=results_object,
                review_report=review_report,
            )
            for cid in cand_ids
        }

        matches: list[bradley_terry.Match] = []
        match_records: list[dict[str, Any]] = []

        if len(cand_ids) >= 2:
            active_judge_cls = judge_cls or OutlineJudge
            judge = active_judge_cls(
                self.ctx,
                self.config,
                executor=getattr(self, "_executor", None),
                task_template=getattr(self, "task_template", None),
                dataset_adapter=getattr(self, "dataset_adapter", None),
            )
            pairs = _balanced_pairs(cand_ids, double_orientation=double_orientation)
            for left_id, right_id in pairs:
                verdict = judge.compare_outlines(
                    base_context=base_context,
                    left_id=left_id,
                    left_outline=candidates[left_id],
                    right_id=right_id,
                    right_outline=candidates[right_id],
                )
                w_label = verdict["winner"]
                if w_label == "LEFT":
                    y = bradley_terry.WIN
                    winner_id: str | None = left_id
                elif w_label == "RIGHT":
                    y = bradley_terry.LOSS
                    winner_id = right_id
                else:
                    y = bradley_terry.TIE
                    winner_id = None
                matches.append(
                    bradley_terry.Match(
                        left=left_id,
                        right=right_id,
                        y=y,
                        weight=1.0,
                        source=getattr(judge, "model", "outline_judge"),
                    )
                )
                match_records.append(
                    {
                        "left": left_id,
                        "right": right_id,
                        "winner_side": w_label,
                        "winner_id": winner_id,
                        "narrative_coherence_winner": verdict.get("narrative_coherence_winner"),
                        "rq_results_alignment_winner": verdict.get("rq_results_alignment_winner"),
                        "venue_fit_winner": verdict.get("venue_fit_winner"),
                        "rationale": verdict.get("rationale", ""),
                    }
                )

        posterior = bradley_terry.fit(
            matches,
            prior_means=prior_means,
            prior_sd=prior_sd,
            candidates=cand_ids,
        )
        ranking = bradley_terry.strength_order(posterior)
        winner_id = ranking[0]
        winning_outline = candidates[winner_id]

        tournament_record = {
            "schema_version": TOURNAMENT_SCHEMA_VERSION,
            "timestamp": datetime.utcnow().isoformat(),
            "n_candidates_requested": n_candidates,
            "n_candidates_valid": len(cand_ids),
            "lenses": lens_meta,
            "prior_means": {k: round(v, 4) for k, v in prior_means.items()},
            "matches": match_records,
            "bt_posterior": posterior.to_dict(),
            "strength_order": ranking,
            "winner_id": winner_id,
            "winner_lens": lens_meta.get(winner_id, ""),
        }
        out_dir = getattr(self.ctx, "output_dir", None)
        if out_dir:
            os.makedirs(str(out_dir), exist_ok=True)
            t_path = os.path.join(str(out_dir), TOURNAMENT_FILENAME)
            with open(t_path, "w", encoding="utf-8") as fh:
                json.dump(tournament_record, fh, indent=2, default=str)
                fh.write("\n")

        self.ctx.log.append(
            {
                "timestamp": datetime.utcnow().isoformat(),
                "agent": self.agent_name,
                "message": (
                    f"V7 Outline Tournament complete: {len(cand_ids)} candidates, "
                    f"{len(match_records)} pairwise matches, winner={winner_id} "
                    f"({lens_meta.get(winner_id, '')}), order={ranking}"
                ),
            }
        )
        return winning_outline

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

    def _prepare_results_view(self, results_object: dict | None) -> dict:
        results_view = agent_results_view(results_object or {})
        v7_enabled = bool((((getattr(self, "config", None) or {}).get("v7")) or {}).get("enabled", False))
        if v7_enabled:
            try:
                from src.agents.critic import Critic

                results_view = Critic._compact_results_for_v7(results_view)
            except Exception:  # noqa: BLE001
                pass
        return results_view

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
        results_view = self._prepare_results_view(results_object)
        parts = [
            "## research_spec.json\n"
            + prompt_layout.json_block(_outline_research_spec(research_spec, results=results_object)),
            "## results.json\n"
            # Phase 1j WP1: the compact view (per-unit arrays summarized out).
            + prompt_layout.json_block(results_view),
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


def _parse_outline_json(text: str) -> dict:
    """Extract and parse the last fenced ```json block or raw JSON dict."""
    source = str(text or "")
    matches = list(re.finditer(r"```json\s*\n(.*?)```", source, re.DOTALL))
    candidate = matches[-1].group(1).strip() if matches else source.strip()
    parsed = parse_llm_json(candidate)
    if not isinstance(parsed, dict):
        raise ValueError(f"Expected JSON object for outline, got {type(parsed).__name__}")
    return parsed


def _balanced_pairs(
    candidate_ids: list[str],
    *,
    double_orientation: bool = False,
) -> list[tuple[str, str]]:
    """Build position-balanced round-robin pairs across candidates.

    For 3 candidates ``[A, B, C]`` with ``double_orientation=False``, returns
    ``[(A, B), (B, C), (C, A)]`` so every candidate appears exactly once on the
    left and once on the right (eliminating position bias in 3 calls).
    """
    n = len(candidate_ids)
    if n < 2:
        return []
    if double_orientation:
        return [
            (candidate_ids[i], candidate_ids[j])
            for i in range(n)
            for j in range(n)
            if i != j
        ]
    if n == 3:
        a, b, c = candidate_ids
        return [(a, b), (b, c), (c, a)]
    pairs: list[tuple[str, str]] = []
    for i in range(n):
        for j in range(i + 1, n):
            if (i + j) % 2 == 0:
                pairs.append((candidate_ids[i], candidate_ids[j]))
            else:
                pairs.append((candidate_ids[j], candidate_ids[i]))
    return pairs


def _safe_unbuilt_displays(
    research_spec: dict | None,
    results_object: dict | None,
) -> set[str]:
    if not isinstance(research_spec, dict):
        return set()
    try:
        from src.agents.writer import _unbuilt_display_ids

        return {str(x) for x in _unbuilt_display_ids(research_spec, results=results_object)}
    except Exception:  # noqa: BLE001
        return set()


def _outline_structural_prior(
    outline: Mapping[str, Any],
    *,
    unbuilt_displays: set[str],
    results_object: Mapping[str, Any] | None = None,
    review_report: Mapping[str, Any] | None = None,
) -> float:
    """Deterministic Bradley-Terry prior offset (``mu_i``) for one outline candidate."""
    blob = json.dumps(dict(outline), default=str)
    blob_low = blob.lower()
    prior = 0.0

    # Reward having explicit sections / structure
    sections = outline.get("sections") or outline.get("section_plan")
    if isinstance(sections, (list, dict)) and len(sections) >= 4:
        prior += 0.30
    if outline.get("title") or outline.get("narrative_arc") or outline.get("thesis"):
        prior += 0.15

    # Penalize referencing any unbuilt display ID
    for uid in unbuilt_displays:
        if uid and uid in blob:
            prior -= 0.75

    # Reward acknowledging active adaptive sensitivity probes (M3.2)
    ap = (results_object or {}).get("adaptive_probes") if isinstance(results_object, Mapping) else None
    if isinstance(ap, Mapping) and isinstance(ap.get("probes"), Mapping):
        ok_probes = [
            pid
            for pid, rec in ap["probes"].items()
            if isinstance(rec, Mapping) and rec.get("status") == "ok"
        ]
        if ok_probes:
            hits = sum(
                1
                for pid in ok_probes
                if pid.lower() in blob_low or pid.replace("_", " ").lower() in blob_low
                or "sensitivity" in blob_low
            )
            if hits > 0:
                prior += 0.20

    # Reward covering Critic rival explanations when present
    if isinstance(review_report, Mapping):
        sub_rev = review_report.get("substantive_review")
        if isinstance(sub_rev, Mapping) and sub_rev.get("rival_explanations"):
            if "rival" in blob_low or "alternative explanation" in blob_low:
                prior += 0.15

    return round(prior, 4)


class OutlineJudge(BaseAgent):
    """Pairwise outline judge for Stage 5 Best-of-3 Outline Tournament."""

    def __init__(self, context: Any, config: dict, **kwargs: Any) -> None:
        super().__init__(context, "outline_judge", config, **kwargs)
        self.system_prompt = OUTLINE_JUDGE_SYSTEM_PROMPT
        self.skills = None

    def run(self, **kwargs: Any) -> dict[str, Any]:
        return self.compare_outlines(
            base_context=str(kwargs.get("base_context") or ""),
            left_id=str(kwargs.get("left_id") or "LEFT"),
            left_outline=kwargs.get("left_outline") or {},
            right_id=str(kwargs.get("right_id") or "RIGHT"),
            right_outline=kwargs.get("right_outline") or {},
        )

    def compare_outlines(
        self,
        *,
        base_context: str,
        left_id: str,
        left_outline: Mapping[str, Any],
        right_id: str,
        right_outline: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Compare LEFT vs RIGHT candidate outlines reusing ``base_context`` cache."""
        suffix = (
            f"## Candidate LEFT ({left_id})\n"
            + prompt_layout.json_block(dict(left_outline))
            + f"\n\n## Candidate RIGHT ({right_id})\n"
            + prompt_layout.json_block(dict(right_outline))
            + "\n\n## Task\n"
            "Compare LEFT vs RIGHT on narrative coherence, RQ-Results alignment, and "
            "venue fit against the study context above. Return ONLY the JSON verdict "
            "inside a ```json code block."
        )
        budget = min(int(getattr(self, "max_tokens", 1536) or 1536), 1536)
        try:
            raw = self.call_llm(suffix, max_tokens=budget, cache_prefix=base_context)
        except TypeError as exc:
            if "cache_prefix" in str(exc):
                raw = self.call_llm(f"{base_context}\n\n{suffix}", max_tokens=budget)
            else:
                raise
        try:
            parsed = _parse_outline_json(raw)
        except (ValueError, json.JSONDecodeError):
            parsed = {"winner": "TIE", "rationale": "Failed to parse judge JSON."}

        def _norm_side(val: Any) -> str:
            s = str(val or "").strip().upper()
            if s in ("LEFT", "A", left_id.upper()):
                return "LEFT"
            if s in ("RIGHT", "B", right_id.upper()):
                return "RIGHT"
            return "TIE"

        return {
            "winner": _norm_side(parsed.get("winner")),
            "narrative_coherence_winner": _norm_side(parsed.get("narrative_coherence_winner")),
            "rq_results_alignment_winner": _norm_side(parsed.get("rq_results_alignment_winner")),
            "venue_fit_winner": _norm_side(parsed.get("venue_fit_winner")),
            "rationale": str(parsed.get("rationale") or "").strip(),
        }
