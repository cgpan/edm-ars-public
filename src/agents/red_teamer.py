"""V7 M3.1 — Stage 1 Methodological Red-Teamer (POPPER-style spec falsifier).

Runs one adversarial review round immediately after ``ProblemFormulator`` on
**unlocked** runs (automatically skipped whenever ``--research-spec`` is
locked so benchmark fixtures remain byte-identical).

Design contract:
1. Prompted as a Popperian methodological falsifier: every critique MUST cite
   concrete evidence from the dataset registry/codebook, retrieved literature,
   or the candidate ``research_spec`` (temporal/collider bias, post-treatment
   covariates, estimand–RQ mismatch, unmanipulable treatment framing, or low
   novelty vs. retrieved literature / FindingsMemory).
2. Deterministic validator filters malformed or ungrounded critiques and
   decides ``needs_patch`` mechanically from validated ``critical`` / ``major``
   critiques (never trusting an unbacked LLM verdict string).
3. When ``needs_patch`` is true, ``ProblemFormulator.patch_spec()`` executes
   at most ONE targeted patch pass.
4. Existing deterministic ``src.ideation.feasibility.screen`` + task-template
   validation guard BOTH pre-patch and post-patch specs so a patch can NEVER
   introduce a new feasibility ``KILL`` or temporal violation.
5. Persists ``red_team_report.json`` to ``ctx.output_dir``.
"""
from __future__ import annotations

import copy
import json
import os
import re
from datetime import datetime
from typing import Any, Callable, Mapping

import yaml

from src import prompt_layout
from src.agents.base import BaseAgent, parse_llm_json

SCHEMA_VERSION = "v7-red-teamer/1"
REPORT_FILENAME = "red_team_report.json"

VALID_SEVERITIES: frozenset[str] = frozenset({"critical", "major", "minor"})
VALID_CATEGORIES: frozenset[str] = frozenset(
    {
        "temporal_leakage",
        "collider_or_post_treatment_bias",
        "estimand_rq_mismatch",
        "unmanipulable_treatment_framing",
        "low_novelty_or_overlap",
        "measurement_or_design_flaw",
        "other",
    }
)
VALID_EVIDENCE_SOURCES: frozenset[str] = frozenset(
    {"registry", "codebook", "literature", "findings_memory", "spec"}
)

RED_TEAMER_SYSTEM_PROMPT = """You are a rigorous POPPER-style methodological Red-Teamer auditing a proposed quantitative education research specification BEFORE any data engineering or statistical analysis begins.

Your job is to falsify weak, leaky, biased, or redundant research designs early — using ONLY concrete evidence from the provided Dataset Registry, Retrieved Literature, Findings Memory, and Candidate research_spec.

Audit strictly for these defect classes:
1. temporal_leakage: Any predictor, covariate, or grouping variable measured at the same wave as (or AFTER) the outcome, or proxy variables that encode the outcome. Cite exact variable names and waves from the Dataset Registry.
2. collider_or_post_treatment_bias: In causal_soo / causal_itr / causal_did studies, any adjustment covariate that is plausibly downstream of treatment (a post-treatment mediator or collider) rather than a pre-treatment confounder. Cite exact variable names and wave ordering.
3. estimand_rq_mismatch: Research question promises causal impact, subgroup fairness, heterogeneity, or longitudinal invariance that the declared estimand, method_battery, outcome_variable, or predictor_set cannot identify or estimate.
4. unmanipulable_treatment_framing: Non-manipulable traits/attitudes or observational composites framed as direct policy interventions without non-causal / associational or target-trial framing caveats.
5. low_novelty_or_overlap: Research question duplicates an already-studied outcome/design in Findings Memory or trivially repeats a retrieved literature paper without a sharp methodological or empirical differentiation. Cite exact paper title/year or prior run ID.
6. measurement_or_design_flaw: Psychometric scale has too few items (<3 per factor), omits declared reverse-keyed items, mismatches ordinal vs. continuous estimator, or omits essential grouping/cluster metadata present in the registry.

STRICT RULES:
- Return ONLY valid JSON inside a ```json code block matching the schema below.
- NEVER invent variable names, wave labels, or papers that do not appear in the provided context.
- Every critique MUST cite a concrete `evidence_quote` naming the exact variable code, wave, paper title/year, prior run, or spec field that grounds the objection.
- Do NOT manufacture nitpicks when the design is already sound: if there are no genuine `critical` or `major` methodological flaws, emit `"verdict": "PASS"` with `"critiques": []` (or minor suggestions only).
- Emit at most 6 critiques, prioritized by severity (`critical` > `major` > `minor`).

Output JSON schema:
```json
{
  "verdict": "PASS|PATCH_REQUIRED",
  "critiques": [
    {
      "severity": "critical|major|minor",
      "category": "temporal_leakage|collider_or_post_treatment_bias|estimand_rq_mismatch|unmanipulable_treatment_framing|low_novelty_or_overlap|measurement_or_design_flaw|other",
      "target_field": "predictor_set|adjustment_set|research_question|treatment|outcome_variable|item_columns|method_battery|other",
      "evidence_source": "registry|codebook|literature|findings_memory|spec",
      "evidence_quote": "exact variable name/wave, literature title+year, or spec clause grounding this critique",
      "critique": "concise statement of the methodological flaw",
      "required_patch": "concrete, minimal edit to research_spec that fixes the flaw without breaking registry feasibility"
    }
  ],
  "novelty_assessment": {
    "score": 7,
    "overlap_papers": ["Author (Year) title if closely overlapping"],
    "differentiation_suggestion": "optional sharp framing angle grounded in retrieved literature"
  }
}
```
"""


def _extract_json_block(text: str) -> str:
    """Return the last fenced ```json block, or raw text if unfenced."""
    source = str(text or "")
    matches = list(re.finditer(r"```json\s*\n(.*?)```", source, re.DOTALL))
    if matches:
        return matches[-1].group(1).strip()
    return source.strip()


def _compact_literature_for_red_teamer(
    literature_context: Mapping[str, Any] | None,
    retrieved_literature: Mapping[str, Any] | None = None,
    *,
    max_papers: int = 20,
) -> dict[str, Any]:
    """Build a compact literature view for Red-Teamer novelty/evidence auditing."""
    selected = list((literature_context or {}).get("papers") or [])
    pool = list((retrieved_literature or {}).get("papers") or [])
    seen_titles: set[str] = set()
    merged: list[dict[str, Any]] = []
    for src_label, items in (("selected", selected), ("retrieved_pool", pool)):
        for p in items:
            if not isinstance(p, Mapping):
                continue
            title = str(p.get("title") or "").strip()
            norm = title.lower()
            if not title or norm in seen_titles:
                continue
            seen_titles.add(norm)
            authors = p.get("authors")
            if isinstance(authors, list):
                authors_out: Any = authors[:3]
            else:
                authors_out = authors or []
            abstract = str(p.get("abstract") or "").strip()
            if len(abstract) > 220:
                abstract = abstract[:220] + "..."
            merged.append(
                {
                    "pool": src_label,
                    "title": title,
                    "authors": authors_out,
                    "year": p.get("year"),
                    "venue": p.get("venue") or "",
                    "citationCount": p.get("citationCount"),
                    "abstract": abstract,
                }
            )
            if len(merged) >= max_papers:
                break
        if len(merged) >= max_papers:
            break
    return {
        "search_query": (literature_context or {}).get("search_query", ""),
        "novelty_evidence": (literature_context or {}).get("novelty_evidence", ""),
        "n_papers_shown": len(merged),
        "papers": merged,
    }


def _collect_grounding_tokens(
    research_spec: Mapping[str, Any],
    registry: Mapping[str, Any],
    literature_context: Mapping[str, Any] | None,
    retrieved_literature: Mapping[str, Any] | None,
    findings_memory_summary: str,
) -> set[str]:
    """Collect lowercase tokens/identifiers present in the grounding artifacts."""
    tokens: set[str] = set()

    def _add_words(text: Any) -> None:
        if not text:
            return
        for tok in re.findall(r"[A-Za-z0-9_]{3,}", str(text)):
            tokens.add(tok.lower())

    def _walk(obj: Any, depth: int = 0) -> None:
        if depth > 5:
            return
        if isinstance(obj, Mapping):
            for k, v in obj.items():
                _add_words(k)
                _walk(v, depth + 1)
        elif isinstance(obj, list):
            for item in obj[:80]:
                _walk(item, depth + 1)
        elif isinstance(obj, str):
            _add_words(obj[:300])

    _walk(research_spec)
    _walk(registry)
    if literature_context:
        for p in (literature_context.get("papers") or [])[:25]:
            if isinstance(p, Mapping):
                _add_words(p.get("title"))
                _add_words(p.get("year"))
                _add_words(p.get("authors"))
    if retrieved_literature:
        for p in (retrieved_literature.get("papers") or [])[:40]:
            if isinstance(p, Mapping):
                _add_words(p.get("title"))
                _add_words(p.get("year"))
    _add_words(findings_memory_summary)
    return tokens


def validate_red_team_report(
    raw_report: Mapping[str, Any] | None,
    *,
    research_spec: Mapping[str, Any],
    registry: Mapping[str, Any],
    literature_context: Mapping[str, Any] | None = None,
    retrieved_literature: Mapping[str, Any] | None = None,
    findings_memory_summary: str = "",
    min_patch_severity: str = "major",
    max_critiques: int = 6,
) -> dict[str, Any]:
    """Deterministically validate & normalize a Red-Teamer JSON response.

    Drops malformed or ungrounded critiques (missing evidence or zero token
    overlap with registry/spec/literature/memory) so the Red-Teamer cannot
    trigger spurious patches on hallucinated variable names or papers.
    """
    report = raw_report if isinstance(raw_report, Mapping) else {}
    grounding_tokens = _collect_grounding_tokens(
        research_spec,
        registry,
        literature_context,
        retrieved_literature,
        findings_memory_summary,
    )
    raw_critiques = report.get("critiques")
    if not isinstance(raw_critiques, list):
        raw_critiques = []

    kept: list[dict[str, Any]] = []
    dropped: list[dict[str, Any]] = []

    for idx, item in enumerate(raw_critiques):
        if not isinstance(item, Mapping):
            dropped.append({"index": idx, "reason": "non_dict_entry"})
            continue
        severity = str(item.get("severity") or "").strip().lower()
        if severity not in VALID_SEVERITIES:
            dropped.append({"index": idx, "reason": f"invalid_severity:{severity!r}"})
            continue
        category = str(item.get("category") or "other").strip().lower()
        if category not in VALID_CATEGORIES:
            category = "other"
        evidence_source = str(item.get("evidence_source") or "spec").strip().lower()
        if evidence_source not in VALID_EVIDENCE_SOURCES:
            evidence_source = "spec"
        evidence_quote = str(item.get("evidence_quote") or "").strip()
        critique_text = str(item.get("critique") or "").strip()
        required_patch = str(item.get("required_patch") or "").strip()
        target_field = str(item.get("target_field") or "other").strip()

        if not critique_text:
            dropped.append({"index": idx, "reason": "empty_critique"})
            continue
        if not evidence_quote:
            dropped.append({"index": idx, "reason": "missing_evidence_quote"})
            continue
        if severity in ("critical", "major") and not required_patch:
            dropped.append({"index": idx, "reason": "missing_required_patch"})
            continue

        # Evidence grounding check: at least one 3+ char identifier/word in
        # evidence_quote (excluding trivial stopwords) must appear in the run's
        # registry, spec, literature, or findings memory.
        _STOP = frozenset(
            {
                "the", "and", "for", "with", "that", "this", "from", "are", "was",
                "were", "not", "but", "have", "has", "had", "into", "about", "more",
                "than", "also", "only", "same", "does", "may", "can", "will",
            }
        )
        ev_tokens = {
            t.lower()
            for t in re.findall(r"[A-Za-z0-9_]{3,}", evidence_quote)
            if t.lower() not in _STOP
        }
        if grounding_tokens and ev_tokens and not (ev_tokens & grounding_tokens):
            dropped.append(
                {
                    "index": idx,
                    "reason": "ungrounded_evidence_quote",
                    "evidence_quote": evidence_quote[:160],
                }
            )
            continue

        kept.append(
            {
                "severity": severity,
                "category": category,
                "target_field": target_field or "other",
                "evidence_source": evidence_source,
                "evidence_quote": evidence_quote,
                "critique": critique_text,
                "required_patch": required_patch,
            }
        )

    # Sort critical -> major -> minor and cap.
    rank_map = {"critical": 0, "major": 1, "minor": 2}
    kept.sort(key=lambda c: rank_map.get(c["severity"], 9))
    kept = kept[: max(1, int(max_critiques))]

    trigger_severities = (
        {"critical"}
        if str(min_patch_severity).lower() == "critical"
        else {"critical", "major"}
    )
    needs_patch = any(c["severity"] in trigger_severities for c in kept)
    computed_verdict = "PATCH_REQUIRED" if needs_patch else "PASS"

    raw_novelty = report.get("novelty_assessment")
    novelty_out: dict[str, Any] = {}
    if isinstance(raw_novelty, Mapping):
        score = raw_novelty.get("score")
        try:
            score_int = max(1, min(10, int(round(float(score))))) if score is not None else None
        except (TypeError, ValueError):
            score_int = None
        novelty_out = {
            "score": score_int,
            "overlap_papers": [
                str(x).strip()
                for x in (raw_novelty.get("overlap_papers") or [])
                if str(x).strip()
            ][:5],
            "differentiation_suggestion": str(
                raw_novelty.get("differentiation_suggestion") or ""
            ).strip(),
        }

    return {
        "schema_version": SCHEMA_VERSION,
        "llm_verdict": str(report.get("verdict") or "").strip().upper() or "UNKNOWN",
        "verdict": computed_verdict,
        "needs_patch": needs_patch,
        "n_critical": sum(1 for c in kept if c["severity"] == "critical"),
        "n_major": sum(1 for c in kept if c["severity"] == "major"),
        "n_minor": sum(1 for c in kept if c["severity"] == "minor"),
        "critiques": kept,
        "dropped_critiques": dropped,
        "novelty_assessment": novelty_out,
    }


def format_red_team_feedback(report: Mapping[str, Any]) -> str:
    """Format validated critical/major critiques for ``ProblemFormulator.patch_spec``."""
    critiques = [
        c
        for c in (report.get("critiques") or [])
        if isinstance(c, Mapping) and c.get("severity") in ("critical", "major")
    ]
    if not critiques:
        return ""
    lines = [
        "## Methodological Red-Teamer Critiques (Targeted 1-Pass Patch Required)",
        "Address ONLY the validated critical/major critiques below with minimal, "
        "registry-valid edits to research_spec. Keep all valid variables, temporal "
        "ordering, and verified citations intact.",
    ]
    for i, c in enumerate(critiques, 1):
        lines.append(
            f"{i}. [{str(c.get('severity', '')).upper()} | {c.get('category', 'other')} | "
            f"field={c.get('target_field', 'other')}] "
            f"Evidence ({c.get('evidence_source', 'spec')}): {c.get('evidence_quote', '')}\n"
            f"   Critique: {c.get('critique', '')}\n"
            f"   Required patch: {c.get('required_patch', '')}"
        )
    novelty = report.get("novelty_assessment")
    if isinstance(novelty, Mapping) and novelty.get("differentiation_suggestion"):
        lines.append(
            f"Novelty differentiation suggestion: {novelty['differentiation_suggestion']}"
        )
    return "\n".join(lines)


def _spec_diff_summary(before: Mapping[str, Any], after: Mapping[str, Any]) -> list[str]:
    """Return top-level keys whose value changed between pre- and post-patch specs."""
    keys = sorted(set(before.keys()) | set(after.keys()))
    return [k for k in keys if before.get(k) != after.get(k)]


def _screen_spec_safe(
    spec: Mapping[str, Any],
    *,
    dataset: str | None,
    task_type: str | None,
    registry: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Run deterministic Stage-0 ``feasibility.screen`` safely ($0, zero network)."""
    try:
        from src.ideation.feasibility import screen

        rep = screen(
            dict(spec),
            candidate_id="stage1_spec",
            dataset=dataset,
            task_type=task_type,
            registry=dict(registry) if isinstance(registry, Mapping) else None,
            run_probes=False,
        )
        return {
            "verdict": rep.verdict,
            "kills": [c.code for c in rep.kills],
            "warns": [c.code for c in rep.warns],
            "penalty": round(float(rep.penalty), 4),
        }
    except Exception as exc:  # noqa: BLE001 - screening must never crash Stage 1
        return {
            "verdict": "UNAVAILABLE",
            "kills": [],
            "warns": [],
            "penalty": 0.0,
            "error": f"{type(exc).__name__}: {exc}",
        }


class RedTeamer(BaseAgent):
    """POPPER-style methodological Red-Teamer for Stage 1 unlocked specs."""

    def __init__(
        self,
        context: Any,
        config: dict,
        **kwargs: Any,
    ) -> None:
        super().__init__(context, "red_teamer", config, **kwargs)
        self.system_prompt = RED_TEAMER_SYSTEM_PROMPT
        self.skills = None

    def _build_cache_and_suffix(
        self,
        *,
        research_spec: Mapping[str, Any],
        registry: Mapping[str, Any],
        literature_context: Mapping[str, Any] | None,
        retrieved_literature: Mapping[str, Any] | None,
        findings_memory_summary: str,
        user_prompt: str | None,
    ) -> tuple[str, str]:
        """Split prompt into run-constant cache prefix and spec-specific suffix."""
        from src.registry_context import registry_for_prompt

        scoped_registry = registry_for_prompt(dict(registry), dict(research_spec))
        lit_compact = _compact_literature_for_red_teamer(
            literature_context, retrieved_literature
        )
        cache_parts = [
            "## Dataset Registry (YAML — scoped to candidate variables & waves)\n"
            + prompt_layout.yaml_block(
                yaml.dump(scoped_registry, default_flow_style=False, allow_unicode=True)
            ),
            "## Retrieved & Selected Literature (for novelty & citation grounding)\n"
            + prompt_layout.json_block(lit_compact),
        ]
        if findings_memory_summary:
            cache_parts.append("## Findings Memory Summary\n" + findings_memory_summary)
        cache_prefix = prompt_layout.compose_blocks(cache_parts)

        suffix_parts = [
            f"## Task Type\n{getattr(self.ctx, 'task_type', 'prediction')}",
        ]
        if user_prompt:
            suffix_parts.append(f"## User Research Prompt\n{user_prompt}")
        suffix_parts.extend(
            [
                "## Candidate research_spec.json (AUDIT THIS SPEC)\n"
                + prompt_layout.json_block(dict(research_spec)),
                "## Task\n"
                "Critique the candidate research_spec strictly on methodological validity, "
                "temporal/collider bias, estimand-RQ alignment, and substantive novelty. "
                "Return ONLY the JSON object inside a ```json code block.",
            ]
        )
        return cache_prefix, prompt_layout.compose_blocks(suffix_parts)

    def run(
        self,
        research_spec: Mapping[str, Any] | None = None,
        literature_context: Mapping[str, Any] | None = None,
        retrieved_literature: Mapping[str, Any] | None = None,
        registry: Mapping[str, Any] | None = None,
        findings_memory_summary: str = "",
        user_prompt: str | None = None,
        min_patch_severity: str = "major",
        max_critiques: int = 6,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Execute one Popperian red-team audit round on ``research_spec``."""
        spec = dict(research_spec or getattr(self.ctx, "research_spec", None) or {})
        reg = dict(registry) if isinstance(registry, Mapping) else self.load_registry()
        lit = (
            literature_context
            if literature_context is not None
            else getattr(self.ctx, "literature_context", None)
        )
        pool = (
            retrieved_literature
            if retrieved_literature is not None
            else getattr(self.ctx, "retrieved_literature", None)
        )

        cache_prefix, suffix = self._build_cache_and_suffix(
            research_spec=spec,
            registry=reg,
            literature_context=lit,
            retrieved_literature=pool,
            findings_memory_summary=findings_memory_summary,
            user_prompt=user_prompt,
        )

        budget = min(int(getattr(self, "max_tokens", 4096) or 4096), 4096)
        try:
            raw_text = self.call_llm(
                suffix,
                max_tokens=budget,
                cache_prefix=cache_prefix,
            )
        except TypeError as exc:
            if "cache_prefix" in str(exc):
                raw_text = self.call_llm(
                    f"{cache_prefix}\n\n{suffix}",
                    max_tokens=budget,
                )
            else:
                raise

        try:
            parsed = parse_llm_json(_extract_json_block(raw_text))
        except (ValueError, json.JSONDecodeError) as exc:
            parsed = {}
            self.ctx.log.append(
                {
                    "timestamp": datetime.utcnow().isoformat(),
                    "agent": self.agent_name,
                    "message": f"RedTeamer JSON parse failed ({exc}); treating as PASS.",
                }
            )

        validated = validate_red_team_report(
            parsed,
            research_spec=spec,
            registry=reg,
            literature_context=lit,
            retrieved_literature=pool,
            findings_memory_summary=findings_memory_summary,
            min_patch_severity=min_patch_severity,
            max_critiques=max_critiques,
        )
        validated["timestamp"] = datetime.utcnow().isoformat()
        validated["model"] = getattr(self, "model", "")
        validated["provider"] = getattr(self, "_provider", "")
        return validated


def run_stage1_red_team_cycle(
    *,
    ctx: Any,
    config: dict,
    problem_formulator: Any,
    research_spec: dict[str, Any],
    literature_context: dict[str, Any] | None,
    retrieved_literature: dict[str, Any] | None,
    user_prompt: str | None = None,
    findings_memory_summary: str = "",
    executor: Any = None,
    task_template: Any = None,
    dataset_adapter: Any = None,
    log_fn: Callable[[str], None] | None = None,
    red_teamer_cls: type[RedTeamer] = RedTeamer,
) -> tuple[dict[str, Any], dict[str, Any] | None, dict[str, Any]]:
    """Run Stage 1 Red-Teamer + bounded 1-pass PF patch + feasibility screen.

    Automatically skips on locked ``--research-spec`` runs. Never lets a patch
    introduce a new feasibility ``KILL`` or ``TEMPORAL VIOLATION`` warning.
    Persists ``red_team_report.json`` in ``ctx.output_dir``.
    """
    emit = log_fn or (lambda _msg: None)
    v7_cfg = (config or {}).get("v7") or {}
    rt_cfg = v7_cfg.get("red_teamer") if isinstance(v7_cfg.get("red_teamer"), dict) else {}

    if not (v7_cfg.get("enabled", False) and rt_cfg.get("enabled", False)):
        return research_spec, literature_context, {"skipped": True, "reason": "disabled"}

    if getattr(ctx, "locked_research_spec", None) is not None:
        emit("V7 Red-Teamer skipped: --research-spec is locked")
        return (
            research_spec,
            literature_context,
            {"skipped": True, "reason": "locked_research_spec"},
        )

    registry = problem_formulator.load_registry()
    pre_spec = copy.deepcopy(research_spec)
    pre_feas = _screen_spec_safe(
        pre_spec,
        dataset=getattr(ctx, "dataset_name", None),
        task_type=getattr(ctx, "task_type", None),
        registry=registry,
    )
    pre_template_warnings: list[str] = []
    if task_template is not None:
        try:
            pre_template_warnings = list(
                task_template.validate_research_spec(pre_spec, registry, dataset_adapter)
            )
        except Exception:  # noqa: BLE001
            pre_template_warnings = []

    red_teamer = red_teamer_cls(
        ctx,
        config,
        executor=executor,
        task_template=task_template,
        dataset_adapter=dataset_adapter,
    )
    report = red_teamer.run(
        research_spec=pre_spec,
        literature_context=literature_context,
        retrieved_literature=retrieved_literature,
        registry=registry,
        findings_memory_summary=findings_memory_summary,
        user_prompt=user_prompt,
        min_patch_severity=str(rt_cfg.get("min_patch_severity", "major")),
        max_critiques=int(rt_cfg.get("max_critiques", 6)),
    )
    report["skipped"] = False
    report["pre_patch_feasibility"] = pre_feas
    report["patched"] = False
    report["reverted_due_to_regression"] = False
    report["changed_fields"] = []

    final_spec = pre_spec
    final_lit = literature_context

    emit(
        f"V7 Red-Teamer verdict={report['verdict']} "
        f"(critical={report['n_critical']}, major={report['n_major']}, "
        f"minor={report['n_minor']}, dropped={len(report['dropped_critiques'])})"
    )

    if report.get("needs_patch"):
        feedback = format_red_team_feedback(report)
        try:
            patched_out = problem_formulator.patch_spec(
                research_spec=pre_spec,
                red_team_feedback=feedback,
                registry=registry,
                s2_context=retrieved_literature or literature_context or {},
                literature_context=literature_context,
                user_prompt=user_prompt,
                findings_memory_summary=findings_memory_summary,
            )
            candidate_spec = patched_out.get("research_spec") or {}
            candidate_lit = patched_out.get("literature_context") or literature_context
        except Exception as exc:  # noqa: BLE001 - non-fatal, keep pre_spec
            report["patch_error"] = f"{type(exc).__name__}: {exc}"
            emit(f"WARNING: ProblemFormulator patch_spec failed ({exc}); keeping pre-patch spec")
            candidate_spec = {}
            candidate_lit = literature_context

        if isinstance(candidate_spec, dict) and candidate_spec:
            post_feas = _screen_spec_safe(
                candidate_spec,
                dataset=getattr(ctx, "dataset_name", None),
                task_type=getattr(ctx, "task_type", None),
                registry=registry,
            )
            post_template_warnings: list[str] = []
            if task_template is not None:
                try:
                    post_template_warnings = list(
                        task_template.validate_research_spec(
                            candidate_spec, registry, dataset_adapter
                        )
                    )
                except Exception:  # noqa: BLE001
                    post_template_warnings = []

            new_kills = sorted(set(post_feas.get("kills") or []) - set(pre_feas.get("kills") or []))
            pre_temporal = {w for w in pre_template_warnings if "TEMPORAL VIOLATION" in str(w)}
            post_temporal = {w for w in post_template_warnings if "TEMPORAL VIOLATION" in str(w)}
            new_temporal = sorted(post_temporal - pre_temporal)

            report["post_patch_feasibility"] = post_feas
            if new_kills or new_temporal:
                report["reverted_due_to_regression"] = True
                report["regression_details"] = {
                    "new_feasibility_kills": new_kills,
                    "new_temporal_violations": new_temporal,
                }
                emit(
                    "V7 Red-Teamer patch REVERTED (introduced new feasibility kills "
                    f"{new_kills} or temporal violations {new_temporal})"
                )
            else:
                final_spec = candidate_spec
                final_lit = candidate_lit
                report["patched"] = True
                report["changed_fields"] = _spec_diff_summary(pre_spec, final_spec)
                emit(
                    "V7 Red-Teamer patch ACCEPTED "
                    f"(changed_fields={report['changed_fields']}, "
                    f"feasibility={post_feas.get('verdict')})"
                )

    out_dir = getattr(ctx, "output_dir", None)
    if out_dir:
        os.makedirs(str(out_dir), exist_ok=True)
        out_path = os.path.join(str(out_dir), REPORT_FILENAME)
        tmp_path = out_path + ".tmp"
        with open(tmp_path, "w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=2, default=str)
            fh.write("\n")
        os.replace(tmp_path, out_path)

    return final_spec, final_lit, report
