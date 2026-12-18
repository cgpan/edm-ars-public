"""V7 M3.3 — Stage 4 Parallel Clean-Context Critic (`critic_methodologist` + `critic_substantive`).

Replaces the monolithic single-prompt LENS A/B/C Critic (when
``v7.enabled`` and ``v7.parallel_critic.enabled`` are true) with two
concurrent, independent clean-context auditors executed via
``concurrent.futures.ThreadPoolExecutor(max_workers=2)``:

- **Auditor A (`critic_methodologist`):** Statistical validity, temporal
  ordering/leakage, collinearity/rank/balance/positivity/fit diagnostics,
  estimator alignment, adaptive probe scrutiny, and methodological
  ``writer_obligations``.
- **Auditor B (`critic_substantive`):** Theoretical framing, rival
  explanations, educational/policy significance, practical effect-size
  meaning, target-venue standards (AERA Open / EDM / JEDM), novelty vs.
  FindingsMemory, and substantive ``writer_obligations``.

A pure deterministic host merger (``merge_parallel_critic_reports``) combines
both outputs into the exact standard ``review_report.json`` schema consumed by
``src/agents/verdict_evaluator.py``, ``src/obligations.py``, and ``Writer``.
"""
from __future__ import annotations

import json
import os
import re
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from typing import Any, Mapping, Sequence

import yaml

from src import prompt_layout
from src.agents.base import BaseAgent, parse_llm_json
from src.results_view import agent_data_report_view, agent_results_view

SCHEMA_VERSION = "v7-parallel-critic/1"

_VALID_VERDICTS = frozenset({"PASS", "REVISE", "ABORT"})
_VALID_SEVERITIES = frozenset({"critical", "major", "minor"})
_VALID_ASSERT_KINDS = frozenset({"tex_contains", "tex_absent", "manual"})

METHODOLOGIST_SYSTEM_PROMPT = """You are Auditor A (METHODOLOGIST) in EDM-ARS V7's Parallel Clean-Context Critic.

Your clean-context mandate is STRICTLY statistical, econometric, psychometric, and methodological validity. Do NOT grade prose style or abstract literature novelty — Auditor B handles substantive framing independently.

# Binding Methodological Skills
{{SKILLS}}

# Audit Checklist
1. Data hygiene & leakage: verify temporal ordering against the Dataset Registry, train-only preprocessing, no outcome leakage, and `data_report.validation_passed`.
2. Design & estimator alignment: check full-rank design, covariate balance (`max |SMD| <= 0.10`), positivity/common support, estimator consistency, clustered/BRR standard errors, psychometric WLSMV vs. MLR fit indices (`fit_robust`), DIF flagging rules, or calibration & subgroup fairness.
3. Adaptive sensitivity probes: if `results.adaptive_probes` is present, verify whether the probes confirm or qualify the primary findings, and emit concrete `writer_obligations` requiring the manuscript to report key caveats accurately (explicitly labeled as post-hoc adaptive sensitivity, NEVER replacing the primary estimand).
4. Machine-checkable `writer_obligations`: whenever a specific sample size, threshold, imbalance caveat, or estimator limitation MUST be stated accurately in the manuscript, emit an obligation with `assert_kind: "tex_contains"` or `"tex_absent"` and exact `assert_values` (preferring numbers/variable constructs).
5. Locked-spec discipline: NEVER issue critical/major revision instructions demanding a different dataset, outcome, treatment, or estimator battery when the study is locked to a spec — route reporting caveats to `writer_obligations` instead.
6. Severity & verdict discipline (CRITICAL): The deterministic verdict gate triggers `REVISE` (and marks the paper `UNVERIFIED` if cycles exhaust) whenever BOTH auditors combined emit >2 `major` issues or >=1 `critical` issue in `*_review.issues`.
   - NEVER put passing or compliant checks ("This is compliant", "No action required") into `issues` — record confirmations in `summary` only.
   - NEVER assign `severity: "major"` or `"critical"` to an issue with `target_agent: "Writer"` in `*_review.issues`. Writer reporting requirements belong in `writer_obligations` (where obligation `severity` may be `"major"`) and at most `severity: "minor"` in `*_review.issues`.
   - Reserve `severity: "major"` / `"critical"` in `*_review.issues` STRICTLY for genuine upstream defects requiring `ProblemFormulator`, `DataEngineer`, or `Analyst` to re-run (paired with a non-null `revision_instructions` entry for that upstream agent).
   - Return `recommended_verdict: "PASS"` whenever no Stage 1–3 re-run is required, even if you emit important `writer_obligations`.
7. Honesty & calibration: only emit `critical` issues for genuine validity-breaking defects (confirmed leakage, failed data validation, missing primary estimate, broken estimator). Do NOT invent issues.

Output ONLY one valid JSON object inside a ```json code block:
```json
{
  "recommended_verdict": "PASS|REVISE|ABORT",
  "problem_formulation_method_score": 8,
  "problem_formulation_issues": [],
  "data_preparation_review": {"score": 8, "issues": []},
  "analysis_review": {"score": 8, "issues": []},
  "consistency_findings": [],
  "writer_obligations": [
    {
      "id": "WM01",
      "severity": "major",
      "instruction": "Concrete reporting requirement grounded in artifacts.",
      "assert_kind": "tex_contains|tex_absent|manual",
      "assert_values": ["exact value if tex_contains/tex_absent"]
    }
  ],
  "revision_instructions": {
    "ProblemFormulator": null,
    "DataEngineer": null,
    "Analyst": null,
    "Writer": null
  },
  "summary": "2-4 sentence methodological assessment citing concrete diagnostic values."
}
```
Each issue entry MUST be:
`{"severity": "critical|major|minor", "category": "...", "description": "...", "recommendation": "...", "target_agent": "ProblemFormulator|DataEngineer|Analyst|Writer"}`.
Scores are integers 1-10.
"""

SUBSTANTIVE_SYSTEM_PROMPT = """You are Auditor B (SUBSTANTIVE & VENUE REVIEWER) in EDM-ARS V7's Parallel Clean-Context Critic.

Your clean-context mandate is STRICTLY substantive significance, theoretical framing, rival explanations, causal/non-causal claim discipline, venue fit (AERA Open / EDM / JEDM / JEBS), and novelty positioning. Do NOT duplicate low-level coding or preprocessing checks — Auditor A handles statistical validity independently.

# Audit Focus
1. Theoretical grounding & RQ sharpness: does the study connect clearly to educational research theory and the retrieved literature rather than reading like an atheoretical model-fitting exercise?
2. Rival explanations & threats to interpretation: identify the 2-3 sharpest substantive rival explanations (e.g., unobserved selection/sorting, construct contamination, measurement non-invariance, wording/method factors, base-rate imbalance, school-level confounding) that the Discussion MUST address explicitly.
3. Practical & educational significance: distinguish statistical significance from practical educational magnitude; evaluate whether subgroup heterogeneity or adaptive sensitivity probes reveal meaningful equity or policy boundary conditions.
4. Claim-boundary discipline: verify whether observational/non-manipulable treatments or correlational predictors require strict non-causal wording.
5. High-leverage `writer_obligations`: translate your sharpest substantive insights (rival explanations to discuss, practical-magnitude benchmarks, causal-language guardrails, and how adaptive sensitivity probes inform interpretation) into concrete `writer_obligations` so the manuscript clears top-journal (AERA Open P25+) substantive standards.
6. Locked-spec discipline: NEVER issue `critical` or `major` revision instructions demanding a different dataset, outcome, treatment, or estimator battery on a locked spec. Substantive framing upgrades belong in `writer_obligations` and `minor` notes unless a study is fundamentally unpublishable.
7. Severity & verdict discipline (CRITICAL): The deterministic verdict gate triggers `REVISE` (and marks the paper `UNVERIFIED` if cycles exhaust) whenever BOTH auditors combined emit >2 `major` issues or >=1 `critical` issue in `*_review.issues`.
   - NEVER assign `severity: "major"` or `"critical"` to `target_agent: "Writer"` issues inside `problem_formulation_issues` or `substantive_review.issues`! Put every substantive framing, theoretical grounding, rival-explanation, practical-benchmark, or causal-language requirement into `writer_obligations` (where obligation `severity` may be `"major"`), and mark any corresponding `*_review.issues` entry `severity: "minor"`.
   - Return `recommended_verdict: "PASS"` whenever no upstream Stage 1–3 re-run is needed, even if you emit high-priority `writer_obligations`.
8. Optional `novelty_review`: include `"novelty_review": {"score": 1-10, "compared_to_prior_runs": "...", "contribution_builds_on_memory": true|false}` ONLY if `## Findings Memory Summary` is present in the user message; omit the key entirely otherwise.

Output ONLY one valid JSON object inside a ```json code block:
```json
{
  "recommended_verdict": "PASS|REVISE|ABORT",
  "problem_formulation_substantive_score": 8,
  "problem_formulation_issues": [],
  "substantive_review": {
    "score": 8,
    "educational_meaningfulness": "2-3 sentence assessment of substantive value and practical magnitude",
    "rival_explanations": ["rival explanation 1", "rival explanation 2"],
    "venue_alignment": "1-2 sentence assessment against target venue expectations",
    "issues": []
  },
  "writer_obligations": [
    {
      "id": "WS01",
      "severity": "major",
      "instruction": "Concrete substantive framing or rival-explanation requirement for Discussion/Introduction.",
      "assert_kind": "manual",
      "assert_values": []
    }
  ],
  "revision_instructions": {
    "ProblemFormulator": null,
    "Writer": null
  },
  "summary": "2-4 sentence substantive assessment."
}
```
Each issue entry MUST be:
`{"severity": "critical|major|minor", "category": "...", "description": "...", "recommendation": "...", "target_agent": "ProblemFormulator|Writer"}`.
Scores are integers 1-10.
"""


def _extract_last_json_object(text: str) -> str:
    """Return the last complete JSON object from ``text`` (fenced or balanced)."""
    source = str(text or "")
    matches = list(re.finditer(r"```json\s*\n(.*?)```", source, re.DOTALL))
    if matches:
        cand = matches[-1].group(1).strip()
        try:
            if isinstance(json.loads(cand), dict):
                return cand
        except ValueError:
            pass
    decoder = json.JSONDecoder()
    best = ""
    idx = 0
    while True:
        start = source.find("{", idx)
        if start < 0:
            break
        try:
            payload, end = decoder.raw_decode(source[start:])
        except json.JSONDecodeError:
            idx = start + 1
            continue
        if isinstance(payload, dict):
            best = source[start : start + end]
            idx = start + end
        else:
            idx = start + 1
    return best or source.strip()


def _clamp_score(val: Any, default: int = 7) -> int:
    try:
        return max(1, min(10, int(round(float(val)))))
    except (TypeError, ValueError):
        return default


def _normalize_issues(raw: Any, default_target: str = "Analyst") -> list[dict[str, Any]]:
    if not isinstance(raw, list):
        return []
    out: list[dict[str, Any]] = []
    for item in raw:
        if isinstance(item, str) and item.strip():
            out.append(
                {
                    "severity": "minor",
                    "category": "general",
                    "description": item.strip(),
                    "recommendation": "",
                    "target_agent": default_target,
                }
            )
            continue
        if not isinstance(item, Mapping):
            continue
        sev = str(item.get("severity") or "minor").strip().lower()
        if sev not in _VALID_SEVERITIES:
            sev = "minor"
        desc = str(item.get("description") or item.get("issue") or "").strip()
        if not desc:
            continue
        out.append(
            {
                "severity": sev,
                "category": str(item.get("category") or "general").strip(),
                "description": desc,
                "recommendation": str(item.get("recommendation") or "").strip(),
                "target_agent": str(item.get("target_agent") or default_target).strip(),
            }
        )
    return out


def _dedupe_issues(issues: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    seen: set[tuple[str, str]] = set()
    out: list[dict[str, Any]] = []
    for issue in issues:
        sev = str(issue.get("severity") or "minor").lower()
        norm_desc = re.sub(r"\s+", " ", str(issue.get("description") or "").lower()).strip()[:90]
        key = (sev, norm_desc)
        if not norm_desc or key in seen:
            continue
        seen.add(key)
        out.append(dict(issue))
    return out


def _merge_obligations(
    method_obs: Any,
    subst_obs: Any,
) -> list[dict[str, Any]]:
    """Combine & deduplicate machine-checkable ``writer_obligations`` from both auditors."""
    merged: list[dict[str, Any]] = []
    seen: set[str] = set()
    for src_tag, raw_list in (("methodologist", method_obs), ("substantive", subst_obs)):
        if not isinstance(raw_list, list):
            continue
        for item in raw_list:
            if not isinstance(item, Mapping):
                continue
            instr = str(item.get("instruction") or "").strip()
            if not instr:
                continue
            norm = re.sub(r"\s+", " ", instr.lower())[:120]
            if norm in seen:
                continue
            seen.add(norm)
            sev = str(item.get("severity") or "major").strip().lower()
            if sev not in _VALID_SEVERITIES:
                sev = "major"
            ak = str(item.get("assert_kind") or "manual").strip().lower()
            if ak not in _VALID_ASSERT_KINDS:
                ak = "manual"
            raw_vals = item.get("assert_values")
            if isinstance(raw_vals, str):
                vals = [raw_vals.strip()] if raw_vals.strip() else []
            elif isinstance(raw_vals, list):
                vals = [str(v).strip() for v in raw_vals if str(v).strip()]
            else:
                vals = []
            if ak in ("tex_contains", "tex_absent") and not vals:
                ak = "manual"
            merged.append(
                {
                    "id": f"WO{len(merged) + 1:02d}",
                    "severity": sev,
                    "source_auditor": src_tag,
                    "instruction": instr,
                    "assert_kind": ak,
                    "assert_values": vals,
                }
            )
    return merged


def merge_parallel_critic_reports(
    method_report: Mapping[str, Any] | None,
    substantive_report: Mapping[str, Any] | None,
    *,
    valid_agents: Sequence[str] = ("ProblemFormulator", "DataEngineer", "Analyst", "Writer"),
    has_findings_memory: bool = False,
    data_validation_passed: bool | None = None,
) -> dict[str, Any]:
    """Deterministically merge Auditor A (Methodologist) + Auditor B (Substantive).

    Emits the exact ``review_report.json`` schema expected by
    ``src/agents/verdict_evaluator.py``, ``src/obligations.py``, and ``Writer``.
    """
    m = method_report if isinstance(method_report, Mapping) else {}
    s = substantive_report if isinstance(substantive_report, Mapping) else {}

    # 1. Problem Formulation (combined)
    pf_m_score = m.get("problem_formulation_method_score")
    pf_s_score = s.get("problem_formulation_substantive_score")
    if pf_m_score is not None and pf_s_score is not None:
        pf_score = _clamp_score(0.6 * float(pf_m_score) + 0.4 * float(pf_s_score))
    elif pf_m_score is not None:
        pf_score = _clamp_score(pf_m_score)
    elif pf_s_score is not None:
        pf_score = _clamp_score(pf_s_score)
    else:
        pf_score = 7
    pf_issues = _dedupe_issues(
        _normalize_issues(m.get("problem_formulation_issues"), "ProblemFormulator")
        + _normalize_issues(s.get("problem_formulation_issues"), "ProblemFormulator")
    )

    # 2. Data Preparation (Auditor A)
    raw_dp = m.get("data_preparation_review") if isinstance(m.get("data_preparation_review"), Mapping) else {}
    dp_score = _clamp_score(raw_dp.get("score"), 8)
    dp_issues = _dedupe_issues(_normalize_issues(raw_dp.get("issues"), "DataEngineer"))
    if data_validation_passed is False and not any(i["severity"] == "critical" for i in dp_issues):
        dp_issues.insert(
            0,
            {
                "severity": "critical",
                "category": "data_validation",
                "description": "data_report.validation_passed is false.",
                "recommendation": "Resolve data validation failures before proceeding.",
                "target_agent": "DataEngineer",
            },
        )
        dp_score = min(dp_score, 4)

    # 3. Analysis Review (Auditor A)
    raw_an = m.get("analysis_review") if isinstance(m.get("analysis_review"), Mapping) else {}
    an_score = _clamp_score(raw_an.get("score"), 8)
    an_issues = _dedupe_issues(_normalize_issues(raw_an.get("issues"), "Analyst"))

    # 4. Substantive Review (Auditor B)
    raw_sub = s.get("substantive_review") if isinstance(s.get("substantive_review"), Mapping) else {}
    sub_score = _clamp_score(raw_sub.get("score"), 8)
    sub_issues = _dedupe_issues(_normalize_issues(raw_sub.get("issues"), "Writer"))
    substantive_review: dict[str, Any] = {
        "score": sub_score,
        "educational_meaningfulness": str(raw_sub.get("educational_meaningfulness") or "").strip(),
        "issues": sub_issues,
    }
    if isinstance(raw_sub.get("rival_explanations"), list) and raw_sub.get("rival_explanations"):
        substantive_review["rival_explanations"] = [
            str(x).strip() for x in raw_sub["rival_explanations"] if str(x).strip()
        ][:6]
    if raw_sub.get("venue_alignment"):
        substantive_review["venue_alignment"] = str(raw_sub["venue_alignment"]).strip()

    # 5. Weighted overall quality score (exact formula from agent_prompts/critic.yaml)
    overall_quality_score = _clamp_score(
        0.25 * pf_score + 0.25 * dp_score + 0.30 * an_score + 0.20 * sub_score
    )

    # 6. Consistency findings (Auditor A; require both span_a and span_b)
    raw_cf = m.get("consistency_findings")
    consistency_findings: list[dict[str, Any]] = []
    if isinstance(raw_cf, list):
        for cf in raw_cf:
            if (
                isinstance(cf, Mapping)
                and isinstance(cf.get("span_a"), Mapping)
                and isinstance(cf.get("span_b"), Mapping)
                and cf["span_a"].get("quote")
                and cf["span_b"].get("quote")
            ):
                consistency_findings.append(dict(cf))

    # 7. Revision instructions (merged across valid agents)
    valid_set = set(valid_agents) | {"Writer"}
    merged_ri: dict[str, str | None] = {a: None for a in valid_set}
    m_ri = m.get("revision_instructions") if isinstance(m.get("revision_instructions"), Mapping) else {}
    s_ri = s.get("revision_instructions") if isinstance(s.get("revision_instructions"), Mapping) else {}
    for agent in valid_set:
        parts: list[str] = []
        for src_ri in (m_ri, s_ri):
            val = src_ri.get(agent)
            if isinstance(val, str) and val.strip():
                if val.strip() not in parts:
                    parts.append(val.strip())
            elif isinstance(val, list):
                joined = "; ".join(str(x).strip() for x in val if str(x).strip())
                if joined and joined not in parts:
                    parts.append(joined)
        merged_ri[agent] = " | ".join(parts) if parts else None

    # 8. Writer obligations (combined & deduplicated)
    obligations = _merge_obligations(m.get("writer_obligations"), s.get("writer_obligations"))

    # 8b. Route Writer-targeted major issues & compliant no-action notices cleanly
    #     out of upstream-defect major counts so they NEVER cause futile empty
    #     Stage 1-3 REVISING loops or spurious UNVERIFIED flags while keeping
    #     100% of Writer reporting rigor inside writer_obligations.
    _NO_ACTION_RE = re.compile(
        r"\b(?:no action required|no redesign required|this is compliant|fully compliant)\b",
        re.IGNORECASE,
    )
    existing_ob_norms = {
        re.sub(r"\s+", " ", str(o.get("instruction") or "").lower())[:120]
        for o in obligations
    }
    n_writer_majors_routed = 0
    for src_tag, issue_list in (
        ("methodologist", pf_issues),
        ("methodologist", dp_issues),
        ("methodologist", an_issues),
        ("substantive", sub_issues),
    ):
        for issue in issue_list:
            if issue.get("severity") != "major":
                continue
            tgt = str(issue.get("target_agent") or "").strip()
            rec = str(issue.get("recommendation") or "").strip()
            desc = str(issue.get("description") or "").strip()
            if tgt.lower() == "writer":
                issue["severity"] = "minor"
                issue["routed_to_writer_obligations"] = True
                n_writer_majors_routed += 1
                ob_text = rec or desc
                ob_norm = re.sub(r"\s+", " ", ob_text.lower())[:120]
                if ob_text and ob_norm not in existing_ob_norms:
                    existing_ob_norms.add(ob_norm)
                    obligations.append(
                        {
                            "id": f"WO{len(obligations) + 1:02d}",
                            "severity": "major",
                            "source_auditor": src_tag,
                            "instruction": ob_text,
                            "assert_kind": "manual",
                            "assert_values": [],
                        }
                    )
            elif _NO_ACTION_RE.search(f"{desc} {rec}") and not merged_ri.get(tgt):
                issue["severity"] = "minor"

    # 9. Deterministic verdict synthesis matching verdict_evaluator thresholds
    all_issues = pf_issues + dp_issues + an_issues + sub_issues
    n_critical = sum(1 for i in all_issues if i["severity"] == "critical")
    n_major = sum(1 for i in all_issues if i["severity"] == "major")
    m_verdict = str(m.get("recommended_verdict") or "PASS").strip().upper()
    s_verdict = str(s.get("recommended_verdict") or "PASS").strip().upper()
    if m_verdict not in _VALID_VERDICTS:
        m_verdict = "PASS"
    if s_verdict not in _VALID_VERDICTS:
        s_verdict = "PASS"

    if (m_verdict == "ABORT" or s_verdict == "ABORT") and n_critical >= 1:
        overall_verdict = "ABORT"
    elif n_critical > 0 or n_major > 2 or overall_quality_score < 7:
        overall_verdict = "REVISE"
    else:
        overall_verdict = "PASS"

    merged: dict[str, Any] = {
        "overall_verdict": overall_verdict,
        "overall_quality_score": overall_quality_score,
        "problem_formulation_review": {"score": pf_score, "issues": pf_issues},
        "data_preparation_review": {"score": dp_score, "issues": dp_issues},
        "analysis_review": {"score": an_score, "issues": an_issues},
        "substantive_review": substantive_review,
        "revision_instructions": merged_ri,
        "consistency_findings": consistency_findings,
        "writer_obligations": obligations,
        "parallel_critic": {
            "schema_version": SCHEMA_VERSION,
            "methodologist_verdict": m_verdict,
            "substantive_verdict": s_verdict,
            "methodologist_summary": str(m.get("summary") or "").strip(),
            "substantive_summary": str(s.get("summary") or "").strip(),
            "n_critical_merged": n_critical,
            "n_major_merged": n_major,
            "n_writer_majors_routed": n_writer_majors_routed,
            "n_obligations_merged": len(obligations),
        },
    }

    if has_findings_memory and isinstance(s.get("novelty_review"), Mapping):
        merged["novelty_review"] = dict(s["novelty_review"])

    return merged


class MethodologistAuditor(BaseAgent):
    """Auditor A: clean-context statistical & methodological validity reviewer."""

    def __init__(self, context: Any, config: dict, **kwargs: Any) -> None:
        super().__init__(context, "critic_methodologist", config, **kwargs)
        self.system_prompt = METHODOLOGIST_SYSTEM_PROMPT

    def run(
        self,
        *,
        cache_prefix: str,
        dynamic_suffix: str,
        max_tokens: int = 8192,
        **kwargs: Any,
    ) -> dict[str, Any]:
        try:
            raw = self.call_llm(
                dynamic_suffix,
                max_tokens=max_tokens,
                cache_prefix=cache_prefix,
            )
        except TypeError as exc:
            if "cache_prefix" in str(exc):
                raw = self.call_llm(f"{cache_prefix}\n\n{dynamic_suffix}", max_tokens=max_tokens)
            else:
                raise
        parsed = parse_llm_json(_extract_last_json_object(raw))
        return parsed if isinstance(parsed, dict) else {}


class SubstantiveAuditor(BaseAgent):
    """Auditor B: clean-context theoretical framing, rival explanations, & venue reviewer."""

    def __init__(self, context: Any, config: dict, **kwargs: Any) -> None:
        super().__init__(context, "critic_substantive", config, **kwargs)
        self.system_prompt = SUBSTANTIVE_SYSTEM_PROMPT
        self.skills = None

    def run(
        self,
        *,
        cache_prefix: str,
        dynamic_suffix: str,
        max_tokens: int = 6144,
        **kwargs: Any,
    ) -> dict[str, Any]:
        try:
            raw = self.call_llm(
                dynamic_suffix,
                max_tokens=max_tokens,
                cache_prefix=cache_prefix,
            )
        except TypeError as exc:
            if "cache_prefix" in str(exc):
                raw = self.call_llm(f"{cache_prefix}\n\n{dynamic_suffix}", max_tokens=max_tokens)
            else:
                raise
        parsed = parse_llm_json(_extract_last_json_object(raw))
        return parsed if isinstance(parsed, dict) else {}


def _build_methodologist_prompt(
    *,
    research_spec: Mapping[str, Any],
    data_report: Mapping[str, Any],
    results_view: Mapping[str, Any],
    registry: Mapping[str, Any],
    checklist: Mapping[str, Any],
    checklist_config: Mapping[str, Any],
    pre_critic_failures: Sequence[Any],
    revision_cycle: int,
    max_cycles: int,
    is_locked: bool,
) -> tuple[str, str]:
    cache_parts = [
        "## Dataset Registry (YAML — scoped)\n"
        + prompt_layout.yaml_block(yaml.dump(dict(registry), default_flow_style=False, allow_unicode=True)),
        "## Run Configuration\n" + prompt_layout.json_block(dict(checklist_config)),
        "## research_spec.json\n" + prompt_layout.json_block(dict(research_spec)),
        "## Methodological Checklist\n"
        + prompt_layout.yaml_block(yaml.dump(dict(checklist), default_flow_style=False, allow_unicode=True)),
    ]
    suffix_parts = [
        "## data_report.json\n"
        + prompt_layout.data_report_block(agent_data_report_view(dict(data_report), dict(results_view))),
        "## results.json (compact view)\n" + prompt_layout.json_block(dict(results_view)),
    ]
    if pre_critic_failures:
        lines = [
            f"- [{getattr(f, 'severity', '?')}] {getattr(f, 'check_id', '?')} "
            f"(target: {getattr(f, 'target_agent', '?')}): {getattr(f, 'message', '')}"
            for f in pre_critic_failures
        ]
        suffix_parts.append(
            "## Pre-Critic Automated Checks (confirmed — do not re-derive)\n" + "\n".join(lines)
        )
    if is_locked:
        suffix_parts.append(
            "## Locked Spec Notice\n"
            "This study uses a locked --research-spec. Do NOT demand redesign of the "
            "treatment, outcome, dataset, or declared estimator battery; put reporting "
            "requirements and caveats into writer_obligations."
        )
    if revision_cycle >= max_cycles:
        suffix_parts.append(
            "## Max Cycles Reached\n"
            "Report your TRUE verdict anyway; do NOT soften REVISE to PASS."
        )
    suffix_parts.append(
        f"## Revision Context\n- current_revision_cycle: {revision_cycle}\n"
        f"- max_revision_cycles: {max_cycles}\n"
        "Return ONLY the Methodologist JSON object in a ```json code block."
    )
    return prompt_layout.compose_blocks(cache_parts), prompt_layout.compose_blocks(suffix_parts)


def _build_substantive_prompt(
    *,
    research_spec: Mapping[str, Any],
    compact_literature: Mapping[str, Any],
    results_view: Mapping[str, Any],
    findings_memory_summary: str,
    venue_name: str,
    revision_cycle: int,
    max_cycles: int,
    is_locked: bool,
) -> tuple[str, str]:
    # Substantive auditor receives lean results focusing on findings, subgroups,
    # sensitivity/E-values, and adaptive probes (no raw engineering diagnostics).
    subst_results: dict[str, Any] = {}
    for k in (
        "estimand",
        "estimates",
        "best_model",
        "best_metric_value",
        "all_models",
        "top_features",
        "subgroup_performance",
        "subgroup_att",
        "measurement_results",
        "dif_flagged_items",
        "invariance_highest_level",
        "group_mean_comparison_permitted",
        "sensitivity",
        "calibration",
        "adaptive_probes",
        "icc",
        "warnings",
    ):
        if k in results_view:
            subst_results[k] = results_view[k]

    cache_parts = [
        f"## Target Venue\n{venue_name}",
        "## research_spec.json\n" + prompt_layout.json_block(dict(research_spec)),
        "## literature_context.json (compact)\n" + prompt_layout.json_block(dict(compact_literature)),
    ]
    if findings_memory_summary:
        cache_parts.append("## Findings Memory Summary\n" + findings_memory_summary)

    suffix_parts = [
        "## Empirical Findings & Adaptive Probes (results.json slice)\n"
        + prompt_layout.json_block(subst_results),
    ]
    if is_locked:
        suffix_parts.append(
            "## Locked Spec Notice\n"
            "This study uses a locked --research-spec. Do NOT demand a new dataset, "
            "treatment, outcome, or estimator battery; channel rival explanations, "
            "framing improvements, and educational significance into writer_obligations."
        )
    suffix_parts.append(
        f"## Revision Context\n- current_revision_cycle: {revision_cycle}\n"
        f"- max_revision_cycles: {max_cycles}\n"
        "Return ONLY the Substantive Reviewer JSON object in a ```json code block."
    )
    return prompt_layout.compose_blocks(cache_parts), prompt_layout.compose_blocks(suffix_parts)


def run_parallel_critic(
    *,
    critic_agent: Any,
    research_spec: dict | None,
    data_report: dict | None,
    results_object: dict | None,
    revision_cycle: int,
    findings_memory_summary: str = "",
    pre_critic_failures: list | None = None,
    methodologist_cls: type[MethodologistAuditor] = MethodologistAuditor,
    substantive_cls: type[SubstantiveAuditor] = SubstantiveAuditor,
) -> dict[str, Any]:
    """Execute Auditor A (Methodologist) + Auditor B (Substantive) concurrently and merge."""
    ctx = critic_agent.ctx
    config = critic_agent.config
    spec = research_spec if research_spec is not None else (ctx.research_spec or {})
    report = data_report if data_report is not None else (ctx.data_report or {})
    results = results_object if results_object is not None else (ctx.results_object or {})

    registry = critic_agent.load_registry()
    from src.registry_context import registry_for_prompt

    registry = registry_for_prompt(registry, spec)
    checklist = critic_agent._load_checklist()
    checklist_cfg = critic_agent._checklist_relevant_config()
    compact_lit = critic_agent._compact_literature_for_v7(ctx.literature_context)
    results_view = critic_agent._compact_results_for_v7(agent_results_view(results))
    max_cycles = int(getattr(ctx, "max_revision_cycles", 1) or 1)
    is_locked = getattr(ctx, "locked_research_spec", None) is not None
    venue_name = str((config.get("writer") or {}).get("venue") or "AERA_OPEN")

    m_cache, m_suffix = _build_methodologist_prompt(
        research_spec=spec,
        data_report=report,
        results_view=results_view,
        registry=registry,
        checklist=checklist,
        checklist_config=checklist_cfg,
        pre_critic_failures=pre_critic_failures or [],
        revision_cycle=revision_cycle,
        max_cycles=max_cycles,
        is_locked=is_locked,
    )
    s_cache, s_suffix = _build_substantive_prompt(
        research_spec=spec,
        compact_literature=compact_lit,
        results_view=results_view,
        findings_memory_summary=findings_memory_summary,
        venue_name=venue_name,
        revision_cycle=revision_cycle,
        max_cycles=max_cycles,
        is_locked=is_locked,
    )

    shared_kwargs = dict(
        executor=getattr(critic_agent, "_executor", None),
        task_template=getattr(critic_agent, "task_template", None),
        dataset_adapter=getattr(critic_agent, "dataset_adapter", None),
    )
    auditor_a = methodologist_cls(ctx, config, **shared_kwargs)
    # Give Methodologist the filtered Critic methodological skills
    auditor_a.skills = getattr(critic_agent, "skills", None)
    auditor_b = substantive_cls(ctx, config, **shared_kwargs)

    m_budget = min(int(getattr(auditor_a, "max_tokens", 8192) or 8192), 12288)
    s_budget = min(int(getattr(auditor_b, "max_tokens", 6144) or 6144), 8192)

    from src.claude_cli_backend import resolve_claude_backend

    if resolve_claude_backend(config) == "cli":
        method_out = auditor_a.run(
            cache_prefix=m_cache,
            dynamic_suffix=m_suffix,
            max_tokens=m_budget,
        )
        subst_out = auditor_b.run(
            cache_prefix=s_cache,
            dynamic_suffix=s_suffix,
            max_tokens=s_budget,
        )
    else:
        with ThreadPoolExecutor(max_workers=2) as pool:
            fut_a = pool.submit(
                auditor_a.run,
                cache_prefix=m_cache,
                dynamic_suffix=m_suffix,
                max_tokens=m_budget,
            )
            fut_b = pool.submit(
                auditor_b.run,
                cache_prefix=s_cache,
                dynamic_suffix=s_suffix,
                max_tokens=s_budget,
            )
            method_out = fut_a.result()
            subst_out = fut_b.result()

    cascade_agents = list(critic_agent.task_template.get_agent_order())
    merged = merge_parallel_critic_reports(
        method_out,
        subst_out,
        valid_agents=cascade_agents,
        has_findings_memory=bool(findings_memory_summary),
        data_validation_passed=report.get("validation_passed") if isinstance(report, Mapping) else None,
    )
    merged["parallel_critic"]["methodologist_model"] = getattr(auditor_a, "model", "")
    merged["parallel_critic"]["substantive_model"] = getattr(auditor_b, "model", "")
    merged = critic_agent._validate_review_report(merged)

    # Persist reasoning summary and review_report.json identically to legacy Critic
    out_dir = getattr(ctx, "output_dir", None)
    if out_dir:
        os.makedirs(str(out_dir), exist_ok=True)
        reasoning_path = os.path.join(str(out_dir), "critic_reasoning.txt")
        reasoning_text = (
            "=== AUDITOR A — METHODOLOGIST ===\n"
            + (merged["parallel_critic"].get("methodologist_summary") or "(no summary)")
            + "\n\n=== AUDITOR B — SUBSTANTIVE & VENUE ===\n"
            + (merged["parallel_critic"].get("substantive_summary") or "(no summary)")
            + "\n"
        )
        with open(reasoning_path, "w", encoding="utf-8") as fh:
            fh.write(reasoning_text)

    ctx.log.append(
        {
            "timestamp": datetime.utcnow().isoformat(),
            "agent": "parallel_critic",
            "message": (
                f"Parallel Critic merged: verdict={merged['overall_verdict']}, "
                f"score={merged['overall_quality_score']}, "
                f"critical={merged['parallel_critic']['n_critical_merged']}, "
                f"major={merged['parallel_critic']['n_major_merged']}, "
                f"obligations={merged['parallel_critic']['n_obligations_merged']}"
            ),
        }
    )
    critic_agent.persist_review_report(merged)
    return merged
