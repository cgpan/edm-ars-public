"""The locked research spec is the contract between formulation and analysis.

Phase 1d section 6 triage: the psy_hsls_matheff_invariance r2 cell aborted at
the pre-Critic guard because its refined research question promised a
graded-response calibration of each item, while the locked spec's method
battery declared no such analysis. The Analyst did exactly what the spec
declared, so the run died for a promise the formulation stage added on its own.

The owner's instruction is that fixes go into the spec or the skill, not the
prose. The locked spec is authoritative: refinement may add detail, precision
and framing, but it may not commit the study to an analysis the locked spec
never declared. This module reuses the same commitment vocabulary as
pre-Critic pcc_07, so the two checks cannot drift apart.
"""
from __future__ import annotations

import json
from typing import Any

#: The commitment vocabulary lives in the pre-Critic checks (pcc_07); importing
#: it here keeps the ProblemFormulator reconciliation and pcc_07 identical.
from src.pre_critic_checks import _RQ_COMMITMENTS as RQ_COMMITMENTS


def commitment_hits(question: str) -> list[dict[str, Any]]:
    """Every analysis commitment the question text makes."""
    text = str(question or "").lower()
    hits: list[dict[str, Any]] = []
    for phrases, evidence_keys, description in RQ_COMMITMENTS:
        matched = [phrase for phrase in phrases if phrase in text]
        if not matched:
            continue
        hits.append(
            {
                "phrases": matched,
                "evidence_keys": list(evidence_keys),
                "description": description,
            }
        )
    return hits


def _haystack(*objects: Any) -> str:
    parts: list[str] = []
    for obj in objects:
        try:
            parts.append(json.dumps(obj, default=str))
        except (TypeError, ValueError):
            parts.append(str(obj))
    return "\n".join(parts).lower()


def unsupported_commitments(
    question: str,
    *allowed: Any,
) -> list[dict[str, Any]]:
    """Commitments in the question not supported by the allowed spec text.

    The allowed objects are the locked-spec objects that define what the study
    may claim (the spec itself, or its method battery / required analyses). A
    commitment is unsupported when none of its evidence keys appears anywhere
    in that text -- the same rule pcc_07 applies to results.json.
    """
    allowed_text = _haystack(*allowed)
    unsupported: list[dict[str, Any]] = []
    for hit in commitment_hits(question):
        if any(key.lower() in allowed_text for key in hit["evidence_keys"]):
            continue
        unsupported.append(hit)
    return unsupported


def reconcile_refined_research_question(
    locked_research_spec: dict[str, Any] | None,
    refined_spec: dict[str, Any] | None,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """Keep a refined spec inside the analyses the locked spec declares.

    Only the research_question field is ever replaced, and only when
    refinement added an analysis commitment the locked spec does not support:
    the locked question is the authoritative statement of the study. Every
    other refined field (design memo, concerns, ...) is kept. Returns
    (spec, record), where record is None when nothing was changed.
    """
    if not isinstance(refined_spec, dict) or not isinstance(locked_research_spec, dict):
        return refined_spec, None
    refined_question = str(refined_spec.get("research_question") or "")
    locked_question = str(locked_research_spec.get("research_question") or "")
    if not refined_question or not locked_question:
        return refined_spec, None
    if refined_question.strip() == locked_question.strip():
        return refined_spec, None

    # Allowed is the locked spec's own text plus the analyses it declares.
    battery_upper = {
        str(m).strip().upper()
        for m in (locked_research_spec.get("method_battery") or [])
        if str(m).strip()
    }
    allowed: list[Any] = [
        locked_research_spec,
        locked_research_spec.get("method_battery") or [],
        locked_research_spec.get("required_analyses") or [],
        locked_research_spec.get("analysis_plan") or [],
    ]
    if "P4" in battery_upper:
        allowed.append("p4_grm")
    violations = unsupported_commitments(refined_question, *allowed)
    if not violations:
        return refined_spec, None

    record = {
        "action": "reverted_research_question_to_locked_spec",
        "reason": (
            "the refined research question promised analyses the locked spec "
            "does not declare; the locked spec is authoritative (Phase 1d section 6)"
        ),
        "violations": violations,
        "refined_question": refined_question,
        "locked_question": locked_question,
    }
    reconciled = dict(refined_spec)
    reconciled["research_question"] = locked_question
    return reconciled, record


def write_reconciliation_record(output_dir: str, record: dict[str, Any] | None) -> str | None:
    """Persist the reconciliation evidence beside the run's other artifacts."""
    if not record or not output_dir:
        return None
    import os

    path = os.path.join(output_dir, "research_spec_reconciliation.json")
    try:
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(record, fh, indent=2, default=str)
    except OSError:
        return None
    return path
