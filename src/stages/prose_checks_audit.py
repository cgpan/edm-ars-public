"""V7 M4.4 — Deterministic AST Hygiene Audit of ``src/prose_checks.py``.

Separates fast, fail-closed structural invariants (KEEP permanently) from
accumulated legacy V6 semantic regex patches (``b66_*``–``b75_*``) and maps
each legacy semantic family to its V7 replacement (``claim_ledger.py`` +
``micro_falsifier.py``).

Per V7 safety discipline, legacy regex guards are audited and mapped here
**without retiring any active guard** until Claude Sonnet 5.5 verifies the M3
exit gate (>=80% strict falsifier-clean + calibrated All-Sonnet LSAR >= 6.00).
"""
from __future__ import annotations

import ast
import re
from pathlib import Path
from typing import Any

SCHEMA_VERSION = "v7-prose-checks-audit/1"

#: Fast, fail-closed structural checks & aggregators retained permanently.
STRUCTURAL_INVARIANT_PREFIXES: tuple[str, ...] = (
    "number_spacing_",
    "software_version_",
    "pipeline_vocabulary_",
    "repair_pipeline_vocabulary",
    "repair_empty_ranges",
    "repair_enumeration_counts",
    "repair_order_of_magnitude",
    "rule_result_findings",
    "citation_subject_",
    "repair_citation_subjects",
    "collect_sidecar_false_positives",
    "collect_release_text_findings",
    "read_release_pdf_pages",
    "environment_record",
)

#: Legacy V6 semantic regex patch batches mapped to V7 deterministic replacements.
LEGACY_BATCH_V7_REPLACEMENTS: dict[str, dict[str, str]] = {
    "b66": {
        "legacy_scope": "GRM threshold counts (k-1), survey weight claims, item descriptor wording",
        "v7_replacement": "claim_ledger._compile_psychometrics_cards + micro_falsifier (method_or_measurement_error)",
        "unit_test_coverage": "tests/test_v7_claim_ledger.py::test_class2_and_class6_psychometrics_grm_thresholds_fit_robust_mlr_max_and_dif",
    },
    "b67": {
        "legacy_scope": "RMSEA residual phrasing, CTT category distribution wording, GRM rounding",
        "v7_replacement": "claim_ledger._compile_psychometrics_cards + micro_falsifier (numeric_or_macro_mismatch)",
        "unit_test_coverage": "tests/test_v7_claim_ledger.py + tests/test_v7_micro_falsifier.py",
    },
    "b68": {
        "legacy_scope": "Orphan RQ matches, DIF uniform table column claims",
        "v7_replacement": "display_subgraph.py FROZEN DISPLAY SCHEMAS + micro_falsifier (unprinted_table_column)",
        "unit_test_coverage": "tests/test_v7_display_subgraph.py + tests/test_v7_claim_ledger.py",
    },
    "b69": {
        "legacy_scope": "Legacy psychometric/causal prose phrasing patches",
        "v7_replacement": "claim_ledger.py explicit prohibitions + micro_falsifier.py",
        "unit_test_coverage": "tests/test_v7_claim_ledger.py + tests/test_v7_micro_falsifier.py",
    },
    "b70": {
        "legacy_scope": "GRM SE tail claims, DIF R^2 extrema, invariance delta sign flips",
        "v7_replacement": "claim_ledger._compile_psychometrics_cards + micro_falsifier (direction_or_sign_flip)",
        "unit_test_coverage": "tests/test_v7_claim_ledger.py",
    },
    "b71": {
        "legacy_scope": "CFA configural misattribution, exact vs approximate fit swap, DIF vs invariance baseline",
        "v7_replacement": "claim_ledger._compile_psychometrics_cards + micro_falsifier (method_or_measurement_error)",
        "unit_test_coverage": "tests/test_v7_claim_ledger.py",
    },
    "b72": {
        "legacy_scope": "Complete-case DIF method claims, reverse-coded direction, mixed-keyed item subsets",
        "v7_replacement": "dataset_memory.py reverse_coding_maps + claim_ledger._compile_psychometrics_cards",
        "unit_test_coverage": "tests/test_v7_dataset_memory.py + tests/test_v7_claim_ledger.py",
    },
    "b73": {
        "legacy_scope": "Phase 1j smoke prose semantic regex bundle (prediction/causal/psychometrics)",
        "v7_replacement": "claim_ledger.py (all 4 families) + display_subgraph.py + micro_falsifier.py",
        "unit_test_coverage": "tests/test_v7_claim_ledger.py + tests/test_v7_display_subgraph.py",
    },
    "b74": {
        "legacy_scope": "Phase 1j smoke prose semantic regex bundle (model attribution & phrasing)",
        "v7_replacement": "claim_ledger.py + micro_falsifier.py (display_or_citation_mismatch)",
        "unit_test_coverage": "tests/test_v7_claim_ledger.py + tests/test_v7_micro_falsifier.py",
    },
    "b75": {
        "legacy_scope": "Phase 1j smoke prose semantic regex bundle (dot-key lookup & range endpoints)",
        "v7_replacement": "claim_ledger.py + micro_falsifier.py (numeric_or_macro_mismatch)",
        "unit_test_coverage": "tests/test_v7_claim_ledger.py + tests/test_v7_micro_falsifier.py",
    },
}

_BATCH_RE = re.compile(r"^_?(b6[6-9]|b7[0-9])_")


def classify_prose_check_function(name: str) -> tuple[str, str | None]:
    """Classify a top-level function in ``src/prose_checks.py``.

    Returns ``(tier, batch_tag)`` where ``tier`` is one of:
    - ``"structural_invariant"``: fast fail-closed structural guard (KEEP).
    - ``"legacy_v6_semantic_regex"``: batch ``b66``–``b79`` semantic patch (retire ONLY post-Claude M3 gate).
    - ``"shared_helper"``: internal helper used across checks.
    """
    m = _BATCH_RE.match(name)
    if m:
        return "legacy_v6_semantic_regex", m.group(1)
    if any(name.startswith(pref) for pref in STRUCTURAL_INVARIANT_PREFIXES):
        return "structural_invariant", None
    if name == "repair_reader_prose_artifacts":
        return "structural_invariant", None
    return "shared_helper", None


def audit_prose_checks(
    prose_checks_path: str | Path = "src/prose_checks.py",
    *,
    claude_m3_gate_verified: bool = False,
) -> dict[str, Any]:
    """Parse ``src/prose_checks.py`` via AST and report exact structural vs. legacy line counts."""
    path = Path(prose_checks_path)
    source = path.read_text(encoding="utf-8")
    tree = ast.parse(source)
    total_lines = len(source.splitlines())

    structural: list[dict[str, Any]] = []
    legacy_by_batch: dict[str, dict[str, Any]] = {}
    helpers: list[dict[str, Any]] = []

    for node in tree.body:
        if not isinstance(node, ast.FunctionDef):
            continue
        start = int(node.lineno)
        end = int(getattr(node, "end_lineno", start) or start)
        span = end - start + 1
        tier, batch = classify_prose_check_function(node.name)
        rec = {"name": node.name, "start_line": start, "end_line": end, "lines": span}
        if tier == "structural_invariant":
            structural.append(rec)
        elif tier == "legacy_v6_semantic_regex" and batch is not None:
            b = legacy_by_batch.setdefault(
                batch,
                {
                    "batch": batch,
                    "functions": [],
                    "total_lines": 0,
                    "v7_replacement": LEGACY_BATCH_V7_REPLACEMENTS.get(batch, {}).get(
                        "v7_replacement", "claim_ledger.py + micro_falsifier.py"
                    ),
                    "legacy_scope": LEGACY_BATCH_V7_REPLACEMENTS.get(batch, {}).get("legacy_scope", ""),
                    "unit_test_coverage": LEGACY_BATCH_V7_REPLACEMENTS.get(batch, {}).get(
                        "unit_test_coverage", ""
                    ),
                    "retirement_status": (
                        "eligible_for_retirement"
                        if claude_m3_gate_verified
                        else "held_pending_claude_m3_gate"
                    ),
                },
            )
            b["functions"].append(node.name)
            b["total_lines"] += span
        else:
            helpers.append(rec)

    structural_lines = sum(r["lines"] for r in structural)
    legacy_lines = sum(b["total_lines"] for b in legacy_by_batch.values())
    helper_lines = sum(r["lines"] for r in helpers)

    return {
        "schema_version": SCHEMA_VERSION,
        "file": str(path),
        "total_lines": total_lines,
        "claude_m3_gate_verified": bool(claude_m3_gate_verified),
        "summary": {
            "n_structural_invariants": len(structural),
            "structural_lines": structural_lines,
            "n_legacy_batches": len(legacy_by_batch),
            "n_legacy_functions": sum(len(b["functions"]) for b in legacy_by_batch.values()),
            "legacy_semantic_regex_lines": legacy_lines,
            "legacy_share_pct": round(100.0 * legacy_lines / max(total_lines, 1), 2),
            "n_shared_helpers": len(helpers),
            "shared_helper_lines": helper_lines,
        },
        "structural_invariants": structural,
        "legacy_semantic_batches": [legacy_by_batch[k] for k in sorted(legacy_by_batch)],
    }
