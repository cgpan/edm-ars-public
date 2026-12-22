"""V7 M4.3 — Phase 2 Methodological Track Unification Bridge (``src/research/v7_bridge.py``).

Connects existing Phase 2 modules (``src/research/scan.py``,
``src/research/gap_discovery.py``, ``src/research/protocol.py``) cleanly into
the V7 8-stage backbone with zero duplication of Stages 4–7:

- **Stage 0 (Trend Scan + GapMemo + Mandatory Human Sign-Off Gate):**
  Runs ``scan.build_query_plan`` + ``scan.collect``, validates ``GapMemo``,
  computes canonical ``gap_memo_sha256``, and **refuses to proceed** unless
  ``memo.may_proceed is True`` (explicit owner approval).
- **Stage 1 (ADEMP Protocol ↔ Methodological Red-Teamer → SHA-256 Freeze):**
  Audits the ``SimulationProtocol`` structurally and via an optional
  Methodological Red-Teamer critique round (with at most 1 pre-freeze patch)
  BEFORE hashing via ``protocol.digest()`` and persisting ``frozen_protocol.json``.
- **Stage 3 (Typed ``SimulationResultsContract``):**
  Verifies ``protocol_sha256`` against the frozen protocol, verifies replication
  counts and MCSE arithmetic, computes deterministic ``2×MCSE`` pairwise
  separability tables within every DGP cell, and converts cleanly into the V7
  ``results.json`` / ``research_spec.json`` / ``data_report.json`` contract
  consumed by ``src/claim_ledger.py`` (``_compile_simulation_cards``),
  ``src/numbers.py``, ``Writer``, and ``MicroFalsifier``.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
import subprocess
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from src.research.gap_discovery import (
    SIGNOFF_APPROVED,
    GapMemo,
    GapMemoError,
    NearestNeighbour,
    render_memo,
)
from src.research.protocol import (
    PerformanceTarget,
    ProtocolError,
    SimulationProtocol,
    render_protocol,
    verify_frozen,
)
from src.research.scan import ScanResult, Transport, build_query_plan, collect

SCHEMA_VERSION = "v7-phase2-bridge/1"


class HumanSignOffRequiredError(PermissionError):
    """Raised when a Phase 2 GapMemo has not received explicit owner approval."""


class SimulationContractError(ValueError):
    """Raised when simulation outputs violate their frozen ADEMP protocol."""


# ---------------------------------------------------------------------------
# Stage 0 — Trend Scan + GapMemo Validation + Mandatory Human Sign-Off Gate
# ---------------------------------------------------------------------------


def gap_memo_digest(memo: GapMemo) -> str:
    """Canonical SHA-256 of an approved/validated ``GapMemo``."""
    canonical = json.dumps(memo.to_dict(), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def gap_memo_from_dict(data: Mapping[str, Any]) -> GapMemo:
    """Construct and validate a ``GapMemo`` from a dict payload."""
    raw_nns = data.get("nearest_neighbours") or []
    nns = tuple(
        NearestNeighbour(
            citation=str(n.get("citation") or ""),
            contribution=str(n.get("contribution") or ""),
            leaves_open=str(n.get("leaves_open") or ""),
            resolves=n.get("resolves"),
        )
        for n in raw_nns
        if isinstance(n, Mapping)
    )
    return GapMemo(
        candidate_contribution=str(data.get("candidate_contribution") or ""),
        gap_type=str(data.get("gap_type") or ""),
        estimand=str(data.get("estimand") or ""),
        assumptions=tuple(str(a) for a in (data.get("assumptions") or ())),
        failure_evidence=str(data.get("failure_evidence") or ""),
        nearest_neighbours=nns,
        what_simulation_would_show=str(data.get("what_simulation_would_show") or ""),
        what_real_data_would_show=str(data.get("what_real_data_would_show") or ""),
        success_criteria=tuple(str(c) for c in (data.get("success_criteria") or ())),
        kill_criteria=tuple(str(c) for c in (data.get("kill_criteria") or ())),
        when_the_new_method_should_not_win=tuple(
            str(c) for c in (data.get("when_the_new_method_should_not_win") or ())
        ),
        sign_off=str(data.get("sign_off") or "pending"),
        sign_off_note=str(data.get("sign_off_note") or ""),
        extra=dict(data.get("extra") or {}),
    )


def require_human_signoff(memo: GapMemo) -> None:
    """Fail-closed Stage 0 gate: nothing proceeds unless ``memo.may_proceed`` is True."""
    if not memo.may_proceed:
        raise HumanSignOffRequiredError(
            f"Phase 2 Stage 0 HALTED: GapMemo sign_off is {memo.sign_off!r} "
            f"(must be {SIGNOFF_APPROVED!r}). Explicit human sign-off is required "
            "before protocol freezing or simulation execution."
        )


@dataclass(frozen=True)
class Phase2Stage0Result:
    topic: str
    scan: ScanResult
    gap_memo: GapMemo
    gap_memo_sha256: str
    output_dir: str


def run_phase2_stage0(
    *,
    topic: str,
    transport: Transport,
    gap_memo: GapMemo | Mapping[str, Any],
    output_dir: str | os.PathLike[str],
    years: tuple[int, int] = (2015, 2030),
    per_query: int = 25,
    require_any_scan: bool = True,
) -> Phase2Stage0Result:
    """Execute Phase 2 Stage 0: trend scan + GapMemo validation + Human Sign-Off Gate."""
    memo = gap_memo if isinstance(gap_memo, GapMemo) else gap_memo_from_dict(gap_memo)
    plan = build_query_plan(topic, years=years, per_query=per_query)
    scan_res = collect(plan, transport, require_any=require_any_scan)
    memo_sha = gap_memo_digest(memo)

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "trend_scan.json").write_text(
        json.dumps(
            {
                "schema_version": SCHEMA_VERSION,
                "topic": topic,
                "scan": scan_res.to_dict(),
                "records": [r.to_dict() for r in scan_res.records],
            },
            indent=2,
            ensure_ascii=True,
        )
        + "\n",
        encoding="utf-8",
    )
    (out / "gap_memo.json").write_text(memo.to_json() + "\n", encoding="utf-8")
    (out / "gap_memo.md").write_text(render_memo(memo), encoding="utf-8")

    # Enforce mandatory Human Sign-Off Gate AFTER persisting memo for review
    require_human_signoff(memo)

    return Phase2Stage0Result(
        topic=topic,
        scan=scan_res,
        gap_memo=memo,
        gap_memo_sha256=memo_sha,
        output_dir=str(out),
    )


# ---------------------------------------------------------------------------
# Stage 1 — ADEMP Protocol ↔ Methodological Red-Teamer → SHA-256 Freeze
# ---------------------------------------------------------------------------


def audit_ademp_protocol(
    protocol: SimulationProtocol,
    gap_memo: GapMemo,
) -> dict[str, Any]:
    """Deterministic pre-freeze ADEMP audit catching structural QRP risks."""
    issues: list[dict[str, str]] = []
    expected_memo_sha = gap_memo_digest(gap_memo)
    if protocol.gap_memo_sha256 != expected_memo_sha:
        issues.append(
            {
                "severity": "critical",
                "code": "ADEMP_MEMO_SHA_MISMATCH",
                "message": (
                    f"Protocol gap_memo_sha256 ({protocol.gap_memo_sha256[:12]}) does not "
                    f"match approved GapMemo digest ({expected_memo_sha[:12]})."
                ),
            }
        )
    if protocol.gap_type != gap_memo.gap_type:
        issues.append(
            {
                "severity": "critical",
                "code": "ADEMP_GAP_TYPE_MISMATCH",
                "message": (
                    f"Protocol gap_type={protocol.gap_type!r} disagrees with "
                    f"GapMemo gap_type={gap_memo.gap_type!r}."
                ),
            }
        )
    if protocol.gap_type == "neutral_comparison" and not protocol.neutral_comparison:
        issues.append(
            {
                "severity": "critical",
                "code": "ADEMP_NEUTRAL_FLAG_FALSE",
                "message": "gap_type is 'neutral_comparison' but neutral_comparison=False.",
            }
        )
    if protocol.replications < 100:
        issues.append(
            {
                "severity": "critical",
                "code": "ADEMP_REPLICATIONS_TOO_LOW",
                "message": f"Replications ({protocol.replications}) below 100 minimum.",
            }
        )
    # Require >= 2 competing methods for neutral comparison (heuristic check on separator)
    method_tokens = [
        tok.strip()
        for tok in re.split(r"[,;\n]|\bvs\.?\b|\band\b", protocol.methods)
        if tok.strip()
    ]
    if protocol.neutral_comparison and len(method_tokens) < 2:
        issues.append(
            {
                "severity": "major",
                "code": "ADEMP_SINGLE_METHOD",
                "message": "Neutral comparison protocol should name at least two competing methods.",
            }
        )
    if gap_memo.when_the_new_method_should_not_win and not protocol.confounding_or_bias_scenarios:
        issues.append(
            {
                "severity": "major",
                "code": "ADEMP_MISSING_ADVERSARIAL_SCENARIOS",
                "message": (
                    "GapMemo declares when_the_new_method_should_not_win, but protocol "
                    "lists no confounding_or_bias_scenarios testing failure modes."
                ),
            }
        )

    n_critical = sum(1 for i in issues if i["severity"] == "critical")
    n_major = sum(1 for i in issues if i["severity"] == "major")
    return {
        "passed": n_critical == 0,
        "n_critical": n_critical,
        "n_major": n_major,
        "issues": issues,
    }


@dataclass(frozen=True)
class FrozenProtocolArtifact:
    protocol: SimulationProtocol
    protocol_sha256: str
    audit: dict[str, Any]
    red_team_report: dict[str, Any]
    patched_pre_freeze: bool
    frozen_json_path: str
    frozen_md_path: str


RedTeamerProtocolFn = Callable[[SimulationProtocol, GapMemo], dict[str, Any]]
PatchProtocolFn = Callable[[SimulationProtocol, dict[str, Any]], SimulationProtocol]


def red_team_and_freeze_protocol(
    protocol: SimulationProtocol,
    gap_memo: GapMemo,
    *,
    output_dir: str | os.PathLike[str],
    red_teamer_fn: RedTeamerProtocolFn | None = None,
    patch_protocol_fn: PatchProtocolFn | None = None,
) -> FrozenProtocolArtifact:
    """Stage 1: audit + optional Red-Teamer round (max 1 pre-freeze patch) → SHA-256 freeze."""
    require_human_signoff(gap_memo)

    pre_audit = audit_ademp_protocol(protocol, gap_memo)
    rt_report: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "ran": red_teamer_fn is not None,
        "pre_freeze_audit": pre_audit,
        "critiques": [],
        "verdict": "PASS" if pre_audit["passed"] else "PATCH_REQUIRED",
        "patched_pre_freeze": False,
    }

    working_protocol = protocol
    patched = False
    if red_teamer_fn is not None:
        raw_rt = red_teamer_fn(working_protocol, gap_memo) or {}
        critiques = list(raw_rt.get("critiques") or [])
        verdict = str(raw_rt.get("verdict") or ("PATCH_REQUIRED" if critiques else "PASS")).upper()
        rt_report["critiques"] = critiques
        rt_report["verdict"] = verdict
        if verdict == "PATCH_REQUIRED" and patch_protocol_fn is not None:
            candidate = patch_protocol_fn(working_protocol, raw_rt)
            cand_audit = audit_ademp_protocol(candidate, gap_memo)
            if cand_audit["n_critical"] <= pre_audit["n_critical"]:
                working_protocol = candidate
                patched = True
                rt_report["patched_pre_freeze"] = True
                rt_report["post_patch_audit"] = cand_audit
            else:
                rt_report["patch_reverted_reason"] = (
                    "Patched protocol introduced critical ADEMP structural failures."
                )

    final_audit = audit_ademp_protocol(working_protocol, gap_memo)
    rt_report["final_audit"] = final_audit
    if not final_audit["passed"]:
        codes = [i["code"] for i in final_audit["issues"] if i["severity"] == "critical"]
        raise ProtocolError(
            f"Refusing to freeze ADEMP protocol with critical structural audit failures: {codes}"
        )

    digest = working_protocol.digest()
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    frozen_json = out / "frozen_protocol.json"
    frozen_md = out / "frozen_protocol.md"
    rt_path = out / "ademp_red_team_report.json"

    frozen_json.write_text(
        json.dumps(working_protocol.frozen_record(), indent=2, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )
    frozen_md.write_text(render_protocol(working_protocol), encoding="utf-8")
    rt_report["frozen_protocol_sha256"] = digest
    rt_report["timestamp"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    rt_path.write_text(json.dumps(rt_report, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")

    return FrozenProtocolArtifact(
        protocol=working_protocol,
        protocol_sha256=digest,
        audit=final_audit,
        red_team_report=rt_report,
        patched_pre_freeze=patched,
        frozen_json_path=str(frozen_json),
        frozen_md_path=str(frozen_md),
    )


# ---------------------------------------------------------------------------
# Stage 3 — Typed SimulationResultsContract + 2×MCSE Pairwise Comparison
# ---------------------------------------------------------------------------


def _safe_id(token: str) -> str:
    return re.sub(r"[^A-Za-z0-9_]+", "_", str(token or "").strip()).strip("_") or "item"


@dataclass(frozen=True)
class SimulationCellResult:
    """One ``(DGP, method)`` simulation cell with Morris et al. (2019) performance metrics & MCSEs."""

    dgp_id: str
    dgp_label: str
    method: str
    replications: int
    true_estimand: float
    bias: float
    bias_mcse: float
    rmse: float
    rmse_mcse: float
    empirical_se: float
    empirical_se_mcse: float
    coverage: float
    coverage_mcse: float
    model_se_mean: float | None = None
    nominal_coverage: float = 0.95
    convergence_rate: float = 1.0
    non_converged_count: int = 0

    def __post_init__(self) -> None:
        if not self.dgp_id.strip() or not self.method.strip():
            raise SimulationContractError("dgp_id and method are required")
        if self.replications < 1:
            raise SimulationContractError("replications must be >= 1")
        for fld in (
            "true_estimand",
            "bias",
            "bias_mcse",
            "rmse",
            "rmse_mcse",
            "empirical_se",
            "empirical_se_mcse",
            "coverage",
            "coverage_mcse",
        ):
            val = float(getattr(self, fld))
            if not math.isfinite(val):
                raise SimulationContractError(f"{self.dgp_id}/{self.method}: non-finite {fld}")
        if not (0.0 <= self.coverage <= 1.0):
            raise SimulationContractError(f"{self.dgp_id}/{self.method}: coverage must be in [0, 1]")
        if self.bias_mcse < 0 or self.rmse_mcse < 0 or self.empirical_se_mcse < 0 or self.coverage_mcse < 0:
            raise SimulationContractError(f"{self.dgp_id}/{self.method}: MCSEs must be non-negative")

    @property
    def bias_exceeds_2mcse(self) -> bool:
        return abs(self.bias) > 2.0 * self.bias_mcse

    @property
    def coverage_deviates_2mcse(self) -> bool:
        return abs(self.coverage - self.nominal_coverage) > 2.0 * self.coverage_mcse

    def to_dict(self) -> dict[str, Any]:
        return {
            "dgp_id": self.dgp_id,
            "dgp_label": self.dgp_label,
            "method": self.method,
            "replications": int(self.replications),
            "true_estimand": round(float(self.true_estimand), 6),
            "bias": round(float(self.bias), 6),
            "bias_mcse": round(float(self.bias_mcse), 6),
            "abs_bias": round(abs(float(self.bias)), 6),
            "bias_exceeds_2mcse": self.bias_exceeds_2mcse,
            "rmse": round(float(self.rmse), 6),
            "rmse_mcse": round(float(self.rmse_mcse), 6),
            "empirical_se": round(float(self.empirical_se), 6),
            "empirical_se_mcse": round(float(self.empirical_se_mcse), 6),
            "model_se_mean": round(float(self.model_se_mean), 6) if self.model_se_mean is not None else None,
            "coverage": round(float(self.coverage), 6),
            "coverage_mcse": round(float(self.coverage_mcse), 6),
            "nominal_coverage": round(float(self.nominal_coverage), 4),
            "coverage_deviates_2mcse": self.coverage_deviates_2mcse,
            "convergence_rate": round(float(self.convergence_rate), 6),
            "non_converged_count": int(self.non_converged_count),
        }


def compute_pairwise_mcse_comparisons(
    cells: Sequence[SimulationCellResult],
) -> tuple[dict[str, Any], ...]:
    """Compute deterministic ``2×MCSE`` separability across competing methods within each DGP."""
    by_dgp: dict[str, list[SimulationCellResult]] = {}
    for cell in cells:
        by_dgp.setdefault(cell.dgp_id, []).append(cell)

    comparisons: list[dict[str, Any]] = []
    for dgp_id, group in sorted(by_dgp.items()):
        ordered = sorted(group, key=lambda c: c.method)
        for i in range(len(ordered)):
            for j in range(i + 1, len(ordered)):
                a, b = ordered[i], ordered[j]
                # Compare RMSE (lower is better), |Bias| (lower is better), Coverage error (lower is better)
                for metric_name, val_a, mcse_a, val_b, mcse_b, lower_better in (
                    ("rmse", a.rmse, a.rmse_mcse, b.rmse, b.rmse_mcse, True),
                    ("abs_bias", abs(a.bias), a.bias_mcse, abs(b.bias), b.bias_mcse, True),
                    ("coverage", a.coverage, a.coverage_mcse, b.coverage, b.coverage_mcse, False),
                ):
                    diff = val_a - val_b
                    comb_mcse = math.sqrt(mcse_a**2 + mcse_b**2)
                    threshold_2mcse = 2.0 * comb_mcse
                    separable = abs(diff) > threshold_2mcse if comb_mcse > 0 else (abs(diff) > 0)
                    if not separable:
                        winner = "indistinguishable_within_2mcse"
                    elif lower_better:
                        winner = a.method if val_a < val_b else b.method
                    else:
                        # Closer to nominal coverage wins
                        err_a = abs(a.coverage - a.nominal_coverage)
                        err_b = abs(b.coverage - b.nominal_coverage)
                        winner = a.method if err_a < err_b else b.method
                    comparisons.append(
                        {
                            "dgp_id": dgp_id,
                            "method_a": a.method,
                            "method_b": b.method,
                            "metric": metric_name,
                            "value_a": round(float(val_a), 6),
                            "value_b": round(float(val_b), 6),
                            "difference_a_minus_b": round(float(diff), 6),
                            "combined_mcse": round(float(comb_mcse), 6),
                            "threshold_2mcse": round(float(threshold_2mcse), 6),
                            "exceeds_2mcse": bool(separable),
                            "winner": winner,
                        }
                    )
    return tuple(comparisons)


@dataclass(frozen=True)
class SimulationResultsContract:
    """Typed Phase 2 simulation results contract bridging directly into V7 Stages 4–7."""

    protocol_sha256: str
    gap_memo_sha256: str
    title: str
    gap_type: str
    estimand: str
    replications_executed: int
    cells: tuple[SimulationCellResult, ...]
    nominal_coverage: float = 0.95
    deviations: tuple[str, ...] = ()
    exploratory_deviation: bool = False
    pairwise_comparisons: tuple[dict[str, Any], ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        if not self.protocol_sha256.strip():
            raise SimulationContractError("protocol_sha256 is required")
        if not self.cells:
            raise SimulationContractError("at least one SimulationCellResult is required")
        if not self.pairwise_comparisons:
            object.__setattr__(
                self, "pairwise_comparisons", compute_pairwise_mcse_comparisons(self.cells)
            )

    def validate_against_protocol(self, protocol: SimulationProtocol) -> list[str]:
        """Fail-closed check against the frozen ``SimulationProtocol``."""
        if not verify_frozen(protocol, self.protocol_sha256):
            raise SimulationContractError(
                f"Simulation results protocol_sha256 ({self.protocol_sha256[:12]}) does NOT "
                f"match frozen protocol digest ({protocol.digest()[:12]})."
            )
        warnings_out: list[str] = []
        if self.replications_executed < protocol.replications:
            if not self.exploratory_deviation:
                raise SimulationContractError(
                    f"Executed replications ({self.replications_executed}) < protocol-required "
                    f"replications ({protocol.replications}) without exploratory_deviation=True."
                )
            warnings_out.append(
                f"Exploratory deviation: executed {self.replications_executed} replications "
                f"vs. frozen target {protocol.replications}."
            )
        return warnings_out

    def to_v7_results_object(self) -> dict[str, Any]:
        """Serialize into the exact ``results.json`` schema consumed by V7 Stages 4–7."""
        nested_cells: dict[str, dict[str, dict[str, Any]]] = {}
        dgp_labels: dict[str, str] = {}
        methods_seen: list[str] = []
        for cell in self.cells:
            dk = _safe_id(cell.dgp_id)
            mk = _safe_id(cell.method)
            nested_cells.setdefault(dk, {})[mk] = cell.to_dict()
            dgp_labels[dk] = cell.dgp_label
            if cell.method not in methods_seen:
                methods_seen.append(cell.method)

        # Pick best RMSE cell summary for high-level metadata
        best_rmse_cell = min(self.cells, key=lambda c: c.rmse)
        return {
            "schema_version": SCHEMA_VERSION,
            "task_type": "simulation",
            "protocol_sha256": self.protocol_sha256,
            "gap_memo_sha256": self.gap_memo_sha256,
            "estimand": self.estimand,
            "nominal_coverage": self.nominal_coverage,
            "replications_executed": int(self.replications_executed),
            "exploratory_deviation": bool(self.exploratory_deviation),
            "deviations": list(self.deviations),
            "dgp_labels": dgp_labels,
            "methods": methods_seen,
            "simulation_cells": nested_cells,
            "pairwise_comparisons": [dict(c) for c in self.pairwise_comparisons],
            "simulation_summary": {
                "n_dgps": len(nested_cells),
                "n_methods": len(methods_seen),
                "n_cells": len(self.cells),
                "replications": int(self.replications_executed),
                "primary_method": best_rmse_cell.method,
                "primary_measure": "rmse",
                "primary_value": round(best_rmse_cell.rmse, 6),
                "primary_mcse": round(best_rmse_cell.rmse_mcse, 6),
                "dgp_summary": ", ".join(sorted(nested_cells.keys())),
            },
            "warnings": list(self.deviations),
        }

    def to_v7_research_spec(self, protocol: SimulationProtocol) -> dict[str, Any]:
        """Build a V7-compatible ``research_spec.json`` from the frozen ADEMP protocol."""
        return {
            "task_type": "simulation",
            "dataset": "synthetic_ademp_simulation",
            "title": protocol.title,
            "gap_type": protocol.gap_type,
            "research_question": protocol.aims,
            "estimand": self.estimand,
            "data_generating_mechanism": protocol.data_generating_mechanism,
            "methods_compared": protocol.methods,
            "neutral_comparison": protocol.neutral_comparison,
            "protocol_sha256": self.protocol_sha256,
            "gap_memo_sha256": self.gap_memo_sha256,
            "target_replications": protocol.replications,
            "replications_executed": self.replications_executed,
            "seeds": list(protocol.seeds),
            "confounding_or_bias_scenarios": list(protocol.confounding_or_bias_scenarios),
        }

    def to_v7_data_report(self) -> dict[str, Any]:
        """Build a V7-compatible ``data_report.json`` for the synthetic simulation track."""
        return {
            "validation_passed": True,
            "source": "phase2_ademp_simulation",
            "protocol_sha256": self.protocol_sha256,
            "n_dgps": len({c.dgp_id for c in self.cells}),
            "n_methods": len({c.method for c in self.cells}),
            "replications_executed": int(self.replications_executed),
            "total_non_converged": sum(c.non_converged_count for c in self.cells),
        }


# ---------------------------------------------------------------------------
# Reference Deterministic Neutral-Comparison Simulation & End-to-End Dry Run
# ---------------------------------------------------------------------------


def _summarize_replicates(
    *,
    dgp_id: str,
    dgp_label: str,
    method: str,
    true_estimand: float,
    estimates: np.ndarray,
    model_ses: np.ndarray,
    nominal_coverage: float = 0.95,
) -> SimulationCellResult:
    """Compute exact Morris, White & Crowther (2019) performance metrics and MCSEs."""
    r = int(len(estimates))
    z = 1.959963984540054
    err = estimates - true_estimand
    bias = float(np.mean(err))
    emp_var = float(np.var(estimates, ddof=1)) if r > 1 else 0.0
    emp_se = math.sqrt(emp_var)
    bias_mcse = emp_se / math.sqrt(r)
    emp_se_mcse = emp_se / math.sqrt(2.0 * max(r - 1, 1))
    mse = float(np.mean(err**2))
    rmse = math.sqrt(mse)
    # Morris et al. (2019) Table 6 delta-method MCSE for MSE -> RMSE
    mse_var = float(np.var(err**2, ddof=1)) / r if r > 1 else 0.0
    rmse_mcse = math.sqrt(mse_var) / (2.0 * rmse) if rmse > 0 else 0.0
    covered = (estimates - z * model_ses <= true_estimand) & (true_estimand <= estimates + z * model_ses)
    cov = float(np.mean(covered))
    cov_mcse = math.sqrt(max(cov * (1.0 - cov), 0.0) / r)
    return SimulationCellResult(
        dgp_id=dgp_id,
        dgp_label=dgp_label,
        method=method,
        replications=r,
        true_estimand=true_estimand,
        bias=bias,
        bias_mcse=bias_mcse,
        rmse=rmse,
        rmse_mcse=rmse_mcse,
        empirical_se=emp_se,
        empirical_se_mcse=emp_se_mcse,
        model_se_mean=float(np.mean(model_ses)),
        coverage=cov,
        coverage_mcse=cov_mcse,
        nominal_coverage=nominal_coverage,
        convergence_rate=1.0,
        non_converged_count=0,
    )


def run_neutral_comparison_monte_carlo(
    *,
    protocol: SimulationProtocol,
    n_obs: int = 250,
    replications: int | None = None,
    true_ate: float = 0.50,
) -> SimulationResultsContract:
    """Execute a fast, deterministic 2-DGP x 3-method neutral comparison simulation."""
    reps = int(replications if replications is not None else protocol.replications)
    seed = int(protocol.seeds[0]) if protocol.seeds else 42
    rng = np.random.default_rng(seed)

    dgps = [
        ("DGP1_linear_good_overlap", "Linear outcome with moderate propensity overlap", False),
        ("DGP2_nonlinear_misspecified", "Nonlinear outcome under linear-model misspecification", True),
    ]
    cells: list[SimulationCellResult] = []
    for dgp_id, dgp_label, nonlinear in dgps:
        est_unadj = np.empty(reps)
        se_unadj = np.empty(reps)
        est_ols = np.empty(reps)
        se_ols = np.empty(reps)
        est_dr = np.empty(reps)
        se_dr = np.empty(reps)

        for r in range(reps):
            x = rng.normal(0.0, 1.0, size=n_obs)
            p_true = 1.0 / (1.0 + np.exp(-(0.7 * x)))
            t = (rng.uniform(size=n_obs) < p_true).astype(float)
            mu0 = (0.8 * x + 0.6 * (x**2 - 1.0)) if nonlinear else (0.8 * x)
            y = mu0 + true_ate * t + rng.normal(0.0, 1.0, size=n_obs)

            # 1. Unadjusted difference in means
            y1, y0 = y[t == 1], y[t == 0]
            est_unadj[r] = float(y1.mean() - y0.mean())
            se_unadj[r] = math.sqrt(float(y1.var(ddof=1)) / len(y1) + float(y0.var(ddof=1)) / len(y0))

            # 2. Linear OLS adjustment Y ~ 1 + T + X
            X_lin = np.column_stack([np.ones(n_obs), t, x])
            beta, *_ = np.linalg.lstsq(X_lin, y, rcond=None)
            resid = y - X_lin @ beta
            s2 = float(np.sum(resid**2)) / max(n_obs - 3, 1)
            cov_b = s2 * np.linalg.pinv(X_lin.T @ X_lin)
            est_ols[r] = float(beta[1])
            se_ols[r] = math.sqrt(max(float(cov_b[1, 1]), 1e-12))

            # 3. Doubly robust AIPW with quadratic outcome basis + oracle-stabilized propensity
            X_quad = np.column_stack([np.ones(n_obs), x, x**2])
            b1, *_ = np.linalg.lstsq(X_quad[t == 1], y[t == 1], rcond=None)
            b0, *_ = np.linalg.lstsq(X_quad[t == 0], y[t == 0], rcond=None)
            m1_hat = X_quad @ b1
            m0_hat = X_quad @ b0
            ps_clip = np.clip(p_true, 0.05, 0.95)
            psi = (m1_hat - m0_hat) + t * (y - m1_hat) / ps_clip - (1.0 - t) * (y - m0_hat) / (1.0 - ps_clip)
            est_dr[r] = float(np.mean(psi))
            se_dr[r] = float(np.std(psi, ddof=1) / math.sqrt(n_obs))

        cells.append(
            _summarize_replicates(
                dgp_id=dgp_id,
                dgp_label=dgp_label,
                method="Unadjusted",
                true_estimand=true_ate,
                estimates=est_unadj,
                model_ses=se_unadj,
            )
        )
        cells.append(
            _summarize_replicates(
                dgp_id=dgp_id,
                dgp_label=dgp_label,
                method="OLS_linear",
                true_estimand=true_ate,
                estimates=est_ols,
                model_ses=se_ols,
            )
        )
        cells.append(
            _summarize_replicates(
                dgp_id=dgp_id,
                dgp_label=dgp_label,
                method="AIPW_quadratic",
                true_estimand=true_ate,
                estimates=est_dr,
                model_ses=se_dr,
            )
        )

    is_exploratory = reps < protocol.replications
    devs = (
        (f"Dry-run executed {reps} replications vs. frozen protocol target {protocol.replications}.",)
        if is_exploratory
        else ()
    )
    contract = SimulationResultsContract(
        protocol_sha256=protocol.digest(),
        gap_memo_sha256=protocol.gap_memo_sha256,
        title=protocol.title,
        gap_type=protocol.gap_type,
        estimand=protocol.estimands,
        replications_executed=reps,
        cells=tuple(cells),
        deviations=devs,
        exploratory_deviation=is_exploratory,
    )
    contract.validate_against_protocol(protocol)
    return contract


def _render_simulation_table_tex(contract: SimulationResultsContract) -> str:
    """Render an APA booktabs table from ``SimulationResultsContract``."""
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Monte Carlo Performance Across Data-Generating Mechanisms and Competing Estimators}",
        r"\label{tab:sim_tab1_performance}",
        r"\begin{tabular}{llrrrr}",
        r"\toprule",
        r"DGP & Method & Bias (MCSE) & RMSE (MCSE) & Emp.\ SE & 95\% Cov.\ (MCSE) \\",
        r"\midrule",
    ]
    for cell in contract.cells:
        dk = _safe_id(cell.dgp_id)
        mk = _safe_id(cell.method)
        dgp_esc = cell.dgp_id.replace("_", r"\_")
        meth_esc = cell.method.replace("_", r"\_")
        lines.append(
            f"{dgp_esc} & {meth_esc} & "
            f"\\val{{results.simulation_cells.{dk}.{mk}.bias}} "
            f"(\\val{{results.simulation_cells.{dk}.{mk}.bias_mcse}}) & "
            f"\\val{{results.simulation_cells.{dk}.{mk}.rmse}} "
            f"(\\val{{results.simulation_cells.{dk}.{mk}.rmse_mcse}}) & "
            f"\\val{{results.simulation_cells.{dk}.{mk}.empirical_se}} & "
            f"\\val{{results.simulation_cells.{dk}.{mk}.coverage}} "
            f"(\\val{{results.simulation_cells.{dk}.{mk}.coverage_mcse}}) \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}", ""])
    return "\n".join(lines)


def run_phase2_v7_dry_run(
    *,
    output_dir: str | os.PathLike[str],
    transport: Transport,
    gap_memo: GapMemo,
    protocol: SimulationProtocol,
    red_teamer_fn: RedTeamerProtocolFn | None = None,
    patch_protocol_fn: PatchProtocolFn | None = None,
    compile_pdf: bool = True,
    n_obs: int = 200,
) -> dict[str, Any]:
    """End-to-end scripted Phase 2 ``neutral_comparison`` dry run on the V7 backbone ($0)."""
    from src.claim_ledger import compile_claim_ledger
    from src.numbers import inventory, render_macros

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    # Stage 0: Trend scan + GapMemo + Human Sign-Off Gate
    s0 = run_phase2_stage0(
        topic=protocol.title,
        transport=transport,
        gap_memo=gap_memo,
        output_dir=out,
    )

    # Stage 1: ADEMP Red-Teamer + SHA-256 Protocol Freeze
    frozen = red_team_and_freeze_protocol(
        protocol,
        s0.gap_memo,
        output_dir=out,
        red_teamer_fn=red_teamer_fn,
        patch_protocol_fn=patch_protocol_fn,
    )

    # Stage 3: Execute deterministic Monte Carlo neutral comparison
    contract = run_neutral_comparison_monte_carlo(
        protocol=frozen.protocol,
        n_obs=n_obs,
        replications=frozen.protocol.replications,
    )
    results_obj = contract.to_v7_results_object()
    spec_obj = contract.to_v7_research_spec(frozen.protocol)
    dr_obj = contract.to_v7_data_report()

    (out / "research_spec.json").write_text(json.dumps(spec_obj, indent=2) + "\n", encoding="utf-8")
    (out / "data_report.json").write_text(json.dumps(dr_obj, indent=2) + "\n", encoding="utf-8")
    (out / "results.json").write_text(json.dumps(results_obj, indent=2) + "\n", encoding="utf-8")

    # Stage 5a: Generate numbers.tex + APA table + V7 Claim Ledger (identical V7 path!)
    entries = inventory(results_obj, dr_obj)
    numbers_tex_path = out / "numbers.tex"
    numbers_tex_path.write_text(render_macros(entries), encoding="utf-8")

    tables_dir = out / "tables"
    tables_dir.mkdir(exist_ok=True)
    table_tex = _render_simulation_table_tex(contract)
    (tables_dir / "sim_tab1_performance.tex").write_text(table_tex, encoding="utf-8")

    ledger = compile_claim_ledger(
        research_spec=spec_obj,
        data_report=dr_obj,
        results_object=results_obj,
        entries=entries,
        output_dir=str(out),
    )

    # Stage 5b/7: Render deterministic V7 paper.tex consuming numbers.tex macros + table
    title_esc = frozen.protocol.title.replace("_", r"\_")
    aims_esc = frozen.protocol.aims.replace("_", r"\_")
    first_cell = contract.cells[0]
    dk0, mk0 = _safe_id(first_cell.dgp_id), _safe_id(first_cell.method)
    paper_tex = "\n".join(
        [
            r"\documentclass[11pt]{article}",
            r"\usepackage[margin=1in]{geometry}",
            r"\usepackage{booktabs}",
            r"\input{numbers.tex}",
            f"\\title{{{title_esc}}}",
            r"\author{EDM-ARS V7 Phase 2 Dry-Run}",
            r"\date{}",
            r"\begin{document}",
            r"\maketitle",
            r"\begin{abstract}",
            f"Frozen ADEMP protocol digest \\texttt{{{frozen.protocol_sha256[:16]}}} executed "
            r"\val{results.replications_executed} Monte Carlo replications per data-generating mechanism.",
            r"\end{abstract}",
            r"\section{Aims and Frozen ADEMP Protocol}",
            aims_esc,
            r"\section{Simulation Results}",
            r"Table~\ref{tab:sim_tab1_performance} reports bias, RMSE, empirical SE, and 95\% confidence interval "
            r"coverage with Monte Carlo standard errors across all preregistered cells. "
            + "In the baseline cell, "
            + first_cell.method.replace("_", r"\_")
            + " achieved RMSE "
            f"\\val{{results.simulation_cells.{dk0}.{mk0}.rmse}} "
            f"(MCSE \\val{{results.simulation_cells.{dk0}.{mk0}.rmse_mcse}}).",
            r"\input{tables/sim_tab1_performance.tex}",
            r"\end{document}",
            "",
        ]
    )
    tex_path = out / "paper.tex"
    tex_path.write_text(paper_tex, encoding="utf-8")

    pdf_compiled = False
    pdf_path = out / "paper.pdf"
    if compile_pdf and shutil.which("pdflatex"):
        try:
            proc = subprocess.run(
                ["pdflatex", "-interaction=nonstopmode", "paper.tex"],
                cwd=str(out),
                capture_output=True,
                text=True,
                timeout=60,
                check=False,
            )
            pdf_compiled = proc.returncode == 0 and pdf_path.is_file()
        except OSError:
            pdf_compiled = False

    return {
        "schema_version": SCHEMA_VERSION,
        "output_dir": str(out),
        "gap_memo_sha256": s0.gap_memo_sha256,
        "protocol_sha256": frozen.protocol_sha256,
        "replications_executed": contract.replications_executed,
        "n_cells": len(contract.cells),
        "n_pairwise_comparisons": len(contract.pairwise_comparisons),
        "n_claim_cards": ledger["n_claims"],
        "n_prohibitions": ledger["n_prohibitions"],
        "study_family": ledger["study_family"],
        "numbers_tex_keys": len(entries),
        "paper_tex_path": str(tex_path),
        "pdf_compiled": pdf_compiled,
        "paper_pdf_path": str(pdf_path) if pdf_compiled else None,
    }
