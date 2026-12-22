"""QMARS Version 11 (`v11.0.0`) Milestone M1: Pre-Freeze Feasibility Micro-Benchmarker
& Deterministic Python AST Protocol-to-Code Fidelity Gate (`$0.00` API spend).

Addresses Post-V10 Bottleneck B1 (`mathematical_and_algorithmic_fidelity` = `5.6--6.8` across
V10 methodological papers):
  1. `prefreeze_micro_benchmark`: runs a fast `R_probe = 8` timing probe *before* freezing
     `SimulationProtocol`, projecting multi-core runtime at confirmatory `R` (`1,900+`) and
     reconciling infeasible arms or excessive cell counts *prior* to cryptographic lock-in.
  2. `verify_protocol_code_ast_fidelity`: parses `generated_sim.py` via Python `ast` and compares
     `frozen_protocol.json` against `results.json` to detect silent post-freeze cell truncation
     (e.g., executing 18 of 54 frozen scenarios), dropped arms, or closed-form shortcuts
     substituting for promised REML / Kenward-Roger / bootstrap / CRAN estimators.
"""
from __future__ import annotations

import ast
import json
import math
import os
import re
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from src.research.protocol import SimulationProtocol, protocol_from_dict, verify_frozen


@dataclass(frozen=True)
class ProtocolFidelityFinding:
    code: str
    severity: str  # "error" | "warning"
    message: str
    declared: Any = None
    executed: Any = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ProtocolFidelityReport:
    candidate_dir: str
    passed: bool
    fidelity_score: float
    protocol_sha256: str
    declared_n_cells: int
    executed_n_cells: int
    declared_arms: list[str]
    executed_arms: list[str]
    declared_replications: int
    executed_replications: int
    ast_calls_detected: list[str] = field(default_factory=list)
    cran_engines_detected: list[str] = field(default_factory=list)
    findings: list[ProtocolFidelityFinding] = field(default_factory=list)

    @property
    def error_count(self) -> int:
        return sum(1 for f in self.findings if f.severity == "error")

    @property
    def warning_count(self) -> int:
        return sum(1 for f in self.findings if f.severity == "warning")

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": "v11-protocol-fidelity/1",
            "candidate_dir": self.candidate_dir,
            "passed": self.passed,
            "fidelity_score": round(self.fidelity_score, 3),
            "protocol_sha256": self.protocol_sha256,
            "declared_n_cells": self.declared_n_cells,
            "executed_n_cells": self.executed_n_cells,
            "declared_arms": list(self.declared_arms),
            "executed_arms": list(self.executed_arms),
            "declared_replications": self.declared_replications,
            "executed_replications": self.executed_replications,
            "error_count": self.error_count,
            "warning_count": self.warning_count,
            "ast_calls_detected": list(self.ast_calls_detected),
            "cran_engines_detected": list(self.cran_engines_detected),
            "findings": [f.to_dict() for f in self.findings],
        }


@dataclass(frozen=True)
class PreFreezeBenchmarkReport:
    probe_replications: int
    target_replications: int
    n_cells: int
    n_arms: int
    n_workers: int
    observed_probe_sec: float
    projected_confirmatory_sec: float
    max_budget_sec: float
    within_budget: bool
    per_arm_mean_ms: dict[str, float]
    per_arm_nan_rate: dict[str, float]
    flagged_slow_arms: tuple[str, ...]
    flagged_unstable_arms: tuple[str, ...]
    recommended_max_cells: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": "v11-prefreeze-micro-benchmark/1",
            "probe_replications": self.probe_replications,
            "target_replications": self.target_replications,
            "n_cells": self.n_cells,
            "n_arms": self.n_arms,
            "n_workers": self.n_workers,
            "observed_probe_sec": round(self.observed_probe_sec, 4),
            "projected_confirmatory_sec": round(self.projected_confirmatory_sec, 2),
            "max_budget_sec": round(self.max_budget_sec, 2),
            "within_budget": self.within_budget,
            "per_arm_mean_ms": {k: round(v, 3) for k, v in self.per_arm_mean_ms.items()},
            "per_arm_nan_rate": {k: round(v, 4) for k, v in self.per_arm_nan_rate.items()},
            "flagged_slow_arms": list(self.flagged_slow_arms),
            "flagged_unstable_arms": list(self.flagged_unstable_arms),
            "recommended_max_cells": self.recommended_max_cells,
        }


def prefreeze_micro_benchmark(
    protocol: SimulationProtocol,
    arm_evaluators: Mapping[str, Callable[[int, str], Mapping[str, Any]]],
    *,
    probe_reps: int = 8,
    max_budget_sec: float = 900.0,
    n_workers: int | None = None,
    max_nan_rate: float = 0.125,
) -> PreFreezeBenchmarkReport:
    """Time and stability-test candidate estimator arms *before* freezing `SimulationProtocol`.

    `arm_evaluators`: `{arm_id: fn(rep_seed, dgp_id) -> {"estimate": float, "se": float}}`.
    """
    eff_probe = max(int(probe_reps), 2)
    workers = max(int(n_workers if n_workers is not None else (os.cpu_count() or 1)), 1)
    dgp_cells = list(protocol.extra.get("dgp_cells") or [])
    if not dgp_cells:
        factors = protocol.extra.get("factorial_factors")
        if isinstance(factors, Mapping) and factors:
            n_cells = math.prod(max(len(v), 1) for v in factors.values() if isinstance(v, Sequence))
            dgp_cells = [f"cell_{i + 1:02d}" for i in range(n_cells)]
        else:
            dgp_cells = ["baseline_cell"]

    # Probe on first and last scenario (captures small-N and large-N corners of factorial grid)
    probe_cells = [dgp_cells[0]] if len(dgp_cells) == 1 else [dgp_cells[0], dgp_cells[-1]]
    arm_times: dict[str, list[float]] = {arm: [] for arm in arm_evaluators}
    arm_nans: dict[str, int] = dict.fromkeys(arm_evaluators, 0)
    arm_runs: dict[str, int] = dict.fromkeys(arm_evaluators, 0)

    t_start = time.perf_counter()
    base_seed = int(protocol.seeds[0]) if protocol.seeds else 20261218
    for c_idx, cell_id in enumerate(probe_cells):
        for r_idx in range(eff_probe):
            seed_val = base_seed + c_idx * 1000 + r_idx
            for arm_id, fn in arm_evaluators.items():
                t0 = time.perf_counter()
                failed = False
                try:
                    out = fn(seed_val, str(cell_id))
                    est = float(out.get("estimate", float("nan")))
                    se = float(out.get("se", float("nan")))
                    if not (math.isfinite(est) and math.isfinite(se) and se > 0.0):
                        failed = True
                except Exception:  # noqa: BLE001
                    failed = True
                dt = time.perf_counter() - t0
                arm_times[arm_id].append(dt)
                arm_runs[arm_id] += 1
                if failed:
                    arm_nans[arm_id] += 1
    total_probe_sec = time.perf_counter() - t_start

    per_arm_ms = {
        arm: (sum(ts) / max(len(ts), 1)) * 1000.0
        for arm, ts in arm_times.items()
    }
    per_arm_nan = {
        arm: arm_nans[arm] / max(arm_runs[arm], 1)
        for arm in arm_evaluators
    }
    sum_arm_sec_per_rep_cell = sum(per_arm_ms.values()) / 1000.0
    target_r = int(protocol.replications)
    n_cells = len(dgp_cells)
    # Parallel efficiency factor 0.75 across multi-core workers
    eff_parallel = max(1.0, workers * 0.75) if workers > 1 else 1.0
    projected_sec = (sum_arm_sec_per_rep_cell * n_cells * target_r) / eff_parallel

    per_arm_budget_share = max_budget_sec / max(len(arm_evaluators), 1)
    slow_arms = tuple(
        arm
        for arm, ms in per_arm_ms.items()
        if ((ms / 1000.0) * n_cells * target_r / eff_parallel) > per_arm_budget_share * 1.25
        and projected_sec > max_budget_sec
    )
    unstable_arms = tuple(arm for arm, nr in per_arm_nan.items() if nr > max_nan_rate)

    if sum_arm_sec_per_rep_cell > 1e-9:
        rec_max_cells = max(
            4,
            math.floor((max_budget_sec * eff_parallel) / (sum_arm_sec_per_rep_cell * max(target_r, 1))),
        )
    else:
        rec_max_cells = n_cells

    return PreFreezeBenchmarkReport(
        probe_replications=eff_probe,
        target_replications=target_r,
        n_cells=n_cells,
        n_arms=len(arm_evaluators),
        n_workers=workers,
        observed_probe_sec=total_probe_sec,
        projected_confirmatory_sec=projected_sec,
        max_budget_sec=max_budget_sec,
        within_budget=bool(projected_sec <= max_budget_sec and not unstable_arms),
        per_arm_mean_ms=per_arm_ms,
        per_arm_nan_rate=per_arm_nan,
        flagged_slow_arms=slow_arms,
        flagged_unstable_arms=unstable_arms,
        recommended_max_cells=min(rec_max_cells, max(n_cells, 4)),
    )


def reconcile_protocol_before_freeze(
    protocol: SimulationProtocol,
    benchmark: PreFreezeBenchmarkReport,
    *,
    arm_fallback_renames: Mapping[str, str] | None = None,
    min_cells: int = 12,
) -> SimulationProtocol:
    """Right-size `SimulationProtocol` *before* computing `protocol.digest()` so zero post-freeze
    cell dropping or silent arm substitution ever occurs during confirmatory execution.
    """
    if benchmark.within_budget and not benchmark.flagged_slow_arms and not benchmark.flagged_unstable_arms:
        return protocol

    extra = dict(protocol.extra)
    arms = list(extra.get("arms") or [])
    renames = dict(arm_fallback_renames or {})

    # Drop unstable arms (if >= 2 arms remain) and apply explicit pre-freeze renames for slow arms
    new_arms: list[str] = []
    methods_txt = protocol.methods
    for arm in arms:
        if arm in benchmark.flagged_unstable_arms and len(arms) - len(benchmark.flagged_unstable_arms) >= 2:
            continue
        mapped = renames.get(arm, arm)
        new_arms.append(mapped)
        if mapped != arm:
            methods_txt = methods_txt.replace(arm, mapped)
    if new_arms:
        extra["arms"] = new_arms

    dgp_cells = list(extra.get("dgp_cells") or [])
    dgp_txt = protocol.data_generating_mechanism
    if not benchmark.within_budget and len(dgp_cells) > max(min_cells, benchmark.recommended_max_cells):
        cap_n = max(min_cells, benchmark.recommended_max_cells)
        # Keep evenly spaced cells across the full factorial range (including first baseline & last extreme corner)
        idxs = sorted({round(i * (len(dgp_cells) - 1) / max(cap_n - 1, 1)) for i in range(cap_n)})
        trimmed_cells = [dgp_cells[i] for i in idxs]
        old_n = len(dgp_cells)
        extra["dgp_cells"] = trimmed_cells
        dgp_txt = re.sub(rf"\b{old_n}\b(?=\s*(?:-cell|\s+cells|\s+scenarios))", str(len(trimmed_cells)), dgp_txt)

    extra["prefreeze_micro_benchmark"] = benchmark.to_dict()
    return SimulationProtocol(
        title=protocol.title,
        gap_type=protocol.gap_type,
        aims=protocol.aims,
        data_generating_mechanism=dgp_txt,
        estimands=protocol.estimands,
        methods=methods_txt,
        performance_measures=protocol.performance_measures,
        seeds=protocol.seeds,
        software=protocol.software,
        gap_memo_sha256=protocol.gap_memo_sha256,
        neutral_comparison=protocol.neutral_comparison,
        confounding_or_bias_scenarios=protocol.confounding_or_bias_scenarios,
        deviations_policy=protocol.deviations_policy,
        extra=extra,
    )


def _extract_ast_signatures(py_source: str) -> tuple[list[str], list[str], str]:
    """Parse `generated_sim.py` AST to collect all called function/attribute names, imported symbols, and string literals."""
    calls: set[str] = set()
    strings: list[str] = []
    try:
        tree = ast.parse(py_source)
    except SyntaxError:
        return [], [], ""

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                calls.add(alias.name)
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            for alias in node.names:
                calls.add(f"{mod}.{alias.name}" if mod else alias.name)
                calls.add(alias.name)
        elif isinstance(node, ast.Call):
            fn = node.func
            if isinstance(fn, ast.Name):
                calls.add(fn.id)
            elif isinstance(fn, ast.Attribute):
                calls.add(fn.attr)
                if isinstance(fn.value, ast.Name):
                    calls.add(f"{fn.value.id}.{fn.attr}")
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            strings.append(node.value)

    cran_hits: set[str] = set()
    joined_str = "\n".join(strings)
    for cran_tok in (
        "cran_batch_estimators.R",
        "lme4_reml",
        "lme4_cr2",
        "ols_cr2",
        "survey_glm",
        "lavaan_sam_croon",
        "mice_barnard_rubin",
        "metafor_che_cr2",
        "metafor_3level_reml",
        "metafor_naive_uni_hksj",
        "metafor_3psm",
        "metafor_pet_peese",
        "ref_cran_lme4_cr2",
        "ref_cran_survey_glm",
        "ref_cran_mice_pool",
        "ref_cran_lavaan_sam_croon",
        "ref_cran_survival_cox",
        "run_cran_monte_carlo_batch",
    ):
        if cran_tok in calls or cran_tok in joined_str:
            cran_hits.add(cran_tok)

    return sorted(calls), sorted(cran_hits), joined_str


def _extract_declared_protocol_fields(frozen_raw: Mapping[str, Any]) -> tuple[SimulationProtocol | None, str, int, list[str], int]:
    proto_dict = frozen_raw.get("protocol") if isinstance(frozen_raw.get("protocol"), Mapping) else frozen_raw
    rec_sha = str(frozen_raw.get("protocol_sha256") or "")
    proto_obj: SimulationProtocol | None = None
    try:
        proto_obj = protocol_from_dict(dict(proto_dict))
        if not rec_sha:
            rec_sha = proto_obj.digest()
    except Exception:  # noqa: BLE001
        proto_obj = None

    extra = proto_dict.get("extra") if isinstance(proto_dict.get("extra"), Mapping) else {}
    raw_dgp_cells = (
        [str(c) for c in extra.get("dgp_cells")]
        if isinstance(extra.get("dgp_cells"), Sequence) and not isinstance(extra.get("dgp_cells"), str)
        else []
    )
    atomic_cells = [c for c in raw_dgp_cells if "variants_of_all_" not in c.lower() and len(c) <= 64]
    shorthand_extra = 0
    for c in raw_dgp_cells:
        if c not in atomic_cells:
            m_fur = re.search(r"_(\d+)_further_cells", c.lower())
            if m_fur:
                shorthand_extra += int(m_fur.group(1))
    declared_n_cells = (len(atomic_cells) + shorthand_extra) if shorthand_extra > 0 else len(atomic_cells)
    if declared_n_cells == 0 and isinstance(extra.get("factorial_factors"), Mapping):
        facs = [v for v in extra["factorial_factors"].values() if isinstance(v, Sequence) and not isinstance(v, str) and len(v) > 0]
        if facs:
            declared_n_cells = math.prod(len(v) for v in facs)

    arms_raw = extra.get("arms")
    declared_arms = (
        [str(a) for a in arms_raw if str(a).strip()]
        if isinstance(arms_raw, Sequence) and not isinstance(arms_raw, str)
        else []
    )
    declared_reps = int(proto_obj.replications) if proto_obj is not None else int(proto_dict.get("replications") or 0)
    return proto_obj, rec_sha, declared_n_cells, declared_arms, declared_reps


def verify_protocol_code_ast_fidelity(
    candidate_dir: str | Path,
    *,
    write_report: bool = True,
) -> ProtocolFidelityReport:
    """Deterministically audit `frozen_protocol.json` against `generated_sim.py` (AST) and `results.json` (`$0`)."""
    cdir = Path(candidate_dir)
    fp_path = cdir / "frozen_protocol.json"
    res_path = cdir / "results.json"
    sim_py_path = cdir / "generated_sim.py"

    findings: list[ProtocolFidelityFinding] = []
    if not fp_path.is_file():
        rep = ProtocolFidelityReport(
            candidate_dir=str(cdir),
            passed=False,
            fidelity_score=0.0,
            protocol_sha256="",
            declared_n_cells=0,
            executed_n_cells=0,
            declared_arms=[],
            executed_arms=[],
            declared_replications=0,
            executed_replications=0,
            findings=[
                ProtocolFidelityFinding(
                    code="MISSING_FROZEN_PROTOCOL",
                    severity="error",
                    message="frozen_protocol.json is absent; cannot verify protocol-to-code fidelity.",
                )
            ],
        )
        if write_report and cdir.is_dir():
            (cdir / "protocol_fidelity_report.json").write_text(json.dumps(rep.to_dict(), indent=2) + "\n", encoding="utf-8")
        return rep

    frozen_raw = json.loads(fp_path.read_text(encoding="utf-8"))
    proto_obj, rec_sha, declared_n_cells, declared_arms, declared_reps = _extract_declared_protocol_fields(frozen_raw)
    if proto_obj is not None and rec_sha and not verify_frozen(proto_obj, rec_sha):
        findings.append(
            ProtocolFidelityFinding(
                code="FROZEN_PROTOCOL_HASH_TAMPERED",
                severity="error",
                message="frozen_protocol.json SHA-256 digest does not match canonical SimulationProtocol hash.",
                declared=rec_sha,
                executed=proto_obj.digest(),
            )
        )

    results_obj: dict[str, Any] = json.loads(res_path.read_text(encoding="utf-8")) if res_path.is_file() else {}
    sim_cells = results_obj.get("simulation_cells") if isinstance(results_obj.get("simulation_cells"), Mapping) else {}
    executed_n_cells = len(sim_cells)
    executed_arms_set: list[str] = []
    if isinstance(results_obj.get("methods"), Sequence) and not isinstance(results_obj.get("methods"), str):
        executed_arms_set = [str(m) for m in results_obj["methods"]]
    elif sim_cells:
        first_map = next(iter(sim_cells.values()))
        if isinstance(first_map, Mapping):
            executed_arms_set = [str(k) for k in first_map]

    executed_reps = int(results_obj.get("replications_executed") or 0)
    is_exploratory = bool(results_obj.get("exploratory_deviation", False))

    # 1. Factorial Cell Count Parity (catches "18 of 54 cells executed" or "18 frozen vs 20 reported")
    if declared_n_cells > 0 and executed_n_cells > 0 and executed_n_cells != declared_n_cells:
        sev = "error" if executed_n_cells < declared_n_cells else "warning"
        findings.append(
            ProtocolFidelityFinding(
                code="CELL_COUNT_DRIFT_VS_PROTOCOL",
                severity=sev,
                message=(
                    f"Executed DGP scenario count ({executed_n_cells}) diverges from frozen protocol "
                    f"scenario count ({declared_n_cells}). Run pre-freeze micro-benchmarking before lock-in."
                ),
                declared=declared_n_cells,
                executed=executed_n_cells,
            )
        )

    # Also check prose-embedded cell-count claims inside frozen DGP description (e.g. "54 cells" in text)
    proto_dict = frozen_raw.get("protocol") if isinstance(frozen_raw.get("protocol"), Mapping) else frozen_raw
    dgp_prose = str(proto_dict.get("data_generating_mechanism") or "")
    m_prose_cells = re.search(r"\b(\d{2,3})\s*(?:-cell|cells|scenarios|factorial\s+scenarios)\b", dgp_prose, re.IGNORECASE)
    if m_prose_cells and executed_n_cells > 0:
        prose_n = int(m_prose_cells.group(1))
        # Note: sometimes prose says "24 cells" meaning 12 scenarios x 2 arms; check both scenario count and scenario*arms
        total_arm_cells = executed_n_cells * max(len(executed_arms_set), 1)
        if prose_n not in (executed_n_cells, total_arm_cells) and executed_n_cells < prose_n:
            findings.append(
                ProtocolFidelityFinding(
                    code="PROTOCOL_PROSE_GRID_TRUNCATED",
                    severity="warning",
                    message=(
                        f"Frozen DGP prose describes {prose_n} cells/scenarios, whereas execution produced "
                        f"{executed_n_cells} scenarios ({total_arm_cells} scenario-by-arm cells)."
                    ),
                    declared=prose_n,
                    executed=executed_n_cells,
                )
            )

    # 2. Declared Estimator Arm Completeness
    if declared_arms and executed_arms_set:
        missing_arms = [a for a in declared_arms if a not in executed_arms_set]
        if missing_arms:
            findings.append(
                ProtocolFidelityFinding(
                    code="DECLARED_ARMS_DROPPED_POST_FREEZE",
                    severity="error",
                    message=f"Frozen protocol declared arm(s) {missing_arms} that are absent from executed results.json.",
                    declared=declared_arms,
                    executed=executed_arms_set,
                )
            )

    # 3. Confirmatory Replication Parity
    if declared_reps > 0 and executed_reps > 0 and executed_reps < declared_reps and not is_exploratory:
        findings.append(
            ProtocolFidelityFinding(
                code="REPLICATIONS_BELOW_FROZEN_TARGET",
                severity="error",
                message=(
                    f"Executed replications ({executed_reps}) fell short of frozen MCSE-sized target "
                    f"({declared_reps}) without exploratory_deviation=True."
                ),
                declared=declared_reps,
                executed=executed_reps,
            )
        )

    # 4. Python AST Estimator-Class Fidelity Check (catches closed-form DerSimonian-Laird substituting for REML MixedLM)
    ast_calls: list[str] = []
    cran_hits: list[str] = []
    if sim_py_path.is_file():
        py_src = sim_py_path.read_text(encoding="utf-8", errors="replace")
        ast_calls, cran_hits, joined_literals = _extract_ast_signatures(py_src)
        methods_spec = f"{proto_dict.get('methods', '')} {' '.join(declared_arms)}".lower()
        code_lower = py_src.lower()
        call_set_lower = {c.lower() for c in ast_calls}

        # Check A: REML Mixed-Effects Model promised in protocol vs DerSimonian-Laird / closed-form shortcut
        promises_reml_mixed = any(tok in methods_spec for tok in ("reml", "mixedlm", "lmer", "linear mixed model"))
        explicitly_allows_dl = any(tok in methods_spec for tok in ("dersimonian", "method-of-moments", "closed-form empirical bayes"))
        has_true_reml_call = (
            any(tok in call_set_lower for tok in ("mixedlm", "mixedlm.from_formula", "ref_mixedlm_random_intercept", "ref_cran_lme4_cr2", "run_cran_monte_carlo_batch"))
            or any(tok in cran_hits for tok in ("lme4_reml", "lme4_cr2", "ref_cran_lme4_cr2", "metafor_che_cr2", "metafor_3level_reml", "metafor_naive_uni_hksj"))
            or ("scipy.optimize" in call_set_lower and "reml" in code_lower)
            or ("minimize_scalar" in call_set_lower and "reml" in code_lower)
            or ("minimize" in call_set_lower and "reml" in code_lower)
        )
        if (
            promises_reml_mixed
            and not explicitly_allows_dl
            and not has_true_reml_call
            and (
                "dersimonian" in code_lower
                or "dl_tau2" in code_lower
                or "reml" not in joined_literals.lower()
            )
        ):
                findings.append(
                    ProtocolFidelityFinding(
                        code="SILENT_APPROXIMATION_REML_TO_CLOSED_FORM",
                        severity="error",
                        message=(
                            "Frozen protocol specifies REML mixed-effects estimation, but generated_sim.py "
                            "does not invoke statsmodels MixedLM, CRAN lme4::lmer, or numerical REML optimization "
                            "(closed-form moment approximation detected)."
                        ),
                        declared="REML MixedLM / lme4::lmer",
                        executed="closed-form approximation",
                    )
                )

        # Check B: Multiple Imputation / MICE promised in protocol vs single deterministic mean/ridge fill
        promises_mice = any(tok in methods_spec for tok in ("mice", "multiple imputation", "barnard-rubin", "rubin's rules"))
        has_true_mi = (
            any(tok in call_set_lower for tok in ("iterativeimputer", "ref_mice_rubin_pool", "ref_cran_mice_pool"))
            or "mice_barnard_rubin" in cran_hits
            or ("sample_posterior" in code_lower)
            or ("between_var" in code_lower and "within_var" in code_lower)
        )
        if promises_mice and not has_true_mi:
            findings.append(
                ProtocolFidelityFinding(
                    code="SILENT_APPROXIMATION_MICE_TO_SINGLE_IMPUTE",
                    severity="error",
                    message=(
                        "Frozen protocol specifies Multiple Imputation (MICE / Rubin pooling), but generated_sim.py "
                        "lacks posterior multiple-draw pooling or CRAN mice::mice."
                    ),
                    declared="Multiple Imputation (M >= 5 draws + Rubin pooling)",
                    executed="deterministic single fill",
                )
            )

    err_cnt = sum(1 for f in findings if f.severity == "error")
    warn_cnt = sum(1 for f in findings if f.severity == "warning")
    score = max(0.0, 10.0 - 3.0 * err_cnt - 0.75 * warn_cnt)
    rep = ProtocolFidelityReport(
        candidate_dir=str(cdir),
        passed=(err_cnt == 0),
        fidelity_score=score,
        protocol_sha256=rec_sha,
        declared_n_cells=declared_n_cells,
        executed_n_cells=executed_n_cells,
        declared_arms=declared_arms,
        executed_arms=executed_arms_set,
        declared_replications=declared_reps,
        executed_replications=executed_reps,
        ast_calls_detected=ast_calls,
        cran_engines_detected=cran_hits,
        findings=findings,
    )
    if write_report and cdir.is_dir():
        try:
            rel_cdir = cdir.resolve().relative_to(Path(__file__).resolve().parents[2])
            rep.candidate_dir = rel_cdir.as_posix()
        except ValueError:
            pass
        (cdir / "protocol_fidelity_report.json").write_text(
            json.dumps(rep.to_dict(), indent=2) + "\n",
            encoding="utf-8",
        )
    return rep
