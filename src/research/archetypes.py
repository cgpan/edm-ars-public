r"""Multi-Archetype Methodological Contracts, Diagnostics & Adaptive Multi-Display Builder
(`src/research/archetypes.py` — V9 M4).

Extends QMARS beyond single-shape `neutral_comparison` papers to all 6 methodological
study archetypes defined in `src.research.gap_discovery.GAP_TYPES`:
  1. `neutral_comparison`        — Balanced factorial DGP + paired 2xMCSE dominance/tie matrix + non-win regime.
  2. `new_estimand`              — Multi-N asymptotic root-n consistency check + legacy-estimand divergence.
  3. `assumption_relaxation`     — Violation-severity continuum (delta >= 0), efficiency cost at delta=0 & crossover.
  4. `computational_improvement` — Runtime, convergence, memory & statistical accuracy Pareto-optimal frontier.
  5. `setting_transfer`          — Source-vs-target domain shift grid + target empirical transfer application.
  6. `software_tutorial`         — Sandboxed execution & output verification of user-facing API code listings.

Also provides `build_adaptive_methodology_displays(...)` which automatically generates:
  - Supplementary / Appendix Full Factorial Table (`tables/sim_tab_a1_full_grid.tex`) whenever
    `n_scenarios * n_arms > max_main_table_rows` (eliminating tiny `\resizebox` squeezing), and
  - Archetype-specific diagnostic Figure 3 (`figures/sim_fig3_archetype.pdf`) for multi-N scaling,
    breakdown crossover curves, or runtime-accuracy Pareto frontiers.
"""
from __future__ import annotations

import itertools
import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from qmars.kernel.sandbox_runner import UnifiedSandboxRunner
from src.latex_repair import escape_specials
from src.research.gap_discovery import GAP_TYPES

REPO_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class MethodologicalArchetypeContract:
    """Declarative specification for one of the 6 quantitative methodology study archetypes."""

    archetype: str
    claim_id: str
    display_title: str
    required_design_axes: tuple[str, ...]
    primary_diagnostics: tuple[str, ...]
    prohibitions: tuple[str, ...]


ARCHETYPE_CONTRACTS: dict[str, MethodologicalArchetypeContract] = {
    "neutral_comparison": MethodologicalArchetypeContract(
        archetype="neutral_comparison",
        claim_id="CLM_METH_ARCHETYPE_NEUTRAL_COMPARISON",
        display_title="Neutral Multi-Estimator Comparison",
        required_design_axes=(
            "well-specified baseline DGP where classical baseline is competitive",
            "realistic misspecification / finite-sample stress DGP(s)",
            "tuning & nuisance-learner parity across competing arms (Boulesteix et al., 2013)",
        ),
        primary_diagnostics=("bias", "rmse", "coverage", "paired_2xmcse_contrasts"),
        prohibitions=(
            "NEVER declare universal superiority across all regimes.",
            "NEVER handicap competitor baselines via untuned defaults or artificial variance inflation.",
        ),
    ),
    "new_estimand": MethodologicalArchetypeContract(
        archetype="new_estimand",
        claim_id="CLM_METH_ARCHETYPE_NEW_ESTIMAND",
        display_title="New Estimand Identification & Multi-N Consistency",
        required_design_axes=(
            "coincidence baseline where new estimand equals legacy estimand",
            "divergence regime where legacy estimator converges to the wrong target",
            "multi-sample-size grid (e.g., N in {250, 1000, 4000}) demonstrating root-n consistency",
        ),
        primary_diagnostics=("bias_decay_across_n", "root_n_se_scaling_ratio", "coverage", "estimand_divergence"),
        prohibitions=(
            "NEVER conflate convergence to a different estimand with finite-sample implementation error.",
            "NEVER claim asymptotic consistency without multi-N empirical verification.",
        ),
    ),
    "assumption_relaxation": MethodologicalArchetypeContract(
        archetype="assumption_relaxation",
        claim_id="CLM_METH_ARCHETYPE_ASSUMPTION_RELAXATION",
        display_title="Assumption Relaxation & Breakdown Crossover Analysis",
        required_design_axes=(
            "zero-violation baseline (delta = 0) quantifying finite-sample efficiency cost vs parametric baseline",
            "monotone violation-severity grid (delta > 0) locating the 2xMCSE breakdown crossover",
        ),
        primary_diagnostics=("efficiency_ratio_at_zero_violation", "crossover_regime", "coverage_under_violation"),
        prohibitions=(
            "NEVER omit the delta = 0 baseline where the stronger classical assumption holds.",
            "NEVER hide the finite-sample variance price paid for relaxing the assumption at delta = 0.",
        ),
    ),
    "computational_improvement": MethodologicalArchetypeContract(
        archetype="computational_improvement",
        claim_id="CLM_METH_ARCHETYPE_COMPUTATIONAL_PARETO",
        display_title="Computational Scalability & Accuracy-Runtime Pareto Frontier",
        required_design_axes=(
            "statistical equivalence check verifying no degradation in bias/RMSE/coverage",
            "problem-scale progression measuring wall-clock runtime and convergence rate",
        ),
        primary_diagnostics=("mean_runtime_sec", "speedup_factor", "convergence_rate", "pareto_optimal_arms"),
        prohibitions=(
            "NEVER claim speedup superiority for an arm that sacrifices nominal coverage or diverges.",
            "NEVER extrapolate asymptotic complexity beyond tested problem dimensions.",
        ),
    ),
    "setting_transfer": MethodologicalArchetypeContract(
        archetype="setting_transfer",
        claim_id="CLM_METH_ARCHETYPE_SETTING_TRANSFER",
        display_title="Cross-Domain Setting Transfer & Structural Shift Evaluation",
        required_design_axes=(
            "source-setting DGP replicating original method guarantees",
            "target-setting DGP introducing realistic domain shift (clustering, discrete measurement, or survey weights)",
        ),
        primary_diagnostics=("source_vs_target_coverage_drop", "rmse_transfer_ratio", "empirical_target_application"),
        prohibitions=(
            "NEVER assume source-domain asymptotic guarantees hold automatically under target-domain structure.",
        ),
    ),
    "software_tutorial": MethodologicalArchetypeContract(
        archetype="software_tutorial",
        claim_id="CLM_METH_ARCHETYPE_SOFTWARE_TUTORIAL",
        display_title="Executable Software Workflow & Reproducible API Tutorial",
        required_design_axes=(
            "end-to-end executable code listing verified in isolated sandbox",
            "diagnostic interpretation checklist and common misconfiguration guardrails",
        ),
        primary_diagnostics=("listing_execution_verified", "reproducible_numerical_outputs"),
        prohibitions=(
            "NEVER print unexecuted pseudocode as verified software output.",
        ),
    ),
}


def get_archetype_contract(gap_type: str) -> MethodologicalArchetypeContract:
    key = (gap_type or "neutral_comparison").strip().lower()
    if key not in ARCHETYPE_CONTRACTS:
        key = "neutral_comparison"
    return ARCHETYPE_CONTRACTS[key]


def format_archetype_prompt_block(gap_type: str, *, preregister: bool = False) -> str:
    """Render stage-prompt guidance tailored to the study's specific methodological archetype."""
    c = get_archetype_contract(gap_type)
    axes = "\n".join(f"  - {a}" for a in c.required_design_axes)
    diags = ", ".join(f"`{d}`" for d in c.primary_diagnostics)
    prohibs = "\n".join(f"  - {p}" for p in c.prohibitions)
    framing = "Preregistered ADEMP" if preregister else "Structured Monte Carlo"
    return (
        f"## METHODOLOGICAL ARCHETYPE CONTRACT: {c.display_title.upper()} (`{c.archetype}` — {framing})\n"
        f"- **Required Design Axes:**\n{axes}\n"
        f"- **Primary Diagnostics to Compute & Report:** {diags}\n"
        f"- **Archetype Prohibitions:**\n{prohibs}"
    )


# ---------------------------------------------------------------------------
# Archetype Quantitative Diagnostics (`root-n` consistency, crossover, Pareto, tutorial listing)
# ---------------------------------------------------------------------------
def evaluate_root_n_consistency(
    cells_by_n: Mapping[int, Mapping[str, float]],
    *,
    se_ratio_tolerance: float = 0.35,
) -> dict[str, Any]:
    """Check asymptotic bias decay and `sqrt(N_small / N_large)` SE contraction across sample sizes.

    `cells_by_n`: `{sample_size_N: {"bias": ..., "emp_se": ..., "rmse": ..., "coverage": ...}}`.
    """
    sorted_ns = sorted(int(n) for n in cells_by_n if int(n) > 0)
    if len(sorted_ns) < 2:
        return {"verified": False, "reason": "Need at least 2 distinct sample sizes N.", "scaling_pairs": []}

    pairs: list[dict[str, Any]] = []
    all_ok = True
    for n_small, n_large in itertools.pairwise(sorted_ns):
        c_s = cells_by_n[n_small]
        c_l = cells_by_n[n_large]
        se_s = abs(float(c_s.get("emp_se") or c_s.get("rmse") or 0.0))
        se_l = abs(float(c_l.get("emp_se") or c_l.get("rmse") or 0.0))
        expected_ratio = math.sqrt(n_small / n_large)
        observed_ratio = (se_l / se_s) if se_s > 1e-12 else 0.0
        se_ok = abs(observed_ratio - expected_ratio) <= se_ratio_tolerance
        rmse_s = abs(float(c_s.get("rmse") or se_s))
        rmse_l = abs(float(c_l.get("rmse") or se_l))
        rmse_decayed = rmse_l <= rmse_s * 1.05
        pair_ok = bool(se_ok and rmse_decayed)
        if not pair_ok:
            all_ok = False
        pairs.append(
            {
                "n_small": n_small,
                "n_large": n_large,
                "expected_root_n_se_ratio": round(expected_ratio, 4),
                "observed_se_ratio": round(observed_ratio, 4),
                "rmse_small": round(rmse_s, 6),
                "rmse_large": round(rmse_l, 6),
                "consistent": pair_ok,
            }
        )
    return {
        "verified": all_ok,
        "sample_sizes": sorted_ns,
        "scaling_pairs": pairs,
    }


def compute_pareto_frontier(
    arm_metrics: Mapping[str, Mapping[str, float]],
    *,
    min_acceptable_coverage: float = 0.90,
) -> dict[str, Any]:
    """Identify accuracy-vs-runtime Pareto-optimal arms among coverage-adequate estimators.

    `arm_metrics`: `{arm_name: {"rmse": ..., "mean_runtime_sec": ..., "coverage": ...}}`.
    """
    eligible: list[tuple[str, float, float, float]] = []
    excluded_undercovering: list[str] = []
    for arm, m in arm_metrics.items():
        rmse = float(m.get("rmse", float("inf")))
        rt = float(m.get("mean_runtime_sec", m.get("runtime_sec", float("inf"))))
        cov = float(m.get("coverage", 0.95))
        if cov < min_acceptable_coverage:
            excluded_undercovering.append(arm)
            continue
        eligible.append((arm, rmse, rt, cov))

    pareto_arms: list[str] = []
    for arm_a, rmse_a, rt_a, _ in eligible:
        dominated = False
        for arm_b, rmse_b, rt_b, _ in eligible:
            if arm_b == arm_a:
                continue
            if rmse_b <= rmse_a and rt_b <= rt_a and (rmse_b < rmse_a or rt_b < rt_a):
                dominated = True
                break
        if not dominated:
            pareto_arms.append(arm_a)

    speedups: dict[str, float] = {}
    if eligible:
        slowest_rt = max(x[2] for x in eligible if math.isfinite(x[2]))
        for arm, _, rt, _ in eligible:
            if rt > 1e-9 and math.isfinite(slowest_rt):
                speedups[arm] = round(slowest_rt / rt, 3)

    return {
        "pareto_optimal_arms": sorted(pareto_arms),
        "excluded_undercovering_arms": sorted(excluded_undercovering),
        "speedup_vs_slowest_eligible": speedups,
    }


def compute_breakdown_crossover(
    results_obj: Mapping[str, Any],
    *,
    classical_arm: str,
    relaxed_arm: str,
) -> dict[str, Any]:
    """Locate the zero-violation efficiency cost and violation crossover regime between two arms."""
    sim_cells = results_obj.get("simulation_cells") or {}
    named_c = results_obj.get("named_contrasts") or {}
    zero_violation_cost_ratio: float | None = None
    crossover_scenarios: list[str] = []
    classical_win_or_tie_scenarios: list[str] = []

    pair_ab = f"{classical_arm}_vs_{relaxed_arm}"
    pair_ba = f"{relaxed_arm}_vs_{classical_arm}"

    for idx, (scen_id, arm_map) in enumerate(sim_cells.items()):
        if not isinstance(arm_map, Mapping):
            continue
        c_m = arm_map.get(classical_arm)
        r_m = arm_map.get(relaxed_arm)
        if not isinstance(c_m, Mapping) or not isinstance(r_m, Mapping):
            continue
        c_rmse = float(c_m.get("rmse") or 0.0)
        r_rmse = float(r_m.get("rmse") or 0.0)
        if idx == 0 and c_rmse > 1e-12:
            zero_violation_cost_ratio = round(r_rmse / c_rmse, 4)

        scen_contrasts = named_c.get(scen_id) if isinstance(named_c, Mapping) else {}
        p_block = None
        if isinstance(scen_contrasts, Mapping):
            p_block = scen_contrasts.get(pair_ab) or scen_contrasts.get(pair_ba)
        rmse_c = (p_block or {}).get("rmse") if isinstance(p_block, Mapping) else None
        exceeds = bool(rmse_c.get("exceeds_2mcse")) if isinstance(rmse_c, Mapping) else (abs(r_rmse - c_rmse) > 1e-6)
        if r_rmse < c_rmse and exceeds:
            crossover_scenarios.append(str(scen_id))
        else:
            classical_win_or_tie_scenarios.append(str(scen_id))

    return {
        "classical_arm": classical_arm,
        "relaxed_arm": relaxed_arm,
        "zero_violation_rmse_ratio": zero_violation_cost_ratio,
        "relaxed_crossover_win_scenarios": crossover_scenarios,
        "classical_win_or_tie_scenarios": classical_win_or_tie_scenarios,
    }


def verify_tutorial_code_listing(
    code_snippet: str,
    *,
    work_dir: str | Path,
    expected_json_keys: Sequence[str] = (),
    timeout_s: int = 60,
) -> dict[str, Any]:
    """Execute a `software_tutorial` code listing inside `UnifiedSandboxRunner` and verify outputs."""
    wdir = Path(work_dir)
    wdir.mkdir(parents=True, exist_ok=True)
    listing_path = wdir / "tutorial_listing_check.py"
    out_json_path = wdir / "tutorial_listing_output.json"

    wrapped = (
        f"{code_snippet.rstrip()}\n"
        "if __name__ == '__main__':\n"
        "    import json as _json, sys as _sys\n"
        "    if 'TUTORIAL_OUTPUT' in globals():\n"
        f"        open({str(out_json_path)!r}, 'w', encoding='utf-8').write(_json.dumps(TUTORIAL_OUTPUT))\n"
    )
    listing_path.write_text(wrapped, encoding="utf-8")
    runner = UnifiedSandboxRunner(REPO_ROOT)
    res = runner.run_python_script(listing_path, [], work_dir=wdir, timeout_s=timeout_s)

    output_obj: dict[str, Any] = {}
    if res.returncode == 0 and out_json_path.is_file():
        try:
            output_obj = json.loads(out_json_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            output_obj = {}

    missing_keys = [k for k in expected_json_keys if k not in output_obj]
    verified = bool(res.returncode == 0 and not res.timed_out and len(missing_keys) == 0)
    return {
        "verified": verified,
        "returncode": res.returncode,
        "backend": res.backend,
        "script_sha256": res.script_sha256,
        "missing_expected_keys": missing_keys,
        "captured_output": output_obj,
        "stderr": res.stderr[-600:],
    }


def build_archetype_claim_card(
    *,
    gap_type: str,
    spec: Mapping[str, Any],
    res: Mapping[str, Any],
    val_index: Mapping[str, str],
) -> dict[str, Any]:
    """Compile the 6th archetype-specific Claim Card for `claim_ledger.json`."""
    contract = get_archetype_contract(gap_type)
    sim_cells = res.get("simulation_cells") if isinstance(res.get("simulation_cells"), Mapping) else {}
    methods = [str(m) for m in (res.get("methods") or []) if str(m).strip()]
    if not methods and sim_cells:
        first_m = next(iter(sim_cells.values()))
        if isinstance(first_m, Mapping):
            methods = [str(k) for k in first_m]

    computed_facts: dict[str, Any] = {
        "archetype": contract.archetype,
        "display_title": contract.display_title,
        "n_scenarios": len(sim_cells),
        "n_arms": len(methods),
    }

    if contract.archetype == "computational_improvement" and sim_cells:
        first_scen = next(iter(sim_cells.values()))
        if isinstance(first_scen, Mapping):
            computed_facts["pareto_summary"] = compute_pareto_frontier(first_scen)
    elif contract.archetype == "assumption_relaxation" and len(methods) >= 2:
        computed_facts["crossover_summary"] = compute_breakdown_crossover(
            res,
            classical_arm=methods[0],
            relaxed_arm=methods[-1],
        )
    elif contract.archetype == "new_estimand" and sim_cells and methods:
        focal_arm = methods[-1]
        by_n: dict[int, Mapping[str, float]] = {}
        for scen_k, arm_map in sim_cells.items():
            m_n = re.search(r"(?:^|[_-])n(\d{2,6})(?:$|[_-])", str(scen_k), re.IGNORECASE)
            if m_n and isinstance(arm_map, Mapping) and isinstance(arm_map.get(focal_arm), Mapping):
                by_n[int(m_n.group(1))] = arm_map[focal_arm]
        if len(by_n) >= 2:
            computed_facts["root_n_consistency"] = evaluate_root_n_consistency(by_n)

    sample_vals: dict[str, str] = {}
    sample_rend: dict[str, str] = {}
    for k in sorted(val_index):
        if k.startswith("results.simulation_cells.") and len(sample_vals) < 6:
            sample_vals[k] = f"\\val{{{k}}}"
            sample_rend[k] = str(val_index[k])

    return {
        "claim_id": contract.claim_id,
        "family": "simulation",
        "section_scope": ["methods", "results", "discussion"],
        "estimand": str(res.get("estimand") or spec.get("estimand") or "study target estimand"),
        "population": f"{contract.display_title} across {len(sim_cells)} scenario(s)",
        "sample_stage": "monte_carlo_archetype_contract",
        "val_keys": sample_vals,
        "val_rendered": sample_rend,
        "printed_in": "Table 1, Figure 1, and archetype diagnostic displays",
        "computed_facts": computed_facts,
        "allowed_interpretation": (
            f"Frame findings according to the `{contract.archetype}` archetype contract "
            f"({'; '.join(contract.required_design_axes)})."
        ),
        "explicit_prohibitions": list(contract.prohibitions),
    }


# ---------------------------------------------------------------------------
# Adaptive Multi-Display & Appendix Full-Grid Table Generator
# ---------------------------------------------------------------------------
def _humanize_plot_text(
    raw: str,
    label_map: Mapping[str, Any] | None = None,
    *,
    mode: str = "short",
    max_short_len: int = 28,
) -> str:
    from src.research.protocol import resolve_display_label

    if isinstance(label_map, Mapping):
        resolved = resolve_display_label(str(raw), dict(label_map), mode=mode, max_short_len=max_short_len)
        if resolved:
            return resolved
    acronyms = {
        "ols", "wls", "aipw", "ipw", "dml", "dr", "fe", "re", "sam", "pv", "irt",
        "cfa", "sem", "dsem", "ar", "mar", "mnar", "mcar", "ics", "iid", "scp",
        "mcp", "hcp", "cw", "cr", "cr1", "cr2", "cr3", "hc1", "hc2", "hc3", "se",
        "cc", "mice", "cv", "icc", "ate", "att", "reml", "ml",
    }
    mixed = {
        "iate": "iATE",
        "cate": "cATE",
        "bal": "Balanced",
        "logn": "Lognormal",
        "giants": "Giant Clusters",
        "informative": "Informative Size",
    }
    pre_txt = re.sub(
        r"(?:^|(?<=[\s_]))(icc|cv|rel|rho|phi)(\d)_(\d+)(?=$|[\s_])",
        lambda m: f"{m.group(1).upper() if m.group(1).lower() in ('icc', 'cv') else m.group(1)}={m.group(2)}.{m.group(3)}",
        str(raw or "").strip(),
        flags=re.IGNORECASE,
    )
    pre_txt = re.sub(r"\bcentered_ar1_fiml\b", "Centered AR(1)", pre_txt, flags=re.IGNORECASE)
    tokens = [t for t in re.split(r"[_\s]+", pre_txt) if t]
    out: list[str] = []
    for tok in tokens:
        low = tok.lower().strip("(),:")
        if low in mixed:
            out.append(mixed[low])
        elif low in acronyms:
            out.append(low.upper())
        elif re.match(r"^[ngjt](\d+)$", low):
            out.append(f"{low[0].upper()}={low[1:]}")
        elif re.match(r"^r(\d{2})$", low):
            rv = int(low[1:])
            out.append(f"Miss={rv}%" if rv in (10, 20, 30, 40, 50) else f"Rel=0.{low[1:]}")
        elif re.match(r"^phi(\d+)p(\d+)$", low):
            mp = re.match(r"^phi(\d+)p(\d+)$", low)
            assert mp is not None
            out.append(f"phi={mp.group(1)}.{mp.group(2)}")
        elif low == "ar1":
            out.append("AR(1)")
        else:
            out.append(tok[0].upper() + tok[1:] if tok else tok)
    return " ".join(out)


def _clean_label(raw: str, label_map: Mapping[str, Any] | None = None) -> str:
    txt = _humanize_plot_text(raw, label_map, mode="full")
    txt_pct = re.sub(r"(?<!\\)%", "XPCTSENTINELX", txt)
    escaped, _ = escape_specials(txt_pct)
    return escaped.replace("XPCTSENTINELX", r"\%")


def build_adaptive_methodology_displays(
    results_obj: Mapping[str, Any],
    candidate_dir: str | Path,
    *,
    gap_type: str = "neutral_comparison",
    max_main_table_rows: int = 12,
    preregister: bool = False,
) -> dict[str, Any]:
    """Emit Appendix full-factorial overflow table (`tables/sim_tab_a1_full_grid.tex`) when
    scenario x arm rows exceed `max_main_table_rows`, plus archetype-specific Figure 3 when
    runtime/multi-N/violation series are recorded.
    """
    cdir = Path(candidate_dir)
    (cdir / "tables").mkdir(parents=True, exist_ok=True)
    (cdir / "figures").mkdir(parents=True, exist_ok=True)

    sim_cells = results_obj.get("simulation_cells") if isinstance(results_obj.get("simulation_cells"), Mapping) else {}
    dgp_labels = results_obj.get("dgp_labels") if isinstance(results_obj.get("dgp_labels"), Mapping) else {}
    arm_disp_map = results_obj.get("arm_display_labels") if isinstance(results_obj.get("arm_display_labels"), Mapping) else {}
    dgp_disp_map = results_obj.get("dgp_display_labels") if isinstance(results_obj.get("dgp_display_labels"), Mapping) else {}
    total_rows = sum(len(am) for am in sim_cells.values() if isinstance(am, Mapping))

    appendix_table_path: str | None = None
    if total_rows > max_main_table_rows:
        scen_adj = "Preregistered" if preregister else "Evaluated"
        cap_str = f"Complete Factorial Monte Carlo Performance Grid Across All {scen_adj} Scenarios and Arms"
        lines = [
            r"{\scriptsize",
            r"\setlength{\tabcolsep}{4pt}",
            r"\begin{longtable}{p{2.10in}p{1.90in}rrrr}",
            f"\\caption{{{cap_str}}}\\label{{tab:sim_tab_a1_full_grid}} \\\\",
            r"\toprule",
            r"Scenario & Estimator Arm & Bias & Emp.\ SE & RMSE & 95\% Cov. \\",
            r"\midrule",
            r"\endfirsthead",
            r"\multicolumn{6}{l}{\scriptsize\textit{Table~\ref{tab:sim_tab_a1_full_grid} (continued)}} \\",
            r"\toprule",
            r"Scenario & Estimator Arm & Bias & Emp.\ SE & RMSE & 95\% Cov. \\",
            r"\midrule",
            r"\endhead",
            r"\midrule",
            r"\multicolumn{6}{r}{\scriptsize\textit{Continued on next page}} \\",
            r"\endfoot",
            r"\bottomrule",
            r"\endlastfoot",
        ]
        scen_items = list(sim_cells.items())
        for s_idx, (scen_id, arm_map) in enumerate(scen_items):
            if not isinstance(arm_map, Mapping):
                continue
            scen_key_for_lbl = str(scen_id) if str(scen_id) in dgp_disp_map else str(dgp_labels.get(scen_id) or scen_id)
            scen_lbl = _clean_label(scen_key_for_lbl, dgp_disp_map)
            for a_idx, (arm_id, arm_vals) in enumerate(arm_map.items()):
                s_col = scen_lbl if a_idx == 0 else ""
                a_col = _clean_label(str(arm_id), arm_disp_map)
                p = f"results.simulation_cells.{scen_id}.{arm_id}"
                se_field = "empirical_se" if (isinstance(arm_vals, Mapping) and "empirical_se" in arm_vals) else "emp_se"
                lines.append(
                    f"{s_col} & {a_col} & \\val{{{p}.bias}} & \\val{{{p}.{se_field}}} & "
                    f"\\val{{{p}.rmse}} & \\val{{{p}.coverage}} \\\\"
                )
            if s_idx < len(scen_items) - 1:
                lines.append(r"\addlinespace[2pt]")
        lines.extend(
            [
                r"\end{longtable}",
                r"}",
                "",
            ]
        )
        app_p = cdir / "tables" / "sim_tab_a1_full_grid.tex"
        app_p.write_text("\n".join(lines), encoding="utf-8")
        appendix_table_path = str(app_p)

    # Archetype-specific diagnostic Figure 3
    archetype_fig_path: str | None = None
    arch = get_archetype_contract(gap_type).archetype

    if arch == "computational_improvement" and sim_cells:
        first_scen_id, first_arm_map = next(iter(sim_cells.items()))
        if isinstance(first_arm_map, Mapping) and any(
            isinstance(v, Mapping) and ("mean_runtime_sec" in v or "runtime_sec" in v)
            for v in first_arm_map.values()
        ):
            fig, ax = plt.subplots(figsize=(6.4, 4.0))
            for arm_id, m in first_arm_map.items():
                if not isinstance(m, Mapping):
                    continue
                rt = float(m.get("mean_runtime_sec", m.get("runtime_sec", 0.0)))
                rmse = float(m.get("rmse", 0.0))
                ax.scatter(rt, rmse, s=65)
                ax.annotate(
                    _humanize_plot_text(str(arm_id), arm_disp_map, mode="short"),
                    (rt, rmse),
                    xytext=(5, 4),
                    textcoords="offset points",
                    fontsize=9.0,
                )
            ax.set_xlabel("Mean Wall-Clock Runtime per Replication (s)")
            ax.set_ylabel("Root Mean Squared Error (RMSE)")
            ax.set_title(
                f"Accuracy-Runtime Pareto Profile ({_humanize_plot_text(str(dgp_labels.get(first_scen_id) or first_scen_id), dgp_disp_map, mode='short')})"
            )
            ax.grid(True, linestyle=":", alpha=0.5)
            fig.tight_layout()
            fp = cdir / "figures" / "sim_fig3_archetype.pdf"
            fig.savefig(fp, format="pdf")
            plt.close(fig)
            archetype_fig_path = str(fp)

    elif arch in ("new_estimand", "assumption_relaxation") and len(sim_cells) >= 2:
        if len(sim_cells) > 6:
            from src.research.faceted_displays import render_faceted_simulation_grid

            f3_meta = render_faceted_simulation_grid(
                results_obj,
                cdir,
                metric="rmse",
                out_filename="sim_fig3_archetype.pdf",
            )
            archetype_fig_path = str(f3_meta["figure_path"])
        else:
            scen_keys = list(sim_cells.keys())
            first_map = sim_cells[scen_keys[0]]
            arms = list(first_map.keys()) if isinstance(first_map, Mapping) else []
            if arms:
                fig, ax = plt.subplots(figsize=(7.0, 4.2))
                xs = np.arange(len(scen_keys))
                for arm_id in arms:
                    ys = [
                        float(((sim_cells[sk] or {}).get(arm_id) or {}).get("rmse", float("nan")))
                        for sk in scen_keys
                    ]
                    ax.plot(
                        xs,
                        ys,
                        marker="o",
                        linewidth=1.8,
                        label=_humanize_plot_text(str(arm_id), arm_disp_map, mode="short"),
                    )
                ax.set_xticks(xs)
                ax.set_xticklabels(
                    [_humanize_plot_text(str(dgp_labels.get(sk) or sk), dgp_disp_map, mode="short") for sk in scen_keys],
                    rotation=14,
                    ha="right",
                    fontsize=8.8,
                )
                ax.set_ylabel("Root Mean Squared Error (RMSE)")
                title_str = (
                    "Multi-N Asymptotic RMSE Scaling Profile"
                    if arch == "new_estimand"
                    else "Assumption-Violation RMSE Breakdown Profile"
                )
                ax.set_title(title_str)
                ax.legend(frameon=False, fontsize=8.8)
                ax.grid(True, linestyle=":", alpha=0.5)
                fig.tight_layout()
                fp = cdir / "figures" / "sim_fig3_archetype.pdf"
                fig.savefig(fp, format="pdf")
                plt.close(fig)
                archetype_fig_path = str(fp)

    elif arch in ("neutral_comparison", "setting_transfer") and len(sim_cells) >= 3:
        scen_keys = list(sim_cells.keys())
        first_map = sim_cells[scen_keys[0]]
        arms = list(first_map.keys()) if isinstance(first_map, Mapping) else []
        if arms:
            fig, ax = plt.subplots(figsize=(6.8, 4.2))
            palette = ["#D55E00", "#0072B2", "#009E73", "#E69F00", "#CC79A7", "#333333"]
            markers = ["o", "s", "^", "D", "P", "X"]
            all_covs: list[float] = []
            for a_idx, arm_id in enumerate(arms):
                rmses = [
                    float(((sim_cells[sk] or {}).get(arm_id) or {}).get("rmse", float("nan")))
                    for sk in scen_keys
                ]
                covs = [
                    float(((sim_cells[sk] or {}).get(arm_id) or {}).get("coverage", float("nan")))
                    for sk in scen_keys
                ]
                all_covs.extend(c for c in covs if np.isfinite(c))
                ax.scatter(
                    rmses,
                    covs,
                    s=58,
                    alpha=0.88,
                    color=palette[a_idx % len(palette)],
                    marker=markers[a_idx % len(markers)],
                    label=_humanize_plot_text(str(arm_id), arm_disp_map, mode="short"),
                )
            ax.axhline(0.95, color="#111111", linestyle="--", linewidth=1.0, label="Nominal 0.95")
            if all_covs:
                min_c = min(all_covs)
                ax.set_ylim(max(0.0, min(0.85, min_c - 0.03)) if min_c >= 0.50 else -0.02, 1.01)
            ax.set_xlabel("Root Mean Squared Error (RMSE Across Scenarios)")
            ax.set_ylabel("Empirical 95% Coverage")
            ax.set_title("Coverage-Efficiency Frontier Across Factorial Scenarios")
            ax.legend(frameon=False, fontsize=8.5, loc="best")
            ax.grid(True, linestyle=":", alpha=0.5)
            fig.tight_layout()
            fp = cdir / "figures" / "sim_fig3_archetype.pdf"
            fig.savefig(fp, format="pdf")
            plt.close(fig)
            archetype_fig_path = str(fp)

    return {
        "archetype": arch,
        "total_cell_arm_rows": total_rows,
        "appendix_full_grid_table": appendix_table_path,
        "archetype_figure_3": archetype_fig_path,
        "allowed_gap_types": list(GAP_TYPES),
    }
