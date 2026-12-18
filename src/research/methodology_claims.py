"""Milestone M3 — Deterministic Methodology Claim Cards & Deterministic Prose-vs-Record Auditor.

Compiles 5 mandatory typed Claim Cards into `claim_ledger.json` for every methodological study:
1. `CLM_METH_PROVENANCE_AND_DEVIATIONS`
2. `CLM_METH_PAIRWISE_2XMCSE_MATRIX`
3. `CLM_METH_NON_WIN_BOUNDARY`
4. `CLM_METH_METRIC_AND_ORACLE_INVENTORY`
5. `CLM_METH_EMPIRICAL_SCOPE`

Also provides `audit_methodology_prose_deterministically(...)` which catches the exact
pre-V8 smoke-run error classes (omitted frozen replication target on exploratory dry run,
claiming an Oracle arm was excluded from Table 1/Figure 1 when plotted/tabulated,
Table 1 MCSE note overgeneralization claiming all columns have MCSEs, uncomputed metric
mentions like Spearman rank correlation, and leaked raw boolean/code identifiers) so
Step `(d3)` surgical PDF repair fixes them deterministically.
"""
from __future__ import annotations

import re
from typing import Any, Mapping, Sequence

from src.research.sanity_oracle import (
    _comparable_estimand_group,
    is_oracle_arm,
    select_baseline_dgp_id,
)

MANDATORY_METHODOLOGY_CLAIM_IDS: tuple[str, ...] = (
    "CLM_METH_PROVENANCE_AND_DEVIATIONS",
    "CLM_METH_PAIRWISE_2XMCSE_MATRIX",
    "CLM_METH_NON_WIN_BOUNDARY",
    "CLM_METH_METRIC_AND_ORACLE_INVENTORY",
    "CLM_METH_EMPIRICAL_SCOPE",
)

_UNCOMPUTED_METRIC_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("spearman", re.compile(r"\bspearman(?:'s)?\s+(?:rank\s+)?(?:correlation|rho)\b", re.IGNORECASE)),
    ("kendall", re.compile(r"\bkendall(?:'s)?\s+tau\b", re.IGNORECASE)),
    ("wasserstein", re.compile(r"\bwasserstein\s+distance\b", re.IGNORECASE)),
    ("brier_score", re.compile(r"\bbrier\s+(?:score|skill)\b", re.IGNORECASE)),
    ("auroc", re.compile(r"\b(?:auroc|roc[\s-]auc)\b", re.IGNORECASE)),
)

_SIMPLER_METHOD_HINT_RE = re.compile(
    r"(unadj|ols|linear|cc|complete_case|iid|naive|arm_a|arm_b|classic|standard|base)",
    re.IGNORECASE,
)


def _card(
    *,
    claim_id: str,
    section_scope: Sequence[str],
    estimand: str,
    population: str,
    sample_stage: str,
    val_keys: Mapping[str, str],
    val_rendered: Mapping[str, str],
    printed_in: str,
    computed_facts: Mapping[str, Any],
    allowed_interpretation: str,
    explicit_prohibitions: Sequence[str],
) -> dict[str, Any]:
    dedup: list[str] = []
    for p in explicit_prohibitions:
        s = str(p or "").strip()
        if s and s not in dedup:
            dedup.append(s)
    return {
        "claim_id": claim_id,
        "family": "simulation",
        "section_scope": list(section_scope),
        "estimand": estimand,
        "population": population,
        "sample_stage": sample_stage,
        "val_keys": dict(val_keys),
        "val_rendered": dict(val_rendered),
        "printed_in": printed_in,
        "computed_facts": dict(computed_facts),
        "allowed_interpretation": allowed_interpretation,
        "explicit_prohibitions": dedup,
    }


def _lookup_val(val_index: Mapping[str, str], candidates: Sequence[str]) -> tuple[str | None, str | None]:
    for k in candidates:
        if k in val_index:
            return f"\\val{{{k}}}", str(val_index[k])
    low = {k.lower(): k for k in val_index}
    for k in candidates:
        hit = low.get(k.lower())
        if hit is not None:
            return f"\\val{{{hit}}}", str(val_index[hit])
    return None, None


def compile_methodology_claim_cards(
    *,
    spec: Mapping[str, Any],
    dr: Mapping[str, Any],
    res: Mapping[str, Any],
    val_index: Mapping[str, str],
    display_schemas: Mapping[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Compile the 5 mandatory QMARS V8 Methodology Claim Cards."""
    cards: list[dict[str, Any]] = []
    sim_cells = res.get("simulation_cells") if isinstance(res.get("simulation_cells"), Mapping) else {}
    methods = [str(m) for m in (res.get("methods") or []) if str(m).strip()]
    if not methods and sim_cells:
        first_map = next(iter(sim_cells.values()))
        if isinstance(first_map, Mapping):
            methods = [str(m) for m in first_map.keys()]

    proto_sha = str(res.get("protocol_sha256") or spec.get("protocol_sha256") or "").strip()
    memo_sha = str(res.get("gap_memo_sha256") or spec.get("gap_memo_sha256") or "").strip()
    exec_r = int(res.get("replications_executed") or spec.get("replications_executed") or 0)
    frozen_r = int(
        res.get("target_replications")
        or spec.get("target_replications")
        or exec_r
    )
    has_deviation = bool(res.get("exploratory_deviation")) or (frozen_r > 0 and exec_r != frozen_r)
    spec_extra = spec.get("extra") if isinstance(spec.get("extra"), Mapping) else {}
    preregister = bool(
        res.get("preregister")
        if "preregister" in res
        else spec_extra.get("preregister", spec.get("preregister", False))
    )

    # ------------------------------------------------------------------
    # 1. CLM_METH_PROVENANCE_AND_DEVIATIONS
    # ------------------------------------------------------------------
    vk_prov: dict[str, str] = {}
    vr_prov: dict[str, str] = {}
    mk_exec, mr_exec = _lookup_val(val_index, ("results.replications_executed", "data_report.replications_executed"))
    if mk_exec and mr_exec is not None:
        vk_prov["executed_replications"] = mk_exec
        vr_prov["executed_replications"] = mr_exec
    mk_targ, mr_targ = _lookup_val(val_index, ("results.target_replications", "research_spec.target_replications"))
    if mk_targ and mr_targ is not None:
        vk_prov["frozen_replications"] = mk_targ
        vr_prov["frozen_replications"] = mr_targ

    prov_prohibs = [
        "NEVER print raw boolean or snake_case code flags in reader prose (STRICTLY FORBIDDEN: `exploratory_deviation = TRUE`, `exploratory_deviation = True`, `exploratory_deviation`, `verify_frozen`, `simulation_cells`, `results.json`).",
    ]
    if preregister:
        prov_prohibs.append(
            f"NEVER alter or truncate the frozen 64-character ADEMP protocol SHA-256 digest (`{proto_sha}`) in the Methods provenance statement."
        )
    else:
        prov_prohibs.append(
            "STANDARD SOCIAL-SCIENCE FRAMING (PREREGISTRATION OFF BY DEFAULT): Do NOT claim formal preregistration, "
            "do NOT force 'Preregistered ADEMP' into section headings, and do NOT print raw 64-character SHA-256 hex digests "
            "in reader-facing prose (cryptographic pipeline lineage is tracked automatically in background provenance artifacts)."
        )
    if has_deviation:
        target_phrase = "preregistered/frozen" if preregister else "planned design"
        prov_prohibs.append(
            f"MANDATORY DEVIATION DISCLOSURE: Executed replications ({exec_r:,}) differ from the {target_phrase} target ({frozen_r:,}). "
            f"You MUST explicitly state BOTH integer counts ({exec_r:,} executed vs. {frozen_r:,} {target_phrase} target) in plain English; "
            f"NEVER omit the target {frozen_r:,} and NEVER claim full target sample size was executed."
        )
        prov_allowed = (
            f"Disclose in plain English that this exploratory/reduced run executed {exec_r:,} Monte Carlo replications "
            f"compared against the {target_phrase} target of {frozen_r:,} replications."
        )
    else:
        prov_prohibs.append(
            f"Executed replications ({exec_r:,}) match the design target ({frozen_r:,}) with zero deviations; NEVER invent a design deviation."
        )
        prov_allowed = (
            f"State that all {exec_r:,} Monte Carlo replications were executed as designed with zero deviations"
            + (f" from frozen protocol `{proto_sha[:16]}...`." if preregister else ".")
        )

    cards.append(
        _card(
            claim_id="CLM_METH_PROVENANCE_AND_DEVIATIONS",
            section_scope=["Abstract", "Method", "Results", "Discussion", "Limitations"],
            estimand="Study design provenance & replication count consistency contract",
            population="Full Monte Carlo simulation study",
            sample_stage="protocol_provenance",
            val_keys=vk_prov,
            val_rendered=vr_prov,
            printed_in="Table 1 (tab:sim_tab1_performance)",
            computed_facts={
                "preregister_mode": preregister,
                "protocol_sha256": proto_sha,
                "gap_memo_sha256": memo_sha,
                "frozen_replications": frozen_r,
                "executed_replications": exec_r,
                "has_replication_deviation": has_deviation,
                "deviations": list(res.get("deviations") or ()),
            },
            allowed_interpretation=prov_allowed,
            explicit_prohibitions=prov_prohibs,
        )
    )

    # ------------------------------------------------------------------
    # 2. CLM_METH_PAIRWISE_2XMCSE_MATRIX (+ R2 CLM_PRACTICAL_NEGLIGIBLE_VS_PAIRED_WIN)
    # ------------------------------------------------------------------
    named_blocks = res.get("named_contrasts")
    paired_blocks = res.get("paired_contrasts")
    pairwise_list = res.get("pairwise_comparisons") if isinstance(res.get("pairwise_comparisons"), list) else []
    ties_summary: list[str] = []
    wins_summary: list[str] = []
    practical_negligible_paired_wins: list[str] = []
    paired_rmse_lookup: dict[tuple[str, str, str], tuple[float, float, bool]] = {}

    if isinstance(named_blocks, Mapping) and named_blocks:
        for dgp_id, pair_map in sorted(named_blocks.items()):
            if not isinstance(pair_map, Mapping):
                continue
            for pair_key, metric_map in sorted(pair_map.items()):
                if not isinstance(metric_map, Mapping):
                    continue
                parts = str(pair_key).split("_vs_", 1)
                ma = parts[0] if len(parts) == 2 else str(pair_key)
                mb = parts[1] if len(parts) == 2 else ""
                for m_tag in ("rmse", "abs_bias", "coverage"):
                    m_obj = metric_map.get(m_tag)
                    if not isinstance(m_obj, Mapping) or "exceeds_2mcse" not in m_obj:
                        continue
                    ma_rec = str(m_obj.get("method_a") or ma)
                    mb_rec = str(m_obj.get("method_b") or mb)
                    d_val = abs(
                        float(
                            m_obj.get("abs_diff")
                            if m_obj.get("abs_diff") is not None
                            else (m_obj.get("diff_a_minus_b") or m_obj.get("difference_a_minus_b") or 0.0)
                        )
                    )
                    twosig = float(m_obj.get("threshold_2mcse") or 0.0)
                    ex_bool = bool(m_obj.get("exceeds_2mcse"))
                    win_name = str(m_obj.get("winner") or f"{ma_rec} vs {mb_rec}")
                    if m_tag == "rmse" and ma_rec and mb_rec:
                        paired_rmse_lookup[(str(dgp_id), ma_rec, mb_rec)] = (d_val, twosig, ex_bool)
                        paired_rmse_lookup[(str(dgp_id), mb_rec, ma_rec)] = (d_val, twosig, ex_bool)
                    if ex_bool:
                        wins_summary.append(f"{dgp_id}/{m_tag}: {win_name} (|delta|={d_val:.4f} > 2*MCSE={twosig:.4f})")
                        if m_tag in ("rmse", "abs_bias") and d_val < 0.003:
                            practical_negligible_paired_wins.append(
                                f"{dgp_id}/{m_tag}: {ma_rec} vs {mb_rec} (|delta|={d_val:.4f} > paired 2*MCSE={twosig:.5f}, winner={win_name})"
                            )
                    else:
                        ties_summary.append(f"{dgp_id}/{m_tag}: {ma_rec} vs {mb_rec} TIE (|delta|={d_val:.4f} <= 2*MCSE={twosig:.4f})")
    elif isinstance(paired_blocks, Mapping) and paired_blocks:
        for dgp_id, blk in sorted(paired_blocks.items()):
            contrasts = blk.get("contrasts") if isinstance(blk, Mapping) else (blk if isinstance(blk, list) else [])
            for c in contrasts or []:
                if not isinstance(c, Mapping):
                    continue
                ma, mb = str(c.get("method_a")), str(c.get("method_b"))
                for m_tag, ex_key, win_key, d_key, mcse_key in (
                    ("rmse", "rmse_exceeds_2x_mcse", "rmse_winner", "delta_rmse", "mcse_delta_rmse"),
                    ("abs_bias", "abs_bias_exceeds_2x_mcse", "abs_bias_winner", "delta_abs_bias", "mcse_delta_abs_bias"),
                    ("coverage", "coverage_exceeds_2x_mcse", "coverage_winner", "delta_coverage", "mcse_delta_coverage"),
                ):
                    if ex_key not in c:
                        continue
                    d_val = abs(float(c.get(d_key) or 0.0))
                    twosig = 2.0 * float(c.get(mcse_key) or 0.0)
                    ex_bool = bool(c.get(ex_key))
                    if m_tag == "rmse":
                        paired_rmse_lookup[(str(dgp_id), ma, mb)] = (d_val, twosig, ex_bool)
                        paired_rmse_lookup[(str(dgp_id), mb, ma)] = (d_val, twosig, ex_bool)
                    if ex_bool:
                        wins_summary.append(f"{dgp_id}/{m_tag}: {c.get(win_key)} (|delta|={d_val:.4f} > 2*MCSE={twosig:.4f})")
                        if m_tag in ("rmse", "abs_bias") and d_val < 0.003:
                            practical_negligible_paired_wins.append(
                                f"{dgp_id}/{m_tag}: {ma} vs {mb} (|delta|={d_val:.4f} > paired 2*MCSE={twosig:.5f}, winner={c.get(win_key)})"
                            )
                    else:
                        ties_summary.append(f"{dgp_id}/{m_tag}: {ma} vs {mb} TIE (|delta|={d_val:.4f} <= 2*MCSE={twosig:.4f})")
    else:
        for c in pairwise_list:
            if not isinstance(c, Mapping):
                continue
            dgp_id = str(c.get("dgp_id"))
            m_tag = str(c.get("metric"))
            ma, mb = str(c.get("method_a")), str(c.get("method_b"))
            d_val = abs(float(c.get("difference_a_minus_b") or 0.0))
            twosig = float(c.get("threshold_2mcse") or 0.0)
            if bool(c.get("exceeds_2mcse")):
                wins_summary.append(f"{dgp_id}/{m_tag}: {c.get('winner')} (|delta|={d_val:.4f} > 2*MCSE={twosig:.4f})")
                if m_tag in ("rmse", "abs_bias") and d_val < 0.003:
                    practical_negligible_paired_wins.append(
                        f"{dgp_id}/{m_tag}: {ma} vs {mb} (|delta|={d_val:.4f} > 2*MCSE={twosig:.5f}, winner={c.get('winner')})"
                    )
            else:
                ties_summary.append(f"{dgp_id}/{m_tag}: {ma} vs {mb} TIE (|delta|={d_val:.4f} <= 2*MCSE={twosig:.4f})")

    contrast_mode = (
        "paired"
        if ((isinstance(named_blocks, Mapping) and named_blocks) or (isinstance(paired_blocks, Mapping) and paired_blocks))
        else "unpaired"
    )
    extreme_variance_cells: list[str] = []
    for dgp_id, arm_map in sim_cells.items():
        if not isinstance(arm_map, Mapping):
            continue
        by_grp: dict[str, list[tuple[str, float]]] = {}
        for m_name, rec in arm_map.items():
            if isinstance(rec, Mapping) and not is_oracle_arm(str(m_name)):
                ese = float(rec.get("empirical_se") or 0.0)
                if ese > 1e-10:
                    by_grp.setdefault(_comparable_estimand_group(str(m_name)), []).append((str(m_name), ese))
        for grp_k, items in by_grp.items():
            if len(items) >= 2:
                lo_m, lo_se = min(items, key=lambda t: t[1])
                hi_m, hi_se = max(items, key=lambda t: t[1])
                rat = hi_se / max(lo_se, 1e-10)
                if rat > 5.0:
                    extreme_variance_cells.append(
                        f"{dgp_id} ({grp_k}): {hi_m} empirical SE={hi_se:.3f} vs {lo_m} empirical SE={lo_se:.3f} ({rat:.1f}x ratio)"
                    )

    mcse_prohibs = [
        "STRICT 2xMCSE WINNER PROHIBITION: NEVER declare one estimator superior, more accurate, or lower-error than another in any DGP cell where |Delta| <= 2 * MCSE_delta; call it statistically indistinguishable within Monte Carlo uncertainty.",
        f"CONTRAST MCSE MODE ({contrast_mode.upper()}): Cite ONLY `\\val{{results.named_contrasts.<scenario>.<armA>_vs_<armB>.<metric>.threshold_2mcse}}` so prose thresholds match the {contrast_mode} 2xMCSE verdict matrix identically.",
    ]
    if ties_summary:
        mcse_prohibs.append("Pairs locked as statistical TIES (MUST NOT declare a winner): " + "; ".join(ties_summary[:10]))
    if practical_negligible_paired_wins:
        mcse_prohibs.append(
            "CLM_PRACTICAL_NEGLIGIBLE_VS_PAIRED_WIN (3-DECIMAL ROUNDED NEAR-EQUALITY WITH PAIRED 2xMCSE SEPARATION): "
            "The following contrasts differ by < 0.003 (appearing equal or within 0.002 at 3 decimals) YET exceed paired "
            "2xMCSE due to positive across-arm replicate correlation — NEVER say they 'tie on RMSE' or call them a "
            "'statistical tie'; instead state that they 'differ by less than 0.002 on RMSE, though statistically "
            "distinguishable under paired replications': " + "; ".join(practical_negligible_paired_wins[:10])
        )
    if extreme_variance_cells:
        mcse_prohibs.append(
            "MANDATORY EXTREME VARIANCE DISCLOSURE (>5x SE ratio): Results MUST explicitly note and explain the finite-sample SE inflation in: "
            + "; ".join(extreme_variance_cells[:6])
        )

    cards.append(
        _card(
            claim_id="CLM_METH_PAIRWISE_2XMCSE_MATRIX",
            section_scope=["Abstract", "Results", "Discussion"],
            estimand="Pairwise 2xMCSE dominance and statistical-tie matrix",
            population="All evaluated DGP x estimator pairs",
            sample_stage="pairwise_mcse_matrix",
            val_keys={},
            val_rendered={},
            printed_in="Table 1 (tab:sim_tab1_performance)",
            computed_facts={
                "contrast_mode": contrast_mode,
                "n_separable_contrasts": len(wins_summary),
                "n_indistinguishable_ties": len(ties_summary),
                "n_practical_negligible_paired_wins": len(practical_negligible_paired_wins),
                "separable_contrasts_preview": wins_summary[:14],
                "indistinguishable_ties_preview": ties_summary[:14],
                "practical_negligible_paired_wins_preview": practical_negligible_paired_wins[:14],
                "extreme_variance_cells": extreme_variance_cells,
            },
            allowed_interpretation=(
                f"{len(wins_summary)} pairwise contrast(s) exceed 2xMCSE separation while "
                f"{len(ties_summary)} contrast(s) are statistically indistinguishable ties within 2xMCSE."
            ),
            explicit_prohibitions=mcse_prohibs,
        )
    )
    if practical_negligible_paired_wins:
        cards.append(
            _card(
                claim_id="CLM_PRACTICAL_NEGLIGIBLE_VS_PAIRED_WIN",
                section_scope=["Abstract", "Results", "Discussion"],
                estimand="Practical magnitude (< 0.003) vs. replicate-paired 2xMCSE statistical separation",
                population="Contrasts with |Delta| < 0.003 and exceeds_2mcse == True",
                sample_stage="pairwise_mcse_practical_vs_statistical",
                val_keys={},
                val_rendered={},
                printed_in="Table 1 (tab:sim_tab1_performance)",
                computed_facts={
                    "n_contrasts": len(practical_negligible_paired_wins),
                    "contrasts": practical_negligible_paired_wins[:20],
                },
                allowed_interpretation=(
                    "State that the estimators differ by less than 0.002 on RMSE (practically negligible), "
                    "though statistically distinguishable under paired replications."
                ),
                explicit_prohibitions=[
                    "NEVER summarize any contrast in `contrasts` as 'tying on RMSE', 'ties on RMSE', or 'statistically indistinguishable': "
                    + "; ".join(practical_negligible_paired_wins[:10])
                ],
            )
        )

    # ------------------------------------------------------------------
    # 3. CLM_METH_NON_WIN_BOUNDARY
    # ------------------------------------------------------------------
    non_win_cells: list[str] = []
    if sim_cells:
        base_dgp = select_baseline_dgp_id(sim_cells)
        for dgp_id, arm_map in sim_cells.items():
            if not isinstance(arm_map, Mapping):
                continue
            non_oracle = {m: rec for m, rec in arm_map.items() if isinstance(rec, Mapping) and not is_oracle_arm(m)}
            if len(non_oracle) < 2:
                continue
            simpler = [m for m in non_oracle if _SIMPLER_METHOD_HINT_RE.search(m)]
            complex_arms = [m for m in non_oracle if m not in simpler]
            if not simpler or not complex_arms:
                ordered_m = list(non_oracle.keys())
                simpler = [ordered_m[0]]
                complex_arms = ordered_m[1:]
            best_simple = min(simpler, key=lambda m: float(non_oracle[m].get("rmse", 999.0)))
            best_complex = min(complex_arms, key=lambda m: float(non_oracle[m].get("rmse", 999.0)))
            rs = float(non_oracle[best_simple].get("rmse", 0.0))
            rc = float(non_oracle[best_complex].get("rmse", 0.0))
            paired_hit = paired_rmse_lookup.get((str(dgp_id), str(best_simple), str(best_complex)))
            if paired_hit is not None:
                d_paired, comb_2sig, ex_paired = paired_hit
                if not ex_paired or rs < rc:
                    verdict = "outperforms" if (ex_paired and rs < rc) else "ties within paired 2xMCSE"
                    non_win_cells.append(
                        f"{dgp_id}: {best_simple} (RMSE={rs:.3f}) {verdict} vs {best_complex} (RMSE={rc:.3f}, paired 2*MCSE={comb_2sig:.4f})"
                    )
                elif d_paired < 0.003 or dgp_id == base_dgp:
                    non_win_cells.append(
                        f"{dgp_id}: {best_simple} (RMSE={rs:.3f}) differs by <0.003 practically vs {best_complex} "
                        f"(RMSE={rc:.3f}), though statistically distinguishable under paired replications (paired 2*MCSE={comb_2sig:.4f}; NOT a tie)"
                    )
            else:
                ms = float(non_oracle[best_simple].get("rmse_mcse", 0.0))
                mc = float(non_oracle[best_complex].get("rmse_mcse", 0.0))
                comb_2sig = 2.0 * ((ms ** 2 + mc ** 2) ** 0.5)
                if rs <= rc + comb_2sig or dgp_id == base_dgp:
                    verdict = "outperforms or ties" if rs <= rc + comb_2sig else "serves as validity baseline"
                    non_win_cells.append(
                        f"{dgp_id}: {best_simple} (RMSE={rs:.3f}) {verdict} vs {best_complex} (RMSE={rc:.3f}, 2*MCSE={comb_2sig:.3f})"
                    )

    declared_boundaries = [str(x) for x in (spec.get("confounding_or_bias_scenarios") or ()) if str(x).strip()]
    cards.append(
        _card(
            claim_id="CLM_METH_NON_WIN_BOUNDARY",
            section_scope=["Abstract", "Introduction", "Results", "Discussion", "Limitations"],
            estimand="Boulesteix et al. (2013) neutrality & non-win boundary",
            population="Baseline validity and boundary DGP regimes",
            sample_stage="neutrality_boundary",
            val_keys={},
            val_rendered={},
            printed_in="Table 1 (tab:sim_tab1_performance)",
            computed_facts={
                "empirical_non_win_cells": non_win_cells,
                "preregistered_boundary_scenarios": declared_boundaries,
            },
            allowed_interpretation=(
                "Report regime-conditional trade-offs showing explicitly where simpler baseline estimators "
                "tie within 2xMCSE or outperform more complex estimators."
            ),
            explicit_prohibitions=[
                "NEVER claim any estimator uniformly dominates across ALL scenarios or regimes ('uniformly superior', 'best across all cells') unless every single DGP cell exceeds 2xMCSE in its favor.",
                "MUST explicitly report the non-win boundary cell(s) in Results and Discussion: "
                + ("; ".join(non_win_cells[:6]) if non_win_cells else "; ".join(declared_boundaries[:4]) or "baseline validity regime"),
            ],
        )
    )

    # ------------------------------------------------------------------
    # 4. CLM_METH_METRIC_AND_ORACLE_INVENTORY
    # ------------------------------------------------------------------
    metric_keys_seen: set[str] = set()
    for arm_map in sim_cells.values():
        if isinstance(arm_map, Mapping):
            for rec in arm_map.values():
                if isinstance(rec, Mapping):
                    metric_keys_seen.update(str(k) for k in rec.keys())

    oracle_arms = [m for m in methods if is_oracle_arm(m)]
    non_oracle_arms = [m for m in methods if not is_oracle_arm(m)]

    # Inspect frozen display_schemas if already compiled, else standard Table 1 / Figure 1 contract
    tab1_cols = [
        "Scenario",
        "Estimator",
        "Bias (MCSE)",
        "RMSE (MCSE)",
        "Emp. SE (MCSE)",
        "Mod. SE",
        "95% Cov. (MCSE)",
        "Conv.",
    ]
    if isinstance(display_schemas, Mapping):
        for t in display_schemas.get("tables") or []:
            if isinstance(t, Mapping) and str(t.get("display_id")) == "sim_tab1_performance":
                if t.get("printed_columns"):
                    tab1_cols = [str(c) for c in t["printed_columns"]]

    inv_prohibs = [
        "STRICT METRIC INVENTORY LOCK: Report ONLY metrics actually present in `results.json` and Table 1 "
        f"({sorted(metric_keys_seen)}). NEVER mention or claim uncomputed metrics such as Spearman rank correlation, "
        "Kendall's tau, Wasserstein distance, Brier score, or AUROC unless explicitly present in that list.",
        "TABLE 1 MCSE NOTE ACCURACY: In Table 1, ONLY Bias, RMSE, Empirical SE, and Coverage carry MCSEs in parentheses; "
        "`Mod. SE` (mean model SE) and `Conv.` (convergence proportion) do NOT have MCSEs. NEVER state that 'all columns' "
        "or 'every metric in Table 1' is accompanied by an MCSE.",
    ]
    if oracle_arms:
        inv_prohibs.append(
            f"ORACLE DISPLAY CONSISTENCY LOCK: Oracle benchmark arm(s) {oracle_arms} ARE INCLUDED in Table 1 and Figure 1 "
            "(with finite-sample empirical estimates and coverage) and EXCLUDED ONLY from real-data Table 2 / Figure 2 "
            "(where population truth is unobserved). NEVER claim that the Oracle arm was excluded or omitted from Table 1, "
            "Figure 1, or simulation coverage evaluation!"
        )
    else:
        inv_prohibs.append(
            "No Oracle benchmark arm was included in this simulation; NEVER reference an Oracle arm in prose."
        )

    cards.append(
        _card(
            claim_id="CLM_METH_METRIC_AND_ORACLE_INVENTORY",
            section_scope=["Abstract", "Method", "Results", "Discussion"],
            estimand="Exact recorded simulation metric & Oracle arm display inventory",
            population="Table 1, Figure 1, and results.json",
            sample_stage="metric_and_display_inventory",
            val_keys={},
            val_rendered={},
            printed_in="Table 1 (tab:sim_tab1_performance), Figure 1 (fig:sim_fig1_performance)",
            computed_facts={
                "recorded_cell_metric_fields": sorted(metric_keys_seen),
                "table1_printed_columns": tab1_cols,
                "columns_with_mcse": ["Bias", "RMSE", "Emp. SE", "Coverage"],
                "columns_without_mcse": ["Mod. SE", "Conv."],
                "competing_non_oracle_arms": non_oracle_arms,
                "oracle_arms_in_table1_and_figure1": oracle_arms,
            },
            allowed_interpretation=(
                f"Table 1 and Figure 1 evaluate {len(methods)} arm(s) ({non_oracle_arms}"
                + (f" plus Oracle benchmark {oracle_arms}" if oracle_arms else "")
                + ") on Bias, RMSE, Empirical SE, Model SE, Coverage, and Convergence."
            ),
            explicit_prohibitions=inv_prohibs,
        )
    )

    # ------------------------------------------------------------------
    # 5. CLM_METH_EMPIRICAL_SCOPE
    # ------------------------------------------------------------------
    emp = res.get("empirical_illustration") if isinstance(res.get("empirical_illustration"), Mapping) else {}
    if emp:
        ds_id = str(emp.get("dataset_id") or "")
        raw_n = int(emp.get("raw_n") or 0)
        ana_n = int(emp.get("analytic_n") or 0)
        n_cl = int(emp.get("n_clusters") or 0)
        scope = str(emp.get("causal_or_descriptive_scope") or "observational_non_causal_method_illustration")
        w_spec = str(emp.get("weight_spec") or "unweighted_sample")
        cl_spec = str(emp.get("cluster_spec") or "unclustered_individual")
        excl_oracles = list(emp.get("excluded_simulation_only_oracle_arms") or ())
        emp_arms = list((emp.get("arms") or {}).keys())

        vk_emp: dict[str, str] = {}
        vr_emp: dict[str, str] = {}
        for alias, cands in (
            ("raw_n", ("results.empirical_illustration.raw_n",)),
            ("analytic_n", ("results.empirical_illustration.analytic_n",)),
            ("n_clusters", ("results.empirical_illustration.n_clusters",)),
            ("max_arm_divergence", ("results.empirical_illustration.max_arm_divergence",)),
        ):
            mk, mr = _lookup_val(val_index, cands)
            if mk and mr is not None:
                vk_emp[alias] = mk
                vr_emp[alias] = mr

        emp_prohibs = [
            f"Bind exact sample sizes via locked macros: raw N = {raw_n:,} (`\\val{{results.empirical_illustration.raw_n}}`) "
            f"and analytic n = {ana_n:,} (`\\val{{results.empirical_illustration.analytic_n}}`). NEVER conflate raw N and analytic n.",
            "Because true population parameters are unobserved in real empirical data, NEVER claim the empirical illustration "
            "proves one estimator has lower true bias or higher true coverage than another; frame Table 2 / Figure 2 strictly "
            "as real-data method sensitivity and estimator divergence.",
        ]
        if scope != "experimental_rct_contrast":
            emp_prohibs.append(
                f"NON-CAUSAL OBSERVATIONAL DISCIPLINE: Dataset `{ds_id}` is analyzed under `{scope}`. "
                "NEVER make unhedged causal effect claims ('tutoring caused', 'treatment increased') from Table 2 / Figure 2."
            )
        if excl_oracles:
            emp_prohibs.append(
                f"Simulation-only Oracle arm(s) {excl_oracles} do not exist on real dataset `{ds_id}` and do NOT appear in Table 2 or Figure 2."
            )
        emp_printed = "Table 2 (tab:emp_tab2_illustration), Figure 2 (fig:emp_fig2_illustration)"
        emp_facts: dict[str, Any] = {
            "executed": True,
            "dataset_id": ds_id,
            "dataset_full_name": emp.get("dataset_full_name"),
            "raw_n": raw_n,
            "analytic_n": ana_n,
            "n_clusters": n_cl,
            "cluster_spec": cl_spec,
            "weight_spec": w_spec,
            "outcome_variable": emp.get("outcome_variable"),
            "focal_contrast_variable": emp.get("focal_contrast_variable"),
            "causal_or_descriptive_scope": scope,
            "evaluated_arms": emp_arms,
            "excluded_oracle_arms": excl_oracles,
        }
        emp_allowed = (
            f"Illustrate practical estimator divergence on `{ds_id}` (raw N={raw_n:,}, analytic n={ana_n:,}, "
            f"{cl_spec}, {w_spec}) under `{scope}`."
        )
    else:
        vk_emp, vr_emp = {}, {}
        emp_printed = "not_executed"
        emp_facts = {"executed": False, "dataset_id": spec.get("dataset")}
        emp_allowed = "No real-data empirical illustration was executed in this run; discuss real-data transfer strictly as future work."
        emp_prohibs = [
            "No real-data empirical illustration was executed (`results.empirical_illustration` is absent); NEVER fabricate real-data point estimates or claim Table 2 / Figure 2 was estimated."
        ]

    cards.append(
        _card(
            claim_id="CLM_METH_EMPIRICAL_SCOPE",
            section_scope=["Abstract", "Method", "Results", "Discussion", "Limitations"],
            estimand="Real-data empirical illustration scope, sample sizes, and non-causal discipline",
            population=str(emp.get("dataset_full_name") or emp.get("dataset_id") or "Empirical illustration"),
            sample_stage="empirical_illustration",
            val_keys=vk_emp,
            val_rendered=vr_emp,
            printed_in=emp_printed,
            computed_facts=emp_facts,
            allowed_interpretation=emp_allowed,
            explicit_prohibitions=emp_prohibs,
        )
    )

    from src.research.archetypes import build_archetype_claim_card

    cards.append(
        build_archetype_claim_card(
            gap_type=str(res.get("gap_type") or spec.get("gap_type") or "neutral_comparison"),
            spec=spec,
            res=res,
            val_index=val_index,
        )
    )
    return cards


def _extract_sentences(rendered_text: str) -> list[str]:
    prose_lines: list[str] = []
    for raw_line in (rendered_text or "").splitlines():
        ls = raw_line.strip()
        if not ls or ls.startswith("=== PAGE "):
            prose_lines.append("\n")
            continue
        # Separate standalone short headings / title / byline lines that lack terminal punctuation
        if len(ls) < 85 and not ls.endswith((".", "!", "?", ",", ";", ":")):
            if re.match(r"^(?:Abstract|\d+(?:\.\d+)*\s+[A-Z]|Target Venue:|QMARS\s+V8)", ls):
                prose_lines.append("\n")
                continue
        prose_lines.append(ls)

    paragraphs = re.split(r"\n\s*\n+", "\n".join(prose_lines))
    out: list[str] = []
    for para in paragraphs:
        clean_p = re.sub(r"\s+", " ", para).strip()
        if not clean_p:
            continue
        for sent in re.split(r"(?<=[.!?])\s+", clean_p):
            s = sent.strip()
            if len(s) >= 15 and s.endswith((".", "!", "?")):
                out.append(s)
    return out


def _short_quote(sentence: str, max_words: int = 34) -> str:
    words = sentence.split()
    if len(words) <= max_words:
        return " ".join(words)
    return " ".join(words[:max_words])


def audit_methodology_prose_deterministically(
    *,
    rendered_text: str,
    results_obj: Mapping[str, Any],
    spec_obj: Mapping[str, Any],
) -> list[dict[str, Any]]:
    """Deterministically detect methodology prose-vs-record contradictions for Step `(d3)`.

    Catches all 3 pre-V8 smoke-run error classes plus raw code identifiers:
      1. Omitted frozen replication target when `replications_executed != target_replications`.
      2. Claiming an Oracle arm was excluded/omitted from Table 1 / Figure 1 / coverage when present.
      3. Table 1 MCSE overgeneralization ("all metrics/columns report MCSEs") & uncomputed metrics
         (e.g., Spearman rank correlation when absent from `results.json`).
      4. Raw boolean/code flags in prose (`exploratory_deviation = TRUE`, `simulation_cells`, `results.json`).
    """
    findings: list[dict[str, Any]] = []
    sentences = _extract_sentences(rendered_text)
    if not sentences:
        return findings

    sim_cells = results_obj.get("simulation_cells") if isinstance(results_obj.get("simulation_cells"), Mapping) else {}
    methods = [str(m) for m in (results_obj.get("methods") or [])]
    if not methods and sim_cells:
        first_map = next(iter(sim_cells.values()))
        if isinstance(first_map, Mapping):
            methods = [str(m) for m in first_map.keys()]
    oracle_arms = [m for m in methods if is_oracle_arm(m)]

    exec_r = int(results_obj.get("replications_executed") or 0)
    frozen_r = int(
        results_obj.get("target_replications")
        or spec_obj.get("target_replications")
        or exec_r
    )
    has_dev = bool(results_obj.get("exploratory_deviation")) or (frozen_r > 0 and exec_r != frozen_r)

    metric_keys: set[str] = set()
    for arm_map in sim_cells.values():
        if isinstance(arm_map, Mapping):
            for rec in arm_map.values():
                if isinstance(rec, Mapping):
                    metric_keys.update(str(k).lower() for k in rec.keys())

    # 1. Check deviation disclosure includes frozen_r
    if has_dev and frozen_r > 0:
        frozen_plain = str(frozen_r)
        frozen_comma = f"{frozen_r:,}"
        if frozen_plain not in rendered_text and frozen_comma not in rendered_text:
            # Prefer Methods body sentence mentioning exploratory/dry-run/replications over Abstract
            rep_sents = [
                s
                for s in sentences
                if re.search(r"\b(?:replications?|exploratory|dry[\s-]run|preregistered)\b", s, re.IGNORECASE)
            ]
            body_pref = [
                s
                for s in rep_sents
                if re.search(r"\b(?:exploratory|dry[\s-]run|executed|following)\b", s, re.IGNORECASE)
            ]
            target_sent = (body_pref[0] if body_pref else (rep_sents[-1] if rep_sents else sentences[0]))
            findings.append(
                {
                    "severity": "error",
                    "page": 1,
                    "quote": _short_quote(target_sent),
                    "record": f"results.target_replications={frozen_r}, results.replications_executed={exec_r}",
                    "why": (
                        f"Executed replications ({exec_r:,}) deviate from the frozen preregistered target ({frozen_r:,}); "
                        "disclose both counts in plain English using \\val{results.replications_executed} and \\val{results.target_replications}."
                    ),
                }
            )

    for sent in sentences:
        low = sent.lower()

        # 2. Oracle exclusion contradiction when Oracle IS in Table 1 / Figure 1
        if oracle_arms and "oracle" in low:
            if re.search(
                r"\b(?:exclud(?:e|ed|ing)|omit(?:s|ted|ting)|not\s+(?:shown|included|reported|plotted|tabulated))\b",
                low,
            ) and not re.search(r"\b(?:table\s*2|figure\s*2|empirical|real[\s-]data)\b", low):
                findings.append(
                    {
                        "severity": "error",
                        "page": None,
                        "quote": _short_quote(sent),
                        "record": f"results.methods={methods} (Oracle arm {oracle_arms} is included in Table 1 and Figure 1)",
                        "why": (
                            f"Sentence claims Oracle arm {oracle_arms} was excluded from simulation displays/coverage, "
                            "contradicting Table 1 and Figure 1 which include the Oracle arm (Oracle is excluded only from real-data Table 2/Figure 2)."
                        ),
                    }
                )

        # 3a. Table 1 MCSE overgeneralization ("all columns/metrics in Table 1 have MCSEs")
        if "mcse" in low and re.search(
            r"\b(?:all|every)\s+(?:columns?|metrics?|statistics?|measures?|entries)\b.*\bmcses?\b",
            low,
        ):
            findings.append(
                {
                    "severity": "error",
                    "page": None,
                    "quote": _short_quote(sent),
                    "record": "Table 1 columns: Bias (MCSE), RMSE (MCSE), Emp. SE (MCSE), Mod. SE [no MCSE], Cov. (MCSE), Conv. [no MCSE]",
                    "why": (
                        "Overgeneralizes MCSE reporting to all metrics/columns, whereas Model SE mean and Convergence rate "
                        "do not carry MCSEs in parentheses."
                    ),
                }
            )

        # 3b. Uncomputed secondary metrics (e.g., Spearman rank correlation)
        for m_name, pat in _UNCOMPUTED_METRIC_PATTERNS:
            if pat.search(sent) and not any(m_name in k for k in metric_keys):
                findings.append(
                    {
                        "severity": "error",
                        "page": None,
                        "quote": _short_quote(sent),
                        "record": f"results.simulation_cells recorded fields={sorted(metric_keys)}",
                        "why": (
                            f"Mentions uncomputed metric '{m_name}', which was never recorded in results.json or printed in Table 1."
                        ),
                    }
                )

        # 4. Raw code identifiers in reader prose
        if re.search(
            r"\b(?:exploratory_deviation\s*=\s*(?:true|false)|exploratory_deviation|simulation_cells|results\.json|data_report\.json|verify_frozen)\b",
            sent,
            re.IGNORECASE,
        ):
            findings.append(
                {
                    "severity": "error",
                    "page": None,
                    "quote": _short_quote(sent),
                    "record": "prohibition: zero raw pipeline/JSON identifiers in reader prose",
                    "why": "Contains raw pipeline/JSON identifier (e.g. exploratory_deviation or simulation_cells) instead of plain English.",
                }
            )

        # 5. First-person singular pronoun shift ("I evaluate", "I recommend", etc.) instead of plural academic voice ("we")
        if re.search(
            r"\bI\s+(?:evaluate|evaluated|examine|examined|recommend|conclude|find|found|compare|compared|show|note|observe|observed|assess|assessed|advise|report|define|defined|estimate|estimated|analyze|analyzed|investigate|propose|demonstrate)\b",
            sent,
        ):
            findings.append(
                {
                    "severity": "error",
                    "page": None,
                    "quote": _short_quote(sent),
                    "record": "voice contract: plural academic voice ('we', 'our') or third-person only; never singular 'I'",
                    "why": "Shifts into first-person singular ('I ...') instead of consistent plural academic voice ('we ...').",
                }
            )

    return findings
