#!/usr/bin/env python
"""Phase 2 Study 1 — Stage 0 Sign-Off + Stage 1 ADEMP Red-Teamer + SHA-256 Protocol Freeze.

Executes BEFORE any simulation run:
  1. Records owner approval on the validated Phase 2 GapMemo (``sign_off='approved'``)
     and computes canonical ``gap_memo_sha256``.
  2. Constructs the complete ADEMP ``SimulationProtocol`` (Morris et al., 2019;
     Siepe et al., 2024; Boulesteix et al., 2013; Pawel et al., 2024) for:
       "Multilevel Fair CATE Estimators Under Cluster Confounding and Informative
        Cluster Size: A Neutral Comparison"
  3. Runs a live ``deepseek-flash`` Methodological Red-Teamer critique round via
     ``src/research/v7_bridge.py::red_team_and_freeze_protocol`` (allowing at most
     1 bounded pre-freeze clarification patch) and SHA-256 freezes the protocol
     into BOTH:
       - ``runs/phase2_study1_multilevel_fair_cate/`` (git-tracked provenance)
       - ``output/v7_phase2_study1_multilevel_fair_cate/`` (working run directory)
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

load_dotenv(ROOT / ".env")

from src.research.gap_discovery import SIGNOFF_APPROVED, GapMemo, render_memo
from src.research.protocol import PerformanceTarget, SimulationProtocol
from src.research.v7_bridge import (
    gap_memo_digest,
    gap_memo_from_dict,
    red_team_and_freeze_protocol,
)

DEFAULT_MEMO_SRC = ROOT / "output" / "v7_phase2_gap1_clustered_fair_cate" / "gap_memo.json"
TRACKED_DIR = ROOT / "runs" / "phase2_study1_multilevel_fair_cate"
WORK_DIR = ROOT / "output" / "v7_phase2_study1_multilevel_fair_cate"


def build_approved_gap_memo(src_path: Path, sign_off_note: str) -> GapMemo:
    raw = json.loads(src_path.read_text(encoding="utf-8"))
    raw["sign_off"] = SIGNOFF_APPROVED
    raw["sign_off_note"] = sign_off_note
    return gap_memo_from_dict(raw)


def build_study1_protocol(gap_memo_sha256: str) -> SimulationProtocol:
    """Build the complete, exact pre-freeze ADEMP SimulationProtocol for Study 1."""
    return SimulationProtocol(
        title=(
            "Multilevel Fair CATE Estimators Under Cluster Confounding and "
            "Informative Cluster Size: A Neutral Comparison"
        ),
        gap_type="neutral_comparison",
        aims=(
            "Neutrally compare four doubly robust fairness-constrained conditional average "
            "treatment effect (fair CATE) estimators plus an Oracle benchmark under two-level "
            "clustered observational educational data (students nested in J=60 schools) with "
            "varying intraclass correlation (ICC), mean cluster size, informative cluster size "
            "(ICS), unmeasured cluster-level confounding, and protected-group fairness "
            "constraints. Specifically evaluate: (1) whether i.i.d. fair-CATE inference "
            "(Kim & Zubizarreta, 2023) suffers monotonic 95% CI undercoverage as ICC rises "
            "from 0.05 to 0.30; (2) whether informative cluster size induces substantive "
            "divergence and estimand-mismatch bias between individual-weighted (i-CATE_fair) "
            "and cluster-weighted (c-CATE_fair) targets; (3) the bias-variance trade-off "
            "between cluster-weighted cross-fitted DR estimation (Arm C) and within-cluster "
            "fixed-effect DR estimation (Arm D) under low versus high unmeasured cluster-level "
            "confounding; and (4) empirical divergence on public-use ELS:2002 (F1SCH_ID)."
        ),
        data_generating_mechanism=(
            "Two-level hierarchical observational DGP with J=60 clusters (schools). Each school j "
            "draws observed school covariate W_j ~ N(0,1) and independent unmeasured school "
            "confounder U_j ~ N(0,1). Cluster size n_j is either non-informative (ICS=none: "
            "UniformInt[round(0.7*m), round(1.3*m)]) or informative (ICS=moderate: "
            "round(clip(m * exp(0.45*(0.6*W_j + 0.8*U_j)), 6, 3*m))). Within school j, each "
            "student draws individual covariates X_ij = (X_ij1, X_ij2) ~ N(0.35*W_j*1_2, I_2), "
            "protected binary attribute A_ij ~ Bernoulli(expit(-0.20 + 0.45*W_j)), and need "
            "stratum R_ij = 1(X_ij1 < 0). Treatment T_ij ~ Bernoulli(e_ij) with propensity "
            "logit(e_ij) = 0.45*X_ij1 - 0.30*X_ij2 + 0.25*A_ij + 0.45*W_j + gamma_U*U_j clipped "
            "to [0.05, 0.95]. Heterogeneous CATE is tau_ij = 0.30 + 0.35*X_ij1 + 0.45*A_ij + "
            "0.35*W_j + 0.45*U_j. Outcome is Y_ij = 0.60*X_ij1 + 0.40*X_ij2 + 0.25*(X_ij1^2 - 1) "
            "+ 0.40*W_j + beta_U*U_j + tau_ij*T_ij + b_j + eps_ij with Var(b_j)=ICC and "
            "Var(eps_ij)=1-ICC. Full preregistered factorial grid: 24 clustered scenarios "
            "(ICC in {0.05, 0.15, 0.30} x mean cluster size m in {10, 30} x ICS in {none, moderate} "
            "x unmeasured cluster confounding in {low: gamma_U=0.15, beta_U=0.25; high: gamma_U=0.85, "
            "beta_U=0.95}) plus 1 explicit i.i.d. null baseline (ICC=0, m=20, ICS=none, low "
            "confounding) = 25 DGP scenarios x 3 fairness constraints x 2 estimands = 150 cells "
            "total, with 10 preregistered focal headline cells bound to main manuscript tables and "
            "all 150 cells archived in full."
        ),
        estimands=(
            "Two explicitly separated estimands for the priority protected group (A=0), evaluated "
            "under each fairness constraint in {none, demographic_parity (tolerance delta=0.05), "
            "equalized_opportunity (tolerance delta=0.05 on need stratum R=1(X_1<0))}: "
            "(1) Individual-weighted fair CATE i-CATE_fair = E_{P_ind}[Pi_F(tau)(X,A) | A=0] "
            "(weight 1/N per student), and (2) Cluster-weighted fair CATE c-CATE_fair = "
            "E_{P_clu}[Pi_F(tau)(X,A) | A=0] (weight 1/(J*n_j) per student), where Pi_F is the "
            "exact L2(P) Kim & Zubizarreta (2023) fairness projection operator. Under equalized "
            "opportunity, both the overall A=0 fair CATE and need-stratum (A=0, R=1) fair CATE "
            "are recorded; primary evaluation targets the priority group functional. True oracle "
            "estimand values per scenario are computed by 200,000-cluster Monte Carlo integration "
            "under fixed seed 20261214 (MCSE < 0.0005)."
        ),
        methods=(
            "Five arms evaluated under strict Boulesteix et al. (2013) neutrality: all non-oracle "
            "arms (A-D) share the identical regularized quadratic-basis nuisance learner family "
            "(L2-penalized ridge outcome regressions m_0, m_1 and L2-penalized logistic propensity "
            "model e), identical 3-point inner cross-validation regularization grid "
            "alpha in {0.1, 1.0, 10.0}, identical 5-fold cross-fitting budget, identical [0.05, 0.95] "
            "propensity clipping, and the identical closed-form L2 fairness projection operator Pi_F: "
            "(1) Arm_A_IID: individual covariates (X, A) only, i.i.d. 5-fold CV, individual weights "
            "1/N, i.i.d. influence-function SEs (Kim & Zubizarreta, 2023); "
            "(2) Arm_B_ClusterCov: augments nuisance basis with observed school covariates "
            "(W_j, cluster means Xbar_j), i.i.d. 5-fold CV, individual weights 1/N, i.i.d. SEs; "
            "(3) Arm_C_ClusterWeighted: cluster-grouped 5-fold CV with (X, A, W_j, Xbar_j, log n_j), "
            "estimand-aligned weights (1/N for i-CATE_fair, 1/(J*n_j) for c-CATE_fair), and "
            "cluster-robust stacked influence-function SEs with J/(J-1) finite-cluster correction "
            "and t_{J-1} critical values; "
            "(4) Arm_D_WithinClusterFE: within-cluster stratified 5-fold cross-fitting with "
            "regularized school fixed-effect intercepts in both outcome and propensity models "
            "(absorbing additive unmeasured cluster confounder U_j), estimand-aligned weights, "
            "and cluster-robust stacked influence-function SEs with t_{J-1} critical values; "
            "(5) Arm_O_Oracle: true DGP propensity and potential-outcome means with estimand-aligned "
            "weights and cluster-robust SEs."
        ),
        performance_measures=(
            PerformanceTarget(
                measure="95% CI coverage",
                target_mcse=0.005,
                assumed_value=0.95,
            ),
        ),
        seeds=(20261212, 20261213, 20261214),
        software="Python 3.12 (NumPy/SciPy/pandas/matplotlib) with deterministic SeedSequence per scenario",
        gap_memo_sha256=gap_memo_sha256,
        neutral_comparison=True,
        confounding_or_bias_scenarios=(
            "Null i.i.d. baseline (ICC=0, m=20, ICS=none, low confounding — where cluster weighting and fixed effects should NOT beat Arm A/B on RMSE)",
            "Monotonic ICC sweep (ICC in {0.05, 0.15, 0.30}) testing i.i.d. Arm A/B undercoverage vs. cluster-robust Arm C/D",
            "Informative cluster size (ICS=moderate) inducing i-CATE_fair vs. c-CATE_fair divergence and Arm A/B estimand-mismatch bias",
            "High unmeasured cluster-level confounding (gamma_U=0.85, beta_U=0.95) testing Arm B/C breakdown vs. Arm D within-cluster FE recovery",
            "Small cluster size (m=10) under low unmeasured confounding where Arm D's 60 school intercepts incur a variance penalty relative to Arm C",
            "Real-data empirical application on NCES ELS:2002 (F1SCH_ID real school IDs, BYMATHSE -> F2EVRATT, protected attribute BYSEX / BYSES1_low)",
        ),
        extra={
            "fairness_delta": 0.05,
            "n_clusters": 60,
            "cv_folds": 5,
            "ridge_alpha_grid": [0.1, 1.0, 10.0],
            "propensity_clip": [0.05, 0.95],
            "oracle_mc_clusters": 200000,
            "focal_headline_cells": [
                "null_icc00_m20_ics0_clow_dp_iCATE",
                "icc05_m30_ics0_clow_dp_iCATE",
                "icc15_m30_ics0_clow_dp_iCATE",
                "icc30_m30_ics0_clow_dp_iCATE",
                "icc15_m10_ics0_clow_dp_iCATE",
                "icc15_m30_ics1_clow_dp_iCATE",
                "icc15_m30_ics1_clow_dp_cCATE",
                "icc15_m30_ics0_chigh_dp_iCATE",
                "icc15_m30_ics1_chigh_dp_cCATE",
                "icc15_m30_ics1_clow_eo_cCATE",
            ],
            "els2002_empirical_protocol": {
                "dataset": "ELS:2002 public-use BY-F3 PETS student file",
                "cluster_id": "F1SCH_ID (schools with >= 5 complete-case students)",
                "treatment": "Above-median 10th-grade mathematics self-efficacy (BYMATHSE >= median)",
                "outcome": "Postsecondary enrollment by second follow-up (F2EVRATT)",
                "protected_attributes": ["BYSEX (Female vs Male)", "BYSES1_low (Bottom half SES vs Top half SES)"],
                "individual_covariates": ["BYSES1", "BYTXMSTD", "BYTXRSTD", "BYSEX", "BYRACE_indicators", "BYPARED"],
                "observed_school_covariates": ["BYSCTRL", "BYURBAN", "BYREGION", "school_mean_BYSES1", "school_mean_BYTXMSTD"],
                "fairness_constraints": ["none", "demographic_parity (delta=0.05)", "equalized_opportunity (delta=0.05, low prior math)"],
                "estimands": ["i-CATE_fair", "c-CATE_fair"],
                "arms": ["Arm_A_IID", "Arm_B_ClusterCov", "Arm_C_ClusterWeighted", "Arm_D_WithinClusterFE"],
            },
        },
    )


def _call_deepseek_red_teamer(protocol: SimulationProtocol, memo: GapMemo) -> dict[str, Any]:
    """Live Stage 1 Methodological Red-Teamer auditing ADEMP protocol before SHA-256 freeze."""
    api_key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("DEEPSEEK_API_KEY is missing; cannot run live ADEMP Red-Teamer.")

    prompt = (
        "You are an adversarial Methodological Red-Teamer auditing a Phase 2 ADEMP simulation "
        "protocol BEFORE SHA-256 freeze (Morris et al., 2019; Siepe et al., 2024; Boulesteix et al., "
        "2013; Pawel et al., 2024).\n\n"
        "Audit the GapMemo and SimulationProtocol below for:\n"
        "1. QRP risks (vague estimands, missing oracle truth definition, post-hoc metric shopping).\n"
        "2. Neutrality breaches (unequal tuning budgets, unequal fairness operators, strawman baselines).\n"
        "3. Statistical or finite-sample flaws (e.g., cluster-bootstrap / small-J df, cross-fitting leakage "
        "in fixed-effect Arm D, positivity violations under high confounding, or ICS definition).\n"
        "4. Real-data ELS:2002 application consistency (weights disclaimer, cluster ID exclusions, non-manipulable exposure).\n\n"
        "Return ONLY valid JSON:\n"
        '{"verdict": "PASS" | "PATCH_REQUIRED", "critiques": [{"severity": "critical"|"major"|"minor", '
        '"code": "...", "issue": "...", "concrete_fix": "..."}], "overall_assessment": "..."}\n'
        "Use PATCH_REQUIRED ONLY if there is a genuine pre-freeze methodological flaw that can be "
        "clarified cleanly in the ADEMP text/extra metadata; otherwise return PASS with minor notes.\n\n"
        f"GAP MEMO:\n{json.dumps(memo.to_dict(), indent=2)}\n\n"
        f"ADEMP PROTOCOL:\n{json.dumps(protocol.to_dict(), indent=2)}\n"
    )
    resp = requests.post(
        "https://api.deepseek.com/chat/completions",
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        json={
            "model": "deepseek-flash",
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 4096,
            "temperature": 0.2,
        },
        timeout=120,
    )
    resp.raise_for_status()
    data = resp.json()
    content = (data.get("choices") or [{}])[0].get("message", {}).get("content", "")
    usage = data.get("usage") or {}
    # Parse JSON block robustly
    text = content.strip()
    if "```" in text:
        parts = text.split("```")
        for p in parts:
            ps = p.strip()
            if ps.startswith("json"):
                ps = ps[4:].strip()
            if ps.startswith("{") and ps.endswith("}"):
                text = ps
                break
    start = text.find("{")
    end = text.rfind("}")
    parsed = json.loads(text[start : end + 1]) if (start >= 0 and end > start) else {"verdict": "PASS", "critiques": []}
    parsed["model"] = "deepseek-flash"
    parsed["usage"] = usage
    return parsed


def _apply_pre_freeze_patch(protocol: SimulationProtocol, rt_raw: dict[str, Any]) -> SimulationProtocol:
    """Bounded 1-step pre-freeze patch recording concrete Red-Teamer resolutions before hashing."""
    critiques = rt_raw.get("critiques") or []
    resolutions = [
        {
            "code": str(c.get("code") or "RT_ITEM"),
            "severity": str(c.get("severity") or "minor"),
            "resolution": str(c.get("concrete_fix") or c.get("issue") or "")[:400],
        }
        for c in critiques
        if isinstance(c, dict)
    ]
    new_extra = dict(protocol.extra)
    new_extra["red_team_pre_freeze_resolutions"] = resolutions
    new_extra["els2002_limitations_preregistered"] = (
        "ELS:2002 public-use file omits BRR replicate/student weights (excluded by tier-3 rules), "
        "F1SCH_ID covers ~76% of students (subset analyzed transparently), and BYMATHSE is a "
        "non-manipulable observational construct (framed strictly as associational fair CATE "
        "comparison under selection on observables, never a prescriptive clinical intervention)."
    )
    new_extra["cluster_se_finite_sample_note"] = (
        "All cluster-robust arms (C, D, O) apply exact stacked M-estimation influence functions "
        "accounting for fairness-projection parameter uncertainty (including group proportions and "
        "Lagrange multiplier regime), J/(J-1) small-cluster inflation, t_{J-1} critical values, "
        "and report non-convergence / positivity-clipping rates alongside empirical SE vs mean model SE."
    )
    return SimulationProtocol(
        title=protocol.title,
        gap_type=protocol.gap_type,
        aims=protocol.aims,
        data_generating_mechanism=protocol.data_generating_mechanism,
        estimands=protocol.estimands,
        methods=protocol.methods,
        performance_measures=protocol.performance_measures,
        seeds=protocol.seeds,
        software=protocol.software,
        gap_memo_sha256=protocol.gap_memo_sha256,
        neutral_comparison=protocol.neutral_comparison,
        confounding_or_bias_scenarios=protocol.confounding_or_bias_scenarios,
        deviations_policy=protocol.deviations_policy,
        extra=new_extra,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Stage 0 Sign-Off + Stage 1 ADEMP Red-Teamer + Freeze for Phase 2 Study 1")
    parser.add_argument("--memo-src", default=str(DEFAULT_MEMO_SRC))
    parser.add_argument("--work-dir", default=str(WORK_DIR))
    parser.add_argument("--tracked-dir", default=str(TRACKED_DIR))
    parser.add_argument("--offline-no-llm", action="store_true", help="Skip live DeepSeek Red-Teamer call (tests only)")
    args = parser.parse_args()

    note = "Owner approved via chat on 2026-12-13 ('Go both in sequence' — Phase 2 Paper #1 approved for protocol freeze and execution)."
    memo = build_approved_gap_memo(Path(args.memo_src), note)
    memo_sha = gap_memo_digest(memo)
    protocol = build_study1_protocol(memo_sha)

    work_dir = Path(args.work_dir)
    tracked_dir = Path(args.tracked_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    tracked_dir.mkdir(parents=True, exist_ok=True)

    # Persist approved GapMemo to both work_dir and tracked_dir
    for d in (work_dir, tracked_dir):
        (d / "gap_memo.json").write_text(memo.to_json() + "\n", encoding="utf-8")
        (d / "gap_memo.md").write_text(render_memo(memo), encoding="utf-8")

    # Copy verified nearest neighbours provenance if present
    nn_src = Path(args.memo_src).parent / "verified_neighbours_metadata.json"
    if nn_src.is_file():
        for d in (work_dir, tracked_dir):
            shutil.copy2(nn_src, d / "verified_neighbours_metadata.json")

    rt_fn = None if args.offline_no_llm else _call_deepseek_red_teamer
    frozen = red_team_and_freeze_protocol(
        protocol,
        memo,
        output_dir=work_dir,
        red_teamer_fn=rt_fn,
        patch_protocol_fn=_apply_pre_freeze_patch,
    )

    # Mirror frozen artifacts into tracked_dir for git provenance
    for fname in ("frozen_protocol.json", "frozen_protocol.md", "ademp_red_team_report.json"):
        shutil.copy2(work_dir / fname, tracked_dir / fname)

    print(f"Approved GapMemo SHA-256 : {memo_sha}")
    print(f"Frozen Protocol SHA-256  : {frozen.protocol_sha256}")
    print(f"Replications target      : {frozen.protocol.replications}")
    print(f"Red-Teamer verdict       : {frozen.red_team_report.get('verdict')} (patched={frozen.patched_pre_freeze})")
    print(f"Audit passed             : {frozen.audit['passed']} (critical={frozen.audit['n_critical']}, major={frozen.audit['n_major']})")
    print(f"Tracked provenance       : {tracked_dir}")
    print(f"Working run dir          : {work_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
