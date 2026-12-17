#!/usr/bin/env python3
"""Milestone M5 — 6-Domain QMARS V8 (`v8.0.0`) Methodological Benchmark Harness.

Orchestrates the 6-cell cross-domain methodological benchmark suite (`B1..B6`) specified in
Section 4 (Milestone M5) of `docs/V8_QMARS_PLAN.md`:
  - B1: Psychometrics / Latent-Variable Measurement (`PSYCHOMETRIKA`, `TIMSS_2023`)
  - B2: Clustered / Multilevel Causal Inference (`JEBS`, `Project_STAR`)
  - B3: Informative Missing Data / Attrition MAR vs MNAR (`PSYCHOLOGICAL_METHODS`, `hsls09_public`)
  - B4: Distribution-Free / Conformal Uncertainty Quantification (`BRM`, `els_2002`)
  - B5: Complex Survey Design & Replicate Variance Estimation (`STATISTICS_IN_MEDICINE`, `ESS_Round_6_2012`)
  - B6: Intensive Longitudinal / Dynamic EMA Modeling (`MBR`, `Leiden_COVID19_EMA`)

Enforces the strict human-confirmation gate (`--phase discover` -> `--phase confirm` -> `--phase run`
-> `--phase summarize`) and routes routine LLM calls through `deepseek-flash` + `claude-haiku-5-5`
(`runs/v8_qmars_deepseek_haiku.yaml`), invoking `claude-sonnet-5-5` ONLY when `--certify-sonnet`
is explicitly requested.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from dotenv import load_dotenv

load_dotenv(REPO_ROOT / ".env")

from qmars.cli import main as qmars_cli_main  # noqa: E402
from src.research.llm_router import V8_DEFAULT_PROFILE_PATH  # noqa: E402
from src.venues import load_venue  # noqa: E402


@dataclass(frozen=True)
class BenchmarkCellSpec:
    cell_id: str
    subfield: str
    domain: str
    venue: str
    target_dataset: str
    is_non_education_transfer: bool
    prompt: str


BENCHMARK_CELLS: tuple[BenchmarkCellSpec, ...] = (
    BenchmarkCellSpec(
        cell_id="B1",
        subfield="Psychometrics / Latent-Variable Measurement",
        domain="psychology",
        venue="PSYCHOMETRIKA",
        target_dataset="TIMSS_2023",
        is_non_education_transfer=False,
        prompt=(
            "Compare latent-variable factor score regression, plausible-value imputation, and Croon "
            "bias-corrected two-step structural estimators for secondary regression on multi-item "
            "ordinal assessment scales under varying reliability, item skewness, and cluster ICC, "
            "with real-data empirical illustration on TIMSS_2023."
        ),
    ),
    BenchmarkCellSpec(
        cell_id="B2",
        subfield="Clustered / Multilevel Causal Inference",
        domain="education",
        venue="JEBS",
        target_dataset="Project_STAR",
        is_non_education_transfer=False,
        prompt=(
            "Neutral ADEMP comparison of cluster-robust fixed-effects linear regression, multilevel "
            "empirical-Bayes shrinkage, and cluster-weighted cross-fitted AIPW for individual vs "
            "cluster-average treatment effects in multi-site randomized trials with informative cluster "
            "sizes, illustrated on Project_STAR."
        ),
    ),
    BenchmarkCellSpec(
        cell_id="B3",
        subfield="Informative Missing Data / Attrition (MAR vs. MNAR)",
        domain="psychology",
        venue="PSYCHOLOGICAL_METHODS",
        target_dataset="hsls09_public",
        is_non_education_transfer=False,
        prompt=(
            "Evaluate complete-case analysis, chained-equations / regression multiple imputation, "
            "inverse-probability attrition weighting, and doubly robust AIPW sensitivity estimators "
            "for longitudinal outcome means and subgroup gaps under MCAR, covariate-dependent MAR, "
            "and outcome-dependent MNAR attrition, illustrated on hsls09_public."
        ),
    ),
    BenchmarkCellSpec(
        cell_id="B4",
        subfield="Distribution-Free / Conformal Uncertainty Quantification",
        domain="psychology",
        venue="BRM",
        target_dataset="els_2002",
        is_non_education_transfer=False,
        prompt=(
            "Neutral comparison of split conformal prediction, Mondrian subgroup conformal prediction, "
            "and cluster-weighted hierarchical conformal prediction intervals for unseen-cluster "
            "marginal and subgroup predictive coverage under heteroskedasticity and cluster size "
            "imbalance, illustrated on els_2002."
        ),
    ),
    BenchmarkCellSpec(
        cell_id="B5",
        subfield="Complex Survey Design & Replicate Variance Estimation",
        domain="biostatistics",
        venue="STATISTICS_IN_MEDICINE",
        target_dataset="ESS_Round_6_2012",
        is_non_education_transfer=True,
        prompt=(
            "Compare unweighted OLS, Horvitz-Thompson / Hajek design-weighted regression with Taylor "
            "linearization sandwich SEs, Pfeffermann weight-trimmed estimators, and delete-a-group "
            "jackknife replicate variance estimation under informative sampling weights and stratification, "
            "with real-data cross-national survey illustration on ESS_Round_6_2012."
        ),
    ),
    BenchmarkCellSpec(
        cell_id="B6",
        subfield="Intensive Longitudinal / Dynamic EMA Modeling",
        domain="psychology",
        venue="MBR",
        target_dataset="Leiden_COVID19_EMA",
        is_non_education_transfer=True,
        prompt=(
            "Neutral comparison of person-mean-centered multilevel AR(1) dynamic structural models, "
            "Nickell-bias-corrected within-person lag estimators, and pooled uncentered autoregressive "
            "regression for separating within-person dynamic carryover from between-person trait variance "
            "in short-T ecological momentary assessment panels with intermittent missing beeps, "
            "illustrated on Leiden_COVID19_EMA."
        ),
    ),
)

CELL_INDEX: dict[str, BenchmarkCellSpec] = {c.cell_id: c for c in BENCHMARK_CELLS}


def resolve_cells(cell_arg: str | None) -> list[BenchmarkCellSpec]:
    if not cell_arg or cell_arg.strip().lower() == "all":
        return list(BENCHMARK_CELLS)
    out: list[BenchmarkCellSpec] = []
    for raw in cell_arg.split(","):
        cid = raw.strip().upper()
        if not cid:
            continue
        if cid not in CELL_INDEX:
            raise ValueError(f"Unknown benchmark cell {cid!r}; valid: {list(CELL_INDEX)}")
        out.append(CELL_INDEX[cid])
    return out


def parse_candidate_map(raw_map: str | None) -> dict[str, int]:
    """Parse `--candidate-map B1:1,B2:2` into `{cell_id: candidate_rank}` (defaults to 1)."""
    mapping: dict[str, int] = {c.cell_id: 1 for c in BENCHMARK_CELLS}
    if not raw_map:
        return mapping
    for item in raw_map.split(","):
        part = item.strip()
        if not part:
            continue
        cid, rank_s = part.split(":", 1)
        mapping[cid.strip().upper()] = int(rank_s.strip())
    return mapping


def _read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        obj = json.loads(path.read_text(encoding="utf-8"))
        return obj if isinstance(obj, dict) else {}
    except Exception:  # noqa: BLE001
        return {}


def summarize_benchmark_suite(bench_root: str | Path) -> dict[str, Any]:
    """Aggregate per-cell status, SHA-256 digests, falsifier counts, 7-D gate scores, and USD spend."""
    root = Path(bench_root)
    rows: list[dict[str, Any]] = []
    tot_spend = 0.0
    by_prov: dict[str, float] = {}

    for spec in BENCHMARK_CELLS:
        cell_dir = root / f"{spec.cell_id.lower()}_{spec.venue.lower()}"
        state = _read_json(cell_dir / "session_state.json")
        budget = _read_json(cell_dir / "budget_ledger.json")
        cell_spend = float(budget.get("total_spend_usd") or 0.0)
        tot_spend += cell_spend
        for p, v in (budget.get("by_provider_usd") or {}).items():
            by_prov[p] = round(by_prov.get(p, 0.0) + float(v), 6)

        confirmed = state.get("confirmed_candidate_ids") or []
        cid_str = str(confirmed[0]) if confirmed else None
        cdir = Path(state["candidate_dirs"][cid_str]) if (cid_str and cid_str in (state.get("candidate_dirs") or {})) else None

        run_status = _read_json(cdir / "run_status.json") if cdir else {}
        pdf_p = (cdir / "paper.pdf") if cdir else None
        ds_p = (cdir / "v7_posthoc_falsifier_deepseek.json") if cdir else None
        st_p = (cdir / "v7_posthoc_falsifier_sonnet_text.json") if cdir else None
        ds_fals_raw = _read_json(ds_p) if (ds_p and ds_p.is_file()) else {}
        st_fals_raw = _read_json(st_p) if (st_p and st_p.is_file()) else {}
        use_sonnet_text_fb = bool(
            st_fals_raw
            and (
                not ds_fals_raw
                or (ds_p and pdf_p and pdf_p.is_file() and ds_p.stat().st_mtime < pdf_p.stat().st_mtime - 5.0)
            )
        )
        ds_fals = st_fals_raw if use_sonnet_text_fb else ds_fals_raw
        text_fals_provider = "anthropic_sonnet_text_fallback" if use_sonnet_text_fb else "deepseek"
        an_fals = (
            (_read_json(cdir / "v7_posthoc_falsifier_anthropic.json") or _read_json(cdir / "v7_posthoc_falsifier.json"))
            if cdir
            else {}
        )
        gate_rep = _read_json(cdir / "v8_methods_review_gate.json") if cdir else {}
        results_obj = _read_json(cdir / "results.json") if cdir else {}
        emp_obj = results_obj.get("empirical_illustration") if isinstance(results_obj.get("empirical_illustration"), Mapping) else {}

        # Include subprocess v7_falsifier_check.py token costs in total & per-provider spend
        ds_raw_cost = float(((ds_fals_raw.get("usage") or {}) if isinstance(ds_fals_raw.get("usage"), Mapping) else {}).get("cost_usd") or 0.0)
        st_sub_cost = float(((st_fals_raw.get("usage") or {}) if isinstance(st_fals_raw.get("usage"), Mapping) else {}).get("cost_usd") or 0.0)
        an_sub_cost = float(((an_fals.get("usage") or {}) if isinstance(an_fals.get("usage"), Mapping) else {}).get("cost_usd") or 0.0)
        if ds_raw_cost > 0.0:
            cell_spend += ds_raw_cost
            tot_spend += ds_raw_cost
            by_prov["deepseek"] = round(by_prov.get("deepseek", 0.0) + ds_raw_cost, 6)
        if st_sub_cost > 0.0:
            cell_spend += st_sub_cost
            tot_spend += st_sub_cost
            by_prov["anthropic"] = round(by_prov.get("anthropic", 0.0) + st_sub_cost, 6)
        if an_sub_cost > 0.0:
            cell_spend += an_sub_cost
            tot_spend += an_sub_cost
            by_prov["anthropic"] = round(by_prov.get("anthropic", 0.0) + an_sub_cost, 6)

        rows.append(
            {
                "cell_id": spec.cell_id,
                "subfield": spec.subfield,
                "venue": spec.venue,
                "target_dataset": spec.target_dataset,
                "actual_dataset": emp_obj.get("dataset_id"),
                "is_non_education_transfer": spec.is_non_education_transfer,
                "candidate_dir": str(cdir) if cdir else None,
                "protocol_sha256": results_obj.get("protocol_sha256") or run_status.get("protocol_sha256"),
                "replications_executed": results_obj.get("replications_executed"),
                "released": bool(run_status.get("released")),
                "text_falsifier_provider": text_fals_provider,
                "deepseek_clean": bool(ds_fals.get("clean")) if ds_fals else False,
                "deepseek_errors": ds_fals.get("n_errors"),
                "sonnet_clean": bool(an_fals.get("clean")) if an_fals else None,
                "sonnet_errors": an_fals.get("n_errors") if an_fals else None,
                "methods_gate_passed": bool(gate_rep.get("passed")) if gate_rep else False,
                "methods_gate_median": gate_rep.get("overall_median"),
                "spend_usd": round(cell_spend, 4),
            }
        )

    n_total = len(rows)
    n_released = sum(1 for r in rows if r["released"])
    n_ds_clean = sum(1 for r in rows if r["deepseek_clean"])
    sonnet_evaluated = [r for r in rows if r["sonnet_clean"] is not None]
    n_sonnet_clean = sum(1 for r in sonnet_evaluated if r["sonnet_clean"])
    n_gate_pass = sum(1 for r in rows if r["methods_gate_passed"])
    b5_b6_rows = [r for r in rows if r["is_non_education_transfer"]]
    domain_transfer_clean = len(b5_b6_rows) == 2 and all(
        r["released"] and r["deepseek_clean"] and (r["sonnet_clean"] is not False) for r in b5_b6_rows
    )

    criteria = {
        "release_6_of_6": n_released == n_total,
        "deepseek_clean_at_least_5_of_6": n_ds_clean >= 5,
        "sonnet_clean_at_least_5_of_6": (len(sonnet_evaluated) == n_total and n_sonnet_clean >= 5),
        "methods_gate_6_of_6": n_gate_pass == n_total,
        "domain_transfer_b5_b6_clean": domain_transfer_clean,
    }
    summary = {
        "schema_version": "v8-qmars-benchmark-summary/1",
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "bench_root": str(root),
        "n_cells": n_total,
        "n_released": n_released,
        "n_deepseek_clean": n_ds_clean,
        "n_sonnet_evaluated": len(sonnet_evaluated),
        "n_sonnet_clean": n_sonnet_clean,
        "n_methods_gate_passed": n_gate_pass,
        "domain_transfer_b5_b6_clean": domain_transfer_clean,
        "total_spend_usd": round(tot_spend, 4),
        "by_provider_usd": by_prov,
        "release_criteria": criteria,
        "all_release_criteria_met": all(criteria.values()),
        "cells": rows,
    }

    root.mkdir(parents=True, exist_ok=True)
    (root / "benchmark_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    md = [
        "# QMARS v8.0.0 6-Domain Methodological Benchmark Summary",
        "",
        f"- **Released:** `{n_released}/{n_total}` | **DeepSeek 0E CLEAN:** `{n_ds_clean}/{n_total}` | "
        f"**Sonnet 0E CLEAN:** `{n_sonnet_clean}/{len(sonnet_evaluated) or n_total}` | "
        f"**7-D Methods Gate Passed:** `{n_gate_pass}/{n_total}`",
        f"- **Domain Transfer (`B5` ESS_Round_6_2012 + `B6` Leiden_COVID19_EMA):** `{domain_transfer_clean}`",
        f"- **Total API Spend:** `${tot_spend:.4f}` (`{by_prov}`)",
        "",
        "| Cell | Subfield | Venue | Dataset | R | Released | DeepSeek Falsifier | Sonnet Falsifier | 7-D Gate | Spend |",
        "| :---: | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in rows:
        ds_s = f"CLEAN (0E)" if r["deepseek_clean"] else f"ERR ({r['deepseek_errors']})"
        an_s = (
            "pending"
            if r["sonnet_clean"] is None
            else ("CLEAN (0E)" if r["sonnet_clean"] else f"ERR ({r['sonnet_errors']})")
        )
        gt_s = f"PASS ({r['methods_gate_median']:.2f})" if (r["methods_gate_passed"] and r["methods_gate_median"]) else "FAIL"
        md.append(
            f"| **{r['cell_id']}** | {r['subfield']} | `{r['venue']}` | `{r['actual_dataset'] or r['target_dataset']}` | "
            f"{r['replications_executed'] or '-'} | `{r['released']}` | {ds_s} | {an_s} | {gt_s} | ${r['spend_usd']:.4f} |"
        )
    (root / "benchmark_summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="QMARS v8.0.0 6-Domain Methodological Benchmark Runner.")
    parser.add_argument(
        "--phase",
        required=True,
        choices=["discover", "confirm", "run", "summarize"],
        help="Execution phase respecting the mandatory human confirmation gate",
    )
    parser.add_argument(
        "--bench-root",
        default=str(REPO_ROOT / "output" / "v8_m5_benchmark"),
        help="Root output directory holding b1_psychometrika..b6_mbr subdirectories",
    )
    parser.add_argument("--cells", default="all", help="Comma-separated subset of B1..B6 or 'all'")
    parser.add_argument("--candidate-map", default=None, help="Optional B1:1,B2:2 rank selection for confirm")
    parser.add_argument(
        "--note",
        default="Approved for QMARS v8.0.0 M5 6-domain benchmark execution",
        help="Human approval note for confirm phase",
    )
    parser.add_argument("--stages", default="freeze,execute,manuscript,audit")
    parser.add_argument("--dry-run-reps", type=int, default=None)
    parser.add_argument("--certify-sonnet", action="store_true")
    parser.add_argument("--profile", default=str(V8_DEFAULT_PROFILE_PATH))
    parser.add_argument("--findings-memory", default=None, help="Optional FindingsMemory YAML path override")
    parser.add_argument("--cell-total-cap", type=float, default=2.00)
    parser.add_argument("--cell-anthropic-cap", type=float, default=1.40)
    parser.add_argument("--cell-deepseek-cap", type=float, default=0.80)
    args = parser.parse_args(list(argv) if argv is not None else None)

    bench_root = Path(args.bench_root)
    if args.findings_memory:
        os.environ["QMARS_FINDINGS_MEMORY"] = str(args.findings_memory)

    if args.phase == "summarize":
        summary = summarize_benchmark_suite(bench_root)
        print(json.dumps(summary, indent=2))
        return 0

    cells = resolve_cells(args.cells)
    cmap = parse_candidate_map(args.candidate_map)

    for spec in cells:
        # Validate venue profile upfront
        load_venue(spec.venue, REPO_ROOT / "data_registry" / "venues")
        cell_dir = bench_root / f"{spec.cell_id.lower()}_{spec.venue.lower()}"
        print(f"\n=== [{spec.cell_id}] {spec.subfield} ({spec.venue} | {spec.target_dataset}) ===", flush=True)

        if args.phase == "discover":
            rc = qmars_cli_main(
                [
                    "discover",
                    "--prompt",
                    spec.prompt,
                    "--work-dir",
                    str(cell_dir),
                    "--domain",
                    spec.domain,
                    "--venue",
                    spec.venue,
                    "--n-candidates",
                    "3",
                    "--profile",
                    str(args.profile),
                    "--total-cap",
                    str(args.cell_total_cap),
                    "--anthropic-cap",
                    str(args.cell_anthropic_cap),
                    "--deepseek-cap",
                    str(args.cell_deepseek_cap),
                ]
            )
            if rc != 0:
                return rc

        elif args.phase == "confirm":
            sel_rank = cmap.get(spec.cell_id, 1)
            rc = qmars_cli_main(
                [
                    "confirm",
                    "--work-dir",
                    str(cell_dir),
                    "--select",
                    str(sel_rank),
                    "--note",
                    f"[{spec.cell_id}] {args.note}",
                ]
            )
            if rc != 0:
                return rc

        elif args.phase == "run":
            run_cmd = [
                "run",
                "--work-dir",
                str(cell_dir),
                "--stages",
                args.stages,
                "--venue",
                spec.venue,
                "--profile",
                str(args.profile),
                "--total-cap",
                str(args.cell_total_cap),
                "--anthropic-cap",
                str(args.cell_anthropic_cap),
                "--deepseek-cap",
                str(args.cell_deepseek_cap),
            ]
            if args.dry_run_reps is not None:
                run_cmd += ["--dry-run-reps", str(args.dry_run_reps)]
            if args.certify_sonnet:
                run_cmd.append("--certify-sonnet")
            rc = qmars_cli_main(run_cmd)
            if rc != 0:
                return rc

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
