"""QMARS Version 12 (`v12.0.0`) Milestone M1: 3-Engine Quantitative Research Synthesis
Python Orchestrator (`src/meta_analysis_engine.py`).

Materializes registered Tier-1 `CRAN::metadat` corpora or onboarded/PDF-extracted synthesis
tables, executes `src/meta_effect_calculus.py` + `r_helpers/meta_analysis_engine.R`,
builds conservation-verified `prisma_flow.json` (when Input Regime A is active), and writes
typed, `\val{}`-compatible `results.json` and `data_report.json` bundles.
"""
from __future__ import annotations

import json
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from qmars.kernel.contracts import sha256_file, utc_now_iso
from src.meta_effect_calculus import prepare_effect_size_dataframe
from src.meta_pdf_extractor import (
    ZeroHallucinationExtractionError,
    build_curated_prisma_flow,
    validate_prisma_conservation,
)
from src.r_bridge import RBridgeError, run_r_script

REPO_ROOT = Path(__file__).resolve().parents[1]


def load_meta_dataset_contract(
    dataset_id: str,
    *,
    repo_root: str | Path | None = None,
    stage_registry_yaml: str | Path | None = None,
) -> dict[str, Any]:
    """Load Tier-1 `data_registry/datasets/<dataset_id>.yaml` or Tier-2 onboarded `registry.yaml`."""
    if stage_registry_yaml is not None and Path(stage_registry_yaml).is_file():
        return yaml.safe_load(Path(stage_registry_yaml).read_text(encoding="utf-8")) or {}
    root = Path(repo_root) if repo_root is not None else REPO_ROOT
    yp = root / "data_registry" / "datasets" / f"{dataset_id}.yaml"
    if not yp.is_file():
        raise FileNotFoundError(f"Meta-analysis dataset contract not found: {yp}")
    return yaml.safe_load(yp.read_text(encoding="utf-8")) or {}


def materialize_meta_corpus_dataframe(
    contract: Mapping[str, Any],
    *,
    work_dir: str | Path,
    rscript_path: str | None = None,
) -> tuple[pd.DataFrame, Path]:
    """Materialize a Tier-1 `CRAN::metadat` object or Tier-2 onboarded CSV into `work_dir`."""
    wdir = Path(work_dir)
    wdir.mkdir(parents=True, exist_ok=True)
    csv_target = wdir / "meta_analytic_dataset.csv"

    local_csv = contract.get("local_table_path")
    if local_csv and Path(str(local_csv)).is_file():
        df = pd.read_csv(str(local_csv))
        df.to_csv(csv_target, index=False)
        return df, csv_target

    metadat_obj = contract.get("metadat_object")
    if not metadat_obj:
        if csv_target.is_file():
            return pd.read_csv(csv_target), csv_target
        raise ValueError(f"Contract {contract.get('name')!r} specifies neither `metadat_object` nor `local_table_path`.")

    out = run_r_script(
        "export_metadat_corpus.R",
        {"metadat_object": str(metadat_obj), "csv_out": str(csv_target.resolve())},
        timeout_s=120,
        rscript_path=rscript_path,
    )
    if not out.get("ok"):
        raise RBridgeError(f"export_metadat_corpus.R failed for {metadat_obj}: {out.get('error')}")
    return pd.read_csv(csv_target), csv_target


def execute_meta_analysis_suite(
    work_dir: str | Path,
    *,
    dataset_id: str | None = None,
    stage_registry_yaml: str | Path | None = None,
    synthesis_mode: str | None = None,
    effect_measure: str | None = None,
    target_higher_is_beneficial: bool | None = None,
    rho_default: float = 0.60,
    rho_grid: Sequence[float] = (0.0, 0.2, 0.4, 0.6, 0.8),
    moderators: Sequence[str] | None = None,
    lavaan_syntax: str | None = None,
    reference_treatment: str | None = None,
    protocol_sha256: str = "",
    timeout_s: int = 300,
    rscript_path: str | None = None,
) -> dict[str, Any]:
    """Execute Engine 1 (`pairwise_che`), Engine 2 (`masem`), or Engine 3 (`nma`) and write artifacts."""
    wdir = Path(work_dir)
    wdir.mkdir(parents=True, exist_ok=True)

    # Check if Input Regime B (`extraction_audit.json`) is present; enforce coding confirmation gate!
    audit_p = wdir / "extraction_audit.json"
    contract: dict[str, Any] = {}
    if audit_p.is_file() and dataset_id is None and stage_registry_yaml is None:
        audit_obj = json.loads(audit_p.read_text(encoding="utf-8"))
        if audit_obj.get("coding_sign_off") != "APPROVED":
            raise ZeroHallucinationExtractionError(
                f"extraction_audit.json in {wdir} has coding_sign_off={audit_obj.get('coding_sign_off')!r}. "
                "Run `python -m qmars confirm-coding --work-dir ...` before executing meta-analysis pooling."
            )
        if not audit_obj.get("all_included_host_quote_verified", False):
            raise ZeroHallucinationExtractionError(
                "Zero-Hallucination Extraction Iron Law: unverified PDF quotes detected in extraction_audit.json."
            )
        csv_p = wdir / "meta_analytic_dataset.csv"
        raw_df = pd.read_csv(csv_p)
        input_regime = "verified_pdf_corpus"
    else:
        if dataset_id is None and stage_registry_yaml is None:
            raise ValueError("Specify `dataset_id`, `stage_registry_yaml`, or confirmed `extraction_audit.json`.")
        contract = load_meta_dataset_contract(
            dataset_id or "onboarded",
            stage_registry_yaml=stage_registry_yaml,
        )
        raw_df, csv_p = materialize_meta_corpus_dataframe(contract, work_dir=wdir, rscript_path=rscript_path)
        input_regime = "onboarded_table" if contract.get("tier") == 2 else "curated_table"

    meta_des = contract.get("meta_design") if isinstance(contract.get("meta_design"), Mapping) else {}
    mode = (synthesis_mode or contract.get("synthesis_mode") or "pairwise_che").strip().lower()
    em = str(effect_measure or contract.get("effect_measure") or "SMD_hedges_g")

    # Standardize study_id & es_id columns from contract
    df = raw_df.copy()
    cl_col = str(meta_des.get("cluster_col") or "study_id")
    es_col = str(meta_des.get("es_col") or "es_id")
    if cl_col in df.columns and "study_id" not in df.columns:
        df["study_id"] = df[cl_col].astype(str)
    elif "study" in df.columns and "study_id" not in df.columns:
        df["study_id"] = df["study"].astype(str)
    elif "id" in df.columns and "study_id" not in df.columns:
        df["study_id"] = df["id"].astype(str)
    else:
        df["study_id"] = df["study_id"].astype(str)

    if es_col in df.columns and "es_id" not in df.columns and es_col != cl_col:
        df["es_id"] = [f"{s}_{e}" for s, e in zip(df["study_id"], df[es_col], strict=False)]
    elif "es_id" not in df.columns:
        df["es_id"] = [f"es_{i + 1:04d}" for i in range(len(df))]

    raw_studies_k = int(df["study_id"].nunique())

    polarity_audit: dict[str, Any] = {}
    if mode == "pairwise_che":
        b_cols = meta_des.get("binary_cols")
        if isinstance(b_cols, Mapping):
            for std_k, src_k in b_cols.items():
                if src_k in df.columns and std_k not in df.columns:
                    df[std_k] = df[src_k]
        raw_hib = contract.get("higher_is_beneficial")
        def_hib = True if raw_hib is None else bool(raw_hib)
        tgt_hib = def_hib if target_higher_is_beneficial is None else bool(target_higher_is_beneficial)
        df_prep, polarity_audit = prepare_effect_size_dataframe(
            df,
            effect_measure=em,
            default_higher_is_beneficial=def_hib,
            target_higher_is_beneficial=tgt_hib,
        )
    else:
        df_prep = df

    prep_csv = wdir / "meta_prepared_effects.csv"
    df_prep.to_csv(prep_csv, index=False)

    eff_mods = (
        list(moderators)
        if moderators is not None
        else list(meta_des.get("confirmatory_moderators") or [])
    )
    eff_lav = lavaan_syntax or meta_des.get("default_lavaan_syntax") or ""
    if mode == "masem" and "~~ 1*" not in eff_lav:
        # Pin exogenous construct variances for exact correlation-structure degrees of freedom
        c_names = list(meta_des.get("construct_names") or [])
        if len(c_names) >= 2:
            eff_lav = eff_lav.rstrip() + f"\n{c_names[0]} ~~ 1*{c_names[0]}\n{c_names[1]} ~~ 1*{c_names[1]}\n"

    r_payload: dict[str, Any] = {
        "synthesis_mode": mode,
        "csv_path": str(prep_csv.resolve()),
        "effect_measure": em,
        "rho_default": float(rho_default),
        "rho_grid": [float(r) for r in rho_grid],
        "moderators": eff_mods,
        "construct_names": list(meta_des.get("construct_names") or []),
        "lavaan_syntax": eff_lav,
        "reference_treatment": reference_treatment or meta_des.get("reference_treatment") or "",
        "sm": "OR" if "OR" in em.upper() else ("RR" if "RR" in em.upper() else "SMD"),
        "higher_is_beneficial": bool(contract.get("higher_is_beneficial", True)),
    }

    with tempfile.TemporaryDirectory(prefix="qmars_meta_r_") as _tmp:
        r_out = run_r_script(
            "meta_analysis_engine.R",
            r_payload,
            timeout_s=timeout_s,
            rscript_path=rscript_path,
        )
    if not r_out.get("ok"):
        raise RBridgeError(f"meta_analysis_engine.R ({mode}) failed: {r_out.get('error')}")

    # Ensure conservation-verified `prisma_flow.json` exists
    prisma_p = wdir / "prisma_flow.json"
    csum = r_out.get("corpus_summary") or {}
    inc_k = int(csum.get("k_studies_count") or df_prep["study_id"].nunique())
    inc_m = int(csum.get("m_effects_count") or len(df_prep))
    tot_n = 0
    if "ni" in df_prep.columns:
        tot_n = int(df_prep.groupby("study_id")["ni"].max().sum())
    elif {"ai", "bi", "ci", "di"} <= set(df_prep.columns):
        tot_n = int((df_prep["ai"] + df_prep["bi"] + df_prep["ci"] + df_prep["di"]).sum())

    if prisma_p.is_file():
        prisma_obj = json.loads(prisma_p.read_text(encoding="utf-8"))
        errs = validate_prisma_conservation(prisma_obj)
        if errs:
            raise ValueError(f"Existing prisma_flow.json failed conservation check: {errs}")
    else:
        flow_obj = build_curated_prisma_flow(
            input_regime=input_regime,
            raw_studies_k=max(raw_studies_k, inc_k),
            included_studies_k=inc_k,
            included_effects_m=inc_m,
            total_participants_n=tot_n,
            excluded_missing_stats_k=max(0, raw_studies_k - inc_k),
            source_note=str(contract.get("source") or f"Curated synthesis corpus ({dataset_id})"),
        )
        prisma_obj = flow_obj.to_dict()
        prisma_p.write_text(json.dumps(prisma_obj, indent=2) + "\n", encoding="utf-8")

    # Record run-local `r_versions.json` for `qmars/provenance_dag.py` (`env_lock.json`)
    r_pkgs = dict(r_out.get("r_packages") or {})
    if r_pkgs:
        (wdir / "r_versions.json").write_text(json.dumps(r_pkgs, indent=2) + "\n", encoding="utf-8")

    results_payload: dict[str, Any] = {
        "schema_version": "v12-meta-analysis-results/1",
        "generated_at": utc_now_iso(),
        "task_type": "meta_analysis",
        "track": "meta_analysis",
        "dataset_id": str(contract.get("name") or dataset_id or "verified_pdf_corpus"),
        "input_regime": input_regime,
        "synthesis_mode": mode,
        "effect_measure": em,
        "protocol_sha256": protocol_sha256,
        "prepared_csv_sha256": sha256_file(prep_csv),
        "polarity_audit": polarity_audit,
        "prisma_summary": {
            "identified_records_count": int(prisma_obj["identified_records"]),
            "duplicates_removed_count": int(prisma_obj["duplicates_removed"]),
            "records_screened_count": int(prisma_obj["records_screened"]),
            "excluded_title_abstract_count": int(prisma_obj["excluded_title_abstract"]),
            "full_text_assessed_count": int(prisma_obj["full_text_assessed"]),
            "excluded_full_text_count": int(prisma_obj["excluded_full_text_total"]),
            "included_studies_k_count": int(prisma_obj["included_studies_k"]),
            "included_effects_m_count": int(prisma_obj["included_effects_m"]),
            "total_participants_n_count": int(prisma_obj.get("total_participants_n") or tot_n),
        },
        **{k: v for k, v in r_out.items() if k != "ok"},
    }

    data_report_payload: dict[str, Any] = {
        "schema_version": "v12-meta-data-report/1",
        "dataset_name": results_payload["dataset_id"],
        "full_name": str(contract.get("full_name") or results_payload["dataset_id"]),
        "input_regime": input_regime,
        "synthesis_mode": mode,
        "effect_measure": em,
        "primary_study_designs": str(meta_des.get("primary_study_designs") or "mixed_primary_studies"),
        "k_studies_count": inc_k,
        "m_effects_count": inc_m,
        "total_participants_n_count": int(prisma_obj.get("total_participants_n") or tot_n),
        "n_polarity_flipped_count": int(polarity_audit.get("n_polarity_flipped") or 0),
    }

    (wdir / "results.json").write_text(json.dumps(results_payload, indent=2) + "\n", encoding="utf-8")
    (wdir / "data_report.json").write_text(json.dumps(data_report_payload, indent=2) + "\n", encoding="utf-8")
    return results_payload
