"""Automated Real-Data Empirical Illustration Runner (`src/research/empirical_illustration.py`).

Couples every frozen ADEMP Monte Carlo study with a sandboxed real-data empirical
illustration on the matched local dataset (`data_registry/datasets/` or `data/raw/`):
1. Inspects schema-only metadata (column names, types, labels, missing-value codes,
   cluster/weight candidates, and total row count — NEVER raw respondent rows in prompts!).
2. Generates and executes `generated_empirical.py` under the same AST safety guard +
   subprocess sandbox (`timeout=180s`), with deterministic host fallback if codegen fails,
   applying the competing non-Oracle arms to the real dataset.
3. Emits `results["empirical_illustration"]` (`dataset_id`, `raw_n`, `analytic_n`,
   `n_clusters`, `weight_spec`, `causal_or_descriptive_scope`, `arm_estimates`,
   `pairwise_divergences`, `runtime_sec`), populates `numbers.tex`, and builds
   100% `\val{}`-locked **Table 2** (`tables/emp_tab2_illustration.tex`) and
   **Figure 2** (`figures/emp_fig2_illustration.pdf`).
"""
from __future__ import annotations

import ast
import csv
import json
import math
import os
import re
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from src.research.llm_router import Phase2LLMRouter
from src.research.protocol import SimulationProtocol, verify_frozen
from src.research.sanity_oracle import is_oracle_arm

_FORBIDDEN_PATH_TOKENS: tuple[str, ...] = (
    "heldout",
    "prose_style",
    "prose_heldout_sealed",
    "style_pass",
    "LSAR-public",
)

_FORBIDDEN_IMPORTS: frozenset[str] = frozenset(
    {
        "requests",
        "urllib",
        "http",
        "socket",
        "ftplib",
        "smtplib",
        "openai",
        "anthropic",
        "httpx",
        "aiohttp",
        "subprocess",
        "webbrowser",
    }
)

_FORBIDDEN_CODE_TOKENS: tuple[str, ...] = (
    "runs/heldout",
    "prose_style.py",
    "prose_heldout_sealed",
    "style_pass.py",
    "LSAR-public",
    "shutil.rmtree",
    "os.system",
)

_CLUSTER_HINT_RE = re.compile(
    r"(^sch$|schid|school|sch_id|idschool|cluster|cntry|cnt|country|site|clinic|subject|person|pid|id_subj|class|clid)",
    re.IGNORECASE,
)
_WEIGHT_HINT_RE = re.compile(
    r"(weight|wgt|totwgt|fstuwt|pspwght|pweight|dweight|^w\d|stu_wgt|byf3wt|w4w1stu)",
    re.IGNORECASE,
)

# Primary known tabular files for multi-file raw dataset directories
_KNOWN_DATASET_RELPATHS: dict[str, tuple[str, ...]] = {
    "hsls09_public": ("data/raw/hsls_17_student_pets_sr_v1_0.csv",),
    "els_2002": ("data/raw/els_2002/els_02_12_byf3pststu_v1_0.csv",),
    "ESS_Round_6_2012": (
        "data/raw/ESS_Round_6_2012/extracted/spss/ESS6MDWe02.4_F1.sav",
        "data/raw/ESS_Round_6_2012/extracted/stata/ESS6MDWe02.4_F1.dta",
    ),
    "Leiden_COVID19_EMA": (
        "data/raw/Leiden_COVID19_EMA/data/clean_ema.csv",
        "data/raw/Leiden_COVID19_EMA/data/clean_prepost.csv",
    ),
    "Project_STAR": ("data/raw/Project_STAR/data/star.csv",),
    "TIMSS_2023": (
        "data/raw/TIMSS_2023/extracted/TIMSS2023_IDB_SPSS_G8/2_Data Files/SPSS Data/bsgusam8.sav",
        "data/raw/TIMSS_2023/extracted/TIMSS2023_IDB_SPSS_G8/2_Data Files/SPSS Data/bsgautm8.sav",
    ),
}


def _safe_id(token: str) -> str:
    return re.sub(r"[^A-Za-z0-9_]+", "_", str(token or "").strip()).strip("_") or "arm"


_ACRONYM_TOKENS = frozenset(
    {"cr", "cr1", "cr2", "cr3", "hc1", "hc2", "hc3", "ols", "wls", "aipw", "ipw", "ipcw", "dml", "dr", "fe", "re", "eb", "sam", "pv", "irt", "cfa", "sem", "mar", "mnar", "mcar", "ics", "iid", "scp", "hcp", "se", "rct", "ema"}
)


def _humanize_arm_label(raw: str) -> str:
    parts = [p for p in re.split(r"[_\s]+", str(raw or "").strip()) if p]
    if not parts:
        return "Estimator"
    out: list[str] = []
    for p in parts:
        low = p.lower()
        if low in _ACRONYM_TOKENS:
            out.append(low.upper())
        elif len(p) == 1 and p.isalpha():
            out.append(p.upper())
        elif p.isupper() and len(p) <= 6:
            out.append(p)
        else:
            out.append(p[0].upper() + p[1:])
    return " ".join(out)


@dataclass(frozen=True)
class DatasetIllustrationProfile:
    """Zero-row schema profile of a local dataset for empirical illustration codegen."""

    dataset_id: str
    full_name: str
    data_path: str
    file_format: str
    raw_n: int
    n_total_columns: int
    columns: tuple[dict[str, Any], ...]
    cluster_candidates: tuple[str, ...] = ()
    weight_candidates: tuple[str, ...] = ()
    missing_codes: tuple[int | float, ...] = (-9, -8, -7, -6, -5, -4, -3, -2, -1)
    is_rct: bool = False
    notes: str = ""

    def to_prompt_dict(self) -> dict[str, Any]:
        """Serialize strictly schema-level metadata (ZERO respondent row values)."""
        return {
            "dataset_id": self.dataset_id,
            "full_name": self.full_name,
            "data_path": self.data_path,
            "file_format": self.file_format,
            "raw_n": self.raw_n,
            "n_total_columns": self.n_total_columns,
            "columns_preview": list(self.columns),
            "cluster_candidates": list(self.cluster_candidates),
            "weight_candidates": list(self.weight_candidates),
            "missing_codes": list(self.missing_codes),
            "is_rct": self.is_rct,
            "notes": self.notes,
        }


def resolve_local_dataset_file(
    dataset_id: str,
    repo_root: str | Path,
    *,
    data_path_override: str | Path | None = None,
) -> tuple[Path, dict[str, Any]]:
    """Locate the primary tabular file (`.csv`, `.sav`, `.dta`, `.parquet`) for *dataset_id*."""
    root = Path(repo_root)
    if data_path_override is not None:
        p = Path(data_path_override)
        if any(tok.lower() in str(p).lower() for tok in _FORBIDDEN_PATH_TOKENS):
            raise PermissionError(f"Refusing to access sealed path: {p}")
        if not p.is_file():
            raise FileNotFoundError(f"Override data path not found: {p}")
        return p.resolve(), {"name": dataset_id, "full_name": dataset_id}

    if any(tok.lower() in dataset_id.lower() for tok in _FORBIDDEN_PATH_TOKENS):
        raise PermissionError(f"Refusing to access sealed dataset_id: {dataset_id}")

    reg_meta: dict[str, Any] = {"name": dataset_id, "full_name": dataset_id}
    reg_yaml = root / "data_registry" / "datasets" / f"{dataset_id}.yaml"
    if reg_yaml.is_file():
        try:
            reg_meta = yaml.safe_load(reg_yaml.read_text(encoding="utf-8")) or reg_meta
        except Exception:  # noqa: BLE001
            pass

    raw_file_hint = str(reg_meta.get("raw_file") or reg_meta.get("filename") or "").strip()
    candidates: list[Path] = []
    if raw_file_hint:
        candidates.append(root / "data" / "raw" / raw_file_hint)
        candidates.append(root / "data" / "raw" / dataset_id / raw_file_hint)
    for rel in _KNOWN_DATASET_RELPATHS.get(dataset_id, ()):
        candidates.append(root / rel)
    candidates.append(root / "data" / "raw" / f"{dataset_id}.csv")
    candidates.append(root / "data" / "raw" / f"{dataset_id}.sav")

    for cand in candidates:
        if cand.is_file() and not any(tok.lower() in str(cand).lower() for tok in _FORBIDDEN_PATH_TOKENS):
            return cand.resolve(), reg_meta

    ds_dir = root / "data" / "raw" / dataset_id
    if ds_dir.is_dir():
        for ext in ("*.csv", "*.sav", "*.parquet", "*.dta"):
            found = sorted(
                p
                for p in ds_dir.rglob(ext)
                if p.is_file()
                and not p.name.startswith(".")
                and not any(tok.lower() in str(p).lower() for tok in _FORBIDDEN_PATH_TOKENS)
            )
            if found:
                return found[0].resolve(), reg_meta

    raise FileNotFoundError(
        f"Could not locate tabular data file for dataset {dataset_id!r} under {root / 'data' / 'raw'}."
    )


def inspect_dataset_profile(
    dataset_id: str,
    repo_root: str | Path,
    *,
    data_path_override: str | Path | None = None,
    max_columns: int = 80,
) -> DatasetIllustrationProfile:
    """Inspect column names, types, labels, and row count WITHOUT exposing any raw row values."""
    data_file, reg_meta = resolve_local_dataset_file(
        dataset_id, repo_root, data_path_override=data_path_override
    )
    suffix = data_file.suffix.lower()
    full_name = str(reg_meta.get("full_name") or dataset_id)
    is_rct = "rct" in full_name.lower() or "randomized" in full_name.lower() or dataset_id.lower() == "project_star"

    col_entries: list[dict[str, Any]] = []
    raw_n = 0
    n_total_cols = 0
    all_col_names: list[str] = []

    if suffix in (".sav", ".zsav"):
        import pyreadstat

        _, meta = pyreadstat.read_sav(str(data_file), metadataonly=True, user_missing=True)
        all_col_names = [str(c) for c in (meta.column_names or [])]
        n_total_cols = len(all_col_names)
        raw_n = int(meta.number_rows or 0)
        labels_map = dict(meta.column_names_to_labels or {})
        types_map = dict(getattr(meta, "readstat_variable_types", None) or {})
        for cname in all_col_names[:max_columns]:
            col_entries.append(
                {
                    "name": cname,
                    "dtype": str(types_map.get(cname, "numeric")),
                    "label": str(labels_map.get(cname) or "")[:90],
                }
            )
    elif suffix == ".dta":
        import pyreadstat

        _, meta = pyreadstat.read_dta(str(data_file), metadataonly=True)
        all_col_names = [str(c) for c in (meta.column_names or [])]
        n_total_cols = len(all_col_names)
        raw_n = int(meta.number_rows or 0)
        labels_map = dict(meta.column_names_to_labels or {})
        for cname in all_col_names[:max_columns]:
            col_entries.append(
                {
                    "name": cname,
                    "dtype": "stata_var",
                    "label": str(labels_map.get(cname) or "")[:90],
                }
            )
    elif suffix == ".parquet":
        df_head = pd.read_parquet(data_file)
        raw_n = int(len(df_head))
        all_col_names = [str(c) for c in df_head.columns]
        n_total_cols = len(all_col_names)
        for cname in all_col_names[:max_columns]:
            col_entries.append({"name": cname, "dtype": str(df_head[cname].dtype), "label": ""})
    else:
        # CSV / TSV: read header + fast binary line count + usecols schema chunk (<0.05s even on 9,600-col CSVs)
        with open(data_file, "rb") as bfh:
            raw_n = max(0, sum(buf.count(b"\n") for buf in iter(lambda: bfh.read(1 << 20), b"")) - 1)
        with open(data_file, "r", encoding="utf-8", errors="replace") as fh:
            reader = csv.reader(fh)
            header = next(reader, [])
        all_col_names = [str(c).strip() for c in header if str(c).strip()]
        n_total_cols = len(all_col_names)
        preview_cols = all_col_names[:max_columns]
        df_schema = pd.read_csv(data_file, nrows=25, usecols=preview_cols or None, low_memory=False)
        for cname in preview_cols:
            dt = str(df_schema[cname].dtype) if cname in df_schema.columns else "unknown"
            col_entries.append({"name": cname, "dtype": dt, "label": ""})

    clusters = tuple(c for c in all_col_names if _CLUSTER_HINT_RE.search(c))[:10]
    weights = tuple(c for c in all_col_names if _WEIGHT_HINT_RE.search(c))[:10]
    ml_note = str(reg_meta.get("multilevel_note") or "")

    return DatasetIllustrationProfile(
        dataset_id=dataset_id,
        full_name=full_name,
        data_path=str(data_file),
        file_format=suffix.lstrip(".") or "csv",
        raw_n=raw_n,
        n_total_columns=n_total_cols,
        columns=tuple(col_entries),
        cluster_candidates=clusters,
        weight_candidates=weights,
        is_rct=is_rct,
        notes=ml_note[:240],
    )


def validate_generated_empirical_ast(code: str) -> list[str]:
    """Static AST safety + provenance check on `generated_empirical.py`."""
    errors: list[str] = []
    if not (code or "").strip():
        return ["Generated empirical illustration code is empty."]
    for tok in _FORBIDDEN_CODE_TOKENS:
        if tok in code:
            errors.append(f"Forbidden code token detected: {tok!r}")
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return [f"SyntaxError in generated empirical code: {exc}"]

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] in _FORBIDDEN_IMPORTS:
                    errors.append(f"Forbidden import in empirical code: {alias.name!r}")
        elif isinstance(node, ast.ImportFrom):
            if (node.module or "").split(".")[0] in _FORBIDDEN_IMPORTS:
                errors.append(f"Forbidden import-from in empirical code: {node.module!r}")

    if "verify_frozen" not in code:
        errors.append("Generated empirical script must verify frozen protocol SHA-256 via verify_frozen().")
    if "run_empirical" not in code:
        errors.append(
            "Generated empirical script must define entrypoint run_empirical(frozen_protocol_path, data_path, output_json_path)."
        )
    return errors


def _load_clean_dataframe_for_fallback(profile: DatasetIllustrationProfile, max_rows: int = 8000) -> pd.DataFrame:
    """Load targeted subset of columns cleanly into pandas for fast deterministic illustration."""
    p = Path(profile.data_path)
    suf = p.suffix.lower()
    target_cols = list(
        dict.fromkeys(
            [str(c["name"]) for c in profile.columns if c.get("name")]
            + list(profile.cluster_candidates)
            + list(profile.weight_candidates)
        )
    )
    if suf in (".sav", ".zsav"):
        import pyreadstat

        df, _ = pyreadstat.read_sav(
            str(p),
            usecols=target_cols or None,
            row_limit=max_rows,
            apply_value_formats=False,
            user_missing=False,
        )
        return df
    if suf == ".dta":
        import pyreadstat

        df, _ = pyreadstat.read_dta(
            str(p),
            usecols=target_cols or None,
            row_limit=max_rows,
            apply_value_formats=False,
        )
        return df
    if suf == ".parquet":
        return pd.read_parquet(p, columns=target_cols or None).head(max_rows)
    return pd.read_csv(p, nrows=max_rows, usecols=target_cols or None, low_memory=False)


def run_deterministic_empirical_comparison(
    *,
    protocol: SimulationProtocol,
    protocol_sha256: str,
    profile: DatasetIllustrationProfile,
    methods: Sequence[str],
) -> dict[str, Any]:
    """Deterministic local-CPU real-data illustration comparing competing arms on *profile*."""
    if not verify_frozen(protocol, protocol_sha256):
        raise RuntimeError("Frozen protocol SHA-256 verification failed in empirical illustration.")

    t_start = time.time()
    df_raw = _load_clean_dataframe_for_fallback(profile)
    raw_n = int(profile.raw_n if profile.raw_n > 0 else len(df_raw))

    # Replace standard negative NCES/survey sentinel codes with NaN on numeric columns
    num_cols: list[str] = []
    work = pd.DataFrame(index=df_raw.index)
    exclude_patterns = re.compile(
        r"(^id$|_id$|stu_id|sch_id|idschool|source_row_name|^unnamed|row_name|row_id|rownum|^index$|weight|wgt|fstuwt|brr|repwt)",
        re.IGNORECASE,
    )
    cat_focal_re = re.compile(
        r"(^cltype$|^star|treat|arm|interv|cond|group|sex|gender|female|^sx$)",
        re.IGNORECASE,
    )

    cluster_col = next((c for c in profile.cluster_candidates if c in df_raw.columns), None)
    weight_col = next((c for c in profile.weight_candidates if c in df_raw.columns), None)

    for col in df_raw.columns:
        if col in (cluster_col, weight_col) or exclude_patterns.search(str(col)):
            continue
        ser = pd.to_numeric(df_raw[col], errors="coerce")
        fin = ser.dropna()
        if len(fin) < 30 and cat_focal_re.search(str(col)):
            # Encode clean 2..5-category string treatment/group column (e.g. Project STAR cltype='small' vs 'reg')
            s_str = df_raw[col].dropna().astype(str).str.strip()
            vc = s_str.value_counts()
            if 2 <= len(vc) <= 5 and len(s_str) >= max(40, int(0.25 * len(df_raw))):
                pos_val = next((k for k in vc.index if "small" in k.lower() or "treat" in k.lower()), vc.index[0])
                enc = df_raw[col].where(df_raw[col].notna()).map(
                    lambda v: np.nan if pd.isna(v) else (1.0 if str(v).strip() == pos_val else 0.0)
                )
                work[str(col)] = pd.to_numeric(enc, errors="coerce")
                num_cols.append(str(col))
                continue
        if len(fin) < 30:
            continue
        # Treat negative integer survey missing codes (-9..-1) as missing when >=85% of finite values are >= 0
        if float((fin >= 0).mean()) >= 0.85:
            ser = ser.mask(ser.isin([-9, -8, -7, -6, -5, -4, -3, -2, -1]))
        fin2 = ser.dropna()
        if len(fin2) >= max(40, int(0.25 * len(df_raw))) and int(fin2.nunique()) >= 2:
            work[str(col)] = ser
            num_cols.append(str(col))
        if len(num_cols) >= 14:
            break

    if len(num_cols) < 2:
        raise RuntimeError(f"Dataset {profile.dataset_id} yielded fewer than 2 usable numeric analysis columns.")

    # Pick substantive continuous/multi-level outcome (preferring outcome-named columns, then cardinality)
    outcome_hint_re = re.compile(
        r"(score|outcome|ach|theta|gpa|earn|happy|stflife|trust|depress|anx|mood|stress|read|math|sci|^y$|_y$)",
        re.IGNORECASE,
    )
    focal_hint_re = re.compile(
        r"(cltype|star|treat|arm|interv|cond|group|sex|gender|female|^sx$|ses|educ|cntry|^t$)",
        re.IGNORECASE,
    )
    prior_prefix_re = re.compile(r"^(prior_|pre_|base_|lag_)", re.IGNORECASE)
    sorted_by_unique = sorted(
        num_cols,
        key=lambda c: (
            0 if prior_prefix_re.search(c) else (2 if outcome_hint_re.search(c) else 1),
            int(work[c].nunique()),
            float(work[c].notna().mean()),
        ),
        reverse=True,
    )
    outcome_col = sorted_by_unique[0]
    remaining = [c for c in num_cols if c != outcome_col]
    binary_cands = sorted(
        [c for c in remaining if int(work[c].dropna().nunique()) == 2],
        key=lambda c: (1 if focal_hint_re.search(c) else 0),
        reverse=True,
    )
    focal_col = binary_cands[0] if binary_cands else remaining[0]
    cov_cols = [c for c in remaining if c != focal_col][:5]

    analysis_df = pd.DataFrame({"y": work[outcome_col], "focal": work[focal_col]})
    for cc in cov_cols:
        analysis_df[cc] = work[cc]
    if cluster_col and cluster_col in df_raw.columns:
        analysis_df["_cluster"] = df_raw[cluster_col]
    if weight_col and weight_col in df_raw.columns:
        w_ser = pd.to_numeric(df_raw[weight_col], errors="coerce")
        w_ser = w_ser.where(w_ser > 0.0, np.nan)
        analysis_df["_weight"] = w_ser

    # Keep rows with observed focal predictor + covariates; allow outcome / complete-case subset cleanly
    complete_mask = analysis_df["y"].notna() & analysis_df["focal"].notna()
    for cc in cov_cols:
        analysis_df[cc] = analysis_df[cc].fillna(analysis_df[cc].median())
    df_cc = analysis_df.loc[complete_mask].copy()
    if len(df_cc) < 30:
        raise RuntimeError(f"Analytic sample too small ({len(df_cc)}) on {profile.dataset_id}.")

    # Standardize continuous outcome & dichotomize focal contrast at median if continuous for clean comparable effect scale
    y_vec = df_cc["y"].to_numpy(dtype=float)
    y_sd = float(np.std(y_vec, ddof=1))
    if y_sd > 1e-8:
        y_std = (y_vec - float(np.mean(y_vec))) / y_sd
    else:
        y_std = y_vec.copy()

    f_raw = df_cc["focal"].to_numpy(dtype=float)
    if int(np.unique(f_raw).size) == 2:
        u_vals = np.sort(np.unique(f_raw))
        t_vec = (f_raw == u_vals[-1]).astype(float)
    else:
        med = float(np.median(f_raw))
        t_vec = (f_raw > med).astype(float)
        if float(np.mean(t_vec)) in (0.0, 1.0):
            t_vec = (f_raw >= med).astype(float)

    X_cov = (
        df_cc[cov_cols].to_numpy(dtype=float)
        if cov_cols
        else np.zeros((len(df_cc), 1), dtype=float)
    )
    X_cov_std = (X_cov - np.mean(X_cov, axis=0)) / np.maximum(np.std(X_cov, axis=0), 1e-8)

    has_clusters = "_cluster" in df_cc.columns and int(df_cc["_cluster"].nunique()) >= 2
    clusters_arr = df_cc["_cluster"].astype(str).to_numpy() if has_clusters else np.arange(len(df_cc)).astype(str)
    n_clusters = int(pd.Series(clusters_arr).nunique()) if has_clusters else 0

    has_weights = "_weight" in df_cc.columns and int(df_cc["_weight"].notna().sum()) == len(df_cc)
    weights_arr = (
        df_cc["_weight"].to_numpy(dtype=float) / float(df_cc["_weight"].mean())
        if has_weights
        else np.ones(len(df_cc), dtype=float)
    )

    from src.research.sim_primitives import cluster_robust_ols_se

    active_arms = [m for m in methods if not is_oracle_arm(m)]
    excluded_oracle_arms = [m for m in methods if is_oracle_arm(m)]
    if not active_arms:
        active_arms = list(methods)

    arm_estimates: dict[str, dict[str, Any]] = {}
    arm_order: list[str] = []

    for idx, arm_name in enumerate(active_arms):
        t_arm0 = time.perf_counter()
        low_name = arm_name.lower()
        n_obs = len(y_std)

        if idx == 0 and any(k in low_name for k in ("unadj", "naive", "cc", "iid", "arm_a")):
            # Arm variant 1: Unadjusted / i.i.d. OLS contrast
            X_des = np.column_stack([np.ones(n_obs), t_vec])
            beta, *_ = np.linalg.lstsq(X_des, y_std, rcond=None)
            resid = y_std - X_des @ beta
            s2 = float(np.sum(resid ** 2)) / max(n_obs - X_des.shape[1], 1)
            se_vec = np.sqrt(np.maximum(np.diag(s2 * np.linalg.pinv(X_des.T @ X_des)), 1e-12))
            est_val = float(beta[1])
            se_val = float(se_vec[1])
        elif any(k in low_name for k in ("fe", "within", "demean", "fixed")) and has_clusters:
            # Within-cluster fixed-effects demeaned estimator + cluster-robust SE
            df_tmp = pd.DataFrame({"y": y_std, "t": t_vec, "cl": clusters_arr})
            for ci in range(X_cov_std.shape[1]):
                df_tmp[f"x{ci}"] = X_cov_std[:, ci]
            grp_means = df_tmp.groupby("cl").transform("mean")
            y_dm = (df_tmp["y"] - grp_means["y"]).to_numpy()
            X_dm_cols = [(df_tmp["t"] - grp_means["t"]).to_numpy()] + [
                (df_tmp[f"x{ci}"] - grp_means[f"x{ci}"]).to_numpy() for ci in range(X_cov_std.shape[1])
            ]
            X_des = np.column_stack(X_dm_cols)
            beta, *_ = np.linalg.lstsq(X_des, y_dm, rcond=None)
            resid = y_dm - X_des @ beta
            se_vec = cluster_robust_ols_se(X_des, resid, clusters_arr)
            est_val = float(beta[0])
            se_val = float(max(se_vec[0], 1e-8))
        elif any(k in low_name for k in ("dr", "aipw", "ipw", "ipcw", "flex", "forest", "boost")) or idx == len(active_arms) - 1:
            # Doubly-robust AIPW estimator with influence-function / cluster-aggregated SE
            from sklearn.linear_model import LogisticRegression, Ridge

            clf = LogisticRegression(C=1.0, max_iter=300)
            if int(np.unique(t_vec).size) == 2 and min(int(np.sum(t_vec == 1)), int(np.sum(t_vec == 0))) >= 5:
                clf.fit(X_cov_std, t_vec.astype(int), sample_weight=weights_arr)
                ps = np.clip(clf.predict_proba(X_cov_std)[:, 1], 0.05, 0.95)
            else:
                ps = np.full(n_obs, float(np.clip(np.mean(t_vec), 0.05, 0.95)))

            X_poly = np.hstack([X_cov_std, X_cov_std ** 2])
            m1 = Ridge(alpha=1.0).fit(X_poly[t_vec == 1], y_std[t_vec == 1], sample_weight=weights_arr[t_vec == 1]) if np.sum(t_vec == 1) >= 5 else None
            m0 = Ridge(alpha=1.0).fit(X_poly[t_vec == 0], y_std[t_vec == 0], sample_weight=weights_arr[t_vec == 0]) if np.sum(t_vec == 0) >= 5 else None
            mu1 = m1.predict(X_poly) if m1 is not None else np.full(n_obs, float(np.mean(y_std)))
            mu0 = m0.predict(X_poly) if m0 is not None else np.full(n_obs, float(np.mean(y_std)))

            psi = weights_arr * ((mu1 - mu0) + t_vec * (y_std - mu1) / ps - (1.0 - t_vec) * (y_std - mu0) / (1.0 - ps))
            est_val = float(np.mean(psi))
            e_if = psi - est_val
            if has_clusters and n_clusters >= 2:
                cl_s = pd.Series(e_if).groupby(clusters_arr).sum().to_numpy()
                se_val = math.sqrt((n_clusters / (n_clusters - 1.0)) * float(np.sum(cl_s ** 2))) / n_obs
            else:
                se_val = float(np.std(e_if, ddof=1)) / math.sqrt(n_obs)
        else:
            # Covariate-adjusted WLS / OLS with cluster-robust or HC1 sandwich SE
            sq_w = np.sqrt(weights_arr)
            X_raw = np.column_stack([np.ones(n_obs), t_vec, X_cov_std])
            X_w = X_raw * sq_w[:, None]
            y_w = y_std * sq_w
            beta, *_ = np.linalg.lstsq(X_w, y_w, rcond=None)
            resid_w = y_w - X_w @ beta
            if has_clusters and n_clusters >= 2:
                se_vec = cluster_robust_ols_se(X_w, resid_w, clusters_arr)
            else:
                # HC1 robust SE
                bread = np.linalg.pinv(X_w.T @ X_w)
                meat = (X_w * resid_w[:, None]).T @ (X_w * resid_w[:, None])
                cov_hc1 = (n_obs / max(n_obs - X_w.shape[1], 1)) * (bread @ meat @ bread)
                se_vec = np.sqrt(np.maximum(np.diag(cov_hc1), 1e-12))
            est_val = float(beta[1])
            se_val = float(max(se_vec[1], 1e-8))

        runtime_ms = (time.perf_counter() - t_arm0) * 1000.0
        ci_low = est_val - 1.959963984540054 * se_val
        ci_high = est_val + 1.959963984540054 * se_val
        safe_k = _safe_id(arm_name)
        arm_order.append(safe_k)
        arm_estimates[safe_k] = {
            "arm_label": arm_name,
            "estimate": round(est_val, 6),
            "se": round(se_val, 6),
            "ci_low": round(ci_low, 6),
            "ci_high": round(ci_high, 6),
            "ci_width": round(ci_high - ci_low, 6),
            "runtime_ms": round(max(runtime_ms, 0.05), 3),
        }

    pairwise_div: dict[str, dict[str, Any]] = {}
    max_div = 0.0
    max_se_ratio = 1.0
    for i in range(len(arm_order)):
        for j in range(i + 1, len(arm_order)):
            ka, kb = arm_order[i], arm_order[j]
            ra, rb = arm_estimates[ka], arm_estimates[kb]
            diff = abs(float(ra["estimate"]) - float(rb["estimate"]))
            se_rat = max(float(ra["se"]) / max(float(rb["se"]), 1e-8), float(rb["se"]) / max(float(ra["se"]), 1e-8))
            max_div = max(max_div, diff)
            max_se_ratio = max(max_se_ratio, se_rat)
            pairwise_div[f"{ka}_vs_{kb}"] = {
                "arm_a": ra["arm_label"],
                "arm_b": rb["arm_label"],
                "abs_diff": round(diff, 6),
                "se_ratio": round(se_rat, 4),
            }

    scope = (
        "experimental_rct_contrast"
        if profile.is_rct
        else "observational_non_causal_method_illustration"
    )
    weight_spec = f"normalized_design_weight ({weight_col})" if has_weights else "unweighted_sample"
    cluster_spec = f"clustered ({cluster_col}, G={n_clusters})" if has_clusters else "unclustered_individual"

    return {
        "dataset_id": profile.dataset_id,
        "dataset_full_name": profile.full_name,
        "raw_n": raw_n,
        "analytic_n": int(len(df_cc)),
        "n_clusters": n_clusters,
        "cluster_column": cluster_col or "none",
        "cluster_spec": cluster_spec,
        "weight_column": weight_col or "none",
        "weight_spec": weight_spec,
        "outcome_variable": outcome_col,
        "outcome_scale": "standardized_z_score",
        "focal_contrast_variable": focal_col,
        "n_covariates": len(cov_cols),
        "causal_or_descriptive_scope": scope,
        "ground_truth_known": False,
        "excluded_simulation_only_oracle_arms": excluded_oracle_arms,
        "arm_order": arm_order,
        "arms": arm_estimates,
        "pairwise_divergences": pairwise_div,
        "max_arm_divergence": round(max_div, 6),
        "max_se_ratio": round(max_se_ratio, 4),
        "total_arm_runtime_ms": round(sum(float(r["runtime_ms"]) for r in arm_estimates.values()), 3),
        "runtime_sec": round(sum(float(r["runtime_ms"]) for r in arm_estimates.values()) / 1000.0, 4),
    }


def build_empirical_displays(
    empirical_result: Mapping[str, Any],
    protocol_sha256: str,
    candidate_dir: Path,
) -> tuple[Path, Path]:
    """Build 100% `\\val{}`-locked APA Table 2 (`emp_tab2_illustration.tex`) & Figure 2 (`emp_fig2_illustration.pdf`)."""
    tables_dir = candidate_dir / "tables"
    figures_dir = candidate_dir / "figures"
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    ds_name = str(empirical_result.get("dataset_full_name") or empirical_result.get("dataset_id") or "Real Data")
    ds_esc = ds_name.replace("_", " ").replace("&", r"\&").replace("%", r"\%")
    scope_txt = (
        "randomized experimental contrast"
        if empirical_result.get("causal_or_descriptive_scope") == "experimental_rct_contrast"
        else "non-causal observational method-sensitivity illustration (population ground truth unobserved)"
    )

    arms_map = empirical_result.get("arms") or {}
    arm_keys = list(empirical_result.get("arm_order") or arms_map.keys())

    t2: list[str] = [
        r"\begin{table}[t]",
        r"\centering",
        (
            f"\\caption{{Empirical Method Illustration on {ds_esc} "
            f"($N_{{\\text{{raw}}}} = \\val{{results.empirical_illustration.raw_n}}$, "
            f"$n_{{\\text{{analytic}}}} = \\val{{results.empirical_illustration.analytic_n}}$)}}"
        ),
        r"\label{tab:emp_tab2_illustration}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lrrrrr}",
        r"\toprule",
        r"Estimator & Point Est. & Std.\ Error & 95\% CI Low & 95\% CI High & Runtime (ms) \\",
        r"\midrule",
    ]
    for ak in arm_keys:
        rec = arms_map[ak]
        lbl = _humanize_arm_label(str(rec.get("arm_label") or ak)).replace("&", r"\&").replace("%", r"\%")
        p = f"results.empirical_illustration.arms.{ak}"
        t2.append(
            f"{lbl} & \\val{{{p}.estimate}} & \\val{{{p}.se}} & "
            f"\\val{{{p}.ci_low}} & \\val{{{p}.ci_high}} & \\val{{{p}.runtime_ms}} \\\\"
        )
    t2 += [
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        (
            r"\begin{flushleft}\scriptsize \textit{Note.} Frozen ADEMP protocol digest \texttt{"
            + protocol_sha256[:16]
            + r"}. Standardized empirical outcome contrast across competing non-Oracle estimators; scope: "
            + scope_txt
            + r". Maximum pairwise point-estimate divergence = \val{results.empirical_illustration.max_arm_divergence}."
            r"\end{flushleft}"
        ),
        r"\end{table}",
    ]
    t2_path = tables_dir / "emp_tab2_illustration.tex"
    t2_path.write_text("\n".join(t2) + "\n", encoding="utf-8")

    # Figure 2: 2-panel real-data point estimates + 95% CIs (Panel A) & SE / CI-width comparison (Panel B)
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 9.2,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": ":",
        }
    )
    labels = [_humanize_arm_label(str(arms_map[k].get("arm_label") or k)) for k in arm_keys]
    ests = [float(arms_map[k]["estimate"]) for k in arm_keys]
    ses = [float(arms_map[k]["se"]) for k in arm_keys]
    ci_los = [float(arms_map[k]["ci_low"]) for k in arm_keys]
    ci_his = [float(arms_map[k]["ci_high"]) for k in arm_keys]
    y_pos = np.arange(len(arm_keys))
    palette = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.0), constrained_layout=True)
    for i, y_i in enumerate(y_pos):
        col = palette[i % len(palette)]
        ax1.errorbar(
            ests[i],
            y_i,
            xerr=[[ests[i] - ci_los[i]], [ci_his[i] - ests[i]]],
            fmt="o",
            color=col,
            markersize=6.0,
            capsize=3.5,
            linewidth=1.6,
        )
    ax1.axvline(0.0, color="#444444", linestyle="--", linewidth=0.9)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(labels, fontsize=8.5)
    ax1.invert_yaxis()
    ax1.set_xlabel("Standardized Point Estimate (95% CI)")
    ax1.set_title(f"A. Real-Data Estimates ({empirical_result.get('dataset_id')})", fontweight="bold")

    bars = ax2.barh(
        y_pos,
        ses,
        color=[palette[i % len(palette)] for i in range(len(arm_keys))],
        alpha=0.85,
        height=0.55,
    )
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(labels, fontsize=8.5)
    ax2.invert_yaxis()
    ax2.set_xlabel("Estimated Standard Error")
    ax2.set_title("B. Uncertainty / SE Sensitivity Across Estimators", fontweight="bold")
    for bar, se_v in zip(bars, ses):
        ax2.text(
            bar.get_width() * 1.02,
            bar.get_y() + bar.get_height() / 2.0,
            f"{se_v:.3f}",
            va="center",
            fontsize=8.0,
        )
    ax2.set_xlim(0.0, max(ses) * 1.25 if ses else 1.0)

    f2_path = figures_dir / "emp_fig2_illustration.pdf"
    fig.savefig(f2_path, bbox_inches="tight")
    plt.close(fig)
    return t2_path, f2_path


CustomEmpiricalRunner = Callable[[SimulationProtocol, str, DatasetIllustrationProfile, Sequence[str]], dict[str, Any]]


def run_empirical_illustration(
    *,
    protocol: SimulationProtocol,
    protocol_sha256: str,
    methods: Sequence[str],
    candidate_dir: str | Path,
    repo_root: str | Path,
    router: Phase2LLMRouter | None = None,
    data_path_override: str | Path | None = None,
    custom_empirical_runner: CustomEmpiricalRunner | None = None,
    use_llm_codegen: bool = True,
    timeout_s: int = 180,
) -> tuple[dict[str, Any], Path, Path]:
    """Execute sandboxed real-data empirical illustration and build Table 2 & Figure 2."""
    cdir = Path(candidate_dir)
    root = Path(repo_root)
    dataset_id = str(protocol.extra.get("recommended_dataset") or "hsls09_public").strip() or "hsls09_public"
    profile = inspect_dataset_profile(dataset_id, root, data_path_override=data_path_override)

    emp_result: dict[str, Any] | None = None
    if custom_empirical_runner is not None:
        emp_result = custom_empirical_runner(protocol, protocol_sha256, profile, methods)
    elif use_llm_codegen and router is not None and router.mock_caller is None:
        # Attempt autonomous sandboxed `generated_empirical.py` first (zero raw rows in prompt!)
        emp_script = cdir / "generated_empirical.py"
        frozen_path = cdir / "frozen_protocol.json"
        out_emp_json = cdir / "empirical_illustration_output.json"
        active_arms = [m for m in methods if not is_oracle_arm(m)] or list(methods)

        sys_emp = (
            "You are a quantitative methodologist writing a sandboxed Python 3.12 real-data empirical "
            "illustration script `generated_empirical.py` applying competing non-Oracle estimators from "
            "a frozen ADEMP protocol to a local dataset schema (ZERO fabricated numbers).\n"
            "STRICT RULES:\n"
            "1. Use ONLY stdlib + numpy, scipy, pandas, sklearn, statsmodels, pyreadstat, and "
            "`src.research.protocol` (`protocol_from_dict`, `verify_frozen`) + `src.research.sim_primitives`.\n"
            "2. Define `run_empirical(frozen_protocol_path: str, data_path: str, output_json_path: str) -> dict` "
            "and CLI `if __name__ == '__main__':` accepting `--frozen-protocol`, `--data-path`, `--output-json`.\n"
            "3. Verify `verify_frozen(protocol, proto_sha)` before reading `data_path`.\n"
            "4. Clean missing sentinel codes (-9..-1), standardize or clearly define outcome & focal contrast, "
            f"evaluate EVERY active arm in {active_arms}, and write JSON with exact keys: "
            "`dataset_id`, `dataset_full_name`, `raw_n`, `analytic_n`, `n_clusters`, `cluster_column`, "
            "`cluster_spec`, `weight_column`, `weight_spec`, `outcome_variable`, `focal_contrast_variable`, "
            "`n_covariates`, `causal_or_descriptive_scope`, `ground_truth_known` (false), "
            "`excluded_simulation_only_oracle_arms`, `arm_order`, `arms` (mapping safe_arm_id -> "
            "{arm_label, estimate, se, ci_low, ci_high, ci_width, runtime_ms}), `pairwise_divergences`, "
            "`max_arm_divergence`, `max_se_ratio`, `runtime_sec`.\n"
            "5. Return ONLY raw Python source code."
        )
        usr_emp = (
            f"FROZEN PROTOCOL (SHA-256={protocol_sha256}):\n{json.dumps(protocol.to_dict(), indent=2)}\n\n"
            f"SCHEMA-ONLY DATASET PROFILE (ZERO RAW ROWS):\n{json.dumps(profile.to_prompt_dict(), indent=2)}\n"
        )
        try:
            res = router.call("empirical_codegen", sys_emp, usr_emp)
            txt = res.text.strip()
            if txt.startswith("```"):
                txt = re.sub(r"^```(?:python|py)?\s*", "", txt)
                txt = re.sub(r"\s*```$", "", txt)
            code_txt = txt.strip() + "\n"
            ast_errs = validate_generated_empirical_ast(code_txt)
            if not ast_errs and frozen_path.is_file():
                emp_script.write_text(code_txt, encoding="utf-8")
                env = dict(os.environ)
                env["PYTHONPATH"] = str(root)
                proc = subprocess.run(
                    [
                        sys.executable,
                        str(emp_script),
                        "--frozen-protocol",
                        str(frozen_path),
                        "--data-path",
                        profile.data_path,
                        "--output-json",
                        str(out_emp_json),
                    ],
                    cwd=str(root),
                    env=env,
                    capture_output=True,
                    text=True,
                    errors="replace",
                    timeout=timeout_s,
                    check=False,
                )
                if proc.returncode == 0 and out_emp_json.is_file():
                    loaded = json.loads(out_emp_json.read_text(encoding="utf-8"))
                    if isinstance(loaded, dict) and loaded.get("arms") and loaded.get("analytic_n"):
                        emp_result = loaded
        except Exception:  # noqa: BLE001
            emp_result = None

    if emp_result is None:
        emp_result = run_deterministic_empirical_comparison(
            protocol=protocol,
            protocol_sha256=protocol_sha256,
            profile=profile,
            methods=methods,
        )
        # Also write transparent deterministic runner script for full audit provenance
        (cdir / "generated_empirical.py").write_text(
            "# Executed via QMARS deterministic certified empirical illustration runner\n"
            "from src.research.protocol import verify_frozen\n"
            "from src.research.empirical_illustration import run_deterministic_empirical_comparison\n",
            encoding="utf-8",
        )

    t2_path, f2_path = build_empirical_displays(emp_result, protocol_sha256, cdir)
    return emp_result, t2_path, f2_path
