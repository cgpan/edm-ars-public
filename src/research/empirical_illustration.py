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
import re
import textwrap
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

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
    r"(^idschool$|^idclass$|^sch$|^schid$|^school$|^school_id$|^sch_id$|^strat_id$|^psu$|^cluster$|^cluster_id$|^cntry$|^cnt$|^country$|^site$|^site_id$|^clinic$|^subject$|^subject_id$|^person$|^person_id$|^pid$|^id_subj$|^class_id$|^clid$|^district$|^study$|^study_id$)",
    re.IGNORECASE,
)
_WEIGHT_HINT_RE = re.compile(
    r"(^totwgt$|^w1student$|^bystuwt$|^dweight$|^pspwght$|weight|wgt|fstuwt|pweight|stu_wgt|byf3wt|w4w1stu)",
    re.IGNORECASE,
)
_SUBSTANTIVE_COL_RE = re.compile(
    r"(^bsmalg0|^bsmnum0|^bsmgeo0|^bsmdat0|^bsmkno0|^bsmapp0|^bsmmat0|^bsssci0|^bsbgsc|^bsbgsl|^bsbgsv|^bsbgsec$|^itsex$|^bsdage$|"
    r"^x[12]txmtscor$|^x1mtheff$|^x[12]ses$|^x1sex$|^x1school|"
    r"^bytxmstd$|^bytxrstd$|^bymathse$|^byses[12]$|^bysex$|^f1txmstd$|"
    r"^happy$|^stflife$|^ppltrst$|^fltanx$|^gndr$|^eduyrs$|^agea$|^hinctnta$|^health$|"
    r"^read$|^math$|^cltype$|^ses$|^sx$|^exp$|"
    r"^q\d+$|^day$|^beep|score|outcome|theta|gpa|affect|mood|stress|depress|anx|^y$|_y$|^t$|^yi$|^vi$|^year$)",
    re.IGNORECASE,
)
_ADMIN_OR_WEIGHT_EXCLUDE_RE = re.compile(
    r"(^id$|^id_|_id$|^idno$|^idstud$|^idschool$|^idclass$|^idcntry$|^idbook$|^idpop$|^idgrade|"
    r"stu_id|sch_id|ncesid|strat_id|^psu$|source_row_name|^unnamed|row_name|row_id|rownum|^index$|"
    r"weight|wgt|wt$|^w[1-4][a-z]|mathtch|scitch|brr|repwt|"
    r"univ|cohrt|^duration$|^scheduled$|^issued$|^response$|proddate|edition|essround|^version$|^scope$|^cty$)",
    re.IGNORECASE,
)


def _select_substantive_preview_columns(
    all_col_names: Sequence[str],
    *,
    is_longitudinal_ema: bool,
    max_columns: int,
) -> tuple[list[str], tuple[str, ...], tuple[str, ...]]:
    """Prioritize cluster, weight, and substantive outcome/treatment/covariate columns across wide survey files."""
    clusters = [c for c in all_col_names if _CLUSTER_HINT_RE.search(c)]
    if is_longitudinal_ema:
        for c in all_col_names:
            if c.lower() in ("id", "participant", "subject_id", "person_id") and c not in clusters:
                clusters.insert(0, c)
    # Put school/person/country cluster columns ahead of strata/country constants
    clusters.sort(
        key=lambda c: (
            0 if c.lower() in ("idschool", "sch", "sch_id", "id", "cntry") else 1,
            all_col_names.index(c),
        )
    )
    weights = [c for c in all_col_names if _WEIGHT_HINT_RE.search(c)]
    weights.sort(
        key=lambda c: (
            0 if c.lower() in ("totwgt", "w1student", "bystuwt", "dweight", "pspwght") else 1,
            all_col_names.index(c),
        )
    )
    substantive = [
        c
        for c in all_col_names
        if _SUBSTANTIVE_COL_RE.search(c) and not _ADMIN_OR_WEIGHT_EXCLUDE_RE.search(c)
    ]
    selected: list[str] = []
    for pool in (clusters[:6], weights[:4], substantive, all_col_names):
        for c in pool:
            if c not in selected:
                selected.append(c)
            if len(selected) >= max_columns:
                break
        if len(selected) >= max_columns:
            break
    return selected, tuple(clusters[:10]), tuple(weights[:10])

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
    {"cr", "cr1", "cr2", "cr3", "crve", "hc1", "hc2", "hc3", "ols", "wls", "aipw", "ipw", "ipcw", "dml", "dr", "fe", "re", "eb", "sam", "pv", "irt", "cfa", "sem", "dsem", "bcmm", "ar", "mar", "mnar", "mcar", "ics", "iid", "scp", "mcp", "hcp", "cw", "dagjk", "psu", "gls", "lmm", "glmm", "fpc", "se", "rct", "ema", "cc", "mice", "cv", "icc", "ate", "att", "atc", "brr", "fiml", "wlsmv", "mlr", "rmsea", "cfi", "srmr"}
)
_MIXED_CASE_TOKENS: dict[str, str] = {
    "iate": "iATE",
    "cate": "cATE",
}

_EMP_COMPOUND_MAP: tuple[tuple[str, str], ...] = (
    ("personmeancentered", "Person-Mean-Centered"),
    ("nickellcorrected", "Nickell-Corrected"),
    ("pooleduncentered", "Pooled Uncentered"),
    ("clusterweighted", "Cluster-Weighted"),
    ("crossfitted", "Cross-Fitted"),
    ("crosstted", "Cross-Fitted"),
    ("tau_0^2", "Intercept Variance"),
    ("tau 0^2", "Intercept Variance"),
    ("tau0", "(Intercept Variance)"),
    ("phi_w", "Within-Person AR(1)"),
)


def _humanize_arm_label(raw: str) -> str:
    txt = str(raw or "").strip()
    txt = re.sub(r"\s*\[[^\]]*\]\s*", " ", txt).strip()
    for s_tok, d_tok in _EMP_COMPOUND_MAP:
        txt = re.sub(re.escape(s_tok), d_tok, txt, flags=re.IGNORECASE)
    parts = [p for p in re.split(r"[_\s]+", txt) if p]
    if not parts:
        return "Estimator"
    out: list[str] = []
    for p in parts:
        clean_p = p.strip("()")
        low = clean_p.lower()
        if low in _MIXED_CASE_TOKENS:
            rep = _MIXED_CASE_TOKENS[low]
            out.append(f"({rep})" if p.startswith("(") and p.endswith(")") else rep)
        elif low in _ACRONYM_TOKENS:
            rep = low.upper()
            out.append(f"({rep})" if p.startswith("(") and p.endswith(")") else rep)
        elif re.match(r"^[jntgm](\d+)$", low):
            out.append(f"{low[0].upper()}={low[1:]}")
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
        except (OSError, yaml.YAMLError):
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

    if reg_meta.get("metadat_object"):
        from src.meta_analysis_engine import materialize_meta_corpus_dataframe

        cache_dir = root / "output" / "_metadat_cache" / dataset_id
        _, csv_out = materialize_meta_corpus_dataframe(reg_meta, work_dir=cache_dir)
        return csv_out.resolve(), reg_meta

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

    is_ema = "ema" in dataset_id.lower() or "ema" in full_name.lower() or "intensive" in full_name.lower()

    if suffix in (".sav", ".zsav"):
        import pyreadstat

        _, meta = pyreadstat.read_sav(str(data_file), metadataonly=True, user_missing=True)
        all_col_names = [str(c) for c in (meta.column_names or [])]
        n_total_cols = len(all_col_names)
        raw_n = int(meta.number_rows or 0)
        labels_map = dict(meta.column_names_to_labels or {})
        types_map = dict(getattr(meta, "readstat_variable_types", None) or {})
        preview_cols, clusters, weights = _select_substantive_preview_columns(
            all_col_names, is_longitudinal_ema=is_ema, max_columns=max_columns
        )
        for cname in preview_cols:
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
        preview_cols, clusters, weights = _select_substantive_preview_columns(
            all_col_names, is_longitudinal_ema=is_ema, max_columns=max_columns
        )
        for cname in preview_cols:
            col_entries.append(
                {
                    "name": cname,
                    "dtype": "stata_var",
                    "label": str(labels_map.get(cname) or "")[:90],
                }
            )
    elif suffix == ".parquet":
        df_head = pd.read_parquet(data_file)
        raw_n = len(df_head)
        all_col_names = [str(c) for c in df_head.columns]
        n_total_cols = len(all_col_names)
        preview_cols, clusters, weights = _select_substantive_preview_columns(
            all_col_names, is_longitudinal_ema=is_ema, max_columns=max_columns
        )
        for cname in preview_cols:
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
        preview_cols, clusters, weights = _select_substantive_preview_columns(
            all_col_names, is_longitudinal_ema=is_ema, max_columns=max_columns
        )
        df_schema = pd.read_csv(data_file, nrows=25, usecols=preview_cols or None, low_memory=False)
        for cname in preview_cols:
            dt = str(df_schema[cname].dtype) if cname in df_schema.columns else "unknown"
            col_entries.append({"name": cname, "dtype": dt, "label": ""})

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
        elif isinstance(node, ast.ImportFrom) and (node.module or "").split(".")[0] in _FORBIDDEN_IMPORTS:
            errors.append(f"Forbidden import-from in empirical code: {node.module!r}")

    if "verify_frozen" not in code:
        errors.append("Generated empirical script must verify frozen protocol SHA-256 via verify_frozen().")
    if "run_empirical" not in code:
        errors.append(
            "Generated empirical script must define entrypoint run_empirical(frozen_protocol_path, data_path, output_json_path)."
        )
    return errors


def load_dataset_contract_rules(dataset_id: str, repo_root: Path) -> dict[str, Any]:
    """Load Tier-1 dataset contract metadata (`data_registry/datasets/<id>.yaml`) if registered."""
    reg_dir = Path(repo_root) / "data_registry" / "datasets"
    for cand in (reg_dir / f"{dataset_id}.yaml", reg_dir / f"{dataset_id.lower()}.yaml"):
        if cand.is_file():
            try:
                data = yaml.safe_load(cand.read_text(encoding="utf-8")) or {}
            except (OSError, yaml.YAMLError):
                continue
            if isinstance(data, dict):
                return data
    return {}


def format_dataset_contract_prompt_block(dataset_id: str, repo_root: Path) -> str:
    """Format mandatory Tier-1 dataset psychometric, survey, and experimental design rules for codegen/writing."""
    cfg = load_dataset_contract_rules(dataset_id, repo_root)
    if not cfg:
        return ""
    lines = [
        f"## MANDATORY TIER-1 DATASET CONTRACT FOR `{cfg.get('name', dataset_id)}`",
        f"- **Full Name:** {cfg.get('full_name', dataset_id)}",
        f"- **Access Tier:** `{cfg.get('access_tier', cfg.get('access', 'public_use'))}` (NEVER describe public-use data as restricted-use!)",
    ]
    pv = cfg.get("plausible_values")
    if isinstance(pv, Mapping) and pv.get("pre_averaging_forbidden"):
        lines.append(
            "- **CRITICAL PLAUSIBLE-VALUES RULE:** NEVER pre-average plausible values (`BSMMAT01..05`) before fitting! "
            "Fit the model separately to each plausible-value draw m=1..M and combine via Rubin (1987) pooling rules."
        )
    ps = cfg.get("psychometric_scales")
    if isinstance(ps, Mapping) and ps.get("mixed_valence_raw_mean_forbidden"):
        lines.append(
            f"- **CRITICAL PSYCHOMETRIC VALENCE RULE:** {ps.get('note', 'Do NOT average opposite-valence items raw.')} "
            f"Valid negative-affect items: {ps.get('negative_affect_distress_items', [])}."
        )
    ed = cfg.get("experimental_design")
    if isinstance(ed, Mapping):
        lines.append(
            f"- **EXPERIMENTAL DESIGN CONTRACT (`{ed.get('type')}`):** Condition on randomization blocks "
            f"`{ed.get('randomization_block_variables', [])}` and document exact participant flow."
        )
    sd = cfg.get("survey_design")
    if isinstance(sd, Mapping):
        lines.append(
            f"- **SURVEY DESIGN CONTRACT:** cluster=`{sd.get('cluster')}`, stratum=`{sd.get('stratum')}`, "
            f"weights=`{sd.get('weights')}`."
        )
    for pf in cfg.get("common_pitfalls") or []:
        if isinstance(pf, Mapping):
            lines.append(f"- **Pitfall Guard (`{pf.get('id')}` [{pf.get('severity')}]):** {pf.get('check')}")
    return "\n".join(lines)


def validate_empirical_code_against_dataset_contract(code: str, dataset_id: str, repo_root: Path) -> list[str]:
    """Deterministic pre-execution check blocking dataset-specific psychometric/experimental felonies."""
    cfg = load_dataset_contract_rules(dataset_id, repo_root)
    if not cfg:
        return []
    errs: list[str] = []
    pv = cfg.get("plausible_values")
    if (
        isinstance(pv, Mapping)
        and pv.get("pre_averaging_forbidden")
        and re.search(r"BSMMAT01.*BSMMAT05.*\.mean\s*\(\s*axis\s*=\s*1", code, re.DOTALL)
    ):
        errs.append("Forbidden pre-averaging of TIMSS plausible values (`BSMMAT01..05.mean(axis=1)`) detected.")
    ps = cfg.get("psychometric_scales")
    if (
        isinstance(ps, Mapping)
        and ps.get("mixed_valence_raw_mean_forbidden")
        and re.search(r"Q1.*Q18.*\.mean\s*\(\s*axis\s*=\s*1|mean_Q1_to_Q18", code, re.DOTALL)
    ):
        errs.append("Forbidden unreversed raw row-mean across mixed-valence `Q1..Q18` EMA items detected.")
    return errs


def _load_clean_dataframe_for_fallback(profile: DatasetIllustrationProfile, max_rows: int = 60000) -> pd.DataFrame:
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

    df_raw = _load_clean_dataframe_for_fallback(profile)
    raw_n = int(profile.raw_n if profile.raw_n > 0 else len(df_raw))

    # Replace standard negative NCES/survey sentinel codes with NaN on numeric columns
    num_cols: list[str] = []
    work = pd.DataFrame(index=df_raw.index)
    exclude_patterns = _ADMIN_OR_WEIGHT_EXCLUDE_RE
    cat_focal_re = re.compile(
        r"(^cltype$|^star|treat|arm|interv|cond|group|sex|gender|female|^sx$|^gndr$|^itsex$)",
        re.IGNORECASE,
    )

    cluster_col: str | None = None
    for cand_cl in profile.cluster_candidates:
        if cand_cl not in df_raw.columns:
            continue
        cl_s = df_raw[cand_cl].dropna()
        cl_num = pd.to_numeric(cl_s, errors="coerce")
        if cl_num.notna().mean() >= 0.8:
            cl_s = cl_num.mask(cl_num < 0).dropna()
        n_u = int(cl_s.nunique())
        if 2 <= n_u <= max(50, int(0.65 * len(df_raw))):
            cluster_col = cand_cl
            break

    # V11 M4: When public-use NCES data (e.g. HSLS:09) suppresses explicit SCH_ID, recover
    # pseudo-school clusters from school-level scale fingerprints before running clustered arms.
    if cluster_col is None:
        from src.empirical_causal_designs import reconstruct_pseudo_school_clusters

        df_recon, recon_col, recon_diag = reconstruct_pseudo_school_clusters(df_raw, min_valid_clusters=30)
        if recon_col is not None and recon_diag.get("status") in ("success", "explicit_cluster_column"):
            df_raw = df_recon
            cluster_col = recon_col

    weight_col: str | None = None
    for cand_wt in profile.weight_candidates:
        if cand_wt not in df_raw.columns:
            continue
        wt_s = pd.to_numeric(df_raw[cand_wt], errors="coerce")
        if int((wt_s > 0).sum()) >= max(30, int(0.5 * len(df_raw))):
            weight_col = cand_wt
            break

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
                    lambda v, _pv=pos_val: np.nan if pd.isna(v) else (1.0 if str(v).strip() == _pv else 0.0)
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
        if len(num_cols) >= 32:
            break

    if len(num_cols) < 2:
        raise RuntimeError(f"Dataset {profile.dataset_id} yielded fewer than 2 usable numeric analysis columns.")

    # Pick substantive continuous/multi-level outcome (preferring outcome-named columns, then cardinality)
    outcome_hint_re = re.compile(
        r"(^bsmalg01$|^bsmnum01$|^bsmmat01$|^bsbgscm$|^x[12]txmtscor$|^bytxmstd$|^happy$|^stflife$|^read$|^math$|^q1$|score|outcome|ach|theta|gpa|earn|ppltrst|depress|fltanx|anx|mood|stress|sci|^y$|_y$)",
        re.IGNORECASE,
    )
    focal_hint_re = re.compile(
        r"(cltype|star|treat|arm|interv|cond|group|itsex|bysex|x1sex|gndr|sex|gender|female|^sx$|byses1|x1ses|bsbgsec|ses|eduyrs|educ|^day$|^t$)",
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
        cl_raw = df_raw[cluster_col]
        cl_num = pd.to_numeric(cl_raw, errors="coerce")
        if cl_num.notna().mean() >= 0.8:
            cl_raw = cl_num.mask(cl_num < 0)
        analysis_df["_cluster"] = cl_raw
    if weight_col and weight_col in df_raw.columns:
        w_ser = pd.to_numeric(df_raw[weight_col], errors="coerce")
        w_ser = w_ser.where(w_ser > 0.0, np.nan)
        analysis_df["_weight"] = w_ser

    # Keep rows with observed focal predictor + covariates; allow outcome / complete-case subset cleanly
    complete_mask = analysis_df["y"].notna() & analysis_df["focal"].notna()
    if "_cluster" in analysis_df.columns and int(analysis_df["_cluster"].notna().sum()) >= 30:
        complete_mask = complete_mask & analysis_df["_cluster"].notna()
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

    # Outcome on SD-scaled metric without forcing unweighted mean to 0 when `_mu` mean arms are evaluated
    has_mean_arms = any(m.lower().endswith(("_mu", "_mean")) for m in active_arms)
    is_conformal_arms = any(any(k in m.lower() for k in ("scp", "mcp", "hcp", "conformal")) for m in active_arms)
    # Observe full baseline covariates/group on rows with valid focal + covariates to model real outcome nonresponse R_obs
    obs_base_mask = analysis_df["focal"].notna()
    if "_cluster" in analysis_df.columns and int(analysis_df["_cluster"].notna().sum()) >= 30:
        obs_base_mask = obs_base_mask & analysis_df["_cluster"].notna()
    df_full_base = analysis_df.loc[obs_base_mask].copy()
    r_obs_full = df_full_base["y"].notna().to_numpy(dtype=float)

    conformal_cache: dict[str, Any] = {}
    if is_conformal_arms:
        from sklearn.linear_model import Ridge

        rng_cf = np.random.default_rng(20261216)
        uniq_cl = np.unique(clusters_arr)
        perm_cl = rng_cf.permutation(uniq_cl)
        n_cl_tot = len(perm_cl)
        if n_cl_tot >= 12:
            n_tr = max(4, int(0.50 * n_cl_tot))
            n_ca = max(4, int(0.25 * n_cl_tot))
            tr_set = set(perm_cl[:n_tr])
            ca_set = set(perm_cl[n_tr : n_tr + n_ca])
            tr_m = np.array([c in tr_set for c in clusters_arr], dtype=bool)
            ca_m = np.array([c in ca_set for c in clusters_arr], dtype=bool)
            te_m = ~(tr_m | ca_m)
        else:
            perm_idx = rng_cf.permutation(len(y_std))
            n_tr = int(0.50 * len(y_std))
            n_ca = int(0.25 * len(y_std))
            tr_m = np.zeros(len(y_std), dtype=bool)
            ca_m = np.zeros(len(y_std), dtype=bool)
            tr_m[perm_idx[:n_tr]] = True
            ca_m[perm_idx[n_tr : n_tr + n_ca]] = True
            te_m = ~(tr_m | ca_m)

        Z_cf = np.column_stack([t_vec, X_cov_std])
        reg_cf = Ridge(alpha=1.0).fit(Z_cf[tr_m], y_std[tr_m])
        res_ca = np.abs(y_std[ca_m] - reg_cf.predict(Z_cf[ca_m]))
        res_te = np.abs(y_std[te_m] - reg_cf.predict(Z_cf[te_m]))
        # 8 subgroups: binary focal x quartile of primary covariate so small subgroups are tested
        q_edges = np.quantile(X_cov_std[:, 0], [0.25, 0.50, 0.75])
        cov_q = np.digitize(X_cov_std[:, 0], q_edges)
        grp_all = (t_vec.astype(int) * 4 + cov_q).astype(int)
        grp_ca, grp_te = grp_all[ca_m], grp_all[te_m]
        cl_ca, cl_te = clusters_arr[ca_m], clusters_arr[te_m]
        cl_counts_ca = pd.Series(cl_ca).value_counts().to_dict()
        w_ca_cl = np.array([1.0 / max(float(cl_counts_ca.get(c, 1)), 1.0) for c in cl_ca], dtype=float)
        w_ca_unif = np.ones(len(res_ca), dtype=float)

        def _w_quantile(scores: np.ndarray, wts: np.ndarray, alpha_lvl: float = 0.10) -> float:
            if len(scores) == 0:
                return 2.0
            ord_i = np.argsort(scores)
            s_s, w_s = scores[ord_i], wts[ord_i]
            cw = np.cumsum(w_s) / max(float(np.sum(w_s)), 1e-12)
            lvl = min((1.0 - alpha_lvl) * (1.0 + 1.0 / max(len(scores), 1)), 1.0)
            idx_q = int(np.searchsorted(cw, lvl, side="left"))
            return float(s_s[min(idx_q, len(s_s) - 1)])

        conformal_cache = {
            "res_ca": res_ca,
            "res_te": res_te,
            "grp_ca": grp_ca,
            "grp_te": grp_te,
            "cl_te": cl_te,
            "w_ca_cl": w_ca_cl,
            "w_ca_unif": w_ca_unif,
            "w_quantile": _w_quantile,
        }

    for idx, arm_name in enumerate(active_arms):
        t_arm0 = time.perf_counter()
        low_name = arm_name.lower()
        n_obs = len(y_std)
        is_mu_estimand = has_mean_arms and low_name.endswith(("_mu", "_mean"))

        if is_conformal_arms and conformal_cache:
            res_ca = conformal_cache["res_ca"]
            res_te = conformal_cache["res_te"]
            grp_ca = conformal_cache["grp_ca"]
            grp_te = conformal_cache["grp_te"]
            cl_te = conformal_cache["cl_te"]
            w_q = conformal_cache["w_quantile"]
            alpha_cf = 0.10
            if "scp" in low_name or ("arm_a" in low_name and "mcp" not in low_name and "hcp" not in low_name):
                qm = w_q(res_ca, conformal_cache["w_ca_unif"], alpha_cf)
                q_te = np.full(len(res_te), qm, dtype=float)
            elif "mcp" in low_name:
                qm = w_q(res_ca, conformal_cache["w_ca_unif"], alpha_cf)
                qg_map = {
                    g: (w_q(res_ca[grp_ca == g], conformal_cache["w_ca_unif"][grp_ca == g], alpha_cf) if np.any(grp_ca == g) else qm)
                    for g in np.unique(grp_te)
                }
                q_te = np.array([qg_map[g] for g in grp_te], dtype=float)
            elif "no_shrink" in low_name or "c0" in low_name:
                qm = w_q(res_ca, conformal_cache["w_ca_cl"], alpha_cf)
                qg_map = {
                    g: (w_q(res_ca[grp_ca == g], conformal_cache["w_ca_cl"][grp_ca == g], alpha_cf) if np.any(grp_ca == g) else qm)
                    for g in np.unique(grp_te)
                }
                q_te = np.array([qg_map[g] for g in grp_te], dtype=float)
            else:
                qm = w_q(res_ca, conformal_cache["w_ca_cl"], alpha_cf)
                qg_map = {}
                for g in np.unique(grp_te):
                    m_g = grp_ca == g
                    n_g = int(np.sum(m_g))
                    if n_g == 0:
                        qg_map[g] = qm
                    else:
                        qg_raw = w_q(res_ca[m_g], conformal_cache["w_ca_cl"][m_g], alpha_cf)
                        lam = n_g / (n_g + 25.0)
                        qg_map[g] = lam * qg_raw + (1.0 - lam) * qm
                q_te = np.array([qg_map[g] for g in grp_te], dtype=float)

            hit_te = (res_te <= q_te).astype(float)
            cl_cov = pd.Series(hit_te).groupby(cl_te).mean().to_numpy(dtype=float)
            if len(cl_cov) >= 4:
                est_val = float(np.mean(cl_cov))
                se_val = float(np.std(cl_cov, ddof=1)) / math.sqrt(len(cl_cov))
            else:
                est_val = float(np.mean(hit_te))
                se_val = math.sqrt(max(est_val * (1.0 - est_val), 1e-6) / max(len(hit_te), 1))
            conformal_cache[f"width_{arm_name}"] = round(float(np.mean(2.0 * q_te)), 6)
        elif is_mu_estimand:
            # Distinct weighted outcome-mean estimators (CC, MICE/regression-imputation, IPW, AIPW)
            from sklearn.linear_model import LogisticRegression, Ridge

            X_full = df_full_base[cov_cols].to_numpy(dtype=float) if cov_cols else np.zeros((len(df_full_base), 1), dtype=float)
            X_full_s = (X_full - np.mean(X_full, axis=0)) / np.maximum(np.std(X_full, axis=0), 1e-8)
            f_full_raw = df_full_base["focal"].to_numpy(dtype=float)
            if int(np.unique(f_full_raw).size) == 2:
                t_full = (f_full_raw == np.sort(np.unique(f_full_raw))[-1]).astype(float)
            else:
                t_full = (f_full_raw > float(np.median(f_full_raw))).astype(float)
            w_full = (
                df_full_base["_weight"].fillna(df_full_base["_weight"].median()).to_numpy(dtype=float)
                if "_weight" in df_full_base.columns and df_full_base["_weight"].notna().any()
                else np.ones(len(df_full_base), dtype=float)
            )
            w_full = np.where(w_full > 0, w_full, 1.0)
            w_full = w_full / float(np.mean(w_full))
            y_full_raw = df_full_base["y"].to_numpy(dtype=float)
            obs_idx = r_obs_full == 1.0
            y_obs_sc = y_full_raw[obs_idx] / max(y_sd, 1e-8)
            Z_full = np.column_stack([t_full, X_full_s])

            if any(k in low_name for k in ("cc", "unadj", "naive", "arm_a")):
                w_cc = w_full[obs_idx]
                est_val = float(np.sum(w_cc * y_obs_sc) / np.sum(w_cc))
                infl = (w_cc / np.mean(w_cc)) * (y_obs_sc - est_val)
                se_val = float(np.std(infl, ddof=1)) / math.sqrt(len(y_obs_sc))
            elif "mice" in low_name or "imp" in low_name:
                reg = Ridge(alpha=1.0).fit(Z_full[obs_idx], y_obs_sc, sample_weight=w_full[obs_idx])
                mu_pred = reg.predict(Z_full)
                resid_sd = float(np.std(y_obs_sc - mu_pred[obs_idx], ddof=1))
                rng_mi = np.random.default_rng(20261216)
                q_m, u_m = [], []
                for _ in range(10):
                    y_imp = mu_pred.copy()
                    y_imp[obs_idx] = y_obs_sc
                    n_mis = int((~obs_idx).sum())
                    if n_mis > 0:
                        y_imp[~obs_idx] = mu_pred[~obs_idx] + rng_mi.normal(0.0, resid_sd, size=n_mis)
                    qm = float(np.sum(w_full * y_imp) / np.sum(w_full))
                    inf_m = (w_full / np.mean(w_full)) * (y_imp - qm)
                    q_m.append(qm)
                    u_m.append(float(np.var(inf_m, ddof=1)) / len(y_imp))
                est_val = float(np.mean(q_m))
                se_val = math.sqrt(float(np.mean(u_m)) + (1.0 + 0.1) * float(np.var(q_m, ddof=1)))
            elif "ipw" in low_name and "aipw" not in low_name:
                if 5 <= int((~obs_idx).sum()) <= len(r_obs_full) - 5:
                    pi_hat = np.clip(LogisticRegression(C=1.0, max_iter=300).fit(Z_full, obs_idx.astype(int)).predict_proba(Z_full)[:, 1], 0.05, 0.99)
                else:
                    pi_hat = np.full(len(r_obs_full), max(float(np.mean(obs_idx)), 0.05))
                w_ipw = w_full[obs_idx] / pi_hat[obs_idx]
                est_val = float(np.sum(w_ipw * y_obs_sc) / np.sum(w_ipw))
                infl = (w_ipw / np.mean(w_ipw)) * (y_obs_sc - est_val)
                se_val = float(np.std(infl, ddof=1)) / math.sqrt(len(y_obs_sc))
            else:
                if 5 <= int((~obs_idx).sum()) <= len(r_obs_full) - 5:
                    pi_hat = np.clip(LogisticRegression(C=1.0, max_iter=300).fit(Z_full, obs_idx.astype(int)).predict_proba(Z_full)[:, 1], 0.05, 0.99)
                else:
                    pi_hat = np.full(len(r_obs_full), max(float(np.mean(obs_idx)), 0.05))
                reg = Ridge(alpha=1.0).fit(Z_full[obs_idx], y_obs_sc, sample_weight=w_full[obs_idx])
                mu_hat = reg.predict(Z_full)
                y_fill = np.where(obs_idx, y_full_raw / max(y_sd, 1e-8), 0.0)
                psi = w_full * (mu_hat + obs_idx.astype(float) * (y_fill - mu_hat) / pi_hat)
                est_val = float(np.sum(psi) / np.sum(w_full))
                infl = psi - w_full * est_val
                se_val = float(np.std(infl, ddof=1)) / math.sqrt(len(psi))
        elif idx == 0 and any(k in low_name for k in ("unadj", "naive", "cc", "iid", "arm_a")):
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
        if is_conformal_arms and f"width_{arm_name}" in conformal_cache:
            arm_estimates[safe_k]["mean_interval_width"] = conformal_cache[f"width_{arm_name}"]

    def _est_family(k: str) -> str:
        low = k.lower()
        for sfx in ("_mu", "_mean", "_gap", "_diff", "_iate", "_cate"):
            if low.endswith(sfx):
                return sfx
        return "primary"

    multi_fam = len({_est_family(k) for k in arm_order}) > 1
    pairwise_div: dict[str, dict[str, Any]] = {}
    max_div = 0.0
    max_se_ratio = 1.0
    for i in range(len(arm_order)):
        for j in range(i + 1, len(arm_order)):
            ka, kb = arm_order[i], arm_order[j]
            ra, rb = arm_estimates[ka], arm_estimates[kb]
            diff = abs(float(ra["estimate"]) - float(rb["estimate"]))
            se_rat = max(float(ra["se"]) / max(float(rb["se"]), 1e-8), float(rb["se"]) / max(float(ra["se"]), 1e-8))
            same_fam = (not multi_fam) or (_est_family(ka) == _est_family(kb))
            if same_fam:
                max_div = max(max_div, diff)
                max_se_ratio = max(max_se_ratio, se_rat)
            pairwise_div[f"{ka}_vs_{kb}"] = {
                "arm_a": ra["arm_label"],
                "arm_b": rb["arm_label"],
                "abs_diff": round(diff, 6),
                "se_ratio": round(se_rat, 4),
                "same_estimand": bool(same_fam),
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
        "analytic_n": len(df_cc),
        "n_clusters": n_clusters,
        "cluster_column": cluster_col or "none",
        "cluster_spec": cluster_spec,
        "weight_column": weight_col or "none",
        "weight_spec": weight_spec,
        "outcome_variable": outcome_col,
        "outcome_scale": (
            "heldout_unseen_cluster_coverage_90pct"
            if is_conformal_arms
            else ("sd_scaled_outcome" if has_mean_arms else "standardized_z_score")
        ),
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
    *,
    preregister: bool | None = None,
) -> tuple[Path, Path]:
    """Build 100% `\\val{}`-locked APA Table 2 (`emp_tab2_illustration.tex`) & Figure 2 (`emp_fig2_illustration.pdf`)."""
    tables_dir = candidate_dir / "tables"
    figures_dir = candidate_dir / "figures"
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    show_prereg = bool(empirical_result.get("preregister", False) if preregister is None else preregister)

    def _esc_tex_cell(s: str) -> str:
        out = s.replace("{", "").replace("}", "").replace("_", " ")
        out = out.replace("\\", "")
        out = out.replace("&", r"\&").replace("%", r"\%").replace("#", r"\#").replace("$", r"\$")
        out = out.replace("^", r"\textasciicircum{}").replace("~", r"\textasciitilde{}")
        return out

    ds_name = str(empirical_result.get("dataset_full_name") or empirical_result.get("dataset_id") or "Real Data")
    ds_esc = _esc_tex_cell(ds_name)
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
        lbl = _esc_tex_cell(_humanize_arm_label(str(rec.get("arm_label") or ak)))
        p = f"results.empirical_illustration.arms.{ak}"
        t2.append(
            f"{lbl} & \\val{{{p}.estimate}} & \\val{{{p}.se}} & "
            f"\\val{{{p}.ci_low}} & \\val{{{p}.ci_high}} & \\val{{{p}.runtime_ms}} \\\\"
        )
    out_scale = str(empirical_result.get("outcome_scale") or "")
    is_std_scale = out_scale == "standardized_z_score"
    raw_arm_ests = [float(arms_map[k]["estimate"]) for k in arm_keys if isinstance(arms_map.get(k), Mapping) and isinstance(arms_map[k].get("estimate"), (int, float))]
    is_conf_scale = ("coverage" in out_scale) or (bool(raw_arm_ests) and all(0.70 <= e <= 0.995 for e in raw_arm_ests) and all(float(arms_map[k].get("se", 1.0)) < 0.08 for k in arm_keys))
    note_prefix = (
        r"Held-out unseen-cluster empirical predictive coverage (nominal 90\%)"
        if is_conf_scale
        else ("Standardized empirical outcome contrast" if is_std_scale else "Empirical outcome contrast")
    )
    digest_prefix = (
        r"Frozen ADEMP protocol digest \texttt{" + protocol_sha256[:16] + r"}. "
        if show_prereg
        else ""
    )
    t2 += [
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        (
            r"\begin{flushleft}\scriptsize \textit{Note.} "
            + digest_prefix
            + f"{note_prefix} across competing non-Oracle estimators; scope: "
            + scope_txt
            + r". Maximum pairwise point-estimate divergence = \val{results.empirical_illustration.max_arm_divergence}."
            r"\end{flushleft}"
        ),
        r"\end{table}",
    ]
    t2_path = tables_dir / "emp_tab2_illustration.tex"
    t2_path.write_text("\n".join(t2) + "\n", encoding="utf-8")

    # Figure 2: 2-panel real-data point estimates + 95% CIs (Panel A) & SE / CI-width comparison (Panel B)
    from matplotlib.ticker import MaxNLocator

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
    full_labels = [_humanize_arm_label(str(arms_map[k].get("arm_label") or k)) for k in arm_keys]
    labels: list[str] = []
    seen_wrapped: dict[str, int] = {}
    for k, s in zip(arm_keys, full_labels):
        wrapped = textwrap.fill(s, width=28, break_long_words=False, break_on_hyphens=False)
        if wrapped in seen_wrapped:
            tail = s.split()[-1] if s.split() else k
            wrapped = f"{wrapped} ({tail})"
        seen_wrapped[wrapped] = seen_wrapped.get(wrapped, 0) + 1
        labels.append(wrapped)
    ests = [float(arms_map[k]["estimate"]) for k in arm_keys]
    ses = [float(arms_map[k]["se"]) for k in arm_keys]
    ci_los = [float(arms_map[k]["ci_low"]) for k in arm_keys]
    ci_his = [float(arms_map[k]["ci_high"]) for k in arm_keys]
    y_pos = np.arange(len(arm_keys))
    palette = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9"]
    fig_h = max(4.0, 0.72 * len(arm_keys) + 1.5)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, fig_h), constrained_layout=True)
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
    ax1.axvline(0.90 if is_conf_scale else 0.0, color="#444444", linestyle="--", linewidth=0.9)
    if is_conf_scale and ci_los and ci_his:
        x_lo = min(min(ci_los), 0.90)
        x_hi = max(max(ci_his), 0.90)
        x_pad = max(0.012, 0.25 * (x_hi - x_lo))
        ax1.set_xlim(max(0.0, x_lo - x_pad), min(1.0, x_hi + x_pad))
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(labels, fontsize=8.3)
    ax1.invert_yaxis()
    ax1.xaxis.set_major_locator(MaxNLocator(nbins=5))
    ax1.set_xlabel(
        "Held-Out Unseen-Cluster Coverage (95% CI)"
        if is_conf_scale
        else ("Standardized Point Estimate (95% CI)" if is_std_scale else "Point Estimate (95% CI)")
    )
    raw_full_ds = str(empirical_result.get("dataset_full_name") or "").replace("_", " ").split(" - ")[0].split(" (")[0].strip()
    if raw_full_ds:
        ds_disp = raw_full_ds[:42].rsplit(" ", 1)[0] if len(raw_full_ds) > 42 else raw_full_ds
    else:
        ds_disp = _humanize_arm_label(str(empirical_result.get("dataset_id") or "Real Data"))
    ax1.set_title(f"A. Real-Data Estimates ({ds_disp})", fontweight="bold")

    bars = ax2.barh(
        y_pos,
        ses,
        color=[palette[i % len(palette)] for i in range(len(arm_keys))],
        alpha=0.85,
        height=0.55,
    )
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(labels, fontsize=8.3)
    ax2.invert_yaxis()
    ax2.xaxis.set_major_locator(MaxNLocator(nbins=5))
    ax2.set_xlabel("Estimated Standard Error")
    ax2.set_title("B. Uncertainty / SE Sensitivity Across Estimators", fontweight="bold")
    se_fmt = ".4f" if (ses and max(ses) < 0.01) else ".3f"
    for bar, se_v in zip(bars, ses):
        ax2.text(
            bar.get_width() * 1.02,
            bar.get_y() + bar.get_height() / 2.0,
            f"{se_v:{se_fmt}}",
            va="center",
            fontsize=8.0,
        )
    ax2.set_xlim(0.0, max(ses) * 1.28 if ses else 1.0)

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

        sim_code_ref = ""
        sim_script_p = cdir / "generated_sim.py"
        if sim_script_p.is_file():
            sim_code_ref = sim_script_p.read_text(encoding="utf-8")[:14000]

        sys_emp = (
            "You are a quantitative methodologist writing a sandboxed Python 3.12 real-data empirical "
            "illustration script `generated_empirical.py` applying the EXACT competing non-Oracle estimators "
            "from `generated_sim.py` and the frozen ADEMP protocol to a local dataset schema (ZERO fabricated numbers).\n"
            "STRICT RULES:\n"
            "1. Use ONLY stdlib + numpy, scipy, pandas, sklearn, statsmodels, pyreadstat, and "
            "`from src.research.protocol import protocol_from_dict, verify_frozen`, `src.research.sim_primitives`, "
            "and `from src.research.reference_packages import run_cran_monte_carlo_batch` (when fitting CRAN metafor/clubSandwich/lme4/lavaan arms on real data, e.g. `out = run_cran_monte_carlo_batch([df], estimator='metafor_che_cr2', outcome_col='yi', vi_col='vi', rho_assumed=0.60, cluster_col='district', n_cores=1)` and reading `r0 = out['replications'][0]` -> `estimate=r0['estimate'], se=r0['se'], ci_low=r0['ci_lower'], ci_high=r0['ci_upper']`).\n"
            "2. Define `run_empirical(frozen_protocol_path: str, data_path: str, output_json_path: str) -> dict` "
            "and CLI `if __name__ == '__main__':` accepting `--frozen-protocol`, `--data-path`, `--output-json`.\n"
            "3. EXACT frozen_protocol.json loading boilerplate (USE VERBATIM):\n"
            "     raw = json.loads(Path(frozen_protocol_path).read_text(encoding='utf-8'))\n"
            "     proto_sha = str(raw['protocol_sha256'])\n"
            "     protocol = protocol_from_dict(raw['protocol'])\n"
            "     if not verify_frozen(protocol, proto_sha):\n"
            "         raise RuntimeError('Frozen protocol SHA-256 verification failed')\n"
            "   Load `data_path` according to its extension: `.sav`/`.zsav` via `pyreadstat.read_sav(data_path, usecols=..., row_limit=60000)`, "
            "`.dta` via `pyreadstat.read_dta(...)`, `.parquet` via `pd.read_parquet(...)`, `.csv` via `pd.read_csv(data_path, usecols=..., nrows=60000, low_memory=False)`.\n"
            "4. Apply the EXACT SAME competing statistical estimators as `generated_sim.py` (NEVER substitute unrelated "
            "generic regression proxies! If two arms are variance estimators of the same WLS/OLS point estimator such as "
            "Taylor sandwich vs Jackknife, they MUST share the identical point estimate on the real data and differ in SEs; "
            "if psychometric two-step/PV/factor, use multi-item/PV columns; if longitudinal/EMA or attrition, apply the exact "
            "longitudinal/attrition arms; if binary-treatment AIPW/IPW/iATE/cATE, the treatment indicator `A` MUST be strictly "
            "binary `{0.0, 1.0}` — e.g. on Project_STAR encode `cltype` small-class assignment `(df['cltype'].astype(str).str.lower() == 'small').astype(float)` "
            "clustered by classroom `tch`, NEVER pass a continuous column like teacher experience `exp` into a binary AIPW score, and for "
            "equal-cluster `cATE` take `np.mean(psi_cl)` without dividing `psi_cl` by cluster size `S_j`!; if the study compares "
            "heterogeneous CATE functions or treatment policies across distinct functional forms such as Linear BLP vs Sieve/Spline/RKHS/DR-Learner "
            "or policy-threshold calibration arms, do NOT set `estimate` to the grand sample mean of an unpenalized-intercept CATE fit—which "
            "collapses algebraically to the identical marginal mean across all bases—instead set `estimate` and describe `focal_contrast_variable` "
            "as a heterogeneity- or policy-sensitive contrast such as the top-versus-bottom baseline-moderator quartile CATE contrast "
            "`E[f_hat(W)|X in Q4] - E[f_hat(W)|X in Q1]`, a prespecified focal-profile/subgroup CATE, or the induced policy value, with "
            "cluster-consistent SEs). Clean negative survey sentinel missing codes (-9..-1) to NaN, "
            "and drop/median-impute all NaN or non-finite rows in `X` and `y` BEFORE calling any `sklearn` `.fit()`/`.predict()`.\n"
            f"5. Evaluate EVERY active arm in {active_arms} (use safe snake_case keys matching the arm IDs), and write JSON "
            "to `output_json_path` with exact keys: "
            "`dataset_id`, `dataset_full_name`, `raw_n` (int), `analytic_n` (int), `n_clusters` (int), `cluster_column`, "
            "`cluster_spec`, `weight_column`, `weight_spec`, `outcome_variable`, `focal_contrast_variable`, "
            "`n_covariates` (int), `causal_or_descriptive_scope` ('experimental_rct_contrast' ONLY if true RCT like Project_STAR, "
            "otherwise 'observational_descriptive_non_causal'), `ground_truth_known` (false), "
            "`excluded_simulation_only_oracle_arms` (list), `arm_order` (list of safe_arm_id strings), "
            "`arms` (dict mapping safe_arm_id -> {arm_label, estimate, se, ci_low, ci_high, ci_width, runtime_ms}), "
            "`pairwise_divergences` (list of {arm_a, arm_b, abs_estimate_diff, se_ratio_a_over_b}), "
            "`max_arm_divergence` (float), `max_se_ratio` (float), `runtime_sec` (float).\n"
            "6. Return ONLY raw valid Python source code."
        )
        contract_block = format_dataset_contract_prompt_block(dataset_id, root)
        usr_emp_base = (
            f"FROZEN PROTOCOL (SHA-256={protocol_sha256}):\n{json.dumps(protocol.to_dict(), indent=2)}\n\n"
            f"SCHEMA-ONLY DATASET PROFILE (ZERO RAW ROWS):\n{json.dumps(profile.to_prompt_dict(), indent=2)}\n"
        )
        if contract_block:
            usr_emp_base += f"\n{contract_block}\n"
        if sim_code_ref:
            usr_emp_base += f"\nVERIFIED SIMULATION ESTIMATORS (`generated_sim.py` — match estimator math directly!):\n{sim_code_ref}\n"

        emp_last_err = ""
        for emp_attempt in range(1, 3):
            try:
                reuse_emp = False
                if emp_attempt == 1 and emp_script.is_file() and not emp_last_err:
                    existing_emp = emp_script.read_text(encoding="utf-8")
                    pre_emp_errs = validate_generated_empirical_ast(existing_emp)
                    pre_emp_errs.extend(validate_empirical_code_against_dataset_contract(existing_emp, dataset_id, root))
                    if not pre_emp_errs:
                        code_txt = existing_emp
                        reuse_emp = True
                if not reuse_emp:
                    usr_emp = (
                        usr_emp_base
                        if emp_attempt == 1
                        else f"{usr_emp_base}\n\nPREVIOUS ATTEMPT FAILED:\n{emp_last_err}\nFix completely and return ONLY valid Python."
                    )
                    res = router.call("empirical_codegen", sys_emp, usr_emp)
                    txt = res.text.strip()
                    if "```" in txt:
                        fenced = re.findall(r"```(?:[A-Za-z0-9_+-]+)?\s*\n(.*?)```", txt, flags=re.DOTALL)
                        if fenced:
                            txt = max(fenced, key=len)
                        else:
                            txt = re.sub(r"^.*?```(?:[A-Za-z0-9_+-]+)?\s*\n", "", txt, count=1, flags=re.DOTALL)
                            txt = re.sub(r"\s*```.*$", "", txt, flags=re.DOTALL)
                    code_txt = txt.strip() + "\n"
                    ast_errs = validate_generated_empirical_ast(code_txt)
                    ast_errs.extend(validate_empirical_code_against_dataset_contract(code_txt, dataset_id, root))
                    if ast_errs:
                        emp_last_err = "AST validation failed:\n- " + "\n- ".join(ast_errs)
                        print(f"[empirical_codegen] attempt {emp_attempt}: {emp_last_err}", flush=True)
                        continue
                if frozen_path.is_file():
                    from qmars.kernel.sandbox_runner import UnifiedSandboxRunner

                    if not reuse_emp:
                        emp_script.write_text(code_txt, encoding="utf-8")
                    sb_cfg = router.config.get("sandbox") if (router and isinstance(router.config, Mapping)) else None
                    sb_runner = UnifiedSandboxRunner(root, sandbox_config=sb_cfg)
                    proc = sb_runner.run_python_script(
                        emp_script,
                        [
                            "--frozen-protocol",
                            str(frozen_path),
                            "--data-path",
                            profile.data_path,
                            "--output-json",
                            str(out_emp_json),
                        ],
                        work_dir=cdir,
                        timeout_s=timeout_s,
                        read_only_data_path=profile.data_path,
                    )
                    if proc.returncode == 0 and out_emp_json.is_file():
                        loaded = json.loads(out_emp_json.read_text(encoding="utf-8"))
                        if isinstance(loaded, dict):
                            loaded["execution_backend"] = proc.backend
                            loaded["generated_empirical_sha256"] = proc.script_sha256
                        if (
                            isinstance(loaded, dict)
                            and isinstance(loaded.get("arms"), dict)
                            and len(loaded["arms"]) >= 2
                            and loaded.get("analytic_n")
                        ):
                            all_finite = all(
                                np.isfinite(float(v.get("estimate", np.nan)))
                                and np.isfinite(float(v.get("se", np.nan)))
                                and float(v.get("se", 0.0)) > 0.0
                                for v in loaded["arms"].values()
                            )
                            se_vals = [float(v["se"]) for v in loaded["arms"].values() if float(v.get("se", 0.0)) > 0.0]
                            emp_se_ratio = (max(se_vals) / min(se_vals)) if len(se_vals) >= 2 else 1.0
                            if all_finite and emp_se_ratio <= 4.8:
                                emp_result = loaded
                                print(
                                    f"[empirical_codegen] attempt {emp_attempt}: PASSED "
                                    f"(dataset={dataset_id}, analytic_n={loaded['analytic_n']}, arms={len(loaded['arms'])})!",
                                    flush=True,
                                )
                                break
                            if not all_finite:
                                emp_last_err = f"Non-finite or non-positive SE in arms output: {loaded['arms']}"
                            else:
                                emp_last_err = (
                                    f"SE mismatch ratio across arms is {emp_se_ratio:.2f}x (> 4.8x): {[round(x, 5) for x in se_vals]}. "
                                    "Compute cluster-consistent standard errors on the same scale across all arms (e.g., cluster-level "
                                    "jackknife / cluster-robust influence SE for every arm)."
                                )
                        else:
                            emp_last_err = f"Missing required keys (`arms`, `analytic_n`) in output JSON: {list(loaded) if isinstance(loaded, dict) else type(loaded)}"
                    else:
                        emp_last_err = f"Exit={proc.returncode}\nSTDERR:\n{proc.stderr[-1200:]}"
                    print(f"[empirical_codegen] attempt {emp_attempt} failed: {emp_last_err[:300]}", flush=True)
            except Exception as exc:  # noqa: BLE001
                emp_last_err = f"Exception: {exc}"
                print(f"[empirical_codegen] attempt {emp_attempt} exception: {emp_last_err[:300]}", flush=True)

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

    cfg_contract = load_dataset_contract_rules(dataset_id, root)
    if cfg_contract.get("full_name") and (
        not emp_result.get("dataset_full_name") or "_" in str(emp_result.get("dataset_full_name"))
    ):
        emp_result["dataset_full_name"] = str(cfg_contract["full_name"])
    prereg_flag = bool(protocol.extra.get("preregister", False))
    emp_result["preregister"] = prereg_flag
    t2_path, f2_path = build_empirical_displays(emp_result, protocol_sha256, cdir, preregister=prereg_flag)
    return emp_result, t2_path, f2_path
