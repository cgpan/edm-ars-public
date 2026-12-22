"""QMARS Version 12 (`v12.0.0`) Milestone M0: User-Coded Meta-Analysis Table Onboarding
(`python -m qmars onboard --meta-table <csv|xlsx> --out-dir <stage_dir>`).

Validates and normalizes researcher-coded primary-study effect-size, correlation-matrix,
or multi-arm network meta-analysis spreadsheets into a SHA-256-locked Tier-2 synthesis
bundle (`meta_coded_table.csv`, `registry.yaml`, `meta_onboard_report.json`) with zero LLM cost.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
import xml.etree.ElementTree as ET
import zipfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from qmars.kernel.contracts import sha256_file, utc_now_iso

REPO_ROOT = Path(__file__).resolve().parents[1]

SUPPORTED_SYNTHESIS_MODES: tuple[str, ...] = ("pairwise_che", "masem", "nma")
SUPPORTED_EFFECT_FAMILIES: tuple[str, ...] = (
    "precomputed",
    "smd",
    "cor",
    "binary",
    "hr",
    "masem_pairs",
    "nma_arms",
    "nma_contrasts",
)

_FORBIDDEN_OUT_PREFIXES: tuple[str, ...] = (
    "data_registry",
    "data/raw",
    "runs/fixtures",
)


class MetaOnboardError(ValueError):
    """Raised when a user-coded meta-analysis table fails schema or polarity validation."""


def _read_xlsx_stdlib(path: Path) -> pd.DataFrame:
    """Fallback stdlib `.xlsx` first-sheet reader when `openpyxl` is absent."""
    ns = {"a": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    with zipfile.ZipFile(path, "r") as zf:
        shared: list[str] = []
        if "xl/sharedStrings.xml" in zf.namelist():
            root_s = ET.fromstring(zf.read("xl/sharedStrings.xml"))
            for si in root_s.findall("a:si", ns):
                texts = [t.text or "" for t in si.findall(".//a:t", ns)]
                shared.append("".join(texts))

        sheet_names = sorted(
            n for n in zf.namelist() if n.startswith("xl/worksheets/sheet") and n.endswith(".xml")
        )
        if not sheet_names:
            raise MetaOnboardError(f"No worksheet XML found in {path}")
        root_w = ET.fromstring(zf.read(sheet_names[0]))

        def _col_idx(cell_ref: str) -> int:
            letters = "".join(ch for ch in cell_ref if ch.isalpha()).upper()
            idx = 0
            for ch in letters:
                idx = idx * 26 + (ord(ch) - ord("A") + 1)
            return max(idx - 1, 0)

        rows_raw: list[dict[int, Any]] = []
        max_col = 0
        for row_el in root_w.findall(".//a:sheetData/a:row", ns):
            r_dict: dict[int, Any] = {}
            for c_el in row_el.findall("a:c", ns):
                ref = c_el.attrib.get("r", "A1")
                c_i = _col_idx(ref)
                max_col = max(max_col, c_i)
                c_type = c_el.attrib.get("t", "")
                v_el = c_el.find("a:v", ns)
                is_el = c_el.find("a:is/a:t", ns)
                val: Any = None
                if c_type == "s" and v_el is not None and v_el.text is not None:
                    s_idx = int(v_el.text)
                    val = shared[s_idx] if 0 <= s_idx < len(shared) else ""
                elif c_type == "inlineStr" and is_el is not None:
                    val = is_el.text or ""
                elif v_el is not None and v_el.text is not None:
                    raw_txt = v_el.text
                    try:
                        f_v = float(raw_txt)
                        val = int(f_v) if f_v.is_integer() and "." not in raw_txt else f_v
                    except ValueError:
                        val = raw_txt
                r_dict[c_i] = val
            if r_dict:
                rows_raw.append(r_dict)

        if not rows_raw:
            raise MetaOnboardError(f"Worksheet in {path} is empty.")
        headers = [str(rows_raw[0].get(c, f"col_{c}") or f"col_{c}").strip() for c in range(max_col + 1)]
        records = [
            {headers[c]: row.get(c) for c in range(max_col + 1)}
            for row in rows_raw[1:]
        ]
        return pd.DataFrame(records)


def load_tabular_meta_file(path: str | Path) -> pd.DataFrame:
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Meta-analysis table not found: {p}")
    suf = p.suffix.lower()
    if suf in {".csv", ".txt"}:
        return pd.read_csv(p)
    if suf == ".tsv":
        return pd.read_csv(p, sep="\t")
    if suf in {".xlsx", ".xlsm"}:
        try:
            return pd.read_excel(p)
        except ImportError:
            return _read_xlsx_stdlib(p)
    raise MetaOnboardError(f"Unsupported meta-table file extension {suf!r} (expected .csv, .tsv, or .xlsx).")


def _coerce_polarity_bool(val: Any) -> bool:
    if isinstance(val, bool):
        return val
    if val is None or (isinstance(val, float) and math.isnan(val)):
        raise MetaOnboardError("Missing value in polarity column; every row must specify outcome polarity.")
    s = str(val).strip().lower()
    if s in {"1", "1.0", "true", "yes", "y", "beneficial", "positive", "higher_better", "pro"}:
        return True
    if s in {"0", "0.0", "false", "no", "n", "adverse", "negative", "lower_better", "harm"}:
        return False
    raise MetaOnboardError(
        f"Unrecognized polarity token {val!r}; expected True/False, 1/0, or beneficial/adverse."
    )


def _detect_effect_family(cols: set[str], synthesis_mode: str) -> str:
    if synthesis_mode == "masem":
        if {"var1", "var2", "ri", "ni"} <= cols:
            return "masem_pairs"
        raise MetaOnboardError("MASEM table requires columns {'study_id', 'var1', 'var2', 'ri', 'ni'}.")
    if synthesis_mode == "nma":
        if {"treat1", "treat2", "te", "sete"} <= cols or {"treat1", "treat2", "TE", "seTE"} <= cols:
            return "nma_contrasts"
        if {"treat", "event", "n"} <= cols or {"treat", "mean", "sd", "n"} <= cols:
            return "nma_arms"
        raise MetaOnboardError(
            "NMA table requires either arm-level {'study_id','treat','event','n'} / {'study_id','treat','mean','sd','n'} "
            "or contrast-level {'study_id','treat1','treat2','TE','seTE'}."
        )
    if {"m1i", "sd1i", "n1i", "m2i", "sd2i", "n2i"} <= cols:
        return "smd"
    if {"ai", "bi", "ci", "di"} <= cols or {"tpos", "tneg", "cpos", "cneg"} <= cols:
        return "binary"
    if {"ri", "ni"} <= cols:
        return "cor"
    if {"hr", "ci_lower", "ci_upper"} <= cols:
        return "hr"
    if {"yi", "vi"} <= cols or {"yi", "sei"} <= cols:
        return "precomputed"
    raise MetaOnboardError(
        f"Cannot infer effect-size family from columns {sorted(cols)}. Provide raw stats "
        "((m1i,sd1i,n1i,m2i,sd2i,n2i), (ai,bi,ci,di), (ri,ni), (hr,ci_lower,ci_upper)) or (yi,vi)/(yi,sei)."
    )


def _check_safe_out_dir(out_dir: Path, input_path: Path) -> None:
    resolved_out = out_dir.resolve()
    if resolved_out == input_path.resolve().parent:
        raise MetaOnboardError("Output directory must be distinct from the input table directory.")
    try:
        rel = resolved_out.relative_to(REPO_ROOT.resolve()).as_posix()
    except ValueError:
        return
    for prefix in _FORBIDDEN_OUT_PREFIXES:
        if rel == prefix or rel.startswith(prefix + "/"):
            raise MetaOnboardError(f"Output directory {rel!r} is inside protected path {prefix!r}.")


def onboard_meta_table(
    table_path: str | Path,
    *,
    out_dir: str | Path,
    dataset_id: str | None = None,
    synthesis_mode: str = "pairwise_che",
    effect_family: str | None = None,
    polarity_col: str | None = None,
    higher_is_beneficial: bool | None = True,
    domain: str = "general_methodology",
    study_col: str = "study_id",
    es_col: str = "es_id",
) -> dict[str, Any]:
    """Validate and onboard a researcher-coded meta-analysis table into `out_dir` (`$0.00`)."""
    in_p = Path(table_path)
    out_p = Path(out_dir)
    _check_safe_out_dir(out_p, in_p)

    mode = str(synthesis_mode).strip().lower()
    if mode not in SUPPORTED_SYNTHESIS_MODES:
        raise MetaOnboardError(f"Unsupported synthesis_mode={mode!r}; expected {SUPPORTED_SYNTHESIS_MODES}.")

    raw_df = load_tabular_meta_file(in_p)
    if raw_df.empty:
        raise MetaOnboardError(f"Input meta-table {in_p} has 0 rows.")

    df = raw_df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    col_map_lower = {c.lower(): c for c in df.columns}

    # Normalize study_id and es_id
    actual_study_col = None
    for cand in (study_col, "study_id", "study", "studlab", "district", "author_year", "trial"):
        if cand.lower() in col_map_lower:
            actual_study_col = col_map_lower[cand.lower()]
            break
    if actual_study_col is None:
        raise MetaOnboardError(f"Missing required study identifier column (looked for {study_col!r} / 'study_id').")
    if actual_study_col != "study_id":
        df["study_id"] = df[actual_study_col].astype(str).str.strip()
    else:
        df["study_id"] = df["study_id"].astype(str).str.strip()

    if (df["study_id"] == "").any() or df["study_id"].isna().any():
        raise MetaOnboardError("Every row must carry a non-empty study_id.")

    if es_col.lower() in col_map_lower:
        src_es = col_map_lower[es_col.lower()]
        df["es_id"] = df[src_es].astype(str).str.strip()
    else:
        df["es_id"] = [f"es_{i + 1:04d}" for i in range(len(df))]

    # Standardize common aliases cleanly
    if {"tpos", "tneg", "cpos", "cneg"} <= set(col_map_lower) and "ai" not in col_map_lower:
        df["ai"] = pd.to_numeric(df[col_map_lower["tpos"]], errors="raise")
        df["bi"] = pd.to_numeric(df[col_map_lower["tneg"]], errors="raise")
        df["ci"] = pd.to_numeric(df[col_map_lower["cpos"]], errors="raise")
        df["di"] = pd.to_numeric(df[col_map_lower["cneg"]], errors="raise")
    if "yi" in col_map_lower and "sei" in col_map_lower and "vi" not in col_map_lower:
        sei = pd.to_numeric(df[col_map_lower["sei"]], errors="raise")
        if (sei <= 0).any():
            raise MetaOnboardError("All standard errors (sei) must be strictly positive.")
        df["vi"] = sei * sei

    cols_now = set(df.columns)
    fam = effect_family.strip().lower() if effect_family else _detect_effect_family(cols_now, mode)
    if fam not in SUPPORTED_EFFECT_FAMILIES:
        raise MetaOnboardError(f"Unsupported effect_family={fam!r}.")

    # Family-specific numerical sanity checks
    if fam == "precomputed":
        df["yi"] = pd.to_numeric(df["yi"], errors="raise")
        df["vi"] = pd.to_numeric(df["vi"], errors="raise")
        if (df["vi"] <= 0).any() or df["vi"].isna().any() or df["yi"].isna().any():
            raise MetaOnboardError("Precomputed effect table contains NaN or non-positive sampling variances (vi <= 0).")
    elif fam == "smd":
        for req in ("m1i", "sd1i", "n1i", "m2i", "sd2i", "n2i"):
            df[req] = pd.to_numeric(df[req], errors="raise")
        if (df["sd1i"] <= 0).any() or (df["sd2i"] <= 0).any() or (df["n1i"] < 2).any() or (df["n2i"] < 2).any():
            raise MetaOnboardError("SMD raw statistics require sd1i > 0, sd2i > 0, n1i >= 2, and n2i >= 2.")
    elif fam in {"cor", "masem_pairs"}:
        df["ri"] = pd.to_numeric(df["ri"], errors="raise")
        df["ni"] = pd.to_numeric(df["ni"], errors="raise")
        if (df["ri"].abs() >= 1.0).any() or (df["ni"] < 4).any():
            raise MetaOnboardError("Correlation synthesis requires |ri| < 1.0 and ni >= 4 across all rows.")
    elif fam == "binary":
        for req in ("ai", "bi", "ci", "di"):
            df[req] = pd.to_numeric(df[req], errors="raise")
        if (df[["ai", "bi", "ci", "di"]] < 0).any().any():
            raise MetaOnboardError("Binary 2x2 cell counts (ai, bi, ci, di) must be non-negative.")
        if ((df["ai"] + df["ci"] == 0) | (df["bi"] + df["di"] == 0)).any():
            raise MetaOnboardError("Double-zero outcome/non-outcome trials cannot yield finite log-odds/log-risk contrasts.")
    elif fam == "hr":
        for req in ("hr", "ci_lower", "ci_upper"):
            df[req] = pd.to_numeric(df[req], errors="raise")
        if (df["hr"] <= 0).any() or (df["ci_lower"] <= 0).any() or (df["ci_upper"] <= df["ci_lower"]).any():
            raise MetaOnboardError("Hazard-ratio rows require 0 < ci_lower < ci_upper and hr > 0.")

    # Outcome Polarity Guard
    if mode == "pairwise_che":
        if polarity_col and polarity_col in df.columns:
            df["higher_is_beneficial"] = [_coerce_polarity_bool(v) for v in df[polarity_col]]
        elif "higher_is_beneficial" in df.columns:
            df["higher_is_beneficial"] = [_coerce_polarity_bool(v) for v in df["higher_is_beneficial"]]
        elif higher_is_beneficial is not None:
            df["higher_is_beneficial"] = bool(higher_is_beneficial)
        else:
            raise MetaOnboardError(
                "Pairwise/multilevel meta-analysis requires explicit outcome polarity (`--polarity-col` or `--higher-is-beneficial`)."
            )

    slug = re.sub(r"[^a-z0-9_]+", "_", (dataset_id or f"gen_meta_{in_p.stem}").strip().lower()).strip("_")
    if not slug.startswith("gen_meta_"):
        slug = f"gen_meta_{slug}"

    k_studies = int(df["study_id"].nunique())
    m_rows = int(len(df))
    if k_studies < 3:
        raise MetaOnboardError(f"Meta-analysis requires at least K >= 3 primary studies (found K = {k_studies}).")

    out_p.mkdir(parents=True, exist_ok=True)
    norm_csv = out_p / "meta_coded_table.csv"
    df.to_csv(norm_csv, index=False)

    reserved = {
        "study_id", "es_id", "yi", "vi", "sei", "m1i", "sd1i", "n1i", "m2i", "sd2i", "n2i",
        "ai", "bi", "ci", "di", "tpos", "tneg", "cpos", "cneg", "ri", "ni", "var1", "var2",
        "treat", "treat1", "treat2", "event", "n", "mean", "sd", "TE", "seTE", "te", "sete",
        "hr", "ci_lower", "ci_upper", "higher_is_beneficial",
    }
    moderator_cols = [c for c in df.columns if c not in reserved]

    registry_card = {
        "name": slug,
        "full_name": f"Onboarded Quantitative Research Synthesis Corpus ({in_p.name})",
        "source": f"User-onboarded synthesis table ({in_p.name})",
        "access": "local_onboarded",
        "access_tier": "tier2_onboarded",
        "tier": 2,
        "task_family": "meta_analysis",
        "synthesis_mode": mode,
        "effect_family": fam,
        "allowed_domains": sorted({domain, "general_methodology", "behavioral_statistics"}),
        "data_structure": f"{mode} synthesis corpus of M={m_rows} rows nested within K={k_studies} primary studies",
        "levels": {"effect_row": m_rows, "study": k_studies},
        "local_table_path": str(norm_csv.resolve()),
        "input_sha256": sha256_file(in_p),
        "normalized_csv_sha256": sha256_file(norm_csv),
        "variables": {
            "identifiers": ["study_id", "es_id"],
            "moderators": [
                {
                    "name": mc,
                    "type": "continuous" if pd.api.types.is_numeric_dtype(df[mc]) else "categorical",
                    "pct_missing": round(float(df[mc].isna().mean() * 100.0), 2),
                }
                for mc in moderator_cols
            ],
        },
    }
    reg_yaml_p = out_p / "registry.yaml"
    reg_yaml_p.write_text(
        yaml.safe_dump(registry_card, sort_keys=False, allow_unicode=False),
        encoding="utf-8",
    )

    report = {
        "schema_version": "v12-meta-onboard-report/1",
        "created_at": utc_now_iso(),
        "dataset_id": slug,
        "synthesis_mode": mode,
        "effect_family": fam,
        "k_studies": k_studies,
        "m_rows": m_rows,
        "dependent_effects": bool(m_rows > k_studies and mode == "pairwise_che"),
        "moderator_columns": moderator_cols,
        "input_file": str(in_p.resolve()),
        "input_sha256": sha256_file(in_p),
        "normalized_csv": str(norm_csv.resolve()),
        "normalized_csv_sha256": sha256_file(norm_csv),
        "registry_yaml": str(reg_yaml_p.resolve()),
    }
    rep_p = out_p / "meta_onboard_report.json"
    rep_p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m qmars onboard --meta-table",
        description="Onboard a user-coded meta-analysis CSV/TSV/XLSX table into a SHA-256-locked synthesis bundle.",
    )
    p.add_argument("--meta-table", required=True, help="Path to user-coded .csv, .tsv, or .xlsx synthesis sheet")
    p.add_argument("--out-dir", required=True, help="Target stage directory outside data_registry/")
    p.add_argument("--dataset-id", default=None, help="Generated dataset slug (auto-prefixed with gen_meta_)")
    p.add_argument("--synthesis-mode", default="pairwise_che", choices=list(SUPPORTED_SYNTHESIS_MODES))
    p.add_argument("--effect-family", default=None, choices=list(SUPPORTED_EFFECT_FAMILIES))
    p.add_argument("--polarity-col", default=None, help="Column indicating whether higher raw scores are beneficial")
    p.add_argument(
        "--higher-is-beneficial",
        default="true",
        choices=["true", "false", "none"],
        help="Default outcome polarity when no per-row polarity column is supplied (default: true)",
    )
    p.add_argument("--domain", default="general_methodology")
    p.add_argument("--study-col", default="study_id")
    p.add_argument("--es-col", default="es_id")
    p.add_argument("--json", action="store_true")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(sys.argv[1:] if argv is None else argv))
    hib: bool | None
    if args.higher_is_beneficial == "none":
        hib = None
    else:
        hib = args.higher_is_beneficial == "true"
    rep = onboard_meta_table(
        args.meta_table,
        out_dir=args.out_dir,
        dataset_id=args.dataset_id,
        synthesis_mode=args.synthesis_mode,
        effect_family=args.effect_family,
        polarity_col=args.polarity_col,
        higher_is_beneficial=hib,
        domain=args.domain,
        study_col=args.study_col,
        es_col=args.es_col,
    )
    if args.json:
        print(json.dumps(rep, indent=2))
    else:
        print(
            f"[QMARS Meta-Onboard] OK | dataset_id={rep['dataset_id']} | mode={rep['synthesis_mode']} "
            f"| family={rep['effect_family']} | K={rep['k_studies']} | M={rep['m_rows']} | csv={rep['normalized_csv']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
