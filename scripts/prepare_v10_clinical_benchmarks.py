"""Deterministic local export of V10 public clinical & biomedical benchmark datasets (Decision D1).

Exports authentic, peer-reviewed clinical trial and CDC NHANES complex-survey
datasets from canonical R packages (`survival::pbc`, `survival::colon`,
`survey::nhanes`) into `data/raw/<dataset_id>/<dataset_id>.csv` with
accompanying `manifest.json` metadata so biostatistics venues
(*Statistics in Medicine*, *Biometrical Journal*, *AJE Epidemiology*) run on
genuine biomedical endpoints ($0 network / API spend).
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.r_bridge import find_rscript

RAW_ROOT = REPO_ROOT / "data" / "raw"


def export_clinical_benchmarks(raw_root: Path = RAW_ROOT, rscript_path: str | None = None) -> dict[str, dict[str, object]]:
    rscript = find_rscript(rscript_path)
    targets = {
        "nhanes_clinical_survey": (
            "library(survey); data(nhanes); "
            "nhanes$cluster_id <- paste0(nhanes$SDMVSTRA, '_', nhanes$SDMVPSU); "
            "write.csv(nhanes, file=OUT_CSV, row.names=FALSE)"
        ),
        "pbc_clinical_trial": (
            "library(survival); data(pbc); "
            "pbc$event_death <- as.integer(pbc$status == 2); "
            "pbc$log_bili <- log(pmax(pbc$bili, 0.05)); "
            "write.csv(pbc, file=OUT_CSV, row.names=FALSE)"
        ),
        "colon_clinical_trial": (
            "library(survival); data(colon); "
            "colon_os <- subset(colon, etype == 2); "
            "write.csv(colon_os, file=OUT_CSV, row.names=FALSE)"
        ),
    }

    summary: dict[str, dict[str, object]] = {}
    for ds_id, r_expr_tpl in targets.items():
        ds_dir = raw_root / ds_id
        ds_dir.mkdir(parents=True, exist_ok=True)
        out_csv = ds_dir / f"{ds_id}.csv"
        escaped_out = str(out_csv).replace("\\", "/")
        r_expr = f"OUT_CSV <- '{escaped_out}'; {r_expr_tpl}"
        proc = subprocess.run(
            [rscript, "--vanilla", "-e", r_expr],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        if proc.returncode != 0 or not out_csv.is_file():
            raise RuntimeError(f"Failed to export {ds_id}: {proc.stderr or proc.stdout}")
        raw_bytes = out_csv.read_bytes()
        n_rows = max(0, len(raw_bytes.splitlines()) - 1)
        sha = hashlib.sha256(raw_bytes).hexdigest()
        meta = {
            "dataset_id": ds_id,
            "csv_file": out_csv.name,
            "n_rows": n_rows,
            "sha256": sha,
            "access_tier": "public_use",
        }
        (ds_dir / "manifest.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        summary[ds_id] = meta
    return summary


def main() -> int:
    res = export_clinical_benchmarks()
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
