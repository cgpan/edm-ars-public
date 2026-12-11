#!/usr/bin/env python
"""Onboard a new dataset into a Tier-2 registry draft.

Brief section 7: a new dataset is ingested (codebook, user manual, data) and the
draft registry gives every field a provenance and a confidence, and is validated
against the actual data. The draft is Tier 2 by construction and cannot promote
itself; a human reviews it into Tier 1.

Docstring is deliberately short here -- the behaviour lives in src/onboarding.py
and is tested there.

Usage:
    python scripts/onboard_new_dataset.py CHEM97_1997 \
        --codebook documentation/Chem97_variables.json \
        --data data/Chem97.csv --name chem97_1997 [--write]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.onboarding import build_draft  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset_dir", help="Folder under data/raw")
    parser.add_argument("--codebook", required=True, help="Path inside that folder")
    parser.add_argument("--data", required=True, help="CSV path inside that folder")
    parser.add_argument("--name", required=True, help="Registry name to draft")
    parser.add_argument("--out", default="data_registry/datasets/_drafts")
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args(argv)

    folder = ROOT / "data" / "raw" / args.dataset_dir
    codebook = folder / args.codebook
    data_path = folder / args.data
    for path in (codebook, data_path):
        if not path.exists():
            print(f"missing: {path}", file=sys.stderr)
            return 1

    frame = pd.read_csv(data_path, nrows=5000, low_memory=False)
    draft = build_draft(
        codebook.read_text(encoding="utf-8"), frame, dataset_name=args.name
    )
    draft["provenance"]["document"] = str(codebook.relative_to(folder))
    draft["provenance"]["data_file"] = str(data_path.relative_to(folder))

    validation = draft["validation"]
    print(f"{args.name}: {validation['n_fields']} fields")
    print(f"  ready for review: {validation['ready_for_review']}")
    if validation["absent_from_data"]:
        print(f"  absent from data: {', '.join(validation['absent_from_data'][:5])}")
    if validation["contradicted"]:
        print(f"  contradicted: {', '.join(validation['contradicted'][:5])}")

    if args.write:
        out = ROOT / args.out / f"{args.name}_tier2_draft.yaml"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(yaml.safe_dump(draft, sort_keys=False), encoding="utf-8")
        print(f"wrote {out.relative_to(ROOT)}")
    return 0 if not validation["contradicted"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
