#!/usr/bin/env python
"""Re-audit Phase 1b manuscripts with the Phase 1c integrity checks (§2.1.9).

For every run that has a paper.pdf, report:

* raw key strings in the PDF text (and how many distinct);
* "??" placeholders;
* LaTeX errors and undefined references/citations in paper.log;
* bounded statistics printed with a leading zero (AUC, ECE, Brier,
  accuracy, balanced accuracy, recall, precision, ICC, proportions);
* whether numbers.tex exists and how many keys it defines.

The point is not a new gate -- it is the evidence table the owner asked for:
how many Phase 1b papers had each defect. Output is JSON plus a Markdown
summary under runs/.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.pdf_integrity import check_pdf  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "output"

#: A bounded statistic's name followed, within a short window, by 0.xx.
_BOUNDED_NAME = (
    r"(?:AUC|AUROC|ECE|Brier(?:\s+score)?|accuracy|balanced\s+accuracy|"
    r"recall|precision|sensitivity|specificity|ICC|intraclass\s+correlation|"
    r"proportion|R\^2|R2|F1|kappa)"
)
_LEADING_ZERO = re.compile(
    _BOUNDED_NAME + r"[^.\n]{0,60}?(?<![0-9])0\.\d+",
    re.IGNORECASE,
)
_ANY_LEADING = re.compile(r"(?<![0-9])0\.\d+")


def _logs_errors(log_path: Path) -> dict[str, int]:
    try:
        text = log_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return {"latex_errors": 0, "undefined_references": 0, "undefined_citations": 0}
    return {
        "latex_errors": sum(1 for line in text.splitlines() if line.startswith("!")),
        "undefined_references": len(
            re.findall(r"Reference\s+[\x60'\"][^\x60'\"]+[\x60'\"]\s+on\s+page\s+\d+\s+undefined", text, re.I)
        ),
        "undefined_citations": len(
            re.findall(r"Citation\s+[\x60'\"][^\x60'\"]+[\x60'\"]\s+on\s+page\s+\d+\s+undefined", text, re.I)
        ),
    }


def audit_run(run_dir: Path) -> dict:
    pdf = run_dir / "paper.pdf"
    log = run_dir / "paper.log"
    text = ""
    pages = 0
    try:
        from src.pdf_integrity import extract_pdf_text

        text, pages = extract_pdf_text(pdf)
    except Exception as exc:  # noqa: BLE001
        return {"run": run_dir.name, "error": f"{type(exc).__name__}: {exc}"}
    result = check_pdf(pdf, log_path=log)
    leading = _LEADING_ZERO.findall(text)
    numbers = run_dir / "numbers.tex"
    n_keys = 0
    if numbers.exists():
        n_keys = len(re.findall(r"\\csname num@", numbers.read_text(errors="replace")))
    return {
        "run": run_dir.name,
        "pdf_pages": pages,
        "raw_keys": len(result.raw_keys),
        "raw_key_occurrences": result.raw_key_occurrences,
        "placeholder_refs": result.placeholder_refs,
        "unknown_number_key": len(result.unknown_number_key),
        "leading_zero_bounded": len(leading),
        "leading_zero_examples": leading[:5],
        "all_leading_zero_values": len(_ANY_LEADING.findall(text)),
        "numbers_tex_keys": n_keys,
        **_logs_errors(log),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default=str(ROOT / "runs" / "phase1c_reaudit.json"))
    parser.add_argument("--markdown", default=str(ROOT / "runs" / "phase1c_reaudit.md"))
    parser.add_argument("--include", default="")
    args = parser.parse_args()

    rows = []
    for run_dir in sorted(OUTPUT.iterdir()):
        if not run_dir.is_dir():
            continue
        if args.include and not run_dir.name.startswith(tuple(args.include.split(","))):
            continue
        if not (run_dir / "paper.pdf").exists():
            continue
        rows.append(audit_run(run_dir))

    summary = {
        "generated": datetime.utcnow().isoformat(),
        "n_papers": len(rows),
        "papers_with_raw_keys": sum(1 for r in rows if r.get("raw_keys")),
        "papers_with_placeholder_refs": sum(
            1 for r in rows if r.get("placeholder_refs")
        ),
        "papers_with_leading_zero_bounded": sum(
            1 for r in rows if r.get("leading_zero_bounded")
        ),
        "papers_with_latex_errors": sum(1 for r in rows if r.get("latex_errors")),
        "papers_with_undefined_references": sum(
            1 for r in rows if r.get("undefined_references")
        ),
        "papers_without_numbers_tex": sum(
            1 for r in rows if not r.get("numbers_tex_keys")
        ),
        "rows": rows,
    }
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(summary, indent=2))
    lines = [
        "# Phase 1c re-audit of Phase 1b manuscripts (§2.1.9)",
        "",
        f"Generated {summary['generated']}. n = {summary['n_papers']} PDFs.",
        "",
        "| defect | papers |",
        "|---|---|",
        f"| raw key strings in the PDF | {summary['papers_with_raw_keys']} |",
        f"| '??' placeholders | {summary['papers_with_placeholder_refs']} |",
        f"| bounded statistic with leading zero | {summary['papers_with_leading_zero_bounded']} |",
        f"| LaTeX errors in the log | {summary['papers_with_latex_errors']} |",
        f"| undefined references | {summary['papers_with_undefined_references']} |",
        f"| no numbers.tex | {summary['papers_without_numbers_tex']} |",
        "",
        "| run | pages | raw keys | ?? | leading-zero bounded | LaTeX errors | undefined refs |",
        "|---|---|---|---|---|---|---|",
    ]
    for row in rows:
        lines.append(
            f"| {row['run']} | {row.get('pdf_pages')} | {row.get('raw_keys')} "
            f"| {row.get('placeholder_refs')} | {row.get('leading_zero_bounded')} "
            f"| {row.get('latex_errors')} | {row.get('undefined_references')} |"
        )
    Path(args.markdown).write_text("\n".join(lines) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if k != "rows"}, indent=2))
    print(f"wrote {args.output} and {args.markdown}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
