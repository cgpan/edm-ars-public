#!/usr/bin/env python
"""Optional advisory figure review (PHASE1E_INSTRUCTIONS §3.8).

Send each figure/table page of a released paper to Claude Sonnet at 150 dpi
with a fixed rubric, record the scores, and stop at a hard US$3 cap. This is
**advisory only**: it is not a gate, nothing may be tuned against it, and it is
not run unless the Lead asks (the Phase 1e Claude budget is small).

Rubric (fixed, one score 1-5 each plus a one-sentence reason):
  1. legibility at print size (8-10 pt at final size, lines not hairlines);
  2. labels (axis labels state quantity and unit; readable variable/level labels);
  3. encoding (marks/lines/colors readable, <= 5 legend entries, grayscale-safe);
  4. caption-figure agreement (does the caption describe what is plotted?);
  5. shows the key result (is this display the result the paper claims?).

Safety:
* dry-run by default: it lists the pages, the rubric and the estimated cost and
  exits without a Claude call. Pass --run to actually spend.
* hard cap --cap-usd (default 3.00): the run stops before the next page when
  the accumulated estimated cost would exceed it.
* the API key is read from ANTHROPIC_API_KEY (or .env, loaded without echo);
  it is never printed or written to the report.

Usage::

    .venv/bin/python scripts/advisory_figure_review.py \
        --run-dir output/<run> [--run] [--cap-usd 3.00]
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import re
import sys
from typing import Any, Optional

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

DPI = 150
#: Sonnet list prices (USD per million tokens) used only for the local cap.
USD_PER_MTOK_INPUT = 3.0
USD_PER_MTOK_OUTPUT = 15.0
#: Conservative token estimates for a 150-dpi letter page and the prompt.
INPUT_TOKENS_PER_PAGE = 1800
PROMPT_TOKENS = 700
OUTPUT_TOKENS_PER_PAGE = 450
MODEL = "claude-sonnet-4-6"

RUBRIC: tuple[str, ...] = (
    "legibility at print size (8-10 pt at final size, lines not hairlines)",
    "labels (axis labels state quantity and unit; readable variable/level labels)",
    "encoding (marks/lines/colors readable, <= 5 legend entries, grayscale-safe)",
    "caption-figure agreement (does the caption describe what is plotted?)",
    "shows the key result (is this display the result the paper claims?)",
)

PROMPT = (
    "You are reviewing one figure or table page of an APA 7 journal manuscript, "
    "as an advisory reader (not a release gate). Score each rubric item from 1 "
    "(bad) to 5 (journal standard) and give one short sentence of reason. Also "
    "list any legible caption text you can read. Return ONLY JSON of the shape "
    '{"scores": {"legibility": n, "labels": n, "encoding": n, '
    '"caption_figure_agreement": n, "shows_key_result": n}, '
    '"reasons": {"legibility": "...", ...}, "caption_text": "..."}. '
    "Do not reward a display that hides a null result or that shows a failed "
    "analysis. Rubric: " + "; ".join(RUBRIC) + "."
)


def _load_env_key() -> Optional[str]:
    key = os.environ.get("ANTHROPIC_API_KEY")
    if key:
        return key
    env_path = os.path.join(REPO_ROOT, ".env")
    if os.path.isfile(env_path):
        with open(env_path, encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if line.startswith("ANTHROPIC_API_KEY="):
                    return line.split("=", 1)[1].strip()
    return None


def _pages(run_dir: str) -> list[dict[str, Any]]:
    """Figure/table pages of a run's final PDF, rendered at DPI."""
    import fitz  # PyMuPDF, host side only

    from src import figure_checks as checks

    pdf = checks._find_pdf(run_dir, None)  # noqa: SLF001
    if not pdf:
        raise SystemExit(f"no final PDF under {run_dir}")
    document = fitz.open(pdf)
    pages: list[dict[str, Any]] = []
    try:
        pages_lines = [checks._page_lines(page) for page in document]  # noqa: SLF001
        content = [
            checks._figure_clusters(page, lines)  # noqa: SLF001
            for page, lines in zip(document, pages_lines)
        ]
        captions = checks._caption_records(  # noqa: SLF001
            pages_lines, content, left_margin=72.0
        )
        figure_pages = set()
        for caption in captions:
            figure_pages.add(int(caption["page"]))
        table_pages = {
            index
            for index, lines in enumerate(pages_lines, start=1)
            if re.search(r"\bTable\s+\d{1,3}", " ".join(line["text"] for line in lines))
        }
        for page_number in sorted(figure_pages | table_pages):
            pixmap = document[page_number - 1].get_pixmap(dpi=DPI)
            pages.append(
                {
                    "page": page_number,
                    "kind": "figure" if page_number in figure_pages else "table",
                    "png": base64.b64encode(pixmap.tobytes("png")).decode("ascii"),
                }
            )
    finally:
        document.close()
    return pages


def _estimate_cost(n_pages: int) -> float:
    input_tokens = n_pages * (INPUT_TOKENS_PER_PAGE + PROMPT_TOKENS)
    output_tokens = n_pages * OUTPUT_TOKENS_PER_PAGE
    return (
        input_tokens / 1_000_000.0 * USD_PER_MTOK_INPUT
        + output_tokens / 1_000_000.0 * USD_PER_MTOK_OUTPUT
    )


def review(run_dir: str, *, cap_usd: float, run: bool) -> dict[str, Any]:
    pages = _pages(run_dir)
    estimate = _estimate_cost(len(pages))
    report: dict[str, Any] = {
        "run_dir": os.path.abspath(run_dir),
        "model": MODEL,
        "dpi": DPI,
        "rubric": list(RUBRIC),
        "n_pages": len(pages),
        "estimated_cost_usd": round(estimate, 4),
        "cap_usd": cap_usd,
        "dry_run": not run,
        "records": [],
        "stopped": None,
    }
    if not run:
        report["stopped"] = "dry run (pass --run to spend)"
        return report
    if estimate > cap_usd:
        report["stopped"] = (
            f"estimated cost {estimate:.2f} USD exceeds the cap {cap_usd:.2f} USD; nothing spent"
        )
        return report
    key = _load_env_key()
    if not key:
        report["stopped"] = "ANTHROPIC_API_KEY is not set; nothing spent"
        return report
    try:
        import anthropic
    except ImportError:
        report["stopped"] = "the anthropic SDK is not installed; nothing spent"
        return report
    client = anthropic.Anthropic(api_key=key)
    spent = 0.0
    for page in pages:
        page_cost = _estimate_cost(1)
        if spent + page_cost > cap_usd:
            report["stopped"] = f"hard cap reached after {len(report['records'])} page(s)"
            break
        try:
            response = client.messages.create(
                model=MODEL,
                max_tokens=1200,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "image",
                                "source": {
                                    "type": "base64",
                                    "media_type": "image/png",
                                    "data": page["png"],
                                },
                            },
                            {"type": "text", "text": PROMPT},
                        ],
                    }
                ],
            )
            text = "".join(
                block.text for block in response.content if getattr(block, "type", "") == "text"
            )
            try:
                scores = json.loads(text[text.find("{") : text.rfind("}") + 1])
            except (ValueError, json.JSONDecodeError):
                scores = {"parse_error": text[:500]}
            report["records"].append(
                {"page": page["page"], "kind": page["kind"], "scores": scores}
            )
            spent += page_cost
        except Exception as exc:  # noqa: BLE001 - an advisory review must not die on one page
            report["records"].append(
                {"page": page["page"], "kind": page["kind"], "error": f"{type(exc).__name__}: {exc}"}
            )
    report["estimated_spent_usd"] = round(spent, 4)
    if report["stopped"] is None:
        report["stopped"] = "completed"
    return report


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--cap-usd", type=float, default=3.00)
    parser.add_argument("--run", action="store_true", help="actually call Claude (spends money)")
    parser.add_argument(
        "--output",
        default=os.path.join(REPO_ROOT, "runs", "phase1e_advisory_figure_review.json"),
    )
    args = parser.parse_args(argv)
    report = review(args.run_dir, cap_usd=args.cap_usd, run=args.run)
    os.makedirs(os.path.dirname(os.path.abspath(args.output)) or ".", exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, sort_keys=True)
    summary = {
        "run_dir": report["run_dir"],
        "n_pages": report["n_pages"],
        "estimated_cost_usd": report["estimated_cost_usd"],
        "dry_run": report["dry_run"],
        "stopped": report["stopped"],
        "output": os.path.abspath(args.output),
    }
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
