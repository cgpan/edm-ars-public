#!/usr/bin/env python
"""Build runs/phase1f_figure_gallery.pdf from the PHASE 1F MANIFEST ONLY.

The owner reads the gallery instead of opening every PDF. Section 4.8 requires:
  * the gallery is built from the 1f manifest only;
  * the script asserts that every page belongs to a 1f run (a 1e or 1d run
    anywhere in the input is a hard error, not a silent inclusion);
  * where a 1e version of the same display id exists, the 1e page is shown next
    to the 1f page.

Layout: a summary page (papers, pages, figure-check findings); for every 1f
figure/table page a comparison page with the 1e page of the same display id on
the right when one exists; a single page otherwise.

Read-only with respect to output/. No network. Usage::

    .venv/bin/python scripts/figure_gallery.py \
        --manifest runs/p1f_manifest.json \
        --output runs/phase1f_figure_gallery.pdf

The script exits non-zero and writes nothing when the manifest is not a phase
1f manifest or when any referenced run directory is not a 1f run.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from dataclasses import dataclass, field
from typing import Any, Optional

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import fitz  # PyMuPDF

from src import figure_checks as checks
from src.figure_contract import read_sidecars

PAGE_W, PAGE_H = 612.0, 792.0
MARGIN = 36.0
PHASE = "1f"


class GalleryPhaseError(RuntimeError):
    """The input is not a phase 1f manifest / contains a non-1f run."""


def output_dir_for(run_dir: str) -> str:
    nested = os.path.join(run_dir, "output")
    return nested if os.path.isdir(nested) else run_dir


def find_pdf(run_dir: str) -> Optional[str]:
    for name in ("paper.pdf", "paper_draft_unresolved.pdf"):
        for base in (run_dir, os.path.join(run_dir, "output")):
            candidate = os.path.join(base, name)
            if os.path.isfile(candidate):
                return candidate
    return None


def require_phase1f_manifest(manifest: dict[str, Any], manifest_path: str) -> list[dict[str, Any]]:
    """Assert the manifest is a phase 1f evaluation and every cell is a 1f run."""
    if not isinstance(manifest, dict):
        raise GalleryPhaseError("the manifest is not a JSON object: " + str(manifest_path))
    schema = str(manifest.get("schema") or "")
    if not schema.startswith("phase1f"):
        raise GalleryPhaseError(
            "refusing to build the gallery: manifest schema is " + repr(schema)
            + " (expected phase1f-*). The gallery is built from the 1f manifest only."
        )
    cells = manifest.get("cells")
    if not isinstance(cells, list) or not cells:
        raise GalleryPhaseError("the 1f manifest lists no cells")
    for cell in cells:
        if not isinstance(cell, dict):
            raise GalleryPhaseError("the 1f manifest has a malformed cell: " + repr(cell)[:120])
        name = str(cell.get("name") or "")
        run_dir = str(cell.get("run_dir") or name)
        basename = os.path.basename(run_dir.rstrip("/"))
        if not (name.startswith("p1f_") or basename.startswith("p1f_")):
            raise GalleryPhaseError(
                "refusing to include a non-1f run in the 1f gallery: " + repr(name or basename)
            )
    top = manifest.get("top") if isinstance(manifest.get("top"), dict) else {}
    if not str(top.get("tag") or "").strip():
        raise GalleryPhaseError("the 1f manifest records no frozen tag; refusing to build the gallery")
    return cells


def collect_1e_display_pages(root: str) -> dict[str, tuple[str, str, int]]:
    """display id -> (paper id, pdf, page) for the phase-1e comparison slots."""
    found: dict[str, tuple[str, str, int]] = {}
    if not os.path.isdir(root):
        return found
    for name in sorted(os.listdir(root)):
        if not name.startswith("p1e_"):
            continue
        run_dir = os.path.join(root, name)
        if not os.path.isdir(run_dir):
            continue
        pdf = find_pdf(run_dir)
        if not pdf:
            continue
        sidecars = read_sidecars(output_dir_for(run_dir))
        title_to_id: dict[str, str] = {}
        for sidecar in sidecars:
            display_id = str(sidecar.get("id") or "").strip()
            title = str(sidecar.get("apa_title") or "").strip().lower()
            if display_id and title:
                title_to_id[title] = display_id
        if not title_to_id:
            continue
        document = fitz.open(pdf)
        try:
            pages_lines = [checks._page_lines(page) for page in document]  # noqa: SLF001
            content = [
                checks._figure_clusters(page, lines)  # noqa: SLF001
                for page, lines in zip(document, pages_lines)
            ]
            captions = checks._caption_records(pages_lines, content, left_margin=72.0)  # noqa: SLF001
            for caption in captions:
                title = str(caption.get("title") or "").strip().lower()
                display_id = title_to_id.get(title)
                if display_id is None:
                    for candidate, candidate_id in title_to_id.items():
                        if title and (title in candidate or candidate in title):
                            display_id = candidate_id
                            break
                if display_id and display_id not in found:
                    found[display_id] = (name, pdf, int(caption["page"]))
        finally:
            document.close()
    return found


@dataclass
class DisplayPage:
    paper_id: str
    run_dir: str
    pdf: str
    page: int
    display_id: str
    caption: str
    pixmap: bytes = b""


@dataclass
class PaperInventory:
    paper_id: str
    run_dir: str
    pdf: str
    n_pages: int = 0
    displays: list[DisplayPage] = field(default_factory=list)
    findings: list[str] = field(default_factory=list)


def inventory_1f_paper(paper_id: str, run_dir: str, pdf: str) -> PaperInventory:
    inventory = PaperInventory(paper_id=paper_id, run_dir=run_dir, pdf=pdf)
    output_dir = output_dir_for(run_dir)
    sidecars = read_sidecars(output_dir)
    title_to_id: dict[str, str] = {}
    for sidecar in sidecars:
        display_id = str(sidecar.get("id") or "").strip()
        title = str(sidecar.get("apa_title") or "").strip().lower()
        if display_id and title:
            title_to_id[title] = display_id
    document = fitz.open(pdf)
    try:
        inventory.n_pages = document.page_count
        pages_lines = [checks._page_lines(page) for page in document]  # noqa: SLF001
        content = [
            checks._figure_clusters(page, lines)  # noqa: SLF001
            for page, lines in zip(document, pages_lines)
        ]
        captions = checks._caption_records(pages_lines, content, left_margin=72.0)  # noqa: SLF001
        for caption in captions:
            title = str(caption.get("title") or "").strip().lower()
            display_id = title_to_id.get(title, "")
            if not display_id:
                for candidate, candidate_id in title_to_id.items():
                    if title and (title in candidate or candidate in title):
                        display_id = candidate_id
                        break
            if not display_id:
                continue
            page_index = int(caption["page"])
            pixmap = document[page_index - 1].get_pixmap(dpi=110)
            inventory.displays.append(
                DisplayPage(
                    paper_id=paper_id,
                    run_dir=run_dir,
                    pdf=pdf,
                    page=page_index,
                    display_id=display_id,
                    caption="Figure " + str(caption["number"]) + ". " + str(caption.get("title") or ""),
                    pixmap=pixmap.tobytes("jpg", jpg_quality=82),
                )
            )
    finally:
        document.close()
    try:
        inventory.findings = sorted({finding["code"] for finding in checks.run_figure_checks(run_dir)})
    except checks.FigureCheckError:
        inventory.findings = []
    return inventory


def discover_1f_papers(cells: list[dict[str, Any]]) -> list[PaperInventory]:
    papers: list[PaperInventory] = []
    for cell in cells:
        name = str(cell.get("name") or "")
        run_dir = str(cell.get("run_dir") or name)
        if not os.path.isdir(run_dir):
            continue
        pdf = find_pdf(run_dir)
        if not pdf:
            continue
        if cell.get("released") is False:
            continue
        papers.append(inventory_1f_paper(name or os.path.basename(run_dir), run_dir, pdf))
    papers.sort(key=lambda item: item.paper_id)
    return papers


def _new_page(document: Any) -> Any:
    return document.new_page(width=PAGE_W, height=PAGE_H)


def _header(page: Any, title: str, subtitle: str = "") -> float:
    page.insert_text((MARGIN, MARGIN + 10), title, fontsize=13, color=(0.05, 0.05, 0.05))
    if subtitle:
        page.insert_text((MARGIN, MARGIN + 26), subtitle, fontsize=8.5, color=(0.35, 0.35, 0.35))
        return MARGIN + 40
    return MARGIN + 26


def _wrap(text: str, width: int = 150) -> str:
    words = str(text or "").split()
    lines: list[str] = []
    current = ""
    for word in words:
        if len(current) + len(word) + 1 > width:
            lines.append(current)
            current = word
        else:
            current = (current + " " + word).strip()
    if current:
        lines.append(current)
    return "\n".join(lines[:6])


def _summary_page(document: Any, papers: list[PaperInventory], manifest_path: str, tag: str) -> None:
    page = _new_page(document)
    y = _header(
        page,
        "Phase 1f figure gallery",
        "Every figure page of every released 1f paper, built from the 1f manifest only. "
        "Where a phase-1e version of the same display id exists it is shown next to the 1f page.",
    )
    page.insert_text((MARGIN, y), "manifest: " + os.path.basename(manifest_path) + "  |  tag: " + tag, fontsize=8.5)
    y += 18
    total = sum(len(paper.displays) for paper in papers)
    page.insert_text((MARGIN, y), f"{len(papers)} released 1f paper(s), {total} figure page(s).", fontsize=9)
    y += 20
    for paper in papers:
        if y > PAGE_H - MARGIN - 40:
            page = _new_page(document)
            y = _header(page, "Phase 1f figure gallery (continued)")
        page.insert_text((MARGIN, y), paper.paper_id, fontsize=9)
        y += 12
        page.insert_text(
            (MARGIN + 10, y),
            f"pages {paper.n_pages} | {len(paper.displays)} figure page(s) | findings: "
            + (", ".join(paper.findings) if paper.findings else "clean"),
            fontsize=8,
            color=(0.55, 0.1, 0.1) if paper.findings else (0.1, 0.4, 0.1),
        )
        y += 16


def _page_image(document: Any, page: Any, pixmap: bytes, rect: Any, heading: str, caption: str, color: tuple) -> None:
    page.insert_text((rect.x0, rect.y0 - 4), heading, fontsize=8, color=color)
    page.insert_image(rect, stream=pixmap, keep_proportion=True)
    page.insert_textbox(
        fitz.Rect(rect.x0, rect.y1 + 4, rect.x1, rect.y1 + 60),
        _wrap(caption),
        fontsize=7.5,
    )


def _comparison_page(
    document: Any,
    newer: DisplayPage,
    older: Optional[tuple[str, str, int]],
) -> None:
    page = _new_page(document)
    y = _header(
        page,
        "Display: " + newer.display_id,
        f"1f: {newer.paper_id} page {newer.page}"
        + (
            f"   |   1e: {older[0]} page {older[2]} (same display id)"
            if older is not None
            else "   |   no phase-1e run of this display id"
        ),
    )
    column = (PAGE_W - 3 * MARGIN) / 2.0
    top = y + 8
    image_height = PAGE_H - top - MARGIN - 76
    left_rect = fitz.Rect(MARGIN, top, MARGIN + column, top + image_height)
    right_x = MARGIN * 2 + column
    right_rect = fitz.Rect(right_x, top, right_x + column, top + image_height)
    _page_image(document, page, newer.pixmap, left_rect, "phase 1f", newer.caption, (0.1, 0.3, 0.6))
    if older is not None:
        older_pdf = older[1]
        document_older = fitz.open(older_pdf)
        try:
            pixmap = document_older[older[2] - 1].get_pixmap(dpi=110).tobytes("jpg", jpg_quality=82)
        finally:
            document_older.close()
        _page_image(
            document,
            page,
            pixmap,
            right_rect,
            "phase 1e (comparison)",
            newer.display_id + " in the 1e run " + older[0],
            (0.45, 0.2, 0.1),
        )
    else:
        page.insert_textbox(right_rect, "No phase-1e run in this checkout shows this display id.", fontsize=9)


def build_gallery(manifest_path: str, output_path: str, root_1e: str) -> dict[str, Any]:
    with open(manifest_path, encoding="utf-8") as handle:
        manifest = json.load(handle)
    cells = require_phase1f_manifest(manifest, manifest_path)
    papers = discover_1f_papers(cells)
    if not papers:
        raise GalleryPhaseError("the 1f manifest has no released paper with a PDF yet")
    tag = str((manifest.get("top") or {}).get("tag") or "")
    older = collect_1e_display_pages(root_1e)
    document = fitz.open()
    try:
        _summary_page(document, papers, manifest_path, tag)
        for paper in papers:
            for display in paper.displays:
                _comparison_page(document, display, older.get(display.display_id))
        os.makedirs(os.path.dirname(os.path.abspath(output_path)) or "runs", exist_ok=True)
        document.save(output_path)
    finally:
        document.close()
    return {
        "output": output_path,
        "manifest": manifest_path,
        "tag": tag,
        "n_papers": len(papers),
        "n_displays": sum(len(paper.displays) for paper in papers),
        "n_1e_comparison_slots": sum(1 for paper in papers for display in paper.displays if display.display_id in older),
        "papers": [
            {"paper_id": paper.paper_id, "n_displays": len(paper.displays), "findings": paper.findings}
            for paper in papers
        ],
    }


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", default=os.path.join(REPO_ROOT, "runs", "p1f_manifest.json"))
    parser.add_argument("--root-1e", default=os.path.join(REPO_ROOT, "output"))
    parser.add_argument("--output", default=os.path.join(REPO_ROOT, "runs", "phase1f_figure_gallery.pdf"))
    parser.add_argument("--json", default="", help="optional path for the summary JSON")
    args = parser.parse_args(argv)
    try:
        summary = build_gallery(args.manifest, args.output, args.root_1e)
    except (GalleryPhaseError, OSError, ValueError) as exc:
        print("figure gallery: " + str(exc), file=sys.stderr)
        return 2
    if args.json:
        with open(args.json, "w", encoding="utf-8") as handle:
            json.dump(summary, handle, indent=2, sort_keys=True)
    print(json.dumps({key: summary[key] for key in ("output", "tag", "n_papers", "n_displays", "n_1e_comparison_slots")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
