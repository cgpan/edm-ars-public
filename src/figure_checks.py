"""
figure_checks.py — PDF-level figure checks for the VERIFYING stage (Phase 1e section 3.5).

The 1d release gate let two figures ship that ran off the page with no caption,
and every released sidecar was an unrecorded placeholder. The checks in this
module read the *final PDF* with PyMuPDF, so they see exactly what a reader
sees, and they fail closed wherever the defect is visible:

  figure_not_rendered       the caption is not on its image's page, or the image
                            leaves the text block / the page
  figure_font_too_small     the smallest font inside a vector figure is < 8 pt
  figure_raw_code           a raw variable code or class name is drawn in a figure
  figure_numbering          figures are not numbered in order of first mention
  figure_uncited            a figure is never cited in the text
  figure_metadata_missing   a figure has no recorded sidecar, or its sidecar does
                            not record model/estimand/sample-or-partition/n/values
  required_display_missing  a display the locked spec requires was not produced
  figure_degenerate         a calibration plot with < 5 populated bins, a
                            one-bar histogram, or another unreadable display
  figure_legend_too_long    a figure legend has more than 5 entries
  figure_duplicate          two figures carry the same caption/title

The interface is::

    run_figure_checks(run_dir, spec=None, pdf_path=None) -> list[dict]
        each finding {code, detail, page, fail_closed, fact}

fact is the release fact the code maps to. figure_not_rendered,
figure_metadata_missing and required_display_missing are owner-approved
fail-closed facts; the remaining codes implement the rest of section 3.5 and are
marked fail_closed=True, but release.py must map them to a fact before they can
block (a policy change, flagged to the Lead).

PyMuPDF is optional at import time: the module imports cleanly without it and
raises a clear error the first time a PDF check is run. All checks are
deterministic and offline.
"""
from __future__ import annotations

import json
import os
import re
from typing import Any, Mapping, Optional, Sequence

from src import raw_codes

__all__ = [
    "FIGURE_NOT_RENDERED",
    "FIGURE_FONT_TOO_SMALL",
    "FIGURE_RAW_CODE",
    "FIGURE_NUMBERING",
    "FIGURE_UNCITED",
    "FIGURE_METADATA_MISSING",
    "REQUIRED_DISPLAY_MISSING",
    "FIGURE_DEGENERATE",
    "FIGURE_LEGEND_TOO_LONG",
    "FIGURE_DUPLICATE",
    "FIGURE_CAPTION_ENCODING_MISMATCH",
    "FIGURE_LABEL_COLLISION",
    "FIGURE_BLANK_PAGE",
    "FIGURE_AUDIT_INCOMPLETE",
    "THRESHOLD_MISMATCH",
    "FIGURE_ENCODING_CONFLICT",
    "FIGURE_CAPTION_MISMATCH",
    "APPROVED_FACTS",
    "PENDING_FACTS",
    "run_figure_checks",
    "required_display_status",
    "summarise_findings",
    "blank_figure_pages",
    "figure_label_collision_report",
    "collect_release_figure_findings",
]

FIGURE_NOT_RENDERED = "figure_not_rendered"
FIGURE_FONT_TOO_SMALL = "figure_font_too_small"
FIGURE_RAW_CODE = "figure_raw_code"
FIGURE_NUMBERING = "figure_numbering"
FIGURE_UNCITED = "figure_uncited"
FIGURE_METADATA_MISSING = "figure_metadata_missing"
REQUIRED_DISPLAY_MISSING = "required_display_missing"
FIGURE_DEGENERATE = "figure_degenerate"
FIGURE_LEGEND_TOO_LONG = "figure_legend_too_long"
FIGURE_DUPLICATE = "figure_duplicate"
#: Phase 1f section 4.3/4.4 checks. Fail-closed only after the owner approves
#: the Q27 conditions (production false-positive rate 0 and production-path
#: mutation recall 1.0); until then they are recorded as findings.
FIGURE_CAPTION_ENCODING_MISMATCH = "figure_caption_encoding_mismatch"
FIGURE_LABEL_COLLISION = "figure_label_collision"
FIGURE_BLANK_PAGE = "figure_blank_page"

#: Owner-approved release facts (section 1 of PHASE1E_INSTRUCTIONS).
APPROVED_FACTS: dict[str, str] = {
    FIGURE_NOT_RENDERED: "figure_not_rendered",
    FIGURE_METADATA_MISSING: "figure_metadata_missing",
    REQUIRED_DISPLAY_MISSING: "required_display_missing",
}

#: Section 3.5 checks whose release mapping still needs owner sign-off.
PENDING_FACTS: tuple[str, ...] = (
    FIGURE_FONT_TOO_SMALL,
    FIGURE_RAW_CODE,
    FIGURE_NUMBERING,
    FIGURE_UNCITED,
    FIGURE_DEGENERATE,
    FIGURE_LEGEND_TOO_LONG,
    FIGURE_DUPLICATE,
    FIGURE_CAPTION_ENCODING_MISMATCH,
    FIGURE_LABEL_COLLISION,
    FIGURE_BLANK_PAGE,
    # Phase 1g section 1 (observed until their production false-positive rate
    # and production-path recall are measured): figure_audit_incomplete (4.2)
    # and threshold_mismatch (4.4).  The Lead wires the blocking keys.
    "figure_audit_incomplete",
    "threshold_mismatch",
    "figure_encoding_conflict",
)

def raw_code_matches(text: Any) -> list[str]:
    """Every raw code, class name or respelled wave prefix in one string.

    Phase 1i I17 (K7): the same pattern set the figure scan applies to drawn
    text, exposed so a caller (and the test) can ask the question about one
    reader-visible line.  The wave-prefix pattern matches a prefix respelled
    with a space ("X1 Mathematics standardized theta score") as the raw code it
    is, while "F1 Score" remains a metric name.
    """
    normalised = _normalise(text)
    matches: list[str] = []
    spans: list[tuple[int, int]] = []
    for pattern in _RAW_CODE_PATTERNS:
        for match in pattern.finditer(normalised):
            matches.append(match.group(0))
            spans.append((match.start(), match.end()))
    active = raw_codes.active_code_set()
    if active is not None and active.all_or_encoded_pattern is not None:
        for match in active.all_or_encoded_pattern.finditer(normalised):
            start, end = match.start(), match.end()
            if any(left <= start and end <= right for left, right in spans):
                continue
            matches.append(match.group(1))
            spans.append((start, end))
    return matches


MIN_FONT_PT = 8.0
_FONT_TOLERANCE = 0.35
_MARGIN_TOLERANCE = 6.0
_MAX_LEGEND_ENTRIES = 5
_MIN_CALIBRATION_BINS = 5

_IMAGE_SUFFIXES = (".pdf", ".png", ".jpg", ".jpeg", ".svg")

_REQUIRED_SIDECAR_FIELDS = ("model", "estimand", "n", "values")

_RAW_CODE_PATTERNS = (
    re.compile(r"\b[A-Z]{1,3}\d{1,3}[A-Z][A-Z0-9_]*\b"),
    # Phase 1i I17 (K7): a wave prefix respelled with a space is the same raw
    # code to a reader. The paired round-2 SHAP tick labels print
    # "X1 Mathematics standardized theta score"; the old pattern needed a
    # letter directly after the digit and missed every one of the six labels.
    re.compile(
        r"\b(?:X|W|F|S|T|BY)[1-4]\s+(?=[A-Z][a-z])"
        # "F1 Score" is a metric name, not a wave-1 raw code.
        r"(?!(?:[Ss]core|[Mm]easure|[Ss]tatistic)\b)"
    ),
    re.compile(r"\b[A-Za-z][A-Za-z0-9]*_[A-Za-z0-9_]+\b"),
    re.compile(r"\b(?:results|data_report|measurement_results|estimates)\.[A-Za-z0-9_.]+"),
    re.compile(
        r"\b(?:LogisticRegression|RandomForest|StackingEnsemble|DecisionTree|"
        r"GradientBoosting|ElasticNet|KNeighbors|GaussianNB|RandomForestClassifier|"
        r"GradientBoostingClassifier)\b"
    ),
)

_CAPTION_START = re.compile(r"^\s*(?:Figure|FIGURE)\s+(\d{1,3})\s*[.:]?\s*(.*)$")
_MENTION = re.compile(r"\b(?:Figure|FIGURE|Fig\.)\s*(\d{1,3})[A-Za-z]?\b")
_NOTE_START = re.compile(r"^\s*(?:Note\.|NOTE\.)", re.IGNORECASE)
_HEADER_FOOTER_BAND = 0.09


class FigureCheckError(RuntimeError):
    """A check cannot run (PyMuPDF absent, unreadable PDF)."""


def _load_fitz() -> Any:
    """Import PyMuPDF under either of its two module names."""
    try:
        import pymupdf as fitz  # PyMuPDF >= 1.24
        return fitz
    except ImportError:
        pass
    try:
        import fitz  # legacy name
        return fitz
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise FigureCheckError(
            "PyMuPDF is required for PDF-level figure checks (pip install pymupdf); "
            "install it in the host environment that runs VERIFYING"
        ) from exc


# ---------------------------------------------------------------------------
# Paths and artifacts
# ---------------------------------------------------------------------------


def _output_dir(run_dir: str) -> str:
    run_dir = os.path.abspath(str(run_dir))
    nested = os.path.join(run_dir, "output")
    return nested if os.path.isdir(nested) else run_dir


def _read_json(path: str) -> Any:
    try:
        with open(path, encoding="utf-8") as handle:
            return json.load(handle)
    except (OSError, ValueError):
        return None


def _find_pdf(run_dir: str, pdf_path: Optional[str]) -> Optional[str]:
    if pdf_path:
        candidate = str(pdf_path)
        if not os.path.isabs(candidate):
            candidate = os.path.join(os.path.abspath(str(run_dir)), candidate)
        return candidate if os.path.isfile(candidate) else None
    run_dir = os.path.abspath(str(run_dir))
    for candidate in (
        os.path.join(run_dir, "paper.pdf"),
        os.path.join(run_dir, "output", "paper.pdf"),
        os.path.join(run_dir, "paper_draft_unresolved.pdf"),
        os.path.join(run_dir, "output", "paper_draft_unresolved.pdf"),
    ):
        if os.path.isfile(candidate):
            return candidate
    return None


def _load_sidecars(output_dir: str) -> list[dict[str, Any]]:
    sidecars: list[dict[str, Any]] = []
    try:
        names = sorted(os.listdir(output_dir))
    except OSError:
        return sidecars
    for name in names:
        if not (name.startswith("fig_") and name.endswith(".json")):
            continue
        payload = _read_json(os.path.join(output_dir, name))
        if isinstance(payload, dict):
            payload.setdefault("sidecar", name)
            sidecars.append(payload)
    return sidecars


def _normalise(text: Any) -> str:
    return re.sub(r"\s+", " ", str(text or "")).strip()


def _title_key(text: Any) -> str:
    return re.sub(r"[^a-z0-9]+", "", _normalise(text).lower())


# ---------------------------------------------------------------------------
# PDF text extraction
# ---------------------------------------------------------------------------


def _page_lines(page: Any) -> list[dict[str, Any]]:
    """Flatten a page's text into lines with bbox, spans and a page index."""
    lines: list[dict[str, Any]] = []
    try:
        payload = page.get_text("dict")
    except Exception:  # noqa: BLE001 - a malformed page must not take the check down
        return lines
    for block in payload.get("blocks", []):
        if block.get("type") != 0:
            continue
        for line in block.get("lines", []):
            spans = [span for span in line.get("spans", []) if _normalise(span.get("text"))]
            if not spans:
                continue
            text = " ".join(_normalise(span.get("text")) for span in spans)
            bbox = line.get("bbox") or (
                min(span["bbox"][0] for span in spans),
                min(span["bbox"][1] for span in spans),
                max(span["bbox"][2] for span in spans),
                max(span["bbox"][3] for span in spans),
            )
            sizes = [float(span.get("size") or 0.0) for span in spans]
            flags = [int(span.get("flags") or 0) for span in spans]
            lines.append(
                {
                    "text": text,
                    "bbox": tuple(float(v) for v in bbox),
                    "size": min(sizes),
                    "bold": any(flag & 16 for flag in flags),
                    "spans": spans,
                }
            )
    lines.sort(key=lambda item: (round(item["bbox"][1], 1), round(item["bbox"][0], 1)))
    return lines


def _page_content_rects(page: Any) -> list[tuple[float, float, float, float]]:
    """Rects of raster images and vector drawings on the page."""
    rects: list[tuple[float, float, float, float]] = []
    try:
        for info in page.get_image_info():
            bbox = info.get("bbox")
            if bbox and (bbox[2] - bbox[0]) > 4 and (bbox[3] - bbox[1]) > 4:
                rects.append(tuple(float(v) for v in bbox))
    except Exception:  # noqa: BLE001
        pass
    try:
        for drawing in page.get_drawings():
            rect = drawing.get("rect")
            if rect is not None and rect.width > 0.5 and rect.height > 0.5:
                rects.append((float(rect.x0), float(rect.y0), float(rect.x1), float(rect.y1)))
    except Exception:  # noqa: BLE001
        pass
    return rects


def _union(rects: Sequence[Sequence[float]]) -> Optional[tuple[float, float, float, float]]:
    if not rects:
        return None
    return (
        min(rect[0] for rect in rects),
        min(rect[1] for rect in rects),
        max(rect[2] for rect in rects),
        max(rect[3] for rect in rects),
    )


def _intersects(a: Sequence[float], b: Sequence[float]) -> bool:
    return not (a[2] < b[0] or b[2] < a[0] or a[3] < b[1] or b[3] < a[1])


def _inflate(rect: Sequence[float], amount: float) -> tuple[float, float, float, float]:
    return (rect[0] - amount, rect[1] - amount, rect[2] + amount, rect[3] + amount)


def _text_block(
    pages_lines: Sequence[Sequence[dict[str, Any]]], page_rect: Any
) -> tuple[float, float, float, float]:
    """Estimate the document's text block from its own body text.

    Body text excludes the running-head band at the top of the page (and the
    page number at the bottom). The block's bottom and right edges are mirrored
    from the top/left margins, because the last line of a page rarely reaches
    the margin while a figure legitimately can.
    """
    lefts: list[float] = []
    tops: list[float] = []
    page_width = float(page_rect.width)
    page_height = float(page_rect.height)
    for lines in pages_lines:
        for line in lines:
            x0, y0, _x1, y1 = line["bbox"]
            centre = (y0 + y1) / 2.0
            if centre < _HEADER_FOOTER_BAND * page_height:
                continue
            if centre > (1.0 - _HEADER_FOOTER_BAND) * page_height:
                continue
            lefts.append(x0)
            tops.append(y0)
    if not lefts:
        margin = min(72.0, 0.12 * page_width, 0.12 * page_height)
        return (margin, margin, page_width - margin, page_height - margin)
    # A 5th-percentile edge ignores a stray glyph at the very edge of the page
    # while keeping the real margin (APA papers: left = 72 pt on letter paper).
    lefts.sort()
    tops.sort()
    left = lefts[max(0, len(lefts) // 20)]
    top = tops[max(0, len(tops) // 20)]
    # A figure legitimately starts at the page's top margin even when every
    # body line on its page sits lower (a float page, or a figure above the
    # first paragraph). The allowed region is therefore the text block UNION a
    # standard 1-in margin box; an oversized image still leaves it (G9's
    # 720x1260 px CAU images run to y=894 on a 792 pt page).
    left = min(left, 72.0)
    top = min(top, 72.0)
    return (left, top, page_width - left, page_height - top)
# ---------------------------------------------------------------------------
# Figure regions and captions
# ---------------------------------------------------------------------------


def _merge_clusters(
    rects: Sequence[tuple[float, float, float, float]], *, gap: float = 40.0
) -> list[tuple[float, float, float, float]]:
    """Merge content rects that touch or nearly touch into figure clusters."""
    remaining = sorted(rects, key=lambda rect: (rect[1], rect[0]))
    clusters: list[list[float]] = []
    for rect in remaining:
        merged = False
        for cluster in clusters:
            if not (
                rect[0] > cluster[2] + gap
                or cluster[0] > rect[2] + gap
                or rect[1] > cluster[3] + gap
                or cluster[1] > rect[3] + gap
            ):
                cluster[0] = min(cluster[0], rect[0])
                cluster[1] = min(cluster[1], rect[1])
                cluster[2] = max(cluster[2], rect[2])
                cluster[3] = max(cluster[3], rect[3])
                merged = True
                break
        if not merged:
            clusters.append(list(rect))
    return [(cluster[0], cluster[1], cluster[2], cluster[3]) for cluster in clusters]


def _figure_clusters(
    page: Any, lines: Sequence[dict[str, Any]]
) -> list[tuple[float, float, float, float]]:
    """Large content clusters on a page; header/footer decoration is dropped."""
    page_rect = page.rect
    rects = _page_content_rects(page)
    keep: list[tuple[float, float, float, float]] = []
    for rect in rects:
        if rect[3] < _HEADER_FOOTER_BAND * page_rect.height:
            continue
        if rect[1] > (1.0 - _HEADER_FOOTER_BAND) * page_rect.height:
            continue
        keep.append(rect)
    clusters = _merge_clusters(keep)
    return [
        cluster
        for cluster in clusters
        if (cluster[2] - cluster[0]) > 0.18 * page_rect.width
        and (cluster[3] - cluster[1]) > 0.10 * page_rect.height
    ]


def _near_content(
    line: dict[str, Any], clusters: Sequence[Sequence[float]], *, distance: float = 120.0
) -> bool:
    x0, y0, x1, y1 = line["bbox"]
    for cluster in clusters:
        if (
            not (x1 < cluster[0] - 30 or cluster[2] < x0 - 30)
            and line["bbox"][1] <= cluster[3] + distance
            and line["bbox"][3] >= cluster[1] - distance
        ):
            return True
    return False


def _caption_records(
    pages_lines: Sequence[Sequence[dict[str, Any]]],
    content_by_page: Sequence[Sequence[Sequence[float]]],
    left_margin: float = 72.0,
) -> list[dict[str, Any]]:
    """Find APA figure captions: a Figure N line plus its title line.

    A prose sentence that merely starts with "Figure N ..." is not a caption:
    captions begin at the paragraph's left edge near figure content, and the
    APA number line is either bold or a bare "Figure N".
    """
    records: list[dict[str, Any]] = []
    for page_index, lines in enumerate(pages_lines):
        clusters = content_by_page[page_index] if page_index < len(content_by_page) else []
        consumed: set[int] = set()
        for index, line in enumerate(lines):
            if index in consumed:
                continue
            match = _CAPTION_START.match(line["text"])
            if not match:
                continue
            rest = (match.group(2) or "").strip()
            if rest and rest[0].islower():
                continue
            if rest and not line["bold"]:
                # APA 7 figure captions put "Figure N" on its own line (bold in
                # apa7); a non-bold line with inline text ("Figure 3. That
                # property...") is a wrapped prose sentence, even below a [t] float.
                continue
            if not rest and not line["bold"]:
                if line["text"].rstrip().endswith((".", ":")):
                    continue
                if not _near_content(line, clusters) and line["bbox"][0] > left_margin + 4.0:
                    continue
            title_parts = [rest] if rest else []
            for offset in range(1, 4):
                j = index + offset
                if j >= len(lines):
                    break
                if _CAPTION_START.match(lines[j]["text"]) or _NOTE_START.match(lines[j]["text"]):
                    break
                if not line["bold"] and not title_parts and lines[j]["bbox"][1] - line["bbox"][3] > 10:
                    break
                if not line["bold"] and lines[j]["bbox"][0] > left_margin + 4.0:
                    break
                if title_parts and lines[j]["bbox"][1] - lines[j - 1]["bbox"][3] > 10:
                    break
                title_parts.append(lines[j]["text"])
                consumed.add(j)
                if len(title_parts) >= 2:
                    break
            title = _normalise(" ".join(title_parts))
            if not line["bold"] and not title and not _near_content(line, clusters):
                continue
            records.append(
                {
                    "number": int(match.group(1)),
                    "page": page_index + 1,
                    "title": title,
                    "bbox": line["bbox"],
                    "line_index": index,
                }
            )
            consumed.add(index)
    records.sort(key=lambda record: (record["page"], record["bbox"][1], record["bbox"][0]))
    return records


def _snippet(text: str, limit: int = 120) -> str:
    return _normalise(text)[:limit]


def _finding(
    code: str,
    detail: str,
    *,
    page: Optional[int] = None,
    fail_closed: bool = True,
) -> dict[str, Any]:
    return {
        "code": code,
        "detail": detail,
        "page": page,
        "fail_closed": bool(fail_closed),
        "fact": APPROVED_FACTS.get(code),
    }


# ---------------------------------------------------------------------------
# Check 1: figure rendered on its page and inside the text block
# ---------------------------------------------------------------------------


def _bounds_problems(
    cluster: Sequence[float],
    page_rect: Any,
    text_block: Sequence[float],
) -> list[str]:
    """Every reason a content bbox does not belong on the page."""
    problems: list[str] = []
    x0, y0, x1, y1 = cluster
    page_width = float(page_rect.width)
    page_height = float(page_rect.height)
    if x0 < -1 or y0 < -1 or x1 > page_width + 1 or y1 > page_height + 1:
        problems.append(
            f"image bbox ({x0:.1f}, {y0:.1f}, {x1:.1f}, {y1:.1f}) on a "
            f"{page_width:.0f} x {page_height:.0f} pt page"
        )
        return problems
    left, top, right, bottom = text_block
    tolerance = _MARGIN_TOLERANCE
    if (
        x0 < left - tolerance
        or y0 < top - tolerance
        or x1 > right + tolerance
        or y1 > bottom + tolerance
    ):
        problems.append(
            f"image bbox ({x0:.1f}, {y0:.1f}, {x1:.1f}, {y1:.1f}) vs text block "
            f"({left:.1f}, {top:.1f}, {right:.1f}, {bottom:.1f})"
        )
    return problems


def _rendered_findings(
    pages: Sequence[Any],
    pages_lines: Sequence[Sequence[dict[str, Any]]],
    captions: Sequence[dict[str, Any]],
    text_block: Sequence[float],
) -> list[dict[str, Any]]:
    findings: list[dict[str, Any]] = []
    page_rect = pages[0].rect
    page_width = float(page_rect.width)
    page_height = float(page_rect.height)
    content_by_page = [
        _figure_clusters(page, lines) for page, lines in zip(pages, pages_lines)
    ]
    captions_by_page: dict[int, list[dict[str, Any]]] = {}
    for caption in captions:
        captions_by_page.setdefault(int(caption["page"]), []).append(caption)

    for page_index, page in enumerate(pages, start=1):
        lines = pages_lines[page_index - 1]
        clusters = content_by_page[page_index - 1]
        page_captions = captions_by_page.get(page_index, [])
        page_text = " ".join(line["text"] for line in lines)
        has_table_caption = bool(re.search(r"\bTable\s+\d{1,3}", page_text))
        if not page_captions and clusters and not has_table_caption:
            for cluster in clusters:
                problems = _bounds_problems(cluster, page_rect, text_block)
                detail = "figure image on this page has no figure caption on the same page"
                if problems:
                    detail += "; it also leaves the text block: " + "; ".join(problems)
                else:
                    detail += f" (image bbox {tuple(round(v, 1) for v in cluster)})"
                findings.append(
                    _finding(
                        FIGURE_NOT_RENDERED,
                        detail,
                        page=page_index,
                    )
                )
        for caption in page_captions:
            if not clusters:
                findings.append(
                    _finding(
                        FIGURE_NOT_RENDERED,
                        f"caption {caption['number']} is on this page but no figure image "
                        "is rendered on it",
                        page=page_index,
                    )
                )
                continue
            nearest = min(
                clusters,
                key=lambda cluster: min(
                    abs(cluster[1] - caption["bbox"][3]),
                    abs(caption["bbox"][1] - cluster[3]),
                ),
            )
            problems = _bounds_problems(nearest, page_rect, text_block)
            if problems:
                findings.append(
                    _finding(
                        FIGURE_NOT_RENDERED,
                        f"figure {caption["number"]} leaves the text block: "
                        + "; ".join(problems),
                        page=page_index,
                    )
                )
    return findings


# ---------------------------------------------------------------------------
# Check 2 and 3: font size and raw codes inside vector figures
# ---------------------------------------------------------------------------


def _figure_span_findings(
    pages: Sequence[Any],
    pages_lines: Sequence[Sequence[dict[str, Any]]],
    captions: Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    findings: list[dict[str, Any]] = []
    page_rect = pages[0].rect
    page_height = float(page_rect.height)
    content_by_page = [
        _figure_clusters(page, lines) for page, lines in zip(pages, pages_lines)
    ]
    caption_lines: dict[int, set[int]] = {}
    for caption in captions:
        caption_lines.setdefault(int(caption["page"]), set()).add(int(caption["line_index"]))
    raw_check_lines: dict[int, set[int]] = {}
    for caption in captions:
        page = int(caption["page"])
        # the title lines are the 1-2 lines after the Figure N line
        indices = {int(caption["line_index"])}
        indices.add(int(caption["line_index"]) + 1)
        raw_check_lines[page] = raw_check_lines.get(page, set()) | indices

    for page_index, lines in enumerate(pages_lines, start=1):
        clusters = content_by_page[page_index - 1]
        if not clusters:
            continue
        region = _inflate(_union(clusters) or (0, 0, 0, 0), 36.0)
        caption_idx = caption_lines.get(int(page_index), set())
        for line_index, line in enumerate(lines):
            if line_index in caption_idx:
                continue
            x0, y0, x1, y1 = line["bbox"]
            centre = (y0 + y1) / 2.0
            if centre < _HEADER_FOOTER_BAND * page_height:
                continue
            if centre > (1.0 - _HEADER_FOOTER_BAND) * page_height:
                continue
            if not _intersects(line["bbox"], region):
                continue
            size = float(line.get("size") or 0.0)
            if 0 < size < MIN_FONT_PT - _FONT_TOLERANCE:
                findings.append(
                    _finding(
                        FIGURE_FONT_TOO_SMALL,
                        f"text inside a figure is {size:.2f} pt (minimum "
                        f"{MIN_FONT_PT:.0f} pt): {_snippet(line['text'])}",
                        page=page_index,
                    )
                )
            if line_index in raw_check_lines.get(int(page_index), set()):
                continue
            raw_matches = raw_code_matches(line["text"])
            if raw_matches:
                findings.append(
                    _finding(
                        FIGURE_RAW_CODE,
                        f"raw code or class name drawn in a figure: {raw_matches[0]!r} "
                        f"in {_snippet(line['text'])!r}",
                        page=page_index,
                    )
                )
    # captions must not carry raw codes either
    for caption in captions:
        text = caption.get("title") or ""
        raw_matches = raw_code_matches(text)
        if raw_matches:
            findings.append(
                _finding(
                    FIGURE_RAW_CODE,
                    f"raw code or class name in the caption of figure "
                    f"{caption['number']}: {raw_matches[0]!r}",
                    page=int(caption["page"]),
                )
            )
    return findings


# ---------------------------------------------------------------------------
# Check 4: numbering in order of first mention, every figure cited
# ---------------------------------------------------------------------------

_APPENDIX_HEADING_RE = re.compile(r"^(?:Appendix|APPENDIX)(?:\s+[A-Z])?$")


def _appendix_start_page(
    pages_lines: Sequence[Sequence[dict[str, Any]]],
) -> int:
    """1-based page where ``\\section*{Appendix}`` begins, or 0 if absent."""
    for page_index, lines in enumerate(pages_lines, start=1):
        if page_index <= 1 or not lines:
            continue
        has_lower = any(float(line["bbox"][1]) >= 65.0 for line in lines)
        body_lines = [
            line
            for line in lines
            if not has_lower or float(line["bbox"][1]) >= 65.0
        ]
        for line in body_lines[:2]:
            if _APPENDIX_HEADING_RE.fullmatch(_normalise(line.get("text"))):
                return page_index
    return 0


def _numbering_findings(
    pages_lines: Sequence[Sequence[dict[str, Any]]],
    captions: Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    findings: list[dict[str, Any]] = []
    if not captions:
        return findings
    numbers = [caption["number"] for caption in captions]
    expected = list(range(1, len(numbers) + 1))
    if numbers != expected:
        findings.append(
            _finding(
                FIGURE_NUMBERING,
                f"figure captions are numbered {numbers}; they must be {expected} "
                "in page order",
                page=int(captions[0]["page"]),
            )
        )
    excluded: dict[int, set[int]] = {}
    for caption in captions:
        page = int(caption["page"])
        excluded.setdefault(page, set()).update(
            {int(caption["line_index"]), int(caption["line_index"]) + 1}
        )
    first_mention: dict[int, tuple[int, float]] = {}
    for page_index, lines in enumerate(pages_lines, start=1):
        skip = excluded.get(page_index, set())
        for line_index, line in enumerate(lines):
            if line_index in skip:
                continue
            for match in _MENTION.finditer(line["text"]):
                number = int(match.group(1))
                if number <= 0:
                    continue
                position = (page_index, float(line["bbox"][1]))
                first_mention.setdefault(number, position)
    appendix_page = _appendix_start_page(pages_lines)
    if appendix_page > 0:
        main_numbers = [
            int(c["number"]) for c in captions if int(c["page"]) < appendix_page
        ]
        appendix_numbers = [
            int(c["number"]) for c in captions if int(c["page"]) >= appendix_page
        ]
    else:
        main_numbers = list(numbers)
        appendix_numbers = []

    for number in main_numbers:
        if number not in first_mention:
            findings.append(
                _finding(
                    FIGURE_UNCITED,
                    f"figure {number} is never cited in the body text",
                    page=None,
                )
            )
    for group_numbers in (main_numbers, appendix_numbers):
        cited = sorted(number for number in group_numbers if number in first_mention)
        positions = [first_mention[number] for number in cited]
        if positions != sorted(positions):
            findings.append(
                _finding(
                    FIGURE_NUMBERING,
                    "figures are not numbered in order of first mention: first mentions "
                    + ", ".join(
                        f"Figure {number} p.{first_mention[number][0]}"
                        for number in cited
                    ),
                    page=int(positions[0][0]) if positions else None,
                )
            )
    return findings
# ---------------------------------------------------------------------------
# Check 6: every sidecar recorded (figure_metadata_missing)
# ---------------------------------------------------------------------------


def _legend_entry_count(sidecar: dict[str, Any]) -> int:
    """The largest legend the recorded encodings imply."""
    encodings = sidecar.get("encodings")
    if not isinstance(encodings, dict):
        return 0
    best = 0
    for key in ("models", "curves", "group_color", "categories", "series", "groups", "legend"):
        value = encodings.get(key)
        if isinstance(value, dict):
            best = max(best, len(value))
        elif isinstance(value, list):
            best = max(best, len(value))
    return best


def _sidecar_missing_fields(sidecar: dict[str, Any]) -> list[str]:
    missing: list[str] = []
    if sidecar.get("recorded") is not True:
        missing.append("recorded is not true")
    if not str(sidecar.get("model") or "").strip():
        missing.append("model")
    if not str(sidecar.get("estimand") or "").strip():
        missing.append("estimand")
    n = sidecar.get("n")
    if isinstance(n, bool) or not isinstance(n, (int, float)) or float(n) <= 0:
        missing.append("n")
    values = sidecar.get("values")
    if values is None or values == [] or values == {}:
        missing.append("values")
    if not (
        str(sidecar.get("sample") or "").strip()
        or str(sidecar.get("partition") or "").strip()
    ):
        missing.append("sample or partition")
    if not str(sidecar.get("kind") or "").strip():
        missing.append("kind")
    return missing


def _reader_visible_sidecars(
    sidecars: Sequence[dict[str, Any]],
    captions: Sequence[dict[str, Any]],
    required_ids: Sequence[str] = (),
) -> list[dict[str, Any]]:
    """Figures a reader can actually see: plan-required or placed in the PDF.

    1e kept legacy Analyst sidecars (PDP/SHAP PNGs) in the run directory that
    never reached the paper. Their unrecorded sidecar is not a reader-visible
    defect; only a figure the display plan requires, or one whose caption is in
    the released PDF, can carry figure_metadata_missing.
    """
    required = {str(item).removeprefix("fig_") for item in required_ids}
    caption_titles = [
        _title_key(caption.get("title")) for caption in captions if caption.get("title")
    ]
    caption_titles = [title for title in caption_titles if title]
    visible: list[dict[str, Any]] = []
    for sidecar in sidecars:
        display_id = str(sidecar.get("id") or "").removeprefix("fig_")
        if display_id and display_id in required:
            visible.append(sidecar)
            continue
        title = _title_key(
            sidecar.get("apa_title")
            or sidecar.get("title")
            or sidecar.get("caption_plain")
            or sidecar.get("caption")
        )
        if not title:
            continue
        if any(
            title == caption_title
            or title in caption_title
            or caption_title in title
            for caption_title in caption_titles
        ):
            visible.append(sidecar)
    return visible


def _metadata_findings(
    sidecars: Sequence[dict[str, Any]],
    captions: Sequence[dict[str, Any]],
    required_ids: Sequence[str] = (),
) -> list[dict[str, Any]]:
    findings: list[dict[str, Any]] = []
    sidecars = _reader_visible_sidecars(sidecars, captions, required_ids)
    for sidecar in sidecars:
        filename = os.path.basename(
            str(sidecar.get("file") or sidecar.get("sidecar") or "figure")
        )
        missing = _sidecar_missing_fields(sidecar)
        if missing:
            findings.append(
                _finding(
                    FIGURE_METADATA_MISSING,
                    f"{filename}: sidecar does not record "
                    + ", ".join(missing)
                    + " (a released figure must record model, estimand, sample or "
                    "partition, n and plotted values)",
                    page=None,
                )
            )
    if captions and sidecars:
        titles = [
            _title_key(
                sidecar.get("apa_title")
                or sidecar.get("title")
                or sidecar.get("caption_plain")
                or sidecar.get("caption")
            )
            for sidecar in sidecars
        ]
        titles = [title for title in titles if title]
        if len(sidecars) < len(captions):
            for caption in captions:
                key = _title_key(caption.get("title"))
                if not key:
                    continue
                matched = any(key == title or key in title or title in key for title in titles)
                if not matched:
                    findings.append(
                        _finding(
                            FIGURE_METADATA_MISSING,
                            f"caption for figure {caption['number']} has no recorded "
                            "sidecar (fig_<id>.json) in the output directory",
                            page=int(caption["page"]),
                        )
                    )
    return findings


# ---------------------------------------------------------------------------
# Check 7: degenerate or duplicated figures
# ---------------------------------------------------------------------------


def _degenerate_findings(
    sidecars: Sequence[dict[str, Any]],
    captions: Sequence[dict[str, Any]],
    required_ids: Sequence[str] = (),
    placed: Sequence[str] = (),
) -> list[dict[str, Any]]:
    findings: list[dict[str, Any]] = []
    # Only a reader-visible figure can be degenerate or a duplicate: an unplaced
    # legacy sidecar in the run directory is not part of the released paper.
    # Placement (\includegraphics in paper.tex) decides visibility first; the
    # caption-title match stays as the PDF-only fallback.
    all_sidecars = list(sidecars)
    sidecars = _reader_visible_sidecars(all_sidecars, captions, required_ids)
    visible_ids = {id(sidecar) for sidecar in sidecars}
    placed_set = {
        os.path.basename(str(name)) for name in (placed or ()) if str(name).strip()
    }
    for sidecar in all_sidecars:
        graphic = os.path.basename(str(sidecar.get("file") or ""))
        if graphic and graphic in placed_set and id(sidecar) not in visible_ids:
            sidecars.append(sidecar)
            visible_ids.add(id(sidecar))
    for sidecar in sidecars:
        filename = os.path.basename(str(sidecar.get("file") or "figure"))
        kind = str(sidecar.get("kind") or "")
        estimand = str(sidecar.get("estimand") or "")
        values = sidecar.get("values")
        if kind == "calibration" or estimand == "calibration_curve":
            populated = 0
            if isinstance(values, list):
                populated = sum(
                    1
                    for row in values
                    if isinstance(row, dict) and float(row.get("n") or 0) > 0
                )
            if populated < _MIN_CALIBRATION_BINS:
                findings.append(
                    _finding(
                        FIGURE_DEGENERATE,
                        f"{filename}: calibration plot has {populated} populated bin(s); "
                        f"at least {_MIN_CALIBRATION_BINS} are required (bin at deciles of "
                        "predicted risk, not equal-width bins)",
                        page=None,
                    )
                )
        if kind in ("overlap", "histogram", "love"):
            nonempty = 0
            counts: Any = None
            if isinstance(values, dict):
                counts = values.get("counts")
            if isinstance(counts, dict):
                for sequence in counts.values():
                    if isinstance(sequence, list):
                        nonempty += sum(1 for count in sequence if float(count or 0) > 0)
            elif isinstance(counts, list):
                nonempty += sum(1 for count in counts if float(count or 0) > 0)
            if isinstance(counts, (dict, list)) and nonempty <= 1:
                findings.append(
                    _finding(
                        FIGURE_DEGENERATE,
                        f"{filename}: histogram has {nonempty} populated bar(s); a "
                        "one-bar histogram is not a distribution",
                        page=None,
                    )
                )
        legend_entries = _legend_entry_count(sidecar)
        if legend_entries > _MAX_LEGEND_ENTRIES:
            findings.append(
                _finding(
                    FIGURE_LEGEND_TOO_LONG,
                    f"{filename}: legend has {legend_entries} entries; the APA limit is "
                    f"{_MAX_LEGEND_ENTRIES}. Label lines directly or move models to the appendix",
                    page=None,
                )
            )

    seen_titles: dict[str, list[str]] = {}
    for sidecar in sidecars:
        filename = os.path.basename(str(sidecar.get("file") or ""))
        key = _title_key(
            sidecar.get("apa_title")
            or sidecar.get("title")
            or sidecar.get("caption_plain")
            or sidecar.get("caption")
        )
        if key and filename:
            seen_titles.setdefault(key, []).append(filename)
    for _key, files in seen_titles.items():
        if len(files) > 1:
            findings.append(
                _finding(
                    FIGURE_DUPLICATE,
                    "two figures carry the same APA title: " + ", ".join(sorted(files)),
                    page=None,
                )
            )

    seen_captions: dict[str, list[int]] = {}
    for caption in captions:
        key = _title_key(caption.get("title"))
        if key:
            seen_captions.setdefault(key, []).append(int(caption["page"]))
    for _key, pages in seen_captions.items():
        if len(pages) > 1:
            findings.append(
                _finding(
                    FIGURE_DUPLICATE,
                    "two figure captions are identical (pages "
                    + ", ".join(str(page) for page in sorted(pages))
                    + ")",
                    page=sorted(pages)[0],
                )
            )
    return findings


# ---------------------------------------------------------------------------
# Check 8: required displays present (required_display_missing)
# ---------------------------------------------------------------------------
#
# Phase 1h section 3: ONE producer for this fact and for every count of it
# (run_status, finalize, the smoke gate).  The 1g check read the MODEL's
# tables_generated list first, so a cell whose model wrote a single CSV table
# counted all four tables it really placed as missing (J1), and a sidecar or a
# manifest entry counted as a figure even when no float or PDF existed (J19).
#
# A display is present only when the released artifacts prove it:
#   table  -- tables/<id>.tex exists, paper.tex carries its float and its
#             \label{tab:<id>}, and the released PDF prints its title;
#   figure -- paper.tex places its float (\includegraphics of the graphic) and
#             carries \label{fig:<id>}, the image file exists, and the released
#             PDF prints its title.
# results.json, its tables_generated/figures_generated lists and the sidecars
# are never presence evidence.


def _read_text_file(path: str) -> str:
    try:
        with open(path, encoding="utf-8", errors="replace") as handle:
            return handle.read()
    except OSError:
        return ""


def _display_plain(value: Any) -> str:
    return " ".join(re.sub(r"[^a-z0-9]+", " ", str(value or "").lower()).split())


def _display_titles(entry: Mapping[str, Any], output_dir: str) -> list[str]:
    """Plain-text title candidates the assembler may print for one display."""
    display_id = str(entry.get("id") or "")
    kind = "figure" if str(entry.get("kind") or "").lower() == "figure" else "table"
    raw: list[Any] = [entry.get("title")]
    if kind == "table":
        record = _read_json(os.path.join(output_dir, "tables", display_id + ".json"))
        if isinstance(record, dict):
            raw.extend([record.get("title"), record.get("caption"), record.get("apa_title")])
    else:
        sidecar_name = os.path.basename(
            str(entry.get("sidecar") or os.path.join("", "fig_" + display_id + ".json"))
        )
        record = _read_json(os.path.join(output_dir, sidecar_name))
        if isinstance(record, dict):
            raw.extend(
                [
                    record.get("apa_title"),
                    record.get("caption_plain"),
                    record.get("caption"),
                    record.get("title"),
                ]
            )
    titles: list[str] = []
    for value in raw:
        plain = _display_plain(value)
        if len(plain) >= 8 and plain not in titles:
            titles.append(plain)
    return titles


def _pdf_text_for_display(pdf_path: Optional[str]) -> str:
    if not pdf_path or not os.path.isfile(pdf_path):
        return ""
    try:
        fitz = _load_fitz()
    except FigureCheckError:
        return ""
    try:
        document = fitz.open(pdf_path)
    except Exception:  # noqa: BLE001 - an unreadable PDF proves no display
        return ""
    try:
        return "\n".join(page.get_text("text") for page in document)
    except Exception:  # noqa: BLE001 - text extraction failure proves nothing
        return ""
    finally:
        document.close()


def _image_path(output_dir: str, graphic: str) -> Optional[str]:
    name = os.path.basename(str(graphic or "").strip())
    if not name:
        return None
    for directory in (output_dir, os.path.join(output_dir, "figures")):
        candidate = os.path.join(directory, name)
        if os.path.isfile(candidate):
            return candidate
    return None


def _display_availability(
    spec: Mapping[str, Any], output_dir: str
) -> dict[str, Any]:
    """The builder-side availability predicate (figure_contract.display_availability).

    Phase 1h section 3 / H12: the retry path and the release path consume the
    same availability predicate. The release-grade wrapper below still decides
    presence from the released artifacts; this record explains missing rows
    and is reported beside the fact.
    """
    try:
        from .figure_contract import display_availability
    except ImportError:  # pragma: no cover - flat import path for scripts
        try:
            from figure_contract import display_availability  # type: ignore[no-redef]
        except ImportError:
            return {}
    results = _read_json(os.path.join(output_dir, "results.json")) or {}
    data_report = _read_json(os.path.join(output_dir, "data_report.json")) or {}
    try:
        payload = display_availability(
            dict(spec), results, output_dir, data_report or None
        )
    except Exception:  # noqa: BLE001 - availability explains, it does not decide
        return {}
    return payload if isinstance(payload, dict) else {}


def required_display_status(
    run_dir: str,
    spec: Optional[Mapping[str, Any]],
    pdf_path: Optional[str] = None,
) -> dict[str, Any]:
    """The one required-display producer: (required, present, missing) by id.

    Returns {"required": [ids], "present": [ids], "missing": [{id, kind,
    reason}], "pdf": path|None, "source": "spec"|"default_plan"}.  The missing
    rows are the fail-closed fact's units; every count of the fact must be
    len(missing) or this list, never a placement/sidecar list.
    """
    if not isinstance(spec, Mapping) or not spec:
        return {"required": [], "present": [], "missing": [], "pdf": None, "source": "none"}
    try:
        from .figure_contract import required_displays_for
    except ImportError:  # pragma: no cover - flat import path for scripts
        try:
            from figure_contract import required_displays_for  # type: ignore[no-redef]
        except ImportError:
            return {"required": [], "present": [], "missing": [], "pdf": None, "source": "unavailable"}
    output_dir = _output_dir(str(run_dir))
    try:
        from .itr_contract import contract_not_estimable
    except ImportError:  # pragma: no cover - flat import path for scripts
        try:
            from itr_contract import contract_not_estimable  # type: ignore[no-redef]
        except ImportError:
            contract_not_estimable = None  # type: ignore[assignment]
    results = _read_json(os.path.join(output_dir, "results.json")) or {}
    not_estimable_status = (
        contract_not_estimable(results) if callable(contract_not_estimable) else {}
    )
    tex = _read_text_file(os.path.join(output_dir, "paper.tex"))
    pdf = _find_pdf(str(run_dir), pdf_path)
    pdf_text = _display_plain(_pdf_text_for_display(pdf))
    required: list[str] = []
    present: list[str] = []
    missing: list[dict[str, Any]] = []
    not_estimable: list[dict[str, Any]] = []
    availability = _display_availability(spec, output_dir)
    has_spec_plan = isinstance(spec.get("required_displays"), list) and bool(spec.get("required_displays"))
    for entry in required_displays_for(dict(spec)):
        if not isinstance(entry, Mapping) or not bool(entry.get("required", True)):
            continue
        display_id = str(entry.get("id") or "").strip()
        if not display_id:
            continue
        kind = "figure" if str(entry.get("kind") or "").lower() == "figure" else "table"
        if display_id in not_estimable_status:
            # Round nine (N10 Part 3 item 3): the contract recorded the display
            # as not estimable; it is neither required to be placed nor missing.
            not_estimable.append(
                {"id": display_id, "kind": kind,
                 "reason": not_estimable_status[display_id]}
            )
            continue
        required.append(display_id)
        reasons: list[str] = []
        if not pdf_text:
            reasons.append("no released PDF text to show it")
        label = "\\label{" + ("fig" if kind == "figure" else "tab") + ":" + display_id + "}"
        if label not in tex:
            reasons.append("no " + ("figure" if kind == "figure" else "table") + " float label in paper.tex")
        if kind == "table":
            file_name = os.path.basename(str(entry.get("file") or ("tables/" + display_id + ".tex")))
            if not os.path.isfile(os.path.join(output_dir, "tables", file_name)):
                reasons.append("tables/" + file_name + " is missing")
        else:
            graphic = os.path.basename(str(entry.get("graphic") or (display_id + ".pdf")))
            tex_has_graphic = False
            for match in _INCLUDEGRAPHICS.finditer(tex):
                if os.path.basename(match.group(1).strip()) == graphic:
                    tex_has_graphic = True
                    break
            if not tex_has_graphic:
                reasons.append("no \\includegraphics{" + graphic + "} in paper.tex")
            if _image_path(output_dir, graphic) is None:
                reasons.append(graphic + " is missing on disk")
        titles = _display_titles(entry, output_dir)
        if pdf_text and titles and not any(title in pdf_text for title in titles):
            reasons.append("the released PDF does not show its title")
        builder = availability.get(display_id) if isinstance(availability, dict) else None
        if isinstance(builder, dict) and builder.get("available") is False:
            builder_reason = str(builder.get("reason") or builder.get("build_reason") or "")
            if builder_reason:
                reasons.append("builder predicate: " + builder_reason)
        if reasons:
            missing.append({"id": display_id, "kind": kind, "reason": "; ".join(reasons)})
        else:
            present.append(display_id)
    return {
        "required": required,
        "present": present,
        "missing": missing,
        "not_estimable": not_estimable,
        "pdf": pdf,
        "source": "spec" if has_spec_plan else "default_plan",
        "availability": availability,
    }


def _required_display_findings(
    run_dir: str,
    spec: Optional[dict[str, Any]],
    sidecars: Optional[Sequence[dict[str, Any]]] = None,
    results: Optional[dict[str, Any]] = None,
) -> list[dict[str, Any]]:
    status = required_display_status(run_dir, spec)
    return [
        _finding(
            REQUIRED_DISPLAY_MISSING,
            "required " + str(row["kind"]) + " display " + repr(str(row["id"]))
            + " is absent (" + str(row["reason"]) + ")",
            page=None,
        )
        for row in status["missing"]
    ]


# ---------------------------------------------------------------------------
# Phase 1f section 4.3 / 4.4: caption-encoding mismatch, label collisions,
# blank figure pages
# ---------------------------------------------------------------------------


def _plot_helpers_module() -> Any:
    try:
        from . import plot_helpers as helpers
    except ImportError:  # pragma: no cover - flat import path for scripts
        try:
            import plot_helpers as helpers  # type: ignore[no-redef]
        except ImportError:
            return None
    return helpers


def _sidecar_encodings(sidecar: dict[str, Any]) -> Optional[dict[str, Any]]:
    """The canonical encodings record, or a legacy-inferred equivalent."""
    helpers = _plot_helpers_module()
    if helpers is None:
        return None
    canonical = sidecar.get("encodings_v2")
    if isinstance(canonical, dict) and canonical.get("schema"):
        return canonical
    return helpers.infer_encodings_from_sidecar(sidecar)


def _caption_encoding_findings(
    sidecars: Sequence[dict[str, Any]],
    captions: Sequence[dict[str, Any]] = (),
    spec: Optional[dict[str, Any]] = None,
) -> list[dict[str, Any]]:
    """4.3: a title/note may name only elements the sidecar records as drawn.

    The caption typeset in the PDF is audited too (not just the sidecar's own
    title): an assembly or plan override that claims an element the sidecar
    does not record is exactly the defect this fact exists to catch.
    """
    helpers = _plot_helpers_module()
    if helpers is None:
        return []
    caption_titles = [
        (str(caption.get("title") or ""), caption) for caption in captions
    ]
    # The spec is accepted for callers that know it, but the pairing is by
    # title only (see below).
    findings: list[dict[str, Any]] = []
    for sidecar in sidecars:
        if not isinstance(sidecar, dict) or sidecar.get("recorded") is not True:
            continue
        title = str(sidecar.get("apa_title") or sidecar.get("title") or "")
        note = str(sidecar.get("note") or "")
        if not title and not note:
            continue
        encodings = _sidecar_encodings(sidecar)
        if not encodings:
            continue
        # Match by title, never by figure number: the plan order and the PDF's
        # first-mention order can differ, and a wrong pairing would manufacture
        # a mismatch that does not exist (measured, then removed).
        title_key = _title_key(title)
        if title_key:
            for caption_title, _caption in caption_titles:
                candidate_key = _title_key(caption_title)
                if not candidate_key:
                    continue
                if (
                    candidate_key == title_key
                    or candidate_key in title_key
                    or title_key in candidate_key
                ):
                    title = caption_title
                    break
        problems = helpers.caption_encoding_mismatches(title, note, encodings)
        if not problems:
            continue
        display_id = str(sidecar.get("id") or os.path.splitext(str(sidecar.get("file") or ""))[0])
        findings.append(
            _finding(
                FIGURE_CAPTION_ENCODING_MISMATCH,
                f"figure {display_id!r}: " + "; ".join(problems),
                page=None,
                # Phase 1f: promoted to approved fail-closed after the Q27
                # measurements; the finding is an observation about the drawn
                # caption, so it now blocks.
                fail_closed=True,
            )
        )
    return findings


def _text_overlap_findings(
    pages_lines: Sequence[Sequence[dict[str, Any]]],
    content_by_page: Sequence[Sequence[tuple[float, float, float, float]]],
) -> list[dict[str, Any]]:
    """4.4: deterministic PDF-level label-collision audit for figures.

    Two figure labels whose text boxes overlap by more than a third of the
    smaller box are a collision; a label crossed by a short stroked path (a
    line or marker inside the figure) is a collision too. Full-width bboxes
    (whole curves, axes frames) are deliberately ignored because they enclose
    legitimate labels.
    """
    findings: list[dict[str, Any]] = []
    for page_index, (lines, rects) in enumerate(zip(pages_lines, content_by_page), start=1):
        if not rects:
            continue
        labels: list[tuple[str, tuple[float, float, float, float]]] = []
        seen_labels: set[tuple[str, tuple[int, int, int, int]]] = set()
        for line in lines:
            box = line.get("bbox")
            if not box:
                continue
            center_x = (box[0] + box[2]) / 2.0
            center_y = (box[1] + box[3]) / 2.0
            inside = any(
                rect[0] <= center_x <= rect[2] and rect[1] <= center_y <= rect[3]
                for rect in rects
            )
            if not inside:
                continue
            # A vector figure can emit the same glyph run twice (matplotlib
            # clipping groups); identical text at the identical box is one
            # label, not a collision.
            key = (
                _normalise(line.get("text")),
                tuple(int(round(value)) for value in box),
            )
            if key in seen_labels:
                continue
            seen_labels.add(key)
            labels.append((_normalise(line.get("text")), box))
        for first in range(len(labels)):
            for second in range(first + 1, len(labels)):
                first_text, a = labels[first]
                second_text, b = labels[second]
                if first_text and first_text == second_text:
                    continue
                width = min(a[2] - a[0], b[2] - b[0])
                height = min(a[3] - a[1], b[3] - b[1])
                if width <= 0 or height <= 0:
                    continue
                overlap_width = min(a[2], b[2]) - max(a[0], b[0])
                overlap_height = min(a[3], b[3]) - max(a[1], b[1])
                if overlap_width <= 0 or overlap_height <= 0:
                    continue
                ratio = (overlap_width * overlap_height) / (width * height)
                if ratio > 0.34:
                    findings.append(
                        _finding(
                            FIGURE_LABEL_COLLISION,
                            "two labels on figure page " + str(page_index) + " overlap",
                            page=page_index,
                            fail_closed=False,
                        )
                    )
                    break
            else:
                continue
            break
    return findings


def _label_collision_findings(sidecars: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """4.4: the helper's recorded collision audit is authoritative for 1f figures."""
    findings: list[dict[str, Any]] = []
    for sidecar in sidecars:
        if not isinstance(sidecar, dict) or sidecar.get("recorded") is not True:
            continue
        audit = sidecar.get("collision_audit")
        if not isinstance(audit, dict) or not audit.get("checked"):
            continue
        collisions = audit.get("collisions") or []
        if not collisions:
            continue
        display_id = str(sidecar.get("id") or os.path.splitext(str(sidecar.get("file") or ""))[0])
        described = "; ".join(
            str(item.get("element"))
            + " on "
            + str(item.get("against") or item.get("text") or "data")
            for item in collisions[:3]
            if isinstance(item, dict)
        )
        findings.append(
            _finding(
                FIGURE_LABEL_COLLISION,
                f"figure {display_id!r}: " + (described or "a label collides with drawn data"),
                page=None,
                fail_closed=False,
            )
        )
    return findings


_BLANK_PAGE_THRESHOLD = 0.40


def _blank_figure_page_findings(
    pages: Sequence[Any],
    pages_lines: Sequence[Sequence[dict[str, Any]]],
    captions: Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    """4.4: report every page that has a figure and is more than 40% blank."""
    findings: list[dict[str, Any]] = []
    caption_pages = {int(caption["page"]) for caption in captions}
    for page_index, (page, lines) in enumerate(zip(pages, pages_lines), start=1):
        if page_index not in caption_pages:
            continue
        try:
            pixmap = page.get_pixmap(dpi=60)
        except Exception:  # noqa: BLE001
            continue
        try:
            samples = pixmap.samples
            width, height = pixmap.width, pixmap.height
            if not samples or width <= 0 or height <= 0:
                continue
            stride = pixmap.stride
            ink = 0
            for y in range(height):
                row = samples[y * stride:(y * stride) + width]
                ink += sum(1 for value in row if value < 240)
            blank = 1.0 - (ink / float(width * height))
        except Exception:  # noqa: BLE001
            continue
        if blank > _BLANK_PAGE_THRESHOLD:
            findings.append(
                _finding(
                    FIGURE_BLANK_PAGE,
                    "figure page is "
                    + str(round(blank * 100))
                    + "% blank (over the 40% limit)",
                    page=page_index,
                    fail_closed=False,
                )
            )
    return findings



def figure_label_collision_report(pdf_path: str) -> list[dict[str, Any]]:
    """4.4 REPORT: text-layer label overlaps on figure pages (manual triage).

    Not a release fact: text printed under an opaque node box is invisible but
    overlaps at the text layer. The fail-closed figure_label_collision fact is
    the helper's recorded collision audit (_label_collision_findings).
    """
    fitz = _load_fitz()
    document = fitz.open(str(pdf_path))
    try:
        pages = list(document)
        pages_lines = [_page_lines(page) for page in pages]
        content_by_page = [_figure_clusters(page, lines) for page, lines in zip(pages, pages_lines)]
        return _text_overlap_findings(pages_lines, content_by_page)
    finally:
        document.close()


def blank_figure_pages(pdf_path: str) -> list[dict[str, Any]]:
    """4.4 placement report: every figure page more than 40% blank.

    This is a REPORT, not a release fact (a deliberately sparse key-result
    figure can be legitimate). The audit and gallery scripts call it; the
    checks battery does not block on it.
    """
    fitz = _load_fitz()
    document = fitz.open(str(pdf_path))
    try:
        pages = list(document)
        pages_lines = [_page_lines(page) for page in pages]
        content_by_page = [_figure_clusters(page, lines) for page, lines in zip(pages, pages_lines)]
        text_block = _text_block(pages_lines, pages[0].rect) if pages else None
        captions = _caption_records(
            pages_lines,
            content_by_page,
            left_margin=text_block[0] if text_block else 72.0,
        )
        return _blank_figure_page_findings(pages, pages_lines, captions)
    finally:
        document.close()


# ---------------------------------------------------------------------------
# The public entry point
# ---------------------------------------------------------------------------


def run_figure_checks(
    run_dir: str,
    spec: Optional[dict[str, Any]] = None,
    pdf_path: Optional[str] = None,
) -> list[dict[str, Any]]:
    """Run every section 3.5 PDF-level figure check for one run.

    Parameters
    ----------
    run_dir:
        The run directory; figures, sidecars and results.json are read from
        run_dir/output when that nested directory exists, otherwise from
        run_dir itself.
    spec:
        The locked spec, used for required_display_missing. When omitted, the
        sidecar/PDF checks still run.
    pdf_path:
        Explicit final PDF. When omitted, paper.pdf then
        paper_draft_unresolved.pdf are looked up in run_dir and run_dir/output.

    Returns
    -------
    list of {code, detail, page, fail_closed, fact}, sorted by page then code.
    Empty when there is nothing to check; the sidecar and required-display
    checks still run when the PDF is absent.
    """
    run_dir = str(run_dir)
    output_dir = _output_dir(run_dir)
    sidecars = _load_sidecars(output_dir)
    results = _read_json(os.path.join(output_dir, "results.json"))
    required_ids: list[str] = []
    if isinstance(spec, dict):
        try:
            from .figure_contract import required_display_ids
        except ImportError:  # pragma: no cover - flat import path for scripts
            try:
                from figure_contract import required_display_ids  # type: ignore[no-redef]
            except ImportError:
                required_display_ids = None  # type: ignore[assignment]
        if required_display_ids is not None:
            try:
                required_ids = [str(item) for item in required_display_ids(spec)]
            except (TypeError, ValueError):
                required_ids = []
        if required_ids:
            try:
                from .itr_contract import contract_not_estimable as _cne_fc
            except ImportError:  # pragma: no cover
                try:
                    from itr_contract import contract_not_estimable as _cne_fc  # type: ignore[no-redef]
                except ImportError:
                    _cne_fc = None  # type: ignore[assignment]
            if callable(_cne_fc):
                _fc_results = _read_json(os.path.join(output_dir, "results.json")) or {}
                _ne_set = set(_cne_fc(_fc_results))
                if _ne_set:
                    required_ids = [item for item in required_ids if item not in _ne_set]
    findings: list[dict[str, Any]] = []
    captions: list[dict[str, Any]] = []
    placed_graphics = _placed_graphics(run_dir, output_dir)

    pdf = _find_pdf(run_dir, pdf_path)
    if pdf:
        fitz = _load_fitz()
        try:
            document = fitz.open(pdf)
        except Exception as exc:  # noqa: BLE001 - a broken PDF must not crash VERIFYING
            findings.append(
                _finding(
                    FIGURE_NOT_RENDERED,
                    f"the final PDF could not be opened: {exc}",
                    page=None,
                )
            )
            document = None
        if document is not None:
            try:
                pages = list(document)
                pages_lines = [_page_lines(page) for page in pages]
                content_by_page = [
                    _figure_clusters(page, lines) for page, lines in zip(pages, pages_lines)
                ]
                text_block = _text_block(pages_lines, pages[0].rect) if pages else None
                captions = _caption_records(
                    pages_lines,
                    content_by_page,
                    left_margin=text_block[0] if text_block else 72.0,
                )
                if text_block is not None:
                    findings.extend(
                        _rendered_findings(pages, pages_lines, captions, text_block)
                    )
                findings.extend(_figure_span_findings(pages, pages_lines, captions))
                findings.extend(_numbering_findings(pages_lines, captions))
                findings.extend(
                    _degenerate_findings(sidecars, captions, required_ids, placed_graphics)
                )
                # NOTE (4.4): the PDF-level text-overlap scan is a REPORT, not a
                # release fact. At the text layer it cannot tell a real collision
                # from text printed under an opaque box (the ITR policy tree
                # overprints leaf labels), so figure_label_collision is produced
                # by the helper's recorded collision audit only. The PDF scan is
                # exposed below for the display audit/gallery to list and label.

            finally:
                document.close()

    findings.extend(_metadata_findings(sidecars, captions, required_ids))
    findings.extend(_caption_encoding_findings(sidecars, captions, spec))
    findings.extend(_label_collision_findings(sidecars))
    if not pdf:
        findings.extend(_metadata_findings(sidecars, captions, required_ids))
    findings.extend(_required_display_findings(run_dir, spec, sidecars, results))

    deduped: list[dict[str, Any]] = []
    seen: set[tuple[str, str, Optional[int]]] = set()
    for finding in findings:
        key = (finding["code"], finding["detail"], finding.get("page"))
        if key in seen:
            continue
        seen.add(key)
        deduped.append(finding)
    deduped.sort(key=lambda finding: (finding.get("page") or 0, finding["code"]))
    return deduped


def summarise_findings(findings: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Counts per code plus the fail-closed totals, for run_status.json."""
    counts: dict[str, int] = {}
    fail_closed = 0
    for finding in findings:
        code = str(finding.get("code") or "")
        counts[code] = counts.get(code, 0) + 1
        if finding.get("fail_closed"):
            fail_closed += 1
    return {
        "n_findings": len(findings),
        "counts": counts,
        "fail_closed": fail_closed,
        "ok": not any(finding.get("fail_closed") for finding in findings),
    }



# ---------------------------------------------------------------------------
# Phase 1g: the final release battery's figure producer
# ---------------------------------------------------------------------------
#: Section 4.2: a figure placed in the paper whose helper did not record a
#: completed collision audit.
FIGURE_AUDIT_INCOMPLETE = "figure_audit_incomplete"
#: Section 4.4: a drawn threshold that differs from the stated rule.
THRESHOLD_MISMATCH = "threshold_mismatch"
#: Section 4.1: a helper hint asserted an element the artists did not draw; the
#: record keeps the artists' fact and this finding reports the disagreement.
FIGURE_ENCODING_CONFLICT = "figure_encoding_conflict"
FIGURE_CAPTION_MISMATCH = "figure_caption_mismatch"

#: The Q27 codes and figure_label_collision stay on this module's PDF-level
#: checks (run_figure_checks); the release battery producer below reuses the
#: sidecar-recorded audit and adds the caption/threshold checks that read the
#: released tex/sidecars.  identifier_in_display and display_claim_false are
#: owned by the tables producer (Lead's ownership split, 2026-11-04), so this
#: producer never emits them.

_INCLUDEGRAPHICS = re.compile(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}")
_MODEL_CLAUSE = re.compile(r"Model:\s*([^;]+)")
#: Placement, not a title, decides whether the reader can see a figure
#: (section 4.2 / J25): the old figure_duplicate count filtered sidecars by
#: APA title, so a placed figure whose title drifted was invisible to the
#: check (and unplaced legacy sidecars could count as duplicates).
_TEX_INCLUDEGRAPHICS = re.compile(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}")


def _placed_graphics(run_dir: str, output_dir: str) -> set[str]:
    """Graphic basenames the final paper places (paper.tex, never a model field)."""
    for candidate in (
        os.path.join(output_dir, "paper.tex"),
        os.path.join(run_dir, "paper.tex"),
    ):
        try:
            with open(candidate, encoding="utf-8") as handle:
                text = handle.read()
        except OSError:
            continue
        return {
            os.path.basename(str(match).strip())
            for match in _TEX_INCLUDEGRAPHICS.findall(text)
            if str(match).strip()
        }
    return set()


def _release_finding(
    code: str,
    severity: str,
    message: str,
    *,
    where: str = "",
    snippet: str = "",
) -> dict[str, Any]:
    """One finding in the Lead's collector contract shape."""
    return {
        "code": code,
        "severity": severity,
        "message": str(message),
        "where": str(where),
        "snippet": _snippet(snippet, 240),
        "source": "figure_checks",
    }


def _placed_figure_names(tex: str) -> set[str]:
    return {
        os.path.basename(str(match).strip())
        for match in _INCLUDEGRAPHICS.findall(str(tex or ""))
        if str(match).strip()
    }


def _release_sidecars(output_dir: str) -> list[dict[str, Any]]:
    sidecars = _load_sidecars(output_dir)
    extra = os.path.join(output_dir, "figures")
    if os.path.isdir(extra):
        sidecars.extend(_load_sidecars(extra))
    return sidecars


def _is_dif_sidecar(sidecar: Mapping[str, Any]) -> bool:
    """True for a DIF display: only its thresholds are the McFadden rule's."""
    kind = str(sidecar.get("kind") or "").strip().lower()
    if kind == "dif":
        return True
    estimand = _normalise(sidecar.get("estimand") or "").lower()
    # "difference" is not DIF: match the estimator vocabulary exactly.
    return estimand in ("dif_effect_size", "dif") or "differential item" in estimand


def _drawn_thresholds(sidecar: Mapping[str, Any]) -> list[float]:
    """The threshold values the drawing records (artist record first)."""
    encodings = sidecar.get("encodings_v2")
    encodings = encodings if isinstance(encodings, Mapping) else {}
    values: list[float] = []
    for line in encodings.get("reference_lines") or ():
        if not isinstance(line, Mapping):
            continue
        role = str(line.get("role") or "").lower()
        value = line.get("value")
        if value is not None and ("threshold" in role or "flag" in role):
            try:
                values.append(round(float(value), 9))
            except (TypeError, ValueError):
                continue
    if not values:
        for raw in encodings.get("thresholds") or ():
            try:
                values.append(round(float(raw), 9))
            except (TypeError, ValueError):
                continue
    if not values:
        legacy = sidecar.get("values") if isinstance(sidecar.get("values"), Mapping) else {}
        for raw in legacy.get("thresholds") or ():
            try:
                values.append(round(float(raw), 9))
            except (TypeError, ValueError):
                continue
    return sorted(set(values))


def _statement_strings(payload: Any, *, depth: int = 0) -> list[str]:
    """Every human-readable string in a nested spec/registry payload."""
    if depth > 6:
        return []
    if isinstance(payload, str):
        return [payload]
    if isinstance(payload, Mapping):
        values: list[str] = []
        for key, item in payload.items():
            if str(key).startswith("_") or str(key).endswith("_sha256"):
                continue
            values.extend(_statement_strings(item, depth=depth + 1))
        return values
    if isinstance(payload, (list, tuple)):
        values = []
        for item in payload:
            values.extend(_statement_strings(item, depth=depth + 1))
        return values
    return []


_FLOAT_RE = re.compile(r"(?:>=|≥|at least)\s*(\.\d+|\d+(?:\.\d+)?)")


def _spec_stated_thresholds(spec: Optional[Mapping[str, Any]]) -> list[float]:
    """The DIF threshold values a spec states in its own rule sentence."""
    if not isinstance(spec, Mapping):
        return []
    stated: set[float] = set()
    for text in _statement_strings(spec):
        for sentence in re.split(r"(?<=[.;])\s+", str(text)):
            lowered = sentence.lower()
            start: Optional[int] = None
            for token in ("mcfadden", "delta-r2", "delta r2", "delta-r^2"):
                index = lowered.find(token)
                if index >= 0 and (start is None or index < start):
                    start = index
            if start is None:
                continue
            # Read only the clause FROM the McFadden mention onward: a
            # research question may state CFI >= .95 before it names DIF.
            tail = lowered[start:]
            # The DIF rule can share a sentence with the CFA fit band
            # ("... McFadden Delta-R2 >= .02) and the fit band (CFI/TLI >= .95
            # adequate >= .90)").  Read only the DIF-rule clause, so the fit
            # thresholds are not misread as DIF thresholds (round-5 batch
            # psy_els r2 false positive: spec stated [0.02, 0.9, 0.95]).
            clause_stops = [
                index
                for index in (
                    tail.find(")"),
                    tail.find(" and the fit"),
                    tail.find("fit band"),
                    tail.find("cfi"),
                    tail.find("tli"),
                )
                if index > 0
            ]
            if clause_stops:
                tail = tail[: min(clause_stops)]
            for match in _FLOAT_RE.finditer(tail):
                try:
                    stated.add(round(float(match.group(1)), 9))
                except (TypeError, ValueError):
                    continue
            for match in re.finditer(r"(\.\d+)\s*(?:=|is)?\s*large", tail):
                try:
                    stated.add(round(float(match.group(1)), 9))
                except (TypeError, ValueError):
                    continue
    return sorted(stated)


def _regime_thresholds() -> list[float]:
    helpers = _plot_helpers_module()
    rule = getattr(helpers, "DIF_DECISION_RULE", None) if helpers is not None else None
    if not isinstance(rule, Mapping):
        return []
    values: list[float] = []
    for raw in rule.get("thresholds") or ():
        try:
            values.append(round(float(raw), 9))
        except (TypeError, ValueError):
            continue
    return sorted(set(values))


def _partition_size(data_report: Mapping[str, Any], partition: Any) -> Optional[int]:
    key = str(partition or "").strip().lower()
    if key in ("test", "test split", "held-out test split", "held out test split"):
        candidates = ("n_test",)
    elif key in ("train", "train split", "training", "training sample"):
        candidates = ("n_train",)
    else:
        candidates = ("analytic_n",)
    for name in candidates:
        value = data_report.get(name)
        if (
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and value > 0
        ):
            return int(value)
    return None


def _caption_mismatch_findings(
    sidecar: Mapping[str, Any],
    *,
    results: Mapping[str, Any],
    data_report: Mapping[str, Any],
) -> list[dict[str, Any]]:
    """Section 4.5 caption claims, as a MEASUREMENT helper only.

    The figure_caption_mismatch release fact keeps its existing producer
    (finalize's figure-contract path); the release battery does not re-emit it.
    This function is used by the evidence scripts and by tests to measure the
    caption defects on the released artifacts (n is not the partition's n, the
    Model: clause does not name every drawn model, a policy-tree note promises
    values the leaves never record).
    """
    findings: list[dict[str, Any]] = []
    display_id = str(sidecar.get("id") or sidecar.get("sidecar") or "figure")
    note = str(sidecar.get("note") or "")
    values = sidecar.get("values") if isinstance(sidecar.get("values"), Mapping) else {}
    recorded_n = sidecar.get("n")
    partition = str(sidecar.get("partition") or "").strip().lower()
    full_n = _partition_size(data_report, "full")
    partition_n = _partition_size(data_report, sidecar.get("partition"))
    # I18: the caption gave the FULL analytic n beside a partition label
    # ("evaluation sample (test) (n = 17,335)" when the test split is 3,397).
    # A figure that plots a subset of the analytic sample (e.g. the students
    # who answered every item) records that subset's n honestly; only the
    # full-sample n under a test/train label is the caption defect.
    wrong_partition_n: Optional[int] = None
    recorded_is_number = isinstance(recorded_n, (int, float)) and not isinstance(
        recorded_n, bool
    )
    if recorded_is_number and full_n and int(recorded_n) == full_n:
        if partition in ("test", "test split", "held-out test split", "held out test split"):
            if partition_n is None or partition_n != full_n:
                wrong_partition_n = partition_n
        elif partition in ("train", "train split", "training", "training sample"):
            if partition_n is None or partition_n != full_n:
                wrong_partition_n = partition_n
    if wrong_partition_n is not None or (
        recorded_is_number
        and full_n
        and int(recorded_n) == full_n
        and partition in ("test", "test split", "held-out test split", "train", "train split")
        and not partition_n
    ):
        findings.append(
            _release_finding(
                FIGURE_CAPTION_MISMATCH,
                "major",
                "figure "
                + repr(display_id)
                + " records the full analytic n = "
                + format(int(recorded_n), ",")
                + " but plots the "
                + str(sidecar.get("partition") or "full")
                + " partition"
                + (
                    ", whose n is " + format(int(wrong_partition_n), ",")
                    if wrong_partition_n
                    else ""
                ),
                where=str(sidecar.get("sidecar") or display_id),
                snippet=note,
            )
        )
    # -- a policy tree's note may promise only what its leaves record (4.3) --
    if str(sidecar.get("kind") or "") == "policy_tree":
        leaves: list[Mapping[str, Any]] = []

        def _collect_leaves(node: Any) -> None:
            if not isinstance(node, Mapping):
                return
            if node.get("leaf"):
                leaves.append(node)
                return
            _collect_leaves(node.get("left"))
            _collect_leaves(node.get("right"))

        _collect_leaves(values)
        has_value = any(leaf.get("value") is not None for leaf in leaves)
        has_n = any(leaf.get("n") is not None for leaf in leaves)
        lowered_note = note.lower()
        if "estimated value" in lowered_note and not has_value:
            findings.append(
                _release_finding(
                    FIGURE_CAPTION_MISMATCH,
                    "major",
                    "figure "
                    + repr(display_id)
                    + " promises the leaves' estimated value but the recorded rule "
                    "gives no leaf a value",
                    where=str(sidecar.get("sidecar") or display_id),
                    snippet=note,
                )
            )
        if "its n" in lowered_note and not has_n:
            findings.append(
                _release_finding(
                    FIGURE_CAPTION_MISMATCH,
                    "major",
                    "figure "
                    + repr(display_id)
                    + " promises the leaves' n but the recorded rule gives no leaf an n",
                    where=str(sidecar.get("sidecar") or display_id),
                    snippet=note,
                )
            )
    shown_models = values.get("models")
    if isinstance(shown_models, Mapping) and shown_models:
        match = _MODEL_CLAUSE.search(note)
        phrase = match.group(1).strip().lower() if match else ""
        missing = [
            str(name)
            for name in shown_models
            if str(name).strip() and str(name).strip().lower() not in phrase
        ]
        if missing:
            findings.append(
                _release_finding(
                    FIGURE_CAPTION_MISMATCH,
                    "major",
                    "figure "
                    + repr(display_id)
                    + ": the note's Model clause names "
                    + (repr(match.group(1).strip()) if match else "no model")
                    + " but the figure shows "
                    + ", ".join(str(name) for name in shown_models),
                    where=str(sidecar.get("sidecar") or display_id),
                    snippet=note,
                )
            )
    return findings


def _figure_audit_findings(
    sidecars: Sequence[Mapping[str, Any]],
    placed: set[str],
) -> list[dict[str, Any]]:
    """Section 4.2 only: a placed figure without a completed collision audit.

    figure_label_collision is NOT re-emitted here: the existing PDF-level path
    in this module (_label_collision_findings / run_figure_checks) already
    computes it, and each fact has exactly one producer (Lead's ruling,
    2026-11-04).
    """
    findings: list[dict[str, Any]] = []
    for sidecar in sidecars:
        if not isinstance(sidecar, Mapping):
            continue
        graphic = os.path.basename(str(sidecar.get("file") or ""))
        if placed and graphic not in placed:
            continue
        display_id = str(sidecar.get("id") or sidecar.get("sidecar") or graphic)
        audit = sidecar.get("collision_audit")
        if not isinstance(audit, Mapping) or audit.get("checked") is not True:
            findings.append(
                _release_finding(
                    FIGURE_AUDIT_INCOMPLETE,
                    "major",
                    "figure "
                    + repr(display_id)
                    + " was placed in the paper but its collision audit is not "
                    "recorded as completed",
                    where=str(sidecar.get("sidecar") or graphic),
                    snippet=json.dumps(audit or {}),
                )
            )
    return findings


def _description_claims_missing_element(conflict: Any) -> bool:
    """True when the helper's description asserts an element the artists lack.

    Phase 1i FP audit (four recorded r2 released papers): a recorded
    encodings-conflicts row comes in two directions and the release fact names
    one of them -- section 4.1 says a helper may add a DESCRIPTION, never a
    FACT, so only "description true, artist false" is the release-facing
    conflict. The other rows the r2 corpus carries are records of the
    superseded 1h artist detector:

    * x4college's r2 forest figure: the drawing's confidence intervals are
      horizontal, while the old detector recorded "vertical" from the
      perpendicular caps (its own docstring records the fix), so the
      orientation conflict is a recorder artifact;
    * x4college's r2 love figure: its 20 before/after connectors were counted
      as interval marks, so "artist true, description false" is the detector
      claiming an interval the drawing does not draw (the helper's description
      was right);

    both directions were fixed in the 1i artist detector
    (plot_helpers._artist_interval_marks). Emitting them as release facts would
    label two false positives produced by a known-superseded recorder.
    """
    if not isinstance(conflict, Mapping):
        return False
    field = str(conflict.get("field") or "")
    if field == "interval_marks":
        # The two audited false-positive classes are interval-mark records:
        # a "description true, artist false" record is the fact (paired's r2
        # calibration description asserted error bars the drawing does not
        # show); an orientation string or the reverse direction is the old
        # recorder reading, not a description asserting an element.
        description = conflict.get("description")
        artist = conflict.get("artist")
        if isinstance(description, bool) and isinstance(artist, bool):
            return description and not artist
        return False
    # Every other recorded conflict class already names the description's
    # claim (a reference line, band, series, facet, panel count, style or
    # smoothing the drawing does not show), and a fixture may carry only the
    # reason; keep them all.
    return True


def _encoding_conflict_findings(
    sidecars: Sequence[Mapping[str, Any]],
    placed: set[str],
) -> list[dict[str, Any]]:
    """Section 4.1: a helper description asserts an element the artists lack.

    Only the release-facing direction of a recorded conflict is emitted (see
    _description_claims_missing_element; Phase 1i FP audit).  A caption that
    names an undrawn element (figure_caption_encoding_mismatch) is still
    computed by the existing PDF-level path (_caption_encoding_findings) and is
    not re-emitted here: one producer per fact.
    """
    findings: list[dict[str, Any]] = []
    for sidecar in sidecars:
        if not isinstance(sidecar, Mapping) or sidecar.get("recorded") is not True:
            continue
        graphic = os.path.basename(str(sidecar.get("file") or ""))
        if placed and graphic not in placed:
            continue
        encodings = _sidecar_encodings(dict(sidecar))
        if not encodings:
            continue
        conflicts = encodings.get("conflicts") if isinstance(encodings, Mapping) else None
        if not isinstance(conflicts, list) or not conflicts:
            continue
        declared = [
            conflict
            for conflict in conflicts
            if _description_claims_missing_element(conflict)
        ]
        if not declared:
            continue
        display_id = str(sidecar.get("id") or sidecar.get("sidecar") or graphic)
        findings.append(
            _release_finding(
                FIGURE_ENCODING_CONFLICT,
                "major",
                "figure "
                + repr(display_id)
                + ": the helper's description asserts "
                + str(len(declared))
                + " element(s) the drawing does not show; the record keeps the artists'",
                where=str(sidecar.get("sidecar") or graphic),
                snippet=json.dumps(declared[:3]),
            )
        )
    return findings


def _threshold_findings(
    sidecars: Sequence[Mapping[str, Any]],
    placed: set[str],
    spec: Optional[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Section 4.4: the drawn thresholds are the stated rule's thresholds."""
    registry = _regime_thresholds()
    spec_stated = _spec_stated_thresholds(spec)
    findings: list[dict[str, Any]] = []
    # A spec may restate only part of the rule (often just the flagging
    # threshold); that is compatible.  Only a spec value that contradicts the
    # registry fires.
    conflicting = [
        value
        for value in spec_stated
        if not any(abs(value - expected) <= 1e-6 for expected in registry)
    ]
    if registry and conflicting:
        findings.append(
            _release_finding(
                THRESHOLD_MISMATCH,
                "error",
                "the spec states DIF thresholds "
                + ", ".join(str(value) for value in spec_stated)
                + " but the registry rule is "
                + ", ".join(str(value) for value in registry),
                where="research_spec.json",
                snippet="; ".join(str(value) for value in spec_stated),
            )
        )
    for sidecar in sidecars:
        if not isinstance(sidecar, Mapping) or sidecar.get("recorded") is not True:
            continue
        graphic = os.path.basename(str(sidecar.get("file") or ""))
        if placed and graphic not in placed:
            continue
        if not _is_dif_sidecar(sidecar):
            continue
        drawn = _drawn_thresholds(sidecar)
        if not drawn or not registry:
            continue
        missing = [
            value
            for value in drawn
            if not any(abs(value - expected) <= 1e-6 for expected in registry)
        ]
        if not missing:
            continue
        display_id = str(sidecar.get("id") or sidecar.get("sidecar") or graphic)
        findings.append(
            _release_finding(
                THRESHOLD_MISMATCH,
                "error",
                "figure "
                + repr(display_id)
                + " draws thresholds "
                + ", ".join(str(value) for value in drawn)
                + " but the stated rule's thresholds are "
                + ", ".join(str(value) for value in registry),
                where=str(sidecar.get("sidecar") or graphic),
                snippet=str(sidecar.get("note") or ""),
            )
        )
    return findings


def collect_release_figure_findings(
    *,
    output_dir: str,
    config: Optional[Mapping[str, Any]] = None,
    tex: str = "",
    results: Optional[Mapping[str, Any]] = None,
    spec: Optional[Mapping[str, Any]] = None,
) -> list[dict[str, Any]]:
    """Phase 1g final release battery: the figure facts the reader sees.

    Pure over the released artifacts in output_dir plus the final tex.  Returns
    findings in the release contract shape:
    {code, severity, message, where, snippet, source}.

    Codes produced here -- exactly the facts the existing release paths do not
    compute (one producer per fact, Lead's ruling 2026-11-04):
      figure_audit_incomplete   a placed figure without a completed audit (4.2)
      threshold_mismatch        a drawn threshold that is not the stated rule (4.4)
      figure_encoding_conflict  a helper description the artists contradict (4.1)

    Not emitted here, by design: figure_label_collision and
    figure_caption_encoding_mismatch (the PDF-level run_figure_checks path),
    figure_caption_mismatch (finalize's figure-contract path), the Q27 PDF-level
    codes, and figure_not_rendered/figure_metadata_missing/
    required_display_missing.  identifier_in_display and display_claim_false are
    owned by the tables producer.
    """
    if not isinstance(output_dir, str) or not output_dir:
        raise ValueError("collect_release_figure_findings needs an output_dir")
    resolved = _output_dir(output_dir)
    if not os.path.isdir(resolved):
        raise FileNotFoundError("figure checks: no run output directory at " + resolved)
    if config is not None and not isinstance(config, Mapping):
        raise TypeError("figure checks: config must be a mapping")
    results = results if isinstance(results, Mapping) else {}
    spec = spec if isinstance(spec, Mapping) else {}
    data_report = _read_json(os.path.join(resolved, "data_report.json"))
    data_report = data_report if isinstance(data_report, Mapping) else {}
    sidecars = _release_sidecars(resolved)
    placed = _placed_figure_names(tex)
    if not placed:
        placed = {
            os.path.basename(str(sidecar.get("file") or ""))
            for sidecar in sidecars
            if os.path.isfile(
                os.path.join(
                    resolved, os.path.basename(str(sidecar.get("file") or ""))
                )
            )
        }
    findings: list[dict[str, Any]] = []
    findings.extend(_figure_audit_findings(sidecars, placed))
    # A placed figure with no recorded sidecar has no audit at all.
    sidecar_graphics = {
        os.path.basename(str(sidecar.get("file") or ""))
        for sidecar in sidecars
        if isinstance(sidecar, Mapping)
    }
    for graphic in sorted(placed):
        if not graphic or graphic in sidecar_graphics:
            continue
        findings.append(
            _release_finding(
                FIGURE_AUDIT_INCOMPLETE,
                "major",
                "figure "
                + repr(os.path.splitext(graphic)[0])
                + " is placed in the paper with no recorded sidecar, so it has no "
                "completed collision audit",
                where=graphic,
                snippet="no fig_*.json sidecar records this graphic",
            )
        )
    findings.extend(_encoding_conflict_findings(sidecars, placed))
    findings.extend(_threshold_findings(sidecars, placed, spec))
    findings.sort(key=lambda item: (str(item.get("code")), str(item.get("where"))))
    return findings
