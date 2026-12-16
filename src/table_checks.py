# -*- coding: utf-8 -*-
r"""Phase 1g sections 3.1-3.6: the table and display page checks.

One producer owns five fail-closed (observed-first) facts, computed from the
released artifacts only:

  table_overflow        a table/figure float whose Overfull \hbox > 1pt comes
                        from it, or a table column header that is not in the
                        PDF text inside the float's box (a clipped column);
  table_text_mismatch   a formatted table value that is not in the PDF text in
                        the table's box, in render order, or a missing
                        empty-cell reason in the note;
  impossible_value      a value outside its kind's domain (percentage,
                        proportion, count, SD/SE, p, interval containment) or a
                        negative zero;
  identifier_in_display a raw code, a snake_case/dotted result key, a display
                        id written with spaces, or an I27 respelling in a
                        label, caption, note, tick label or legend (and in
                        \texttt{} prose);
  display_claim_false   a sentence in the final PDF saying a display is
                        missing / not generated / not estimable when the
                        display is placed and its caption is in the PDF.

The collectors are pure over (output_dir, config, tex, results, spec) and do
their own PDF/log reads; a missing PDF or an unreadable log is an error the
caller records as check_battery_error (unknown is not clean).
"""
from __future__ import annotations

import json
import os
import re
from typing import Any, Iterable, Optional

from src import raw_codes
from src import tables

#: The five fact codes.  finalize.FAIL_CLOSED_FINDING_CODES maps these to
#: fail_closed flags; a finding of one code sets its flag.
TABLE_OVERFLOW = "table_overflow"
TABLE_TEXT_MISMATCH = "table_text_mismatch"
IMPOSSIBLE_VALUE = "impossible_value"
IDENTIFIER_IN_DISPLAY = "identifier_in_display"
DISPLAY_CLAIM_FALSE = "display_claim_false"

#: Findings from these facts block only after the owner's measurement rule is
#: met; all are recorded with severity "error" so _flag_findings sees them.
_SEVERITY = "error"

#: A table is expected to fit the apa7 manuscript line width (the template
#: measures \the\linewidth = 469.75502pt); the planner never plans wider.
LINE_WIDTH_PT = tables.TABLE_LINE_WIDTH_PT

#: paper.log: "Overfull \hbox (148.12216pt too wide) in paragraph at lines
#: 337--351" or "... detected at line 337".
_OVERFULL_RE = re.compile(
    r"Overfull \\hbox \((?P<width>[0-9.]+)pt too wide\)"
    r"(?:[^\n]*?at lines? (?P<start>\d+)(?:--(?P<end>\d+))?)?"
)
_TEX_FILE_RE = re.compile(r"\((?P<path>\.{0,2}/?(?:[A-Za-z0-9_.\-/]+)\.tex)\b")

#: paper.log: "LaTeX Warning: Float too large for page by 18.9092pt on input
#: line 482." -- the float cannot fit the text height.  This is a different
#: warning class from an Overfull hbox (emitted while the float is shipped out,
#: at the \end{table} line of the assembled float), so the overfull parser
#: missed five recorded cells until the batch terminal pass.
_FLOAT_TOO_LARGE_RE = re.compile(
    r"Float too large for page by (?P<width>[0-9.]+)pt on input line (?P<line>[0-9]+)"
)

#: Float environments in the final paper.tex (the released ones are inline).
_FLOAT_RE = re.compile(
    r"\\begin\{(?P<kind>table\*?|sidewaystable\*?|figure\*?|longtable)\}(?P<body>.*?)\\end\{(?P=kind)\}",
    re.DOTALL,
)
_LABEL_RE = re.compile(r"\\label\{((?:tab|fig):[^}]*)\}")
_CAPTION_RE = re.compile(r"\\caption\{(?:[^{}]|\{[^{}]*\})*\}")


def _finding(code: str, message: str, where: str, snippet: str = "") -> dict[str, Any]:
    return {
        "code": code,
        "severity": _SEVERITY,
        "message": message,
        "where": where,
        "snippet": str(snippet or "")[:400],
        "source": "table_checks",
    }


def _read_json(path: str) -> Any:
    try:
        with open(path, encoding="utf-8") as handle:
            return json.load(handle)
    except (OSError, ValueError):
        return None


def _read_text(path: str) -> Optional[str]:
    try:
        with open(path, encoding="utf-8", errors="replace") as handle:
            return handle.read()
    except OSError:
        return None


# ---------------------------------------------------------------------------
# Text normalisation shared by the PDF checks
# ---------------------------------------------------------------------------
#: Printable variants a PDF may use for ASCII punctuation.
_UNICODE_FOLD = str.maketrans(
    {
        chr(0x2013): "-",  # en dash
        chr(0x2014): "-",  # em dash
        chr(0x2212): "-",  # minus sign
        chr(0x2019): "'",  # right single quote
        chr(0x2018): "'",  # left single quote
        chr(0x201C): '"',  # left double quote
        chr(0x201D): '"',  # right double quote
    }
)


def _normalise(text: Any) -> str:
    """A comparable form of a printed string (unicode dashes, quotes, spaces)."""
    value = str(text if text is not None else "")
    value = value.translate(_UNICODE_FOLD)
    value = value.replace("\\%", "%").replace("\\&", "&").replace("\\_", "_")
    value = value.replace("{,}", ",").replace("{}", "")
    value = re.sub(r"\\[a-zA-Z]+", "", value)
    # The renderer typesets a leading minus as \ensuremath{-} so the PDF shows
    # U+2212; folding the group back lets a record's ASCII "-.002" compare with
    # both the rendered .tex and the PDF text.
    value = value.replace("{-}", "-")
    value = re.sub(r"\s+", " ", value).strip()
    return value


def _dehyphenate(text: str) -> str:
    """Restore a word hyphenated across a PDF line break ("confi- dence")."""
    return re.sub(r"(?<=[A-Za-z])-\s+(?=[A-Za-z])", "-", text)


def _token_pattern(token: str) -> re.Pattern[str]:
    """A word-boundary regex for one expected value (numbers are bounded).

    Phase 1h round-2 fix pass (section 1 false-positive rule): typesetting
    compacts the whitespace inside a printed value -- the record's
    "[.792, .830]" prints as "[.792,.830]" and "< .001" as "<.001" -- so the
    match allows any run of whitespace (including none) between the token's
    pieces.  The numeric boundary guards and the render-order cursor are kept,
    and a genuinely missing or different value still has no match.
    """
    pieces = [piece for piece in str(token).split() if piece]
    if not pieces:
        return re.compile(re.escape(str(token)))
    body = r"\s*".join(re.escape(piece) for piece in pieces)
    left = r"(?<![0-9.])" if pieces[0][:1].isdigit() or pieces[0][:1] == "." else ""
    right = r"(?![0-9])" if pieces[-1][-1:].isdigit() else ""
    return re.compile(left + body + right)


# ---------------------------------------------------------------------------
# Artifact readers
# ---------------------------------------------------------------------------
def _pdf_pages(output_dir: str) -> list[str]:
    from src.pdf_integrity import extract_pdf_pages

    path = os.path.join(output_dir, "paper.pdf")
    if not os.path.isfile(path):
        raise FileNotFoundError(path)
    return extract_pdf_pages(path)


def _open_pdf(output_dir: str):
    import fitz  # PyMuPDF

    path = os.path.join(output_dir, "paper.pdf")
    if not os.path.isfile(path):
        raise FileNotFoundError(path)
    return fitz.open(path)


def _float_spans(tex: str) -> list[dict[str, Any]]:
    """Every table/figure float in the final paper.tex: line span + identity."""
    spans: list[dict[str, Any]] = []
    text = tex or ""
    for match in _FLOAT_RE.finditer(text):
        body = match.group("body")
        kind = "figure" if match.group("kind").startswith("figure") else "table"
        label_match = _LABEL_RE.search(body)
        caption = ""
        caption_match = re.search(r"\\caption\{", body)
        if caption_match:
            index = caption_match.end()
            depth = 1
            caption_start = index
            while index < len(body) and depth:
                if body[index] == "{":
                    depth += 1
                elif body[index] == "}":
                    depth -= 1
                index += 1
            caption = _normalise(body[caption_start:index - 1])
            caption = re.sub(r"\\textit\{([^{}]*)}", r"\1", caption)
            caption = _normalise(caption).strip("{} ")
        start = text.count(chr(10), 0, match.start()) + 1
        end = text.count(chr(10), 0, match.end()) + 1
        input_names = re.findall(r"\\input\{([^}]+)}", body)
        spans.append(
            {
                "kind": kind,
                "label": label_match.group(1) if label_match else "",
                "caption": caption,
                "start": start,
                "end": end,
                "inputs": input_names,
            }
        )
    return spans


def _parse_log_overfulls(output_dir: str) -> list[dict[str, Any]]:
    """Overfull hboxes from paper.log, with the file the line numbers refer to."""
    log = _read_text(os.path.join(output_dir, "paper.log"))
    if log is None:
        return []
    records: list[dict[str, Any]] = []
    stack: list[str] = []
    for line in log.splitlines():
        if "Float too large" in line:
            match = _FLOAT_TOO_LARGE_RE.search(line)
            if match:
                start = int(match.group("line") or 0)
                records.append(
                    {
                        "width_pt": float(match.group("width")),
                        "start": start,
                        "end": start,
                        "file": stack[-1] if stack else "paper.tex",
                        "line": line[:240],
                        "kind": "float_too_large",
                    }
                )
            continue
        if "Overfull" not in line:
            # Track the current input file through the TeX parenthesis stack.
            for match in _TEX_FILE_RE.finditer(line):
                path = match.group("path").lstrip("./")
                stack.append(path)
            closes = line.count(")")
            for _ in range(min(closes, len(stack))):
                stack.pop()
            continue
        match = _OVERFULL_RE.search(line)
        if not match:
            continue
        width = float(match.group("width"))
        start = int(match.group("start") or 0)
        end = int(match.group("end") or start)
        current = stack[-1] if stack else "paper.tex"
        records.append(
            {
                "width_pt": width,
                "start": start,
                "end": end,
                "file": current,
                "line": line[:240],
                "kind": "overfull",
            }
        )
    return records


def _kind_for_header(header: Any, cell_text: str = "") -> str:
    """Infer a cell kind from its column header (legacy table artifacts)."""
    title = _normalise(header).lower()
    if title.startswith(("delta", "change", "difference")) or "delta " in title:
        # A change/contrast value is signed; only its own bounds matter.
        return "estimate"
    if "ci" in title.split() or "95" in title or "interval" in title:
        return "interval"
    if "%" in title or "percent" in title:
        return "percentage_list" if "," in str(cell_text) else "percentage"
    if title in ("n", "df") or title.startswith("n ") or "cases" in title:
        return "count"
    if "sd" in title.split() or title.startswith("sd"):
        return "sd"
    if "se" in title.split() or title.startswith("se"):
        return "se"
    if title in ("p", "p-value", "p value") or title.endswith(" p"):
        return "pvalue"
    for bounded in ("auc", "pr-auc", "cfi", "tli", "rmsea", "srmr", "r2", "proportion", "rate", "loading"):
        if bounded in title:
            return "proportion"
    if "chi-square" in title or "chisq" in title or "chi" in title.split():
        return "nonnegative"
    return "estimate"


def _published_table(tex_path: str) -> Optional[dict[str, Any]]:
    """Header + data rows parsed from a released tables/<id>.tex artifact."""
    text = _read_text(tex_path)
    if not text:
        return None
    parsed = tables.parse_table_tex(text)
    header = [str(cell) for cell in parsed.get("header") or []]
    rows = [
        [str(cell) for cell in row]
        for row in parsed.get("rows") or []
    ]
    if not header:
        return None
    note = ""
    note_match = re.search(r"\\textit\{Note\.\}\s*(.*?)\}", text, re.DOTALL)
    if note_match:
        note = _normalise(note_match.group(1))
    return {"header": header, "rows": rows, "note": note, "tex": text}


def _record_from_published(
    display_id: str, payload: dict[str, Any], published: dict[str, Any]
) -> dict[str, Any]:
    """A table record reconstructed from the released tables/<id>.tex.

    A legacy run (the 1f archive) has a JSON sidecar with no "rows": the
    artifact the released .tex was built from is the .tex itself, so its parsed
    header and cells are the record to compare with the PDF.  Rebuilding the
    table from results.json with the current builder is NOT the record it was
    built from (J25: that rebuild produced the 67 table_text_mismatch hits,
    at least 10 of them false).
    """
    header = [str(cell) for cell in published.get("header") or []]
    kinds = [_kind_for_header(title) for title in header]
    rows: list[list[dict[str, Any]]] = []
    for raw in published.get("rows") or []:
        line: list[dict[str, Any]] = []
        for index, cell in enumerate(raw):
            text = str(cell)
            kind = (
                _kind_for_header(header[index], text)
                if index < len(header)
                else "estimate"
            )
            line.append({"text": text, "kind": kind})
        rows.append(line)
    return {
        "display_id": display_id,
        "caption": str(payload.get("caption") or ""),
        "header": header,
        "column_kinds": kinds,
        "rows": rows,
        "note": str(payload.get("note") or published.get("note") or ""),
        "layout": {"mode": "plain", "transposed": False},
    }


def _table_contexts(
    output_dir: str,
    spec: dict,
    results: dict,
    data_report: dict,
) -> list[dict[str, Any]]:
    """Every table artifact of the run, with the record it was built from."""
    contexts: list[dict[str, Any]] = []
    tables_dir = os.path.join(output_dir, "tables")
    if not os.path.isdir(tables_dir):
        return contexts
    names = sorted(os.listdir(tables_dir))
    for name in names:
        if not name.endswith(".json"):
            continue
        display_id = name[: -len(".json")]
        payload = _read_json(os.path.join(tables_dir, name))
        if not isinstance(payload, dict):
            continue
        tex_path = os.path.join(tables_dir, display_id + ".tex")
        published = _published_table(tex_path) if os.path.isfile(tex_path) else None
        record: Optional[dict[str, Any]] = None
        source = ""
        if payload.get("rows"):
            record = payload
            source = "json"
        elif published is not None:
            record = _record_from_published(display_id, payload, published)
            source = "tex"
        caption = str(
            payload.get("caption") or (record or {}).get("caption") or published and published.get("caption") or ""
        )
        header = [str(cell) for cell in payload.get("header") or []]
        if not header and record is not None:
            header = [str(cell) for cell in record.get("header") or []]
        note = str(payload.get("note") or (record or {}).get("note") or "")
        contexts.append(
            {
                "display_id": display_id,
                "caption": caption,
                "header": header,
                "note": note,
                "record": record,
                "record_source": source,
                "published": published,
                "tex_path": tex_path,
            }
        )
    # A table artifact without a JSON sidecar (a legacy generic table): parse
    # the released .tex so its values are still checked against the page.
    json_ids = {context["display_id"] for context in contexts}
    for name in names:
        if not name.endswith(".tex"):
            continue
        display_id = name[: -len(".tex")]
        if display_id in json_ids:
            continue
        published = _published_table(os.path.join(tables_dir, name))
        if published is None:
            continue
        contexts.append(
            {
                "display_id": display_id,
                "caption": str(published.get("caption") or ""),
                "header": published["header"],
                "note": published.get("note") or "",
                "record": _record_from_published(display_id, {}, published),
                "record_source": "tex",
                "published": published,
                "tex_path": os.path.join(tables_dir, name),
            }
        )
    return contexts


# ---------------------------------------------------------------------------
# Float boxes in the PDF
# ---------------------------------------------------------------------------
def _horizontal_rules(page) -> list[tuple[float, float, float]]:
    r"""Every booktabs horizontal rule on the page, in top-to-bottom order.

    Phase 1h 4.1: a column-group spanner draws a short \cmidrule over its
    block.  That rule belongs to the same table box as the full-width rules,
    so the box is built from vertical order and the next float caption -- never
    by requiring the rules to share a span (the 1g grouping split the box at
    the first spanner and then read every cell as missing).
    """
    lines: list[tuple[float, float, float]] = []
    for drawing in page.get_drawings():
        for item in drawing.get("items") or []:
            if item[0] != "l":
                continue
            point_a, point_b = item[1], item[2]
            if abs(point_a.y - point_b.y) <= 0.6 and abs(point_a.x - point_b.x) > 10:
                lines.append(
                    (min(point_a.x, point_b.x), max(point_a.x, point_b.x), point_a.y)
                )
    lines.sort(key=lambda line: line[2])
    return lines


def _float_caption_ys(page) -> list[float]:
    """Top y of every "Table N" / "Figure N" caption block on the page."""
    ys: list[float] = []
    for block in page.get_text("blocks"):
        text = str(block[4] or "").strip()
        if re.match(r"^(?:Table|Figure)\s+\d+", text):
            ys.append(float(block[1]))
    return ys


def _near_caption_block(hit: Any, caption_ys: list[float]) -> bool:
    """True when a search hit sits inside a "Table N" caption block.

    Phase 1i round 2 (ho_psy_efficacy table_overflow): the wrapped-caption
    fallback searched the first three title words, which also matched the
    paper's running header ("GRADED RESPONSE AND DIFFERENTIAL ITEM
    FUNCTIONING") on every page and body prose mentions of the construct.  A
    page with an unrelated table then claimed the caption and its box, so the
    table reported as clipped was a different table entirely.  The fallback is
    trusted only when the hit is in caption territory: below a caption-block
    start and within a few caption lines of it.
    """
    y0 = getattr(hit, "y0", None)
    if y0 is None:
        y0 = hit[1]
    y0 = float(y0)
    return any(cy - 6.0 <= y0 <= cy + 45.0 for cy in caption_ys)


def _find_float_box(pdf, caption: str) -> Optional[dict[str, Any]]:
    """The rule-bounded box of the table whose caption is the given title."""
    import fitz

    title = _normalise(caption)
    if not title:
        return None
    pages = [pdf[index] for index in range(len(pdf))]
    for page_index, page in enumerate(pages):
        # Captions live in the body, never in the running header/footer: a
        # title that equals a section heading must not claim the page header.
        body = fitz.Rect(0.0, 60.0, page.rect.x1, page.rect.y1 - 60.0)
        caption_ys = _float_caption_ys(page)
        hits = page.search_for(title, clip=body) if len(title) > 6 else []
        if not hits:
            # Wrapped captions: search the first long word sequence, but only
            # accept hits inside a "Table N" caption block (see helper).
            words = title.split()
            if len(words) > 3:
                hits = [
                    hit
                    for hit in page.search_for(" ".join(words[:3]), clip=body)
                    if _near_caption_block(hit, caption_ys)
                ]
        if not hits:
            continue
        rules = _horizontal_rules(page)
        for hit in hits:
            below = [line for line in rules if line[2] > hit.y1 + 2]
            if not below:
                continue
            group = [below[0]]
            for line in below[1:]:
                previous_y = group[-1][2]
                # A table can be nearly a page tall (the 24-row balance table
                # set 604pt apart its middle and bottom rules), so the gap
                # limit is the page height; a caption of the next table always
                # closes the box before its rules join.
                if line[2] - previous_y > page.rect.y1:
                    break
                if any(previous_y < caption_y < line[2] for caption_y in caption_ys):
                    break
                group.append(line)
            x0 = min(line[0] for line in group)
            x1 = max(line[1] for line in group)
            y0 = group[0][2] - 1.0
            y1 = group[-1][2] + 2.0
            visible_x1 = min(x1, page.rect.x1)
            if visible_x1 - max(x0, 0.0) < 40:
                continue
            return {
                "page": page_index + 1,
                "rect": (max(x0, 0.0), y0, visible_x1, y1),
                "rule_x1": x1,
                "clipped_pt": max(0.0, x1 - page.rect.x1),
                "page_width": page.rect.x1,
            }
    return None


def _box_text(pdf, box: dict[str, Any]) -> str:
    import fitz

    page = pdf[box["page"] - 1]
    rect = fitz.Rect(*box["rect"])
    return page.get_text("text", clip=rect)


def _box_row_text(pdf, box: dict[str, Any]) -> str:
    """The float's row band across the full page text width.

    A value typeset in an overfull float can fall outside the table's rule box
    (the recorded ho_pred cell's last CI prints its closing bracket past the
    rules though the whole value is on the page).  table_overflow owns the
    overfull/clipping fact; the value comparison reads the printed row band so
    a value the reader can see is not also reported as missing.
    """
    import fitz

    page = pdf[box["page"] - 1]
    rect = fitz.Rect(0.0, box["rect"][1], page.rect.x1, box["rect"][3])
    return page.get_text("text", clip=rect)


def _box_note_text(pdf, box: dict[str, Any]) -> str:
    """The "Note." paragraph below the table's bottom rule, if any."""
    import fitz

    page = pdf[box["page"] - 1]
    rect = fitz.Rect(
        box["rect"][0], box["rect"][3], box["rect"][2], min(box["rect"][3] + 260, page.rect.y1)
    )
    text = page.get_text("text", clip=rect)
    marker = text.find("Note.")
    return text[marker:] if marker >= 0 else ""


# ---------------------------------------------------------------------------
# Fact 1: table_overflow (section 3.1)
# ---------------------------------------------------------------------------
def _collect_table_overflow(
    output_dir: str,
    tex: str,
    contexts: list[dict[str, Any]],
    pdf,
) -> list[dict[str, Any]]:
    findings: list[dict[str, Any]] = []
    spans = _float_spans(tex)
    overfulls = [
        record
        for record in _parse_log_overfulls(output_dir)
        if record["width_pt"] > 1.0
    ]
    # Map every overfull to the float its source lines fall in.  When the log
    # says the lines belong to an \input file, map through the float that
    # inputs it.
    hits: dict[int, list[dict[str, Any]]] = {}
    for record in overfulls:
        file_name = os.path.basename(record["file"])
        for index, span in enumerate(spans):
            match = False
            if record["start"] and file_name in ("paper.tex", ""):
                match = not (span["end"] < record["start"] or span["start"] > record["end"])
            else:
                match = any(
                    os.path.basename(str(item)).startswith(os.path.splitext(file_name)[0])
                    for item in span["inputs"]
                )
            if match:
                hits.setdefault(index, []).append(record)
    covered: set[str] = set()
    for index in sorted(hits):
        span = spans[index]
        if span.get("label", "").startswith(("tab:", "fig:")):
            covered.add(span["label"].split(":", 1)[1])
        worst = max(hits[index], key=lambda item: item["width_pt"])
        if worst.get("kind") == "float_too_large":
            message = (
                f"{span['kind']} float is too large for the page by "
                f"{worst['width_pt']:.1f}pt (paper.log input line "
                f"{worst['start']}): "
                f"{span['caption'] or span['label'] or 'uncaptioned float'}"
            )
        else:
            message = (
                "{} float overflows the line by {:.1f}pt (paper.log lines {}-{}): {}"
                .format(
                    span["kind"],
                    worst["width_pt"],
                    worst["start"],
                    worst["end"],
                    span["caption"] or span["label"] or "uncaptioned float",
                )
            )
        findings.append(
            _finding(
                TABLE_OVERFLOW,
                message,
                "paper.tex:{}".format(span["start"]),
                worst["line"],
            )
        )
    # A placed table whose JSON header is not in the PDF text inside its box
    # has a clipped column, even when pdflatex reports no overfull.
    already = {(finding["where"]) for finding in findings}
    for context in contexts:
        record = context.get("record")
        if record is None:
            continue
        if context["display_id"] in covered:
            continue
        # The header row the renderer actually prints: a transposed table
        # prints the transposed header, not the record's pre-transposition
        # header (Phase 1h 4.1: the key column names move into it, so the old
        # record header would report "Model"/"Grouping variable" as clipped).
        printed_header = (
            tables.table_printed_header(record)
            if record.get("rows")
            else [str(cell) for cell in (context.get("header") or [])]
        )
        if not printed_header:
            continue
        box = _find_float_box(pdf, context["caption"])
        if box is None:
            continue
        box_text = _normalise(_box_text(pdf, box) + " " + _box_note_text(pdf, box))
        box_text_joined = _dehyphenate(box_text)
        missing = [
            header
            for header in printed_header
            if _normalise(header)
            and _normalise(header) not in box_text
            and _dehyphenate(_normalise(header)) not in box_text_joined
        ]
        if not missing:
            continue
        where = "tables/{}.json".format(context["display_id"])
        if where in already:
            continue
        findings.append(
            _finding(
                TABLE_OVERFLOW,
                "table {}: {} column header(s) missing from the PDF text inside the "
                "float box (clipped column): {}".format(
                    context["display_id"],
                    len(missing),
                    ", ".join(repr(item) for item in missing[:4]),
                ),
                where,
                "; ".join(missing[:4]),
            )
        )
    return findings


# ---------------------------------------------------------------------------
# Fact 2: table_text_mismatch (section 3.2)
# ---------------------------------------------------------------------------
def _collect_table_text_mismatch(
    contexts: list[dict[str, Any]],
    pdf,
) -> list[dict[str, Any]]:
    findings: list[dict[str, Any]] = []
    for context in contexts:
        record = context.get("record")
        if record is None:
            continue
        rows = record.get("rows") or []
        if not rows:
            continue
        box = _find_float_box(pdf, context["caption"])
        if box is None:
            continue
        # One text medium for the sequential match: the dehyphenated box
        # text ("confi- dence" -> "confidence"), so a cursor is never compared
        # across two differently shortened strings.
        box_text = _dehyphenate(_normalise(_box_row_text(pdf, box)))
        missing: list[str] = []
        cursor = 0
        for raw_token in tables.table_render_order(record):
            token = _normalise(raw_token)
            if not token or token in ("--", "-"):
                continue
            match = _token_pattern(token).search(box_text, cursor)
            if match is None:
                missing.append(token)
                continue
            cursor = match.end()
        where = "tables/{}.tex".format(context["display_id"])
        if missing:
            findings.append(
                _finding(
                    TABLE_TEXT_MISMATCH,
                    "table {}: {} value(s) from the table record are not in the PDF "
                    "text in render order: {}".format(
                        context["display_id"],
                        len(missing),
                        ", ".join(repr(item) for item in missing[:6]),
                    ),
                    where,
                    "first missing: " + missing[0],
                )
            )
        # An empty cell's reason must be given in the table note (3.2).
        reasons = sorted(
            {
                str(cell.get("empty_reason"))
                for row in rows
                for cell in row
                if isinstance(cell, dict) and cell.get("empty_reason")
            }
        )
        note = _normalise(record.get("note") or context.get("note") or "")
        for reason in reasons:
            phrase = _normalise(
                tables.EMPTY_REASON_KEYS.get(reason)
                or tables.EMPTY_REASON_NOTES.get(reason, "")
            )
            if phrase and phrase.lower() not in note.lower():
                findings.append(
                    _finding(
                        TABLE_TEXT_MISMATCH,
                        "table {}: an empty cell is marked {} but the table note "
                        "does not give that reason".format(context["display_id"], reason),
                        where,
                        phrase[:200],
                    )
                )
        # A column empty in every row must be dropped, never rendered.
        header = [str(cell) for cell in record.get("header") or []]
        for column in range(1, len(header)):
            cells = [row[column] for row in rows if column < len(row)]
            if cells and all(str(cell.get("text") or "") in ("--", "-") for cell in cells):
                findings.append(
                    _finding(
                        TABLE_TEXT_MISMATCH,
                        "table {}: column {} is empty in every row and must be "
                        "dropped or filled, not rendered".format(
                            context["display_id"], repr(header[column])
                        ),
                        where,
                        header[column],
                    )
                )
    return findings


# ---------------------------------------------------------------------------
# Fact 6: display_note_false (Phase 1h 4.1)
# ---------------------------------------------------------------------------
DISPLAY_NOTE_FALSE = "display_note_false"

#: A note/absence phrase that marks a statistic as deliberately not shown; it
#: is an honest absence statement, not a claim that the display shows it.
_NOTE_ABSENCE_RE = re.compile(
    r"(?:not recorded|did not record|not printed|not shown|is omitted|are omitted|"
    r"omitted|was omitted|were omitted|no model recorded|left blank|"
    r"shown as a dash|shown as dashes|see text|not estimated|not estimable|"
    r"suppressed because)",
    re.IGNORECASE,
)
_CI_CLAIM_RE = re.compile(r"\bCIs?\b|confidence interval", re.IGNORECASE)
_RELIABILITY_CLAIM_RE = re.compile(
    r"\breliabilit(?:y|ies)\b|\balpha\b|\bomega\b", re.IGNORECASE
)
_OUTCOME_RATE_CLAIM_RE = re.compile(r"outcome rate", re.IGNORECASE)
_DIFFERENCE_CLAIM_RE = re.compile(
    r"\bdifferences?\b|\bvalue gain\b|\bgain\b", re.IGNORECASE
)
_INTERVAL_PRINTED_RE = re.compile(
    r"\[\s*-?\.?\d[^\[\]]*,\s*-?\.?\d[^\[\]]*\]"
)
_COEFFICIENT_PRINTED_RE = re.compile(
    r"(?:alpha|omega|reliabilit(?:y|ies))[^.;]{0,40}?[-]?\.?\d", re.IGNORECASE
)
#: An abbreviation/term DEFINITION names a statistic's concept; it is not a
#: claim that the table prints that statistic.  The round-2 label block found
#: cau_tab1_balance's "SMD = standardized mean difference; ..." matched the
#: difference family as a missing-difference claim.  Definitions are stripped
#: before claim detection; a value on the right of "=" ("SMD = 0.522") is not a
#: definition and stays claimable.
_DEFINITION_EQUALS_RE = re.compile(
    r"\b[A-Z][A-Z0-9]{1,8}\s*=\s*[A-Za-z][A-Za-z0-9 \-]*[A-Za-z][^.;]*(?:[.;]|$)"
)
_DEFINITION_TERM_RE = re.compile(
    r"\b[A-Za-z][A-Za-z0-9 /-]{2,60}?\s*\([A-Z][A-Z0-9]{1,8}\)"
)


def _strip_note_definitions(text: str) -> str:
    """A note with its abbreviation/term definitions removed (4.1).

    "SMD = standardized mean difference;" and "standardized mean difference
    (SMD)" define a statistic; they do not claim the table shows it.  Removing
    them before claim detection keeps a real claim ("the largest difference is
    ...") firing while a definition cannot be mistaken for one.
    """
    stripped = _DEFINITION_EQUALS_RE.sub(" ", str(text or ""))
    stripped = _DEFINITION_TERM_RE.sub(" ", stripped)
    return re.sub(r"\s+", " ", stripped).strip()


def _plain_tex_text(value: str) -> str:
    """The characters a LaTeX string prints, for claim matching."""
    text = re.sub(r"\\[a-zA-Z]+\*?(?:\[[^\]]*\])?", "", str(value or ""))
    text = text.replace("\\%", "%").replace("\\&", "&").replace("\\_", "_")
    text = text.replace("{", "").replace("}", "")
    text = text.replace("~", " ")
    return re.sub(r"\s+", " ", text).strip()


def _balanced_braces(text: str, start: int) -> tuple[str, int]:
    """The balanced {...} group beginning at text[start] == '{'."""
    depth = 0
    index = start
    while index < len(text):
        char = text[index]
        if char == "{" and (index == 0 or text[index - 1] != "\\"):
            depth += 1
        elif char == "}" and text[index - 1] != "\\":
            depth -= 1
            if depth == 0:
                return text[start + 1 : index], index + 1
        index += 1
    return text[start + 1 :], len(text)


def _table_float_body(tex: str, display_id: str) -> str:
    """The released table float for a display id, from the final paper.tex."""
    pattern = re.compile(
        r"\\begin\{table\*?\}(?P<body>.*?)\\end\{table\*?\}", re.DOTALL
    )
    for match in pattern.finditer(tex or ""):
        body = match.group("body")
        if re.search(r"\\label\{tab:" + re.escape(display_id) + r"\}", body):
            return body
    return ""


def _table_float_caption(body: str) -> str:
    match = re.search(r"\\caption\s*\{", body)
    if not match:
        return ""
    text, _end = _balanced_braces(body, match.end() - 1)
    return _plain_tex_text(text)


def _table_float_note(body: str) -> str:
    """The Note paragraph/table-notes text of a released table float."""
    marker = body.find("\\end{tabular}")
    if marker < 0:
        marker = body.find("\\end{longtable}")
    if marker < 0:
        return ""
    tail = body[marker:]
    note_match = re.search(r"(?:\bitem\b\s*)?\\textit\{Note\.\}", tail)
    if note_match:
        tail = tail[note_match.end() :]
    return _plain_tex_text(tail)


def _record_body_text(record: dict[str, Any]) -> str:
    """Every reader-visible string in the table record's body."""
    parts: list[str] = [str(value) for value in record.get("header") or []]
    for row in record.get("rows") or []:
        for cell in row:
            if isinstance(cell, dict):
                parts.append(str(cell.get("text") or ""))
    parts.extend(str(row) for row in record.get("summary_rows") or [])
    return _normalise(" ".join(part for part in parts if part))


def _interval_evidence(record: dict[str, Any]) -> tuple[bool, bool]:
    """(an interval is printed, some printed row's interval cell is empty)."""
    header = [str(cell) for cell in record.get("header") or []]
    kinds = [str(value) for value in record.get("column_kinds") or []]
    interval_columns = {
        index
        for index in range(len(header))
        if (index < len(kinds) and kinds[index] == "interval")
        or re.search(r"\bCI\b|interval", header[index] if index < len(header) else "")
    }
    printed = False
    gap = False
    for row in record.get("rows") or []:
        for index in interval_columns:
            if index >= len(row) or not isinstance(row[index], dict):
                continue
            text = _normalise(str(row[index].get("text") or ""))
            if _INTERVAL_PRINTED_RE.search(text):
                printed = True
            elif text in ("", "-", "--"):
                gap = True
    return printed, gap


def _claim_finding(
    display_id: str,
    where: str,
    claim: str,
    message: str,
    snippet: str,
) -> dict[str, Any]:
    return _finding(
        DISPLAY_NOTE_FALSE,
        "table {}: {} but {}".format(display_id, claim, message),
        where,
        snippet[:300],
    )


def _collect_display_note_false(
    tex: str, contexts: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """A table title or note naming a statistic the released table does not show.

    Phase 1h 4.1 (J11): the title and note are generated from the columns and
    rows the table actually prints.  A statistic claimed in the title must be
    shown in the table's body/columns/rows (a summary row counts); a note may
    print a value itself (then it is shown), but a note that only names a
    statistic the body lacks is false.  "not recorded"/"omitted"/"suppressed"
    marks a statistic absent, and is not a claim that it is shown.
    """
    findings: list[dict[str, Any]] = []
    for context in contexts:
        record = context.get("record")
        if not record:
            continue
        display_id = str(context["display_id"])
        body = _table_float_body(tex, display_id)
        if not body:
            continue
        columns = _record_body_text(record)
        columns_lower = columns.lower()
        title = _normalise(_table_float_caption(body))
        note = _normalise(_table_float_note(body))
        # A definition clause in the note ("SMD = standardized mean
        # difference;", "confidence interval (CI)") is not a claim that the
        # table shows the statistic (round-2 label block); claims are detected
        # on the definition-stripped note.
        claims_note = _strip_note_definitions(note)
        interval_printed, interval_gap = _interval_evidence(record)
        title_claims = (
            ("confidence interval", _CI_CLAIM_RE, interval_printed, "a confidence interval"),
            (
                "reliability coefficient",
                _RELIABILITY_CLAIM_RE,
                bool(_COEFFICIENT_PRINTED_RE.search(columns)),
                "a reliability coefficient",
            ),
            (
                "outcome rate",
                _OUTCOME_RATE_CLAIM_RE,
                "outcome rate" in columns_lower,
                "an outcome rate",
            ),
            (
                "difference",
                _DIFFERENCE_CLAIM_RE,
                bool(_DIFFERENCE_CLAIM_RE.search(columns)),
                "a difference",
            ),
        )
        if title:
            for family, pattern, shown, what in title_claims:
                if not pattern.search(title) or shown:
                    continue
                findings.append(
                    _claim_finding(
                        display_id,
                        "tables/{}.json".format(display_id),
                        "the title names " + what,
                        "the table does not show it",
                        title,
                    )
                )
        if not note:
            continue
        absence = bool(_NOTE_ABSENCE_RE.search(claims_note))
        note_claims = (
            (
                "confidence interval",
                _CI_CLAIM_RE,
                interval_printed
                or bool(_INTERVAL_PRINTED_RE.search(note)),
                interval_gap,
                "a confidence interval",
            ),
            (
                "reliability coefficient",
                _RELIABILITY_CLAIM_RE,
                bool(_COEFFICIENT_PRINTED_RE.search(columns))
                or bool(_COEFFICIENT_PRINTED_RE.search(note)),
                False,
                "a reliability coefficient",
            ),
            (
                "outcome rate",
                _OUTCOME_RATE_CLAIM_RE,
                "outcome rate" in columns_lower
                or bool(re.search(r"outcome rate[^.;]{0,30}?[-]?\.?\d", note)),
                False,
                "an outcome rate",
            ),
            (
                "difference",
                _DIFFERENCE_CLAIM_RE,
                bool(_DIFFERENCE_CLAIM_RE.search(columns)),
                False,
                "a difference",
            ),
        )
        for family, pattern, shown, partially_shown, what in note_claims:
            if not pattern.search(claims_note):
                continue
            if shown and not (partially_shown and not absence):
                continue
            if absence and not shown:
                continue
            detail = (
                "claims intervals for rows that show none"
                if partially_shown and not absence
                else "the table does not show it"
            )
            findings.append(
                _claim_finding(
                    display_id,
                    "tables/{}.json".format(display_id),
                    "the note names " + what,
                    detail,
                    note,
                )
            )
    return findings


# ---------------------------------------------------------------------------
# Fact 3: impossible_value (section 3.3)
# ---------------------------------------------------------------------------
_NUMBER_RE = re.compile(r"-?(?:\d{1,3}(?:,\d{3})+|\d*\.\d+|\d+)")
_NEGATIVE_ZERO_RE = re.compile(r"^-(?:0+\.0*|0*\.0+|0+)$")


def _numbers_in(text: Any) -> list[float]:
    values: list[float] = []
    for match in _NUMBER_RE.finditer(_normalise(text)):
        token = match.group(0).replace(",", "")
        try:
            values.append(float(token))
        except ValueError:  # pragma: no cover - regex only yields numbers
            continue
    return values


def _check_cell_domain(kind: str, text: str) -> list[tuple[str, str]]:
    """(problem, detail) pairs for one non-empty cell."""
    problems: list[tuple[str, str]] = []
    if _NEGATIVE_ZERO_RE.match(_normalise(text)):
        problems.append(
            ("negative zero", "a value rounds to zero but prints with a minus sign")
        )
        return problems
    numbers = _numbers_in(text)
    if not numbers:
        if kind in ("proportion", "percentage", "count", "nonnegative", "sd", "se", "pvalue"):
            problems.append(("unit", "a numeric column holds no number"))
        return problems
    value = numbers[0]
    if kind == "percentage":
        if not (0.0 <= value <= 100.0):
            problems.append(("percentage", "outside [0, 100]: {}".format(text)))
    elif kind == "percentage_list":
        for each in numbers:
            if not (0.0 <= each <= 100.0):
                problems.append(("percentage", "outside [0, 100]: {}".format(text)))
                break
    elif kind == "proportion":
        for each in numbers:
            if not (0.0 <= each <= 1.0):
                problems.append(("proportion", "outside [0, 1]: {}".format(text)))
                break
    elif kind in ("count", "df", "n"):
        if value < 0 or value != int(value):
            problems.append(("count", "a count is negative or fractional: {}".format(text)))
    elif kind in ("nonnegative", "sd", "se"):
        if value < 0:
            problems.append(("nonnegative", "a non-negative quantity is negative: {}".format(text)))
    elif kind == "pvalue":
        if not (0.0 <= value <= 1.0):
            problems.append(("pvalue", "outside [0, 1]: {}".format(text)))
    elif kind == "interval":
        match = re.search(r"\[([^,\]]+),\s*([^\]]+)\]", _normalise(text))
        if not match:
            problems.append(("interval", "an interval cell does not hold [low, high]"))
        else:
            low_values = _numbers_in(match.group(1))
            high_values = _numbers_in(match.group(2))
            if low_values and high_values:
                low, high = low_values[0], high_values[0]
                if low > high:
                    problems.append(("interval", "the interval is reversed: {}".format(text)))
    return problems


def _collect_impossible_values(
    contexts: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    findings: list[dict[str, Any]] = []

    def record(display_id: str, where: str, column: str, problems: list[tuple[str, str]]) -> None:
        if not problems:
            return
        kinds = sorted({problem[0] for problem in problems})
        findings.append(
            _finding(
                IMPOSSIBLE_VALUE,
                "table {}: column {} holds {} impossible value(s): {}".format(
                    display_id,
                    repr(column),
                    len(problems),
                    "; ".join(problem[1] for problem in problems[:3]),
                ),
                where,
                ", ".join(kinds),
            )
        )

    for context in contexts:
        display_id = context["display_id"]
        record_ = context.get("record")
        # A legacy 1f artifact has no JSON rows: the released body is the
        # tables/<id>.tex file.  Check the values the reader actually got
        # (that is the negative-missingness fixture), not a rebuilt record.
        legacy = context.get("record_source") != "json"
        used_record = False
        if record_ is not None and record_.get("rows") and not legacy:
            used_record = True
            header = [str(cell) for cell in record_.get("header") or []]
            kinds = [
                str(value)
                for value in record_.get("column_kinds")
                or ["text"] + ["estimate"] * (len(header) - 1)
            ]
            for column in range(len(header)):
                problems: list[tuple[str, str]] = []
                column_kind = kinds[column] if column < len(kinds) else "estimate"
                header_text = _normalise(header[column])
                is_percent_header = "%" in header_text or "percent" in header_text.lower()
                for row in record_.get("rows") or []:
                    if column >= len(row) or not isinstance(row[column], dict):
                        continue
                    cell = row[column]
                    text = str(cell.get("text") or "")
                    if text in ("--", "-", ""):
                        continue
                    kind = str(cell.get("kind") or column_kind)
                    problems.extend(_check_cell_domain(kind, text))
                    estimate = cell.get("estimate")
                    if kind == "interval" and isinstance(estimate, dict):
                        estimate_values = _numbers_in(estimate.get("text") or "")
                        bounds = _numbers_in(text)
                        if len(bounds) >= 2 and len(estimate_values) == 2:
                            low, high = sorted(bounds[:2])
                            value = estimate_values[0]
                            if not (low - 1e-9 <= value <= high + 1e-9):
                                problems.append(
                                    (
                                        "interval",
                                        "the interval {} does not contain its estimate {}"
                                        .format(text, estimate.get("text")),
                                    )
                                )
                    if is_percent_header and kind in ("percentage", "percentage_list"):
                        numbers = _numbers_in(text)
                        if (
                            len(numbers) >= 2
                            and max(numbers) <= 1.05
                            and sum(numbers) <= 1.25
                        ):
                            problems.append(
                                (
                                    "unit",
                                    "proportions printed under a percentage header: {}".format(text),
                                )
                            )
                record(display_id, "tables/{}.json".format(display_id), header[column], problems)
        published = context.get("published")
        if published and not used_record:
            header = published["header"]
            for column in range(len(header)):
                problems = []
                for row in published["rows"]:
                    if column >= len(row):
                        continue
                    text = row[column]
                    if _normalise(text) in ("--", "-", ""):
                        continue
                    kind = _kind_for_header(header[column], text)
                    problems.extend(_check_cell_domain(kind, text))
                record(
                    display_id,
                    "tables/{}.tex".format(display_id),
                    header[column],
                    problems,
                )
    return findings


# ---------------------------------------------------------------------------
# Fact 4: identifier_in_display (section 3.4)
# ---------------------------------------------------------------------------
#: Raw dataset variable codes: X1SES, S1MTESTS, X1TXMTSCOR and the ELS
#: lettered forms (BYS89A, BYS89U, BYS89L).  Phase 1h J30: the Phase 1g pattern
#: allowed at most two leading capitals and so missed BYS89A entirely.
_RAW_CODE_RE = re.compile(
    r"\b(?:[A-Z]{1,3}\d{1,3}[A-Z][A-Z0-9_]*|(?:X|W|F|S|T|BY)[1-4])\b"
)
_RESULT_KEY_RE = re.compile(r"\b[MP]\d{1,2}(?:_[a-z][a-z0-9_]*){1,}\b")
_DOTTED_KEY_RE = re.compile(
    r"\b(?:[MP]\d{1,2}|results|data_report|research_spec)\.[A-Za-z0-9_.]+"
)
_SNAKE_CASE_RE = re.compile(r"\b[a-z][a-z0-9]*(?:_[a-z0-9]+){1,}\b")
_CODE_REQUEST_RE = re.compile(r"\b(?:X|W|F|S|T|BY)[1-4]\s+(?=[A-Z][a-z])")
_DISPLAY_ID_SPACES_RE = re.compile(
    r"\b[a-z]{2,6}\s+(?:fig|figure|tab|table)\s?\d+\s+[a-z][a-z0-9-]*\b",
    re.IGNORECASE,
)
_SAFE_IDENTIFIERS = frozenset(
    {
        "covid",
        "covid_19",
        "pr_auc",
        "r2",
        "p_value",
    }
)


def _float_display_ids(tex: str) -> dict[str, str]:
    """{display_id: kind} for every display float in the released paper.tex.

    Phase 1h section 3 (J20/J21): no producer reads finalize.json from disk --
    on a first run it is absent and on a rerun it can be stale, so placement is
    derived from the file the reader actually gets.  A table/figure float is
    placed when its label (tab:<id> or fig:<id>) is inside the float, or, for a
    legacy input of a generated table, when the input file names it.
    """
    placed: dict[str, str] = {}
    for span in _float_spans(tex or ""):
        kind = str(span.get("kind") or "")
        label = str(span.get("label") or "")
        if ":" in label:
            prefix, display_id = label.split(":", 1)
            if display_id:
                placed[display_id] = "figure" if prefix == "fig" else "table"
                continue
        for item in span.get("inputs") or []:
            stem = os.path.splitext(os.path.basename(str(item)))[0]
            if stem:
                placed[stem] = "figure" if kind == "figure" else "table"
    return placed


def _known_display_ids(tex: str, spec: dict, contexts: list[dict[str, Any]]) -> set[str]:
    ids = {context["display_id"] for context in contexts}
    try:
        from src.figure_contract import required_displays_for

        for entry in required_displays_for(spec or {}):
            if entry.get("id"):
                ids.add(str(entry["id"]))
    except Exception:  # noqa: BLE001 - a missing contract is not fatal here
        pass
    ids.update(_float_display_ids(tex))
    return ids


def _identifier_matches(text: str, known_ids: Iterable[str]) -> list[tuple[str, str]]:
    """(kind, matched token) for every identifier form in one rendered string."""
    value = _normalise(text)
    if not value:
        return []
    found: list[tuple[int, int, str, str]] = []
    for pattern, kind in (
        (_RAW_CODE_RE, "raw code"),
        (_RESULT_KEY_RE, "result key"),
        (_DOTTED_KEY_RE, "dotted key"),
        (_CODE_REQUEST_RE, "respelled variable code"),
    ):
        for match in pattern.finditer(value):
            token = match.group(0)
            if token.lower() in _SAFE_IDENTIFIERS:
                continue
            found.append((match.start(), match.end(), kind, token))
    for match in _SNAKE_CASE_RE.finditer(value):
        token = match.group(0)
        if token.lower() in _SAFE_IDENTIFIERS:
            continue
        found.append((match.start(), match.end(), "snake_case", token))
    active = raw_codes.active_code_set()
    if active is not None:
        existing_spans = {(s, e) for s, e, _k, _t in found}
        if active.all_or_encoded_pattern is not None:
            for match in active.all_or_encoded_pattern.finditer(value):
                span = (match.start(), match.end())
                token = match.group(1)
                if span in existing_spans or token.lower() in _SAFE_IDENTIFIERS:
                    continue
                found.append((span[0], span[1], "raw code", token))
                existing_spans.add(span)
        if active.respelled_prefix_pattern is not None:
            for match in active.respelled_prefix_pattern.finditer(value):
                span = (match.start(), match.end())
                token = match.group(0)
                if span in existing_spans:
                    continue
                found.append((span[0], span[1], "respelled variable code", token))
                existing_spans.add(span)
    lowered = value.lower()
    for display_id in known_ids:
        respelled = str(display_id).replace("_", " ").lower()
        if len(respelled) > 6:
            match = re.search(r"\b" + re.escape(respelled) + r"\b", lowered)
            if match:
                found.append(
                    (
                        match.start(),
                        match.end(),
                        "display id written with spaces",
                        str(display_id),
                    )
                )
    # A bare variable prefix ("X1") is part of the longer respelled form; keep
    # only the longer match so one leak is one finding.
    spans = {(start, end) for start, end, _kind, _token in found}
    matches: list[tuple[str, str]] = []
    for start, end, kind, token in found:
        contained = any(
            other_start <= start
            and end <= other_end
            and (other_end - other_start) > (end - start)
            for other_start, other_end in spans
        )
        if contained:
            continue
        matches.append((kind, token))
    return matches


def _figure_surfaces(sidecar: dict[str, Any]) -> list[tuple[str, str]]:
    """Reader-visible strings of one figure sidecar (never internal metadata)."""
    surfaces: list[tuple[str, str]] = []

    def add(path: str, value: Any) -> None:
        if isinstance(value, str) and value.strip():
            surfaces.append((path, value))

    for key in ("apa_title", "title", "caption", "caption_plain", "note"):
        add("." + key, sidecar.get(key))
    for key in ("tick_labels", "models", "legend_labels", "group_labels", "categories"):
        values = sidecar.get(key)
        if isinstance(values, list):
            for index, item in enumerate(values):
                add(".{}{}".format(key, "[%d]" % index), item)
    for key in ("series", "panels", "values"):
        values = sidecar.get(key)
        if isinstance(values, list):
            for index, item in enumerate(values):
                if isinstance(item, dict):
                    for field in ("name", "title", "item", "label", "role"):
                        add(".{}{}.{}".format(key, "[%d]" % index, field), item.get(field))
    encodings = sidecar.get("encodings")
    if isinstance(encodings, list):
        for index, item in enumerate(encodings):
            if isinstance(item, dict):
                for field in ("label", "legend", "description"):
                    add(".encodings[%d].%s" % (index, field), item.get(field))
    return surfaces


def _collect_identifier_in_display(
    output_dir: str,
    tex: str,
    spec: dict,
    contexts: list[dict[str, Any]],
    pdf_pages: list[str],
) -> list[dict[str, Any]]:
    findings: list[dict[str, Any]] = []
    known_ids = _known_display_ids(tex, spec, contexts)
    seen: set[tuple[str, str, str]] = set()

    def add(where: str, kind: str, token: str, surface: str) -> None:
        key = (where, kind, token)
        if key in seen:
            return
        seen.add(key)
        findings.append(
            _finding(
                IDENTIFIER_IN_DISPLAY,
                "{} prints a {} in a reader-facing display: {}".format(
                    where, kind, repr(token)
                ),
                where,
                surface[:240],
            )
        )

    # Tables: caption, header, note, and every label/cell of the released body.
    for context in contexts:
        display_id = context["display_id"]
        record = context.get("record")
        json_where = "tables/{}.json".format(display_id)
        tex_where = "tables/{}.tex".format(display_id)
        payload = _read_json(os.path.join(output_dir, "tables", display_id + ".json")) or {}
        surfaces: list[tuple[str, str]] = [
            (json_where + ".caption", str(payload.get("caption") or "")),
            (json_where + ".note", str(payload.get("note") or "")),
        ]
        for index, header in enumerate(payload.get("header") or []):
            surfaces.append((json_where + ".header[%d]" % index, str(header)))
        record_rows = (record or {}).get("rows") or []
        if record_rows:
            header = [str(cell) for cell in (record or {}).get("header") or []]
            for row_index, row in enumerate(record_rows):
                for column, cell in enumerate(row):
                    if not isinstance(cell, dict):
                        continue
                    text = str(cell.get("text") or "")
                    if _normalise(text) in ("--", "-", ""):
                        continue
                    label = header[column] if column < len(header) else str(column)
                    surfaces.append(
                        (json_where + ".column[%d] (%s)" % (column, label), text)
                    )
        published = context.get("published")
        if published:
            for row_index, row in enumerate(published["rows"]):
                for column, text in enumerate(row):
                    if _normalise(text) in ("--", "-", ""):
                        continue
                    label = (
                        published["header"][column]
                        if column < len(published["header"])
                        else str(column)
                    )
                    surfaces.append(
                        (tex_where + ".column[%d] (%s)" % (column, label), text)
                    )
            surfaces.append((tex_where + ".note", published.get("note") or ""))
        for where, text in surfaces:
            for kind, token in _identifier_matches(text, known_ids):
                add(where, kind, token, text)
            for match in _DISPLAY_ID_SPACES_RE.finditer(_normalise(text)):
                add(where, "display id written with spaces", match.group(0), text)

    # Figure sidecars: the reader-visible strings only.
    sidecar_paths: list[str] = []
    for pattern in ("fig_*.json", "figures/*.json", "*.figure.json"):
        import glob

        sidecar_paths.extend(glob.glob(os.path.join(output_dir, pattern)))
    for path in sorted(set(sidecar_paths)):
        payload = _read_json(path)
        if not isinstance(payload, dict):
            continue
        where = os.path.relpath(path, output_dir)
        for surface_path, text in _figure_surfaces(payload):
            for kind, token in _identifier_matches(text, known_ids):
                add(where + surface_path, kind, token, text)
            for match in _DISPLAY_ID_SPACES_RE.finditer(_normalise(text)):
                add(where + surface_path, "display id written with spaces", match.group(0), text)

    # Prose: \texttt{} forms never carry an identifier (I27).
    for match in re.finditer(r"\\(?:texttt|code|varname)\{([^{}]*)}", tex or ""):
        inner = match.group(1)
        for kind, token in _identifier_matches(
            inner.replace("\\_", "_").replace("\\&", "&"), known_ids
        ):
            add("paper.tex", kind, token, match.group(0)[:200])

    # Prose sentences that mention a display: the two I27 respellings (a
    # display id with spaces, a variable code inside a label phrase).
    display_words = re.compile(
        r"\b(?:figure|fig\.|plot|table|display|axis|legend|label|caption|note)\b",
        re.IGNORECASE,
    )
    prose_kinds = {
        "display id written with spaces",
        "respelled variable code",
        "dotted key",
    }
    for page_number, page_text in enumerate(pdf_pages, start=1):
        flat = _normalise(page_text)
        for sentence in re.split(r"(?<=[.!?])\s+", flat):
            if not display_words.search(sentence):
                continue
            for kind, token in _identifier_matches(sentence, known_ids):
                if kind not in prose_kinds:
                    continue
                add("paper.pdf p.{}".format(page_number), kind, token, sentence[:240])
    return findings


# ---------------------------------------------------------------------------
# Fact 5: display_claim_false (section 3.5)
# ---------------------------------------------------------------------------
_ABSENCE_RE = re.compile(
    r"(?:"
    r"could not be (?:generated|produced|shown|estimated|built|constructed|computed)"
    r"|(?:was|were|is|are) not (?:generated|produced|shown|reported|available|estimable|displayed)"
    r"|(?:was|were) marked (?:as )?not estimable"
    r"|not estimable"
    r"|no (?:figure|plot|table|display) files? (?:was|were) written"
    r"|failed to (?:generate|produce)"
    r"|(?:is|are) unavailable"
    r")",
    re.IGNORECASE,
)
_STOPWORDS = frozenset(
    {
        "with",
        "from",
        "the",
        "and",
        "before",
        "after",
        "against",
        "into",
        "over",
        "by",
        "of",
        "for",
        "at",
        "in",
        "on",
        "to",
        "a",
        "an",
        "per",
        "each",
        "every",
    }
)
#: Display-id aliases the prose uses instead of the registry title.
_DISPLAY_ALIASES = {
    "cau_fig1_forest": ("forest plot", "forest plot of effect estimates", "forest"),
    "cau_fig2_love": (
        "love plot",
        "love-plot",
        "standardized mean differences before and after",
        "mean differences",
    ),
    "cau_fig3_overlap": ("overlap plot", "propensity score overlap", "overlap"),
    "psy_fig1_loadings": ("loadings figure", "standardized loadings", "loadings plot", "loadings"),
    "psy_fig2_dif": ("dif figure", "dif effect", "differential item functioning", "dif"),
    "psy_fig1_information": ("information curve", "test information", "information"),
    "psy_fig_a2_information_by_group": (
        "information curve",
        "information by group",
        "information",
    ),
    "pred_fig1_roc_pr": (
        "roc",
        "receiver-operating",
        "receiver operating",
        "precision-recall",
        "precision recall",
    ),
    "pred_fig2_calibration": ("calibration curve", "calibration plot", "calibration"),
    "pred_fig3_attribution": (
        "attribution plot",
        "attribution figure",
        "feature attribution",
        "attribution",
    ),
}


def _display_catalogue(tex: str, spec: dict) -> dict[str, dict[str, Any]]:
    """Every display the spec requires or the released paper.tex places.

    The catalogue is derived from the spec (the display plan) and from the
    floats in the released paper.tex; no producer reads finalize.json
    (Phase 1h section 3, J20/J21: absent on a first run, stale on a rerun).
    """
    catalogue: dict[str, dict[str, Any]] = {}
    try:
        from src.figure_contract import required_displays_for

        for entry in required_displays_for(spec or {}):
            display_id = str(entry.get("id") or "")
            if display_id:
                catalogue[display_id] = {
                    "kind": str(entry.get("kind") or ""),
                    "title": str(entry.get("title") or ""),
                    "required": bool(entry.get("required", True)),
                }
    except Exception:  # noqa: BLE001 - a missing contract leaves the floats
        pass
    for display_id, kind in _float_display_ids(tex).items():
        catalogue.setdefault(
            display_id, {"kind": kind, "title": "", "required": True}
        )
    return catalogue


def _display_keywords(display_id: str, title: str) -> set[str]:
    words = {
        word.lower()
        for word in re.findall(r"[A-Za-z][A-Za-z\-]{3,}", title or "")
        if word.lower() not in _STOPWORDS
    }
    for alias in _DISPLAY_ALIASES.get(display_id, ()):
        if " " not in alias:
            words.add(alias)
    return words


def _mentions_display(sentence: str, display_id: str, title: str) -> bool:
    lowered = sentence.lower()
    respelled = display_id.replace("_", " ").lower()
    if len(respelled) > 6 and respelled in lowered:
        return True
    for alias in _DISPLAY_ALIASES.get(display_id, ()):
        if alias in lowered:
            return True
    keywords = _display_keywords(display_id, title)
    if not keywords:
        return False
    hits = sum(1 for word in keywords if re.search(r"\b" + re.escape(word) + r"\b", lowered))
    return hits >= max(1, (len(keywords) + 2) // 3)


def _placed_displays(tex: str, catalogue: dict[str, Any]) -> set[str]:
    """The catalogue displays the released paper.tex actually places.

    Placement comes from the float environments' own labels (and a legacy
    input of a generated table), never from finalize.json's stored placement
    list (Phase 1h J20/J21).  A display the plan names but the paper never
    floats is not placed, so a claim about it is not a false display claim.
    """
    floating = _float_display_ids(tex)
    return {
        display_id for display_id in catalogue if display_id in floating
    }


#: Display nouns a claim sentence can attach an absence predicate to.  The
#: plural and compound forms matter: the Phase 1g detector missed "figures"
#: and "dotplot", so a sentence about two dotplots was bound to the loadings
#: and DIF TABLES (auditor-labelled false positives, Phase 1h 5.1).
_DISPLAY_NOUN_RE = re.compile(
    r"\b(?P<noun>figures?|figs?\.|tables?|displays?|dot[ -]?plots?|plots?|"
    r"curves?|graphs?|diagrams?|charts?)\b",
    re.IGNORECASE,
)
_TABLE_NOUN_RE = re.compile(r"\btables?\b", re.IGNORECASE)
_CLAIM_CLAUSE_SPLIT_RE = re.compile(r"(?<=[;:])\s+")
#: A later clause that says the display IS printed ("...carry the
#: corresponding information", "...are shown") means the sentence does not
#: assert the display is missing (the Phase 1g detector read the first clause
#: and bound the second clause's display).
_AFFIRM_RE = re.compile(
    r"\b(?:carry|carries|show|shows|shown|report|reports|reported|present|"
    r"presents|appear|appears|displayed|printed)\b",
    re.IGNORECASE,
)


def _display_noun_kind(noun: str) -> str:
    lowered = str(noun or "").lower()
    if lowered.startswith("table"):
        return "table"
    if lowered.startswith("display"):
        return ""
    return "figure"


def _display_claim_clause(
    sentence: str,
) -> Optional[tuple[str, int, str]]:
    """(claim clause, absence-predicate offset, claimed kind) or None.

    A sentence is a display-absence claim only when an absence predicate has a
    DISPLAY NOUN BEFORE IT in the same clause: "the love plot could not be
    generated" claims a display; "Subgroup Differences Could Not Be Estimated
    The table records ..." does not (its table noun follows the predicate and
    belongs to a different statement).
    """
    for clause in _CLAIM_CLAUSE_SPLIT_RE.split(sentence):
        match = _ABSENCE_RE.search(clause)
        if match is None:
            continue
        nouns = [
            noun for noun in _DISPLAY_NOUN_RE.finditer(clause[: match.start()])
        ]
        if not nouns:
            continue
        kind = _display_noun_kind(nouns[-1].group("noun"))
        if not kind:
            kinds = {
                _display_noun_kind(noun.group("noun")) for noun in nouns
            } - {""}
            kind = "figure" if "figure" in kinds else "table"
        return clause, match.start(), kind
    return None


def _claim_binds_display(
    sentence: str, display_id: str, title: str, kind: str
) -> bool:
    """Whether the claim sentence's own words name this display.

    A table binds only when the sentence names a table and carries at least two
    of its title words; a figure binds through its title, its aliases or the
    display id written with spaces.  Nothing binds on one generic keyword like
    "Subgroup".
    """
    lowered = sentence.lower()
    respelled = display_id.replace("_", " ").lower()
    if len(respelled) > 6 and respelled in lowered:
        return True
    aliases = _DISPLAY_ALIASES.get(display_id, ())
    if any(alias in lowered for alias in aliases):
        return True
    if kind == "table":
        if not _TABLE_NOUN_RE.search(lowered):
            return False
        words = [
            word
            for word in re.findall(r"[a-z][a-z-]{3,}", (title or "").lower())
            if word not in _STOPWORDS
        ]
        hits = sum(
            1
            for word in words
            if re.search(r"\b" + re.escape(word) + r"\b", lowered)
        )
        return hits >= 2 or ((title or "").lower() in lowered)
    return _mentions_display(sentence, display_id, title)


def _collect_display_claim_false(
    output_dir: str,
    tex: str,
    spec: dict,
    pdf_pages: list[str],
) -> list[dict[str, Any]]:
    """A placed display that the released text says is missing.

    Phase 1h 5.1: the Phase 1g binding was too loose and produced auditor-
    labelled false positives (18/24 true).  The fix is the binding rule, not a
    narrowing of the fact: a sentence binds only to the display its own subject
    names, and only when it attaches an absence predicate to a display noun.
    A later affirming clause does NOT cancel the claim: the Phase 1i independent
    auditor labelled the DRP r0 limitation sentence TRUE (it says the attribution
    plot was not generated while page 7 prints a feature-attribution figure), so
    the 1h suppression rule that hid it was reverted.
    """
    findings: list[dict[str, Any]] = []
    catalogue = _display_catalogue(tex, spec)
    if not catalogue:
        return findings
    placed = _placed_displays(tex, catalogue)
    if not placed:
        return findings
    sentences: list[tuple[int, str]] = []
    for page_number, page_text in enumerate(pdf_pages, start=1):
        flat = _normalise(page_text)
        for sentence in re.split(r"(?<=[.!?])\s+", flat):
            if sentence:
                sentences.append((page_number, sentence))
    seen: set[tuple[str, int]] = set()
    for index, (page_number, sentence) in enumerate(sentences):
        claim = _display_claim_clause(sentence)
        claim_sentence = sentence
        if claim is None:
            # "Two display failures should be recorded." The next sentence
            # carries the claim; binding uses that sentence's own words.
            following = sentences[index + 1][1] if index + 1 < len(sentences) else ""
            claim = _display_claim_clause(following)
            if claim is None:
                continue
            claim_sentence = following
        _clause, _predicate_start, kind = claim
        for display_id, entry in sorted(catalogue.items()):
            if str(entry.get("kind") or "") != kind:
                continue
            if display_id not in placed:
                continue
            title = str(entry.get("title") or "")
            if not _claim_binds_display(claim_sentence, display_id, title, kind):
                continue
            key = (display_id, page_number)
            if key in seen:
                continue
            seen.add(key)
            findings.append(
                _finding(
                    DISPLAY_CLAIM_FALSE,
                    "the paper says a display is missing while it is placed: {} "
                    "(paper.pdf p.{})".format(display_id, page_number),
                    "paper.pdf p.{}".format(page_number),
                    claim_sentence[:300],
                )
            )
    return findings





# ---------------------------------------------------------------------------
# The collector finalize calls
# ---------------------------------------------------------------------------
def collect_table_findings(
    output_dir: str,
    config: dict,
    tex: str,
    results: dict,
    spec: dict,
) -> list[dict[str, Any]]:
    """Every table/display fact of Phase 1g sections 3.1-3.6.

    Raises when the released artifacts cannot be read (no paper.pdf, no
    paper.log); finalize records that as check_battery_error -- an unknown is
    not a clean result.
    """
    output_dir = str(output_dir)
    results = results if isinstance(results, dict) else {}
    spec = spec if isinstance(spec, dict) else {}
    data_report = _read_json(os.path.join(output_dir, "data_report.json")) or {}
    contexts = _table_contexts(output_dir, spec, results, data_report)
    pdf_pages = _pdf_pages(output_dir)
    pdf = _open_pdf(output_dir)
    try:
        findings: list[dict[str, Any]] = []
        findings.extend(_collect_table_overflow(output_dir, tex or "", contexts, pdf))
        findings.extend(_collect_table_text_mismatch(contexts, pdf))
        findings.extend(_collect_impossible_values(contexts))
        findings.extend(
            _collect_identifier_in_display(
                output_dir, tex or "", spec, contexts, pdf_pages
            )
        )
        findings.extend(_collect_display_claim_false(output_dir, tex or "", spec, pdf_pages))
        findings.extend(_collect_display_note_false(tex or "", contexts))
        return findings
    finally:
        try:
            pdf.close()
        except Exception:  # noqa: BLE001 - closing a read-only document
            pass
