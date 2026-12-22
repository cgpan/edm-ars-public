"""Deterministic manuscript assembler (Phase 1e section 2.5).

The Writer emits prose, subsection headings, inline and display math, citation
and cross-reference commands, and display placeholders only:

    [[FIGURE:<id>]]
    [[TABLE:<id>]]

This module turns that restricted output plus the run's own artifacts (figure
sidecars, generated tables, numbers.tex) into the final paper.tex against the
journal template. It is deterministic: no model is asked to assemble or repair
the whole document (that whole-document repair step is removed in Phase 1e).

Design rules implemented here (owner instructions):
  * floats are placed after their first mention, in order of first mention;
  * every section ends with a float barrier;
  * figures are included at final size (<= 6.5 in wide, <= 7 in tall) and never
    rescaled by the assembler later;
  * the APA figure/table caption is Figure/Table N (bold) + italic title-case
    title + a Note paragraph generated from the sidecar;
  * the running head (short title) is whole words, <= 50 characters, no
    ellipsis;
  * a display the Writer never cites is reported to the check battery, never
    silently dropped;
  * a missing display placeholder never loses the display: it is placed after
    the first paragraph that mentions it.
"""
from __future__ import annotations

import json
import os
import re
from collections.abc import Mapping, Sequence
from typing import Any, Iterable, Optional

#: Small words APA title case leaves lower-case (unless first or last word).
_SMALL_WORDS = {
    "a", "an", "and", "as", "at", "but", "by", "for", "in", "nor", "of",
    "off", "on", "or", "per", "so", "the", "to", "up", "via", "yet",
}

_FIG_PLACEHOLDER = re.compile(r"^[ \t]*\[\[FIGURE:([A-Za-z0-9_.:\-]+)\]\][ \t]*$", re.MULTILINE)
_TAB_PLACEHOLDER = re.compile(r"^[ \t]*\[\[TABLE:([A-Za-z0-9_.:\-]+)\]\][ \t]*$", re.MULTILINE)

_FIG_ENV = re.compile(r"\\begin\{figure\*?\}.*?\\end\{figure\*?\}", re.DOTALL)
_TAB_ENV = re.compile(r"\\begin\{table\*?\}.*?\\end\{table\*?\}", re.DOTALL)
_CAPTION = re.compile(r"\\caption(?:\[[^\]]*\])?\{(?P<body>(?:[^{}]|\{[^{}]*\})*)\}", re.DOTALL)
_LABEL = re.compile(r"\\label\{(?P<label>[^{}]+)\}")
_GRAPHIC = re.compile(r"\\includegraphics(?:\[[^\]]*\])?\{(?P<path>[^{}]+)\}")
_TABLE_INPUT = re.compile(r"\\input\{(?P<path>[^{}]+)\}")

_FIG_SIZE = "width=6.5in,height=7in,keepaspectratio"


# ---------------------------------------------------------------------------
# Text helpers
# ---------------------------------------------------------------------------
def _strip_tex(text: str) -> str:
    """Remove LaTeX commands and braces for length and mention checks."""
    text = re.sub(r"\\[A-Za-z]+\*?(?:\[[^\]]*\])?", " ", text)
    text = text.replace("{", " ").replace("}", " ")
    return re.sub(r"\s+", " ", text).strip()


def apa_title_case(title: str) -> str:
    """APA title case: major words capitalised, small words lower-case.

    The first and last word are always capitalised. Words already containing a
    capital letter after the first character (acronyms, proper nouns) are left
    alone. Colons and question marks capitalise the following word.
    """
    words = str(title or "").strip().split()
    if not words:
        return ""
    out: list[str] = []
    force = True
    for i, raw_word in enumerate(words):
        word = raw_word
        core = re.sub(r"^[\(\"\'\u2014\u2013\-]+|[\)\"\'\u2014\u2013:;,\.?!]+$", "", word)
        is_small = core.lower() in _SMALL_WORDS
        last = i == len(words) - 1
        if force or last or not is_small:
            if core and not any(c.isupper() for c in core[1:]):
                if core[:1].isalpha():
                    word = word.replace(core, core[:1].upper() + core[1:], 1)
        else:
            if core and not any(c.isupper() for c in core):
                word = word.replace(core, core.lower(), 1)
        word = re.sub(r"-([a-z])", lambda m: "-" + m.group(1).upper(), word)
        out.append(word)
        force = bool(re.search(r"[:?!]$", raw_word))
    return " ".join(out)


def running_head(title: str, max_chars: int = 50) -> str:
    """Whole-word running head of at most max_chars, never an ellipsis.

    Deterministic, so the field is reproducible; the Writer may supply its own
    short title, but a cut or over-long one fails the check and this function
    is the fallback used by the assembler.
    """
    words = re.findall(r"[A-Za-z0-9][A-Za-z0-9\'\-:]*", _strip_tex(title))
    chosen: list[str] = []
    total = 0
    for word in words:
        extra = len(word) + (1 if chosen else 0)
        if total + extra > max_chars:
            break
        chosen.append(word)
        total += extra
    while chosen and chosen[-1].lower().rstrip(":;,.!?") in _SMALL_WORDS:
        chosen.pop()
    if chosen:
        chosen[-1] = chosen[-1].rstrip(":;,.!?")
        head = " ".join(chosen)
        plain_title = re.sub(r"\s+", " ", _strip_tex(title)).strip()
        if len(plain_title) > max_chars and plain_title.lower().startswith(head.lower()):
            # 4.6: a running head is not a cut prefix of a long full title. Prefer
            # the subtitle after a colon; otherwise drop leading words until the
            # head no longer reads as a truncation.
            words_left = list(words)
            subtitle_match = re.search(r":\s+", plain_title)
            if subtitle_match:
                subtitle = plain_title[subtitle_match.end():].strip()
                subtitle_words = re.findall(r"[A-Za-z0-9][A-Za-z0-9\'\-:]*", subtitle)
                if subtitle_words:
                    words_left = subtitle_words
                    head = ""
            if not head:
                chosen = []
                total = 0
                for word in words_left:
                    extra = len(word) + (1 if chosen else 0)
                    if total + extra > max_chars:
                        break
                    chosen.append(word)
                    total += extra
                while chosen and chosen[-1].lower().rstrip(":;,.!?") in _SMALL_WORDS:
                    chosen.pop()
                if chosen:
                    chosen[-1] = chosen[-1].rstrip(":;,.!?")
                    head = " ".join(chosen)
            offset = 0
            while head and plain_title.lower().startswith(head.lower()) and words:
                offset += 1
                if offset >= len(words):
                    break
                chosen = []
                total = 0
                for word in words[offset:]:
                    extra = len(word) + (1 if chosen else 0)
                    if total + extra > max_chars:
                        break
                    chosen.append(word)
                    total += extra
                while chosen and chosen[-1].lower().rstrip(":;,.!?") in _SMALL_WORDS:
                    chosen.pop()
                if chosen:
                    chosen[-1] = chosen[-1].rstrip(":;,.!?")
                    head = " ".join(chosen)
                else:
                    head = ""
            if head:
                return head
        if head:
            return head
    return "Automated Research"


# ---------------------------------------------------------------------------
# Front matter
# ---------------------------------------------------------------------------
def _extract_braced(text: str, command: str) -> str:
    pattern = re.compile(re.escape(command) + r"\s*\{", re.DOTALL)
    match = pattern.search(text)
    if not match:
        return ""
    depth = 1
    i = match.end()
    start = i
    while i < len(text) and depth:
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
        i += 1
    return text[start:i - 1].strip() if depth == 0 else ""


def split_front_matter(front: str) -> dict[str, str]:
    """Extract title, abstract, keywords, authors, and an optional short title."""
    text = str(front or "")
    title = _extract_braced(text, r"\title")
    short = _extract_braced(text, r"\shorttitle")
    keywords = _extract_braced(text, r"\keywords")
    authors = _extract_braced(text, r"\authorsnames")
    abstract_env = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", text, re.DOTALL)
    if abstract_env:
        abstract = abstract_env.group(1).strip()
    else:
        abstract = _extract_braced(text, r"\abstract")
    return {
        "title": title,
        "shorttitle": short,
        "abstract": abstract,
        "keywords": keywords,
        "authors": authors,
    }


def resolve_author_byline(authors: Any = None, front_authors: str = "") -> str:
    """Resolve the manuscript author byline from ``config['paper']['authors']`` or front matter.

    Defaults to ``"EDM-ARS"`` when unconfigured so all legacy unit tests remain unchanged.
    """
    if isinstance(authors, str) and authors.strip():
        return authors.strip()
    if isinstance(authors, (list, tuple)):
        names = [str(a).strip() for a in authors if str(a).strip()]
        if names:
            return ", ".join(names)
    if authors is None and isinstance(front_authors, str):
        cleaned_front = front_authors.strip()
        if cleaned_front and "%%PLACEHOLDER:" not in cleaned_front:
            return cleaned_front
    return "EDM-ARS"


# ---------------------------------------------------------------------------
# Display entries
# ---------------------------------------------------------------------------
def _figure_id_from_sidecar(sidecar: dict, output_dir: str) -> str:
    explicit = str(sidecar.get("id") or "").strip()
    if explicit:
        return explicit
    stem = os.path.splitext(os.path.basename(str(sidecar.get("file") or "")))[0]
    return re.sub(r"[^A-Za-z0-9_.:-]+", "_", stem) or "figure"


def _resolve_graphic(sidecar: dict, output_dir: str) -> Optional[str]:
    """Prefer the vector PDF written by the certified helper."""
    candidates: list[str] = []
    for key in ("pdf", "vector_pdf", "graphic", "file"):
        value = sidecar.get(key)
        if value:
            candidates.append(str(value))
    for candidate in list(candidates):
        stem, ext = os.path.splitext(candidate)
        if ext.lower() != ".pdf":
            candidates.append(stem + ".pdf")
    for candidate in candidates:
        path = candidate if os.path.isabs(candidate) else os.path.join(output_dir, candidate)
        if os.path.exists(path):
            return os.path.relpath(path, output_dir).replace(os.sep, "/")
    return None


def _first(values: Iterable[Any]) -> Any:
    for value in values:
        if value not in (None, "", [], {}):
            return value
    return None


def figure_display_entries(
    results: dict[str, Any],
    output_dir: str,
    *,
    required_ids: Iterable[str] = (),
    plan: Optional[dict[str, dict[str, Any]]] = None,
) -> list[dict[str, Any]]:
    """Normalise the run's figure sidecars into assembler display entries."""
    required = {str(i) for i in required_ids}
    plan = plan or {}
    entries: list[dict[str, Any]] = []
    seen: set[str] = set()
    # finalize passes results["figure_sidecars"] (parsed fig_*.json files
    # including ones just generated by the deterministic fallback). Old
    # results wrappers only carry figures_metadata; accept both, preferring the
    # on-disk sidecars because they are the artifacts the PDF will show.
    raw = results.get("figure_sidecars") or results.get("figures_metadata") or []
    if isinstance(raw, dict):
        raw = list(raw.values())
    for sidecar in raw:
        if not isinstance(sidecar, dict):
            continue
        figure_id = _figure_id_from_sidecar(sidecar, output_dir)
        if figure_id in seen:
            continue
        seen.add(figure_id)
        extra = plan.get(figure_id, {})
        graphic = extra.get("graphic") or _resolve_graphic(sidecar, output_dir)
        # 4.3: the helper's generated, encoding-validated title/note is the
        # caption the reader must see. A display-plan title is only a fallback
        # for a sidecar that does not carry one (the plan title cannot know, for
        # example, that trimming removed nobody and the figure has one panel).
        sidecar_title = _first([sidecar.get("apa_title"), sidecar.get("title"),
                                sidecar.get("caption"), sidecar.get("figure_title")])
        sidecar_note = sidecar.get("note")
        if _certified_sidecar(sidecar) and sidecar_title:
            title = sidecar_title
            note = sidecar_note if sidecar_note not in (None, "") else extra.get("note")
        else:
            title = _first([extra.get("title"), sidecar_title])
            note = _first([extra.get("note"), sidecar_note])
        if not note:
            note = _figure_note_from_sidecar(sidecar)
        entries.append(
            {
                "kind": "figure",
                "id": figure_id,
                "graphic": graphic,
                "title": apa_title_case(str(title or figure_id.replace("_", " "))),
                "note": str(note or ""),
                "required": figure_id in required or bool(extra.get("required")),
                "model": sidecar.get("model"),
                "n": sidecar.get("n"),
                "recorded": bool(sidecar.get("recorded")),
                "certified": _certified_sidecar(sidecar),
                "source": str(sidecar.get("source") or ""),
                "figure_kind": str(sidecar.get("kind") or ""),
                "estimand": str(sidecar.get("estimand") or ""),
                "encodings": sidecar.get("encodings") if isinstance(sidecar.get("encodings"), dict) else {},
                "truncated": (
                    (sidecar.get("encodings_v2") or {}).get("truncated")
                    if isinstance(sidecar.get("encodings_v2"), dict)
                    else None
                ),
                "citation": str(extra.get("citation") or ""),
                "appendix": bool(extra.get("appendix")),
                "main_text": bool(extra.get("main_text", True)),
            }
        )
    return entries




def _certified_sidecar(sidecar: dict[str, Any]) -> bool:
    """One route (section 4.2): only the certified helpers may make a figure.

    plot_helpers.py is the only certified producer; it stamps every sidecar it
    writes with source="plot_helpers" and recorded=true. A legacy Analyst PNG
    sidecar (source="results_inference", recorded=false) is not certified and
    never reaches the PDF.
    """
    source = str(sidecar.get("source") or "")
    if sidecar.get("recorded") is not True:
        return False
    # plot_helpers stamps every sidecar it writes. A sidecar with no source at
    # all cannot name a foreign producer; every pipeline producer does set one
    # (plot_helpers or the legacy results_inference builder), so this keeps
    # hand-built fixtures working without opening the production route.
    return source in ("", "plot_helpers")


def _plan_owned(display_id: str, plan: dict[str, dict[str, Any]], required: Iterable[str]) -> bool:
    """One route (4.2): a display is placeable only if the display plan owns it."""
    return str(display_id) in plan or str(display_id) in {str(item) for item in required}
def _figure_note_from_sidecar(sidecar: dict[str, Any]) -> str:
    """Deterministic APA note from recorded sidecar metadata."""
    parts: list[str] = []
    model = sidecar.get("model")
    if model:
        parts.append(f"Model: {model}.")
    sample = _first([sidecar.get("sample"), sidecar.get("partition"), sidecar.get("sample_or_partition")])
    n = sidecar.get("n")
    if sample or n is not None:
        bits = []
        if sample:
            bits.append(str(sample))
        if n is not None:
            bits.append(f"n = {n:,}" if isinstance(n, int) else f"n = {n}")
        parts.append("Sample: " + ", ".join(bits) + ".")
    estimand = sidecar.get("estimand")
    if estimand and estimand != "other":
        parts.append(f"Estimand: {estimand}.")
    encodings = sidecar.get("encodings")
    if isinstance(encodings, dict) and encodings:
        parts.append("Marks: " + "; ".join(f"{k} = {v}" for k, v in encodings.items()) + ".")
    elif isinstance(encodings, list) and encodings:
        parts.append("Marks: " + "; ".join(str(e) for e in encodings) + ".")
    binning = sidecar.get("binning")
    if isinstance(binning, dict) and binning.get("scheme") not in (None, "none"):
        parts.append(f"Binning: {binning.get('scheme')}, {binning.get('n_bins')} bins.")
    return " ".join(parts)


def table_display_entries(
    output_dir: str,
    *,
    required_ids: Iterable[str] = (),
    plan: Optional[dict[str, dict[str, Any]]] = None,
    results: Optional[dict[str, Any]] = None,
) -> list[dict[str, Any]]:
    """Normalise generated table files into assembler display entries."""
    required = {str(i) for i in required_ids}
    plan = plan or {}
    tables_dir = os.path.join(output_dir, "tables")
    entries: list[dict[str, Any]] = []
    if not os.path.isdir(tables_dir):
        return entries
    for name in sorted(os.listdir(tables_dir)):
        if not name.endswith(".tex"):
            continue
        stem = os.path.splitext(name)[0]
        extra = plan.get(stem) or plan.get("tab_" + stem) or {}
        # The display id is the plan id when present (spec display ids are
        # stable ids such as pred_tab1_sample); otherwise the file stem.
        table_id = str(extra.get("id") or stem)
        path = os.path.join(tables_dir, name)
        try:
            with open(path, encoding="utf-8") as fh:
                tex = fh.read()
        except OSError:
            continue
        caption_match = _CAPTION.search(tex)
        caption = _strip_tex(caption_match.group("body")) if caption_match else ""
        # Phase 1h section 4.1 (J11; PHASE1E_DISPLAY_PLAN section 2): for a
        # table float the table RECORD's caption and Note are the page text.
        # The 1g assembler preferred the display plan's one-line stipend and
        # only fell back to the record, so the rebuilt tables printed notes
        # naming statistics they did not show. The plan title/stipend is a
        # fallback for legacy tables that have no record.
        from src import tables as _tables

        payload = _tables.table_record_from_file(
            os.path.join(tables_dir, stem + ".json")
        ) or {}
        record_caption = str(payload.get("caption") or "").strip()
        record_note = str(payload.get("note") or "").strip()
        caption = _strip_tex(record_caption) if record_caption else caption
        title = _first([
            record_caption,
            extra.get("title"),
            caption,
            stem.replace("_", " "),
        ])
        title = str(title or "").rstrip(".")
        note = record_note or str(extra.get("note") or "")
        entry = {
            "kind": "table",
            "id": table_id,
            "output_dir": output_dir,
            "file": os.path.relpath(path, output_dir).replace(os.sep, "/"),
            "title": apa_title_case(str(title)),
            "note": note,
            "required": table_id in required or bool(extra.get("required")),
            "caption_latex": caption,
            "sidewaystable": bool((payload.get("layout") or {}).get("sidewaystable")),
        }
        # The fix trial (2026-11-11): a sample table whose record prints sizes
        # only is cited for what it holds. The registry phrase promises "the
        # outcome rate" whatever the builder printed (all eight recorded 1j
        # treatment-rule papers have the sentence above a table without it).
        sizes_only = _tables.sizes_only_citation(table_id, payload)
        if sizes_only:
            entry["citation"] = sizes_only
        entries.append(entry)
    return entries


def default_display_entries(
    results: dict[str, Any],
    output_dir: str,
    *,
    required_ids: Iterable[str] = (),
    plan: Optional[dict[str, dict[str, Any]]] = None,
) -> list[dict[str, Any]]:
    entries = figure_display_entries(results, output_dir, required_ids=required_ids, plan=plan)
    entries += table_display_entries(output_dir, required_ids=required_ids, plan=plan, results=results)
    return entries


# ---------------------------------------------------------------------------
# Float construction
# ---------------------------------------------------------------------------
def build_figure_float(entry: dict[str, Any], number: Optional[int] = None) -> str:
    """APA figure float: image, italic title, italic Note line (apa7 adds N)."""
    graphic = entry.get("graphic")
    if not graphic:
        return f"% MISSING GRAPHIC for display {entry.get('id')}\n"
    title = apa_title_case(str(entry.get("title") or ""))
    note = str(entry.get("note") or "").strip()
    if note.lower().startswith("note."):
        note = note[5:].strip()
    label = "fig:" + str(entry.get("id"))
    lines = [
        "\\begin{figure}[t]",
        "\\centering",
        "\\includegraphics[" + _FIG_SIZE + "]{" + str(graphic) + "}",
        "\\caption{\\textit{" + _escape_tex(title) + "}}",
        "\\label{" + label + "}",
    ]
    if note:
        # A minipage inside a float breaks apa7's endfloat handling
        # ("minipage ... ended by \\end{figure}", "Not in outer par mode").
        # The note is a plain paragraph after the caption.
        lines.append("\\par\\smallskip")
        lines.append(
            "{\\footnotesize\\noindent\\textit{Note.} "
            + _escape_tex(note)
            + "\\par}"
        )
    lines.append("\\end{figure}")
    return "\n".join(lines) + "\n"


def build_table_float(entry: dict[str, Any], number: Optional[int] = None) -> str:
    """APA table float: generated tabular (no vertical rules), italic title, note."""
    title = apa_title_case(str(entry.get("title") or ""))
    note = str(entry.get("note") or "").strip()
    label = "tab:" + str(entry.get("id"))
    use_sideways = bool(entry.get("sidewaystable"))
    float_open = "\\begin{sidewaystable}" if use_sideways else "\\begin{table}[t]"
    float_close = "\\end{sidewaystable}" if use_sideways else "\\end{table}"
    lines = [
        float_open,
        "\\begin{threeparttable}",
        "\\caption{\\textit{" + _escape_tex(title) + "}}",
        "\\label{" + label + "}",
    ]
    table_file = str(entry.get("file") or "")
    output_dir = str(entry.get("output_dir") or "")
    if table_file:
        body_tex = _table_body(entry, output_dir)
        lines.append(body_tex if body_tex else "\\input{" + os.path.splitext(table_file)[0] + "}")
    if note:
        # APA notes go in tablenotes: a minipage inside a float breaks apa7's
        # endfloat handling (compile errors: "minipage ... ended by
        # \\end{table}", "Not in outer par mode"), which cost a real PDF.
        lines.append("\\begin{tablenotes}\\footnotesize")
        lines.append("\\item \\textit{Note.} " + _escape_tex(note))
        lines.append("\\end{tablenotes}")
    lines.append("\\end{threeparttable}")
    lines.append(float_close)
    return "\n".join(lines) + "\n"


def _table_body(entry: dict[str, Any], output_dir: str) -> str:
    """Return the includable tabular body of a generated table file.

    tables.py historically wrote a complete table float (caption + label); the
    assembler owns the float and the APA rule set, so a full float is reduced to
    its tabular part here instead of requiring every producer to change.
    """
    table_file = str(entry.get("file") or "")
    path = table_file if os.path.isabs(table_file) else os.path.join(output_dir, table_file)
    try:
        with open(path, encoding="utf-8") as fh:
            tex = fh.read()
    except OSError:
        return ""
    if "\\begin{table}" not in tex and "\\begin{sidewaystable}" not in tex:
        return tex.strip()
    # Phase 1g 3.1: a p{}-wrapped or multi-panel body (two tabulars for panels)
    # must stay whole; a full float is reduced to its tabular body so the
    # assembler never nests a float inside its own threeparttable.
    start = tex.find("\\begin{threeparttable}")
    if start >= 0:
        end = tex.find("\\end{threeparttable}", start)
        body = (
            tex[start + len("\\begin{threeparttable}"):end]
            if end >= 0
            else tex
        )
    else:
        first = tex.find("\\begin{tabular")
        last = tex.rfind("\\end{tabular}")
        # Keep the producer's vertical-fit group.  tables.render_table_tex wraps
        # a tall tabular in {\small\linespread{1.0}\selectfont\renewcommand{\arraystretch}{1.0}
        # when its height plan needs it; extracting only \begin{tabular}...\end{tabular}
        # dropped that wrapper, so the assembled paper set the table at the apa7
        # 'man' double-spaced pitch and it overflowed the page (round-3 ho_cau
        # cau_tab1_balance: "Float too large for page by 332.8pt").
        prefix = ""
        if first >= 0:
            head = tex[:first]
            match = re.search(
                r"\{(?:\\(?:small|footnotesize|scriptsize))?"
                r"(?:\\linespread\{[^}]*\}\\selectfont"
                r"\\renewcommand\{\\arraystretch\}\{[^}]*\})?"
                r"(?:\\setlength\{\\tabcolsep\}\{[^}]*\})?\s*$",
                head,
            )
            if match and match.group(0).strip() != "{":
                prefix = match.group(0).strip()
        if first >= 0 and last >= 0:
            body = tex[first:last + len("\\end{tabular}")]
            if prefix:
                body = prefix + "\n" + body + "\n}"
        else:
            body = tex
    body = re.sub(r"\\caption\{(?:[^{}]|\{[^{}]*\})*\}", "", body)
    body = re.sub(r"\\label\{[^}]*\}", "", body)
    return body.strip()


def _escape_tex(text: str) -> str:
    """Escape plain text for a caption/note; existing escapes are left intact."""
    out = str(text)
    out = re.sub(r"(?<!\\)&", r"\\&", out)
    out = re.sub(r"(?<!\\)%", r"\\%", out)
    out = re.sub(r"(?<!\\)#", r"\\#", out)
    # Underscores in note prose are escaped later by the global LaTeX escape
    # pass, but a note reaches the float before that pass; keep it simple here.
    out = re.sub(r"(?<!\\)_", r"\\_", out)
    return out


# ---------------------------------------------------------------------------
# Section handling
# ---------------------------------------------------------------------------
def _section_name(tex: str, fallback: str) -> str:
    match = re.search(r"\\section\*?\{([^{}]+)\}", tex)
    return match.group(1).strip() if match else fallback


def _ensure_heading(tex: str, name: str) -> str:
    tex = tex.strip()
    heading = "\\section{" + name + "}"
    if re.search(r"\\section\*?\{\s*" + re.escape(name) + r"\s*\}", tex):
        return tex
    tex = re.sub(r"\\section\*?\{[^{}]*\}\s*", "", tex, count=1)
    return heading + "\n" + tex.lstrip()


def extract_float_environments(body: str) -> tuple[str, list[dict[str, Any]]]:
    """Remove model-typed figure/table floats from a section body.

    Returns (cleaned_body, extracted_floats). Extracted floats are matched to a
    display id by the label (fig:/tab: prefix) or by the graphic/table file name
    so a model-typed float cannot duplicate a generated display.
    """
    extracted: list[dict[str, Any]] = []

    def _grab(match: re.Match[str]) -> str:
        env = match.group(0)
        label_match = _LABEL.search(env)
        graph = _GRAPHIC.search(env)
        table_input = _TABLE_INPUT.search(env)
        display_id = ""
        if label_match:
            label = label_match.group("label").strip()
            display_id = re.sub(r"^(fig|tab):", "", label)
        elif graph:
            display_id = os.path.splitext(os.path.basename(graph.group("path").strip()))[0]
        elif table_input:
            display_id = "tab_" + os.path.splitext(os.path.basename(table_input.group("path").strip()))[0]
        caption_match = _CAPTION.search(env)
        extracted.append(
            {
                "id": display_id,
                "graphic": graph.group("path").strip() if graph else None,
                "table": table_input.group("path").strip() if table_input else None,
                "caption": _strip_tex(caption_match.group("body")) if caption_match else "",
                "env": env,
            }
        )
        return ""

    cleaned = _FIG_ENV.sub(_grab, body)
    cleaned = _TAB_ENV.sub(_grab, cleaned)
    return cleaned, extracted


# ---------------------------------------------------------------------------
# Exactly one Limitations section, at most one Future Directions section (5.2)
# ---------------------------------------------------------------------------
_HEADING_RE = re.compile(r"\\(section|subsection|subsubsection)(\*?)\{([^{}]*)\}")
_HEADING_RANK = {"section": 1, "subsection": 2, "subsubsection": 3}
_LIMITATION_KEYWORDS = ("limitation",)
_FUTURE_KEYWORDS = ("future direction", "future research", "future work", "future stud")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_STOPWORDS = frozenset(
    """the a an and or of to in on for with by as at is are was were be been
    being that this these those it its from not no which who whom whose than
    then so such but if we our they their there here what when where how can
    could should would may might must do does did has have had will also into
    over under between among more most less least very much many some any all
    each other only same own both few several nor too s t just""".split()
)
_DUPLICATE_OVERLAP = 0.65
_STRUCTURAL_CONTENT_RE = re.compile(
    r"\\begin\{(?:figure|table|longtable|equation|align|verbatim|lstlisting)"
)


def _heading_matches(title: str, keywords: Iterable[str]) -> bool:
    lowered = str(title or "").lower()
    return any(keyword in lowered for keyword in keywords)


def _plain_words(text: str) -> list[str]:
    cleaned = re.sub(
        r"\\[A-Za-z]+\*?(?:\[[^\]]*\])?(?:\{[^{}]*\})?", " ", str(text or "")
    )
    cleaned = re.sub(r"[{}$]", " ", cleaned)
    return re.findall(r"[A-Za-z][A-Za-z\u2019'-]*", cleaned)


def _sentence_tokens(text: str) -> set[str]:
    return {
        word.lower()
        for word in _plain_words(text)
        if len(word) >= 4 and word.lower() not in _STOPWORDS
    }


def _token_overlap(first: set[str], second: set[str]) -> float:
    if not first or not second:
        return 0.0
    return len(first & second) / min(len(first), len(second))


def _split_prose_sentences(text: str) -> list[str]:
    return [
        part.strip()
        for part in _SENTENCE_SPLIT_RE.split(str(text or ""))
        if part.strip()
    ]


def _plain_prose(tex: str) -> str:
    """Plain words of a section body, for duplicate comparison."""
    return re.sub(
        r"\\[A-Za-z]+\*?(?:\[[^\]]*\])?(?:\{[^{}]*\})?", " ", str(tex or "")
    )


def _sentence_references(text: str) -> list[set[str]]:
    references = []
    for sentence in _split_prose_sentences(_plain_prose(text)):
        tokens = _sentence_tokens(sentence)
        if tokens:
            references.append(tokens)
    return references


def _heading_blocks(body: str) -> list[dict[str, Any]]:
    """Every section/subsection heading in a body with its content block.

    A section body starts with its own section command; that heading is the
    section's name and is not a nested heading, so it is skipped here
    (counting it would report one extra section of every type).
    """
    matches = list(_HEADING_RE.finditer(body))
    if (
        matches
        and matches[0].group(1) == "section"
        and not body[: matches[0].start()].strip()
    ):
        matches = matches[1:]
    blocks: list[dict[str, Any]] = []
    for index, match in enumerate(matches):
        rank = _HEADING_RANK[match.group(1)]
        end = len(body)
        for later in matches[index + 1:]:
            if _HEADING_RANK[later.group(1)] <= rank:
                end = later.start()
                break
        blocks.append(
            {
                "level": match.group(1),
                "title": match.group(3).strip(),
                "start": match.start(),
                "end": end,
                "block": body[match.start():end],
            }
        )
    return blocks


def _block_content(block: dict[str, Any]) -> str:
    """The body of one heading block without its heading command."""
    text = str(block.get("block") or "").strip()
    match = _HEADING_RE.match(text)
    if match:
        text = text[match.end():]
    return text.strip()


def _strip_section_heading(body: str) -> str:
    stripped = str(body or "").lstrip()
    match = re.match(r"\\section\*?\{[^{}]*\}", stripped)
    if match:
        stripped = stripped[match.end():]
    return stripped.strip()


def _trailing_cut(body: str) -> int:
    cut = len(body)
    for marker in (
        r"\FloatBarrier",
        r"\printbibliography",
        r"\bibliography{",
        r"\end{document}",
    ):
        position = body.find(marker)
        if 0 <= position < cut:
            cut = position
    return cut


def _insert_content(body: str, content: str) -> str:
    """Insert merged content before a trailing Future heading or command."""
    content = str(content or "").strip()
    if not content:
        return body
    insertion = _trailing_cut(body)
    for block in _heading_blocks(body):
        if _heading_matches(block["title"], _FUTURE_KEYWORDS):
            if block["start"] < insertion:
                insertion = block["start"]
            break
    head = body[:insertion].rstrip()
    tail = body[insertion:].lstrip()
    merged = (head + "\n\n" if head else "") + content + "\n\n" + tail
    return merged.rstrip() + "\n"


def _flat(text: str) -> str:
    return re.sub(r"\s+", " ", str(text or "")).strip()


def _paragraph_sentences(paragraph: str) -> list[str]:
    """The sentences of one paragraph as written, white space flattened.

    The LaTeX stays: a sentence with another \\val key is another sentence. A
    display placeholder ([[FIGURE:id]], [[TABLE:id]]) is a place for a float
    and never a sentence; it is taken out before the split.
    """
    prose = _PLACEHOLDER_RE.sub(" ", str(paragraph or ""))
    return [flat for flat in (_flat(part) for part in _split_prose_sentences(prose)) if flat]


def _body_sentences(body: str) -> set[str]:
    """Every sentence of a section body as written, for word-for-word comparison."""
    held: set[str] = set()
    for paragraph in re.split(r"\n\s*\n", _HEADING_RE.sub("\n\n", str(body or ""))):
        held.update(_paragraph_sentences(paragraph))
    return held


def _restating_sentences(
    sentences: list[str], reference: list[set[str]]
) -> tuple[list[str], list[set[str]]]:
    """Which sentences restate a reference sentence by the weak test. Counted, never acted on.

    The test is 65 percent of the content words of the shorter of two
    sentences, with no floor on length, and it does not see a \\val key. Until
    batch 28 it decided which sentences were dropped. It now only fills the
    record's count of restating sentences that stay in the paper.
    """
    restating: list[str] = []
    token_sets: list[set[str]] = []
    for sentence in sentences:
        tokens = _sentence_tokens(sentence)
        if not tokens:
            continue
        token_sets.append(tokens)
        if any(
            _token_overlap(tokens, existing) >= _DUPLICATE_OVERLAP
            for existing in reference
        ):
            restating.append(sentence)
    return restating, token_sets


def _merge_into_section(
    sections: list[dict[str, Any]],
    target: int,
    content: str,
    record: dict[str, Any],
) -> None:
    """Move stray prose into the target section, a paragraph at a time.

    Phase 1j batch 28. A paragraph moves whole, as the Writer wrote it, or it
    is left out of the paper; no sentence is taken out of a paragraph. It is
    left out only when every one of its sentences stands word for word in the
    section already (white space aside, keys included): in the section's own
    text or in a paragraph moved before it. That is the one case in which
    nothing can be lost. On the 60 recorded 1j runs it is the second copy of
    a passage the Writer wrote twice.

    Until this batch the sentences that "restate" a sentence of the section
    were dropped one by one and the rest of the paragraph moved: 559 sentences
    in those runs, leaving 285 paragraphs with holes ("Two further limitations
    bound the claim. And the run was configured ..."). The test for
    "restates" is too weak to delete on (_restating_sentences); it could not
    tell "a maximum of \\val{...max}" from "a minimum of \\val{...min}".

    A placeholder is never a sentence and is never left behind: the
    placeholders of a paragraph that is left out are moved on their own
    lines. A paragraph that holds a display block (an equation, a listing)
    moves whole and is compared with nothing. A deeper heading that stands
    as a paragraph of its own is compared like a sentence: its second
    word-for-word copy in a stray block is left out, and the paragraphs
    under both copies move.
    """
    content = str(content or "").strip()
    if not content:
        return
    target_body = str(sections[target].get("body") or "")
    held = _body_sentences(target_body)
    reference = _sentence_references(_PLACEHOLDER_RE.sub(" ", target_body))
    merged: list[str] = []
    moved = 0
    for paragraph in re.split(r"\n\s*\n", content):
        paragraph = paragraph.strip()
        if not paragraph:
            continue
        if _STRUCTURAL_CONTENT_RE.search(paragraph):
            merged.append(paragraph)
            moved += 1
            continue
        sentences = _paragraph_sentences(paragraph)
        if sentences and all(sentence in held for sentence in sentences):
            record["n_paragraphs_left_out"] += 1
            record["n_duplicate_sentences_dropped"] += len(sentences)
            for sentence in sentences:
                if len(record["duplicate_sentences"]) < 20:
                    record["duplicate_sentences"].append(sentence[:300])
            if len(record["paragraphs_left_out"]) < 20:
                record["paragraphs_left_out"].append(
                    {"n_sentences": len(sentences), "text": _flat(paragraph)[:300]}
                )
            for match in _PLACEHOLDER_RE.finditer(paragraph):
                merged.append(match.group(0))
            continue
        restating, token_sets = _restating_sentences(sentences, reference)
        merged.append(paragraph)
        moved += 1
        record["n_restating_sentences_kept"] += len(restating)
        reference.extend(token_sets)
        held.update(sentences)
    if not merged:
        return
    sections[target]["body"] = _insert_content(target_body, "\n\n".join(merged))
    record["moved_paragraphs"] += moved


def _top_section_index(
    sections: list[dict[str, Any]], keywords: Sequence[str]
) -> Optional[int]:
    for index, section in enumerate(sections):
        if _heading_matches(str(section.get("name") or ""), keywords):
            return index
    return None


def _heading_units(
    sections: list[dict[str, Any]], keywords: Sequence[str]
) -> list[tuple[str, int, Optional[dict[str, Any]]]]:
    """Matching headings in document order: ('top', index, None) or ('body', index, block)."""
    units: list[tuple[str, int, Optional[dict[str, Any]]]] = []
    for index, section in enumerate(sections):
        if _heading_matches(str(section.get("name") or ""), keywords):
            units.append(("top", index, None))
        for block in _heading_blocks(str(section.get("body") or "")):
            if _heading_matches(block["title"], keywords):
                units.append(("body", index, block))
    return units


def _remove_body_block(
    sections: list[dict[str, Any]], index: int, block: dict[str, Any]
) -> None:
    body = str(sections[index].get("body") or "")
    remaining = (body[: block["start"]] + body[block["end"]:]).strip()
    sections[index]["body"] = remaining + "\n" if remaining else ""


def _remove_body_heading(
    sections: list[dict[str, Any]], index: int, block: dict[str, Any]
) -> bool:
    """Take one heading command out of a section body; its content stays in place.

    Phase 1j batch 26. The two callers below record "content kept", and until
    this batch they called _remove_body_block, which cuts the heading AND the
    block under it: 54 such actions in 47 of the 60 recorded 1j runs, 332
    sentences in those blocks before the step and 3 after it. The passages
    merged in from other sections had been de-duplicated against that block, so
    a sentence the two shared was then in the paper nowhere.

    Returns False, and changes nothing, when no heading command stands at the
    block's start (the body moved under the caller): removing text on a guess
    is the defect this replaces.
    """
    body = str(sections[index].get("body") or "")
    start = int(block["start"])
    match = _HEADING_RE.match(body, start)
    if match is None:
        return False
    head = body[:start].rstrip()
    tail = body[match.end():].lstrip()
    joined = head + "\n\n" + tail if head and tail else head or tail
    sections[index]["body"] = joined.rstrip() + "\n" if joined.strip() else ""
    return True


def _merge_extra_unit(
    sections: list[dict[str, Any]],
    unit: tuple[str, int, Optional[dict[str, Any]]],
    target: int,
    record: dict[str, Any],
) -> int:
    """Merge one extra matching heading into the target section; return new target."""
    kind, index, block = unit
    if kind == "top":
        if index == target:
            return target
        content = _strip_section_heading(str(sections[index].get("body") or ""))
        _merge_into_section(sections, target, content, record)
        del sections[index]
        if index < target:
            target -= 1
        return target
    if block is None:
        return target
    if index == target:
        # The duplicate heading already sits inside the unique section: drop the
        # heading, keep its content where it is (nothing moves).
        if not _remove_body_heading(sections, index, block):
            warning = (
                "a duplicate heading inside its own section could not be "
                "located and was left as it is: \\"
                + str(block["level"]) + "{" + str(block["title"]) + "}"
            )
            if warning not in record["warnings"]:
                record["warnings"].append(warning)
            return target
        record["merged_headings"].append(
            {
                "heading": "\\" + str(block["level"]) + "{" + str(block["title"]) + "}",
                "action": "duplicate heading removed; content kept in the unique section",
            }
        )
        return target
    content = _block_content(block)
    _remove_body_block(sections, index, block)
    _merge_into_section(sections, target, content, record)
    record["merged_headings"].append(
        {
            "heading": "\\" + str(block["level"]) + "{" + str(block["title"]) + "}",
            "action": "content merged into \\section{"
            + str(sections[target].get("name"))
            + "}",
        }
    )
    return target


def _enforce_limitations(
    sections: list[dict[str, Any]], record: dict[str, Any]
) -> Optional[int]:
    """One Limitations section; stray subsections merge into it."""
    target = _top_section_index(sections, _LIMITATION_KEYWORDS)
    if target is None:
        units = _heading_units(sections, _LIMITATION_KEYWORDS)
        if not units:
            record["warnings"].append(
                "no Limitations heading in the manuscript: nothing to enforce"
            )
            return None
        # Promote the first stray limitation heading to its own section.
        kind, index, block = units[0]
        if kind == "top" or block is None:
            return None
        content = _block_content(block)
        _remove_body_block(sections, index, block)
        title = str(block["title"])
        sections.insert(
            index + 1,
            {"name": title, "body": "\\section{" + title + "}\n\n" + content},
        )
        target = index + 1
        record["merged_headings"].append(
            {
                "heading": "\\" + str(block["level"]) + "{" + title + "}",
                "action": "promoted to \\section",
            }
        )
    for _ in range(50):
        units = _heading_units(sections, _LIMITATION_KEYWORDS)
        if len(units) <= 1:
            break
        extra = None
        for unit in units:
            if unit[0] == "top" and unit[1] == target:
                continue
            extra = unit
            break
        if extra is None:
            break
        target = _merge_extra_unit(sections, extra, target, record)
    return target


def _enforce_future_directions(
    sections: list[dict[str, Any]], record: dict[str, Any]
) -> Optional[int]:
    """At most one Future Directions section; extras keep their content."""
    target = _top_section_index(sections, _FUTURE_KEYWORDS)
    for _ in range(50):
        units = _heading_units(sections, _FUTURE_KEYWORDS)
        if len(units) <= 1:
            break
        keep = ("top", target, None) if target is not None else units[0]
        extra = None
        for unit in units:
            same = (
                unit[0] == keep[0]
                and unit[1] == keep[1]
                and (
                    unit[2] is None
                    or keep[2] is None
                    or unit[2]["start"] == keep[2]["start"]
                )
            )
            if same:
                continue
            extra = unit
            break
        if extra is None:
            break
        home = target if target is not None else units[0][1]
        if extra[0] == "body" and extra[2] is not None and extra[1] != home:
            # Phase 1j batch 28. A Future passage in another section stays
            # where the Writer put it; only its heading is taken out. Moved
            # into the unique section it stood beside that section's own list
            # of future work: two lists in one section, in up to 42 of the
            # 60 recorded 1j runs. (A heading that also names limitations never
            # reaches this point: the Limitations pass has merged it.)
            if not _remove_body_heading(sections, extra[1], extra[2]):
                record["warnings"].append(
                    "a stray Future Directions heading could not be located "
                    "and was left as it is"
                )
                break
            record["merged_headings"].append(
                {
                    "heading": "\\" + str(extra[2]["level"]) + "{"
                    + str(extra[2]["title"]) + "}",
                    "action": "stray Future Directions heading removed; "
                    "content kept where it stands",
                }
            )
            continue
        if target is None:
            source = units[0][1]
            if extra[0] == "body" and extra[1] == source and extra[2] is not None:
                if not _remove_body_heading(sections, extra[1], extra[2]):
                    record["warnings"].append(
                        "a duplicate Future Directions heading could not be "
                        "located and was left as it is"
                    )
                    break
                record["merged_headings"].append(
                    {
                        "heading": "\\" + str(extra[2]["level"]) + "{"
                        + str(extra[2]["title"]) + "}",
                        "action": "duplicate Future Directions heading removed; content kept",
                    }
                )
            else:
                _merge_extra_unit(sections, extra, source, record)
            continue
        target = _merge_extra_unit(sections, extra, target, record)
    return target


def _count_sections(sections: list[dict[str, Any]]) -> dict[str, int]:
    limitations = 0
    future = 0
    for section in sections:
        if _heading_matches(str(section.get("name") or ""), _LIMITATION_KEYWORDS):
            limitations += 1
        if _heading_matches(str(section.get("name") or ""), _FUTURE_KEYWORDS):
            future += 1
        for block in _heading_blocks(str(section.get("body") or "")):
            if _heading_matches(block["title"], _LIMITATION_KEYWORDS):
                limitations += 1
            if _heading_matches(block["title"], _FUTURE_KEYWORDS):
                future += 1
    return {"limitations": limitations, "future_directions": future}


def enforce_single_sections(
    sections: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Enforce one Limitations section and at most one Future Directions section.

    Owner instruction 1f section 5.2 (1e section 4.4): a Limitations or Future
    Directions subsection that appears somewhere else in the manuscript is
    merged into the unique top-level section of its type. The stray heading is
    removed, its prose moves into the section, and the sentences that restate
    content already there are dropped under the rewrite contract's duplicate
    exception (1e section 2.4). Deterministic and recorded in the assembly
    report; it never calls a model.

    Phase 1j batch 28 changed two things of that instruction, because the
    step as built left paragraphs with holes and two lists of future work in
    one section:

    * a stray paragraph moves whole or is left out; it is left out only
      when every sentence of it stands word for word in the section already
      (_merge_into_section);
    * a stray passage whose heading names future work and not limitations
      stays where the Writer put it; only its heading is removed
      (_enforce_future_directions).

    The counts the instruction is for are unchanged: one Limitations heading
    and at most one Future Directions heading in the paper.
    """
    sections = [dict(section) for section in sections]
    record: dict[str, Any] = {
        "limitations_before": 0,
        "limitations_after": 0,
        "future_directions_before": 0,
        "future_directions_after": 0,
        "merged_headings": [],
        "moved_paragraphs": 0,
        "n_duplicate_sentences_dropped": 0,
        "duplicate_sentences": [],
        "n_paragraphs_left_out": 0,
        "paragraphs_left_out": [],
        "n_restating_sentences_kept": 0,
        "warnings": [],
    }
    before = _count_sections(sections)
    record["limitations_before"] = before["limitations"]
    record["future_directions_before"] = before["future_directions"]
    _enforce_limitations(sections, record)
    _enforce_future_directions(sections, record)
    after = _count_sections(sections)
    record["limitations_after"] = after["limitations"]
    record["future_directions_after"] = after["future_directions"]
    if after["limitations"] != 1:
        record["warnings"].append(
            "expected exactly one Limitations section, found "
            + str(after["limitations"])
        )
    if after["future_directions"] > 1:
        record["warnings"].append(
            "expected at most one Future Directions section, found "
            + str(after["future_directions"])
        )
    return sections, record


def _norm_heading_key(title: str) -> str:
    from src import journal_format

    cleaned = re.sub(r"\\label\s*\{[^{}]*\}", " ", str(title or ""))
    plain = journal_format.strip_tex_commands(cleaned)
    return journal_format._normalize_heading(plain)


def _parent_qualifier(parent_name: str) -> str:
    lowered = _norm_heading_key(parent_name)
    if any(w in lowered for w in ("method", "measure", "data", "design", "analytic", "procedure")):
        return "Specification"
    if any(w in lowered for w in ("result", "finding")):
        return "Results"
    if any(w in lowered for w in ("discussion", "implication", "conclusion")):
        return "Discussion"
    if any(w in lowered for w in ("intro", "background", "gap", "literature", "framework")):
        return "Overview"
    clean_parent = re.sub(r"\s+", " ", str(parent_name or "").strip())
    return clean_parent or "Section"


def disambiguate_duplicate_headings(
    sections: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    """Ensure non-Limitations/Future headings are distinct across the assembled manuscript (B64-6/C2).

    Preserves any trailing \\label{...} on a renamed heading and removes exact
    repeated subheadings inside the same top-level section while keeping their prose.
    """
    sections = [dict(sec) for sec in sections]
    actions: list[dict[str, str]] = []

    # First pass: drop duplicate subheadings repeated within the SAME top-level section.
    for sec_idx, sec in enumerate(sections):
        seen_in_sec: set[str] = {_norm_heading_key(str(sec.get("name") or ""))}
        while True:
            blocks = _heading_blocks(str(sec.get("body") or ""))
            removed_one = False
            cur_seen = set(seen_in_sec)
            for blk in blocks:
                key = _norm_heading_key(str(blk.get("title") or ""))
                if not key or _heading_matches(key, _LIMITATION_KEYWORDS) or _heading_matches(key, _FUTURE_KEYWORDS):
                    continue
                if key in cur_seen:
                    if _remove_body_heading(sections, sec_idx, blk):
                        sec = sections[sec_idx]
                        actions.append(
                            {
                                "before": str(blk.get("title") or ""),
                                "after": "",
                                "action": "removed duplicate subheading inside same section",
                            }
                        )
                        removed_one = True
                        break
                cur_seen.add(key)
            if not removed_one:
                break

    # Second pass: disambiguate identical headings across different top-level sections.
    occurrences: dict[str, list[tuple[str, int, int, int, str]]] = {}
    for sec_idx, sec in enumerate(sections):
        body = str(sec.get("body") or "")
        for m_idx, match in enumerate(_HEADING_RE.finditer(body)):
            kind = "top" if (m_idx == 0 and match.group(1) == "section" and not body[:match.start()].strip()) else "body"
            title = match.group(3).strip()
            key = _norm_heading_key(title)
            if not key or _heading_matches(key, _LIMITATION_KEYWORDS) or _heading_matches(key, _FUTURE_KEYWORDS):
                continue
            occurrences.setdefault(key, []).append(
                (kind, sec_idx, match.start(3), match.end(3), title)
            )

    used_keys = set(occurrences.keys())
    # Apply edits per section from right to left so character spans stay valid.
    edits_by_sec: dict[int, list[tuple[int, int, str, str, bool]]] = {}
    for key, group in occurrences.items():
        if len(group) < 2:
            continue
        # Prefer keeping Results untouched when paired with Method/Discussion.
        keep_idx = None
        for g_i, (_kind, sec_idx, _s, _e, _t) in enumerate(group):
            if _parent_qualifier(str(sections[sec_idx].get("name") or "")) == "Results":
                keep_idx = g_i
                break
        if keep_idx is None:
            keep_idx = len(group) - 1
        for g_i, (kind, sec_idx, span_s, span_e, orig_title) in enumerate(group):
            if g_i == keep_idx:
                continue
            qual = _parent_qualifier(str(sections[sec_idx].get("name") or ""))
            if qual == "Discussion":
                candidate = (
                    f"{orig_title}: Interpretation"
                    if not orig_title.lower().endswith("interpretation")
                    else f"{orig_title} ({sections[sec_idx].get('name', 'Section')})"
                )
            else:
                candidate = (
                    f"{orig_title} {qual}"
                    if not orig_title.lower().endswith(qual.lower())
                    else f"{orig_title} ({sections[sec_idx].get('name', 'Section')})"
                )
            cand_key = _norm_heading_key(candidate)
            if qual == "Discussion" and cand_key in used_keys:
                parent_name = str(sections[sec_idx].get("name") or "Discussion").strip() or "Discussion"
                candidate = f"{orig_title} ({parent_name})"
                cand_key = _norm_heading_key(candidate)
            suffix_n = 2
            while cand_key in used_keys:
                candidate = (
                    f"{orig_title}: Interpretation {suffix_n}"
                    if qual == "Discussion"
                    else f"{orig_title} {qual} {suffix_n}"
                )
                cand_key = _norm_heading_key(candidate)
                suffix_n += 1
            used_keys.add(cand_key)
            edits_by_sec.setdefault(sec_idx, []).append(
                (span_s, span_e, orig_title, candidate, kind == "top")
            )

    for sec_idx, sec_edits in edits_by_sec.items():
        body = str(sections[sec_idx].get("body") or "")
        for span_s, span_e, orig_title, new_title, is_top in sorted(
            sec_edits, key=lambda item: item[0], reverse=True
        ):
            body = body[:span_s] + new_title + body[span_e:]
            if is_top:
                sections[sec_idx]["name"] = new_title
            actions.append(
                {
                    "before": orig_title,
                    "after": new_title,
                    "action": "disambiguated duplicate heading by parent section",
                }
            )
        sections[sec_idx]["body"] = body
    return sections, actions


def disambiguate_duplicate_headings_in_tex(
    tex: str,
) -> tuple[str, dict[str, Any]]:
    """Idempotent whole-manuscript fallback for duplicate headings (C2); preserves \\label{...}."""
    text = str(tex or "")
    record: dict[str, Any] = {"ran": True, "rewritten": 0, "actions": []}
    if not text:
        return text, record
    from src import journal_format

    dups = journal_format.find_duplicate_sections(text).get("duplicates") or []
    if not dups:
        return text, record
    body_m = re.search(
        r"(\\begin\{document\})(.*?)(\\end\{document\})", text, re.DOTALL
    )
    if not body_m:
        return text, record
    prefix, body, suffix = text[:body_m.start(2)], body_m.group(2), text[body_m.end(2):]
    dup_keys = {_norm_heading_key(str(d.get("title") or "")) for d in dups}
    current_top = "Section"
    matches = list(_HEADING_RE.finditer(body))
    by_key: dict[str, list[tuple[re.Match[str], str]]] = {}
    all_keys: set[str] = set()
    for m in matches:
        title = m.group(3).strip()
        if m.group(1) == "section":
            current_top = title
        k = _norm_heading_key(title)
        all_keys.add(k)
        if k in dup_keys:
            by_key.setdefault(k, []).append((m, current_top))
    edits: list[tuple[int, int, str, str]] = []
    for k, items in by_key.items():
        if len(items) < 2:
            continue
        keep_i = next(
            (i for i, (_m, top) in enumerate(items) if _parent_qualifier(top) == "Results"),
            len(items) - 1,
        )
        for i, (m, top) in enumerate(items):
            if i == keep_i:
                continue
            orig = m.group(3).strip()
            qual = _parent_qualifier(top)
            if qual == "Discussion":
                cand = (
                    f"{orig}: Interpretation"
                    if not orig.lower().endswith("interpretation")
                    else f"{orig} ({top})"
                )
            else:
                cand = f"{orig} {qual}" if not orig.lower().endswith(qual.lower()) else f"{orig} ({top})"
            ck = _norm_heading_key(cand)
            if qual == "Discussion" and ck in all_keys:
                cand = f"{orig} ({top})"
                ck = _norm_heading_key(cand)
            idx_n = 2
            while ck in all_keys:
                cand = (
                    f"{orig}: Interpretation {idx_n}"
                    if qual == "Discussion"
                    else f"{orig} {qual} {idx_n}"
                )
                ck = _norm_heading_key(cand)
                idx_n += 1
            all_keys.add(ck)
            edits.append((m.start(3), m.end(3), orig, cand))
    for s_pos, e_pos, orig, cand in sorted(edits, key=lambda x: x[0], reverse=True):
        body = body[:s_pos] + cand + body[e_pos:]
        record["rewritten"] += 1
        record["actions"].append({"before": orig, "after": cand})
    return prefix + body + suffix, record


_PLACEHOLDER_RE = re.compile(r"\[\[(FIGURE|TABLE):([^\]]+)\]\]")


def _normalise_placeholders(text: str) -> str:
    """Canonicalise display placeholder lines.

    The Writer escapes underscores inside ids ([[TABLE:psy\_tab1\_items]])
    and may put the placeholder inline at the end of a paragraph. Both are
    layout, not content: unescape the id and keep the canonical line form so
    the assembler can find it. Without this a 1e cell shipped the literal
    placeholder text (and every required display looked uncited).
    """
    def _replace(match: re.Match[str]) -> str:
        identifier = re.sub(r"\\([_%&#$])", r"\1", match.group(2)).strip()
        identifier = identifier.replace(" ", "")
        return "[[%s:%s]]" % (match.group(1), identifier)

    return _PLACEHOLDER_RE.sub(_replace, text)


def _display_mentions(text: str) -> dict[str, int]:
    """First character position of each display mention in a section body."""
    positions: dict[str, int] = {}
    for match in re.finditer(r"\\(?:ref|autoref|cref)\{(fig|tab):([^{}]+)\}", text):
        display_id = match.group(2).strip()
        positions.setdefault(display_id, match.start())
    for match in re.finditer(r"\[\[(FIGURE|TABLE):([A-Za-z0-9_.:\-]+)\]\]", text):
        positions.setdefault(match.group(2).strip(), match.start())
    return positions


def _paragraph_bounds(text: str, position: int) -> tuple[int, int]:
    start = text.rfind("\n\n", 0, position)
    start = 0 if start == -1 else start + 2
    end = text.find("\n\n", position)
    end = len(text) if end == -1 else end
    return start, end


def _display_citation_sentence(entry: dict[str, Any]) -> str:
    """Deterministic LaTeX citation naming what the display shows (4.5).

    The subject comes from the recorded encodings/estimand via
    src.figure_contract.display_citation_for -- never from the Writer's prose
    and never the old boilerplate "for these estimates" (H16): a propensity
    score figure shows propensity scores, not estimates.
    """
    kind = str(entry.get("kind") or "figure")
    prefix = "tab" if kind == "table" else "fig"
    identifier = str(entry.get("id") or "")
    reference = ("Table" if kind == "table" else "Figure") + "~\\ref{" + prefix + ":" + identifier + "}"
    from src import display_text

    if kind == "table":
        # Phase 1h section 4.3 (J13): the subject is a registry noun phrase,
        # sentence-cased -- never the title-case title with only its first
        # character lowered ("Table 2 reports college-Attendance ...").
        return display_text.table_citation_sentence(entry, reference=reference)
    if str(entry.get("id") or "") in display_text.CITATION_BY_DISPLAY_ID:
        return display_text.figure_citation_sentence(entry, reference=reference)
    view = dict(entry)
    view["kind"] = str(entry.get("figure_kind") or entry.get("estimand") or "figure")
    try:
        from src.figure_contract import display_citation_for as _contract_citation

        plain = _contract_citation(view)
    except Exception:  # noqa: BLE001 - assembly must not fail on the citation helper
        plain = "Figure shows the display."
    match = re.match(r"^(?:Figure|Table)(?: \d+)? (shows|reports) (.+)$", plain)
    if match:
        subject = display_text.sentence_case(match.group(2).strip().rstrip("."))
        if subject and subject != "the display":
            return reference + " " + match.group(1) + " " + subject + "."
    return display_text.figure_citation_sentence(entry, reference=reference)


_BOILERPLATE_CITATION = re.compile(
    r"(?:See\s+)?(?:Figure|Table)~?\\ref\{(?P<label>(?:fig|tab):[^{}]+)\}"
    r"(?:\s+for these estimates)?\.",
    re.IGNORECASE,
)


def _paragraph_cites_display(paragraph: str, prefix: str, display_id: str) -> bool:
    """Whether a paragraph already carries a proper display citation."""
    reference = re.compile(
        r"(?:Figure|Table)\s*~?\s*\\ref\{" + prefix + ":" + re.escape(display_id) + r"\}"
    )
    return bool(reference.search(paragraph))


def _paragraph_discusses_display(paragraph: str, prefix: str, display_id: str) -> bool:
    """Whether the paragraph already talks about this display.

    Phase 1h section 4.3 (J13): "or drop the sentence when the paragraph
    already discusses the display". Any reference to the display label, or a
    display sentence the Writer wrote, means the paragraph discusses it; the
    assembler then inserts the float and does not append a second sentence.
    """
    if re.search(r"\\ref\{" + prefix + ":" + re.escape(display_id) + r"\}", paragraph):
        return True
    return bool(
        re.search(
            r"(?:Figure|Table)\s*~?\s*\\ref\{(?:fig|tab):" + re.escape(display_id) + r"\}",
            paragraph,
        )
    )


def _ensure_display_citation(paragraph: str, entry: dict[str, Any]) -> str:
    """Attach the deterministic citation to the sentence discussing the display.

    A proper citation already in the paragraph is kept. The assembler's old
    boilerplate ("See Figure~ref for these estimates") is replaced with the
    deterministic sentence; a paragraph that mentions the display without
    saying what it shows gets the citation appended.
    """
    kind = str(entry.get("kind") or "figure")
    prefix = "tab" if kind == "table" else "fig"
    display_id = str(entry.get("id") or "")
    citation = _display_citation_sentence(entry)
    if _paragraph_discusses_display(paragraph, prefix, display_id):
        # The paragraph already discusses the display: keep the Writer's
        # sentence and only replace the old assembler boilerplate, if any.
        return _BOILERPLATE_CITATION.sub(citation, paragraph)
    return paragraph.rstrip() + " " + citation


def _insert_float_after(
    text: str, display_id: str, float_tex: str, kind: str = "figure",
    entry: Optional[dict[str, Any]] = None,
) -> tuple[str, bool]:
    """Insert a float after the paragraph containing the display's first mention.

    A placeholder may be inline at the end of a paragraph; it is replaced with
    the float after that paragraph. The paragraph that first discusses the
    display carries the deterministic citation sentence (4.5).
    """
    entry = dict(entry or {"kind": kind, "id": display_id})
    entry.setdefault("kind", kind)
    citation = _display_citation_sentence(entry)
    placeholder = re.compile(
        r"\[\[(?:FIGURE|TABLE):" + re.escape(display_id) + r"\]\]"
    )
    placeholder_match = placeholder.search(text)
    if placeholder_match:
        prefix = "tab" if str(entry.get("kind") or kind) == "table" else "fig"
        start, end = _paragraph_bounds(text, placeholder_match.start())
        paragraph = text[start:end]
        # The Writer usually writes the placeholder on its own line AFTER the
        # paragraph that discusses the display; that preceding block is the
        # paragraph J13 means, so test it too.
        preceding = text[: placeholder_match.start()].rstrip()
        boundary = preceding.rfind("\n\n")
        preceding_paragraph = preceding[boundary + 2:] if boundary != -1 else preceding
        if _paragraph_discusses_display(
            paragraph, prefix, display_id
        ) or _paragraph_discusses_display(preceding_paragraph, prefix, display_id):
            # The paragraph already says what the display shows; place the
            # float only (J13: drop the duplicate display sentence).
            insertion = float_tex.strip()
        else:
            insertion = citation + "\n\n" + float_tex.strip()
        return (
            placeholder.sub(lambda _m: insertion, text, count=1),
            True,
        )
    mentions = _display_mentions(text)
    if display_id in mentions:
        start, end = _paragraph_bounds(text, mentions[display_id])
        paragraph = _ensure_display_citation(text[start:end], entry)
        return (
            text[:start]
            + paragraph.rstrip()
            + "\n\n"
            + float_tex.strip()
            + "\n\n"
            + text[end:].lstrip(),
            True,
        )
    return text, False

_WRAPPED_REF_PAYLOAD_RE = re.compile(
    r"^\s*(?:\\ref\s*\{\s*(?:(fig|tab):)?([A-Za-z0-9_.-]+)\s*\}|(fig|tab):([A-Za-z0-9_.-]+))\s*$"
)
_PRECEDING_DISPLAY_WORD_RE = re.compile(r"\b(?:Figure|Table)(?:~|\s+)$", re.IGNORECASE)
_SENTENCE_END_ON_LINE_RE = re.compile(r"[.?!][\"')\]}]*[ \t]*$")


def _convert_inline_or_ref_placeholders(
    body: str,
    allowed_ids: Mapping[str, str],
    *,
    convert_all_inline_for_allowed: bool = True,
    canonicalize_standalone_wrapped: bool = False,
) -> tuple[str, int]:
    """Convert wrapped-\\ref or mid-sentence inline [[FIGURE:...]] tokens to LaTeX refs."""
    if "[[" not in body:
        return body, 0
    pieces: list[str] = []
    last = 0
    converted = 0
    changed = False
    for match in _PLACEHOLDER_RE.finditer(body):
        raw_kind = match.group(1).upper()
        payload = match.group(2).strip()
        w_match = _WRAPPED_REF_PAYLOAD_RE.match(payload)
        disp_id = ""
        is_wrapped_ref = False
        if w_match is not None:
            cand_id = str(w_match.group(2) or w_match.group(4) or "")
            if cand_id in allowed_ids:
                disp_id = cand_id
                is_wrapped_ref = True
        elif payload in allowed_ids:
            disp_id = payload
        if not disp_id:
            continue
        entry_kind = allowed_ids.get(disp_id) or (
            "table" if raw_kind == "TABLE" else "figure"
        )
        ms = match.start()
        me = match.end()
        win_after = body[me : min(len(body), me + 64)]
        nl_after = win_after.find("\n")
        if nl_after != -1:
            after_blank = not win_after[:nl_after].strip()
        elif win_after.strip():
            after_blank = False
        else:
            line_nl = body.find("\n", me + 64)
            line_end = len(body) if line_nl == -1 else line_nl
            after_blank = not body[me + 64 : line_end].strip()

        win_before = body[max(0, ms - 64) : ms]
        nl_before = win_before.rfind("\n")
        if nl_before != -1:
            before_tail = win_before[nl_before + 1 :]
            before_full_in_tail = True
        else:
            before_tail = win_before
            before_full_in_tail = ms <= 64

        if not after_blank:
            is_standalone_or_para_end = False
        elif _SENTENCE_END_ON_LINE_RE.search(before_tail):
            is_standalone_or_para_end = True
        elif before_tail.strip():
            is_standalone_or_para_end = False
        elif before_full_in_tail:
            is_standalone_or_para_end = True
        else:
            line_start = body.rfind("\n", 0, ms - 64) + 1
            full_before = body[line_start:ms]
            is_standalone_or_para_end = (not full_before.strip()) or bool(
                _SENTENCE_END_ON_LINE_RE.search(full_before)
            )
        if is_standalone_or_para_end:
            if is_wrapped_ref and canonicalize_standalone_wrapped:
                canon_tag = "TABLE" if entry_kind == "table" else "FIGURE"
                pieces.append(body[last:ms])
                pieces.append(f"[[{canon_tag}:{disp_id}]]")
                last = me
                changed = True
            continue
        if not is_wrapped_ref and not convert_all_inline_for_allowed:
            continue
        prefix = "tab" if entry_kind == "table" else "fig"
        word = "Table" if prefix == "tab" else "Figure"
        ref_tex = (
            f"\\ref{{{prefix}:{disp_id}}}"
            if _PRECEDING_DISPLAY_WORD_RE.search(before_tail)
            else f"{word}~\\ref{{{prefix}:{disp_id}}}"
        )
        pieces.append(body[last:ms])
        pieces.append(ref_tex)
        last = me
        converted += 1
        changed = True
    if not changed:
        return body, 0
    pieces.append(body[last:])
    return "".join(pieces), converted


def place_displays(
    sections: list[dict[str, Any]],
    entries: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Place the main-text displays deterministically; appendix displays are
    handled by place_appendix_displays (4.1: appendix displays belong to the
    appendix, never the main text).

    Numbering order is order of first mention across the manuscript, which is
    the order the floats are inserted, so LaTeX's automatic numbering agrees
    with the text. Only REQUIRED main-text displays can be unplaced.
    """
    main_entries = [entry for entry in entries if not entry.get("appendix")]
    by_id = {str(entry["id"]): entry for entry in main_entries}
    order: list[str] = []
    for section in sections:
        mentioned = _display_mentions(section["body"])
        for display_id in sorted(mentioned, key=lambda key: mentioned[key]):
            if display_id in by_id and display_id not in order:
                order.append(display_id)
    reported: dict[str, Any] = {
        "placed": [],
        "unplaced": [],
        "extracted_model_floats": [],
        "uncited": [],
        "order": list(order),
        "appendix": [],
        "optional_unplaced": [],
    }
    for section in sections:
        for extracted in section.pop("extracted_floats", []):
            reported["extracted_model_floats"].append(
                extracted.get("id") or extracted.get("graphic")
            )
    placed: set[str] = set()
    for section in sections:
        body = section["body"]
        for display_id in order:
            if display_id in placed:
                continue
            entry = by_id[display_id]
            if not (entry.get("graphic") or entry.get("file")):
                continue
            float_tex = (
                build_figure_float(entry)
                if entry["kind"] == "figure"
                else build_table_float(entry)
            )
            body, ok = _insert_float_after(
                body,
                display_id,
                float_tex,
                str(entry.get("kind") or "figure"),
                entry,
            )
            if ok:
                placed.add(display_id)
                reported["placed"].append(display_id)
        section["body"] = body
    remaining = [entry for entry in main_entries if entry["id"] not in placed]
    for entry in remaining:
        target = sections[0] if sections else None
        has_artifact = bool(entry.get("graphic") or entry.get("file"))
        if entry.get("required") and target is not None and has_artifact:
            float_tex = (
                build_figure_float(entry) if entry["kind"] == "figure" else build_table_float(entry)
            )
            citation = _display_citation_sentence(entry)
            target["body"] = (
                target["body"].rstrip()
                + "\n\n"
                + citation
                + "\n\n"
                + float_tex.strip()
                + "\n"
            )
            reported["placed"].append(entry["id"])
            # A deterministic citation sentence was inserted with the float, so
            # the display IS cited now; it is not a required_display_missing.
            reported.setdefault("fallback_cited", []).append(entry["id"])
        elif entry.get("required"):
            reported["unplaced"].append(entry["id"])
        else:
            reported["optional_unplaced"].append(entry["id"])
    return sections, reported


def place_appendix_displays(
    entries: list[dict[str, Any]],
    referenced_ids: Optional[Iterable[str]] = None,
) -> tuple[str, list[str]]:
    """Build the appendix from appendix-only displays (4.1, 4.2, H8).

    An appendix display is optional: absent is fine and never becomes
    required_display_missing. Present is placed in the appendix even when the
    Writer never cited it in the main text -- except for the optional full Love
    plot (cau_fig_a1_love_full) when the main-text Love plot (cau_fig2_love)
    was not truncated and the body text never referenced cau_fig_a1_love_full.
    """
    ref_set = {str(item) for item in (referenced_ids or ())}
    main_love = next(
        (e for e in entries if str(e.get("id") or "") == "cau_fig2_love"),
        None,
    )
    main_love_untruncated = (
        main_love is not None and main_love.get("truncated") is None
    )
    appendix_entries = [
        entry
        for entry in entries
        if entry.get("appendix")
        and (entry.get("graphic") or entry.get("file"))
        and not (
            str(entry.get("id") or "") == "cau_fig_a1_love_full"
            and not entry.get("required")
            and "cau_fig_a1_love_full" not in ref_set
            and main_love_untruncated
        )
    ]
    if not appendix_entries:
        return "", []
    parts = [
        "\\clearpage",
        "\\section*{Appendix}",
        "\\addcontentsline{toc}{section}{Appendix}",
    ]
    placed: list[str] = []
    for entry in appendix_entries:
        float_tex = (
            build_figure_float(entry) if entry["kind"] == "figure" else build_table_float(entry)
        )
        # Phase 1j batch 45: here first. With the main text's [t] the first
        # appendix figure floated to the top of the page, above the
        # "Appendix" heading (a compile of round 109's psychometric paper).
        float_tex = float_tex.replace("\\begin{figure}[t]", "\\begin{figure}[!htbp]", 1)
        float_tex = float_tex.replace("\\begin{table}[t]", "\\begin{table}[!htbp]", 1)
        parts.append(float_tex.strip())
        placed.append(str(entry["id"]))
    return "\n\n".join(parts) + "\n", placed


def _route_displays(
    entries: list[dict[str, Any]],
    plan_ids: Iterable[str],
    required_ids: Iterable[str],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """One route for figures (4.2): plan-owned + certified + recorded only.

    A figure reaches the PDF only when it is in the display plan, was made by
    a certified helper (sidecar source="plot_helpers") and has a recorded
    sidecar. A table reaches it only when it is in the display plan. Anything
    else is reported for supplementary/ and never placed.
    """
    planned = {str(item) for item in plan_ids} | {str(item) for item in required_ids}
    keep: list[dict[str, Any]] = []
    quarantine: list[dict[str, Any]] = []
    # The production path (finalize) always passes the display plan. A direct
    # library call with neither a plan nor required ids cannot enforce plan
    # membership; it still enforces helper certification below.
    permissive = not planned
    for entry in entries:
        display_id = str(entry.get("id") or "")
        owned = permissive or display_id in planned
        if entry.get("kind") == "figure":
            reasons: list[str] = []
            if not owned:
                reasons.append("not in the display plan")
            if not entry.get("certified"):
                reasons.append("not made by a certified helper")
            if not entry.get("recorded"):
                reasons.append("sidecar is not recorded")
            if not entry.get("graphic"):
                reasons.append("no graphic file")
            if reasons:
                quarantine.append({"id": display_id or str(entry.get("graphic") or ""), "reason": "; ".join(reasons)})
            else:
                keep.append(entry)
        else:
            if owned and entry.get("file"):
                keep.append(entry)
            else:
                quarantine.append({"id": display_id, "reason": "table is not in the display plan"})
    return keep, quarantine


_IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg", ".svg", ".tif", ".tiff")


def _quarantine_supplementary(
    output_dir: str,
    keep_entries: list[dict[str, Any]],
    quarantine_entries: list[dict[str, Any]],
    extracted_floats: list[dict[str, Any]],
    plan_ids: Iterable[str],
) -> list[dict[str, Any]]:
    """Move every non-certified/unplanned image to supplementary/ (4.2).

    "Any other image goes to supplementary/ with a log line, and never into
    the PDF." The sidecar's file name links a legacy PNG to the display it
    tried to be; the extracted model floats link a Writer-typed float. The
    move is recorded in supplementary/manifest.json and returned as log lines.
    """
    base = str(output_dir)
    if not os.path.isdir(base):
        return []
    moved: list[dict[str, Any]] = []
    keep_files: set[str] = set()
    for entry in keep_entries:
        for key in ("graphic", "file"):
            value = entry.get(key)
            if value:
                keep_files.add(os.path.basename(str(value)))
    # legacy sidecars that the one-route filter rejected (recorded=false etc.)
    sidecar_images: dict[str, str] = {}
    try:
        names = sorted(os.listdir(base))
    except OSError:
        names = []
    for name in names:
        if not (name.startswith("fig_") and name.endswith(".json")):
            continue
        payload = _read_json_file(os.path.join(base, name))
        if not isinstance(payload, dict):
            continue
        image = str(payload.get("file") or "").strip()
        if image and os.path.isfile(os.path.join(base, image)):
            sidecar_images[os.path.basename(image)] = "legacy/unrecorded display sidecar " + name
    extracted_images = set()
    for record in extracted_floats or []:
        for key in ("graphic", "table"):
            value = record.get(key)
            if value:
                extracted_images.add(os.path.basename(str(value)))
    candidates: dict[str, str] = {}
    for name in names:
        path = os.path.join(base, name)
        if not os.path.isfile(path) or name in keep_files:
            continue
        lower = name.lower()
        if name.startswith("paper") or name.startswith("supplementary"):
            continue
        if lower.endswith(_IMAGE_SUFFIXES):
            if name in sidecar_images:
                candidates[path] = sidecar_images[name]
            elif name in extracted_images:
                candidates[path] = "Writer-typed float, not in the display plan"
    # unplanned generated tables (legacy model_comparison/subgroup_performance)
    tables_dir = os.path.join(base, "tables")
    planned = {str(item) for item in plan_ids}
    keep_tables = {os.path.splitext(os.path.basename(item))[0] for item in keep_files}
    if os.path.isdir(tables_dir):
        for name in sorted(os.listdir(tables_dir)):
            if not name.endswith(".tex"):
                continue
            stem = os.path.splitext(name)[0]
            if stem in planned or stem in keep_tables:
                continue
            candidates[os.path.join(tables_dir, name)] = "table is not in the display plan"
    if not candidates:
        return []
    supplementary_dir = os.path.join(base, "supplementary")
    os.makedirs(supplementary_dir, exist_ok=True)
    lines: list[str] = []
    for path, reason in sorted(candidates.items()):
        destination = os.path.join(supplementary_dir, os.path.basename(path))
        try:
            os.replace(path, destination)
        except OSError as exc:
            lines.append("supplementary: could not move " + os.path.basename(path) + ": " + str(exc))
            continue
        record = {
            "file": os.path.relpath(destination, base).replace(os.sep, "/"),
            "reason": reason,
        }
        moved.append(record)
        lines.append("supplementary: " + record["file"] + " (" + reason + ")")
    if moved:
        manifest = {
            "schema": "phase1f-supplementary-v1",
            "output_dir": base,
            "files": moved,
            "log": lines,
        }
        try:
            with open(os.path.join(supplementary_dir, "manifest.json"), "w", encoding="utf-8") as handle:
                json.dump(manifest, handle, indent=2, sort_keys=True)
        except OSError:
            pass
    return moved


def _read_json_file(path: str) -> Any:
    try:
        with open(path, encoding="utf-8") as handle:
            return json.load(handle)
    except (OSError, ValueError):
        return None


def _plain_title(text: Any) -> str:
    return re.sub(r"\s+", " ", _strip_tex(str(text or ""))).strip()


def validate_short_title(
    candidate: Any, title: Any, max_chars: int = 50
) -> list[str]:
    """Section 4.6: the Writer's short title as its own field.

    At most 50 characters, whole words, never a truncated prefix of a full
    title longer than 50 characters, and HSLS:09 stays as written.
    """
    plain = _plain_title(candidate)
    errors: list[str] = []
    if not plain:
        return ["running head is empty"]
    if len(plain) > max_chars:
        errors.append(
            "running head is " + str(len(plain)) + " characters, over the "
            + str(max_chars) + "-character limit"
        )
    raw = str(candidate or "")
    if "..." in raw or "\u2026" in raw:
        errors.append("running head is truncated with an ellipsis")
    title_plain = _plain_title(title)
    if title_plain and len(title_plain) > max_chars:
        prefix = plain.rstrip(".:;,").lower()
        if title_plain.lower().startswith(prefix) and len(prefix) < len(title_plain.lower()):
            errors.append("running head is a prefix of the full title (a cut title)")
    if title_plain:
        title_words = re.findall(r"[A-Za-z0-9][A-Za-z0-9:'\-]*", title_plain)
        candidate_words = re.findall(r"[A-Za-z0-9][A-Za-z0-9:'\-]*", plain)
        title_set = {word.lower().strip(":;,.!?") for word in title_words}
        if candidate_words:
            last = candidate_words[-1].lower().strip(":;,.!?")
            if last not in title_set and any(
                word.lower().strip(":;,.!?").startswith(last)
                and word.lower().strip(":;,.!?") != last
                for word in title_words
            ):
                errors.append("running head ends mid-word (" + repr(candidate_words[-1]) + ")")
    # "Keep HSLS:09 as written" means: never respell it (HSLS 09 / HSLS09) when
    # the short title names the dataset; a short title that does not mention the
    # dataset is not an error.
    if "HSLS:09" in title_plain and re.search(r"HSLS\s*0?9\b|HSLS09", plain) and "HSLS:09" not in plain:
        errors.append("running head must keep HSLS:09 as written")
    return errors


def short_title_is_valid(candidate: Any, title: Any, max_chars: int = 50) -> bool:
    return not validate_short_title(candidate, title, max_chars)


def _choose_short_title(candidate: Any, title: Any, max_chars: int = 50) -> tuple[str, str]:
    """The Writer's short title when valid, else a deterministic non-prefix one."""
    if _plain_title(candidate) and short_title_is_valid(candidate, title, max_chars):
        return _plain_title(candidate), "writer"
    return running_head(title, max_chars=max_chars), "computed"


# ---------------------------------------------------------------------------
# Assembly
# ---------------------------------------------------------------------------
def _inject_preamble_requirements(template: str) -> str:
    """Add packages the assembler needs without touching the model's preamble."""
    if "\\usepackage{threeparttable}" not in template:
        marker = "\\begin{document}"
        template = template.replace(
            marker,
            "\\usepackage{threeparttable}\n\n" + marker,
            1,
        )
    if "\\usepackage{placeins}" not in template:
        marker = "\\begin{document}"
        template = template.replace(
            marker,
            "% float barriers at section ends (deterministic assembler)\n"
            "\\usepackage{placeins}\n\n" + marker,
            1,
        )
    return template


def assemble_manuscript(
    *,
    template: str,
    front: str,
    sections: list[dict[str, Any]],
    results: dict[str, Any],
    output_dir: str,
    display_plan: Optional[dict[str, Any]] = None,
    required_displays: Iterable[str] = (),
    dataset_name: Any = None,
    authors: Any = None,
) -> tuple[str, dict[str, Any]]:
    """Assemble the final paper.tex from restricted Writer output and artifacts.

    sections is a list of {"name": str, "body": str}. display_plan may map
    display ids to {"title", "note", "graphic", "file", "required"}, or be the
    normalised structure produced by src/figure_contract.display_plan. Returns
    (latex, report); the report is recorded for the check battery.
    """
    report: dict[str, Any] = {"warnings": [], "sections": []}
    front_bits = split_front_matter(front)
    title = front_bits["title"] or "Untitled"
    if not front_bits["abstract"]:
        report["warnings"].append("empty abstract in assembled manuscript")

    plan = display_plan or {}
    plan = plan if isinstance(plan, dict) else {}
    entries = default_display_entries(
        results,
        output_dir,
        required_ids=required_displays,
        plan=plan,
    )
    # Phase 1j batch 56a-2b (the review's M2): for a run with its own registry,
    # an entry with no citation of its own whose id the phrase table knows
    # takes the run's words now, so every citation sentence below reads them
    # (a table entry does not carry the plan's citation). For every other run
    # the entries are untouched.
    from src import dataset_texts as _dataset_texts

    if _dataset_texts.is_generated(dataset_name):
        from src import display_text as _display_text

        for entry in entries:
            if not entry.get("citation") and (
                str(entry.get("id") or "") in _display_text.CITATION_BY_DISPLAY_ID
            ):
                entry["citation"] = _display_text.citation_phrase(entry, dataset_name)

    norm_sections: list[dict[str, Any]] = []
    for index, raw in enumerate(sections or []):
        body = str(raw.get("body") if isinstance(raw, dict) else raw or "")
        body = _normalise_placeholders(body)
        name = str(raw.get("name") if isinstance(raw, dict) else "") or _section_name(
            body, "Section " + str(index + 1)
        )
        body = _ensure_heading(body, name)
        body, extracted = extract_float_environments(body)
        norm_sections.append({"name": name, "body": body, "extracted_floats": extracted})
    # Phase 1f section 5.2 / H3: exactly one Limitations section and at most one
    # Future Directions section. A stray subsection elsewhere is merged into the
    # unique section before displays are placed, so the released paper.tex
    # carries one section of each type (the assembled text is what the style
    # pass and the checks then see).
    norm_sections, section_enforcement = enforce_single_sections(norm_sections)
    report["section_enforcement"] = section_enforcement
    report["warnings"].extend(section_enforcement.get("warnings") or [])
    norm_sections, heading_disambiguations = disambiguate_duplicate_headings(
        norm_sections
    )
    if heading_disambiguations:
        report["disambiguated_headings"] = heading_disambiguations
    # 4.2 ONE ROUTE: only a certified-helper figure with a recorded sidecar,
    # inside the display plan, may reach the PDF. Everything else is moved to
    # supplementary/ and never placed. This closes the 1e hole where legacy
    # Analyst PNGs/PNG tables and Writer-typed floats still reached the paper.
    plan_ids = {str(key) for key in plan}
    entries, quarantined = _route_displays(entries, plan_ids, required_displays)
    extracted_for_quarantine = [
        extracted
        for section in norm_sections
        for extracted in section.get("extracted_floats") or []
    ]

    # Writer prose can name a display by its artifact id ("cau_fig3_overlap.pdf")
    # instead of citing it. A reader must see a cross-reference, not an id.
    # Convert those mentions BEFORE floats are placed: the conversion then only
    # touches writer prose (no \label/\ref/\includegraphics or placeholder text).
    id_ref_fixes = 0
    for section in norm_sections:
        body = section["body"]
        for entry in entries:
            identifier = str(entry["id"])
            prefix = "tab" if entry["kind"] == "table" else "fig"
            pattern = re.compile(
                r"(?i)\b(Figure|Table)\s+"
                + re.escape(identifier)
                + r"(?:\.pdf)?\b"
            )
            body, count = pattern.subn(
                lambda match: match.group(1) + "~\\ref{" + prefix + ":" + identifier + "}",
                body,
            )
            id_ref_fixes += count
            bare = re.compile(
                r"(?<![A-Za-z0-9_\\:/.{&-])"
                + re.escape(identifier)
                + r"(?:\.pdf)?(?![A-Za-z0-9_])"
            )
            body, count = bare.subn(
                "\\ref{" + prefix + ":" + identifier + "}", body
            )
            id_ref_fixes += count
        body, inline_ph_fixes = _convert_inline_or_ref_placeholders(
            body,
            {str(e["id"]): str(e["kind"]) for e in entries},
            canonicalize_standalone_wrapped=True,
        )
        id_ref_fixes += inline_ph_fixes
        section["body"] = body
    norm_sections, placement = place_displays(norm_sections, entries)
    body_ref_ids: set[str] = set()
    for sec in norm_sections:
        body_ref_ids.update(_display_mentions(str(sec.get("body") or "")))
    appendix_tex, appendix_placed = place_appendix_displays(
        entries, referenced_ids=body_ref_ids
    )
    placement["appendix"] = appendix_placed
    placement["supplementary"] = _quarantine_supplementary(
        output_dir,
        entries,
        quarantined,
        extracted_for_quarantine,
        plan_ids,
    )
    placement["supplementary_log"] = [
        "supplementary: " + record["file"] + " (" + record["reason"] + ")"
        for record in placement["supplementary"]
    ]
    placement["routing"] = {
        "placeable": len(entries),
        "quarantined_entries": len(quarantined),
        "planner_ids": sorted(plan_ids),
    }
    placement["display_id_mentions_converted"] = id_ref_fixes
    # A placeholder the Writer repeated in two places must never reach the PDF:
    # inline prose mentions of placed displays become LaTeX cross-references,
    # while standalone duplicate block placeholders are removed here.
    placed_ids = set(placement.get("placed") or ()) | set(
        placement.get("appendix") or ()
    )
    placed_kind_map = {
        str(e["id"]): str(e["kind"])
        for e in entries
        if str(e["id"]) in placed_ids
    }
    leftovers = 0
    leftover_ids: list[str] = []
    for section in norm_sections:
        converted_body, inline_conv = _convert_inline_or_ref_placeholders(
            section["body"], placed_kind_map
        )
        if inline_conv:
            id_ref_fixes += inline_conv
            section["body"] = converted_body
        for match in _PLACEHOLDER_RE.finditer(section["body"]):
            leftover_ids.append(match.group(2))
        new_body, count = _PLACEHOLDER_RE.subn("", section["body"])
        if count:
            leftovers += count
            section["body"] = new_body
    placement["display_id_mentions_converted"] = id_ref_fixes
    placement["leftover_placeholders_removed"] = leftovers
    placement["leftover_placeholder_ids"] = leftover_ids
    report["placement"] = placement

    body_parts: list[str] = []
    for section in norm_sections:
        body_parts.append(section["body"].strip() + "\n\n\\FloatBarrier")

    short, short_title_source = _choose_short_title(front_bits.get("shorttitle") or "", title)
    body_tex = "\n\n".join(body_parts)

    template = _inject_preamble_requirements(template)
    if (
        ("\\begin{sidewaystable}" in body_tex or "\\begin{sidewaystable}" in appendix_tex)
        and "\\usepackage{rotating}" not in template
    ):
        marker = "\\begin{document}"
        template = template.replace(
            marker,
            "\\usepackage{rotating}\n\n" + marker,
            1,
        )
    if appendix_tex and "%%PLACEHOLDER:APPENDIX%%" not in template:
        # Phase 1j batch 45: the journal template had no appendix slot, so
        # every appendix display was dropped while this record listed it as
        # placed (73 recorded runs, 105 displays). The record says what
        # happened.
        placement["appendix_dropped"] = list(placement.get("appendix") or [])
        placement["appendix"] = []
        report["warnings"].append(
            "the template has no appendix slot: "
            + str(len(placement["appendix_dropped"]))
            + " appendix display(s) dropped: "
            + ", ".join(placement["appendix_dropped"])
        )
    author_byline = resolve_author_byline(authors, front_bits.get("authors") or "")
    out = template
    out = out.replace("%%PLACEHOLDER:TITLE%%", title)
    out = out.replace("%%PLACEHOLDER:SHORTTITLE%%", short)
    out = out.replace("%%PLACEHOLDER:ABSTRACT%%", front_bits["abstract"])
    out = out.replace("%%PLACEHOLDER:KEYWORDS%%", front_bits["keywords"])
    out = out.replace("%%PLACEHOLDER:PAPER_BODY%%", body_tex)
    out = out.replace("%%PLACEHOLDER:AUTHORS%%", author_byline)
    out = out.replace("%%PLACEHOLDER:DATASET_CITATION%%", "")
    out = out.replace("%%PLACEHOLDER:APPENDIX%%", appendix_tex)

    report["short_title"] = short
    report["short_title_source"] = short_title_source
    report["n_figures"] = sum(1 for entry in entries if entry["kind"] == "figure")
    report["n_tables"] = sum(1 for entry in entries if entry["kind"] == "table")
    report["required_displays"] = sorted(str(item) for item in required_displays)
    for entry in entries:
        if entry.get("required") and entry["id"] not in placement["placed"]:
            report["warnings"].append("required display not placed: " + str(entry["id"]))
    return out, report


# ---------------------------------------------------------------------------
# Adapting an existing (Writer-produced) paper.tex
# ---------------------------------------------------------------------------
def split_paper_tex(paper_tex: str) -> tuple[str, list[dict[str, Any]]]:
    """Split a filled template into (front matter, sections) for assembly.

    The Writer's stage output is a complete template document whose body holds
    six sections and model-typed floats. Finalize re-assembles it so that the
    display plan, the APA captions and the float placement are deterministic.
    """
    text = str(paper_tex or "")
    body_match = re.search(
        r"\\maketitle\s*(.*?)(?=\\printbibliography|\\bibliographystyle|\\end\{document\})",
        text,
        re.DOTALL,
    )
    if body_match:
        body = body_match.group(1).strip()
    else:
        body = ""
    # split_front_matter only reads title/abstract/keywords, so the whole
    # document is a valid front-matter input; the body is assembled separately.
    front = text
    sections: list[dict[str, Any]] = []
    split = re.split(r"(?=\\section\*?\{)", body)
    for chunk in split:
        chunk = chunk.strip()
        if not chunk or not re.match(r"\\section\*?\{", chunk):
            continue
        name_match = re.match(r"\\section\*?\{([^{}]+)\}", chunk)
        name = name_match.group(1).strip() if name_match else "Section"
        sections.append({"name": name, "body": chunk})
    if not sections and body.strip():
        sections = [{"name": "Body", "body": body}]
    return front, sections


def reassemble_paper(
    *,
    template: str,
    paper_tex: str,
    results: dict[str, Any],
    output_dir: str,
    display_plan: Optional[dict[str, Any]] = None,
    required_displays: Iterable[str] = (),
    dataset_name: Any = None,
    authors: Any = None,
) -> tuple[str, dict[str, Any]]:
    """Deterministic re-assembly of the Writer's paper.tex (finalize entry)."""
    front, sections = split_paper_tex(paper_tex)
    if not sections:
        return paper_tex, {"warnings": ["no sections found in Writer paper.tex"]}
    return assemble_manuscript(
        template=template,
        front=front,
        sections=sections,
        results=results,
        output_dir=output_dir,
        display_plan=display_plan,
        required_displays=required_displays,
        dataset_name=dataset_name,
        authors=authors,
    )


def report_to_dict(report: dict[str, Any]) -> dict[str, Any]:
    """JSON-safe copy of the assembly report (for finalize.json)."""
    return dict(report)
