"""A table float LaTeX reports as too large is set one planned size smaller.

The fix trial (2026-11-10), repair 5. The table planner
(src.tables._plan_table_height) chooses the largest font at which its ESTIMATE
of the float's height fits the 648pt text block. The estimate can be short.
Round 2's ho_pred planned "Model Performance on the Held-Out Test Set" at 12pt
with an estimated float of 566pt; LaTeX set it at 667.5pt ("Float too large for
page by 19.46611pt"), and table_overflow blocked the release.

This step runs after the release compile and uses LaTeX's own measurement, not
an estimate. Every TABLE float that paper.log reports as too large is moved to
the next plan of tables._TABLE_HEIGHT_PLANS (12pt, then small, then
footnotesize), in place: the tabular already in paper.tex is wrapped in the
size group that the renderer and the assembler write for a table planned at
that size, so no cell and no note changes. The table's record
(tables/<id>.json) gets the layout it now has and tables/<id>.tex is rendered
from that record again, so the artifacts describe what was released.

finalize then compiles again through its existing "sources changed since the
compile" step. Nothing is weakened: table_overflow reads the new paper.log and
still blocks when the float is still too large, and a table already at the
smallest plan is left alone and recorded. A table moves only when LaTeX said
it did not fit; a table that fits is never touched.
"""
from __future__ import annotations

import json
import os
import re
from typing import Any, Optional

from src import table_checks, tables

#: The size group src.tables.render_table_tex writes around a tall tabular and
#: src.assembler._table_body keeps when it places the float.
_SIZE_GROUP_RE = re.compile(
    r"\{\\(?P<size>small|footnotesize)\\linespread\{[^}]*\}\\selectfont"
    r"\\renewcommand\{\\arraystretch\}\{[^}]*\}"
)
_TABLE_FLOAT_RE = re.compile(
    r"\\begin\{(?:table\*?|sidewaystable\*?)\}.*?\\end\{(?:table\*?|sidewaystable\*?)\}",
    re.DOTALL,
)
_TABULAR_END = "\\end{tabular}"


def next_smaller_plan(current: str) -> Optional[dict[str, Any]]:
    """The plan after *current* in tables._TABLE_HEIGHT_PLANS, or None at the end."""
    names = [plan[0] for plan in tables._TABLE_HEIGHT_PLANS]
    if current not in names:
        return None
    index = names.index(current) + 1
    if index >= len(names):
        return None
    name, font_pt, row_pitch, stretch = tables._TABLE_HEIGHT_PLANS[index]
    return {
        "font_size": name,
        "font_pt": font_pt,
        "row_pitch_pt": row_pitch,
        "line_stretch": stretch,
    }


def table_float_span(tex: str, display_id: str) -> Optional[tuple[int, int]]:
    """The character span of the placed table float that carries tab:<display_id>."""
    label = re.compile(r"\\label\{tab:" + re.escape(str(display_id)) + r"\}")
    for match in _TABLE_FLOAT_RE.finditer(tex or ""):
        if label.search(match.group(0)):
            return match.start(), match.end()
    return None


def shrink_table_float(tex: str, display_id: str) -> tuple[str, dict[str, Any]]:
    """Set one placed table float one planned size smaller.

    Returns (tex, change). change["action"] is "set_smaller" with the sizes it
    moved between, or "none" with the reason; the text is returned unchanged
    then. Only the size group changes: every cell, the caption and the note
    keep their bytes.
    """
    span = table_float_span(tex, display_id)
    if span is None:
        return tex, {"action": "none", "why": "no table float carries this label"}
    start, end = span
    body = tex[start:end]
    group = _SIZE_GROUP_RE.search(body)
    current = group.group("size") if group else ""
    plan = next_smaller_plan(current)
    if plan is None:
        return tex, {
            "action": "none",
            "from": current,
            "why": "the table is already at the smallest planned size",
        }
    size_cmd = "\\" + str(plan["font_size"])
    if group:
        opened = body[group.start():group.end()].replace("\\" + current, size_cmd, 1)
        new_body = body[:group.start()] + opened + body[group.end():]
    else:
        first = body.find("\\begin{tabular")
        last = body.rfind(_TABULAR_END)
        if first < 0 or last < first:
            return tex, {
                "action": "none",
                "from": current,
                "why": "the float holds no tabular this step can set smaller",
            }
        last_end = last + len(_TABULAR_END)
        prefix = (
            "{" + size_cmd + "\\linespread{1.0}\\selectfont"
            "\\renewcommand{\\arraystretch}{" + str(plan["line_stretch"]) + "}"
        )
        new_body = (
            body[:first] + prefix + "\n" + body[first:last_end] + "\n}" + body[last_end:]
        )
    change = {
        "action": "set_smaller",
        "from": current,
        "to": plan["font_size"],
        "font_pt": plan["font_pt"],
        "line_stretch": plan["line_stretch"],
        "row_pitch_pt": plan["row_pitch_pt"],
    }
    return tex[:start] + new_body + tex[end:], change


def overflowing_table_floats(output_dir: str, tex: str) -> dict[str, float]:
    """{display_id: points over the page} for table floats paper.log calls too large.

    The mapping from a log line to a float is the release check's own
    (table_checks._collect_table_overflow), so the table this step sets smaller
    is the table that check would report.
    """
    spans = table_checks._float_spans(tex)
    found: dict[str, float] = {}
    for record in table_checks._parse_log_overfulls(output_dir):
        if record.get("kind") != "float_too_large":
            continue
        # The release check reads an overflow of 1.0pt or less as none
        # (table_checks._collect_table_overflow keeps width_pt > 1.0). A float
        # that check passes at its planned size is not set smaller here.
        if float(record.get("width_pt") or 0.0) <= 1.0:
            continue
        file_name = os.path.basename(str(record.get("file") or ""))
        for span in spans:
            if span.get("kind") != "table":
                continue
            if record["start"] and file_name in ("paper.tex", ""):
                inside = not (
                    span["end"] < record["start"] or span["start"] > record["end"]
                )
            else:
                stem = os.path.splitext(file_name)[0]
                inside = any(
                    os.path.basename(str(item)).startswith(stem)
                    for item in span.get("inputs") or []
                )
            label = str(span.get("label") or "")
            if inside and label.startswith("tab:"):
                display_id = label.split(":", 1)[1]
                found[display_id] = max(
                    found.get(display_id, 0.0), float(record["width_pt"])
                )
    return found


def _update_table_record(
    output_dir: str, display_id: str, change: dict[str, Any], overflow_pt: float
) -> bool:
    """Give tables/<id>.json the layout the float now has; render the .tex again."""
    json_path = os.path.join(output_dir, "tables", display_id + ".json")
    payload = tables.table_record_from_file(json_path)
    if payload is None:
        return False
    layout = dict(payload.get("layout") or {})
    planned = {
        key: layout.get(key)
        for key in (
            "font_size", "font_pt", "line_stretch", "estimated_height_pt",
            "estimated_float_height_pt", "fits_height",
        )
    }
    layout["font_size"] = change["to"]
    layout["font_pt"] = change["font_pt"]
    layout["line_stretch"] = change["line_stretch"]
    try:
        header = [str(value) for value in payload.get("header") or []]
        kinds = [str(value) for value in payload.get("column_kinds") or []]
        rows = [
            [cell if isinstance(cell, dict) else {"text": str(cell)} for cell in row]
            for row in (payload.get("rows") or [])
        ]
        notes = [str(note) for note in payload.get("notes") or []]
        tabular = tables._estimated_tabular_height_pt(
            layout, header, kinds, rows, payload.get("spanners"),
            [str(row) for row in (payload.get("summary_rows") or [])],
            float(change["font_pt"]) / 12.0, float(change["row_pitch_pt"]),
        )
        overhead = tables._table_float_overhead_pt(notes)
        layout["estimated_height_pt"] = round(tabular, 1)
        layout["estimated_float_height_pt"] = round(tabular + overhead, 1)
        layout["fits_height"] = bool(
            tabular + overhead <= float(tables._PAGE_TEXT_HEIGHT_PT)
        )
    except Exception:  # noqa: BLE001 - the estimate is a note; the size is the fact
        pass
    layout["height_replan"] = {
        "from": change["from"],
        "to": change["to"],
        "measured_overflow_pt": round(float(overflow_pt), 3),
        "planned": planned,
        "why": (
            "LaTeX reported the float too large for the page at the planned"
            " size; the table was set one planned size smaller"
        ),
    }
    payload["layout"] = layout
    with open(json_path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
    persisted = tables.table_record_from_file(json_path) or payload
    with open(
        os.path.join(output_dir, "tables", display_id + ".tex"), "w", encoding="utf-8"
    ) as handle:
        handle.write(tables.render_table_tex(persisted))
    return True


def replan_overflowing_tables(output_dir: str) -> dict[str, Any]:
    """Set every table float paper.log calls too large one planned size smaller.

    Writes paper.tex only when at least one float changed. The record says
    which tables overflowed, by how much, and what was done with each. The
    caller compiles again when "paper_tex_changed" is true.
    """
    record: dict[str, Any] = {
        "ran": True,
        "n_overflowing_table_floats": 0,
        "n_replanned": 0,
        "paper_tex_changed": False,
        "tables": [],
    }
    tex_path = os.path.join(str(output_dir), "paper.tex")
    try:
        # Strict: this step writes the text back, so it never reads it lossily.
        with open(tex_path, encoding="utf-8") as handle:
            tex = handle.read()
    except (OSError, UnicodeDecodeError) as exc:
        record["ran"] = False
        record["why"] = "paper.tex could not be read: " + type(exc).__name__
        return record
    overflowing = overflowing_table_floats(str(output_dir), tex)
    record["n_overflowing_table_floats"] = len(overflowing)
    new_tex = tex
    changes: list[tuple[dict[str, Any], dict[str, Any], float]] = []
    for display_id in sorted(overflowing):
        overflow_pt = overflowing[display_id]
        new_tex, change = shrink_table_float(new_tex, display_id)
        entry = {
            "display_id": display_id,
            "overflow_pt": round(float(overflow_pt), 3),
            **{key: change[key] for key in ("action", "from", "to", "why") if key in change},
        }
        if change["action"] == "set_smaller":
            record["n_replanned"] += 1
            changes.append((entry, change, overflow_pt))
        record["tables"].append(entry)
    if new_tex != tex:
        # The paper first: it is what is released. The records follow it.
        with open(tex_path, "w", encoding="utf-8") as handle:
            handle.write(new_tex)
        record["paper_tex_changed"] = True
    for entry, change, overflow_pt in changes:
        try:
            entry["record_updated"] = _update_table_record(
                str(output_dir), str(entry["display_id"]), change, overflow_pt
            )
        except Exception as exc:  # noqa: BLE001 - recorded; the paper is already set
            entry["record_updated"] = False
            entry["record_error"] = type(exc).__name__ + ": " + str(exc)
    return record
