"""A table that fits no plan at 12pt is planned for its width at a smaller size.

Dev round 105 (2026-11-17), ho_pred_college_application: all six planned
models ran, and the host's table "Model Performance on the Held-Out Test Set"
(eleven columns, six rows) fit no plan of the layout planner. Its record said
"mode": "overflow", the renderer set the natural columns, LaTeX reported
"Overfull \\hbox (508.98918pt too wide)" and table_overflow blocked the release.
With five models the same table fits on its side. Of the 203 table records of
the 61 recorded 1j runs it is the only one without a plan.

The planner measured every plan at the 12pt body size and chose a smaller font
for a table's height only. Now a table every 12pt plan has refused is planned
at \\small and then at \\footnotesize, as it is and then on its side, before it
is recorded as an overflow. A table that fits a 12pt plan never reaches the
new step.

The two width ratios are measured, not derived from point sizes. In the apa7
manuscript class \\small is ec-lmr10 at 10.95pt and \\footnotesize is ec-lmr10
at 10pt, and that design is wider for its size than lmr12: a digit is 5.875pt
at 12pt, 5.475pt at \\small and 5.000pt at \\footnotesize. A probe document in
the paper's class measured the 94 printable ASCII characters with \\settowidth
at the three sizes; the numbers below are its, and the last test of this file
measures them again where pdflatex is installed.
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import assembler, table_checks, tables  # noqa: E402
from src import table_height_repair as repair  # noqa: E402

DISPLAY = "pred_tab2_model_performance"
CAPTION = "Model Performance on the Held-Out Test Set"
SMALL_GROUP = "{\\small\\linespread{1.0}\\selectfont\\renewcommand{\\arraystretch}{1.0}"
FOOT_GROUP = "{\\footnotesize\\linespread{1.0}\\selectfont\\renewcommand{\\arraystretch}{1.0}"
LIMIT = tables.TABLE_LINE_WIDTH_PT * tables._TABLE_FIT_FRACTION

# The header and the cells of the recorded table, as its record holds them.
HEADER = [
    "Model", "AUC", "AUC 95\\% CI", "PR-AUC", "Brier (calibrated)",
    "Base-rate Brier", "Brier skill (calibrated)", "Calibration intercept",
    "Calibration slope", "Recall", "Precision",
]
KINDS = [
    "label", "proportion", "interval", "proportion", "proportion", "proportion",
    "estimate", "estimate", "estimate", "proportion", "proportion",
]
ROWS = [
    ["Stacking ensemble (best model)", ".766", "[.745, .787]", ".959", ".144",
     ".107", "-.338", "0.994", "1.965", ".937", ".897"],
    ["Random forest", ".764", "[.741, .785]", ".957", "--", "--", "--", "--",
     "--", ".071", ".991"],
    ["Logistic regression", ".756", "[.734, .775]", ".957", "--", "--", "--",
     "--", "--", ".311", ".986"],
    ["XGBoost", ".753", "[.732, .773]", ".957", "--", "--", "--", "--", "--",
     ".173", ".994"],
    ["Multilayer perceptron", ".749", "[.725, .771]", ".955", "--", "--", "--",
     "--", "--", ".725", ".935"],
    ["Elastic net", ".646", "[.618, .670]", ".924", "--", "--", "--", "--",
     "--", ".002", "1.000"],
]
NOTES = [
    "AUC = area under the receiver operating characteristic curve; CI ="
    " confidence interval; PR-AUC = area under the precision-recall curve.",
    "AUC and its 95% CI: the analysis's own recorded values (no per-model test"
    " predictions were recorded).",
    "Calibration intercept and slope are recorded for the Stacking ensemble"
    " only; other rows show a dash.",
    "Brier (calibrated) and Brier skill (calibrated) describe the Stacking"
    " ensemble on the calibrated probability scale, with the base-rate Brier"
    " (the constant predictor at the test base rate) beside them. Brier (raw)"
    " is the uncalibrated model output and is labelled raw.",
    "Held-out test split, n = 3{,}490.",
]

#: ec-lmr10 at 10pt, the font \footnotesize sets in the paper's class: the
#: advance width in points of each printable ASCII character, as the probe
#: measured it. \small is the same font at 10.95pt, so 1.095 times these.
LMR10_WIDTHS_PT = {
    33: 2.778, 34: 3.738, 35: 8.333, 36: 5.000, 37: 8.333, 38: 7.778, 39: 2.778,
    40: 3.889, 41: 3.889, 42: 5.000, 43: 7.778, 44: 2.778, 45: 3.333, 46: 2.778,
    47: 5.000, 48: 5.000, 49: 5.000, 50: 5.000, 51: 5.000, 52: 5.000, 53: 5.000,
    54: 5.000, 55: 5.000, 56: 5.000, 57: 5.000, 58: 2.778, 59: 2.778, 60: 7.778,
    61: 7.778, 62: 7.778, 63: 4.722, 64: 7.778, 65: 7.500, 66: 7.083, 67: 7.222,
    68: 7.639, 69: 6.806, 70: 6.528, 71: 7.847, 72: 7.500, 73: 3.611, 74: 5.139,
    75: 7.778, 76: 6.250, 77: 9.167, 78: 7.500, 79: 7.778, 80: 6.806, 81: 7.778,
    82: 7.361, 83: 5.556, 84: 7.222, 85: 7.500, 86: 7.500, 87: 10.278, 88: 7.500,
    89: 7.500, 90: 6.111, 91: 2.778, 92: 5.000, 93: 2.778, 94: 5.556, 95: 7.500,
    96: 2.778, 97: 5.000, 98: 5.556, 99: 4.444, 100: 5.556, 101: 4.444, 102: 3.055,
    103: 5.000, 104: 5.556, 105: 2.778, 106: 3.055, 107: 5.278, 108: 2.778, 109: 8.333,
    110: 5.556, 111: 5.000, 112: 5.556, 113: 5.278, 114: 3.917, 115: 3.944, 116: 3.889,
    117: 5.556, 118: 5.278, 119: 7.222, 120: 5.278, 121: 5.278, 122: 4.444, 123: 5.000,
    124: 2.778, 125: 5.000, 126: 5.556,
}
LMR10_SPACE_PT = 3.333
SIZE_OVER_10PT = {"small": 1.095, "footnotesize": 1.0}

#: Whole strings of the recorded table, measured by the same probe:
#: (text, at 12pt, at \small, at \footnotesize).
MEASURED_STRINGS = (
    ("[.745, .787]", 55.48648, 51.70815, 47.2221),
    ("[.618, .670]", 55.48648, 51.70815, 47.2221),
    ("1.000", 26.76393, 24.9416, 22.77776),
    ("perceptron", 55.15929, 51.46504, 47.00014),
    ("Multilayer", 52.8713, 49.30598, 45.02835),
    ("(calibrated)", 60.05524, 55.99733, 51.1392),
    ("Calibration", 58.09755, 54.17168, 49.47194),
    ("regression", 50.39394, 47.02425, 42.94458),
)

#: What the planner gave BEFORE this change, computed on the parent commit's
#: code and written here as literals, so that a change of the 12pt arithmetic
#: fails a test (a comparison of the new code with itself would not).
#: The layout of the same table with five models:
FIVE_MODEL_LAYOUT_AT_12PT = {
    "base_mode": "wrapped",
    "column_spec": (
        "@{}>{\\raggedright\\arraybackslash}p{71.3pt}"
        ">{\\raggedright\\arraybackslash}p{76.9pt}"
        ">{\\raggedright\\arraybackslash}p{60.1pt}"
        ">{\\raggedright\\arraybackslash}p{63.7pt}"
        ">{\\raggedright\\arraybackslash}p{56.5pt}"
        ">{\\raggedright\\arraybackslash}p{67.2pt}@{}"
    ),
    "estimated_float_height_pt": 544.2,
    "estimated_height_pt": 428.2,
    "estimated_width_pt": 455.66,
    "fits": True,
    "fits_height": True,
    "font_pt": 12.0,
    "font_size": "",
    "line_stretch": None,
    "line_width_pt": 469.755,
    "mode": "transpose",
    "page_text_height_pt": 648.0,
    "spanners": [],
    "transposed": True,
    "widths_pt": [71.27, 76.86, 60.15, 63.73, 56.49, 67.16],
    "wrapped_columns": [0, 1, 2, 3, 5],
}
#: (minimum, natural) of each of the eleven columns of the six-model table:
BOUNDS_AT_12PT = [
    (55.83200000000001, 163.0), (27.102, 26.102), (56.487, 68.203),
    (27.102, 46.661), (61.054, 89.91600000000003), (26.945, 78.067),
    (61.054, 114.46200000000002), (59.097, 107.70700000000001),
    (59.097, 87.538), (32.494, 31.494),
    (47.574000000000005, 46.574000000000005),
]
MIN_WORD_AT_12PT = {
    "Stacking ensemble (best model)": 47.413000000000004,
    "Black/African-American": 73.61500000000001,
    "perceptron": 55.83200000000001,
}
ATOMIC_INTERVAL_AT_12PT = 56.487

DOC_HEAD = (
    "\\documentclass[man,floatsintext,longtable]{apa7}\n"
    "\\usepackage[utf8]{inputenc}\n"
    "\\usepackage[T1]{fontenc}\n"
    "\\usepackage{booktabs,array,threeparttable}\n"
    "\\title{Test manuscript}\n"
    "\\author{Test Author}\n"
    "\\affiliation{Test University}\n"
    "\\shorttitle{Test}\n"
    "\\begin{document}\n"
    "\\maketitle\n"
    "Some text before the table.\n\n"
)
DOC_TAIL = "\nSome text after the table.\n\\end{document}\n"


def _built(rows: list[list[str]]) -> dict:
    return {
        "header": list(HEADER),
        "column_kinds": list(KINDS),
        "rows": [list(row) for row in rows],
        "notes": list(NOTES),
        "interval_estimates": {2: 1},
    }


def _record(rows: list[list[str]] | None = None) -> dict:
    """The table's record as the host builds it (width plan, then height plan)."""
    return tables._build_table_record(
        DISPLAY, _built(ROWS if rows is None else rows), caption=CAPTION
    )


def _cells(rows: list[list[str]]) -> list[list[dict]]:
    return _record(rows)["rows"]


def _ratios() -> dict[str, float]:
    return dict(tables._TABLE_WIDTH_PLANS)


def _placed_float(record: dict, folder: Path) -> str:
    """The float as the assembler places it, from the record's rendered file."""
    (folder / "tables").mkdir(parents=True, exist_ok=True)
    name = str(record["display_id"])
    (folder / "tables" / (name + ".tex")).write_text(
        tables.render_table_tex(record), encoding="utf-8"
    )
    return assembler.build_table_float({
        "id": name, "title": record["caption"], "note": record["note"],
        "file": "tables/" + name + ".tex", "output_dir": str(folder),
    })


# --- the two ratios ------------------------------------------------------------------

def test_the_plans_are_small_and_then_footnotesize() -> None:
    assert [name for name, _ in tables._TABLE_WIDTH_PLANS] == ["small", "footnotesize"]
    # The sizes are the two the height plans and the renderer already know.
    assert [name for name, _ in tables._TABLE_WIDTH_PLANS] == [
        plan[0] for plan in tables._TABLE_HEIGHT_PLANS[1:]
    ]
    ratios = _ratios()
    assert 0.0 < ratios["footnotesize"] < ratios["small"] < 1.0


def test_the_height_plans_are_as_they_were() -> None:
    # The width plan has ratios of its own; the height plans keep their rows.
    assert tables._TABLE_HEIGHT_PLANS == (
        ("", 12.0, 21.75, None),
        ("small", 10.0, 13.0, "1.0"),
        ("footnotesize", 9.0, 12.0, "1.0"),
    )


@pytest.mark.parametrize("size", ["small", "footnotesize"])
def test_no_character_is_planned_narrower_than_latex_sets_it(size: str) -> None:
    ratio = _ratios()[size]
    assert sorted(LMR10_WIDTHS_PT) == sorted(tables._CHAR_WIDTHS_PT)
    for code, at_10pt in LMR10_WIDTHS_PT.items():
        set_width = at_10pt * SIZE_OVER_10PT[size]
        planned = tables._CHAR_WIDTHS_PT[code] * ratio
        assert planned >= set_width, (chr(code), planned, set_width)
    assert tables._SPACE_WIDTH_PT * ratio >= LMR10_SPACE_PT * SIZE_OVER_10PT[size]


@pytest.mark.parametrize("size", ["small", "footnotesize"])
def test_the_point_sizes_would_plan_text_too_narrow(size: str) -> None:
    # The mistake the design of this change made first: 10/12 and 9/12, the
    # numbers of the height plans, are not the widths this class sets. The
    # planner's ratio of each size is above them.
    wrong = {"small": 10.0 / 12.0, "footnotesize": 9.0 / 12.0}[size]
    assert _ratios()[size] > wrong
    too_narrow = [
        code
        for code, at_10pt in LMR10_WIDTHS_PT.items()
        if tables._CHAR_WIDTHS_PT[code] * wrong < at_10pt * SIZE_OVER_10PT[size]
    ]
    assert len(too_narrow) == len(LMR10_WIDTHS_PT)


@pytest.mark.parametrize("text, at_12pt, at_small, at_footnotesize", MEASURED_STRINGS)
def test_the_recorded_tables_own_strings_are_planned_no_narrower_than_set(
    text: str, at_12pt: float, at_small: float, at_footnotesize: float
) -> None:
    ratios = _ratios()
    planned = tables._text_width_pt(text)
    # At 12pt the planner's sum of advance widths is the width LaTeX sets, up
    # to the kerning between letters, which can go either way ("perceptron" is
    # set 0.33pt wider than its sum, "Multilayer" 0.65pt narrower) and is what
    # the 1pt safety margin is for.
    safety = tables._COLUMN_SAFETY_PT
    assert abs(planned - at_12pt) < safety
    assert planned + safety >= at_12pt
    # At a smaller size the same margin covers it, and the ratio leaves more.
    assert planned * ratios["small"] + safety >= at_small
    assert planned * ratios["footnotesize"] + safety >= at_footnotesize
    assert (planned * ratios["small"] + safety) - at_small >= (planned + safety) - at_12pt
    assert (planned * ratios["footnotesize"] + safety) - at_footnotesize >= (
        (planned + safety) - at_12pt
    )


# --- the scale reaches the text and leaves the margin --------------------------------

def test_the_safety_margin_is_added_after_the_scale() -> None:
    text = "[.745, .787]"
    width = tables._text_width_pt(text)
    for scale in (1.0, 0.953, 0.871):
        assert tables._atomic_cell_width(text, scale) == width * scale + 1.0
        assert tables._min_word_width_pt("perceptron", scale) == (
            tables._text_width_pt("perceptron") * scale + 1.0
        )
    cells = [{"text": ".766", "kind": "proportion"}, {"text": "1.000", "kind": "proportion"}]
    minimum, natural = tables._column_width_bounds("AUC", cells, "proportion", 0.871)
    assert natural == tables._text_width_pt("1.000") * 0.871
    assert minimum == natural + 1.0


def test_at_scale_one_every_bound_is_the_bound_as_before() -> None:
    # Against the parent commit's own values, written out above.
    cells = _cells(ROWS)
    for index, title in enumerate(HEADER):
        column = [row[index] for row in cells]
        assert tables._column_width_bounds(title, column, KINDS[index]) == (
            BOUNDS_AT_12PT[index]
        ), title
        assert tables._column_width_bounds(title, column, KINDS[index], 1.0) == (
            BOUNDS_AT_12PT[index]
        ), title
    for text, before in MIN_WORD_AT_12PT.items():
        assert tables._min_word_width_pt(text) == before
        assert tables._min_word_width_pt(text, 1.0) == before
    assert tables._min_word_width_pt("") == 1.0
    assert tables._atomic_cell_width("[.745, .787]") == ATOMIC_INTERVAL_AT_12PT
    assert tables._atomic_cell_width("[.745, .787]", 1.0) == ATOMIC_INTERVAL_AT_12PT


def test_the_space_between_columns_does_not_shrink_with_the_font() -> None:
    cells = _cells(ROWS)
    t_header, t_kinds, t_rows, t_spanners = tables._transpose_table(HEADER, KINDS, cells)
    plan = tables._plan_rows(t_header, t_kinds, t_rows, t_spanners, scale=0.953)
    assert plan is not None
    assert plan["estimated_width_pt"] == pytest.approx(
        sum(plan["widths_pt"]) + 12.0 * (len(plan["widths_pt"]) - 1), abs=0.05
    )


# --- the recorded table --------------------------------------------------------------

def test_at_12pt_the_six_model_table_fits_no_plan() -> None:
    cells = _cells(ROWS)
    assert tables._plan_rows(HEADER, KINDS, cells) is None
    t_header, t_kinds, t_rows, t_spanners = tables._transpose_table(HEADER, KINDS, cells)
    assert tables._plan_rows(t_header, t_kinds, t_rows, t_spanners) is None
    assert tables._plan_panels(HEADER, KINDS, cells) is None


def test_the_six_model_table_is_planned_on_its_side_at_small() -> None:
    record = _record()
    layout = record["layout"]
    assert layout["mode"] == "transpose"
    assert layout["transposed"] is True
    assert layout["fits"] is True
    assert layout["width_font_size"] == "small"
    assert layout["width_scale"] == _ratios()["small"]
    assert layout["estimated_width_pt"] <= round(LIMIT, 2)
    assert layout["line_width_pt"] == tables.TABLE_LINE_WIDTH_PT
    # Set at the size it was measured for, in the one group the renderer writes.
    assert layout["font_size"] == "small"
    assert layout["line_stretch"] == "1.0"
    assert layout["fits_height"] is True
    # One label column and one column a model.
    assert len(layout["widths_pt"]) == 1 + len(ROWS)
    assert "p{" in layout["column_spec"]


def test_every_model_column_holds_its_interval_at_the_size_it_is_set() -> None:
    layout = _record()["layout"]
    ratio = _ratios()["small"]
    floor = tables._text_width_pt("[.745, .787]") * ratio + 1.0
    interval_at_small = 51.70815  # the probe's measure of "[.745, .787]" at \small
    assert floor > interval_at_small + 1.0
    model_columns = layout["widths_pt"][1:]
    for width in model_columns:
        assert width >= round(floor, 2)
    # At least one model column sits on its floor, with nothing to spare: the
    # case in which a ratio that is too small splits an interval over two lines.
    assert min(model_columns) == pytest.approx(floor, abs=0.011)


def test_the_five_model_table_is_planned_at_12pt_as_before() -> None:
    layout = _record(ROWS[:5])["layout"]
    # The whole layout is the one the parent commit's code gave, key for key.
    assert layout == FIVE_MODEL_LAYOUT_AT_12PT
    assert layout["mode"] == "transpose"
    assert layout["fits"] is True
    assert layout["font_size"] == ""
    assert layout["font_pt"] == 12.0
    assert layout["line_stretch"] is None
    assert "width_font_size" not in layout
    assert "width_scale" not in layout
    # The plan is the 12pt plan of the transposed table, to the last key.
    cells = _cells(ROWS[:5])
    t_header, t_kinds, t_rows, t_spanners = tables._transpose_table(HEADER, KINDS, cells)
    plain = tables._plan_rows(t_header, t_kinds, t_rows, t_spanners)
    assert plain is not None
    for key, value in plain.items():
        if key not in ("mode", "transposed"):
            assert layout[key] == value, key


def test_a_table_that_fits_a_12pt_plan_carries_no_new_key() -> None:
    built = {
        "header": ["Model", "AUC", "95\\% CI"],
        "column_kinds": ["text", "proportion", "interval"],
        "rows": [["Logistic regression", ".756", "[.734, .775]"]],
        "notes": [],
    }
    layout = tables._build_table_record("demo", built, caption="Demo")["layout"]
    assert layout["mode"] == "plain"
    assert "width_font_size" not in layout and "width_scale" not in layout


def test_a_table_that_fits_at_no_size_is_still_an_overflow() -> None:
    # A row label that is one unbreakable word wider than the line at every
    # size: it cannot wrap, one row cannot be turned on its side, and every
    # panel would carry the label.
    word = "a" * 140
    assert tables._text_width_pt(word) * _ratios()["footnotesize"] > LIMIT
    built = {
        "header": ["Label", "Value", "Other"],
        "column_kinds": ["text", "estimate", "estimate"],
        "rows": [[word, "1", "2"]],
        "notes": [],
    }
    layout = tables._build_table_record("demo", built, caption="Demo")["layout"]
    assert layout["mode"] == "overflow"
    assert layout["fits"] is False
    assert "width_font_size" not in layout and "width_scale" not in layout
    assert layout["font_size"] == ""


def test_footnotesize_is_tried_when_small_is_not_enough() -> None:
    # The same table with one longer unbreakable word among its measures: on
    # its side the label column then needs more than \small leaves it.
    header = list(HEADER)
    header[8] = "Miscalibration slope"
    built = dict(_built(ROWS), header=header)
    record = tables._build_table_record(DISPLAY, built, caption=CAPTION)
    cells = record["rows"]
    t_header, t_kinds, t_rows, t_spanners = tables._transpose_table(header, KINDS, cells)
    ratios = _ratios()
    assert tables._plan_rows(header, KINDS, cells, scale=ratios["small"]) is None
    assert tables._plan_rows(t_header, t_kinds, t_rows, t_spanners, scale=ratios["small"]) is None
    layout = record["layout"]
    assert layout["mode"] == "transpose"
    assert layout["width_font_size"] == "footnotesize"
    assert layout["width_scale"] == ratios["footnotesize"]
    assert layout["font_size"] == "footnotesize"
    assert layout["line_stretch"] == "1.0"
    assert layout["estimated_width_pt"] <= round(LIMIT, 2)


def test_seven_models_fit_at_no_size_and_stay_an_overflow() -> None:
    # What this change does not reach: with a seventh model the table on its
    # side has eight columns, and their intervals alone are wider than the
    # line at \footnotesize. It is recorded as an overflow, as before.
    seventh = ["Gradient boosting", ".751", "[.729, .772]", ".956", "--", "--",
               "--", "--", "--", ".420", ".970"]
    layout = _record(ROWS + [seventh])["layout"]
    assert layout["mode"] == "overflow"
    assert layout["fits"] is False
    assert "width_font_size" not in layout


# --- the height plan -----------------------------------------------------------------

def _height(layout: dict) -> dict:
    cells = _cells(ROWS)
    return tables._plan_table_height(layout, HEADER, KINDS, cells, None, [], NOTES)


def test_the_height_plan_starts_from_the_width_plans_size() -> None:
    base = {key: value for key, value in _record()["layout"].items()}
    # This table is short: without a width size its height fits at 12pt.
    without = dict(base)
    without.pop("width_font_size")
    assert _height(without)["font_size"] == ""
    assert _height(dict(base, width_font_size="small"))["font_size"] == "small"
    assert _height(dict(base, width_font_size="footnotesize"))["font_size"] == "footnotesize"
    for size in ("small", "footnotesize"):
        assert _height(dict(base, width_font_size=size))["line_stretch"] == "1.0"


def test_a_width_size_the_height_plan_does_not_know_starts_from_the_smallest() -> None:
    # Never from 12pt: the columns were measured for something smaller.
    base = dict(_record()["layout"])
    unknown = _height(dict(base, width_font_size="scriptsize"))
    assert unknown["font_size"] == "footnotesize"
    assert unknown["line_stretch"] == "1.0"


def test_the_height_plan_may_still_go_below_the_width_plans_size() -> None:
    # A table planned for its width at \small and too tall for a page at
    # \small is set at \footnotesize, never back at 12pt.
    record = _record()
    layout = dict(record["layout"])
    assert layout["width_font_size"] == "small"
    summary = ["A summary row."] * 22
    tall = tables._plan_table_height(
        layout, HEADER, KINDS, record["rows"], None, summary, record["notes"]
    )
    assert tall["font_size"] == "footnotesize"
    assert tall["fits_height"] is True
    # Too tall for any size: the smallest plan, recorded as not fitting.
    taller = tables._plan_table_height(
        layout, HEADER, KINDS, record["rows"], None, ["A summary row."] * 80,
        record["notes"],
    )
    assert taller["font_size"] == "footnotesize"
    assert taller["fits_height"] is False


# --- what the paper gets -------------------------------------------------------------

def test_the_size_group_is_written_once_and_the_assembler_keeps_it(tmp_path: Path) -> None:
    record = _record()
    rendered = tables.render_table_tex(record)
    size_commands = re.compile(r"\\(?:small|footnotesize)(?![A-Za-z])")
    assert rendered.count(SMALL_GROUP) == 1
    # One size command for the tabular (the other is the note's own).
    assert size_commands.findall(rendered) == ["\\small", "\\footnotesize"]
    placed = _placed_float(record, tmp_path)
    assert placed.count(SMALL_GROUP) == 1
    assert size_commands.findall(placed) == ["\\small", "\\footnotesize"]
    # The group opens before the tabular and closes after it.
    start = placed.index(SMALL_GROUP)
    assert placed.index("\\begin{tabular}") > start
    assert placed[placed.index("\\end{tabular}") + len("\\end{tabular}"):].lstrip().startswith("}")
    # Every cell of the record is in the float, and no cell twice over.
    for row in ROWS:
        assert placed.count(row[2]) == 1


def test_the_height_repair_sets_a_width_planned_table_one_size_smaller(
    tmp_path: Path,
) -> None:
    record = _record()
    float_tex = _placed_float(record, tmp_path)
    (tmp_path / "tables" / (DISPLAY + ".json")).write_text(
        json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    tex = DOC_HEAD + float_tex + DOC_TAIL
    (tmp_path / "paper.tex").write_text(tex, encoding="utf-8")
    line = tex.count("\n", 0, tex.index("\\end{table}")) + 1
    (tmp_path / "paper.log").write_text(
        "(./paper.tex\nLaTeX2e\n\nLaTeX Warning: Float too large for page by"
        " 19.46611pt on input line " + str(line) + ".\n)\n",
        encoding="utf-8",
    )
    result = repair.replan_overflowing_tables(str(tmp_path))
    assert result["n_replanned"] == 1
    assert result["tables"][0]["from"] == "small"
    assert result["tables"][0]["to"] == "footnotesize"
    after = (tmp_path / "paper.tex").read_text(encoding="utf-8")
    assert after.count(FOOT_GROUP) == 1 and SMALL_GROUP not in after
    written = json.loads((tmp_path / "tables" / (DISPLAY + ".json")).read_text())
    layout = written["layout"]
    assert layout["font_size"] == "footnotesize"
    # The columns keep the widths they were measured for at \small: text set
    # smaller than it was measured for has room to spare.
    assert layout["width_font_size"] == "small"
    assert layout["widths_pt"] == record["layout"]["widths_pt"]
    assert layout["column_spec"] == record["layout"]["column_spec"]
    # At the smallest size the repair stops, as for any table.
    (tmp_path / "paper.log").write_text(
        "(./paper.tex\nLaTeX2e\n\nLaTeX Warning: Float too large for page by"
        " 19.46611pt on input line "
        + str(after.count("\n", 0, after.index("\\end{table}")) + 1) + ".\n)\n",
        encoding="utf-8",
    )
    again = repair.replan_overflowing_tables(str(tmp_path))
    assert again["n_replanned"] == 0
    assert again["tables"][0]["action"] == "none"


# --- LaTeX itself --------------------------------------------------------------------

def _pdflatex(folder: Path, name: str = "paper") -> str:
    for _ in range(2):
        subprocess.run(
            ["pdflatex", "-interaction=nonstopmode", name + ".tex"],
            cwd=folder, capture_output=True, text=True, timeout=180,
        )
    return (folder / (name + ".log")).read_text(encoding="utf-8", errors="replace")


def _overfull_boxes(log: str) -> list[float]:
    return [
        float(width)
        for width in re.findall(r"Overfull \\hbox \(([0-9.]+)pt too wide\)", log)
    ]


def _with_values_in_boxes(float_tex: str) -> str:
    """The float with every printed value in an \\mbox.

    A p{} cell is set ragged, so an interval in a column too narrow for it is
    broken at its space and LaTeX reports nothing. In an \\mbox it cannot
    break: a column too narrow for a value then shows as an overfull box.
    """
    lines = []
    for line in float_tex.split("\n"):
        if " & " in line and line.rstrip().endswith("\\\\"):
            body = line.rstrip()[:-2].rstrip()
            cells = body.split(" & ")
            boxed = []
            for cell in cells:
                plain = cell.strip().replace("\\ensuremath{-}", "-")
                if tables._ATOMIC_VALUE_RE.match(plain):
                    boxed.append("\\mbox{" + cell.strip() + "}")
                else:
                    boxed.append(cell)
            line = " & ".join(boxed) + " \\\\"
        lines.append(line)
    return "\n".join(lines)


@pytest.mark.skipif(shutil.which("pdflatex") is None, reason="pdflatex not installed")
def test_the_six_model_table_compiles_inside_the_line(tmp_path: Path) -> None:
    record = _record()
    float_tex = _placed_float(record, tmp_path)
    (tmp_path / "paper.tex").write_text(DOC_HEAD + float_tex + DOC_TAIL, encoding="utf-8")
    log = _pdflatex(tmp_path)
    assert "Output written on paper.pdf" in log, log[-1500:]
    assert _overfull_boxes(log) == []
    assert "Float too large" not in log
    assert not table_checks._parse_log_overfulls(str(tmp_path))
    # No value is split: with every value in a box there is still no overfull.
    boxed = _with_values_in_boxes(float_tex)
    # Ten rows of measures for six models; the 25 dashes are not values.
    assert boxed.count("\\mbox{") == 60 - 25
    (tmp_path / "boxed.tex").write_text(DOC_HEAD + boxed + DOC_TAIL, encoding="utf-8")
    boxed_log = _pdflatex(tmp_path, "boxed")
    assert "Output written on boxed.pdf" in boxed_log, boxed_log[-1500:]
    assert _overfull_boxes(boxed_log) == []


@pytest.mark.skipif(shutil.which("pdflatex") is None, reason="pdflatex not installed")
def test_the_boxed_compile_does_see_a_column_too_narrow_for_its_value(
    tmp_path: Path,
) -> None:
    # The control of the test above: the same table with one column (XGBoost,
    # whose header is short) at the width the point sizes would give its
    # interval (10/12 of the 12pt width). LaTeX breaks the interval at its
    # space and reports nothing for the plain float; the boxed float shows it.
    record = _record()
    layout = record["layout"]
    column = 1 + [row[0] for row in ROWS].index("XGBoost")
    narrow = round(tables._text_width_pt("[.732, .773]") * 10.0 / 12.0 + 1.0, 2)
    old = "p{" + f"{layout['widths_pt'][column]:.1f}" + "pt}"
    pieces = layout["column_spec"].split("p{")
    assert ("p{" + pieces[column + 1]).startswith(old)
    pieces[column + 1] = f"{narrow:.1f}" + "pt}" + pieces[column + 1].split("pt}", 1)[1]
    layout["column_spec"] = "p{".join(pieces)
    layout["widths_pt"][column] = narrow
    assert narrow < 51.70815  # the interval at \small, as the probe measured it
    float_tex = _placed_float(record, tmp_path)
    (tmp_path / "paper.tex").write_text(DOC_HEAD + float_tex + DOC_TAIL, encoding="utf-8")
    plain_log = _pdflatex(tmp_path)
    assert "Output written on paper.pdf" in plain_log, plain_log[-1500:]
    assert _overfull_boxes(plain_log) == []
    (tmp_path / "boxed.tex").write_text(
        DOC_HEAD + _with_values_in_boxes(float_tex) + DOC_TAIL, encoding="utf-8"
    )
    boxed_log = _pdflatex(tmp_path, "boxed")
    assert "Output written on boxed.pdf" in boxed_log, boxed_log[-1500:]
    assert _overfull_boxes(boxed_log) != []


PROBE = (
    "\\documentclass[man,floatsintext,longtable]{apa7}\n"
    "\\usepackage[utf8]{inputenc}\n"
    "\\usepackage[T1]{fontenc}\n"
    "\\usepackage{booktabs,array,threeparttable}\n"
    "\\title{Probe}\\shorttitle{Probe}\\author{Probe}\\affiliation{Probe}\n"
    "\\newdimen\\probedim\n"
    "\\newcount\\probecount\n"
    "\\makeatletter\n"
    "\\newcommand{\\probesize}[1]{%\n"
    "  \\typeout{PROBE SIZE #1 fsize=\\f@size\\space font=\\fontname\\font\\space"
    " space=\\the\\fontdimen2\\font}%\n"
    "  \\probecount=33\n"
    "  \\loop\n"
    "    \\settowidth{\\probedim}{\\char\\probecount}%\n"
    "    \\typeout{PROBE CHAR #1 \\the\\probecount\\space\\the\\probedim}%\n"
    "    \\advance\\probecount by 1\n"
    "  \\ifnum\\probecount<127 \\repeat\n"
    "}\n"
    "\\makeatother\n"
    "\\begin{document}\n"
    "\\maketitle\n"
    "Text.\n"
    "\\begin{table}[t]\n"
    "\\begin{threeparttable}\n"
    "\\caption{\\textit{Probe}}\n"
    "\\probesize{normal}\n"
    "{\\small\\linespread{1.0}\\selectfont\\renewcommand{\\arraystretch}{1.0}"
    "\\probesize{small}}\n"
    "{\\footnotesize\\linespread{1.0}\\selectfont\\renewcommand{\\arraystretch}{1.0}"
    "\\probesize{footnotesize}}\n"
    "\\begin{tabular}{@{}lr@{}}\n"
    "a & 1 \\\\\n"
    "\\end{tabular}\n"
    "\\end{threeparttable}\n"
    "\\end{table}\n"
    "\\end{document}\n"
)


@pytest.mark.skipif(shutil.which("pdflatex") is None, reason="pdflatex not installed")
def test_the_probe_measures_the_numbers_this_file_holds(tmp_path: Path) -> None:
    (tmp_path / "probe.tex").write_text(PROBE, encoding="utf-8")
    log = _pdflatex(tmp_path, "probe")
    assert "Output written on probe.pdf" in log, log[-1500:]
    sizes = dict(re.findall(r"PROBE SIZE (\w+) fsize=([0-9.]+) ", log))
    assert sizes == {"normal": "12", "small": "10.95", "footnotesize": "10"}
    fonts = dict(re.findall(r"PROBE SIZE (\w+) fsize=[0-9.]+ font=(\S+)", log))
    assert fonts["normal"] == "ec-lmr12"
    assert fonts["small"] == "ec-lmr10" and fonts["footnotesize"] == "ec-lmr10"
    measured: dict[str, dict[int, float]] = {}
    for size, code, width in re.findall(r"PROBE CHAR (\w+) (\d+) ([0-9.]+)pt", log):
        measured.setdefault(size, {})[int(code)] = float(width)
    assert {size: len(widths) for size, widths in measured.items()} == {
        "normal": 94, "small": 94, "footnotesize": 94,
    }
    ratios = _ratios()
    for code, planner_width in tables._CHAR_WIDTHS_PT.items():
        # The planner's 12pt table is the width LaTeX sets at 12pt.
        assert measured["normal"][code] == pytest.approx(planner_width, abs=0.001)
        assert measured["footnotesize"][code] == pytest.approx(
            LMR10_WIDTHS_PT[code], abs=0.001
        )
        assert measured["small"][code] == pytest.approx(
            LMR10_WIDTHS_PT[code] * 1.095, abs=0.001
        )
        for size in ("small", "footnotesize"):
            assert measured[size][code] <= planner_width * ratios[size]
    # Each ratio is the largest measured one, rounded up to three decimals.
    for size in ("small", "footnotesize"):
        largest = max(
            measured[size][code] / measured["normal"][code] for code in measured[size]
        )
        assert largest <= ratios[size] < largest + 0.001
