"""The fix trial (2026-11-10), repair 5: a table too tall for its page.

Round 2's ho_pred was blocked by table_overflow, its only blocking signal:
"table float is too large for the page by 19.5pt ... Model Performance on the
Held-Out Test Set". The planner had estimated the float at 566pt and chosen
the 12pt plan; LaTeX set it at 667.5pt.

src.table_height_repair runs after the release compile and uses LaTeX's own
measurement: a TABLE float that paper.log reports as too large is set at the
next planned size, in place, with the size group the renderer and the
assembler write for a table planned at that size. Nothing is estimated and no
limit changes; a float that fits is never touched; a float already at the
smallest plan is left for table_overflow to block.
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import assembler, finalize, table_checks, tables  # noqa: E402
from src import table_height_repair as repair  # noqa: E402

HO_PRED_R2 = ROOT / "output" / "p1j_r2_ho_pred_college_application_r1"
DISPLAY = "demo_tab2_performance"
SMALL_GROUP = "{\\small\\linespread{1.0}\\selectfont\\renewcommand{\\arraystretch}{1.0}"
FOOT_GROUP = "{\\footnotesize\\linespread{1.0}\\selectfont\\renewcommand{\\arraystretch}{1.0}"
TOO_LARGE = "Float too large for page"

LONG_NOTE = (
    "AUC = area under the receiver operating characteristic curve; CI ="
    " confidence interval. Every row is one model of the planned set, fitted on"
    " the training partition and scored once on the held-out test partition."
    " The interval is a percentile interval over cluster resamples of the test"
    " partition, so it reflects the grouping of students in schools. Precision,"
    " recall and the flag rate are read at the threshold chosen on the training"
    " partition and are not tuned on the test partition. A cell shown as a dash"
    " means the analysis did not record that quantity for the model in this row,"
    " and no value was filled in for it afterwards."
)

DOC_HEAD = (
    "\\documentclass[man,floatsintext,longtable]{apa7}\n"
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


def _planned(record: dict, font_size: str) -> dict:
    """The record with the layout the planner writes for one of its plans."""
    planned = json.loads(json.dumps(record))
    plans = {name: (pt, pitch, stretch) for name, pt, pitch, stretch in tables._TABLE_HEIGHT_PLANS}
    font_pt, pitch, stretch = plans[font_size]
    layout = planned["layout"]
    layout.pop("height_replan", None)
    layout["font_size"] = font_size
    layout["font_pt"] = font_pt
    layout["line_stretch"] = stretch
    tabular = tables._estimated_tabular_height_pt(
        layout, planned["header"], planned["column_kinds"], planned["rows"],
        planned.get("spanners"), planned.get("summary_rows") or [],
        font_pt / 12.0, pitch,
    )
    overhead = tables._table_float_overhead_pt(planned["notes"])
    layout["estimated_height_pt"] = round(tabular, 1)
    layout["estimated_float_height_pt"] = round(tabular + overhead, 1)
    return planned


def _record(n_rows: int = 22, *, display_id: str = DISPLAY, font_size: str = "") -> dict:
    """A table record placed at the given plan (12pt unless said otherwise).

    The recorded case is a table the planner put at 12pt on an estimate that
    was too low. These tests set the plan themselves, so they do not depend on
    what the planner's estimate makes of this small table.
    """
    built = {
        "caption": "Model Performance on the Held-Out Test Set",
        "header": ["Model", "AUC", "95\\% CI"],
        "column_kinds": ["text", "proportion", "interval"],
        "rows": [
            ["Model number " + str(index + 1), ".8" + str(10 + index), "[.79, .86]"]
            for index in range(n_rows)
        ],
        "notes": [LONG_NOTE],
    }
    record = tables._build_table_record(display_id, built, caption=built["caption"])
    return _planned(record, font_size)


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


def _write_run(folder: Path, record: dict, *, log_line: int | None,
               extra_floats: str = "") -> str:
    """paper.tex with the placed float, the record files and a paper.log."""
    float_tex = _placed_float(record, folder)
    (folder / "tables" / (str(record["display_id"]) + ".json")).write_text(
        json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    tex = DOC_HEAD + extra_floats + float_tex + DOC_TAIL
    (folder / "paper.tex").write_text(tex, encoding="utf-8")
    log = "(./paper.tex\nLaTeX2e\n"
    if log_line is not None:
        log += (
            "\nLaTeX Warning: Float too large for page by 19.46611pt on input line "
            + str(log_line) + ".\n"
        )
    (folder / "paper.log").write_text(log + ")\n", encoding="utf-8")
    return tex


def _line_of(tex: str, needle: str) -> int:
    return tex.count("\n", 0, tex.index(needle)) + 1


# --- one float, in memory ------------------------------------------------------------

def test_the_plans_are_walked_in_the_planners_own_order() -> None:
    assert [plan[0] for plan in tables._TABLE_HEIGHT_PLANS] == ["", "small", "footnotesize"]
    assert repair.next_smaller_plan("")["font_size"] == "small"
    assert repair.next_smaller_plan("small")["font_size"] == "footnotesize"
    assert repair.next_smaller_plan("footnotesize") is None
    assert repair.next_smaller_plan("tiny") is None


def test_a_12pt_float_becomes_the_float_of_a_table_planned_small(tmp_path: Path) -> None:
    record = _record()
    placed = _placed_float(record, tmp_path / "a")
    assert SMALL_GROUP not in placed
    shrunk, change = repair.shrink_table_float(placed, DISPLAY)
    assert change["action"] == "set_smaller"
    assert (change["from"], change["to"]) == ("", "small")
    # Byte for byte what the renderer and the assembler write for that plan.
    assert shrunk == _placed_float(_planned(record, "small"), tmp_path / "b")
    # Only the size group was added: without it the float is the one it was.
    assert shrunk.replace(SMALL_GROUP + "\n", "").replace("\\end{tabular}\n}", "\\end{tabular}") == placed


def test_a_small_float_becomes_footnotesize_and_then_stops(tmp_path: Path) -> None:
    record = _record()
    small = _placed_float(_planned(record, "small"), tmp_path / "a")
    foot, change = repair.shrink_table_float(small, DISPLAY)
    assert (change["from"], change["to"]) == ("small", "footnotesize")
    assert foot == _placed_float(_planned(record, "footnotesize"), tmp_path / "b")
    assert FOOT_GROUP in foot and SMALL_GROUP not in foot
    again, last = repair.shrink_table_float(foot, DISPLAY)
    assert again == foot
    assert last["action"] == "none"
    assert "smallest planned size" in last["why"]


def test_only_the_named_table_float_changes(tmp_path: Path) -> None:
    first = _placed_float(_record(display_id="demo_tab1_sample"), tmp_path / "a")
    second = _placed_float(_record(), tmp_path / "b")
    figure = (
        "\\begin{figure}[t]\n\\centering\n\\includegraphics{demo_fig1.pdf}\n"
        "\\caption{\\textit{A Figure}}\n\\label{fig:demo_fig1}\n\\end{figure}\n"
    )
    tex = "Before.\n" + first + "Between.\n" + figure + second + "After.\n"
    shrunk, change = repair.shrink_table_float(tex, DISPLAY)
    assert change["action"] == "set_smaller"
    assert first in shrunk and figure in shrunk
    assert shrunk.count(SMALL_GROUP) == 1
    assert shrunk.index(SMALL_GROUP) > shrunk.index("\\label{tab:" + DISPLAY + "}")
    untouched, missing = repair.shrink_table_float(tex, "no_such_table")
    assert untouched == tex and missing["action"] == "none"


# --- the run folder --------------------------------------------------------------------

def test_a_float_latex_calls_too_large_is_set_smaller_and_its_record_follows(
    tmp_path: Path,
) -> None:
    record = _record()
    other = _placed_float(_record(display_id="demo_tab1_sample"), tmp_path)
    probe = _write_run(tmp_path, record, log_line=None, extra_floats=other)
    # LaTeX names the line where the float ends (its last \end{table}).
    end_line = probe.count("\n", 0, probe.rindex("\\end{table}")) + 1
    tex = _write_run(tmp_path, record, log_line=end_line, extra_floats=other)
    assert repair.overflowing_table_floats(str(tmp_path), tex) == {
        DISPLAY: pytest.approx(19.46611)
    }
    result = repair.replan_overflowing_tables(str(tmp_path))
    assert result["ran"] is True
    assert result["n_overflowing_table_floats"] == 1
    assert result["n_replanned"] == 1
    assert result["paper_tex_changed"] is True
    assert result["tables"] == [{
        "display_id": DISPLAY, "overflow_pt": 19.466, "action": "set_smaller",
        "from": "", "to": "small", "record_updated": True,
    }]
    after = (tmp_path / "paper.tex").read_text(encoding="utf-8")
    assert after.count(SMALL_GROUP) == 1
    assert other in after  # the table that fits is untouched
    assert after == DOC_HEAD + other + _placed_float(
        _planned(record, "small"), tmp_path / "expected"
    ) + DOC_TAIL
    # The record carries the layout the released float has, and says why.
    written = json.loads((tmp_path / "tables" / (DISPLAY + ".json")).read_text())
    layout = written["layout"]
    assert layout["font_size"] == "small"
    assert layout["font_pt"] == 10.0
    assert layout["line_stretch"] == "1.0"
    assert layout["height_replan"]["from"] == ""
    assert layout["height_replan"]["to"] == "small"
    assert layout["height_replan"]["measured_overflow_pt"] == 19.466
    assert layout["height_replan"]["planned"]["font_size"] == ""
    assert layout["height_replan"]["planned"]["estimated_float_height_pt"] == (
        record["layout"]["estimated_float_height_pt"]
    )
    assert layout["estimated_float_height_pt"] < record["layout"]["estimated_float_height_pt"]
    assert written["rows"] == record["rows"] and written["notes"] == record["notes"]
    # tables/<id>.tex is that record rendered again.
    rendered = (tmp_path / "tables" / (DISPLAY + ".tex")).read_text(encoding="utf-8")
    assert rendered == tables.render_table_tex(written)
    assert SMALL_GROUP in rendered


def test_a_run_without_the_warning_is_not_touched(tmp_path: Path) -> None:
    tex = _write_run(tmp_path, _record(), log_line=None)
    before_json = (tmp_path / "tables" / (DISPLAY + ".json")).read_bytes()
    result = repair.replan_overflowing_tables(str(tmp_path))
    assert result["n_overflowing_table_floats"] == 0
    assert result["n_replanned"] == 0
    assert result["paper_tex_changed"] is False
    assert result["tables"] == []
    assert (tmp_path / "paper.tex").read_text(encoding="utf-8") == tex
    assert (tmp_path / "tables" / (DISPLAY + ".json")).read_bytes() == before_json


def test_a_warning_about_a_figure_float_changes_no_table(tmp_path: Path) -> None:
    figure = (
        "\\begin{figure}[t]\n\\centering\n\\includegraphics{demo_fig1.pdf}\n"
        "\\caption{\\textit{A Figure}}\n\\label{fig:demo_fig1}\n\\end{figure}\n"
    )
    probe = _write_run(tmp_path, _record(), log_line=None, extra_floats=figure)
    tex = _write_run(
        tmp_path, _record(), log_line=_line_of(probe, "\\end{figure}"),
        extra_floats=figure,
    )
    result = repair.replan_overflowing_tables(str(tmp_path))
    assert result["n_overflowing_table_floats"] == 0
    assert result["paper_tex_changed"] is False
    assert (tmp_path / "paper.tex").read_text(encoding="utf-8") == tex


def test_a_table_already_at_the_smallest_plan_is_left_for_the_check(
    tmp_path: Path,
) -> None:
    record = _record(font_size="footnotesize")
    probe = _write_run(tmp_path, record, log_line=None)
    end_line = probe.count("\n", 0, probe.rindex("\\end{table}")) + 1
    tex = _write_run(tmp_path, record, log_line=end_line)
    result = repair.replan_overflowing_tables(str(tmp_path))
    assert result["n_overflowing_table_floats"] == 1
    assert result["n_replanned"] == 0
    assert result["paper_tex_changed"] is False
    assert result["tables"][0]["action"] == "none"
    assert "smallest planned size" in result["tables"][0]["why"]
    assert (tmp_path / "paper.tex").read_text(encoding="utf-8") == tex
    # paper.log is unchanged, so the release check still sees the float.
    assert any(
        item["kind"] == "float_too_large"
        for item in table_checks._parse_log_overfulls(str(tmp_path))
    )


# --- finalize's step and the hash chain ------------------------------------------------

def _chain(folder: Path) -> "finalize._TransformChain":
    sha = finalize._sha256_file(str(folder / "paper.tex"))
    return finalize._TransformChain(str(folder), sha)


def test_the_step_joins_the_chain_only_when_a_table_overflowed(tmp_path: Path) -> None:
    quiet = tmp_path / "quiet"
    quiet.mkdir()
    _write_run(quiet, _record(), log_line=None)
    chain = _chain(quiet)
    logged: list = []
    result = finalize._replan_tall_tables(str(quiet), chain, logged.append)
    assert result["n_replanned"] == 0 and result["paper_tex_changed"] is False
    assert chain.steps == [] and chain.broken is False  # the chain it had before
    assert logged == []

    tall = tmp_path / "tall"
    tall.mkdir()
    probe = _write_run(tall, _record(), log_line=None)
    end_line = probe.count("\n", 0, probe.rindex("\\end{table}")) + 1
    _write_run(tall, _record(), log_line=end_line)
    chain = _chain(tall)
    result = finalize._replan_tall_tables(str(tall), chain, logged.append)
    assert result["n_replanned"] == 1 and result["paper_tex_changed"] is True
    assert [step["step"] for step in chain.steps] == ["table_height_replan"]
    step = chain.steps[0]
    assert step["changed"] is True and step["reported_changes"] == 1
    assert step["detail"]["tables"][0]["to"] == "small"
    assert chain.broken is False
    assert len(logged) == 1 and DISPLAY + " -> small" in logged[0]


def test_the_step_claims_no_change_when_nothing_could_be_set_smaller(
    tmp_path: Path,
) -> None:
    record = _record(font_size="footnotesize")
    probe = _write_run(tmp_path, record, log_line=None)
    end_line = probe.count("\n", 0, probe.rindex("\\end{table}")) + 1
    _write_run(tmp_path, record, log_line=end_line)
    chain = _chain(tmp_path)
    logged: list = []
    result = finalize._replan_tall_tables(str(tmp_path), chain, logged.append)
    assert result["n_replanned"] == 0
    assert chain.steps[0]["reported_changes"] == 0
    assert chain.steps[0]["changed"] is False
    assert chain.broken is False
    assert "none could be set smaller" in logged[0]


# --- LaTeX itself --------------------------------------------------------------------

def _pdflatex(folder: Path) -> str:
    for _ in range(2):
        subprocess.run(
            ["pdflatex", "-interaction=nonstopmode", "paper.tex"],
            cwd=folder, capture_output=True, text=True, timeout=180,
        )
    return (folder / "paper.log").read_text(encoding="utf-8", errors="replace")


@pytest.mark.skipif(shutil.which("pdflatex") is None, reason="pdflatex not installed")
def test_latex_reports_the_float_too_large_and_then_not(tmp_path: Path) -> None:
    # Sixteen rows: in this small test document LaTeX sets the float about
    # 150pt past the page at 12pt and within it at the small size.
    record = _record(16)
    (tmp_path / "tables").mkdir()
    (tmp_path / "tables" / (DISPLAY + ".json")).write_text(
        json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (tmp_path / "paper.tex").write_text(
        DOC_HEAD + _placed_float(record, tmp_path) + DOC_TAIL, encoding="utf-8"
    )
    log = _pdflatex(tmp_path)
    # Placed at 12pt, LaTeX says the float does not fit the page.
    assert TOO_LARGE in log, log[-1500:]
    result = repair.replan_overflowing_tables(str(tmp_path))
    assert result["n_replanned"] == 1
    assert result["tables"][0]["to"] == "small"
    assert result["tables"][0]["overflow_pt"] > 0
    log = _pdflatex(tmp_path)
    assert TOO_LARGE not in log
    assert not any(
        item["kind"] == "float_too_large"
        for item in table_checks._parse_log_overfulls(str(tmp_path))
    )
    # A second pass finds nothing to do.
    again = repair.replan_overflowing_tables(str(tmp_path))
    assert again["n_overflowing_table_floats"] == 0
    assert again["paper_tex_changed"] is False


@pytest.mark.skipif(shutil.which("pdflatex") is None, reason="pdflatex not installed")
def test_the_recorded_round_2_ho_pred_paper_compiles_without_the_warning(
    tmp_path: Path,
) -> None:
    """The recorded run's own paper.tex and paper.log, in a scratch copy."""
    if not (HO_PRED_R2 / "paper.log").is_file():
        pytest.skip("the round-2 ho_pred recorded cell is absent")
    run = tmp_path / "run"
    shutil.copytree(
        HO_PRED_R2, run,
        ignore=shutil.ignore_patterns("*.csv", "prompts", "__pycache__", "chain_steps"),
    )
    recorded_log = (run / "paper.log").read_text(encoding="utf-8", errors="replace")
    assert "Float too large for page by 19.46611pt" in recorded_log
    tex = (run / "paper.tex").read_text(encoding="utf-8")
    assert repair.overflowing_table_floats(str(run), tex) == {
        "pred_tab2_model_performance": pytest.approx(19.46611)
    }
    result = repair.replan_overflowing_tables(str(run))
    assert result["n_replanned"] == 1
    assert result["tables"] == [{
        "display_id": "pred_tab2_model_performance", "overflow_pt": 19.466,
        "action": "set_smaller", "from": "", "to": "small", "record_updated": True,
    }]
    after = (run / "paper.tex").read_text(encoding="utf-8")
    assert after.count(SMALL_GROUP) == tex.count(SMALL_GROUP) + 1
    layout = json.loads(
        (run / "tables" / "pred_tab2_model_performance.json").read_text()
    )["layout"]
    assert layout["font_size"] == "small"
    assert layout["height_replan"]["planned"]["estimated_float_height_pt"] == 566.0
    subprocess.run(
        ["pdflatex", "-interaction=nonstopmode", "paper.tex"],
        cwd=run, capture_output=True, text=True, timeout=300,
    )
    new_log = (run / "paper.log").read_text(encoding="utf-8", errors="replace")
    assert new_log != recorded_log
    assert TOO_LARGE not in new_log


# --- the fresh-context review of 2026-11-10, finding 7 -------------------------------
#
# The step took every "Float too large" line, while the release check drops an
# overflow of 1.0pt or less. A float 0.4pt over, which the check passes at its
# planned size, was reset to \\small single-spaced.

def _set_overflow(folder: Path, points: str) -> None:
    log = folder / "paper.log"
    text = log.read_text(encoding="utf-8")
    assert "19.46611pt" in text
    log.write_text(text.replace("19.46611pt", points + "pt"), encoding="utf-8")


def test_the_check_still_drops_an_overflow_of_one_point_or_less() -> None:
    # The step follows this rule. If the check's limit moves, follow it there.
    source = (ROOT / "src" / "table_checks.py").read_text(encoding="utf-8")
    assert 'if record["width_pt"] > 1.0' in source


@pytest.mark.parametrize("points", ["0.4", "0.99999", "1.0"])
def test_a_float_the_check_passes_is_not_set_smaller(tmp_path: Path, points: str) -> None:
    record = _record()
    tex = _write_run(tmp_path, record, log_line=None)
    line = _line_of(tex, "\\end{table}")
    tex = _write_run(tmp_path, record, log_line=line)
    _set_overflow(tmp_path, points)
    before_json = (tmp_path / "tables" / (DISPLAY + ".json")).read_bytes()
    assert repair.overflowing_table_floats(str(tmp_path), tex) == {}
    result = repair.replan_overflowing_tables(str(tmp_path))
    assert result["n_overflowing_table_floats"] == 0
    assert result["n_replanned"] == 0
    assert result["paper_tex_changed"] is False
    assert (tmp_path / "paper.tex").read_text(encoding="utf-8") == tex
    assert (tmp_path / "tables" / (DISPLAY + ".json")).read_bytes() == before_json


@pytest.mark.parametrize("points", ["1.00001", "1.5", "19.46611"])
def test_a_float_the_check_reports_is_still_set_smaller(tmp_path: Path, points: str) -> None:
    record = _record()
    tex = _write_run(tmp_path, record, log_line=None)
    line = _line_of(tex, "\\end{table}")
    tex = _write_run(tmp_path, record, log_line=line)
    if points != "19.46611":
        _set_overflow(tmp_path, points)
    assert repair.overflowing_table_floats(str(tmp_path), tex) == {DISPLAY: float(points)}
    result = repair.replan_overflowing_tables(str(tmp_path))
    assert result["n_overflowing_table_floats"] == 1
    assert result["n_replanned"] == 1
    assert result["paper_tex_changed"] is True
