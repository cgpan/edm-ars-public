"""Phase 1g section 3 (3.1-3.6): table builder, table records and page checks.

The fixtures are the frozen 1f cell artifacts under output/p1f_* (read-only):
the 27 I6 overfull tables, rev2_INV_r1 Table 1/Table 2, the negative-missingness
item table, the I22 false-display-claim cells and the I27 respellings.

Every fact has (a) a unit test on its fixed 1f fixture and (b) a production-path
test that runs the producer through finalize._collect_page_checks on a
temporary run dir.  The clean-run test compiles the FIXED tables from their JSON
and requires the whole battery to return no findings on them.
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from src import finalize
from src import table_checks as checks
from src import tables

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "output"
B = chr(92)  # a LaTeX backslash, written safely in Python source

INV_R1 = "p1f_rev2_psy_hsls_matheff_invariance_r1"
DRP_R1 = "p1f_rev2_paired_prediction_dropout_r1"
DRP_R0 = "p1f_rev0_paired_prediction_dropout_r1"
CAU_R1 = "p1f_rev2_x1mtheff_x4college_r1"
ITR_R1 = "p1f_rev2_x1mtheff_itr_r1"
INV_R2 = "p1f_rev0_psy_hsls_matheff_invariance_r2"
INV_R3 = "p1f_rev0_psy_hsls_matheff_invariance_r3"
INTEREST_R1 = "p1f_rev2_ho_psy_interest_identity_invariance_r1"

RELEASED_CELLS = (
    "p1f_rev0_paired_prediction_dropout_r1",
    "p1f_rev0_paired_prediction_dropout_r3",
    "p1f_rev0_psy_els_mathse_calibration_r2",
    "p1f_rev0_psy_els_mathse_calibration_r3",
    "p1f_rev0_psy_hsls_matheff_invariance_r2",
    "p1f_rev0_psy_hsls_matheff_invariance_r3",
    "p1f_rev0_x1mtheff_x4college_r1",
    "p1f_rev2_ho_pred_college_application_r2",
    "p1f_rev2_paired_prediction_dropout_r1",
    "p1f_rev2_paired_prediction_dropout_r2",
    "p1f_rev2_paired_prediction_dropout_r3",
    "p1f_rev2_psy_els_mathse_calibration_r1",
    "p1f_rev2_psy_els_mathse_calibration_r3",
    "p1f_rev2_psy_hsls_matheff_invariance_r1",
    "p1f_rev2_psy_hsls_matheff_invariance_r2",
    "p1f_rev2_psy_hsls_matheff_invariance_r3",
    "p1f_rev2_x1mtheff_itr_r1",
    "p1f_rev2_x1mtheff_x4college_r1",
)

#: The 27 I6 overfull floats: (cell, display_id), one per released overfull.
I6_TABLES = (
    ("p1f_rev0_paired_prediction_dropout_r1", "pred_tab2_model_performance"),
    ("p1f_rev0_paired_prediction_dropout_r1", "pred_tab4_subgroup"),
    ("p1f_rev0_paired_prediction_dropout_r3", "pred_tab2_model_performance"),
    ("p1f_rev0_paired_prediction_dropout_r3", "pred_tab4_subgroup"),
    ("p1f_rev0_psy_els_mathse_calibration_r2", "psy_tab2_fit"),
    ("p1f_rev0_psy_els_mathse_calibration_r3", "psy_tab2_fit"),
    ("p1f_rev0_psy_hsls_matheff_invariance_r2", "psy_tab0_invariance"),
    ("p1f_rev0_psy_hsls_matheff_invariance_r2", "psy_tab2_fit"),
    ("p1f_rev0_psy_hsls_matheff_invariance_r3", "psy_tab0_invariance"),
    ("p1f_rev0_psy_hsls_matheff_invariance_r3", "psy_tab2_fit"),
    ("p1f_rev0_x1mtheff_x4college_r1", "cau_tab1_balance"),
    ("p1f_rev2_ho_pred_college_application_r2", "pred_tab4_subgroup"),
    ("p1f_rev2_paired_prediction_dropout_r1", "pred_tab2_model_performance"),
    ("p1f_rev2_paired_prediction_dropout_r1", "pred_tab4_subgroup"),
    ("p1f_rev2_paired_prediction_dropout_r2", "pred_tab2_model_performance"),
    ("p1f_rev2_paired_prediction_dropout_r2", "pred_tab4_subgroup"),
    ("p1f_rev2_paired_prediction_dropout_r3", "pred_tab4_subgroup"),
    ("p1f_rev2_psy_els_mathse_calibration_r1", "psy_tab2_fit"),
    ("p1f_rev2_psy_els_mathse_calibration_r3", "psy_tab2_fit"),
    ("p1f_rev2_psy_hsls_matheff_invariance_r1", "psy_tab0_invariance"),
    ("p1f_rev2_psy_hsls_matheff_invariance_r1", "psy_tab2_fit"),
    ("p1f_rev2_psy_hsls_matheff_invariance_r2", "psy_tab0_invariance"),
    ("p1f_rev2_psy_hsls_matheff_invariance_r2", "psy_tab2_fit"),
    ("p1f_rev2_psy_hsls_matheff_invariance_r3", "psy_tab0_invariance"),
    ("p1f_rev2_psy_hsls_matheff_invariance_r3", "psy_tab2_fit"),
    ("p1f_rev2_x1mtheff_itr_r1", "itr_tab3_subgroups"),
    ("p1f_rev2_x1mtheff_x4college_r1", "cau_tab1_balance"),
)


def _cell(name: str) -> Path:
    path = OUTPUT / name
    if not path.is_dir():
        pytest.skip("archived 1f cell not present: " + name)
    return path


def _read_results(name: str) -> tuple[dict, dict, dict]:
    cell = _cell(name)
    results = json.loads((cell / "results.json").read_text(encoding="utf-8"))
    data_report = json.loads((cell / "data_report.json").read_text(encoding="utf-8"))
    spec = json.loads((cell / "research_spec.json").read_text(encoding="utf-8"))
    return results, data_report, spec


def _built_records(name: str) -> dict[str, dict]:
    """Build every required table of one archived cell through the producer."""
    results, data_report, spec = _read_results(name)
    records: dict[str, dict] = {}
    for display_id in tables._required_table_ids(spec):
        built = tables.build_apa_table(
            display_id, spec, results, data_report=data_report
        )
        if built is None:
            continue
        caption = str(built.get("caption") or tables._table_title(spec, display_id))
        records[display_id] = tables._build_table_record(
            display_id, built, caption=caption
        )
    return records


# ---------------------------------------------------------------------------
# (a) Unit tests on the fixed 1f fixtures
# ---------------------------------------------------------------------------
class TestLayoutPlanner:
    def test_the_27_i6_tables_are_planned_to_fit_the_line_width(self) -> None:
        line = tables.TABLE_LINE_WIDTH_PT
        for name, display_id in I6_TABLES:
            records = _built_records(name)
            record = records.get(display_id)
            assert record is not None, (name, display_id)
            layout = record["layout"]
            assert layout["fits"] is True, (name, display_id, layout["mode"])
            assert layout["estimated_width_pt"] <= line * 0.99 + 0.01, (
                name,
                display_id,
                layout["estimated_width_pt"],
            )
            assert layout["mode"] in ("plain", "wrapped", "transpose", "panels")
            if layout["mode"] in ("wrapped", "panels"):
                assert "p{" in layout["column_spec"]
            if layout["mode"] in ("wrapped", "transpose", "panels"):
                # Wrapped/transposed/panelled tables keep their body at the
                # template's table size; they are never set smaller than \small.
                text = tables.render_table_tex(record)
                body = text.split(B + "end{tabular}")[0]
                assert B + "footnotesize" not in body
                assert B + "scriptsize" not in body
                assert B + "tiny" not in body

    def test_a_narrow_table_keeps_its_natural_columns(self) -> None:
        header = ["Item", "Mean", "SD"]
        rows = [
            [
                {"text": "Item one", "kind": "text"},
                {"text": "2.98", "kind": "estimate"},
                {"text": "0.76", "kind": "sd"},
            ]
        ]
        layout = tables._plan_table_layout(header, ["text", "estimate", "sd"], rows)
        assert layout["mode"] == "plain"
        assert layout["fits"] is True
        assert "p{" not in layout["column_spec"]

    def test_a_very_wide_table_is_split_or_transposed_not_overwide(self) -> None:
        header = ["Covariate"] + ["Column " + str(index) for index in range(1, 22)]
        kinds = ["text"] + ["estimate"] * 21
        rows = [
            [
                {"text": "Some covariate label number " + str(row), "kind": "text"}
            ]
            + [{"text": "{}.{}".format(row, column), "kind": "estimate"} for column in range(1, 22)]
            for row in range(1, 6)
        ]
        layout = tables._plan_table_layout(header, kinds, rows)
        assert layout["fits"] is True, layout
        assert layout["mode"] in ("transpose", "panels")
        assert layout["estimated_width_pt"] <= tables.TABLE_LINE_WIDTH_PT * 0.99 + 0.01


class TestProducerFixes:
    def test_negative_zero_never_prints(self) -> None:
        assert tables._fmt(-1.9e-5, bounded=True) == ".000"
        assert tables._fmt(-1e-9) == "0.000"
        assert tables._fmt(-0.0004) == "0.000"

    def test_item_missingness_is_not_negative_and_distribution_is_percent(self) -> None:
        records = _built_records(INV_R1)
        record = records["psy_tab1_items"]
        header = record["header"]
        assert header == [
            "Item",
            "Response distribution (" + B + "%)",
            "Mean",
            "SD",
            "Missing (" + B + "%)",
        ]
        missing_column = header.index("Missing (" + B + "%)")
        for row in record["rows"]:
            text = row[missing_column]["text"]
            value = float(text)
            assert 0.0 <= value <= 100.0, text
        # The released table printed -.031 .. -.021; the fixed producer uses
        # the recorded item missingness (S1MTESTS = 0.40 percent).
        assert record["rows"][0][missing_column]["text"] == "0.40"
        distribution = record["rows"][0][1]["text"]
        total = sum(float(part) for part in distribution.split(","))
        assert 99.0 <= total <= 101.0, distribution

    def test_item_rows_print_the_registry_short_wording_not_item_numbers(self) -> None:
        records = _built_records(INV_R1)
        labels = [row[0]["text"] for row in records["psy_tab1_items"]["rows"]]
        assert labels[0] == "confidence in doing an excellent job on tests"
        assert not any(re.fullmatch(r"Item \d+", label) for label in labels)

    def test_per_factor_item_table_builds_for_the_two_factor_run(self) -> None:
        records = _built_records(INTEREST_R1)
        record = records["psy_tab1_items"]
        assert "Factor" in record["header"]
        assert record["n_rows"] == 5
        factor_column = record["header"].index("Factor")
        factors = {row[factor_column]["text"] for row in record["rows"]}
        assert "Math identity" in factors
        assert "Math interest" in factors
        labels = [row[0]["text"] for row in record["rows"]]
        assert "I see myself as a math person" in labels
        assert not any(re.fullmatch(r"Item \d+", label) for label in labels)

    def test_an_empty_column_is_dropped_and_the_note_says_why(self) -> None:
        records = _built_records(INV_R1)
        record = records["psy_tab2_fit"]
        assert "RMSEA 95" + B + "% CI" not in record["header"]
        assert any("omitted" in note for note in record["notes"])
        assert record["dropped_columns"]

    def test_prediction_table_one_gives_the_outcome_rate_in_each_split(self) -> None:
        records = _built_records(DRP_R1)
        record = records["pred_tab1_sample"]
        rows = {row[0]["text"]: row for row in record["rows"]}
        for split in ("Analytic sample", "Training split", "Test split"):
            assert split in rows, rows.keys()
            rate = rows[split][2]
            assert rate.get("empty_reason") is None, (split, rate)
            value = float(rate["text"])
            assert 0.0 <= value <= 1.0
        assert abs(float(rows["Training split"][2]["text"]) - 0.044) < 0.002
        assert abs(float(rows["Test split"][2]["text"]) - 0.0438) < 0.002

    def test_every_empty_cell_has_a_reason_and_the_note_gives_it(self) -> None:
        records = _built_records(DRP_R1)
        for display_id, record in records.items():
            reasons = {
                cell["empty_reason"]
                for row in record["rows"]
                for cell in row
                if cell.get("empty_reason")
            }
            for reason in reasons:
                assert reason in tables.EMPTY_REASON_NOTES, (display_id, reason)
                assert tables.EMPTY_REASON_NOTES[reason] in record["note"], (
                    display_id,
                    reason,
                )

    def test_display_label_strips_an_embedded_variable_code(self) -> None:
        labels = {"X1SES": "Socio-economic status"}
        assert (
            tables.display_variable_label(
                "X1SESQ5", "X1 Quintile coding of X1SES composite", labels
            )
            == "Socio-economic status (quintile coding)"
        )

    def test_the_i39_detector_matches_quintile_coding_of_x1ses(self) -> None:
        for text, expected in (
            ("Quintile coding of X1SES", "X1SES"),
            ("P3_cfa_numeric_sensitivity", "P3_cfa_numeric_sensitivity"),
            ("X1 Socio-economic status composite", "X1 "),
        ):
            matches = checks._identifier_matches(text, set())
            assert matches, text
            assert expected in {token for _kind, token in matches}, (text, matches)
        # A display id written with spaces is caught by the known-id match
        # (and by the generic pattern on display surfaces).
        assert "cau_fig2_love" in {
            token for _kind, token in checks._identifier_matches("cau fig2 love", {"cau_fig2_love"})
        }
        assert checks._DISPLAY_ID_SPACES_RE.search("cau fig2 love")

    def test_the_tex_is_rendered_from_the_json_record_alone(self, tmp_path: Path) -> None:
        results, data_report, spec = _read_results(INV_R1)
        record_out = tables.write_apa_tables(spec, results, str(tmp_path), data_report=data_report)
        records = {
            display_id: json.loads(
                (tmp_path / "tables" / (display_id + ".json")).read_text(encoding="utf-8")
            )
            for display_id in record_out["report"]
            if record_out["report"][display_id].get("written")
        }
        for display_id, record in records.items():
            tex = (tmp_path / "tables" / (display_id + ".tex")).read_text(encoding="utf-8")
            assert tex == tables.render_table_tex(record), display_id
            for row in record["rows"]:
                for cell in row:
                    text = str(cell.get("text") or "")
                    if text not in ("", "--"):
                        assert checks._normalise(text) in checks._normalise(tex) or text in tex


class TestLayoutIntegration:
    def test_assembler_can_take_the_whole_rendered_body(self, tmp_path: Path) -> None:
        """The assembler's _table_body keeps a wrapped/transposed body whole."""
        from src.assembler import _table_body

        results, data_report, spec = _read_results(INV_R1)
        tables.write_apa_tables(spec, results, str(tmp_path), data_report=data_report)
        for name in ("psy_tab2_fit", "psy_tab0_invariance"):
            entry = {"file": "tables/" + name + ".tex"}
            body = _table_body(entry, str(tmp_path))
            assert B + "begin{tabular}" in body
            assert B + "end{tabular}" in body
            assert B + "caption" not in body
            assert B + "begin{table}" not in body


# ---------------------------------------------------------------------------
# (b) Production-path tests through finalize._collect_page_checks
# ---------------------------------------------------------------------------
def _copy_cell(name: str, tmp_path: Path) -> Path:
    source = _cell(name)
    destination = tmp_path / name
    destination.mkdir(parents=True, exist_ok=True)
    for filename in (
        "paper.tex",
        "paper.pdf",
        "paper.log",
        "research_spec.json",
        "results.json",
        "data_report.json",
    ):
        shutil.copy2(source / filename, destination / filename)
    shutil.copytree(source / "tables", destination / "tables", dirs_exist_ok=True)
    return destination


def _run_battery(run_dir: Path) -> tuple[list[dict], list[str], list[str]]:
    tex = (run_dir / "paper.tex").read_text(encoding="utf-8", errors="replace")
    results = json.loads((run_dir / "results.json").read_text(encoding="utf-8"))
    config = {"verification": {"finalize": {"page_checks": ["table_checks"]}}}
    return finalize._collect_page_checks(str(run_dir), config, tex, results)


def _codes(findings: list[dict]) -> list[str]:
    return [str(finding.get("code")) for finding in findings]


class TestOverflowFact:
    def test_the_27_i6_overfulls_fall_inside_their_tex_floats(
        self, tmp_path: Path
    ) -> None:
        """paper.log overfull + the float span: the 27 I6 LEGACY overfulls.

        Batch-terminal: the parser now also records LaTeX's "Float too large
        for page" class (kind=float_too_large, wording "too large for the
        page by Xpt").  The 27-overfull invariant is kept for the legacy
        Overfull rows, and the new class is asserted on its recorded fixture
        plus a synthetic release-path wording control.
        """
        legacy_total = 0
        float_records = 0
        for name in RELEASED_CELLS:
            cell = _cell(name)
            tex = (cell / "paper.tex").read_text(encoding="utf-8", errors="replace")
            records = checks._parse_log_overfulls(str(cell))
            spans = checks._float_spans(tex)
            for record in records:
                if record["width_pt"] <= 1.0:
                    continue
                matched_span = next(
                    (
                        span
                        for span in spans
                        if record["start"]
                        and not (
                            span["end"] < record["start"]
                            or span["start"] > record["end"]
                        )
                    ),
                    None,
                )
                if record.get("kind") == "float_too_large":
                    float_records += 1
                    assert matched_span is not None, record
                    assert record["start"] == record["end"], record
                    assert "Float too large for page by" in record["line"], record
                    continue
                legacy_total += 1
                assert record.get("kind") == "overfull", record
                assert "Overfull" in record["line"], record
                assert matched_span is not None, record
        assert legacy_total == 27, legacy_total
        assert float_records == 1, float_records

        # Release-path wording per class: the recorded legacy row says
        # "overflows the line by"; the float-too-large class says "too large
        # for the page by".  The recorded x4college r1 float also carries a
        # larger legacy overfull in the same float, so the wording control uses
        # a copied cell whose log has only the float-too-large warning.
        recorded = _cell("p1f_rev2_x1mtheff_x4college_r1")
        recorded_tex = (recorded / "paper.tex").read_text(
            encoding="utf-8", errors="replace"
        )
        recorded_pdf = checks._open_pdf(str(recorded))
        try:
            findings = checks._collect_table_overflow(
                str(recorded), recorded_tex, [], recorded_pdf
            )
        finally:
            recorded_pdf.close()
        assert any(
            "overflows the line by" in str(finding.get("message"))
            for finding in findings
        ), findings

        copied = _copy_cell("p1f_rev2_x1mtheff_x4college_r1", tmp_path)
        copied_tex = (copied / "paper.tex").read_text(
            encoding="utf-8", errors="replace"
        )
        table_span = next(
            span
            for span in checks._float_spans(copied_tex)
            if span["kind"] == "table"
        )
        warning_line = table_span["start"] + 1
        (copied / "paper.log").write_text(
            "LaTeX Warning: Float too large for page by 12.5pt on input "
            "line " + str(warning_line) + ".\n",
            encoding="utf-8",
        )
        copied_pdf = checks._open_pdf(str(copied))
        try:
            float_findings = checks._collect_table_overflow(
                str(copied), copied_tex, [], copied_pdf
            )
        finally:
            copied_pdf.close()
        float_messages = [
            str(finding.get("message"))
            for finding in float_findings
            if "too large for the page by" in str(finding.get("message"))
        ]
        assert len(float_messages) == 1, float_findings
        assert "12.5pt" in float_messages[0]
        assert "input line " + str(warning_line) in float_messages[0]

    def test_table_overflow_is_a_production_finding_on_the_fixture(
        self, tmp_path: Path
    ) -> None:
        run_dir = _copy_cell(INV_R1, tmp_path)
        findings, unavailable, errors = _run_battery(run_dir)
        assert not errors and not unavailable, (errors, unavailable)
        overflow = [f for f in findings if f["code"] == "table_overflow"]
        assert len(overflow) == 2, overflow
        assert any("Model Fit Statistics" in item["message"] for item in overflow)
        assert any(
            "Measurement Invariance Tests by Grouping Variable" in item["message"]
            for item in overflow
        )
        assert all(finding["severity"] in ("error", "major") for finding in overflow)

    def test_table_overflow_findings_set_the_fail_closed_flag(self) -> None:
        flags = finalize._flag_findings(
            [{"code": "table_overflow", "severity": "error"}], {}
        )
        assert flags["table_overflow"] is True
        for code in (
            "table_text_mismatch",
            "impossible_value",
            "identifier_in_display",
            "display_claim_false",
        ):
            assert finalize._flag_findings([{"code": code, "severity": "error"}], {})[code] is True


class TestTextMismatchFact:
    """Phase 1h J25: compare the page with the record the released .tex was
    built from.  A 1f archive has no JSON rows, so the record IS the released
    .tex; the 1g rebuild's "missing" values were false positives (at least 10
    of its 67 "true" labels).  The fact keeps its teeth: changing the released
    record makes the page disagree, and that still fires."""

    def test_inv_r1_table_one_and_table_two_mismatch(self, tmp_path: Path) -> None:
        run_dir = _copy_cell(INV_R1, tmp_path)
        findings, unavailable, errors = _run_battery(run_dir)
        assert not errors and not unavailable
        mismatched = {
            finding["where"] for finding in findings if finding["code"] == "table_text_mismatch"
        }
        # J25 false positive gone: the rebuilt item table's registry wording was
        # compared with the 1f page's "Item 1..N" cells and reported missing.
        assert not any("psy_tab1_items" in where for where in mismatched), mismatched
        # Genuine hits remain: the 1f INV Table 3 was overfull and its last
        # column values were clipped off the page, and it printed a column of
        # dashes.  Both are real page defects, reported from the released record.
        table_two = [
            finding
            for finding in findings
            if finding["code"] == "table_text_mismatch"
            and "psy_tab2_fit" in finding["where"]
        ]
        assert table_two, mismatched
        assert any(
            ".016" in finding["message"] or "RMSEA 95" in finding["message"]
            for finding in table_two
        ), table_two
        # The released record is the .tex artifact itself (no JSON rows in 1f),
        # and the page reproduces it; change a released value and the fact fires.
        artifact = run_dir / "tables" / "psy_tab2_fit.tex"
        text = artifact.read_text(encoding="utf-8")
        assert "245.04" in text
        artifact.write_text(text.replace("245.04", "245.99", 1), encoding="utf-8")
        changed, _unavailable, _errors = _run_battery(run_dir)
        assert any(
            finding["code"] == "table_text_mismatch"
            and "psy_tab2_fit" in finding["where"]
            for finding in changed
        ), [finding["where"] for finding in changed]

    def test_drp_r1_table_one_split_rates_are_not_on_the_page(self, tmp_path: Path) -> None:
        run_dir = _copy_cell(DRP_R1, tmp_path)
        findings, unavailable, errors = _run_battery(run_dir)
        assert not errors and not unavailable
        table_one = [
            finding
            for finding in findings
            if finding["code"] == "table_text_mismatch" and "pred_tab1_sample" in finding["where"]
        ]
        assert table_one == [], table_one
        # The comparison is with the released .tex record: mutating it fires,
        # while a rebuild from results.json (which has different split rates)
        # no longer invents a mismatch.
        artifact = run_dir / "tables" / "pred_tab1_sample.tex"
        text = artifact.read_text(encoding="utf-8")
        assert ".044" in text
        artifact.write_text(text.replace(".044", ".999", 1), encoding="utf-8")
        changed, _unavailable, _errors = _run_battery(run_dir)
        assert any(
            finding["code"] == "table_text_mismatch"
            and "pred_tab1_sample" in finding["where"]
            for finding in changed
        ), [finding["where"] for finding in changed]


class TestImpossibleValueFact:
    def test_negative_missingness_is_a_production_finding(self, tmp_path: Path) -> None:
        run_dir = _copy_cell(INV_R1, tmp_path)
        findings, unavailable, errors = _run_battery(run_dir)
        assert not errors and not unavailable
        impossible = [f for f in findings if f["code"] == "impossible_value"]
        missingness = [f for f in impossible if "Missing" in f["message"]]
        assert missingness, impossible
        assert "-.031" in missingness[0]["message"] or "-.031" in missingness[0]["snippet"]
        assert any("negative zero" in f["snippet"] for f in impossible)


class TestIdentifierFact:
    def test_quintile_coding_and_the_result_key_are_findings(
        self, tmp_path: Path
    ) -> None:
        run_dir = _copy_cell(INV_R1, tmp_path)
        findings, unavailable, errors = _run_battery(run_dir)
        assert not errors and not unavailable
        identifiers = [f for f in findings if f["code"] == "identifier_in_display"]
        tokens = " ".join(
            finding["message"] + " " + finding["snippet"] for finding in identifiers
        )
        assert "Quintile coding of X1SES" in tokens or "X1SES" in tokens
        assert "P3_cfa_numeric_sensitivity" in tokens
        assert any(
            "NotItem" not in finding["snippet"] for finding in identifiers
        )

    def test_the_i27_respellings_are_findings_in_the_cau_cell(
        self, tmp_path: Path
    ) -> None:
        run_dir = _copy_cell(CAU_R1, tmp_path)
        findings, unavailable, errors = _run_battery(run_dir)
        assert not errors and not unavailable
        identifiers = [f for f in findings if f["code"] == "identifier_in_display"]
        text = " ".join(finding["message"] for finding in identifiers)
        assert "cau fig2 love" in text or "cau_fig2_love" in text, text
        assert "X1" in text, text


class TestDisplayClaimFact:
    @pytest.mark.parametrize(
        "cell, expected",
        (
            (CAU_R1, "cau_fig2_love"),
            (INV_R2, "psy_fig1_loadings"),
            (INV_R3, "psy_fig2_dif"),
            # Phase 1i: the independent auditor labelled the DRP r0 limitation
            # sentence TRUE (page 7 prints a feature-attribution figure while
            # the sentence says the attribution plot was not generated).  The
            # Phase 1h suppression rule that hid this hit is reverted.
            (DRP_R0, "pred_fig3_attribution"),
        ),
    )
    def test_the_four_true_i22_fixtures_are_findings(
        self, cell: str, expected: str, tmp_path: Path
    ) -> None:
        run_dir = _copy_cell(cell, tmp_path)
        findings, unavailable, errors = _run_battery(run_dir)
        assert not errors and not unavailable
        claims = [f for f in findings if f["code"] == "display_claim_false"]
        assert any(expected in finding["message"] for finding in claims), (
            expected,
            claims,
        )

    def test_the_drp_r0_limitation_sentence_is_a_true_positive(
        self, tmp_path: Path
    ) -> None:
        """Phase 1i 5.1: the independent auditor labels this hit TRUE.

        paper.pdf p.27 says the attribution plot "was not generated in this run
        and are not reported" while p.7 prints Figure 1 Feature Attribution, and
        the same sentence refers to "the attribution figures above".  The Phase
        1h suppression rule (a later affirming clause cancels the claim) hid a
        true positive; it is reverted, so the hit must fire.
        """
        run_dir = _copy_cell(DRP_R0, tmp_path)
        findings, unavailable, errors = _run_battery(run_dir)
        assert not errors and not unavailable
        claims = [f for f in findings if f["code"] == "display_claim_false"]
        assert any(
            "pred_fig3_attribution" in finding["message"] for finding in claims
        ), claims


class TestCleanRun:
    def test_the_fixed_tables_pass_the_whole_battery(self, tmp_path: Path) -> None:
        """Compile the FIXED tables from JSON and require zero findings."""
        if not shutil.which("pdflatex"):
            pytest.skip("pdflatex is not installed")
        run_dir = tmp_path / "clean_run"
        tables_dir = run_dir / "tables"
        tables_dir.mkdir(parents=True)
        results_inv, data_report_inv, spec_inv = _read_results(INV_R1)
        results_drp, data_report_drp, _spec_drp = _read_results(DRP_R1)
        tables.write_apa_tables(spec_inv, results_inv, str(run_dir), data_report=data_report_inv)
        tables.write_apa_tables(spec_inv, results_drp, str(run_dir), data_report=data_report_drp)
        # The DRP tables are the prediction spec's; reuse the DRP spec for them.
        _results2, _data2, spec_drp = _read_results(DRP_R1)
        tables.write_apa_tables(spec_drp, results_drp, str(run_dir), data_report=data_report_drp)
        floats: list[str] = []
        for path in sorted(tables_dir.glob("*.tex")):
            floats.append(path.read_text(encoding="utf-8"))
        document = [
            B + "documentclass[man,floatsintext,longtable]{apa7}",
            B + "begin{document}",
            "This is body prose without any internal identifier in it.",
            *floats,
            B + "end{document}",
        ]
        (run_dir / "paper.tex").write_text("\n".join(document), encoding="utf-8")
        (run_dir / "research_spec.json").write_text(json.dumps(spec_inv), encoding="utf-8")
        (run_dir / "results.json").write_text(json.dumps(results_inv), encoding="utf-8")
        (run_dir / "data_report.json").write_text(
            json.dumps(data_report_inv), encoding="utf-8"
        )
        compile_result = subprocess.run(
            ["pdflatex", "-interaction=nonstopmode", "paper.tex"],
            cwd=run_dir,
            capture_output=True,
            text=True,
            timeout=180,
        )
        assert compile_result.returncode in (0, 1), compile_result.stdout[-2000:]
        log = (run_dir / "paper.log").read_text(encoding="utf-8", errors="replace")
        assert not re.search("Overfull " + re.escape(B + "hbox") + r" \(([2-9]|[1-9][0-9]+)\.", log), log[-3000:]
        findings, unavailable, errors = _run_battery(run_dir)
        assert not errors and not unavailable, (errors, unavailable)
        assert findings == [], [(f["code"], f["message"]) for f in findings]


# ---------------------------------------------------------------------------
# The 27 I6 tables rebuilt from JSON and compiled: they fit the page
# ---------------------------------------------------------------------------
def test_the_27_rebuilt_i6_tables_fit_when_compiled(tmp_path: Path) -> None:
    if not shutil.which("pdflatex"):
        pytest.skip("pdflatex is not installed")
    rebuild_dir = tmp_path / "rebuilt"
    rebuilt: dict[tuple[str, str], dict] = {}
    for name, display_id in I6_TABLES:
        results, data_report, spec = _read_results(name)
        report = tables.write_apa_tables(
            spec, results, str(rebuild_dir), data_report=data_report
        )
        entry = report["report"].get(display_id) or {}
        assert entry.get("written"), (name, display_id, entry.get("reason"))
        record = json.loads(
            (rebuild_dir / "tables" / (display_id + ".json")).read_text(encoding="utf-8")
        )
        assert record["layout"]["fits"] is True
        rebuilt[(name, display_id)] = record
    assert len(rebuilt) == 27
    parts = [B + "documentclass[man,floatsintext,longtable]{apa7}", B + "begin{document}"]
    for index, ((name, display_id), record) in enumerate(sorted(rebuilt.items())):
        tex = (rebuild_dir / "tables" / (display_id + ".tex")).read_text(encoding="utf-8")
        match = re.search(
            re.escape(B + "begin{tabular}") + r".*?" + re.escape(B + "end{tabular}"),
            tex,
            re.DOTALL,
        )
        assert match, (name, display_id)
        parts.append(B + "typeout{TBLSTART-" + str(index) + "}")
        parts.append(B + "noindent" + B + "begin{minipage}{" + B + "linewidth}")
        parts.append(match.group(0))
        parts.append(B + "end{minipage}" + B + "par" + B + "medskip")
    parts.append(B + "end{document}")
    source = tmp_path / "all27.tex"
    source.write_text("\n".join(parts), encoding="utf-8")
    compile_result = subprocess.run(
        ["pdflatex", "-interaction=nonstopmode", source.name],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert compile_result.returncode in (0, 1), compile_result.stdout[-2000:]
    log = (tmp_path / "all27.log").read_text(encoding="utf-8", errors="replace")
    overfulls = [
        float(width)
        for width in re.findall(
            "Overfull " + re.escape(B + "hbox") + r" \(([0-9.]+)pt too wide\)", log
        )
        if float(width) > 1.0
    ]
    assert overfulls == [], overfulls
