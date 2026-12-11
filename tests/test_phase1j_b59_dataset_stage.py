"""Batch 59 (J9): dataset stage parts 4 and 6, with a scripted model (US$0).

Proves:
- src/dataset_docs.py reads multi-page PDFs via pdftotext (exact 1-based page
  index, trailing form feed popped), .xlsx codebooks via stdlib zipfile +
  xml.etree.ElementTree (zero openpyxl install; rich-text runs, leading-slash
  targets, multi-letter AA columns, sparse refs, non-spoofing row numbers), and
  text/Markdown docs; verifies verbatim passages under stated normalization
  (NFKC, dashes/minus, soft hyphen, line-wrap de-hyphenation, whitespace fold,
  casefold), Decimal numeric equivalence, guarded English integer words,
  MIN/MAX passage bounds, and guarded formula fallback (NEVER exempting
  variable names or numeric counts).
- src/dataset_stage.py strips every host_only marker and sends zero row values
  to the model; verifies every design claim against cited passages and file
  dictionaries (including TIMSS jackknife pairs and CSV branching); enforces
  circular-count protection (doc passage first, then host count); maps
  questions to supported study kinds; checks ALL spec role variables and
  derived sources against reader + Call 1 plausible-value sets and Tier-3
  variables; measures host levels.student and pct_missing with SPSS
  user_missing=True; stages and validates candidate registry.yaml and
  research_spec.json via registry_resolver + load_locked_research_spec +
  feasibility.screen before committing; enforces strict resume (0 model calls
  on match, loud stop on tamper/input mismatch); writes plain run_outcome.md +
  run_status.json on valid-folder refusals and ZERO files on forbidden folders;
  and opens nothing under data_registry/datasets/ or skills/.
- src/ideation/probe_cache.py reads .sav/.zsav headers via spss_files.sav_header
  without binary junk and returns None early in build_tier1_cache/tier1_frame.
- src/ideation/feasibility.py resolves active generated registries, honors
  spec derived_variables in _constructed_names, and screens generated dataset
  task compatibility directly from the registry while keeping hand-written
  datasets unchanged.
"""
from __future__ import annotations

import builtins
import io
import json
import os
import zipfile
from pathlib import Path
from typing import Any

import pandas as pd
import pyreadstat
import pytest
import yaml

from src import dataset_docs
from src import dataset_reader
from src import dataset_stage
from src import design_conformance
from src import main as main_mod
from src import onboarding
from src import registry_resolver as rr
from src import run_outcome
from src import spss_extraction
from src.dataset_adapter import create_dataset_adapter
from src.ideation import feasibility
from src.ideation import probe_cache


# ---------------------------------------------------------------------------
# Minimal valid synthetic PDF and XLSX builders (stdlib only, zero installs)
# ---------------------------------------------------------------------------


def _escape_pdf_text(text: str) -> str:
    return text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def _write_minimal_pdf(path: Path, page_lines: list[list[str]]) -> Path:
    """Write a minimal valid multi-page PDF readable by pdftotext."""
    objects: list[bytes] = []

    def add_obj(body: bytes) -> int:
        objects.append(body)
        return len(objects)

    font_id = add_obj(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    pages_id_placeholder = add_obj(b"")  # filled after page ids are known
    page_ids: list[int] = []

    for lines in page_lines:
        stream_parts = [b"BT /F1 11 Tf 40 740 Td 16 TL"]
        for line in lines:
            stream_parts.append(f"({_escape_pdf_text(line)}) Tj T*".encode("latin-1", "replace"))
        stream_parts.append(b"ET")
        stream_bytes = b"\n".join(stream_parts)
        content_id = add_obj(
            f"<< /Length {len(stream_bytes)} >>\nstream\n".encode("ascii")
            + stream_bytes
            + b"\nendstream"
        )
        pid = add_obj(
            f"<< /Type /Page /Parent {pages_id_placeholder} 0 R "
            f"/MediaBox [0 0 612 792] /Resources << /Font << /F1 {font_id} 0 R >> >> "
            f"/Contents {content_id} 0 R >>".encode("ascii")
        )
        page_ids.append(pid)

    kids = " ".join(f"{pid} 0 R" for pid in page_ids)
    objects[pages_id_placeholder - 1] = (
        f"<< /Type /Pages /Kids [{kids}] /Count {len(page_ids)} >>".encode("ascii")
    )
    catalog_id = add_obj(f"<< /Type /Catalog /Pages {pages_id_placeholder} 0 R >>".encode("ascii"))

    buf = bytearray(b"%PDF-1.4\n")
    offsets: list[int] = [0]
    for idx, obj in enumerate(objects, start=1):
        offsets.append(len(buf))
        buf.extend(f"{idx} 0 obj\n".encode("ascii"))
        buf.extend(obj)
        buf.extend(b"\nendobj\n")
    xref_pos = len(buf)
    buf.extend(f"xref\n0 {len(objects) + 1}\n".encode("ascii"))
    buf.extend(b"0000000000 65535 f \n")
    for off in offsets[1:]:
        buf.extend(f"{off:010d} 00000 n \n".encode("ascii"))
    buf.extend(
        f"trailer\n<< /Size {len(objects) + 1} /Root {catalog_id} 0 R >>\n"
        f"startxref\n{xref_pos}\n%%EOF\n".encode("ascii")
    )
    path.write_bytes(bytes(buf))
    return path


def _write_minimal_xlsx(
    path: Path,
    sheets: dict[str, list[tuple[int, dict[str, tuple[str, str]]]]],
    *,
    leading_slash_target: bool = False,
) -> Path:
    """Write a minimal valid OOXML .xlsx with rich-text shared strings, inlineStr, and sparse cells."""
    shared_strings: list[str] = []
    ss_index: dict[str, int] = {}

    def get_ss(text: str) -> int:
        if text not in ss_index:
            ss_index[text] = len(shared_strings)
            shared_strings.append(text)
        return ss_index[text]

    wb_sheets_xml: list[str] = []
    rels_xml: list[str] = []
    sheet_xmls: dict[str, str] = {}

    for s_idx, (sname, rows) in enumerate(sheets.items(), start=1):
        rid = f"rId{s_idx}"
        target = f"/xl/worksheets/sheet{s_idx}.xml" if leading_slash_target else f"worksheets/sheet{s_idx}.xml"
        wb_sheets_xml.append(
            f'<sheet name="{sname}" sheetId="{s_idx}" r:id="{rid}"/>'
        )
        rels_xml.append(
            f'<Relationship Id="{rid}" '
            f'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" '
            f'Target="{target}"/>'
        )
        row_chunks: list[str] = []
        for row_num, cells in rows:
            c_chunks: list[str] = []
            for col_ref, (ctype, val) in cells.items():
                ref_attr = f' r="{col_ref}{row_num}"' if col_ref else ""
                if ctype == "s":
                    idx = get_ss(val)
                    c_chunks.append(f'<c{ref_attr} t="s"><v>{idx}</v></c>')
                elif ctype == "inlineStr":
                    c_chunks.append(f'<c{ref_attr} t="inlineStr"><is><t>{val}</t></is></c>')
                elif ctype == "str":
                    c_chunks.append(f'<c{ref_attr} t="str"><v>{val}</v></c>')
                else:
                    c_chunks.append(f"<c{ref_attr}><v>{val}</v></c>")
            row_chunks.append(f'<row r="{row_num}">{"".join(c_chunks)}</row>')
        sheet_xmls[f"xl/worksheets/sheet{s_idx}.xml"] = (
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
            f'<sheetData>{"".join(row_chunks)}</sheetData></worksheet>'
        )

    # Encode first shared string as multi-run rich text (<si><r><t>...</t></r></si>)
    si_chunks: list[str] = []
    for idx, text in enumerate(shared_strings):
        if idx == 0 and len(text) >= 4:
            mid = len(text) // 2
            si_chunks.append(f"<si><r><t>{text[:mid]}</t></r><r><t>{text[mid:]}</t></r></si>")
        else:
            si_chunks.append(f"<si><t>{text}</t></si>")

    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(
            "xl/workbook.xml",
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
            'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
            f'<sheets>{"".join(wb_sheets_xml)}</sheets></workbook>',
        )
        zf.writestr(
            "xl/_rels/workbook.xml.rels",
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            f'{"".join(rels_xml)}</Relationships>',
        )
        zf.writestr(
            "xl/sharedStrings.xml",
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<sst xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
            f'{"".join(si_chunks)}</sst>',
        )
        for zpath, content in sheet_xmls.items():
            zf.writestr(zpath, content)
    return path


def _build_pisa_like_fixture(tmp_path: Path) -> dict[str, Any]:
    """Create a synthetic PISA-like .sav, PDF manual, and .xlsx codebook inside raw_data_dir."""
    raw_dir = tmp_path / "raw_data"
    ds_dir = raw_dir / "PISA_DEMO"
    ds_dir.mkdir(parents=True)

    # 30 USA rows + 10 CAN rows = 40 total rows
    n_usa, n_can = 30, 10
    n_tot = n_usa + n_can
    cnt = ["USA"] * n_usa + ["CAN"] * n_can
    df = pd.DataFrame(
        {
            "CNT": cnt,
            "CNTSTUID": list(range(10001, 10001 + n_tot)),
            "CNTSCHID": [200 + (i % 5) for i in range(n_tot)],
            "W_FSTUWT": [1.5 + (i % 4) * 0.25 for i in range(n_tot)],
            "W_FSTURWT1": [1.4 + (i % 3) * 0.1 for i in range(n_tot)],
            "W_FSTURWT2": [1.6 + (i % 3) * 0.1 for i in range(n_tot)],
            "W_FSTURWT3": [1.3 + (i % 3) * 0.1 for i in range(n_tot)],
            "W_FSTURWT4": [1.7 + (i % 3) * 0.1 for i in range(n_tot)],
            "PV1MATH": [500.0 + i for i in range(n_tot)],
            "PV2MATH": [505.0 + i for i in range(n_tot)],
            "PV3MATH": [495.0 + i for i in range(n_tot)],
            "ST004D01T": [1 + (i % 2) for i in range(n_tot)],
            "ST292Q01JA": [1 + (i % 4) if i != 0 else 99 for i in range(n_tot)],
            "ST292Q02JA": [1 + ((i + 1) % 4) for i in range(n_tot)],
            "ST292Q03JA": [1 + ((i + 2) % 4) for i in range(n_tot)],
            "ST292Q04JA": [1 + ((i + 3) % 4) for i in range(n_tot)],
            # 100% SPSS user-missing (99) on USA rows -> dead variable ONLY if user_missing=True is masked!
            "ANX_DEAD": [99] * n_usa + [2] * n_can,
        }
    )
    sav_path = ds_dir / "STU_DEMO.SAV"
    pyreadstat.write_sav(
        df,
        str(sav_path),
        column_labels={
            "CNT": "Country code 3-character",
            "CNTSTUID": "Intl. Student ID",
            "CNTSCHID": "Intl. School ID",
            "W_FSTUWT": "FINAL TRIMMED NONRESPONSE ADJUSTED STUDENT WEIGHT",
            "W_FSTURWT1": "FINAL TRIMMED NONRESPONSE ADJUSTED STUDENT REPLICATE WEIGHT 1",
            "W_FSTURWT2": "FINAL TRIMMED NONRESPONSE ADJUSTED STUDENT REPLICATE WEIGHT 2",
            "W_FSTURWT3": "FINAL TRIMMED NONRESPONSE ADJUSTED STUDENT REPLICATE WEIGHT 3",
            "W_FSTURWT4": "FINAL TRIMMED NONRESPONSE ADJUSTED STUDENT REPLICATE WEIGHT 4",
            "PV1MATH": "Plausible Value 1 in Mathematics",
            "PV2MATH": "Plausible Value 2 in Mathematics",
            "PV3MATH": "Plausible Value 3 in Mathematics",
            "ST004D01T": "Student Standardized Gender",
            "ST292Q01JA": "Worry that it will be difficult in mathematics classes",
            "ST292Q02JA": "Get very tense when doing mathematics homework",
            "ST292Q03JA": "Get very nervous doing mathematics problems",
            "ST292Q04JA": "Feel helpless when doing a mathematics problem",
            "ANX_DEAD": "Suppressed mathematics anxiety indicator",
        },
        variable_value_labels={
            "ST004D01T": {1: "Female", 2: "Male", 99: "No Response"},
            "ST292Q01JA": {1: "Strongly agree", 2: "Agree", 3: "Disagree", 4: "Strongly disagree", 99: "No Response"},
            "ST292Q02JA": {1: "Strongly agree", 2: "Agree", 3: "Disagree", 4: "Strongly disagree", 99: "No Response"},
            "ST292Q03JA": {1: "Strongly agree", 2: "Agree", 3: "Disagree", 4: "Strongly disagree", 99: "No Response"},
            "ST292Q04JA": {1: "Strongly agree", 2: "Agree", 3: "Disagree", 4: "Strongly disagree", 99: "No Response"},
            "ANX_DEAD": {1: "Low", 2: "High", 99: "Not Applicable"},
        },
        missing_ranges={
            "ST004D01T": [{"lo": 97, "hi": 99}],
            "ST292Q01JA": [{"lo": 97, "hi": 99}],
            "ST292Q02JA": [{"lo": 97, "hi": 99}],
            "ST292Q03JA": [{"lo": 97, "hi": 99}],
            "ST292Q04JA": [{"lo": 97, "hi": 99}],
            "ANX_DEAD": [{"lo": 97, "hi": 99}],
        },
        variable_measure={
            "CNT": "nominal",
            "CNTSTUID": "nominal",
            "CNTSCHID": "nominal",
            "W_FSTUWT": "scale",
            "W_FSTURWT1": "scale",
            "W_FSTURWT2": "scale",
            "W_FSTURWT3": "scale",
            "W_FSTURWT4": "scale",
            "PV1MATH": "scale",
            "PV2MATH": "scale",
            "PV3MATH": "scale",
            "ST004D01T": "nominal",
            "ST292Q01JA": "ordinal",
            "ST292Q02JA": "ordinal",
            "ST292Q03JA": "ordinal",
            "ST292Q04JA": "ordinal",
            "ANX_DEAD": "ordinal",
        },
    )

    manual_path = ds_dir / "PISA_DEMO_Manual.md"
    manual_path.write_text(
        "\n".join(
            [
                "PISA Demo Technical Manual - Chapter 1 Overview",
                "The target unit of analysis is the 15-year-old student nested in schools.",
                "PISA Demo is a single cross-sectional assessment wave collected in 2022.",
                "Country subsets are identified by the three-character variable CNT such as USA.",
                "Each student record carries student identifier CNTSTUID and school cluster CNTSCHID.",
                "",
                "Chapter 8 Sampling Weights and Plausible Values",
                "The final student analysis weight is W_FSTUWT.",
                "Variance estimation uses Fay BRR with 4 replicate weights (W_FSTURWT1 to W_FSTURWT4) and factor 0.5.",
                "Mathematics achievement is reported as 3 plausible values (PV1MATH to PV3MATH).",
                "Missing responses are coded 97 to 99 as declared SPSS missing values.",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    xlsx_path = _write_minimal_xlsx(
        ds_dir / "PISA_DEMO_Codebook.xlsx",
        {
            "STU_DEMO": [
                (1, {"A": ("s", "NAME"), "B": ("s", "VARLABEL"), "AA": ("inlineStr", "NOTES")}),
                (2, {"A": ("s", "ST004D01T"), "B": ("s", "Student Standardized Gender"), "AA": ("str", "1 Female 2 Male")}),
                (3, {"A": ("s", "ST292Q01JA"), "B": ("s", "Worry difficult in mathematics classes")}),
                (4, {"A": ("s", "ST292Q02JA"), "B": ("s", "Get very tense doing mathematics homework")}),
                (5, {"A": ("s", "ST292Q03JA"), "B": ("s", "Get very nervous doing mathematics problems")}),
                (6, {"A": ("s", "ST292Q04JA"), "B": ("s", "Feel helpless doing a mathematics problem")}),
                (80, {"A": ("s", "EXTRA_ROW"), "B": ("s", "Unrelated codebook row at index eighty")}),
            ]
        },
        leading_slash_target=True,
    )

    call1_ok = {
        "dataset_title": {
            "display_name": "PISA Demo 2022 (USA)",
            "full_name": "PISA Demo 2022 Student Questionnaire (United States)",
        },
        "source_citation": "OECD (2024), PISA Demo Technical Manual.",
        "primary_data_file": "PISA_DEMO/STU_DEMO.SAV",
        "needs_join": False,
        "needs_multi_country": False,
        "subset": {
            "variable": "CNT",
            "value": "USA",
            "citation": {
                "document": "PISA_DEMO_Manual.md",
                "page": 1,
                "passage": "Country subsets are identified by the three-character variable CNT such as USA.",
            },
        },
        "unit_of_analysis": {
            "value": "15-year-old student",
            "citation": {
                "document": "PISA_DEMO_Manual.md",
                "page": 1,
                "passage": "The target unit of analysis is the 15-year-old student nested in schools.",
            },
        },
        "waves": {
            "temporal_order": ["wave_2022"],
            "citation": {
                "document": "PISA_DEMO_Manual.md",
                "page": 1,
                "passage": "PISA Demo is a single cross-sectional assessment wave collected in 2022.",
            },
        },
        "identifier": {
            "id_variable": "CNTSTUID",
            "cluster_id_variable": "CNTSCHID",
            "citation": {
                "document": "PISA_DEMO_Manual.md",
                "page": 1,
                "passage": "Each student record carries student identifier CNTSTUID and school cluster CNTSCHID.",
            },
        },
        "weights": {
            "primary_weight": "W_FSTUWT",
            "citation": {
                "document": "PISA_DEMO_Manual.md",
                "page": 1,
                "passage": "The final student analysis weight is W_FSTUWT.",
            },
        },
        "replicate_weights": {
            "method": "BRR-FAY",
            "count": 4,
            "factor": "0.50",
            "pattern": "W_FSTURWT{n}",
            "variables": ["W_FSTURWT1", "W_FSTURWT2", "W_FSTURWT3", "W_FSTURWT4"],
            "citation": {
                "document": "PISA_DEMO_Manual.md",
                "page": 1,
                "passage": "Variance estimation uses Fay BRR with 4 replicate weights (W_FSTURWT1 to W_FSTURWT4) and factor 0.5.",
            },
        },
        "plausible_values": [
            {
                "domain": "mathematics",
                "count": 3,
                "pattern": "PV{n}MATH",
                "variables": ["PV1MATH", "PV2MATH", "PV3MATH"],
                "citation": {
                    "document": "PISA_DEMO_Manual.md",
                    "page": 1,
                    "passage": "Mathematics achievement is reported as 3 plausible values (PV1MATH to PV3MATH).",
                },
            }
        ],
        "missing_codes_convention": {
            "summary": "Declared SPSS missing values 97-99",
            "citation": {
                "document": "PISA_DEMO_Manual.md",
                "page": 1,
                "passage": "Missing responses are coded 97 to 99 as declared SPSS missing values.",
            },
        },
    }

    call2_psy_ok = {
        "can_answer": True,
        "task_type": "psychometrics",
        "requires_join": False,
        "requires_multi_country": False,
        "requires_plausible_values": False,
        "requires_replicate_variance": False,
        "research_question": "Evaluate psychometric reliability and gender measurement invariance of mathematics anxiety among US students.",
        "scale_name": "Mathematics Anxiety",
        "item_columns": ["ST292Q01JA", "ST292Q02JA", "ST292Q03JA", "ST292Q04JA"],
        "factor_model": "ANXMAT =~ ST292Q01JA + ST292Q02JA + ST292Q03JA + ST292Q04JA",
        "grouping_vars": ["ST004D01T"],
        "method_battery": ["P1", "P2", "P3", "P4", "P5", "P6"],
        "response_labels": {
            "Strongly agree": 1,
            "Agree": 2,
            "Disagree": 3,
            "Strongly disagree": 4,
        },
        "variable_declarations": [
            {
                "name": "ST004D01T",
                "role": "grouping",
                "label": "Student gender",
                "type": "categorical",
                "category": "demographic",
                "protected_attribute": True,
                "citation": {
                    "document": "PISA_DEMO_Codebook.xlsx",
                    "sheet": "STU_DEMO",
                    "passage": "ST004D01T Student Standardized Gender 1 Female 2 Male",
                },
            },
            {
                "name": "ST292Q01JA",
                "role": "item",
                "label": "Worry difficult in mathematics classes",
                "type": "ordinal",
                "citation": {
                    "document": "PISA_DEMO_Codebook.xlsx",
                    "sheet": "STU_DEMO",
                    "passage": "ST292Q01JA Worry difficult in mathematics classes",
                },
            },
            {
                "name": "ST292Q02JA",
                "role": "item",
                "label": "Get very tense doing mathematics homework",
                "type": "ordinal",
                "citation": "file_declaration",
            },
            {
                "name": "ST292Q03JA",
                "role": "item",
                "label": "Get very nervous doing mathematics problems",
                "type": "ordinal",
                "citation": "file_declaration",
            },
            {
                "name": "ST292Q04JA",
                "role": "item",
                "label": "Feel helpless doing a mathematics problem",
                "type": "ordinal",
                "citation": "file_declaration",
            },
        ],
    }

    return {
        "raw_dir": raw_dir,
        "sav_path": sav_path,
        "pdf_path": manual_path,
        "xlsx_path": xlsx_path,
        "call1_ok": call1_ok,
        "call2_psy_ok": call2_psy_ok,
        "n_usa": n_usa,
    }


class TestDatasetDocs:
    def test_pdf_pages_normalization_and_bounds(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        pdf = tmp_path / "manual.pdf"
        pdf.write_bytes(b"%PDF-1.4\n%%EOF\n")
        monkeypatch.setattr(
            dataset_docs,
            "_run_pdftotext",
            lambda _p: (
                "Page one describes repli-\ncate weights and student sampling with 80 weights.\n"
                "\f"
                "Page two defines the Fay factor as 0.50 with Var(theta) = 0.25.\n"
                "\f"
            ),
        )
        corpus = dataset_docs.load_documents([pdf])
        doc = corpus.documents[0]
        assert doc.kind == "pdf"
        assert doc.num_pages == 2  # trailing \f popped

        # Line-wrap hyphenation normalized ("repli-\ncate" -> "replicate")
        ok_res = dataset_docs.verify_passage(
            corpus,
            {
                "document": "manual.pdf",
                "page": 1,
                "passage": "Page one describes replicate weights and student sampling with 80 weights.",
            },
            required_count_tokens=[80],
        )
        assert ok_res.ok, ok_res.reason

        # Wrong page rejected even though text is verbatim on page 1
        wrong_page = dataset_docs.verify_passage(
            corpus,
            {
                "document": "manual.pdf",
                "page": 2,
                "passage": "Page one describes replicate weights and student sampling with 80 weights.",
            },
        )
        assert not wrong_page.ok

        # bool page rejected (S1) at both verify_passage and get_page
        assert doc.get_page(True) is None
        bool_page = dataset_docs.verify_passage(
            corpus,
            {
                "document": "manual.pdf",
                "page": True,
                "passage": "Page one describes replicate weights and student sampling with 80 weights.",
            },
        )
        assert not bool_page.ok
        assert "1-based integer" in bool_page.reason

        # Short passage rejected (< MIN_PASSAGE_CHARS)
        short = dataset_docs.verify_passage(
            corpus,
            {"document": "manual.pdf", "page": 1, "passage": "Page one"},
        )
        assert not short.ok

        # Unicode minus \u2212 and soft hyphen \u00ad normalized
        assert dataset_docs.normalize_passage_text("re\u00adpli-\ncate \u22120.5") == "replicate -0.5"

        # MAX_PASSAGE_CHARS blocks full-page dumps (M2)
        long_txt = tmp_path / "long.txt"
        long_txt.write_text("alpha " * 300, encoding="utf-8")
        long_corpus = dataset_docs.load_documents([long_txt])
        too_long = dataset_docs.verify_passage(
            long_corpus,
            {"document": "long.txt", "page": 1, "passage": "alpha " * 250},
        )
        assert not too_long.ok
        assert "too long" in too_long.reason

    def test_xlsx_stdlib_rich_text_sparse_cols_and_no_row_number_spoofing(
        self, tmp_path: Path
    ) -> None:
        xlsx = _write_minimal_xlsx(
            tmp_path / "codebook.xlsx",
            {
                "VARS": [
                    (1, {"A": ("s", "ST292Q01JA"), "B": ("inlineStr", "Math anxiety item"), "AA": ("str", "Note in col AA")}),
                    (80, {"A": ("s", "OTHER_VAR"), "B": ("s", "Row eighty has no count token in cells")}),
                ]
            },
            leading_slash_target=True,
        )
        corpus = dataset_docs.load_documents([xlsx])
        doc = corpus.documents[0]
        assert doc.kind == "xlsx"
        assert doc.sheet_names == ("VARS",)

        # Rich-text shared string + inlineStr + AA column verified cleanly
        ok = dataset_docs.verify_passage(
            corpus,
            {
                "document": "codebook.xlsx",
                "sheet": "VARS",
                "passage": "ST292Q01JA Math anxiety item Note in col AA",
            },
            required_tokens=["ST292Q01JA"],
        )
        assert ok.ok, ok.reason

        # M2: synthetic row number 80 must NOT be inside sheet text to spoof count=80!
        spoof = dataset_docs.verify_passage(
            corpus,
            {
                "document": "codebook.xlsx",
                "sheet": "VARS",
                "passage": "OTHER_VAR Row eighty has no count token in cells",
            },
            required_count_tokens=[80],
        )
        # "eighty" IS in cell text above; check row-number spoofing with a non-word row 80:
        assert spoof.ok  # "eighty" in cell text legitimately matched

        xlsx2 = _write_minimal_xlsx(
            tmp_path / "codebook2.xlsx",
            {"VARS": [(80, {"A": ("s", "OTHER_VAR"), "B": ("s", "Plain description without any number")})]},
        )
        c2 = dataset_docs.load_documents([xlsx2])
        spoof2 = dataset_docs.verify_passage(
            c2,
            {
                "document": "codebook2.xlsx",
                "sheet": "VARS",
                "passage": "OTHER_VAR Plain description without any number",
            },
            required_count_tokens=[80],
        )
        assert not spoof2.ok

        # Wrong locator kind ('page' on .xlsx) rejected
        wrong_loc = dataset_docs.verify_passage(
            c2,
            {"document": "codebook2.xlsx", "page": 1, "passage": "OTHER_VAR Plain description without any number"},
        )
        assert not wrong_loc.ok

    def test_numeric_decimal_integer_words_compounds_and_ambiguous_basenames(
        self, tmp_path: Path
    ) -> None:
        d1 = tmp_path / "a"
        d2 = tmp_path / "b"
        d1.mkdir()
        d2.mkdir()
        p1 = d1 / "guide.txt"
        p2 = d2 / "guide.txt"
        p1.write_text(
            "Fay factor is .5 across 1,000 schools; twenty-eight items and twenty eight schools "
            "in a two-stage design; one hundred twenty students and two hundred teachers; ten plausible values.",
            encoding="utf-8",
        )
        p2.write_text("Duplicate basename guide text for disambiguation test.", encoding="utf-8")
        corpus = dataset_docs.load_documents([p1, p2], base_dir=tmp_path)

        # Ambiguous basename rejected; relative path accepted (S1)
        amb = dataset_docs.verify_passage(
            corpus,
            {"document": "guide.txt", "page": 1, "passage": "Fay factor is .5 across 1,000 schools"},
        )
        assert not amb.ok
        assert "ambiguous" in amb.reason or "multiple" in amb.reason

        # Decimal equivalence (.5 == 0.50, 1000 == 1,000) and standalone "ten" == 10
        ok = dataset_docs.verify_passage(
            corpus,
            {
                "document": "a/guide.txt",
                "page": 1,
                "passage": (
                    "Fay factor is .5 across 1,000 schools; twenty-eight items and twenty eight schools "
                    "in a two-stage design; one hundred twenty students and two hundred teachers; ten plausible values."
                ),
            },
            required_tokens=["0.50", "1000"],
            required_count_tokens=[10],
        )
        assert ok.ok, ok.reason

        # Compound word guards (S1/S5): both hyphenated ("twenty-eight", "two-stage") and
        # space-separated ("twenty eight", "one hundred twenty", "two hundred",
        # "one hundred thousand", "two thousand five") must NEVER match parts.
        p_extra = tmp_path / "ext_doc.txt"
        p_extra.write_text(
            "Scale counts include one hundred thousand observations, two thousand five clusters, "
            "and two thousand one hundred respondents.",
            encoding="utf-8",
        )
        ext_corpus = dataset_docs.load_documents([p_extra], base_dir=d1)
        # S4: external doc outside base_dir must NOT leak absolute path into rel_name
        assert ext_corpus.documents[0].rel_name == "ext_doc.txt"
        for bad_ext in (100, 5):
            r_ext = dataset_docs.verify_passage(
                ext_corpus,
                {
                    "document": "ext_doc.txt",
                    "page": 1,
                    "passage": (
                        "one hundred thousand observations, two thousand five clusters, "
                        "and two thousand one hundred respondents"
                    ),
                },
                required_count_tokens=[bad_ext],
            )
            assert not r_ext.ok, (bad_ext, r_ext.reason)
            assert "claimed count(s)" in r_ext.reason

        compound_passage = (
            "twenty-eight items and twenty eight schools in a two-stage design; "
            "one hundred twenty students and two hundred teachers"
        )
        assert dataset_docs.verify_passage(
            corpus, {"document": "a/guide.txt", "page": 1, "passage": compound_passage}
        ).ok
        for bad_count in (20, 8, 2, 100):
            res = dataset_docs.verify_passage(
                corpus,
                {
                    "document": "a/guide.txt",
                    "page": 1,
                    "passage": compound_passage,
                },
                required_count_tokens=[bad_count],
            )
            assert not res.ok, bad_count
            assert "claimed count(s)" in res.reason, (bad_count, res.reason)

    def test_formula_fallback_allows_factor_only_and_forbids_counts_and_variables(
        self, tmp_path: Path
    ) -> None:
        doc_with_cue = tmp_path / "formula_cue.txt"
        doc_with_cue.write_text(
            "Fay variance estimation adjusts replicate weights according to Equation 8.1.\n"
            "Var(theta) = (1 / G) \u2211 (theta_r - theta)^2\n",
            encoding="utf-8",
        )
        doc_no_cue = tmp_path / "plain_prose.txt"
        doc_no_cue.write_text(
            "Fay variance estimation uses replicate weights = standard design (1) for surveys.\n",
            encoding="utf-8",
        )
        corpus = dataset_docs.load_documents([doc_with_cue, doc_no_cue])

        # Allowed for non-count formula parameter (0.5) when genuine formula cue is present
        ok_formula = dataset_docs.verify_passage(
            corpus,
            {
                "document": "formula_cue.txt",
                "page": 1,
                "passage": "Fay variance estimation adjusts replicate weights according to Equation 8.1.",
                "formula_rendered_non_text": True,
            },
            formula_tokens=["0.5"],
            formula_context_tokens=["fay"],
            allow_formula_tokens=True,
        )
        assert ok_formula.ok and ok_formula.formula_fallback_used is True

        # Bare '=' and '(1)' are NOT genuine formula cues (M2)
        bad_cue = dataset_docs.verify_passage(
            corpus,
            {
                "document": "plain_prose.txt",
                "page": 1,
                "passage": "Fay variance estimation uses replicate weights = standard design (1) for surveys.",
                "formula_rendered_non_text": True,
            },
            formula_tokens=["0.5"],
            formula_context_tokens=["fay"],
            allow_formula_tokens=True,
        )
        assert not bad_cue.ok

        # M2: numeric count is NEVER exempted by formula_rendered_non_text!
        bad_count = dataset_docs.verify_passage(
            corpus,
            {
                "document": "formula_cue.txt",
                "page": 1,
                "passage": "Fay variance estimation adjusts replicate weights according to Equation 8.1.",
                "formula_rendered_non_text": True,
            },
            required_count_tokens=[80],
            formula_context_tokens=["fay"],
            allow_formula_tokens=True,
        )
        assert not bad_count.ok

        # M2: variable name is NEVER exempted by formula_rendered_non_text!
        bad_var = dataset_docs.verify_passage(
            corpus,
            {
                "document": "formula_cue.txt",
                "page": 1,
                "passage": "Fay variance estimation adjusts replicate weights according to Equation 8.1.",
                "formula_rendered_non_text": True,
            },
            required_tokens=["W_FSTUWT"],
            formula_context_tokens=["fay"],
            allow_formula_tokens=True,
        )
        assert not bad_var.ok

    def test_search_docs_is_deterministic_and_verbatim(self, tmp_path: Path) -> None:
        p = tmp_path / "notes.txt"
        p.write_text(
            "Introduction paragraph here. Replicate weights use Fay factor 0.5 for variance estimation.",
            encoding="utf-8",
        )
        corpus = dataset_docs.load_documents([p])
        hits = dataset_docs.search_docs(corpus, ["replicate", "fay"], max_passages=3, window_chars=200)
        assert len(hits) == 1
        assert "..." not in hits[0]["excerpt"]
        chk = dataset_docs.verify_passage(
            corpus,
            {"document": hits[0]["document"], "page": hits[0]["page"], "passage": hits[0]["excerpt"]},
            required_tokens=["fay", "0.5"],
        )
        assert chk.ok, chk.reason


class TestDatasetStageHappyPathsAndHandoff:
    def test_psychometrics_invariance_happy_path_handoff_and_spss_extract(
        self, tmp_path: Path
    ) -> None:
        fx = _build_pisa_like_fixture(tmp_path)
        stage_dir = tmp_path / "stage_out"
        seen_prompts: dict[str, str] = {}

        def scripted(call_name: str, _sys: str, user_prompt: str) -> str:
            seen_prompts[call_name] = user_prompt
            if call_name == "dataset_stage_design":
                return json.dumps(fx["call1_ok"])
            if call_name == "dataset_stage_question":
                return json.dumps(fx["call2_psy_ok"])
            raise AssertionError(call_name)

        result = dataset_stage.run_dataset_stage(
            data_files=[fx["sav_path"]],
            doc_files=[fx["pdf_path"], fx["xlsx_path"]],
            dataset_name="gen_pisa_demo_usa",
            question="Evaluate mathematics anxiety reliability and gender invariance in USA.",
            stage_dir=stage_dir,
            model_caller=scripted,
            raw_data_dir=fx["raw_dir"],
            subset={"variable": "CNT", "value": "USA"},
        )
        assert not result.resumed
        assert result.model_calls_made == 2
        assert result.subset_rows == fx["n_usa"]
        assert result.task_type == "psychometrics"
        assert result.feasibility_verdict in ("CLEAN", "WARN")
        assert Path(result.registry_path).is_file()
        assert Path(result.spec_path).is_file()
        assert Path(result.report_path).is_file()
        status = json.loads((stage_dir / dataset_stage.RUN_STATUS_FILE).read_text(encoding="utf-8"))
        assert status["terminal_state"] == "STAGE_COMPLETED"
        assert status["status_written_by"] == "dataset_stage"

        # Circular-count & privacy invariant: zero host_only markers or sample row values in prompts
        for pname, ptext in seen_prompts.items():
            assert '"host_only"' not in ptext, pname
            assert '"rows_in_file"' not in ptext, pname
            assert '"rows_in_subset"' not in ptext, pname
            assert '"n_members"' not in ptext, pname
            assert "10001" not in ptext, pname  # sample CNTSTUID data row value never sent

        # Verify generated registry meets M4 contracts
        reg = yaml.safe_load(Path(result.registry_path).read_text(encoding="utf-8"))
        assert reg["tier"] == onboarding.TIER_DRAFT
        assert reg["levels"]["student"] == fx["n_usa"]
        assert reg["survey_design"]["weights"]["available"] is False
        assert reg["survey_design"]["documented_primary_weight"] == "W_FSTUWT"
        assert reg["survey_design"]["replicate_weights"]["available"] is False
        assert reg["survey_design"]["documented_replicate_design"]["count"] == 4
        assert reg["survey_design"]["cluster"] == {"available": True, "id_variable": "CNTSCHID"}
        # ST292Q01JA had 1 SPSS user-missing code (99) out of 30 USA rows -> 3.33% missing
        reg_vars = {e["name"]: e for e in rr.variable_entries(reg)}
        assert reg_vars["ST292Q01JA"]["pct_missing"] == pytest.approx(3.33, abs=0.05)
        assert reg_vars["ST004D01T"]["protected_attribute"] is True

        # Verify design_conformance catches unsupported weighted claims on generated registry (M4)
        dc = design_conformance.check_design_claims(
            "Using sampling weights, we obtain nationally representative weighted estimates.",
            dataset="gen_pisa_demo_usa",
            registry=reg,
        )
        assert any(f.code == "DESIGN_WEIGHT_CLAIM_UNSUPPORTED" for f in dc.findings)

        # Full handoff to registry_resolver + load_locked_research_spec + spss_extraction
        run_dir = tmp_path / "exec_run"
        cfg = {"paths": {"raw_data": str(fx["raw_dir"])}}
        given = rr.read_given(result.registry_path, config=cfg)
        record = rr.install(run_dir, given)
        with rr.activated(run_dir, record):
            loaded_spec = main_mod.load_locked_research_spec(
                result.spec_path,
                dataset="gen_pisa_demo_usa",
                run_registry_name="gen_pisa_demo_usa",
            )
            adapter = create_dataset_adapter("gen_pisa_demo_usa")
            ext = spss_extraction.extract_spss_input(
                dataset_name="gen_pisa_demo_usa",
                raw_path=str(fx["sav_path"]),
                kind="sav",
                spec=loaded_spec,
                registry=rr.registry_for_name("gen_pisa_demo_usa"),
                output_dir=str(run_dir),
                adapter=adapter,
                run_registry=record,
            )
            assert ext.n_rows == fx["n_usa"]
            extracted_df = pd.read_csv(ext.path)
            assert len(extracted_df) == fx["n_usa"]
            assert (extracted_df["ST292Q01JA"] == 99).sum() == 0
            assert int(extracted_df["ST292Q01JA"].isna().sum()) == 1

        # Strict resume: 0 model calls when inputs and hashes match (S2)
        def fail_if_called(_c: str, _s: str, _u: str) -> str:
            raise AssertionError("Model must not be called on valid resume")

        resumed = dataset_stage.run_dataset_stage(
            data_files=[fx["sav_path"]],
            doc_files=[fx["pdf_path"], fx["xlsx_path"]],
            dataset_name="gen_pisa_demo_usa",
            question="Evaluate mathematics anxiety reliability and gender invariance in USA.",
            stage_dir=stage_dir,
            model_caller=fail_if_called,
            raw_data_dir=fx["raw_dir"],
            subset={"variable": "CNT", "value": "USA"},
        )
        assert resumed.resumed is True
        assert resumed.model_calls_made == 0
        assert resumed.registry_sha256 == result.registry_sha256

        # Resume refuses input mismatch (changed question)
        with pytest.raises(dataset_stage.DatasetStageStop, match="different research question"):
            dataset_stage.run_dataset_stage(
                data_files=[fx["sav_path"]],
                doc_files=[fx["pdf_path"], fx["xlsx_path"]],
                dataset_name="gen_pisa_demo_usa",
                question="A completely different question.",
                stage_dir=stage_dir,
                model_caller=fail_if_called,
                raw_data_dir=fx["raw_dir"],
                subset={"variable": "CNT", "value": "USA"},
            )

        # Resume refuses tampered registry.yaml
        Path(result.registry_path).write_text("tampered: true\n", encoding="utf-8")
        with pytest.raises(dataset_stage.DatasetStageStop, match="sha256"):
            dataset_stage.run_dataset_stage(
                data_files=[fx["sav_path"]],
                doc_files=[fx["pdf_path"], fx["xlsx_path"]],
                dataset_name="gen_pisa_demo_usa",
                question="Evaluate mathematics anxiety reliability and gender invariance in USA.",
                stage_dir=stage_dir,
                model_caller=fail_if_called,
                raw_data_dir=fx["raw_dir"],
                subset={"variable": "CNT", "value": "USA"},
            )

    def test_timss_jackknife_pair_and_causal_soo_happy_path(self, tmp_path: Path) -> None:
        raw_dir = tmp_path / "raw_data"
        tdir = raw_dir / "TIMSS_DEMO"
        tdir.mkdir(parents=True)
        n = 24
        df = pd.DataFrame(
            {
                "IDSTUD": list(range(1, n + 1)),
                "IDSCHOOL": [10 + (i % 4) for i in range(n)],
                "TOTWGT": [2.0 for _ in range(n)],
                "JKZONE": [1 + (i % 6) for i in range(n)],
                "JKREP": [i % 2 for i in range(n)],
                "TREAT_PROG": [i % 2 for i in range(n)],
                "MATH_CONF": [10.0 + (i % 5) for i in range(n)],
                "HOME_RES": [8.0 + (i % 4) for i in range(n)],
                "GENDER_CD": [1 + (i % 2) for i in range(n)],
            }
        )
        sav = tdir / "bsg_demo.sav"
        pyreadstat.write_sav(
            df,
            str(sav),
            column_labels={
                "IDSTUD": "Student ID",
                "IDSCHOOL": "School ID",
                "TOTWGT": "Total student weight",
                "JKZONE": "Jackknife sampling zone",
                "JKREP": "Jackknife replicate code",
                "TREAT_PROG": "Enriched math instruction",
                "MATH_CONF": "Mathematics confidence composite",
                "HOME_RES": "Home educational resources",
                "GENDER_CD": "Student gender",
            },
            variable_measure={
                "IDSTUD": "nominal",
                "IDSCHOOL": "nominal",
                "TOTWGT": "scale",
                "JKZONE": "nominal",
                "JKREP": "nominal",
                "TREAT_PROG": "nominal",
                "MATH_CONF": "scale",
                "HOME_RES": "scale",
                "GENDER_CD": "nominal",
            },
        )
        guide = tdir / "TIMSS_Guide.md"
        guide.write_text(
            "TIMSS Demo Grade 8 User Guide.\n"
            "The unit of analysis is the eighth-grade student in a single 2023 wave.\n"
            "Variance estimation uses paired jackknife repeated replication (JRR) with JKZONE and JKREP.\n"
            "The primary student weight is TOTWGT.\n",
            encoding="utf-8",
        )

        def scripted(call_name: str, _sys: str, _user: str) -> str:
            if call_name == "dataset_stage_design":
                return json.dumps(
                    {
                        "dataset_title": {"display_name": "TIMSS Demo 2023", "full_name": "TIMSS Demo 2023 Grade 8"},
                        "primary_data_file": "TIMSS_DEMO/bsg_demo.sav",
                        "unit_of_analysis": {
                            "value": "eighth-grade student",
                            "citation": {"document": "TIMSS_Guide.md", "page": 1, "passage": "The unit of analysis is the eighth-grade student in a single 2023 wave."},
                        },
                        "waves": {
                            "temporal_order": ["wave_2023"],
                            "citation": {"document": "TIMSS_Guide.md", "page": 1, "passage": "The unit of analysis is the eighth-grade student in a single 2023 wave."},
                        },
                        "weights": {
                            "primary_weight": "TOTWGT",
                            "citation": {"document": "TIMSS_Guide.md", "page": 1, "passage": "The primary student weight is TOTWGT."},
                        },
                        "replicate_weights": {
                            "method": "JRR",
                            "zone_variable": "JKZONE",
                            "replicate_code_variable": "JKREP",
                            "count": None,
                            "citation": {"document": "TIMSS_Guide.md", "page": 1, "passage": "Variance estimation uses paired jackknife repeated replication (JRR) with JKZONE and JKREP."},
                        },
                    }
                )
            return json.dumps(
                {
                    "can_answer": True,
                    "task_type": "causal_soo",
                    "research_question": "Estimate the association between enriched math instruction and math confidence.",
                    "treatment": {
                        "variable": "TREAT_PROG",
                        "operationalization": "Binary indicator (1 = enriched math instruction, 0 = standard)",
                    },
                    "outcome": {"variable": "MATH_CONF", "type": "continuous"},
                    "adjustment_set": ["HOME_RES", "GENDER_CD"],
                    "primary_method": "M4",
                    "comparator_method": "M1",
                    "target_estimand_hint": "ATE",
                    "variable_declarations": [
                        {"name": "TREAT_PROG", "role": "treatment", "label": "Enriched math instruction", "type": "binary", "citation": "file_declaration"},
                        {"name": "MATH_CONF", "role": "outcome", "label": "Mathematics confidence composite", "type": "continuous", "citation": "file_declaration"},
                        {"name": "HOME_RES", "role": "covariate", "label": "Home educational resources", "type": "continuous", "citation": "file_declaration"},
                        {"name": "GENDER_CD", "role": "covariate", "label": "Student gender", "type": "categorical", "protected_attribute": True, "citation": "file_declaration"},
                    ],
                }
            )

        res = dataset_stage.run_dataset_stage(
            data_files=[sav],
            doc_files=[guide],
            dataset_name="gen_timss_demo_jrr",
            question="Compare math confidence by enriched instruction controlling for home resources and gender.",
            stage_dir=tmp_path / "timss_stage",
            model_caller=scripted,
            raw_data_dir=raw_dir,
        )
        reg = yaml.safe_load(Path(res.registry_path).read_text(encoding="utf-8"))
        assert reg["survey_design"]["documented_replicate_design"]["kind"] == "jackknife_pair"
        assert reg["survey_design"]["documented_replicate_design"]["zone_variable"] == "JKZONE"
        assert reg["survey_design"]["documented_replicate_design"]["replicate_code_variable"] == "JKREP"
        assert reg["survey_design"]["replicate_weights"]["available"] is False

    def test_two_wave_csv_prediction_happy_path(self, tmp_path: Path) -> None:
        raw_dir = tmp_path / "raw_data"
        cdir = raw_dir / "PANEL_CSV"
        cdir.mkdir(parents=True)
        csv_path = cdir / "longitudinal.csv"
        pd.DataFrame(
            {
                "WAVE0_MATH": [40.0 + i for i in range(25)],
                "WAVE0_SES": [0.1 * i for i in range(25)],
                "WAVE9_GRAD": [i % 2 for i in range(25)],
            }
        ).to_csv(csv_path, index=False)
        doc_path = cdir / "panel_readme.md"
        doc_path.write_text(
            "Longitudinal CSV Study.\n"
            "The unit of analysis is the secondary student followed across two waves: base_wave and follow_wave.\n",
            encoding="utf-8",
        )

        def scripted(call_name: str, _s: str, _u: str) -> str:
            if call_name == "dataset_stage_design":
                return json.dumps(
                    {
                        "dataset_title": {"display_name": "Panel CSV Demo"},
                        "primary_data_file": "PANEL_CSV/longitudinal.csv",
                        "unit_of_analysis": {
                            "value": "secondary student",
                            "citation": {"document": "panel_readme.md", "page": 1, "passage": "The unit of analysis is the secondary student followed across two waves: base_wave and follow_wave."},
                        },
                        "waves": {
                            "temporal_order": ["base_wave", "follow_wave"],
                            "citation": {"document": "panel_readme.md", "page": 1, "passage": "The unit of analysis is the secondary student followed across two waves: base_wave and follow_wave."},
                        },
                    }
                )
            return json.dumps(
                {
                    "can_answer": True,
                    "task_type": "prediction",
                    "research_question": "Predict follow-wave graduation from base-wave math and SES.",
                    "outcome_variable": "WAVE9_GRAD",
                    "outcome_type": "binary",
                    "predictor_set": [
                        {"variable": "WAVE0_MATH", "wave": "base_wave"},
                        {"variable": "WAVE0_SES", "wave": "base_wave"},
                    ],
                    "variable_declarations": [
                        {"name": "WAVE9_GRAD", "role": "outcome", "label": "Graduation", "type": "binary", "wave": "follow_wave", "citation": "file_declaration"},
                        {"name": "WAVE0_MATH", "role": "predictor", "label": "Base math", "type": "continuous", "wave": "base_wave", "citation": "file_declaration"},
                        {"name": "WAVE0_SES", "role": "predictor", "label": "Base SES", "type": "continuous", "wave": "base_wave", "citation": "file_declaration"},
                    ],
                }
            )

        res = dataset_stage.run_dataset_stage(
            data_files=[csv_path],
            doc_files=[doc_path],
            dataset_name="gen_panel_csv_demo",
            question="Predict follow-wave graduation from base-wave math and SES.",
            stage_dir=tmp_path / "csv_stage",
            model_caller=scripted,
            raw_data_dir=raw_dir,
        )
        assert res.task_type == "prediction"
        assert res.subset_rows == 25

    def test_derived_variables_mirrored_and_extracted_or_invalid_refused(
        self, tmp_path: Path
    ) -> None:
        fx = _build_pisa_like_fixture(tmp_path)
        valid_c2 = {
            "can_answer": True,
            "task_type": "causal_soo",
            "research_question": "Estimate effect of high item worry on second anxiety item.",
            "treatment": {
                "variable": "HIGH_WORRY",
                "operationalization": "Binary indicator (1 = ST292Q01JA >= 3, 0 = otherwise)",
            },
            "outcome": {"variable": "ST292Q02JA", "type": "continuous"},
            "adjustment_set": ["ST004D01T"],
            "primary_method": "M4",
            "comparator_method": "M1",
            "target_estimand_hint": "ATT",
            "derived_variables": [
                {
                    "name": "HIGH_WORRY",
                    "label": "High mathematics worry",
                    "type": "binary",
                    "source_columns": ["ST292Q01JA"],
                    "codebook": "unverified_model_string_must_be_overridden",
                    "recipe": {
                        "version": 1,
                        "kind": "threshold",
                        "operator": "ge",
                        "value": 3,
                        "missing_rule": "propagate_na",
                        "output_labels": {"0": "Lower worry", "1": "Higher worry"},
                    },
                }
            ],
            "variable_declarations": [
                {"name": "ST292Q01JA", "role": "predictor", "label": "Worry item", "type": "ordinal", "citation": "file_declaration"},
                {"name": "ST292Q02JA", "role": "outcome", "label": "Tense item", "type": "ordinal", "citation": "file_declaration"},
                {"name": "ST004D01T", "role": "covariate", "label": "Student gender", "type": "categorical", "protected_attribute": True, "citation": "file_declaration"},
            ],
        }
        out_ok = tmp_path / "derived_ok"
        res = dataset_stage.run_dataset_stage(
            data_files=[fx["sav_path"]],
            doc_files=[fx["pdf_path"], fx["xlsx_path"]],
            dataset_name="gen_derived_ok_demo",
            question="Test derived variable mirror and extraction.",
            stage_dir=out_ok,
            model_caller=lambda c, _s, _u: json.dumps(
                fx["call1_ok"] if c == "dataset_stage_design" else valid_c2
            ),
            raw_data_dir=fx["raw_dir"],
            subset={"variable": "CNT", "value": "USA"},
        )
        reg = yaml.safe_load(Path(res.registry_path).read_text(encoding="utf-8"))
        assert "HIGH_WORRY" in reg["derived_variables"]
        # S1_SL: unverified model codebook string must be replaced by host-verified source provenance
        assert isinstance(reg["derived_variables"]["HIGH_WORRY"]["codebook"], dict)
        assert reg["derived_variables"]["HIGH_WORRY"]["codebook"]["source"] == "file_declaration"

        # Full extraction handoff with derived variable MUST succeed (no SpssExtractionStop!)
        run_dir = tmp_path / "derived_exec"
        cfg = {"paths": {"raw_data": str(fx["raw_dir"])}}
        given = rr.read_given(res.registry_path, config=cfg)
        record = rr.install(run_dir, given)
        with rr.activated(run_dir, record):
            loaded_spec = main_mod.load_locked_research_spec(
                res.spec_path,
                dataset="gen_derived_ok_demo",
                run_registry_name="gen_derived_ok_demo",
            )
            ext = spss_extraction.extract_spss_input(
                dataset_name="gen_derived_ok_demo",
                raw_path=str(fx["sav_path"]),
                kind="sav",
                spec=loaded_spec,
                registry=rr.registry_for_name("gen_derived_ok_demo"),
                output_dir=str(run_dir),
                adapter=create_dataset_adapter("gen_derived_ok_demo"),
                run_registry=record,
            )
            edf = pd.read_csv(ext.path)
            assert "HIGH_WORRY" in edf.columns
            assert len(edf) == fx["n_usa"]

        # Invalid derived recipe (missing recipe dict) stops cleanly and writes NO registry/spec
        bad_c2 = dict(valid_c2)
        bad_c2["derived_variables"] = [
            {"name": "HIGH_WORRY", "type": "binary", "source_columns": ["ST292Q01JA"]}
        ]
        out_bad = tmp_path / "derived_bad"
        with pytest.raises(dataset_stage.DatasetStageStop, match="Derived variable validation failed"):
            dataset_stage.run_dataset_stage(
                data_files=[fx["sav_path"]],
                doc_files=[fx["pdf_path"], fx["xlsx_path"]],
                dataset_name="gen_derived_bad_demo",
                question="Test invalid derived recipe refusal.",
                stage_dir=out_bad,
                model_caller=lambda c, _s, _u: json.dumps(
                    fx["call1_ok"] if c == "dataset_stage_design" else bad_c2
                ),
                raw_data_dir=fx["raw_dir"],
                subset={"variable": "CNT", "value": "USA"},
            )
        assert (out_bad / run_outcome.OUTCOME_FILE).is_file()
        assert not (out_bad / dataset_stage.REGISTRY_FILE).exists()
        assert not (out_bad / dataset_stage.SPEC_FILE).exists()


class TestDatasetStageRefusalsAndIsolation:
    def test_forbidden_output_dirs_write_zero_files(self, tmp_path: Path) -> None:
        fx = _build_pisa_like_fixture(tmp_path)
        fake_reg_dir = tmp_path / "data_registry"
        fake_reg_dir.mkdir()
        cfg = {"paths": {"data_registry": str(fake_reg_dir), "raw_data": str(fx["raw_dir"])}}

        def noop(_c: str, _s: str, _u: str) -> str:
            raise AssertionError("must not call model on forbidden output dir")

        for bad_out in (
            fake_reg_dir / "nested_stage",
            fx["raw_dir"] / "nested_stage",
            Path(__file__).resolve().parent.parent / "runs" / "fixtures" / "nested_stage_b59",
        ):
            with pytest.raises(dataset_stage.DatasetStageStop) as exc_info:
                dataset_stage.run_dataset_stage(
                    data_files=[fx["sav_path"]],
                    doc_files=[fx["pdf_path"]],
                    dataset_name="gen_forbidden_test",
                    question="Any question",
                    stage_dir=bad_out,
                    model_caller=noop,
                    raw_data_dir=fx["raw_dir"],
                    config=cfg,
                )
            assert exc_info.value.forbidden_output is True
            assert not bad_out.exists()

    def test_plain_refusals_write_run_outcome_and_no_partial_registry(
        self, tmp_path: Path
    ) -> None:
        fx = _build_pisa_like_fixture(tmp_path)

        cases: list[tuple[str, dict[str, Any], dict[str, Any], str]] = [
            (
                "one_wave_pred",
                fx["call1_ok"],
                {
                    "can_answer": True,
                    "task_type": "prediction",
                    "outcome_variable": "ST292Q01JA",
                    "predictor_set": [{"variable": "ST004D01T"}],
                    "variable_declarations": [],
                },
                "at least two waves",
            ),
            (
                "causal_did",
                fx["call1_ok"],
                {"can_answer": True, "task_type": "causal_did", "variable_declarations": []},
                "causal_did",
            ),
            (
                "join_call1",
                {**fx["call1_ok"], "needs_join": True},
                fx["call2_psy_ok"],
                "joined",
            ),
            (
                "multi_country_call2",
                fx["call1_ok"],
                {**fx["call2_psy_ok"], "requires_multi_country": True},
                "several countries",
            ),
            (
                "pv_as_predictor_even_if_call1_omitted_pvs",
                {**fx["call1_ok"], "plausible_values": []},
                {
                    "can_answer": True,
                    "task_type": "causal_soo",
                    "treatment": {"variable": "ST004D01T"},
                    "outcome": {"variable": "ST292Q01JA"},
                    "adjustment_set": ["PV1MATH"],
                    "primary_method": "M4",
                    "comparator_method": "M1",
                    "variable_declarations": [],
                },
                "plausible-value",
            ),
            (
                "dead_var_spss_user_missing",
                fx["call1_ok"],
                {
                    **fx["call2_psy_ok"],
                    "item_columns": ["ST292Q01JA", "ST292Q02JA", "ST292Q03JA", "ANX_DEAD"],
                },
                "pct_missing >= 99%",
            ),
            (
                "tier3_weight_in_role",
                fx["call1_ok"],
                {
                    "can_answer": True,
                    "task_type": "causal_soo",
                    "treatment": {"variable": "ST004D01T"},
                    "outcome": {"variable": "ST292Q01JA"},
                    "adjustment_set": ["W_FSTUWT"],
                    "primary_method": "M4",
                    "comparator_method": "M1",
                    "variable_declarations": [],
                },
                "Tier-3",
            ),
            (
                "bad_required_design_citation",
                {
                    **fx["call1_ok"],
                    "unit_of_analysis": {
                        "value": "student",
                        "citation": {"document": "PISA_DEMO_Manual.md", "page": 2, "passage": "The target unit of analysis is the 15-year-old student nested in schools."},
                    },
                },
                fx["call2_psy_ok"],
                "unit_of_analysis",
            ),
        ]

        for label, c1, c2, expected_substr in cases:
            out_dir = tmp_path / f"refuse_{label}"
            assert not out_dir.exists()

            def _caller(name: str, _s: str, _u: str, _c1=c1, _c2=c2) -> str:
                return json.dumps(_c1 if name == "dataset_stage_design" else _c2)

            with pytest.raises(dataset_stage.DatasetStageStop, match=expected_substr):
                dataset_stage.run_dataset_stage(
                    data_files=[fx["sav_path"]],
                    doc_files=[fx["pdf_path"], fx["xlsx_path"]],
                    dataset_name=f"gen_refuse_{label}",
                    question="Test refusal case.",
                    stage_dir=out_dir,
                    model_caller=_caller,
                    raw_data_dir=fx["raw_dir"],
                    subset={"variable": "CNT", "value": "USA"},
                )
            # Valid non-existent --out MUST write run_outcome.md + run_status.json and NO registry/spec
            assert (out_dir / run_outcome.OUTCOME_FILE).is_file(), label
            assert expected_substr.lower() in (out_dir / run_outcome.OUTCOME_FILE).read_text(encoding="utf-8").lower()
            assert not (out_dir / dataset_stage.REGISTRY_FILE).exists(), label
            assert not (out_dir / dataset_stage.SPEC_FILE).exists(), label

        # Hand-written dataset name refused
        hw_out = tmp_path / "refuse_hw_name"
        with pytest.raises(dataset_stage.DatasetStageStop, match="gen_"):
            dataset_stage.run_dataset_stage(
                data_files=[fx["sav_path"]],
                doc_files=[fx["pdf_path"]],
                dataset_name="hsls09_public",
                question="Refuse hand-written name.",
                stage_dir=hw_out,
                model_caller=lambda _c, _s, _u: "{}",
                raw_data_dir=fx["raw_dir"],
            )
        assert (hw_out / run_outcome.OUTCOME_FILE).is_file()

        # Malformed model JSON refused cleanly
        bad_json_out = tmp_path / "refuse_bad_json"
        with pytest.raises(dataset_stage.DatasetStageStop, match="invalid JSON"):
            dataset_stage.run_dataset_stage(
                data_files=[fx["sav_path"]],
                doc_files=[fx["pdf_path"]],
                dataset_name="gen_bad_json_demo",
                question="Malformed JSON.",
                stage_dir=bad_json_out,
                model_caller=lambda _c, _s, _u: "{not valid json",
                raw_data_dir=fx["raw_dir"],
            )
        assert (bad_json_out / run_outcome.OUTCOME_FILE).is_file()

    def test_circular_count_without_doc_passage_is_dropped(self, tmp_path: Path) -> None:
        fx = _build_pisa_like_fixture(tmp_path)
        # Model claims replicate count=4 (true in file!) but cites a passage that does NOT state 4
        c1_circular = dict(fx["call1_ok"])
        c1_circular["replicate_weights"] = {
            "method": "BRR-FAY",
            "count": 4,
            "pattern": "W_FSTURWT{n}",
            "variables": ["W_FSTURWT1", "W_FSTURWT2", "W_FSTURWT3", "W_FSTURWT4"],
            "citation": {
                "document": "PISA_DEMO_Manual.md",
                "page": 1,
                "passage": "The final student analysis weight is W_FSTUWT.",
            },
        }
        res = dataset_stage.run_dataset_stage(
            data_files=[fx["sav_path"]],
            doc_files=[fx["pdf_path"], fx["xlsx_path"]],
            dataset_name="gen_circular_guard_demo",
            question="Test circular count guard.",
            stage_dir=tmp_path / "circ_stage",
            model_caller=lambda c, _s, _u: json.dumps(
                c1_circular if c == "dataset_stage_design" else fx["call2_psy_ok"]
            ),
            raw_data_dir=fx["raw_dir"],
            subset={"variable": "CNT", "value": "USA"},
        )
        assert any(d["claim"] == "replicate_weights" for d in res.dropped_claims)
        reg = yaml.safe_load(Path(res.registry_path).read_text(encoding="utf-8"))
        assert "documented_replicate_design" not in reg["survey_design"]

    def test_isolation_opens_no_handwritten_registry_or_skill_and_cli_roundtrip(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        fx = _build_pisa_like_fixture(tmp_path)
        opened_paths: list[str] = []
        real_open = builtins.open
        real_io_open = io.open
        real_path_open = Path.open
        real_read_sav = pyreadstat.read_sav

        def _record(target: Any) -> None:
            try:
                s = os.path.abspath(os.fspath(target))
            except TypeError:
                return
            opened_paths.append(s.replace("\\", "/"))

        def _spy_open(file, *args, **kwargs):
            _record(file)
            return real_open(file, *args, **kwargs)

        def _spy_io_open(file, *args, **kwargs):
            _record(file)
            return real_io_open(file, *args, **kwargs)

        def _spy_path_open(self, *args, **kwargs):
            _record(self)
            return real_path_open(self, *args, **kwargs)

        def _spy_read_sav(filepath, *args, **kwargs):
            _record(filepath)
            return real_read_sav(filepath, *args, **kwargs)

        script_json = tmp_path / "scripted.json"
        script_json.write_text(
            json.dumps(
                {
                    "dataset_stage_design": fx["call1_ok"],
                    "dataset_stage_question": fx["call2_psy_ok"],
                }
            ),
            encoding="utf-8",
        )

        monkeypatch.setattr(builtins, "open", _spy_open)
        monkeypatch.setattr(io, "open", _spy_io_open)
        monkeypatch.setattr(Path, "open", _spy_path_open)
        monkeypatch.setattr(pyreadstat, "read_sav", _spy_read_sav)

        out_cli = tmp_path / "cli_stage"
        rc = dataset_stage.main(
            [
                "--files", str(fx["sav_path"]),
                "--docs", str(fx["pdf_path"]), str(fx["xlsx_path"]),
                "--name", "gen_pisa_cli_demo",
                "--question", "Evaluate math anxiety reliability and gender invariance in USA.",
                "--out", str(out_cli),
                "--raw-data-dir", str(fx["raw_dir"]),
                "--subset-var", "CNT",
                "--subset-value", "USA",
                "--scripted-responses", str(script_json),
            ]
        )
        assert rc == 0
        assert not any("/data_registry/datasets/" in p for p in opened_paths), [
            p for p in opened_paths if "/data_registry/datasets/" in p
        ]
        assert not any("/skills/" in p for p in opened_paths), [
            p for p in opened_paths if "/skills/" in p
        ]

    def test_circular_count_null_unrelated_cue_and_student_unit_guards(
        self, tmp_path: Path
    ) -> None:
        fx = _build_pisa_like_fixture(tmp_path)
        # 1. count=None on replicate_weights and plausible_values MUST NEVER stamp host count!
        c1_null_counts = dict(fx["call1_ok"])
        c1_null_counts["replicate_weights"] = {
            "method": "BRR-FAY",
            "count": None,
            "pattern": "W_FSTURWT{n}",
            "variables": ["W_FSTURWT1", "W_FSTURWT2", "W_FSTURWT3", "W_FSTURWT4"],
            "citation": fx["call1_ok"]["replicate_weights"]["citation"],
        }
        c1_null_counts["plausible_values"] = [
            {
                "domain": "mathematics",
                "count": None,
                "pattern": "PV{n}MATH",
                "variables": ["PV1MATH", "PV2MATH", "PV3MATH"],
                "citation": fx["call1_ok"]["plausible_values"][0]["citation"],
            }
        ]
        res_null = dataset_stage.run_dataset_stage(
            data_files=[fx["sav_path"]],
            doc_files=[fx["pdf_path"], fx["xlsx_path"]],
            dataset_name="gen_null_count_demo",
            question="Check null count never stamps host_only reader count.",
            stage_dir=tmp_path / "null_count_stage",
            model_caller=lambda c, _s, _u: json.dumps(
                c1_null_counts if c == "dataset_stage_design" else fx["call2_psy_ok"]
            ),
            raw_data_dir=fx["raw_dir"],
            subset={"variable": "CNT", "value": "USA"},
        )
        reg_null = yaml.safe_load(Path(res_null.registry_path).read_text(encoding="utf-8"))
        assert reg_null["survey_design"]["documented_replicate_design"]["count"] is None
        rep_null = json.loads(Path(res_null.report_path).read_text(encoding="utf-8"))
        assert rep_null["verified_claims"]["plausible_values"][0]["count"] is None

        # 2. Unrelated passage mentioning a number ("2022" or "4") with no replicate/PV cue -> dropped!
        extra_doc = tmp_path / "raw_data" / "PISA_DEMO" / "unrelated.md"
        extra_doc.write_text(
            "Survey administration had 4 chapters and 3 regional offices in total.\n",
            encoding="utf-8",
        )
        c1_unrel = dict(fx["call1_ok"])
        c1_unrel["replicate_weights"] = {
            "method": "BRR-FAY",
            "count": "4",
            "pattern": "W_FSTURWT{n}",
            "variables": ["W_FSTURWT1", "W_FSTURWT2", "W_FSTURWT3", "W_FSTURWT4"],
            "citation": {
                "document": "unrelated.md",
                "page": 1,
                "passage": "Survey administration had 4 chapters and 3 regional offices in total.",
            },
        }
        c1_unrel["plausible_values"] = [
            {
                "domain": "mathematics",
                "count": 3,
                "pattern": "PV{n}MATH",
                "variables": ["PV1MATH", "PV2MATH", "PV3MATH"],
                "citation": {
                    "document": "unrelated.md",
                    "page": 1,
                    "passage": "Survey administration had 4 chapters and 3 regional offices in total.",
                },
            }
        ]
        res_unrel = dataset_stage.run_dataset_stage(
            data_files=[fx["sav_path"]],
            doc_files=[fx["pdf_path"], fx["xlsx_path"], extra_doc],
            dataset_name="gen_unrel_cue_demo",
            question="Check unrelated count passages without concept cues are dropped.",
            stage_dir=tmp_path / "unrel_cue_stage",
            model_caller=lambda c, _s, _u: json.dumps(
                c1_unrel if c == "dataset_stage_design" else fx["call2_psy_ok"]
            ),
            raw_data_dir=fx["raw_dir"],
            subset={"variable": "CNT", "value": "USA"},
        )
        dropped_names = {d["claim"] for d in res_unrel.dropped_claims}
        assert "replicate_weights" in dropped_names
        assert "plausible_values[mathematics]" in dropped_names

        # 3. unit_of_analysis="student" MUST require "student" in cited passage (not stripped as stopword)
        c1_bad_unit = dict(fx["call1_ok"])
        c1_bad_unit["unit_of_analysis"] = {
            "value": "student",
            "citation": {
                "document": "unrelated.md",
                "page": 1,
                "passage": "Survey administration had 4 chapters and 3 regional offices in total.",
            },
        }
        with pytest.raises(dataset_stage.DatasetStageStop, match="unit_of_analysis"):
            dataset_stage.run_dataset_stage(
                data_files=[fx["sav_path"]],
                doc_files=[fx["pdf_path"], fx["xlsx_path"], extra_doc],
                dataset_name="gen_bad_unit_demo",
                question="Check student unit_of_analysis requires student token.",
                stage_dir=tmp_path / "bad_unit_stage",
                model_caller=lambda c, _s, _u: json.dumps(
                    c1_bad_unit if c == "dataset_stage_design" else fx["call2_psy_ok"]
                ),
                raw_data_dir=fx["raw_dir"],
                subset={"variable": "CNT", "value": "USA"},
            )

    def test_spec_role_blind_spots_caught_for_dict_placebo_and_reverse_items(
        self, tmp_path: Path
    ) -> None:
        fx = _build_pisa_like_fixture(tmp_path)
        base_causal = {
            "can_answer": True,
            "task_type": "causal_soo",
            "treatment": {"variable": "ST004D01T", "operationalization": "1=Female, 2=Male"},
            "outcome": {"variable": "ST292Q01JA", "type": "continuous"},
            "adjustment_set": ["ST292Q02JA"],
            "primary_method": "M4",
            "comparator_method": "M1",
            "variable_declarations": [],
        }
        blind_cases = [
            ("dict_pv_adj", {**base_causal, "adjustment_set": [{"name": "PV1MATH"}]}, "plausible-value"),
            ("sens_dict_pv", {**base_causal, "sensitivity_adjustment_set": [{"name": "PV1MATH"}]}, "plausible-value"),
            ("placebo_pv", {**base_causal, "placebo_outcome": "PV1MATH"}, "plausible-value"),
            ("dict_dead_adj", {**base_causal, "adjustment_set": [{"name": "ANX_DEAD"}]}, "pct_missing >= 99%"),
            ("reverse_tier3", {**fx["call2_psy_ok"], "reverse_items": ["W_FSTUWT"]}, "Tier-3"),
            ("factor_model_pv_rhs", {**fx["call2_psy_ok"], "factor_model": "ANXMAT =~ 1*PV1MATH + ST292Q02JA + ST292Q03JA + ST292Q04JA"}, "plausible-value"),
            ("factor_model_bad_type", {**fx["call2_psy_ok"], "factor_model": 5}, "lavaan model string"),
            (
                "derived_shadowing_pv",
                {
                    **base_causal,
                    "treatment": {"variable": "PV1MATH", "operationalization": "thresholded"},
                    "derived_variables": [
                        {
                            "name": "PV1MATH",
                            "type": "binary",
                            "source_columns": ["PV1MATH"],
                            "recipe": {
                                "version": 1,
                                "kind": "threshold",
                                "operator": "ge",
                                "value": 500,
                                "missing_rule": "propagate_na",
                                "output_labels": {"0": "Low", "1": "High"},
                            },
                        }
                    ],
                },
                "shadows an existing column",
            ),
            (
                "derived_chaining",
                {
                    **base_causal,
                    "treatment": {"variable": "DERIVED_B", "operationalization": "chained"},
                    "derived_variables": [
                        {
                            "name": "DERIVED_A",
                            "type": "binary",
                            "source_columns": ["ST292Q01JA"],
                            "recipe": {
                                "version": 1,
                                "kind": "threshold",
                                "operator": "ge",
                                "value": 2,
                                "missing_rule": "propagate_na",
                                "output_labels": {"0": "Low", "1": "High"},
                            },
                        },
                        {
                            "name": "DERIVED_B",
                            "type": "binary",
                            "source_columns": ["DERIVED_A"],
                            "recipe": {
                                "version": 1,
                                "kind": "threshold",
                                "operator": "ge",
                                "value": 1,
                                "missing_rule": "propagate_na",
                                "output_labels": {"0": "Low", "1": "High"},
                            },
                        },
                    ],
                },
                "source_columns input",
            ),
        ]
        for label, c2, match_str in blind_cases:
            out_dir = tmp_path / f"blind_{label}"
            with pytest.raises(dataset_stage.DatasetStageStop, match=match_str):
                dataset_stage.run_dataset_stage(
                    data_files=[fx["sav_path"]],
                    doc_files=[fx["pdf_path"], fx["xlsx_path"]],
                    dataset_name=f"gen_blind_{label}",
                    question="Test spec role blind spot.",
                    stage_dir=out_dir,
                    model_caller=lambda c, _s, _u, _c2=c2: json.dumps(
                        fx["call1_ok"] if c == "dataset_stage_design" else _c2
                    ),
                    raw_data_dir=fx["raw_dir"],
                    subset={"variable": "CNT", "value": "USA"},
                )
            assert (out_dir / run_outcome.OUTCOME_FILE).is_file()
            assert not (out_dir / dataset_stage.REGISTRY_FILE).exists()

    def test_wrong_types_corrupt_resume_and_data_files_resume_mismatch(
        self, tmp_path: Path
    ) -> None:
        fx = _build_pisa_like_fixture(tmp_path)

        # 1. Wrong-type Call 1 / Call 2 fields -> clean DatasetStageStop + run_outcome.md (zero TypeError)
        bad_payloads = [
            ("rep_vars_int", {**fx["call1_ok"], "replicate_weights": {**fx["call1_ok"]["replicate_weights"], "variables": 80}}, fx["call2_psy_ok"]),
            ("pv_list_int", {**fx["call1_ok"], "plausible_values": 3}, fx["call2_psy_ok"]),
            ("item_cols_int", fx["call1_ok"], {**fx["call2_psy_ok"], "item_columns": 5}),
            ("group_vars_int", fx["call1_ok"], {**fx["call2_psy_ok"], "grouping_vars": 5}),
            ("rev_items_str", fx["call1_ok"], {**fx["call2_psy_ok"], "reverse_items": "ST292Q01JA"}),
        ]
        for label, c1, c2 in bad_payloads:
            out_dir = tmp_path / f"badtype_{label}"
            with pytest.raises(dataset_stage.DatasetStageStop):
                dataset_stage.run_dataset_stage(
                    data_files=[fx["sav_path"]],
                    doc_files=[fx["pdf_path"], fx["xlsx_path"]],
                    dataset_name=f"gen_bt_{label}",
                    question="Test wrong types.",
                    stage_dir=out_dir,
                    model_caller=lambda c, _s, _u, _c1=c1, _c2=c2: json.dumps(
                        _c1 if c == "dataset_stage_design" else _c2
                    ),
                    raw_data_dir=fx["raw_dir"],
                    subset={"variable": "CNT", "value": "USA"},
                )
            assert (out_dir / run_outcome.OUTCOME_FILE).is_file()

        # 2. prediction with string predictor_set normalizes cleanly (zero AttributeError)
        raw_csv = tmp_path / "raw_csv"
        cdir = raw_csv / "PCSV"
        cdir.mkdir(parents=True)
        csv_p = cdir / "panel.csv"
        pd.DataFrame(
            {"W_PRE": [1.0 + i for i in range(20)], "W_POST": [i % 2 for i in range(20)]}
        ).to_csv(csv_p, index=False)
        doc_p = cdir / "doc.md"
        doc_p.write_text("The unit of analysis is the student across waves w_pre and w_post.\n", encoding="utf-8")
        res_pred = dataset_stage.run_dataset_stage(
            data_files=[csv_p],
            doc_files=[doc_p],
            dataset_name="gen_pred_str_list",
            question="Predict W_POST from W_PRE.",
            stage_dir=tmp_path / "pred_str_stage",
            model_caller=lambda c, _s, _u: json.dumps(
                {
                    "dataset_title": {"display_name": "Pred String Demo"},
                    "primary_data_file": "PCSV/panel.csv",
                    "unit_of_analysis": {"value": "student", "citation": {"document": "doc.md", "page": 1, "passage": "The unit of analysis is the student across waves w_pre and w_post."}},
                    "waves": {"temporal_order": ["w_pre", "w_post"], "citation": {"document": "doc.md", "page": 1, "passage": "The unit of analysis is the student across waves w_pre and w_post."}},
                }
                if c == "dataset_stage_design"
                else {
                    "can_answer": True,
                    "task_type": "prediction",
                    "outcome_variable": "W_POST",
                    "outcome_type": "binary",
                    "predictor_set": ["W_PRE"],
                    "variable_declarations": [
                        {"name": "W_POST", "role": "outcome", "label": "Post", "type": "binary", "wave": "w_post", "citation": "file_declaration"},
                        {"name": "W_PRE", "role": "predictor", "label": "Pre", "type": "continuous", "wave": "w_pre", "citation": "file_declaration"},
                    ],
                }
            ),
            raw_data_dir=raw_csv,
        )
        assert res_pred.task_type == "prediction"

        # 3. Strict resume catches changed --files (S1) and corrupt report fields (M3)
        csv_alt = cdir / "panel_alt.csv"
        pd.DataFrame(
            {"W_PRE": [2.0 + i for i in range(20)], "W_POST": [i % 2 for i in range(20)]}
        ).to_csv(csv_alt, index=False)
        with pytest.raises(dataset_stage.DatasetStageStop, match="Input data files"):
            dataset_stage.run_dataset_stage(
                data_files=[csv_alt],
                doc_files=[doc_p],
                dataset_name="gen_pred_str_list",
                question="Predict W_POST from W_PRE.",
                stage_dir=tmp_path / "pred_str_stage",
                model_caller=lambda _c, _s, _u: "{}",
                raw_data_dir=raw_csv,
            )
        rep_path = tmp_path / "pred_str_stage" / dataset_stage.REPORT_FILE
        rep_data = json.loads(rep_path.read_text(encoding="utf-8"))
        rep_data["cli_subset"] = "bad_subset_string"
        rep_path.write_text(json.dumps(rep_data), encoding="utf-8")
        with pytest.raises(dataset_stage.DatasetStageStop, match="malformed 'cli_subset'"):
            dataset_stage.run_dataset_stage(
                data_files=[csv_p],
                doc_files=[doc_p],
                dataset_name="gen_pred_str_list",
                question="Predict W_POST from W_PRE.",
                stage_dir=tmp_path / "pred_str_stage",
                model_caller=lambda _c, _s, _u: "{}",
                raw_data_dir=raw_csv,
            )

    def test_spss_value_code_conflict_csv_string_missing_default_raw_and_ambiguous_file(
        self, tmp_path: Path
    ) -> None:
        fx = _build_pisa_like_fixture(tmp_path)

        # 1. S2 SPSS: value_codes=[99] conflicting with file declared missing 97..99 -> clean stop
        c2_vconflict = dict(fx["call2_psy_ok"])
        c2_vconflict["variable_declarations"] = [
            {**d, "value_codes": [99]} if d["name"] == "ST292Q01JA" else d
            for d in fx["call2_psy_ok"]["variable_declarations"]
        ]
        with pytest.raises(dataset_stage.DatasetStageStop, match="declares it as a missing"):
            dataset_stage.run_dataset_stage(
                data_files=[fx["sav_path"]],
                doc_files=[fx["pdf_path"], fx["xlsx_path"]],
                dataset_name="gen_vcode_conflict",
                question="Test SPSS value_codes vs declared missing conflict.",
                stage_dir=tmp_path / "vcode_conflict_stage",
                model_caller=lambda c, _s, _u: json.dumps(
                    fx["call1_ok"] if c == "dataset_stage_design" else c2_vconflict
                ),
                raw_data_dir=fx["raw_dir"],
                subset={"variable": "CNT", "value": "USA"},
            )

        # 2. S2 CSV: string missing_codes ("Missing") preserved -> 100% missing triggers dead-var stop
        raw_c = tmp_path / "raw_csv_miss"
        sub_c = raw_c / "CSVM"
        sub_c.mkdir(parents=True)
        cfile = sub_c / "all_missing.csv"
        pd.DataFrame(
            {"TREAT_C": [i % 2 for i in range(20)], "OUT_STR": ["Missing"] * 20, "COV_C": [1.0 + i for i in range(20)]}
        ).to_csv(cfile, index=False)
        cdoc = sub_c / "guide.md"
        cdoc.write_text("The unit of analysis is the student in a single wave.\n", encoding="utf-8")
        with pytest.raises(dataset_stage.DatasetStageStop, match="pct_missing >= 99%"):
            dataset_stage.run_dataset_stage(
                data_files=[cfile],
                doc_files=[cdoc],
                dataset_name="gen_csv_str_miss",
                question="Test CSV string missing codes.",
                stage_dir=tmp_path / "csv_str_miss_stage",
                model_caller=lambda c, _s, _u: json.dumps(
                    {
                        "dataset_title": {"display_name": "CSV Missing Demo"},
                        "primary_data_file": "CSVM/all_missing.csv",
                        "unit_of_analysis": {"value": "student", "citation": {"document": "guide.md", "page": 1, "passage": "The unit of analysis is the student in a single wave."}},
                        "waves": {"temporal_order": ["wave_1"], "citation": {"document": "guide.md", "page": 1, "passage": "The unit of analysis is the student in a single wave."}},
                    }
                    if c == "dataset_stage_design"
                    else {
                        "can_answer": True,
                        "task_type": "causal_soo",
                        "treatment": {"variable": "TREAT_C", "operationalization": "1=yes, 0=no"},
                        "outcome": {"variable": "OUT_STR", "type": "categorical"},
                        "adjustment_set": ["COV_C"],
                        "primary_method": "M4",
                        "comparator_method": "M1",
                        "variable_declarations": [
                            {"name": "TREAT_C", "role": "treatment", "label": "Treat", "type": "binary", "citation": "file_declaration"},
                            {"name": "OUT_STR", "role": "outcome", "label": "Out", "type": "categorical", "missing_codes": ["Missing"], "citation": "file_declaration"},
                            {"name": "COV_C", "role": "covariate", "label": "Cov", "type": "continuous", "citation": "file_declaration"},
                        ],
                    }
                ),
                raw_data_dir=raw_c,
            )

        # 3. S3: custom --raw-data-dir still protects default <project_root>/data/raw/ (0 bytes written)
        default_raw_out = Path(__file__).resolve().parent.parent / "data" / "raw" / "nested_b59_guard"
        with pytest.raises(dataset_stage.DatasetStageStop) as exc_s3:
            dataset_stage.run_dataset_stage(
                data_files=[fx["sav_path"]],
                doc_files=[fx["pdf_path"]],
                dataset_name="gen_default_raw_guard",
                question="Must refuse default data/raw even under custom raw_data_dir.",
                stage_dir=default_raw_out,
                model_caller=lambda _c, _s, _u: "{}",
                raw_data_dir=fx["raw_dir"],
            )
        assert exc_s3.value.forbidden_output is True
        assert not default_raw_out.exists()

        # 4. C1: Call 2 invalid subset.citation refused; C2: ambiguous primary_data_file basename refused
        c2_bad_sub_cit = {
            **fx["call2_psy_ok"],
            "subset": {
                "variable": "CNT",
                "value": "USA",
                "citation": {"document": "PISA_DEMO_Manual.md", "page": 1, "passage": "Not present anywhere in the manual."},
            },
        }
        with pytest.raises(dataset_stage.DatasetStageStop, match="Call 2 subset citation"):
            dataset_stage.run_dataset_stage(
                data_files=[fx["sav_path"]],
                doc_files=[fx["pdf_path"], fx["xlsx_path"]],
                dataset_name="gen_bad_c2_sub_cit",
                question="Test Call 2 subset citation check.",
                stage_dir=tmp_path / "bad_c2_sub_cit",
                model_caller=lambda c, _s, _u: json.dumps(
                    fx["call1_ok"] if c == "dataset_stage_design" else c2_bad_sub_cit
                ),
                raw_data_dir=fx["raw_dir"],
                subset={"variable": "CNT", "value": "USA"},
            )

        sub_dup_a = raw_c / "DUP_A"
        sub_dup_b = raw_c / "DUP_B"
        sub_dup_a.mkdir()
        sub_dup_b.mkdir()
        fa = sub_dup_a / "dup.csv"
        fb = sub_dup_b / "dup.csv"
        pd.DataFrame({"COL_X": [1, 2, 3]}).to_csv(fa, index=False)
        pd.DataFrame({"COL_X": [4, 5, 6]}).to_csv(fb, index=False)
        with pytest.raises(dataset_stage.DatasetStageStop, match="multiple input files"):
            dataset_stage.run_dataset_stage(
                data_files=[fa, fb],
                doc_files=[cdoc],
                dataset_name="gen_ambig_primary",
                question="Test ambiguous primary_data_file basename.",
                stage_dir=tmp_path / "ambig_primary",
                model_caller=lambda _c, _s, _u: json.dumps({"primary_data_file": "dup.csv"}),
                raw_data_dir=raw_c,
            )


class TestProbeCacheAndFeasibilityGenerated:
    def test_probe_cache_reads_sav_header_cleanly_and_skips_tier1_csv_cache(
        self, tmp_path: Path
    ) -> None:
        fx = _build_pisa_like_fixture(tmp_path)
        cols = probe_cache._read_header(fx["sav_path"])
        assert cols is not None
        assert "ST004D01T" in cols
        assert "W_FSTUWT" in cols
        assert not any("$FL2" in c for c in cols)

        # build_tier1_cache returns None cleanly for .sav instead of calling pd.read_csv
        reg_dir = tmp_path / "run_gen"
        reg_dir.mkdir()
        reg_payload = {
            "name": "gen_probe_sav_demo",
            "data_file": "PISA_DEMO/STU_DEMO.SAV",
            "levels": {"student": 30},
            "survey_design": {"replicate_weights": {"available": False}},
            "variables": {"outcomes": [{"name": "ST292Q01JA", "label": "Anxiety"}], "predictors": {}},
        }
        reg_bytes = yaml.safe_dump(reg_payload, sort_keys=False).encode("utf-8")
        (reg_dir / rr.REGISTRY_FILE).write_bytes(reg_bytes)
        rec = {"path": rr.REGISTRY_FILE, "sha256": rr.sha256_of(reg_bytes), "source": "test"}
        with rr.activated(reg_dir, rec):
            hdr = probe_cache.header_columns(
                "gen_probe_sav_demo",
                raw_data_dir=fx["raw_dir"],
                cache_dir=tmp_path / "cache",
            )
            assert hdr is not None and "ST292Q01JA" in hdr
            assert probe_cache.build_tier1_cache(
                "gen_probe_sav_demo",
                reg_payload,
                raw_data_dir=fx["raw_dir"],
                cache_dir=tmp_path / "cache",
            ) is None

    def test_feasibility_screens_active_generated_registry_and_derived_variables(
        self, tmp_path: Path
    ) -> None:
        run_dir = tmp_path / "gen_feas"
        run_dir.mkdir()
        reg_payload = {
            "name": "gen_feas_demo",
            "data_file": "demo.csv",
            "levels": {"student": 500},
            "temporal_order": ["wave_1"],
            "survey_design": {"replicate_weights": {"available": False}},
            "variables": {
                "outcomes": [{"name": "SCORE_OUT", "label": "Score", "type": "continuous"}],
                "predictors": {
                    "demographic": [
                        {"name": "GROUP_VAR", "label": "Group", "type": "categorical", "protected_attribute": True}
                    ]
                },
            },
            "item_banks": {
                "anx": {"items": ["ITEM_A", "ITEM_B", "ITEM_C"], "item_labels": {}}
            },
        }
        reg_bytes = yaml.safe_dump(reg_payload, sort_keys=False).encode("utf-8")
        (run_dir / rr.REGISTRY_FILE).write_bytes(reg_bytes)
        rec = {"path": rr.REGISTRY_FILE, "sha256": rr.sha256_of(reg_bytes), "source": "test"}
        with rr.activated(run_dir, rec):
            loaded_reg, loaded_path = feasibility.load_registry("gen_feas_demo")
            assert loaded_reg["name"] == "gen_feas_demo"
            assert loaded_path == str((run_dir / rr.REGISTRY_FILE).resolve())

            # One-wave prediction -> KILL
            ctx_pred = feasibility.make_context(
                {"dataset": "gen_feas_demo", "task_type": "prediction"},
                use_column_cache=False,
            )
            assert feasibility.check_dataset_task_compatibility(ctx_pred).status == feasibility.KILL

            # causal_did -> KILL
            ctx_did = feasibility.make_context(
                {"dataset": "gen_feas_demo", "task_type": "causal_did"},
                use_column_cache=False,
            )
            assert feasibility.check_dataset_task_compatibility(ctx_did).status == feasibility.KILL

            # psychometrics with item_banks -> OK
            ctx_psy = feasibility.make_context(
                {"dataset": "gen_feas_demo", "task_type": "psychometrics"},
                use_column_cache=False,
            )
            assert feasibility.check_dataset_task_compatibility(ctx_psy).status == feasibility.OK

            # spec derived_variables recognized in _constructed_names (S3)
            derived_spec = {
                "dataset": "gen_feas_demo",
                "task_type": "causal_soo",
                "treatment": {"variable": "DERIVED_TRT"},
                "outcome": {"variable": "SCORE_OUT"},
                "derived_variables": {"DERIVED_TRT": {"source_columns": ["GROUP_VAR"]}},
            }
            assert "DERIVED_TRT" in feasibility._constructed_names(derived_spec)


class TestRealPdftotextIntegration:
    def test_real_pdftotext_reads_multipage_pdf_and_pops_trailing_formfeed(
        self, tmp_path: Path
    ) -> None:
        """Exercises real pdftotext subprocess on a generated multi-page PDF."""
        pdf = _write_minimal_pdf(
            tmp_path / "real_manual.pdf",
            [
                ["Page one describes repli-", "cate weights and student sampling with 80 weights."],
                ["Page two defines the Fay factor as 0.50 with Var(theta) = 0.25."],
            ],
        )
        corpus = dataset_docs.load_documents([pdf])
        doc = corpus.documents[0]
        assert doc.kind == "pdf"
        assert doc.num_pages == 2
        ok_p1 = dataset_docs.verify_passage(
            corpus,
            {
                "document": "real_manual.pdf",
                "page": 1,
                "passage": "Page one describes replicate weights and student sampling with 80 weights.",
            },
            required_count_tokens=[80],
        )
        assert ok_p1.ok, ok_p1.reason
        ok_p2 = dataset_docs.verify_passage(
            corpus,
            {
                "document": "real_manual.pdf",
                "page": 2,
                "passage": "Page two defines the Fay factor as 0.50 with Var(theta) = 0.25.",
            },
            required_tokens=["0.5"],
        )
        assert ok_p2.ok, ok_p2.reason
