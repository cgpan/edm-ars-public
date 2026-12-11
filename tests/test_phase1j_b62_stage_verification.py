"""Phase 1j Batch 62 fork-free tests for dataset_stage and dataset_docs verification repairs (B62-1..B62-7)."""
from __future__ import annotations

import json
import zipfile
from pathlib import Path
from typing import Any

import pytest

from src import dataset_docs, dataset_stage


def _write_minimal_xlsx(path: Path, sheets: dict[str, list[list[str]]]) -> None:
    """Create a minimal valid OOXML .xlsx file using Python stdlib zipfile only."""
    shared: list[str] = []
    str_idx: dict[str, int] = {}

    def _idx(val: str) -> int:
        if val not in str_idx:
            str_idx[val] = len(shared)
            shared.append(val)
        return str_idx[val]

    sheet_xmls: dict[str, str] = {}
    for s_idx, (sname, rows) in enumerate(sheets.items(), start=1):
        row_parts: list[str] = []
        for r_i, row in enumerate(rows, start=1):
            cell_parts: list[str] = []
            for c_i, cell in enumerate(row):
                col_letter = chr(ord("A") + c_i)
                s_pos = _idx(str(cell))
                cell_parts.append(f'<c r="{col_letter}{r_i}" t="s"><v>{s_pos}</v></c>')
            row_parts.append(f'<row r="{r_i}">{"".join(cell_parts)}</row>')
        sheet_xmls[f"xl/worksheets/sheet{s_idx}.xml"] = (
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
            f'<sheetData>{"".join(row_parts)}</sheetData></worksheet>'
        )

    def _esc(s: str) -> str:
        return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")

    sst_items = "".join(f"<si><t>{_esc(s)}</t></si>" for s in shared)
    sst_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<sst xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
        f'count="{len(shared)}" uniqueCount="{len(shared)}">{sst_items}</sst>'
    )
    wb_sheets = "".join(
        f'<sheet name="{_esc(sname)}" sheetId="{i}" r:id="rId{i}"/>'
        for i, sname in enumerate(sheets.keys(), start=1)
    )
    wb_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
        f"<sheets>{wb_sheets}</sheets></workbook>"
    )
    rels_items = "".join(
        f'<Relationship Id="rId{i}" '
        'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" '
        f'Target="worksheets/sheet{i}.xml"/>'
        for i in range(1, len(sheets) + 1)
    )
    rels_items += (
        f'<Relationship Id="rId{len(sheets) + 1}" '
        'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/sharedStrings" '
        'Target="sharedStrings.xml"/>'
    )
    wb_rels_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        f"{rels_items}</Relationships>"
    )
    root_rels_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" '
        'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" '
        'Target="xl/workbook.xml"/></Relationships>'
    )
    content_types = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="xml" ContentType="application/xml"/>'
        '<Override PartName="/xl/workbook.xml" '
        'ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>'
        '<Override PartName="/xl/sharedStrings.xml" '
        'ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sharedStrings+xml"/>'
        + "".join(
            f'<Override PartName="/xl/worksheets/sheet{i}.xml" '
            'ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>'
            for i in range(1, len(sheets) + 1)
        )
        + "</Types>"
    )
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("[Content_Types].xml", content_types)
        zf.writestr("_rels/.rels", root_rels_xml)
        zf.writestr("xl/workbook.xml", wb_xml)
        zf.writestr("xl/_rels/workbook.xml.rels", wb_rels_xml)
        zf.writestr("xl/sharedStrings.xml", sst_xml)
        for name, xml_body in sheet_xmls.items():
            zf.writestr(name, xml_body)


def _mock_sav_reader_output(raw_dir: Path, extra_vars: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    sav_path = raw_dir / "PISA_DEMO" / "STU_DEMO.SAV"
    sav_path.parent.mkdir(parents=True, exist_ok=True)
    sav_path.write_bytes(b"SAV_PLACEHOLDER")
    rep_members = [f"W_FSTURWT{i}" for i in range(1, 81)]
    pv_members = [f"PV{i}MATH" for i in range(1, 11)]
    base_vars: list[dict[str, Any]] = [
        {"name": "CNT", "type": "string", "label": "Country code", "measure": "nominal"},
        {"name": "CNTSTUID", "type": "numeric", "label": "Student ID", "measure": "nominal"},
        {"name": "CNTSCHID", "type": "numeric", "label": "School ID", "measure": "nominal"},
        {"name": "W_FSTUWT", "type": "numeric", "label": "Final student weight", "measure": "scale"},
        {"name": "JKZONE", "type": "numeric", "label": "Jackknife zone", "measure": "nominal"},
        {"name": "JKREP", "type": "numeric", "label": "Jackknife replicate code", "measure": "nominal"},
    ]
    for m in rep_members:
        base_vars.append({"name": m, "type": "numeric", "label": f"Replicate weight {m}", "measure": "scale"})
    for m in pv_members:
        base_vars.append({"name": m, "type": "numeric", "label": f"Plausible value {m}", "measure": "scale"})
    if extra_vars:
        base_vars.extend(extra_vars)
    return {
        "files": [
            {
                "path": str(sav_path),
                "read": True,
                "read_error": None,
                "kind": "sav",
                "variables": base_vars,
                "candidates": {
                    "identifiers": [
                        {"name": "CNTSTUID", "role": "record_id"},
                        {"name": "CNTSCHID", "role": "cluster_id"},
                    ],
                    "weights": [{"name": "W_FSTUWT"}],
                    "replicate_sets": [
                        {
                            "pattern": "W_FSTURWT{n}",
                            "members": rep_members,
                            "n_members": {"host_only": True, "value": 80},
                        }
                    ],
                    "jackknife_pairs": [{"zone": "JKZONE", "replicate_code": "JKREP"}],
                    "plausible_value_sets": [
                        {
                            "pattern": "PV{n}MATH",
                            "members": pv_members,
                            "n_members": {"host_only": True, "value": 10},
                        }
                    ],
                },
            }
        ]
    }


def _base_call1(doc_name: str = "TR.md") -> dict[str, Any]:
    return {
        "primary_data_file": "PISA_DEMO/STU_DEMO.SAV",
        "needs_join": False,
        "needs_multi_country": False,
        "dataset_title": {"display_name": "Demo Survey", "full_name": "Demo Student Survey"},
        "source_citation": "Demo Technical Report (2025).",
        "unit_of_analysis": {
            "value": "student respondent",
            "citation": {
                "document": doc_name,
                "page": 1,
                "passage": (
                    "Includes one records per respondent 1 that met the international "
                    "target population definition and passed adjudication."
                ),
            },
        },
        "waves": {
            "temporal_order": ["Wave 2022"],
            "citation": {
                "document": doc_name,
                "page": 1,
                "passage": "The 2022 main survey wave collected student responses in one cycle.",
            },
        },
    }


def test_b62_1_unit_of_analysis_respondent_plural_and_modifier_guards(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    reader = _mock_sav_reader_output(raw_dir)
    doc_path = tmp_path / "TR.md"
    doc_path.write_text(
        "Student files\n"
        "Includes one records per respondent 1 that met the international "
        "target population definition and passed adjudication.\n"
        "The 2022 main survey wave collected student responses in one cycle.\n"
        "Target population: sampled eighth-grade students enrolled in public schools.\n"
        "Administrative structure: 4 chapters and 3 regional offices.\n",
        encoding="utf-8",
    )
    corpus = dataset_docs.load_documents([doc_path], base_dir=tmp_path)

    # 1. Exact Round 114 failure case: "student respondent" citing bullet with "respondent" only -> PASS
    c1_resp = _base_call1("TR.md")
    res_resp = dataset_stage.verify_design_claims(c1_resp, reader, corpus, raw_data_dir=raw_dir)
    assert res_resp["unit_of_analysis"] == "student respondent"
    assert res_resp["verified_claims"]["unit_of_analysis"]["citation_check"]["ok"] is True

    # 2. Singular/plural & modifier stripping: "15-year-old eighth-grade student" matches plural "students"
    c1_plural = _base_call1("TR.md")
    c1_plural["unit_of_analysis"] = {
        "value": "15-year-old eighth-grade student",
        "citation": {
            "document": "TR.md",
            "page": 1,
            "passage": "Target population: sampled eighth-grade students enrolled in public schools.",
        },
    }
    res_pl = dataset_stage.verify_design_claims(c1_plural, reader, corpus, raw_data_dir=raw_dir)
    assert res_pl["verified_claims"]["unit_of_analysis"]["citation_check"]["ok"] is True

    # 3. Anti-spoofing modifier guard: "sampled eighth-grade teacher" MUST FAIL on "sampled eighth-grade students"
    c1_spoof = _base_call1("TR.md")
    c1_spoof["unit_of_analysis"] = {
        "value": "sampled eighth-grade teacher",
        "citation": {
            "document": "TR.md",
            "page": 1,
            "passage": "Target population: sampled eighth-grade students enrolled in public schools.",
        },
    }
    with pytest.raises(dataset_stage.DatasetStageStop, match="unit_of_analysis"):
        dataset_stage.verify_design_claims(c1_spoof, reader, corpus, raw_data_dir=raw_dir)

    # 4. Morphology safety (S1): "eighth grader" keeps "grader"/"graders" (does NOT match "eighth-grade students")
    c1_grader = _base_call1("TR.md")
    c1_grader["unit_of_analysis"] = {
        "value": "eighth grader",
        "citation": {
            "document": "TR.md",
            "page": 1,
            "passage": "Target population: sampled eighth-grade teachers in public schools.",
        },
    }
    doc_grader = tmp_path / "TR_grader.md"
    doc_grader.write_text(
        "Target population: sampled eighth-grade teachers in public schools.\n"
        "The 2022 main survey wave collected student responses in one cycle.\n",
        encoding="utf-8",
    )
    corpus_g = dataset_docs.load_documents([doc_grader], base_dir=tmp_path)
    with pytest.raises(dataset_stage.DatasetStageStop, match="unit_of_analysis"):
        dataset_stage.verify_design_claims(c1_grader, reader, corpus_g, raw_data_dir=raw_dir)

    # 5. Morphology unit forms check (S1, C2): "class" <-> "classes" (no "clas"), "status" no "statu"
    forms_class = dataset_stage._expand_unit_token_forms(["class"])
    assert "class" in forms_class and "classes" in forms_class and "clas" not in forms_class
    forms_classes = dataset_stage._expand_unit_token_forms(["classes"])
    assert "class" in forms_classes and "clas" not in forms_classes
    assert "statu" not in dataset_stage._expand_unit_token_forms(["status"])

    # 6. Empty unit noun fail-closed guard (S1)
    c1_empty = _base_call1("TR.md")
    c1_empty["unit_of_analysis"] = {
        "value": "15",
        "citation": {
            "document": "TR.md",
            "page": 1,
            "passage": "The 2022 main survey wave collected student responses in one cycle.",
        },
    }
    with pytest.raises(dataset_stage.DatasetStageStop, match="unit_of_analysis"):
        dataset_stage.verify_design_claims(c1_empty, reader, corpus, raw_data_dir=raw_dir)

    # 7. _CALL1_SYSTEM_PROMPT Rule 2 explicitly documents unit_of_analysis token requirement
    assert "unit_of_analysis" in dataset_stage._CALL1_SYSTEM_PROMPT.split("CRITICAL VERIFICATION RULES:")[1]


def test_b62_2_cli_subset_verbatim_value_row_drops_citation_but_fabricated_stops(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    raw_dir = tmp_path / "raw"
    extra = [
        {"name": "ITEM_A", "type": "numeric", "label": "Item A", "measure": "ordinal"},
        {"name": "ITEM_B", "type": "numeric", "label": "Item B", "measure": "ordinal"},
        {"name": "ITEM_C", "type": "numeric", "label": "Item C", "measure": "ordinal"},
    ]
    reader = _mock_sav_reader_output(raw_dir, extra_vars=extra)
    doc_path = tmp_path / "TR.md"
    doc_path.write_text(
        "Includes one records per respondent 1 that met the international target population definition and passed adjudication.\n"
        "The 2022 main survey wave collected student responses in one cycle.\n"
        "Value row in codebook: USA United States 4552 sampled respondents.\n",
        encoding="utf-8",
    )
    corpus = dataset_docs.load_documents([doc_path], base_dir=tmp_path)

    # Call 1 cites verbatim value row ("USA United States...") lacking column token "CNT" while cli_subset is given -> drops citation, keeps subset!
    c1 = _base_call1("TR.md")
    c1["subset"] = {
        "variable": "CNT",
        "value": "USA",
        "citation": {
            "document": "TR.md",
            "page": 1,
            "passage": "Value row in codebook: USA United States 4552 sampled respondents.",
        },
    }
    design = dataset_stage.verify_design_claims(
        c1, reader, corpus, raw_data_dir=raw_dir, cli_subset={"variable": "CNT", "value": "USA"}
    )
    assert design["verified_claims"]["subset"] == {"variable": "CNT", "value": "USA"}
    assert any(d["claim"] == "subset.citation" for d in design["dropped_claims"])

    # Same in Call 1 WITHOUT cli_subset -> MUST still raise DatasetStageStop!
    with pytest.raises(dataset_stage.DatasetStageStop, match="Required subset citation failed"):
        dataset_stage.verify_design_claims(c1, reader, corpus, raw_data_dir=raw_dir, cli_subset=None)

    # S2: Call 1 WITH cli_subset + fabricated passage MUST still raise DatasetStageStop!
    c1_fab = _base_call1("TR.md")
    c1_fab["subset"] = {
        "variable": "CNT",
        "value": "USA",
        "citation": {"document": "TR.md", "page": 1, "passage": "Not present anywhere in the manual."},
    }
    with pytest.raises(dataset_stage.DatasetStageStop, match="Required subset citation failed"):
        dataset_stage.verify_design_claims(
            c1_fab, reader, corpus, raw_data_dir=raw_dir, cli_subset={"variable": "CNT", "value": "USA"}
        )

    # Call 2 with cli_subset and verbatim value-row subset.citation -> drops into dropped_var_citations, does NOT stop!
    monkeypatch.setattr(
        dataset_stage,
        "_measure_host_subset_and_missing",
        lambda *a, **kw: (500, {"ITEM_A": 1.0, "ITEM_B": 1.0, "ITEM_C": 1.0}),
    )
    call2_verbatim = {
        "can_answer": True,
        "task_type": "psychometrics",
        "subset": {
            "variable": "CNT",
            "value": "USA",
            "citation": {
                "document": "TR.md",
                "page": 1,
                "passage": "Value row in codebook: USA United States 4552 sampled respondents.",
            },
        },
        "spec": {
            "research_question": "Assess reliability of the demo scale.",
            "scale_name": "Demo Scale",
            "construct_type": "reflective",
            "factor_structure": "1-factor",
            "item_columns": ["ITEM_A", "ITEM_B", "ITEM_C"],
            "factor_model": "DEMOSCALE =~ ITEM_A + ITEM_B + ITEM_C",
            "grouping_vars": [],
            "method_battery": ["P1", "P3"],
            "response_labels": {"Agree": 1, "Disagree": 2},
        },
        "variable_declarations": [
            {"name": "ITEM_A", "label": "Item A", "type": "ordinal", "value_codes": [1, 2], "citation": "file_declaration"},
            {"name": "ITEM_B", "label": "Item B", "type": "ordinal", "value_codes": [1, 2], "citation": "file_declaration"},
            {"name": "ITEM_C", "label": "Item C", "type": "ordinal", "value_codes": [1, 2], "citation": "file_declaration"},
        ],
    }
    reg, spec_out, n_rows, _, dropped_c2 = dataset_stage._build_spec_and_registry(
        dataset_name="gen_demo_scale",
        question="Assess reliability of the demo scale.",
        call2=call2_verbatim,
        design=design,
        corpus=corpus,
        cli_subset={"variable": "CNT", "value": "USA"},
        raw_data_dir=raw_dir,
    )
    assert reg["subset"] == {"variable": "CNT", "value": "USA"}
    assert any(d["claim"] == "call2.subset.citation" for d in dropped_c2)

    # M1 Option A: Fabricated Call 2 passage MUST still raise DatasetStageStop even when cli_subset is given!
    call2_fab = dict(call2_verbatim)
    call2_fab["subset"] = {
        "variable": "CNT",
        "value": "USA",
        "citation": {"document": "TR.md", "page": 1, "passage": "Not present anywhere in the manual."},
    }
    with pytest.raises(dataset_stage.DatasetStageStop, match="Call 2 subset citation"):
        dataset_stage._build_spec_and_registry(
            dataset_name="gen_demo_scale",
            question="Assess reliability of the demo scale.",
            call2=call2_fab,
            design=design,
            corpus=corpus,
            cli_subset={"variable": "CNT", "value": "USA"},
            raw_data_dir=raw_dir,
        )

    # S2: Call 2 with cli_subset=None and Call 1 subset lacking citation_check MUST raise DatasetStageStop on value-row citation!
    c1_no_cit = _base_call1("TR.md")
    c1_no_cit["subset"] = {"variable": "CNT", "value": "USA"}
    design_unverified_sub = dataset_stage.verify_design_claims(
        c1_no_cit, reader, corpus, raw_data_dir=raw_dir, cli_subset=None
    )
    assert "citation_check" not in design_unverified_sub["verified_claims"]["subset"]
    with pytest.raises(dataset_stage.DatasetStageStop, match="Call 2 subset citation"):
        dataset_stage._build_spec_and_registry(
            dataset_name="gen_demo_scale",
            question="Assess reliability of the demo scale.",
            call2=call2_verbatim,
            design=design_unverified_sub,
            corpus=corpus,
            cli_subset=None,
            raw_data_dir=raw_dir,
        )


def test_b62_3_and_4_timss_jrr_and_pisa_factor_partial_drop(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    reader = _mock_sav_reader_output(raw_dir)
    doc_path = tmp_path / "TR.md"
    doc_path.write_text(
        "Includes one records per respondent 1 that met the international target population definition and passed adjudication.\n"
        "The 2022 main survey wave collected student responses in one cycle.\n"
        "Codebook row: W_FSTURWT80 FINAL TRIMMED STUDENT REPLICATE BRR-FAY WEIGHTS 80 NUM.\n"
        "TIMSS jackknife sampling zones and replicate codes are stored in JKZONE and JKREP.\n",
        encoding="utf-8",
    )
    corpus = dataset_docs.load_documents([doc_path], base_dir=tmp_path)

    # 1. Prompt schema checks (B62-3, B62-4, S4)
    rules_sec = dataset_stage._CALL1_SYSTEM_PROMPT.split("CRITICAL VERIFICATION RULES:")[1]
    assert "zone_variable" in rules_sec
    assert "replicate_code_variable" in rules_sec
    assert "factor" in rules_sec

    # 2. PISA BRR set citing end-member W_FSTURWT80 + 80 while populating unverified factor="0.5":
    #    retains 80-replicate BRR-FAY design with factor=None and records replicate_weights.factor in dropped_claims!
    c1_brr = _base_call1("TR.md")
    c1_brr["replicate_weights"] = {
        "method": "BRR-FAY",
        "count": 80,
        "factor": "0.5",
        "pattern": "W_FSTURWT{n}",
        "variables": [f"W_FSTURWT{i}" for i in range(1, 81)],
        "citation": {
            "document": "TR.md",
            "page": 1,
            "passage": "Codebook row: W_FSTURWT80 FINAL TRIMMED STUDENT REPLICATE BRR-FAY WEIGHTS 80 NUM.",
        },
    }
    res_brr = dataset_stage.verify_design_claims(c1_brr, reader, corpus, raw_data_dir=raw_dir)
    rep_doc = res_brr["documented_replicate_design"]
    assert rep_doc is not None
    assert rep_doc["kind"] == "replicate_set"
    assert rep_doc["count"] == 80
    assert rep_doc["factor"] is None
    assert res_brr["verified_claims"]["replicate_weights"]["citation_check"]["ok"] is True
    assert any(d["claim"] == "replicate_weights.factor" for d in res_brr["dropped_claims"])

    # 3. TIMSS JRR pair citing JKZONE + JKREP in User Guide while also populating count=250 from another chapter (S3):
    #    retains verified jackknife_pair with count=None and drops replicate_weights.count!
    c1_jrr = _base_call1("TR.md")
    c1_jrr["replicate_weights"] = {
        "method": "JRR",
        "zone_variable": "JKZONE",
        "replicate_code_variable": "JKREP",
        "count": 250,
        "factor": "0.5",
        "citation": {
            "document": "TR.md",
            "page": 1,
            "passage": "TIMSS jackknife sampling zones and replicate codes are stored in JKZONE and JKREP.",
        },
    }
    res_jrr = dataset_stage.verify_design_claims(c1_jrr, reader, corpus, raw_data_dir=raw_dir)
    jrr_doc = res_jrr["documented_replicate_design"]
    assert jrr_doc is not None
    assert jrr_doc["kind"] == "jackknife_pair"
    assert jrr_doc["zone_variable"] == "JKZONE"
    assert jrr_doc["replicate_code_variable"] == "JKREP"
    assert jrr_doc["count"] is None
    assert jrr_doc["factor"] is None
    dropped_by_claim = {d["claim"]: d["reason"] for d in res_jrr["dropped_claims"]}
    assert "replicate_weights.count" in dropped_by_claim
    assert "replicate_weights.factor" in dropped_by_claim
    assert "250" in dropped_by_claim["replicate_weights.count"]
    assert "0.5" in dropped_by_claim["replicate_weights.factor"]

    # 4. S1: TIMSS JRR pair where factor="0.5" IS in passage while count=250 is absent -> retains factor="0.5", drops only count!
    doc_jrr_f = tmp_path / "TR_jrr_f.md"
    doc_jrr_f.write_text(
        "Includes one records per respondent 1 that met the international target population definition and passed adjudication.\n"
        "The 2022 main survey wave collected student responses in one cycle.\n"
        "TIMSS jackknife zones JKZONE and JKREP use variance factor 0.5 in replication.\n",
        encoding="utf-8",
    )
    corpus_jf = dataset_docs.load_documents([doc_jrr_f], base_dir=tmp_path)
    c1_jrr_f = _base_call1("TR_jrr_f.md")
    c1_jrr_f["replicate_weights"] = {
        "method": "JRR",
        "zone_variable": "JKZONE",
        "replicate_code_variable": "JKREP",
        "count": 250,
        "factor": "0.5",
        "citation": {
            "document": "TR_jrr_f.md",
            "page": 1,
            "passage": "TIMSS jackknife zones JKZONE and JKREP use variance factor 0.5 in replication.",
        },
    }
    res_jf = dataset_stage.verify_design_claims(c1_jrr_f, reader, corpus_jf, raw_data_dir=raw_dir)
    assert res_jf["documented_replicate_design"]["count"] is None
    assert res_jf["documented_replicate_design"]["factor"] == "0.5"
    assert [d["claim"] for d in res_jf["dropped_claims"]] == ["replicate_weights.count"]


def test_b62_5_call1_excerpt_budgets_preserve_pv_and_missing_codebook_rows(tmp_path: Path) -> None:
    # Build 16 distinct topic-specific PDF pages so prose retrieval yields >13 unique pages before .xlsx
    topic_pages = (
        [f"Page {p}: target population respondent student files cross-sectional wave." for p in range(1, 5)]
        + [f"Page {p}: merged to the school school id student id cluster CNTSTUID." for p in range(5, 8)]
        + [f"Page {p}: sampling weight replicate weights fay jackknife W_FSTUWT." for p in range(8, 12)]
        + [f"Page {p}: plausible values are produced plausible values PV1MATH." for p in range(12, 15)]
        + [f"Page {p}: country identifier CNT subset definition." for p in range(15, 17)]
    )
    pages_txt = "\f".join(topic_pages)
    prose_doc = dataset_docs.LoadedDocument(
        path="TR.pdf",
        name="TR.pdf",
        rel_name="PISA/TR.pdf",
        kind="pdf",
        sha256="a" * 64,
        units=tuple(
            dataset_docs.DocUnit(
                kind="page",
                index=idx,
                locator=idx,
                text=pg,
                normalized=dataset_docs.normalize_passage_text(pg),
            )
            for idx, pg in enumerate(pages_txt.split("\f"), start=1)
        ),
    )
    xlsx_path = tmp_path / "CB.xlsx"
    rows: list[list[str]] = []
    probe_vars = [
        "CNT",
        "CNTSTUID",
        "CNTSCHID",
        "SCHID_ALT",
        "W_FSTUWT",
        "SENWT",
        "W_FSTURWT1",
        "W_FSTURWT80",
        "PV1MATH",
        "PV10MATH",
    ]
    for r_i, v in enumerate(probe_vars):
        rows.append([v, f"Variable description for {v}"])
        for pad_i in range(12):
            rows.append([f"PAD_{r_i}_{pad_i}", f"Codebook value metadata entry {r_i} {pad_i} for survey documentation"])
    rows.append([".V/9999995", "Valid Skip / Not Applicable missing convention row"])
    _write_minimal_xlsx(xlsx_path, {"STU_DEMO": rows})
    xlsx_loaded = dataset_docs.load_documents([xlsx_path], base_dir=tmp_path).documents[0]
    corpus = dataset_docs.DocumentCorpus(documents=(prose_doc, xlsx_loaded))

    sanitized_reader = {
        "files": [
            {
                "path": "PISA/STU_DEMO.SAV",
                "candidates": {
                    "identifiers": [{"name": "CNTSTUID"}, {"name": "CNTSCHID"}, {"name": "SCHID_ALT"}],
                    "weights": [{"name": "W_FSTUWT"}, {"name": "SENWT"}],
                    "replicate_sets": [{"members": ["W_FSTURWT1", "W_FSTURWT80"]}],
                    "plausible_value_sets": [{"members": ["PV1MATH", "PV2MATH", "PV10MATH"]}],
                },
            }
        ]
    }
    excerpts = dataset_stage._retrieve_call1_excerpts(
        corpus, sanitized_reader, cli_subset={"variable": "CNT", "value": "USA"}
    )
    joined_xlsx = "\n".join(e["excerpt"] for e in excerpts if e.get("sheet") == "STU_DEMO")
    assert "PV1MATH" in joined_xlsx
    assert "PV10MATH" in joined_xlsx
    assert "Valid Skip" in joined_xlsx


def test_b62_6_call2_derived_srcs_prompt_rules_and_family_diverse_xlsx_probes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 6b: _CALL2_SYSTEM_PROMPT explicitly states sheet vs page and file_declaration fallback
    assert "sheet" in dataset_stage._CALL2_SYSTEM_PROMPT
    assert "file_declaration" in dataset_stage._CALL2_SYSTEM_PROMPT
    assert "12 to 1200" in dataset_stage._CALL2_SYSTEM_PROMPT or "12-1200" in dataset_stage._CALL2_SYSTEM_PROMPT

    # 6c (S2, M1): _retrieve_call2_excerpts probes distinct TIMSS/PISA families across catalog[:24] (Pass 1 + Pass 2, excluding >24 tail)
    xlsx_path = tmp_path / "TIMSS_CB.xlsx"
    scale_items = [f"BSBM19{ch}" for ch in "ABCDEFGHIJK"]  # 11 items sharing family BSBM19
    other_items = [f"BSBM20{ch}" for ch in "ABCDEFGHIJ"]   # 10 items sharing family BSBM20
    other_vars = ["BSBG01", "BSBG04", "BSBG07"]            # total 11 + 10 + 3 = 24 entries in catalog[:24]
    tail_vars = [f"TAIL{i:02d}" for i in range(1, 11)]     # indices 24..33 (score == 0 padding tail)
    all_cat_vars = scale_items + other_items + other_vars + tail_vars
    rows: list[list[str]] = []
    for r_i, v in enumerate(all_cat_vars):
        rows.append([v, f"Label for {v}"])
        for pad_i in range(12):
            rows.append([f"META_{r_i}_{pad_i}", f"Scale response category metadata {r_i} {pad_i} in questionnaire"])
    _write_minimal_xlsx(xlsx_path, {"BSG": rows})
    corpus = dataset_docs.load_documents([xlsx_path], base_dir=tmp_path)
    catalog = [{"name": v} for v in all_cat_vars]
    c2_excerpts = dataset_stage._retrieve_call2_excerpts(
        corpus,
        {"files": [{"path": "TIMSS/BSG.SAV"}]},
        ["mathematics", "confidence", "gender"],
        catalog,
    )
    joined_c2 = "\n".join(e["excerpt"] for e in c2_excerpts)
    assert "BSBM19A" in joined_c2
    assert "BSBM19B" in joined_c2
    assert "BSBG01" in joined_c2
    assert "BSBG04" in joined_c2
    assert "BSBG07" in joined_c2
    assert "TAIL01" not in joined_c2

    # 6a: derived_variables[dname].codebook citing srcs[1] (without srcs[0]) verifies via required_any_tokens=srcs
    raw_dir = tmp_path / "raw"
    extra = [
        {"name": "ITEM_A", "type": "numeric", "label": "Item A", "measure": "ordinal"},
        {"name": "ITEM_B", "type": "numeric", "label": "Item B", "measure": "ordinal"},
        {"name": "ITEM_C", "type": "numeric", "label": "Item C", "measure": "ordinal"},
        {"name": "PAR_ED_M", "type": "numeric", "label": "Mother education", "measure": "ordinal"},
        {"name": "PAR_ED_F", "type": "numeric", "label": "Father education", "measure": "ordinal"},
    ]
    reader = _mock_sav_reader_output(raw_dir, extra_vars=extra)
    doc_path = tmp_path / "TR_c2.md"
    doc_path.write_text(
        "Includes one records per respondent 1 that met the international target population definition and passed adjudication.\n"
        "The 2022 main survey wave collected student responses in one cycle.\n"
        "Parental education is recorded on PAR_ED_F for father highest schooling.\n",
        encoding="utf-8",
    )
    corpus_c2 = dataset_docs.load_documents([doc_path], base_dir=tmp_path)
    design = dataset_stage.verify_design_claims(_base_call1("TR_c2.md"), reader, corpus_c2, raw_data_dir=raw_dir)
    monkeypatch.setattr(
        dataset_stage,
        "_measure_host_subset_and_missing",
        lambda *a, **kw: (500, {v["name"]: 1.0 for v in extra}),
    )
    call2 = {
        "can_answer": True,
        "task_type": "psychometrics",
        "spec": {
            "research_question": "Assess invariance of demo scale by high parental education.",
            "scale_name": "Demo Scale",
            "construct_type": "reflective",
            "factor_structure": "1-factor",
            "item_columns": ["ITEM_A", "ITEM_B", "ITEM_C"],
            "factor_model": "DEMOSCALE =~ ITEM_A + ITEM_B + ITEM_C",
            "grouping_vars": ["HIGH_PAR_ED"],
            "method_battery": ["P1", "P3", "P6"],
            "response_labels": {"Agree": 1, "Disagree": 2},
            "derived_variables": [
                {
                    "name": "HIGH_PAR_ED",
                    "source_columns": ["PAR_ED_M", "PAR_ED_F"],
                    "definition": "Indicator of college-educated parent",
                    "codebook": {
                        "document": "TR_c2.md",
                        "page": 1,
                        "passage": "Parental education is recorded on PAR_ED_F for father highest schooling.",
                    },
                }
            ],
        },
        "variable_declarations": [
            {"name": "ITEM_A", "label": "Item A", "type": "ordinal", "value_codes": [1, 2], "citation": "file_declaration"},
            {"name": "ITEM_B", "label": "Item B", "type": "ordinal", "value_codes": [1, 2], "citation": "file_declaration"},
            {"name": "ITEM_C", "label": "Item C", "type": "ordinal", "value_codes": [1, 2], "citation": "file_declaration"},
            {"name": "PAR_ED_M", "label": "Mother ed", "type": "ordinal", "value_codes": [1, 2], "citation": "file_declaration"},
            {"name": "PAR_ED_F", "label": "Father ed", "type": "ordinal", "value_codes": [1, 2], "citation": "file_declaration"},
        ],
    }
    reg, _, _, _, dropped_c2 = dataset_stage._build_spec_and_registry(
        dataset_name="gen_demo_derived",
        question="Assess invariance of demo scale by high parental education.",
        call2=call2,
        design=design,
        corpus=corpus_c2,
        cli_subset=None,
        raw_data_dir=raw_dir,
    )
    assert reg["derived_variables"]["HIGH_PAR_ED"]["codebook"] == {"source": "TR_c2.md", "locator": 1}
    assert not any(d["claim"] == "derived_variables[HIGH_PAR_ED].codebook" for d in dropped_c2)


def test_b62_7_pdf_line_wrap_hyphenation_fallback_preserves_tokens_and_compound_numbers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pdf_path = tmp_path / "Manual.pdf"
    pdf_path.write_bytes(b"%PDF-FAKE")
    fake_pdf_text = (
        "This cross-\nsectional public\u2010\nuse file uses Fay-\nmodified BRR-\nFAY "
        "repli-\ncate weights across twenty-\neight strata for each student-\nrespondent.\f"
    )
    monkeypatch.setattr(dataset_docs, "_run_pdftotext", lambda _p: fake_pdf_text)
    corpus = dataset_docs.load_documents([pdf_path], base_dir=tmp_path)

    # 1. LLM unwraps '\n' -> '-' ("cross-sectional public-use file uses Fay-modified BRR-FAY repli-cate weights..."):
    #    passes verbatim check AND matches both compound-constituent tokens ("fay", "BRR-FAY", "respondent") via norm_passage
    #    AND wrapped single-word token ("replicate") via folded_passage (M2, S2)!
    unwrapped_cit = {
        "document": "Manual.pdf",
        "page": 1,
        "passage": (
            "This cross-sectional public-use file uses Fay-modified BRR-FAY "
            "repli-cate weights across twenty-eight strata for each student-respondent."
        ),
    }
    chk_ok = dataset_docs.verify_passage(
        corpus,
        unwrapped_cit,
        required_tokens=["BRR-FAY", "fay", "replicate"],
        required_any_tokens=["respondent"],
    )
    assert chk_ok.ok is True, chk_ok.reason

    # 2. Compound number guard (M2): "twenty-eight" MUST NOT spoof required_count_tokens=[8] or [20]!
    chk_bad_8 = dataset_docs.verify_passage(
        corpus,
        unwrapped_cit,
        required_count_tokens=[8],
    )
    assert chk_bad_8.ok is False

    # 3. Hyphen that was NOT line-wrapped in the PDF ("public-domain" when PDF has "public domain") MUST still fail!
    plain_pdf = tmp_path / "Plain.pdf"
    plain_pdf.write_bytes(b"%PDF-FAKE2")
    monkeypatch.setattr(
        dataset_docs,
        "_run_pdftotext",
        lambda _p: "This public domain survey covers secondary schools.\f",
    )
    plain_corpus = dataset_docs.load_documents([plain_pdf], base_dir=tmp_path)
    chk_not_wrapped = dataset_docs.verify_passage(
        plain_corpus,
        {"document": "Plain.pdf", "page": 1, "passage": "This public-domain survey covers secondary schools."},
    )
    assert chk_not_wrapped.ok is False
