"""Comprehensive Offline ($0.00 API) Certification Test Suite for QMARS V12 (`v12.0.0`)
Meta-Analysis & Quantitative Research Synthesis (`M0` through `M5`).
"""
from __future__ import annotations

import json
import zipfile
from pathlib import Path

import pandas as pd
import pymupdf
import pytest

from qmars import __version__
from qmars.cli import main as qmars_main
from qmars.kernel.skill_bridge import compose_meta_analysis_skills_for_stage
from src.skills.registry import SkillRegistry
from qmars.meta_analysis import (
    MetaAnalysisProtocol,
    freeze_meta_protocol,
    verify_frozen_meta_protocol,
)
from qmars.provenance_dag import emit_provenance_bundle, verify_pipeline_bundle
from src import numbers as numbers_mod
from src.meta_analysis_engine import (
    execute_meta_analysis_suite,
    load_meta_dataset_contract,
)
from src.meta_claim_cards import compile_meta_claim_ledger
from src.meta_displays import compile_meta_displays
from src.meta_effect_calculus import (
    PolaritySpecificationError,
    adjust_cluster_rct_smd,
    compute_binary_2x2,
    compute_fisher_z,
    compute_log_hr_from_ci,
    compute_prepost_ppc2,
    compute_smd_hedges_g,
    correct_correlation_hunter_schmidt,
    harmonize_outcome_polarity,
)
from src.meta_onboard import MetaOnboardError, onboard_meta_table
from src.meta_pdf_extractor import (
    ZeroHallucinationExtractionError,
    build_curated_prisma_flow,
    confirm_extracted_coding,
    extract_effects_from_pdf_corpus,
    validate_prisma_conservation,
)
from src.research.canonical_bibliography import (
    load_canonical_citations,
    select_canonical_citations_for_study,
)
from src.research.faceted_displays import audit_pdf_visual_geometry
from src.research.llm_router import Phase2BudgetTracker, Phase2LLMRouter
from src.research.meta_review_gate import (
    compute_meta_deterministic_caps,
    score_meta_analysis_study,
)
from src.research.reference_packages import run_cran_monte_carlo_batch
from src.research.symbolic_proof_verifier import (
    PROPOSITION_REGISTRY,
    prove_dependent_effects_naive_variance_deflation,
    prove_smd_variance_artifactual_egger_covariance,
)
from src.research.venue_parity import _normalize_venue_key
from src.venues import load_venue

REPO_ROOT = Path(__file__).resolve().parents[1]


def _write_minimal_xlsx(path: Path, rows: list[list[str]]) -> None:
    """Create a minimal valid OpenXML `.xlsx` workbook using Python stdlib `zipfile`."""
    content_types = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="xml" ContentType="application/xml"/>'
        '<Override PartName="/xl/workbook.xml" '
        'ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>'
        '<Override PartName="/xl/worksheets/sheet1.xml" '
        'ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>'
        "</Types>"
    )
    rels = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" '
        'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" '
        'Target="xl/workbook.xml"/>'
        "</Relationships>"
    )
    wb = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
        '<sheets><sheet name="Sheet1" sheetId="1" r:id="rId1"/></sheets></workbook>'
    )
    wb_rels = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" '
        'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" '
        'Target="worksheets/sheet1.xml"/>'
        "</Relationships>"
    )
    row_xml_parts: list[str] = []
    for r_idx, row in enumerate(rows, start=1):
        cells: list[str] = []
        for c_idx, val in enumerate(row):
            col_letter = chr(ord("A") + c_idx)
            ref = f"{col_letter}{r_idx}"
            try:
                float(val)
                if r_idx > 1:
                    cells.append(f'<c r="{ref}"><v>{val}</v></c>')
                    continue
            except ValueError:
                pass
            cells.append(f'<c r="{ref}" t="inlineStr"><is><t>{val}</t></is></c>')
        row_xml_parts.append(f'<row r="{r_idx}">{"".join(cells)}</row>')
    sheet1 = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        f'<sheetData>{"".join(row_xml_parts)}</sheetData></worksheet>'
    )
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", content_types)
        zf.writestr("_rels/.rels", rels)
        zf.writestr("xl/workbook.xml", wb)
        zf.writestr("xl/_rels/workbook.xml.rels", wb_rels)
        zf.writestr("xl/worksheets/sheet1.xml", sheet1)


def test_v12_version_and_ascii_registry_hygiene() -> None:
    assert __version__ == "12.0.0"

    tier1_ids = (
        "meta_konstantopoulos2011",
        "meta_bangertdrowns2004",
        "meta_assink2016",
        "meta_bcg_clinical",
        "meta_craft2003_masem",
        "meta_becker2007_masem",
        "meta_hasselblad1998_nma",
    )
    for ds_id in tier1_ids:
        contract = load_meta_dataset_contract(ds_id, repo_root=REPO_ROOT)
        assert contract["name"] == ds_id
        assert contract["synthesis_mode"] in {"pairwise_che", "masem", "nma"}

    ascii_targets = [
        *(REPO_ROOT / "data_registry" / "datasets").glob("meta_*.yaml"),
        *(REPO_ROOT / "data_registry" / "venues").glob("*.yaml"),
        REPO_ROOT / "data_registry" / "canonical_method_citations.yaml",
        REPO_ROOT / "data_registry" / "venue_norms_v10.yaml",
        REPO_ROOT / "data_registry" / "calibration" / "anchors_meta_v12.yaml",
        REPO_ROOT / "runs" / "v12_qmars_claude_cli_sonnet_haiku.yaml",
        *(REPO_ROOT / "skills").rglob("meta-*/SKILL.md"),
    ]
    for p in ascii_targets:
        raw_bytes = p.read_bytes()
        non_ascii = [b for b in raw_bytes if b > 127]
        assert not non_ascii, f"Non-ASCII bytes found in {p}"


def test_m0_onboard_meta_table_csv_xlsx_and_polarity_guard(tmp_path: Path) -> None:
    in_dir = tmp_path / "inputs"
    in_dir.mkdir()

    csv_p = in_dir / "synthesis.csv"
    csv_p.write_text(
        "study_id,es_id,m1i,sd1i,n1i,m2i,sd2i,n2i,polarity,grade_level\n"
        "S1,e1,20.0,4.0,40,18.0,4.1,42,beneficial,elementary\n"
        "S1,e2,5.0,2.0,40,6.5,2.2,42,adverse,elementary\n"
        "S2,e3,22.0,4.5,55,19.5,4.3,53,beneficial,secondary\n"
        "S3,e4,19.2,3.8,48,17.9,3.9,47,beneficial,secondary\n",
        encoding="utf-8",
    )
    out_csv = tmp_path / "staged_csv"
    rep = onboard_meta_table(csv_p, out_dir=out_csv, polarity_col="polarity")
    assert rep["k_studies"] == 3
    assert rep["m_rows"] == 4
    assert (out_csv / "registry.yaml").is_file()

    xlsx_p = in_dir / "synthesis.xlsx"
    _write_minimal_xlsx(
        xlsx_p,
        [
            ["study_id", "yi", "sei", "higher_is_beneficial"],
            ["StudyA", "0.35", "0.12", "1"],
            ["StudyB", "-0.20", "0.15", "0"],
            ["StudyC", "0.28", "0.11", "1"],
        ],
    )
    out_xlsx = tmp_path / "staged_xlsx"
    rep_x = onboard_meta_table(xlsx_p, out_dir=out_xlsx, polarity_col="higher_is_beneficial")
    assert rep_x["k_studies"] == 3
    assert rep_x["effect_family"] == "precomputed"

    bad_csv = in_dir / "bad_pol.csv"
    bad_csv.write_text(
        "study_id,yi,vi,polarity\nS1,0.3,0.04,ambiguous_direction\n",
        encoding="utf-8",
    )
    with pytest.raises(MetaOnboardError):
        onboard_meta_table(bad_csv, out_dir=tmp_path / "bad_out", polarity_col="polarity")

    with pytest.raises(MetaOnboardError):
        onboard_meta_table(csv_p, out_dir=REPO_ROOT / "data_registry" / "forbidden_stage")


def test_m0_prisma_conservation_and_zero_hallucination_pdf_extractor(tmp_path: Path) -> None:
    valid_flow = build_curated_prisma_flow(
        input_regime="curated_table",
        raw_studies_k=20,
        included_studies_k=18,
        included_effects_m=45,
        excluded_missing_stats_k=2,
    )
    assert validate_prisma_conservation(valid_flow) == []

    broken = valid_flow.to_dict()
    broken["included_studies_k"] = 19
    assert len(validate_prisma_conservation(broken)) >= 1

    # Build 2 real multi-page full-text PDFs + 1 single-page abstract-only stub
    pdf_dir = tmp_path / "pdfs"
    pdf_dir.mkdir()

    for idx, (m1, s1, n1, m2, s2, n2) in enumerate(
        [(52.4, 7.8, 64, 48.1, 8.0, 62), (60.2, 9.1, 80, 54.9, 8.9, 78)],
        start=1,
    ):
        doc = pymupdf.open()
        doc.new_page().insert_text((72, 100), f"Primary Trial {idx} Full Report Introduction.")
        doc.new_page().insert_text(
            (72, 120),
            f"Table 3 Posttest: Intervention M = {m1}, SD = {s1}, n = {n1}; Control M = {m2}, SD = {s2}, n = {n2}.",
        )
        doc.save(str(pdf_dir / f"trial_{idx}.pdf"))
        doc.close()

    stub_doc = pymupdf.open()
    stub_doc.new_page().insert_text((72, 100), "Abstract only: paywalled conference abstract without full text.")
    stub_doc.save(str(pdf_dir / "trial_3_stub.pdf"))
    stub_doc.close()

    def _pass1(pdf_path: Path, _sha: str, _txt: str) -> list[dict]:
        if pdf_path.name == "trial_1.pdf":
            return [
                {
                    "study_id": "Trial1",
                    "es_id": "t1_ok",
                    "page": 2,
                    "verbatim_quote_or_table": "Table 3 Posttest: Intervention M = 52.4, SD = 7.8, n = 64; Control M = 48.1, SD = 8.0, n = 62.",
                    "raw_stats": {"m1i": 52.4, "sd1i": 7.8, "n1i": 64, "m2i": 48.1, "sd2i": 8.0, "n2i": 62},
                    "higher_is_beneficial": True,
                },
                {
                    "study_id": "Trial1",
                    "es_id": "t1_hallucinated",
                    "page": 2,
                    "verbatim_quote_or_table": "Fabricated quote M = 99.9 SD = 1.1 that is nowhere in the PDF.",
                    "raw_stats": {"m1i": 99.9, "sd1i": 1.1, "n1i": 50, "m2i": 80.0, "sd2i": 1.2, "n2i": 50},
                    "higher_is_beneficial": True,
                },
            ]
        return [
            {
                "study_id": "Trial2",
                "es_id": "t2_ok",
                "page": 2,
                "verbatim_quote_or_table": "Table 3 Posttest: Intervention M = 60.2, SD = 9.1, n = 80; Control M = 54.9, SD = 8.9, n = 78.",
                "raw_stats": {"m1i": 60.2, "sd1i": 9.1, "n1i": 80, "m2i": 54.9, "sd2i": 8.9, "n2i": 78},
                "higher_is_beneficial": True,
            }
        ]

    wdir = tmp_path / "extract_sess"
    audit = extract_effects_from_pdf_corpus(
        pdf_dir,
        work_dir=wdir,
        synthesis_prompt="Extract posttest intervention SMDs.",
        pass1_extractor=_pass1,
        pass2_extractor=_pass1,
        pre_screen_counts={"duplicates_removed": 4, "excluded_title_abstract": 11, "reports_not_retrieved": 1},
    )
    assert audit["coding_sign_off"] == "PENDING"
    assert audit["included_studies_k"] == 2
    assert audit["included_effects_m"] == 2
    # Both the abstract stub and the fabricated quote row are quarantined!
    assert audit["n_quarantined_rows"] == 2
    assert audit["all_included_host_quote_verified"] is True

    pf = json.loads((wdir / "prisma_flow.json").read_text(encoding="utf-8"))
    assert validate_prisma_conservation(pf) == []

    # Pooling BEFORE `confirm-coding` must fail closed!
    with pytest.raises(ZeroHallucinationExtractionError):
        execute_meta_analysis_suite(wdir)

    confirmed = confirm_extracted_coding(wdir, hands_off=True)
    assert confirmed["coding_sign_off"] == "APPROVED"
    pooled = execute_meta_analysis_suite(wdir, effect_measure="SMD_hedges_g")
    assert pooled["corpus_summary"]["k_studies_count"] == 2


def test_m1_effect_calculus_parity_vs_cran_metafor_escalc() -> None:
    smd_py = compute_smd_hedges_g(15.4, 3.2, 48, 13.1, 3.5, 45)
    z_py = compute_fisher_z(0.42, 120)
    or_py = compute_binary_2x2(12, 88, 25, 75, measure="LOG_OR")
    or_zero_py = compute_binary_2x2(0, 40, 6, 34, measure="LOG_OR")
    rr_py = compute_binary_2x2(12, 88, 25, 75, measure="LOG_RR")
    rd_py = compute_binary_2x2(12, 88, 25, 75, measure="RD")

    # Direct inline R cross-check against metafor::escalc via Rscript
    import subprocess

    r_code = (
        "suppressPackageStartupMessages(library(metafor));"
        "e_smd <- escalc(measure='SMD', m1i=15.4, sd1i=3.2, n1i=48, m2i=13.1, sd2i=3.5, n2i=45);"
        "e_z <- escalc(measure='ZCOR', ri=0.42, ni=120);"
        "e_or <- escalc(measure='OR', ai=12, bi=88, ci=25, di=75);"
        "e_or0 <- escalc(measure='OR', ai=0, bi=40, ci=6, di=34, to='only0', add=0.5);"
        "e_rr <- escalc(measure='RR', ai=12, bi=88, ci=25, di=75);"
        "e_rd <- escalc(measure='RD', ai=12, bi=88, ci=25, di=75);"
        "cat(jsonlite::toJSON(list("
        "smd=c(e_smd$yi, e_smd$vi), z=c(e_z$yi, e_z$vi), "
        "or=c(e_or$yi, e_or$vi), or0=c(e_or0$yi, e_or0$vi), "
        "rr=c(e_rr$yi, e_rr$vi), rd=c(e_rd$yi, e_rd$vi)), digits=14))"
    )
    proc = subprocess.run(["Rscript", "-e", r_code], capture_output=True, text=True, check=True)
    ref = json.loads(proc.stdout)
    assert abs(smd_py["yi"] - ref["smd"][0]) < 1e-6 and abs(smd_py["vi"] - ref["smd"][1]) < 1e-6
    assert abs(z_py["yi"] - ref["z"][0]) < 1e-6 and abs(z_py["vi"] - ref["z"][1]) < 1e-6
    assert abs(or_py["yi"] - ref["or"][0]) < 1e-6 and abs(or_py["vi"] - ref["or"][1]) < 1e-6
    assert abs(or_zero_py["yi"] - ref["or0"][0]) < 1e-6 and abs(or_zero_py["vi"] - ref["or0"][1]) < 1e-6
    assert abs(rr_py["yi"] - ref["rr"][0]) < 1e-6 and abs(rr_py["vi"] - ref["rr"][1]) < 1e-6
    assert abs(rd_py["yi"] - ref["rd"][0]) < 1e-6 and abs(rd_py["vi"] - ref["rd"][1]) < 1e-6

    # Pre-post, cluster-RCT ICC adjustment, Hunter-Schmidt, log-HR, & Polarity Guard
    ppc = compute_prepost_ppc2(25.0, 20.0, 5.0, 50, 21.0, 20.0, 5.0, 50, r_pre_post=0.5)
    assert ppc["yi"] > 0 and len(ppc["vi_sensitivity_by_r"]) == 3
    cl_adj = adjust_cluster_rct_smd(0.45, 200, 200, icc=0.10, m_bar_cluster_size=25)
    assert cl_adj["design_effect"] == pytest.approx(3.4)
    hs = correct_correlation_hunter_schmidt(0.30, 200, rel_x=0.81, rel_y=0.81, range_restriction_u=0.80)
    assert hs["ri_corrected"] > 0.30
    hr = compute_log_hr_from_ci(0.72, 0.58, 0.89)
    assert hr["yi"] < 0 and hr["vi"] > 0

    df_pol = pd.DataFrame({"yi": [0.4, 0.5], "vi": [0.04, 0.05], "higher_is_beneficial": [True, False]})
    df_h, pol_rep = harmonize_outcome_polarity(df_pol, polarity_col="higher_is_beneficial", target_higher_is_beneficial=True)
    assert list(df_h["yi"]) == [0.4, -0.5]
    assert pol_rep["n_polarity_flipped"] == 1

    with pytest.raises(PolaritySpecificationError):
        harmonize_outcome_polarity(pd.DataFrame({"yi": [0.4], "vi": [0.04]}), default_higher_is_beneficial=None)


def test_m1_m3_three_engines_displays_pymupdf_and_mc_batch(tmp_path: Path) -> None:
    # Engine 1: 3-Level CHE + CR2 RVE on Assink (K=17, M=100 -> exercises M > 40 pagination!)
    d_che = tmp_path / "assink"
    res_che = execute_meta_analysis_suite(d_che, dataset_id="meta_assink2016")
    assert res_che["corpus_summary"]["k_studies_count"] == 17
    assert res_che["corpus_summary"]["m_effects_count"] == 100
    assert res_che["primary_pooled"]["pi_lower"] < res_che["primary_pooled"]["estimate"] < res_che["primary_pooled"]["pi_upper"]
    assert len(res_che["rho_sensitivity"]) == 5
    assert "vevea_hedges_3psm" in res_che["publication_bias"]

    # Engine 2: TSSEM / MASEM (`metafor::rcalc + rma.mv` -> `lavaan` WLS)
    d_sem = tmp_path / "masem"
    res_sem = execute_meta_analysis_suite(d_sem, dataset_id="meta_craft2003_masem")
    assert res_sem["synthesis_mode"] == "masem"
    assert res_sem["stage2_wls_fit"]["cfi"] > 0.90

    # Engine 3: Frequentist Graph-Theoretical NMA (`netmeta`)
    d_nma = tmp_path / "nma"
    res_nma = execute_meta_analysis_suite(d_nma, dataset_id="meta_hasselblad1998_nma")
    assert res_nma["synthesis_mode"] == "nma"
    assert res_nma["corpus_summary"]["n_treatments_count"] == 4
    assert len(res_nma["nodesplit"]) >= 4

    # Verify M3 Tables 1-4 (`\val{}` resolution) & Vector Figures 1-4 (`PyMuPDF` 0 errors) across all 3 engines
    for run_d, expect_app in ((d_che, True), (d_sem, False), (d_nma, False)):
        r_obj = json.loads((run_d / "results.json").read_text(encoding="utf-8"))
        dr_obj = json.loads((run_d / "data_report.json").read_text(encoding="utf-8"))
        entries = numbers_mod.inventory(r_obj, dr_obj, max_macros=2000)
        defined = {e.key for e in entries}
        (run_d / "numbers.tex").write_text(numbers_mod.render_macros(entries), encoding="utf-8")
        disp = compile_meta_displays(run_d)
        if expect_app:
            assert len(disp["appendix_figures"]) >= 2
        for t_rel in disp["tables"]:
            t_txt = (run_d / t_rel).read_text(encoding="utf-8")
            import re

            used = set(re.findall(r"\\val\{([^{}]+)\}", t_txt))
            assert used and not (used - defined), f"Unresolved \\val macros in {run_d / t_rel}: {used - defined}"
        for f_rel in [*disp["figures"], *disp["appendix_figures"]]:
            vrep = audit_pdf_visual_geometry(run_d / f_rel)
            assert vrep.error_count == 0, f"PyMuPDF geometry defects in {run_d / f_rel}: {vrep.to_dict()}"

    # Mode B Monte Carlo batch benchmark wrappers
    reps = []
    for r_i in range(4):
        rows = []
        for s_i in range(1, 11):
            for e_i in (1, 2):
                yi = 0.30 + 0.05 * (s_i % 3) + 0.02 * e_i + 0.01 * r_i
                vi = 0.04 + 0.005 * (s_i % 4)
                rows.append({"study_id": s_i, "es_id": f"{s_i}_{e_i}", "yi": yi, "vi": vi, "n_total": 80})
        reps.append(pd.DataFrame(rows))
    for est_id in ("metafor_che_cr2", "metafor_3level_reml", "metafor_3psm", "metafor_pet_peese"):
        mc_out = run_cran_monte_carlo_batch(
            reps,
            estimator=est_id,
            outcome_col="yi",
            vi_col="vi",
            cluster_col="study_id",
            true_value=0.35,
        )
        assert mc_out["n_converged"] == 4


def test_m2_sympy_propositions_and_protocol_tamper_detection(tmp_path: Path) -> None:
    assert len(PROPOSITION_REGISTRY) >= 9
    p8 = prove_smd_variance_artifactual_egger_covariance()
    p9 = prove_dependent_effects_naive_variance_deflation()
    assert p8.verified is True
    assert p9.verified is True

    proto = MetaAnalysisProtocol(
        study_title="Protocol Lock Test",
        research_question="Test SHA-256 tamper detection",
        target_venue="RESEARCH_SYNTHESIS_METHODS",
        domain="general_methodology",
        synthesis_mode="pairwise_che",
        input_regime="curated_table",
        dataset_id="meta_konstantopoulos2011",
        pico_peco={"population": "K-12 students", "outcomes": "achievement"},
        effect_measure="SMD_hedges_g",
        target_higher_is_beneficial=True,
    )
    freeze_meta_protocol(tmp_path, proto)
    fmp = tmp_path / "frozen_meta_protocol.json"
    _, _, ok_clean = verify_frozen_meta_protocol(fmp)
    assert ok_clean is True

    # Tamper with rho_default after freeze -> must fail verification!
    raw = json.loads(fmp.read_text(encoding="utf-8"))
    raw["protocol"]["rho_default"] = 0.15
    fmp.write_text(json.dumps(raw, indent=2), encoding="utf-8")
    _, _, ok_tampered = verify_frozen_meta_protocol(fmp)
    assert ok_tampered is False


def test_m4_m5_venues_skills_claim_cards_7d_gate_and_cli_roundtrip(tmp_path: Path) -> None:
    # Venues & aliases
    assert _normalize_venue_key("RSM") == "RESEARCH_SYNTHESIS_METHODS"
    assert _normalize_venue_key("PSYCH_BULL") == "PSYCHOLOGICAL_BULLETIN"
    assert _normalize_venue_key("RER") == "REVIEW_OF_EDUCATIONAL_RESEARCH"
    for vid in ("RESEARCH_SYNTHESIS_METHODS", "PSYCHOLOGICAL_BULLETIN", "REVIEW_OF_EDUCATIONAL_RESEARCH"):
        vp = load_venue(vid)
        assert vp.name == vid

    # Canonical method citations expansion
    kb_keys = {w["bib_key"] for w in load_canonical_citations(REPO_ROOT)}
    for seminal in (
        "hedges1981distribution",
        "dersimonian1986meta",
        "viechtbauer2010conducting",
        "pustejovsky2022meta",
        "pustejovsky2019testing",
        "vevea1995general",
        "stanley2014meta",
        "mathur2020sensitivity",
        "page2021prisma",
        "appelbaum2018journal",
        "borenstein2017basics",
        "inthout2016plea",
    ):
        assert seminal in kb_keys

    # Runtime SkillRegistry DAG & meta-analysis skill composition
    reg = SkillRegistry(REPO_ROOT / "skills")
    for sid in (
        "meta-analysis-prisma-mars",
        "meta-effect-size-conversion-polarity",
        "meta-multilevel-che-rve-cr2",
        "meta-heterogeneity-prediction-intervals",
        "meta-publication-bias-triangulation",
        "meta-masem-and-network-nma",
        "meta-forest-funnel-prisma-audit",
    ):
        assert reg.get(sid) is not None
    _, matched = compose_meta_analysis_skills_for_stage(
        "Writer",
        title="Three-Level Meta-Analysis",
        research_question="Evaluate dependent outcomes",
        synthesis_mode="pairwise_che",
        dataset="meta_konstantopoulos2011",
    )
    assert "meta-analysis-prisma-mars" in matched
    assert "acm-acmart-sigconf-template" not in matched

    # Offline CLI end-to-end round-trip + 7-D deterministic veto caps
    sess = tmp_path / "cli_sess"
    mock_rt = Phase2LLMRouter(
        mock_caller=lambda _st, _sp, _up, _rt: "",
        budget=Phase2BudgetTracker.load_or_create(sess / "budget_ledger.json"),
    )
    assert (
        qmars_main(
            [
                "discover",
                "--track",
                "meta_analysis",
                "--dataset",
                "meta_konstantopoulos2011",
                "--venue",
                "REVIEW_OF_EDUCATIONAL_RESEARCH",
                "--prompt",
                "Synthesize modified school calendar effects across districts.",
                "--work-dir",
                str(sess),
            ],
            router=mock_rt,
        )
        == 0
    )
    assert qmars_main(["confirm", "--work-dir", str(sess), "--select", "1"]) == 0
    assert qmars_main(["run", "--work-dir", str(sess), "--no-pdf"], router=mock_rt) == 0

    cdir = sess / "candidates" / "candidate_01"
    ledger = compile_meta_claim_ledger(cdir)
    assert len(ledger["cards"]) == 5
    assert qmars_main(["verify-theory", "--run-dir", str(cdir)]) == 0
    assert qmars_main(["revise-rr", "--run-dir", str(cdir), "--offline", "--no-pdf"]) in (0, 1)
    assert qmars_main(["verify-pipeline", "--run-dir", str(cdir)]) == 0

    # Test 7-D Meta-Analysis Review Gate deterministic cap on "$I^2$ measures absolute heterogeneity"
    orig_tex = (cdir / "paper.tex").read_text(encoding="utf-8")
    (cdir / "paper.tex").write_text(
        orig_tex + "\n% Epistemic test: I^2 directly measures the absolute magnitude of heterogeneity.\n",
        encoding="utf-8",
    )
    caps, flags = compute_meta_deterministic_caps(cdir)
    assert "I2_MISINTERPRETED_AS_ABSOLUTE_HETEROGENEITY" in flags
    assert caps["heterogeneity_and_prediction_interval_interpretation"] <= 3.5
    gate_fail = score_meta_analysis_study(cdir, router=None)
    assert gate_fail.passed is False

    # Restore clean paper.tex, re-seal provenance, and verify tamper detection in verify_pipeline_bundle
    (cdir / "paper.tex").write_text(orig_tex, encoding="utf-8")
    emit_provenance_bundle(cdir, track="meta_analysis", repo_root=REPO_ROOT)
    assert verify_pipeline_bundle(cdir)["verified"] is True

    fmp_p = cdir / "frozen_meta_protocol.json"
    fmp_obj = json.loads(fmp_p.read_text(encoding="utf-8"))
    fmp_obj["protocol"]["rho_default"] = 0.99
    fmp_p.write_text(json.dumps(fmp_obj, indent=2), encoding="utf-8")
    assert verify_pipeline_bundle(cdir)["verified"] is False


def test_v12_remediation_guards_bibliography_che_weights_and_curated_displays(tmp_path: Path) -> None:
    # 1. Meta-analysis canonical bibliography must never pull conformal / MI / lme4 padding on "prediction interval"
    picked = select_canonical_citations_for_study(
        text_blob=(
            "Three-Level Correlated and Hierarchical Effects Meta-Analysis of Juvenile Recidivism. "
            "Evaluate 95% prediction interval, CR2 Satterthwaite degrees of freedom, 3PSM, and PET-PEESE."
        ),
        track="meta_analysis",
        dataset_name="meta_assink2016",
        domain="educational_psychology",
        target_venue="PSYCHOLOGICAL_BULLETIN",
        max_canonical=24,
        repo_root=REPO_ROOT,
    )
    picked_keys = {w["bib_key"] for w in picked}
    assert {"assink2015effects", "assink2016fitting", "pustejovsky2022meta", "vevea1995general"} <= picked_keys
    for forbidden_tag in ("conformal", "multiple_imputation", "causal_dml", "irt"):
        for w in picked:
            assert forbidden_tag not in (w.get("tags") or []), f"Off-domain work {w['bib_key']} leaked into meta_analysis"

    # 2. CHE-marginal study composites must yield strictly positive weights even on Assink Study 11 (m_11=22)
    d_assink = tmp_path / "assink_guard"
    res = execute_meta_analysis_suite(d_assink, dataset_id="meta_assink2016")
    assert res["baseline_3level_reml"]["df_model"] == 99
    st11 = [s for s in res["study_level_aggregates"] if str(s["study_id"]) == "11"][0]
    assert st11["min_che_weight"] >= 0.0
    assert st11["n_positive_che_weights_count"] >= 1
    assert st11["min_unconstrained_che_weight"] < 0.0
    assert st11["min_yi"] <= st11["yi"] <= st11["max_yi"]
    assert st11["has_negative_pure_cs_weight"] is True
    assert "covert" in res["subgroups"]["deltype"]
    assert res["subgroups"]["deltype"]["covert"]["single_study_cluster"] is True
    assert "se" not in res["subgroups"]["deltype"]["covert"]
    assert len(res["moderators"]["deltype"]["joint_cell_means"]) == 2
    assert res["moderators"]["deltype"]["joint_cell_means"][0]["level"] == "general"
    assert len(res["moderators"]["deltype"]["single_cluster_levels"]) == 1
    assert res["moderators"]["deltype"]["single_cluster_levels"][0]["level"] == "covert"
    assert len(res["moderators"]["deltype"]["within_between_decomposition"]) >= 2
    assert res["publication_bias"]["vevea_hedges_3psm"]["ci_lower_cluster_boot"] is not None
    assert res["publication_bias"]["mathur_vanderweele"]["s_value_ci"] is not None
    assert abs(res["publication_bias"]["mathur_vanderweele"]["eta_grid"][0]["estimate"] - res["primary_pooled"]["estimate"]) < 0.03

    # 3. Curated corpus Figure 1 must depict honest data provenance (no fabricated screening boxes) and Table 5 exists
    dr = json.loads((d_assink / "data_report.json").read_text(encoding="utf-8"))
    entries = numbers_mod.inventory(res, dr, max_macros=2000)
    (d_assink / "numbers.tex").write_text(numbers_mod.render_macros(entries), encoding="utf-8")
    disp = compile_meta_displays(d_assink)
    assert "tables/meta_tab5_studies.tex" in disp["tables"]
    with pymupdf.open(str(d_assink / "figures" / "meta_fig1_prisma.pdf")) as doc:
        fig1_text = doc[0].get_text("text")
    assert "Curated Synthesis Corpus" in fig1_text
    assert "Duplicates removed" not in fig1_text

