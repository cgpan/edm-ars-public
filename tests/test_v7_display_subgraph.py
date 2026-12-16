"""Offline ($0) unit and integration tests for V7 M2.1 Display-First Subgraph."""
from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from typing import Any

import pytest

from src import assembler as assembler_mod
from src import finalize as finalize_mod
from src import table_checks as table_checks_mod
from src import tables as tables_mod
from src.display_subgraph import (
    SCHEMA_FILENAME,
    apply_table_overflow_repair,
    audit_figures_with_vision,
    build_display_preview_tex,
    compact_header_label,
    compute_json_only_fields,
    format_display_schemas_for_prompt,
    load_display_schemas,
    parse_preview_log_overflows,
    preserve_pre_write_table_layouts,
    run_display_subgraph,
    snapshot_verified_table_records,
    table_content_hash,
)


def _sample_prediction_artifacts() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    spec = {
        "task_id": "test_pred",
        "task_type": "prediction",
        "dataset": "hsls09_public",
        "required_displays": [
            {"id": "pred_tab1_sample", "kind": "table", "title": "Sample Sizes", "required": True},
            {"id": "pred_tab2_model_performance", "kind": "table", "title": "Model Performance", "required": True},
        ],
    }
    dr = {
        "original_n": 23503,
        "analytic_n": 17335,
        "n_train": 13860,
        "n_test": 3475,
        "class_balance": {"class_0": 0.956, "class_1": 0.044, "n_0": 16573, "n_1": 762},
        "n_predictors_raw": 14,
        "n_predictors_encoded": 32,
        "missingness_summary": {"X1SES": 0.05},
    }
    res = {
        "primary_metric": "auc",
        "best_model": "RandomForest",
        "all_models": {
            "LogisticRegression": {
                "auc": 0.787,
                "auc_ci_lower": 0.750,
                "auc_ci_upper": 0.822,
                "pr_auc": 0.165,
                "brier": 0.155,
                "accuracy": 0.821,
                "balanced_accuracy": 0.720,
                "f1_macro": 0.540,
                "log_loss": 0.420,
                "recall_positive": 0.650,
                "precision_positive": 0.120,
            },
            "RandomForest": {
                "auc": 0.804,
                "auc_ci_lower": 0.768,
                "auc_ci_upper": 0.838,
                "pr_auc": 0.181,
                "brier": 0.166,
                "accuracy": 0.840,
                "balanced_accuracy": 0.735,
                "f1_macro": 0.562,
                "log_loss": 0.398,
                "recall_positive": 0.670,
                "precision_positive": 0.135,
            },
        },
        "calibration": {
            "brier": 0.039,
            "brier_base_rate": 0.042,
            "brier_skill_score": 0.067,
            "ece": 0.0034,
            "calibration_slope": 1.007,
            "calibration_intercept": 0.078,
            "model": "RandomForest",
        },
        "participant_flow": {
            "keys": {
                "participant_flow.extract.n": 23503,
                "participant_flow.outcome_observed.n": 17335,
                "participant_flow.split.train": 13860,
                "participant_flow.split.test": 3475,
            }
        },
    }
    return spec, dr, res


def _sample_psy_artifacts() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    spec = {
        "task_id": "test_psy",
        "task_type": "psychometrics",
        "dataset": "els_2002",
        "required_displays": [
            {"id": "psy_tab1_items", "kind": "table", "title": "Item Descriptives", "required": True},
            {"id": "psy_tab2_fit", "kind": "table", "title": "CFA Global Fit", "required": True},
            {"id": "psy_tab3_loadings", "kind": "table", "title": "CFA Loadings", "required": True},
            {"id": "psy_tab4_dif", "kind": "table", "title": "DIF Summary", "required": True},
        ],
    }
    dr = {
        "original_n": 16197,
        "analytic_n": 11663,
        "value_labels": {},
    }
    res = {
        "measurement_results": {
            "P1_ctt": {
                "n_persons": 11663,
                "n_complete": 10443,
                "n_items": 2,
                "cronbach_alpha": 0.931,
                "items": [
                    {
                        "item": "BYS89A",
                        "mean": 2.55,
                        "sd": 0.93,
                        "item_total_r": 0.80,
                        "difficulty": 0.64,
                        "n_used": 11391,
                        "response_distribution": {"1": 9.9, "2": 45.8, "3": 23.8, "4": 20.6},
                    },
                    {
                        "item": "BYS89B",
                        "mean": 2.61,
                        "sd": 0.90,
                        "item_total_r": 0.82,
                        "difficulty": 0.65,
                        "n_used": 11400,
                        "response_distribution": {"1": 8.1, "2": 44.0, "3": 26.2, "4": 21.7},
                    },
                ],
            },
            "P3_cfa": {
                "estimator": "WLSMV",
                "n": 11663,
                "fit": {"chisq": 980.86, "df": 5, "cfi": 0.998, "tli": 0.997, "rmsea": 0.129, "srmr": 0.030, "pvalue": 0.0},
                "fit_robust": {"cfi.robust": 0.945, "tli.robust": 0.890, "rmsea.robust": 0.246},
                "loadings": [
                    {"factor": "EFF", "item": "BYS89A", "est_std": 0.888, "se": 0.002},
                    {"factor": "EFF", "item": "BYS89B", "est_std": 0.899, "se": 0.002},
                ],
            },
            "P3_cfa_numeric_sensitivity": {
                "estimator": "MLR",
                "n": 11663,
                "fit": {"chisq": 1780.80, "df": 5, "cfi": 0.960, "tli": 0.920, "rmsea": 0.175, "srmr": 0.026, "pvalue": 0.0},
                "fit_robust": {"cfi.robust": 0.960, "tli.robust": 0.919, "rmsea.robust": 0.183},
                "loadings": [
                    {"factor": "EFF", "item": "BYS89A", "est_std": 0.829, "se": 0.004},
                    {"factor": "EFF", "item": "BYS89B", "est_std": 0.876, "se": 0.004},
                ],
            },
            "P4_grm": {
                "n": 11663,
                "marginal_reliability": 0.91,
                "params": [
                    {"item": "BYS89A", "a": 3.37, "b": [-1.40, 0.13, 0.91]},
                    {"item": "BYS89B", "a": 3.48, "b": [-1.00, 0.25, 1.20]},
                ],
                "theta_grid": [-2.0, -1.0, 0.0, 1.0, 2.0],
                "test_information": [2.0, 10.5, 18.2, 9.4, 1.8],
            },
            "P5_dif": {
                "BYSEX": {
                    "items": [
                        {
                            "item": "BYS89A",
                            "p_overall": 4.11e-5,
                            "p_uniform": 7.00e-6,
                            "p_nonuniform": 0.938,
                            "delta_pseudo_r2": 0.0008,
                            "flagged": False,
                            "effect_size_label": "negligible",
                        },
                        {
                            "item": "BYS89B",
                            "p_overall": 8.25e-38,
                            "p_uniform": 1.01e-38,
                            "p_nonuniform": 0.412,
                            "delta_pseudo_r2": 0.0112,
                            "flagged": False,
                            "effect_size_label": "negligible",
                        },
                    ]
                }
            },
        }
    }
    return spec, dr, res


def test_json_only_fields_flagged_for_psychometrics_and_prediction() -> None:
    """display_schemas accurately flags fit_robust, p_uniform, p_nonuniform, accuracy, item_total_r, table1_brr."""
    spec_p, dr_p, res_p = _sample_prediction_artifacts()
    jo_t1, prob_t1 = compute_json_only_fields(
        "pred_tab1_sample", ["Sample", "n", "Outcome rate"], res_p, dr_p
    )
    assert any("table1_brr" in x for x in jo_t1)
    assert any("standard errors" in p.lower() for p in prob_t1)

    jo_t2, prob_t2 = compute_json_only_fields(
        "pred_tab2_model_performance",
        ["Model", "AUC", "AUC 95\\% CI", "PR-AUC", "Brier (raw)", "Recall", "Precision"],
        res_p,
        dr_p,
    )
    assert "accuracy" in jo_t2
    assert "f1_macro" in jo_t2
    assert "log_loss" in jo_t2
    assert "calibration.ece" in jo_t2
    assert any("accuracy" in p for p in prob_t2)

    spec_m, dr_m, res_m = _sample_psy_artifacts()
    jo_items, prob_items = compute_json_only_fields(
        "psy_tab1_items",
        ["Item", "Response distribution (\\%)", "Mean", "SD", "Missing (\\%)"],
        res_m,
        dr_m,
    )
    assert "item_total_r" in jo_items
    assert any("item-total" in p.lower() for p in prob_items)

    jo_fit, prob_fit = compute_json_only_fields(
        "psy_tab2_fit",
        ["Model", "Chi-square", "df", "CFI", "TLI", "RMSEA", "SRMR"],
        res_m,
        dr_m,
    )
    assert "fit_robust" in jo_fit
    assert "fit_robust.cfi.robust" in jo_fit
    assert "fit_robust.rmsea.robust" in jo_fit
    assert any("fit_robust" in p for p in prob_fit)

    jo_ld, prob_ld = compute_json_only_fields(
        "psy_tab3_loadings",
        ["Item", "Factor", "Standardized loading", "SE"],
        res_m,
        dr_m,
        record={"header": ["Item", "Factor", "Standardized loading", "SE"], "rows": [[{"text": "BYS89A"}, {"text": "EFF"}, {"text": ".888"}, {"text": ".002"}]]},
    )
    assert "P3_cfa_numeric_sensitivity.loadings" in jo_ld
    assert "P4_grm.params.a" in jo_ld
    assert "P4_grm.params.b" in jo_ld
    assert any("mlr" in p.lower() for p in prob_ld)

    jo_dif, prob_dif = compute_json_only_fields(
        "psy_tab4_dif",
        ["Item", "Delta R2", "p", "Flag"],
        res_m,
        dr_m,
    )
    assert "p_uniform" in jo_dif
    assert "p_nonuniform" in jo_dif
    assert any("p_uniform" in p and "p_nonuniform" in p for p in prob_dif)


def test_parse_preview_log_overflows_maps_hbox_and_float_too_large() -> None:
    tex = "\n".join(
        [
            "\\documentclass{apa7}",
            "\\begin{document}",
            "\\begin{table}[t]",
            "\\caption{Wide Table}",
            "\\label{tab:pred_tab2_model_performance}",
            "\\begin{tabular}{llllllll}",
            "a & b & c & d & e & f & g & h \\\\",
            "\\end{tabular}",
            "\\end{table}",
            "\\clearpage",
            "\\begin{sidewaystable}",
            "\\caption{Tall Table}",
            "\\label{tab:cau_tab1_balance}",
            "\\begin{tabular}{lll}",
            "a & b & c \\\\",
            "\\end{tabular}",
            "\\end{sidewaystable}",
            "\\end{document}",
        ]
    )
    log = "\n".join(
        [
            "Overfull \\hbox (24.51pt too wide) in paragraph at lines 6--8",
            "Overfull \\hbox (0.60pt too wide) in paragraph at lines 6--8",
            "LaTeX Warning: Float too large for page by 42.18pt on input line 17.",
        ]
    )
    ov = parse_preview_log_overflows(tex, log)
    assert "pred_tab2_model_performance" in ov
    assert ov["pred_tab2_model_performance"]["overfull_hbox_pt"] == pytest.approx(24.51)
    assert ov["pred_tab2_model_performance"]["float_too_large_pt"] == 0.0
    assert "cau_tab1_balance" in ov
    assert ov["cau_tab1_balance"]["float_too_large_pt"] == pytest.approx(42.18)


def test_overflow_repair_ladder_and_sidewaystable_rendering(tmp_path: Path) -> None:
    """Step 1 compacts headers + \\small + tabcolsep; Step 2 escalates to sidewaystable + \\footnotesize."""
    raw_rec = {
        "display_id": "pred_tab2_model_performance",
        "caption": "Model Performance",
        "label": "tab:pred_tab2_model_performance",
        "header": [
            "Model",
            "AUC",
            "Brier skill (calibrated)",
            "Calibration intercept",
            "Calibration slope",
            "Balanced accuracy",
        ],
        "column_kinds": ["text", "proportion", "estimate", "estimate", "estimate", "proportion"],
        "rows": [
            [{"text": "Random Forest"}, {"text": ".804"}, {"text": ".067"}, {"text": ".078"}, {"text": "1.007"}, {"text": ".735"}],
            [{"text": "Logistic Regression"}, {"text": ".787"}, {"text": ".055"}, {"text": ".061"}, {"text": "0.992"}, {"text": ".720"}],
        ],
        "n_rows": 2,
        "n_columns": 6,
        "notes": ["Held-out test set."],
        "note": "Held-out test set.",
        "layout": {"mode": "plain", "font_size": "", "fits": False},
    }
    rec1, step1 = apply_table_overflow_repair(
        raw_rec, overfull_hbox_pt=38.4, float_too_large_pt=0.0, repair_step=1
    )
    assert "compact_headers" in step1["actions"]
    assert "font_small" in step1["actions"]
    assert rec1["layout"]["font_size"] == "small"
    assert rec1["layout"]["tabcolsep_pt"] == 4.0
    assert not rec1["layout"].get("sidewaystable")
    assert compact_header_label("Calibration slope") == "Cal. slope"

    rec2, step2 = apply_table_overflow_repair(
        rec1, overfull_hbox_pt=19.2, float_too_large_pt=0.0, repair_step=2
    )
    assert "sidewaystable" in step2["actions"]
    assert rec2["layout"]["sidewaystable"] is True
    assert rec2["layout"]["font_size"] == "footnotesize"
    assert rec2["layout"]["tabcolsep_pt"] == 3.0

    # Render via tables.render_table_tex and assemble via assembler.assemble_manuscript
    tex_out = tables_mod.render_table_tex(rec2)
    assert "\\begin{sidewaystable}" in tex_out
    assert "\\end{sidewaystable}" in tex_out
    assert "\\footnotesize" in tex_out
    assert "\\setlength{\\tabcolsep}{3.0pt}" in tex_out

    # Verify table_checks._float_spans recognizes sidewaystable
    spans = table_checks_mod._float_spans(tex_out)
    assert len(spans) == 1
    assert spans[0]["label"] == "tab:pred_tab2_model_performance"

    # Verify assembler injects \usepackage{rotating} only when sidewaystable is used
    tables_dir = tmp_path / "tables"
    tables_dir.mkdir()
    (tables_dir / "pred_tab2_model_performance.json").write_text(json.dumps(rec2), encoding="utf-8")
    (tables_dir / "pred_tab2_model_performance.tex").write_text(tex_out, encoding="utf-8")
    template = (
        "\\documentclass[man,floatsintext]{apa7}\n"
        "\\begin{document}\n"
        "%%PLACEHOLDER:PAPER_BODY%%\n"
        "\\end{document}\n"
    )
    assembled, _ = assembler_mod.assemble_manuscript(
        template=template,
        front="\\title{T}\n\\begin{abstract}A\\end{abstract}\n\\keywords{k}",
        sections=[
            {
                "name": "Results",
                "body": "Table~\\ref{tab:pred_tab2_model_performance} reports performance.\n\n[[TABLE:pred_tab2_model_performance]]",
            }
        ],
        results={},
        output_dir=str(tmp_path),
        display_plan={"pred_tab2_model_performance": {"id": "pred_tab2_model_performance", "kind": "table", "required": True}},
        required_displays=["pred_tab2_model_performance"],
    )
    assert "\\usepackage{rotating}" in assembled
    assert "\\begin{sidewaystable}" in assembled
    assert "\\end{sidewaystable}" in assembled


def test_run_display_subgraph_repairs_wide_table_before_writing_and_preserves_in_finalize(
    tmp_path: Path,
) -> None:
    """Mocked compiler triggers 2 repair steps; schemas mark repaired; finalize preserves verified layout."""
    spec, dr, res = _sample_prediction_artifacts()
    compile_calls: list[int] = []

    def fake_compiler(preview_dir: str, tex_name: str) -> dict[str, Any]:
        compile_calls.append(len(compile_calls) + 1)
        tex_text = Path(preview_dir, tex_name).read_text(encoding="utf-8")
        lines = tex_text.splitlines()
        label_line = next(
            (i + 1 for i, ln in enumerate(lines) if "tab:pred_tab2_model_performance" in ln),
            1,
        )
        if len(compile_calls) == 1:
            log = f"Overfull \\hbox (44.20pt too wide) in paragraph at lines {label_line}--{label_line + 2}\n"
        elif len(compile_calls) == 2:
            log = f"Overfull \\hbox (14.50pt too wide) in paragraph at lines {label_line}--{label_line + 2}\n"
        else:
            log = "Output written on display_preview.pdf (2 pages).\n"
        return {"compiled": True, "returncode": 0, "log_text": log, "pdf_path": ""}

    schemas = run_display_subgraph(
        output_dir=str(tmp_path),
        research_spec=spec,
        results_object=res,
        data_report=dr,
        compile_preview=True,
        max_repair_loops=2,
        vision_audit=False,
        compiler=fake_compiler,
    )
    assert len(compile_calls) == 3
    assert schemas["summary"]["all_tables_fit"] is True
    assert schemas["summary"]["n_tables_repaired"] == 1
    assert (tmp_path / SCHEMA_FILENAME).is_file()
    loaded = load_display_schemas(str(tmp_path))
    assert loaded is not None

    t2 = next(t for t in schemas["tables"] if t["display_id"] == "pred_tab2_model_performance")
    assert t2["compile_status"] == "repaired"
    assert t2["layout"]["sidewaystable"] is True
    assert len(t2["repairs_applied"]) == 2
    assert "accuracy" in t2["json_only_fields_not_in_display"]

    # Verify finalize preserves the verified pre-write layout when regenerating from unchanged results
    snap = snapshot_verified_table_records(str(tmp_path))
    assert "pred_tab2_model_performance" in snap
    tables_mod.write_apa_tables(spec, res, str(tmp_path), data_report=dr)
    # Without preservation, write_apa_tables resets sidewaystable
    raw_after = tables_mod.table_record_from_file(str(tmp_path / "tables" / "pred_tab2_model_performance.json"))
    assert raw_after is not None and not raw_after["layout"].get("sidewaystable")
    restored = preserve_pre_write_table_layouts(str(tmp_path), snap)
    assert "pred_tab2_model_performance" in restored
    restored_rec = tables_mod.table_record_from_file(str(tmp_path / "tables" / "pred_tab2_model_performance.json"))
    assert restored_rec is not None and restored_rec["layout"].get("sidewaystable") is True

    # Verify prompt formatter includes NOT IN TABLE & PROHIBITION lines
    prompt_block = format_display_schemas_for_prompt(schemas)
    assert "FROZEN DISPLAY SCHEMAS" in prompt_block
    assert "NOT IN TABLE" in prompt_block
    assert "accuracy" in prompt_block
    assert "PROHIBITION" in prompt_block


def test_optional_haiku_vision_audit_parses_findings_and_degrades_gracefully(tmp_path: Path) -> None:
    # Create a tiny valid 1x1 PNG file so _render_figure_crop accepts it directly
    png_bytes = (
        b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
        b"\x08\x02\x00\x00\x00\x90wS\xde\x00\x00\x00\x0cIDATx\x9cc\xf8\xcf\xc0"
        b"\x00\x00\x03\x01\x01\x00\x18\xdd\x8d\xb0\x00\x00\x00\x00IEND\xaeB`\x82"
    )
    (tmp_path / "fig_a.png").write_bytes(png_bytes)
    (tmp_path / "fig_b.png").write_bytes(png_bytes)
    figs = [
        {"display_id": "fig_a", "graphic": "fig_a.png", "graphic_exists": True, "caption": "ROC curve"},
        {"display_id": "fig_b", "graphic": "fig_b.png", "graphic_exists": True, "caption": "Calibration"},
    ]

    calls: list[str] = []

    def fake_vision(prompt: str, image_path: str) -> str:
        calls.append(image_path)
        if image_path.endswith("fig_a.png"):
            return json.dumps(
                {
                    "issues": [
                        {"checklist_item": "overlapping labels", "true": True, "detail": "Axis tick labels overlap."},
                        {"checklist_item": "clipped or overflowing content", "true": False, "detail": "None."},
                    ]
                }
            )
        raise RuntimeError("simulated transient vision error")

    summary = audit_figures_with_vision(
        figs,
        output_dir=str(tmp_path),
        crops_dir=str(tmp_path / "_display_preview" / "crops"),
        vision_caller=fake_vision,
    )
    assert len(calls) == 2
    assert summary["ran"] is True
    assert summary["n_audited"] == 1
    assert summary["n_issues"] == 1
    assert len(summary["errors"]) == 1
    assert figs[0]["vision_audit"]["n_issues"] == 1
    assert figs[1]["vision_audit"]["ran"] is False


@pytest.mark.skipif(shutil.which("pdflatex") is None, reason="pdflatex not installed")
def test_real_pdflatex_preview_compile_on_psychometrics_tables(tmp_path: Path) -> None:
    spec, dr, res = _sample_psy_artifacts()
    schemas = run_display_subgraph(
        output_dir=str(tmp_path),
        research_spec=spec,
        results_object=res,
        data_report=dr,
        compile_preview=True,
        max_repair_loops=2,
        vision_audit=False,
    )
    assert schemas["summary"]["preview_compiled"] is True
    assert schemas["summary"]["all_tables_fit"] is True
    assert schemas["summary"]["n_tables"] == 4
    assert (tmp_path / "_display_preview" / "display_preview.pdf").is_file()
    # Ensure preview PDF stays inside _display_preview/, never polluting top-level output_dir
    top_pdfs = [f for f in os.listdir(tmp_path) if f.endswith(".pdf")]
    assert top_pdfs == []


def test_default_vision_caller_constructs_display_vision_agent(tmp_path: Path) -> None:
    """Regression test: _default_vision_caller uses BaseAgent(ctx, 'display_vision', cfg) cleanly."""
    import yaml
    from src.context import PipelineContext
    from src.display_subgraph import _default_vision_caller

    cfg = yaml.safe_load(Path("runs/v7_claude_default.yaml").read_text(encoding="utf-8"))
    ctx = PipelineContext(raw_data_path="", output_dir=str(tmp_path), task_type="psychometrics", dataset_name="els_2002")
    caller = _default_vision_caller(ctx, cfg)
    assert callable(caller)
