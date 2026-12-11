"""Batch 61 TDD unit tests: one-pass repair of all 5 defect classes from Pilot Step 2 (Round 113)."""
from __future__ import annotations

import copy
import json
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
import yaml

from src import (
    abstract_fallback,
    analysis_engine,
    dataset_docs,
    dataset_stage,
    decisions,
    derived_metrics,
    figure_contract,
    pre_critic_checks,
    registry_resolver,
    review_packet,
    spec_contract,
    table_checks,
    tables,
)
from src.agents.analyst import Analyst
from src.findings_memory import FindingsMemory, RunEntry
from src.orchestrator import Orchestrator


def _make_stage_design(
    raw_dir: Path,
    *,
    filename: str = "stu_survey.csv",
    rows: list[dict[str, object]],
    var_meta: dict[str, dict[str, object]],
    temporal_order: list[str] | None = None,
) -> tuple[dict[str, object], dataset_docs.DocumentCorpus, list[str]]:
    data_path = raw_dir / filename
    df = pd.DataFrame(rows)
    df.to_csv(data_path, index=False)
    doc_path = raw_dir / "guide.md"
    doc_path.write_text(
        "# Technical Guide\nStudent survey respondent file for psychometric and causal validation.\n",
        encoding="utf-8",
    )
    corpus = dataset_docs.load_documents([str(doc_path)], base_dir=raw_dir)
    var_by_name: dict[str, dict[str, object]] = {}
    for col in df.columns:
        meta = dict(var_meta.get(col) or {})
        meta.setdefault("name", col)
        meta.setdefault("label", f"Label for {col}")
        meta.setdefault("type", "numeric")
        meta.setdefault("measure", "ordinal")
        var_by_name[col] = meta
    design = {
        "rel_data_file": filename,
        "filename": filename,
        "is_sav": False,
        "temporal_order": list(temporal_order or ["w_base"]),
        "call1_subset": None,
        "var_by_name": var_by_name,
        "lower_to_name": {c.lower(): c for c in df.columns},
        "all_pv_vars": set(),
        "tier3_exact": set(),
        "dataset_title": {
            "display_name": "Synthetic Survey",
            "full_name": "Synthetic Student Survey 2022",
        },
        "cluster_id_variable": None,
        "id_variable": None,
        "documented_primary_weight": None,
        "documented_weights": [],
        "documented_replicate_design": None,
        "source_citation": "Synthetic Survey Technical Report (2022).",
    }
    return design, corpus, list(df.columns)


def test_psychometric_spec_synthesis_invariance_factor_sanitization_and_stage_validation(
    tmp_path: Path,
) -> None:
    rows = []
    for idx in range(80):
        grp = 1 if idx % 2 == 0 else 2
        base = (idx % 4) + 1
        rows.append(
            {
                "ITEM_AA": base,
                "ITEM_BB": ((idx + 1) % 4) + 1,
                "ITEM_CC": ((idx + 2) % 4) + 1,
                "ITEM_DD": ((idx + 3) % 4) + 1,
                "GRP_SEX": grp,
            }
        )
    var_meta = {
        col: {
            "measure": "ordinal",
            "value_labels": {
                "real_codes": [
                    [1, "Strongly disagree"],
                    [2, "Disagree"],
                    [3, "Agree"],
                    [4, "Strongly agree"],
                ]
            },
        }
        for col in ("ITEM_AA", "ITEM_BB", "ITEM_CC", "ITEM_DD")
    }
    var_meta["GRP_SEX"] = {
        "measure": "nominal",
        "value_labels": {"real_codes": [[1, "Female"], [2, "Male"]]},
    }
    design, corpus, header_cols = _make_stage_design(tmp_path, rows=rows, var_meta=var_meta)
    call2 = {
        "can_answer": True,
        "task_type": "psychometrics",
        "spec": {
            "research_question": "Does the anxiety scale show measurement invariance across student sex?",
            "scale_name": "Mathematics anxiety scale",
            "item_columns": ["ITEM_AA", "ITEM_BB", "ITEM_CC", "ITEM_DD"],
            # F1 matches table_checks._RAW_CODE_RE and must be sanitized on generated specs (M-5-a)
            "factor_model": "F1 =~ ITEM_AA + ITEM_BB + ITEM_CC + ITEM_DD",
            "grouping_vars": ["GRP_SEX"],
            # Omit P3 to verify M-3-a auto-inclusion when P2/P6 present; omit primary_analysis, estimator_plan, required_displays
            "method_battery": ["P1", "P2", "P4", "P5", "P6"],
            "grouping_levels": {"GRP_SEX": ["1", "2"]},
            "response_labels": {
                "Strongly disagree": 1,
                "Disagree": 2,
                "Agree": 3,
                "Strongly agree": 4,
            },
        },
        "variable_declarations": [
            {
                "name": col,
                "label": f"Anxiety item {col[-2:]}",
                "type": "ordinal",
                "value_codes": [1, 2, 3, 4],
                "citation": "file_declaration",
            }
            for col in ("ITEM_AA", "ITEM_BB", "ITEM_CC", "ITEM_DD")
        ]
        + [
            {
                "name": "GRP_SEX",
                "label": "Student sex",
                "type": "categorical",
                "protected_attribute": True,
                "value_codes": [1, 2],
                "citation": "file_declaration",
            }
        ],
    }

    reg, spec, subset_rows, _, _ = dataset_stage._build_spec_and_registry(
        dataset_name="gen_synth_psy",
        question="Does the anxiety scale show measurement invariance across student sex?",
        call2=call2,
        design=design,
        corpus=corpus,
        cli_subset=None,
        raw_data_dir=tmp_path,
    )
    assert subset_rows == 80
    assert spec["method_battery"] == ["P1", "P2", "P3", "P4", "P5", "P6"]
    assert spec["estimator_plan"]["primary"] == "WLSMV"
    assert spec["estimator_plan"]["ordinal_items"] is True
    assert spec["estimator_plan"]["numeric_sensitivity"] == "MLR"
    assert spec["primary_analysis"] == {
        "method": "P6",
        "label": "measurement invariance ladder (configural -> metric -> scalar) across grouping variables",
        "result_keys": ["measurement_results.P6_invariance.GRP_SEX"],
        "require_no_error": True,
    }
    # M-4-b: 2-populated-level grouping_levels stripped so code-vs-label never breaks comparison_levels
    assert "GRP_SEX" not in (spec.get("grouping_levels") or {})

    # M-5-a: factor LHS sanitized so table_checks._RAW_CODE_RE / _SNAKE_CASE_RE never trigger identifier_in_display
    lhs = spec["factor_model"].split("=~", 1)[0].strip()
    assert lhs != "F1"
    assert table_checks._RAW_CODE_RE.search(lhs) is None
    assert table_checks._SNAKE_CASE_RE.search(lhs) is None
    loadings_tbl = tables._build_loadings(
        {
            "measurement_results": {
                "P3_cfa": {
                    "loadings": [
                        {"item": "ITEM_AA", "factor": lhs, "loading": 0.81, "se": 0.03},
                        {"item": "ITEM_BB", "factor": lhs, "loading": 0.78, "se": 0.03},
                    ]
                }
            }
        },
        {},
        {"ITEM_AA": "Anxiety item AA", "ITEM_BB": "Anxiety item BB"},
        "psychometric",
    )
    assert loadings_tbl is not None
    rendered_cells = " ".join(cell for row in loadings_tbl["rows"] for cell in row)
    assert table_checks._RAW_CODE_RE.search(rendered_cells) is None
    assert table_checks._SNAKE_CASE_RE.search(rendered_cells) is None

    # M-3-a / Defect 3: required_displays includes psy_tab0_invariance and <= 7 main displays
    disp_ids_main = [d["id"] for d in spec["required_displays"] if d.get("main_text")]
    disp_ids_app = [d["id"] for d in spec["required_displays"] if not d.get("main_text")]
    assert "psy_tab0_invariance" in disp_ids_main
    assert "psy_tab2_fit" in disp_ids_main
    assert "psy_fig1_information" in disp_ids_main
    assert "psy_fig2_dif" in disp_ids_main
    assert len(disp_ids_main) <= 7
    assert "psy_fig_a1_loadings" in disp_ids_app

    # Stage validation runs psychometric_plan_from_spec and feasibility cleanly
    cfg = {"paths": {"raw_data": str(tmp_path)}}
    _, _, verdict = dataset_stage._validate_staged_outputs(
        reg,
        spec,
        dataset_name="gen_synth_psy",
        task_type="psychometrics",
        header_columns=header_cols,
        config=cfg,
    )
    assert verdict != "KILL"


def test_psychometric_continuous_items_derived_grouping_and_level_preflight(
    tmp_path: Path,
) -> None:
    rows = []
    for idx in range(60):
        rows.append(
            {
                "ITEM_AA": float(idx) * 0.5 + 10.0,
                "ITEM_BB": float(idx) * 0.4 + 12.0,
                "ITEM_CC": float(idx) * 0.6 + 8.0,
                "GRP_CONST": 1,
                "GRP_MULTI": (idx % 4) + 1,
                "RAW_SCORE": float(idx),
            }
        )
    var_meta = {
        "ITEM_AA": {"measure": "scale"},
        "ITEM_BB": {"measure": "scale"},
        "ITEM_CC": {"measure": "scale"},
        "GRP_CONST": {"measure": "nominal"},
        "GRP_MULTI": {"measure": "nominal"},
        "RAW_SCORE": {"measure": "scale"},
    }
    design, corpus, header_cols = _make_stage_design(tmp_path, rows=rows, var_meta=var_meta)

    # 1. Continuous items without grouping_vars + snake_case factor LHS -> MLR primary + P3 primary_analysis
    call2_cont = {
        "can_answer": True,
        "task_type": "psychometrics",
        "spec": {
            "research_question": "What is the factor structure of the continuous subscores?",
            "scale_name": "Continuous subscore battery",
            "item_columns": ["ITEM_AA", "ITEM_BB", "ITEM_CC"],
            "factor_model": "math_anxiety =~ ITEM_AA + ITEM_BB + ITEM_CC",
            "grouping_vars": [],
            # Include P4/P5 in input to verify Diff-M-1 strips discrete-only methods on continuous items
            "method_battery": ["P1", "P2", "P3", "P4", "P5"],
        },
        "variable_declarations": [
            {"name": c, "label": f"Subscore {c[-2:]}", "type": "continuous", "citation": "file_declaration"}
            for c in ("ITEM_AA", "ITEM_BB", "ITEM_CC")
        ],
    }
    reg_c, spec_c, _, _, _ = dataset_stage._build_spec_and_registry(
        dataset_name="gen_cont_psy",
        question="What is the factor structure?",
        call2=call2_cont,
        design=design,
        corpus=corpus,
        cli_subset=None,
        raw_data_dir=tmp_path,
    )
    assert spec_c["estimator_plan"]["primary"] == "MLR"
    assert spec_c["estimator_plan"]["ordinal_items"] is False
    assert spec_c["method_battery"] == ["P1", "P2", "P3"]
    assert "psy_tab1_items" not in [d["id"] for d in spec_c["required_displays"]]
    assert spec_c["primary_analysis"]["method"] == "P3"
    assert "estimator_requirement" not in spec_c["primary_analysis"]
    lhs_c = spec_c["factor_model"].split("=~", 1)[0].strip()
    assert table_checks._SNAKE_CASE_RE.search(lhs_c) is None
    dataset_stage._validate_staged_outputs(
        reg_c,
        spec_c,
        dataset_name="gen_cont_psy",
        task_type="psychometrics",
        header_columns=header_cols,
        config={"paths": {"raw_data": str(tmp_path)}},
    )
    # Diff-M-1: run_psychometric_battery omits response_distribution on continuous >20-unique indicators
    cont_plan = analysis_engine.psychometric_plan_from_spec(
        {"item_columns": ["ITEM_AA", "ITEM_BB", "ITEM_CC"], "factor_model": spec_c["factor_model"], "method_battery": ["P1", "P3"], "primary_analysis": "P3", "estimator_plan": spec_c["estimator_plan"]},
        header_cols,
    )
    cont_df = pd.DataFrame(rows)
    monkeypatch_helpers = SimpleNamespace(
        psy_ctt=lambda frame: {"cronbach_alpha": 0.92, "items": [{"item": c, "mean": float(frame[c].mean())} for c in frame.columns]},
        psy_cfa=lambda frame, model, ordered=None: {"estimator": "MLR", "fit": {"cfi": 0.99}, "loadings": []},
    )
    orig_helpers = analysis_engine._helpers
    analysis_engine._helpers = lambda: monkeypatch_helpers
    try:
        cont_meas = analysis_engine.run_psychometric_battery(cont_df, cont_plan)
    finally:
        analysis_engine._helpers = orig_helpers
    assert all(
        "response_distribution" not in it
        for it in cont_meas["measurement_results"]["P1_ctt"]["items"]
    )

    # 2. Derived grouping variable (M-4-a): _validate_staged_outputs passes [*header_columns, *derived_map.keys()]
    call2_derived = copy.deepcopy(call2_cont)
    call2_derived["spec"]["grouping_vars"] = ["DERIVED_HIGH"]
    call2_derived["spec"]["method_battery"] = ["P1", "P2", "P3", "P5", "P6"]
    call2_derived["spec"]["derived_variables"] = [
        {
            "name": "DERIVED_HIGH",
            "label": "High baseline score group",
            "type": "binary",
            "source_columns": ["RAW_SCORE"],
            "recipe": {
                "version": 1,
                "kind": "threshold",
                "operator": "ge",
                "value": 25.0,
                "missing_rule": "propagate_na",
                "output_labels": {"0": "Lower score", "1": "Higher score"},
            },
        }
    ]
    call2_derived["variable_declarations"].append(
        {"name": "RAW_SCORE", "label": "Baseline score", "type": "continuous", "citation": "file_declaration"}
    )
    reg_d, spec_d, _, _, _ = dataset_stage._build_spec_and_registry(
        dataset_name="gen_deriv_psy",
        question="Does invariance hold across derived score groups?",
        call2=call2_derived,
        design=design,
        corpus=corpus,
        cli_subset=None,
        raw_data_dir=tmp_path,
    )
    dataset_stage._validate_staged_outputs(
        reg_d,
        spec_d,
        dataset_name="gen_deriv_psy",
        task_type="psychometrics",
        header_columns=header_cols,
        config={"paths": {"raw_data": str(tmp_path)}},
    )

    # 3. Degenerate (<2 levels) grouping variable refused at stage time (M-4-b)
    call2_deg = copy.deepcopy(call2_cont)
    call2_deg["spec"]["grouping_vars"] = ["GRP_CONST"]
    call2_deg["spec"]["method_battery"] = ["P1", "P3", "P6"]
    call2_deg["variable_declarations"].append(
        {"name": "GRP_CONST", "label": "Constant group", "type": "categorical", "citation": "file_declaration"}
    )
    with pytest.raises(dataset_stage.DatasetStageStop) as exc_deg:
        dataset_stage._build_spec_and_registry(
            dataset_name="gen_deg_psy",
            question="Does invariance hold?",
            call2=call2_deg,
            design=design,
            corpus=corpus,
            cli_subset=None,
            raw_data_dir=tmp_path,
        )
    assert exc_deg.value.code == "degenerate_grouping_variable"

    # 4. Multilevel (>2 levels) grouping variable without grouping_levels refused at stage time (M-4-b)
    call2_multi = copy.deepcopy(call2_cont)
    call2_multi["spec"]["grouping_vars"] = ["GRP_MULTI"]
    call2_multi["spec"]["method_battery"] = ["P1", "P3", "P6"]
    call2_multi["variable_declarations"].append(
        {"name": "GRP_MULTI", "label": "Quartile group", "type": "categorical", "citation": "file_declaration"}
    )
    with pytest.raises(dataset_stage.DatasetStageStop) as exc_multi:
        dataset_stage._build_spec_and_registry(
            dataset_name="gen_multi_psy",
            question="Does invariance hold across quartiles?",
            call2=call2_multi,
            design=design,
            corpus=corpus,
            cli_subset=None,
            raw_data_dir=tmp_path,
        )
    assert exc_multi.value.code == "untyped_multilevel_grouping"


def test_causal_soo_and_itr_spec_synthesis_and_stage_validation(tmp_path: Path) -> None:
    rows = [
        {
            "TREAT_BIN": idx % 2,
            "OUT_CONT": float(idx) * 0.3 + (1.5 if idx % 2 else 0.0),
            "COV_ONE": float(idx % 5),
            "COV_TWO": float((idx + 2) % 4),
        }
        for idx in range(80)
    ]
    var_meta = {
        "TREAT_BIN": {"measure": "nominal"},
        "OUT_CONT": {"measure": "scale"},
        "COV_ONE": {"measure": "scale"},
        "COV_TWO": {"measure": "scale"},
    }
    design, corpus, header_cols = _make_stage_design(tmp_path, rows=rows, var_meta=var_meta)
    base_decls = [
        {"name": "TREAT_BIN", "label": "Program participation", "type": "binary", "value_codes": [0, 1], "citation": "file_declaration"},
        {"name": "OUT_CONT", "label": "Achievement score", "type": "continuous", "citation": "file_declaration"},
        {"name": "COV_ONE", "label": "Prior motivation", "type": "continuous", "citation": "file_declaration"},
        {"name": "COV_TWO", "label": "Socioeconomic index", "type": "continuous", "citation": "file_declaration"},
    ]

    # causal_soo with ATE + invalid M2 -> normalized to M4, secondary_methods without M2, validated via plan_from_spec (M-3-c, S4)
    call2_soo = {
        "can_answer": True,
        "task_type": "causal_soo",
        "spec": {
            "research_question": "What is the average effect of program participation on achievement?",
            "treatment": {"variable": "TREAT_BIN", "operationalization": "1 vs 0"},
            "outcome": {"variable": "OUT_CONT", "type": "continuous"},
            "adjustment_set": ["COV_ONE", "COV_TWO"],
            "target_estimand_hint": "ATE",
            "primary_method": "M2",
            "secondary_methods": ["M2", "M3", "M4"],
            "primary_analysis": "M2",
        },
        "variable_declarations": base_decls,
    }
    reg_soo, spec_soo, _, _, _ = dataset_stage._build_spec_and_registry(
        dataset_name="gen_synth_soo",
        question="What is the average effect?",
        call2=call2_soo,
        design=design,
        corpus=corpus,
        cli_subset=None,
        raw_data_dir=tmp_path,
    )
    assert spec_soo["estimand"] == "ATE"
    assert spec_soo["primary_method"] == "M4"
    assert "M2" not in spec_soo["secondary_methods"]
    assert spec_soo["comparator_method"] == "M1"
    assert spec_soo["primary_analysis"]["method"] == "M4"
    assert spec_soo["primary_analysis"]["result_keys"] == [
        "estimates.M4.point_estimate",
        "estimates.M4.se",
        "estimates.M4.ci_lower",
        "estimates.M4.ci_upper",
    ]
    dataset_stage._validate_staged_outputs(
        reg_soo,
        spec_soo,
        dataset_name="gen_synth_soo",
        task_type="causal_soo",
        header_columns=header_cols,
        config={"paths": {"raw_data": str(tmp_path)}},
    )

    # Diff-M-2: ATT causal_soo stamps spec["estimand"] == "ATT" so FORMULATING/PLAN_SPEC_KEYS keep M2 valid
    call2_att = copy.deepcopy(call2_soo)
    call2_att["spec"]["target_estimand_hint"] = "ATT: average effect on the treated"
    call2_att["spec"]["primary_method"] = "M2"
    call2_att["spec"]["primary_analysis"] = "M2"
    _, spec_att, _, _, _ = dataset_stage._build_spec_and_registry(
        dataset_name="gen_synth_att",
        question="What is the effect on treated students?",
        call2=call2_att,
        design=design,
        corpus=corpus,
        cli_subset=None,
        raw_data_dir=tmp_path,
    )
    assert spec_att["estimand"] == "ATT"
    assert spec_att["primary_method"] == "M2"
    spec_after_pf = analysis_engine.plan_spec(
        {"task_type": "causal_soo"}, spec_att, keys=analysis_engine.PLAN_SPEC_KEYS
    )
    assert spec_after_pf["estimand"] == "ATT"

    # causal_itr synthesizes canonical M7 primary_analysis with gain CI keys (M-3-c)
    call2_itr = {
        "can_answer": True,
        "task_type": "causal_itr",
        "spec": {
            "research_question": "Which students benefit most from program participation?",
            "treatment": {"variable": "TREAT_BIN", "operationalization": "1 vs 0"},
            "outcome": {"variable": "OUT_CONT", "type": "continuous"},
            "adjustment_set": ["COV_ONE", "COV_TWO"],
            "rule_covariates": ["COV_ONE", "COV_TWO"],
            "target_estimand_hint": "ATE",
            "primary_method": "M6",
        },
        "variable_declarations": base_decls,
    }
    reg_itr, spec_itr, _, _, _ = dataset_stage._build_spec_and_registry(
        dataset_name="gen_synth_itr",
        question="Which students benefit most?",
        call2=call2_itr,
        design=design,
        corpus=corpus,
        cli_subset=None,
        raw_data_dir=tmp_path,
    )
    assert spec_itr["primary_analysis"] == {
        "method": "M7",
        "label": (
            "cross-fitted policy-value evaluation of the learned pre-treatment "
            "assignment rule: value gain versus the best constant assignment rule, "
            "with its cluster-bootstrap confidence interval"
        ),
        "result_keys": [
            "estimates.M7.value_gain_vs_best_constant",
            "estimates.M7.gain_ci_lower",
            "estimates.M7.gain_ci_upper",
        ],
        "require_no_error": True,
    }
    assert "M7" in spec_itr["secondary_methods"]
    itr_disp_ids = [d["id"] for d in spec_itr["required_displays"]]
    assert "itr_fig2_policy_tree" in itr_disp_ids
    assert "itr_tab3_subgroups" not in itr_disp_ids
    from src import itr_contract

    degen_res = itr_contract.ensure_itr_display_status(
        {"estimates": {"M6": {"status": "degenerate", "tree_depth": 0}}}, spec_itr
    )
    assert degen_res["display_status"]["itr_fig2_policy_tree"]["status"] == "not_estimable"
    dataset_stage._validate_staged_outputs(
        reg_itr,
        spec_itr,
        dataset_name="gen_synth_itr",
        task_type="causal_itr",
        header_columns=header_cols,
        config={"paths": {"raw_data": str(tmp_path)}},
    )
    tex_itr = (
        "\\begin{abstract}The estimated policy value gain was "
        "\\val{results.estimates.M7.value_gain_vs_best_constant} "
        "(95\\% CI [\\val{results.estimates.M7.gain_ci_lower}, "
        "\\val{results.estimates.M7.gain_ci_upper}]).\\end{abstract}"
    )
    state_itr = abstract_fallback.abstract_primary_state(tex_itr, spec_itr)
    assert state_itr["satisfied"] is True


def test_psychometric_plan_from_spec_handles_str_and_mapping_primary() -> None:
    base_spec = {
        "item_columns": ["ITEM_AA", "ITEM_BB", "ITEM_CC"],
        "factor_model": "FACA =~ ITEM_AA + ITEM_BB + ITEM_CC",
        "method_battery": ["P1", "P2", "P3"],
        "primary_analysis": "P3",
    }
    plan = analysis_engine.psychometric_plan_from_spec(
        base_spec, ["ITEM_AA", "ITEM_BB", "ITEM_CC"]
    )
    assert plan.primary == "P3"

    dict_spec = dict(base_spec, primary_analysis={"method": "P3"})
    assert (
        analysis_engine.psychometric_plan_from_spec(
            dict_spec, ["ITEM_AA", "ITEM_BB", "ITEM_CC"]
        ).primary
        == "P3"
    )

    with pytest.raises(analysis_engine.EngineError):
        analysis_engine.psychometric_plan_from_spec(
            dict(base_spec, primary_analysis="P6"), ["ITEM_AA", "ITEM_BB", "ITEM_CC"]
        )
    with pytest.raises(analysis_engine.EngineError):
        analysis_engine.psychometric_plan_from_spec(
            dict(base_spec, primary_analysis=""), ["ITEM_AA", "ITEM_BB", "ITEM_CC"]
        )


def test_abstract_fallback_supports_dif_primary_result_type(tmp_path: Path) -> None:
    spec = {
        "task_type": "psychometrics",
        "primary_analysis": {
            "method": "P5",
            "label": "ordinal logistic differential item functioning across student sex",
            "result_keys": ["measurement_results.P5_dif.GRP_SEX"],
            "require_no_error": True,
        },
    }
    assert "dif" in abstract_fallback.primary_result_types(spec)
    assert (
        abstract_fallback.classify_result_key(
            "results.measurement_results.P5_dif.GRP_SEX.items.0.delta_pseudo_r2"
        )
        == "dif"
    )
    (tmp_path / "research_spec.json").write_text(json.dumps(spec), encoding="utf-8")
    (tmp_path / "numbers.tex").write_text(
        "\\expandafter\\newcommand\\csname num@results.measurement_results.P5_dif.GRP_SEX.items.0.delta_pseudo_r2\\endcsname{0.004}\n"
        "\\expandafter\\newcommand\\csname num@results.measurement_results.P5_dif.GRP_SEX.n\\endcsname{4185}\n",
        encoding="utf-8",
    )
    tex = "\\begin{abstract}We test differential item functioning.\\end{abstract}"
    updated_tex, rec = abstract_fallback.ensure_abstract_primary_result(tex, str(tmp_path))
    assert rec["inserted"] is True
    assert abstract_fallback.abstract_primary_state(updated_tex, spec)["satisfied"] is True


def test_decisions_omits_false_no_dif_sentence_when_zero_items_evaluated() -> None:
    empty_dif_results = {
        "measurement_results": {
            "P5_dif": {"GRP_SEX": {"items": [], "n": 0}},
        }
    }
    assert decisions._dif_items_evaluated(empty_dif_results) is False
    decided = decisions.compute_decisions(empty_dif_results)
    s_none = decisions.decision_sentences(decided, dif_evaluated=False)
    assert "dif_flagged_items" not in s_none
    # Default dif_evaluated=True preserves legacy direct unit-test behavior
    s_default = decisions.decision_sentences(decided)
    assert s_default["dif_flagged_items"] == "No item was flagged for differential item functioning."

    real_dif_results = {
        "measurement_results": {
            "P5_dif": {"GRP_SEX": {"items": [{"item": "ITEM_AA", "flagged": False}], "n": 200}},
        }
    }
    assert decisions._dif_items_evaluated(real_dif_results) is True


def test_tables_and_figure_contract_mlr_vs_wlsmv_model_labels() -> None:
    assert (
        tables._fit_model_label("P3_cfa", {"estimator": "MLR", "fit": {"cfi": 0.98}})
        == "Confirmatory factor analysis (MLR)"
    )
    assert (
        tables._fit_model_label("P3_cfa", {"estimator": "WLSMV", "fit": {"cfi": 0.99}})
        == "Ordinal confirmatory factor analysis (WLSMV)"
    )
    assert (
        tables._fit_model_label("P3_cfa", {"fit": {"cfi": 0.99}})
        == "Ordinal confirmatory factor analysis (WLSMV)"
    )
    _, kwargs_mlr = figure_contract._fallback_loadings(
        {"id": "psy_fig1_loadings", "title": "Standardized Loadings"},
        {
            "measurement_results": {
                "P3_cfa": {
                    "estimator": "MLR",
                    "n": 300,
                    "loadings": [{"item": "ITEM_AA", "est_std": 0.77, "se": 0.04}],
                }
            }
        },
        {},
        {"ITEM_AA": "Item AA"},
        "psychometric",
    )
    assert kwargs_mlr["model"] == "Confirmatory factor analysis (MLR)"

    _, kwargs_wlsmv = figure_contract._fallback_loadings(
        {"id": "psy_fig1_loadings", "title": "Standardized Loadings"},
        {
            "measurement_results": {
                "P3_cfa": {
                    "estimator": "WLSMV",
                    "n": 300,
                    "loadings": [{"item": "ITEM_AA", "est_std": 0.77, "se": 0.04}],
                }
            }
        },
        {},
        {"ITEM_AA": "Item AA"},
        "psychometric",
    )
    assert kwargs_wlsmv["model"] == "Ordinal confirmatory factor analysis (WLSMV)"


def test_analyst_extract_code_block_symtable_backward_notebook_join_and_prompt_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fence = "`" * 3

    def _py(body: str) -> str:
        return f"{fence}python\n{body}\n{fence}\n"

    # Blocks 0 and 1 are exploratory inspection blocks (Block 1 even has an unbound look_df!)
    blk0 = "import os\nprint(os.listdir('.'))"
    blk1 = "import pandas as pd\nprint(look_df.columns[0])"
    # Block 2 loads data/setup
    blk2 = "import json\nraw_scores = [1, 2, 3, 4]"
    # Block 3 computes P1 using function + list comprehension lexical scopes
    blk3 = (
        "def compute_summary(vals):\n"
        "    doubled = [v * 2 for v in vals]\n"
        "    return sum(doubled) / len(doubled)\n"
        "p1_summary = {'mean_doubled': compute_summary(raw_scores)}"
    )
    # Block 4 is an unused scratch cell
    blk4 = "unused_scratch = 42"
    # Block 5 writes results.json referencing p1_summary and json from Blocks 2 & 3
    blk5 = (
        "results = {'measurement_results': {'P1_ctt': p1_summary}}\n"
        "with open('results.json', 'w', encoding='utf-8') as fh:\n"
        "    json.dump(results, fh)"
    )

    reply = (
        "Inspect workspace:\n"
        + _py(blk0)
        + "Inspect look_df:\n"
        + _py(blk1)
        + "Setup inputs:\n"
        + _py(blk2)
        + "Compute P1:\n"
        + _py(blk3)
        + "Scratch:\n"
        + _py(blk4)
        + "Write final output:\n"
        + _py(blk5)
    )
    extracted = Analyst._extract_code_block(reply)
    assert blk0 not in extracted
    assert blk1 not in extracted
    assert blk4 not in extracted
    assert extracted == "\n\n".join([blk2, blk3, blk5])

    monkeypatch.chdir(tmp_path)
    ns: dict[str, object] = {}
    exec(extracted, ns)  # noqa: S102
    written = json.loads((tmp_path / "results.json").read_text(encoding="utf-8"))
    assert written["measurement_results"]["P1_ctt"]["mean_doubled"] == 5.0

    # _log_code_block_choice handles joined multi-cell blocks without ValueError
    dummy_agent = SimpleNamespace(
        ctx=SimpleNamespace(log=[]),
        agent_name="Analyst",
        _python_blocks=Analyst._python_blocks,
    )
    Analyst._log_code_block_choice(dummy_agent, reply, extracted)
    assert len(dummy_agent.ctx.log) == 1
    assert "joined 3 blocks" in dummy_agent.ctx.log[0]["message"]

    # Lexical-scope guard: self-contained script with comprehensions/functions/try-except does NOT join blk1
    self_contained = (
        "import json\n"
        "def helper(items):\n"
        "    return {k: v for k, v in items}\n"
        "try:\n"
        "    payload = helper([('ok', 1)])\n"
        "except Exception as err:\n"
        "    payload = {'err': str(err)}\n"
        "with open('results.json', 'w', encoding='utf-8') as handle:\n"
        "    json.dump(payload, handle)"
    )
    assert Analyst._extract_code_block(_py(blk1) + _py(self_contained)) == self_contained

    # Diff-S-2: in-place subscript/method mutation cells (results['k'] = ..., results.update(...)) are retained
    mut_init = "import json\nresults = {'measurement_results': {}}"
    mut_mid_one = "results['measurement_results']['P1_ctt'] = {'cronbach_alpha': 0.91}"
    mut_mid_two = "results.update({'analytic_n': 250})"
    mut_final = "with open('results.json', 'w', encoding='utf-8') as fh:\n    json.dump(results, fh)"
    mut_reply = _py(blk0) + _py(mut_init) + _py(mut_mid_one) + _py(mut_mid_two) + _py(mut_final)
    mut_joined = Analyst._extract_code_block(mut_reply)
    assert mut_joined == "\n\n".join([mut_init, mut_mid_one, mut_mid_two, mut_final])

    # Generated-run Analyst prompt guard (preserves b54c _build_user_message pins; attaches guard at run time)
    spec_min = {"task_type": "psychometrics", "research_question": "Q?", "item_columns": ["ITEM_AA"]}
    analyst_gen = object.__new__(Analyst)
    analyst_gen.config = {"pipeline": {"mlp_enabled": True}, "class_imbalance": {}}
    analyst_gen.ctx = SimpleNamespace(
        output_dir=str(tmp_path),
        dataset_name="gen_synth_psy",
        run_registry={"path": "registry.yaml", "sha256": "a" * 64, "source": "registry.yaml"},
        log=[],
    )
    msg_gen = analyst_gen._build_user_message({"analytic_n": 100}, spec_min, None)
    assert "SINGLE SCRIPT ONLY" not in msg_gen
    assert "SINGLE SCRIPT ONLY" in analyst_gen._with_generated_script_guard(msg_gen)

    analyst_hw = object.__new__(Analyst)
    analyst_hw.config = {"pipeline": {"mlp_enabled": True}, "class_imbalance": {}}
    analyst_hw.ctx = SimpleNamespace(
        output_dir=str(tmp_path),
        dataset_name="hsls09_public",
        run_registry=None,
        log=[],
    )
    msg_hw = analyst_hw._build_user_message({"analytic_n": 100}, spec_min, None)
    assert analyst_hw._with_generated_script_guard(msg_hw) == msg_hw


def test_orchestrator_psychometric_headline_cleanup_and_grouping_levels_mapping(
    tmp_path: Path,
) -> None:
    reg_dict = {
        "name": "gen_lvl_test",
        "display_name": "Level Test",
        "full_name": "Level Mapping Test",
        "tier": "draft",
        "data_file": "stu.csv",
        "levels": {"student": 40},
        "temporal_order": ["w_base"],
        "survey_design": {
            "weights": {"available": False, "reason": "unweighted"},
            "replicate_weights": {"available": False, "reason": "none"},
            "cluster": {"available": False},
        },
        "variables": {
            "outcomes": [],
            "predictors": {
                "substantive": [
                    {"name": "ITEM_AA", "label": "Item AA", "type": "ordinal"},
                    {"name": "ITEM_BB", "label": "Item BB", "type": "ordinal"},
                    {"name": "ITEM_CC", "label": "Item CC", "type": "ordinal"},
                ],
                "demographic": [
                    {
                        "name": "GRP_SES",
                        "label": "SES tertile",
                        "type": "categorical",
                        "protected_attribute": True,
                        "codebook": {
                            "value_codes": [1, 2, 3],
                            "real_value_labels": {"1": "Low", "2": "Middle", "3": "High"},
                        },
                    }
                ],
            },
        },
    }
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    (raw_dir / "stu.csv").write_text("ITEM_AA,ITEM_BB,ITEM_CC,GRP_SES\n1,2,3,1\n", encoding="utf-8")
    run_dir = tmp_path / "run_gen"
    run_dir.mkdir()
    reg_bytes = yaml.safe_dump(reg_dict, sort_keys=False).encode("utf-8")
    (run_dir / "registry.yaml").write_bytes(reg_bytes)
    reg_sha = registry_resolver.sha256_of(reg_bytes)
    rec = {"path": "registry.yaml", "sha256": reg_sha, "source": str(run_dir / "registry.yaml")}

    # DataEngineer wrote text labels ("Low", "Middle", "High") into items_analytic.csv while spec typed codes ["1", "3"]
    items_df = pd.DataFrame(
        {
            "ITEM_AA": [1, 2, 3, 4, 1, 2],
            "ITEM_BB": [2, 3, 4, 1, 2, 3],
            "ITEM_CC": [1, 1, 3, 4, 2, 4],
            "GRP_SES": ["Low", "Middle", "High", "Low", "High", "Middle"],
        }
    )
    items_path = run_dir / "items_analytic.csv"
    items_df.to_csv(items_path, index=False)

    # Case 1: Engine failure moves Analyst headline -> headline_analyst
    orch = object.__new__(Orchestrator)
    orch._log = lambda *a, **k: None
    orch.config = {"paths": {"raw_data": str(raw_dir)}}
    bad_spec = {
        "item_columns": ["ITEM_AA", "ITEM_BB", "ITEM_CC"],
        "factor_model": "FACA =~ ITEM_AA + ITEM_BB + ITEM_CC",
        "method_battery": ["P1", "P3"],
        "primary_analysis": "P6",  # invalid: not in battery -> EngineError
    }
    orch.ctx = SimpleNamespace(
        output_dir=str(run_dir),
        dataset_name="gen_lvl_test",
        run_registry=rec,
        research_spec=bad_spec,
        locked_research_spec=bad_spec,
    )
    with registry_resolver.activated(str(run_dir), rec):
        failed_out = orch._run_psychometric_engine(
            {"headline": "Unsourced Analyst claim", "measurement_results": {"P1_ctt": {"cronbach_alpha": 0.8}}},
            resumed=False,
        )
    assert "headline" not in failed_out
    assert failed_out["headline_analyst"] == "Unsourced Analyst claim"

    # Case 2 (M-4-b + S3): Active run_registry maps grouping_levels ["1", "3"] -> ["Low", "High"]
    # and on generated run without P6, stale Analyst headline is moved to headline_analyst
    good_spec = {
        "item_columns": ["ITEM_AA", "ITEM_BB", "ITEM_CC"],
        "factor_model": "FACA =~ ITEM_AA + ITEM_BB + ITEM_CC",
        "grouping_vars": ["GRP_SES"],
        "grouping_levels": {"GRP_SES": ["1", "3"]},
        "method_battery": ["P1", "P3", "P5"],
        "primary_analysis": {"method": "P3", "result_keys": ["measurement_results.P3_cfa.fit"]},
    }
    orch.ctx.research_spec = good_spec
    orch.ctx.locked_research_spec = good_spec

    def _fake_exec_run(*, code: str, output_dir: str, timeout_s: int) -> dict[str, object]:
        plan_rec = json.loads((Path(output_dir) / "engine_plan.json").read_text(encoding="utf-8"))
        plan_obj = analysis_engine.psychometric_plan_from_record(plan_rec["plan"])
        # Verify comparison_levels succeeds against the string-labeled items_analytic.csv!
        matched_levels = analysis_engine.comparison_levels(
            analysis_engine.group_labels(items_df["GRP_SES"]), "GRP_SES", plan_obj
        )
        assert matched_levels == ["Low", "High"]
        (Path(output_dir) / "engine_results.json").write_text(
            json.dumps(
                {
                    "status": "ok",
                    "kind": "psychometrics",
                    "fingerprint": plan_rec["fingerprint"],
                    "plan": plan_rec["plan"],
                    "measurement_results": {"P3_cfa": {"fit": {"cfi": 0.99}}},
                }
            ),
            encoding="utf-8",
        )
        return {"returncode": 0, "stderr": ""}

    orch._executor = SimpleNamespace(run=_fake_exec_run)
    with registry_resolver.activated(str(run_dir), rec):
        ok_out = orch._run_psychometric_engine(
            {
                "headline": "Stale MLR Analyst headline",
                "measurement_results": {"P3_cfa": {"fit": {"cfi": 0.91}}},
            },
            resumed=False,
        )
    assert ok_out["engine"]["status"] == "ok"
    assert "headline" not in ok_out
    assert ok_out["headline_analyst"] == "Stale MLR Analyst headline"


def test_derived_metrics_skips_bogus_auc_primary_metric_on_non_prediction() -> None:
    psy_res = {"measurement_results": {"P3_cfa": {"fit": {"cfi": 0.99}}}}
    derived_metrics.derive_canonical_estimates(psy_res)
    assert "primary_metric" not in psy_res

    cau_res = {"estimates": {"M4": {"point_estimate": 0.12}}}
    derived_metrics.derive_canonical_estimates(cau_res)
    assert "primary_metric" not in cau_res

    pred_res = {"all_models": {"LogisticRegression": {"auc": 0.76}}}
    derived_metrics.derive_canonical_estimates(pred_res)
    assert pred_res["primary_metric"] == "AUC"


def test_rq_calibration_reconciliation_and_pre_critic_pcc07(tmp_path: Path) -> None:
    # M1: reconcile_refined_research_question keeps GRM calibration when P4 is in locked method_battery
    locked_with_grm = {
        "task_type": "psychometrics",
        "research_question": "Does the anxiety scale show invariance across student sex?",
        "method_battery": ["P1", "P2", "P3", "P4", "P5", "P6"],
    }
    refined = {
        "research_question": (
            "Is the anxiety scale well calibrated as a graded response model and invariant across sex?"
        )
    }
    reconciled_ok, rec_ok = spec_contract.reconcile_refined_research_question(
        locked_with_grm, refined
    )
    assert rec_ok is None
    assert reconciled_ok["research_question"] == refined["research_question"]

    # Without P4 in method_battery, calibration promise is still reverted!
    locked_no_grm = {
        "task_type": "psychometrics",
        "research_question": "Does the anxiety scale show invariance across student sex?",
        "method_battery": ["P1", "P2", "P3", "P5", "P6"],
    }
    reconciled_rev, rec_rev = spec_contract.reconcile_refined_research_question(
        locked_no_grm, refined
    )
    assert rec_rev is not None
    assert reconciled_rev["research_question"] == locked_no_grm["research_question"]

    # pcc_07 accepts P4_grm in results_object, and rejects bare "step4" without P4_grm or calibration
    ctx_ok = SimpleNamespace(
        research_spec=refined,
        results_object={"measurement_results": {"P4_grm": {"marginal_reliability": 0.88}}},
        data_report={"validation_passed": True},
    )
    res_ok = pre_critic_checks.run_pre_critic_checks(
        ctx_ok, str(tmp_path), task_type="psychometrics"
    )
    assert not any(f.check_id == "pcc_07" for f in res_ok.failures)

    ctx_bad = SimpleNamespace(
        research_spec=refined,
        results_object={"step4": 1, "measurement_results": {"P1_ctt": {"cronbach_alpha": 0.90}}},
        data_report={"validation_passed": True},
    )
    res_bad = pre_critic_checks.run_pre_critic_checks(
        ctx_bad, str(tmp_path), task_type="psychometrics"
    )
    assert any(f.check_id == "pcc_07" for f in res_bad.failures)


def test_findings_memory_dataset_scoping_preserves_handwritten_and_isolates_generated() -> None:
    mem = FindingsMemory("dummy_memory.yaml")
    entry_hw = RunEntry(
        run_id="r_hw",
        dataset="hsls09_public",
        task_type="prediction",
        outcome_variable="OUT_HSLS",
        predictor_set=["FEAT_HSLS"],
        best_model="LogisticRegression",
        best_metric_value=0.78,
        primary_metric="AUC",
        verdict="PASS",
        quality_score=8,
        top_features=["FEAT_HSLS"],
        open_questions=["HSLS open question"],
        research_question="HSLS question?",
        timestamp="2026-11-01T00:00:00",
    )
    entry_gen = RunEntry(
        run_id="run_gen_pisa_usa",
        dataset="gen_pisa_usa",
        task_type="psychometrics",
        outcome_variable="SCALE_ANX",
        predictor_set=[],
        best_model="",
        best_metric_value=0.0,
        primary_metric="",
        verdict="PASS",
        quality_score=8,
        top_features=[],
        open_questions=["PISA open question"],
        research_question="PISA question?",
        timestamp="2026-11-26T00:00:00",
    )
    mem.add_run(entry_hw)
    mem.add_run(entry_gen)

    # RunEntry.to_dict() schema untouched (M2)
    assert set(entry_hw.to_dict().keys()) == {
        "run_id",
        "dataset",
        "task_type",
        "outcome_variable",
        "predictor_set",
        "best_model",
        "best_metric_value",
        "primary_metric",
        "verdict",
        "quality_score",
        "top_features",
        "open_questions",
        "research_question",
        "timestamp",
    }

    # Unscoped (hand-written default): includes both
    assert mem.get_studied_outcomes() == ["OUT_HSLS", "SCALE_ANX"]
    full_summary = mem.to_summary_str()
    assert "OUT_HSLS" in full_summary and "SCALE_ANX" in full_summary

    # Scoped to unseen generated dataset (including prefix-subset check "gen_pisa" != "gen_pisa_usa"): empty
    assert mem.get_studied_outcomes(dataset_name="gen_pisa") == []
    assert mem.to_summary_str(dataset_name="gen_pisa") == ""

    # Scoped to matching generated dataset: zero HSLS contamination
    assert mem.get_studied_outcomes(dataset_name="gen_pisa_usa") == ["SCALE_ANX"]
    pisa_summary = mem.to_summary_str(dataset_name="gen_pisa_usa")
    assert "SCALE_ANX" in pisa_summary
    assert "PISA open question" in pisa_summary
    assert "OUT_HSLS" not in pisa_summary
    assert "FEAT_HSLS" not in pisa_summary
    assert "HSLS open question" not in pisa_summary


def test_review_packet_unresolved_issues_truthful_with_and_without_draft_pdf(
    tmp_path: Path,
) -> None:
    dir_no_pdf = tmp_path / "no_pdf"
    dir_no_pdf.mkdir()
    p1 = review_packet.write_unresolved_issues(
        str(dir_no_pdf),
        review_report=None,
        status={"released": False, "reason": "primary_analysis_failed"},
    )
    txt_no_pdf = Path(p1).read_text(encoding="utf-8")
    assert "not** a finished paper" in txt_no_pdf
    assert "paper_draft_unresolved.pdf" not in txt_no_pdf
    assert "no draft PDF" in txt_no_pdf

    dir_with_pdf = tmp_path / "with_pdf"
    dir_with_pdf.mkdir()
    (dir_with_pdf / "paper_draft_unresolved.pdf").write_bytes(b"%PDF-1.4\n")
    p2 = review_packet.write_unresolved_issues(
        str(dir_with_pdf),
        review_report=None,
        status={"released": False, "reason": "critic_revise"},
    )
    txt_with_pdf = Path(p2).read_text(encoding="utf-8")
    assert "not** a finished paper" in txt_with_pdf
    assert "paper_draft_unresolved.pdf" in txt_with_pdf


def test_dif_ordinal_r_script_structure_guards() -> None:
    r_path = Path(__file__).resolve().parents[1] / "r_helpers" / "dif_ordinal.R"
    r_src = r_path.read_text(encoding="utf-8")
    assert "available_rest_mean" in r_src
    assert "0.5 * sum(" in r_src
    assert 'family = binomial("logit")' in r_src
    assert "Hess = FALSE" in r_src
    assert '"nan"' in r_src
    assert "length(out) == 0L" in r_src
