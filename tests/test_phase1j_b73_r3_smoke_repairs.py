"""Batch 73 (2026-12-06): WP8 Smoke Round 3 structural, contract, and cross-family prose/fact repairs.

Covers all five Batch 73 workstreams without paid calls, network access, or subprocesses:
1. B73-1 & B73-2: OutlineAgent null-metric / subgroup_att triggers and degenerate M6 policy-tree gating.
2. B73-3: Unconditional abstract Wave/Grade/CI masks, writer_contract runtime rules, and Finalize (d2) + Orchestrator deleted_refs preservation.
3. B73-4: Atomic flock FindingsMemory, DataEngineer class_balance validation (class_balance_analyst), and loadings_dotplot wrapping.
4. B73-5 (Psychometric & Prediction): Formatting/grammar polish and psychometric + prediction fact/prose repairs & conflicts.
5. B73-5 (Causal, ITR, & Pre-1j Gate): Causal/ITR fact/prose repairs & conflicts and pre-Phase-1j recorded-run compatibility.
"""
from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from src import (
    derived_metrics,
    fact_position,
    figure_checks,
    figure_contract,
    finalize,
    findings_memory,
    itr_contract,
    key_validation,
    latex_repair,
    numbers,
    orchestrator,
    plot_helpers,
    prose_checks,
    prose_style,
    released_facts,
    results_view,
    writer_contract,
)
from src.agents.outline_agent import OutlineAgent, _outline_research_spec
from src.agents.writer import Writer, _unbuilt_display_ids, _writer_research_spec
from src.context import PipelineContext


def _itr_spec() -> dict:
    return {
        "task_type": "causal_itr",
        "dataset": "hsls09_public",
        "outcome_variable": "X4EVRATNDCLG",
        "required_displays": [
            {"id": "itr_tab1_sample", "kind": "table", "title": "Sample and Splits", "required": True, "main_text": True},
            {
                "id": "itr_fig1_policy_values",
                "kind": "figure",
                "title": "Estimated Policy Values",
                "required": True,
                "main_text": True,
                "helper": "policy_values_plot",
                "estimand": "policy_value",
            },
            {
                "id": "itr_fig2_policy_tree",
                "kind": "figure",
                "title": "Learned Policy Tree",
                "required": True,
                "main_text": True,
                "helper": "policy_tree_plot",
                "estimand": "policy_rule",
            },
        ],
    }


def test_b73_1_and_b73_2_outline_triggers_and_degenerate_itr_gating(tmp_path: Path) -> None:
    pred_res = {
        "primary_metric": "AUC",
        "all_models": {
            "XGBoost": {"auc": 0.81},
            "Broken": {"auc": None, "estimable": False},
            "ElasticNet": {"auc": 0.78},
        },
        "subgroup_performance": {
            "X1RACE": {
                "White": {"auc": 0.82, "estimable": True},
                "TinyGroup": {"auc": 0.40, "estimable": False},
                "NullGroup": {"auc": None, "estimable": True},
                "Black": {"auc": 0.79, "estimable": True},
            }
        },
        "subgroup_att": None,
        "top_features": [{"feature": "X1MTHEFF"}],
    }
    trig_pred = OutlineAgent._detect_emphasis_triggers(pred_res, {}, dataset_name="hsls09_public")
    assert trig_pred["models_similar"] is False
    assert trig_pred["subgroup_gaps_over_5pct"] == []

    cau_res = {
        "all_models": None,
        "subgroup_performance": None,
        "subgroup_att": {
            "X1RACE": {
                "Black": {"att": 0.1271, "n_treated": 195, "low_n": False},
                "Asian": {"att": 0.0462, "n_treated": 310, "low_n": False},
                "unknown": {"att": 0.3500, "n_treated": 92, "low_n": False},
                "Underpowered": {"att": 0.4100, "n_treated": 19, "low_n": False},
                "LowN": {"att": -0.1200, "n_treated": 40, "low_n": True},
            }
        },
    }
    trig_cau = OutlineAgent._detect_emphasis_triggers(cau_res, {}, dataset_name="hsls09_public")
    assert trig_cau["subgroup_gaps_over_5pct"] == [{"attribute": "X1RACE", "gap": 0.0809}]

    spec = _itr_spec()
    bare_failed = {"estimates": {"M6": {"status": "failed", "tree_depth": None}}}
    itr_contract.ensure_itr_display_status(bare_failed, spec)
    assert itr_contract.contract_not_estimable(bare_failed) == {}

    deg_msg = (
        "M6 policy learning failed: degenerate policy rule: share_treated=1.000; "
        "report 'no meaningful targeting rule' per the M6 skill"
    )
    deg_res = {
        "analytic_n": 16487,
        "estimates": {
            "M6": {
                "status": "failed",
                "tree_depth": None,
                "policy_rule_text": "no meaningful targeting rule",
            },
            "M7": {
                "policy_value": 0.9594,
                "value_treat_all": 0.9625,
                "value_treat_none": 0.8455,
                "value_gain_vs_best_constant": -0.0031,
                "gain_ci_lower": -0.0051,
                "gain_ci_upper": -0.0011,
            },
        },
        "participant_flow": [{"stage": "M7 evaluation", "n": 10417}],
        "warnings": [deg_msg],
        "figures_generated": ["itr_fig1_policy_values.pdf", "itr_fig2_policy_tree.pdf"],
        "figures_metadata": [{"id": "itr_fig2_policy_tree", "file": "itr_fig2_policy_tree.pdf", "recorded": True}],
    }
    itr_contract.ensure_itr_display_status(deg_res, spec)
    ne = itr_contract.contract_not_estimable(deg_res)
    assert "itr_fig2_policy_tree" in ne
    assert "itr_fig2_policy_tree" in _unbuilt_display_ids(spec, results=deg_res)
    assert "itr_fig2_policy_tree" not in [
        d["id"] for d in _writer_research_spec(spec, results=deg_res)["required_displays"]
    ]
    assert "itr_fig2_policy_tree" not in [
        d["id"] for d in _outline_research_spec(spec, results=deg_res)["required_displays"]
    ]
    stub_writer = object.__new__(Writer)
    stub_writer.ctx = SimpleNamespace(output_dir=str(tmp_path))
    plan_blk = Writer._display_plan_block(stub_writer, spec, deg_res)
    assert "itr_fig2_policy_tree" not in plan_blk
    assert "fig:itr_fig2_policy_tree" not in latex_repair.planned_display_labels(
        "[[FIGURE:itr_fig2_policy_tree]]", spec, results=deg_res
    )

    (tmp_path / "itr_fig2_policy_tree.pdf").write_bytes(b"%PDF-1.4 stale\n")
    (tmp_path / "fig_itr_fig2_policy_tree.json").write_text(
        json.dumps({"id": "itr_fig2_policy_tree", "recorded": True}), encoding="utf-8"
    )
    (tmp_path / "data_report.json").write_text(json.dumps({"analytic_n": 16487}), encoding="utf-8")
    (tmp_path / "results.json").write_text(json.dumps(deg_res), encoding="utf-8")
    outcomes = {o["id"]: o for o in figure_contract.generate_missing_displays(spec, deg_res, str(tmp_path))}
    assert outcomes["itr_fig2_policy_tree"]["generated"] is False
    assert not (tmp_path / "itr_fig2_policy_tree.pdf").exists()
    assert not (tmp_path / "fig_itr_fig2_policy_tree.json").exists()
    assert "itr_fig2_policy_tree.pdf" not in Writer._available_figures(stub_writer, deg_res)
    assert "itr_fig2_policy_tree.pdf" not in figure_contract._figure_files(str(tmp_path), deg_res)
    dplan = figure_contract.display_plan(spec, deg_res)
    assert "itr_fig2_policy_tree" not in dplan["required"]
    _, asm_req, _ = finalize._display_plan_for_assembly(spec, deg_res)
    assert "itr_fig2_policy_tree" not in asm_req
    fc_findings = figure_checks.run_figure_checks(str(tmp_path), spec)
    assert [f for f in fc_findings if f.get("code") == "figure_metadata_missing"] == []

    fig1_entry = spec["required_displays"][1]
    _, fig1_kw = figure_contract._fallback_policy_values(
        fig1_entry, deg_res, {"analytic_n": 16487}, {}, "causal_itr"
    )
    assert fig1_kw["n"] == 10417
    assert fig1_kw["sample"] == "evaluated sample"

    # Should-1: dict-shaped participant_flow in _fallback_policy_values
    deg_res_dict_flow = dict(deg_res)
    deg_res_dict_flow["participant_flow"] = {"stages": {"evaluated": {"n": 10417}}}
    _, fig1_kw_dict = figure_contract._fallback_policy_values(
        fig1_entry, deg_res_dict_flow, {"analytic_n": 16487}, {}, "causal_itr"
    )
    assert fig1_kw_dict["n"] == 10417
    assert fig1_kw_dict["sample"] == "evaluated sample"

    # Must-5: Orchestrator._generate_missing_required_displays persists cleaned results.json when present_pdfs is non-empty
    orch_dir = tmp_path / "orch_ne"
    orch_dir.mkdir()
    (orch_dir / "itr_fig1_policy_values.pdf").write_bytes(b"%PDF-1.4 ok\n")
    (orch_dir / "fig_itr_fig1_policy_values.json").write_text(
        json.dumps({"id": "itr_fig1_policy_values", "file": "itr_fig1_policy_values.pdf", "recorded": True}),
        encoding="utf-8",
    )
    orch_res = {
        "analytic_n": 16487,
        "validation_passed": False,
        "engine": {"status": "ok"},
        "estimates": dict(deg_res["estimates"]),
        "warnings": list(deg_res["warnings"]),
        "figures_generated": ["itr_fig1_policy_values.pdf", "itr_fig2_policy_tree.pdf"],
        "figures_metadata": [
            {"id": "itr_fig1_policy_values", "file": "itr_fig1_policy_values.pdf", "recorded": True},
            {"id": "itr_fig2_policy_tree", "file": "itr_fig2_policy_tree.pdf", "recorded": True},
        ],
    }
    itr_contract.ensure_itr_display_status(orch_res, spec)
    (orch_dir / "results.json").write_text(json.dumps({"stale": True}), encoding="utf-8")
    stub_o = object.__new__(orchestrator.Orchestrator)
    stub_o.config = {}
    stub_o.ctx = PipelineContext(
        dataset_name="hsls09_public",
        raw_data_path="",
        output_dir=str(orch_dir),
        task_type="causal_itr",
        research_spec=spec,
        results_object=orch_res,
        data_report={"analytic_n": 16487},
    )
    stub_o._log = lambda *_a, **_kw: None
    stub_o._persist_results_object = lambda: (orch_dir / "results.json").write_text(
        json.dumps(stub_o.ctx.results_object), encoding="utf-8"
    )
    orchestrator.Orchestrator._generate_missing_required_displays(stub_o)
    persisted = json.loads((orch_dir / "results.json").read_text(encoding="utf-8"))
    assert persisted["figures_generated"] == ["itr_fig1_policy_values.pdf"]
    assert [m["id"] for m in persisted["figures_metadata"]] == ["itr_fig1_policy_values"]
    assert persisted["validation_passed"] is True


def test_b73_3_abstract_masks_writer_contract_and_recompile_deleted_refs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    abs_ok = (
        "In Wave-4, Grade~9, Round-6, and Cycle 8, \\val{results.analytic_n} students had "
        "a 95\\% CI [\\val{results.lo}, \\val{results.hi}], a $95\\%$ CI, and a 99 percent confidence interval."
    )
    kv_ok = key_validation.validate_section(
        abs_ok, ["results.analytic_n", "results.lo", "results.hi"], abstract=True
    )
    assert kv_ok.bare_numerals == []
    assert numbers.abstract_bare_numeral_findings("\\abstract{" + abs_ok + "}") == []

    abs_bad = "We analyzed 8 items across 4 categories with 0.81 reliability and $N = 412$."
    kv_bad = key_validation.validate_section(abs_bad, [], abstract=True)
    for tok in ("8", "4", "0.81", "412"):
        assert any(tok in b for b in kv_bad.bare_numerals)

    num_str = "## Verified numbers\n- results.estimates.M1.att = .029"
    wc_soo = writer_contract.writer_contract(
        str(tmp_path),
        {"estimates": {"M1": {"point_estimate": 0.029}}},
        tables=[],
        figures=[],
        numbers=num_str,
        data_report={},
        spec={"task_type": "causal_soo"},
    )
    assert {"models", "figures", "tables", "canonical_keys", "numbers", "blocks", "combined"} <= set(wc_soo.keys())
    assert wc_soo["numbers"] == num_str
    assert "Citation placement rule" in wc_soo["canonical_keys"]
    assert "Recorded causal sensitivity scope" in wc_soo["canonical_keys"]

    wc_with_sens = writer_contract.writer_contract(
        str(tmp_path),
        {"estimates": {"M1": {"point_estimate": 0.029}}, "sensitivity_adjustment": {"att_estimate": 0.025}},
        tables=[],
        figures=[],
        numbers=num_str,
        data_report={},
        spec={"task_type": "causal_soo"},
    )
    assert "Recorded causal sensitivity scope" not in wc_with_sens["canonical_keys"]

    # Must-3c: Finalize (d2) post_compile_source_recompile preserves deleted_refs & Orchestrator records them
    fin_dir = tmp_path / "fin"
    fin_dir.mkdir()
    filler = "Empirical context sentence with standard methods prose. " * 60
    orig_paper = (
        "\\documentclass{article}\n\\begin{document}\n\\section{Results}\n"
        + filler
        + "Keep this sentence. See Table~\\ref{tab:missing}.\n\\end{document}\n"
    )
    assert len(orig_paper) >= finalize.MIN_MANUSCRIPT_CHARS
    (fin_dir / "paper.tex").write_text(orig_paper, encoding="utf-8")
    (fin_dir / "results.json").write_text(json.dumps({"analytic_n": 100}), encoding="utf-8")
    (fin_dir / "data_report.json").write_text(json.dumps({"analytic_n": 100}), encoding="utf-8")
    calls = {"n": 0}
    del_entry = {
        "stage": "release_compile",
        "reason": "unresolved_reference",
        "sentence": "See Table~\\ref{tab:missing}.",
    }

    def _fake_compile(out_dir: str, _cfg: dict, _log):
        calls["n"] += 1
        p_tex = Path(out_dir) / "paper.tex"
        if calls["n"] == 1:
            before_sha = finalize._sha256_text(p_tex.read_text(encoding="utf-8"))
            p_tex.write_text(orig_paper.replace(" See Table~\\ref{tab:missing}.", ""), encoding="utf-8")
            after_sha = finalize._sha256_text(p_tex.read_text(encoding="utf-8"))
            return {
                "clean": True,
                "errors_before": 1,
                "errors_after": 0,
                "input_hashes": {"paper_tex": before_sha, "references_bib": None},
                "source_hashes_after_compile": {"paper_tex": after_sha, "references_bib": None},
                "sources_changed_during_compile": True,
                "repair": {"deleted_refs": [del_entry], "deleted_echoes": []},
            }
        cur_sha = finalize._sha256_text(p_tex.read_text(encoding="utf-8"))
        return {
            "clean": True,
            "errors_before": 0,
            "errors_after": 0,
            "input_hashes": {"paper_tex": cur_sha, "references_bib": None},
            "source_hashes_after_compile": {"paper_tex": cur_sha, "references_bib": None},
            "sources_changed_during_compile": False,
            "repair": {"deleted_refs": [], "deleted_echoes": []},
        }

    monkeypatch.setattr(finalize, "_compile_release", _fake_compile)
    fin_res = finalize.finalize_manuscript(
        SimpleNamespace(output_dir=str(fin_dir), results_object={"analytic_n": 100}, data_report={"analytic_n": 100}),
        {"verification": {"finalize": {"style_pass": False, "references": False, "prose_decimals": False, "assemble": False}}},
    )
    assert calls["n"] == 2
    assert fin_res["compile"]["recompiled_after_source_change"] is True
    assert fin_res["compile"]["repair"]["deleted_refs"] == [del_entry]

    stub_orch = object.__new__(orchestrator.Orchestrator)
    stub_orch.config = {"verification": {"enabled": False}}
    stub_orch.ctx = PipelineContext(
        dataset_name="hsls09_public",
        raw_data_path="",
        output_dir=str(fin_dir),
        task_type="prediction",
    )
    stub_orch._run_finalize = lambda: fin_res
    stub_orch._log = lambda *_a, **_kw: None
    stub_orch._save_checkpoint = lambda: None
    orchestrator.Orchestrator._run_verifying(stub_orch)
    assert any(
        d.get("sentence") == "See Table~\\ref{tab:missing}." and d.get("section") == "compile"
        for d in stub_orch.ctx.deleted_sentences
    )
    written_status = json.loads((fin_dir / "run_status.json").read_text(encoding="utf-8"))
    assert any(
        d.get("sentence") == "See Table~\\ref{tab:missing}." and d.get("section") == "compile"
        for d in written_status.get("deleted_sentences", [])
    )


def test_b73_4_atomic_findings_memory_class_balance_and_loadings_wrap(tmp_path: Path) -> None:
    mpath = tmp_path / "memory.yaml"
    batch_entries = [
        findings_memory.RunEntry(
            run_id=f"r3_cell_{i % 6}",
            dataset="hsls09_public",
            task_type="prediction",
            outcome_variable="Y",
            predictor_set=["X1"],
            best_model="XGBoost",
            best_metric_value=0.80 + 0.001 * i,
            primary_metric="AUC",
            verdict="PASS",
            quality_score=9,
            top_features=["X1TXMTSCOR"],
            open_questions=[f"Q{i}"],
            research_question=f"RQ{i}",
            timestamp="2026-12-06T12:00:00Z",
        )
        for i in range(8)
    ]
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda e: findings_memory.FindingsMemory.record_run_atomic(str(mpath), e), batch_entries))
    loaded = findings_memory.FindingsMemory.load(str(mpath))
    assert len(loaded.runs) == 6
    assert loaded.knowledge_graph.strong_predictors["X1TXMTSCOR"] == 6
    assert not list(tmp_path.glob("*.tmp"))

    cb_dir = tmp_path / "cb"
    cb_dir.mkdir()
    pd.DataFrame({"y": [1] * 76 + [0] * 24}).to_csv(cb_dir / "train_y.csv", index=False)
    pd.DataFrame({"y": [1] * 19 + [0] * 6}).to_csv(cb_dir / "test_y.csv", index=False)
    dr_bad = {"class_balance": {"class_0": 0.8263, "class_1": 0.1737}}
    res_empty: dict = {}
    derived_metrics.enrich_artifacts(str(cb_dir), res_empty, dr_bad)
    assert dr_bad["class_balance_analyst"] == {"class_0": 0.8263, "class_1": 0.1737}
    assert dr_bad["class_balance"]["class_1"] == 0.76
    assert dr_bad["class_balance"]["n_1"] == 95 and dr_bad["class_balance"]["n_0"] == 30
    assert fact_position.balance_sample(dr_bad) == "analytic"
    assert not any("class_balance_analyst" in e.key for e in numbers.inventory(res_empty, dr_bad))
    assert "class_balance_analyst" not in results_view.agent_data_report_view(dr_bad, res_empty)

    dr_strat = {"class_balance": {"class_0": 0.24, "class_1": 0.76}}
    derived_metrics.enrich_artifacts(str(cb_dir), {}, dr_strat)
    assert dr_strat["class_balance"]["n_1"] == 95 and dr_strat["class_balance"]["n_0"] == 30
    assert fact_position.balance_sample(dr_strat) == "analytic"

    fig_dir = tmp_path / "figs"
    fig_dir.mkdir()
    long_items = [
        {
            "item": f"Confidence in understanding the most difficult textbook material in advanced mathematics item {i} with extra words",
            "loading": 0.72 + 0.02 * i,
            "ci_lower": 0.69 + 0.02 * i,
            "ci_upper": 0.75 + 0.02 * i,
        }
        for i in range(5)
    ]
    sc = plot_helpers.loadings_dotplot(
        items=long_items,
        out_dir=str(fig_dir),
        id="psy_fig1_loadings",
        model="Confirmatory factor model",
        estimand="standardized_loading",
        sample="analytic sample",
        partition="full",
        n=1000,
        title="Standardized Loadings",
        note="Points show loadings.",
    )
    assert sc["collision_audit"]["collisions"] == []
    assert sc["tick_labels"] == [row["item"] for row in long_items]


def test_b73_5_psychometric_and_prediction_repairs_and_conflicts(tmp_path: Path) -> None:
    tables_dir = tmp_path / "tables"
    tables_dir.mkdir()
    (tables_dir / "psy_tab4_dif.json").write_text(
        json.dumps({"header": ["Item", "Delta R2", "p", "Flag"]}), encoding="utf-8"
    )
    (tables_dir / "psy_tab2_fit.json").write_text(
        json.dumps({"header": ["Model", "CFI", "TLI", "RMSEA", "SRMR"]}), encoding="utf-8"
    )
    (tables_dir / "pred_tab1_sample.json").write_text(
        json.dumps({"header": ["Partition", "n", "Outcome rate"]}), encoding="utf-8"
    )

    psy_res = {
        "canonical_keys": {},
        "measurement_results": {
            "invariance_rule": {"thresholds": {"delta_cfi": -0.01, "delta_rmsea": 0.015}},
            "P1_ctt": {
                "cronbach_alpha": 0.8962,
                "items": [
                    {"item": "I0", "mean": 2.98, "item_total_r": 0.68, "response_proportions": {"1": 0.1, "2": 0.2, "3": 0.4, "4": 0.3}},
                    {"item": "I1", "mean": 2.72, "item_total_r": 0.63, "response_proportions": {"1": 0.1, "2": 0.3, "3": 0.4, "4": 0.2}},
                    {"item": "I2", "mean": 2.36, "item_total_r": 0.46, "response_proportions": {"1": 0.2, "2": 0.4, "3": 0.3, "4": 0.1}},
                    {"item": "I3", "mean": 3.42, "item_total_r": 0.69, "response_proportions": {"1": 0.05, "2": 0.1, "3": 0.35, "4": 0.5}},
                ],
            },
            "P2_omega": {"omega_total": 0.9380},
            "P3_cfa": {
                "estimator": "WLSMV",
                "missing": "pairwise",
                "fit": {"cfi": 0.97, "tli": 0.94, "rmsea": 0.09},
                "fit_robust": {"cfi.robust": 0.95, "tli.robust": 0.89, "rmsea.robust": 0.13},
            },
            "P4_grm": {"marginal_reliability": 0.8712},
            "P5_dif": {
                "X1SEX": {
                    "rule": {"thresholds": {"p_overall": 0.01}},
                    "items": [
                        {"p_overall": 0.035, "p_nonuniform": 0.004},
                        {"p_overall": 0.023, "p_nonuniform": 0.009},
                        {"p_overall": 0.078, "p_nonuniform": 0.001},
                        {"p_overall": 0.358, "p_nonuniform": 0.250},
                    ],
                },
                "X1SESQ5": {
                    "items": [
                        {"p_overall": 0.001, "p_nonuniform": 0.18},
                        {"p_overall": 0.001, "p_nonuniform": 0.42},
                    ]
                },
            },
            "P6_invariance": {
                "X1SEX": {
                    "estimator": "WLSMV",
                    "missing": "pairwise",
                    "steps": [{"step": "scalar", "delta_cfi": -0.001, "delta_rmsea": -0.019}],
                }
            },
        },
        "all_models": {
            "XGBoost": {"auc": 0.809},
            "StackingEnsemble": {"auc": 0.807},
            "RandomForest": {"auc": 0.798},
            "LogisticRegression": {"auc": 0.788},
        },
        "subgroup_performance": {
            "X1RACE": {
                "White, non-Hispanic": {"auc": 0.832, "auc_ci_lower": 0.805, "auc_ci_upper": 0.858, "n": 1800, "estimable": True},
                "Black/African-American, non-Hispanic": {"auc": 0.769, "auc_ci_lower": 0.718, "auc_ci_upper": 0.819, "n": 320, "estimable": True},
                "Amer. Indian/Alaska Native, non-Hispanic": {"auc": 0.660, "n": 55, "estimable": True},
            }
        },
        "shap_mean_abs": 0.14,
    }
    psy_dr = {
        "dataset": "hsls09_public",
        "reverse_coding": {"state": "reversed", "items": {"I2": {"state": "reversed"}}},
        "missingness_summary": {
            "I0": {"pct_missing": 2.33},
            "I1": {"pct_missing": 1.98},
            "I2": {"pct_missing": 2.51},
        },
    }
    ents = numbers.inventory(psy_res, psy_dr)
    ntex = numbers.render_macros(ents)
    (tmp_path / "numbers.tex").write_text(ntex, encoding="utf-8")

    raw_tex = "\n\n".join(
        [
            "\\#\\# Contributions",
            "\\begin{verbatim}\n\\#\\# KeepVerbatim\n\\end{verbatim}",
            "The planned measurement models has four parts and the planned sensitivity analyses bounds the claim. Student sex (BY composite) and scale (BY) composite appear.",
            "An item is flagged if and only if the overall test has \\val{results.measurement_results.P5_dif.X1SEX.rule.thresholds.p_overall} or smaller; if and only if is below \\val{results.measurement_results.P5_dif.X1SEX.rule.thresholds.p_overall}. The tests item returned = \\val{results.measurement_results.P5_dif.X1SEX.items.0.p_overall}; the second = \\val{results.measurement_results.P5_dif.X1SEX.items.1.p_overall}. Also $p$-value = \\val{results.measurement_results.P5_dif.X1SEX.items.0.p_overall}, $p_{adj}$ = \\val{results.measurement_results.P5_dif.X1SEX.items.0.p_overall}, $p_{\\text{overall}}$ = \\val{results.measurement_results.P5_dif.X1SEX.items.0.p_overall}, and \\textit{p} = \\val{results.measurement_results.P5_dif.X1SEX.items.1.p_overall}. Importance = \\val{results.shap_mean_abs}.",
            "No item was imputed. The confirmatory factor model uses full-information maximum likelihood under the ordinal estimator. The confirmatory factor models use full-information maximum likelihood in the numeric sensitivity check. The ordinal and maximum-likelihood confirmatory models use full-information maximum likelihood for the continuous benchmark. The invariance ladder uses pairwise missing handling for the ordinal models and full-information maximum likelihood for the numeric sensitivity.",
            "The item means sit above the scale midpoint, so the instrument leans toward the upper end of the response range.",
            "Item means ranged from \\val{results.measurement_results.P1_ctt.items.1.mean} for I1 to \\val{results.measurement_results.P1_ctt.items.0.mean} for I0, and corrected item-total correlations ranged from \\val{results.measurement_results.P1_ctt.items.1.item_total_r} to \\val{results.measurement_results.P1_ctt.items.0.item_total_r}.",
            "By sex, \\val{results.measurement_results.P5_dif.X1SEX.items.2.p_nonuniform} was small. Non-uniform p-values were mostly large, indicating that where sex differences exist they sit in the intercepts; the smallest was \\val{results.measurement_results.P5_dif.X1SEX.items.2.p_nonuniform}.",
            "By SES, \\val{results.measurement_results.P5_dif.X1SESQ5.items.0.p_nonuniform} was large. Non-uniform p-values were uniformly large.",
            "The boring item, whose overall p-value was \\val{results.measurement_results.P5_dif.X1SEX.items.1.p_overall}. The remaining three items had overall p-values between \\val{results.measurement_results.P5_dif.X1SEX.items.1.p_overall} and \\val{results.measurement_results.P5_dif.X1SEX.items.3.p_overall}.",
            "Table~\\ref{tab:psy_tab4_dif} reports the effect size and the uniform and nonuniform p-values. Table~\\ref{tab:psy_tab2_fit} reports the fit statistics of each model, non-robust and robust.",
            "Its marginal reliability of \\val{results.measurement_results.P4_grm.marginal_reliability} sits below omega-total and above alpha, which is the expected ordering when loadings vary.",
            "The observed deltas were one to two orders of magnitude smaller than the thresholds at every step. Both are one to two orders of magnitude inside the thresholds, so scalar holds. The robust indices tell a similar story: TLI dips. Per-item missingness rose steadily across the items, from \\val{data_report.missingness_summary.I0.pct_missing} to \\val{data_report.missingness_summary.I1.pct_missing} and \\val{data_report.missingness_summary.I2.pct_missing}.",
            "Predictors in fall 2009 were measured nine years before the outcome and nine years before the model is applied in February 2016. The base-year replicate weights are used only for the design-based standard errors of the descriptive statistics in Table~\\ref{tab:pred_tab1_sample}. We kept the sample and used the base-year replicate weights only for design-based standard errors in the descriptive table.",
            "The paired comparison of the two best-performing families is XGBoost minus logistic regression. Discrimination varied, with the widest estimable spread between the White, non-Hispanic group (AUC = \\val{results.subgroup_performance.X1RACE.White-non-Hispanic.auc}, 95\\% CI [\\val{results.subgroup_performance.X1RACE.White-non-Hispanic.auc_ci_lower}, \\val{results.subgroup_performance.X1RACE.White-non-Hispanic.auc_ci_upper}]) and the Black/African-American, non-Hispanic group (AUC = \\val{results.subgroup_performance.X1RACE.Black-African-American-non-Hispanic.auc}, 95\\% CI [\\val{results.subgroup_performance.X1RACE.Black-African-American-non-Hispanic.auc_ci_lower}, \\val{results.subgroup_performance.X1RACE.Black-African-American-non-Hispanic.auc_ci_upper}]).",
        ]
    )

    pre_conf = released_facts.claim_number_conflict_findings(
        raw_tex, ntex, (), psy_res, data_report=psy_dr, output_dir=str(tmp_path)
    )
    assert len(pre_conf) >= 16

    mended, rec = prose_checks.repair_reader_prose_artifacts(
        raw_tex, str(tmp_path), results=psy_res, data_report=psy_dr
    )
    mended2, _ = prose_checks.repair_reader_prose_artifacts(
        mended, str(tmp_path), results=psy_res, data_report=psy_dr
    )
    assert mended2 == mended
    assert rec["total_rewrites"] >= 20
    assert "\\subsection{Contributions}" in mended
    assert "\\#\\# KeepVerbatim" in mended
    assert "planned measurement models have" in mended and "planned sensitivity analyses bound" in mended
    assert "(BY composite)" not in mended and "(BY) composite" not in mended
    assert "Importance = \\val{results.shap_mean_abs}" in mended
    assert "$p$-value = \\val{results.measurement_results.P5_dif.X1SEX.items.0.p_overall}" in mended
    assert "$p_{adj}$ = \\val{results.measurement_results.P5_dif.X1SEX.items.0.p_overall}" in mended
    assert "$p_{\\text{overall}}$ = \\val{results.measurement_results.P5_dif.X1SEX.items.0.p_overall}" in mended
    assert "\\textit{p} = \\val{results.measurement_results.P5_dif.X1SEX.items.1.p_overall}" in mended
    assert "No item was imputed. The confirmatory factor model uses pairwise polychoric estimation" in mended
    assert "sits slightly below both Cronbach's alpha and omega-total" in mended
    assert "Per-item missingness varied modestly across" in mended
    assert "The confirmatory factor models use full-information maximum likelihood in the numeric sensitivity check." in mended
    assert "full-information maximum likelihood for the numeric sensitivity" in mended
    assert "By SES, \\val{results.measurement_results.P5_dif.X1SESQ5.items.0.p_nonuniform} was large. Non-uniform p-values were uniformly large." in mended
    assert "roughly six and a half years before the outcome" in mended
    assert "Amer. Indian/Alaska Native, non-Hispanic group" in mended and "pred_widest_subgroup_spread" in rec["by_kind"]
    assert sum(prose_style.contrast_family_member_counts(mended).values()) == 0
    assert (
        released_facts.claim_number_conflict_findings(
            mended, ntex, (), psy_res, data_report=psy_dr, output_dir=str(tmp_path)
        )
        == []
    )

    # Must-4: 600-macro numbers.tex truncation fallback (items.2/3 absent from numbers.tex)
    trunc_ntex = "\n".join(
        ln for ln in ntex.splitlines() if "items.2." not in ln and "items.3." not in ln
    ) + "\n"
    trunc_dir = tmp_path / "trunc_macros"
    trunc_dir.mkdir()
    (trunc_dir / "numbers.tex").write_text(trunc_ntex, encoding="utf-8")
    ctt_sub_sent = (
        "Item means ranged from \\val{results.measurement_results.P1_ctt.items.1.mean} for I1 "
        "to \\val{results.measurement_results.P1_ctt.items.0.mean} for I0, and corrected "
        "item-total correlations ranged from \\val{results.measurement_results.P1_ctt.items.1.item_total_r} "
        "to \\val{results.measurement_results.P1_ctt.items.0.item_total_r}."
    )
    assert len(
        released_facts.claim_number_conflict_findings(
            ctt_sub_sent, trunc_ntex, (), psy_res, data_report=psy_dr, output_dir=str(trunc_dir)
        )
    ) == 2
    mended_trunc, _ = prose_checks.repair_reader_prose_artifacts(
        ctt_sub_sent, str(trunc_dir), results=psy_res, data_report=psy_dr
    )
    assert "On those two items, item means were" in mended_trunc
    assert "corrected item-total correlations on those two items were" in mended_trunc
    assert "items.2." not in mended_trunc and "items.3." not in mended_trunc
    assert (
        released_facts.claim_number_conflict_findings(
            mended_trunc, trunc_ntex, (), psy_res, data_report=psy_dr, output_dir=str(trunc_dir)
        )
        == []
    )


def test_b73_5_causal_itr_repairs_and_pre1j_gate(tmp_path: Path) -> None:
    tables_dir = tmp_path / "tables"
    tables_dir.mkdir()
    (tables_dir / "itr_tab1_sample.json").write_text(
        json.dumps({"header": ["Sample", "n"]}), encoding="utf-8"
    )
    cau_res = {
        "canonical_keys": {},
        "participant_flow": {"stages": {"evaluated": {"n": 16421}}},
        "engine": {"population": {"n": 16421, "n_treated": 2797, "n_control": 13624}},
        "estimates": {
            "M1": {"point_estimate": 0.082, "ci_lower": 0.068, "ci_upper": 0.096},
            "M2": {"point_estimate": 0.088, "ci_lower": 0.071, "ci_upper": 0.105, "n_treated": 2796, "n_control": 1626},
            "M3": {"point_estimate": 0.091, "ci_lower": 0.068, "ci_upper": 0.114},
            "M4": {"point_estimate": 0.093, "ci_lower": 0.065, "ci_upper": 0.121},
            "M7": {"value_treat_none": 0.845, "value_gain_vs_best_constant": -0.0031},
        },
        "rosenbaum_bounds": {
            "breakpoint": None,
            "results": [
                {"gamma": 1.0, "p_upper": 0.0001},
                {"gamma": 1.5, "p_upper": 0.0002},
                {"gamma": 2.0, "p_upper": 0.0008},
                {"gamma": 2.5, "p_upper": 0.0024},
                {"gamma": 3.0, "p_upper": 0.0061},
            ],
        },
        "subgroup_att": {
            "X1RACE": {
                "White, non-Hispanic": {"att": 0.0747, "n_treated": 1600, "low_n": False},
                "Black/African-American, non-Hispanic": {"att": 0.1271, "n_treated": 195, "low_n": False},
                "Hispanic, race specified": {"att": 0.0703, "n_treated": 340, "low_n": False},
                "Asian, non-Hispanic": {"att": 0.0462, "n_treated": 310, "low_n": False},
            }
        },
        "sensitivity": {
            "e_value_point": 1.23,
            "e_value_ci": 1.11,
            "dowhy_refuters": {
                "random_common_cause": {"new_effect": 0.0878, "p_value": 0.48},
            },
        },
    }
    cau_dr = {
        "n_treated": 2797,
        "n_control": 13624,
        "rows_dropped_missing_covariates": 0,
        "class_balance": {"class_0": 0.8263, "class_1": 0.1737},
        "missingness_summary": {
            "X1STUEDEXPCT": {"pct_missing": 21.4, "imputation_method": "IterativeImputer"},
        },
    }
    ntex = numbers.render_macros(numbers.inventory(cau_res, cau_dr))
    (tmp_path / "numbers.tex").write_text(ntex, encoding="utf-8")

    raw_cau = "\n\n".join(
        [
            "\\subsection{How Fragile the Estimate Is}",
            "The estimation population is therefore \\val{results.participant_flow.stages.evaluated.n} students, of whom \\val{results.estimates.M2.n_treated} are treated and \\val{results.estimates.M2.n_control} are comparison students. Of the \\val{data_report.n_treated} treated students, all were matched, drawing on \\val{data_report.n_control} comparison students.",
            "We therefore move them to a separately labelled total-versus-direct sensitivity analysis and never report them as the primary estimate. They enter only a separately labelled total-versus-direct sensitivity analysis, described below, and never the primary estimate.",
            "Three sensitivity analyses accompany the primary estimate. The first is a total-versus-direct comparison: refitting with the same-wave attitudinal variables added to the adjustment set yields a direct-effect analogue, reported as a separately labelled row and never as the primary estimate. The second is an E-value check. The third is a pair of refuters.",
            "Here the total-versus-direct sensitivity analysis was specified for exactly this purpose and is reported as a separately labelled secondary analysis, never as the primary estimate. The sensitivity adjustment set includes educational expectations, missing for \\val{data_report.missingness_summary.X1STUEDEXPCT.pct_missing} of students and filled by iterative imputation; a single imputation does not propagate imputation uncertainty, so the total-versus-direct comparison carries more uncertainty than its point estimate suggests.",
            "Under weighting (M3), its confidence interval is the widest of the ATT-targeted estimators, which is why its interval is the widest of the ATT-targeted estimators.",
            "Matching holds and loses significance by a gamma of \\val{results.rosenbaum_bounds.results.4.gamma}, where the bound is \\val{results.rosenbaum_bounds.results.4.p_upper}. An unmeasured confounder that roughly doubled the odds of treatment would not overturn the conclusion; one that tripled them would. No breakpoint appeared, so the matched estimate survives a doubling of treatment odds but not a tripling.",
            "The pre-specified emphasis trigger flags no subgroup gap over five percentage points, so the subgroup analysis does not carry the paper's argument. Positive effects appear, with the Black and Hispanic (race specified) subgroups showing somewhat larger point estimates than the White subgroup.",
            "It is close to universal in the analytic sample: \\val{data_report.class_balance.class_1} of students are in the attended class and \\val{data_report.class_balance.class_0} are not. Table~\\ref{tab:itr_tab1_sample} reports the analytic sample, the training and evaluation splits, and the outcome rate in each. Note: sample: analytic sample (overlap population) training split.",
            "Missingness on the adjustment set is handled by listwise deletion for the primary analysis, with no rows lost at that step (\\val{data_report.rows_dropped_missing_covariates} dropped). Students survived listwise deletion on the treatment, outcome, and adjustment set. By contrast, DIF models used listwise deletion.",
            "Neither refuter produced a positive value gain, and neither altered the null, and a sensitivity analysis that adds a random common cause left the estimate close to its original value with a p-value of \\val{results.sensitivity.dowhy_refuters.random_common_cause.p_value}.",
            "An E-value marks the result as fragile to unmeasured confounding. It is a sensitivity quantity, not a verdict that a result is fragile. Moreover, this E-value does not place the result in the fragile range. Both values fall below the conventional threshold of 1.5, so the result is fragile to unmeasured confounding: modest bias suffices. By the conventional reading of E-values, a value below 1.5 means the result is fragile to unmeasured confounding, and this result is fragile. Both values fall in the band the sensitivity convention labels fragile to unmeasured confounding, and this places the result in the fragile band.",
        ]
    )

    pre_c = released_facts.claim_number_conflict_findings(
        raw_cau, ntex, (), cau_res, data_report=cau_dr, output_dir=str(tmp_path)
    )
    assert len(pre_c) >= 20

    p1i_dir = tmp_path / "p1i_smoke_r1_x1mtheff_x4college_r1"
    p1i_dir.mkdir()
    run26_dir = tmp_path / "run_20260401_legacy"
    run26_dir.mkdir()
    assert (
        released_facts.claim_number_conflict_findings(
            raw_cau, ntex, (), cau_res, data_report=cau_dr, output_dir=str(p1i_dir)
        )
        == []
    )
    assert (
        released_facts.claim_number_conflict_findings(
            raw_cau, ntex, (), cau_res, data_report=cau_dr, output_dir=str(run26_dir)
        )
        == []
    )
    pre1j_res = {k: v for k, v in cau_res.items() if k != "canonical_keys"}
    pre1j_res["figures_generated"] = []
    pre1j_res["display_status"] = {}
    assert released_facts.claim_number_conflict_findings(raw_cau, ntex, (), pre1j_res, data_report=cau_dr, output_dir="") == []

    mended, rec_cau = prose_checks.repair_reader_prose_artifacts(
        raw_cau, str(tmp_path), results=cau_res, data_report=cau_dr
    )
    mended2, _ = prose_checks.repair_reader_prose_artifacts(
        mended, str(tmp_path), results=cau_res, data_report=cau_dr
    )
    assert mended2 == mended
    assert "total-versus-direct" not in mended and rec_cau["by_kind"].get("causal_unrun_total_vs_direct") == 5
    assert "\\subsection{How Fragile the Estimate Is}" in mended
    assert "not a verdict that a result is fragile" in mended
    assert "Moreover, this E-value does not place the result in the fragile range." in mended
    assert "DIF models used listwise deletion." in mended
    assert prose_style.contrast_family_member_counts(mended)["but_not"] == 0
    assert sum(prose_style.contrast_family_member_counts(mended).values()) == 1
    assert sum(prose_style.contrast_family_member_counts(mended).values()) <= sum(
        prose_style.contrast_family_member_counts(raw_cau).values()
    )
    assert (
        released_facts.claim_number_conflict_findings(
            mended, ntex, (), cau_res, data_report=cau_dr, output_dir=str(tmp_path)
        )
        == []
    )
