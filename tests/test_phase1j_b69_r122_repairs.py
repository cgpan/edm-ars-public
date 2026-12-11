"""Phase 1j Batch 69: Round 122 root-cause repairs (B69-1..B69-5 + Commit 3).

Synthetic fixtures only (gen_...), zero NCES/HSLS variable names, zero local
paths, zero non-ASCII bytes, zero tabs. Every test cleans up active registries.
"""
from __future__ import annotations

import copy
import hashlib
import json
import re
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

import pytest
import yaml

from src import (
    analysis_output_contract,
    dataset_texts,
    design_conformance,
    invariants,
    key_validation,
    manuscript_checks,
    numbers,
    prose_checks,
    registry_resolver,
    released_facts,
    results_view,
)

ROOT = Path(__file__).resolve().parent.parent


def _demo_registry() -> dict[str, Any]:
    return {
        "name": "gen_anx_demo",
        "display_name": "International Student Survey 2022 (Demo Extract)",
        "data_file": "gen_anx_demo/demo.sav",
        "levels": {"student": 4552},
        "temporal_order": ["wave_a"],
        "survey_design": {
            "weights": {"available": False, "reason": "absent from extract"},
            "replicate_weights": {"available": False, "reason": "absent from extract"},
            "cluster": {"available": True, "id_variable": "SCH_CODE"},
        },
        "missingness": {"sentinel_codes_or_labels": [99, "Missing"]},
        "item_banks": {
            "anx_bank": {
                "items": ["IT_Q01", "IT_Q02", "IT_Q03", "IT_Q04", "IT_Q05", "IT_Q06"],
                "item_labels": {
                    "IT_Q01": "I worry that math class will be difficult",
                    "IT_Q02": "I get tense doing math homework",
                    "IT_Q03": "I get nervous solving math problems",
                    "IT_Q04": "I feel helpless solving a math problem",
                    "IT_Q05": "I worry about getting poor math marks",
                    "IT_Q06": "I feel anxious about failing in math",
                },
                "response_labels": {
                    "1": "Strongly agree",
                    "2": "Agree",
                    "3": "Disagree",
                    "4": "Strongly disagree",
                },
            }
        },
        "variables": {
            "outcomes": [{"name": "IT_Q01", "type": "ordinal", "wave": "wave_a"}],
            "predictors": {
                "background": [
                    {
                        "name": "GRP_SEX",
                        "label": "Student Gender",
                        "type": "categorical",
                        "wave": "wave_a",
                        "protected_attribute": True,
                    }
                ]
            },
        },
    }


@contextmanager
def _activate(tmp_path: Path, sub: str = "gen_run") -> Iterator[Path]:
    folder = tmp_path / sub
    folder.mkdir(parents=True, exist_ok=True)
    raw = yaml.safe_dump(_demo_registry(), sort_keys=False).encode("utf-8")
    (folder / "registry.yaml").write_bytes(raw)
    rec = {"path": "registry.yaml", "sha256": hashlib.sha256(raw).hexdigest(), "source": "registry.yaml"}
    with registry_resolver.activated(folder, rec):
        yield folder


@pytest.fixture(autouse=True)
def _clean_registry() -> Iterator[None]:
    assert registry_resolver.active() is None
    yield
    if registry_resolver.active() is not None:
        registry_resolver._ACTIVE = None
        pytest.fail("test leaked active registry")


def _r122_like_results() -> dict[str, Any]:
    grid = [round(-3.0 + 0.25 * k, 4) for k in range(25)]
    ti = [0.134574 if k == 0 else (16.835 if k == 16 else (0.130273 if k == 24 else 4.0)) for k in range(25)]
    return {
        "analytic_n": 4190,
        "engine": {
            "status": "ok",
            "kind": "psychometrics",
            "groups": {
                "GRP_SEX": {
                    "levels": ["1", "2"],
                    "counts": {"1": 2092, "2": 2093},
                    "n_other_levels_or_missing": 5,
                }
            },
        },
        "figures_metadata": [
            {
                "id": "psy_fig1_information",
                "sidecar": "fig_psy_fig1_information.json",
                "n": 4190,
                "data_fit": {"axes": {"p1": {"y": [-0.7, 17.67]}, "p2": {"y": [0.12, 2.89696]}}, "n_clipped": 0},
                "collision_audit": {"n_axes": 2, "n_texts": 0},
                "encodings_v2": {"axis_domains": {"y_p2": [0.12, 2.89696]}},
                "tick_labels": {"x": ["-3", "0", "3"]},
                "binning": {"bins": 10},
                "values": {"mode": "curves"},
            },
            {
                "id": "psy_fig_a1_loadings",
                "sidecar": "fig_psy_fig_a1_loadings.json",
                "values": [
                    {"item": "item 1", "loading": 0.8481, "ci_lower": 0.8375, "ci_upper": 0.8588},
                    {"item": "item 2", "loading": 0.8688, "ci_lower": 0.8591, "ci_upper": 0.8786},
                    {"item": "item 3", "loading": 0.8926, "ci_lower": 0.8839, "ci_upper": 0.9012},
                    {"item": "item 4", "loading": 0.8442, "ci_lower": 0.8335, "ci_upper": 0.8550},
                    {"item": "item 5", "loading": 0.9031, "ci_lower": 0.8944, "ci_upper": 0.9119},
                    {"item": "item 6", "loading": 0.8874, "ci_lower": 0.8782, "ci_upper": 0.8967},
                ],
            },
        ],
        "measurement_results": {
            "P1_ctt": {"cronbach_alpha": 0.921, "n_complete": 0},
            "P2_omega": {
                "omega_total": 0.951,
                "from_loadings": [0.8481214, 0.8688154, 0.89256, 0.8442431, 0.903135, 0.887446],
            },
            "P3_cfa": {
                "estimator": "WLSMV",
                "fit": {"chisq": 818.13, "df": 9, "cfi": 0.995, "tli": 0.991, "rmsea": 0.146, "srmr": 0.053},
                "fit_robust": {"cfi.robust": 0.892, "tli.robust": 0.820, "rmsea.robust": 0.181},
                "fit_rule": {
                    "overall_pass": False,
                    "thresholds": {"cfi": 0.95, "tli": 0.95, "tli_adequate": 0.90, "rmsea": 0.06, "srmr": 0.08},
                },
                "loadings": [
                    {"item": "IT_Q01", "est_std": 0.8481214, "se": 0.005},
                    {"item": "IT_Q02", "est_std": 0.8688154, "se": 0.005},
                    {"item": "IT_Q03", "est_std": 0.8925600, "se": 0.004},
                    {"item": "IT_Q04", "est_std": 0.8442431, "se": 0.005},
                    {"item": "IT_Q05", "est_std": 0.9031350, "se": 0.004},
                    {"item": "IT_Q06", "est_std": 0.8874460, "se": 0.005},
                ],
            },
            "P4_grm": {
                "converged": True,
                "n": 4190,
                "marginal_reliability": 0.91,
                "theta_grid": grid,
                "test_information": ti,
                "params": [
                    {"item": "IT_Q01", "a": 2.91, "b": [-0.82, 0.1946, 1.35]},
                    {"item": "IT_Q02", "a": 3.12, "b": [-0.90, 0.1100, 1.28]},
                    {"item": "IT_Q03", "a": 3.55, "b": [-0.95, 0.0500, 1.22]},
                    {"item": "IT_Q04", "a": 2.80, "b": [-1.25, -0.4530, 0.65]},
                    {"item": "IT_Q05", "a": 3.48, "b": [-0.77124, 0.20381, 1.17582]},
                    {"item": "IT_Q06", "a": 3.30, "b": [-0.68, 0.1400, 1.31]},
                ],
            },
            "P5_dif": {
                "GRP_SEX": {
                    "n": 4177,
                    "n_complete": 0,
                    "method": "available_rest_mean",
                    "levels_used": ["1", "2"],
                    "groups": {"1": 2088, "2": 2089},
                    "items": [
                        {"item": "IT_Q01", "p_overall": 0.828, "delta_pseudo_r2": 0.0000, "flagged": False},
                        {"item": "IT_Q02", "p_overall": 0.049, "delta_pseudo_r2": 0.0007, "flagged": False},
                        {"item": "IT_Q03", "p_overall": 0.001, "delta_pseudo_r2": 0.0015, "flagged": False},
                        {"item": "IT_Q04", "p_overall": 0.239, "delta_pseudo_r2": 0.0003, "flagged": False},
                        {"item": "IT_Q05", "p_overall": 0.001, "delta_pseudo_r2": 0.0014, "flagged": False},
                        {"item": "IT_Q06", "p_overall": 0.0001, "delta_pseudo_r2": 0.0036, "flagged": False},
                    ],
                }
            },
            "P6_invariance": {
                "GRP_SEX": {
                    "status": "ok",
                    "estimator": "WLSMV",
                    "highest_level_held": "scalar",
                    "n_analyzed": 4185,
                    "n_dropped_missing_group": 5,
                    "groups": {"1": 2092, "2": 2093},
                    "steps": [
                        {"step": "configural", "fit": {"cfi": 0.996, "tli": 0.993, "rmsea": 0.149, "srmr": 0.052}},
                        {"step": "metric", "fit": {"cfi": 0.996, "tli": 0.995, "rmsea": 0.125, "srmr": 0.054}, "delta_cfi": 0.0, "delta_rmsea": -0.024},
                        {"step": "scalar", "fit": {"cfi": 0.996, "tli": 0.997, "rmsea": 0.110, "srmr": 0.054}, "delta_cfi": 0.0, "delta_rmsea": -0.015},
                    ],
                }
            },
        },
    }


def _write_numbers_and_files(
    out_dir: Path, results: dict[str, Any], data_report: dict[str, Any] | None = None
) -> str:
    dr = data_report or {"analytic_n": 4190}
    (out_dir / "results.json").write_text(json.dumps(results), encoding="utf-8")
    (out_dir / "data_report.json").write_text(json.dumps(dr), encoding="utf-8")
    ents = numbers.inventory(results, dr)
    ntex = numbers.render_macros(ents)
    (out_dir / "numbers.tex").write_text(ntex, encoding="utf-8")
    return ntex


def test_b69_1_results_view_grm_conditional_se_and_axis_repair(tmp_path: Path) -> None:
    res_base = _r122_like_results()
    snap = copy.deepcopy(res_base)
    # Without active registry: byte-identical to baseline view and full key list
    view_hw = results_view.agent_results_view(res_base)
    assert res_base == snap
    assert isinstance(view_hw["figures_metadata"][0]["data_fit"], dict)
    ents_hw = numbers.inventory(res_base, {"analytic_n": 4190})
    keys_hw = [e.key for e in results_view.agent_key_entries(ents_hw, res_base)]
    assert "results.figures_metadata.0.data_fit.axes.p2.y.1" in keys_hw

    with _activate(tmp_path) as out_dir:
        res_gen = _r122_like_results()
        snap_gen = copy.deepcopy(res_gen)
        view_gen = results_view.agent_results_view(res_gen)
        assert res_gen == snap_gen
        fm0 = view_gen["figures_metadata"][0]
        for audit_k in ("data_fit", "collision_audit", "encodings_v2", "tick_labels", "binning"):
            assert isinstance(fm0[audit_k], str)
            assert fm0[audit_k].startswith(results_view.OMITTED_PREFIX)
            assert not re.search(r"\d", fm0[audit_k]), audit_k
        assert fm0["n"] == 4190

        analysis_output_contract.ensure_measurement_rules(res_gen)
        grm = res_gen["measurement_results"]["P4_grm"]
        assert grm["conditional_se_at_min_theta"] == pytest.approx(1.0 / (0.134574 ** 0.5), rel=1e-5)
        assert grm["conditional_se_at_max_theta"] == pytest.approx(1.0 / (0.130273 ** 0.5), rel=1e-5)
        assert grm["conditional_se_min"] == pytest.approx(1.0 / (16.835 ** 0.5), rel=1e-5)
        assert grm["conditional_se_max"] == pytest.approx(1.0 / (0.130273 ** 0.5), rel=1e-5)

        ntex = _write_numbers_and_files(out_dir, res_gen)
        ents_gen = numbers.inventory(res_gen, {"analytic_n": 4190})
        shown = results_view.agent_key_entries(ents_gen, res_gen)
        shown_keys = [e.key for e in shown]
        assert "results.figures_metadata.0.data_fit.axes.p2.y.1" not in shown_keys
        assert "results.measurement_results.P4_grm.conditional_se_max" in shown_keys
        val_res = key_validation.validate_section(
            r"SE reaches \val{results.figures_metadata.0.data_fit.axes.p2.y.1}.",
            shown,
            abstract=False,
            icc_keys=[],
        )
        assert "results.figures_metadata.0.data_fit.axes.p2.y.1" in val_res.unknown

        bad_tex = (
            "\\begin{document}\\section{Results}\n"
            "The conditional standard error moves inversely, from "
            "\\val{results.figures_metadata.0.data_fit.axes.p2.y.1} at the upper end of its plotted range "
            "down to a minimum near the centre of the trait distribution.\n"
            "\\end{document}\n"
        )
        pre = released_facts.claim_number_conflict_findings(
            bad_tex, ntex, [], res_gen, output_dir=str(out_dir)
        )
        assert len(pre) == 1
        rep_tex, rec = prose_checks.repair_reader_prose_artifacts(
            bad_tex, output_dir=str(out_dir), results=res_gen
        )
        assert "\\val{results.measurement_results.P4_grm.conditional_se_max}" in rep_tex
        assert rec["by_kind"].get("fig_axis_metadata_binding", 0) == 1
        post = released_facts.claim_number_conflict_findings(
            rep_tex, ntex, [], res_gen, output_dir=str(out_dir)
        )
        assert post == []


def test_b69_2_hit_rate_leak_and_one_scar_and_measurement_battery(tmp_path: Path) -> None:
    res = _r122_like_results()
    raw_vocab = "The measurement battery has six components."
    # Without active registry: shared _VOCABULARY_REWRITES still applies unchanged
    hw_out, _ = prose_checks.repair_pipeline_vocabulary(raw_vocab)
    assert hw_out == "The planned measurement models has six components."

    with _activate(tmp_path) as out_dir:
        gen_out, _ = prose_checks.repair_pipeline_vocabulary(raw_vocab)
        assert gen_out == "The measurement protocol has six components."
        # S1: L806 collocation not shadowed
        colloc = "Estimates hold with the measurement battery that this study applies."
        colloc_out, _ = prose_checks.repair_pipeline_vocabulary(colloc)
        assert colloc_out == "Estimates hold with the set of analyses that this study applies."

        analysis_output_contract.ensure_measurement_rules(res)
        ntex = _write_numbers_and_files(out_dir, res)
        tex = (
            "\\begin{document}\\section{Method}\n"
            "The planned measurement models has six components.\n\n"
            "Internal consistency is reported with two coefficients and one.\n\n"
            "Fit is evaluated across three fit indices and one.\n\n"
            "We fit a model with two factors and one residual covariance.\n\n"
            "\\section{Discussion}\n"
            "The conjunctive rule exists to prevent that error, and the validated behavior of the "
            "screening procedure, with a hit rate of one and no false positives under the joint "
            "criterion, supports treating the effect-size threshold as the binding constraint.\n"
            "\\end{document}\n"
        )
        pre = released_facts.claim_number_conflict_findings(
            tex, ntex, [], res, output_dir=str(out_dir)
        )
        assert len(pre) >= 4
        rep, rec = prose_checks.repair_reader_prose_artifacts(
            tex, output_dir=str(out_dir), results=res
        )
        assert "The planned measurement models have six components." in rep
        assert "Internal consistency is reported with two coefficients." in rep
        assert "Fit is evaluated across three fit indices." in rep
        # Negative control: valid noun phrase after "one" is untouched
        assert "with two factors and one residual covariance." in rep
        assert "the design of the conjunctive screening rule supports treating" in rep
        assert "hit rate" not in rep
        assert ", not " not in rep
        assert rec["by_kind"].get("dangling_and_one_scar", 0) == 2
        assert rec["by_kind"].get("dif_unrecorded_hit_rate", 0) == 1
        post = released_facts.claim_number_conflict_findings(
            rep, ntex, [], res, output_dir=str(out_dir)
        )
        assert post == []


def test_b69_3_cfa_loading_floor_robust_comparative_and_marginal_rmsea(tmp_path: Path) -> None:
    with _activate(tmp_path) as out_dir:
        res = _r122_like_results()
        analysis_output_contract.ensure_measurement_rules(res)
        ntex = _write_numbers_and_files(out_dir, res)
        tex = (
            "\\begin{document}\\section{Results}\n"
            "Every standardized loading exceeds \\val{results.measurement_results.P2_omega.from_loadings.0}, "
            "and the range runs from \\val{results.measurement_results.P3_cfa.loadings.3.est_std} for item 4 "
            "to \\val{results.measurement_results.P3_cfa.loadings.4.est_std} for item 5.\n\n"
            "Across items, every standardized loading exceeds "
            "\\val{results.measurement_results.P3_cfa.loadings.3.est_std}.\n\n"
            "The ladder clears while the absolute fit of the model remains marginal on RMSEA.\n\n"
            "\\section{Discussion}\n"
            "The loadings are high and the comparative indices that are less sensitive to degrees of freedom all pass.\n"
            "\\end{document}\n"
        )
        pre = released_facts.claim_number_conflict_findings(
            tex, ntex, [], res, output_dir=str(out_dir)
        )
        assert len(pre) == 4
        rep, _ = prose_checks.repair_reader_prose_artifacts(
            tex, output_dir=str(out_dir), results=res
        )
        assert "Standardized loadings are high across all items, and the range runs" in rep
        assert "every standardized loading is at least \\val{results.measurement_results.P3_cfa.loadings.3.est_std}." in rep
        assert "remains poor on RMSEA." in rep
        assert "the standard WLSMV comparative indices that are less sensitive to degrees of freedom pass (unlike their robust counterparts)." in rep
        post = released_facts.claim_number_conflict_findings(
            rep, ntex, [], res, output_dir=str(out_dir)
        )
        assert post == []


def test_b69_4_grm_ranges_spacing_convergence_and_ci_overlap(tmp_path: Path) -> None:
    with _activate(tmp_path) as out_dir:
        res = _r122_like_results()
        analysis_output_contract.ensure_measurement_rules(res)
        ntex = _write_numbers_and_files(out_dir, res)
        tex = (
            "\\begin{document}\\section{Method}\n"
            "\\subsection{Graded Response Calibration}\n"
            "Precision is estimated with a graded response model. Convergence is stated explicitly in the results.\n\n"
            "\\section{Results}\n"
            "\\subsection{Graded Response Model Calibration}\n"
            "The graded response model was fitted to the observed responses directly on "
            "\\val{results.measurement_results.P4_grm.n} students. "
            "The first threshold lies between \\val{results.measurement_results.P4_grm.params.3.b.0} "
            "and \\val{results.measurement_results.P4_grm.params.5.b.0} across items; "
            "the second lies between \\val{results.measurement_results.P4_grm.params.3.b.1} "
            "and \\val{results.measurement_results.P4_grm.params.0.b.1}; "
            "and the third lies between \\val{results.measurement_results.P4_grm.params.3.b.2} "
            "and \\val{results.measurement_results.P4_grm.params.0.b.2}. "
            "The thresholds are ordered within every item, and the spacing between the second and third "
            "thresholds is wider than the spacing between the first and second, which means the scale "
            "discriminates finely.\n\n"
            "Figure~\\ref{fig:psy_fig_a1_loadings} shows that the intervals for the six items overlap "
            "substantially, so the rank order of the loadings is not sharply resolved even though the "
            "point estimates differ.\n"
            "\\end{document}\n"
        )
        pre = released_facts.claim_number_conflict_findings(
            tex, ntex, [], res, output_dir=str(out_dir)
        )
        assert len(pre) == 4
        rep, _ = prose_checks.repair_reader_prose_artifacts(
            tex, output_dir=str(out_dir), results=res
        )
        assert "students, and estimation converged." in rep
        assert "\\val{results.measurement_results.P4_grm.params.3.b.1} and \\val{results.measurement_results.P4_grm.params.4.b.1}" in rep
        assert "in five of the six items, which means" in rep
        assert "in five of the fifteen item pairs" in rep
        assert "not sharply resolved" not in rep
        assert re.search(r"\b15\b", rep) is None
        post = released_facts.claim_number_conflict_findings(
            rep, ntex, [], res, output_dir=str(out_dir)
        )
        assert post == []

        # M4 check: 8-item scale (T = 28 pairs > 20) emits words "twenty-eight", zero bare digits, and O == 0 case
        res8 = copy.deepcopy(res)
        res8["figures_metadata"][1]["values"] = [
            {"item": f"item {i+1}", "loading": 0.50 + 0.05 * i, "ci_lower": 0.50 + 0.05 * i - 0.01, "ci_upper": 0.50 + 0.05 * i + 0.01}
            for i in range(8)
        ]
        tex8 = (
            "\\begin{document}\\section{Results}\n"
            "Figure~\\ref{fig:psy_fig_a1_loadings} shows that the intervals for the eight items overlap "
            "substantially, so the rank order of the loadings is not sharply resolved.\n"
            "\\end{document}\n"
        )
        rep8, _ = prose_checks.repair_reader_prose_artifacts(tex8, output_dir=str(out_dir), results=res8)
        assert "twenty-eight item pairs" in rep8
        assert re.search(r"\b28\b", rep8) is None


def test_b69_5abc_dif_reconciliation_fairness_and_reverse_score_polarity(tmp_path: Path) -> None:
    with _activate(tmp_path) as out_dir:
        res = _r122_like_results()
        # M5: add a 3rd group level to P6_invariance that is NOT in P5_dif.levels_used
        res3 = copy.deepcopy(res)
        res3["measurement_results"]["P6_invariance"]["GRP_SEX"]["groups"] = {"1": 2092, "2": 2093, "3": 600}
        res3["measurement_results"]["P6_invariance"]["GRP_SEX"]["n_analyzed"] = 4785
        analysis_output_contract.ensure_measurement_rules(res3)
        dif3 = res3["measurement_results"]["P5_dif"]["GRP_SEX"]
        assert dif3["min_rest_items"] == 3
        assert dif3["min_observed_items"] == 4
        assert dif3["n_dropped_sparse_rest"] == 8

        analysis_output_contract.ensure_measurement_rules(res)
        ntex = _write_numbers_and_files(out_dir, res)
        tex = (
            "\\begin{document}\\section{Method}\n"
            "Higher codes therefore indicate greater disagreement with an anxiety statement, and a higher "
            "trait value corresponds to stronger disagreement.\n\n"
            "Students contribute to an item's model whenever they answered that item and at least one other, "
            "so no listwise deletion is involved. The analysed count for the DIF models is "
            "\\val{results.measurement_results.P5_dif.GRP_SEX.n}, smaller than the analytic sample because "
            "records with an empty gender code are excluded.\n\n"
            "\\section{Results}\n"
            "The DIF analysis ran on the \\val{results.measurement_results.P5_dif.GRP_SEX.n} students with a "
            "recorded gender, of whom \\val{results.measurement_results.P5_dif.GRP_SEX.groups.1} are female.\n\n"
            "\\section{Discussion}\n"
            "The two fairness analyses in this study reach different conclusions about the same six items, "
            "and the difference is instructive.\n\n"
            "A counselor who reads a high score on the scale is reading a signal that the student reports "
            "frequent anxiety, not a diagnosis.\n\n"
            "Its analysed sample of \\val{results.measurement_results.P5_dif.GRP_SEX.n} differs slightly from "
            "the analytic sample because five students lacked a gender code.\n"
            "\\end{document}\n"
        )
        pre = released_facts.claim_number_conflict_findings(
            tex, ntex, [], res, output_dir=str(out_dir)
        )
        assert len(pre) == 6
        rep, _ = prose_checks.repair_reader_prose_artifacts(
            tex, output_dir=str(out_dir), results=res
        )
        assert "answered that item and at least three others" in rep
        assert "are excluded." in rep and "fewer than four observed item responses are excluded." in rep
        assert "students with a recorded gender and at least four observed item responses" in rep
        assert "differ in statistical sensitivity while reaching the same substantive conclusion" in rep
        assert "reads a low raw score on the unreversed scale is reading a signal" in rep
        assert "had fewer than four observed item responses." in rep
        post = released_facts.claim_number_conflict_findings(
            rep, ntex, [], res, output_dir=str(out_dir)
        )
        assert post == []


def test_b69_5d_design_weight_background_and_scaffolding_comments(tmp_path: Path) -> None:
    reg = _demo_registry()
    bg_paper = (
        "% Template note: skill requires \\Description{...} on figures.\n"
        "\\begin{document}\n"
        "\\section{Prior Literature}\n"
        "Large-scale surveys are the dominant source of anxiety data because they administer short "
        "blocks to nationally representative samples alongside achievement tests.\n\n"
        "\\section{Method}\n"
        "Every estimate reported here is unweighted, and no population-representative claim is made.\n"
        "\\end{document}\n"
    )
    bad_paper = (
        "\\begin{document}\n"
        "\\section{Results}\n"
        "Our analytic sample provides nationally representative estimates of student anxiety.\n\n"
        "\\section{Limitations}\n"
        "Every estimate reported here is unweighted.\n"
        "\\end{document}\n"
    )
    # Without active registry: behavior matches baseline (bg_paper fires on unweighted reg)
    assert not design_conformance.check_design_claims(bg_paper, reg, dataset="hsls09_public").ok

    with _activate(tmp_path) as out_dir:
        (out_dir / "paper.tex").write_text(bg_paper, encoding="utf-8")
        assert design_conformance.check_design_claims(bg_paper, reg, dataset="gen_anx_demo").ok
        assert manuscript_checks.check_national_representative_claim(bg_paper, {}) == []
        assert invariants.check_scaffolding_leaked(invariants.RunArtifacts(str(out_dir))) == []

        # Genuine unsupported claim still fires even when another paragraph says unweighted!
        assert not design_conformance.check_design_claims(bad_paper, reg, dataset="gen_anx_demo").ok
        assert len(manuscript_checks.check_national_representative_claim(bad_paper, {})) == 1

        # Unfilled %%PLACEHOLDER: comment still fires INV_SCAFFOLDING_LEAKED!
        (out_dir / "paper.tex").write_text("%%PLACEHOLDER: fill me\n\\begin{document}\nHi.\n\\end{document}\n", encoding="utf-8")
        scaf_hits = invariants.check_scaffolding_leaked(invariants.RunArtifacts(str(out_dir)))
        assert any(f.code == "INV_SCAFFOLDING_LEAKED" for f in scaf_hits)


def test_b69_commit3_skill_and_writer_substitutions(tmp_path: Path) -> None:
    raw_writer = yaml.safe_load(
        (ROOT / "agent_prompts" / "writer_psychometrics.yaml").read_text(encoding="utf-8")
    )["system_prompt"]
    raw_psy_skill = (
        ROOT / "skills" / "methodology" / "psychometrics-measurement-protocol" / "SKILL.md"
    ).read_text(encoding="utf-8").split("---", 2)[2].lstrip("\n")
    raw_rb_skill = (
        ROOT / "skills" / "methodology" / "r-bridge-execution" / "SKILL.md"
    ).read_text(encoding="utf-8").split("---", 2)[2].lstrip("\n")

    assert len(dataset_texts.GENERATED_RUN_SUBSTITUTIONS["prompt:writer_psychometrics.yaml"]) == 4
    assert len(dataset_texts.GENERATED_RUN_SUBSTITUTIONS["skill:psychometrics-measurement-protocol"]) == 8
    assert len(dataset_texts.GENERATED_RUN_SUBSTITUTIONS["skill:r-bridge-execution"]) == 3

    with _activate(tmp_path):
        sub_w = dataset_texts.substitute("prompt:writer_psychometrics.yaml", raw_writer, "gen_anx_demo")
        sub_psy = dataset_texts.substitute("skill:psychometrics-measurement-protocol", raw_psy_skill, "gen_anx_demo")
        sub_rb = dataset_texts.substitute("skill:r-bridge-execution", raw_rb_skill, "gen_anx_demo")

    assert "hit rate 1.0" not in sub_psy
    assert "hit rate 1.0" not in sub_rb
    assert "guess/slip bias" not in sub_psy
    assert "min_rest_items" in sub_psy or "min(3, K - 1)" in sub_psy
    assert "conditional_se_max" in sub_w
    assert "n_dropped_sparse_rest" in sub_w
    assert "fit_robust" in sub_w
    for s in (sub_w, sub_psy, sub_rb):
        assert re.search(r"4-point", s, re.IGNORECASE) is None
        assert "NCES" not in s


def test_b69_diff_review_r1_adversarial_edge_cases(tmp_path: Path) -> None:
    # C1: _b69_int_to_words covers 100..999 without bare digits
    assert prose_checks._b69_int_to_words(105) == "one hundred five"
    assert prose_checks._b69_int_to_words(200) == "two hundred"

    with _activate(tmp_path) as out_dir:
        # M1: upward-rounded minimum loading (.8461 -> 0.85) uses "rounds to at least" & 0 post-conflicts
        res_m1 = _r122_like_results()
        res_m1["measurement_results"]["P3_cfa"]["loadings"][3]["est_std"] = 0.8461
        res_m1["measurement_results"]["P2_omega"]["from_loadings"][3] = 0.8461
        res_m1["measurement_results"]["P3_cfa_numeric_sensitivity"] = {
            "estimator": "MLR",
            "fit": {"cfi": 0.960, "tli": 0.955, "rmsea": 0.055, "srmr": 0.040},
        }
        analysis_output_contract.ensure_measurement_rules(res_m1)
        ntex_m1 = _write_numbers_and_files(out_dir, res_m1)
        tex_m1 = (
            "\\begin{document}\n"
            "\\section{Method}\n"
            "\\subsubsection{Confirmatory Factor Structure}\n"
            "Convergence is stated explicitly in the results.\n\n"
            "\\subsubsection{Graded Response Calibration}\n"
            "We fit Samejima's graded response model. Convergence is stated explicitly in the results.\n\n"
            "\\section{Results}\n"
            "Across items, every standardized loading exceeds "
            "\\val{results.measurement_results.P2_omega.from_loadings.0}.\n\n"
            "In the numeric MLR sensitivity model, the comparative indices all pass.\n\n"
            "The comparative indices clear their thresholds, whereas in the robust variant CFI drops below the cutoff.\n\n"
            "The GRM calibration yielded high precision across the central trait region.\n\n"
            "The conditional standard error rises from its minimum of "
            "\\val{results.measurement_results.P4_grm.conditional_se_min} near the center to "
            "\\val{results.figures_metadata.0.data_fit.axes.p2.y.1} at the upper end of its plotted range.\n\n"
            "In five of the six items, the spacing between the second and third thresholds is wider than "
            "the spacing between the first and second.\n\n"
            "The spacing between the second and third thresholds is wider than the spacing between the first "
            "and second across all six items.\n\n"
            "\\section{Discussion}\n"
            "The validated behaviour of the screening procedure, with a hit rate of one and no false positives "
            "under the joint criterion, supports the effect-size floor.\n"
            "\\end{document}\n"
        )
        rep_m1, _ = prose_checks.repair_reader_prose_artifacts(
            tex_m1, output_dir=str(out_dir), results=res_m1
        )
        assert "rounds to at least \\val{results.measurement_results.P3_cfa.loadings.3.est_std}." in rep_m1
        assert "In the numeric MLR sensitivity model, the comparative indices all pass." in rep_m1
        assert "whereas in the robust variant CFI drops below the cutoff." in rep_m1
        assert rep_m1.count("unlike their robust counterparts") == 0
        assert "The GRM calibration yielded high precision across the central trait region, and estimation converged." in rep_m1
        assert "to \\val{results.measurement_results.P4_grm.conditional_se_max} at the upper end" in rep_m1
        assert rep_m1.count("five of the six items") == 2
        assert "in five of the six items across all six items" not in rep_m1
        assert "The design of the conjunctive screening rule supports the effect-size floor." in rep_m1
        assert (
            released_facts.claim_number_conflict_findings(
                rep_m1, ntex_m1, [], res_m1, output_dir=str(out_dir)
            )
            == []
        )

        # M4 equal-gap parity: m_true == m_opp == 0
        res_eq = copy.deepcopy(res_m1)
        for row in res_eq["measurement_results"]["P4_grm"]["params"]:
            row["b"] = [-1.0, 0.0, 1.0]
        ntex_eq = _write_numbers_and_files(out_dir, res_eq)
        tex_eq = (
            "\\begin{document}\\section{Results}\n"
            "The spacing between the second and third thresholds is wider than the spacing between the first and second.\n"
            "\\end{document}\n"
        )
        rep_eq, _ = prose_checks.repair_reader_prose_artifacts(tex_eq, output_dir=str(out_dir), results=res_eq)
        assert "matches" in rep_eq
        assert released_facts.claim_number_conflict_findings(rep_eq, ntex_eq, [], res_eq, output_dir=str(out_dir)) == []

        # M2 + S2: multi-word grouping label ("recorded immigration background"), "one other anxiety item",
        # compound "missing sex and sparse items", and n_dropped_other_levels on 3-level grouping
        res_m2 = _r122_like_results()
        res_m2["measurement_results"]["P5_dif"] = {
            "GRP_IMMIG": {
                **res_m2["measurement_results"]["P5_dif"]["GRP_SEX"],
                "levels_used": ["1", "2"],
            }
        }
        res_m2["measurement_results"]["P6_invariance"] = {
            "GRP_IMMIG": {
                **res_m2["measurement_results"]["P6_invariance"]["GRP_SEX"],
                "groups": {"1": 2092, "2": 2093, "3": 15},
                "n_analyzed": 4200,
            }
        }
        analysis_output_contract.ensure_measurement_rules(res_m2)
        assert res_m2["measurement_results"]["P5_dif"]["GRP_IMMIG"]["n_dropped_other_levels"] == 15
        ntex_m2 = _write_numbers_and_files(out_dir, res_m2)
        tex_m2 = (
            "\\begin{document}\\section{Method}\n"
            "Students contribute whenever they answered that item and at least one other anxiety item.\n\n"
            "Its analysed sample of \\val{results.measurement_results.P5_dif.GRP_IMMIG.n} differs from "
            "the analytic sample because records with a missing sex and sparse items are excluded.\n\n"
            "\\section{Results}\n"
            "The DIF analysis ran on the \\val{results.measurement_results.P5_dif.GRP_IMMIG.n} students with a "
            "recorded immigration background, of whom \\val{results.measurement_results.P5_dif.GRP_IMMIG.groups.1} "
            "are native-born.\n\n"
            "Its analysed sample of \\val{results.measurement_results.P5_dif.GRP_IMMIG.n} differs from "
            "the analytic sample because five students lacked an immigration background.\n"
            "\\end{document}\n"
        )
        rep_m2, _ = prose_checks.repair_reader_prose_artifacts(tex_m2, output_dir=str(out_dir), results=res_m2)
        assert "answered that item and at least three other anxiety items." in rep_m2
        assert "because records with a missing sex and sparse items are excluded." in rep_m2
        assert "students with a recorded immigration background and at least four observed item responses, of whom" in rep_m2
        assert "belonged to excluded group levels" in rep_m2
        assert released_facts.claim_number_conflict_findings(rep_m2, ntex_m2, [], res_m2, output_dir=str(out_dir)) == []

        # S1: citation or survey mention on a current-study representativeness claim is NOT exempted
        reg = _demo_registry()
        bad_cite_paper = (
            "\\begin{document}\\section{Results}\n"
            "The scalar estimates are nationally representative of students \\parencite{seed_chen2007}.\n\n"
            "\\section{Limitations}\n"
            "Every estimate reported here is unweighted.\n"
            "\\end{document}\n"
        )
        assert not design_conformance.check_design_claims(bad_cite_paper, reg, dataset="gen_anx_demo").ok
        assert len(manuscript_checks.check_national_representative_claim(bad_cite_paper, {})) == 1

    # M3: reversed anxiety scale and positive-affect scale do NOT invert truthful "high score" prose
    pos_folder = tmp_path / "pos_scale"
    pos_folder.mkdir(parents=True, exist_ok=True)
    pos_reg = _demo_registry()
    pos_reg["item_banks"] = {
        "joy_bank": {
            "scale_name": "Mathematics Enjoyment",
            "items": ["IT_J01", "IT_J02"],
            "item_labels": {"IT_J01": "I enjoy math", "IT_J02": "Math is fun"},
            "response_labels": {"1": "Strongly agree", "2": "Agree", "3": "Disagree", "4": "Strongly disagree"},
        }
    }
    raw_pos = yaml.safe_dump(pos_reg, sort_keys=False).encode("utf-8")
    (pos_folder / "registry.yaml").write_bytes(raw_pos)
    rec_pos = {"path": "registry.yaml", "sha256": hashlib.sha256(raw_pos).hexdigest(), "source": "registry.yaml"}
    with registry_resolver.activated(pos_folder, rec_pos):
        assert not prose_checks.b69_has_reverse_negative_affect_polarity(
            "Students with frequent anxiety were also surveyed.",
            {"scale_name": "Mathematics Enjoyment"},
            data_report={"scale_name": "Mathematics Enjoyment"},
            output_dir=str(pos_folder),
        )

    with _activate(tmp_path, sub="rev_anx") as rev_dir:
        dr_rev = {
            "scale_name": "Mathematics Anxiety",
            "reverse_coding": {"IT_Q01": {"reversed": True, "max_code": 4}},
        }
        (rev_dir / "data_report.json").write_text(json.dumps(dr_rev), encoding="utf-8")
        assert not prose_checks.b69_has_reverse_negative_affect_polarity(
            "A counselor who reads a high score on the scale notes frequent anxiety.",
            {},
            data_report=dr_rev,
            output_dir=str(rev_dir),
        )


def test_b69_diff_review_r2_subject_verbs_reversal_order_and_line_wraps(tmp_path: Path) -> None:
    with _activate(tmp_path) as out_dir:
        res = _r122_like_results()
        res["measurement_results"]["P3_cfa_numeric_sensitivity"] = {
            "estimator": "MLR",
            "fit": {"cfi": 0.960, "tli": 0.955, "rmsea": 0.055, "srmr": 0.040},
        }
        analysis_output_contract.ensure_measurement_rules(res)
        ntex = _write_numbers_and_files(out_dir, res)

        # R2-M1: subject NP followed by finite verb phrase does not swallow predicate words
        for s_in, s_exp in [
            (
                "The \\val{results.measurement_results.P5_dif.GRP_SEX.n} students with a recorded gender entered the model.",
                "students with a recorded gender and at least four observed item responses entered the model.",
            ),
            (
                "All \\val{results.measurement_results.P5_dif.GRP_SEX.n} students with a recorded gender appear in Table 5.",
                "students with a recorded gender and at least four observed item responses appear in Table 5.",
            ),
            (
                "The \\val{results.measurement_results.P5_dif.GRP_SEX.n} students with a recorded home language entered the DIF screen.",
                "students with a recorded home language and at least four observed item responses entered the DIF screen.",
            ),
        ]:
            doc = f"\\begin{{document}}\\section{{Results}}\n{s_in}\n\\end{{document}}\n"
            assert len(released_facts.claim_number_conflict_findings(doc, ntex, [], res, output_dir=str(out_dir))) == 1
            rep, _ = prose_checks.repair_reader_prose_artifacts(doc, output_dir=str(out_dir), results=res)
            assert s_exp in rep
            assert released_facts.claim_number_conflict_findings(rep, ntex, [], res, output_dir=str(out_dir)) == []

        # R2-M2: explicit reversal in data_report overrides raw questionnaire description in Method
        dr_rev = {
            "scale_name": "Mathematics Anxiety",
            "reversed_applied": ["IT_Q01"],
        }
        (out_dir / "data_report.json").write_text(json.dumps(dr_rev), encoding="utf-8")
        doc_rev = (
            "\\begin{document}\\section{Method}\n"
            "In the source instrument, higher codes indicate greater disagreement with an anxiety statement.\n"
            "\\section{Discussion}\n"
            "A counselor who reads a high score on the scale is reading a signal that the student reports frequent anxiety.\n"
            "\\end{document}\n"
        )
        assert not prose_checks.b69_has_reverse_negative_affect_polarity(
            doc_rev, {}, data_report=dr_rev, output_dir=str(out_dir)
        )
        rep_rev, _ = prose_checks.repair_reader_prose_artifacts(doc_rev, output_dir=str(out_dir), results={})
        assert "reads a high score on the scale" in rep_rev
        (out_dir / "data_report.json").write_text(json.dumps({"analytic_n": 4190}), encoding="utf-8")

        # R2-M3, R2-S1, R2-S2: soft single-\n line wraps, GRM \subsection fallback, Within every item after '. ', and leading robust caveat
        doc_grm_sub_only = (
            "\\begin{document}\n"
            "\\section{Method}\n"
            "\\subsection{Graded Response Calibration}\n"
            "We fit a graded response model. Convergence is stated explicitly in the results.\n\n"
            "\\section{Results}\n"
            "\\subsection{Graded Response Model}\n\n"
            "Item discriminations are steep across the central region of\n"
            "the latent continuum.\n"
            "\\end{document}\n"
        )
        assert len(released_facts.claim_number_conflict_findings(doc_grm_sub_only, ntex, [], res, output_dir=str(out_dir))) == 1
        rep_sub, _ = prose_checks.repair_reader_prose_artifacts(doc_grm_sub_only, output_dir=str(out_dir), results=res)
        assert "the latent continuum, and estimation converged." in rep_sub
        assert released_facts.claim_number_conflict_findings(rep_sub, ntex, [], res, output_dir=str(out_dir)) == []

        doc_wraps = (
            "\\begin{document}\n"
            "\\section{Results}\n\n"
            "The conditional standard error moves inversely,\n"
            "from \\val{results.figures_metadata.0.data_fit.axes.p2.y.1} at the upper end of its plotted range down to a minimum.\n\n"
            "Thresholds are ordered. Within every item, the spacing between the second and third thresholds "
            "is wider than the spacing between the first and second.\n\n"
            "Its analysed sample of \\val{results.measurement_results.P5_dif.GRP_SEX.n} differs from the analytic sample\n"
            "because five students lacked a gender code.\n\n"
            "In the numeric MLR sensitivity model,\n"
            "the comparative indices all pass.\n\n"
            "Although the robust CFI and TLI fall short of the threshold, the comparative indices all pass under standard scaling.\n"
            "\\end{document}\n"
        )
        rep_w, _ = prose_checks.repair_reader_prose_artifacts(doc_wraps, output_dir=str(out_dir), results=res)
        assert "from \\val{results.measurement_results.P4_grm.conditional_se_max} at the upper end" in rep_w
        assert "Thresholds are ordered. The spacing between the second and third thresholds is wider" in rep_w
        assert "had fewer than four observed item responses." in rep_w
        assert "In the numeric MLR sensitivity model,\nthe comparative indices all pass." in rep_w
        assert "unlike their robust counterparts" not in rep_w
        assert released_facts.claim_number_conflict_findings(rep_w, ntex, [], res, output_dir=str(out_dir)) == []

        doc_same_sent = (
            "\\begin{document}\\section{Method}\n"
            "In the source instrument, higher codes indicate greater disagreement with an anxiety statement; "
            "all items were reverse-coded prior to analysis.\n"
            "\\section{Discussion}\n"
            "A counselor who reads a high score on the scale is reading a signal that the student reports frequent anxiety.\n"
            "\\end{document}\n"
        )
        assert not prose_checks.b69_has_reverse_negative_affect_polarity(
            doc_same_sent, {}, data_report={"scale_name": "Mathematics Anxiety"}, output_dir=str(out_dir)
        )
        rep_same, _ = prose_checks.repair_reader_prose_artifacts(doc_same_sent, output_dir=str(out_dir), results=res)
        assert "reads a high score on the scale" in rep_same


def test_b69_diff_review_r3_three_word_groups_comments_nested_headers_and_active_reversal(tmp_path: Path) -> None:
    with _activate(tmp_path) as out_dir:
        res = _r122_like_results()
        res["measurement_results"]["P3_cfa_numeric_sensitivity"] = {
            "estimator": "MLR",
            "fit": {"cfi": 0.960, "tli": 0.955, "rmsea": 0.055, "srmr": 0.040},
        }
        analysis_output_contract.ensure_measurement_rules(res)
        ntex = _write_numbers_and_files(out_dir, res)

        # R3-M1 + R3-S1: 3-word grouping labels with multiple head nouns, solo demographic noun before <verb> <head_noun>, and singular missing-group noun
        for s_in, s_exp in [
            (
                "The \\val{results.measurement_results.P5_dif.GRP_SEX.n} students with a recorded parental education level entered the DIF screen.",
                "students with a recorded parental education level and at least four observed item responses entered the DIF screen.",
            ),
            (
                "The \\val{results.measurement_results.P5_dif.GRP_SEX.n} students with a recorded home language code entered the DIF screen.",
                "students with a recorded home language code and at least four observed item responses entered the DIF screen.",
            ),
            (
                "The \\val{results.measurement_results.P5_dif.GRP_SEX.n} students with a recorded first-generation immigrant background entered the DIF screen.",
                "students with a recorded first-generation immigrant background and at least four observed item responses entered the DIF screen.",
            ),
            (
                "The \\val{results.measurement_results.P5_dif.GRP_SEX.n} students with a recorded sex define group membership.",
                "students with a recorded sex and at least four observed item responses define group membership.",
            ),
            (
                "Its analysed sample of \\val{results.measurement_results.P5_dif.GRP_SEX.n} differs because one student lacked a gender code.",
                "because one student lacked a gender code and \\val{results.measurement_results.P5_dif.GRP_SEX.n_dropped_sparse_rest} students with a recorded gender had fewer than four observed item responses.",
            ),
        ]:
            doc = f"\\begin{{document}}\\section{{Results}}\n{s_in}\n\\end{{document}}\n"
            assert len(released_facts.claim_number_conflict_findings(doc, ntex, [], res, output_dir=str(out_dir))) == 1
            rep1, _ = prose_checks.repair_reader_prose_artifacts(doc, output_dir=str(out_dir), results=res)
            assert s_exp in rep1
            assert released_facts.claim_number_conflict_findings(rep1, ntex, [], res, output_dir=str(out_dir)) == []
            rep2, _ = prose_checks.repair_reader_prose_artifacts(rep1, output_dir=str(out_dir), results=res)
            assert rep2 == rep1

        # R3-M2: standalone and inline LaTeX % comments preserve sentence-initial case and 1:1 conflict/repair parity
        doc_cmt = (
            "\\begin{document}\\section{Results}\n"
            "% Compare later with numeric MLR sensitivity\n"
            "The comparative indices all pass.\n\n"
            "% Do not drop any item\n"
            "Every standardized loading exceeds \\val{results.measurement_results.P3_cfa.loadings.3.est_std}, "
            "ranging from \\val{results.measurement_results.P3_cfa.loadings.3.est_std} to \\val{results.measurement_results.P3_cfa.loadings.4.est_std}.\n"
            "\\end{document}\n"
        )
        assert len(released_facts.claim_number_conflict_findings(doc_cmt, ntex, [], res, output_dir=str(out_dir))) == 2
        rep_cmt, _ = prose_checks.repair_reader_prose_artifacts(doc_cmt, output_dir=str(out_dir), results=res)
        assert "\nThe standard WLSMV comparative indices pass (unlike their robust counterparts)." in rep_cmt
        assert "\nStandardized loadings are high across all items," in rep_cmt
        assert released_facts.claim_number_conflict_findings(rep_cmt, ntex, [], res, output_dir=str(out_dir)) == []

        # R3-M3: nested braces in \subsection, Samejima cue parity, blank line with spaces "\n  \n", and Results without GRM cue
        doc_nested_unfulfilled = (
            "\\begin{document}\\section{Method}\n"
            "\\subsection{\\emph{Graded Response} Calibration}\n"
            "We fit Samejima's model. Convergence is stated explicitly in the results.\n\n"
            "\\section{Results}\n"
            "\\subsection{\\emph{Samejima} Model}\n\n"
            "Item discriminations are steep across the six items.\n\n"
            "\\subsection{Confirmatory Factor Analysis}\n\n"
            "In the CFA model, estimation converged.\n"
            "\\end{document}\n"
        )
        assert len(released_facts.claim_number_conflict_findings(doc_nested_unfulfilled, ntex, [], res, output_dir=str(out_dir))) == 1
        rep_nu, _ = prose_checks.repair_reader_prose_artifacts(doc_nested_unfulfilled, output_dir=str(out_dir), results=res)
        assert "steep across the six items, and estimation converged." in rep_nu
        assert released_facts.claim_number_conflict_findings(rep_nu, ntex, [], res, output_dir=str(out_dir)) == []

        doc_nested_fulfilled = (
            "\\begin{document}\\section{Method}\n"
            "\\subsection{\\emph{Graded Response} Calibration}\n"
            "We fit Samejima's model. Convergence is stated explicitly in the results.\n\n"
            "\\section{Results}\n"
            "\\subsection{\\emph{Samejima} Model}\n\n"
            "Item discriminations are steep across the six items.\n  \n"
            "Estimation converged normally.\n"
            "\\end{document}\n"
        )
        assert released_facts.claim_number_conflict_findings(doc_nested_fulfilled, ntex, [], res, output_dir=str(out_dir)) == []

        doc_spaced_blank = (
            "\\begin{document}\\section{Method}\n"
            "We fit Samejima's model. Convergence is stated explicitly in the results.\n  \n"
            "In the CFA model, we inspect fit.\n\n"
            "\\section{Results}\n"
            "Samejima's model yielded steep discriminations.\n  \n"
            "In the CFA model, estimation converged.\n"
            "\\end{document}\n"
        )
        assert len(released_facts.claim_number_conflict_findings(doc_spaced_blank, ntex, [], res, output_dir=str(out_dir))) == 1
        rep_sb, _ = prose_checks.repair_reader_prose_artifacts(doc_spaced_blank, output_dir=str(out_dir), results=res)
        assert "steep discriminations, and estimation converged." in rep_sb
        assert released_facts.claim_number_conflict_findings(rep_sb, ntex, [], res, output_dir=str(out_dir)) == []

        doc_no_grm_in_res = (
            "\\begin{document}\\section{Method}\n"
            "We fit a graded response model. Convergence is stated explicitly in the results.\n\n"
            "\\section{Results}\n"
            "Descriptive statistics are shown in Table 1.\n"
            "\\end{document}\n"
        )
        assert released_facts.claim_number_conflict_findings(doc_no_grm_in_res, ntex, [], res, output_dir=str(out_dir)) == []

        # R3-M4: active-registry prose reversal ("recoded so higher", "items were reverse-coded") short-circuits lbl_map and _B68_REVERSE_POLARITY_DECL_RE
        for meth_line in [
            "In the raw instrument, higher values correspond to lower anxiety; all items were reverse-coded prior to analysis.",
            "In the source questionnaire, higher codes indicate greater disagreement; items were recoded so higher scores reflect higher anxiety.",
        ]:
            doc_act_rev = (
                f"\\begin{{document}}\\section{{Method}}\n{meth_line}\n"
                "\\section{{Discussion}}\n"
                "A counselor who reads a high score on the scale is reading a signal that the student reports frequent anxiety.\n"
                "\\end{{document}}\n"
            )
            assert released_facts.claim_number_conflict_findings(doc_act_rev, ntex, [], res, output_dir=str(out_dir)) == []
            rep_ar, _ = prose_checks.repair_reader_prose_artifacts(doc_act_rev, output_dir=str(out_dir), results=res)
            assert "reads a high score on the scale" in rep_ar


def test_b69_diff_review_r4_grm_nonconvergence_comment_blocks_and_sentence_caps(tmp_path: Path) -> None:
    with _activate(tmp_path) as out_dir:
        res = _r122_like_results()
        res["measurement_results"]["P3_cfa_numeric_sensitivity"] = {
            "estimator": "MLR",
            "fit": {"cfi": 0.960, "tli": 0.955, "rmsea": 0.055, "srmr": 0.040},
        }
        analysis_output_contract.ensure_measurement_rules(res)
        ntex = _write_numbers_and_files(out_dir, res)

        # R4-M1: P4_grm.converged = False unfulfilled promise & already-fulfilled "did not converge"
        res_nc = json.loads(json.dumps(res))
        res_nc["measurement_results"]["P4_grm"]["converged"] = False
        doc_nc_unfulfilled = (
            "\\begin{document}\\section{Method}\n"
            "We fit a graded response model. Convergence is stated explicitly in the results.\n\n"
            "\\section{Results}\n"
            "The GRM was fitted on all respondents.\n"
            "\\end{document}\n"
        )
        assert len(released_facts.claim_number_conflict_findings(doc_nc_unfulfilled, ntex, [], res_nc, output_dir=str(out_dir))) == 1
        rep_nc1, _ = prose_checks.repair_reader_prose_artifacts(doc_nc_unfulfilled, output_dir=str(out_dir), results=res_nc)
        assert "The GRM was fitted on all respondents, though estimation did not converge." in rep_nc1
        assert released_facts.claim_number_conflict_findings(rep_nc1, ntex, [], res_nc, output_dir=str(out_dir)) == []
        rep_nc2, _ = prose_checks.repair_reader_prose_artifacts(rep_nc1, output_dir=str(out_dir), results=res_nc)
        assert rep_nc2 == rep_nc1

        doc_nc_already = (
            "\\begin{document}\\section{Method}\n"
            "We fit a graded response model. Convergence is stated explicitly in the results.\n\n"
            "\\section{Results}\n"
            "The GRM did not converge under default tolerances.\n"
            "\\end{document}\n"
        )
        assert released_facts.claim_number_conflict_findings(doc_nc_already, ntex, [], res_nc, output_dir=str(out_dir)) == []
        rep_nca, _ = prose_checks.repair_reader_prose_artifacts(doc_nc_already, output_dir=str(out_dir), results=res_nc)
        assert rep_nca == doc_nc_already

        # R4-M2: commented-out "% \begin{table}" before live Results prose & "\item"/"\section" inside inline % comment
        doc_cmt_tbl = (
            "\\begin{document}\\section{Method}\n"
            "We fit a graded response model. Convergence is stated explicitly in the results.\n\n"
            "\\section{Results}\n"
            "% \\begin{table} moved below\n"
            "The graded response model was fitted to all respondents.\n"
            "\\begin{table}\\caption{GRM fit.}\\end{table}\n"
            "\\end{document}\n"
        )
        assert len(released_facts.claim_number_conflict_findings(doc_cmt_tbl, ntex, [], res, output_dir=str(out_dir))) == 1
        rep_ct, _ = prose_checks.repair_reader_prose_artifacts(doc_cmt_tbl, output_dir=str(out_dir), results=res)
        assert "fitted to all respondents, and estimation converged." in rep_ct
        assert released_facts.claim_number_conflict_findings(rep_ct, ntex, [], res, output_dir=str(out_dir)) == []

        doc_inline_item = (
            "\\begin{document}\\section{Results}\n"
            "In the numeric MLR sensitivity model, % see \\item 2 or \\section{Appendix}\n"
            "the comparative indices all pass.\n"
            "\\end{document}\n"
        )
        assert released_facts.claim_number_conflict_findings(doc_inline_item, ntex, [], res, output_dir=str(out_dir)) == []
        rep_ii, _ = prose_checks.repair_reader_prose_artifacts(doc_inline_item, output_dir=str(out_dir), results=res)
        assert "standard WLSMV" not in rep_ii
        assert "the comparative indices all pass." in rep_ii

        # R4-M3 + R4-S1: sentence-initial "The confidence intervals..." / "Because records..." and LaTeX "100\%" hit rate
        doc_caps = (
            "\\begin{document}\\section{Results}\n"
            "The confidence intervals for the six items overlap substantially in the loading plot.\n\n"
            "Because records with an empty gender code are excluded, the DIF sample comprises "
            "\\val{results.measurement_results.P5_dif.GRP_SEX.n} students.\n\n"
            "The screening rule achieves a hit rate of 100\\% and no false positives.\n"
            "\\end{document}\n"
        )
        assert len(released_facts.claim_number_conflict_findings(doc_caps, ntex, [], res, output_dir=str(out_dir))) == 3
        rep_caps, _ = prose_checks.repair_reader_prose_artifacts(doc_caps, output_dir=str(out_dir), results=res)
        assert "\nThe intervals overlap only within adjacent loading tiers" in rep_caps
        assert "\nBecause records with an empty gender code and \\val{results.measurement_results.P5_dif.GRP_SEX.n_dropped_sparse_rest} records" in rep_caps
        assert "The screening rule pairs statistical significance with a substantive effect-size floor." in rep_caps
        assert released_facts.claim_number_conflict_findings(rep_caps, ntex, [], res, output_dir=str(out_dir)) == []


def test_b69_diff_review_r5_fastpath_guards_semicolon_clauses_and_design_comments(tmp_path: Path) -> None:
    with _activate(tmp_path) as out_dir:
        res = _r122_like_results()
        analysis_output_contract.ensure_measurement_rules(res)
        ntex = _write_numbers_and_files(out_dir, res)

        # R5-M1: single-\n soft wraps across fast-path guard words & singular "threshold"
        doc_wraps_fp = (
            "\\begin{document}\\section{Results}\n"
            "The planned measurement models\nhas six components.\n\n"
            "Internal consistency is reported with two coefficients\nand one.\n\n"
            "Internal consistency is also reported with two coefficients and\none.\n\n"
            "The spacing between the second and third threshold is wider than that between the first and second.\n\n"
            "Students contribute whenever they answered\nthat item and at least one other.\n\n"
            "The screening rule achieves a hit\nrate of one and no false positives.\n\n"
            "A counselor who reads a high score\non the scale is reading a signal that the student reports frequent anxiety.\n"
            "\\end{document}\n"
        )
        assert len(released_facts.claim_number_conflict_findings(doc_wraps_fp, ntex, [], res, output_dir=str(out_dir))) == 7
        rep_fp1, _ = prose_checks.repair_reader_prose_artifacts(doc_wraps_fp, output_dir=str(out_dir), results=res)
        assert released_facts.claim_number_conflict_findings(rep_fp1, ntex, [], res, output_dir=str(out_dir)) == []
        rep_fp2, _ = prose_checks.repair_reader_prose_artifacts(rep_fp1, output_dir=str(out_dir), results=res)
        assert rep_fp2 == rep_fp1
        assert "low raw score on the unreversed scale" in rep_fp1

        # R5-M2: semicolon-joined multi-clause sentences for hit-rate & CI-overlap
        doc_semi = (
            "\\begin{document}\\section{Results}\n"
            "The procedure achieves a hit rate of one and no false positives; "
            "the wrapper also shows a hit rate of 1.0 and zero false positives.\n\n"
            "In the loading plot, the confidence intervals overlap substantially; "
            "across items, the intervals overlap extensively.\n"
            "\\end{document}\n"
        )
        assert len(released_facts.claim_number_conflict_findings(doc_semi, ntex, [], res, output_dir=str(out_dir))) == 4
        rep_s1, _ = prose_checks.repair_reader_prose_artifacts(doc_semi, output_dir=str(out_dir), results=res)
        assert released_facts.claim_number_conflict_findings(rep_s1, ntex, [], res, output_dir=str(out_dir)) == []
        rep_s2, _ = prose_checks.repair_reader_prose_artifacts(rep_s1, output_dir=str(out_dir), results=res)
        assert rep_s2 == rep_s1

        # R5-S1: B69-1 sentence-initial "Its plotted bound" + design_conformance % comment parity under active registry
        doc_init_fb = "\\begin{document}\\section{Results}\n\\val{results.figures_metadata.0.data_fit.axes.p2.y.1} bounds the panel.\n\\end{document}\n"
        rep_ifb, _ = prose_checks.repair_reader_prose_artifacts(doc_init_fb, output_dir=str(out_dir), results=res)
        assert "\nIts plotted bound bounds the panel." in rep_ifb

        reg_obj = registry_resolver.active().content()
        tex_commented_disc = (
            "% Every estimate reported here is unweighted.\n"
            "Large-scale international surveys administer questionnaires to nationally representative samples.\n"
        )
        assert not design_conformance.check_design_claims(tex_commented_disc, reg_obj).ok

        tex_commented_claim = (
            "Every estimate reported here is unweighted.\n\n"
            "% Section 4 checks whether our estimates are nationally representative.\n"
            "Descriptive statistics appear in Table 1.\n"
        )
        assert design_conformance.check_design_claims(tex_commented_claim, reg_obj).ok


def test_b69_diff_review_r6_clause_word_and_emdash_boundaries(tmp_path: Path) -> None:
    with _activate(tmp_path) as out_dir:
        res = _r122_like_results()
        analysis_output_contract.ensure_measurement_rules(res)
        ntex = _write_numbers_and_files(out_dir, res)

        # R6-M1: word-bounded _B69_HIT_RATE_UNDER_PAT & non-restrictive comma preservation
        for s_in, s_exp in [
            (
                "The screening wrapper achieves a hit rate of 1.0 and no false positives under the joint rule: no item comes close to the effect-size floor.",
                "The screening wrapper pairs statistical significance with a substantive effect-size floor: no item comes close to the effect-size floor.",
            ),
            (
                "The screening wrapper achieves a hit rate of 1.0 and no false positives under the joint rule and flags zero items in this sample.",
                "The screening wrapper pairs statistical significance with a substantive effect-size floor and flags zero items in this sample.",
            ),
            (
                "(The screening wrapper achieves a hit rate of 1.0 and no false positives under the joint rule) in synthetic checks.",
                "(The screening wrapper pairs statistical significance with a substantive effect-size floor) in synthetic checks.",
            ),
            (
                "The screening rule is conservative, with a hit rate of one and no false positives, which keeps false alarms low.",
                "The screening rule is conservative, which keeps false alarms low.",
            ),
        ]:
            doc = f"\\begin{{document}}\\section{{Results}}\n{s_in}\n\\end{{document}}\n"
            assert len(released_facts.claim_number_conflict_findings(doc, ntex, [], res, output_dir=str(out_dir))) == 1
            rep1, _ = prose_checks.repair_reader_prose_artifacts(doc, output_dir=str(out_dir), results=res)
            assert s_exp in rep1
            assert released_facts.claim_number_conflict_findings(rep1, ntex, [], res, output_dir=str(out_dir)) == []
            rep2, _ = prose_checks.repair_reader_prose_artifacts(rep1, output_dir=str(out_dir), results=res)
            assert rep2 == rep1

        # R6-M2: GRM across-item range before "for the [six] anxiety items" / "item bank" never glues orphan "s." or "bank."
        for g_in, g_exp in [
            (
                "The second threshold lies between \\val{results.measurement_results.P4_grm.params.3.b.1} and \\val{results.measurement_results.P4_grm.params.0.b.1} for the anxiety items.",
                "and \\val{results.measurement_results.P4_grm.params.4.b.1} for the anxiety items.",
            ),
            (
                "The second threshold lies between \\val{results.measurement_results.P4_grm.params.3.b.1} and \\val{results.measurement_results.P4_grm.params.0.b.1} for the anxiety item bank.",
                "and \\val{results.measurement_results.P4_grm.params.4.b.1} for the anxiety item bank.",
            ),
            (
                "The second threshold lies between \\val{results.measurement_results.P4_grm.params.3.b.1} and \\val{results.measurement_results.P4_grm.params.0.b.1} for the six anxiety items.",
                "and \\val{results.measurement_results.P4_grm.params.4.b.1} for the six anxiety items.",
            ),
            (
                "The second threshold lies between \\val{results.measurement_results.P4_grm.params.3.b.1} and \\val{results.measurement_results.P4_grm.params.0.b.1} for the six items in this item bank.",
                "and \\val{results.measurement_results.P4_grm.params.4.b.1} for the six items in this item bank.",
            ),
        ]:
            doc_g = f"\\begin{{document}}\\section{{Results}}\n{g_in}\n\\end{{document}}\n"
            assert len(released_facts.claim_number_conflict_findings(doc_g, ntex, [], res, output_dir=str(out_dir))) == 1
            rep_g, _ = prose_checks.repair_reader_prose_artifacts(doc_g, output_dir=str(out_dir), results=res)
            assert g_exp in rep_g
            assert released_facts.claim_number_conflict_findings(rep_g, ntex, [], res, output_dir=str(out_dir)) == []

        # R6-M3 + R6-S1: DIF "one other in the item bank", LaTeX "---" em-dashes, and copula "is at \val{...}"
        for d_in, d_exp in [
            (
                "Students contribute whenever they answered that item and at least one other in the item bank.",
                "answered that item and at least three others in the item bank.",
            ),
            (
                "The DIF analysis ran on the \\val{results.measurement_results.P5_dif.GRP_SEX.n} students with a recorded gender---of whom half are female.",
                "students with a recorded gender and at least four observed item responses---of whom half are female.",
            ),
            (
                "The DIF analysis ran on the \\val{results.measurement_results.P5_dif.GRP_SEX.n} students with a recorded home language---of whom half speak English.",
                "students with a recorded home language and at least four observed item responses---of whom half speak English.",
            ),
            (
                "The DIF sample of \\val{results.measurement_results.P5_dif.GRP_SEX.n} differs because five students lacked a gender code---those cases are omitted.",
                "had fewer than four observed item responses---those cases are omitted.",
            ),
            (
                "The upper axis limit is at \\val{results.figures_metadata.0.data_fit.axes.p2.y.1}.",
                "The upper axis limit is at its plotted bound.",
            ),
        ]:
            doc_d = f"\\begin{{document}}\\section{{Results}}\n{d_in}\n\\end{{document}}\n"
            assert len(released_facts.claim_number_conflict_findings(doc_d, ntex, [], res, output_dir=str(out_dir))) == 1
            rep_d, _ = prose_checks.repair_reader_prose_artifacts(doc_d, output_dir=str(out_dir), results=res)
            assert d_exp in rep_d
            assert released_facts.claim_number_conflict_findings(rep_d, ntex, [], res, output_dir=str(out_dir)) == []


