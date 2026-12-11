"""Batch 67: Round 120 root-cause repairs (fork-free, synthetic gen_* fixtures only)."""
from __future__ import annotations

import json
import re
import shutil
import time
from pathlib import Path

import pandas as pd
import pytest
import yaml

from src import (
    analysis_helpers as helpers,
    dataset_texts,
    finalize,
    jargon,
    manuscript_linter,
    name_labels,
    numbers,
    prose_checks,
    registry_resolver,
    released_facts,
)

ROOT = Path(__file__).resolve().parents[1]
MR = "results.measurement_results"
ITEMS = ("item_diff", "item_tense", "item_nerv", "item_help", "item_marks", "item_fail")
STEMS = {
    "item_diff": "I often worry that it will be difficult for me in mathematics classes",
    "item_tense": "I get very tense when I have to do mathematics homework",
    "item_nerv": "I get very nervous doing mathematics problems",
    "item_help": "I feel helpless when doing a mathematics problem",
    "item_marks": "I worry that I will get poor marks in mathematics",
    "item_fail": "I feel anxious about failing in mathematics",
}
THETA = [round(-3.0 + 0.25 * i, 2) for i in range(25)]
INFO = [
    0.134555, 0.303, 0.678, 1.486, 3.124, 6.024, 10.005, 13.635, 15.687, 16.427,
    16.499, 16.322, 15.704, 14.525, 13.681, 14.873, 16.834, 15.76, 11.278, 6.474,
    3.235, 1.501, 0.673, 0.297, 0.130271,
]
# Category "4" ("Strongly disagree") is strictly minimal on 3 of 6 items
# (item_diff, item_marks, item_fail), while category "1" ("Strongly agree")
# is smaller on item_tense, item_nerv, and item_help.
DIST_THREE_OF_SIX = {
    "item_diff": {"1": 21.15, "2": 39.27, "3": 25.00, "4": 14.58},
    "item_tense": {"1": 13.85, "2": 36.12, "3": 34.62, "4": 15.41},
    "item_nerv": {"1": 11.67, "2": 29.52, "3": 42.19, "4": 16.63},
    "item_help": {"1": 10.67, "2": 26.82, "3": 43.13, "4": 19.37},
    "item_marks": {"1": 23.09, "2": 39.88, "3": 24.42, "4": 12.61},
    "item_fail": {"1": 24.87, "2": 35.10, "3": 24.51, "4": 15.52},
}


def _registry(include_reversed_response_labels: bool = True) -> dict:
    bank: dict = {
        "scale_name": "Mathematics Anxiety",
        "items": list(ITEMS),
        "item_labels": dict(STEMS),
    }
    if include_reversed_response_labels:
        bank["response_labels"] = {
            "Strongly agree": 1,
            "Agree": 2,
            "Disagree": 3,
            "Strongly disagree": 4,
        }
    return {
        "name": "gen_mathanx_demo",
        "title": "Student Questionnaire Mathematics Anxiety Extract",
        "display_name": "Student Questionnaire Mathematics Anxiety",
        "data_file": "gen_mathanx_demo/extract.sav",
        "levels": {"student": 500},
        "temporal_order": ["wave_one"],
        "survey_design": {
            "cluster": {"available": True, "id_variable": "school_code"},
            "weights": {"available": True, "primary_weight": "student_wt"},
            "replicate_weights": {"available": False, "reason": "none in extract"},
        },
        "missingness": {"sentinel_codes_or_labels": [99]},
        "item_banks": {"anx_bank": bank},
        "variables": {
            "outcomes": [],
            "predictors": {
                "background": [
                    {
                        "name": "gender_code",
                        "label": "Student gender",
                        "type": "categorical",
                        "wave": "wave_one",
                        "protected_attribute": True,
                        "codebook": {"real_value_labels": {"1": "Female", "2": "Male"}},
                    }
                ]
                + [
                    {"name": code, "label": STEMS[code], "type": "ordinal", "wave": "wave_one"}
                    for code in ITEMS
                ]
            },
        },
    }


def _activate(tmp_path: Path, include_reversed_response_labels: bool = True):
    folder = tmp_path / "run_reg_dir"
    folder.mkdir(parents=True, exist_ok=True)
    reg_bytes = yaml.safe_dump(
        _registry(include_reversed_response_labels=include_reversed_response_labels),
        sort_keys=False,
    ).encode("utf-8")
    (folder / "registry.yaml").write_bytes(reg_bytes)
    rec = {
        "path": "registry.yaml",
        "sha256": registry_resolver.sha256_of(reg_bytes),
        "source": str(folder / "registry.yaml"),
    }
    return registry_resolver.activated(folder, rec)


def _results(
    *,
    dist_map: dict[str, dict[str, float]] | None = None,
    step0_tli: float | None = None,
    ti_override: dict[int, float] | None = None,
) -> dict:
    use_dist = dist_map or DIST_THREE_OF_SIX
    items = [
        {
            "item": code,
            "item_label": STEMS[code],
            "label": STEMS[code][:48],
            "response_distribution": dict(use_dist[code]),
        }
        for code in ITEMS
    ]
    ti = list(INFO)
    for idx, val in (ti_override or {}).items():
        ti[idx] = val
    step0_fit: dict[str, float] = {
        "cfi": 0.994,
        "rmsea": 0.149,
        "srmr": 0.055,
        "chisq": 240.0,
        "df": 18.0,
        "pvalue": 0.0,
    }
    if step0_tli is not None:
        step0_fit["tli"] = step0_tli
    step0 = {"step": "configural", "fit": step0_fit, "converged": True, "holds": True}
    return {
        "measurement_results": {
            "P1_ctt": {
                "cronbach_alpha": 0.87,
                "items": items,
                "category_extremes": {
                    "1": {
                        "max_item": "item_fail",
                        "max_pct": 24.87,
                        "min_item": "item_help",
                        "min_pct": 10.67,
                    },
                    "4": {
                        "max_item": "item_help",
                        "max_pct": 19.37,
                        "min_item": "item_marks",
                        "min_pct": 12.61,
                    },
                },
            },
            "P2_omega": {"omega_total": 0.89},
            "P3_cfa": {
                "estimator": "WLSMV",
                "missing": "pairwise",
                "fit": {"cfi": 0.995, "tli": 0.991, "rmsea": 0.146, "srmr": 0.053},
                "fit_rule": {
                    "overall_pass": False,
                    "rmsea_pass": False,
                    "thresholds": {"cfi": 0.95, "tli_adequate": 0.90, "rmsea": 0.06, "srmr": 0.08},
                },
            },
            "P4_grm": {
                "theta_grid": list(THETA),
                "test_information": ti,
                "params": [{"item": code, "a": 1.8, "b": [-1.2, 0.1, 1.3]} for code in ITEMS],
            },
            "P5_dif": {
                "gender_code": {
                    "method": "available_rest_mean",
                    "n": 4190,
                    "effect_size_thresholds": {"negligible_max": 0.02},
                }
            },
            "P6_invariance": {
                "gender_code": {
                    "estimator": "WLSMV",
                    "steps": [step0],
                    "steps_by_name": {"configural": dict(step0)},
                }
            },
        }
    }


def _write_run_files(
    out_dir: Path,
    *,
    with_codebook_labels: bool = True,
    with_spec_labels: bool = True,
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    dr: dict = {"dataset": "gen_mathanx_demo", "analytic_n": 4552}
    if with_codebook_labels:
        dr["value_labels"] = {
            "item_diff": {
                "registry_codebook_codes": {
                    "1": "Strongly agree",
                    "2": "Agree",
                    "3": "Disagree",
                    "4": "Strongly disagree",
                }
            }
        }
    (out_dir / "data_report.json").write_text(json.dumps(dr), encoding="utf-8")
    if with_spec_labels:
        spec = {
            "dataset": "gen_mathanx_demo",
            "response_labels": {
                "Strongly agree": 1,
                "Agree": 2,
                "Disagree": 3,
                "Strongly disagree": 4,
            },
        }
        (out_dir / "research_spec.json").write_text(json.dumps(spec), encoding="utf-8")
    return dr


# ---------------------------------------------------------------------------
# B67-1: DIF method labels, _cleanup_removal_spacing, & step-14 scar/stutter
# ---------------------------------------------------------------------------


def test_b67_1_dif_method_labels_and_cleanup_under_active_registry(tmp_path: Path) -> None:
    sample = (
        "\\section{Method}\n"
        "The procedure uses \\texttt{available\\_rest\\_mean}, complete_case, "
        "pairwise_present, and listwise_complete.\n"
    )
    with _activate(tmp_path):
        lbls = name_labels.identifier_labels(None, "gen_mathanx_demo")
        assert lbls["available_rest_mean"] == "available-item rest mean"
        assert lbls["complete_case"] == "complete-case rest score"
        assert lbls["pairwise_present"] == "pairwise-present correlation"
        assert lbls["listwise_complete"] == "listwise deletion"
        out_tex, _ = name_labels.replace_machine_tokens_in_prose(sample)
        assert "available-item rest mean" in out_tex
        assert "complete-case rest score" in out_tex
        assert "pairwise-present correlation" in out_tex
        assert "listwise deletion" in out_tex

        unknown_clause = (
            "The rest score uses available items; the method is recorded as "
            "custom_unmapped_flag, and counts vary by item."
        )
        cleaned, _ = name_labels.replace_machine_tokens_in_prose(unknown_clause)
        assert "recorded as" not in cleaned
        assert cleaned == "The rest score uses available items, and counts vary by item."


def test_b67_1_no_registry_preserves_handwritten_token_removal() -> None:
    assert registry_resolver.active() is None
    lbls = name_labels.identifier_labels(None, "hsls09_public")
    assert "available_rest_mean" not in lbls
    sample = "The rest score uses available items; the method is recorded as available_rest_mean, and counts vary."
    cleaned, _ = name_labels.replace_machine_tokens_in_prose(sample, labels=lbls)
    assert "recorded as," in cleaned


def test_b67_1_prose_scar_and_stutter_repairs(tmp_path: Path) -> None:
    out_dir = tmp_path / "out"
    _write_run_files(out_dir)
    res = _results()
    # Exact r120 L292 scar
    scar = (
        "Because no student answered all items, the rest score is an available-item "
        "rest mean; the method is recorded as, and the analysed count for each item "
        "is the number of students with a usable rest mean and a recorded group."
    )
    # Pre-step-13 stutter when available_rest_mean maps to available-item rest mean
    stutter = (
        "Because no student answered all items, the rest score is an available-item "
        "rest mean; the method is recorded as available-item rest mean, and the "
        "analysed count for each item is the number of students."
    )
    # Non-redundant bare label needing article "the"
    bare_art = (
        "Differential functioning is tested across gender; the method is recorded as "
        "available-item rest mean, and alpha is .01."
    )
    with _activate(tmp_path):
        m1, rec1 = prose_checks.repair_reader_prose_artifacts(scar, results=res, output_dir=str(out_dir))
        assert "; the method is recorded as" not in m1
        assert "is an available-item rest mean, and the analysed count" in m1
        assert rec1["by_kind"].get("dangling_recorded_as_scar", 0) == 1

        m2, rec2 = prose_checks.repair_reader_prose_artifacts(stutter, results=res, output_dir=str(out_dir))
        assert "; the method is recorded as" not in m2
        assert "is an available-item rest mean, and the analysed count" in m2
        assert rec2["by_kind"].get("dangling_recorded_as_scar", 0) == 1

        m3, _ = prose_checks.repair_reader_prose_artifacts(bare_art, results=res, output_dir=str(out_dir))
        assert "the method is recorded as the available-item rest mean, and" in m3

        # Must 5.2: uncountable "listwise deletion" must NOT receive "the "
        listwise_ok = "Missing responses are dropped; the handling is recorded as listwise deletion, and counts match."
        m_lw, _ = prose_checks.repair_reader_prose_artifacts(listwise_ok, results=res, output_dir=str(out_dir))
        assert m_lw == listwise_ok


# ---------------------------------------------------------------------------
# B67-2: jargon singular/article agreement & prose scar repair
# ---------------------------------------------------------------------------


def test_b67_2_jargon_article_and_number_agreement_gated(tmp_path: Path) -> None:
    # Hand-written parity (no registry active) including detect_jargon (C1)
    assert registry_resolver.active() is None
    hw_out, _ = jargon.rewrite_jargon("Estimated through a certified wrapper that serializes.")
    assert hw_out == "Estimated through a analysis functions that serializes."
    hw_hits = jargon.detect_jargon("Estimated through a certified wrapper that serializes.")
    assert any(h.replacement == "analysis functions" for h in hw_hits)

    with _activate(tmp_path):
        g1, _ = jargon.rewrite_jargon("Estimated through a certified wrapper that serializes the ladder.")
        assert g1 == "Estimated through an analysis function that serializes the ladder."
        g2, _ = jargon.rewrite_jargon("Estimated through a certified R wrapper and certified wrappers.")
        assert g2 == "Estimated through an analysis function and analysis functions."
        g3, _ = jargon.rewrite_jargon("Note: A certified wrapper runs alongside a certified estimator and certified estimators.")
        assert g3 == "Note: An analysis function runs alongside an estimator and estimators."
        # Must 4: shared capitalized role terms stay lowercase mid-sentence
        g_roles, _ = jargon.rewrite_jargon("In our study, Critic ran and was checked by Analyst.")
        assert g_roles == "In our study, the reviewer ran and was checked by the analysis."
        det_roles = jargon.detect_jargon("In our study, Critic ran.")
        assert det_roles and det_roles[0].replacement == "the reviewer"
        det = jargon.detect_jargon("Estimated through a certified wrapper that serializes.")
        assert det and det[0].replacement == "an analysis function"

        out_dir = tmp_path / "out_j"
        _write_run_files(out_dir)
        scar = "Invariance is estimated through a analysis functions that serializes the fitted ladder."
        mended, rec = prose_checks.repair_reader_prose_artifacts(scar, results=_results(), output_dir=str(out_dir))
        assert mended == "Invariance is estimated through an analysis function that serializes the fitted ladder."
        assert rec["by_kind"].get("jargon_article_number_scar", 0) == 1


# ---------------------------------------------------------------------------
# B67-3 (M3, S4): CFA fit-index taxonomy (SRMR in incremental; RMSEA as residual)
# ---------------------------------------------------------------------------


def _conflicts(tex: str, res: dict, dr: dict) -> list[dict]:
    ntex = numbers.render_macros(numbers.inventory(res, dr))
    return released_facts.claim_number_conflict_findings(tex, ntex, (), res, data_report=dr)


def test_b67_3_cfa_fit_index_taxonomy_check_and_repair(tmp_path: Path) -> None:
    out_dir = tmp_path / "out3"
    dr = _write_run_files(out_dir)
    res = _results()

    s_abs = (
        "The single-factor ordinal model fit the data on the incremental indices "
        f"(CFI = \\val{{{MR}.P3_cfa.fit.cfi}}, TLI = \\val{{{MR}.P3_cfa.fit.tli}},\n"
        f"SRMR = \\val{{{MR}.P3_cfa.fit.srmr}}) but not on the residual index "
        f"(RMSEA = \\val{{{MR}.P3_cfa.fit.rmsea}})."
    )
    s_colon = (
        f"Its incremental indices are strong: CFI = \\val{{{MR}.P3_cfa.fit.cfi}} and "
        f"TLI = \\val{{{MR}.P3_cfa.fit.tli}}, both above the \\val{{{MR}.P3_cfa.fit_rule.thresholds.cfi}} "
        f"target, and SRMR = \\val{{{MR}.P3_cfa.fit.srmr}}, below the "
        f"\\val{{{MR}.P3_cfa.fit_rule.thresholds.srmr}} threshold."
    )
    s_cap_and_app = (
        f"A residual fit criterion (RMSEA = \\val{{{MR}.P3_cfa.fit.rmsea}}) failed. "
        "RMSEA, the residual index, exceeds the cutoff."
    )
    doc = "\n\n".join([s_abs, s_colon, s_cap_and_app])

    # Inactive: zero new B67 findings
    assert _conflicts(doc, res, dr) == []

    with _activate(tmp_path):
        pre = _conflicts(doc, res, dr)
        assert len(pre) == 5
        mended, rec = prose_checks.repair_reader_prose_artifacts(doc, results=res, output_dir=str(out_dir))
        assert "on the incremental and residual indices" in mended
        assert "but not on the approximation-error index" in mended
        assert "Its incremental and residual indices are strong:" in mended
        assert "An approximation-error fit criterion" in mended
        assert "RMSEA, the approximation-error index, exceeds" in mended
        assert rec["by_kind"].get("cfa_fit_index_taxonomy", 0) == 5
        post = _conflicts(mended, res, dr)
        assert post == []

        # Negative controls: r118 already-qualified sentence, contrast clauses, and negated RMSEA (Must 5.1)
        valid_ctrl = (
            f"The incremental and residual indices are strong: CFI = \\val{{{MR}.P3_cfa.fit.cfi}}, "
            f"TLI = \\val{{{MR}.P3_cfa.fit.tli}}, and SRMR = \\val{{{MR}.P3_cfa.fit.srmr}}. "
            f"Its incremental indices are strong: CFI = \\val{{{MR}.P3_cfa.fit.cfi}} while "
            f"the residual index SRMR = \\val{{{MR}.P3_cfa.fit.srmr}} is small. "
            f"Unlike SRMR, RMSEA is not a residual index (RMSEA = \\val{{{MR}.P3_cfa.fit.rmsea}}). "
            f"The incremental indices (CFI = \\val{{{MR}.P3_cfa.fit.cfi}}, whereas SRMR = \\val{{{MR}.P3_cfa.fit.srmr}}) hold."
        )
        assert _conflicts(valid_ctrl, res, dr) == []
        ctrl_out, _ = prose_checks.repair_reader_prose_artifacts(valid_ctrl, results=res, output_dir=str(out_dir))
        assert ctrl_out == valid_ctrl

        # Must 3: linear-time check on 26 \val macros without internal dots
        many_vals = "Its incremental indices are strong: " + ("\\val{count_key} " * 26) + "end."
        t_start = time.perf_counter()
        assert prose_checks.repair_reader_prose_artifacts(many_vals, results=res, output_dir=str(out_dir))[0] == many_vals
        assert (time.perf_counter() - t_start) < 0.15


# ---------------------------------------------------------------------------
# B67-4 (M5, C2): Universal cross-category population claims
# ---------------------------------------------------------------------------


def test_b67_4_universal_category_population_check_and_repair(tmp_path: Path) -> None:
    out_dir = tmp_path / "out4"
    dr = _write_run_files(out_dir)
    res = _results()

    # Exact r120 L335 shape (head already carries "category" -> must NOT emit "category ... category")
    s_l335 = (
        "The ``Strongly disagree'' category is the least populated throughout: "
        f"its largest share is \\val{{{MR}.P1_ctt.category_extremes.4.max_pct}} on the "
        "helplessness item and its smallest is "
        f"\\val{{{MR}.P1_ctt.category_extremes.4.min_pct}} on the worry-about-classes item."
    )
    # Bare quoted label without "category" -> MUST emit "category"
    s_bare = "``Strongly disagree'' is the least populated throughout."
    # Zero-item branch (m == 0): "Agree" (cat "2") is never the minimum
    s_zero = "The ``Agree'' category is the least populated throughout."

    with _activate(tmp_path):
        f_l335 = _conflicts(s_l335, res, dr)
        assert len(f_l335) == 1
        m_l335, rec1 = prose_checks.repair_reader_prose_artifacts(s_l335, results=res, output_dir=str(out_dir))
        assert "The ``Strongly disagree'' category is the least populated on three of the six items:" in m_l335
        assert "populated category" not in m_l335
        assert rec1["by_kind"].get("ctt_universal_category_population", 0) == 1
        assert _conflicts(m_l335, res, dr) == []

        m_bare, _ = prose_checks.repair_reader_prose_artifacts(s_bare, results=res, output_dir=str(out_dir))
        assert m_bare == "``Strongly disagree'' is the least populated category on three of the six items."

        f_zero = _conflicts(s_zero, res, dr)
        assert len(f_zero) == 1
        m_zero, _ = prose_checks.repair_reader_prose_artifacts(s_zero, results=res, output_dir=str(out_dir))
        assert m_zero == "The ``Agree'' category is not the least populated on any of the six items."
        assert _conflicts(m_zero, res, dr) == []


def test_b67_4_reversed_response_labels_and_true_universal_control(tmp_path: Path) -> None:
    # Only reversed response_labels {"Strongly disagree": 4} in spec/registry; no codebook value_labels;
    # second semicolon clause cites category_extremes.1.max_pct ("Strongly agree")!
    out_dir = tmp_path / "out4_rev"
    dr = _write_run_files(out_dir, with_codebook_labels=False, with_spec_labels=True)
    res = _results()
    tricky = (
        "The ``Strongly disagree'' category is the least populated throughout; "
        f"``Strongly agree'' reaches \\val{{{MR}.P1_ctt.category_extremes.1.max_pct}}."
    )
    with _activate(tmp_path, include_reversed_response_labels=True):
        pre = _conflicts(tricky, res, dr)
        assert len(pre) == 1
        mended, _ = prose_checks.repair_reader_prose_artifacts(tricky, results=res, output_dir=str(out_dir))
        assert "The ``Strongly disagree'' category is the least populated on three of the six items;" in mended

        # True 6/6 control & Should 1 conditional "whether" guard -> untouched
        all_six = {code: {"1": 25.0, "2": 35.0, "3": 30.0, "4": 10.0} for code in ITEMS}
        res_all = _results(dist_map=all_six)
        true_sent = "The ``Strongly disagree'' category is the least populated throughout."
        assert _conflicts(true_sent, res_all, dr) == []
        untouched, _ = prose_checks.repair_reader_prose_artifacts(true_sent, results=res_all, output_dir=str(out_dir))
        assert untouched == true_sent

        whether_sent = "We check whether the ``Strongly disagree'' category is the least populated throughout."
        assert _conflicts(whether_sent, res, dr) == []
        assert prose_checks.repair_reader_prose_artifacts(whether_sent, results=res, output_dir=str(out_dir))[0] == whether_sent


# ---------------------------------------------------------------------------
# B67-5 (M4): invariance_ladder.R TLI + unrecorded step-TLI check & list surgery
# ---------------------------------------------------------------------------


def test_b67_5_invariance_ladder_r_records_step_tli() -> None:
    r_src = (ROOT / "r_helpers" / "invariance_ladder.R").read_text(encoding="utf-8")
    fm_m = re.search(r"fitMeasures\s*\(\s*fit\s*,\s*c\(([^)]*)\)", r_src)
    assert fm_m is not None and '"tli"' in fm_m.group(1)
    if shutil.which("Rscript") is None:
        pytest.skip("Rscript is not installed")
    rows = []
    for g in ("Female", "Male"):
        for rep in range(25):
            base = (rep % 4) + 1
            rows.append(
                {
                    "item_a": base,
                    "item_b": ((base) % 4) + 1 if rep % 5 == 0 else base,
                    "item_c": max(1, min(4, base + (1 if rep % 3 == 0 else 0))),
                    "item_d": max(1, min(4, base - (1 if rep % 4 == 0 else 0))),
                    "grp": g,
                }
            )
    df = pd.DataFrame(rows)
    item_cols = ["item_a", "item_b", "item_c", "item_d"]
    model = "F =~ item_a + item_b + item_c + item_d"
    res = helpers.psy_invariance(df[item_cols], group=df["grp"], model=model, ordered=item_cols)
    assert "error" not in res, res.get("error")
    for step in res["steps"][:2]:
        assert "tli" in step["fit"]
        assert isinstance(step["fit"]["tli"], (int, float))
        assert 0.0 < float(step["fit"]["tli"]) <= 1.5


def test_b67_5_unrecorded_step_tli_check_and_list_surgery(tmp_path: Path) -> None:
    out_dir = tmp_path / "out5"
    dr = _write_run_files(out_dir)
    res_no_tli = _results(step0_tli=None)

    # 4-item middle (r120 L490)
    s4 = (
        f"The configural model fits with CFI = \\val{{{MR}.P6_invariance.gender_code.steps.0.fit.cfi}}, "
        "TLI above the adequate floor, "
        f"SRMR = \\val{{{MR}.P6_invariance.gender_code.steps.0.fit.srmr}}, and "
        f"RMSEA = \\val{{{MR}.P6_invariance.gender_code.steps.0.fit.rmsea}}."
    )
    # 3-item Oxford-comma with \val and decimal .90 inside TLI span (M4)
    s3 = (
        f"The configural model fits with CFI = \\val{{{MR}.P6_invariance.gender_code.steps.0.fit.cfi}}, "
        f"TLI above \\val{{{MR}.P3_cfa.fit_rule.thresholds.tli_adequate}} (.90), and "
        f"RMSEA = \\val{{{MR}.P6_invariance.gender_code.steps.0.fit.rmsea}}."
    )
    # 3-item trailing + steps_by_name
    s_trail3 = (
        f"The configural model fits with CFI = \\val{{{MR}.P6_invariance.gender_code.steps_by_name.configural.fit.cfi}}, "
        f"SRMR = \\val{{{MR}.P6_invariance.gender_code.steps_by_name.configural.fit.srmr}}, and "
        "TLI above .90."
    )
    # 2-item trailing
    s_trail2 = (
        f"The configural model fits with CFI = \\val{{{MR}.P6_invariance.gender_code.steps.0.fit.cfi}} "
        "and TLI above the adequate floor."
    )

    with _activate(tmp_path):
        for s in (s4, s3, s_trail3, s_trail2):
            f = _conflicts(s, res_no_tli, dr)
            assert len(f) == 1, s

        m4, rec4 = prose_checks.repair_reader_prose_artifacts(s4, results=res_no_tli, output_dir=str(out_dir))
        assert m4 == (
            f"The configural model fits with CFI = \\val{{{MR}.P6_invariance.gender_code.steps.0.fit.cfi}}, "
            f"SRMR = \\val{{{MR}.P6_invariance.gender_code.steps.0.fit.srmr}}, and "
            f"RMSEA = \\val{{{MR}.P6_invariance.gender_code.steps.0.fit.rmsea}}."
        )
        assert rec4["by_kind"].get("unrecorded_invariance_tli", 0) == 1

        m3, _ = prose_checks.repair_reader_prose_artifacts(s3, results=res_no_tli, output_dir=str(out_dir))
        assert m3 == (
            f"The configural model fits with CFI = \\val{{{MR}.P6_invariance.gender_code.steps.0.fit.cfi}} and "
            f"RMSEA = \\val{{{MR}.P6_invariance.gender_code.steps.0.fit.rmsea}}."
        )

        mt3, _ = prose_checks.repair_reader_prose_artifacts(s_trail3, results=res_no_tli, output_dir=str(out_dir))
        assert mt3 == (
            f"The configural model fits with CFI = \\val{{{MR}.P6_invariance.gender_code.steps_by_name.configural.fit.cfi}} and "
            f"SRMR = \\val{{{MR}.P6_invariance.gender_code.steps_by_name.configural.fit.srmr}}."
        )

        mt2, _ = prose_checks.repair_reader_prose_artifacts(s_trail2, results=res_no_tli, output_dir=str(out_dir))
        assert mt2 == f"The configural model fits with CFI = \\val{{{MR}.P6_invariance.gender_code.steps.0.fit.cfi}}."

        # Must 2: 4-item trailing keeps Oxford comma, introductory commas, & mixed P3_cfa + P6_invariance
        s_trail4 = (
            f"The configural model fits with chi-square = \\val{{{MR}.P6_invariance.gender_code.steps.0.fit.chisq}}, "
            f"CFI = \\val{{{MR}.P6_invariance.gender_code.steps.0.fit.cfi}}, "
            f"SRMR = \\val{{{MR}.P6_invariance.gender_code.steps.0.fit.srmr}}, and TLI above .90."
        )
        mt4, _ = prose_checks.repair_reader_prose_artifacts(s_trail4, results=res_no_tli, output_dir=str(out_dir))
        assert mt4 == (
            f"The configural model fits with chi-square = \\val{{{MR}.P6_invariance.gender_code.steps.0.fit.chisq}}, "
            f"CFI = \\val{{{MR}.P6_invariance.gender_code.steps.0.fit.cfi}}, and "
            f"SRMR = \\val{{{MR}.P6_invariance.gender_code.steps.0.fit.srmr}}."
        )

        s_intro2 = (
            "Across gender groups, the configural model fits with "
            f"CFI = \\val{{{MR}.P6_invariance.gender_code.steps.0.fit.cfi}}, and TLI above .90."
        )
        mi2, _ = prose_checks.repair_reader_prose_artifacts(s_intro2, results=res_no_tli, output_dir=str(out_dir))
        assert mi2 == (
            "Across gender groups, the configural model fits with "
            f"CFI = \\val{{{MR}.P6_invariance.gender_code.steps.0.fit.cfi}}."
        )

        s_intro3 = (
            "Across gender groups, the configural model fits with "
            f"CFI = \\val{{{MR}.P6_invariance.gender_code.steps.0.fit.cfi}}, TLI above .90, and "
            f"RMSEA = \\val{{{MR}.P6_invariance.gender_code.steps.0.fit.rmsea}}."
        )
        mi3, _ = prose_checks.repair_reader_prose_artifacts(s_intro3, results=res_no_tli, output_dir=str(out_dir))
        assert mi3 == (
            "Across gender groups, the configural model fits with "
            f"CFI = \\val{{{MR}.P6_invariance.gender_code.steps.0.fit.cfi}} and "
            f"RMSEA = \\val{{{MR}.P6_invariance.gender_code.steps.0.fit.rmsea}}."
        )

        s_mixed = (
            f"Like the single-group CFA (TLI = \\val{{{MR}.P3_cfa.fit.tli}}), the configural model "
            f"fits with CFI = \\val{{{MR}.P6_invariance.gender_code.steps.0.fit.cfi}}, TLI above .90, and "
            f"RMSEA = \\val{{{MR}.P6_invariance.gender_code.steps.0.fit.rmsea}}."
        )
        assert len(_conflicts(s_mixed, res_no_tli, dr)) == 1
        mmix, _ = prose_checks.repair_reader_prose_artifacts(s_mixed, results=res_no_tli, output_dir=str(out_dir))
        assert mmix == (
            f"Like the single-group CFA (TLI = \\val{{{MR}.P3_cfa.fit.tli}}), the configural model "
            f"fits with CFI = \\val{{{MR}.P6_invariance.gender_code.steps.0.fit.cfi}} and "
            f"RMSEA = \\val{{{MR}.P6_invariance.gender_code.steps.0.fit.rmsea}}."
        )

        for m in (m4, m3, mt3, mt2, mt4, mi2, mi3, mmix):
            assert _conflicts(m, res_no_tli, dr) == []

        # Negative controls: P3_cfa comparison, negation, and recorded step TLI
        neg_ctrl = (
            f"Unlike the single-group CFA (TLI = \\val{{{MR}.P3_cfa.fit.tli}}), the configural model "
            f"has CFI = \\val{{{MR}.P6_invariance.gender_code.steps.0.fit.cfi}} and omits TLI."
        )
        assert _conflicts(neg_ctrl, res_no_tli, dr) == []

        res_with_tli = _results(step0_tli=0.992)
        assert _conflicts(s4, res_with_tli, dr) == []
        keep_s4, _ = prose_checks.repair_reader_prose_artifacts(s4, results=res_with_tli, output_dir=str(out_dir))
        assert keep_s4 == s4


# ---------------------------------------------------------------------------
# B67-6 (M1): GRM test_information rounding-direction check & grammatical frames
# ---------------------------------------------------------------------------


def test_b67_6_grm_rounding_direction_frames_and_guards(tmp_path: Path) -> None:
    out_dir = tmp_path / "out6"
    dr = _write_run_files(out_dir)
    res = _results()

    s_r120 = (
        f"Information exceeds ten across the middle, and it is at or below "
        f"\\val{{{MR}.P4_grm.test_information.0}} at both ends of the grid, "
        f"$\\theta = \\val{{{MR}.P4_grm.theta_grid.0}}$ and $\\theta = \\val{{{MR}.P4_grm.theta_grid.24}}$."
    )
    s_plural = f"Tail values are at or below \\val{{{MR}.P4_grm.test_information.0}}."
    s_past = f"Tail information was at or below \\val{{{MR}.P4_grm.test_information.0}}."
    s_with = f"The curve flattens, with information at or below \\val{{{MR}.P4_grm.test_information.0}}."
    s_part = f"The curve flattens, staying at or below \\val{{{MR}.P4_grm.test_information.0}}."
    s_two_keys_no_comma = (
        f"Information is \\val{{{MR}.P4_grm.test_information.4}} at $\\theta = \\val{{{MR}.P4_grm.theta_grid.4}}$ "
        f"and is at or below \\val{{{MR}.P4_grm.test_information.0}} at $\\theta = \\val{{{MR}.P4_grm.theta_grid.0}}$."
    )
    # Copula-less non-"with information" -> check flags, repair leaves alone (M1)
    s_copulaless = f"Precision drops to an extreme-tail bound at or below \\val{{{MR}.P4_grm.test_information.0}}."
    # Negated -> neither flagged nor repaired (M1)
    s_neg = (
        f"Tail information is not at or below \\val{{{MR}.P4_grm.test_information.0}}. "
        f"Tail values did not fall at or below \\val{{{MR}.P4_grm.test_information.0}}."
    )

    with _activate(tmp_path):
        assert len(_conflicts(s_r120, res, dr)) == 1
        m_r120, rec = prose_checks.repair_reader_prose_artifacts(s_r120, results=res, output_dir=str(out_dir))
        assert f"and it rounds to \\val{{{MR}.P4_grm.test_information.0}} at both ends" in m_r120
        assert rec["by_kind"].get("grm_ti_rounding_direction", 0) == 1
        assert _conflicts(m_r120, res, dr) == []

        mp, _ = prose_checks.repair_reader_prose_artifacts(s_plural, results=res, output_dir=str(out_dir))
        assert mp == f"Tail values round to \\val{{{MR}.P4_grm.test_information.0}}."

        mpa, _ = prose_checks.repair_reader_prose_artifacts(s_past, results=res, output_dir=str(out_dir))
        assert mpa == f"Tail information rounded to \\val{{{MR}.P4_grm.test_information.0}}."

        mw, _ = prose_checks.repair_reader_prose_artifacts(s_with, results=res, output_dir=str(out_dir))
        assert mw == f"The curve flattens, with information rounding to \\val{{{MR}.P4_grm.test_information.0}}."

        mpt, _ = prose_checks.repair_reader_prose_artifacts(s_part, results=res, output_dir=str(out_dir))
        assert mpt == f"The curve flattens, rounding to \\val{{{MR}.P4_grm.test_information.0}}."
        mpt_cap, _ = prose_checks.repair_reader_prose_artifacts(
            f"Staying at or below \\val{{{MR}.P4_grm.test_information.0}}, tail precision drops.",
            results=res,
            output_dir=str(out_dir),
        )
        assert mpt_cap == f"Rounding to \\val{{{MR}.P4_grm.test_information.0}}, tail precision drops."

        # Must 1: multi-key sub-clause "and" where theta_grid belongs to second ti macro, plus "whether" guard
        s_rev_two = (
            f"Information is at or below \\val{{{MR}.P4_grm.test_information.0}} and at "
            f"$\\theta = \\val{{{MR}.P4_grm.theta_grid.4}}$ reaches \\val{{{MR}.P4_grm.test_information.4}}."
        )
        m_rev_two, _ = prose_checks.repair_reader_prose_artifacts(s_rev_two, results=res, output_dir=str(out_dir))
        assert f"Information rounds to \\val{{{MR}.P4_grm.test_information.0}} and at" in m_rev_two

        s_whether = f"We check whether tail information is at or below \\val{{{MR}.P4_grm.test_information.0}}."
        assert _conflicts(s_whether, res, dr) == []
        assert prose_checks.repair_reader_prose_artifacts(s_whether, results=res, output_dir=str(out_dir))[0] == s_whether

        m_two_keys, _ = prose_checks.repair_reader_prose_artifacts(s_two_keys_no_comma, results=res, output_dir=str(out_dir))
        assert f"and rounds to \\val{{{MR}.P4_grm.test_information.0}} at $\\theta = \\val{{{MR}.P4_grm.theta_grid.0}}$." in m_two_keys

        assert len(_conflicts(s_copulaless, res, dr)) == 1
        mc_unchanged, _ = prose_checks.repair_reader_prose_artifacts(s_copulaless, results=res, output_dir=str(out_dir))
        assert mc_unchanged == s_copulaless

        assert _conflicts(s_neg, res, dr) == []
        mn_unchanged, _ = prose_checks.repair_reader_prose_artifacts(s_neg, results=res, output_dir=str(out_dir))
        assert mn_unchanged == s_neg

        # True <= 0.13 control (including s_rev_two) and non-rounding mismatch (0.18 -> flagged, not rewritten)
        res_true = _results(ti_override={0: 0.126, 24: 0.128})
        assert _conflicts(s_r120, res_true, dr) == []
        assert _conflicts(s_rev_two, res_true, dr) == []

        res_far = _results(ti_override={24: 0.182})
        assert len(_conflicts(s_r120, res_far, dr)) == 1
        mf_unchanged, _ = prose_checks.repair_reader_prose_artifacts(s_r120, results=res_far, output_dir=str(out_dir))
        assert mf_unchanged == s_r120


# ---------------------------------------------------------------------------
# B67-7 (S1): Writer \textsuperscript subset, Finalize \val{2}, & McFadden scar
# ---------------------------------------------------------------------------


def test_b67_7_writer_subset_finalize_val2_and_prose_scar(tmp_path: Path) -> None:
    sample_sub = "Effect size reached McFadden $\\Delta$R\\textsuperscript{2} on item\\textsubscript{i}.\n"
    # Inactive: rejected by writer subset, and \val{2} dropped
    assert len(manuscript_linter.lint_writer_subset(sample_sub)) == 2
    num_dir = tmp_path / "num"
    num_dir.mkdir()
    (num_dir / "numbers.tex").write_text(
        "\\expandafter\\def\\csname num@results.ok\\endcsname{.02}\n",
        encoding="utf-8",
    )
    hw_rep, hw_rec = finalize._repair_unknown_val_keys(
        "A McFadden $\\Delta$R\\val{2} of \\val{results.ok}.", str(num_dir), lambda _m: None
    )
    assert hw_rep == "A McFadden $\\Delta$R of \\val{results.ok}."
    assert hw_rec["dropped"] == 1

    with _activate(tmp_path):
        assert manuscript_linter.lint_writer_subset(sample_sub) == []

        r_text, r_rec = finalize._repair_unknown_val_keys(
            "Cost is \\$5; McFadden $\\Delta$R\\val{2}, $\\Delta R$\\val{2}, and $\\Delta R\\val{2}$ exceed \\val{results.ok}.",
            str(num_dir),
            lambda _m: None,
        )
        assert r_text == (
            "Cost is \\$5; McFadden $\\Delta$R\\textsuperscript{2}, "
            "$\\Delta R$\\textsuperscript{2}, and $\\Delta R^{2}$ exceed \\val{results.ok}."
        )
        assert r_rec["keys"] == ["2", "2", "2"]
        assert r_rec.get("superscript_restored") == 3
        assert r_rec["dropped"] == 0

        out_dir = tmp_path / "out7"
        _write_run_files(out_dir)
        scar = f"No item exceeded a McFadden $\\Delta$R of at least \\val{{{MR}.P5_dif.gender_code.effect_size_thresholds.negligible_max}}."
        mended, rec = prose_checks.repair_reader_prose_artifacts(scar, results=_results(), output_dir=str(out_dir))
        assert "McFadden $\\Delta R^2$ of at least" in mended
        assert rec["by_kind"].get("mcfadden_delta_r2_scar", 0) == 1

        # Negative controls (S1): valid forms stay untouched
        already_ok = "Values of McFadden $\\Delta$R\\textsuperscript{2} and McFadden $\\Delta$R2 stay small."
        ok_out, _ = prose_checks.repair_reader_prose_artifacts(already_ok, results=_results(), output_dir=str(out_dir))
        assert ok_out == already_ok


# ---------------------------------------------------------------------------
# B67-8 (M2, S3) & Commit 3 (C3): omega-total binding, battery vocab, & guidance
# ---------------------------------------------------------------------------


def test_b67_8a_omega_total_binding_guard_gated(tmp_path: Path) -> None:
    res = _results()
    dr = {"dataset": "gen_mathanx_demo", "analytic_n": 4552}
    inv = numbers.inventory(res, dr)
    om_key = f"{MR}.P2_omega.omega_total"
    variants = (
        f"Reliability is high (omega-total = \\val{{{om_key}}}). "
        f"Also $\\omega$-total = \\val{{{om_key}}}, \\emph{{omega}}-total = \\val{{{om_key}}}, "
        f"omega--total = \\val{{{om_key}}}, and omega total = \\val{{{om_key}}}."
    )
    # Inactive: fires NUM_BINDING_GROUP_LABEL (preserving 38 HW folder hashes)
    assert any(
        f["code"] == "NUM_BINDING_GROUP_LABEL"
        for f in numbers.binding_findings(variants, inv, data_report=dr)
    )

    with _activate(tmp_path):
        assert numbers.binding_findings(variants, inv, data_report=dr) == []
        # True standalone group label still fires
        bad_group = f"Sample counts were Total = \\val{{{om_key}}}."
        bf = numbers.binding_findings(bad_group, inv, data_report=dr)
        assert len(bf) == 1 and bf[0]["code"] == "NUM_BINDING_GROUP_LABEL"


def test_b67_8b_battery_vocabulary_and_instrument_negative_controls(tmp_path: Path) -> None:
    with _activate(tmp_path):
        s_r120 = "This work aligns with the battery this study applies to student responses."
        rep, _ = prose_checks.repair_pipeline_vocabulary(s_r120)
        assert rep == "This work aligns with the set of analyses this study applies to student responses."
        assert prose_checks.pipeline_vocabulary_findings(rep, [rep]) == []

        # M2 negative controls: instrument-sense battery & "full battery of ..."
        s_inst1 = "Endorsement is moderate across the battery, with item means near the midpoint."
        assert prose_checks.repair_pipeline_vocabulary(s_inst1)[0] == s_inst1
        s_inst2 = "All six items in the battery measure one affective construct."
        assert prose_checks.repair_pipeline_vocabulary(s_inst2)[0] == s_inst2
        s_full_of = "Constructs are evaluated with the full battery of reliability and structural evidence."
        rep_full, _ = prose_checks.repair_pipeline_vocabulary(s_full_of)
        assert "set of analyses of reliability" not in rep_full
        assert rep_full == "Constructs are evaluated with the full set of reliability and structural evidence."


def test_b67_commit3_writer_psychometrics_guidance(tmp_path: Path) -> None:
    raw = yaml.safe_load(
        (ROOT / "agent_prompts" / "writer_psychometrics.yaml").read_text(encoding="utf-8")
    )["system_prompt"]
    with _activate(tmp_path):
        sub = dataset_texts.substitute("prompt:writer_psychometrics.yaml", raw, "gen_mathanx_demo")
    assert "write 'rounds to'" in sub
    assert "write 'at or below' when\n   the cited information value rounds" not in sub
    assert "fit.tli" in sub
    assert "across-item" in sub
    assert "cross-national" in sub
    assert not re.search(r"4-point", sub, re.IGNORECASE)
    assert dataset_texts.substitute("prompt:writer_psychometrics.yaml", raw, "hsls09_public") == raw
