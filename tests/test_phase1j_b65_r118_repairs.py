"""Batch 65: Round 118 root-cause repairs (fork-free, synthetic gen_* fixtures only)."""
from __future__ import annotations

import copy
import json
import re
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import yaml

from src import (
    analysis_engine,
    analysis_output_contract,
    dataset_texts,
    fact_position,
    fact_sheet,
    finalize,
    manuscript_checks,
    numbers,
    prose_checks,
    raw_codes,
    registry_resolver,
    released_facts,
    tables,
)
from src.orchestrator import Orchestrator


def _synthetic_registry() -> dict:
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
        "item_banks": {
            "anx_bank": {
                "scale_name": "Mathematics Anxiety",
                "items": [
                    "item_diff",
                    "item_tense",
                    "item_nerv",
                    "item_help",
                    "item_marks",
                    "item_fail",
                ],
                "item_labels": {
                    "item_diff": "I often worry that it will be difficult for me in mathematics classes",
                    "item_tense": "I get very tense when I have to do mathematics homework",
                    "item_nerv": "I get very nervous doing mathematics problems",
                    "item_help": "I feel helpless when doing a mathematics problem",
                    "item_marks": "I worry that I will get poor marks in mathematics",
                    "item_fail": "I feel anxious about failing in mathematics",
                },
            }
        },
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
                    },
                    {
                        "name": "item_diff",
                        "label": "I often worry that it will be difficult for me in mathematics classes",
                        "type": "ordinal",
                        "wave": "wave_one",
                    },
                    {
                        "name": "item_tense",
                        "label": "I get very tense when I have to do mathematics homework",
                        "type": "ordinal",
                        "wave": "wave_one",
                    },
                    {
                        "name": "item_nerv",
                        "label": "I get very nervous doing mathematics problems",
                        "type": "ordinal",
                        "wave": "wave_one",
                    },
                    {
                        "name": "item_help",
                        "label": "I feel helpless when doing a mathematics problem",
                        "type": "ordinal",
                        "wave": "wave_one",
                    },
                    {
                        "name": "item_marks",
                        "label": "I worry that I will get poor marks in mathematics",
                        "type": "ordinal",
                        "wave": "wave_one",
                    },
                    {
                        "name": "item_fail",
                        "label": "I feel anxious about failing in mathematics",
                        "type": "ordinal",
                        "wave": "wave_one",
                    },
                ]
            },
        },
    }


def _activate_reg(tmp_path: Path):
    reg = _synthetic_registry()
    folder = tmp_path / "run_reg_dir"
    folder.mkdir(parents=True, exist_ok=True)
    reg_bytes = yaml.safe_dump(reg, sort_keys=False).encode("utf-8")
    reg_path = folder / "registry.yaml"
    reg_path.write_bytes(reg_bytes)
    rec = {
        "path": "registry.yaml",
        "sha256": registry_resolver.sha256_of(reg_bytes),
        "source": str(reg_path),
    }
    return registry_resolver.activated(folder, rec), reg


def test_file_has_zero_hsls_shaped_identifiers() -> None:
    src = Path(__file__).read_text(encoding="utf-8")
    hits = re.findall(r"\b[A-Za-z][1-5][A-Za-z][A-Za-z0-9_]*\b", src)
    assert hits == []
    assert ("/" + "Users/") not in src


def test_b65_1_wrapped_item_interleave_title_case_connectors_and_two_splits(
    tmp_path: Path,
) -> None:
    ctx_mgr, _reg = _activate_reg(tmp_path)
    with ctx_mgr:
        pages = [
            (
                "Table 4 Standardized Loadings\n"
                "I often worry that it will be difficult Mathematics .848 0.005 "
                "for me in mathematics classes Anxiety\n"
                "I get very tense when I have to do Mathematics .869 0.005 "
                "mathematics homework Anxiety\n"
                "I get very tense when I have to do Students Confident in .812 0.011 "
                "mathematics homework\n"
                "I get very tense when I have to do Self-Efficacy of .812 0.011 "
                "mathematics homework\n"
                "I get very tense Students .869 0.005\n"
                "when I have to do Confident in\n"
                "mathematics homework Mathematics\n"
                "I often worry that Mathematics .848 it will be difficult "
                "Anxiety 0.005 for me in mathematics classes\n"
            ),
            "I have to apologize for omitting the table earlier.\n",
        ]
        findings = manuscript_checks.check_assistant_text("\\section{Results}\nClean prose.\n", pages)
        assert len(findings) == 1
        assert findings[0].where == "paper.pdf p.2"

        res = {
            "measurement_results": {
                "P3_cfa": {
                    "loadings": [
                        {"item": "item_tense", "factor": "ANXFACTOR", "est_std": 0.869, "se": 0.005}
                    ]
                }
            }
        }
        built = tables._build_loadings(
            res,
            {"dataset": "gen_mathanx_demo"},
            {"item_tense": "I get very tense when I have to do mathematics homework"},
            "psychometric",
        )
        assert built is not None
        assert built["rows"][0][1] == "Mathematics Anxiety"


def test_b65_2_finalize_style_pass_negation_rollback_and_long_sentence_safety(
    tmp_path: Path,
) -> None:
    pre_sent_neg = (
        "This analysed sample, not the analytic sample of \\val{data_report.analytic_n}, "
        "is the denominator the DIF results describe."
    )
    post_sent_inv = (
        "Because missing rows are not imputed, the DIF results describe this analysed "
        "sample, the denominator of \\val{data_report.analytic_n}."
    )
    long_filler = " ".join(["carefully measured item responses"] * 22)
    pre_long_neg = (
        "In this analysis featuring "
        + long_filler
        + ", this subgroup rather than the full analytic sample of \\val{data_report.analytic_n} "
        "defines the evaluated cohort."
    )
    post_long_inv = (
        "In this analysis featuring "
        + long_filler
        + ", the full analytic sample of \\val{data_report.analytic_n} defines the evaluated cohort."
    )
    safe_multi_before = (
        "No other row was removed; the retained cohort holds \\val{data_report.analytic_n} students."
    )
    safe_multi_after = "The retained cohort holds \\val{data_report.analytic_n} students."

    pre_tex = (
        "\\section{Method}\n\n"
        + pre_sent_neg
        + "\n\n"
        + pre_long_neg
        + "\n\n"
        + safe_multi_before
        + "\n"
    )
    post_tex = (
        "\\section{Method}\n\n"
        + post_sent_inv
        + "\n\n"
        + post_long_inv
        + "\n\n"
        + safe_multi_after
        + "\n"
    )
    (tmp_path / "paper.tex").write_text(pre_tex, encoding="utf-8")

    from src.style_pass import split_tex_document

    pre_doc_idx = [
        el.original_index
        for el in split_tex_document(pre_tex).elements
        if el.kind == "paragraph"
    ]
    assert len(pre_doc_idx) == 3
    eid_short, eid_long, eid_safe = pre_doc_idx

    fake_record = {
        "schema_version": "1.0",
        "ran": True,
        "n_rewrites_accepted": 1,
        "n_rewrites_rejected_by_negation": 0,
        "paragraphs": [
            {
                "element_index": eid_safe,
                "accepted": True,
                "rejection_reasons": [],
                "before": safe_multi_before,
                "after": safe_multi_after,
            }
        ],
        "targeted_repair": {
            "ran": True,
            "n_rejected_by_negation": 0,
            "patterns": {
                "t_contrast_family": {"accepted": 2, "sentences": 2, "rejections": []}
            },
            "sentences": [
                {
                    "element_index": eid_short,
                    "sentence_index": 0,
                    "mode": "sentence",
                    "patterns": ["t_contrast_family"],
                    "before": pre_sent_neg[:400],
                    "after": post_sent_inv[:400],
                    "accepted": True,
                    "rejection_reasons": [],
                },
                {
                    "element_index": eid_long,
                    "sentence_index": 0,
                    "mode": "sentence",
                    "patterns": ["t_contrast_family"],
                    "before": pre_long_neg[:400],
                    "after": post_long_inv[:400],
                    "accepted": True,
                    "rejection_reasons": [],
                },
            ],
        },
    }

    def _fake_style_pass(ctx, config, log):
        (tmp_path / "paper.tex").write_text(post_tex, encoding="utf-8")
        (tmp_path / "style_pass.json").write_text(json.dumps(fake_record), encoding="utf-8")
        return copy.deepcopy(fake_record)

    ctx = SimpleNamespace(output_dir=str(tmp_path))
    cfg = {"verification": {"style_pass": {"enabled": True}}}
    with patch("src.style_pass.run_style_pass", side_effect=_fake_style_pass):
        out_rec = finalize._run_style_pass(ctx, cfg, str(tmp_path), lambda _m: None)

    restored_tex = (tmp_path / "paper.tex").read_text(encoding="utf-8")
    assert pre_sent_neg in restored_tex
    assert pre_long_neg in restored_tex
    assert safe_multi_after in restored_tex
    assert post_sent_inv not in restored_tex
    assert post_long_inv not in restored_tex
    assert out_rec["n_rewrites_accepted"] == 1
    tr_sents = out_rec["targeted_repair"]["sentences"]
    assert tr_sents[0]["accepted"] is False
    assert tr_sents[1]["accepted"] is False
    assert out_rec["targeted_repair"]["patterns"]["t_contrast_family"]["accepted"] == 0

    # DR-M1: multi-line pre_style_tex paragraph (si = 1) + >400-char sentence when global_edit drops a duplicate heading
    ml_pre = (
        "\\section{Limitations}\n\n"
        "Each item is measured on four ordinal categories.\n"
        "This analysed sample, not the analytic sample of \\val{data_report.analytic_n},\n"
        "is the denominator the DIF results describe.\n\n"
        "\\section{Limitations}\n\n"
        + pre_long_neg
        + "\n"
    )
    ml_post = (
        "\\section{Limitations}\n\n"
        "Each item is measured on four ordinal categories. "
        + post_sent_inv
        + "\n\n"
        + post_long_inv
        + "\n"
    )
    ml_dir = tmp_path / "ml_case"
    ml_dir.mkdir()
    (ml_dir / "paper.tex").write_text(ml_pre, encoding="utf-8")
    ml_eids = [
        el.original_index
        for el in split_tex_document(ml_pre).elements
        if el.kind == "paragraph"
    ]
    assert len(ml_eids) == 2
    ml_record = {
        "schema_version": "1.0",
        "ran": True,
        "n_rewrites_accepted": 0,
        "n_rewrites_rejected_by_negation": 0,
        "paragraphs": [],
        "global_edit": {"n_sections_merged": 1, "applied": True},
        "targeted_repair": {
            "ran": True,
            "n_rejected_by_negation": 0,
            "patterns": {
                "t_contrast_family": {"accepted": 2, "sentences": 2, "rejections": []}
            },
            "sentences": [
                {
                    "element_index": ml_eids[0],
                    "sentence_index": 1,
                    "mode": "sentence",
                    "patterns": ["t_contrast_family"],
                    "before": pre_sent_neg[:400],
                    "after": post_sent_inv[:400],
                    "accepted": True,
                    "rejection_reasons": [],
                },
                {
                    "element_index": ml_eids[1],
                    "sentence_index": 0,
                    "mode": "sentence",
                    "patterns": ["t_contrast_family"],
                    "before": pre_long_neg[:400],
                    "after": post_long_inv[:400],
                    "accepted": True,
                    "rejection_reasons": [],
                },
            ],
        },
    }

    def _fake_ml_style(ctx, config, log):
        (ml_dir / "paper.tex").write_text(ml_post, encoding="utf-8")
        (ml_dir / "style_pass.json").write_text(json.dumps(ml_record), encoding="utf-8")
        return copy.deepcopy(ml_record)

    with patch("src.style_pass.run_style_pass", side_effect=_fake_ml_style):
        ml_out = finalize._run_style_pass(
            SimpleNamespace(output_dir=str(ml_dir)), cfg, str(ml_dir), lambda _m: None
        )
    ml_restored = (ml_dir / "paper.tex").read_text(encoding="utf-8")
    assert pre_sent_neg in ml_restored
    assert pre_long_neg in ml_restored
    assert post_sent_inv not in ml_restored
    assert post_long_inv not in ml_restored
    assert len(ml_out["finalize_negation_rollbacks"]) == 2


def test_b65_3_item_labels_category_extremes_and_superlative_share_repair(
    tmp_path: Path,
) -> None:
    raw_res = {
        "measurement_results": {
            "P1_ctt": {
                "items": [
                    {"item": "item_diff", "label": None, "response_distribution": {"1": 20.72, "2": 36.30, "3": 30.70, "4": 12.28}},
                    {"item": "item_tense", "label": None, "response_distribution": {"1": 18.10, "2": 32.00, "3": 34.90, "4": 15.00}},
                    {"item": "item_nerv", "label": None, "response_distribution": {"1": 19.50, "2": 35.00, "3": 31.50, "4": 14.00}},
                    {"item": "item_help", "label": None, "response_distribution": {"2": 28.00, "3": 45.33, "4": 26.67}},
                    {"item": "item_marks", "label": None, "response_distribution": {"1": 23.52, "2": 37.10, "3": 27.38, "4": 12.00}},
                    {"item": "item_fail", "label": None, "response_distribution": {"1": 24.87, "2": 38.00, "3": 25.13, "4": 12.00}},
                ]
            },
            "P3_cfa": {"loadings": [{"item": "item_fail", "est_std": 0.85, "se": 0.01}]},
            "P4_grm": {"params": [{"item": "item_fail", "a": 2.4, "b": [-1.0, 0.0, 1.0]}]},
            "P5_dif": {"gender_code": {"n": 495, "items": [{"item": "item_fail", "delta_pseudo_r2": 0.002, "p_overall": 0.04}]}},
        }
    }
    # Hand-written / inactive registry keeps {} and does not attach category_extremes
    assert analysis_output_contract.ensure_measurement_rules({}) == {}
    hw_copy = copy.deepcopy(raw_res)
    analysis_output_contract.ensure_measurement_rules(hw_copy)
    assert "category_extremes" not in hw_copy["measurement_results"]["P1_ctt"]

    ctx_mgr, _reg = _activate_reg(tmp_path)
    with ctx_mgr:
        gen_res = copy.deepcopy(raw_res)
        analysis_output_contract.ensure_measurement_rules(gen_res)
        ctt = gen_res["measurement_results"]["P1_ctt"]
        assert ctt["items"][5]["item_label"] == "I feel anxious about failing in mathematics"
        assert len(ctt["items"][0]["label"]) <= 60
        ext1 = ctt["category_extremes"]["1"]
        assert ext1["max_item"] == "item_fail"
        assert ext1["max_pct"] == pytest.approx(24.87)
        assert ext1["second_item"] == "item_marks"
        assert ext1["second_pct"] == pytest.approx(23.52)
        assert ext1["min_item"] == "item_help"
        assert ext1["min_pct"] == pytest.approx(0.0)
        assert not any("index" in k for k in ext1)

        inv = numbers.inventory(gen_res, {"analytic_n": 500})
        assert not any("category_extremes" in e.key and "index" in e.key for e in inv)
        pnotes = fact_position.position_notes(inv, gen_res, {"analytic_n": 500})
        note_fail = pnotes.get("results.measurement_results.P1_ctt.items.5.modal_category", "")
        assert "anxious about failing" in note_fail

        numbers_tex = numbers.render_macros(inv)
        (tmp_path / "numbers.tex").write_text(numbers_tex, encoding="utf-8")
        (tmp_path / "results.json").write_text(json.dumps(gen_res), encoding="utf-8")

        bad_sent = (
            "The two items about worry over difficulty and about helplessness during a problem "
            "(``I often worry that it will be difficult for me in mathematics classes'' and "
            "``I worry that I will get poor marks in mathematics'') draw the largest share of "
            "``Strongly agree'' responses, at "
            "\\val{results.measurement_results.P1_ctt.items.0.response_distribution.1} and "
            "\\val{results.measurement_results.P1_ctt.items.4.response_distribution.1}."
        )
        pre_conflicts = released_facts.claim_number_conflict_findings(bad_sent, numbers_tex, [], gen_res)
        assert len(pre_conflicts) >= 1

        repaired, rec = prose_checks.repair_reader_prose_artifacts(
            bad_sent, output_dir=str(tmp_path), results=gen_res
        )
        assert "helplessness" not in repaired
        assert "worry over difficulty" not in repaired
        assert "``I feel anxious about failing in mathematics''" in repaired
        assert "``I worry that I will get poor marks in mathematics''" in repaired
        assert "\\val{results.measurement_results.P1_ctt.items.5.response_distribution.1}" in repaired
        assert "\\val{results.measurement_results.P1_ctt.items.4.response_distribution.1}" in repaired
        assert rec["total_rewrites"] >= 1
        post_conflicts = released_facts.claim_number_conflict_findings(repaired, numbers_tex, [], gen_res)
        assert post_conflicts == []

        # Category-subject range ("absorbs the largest share ... from min to max") is untouched
        cat_range_sent = (
            "The second category, ``Agree,'' absorbs the largest share of responses on every item, "
            "from \\val{results.measurement_results.P1_ctt.items.3.response_distribution.2} on the "
            "helplessness item to \\val{results.measurement_results.P1_ctt.items.5.response_distribution.2} "
            "on the failure item."
        )
        assert released_facts.claim_number_conflict_findings(cat_range_sent, numbers_tex, [], gen_res) == []
        rep_cat_range, rec_cat_range = prose_checks.repair_reader_prose_artifacts(
            cat_range_sent, output_dir=str(tmp_path), results=gen_res
        )
        assert rep_cat_range == cat_range_sent
        assert rec_cat_range["total_rewrites"] == 0

        # DR-M2: apostrophe-bearing item stems ("don't", "I'll") repaired cleanly and idempotently
        apos_res = {
            "measurement_results": {
                "P1_ctt": {
                    "items": [
                        {"item": "it_a", "item_label": "I don't worry about easy quizzes", "response_distribution": {"1": 15.0, "2": 85.0}},
                        {"item": "it_b", "item_label": "I worry that I'll get poor marks", "response_distribution": {"1": 23.5, "2": 76.5}},
                        {"item": "it_c", "item_label": "I can't calm down before exams", "response_distribution": {"1": 29.0, "2": 71.0}},
                    ]
                }
            }
        }
        apos_inv = numbers.inventory(apos_res, {"analytic_n": 300})
        apos_ntex = numbers.render_macros(apos_inv)
        apos_dir = tmp_path / "apos_case"
        apos_dir.mkdir()
        (apos_dir / "numbers.tex").write_text(apos_ntex, encoding="utf-8")
        apos_bad = (
            "The two items (``I don't worry about easy quizzes'' and ``I worry that I'll get poor marks'') "
            "draw the largest share of ``Strongly agree'' responses, at "
            "\\val{results.measurement_results.P1_ctt.items.0.response_distribution.1} and "
            "\\val{results.measurement_results.P1_ctt.items.1.response_distribution.1}."
        )
        assert len(released_facts.claim_number_conflict_findings(apos_bad, apos_ntex, [], apos_res)) == 1
        apos_rep, apos_rec = prose_checks.repair_reader_prose_artifacts(
            apos_bad, output_dir=str(apos_dir), results=apos_res
        )
        assert "``I can't calm down before exams''" in apos_rep
        assert "``I worry that I'll get poor marks''" in apos_rep
        assert "easy quizzes" not in apos_rep
        assert apos_rec["total_rewrites"] == 1
        assert released_facts.claim_number_conflict_findings(apos_rep, apos_ntex, [], apos_res) == []
        apos_rep2, apos_rec2 = prose_checks.repair_reader_prose_artifacts(
            apos_rep, output_dir=str(apos_dir), results=apos_res
        )
        assert apos_rep2 == apos_rep
        assert apos_rec2["total_rewrites"] == 0

        # DR2-M1: right \val indices paired with wrong/swapped quoted stems, comma-delimited 'indicators' NP, and em-dash NP guard
        right_idx_wrong_quote = (
            "The two indicators, ``I don't worry about easy quizzes'' and ``I worry that I'll get poor marks'', "
            "draw the largest share of ``Strongly agree'' responses, at "
            "\\val{results.measurement_results.P1_ctt.items.2.response_distribution.1} and "
            "\\val{results.measurement_results.P1_ctt.items.1.response_distribution.1}."
        )
        assert len(released_facts.claim_number_conflict_findings(right_idx_wrong_quote, apos_ntex, [], apos_res)) == 1
        riwq_rep, riwq_rec = prose_checks.repair_reader_prose_artifacts(
            right_idx_wrong_quote, output_dir=str(apos_dir), results=apos_res
        )
        assert "two indicators ``I can't calm down before exams'' and ``I worry that I'll get poor marks'' draw" in riwq_rep
        assert riwq_rec["total_rewrites"] == 1
        assert released_facts.claim_number_conflict_findings(riwq_rep, apos_ntex, [], apos_res) == []

        swapped_quotes = (
            "The two statements ``I worry that I'll get poor marks'' and ``I can't calm down before exams'' "
            "draw the largest share of ``Strongly agree'' responses, at "
            "\\val{results.measurement_results.P1_ctt.items.2.response_distribution.1} and "
            "\\val{results.measurement_results.P1_ctt.items.1.response_distribution.1}."
        )
        assert len(released_facts.claim_number_conflict_findings(swapped_quotes, apos_ntex, [], apos_res)) == 1
        swap_rep, swap_rec = prose_checks.repair_reader_prose_artifacts(
            swapped_quotes, output_dir=str(apos_dir), results=apos_res
        )
        assert "two statements ``I can't calm down before exams'' and ``I worry that I'll get poor marks'' draw" in swap_rep
        assert swap_rec["total_rewrites"] == 1
        assert released_facts.claim_number_conflict_findings(swap_rep, apos_ntex, [], apos_res) == []

        emdash_unrewritable = (
            "The two items --- ``I don't worry about easy quizzes'' alongside ``I worry that I'll get poor marks'' --- "
            "draw the largest share of ``Strongly agree'' responses, at "
            "\\val{results.measurement_results.P1_ctt.items.0.response_distribution.1} and "
            "\\val{results.measurement_results.P1_ctt.items.1.response_distribution.1}."
        )
        em_rep, em_rec = prose_checks.repair_reader_prose_artifacts(
            emdash_unrewritable, output_dir=str(apos_dir), results=apos_res
        )
        assert em_rep == emdash_unrewritable
        assert em_rec["total_rewrites"] == 0
        assert len(released_facts.claim_number_conflict_findings(em_rep, apos_ntex, [], apos_res)) == 1


def test_b65_4_presupposed_unidimensionality_repaired_and_negated_spared(
    tmp_path: Path,
) -> None:
    res = {
        "measurement_results": {
            "P3_cfa": {
                "fit": {"cfi": 0.990, "tli": 0.983, "rmsea": 0.146, "srmr": 0.017},
                "fit_rule": {
                    "cfi_pass": True,
                    "tli_pass": True,
                    "rmsea_pass": False,
                    "srmr_pass": True,
                    "overall_pass": False,
                },
            }
        }
    }
    bad_disc = (
        "The finding that the scale is unidimensional in this sample, against the two-facet "
        "structure reported elsewhere, is a caution against assuming facet transfer."
    )
    safe_disc = (
        "We ask whether the scale is unidimensional. "
        "Prior literature shows anxiety is not always unidimensional. "
        "It does not establish that the scale is unidimensional. "
        "Its unidimensional structure fits imperfectly in absolute terms. "
        "Prior literature demonstrates that the scale is unidimensional."
    )
    assert len(released_facts.claim_number_conflict_findings(bad_disc, "", [], res)) == 1
    assert released_facts.claim_number_conflict_findings(safe_disc, "", [], res) == []

    rep_bad, rec_bad = prose_checks.repair_reader_prose_artifacts(
        bad_disc, output_dir=str(tmp_path), results=res
    )
    assert "unidimensional in this sample" not in rep_bad
    assert "RMSEA" in rep_bad
    assert rec_bad["total_rewrites"] == 1
    assert released_facts.claim_number_conflict_findings(rep_bad, "", [], res) == []

    rep_safe, rec_safe = prose_checks.repair_reader_prose_artifacts(
        safe_disc, output_dir=str(tmp_path), results=res
    )
    assert rep_safe == safe_disc
    assert rec_safe["total_rewrites"] == 0


def test_b65_5_numeric_ml_label_invariance_4dp_delta_and_self_exceedance(
    tmp_path: Path,
) -> None:
    res_inv = {
        "measurement_results": {
            "P3_cfa_numeric_sensitivity": {"estimator": "MLR", "fit": {"cfi": 0.90}},
            "P6_invariance": {
                "gender_code": {
                    "estimator": "WLSMV",
                    "highest_level_held": "scalar",
                    "steps": [
                        {"step": "configural", "fit": {"chisq": 100.0, "df": 18, "cfi": 0.990, "rmsea": 0.050}, "holds": True},
                        {"step": "metric", "fit": {"chisq": 105.0, "df": 23, "cfi": 0.98984, "rmsea": 0.048}, "delta_cfi": -0.000157, "delta_rmsea": -0.002, "holds": True},
                        {"step": "scalar", "fit": {"chisq": 112.0, "df": 28, "cfi": 0.987, "rmsea": 0.049}, "delta_cfi": -0.003, "delta_rmsea": 0.001, "holds": True},
                    ],
                },
                "cohort_code": {
                    "estimator": "WLSMV",
                    "highest_level_held": "scalar",
                    "steps": [
                        {"step": "configural", "fit": {"chisq": 95.0, "df": 18, "cfi": 0.991, "rmsea": 0.047}, "holds": True},
                        {"step": "metric", "fit": {"chisq": 99.0, "df": 23, "cfi": 0.988, "rmsea": 0.046}, "delta_cfi": -0.003, "delta_rmsea": -0.001, "holds": True},
                        {"step": "scalar", "fit": {"chisq": 102.0, "df": 28, "cfi": 0.988, "rmsea": 0.046}, "delta_cfi": -0.00003, "delta_rmsea": 0.0, "holds": True},
                    ],
                },
                "region_code": {
                    "estimator": "WLSMV",
                    "highest_level_held": "scalar",
                    "steps": [
                        {"step": "configural", "fit": {"chisq": 90.0, "df": 18, "cfi": 0.992, "rmsea": 0.045}, "holds": True},
                        {"step": "metric", "fit": {"chisq": 94.0, "df": 23, "cfi": 0.990, "rmsea": 0.044}, "delta_cfi": -0.002, "delta_rmsea": -0.001, "holds": True},
                        {"step": "scalar", "fit": {"chisq": 98.0, "df": 28, "cfi": 0.989, "rmsea": 0.044}, "delta_cfi": -0.001, "delta_rmsea": 0.0, "holds": True},
                    ],
                },
            },
            "P6_invariance_numeric_sensitivity": {
                "gender_code": {
                    "estimator": "ML",
                    "label": "MLR numeric-scored sensitivity (not primary)",
                    "steps": [{"step": "scalar", "delta_cfi": -0.001, "delta_rmsea": 0.002}],
                }
            },
        }
    }
    # Inactive registry preserves 3-dp .000 and MLR label
    hw_inv = tables._build_invariance(
        res_inv, {"dataset": "hsls09_public"}, {"gender_code": "Gender", "cohort_code": "Cohort"}, "psychometric"
    )
    assert hw_inv is not None
    gender_metric_hw = [r for r in hw_inv["rows"] if r[0] == "Gender" and r[1] == "metric"][0]
    assert gender_metric_hw[6] == ".000"

    ctx_mgr, _reg = _activate_reg(tmp_path)
    with ctx_mgr:
        lbl = tables._fit_model_label(
            "P6_invariance_numeric_sensitivity",
            {"estimator": "ML", "label": "MLR numeric-scored sensitivity (not primary)"},
        )
        assert lbl == "ML numeric-scored sensitivity (not primary)"

        gen_inv = tables._build_invariance(
            res_inv,
            {"dataset": "gen_mathanx_demo"},
            {"gender_code": "Gender", "cohort_code": "Cohort", "region_code": "Region"},
            "psychometric",
        )
        assert gen_inv is not None
        gender_metric_gen = [r for r in gen_inv["rows"] if r[0] == "Gender" and r[1] == "metric"][0]
        assert gender_metric_gen[6] == "-.0002"
        cohort_scalar_gen = [r for r in gen_inv["rows"] if r[0] == "Cohort" and r[1] == "scalar"][0]
        assert cohort_scalar_gen[6] == "-.00003"
        rec_inv = tables._build_table_record(
            "psy_tab0_invariance", gen_inv, caption="Measurement Invariance Tests"
        )
        inv_latex = tables.render_table_tex(rec_inv)
        assert "\\ensuremath{-}.0002" in inv_latex
        assert "\\ensuremath{-}.00003" in inv_latex
        assert not re.search(r"(?<!\d)\.0000(?!\d)", inv_latex)
        apa_findings = tables.validate_apa_table(inv_latex)
        assert not [
            f for f in apa_findings
            if f["code"] == tables.APA_TABLE_DECIMAL_PRECISION and "4" in f["message"]
        ]
        plain_delta_tex = (
            "\\begin{table}[htbp]\n\\caption{Invariance}\n\\begin{tabular}{lrr}\n"
            "\\toprule\nStep & Delta CFI & Delta RMSEA \\\\\n\\midrule\n"
            "metric & .0002 & .002 \\\\\n"
            "scalar & .003 & .001 \\\\\n"
            "\\bottomrule\n\\end{tabular}\n\\end{table}\n"
        )
        assert tables.validate_apa_table(plain_delta_tex) == []
        bad_4dp_tex = plain_delta_tex.replace(".0002", ".0009")
        assert any(
            f["code"] == tables.APA_TABLE_DECIMAL_PRECISION
            for f in tables.validate_apa_table(bad_4dp_tex)
        )

    prose = (
        "The numeric MLR model fits worse on CFI. "
        "However, the numeric MLR ladder also reaches scalar with delta CFI "
        "\\val{results.measurement_results.P6_invariance_numeric_sensitivity.gender_code.steps.0.delta_cfi}. "
        "And alpha and omega both exceed \\val{results.measurement_results.P1_ctt.cronbach_alpha} "
        "and \\val{results.measurement_results.P2_omega.omega_total} respectively."
    )
    assert len(released_facts.claim_number_conflict_findings(prose, "", [], res_inv)) == 1
    rep_p, _rec_p = prose_checks.repair_reader_prose_artifacts(
        prose, output_dir=str(tmp_path), results=res_inv
    )
    assert "The numeric MLR model fits worse" in rep_p
    assert "the numeric ML ladder also reaches scalar" in rep_p
    assert "alpha and omega equal \\val{results.measurement_results.P1_ctt.cronbach_alpha}" in rep_p
    assert released_facts.claim_number_conflict_findings(rep_p, "", [], res_inv) == []


def test_b65_6_orchestrator_displays_fact_sheet_binding_vocab_and_scar(
    tmp_path: Path,
) -> None:
    # 1. Orchestrator display metadata / warning / validation_passed sync
    spec = {
        "dataset": "gen_mathanx_demo",
        "task_type": "psychometrics",
        "method_battery": ["P1", "P2", "P3", "P4", "P5", "P6"],
        "grouping_vars": ["gender_code"],
    }
    res_obj = {
        "engine": {"status": "ok"},
        "measurement_results": {
            "P1_ctt": {"cronbach_alpha": 0.92, "items": [{"item": "item_fail"}]},
            "P2_omega": {"omega_total": 0.95},
            "P3_cfa": {"fit": {"cfi": 0.99}, "loadings": [{"item": "item_fail", "est_std": 0.85}]},
            "P4_grm": {"theta_grid": [-1.0, 0.0, 1.0], "test_information": [5.0, 14.0, 6.0]},
            "P5_dif": {"gender_code": {"items": [{"item": "item_fail", "delta_pseudo_r2": 0.002}]}},
            "P6_invariance": {"gender_code": {"steps": [{"step": "configural", "fit": {"cfi": 0.99}}]}},
        },
        "figures_generated": ["psy_fig1_information.pdf"],
        "figures_metadata": [
            {"figure_id": "psy_fig1_information", "filename": "psy_fig1_information.pdf", "recorded": True, "model": "GRM"}
        ],
        "warnings": [
            "psychometric_info_plot failed: missing 4 required keyword-only arguments",
            "No figures generated.",
            "Substantive analyst warning kept.",
        ],
        "errors": [],
        "validation_passed": False,
    }
    for fid in ("psy_fig1_information", "psy_fig2_dif", "psy_fig_a1_loadings"):
        (tmp_path / f"{fid}.pdf").write_bytes(b"%PDF-1.4\n%%EOF\n")
        (tmp_path / f"fig_{fid}.json").write_text(
            json.dumps({"figure_id": fid, "filename": f"{fid}.pdf", "recorded": True, "model": "GRM"}),
            encoding="utf-8",
        )
    orch = object.__new__(Orchestrator)
    orch.ctx = SimpleNamespace(
        output_dir=str(tmp_path),
        research_spec=spec,
        locked_research_spec=spec,
        results_object=res_obj,
        display_generation={},
    )
    orch._log = lambda *_a, **_kw: None
    orch._persist_results_object = lambda: (tmp_path / "results.json").write_text(
        json.dumps(orch.ctx.results_object), encoding="utf-8"
    )
    with patch(
        "src.figure_contract.generate_missing_displays",
        return_value=[
            {"id": "psy_fig1_information", "generated": True, "reason": "host-built"},
            {"id": "psy_fig2_dif", "generated": True, "reason": "host-built"},
            {"id": "psy_fig_a1_loadings", "generated": True, "reason": "host-built"},
        ],
    ):
        orch._generate_missing_required_displays()

    assert "psy_fig1_information.pdf" in res_obj["figures_generated"]
    assert "psy_fig2_dif.pdf" in res_obj["figures_generated"]
    assert len(res_obj["figures_metadata"]) == 3
    assert res_obj["warnings"] == ["Substantive analyst warning kept."]
    assert res_obj["validation_passed"] is True

    # DR-S2: DIF denominator fallback skipped when P5_dif.n == analytic_n, triggered when P5_dif.n != analytic_n
    dif_same_res = {"measurement_results": {"P5_dif": {"gender_code": {"n": 500}}}}
    dif_diff_res = {"measurement_results": {"P5_dif": {"gender_code": {"n": 495}}}}
    dif_ntex = numbers.render_macros(numbers.inventory(dif_same_res, {"analytic_n": 500}))
    dif_dir = tmp_path / "dif_denom_case"
    dif_dir.mkdir()
    (dif_dir / "numbers.tex").write_text(dif_ntex, encoding="utf-8")
    dif_sent = "The DIF results describe this analysed sample, the denominator of \\val{data_report.analytic_n}."
    assert released_facts.claim_number_conflict_findings(dif_sent, dif_ntex, [], dif_same_res) == []
    assert prose_checks.repair_reader_prose_artifacts(dif_sent, output_dir=str(dif_dir), results=dif_same_res)[0] == dif_sent
    assert len(released_facts.claim_number_conflict_findings(dif_sent, dif_ntex, [], dif_diff_res)) == 1
    assert "rather than the full analytic sample" in prose_checks.repair_reader_prose_artifacts(
        dif_sent, output_dir=str(dif_dir), results=dif_diff_res
    )[0]

    # 2. fact_sheet: "failed the ... criterion at \val{...fit.rmsea}" (short and >40-char forms)
    facts = fact_sheet.build_fact_sheet(
        {"measurement_results": {"P3_cfa": {"fit": {"rmsea": 0.146, "srmr": 0.091}}}},
        {},
    )
    ok_tex = (
        "The confirmatory model failed the RMSEA criterion at "
        "\\val{results.measurement_results.P3_cfa.fit.rmsea} while passing CFI. "
        "The numeric model failed the standardized root mean square residual criterion at "
        "\\val{results.measurement_results.P3_cfa.fit.srmr}."
    )
    bad_tex = (
        "The model exceeded the RMSEA criterion of "
        "\\val{results.measurement_results.P3_cfa.fit.rmsea}."
    )
    assert fact_sheet.role_findings(ok_tex, facts) == []
    assert len(fact_sheet.role_findings(bad_tex, facts)) == 1

    # 3. numbers.binding_findings codebook-aware group codes
    dr = {
        "value_labels": {
            "gender_code": {"registry_codebook_codes": {"1": "Female", "2": "Male"}},
            "race_code": {"registry_codebook_codes": {"1": "White, non-Hispanic", "2": "Black or African American"}},
        }
    }
    inv_entries = numbers.inventory(
        {
            "measurement_results": {
                "P5_dif": {
                    "gender_code": {"groups": {"1": 2088, "2": 2089}},
                    "race_code": {"groups": {"1": 1500, "2": 900}},
                }
            }
        },
        dr,
    )
    assert (
        numbers.binding_findings(
            "Female: \\val{results.measurement_results.P5_dif.gender_code.groups.1}, "
            "Male: \\val{results.measurement_results.P5_dif.gender_code.groups.2}, "
            "White: \\val{results.measurement_results.P5_dif.race_code.groups.1}, and "
            "Black: \\val{results.measurement_results.P5_dif.race_code.groups.2}.",
            inv_entries,
            data_report=dr,
        )
        == []
    )
    assert (
        len(
            numbers.binding_findings(
                "Male: \\val{results.measurement_results.P5_dif.gender_code.groups.1}.",
                inv_entries,
                data_report=dr,
            )
        )
        == 1
    )

    # 4. 'bridge' vocabulary rewrite
    voc_tex, voc_rec = prose_checks.repair_pipeline_vocabulary(
        "The DIF models were fit with routines called through the same bridge."
    )
    assert "bridge" not in voc_tex
    assert voc_rec["survivors"] == []

    # 5. Cardinal 2->1 scar on 3-sentence paragraph (r118 L580)
    scar_tex = (
        "Two further limits follow from the design. And the test information curve shows "
        "the scale losing precision in the tails, so scores should not be used to single "
        "out students at the extremes. A cross-national extension would show whether the "
        "scalar result generalizes."
    )
    rep_scar, rec_scar = prose_checks.repair_reader_prose_artifacts(scar_tex)
    assert rep_scar.startswith("One further limit follows from the design. The test information curve")
    assert rec_scar["total_rewrites"] == 1

    intact_two = (
        "Two further limits follow from the design. First, this is a cross-sectional study. "
        "Second, the test information curve loses precision in the tails."
    )
    rep_intact, _ = prose_checks.repair_reader_prose_artifacts(intact_two)
    assert rep_intact == intact_two


def test_b65_commit3_dataset_texts_abstract_budget_and_plot_helpers(
    tmp_path: Path,
) -> None:
    root = Path(__file__).resolve().parent.parent
    contract_md = (
        root / "skills" / "writing" / "phase1e-manuscript-contract" / "SKILL.md"
    ).read_text(encoding="utf-8")
    analyst_psy = yaml.safe_load(
        (root / "agent_prompts" / "analyst_psychometrics.yaml").read_text(encoding="utf-8")
    )["system_prompt"]
    writer_psy = yaml.safe_load(
        (root / "agent_prompts" / "writer_psychometrics.yaml").read_text(encoding="utf-8")
    )["system_prompt"]

    # Hand-written unchanged
    assert dataset_texts.substitute("skill:phase1e-manuscript-contract", contract_md, "hsls09_public") == contract_md

    ctx_mgr, _reg = _activate_reg(tmp_path)
    with ctx_mgr:
        sub_contract = dataset_texts.substitute(
            "skill:phase1e-manuscript-contract", contract_md, "gen_mathanx_demo"
        )
        assert "150-250 words" not in sub_contract
        assert "115-135 words" in sub_contract

        sub_analyst = dataset_texts.substitute(
            "prompt:analyst_psychometrics.yaml", analyst_psy, "gen_mathanx_demo"
        )
        assert "out_dir" in sub_analyst
        assert "estimand" in sub_analyst

        sub_writer = dataset_texts.substitute(
            "prompt:writer_psychometrics.yaml", writer_psy, "gen_mathanx_demo"
        )
        assert "category_extremes" in sub_writer
        assert "overall_pass" in sub_writer
