"""Batch 63: post-Round-116 release-signal, psychometric text, and check repairs.

Fork-free unit tests using synthetic ``gen_...`` registries and neutral/PISA-shaped
identifiers only. Zero model calls, zero network, zero writes outside ``tmp_path``.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import pytest
import yaml

from src import (
    analysis_engine,
    analysis_helpers,
    dataset_texts,
    fact_sheet,
    figure_checks,
    invariants,
    journal_format,
    manuscript_checks,
    methods_quality,
    participant_flow,
    prose_checks,
    raw_codes,
    registry_resolver,
)
from src.agents.data_engineer import DataEngineer
from src.skills import load_skills_from_directory

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(autouse=True)
def _clean_active_registry():
    assert registry_resolver.active() is None
    raw_codes.clear_cache()
    yield
    if registry_resolver.active() is not None:
        registry_resolver._ACTIVE = None
        raw_codes.clear_cache()
        pytest.fail("test left a run registry active")
    raw_codes.clear_cache()


def _activate_gen_registry(tmp_path: Path, reg: dict[str, Any], sub: str = "gen_run"):
    folder = tmp_path / sub
    folder.mkdir(parents=True, exist_ok=True)
    payload = yaml.safe_dump(reg, sort_keys=False).encode("utf-8")
    (folder / "registry.yaml").write_bytes(payload)
    meta = {
        "path": "registry.yaml",
        "sha256": hashlib.sha256(payload).hexdigest(),
        "source": "registry.yaml",
    }
    return folder, registry_resolver.activated(folder, meta)


def test_b63_1_active_item_phrases_and_wrapped_table_cells(tmp_path: Path) -> None:
    reg = {
        "name": "gen_pisa_mathanx",
        "variables": {
            "outcomes": [
                {
                    "name": "ST292Q02JA",
                    "label": "I get very tense when I have to do mathematics homework.",
                }
            ],
            "predictors": {
                "background": [{"name": "ST004D01T", "label": "Student gender"}]
            },
        },
        "item_banks": {
            "math_anxiety": {
                "items": ["ST292Q02JA", "ST292Q04JA", "ST292Q06JA"],
                "item_labels": {
                    "ST292Q02JA": "I get very tense when I have to do mathematics homework.",
                    "ST292Q04JA": "I\u2019m worried I will have to retake mathematics?",
                    "ST292Q06JA": "I have to",
                },
            }
        },
    }
    _folder, ctx = _activate_gen_registry(tmp_path, reg)
    with ctx:
        active = raw_codes.active_code_set()
        assert active is not None
        assert "student gender" not in active.item_phrases
        assert "i have to" not in active.item_phrases
        assert (
            "i get very tense when i have to do mathematics homework"
            in active.item_phrases
        )
        assert (
            "i'm worried i will have to retake mathematics" in active.item_phrases
        )

        # TeX: unquoted table row + 2-line wrapped label + real assistant leak on L6
        tex = (
            "\\section{Results}\n"
            "Table row: I get very tense when I have to do mathematics homework & 2.59 \\\\\n"
            "Tick wrap: I get very tense when I have to\n"
            "do mathematics homework.\n"
            "Clean prose line.\n"
            "I have to rewrite Section 3 before submission.\n"
        )
        pages = [
            # p.1: 2-line matplotlib y-axis tick wrap (0 interleaved tokens)
            "Figure 1\nI get very tense when I have to\ndo mathematics homework\n",
            # p.2: wrapped item table row (interleaved % and mean/SD/missingness)
            "Table 1\nI get very tense when I have to 13.8, 28.6, 42.2, 15.4 2.59 0.91 17.30 do mathematics homework\n",
            # p.3: wrapped CFA loadings row (uppercase factor code + numbers)
            "Table 3\nI get very tense when I have to do MATHANX .869 0.005 mathematics homework\n",
            # p.4: wrapped DIF row (<.001 + closed flag token + single-final-word wrap)
            "Table 4\nI get very tense when I have to .004 <.001 No do mathematics homework\n"
            "I get very tense when I have to do mathematics MATHANX .869 homework\n",
        ]
        findings = manuscript_checks.check_assistant_text(tex, pages)
        # Only the real leak on paper.tex L6 must fire (line number preserved!)
        assert [(f.code, f.where) for f in findings] == [
            ("assistant_text", "paper.tex L6")
        ]

        # Must-check anti-weakening: lowercase prose words between prefix and suffix MUST fire!
        sneaky_page = [
            "I get very tense when I have to rewrite section three and do mathematics homework."
        ]
        sneaky_findings = manuscript_checks.check_assistant_text(None, sneaky_page)
        assert len(sneaky_findings) >= 1
        assert sneaky_findings[0].code == "assistant_text"

    # Outside active run registry (hand-written runs): unquoted PISA stem still fires
    hw_findings = manuscript_checks.check_assistant_text(
        None, ["I get very tense when I have to do mathematics homework"]
    )
    assert len(hw_findings) == 1
    assert hw_findings[0].code == "assistant_text"


def test_b63_2_fact_sheet_nested_fit_rule_thresholds() -> None:
    nested_rmsea = "results.measurement_results.P3_cfa.fit_rule.thresholds.rmsea"
    nested_cfi = "results.measurement_results.P3_cfa.fit_rule.thresholds.cfi"
    assert fact_sheet.threshold_of(nested_rmsea) == "fit:rmsea"
    assert fact_sheet.threshold_of(nested_cfi) == "fit:cfi"
    assert fact_sheet.threshold_of("results.P3_cfa.fit_rule.srmr") == "fit:srmr"

    facts = [
        fact_sheet.Fact(
            id=nested_rmsea,
            value=0.06,
            rendered=".06",
            unit="fit_index",
            role=fact_sheet.ROLE_THRESHOLD,
            population=fact_sheet.POP_ANALYTIC,
            label="RMSEA threshold",
            source=nested_rmsea,
        ),
        fact_sheet.Fact(
            id=nested_cfi,
            value=0.95,
            rendered=".95",
            unit="fit_index",
            role=fact_sheet.ROLE_THRESHOLD,
            population=fact_sheet.POP_ANALYTIC,
            label="CFI threshold",
            source=nested_cfi,
        ),
        fact_sheet.Fact(
            id="results.measurement_results.P3_cfa.fit.rmsea",
            value=0.06,
            rendered=".06",
            unit="fit_index",
            role=fact_sheet.ROLE_FIT,
            population=fact_sheet.POP_ANALYTIC,
            label="RMSEA",
            source="results.measurement_results.P3_cfa.fit.rmsea",
        ),
    ]
    good_tex = f"RMSEA exceeded the \\val{{{nested_rmsea}}} RMSEA cutoff."
    assert fact_sheet.role_findings(good_tex, facts) == []

    bad_tex = f"RMSEA exceeded the \\val{{{nested_cfi}}} RMSEA cutoff."
    bad_role = fact_sheet.role_findings(bad_tex, facts)
    assert [f["code"] for f in bad_role] == ["fact_role_mismatch"]

    rec_findings = fact_sheet.record_findings(good_tex, facts)
    assert [f["code"] for f in rec_findings] == ["fact_record_threshold_equals_observed"]


def _line(text: str, y: float = 120.0) -> dict[str, Any]:
    return {"text": text, "bbox": (72.0, y, 500.0, y + 12.0), "size": 11.0, "bold": False}


def test_b63_3_figure_numbering_appendix_order_and_running_head_guard() -> None:
    pages_ok = [
        [_line("Title Page", 120.0)],
        [_line("See Figure 1 for DIF.", 140.0)],
        [_line("Figure 1. Item DIF.", 200.0), _line("Note. Details.", 220.0)],
        [_line("Appendix Figure 3 shows CFA loadings.", 140.0)],
        [_line("Figure 2 plots test information.", 140.0)],
        [_line("Figure 2. Test information.", 200.0), _line("Note. Details.", 220.0)],
        [
            _line("RUNNING HEAD", 36.0),
            _line("Appendix", 90.0),
            _line("Figure 3. Standardized loadings.", 200.0),
            _line("Note. Details.", 220.0),
        ],
    ]
    captions_ok = [
        {"number": 1, "page": 3, "line_index": 0, "title": "Item DIF."},
        {"number": 2, "page": 6, "line_index": 0, "title": "Test information."},
        {"number": 3, "page": 7, "line_index": 2, "title": "Standardized loadings."},
    ]
    assert figure_checks._numbering_findings(pages_ok, captions_ok) == []

    # Uncited appendix Figure 3 is allowed when main Figures 1..2 are cited in order
    pages_uncited_app = list(pages_ok)
    pages_uncited_app[3] = [_line("CFA loadings are reported in Table 3.", 140.0)]
    assert figure_checks._numbering_findings(pages_uncited_app, captions_ok) == []

    # Uncited main Figure 2 still fires FIGURE_UNCITED
    pages_uncited_main = list(pages_ok)
    pages_uncited_main[4] = [_line("No figure reference here.", 140.0)]
    res_uncited = figure_checks._numbering_findings(pages_uncited_main, captions_ok)
    assert [f["code"] for f in res_uncited] == [figure_checks.FIGURE_UNCITED]

    # Out-of-order main figures (Figure 2 cited before Figure 1) still fire
    pages_bad_main = list(pages_ok)
    pages_bad_main[1] = [
        _line("See Figure 2 first.", 140.0),
        _line("See Figure 1 second.", 160.0),
    ]
    res_bad_main = figure_checks._numbering_findings(pages_bad_main, captions_ok)
    assert [f["code"] for f in res_bad_main] == [figure_checks.FIGURE_NUMBERING]

    # Out-of-order appendix figures (Figure 4 cited before Figure 3) also fire
    pages_bad_app = [
        [_line("Title", 120.0)],
        [
            _line("See Figure 1.", 120.0),
            _line("See Figure 4 first.", 140.0),
            _line("See Figure 3 second.", 160.0),
        ],
        [_line("Figure 1. Main.", 200.0), _line("Note.", 220.0)],
        [_line("See Figure 2.", 140.0), _line("Figure 2. Main two.", 200.0), _line("Note.", 220.0)],
        [
            _line("Appendix", 90.0),
            _line("Figure 3. First appendix.", 200.0),
            _line("Note.", 220.0),
            _line("Figure 4. Second appendix.", 340.0),
            _line("Note.", 360.0),
        ],
    ]
    caps_bad_app = [
        {"number": 1, "page": 3, "line_index": 0, "title": "Main."},
        {"number": 2, "page": 4, "line_index": 1, "title": "Main two."},
        {"number": 3, "page": 5, "line_index": 1, "title": "First appendix."},
        {"number": 4, "page": 5, "line_index": 3, "title": "Second appendix."},
    ]
    res_bad_app = figure_checks._numbering_findings(pages_bad_app, caps_bad_app)
    assert [f["code"] for f in res_bad_app] == [figure_checks.FIGURE_NUMBERING]

    # S1 running-head guard: "APPENDIX 12" or top-margin running head "APPENDIX" (y=36)
    # is NOT an appendix section heading
    pages_running_head = [
        [_line("Title", 120.0)],
        [_line("See Figure 1.", 140.0)],
        [_line("Figure 1. Main.", 200.0), _line("Note.", 220.0)],
        [
            _line("APPENDIX", 36.0),
            _line("APPENDIX 12", 90.0),
            _line("Figure 2. Uncited main float.", 200.0),
            _line("Note.", 220.0),
        ],
    ]
    caps_rh = [
        {"number": 1, "page": 3, "line_index": 0, "title": "Main."},
        {"number": 2, "page": 4, "line_index": 2, "title": "Uncited main float."},
    ]
    res_rh = figure_checks._numbering_findings(pages_running_head, caps_rh)
    assert [f["code"] for f in res_rh] == [figure_checks.FIGURE_UNCITED]


def test_b63_4_prose_checks_instrument_battery_and_rewrites() -> None:
    inst_tex = (
        "Longer clinical-style batteries assess somatic symptoms. "
        "The six-item mathematics anxiety battery captures classroom worry, "
        "unlike a general affective battery or student affect battery."
    )
    assert prose_checks.pipeline_vocabulary_findings(inst_tex, [inst_tex]) == []

    pipe_tex = "The estimator battery and the sensitivity battery converged."
    assert len(prose_checks.pipeline_vocabulary_findings(pipe_tex, [])) >= 1

    raw = (
        "The planned battery ran in sequence. "
        "We fit a fixed battery of procedures and the fixed battery of models. "
        "The whole battery of estimators converged, and a single sample size "
        "for the whole battery would mislead; Cronbach's alpha across the whole battery was .88."
    )
    repaired, rec = prose_checks.repair_pipeline_vocabulary(raw)
    assert rec["survivors"] == []
    assert "The planned analyses ran" in repaired
    assert "a fixed set of procedures" in repaired
    assert "the fixed set of models" in repaired
    assert "The full set of estimators" in repaired
    assert "for the full set would mislead" in repaired
    assert "across the full set was .88" in repaired
    assert "across the full set of analyses" not in repaired


def test_b63_5_invariants_missing_option_and_journal_implications_heading() -> None:
    art_clean = SimpleNamespace(
        results={
            "measurement_results": {
                "P3_cfa": {"estimator": "WLSMV", "missing": "pairwise"},
                "P3_cfa_numeric_sensitivity": {"estimator": "MLR", "missing": "fiml"},
            }
        }
    )
    assert invariants.check_group_label_missing_as_level(art_clean) == []

    for bad_node in (
        {"groups": {"nan": {"n": 50}}},
        {"groups": {"missing": {"n": 12}}},
        {"groups": {"Missing": 412}},
        {"groups": {"Missing": "0.75 (0.70, 0.80)"}},
    ):
        hits = invariants.check_group_label_missing_as_level(SimpleNamespace(results=bad_node))
        assert [h.code for h in hits] == ["INV_GROUP_LABEL_IS_MISSING"]

    base_doc = (
        "\\documentclass[man]{apa7}\n\\title{Study}\n\\shorttitle{STUDY}\n"
        "\\abstract{An abstract with enough words.}\n\\begin{document}\n\\maketitle\n"
        "\\section{Introduction}\nWe ask RQ1.\n"
        "\\section{Literature Review}\nPrior work.\n"
        "\\section{Method}\nUnweighted observations treated as independent.\n"
        "\\section{Results}\n estimates.\n"
    )
    tex_with_sub = (
        base_doc
        + "\\section{Discussion}\n"
        + "\\subsection{Implications for Measurement Practice}\n"
        + "Researchers should check thresholds before pooling.\n"
        + "\\subsection{Limitations and Future Research}\n"
        + "One limitation suggests future research.\n"
        + "\\bibliography{refs}\n\\bibliographystyle{apa7}\n\\end{document}\n"
    )
    rep_ok = journal_format.check_journal_format(tex_with_sub)
    assert "JF_DISCUSSION_NO_IMPLICATIONS" not in rep_ok.codes

    # S3: commented-out heading must NOT suppress JF_DISCUSSION_NO_IMPLICATIONS
    tex_commented = tex_with_sub.replace(
        "\\subsection{Implications for Measurement Practice}",
        "% \\subsection{Implications for Measurement Practice}",
    )
    rep_commented = journal_format.check_journal_format(tex_commented)
    assert "JF_DISCUSSION_NO_IMPLICATIONS" in rep_commented.codes


def test_b63_6_methods_quality_generated_cluster_and_weights(tmp_path: Path) -> None:
    out_dir = tmp_path / "gen_mq"
    out_dir.mkdir()
    (out_dir / "data_manifest.json").write_text(
        json.dumps(
            {
                "columns": {
                    "CNTSCHID": {"role": "cluster"},
                    "ST004D01T": {"role": "grouping"},
                }
            }
        ),
        encoding="utf-8",
    )
    # r116 shape: cluster_applied is False and data_report mentions "unweighted"
    findings = methods_quality.assess_run(
        output_dir=str(out_dir),
        spec={"dataset": "gen_pisa_mathanx", "task_type": "psychometrics"},
        results={
            "measurement_results": {
                "P3_cfa": {"estimator": "WLSMV", "cluster_applied": False}
            }
        },
        data_report={
            "dataset": "gen_pisa_mathanx",
            "sampling_note": "unweighted analysis; no replicate weights used",
        },
    )
    by_check = {row["check"]: row for row in findings}
    c_row = by_check["Cluster-robust SEs where a real cluster id exists"]
    w_row = by_check["Weights used for population or descriptive claims"]
    assert c_row["done"] is False
    assert "CNTSCHID" in c_row["detail"]
    assert "reconstructed clusters" not in c_row["detail"]
    assert w_row["done"] is False
    assert "unweighted" in w_row["detail"].lower()

    # Positive evidence flips both to True
    findings_pos = methods_quality.assess_run(
        output_dir=str(out_dir),
        spec={"dataset": "gen_pisa_mathanx", "task_type": "psychometrics"},
        results={
            "measurement_results": {
                "P3_cfa": {
                    "estimator": "WLSMV",
                    "cluster_applied": True,
                    "sample_weight": "W_FSTUWT",
                }
            }
        },
        data_report={"dataset": "gen_pisa_mathanx"},
    )
    by_pos = {row["check"]: row for row in findings_pos}
    assert by_pos["Cluster-robust SEs where a real cluster id exists"]["done"] is True
    assert by_pos["Weights used for population or descriptive claims"]["done"] is True


def test_b63_7_generated_psychometric_substitutions_truthfulness(tmp_path: Path) -> None:
    skills = {s.name: s.body for s in load_skills_from_directory(ROOT / "skills")}
    prompts = {
        name: yaml.safe_load((ROOT / "agent_prompts" / name).read_text(encoding="utf-8"))[
            "system_prompt"
        ]
        for name in (
            "problem_formulator_psychometrics.yaml",
            "analyst_psychometrics.yaml",
            "writer_psychometrics.yaml",
        )
    }
    reg = {
        "name": "gen_pisa_mathanx",
        "survey_design": {"cluster": {"available": True, "id_variable": "CNTSCHID"}},
        "variables": {
            "outcomes": [{"name": "PV_SCORE", "type": "continuous"}],
            "predictors": {"background": [{"name": "ST004D01T", "type": "categorical"}]},
        },
    }
    _folder, ctx = _activate_gen_registry(tmp_path, reg, sub="gen_sub")
    with ctx:
        sub_proto = dataset_texts.substitute(
            "skill:psychometrics-measurement-protocol",
            skills["psychometrics-measurement-protocol"],
            "gen_pisa_mathanx",
        )
        sub_bridge = dataset_texts.substitute(
            "skill:r-bridge-execution",
            skills["r-bridge-execution"],
            "gen_pisa_mathanx",
        )
        sub_pf = dataset_texts.substitute(
            "prompt:problem_formulator_psychometrics.yaml",
            prompts["problem_formulator_psychometrics.yaml"],
            "gen_pisa_mathanx",
        )
        sub_an = dataset_texts.substitute(
            "prompt:analyst_psychometrics.yaml",
            prompts["analyst_psychometrics.yaml"],
            "gen_pisa_mathanx",
        )
        sub_wr = dataset_texts.substitute(
            "prompt:writer_psychometrics.yaml",
            prompts["writer_psychometrics.yaml"],
            "gen_pisa_mathanx",
        )

    assert "WLSMV" in sub_proto and 'missing="pairwise"' in sub_proto
    assert "available_rest_mean" in sub_proto
    assert "categorical estimation named as future work" not in sub_proto

    assert 'missing="pairwise"' in sub_bridge
    assert "available_rest_mean" in sub_bridge
    assert "lavaan uses FIML" not in sub_bridge
    assert "edm-ars-sandbox:r2" not in sub_bridge

    assert "WLSMV" in sub_pf
    assert "categorical estimators are future work" not in sub_pf

    assert "plot_helpers" in sub_an

    assert "pairwise" in sub_wr and "available_rest_mean" in sub_wr
    assert "reverse_coding" in sub_wr
    assert "registry_codebook_codes" in sub_wr
    assert "even if review notes call it marginal" in sub_wr


def test_b63_8_participant_flow_generated_wlsmv_note() -> None:
    res_wlsmv = {
        "measurement_results": {
            "P3_cfa": {"estimator": "WLSMV", "missing": "pairwise", "n": 3995},
            "P6_invariance": {
                "ST004D01T": {"estimator": "WLSMV", "missing": "pairwise", "n_analyzed": 3990}
            },
        }
    }
    # Must-5: dataset only in spec (not in data_report or results) + nested P6_invariance
    flow_gen = participant_flow.build_participant_flow(
        {"analytic_n": 3995, "raw_n": 4552},
        res_wlsmv,
        task_type="psychometrics",
        spec={"dataset": "gen_pisa_mathanx", "task_type": "psychometrics"},
    )
    cov_gen = flow_gen["stages"]["covariates_complete"]
    assert "pairwise polychoric in WLSMV" in cov_gen["note"]
    assert "FIML" not in cov_gen["note"]

    # Hand-written dataset keeps exact legacy note
    flow_hw = participant_flow.build_participant_flow(
        {"analytic_n": 3995, "raw_n": 4552},
        res_wlsmv,
        task_type="psychometrics",
        spec={"dataset": "hsls09_public", "task_type": "psychometrics"},
    )
    cov_hw = flow_hw["stages"]["covariates_complete"]
    assert cov_hw["note"] == "item missingness is modelled (FIML/native NA); no row drop"


def test_b63_9_engine_invariance_missing_group_and_psy_dif_levels(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real_psy_dif = analysis_helpers.psy_dif
    monkeypatch.setattr(
        analysis_helpers,
        "psy_dif",
        lambda items, group, levels=None: {"n": len(items), "levels": levels},
    )
    monkeypatch.setattr(
        analysis_helpers,
        "psy_invariance",
        lambda sub, group, model, ordered=None: {
            "estimator": "WLSMV" if ordered else "MLR",
            "n_analyzed": len(sub),
            "n_dropped_missing_group": 0,
            "steps": [],
        },
    )

    # 1) Binary group with 5 NaNs -> n_dropped_missing_group must be 5 (not 0)
    df_bin = pd.DataFrame(
        {
            "ITEM_A": [1, 2, 3, 4] * 5,
            "ITEM_B": [2, 3, 4, 1] * 5,
            "ITEM_C": [3, 4, 1, 2] * 5,
            "GRP_BIN": ["Female"] * 8 + ["Male"] * 7 + [np.nan] * 5,
        }
    )
    plan_bin = analysis_engine.PsychometricPlan(
        items=("ITEM_A", "ITEM_B", "ITEM_C"),
        model="ANX =~ ITEM_A + ITEM_B + ITEM_C",
        battery=("P5", "P6"),
        primary="P6",
        ordinal=True,
        numeric_sensitivity=True,
        groups=("GRP_BIN",),
        levels=(),
    )
    out_bin = analysis_engine.run_psychometric_battery(df_bin, plan_bin)
    assert out_bin["measurement_results"]["P6_invariance"]["GRP_BIN"]["n_dropped_missing_group"] == 5
    assert (
        out_bin["measurement_results"]["P6_invariance_numeric_sensitivity"]["GRP_BIN"][
            "n_dropped_missing_group"
        ]
        == 5
    )

    # 2) Must-6: 3-level group with 0 NaNs restricted to 2 typed levels -> n_dropped_missing_group == 0!
    df_tri = pd.DataFrame(
        {
            "ITEM_A": [1, 2, 3, 4] * 5,
            "ITEM_B": [2, 3, 4, 1] * 5,
            "ITEM_C": [3, 4, 1, 2] * 5,
            "GRP_TRI": ["LOW"] * 9 + ["HIGH"] * 8 + ["MID"] * 3,
        }
    )
    plan_tri = analysis_engine.PsychometricPlan(
        items=("ITEM_A", "ITEM_B", "ITEM_C"),
        model="ANX =~ ITEM_A + ITEM_B + ITEM_C",
        battery=("P6",),
        primary="P6",
        ordinal=True,
        numeric_sensitivity=False,
        groups=("GRP_TRI",),
        levels=(("GRP_TRI", ("LOW", "HIGH")),),
    )
    out_tri = analysis_engine.run_psychometric_battery(df_tri, plan_tri)
    assert out_tri["measurement_results"]["P6_invariance"]["GRP_TRI"]["n_dropped_missing_group"] == 0

    # 3) psy_dif float-integer normalization + S2 guards (bool, inf, "01")
    monkeypatch.setattr(analysis_helpers, "psy_dif", real_psy_dif)
    captured: list[dict[str, Any]] = []
    import src.r_bridge as r_bridge

    def _fake_r(script: str, payload: dict[str, Any], timeout_s: int = 1200) -> dict[str, Any]:
        captured.append({"script": script, "group": list(payload["group"])})
        return {"n": len(payload["group"]), "groups": {"1": 2, "2": 2}}

    monkeypatch.setattr(r_bridge, "run_r_script", _fake_r)
    items_small = pd.DataFrame({"ITEM_A": [1, 2, 3, 4, 1], "ITEM_B": [2, 3, 4, 1, 2]})
    grp_float = pd.Series([1.0, 2.0, np.nan, 1.0, 2.0])
    for req_levels in (["1", "2"], [1, 2], [1.0, 2.0]):
        res = analysis_helpers.psy_dif(items_small, group=grp_float, levels=req_levels)
        assert res["levels_used"] == ["1", "2"]
        assert captured[-1]["group"] == ["1", "2", "1", "2"]

    # S2: zero-padded "01"/"02" preserved; bool True != "1"; inf safe
    res_pad = analysis_helpers.psy_dif(
        items_small.iloc[:4], group=["01", "02", "01", "02"], levels=["01", "02"]
    )
    assert res_pad["levels_used"] == ["01", "02"]
    assert captured[-1]["group"] == ["01", "02", "01", "02"]
    with pytest.raises(ValueError):
        analysis_helpers.psy_dif(
            items_small.iloc[:2], group=[True, False], levels=["1", "0"]
        )
    with pytest.raises(ValueError):
        analysis_helpers.psy_dif(
            items_small.iloc[:2], group=[float("inf"), float("-inf")], levels=["1", "2"]
        )


def test_b63_10_data_engineer_real_value_labels_on_generated_dataset(tmp_path: Path) -> None:
    csv_p = tmp_path / "analytic_input.csv"
    pd.DataFrame({"ST004D01T": [1, 2, 1, 2], "OUT_SCORE": [0, 1, 0, 1]}).to_csv(
        csv_p, index=False
    )
    reg_gen = {
        "name": "gen_pisa_mathanx",
        "variables": [
            {
                "name": "ST004D01T",
                "codebook": {"real_value_labels": {"1": "Female", "2": "Male"}},
            },
            {"name": "OUT_SCORE", "codebook_codes": {"0": "Low", "1": "High"}},
        ],
    }
    de = object.__new__(DataEngineer)
    de.ctx = SimpleNamespace(output_dir=str(tmp_path), dataset_name="gen_pisa_mathanx")
    de._spec = {"outcome": "OUT_SCORE", "predictors": ["ST004D01T"]}
    de._registry = reg_gen
    de._extraction = SimpleNamespace(path=str(csv_p), columns=["ST004D01T", "OUT_SCORE"])
    rep = de._value_label_report()
    assert rep["ST004D01T"]["registry_codebook_codes"] == {"1": "Female", "2": "Male"}
    assert rep["OUT_SCORE"]["registry_codebook_codes"] == {"0": "Low", "1": "High"}

    # S3: ctx without dataset_name falls back to registry["name"]
    de_no_ctx_ds = object.__new__(DataEngineer)
    de_no_ctx_ds.ctx = SimpleNamespace(output_dir=str(tmp_path))
    de_no_ctx_ds._spec = {"outcome": "OUT_SCORE", "predictors": ["ST004D01T"]}
    de_no_ctx_ds._registry = reg_gen
    de_no_ctx_ds._extraction = SimpleNamespace(path=str(csv_p), columns=["ST004D01T", "OUT_SCORE"])
    assert de_no_ctx_ds._value_label_report()["ST004D01T"]["registry_codebook_codes"] == {
        "1": "Female",
        "2": "Male",
    }

    # Hand-written dataset keeps {} when codebook_codes is absent
    de_hw = object.__new__(DataEngineer)
    de_hw.ctx = SimpleNamespace(output_dir=str(tmp_path), dataset_name="hsls09_public")
    de_hw._spec = {"outcome": "OUT_SCORE", "predictors": ["ST004D01T"]}
    de_hw._registry = {**reg_gen, "name": "hsls09_public"}
    de_hw._extraction = SimpleNamespace(path=str(csv_p), columns=["ST004D01T", "OUT_SCORE"])
    assert de_hw._value_label_report()["ST004D01T"]["registry_codebook_codes"] == {}
