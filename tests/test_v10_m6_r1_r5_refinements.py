"""Milestone M6 Cycle-1 Post-Pilot Refinements (`R1`--`R5`) Unit & Integration Tests (`$0` API spend).

Covers all five editorial residual items documented in `CYCLE1_LIMITATIONS.md`:
- `R1`: `src/assembler.py` + `src/finalize.py` thread `config['paper']['authors']` (and front-matter
  `\\authorsnames{...}`) into `apa7` title-page `%%PLACEHOLDER:AUTHORS%%`, defaulting to `"EDM-ARS"`
  when unconfigured so legacy tests remain 100% unchanged.
- `R2`: `src/research/methodology_claims.py` emits `CLM_PRACTICAL_NEGLIGIBLE_VS_PAIRED_WIN` whenever
  `exceeds_2mcse == True` and `abs_diff < 0.003` (3-decimal rounded near-equality under correlated
  replications) and uses paired `2xMCSE` thresholds inside `CLM_METH_NON_WIN_BOUNDARY` so pairs are
  never mislabeled as statistical ties.
- `R3`: `templates/paper_template_quant_journal.tex` and `templates/paper_template_research_note.tex`
  load `\\usepackage{cmap}` + `\\usepackage{lmodern}` so `pypdf` extracts `fi`/`ff` ligatures cleanly
  (`"effects"`, `"finite"`, `"identification"`), and `audit_methodology_prose_deterministically`
  flags first-person singular pronoun shifts (`"I evaluate..."`).
- `R4`: `execute_declared_empirical_sensitivities` computes side-by-side `complete_case_primary`,
  `missing_indicator_specification`, `multiple_imputation_rubin` (`M=5` Barnard-Rubin), and
  `overlap_trimmed_aipw`; `ensure_empirical_sensitivity_appendix` renders all four rows and sample-size
  reconciliation notes; and `data_registry/venues/aera_open.yaml` raises `Prior Literature` (`2000`) +
  `Conceptual Framework` (`1400`) by `+1,500` words (`body_words_target = 11000`).
- `R5`: `prune_methodology_audit_records` + `build_pdf_audit_prompt` keep 24-36 cell crossed-factorial
  falsifier payloads strictly `< 100k` tokens (`< 240k` chars) with static records placed first for
  Anthropic prefix caching while preserving 100% of `simulation_cells`, `empirical_illustration`,
  baseline contrasts, and every `named_contrasts` entry cited in `paper.tex`.
"""
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from qmars.venue_loop import ensure_empirical_sensitivity_appendix
from src.assembler import reassemble_paper, resolve_author_byline
from src.empirical_causal_designs import execute_declared_empirical_sensitivities
from src.pdf_falsifier_repair import (
    build_pdf_audit_prompt,
    prune_methodology_audit_records,
)
from src.research.methodology_claims import (
    audit_methodology_prose_deterministically,
    compile_methodology_claim_cards,
)
from src.venues import load_venue

REPO_ROOT = Path(__file__).resolve().parents[1]
PDFLATEX_BIN = shutil.which("pdflatex") or (
    "/Library/TeX/texbin/pdflatex" if Path("/Library/TeX/texbin/pdflatex").is_file() else None
)


def test_r1_assembler_threads_configured_authors_and_preserves_edm_ars_default(tmp_path: Path) -> None:
    template = (REPO_ROOT / "templates" / "paper_template_journal.tex").read_text(encoding="utf-8")
    sample_tex = (
        "\\documentclass[man]{apa7}\n"
        "\\title{Dual Enrollment and Postsecondary Persistence in HSLS:09}\n"
        "\\shorttitle{Dual Enrollment Persistence}\n"
        "\\authorsnames{QMARS}\n"
        "\\abstract{Short empirical abstract.}\n"
        "\\keywords{causal inference, HSLS:09}\n"
        "\\begin{document}\n"
        "\\maketitle\n"
        "\\section{Introduction}\n"
        "Substantive introduction paragraph.\n"
        "\\end{document}\n"
    )

    # 1. Explicit config['paper']['authors'] = ['QMARS'] overrides placeholder cleanly
    assembled_cfg, _ = reassemble_paper(
        template=template,
        paper_tex=sample_tex,
        results={},
        output_dir=str(tmp_path),
        authors=["QMARS"],
    )
    assert "\\authorsnames{QMARS}" in assembled_cfg
    assert "\\authorsnames{EDM-ARS}" not in assembled_cfg

    # 2. Front-matter \authorsnames{QMARS} is preserved when authors=None
    assembled_front, _ = reassemble_paper(
        template=template,
        paper_tex=sample_tex,
        results={},
        output_dir=str(tmp_path),
    )
    assert "\\authorsnames{QMARS}" in assembled_front

    # 3. Unconfigured / blank authors with unfilled template defaults to EDM-ARS
    unfilled_tex = sample_tex.replace("\\authorsnames{QMARS}", "\\authorsnames{%%PLACEHOLDER:AUTHORS%%}")
    assembled_def, _ = reassemble_paper(
        template=template,
        paper_tex=unfilled_tex,
        results={},
        output_dir=str(tmp_path),
    )
    assert "\\authorsnames{EDM-ARS}" in assembled_def
    assert resolve_author_byline(None) == "EDM-ARS"
    assert resolve_author_byline([]) == "EDM-ARS"
    assert resolve_author_byline(["QMARS"]) == "QMARS"


def test_r2_practical_negligible_vs_paired_win_claim_card_and_non_win_boundary() -> None:
    res = {
        "replications_executed": 1900,
        "target_replications": 1900,
        "methods": ["arm_a_ols", "arm_d_aipw"],
        "simulation_cells": {
            "ics0_k40_n20": {
                "arm_a_ols": {"rmse": 0.0601, "rmse_mcse": 0.0010, "abs_bias": 0.0012, "coverage": 0.949, "empirical_se": 0.060},
                "arm_d_aipw": {"rmse": 0.0588, "rmse_mcse": 0.0010, "abs_bias": 0.0009, "coverage": 0.951, "empirical_se": 0.059},
            }
        },
        "named_contrasts": {
            "ics0_k40_n20": {
                "arm_a_ols_vs_arm_d_aipw": {
                    "rmse": {
                        "method_a": "arm_a_ols",
                        "method_b": "arm_d_aipw",
                        "abs_diff": 0.0013,
                        "threshold_2mcse": 0.00059,
                        "exceeds_2mcse": True,
                        "winner": "arm_d_aipw",
                    }
                }
            }
        },
    }
    cards = compile_methodology_claim_cards(spec={}, dr={}, res=res, val_index={})
    by_id = {c["claim_id"]: c for c in cards}

    assert "CLM_PRACTICAL_NEGLIGIBLE_VS_PAIRED_WIN" in by_id
    prac_card = by_id["CLM_PRACTICAL_NEGLIGIBLE_VS_PAIRED_WIN"]
    assert prac_card["computed_facts"]["n_contrasts"] == 1
    assert any("NEVER summarize" in p for p in prac_card["explicit_prohibitions"])

    # Verify CLM_METH_NON_WIN_BOUNDARY does NOT mislabel the paired win as a tie
    non_win = by_id["CLM_METH_NON_WIN_BOUNDARY"]
    joined = " ".join(non_win["computed_facts"]["empirical_non_win_cells"])
    assert "NOT a tie" in joined
    assert "outperforms or ties" not in joined


@pytest.mark.skipif(PDFLATEX_BIN is None, reason="pdflatex not installed")
def test_r3_quant_template_cmap_lmodern_ligatures_and_singular_pronoun_audit(tmp_path: Path) -> None:
    from pypdf import PdfReader

    quant_tpl = (REPO_ROOT / "templates" / "paper_template_quant_journal.tex").read_text(encoding="utf-8")
    note_tpl = (REPO_ROOT / "templates" / "paper_template_research_note.tex").read_text(encoding="utf-8")
    assert "\\usepackage{cmap}" in quant_tpl and "\\usepackage{lmodern}" in quant_tpl
    assert "\\usepackage{cmap}" in note_tpl and "\\usepackage{lmodern}" in note_tpl

    (tmp_path / "numbers.tex").write_text("\\newcommand{\\val}[1]{#1}\n", encoding="utf-8")
    filled = (
        quant_tpl.replace("%%PLACEHOLDER:TITLE%%", "Finite-Sample Effects and Identification Efficiency")
        .replace("%%PLACEHOLDER:ABSTRACT%%", "We evaluate finite-sample effects and cluster identification.")
        .replace("%%PLACEHOLDER:KEYWORDS%%", "efficiency, finite-sample effects")
        .replace(
            "%%PLACEHOLDER:BODY%%",
            "\\section{Introduction}\nWe examine finite-sample effects, specification efficiency, and cluster identification.\n",
        )
        .replace("%%PLACEHOLDER:APPENDIX%%", "")
        .replace("\\bibliography{references}", "")
    )
    (tmp_path / "paper.tex").write_text(filled, encoding="utf-8")
    proc = subprocess.run(
        [str(PDFLATEX_BIN), "-interaction=nonstopmode", "paper.tex"],
        cwd=str(tmp_path),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0 and (tmp_path / "paper.pdf").is_file(), proc.stdout[-800:]
    extracted = "\n".join((p.extract_text() or "") for p in PdfReader(str(tmp_path / "paper.pdf")).pages)
    for word in ("effects", "finite", "efficiency", "identification"):
        assert word in extracted.lower(), f"Ligature word {word!r} corrupted in pypdf extraction: {extracted!r}"

    # Verify deterministic singular-voice check catches "I evaluate" / "I recommend"
    voice_findings = audit_methodology_prose_deterministically(
        rendered_text="In Section 4, I evaluate four competing estimators across 28 crossed cells. Accordingly, I recommend Mundlak REML.",
        results_obj={"replications_executed": 1900, "target_replications": 1900, "simulation_cells": {}},
        spec_obj={},
    )
    assert len(voice_findings) >= 2
    assert all("plural academic voice" in f["why"] for f in voice_findings)


def test_r4_side_by_side_sample_size_reconciliation_and_aera_open_budget(tmp_path: Path) -> None:
    # 1. Verify AERA Open profile raises Prior Literature + Conceptual Framework by +1,500 words (pure ASCII)
    aera_yaml_bytes = (REPO_ROOT / "data_registry" / "venues" / "aera_open.yaml").read_bytes()
    aera_yaml_bytes.decode("ascii")
    prof = load_venue("AERA_OPEN")
    sec_budgets = {s.section: s.words for s in prof.structure}
    assert sec_budgets["Prior Literature"] == 2000
    assert sec_budgets["Conceptual Framework"] == 1400
    assert sum(sec_budgets.values()) == 12000
    assert prof.length["body_words_target"] == 11000

    # 2. Verify side-by-side strict complete-case, missing-indicator, and M=5 Barnard-Rubin MI rows
    rng = np.random.default_rng(202612)
    n = 260
    x1 = rng.normal(0.0, 1.0, size=n)
    x2 = rng.choice(["Low", "High", "Missing"], size=n, p=[0.42, 0.43, 0.15])
    d = rng.binomial(1, 0.5, size=n).astype(float)
    y = 0.25 + 0.08 * d + 0.15 * x1 + rng.normal(0.0, 0.4, size=n)
    x1_with_miss = x1.copy()
    x1_with_miss[:25] = np.nan
    df_raw = pd.DataFrame(
        {
            "Y": y,
            "T": d,
            "x_cont": x1_with_miss,
            "x_cat": x2,
            "school_id": np.repeat(np.arange(26), 10),
            "W1STUDENT": rng.uniform(0.7, 1.4, size=n),
        }
    )
    sens = execute_declared_empirical_sensitivities(
        df_raw,
        outcome_col="Y",
        treatment_col="T",
        covariate_cols=["x_cont", "x_cat"],
        cluster_col="school_id",
        weight_col="W1STUDENT",
        m_imputations=5,
        output_path=tmp_path / "sensitivity_results.json",
    )
    assert sens["complete_case_primary"]["n_obs"] < sens["multiple_imputation_rubin"]["n_obs"]
    assert sens["missing_indicator_specification"]["n_obs"] == n
    assert sens["missing_indicator_specification"]["n_missing_covariate_rows_retained"] > 0
    assert sens["multiple_imputation_rubin"]["n_missing_cells_imputed"] > 0

    # 3. Verify Appendix Table A1 renders all 4 rows and sample-size reconciliation note
    num_lines = ["\\newcommand{\\val}[1]{0.05}"]
    for sub_k, sub_v in sens.items():
        if isinstance(sub_v, dict):
            for leaf_k, leaf_v in sub_v.items():
                if isinstance(leaf_v, (int, float)):
                    num_lines.append(f"% results.v10_sensitivity_battery.{sub_k}.{leaf_k} = {leaf_v}")
    (tmp_path / "numbers.tex").write_text("\n".join(num_lines) + "\n", encoding="utf-8")
    (tmp_path / "paper.tex").write_text(
        "\\documentclass{article}\n\\begin{document}\n\\section{Results}\nMain results.\n\\printbibliography\n\\end{document}\n",
        encoding="utf-8",
    )
    wired = ensure_empirical_sensitivity_appendix(tmp_path, compile_pdf=False)
    assert wired is True
    tab_a1 = (tmp_path / "tables" / "cau_tab_a1_sensitivity.tex").read_text(encoding="utf-8")
    assert "Strict Complete-Case Baseline Regression" in tab_a1
    assert "Missing-Indicator Covariate Specification" in tab_a1
    assert "Covariate Multiple Imputation ($M=5$, Barnard--Rubin)" in tab_a1
    assert "Overlap-Trimmed Doubly Robust AIPW" in tab_a1
    assert "Sample-size transitions across rows reflect missing-data handling" in tab_a1


def test_r5_methodology_falsifier_pruning_stays_under_100k_tokens_and_prefix_caches(tmp_path: Path) -> None:
    # Construct a realistic 28-scenario x 4-arm = 112-cell methodological run with full contrasts
    arms = ["arm_a_site_fe", "arm_b_reml", "arm_c_mundlak", "arm_d_aipw"]
    sim_cells = {}
    named_contrasts = {}
    paired_contrasts = {}
    pairwise_comparisons = []
    facts = []

    for idx in range(28):
        sc = f"ics{idx % 3}_k{40 + 20 * (idx % 3)}_n{20 + 10 * (idx % 3)}_s{idx}"
        sim_cells[sc] = {
            a: {
                "true_estimand": 0.20,
                "mean_estimate": 0.201,
                "bias": 0.001,
                "abs_bias": 0.001,
                "bias_mcse": 0.0005,
                "rmse": 0.058 + 0.001 * idx,
                "rmse_mcse": 0.0007,
                "empirical_se": 0.057,
                "model_se_mean": 0.056,
                "coverage": 0.948,
                "coverage_mcse": 0.005,
                "convergence_rate": 1.0,
            }
            for a in arms
        }
        for a in arms:
            facts.append({"id": f"results.simulation_cells.{sc}.{a}.rmse", "value": 0.058, "rendered": "0.058"})

        named_contrasts[sc] = {}
        paired_contrasts[sc] = {"contrasts": []}
        for i in range(len(arms)):
            for j in range(i + 1, len(arms)):
                pk = f"{arms[i]}_vs_{arms[j]}"
                named_contrasts[sc][pk] = {
                    m_name: {
                        "method_a": arms[i],
                        "method_b": arms[j],
                        "diff_a_minus_b": 0.002,
                        "abs_diff": 0.002,
                        "mcse_of_diff": 0.0004,
                        "threshold_2mcse": 0.0008,
                        "exceeds_2mcse": True,
                        "winner": arms[i],
                    }
                    for m_name in ("rmse", "abs_bias", "coverage")
                }
                paired_contrasts[sc]["contrasts"].append(
                    {"method_a": arms[i], "method_b": arms[j], "delta_rmse": 0.002, "mcse_delta_rmse": 0.0004}
                )
                for m_name in ("rmse", "abs_bias", "coverage"):
                    pairwise_comparisons.append(
                        {
                            "dgp_id": sc,
                            "metric": m_name,
                            "method_a": arms[i],
                            "method_b": arms[j],
                            "difference_a_minus_b": 0.002,
                            "threshold_2mcse": 0.0008,
                            "exceeds_2mcse": True,
                        }
                    )
                    facts.append(
                        {"id": f"results.named_contrasts.{sc}.{pk}.{m_name}.abs_diff", "value": 0.002, "rendered": "0.002"}
                    )
                    facts.append(
                        {"id": f"results.paired_contrasts.{sc}.{i}_{j}.delta_{m_name}", "value": 0.002, "rendered": "0.002"}
                    )
                    facts.append(
                        {"id": f"results.pairwise_comparisons.{len(pairwise_comparisons) - 1}.difference_a_minus_b", "value": 0.002, "rendered": "0.002"}
                    )

    cited_sc = list(sim_cells.keys())[17]
    cited_pair = "arm_a_site_fe_vs_arm_c_mundlak"
    (tmp_path / "paper.tex").write_text(
        f"In scenario {cited_sc}, \\val{{results.named_contrasts.{cited_sc}.{cited_pair}.rmse.abs_diff}} exceeds "
        f"\\val{{results.named_contrasts.{cited_sc}.{cited_pair}.rmse.threshold_2mcse}}.\n",
        encoding="utf-8",
    )
    results = {
        "schema_version": "v10/1",
        "replications_executed": 1900,
        "target_replications": 1900,
        "methods": arms,
        "simulation_cells": sim_cells,
        "empirical_illustration": {"dataset_id": "project_star", "analytic_n": 4375},
        "named_contrasts": named_contrasts,
        "paired_contrasts": paired_contrasts,
        "pairwise_comparisons": pairwise_comparisons,
    }
    fact_sheet = {"schema": "phase1j-fact-sheet/1", "n_facts": len(facts), "facts": facts}
    (tmp_path / "results.json").write_text(json.dumps(results), encoding="utf-8")
    (tmp_path / "data_report.json").write_text(json.dumps({"empirical_analytic_n": 4375}), encoding="utf-8")
    (tmp_path / "fact_sheet.json").write_text(json.dumps(fact_sheet), encoding="utf-8")
    # Create minimal valid 1-page PDF stub for build_pdf_audit_prompt via real M_C1 PDF if present or pypdf writer
    from pypdf import PdfWriter

    pw = PdfWriter()
    pw.add_blank_page(width=612, height=792)
    with open(tmp_path / "paper.pdf", "wb") as fh:
        pw.write(fh)

    pruned_res, pruned_fs = prune_methodology_audit_records(tmp_path, results, fact_sheet)
    assert len(pruned_res["simulation_cells"]) == 28
    assert pruned_res["empirical_illustration"]["analytic_n"] == 4375
    assert "paired_contrasts" not in pruned_res
    assert "pairwise_comparisons" not in pruned_res
    # Baseline scenario (index 0) + cited scenario (index 17) are preserved; unreferenced scenarios pruned
    first_sc = next(iter(sim_cells.keys()))
    assert first_sc in pruned_res["named_contrasts"]
    assert cited_sc in pruned_res["named_contrasts"]
    assert cited_pair in pruned_res["named_contrasts"][cited_sc]
    assert len(pruned_res["named_contrasts"]) == 2
    assert pruned_fs is not None and pruned_fs["n_facts"] < len(facts) // 3

    built = build_pdf_audit_prompt(tmp_path)
    # 240,000 chars ~ 60k-70k tokens, guaranteeing < 100k total prompt tokens with native PDF attached
    assert built["records_chars"] < 200_000, f"Expected <200k records_chars, got {built['records_chars']}"
    # Static records prefix sits BEFORE dynamic extracted PDF text for Anthropic prefix caching
    assert built["prompt"].index("Run records (JSON):") < built["prompt"].index("=== MANUSCRIPT PDF TEXT (EXTRACTED BY PAGE) ===")
