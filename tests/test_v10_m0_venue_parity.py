"""Tests for QMARS v10.0.0 Milestone M0: `venue_norms_v10.yaml` & `VenueParityComparator`."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.research.venue_parity import (
    STAGE_DGP_OR_CODE,
    STAGE_DISCOVERY_BIB,
    STAGE_DISPLAY_GRAPHICS,
    STAGE_FORMAT_GOVERNANCE,
    STAGE_PROSE_SYNTHESIS,
    STAGE_THEORY_MATH,
    VenueParityComparator,
    find_math_escaping_corruptions,
    load_venue_norms_v10,
    render_venue_comparison_markdown,
)
from src.venues import available_venues

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_venue_norms_v10_pure_ascii_and_covers_all_registered_venues() -> None:
    norms_path = REPO_ROOT / "data_registry" / "venue_norms_v10.yaml"
    assert norms_path.is_file(), "data_registry/venue_norms_v10.yaml must exist"
    raw_bytes = norms_path.read_bytes()
    # Strict 7-bit ASCII rule across data_registry
    raw_bytes.decode("ascii")

    payload = load_venue_norms_v10(norms_path)
    assert payload.get("schema_version") == "v10-venue-norms/1"
    venues_map = payload.get("venues") or {}

    for vname in available_venues(REPO_ROOT / "data_registry" / "venues"):
        assert vname in venues_map, f"Missing norms for registered venue {vname}"
        entry = venues_map[vname]
        assert entry["body_words"]["median"] >= 3500
        assert entry["refs"]["p25"] >= 15.0
        assert "rigor_contract" in entry
        assert "allowed_domains" in entry["rigor_contract"]

    # Empirical local PDF anchors must match real Psychometrika, JEBS, MBR, AERA_OPEN medians
    assert venues_map["PSYCHOMETRIKA"]["source_type"] == "empirical_local_pdf_corpus"
    assert venues_map["PSYCHOMETRIKA"]["refs"]["median"] >= 45.0
    assert venues_map["JEBS"]["body_words"]["median"] >= 7500
    assert venues_map["MBR"]["refs"]["median"] >= 45.0
    assert venues_map["AERA_OPEN"]["body_words"]["median"] >= 9500


def test_find_math_escaping_corruptions_catches_m3_bug_and_allows_valid_math() -> None:
    corrupted = (
        r"\begin{equation}" "\n"
        r"\text{iATE} = \frac{1}{N\_{\text{pop}}}\sum\_{i=1}^{N\_{\text{pop}}} \mathbb{E}[Y\_i(1) - Y\_i(0)]" "\n"
        r"\end{equation}"
    )
    hits = find_math_escaping_corruptions(corrupted)
    assert len(hits) == 1
    assert r"\_" in hits[0]

    clean = (
        r"Outside math we allow \texttt{var\_name} and escaped \_ text, "
        r"while inside math $\beta_{1,g} = \sum_{i=1}^{N_{\text{pop}}} Y_i(1)$ is clean."
    )
    assert find_math_escaping_corruptions(clean) == []


def test_venue_parity_comparator_catches_planted_v8_v9_defect_classes(tmp_path: Path) -> None:
    """Synthetic fixture mirroring V8/V9 failure modes (M1/M2/M3/B1) must trigger exact stage owners."""
    rdir = tmp_path / "flawed_sim_study"
    (rdir / "tables").mkdir(parents=True)
    (rdir / "figures").mkdir()

    # Orphaned V9 M4 artifacts on disk
    (rdir / "tables" / "sim_tab1_performance.tex").write_text(
        r"\begin{table}\caption{Perf}\begin{tabular}{ll}Arm A FE Crve Iate & ESS_Round_6_2012\\\end{tabular}\end{table}",
        encoding="utf-8",
    )
    (rdir / "tables" / "sim_tab_a1_full_grid.tex").write_text(
        r"\begin{table}\caption{Orphan}\begin{tabular}{l}1\\\end{tabular}\end{table}",
        encoding="utf-8",
    )
    (rdir / "figures" / "sim_fig1_performance.pdf").write_bytes(b"%PDF-1.4\n%%EOF\n")
    (rdir / "figures" / "sim_fig3_archetype.pdf").write_bytes(b"%PDF-1.4\n%%EOF\n")

    # Over-length 270w abstract, bare article class, debug date, missing theory section,
    # uncited DuMouchel & Croon, corrupted math \_, phantom appendix, unrealized crossover grid,
    # EDM-ARS body leak, -0.0000 and 0.000 non-converged replications
    long_abs = " ".join(["informative"] * 265) + " mean difference was -0.0000."
    tex = f"""\\documentclass[11pt]{{article}}
\\title{{Test}}
\\date{{Target Venue: Statistics in Medicine | Frozen ADEMP Digest: abcdef}}
\\begin{{document}}
\\begin{{abstract}}
{long_abs}
\\end{{abstract}}
\\section{{Introduction and Motivating Application}}
We compare Croon correction and DuMouchel pretest \\citep{{morris2019ademp,boulesteix2013neutral,siepe2024prereg,pawel2024qrp}}.
\\[
\\beta\\_1 = \\sum\\_i x\\_i
\\]
\\section{{Simulation Study Design}}
This study was conducted using EDM-ARS, an automated educational data mining research system.
Arm C is accompanied by a random-forest learner in a sensitivity appendix.
Because the grid was not realized, no crossover can be assessed from this cell.
\\section{{Simulation Study Results}}
Executed with 0.000 non-converged replications in total.
\\input{{tables/sim_tab1_performance.tex}}
\\begin{{figure}}\\includegraphics{{figures/sim_fig1_performance.pdf}}\\end{{figure}}
\\section{{Empirical Data Illustration}}
Applied to ESS.
\\section{{Discussion and Practical Recommendations}}
Guidance.
\\end{{document}}
"""
    (rdir / "paper.tex").write_text(tex, encoding="utf-8")
    (rdir / "references.bib").write_text(
        "@article{morris2019ademp, author={Morris, Tim}, year={2019}}\n"
        "@article{boulesteix2013neutral, author={Boulesteix, Anne}, year={2013}}\n"
        "@article{siepe2024prereg, author={Siepe, Bjorn}, year={2024}}\n"
        "@article{pawel2024qrp, author={Pawel, Samuel}, year={2024}}\n",
        encoding="utf-8",
    )
    (rdir / "frozen_protocol.json").write_text(
        json.dumps({"target_venue": "STATISTICS_IN_MEDICINE", "protocol": {"gap_type": "assumption_relaxation"}}),
        encoding="utf-8",
    )
    (rdir / "results.json").write_text(
        json.dumps(
            {
                "replications_executed": 250,
                "target_replications": 1900,
                "simulation_cells": {f"c{i}": {} for i in range(5)},
                "empirical_illustration": {"dataset_id": "ESS_Round_6_2012", "outcome_variable": "trstprl"},
            }
        ),
        encoding="utf-8",
    )

    comp = VenueParityComparator()
    rep = comp.evaluate(rdir, write_report=True)
    assert not rep.passed
    assert (rdir / "venue_parity_report.json").is_file()
    codes = {f.code for f in rep.findings}

    expected_codes = {
        "ABSTRACT_EXCEEDS_PORTAL_MAX",
        "BODY_WORDS_BELOW_VENUE_MIN",
        "MISSING_DEDICATED_THEORY_MODEL_SECTION",
        "CITATION_STARVATION_BELOW_VENUE_FLOOR",
        "MISSING_SEMINAL_METHOD_CITATIONS",
        "DISPLAY_EQUATIONS_BELOW_VENUE_FLOOR",
        "LATEX_MATH_MODE_ESCAPED_UNDERSCORE_CORRUPTION",
        "MISSING_KEYWORDS_BLOCK",
        "DEBUG_METADATA_IN_DATE_HEADER",
        "LEGACY_EDM_ARS_BODY_BOILERPLATE_LEAK",
        "ORPHANED_DISPLAY_ARTIFACTS_ON_DISK",
        "PHANTOM_APPENDIX_PROMISED_IN_PROSE",
        "UNEXECUTED_SENSITIVITY_OR_COLLAPSED_DGP_SHIPPED",
        "FACTORIAL_GRID_TOO_SMALL_OFAT",
        "REPLICATIONS_BELOW_FROZEN_TARGET",
        "OFF_DOMAIN_EMPIRICAL_DATASET_FOR_VENUE",
        "DISALLOWED_OUTCOME_FOR_VENUE_SCOPE",
        "PIDGIN_SNAKE_CASE_TITLE_LABELS_IN_DISPLAYS",
        "RAW_CODE_IDENTIFIERS_IN_TABLES",
        "SIGNED_NEGATIVE_ZERO_IN_PROSE",
        "INTEGER_COUNT_PRINTED_AS_DECIMAL",
    }
    missing = expected_codes - codes
    assert not missing, f"Expected parity codes did not fire: {missing}"

    # Verify stage-owner routing covers every upstream module class
    for st in (
        STAGE_DISCOVERY_BIB,
        STAGE_DGP_OR_CODE,
        STAGE_THEORY_MATH,
        STAGE_DISPLAY_GRAPHICS,
        STAGE_PROSE_SYNTHESIS,
        STAGE_FORMAT_GOVERNANCE,
    ):
        assert st in rep.stage_routing_plan


def test_venue_parity_comparator_passes_compliant_venue_native_bundle(tmp_path: Path) -> None:
    """A full-length, well-cited, math-rich, clean-labeled bundle passes with 0 errors."""
    rdir = tmp_path / "compliant_jebs"
    (rdir / "tables").mkdir(parents=True)
    (rdir / "figures").mkdir()
    (rdir / "replication_package").mkdir()
    (rdir / "replication_package" / "README.md").write_text("# Replication Package\n", encoding="utf-8")

    for idx in (1, 2, 3):
        (rdir / "tables" / f"tab{idx}.tex").write_text(
            f"\\begin{{table}}\\caption{{Clean Table {idx}}}\\begin{{tabular}}{{ll}}FE-CR2 & 0.125\\\\\\end{{tabular}}\\end{{table}}",
            encoding="utf-8",
        )
        (rdir / "figures" / f"fig{idx}.pdf").write_bytes(b"%PDF-1.4\n%%EOF\n")

    cite_keys = [f"ref{i:02d}" for i in range(42)]
    bib_lines = [
        f"@article{{{k}, author={{Author{i}, Jane}}, title={{Study {i}}}, journal={{JEBS}}, year={{{1995 + (i % 30)}}}}}"
        for i, k in enumerate(cite_keys)
    ]
    bib_lines.append("@article{bell2002bias, author={Bell, Robert and McCaffrey, Daniel}, year={2002}}")
    cite_keys.append("bell2002bias")
    (rdir / "references.bib").write_text("\n".join(bib_lines) + "\n", encoding="utf-8")

    prose_chunk = " ".join(["Multilevel randomized trials require careful variance estimation across heterogeneous school clusters."] * 125)
    eq_block = "\n".join(
        [f"\\begin{{equation}}\\hat{{\\tau}}_{{{k}}} = \\frac{{1}}{{J}}\\sum_{{j=1}}^{{J}} Y_{{jk}}\\end{{equation}}" for k in range(1, 7)]
    )
    cites_str = ", ".join(cite_keys)
    tex = f"""\\documentclass[man,floatsintext,longtable]{{apa7}}
\\title{{Compliant Multilevel Causal Inference Study}}
\\keywords{{multilevel causal inference, CR2 variance, cluster randomized trials}}
\\abstract{{We evaluate cluster-robust estimators across twenty-four crossed factorial regimes with Bell-McCaffrey CR2 variance estimation and apply them to Tennessee Project STAR achievement records within school-by-grade blocks.}}
\\begin{{document}}
\\section{{Introduction and Motivating Problem}}
{prose_chunk} \\parencite{{{cites_str}}}.
\\section{{Statistical Model Estimands and Assumptions}}
{prose_chunk}
{eq_block}
\\section{{Simulation Design}}
{prose_chunk}
\\section{{Simulation Results}}
{prose_chunk}
\\input{{tables/tab1.tex}}
\\begin{{figure}}\\includegraphics{{figures/fig1.pdf}}\\end{{figure}}
\\begin{{figure}}\\includegraphics{{figures/fig2.pdf}}\\end{{figure}}
\\section{{Empirical Illustration on Complex Behavioral Data}}
{prose_chunk}
\\input{{tables/tab2.tex}}
\\begin{{figure}}\\includegraphics{{figures/fig3.pdf}}\\end{{figure}}
\\section{{Discussion and Practical Guidance}}
{prose_chunk}
\\appendix
\\section{{Full Factorial Grid}}
\\input{{tables/tab3.tex}}
\\end{{document}}
"""
    (rdir / "paper.tex").write_text(tex, encoding="utf-8")
    (rdir / "frozen_protocol.json").write_text(json.dumps({"target_venue": "JEBS"}), encoding="utf-8")
    (rdir / "results.json").write_text(
        json.dumps(
            {
                "replications_executed": 1900,
                "target_replications": 1900,
                "simulation_cells": {f"cell_{i:02d}": {} for i in range(24)},
                "empirical_illustration": {"dataset_id": "Project_STAR", "outcome_variable": "math_scale_score"},
            }
        ),
        encoding="utf-8",
    )

    comp = VenueParityComparator()
    rep = comp.evaluate(rdir)
    assert rep.passed, f"Expected compliant bundle to pass, got findings: {rep.findings}"
    md = render_venue_comparison_markdown([rep])
    assert "PASS" in md


@pytest.mark.skipif(
    not (REPO_ROOT / "output" / "v9_m6_certification").is_dir(),
    reason="Local V9 M6 certification artifacts not present in clean checkout",
)
def test_retroactive_audit_on_real_v8_and_v9_outputs_reproduces_editorial_findings() -> None:
    comp = VenueParityComparator()
    m1_dir = (
        REPO_ROOT
        / "output/v9_m6_certification/m1_b2_upgrade_jebs/candidates/candidate_01_iate_cate_fe_eb_aipw_star"
    )
    m2_dir = (
        REPO_ROOT
        / "output/v9_m6_certification/m2_relaxation_ess_sim/candidates/candidate_01_informativeness_gated_estimator_selection"
    )
    m3_dir = REPO_ROOT / "output/v9_m6_certification/m3_spawned_from_e1/candidates/candidate_01_spawned"
    e1_dir = REPO_ROOT / "output/v9_m6_certification/e1_causal_hsls"

    r_m1 = comp.evaluate(m1_dir, venue="JEBS")
    assert not r_m1.passed
    m1_codes = {f.code for f in r_m1.findings}
    assert "ABSTRACT_EXCEEDS_PORTAL_MAX" in m1_codes
    assert "ORPHANED_DISPLAY_ARTIFACTS_ON_DISK" in m1_codes
    assert "SIGNED_NEGATIVE_ZERO_IN_PROSE" in m1_codes

    r_m2 = comp.evaluate(m2_dir, venue="STATISTICS_IN_MEDICINE")
    m2_codes = {f.code for f in r_m2.findings}
    assert "OFF_DOMAIN_EMPIRICAL_DATASET_FOR_VENUE" in m2_codes
    assert "UNEXECUTED_SENSITIVITY_OR_COLLAPSED_DGP_SHIPPED" in m2_codes

    r_m3 = comp.evaluate(m3_dir, venue="PSYCHOLOGICAL_METHODS")
    m3_codes = {f.code for f in r_m3.findings}
    assert "LATEX_MATH_MODE_ESCAPED_UNDERSCORE_CORRUPTION" in m3_codes
    assert "REPLICATIONS_BELOW_FROZEN_TARGET" in m3_codes
    assert "CITATION_STARVATION_BELOW_VENUE_FLOOR" in m3_codes

    r_e1 = comp.evaluate(e1_dir, venue="AERA_OPEN", track="empirical")
    e1_codes = {f.code for f in r_e1.findings}
    assert "ABSTRACT_EXCEEDS_PORTAL_MAX" in e1_codes
    assert "SELF_CONTRADICTORY_PATCH_SCAR_IN_PROSE" in e1_codes
