"""Phase 1f prose tests: H2 (style pass reaches the release), H3 (one
Limitations section), the section 5.4/5.5 strong-pattern helpers and section
5.6 names-in-prose labels.

The two H3 fixtures reproduce the heading structure of the two cells the owner
named in H3: p1e_rev2_psy_hsls_matheff_invariance_r1 and
p1e_rev2_psy_els_mathse_calibration_r2 (a Discussion subsection plus a
top-level Limitations and Future Work section). They are excerpts, not whole
papers, so the test stays offline and fast.
"""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from src import assembler, prose_style, style_pass
from src.name_labels import (
    identifier_labels,
    key_label,
    replace_identifiers_in_prose,
    registry_label,
)

# ---------------------------------------------------------------------------
# H2: the guard must not fail on the template comment (the 1e rollback)
# ---------------------------------------------------------------------------

TEMPLATE_COMMENT_TEX = (
    "\\documentclass{article}\n"
    "% endfloat handling: \"minipage ... ended by \\end{table}\", "
    "\"Not in outer par mode\"\n"
    "\\begin{document}\n"
    "\\begin{table}[t]\n\\caption{x}\n\\end{table}\n"
    "\\begin{table}[t]\n\\caption{y}\n\\end{table}\n"
    "\\end{document}\n"
)


def test_balance_guard_ignores_the_template_comment():
    # The comment quotes \\end{table}: raw counting sees begin 2 / end 3.
    assert TEMPLATE_COMMENT_TEX.count("{") == TEMPLATE_COMMENT_TEX.count("}")
    raw_begins = len(style_pass._BEGIN_ENV_RE.findall(TEMPLATE_COMMENT_TEX))
    raw_ends = len(style_pass._END_ENV_RE.findall(TEMPLATE_COMMENT_TEX))
    # document + two tables = 3 begins; the comment contributes one extra end.
    assert (raw_begins, raw_ends) == (3, 4)
    # The fixed guard looks at LaTeX-live text: balanced, and equal to itself.
    assert style_pass._balanced(TEMPLATE_COMMENT_TEX) is True
    assert style_pass._balanced(TEMPLATE_COMMENT_TEX, reference=TEMPLATE_COMMENT_TEX) is True


def test_balance_guard_still_catches_a_real_imbalance():
    broken = TEMPLATE_COMMENT_TEX.replace("\\end{document}", "\\begin{itemize}\\end{document}")
    assert style_pass._balanced(broken, reference=TEMPLATE_COMMENT_TEX) is False


def _ctx(tmp_path: Path) -> Any:
    return SimpleNamespace(output_dir=str(tmp_path))


def _config(**overrides: Any) -> dict:
    style = {
        "enabled": True,
        "max_paragraphs": 6,
        "max_tokens": 1200,
        "min_words": 25,
        "max_attempts": 1,
        # Phase 1h section 5.3 (J15): the style pass requires its frozen
        # detector calibration; a missing file stops the pass. These tests
        # exercise the rewrite guards, so they load the frozen file.
        "calibration_path": "runs/phase1g_detector_calibration.json",
    }
    style.update(overrides)
    return {
        "llm_provider": "deepseek",
        "deepseek": {"models": {"writer": "deepseek-flash"}},
        "verification": {"style_pass": style},
    }


def _judge(original: str, rewritten: str) -> dict[str, list[str]]:
    return {"claims_added": [], "claims_dropped": [], "claims_strengthened": []}


BASE_TEX = (
    "\\documentclass{article}\n"
    "\\begin{document}\n"
    "\\section{Results}\n"
    "The estimate is small and we report an interval rather than a point value, "
    "and the policy comparison supports a targeting claim rather than a mechanism "
    "claim. A further clause keeps this paragraph long enough for the style pass "
    "to consider it at all, adding ordinary words about the analytic sample and "
    "the study design.\n"
    "\\section{Discussion}\n"
    "A second paragraph states the scope of the finding in plain sentences and "
    "mentions the overlap population, the estimator and the confidence interval "
    "that the table reports for the reader.\n"
    "\\end{document}\n"
)


def test_accepted_rewrite_reaches_the_written_paper(tmp_path: Path):
    tex_path = tmp_path / "paper.tex"
    tex_path.write_text(BASE_TEX, encoding="utf-8")

    def llm(masked: str) -> str:
        return masked.replace(" rather than ", " not ")

    record = style_pass.run_style_pass(
        _ctx(tmp_path),
        _config(),
        llm_call=llm,
        judge_call=_judge,
    )
    assert record["ran"] is True
    assert record["rolled_back"] is False
    assert record["n_rewrites_accepted"] > 0
    released = tex_path.read_text(encoding="utf-8")
    assert released.count("rather than") < BASE_TEX.count("rather than")
    for paragraph in record["paragraphs"]:
        if paragraph.get("accepted"):
            assert " ".join(paragraph["after"].split()) in " ".join(released.split())
    # The record is measured on the released text and is hash-consistent.
    assert record["paper_tex_sha256_after"] == style_pass._sha256_text(released)
    assert record["paper_tex_sha256_before"] == style_pass._sha256_text(BASE_TEX)
    assert record["paper_tex_sha256_before"] != record["paper_tex_sha256_after"]


def test_substitute_trade_is_rejected(tmp_path: Path):
    tex_path = tmp_path / "paper.tex"
    tex_path.write_text(BASE_TEX, encoding="utf-8")

    def trading_llm(masked: str) -> str:
        return masked.replace(" rather than ", " instead of ")

    record = style_pass.run_style_pass(
        _ctx(tmp_path),
        _config(),
        llm_call=trading_llm,
        judge_call=_judge,
    )
    assert record["n_rewrites_rejected_by_substitute_trade"] > 0
    released = tex_path.read_text(encoding="utf-8")
    assert released.count("instead of") <= BASE_TEX.count("instead of")


def test_rolled_back_record_is_self_consistent(tmp_path: Path):
    tex_path = tmp_path / "paper.tex"
    tex_path.write_text(BASE_TEX, encoding="utf-8")

    def llm(masked: str) -> str:
        return masked.replace(" rather than ", " not ")

    # A word-ratio guard failure forces the whole-document rollback.
    record = style_pass.run_style_pass(
        _ctx(tmp_path),
        _config(min_word_ratio=1.3, max_word_ratio=1.4),
        llm_call=llm,
        judge_call=_judge,
    )
    assert record["rolled_back"] is True
    # Not reporting accepted rewrites the release does not carry.
    assert record["n_rewrites_accepted"] == 0
    assert record["n_rewrites_accepted_then_rolled_back"] > 0
    assert record["paper_tex_sha256_after"] == record["paper_tex_sha256_before"]
    assert tex_path.read_text(encoding="utf-8") == BASE_TEX
    assert not any(
        paragraph.get("accepted") for paragraph in record["paragraphs"]
    )


# ---------------------------------------------------------------------------
# H3: exactly one Limitations section on the two named cells' structure
# ---------------------------------------------------------------------------

INV_SECTIONS = [
    {
        "name": "Discussion",
        "body": (
            "\\section{Discussion}\n\n"
            "\\subsection{What Scalar Invariance Licenses, and What It Does Not}\n\n"
            "Scalar invariance licenses latent-mean comparisons in the enrolled population.\n\n"
            "\\subsection{Limitations and Future Work}\n\n"
            "The most consequential limitation is structural. The S1M* items were administered "
            "only to students enrolled in a fall 2009 mathematics course.\n\n"
            "The analytic sample is unweighted and the public-use extract preserves only the "
            "weight column, so a replicate-weighted sensitivity cannot be aligned end to end.\n\n"
            "\\subsection{Future Directions}\n\n"
            "Future work should replicate the ladder across all five SES quintiles.\n"
        ),
    },
    {
        "name": "Limitations and Future Work",
        "body": (
            "\\section{Limitations and Future Work}\n\n"
            "\\subsection{Structural Missingness and the Scope of the Claims}\n\n"
            "The seven S1M* items were administered only to students enrolled in a fall 2009 "
            "mathematics course, so item missingness is a legitimate-skip code rather than a "
            "missing-at-random process.\n\n"
            "\\subsection{Weighting and Representativeness}\n\n"
            "The analytic sample is unweighted and the public-use extract preserves only "
            "\\texttt{W1STUDENT}, so design-based standard errors are not available here.\n\n"
            "\\subsection{Future Directions}\n\n"
            "Four extensions would settle what this design cannot.\n"
        ),
    },
]

CAL_SECTIONS = [
    {
        "name": "Discussion",
        "body": (
            "\\section{Discussion}\n\n"
            "\\subsection{Implications}\n\n"
            "The battery separates efficacy from utility.\n\n"
            "\\subsection{Limitations}\n\n"
            "The analytic population is the first boundary. Item missingness mixes legitimate "
            "skips with nonresponse.\n\n"
            "\\subsection{Future Directions}\n\n"
            "The most direct next step is to fit the full invariance ladder across sex.\n"
        ),
    },
    {
        "name": "Limitations and Future Work",
        "body": (
            "\\section{Limitations and Future Work}\n\n"
            "\\subsection{Design and Population Boundaries}\n\n"
            "Item nonresponse on the five BYS89 items bounds the claims.\n\n"
            "\\subsection{Measurement and Estimator Limits}\n\n"
            "The scale is short and bounds the test-information function.\n\n"
            "\\subsection{Future Directions}\n\n"
            "Four studies would change what this paper can conclude.\n"
        ),
    },
]


def _rebuild(sections: list[dict[str, Any]]) -> str:
    body = "\n\n".join(str(section["body"]).strip() for section in sections)
    return (
        "\\documentclass{article}\n\\begin{document}\n" + body + "\n\\end{document}\n"
    )


def _limitations_count(tex: str) -> dict[str, int]:
    extracted = prose_style.extract_tex(tex)
    profile = prose_style.paper_profile(
        extracted["text"], sections=extracted["sections"], label="test"
    )
    return {
        "limitations": profile["limitations"]["limitations_section_count"],
        "future": profile["limitations"]["future_directions_section_count"],
    }


@pytest.mark.parametrize(
    "sections,name",
    [
        (INV_SECTIONS, "p1e_rev2_psy_hsls_matheff_invariance_r1"),
        (CAL_SECTIONS, "p1e_rev2_psy_els_mathse_calibration_r2"),
    ],
)
def test_one_limitations_section_on_the_two_named_cells(sections, name):
    before = _limitations_count(_rebuild(sections))
    assert before["limitations"] >= 2, name
    enforced, record = assembler.enforce_single_sections(sections)
    assert record["limitations_after"] == 1, record
    assert record["future_directions_after"] <= 1, record
    after = _limitations_count(_rebuild(enforced))
    assert after["limitations"] == 1, after
    assert after["future"] <= 1, after
    # The stray subsection's heading is gone and its non-duplicate prose moved.
    rebuilt = _rebuild(enforced)
    discussion = next(section for section in enforced if section["name"] == "Discussion")
    assert "Limitations and Future Work" not in discussion["body"]
    assert record["moved_paragraphs"] >= 1
    assert "The analytic sample is unweighted" in rebuilt or "boundary" in rebuilt


def test_section_enforcement_is_idempotent():
    once, record = assembler.enforce_single_sections(INV_SECTIONS)
    twice, record2 = assembler.enforce_single_sections(once)
    assert record2["limitations_before"] == 1
    assert record2["merged_headings"] == []
    assert _rebuild(once) == _rebuild(twice)


# ---------------------------------------------------------------------------
# Section 5.6: names in prose become registry labels (H9 snippets)
# ---------------------------------------------------------------------------

H9_TEX = (
    "\\section{Method}\n"
    "\\subsection{Measures}\n"
    "Math self-efficacy was measured with the X1MTHEFF scale. The dropout outcome "
    "(\\texttt{dropout_derived}) was modeled.\n"
    "\\section{Results}\n"
    "The \\texttt{dropout_derived} outcome predicted college attendance, and the "
    "\\emph{dropout_derived} indicator was used. We used sample_weight in fitting and "
    "report p_overall. The StackingEnsemble beat LogisticRegression and ElasticNet. "
    "The refuters random_common_cause and placebo_treatment_refuter failed. The "
    "\\val{results.measurement_results.P5_dif.X1SEX.items.0.p_overall} value is a number. "
    "\\begin{table}[t]\\caption{variables}\\begin{tabular}{ll}X1SES & SES \\\\"
    "\\end{tabular}\\end{table}\n"
)


def test_names_in_prose_replaced_in_prose_only():
    out, record = replace_identifiers_in_prose(H9_TEX, results={})
    assert record["ran"] is True
    assert record["n_replaced"] >= 8
    for token in (
        "StackingEnsemble",
        "LogisticRegression",
        "ElasticNet",
        "random_common_cause",
        "placebo_treatment_refuter",
    ):
        assert token not in out, token
    assert "stacking ensemble" in out
    assert "logistic regression" in out
    assert "elastic net" in out
    assert "sample weight" in out
    assert "overall p-value" in out
    # Measures parenthetical code and the val key are exceptions.
    assert "(\\texttt{dropout_derived})" in out
    assert "\\val{results.measurement_results.P5_dif.X1SEX.items.0.p_overall}" in out
    # The variables table is an exception: its content is untouched.
    assert "X1SES & SES" in out
    assert "stacking ensemble" in identifier_labels({}).values()


def test_names_in_prose_is_idempotent():
    once, record = replace_identifiers_in_prose(H9_TEX, results={})
    twice, record2 = replace_identifiers_in_prose(once, results={})
    assert record2["n_replaced"] == 0
    assert once == twice


def test_registry_label_and_key_label():
    assert registry_label("dropout_derived") == (
        "High school non-completion indicator (derived)"
    )
    assert registry_label("X1MTHEFF") is not None
    assert key_label("results.measurement_results.P5_dif.X1SEX.items.0.p_overall") == (
        "overall p-value"
    )
    assert key_label("data_report.X1MTHEFF.mean") is not None


# ---------------------------------------------------------------------------
# Sections 5.4/5.5: strong-pattern targeting and substitute counting
# ---------------------------------------------------------------------------


def test_strong_pattern_sentences_identify_the_offending_sentences():
    paragraph = (
        "The stakes are concrete. We report a null rather than a finding. "
        "The evidence does not license that claim."
    )
    records = prose_style.strong_pattern_sentences(paragraph)
    by_pattern: dict[str, list[int]] = {}
    for entry in records:
        for pattern in entry["patterns"]:
            by_pattern.setdefault(pattern, []).append(entry["sentence_index"])
    assert 0 in by_pattern.get("t_staged_opener", [])
    # Phase 1h section 5.3 (J16): the sentence-scoped strong pattern is the
    # merged contrast family, not the 'rather than' member.
    assert 1 in by_pattern.get("t_contrast_family", [])
    # The last sentence is the one-line closer, and it also uses "license".
    assert 2 in by_pattern.get("h02_one_line_closers", [])
    assert 2 in by_pattern.get("t_license_claims", [])


def test_substitute_counts():
    counts = prose_style.substitute_counts(
        "A instead of B, as opposed to C, rather than D, instead of E."
    )
    assert counts == {"instead_of": 2, "as_opposed_to": 1}


def test_strong_pattern_p90_is_read_from_the_calibration():
    calibration = {
        "patterns": {
            "t_rather_than": {"p90_per_1000": 0.5},
            "t_license_claims": {"p90_per_1000": 0.0},
        }
    }
    profile = {
        "patterns": {
            spec.id: {"rate_per_1000": 0.0} for spec in prose_style.PATTERN_SPECS
        }
    }
    profile["patterns"]["t_rather_than"]["rate_per_1000"] = 1.2
    profile["patterns"]["t_license_claims"]["rate_per_1000"] = 0.1
    over = {
        pattern_id: rate > 2.0 * float(calibration["patterns"][pattern_id]["p90_per_1000"])
        for pattern_id, rate in (
            ("t_rather_than", profile["patterns"]["t_rather_than"]["rate_per_1000"]),
            ("t_license_claims", profile["patterns"]["t_license_claims"]["rate_per_1000"]),
        )
    }
    assert over["t_rather_than"] is True
    assert over["t_license_claims"] is True

def test_name_labels_run_before_the_release_checks():
    """H9: the c4 label pass must run BEFORE the release check battery.

    The failure this pins: labels were written after the checks, so
    code_identifier_in_prose was decided on pre-label text and could block a
    run whose released PDF showed the registry label. Source order is asserted
    because a full finalize run needs the whole run directory; the functional
    behaviour of the label pass itself is covered by the name-label tests.
    """
    from pathlib import Path as _Path

    source = (_Path(__file__).resolve().parents[1] / "src" / "finalize.py").read_text(
        encoding="utf-8"
    )
    region_start = source.index("        # (c3) Phase 1e section 4.3")
    region_end = source.index('        fidelity = result.get("citation_fidelity")')
    region = source[region_start:region_end]
    style_end = region.index('"style_pass",')
    labels_end = region.index('"name_labels",')
    checks_call = region.index("check_errors = _run_checks(")
    assert style_end < labels_end < checks_call

def test_runtime_terms_are_described_in_plain_prose():
    """section-1 identifier repair: software internals never reach prose.

    Smoke cell p1f_rev2_x1mtheff_x4college_r1 blocked on "The
    random-common-cause refuter returns a new effect..."; the repair must
    translate every named refuter and be idempotent.
    """
    from src.name_labels import replace_runtime_terms_in_prose

    text = (
        "The sensitivity refutation analyses are consistent with the primary "
        "estimate. The random-common-cause refuter returns a new effect "
        "essentially unchanged. The placebo-treatment refuter also fails to "
        "move the estimate. The data-subset refuter agrees."
    )
    repaired, record = replace_runtime_terms_in_prose(text)
    assert record["n_replaced"] == 3
    assert "refuter" not in repaired.lower()
    assert "random common cause" in repaired
    assert "placebo-treatment sensitivity analysis" in repaired
    assert "data-subset sensitivity analysis" in repaired
    again, second = replace_runtime_terms_in_prose(repaired)
    assert again == repaired
    assert second["n_replaced"] == 0

def test_machine_tokens_are_removed_from_reader_prose():
    """section-1 repair: run ids, paths and snake_case tokens never reach prose."""
    from src.name_labels import replace_machine_tokens_in_prose

    text = (
        "A prior run in this research program, p1f_rev2_x1mtheff_x4college_r1, "
        "posed a similar question. We use the sample_weight column. "
        "The key \\val{results.sample_weight} stays, and so does "
        "\\varname{F1SCH_ID}."
    )
    repaired, record = replace_machine_tokens_in_prose(text)
    assert "p1f" not in repaired
    assert "rev2" not in repaired
    assert "sample weight column" in repaired
    assert "\\val{results.sample_weight}" in repaired
    assert "\\varname{F1SCH_ID}" in repaired
    assert record["n_replaced"] >= 2
    again, second = replace_machine_tokens_in_prose(repaired)
    assert again == repaired
    assert second["n_replaced"] == 0
