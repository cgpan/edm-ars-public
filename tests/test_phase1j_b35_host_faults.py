"""Phase 1j batch 35: four faults the host made in dev round 107's papers.

1. The abstract fallback added a second sample size: "The analysis sample is
   11,473" (data_report.analytic_n, the data stage's count) after an abstract
   that already printed the engine's population, 11,469
   (results.engine.population.n). p1j_r107_x1mtheff_x4college_r1, step 09.
2. A reference printed "participants&#39;": the title came encoded three times
   over and the host decoded it twice.
3. The prediction paper's Limitations opened with the Writer's echo of its own
   instruction: "The limitations and future-work section is written below as
   LaTeX body text under its single heading, with every number bound to a
   verified key." (p1j_r107_ho_pred_college_application_r1; the same echo
   stands in p1j_r1_ho_pred_college_application_r1).
4. The engine's M4 is augmented inverse-probability weighting alone, and the
   host named it "AIPW / TMLE"; the Analyst's "AIPW/TMLE" printed "Aipw/tmle".
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.abstract_fallback import ensure_abstract_primary_result
from src.bibliography import clean_metadata_text, latex_escape_text
from src.jargon import rewrite_jargon
from src.reader_labels import estimator_label


def _numbers_line(key: str, rendered: str) -> str:
    return (
        "\\expandafter\\newcommand\\csname num@" + key + "\\endcsname{" + rendered + "}"
    )


def _engine_run(tmp_path: Path, *, engine: bool = True) -> Path:
    out = tmp_path / "run"
    out.mkdir()
    lines = [
        _numbers_line("data_report.analytic_n", "11{,}473"),
        _numbers_line("results.estimates.M2.point_estimate", "0.02"),
        _numbers_line("results.estimates.M2.ci_lower", "0.01"),
        _numbers_line("results.estimates.M2.ci_upper", "0.04"),
    ]
    if engine:
        lines += [
            _numbers_line("results.engine.population.n", "11{,}469"),
            _numbers_line("results.engine.population.n_treated", "6{,}882"),
            _numbers_line("results.engine.population.n_control", "4{,}587"),
        ]
    (out / "numbers.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out / "research_spec.json").write_text(
        json.dumps({
            "primary_analysis": {
                "result_keys": ["results.estimates.M2.point_estimate"],
                "label": "average treatment effect on the treated",
            }
        }),
        encoding="utf-8",
    )
    return out


_ABSTRACT_WITH_POPULATION = (
    "\\begin{abstract}\n"
    "The estimation sample is \\val{results.engine.population.n} students "
    "(\\val{results.engine.population.n_treated} treated, "
    "\\val{results.engine.population.n_control} control). The estimate is "
    "fragile to unmeasured confounding.\n"
    "\\end{abstract}\n"
)
_ABSTRACT_WITHOUT_SAMPLE = (
    "\\begin{abstract}\n"
    "We estimate the effect of above-median self-efficacy on college "
    "attendance. The estimate is fragile to unmeasured confounding.\n"
    "\\end{abstract}\n"
)


# -- 1. the abstract fallback's sample sentence ------------------------------

def test_the_fallback_adds_no_second_sample_size_when_the_abstract_cites_one(
    tmp_path: Path,
) -> None:
    out = _engine_run(tmp_path)
    tex, record = ensure_abstract_primary_result(_ABSTRACT_WITH_POPULATION, str(out))
    assert record["inserted"] is True
    assert "\\val{results.estimates.M2.point_estimate}" in record["sentence"]
    assert "The analysis sample is" not in record["sentence"]
    assert "data_report.analytic_n" not in tex
    assert record["key"]["sample"] == ""


def test_an_abstract_citing_the_data_stages_count_gets_no_engine_count_beside_it(
    tmp_path: Path,
) -> None:
    # Round 105's self-efficacy abstract cited data_report.analytic_n (15,518)
    # in an engine run (population 15,514): the engine's count is not added.
    out = _engine_run(tmp_path)
    abstract = (
        "\\begin{abstract}\n"
        "Of the \\val{data_report.analytic_n} students analysed, we estimate "
        "the effect of above-median self-efficacy.\n"
        "\\end{abstract}\n"
    )
    _tex, record = ensure_abstract_primary_result(abstract, str(out))
    assert record["inserted"] is True
    assert "The analysis sample is" not in record["sentence"]
    assert record["sample_already_stated"] is True


def test_in_an_engine_run_the_fallback_states_the_engines_population(
    tmp_path: Path,
) -> None:
    out = _engine_run(tmp_path)
    tex, record = ensure_abstract_primary_result(_ABSTRACT_WITHOUT_SAMPLE, str(out))
    assert record["inserted"] is True
    assert record["sentence"].endswith(
        "The analysis sample is \\val{results.engine.population.n}."
    )
    assert record["key"]["sample"] == "results.engine.population.n"
    assert "data_report.analytic_n" not in tex


def test_without_the_engine_the_fallback_keeps_the_data_reports_count(
    tmp_path: Path,
) -> None:
    out = _engine_run(tmp_path, engine=False)
    _tex, record = ensure_abstract_primary_result(_ABSTRACT_WITHOUT_SAMPLE, str(out))
    assert record["inserted"] is True
    assert record["sentence"].endswith(
        "The analysis sample is \\val{data_report.analytic_n}."
    )
    assert record["key"]["sample"] == "data_report.analytic_n"


# -- 2. a title encoded more than once ---------------------------------------

def test_a_title_encoded_three_times_prints_its_apostrophe() -> None:
    raw = "College access program participants&amp;amp;#39; enrollment"
    cleaned = clean_metadata_text(raw)
    assert cleaned == "College access program participants' enrollment"
    assert latex_escape_text(cleaned) == cleaned
    assert "#" not in latex_escape_text(cleaned)


def test_a_title_with_a_literal_ampersand_keeps_it() -> None:
    assert clean_metadata_text("Reading &amp;amp; writing") == "Reading & writing"
    assert latex_escape_text(clean_metadata_text("Reading &amp; writing")) == (
        "Reading \\& writing"
    )


# -- 3. the Writer's echo of its own instruction -------------------------------

_LIMITATIONS = (
    "\\section{Limitations and Future Work}\n\n"
    "The limitations and future-work section is written below as LaTeX body "
    "text under its single heading, with every number bound to a verified key.\n\n"
    "The most consequential limitation is the near-saturated outcome. Among "
    "the \\val{results.n_test} students in the held-out test partition, most "
    "applied.\n"
)


def test_the_instruction_echo_is_removed_and_recorded() -> None:
    tex, changes = rewrite_jargon(_LIMITATIONS)
    assert "LaTeX body text" not in tex
    assert "verified key" not in tex
    assert "The most consequential limitation is the near-saturated outcome." in tex
    assert "\\val{results.n_test}" in tex
    assert "\\section{Limitations and Future Work}" in tex
    echoes = [change for change in changes if change["category"] == "instruction_echo"]
    assert len(echoes) == 1
    assert echoes[0]["count"] == 1
    assert echoes[0]["sentences"] == [
        "The limitations and future-work section is written below as LaTeX body "
        "text under its single heading, with every number bound to a verified key."
    ]


def test_the_round_1_echo_is_removed_too() -> None:
    text = (
        "\\section{Limitations}\n"
        "The limitations section is written below as LaTeX body text for the "
        "assembler. The sample is one cohort.\n"
    )
    tex, changes = rewrite_jargon(text)
    assert "assembler" not in tex
    assert "The sample is one cohort." in tex
    assert [c["count"] for c in changes if c["category"] == "instruction_echo"] == [1]


def test_a_sentence_about_the_study_is_never_taken_for_an_echo() -> None:
    text = (
        "\\section{Method}\n"
        "Students wrote their answers as body text in an open response field. "
        "The scoring rubric was typeset in LaTeX for the raters.\n"
    )
    tex, changes = rewrite_jargon(text)
    assert tex == text
    assert not [c for c in changes if c["category"] == "instruction_echo"]


# -- 4. the M4 label follows the recorded method ------------------------------

def test_the_engines_aipw_is_labelled_aipw() -> None:
    assert estimator_label(
        method_name="M4 augmented inverse-probability weighting (ATT, cross-fitted)"
    ) == "AIPW"
    assert estimator_label(method_name="M4 AIPW") == "AIPW"


def test_tmle_alone_is_labelled_tmle() -> None:
    assert estimator_label(method_name="M4 TMLE") == "TMLE"


def test_a_record_naming_both_keeps_the_family_label() -> None:
    assert estimator_label(method_name="M4 AIPW/TMLE (ATE)") == "AIPW / TMLE"
    assert estimator_label(method_name="M4 AIPW / TMLE") == "AIPW / TMLE"


def test_an_id_with_no_recorded_method_keeps_the_family_label() -> None:
    assert estimator_label(method_name="M4") == "AIPW / TMLE"
    assert estimator_label(name="M4") == "AIPW / TMLE"


# -- after the batch's review: whole sentences only, recorded, narrower --------

_FRAGMENTS = [
    # The review's finding 1: a chunk-wise reading cut the tail off these.
    "Every number in this section is bound to \\val{results.n_test}, and the "
    "section is written below as LaTeX body text. The sample is one cohort.\n",
    "The section, with $k=3$ keys, is written below as LaTeX body text. The "
    "sample is one cohort.\n",
    "As \\citet{knuth1984} notes, LaTeX keeps body text apart from the markup. "
    "The sample is one cohort.\n",
    "Our 0.5 threshold section is written below as LaTeX body text. The sample "
    "is one cohort.\n",
    "% The limitations section is written below as LaTeX body text.\n"
    "The sample is one cohort.\n",
]


@pytest.mark.parametrize("text", _FRAGMENTS)
def test_the_tail_of_a_longer_sentence_is_never_removed(text: str) -> None:
    tex = "\\section{Limitations}\n\n" + text
    rewritten, changes = rewrite_jargon(tex)
    assert rewritten == tex
    assert not [c for c in changes if c["category"] == "instruction_echo"]


def test_a_hard_wrapped_echo_is_removed_whole() -> None:
    tex = (
        "\\section{Limitations}\n\nThe limitations section is written below\n"
        "as LaTeX body text for the assembler.\nThe sample is one cohort.\n"
    )
    rewritten, changes = rewrite_jargon(tex)
    assert "written below" not in rewritten and "as LaTeX body text" not in rewritten
    assert "The sample is one cohort." in rewritten
    assert "\\section{Limitations}" in rewritten
    echoes = [c for c in changes if c["category"] == "instruction_echo"]
    assert echoes[0]["sentences"] == [
        "The limitations section is written below as LaTeX body text for the assembler."
    ]


def test_a_study_sentence_naming_latex_and_an_assembler_stays() -> None:
    tex = (
        "\\section{Method}\n\nStudents in the course wrote programs for an "
        "assembler and typeset their reports in LaTeX. The sample is one cohort.\n"
    )
    rewritten, changes = rewrite_jargon(tex)
    assert rewritten == tex
    assert not [c for c in changes if c["category"] == "instruction_echo"]


def test_the_compile_repair_records_the_removed_sentence(tmp_path: Path) -> None:
    from src.latex_repair import compile_and_repair

    (tmp_path / "paper.tex").write_text(_LIMITATIONS.replace("\\val{results.n_test}", "3,398"), encoding="utf-8")

    def compile_fn(out_dir: str, tex_file: str) -> dict:
        (tmp_path / "paper.log").write_text("Output written on paper.pdf (1 page).\n")
        return {"success": True, "steps": []}

    logs: list[str] = []
    result = compile_and_repair(str(tmp_path), compile_fn=compile_fn, log_fn=logs.append)
    sentence = (
        "The limitations and future-work section is written below as LaTeX body "
        "text under its single heading, with every number bound to a verified key."
    )
    assert [item["sentence"] for item in result.deleted_echoes] == [sentence]
    assert "instruction_echo" in result.deleted_echoes[0]["reason"]
    assert result.to_dict()["deleted_echoes"] == result.deleted_echoes
    assert any(line.startswith("Jargon pass: removed the sentence: The limitations") for line in logs)
    assert sentence not in (tmp_path / "paper.tex").read_text(encoding="utf-8")


def _abstract_citing(key: str) -> str:
    return (
        "\\begin{abstract}\nWe estimate the effect of above-median self-efficacy "
        "for \\val{" + key + "} students.\n\\end{abstract}\n"
    )


def test_a_subgroup_count_does_not_stand_for_the_sample(tmp_path: Path) -> None:
    out = _engine_run(tmp_path)
    _tex, record = ensure_abstract_primary_result(
        _abstract_citing("results.subgroup_performance.X1SEX.Female.n"), str(out)
    )
    assert record["sentence"].endswith(
        "The analysis sample is \\val{results.engine.population.n}."
    )
    assert record["sample_already_stated"] is False


def test_a_trimmed_count_and_n_analytic_stand_for_the_sample(tmp_path: Path) -> None:
    out = _engine_run(tmp_path)
    for key in ("results.positivity_diagnostics.n_after_trim", "data_report.n_analytic"):
        _tex, record = ensure_abstract_primary_result(_abstract_citing(key), str(out))
        assert "The analysis sample is" not in record["sentence"], key
        assert record["sample_already_stated"] is True, key


def test_the_fit_branch_adds_no_second_sample_size(tmp_path: Path) -> None:
    out = tmp_path / "fit_run"
    out.mkdir()
    (out / "numbers.tex").write_text(
        _numbers_line("data_report.analytic_n", "11{,}473") + "\n", encoding="utf-8"
    )
    (out / "research_spec.json").write_text(
        json.dumps({"primary_analysis": {"result_keys": ["results.measurement_results.P3_cfa.fit.cfi"]}}),
        encoding="utf-8",
    )
    abstract = _abstract_citing("data_report.analytic_n")
    tex, record = ensure_abstract_primary_result(abstract, str(out))
    assert record["inserted"] is False
    assert record["sample_already_stated"] is True
    assert tex == abstract


# -- after the second look: never inside a protected span; no line pulled along --

_ECHO = "The section is written below as LaTeX body text."


@pytest.mark.parametrize(
    "tex",
    [
        "% Note. " + _ECHO + " x\nThe sample is one cohort.\n",
        "\\begin{verbatim}\nNote.\n" + _ECHO + "\n\\end{verbatim}\n",
        "\\authornote{The paper was generated. " + _ECHO + " More.}\n",
        "\\begin{thebibliography}{9}\n\\bibitem{a} A title. " + _ECHO + " Journal.\n\\end{thebibliography}\n",
    ],
)
def test_an_echo_inside_a_protected_span_is_left_alone(tex: str) -> None:
    rewritten, changes = rewrite_jargon(tex)
    assert _ECHO in rewritten
    assert not [c for c in changes if c["category"] == "instruction_echo"]


def test_a_line_with_no_end_mark_is_not_pulled_along_with_the_echo() -> None:
    tex = "\\section{Limitations}\n\nData were prepared in R\n" + _ECHO + "\nThe sample is one cohort.\n"
    rewritten, _changes = rewrite_jargon(tex)
    assert "Data were prepared in R" in rewritten


def test_a_hard_wrap_before_latex_still_goes_on() -> None:
    tex = (
        "\\section{Limitations}\n\nThe limitations section is written below as\n"
        "LaTeX body text for the assembler.\nThe sample is one cohort.\n"
    )
    rewritten, changes = rewrite_jargon(tex)
    assert "written below" not in rewritten
    assert "The sample is one cohort." in rewritten


def test_a_windows_blank_line_is_a_paragraph_break() -> None:
    tex = "Data were prepared in R\r\n\r\n" + _ECHO + "\r\nThe sample is one cohort.\r\n"
    rewritten, changes = rewrite_jargon(tex)
    assert "Data were prepared in R" in rewritten
    assert _ECHO not in rewritten


def test_a_count_directly_under_a_variable_is_the_whole_analysis(tmp_path: Path) -> None:
    out = _engine_run(tmp_path)
    _tex, record = ensure_abstract_primary_result(
        _abstract_citing("results.measurement_results.P5_dif.X1SEX.n"), str(out)
    )
    assert "The analysis sample is" not in record["sentence"]
    _tex, record = ensure_abstract_primary_result(
        _abstract_citing("results.measurement_results.P6_invariance.X1RACE.Hispanic.n"), str(out)
    )
    assert record["sentence"].endswith("The analysis sample is \\val{results.engine.population.n}.")
