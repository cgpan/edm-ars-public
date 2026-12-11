"""Phase 1e section 2: the new fail-closed facts, offline and mocked.

One producer per fact, mapped once in src/release.py.  These tests are the
unit-level proof that each producer fires on its defect and stays quiet on the
clean control (the false-positive side of the owner's requirement).
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from src import numbers as numbers_module
from src.manuscript_checks import (
    _abstract_text,
    check_abstract_contract,
    check_assistant_text,
    check_citation_outside_bibliography,
    check_code_identifiers,
    check_figure_metadata,
    check_placeholders_extended,
)
from src.manuscript_linter import (
    lint_and_repair_writer_subset,
    lint_writer_subset,
)
from src.number_audit import audit_numbers, audit_tex
from src.release import (
    APPROVED_FAIL_CLOSED_ON,
    SIGNAL_ABSTRACT_MISSING_PRIMARY_RESULT,
    SIGNAL_ASSISTANT_TEXT,
    SIGNAL_COUNT_AS_DECIMAL,
    SIGNAL_FIGURE_METADATA_MISSING,
    SIGNAL_FIGURE_NOT_RENDERED,
    SIGNAL_PRIMARY_ANALYSIS_FAILED,
    decide_release,
    observations_from_finalize,
    primary_analysis_status,
)

CLEAN_PAGE = (
    "The analytic sample comprised 12,345 students in 745 schools. "
    "The primary estimate was stable across the two specifications."
)


def _run_dir(tmp_path: Path, **files: str) -> Path:
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    for name, content in files.items():
        (run_dir / name).write_text(content, encoding="utf-8")
    return run_dir


# ---------------------------------------------------------------------------
# release.py: every approved fact blocks without a policy promotion
# ---------------------------------------------------------------------------
class TestReleaseFacts:
    def test_every_approved_fact_is_in_the_approved_tuple(self) -> None:
        for code in (
            SIGNAL_PRIMARY_ANALYSIS_FAILED,
            SIGNAL_ABSTRACT_MISSING_PRIMARY_RESULT,
            SIGNAL_ASSISTANT_TEXT,
            SIGNAL_COUNT_AS_DECIMAL,
            SIGNAL_FIGURE_NOT_RENDERED,
            SIGNAL_FIGURE_METADATA_MISSING,
        ):
            assert code in APPROVED_FAIL_CLOSED_ON

    def test_approved_fact_blocks_even_with_an_empty_policy(self) -> None:
        decision = decide_release(
            assistant_text=2, policy={"fail_closed_on": []}
        )
        assert decision.released is False
        assert decision.to_dict()["blocked_by"] == [SIGNAL_ASSISTANT_TEXT]

    def test_clean_decision_with_no_observations(self) -> None:
        decision = decide_release(policy={"fail_closed_on": []})
        assert decision.released is True
        assert decision.status == "clean"

    def test_observations_from_finalize_maps_flags_and_counts(self) -> None:
        payload = {
            "fail_closed": {
                "assistant_text": True,
                "count_as_decimal": True,
                "figure_not_rendered": True,
                "primary_analysis_failed": True,
                "running_head_invalid": True,
            },
            "checks": {
                "by_code": {
                    "assistant_text": 3,
                    "count_as_decimal": 2,
                    "figure_not_rendered": 1,
                }
            },
            "primary_analysis": {"failed": True},
        }
        observations = observations_from_finalize(payload)
        assert observations["assistant_text"] == 3
        assert observations["count_as_decimal"] == 2
        assert observations["figure_not_rendered"] == 1
        assert observations["primary_analysis_failed"] is True
        # G7 stays advisory: the flag is passed through, and the signal is
        # not in the approved fail-closed tuple (Lead ruling 2026-11-02).
        assert observations["running_head_invalid"] is True
        decision = decide_release(**observations, policy={"fail_closed_on": []})
        assert decision.released is False
        assert "running_head_invalid" not in decision.to_dict()["blocked_by"]


class TestPrimaryAnalysisStatus:
    def test_required_keys_present_is_not_failed(self) -> None:
        status = primary_analysis_status(
            {
                "primary_analysis": {
                    "method": "M2",
                    "result_keys": ["estimates.M2.point_estimate"],
                }
            },
            {"estimates": {"M2": {"point_estimate": 0.42}}},
        )
        assert status["declared"] is True
        assert status["failed"] is False

    def test_missing_required_key_fails(self) -> None:
        status = primary_analysis_status(
            {"primary_analysis": {"method": "M2", "result_keys": ["estimates.M2.ate"]}},
            {"estimates": {"M2": {"point_estimate": 0.42}}},
        )
        assert status["failed"] is True
        assert status["missing_keys"] == ["estimates.M2.ate"]

    def test_error_value_fails(self) -> None:
        status = primary_analysis_status(
            {"primary_analysis": {"method": "P6", "result_keys": ["ladder"]}},
            {"ladder": {"error": "missing value where TRUE/FALSE needed"}},
        )
        assert status["failed"] is True
        assert status["error_keys"] == ["ladder"]

    def test_require_no_error_scopes_errors_to_the_primary_analysis(self) -> None:
        """A secondary failure does not fail the primary analysis.

        Phase 1e smoke: a failed figure helper was recorded in results.errors and
        failed the primary analysis of a psychometric cell whose invariance
        ladder had run to scalar. "require_no_error" means no error naming the
        primary analysis; unrelated errors are recorded, not fatal.
        """
        unrelated = primary_analysis_status(
            {
                "primary_analysis": {
                    "method": "M1",
                    "result_keys": ["estimates.M1.ate"],
                    "require_no_error": True,
                }
            },
            {"estimates": {"M1": {"ate": 0.1}}, "errors": ["refuters crashed"]},
        )
        assert unrelated["failed"] is False
        assert unrelated["unrelated_errors"] == ["refuters crashed"]
        related = primary_analysis_status(
            {
                "primary_analysis": {
                    "method": "M1",
                    "result_keys": ["estimates.M1.ate"],
                    "require_no_error": True,
                }
            },
            {"estimates": {"M1": {"ate": 0.1}}, "errors": ["M1 regression failed: singular matrix"]},
        )
        assert related["failed"] is True
        assert related["run_errors"]

    def test_estimator_requirement(self) -> None:
        status = primary_analysis_status(
            {
                "primary_analysis": {
                    "method": "P3",
                    "result_keys": ["fit.cfi"],
                    "estimator_requirement": {
                        "path": "measurement_results.P3_cfa.estimator",
                        "equals": "WLSMV",
                    },
                }
            },
            {"fit": {"cfi": 0.95}, "measurement_results": {"P3_cfa": {"estimator": "MLR"}}},
        )
        assert status["failed"] is True
        assert status["estimator_ok"] is False

    def test_spec_without_the_field_uses_the_fallback(self) -> None:
        status = primary_analysis_status({"task_type": "prediction"}, {})
        assert status["declared"] is False
        assert status["failed"] is False
        assert status["fallback_used"] is True


# ---------------------------------------------------------------------------
# manuscript_checks.py: the new prose facts
# ---------------------------------------------------------------------------
class TestAssistantText:
    def test_the_owner_g4_leak_fires(self) -> None:
        findings = check_assistant_text(
            None,
            [
                "I need to flag a mismatch: the SENTENCE you provided is not "
                "SPAN A, so the rewritten version cannot be spliced."
            ],
        )
        assert any(f.code == "assistant_text" for f in findings)
        assert len(findings) >= 2

    def test_legit_prose_about_a_sentence_is_quiet(self) -> None:
        findings = check_assistant_text(
            None,
            [
                "That sentence is true and, on its own, misleading. "
                "The span of the confidence interval is narrow."
            ],
        )
        assert findings == []


class TestExtendedPlaceholders:
    def test_bracketed_metadata_placeholder_fires(self) -> None:
        findings = check_placeholders_extended(
            None, ["References: Smith, J. (2020). Title [Venue metadata unavailable]."]
        )
        assert any(f.code == "placeholder_text" for f in findings)

    def test_legit_bracketed_content_is_quiet(self) -> None:
        findings = check_placeholders_extended(
            None, ["Table 2. Estimates [95% CI]. Note. n = 1,278."]
        )
        assert findings == []

    def test_affiliation_printed_as_author_fires(self) -> None:
        page = (
            "References\nWang, A., Green, M., University, S. Y. N. C. S., "
            "& Beach, L. (2025). Transfer learning."
        )
        findings = check_placeholders_extended(None, [page])
        assert any(f.code == "placeholder_text" and "affiliation" in f.message for f in findings)

    def test_single_letter_family_name_fires(self) -> None:
        page = "References\nDahal, P. P., & C., L. G. (2025). Perception of mathematics."
        findings = check_placeholders_extended(None, [page])
        assert any(f.code == "placeholder_text" and "single-letter" in f.message for f in findings)

    def test_bracket_placeholder_in_tex_fires(self, tmp_path: Path) -> None:
        tex = "The provenance is [Venue metadata unavailable]."
        findings = check_placeholders_extended(tex, [])
        assert any(f.code == "placeholder_text" for f in findings)


class TestCodeIdentifiers:
    def test_snake_case_and_dotted_identifiers_fire(self) -> None:
        tex = (
            r"The analysis used the \texttt{analysis\_helpers.psy\_cfa} wrapper "
            r"with a scale_pos_weight argument."
        )
        findings = check_code_identifiers(tex, [])
        codes = [f.code for f in findings]
        assert codes.count("code_identifier_in_prose") >= 2

    def test_r_error_string_fires(self) -> None:
        tex = "The ladder returned the R error missing value where TRUE/FALSE needed."
        findings = check_code_identifiers(tex, [])
        assert any(f.code == "code_identifier_in_prose" for f in findings)

    def test_software_paragraph_listing_versions_is_quiet(self) -> None:
        tex = (
            "All analyses were run in R 4.4.1. Software packages and versions: "
            "lavaan 0.6.14 and semTools 0.5-6."
        )
        findings = check_code_identifiers(tex, [])
        assert findings == []


class TestCitationOutsideBibliography:
    def test_citation_with_no_bibliography_entry_fires(self) -> None:
        tex = "The model follows the Chen (2007) criteria for invariance."
        findings = check_citation_outside_bibliography(
            tex, [], r"@article{meredith1993, author={Meredith, W.}, year={1993}}"
        )
        assert any(f.code == "citation_outside_bibliography" for f in findings)

    def test_existing_entry_is_an_advisory_style_finding(self) -> None:
        tex = "The threshold follows Meredith (1993)."
        bib = r"@article{meredith1993, author={Meredith, W.}, year={1993}}"
        findings = check_citation_outside_bibliography(tex, [], bib)
        assert not any(f.code == "citation_outside_bibliography" for f in findings)
        assert any(f.code == "MS_PLAIN_TEXT_CITATION" for f in findings)


class TestFigureMetadata:
    def test_unrecorded_sidecar_fires(self, tmp_path: Path) -> None:
        run_dir = _run_dir(tmp_path)
        (run_dir / "fig_love_plot.json").write_text(
            json.dumps({"model": None, "estimand": None, "recorded": False}),
            encoding="utf-8",
        )
        tex = (
            r"\begin{figure}\includegraphics{love_plot.png}\caption{Love plot}"
            r"\end{figure}"
        )
        findings = check_figure_metadata(tex, run_dir)
        assert any(f.code == "figure_metadata_missing" for f in findings)

    def test_figure_with_no_sidecar_fires(self, tmp_path: Path) -> None:
        run_dir = _run_dir(tmp_path)
        tex = (
            r"\begin{figure}\includegraphics{roc.png}\caption{ROC}"
            r"\end{figure}"
        )
        findings = check_figure_metadata(tex, run_dir)
        assert any(f.code == "figure_metadata_missing" for f in findings)


class TestAbstractContract:
    def test_abstract_without_a_result_fires(self) -> None:
        tex = r"\begin{abstract}" + "We report a null as the contribution." + r"\end{abstract}"
        findings = check_abstract_contract(tex)
        assert any(f.code == "abstract_missing_primary_result" for f in findings)

    def test_abstract_with_estimate_and_interval_passes(self) -> None:
        tex = (
            r"\begin{abstract}The analysis used a matched design with n = 6,142. "
            r"The primary estimate was \val{estimates.M2.point_estimate} "
            r"(95\% CI [\val{estimates.M2.ci_lower}, \val{estimates.M2.ci_upper}])."
            r"\end{abstract}"
        )
        findings = check_abstract_contract(tex)
        assert not any(f.code == "abstract_missing_primary_result" for f in findings)

    def test_measurement_abstract_with_fit_indices_passes(self) -> None:
        tex = (
            r"\begin{abstract}The sample was 9,499 students. The CFA fit was "
            r"CFI \val{fit.cfi} and RMSEA \val{fit.rmsea}."
            r"\end{abstract}"
        )
        findings = check_abstract_contract(tex)
        assert not any(f.code == "abstract_missing_primary_result" for f in findings)

    def test_abstract_command_form_is_read_with_balanced_braces(self) -> None:
        tex = (
            r"\abstract{The sample was 9,499 students and the estimate was "
            r"\val{estimates.ate} (95\% CI [\val{estimates.ci_lower}, "
            r"\val{estimates.ci_upper}]).}"
        )
        body = _abstract_text(tex)
        assert body is not None
        assert "estimates.ate" in body


# ---------------------------------------------------------------------------
# number_audit.py / numbers.py: count_as_decimal typing
# ---------------------------------------------------------------------------
class TestCountAsDecimal:
    def test_artifact_path_typing_fixes_the_owner_g5_paths(self) -> None:
        results = {
            "estimates": {"M6": {"tree_depth": 2.0}},
            "measurement_results": {"P5_dif": {"X1SEX": {"groups": {"Male": 9626.0}}}},
            "top_feature_groups": [{"total_shap_mean_abs": 0.34}],
        }
        data_report = {
            "category_counts": {"S1MTESTS": {"1": 682.0}},
            "treatment_missing_handling": {
                "train_rows_dropped_missing_treatment": 2626.0,
                "test_rows_dropped_missing_treatment": 784.0,
            },
            "school_reconstruction": {"cluster_size_median": 10.0},
            "grouping_level_counts": {"X1SEX": {"Male": 9626.0}},
        }
        cases = {
            "data_report.category_counts.S1MTESTS.1": "682",
            "data_report.treatment_missing_handling.train_rows_dropped_missing_treatment": "2{,}626",
            "data_report.treatment_missing_handling.test_rows_dropped_missing_treatment": "784",
            "results.estimates.M6.tree_depth": "2",
            "data_report.school_reconstruction.cluster_size_median": "10",
            "data_report.grouping_level_counts.X1SEX.Male": "9{,}626",
        }
        for key, expected in cases.items():
            kind = numbers_module.classify_with_context(key, results, data_report)
            value = numbers_module._resolve_artifact_value(key, results, data_report)
            assert kind == numbers_module.COUNT, key
            assert numbers_module._format(value, kind) == expected, key

    def test_numbers_tex_decimal_count_is_a_finding(self, tmp_path: Path) -> None:
        run_dir = _run_dir(
            tmp_path,
            tex="Sample counts were reported.",
        )
        (run_dir / "numbers.tex").write_text(
            "% data_report.category_counts.S1MTESTS.1  [general]  (category counts)\n"
            r"\expandafter\newcommand\csname num@data_report.category_counts.S1MTESTS.1\endcsname{682.00}"
            "\n",
            encoding="utf-8",
        )
        (run_dir / "results.json").write_text("{}", encoding="utf-8")
        (run_dir / "data_report.json").write_text(
            json.dumps({"category_counts": {"S1MTESTS": {"1": 682.0}}}),
            encoding="utf-8",
        )
        reports = audit_numbers(run_dir)
        assert any(report["code"] == "count_as_decimal" for report in reports)

    def test_prose_count_with_decimals_is_a_finding(self) -> None:
        findings = audit_tex(
            "The analysis removed 2626.00 training rows and 784.00 test rows."
        )
        assert sum(1 for finding in findings if finding["code"] == "count_as_decimal") >= 2

    def test_legit_statistic_with_decimals_is_quiet(self) -> None:
        findings = audit_tex(
            "The mean outcome was 2.00 points and the F statistic was 120.00."
        )
        assert not any(finding["code"] == "count_as_decimal" for finding in findings)


# ---------------------------------------------------------------------------
# pdf_integrity.py: the PDF-level fallback figure producer
# ---------------------------------------------------------------------------
class TestPdfFigureFallback:
    def _pdf(self, path: Path, *, oversized: bool, caption: bool) -> None:
        pymupdf = pytest.importorskip("pymupdf")
        document = pymupdf.open()
        page = document.new_page(width=612, height=792)
        pixmap = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 120, 120))
        pixmap.clear_with(200)
        document = pymupdf.open()
        page = document.new_page(width=612, height=792)
        rect = pymupdf.Rect(72, 500, 540, 894) if oversized else pymupdf.Rect(72, 120, 540, 500)
        page.insert_image(rect, pixmap=pixmap)
        if caption:
            page.insert_text((72, 60), "Figure 1")
        document.save(str(path))
        document.close()

    def test_oversized_image_and_missing_caption_are_flagged(
        self, tmp_path: Path
    ) -> None:
        from src.pdf_integrity import run_pdf_figure_checks

        pdf = tmp_path / "paper.pdf"
        self._pdf(pdf, oversized=True, caption=False)
        payload = run_pdf_figure_checks(tmp_path, spec={}, pdf_path=pdf)
        codes = {finding["code"] for finding in payload["findings"]}
        assert "figure_not_rendered" in codes

    def test_clean_figure_page_is_quiet(self, tmp_path: Path) -> None:
        from src.pdf_integrity import run_pdf_figure_checks

        pdf = tmp_path / "paper.pdf"
        self._pdf(pdf, oversized=False, caption=True)
        payload = run_pdf_figure_checks(tmp_path, spec={}, pdf_path=pdf)
        codes = {finding["code"] for finding in payload["findings"]}
        assert "figure_not_rendered" not in codes