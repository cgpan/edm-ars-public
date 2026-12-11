"""Batch 58 (J8): raw-code checks for non-NCES variable names (PISA/TIMSS/generated).

Proves:
- src/raw_codes.py derives code-shaped survey variable names and item-bank codes
  from the active generated run registry (including subset.variable,
  derived_variables/source_columns, and survey_design strata/psu/weights),
  returning None when no run registry is active (hand-written runs keep every
  byte and decision).
- Plain lowercase English column names (age, score, grade, region, passed) and
  standard research/survey acronyms (STEM, SES, CFI, RMSE, PISA, TIMSS, OECD,
  IEA, ISCED) are never falsely flagged as raw codes.
- Non-NCES PISA 2022 (ST004D01T, ST290Q01WA, ESCS, ANXMAT, PV1MATH, CNTSCHID,
  W_FSTUWT, W_FSTURWT1, CNT) and TIMSS 2023 (ASBG01, BSBM19A, BSMMAT01,
  IDSCHOOL) codes, LaTeX-escaped underscore codes (W\\_FSTUWT, ST004D01T\\_Female),
  and encoded dummies (ST004D01T_Female, ESCS_High) are caught across:
  1. manuscript_checks (check_variable_names & raw_identifier_findings, LaTeX +
     PDF + input tables), respecting Measures first-mention allowance for survey
     vars (overriding NCES item-code heuristics for declared survey vars like
     S9INCOME), forbidding item codes and encoded dummies everywhere, and
     avoiding duplicate PDF-only findings for lowercase underscore survey vars;
  2. figure_checks.raw_code_matches;
  3. table_checks._identifier_matches & _collect_identifier_in_display;
  4. tables (validate_apa_table, _readable_covariate, display_variable_label);
  5. figure_contract (_readable_feature, _label_embeds_raw_code, _clean_scale_label);
  6. plot_helpers (looks_like_raw_code, _clean_estimand, _clean_model) on both
     host and sandbox-fallback paths (including spec_variables, file_value_labels,
     subset.variable, and data_report value_labels);
  7. reader_labels.reader_label (prefix strip and embedded active code scrubbing);
  8. rewrite_contract.protect (locking non-NCES codes whole);
  9. prose_checks._battery_is_pipeline (recognizing active item/stem batteries);
  10. ProblemFormulator._select_best_candidate (honoring explicit non-NCES outcomes).
- Sandbox isolation holds: none of the four sandbox modules names the resolver,
  and scripts/scan_sandbox_imports.py derives zero new third-party imports for
  plot_helpers.py and reader_labels.py.
- RunRegistryError propagates loudly when an active registry is corrupt.
"""
from __future__ import annotations

import builtins
import importlib.util
import json
import sys
import types
from pathlib import Path
from typing import Any

import pytest
import yaml

from src import figure_checks
from src import figure_contract
from src import manuscript_checks
from src import plot_helpers
from src import prose_checks
from src import raw_codes
from src import reader_labels
from src import registry_resolver as rr
from src import rewrite_contract
from src import table_checks
from src import tables
from src.agents.problem_formulator import ProblemFormulator

REPO_ROOT = Path(__file__).resolve().parent.parent


def _pisa_timss_registry() -> dict[str, Any]:
    return {
        "name": "gen_pisa_timss_demo",
        "display_name": "PISA 2022 Demo",
        "data_file": "demo.sav",
        "levels": {"student": 4552},
        "temporal_order": ["wave_1"],
        "subset": {"variable": "CNT", "value": "USA"},
        "survey_design": {
            "id_variable": "CNTSTUID",
            "cluster": {"available": True, "id_variable": "CNTSCHID"},
            "strata": {"id_variable": "STRATUM"},
            "psu": "PSUCODE",
            "replicate_weights": {"available": True, "variables": ["W_FSTURWT1"]},
            "weights": {"primary_weight": "W_FSTUWT", "variables": ["W_FSTUWT"]},
        },
        "derived_variables": [
            {"name": "MATH_INDEX", "source_columns": ["RAW_SRC_01"]},
        ],
        "variables": {
            "outcomes": [
                {"name": "PV1MATH", "label": "Plausible value 1 in mathematics", "type": "continuous"},
                {"name": "BSMMAT01", "label": "TIMSS mathematics score", "type": "continuous"},
            ],
            "predictors": {
                "demographic": [
                    {"name": "ST004D01T", "label": "Student gender", "type": "categorical"},
                    {"name": "ESCS", "label": "Index of economic, social, and cultural status", "type": "continuous"},
                    {"name": "ESCSQ5", "label": "Quintile coding of ESCS", "type": "ordinal"},
                    {"name": "ASBG01", "label": "ASBG01 Student gender", "type": "categorical"},
                    {"name": "IDSCHOOL", "label": "School identifier", "type": "id"},
                    {"name": "MathScore", "label": "Prior math score", "type": "continuous"},
                    # Matches NCES item-code shape [ST]\d[A-Z] but declared here as a survey variable:
                    {"name": "S9INCOME", "label": "Household income decile", "type": "continuous"},
                    # Lowercase underscore survey variable (tests PDF-only deduplication):
                    {"name": "school_code", "label": "School code", "type": "categorical"},
                    # Plain English & safe acronyms to prove zero false positives:
                    {"name": "age", "label": "Student age", "type": "continuous"},
                    {"name": "score", "label": "Summary score", "type": "continuous"},
                    {"name": "grade", "label": "Grade level", "type": "ordinal"},
                    {"name": "STEM", "label": "STEM track", "type": "binary"},
                    {"name": "SES", "label": "Socioeconomic status", "type": "continuous"},
                    {"name": "IEA", "label": "IEA study", "type": "categorical"},
                    {"name": "ISCED", "label": "ISCED level", "type": "ordinal"},
                ],
                "attitudinal": [
                    {"name": "ANXMAT", "label": "Mathematics anxiety", "type": "continuous"},
                    # Intentionally also in item_banks to verify item_banks precedence:
                    {"name": "ST290Q01WA", "label": "Confidence solving equations", "type": "ordinal"},
                ],
            },
        },
        "item_banks": {
            "math_self_efficacy": {
                "items": ["ST290Q01WA", "ST290Q02WA", "BSBM19A", "BSBM19B"],
                "item_labels": {
                    "ST290Q01WA": "Calculating how much cheaper a TV would be after a 30 percent discount",
                    "ST290Q02WA": "Solving a linear equation",
                    "BSBM19A": "I usually do well in mathematics",
                    "BSBM19B": "Mathematics is harder for me than for many of my classmates",
                },
            }
        },
    }


def _activate(tmp_path: Path, reg: dict[str, Any] | None = None) -> tuple[Path, dict[str, Any]]:
    folder = tmp_path / "gen_run"
    folder.mkdir(parents=True, exist_ok=True)
    payload = _pisa_timss_registry() if reg is None else reg
    data = yaml.safe_dump(payload, sort_keys=False).encode("utf-8")
    (folder / rr.REGISTRY_FILE).write_bytes(data)
    record = {
        "path": rr.REGISTRY_FILE,
        "sha256": rr.sha256_of(data),
        "source": "test_b58",
    }
    return folder, record


class TestRawCodesCore:
    def test_inactive_returns_none_and_active_extracts_codes_with_item_precedence(
        self, tmp_path: Path
    ) -> None:
        assert raw_codes.active_code_set() is None
        assert raw_codes.search_active_code("ST004D01T ESCS ASBG01") is None
        assert raw_codes.is_active_code("ESCS") is False

        folder, record = _activate(tmp_path)
        with rr.activated(folder, record):
            codes = raw_codes.active_code_set()
            assert codes is not None
            # Survey variables captured (PISA + TIMSS + subset + derived/source + design + camelCase)
            for sv in (
                "PV1MATH",
                "BSMMAT01",
                "ST004D01T",
                "ESCS",
                "ESCSQ5",
                "ASBG01",
                "IDSCHOOL",
                "CNTSCHID",
                "CNTSTUID",
                "STRATUM",
                "PSUCODE",
                "W_FSTUWT",
                "W_FSTURWT1",
                "CNT",
                "MATH_INDEX",
                "RAW_SRC_01",
                "S9INCOME",
                "school_code",
                "ANXMAT",
                "MathScore",
            ):
                assert sv in codes.survey_codes, sv
            # Item-bank codes captured and win on overlap with variables (ST290Q01WA)
            for item in ("ST290Q01WA", "ST290Q02WA", "BSBM19A", "BSBM19B"):
                assert item in codes.item_codes, item
                assert item not in codes.survey_codes, item
            # Plain English column names and standard acronyms excluded from raw-code checks
            for safe in ("age", "score", "grade", "STEM", "SES", "IEA", "ISCED"):
                assert safe not in codes.all_codes, safe
                assert safe in codes.all_declared_names, safe

    def test_is_code_shaped_rules(self) -> None:
        for yes in (
            "ST004D01T",
            "ESCS",
            "ANXMAT",
            "ASBG01",
            "BSBM19A",
            "BSMMAT01",
            "W_FSTUWT",
            "CNT",
            "MathScore",
            "school_code",
            "Q12",
        ):
            assert raw_codes.is_code_shaped(yes), yes
        for no in (
            "age",
            "score",
            "grade",
            "region",
            "passed",
            "STEM",
            "SES",
            "CFI",
            "RMSE",
            "PISA",
            "TIMSS",
            "OECD",
            "IEA",
            "ISCED",
            "AUC",
            "ATT",
            "A",
            "ab",
            "",
            None,
            42,
        ):
            assert not raw_codes.is_code_shaped(no), no


class TestManuscriptChecksNonNces:
    def test_survey_vars_respect_measures_allowance_and_flag_elsewhere(
        self, tmp_path: Path
    ) -> None:
        folder, record = _activate(tmp_path)
        tex = (
            "\\section{Measures}\n"
            "Student gender (ST004D01T), survey weight (W\\_FSTUWT), household income (S9INCOME), "
            "and socioeconomic status (ESCS) were measured alongside age, grade, IEA, ISCED, and STEM scores.\n"
            "Encoded dummies (ST004D01T\\_Female) and (ESCS\\_High) must never pass Measures.\n"
            "\\section{Results}\n"
            "In the regression, ESCS, W\\_FSTUWT, S9INCOME, ASBG01, BSMMAT01, and CNTSCHID predicted outcomes, "
            "while ST004D01T_Female and ESCS_High rose.\n"
        )
        # Without active run registry, non-NCES codes are unseen (S9INCOME matches NCES item heuristic).
        inactive_msgs = [f.message for f in manuscript_checks.check_variable_names(tex, [])]
        assert not any("'ESCS'" in m or "'W_FSTUWT'" in m for m in inactive_msgs)

        with rr.activated(folder, record):
            findings = manuscript_checks.check_variable_names(tex, [])
            var_msgs = [f.message for f in findings if f.code == "MS_VARIABLE_NAME_IN_PROSE"]
            der_msgs = [f.message for f in findings if f.code == "MS_PIPELINE_DERIVED_NAME"]
            # First-mention Measures parenthetical (ST004D01T) is allowed, not flagged:
            assert not any("'ST004D01T'" in m for m in var_msgs)
            # Survey variables in Results (including LaTeX-escaped W\_FSTUWT and S9INCOME) ARE flagged:
            for code in ("ESCS", "W_FSTUWT", "ASBG01", "BSMMAT01", "CNTSCHID"):
                assert any(repr(code) in m for m in var_msgs), (code, var_msgs)
            # S9INCOME was declared as a survey variable (not item_banks): allowed in Measures,
            # flagged as survey variable (not item-bank code) in Results:
            s9_hits = [m for m in var_msgs if "'S9INCOME'" in m]
            assert len(s9_hits) == 1, s9_hits
            assert "survey variable name 'S9INCOME'" in s9_hits[0]
            assert "item-bank code" not in s9_hits[0]
            # Encoded dummies (both LaTeX-escaped in Measures and bare in Results) flagged as pipeline-derived:
            for dummy in ("ST004D01T_Female", "ESCS_High"):
                hits = [m for m in der_msgs if repr(dummy) in m]
                assert len(hits) == 2, (dummy, der_msgs)
            # Plain English & safe acronyms never flagged:
            all_msgs = " ".join(f.message for f in findings)
            for safe in ("age", "grade", "STEM", "score", "IEA", "ISCED"):
                assert repr(safe) not in all_msgs
            # raw_identifier_findings folds all into raw_identifier_in_prose:
            raw_facts = manuscript_checks.raw_identifier_findings(tex, [])
            assert len(raw_facts) == len(findings)
            assert all(fact["code"] == manuscript_checks.RAW_IDENTIFIER_IN_PROSE for fact in raw_facts)

    def test_item_bank_codes_flagged_even_in_measures_parenthetical(
        self, tmp_path: Path
    ) -> None:
        folder, record = _activate(tmp_path)
        tex = (
            "\\section{Measures}\n"
            "Confidence solving equations (ST290Q01WA) and math difficulty (BSBM19A) were measured.\n"
        )
        with rr.activated(folder, record):
            findings = manuscript_checks.check_variable_names(tex, [])
            msgs = [f.message for f in findings if f.code == "MS_VARIABLE_NAME_IN_PROSE"]
            assert any("item-bank code 'ST290Q01WA'" in m for m in msgs), msgs
            assert any("item-bank code 'BSBM19A'" in m for m in msgs), msgs

    def test_pdf_only_fallback_and_input_table_catch_non_nces_codes(
        self, tmp_path: Path
    ) -> None:
        folder, record = _activate(tmp_path)
        tables_dir = folder / "tables"
        tables_dir.mkdir(parents=True, exist_ok=True)
        (tables_dir / "tab_subgroups.tex").write_text(
            "\\begin{table}\n\\caption{Subgroup Estimates}\n"
            "\\begin{tabular}{lr}\n"
            "ESCS & 0.25 \\\\\n"
            "W\\_FSTUWT & 1.00 \\\\\n"
            "BSBM19A & 0.14 \\\\\n"
            "ST004D01T\\_Female & 0.12 \\\\\n"
            "ESCS_High & 0.09 \\\\\n"
            "\\end{tabular}\n\\end{table}\n",
            encoding="utf-8",
        )
        tex = "\\section{Results}\n\\input{tables/tab_subgroups.tex}\n"
        with rr.activated(folder, record):
            pdf_findings = manuscript_checks.check_variable_names(
                "",
                [
                    "Page 1 mentions ESCS, BSBM19A, school_code, and ST004D01T_Female "
                    "alongside STEM, IEA, and age."
                ],
            )
            pdf_msgs = [(f.code, f.message) for f in pdf_findings]
            assert any(c == "MS_VARIABLE_NAME_IN_PROSE" and "'ESCS'" in m for c, m in pdf_msgs)
            assert any(c == "MS_VARIABLE_NAME_IN_PROSE" and "item-bank code 'BSBM19A'" in m for c, m in pdf_msgs)
            # Declared lowercase underscore survey var emitted once (not duplicated as snake_case):
            school_hits = [(c, m) for c, m in pdf_msgs if "'school_code'" in m]
            assert len(school_hits) == 1, school_hits
            assert school_hits[0][0] == "MS_VARIABLE_NAME_IN_PROSE"
            # Encoded dummy emitted once:
            dummy_hits = [(c, m) for c, m in pdf_msgs if "'ST004D01T_Female'" in m]
            assert len(dummy_hits) == 1, dummy_hits
            assert dummy_hits[0][0] == "MS_PIPELINE_DERIVED_NAME"
            assert not any("'STEM'" in m or "'age'" in m or "'IEA'" in m for _, m in pdf_msgs)

            tab_findings = manuscript_checks.check_variable_names(tex, [], out_dir=folder)
            tab_var_msgs = [f.message for f in tab_findings if f.code == "MS_VARIABLE_NAME_IN_PROSE"]
            tab_der_msgs = [f.message for f in tab_findings if f.code == "MS_PIPELINE_DERIVED_NAME"]
            assert any("'ESCS'" in m for m in tab_var_msgs)
            assert any("'W_FSTUWT'" in m for m in tab_var_msgs)
            assert any("item-bank code 'BSBM19A'" in m for m in tab_var_msgs)
            assert any("'ST004D01T_Female'" in m for m in tab_der_msgs)
            assert any("'ESCS_High'" in m for m in tab_der_msgs)


class TestFiguresTablesAndDisplayChecks:
    def test_figure_checks_raw_code_matches_catches_non_nces_without_duplicates(
        self, tmp_path: Path
    ) -> None:
        folder, record = _activate(tmp_path)
        with rr.activated(folder, record):
            assert "ESCS" in figure_checks.raw_code_matches("Effect of ESCS on math")
            assert "ASBG01" in figure_checks.raw_code_matches("ASBG01 Student gender")
            assert "BSBM19A" in figure_checks.raw_code_matches("Item BSBM19A loading")
            assert "BSMMAT01" in figure_checks.raw_code_matches("Outcome BSMMAT01")
            # ST004D01T matches both _RAW_CODE_PATTERNS[0] and active pattern: reported once, not twice.
            assert figure_checks.raw_code_matches("Feature ST004D01T") == ["ST004D01T"]
            # Clean labels and safe acronyms pass cleanly.
            assert figure_checks.raw_code_matches("Socioeconomic status across STEM IEA age groups (CFI)") == []

    def test_table_checks_identifier_matches_and_collect_display_catch_non_nces(
        self, tmp_path: Path
    ) -> None:
        folder, record = _activate(tmp_path)
        (folder / "fig_subgroups.json").write_text(
            json.dumps(
                {
                    "apa_title": "Achievement Gaps by ESCS and ASBG01",
                    "note": "Weighted by W_FSTUWT.",
                }
            ),
            encoding="utf-8",
        )
        tex = "\\section{Results}\nValues used \\texttt{CNT} for country filtering.\n"
        with rr.activated(folder, record):
            m_raw = table_checks._identifier_matches("ESCS and ASBG01 and BSMMAT01", [])
            assert ("raw code", "ESCS") in m_raw
            assert ("raw code", "ASBG01") in m_raw
            assert ("raw code", "BSMMAT01") in m_raw
            m_enc = table_checks._identifier_matches("ESCS_High", [])
            assert ("raw code", "ESCS_High") in m_enc
            m_pref = table_checks._identifier_matches("Figure 1 plots ASBG01 Student gender.", [])
            assert any(kind == "respelled variable code" and "ASBG01" in tok for kind, tok in m_pref)
            assert table_checks._identifier_matches("Student age and STEM score (CFI, ISCED)", []) == []

            display_findings = table_checks._collect_identifier_in_display(
                str(folder), tex, {}, [], []
            )
            msgs = [f["message"] for f in display_findings if f["code"] == table_checks.IDENTIFIER_IN_DISPLAY]
            for tok in ("ESCS", "ASBG01", "W_FSTUWT", "CNT"):
                assert any(repr(tok) in m for m in msgs), (tok, msgs)

    def test_tables_validate_apa_readable_covariate_and_display_label(
        self, tmp_path: Path
    ) -> None:
        folder, record = _activate(tmp_path)
        tex_table = (
            "\\begin{table}\n\\caption{Estimates}\n\\begin{tabular}{lr}\n"
            "\\toprule\nPredictor & Estimate \\\\\n\\midrule\n"
            "ESCS & 0.14 \\\\\nASBG01 & 0.08 \\\\\nW\\_FSTUWT & 1.00 \\\\\n"
            "\\bottomrule\n\\end{tabular}\n\\end{table}\n"
        )
        with rr.activated(folder, record):
            findings = tables.validate_apa_table(tex_table)
            raw_hits = [f for f in findings if f["code"] == tables.APA_TABLE_RAW_CODE]
            assert len(raw_hits) == 3, raw_hits
            assert any("ESCS" in f["message"] for f in raw_hits)
            assert any("ASBG01" in f["message"] for f in raw_hits)
            assert any("W_FSTUWT" in f["message"] for f in raw_hits)

            # _readable_covariate refuses unmapped non-NCES codes and encoded dummies
            assert tables._readable_covariate("ESCS", {}) is None
            assert tables._readable_covariate("ASBG01_1", {}) is None
            assert tables._readable_covariate("age", {}) == "Age"

            # display_variable_label strips active prefix & resolves embedded ESCS
            lmap = {"ESCS": "Socioeconomic status"}
            assert tables.display_variable_label("ESCSQ5", "Quintile coding of ESCS", lmap) == (
                "Socioeconomic status (quintile coding)"
            )
            assert tables.display_variable_label("ASBG01", "ASBG01 Student gender", lmap) == (
                "Student gender"
            )

    def test_figure_contract_helpers_catch_non_nces_codes(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        folder, record = _activate(tmp_path)
        with rr.activated(folder, record):
            assert figure_contract._readable_feature("ESCS", {}) is None
            assert figure_contract._readable_feature("ASBG01_Female", {}) is None
            assert figure_contract._readable_feature("age", {}) == "age"
            assert figure_contract._label_embeds_raw_code("Quintile coding of ESCS") is True
            assert figure_contract._label_embeds_raw_code("Index of ASBG01") is True
            assert figure_contract._label_embeds_raw_code("Socioeconomic status") is False
            assert figure_contract._clean_scale_label("ANXMAT") == ""
            assert figure_contract._clean_scale_label("Scale of ANXMAT") == ""
            assert figure_contract._clean_scale_label("Mathematics anxiety") == "Mathematics anxiety"
            # Direct raw_codes check in _label_embeds_raw_code works even if plot_helpers returns False.
            monkeypatch.setattr(plot_helpers, "looks_like_raw_code", lambda _t: False)
            assert figure_contract._label_embeds_raw_code("Quintile coding of ESCS") is True

    def test_reader_labels_strips_active_prefix_and_embedded_non_nces_code(
        self, tmp_path: Path
    ) -> None:
        folder, record = _activate(tmp_path)
        with rr.activated(folder, record):
            lmap = {"ESCS": "Socioeconomic status"}
            assert reader_labels.reader_label("ESCSQ5", "Quintile coding of ESCS", labels=lmap) == (
                "Socioeconomic status (quintile coding)"
            )
            assert reader_labels.reader_label("ASBG01", "ASBG01 Student gender", labels=lmap) == (
                "Student gender"
            )


class TestPlotHelpersHostAndSandbox:
    def test_plot_helpers_host_path_rejects_non_nces_codes(self, tmp_path: Path) -> None:
        folder, record = _activate(tmp_path)
        with rr.activated(folder, record):
            for bad in ("ESCS", "ASBG01", "BSBM19A", "BSMMAT01", "ST004D01T", "ESCS_High", "CNT"):
                assert plot_helpers.looks_like_raw_code(bad) is True, bad
            for ok in ("Socioeconomic status", "Student age and grade", "STEM GPA", "CFI", "IEA", "ISCED"):
                assert plot_helpers.looks_like_raw_code(ok) is False, ok
            with pytest.raises(plot_helpers.PlotContractError):
                plot_helpers._clean_estimand("effect of ESCS")
            with pytest.raises(plot_helpers.PlotContractError):
                plot_helpers._clean_model("ASBG01")

    def test_plot_helpers_sandbox_fallback_reads_manifest_and_report_when_src_absent(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        sandbox_dir = tmp_path / "sandbox_gen"
        sandbox_dir.mkdir()
        (sandbox_dir / "registry.yaml").write_text("name: gen_sandbox_demo\n", encoding="utf-8")
        (sandbox_dir / "data_manifest.json").write_text(
            json.dumps(
                {
                    "source_kind": "sav",
                    "columns": {
                        "ESCS": {"n_missing": 0},
                        "ASBG01": {"n_missing": 0},
                        "age": {"n_missing": 0},
                        "STEM": {"n_missing": 0},
                        "IEA": {"n_missing": 0},
                        "ISCED": {"n_missing": 0},
                    },
                    "spec_variables": {"PV1MATH": {"role": "outcome", "present": True}},
                    "file_value_labels": {"ST004D01T": {"1": "Female"}},
                    "subset": {"variable": "CNT", "value": "USA"},
                }
            ),
            encoding="utf-8",
        )
        (sandbox_dir / "data_report.json").write_text(
            json.dumps(
                {
                    "item_labels": {"BSBM19A": "I usually do well in math"},
                    "value_labels": {"ANXMAT": {"1": "Low"}},
                }
            ),
            encoding="utf-8",
        )
        plot_helpers._SANDBOX_CODE_CACHE.clear()
        monkeypatch.chdir(sandbox_dir)
        real_import = builtins.__import__

        def _block_raw_codes(name: str, globals_arg=None, locals_arg=None, fromlist=(), level: int = 0):
            if name == "src" and fromlist and "raw_codes" in fromlist:
                raise ImportError("simulated sandbox without src package")
            if name == "src.raw_codes":
                raise ImportError("simulated sandbox without src package")
            return real_import(name, globals_arg, locals_arg, fromlist, level)

        monkeypatch.setattr(builtins, "__import__", _block_raw_codes)
        for bad in ("ESCS", "ASBG01", "BSBM19A", "ESCS_High", "PV1MATH", "ST004D01T", "CNT", "ANXMAT"):
            assert plot_helpers.looks_like_raw_code(bad) is True, bad
        for ok in ("Student age in STEM", "IEA study", "ISCED level"):
            assert plot_helpers.looks_like_raw_code(ok) is False, ok

        # Hand-written sandbox dir (no registry.yaml) stays untouched.
        hw_dir = tmp_path / "sandbox_hw"
        hw_dir.mkdir()
        (hw_dir / "data_manifest.json").write_text(
            json.dumps({"columns": {"ESCS": {"n_missing": 0}}}), encoding="utf-8"
        )
        monkeypatch.chdir(hw_dir)
        assert plot_helpers.looks_like_raw_code("ESCS") is False


class TestRewriteProseAndProblemFormulator:
    def test_rewrite_contract_locks_non_nces_variable_codes_whole(self, tmp_path: Path) -> None:
        folder, record = _activate(tmp_path)
        text = "Student gender (ST004D01T) and status (ESCS) and item (ASBG01) predicted math."
        with rr.activated(folder, record):
            masked, mapping = rewrite_contract.protect(text)
            locked_values = set(mapping.values())
            assert "ST004D01T" in locked_values
            assert "ESCS" in locked_values
            assert "ASBG01" in locked_values
            assert rewrite_contract.unmask(masked, mapping) == text

    def test_prose_checks_recognizes_active_item_and_stem_batteries(self, tmp_path: Path) -> None:
        folder, record = _activate(tmp_path)
        sent_stem = "The BSBM19 battery had strong unidimensionality."
        sent_cap = "The BSBM19 Mathematics battery showed high reliability."
        sent_pisa = "The ST290 battery showed consistent loadings."
        sent_pipe = "The four-estimator battery ran across all models."
        with rr.activated(folder, record):
            for sent in (sent_stem, sent_cap, sent_pisa):
                pos = sent.lower().index("battery")
                assert prose_checks._battery_is_pipeline(sent, pos, pos + len("battery")) is False
            pos_p = sent_pipe.lower().index("battery")
            assert prose_checks._battery_is_pipeline(sent_pipe, pos_p, pos_p + len("battery")) is True

    def test_problem_formulator_select_best_honors_explicit_non_nces_outcome(
        self,
    ) -> None:
        pf = ProblemFormulator.__new__(ProblemFormulator)
        pf.task_template = types.SimpleNamespace(
            validate_research_spec=lambda spec, reg, adapter: []
        )
        pf.dataset_adapter = None
        reg = _pisa_timss_registry()
        candidates = [
            {"outcome_variable": "PV1MATH", "novelty_score_self_assessment": 3},
            {"outcome_variable": "BSMMAT01", "novelty_score_self_assessment": 5},
        ]
        # Higher novelty (BSMMAT01) wins when prompt names no outcome:
        assert pf._select_best_candidate(candidates, reg, [], "Study math achievement.") == 1
        # Explicit PISA variable PV1MATH in prompt overrides novelty and picks candidate 0:
        assert pf._select_best_candidate(
            candidates, reg, [], "Predict PV1MATH from ESCS and ST004D01T."
        ) == 0


class TestSandboxIsolationAndLoudErrors:
    def test_sandbox_modules_do_not_name_registry_resolver_and_add_no_imports(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        for rel in (
            "src/analysis_helpers.py",
            "src/r_bridge.py",
            "src/reader_labels.py",
            "src/plot_helpers.py",
        ):
            assert "registry_resolver" not in (REPO_ROOT / rel).read_text(encoding="utf-8"), rel
        spec = importlib.util.spec_from_file_location(
            "scan_sandbox_imports_b58", REPO_ROOT / "scripts" / "scan_sandbox_imports.py"
        )
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, spec.name, mod)
        spec.loader.exec_module(mod)
        manifest = mod.derive(REPO_ROOT)
        assert "raw_codes" not in manifest.python_modules
        assert "registry_resolver" not in manifest.python_modules
        assert "src/plot_helpers.py" not in manifest.python_provenance.get("yaml", ())
        assert "src/reader_labels.py" not in manifest.python_provenance.get("yaml", ())

    def test_corrupt_active_registry_raises_run_registry_error_loudly(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        folder, record = _activate(tmp_path)
        assert rr.active() is None
        raw_codes.clear_cache()
        monkeypatch.setattr(
            rr,
            "_ACTIVE",
            rr.ActiveRegistry(
                run_dir=str(folder),
                path=str(folder / rr.REGISTRY_FILE),
                sha256="corrupt_sha_0001",
                name="gen_pisa_timss_demo",
                record=record,
                data=b":::not_valid_yaml:\n  - [unclosed",
            ),
        )
        with pytest.raises(rr.RunRegistryError):
            raw_codes.active_code_set()
        with pytest.raises(rr.RunRegistryError):
            plot_helpers.looks_like_raw_code("ESCS")
        with pytest.raises(rr.RunRegistryError):
            figure_contract._label_embeds_raw_code("Quintile coding of ESCS")
        with pytest.raises(rr.RunRegistryError):
            reader_labels.reader_label("ESCSQ5", "Quintile coding of ESCS")

    def test_declared_names_reads_generated_documented_weights_and_tier3_rules(
        self, tmp_path: Path
    ) -> None:
        # Batch 59 generated registries keep weights.available=False and store
        # documented weights/jackknife design + Tier-3 exact_matches separately.
        gen_reg = {
            "name": "gen_pisa_b59b_demo",
            "data_file": "PISA_2022/data/CY08MSP_STU_QQQ.SAV",
            "levels": {"student": 4552},
            "subset": {"variable": "CNT", "value": "USA"},
            "survey_design": {
                "weights": {"available": False},
                "replicate_weights": {"available": False},
                "documented_primary_weight": "W_FSTUWT",
                "documented_weights": ["SENWT"],
                "documented_replicate_design": {
                    "kind": "jackknife_pair",
                    "zone_variable": "JKZONE",
                    "replicate_code_variable": "JKREP",
                },
                "cluster": {"available": True, "id_variable": "CNTSCHID"},
                "id_variable": "CNTSTUID",
            },
            "tier3_exclusion_rules": {
                "exact_matches": ["W_FSTURWT1", "W_FSTURWT80", "TOTWGT"],
            },
            "variables": {
                "outcomes": [],
                "predictors": {
                    "demographic": [
                        {"name": "ST004D01T", "label": "Student gender"},
                    ]
                },
            },
        }
        folder, record = _activate(tmp_path, gen_reg)
        with rr.activated(folder, record):
            codes = raw_codes.active_code_set()
            assert codes is not None
            for expected in (
                "W_FSTUWT",
                "SENWT",
                "JKZONE",
                "JKREP",
                "W_FSTURWT1",
                "W_FSTURWT80",
                "TOTWGT",
                "CNTSCHID",
                "CNTSTUID",
                "CNT",
            ):
                assert expected in codes.survey_codes, expected
                assert raw_codes.search_active_code(f"Using {expected} in results.") is not None, expected
