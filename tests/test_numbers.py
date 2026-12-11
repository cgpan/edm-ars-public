"""The number-integrity contract: path keys, semantic types, binding checks.

The first version of this module generated hashed macros
(\numResultsMeasurementResultsPCttItemhgdkem). That stopped invented numbers
and produced a worse failure: with no meaning in the name, a model bound a CTT
item statistic to the word "Female" and CTT item statistics to the label
"Delta R-squared" (LSAR: FATAL internal inconsistency). These tests pin the
replacement contract:

* the key IS the artifact path, so the meaning is readable in the manuscript;
* every key carries a type, and the type decides the formatting;
* an unknown key is a compile error, not a blank;
* a sentence whose wording contradicts its key's type is reported.
"""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

from src.numbers import (
    BOUNDED,
    COUNT,
    FIT,
    GENERAL,
    P_VALUE,
    binding_findings,
    check_macro_usage,
    classify,
    identical_value_findings,
    inventory,
    render_macros,
    subgroup_sum_findings,
    verified_numbers_block,
)

RESULTS = {
    "measurement_results": {
        "P1_ctt": {"items": [{"item_total_r_n": 10744, "r": 0.342}]},
    },
    "dif": {"BYS89A": {"delta_r2": 0.0123, "p": 0.0004}},
    "cfa": {"rmsea": 0.0412, "cfi": 0.951},
    "best_model": "logit",
}
DATA = {
    "analytic_n": 19125,
    "category_counts": {"bys_a": {"Female": {"n": 9880}, "Male": {"n": 9245}}},
}


class TestInventory:
    def test_keys_are_the_artifact_paths(self) -> None:
        keys = [e.key for e in inventory(RESULTS, DATA)]
        assert "results.cfa.rmsea" in keys
        assert "data_report.analytic_n" in keys

    def test_no_hashed_names_remain(self) -> None:
        for entry in inventory(RESULTS, DATA):
            assert entry.key == entry.source

    def test_keys_are_unique_and_sorted(self) -> None:
        keys = [e.key for e in inventory(RESULTS, DATA)]
        assert keys == sorted(keys)
        assert len(keys) == len(set(keys))

    def test_strings_and_booleans_are_not_numbers(self) -> None:
        assert "results.best_model" not in [e.key for e in inventory(RESULTS, DATA)]

    def test_nan_and_infinity_are_skipped(self) -> None:
        entries = inventory({"x": float("nan"), "y": float("inf"), "z": 1.0})
        assert [e.key for e in entries] == ["results.z"]

    def test_the_cap_is_applied_to_a_stable_order(self) -> None:
        many = {f"k{i:03d}": float(i) for i in range(300)}
        first = [e.key for e in inventory(many, max_macros=10)]
        second = [e.key for e in inventory(many, max_macros=10)]
        assert first == second and len(first) == 10


class TestTypes:
    @pytest.mark.parametrize(
        "key,expected",
        [
            ("data_report.analytic_n", COUNT),
            ("results.measurement_results.P1_ctt.items.0.item_total_r_n", COUNT),
            ("results.dif.BYS89A.p", P_VALUE),
            ("results.cfa.rmsea", FIT),
            ("results.cfa.cfi", FIT),
            ("results.dif.BYS89A.delta_r2", BOUNDED),
            ("results.measurement_results.P1_ctt.items.0.r", BOUNDED),
            ("results.model.auc", BOUNDED),
            ("results.model.beta", GENERAL),
            ("results.model.se", GENERAL),
        ],
    )
    def test_classification(self, key: str, expected: str) -> None:
        assert classify(key) == expected

    def test_counts_are_integers_with_separators(self) -> None:
        entry = next(e for e in inventory(RESULTS, DATA) if e.key == "data_report.analytic_n")
        assert entry.rendered == "19{,}125"

    def test_bounded_values_lose_the_leading_zero(self) -> None:
        entry = next(e for e in inventory(RESULTS) if e.key == "results.cfa.rmsea")
        assert entry.rendered == ".041"
        cfi = next(e for e in inventory(RESULTS) if e.key == "results.cfa.cfi")
        assert cfi.rendered == ".951"  # fit indices keep three decimals

    def test_a_negative_bounded_value_keeps_a_true_minus_and_the_sign(self) -> None:
        # Phase 1d §2.2: a negative value carries a true minus (rendered as
        # U+2212 by pdflatex), not an ASCII hyphen. The bounded type still
        # drops the leading zero.
        entry = inventory({"r": -0.25})[0]
        assert entry.rendered == "\\ensuremath{-}.25"

    def test_p_values_get_three_decimals(self) -> None:
        entry = next(e for e in inventory(RESULTS) if e.key == "results.dif.BYS89A.p")
        assert entry.rendered == ".000"  # the Writer must write p < .001 for this

    def test_unbounded_values_keep_the_leading_zero(self) -> None:
        assert inventory({"mean": 0.75})[0].rendered == "0.75"


class TestRender:
    def test_every_key_is_defined_exactly_once(self) -> None:
        entries = inventory(RESULTS, DATA)
        tex = render_macros(entries)
        for entry in entries:
            assert tex.count(r"\csname num@" + entry.key + r"\endcsname{") == 1

    def test_the_value_command_is_defined_with_a_guard(self) -> None:
        tex = render_macros(inventory(RESULTS))
        assert r"\providecommand{\val}[1]{%" in tex
        assert r"\ifcsname num@#1\endcsname" in tex
        assert r"\errmessage{Unknown number key: #1}" in tex

    def test_provenance_is_a_comment(self) -> None:
        tex = render_macros(inventory(RESULTS))
        assert "% results.cfa.rmsea  [fit]" in tex

    def test_the_prompt_block_is_a_table_with_meanings(self) -> None:
        block = verified_numbers_block(inventory(RESULTS, DATA))
        assert "| key | meaning | value | type |" in block
        assert "data_report.analytic_n" in block
        assert r"\val{" in block and "cite the key exactly" in block

    def test_no_numbers_means_no_numeric_claim(self) -> None:
        block = verified_numbers_block([])
        assert "Do not report any numeric result" in block


class TestUsageCheck:
    def test_unknown_key_is_reported(self) -> None:
        entries = inventory(RESULTS)
        usage = check_macro_usage(r"n = \val{results.nope}", entries)
        assert usage["unknown"] == ["results.nope"]
        assert usage["ok"] is False

    def test_unused_key_is_informational_only(self) -> None:
        entries = inventory(RESULTS)
        usage = check_macro_usage(r"\val{results.cfa.rmsea}", entries)
        assert usage["ok"] is True
        assert "results.cfa.rmsea" not in usage["unused"]

    def test_a_correct_manuscript_is_clean(self) -> None:
        entries = inventory(RESULTS)
        tex = "RMSEA = \\val{results.cfa.rmsea}, p = \\val{results.dif.BYS89A.p}."
        usage = check_macro_usage(tex, entries)
        assert usage["ok"] and usage["used"] == 2


class TestBindingChecks:
    def test_a_count_cited_as_a_statistic_is_flagged(self) -> None:
        entries = inventory(RESULTS, DATA)
        tex = "The model achieved R2 = \\val{data_report.analytic_n}."
        codes = [f["code"] for f in binding_findings(tex, entries)]
        assert "NUM_BINDING_COUNT_AS_STATISTIC" in codes

    def test_a_statistic_cited_as_a_sample_size_is_flagged(self) -> None:
        entries = inventory(RESULTS, DATA)
        tex = "The sample size (n = \\val{results.cfa.rmsea}) was large."
        codes = [f["code"] for f in binding_findings(tex, entries)]
        assert "NUM_BINDING_STATISTIC_AS_COUNT" in codes

    def test_a_correct_binding_is_not_flagged(self) -> None:
        entries = inventory(RESULTS, DATA)
        tex = "The RMSEA was \\val{results.cfa.rmsea}. The analytic sample was n = \\val{data_report.analytic_n}."
        assert binding_findings(tex, entries) == []

    def test_subgroup_counts_that_do_not_sum_are_flagged(self) -> None:
        data = {
            "category_counts": {"bys_a": {"Female": {"n": 100}, "Male": {"n": 90}}},
            "n_total": 200,
        }
        findings = subgroup_sum_findings(inventory({}, data))
        assert findings and findings[0]["summed"] == 190 and findings[0]["total"] == 200

    def test_subgroup_counts_that_do_sum_are_clean(self) -> None:
        data = {
            "category_counts": {"bys_a": {"Female": {"n": 100}, "Male": {"n": 90}}},
            "n_total": 190,
        }
        assert subgroup_sum_findings(inventory({}, data)) == []

    def test_identical_values_for_unrelated_quantities_are_flagged(self) -> None:
        entries = inventory({"cfa": {"rmsea": 0.05}, "model": {"se": 0.05}})
        findings = identical_value_findings(entries)
        assert findings and set(findings[0]["keys"]) == {
            "results.cfa.rmsea",
            "results.model.se",
        }


@pytest.mark.skipif(shutil.which("pdflatex") is None, reason="pdflatex not on PATH")
class TestCompile:
    def _compile(self, work: Path, name: str, body: str) -> tuple[int, list[str]]:
        (work / f"{name}.tex").write_text(body)
        subprocess.run(
            ["pdflatex", "-interaction=nonstopmode", f"{name}.tex"],
            cwd=work,
            capture_output=True,
            timeout=120,
        )
        log = (work / f"{name}.log").read_text(errors="replace")
        return len([l for l in log.splitlines() if l.startswith("!")]), log.splitlines()

    def test_a_known_key_renders(self, tmp_path: Path) -> None:
        (tmp_path / "numbers.tex").write_text(render_macros(inventory(RESULTS, DATA)))
        body = (
            r"\documentclass{article}" + "\n"
            r"\IfFileExists{numbers.tex}{\input{numbers}}{}" + "\n"
            r"\begin{document}" + "\n"
            r"RMSEA = \val{results.cfa.rmsea}, n = "
            r"\val{data_report.analytic_n}." + "\n"
            r"\end{document}"
        )
        errors, _ = self._compile(tmp_path, "good", body)
        assert errors == 0

    def test_an_unknown_key_fails_the_compile(self, tmp_path: Path) -> None:
        (tmp_path / "numbers.tex").write_text(render_macros(inventory(RESULTS)))
        body = (
            r"\documentclass{article}" + "\n"
            r"\IfFileExists{numbers.tex}{\input{numbers}}{}" + "\n"
            r"\begin{document}" + "\n"
            r"n = \val{results.cfa.typo}." + "\n"
            r"\end{document}"
        )
        errors, lines = self._compile(tmp_path, "bad", body)
        assert errors >= 1
        assert any("Unknown number key" in line for line in lines)
