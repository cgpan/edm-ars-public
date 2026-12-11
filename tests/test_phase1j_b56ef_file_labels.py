"""Batch 56e+f: file value label folding, manifest labels, Data Engineer context, C7, and 55c review gaps.

Tests:
- ``spss_extraction.fold_file_label`` folding, control/format stripping, and 80-char cap.
- Treatment missing-reason labels folded and capped through ``extract_spss_input``.
- SPSS manifest ``file_value_labels`` and ``file_value_labels_left_out`` (and absence on CSV runs).
- ``DataEngineer._value_label_context`` and ``_build_user_message`` for SPSS, CSV,
  missing/malformed, and non-SPSS manifests.
- C7 wording in ``DataEngineer._emptied_codes_sentence`` and 55c review gaps
  (C1, C2, C3, C4, C6, C11).

Synthetic SPSS/CSV files in ``tmp_path`` and stand-in objects only. No model call,
no network, no write outside ``tmp_path``.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pandas as pd
import pyreadstat
import pytest

from src import registry_resolver as rr
from src import spss_extraction as se
from src.agents.data_engineer import DataEngineer
from src.data_extraction import extract_analytic_input
from src.dataset_adapter import GeneratedDatasetAdapter


@pytest.fixture(autouse=True)
def no_run_registry_left_active():
    """A test that leaves a run registry active fails."""
    assert rr.active() is None, "a run registry was active before this test began"
    yield
    left = rr.active()
    if left is not None:
        rr._ACTIVE = None
        pytest.fail(
            "this test left a run registry active (run folder " + left.run_dir + ")"
        )


CSV_RULE = (
    "in a continuous variable, -8 and -9; in a continuous variable that "
    "has a range in the registry, every whole negative number below "
    "that range; and the codes a variable's own registry entry lists."
)
CSV_TAIL = (
    " In a continuous variable that has no range in the registry, a "
    "reserved code other than -8 and -9 is still a number in the file. "
    "In a categorical or binary variable the missing-value labels "
    "(text) are empty cells too and are not listed here; where such a "
    "variable is stored as numbers, a reserved code may still be a "
    "number in the file: read the variable's codes in the registry."
)
SPSS_RULE = (
    "in every variable, the values and the ranges the data file itself "
    "declares as missing, the codes a variable's own registry entry lists, "
    "and in a text variable a blank value."
)
SPSS_TAIL = (
    " A value the file does not declare as missing and the registry does "
    "not list is a value."
)


def _sav(
    path: Path,
    columns: dict[str, list[Any]],
    *,
    value_labels: dict[str, dict[Any, str]] | None = None,
    missing: dict[str, list[Any]] | None = None,
    compress: bool = False,
) -> Path:
    pyreadstat.write_sav(
        pd.DataFrame(columns),
        str(path),
        variable_value_labels=value_labels or None,
        missing_ranges=missing or None,
        compress=compress,
    )
    return path


def _registry(
    *,
    name: str = "gen_labels",
    data_file: str = "sample.sav",
    n_students: int = 6,
    variables: dict[str, Any] | None = None,
    derived_variables: dict[str, Any] | None = None,
) -> dict[str, Any]:
    reg: dict[str, Any] = {
        "name": name,
        "data_file": data_file,
        "levels": {"student": n_students},
        "survey_design": {"replicate_weights": {"available": False}},
        "variables": variables
        if variables is not None
        else {
            "outcomes": [{"name": "passed", "type": "binary"}],
            "predictors": {
                "background": [
                    {"name": "score", "type": "continuous", "range": [0, 100]},
                ],
            },
        },
    }
    if derived_variables is not None:
        reg["derived_variables"] = derived_variables
    return reg


def _run(
    raw: Path,
    *,
    kind: str = "sav",
    spec: dict[str, Any],
    reg: dict[str, Any],
    out_dir: Path,
):
    return se.extract_spss_input(
        dataset_name=reg["name"],
        raw_path=str(raw),
        kind=kind,
        spec=copy.deepcopy(spec),
        registry=copy.deepcopy(reg),
        output_dir=str(out_dir),
        adapter=GeneratedDatasetAdapter(copy.deepcopy(reg), "ab" * 32),
        run_registry=None,
    )


def _stand_in_de(
    folder: Path,
    manifest: Any | None = None,
    *,
    raw_text: str | None = None,
) -> DataEngineer:
    folder.mkdir(parents=True, exist_ok=True)
    if raw_text is not None:
        (folder / "data_manifest.json").write_text(raw_text, encoding="utf-8")
    elif manifest is not None:
        (folder / "data_manifest.json").write_text(
            json.dumps(manifest), encoding="utf-8"
        )
    de = object.__new__(DataEngineer)
    de.ctx = SimpleNamespace(output_dir=str(folder))
    return de


def _stand_in_de_message(
    folder: Path,
    *,
    frame_data: dict[str, list[Any]],
    spec: dict[str, Any],
    manifest: Any | None = None,
    raw_text: str | None = None,
    registry: dict[str, Any] | None = None,
) -> DataEngineer:
    folder.mkdir(parents=True, exist_ok=True)
    csv_path = folder / "analytic_input.csv"
    df = pd.DataFrame(frame_data)
    df.to_csv(csv_path, index=False)
    manifest_path = folder / "data_manifest.json"
    if raw_text is not None:
        manifest_path.write_text(raw_text, encoding="utf-8")
    elif manifest is not None:
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    de = object.__new__(DataEngineer)
    de.ctx = SimpleNamespace(output_dir=str(folder))
    de._spec = copy.deepcopy(spec)
    de._registry = copy.deepcopy(registry) if registry is not None else {}
    de._extraction = SimpleNamespace(
        path=str(csv_path),
        manifest_path=str(manifest_path),
        n_rows=len(df),
        n_columns=len(df.columns),
        columns=list(df.columns),
    )
    de._extraction_failed = None
    de._derived_manifest = lambda: {}
    return de


class TestFoldFileLabel:
    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            pytest.param(None, None, id="none"),
            pytest.param("Strongly agree", "Strongly agree", id="plain"),
            pytest.param("line_a\nline_b", "line_a line_b", id="newline"),
            pytest.param("line_a \n line_b", "line_a line_b", id="newline_with_spaces"),
            pytest.param("col_a\tcol_b", "col_a col_b", id="tab"),
            pytest.param("line_a\r\nline_b", "line_a line_b", id="crlf"),
            pytest.param("zero\u200bwidth", "zerowidth", id="zwsp_cf"),
            pytest.param("dir\u202emark\u200f", "dirmark", id="bidi_cf"),
            pytest.param("\ufeffbom\u200eleft", "bomleft", id="bom_lrm_cf"),
            pytest.param("non\u00a0breaking", "non breaking", id="nbsp"),
            pytest.param("line\u2028sep", "line sep", id="line_sep"),
            pytest.param(
                "  leading   and   trailing  ",
                "leading and trailing",
                id="leading_trailing_runs",
            ),
            pytest.param("", None, id="empty"),
            pytest.param(
                "   \n\t\r\u200b\u202e\u00a0\u2028  ",
                None,
                id="folds_to_empty",
            ),
            pytest.param("a" * 80, "a" * 80, id="exact_80"),
            pytest.param("a" * 81, "a" * 77 + "...", id="len_81_capped"),
            pytest.param(
                "a" * 76 + " " + "b" * 10,
                "a" * 76 + "...",
                id="cap_rstrips_space",
            ),
            pytest.param(42, "42", id="int_number"),
            pytest.param(3.5, "3.5", id="float_number"),
            pytest.param(
                "mix\n\t\r\u200b\u202e \u00a0\u2028 end",
                "mix end",
                id="combined_controls_and_spaces",
            ),
            pytest.param("bell\x07ring", "bellring", id="bel_removed"),
            pytest.param("esc\u001b[0m", "esc[0m", id="esc_removed"),
            pytest.param("del\x7fete", "delete", id="del_removed"),
            pytest.param("csi\x9bx", "csix", id="c1_control_removed"),
            pytest.param("vertical\x0btab", "vertical tab", id="vt_becomes_space"),
            pytest.param("form\x0cfeed", "form feed", id="ff_becomes_space"),
            pytest.param("next\x85line", "next line", id="nel_becomes_space"),
        ],
    )
    def test_fold_file_label(self, raw: Any, expected: str | None) -> None:
        assert se.fold_file_label(raw) == expected

    def test_fold_file_label_in_public_all(self) -> None:
        assert "fold_file_label" in se.__all__


class TestSpssTreatmentReasonFolding:
    def test_treatment_reason_labels_folded_and_capped(self, tmp_path: Path) -> None:
        long_label = "Declined to answer " + "x" * 101
        assert len(long_label) == 120
        raw = _sav(
            tmp_path / "fold_reasons.sav",
            {
                "score": [50.0, 60.0, 70.0, 80.0, 55.0, 65.0, 75.0],
                "treated": [0.0, 1.0, 0.0, 1.0, -9.0, 98.0, 99.0],
                "grade": [9.0, 10.0, 11.0, 12.0, 9.0, 10.0, 11.0],
            },
            missing={"treated": [-9.0, 98.0, 99.0]},
            value_labels={
                "treated": {
                    0: "Control",
                    1: "Assigned",
                    -9: "Refused \n item\u200b",
                    98: "   \n\t\u200b  ",
                    99: long_label,
                },
            },
        )
        reg = _registry(
            name="gen_fold_reasons",
            data_file=raw.name,
            n_students=7,
            variables={
                "outcomes": [{"name": "score", "type": "continuous", "range": [0, 100]}],
                "treatments": [{"name": "treated", "type": "binary"}],
                "predictors": {"background": [{"name": "grade", "type": "ordinal"}]},
            },
        )
        spec = {
            "task_type": "causal_soo",
            "outcome_variable": "score",
            "treatment": {"variable": "treated"},
            "adjustment_set": ["grade"],
        }
        result = _run(raw, spec=spec, reg=reg, out_dir=tmp_path / "out_fold")
        manifest = json.loads(Path(result.manifest_path).read_text(encoding="utf-8"))
        facts = manifest["treatment_facts"]

        expected_capped = long_label[:77].rstrip() + "..."
        assert len(expected_capped) == 80
        assert facts["countable"] is True
        assert facts["source_column"] == "treated"
        assert facts["no_treatment_value_by_reason"] == [
            {"code": "-9", "n": 1, "label": "Refused item"},
            {"code": "98", "n": 1, "label": None},
            {"code": "99", "n": 1, "label": expected_capped},
        ]


class TestManifestValueLabels:
    @pytest.mark.parametrize(
        ("kind", "compress"),
        [
            pytest.param("sav", False, id="sav"),
            pytest.param("zsav", True, id="zsav"),
        ],
    )
    def test_spss_manifest_value_labels_and_left_out(
        self, tmp_path: Path, kind: str, compress: bool
    ) -> None:
        long_treat = "Treated arm " + "z" * 98
        raw = _sav(
            tmp_path / f"labels.{kind}",
            {
                "passed": [0.0, 1.0, 1.0, 0.0, 1.0, 0.0],
                "treated": [0.0, 1.0, 0.0, 1.0, 0.0, 1.0],
                "score": [50.0, 60.0, 70.0, 80.0, 55.0, 65.0],
                "band": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
                "region": ["B", "A", "B", "A", "C", "A"],
                "unused_pred": [1.0, 2.0, 1.0, 2.0, 1.0, 2.0],
            },
            value_labels={
                "passed": {1: "Passed \n exam", 0: "Did not\u200b pass"},
                "treated": {0: "Control", 1: long_treat},
                "band": {idx: f"Band {idx}" for idx in range(35, 0, -1)},
                "region": {
                    "C": "Central\tzone",
                    "A": "Area A",
                    "B": "Area\u00a0B",
                },
                "unused_pred": {1: "Unused one", 2: "Unused two"},
            },
            compress=compress,
        )
        reg = _registry(
            name=f"gen_manifest_labels_{kind}",
            data_file=raw.name,
            n_students=6,
            variables={
                "outcomes": [{"name": "passed", "type": "binary"}],
                "treatments": [{"name": "treated", "type": "binary"}],
                "predictors": {
                    "background": [
                        {"name": "score", "type": "continuous", "range": [0, 100]},
                        {"name": "band", "type": "ordinal"},
                        {"name": "region", "type": "categorical"},
                        {"name": "unused_pred", "type": "ordinal"},
                    ],
                },
            },
        )
        spec = {
            "task_type": "causal_soo",
            "outcome_variable": "passed",
            "treatment": {"variable": "treated"},
            "adjustment_set": ["score", "band", "region"],
        }
        result = _run(
            raw, kind=kind, spec=spec, reg=reg, out_dir=tmp_path / f"out_{kind}"
        )
        manifest = json.loads(Path(result.manifest_path).read_text(encoding="utf-8"))

        assert "value_labels" not in manifest
        assert "value_labels_left_out" not in manifest
        assert manifest["file_value_labels"] == {
            "band": {str(idx): f"Band {idx}" for idx in range(1, 31)},
            "passed": {"0": "Did not pass", "1": "Passed exam"},
            "region": {"A": "Area A", "B": "Area B", "C": "Central zone"},
            "treated": {"0": "Control", "1": long_treat[:77].rstrip() + "..."},
        }
        assert list(manifest["file_value_labels"]["band"].keys()) == [
            str(idx) for idx in range(1, 31)
        ]
        assert list(manifest["file_value_labels"]["passed"].keys()) == ["0", "1"]
        assert list(manifest["file_value_labels"]["region"].keys()) == ["A", "B", "C"]
        assert "score" not in manifest["file_value_labels"]
        assert "unused_pred" not in manifest["file_value_labels"]
        assert manifest["file_value_labels_left_out"] == {"band": 5}

    def test_spss_manifest_writes_empty_value_labels_keys(self, tmp_path: Path) -> None:
        raw = _sav(
            tmp_path / "unlabelled.sav",
            {
                "passed": [0, 1, 1, 0, 1, 0],
                "score": [50.0, 62.5, 75.0, 41.0, 88.0, 12.0],
            },
        )
        reg = _registry(name="gen_unlabelled", data_file=raw.name, n_students=6)
        spec = {
            "task_type": "prediction",
            "outcome_variable": "passed",
            "predictor_set": ["score"],
        }
        result = _run(raw, spec=spec, reg=reg, out_dir=tmp_path / "out_empty")
        manifest = json.loads(Path(result.manifest_path).read_text(encoding="utf-8"))

        assert "value_labels" not in manifest
        assert "value_labels_left_out" not in manifest
        assert "file_value_labels" in manifest
        assert "file_value_labels_left_out" in manifest
        assert manifest["file_value_labels"] == {}
        assert manifest["file_value_labels_left_out"] == {}

    def test_manifest_value_labels_sorting_and_cap_edges(self) -> None:
        value_labels_map = {
            "mixed": {
                10.0: "Ten",
                -2.0: "Neg two",
                1.5: "One half",
                "b": "Text b",
                "a": "Text a",
            },
            "exact_thirty": {idx: f"Code {idx}" for idx in range(30, 0, -1)},
            "thirty_one": {idx: f"Code {idx}" for idx in range(31, 0, -1)},
            "blank_only": {1.0: None, 2.0: " \n\t\u200b "},
        }
        roles = {
            "mixed": "predictor",
            "exact_thirty": "predictor",
            "thirty_one": "predictor",
            "blank_only": "predictor",
        }
        labels_out, left_out = se._manifest_value_labels(
            ["mixed", "exact_thirty", "thirty_one", "blank_only"],
            roles,
            value_labels_map,
        )

        assert list(labels_out["mixed"].keys()) == ["-2", "1.5", "10", "a", "b"]
        assert len(labels_out["exact_thirty"]) == 30
        assert "exact_thirty" not in left_out
        assert list(labels_out["thirty_one"].keys()) == [
            str(idx) for idx in range(1, 31)
        ]
        assert left_out == {"thirty_one": 1}
        assert "blank_only" not in labels_out
        assert "blank_only" not in left_out

    def test_csv_run_manifest_has_neither_value_labels_key(self, tmp_path: Path) -> None:
        raw = tmp_path / "sample.csv"
        pd.DataFrame(
            {
                "passed": [0, 1, 1, 0, 1, 0],
                "score": [50, -9, 75, -3, 88, 12],
                "group": ["a", "b", "Missing", "a", "c", "b"],
            }
        ).to_csv(raw, index=False)
        reg = _registry(
            name="gen_csv_no_labels",
            data_file="sample.csv",
            n_students=6,
            variables={
                "outcomes": [{"name": "passed", "type": "binary"}],
                "predictors": {
                    "background": [
                        {"name": "score", "type": "continuous", "range": [0, 100]},
                        {"name": "group", "type": "categorical"},
                    ],
                },
            },
        )
        spec = {
            "outcome_variable": "passed",
            "predictor_set": ["score", "group"],
        }
        result = extract_analytic_input(
            dataset_name="gen_csv_no_labels",
            raw_path=str(raw),
            spec=copy.deepcopy(spec),
            registry=copy.deepcopy(reg),
            output_dir=str(tmp_path / "out_csv"),
            adapter=GeneratedDatasetAdapter(copy.deepcopy(reg), "ab" * 32),
            run_registry=None,
        )
        manifest = json.loads(Path(result.manifest_path).read_text(encoding="utf-8"))

        assert "value_labels" not in manifest
        assert "value_labels_left_out" not in manifest
        assert "file_value_labels" not in manifest
        assert "file_value_labels_left_out" not in manifest


class TestDataEngineerValueLabelContext:
    @pytest.mark.parametrize(
        "kind",
        [
            pytest.param("sav", id="sav"),
            pytest.param("zsav", id="zsav"),
        ],
    )
    def test_spss_message_value_labels_words_and_place(
        self, tmp_path: Path, kind: str
    ) -> None:
        frame_data = {
            "passed": [0, 1, 1, 0],
            "band": [1, 2, 1, 2],
            "score": [50, 60, 70, 80],
        }
        spec = {
            "task_type": "prediction",
            "outcome_variable": "passed",
            "predictor_set": ["band", "score"],
        }
        manifest = {
            "source_kind": kind,
            "columns": {
                "passed": {"n_missing": 0},
                "band": {"n_missing": 0},
                "score": {"n_missing": 0},
            },
            "file_value_labels": {
                "passed": {"0": "No \u2014 none", "1": "Yes"},
                "band": {"1": "Low", "2": "High"},
            },
            "file_value_labels_left_out": {
                "band": 5,
            },
        }
        baseline_manifest = {
            "source_kind": kind,
            "columns": manifest["columns"],
            "file_value_labels": {},
            "file_value_labels_left_out": {},
        }
        de = _stand_in_de_message(
            tmp_path / f"spss_{kind}",
            frame_data=frame_data,
            spec=spec,
            manifest=manifest,
        )
        baseline = _stand_in_de_message(
            tmp_path / f"base_{kind}",
            frame_data=frame_data,
            spec=spec,
            manifest=baseline_manifest,
        )

        context = de._value_label_context()
        message = de._build_user_message(spec, "registry: {}", None)
        assert context in message

        lines = context.splitlines()
        baseline_lines = baseline._value_label_context().splitlines()
        expected_passed_line = (
            '  file value labels (code: label): {"0": "No \u2014 none", "1": "Yes"}'
        )
        expected_band_line = (
            '  file value labels (code: label): {"1": "Low", "2": "High"}'
            "; and 5 more codes the file labels"
        )
        passed_idx = next(i for i, ln in enumerate(lines) if ln.startswith("- passed ("))
        band_idx = next(i for i, ln in enumerate(lines) if ln.startswith("- band ("))
        score_idx = next(i for i, ln in enumerate(lines) if ln.startswith("- score ("))

        assert lines[passed_idx + 1] == expected_passed_line
        assert lines[band_idx + 1] == expected_band_line
        assert not lines[score_idx + 1].startswith("  file value labels")
        without_added = [
            ln for ln in lines if ln not in (expected_passed_line, expected_band_line)
        ]
        assert without_added == baseline_lines

    @pytest.mark.parametrize(
        "kind_fields",
        [
            pytest.param({}, id="no_source_kind"),
            pytest.param({"source_kind": "csv"}, id="csv"),
        ],
    )
    def test_non_spss_manifest_literal_block(
        self, tmp_path: Path, kind_fields: dict[str, Any]
    ) -> None:
        """The builder's literal of today's block (M2 of 56e+f's review): it passes before and after."""
        manifest = {
            **kind_fields,
            "columns": {"passed": {"n_missing": 0}},
            "file_value_labels": {"passed": {"0": "File No", "1": "File Yes"}},
            "file_value_labels_left_out": {"passed": 2},
        }
        de = _stand_in_de(tmp_path / "literal", manifest)
        de._value_label_report = lambda: {
            "passed": {
                "role": "outcome",
                "observed": {"0": 2, "1": 2},
                "registry_codebook_codes": {"0": "Reg No", "1": "Reg Yes"},
            },
        }
        expected = (
            "## Value labels (I33: recode each variable from ITS OWN labels, "
            "never a global Yes/No map)\n"
            '- passed (outcome): observed {"0": 2, "1": 2}\n'
            '  registry codebook labels: {"0": "Reg No", "1": "Reg Yes"}\n'
            "Map a binary variable from exactly these labels (and its registry "
            "codebook). If the observed label set has no Yes/No values, a global "
            "Yes/No map leaves 0 rows: raise a ValueError that prints the observed "
            "label set instead."
        )
        assert de._value_label_context() == expected

    def test_file_value_labels_before_registry_codebook_line(
        self, tmp_path: Path
    ) -> None:
        manifest = {
            "source_kind": "sav",
            "columns": {
                "passed": {"n_missing": 0},
                "score": {"n_missing": 0},
            },
            "file_value_labels": {
                "passed": {"0": "File No", "1": "File Yes"},
            },
            "file_value_labels_left_out": {
                "passed": 3,
            },
        }
        de = _stand_in_de(tmp_path / "order_check", manifest)
        de._value_label_report = lambda: {
            "passed": {
                "role": "outcome",
                "observed": {"0": 2, "1": 2},
                "registry_codebook_codes": {"0": "Reg No", "1": "Reg Yes"},
            },
            "score": {
                "role": "predictor",
                "observed": {"50": 2, "60": 2},
                "registry_codebook_codes": {},
            },
        }

        expected = "\n".join(
            [
                "## Value labels (I33: recode each variable from ITS OWN labels, "
                "never a global Yes/No map)",
                '- passed (outcome): observed {"0": 2, "1": 2}',
                '  file value labels (code: label): {"0": "File No", "1": "File Yes"}'
                "; and 3 more codes the file labels",
                '  registry codebook labels: {"0": "Reg No", "1": "Reg Yes"}',
                '- score (predictor): observed {"50": 2, "60": 2}',
                "Map a binary variable from exactly these labels (and its registry "
                "codebook). If the observed label set has no Yes/No values, a global "
                "Yes/No map leaves 0 rows: raise a ValueError that prints the observed "
                "label set instead.",
            ]
        )
        assert de._value_label_context() == expected

    @pytest.mark.parametrize(
        "manifest",
        [
            pytest.param(
                {
                    "source_kind": "csv",
                    "columns": {"passed": {"n_missing": 0}},
                    "file_value_labels": {"passed": {"0": "No", "1": "Yes"}},
                    "file_value_labels_left_out": {"passed": 4},
                },
                id="csv_with_labels",
            ),
            pytest.param(
                {
                    "columns": {"passed": {"n_missing": 0}},
                    "file_value_labels": {"passed": {"0": "No", "1": "Yes"}},
                },
                id="no_source_kind",
            ),
            pytest.param(
                {
                    "source_kind": "SAV",
                    "columns": {"passed": {"n_missing": 0}},
                    "file_value_labels": {"passed": {"0": "No", "1": "Yes"}},
                },
                id="upper_sav",
            ),
            pytest.param(
                {
                    "source_kind": None,
                    "columns": {"passed": {"n_missing": 0}},
                    "file_value_labels": {"passed": {"0": "No", "1": "Yes"}},
                },
                id="null_source_kind",
            ),
        ],
    )
    def test_non_spss_manifest_leaves_value_label_block_unchanged(
        self, tmp_path: Path, manifest: dict[str, Any]
    ) -> None:
        frame_data = {"passed": [0, 1, 1, 0], "score": [50, 60, 70, 80]}
        spec = {
            "task_type": "prediction",
            "outcome_variable": "passed",
            "predictor_set": ["score"],
        }
        cand_dir = tmp_path / "cand"
        base_dir = tmp_path / "base"
        de = _stand_in_de_message(
            cand_dir, frame_data=frame_data, spec=spec, manifest=manifest
        )
        baseline = _stand_in_de_message(
            base_dir,
            frame_data=frame_data,
            spec=spec,
            manifest={"columns": {"passed": {"n_missing": 0}}},
        )

        context = de._value_label_context()
        assert "file value labels" not in context
        assert context == baseline._value_label_context()
        assert de._build_user_message(spec, "registry: {}", None).replace(
            str(cand_dir), "<out>"
        ) == baseline._build_user_message(spec, "registry: {}", None).replace(
            str(base_dir), "<out>"
        )

    @pytest.mark.parametrize(
        "raw_text",
        [
            pytest.param(None, id="missing_file"),
            pytest.param("{not valid json", id="bad_json"),
            pytest.param("null", id="json_null"),
            pytest.param("[]", id="json_list"),
            pytest.param('"text"', id="json_string"),
            pytest.param("5", id="json_number"),
        ],
    )
    def test_unreadable_or_non_dict_manifest_adds_nothing_to_value_labels(
        self, tmp_path: Path, raw_text: str | None
    ) -> None:
        frame_data = {"passed": [0, 1, 1, 0]}
        spec = {"task_type": "prediction", "outcome_variable": "passed"}
        de = _stand_in_de_message(
            tmp_path / "cand",
            frame_data=frame_data,
            spec=spec,
            raw_text=raw_text,
        )
        baseline = _stand_in_de_message(
            tmp_path / "base",
            frame_data=frame_data,
            spec=spec,
            manifest={"columns": {"passed": {"n_missing": 0}}},
        )
        assert de._value_label_context() == baseline._value_label_context()


class TestEmptiedCodesSentenceC7AndGaps:
    @pytest.mark.parametrize(
        "kind",
        [
            pytest.param("sav", id="sav"),
            pytest.param("zsav", id="zsav"),
        ],
    )
    def test_c7_spss_no_emptied_codes_new_words(
        self, tmp_path: Path, kind: str
    ) -> None:
        de_empty = _stand_in_de(
            tmp_path / f"c7_empty_{kind}",
            {"source_kind": kind, "columns": {"score": {"n_missing": 0}}},
        )
        assert de_empty._emptied_codes_sentence() == (
            SPSS_RULE
            + " In this file no variable held a declared or listed code."
            + SPSS_TAIL
        )

        de_undeclared = _stand_in_de(
            tmp_path / f"c7_undeclared_{kind}",
            {
                "source_kind": kind,
                "columns": {"grade": {"undeclared_like_missing": {"77": 2}}},
            },
        )
        assert de_undeclared._emptied_codes_sentence() == (
            SPSS_RULE
            + " In this file no variable held a declared or listed code."
            + " In this file, codes the file labels like missing but does not "
            "declare, and the registry does not list, are still values, by "
            "column (codes): grade (77)."
            + SPSS_TAIL
        )

    @pytest.mark.parametrize(
        "kind_fields",
        [
            pytest.param({}, id="no_kind"),
            pytest.param({"source_kind": "csv"}, id="csv"),
        ],
    )
    def test_c7_csv_no_emptied_codes_sentence_unchanged(
        self, tmp_path: Path, kind_fields: dict[str, Any]
    ) -> None:
        de = _stand_in_de(
            tmp_path / "c7_csv",
            {**kind_fields, "columns": {"score": {"n_missing": 0}}},
        )
        assert de._emptied_codes_sentence() == (
            CSV_RULE
            + " In this file no continuous variable held such a code."
            + CSV_TAIL
        )

    @pytest.mark.parametrize(
        "raw_text",
        [
            pytest.param("null", id="json_null"),
            pytest.param("[]", id="json_list"),
            pytest.param('"text"', id="json_string"),
            pytest.param("5", id="json_number"),
            pytest.param(
                json.dumps({"source_kind": "sav", "columns": ["score"]}),
                id="columns_list_sav",
            ),
            pytest.param(
                json.dumps({"columns": ["score"]}),
                id="columns_list_csv",
            ),
        ],
    )
    def test_gap_c2_non_dict_manifest_or_list_columns_keeps_today_words(
        self, tmp_path: Path, raw_text: str
    ) -> None:
        de = _stand_in_de(tmp_path / "c2", raw_text=raw_text)
        assert de._emptied_codes_sentence() == (
            CSV_RULE
            + " (The manifest of this file could not be read, so the columns "
            "it did this in are not listed here.)"
            + CSV_TAIL
        )

    def test_gap_c3_exactly_40_columns_has_no_more_columns_words(
        self, tmp_path: Path
    ) -> None:
        columns = {
            f"col_{idx:02d}": {
                "reserved_code_cells": {"99": 1},
                "undeclared_like_missing": {"88": 2},
            }
            for idx in range(40)
        }
        de = _stand_in_de(
            tmp_path / "c3_forty", {"source_kind": "sav", "columns": columns}
        )
        all_40_emptied = "; ".join(f"col_{idx:02d} (99)" for idx in range(40))
        all_40_undeclared = "; ".join(f"col_{idx:02d} (88)" for idx in range(40))
        expected = (
            SPSS_RULE
            + " In this file, by column (codes): "
            + all_40_emptied
            + "."
            + " In this file, codes the file labels like missing but does not "
            "declare, and the registry does not list, are still values, by "
            "column (codes): "
            + all_40_undeclared
            + "."
            + SPSS_TAIL
        )
        sentence = de._emptied_codes_sentence()
        assert sentence == expected
        assert "more columns" not in sentence
        assert "col_39" in sentence

    @pytest.mark.parametrize(
        "bad_kind",
        [
            pytest.param("SAV", id="upper_sav"),
            pytest.param("ZSAV", id="upper_zsav"),
            pytest.param(None, id="null_kind"),
        ],
    )
    def test_gap_c4_upper_sav_or_null_source_kind_uses_csv_words(
        self, tmp_path: Path, bad_kind: Any
    ) -> None:
        de_cells = _stand_in_de(
            tmp_path / "c4_cells",
            {
                "source_kind": bad_kind,
                "columns": {
                    "score": {"reserved_code_cells": {"-9": 2}},
                    "notes": {"undeclared_like_missing": {"99": 1}},
                },
            },
        )
        assert de_cells._emptied_codes_sentence() == (
            CSV_RULE + " In this file, by column (codes): score (-9)." + CSV_TAIL
        )

        de_empty = _stand_in_de(
            tmp_path / "c4_empty",
            {"source_kind": bad_kind, "columns": {"score": {"n_missing": 0}}},
        )
        assert de_empty._emptied_codes_sentence() == (
            CSV_RULE
            + " In this file no continuous variable held such a code."
            + CSV_TAIL
        )


class TestReviewGapsTreatmentLabels:
    def test_gap_c1_derived_treatment_uses_only_source_column_labels(
        self, tmp_path: Path
    ) -> None:
        recipe = {
            "version": 1,
            "kind": "threshold",
            "operator": "gt",
            "value": 50,
            "sentinels": [],
            "output_labels": {"0": "At or below 50", "1": "Above 50"},
            "missing_rule": "NA when source is NA",
        }
        raw = _sav(
            tmp_path / "c1_derived.sav",
            {
                "passed": [0, 1, 1, 0, 1, 0, 1],
                "alpha": [1.0, 2.0, 1.0, 2.0, -9.0, 98.0, 99.0],
                "score": [40.0, 60.0, 75.0, 45.0, -9.0, 98.0, 99.0],
                "zebra": [1.0, 2.0, 1.0, 2.0, -9.0, 98.0, 99.0],
            },
            missing={
                "alpha": [-9.0, 98.0, 99.0],
                "score": [-9.0, 98.0, 99.0],
                "zebra": [-9.0, 98.0, 99.0],
            },
            value_labels={
                "alpha": {
                    -9: "Alpha minus nine",
                    98: "Alpha ninety eight",
                    99: "Alpha ninety nine",
                },
                "score": {
                    -9: "Score not collected",
                    99: "Score withheld",
                },
                "zebra": {
                    -9: "Zebra minus nine",
                    98: "Zebra ninety eight",
                    99: "Zebra ninety nine",
                },
            },
        )
        reg = _registry(
            name="gen_gap_c1",
            data_file=raw.name,
            n_students=7,
            variables={
                "outcomes": [{"name": "passed", "type": "binary"}],
                "predictors": {
                    "background": [
                        {"name": "alpha", "type": "ordinal"},
                        {"name": "score", "type": "continuous", "range": [0, 100]},
                        {"name": "zebra", "type": "ordinal"},
                    ],
                },
            },
            derived_variables={
                "high_score": {
                    "type": "binary",
                    "source_columns": ["score"],
                    "recipe": recipe,
                    "codebook": {"variable": "score"},
                },
            },
        )
        spec = {
            "task_type": "causal_soo",
            "outcome_variable": "passed",
            "treatment": {"variable": "high_score"},
            "adjustment_set": ["alpha", "zebra"],
            "derived_variables": [
                {
                    "name": "high_score",
                    "type": "binary",
                    "source_columns": ["score"],
                    "recipe": recipe,
                },
            ],
        }
        result = _run(raw, spec=spec, reg=reg, out_dir=tmp_path / "out_c1")
        manifest = json.loads(Path(result.manifest_path).read_text(encoding="utf-8"))
        facts = manifest["treatment_facts"]

        assert facts["countable"] is True
        assert facts["derived"] is True
        assert facts["source_column"] == "score"
        # S1 of 56e+f's review: score is labelled and in the extract, but not a spec variable.
        assert "score" in result.columns
        assert "value_labels" not in manifest
        assert "score" not in manifest["file_value_labels"]
        assert set(manifest["file_value_labels"]) == {"alpha", "zebra"}
        assert facts["no_treatment_value_by_reason"] == [
            {"code": "-9", "n": 1, "label": "Score not collected"},
            {"code": "98", "n": 1, "label": None},
            {"code": "99", "n": 1, "label": "Score withheld"},
        ]

    def test_gap_c6_none_label_and_non_finite_code_skipped(self) -> None:
        labels_map = {
            "treated": {
                -9.0: "Refused",
                -8.0: None,
                -7.0: "   \n\t\u200b  ",
                float("nan"): "NaN label",
                float("inf"): "Pos inf label",
                float("-inf"): "Neg inf label",
                True: "Bool label",
            }
        }
        assert se._treatment_value_labels(
            {"treatment": {"variable": "treated"}}, {}, labels_map
        ) == {"-9": "Refused"}

        manifest_labels, left_out = se._manifest_value_labels(
            ["treated"], {"treated": "treatment"}, labels_map
        )
        assert manifest_labels == {"treated": {"-9": "Refused"}}
        assert left_out == {}

    def test_gap_c11_registry_missing_code_labels_and_undeclared_registry_code(
        self, tmp_path: Path
    ) -> None:
        raw = _sav(
            tmp_path / "c11_registry_labels.sav",
            {
                "score": [50.0, 60.0, 70.0, 80.0, 55.0, 65.0],
                "treated": [0.0, 1.0, 0.0, 1.0, -9.0, 88.0],
                "grade": [9.0, 10.0, 11.0, 12.0, 9.0, 10.0],
            },
            missing={"treated": [-9.0]},
            value_labels={
                "treated": {
                    0: "Control",
                    1: "Assigned",
                    -9: "File minus nine",
                    88: "File eighty eight",
                },
            },
        )
        reg = _registry(
            name="gen_gap_c11",
            data_file=raw.name,
            n_students=6,
            variables={
                "outcomes": [{"name": "score", "type": "continuous", "range": [0, 100]}],
                "treatments": [
                    {
                        "name": "treated",
                        "type": "binary",
                        "codebook": {
                            "missing_codes": [88],
                            "missing_code_labels": {"-9": "Registry minus nine"},
                        },
                    },
                ],
                "predictors": {"background": [{"name": "grade", "type": "ordinal"}]},
            },
        )
        spec = {
            "task_type": "causal_soo",
            "outcome_variable": "score",
            "treatment": {"variable": "treated"},
            "adjustment_set": ["grade"],
        }
        result = _run(raw, spec=spec, reg=reg, out_dir=tmp_path / "out_c11")
        manifest = json.loads(Path(result.manifest_path).read_text(encoding="utf-8"))
        facts = manifest["treatment_facts"]

        assert facts["countable"] is True
        assert facts["no_treatment_value_by_reason"] == [
            {"code": "-9", "n": 1, "label": "Registry minus nine"},
            {"code": "88", "n": 1, "label": "File eighty eight"},
        ]
