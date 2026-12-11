"""Batch 56e-2 (J6): file-label coulds C-a, C-c, C-d, and C-e from 56e+f's review.

Tests:
- C-a: text codes are folded and capped (Cc/Cf removed, whitespace folded, empty
  skipped, >80 chars truncated to 77 + '...') in spss_extraction._manifest_value_labels,
  through extract_spss_input, and as defense-in-depth in DataEngineer._value_label_context
  for SPSS manifests (while CSV/non-SPSS manifests remain byte-identical).
- C-e: SPSS manifests write file_value_labels and file_value_labels_left_out (never
  colliding with data_report.json's value_labels); DataEngineer reads file_value_labels
  and ignores legacy value_labels; figure_contract._read_data_report fallback to an
  SPSS data_manifest.json exposes no colliding value_labels key.
- C-c and C-d: docstring accuracy on DataEngineer._emptied_codes_sentence and
  spss_extraction._treatment_value_labels.

Zero network calls, zero LLM calls, zero writes outside tmp_path; all control and
format characters are written as visible escapes.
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

from src import figure_contract
from src import spss_extraction as se
from src.agents.data_engineer import DataEngineer
from src.dataset_adapter import GeneratedDatasetAdapter


def _sav(
    path: Path,
    columns: dict[str, list[Any]],
    *,
    value_labels: dict[str, dict[Any, str]] | None = None,
    compress: bool = False,
) -> Path:
    pyreadstat.write_sav(
        pd.DataFrame(columns),
        str(path),
        variable_value_labels=value_labels or None,
        compress=compress,
    )
    return path


def _registry(name: str, data_file: str, variables: dict[str, Any]) -> dict[str, Any]:
    return {
        "name": name,
        "data_file": data_file,
        "levels": {"student": 4},
        "survey_design": {"replicate_weights": {"available": False}},
        "variables": variables,
    }


def _stand_in_de(folder: Path, manifest: dict[str, Any]) -> DataEngineer:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "data_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    de = DataEngineer.__new__(DataEngineer)
    de.agent_name = "DataEngineer"
    de.ctx = SimpleNamespace(output_dir=str(folder), log=[], errors=[])
    de._value_label_report = lambda: {
        "region": {
            "role": "predictor",
            "observed": {"A": 2, "B": 2},
            "registry_codebook_codes": {},
        }
    }
    return de


class TestCouldATextCodeFolding:
    def test_manifest_value_labels_folds_and_caps_text_codes(self) -> None:
        long_code = "CODE_" + ("x" * 90)
        value_labels_map = {
            "region": {
                "  A\x07\u001b\x7f\x9b  ": "Zone alpha",
                "B\u200b\u202e\u2028two": "Zone beta",
                " \n\t\x0b\x0c\x85\u200b ": "Blank code dropped",
                long_code: "Long code label",
                "  A  ": "Duplicate after fold kept first",
                "C\u00a0pad": "Zone gamma",
            }
        }
        labels_out, left_out = se._manifest_value_labels(
            ["region"], {"region": "predictor"}, value_labels_map
        )
        assert left_out == {}
        region = labels_out["region"]
        expected_long = long_code[:77].rstrip() + "..."
        assert region == {
            "A": "Zone alpha",
            "B two": "Zone beta",
            "C pad": "Zone gamma",
            expected_long: "Long code label",
        }
        assert list(region.keys()) == ["A", "B two", "C pad", expected_long]
        # No raw control or format characters survive in any key or value.
        for key, val in region.items():
            assert len(key) <= 80
            assert len(val) <= 80
            for bad in ("\x07", "\u001b", "\x7f", "\x9b", "\u200b", "\u202e", "\u2028", "\n", "\t"):
                assert bad not in key
                assert bad not in val

    def test_manifest_value_labels_collision_with_numeric_code_keeps_numeric_first(self) -> None:
        # Text key precedes numeric key in input order to prove numeric-before-text precedence.
        value_labels_map = {
            "mixed": {
                "  1\x07  ": "Text one after fold",
                1.0: "Numeric one",
            }
        }
        labels_out, left_out = se._manifest_value_labels(
            ["mixed"], {"mixed": "predictor"}, value_labels_map
        )
        assert labels_out == {"mixed": {"1": "Numeric one"}}
        assert left_out == {}

    @pytest.mark.parametrize("kind", ["sav", "zsav"])
    def test_extract_spss_input_writes_folded_text_codes_under_file_value_labels(
        self, tmp_path: Path, kind: str
    ) -> None:
        raw = _sav(
            tmp_path / f"text_codes.{kind}",
            {
                "passed": [0, 1, 1, 0],
                "region": ["A", "B", "A", "B"],
            },
            value_labels={
                "passed": {0: "No", 1: "Yes"},
                "region": {
                    "A\x07 ": "Area A",
                    "B\u202e\n2": "Area B",
                },
            },
            compress=(kind == "zsav"),
        )
        reg = _registry(
            "gen_text_codes",
            raw.name,
            {
                "outcomes": [{"name": "passed", "type": "binary"}],
                "predictors": {"bg": [{"name": "region", "type": "categorical"}]},
            },
        )
        spec = {
            "task_type": "prediction",
            "outcome_variable": "passed",
            "predictor_set": ["region"],
        }
        res = se.extract_spss_input(
            dataset_name="gen_text_codes",
            raw_path=str(raw),
            kind=kind,
            spec=copy.deepcopy(spec),
            registry=copy.deepcopy(reg),
            output_dir=str(tmp_path / f"out_{kind}"),
            adapter=GeneratedDatasetAdapter(copy.deepcopy(reg), "ab" * 32),
            run_registry=None,
        )
        manifest = json.loads(Path(res.manifest_path).read_text(encoding="utf-8"))
        assert "value_labels" not in manifest
        assert "value_labels_left_out" not in manifest
        assert manifest["file_value_labels"] == {
            "passed": {"0": "No", "1": "Yes"},
            "region": {"A": "Area A", "B 2": "Area B"},
        }
        assert manifest["file_value_labels_left_out"] == {}

    @pytest.mark.parametrize("kind", ["sav", "zsav"])
    def test_data_engineer_folds_unfolded_spss_manifest_text_codes_and_labels(
        self, tmp_path: Path, kind: str
    ) -> None:
        long_code = "K_" + ("z" * 90)
        long_label = "Long label " + ("w" * 90)
        manifest = {
            "source_kind": kind,
            "columns": {"region": {"n_missing": 0}},
            "file_value_labels": {
                "region": {
                    "A\x7f\x9b\u202e\u2028x": "Label\x07\u200b one",
                    "  A x  ": "Later duplicate ignored",
                    "  \t\u200b  ": "Empty key skipped",
                    "D": " \n\x0c ",
                    long_code: long_label,
                }
            },
            "file_value_labels_left_out": {"region": 2},
        }
        de = _stand_in_de(tmp_path / f"de_fold_{kind}", manifest)
        context = de._value_label_context()
        expected_long_code = long_code[:77].rstrip() + "..."
        expected_long_label = long_label[:77].rstrip() + "..."
        expected_map = json.dumps(
            {"A x": "Label one", expected_long_code: expected_long_label},
            ensure_ascii=False,
        )
        assert (
            "  file value labels (code: label): "
            + expected_map
            + "; and 2 more codes the file labels"
        ) in context
        assert "Later duplicate ignored" not in context
        for bad in ("\x07", "\x7f", "\x9b", "\u200b", "\u202e", "\u2028"):
            assert bad not in context

    def test_data_engineer_skips_non_string_and_non_scalar_manifest_entries(
        self, tmp_path: Path
    ) -> None:
        # Mixed case: list, dict, bool, None, int, and non-finite floats are skipped
        # without stringifying Python reprs into the prompt, while valid strings stay.
        mixed_manifest = {
            "source_kind": "sav",
            "columns": {"region": {"n_missing": 0}},
            "file_value_labels": {
                "region": {
                    "A": "Valid label",
                    "L": ["nested", "list"],
                    "M": {"nested": "dict"},
                    "B": True,
                    "N": None,
                    "I": 42,
                    "F": float("nan"),
                    "G": float("inf"),
                }
            },
            "file_value_labels_left_out": {},
        }
        de_mixed = _stand_in_de(tmp_path / "de_non_scalar_mixed", mixed_manifest)
        mixed_ctx = de_mixed._value_label_context()
        assert '  file value labels (code: label): {"A": "Valid label"}' in mixed_ctx
        for leaked in ("nested", "True", "None", "42", "nan", "inf"):
            assert leaked not in mixed_ctx

        # All-invalid case: file value labels line is omitted, registry codebook preserved.
        only_bad_manifest = {
            "source_kind": "zsav",
            "columns": {"region": {"n_missing": 0}},
            "file_value_labels": {
                "region": {
                    "L": ["x", "y"],
                    "M": {"k": "v"},
                    "B": False,
                    "N": None,
                }
            },
            "file_value_labels_left_out": {"region": 4},
        }
        de_only_bad = _stand_in_de(tmp_path / "de_non_scalar_only", only_bad_manifest)
        de_only_bad._value_label_report = lambda: {
            "region": {
                "role": "predictor",
                "observed": {"A": 2, "B": 2},
                "registry_codebook_codes": {"A": "Reg A"},
            }
        }
        bad_ctx = de_only_bad._value_label_context()
        assert "file value labels" not in bad_ctx
        assert '  registry codebook labels: {"A": "Reg A"}' in bad_ctx

    def test_data_engineer_skips_line_when_all_manifest_entries_fold_empty(
        self, tmp_path: Path
    ) -> None:
        manifest = {
            "source_kind": "sav",
            "columns": {"region": {"n_missing": 0}},
            "file_value_labels": {
                "region": {
                    " \u200b ": "Label",
                    "A": " \x07\u001b ",
                }
            },
            "file_value_labels_left_out": {"region": 3},
        }
        de = _stand_in_de(tmp_path / "de_empty_after_fold", manifest)
        de._value_label_report = lambda: {
            "region": {
                "role": "predictor",
                "observed": {"A": 2, "B": 2},
                "registry_codebook_codes": {"A": "Reg A"},
            }
        }
        context = de._value_label_context()
        assert "file value labels" not in context
        assert '  registry codebook labels: {"A": "Reg A"}' in context


class TestCouldEManifestKeySeparation:
    def test_data_engineer_ignores_legacy_value_labels_key_on_spss_manifest(
        self, tmp_path: Path
    ) -> None:
        manifest = {
            "source_kind": "sav",
            "columns": {"region": {"n_missing": 0}},
            "value_labels": {"region": {"A": "Wrong shape or old key"}},
            "value_labels_left_out": {"region": 9},
        }
        de = _stand_in_de(tmp_path / "legacy_key", manifest)
        context = de._value_label_context()
        assert "file value labels" not in context

    def test_figure_contract_read_data_report_fallback_has_no_colliding_value_labels(
        self, tmp_path: Path
    ) -> None:
        raw = _sav(
            tmp_path / "fallback.sav",
            {"passed": [0, 1, 1, 0], "region": ["A", "B", "A", "B"]},
            value_labels={"passed": {0: "No", 1: "Yes"}},
        )
        reg = _registry(
            "gen_fallback",
            raw.name,
            {
                "outcomes": [{"name": "passed", "type": "binary"}],
                "predictors": {"bg": [{"name": "region", "type": "categorical"}]},
            },
        )
        out_dir = tmp_path / "out_fallback"
        se.extract_spss_input(
            dataset_name="gen_fallback",
            raw_path=str(raw),
            kind="sav",
            spec={"task_type": "prediction", "outcome_variable": "passed", "predictor_set": ["region"]},
            registry=copy.deepcopy(reg),
            output_dir=str(out_dir),
            adapter=GeneratedDatasetAdapter(copy.deepcopy(reg), "ab" * 32),
            run_registry=None,
        )
        # No data_report.json exists, so _read_data_report falls back to data_manifest.json.
        fallback = figure_contract._read_data_report(str(out_dir))
        assert "file_value_labels" in fallback
        assert "value_labels" not in fallback


class TestCouldCDocstrings:
    def test_emptied_codes_sentence_docstring_separates_unreadable_manifest(self) -> None:
        doc = " ".join((DataEngineer._emptied_codes_sentence.__doc__ or "").split()).lower()
        assert "unreadable" in doc and "lists none" in doc and "could not be read" in doc

    def test_treatment_value_labels_docstring_notes_list_difference(self) -> None:
        doc = se._treatment_value_labels.__doc__ or ""
        assert "string" in doc and "variable" in doc and "list" in doc
