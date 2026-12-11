"""§2.2.1-2.2.4: deterministic extraction, derived recipes, failure taxonomy."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from src.data_extraction import collect_variables, extract_analytic_input
from src.derived_recipes import apply_recipe
from src.error_taxonomy import classify_execution_error


def _fixture(tmp_path: Path) -> tuple[Path, dict, dict]:
    rows = {
        "X4HSCOMPSTAT": ["Diploma", "No HS credential", "GED, other HS equivalency, or certificate of attendance", "Unit non-response", "Diploma"],
        "SCORE": [-8.0, 12.5, -0.4, 9.1, 3.3],
        "SEX": ["Male", "Female", "Missing", "Male", "Female"],
        "JUNK1": list(range(5)),
        "JUNK2": list("abcde"),
    }
    frame = pd.DataFrame(rows)
    for index in range(60):
        frame[f"JUNK_EXTRA_{index}"] = index
    raw = tmp_path / "raw.csv"
    frame.to_csv(raw, index=False)
    registry = {
        "variables": {
            "outcomes": [
                {
                    "name": "dropout_derived",
                    "type": "binary",
                    "derived": True,
                    "recipe": "dropout_from_hscompstat",
                },
                {"name": "X4HSCOMPSTAT", "type": "categorical"},
            ],
            "predictors": {
                "continuous": [{"name": "SCORE", "type": "continuous"}],
                "demographic": [{"name": "SEX", "type": "categorical"}],
            },
        },
        "survey_design": {
            "cluster": {"id_variable": None, "reconstructed_from": []},
        },
    }
    spec = {
        "outcome_variable": "dropout_derived",
        "predictor_set": ["SCORE"],
        "subgroup_analyses": [{"variable": "SEX"}],
    }
    return raw, registry, spec


class TestExtraction:
    def test_only_requested_columns_are_loaded(self, tmp_path: Path) -> None:
        raw, registry, spec = _fixture(tmp_path)
        result = extract_analytic_input(
            dataset_name="hsls09_public",
            raw_path=str(raw),
            spec=spec,
            registry=registry,
            output_dir=str(tmp_path / "out"),
        )
        assert result.n_columns < 65
        assert set(result.columns) >= {"X4HSCOMPSTAT", "SCORE", "SEX", "dropout_derived"}
        manifest = json.loads(Path(result.manifest_path).read_text())
        assert manifest["source_columns"] == 65
        assert manifest["n_rows"] == 5

    def test_missing_codes_become_na(self, tmp_path: Path) -> None:
        raw, registry, spec = _fixture(tmp_path)
        result = extract_analytic_input(
            dataset_name="hsls09_public",
            raw_path=str(raw),
            spec=spec,
            registry=registry,
            output_dir=str(tmp_path / "out"),
        )
        frame = pd.read_csv(result.path)
        assert frame["SCORE"].isna().sum() == 1  # -8 sentinel
        assert frame["SEX"].isna().sum() == 1  # labeled Missing
        assert frame["X4HSCOMPSTAT"].isna().sum() == 1  # Unit non-response

    def test_derived_variable_is_present_with_the_declared_recipe(
        self, tmp_path: Path
    ) -> None:
        raw, registry, spec = _fixture(tmp_path)
        result = extract_analytic_input(
            dataset_name="hsls09_public",
            raw_path=str(raw),
            spec=spec,
            registry=registry,
            output_dir=str(tmp_path / "out"),
        )
        frame = pd.read_csv(result.path)
        assert "dropout_derived" in frame.columns
        values = frame["dropout_derived"].tolist()[:4]
        assert values[:3] == [0.0, 1.0, 0.0]
        assert pd.isna(values[3])

    def test_derived_variable_recipe_handles_codes(self) -> None:
        frame = pd.DataFrame({"X4HSCOMPSTAT": ["1", "2", "3", "-8"]})
        out = apply_recipe("dropout_from_hscompstat", frame)
        assert out.tolist()[:3] == [0.0, 0.0, 1.0]
        assert pd.isna(out.iloc[3])

    def test_collect_variables_includes_reconstruction_and_protected(
        self,
    ) -> None:
        header = ["X1TXMTSCOR", "X1SES", "X1SCHOOLCLI", "X1SEX"]
        registry = {
            "variables": {
                "predictors": {
                    "achievement": [{"name": "X1TXMTSCOR", "type": "continuous"}]
                }
            },
            "survey_design": {
                "cluster": {
                    "id_variable": None,
                    "reconstructed_from": ["X1SCHOOLCLI"],
                }
            },
        }
        from src.dataset_adapter import create_dataset_adapter

        wanted = collect_variables(
            {"predictor_set": ["X1TXMTSCOR"]},
            registry,
            create_dataset_adapter("hsls09_public"),
            header,
        )
        assert wanted["X1TXMTSCOR"] == "predictor_set"
        assert wanted["X1SCHOOLCLI"] == "cluster_reconstruction"
        assert wanted["X1SEX"] == "protected"


class TestTaxonomy:
    @pytest.mark.parametrize(
        "stderr,code",
        [
            ("MemoryError: Unable to allocate 2.1 GiB", "out_of_memory"),
            ("KeyError: 'dropout_derived'", "missing_column"),
            ("TypeError: float() argument must be a string or a number, not 'NAType'", "dtype"),
            ("ValueError: Input contains NaN", "missing_values"),
            ("FileNotFoundError: [Errno 2] No such file", "file_not_found"),
            ("SyntaxError: invalid syntax", "syntax"),
            ("Process Killed (exit code 137)", "out_of_memory"),
            ("some new traceback nobody has seen", "unknown"),
        ],
    )
    def test_observed_failures_are_classified(self, stderr: str, code: str) -> None:
        assert classify_execution_error(stderr).code == code

    def test_the_classification_carries_a_remedy(self) -> None:
        result = classify_execution_error("KeyError: 'dropout_derived'")
        assert "analytic_input" in result.hint
        assert "dropout_derived" in result.hint
