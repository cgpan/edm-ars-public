"""Phase 1g section 7.2 devB-data: derived variables, no substitutes, raw file, labels.

Fixture unit tests plus production-path tests for:
  I30  derived-variable declarations resolve to declared sources (threshold/recode)
  I31  spec_variable_substituted: recompute after the DataEngineer, compare, block
  I32  the DataEngineer reads the extract only; exit code + Docker OOMKilled are
       recorded in engineering_failures.json and read by the taxonomy
  I33  per-variable value labels; a 0-row recode is a hard error printing the labels

Every test is deterministic and fast: no network, no LLM, no Docker daemon.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.derived_recipes import (
    DerivedVariableError,
    RecipeError,
    SpecVariableSubstitutedError,
    apply_recipe_object,
    check_analytic_input_frame,
    collect_findings,
    merge_locked_derived_variables,
    resolve_derived_variables,
    spec_role_variables,
    validate_recipe,
)
from src.data_extraction import collect_variables, extract_analytic_input
from src.error_taxonomy import classify_execution_result
from src.preflight import (
    analytic_input_problems,
    run_preflight,
    spec_variable_problems,
)
from src.sandbox import DockerSandbox, SubprocessExecutor, execution_result

BT = chr(96) * 3
CONFIG_PATH = str(Path(__file__).parent.parent / "config.yaml")


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------
def _apsci_recipe() -> dict:
    return {
        "version": 1,
        "kind": "threshold",
        "operator": "gt",
        "value": 0,
        "sentinels": [-8, -9],
        "output_labels": {
            "0": "No AP/IB science credit",
            "1": "Any AP/IB science credit",
        },
        "missing_rule": "NA when the source is NA or a sentinel",
    }


def _first_gen_recipe() -> dict:
    return {
        "version": 1,
        "kind": "recode",
        "input_values": {
            "Less than high school": 1,
            "High school diploma or GED": 1,
            "Associate's degree": 1,
            "Bachelor's degree": 0,
            "Master's degree": 0,
            "Ph.D/M.D/Law/other high lvl prof degree": 0,
        },
        "sentinels": ["Unit non-response", "Missing", "-8", "-9"],
        "output_labels": {
            "0": "At least one parent with a bachelor's degree",
            "1": "No parent with a bachelor's degree",
        },
        "missing_rule": "NA when the source is NA or a sentinel",
    }


def _els_public_recipe() -> dict:
    return {
        "version": 1,
        "kind": "recode",
        "input_values": {"1": 1, "2": 0, "3": 0},
        "sentinels": [-9, -8, -4],
        "output_labels": {"0": "Catholic or other private", "1": "Public"},
        "missing_rule": "NA when the source is NA or a sentinel",
    }


def _declarations() -> list[dict]:
    return [
        {
            "name": "apsci_credit_any_derived",
            "type": "binary",
            "source_columns": ["X3TCREDAPSCI"],
            "recipe": _apsci_recipe(),
            "source": "HSLS:09 X3TCREDAPSCI",
            "registry_recipe": (
                "data_registry/datasets/hsls09_public.yaml"
                "#derived_variables.apsci_credit_any_derived"
            ),
        },
        {
            "name": "first_gen_derived",
            "type": "binary",
            "source_columns": ["X1PAREDU"],
            "recipe": _first_gen_recipe(),
            "source": "HSLS:09 X1PAREDU",
        },
    ]


def _registry() -> dict:
    return {
        "variables": {
            "predictors": {
                "achievement": [
                    {"name": "X1TXMTSCOR", "type": "continuous"},
                    {"name": "X3TCREDAPSCI", "type": "continuous"},
                ],
                "demographic": [
                    {"name": "X1SES", "type": "continuous"},
                    {"name": "X1SEX", "type": "categorical"},
                    {"name": "X1RACE", "type": "categorical"},
                    {"name": "X1PAREDU", "type": "categorical"},
                    {"name": "X1STUEDEXPCT", "type": "categorical"},
                ],
            },
            "outcomes": [{"name": "X4EVRATNDCLG", "type": "binary"}],
        },
        "derived_variables": {
            "apsci_credit_any_derived": {
                "type": "binary",
                "source_columns": ["X3TCREDAPSCI"],
                "recipe": _apsci_recipe(),
                "codebook": {"variable": "X3TCREDAPSCI"},
            },
            "first_gen_derived": {
                "type": "binary",
                "source_columns": ["X1PAREDU"],
                "recipe": _first_gen_recipe(),
                "codebook": {"variable": "X1PAREDU"},
            },
        },
        "survey_design": {
            "cluster": {"id_variable": None, "reconstructed_from": []},
            "replicate_weights": {"available": False},
        },
    }


def _spec(*, with_derived: bool = True) -> dict:
    spec = {
        "task_type": "prediction",
        "dataset": "hsls09_public",
        "research_question": "Does AP/IB science credit predict college attendance?",
        "outcome_variable": "X4EVRATNDCLG",
        "outcome_type": "binary",
        "treatment": {"variable": "apsci_credit_any_derived"},
        "predictor_set": [
            {"variable": "X1TXMTSCOR", "wave": "base_year"},
            {"variable": "X1SES", "wave": "base_year"},
        ],
        "subgroup_analyses": ["X1SEX"],
        "derived_variables": _declarations(),
    }
    if not with_derived:
        spec.pop("derived_variables")
    return spec


def _raw_rows() -> dict:
    # apsci: 0, 1.5, 0, -8, 0, 2, 0, 0  -> 0, 1, 0, NA, 0, 1, 0, 0
    # first_gen: 0, 1, 0, 1, NA ("Missing"), 1, 0, 1
    return {
        "STU_ID": list(range(1, 9)),
        "X1SEX": ["Male", "Female", "Male", "Female", "Male", "Female", "Male", "Female"],
        "X1RACE": ["White, non-Hispanic"] * 8,
        "X1SES": [0.1, 0.9, 0.4, -0.2, 0.3, 1.1, 0.0, 0.5],
        "X1TXMTSCOR": [10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0],
        "X1PAREDU": [
            "Bachelor's degree",
            "Less than high school",
            "Master's degree",
            "High school diploma or GED",
            "Missing",
            "Associate's degree",
            "Ph.D/M.D/Law/other high lvl prof degree",
            "Unit non-response",
        ],
        "X1STUEDEXPCT": ["Complete a Bachelor's degree"] * 8,
        "X3TCREDAPSCI": [0.0, 1.5, 0.0, -8.0, 0.0, 2.0, 0.0, 0.0],
        "X4EVRATNDCLG": ["1", "0", "1", "0", "1", "0", "1", "0"],
    }


def _values(series: pd.Series, limit: int | None = None) -> list:
    """NaN-safe values for list comparison (float nan != nan)."""
    values = series.tolist()
    if limit is not None:
        values = values[:limit]
    return ["NA" if pd.isna(value) else value for value in values]


def _write_raw(tmp_path: Path) -> Path:
    raw = tmp_path / "raw.csv"
    pd.DataFrame(_raw_rows()).to_csv(raw, index=False)
    return raw


def _extract(tmp_path: Path, *, spec: dict | None = None) -> object:
    return extract_analytic_input(
        dataset_name="hsls09_public",
        raw_path=str(_write_raw(tmp_path)),
        spec=spec or _spec(),
        registry=_registry(),
        output_dir=str(tmp_path / "run"),
    )


def _finding_fixture(tmp_path: Path, *, mode: str = "substituted") -> Path:
    """An output_dir shaped like a production run's, for the check fixtures."""
    run = tmp_path / "run"
    run.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(
        {
            "STU_ID": list(range(1, 7)),
            "X1TXMTSCOR": [10.0, 20.0, 30.0, 40.0, 50.0, 60.0],
            "X3TCREDAPSCI": [0.0, 1.0, 0.0, 2.0, 0.0, 0.0],
            "apsci_credit_any_derived": [0.0, 1.0, 0.0, 1.0, 0.0, 0.0],
        }
    )
    if mode == "substituted":
        # The I31 shape: the treatment was built from X1TXMTSCOR, not X3TCREDAPSCI.
        frame["apsci_credit_any_derived"] = (frame["X1TXMTSCOR"] >= 35.0).astype(float)
    elif mode == "missing_source":
        frame = frame.drop(columns=["X3TCREDAPSCI"])
    elif mode == "missing_derived":
        frame = frame.drop(columns=["apsci_credit_any_derived"])
    frame.to_csv(run / "analytic_input.csv", index=False)
    manifest = {
        "dataset": "hsls09_public",
        "derived_variables": {
            "apsci_credit_any_derived": {
                "name": "apsci_credit_any_derived",
                "type": "binary",
                "source_columns": ["X3TCREDAPSCI"],
                "recipe": _apsci_recipe(),
                "declared_by_spec": True,
                "legacy": False,
                "validated": True,
            }
        },
        "spec_variables": {
            "apsci_credit_any_derived": {"role": "treatment", "present": True}
        },
    }
    (run / "data_manifest.json").write_text(json.dumps(manifest))
    return run


# ---------------------------------------------------------------------------
# I30: recipe schema
# ---------------------------------------------------------------------------
class TestSchemaRecipes:
    def test_threshold_apsci(self) -> None:
        series = pd.Series([0.0, 1.5, 3.0, -8.0, -9.0, float("nan")])
        out = apply_recipe_object(
            "apsci_credit_any_derived", _apsci_recipe(), series
        )
        assert out.iloc[0] == 0.0
        assert out.iloc[1] == 1.0
        assert out.iloc[2] == 1.0
        assert pd.isna(out.iloc[3])
        assert pd.isna(out.iloc[4])
        assert pd.isna(out.iloc[5])

    def test_threshold_never_recodes_a_sentinel_to_zero(self) -> None:
        out = apply_recipe_object(
            "apsci_credit_any_derived",
            _apsci_recipe(),
            pd.Series(["0", "-8", "-9"]),
        )
        assert out.iloc[0] == 0.0
        assert pd.isna(out.iloc[1]) and pd.isna(out.iloc[2])

    def test_recode_labelled_source(self) -> None:
        series = pd.Series(
            [
                "Less than high school",
                "Bachelor's degree",
                "Master's degree",
                "Associate's degree",
                "Missing",
            ]
        )
        out = apply_recipe_object("first_gen_derived", _first_gen_recipe(), series)
        assert out.tolist()[:4] == [1.0, 0.0, 0.0, 1.0]
        assert pd.isna(out.iloc[4])

    def test_recode_numeric_codes_accept_string_and_float_forms(self) -> None:
        series = pd.Series(["1", "2", "3", "1.0", -9.0])
        out = apply_recipe_object("els_public_school", _els_public_recipe(), series)
        assert out.tolist()[:4] == [1.0, 0.0, 0.0, 1.0]
        assert pd.isna(out.iloc[4])

    def test_unknown_recode_value_is_a_hard_error_printing_the_label_set(self) -> None:
        series = pd.Series(["Yes", "No", "Applied or registered"])
        with pytest.raises(RecipeError) as excinfo:
            apply_recipe_object("first_gen_derived", _first_gen_recipe(), series)
        message = str(excinfo.value)
        assert "No" in message and "Yes" in message and "Applied or registered" in message
        assert "Observed label set" in message

    def test_validate_recipe_rejects_bad_kind_and_operator(self) -> None:
        bad = dict(_apsci_recipe())
        bad["kind"] = "expression"
        problem = " ".join(validate_recipe("x", bad))
        assert "kind" in problem
        bad2 = dict(_apsci_recipe())
        bad2["operator"] = "between"
        assert "operator" in " ".join(validate_recipe("x", bad2))

    def test_binary_output_labels_must_be_zero_one(self) -> None:
        from src.derived_recipes import validate_declaration

        declaration = {
            "name": "first_gen_derived",
            "type": "binary",
            "source_columns": ["X1PAREDU"],
            "recipe": dict(_first_gen_recipe()),
        }
        declaration["recipe"]["output_labels"] = {"no": "x", "yes": "y"}
        assert "output_labels" in " ".join(validate_declaration(declaration))


# ---------------------------------------------------------------------------
# I30: declaration resolution and collect_variables following sources
# ---------------------------------------------------------------------------
class TestResolution:
    def test_registry_declarations_resolve(self) -> None:
        declarations, problems = resolve_derived_variables(_spec(), _registry())
        assert problems == []
        assert "apsci_credit_any_derived" in declarations
        assert "first_gen_derived" in declarations
        assert declarations["apsci_credit_any_derived"]["source_columns"] == [
            "X3TCREDAPSCI"
        ]

    def test_spec_registry_mirror_is_checked(self) -> None:
        spec = _spec()
        spec["derived_variables"][0]["recipe"]["value"] = 2
        _declarations_, problems = resolve_derived_variables(spec, _registry(), strict=True)
        assert any("mirror" in problem or "does not equal" in problem for problem in problems)

    def test_spec_declaration_without_registry_entry_is_a_strict_problem(self) -> None:
        spec = _spec()
        spec["derived_variables"] = spec["derived_variables"][:1]
        spec["derived_variables"][0]["name"] = "only_in_spec_derived"
        _declarations_, problems = resolve_derived_variables(spec, _registry(), strict=True)
        assert any("only_in_spec_derived" in problem for problem in problems)

    def test_merge_locked_derived_variables_carries_the_locked_declaration(self) -> None:
        merged = merge_locked_derived_variables(
            _spec(with_derived=False), _spec(with_derived=True)
        )
        assert merged["derived_variables"][0]["name"] == "apsci_credit_any_derived"

    def test_a_role_reference_to_a_registry_derived_variable_needs_no_spec_list(self) -> None:
        declarations, problems = resolve_derived_variables(
            _spec(with_derived=False), _registry()
        )
        assert "apsci_credit_any_derived" in declarations
        assert declarations["apsci_credit_any_derived"]["declared_by_spec"] is True

    def test_spec_role_variables_include_the_declared_treatment(self) -> None:
        roles = spec_role_variables(_spec())
        assert roles["apsci_credit_any_derived"] == "treatment"
        assert roles["X4EVRATNDCLG"] == "outcome"


class TestCollectVariables:
    def test_derived_name_is_followed_to_its_source(self) -> None:
        class _Adapter:
            def get_protected_attributes(self):
                return []

        header = ["X3TCREDAPSCI", "X1PAREDU", "X1SES", "X4EVRATNDCLG"]
        wanted = collect_variables(
            _spec(), _registry(), _Adapter(), header
        )
        assert wanted["X3TCREDAPSCI"] == "derived_source"
        assert wanted["X1PAREDU"] == "derived_source"
        assert "apsci_credit_any_derived" not in wanted

    def test_legacy_recipe_sources_are_still_carried(self) -> None:
        class _Adapter:
            def get_protected_attributes(self):
                return []

        registry = {
            "variables": {
                "outcomes": [
                    {
                        "name": "dropout_derived",
                        "type": "binary",
                        "derived": True,
                        "recipe": "dropout_from_hscompstat",
                    }
                ]
            },
            "survey_design": {"cluster": {"id_variable": None, "reconstructed_from": []}},
        }
        header = ["X4HSCOMPSTAT", "X1SES"]
        wanted = collect_variables(
            {"outcome_variable": "dropout_derived"}, registry, _Adapter(), header
        )
        assert wanted["X4HSCOMPSTAT"] == "derived_source"


# ---------------------------------------------------------------------------
# I30/I31: extraction builds the derived columns and refuses silent fallbacks
# ---------------------------------------------------------------------------
class TestExtraction:
    def test_extraction_builds_declared_derived_columns(self, tmp_path: Path) -> None:
        result = _extract(tmp_path)
        frame = pd.read_csv(result.path)
        assert "apsci_credit_any_derived" in frame.columns
        assert "first_gen_derived" in frame.columns
        assert _values(frame["apsci_credit_any_derived"], 8) == [
            0.0, 1.0, 0.0, "NA", 0.0, 1.0, 0.0, 0.0,
        ]
        manifest = json.loads(Path(result.manifest_path).read_text())
        assert "apsci_credit_any_derived" in manifest["derived_variables"]
        assert manifest["spec_variables"]["apsci_credit_any_derived"]["present"] is True

    def test_missing_declared_source_raises_never_falls_back(self, tmp_path: Path) -> None:
        raw = tmp_path / "raw.csv"
        frame = pd.DataFrame(_raw_rows())
        frame = frame.drop(columns=["X3TCREDAPSCI"])
        frame.to_csv(raw, index=False)
        with pytest.raises(DerivedVariableError) as excinfo:
            extract_analytic_input(
                dataset_name="hsls09_public",
                raw_path=str(raw),
                spec=_spec(),
                registry=_registry(),
                output_dir=str(tmp_path / "run"),
            )
        assert "X3TCREDAPSCI" in str(excinfo.value)

    def test_undeclared_derived_treatment_fails_the_extraction_check(
        self, tmp_path: Path
    ) -> None:
        spec = _spec(with_derived=False)
        spec["derived_variables"] = []
        registry = _registry()
        registry["derived_variables"].pop("apsci_credit_any_derived")
        with pytest.raises(DerivedVariableError) as excinfo:
            extract_analytic_input(
                dataset_name="hsls09_public",
                raw_path=str(_write_raw(tmp_path)),
                spec=spec,
                registry=registry,
                output_dir=str(tmp_path / "run"),
            )
        assert "apsci_credit_any_derived" in str(excinfo.value)

    def test_unknown_recode_label_fails_extraction_printing_labels(
        self, tmp_path: Path
    ) -> None:
        rows = _raw_rows()
        rows["X1PAREDU"][0] = "Some new label"
        raw = tmp_path / "raw.csv"
        pd.DataFrame(rows).to_csv(raw, index=False)
        with pytest.raises((RecipeError, DerivedVariableError)) as excinfo:
            extract_analytic_input(
                dataset_name="hsls09_public",
                raw_path=str(raw),
                spec=_spec(),
                registry=_registry(),
                output_dir=str(tmp_path / "run"),
            )
        assert "Some new label" in str(excinfo.value)


# ---------------------------------------------------------------------------
# I31: the substitution check (fixture + producer contract)
# ---------------------------------------------------------------------------
class TestSubstitutionCheck:
    def test_a_correct_extract_is_clean(self) -> None:
        declarations, _problems = resolve_derived_variables(_spec(), _registry())
        frame = pd.DataFrame(
            {
                "X3TCREDAPSCI": [0.0, 1.0, 2.0],
                "apsci_credit_any_derived": [0.0, 1.0, 1.0],
                "X1PAREDU": ["Bachelor's degree", "Missing", "Less than high school"],
                "first_gen_derived": [0.0, float("nan"), 1.0],
                "X4EVRATNDCLG": [1.0, 0.0, 1.0],
                "X1SEX": ["Male", "Female", "Male"],
                "X1TXMTSCOR": [10.0, 20.0, 30.0],
                "X1SES": [0.1, 0.2, 0.3],
            }
        )
        outcome = check_analytic_input_frame(frame, declarations, _spec())
        assert outcome["ok"] is True, outcome["findings"]

    def test_the_i31_median_split_proxy_is_caught(self) -> None:
        declarations, _problems = resolve_derived_variables(_spec(), _registry())
        frame = pd.DataFrame(
            {
                "X3TCREDAPSCI": [0.0, 0.0, 0.0, 3.0],
                "X1TXMTSCOR": [10.0, 20.0, 30.0, 40.0],
                "apsci_credit_any_derived": [0.0, 0.0, 1.0, 1.0],
            }
        )
        outcome = check_analytic_input_frame(frame, declarations, _spec())
        assert outcome["ok"] is False
        assert any(
            finding["code"] == "spec_variable_substituted"
            for finding in outcome["findings"]
        )

    def test_a_derived_column_with_its_source_absent_is_substituted(self) -> None:
        declarations, _problems = resolve_derived_variables(_spec(), _registry())
        frame = pd.DataFrame(
            {
                "X1TXMTSCOR": [10.0, 20.0, 30.0, 40.0],
                "apsci_credit_any_derived": [0.0, 0.0, 1.0, 1.0],
            }
        )
        outcome = check_analytic_input_frame(frame, declarations, _spec())
        assert outcome["ok"] is False
        message = " ".join(f["message"] for f in outcome["findings"])
        assert "built from something else" in message

    def test_a_missing_spec_variable_is_a_finding(self) -> None:
        outcome = check_analytic_input_frame(
            pd.DataFrame({"X3TCREDAPSCI": [0.0], "apsci_credit_any_derived": [0.0]}),
            {},
            {"outcome_variable": "X4EVRATNDCLG", "outcome_type": "binary"},
        )
        assert outcome["ok"] is False
        assert any("X4EVRATNDCLG" in finding["message"] for finding in outcome["findings"])

    def test_producer_collect_findings_reads_the_artifact(self, tmp_path: Path) -> None:
        run = _finding_fixture(tmp_path, mode="substituted")
        findings = collect_findings(
            output_dir=str(run), config=None, tex=None, results=None, spec=None
        )
        assert findings
        assert findings[0]["code"] == "spec_variable_substituted"

    def test_producer_contract_through_finalize_page_checks(self, tmp_path: Path) -> None:
        from src.finalize import _collect_page_checks

        run = _finding_fixture(tmp_path, mode="substituted")
        findings, unavailable, errors = _collect_page_checks(
            str(run),
            {"verification": {"finalize": {"page_checks": ["derived_recipes"]}}},
            "",
            {},
        )
        assert errors == []
        assert unavailable == []
        assert any(item["code"] == "spec_variable_substituted" for item in findings)

    def test_the_finalize_producer_is_clean_on_a_good_artifact(self, tmp_path: Path) -> None:
        from src.finalize import _collect_page_checks

        run = _finding_fixture(tmp_path, mode="good")
        findings, _unavailable, errors = _collect_page_checks(
            str(run),
            {"verification": {"finalize": {"page_checks": ["derived_recipes"]}}},
            "",
            {},
        )
        assert errors == []
        assert findings == []


# ---------------------------------------------------------------------------
# I32: the raw file is not available; exit code and OOMKilled are recorded
# ---------------------------------------------------------------------------
class TestRawFileAndFailures:
    def test_execute_code_passes_no_raw_data_path(self, tmp_path: Path) -> None:
        from src.agents.data_engineer import DataEngineer
        from src.config import load_config
        from src.context import PipelineContext

        captured: dict = {}

        class _FakeExecutor:
            def run(self, **kwargs):
                captured.update(kwargs)
                return execution_result("", "", 0)

        config = load_config(CONFIG_PATH)
        ctx = PipelineContext(
            dataset_name="hsls09_public",
            raw_data_path="data/raw/nonexistent.csv",
            output_dir=str(tmp_path),
        )
        with patch("anthropic.Anthropic"):
            agent = DataEngineer(ctx, "data_engineer", config)
        agent._executor = _FakeExecutor()
        result = agent.execute_code("print(1)")
        assert captured["raw_data_path"] is None
        assert result["exit_code"] == 0

    def test_the_user_message_says_the_raw_file_is_not_available(
        self, tmp_path: Path
    ) -> None:
        from src.agents.data_engineer import DataEngineer
        from src.config import load_config
        from src.context import PipelineContext

        extraction = _extract_with_dir(tmp_path)
        config = load_config(CONFIG_PATH)
        ctx = PipelineContext(
            dataset_name="hsls09_public",
            raw_data_path="data/raw/nonexistent.csv",
            output_dir=str(tmp_path / "run"),
        )
        with patch("anthropic.Anthropic"):
            agent = DataEngineer(ctx, "data_engineer", config)
        agent._extraction = extraction
        agent._spec = _spec()
        agent._registry = _registry()
        agent._extraction_failed = ""
        message = agent._build_user_message(_spec(), "registry: {}", None)
        assert "NOT available" in message
        assert "RAW_DATA_PATH is unset" in message
        assert "Raw Data File Path" not in message
        assert "Value labels" in message
        assert "X4EVRATNDCLG" in message
        assert "never a global Yes/No map" in message

    def test_sandbox_result_carries_exit_code_and_oom_flag(self) -> None:
        result = execution_result("", "", 137, oom_killed=True)
        assert result["exit_code"] == 137
        assert result["oom_killed"] is True
        assert result["timed_out"] is False

    def test_subprocess_executor_reports_the_exit_code(self, tmp_path: Path) -> None:
        executor = SubprocessExecutor()
        result = executor.run("import sys; sys.exit(137)", str(tmp_path), None, 30)
        assert result["returncode"] == 137
        assert result["exit_code"] == 137
        # A subprocess that calls sys.exit(137) exits normally with 137; the
        # signal form is covered by the unit test on execution_result below.
        assert result["signal"] is None
        assert execution_result("", "", -9)["signal"] == 9

    def test_docker_oom_killed_flag_is_read(self, tmp_path: Path) -> None:
        class _FakeContainer:
            attrs = {"State": {"OOMKilled": True, "ExitCode": 137}}

            def start(self):
                return None

            def wait(self, timeout=None):
                return {"StatusCode": 137}

            def logs(self, stdout=True, stderr=False):
                return b""

            def reload(self):
                return None

            def remove(self, force=False):
                return None

            def kill(self):
                return None

        class _FakeContainers:
            def create(self, image=None, **kwargs):
                return _FakeContainer()

        class _FakeClient:
            containers = _FakeContainers()

        sandbox = DockerSandbox(image="fake:tag")
        sandbox._client = _FakeClient()
        result = sandbox.run("print(1)", str(tmp_path), None, 5)
        assert result["returncode"] == 137
        assert result["exit_code"] == 137
        assert result["oom_killed"] is True

    @pytest.mark.parametrize(
        "kwargs,expected",
        [
            ({"returncode": 137}, "out_of_memory"),
            ({"oom_killed": True}, "out_of_memory"),
            ({"returncode": -9}, "out_of_memory"),
            ({"timed_out": True}, "timeout"),
            ({"returncode": 1, "stderr": "KeyError: 'x'"}, "missing_column"),
            ({"returncode": 1, "stderr": "SyntaxError: invalid syntax"}, "syntax"),
        ],
    )
    def test_taxonomy_reads_the_structured_result(self, kwargs, expected) -> None:
        assert classify_execution_result(**kwargs).code == expected


def _extract_with_dir(tmp_path: Path):
    """Extract into a tmp run dir and return the ExtractionResult."""
    run = tmp_path / "run"
    run.mkdir(exist_ok=True)
    return extract_analytic_input(
        dataset_name="hsls09_public",
        raw_path=str(_write_raw(tmp_path)),
        spec=_spec(),
        registry=_registry(),
        output_dir=str(run),
    )


# ---------------------------------------------------------------------------
# I32/I31 production path: the DataEngineer stage records failures and blocks
# ---------------------------------------------------------------------------
def _write_valid_artifacts(run_dir: Path) -> None:
    """Write the train/test artifacts the DataEngineer contract requires."""
    frame = pd.read_csv(run_dir / "analytic_input.csv")
    predictors = ["X1TXMTSCOR", "X1SES", "apsci_credit_any_derived"]
    matrix = frame[predictors].fillna(0.0)
    y = pd.to_numeric(frame["X4EVRATNDCLG"], errors="coerce").fillna(0)
    split = max(1, int(len(frame) * 0.75))
    matrix.iloc[:split].to_csv(run_dir / "train_X.csv", index=False)
    matrix.iloc[split:].to_csv(run_dir / "test_X.csv", index=False)
    pd.DataFrame({"y": y.iloc[:split]}).to_csv(run_dir / "train_y.csv", index=False)
    pd.DataFrame({"y": y.iloc[split:]}).to_csv(run_dir / "test_y.csv", index=False)
    (run_dir / "data_report.json").write_text(
        json.dumps({"validation_passed": True, "warnings": []})
    )


def _make_agent(tmp_path: Path):
    from src.agents.data_engineer import DataEngineer
    from src.config import load_config
    from src.context import PipelineContext

    raw = _write_raw(tmp_path)
    run = tmp_path / "run"
    # A temporary registry whose derived_variables mirror this test's spec so
    # the DataEngineer's load_registry() and the spec-lock check agree.
    registry_dir = tmp_path / "registry" / "datasets"
    registry_dir.mkdir(parents=True)
    (registry_dir / "hsls09_public.yaml").write_text(json.dumps(_registry()))
    config = load_config(CONFIG_PATH)
    config["paths"]["data_registry"] = str(tmp_path / "registry")
    ctx = PipelineContext(
        dataset_name="hsls09_public",
        raw_data_path=str(raw),
        output_dir=str(run),
        max_revision_cycles=0,
    )
    # The ProblemFormulator rewrites research_spec.json; the locked spec keeps
    # the derived_variables declaration.
    ctx.research_spec = _spec(with_derived=False)
    ctx.locked_research_spec = _spec(with_derived=True)
    with patch("anthropic.Anthropic"):
        agent = DataEngineer(ctx, "data_engineer", config)
    code = BT + "python\nprint('ok')\n" + BT
    report = {"validation_passed": True, "warnings": []}
    response = code + "\n" + BT + "json\n" + json.dumps(report) + "\n" + BT
    agent.call_llm = lambda *args, **kwargs: response  # type: ignore[assignment]
    return agent, run


class TestDataEngineerStage:
    def test_substituted_derived_column_blocks_at_engineering(
        self, tmp_path: Path
    ) -> None:
        agent, run = _make_agent(tmp_path)

        def _execute(code: str, timeout_s: int = 300) -> dict:
            # Simulate the I31 defect: the generated code rewrites the derived
            # treatment from X1TXMTSCOR instead of using the declared source.
            frame = pd.read_csv(run / "analytic_input.csv")
            frame["apsci_credit_any_derived"] = (
                frame["X1TXMTSCOR"] >= frame["X1TXMTSCOR"].median()
            ).astype(float)
            frame.to_csv(run / "analytic_input.csv", index=False)
            _write_valid_artifacts(run)
            return execution_result("", "", 0)

        agent.execute_code = _execute  # type: ignore[assignment]
        with pytest.raises(SpecVariableSubstitutedError) as excinfo:
            agent.run()
        assert "spec_variable_substituted" in str(excinfo.value)
        report = json.loads((run / "data_report.json").read_text())
        assert report["spec_variable_substituted"] is True
        assert report["validation_passed"] is False
        assert report["spec_variable_findings"]

    def test_a_correct_run_reports_the_value_labels(self, tmp_path: Path) -> None:
        agent, run = _make_agent(tmp_path)

        def _execute(code: str, timeout_s: int = 300) -> dict:
            _write_valid_artifacts(run)
            return execution_result("", "", 0)

        agent.execute_code = _execute  # type: ignore[assignment]
        data_report = agent.run()
        assert data_report["validation_passed"] is True
        labels = data_report.get("value_labels") or {}
        assert "X4EVRATNDCLG" in labels
        assert labels["X4EVRATNDCLG"]["observed"]["1"] == 4

    def test_oom_attempts_are_recorded_in_engineering_failures(
        self, tmp_path: Path
    ) -> None:
        agent, run = _make_agent(tmp_path)

        def _execute(code: str, timeout_s: int = 300) -> dict:
            return execution_result("", "", 137, oom_killed=True)

        agent.execute_code = _execute  # type: ignore[assignment]
        data_report = agent.run()
        failures = json.loads((run / "engineering_failures.json").read_text())
        assert failures["attempts"] == 3
        assert failures["classes"] == ["out_of_memory", "out_of_memory", "out_of_memory"]
        assert failures["exit_codes"] == [137, 137, 137]
        assert failures["oom_killed"] == [True, True, True]
        assert data_report["validation_passed"] is False
        assert "OOMKilled" in " ".join(data_report.get("warnings") or [])

    def test_extraction_failure_is_not_turned_into_a_raw_csv_run(
        self, tmp_path: Path
    ) -> None:
        from src.agents.data_engineer import DataEngineer
        from src.config import load_config
        from src.context import PipelineContext

        config = load_config(CONFIG_PATH)
        ctx = PipelineContext(
            dataset_name="hsls09_public",
            raw_data_path=str(tmp_path / "missing_raw.csv"),
            output_dir=str(tmp_path / "run"),
        )
        ctx.research_spec = _spec()
        with patch("anthropic.Anthropic"):
            agent = DataEngineer(ctx, "data_engineer", config)
        agent.call_llm = lambda *args, **kwargs: (  # type: ignore[assignment]
            BT + "python\nprint('noop')\n" + BT
        )
        agent.execute_code = lambda code, timeout_s=300: execution_result("", "", 0)  # type: ignore[assignment]
        data_report = agent.run()
        assert data_report["validation_passed"] is False
        warnings = " ".join(data_report.get("warnings") or [])
        assert "extraction failed" in warnings.lower()
        assert "Raw Data File Path" not in json.dumps(data_report)


# ---------------------------------------------------------------------------
# I30: stage-0 preflight
# ---------------------------------------------------------------------------
class TestPreflightSpecVariables:
    def test_missing_source_column_is_a_blocking_problem(self) -> None:
        problems, record = spec_variable_problems(
            _spec(), _registry(), raw_header=["X1SES", "X4EVRATNDCLG"]
        )
        assert record["spec_present"] is True
        assert any("X3TCREDAPSCI" in problem.detail for problem in problems)

    def test_a_complete_header_has_no_spec_problems(self) -> None:
        header = list(_raw_rows().keys())
        problems, record = spec_variable_problems(_spec(), _registry(), header)
        assert problems == [], record["problems"]

    def test_undeclared_role_variable_is_a_problem(self) -> None:
        spec = _spec()
        spec["derived_variables"] = []
        registry = _registry()
        registry["derived_variables"].pop("apsci_credit_any_derived")
        header = [name for name in _raw_rows() if name != "X3TCREDAPSCI"]
        problems, _record = spec_variable_problems(spec, registry, raw_header=header)
        assert any("apsci_credit_any_derived" in p.detail for p in problems)

    def test_run_preflight_records_the_spec_check(self) -> None:
        report = run_preflight(
            {"sandbox": {"enabled": False}},
            task_type="prediction",
            check_docker=False,
            spec=_spec(),
            registry=_registry(),
            raw_header=list(_raw_rows().keys()),
        )
        assert report.ok is True
        assert "spec_variables" in report.checked
        assert report.checked["spec_variables"]["spec_present"] is True

    def test_run_preflight_keeps_the_old_signature(self) -> None:
        report = run_preflight(
            {"sandbox": {"enabled": False}},
            task_type="prediction",
            check_docker=True,
        )
        assert report.ok is False
        assert any(problem.component == "docker" for problem in report.blocking)
        assert "spec_variables" not in report.checked

    def test_analytic_input_check_finds_a_missing_derived_column(
        self, tmp_path: Path
    ) -> None:
        run = _finding_fixture(tmp_path, mode="missing_derived")
        problems, record = analytic_input_problems(str(run), _spec(), _registry())
        assert record["ok"] is False
        assert any("apsci_credit_any_derived" in problem.detail for problem in problems)


# ---------------------------------------------------------------------------
# I33: prompt + skill carry the per-variable value-label rule
# ---------------------------------------------------------------------------
class TestPromptAndSkill:
    def _read(self, rel: str) -> str:
        return (Path(__file__).parent.parent / rel).read_text(encoding="utf-8")

    def test_engineer_prompt_forbids_the_raw_file(self) -> None:
        prompt = self._read("agent_prompts/data_engineer.yaml")
        assert "RAW_DATA_PATH" in prompt  # it says it is UNSET
        assert "unset" in prompt
        assert "not mounted" in prompt
        assert "do NOT open the raw CSV" not in prompt

    def test_engineer_prompt_requires_per_variable_labels(self) -> None:
        prompt = self._read("agent_prompts/data_engineer.yaml")
        assert "own labels" in prompt
        assert "global" in prompt and "Yes" in prompt
        assert "0 rows" in prompt

    def test_skill_file_has_no_global_yes_no_recipe(self) -> None:
        skill = self._read("skills/dataset/hsls09-csv-format-quirks/SKILL.md")
        assert 'map({"Yes": 1, "No": 0})' not in skill
        assert "Applied or registered" in skill
        assert "hard error" in skill
