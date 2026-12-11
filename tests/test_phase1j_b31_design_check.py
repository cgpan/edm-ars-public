"""Batch 31: the host's check of the causal design after the data stage runs.

Phase 1i wrote a step that was to give every unpenalised estimator a
full-rank design: after the data stage of a treatment-effect or a
treatment-rule run, drop one reference level of every dummy group from
train_X.csv and test_X.csv and stop the stage when the design was still
rank-deficient. One line of the call read a name that does not exist
(``train_X.columns``), the NameError was caught by the function's last
handler, and the log said "Post-DE pre-flight probe error (non-fatal, treated
as pass)". That sentence stands 148 times in the recorded logs. The step ran
in no recorded run.

The estimators did not need it: the analysis engine and the regression
adjustment each set a redundant level aside themselves. And the step as
written would have harmed the papers: it took every set of columns with a
variable's prefix for a complete group, so where students with no recorded
value have no level set it would have merged them into the reference
category, and it would have removed the subgroup rows of every
treatment-rule paper.

From this batch:

* the step is a check and a record (src.collinearity.check_design_rank). It
  asks what the estimators face: is the design of full rank with an intercept
  once one level of each COMPLETE dummy group is set aside? It rewrites no
  file and names no reference level;
* a file of the data stage that is missing or cannot be read is the data
  stage's fault and keeps its one retry;
* any other error in this part is the host's own. It stops the run with a
  reason of its own, on the first pass and on the revision path, and is never
  again logged as a pass;
* a handler in this part that neither stops nor re-raises says so with one
  fixed marker, and the list of such handlers is pinned here.
"""
from __future__ import annotations

import ast
import hashlib
import inspect
import json
import textwrap
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest

COMMA_NAME = "X1RACE_Hispanic, race specified"


def _spec(task_type: str = "causal_soo") -> dict:
    return {
        "task_type": task_type,
        "outcome_variable": "X4EVRATNDCLG",
        "treatment": {
            "variable": "X1MTHEFF",
            "operationalization": "median_split_binary",
        },
        "adjustment_set": [
            "X1SES",
            "X1TXMTSCOR",
            "X1SEX",
            "X1LOCALE",
            "X1RACE",
            "X1PAREDU",
        ],
    }


def _registry() -> dict:
    return {
        "variables": {
            "predictors": {
                "demographic": [
                    {"name": "X1SES", "type": "continuous"},
                    {"name": "X1SEX", "type": "binary"},
                    {"name": "X1LOCALE", "type": "categorical"},
                    {"name": "X1RACE", "type": "categorical"},
                    {"name": "X1PAREDU", "type": "categorical"},
                ],
                "academic": [
                    {"name": "X1TXMTSCOR", "type": "continuous"},
                ],
            }
        }
    }


def _frame(n: int, rng: np.random.Generator) -> tuple[pd.DataFrame, pd.DataFrame]:
    """A design with what the recorded designs hold.

    A complete 0/1 group (sex), a complete group written as True/False
    (locale), a complete group with a comma in a level's name (race), and a
    group in which a quarter of the students have no level set (parental
    education).
    """
    ses = rng.normal(size=n)
    score = rng.normal(size=n)
    treated = (rng.random(n) < 1 / (1 + np.exp(-0.5 * ses))).astype(int)
    sex = rng.integers(0, 2, size=n)
    locale = rng.integers(0, 3, size=n)
    race = rng.integers(0, 3, size=n)
    paredu = rng.integers(0, 4, size=n)  # 3: no recorded level
    design = pd.DataFrame(
        {
            "X1MTHEFF_binary": treated,
            "X1SES": ses,
            "X1TXMTSCOR": score,
            "X1SEX_Female": (sex == 0).astype(int),
            "X1SEX_Male": (sex == 1).astype(int),
            "X1LOCALE_City": locale == 0,
            "X1LOCALE_Suburb": locale == 1,
            "X1LOCALE_Town": locale == 2,
            "X1RACE_White": (race == 0).astype(int),
            COMMA_NAME: (race == 1).astype(int),
            "X1RACE_Black": (race == 2).astype(int),
            "X1PAREDU_High school diploma or GED": (paredu == 0).astype(int),
            "X1PAREDU_Bachelor's degree": (paredu == 1).astype(int),
            "X1PAREDU_Master's degree": (paredu == 2).astype(int),
        }
    )
    outcome = pd.DataFrame(
        {"X4EVRATNDCLG": (rng.random(n) < 0.6 + 0.1 * treated).astype(int)}
    )
    return design, outcome


def _write_design(
    folder: Path,
    *,
    n_train: int = 900,
    n_test: int = 300,
    extra: dict | None = None,
) -> pd.DataFrame:
    rng = np.random.default_rng(31)
    train, train_y = _frame(n_train, rng)
    test, test_y = _frame(n_test, rng)
    for name, values in (extra or {}).items():
        train[name] = values(train)
        test[name] = values(test)
    folder.mkdir(parents=True, exist_ok=True)
    train.to_csv(folder / "train_X.csv", index=False)
    test.to_csv(folder / "test_X.csv", index=False)
    train_y.to_csv(folder / "train_y.csv", index=False)
    test_y.to_csv(folder / "test_y.csv", index=False)
    return train


def _sums(folder: Path) -> dict[str, str]:
    return {
        name: hashlib.sha256((folder / name).read_bytes()).hexdigest()
        for name in ("train_X.csv", "test_X.csv", "train_y.csv", "test_y.csv")
    }


def _log_text(folder: Path) -> str:
    path = folder / "pipeline.log"
    return path.read_text(encoding="utf-8") if path.exists() else ""


def _host(folder: Path, spec: dict | None = None):
    """The real Orchestrator class with its real methods, and no model.

    The test this batch repairs used a stand-in object that lacked a method
    the function calls, so the function's last handler caught the
    AttributeError and the test passed without reaching the line it was
    written for. Here the object is the class itself, built without its
    constructor (which would build the agents).
    """
    from src.context import PipelineContext
    from src.orchestrator import Orchestrator

    orch = object.__new__(Orchestrator)
    orch.ctx = PipelineContext(
        dataset_name="hsls09_public", raw_data_path="", output_dir=str(folder)
    )
    orch.ctx.research_spec = spec or _spec()
    orch.ctx.data_report = {"validation_passed": True, "analytic_n": 1200, "n_test": 300}
    orch.config = {}
    orch.findings_memory = None
    orch.data_engineer = MagicMock()
    orch.data_engineer.load_registry.return_value = _registry()
    orch._save_checkpoint = MagicMock()
    orch._inject_skills = MagicMock()
    orch._check_cost = MagicMock()
    return orch


# ---------------------------------------------------------------------------
# The check itself
# ---------------------------------------------------------------------------


def test_the_check_sets_one_level_of_each_complete_group_aside_and_rewrites_nothing(
    tmp_path: Path,
) -> None:
    from src.collinearity import check_design_rank

    train = _write_design(tmp_path)
    before = _sums(tmp_path)
    record = check_design_rank(
        str(tmp_path), spec=_spec(), protected=("X1MTHEFF_binary",)
    )
    assert _sums(tmp_path) == before, "the check rewrote a file of the data stage"
    assert record["files_rewritten"] == []
    assert record["n_rows"] == 900 and record["n_columns"] == 14
    # Sex, locale (True/False cells) and race (a name with a comma) are
    # complete; parental education is not: a quarter of the rows has no level.
    assert sorted(record["complete_groups"]) == ["X1LOCALE", "X1RACE", "X1SEX"]
    assert COMMA_NAME in record["complete_groups"]["X1RACE"]
    assert list(record["incomplete_groups"]) == ["X1PAREDU"]
    no_level = int(
        (train[[c for c in train.columns if c.startswith("X1PAREDU_")]].sum(axis=1) == 0).sum()
    )
    assert 150 < no_level < 300
    assert record["incomplete_groups"]["X1PAREDU"]["rows_not_summing_to_one"] == no_level
    # 14 columns, three set aside, and the intercept: rank 12 of 12.
    assert record["n_levels_set_aside"] == 3
    assert record["n_columns_checked"] == 11
    assert record["rank_with_intercept"] == 12
    assert record["full_rank_with_intercept"] is True
    assert record["dependent_columns"] == []
    # No reference level is named: the estimators choose their own.
    assert "reference_levels" not in record and "dropped" not in record
    on_disk = json.loads((tmp_path / "design_rank_check.json").read_text(encoding="utf-8"))
    assert on_disk == record


def test_a_group_with_students_at_no_level_keeps_all_its_columns(tmp_path: Path) -> None:
    """The step as Phase 1i wrote it dropped a level of such a group too.

    On the 38 recorded designs that was 80 of the 196 columns it would have
    dropped: the students with no recorded parental education would have been
    merged into the reference category. Such a group is not collinear with
    the intercept, and the check leaves it whole.
    """
    from src.collinearity import check_design_rank

    _write_design(tmp_path)
    record = check_design_rank(str(tmp_path), spec=_spec(), protected=("X1MTHEFF_binary",))
    assert len(record["incomplete_groups"]["X1PAREDU"]["columns"]) == 3
    # Were a level of it set aside as well, 10 columns would be checked.
    assert record["n_columns_checked"] == 11


def test_a_group_of_imputed_fractions_that_sums_to_one_is_complete(tmp_path: Path) -> None:
    from src.collinearity import check_design_rank

    def fractions(frame: pd.DataFrame) -> pd.Series:
        return pd.Series(np.where(frame["X1SES"] > 1.0, 0.4, frame["X1SEX_Female"]))

    train = _write_design(tmp_path)
    # Rewrite the sex pair as an imputer leaves it: 0.4 and 0.6 in some rows.
    for name in ("train_X.csv", "test_X.csv"):
        frame = pd.read_csv(tmp_path / name)
        female = fractions(frame)
        frame["X1SEX_Female"] = female
        frame["X1SEX_Male"] = 1.0 - female
        frame.to_csv(tmp_path / name, index=False)
    assert (train["X1SES"] > 1.0).sum() > 50
    record = check_design_rank(str(tmp_path), spec=_spec(), protected=("X1MTHEFF_binary",))
    assert "X1SEX" in record["complete_groups"]
    assert record["full_rank_with_intercept"] is True


def test_a_column_that_adds_nothing_is_named_and_nothing_is_rewritten(tmp_path: Path) -> None:
    from src.collinearity import check_design_rank

    _write_design(
        tmp_path,
        extra={
            "DUPLICATE": lambda frame: frame["X1SES"] * 2.0,
            "CONSTANT": lambda frame: 1.0,
        },
    )
    before = _sums(tmp_path)
    record = check_design_rank(str(tmp_path), spec=_spec(), protected=("X1MTHEFF_binary",))
    assert _sums(tmp_path) == before
    assert record["full_rank_with_intercept"] is False
    assert record["dependent_columns"] == ["DUPLICATE", "CONSTANT"]
    assert record["constant_columns"] == ["CONSTANT"]
    assert record["rank_with_intercept"] == 12 and record["n_columns_checked"] == 13


def test_the_check_run_twice_gives_the_same_record_and_the_same_files(tmp_path: Path) -> None:
    """The step as written was not safe to run twice (129 more columns)."""
    from src.collinearity import check_design_rank

    _write_design(tmp_path)
    before = _sums(tmp_path)
    first = check_design_rank(str(tmp_path), spec=_spec(), protected=("X1MTHEFF_binary",))
    second = check_design_rank(str(tmp_path), spec=_spec(), protected=("X1MTHEFF_binary",))
    assert first == second and _sums(tmp_path) == before


# ---------------------------------------------------------------------------
# The real function of the host, on real files
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("task_type", ["causal_soo", "causal_itr"])
def test_after_a_healthy_data_stage_the_check_has_run_and_says_so(
    tmp_path: Path, task_type: str
) -> None:
    _write_design(tmp_path)
    before = _sums(tmp_path)
    orch = _host(tmp_path, _spec(task_type))
    assert orch._run_post_de_preflight() is None
    log = _log_text(tmp_path)
    assert "treated as pass" not in log, log
    assert "SWALLOWED HOST ERROR" not in log, log
    assert "Design check: 14 columns" in log, log
    record = json.loads((tmp_path / "design_rank_check.json").read_text(encoding="utf-8"))
    assert record["full_rank_with_intercept"] is True
    assert record["protected_columns"] == ["X1MTHEFF_binary"]
    assert _sums(tmp_path) == before, "the host rewrote a file of the data stage"
    assert orch.ctx.errors == []


def test_a_rank_deficient_design_returns_its_violation_and_keeps_its_one_retry(
    tmp_path: Path,
) -> None:
    from src.orchestrator import Orchestrator

    _write_design(tmp_path, extra={"DUPLICATE": lambda frame: frame["X1SES"] * 2.0})
    orch = _host(tmp_path)
    violation = Orchestrator._run_post_de_preflight(orch)
    assert violation is not None
    assert "rank-deficient" in violation and "DUPLICATE" in violation
    assert "rank 12 of 13" in violation
    assert "reference-coding every" not in violation  # nothing was reference-coded
    # The Data Engineer is not shown the Analyst's skill the old sentence
    # named, and its own skill says to keep every level: the sentence agrees.
    assert "causal-regression-adjustment" not in violation
    assert "keep every level" in violation

    # Through the guards: one targeted retry, whose output is healthy.
    def retry(**_kwargs):
        _write_design(tmp_path)
        return {"validation_passed": True, "analytic_n": 1200, "n_test": 300}

    orch.data_engineer.run.side_effect = retry
    result = orch._validate_de_outputs(dict(orch.ctx.data_report))
    assert orch.data_engineer.run.call_count == 1
    assert "DUPLICATE" in orch.data_engineer.run.call_args.kwargs["revision_instructions"]
    assert result["validation_passed"] is True
    assert "Post-DE pre-flight retry produced a compliant matrix" in _log_text(tmp_path)


def test_a_missing_design_file_is_the_data_stages_fault_and_keeps_the_retry(
    tmp_path: Path,
) -> None:
    orch = _host(tmp_path)  # no train_X.csv at all
    violation = orch._run_post_de_preflight()
    assert violation is not None, "a file that is not there was treated as a pass"
    assert "train_X.csv" in violation and "could not be read" in violation
    assert "treated as pass" not in _log_text(tmp_path)
    assert orch.ctx.errors == []  # a violation, not a stop


def test_an_unreadable_design_file_is_the_data_stages_fault_too(tmp_path: Path) -> None:
    _write_design(tmp_path)
    (tmp_path / "train_X.csv").write_bytes(b"")
    orch = _host(tmp_path)
    violation = orch._run_post_de_preflight()
    assert violation is not None and "train_X.csv" in violation


def test_an_error_of_the_hosts_own_stops_the_run_and_spends_no_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The dead line, planted again: it must stop the run, not pass."""
    import src.orchestrator as orchestrator_module
    from src.context import PipelineState

    def planted(*_args, **_kwargs):
        raise NameError("name 'train_X' is not defined")

    monkeypatch.setattr(orchestrator_module, "_resolve_treatment_column", planted)
    _write_design(tmp_path)
    orch = _host(tmp_path)
    orch.findings_memory = MagicMock()
    with pytest.raises(orchestrator_module._StageAbort) as raised:
        orch._validate_de_outputs(dict(orch.ctx.data_report))
    assert isinstance(raised.value, orchestrator_module._HostCheckAbort)
    assert orch.data_engineer.run.call_count == 0, "a retry cannot repair the host"
    assert orch.ctx.current_state == PipelineState.ABORTED
    reason = orch.ctx.terminal_reason
    assert reason.startswith("host_check_defect: "), reason
    assert "NameError" in reason and "train_X" in reason
    assert "A check that cannot run is not a check that passed" in reason
    assert "it says nothing about the question" in reason
    assert "not of the data" not in reason  # the host cannot know that
    log = _log_text(tmp_path)
    assert "treated as pass" not in log
    assert "ABORTED: host_check_defect" in log
    # A defect of the host is not a finding about the question.
    assert orch.findings_memory.add_run.call_count == 0


def test_the_first_pass_ends_the_run_on_a_host_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import src.orchestrator as orchestrator_module
    from src.context import PipelineState

    monkeypatch.setattr(
        orchestrator_module,
        "_resolve_treatment_column",
        lambda *_a, **_k: (_ for _ in ()).throw(KeyError("planted")),
    )
    _write_design(tmp_path)
    orch = _host(tmp_path)
    orch.data_engineer.run.return_value = dict(orch.ctx.data_report)
    orch.ctx.current_state = PipelineState.ENGINEERING
    orch._run_engineering()
    assert orch.ctx.current_state == PipelineState.ABORTED
    assert "ENGINEERING" not in orch.ctx.completed_stages
    assert orch.ctx.terminal_reason.startswith("host_check_defect: ")
    # Not booked a second time as "ENGINEERING failed".
    assert not any(str(item).startswith("ENGINEERING failed") for item in orch.ctx.errors)


def test_on_the_revision_path_a_host_error_keeps_its_own_reason(tmp_path: Path) -> None:
    """_run_revising booked every stage abort as a data-contract abort."""
    import src.orchestrator as orchestrator_module
    from src.context import PipelineState

    orch = _host(tmp_path)

    def host_defect() -> None:
        orch._host_check_could_not_run("the check after the data stage", NameError("planted"))

    orch._execute_revisions = host_defect
    orch._run_revising()
    assert orch.ctx.current_state == PipelineState.ABORTED
    assert orch.ctx.terminal_reason.startswith("host_check_defect: "), orch.ctx.terminal_reason
    assert "data_contract_abort" not in orch.ctx.terminal_reason

    # A contract abort is booked as before.
    other = _host(tmp_path / "other")
    (tmp_path / "other").mkdir()

    def contract_abort() -> None:
        raise orchestrator_module._StageAbort("preflight-contract")

    other._execute_revisions = contract_abort
    other._run_revising()
    assert other.ctx.terminal_reason == "data_contract_abort: preflight-contract"


def test_a_registry_that_does_not_load_is_no_longer_silent(tmp_path: Path) -> None:
    """Listed as a defect of its own; here it only stops being silent."""
    _write_design(tmp_path)
    orch = _host(tmp_path)
    orch.data_engineer.load_registry.side_effect = RuntimeError("no registry here")
    assert orch._run_post_de_preflight() is None  # as before: the checks go on without it
    log = _log_text(tmp_path)
    assert "SWALLOWED HOST ERROR (the registry for the check after the data stage)" in log
    assert orch.ctx.swallowed_host_errors == [
        {
            "where": "the registry for the check after the data stage",
            "error": "RuntimeError: no registry here",
        }
    ]


# ---------------------------------------------------------------------------
# The whole data stage of a causal run, on the host as a run builds it
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("task_type", ["causal_soo", "causal_itr"])
def test_the_data_stage_of_a_causal_run_leaves_every_record_of_the_host(
    tmp_path: Path, task_type: str
) -> None:
    """The stubbed runs of tests/test_end_to_end.py are prediction runs only.

    Here the Orchestrator is built by its own constructor from config.yaml,
    with its real registry, checkpoint and cost check, and runs its whole
    ENGINEERING stage on a causal spec. Only the Data Engineer's model call is
    replaced, by a function that writes the four files. (The stages after it
    are not run here: a stubbed causal analysis is not built in this batch.)
    """
    from src.config import load_config
    from src.context import PipelineContext, PipelineState
    from src.orchestrator import Orchestrator

    config_path = str(Path(__file__).parent.parent / "config.yaml")
    ctx = PipelineContext(
        dataset_name="hsls09_public",
        raw_data_path="data/raw/nonexistent.csv",
        output_dir=str(tmp_path),
    )
    orch = Orchestrator(ctx, load_config(config_path), config_path=config_path)
    orch.ctx.research_spec = _spec(task_type)
    report = {
        "validation_passed": True,
        "analytic_n": 1200,
        "n_train": 900,
        "n_test": 300,
        "warnings": [],
    }

    def data_stage(**_kwargs):
        _write_design(tmp_path)
        (tmp_path / "data_report.json").write_text(json.dumps(report), encoding="utf-8")
        return dict(report)

    orch.data_engineer.run = data_stage
    orch.ctx.current_state = PipelineState.ENGINEERING
    orch._run_engineering()

    log = _log_text(tmp_path)
    assert orch.ctx.current_state == PipelineState.ANALYZING, (orch.ctx.errors, log)
    assert "ENGINEERING" in orch.ctx.completed_stages
    assert "treated as pass" not in log and "SWALLOWED HOST ERROR" not in log, log
    assert "Design check: 14 columns" in log, log
    for name in (
        "design_rank_check.json",
        "analysis_frame.csv",
        "analysis_frame.json",
        "checkpoint.json",
    ):
        assert (tmp_path / name).exists(), name
    on_disk = json.loads((tmp_path / "data_report.json").read_text(encoding="utf-8"))
    assert "positivity_guard" in on_disk and "positivity_guard" in orch.ctx.data_report
    # What the agents are shown gains no record from the check.
    assert "design_encoding" not in on_disk and "design_rank_check" not in on_disk
    assert orch.ctx.swallowed_host_errors == []
    assert orch.ctx.errors == []


# ---------------------------------------------------------------------------
# More of what the batch's review found missing
# ---------------------------------------------------------------------------


def test_a_failed_write_of_the_hosts_own_is_the_hosts_and_spends_no_retry(
    tmp_path: Path,
) -> None:
    """A file error is the data stage's only while its files are being read.

    The first cut booked every OSError in the checks as "the design files
    could not be read": a paid retry that could not repair the host's own
    failed write, then a contract abort with an entry in the findings memory.
    """
    import src.orchestrator as orchestrator_module

    _write_design(tmp_path)
    (tmp_path / "design_rank_check.json").mkdir()  # the check's record cannot be written
    orch = _host(tmp_path)
    with pytest.raises(orchestrator_module._HostCheckAbort):
        orch._validate_de_outputs(dict(orch.ctx.data_report))
    assert orch.data_engineer.run.call_count == 0
    assert orch.ctx.terminal_reason.startswith("host_check_defect: ")
    assert "IsADirectoryError" in orch.ctx.terminal_reason
    assert "could not be read" not in orch.ctx.terminal_reason


def test_an_infinite_cell_is_the_data_stages_and_keeps_the_retry(tmp_path: Path) -> None:
    """The data stage's validation stops empty cells and lets inf through.

    The propensity probe then raised on it, and the first cut ended the run
    as "a defect of the pipeline, not of the data".
    """
    from src.orchestrator import design_files_fault

    _write_design(tmp_path, extra={"X1TXMTSCOR": lambda frame: frame["X1TXMTSCOR"].where(frame.index != 3, np.inf)})
    fault = design_files_fault(str(tmp_path))
    assert fault is not None and "infinite" in fault and "X1TXMTSCOR" in fault
    assert "2 cell(s)" in fault or "1 cell(s)" in fault
    orch = _host(tmp_path)
    assert orch._run_post_de_preflight() == fault
    assert orch.ctx.errors == []
    # A healthy design has no fault as a file.
    _write_design(tmp_path)
    assert design_files_fault(str(tmp_path)) is None


def test_the_stops_sentence_carries_one_line_of_the_error(tmp_path: Path) -> None:
    import src.orchestrator as orchestrator_module

    orch = _host(tmp_path)
    long_error = ValueError("Input X contains infinity.\nFor supervised learning, see https://example.invalid/a\nmore")
    with pytest.raises(orchestrator_module._HostCheckAbort):
        orch._host_check_could_not_run("the check after the data stage", long_error)
    assert "Input X contains infinity." in orch.ctx.terminal_reason
    assert "https://" not in orch.ctx.terminal_reason


def test_a_record_of_an_earlier_pass_does_not_outlive_a_pass_that_ends_before_the_check(
    tmp_path: Path,
) -> None:
    _write_design(tmp_path)
    orch = _host(tmp_path)
    assert orch._run_post_de_preflight() is None
    assert (tmp_path / "design_rank_check.json").exists()
    # The data stage writes again, and this time the contract stops the pass.
    _write_design(tmp_path, extra={"X1MTHEFF_binary": lambda frame: 1})
    violation = orch._run_post_de_preflight()
    # (The host drops a column that is constant in the test file, so the
    # contract then finds no treatment column: a violation before the check.)
    assert violation is not None and "treatment column" in violation
    assert not (tmp_path / "design_rank_check.json").exists()
    # The same when the pass ends before the causal part's checks begin: on
    # an infinite cell, on a missing design file, on a test split that is
    # too small.
    for spoil in ("infinite", "missing", "split"):
        _write_design(tmp_path)
        assert orch._run_post_de_preflight() is None
        assert (tmp_path / "design_rank_check.json").exists()
        if spoil == "infinite":
            _write_design(tmp_path, extra={"X1SES": lambda frame: frame["X1SES"].where(frame.index != 0, np.inf)})
        elif spoil == "missing":
            (tmp_path / "train_X.csv").unlink()
        else:
            _write_design(tmp_path, n_test=20)
        assert orch._run_post_de_preflight() is not None, spoil
        assert not (tmp_path / "design_rank_check.json").exists(), spoil


def test_every_writer_of_the_status_and_the_checkpoint_carry_the_swallowed_errors(
    tmp_path: Path,
) -> None:
    from src.context import PipelineContext, PipelineState
    from src.run_guard import RunGuardStop, write_stop_status

    entry = {"where": "the registry for the check after the data stage", "error": "RuntimeError: x"}
    # The terminal writer.
    orch = _host(tmp_path)
    orch._note_swallowed_error(entry["where"], RuntimeError("x"))
    orch.ctx.current_state = PipelineState.ABORTED
    orch._ensure_terminal_run_status()
    status = json.loads((tmp_path / "run_status.json").read_text(encoding="utf-8"))
    assert status["swallowed_host_errors"] == [entry]
    # The run guard's writer.
    other = tmp_path / "guard"
    other.mkdir()
    stop = RunGuardStop(limit="calls", spend_usd=0.1, calls=5, max_cost_usd=1.0, max_calls=5)
    written = write_stop_status(str(other), stop, swallowed_host_errors=[entry])
    assert written["swallowed_host_errors"] == [entry]
    assert json.loads((other / "run_status.json").read_text(encoding="utf-8"))[
        "swallowed_host_errors"
    ] == [entry]
    # The release writer and the run guard's caller name the key in their source.
    from src.orchestrator import Orchestrator

    assert 'status["swallowed_host_errors"]' in inspect.getsource(Orchestrator)
    assert "swallowed_host_errors=list(" in inspect.getsource(Orchestrator._handle_run_guard_stop)
    # The checkpoint, and the load a resumed run makes of it.
    ctx = PipelineContext(dataset_name="hsls09_public", raw_data_path="", output_dir=str(tmp_path))
    ctx.swallowed_host_errors.append(entry)
    assert PipelineContext.from_dict(ctx.to_dict()).swallowed_host_errors == [entry]
    resumed_dir = tmp_path / "resumed"
    resumed_dir.mkdir()
    ctx.output_dir = str(resumed_dir)
    (resumed_dir / "checkpoint.json").write_text(json.dumps(ctx.to_dict(), default=str), encoding="utf-8")
    resumed = _host(resumed_dir)
    resumed._adopt_analysis_result = MagicMock()
    try:
        resumed._load_checkpoint()
    except Exception:
        # Whatever the load does after it has restored the context (it
        # re-applies the analysis contracts, which this stand-in has not).
        pass
    assert resumed.ctx.swallowed_host_errors == [entry]
    # A checkpoint from before this batch has no such key: an empty list.
    old = ctx.to_dict()
    old.pop("swallowed_host_errors")
    assert PipelineContext.from_dict(old).swallowed_host_errors == []


def test_the_real_revision_chain_ends_a_run_on_a_host_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Through _run_agent and the guards, on the host as a run builds it."""
    import src.orchestrator as orchestrator_module
    from src.config import load_config
    from src.context import PipelineContext, PipelineState
    from src.orchestrator import Orchestrator

    config_path = str(Path(__file__).parent.parent / "config.yaml")
    ctx = PipelineContext(
        dataset_name="hsls09_public", raw_data_path="data/raw/nonexistent.csv", output_dir=str(tmp_path)
    )
    orch = Orchestrator(ctx, load_config(config_path), config_path=config_path)
    orch.findings_memory = MagicMock()
    orch.ctx.research_spec = _spec("causal_itr")
    calls = []

    def data_stage(**kwargs):
        calls.append(kwargs)
        _write_design(tmp_path)
        return {"validation_passed": True, "analytic_n": 1200, "n_train": 900, "n_test": 300}

    orch.data_engineer.run = data_stage
    monkeypatch.setattr(
        orchestrator_module,
        "_resolve_treatment_column",
        lambda *_a, **_k: (_ for _ in ()).throw(NameError("name 'train_X' is not defined")),
    )
    orch._execute_revisions = lambda: orch._run_agent(
        "DataEngineer", revision_instructions="write the files again"
    )
    orch._run_revising()
    assert orch.ctx.current_state == PipelineState.ABORTED
    assert orch.ctx.terminal_reason.startswith("host_check_defect: "), orch.ctx.terminal_reason
    assert len(calls) == 1, "no retry of the data stage is spent on the host"
    assert orch.findings_memory.add_run.call_count == 0
    assert "REVISING" not in orch.ctx.completed_stages


# ---------------------------------------------------------------------------
# Every handler of this step that catches an error and goes on, pinned
# ---------------------------------------------------------------------------

#: The functions of the host between the data stage's files and the analysis:
#: (module, class or None, function).
STEP = (
    ("src.orchestrator", None, "check_design_matrix_width"),
    ("src.orchestrator", None, "preserve_failed_script"),
    ("src.orchestrator", None, "check_constant_test_columns"),
    ("src.orchestrator", None, "drop_constant_test_columns"),
    ("src.orchestrator", None, "design_files_fault"),
    ("src.orchestrator", None, "_adapter_protected_attributes"),
    ("src.orchestrator", "Orchestrator", "_record_constant_column_drop"),
    ("src.orchestrator", "Orchestrator", "_record_positivity_guard"),
    ("src.orchestrator", "Orchestrator", "_record_design_check"),
    # Phase 1j batch 43: the guard before an analysis, the first pass's and
    # a revision cycle's (its handler is loud: the marker).
    ("src.orchestrator", "Orchestrator", "_apply_collinearity_guard"),
    ("src.orchestrator", "Orchestrator", "_remove_earlier_design_record"),
    ("src.orchestrator", "Orchestrator", "_note_swallowed_error"),
    ("src.orchestrator", "Orchestrator", "_host_check_could_not_run"),
    ("src.orchestrator", "Orchestrator", "_run_post_de_preflight"),
    ("src.orchestrator", "Orchestrator", "_validate_de_outputs"),
    ("src.orchestrator", "Orchestrator", "_run_engineering"),
    ("src.orchestrator", "Orchestrator", "_run_revising"),
    ("src.causal_data_contract", None, "assert_causal_soo_data_contract"),
    ("src.causal_data_contract", None, "repair_dummied_treatment"),
    ("src.causal_data_contract", None, "resolve_positivity_spec"),
    ("src.causal_data_contract", None, "assess_causal_positivity"),
    ("src.causal_data_contract", None, "write_positivity_record"),
    ("src.causal_data_contract", None, "assert_causal_soo_matrix_contract"),
    ("src.causal_frame", None, "_read_csv"),
    ("src.causal_frame", None, "_attach_groups"),
    ("src.causal_frame", None, "build_causal_analysis_frame"),
    ("src.causal_frame", None, "_sha256_file"),
    ("src.collinearity", None, "_cell_number"),
    ("src.collinearity", None, "_read_design"),
    ("src.collinearity", None, "_float_column"),
    ("src.collinearity", None, "_categorical_groups"),
    ("src.collinearity", None, "check_design_rank"),
)

#: A handler is LOUD when a statement of its own body (not one inside an
#: ``if``) raises, or calls one of these. Every other handler of the step
#: must stand below with its reason: a bare ``return``, a ``return None``,
#: a ``pass`` and a returned value alike.
LOUD_CALLS = {
    "self._abort",
    "self._host_check_could_not_run",
    "self._note_swallowed_error",
}

#: (function, what it catches, the first words of its body) -> why it may.
#: A new handler in the step that is neither loud nor here fails this test:
#: make it stop the run, give it the marker, or add it here with its reason.
QUIET_HANDLERS = {
    # Helpers for every task type, before the causal part. They pass when
    # they cannot read a file: the rule "the pre-flight must never be the
    # thing that breaks a healthy run", which this batch replaced for the
    # causal part only. The data stage's validation has read the same files.
    ("check_design_matrix_width", "Exception", "return None"): "cannot read the width: no width violation",
    ("check_constant_test_columns", "(OSError, StopIteration, ValueError)", "return None"): "cannot read the test file: no violation",
    ("drop_constant_test_columns", "(OSError, ValueError)", "return None"): "cannot read the test file: nothing dropped",
    ("drop_constant_test_columns", "(OSError, ValueError)", "continue"): "LISTED: one of the two files could not be read again; the function still returns its drop record although that file keeps the columns",
    ("preserve_failed_script", "OSError", "pass"): "a copy of a failed script, for the record only",
    ("_adapter_protected_attributes", "Exception", "return None"): "no list of protected attributes: the frame's record goes without it",
    # Returned as a violation: one targeted retry of the data stage.
    ("design_files_fault", "_data_stage_file_errors()", "return 'The design file ' + name + \" could not be read by the host's\""): "a violation",
    ("_run_post_de_preflight", "CausalDataContractError", "return str(cdce)"): "a violation",
    # Fails closed: a test file that cannot be read counts as zero rows, and
    # zero rows is a violation.
    ("_run_post_de_preflight", "Exception", "test_rows = 0"): "counted as zero rows, which is a violation",
    # The host's record stays in the run's own report, in memory, where the
    # agents read it; only the copy in data_report.json is not updated.
    ("_record_constant_column_drop", "(OSError, ValueError)", "return"): "the record stays in memory",
    ("_record_constant_column_drop", "OSError", "pass"): "the record stays in memory",
    ("_record_positivity_guard", "(OSError, ValueError)", "return"): "the record stays in memory",
    ("_record_positivity_guard", "OSError", "pass"): "the record stays in memory",
    ("assert_causal_soo_matrix_contract", "OSError", "pass"): "LISTED: the positivity record's file is not written; the record still reaches the report",
    # A context object that takes no new field: the marker is in the log.
    ("_note_swallowed_error", "Exception", "return"): "the marker is logged before",
    # Whoever raised the stage abort has ended the run and said why.
    ("_run_engineering", "_StageAbort", "return"): "the run is ended",
    ("_run_revising", "_StageAbort", "self._log('Orchestrator', 'REVISING aborted by a d"): "ends the run: ABORTED, with the reason",
    # The analysis frame.
    ("_read_csv", "(OSError, ValueError)", "return None"): "the caller stops the stage on None",
    ("_attach_groups", "(OSError, ValueError)", "return (frame, None)"): "LISTED: unreadable school ids give a frame with no group column, in silence",
    ("build_causal_analysis_frame", "OSError", "pass"): "the frame's record stays in memory",
    ("_sha256_file", "OSError", "return None"): "a hash for the record only",
    # A cell that is no number reads as 0 (a rule of 2026-11-17, with its own tests).
    ("_cell_number", "(TypeError, ValueError)", "try:"): "words True and False are read next",
    ("_cell_number", "Exception", "return 0.0"): "a cell that cannot be spelled is 0",
}


def _is_loud(handler: ast.ExceptHandler) -> bool:
    """The one rule, used by the pin and by the test of the rule."""
    return any(
        isinstance(statement, ast.Raise)
        or (
            isinstance(statement, ast.Expr)
            and isinstance(statement.value, ast.Call)
            and ast.unparse(statement.value.func) in LOUD_CALLS
        )
        for statement in handler.body
    )


def _step_handlers() -> list[tuple[str, str, str, bool]]:
    import importlib

    found = []
    for module_name, class_name, function_name in STEP:
        module = importlib.import_module(module_name)
        owner = getattr(module, class_name) if class_name else module
        source = textwrap.dedent(inspect.getsource(getattr(owner, function_name)))
        for node in ast.walk(ast.parse(source)):
            if not isinstance(node, ast.ExceptHandler):
                continue
            kind = ast.unparse(node.type) if node.type is not None else "(bare)"
            first = ast.unparse(node.body[0]).splitlines()[0][:48]
            found.append((function_name, kind, first, _is_loud(node)))
    return found


def test_every_quiet_handler_of_the_step_is_pinned_with_its_reason() -> None:
    """By count: a second handler of a shape that is already pinned fails too."""
    from collections import Counter

    quiet = Counter((name, kind, first) for name, kind, first, loud in _step_handlers() if not loud)
    pinned = Counter((name, kind, first[:48]) for name, kind, first in QUIET_HANDLERS)
    assert quiet == pinned, sorted((quiet - pinned) + (pinned - quiet))
    assert max(pinned.values()) == 1


def test_the_rule_for_loud_does_not_let_a_quiet_return_through() -> None:
    """The first cut of this test counted any ``return <value>`` as loud.

    In the check after the data stage ``return None`` means "no violation",
    so the commonest shape of a swallowed error passed the pin: "log, then
    return None", "return None" alone, "return {}", and a raise inside
    ``if False``. Each is quiet by the rule above.
    """
    shapes = {
        "log, then return None": "self._log('x', 'y')\n        return None",
        "return None alone": "return None",
        "an empty mapping": "return {}",
        "a raise that cannot be reached": "if False:\n            raise",
        "pass": "pass",
        "the marker": "self._note_swallowed_error('here', exc)",
        "a raise": "raise",
        "the stop": "self._host_check_could_not_run('here', exc)",
    }
    verdicts = {}
    for label, body in shapes.items():
        source = "def f(self):\n    try:\n        g()\n    except Exception as exc:\n        " + body + "\n"
        handler = next(n for n in ast.walk(ast.parse(source)) if isinstance(n, ast.ExceptHandler))
        verdicts[label] = _is_loud(handler)
    assert verdicts == {
        "log, then return None": False,
        "return None alone": False,
        "an empty mapping": False,
        "a raise that cannot be reached": False,
        "pass": False,
        "the marker": True,
        "a raise": True,
        "the stop": True,
    }


def test_the_last_handler_of_the_check_no_longer_treats_an_error_as_a_pass() -> None:
    from src.orchestrator import Orchestrator

    source = textwrap.dedent(inspect.getsource(Orchestrator._run_post_de_preflight))
    assert "treated as pass" not in source
    # The dead line read a name the function never had.
    names = {node.id for node in ast.walk(ast.parse(source)) if isinstance(node, ast.Name)}
    assert "train_X" not in names
    assert "reference_code_design" not in names
    assert "check_design_rank" in names
