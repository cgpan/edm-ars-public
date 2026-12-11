"""The host's checks after the data stage, tried at no cost before a paid call.

The trial of 2026-11-18. One line of the host's check after the data stage of
a causal run read a name that did not exist. The NameError was caught, the
log said "treated as pass", and the step behind the line ran in no recorded
run: 148 passes in the recorded logs. The unit test of that function used a
stand-in object that lacked a method the function calls, so it ended in the
same handler and passed.

A slip of that kind must not be found at paid time, and not by a pilot cell
that happens to be a prediction cell (the function returns before the causal
part for those). So this module runs the host as a run builds it: the
Orchestrator made by its own constructor from config.yaml, with its real
registry, checkpoint and cost check, on a small design written into a
temporary folder. Only the data stage's model call is replaced, by a function
that writes the files. No model is called, by construction three times
over: every agent's model call is replaced by one that raises; for the time
of the self-test the provider keys in this process's environment are
placeholders that are no keys (the constructor asks for a key to be present,
and where the round runner starts this command none is: a run loads its keys
when src.main is imported, and this is not src.main); and no stage that
calls a model is run. The sandbox's host fallback is allowed for the same
time, so that building the host does not need a Docker daemon: the self-test
executes no generated code. The findings memory is switched off, and nothing
outside the temporary folder is written. The environment is put back as it
was when the self-test ends.

What it walks, because these are the branches the recorded causal cells took
(of 35 recorded positivity records, 23 are an ATT or a declared overlap
population):

* three kinds of run: a treatment effect with an ATT estimand; a treatment
  rule with a declared overlap population; a treatment rule that declares
  neither. For each: the whole ENGINEERING stage on a healthy design, then
  the data stage once more as a revision cycle reaches it. Asked of both:
  the stage completes, the design check has run and left its record, the
  positivity record is of the kind the spec declares, the analysis frame is
  there, no log line says that an error was swallowed or treated as a pass,
  and no file of the data stage was rewritten;
* the one targeted retry: a design with a column that adds nothing is sent
  back with that column's name, and the healthy design the data stage then
  writes passes; a design that stays deficient ends the run as a contract
  abort (a check that cannot fail is no check);
* a column that is constant in the test file is dropped and recorded;
* a treatment written as a pair of dummy columns is repaired;
* a missing design file and a design with an infinite cell are sent back as
  the data stage's to write again;
* the data stage's own validation holds its files to the host's count of the
  students who have a treatment value (Phase 1j batch 30): files that hold
  exactly those students in the host's arms pass, files with more rows are
  failed with the files' own numbers, and a causal run with no count from the
  host fails closed as the host's defect.

What it does not walk: the analysis and everything after it, a run that is
resumed from a checkpoint, and designs it does not build. It finds a slip in
the branches above; it is no proof of the branches it does not enter.

``python -m src.host_selftest`` prints the whole record and exits 1 when a
check failed. The round runner runs that command before it launches anything,
in a dry run and in a paid round, and refuses to start on a problem.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any, Callable, Optional

SCHEMA = "host-selftest/2"
ROOT = Path(__file__).resolve().parents[1]
N_TRAIN = 2400
N_TEST = 800
EXTRA = "NOTHINGNEW"
#: Words that must not stand in the log of a pass that should be healthy.
FORBIDDEN_LOG_WORDS: tuple[str, ...] = ("SWALLOWED HOST ERROR", "treated as pass")

#: The three kinds of causal run, by what their spec declares to the
#: positivity guard, as the four causal dev specs do.
KINDS: tuple[tuple[str, dict[str, Any]], ...] = (
    (
        "a treatment effect with an ATT estimand",
        {
            "task_type": "causal_soo",
            "target_estimand_hint": "ATT: the average effect on the treated students",
        },
    ),
    (
        "a treatment rule with a declared overlap population",
        {
            "task_type": "causal_itr",
            "estimand": "ATE",
            "overlap_population": {
                "propensity_min": 0.05,
                "propensity_max": 0.95,
                "apply_before": "cate_surface_and_policy_value",
                "record_exclusions_by_arm": True,
            },
        },
    ),
    ("a treatment rule that declares no estimand", {"task_type": "causal_itr"}),
)

#: Set for the time of the self-test, and put back afterwards. The values
#: are no keys: with them no model call could be paid for.
PLACEHOLDER = "host-selftest-placeholder-not-a-key"
KEY_VARIABLES: tuple[str, ...] = (
    "DEEPSEEK_API_KEY",
    "ANTHROPIC_API_KEY",
    "MINIMAX_API_KEY",
    "OPENAI_API_KEY",
)
HOST_FALLBACK_VARIABLE = "EDM_ARS_ALLOW_HOST_FALLBACK"

_CACHE: Optional[dict[str, Any]] = None


@contextlib.contextmanager
def _selftest_environment() -> Any:
    """Placeholders where the constructor asks for a key; no Docker needed."""
    names = KEY_VARIABLES + (HOST_FALLBACK_VARIABLE,)
    before = {name: os.environ.get(name) for name in names}
    try:
        for name in KEY_VARIABLES:
            os.environ[name] = PLACEHOLDER
        os.environ[HOST_FALLBACK_VARIABLE] = "1"
        yield
    finally:
        for name, value in before.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def _spec(declared: dict[str, Any]) -> dict[str, Any]:
    spec = {
        "outcome": {"variable": "X4EVRATNDCLG", "type": "binary"},
        "treatment": {"variable": "X1MTHEFF", "operationalization": "median_split_binary"},
        "adjustment_set": ["X1SES", "X1TXMTSCOR", "X1SEX", "X1LOCALE", "X1RACE", "X1PAREDU"],
    }
    spec.update(declared)
    return spec


def write_design(
    folder: Path,
    *,
    extra_column: bool = False,
    constant_in_test: bool = False,
    dummied_treatment: bool = False,
    infinite_cell: bool = False,
) -> None:
    """A small causal design with what the recorded designs hold.

    A complete 0/1 group, a complete group written as True/False, a complete
    group with a comma in a level's name, and a group in which about a
    quarter of the rows has no level set. The variable names are HSLS:09's,
    so that the registry's list of continuous variables has something to
    check. The keyword arguments make the faults the self-test plants.
    """
    import numpy as np
    import pandas as pd

    rng = np.random.default_rng(20261118)

    def frames(n: int, split: str) -> tuple[Any, Any]:
        ses = rng.normal(size=n)
        score = rng.normal(size=n)
        treated = (rng.random(n) < 1 / (1 + np.exp(-0.5 * ses))).astype(int)
        sex = rng.integers(0, 2, size=n)
        locale = rng.integers(0, 3, size=n)
        race = rng.integers(0, 3, size=n)
        paredu = rng.integers(0, 4, size=n)  # 3: no level set
        columns: dict[str, Any] = {}
        if dummied_treatment:
            columns["X1MTHEFF_binary_0"] = 1 - treated
            columns["X1MTHEFF_binary_1"] = treated
        else:
            columns["X1MTHEFF_binary"] = treated
        columns.update(
            {
                "X1SES": ses,
                "X1TXMTSCOR": score,
                "X1SEX_Female": (sex == 0).astype(int),
                "X1SEX_Male": (sex == 1).astype(int),
                "X1LOCALE_City": locale == 0,
                "X1LOCALE_Suburb": locale == 1,
                "X1LOCALE_Town": locale == 2,
                "X1RACE_White": (race == 0).astype(int),
                "X1RACE_Hispanic, race specified": (race == 1).astype(int),
                "X1RACE_Black": (race == 2).astype(int),
                "X1PAREDU_High school": (paredu == 0).astype(int),
                "X1PAREDU_Bachelor": (paredu == 1).astype(int),
                "X1PAREDU_Master": (paredu == 2).astype(int),
            }
        )
        design = pd.DataFrame(columns)
        if extra_column:
            design[EXTRA] = ses * 2.0
        if constant_in_test:
            design["RARELEVEL"] = (
                (rng.random(n) < 0.02).astype(int) if split == "train" else 0
            )
        if infinite_cell and split == "train":
            design.loc[0, "X1TXMTSCOR"] = np.inf
        outcome = pd.DataFrame(
            {"X4EVRATNDCLG": (rng.random(n) < 0.55 + 0.1 * treated).astype(int)}
        )
        return design, outcome

    folder.mkdir(parents=True, exist_ok=True)
    train, train_y = frames(N_TRAIN, "train")
    test, test_y = frames(N_TEST, "test")
    train.to_csv(folder / "train_X.csv", index=False)
    test.to_csv(folder / "test_X.csv", index=False)
    train_y.to_csv(folder / "train_y.csv", index=False)
    test_y.to_csv(folder / "test_y.csv", index=False)


def _report() -> dict[str, Any]:
    return {
        "validation_passed": True,
        "analytic_n": N_TRAIN + N_TEST,
        "n_train": N_TRAIN,
        "n_test": N_TEST,
        "warnings": [],
    }


class _DataStage:
    """Stands where the data stage's model call stands: it writes the files."""

    def __init__(self, folder: Path, writer: Callable[[int], None]) -> None:
        self.folder = folder
        self.writer = writer
        self.calls = 0
        self.sums_after_last_write: dict[str, str] = {}

    def __call__(self, **_kwargs: Any) -> dict[str, Any]:
        self.calls += 1
        self.writer(self.calls)
        report = _report()
        (self.folder / "data_report.json").write_text(json.dumps(report), encoding="utf-8")
        self.sums_after_last_write = _sums(self.folder)
        return report


def _no_model_call(*_args: Any, **_kwargs: Any) -> Any:
    raise RuntimeError("the host self-test makes no model call")


def _host(folder: Path, declared: dict[str, Any], writer: Callable[[int], None]) -> Any:
    """The Orchestrator as a run builds it, with the data stage's call replaced."""
    from src.config import load_config
    from src.context import PipelineContext, PipelineState
    from src.orchestrator import Orchestrator

    folder.mkdir(parents=True, exist_ok=True)
    config_path = str(ROOT / "config.yaml")
    ctx = PipelineContext(
        dataset_name="hsls09_public",
        raw_data_path="",
        output_dir=str(folder),
        task_type=str(declared["task_type"]),
    )
    orch = Orchestrator(ctx, load_config(config_path), config_path=config_path)
    orch.findings_memory = None  # a self-test writes no cross-run memory
    for agent in (
        orch.problem_formulator,
        orch.data_engineer,
        orch.analyst,
        orch.critic,
        orch.writer,
    ):
        agent.call_llm = _no_model_call  # whatever goes wrong, nothing is paid
    orch.ctx.research_spec = _spec(declared)
    orch.ctx.current_state = PipelineState.ENGINEERING
    orch.data_engineer.run = _DataStage(folder, writer)
    return orch


def _sums(folder: Path) -> dict[str, str]:
    return {
        name: hashlib.sha256((folder / name).read_bytes()).hexdigest()
        for name in ("train_X.csv", "test_X.csv", "train_y.csv", "test_y.csv")
        if (folder / name).exists()
    }


def _log(folder: Path) -> str:
    path = folder / "pipeline.log"
    return path.read_text(encoding="utf-8") if path.exists() else ""


def _healthy_faults(orch: Any, folder: Path, declared: dict[str, Any], what: str) -> list[str]:
    """What is wrong after a pass that should be healthy."""
    from src.context import PipelineState

    faults: list[str] = []
    log = _log(folder)
    if orch.ctx.current_state == PipelineState.ABORTED:
        return [what + " ended the run: " + str(orch.ctx.terminal_reason)[:300]]
    for words in FORBIDDEN_LOG_WORDS:
        if words in log:
            faults.append(what + ": the log holds " + repr(words))
    if "Design check: " not in log:
        faults.append(what + ": the design check logged nothing")
    record_path = folder / "design_rank_check.json"
    if not record_path.exists():
        faults.append(what + ": the design check left no record")
    else:
        record = json.loads(record_path.read_text(encoding="utf-8"))
        if not record.get("full_rank_with_intercept"):
            faults.append(what + ": the healthy design was found rank-deficient")
        if sorted(record.get("complete_groups") or {}) != ["X1LOCALE", "X1RACE", "X1SEX"]:
            faults.append(
                what + ": complete groups read as "
                + str(sorted(record.get("complete_groups") or {}))
            )
        if list(record.get("incomplete_groups") or {}) != ["X1PAREDU"]:
            faults.append(
                what + ": incomplete groups read as "
                + str(list(record.get("incomplete_groups") or {}))
            )
        if record.get("protected_columns") != ["X1MTHEFF_binary"]:
            faults.append(what + ": the treatment column was not resolved from the header")
        if record.get("frame_sha256") != _sums(folder).get("train_X.csv"):
            faults.append(what + ": the record is not of the design file on disk")
    positivity = (orch.ctx.data_report or {}).get("positivity_guard")
    if not isinstance(positivity, dict):
        faults.append(what + ": the positivity record did not reach the run's report")
    else:
        wanted = "ATT" if "ATT" in str(declared.get("target_estimand_hint") or "") else "ATE"
        if str(positivity.get("estimand")) != wanted:
            faults.append(
                what + ": the positivity record's estimand is "
                + str(positivity.get("estimand")) + ", the spec declares " + wanted
            )
        if bool(positivity.get("overlap_population")) != bool(declared.get("overlap_population")):
            faults.append(what + ": the declared overlap population is not in the positivity record")
    if not (folder / "analysis_frame.csv").exists():
        faults.append(what + ": the analysis frame was not written")
    stage = orch.data_engineer.run
    if _sums(folder) != stage.sums_after_last_write:
        faults.append(what + ": a file of the data stage was rewritten by the host")
    if orch.ctx.errors:
        faults.append(what + ": errors were recorded: " + "; ".join(str(e)[:200] for e in orch.ctx.errors))
    if getattr(orch.ctx, "swallowed_host_errors", None):
        faults.append(what + ": swallowed host errors were recorded")
    return faults


def _kind(label: str, declared: dict[str, Any], root: Path) -> list[str]:
    """The whole ENGINEERING stage on a healthy design, then a revision's data stage."""
    from src.context import PipelineState

    folder = root / label.replace(" ", "_").replace(",", "")
    orch = _host(folder, declared, lambda _call: write_design(folder))
    orch._run_engineering()
    faults = _healthy_faults(orch, folder, declared, "the first pass")
    if orch.ctx.current_state != PipelineState.ANALYZING or "ENGINEERING" not in orch.ctx.completed_stages:
        faults.append("the first pass did not complete ENGINEERING")
    if not (folder / "checkpoint.json").exists():
        faults.append("the first pass saved no checkpoint")
    if faults:
        return faults
    # A revision cycle reaches the data stage through _run_agent.
    orch._run_agent("DataEngineer", revision_instructions="host self-test: write the files again")
    faults = _healthy_faults(orch, folder, declared, "the revision's data stage")
    if orch.data_engineer.run.calls != 2:
        faults.append("the revision's data stage was called " + str(orch.data_engineer.run.calls - 1) + " time(s)")
    return faults


def _retry_repairs(root: Path) -> list[str]:
    from src.context import PipelineState

    folder = root / "retry_repairs"
    orch = _host(
        folder, KINDS[0][1], lambda call: write_design(folder, extra_column=(call == 1))
    )
    orch._run_engineering()
    log = _log(folder)
    faults = []
    if orch.data_engineer.run.calls != 2:
        faults.append("the data stage was called " + str(orch.data_engineer.run.calls) + " time(s), not 2")
    if "rank-deficient" not in log or EXTRA not in log:
        faults.append("the deficient design was not sent back with its column's name")
    if "Post-DE pre-flight retry produced a compliant matrix" not in log:
        faults.append("the retry's healthy design was not accepted")
    if orch.ctx.current_state != PipelineState.ANALYZING:
        faults.append("the stage did not complete after the retry: " + str(orch.ctx.terminal_reason)[:200])
    return faults + [f for f in _healthy_faults(orch, folder, KINDS[0][1], "after the retry") if "errors were recorded" not in f]


def _retry_fails(root: Path) -> list[str]:
    from src.context import PipelineState

    folder = root / "retry_fails"
    orch = _host(folder, KINDS[0][1], lambda _call: write_design(folder, extra_column=True))
    orch._run_engineering()
    reason = str(orch.ctx.terminal_reason or "")
    faults = []
    if orch.ctx.current_state != PipelineState.ABORTED:
        faults.append("a design that stays rank-deficient did not end the run")
    if "post-retry" not in reason or "rank-deficient" not in reason or EXTRA not in reason:
        faults.append("the stop's reason is not the contract's: " + reason[:200])
    if reason.startswith("host_check_defect"):
        faults.append("a fault of the design was booked as a defect of the host")
    if orch.data_engineer.run.calls != 2:
        faults.append("the data stage was called " + str(orch.data_engineer.run.calls) + " time(s), not 2")
    return faults


def _constant_test_column(root: Path) -> list[str]:
    folder = root / "constant_test_column"
    orch = _host(folder, KINDS[2][1], lambda _call: write_design(folder, constant_in_test=True))
    orch._run_engineering()
    log = _log(folder)
    faults = []
    if "constant test column" not in log or "RARELEVEL" not in log:
        faults.append("the column that is constant in the test file was not dropped and logged")
    header = (folder / "train_X.csv").read_text(encoding="utf-8").splitlines()[0]
    if "RARELEVEL" in header:
        faults.append("the constant test column is still in train_X.csv")
    for words in FORBIDDEN_LOG_WORDS:
        if words in log:
            faults.append("the log holds " + repr(words))
    if not (folder / "design_rank_check.json").exists():
        faults.append("the design check left no record")
    if orch.ctx.errors:
        faults.append("errors were recorded: " + "; ".join(str(e)[:200] for e in orch.ctx.errors))
    return faults


def _dummied_treatment(root: Path) -> list[str]:
    folder = root / "dummied_treatment"
    orch = _host(folder, KINDS[2][1], lambda _call: write_design(folder, dummied_treatment=True))
    orch._run_engineering()
    log = _log(folder)
    header = (folder / "train_X.csv").read_text(encoding="utf-8").splitlines()[0].split(",")
    faults = []
    if "X1MTHEFF_binary" not in header or "X1MTHEFF_binary_0" in header:
        faults.append("the treatment written as a pair of dummy columns was not repaired")
    for words in FORBIDDEN_LOG_WORDS:
        if words in log:
            faults.append("the log holds " + repr(words))
    if not (folder / "design_rank_check.json").exists():
        faults.append("the design check left no record")
    if orch.ctx.errors:
        faults.append("errors were recorded: " + "; ".join(str(e)[:200] for e in orch.ctx.errors))
    return faults


def _sent_back(root: Path, name: str, writer_kwargs: Optional[dict[str, Any]], words: str) -> list[str]:
    """A fault of the files: sent back once, then a contract abort, never a host defect."""
    from src.context import PipelineState

    folder = root / name

    def writer(_call: int) -> None:
        if writer_kwargs is None:
            folder.mkdir(parents=True, exist_ok=True)
            for stale in ("train_X.csv", "test_X.csv", "train_y.csv", "test_y.csv"):
                if (folder / stale).exists():
                    (folder / stale).unlink()
        else:
            write_design(folder, **writer_kwargs)

    orch = _host(folder, KINDS[0][1], writer)
    orch._run_engineering()
    reason = str(orch.ctx.terminal_reason or "")
    faults = []
    if orch.ctx.current_state != PipelineState.ABORTED:
        faults.append("the run did not end")
    if words not in reason or "post-retry" not in reason:
        faults.append("the stop's reason is not the file's fault: " + reason[:240])
    if reason.startswith("host_check_defect"):
        faults.append("a fault of the data stage's file was booked as a defect of the host")
    if orch.data_engineer.run.calls != 2:
        faults.append("the data stage was called " + str(orch.data_engineer.run.calls) + " time(s), not 2")
    return faults


def _treatment_count(root: Path) -> list[str]:
    """The data stage's validation against the host's count (batch 30).

    The count is the host's own (src.treatment_facts.compute, on a small
    frame that stands for the extraction), so that a slip in the count is
    found here too and not as a failed extraction before a paid call.
    """
    import numpy as np
    import pandas as pd

    from src import treatment_facts

    folder = root / "treatment_count"
    declared = dict(KINDS[2][1])
    orch = _host(folder, declared, lambda _call: None)
    # A treatment that is 0/1 already, as a derived treatment is.
    orch.ctx.research_spec["treatment"] = {"variable": "X1MTHEFF", "operationalization": "as recorded"}
    write_design(folder)
    both = pd.concat(
        [
            pd.read_csv(folder / "train_X.csv")["X1MTHEFF_binary"],
            pd.read_csv(folder / "test_X.csv")["X1MTHEFF_binary"],
        ],
        ignore_index=True,
    )
    rows = int(len(both))

    def extraction(extra_with_value: int) -> Any:
        """The design's students, more students with a value, 300 with none, 400 with no outcome."""
        value = list(both.astype(float)) + [1.0] * extra_with_value + [np.nan] * 300 + [0.0] * 400
        outcome = [1.0] * (rows + extra_with_value + 300) + [np.nan] * 400
        return pd.DataFrame({"X1MTHEFF": value, "X4EVRATNDCLG": outcome})

    def validate(count: Optional[dict[str, Any]], *, pair: bool = False) -> dict[str, Any]:
        write_design(folder, dummied_treatment=pair)
        manifest: dict[str, Any] = {"columns": {}, "derived": {}, "derived_variables": {}}
        if count is not None:
            manifest["treatment_facts"] = count
        (folder / "data_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        return orch.data_engineer._validate_outputs({"validation_passed": True, "analytic_n": 1})

    faults: list[str] = []
    right_count = treatment_facts.compute(extraction(0), orch.ctx.research_spec)
    if not right_count or not right_count.get("countable") or right_count.get("n_with_outcome_and_treatment_value") != rows:
        return ["the host's count of a 0/1 treatment is not the design's: " + str(right_count)[:200]]
    right = validate(right_count)
    if not right.get("validation_passed") or right.get("analytic_n") != rows:
        faults.append(
            "files that hold the host's students in the host's arms were not passed: "
            + "; ".join(str(w)[:160] for w in right.get("warnings") or [])
        )
    if not (folder / "treatment_check.json").exists():
        faults.append("the comparison left no record")
    # The same students with the treatment written as a pair of dummy columns
    # (<name>_binary_0, <name>_binary_1), under the spec that names that
    # column: the host's repair runs before the comparison.
    recorded_treatment = orch.ctx.research_spec["treatment"]
    orch.ctx.research_spec["treatment"] = _spec(declared)["treatment"]
    try:
        paired = validate(right_count, pair=True)
    finally:
        orch.ctx.research_spec["treatment"] = recorded_treatment
    if not paired.get("validation_passed"):
        faults.append(
            "the right students with the treatment written as a pair of dummy columns were not passed: "
            + "; ".join(str(w)[:160] for w in paired.get("warnings") or [])
        )
    fewer = dict(right_count)
    fewer["n_with_outcome_and_treatment_value"] = rows - 250
    more = validate(fewer)
    said = " ".join(str(w) for w in more.get("warnings") or [])
    if more.get("validation_passed") or "have a treatment value" not in said or f"{rows:,} rows" not in said:
        faults.append("files with rows the host did not count were not failed with their own numbers")
    if more.get("host_check_defect"):
        faults.append("a fault of the files was booked as the host's defect")
    other_arms = treatment_facts.compute(extraction(0).assign(X1MTHEFF=lambda f: 1.0 - f["X1MTHEFF"]), orch.ctx.research_spec)
    if validate(other_arms).get("validation_passed"):
        faults.append("files with the right rows in the wrong arms were passed")
    none = validate(None)
    if none.get("validation_passed") or "could not count" not in str(none.get("host_check_defect") or ""):
        faults.append("a causal run with no count from the host did not fail closed")
    if orch.data_engineer._uncountable_causal_run(orch.ctx.research_spec) is None:
        faults.append("a causal run with no count from the host would have reached the data stage's call")
    return faults


def post_de_selftest() -> dict[str, Any]:
    """Run every check of this module once; return the record."""
    checks: list[dict[str, Any]] = []
    problems: list[str] = []
    with tempfile.TemporaryDirectory(prefix="host_selftest_") as tmp:
        root = Path(tmp)
        plan: list[tuple[str, Callable[[], list[str]]]] = [
            (label + ": the stage and a revision's data stage on a healthy design",
             (lambda label=label, declared=declared: _kind(label, declared, root)))
            for label, declared in KINDS
        ]
        plan += [
            ("a rank-deficient design is sent back and the retry's design passes",
             lambda: _retry_repairs(root)),
            ("a design that stays rank-deficient ends the run as a contract abort",
             lambda: _retry_fails(root)),
            ("a column constant in the test file is dropped and recorded",
             lambda: _constant_test_column(root)),
            ("a treatment written as a pair of dummy columns is repaired",
             lambda: _dummied_treatment(root)),
            ("a missing design file is the data stage's to write again",
             lambda: _sent_back(root, "missing_file", None, "could not be read")),
            ("an infinite cell is the data stage's to repair",
             lambda: _sent_back(root, "infinite_cell", {"infinite_cell": True}, "infinite")),
            ("the data stage's validation holds its files to the host's count of treatment values",
             lambda: _treatment_count(root)),
        ]
        for label, check in plan:
            try:
                with _selftest_environment():
                    faults = check()
            except BaseException as exc:  # noqa: BLE001 - whatever it is, it is a failure
                if isinstance(exc, (KeyboardInterrupt, SystemExit)):
                    raise
                faults = ["raised " + type(exc).__name__ + ": " + str(exc)[:300]]
            checks.append({"check": label, "ok": not faults, "faults": faults})
            problems.extend(label + ": " + fault for fault in faults)
    return {
        "schema": SCHEMA,
        "n_checks": len(checks),
        "n_failed": sum(1 for entry in checks if not entry["ok"]),
        "checks": checks,
        "problems": problems,
    }


def result(*, fresh: bool = False) -> dict[str, Any]:
    """The self-test's record, run once per process (the code does not change in it)."""
    global _CACHE
    if _CACHE is None or fresh:
        _CACHE = post_de_selftest()
    return _CACHE


def problems() -> list[str]:
    return list(result()["problems"])


def main() -> int:
    record = result(fresh=True)
    print(json.dumps(record, indent=2))
    return 1 if record["problems"] else 0


if __name__ == "__main__":
    sys.exit(main())
