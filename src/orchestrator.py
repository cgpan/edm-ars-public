from __future__ import annotations

import copy
import csv
import logging
import json
import os
import re
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

from src import dataset_texts
from src import registry_resolver
from src.agents.analyst import Analyst
from src.agents.base import BaseAgent
from src.agents.critic import Critic
from src.agents.data_engineer import DataEngineer
from src.agents.problem_formulator import ProblemFormulator
from src.agents.writer import Writer
from src.causal_data_contract import (
    CausalDataContractError,
    _expected_treatment_names,
    _resolve_treatment_column,
    assert_causal_soo_data_contract,
    assert_causal_soo_matrix_contract,
    repair_dummied_treatment,
)
from src.causal_frame import CAUSAL_TASK_TYPES, build_causal_analysis_frame
from src.context import PipelineContext, PipelineState
from src.dataset_adapter import create_dataset_adapter
from src.findings_memory import FindingsMemory, RunEntry
from src.pre_critic_checks import PreCriticResult, run_pre_critic_checks
from src.review_gate import ReviewGate
from src.run_guard import RunGuard, RunGuardStop, write_stop_status
from src.sandbox import compile_latex, create_executor
from src.skills import Skill, SkillRegistry
from src.task_template import create_task_template

# Default per-layer caps for skill matching, sized so injected content
# stays comfortably under typical max-tokens budgets even when several
# skills compose via references.
_DEFAULT_SKILL_CAPS: dict[str, int] = {
    "task-type": 3,
    "dataset": 4,
    "methodology": 5,
    "writing": 5,
}

# Task-type-specific overrides (Phase 3b.6 / 6.1). Causal_soo runs need
# ALL FIVE M-skills (M1-M5: regression-adjustment, PSM, IPW, AIPW/TMLE,
# causal-forest) attached at the Analyst stage alongside G1-G5 + D1.
# That's 11 causal skills + ~4 generic methodology references = 15+;
# the prediction cap of 5 is too tight. Raising to 12 fits the 11
# causal-specific without overflowing the prompt budget.
_SKILL_CAPS_BY_TASK_TYPE: dict[str, dict[str, int]] = {
    "causal_soo": {
        "task-type": 3,
        "dataset": 4,
        "methodology": 12,
        "writing": 5,
    },
    # V3.1 Arc R: ITR inherits the causal budget; methodology cap +2
    # for the M6/M7 additions on top of the G-family + M5.
    "causal_itr": {
        "task-type": 3,
        "dataset": 4,
        "methodology": 14,
        "writing": 5,
    },
    "causal_did": {
        "task-type": 3,
        "dataset": 4,
        "methodology": 10,
        "writing": 5,
    },
    "psychometrics": {
        "task-type": 3,
        "dataset": 4,
        "methodology": 10,
        "writing": 5,
    },
}


#: Encoded design matrices wider than this are structural corruption, not
#: a modelling choice. A typical prediction spec of <=30 raw variables
#: encodes to ~50 columns; the observed failure reached 16,945.
MAX_ENCODED_COLUMNS = 500


def check_design_matrix_width(
    output_dir: str, max_columns: int = MAX_ENCODED_COLUMNS
) -> str | None:
    """Refuse a design matrix wide enough that nothing can train.

    A2. A continuous maths theta score (X1TXMTSCOR, 20,741 distinct
    values) was one-hot encoded into 16,705 dummy columns; the matrix
    reached 18,806 x 16,945 and 1.8 GB, and no model trained inside any
    timeout. Three consecutive runs failed, each misdiagnosed as
    "slowness".

    The generated guard existed and mutated the list it was iterating
    (``onehot_cols.remove(col)`` inside ``for col in onehot_cols``), which
    skips the next element and lets roughly half the offenders through.
    Prose guidance did not hold, so the ceiling is enforced here, where a
    violation triggers a targeted DataEngineer retry.

    A module-level function rather than a method: the pre-flight is
    exercised with lightweight stubs, and a new check should not require
    every caller to grow an attribute.

    Names the columns responsible rather than reporting only the total,
    because the actionable fact is WHICH variable exploded -- the failure
    presents as a timeout, which sends people to the model battery
    instead of the encoder.
    """
    train_X_path = Path(output_dir) / "train_X.csv"
    if not train_X_path.exists():
        return None
    try:
        import pandas as _pd

        header = _pd.read_csv(train_X_path, nrows=0)
    except Exception:  # noqa: BLE001
        # The pre-flight must never be the thing that breaks a healthy run.
        return None

    n_cols = len(header.columns)
    if n_cols <= max_columns:
        return None

    from collections import Counter

    parents = Counter(str(c).split("_")[0] for c in header.columns)
    worst = ", ".join(
        f"{name} -> {count} columns"
        for name, count in parents.most_common(3)
        if count > 1
    )
    return (
        f"Encoded design matrix has {n_cols} columns, above the ceiling of "
        f"{max_columns}. This is one-hot expansion of a CONTINUOUS "
        f"variable, not a modelling choice, and no model will train. Worst "
        f"offenders: {worst or 'unable to attribute'}. Decide categorical "
        "vs continuous from the DECLARED TYPE in the dataset registry, not "
        "from the pandas dtype after sentinel replacement -- mapping "
        "labelled sentinels to NaN turns a numeric column into object "
        "dtype and makes a continuous score look categorical. Build the "
        "one-hot list with a comprehension "
        "(`[c for c in cats if X[c].nunique() <= 100]`); never remove from "
        "a list while iterating over it."
    )


#: A handful of all-zero dummies is a rare category; a matrix where most
#: of them are constant is a broken encoding. The threshold exists so a
#: single sparse level does not abort a healthy run.
MAX_CONSTANT_TEST_COLUMNS = 3


def preserve_failed_script(output_dir: str, tag: str) -> None:
    """Keep the generated script that just failed, for post-mortem.

    The DataEngineer overwrites the generated script on retry and the
    pipeline deletes it at the end, so a failed run left nothing to read.
    run_20261031_191325 aborted with '0 rows after outcome drop' and the
    evidence was already gone: the registry and the CSV both checked out
    against the spec, so the defect sat in code nobody could look at.

    Best-effort by design: failing to copy must never mask the original
    failure.
    """
    source = Path(output_dir) / "_generated_script.py"
    if not source.exists():
        # Phase 1g 7.2 I38: only the disabled host fallback ever wrote
        # _generated_script.py, so under the Docker executor this copy preserved
        # nothing.  The DataEngineer writes the code it is about to run to
        # data_engineer_generated.py.
        source = Path(output_dir) / "data_engineer_generated.py"
    if not source.exists():
        return
    try:
        target = Path(output_dir) / f"_failed_script_{tag}.py"
        shutil.copy2(source, target)
        logger.warning("Preserved failing DE script: %s", target.name)
    except OSError:
        pass


def check_constant_test_columns(
    output_dir: str, max_constant: int = MAX_CONSTANT_TEST_COLUMNS
) -> str | None:
    """Refuse a test matrix whose columns carry no information.

    Returns a retry message naming the offending columns, or ``None``.

    A module-level function rather than a method, matching
    ``check_design_matrix_width``: the pre-flight is exercised with
    lightweight stubs and a new check should not require every caller to
    grow an attribute.
    """
    path = Path(output_dir) / "test_X.csv"
    if not path.exists():
        return None
    try:
        with open(path, encoding="utf-8", newline="") as f:
            rd = csv.reader(f)
            header = next(rd)
            firsts: list[str | None] = [None] * len(header)
            varies = [False] * len(header)
            n = 0
            for row in rd:
                n += 1
                for i in range(min(len(row), len(header))):
                    if varies[i]:
                        continue
                    if firsts[i] is None:
                        firsts[i] = row[i]
                    elif row[i] != firsts[i]:
                        varies[i] = True
    except (OSError, StopIteration, ValueError):
        # The pre-flight must never be the thing that breaks a healthy run.
        return None
    if not n:
        return None

    constant = [header[i] for i in range(len(header)) if not varies[i]]
    if len(constant) <= max_constant:
        return None

    return (
        f"{len(constant)} of {len(header)} columns in test_X.csv are CONSTANT "
        f"across all {n} test rows: {', '.join(constant[:10])}"
        + (" ..." if len(constant) > 10 else "")
        + ". A column with no variance in the test set cannot move a test "
        "prediction, yet it reaches the model and then a SHAP ranking the "
        "paper writes about. This is one-hot encoding fitted SEPARATELY on "
        "train and test and reconciled with reindex: the two splits drop "
        "different reference categories, so surviving columns land on the "
        "wrong labels and absent categories become all-zero. Fit the "
        "encoding ONCE on train and apply the same category mapping to "
        "test -- analysis_helpers.encode_categoricals(train_df, test_df, "
        "cat_cols) does this and returns an encoding_report naming each "
        "reference category. Compute constancy on BOTH splits, not just "
        "train."
    )




def drop_constant_test_columns(output_dir: str) -> dict | None:
    """Drop columns constant across the test split, from BOTH splits.

    Owner decision, 2026-10-31 (Q19). A one-hot dummy for a rare category is
    legitimately constant in a 20% test split, so refusing the run for that
    aborts on a property of the data rather than a mistake by the agent.
    run_20261031_162507 was the evidence: four constant columns, one retry,
    and no run at all.

    The columns cannot move a test prediction, so they are dropped from both
    splits and the drop is RECORDED (the return value goes into
    data_report.constant_columns_dropped), because an invisible repair is the
    same failure as an invisible defect.

    Returns {columns, n_before, n_after, n_rows} or None when nothing is
    constant.
    """
    out = Path(output_dir)
    test_path = out / "test_X.csv"
    if not test_path.exists():
        return None
    try:
        with open(test_path, encoding="utf-8", newline="") as f:
            rows = list(csv.reader(f))
    except (OSError, ValueError):
        return None
    # Two body rows are the minimum at which "constant" means anything: with
    # one row every column is trivially constant, and dropping them all would
    # destroy the matrix instead of repairing it. A one-row split is caught by
    # the degenerate-test-split check, which names the real problem.
    if len(rows) < 3:
        return None
    header, body = rows[0], rows[1:]
    constant: list[str] = []
    for index, name in enumerate(header):
        values = {row[index] if index < len(row) else "" for row in body}
        if len(values) == 1:
            constant.append(name)
    if not constant:
        return None
    keep = [index for index, name in enumerate(header) if name not in constant]
    for path in (test_path, out / "train_X.csv"):
        if not path.exists():
            continue
        try:
            with open(path, encoding="utf-8", newline="") as f:
                data = list(csv.reader(f))
        except (OSError, ValueError):
            continue
        if not data:
            continue
        with open(path, "w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([data[0][i] for i in keep if i < len(data[0])])
            for row in data[1:]:
                writer.writerow([row[i] if i < len(row) else "" for i in keep])
    return {
        "columns": constant,
        "n_before": len(header),
        "n_after": len(keep),
        "n_rows": len(body),
    }

def journal_format_status(config: dict[str, Any], output_dir: str) -> dict[str, Any]:
    """Run the deterministic journal-format check on a finished manuscript.

    Returns the JSON-ready status recorded in run_status.json (and written
    beside it as journal_format.json). Advisory by construction: the caller
    stores it, the release decision never reads it.

    A conference venue is reported as "not applicable" rather than "failed":
    the check asks whether a file is a journal manuscript, and asking it of a
    deliberate ACM submission would only manufacture noise.
    """
    from src.journal_format import check_journal_format
    from src.venues import resolve_venue

    try:
        profile = resolve_venue(config)
    except Exception as exc:  # noqa: BLE001 - a bad profile is recorded, not fatal
        return {"ran": False, "error": f"venue profile: {exc}"}

    if profile is not None and profile.style != "journal":
        return {
            "ran": False,
            "reason": f"conference venue {profile.name}: journal format not applicable",
        }

    paper_path = os.path.join(str(output_dir), "paper.tex")
    try:
        with open(paper_path, encoding="utf-8", errors="replace") as f:
            tex = f.read()
    except OSError as exc:
        return {"ran": False, "error": str(exc)}

    bib: str | None = None
    bib_path = os.path.join(str(output_dir), "references.bib")
    if os.path.exists(bib_path):
        try:
            with open(bib_path, encoding="utf-8", errors="replace") as f:
                bib = f.read()
        except OSError:
            bib = None

    report = check_journal_format(tex, profile, bib=bib)
    payload = dict(report.to_dict(), ran=True, summary=report.summary())
    try:
        with open(
            os.path.join(str(output_dir), "journal_format.json"), "w", encoding="utf-8"
        ) as f:
            json.dump(payload, f, indent=2, default=str)
    except OSError:
        pass
    return payload


def _resolve_skill_caps(task_type: str) -> dict[str, int]:
    """Return the per-layer skill cap for a given task type.

    Falls back to ``_DEFAULT_SKILL_CAPS`` when no task-type-specific
    override exists; this preserves byte-identical behavior for the
    prediction codepath.
    """
    return _SKILL_CAPS_BY_TASK_TYPE.get(task_type, _DEFAULT_SKILL_CAPS)


class _StageAbort(RuntimeError):
    """Internal: a deterministic stage guard terminated the run.

    Carries no payload -- ctx.current_state is already ABORTED and the
    reason is already in ctx.errors. It exists only so a caller can stop
    walking a cascade instead of continuing to run agents against a run
    that has been terminated.
    """


class _HostCheckAbort(_StageAbort):
    """Internal: one of the host's own checks could not run, and the run ended.

    The trial of 2026-11-18. A stage abort of its own kind, so that a caller
    which books a stage abort as "the data broke a contract" (_run_revising)
    can tell a defect of the pipeline from a finding about the data.
    """


#: The words every error is logged with that a host check between the data
#: stage and the analysis catches and does not turn into a stop. One fixed
#: marker, so that the audit of a run can search its log for it.
SWALLOWED_HOST_ERROR_MARKER = "SWALLOWED HOST ERROR"

#: The first words of a run's terminal reason when a host check could not run.
HOST_CHECK_DEFECT = "host_check_defect"


def _data_stage_file_errors() -> tuple[type[BaseException], ...]:
    """Errors that say a file of the data stage is missing or cannot be read.

    Such a file is the data stage's to write, and writing it again can repair
    it: the host's check after the data stage returns these as a violation,
    which grants the one targeted retry. Every other error there is the
    host's own.
    """
    import pandas as pd

    return (
        OSError,
        UnicodeDecodeError,
        csv.Error,
        pd.errors.EmptyDataError,
        pd.errors.ParserError,
    )


def design_files_fault(output_dir: str) -> str | None:
    """What is wrong with the data stage's design files as files, or None.

    The trial of 2026-11-18. The host's checks of a causal run read
    train_X.csv and test_X.csv. Before they run, the two files are read here
    once, and what the data stage alone can repair is returned as a violation
    (one targeted retry): a file that is missing, a file that cannot be read
    or parsed, and cells that are infinite (the data stage's own validation
    stops empty cells and lets ``inf`` through; the propensity probe then
    raises on it). After this has passed, an error in the checks is the
    host's own, a file error included: the host writes records of its own
    there, and a failed write of the host is not the data stage's fault.
    """
    import numpy as np
    import pandas as pd

    for name, required in (("train_X.csv", True), ("test_X.csv", False)):
        path = os.path.join(str(output_dir), name)
        if not os.path.exists(path):
            if required:
                return (
                    "The design file " + name + " could not be read by the host's "
                    "check: it is not in the output folder. train_X.csv and "
                    "test_X.csv must be written there as plain comma-separated "
                    "files with a header row; write them again."
                )
            continue
        try:
            frame = pd.read_csv(path)
        except _data_stage_file_errors() as exc:
            return (
                "The design file " + name + " could not be read by the host's "
                "check (" + type(exc).__name__ + ": " + str(exc).splitlines()[0][:200]
                + "). train_X.csv and test_X.csv must be plain comma-separated "
                "files with a header row; write them again."
            )
        numeric = frame.select_dtypes(include="number")
        if numeric.shape[1]:
            infinite = np.isinf(numeric.to_numpy(dtype=float)).sum(axis=0)
            columns = [str(c) for c, n in zip(numeric.columns, infinite) if n]
            if columns:
                return (
                    "The design file " + name + " holds " + f"{int(infinite.sum()):,}"
                    + " cell(s) that are infinite (inf or -inf), in: "
                    + ", ".join(columns[:12])
                    + (" ..." if len(columns) > 12 else "")
                    + ". Every cell of the design must be a finite number; find "
                    "the division or the transform that made them and write "
                    "train_X.csv and test_X.csv again."
                )
    return None


DEFAULT_FINDINGS_MEMORY_PATH = "findings_memory/memory.yaml"


def _findings_memory_path(config: dict[str, Any]) -> str:
    """Where the cross-run findings store lives.

    config.yaml points at a repo-relative path, which is right for a real
    run and wrong for a test suite: the file is gitignored, so every pytest
    run silently appended its tmp_path run ids to the same store and nobody
    could see it in git status. EDM_ARS_FINDINGS_MEMORY is the escape hatch
    the test harness sets; a real run never does. Audit issue 12(c).
    """
    configured = str(config.get("path") or DEFAULT_FINDINGS_MEMORY_PATH)
    override = os.environ.get("EDM_ARS_FINDINGS_MEMORY")
    # The override applies ONLY to the shipped default path. A caller that
    # configured its own store (a test asserting on it, an experiment) keeps
    # it: silently redirecting an explicitly configured path would be the
    # same class of bug this hook exists to fix.
    if override and configured == DEFAULT_FINDINGS_MEMORY_PATH:
        return override
    return configured


def apply_primary_estimate_critic_guard(
    result: Any, results_object: Any
) -> bool:
    """Record a missing primary estimate as a critical issue on the Critic.

    Phase 1f section 2.2 / H14. The Critic scored in favour of an analysis that
    produced no primary estimate, because a missing estimate is not one of the
    things it inspects; the run then exited through the WRITING skip with no
    run_status.json. This guard makes the missing estimate a critical issue on
    the report the deterministic verdict evaluator reads, so PASS is not
    available. Returns True when the guard fired.
    """
    if not isinstance(result, dict):
        return False
    try:
        from src.decisions import compute_decisions

        primary_present = bool(
            compute_decisions(results_object or {}).get("primary_estimate_present")
        )
    except Exception:  # noqa: BLE001 - keep whatever the Critic said
        return False
    if primary_present:
        return False
    criticals = result.setdefault("critical_issues", [])
    if not isinstance(criticals, list):
        criticals = []
        result["critical_issues"] = criticals
    criticals.append(
        {
            "severity": "critical",
            "issue": "primary_estimate_missing",
            "description": (
                "The analysis produced no estimate for the primary estimand, "
                "so no manuscript can be written. This is a deterministic "
                "guard finding, not a Critic finding."
            ),
        }
    )
    result["primary_estimate_missing_guard"] = True
    return True


def state_name(state: Any) -> str:
    """The plain state name ('COMPLETED'), not the Enum repr."""
    return str(getattr(state, "value", state))


def write_run_environment_record(
    output_dir: str, preflight: Optional[dict], *, run_registry: Optional[dict] = None
) -> Optional[str]:
    """Write the run's environment record before any stage consumes it (F7).

    Phase 1h round-1 ho_psy_interest: the software-version fact said "the run's
    environment record has no R runtime version" because finalize runs before
    run_status.json is written and the producer could only see the preflight
    record through that file. The R version WAS checked (4.2.2); the record was
    merely not on disk yet. Write it once, at start-up, and every producer can
    read the run's own environment record at any stage.

    Phase 1j batch 54a: ``run_registry`` (the run's ``ctx.run_registry``) is
    written under that key only when the run holds a registry of its own.
    """
    if not output_dir or not isinstance(preflight, dict):
        return None
    checked = preflight.get("checked") if isinstance(preflight.get("checked"), dict) else {}
    record = {
        "schema": "phase1h-run-environment/1",
        "checked": checked,
        "r_runtime": checked.get("r_runtime"),
        "image": checked.get("image"),
        "python": checked.get("python"),
        "latex": checked.get("latex"),
        "r": checked.get("r"),
    }
    if run_registry:
        record["run_registry"] = dict(run_registry)
    path = os.path.join(output_dir, "run_environment.json")
    try:
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(record, handle, indent=2)
    except OSError:
        return None
    return path


def run_provenance(config: dict, ctx: Any) -> dict:
    """The provenance block of run_status.json, for both of its writers.

    Phase 1j batch 54a: the terminal-status writer and the VERIFYING record
    called build_provenance with the same four arguments; both call this now,
    and the run's own registry record (``ctx.run_registry``) reaches the block
    from the context, only when the run holds one.
    """
    from src.provenance import build_provenance

    return build_provenance(
        config,
        locked_spec=getattr(ctx, "locked_research_spec", None),
        research_spec=getattr(ctx, "research_spec", None),
        locked_spec_path=getattr(ctx, "locked_research_spec_path", None),
        run_registry=getattr(ctx, "run_registry", None),
    )


def stage0_preflight_report(
    config: dict,
    ctx: Any,
    log: Optional[Any] = None,
    check_docker: Optional[bool] = None,
):
    """The stage-0 environment report, before any token is spent.

    Phase 1g section 7.2 / Phase 1h section 3 (J5): the locked spec must reach
    this check. The 1g call passed ctx.research_spec, which is None at
    INITIALIZED, so preflight skipped the spec-variable check and both dev-B
    apmth cells spent five LLM calls before the deterministic failure.
    research_spec or locked_research_spec is the run's spec.
    """
    from src.preflight import Problem, run_preflight
    from src.spss_files import sav_header, spss_kind

    emit = log if callable(log) else (lambda _message: None)
    spec_for_preflight = (
        getattr(ctx, "research_spec", None)
        or getattr(ctx, "locked_research_spec", None)
        or {}
    )
    # Phase 1j batch 54a (site 3): the run's own registry when one is active
    # (checked once when it was activated). It is asked for here, outside the
    # handler below: a refusal (another run's registry, or a context that
    # disagrees with it) must not become a preflight run without a registry.
    run_registry = registry_resolver.registry_for_run(ctx)
    registry_for_preflight = None
    raw_header = None
    data_file_problem: Optional[Problem] = None
    try:
        import csv as _csv

        import yaml as _yaml

        registry_path = os.path.join(
            str((config.get("paths") or {}).get("data_registry") or "data_registry"),
            "datasets",
            str(getattr(ctx, "dataset_name", "") or "") + ".yaml",
        )
        if run_registry is not None:
            registry_for_preflight = run_registry
        elif os.path.exists(registry_path):
            with open(registry_path, encoding="utf-8") as _fh:
                registry_for_preflight = _yaml.safe_load(_fh)
        raw_path = getattr(ctx, "raw_data_path", None)
        if raw_path and os.path.exists(raw_path):
            if spss_kind(raw_path):
                try:
                    raw_header = sav_header(raw_path)
                except Exception as exc:  # noqa: BLE001 - report unreadable SPSS file as a blocking problem
                    data_file_problem = Problem(
                        "data_file",
                        f"The data file {os.path.basename(raw_path)} could not be read as an SPSS file ({type(exc).__name__}).",
                        blocking=True,
                    )
            else:
                with open(raw_path, encoding="utf-8", errors="replace", newline="") as _fh:
                    raw_header = next(_csv.reader(_fh), None)
    except Exception as exc:  # noqa: BLE001 - the preflight records the check
        emit(f"Preflight inputs unavailable: {exc}")
    if check_docker is None:
        check_docker = bool((config.get("sandbox") or {}).get("enabled"))
    report = run_preflight(
        config,
        task_type=str(getattr(ctx, "task_type", "prediction")),
        check_docker=bool(check_docker),
        spec=spec_for_preflight,
        registry=registry_for_preflight,
        raw_header=raw_header,
    )
    if data_file_problem is not None:
        report.problems.append(data_file_problem)
    return report


def _reconcile_positivity_diagnostics(
    results: dict, guard_record: dict | None
) -> dict:
    """Phase 1i round-3 follow-up: estimand-aware positivity diagnostics.

    The generated Analyst code historically wrote its own pooled
    results["positivity_diagnostics"] (both arms; r3 ho_cau recorded a pooled
    extreme_tail_fraction of 40.2% and decision "abort" while the Q46 guard,
    measuring the ATT's treated population, PASSED). The Critic reads the
    Analysis-level diagnostic, so the stale pooled abort could survive the
    guard's fixed contract. This reconcile runs AFTER the Analyst result is
    adopted and BEFORE the Critic sees it:

    * NEVER reconciles on a guard abort (the run is terminating anyway and the
      Analyst record must stay exactly as written);
    * on a guard PASS: the Analyst's own record is preserved verbatim under
      results["positivity_diagnostics_analyst"] (deep copy, set once), and
      results["positivity_diagnostics"] becomes that record overlaid with the
      guard-derived estimand-aware fields. Consumer keys from the Analyst
      record (trim_thresholds, n_trimmed, n_after_trim, ps_min, ps_max) are
      preserved untouched because the overlap plot, participant flow, methods
      quality and tables read them;
    * idempotent: a second call overlays the same fields from the same saved
      analyst base and produces an identical dict.

    Pure function (no I/O, no logging): the caller resolves the guard record.
    Returns the same dict (mutated); never raises for a malformed record.
    """
    if not isinstance(results, dict):
        return results
    if not isinstance(guard_record, dict):
        return results
    if str(guard_record.get("decision") or "") != "pass":
        return results
    if guard_record.get("abort_reason"):
        return results
    analyst_record = results.get("positivity_diagnostics_analyst")
    if not isinstance(analyst_record, dict):
        current = results.get("positivity_diagnostics")
        analyst_record = dict(current) if isinstance(current, dict) else {}
        results["positivity_diagnostics_analyst"] = copy.deepcopy(analyst_record)
    reconciled = copy.deepcopy(analyst_record)
    reconciled.update(
        {
            "source": "q46_estimand_aware_guard",
            "estimand": guard_record.get("estimand"),
            "decision": "pass",
            "guard_decision": str(guard_record.get("decision") or ""),
            "analyst_decision": (
                analyst_record.get("decision")
                if isinstance(analyst_record, dict)
                else None
            ),
            "analyst_extreme_tail_fraction": (
                analyst_record.get("extreme_tail_fraction")
                if isinstance(analyst_record, dict)
                else None
            ),
            "extreme_tail_fraction": guard_record.get("tail_fraction_measured"),
            "tail_fraction_meaning": guard_record.get("tail_fraction_meaning"),
            "restricted_population": guard_record.get("restricted_population"),
            "n_treated_used": guard_record.get("n_treated_used"),
            "n_control_used": guard_record.get("n_control_used"),
            "n_discarded_outside_control_support": guard_record.get(
                "n_discarded_outside_control_support"
            ),
            "discard_rule": guard_record.get("discard_rule"),
        }
    )
    # The fix trial (2026-11-10): tail_fraction_meaning above is the guard's
    # sentence about the guard's own number, but tail_fraction_measured itself
    # was left as the generated code wrote it. Round 2's ho_cau therefore
    # recorded 0.397 (the generated code's pooled fraction) beside "fraction of
    # treated discarded by the ATT common-support rule", where the guard had
    # measured 0.031 (70 of 2,239), and the released paper printed "0.40" as
    # the fraction discarded. The value now comes from the guard with its
    # meaning; the generated code's own value stays, as written, in
    # positivity_diagnostics_analyst. A guard record without a number here
    # leaves the field as it was.
    guard_fraction = guard_record.get("tail_fraction_measured")
    if isinstance(guard_fraction, (int, float)) and not isinstance(guard_fraction, bool):
        reconciled["tail_fraction_measured"] = float(guard_fraction)
    # The fix trial, after run 6: n_treated_used and n_control_used above are
    # the guard's counts, and the guard measures on the training split. This
    # record also holds the generated code's own trimming counts (n_trimmed,
    # n_after_trim), which describe another sample, and no field said which
    # sample the two arm counts are from: dev rounds 95 and 96 printed them
    # as "the retained overlap population" beside a retained n they exceed.
    # The size of the split they were counted in now stands beside them. A
    # guard record without a whole number of rows leaves the field out.
    reconciled.pop("n_training_split", None)
    guard_rows = guard_record.get("n_rows")
    if isinstance(guard_rows, int) and not isinstance(guard_rows, bool) and guard_rows > 0:
        reconciled["n_training_split"] = guard_rows
    results["positivity_diagnostics"] = reconciled
    return results


def _read_json_object(path: str) -> dict:
    """A JSON object from path, or {} when it is absent or unreadable."""
    try:
        with open(path, encoding="utf-8") as fh:
            payload = json.load(fh)
    except (OSError, ValueError):
        return {}
    return payload if isinstance(payload, dict) else {}


def _adapter_protected_attributes(adapter: Any) -> Optional[list]:
    """A dataset adapter's protected attributes, or None when it cannot say.

    The frame record carries them for the policy-value helper (the fix trial,
    2026-11-11). Without an adapter, or with one that cannot answer, the
    record stays as it was and the helper reads the protected-attribute file
    alone.
    """
    try:
        names = adapter.get_protected_attributes()
    except Exception:  # noqa: BLE001 - the record stays without the list
        return None
    if not isinstance(names, (list, tuple)):
        return None
    return [name for name in names if isinstance(name, str) and name.strip()]


def _declared_primary_retry_instructions(
    status: Any, base_instructions: Optional[str] = None
) -> str:
    """The Analyst's instructions for the declared-primary retry.

    The instructions that produced the result come first, unchanged (the
    Critic's revision instructions, or the display retry's), so the retry does
    not lose that work. Then the host's note: the declared method, its keys,
    and the check's own sentence. The note asks for computation only and names
    the honest way out when the analysis cannot be estimated.
    """
    status = status if isinstance(status, dict) else {}
    method = str(status.get("method") or "").strip()
    keys = [
        str(key).strip()
        for key in (status.get("required_keys") or [])
        if str(key).strip()
    ]
    detail = str(status.get("detail") or "").strip()
    base = str(base_instructions).strip() if base_instructions else ""
    note = (
        "HOST CHECK ON YOUR LAST RESULT: the research spec declares the primary "
        "analysis"
        + (" " + method if method else "")
        + (
            " with the result keys " + ", ".join(keys)
            if keys
            else ""
        )
        + ", and the results.json your last script wrote does not satisfy it"
        + (" (" + detail + ")" if detail else "")
        + ". A run without its declared primary analysis cannot release a paper. "
        "Write the complete analysis script again. It must still do everything "
        "else that is asked of it"
        + (" above" if base else "")
        + ", and it must also compute the declared primary analysis with the "
        "helper the methodology names for it and record the result under "
        "exactly those keys. Every value must come from code the script runs: "
        "do not copy a number from an earlier result or from this message, and "
        "do not write a default, a placeholder or a guessed value. Do not "
        "leave out or hide an error the script meets: fix its cause, and "
        "record any error that remains. If the primary analysis genuinely "
        "cannot be estimated on this data, write no number and no word at "
        "those keys: leave them empty (null), set that method's own status "
        'field to "not_estimable" and give the reason in its notes.'
    )
    return (base + "\n\n" + note) if base else note


def collinearity_protected(spec: Any, columns: Optional[list[str]] = None) -> tuple[str, ...]:
    """Columns the collinearity guard must never drop (Phase 1j batch 39).

    The outcome, the grouping variable and the treatment. The spec's treatment
    is a mapping ({"variable": "X1MTHEFF", ...}); str() of it named no column,
    so the guard never protected the treatment column (none of the 41 recorded
    designs whose spec holds a treatment mapping, the batch's review).

    With the design's header (``columns``) the treatment is the ONE column it
    holds under a spelling the contract or the frame accepts (the contract's
    names first, as the data-stage check resolves it, then "_binary" and
    "_derived" as src.causal_frame._treatment_column reads them, then the same
    names in any case). Protecting every spelling would keep two copies of the
    treatment that the pair step must reduce to one (the batch's review).
    Without a header, every spelling is named.
    """
    if not isinstance(spec, dict):
        return ()

    def _name(value: Any) -> str:
        if isinstance(value, dict):
            return str(value.get("variable") or value.get("name") or "")
        return str(value) if value else ""

    names: list[str] = []
    for key in ("outcome_variable", "group_variable", "group"):
        name = _name(spec.get(key))
        if name:
            names.append(name)
    treatment = _name(spec.get("treatment"))
    if treatment:
        spellings = [treatment, treatment + "_binary", treatment + "_derived"]
        if isinstance(spec.get("treatment"), dict):
            spellings = list(dict.fromkeys(list(_expected_treatment_names(spec)) + spellings))
        if columns is None:
            names.extend(spellings)
        else:
            header = [str(column) for column in columns]
            lowered = {column.lower(): column for column in reversed(header)}
            found = next((name for name in spellings if name in header), None)
            if found is None:
                found = next(
                    (lowered[name.lower()] for name in spellings if name.lower() in lowered),
                    None,
                )
            if found:
                names.append(found)
    return tuple(dict.fromkeys(names))


class Orchestrator:
    def __init__(
        self,
        ctx: PipelineContext,
        config: dict,
        config_path: str = "config.yaml",
    ) -> None:
        self.ctx = ctx
        self.config = config
        self._config_path = config_path
        self._user_prompt: Optional[str] = None

        os.makedirs(ctx.output_dir, exist_ok=True)

        # V4 psychometrics: executor subprocesses import the copied
        # r_bridge.py flat; give them a deterministic path to the
        # certified R scripts (inherited via os.environ).
        r_helpers = Path("r_helpers").resolve()
        if r_helpers.is_dir():
            os.environ.setdefault("EDM_ARS_R_HELPERS", str(r_helpers))

        # Copy config snapshot for reproducibility
        if os.path.exists(config_path):
            shutil.copy(
                config_path,
                os.path.join(ctx.output_dir, "config_snapshot.yaml"),
            )

        # Phase 1j T3: the per-run spend/call guard.  It is rebuilt from the
        # run's own token_usage.jsonl, so a resumed run keeps the spend and
        # calls it already made; every agent and the review gate check it
        # before an LLM call.
        self.run_guard = RunGuard(ctx.output_dir, config)
        setattr(ctx, "run_guard", self.run_guard)

        # Create task template and dataset adapter
        self.task_template = create_task_template(ctx.task_type)
        self.dataset_adapter = create_dataset_adapter(ctx.dataset_name)

        # V2.0 skill registry: load all SKILL.md files under skills/.
        # Inert during the transition (agents whose system prompts have
        # no {{SKILLS}} placeholder fall through to the original prompt).
        self.skill_registry = SkillRegistry(skills_root=Path("skills"))

        # Load findings memory if enabled (non-fatal on failure)
        self.findings_memory: FindingsMemory | None = None
        self._pending_memory_warning: str | None = None
        fm_cfg = config.get("findings_memory", {})
        if fm_cfg.get("enabled", False):
            try:
                mem_path = _findings_memory_path(fm_cfg)
                self.findings_memory = FindingsMemory.load(mem_path)
            except Exception as exc:
                self.findings_memory = None
                # Log after executor/agents are set up — deferred to after __init__
                self._pending_memory_warning = f"FindingsMemory load failed (non-fatal): {exc}"

        # Create shared executor (Docker sandbox or subprocess fallback)
        self._executor = create_executor(config)
        executor_type = type(self._executor).__name__

        # Instantiate all agents (share ctx reference, executor, template, and adapter)
        # Type the dict as Any: mypy otherwise infers a narrow value type
        # that conflicts with BaseAgent's `skills: list[Skill] | None` parameter
        # added in Phase 2c (even though we never pass skills via kwargs here).
        agent_kwargs: dict[str, Any] = dict(
            executor=self._executor,
            task_template=self.task_template,
            dataset_adapter=self.dataset_adapter,
        )
        self.problem_formulator = ProblemFormulator(ctx, "problem_formulator", config, **agent_kwargs)
        self.data_engineer = DataEngineer(ctx, "data_engineer", config, **agent_kwargs)
        self.analyst = Analyst(ctx, "analyst", config, **agent_kwargs)
        self.critic = Critic(ctx, "critic", config, **agent_kwargs)
        self.writer = Writer(ctx, "writer", config, **agent_kwargs)

        # Resume from checkpoint if present
        self._load_checkpoint()
        self._log("Orchestrator", f"Code executor: {executor_type}")
        if self._pending_memory_warning:
            self._log("Orchestrator", self._pending_memory_warning)

    # ------------------------------------------------------------------
    # V2.0 skill injection helpers
    # ------------------------------------------------------------------

    def _stage_context_string(self) -> str:
        """Free-text context for keyword-based skill ranking.

        Prefers the research question (post-formulation) and falls back to
        the original user prompt. Returns empty string if neither is
        available, in which case the matcher falls back to priority-only
        ranking.
        """
        venue_hint = ""
        if self.config.get("writer", {}).get("venue_format") == "journal":
            venue_hint = " journal manuscript APA"
        if self.ctx.research_spec:
            q = self.ctx.research_spec.get("research_question") or ""
            if q:
                return q + venue_hint
        return (self._user_prompt or "") + venue_hint

    def _v7_filter_skills(self, agent_name: str, skills: list[Skill]) -> list[Skill]:
        """V7 M2.3 lean context skill scoping (delegated to ``src.stages.v7_hooks``)."""
        from src.stages.v7_hooks import filter_v7_skills

        return filter_v7_skills(
            config=getattr(self, "config", None),
            task_type=getattr(getattr(self, "ctx", None), "task_type", None),
            agent_name=agent_name,
            skills=skills,
        )

    def _match_skills_for_stage(self, agent_name: str) -> list[Skill]:
        """Return the composed skill list for one stage (testable helper)."""
        matched = self.skill_registry.match_and_compose(
            stage=agent_name,
            task_type=self.ctx.task_type,
            dataset=self.ctx.dataset_name,
            context=self._stage_context_string(),
            top_k_per_layer=_resolve_skill_caps(self.ctx.task_type),
        )
        return self._v7_filter_skills(agent_name, matched)

    def _inject_skills(self, agent: BaseAgent, agent_name: str) -> None:
        """Match + attach skills to an agent immediately before invoking it."""
        agent.skills = self._match_skills_for_stage(agent_name)

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def _stage0_preflight_report(self, check_docker: Optional[bool] = None):
        return stage0_preflight_report(self.config, self.ctx, self._log, check_docker)

    def run(self, user_prompt: Optional[str] = None) -> PipelineContext:
        self._user_prompt = user_prompt
        if self.ctx.current_state == PipelineState.INITIALIZED:
            # §2.3: check the environment before the first token. The R check
            # runs INSIDE the image that will execute the helper; a host R
            # says nothing about the container.
            try:
                report = stage0_preflight_report(
                    self.config,
                    self.ctx,
                    lambda message: self._log("Orchestrator", message),
                )
                self.ctx.preflight = report.to_dict()
                # F7: put the checked environment on disk NOW so every
                # producer (finalize, prose checks) sees the run's own record
                # instead of waiting for run_status.json at the end.
                write_run_environment_record(
                    getattr(self.ctx, "output_dir", ""),
                    self.ctx.preflight,
                    run_registry=getattr(self.ctx, "run_registry", None),
                )
                if not report.ok:
                    self.ctx.environment_missing = report.summary()
                    self._log(
                        "Orchestrator",
                        f"PREFLIGHT failed: {report.summary()}",
                    )
                    self._abort(f"preflight: {report.summary()}")
                    return self.ctx
                self._log("Orchestrator", "Preflight ok")
            except registry_resolver.RunRegistryError as exc:
                # Phase 1j batch 54a: a run registry refused at the preflight is
                # a stop with its reason, before the first token, as a failed
                # preflight is; it is not a check skipped after an error.
                self._log("Orchestrator", f"PREFLIGHT refused the run registry: {exc}")
                self._abort(f"run registry refused at the preflight: {exc}")
                return self.ctx
            except Exception as exc:  # noqa: BLE001 - a preflight bug is not a run
                self._log("Orchestrator", f"Preflight skipped after error: {exc}")
        try:
            self._run_state_machine()
        except RunGuardStop as stop:
            # Phase 1j T3: a clean stop, not a traceback.  Record the limit,
            # spend, calls, stage and time; keep every artifact already
            # written; report the run as not released.  Deliberately no
            # re-raise, so the CLI exits normally with a terminal state.
            self._handle_run_guard_stop(stop)
        except BaseException as exc:  # noqa: BLE001 - record the exit, then re-raise
            self.ctx.errors.append(
                f"pipeline raised: {type(exc).__name__}: {exc}"
            )
            if self.ctx.current_state not in (
                PipelineState.COMPLETED,
                PipelineState.INCOMPLETE,
                PipelineState.ABORTED,
            ):
                self.ctx.current_state = PipelineState.ABORTED
            if not getattr(self.ctx, "terminal_reason", None):
                self.ctx.terminal_reason = (
                    f"{type(exc).__name__}: {exc}"
                )
            try:
                self._ensure_terminal_run_status()
            finally:
                self._write_cost_summary()
            raise
        self._ensure_terminal_run_status()
        self._write_cost_summary()
        return self.ctx

    def _run_state_machine(self) -> None:
        """The stage loop. Split out so run() can record every exit path."""
        while True:
            state = self.ctx.current_state
            if state in (PipelineState.INITIALIZED, PipelineState.FORMULATING):
                self._run_formulating()
            elif state == PipelineState.ENGINEERING:
                self._run_engineering()
            elif state == PipelineState.ANALYZING:
                self._run_analyzing()
            elif state == PipelineState.CRITIQUING:
                self._run_critiquing()
            elif state == PipelineState.REVISING:
                self._run_revising()
            elif state == PipelineState.WRITING:
                self._run_writing()
            elif state == PipelineState.REVIEWING:
                self._run_reviewing()
            elif state == PipelineState.VERIFYING:
                self._run_verifying()
            elif state in (
                PipelineState.COMPLETED,
                PipelineState.INCOMPLETE,
                PipelineState.ABORTED,
            ):
                break
            else:
                self._log("Orchestrator", f"Unknown state: {state}. Aborting.")
                self.ctx.current_state = PipelineState.ABORTED
                break

    # ------------------------------------------------------------------
    # Phase 1f section 2.2: every terminal state writes run_status.json
    # ------------------------------------------------------------------

    def _terminal_reason(self) -> str:
        """Why this run ended, for a terminal state that wrote no release record."""
        explicit = str(getattr(self.ctx, "terminal_reason", "") or "")
        if explicit:
            return explicit
        state = state_name(self.ctx.current_state)
        errors = [str(item) for item in (self.ctx.errors or [])]
        tail = errors[-3:]
        suffix = (" Last recorded: " + "; ".join(tail)) if tail else ""
        if state.endswith("ABORTED"):
            return "aborted before VERIFYING wrote a release record." + suffix
        if state.endswith("INCOMPLETE"):
            return "incomplete before VERIFYING wrote a release record." + suffix
        return "ended without a VERIFYING release record." + suffix

    def _ensure_terminal_run_status(self) -> None:
        """Write run_status.json for a terminal state that has none.

        Phase 1f section 2.2: an exit must not be silent. Phase 1e's
        rev2_ITR_r1 ended "WRITING skipped: no primary estimate" with no
        run_status.json at all (H14), so the batch could not tell a blocked
        analysis from a crashed cell. The VERIFYING record always wins when it
        exists; this only fills the gap for every other terminal path.
        """
        path = os.path.join(self.ctx.output_dir, "run_status.json")
        if not path:
            return
        if os.path.exists(path):
            return
        reason = self._terminal_reason()
        status: dict[str, Any] = {
            "schema_version": "1f",
            "released": False,
            "reason": reason,
            "status_written_by": "terminal_writer",
            "terminal_state": state_name(self.ctx.current_state),
            "release": {
                "status": "blocked",
                "released": False,
                "reason": reason,
                "signals": [],
                "fail_closed_on": [],
            },
            "run_dir": self.ctx.output_dir,
            "timestamp": datetime.utcnow().isoformat(),
            "invariant_counts": {},
            "invariant_codes": [],
            "errors": [str(item) for item in (self.ctx.errors or [])],
            # The trial of 2026-11-18: errors a host check caught and went on.
            "swallowed_host_errors": list(
                getattr(self.ctx, "swallowed_host_errors", None) or []
            ),
            "analysis": {
                "primary_estimate_present": not bool(
                    getattr(self.ctx, "primary_analysis_failed", False)
                ),
                "primary_analysis_failed": bool(
                    getattr(self.ctx, "primary_analysis_failed", False)
                ),
                "stage_reached": (
                    "WRITING" if "WRITING" in self.ctx.completed_stages else "pre-WRITING"
                ),
            },
            # Section 8: the frozen code, image, spec and detector of the cell.
            "preflight": getattr(self.ctx, "preflight", None),
            "provenance": {},
        }
        try:
            status["provenance"] = run_provenance(self.config, self.ctx)
        except Exception as exc:  # noqa: BLE001 - provenance never blocks a status
            status["provenance"] = {"error": str(exc)}
        try:
            with open(path, "w", encoding="utf-8") as handle:
                json.dump(status, handle, indent=2, default=str)
            self._log(
                "Orchestrator",
                "Terminal state " + state_name(self.ctx.current_state) + " wrote run_status.json: " + reason,
            )
        except OSError as exc:
            self._log("Orchestrator", f"Could not write terminal run_status.json: {exc}")

    def _write_cost_summary(self) -> None:
        """Aggregate the run's measured token usage into run_cost.json (K1).

        Runs on BOTH terminal states — an aborted run still spent money,
        and a cost record that only exists for successes understates the
        real cost of operating the system.
        """
        try:
            from src.cost import write_summary

            payload = write_summary(self.ctx.output_dir, self.config)
            if not payload:
                return
            cost = payload.get("cost_usd")
            cost_str = "not priced" if cost is None else f"${cost:.4f}"
            self._log(
                "Orchestrator",
                f"Run cost: {cost_str} over {payload['n_calls']} LLM calls "
                f"({payload['prompt_tokens']:,} in / "
                f"{payload['completion_tokens']:,} out; "
                f"{payload['cached_prompt_tokens']:,} cached) "
                "-> run_cost.json",
            )
        except Exception as exc:  # noqa: BLE001 — accounting is never fatal
            self._log("Orchestrator", f"Cost summary skipped: {exc}")

    # ------------------------------------------------------------------
    # Stage runners
    # ------------------------------------------------------------------

    def _run_formulating(self) -> None:
        self.ctx.current_state = PipelineState.FORMULATING
        if "FORMULATING" in self.ctx.completed_stages:
            self.ctx.current_state = PipelineState.ENGINEERING
            return
        self._log("Orchestrator", "Starting FORMULATING stage")
        try:
            fm_cfg = self.config.get("findings_memory", {})
            n_branches = (
                fm_cfg.get("n_candidate_specs", 1)
                if fm_cfg.get("enabled", False) and self.findings_memory is not None
                else 1
            )
            fm_dataset = (
                getattr(self.ctx, "dataset_name", None)
                if dataset_texts.is_generated(getattr(self.ctx, "dataset_name", None))
                else None
            )
            memory_summary = (
                self.findings_memory.to_summary_str(dataset_name=fm_dataset)
                if self.findings_memory is not None
                else ""
            )
            studied_outcomes = (
                self.findings_memory.get_studied_outcomes(dataset_name=fm_dataset)
                if self.findings_memory is not None
                else []
            )

            self._inject_skills(self.problem_formulator, "ProblemFormulator")
            result = self.problem_formulator.run(
                user_prompt=self._user_prompt,
                findings_memory_summary=memory_summary,
                n_candidate_specs=n_branches,
                studied_outcomes=studied_outcomes,
                # Phase 3b.4 / B6: pass locked spec when CLI provided one.
                # PF currently ignores via **kwargs; sub-wave 2 introduces
                # the causal "refine" branch that consumes this kwarg.
                locked_research_spec=self.ctx.locked_research_spec,
            )
            self.ctx.research_spec = self._carry_locked_guidance(
                result.get("research_spec")
            )
            self.ctx.literature_context = result.get("literature_context")
            self.ctx.retrieved_literature = result.get("retrieved_literature")
            # V7 M3.1: Stage 1 Methodological Red-Teamer (unlocked runs only).
            from src.stages.v7_hooks import run_stage1_red_team_hook

            run_stage1_red_team_hook(
                ctx=self.ctx,
                config=self.config,
                problem_formulator=self.problem_formulator,
                carry_locked_guidance=self._carry_locked_guidance,
                user_prompt=self._user_prompt,
                findings_memory_summary=memory_summary,
                executor=self._executor,
                task_template=self.task_template,
                dataset_adapter=self.dataset_adapter,
                log_fn=lambda msg: self._log("Orchestrator", msg),
            )
            self._save_formulating_outputs()
            self.ctx.completed_stages.append("FORMULATING")
            self.ctx.current_state = PipelineState.ENGINEERING
            self._log("Orchestrator", "FORMULATING stage complete")
            self._save_checkpoint()
            self._check_cost()
        except Exception as e:
            self._abort(f"FORMULATING failed: {e}")

    def _check_design_matrix_width(self) -> str | None:
        """Refuse a design matrix wide enough that nothing can train.

        Names the columns responsible rather than reporting only the
        total, because the actionable fact is WHICH variable exploded --
        the failure presents as a timeout, which sends people looking at
        the model battery instead of the encoder.
        """
        return check_design_matrix_width(self.ctx.output_dir)



    def _record_constant_column_drop(self, dropped: dict) -> None:
        """Persist the Q19 drop into data_report, on disk as well as in memory.

        The DataEngineer writes data_report.json itself before returning, so
        mutating ctx.data_report afterwards is invisible in the artifact a
        reviewer reads. run_20261031_203534 logged the drop and then wrote a
        data_report.json whose constant_columns_dropped key was absent -- the
        repair was recorded in the log and nowhere else.
        """
        columns = list(dropped.get("columns") or [])
        if isinstance(self.ctx.data_report, dict):
            self.ctx.data_report["constant_columns_dropped"] = columns
        path = Path(self.ctx.output_dir) / "data_report.json"
        if not path.exists():
            return
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        if not isinstance(payload, dict):
            return
        payload["constant_columns_dropped"] = columns
        payload["constant_columns_dropped_detail"] = {
            "n_before": dropped.get("n_before"),
            "n_after": dropped.get("n_after"),
            "n_rows": dropped.get("n_rows"),
        }
        try:
            path.write_text(json.dumps(payload, indent=2) + chr(10), encoding="utf-8")
        except OSError:
            pass

    def _note_swallowed_error(self, where: str, exc: BaseException) -> None:
        """Say, in fixed words, that a host check caught an error and went on.

        The trial of 2026-11-18. For 148 passes on record the last handler of
        the check after the data stage logged a NameError as "treated as
        pass" and nobody read the line. A handler in this part that neither
        stops the run nor re-raises calls this instead: one marker in the log
        (SWALLOWED_HOST_ERROR_MARKER), and one entry in the run's own list,
        which the status file carries. The audit of a run searches for the
        marker. It changes nothing else: the run goes on as it did.
        """
        entry = {"where": str(where), "error": type(exc).__name__ + ": " + str(exc)}
        self._log(
            "Orchestrator",
            SWALLOWED_HOST_ERROR_MARKER + " (" + entry["where"] + "): " + entry["error"],
        )
        noted = getattr(self.ctx, "swallowed_host_errors", None)
        if not isinstance(noted, list):
            noted = []
            try:
                self.ctx.swallowed_host_errors = noted
            except Exception:  # noqa: BLE001 - a context that takes no new field
                return
        noted.append(entry)

    def _host_check_could_not_run(self, where: str, exc: BaseException) -> None:
        """End the run: a check of the host's own raised, and that is no pass.

        The trial of 2026-11-18. Regenerating the data code is not known to
        repair it, so no retry of the data stage is spent. The reason is the
        host's, in words of its own (HOST_CHECK_DEFECT) with the first line
        of the error, and the run is not written into the findings memory:
        such a stop says nothing about the question. The sentence does not
        claim to know whether the host's code or unforeseen data made the
        error. Raises _HostCheckAbort.
        """
        detail = (str(exc).strip().splitlines() or [""])[0][:300]
        reason = (
            HOST_CHECK_DEFECT
            + ": "
            + str(where)
            + " could not run ("
            + type(exc).__name__
            + ": "
            + detail
            + "). A check that cannot run is not a check that passed, so the "
            "run ends here. The fault is in the pipeline's own code or in "
            "data its checks were not written for; it says nothing about the "
            "question. No retry of the data stage was spent on it."
        )
        self.ctx.terminal_reason = reason
        self.ctx.errors.append(reason)
        self.ctx.current_state = PipelineState.ABORTED
        self._log("Orchestrator", f"ABORTED: {reason}")
        self._save_checkpoint()
        raise _HostCheckAbort(reason)

    def _remove_earlier_design_record(self) -> None:
        """Take away design_rank_check.json before a pass (the host's own file)."""
        path = Path(self.ctx.output_dir) / "design_rank_check.json"
        try:
            if path.is_file():
                path.unlink()
        except OSError as exc:
            self._host_check_could_not_run("the removal of an earlier design record", exc)

    def _record_design_check(self, record: dict) -> None:
        """Log what the design check found (the trial of 2026-11-18).

        The record itself is design_rank_check.json, which the check wrote.
        It is not put into the data report: what the agents are shown does
        not change with this check.
        """
        complete = record.get("complete_groups") or {}
        incomplete = record.get("incomplete_groups") or {}
        checked = int(record.get("n_columns_checked") or 0) + 1
        self._log(
            "Orchestrator",
            "Design check: "
            + str(record.get("n_columns"))
            + " columns; "
            + str(len(complete))
            + " complete dummy group(s) ("
            + (", ".join(sorted(complete)) or "none")
            + "), "
            + str(len(incomplete))
            + " with rows at no level ("
            + (", ".join(sorted(incomplete)) or "none")
            + "); rank "
            + str(record.get("rank_with_intercept"))
            + " of "
            + str(checked)
            + " with an intercept once one level of each complete group is set aside"
            + (" (full)" if record.get("full_rank_with_intercept") else " (DEFICIENT)")
            + ". No file was rewritten.",
        )

    def _record_design_encoding(self, report: Any) -> None:
        """Persist the K3 reference-coding record for the methods text.

        Not called since the trial of 2026-11-18: the step that produced its
        record ran in no recorded run and is replaced by a check
        (_record_design_check). Kept with reference_code_design.

        PHASE1I section 4.5: unpenalised estimators get reference-coded
        categoricals, the reference level is recorded, and the Methods text
        names it. The record therefore goes into data_report.json (which the
        Analyst, Critic and Writer read) and into pipeline.log, and the full
        detail stays in collinearity_report.json.
        """
        reference_levels = {
            str(variable): str(entry.get("reference_level"))
            for variable, entry in (getattr(report, "reference_levels", {}) or {}).items()
        }
        payload = {
            "frame": getattr(report, "frame", ""),
            "n_columns_in": getattr(report, "n_columns_in", 0),
            "n_columns_out": getattr(report, "n_columns_out", 0),
            "rank": getattr(report, "rank", 0),
            "rank_deficient": bool(getattr(report, "rank_deficient", False)),
            "condition_number": getattr(report, "condition_number", 0.0),
            "reference_levels": reference_levels,
            "dropped_columns": [
                str(entry.get("column")) for entry in (getattr(report, "dropped", []) or [])
            ],
        }
        dropped = payload["dropped_columns"]
        self._log(
            "Orchestrator",
            "K3 design encoding: "
            + str(payload["n_columns_in"])
            + " -> "
            + str(payload["n_columns_out"])
            + " columns, rank "
            + str(payload["rank"])
            + " of "
            + str(payload["n_columns_out"])
            + (" (full)" if not payload["rank_deficient"] else " (DEFICIENT)")
            + "; reference levels: "
            + (", ".join(f"{key}={value}" for key, value in sorted(reference_levels.items())) or "none")
            + ". State the reference level in Methods.",
        )
        if dropped:
            self._log(
                "Orchestrator",
                "K3 reference coding dropped " + ", ".join(dropped[:12]),
            )
        if isinstance(self.ctx.data_report, dict):
            self.ctx.data_report["design_encoding"] = payload
        path = Path(self.ctx.output_dir) / "data_report.json"
        if not path.exists():
            return
        try:
            contents = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        if not isinstance(contents, dict):
            return
        contents["design_encoding"] = payload
        try:
            path.write_text(
                json.dumps(contents, indent=2) + chr(10), encoding="utf-8"
            )
        except OSError:
            pass

    def _record_positivity_guard(self, record: dict) -> None:
        """Carry the Q46 positivity record into the run's own records.

        PHASE1I_INSTRUCTIONS section 1 (Q46): the guard records how many
        treated students the common-support restriction discarded, and how
        many students the declared overlap population excluded by arm. Those
        numbers are evidence a reviewer (and the Methods section) must see, so
        they go into data_report.json -- the artifact the Analyst, Critic and
        Writer read -- not only into pipeline.log.
        """
        summary_parts = [
            "estimand " + str(record.get("estimand")),
            "treated " + str(record.get("n_treated")),
            "control " + str(record.get("n_control")),
        ]
        if record.get("overlap_population"):
            population = record["overlap_population"]
            excluded = record.get("excluded_by_arm") or {}
            summary_parts.append(
                "declared overlap population ["
                + str(population.get("propensity_min"))
                + ", "
                + str(population.get("propensity_max"))
                + "] excluded "
                + str(excluded.get("treated", 0))
                + " treated and "
                + str(excluded.get("control", 0))
                + " control students ("
                + str(record.get("excluded_total", 0))
                + " total)"
            )
        if record.get("common_support_restriction"):
            # Phase 1i round 3: for an ATT the guard discards the treated-only
            # off-support rows (propensity > .95 OR above the largest control
            # propensity) and records the restricted population; the discarded
            # fraction is informational, not an abort threshold.
            summary_parts.append(
                "ATT common-support discard: "
                + str(record.get("n_discarded_outside_control_support", 0))
                + " off-support treated discarded ("
                + str(record.get("n_discarded_above_0_95", 0))
                + " above "
                + str(record.get("tail_high", 0.95))
                + ", "
                + str(record.get("n_discarded_above_max_control", 0))
                + " above the largest control propensity "
                + str(record.get("max_control_propensity"))
                + "); "
                + str(record.get("n_treated_used", 0))
                + " of "
                + str(record.get("n_treated_pre_discard", record.get("n_treated", 0)))
                + " treated remain; restricted analytic n "
                + str(record.get("n_rows_restricted", record.get("n_rows")))
                + "; 500/arm floor met"
            )
        else:
            summary_parts.append(
                "measured tail fraction "
                + f"{float(record.get('tail_fraction_measured') or 0.0):.1%}"
            )
        self._log(
            "Orchestrator",
            "Q46 positivity guard: " + "; ".join(summary_parts),
        )
        if isinstance(self.ctx.data_report, dict):
            self.ctx.data_report["positivity_guard"] = record
        path = Path(self.ctx.output_dir) / "data_report.json"
        if not path.exists():
            return
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        if not isinstance(payload, dict):
            return
        payload["positivity_guard"] = record
        try:
            path.write_text(json.dumps(payload, indent=2) + chr(10), encoding="utf-8")
        except OSError:
            pass

    def _run_post_de_preflight(self) -> str | None:
        """Run the causal-mode post-DE contract checks.

        Returns the violation message (str) or None when compliant.
        No-op (returns None) for non-causal task types and when the
        research spec is absent.

        The trial of 2026-11-18, the causal part. Its last handler logged
        every unexpected error and returned None, by the rule that this
        function is never the thing that breaks a healthy run. One line of
        the part read a name that did not exist, and for 148 passes on record
        the NameError was that "pass": the step it stood before ran in no
        recorded run. Now, in the causal part: a design file that is missing
        or cannot be read, and infinite cells in one, are returned as a
        violation before the checks run (design_files_fault: the data stage
        wrote the file and can write it again, one targeted retry); and every
        error in the checks themselves ends the run
        (_host_check_could_not_run), on the first pass and on the revision
        path. A check that cannot run is not a check that passed.

        The parts before the causal one are as they were: the helpers that
        read the design's width and its constant test columns still return
        "no violation" when they cannot read a file (their own comments say
        so), for every task type. The data stage's validation has read the
        same files before this function is reached.
        """
        spec = self.ctx.research_spec or {}
        if spec.get("task_type") in ("causal_soo", "causal_itr"):
            # A record of the design check from an earlier pass describes a
            # file that has been written again since. It goes first, so that
            # a pass which ends anywhere before the check leaves none.
            self._remove_earlier_design_record()

        # V4 Phase A (F-A1-ELS-EMPTY-TEST-SPLIT): task-type-agnostic split
        # sanity. On the first ELS run, HSLS-specific school-fingerprint
        # reconstruction degenerated to ONE pseudo-school, the school-aware
        # splitter put every row in train, and DE self-reported
        # validation_passed=True with n_test=0 — every model then failed
        # downstream. Check the FILE, not just the self-report. causal_did
        # runs estimate on the full panel (no split) — exempt.
        if spec.get("task_type") not in ("causal_did", "psychometrics"):
            dr = self.ctx.data_report or {}
            analytic_n = int(dr.get("analytic_n") or 0)
            n_test = int(dr.get("n_test") or 0)
            floor = max(1, int(0.15 * analytic_n))
            # Check the FILE too when it exists (a self-report can lie);
            # absent file -> report-only check (stubbed test runs).
            test_path = Path(self.ctx.output_dir) / "test_X.csv"
            test_rows = floor
            if test_path.exists():
                try:
                    import pandas as _pd

                    test_rows = len(_pd.read_csv(test_path))
                except Exception:
                    test_rows = 0
            if analytic_n > 0 and (n_test < floor or test_rows < floor):
                return (
                    f"Test split is degenerate: n_test={n_test}, actual "
                    f"test_X.csv rows={test_rows}, analytic_n={analytic_n} "
                    "(SPEC requires a stratified 20% test set). If "
                    "school-aware splitting produced fewer than 10 school "
                    "groups, or school IDs are unavailable/suppressed on "
                    "this dataset, use a PLAIN stratified 80/20 "
                    "train_test_split(random_state=42) and do NOT attempt "
                    "school-cluster reconstruction."
                )

        # A2: hard ceiling on the encoded design matrix.
        #
        # A continuous maths theta score (X1TXMTSCOR, 20,741 distinct
        # values) was one-hot encoded into 16,705 dummy columns; the
        # design matrix reached 18,806 x 16,945 and 1.8 GB, and no model
        # could train inside any timeout. Three consecutive runs failed
        # and were each misdiagnosed as "slowness".
        #
        # The generated guard existed but mutated the list it was
        # iterating (`onehot_cols.remove(col)` inside `for col in
        # onehot_cols`), which skips the next element and lets roughly
        # half the offenders through. Prose guidance alone clearly does
        # not hold, so the ceiling is enforced here where a violation
        # triggers a targeted retry.
        violation = check_design_matrix_width(self.ctx.output_dir)
        if violation:
            return violation

        # A column with no variance in TEST cannot move a test
        # prediction, yet it reaches the model and then a SHAP ranking
        # the paper writes about. `encode_categoricals` prevents this,
        # and the A/B measured that the DataEngineer does not call it --
        # so the guard lives here, in code, next to the width ceiling,
        # which exists for the same reason.
        dropped = drop_constant_test_columns(self.ctx.output_dir)
        if dropped:
            # Recorded, not silent: an invisible repair is the same
            # failure as an invisible defect.
            self._log(
                "Orchestrator",
                "Q19: dropped " + str(len(dropped["columns"])) + " constant "
                + "test column(s) (" + str(dropped["n_before"]) + " -> "
                + str(dropped["n_after"]) + "): "
                + ", ".join(dropped["columns"][:10]),
            )
            self._record_constant_column_drop(dropped)
        violation = check_constant_test_columns(self.ctx.output_dir)
        if violation:
            return violation

        # Phase 1h section 3 (J6): the binary-treatment contract is the same
        # for causal_itr; the 1g gate returned early for every non-causal_soo
        # task, so an ITR cell could ship a non-binary treatment unguarded.
        if spec.get("task_type") not in ("causal_soo", "causal_itr"):
            return None
        train_X_path = Path(self.ctx.output_dir) / "train_X.csv"
        # The trial of 2026-11-18: first what the data stage alone can repair.
        # The two design files are read once; a missing or unreadable file and
        # infinite cells are a violation (one targeted retry). After this an
        # error in the block below is the host's own, a file error included.
        files_fault = None
        try:
            files_fault = design_files_fault(self.ctx.output_dir)
        except Exception as exc:  # noqa: BLE001 - the reading itself failed: stop
            self._host_check_could_not_run("the reading of the design files", exc)
        if files_fault:
            return files_fault
        try:
            # 3b.23.7 sw1c: deterministic repair for the dummied-treatment
            # shape BEFORE asserting — the pair encodes identical
            # information, so collapsing it is safe and saves a retry.
            repair_note = repair_dummied_treatment(self.ctx.output_dir, spec)
            if repair_note:
                self._log("Orchestrator", repair_note)
                if isinstance(self.ctx.data_report, dict):
                    self.ctx.data_report.setdefault("warnings", []).append(
                        repair_note
                    )
            assert_causal_soo_data_contract(train_X_path, spec)
            registry: dict = {}
            try:
                registry = self.data_engineer.load_registry() or {}
            except registry_resolver.RunRegistryError:
                # Phase 1j batch 54a, rule 4 after its diff review: a refused
                # run registry is never swallowed; the handler below ends the
                # run as a check that could not run.
                raise
            except Exception as exc:  # noqa: BLE001 - listed as a defect of its own
                # Without the registry the matrix contract has no list of
                # continuous variables to check. As before the checks go on;
                # since the trial of 2026-11-18 the log says so.
                self._note_swallowed_error(
                    "the registry for the check after the data stage", exc
                )
                registry = {}
            positivity = assert_causal_soo_matrix_contract(
                self.ctx.output_dir, spec, registry
            )
            if isinstance(positivity, dict):
                self._record_positivity_guard(positivity)
            # The trial of 2026-11-18: the design the estimators receive is
            # CHECKED here, on every DataEngineer output (the first, a retry,
            # a revision cycle's), and nothing is rewritten. Phase 1i (K3) had
            # a step at this place that was to reference-code train_X.csv and
            # test_X.csv; the line before its call read ``train_X.columns``,
            # a name this function never had, and the step ran in no recorded
            # run. See src.collinearity.check_design_rank for what the check
            # asks and why the old step is not switched on.
            from src.collinearity import check_design_rank

            import pandas as _pd

            # The header as the contract above reads it: 33 of the 38
            # recorded designs hold a column name with a comma in it.
            header = [str(name) for name in _pd.read_csv(train_X_path, nrows=0).columns]
            protected = tuple(
                name
                for name in (
                    _resolve_treatment_column(header, spec),
                    str(spec.get("group_variable") or "") or None,
                )
                if name
            )
            design = check_design_rank(
                self.ctx.output_dir, spec=spec, protected=protected
            )
            if design is not None:
                self._record_design_check(design)
                if not design["full_rank_with_intercept"]:
                    dependent = list(design["dependent_columns"])
                    return (
                        "Design matrix is rank-deficient: with an intercept, "
                        "and with one level of each complete dummy group set "
                        "aside, "
                        + (", ".join(dependent[:12]) or "(no column could be named)")
                        + (" ..." if len(dependent) > 12 else "")
                        + " add(s) no column to the design (rank "
                        + str(design["rank_with_intercept"])
                        + " of "
                        + str(int(design["n_columns_checked"]) + 1)
                        + "). Every unpenalised estimator (regression "
                        "adjustment, the forest's BLP regression, the "
                        "refuters) needs a full-column-rank design. A dummy "
                        "group written with all its levels is NOT the fault: "
                        "keep every level, as the encoding rules say (the "
                        "host sets one level of each complete group aside "
                        "when it checks). The named columns repeat what "
                        "other columns already hold: drop each of them, or "
                        "combine it with the column it repeats, and write "
                        "train_X.csv and test_X.csv again."
                    )
        except CausalDataContractError as cdce:
            return str(cdce)
        except _StageAbort:
            raise
        except Exception as exc:  # noqa: BLE001 - the host's own error: stop
            self._host_check_could_not_run("the check after the data stage", exc)
        return None

    def _validate_de_outputs(self, result: dict[str, Any]) -> dict[str, Any]:
        """The three deterministic post-DataEngineer guards, in one place.

        They used to live inline in _run_engineering, which meant that the
        revision cascade -- which reaches the DataEngineer through
        _run_agent -- skipped all three. A Critic-targeted DataEngineer
        re-run could therefore ship a failed validation, an analytic_n
        below the floor, or a matrix that violates the causal data
        contract, and nothing downstream would check, because re-entering
        ENGINEERING after a revision is short-circuited at the top of
        _run_engineering as well.

        Each guard grants ONE targeted retry with the failure text
        injected, then aborts. Returns the (possibly retried) data_report,
        leaving ctx.data_report updated. Raises _StageAbort when the run
        has been terminated, so a caller can stop without repeating the
        abort.
        """
        # Phase 1j batch 30: the Data Engineer's validation could not compare
        # its files with the host's count of the students who have a
        # treatment value, because the host has no such count (no
        # treatment_facts in data_manifest.json of a causal run, or a column
        # the host could not resolve). Writing the data code again cannot
        # give the host its count: the run ends as a defect of the host, with
        # no retry (batch 31's stop).
        if result.get("host_check_defect"):
            self._host_check_could_not_run(
                "the count of the students who have a treatment value",
                RuntimeError(str(result.get("host_check_defect"))),
            )
        # A) validation_passed
        if not result.get("validation_passed", False):
            # V4 Arc H (3b.23.7 sw1b): validation_passed=False is a
            # deterministic post-DE signal exactly like a contract
            # violation -- grant the same single targeted retry with the
            # failed-validation warnings injected, instead of aborting on
            # the first roll of the codegen dice (F-3b17 NaN-cells shape
            # aborted a full run here).
            preserve_failed_script(self.ctx.output_dir, "validation")
            warnings_txt = "; ".join(str(w) for w in result.get("warnings", []))
            self._log(
                "Orchestrator",
                f"DE validation_passed=False -> targeted DataEngineer "
                f"retry: {warnings_txt[:300]}",
            )
            self._inject_skills(self.data_engineer, "DataEngineer")
            if result.get("execution_failed"):
                _failure_lead = (
                    "EXECUTION FAILURE on your previous output "
                    "(deterministic post-DE check -- not a Critic opinion). "
                    "Your code did NOT execute successfully, so no output "
                    "files were produced. Regenerate the data engineering "
                    "code fixing the failure below while keeping everything "
                    "else unchanged:\n\n"
                )
            else:
                _failure_lead = (
                    "VALIDATION FAILURE on your previous output "
                    "(deterministic post-DE check -- not a Critic "
                    "opinion). Your code executed but the produced "
                    "artifacts failed validation. Regenerate the data "
                    "engineering code fixing exactly these problems "
                    "while keeping everything else unchanged:\n\n"
                )
            result = self.data_engineer.run(
                revision_instructions=(
                    _failure_lead
                    + f"{warnings_txt}\n\n"
                    "In particular: NO NaN cells may remain in "
                    "train_X/test_X after imputation -- verify with "
                    "df.isna().sum().sum() == 0 before writing the "
                    "CSVs, and impute EVERY remaining column "
                    "(including one-hot dummies and passthrough "
                    "columns), not only the originally-listed ones. "
                    "The one exception is the treatment of a causal "
                    "run: it is never imputed. A row with no treatment "
                    "value is dropped before the treatment is coded, "
                    "so that no empty treatment cell is left to fill."
                )
            )
            self.ctx.data_report = result
            if not result.get("validation_passed", False):
                preserve_failed_script(self.ctx.output_dir, "validation_retry")
                self._abort(
                    f"ENGINEERING aborted (validation retry exhausted): "
                    f"validation_passed=False. Warnings: "
                    f"{result.get('warnings', [])}"
                )
                raise _StageAbort("validation")
            self._log(
                "Orchestrator",
                "DE validation retry produced a passing data_report",
            )
        # B) analytic-n floor
        if result.get("analytic_n", 0) < 1000:
            self._abort(
                f"ENGINEERING aborted: analytic_n={result.get('analytic_n')} < 1000"
            )
            raise _StageAbort("analytic-n")
        # C) post-DE pre-flight contract (header + matrix-level D1)
        #
        # V3.0 Phase 3b.12 / 12.2 + V4 Arc H (3b.23.7) -- header check
        # (3b.12) plus matrix-level D1 assertions (3b.23.7: treatment
        # binary, no label passthrough, continuous-vars-stay-continuous,
        # propensity-overlap sanity). V4 Phase A adds a task-type-agnostic
        # test-split sanity check (empty/degenerate test set -> violation;
        # causal_did exempt).
        violation = self._run_post_de_preflight()
        if violation is not None:
            self._log(
                "Orchestrator",
                f"Post-DE pre-flight violation -> targeted DataEngineer "
                f"retry: {violation}",
            )
            self._inject_skills(self.data_engineer, "DataEngineer")
            result = self.data_engineer.run(
                revision_instructions=(
                    "POST-DE PRE-FLIGHT CONTRACT VIOLATION on your "
                    "previous output (deterministic orchestrator check "
                    "-- not a Critic opinion). Regenerate the data "
                    "engineering code fixing exactly this violation "
                    "while keeping everything else unchanged:\n\n"
                    f"{violation}"
                )
            )
            self.ctx.data_report = result
            if not result.get("validation_passed", False):
                self._abort(
                    f"ENGINEERING aborted after pre-flight retry: "
                    f"validation_passed=False. Warnings: "
                    f"{result.get('warnings', [])}"
                )
                raise _StageAbort("preflight-validation")
            second_violation = self._run_post_de_preflight()
            if second_violation is not None:
                self._abort(
                    f"ENGINEERING aborted (causal data contract, "
                    f"post-retry): {second_violation}"
                )
                raise _StageAbort("preflight-contract")
            self._log(
                "Orchestrator",
                "Post-DE pre-flight retry produced a compliant matrix",
            )
        # C2) Phase 1j batch 56b-3: host cluster gate for generated runs.
        if dataset_texts.is_generated(getattr(self.ctx, "dataset_name", None)):
            Orchestrator._enforce_generated_cluster_gate(self)
        # D) Phase 1h round-1 F4: the canonical joined causal frame.
        #
        # The causal data contract keeps the outcome in train_y.csv, so the
        # Analyst's generated code that concatenates train_X + test_X and then
        # indexes the outcome crashes (round-1 ITR cell: M1/M6/M7 all raised
        # "['X4EVRATNDCLG'] not in index"). The host therefore writes ONE
        # row-aligned analysis_frame.csv (X + outcome + split + school ids) and
        # names it in the Analyst prompt; the frame builder asserts every row
        # count, so a misaligned analysis is impossible.
        task_type = str((self.ctx.research_spec or {}).get("task_type") or "")
        if task_type in CAUSAL_TASK_TYPES and task_type != "causal_did":
            # Build the frame only when the four contract artifacts this
            # stage's fail-closed gate requires are on disk. Their presence is
            # enforced by the causal data contract in the real path (which
            # aborts naming the missing artifact); a unit-test double that
            # stops after train_X.csv must not be reported as a frame
            # misalignment, so a missing artifact logs an advisory here.
            frame_inputs = [
                os.path.join(self.ctx.output_dir, name)
                for name in ("train_X.csv", "test_X.csv", "train_y.csv", "test_y.csv")
            ]
            missing_frame_inputs = [path for path in frame_inputs if not os.path.isfile(path)]
            if missing_frame_inputs:
                self._log(
                    "Orchestrator",
                    "Causal analysis frame not written: missing "
                    + ", ".join(os.path.basename(path) for path in missing_frame_inputs)
                    + " (the causal data contract is the fail-closed gate for "
                    "their presence)",
                )
            else:
                try:
                    frame_record = build_causal_analysis_frame(
                        self.ctx.output_dir,
                        self.ctx.research_spec,
                        protected_attributes=_adapter_protected_attributes(
                            getattr(self, "dataset_adapter", None)
                        ),
                    )
                except ValueError as exc:
                    self._abort(f"ENGINEERING aborted (causal analysis frame): {exc}")
                    raise _StageAbort("causal-analysis-frame")
                self.ctx.causal_analysis_frame = frame_record
                self._log(
                    "Orchestrator",
                    "Causal analysis frame: "
                    f"{frame_record['n']} rows ({frame_record['n_train']} train, "
                    f"{frame_record['n_test']} test), outcome "
                    f"{frame_record['outcome_col']}, treatment "
                    f"{frame_record['treatment_col']}",
                )
        return result

    def _enforce_generated_cluster_gate(self) -> None:
        """Phase 1j batch 56b-3: host cluster gate after ENGINEERING for generated runs.

        Hand-written runs bypass this gate completely. For a generated run
        (``gen_...``), verifies that cluster files on disk match the declared
        ``survey_design.cluster`` block before any downstream causal frame or
        analysis consumes them.
        """
        if not dataset_texts.is_generated(getattr(self.ctx, "dataset_name", None)):
            return
        try:
            texts = dataset_texts.texts_for_run(self.ctx)
        except registry_resolver.RunRegistryError as exc:
            self._host_check_could_not_run("the post-engineering cluster check", exc)
            return

        out = str(self.ctx.output_dir)
        cluster_files = ("train_school_ids.csv", "test_school_ids.csv", "school_ids.csv")

        if texts.clusters == "none":
            found = [
                name for name in cluster_files if os.path.isfile(os.path.join(out, name))
            ]
            if found:
                self._abort(
                    "ENGINEERING aborted (cluster gate): dataset declares no cluster "
                    "column, so no cluster ID file may be written; found: "
                    + ", ".join(found)
                )
                raise _StageAbort("cluster-gate")
            return

        if texts.clusters != "declared":
            return

        import pandas as _pd

        def _abort_gate(reason: str) -> None:
            self._abort(f"ENGINEERING aborted (cluster gate): {reason}")
            raise _StageAbort("cluster-gate")

        def _read_csv_checked(path: str, label: str):
            try:
                return _pd.read_csv(path, low_memory=False)
            except (OSError, ValueError, _pd.errors.EmptyDataError) as exc:
                self._abort(f"ENGINEERING aborted (cluster gate): could not read {label}: {exc}")
                raise _StageAbort("cluster-gate") from exc

        def _check_id_series(df: Any, label: str) -> None:
            if df.shape[1] < 1:
                _abort_gate(f"{label} has no columns")
            if len(df) == 0:
                _abort_gate(f"{label} has 0 rows")
            series = df.iloc[:, 0]
            if bool(series.isna().any()) or bool(
                series.astype(str).str.strip().eq("").any()
            ):
                _abort_gate(f"{label} contains missing or blank cluster IDs")
            numeric = _pd.to_numeric(series, errors="coerce")
            if bool(numeric.eq(-1).any()) or bool(
                series.astype(str).str.strip().eq("-1").any()
            ):
                _abort_gate(f"{label} contains -1 sentinel cluster IDs")

        task_type = str((self.ctx.research_spec or {}).get("task_type") or "")
        cid = texts.cluster_id
        has_split_files = os.path.isfile(os.path.join(out, "train_X.csv")) or os.path.isfile(
            os.path.join(out, "test_X.csv")
        )
        if task_type in ("prediction", "causal_soo", "causal_itr") or has_split_files:
            for split in ("train", "test"):
                x_name = f"{split}_X.csv"
                id_name = f"{split}_school_ids.csv"
                x_path = os.path.join(out, x_name)
                id_path = os.path.join(out, id_name)
                if not os.path.isfile(x_path):
                    _abort_gate(f"missing {x_name} required to align {id_name}")
                if not os.path.isfile(id_path):
                    _abort_gate(
                        f"dataset declares cluster column {cid!r}, "
                        f"but {id_name} is missing"
                    )
                x_df = _read_csv_checked(x_path, x_name)
                id_df = _read_csv_checked(id_path, id_name)
                _check_id_series(id_df, id_name)
                if len(id_df) != len(x_df):
                    _abort_gate(
                        f"{id_name} has {len(id_df)} rows but {x_name} has "
                        f"{len(x_df)} rows"
                    )
                if cid and cid in x_df.columns:
                    _abort_gate(
                        f"declared cluster column {cid!r} was leaked into {x_name}; "
                        "drop it from feature matrices after writing cluster IDs"
                    )
            full_ids_path = os.path.join(out, "school_ids.csv")
            if os.path.isfile(full_ids_path):
                full_ids_df = _read_csv_checked(full_ids_path, "school_ids.csv")
                _check_id_series(full_ids_df, "school_ids.csv")
        else:
            for name in cluster_files:
                path = os.path.join(out, name)
                if os.path.isfile(path):
                    _check_id_series(_read_csv_checked(path, name), name)

    def _run_engineering(self) -> None:
        if "ENGINEERING" in self.ctx.completed_stages:
            self.ctx.current_state = PipelineState.ANALYZING
            return
        self._log("Orchestrator", "Starting ENGINEERING stage")
        from src.derived_recipes import SpecVariableSubstitutedError

        try:
            self._inject_skills(self.data_engineer, "DataEngineer")
            result = self.data_engineer.run()
            self.ctx.data_report = result
            try:
                result = self._validate_de_outputs(result)
            except _StageAbort:
                return
            self.ctx.completed_stages.append("ENGINEERING")
            self.ctx.current_state = PipelineState.ANALYZING
            self._log("Orchestrator", "ENGINEERING stage complete")
            self._save_checkpoint()
            self._check_cost()
        except SpecVariableSubstitutedError as e:
            # Phase 1g 7.2: a paper built on a substituted variable answers a
            # question nobody asked. This is the run's first gate, named.
            self.ctx.errors.append("spec_variable_substituted: " + str(e))
            self._abort("spec_variable_substituted: " + str(e))
        except Exception as e:
            self._abort(f"ENGINEERING failed: {e}")

    def _apply_collinearity_guard(self, where: str) -> None:
        """The collinearity guard on the design files as they are now.

        Run before the first analysis, and again before every Analyst run of
        a revision cycle (Phase 1j batch 43): in round 109 a revision cycle
        wrote train_X.csv again with the four columns the guard had dropped,
        and nothing guarded it (22 of 26 with an intercept). It repairs
        train_X.csv, test_X.csv and its record, not analysis_frame.csv,
        which the data stage's step writes before it in both passes. Never
        blocks; its record is collinearity_report.json, which keeps each
        earlier run in "earlier".
        """
        try:
            from src.collinearity import check_and_repair, design_header, design_unchanged

            if design_unchanged(self.ctx.output_dir):
                # Batch 43's second look: a cycle that reruns only the
                # Analyst reaches the guard with the files it already
                # guarded; its record (and what it dropped) stands.
                self._log(
                    "Orchestrator",
                    "Collinearity guard: the design files are as its last run left them ("
                    + where
                    + "); its record stands",
                )
                return
            spec = self.ctx.research_spec or {}
            protected = collinearity_protected(spec, design_header(self.ctx.output_dir))
            report = check_and_repair(
                self.ctx.output_dir, protected=protected, where=where
            )
            if report is not None and report.dropped:
                self._log(
                    "Orchestrator",
                    "Collinearity guard dropped "
                    + ", ".join(d["column"] for d in report.dropped)
                    + " ("
                    + where
                    + "; recorded in collinearity_report.json; state it in "
                    "the Methods section)",
                )
        except Exception as exc:  # noqa: BLE001 - never block on this
            self._log("Orchestrator", f"Collinearity guard skipped: {exc}")
            # The trial of 2026-11-18: said in the fixed words as well
            # (5 recorded Phase 1j runs hold "list index out of range"
            # here, 31 logs over all recorded phases; the guard's own
            # defects are listed, not repaired, in that trial).
            self._note_swallowed_error("the collinearity guard " + where, exc)

    def _run_analyzing(self) -> None:
        if "ANALYZING" in self.ctx.completed_stages:
            self.ctx.current_state = PipelineState.CRITIQUING
            return
        self._log("Orchestrator", "Starting ANALYZING stage")
        try:
            self._inject_skills(self.analyst, "Analyst")
            # Phase 1b §4: an Analyst attempt must not inherit the previous
            # attempt's outputs. A stale propensity_overlap.png was described
            # in a manuscript whose propensity model never ran, because the
            # figure from an earlier attempt was still on disk.
            self._archive_analyst_artifacts()
            # Phase 1b §4: a rank-deficient design matrix is data, not a
            # crash. The guard drops what cannot be estimated, with a
            # pre-specified rule and a recorded statistic, before any model is
            # fit -- the alternative was a 9,194-word paper about the crash.
            self._apply_collinearity_guard("before the analysis")
            result = self.analyst.run()
            result = self._retry_missing_declared_analyses(result)

            # Phase 1b §4's primary-estimate check now runs on the ADOPTED
            # result (round four, 2026-11-07): it is applied inside
            # _adopt_analysis_result, so an estimate the engine adds at adoption
            # satisfies it, and the targeted retry below only fires when the
            # adopted analysis really has no primary estimate. See
            # _primary_estimate_after_adoption after the adoption call below.

            # Decision fields come from code (Phase 1b §2.5): the adoption
            # sequence below applies them (_apply_decisions), on this path and
            # on every revision-cycle adoption alike.

            # §2.1.6: the numbers the Writer keeps reaching for are computed
            # here, from the artifacts, before the Writer sees them. The ICC
            # is explicitly unvalidated when it rests on reconstructed
            # pseudo-schools. Enrichment is additive: a missing outcome or
            # cluster file yields a not_computable record, never a number.
            # Phase 1j batch 41: it runs inside _adopt_analysis_result below,
            # on this adoption and on every later one.
            result = result or {}

            # Phase 1i round-1 fix (calibration_block_confusion): the Analyst's
            # results.calibration must be the CALIBRATED block before the
            # Critic, Writer and release facts read it. The single canonicaliser
            # lives in analysis_helpers (spec-freezer); this is the production
            # seam, and the recorded results.json is re-persisted immediately so
            # disk and memory agree. Idempotent.
            result = self._adopt_analysis_result(result)
            # Round four (2026-11-07): the primary-estimate check reads the
            # adopted result (inside the adoption above), and one targeted
            # retry fires only when that adopted analysis still has no estimate.
            result = self._primary_estimate_after_adoption(result)
            # V7 M3.2: Diagnostics Self-Heal (delegated to src.stages.v7_hooks).
            from src.stages.v7_hooks import run_stage3_self_heal_hook

            result = run_stage3_self_heal_hook(
                ctx=self.ctx,
                config=self.config,
                results_object=result,
                re_adopt_fn=self._adopt_analysis_result,
                persist_fn=self._persist_results_object,
                executor=self._executor,
                task_template=self.task_template,
                dataset_adapter=self.dataset_adapter,
                log_fn=lambda msg: self._log("Orchestrator", msg),
            )
            # Phase 1f section 3: a declared analysis that failed on a missing
            # package ends the run environment_missing with no manuscript --
            # whether it was primary or secondary. The evidence is the run's
            # own recorded error, never prose (src/environment_gate.py).
            try:
                from src.environment_gate import environment_missing_from_artifacts

                env_gate = environment_missing_from_artifacts(
                    result,
                    self.ctx.data_report,
                    self.ctx.research_spec,
                )
            except Exception as exc:  # noqa: BLE001 - a gate bug is not the run
                env_gate = None
                self._log("Orchestrator", f"Environment gate skipped: {exc}")
            if env_gate:
                self.ctx.environment_missing = env_gate["summary"]
                self.ctx.terminal_reason = (
                    "environment_missing: " + env_gate["summary"]
                )
                self._log(
                    "Orchestrator",
                    "ENVIRONMENT MISSING: "
                    + env_gate["summary"]
                    + " -- no manuscript is written (section 3)",
                )
                self._save_checkpoint()
                self.ctx.current_state = PipelineState.ABORTED
                return
            # The trial, run 6: the spec's declared primary analysis is checked
            # on the adopted result here, not only at Finalize, and a miss gets
            # one targeted Analyst retry (_declared_primary_retry).
            result = self._declared_primary_retry(result, None, where="ANALYZING")
            # Phase 1f section 4.1: if a required display's arrays are absent
            # after ANALYZING, the Analyst gets ONE classified retry that asks
            # only for those arrays (never a full re-analysis). Displays whose
            # arrays ARE recorded are built host-side by the fallback and are
            # not part of the retry.
            try:
                from src.figure_contract import classified_display_retry

                display_retry = classified_display_retry(
                    self.ctx.research_spec or {},
                    result or {},
                    self.ctx.data_report or {},
                )
            except Exception as exc:  # noqa: BLE001 - a displays bug is not the run
                display_retry = None
                self._log("Orchestrator", f"Display retry classification skipped: {exc}")
            if (
                isinstance(display_retry, dict)
                and display_retry.get("retry_required")
                and not getattr(self.ctx, "display_retry_issued", False)
            ):
                self.ctx.display_retry_issued = True
                # Phase 1i round-1 ho_pred: the ROC/PR figure could not be
                # rebuilt because results.json recorded only all_models
                # metrics, no curve coordinates and no per-row predictions.
                # The retry now carries the exact analysis-output shape (not
                # just the missing path names), and the contract problem is
                # logged so the round diagnosis names the producer gap.
                try:
                    from src.analysis_output_contract import (
                        contract_problems,
                        display_retry_instructions,
                    )

                    instructions = display_retry_instructions(display_retry)
                    problems = contract_problems(result or {})
                    if problems:
                        self._log(
                            "Orchestrator",
                            "Analysis-output contract: " + " | ".join(problems),
                        )
                except Exception as exc:  # noqa: BLE001 - the retry must still run
                    instructions = (
                        str(display_retry.get("instructions") or "")
                        + " Missing display arrays: "
                        + json.dumps(
                            display_retry.get("missing_arrays") or {}, default=str
                        )
                        + " Save results.json when done."
                    )
                    self._log(
                        "Orchestrator",
                        "Analysis-output contract unavailable: " + str(exc),
                    )
                self._log(
                    "Orchestrator",
                    "Required display arrays missing ("
                    + ", ".join(sorted((display_retry.get("missing_arrays") or {}).keys()))
                    + ") -> one classified Analyst retry",
                )
                try:
                    retried = self.analyst.run(revision_instructions=instructions)
                except Exception as error:  # noqa: BLE001 - keep the first result
                    retried = None
                    self.ctx.errors.append(f"Display retry failed: {error}")
                if isinstance(retried, dict):
                    # Adopt the retry only when it does not replace a working
                    # analysis with an empty one. The DRP smoke cell lost its
                    # models this way: the display retry "fixed" the arrays but
                    # results.json had no models, and the pre-critic guard then
                    # aborted the run (pcc_02) on the retry's output.
                    from src.decisions import analysis_result_is_complete

                    if analysis_result_is_complete(retried) or not analysis_result_is_complete(
                        result
                    ):
                        result = self._adopt_analysis_result(retried)
                        # The display retry is a whole new script too: check
                        # the declared primary analysis on what it left.
                        result = self._declared_primary_retry(
                            result, instructions, where="the display retry"
                        )
                    elif isinstance(self.ctx.display_retry, dict):
                        self.ctx.display_retry["retry_rejected"] = True
                        self.ctx.display_retry["rejected_why"] = (
                            "the retry produced no models/estimates while the first "
                            "result did"
                        )
                        self._log(
                            "Orchestrator",
                            "Display retry rejected: it would replace a complete "
                            "analysis with an empty one",
                        )
                try:
                    after = classified_display_retry(
                        self.ctx.research_spec or {},
                        result or {},
                        self.ctx.data_report or {},
                    )
                except Exception:  # noqa: BLE001
                    after = None
                self.ctx.display_retry = {"before": display_retry, "after": after}
            elif isinstance(display_retry, dict):
                self.ctx.display_retry = {"before": display_retry, "after": None}
            # V7 M3.2: 1-Step Adaptive Investigator (delegated to src.stages.v7_hooks).
            from src.stages.v7_hooks import run_stage3_adaptive_investigator_hook

            result = run_stage3_adaptive_investigator_hook(
                ctx=self.ctx,
                config=self.config,
                results_object=result,
                persist_fn=self._persist_results_object,
                executor=self._executor,
                task_template=self.task_template,
                dataset_adapter=self.dataset_adapter,
                log_fn=lambda msg: self._log("Orchestrator", msg),
            )
            # Phase 1h section 3 (J7): a required figure the Analyst's code
            # failed to draw is host-built here, before the Critic and Writer
            # read the paper.
            self._generate_missing_required_displays()
            self.ctx.completed_stages.append("ANALYZING")
            self.ctx.current_state = PipelineState.CRITIQUING
            self._log("Orchestrator", "ANALYZING stage complete")
            self._save_checkpoint()
            self._check_cost()
        except Exception as e:
            self._abort(f"ANALYZING failed: {e}")

    def _archive_analyst_artifacts(self) -> None:
        """Move the previous attempt's outputs out of the run directory.

        Moved, not deleted: the attempt is evidence, and a stale artefact is
        only dangerous when it sits where the next attempt's reader expects
        the current one.
        """
        import glob as _glob
        import shutil

        out = self.ctx.output_dir
        index = 1
        while os.path.isdir(os.path.join(out, "attempts", f"analyst_{index}")):
            index += 1
        target = os.path.join(out, "attempts", f"analyst_{index}")
        moved: list[str] = []
        candidates = [os.path.join(out, "results.json")]
        candidates += sorted(_glob.glob(os.path.join(out, "*.png")))
        # Phase 1j WP5: the previous attempt's PDF figures and their fig_*.json
        # sidecars too -- a stale recorded sidecar made the next attempt's
        # missing figure look present.
        candidates += sorted(_glob.glob(os.path.join(out, "*.pdf")))
        candidates += sorted(_glob.glob(os.path.join(out, "fig_*.json")))
        tables = os.path.join(out, "tables")
        for path in candidates:
            if not os.path.exists(path):
                continue
            os.makedirs(target, exist_ok=True)
            try:
                shutil.move(path, os.path.join(target, os.path.basename(path)))
                moved.append(os.path.basename(path))
            except OSError as exc:
                self._log("Orchestrator", f"Could not archive {path}: {exc}")
        if os.path.isdir(tables):
            os.makedirs(target, exist_ok=True)
            try:
                shutil.move(tables, os.path.join(target, "tables"))
                moved.append("tables/")
            except OSError as exc:
                self._log("Orchestrator", f"Could not archive tables/: {exc}")
        if moved:
            self._log(
                "Orchestrator",
                f"Archived {len(moved)} artefact(s) from a previous Analyst "
                f"attempt to attempts/analyst_{index}: {', '.join(moved[:8])}",
            )

    def _missing_declared_analyses(self, results: dict | None) -> list[str]:
        """Declared analyses named in the spec that the results do not contain.

        The spec commits the study to these (Q17/Q18); pcc_08 reports them, but
        only after the Critic has already been paid for and only as a finding.
        Five runs showed the Analyst honouring the declaration about half the
        time, so the check belongs here, where a retry is still cheap.
        """
        spec = self.ctx.research_spec or {}
        declared = spec.get("required_analyses")
        if not isinstance(declared, list) or not declared:
            return []
        if not isinstance(results, dict):
            return [str(name) for name in declared]
        try:
            blob = json.dumps(results, default=str).lower()
        except (TypeError, ValueError):
            return []
        return [
            str(name)
            for name in declared
            if str(name).strip() and str(name).strip().lower() not in blob
        ]

    def _retry_missing_primary_estimate(self, results: dict | None) -> dict | None:
        """One targeted Analyst retry when the primary estimand has no value.

        "No primary estimate" usually means the estimator crashed (wrong call
        signature, a package missing from the sandbox) while the battery kept
        going. The retry names the failed methods and their recorded errors so
        the model fixes the estimator instead of regenerating everything.
        """
        if getattr(self.ctx, "primary_estimate_retried", False):
            return results
        self.ctx.primary_estimate_retried = True
        estimates = (results or {}).get("estimates") if isinstance(results, dict) else {}
        details: list[str] = []
        if isinstance(estimates, dict):
            for name in sorted(estimates):
                block = estimates.get(name)
                if not isinstance(block, dict):
                    continue
                status = str(block.get("status") or "")
                error = block.get("error") or block.get("notes") or ""
                missing_values = [
                    key
                    for key in (
                        "point_estimate",
                        "ate",
                        "policy_value",
                        "estimate",
                        "coef",
                    )
                    if block.get(key) is None
                ]
                if status.lower() in ("failed", "error") or missing_values:
                    details.append(
                        f"{name}: status={status or 'unknown'}"
                        + (f", error={str(error)[:200]}" if error else "")
                        + (
                            f", no value for {', '.join(missing_values)}"
                            if missing_values
                            else ""
                        )
                    )
        instructions = (
            "Your analysis ran but produced no usable primary estimate, so no "
            "manuscript can be written. Recorded estimator failures: "
            + ("; ".join(details) if details else "(none reported)")
            + ". Re-run the analysis and FIX the failed estimator code itself: "
            "check the helper call signature against analysis_helpers, and use "
            "only packages present in the sandbox (pandas, numpy, scikit-learn, "
            "xgboost, shap, statsmodels, networkx, scipy, matplotlib). Every "
            "required primary estimate must be a finite number in results.json. "
            "Do not replace a failed estimator with a default or null object; if "
            "a method genuinely cannot be estimated on this data, mark it "
            'status="not_estimable" with the reason and still produce the other '
            "primary estimates."
        )
        self._log(
            "Orchestrator",
            "Primary-estimate retry: "
            + ("; ".join(details)[:400] if details else "no failure detail"),
        )
        self.ctx.errors.append(
            "Primary estimate missing after ANALYZING (one targeted retry issued)"
        )
        try:
            retried = self.analyst.run(revision_instructions=instructions)
        except Exception as error:  # noqa: BLE001 - keep the first result
            self.ctx.errors.append(f"Primary-estimate retry failed: {error}")
            return results
        return retried if isinstance(retried, dict) else results

    def _retry_missing_declared_analyses(self, results: dict | None) -> dict | None:
        """One targeted Analyst retry when declared analyses are absent.

        Bounded to a single retry per run: a second omission is reported by
        pcc_08 rather than looping. The instruction names the missing keys,
        because a blind re-run would repeat whatever the first one did.
        """
        missing = self._missing_declared_analyses(results)
        if not missing or getattr(self.ctx, "required_analyses_retried", False):
            return results
        self.ctx.required_analyses_retried = True
        self._log(
            "Orchestrator",
            "Declared analyses missing after ANALYZING: "
            + ", ".join(missing)
            + " -> one targeted Analyst retry",
        )
        self.ctx.errors.append(
            "Declared analyses missing after ANALYZING: "
            + ", ".join(missing)
            + " (one targeted retry issued)"
        )
        instructions = (
            "The research spec declares required_analyses = "
            + json.dumps(missing)
            + ". Your analysis did not produce "
            + ("these keys" if len(missing) > 1 else "this key")
            + " in results.json: "
            + ", ".join(missing)
            + ". Re-run the analysis and write each of them as a top-level key of "
            "results.json, containing the analysis itself -- not a placeholder. "
            "If one genuinely cannot be run, write the key with "
            'status="not_run" and the reason.'
        )
        try:
            retried = self.analyst.run(revision_instructions=instructions)
        except Exception as error:  # noqa: BLE001 - a failed retry must not lose the first result
            self.ctx.errors.append(f"Required-analyses retry failed: {error}")
            return results
        return retried if isinstance(retried, dict) else results

    def _carry_locked_guidance(self, spec: dict | None) -> dict | None:
        """Keep the locked spec's free-text guidance in the emitted spec.

        The locked spec is handed to the ProblemFormulator, which returns
        a research_spec of its own, and that replaces the locked one
        wholesale. Anything the PF does not echo back is gone by the time
        the DataEngineer runs.

        A study spec proved what that costs. It carried an ENCODING
        CONTRACT -- "do NOT pass them to get_dummies ... under any
        circumstance" -- naming five continuous predictors. The prompts
        show it reached the ProblemFormulator (6 mentions) and NOTHING
        downstream: DataEngineer, Analyst and Critic all saw zero. X1SES
        was one-hot encoded into 5,514 columns and X1TXMTSCOR into 9,350,
        giving 15,008 features for 12,918 students, and SHAP for
        X1TXMTSCOR summed to 0.0 across its 9,350 dummies.

        The unrecognised-key warning tells authors to move such guidance
        into `additional_constraints`. That advice was itself broken
        until this function existed, because that key died at the same
        boundary as the ones it was recommending a retreat from.
        """
        if not isinstance(spec, dict):
            return spec
        # Phase 1j batch 56a-2b (the review's M1): a run with its own registry
        # names it on its research spec, which the display texts read for the
        # run's dataset. The ProblemFormulator's JSON may lack the key or name
        # another dataset. For every other run the spec is as it was written.
        run_dataset = getattr(self.ctx, "dataset_name", None)
        if dataset_texts.is_generated(run_dataset) and spec.get("dataset") != run_dataset:
            self._log(
                "Orchestrator",
                "Set the research spec's dataset to the run's own registry "
                + repr(run_dataset)
                + " (it was "
                + repr(spec.get("dataset"))
                + ").",
            )
            spec["dataset"] = run_dataset
        locked = getattr(self.ctx, "locked_research_spec", None)
        if not isinstance(locked, dict):
            return spec
        carried = locked.get("additional_constraints")
        if carried and not spec.get("additional_constraints"):
            spec["additional_constraints"] = carried
            self._log(
                "Orchestrator",
                "Carried 'additional_constraints' from the locked spec into "
                "the ProblemFormulator's research_spec so it reaches the "
                "DataEngineer, Analyst and Critic.",
            )
        # Phase 1e: the owner approved spec revisions in PHASE1E_INSTRUCTIONS
        # section 1. Fields that define the analysis contract must reach the
        # Analyst and the release gate; the ProblemFormulator's refinement may
        # not drop or override them, so the locked value is copied verbatim.
        contract_keys = (
            "primary_analysis",
            "required_displays",
            "manipulable_treatment",
            "claim_constraints",
            "sensitivity_adjustment_set",
            "estimator_plan",
            "weighting",
            "evaluation_design",
            "primary_analysis_role",
            "adjustment_set_rationale",
            "primary_metric_declaration",
            "display_limit_main_text",
            # PHASE1I Q46: the positivity guard measures the estimand the
            # locked spec declares, and applies the overlap population and the
            # common-support restriction it declares. A ProblemFormulator
            # refinement may not drop or rewrite them.
            "estimand",
            "overlap_population",
            "common_support_restriction",
            # Phase 1j WP4: the comparison licence reaches the Critic and the
            # Writer (the refinement dropped it in ELS r2/r3).
            "invariance_and_comparison_license",
        )
        for key in contract_keys:
            if key in locked:
                spec[key] = locked[key]
        if "adjustment_set" in locked:
            spec["adjustment_set"] = locked["adjustment_set"]
        if "method_battery" in locked:
            spec["method_battery"] = locked["method_battery"]
        # The locked research question is authoritative for what the study
        # promises. A revision cycle rewrote a psychometric RQ to promise a
        # "graded-response calibration" the locked battery never declared, and
        # the pre-Critic guard correctly aborted the cell (pcc_07). Reconcile
        # the refined question against the locked spec here, so every cycle
        # starts from a question the declared analyses can answer.
        try:
            from src.spec_contract import reconcile_refined_research_question

            reconciled, record = reconcile_refined_research_question(locked, spec)
            if record and isinstance(reconciled, dict):
                spec["research_question"] = reconciled.get("research_question")
                self._log(
                    "Orchestrator",
                    "Reverted the refined research question to the locked spec "
                    "(it promised an analysis the locked spec does not declare).",
                )
        except Exception as exc:  # noqa: BLE001 - a reconcile failure is not fatal
            self._log("Orchestrator", "RQ reconcile skipped: " + str(exc))
        # Phase 1j batch 33: and the host's words for a declared median split
        # (src/tie_words.py). The ProblemFormulator has applied it to its own
        # output; this pass, which runs only with a locked spec, applies it
        # again after the carry above and adds its own entry to the record.
        try:
            from src.tie_words import reconcile_tie_words, write_record

            repaired, tie_record = reconcile_tie_words(locked, spec)
        except Exception as exc:  # noqa: BLE001 - a failed repair is not fatal
            repaired, tie_record = spec, None
            self._log("Orchestrator", "Tie-word repair skipped: " + str(exc))
        if tie_record is not None and isinstance(repaired, dict):
            for change in tie_record["changes"]:
                spec[change["field"]] = repaired.get(change["field"])
            cycle = int(getattr(self.ctx, "revision_cycle", 0) or 0)
            try:
                write_record(
                    self.ctx.output_dir,
                    tie_record,
                    f"orchestrator, after the carry of the locked spec, revision cycle {cycle}",
                )
            except (OSError, ValueError) as exc:  # a record that cannot be written is not fatal
                self._log("Orchestrator", "Tie-word record not written: " + str(exc))
            self._log(
                "Orchestrator",
                "Median split worded in the host's terms in "
                + (", ".join(change["field"] for change in tie_record["changes"]) or "no field")
                + "; other fields with a contrary wording, not changed: "
                + str(len(tie_record["contrary_elsewhere_not_changed"]))
                + "; still found by the broad detector where the list repairs: "
                + str(len(tie_record["broad_detector_after_repair"])),
            )
        return spec

    def _run_critiquing(self) -> None:
        self._log("Orchestrator", f"Starting CRITIQUING stage (cycle {self.ctx.revision_cycle})")
        try:
            # --- Deterministic pre-Critic guard (inspired by AutoResearchClaw health.py) ---
            # 3b.6 / 6.2: task_type gates which structural checks fire so
            # prediction-shaped complaints (SHAP, top_features, etc.) do
            # not pollute causal_soo Critic input.
            pre_result = run_pre_critic_checks(
                self.ctx, self.ctx.output_dir, task_type=self.ctx.task_type,
            )
            if pre_result.failures:
                for f in pre_result.failures:
                    self._log(
                        "Orchestrator",
                        f"[PreCritic][{f.severity}] {f.check_id}: {f.message}",
                    )
            if pre_result.has_critical:
                # Short-circuit: synthesise REVISE/ABORT without an Opus call
                self.ctx.review_report = self._synthesize_pre_critic_report(pre_result)
                verdict = self.ctx.review_report["overall_verdict"]
                self._log(
                    "Orchestrator",
                    f"Pre-Critic guard found critical failures → short-circuit verdict: {verdict}",
                )
                if verdict == "REVISE" and self.ctx.revision_cycle < self.ctx.max_revision_cycles:
                    self.ctx.revision_cycle += 1
                    self.ctx.current_state = PipelineState.REVISING
                elif verdict == "ABORT":
                    self.ctx.errors.append(
                        f"Pre-Critic guard issued ABORT: {pre_result.failures}"
                    )
                    self.ctx.current_state = PipelineState.ABORTED
                else:
                    self.ctx.review_report["unverified"] = True
                    self.ctx.current_state = PipelineState.WRITING
                self._save_checkpoint()
                self._check_cost()
                return

            fm_dataset = (
                getattr(self.ctx, "dataset_name", None)
                if dataset_texts.is_generated(getattr(self.ctx, "dataset_name", None))
                else None
            )
            memory_summary = (
                self.findings_memory.to_summary_str(dataset_name=fm_dataset)
                if self.findings_memory is not None
                else ""
            )
            self._inject_skills(self.critic, "Critic")
            result = self.critic.run(
                findings_memory_summary=memory_summary,
                pre_critic_failures=pre_result.failures,
            )
            # Phase 1f section 2.2 / H14: a missing primary estimate is a
            # critical issue, so the Critic cannot PASS an analysis that has
            # nothing to report.
            if apply_primary_estimate_critic_guard(
                result, self.ctx.results_object
            ):
                self.ctx.errors.append(
                    "Critic input: the analysis has no primary estimate "
                    "(recorded as a critical issue; PASS is not available)"
                )
                self._log(
                    "Orchestrator",
                    "Critic input: no primary estimate -- recorded as a "
                    "critical issue so the verdict cannot be PASS",
                )
            self.ctx.review_report = result

            # Phase 3b.10 / §10.3: deterministic verdict evaluator.
            # Pre-3b.10 the orchestrator trusted result['overall_verdict']
            # directly. F-CRITIC-PASSED-WITH-LOW-SCORE (3b.5 + 3b.9
            # recurrence) showed the LLM emitted PASS even with
            # quality_score < 7 + critical issues present. The evaluator
            # below recomputes from (quality_score, n_critical, n_major)
            # per the documented thresholds, applies the cycles-exhausted
            # UNVERIFIED downgrade, and surfaces LLM-reported
            # disagreement at WARNING level.
            from src.agents.verdict_evaluator import evaluate_critic_verdict

            eval_result = evaluate_critic_verdict(
                result,
                revision_cycle=self.ctx.revision_cycle,
                max_revision_cycles=self.ctx.max_revision_cycles,
            )
            verdict = eval_result.verdict
            if eval_result.llm_disagreement:
                self._log(
                    "Orchestrator",
                    f"Critic verdict-evaluator overrode LLM: "
                    f"llm={eval_result.llm_verdict!r} → "
                    f"deterministic={eval_result.deterministic_verdict!r}, "
                    f"effective={verdict!r}, unverified={eval_result.unverified}. "
                    f"{eval_result.rationale}",
                )

            if verdict == "PASS":
                # Record the flag EXPLICITLY in both directions. On the
                # evaluator-override path the raw LLM verdict string can
                # be "REVISE" while the effective verdict is PASS —
                # run_is_unverified (Writer + linter) honors an explicit
                # unverified key, so an effective PASS must write False
                # or the paper gets a warning block the system itself
                # says it does not deserve.
                self.ctx.review_report["unverified"] = bool(
                    eval_result.unverified
                )
                self.ctx.completed_stages.append("CRITIQUING")
                self.ctx.current_state = PipelineState.WRITING
                pass_label = "PASS (UNVERIFIED)" if eval_result.unverified else "PASS"
                self._log(
                    "Orchestrator",
                    f"Critic verdict: {pass_label} → proceeding to WRITING",
                )
            elif verdict == "REVISE":
                if self.ctx.revision_cycle < self.ctx.max_revision_cycles:
                    self.ctx.revision_cycle += 1
                    self.ctx.current_state = PipelineState.REVISING
                    self._log(
                        "Orchestrator",
                        f"Critic verdict: REVISE → starting revision cycle {self.ctx.revision_cycle}",
                    )
                else:
                    self.ctx.review_report["unverified"] = True
                    self.ctx.current_state = PipelineState.WRITING
                    self._log(
                        "Orchestrator",
                        "Critic verdict: REVISE but max cycles exhausted → WRITING (UNVERIFIED)",
                    )
            elif verdict == "ABORT":
                self.ctx.errors.append(f"Critic issued ABORT verdict: {result}")
                self.ctx.current_state = PipelineState.ABORTED
                self._log("Orchestrator", "Critic verdict: ABORT → pipeline aborted")
            else:
                self._abort(f"Unknown critic verdict: {verdict}")
                return

            # Re-persist now that the effective verdict and the
            # `unverified` flag are settled. Without this the on-disk
            # review_report.json keeps only the LLM's raw verdict, and
            # every downstream reader -- Writer, linter, audit, archive
            # -- is looking at a record the orchestrator has already
            # superseded in memory.
            # PHASE1I I14 (K1/K2): track the Critic's major issues that name a
            # number, compare each named number with the value it had before
            # this revision cycle, and give the next attempt the diagnosis plus
            # the unchanged-value fact.
            try:
                self._update_critic_open_issues(verdict)
            except Exception as exc:  # noqa: BLE001 - tracking never loses the stage
                self._log(
                    "Orchestrator",
                    "Critic open-issue tracking skipped: " + str(exc),
                )
            self.ctx.review_report["effective_verdict"] = verdict
            self.ctx.review_report.setdefault(
                "unverified", bool(eval_result.unverified)
            )
            self.ctx.review_report["verdict_evaluation"] = {
                "llm_verdict": eval_result.llm_verdict,
                "deterministic_verdict": eval_result.deterministic_verdict,
                "llm_disagreement": bool(eval_result.llm_disagreement),
                "rationale": eval_result.rationale,
                "revision_cycle": self.ctx.revision_cycle,
                "max_revision_cycles": self.ctx.max_revision_cycles,
            }
            try:
                self.critic.persist_review_report(self.ctx.review_report)
            except Exception as exc:  # noqa: BLE001 - never lose the stage over a write
                self._log("Orchestrator", f"Could not re-persist review_report.json: {exc}")

            self._save_checkpoint()
            self._check_cost()
        except Exception as e:
            self._abort(f"CRITIQUING failed: {e}")

    def _update_critic_open_issues(self, verdict: str) -> None:
        """PHASE1I section 4.5 (K1, K2): track numbered Critic issues.

        Every major (or critical) Critic issue whose description names a
        number is held open across revision cycles. When the next Critic cycle
        reports, the named number is read again from the artifacts at the SAME
        path it was found before the cycle:

          * unchanged value -> the issue is recorded as "not_addressed", and
            the next revision attempt receives the Critic's own diagnosis plus
            the unchanged-value fact in its revision instructions;
          * changed value (or the quantity removed) -> "addressed".

        The pending list survives until the run reaches a verdict. If the
        cycles run out, the open issues and their before/after values reach
        the release record in _run_verifying, where the released PDF is
        searched for each number so the falsifier can check it against the
        page.
        """
        from src import critic_open_issues as coi

        report = (
            self.ctx.review_report
            if isinstance(self.ctx.review_report, dict)
            else {}
        )
        artifacts = {
            "results.json": self.ctx.results_object
            if isinstance(self.ctx.results_object, dict)
            else {},
            "data_report.json": self.ctx.data_report
            if isinstance(self.ctx.data_report, dict)
            else {},
        }
        cycle = int(getattr(self.ctx, "revision_cycle", 0) or 0)
        pending = list(getattr(self.ctx, "critic_pending_issues", None) or [])
        history = list(getattr(self.ctx, "critic_issue_history", None) or [])
        injected = False
        if pending:
            compared = coi.compare_with_previous(pending, artifacts)
            block = coi.unchanged_diagnosis_block(compared)
            if block and verdict == "REVISE":
                # Phase 1i P0 (round-1 record): revision_instructions is an
                # agent -> instruction MAPPING (Critic validation and the
                # revision cascade both read .get(agent)). The first version
                # of this diagnosis injected a single flattened string, which
                # made _execute_revisions call .get on a str, crashed every
                # cycle-2 revision into WRITING (UNVERIFIED) and crashed the
                # review-packet writer on .values(). Append each unchanged
                # issue's diagnosis to its own target agent instead.
                instructions = report.get("revision_instructions")
                if not isinstance(instructions, dict):
                    instructions = {}
                by_target: dict[str, list[dict]] = {}
                for issue in compared:
                    if issue.get("status") != "not_addressed":
                        continue
                    target = str(issue.get("target_agent") or "Analyst")
                    by_target.setdefault(target, []).append(issue)
                if by_target:
                    for target, target_issues in by_target.items():
                        diagnosis = coi.unchanged_diagnosis_block(target_issues)
                        if not diagnosis:
                            continue
                        addition = "Reviewer diagnosis: " + diagnosis
                        existing = str(instructions.get(target) or "")
                        instructions[target] = (
                            (existing.rstrip() + chr(10) + chr(10) + addition).strip()
                            if existing.strip()
                            else addition
                        )
                else:
                    # Defensive: a block with no per-issue target belongs to
                    # the analysis the numbers come from.
                    existing = str(instructions.get("Analyst") or "")
                    addition = "Reviewer diagnosis: " + block
                    instructions["Analyst"] = (
                        (existing.rstrip() + chr(10) + chr(10) + addition).strip()
                        if existing.strip()
                        else addition
                    )
                report["revision_instructions"] = instructions
                injected = True
                self._log(
                    "Orchestrator",
                    "Critic numbered issues: "
                    + str(sum(1 for i in compared if i.get("status") == "not_addressed"))
                    + " unchanged number(s) injected into the next revision "
                    "attempt with the Critic's diagnosis",
                )
            still_open = [
                issue for issue in compared if issue.get("status") == "not_addressed"
            ]
            report["critic_number_check"] = {
                "cycle": cycle,
                "n_compared": len(compared),
                "n_not_addressed": len(still_open),
                "injected_into_next_revision": injected,
                "issues": compared,
            }
            compared_ids = {issue.get("issue_id") for issue in compared}
            history = [
                issue for issue in history if issue.get("issue_id") not in compared_ids
            ] + compared
            pending = still_open
        new_issues = coi.numbered_issues(report)
        known = {issue.get("issue_id") for issue in history}
        fresh = [issue for issue in new_issues if issue.get("issue_id") not in known]
        if fresh:
            attached = coi.attach_initial_values(fresh, artifacts)
            history.extend(attached)
            pending.extend(attached)
        self.ctx.critic_pending_issues = pending
        self.ctx.critic_issue_history = history
        record = coi.build_record(history, cycle=cycle)
        self.ctx.critic_open_issues_record = record
        try:
            coi.write_record(self.ctx.output_dir, record)
        except OSError as exc:  # noqa: BLE001 - a record write never loses the stage
            self._log("Orchestrator", "Could not write critic_open_issues.json: " + str(exc))
        report["critic_open_issues"] = {
            "counts": record["counts"],
            "n_pending": len(pending),
            "path": os.path.join(self.ctx.output_dir, "critic_open_issues.json"),
        }
        self._log(
            "Orchestrator",
            "Critic numbered issues: "
            + str(record["counts"]["n_numbered"])
            + " numbered, "
            + str(record["counts"]["n_open"])
            + " open, "
            + str(record["counts"]["n_not_addressed"])
            + " not addressed",
        )

    def _canonicalise_probability_calibration(self, results: Any) -> Any:
        """Make results["calibration"] the CALIBRATED block before readers see it.

        Phase 1i round-1 fix (critic issue analysis_review.0.
        calibration_block_confusion): the round-1 ho_pred cell recorded the raw,
        anonymous block in results["calibration"] (brier .1777, model null)
        while the calibrated block sat under
        results["probability_calibration"]["calibration_record"] (brier .0862,
        model XGBoost), so the Writer reported the model as worse than a
        constant. The single producer is
        analysis_helpers.ensure_canonical_calibration (owner: spec-freezer);
        this seam only calls it. A failure is logged and leaves the dict
        untouched - never a crash, never a fabrication.
        """
        if not isinstance(results, dict):
            return results
        try:
            from src.analysis_helpers import ensure_canonical_calibration
        except Exception as exc:  # noqa: BLE001 - an import problem is logged
            self._log(
                "Orchestrator",
                "probability calibration canonicalisation unavailable: " + str(exc),
            )
            return results
        try:
            canonical = ensure_canonical_calibration(results)
        except Exception as exc:  # noqa: BLE001 - a producer bug never aborts
            self._log(
                "Orchestrator",
                "probability calibration canonicalisation failed: " + str(exc),
            )
            return results
        return canonical if isinstance(canonical, dict) else results

    def _name_decision_thresholds(self, results: Any) -> Any:
        """Phase 1j batch 47: each decision threshold under its own key, named.

        Dev round 110's analysis cut every model at the training threshold
        (0.2959) and stored the calibration pipeline's criterion block (Youden,
        0.8696) as results["decision_threshold"], so nothing named the 0.2959's
        rule and the Writer was shown Youden's J as a threshold. When the models
        share a threshold that is not the criterion block's, the block is kept
        whole under decision_threshold_analyst (and at
        probability_calibration.threshold when that block exists and holds
        none), decision_threshold becomes the training record (the helper's
        recorded call, or "not recorded by the analysis"). Moved or not, each
        threshold says what it applies to and what it flags, and a training
        record names the model and the scale of its training probabilities as
        the helper's recorded call names them
        (src.decision_thresholds.name_decision_thresholds). Runs after the
        calibration canonicalisation, on every adoption path; idempotent. The
        log line says whether anything moved and why. A failure is logged,
        noted as a swallowed host error, and leaves the result as it was.
        """
        if not isinstance(results, dict):
            return results
        try:
            from src.decision_thresholds import name_decision_thresholds

            named, event = name_decision_thresholds(
                results, getattr(self.ctx, "output_dir", None)
            )
        except Exception as exc:  # noqa: BLE001 - a naming bug never aborts
            self._log("Orchestrator", "decision threshold naming failed: " + str(exc))
            # Batch 47 after its diff review: said in the fixed words too, so
            # the audit finds it (the run goes on with the result as it was).
            self._note_swallowed_error("the decision threshold naming", exc)
            return results
        if event:
            self._log("Orchestrator", "Decision thresholds: " + event)
        return named if isinstance(named, dict) else results

    def _ensure_itr_contract(self, results: Any) -> Any:
        """Phase 1i round-1 fix: the ITR record carries its declared keys.

        Round-1 ho_itr recorded estimates.M6 without the three keys the spec
        declares for the primary analysis (degenerate treat-all rule), and left
        estimates.M7.subgroup_value_parity as an empty dict. The deterministic
        contract (src.itr_contract) fills only the declared M6 keys from the
        recorded M7 policy evaluation and records the derivation; the structure
        verdict for the subgroup table is recorded too. Never invents numbers:
        missing recorded inputs leave the keys missing. A contract failure is
        logged, never fatal.
        """
        if not isinstance(results, dict):
            return results
        try:
            from src.itr_contract import ensure_itr_contract
        except Exception as exc:  # noqa: BLE001 - an import problem is logged
            self._log("Orchestrator", "ITR record contract unavailable: " + str(exc))
            return results
        try:
            spec = (
                getattr(self.ctx, "locked_research_spec", None)
                or getattr(self.ctx, "research_spec", None)
                or {}
            )
            contracted = ensure_itr_contract(
                results, spec, output_dir=getattr(self.ctx, "output_dir", None)
            )
        except Exception as exc:  # noqa: BLE001 - a contract bug never aborts
            self._log("Orchestrator", "ITR record contract failed: " + str(exc))
            return results
        return contracted if isinstance(contracted, dict) else results

    def _ensure_dif_n_consistent(self, results: Any) -> Any:
        """Phase 1i round-3: a DIF block's n is the listwise-analysed count.

        The round-2 psy_hsls paper printed 7,977 for the X1SESQ5 DIF analyses
        while the figure note and the recorded group counts sum to 7,694:
        generated code overwrote the R helper's analysed n with the
        pre-listwise subset size. The producer guard
        (analysis_helpers.ensure_dif_n_consistent) promotes the recorded
        group-sum n, keeps the discarded value under n_recorded_before and
        records the correction. Idempotent; a failure is logged, never fatal.
        """
        if not isinstance(results, dict):
            return results
        try:
            from src.analysis_helpers import ensure_dif_n_consistent
        except Exception as exc:  # noqa: BLE001 - an import problem is logged
            self._log("Orchestrator", "DIF n guard unavailable: " + str(exc))
            return results
        try:
            corrected = ensure_dif_n_consistent(results)
        except Exception as exc:  # noqa: BLE001 - a guard bug never aborts
            self._log("Orchestrator", "DIF n guard failed: " + str(exc))
            return results
        return corrected if isinstance(corrected, dict) else results

    def _ensure_measurement_rules(self, results: Any) -> Any:
        """Phase 1i round-5: record CFA fit / DIF rule thresholds explicitly.

        Batch dev-B adjudication: the generated analysis duplicated observed CFA
        fit values under rule-named keys (ho_psy_interest r1 fit_rule.cfi ==
        fit.cfi == .9937) and sometimes omitted the fit_rule block entirely
        (psy_interest r3 / psy_efficacy r2); P5_dif recorded no threshold, so
        the Writer reused an observed delta_pseudo_r2 as the "threshold" (.002
        instead of .02). src.analysis_output_contract.ensure_measurement_rules
        records the certified thresholds under explicit keys at every adoption;
        observed values stay in fit. Idempotent; a failure is logged, never
        fatal.
        """
        if not isinstance(results, dict):
            return results
        try:
            from src.analysis_output_contract import ensure_measurement_rules
        except Exception as exc:  # noqa: BLE001 - an import problem is logged
            self._log(
                "Orchestrator", "measurement rules contract unavailable: " + str(exc)
            )
            return results
        try:
            contracted = ensure_measurement_rules(results)
        except Exception as exc:  # noqa: BLE001 - a contract bug never aborts
            self._log(
                "Orchestrator", "measurement rules contract failed: " + str(exc)
            )
            return results
        return contracted if isinstance(contracted, dict) else results

    def _flag_estimator_se_anomalies(self, results: Any) -> Any:
        """Phase 1i round-5: record implausible estimator SEs, never rewrite them.

        Batch dev-B: ho_cau r2 M4 SE .0775 and x4college r1 M5 .0747 are 10.2x
        the cell's median peer SE; both are generated-code recording defects
        (M5 used the mean pointwise CATE interval as an ATE interval; M4 used a
        hand-written AIPW influence function). The contract records
        se_recorded_suspect plus the comparator median/ratio so prose and checks
        can treat the number as suspect; the certified-helper fix is separate.
        Idempotent; a failure is logged, never fatal.
        """
        if not isinstance(results, dict):
            return results
        try:
            from src.analysis_output_contract import flag_estimator_se_anomalies
        except Exception as exc:  # noqa: BLE001 - an import problem is logged
            self._log("Orchestrator", "SE anomaly flag unavailable: " + str(exc))
            return results
        try:
            flagged = flag_estimator_se_anomalies(results)
        except Exception as exc:  # noqa: BLE001 - a contract bug never aborts
            self._log("Orchestrator", "SE anomaly flag failed: " + str(exc))
            return results
        return flagged if isinstance(flagged, dict) else results

    def _reconcile_positivity_diagnostics(self, results: Any) -> Any:
        """Resolve the Q46 guard record and reconcile the Analyst diagnostics.

        Phase 1i round-3 follow-up #5(b): the guard record is read from
        data_report["positivity_guard"] (set by the DE contract) and, failing
        that, from <output_dir>/causal_positivity.json. The pure reconcile
        function never acts on an abort. Any failure is logged and leaves the
        results unchanged - never fatal.
        """
        if not isinstance(results, dict):
            return results
        record: Any = None
        data_report = getattr(self.ctx, "data_report", None)
        if isinstance(data_report, dict):
            candidate = data_report.get("positivity_guard")
            if isinstance(candidate, dict):
                record = candidate
        if record is None:
            try:
                path = Path(self.ctx.output_dir) / "causal_positivity.json"
                payload = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(payload, dict):
                    record = payload
            except (OSError, ValueError):
                record = None
        try:
            return _reconcile_positivity_diagnostics(results, record)
        except Exception as exc:  # noqa: BLE001 - a reconcile bug never aborts
            self._log(
                "Orchestrator",
                "positivity diagnostics reconcile failed: " + str(exc),
            )
            return results

    def _canonicalise_analysis_result(self, result: Any, *, resumed: bool = False) -> Any:
        """Run every deterministic analysis contract on an adopted result.

        Every path that adopts an Analyst result -- the ANALYZING seam, the
        display-retry adoption and a revision-cycle Analyst run -- must apply
        the same contracts in the same order, or a later adoption silently
        replaces the canonical results.json with a raw LLM object (round-4
        ho_itr/ho_cau: the revision adopted a pooled positivity diagnostic that
        the Q46 guard had already reconciled). This helper is the single
        definition of that sequence. ``resumed`` marks the checkpoint path:
        results that predate the analysis engine keep their recorded estimates.

        Round five (2026-11-08) adds two contracts: the engine's method
        disagreements become warnings (the list stays in results["engine"], out
        of consistency()["ok"]), and the calculator's per-model AUC/CI/PR-AUC
        replace the Analyst's citable values in results["all_models"] (kept
        under *_analyst). Both are idempotent.

        Round six (2026-11-08) adds the step that re-derives the canonical keys
        from all_models after that replacement: without it the interval keys and
        best_metric_value kept the pre-adoption values, canonical_summary
        reported CANONICAL_INTERVAL_CONFLICTs and the Writer contract made them
        critical findings. It runs at the end of the sequence, after
        _apply_decisions, on every adoption path.

        Phase 1j batch 47 adds _name_decision_thresholds right after the
        calibration canonicalisation: each decision threshold under its own
        key, named with what it applies to. Idempotent.
        """
        if not isinstance(result, dict):
            return result
        result = self._run_analysis_engine(result, resumed=resumed)
        result = self._flag_engine_method_disagreements(result)
        result = self._adopt_computed_prediction_metrics(result)
        result = self._canonicalise_probability_calibration(result)
        result = self._name_decision_thresholds(result)
        result = self._ensure_itr_contract(result)
        result = self._ensure_dif_n_consistent(result)
        result = self._ensure_measurement_rules(result)
        result = self._flag_estimator_se_anomalies(result)
        result = self._reconcile_positivity_diagnostics(result)
        result = self._check_reverse_coding(result)
        if not resumed:
            result = self._apply_decisions(result)
        result = self._sync_canonical_after_adoption(result)
        return result

    def _run_psychometric_engine(self, results: dict, resumed: bool = False) -> dict:
        """Phase 1j WP4 part 4c: the engine runs the declared psychometric battery.

        The plan is built here, by code, from the locked spec (item_columns,
        factor_model, method_battery, estimator_plan, primary_analysis,
        grouping_vars and typed grouping_levels) and the item file's columns,
        written to engine_plan.json with the sha256 of items_analytic.csv, and
        run in the sandbox through the certified psy_* wrappers, whose outputs
        are kept verbatim. The engine's blocks become
        results["measurement_results"]; the Analyst's are kept for audit under
        measurement_results_analyst (never citable). Methods outside P1-P6
        (P7 CDM) keep the Analyst's block and are recorded as not_by_engine.
        Reuse, resume and fail-closed rules are the causal engine's.
        """
        from src import analysis_engine as engine_mod

        output_dir = self.ctx.output_dir
        items_path = os.path.join(output_dir, engine_mod.PSY_ITEMS_FILE)
        if not os.path.isfile(items_path):
            return results
        if resumed and not isinstance(results.get("engine"), dict):
            self._log(
                "Orchestrator",
                "Resume: the checkpointed results predate the analysis engine; their measurement results are kept",
            )
            return results
        spec = engine_mod.plan_spec(
            getattr(self.ctx, "research_spec", None),
            getattr(self.ctx, "locked_research_spec", None),
            keys=engine_mod.PSY_PLAN_SPEC_KEYS,
        )
        engine_path = os.path.join(output_dir, engine_mod.RESULTS_FILE)
        run: Any = {}
        reused = False
        try:
            from dataclasses import asdict

            import pandas as pd

            from src.agents.analyst import copy_sandbox_helpers

            columns = list(pd.read_csv(items_path, nrows=0).columns)
            if (
                getattr(self.ctx, "run_registry", None)
                and isinstance(spec.get("grouping_levels"), dict)
                and spec["grouping_levels"]
            ):
                reg_data = registry_resolver.registry_for_run(self.ctx)
                if isinstance(reg_data, dict):
                    cb_maps: dict[str, dict[str, str]] = {}
                    for entry in registry_resolver.variable_entries(reg_data):
                        vname = str(entry.get("name") or "")
                        rvl = (entry.get("codebook") or {}).get("real_value_labels")
                        if vname and isinstance(rvl, dict) and rvl:
                            bidir: dict[str, str] = {}
                            for k_raw, v_raw in rvl.items():
                                k_str = str(k_raw).strip()
                                v_str = str(v_raw).strip()
                                if k_str and v_str:
                                    bidir[k_str] = v_str
                                    bidir[v_str] = k_str
                            cb_maps[vname] = bidir
                    new_gl = dict(spec["grouping_levels"])
                    changed_gl = False
                    for gvar, typed_vals in list(new_gl.items()):
                        if gvar not in columns or not isinstance(typed_vals, (list, tuple)) or gvar not in cb_maps:
                            continue
                        present_vals = set(
                            engine_mod.group_labels(pd.read_csv(items_path, usecols=[gvar])[gvar])
                            .dropna()
                            .astype(str)
                        )
                        remapped: list[str] = []
                        did_remap = False
                        for lv in typed_vals:
                            lv_s = str(lv).strip()
                            if lv_s in present_vals:
                                remapped.append(lv_s)
                            elif cb_maps[gvar].get(lv_s) in present_vals:
                                remapped.append(cb_maps[gvar][lv_s])
                                did_remap = True
                            else:
                                remapped.append(lv_s)
                        if did_remap:
                            new_gl[gvar] = remapped
                            changed_gl = True
                    if changed_gl:
                        spec = dict(spec)
                        spec["grouping_levels"] = new_gl
            plan = engine_mod.psychometric_plan_from_spec(spec, columns)
            items_sha = engine_mod.file_sha256(items_path)
            fingerprint = engine_mod.psychometric_fingerprint(plan, items_sha)
            engine = _read_json_object(engine_path)
            if engine.get("status") == "ok" and engine.get("fingerprint") == fingerprint:
                reused = True
            else:
                if os.path.exists(engine_path):
                    os.remove(engine_path)
                with open(os.path.join(output_dir, engine_mod.PLAN_FILE), "w", encoding="utf-8") as fh:
                    json.dump(
                        {"kind": engine_mod.PSY_KIND, "plan": asdict(plan), "items_sha256": items_sha,
                         "fingerprint": fingerprint},
                        fh, indent=1,
                    )
                _copied, copy_error = copy_sandbox_helpers(output_dir)
                if copy_error:
                    raise RuntimeError(copy_error)
                shutil.copy2(
                    os.path.abspath(engine_mod.__file__), os.path.join(output_dir, "analysis_engine.py")
                )
                run = self._executor.run(code=engine_mod.ENGINE_DRIVER, output_dir=output_dir, timeout_s=3600)
                engine = _read_json_object(engine_path) or {
                    "status": "error", "error": "the engine wrote no " + engine_mod.RESULTS_FILE,
                }
                if engine.get("status") == "ok" and engine.get("fingerprint") != fingerprint:
                    engine = {"status": "error", "error": "the engine record does not carry the plan's fingerprint"}
        except Exception as exc:  # noqa: BLE001 - an engine failure is recorded and fails closed
            engine = {"status": "error", "error": type(exc).__name__ + ": " + str(exc)}
        ok = engine.get("status") == "ok"
        engine_blocks = engine.get("measurement_results") if ok else None
        current = results.get("measurement_results") if isinstance(results.get("measurement_results"), dict) else {}
        # The blocks in hand were written by Analyst code (a fresh result, or a
        # results.json the Analyst rewrote after an earlier adoption).
        analyst_wrote_them = bool(current) and current != engine_blocks
        if analyst_wrote_them or "measurement_results_analyst" not in results:
            results["measurement_results_analyst"] = copy.deepcopy(current)
        if not ok or not isinstance(engine_blocks, dict):
            stderr = str((run or {}).get("stderr") or "")[-2000:] if isinstance(run, dict) else ""
            results["engine"] = {"status": "error", "kind": engine_mod.PSY_KIND,
                                 "error": engine.get("error"), "stderr_tail": stderr}
            results["measurement_results"] = {}
            if "headline" in results:
                results.setdefault("headline_analyst", results["headline"])
                results.pop("headline", None)
            self._log("Orchestrator", "Psychometric engine FAILED (no measurement results): " + str(engine.get("error")))
            return results
        if (
            dataset_texts.is_generated(getattr(self.ctx, "dataset_name", None))
            and analyst_wrote_them
            and "P6" not in plan.battery
            and "headline" in results
        ):
            results.setdefault("headline_analyst", results["headline"])
            results.pop("headline", None)
        measurement = copy.deepcopy(engine_blocks)
        declared = [str(m) for m in (spec.get("method_battery") or [])]
        not_by_engine = [m for m in declared if m not in engine_mod.PSY_BATTERY]
        analyst_record = results.get("measurement_results_analyst") or {}
        for key, block in analyst_record.items():
            if any(str(key).startswith(method) for method in not_by_engine):
                measurement[key] = copy.deepcopy(block)
        results["measurement_results"] = measurement
        results["items_missingness"] = engine.get("items_missingness")
        results["engine"] = {
            key: engine.get(key)
            for key in ("status", "kind", "fingerprint", "plan", "groups", "n_rows", "engine_source_sha256")
        }
        results["engine"]["reused_record"] = reused
        results["engine"]["not_by_engine"] = not_by_engine
        failed = sorted(
            key for key, block in measurement.items()
            if isinstance(block, dict) and ("error" in block or any(
                isinstance(sub, dict) and "error" in sub for sub in block.values()))
        )
        self._log(
            "Orchestrator",
            ("Psychometric engine (record reused): " if reused else "Psychometric engine: ")
            + ", ".join(sorted(measurement)) + ("; blocks with errors: " + ", ".join(failed) if failed else ""),
        )
        return results

    def _apply_decisions(self, result: Any) -> Any:
        """Decision fields come from code (Phase 1b §2.5), on every adoption.

        The Analyst's headline once asserted that scalar invariance failed on a
        run whose own P6 block said it held; the Critic and the Writer both
        read the headline. The fields are recomputed from the numbers here,
        before either sees them, and the difference is appended to
        decision_overwrites.json. Phase 1j WP4: this ran only at ANALYZING, so
        a revision-cycle result kept the Analyst's fields (1i smoke r3 hsls:
        "configural / not licensed" beside its own scalar ladder). The locked
        spec's battery and comparison licence are passed in: the
        ProblemFormulator's refinement dropped the ELS licence in two of three
        1i reps. A resumed run keeps its recorded decisions.
        """
        if not isinstance(result, dict):
            return result
        try:
            from src.decisions import apply_decisions

            decision_spec = dict(getattr(self.ctx, "research_spec", None) or {})
            locked = getattr(self.ctx, "locked_research_spec", None)
            if isinstance(locked, dict):
                for key in ("method_battery", "invariance_and_comparison_license"):
                    if key in locked:
                        decision_spec[key] = locked[key]
            result, overwritten = apply_decisions(result, self.ctx.output_dir, spec=decision_spec)
            if overwritten:
                self._log(
                    "Orchestrator",
                    "Decision fields recomputed from results: " + ", ".join(sorted(overwritten)),
                )
        except Exception as exc:  # noqa: BLE001 - never lose the run here
            errors = getattr(self.ctx, "errors", None)
            if isinstance(errors, list):
                errors.append(f"Decision recomputation failed: {exc}")
        return result

    def _run_analysis_engine(self, results: Any, resumed: bool = False) -> Any:
        """Phase 1j WP4: the engine computes the headline causal estimates.

        For a causal_soo run the plan is built here, by code, from the locked
        spec fields and the recorded analysis frame (analysis_engine.plan_spec
        and plan_from_spec), written to engine_plan.json and run as written in
        the sandbox (analysis_engine.py is copied into the run directory beside
        analysis_helpers.py). The engine's estimates become results["estimates"]
        and its E-value the sensitivity headline. The Analyst's values are kept
        for audit under estimates_analyst / estimand_analyst /
        sensitivity.e_value_analyst; numbers.py never lists an *_analyst key,
        so the paper cannot cite them.

        Fail closed: if the engine cannot run (a plan it refuses, a frame that
        is not the recorded one, a sandbox failure), results["estimates"] is
        emptied and the E-value headline cleared, so the run ends on the
        approved primary_analysis_failed fact.

        Reuse: engine_results.json is the run's engine record. A record whose
        fingerprint (plan + frame sha256) matches is applied again without a
        new run, so a re-adoption -- a revision cycle, a display retry,
        results.json rewritten by Analyst code, a resumed run -- restores the
        engine's numbers. A resumed run whose results never had an engine
        record predates the engine and keeps its recorded estimates.
        """
        if not isinstance(results, dict):
            return results
        from src import analysis_engine as engine_mod

        spec = engine_mod.plan_spec(
            getattr(self.ctx, "research_spec", None),
            getattr(self.ctx, "locked_research_spec", None),
        )
        if spec.get("task_type") == engine_mod.PSY_KIND:
            return self._run_psychometric_engine(results, resumed=resumed)
        if spec.get("task_type") != "causal_soo":
            return results
        output_dir = self.ctx.output_dir
        meta_path = os.path.join(output_dir, "analysis_frame.json")
        frame_path = os.path.join(output_dir, "analysis_frame.csv")
        if not (os.path.isfile(meta_path) and os.path.isfile(frame_path)):
            return results
        if resumed and not isinstance(results.get("engine"), dict):
            self._log(
                "Orchestrator",
                "Resume: the checkpointed results predate the analysis engine; their estimates are kept as recorded",
            )
            return results
        engine_path = os.path.join(output_dir, engine_mod.RESULTS_FILE)
        run: Any = {}
        reused = False
        declaration: dict = {}
        try:
            import shutil
            from dataclasses import asdict

            import pandas as pd

            with open(meta_path, encoding="utf-8") as fh:
                meta = json.load(fh)
            frame_sha = engine_mod.file_sha256(frame_path)
            if meta.get("sha256") and frame_sha != meta.get("sha256"):
                raise engine_mod.EngineError(
                    "analysis_frame.csv does not match the sha256 recorded in analysis_frame.json"
                )
            columns = list(pd.read_csv(frame_path, nrows=0).columns)
            plan = engine_mod.plan_from_spec(spec, meta, columns)
            declaration = engine_mod.plan_declaration(spec)
            fingerprint = engine_mod.plan_fingerprint(plan, frame_sha)
            engine = _read_json_object(engine_path)
            if engine.get("status") == "ok" and engine.get("fingerprint") == fingerprint:
                reused = True
            else:
                if os.path.exists(engine_path):
                    os.remove(engine_path)
                with open(os.path.join(output_dir, engine_mod.PLAN_FILE), "w", encoding="utf-8") as fh:
                    json.dump(
                        {"plan": asdict(plan), "frame_sha256": frame_sha, "fingerprint": fingerprint},
                        fh, indent=1,
                    )
                src_dir = os.path.dirname(os.path.abspath(engine_mod.__file__))
                for name in ("analysis_engine.py", "analysis_helpers.py"):
                    shutil.copy2(os.path.join(src_dir, name), os.path.join(output_dir, name))
                run = self._executor.run(code=engine_mod.ENGINE_DRIVER, output_dir=output_dir, timeout_s=3600)
                engine = _read_json_object(engine_path) or {
                    "status": "error", "error": "the engine wrote no " + engine_mod.RESULTS_FILE,
                }
                if engine.get("status") == "ok" and engine.get("fingerprint") != fingerprint:
                    engine = {"status": "error", "error": "the engine record does not carry the plan's fingerprint"}
        except Exception as exc:  # noqa: BLE001 - an engine failure is recorded and fails closed
            engine = {"status": "error", "error": type(exc).__name__ + ": " + str(exc)}
        ok = engine.get("status") == "ok"
        engine_estimates = engine.get("estimates") if ok else None

        # The Analyst's own values, kept for audit. Estimates in hand that are
        # not the engine's were written by Analyst code (a fresh result, or a
        # results.json the Analyst rewrote after an earlier adoption).
        current = results.get("estimates") if isinstance(results.get("estimates"), dict) else {}
        if current and current != engine_estimates:
            results["estimates_analyst"] = copy.deepcopy(current)
            results["estimand_analyst"] = results.get("estimand")
        elif "estimates_analyst" not in results:
            results["estimates_analyst"] = copy.deepcopy(current)
        sensitivity = results.get("sensitivity")
        if not isinstance(sensitivity, dict):
            sensitivity = {} if sensitivity is None else {"analyst_raw": sensitivity}
            results["sensitivity"] = sensitivity
        engine_sensitivity = engine.get("sensitivity") if ok else None
        engine_e: dict = engine_sensitivity if isinstance(engine_sensitivity, dict) else {}
        held = {"e_value_point": sensitivity.get("e_value_point"), "e_value_ci": sensitivity.get("e_value_ci")}
        engine_pair = {"e_value_point": engine_e.get("e_value_point"), "e_value_ci": engine_e.get("e_value_ci")}
        analyst_wrote_it = any(value is not None for value in held.values()) and held != engine_pair
        if analyst_wrote_it or "e_value_analyst" not in sensitivity:
            sensitivity["e_value_analyst"] = held
        # The E-value headline is the engine's or none: an Analyst E-value
        # describes an estimate the paper no longer reports.
        sensitivity["e_value_point"] = engine_e.get("e_value_point")
        sensitivity["e_value_ci"] = engine_e.get("e_value_ci")
        sensitivity["e_value_scale"] = engine_e.get("scale")

        if not ok:
            stderr = str((run or {}).get("stderr") or "")[-2000:] if isinstance(run, dict) else ""
            results["engine"] = {"status": "error", "error": engine.get("error"), "stderr_tail": stderr}
            results["estimates"] = {}
            self._log("Orchestrator", "Analysis engine FAILED (no headline estimate): " + str(engine.get("error")))
            return results
        results["estimates"] = copy.deepcopy(engine_estimates)
        results["estimand"] = engine.get("estimand")
        # Figure data from the engine (WP5): covariate balance and the
        # propensity scores the estimators used. The Analyst's versions are
        # kept for audit under *_analyst, by the rule used for the estimates.
        for key in ("balance_diagnostics", "propensity_scores"):
            engine_value = engine.get(key)
            if not isinstance(engine_value, dict) or not engine_value:
                continue
            analyst_value = results.get(key)
            if (analyst_value is not None and analyst_value != engine_value) or (key + "_analyst") not in results:
                results[key + "_analyst"] = copy.deepcopy(analyst_value)
            results[key] = copy.deepcopy(engine_value)
        results["engine"] = {
            key: engine.get(key)
            for key in ("status", "fingerprint", "plan", "design", "population", "consistency",
                        "method_disagreements", "engine_source_sha256")
        }
        results["engine"]["reused_record"] = reused
        results["engine"]["declaration"] = declaration
        self._log(
            "Orchestrator",
            ("Analysis engine (record reused): " if reused else "Analysis engine: ")
            + ", ".join(sorted(results["estimates"])) + " for the " + str(engine.get("estimand"))
            + "; consistency ok " + str((engine.get("consistency") or {}).get("ok")),
        )
        return results

    def _check_reverse_coding(self, results: Any) -> Any:
        """Phase 1j WP4: a reverse-keyed item must load positively.

        The item file is reversed and checked at the DataEngineer, so a negative
        standardized loading of a reverse-keyed item means the estimation path
        reversed it again (ho_psy_interest r2/r3: -.735/-.786, alpha .053).
        Recorded in results["reverse_coding_check"] and as a warning the Critic
        reads; idempotent.
        """
        if not isinstance(results, dict):
            return results
        spec = getattr(self.ctx, "research_spec", None) or {}
        reverse = list(spec.get("reverse_items") or []) if isinstance(spec, dict) else []
        if not reverse:
            return results
        try:
            from src.analysis_engine import reverse_coding_findings

            findings = reverse_coding_findings(results, reverse)
        except Exception as exc:  # noqa: BLE001 - a check bug never aborts
            self._log("Orchestrator", "reverse-coding check failed: " + str(exc))
            return results
        results["reverse_coding_check"] = {"reverse_items": reverse, "findings": findings, "ok": not findings}
        warnings = results.setdefault("warnings", []) if isinstance(results.get("warnings", []), list) else None
        for finding in findings:
            if warnings is not None and finding["message"] not in warnings:
                warnings.append(finding["message"])
        return results

    def _flag_engine_method_disagreements(self, results: Any) -> Any:
        """Round five: flag every engine method >2 primary SEs from the primary.

        The causal engine records its method disagreements in
        engine_results.json (analysis_engine.method_disagreements); this copies
        the list into results["engine"] and writes one plain-language warning per
        finding into results["warnings"] (the Critic and Writer read them). The
        list is never part of consistency()["ok"], which stays the false-positive
        evidence for the owner's proposal 3. A reused or pre-change engine record
        has no list, so it is computed host-side from results["estimates"] and the
        plan's primary method. Idempotent.
        """
        if not isinstance(results, dict):
            return results
        engine = results.get("engine")
        if not isinstance(engine, dict) or engine.get("status") != "ok":
            return results
        plan = engine.get("plan")
        primary = plan.get("primary") if isinstance(plan, dict) else None
        if not isinstance(primary, str) or not primary:
            return results
        findings = engine.get("method_disagreements")
        if not isinstance(findings, list):
            try:
                from src.analysis_engine import method_disagreements

                estimates = results.get("estimates")
                findings = method_disagreements(
                    estimates if isinstance(estimates, dict) else {}, primary
                )
            except Exception as exc:  # noqa: BLE001 - a check bug never aborts
                self._log(
                    "Orchestrator", "engine method-disagreement check failed: " + str(exc)
                )
                return results
        engine["method_disagreements"] = findings
        warnings = results.setdefault("warnings", []) if isinstance(results.get("warnings", []), list) else None
        for finding in findings:
            if not isinstance(finding, dict):
                continue
            gap = finding.get("standard_errors")
            if isinstance(gap, bool) or not isinstance(gap, (int, float)):
                continue
            message = (
                "Analysis engine: the " + str(finding.get("method"))
                + " estimate differs from the primary " + str(finding.get("primary"))
                + " estimate by " + ("%.1f" % float(gap))
                + " standard errors of the primary estimate (more than the "
                "two-standard-error check); the methods disagree."
            )
            if warnings is not None and message not in warnings:
                warnings.append(message)
        if findings:
            self._log(
                "Orchestrator",
                "Analysis engine: " + str(len(findings))
                + " method(s) differ from the primary by more than two standard errors",
            )
        return results

    def _adopt_computed_prediction_metrics(self, results: Any) -> Any:
        """Round five: the citable per-model AUC/CI/PR-AUC are the calculator's.

        Round-four Part 6 made the metric table and the ROC figure print the AUC,
        CI and PR curve computed from results["test_predictions"], but
        results["all_models"][m] still held the Analyst's recorded values, and
        those are the citable numbers (src/numbers.py walks every numeric leaf),
        so the text and the table could disagree. When the per-model record
        yields computable curves this writes the calculator's auc, auc_ci_lower,
        auc_ci_upper and pr_auc into results["all_models"][m] and keeps the
        Analyst's values under *_analyst keys (the view and numbers.py never cite
        those). A model whose predictions are unusable keeps its recorded numbers
        (the table note names it). Only a row that already carries a top-level
        numeric auc is rewritten, so a nested metrics.auc never becomes a second
        citable number. Without the per-model record nothing changes; idempotent.
        """
        if not isinstance(results, dict):
            return results
        try:
            from src import prediction_curves

            curves = prediction_curves.per_model_curves(results)
        except Exception as exc:  # noqa: BLE001 - a calculator bug never aborts
            self._log(
                "Orchestrator", "per-model test-prediction adoption failed: " + str(exc)
            )
            return results
        if not curves:
            return results
        models = results.get("all_models")
        if not isinstance(models, dict):
            return results
        adopted = 0
        for name, curve in curves.items():
            row = models.get(name)
            if not isinstance(row, dict):
                continue
            current = row.get("auc")
            if isinstance(current, bool) or not isinstance(current, (int, float)):
                continue
            changed = False
            for key in ("auc", "auc_ci_lower", "auc_ci_upper", "pr_auc"):
                value = curve.get(key)
                if isinstance(value, bool) or not isinstance(value, (int, float)):
                    continue
                held = row.get(key)
                if held != value or (key + "_analyst") not in row:
                    row[key + "_analyst"] = copy.deepcopy(held)
                if held != value:
                    row[key] = value
                    changed = True
            if changed:
                adopted += 1
        if adopted:
            self._log(
                "Orchestrator",
                "Per-model test predictions: computed AUC/CI/PR-AUC for " + str(adopted)
                + " model(s); the Analyst's values are kept under *_analyst",
            )
        return results

    def _sync_canonical_after_adoption(self, results: Any) -> Any:
        """Round six: re-derive the canonical keys from all_models after adoption.

        Round five's _sync_best_metric_value kept best_metric_value in step with
        the calculator's AUCs; this step includes it and also replaces the four
        canonical bootstrap-interval keys and canonical_keys, which
        enrich_artifacts derived from the Analyst's numbers before adoption.
        Without it canonical_summary reports CANONICAL_INTERVAL_CONFLICTs, the
        Writer contract turns them into critical findings and the manuscript
        carries an ALTERNATIVE interval. Replaced values stay for audit under
        *_analyst keys, never in alternative_estimates. Idempotent; a no-op when
        no canonical value can be computed.
        """
        if not isinstance(results, dict):
            return results
        try:
            from src.derived_metrics import sync_canonical_after_adoption

            return sync_canonical_after_adoption(results)
        except Exception as exc:  # noqa: BLE001 - a bookkeeping bug never aborts
            self._log(
                "Orchestrator", "canonical-key sync after adoption skipped: " + str(exc)
            )
            return results

    def _adopt_analysis_result(self, result: Any, *, resumed: bool = False) -> Any:
        """Canonicalise, assign and persist one adopted Analyst result.

        Round four (2026-11-07): the primary-estimate check runs here, on the
        adopted result, so every adoption path gets it and an estimate supplied
        by the analysis engine at adoption counts.

        Phase 1j batch 41: the derived-metrics enrichment runs here too, on
        every adoption, before the canonical steps as it did on the first
        analysis (it ran there only, and a later adoption, a revision cycle's
        or a display retry's, replaced the record without it: the confidence
        level's key, the ICC repair). The design constants are set again after
        the canonical steps as a guard only; no recorded run shows a canonical
        step dropping them (the batch's review).
        """
        result = self._enrich_derived_metrics(result)
        result = self._canonicalise_analysis_result(result, resumed=resumed)
        try:
            from src.derived_metrics import ensure_design_constants

            result = ensure_design_constants(result)
        except Exception as exc:  # noqa: BLE001 - enrichment must not abort
            self._log("Orchestrator", f"Design constants not set after adoption: {exc}")
        if isinstance(result, dict):
            out_base = os.path.basename(
                os.path.normpath(str(getattr(self.ctx, "output_dir", "") or ""))
            )
            is_gen = dataset_texts.is_generated(getattr(self.ctx, "dataset_name", None))
            if (
                out_base
                and (re.match(r"^(?:p\d[a-z]?_r\d+_|run_\d)", out_base) or is_gen)
                and ("task_id" in result or is_gen)
            ):
                result["task_id"] = out_base
        self.ctx.results_object = result
        self._persist_results_object()
        self._update_primary_analysis_failed(result)
        return result

    def _enrich_derived_metrics(self, result: Any) -> Any:
        """§2.1.6: the numbers the Writer keeps reaching for are computed from
        the artifacts before the Writer sees them. The ICC is explicitly
        unvalidated when it rests on reconstructed pseudo-schools. Enrichment
        is additive: a missing outcome or cluster file yields a not_computable
        record, never a number. Moved here from the first ANALYZING path in
        Phase 1j batch 41, so that every adoption gets it."""
        if not isinstance(result, dict):
            return result
        try:
            from src.derived_metrics import enrich_artifacts, persist

            is_gen = dataset_texts.is_generated(getattr(self.ctx, "dataset_name", None))
            if is_gen:
                texts = dataset_texts.texts_for_run(self.ctx)
                result, data_report = enrich_artifacts(
                    self.ctx.output_dir,
                    result,
                    self.ctx.data_report or {},
                    cluster_mode=texts.clusters,
                    cluster_id=texts.cluster_id,
                )
            else:
                result, data_report = enrich_artifacts(
                    self.ctx.output_dir,
                    result,
                    self.ctx.data_report or {},
                )
            self.ctx.data_report = data_report
            persist(self.ctx.output_dir, result, data_report)
            icc = (result or {}).get("icc") or {}
            if icc.get("icc") is not None:
                if icc.get("validated") is True:
                    source = icc.get("cluster_source") or "declared clusters"
                    self._log(
                        "Orchestrator",
                        f"ICC computed on {source} "
                        f"({icc.get('icc'):.4f}, {icc.get('n_clusters')} clusters); "
                        "recorded as validated=true",
                    )
                elif not is_gen or icc.get("validated") is False:
                    self._log(
                        "Orchestrator",
                        "ICC computed on reconstructed clusters "
                        f"({icc.get('icc'):.4f}, {icc.get('n_clusters')} clusters); "
                        "recorded as validated=false",
                    )
                else:
                    self._log(
                        "Orchestrator",
                        "ICC present in results "
                        f"({icc.get('icc'):.4f}, {icc.get('n_clusters')} clusters); "
                        f"validated={icc.get('validated')}",
                    )
        except registry_resolver.RunRegistryError:
            raise
        except Exception as exc:  # noqa: BLE001 - enrichment must not abort
            self._log("Orchestrator", f"Derived-metrics enrichment skipped: {exc}")
        return result

    def _update_primary_analysis_failed(self, result: Any) -> None:
        """Record whether the ADOPTED analysis has a primary estimate.

        Moved from the first ANALYZING path (round four, 2026-11-07): the check
        reads the result AFTER _adopt_analysis_result has applied the analysis
        engine's estimates, so a raw Analyst result without one no longer fails
        the run on its own. Its own exception handling is unchanged: a
        compute_decisions error is logged and the recorded value is kept.
        """
        try:
            from src.decisions import compute_decisions

            self.ctx.primary_analysis_failed = not compute_decisions(
                result or {}
            ).get("primary_estimate_present")
        except Exception as exc:  # noqa: BLE001 - keep the recorded value on error
            self._log("Orchestrator", f"Primary-estimate check skipped: {exc}")

    def _primary_estimate_after_adoption(self, result: Any) -> Any:
        """One targeted Analyst retry when the ADOPTED analysis has no estimate.

        Round four (2026-11-07): the retry now runs against the adopted result,
        so it only fires when the analysis really lacks a primary estimate after
        the engine's contribution; its failure message is the recorded one.
        """
        if not getattr(self.ctx, "primary_analysis_failed", False):
            return result
        self._log(
            "Orchestrator",
            "Primary analysis produced no estimate after adoption -> one targeted "
            "Analyst retry",
        )
        retried = self._retry_missing_primary_estimate(result)
        if isinstance(retried, dict) and retried is not result:
            result = self._adopt_analysis_result(retried)
        if getattr(self.ctx, "primary_analysis_failed", False):
            self._log(
                "Orchestrator",
                "Primary analysis produced no estimate after the targeted retry; "
                "the run will not write a manuscript (primary_analysis_failed).",
            )
        return result

    def _declared_primary_status(
        self, result: Any, *, not_yet_adopted: bool = False
    ) -> dict | None:
        """The spec's declared primary analysis against one Analyst result.

        The same check Finalize runs on the finished run
        (release.primary_analysis_status). None when it cannot be evaluated;
        the reason is logged.

        An adopted result has been through the treatment-rule contract, which
        fills declared keys it can derive. A result that is not adopted yet
        has not, so for it the check runs, as Finalize's does, on a copy the
        contract has been applied to. The result itself is not changed.
        """
        try:
            from src.release import primary_analysis_status

            spec = getattr(self.ctx, "research_spec", None)
            if not isinstance(spec, dict):
                spec = {}
            subject = result if isinstance(result, dict) else {}
            if not_yet_adopted and subject:
                subject = copy.deepcopy(subject)
                try:
                    from src.itr_contract import ensure_itr_contract

                    ensure_itr_contract(
                        subject, spec, output_dir=getattr(self.ctx, "output_dir", None)
                    )
                except Exception:  # noqa: BLE001 - the check itself reports the miss
                    pass
            return primary_analysis_status(spec, subject)
        except Exception as exc:  # noqa: BLE001 - a check bug is not the run
            self._log("Orchestrator", "Declared-primary check skipped: " + str(exc))
            return None

    def _declared_primary_retry(
        self,
        result: Any,
        base_instructions: Optional[str] = None,
        *,
        where: str = "ANALYZING",
    ) -> Any:
        """One Analyst retry when an adopted result lacks the declared primary analysis.

        The trial's run 6 (dev round 96, x1mtheff_itr): the Analyst writes its
        whole script again on every revision and is not shown the earlier one.
        Its two revision scripts left out the spec's primary analysis M1. The
        host's primary_estimate_present means "any estimate at all" and stayed
        true, so nothing told the Analyst, a paper was written, and Finalize
        blocked it. Five of 37 recorded 1j runs failed the declared primary
        analysis at Finalize with that field true.

        This runs the declared check after an adoption and, on a miss, asks the
        Analyst once more with the instructions that produced the result plus
        the check's own sentence and the declared keys. It is called once at
        each of three places (after the first analysis, after the display
        retry's adoption, after each revision cycle's adoption), so it never
        loops; the resume adoption and this retry's own adoption are not
        followed by it.

        The retried result is adopted only when it satisfies the declared
        check (and is not an empty analysis in place of a complete one). A
        retry that still lacks the primary analysis cannot release a paper
        either, so it never replaces the result the Critic has read: that
        result is kept and written back to results.json. The retry's script
        has by then rewritten the run folder's other analysis files (figures,
        the helper's record, three CSVs); such a run is one Finalize blocks
        unless a later cycle repairs it. Whatever happens is logged.

        When the any-estimate flag is set this does nothing: at the first
        analysis the older retry has already run, and in a revision cycle the
        run writes no manuscript, as before.
        """
        if getattr(self.ctx, "primary_analysis_failed", False):
            return result
        status = self._declared_primary_status(result)
        if (
            not isinstance(status, dict)
            or not status.get("declared")
            or not status.get("failed")
        ):
            return result
        detail = str(status.get("detail") or "the declared primary analysis failed")
        self._log(
            "Orchestrator",
            "Declared primary analysis failed after "
            + where
            + ": "
            + detail[:400]
            + " -> one targeted Analyst retry",
        )
        instructions = _declared_primary_retry_instructions(status, base_instructions)
        try:
            retried = self.analyst.run(revision_instructions=instructions)
        except Exception as error:  # noqa: BLE001 - keep the adopted result
            self._log(
                "Orchestrator",
                "Declared-primary retry after " + where + " raised ("
                + type(error).__name__ + ": " + str(error)[:200]
                + "); the adopted result is kept",
            )
            self._persist_results_object()
            return result
        if not isinstance(retried, dict):
            self._log(
                "Orchestrator",
                "Declared-primary retry after " + where
                + " returned no result; the adopted result is kept",
            )
            self._persist_results_object()
            return result
        from src.decisions import analysis_result_is_complete

        if not (
            analysis_result_is_complete(retried)
            or not analysis_result_is_complete(result)
        ):
            self._log(
                "Orchestrator",
                "Declared-primary retry after " + where + " rejected: it would "
                "replace a complete analysis with an empty one",
            )
            self._persist_results_object()
            return result
        candidate = self._declared_primary_status(retried, not_yet_adopted=True)
        if not isinstance(candidate, dict) or candidate.get("failed"):
            self._log(
                "Orchestrator",
                "Declared primary analysis still failed after the targeted retry ("
                + where + "): "
                + str((candidate or {}).get("detail") or "the check could not run")[:400]
                + "; the adopted result is kept and Finalize will block the release",
            )
            self._persist_results_object()
            return result
        result = self._adopt_analysis_result(retried)
        after = self._declared_primary_status(result)
        if isinstance(after, dict) and not after.get("failed"):
            self._log(
                "Orchestrator",
                "Declared primary analysis present after the targeted retry ("
                + where + ")",
            )
        else:
            self._log(
                "Orchestrator",
                "Declared primary analysis failed again once the retried result "
                "was adopted (" + where + "): "
                + str((after or {}).get("detail") or "the check could not run")[:400]
                + "; Finalize will block the release",
            )
        return result

    def _persist_results_object(self) -> None:
        """Write ctx.results_object back to results.json (canonical shape)."""
        path = os.path.join(self.ctx.output_dir, "results.json")
        try:
            tmp = path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as fh:
                json.dump(self.ctx.results_object or {}, fh, indent=2, default=str)
            os.replace(tmp, path)
        except OSError as exc:  # noqa: BLE001 - a failed write is logged
            self._log(
                "Orchestrator",
                "Could not persist canonical results.json: " + str(exc),
            )

    def _run_revising(self) -> None:
        self._log("Orchestrator", f"Starting REVISING stage (cycle {self.ctx.revision_cycle})")
        try:
            self._execute_revisions()
            self._generate_missing_required_displays()
            self.ctx.completed_stages.append("REVISING")
            self.ctx.current_state = PipelineState.CRITIQUING
            self._log("Orchestrator", "REVISING stage complete → back to CRITIQUING")
            self._save_checkpoint()
            self._check_cost()
        except _StageAbort as exc:
            # Phase 1i round-2: a deterministic contract abort in a revision
            # cycle is a terminal classification, not a revision failure to
            # paper over. Writing a manuscript from the stale analysis (the
            # x1mtheff_itr round-2 shape) reports a paper whose primary
            # estimate is null.
            self._log(
                "Orchestrator",
                "REVISING aborted by a deterministic guard: " + str(exc),
            )
            if isinstance(exc, _HostCheckAbort):
                # The trial of 2026-11-18: a check of the host's own could not
                # run. Its reason is already the run's terminal reason, in the
                # host's words; it is not booked as the data breaking a
                # contract.
                self.ctx.terminal_reason = str(exc)
            else:
                self.ctx.terminal_reason = "data_contract_abort: " + str(exc)
            self.ctx.errors.append("REVISING aborted: " + str(exc))
            self.ctx.current_state = PipelineState.ABORTED
            self._save_checkpoint()
        except Exception as e:
            # Revision failure is non-fatal: fall back to WRITING with UNVERIFIED flag
            # rather than aborting and discarding the existing analysis results.
            self._log("Orchestrator", f"REVISING failed ({e}); falling back to WRITING (UNVERIFIED)")
            # The trial of 2026-11-18: said in the fixed words as well. Any
            # error of a revision cycle that is no stage abort ends here, an
            # error of a host check outside the causal part among them.
            self._note_swallowed_error("the revision cycle", e)
            if self.ctx.review_report is None:
                self.ctx.review_report = {}
            self.ctx.review_report["unverified"] = True
            self.ctx.errors.append(f"REVISING failed: {e}")
            self.ctx.current_state = PipelineState.WRITING
            self._save_checkpoint()

    def _host_treatment_facts(self) -> Optional[dict]:
        """The host's count of who has a treatment value (data_manifest.json), or None."""
        path = os.path.join(self.ctx.output_dir, "data_manifest.json")
        try:
            with open(path, encoding="utf-8") as handle:
                manifest = json.load(handle)
        except (OSError, ValueError):
            return None
        facts = manifest.get("treatment_facts") if isinstance(manifest, dict) else None
        return facts if isinstance(facts, dict) else None

    def _attach_participant_flow(self) -> None:
        """Phase 1e section 6.2: one keyed participant-flow record per run.

        Every n the manuscript prints must be a participant_flow key (the
        Writer contract states this). The record is built from the run's own
        data_report/results before the Writer runs, and persisted to
        results.json so numbers.tex, the Writer and finalize all see the same
        keys. A build failure is recorded, never fatal: an absent flow is a
        section-8 criterion failure, not a reason to lose the paper.
        """
        results = self.ctx.results_object
        if not isinstance(results, dict):
            return
        if isinstance(results.get("participant_flow"), dict):
            return
        try:
            from src.participant_flow import build_participant_flow

            flow = build_participant_flow(
                self.ctx.data_report,
                results,
                spec=self.ctx.research_spec,
                host_treatment_facts=self._host_treatment_facts(),
            )
            if not isinstance(flow, dict):
                return
            results["participant_flow"] = flow
            path = os.path.join(self.ctx.output_dir, "results.json")
            if os.path.exists(path):
                tmp = path + ".tmp"
                with open(tmp, "w", encoding="utf-8") as fh:
                    json.dump(results, fh, indent=2, default=str)
                os.replace(tmp, path)
            self._log(
                "Orchestrator",
                "Participant flow attached: "
                + ", ".join(
                    key + "=" + str(flow.get("keys", {}).get(key))
                    for key in ("extract_n", "outcome_observed_n", "evaluated_n")
                    if flow.get("keys", {}).get(key) is not None
                ),
            )
        except Exception as exc:  # noqa: BLE001 - recorded, never fatal
            self.ctx.errors.append(
                "participant flow could not be built: " + type(exc).__name__ + ": " + str(exc)
            )
            self._log("Orchestrator", "WARNING: participant flow unavailable: " + str(exc))

    def _run_v7_prewrite_compilers(self) -> None:
        """V7 M2: Display-First Subgraph + Epistemic Compiler (delegated to ``src.stages.v7_hooks``)."""
        from src.stages.v7_hooks import run_stage5_prewrite_compilers_hook

        run_stage5_prewrite_compilers_hook(
            ctx=self.ctx,
            config=getattr(self, "config", None),
            log_fn=lambda msg: self._log("Orchestrator", msg),
        )

    def _run_writing(self) -> None:
        self._attach_participant_flow()
        if "WRITING" in self.ctx.completed_stages:
            rg_enabled = self.config.get("review_gate", {}).get("enabled", False)
            if rg_enabled and "REVIEWING" not in self.ctx.completed_stages:
                self.ctx.current_state = PipelineState.REVIEWING
            else:
                self.ctx.current_state = PipelineState.VERIFYING
            return
        self._log("Orchestrator", "Starting WRITING stage")
        # Recomputed here rather than trusting the flag set at ANALYZING: a
        # revision cycle re-runs the Analyst without going through
        # _run_analyzing, so a stale True would refuse to write a paper whose
        # analysis did succeed on the second attempt.
        try:
            from src.decisions import compute_decisions

            self.ctx.primary_analysis_failed = not compute_decisions(
                self.ctx.results_object or {}
            ).get("primary_estimate_present")
        except Exception:  # noqa: BLE001 - keep the recorded value on error
            pass
        if getattr(self.ctx, "primary_analysis_failed", False):
            # §4: no manuscript from a failed analysis. The evidence a human
            # needs is written beside where the paper would have been.
            from src.review_packet import write_unresolved_issues

            status = {
                "released": False,
                "reason": (
                    "primary_analysis_failed: the analysis produced no "
                    "estimate for the primary estimand"
                ),
                "release": {
                    "signals": [
                        {
                            "code": "primary_analysis_failed",
                            "text": "no estimate for the primary estimand",
                        }
                    ]
                },
            }
            try:
                write_unresolved_issues(
                    self.ctx.output_dir,
                    review_report=self.ctx.review_report,
                    status=status,
                    run_dir=self.ctx.output_dir,
                )
            except Exception as exc:  # noqa: BLE001
                self._log("Orchestrator", f"Could not write unresolved_issues.md: {exc}")
            self.ctx.current_state = PipelineState.INCOMPLETE
            self.ctx.terminal_reason = (
                "primary_analysis_failed: the analysis produced no estimate for "
                "the primary estimand, so WRITING was skipped and no manuscript "
                "was written"
            )
            self._log(
                "Orchestrator",
                "WRITING skipped: no primary estimate. No manuscript is "
                "written; unresolved_issues.md records why.",
            )
            return
        try:
            # V7 M2: Display-First Subgraph & Deterministic Epistemic Compiler
            # run BEFORE OutlineAgent and Writer so frozen display schemas and
            # section-scoped Claim Cards exist before any prose is drafted.
            self._run_v7_prewrite_compilers()

            # Phase 1: generate outline if outline_first is enabled
            outline = None
            if self.config.get("writer", {}).get("outline_first", True):
                self._log("Orchestrator", "Running OutlineAgent (outline-first mode)")
                try:
                    from src.agents.outline_agent import OutlineAgent

                    agent_kwargs = dict(
                        executor=self._executor,
                        task_template=self.task_template,
                        dataset_adapter=self.dataset_adapter,
                    )
                    outline_agent = OutlineAgent(
                        self.ctx, "outline_agent", self.config, **agent_kwargs
                    )
                    self._inject_skills(outline_agent, "OutlineAgent")
                    outline = outline_agent.run()
                    self.ctx.paper_outline = outline
                    self._log("Orchestrator", "OutlineAgent complete")
                except Exception as e:
                    # Non-fatal, but NOT invisible. This branch used to
                    # leave one log line and nothing else, and a config
                    # pointing the outline stage at a retired model id
                    # (`deepseek-v4-flash`, which the API stopped serving)
                    # therefore degraded ten shipped configs to the v1
                    # placeholder-filling template path with no record
                    # anywhere that the outline-first design had not run.
                    # A degradation the run does not disclose is the D7
                    # defect this project writes papers about.
                    self._log(
                        "Orchestrator",
                        f"OutlineAgent failed (non-fatal, falling back to v1): {e}",
                    )
                    self.ctx.errors.append(
                        f"OutlineAgent failed; paper written via the v1 "
                        f"template path instead of outline-first: {e}"
                    )
                    outline = None

            # Arc P3: top the reference list back up to the venue norm.
            # The ProblemFormulator retrieves ~100 papers and persists
            # only the 8-12 it selected, which is why manuscripts carried
            # 4-26 references against venue norms of 15 (EDM) / 47 (JLA) /
            # 54 (JEDM). Pure set arithmetic over already-retrieved
            # records: no new search, no LLM call, no network.
            self._expand_literature_for_depth()

            # Phase 2: generate prose
            self._inject_skills(self.writer, "Writer")
            result = self.writer.run(outline=outline)
            self.ctx.paper_text = result if isinstance(result, str) else result.get("paper_text", "")

            # Escape, compile, repair, recompile (Phase 1b §3). The plain
            # compile reported its errors and shipped the PDF anyway; six
            # "Missing $ inserted" errors left the rest of each paragraph set
            # as math and running off the page.
            self._log(
                "Orchestrator",
                "Compiling paper.tex (escape → pdflatex → biber → repair loop)",
            )
            from src.latex_repair import compile_and_repair, writer_stage_record

            def _model_latex_fix(errors, current_tex):
                listing = "\n".join(
                    f"- line {e.get('line')}: {e.get('message')} | "
                    f"{e.get('context', '')[:120]}"
                    for e in errors[:8]
                )
                prompt = (
                    "The LaTeX document below fails to compile. Fix ONLY the "
                    "reported lines and return the complete corrected document, "
                    "nothing else.\n\nErrors:\n"
                    + listing
                    + "\n\nDocument:\n"
                    + current_tex
                )
                try:
                    # The repair returns the COMPLETE document; at 16000 a
                    # long manuscript's repair was truncated and (correctly)
                    # blocked the run as truncated_output_used. The ceiling
                    # follows the Writer's own budget.
                    response = self.writer._call_llm_recovering(
                        prompt,
                        max_tokens=max(
                            24576, int(getattr(self.writer, "max_tokens", 0) or 0)
                        ),
                    )
                    fixed = self.writer._extract_latex(response)
                except Exception as exc:  # noqa: BLE001 - a repair is best effort
                    self._log("Orchestrator", f"LaTeX model repair failed: {exc}")
                    return None
                return fixed if "\\documentclass" in (fixed or "") else None

            registry_variables: list[str] = self._writer_stage_registry_variables()

            # Phase 1j batch 41: the displays the assembler will place in
            # finalize (placeholders in the text, displays the spec requires)
            # have no label yet; a sentence citing one is kept, not deleted.
            from src.latex_repair import planned_display_labels, writer_stage_reference_view

            writer_tex = ""
            try:
                with open(os.path.join(self.ctx.output_dir, "paper.tex"), encoding="utf-8") as handle:
                    writer_tex = handle.read()
            except OSError:
                writer_tex = ""
            repair = compile_and_repair(
                self.ctx.output_dir,
                model_fixer=_model_latex_fix,
                variables=registry_variables,
                log_fn=lambda message: self._log("Orchestrator", message),
                pending_display_labels=tuple(
                    planned_display_labels(
                        writer_tex,
                        self.ctx.research_spec or {},
                        results=self.ctx.results_object,
                    )
                ),
            )
            try:
                with open(os.path.join(self.ctx.output_dir, "paper.tex"), encoding="utf-8") as handle:
                    writer_tex = handle.read()
            except OSError:
                pass
            references = writer_stage_reference_view(repair, writer_tex)
            if references["pending"]:
                self._log(
                    "Orchestrator",
                    "Refs to displays the assembler will place, kept: "
                    + ", ".join(references["pending"]),
                )
            self.ctx.latex_repair = repair.to_dict()
            # finalize's compile replaces latex_repair; what this compile left
            # is kept under its own name, with the text of its errors.
            self.ctx.writer_stage_latex = writer_stage_record(repair)
            if isinstance(self.ctx.writer_stage_latex, dict):
                # Batch 41 (its review): the refs kept for the assembler are
                # recorded with the stage, not only in a log line.
                self.ctx.writer_stage_latex["pending_display_refs"] = list(references["pending"])
                self.ctx.writer_stage_latex["pdf_integrity_only_pending_refs"] = bool(
                    references["integrity_only_pending"]
                )
            self.ctx.pdf_integrity = repair.pdf_integrity
            for item in getattr(repair, "deleted_refs", []) or []:
                item.setdefault("section", "compile")
                self.ctx.deleted_sentences.append(item)
            # Phase 1j batch 35: a sentence the jargon pass removed whole.
            for item in getattr(repair, "deleted_echoes", []) or []:
                item.setdefault("section", "compile")
                self.ctx.deleted_sentences.append(item)
            if repair.errors_after:
                self.ctx.errors.append(
                    f"LaTeX errors after repair: {repair.errors_after} "
                    f"({repair.errors_before} before)"
                )
                for kept in self.ctx.writer_stage_latex["remaining"]:
                    self._log(
                        "Orchestrator",
                        "LaTeX error after the Writer stage, line "
                        + str(kept.get("line")) + ": " + str(kept.get("message")),
                    )
            else:
                self._log(
                    "Orchestrator",
                    "LaTeX compilation succeeded → paper.pdf written",
                )
            # Batch 41: a ref to a display the assembler will place is not an
            # error here; every other unresolved ref or citation still is.
            if references["unresolved"] or repair.unresolved_citations:
                self.ctx.errors.append(
                    "Unresolved references/citations after compile: "
                    f"{references['unresolved'] + repair.unresolved_citations}"
                )
            if references["integrity_only_pending"]:
                self._log(
                    "Orchestrator",
                    "PDF integrity at the Writer stage: its '??' and undefined "
                    "references are only refs to displays the assembler will place",
                )
            elif repair.pdf_integrity and not repair.pdf_integrity.get("ok", True):
                self.ctx.errors.append(
                    "PDF integrity check failed: "
                    f"{repair.pdf_integrity.get('raw_key_occurrences', 0)} raw "
                    "key string(s), "
                    f"{repair.pdf_integrity.get('placeholder_refs', 0)} '??', "
                    f"{len(repair.pdf_integrity.get('unknown_number_key', []))} "
                    "unknown-number-key message(s)"
                )
                self._log(
                    "Orchestrator",
                    "PDF integrity check FAILED — see pdf_integrity in "
                    "latex_repair.json",
                )

            self.ctx.completed_stages.append("WRITING")

            # Transition to REVIEWING if the review gate is enabled, else
            # straight to VERIFYING. Neither branch ends the run: VERIFYING
            # is what decides between COMPLETED and INCOMPLETE.
            rg_enabled = self.config.get("review_gate", {}).get("enabled", False)
            if rg_enabled:
                self.ctx.current_state = PipelineState.REVIEWING
                self._log("Orchestrator", "WRITING stage complete → REVIEWING")
            else:
                self.ctx.current_state = PipelineState.VERIFYING
                self._log("Orchestrator", "WRITING stage complete → VERIFYING")
            self._save_checkpoint()
            self._check_cost()
            if not rg_enabled:
                self._update_findings_memory()
        except Exception as e:
            self._abort(f"WRITING failed: {e}")

    def _writer_stage_registry_variables(self) -> list[str]:
        """The registry's variable names for the Writer-stage LaTeX repair.

        Moved out of _run_writing unchanged (Phase 1j batch 54a, rule 4 after
        its diff review), so that its handler can be tested: a missing or
        unreadable registry gives no names, as before, and a refused run
        registry is never swallowed.
        """
        registry_variables: list[str] = []
        try:
            registry = self.data_engineer.load_registry() or {}
            for entry in (registry.get("variables") or []):
                name = entry.get("name") if isinstance(entry, dict) else None
                if name:
                    registry_variables.append(str(name))
        except registry_resolver.RunRegistryError:
            raise
        except Exception:  # noqa: BLE001 - a missing registry is not fatal here
            registry_variables = []
        return registry_variables

    def _expand_literature_for_depth(self) -> None:
        """Arc P3: widen literature_context.papers toward the venue norm.

        Non-fatal by construction — a failure here must never cost the
        run its paper, so any problem degrades to the original selection.
        """
        try:
            # NOTE: composition_age_profile comes from src.citations, NOT
            # src.manuscript_linter — the linter's venue_age_profile returns
            # a 3-tuple and would raise here.
            from src.citations import (
                composition_age_profile,
                venue_citation_target,
            )
            from src.literature_quality import (
                expand_literature_for_depth_within_filtered_pool,
                filtered_literature_pool,
            )

            lit = self.ctx.literature_context or {}
            selected = lit.get("papers") or []
            # Phase 1e section 5.2: the citation-depth top-up draws ONLY from
            # the relevance-filtered pool. The old raw retrieved pool shipped
            # 38 off-domain references in Phase 1d; with this patch the top-up
            # cannot add a dropped item by construction.
            pool = filtered_literature_pool(self.ctx)
            venue = self.config.get("review_gate", {}).get("venue")
            target = venue_citation_target(venue)
            if not target or not pool:
                self._log(
                    "Orchestrator",
                    f"Citation depth: no expansion (venue={venue}, "
                    f"target={target}, pool={len(pool)}, "
                    f"selected={len(selected)})",
                )
                return
            # Arc P5: compose across age bins rather than appending in the
            # pool's year-descending order. Without `profile=` the append
            # path returns the newest N, which is how a manuscript ended up
            # citing nothing published before 2024 while the citation COUNT
            # metric read green — and the linter now errors on exactly that.
            depth_stats: dict[str, Any] = {}
            expanded = expand_literature_for_depth_within_filtered_pool(
                self.ctx,
                target,
                profile=composition_age_profile(venue),
                now_year=datetime.utcnow().year,
                stats=depth_stats,
            )
            if depth_stats.get("pool_source"):
                self._log(
                    "Orchestrator",
                    f"Citation depth pool source: {depth_stats['pool_source']}",
                )
            if len(expanded) <= len(selected):
                self._log(
                    "Orchestrator",
                    f"Citation depth: pool exhausted at {len(expanded)} "
                    f"papers (target {target} for {venue})",
                )
            achieved = depth_stats.get("achieved") or {}
            if achieved:
                self._log(
                    "Orchestrator",
                    "Citation recency composition: "
                    + ", ".join(f"{b}={achieved.get(b, 0)}" for b in achieved)
                    + (f" (degraded signals: {depth_stats['degraded']})"
                       if depth_stats.get("degraded") else ""),
                )
                try:
                    path = os.path.join(
                        self.ctx.output_dir, "citation_depth_report.json"
                    )
                    with open(path, "w", encoding="utf-8") as f:
                        json.dump(depth_stats, f, indent=2, default=str)
                except OSError:
                    pass
            self.ctx.literature_context = {**lit, "papers": expanded}
            self._log(
                "Orchestrator",
                f"Citation depth: {len(selected)} selected + pool of "
                f"{len(pool)} -> {len(expanded)} available references "
                f"(target {target} for {venue})",
            )
            path = os.path.join(
                self.ctx.output_dir, "literature_context_expanded.json"
            )
            with open(path, "w", encoding="utf-8") as f:
                json.dump(self.ctx.literature_context, f, indent=2)
        except Exception as exc:  # noqa: BLE001
            self._log(
                "Orchestrator",
                f"Citation depth expansion failed (non-fatal): {exc}",
            )

    def _run_reviewing(self) -> None:
        if "REVIEWING" in self.ctx.completed_stages:
            self.ctx.current_state = PipelineState.VERIFYING
            return
        self._log("Orchestrator", "Starting REVIEWING stage (LSAR quality gate)")
        try:
            gate = ReviewGate(
                config=self.config,
                output_dir=Path(self.ctx.output_dir),
                log_fn=self._log,
                run_guard=getattr(self.ctx, "run_guard", None),
            )
            summary = gate.run_gate()
            self.ctx.review_gate_result = summary

            # Log summary
            self._log(
                "Orchestrator",
                f"LSAR review gate: passed={summary['passed']}, "
                f"cycles={summary['cycles_used']}, "
                f"score={summary['final_score']:.2f}, "
                f"rec={summary['final_recommendation']}",
            )
        except Exception as e:
            self._log("Orchestrator", f"REVIEWING failed (non-fatal): {e}")
            self.ctx.review_gate_result = {
                "error": str(e),
                "passed": False,
                "cycles_used": 0,
            }

        # The gate records a verdict; VERIFYING is what decides whether
        # the run is releasable. Proceeding unconditionally here is fine
        # now -- it was not, when COMPLETED was the next state and
        # nothing anywhere read summary["passed"].
        self.ctx.completed_stages.append("REVIEWING")
        self.ctx.current_state = PipelineState.VERIFYING
        self._log("Orchestrator", "REVIEWING stage complete → VERIFYING")
        self._save_checkpoint()
        self._check_cost()
        self._update_findings_memory()

    # ------------------------------------------------------------------
    # In-pipeline finalize — the released PDF is this run's own output
    # ------------------------------------------------------------------

    def _run_finalize(self) -> dict:
        """Run src.finalize once for this VERIFYING attempt.

        Phase 1d section 3: the re-render, the reference verification with
        its sentence-rewrite rule, the deterministic checks and the release
        compile all happen INSIDE the pipeline, before the invariant
        battery. Idempotent by construction (each step regenerates from the
        run's own artifacts), checkpoint-safe (finalize mutates no context
        state), and never fatal: a finalize that cannot complete becomes the
        finalize_error release signal instead of an exception.
        """
        try:
            from src.finalize import finalize_manuscript

            return finalize_manuscript(
                self.ctx,
                self.config,
                lambda message: self._log("Finalize", message),
            )
        except Exception as exc:  # noqa: BLE001 - a signal, not a crash
            self._log("Orchestrator", f"Finalize failed: {exc}")
            return {
                "ran": False,
                "why": "finalize raised",
                "error": f"{type(exc).__name__}: {exc}",
                "compile": {},
                "pdf_integrity": {},
                "fail_closed": {},
                "references": {},
                "checks": {},
                "prose_decimals": {},
            }

    def _release_latex_error_count(self, finalize_result: dict | None) -> int:
        """The LaTeX error count of the LAST compile (Phase 1h section 3 / J21).

        compile.repair is the pre-fallback repair record; a successful diagnosed
        compile fallback updates compile.errors_after, not repair. Reading the
        wrong one made a recovered paper still block on latex_errors_after_repair.
        """
        result = finalize_result if isinstance(finalize_result, dict) else {}
        compiled = result.get("compile")
        if isinstance(compiled, dict) and compiled:
            try:
                return int(compiled.get("errors_after") or 0)
            except (TypeError, ValueError):
                return 0
        ctx = getattr(self, "ctx", None)
        repair = getattr(ctx, "latex_repair", None)
        if isinstance(repair, dict):
            try:
                return int(repair.get("errors_after") or 0)
            except (TypeError, ValueError):
                return 0
        return 0

    def _generate_missing_required_displays(self) -> None:
        """Phase 1h section 3 (J7/H20): host-build required figures after ANALYZING.

        The Analyst's generated plot calls can fail on a data-shaped reason
        (the 1g ho_psy_interest cell's item-label refusal killed two required
        figures). figure_contract.generate_missing_displays rebuilds a required
        figure from the run's own results.json through the same plot helpers,
        with registry labels, and writes a recorded sidecar; it skips a display
        only when a recorded sidecar AND its graphic already exist. This runs
        once after ANALYZING and before the Critic/Writer see the paper, and
        the outcome is recorded in run_status.json.
        """
        try:
            from src.figure_contract import generate_missing_displays

            spec = (
                getattr(self.ctx, "research_spec", None)
                or getattr(self.ctx, "locked_research_spec", None)
                or {}
            )
            results = getattr(self.ctx, "results_object", None) or {}
            if not isinstance(spec, dict) or not spec or not isinstance(results, dict) or not results:
                self.ctx.display_generation = {
                    "ran": False,
                    "why": "no locked/research spec or no results to build from",
                }
                return
            outcomes = generate_missing_displays(
                spec, results, self.ctx.output_dir
            )
            outcomes = outcomes if isinstance(outcomes, list) else []
            generated = [item for item in outcomes if isinstance(item, dict) and item.get("generated")]
            self.ctx.display_generation = {
                "ran": True,
                "outcomes": outcomes,
                "n_generated": len(generated),
                "generated_ids": [str(item.get("id")) for item in generated],
            }
            # Batch 65 (B65-6 / R5-a / S2): sync figures_generated, figures_metadata,
            # superseded plot-helper failure warnings, and validation_passed onto
            # results.json whenever required/appendix displays exist on disk with
            # recorded sidecars (including reused engine records in REVISING).
            from src.figure_contract import (
                appendix_displays_for,
                required_displays_for,
                sidecar_filename,
            )

            seen_fig_ids: set[str] = set()
            fig_entries: list[dict] = []
            for entry in list(required_displays_for(spec)) + [
                dict(a_ent, required=False) for a_ent in appendix_displays_for(spec) if isinstance(a_ent, dict)
            ]:
                if isinstance(entry, dict) and entry.get("kind") == "figure" and entry.get("id"):
                    fid_s = str(entry["id"])
                    if fid_s not in seen_fig_ids:
                        seen_fig_ids.add(fid_s)
                        fig_entries.append(entry)
            not_est_stems: set[str] = set()
            try:
                from src.itr_contract import contract_not_estimable as _cne_orch

                not_est_stems = {str(k) for k in _cne_orch(results)}
            except Exception:  # noqa: BLE001
                not_est_stems = set()
            present_pdfs: list[str] = []
            present_sidecars: list[dict] = []
            present_helpers: set[str] = set()
            all_required_present = True
            for entry in fig_entries:
                did = str(entry["id"])
                pdf_name = did + ".pdf"
                pdf_path = os.path.join(self.ctx.output_dir, pdf_name)
                sc_path = os.path.join(self.ctx.output_dir, sidecar_filename(pdf_name))
                sc_obj = _read_json_object(sc_path) if os.path.isfile(sc_path) else {}
                has_valid_fig = (
                    os.path.isfile(pdf_path)
                    and isinstance(sc_obj, dict)
                    and bool(sc_obj.get("recorded"))
                )
                if has_valid_fig:
                    present_pdfs.append(pdf_name)
                    present_sidecars.append(sc_obj)
                    hlp = str(entry.get("helper") or "").strip()
                    if hlp:
                        present_helpers.add(hlp)
                elif bool(entry.get("required", True)) and did not in not_est_stems:
                    all_required_present = False
            ne_changed = False
            if not_est_stems:
                if isinstance(results.get("figures_generated"), list):
                    cleaned_fg = [
                        f
                        for f in results["figures_generated"]
                        if not (
                            isinstance(f, str)
                            and os.path.splitext(os.path.basename(f))[0] in not_est_stems
                        )
                    ]
                    if cleaned_fg != results["figures_generated"]:
                        results["figures_generated"] = cleaned_fg
                        ne_changed = True
                if isinstance(results.get("figures_metadata"), list):
                    cleaned_meta = [
                        m
                        for m in results["figures_metadata"]
                        if not (
                            isinstance(m, dict)
                            and any(
                                os.path.splitext(os.path.basename(str(m.get(fld) or "")))[0]
                                in not_est_stems
                                for fld in ("file", "filename", "id", "figure_id")
                                if m.get(fld)
                            )
                        )
                    ]
                    if cleaned_meta != results["figures_metadata"]:
                        results["figures_metadata"] = cleaned_meta
                        ne_changed = True
                if ne_changed and not present_pdfs:
                    self._persist_results_object()
            if present_pdfs:
                results_changed = ne_changed
                cur_fg = list(results.get("figures_generated") or []) if isinstance(results.get("figures_generated"), list) else []
                for pdf_nm in present_pdfs:
                    if pdf_nm not in cur_fg:
                        cur_fg.append(pdf_nm)
                        results_changed = True
                if results.get("figures_generated") != cur_fg:
                    results["figures_generated"] = cur_fg
                    results_changed = True
                cur_meta = results.get("figures_metadata")
                if not isinstance(cur_meta, list) or not cur_meta:
                    results["figures_metadata"] = present_sidecars
                    results_changed = True
                elif dataset_texts.is_generated(
                    getattr(self.ctx, "dataset_name", None) or spec.get("dataset")
                ):
                    # Batch 66 (O4): an Analyst stub keyed only by "file" is the
                    # same figure as the host plot_helpers record ("file" + "id");
                    # replace the stub in place instead of appending a duplicate.
                    def _fig_keys(m_rec: dict) -> set[str]:
                        keys: set[str] = set()
                        for fld in ("file", "filename"):
                            val = str(m_rec.get(fld) or "").strip()
                            if val:
                                keys.add(os.path.basename(val))
                        for fld in ("id", "figure_id"):
                            val = str(m_rec.get(fld) or "").strip()
                            if val:
                                base_v = os.path.basename(val)
                                keys.add(
                                    base_v if base_v.lower().endswith(".pdf") else base_v + ".pdf"
                                )
                        return keys

                    merged_meta = list(cur_meta)
                    for sc_item in present_sidecars:
                        sc_keys = _fig_keys(sc_item)
                        match_i = next(
                            (
                                i_m
                                for i_m, m_rec in enumerate(merged_meta)
                                if isinstance(m_rec, dict) and _fig_keys(m_rec) & sc_keys
                            ),
                            None,
                        )
                        if match_i is None:
                            merged_meta.append(sc_item)
                            results_changed = True
                            continue
                        old_rec = merged_meta[match_i]
                        if not old_rec.get("recorded") and not old_rec.get("schema_version"):
                            merged_meta[match_i] = sc_item
                            results_changed = True
                    if results_changed:
                        results["figures_metadata"] = merged_meta
                else:
                    existing_meta_keys = {
                        str(m.get("filename") or m.get("figure_id") or m.get("id") or "")
                        for m in cur_meta
                        if isinstance(m, dict)
                    }
                    existing_meta_ids = {
                        str(m.get("figure_id") or m.get("id") or "")
                        for m in cur_meta
                        if isinstance(m, dict)
                    }
                    merged_meta = list(cur_meta)
                    for sc_item in present_sidecars:
                        sc_fn = str(sc_item.get("filename") or "")
                        sc_id = str(sc_item.get("figure_id") or sc_item.get("id") or "")
                        if (sc_fn and sc_fn in existing_meta_keys) or (sc_id and sc_id in existing_meta_ids):
                            continue
                        merged_meta.append(sc_item)
                        results_changed = True
                    if results_changed:
                        results["figures_metadata"] = merged_meta
                cur_warns = results.get("warnings")
                if isinstance(cur_warns, list) and cur_warns:
                    cleaned_warns = [
                        w
                        for w in cur_warns
                        if not (
                            isinstance(w, str)
                            and (
                                w.strip() in ("No figures generated.", "No figures were generated.")
                                or any(
                                    w.strip().startswith(hlp + " failed:")
                                    or (hlp + "(" in w and "missing" in w and "keyword-only" in w)
                                    for hlp in present_helpers
                                )
                            )
                        )
                    ]
                    if cleaned_warns != cur_warns:
                        results["warnings"] = cleaned_warns
                        results_changed = True
                eng = results.get("engine")
                if (
                    results.get("validation_passed") is False
                    and all_required_present
                    and isinstance(eng, dict)
                    and eng.get("status") == "ok"
                    and not results.get("errors")
                ):
                    results["validation_passed"] = True
                    results_changed = True
                if results_changed:
                    self._persist_results_object()
            if generated:
                self._log(
                    "Orchestrator",
                    "Host-built " + str(len(generated)) + " missing required figure(s) after ANALYZING: "
                    + ", ".join(str(item.get("id")) for item in generated),
                )
        except Exception as exc:  # noqa: BLE001 - generating displays never loses the run
            self.ctx.display_generation = {
                "ran": False,
                "error": type(exc).__name__ + ": " + str(exc),
            }
            self._log(
                "Orchestrator",
                "Missing-display generation skipped: " + type(exc).__name__ + ": " + str(exc),
            )

    def _analysis_status_record(self, finalize_result: dict | None) -> dict:
        """run_status.analysis: what the primary analysis actually did (J1).

        Reads finalize's spec-level primary-analysis check (method id + the
        spec's primary key paths). The writer-stage boolean is used only when
        finalize produced no record, so an old or aborted run still reports
        something; no reader has to infer the outcome from the word "primary".
        """
        result = finalize_result if isinstance(finalize_result, dict) else {}
        checks = result.get("checks") if isinstance(result.get("checks"), dict) else {}
        primary = checks.get("primary_analysis") if isinstance(checks, dict) else None
        if isinstance(primary, dict) and primary:
            failed = bool(primary.get("failed"))
            return {
                "primary_estimate_present": not failed,
                "primary_analysis_failed": failed,
                "source": "finalize.primary_analysis",
                "declared": bool(primary.get("declared")),
                "method": primary.get("method"),
                "required_keys": list(primary.get("required_keys") or []),
                "missing_keys": list(primary.get("missing_keys") or []),
                "error_keys": list(primary.get("error_keys") or []),
                "run_errors": list(primary.get("run_errors") or []),
                "unrelated_error_count": len(primary.get("unrelated_errors") or []),
                "detail": str(primary.get("detail") or ""),
            }
        failed = bool(getattr(self.ctx, "primary_analysis_failed", False))
        return {
            "primary_estimate_present": not failed,
            "primary_analysis_failed": failed,
            "source": "writer_stage_heuristic",
            "detail": (
                "no finalize primary-analysis record; the writer-stage "
                "primary-estimate flag is the only observation"
            ),
        }

    # ------------------------------------------------------------------
    # VERIFYING — hold the finished manuscript against the run's own files
    # ------------------------------------------------------------------

    def _run_verifying(self) -> None:
        """Run the deterministic invariant battery and record a verdict.

        This is the first stage in the pipeline that sees the finished
        manuscript and the artifacts at the same time. The Critic runs
        before the Writer and has never seen a paper; the LSAR gate runs
        after but reads a 48,000-character head-slice with no figures in
        it, and until now nothing anywhere read its ``passed`` field.

        The stage always writes ``invariants.json`` and
        ``run_status.json``. Whether a critical finding actually stops
        the run is ``verification.blocking`` in config, default False --
        every one of the fourteen archived papers fails at least one of
        these checks, so switching it on globally on day one would
        terminate every run INCOMPLETE and teach nobody anything.
        Promote checks to blocking individually, on evidence.
        """
        if "VERIFYING" in self.ctx.completed_stages:
            self.ctx.current_state = PipelineState.COMPLETED
            return
        self._log(
            "Orchestrator",
            "Starting VERIFYING stage (in-pipeline finalize, then invariant battery)",
        )

        # Phase 1d section 3 / Phase 1c report item 5: the packet that
        # records a non-PASS Critic verdict must exist BEFORE the invariant
        # battery reads it, or INV_UNVERIFIED_BLOCK_MISSING fires on every
        # unverified run. This writes only the Critic disclosure; the full
        # packet is written after the release decision and overwrites it.
        try:
            from src.review_packet import write_review_disclosure

            write_review_disclosure(
                self.ctx.output_dir, review_report=self.ctx.review_report
            )
        except Exception as exc:  # noqa: BLE001 - paperwork must not abort a run
            self._log(
                "Orchestrator",
                f"Could not write the pre-verification disclosure: {exc}",
            )

        # Section 3: the pipeline produces the released PDF itself.
        # finalize runs before any check and before the release decision:
        # it re-renders numbers/tables, verifies references (rewriting the
        # sentences, never deleting only tokens), runs the deterministic
        # checks and compiles once. Its output is what the decision below
        # reads as latex_repair / pdf_integrity.
        finalize_result = self._run_finalize()
        if finalize_result.get("compile"):
            self.ctx.latex_repair = (
                finalize_result["compile"].get("repair") or self.ctx.latex_repair
            )
        if finalize_result.get("pdf_integrity"):
            self.ctx.pdf_integrity = finalize_result["pdf_integrity"]
        for item in (
            (finalize_result.get("prose_decimals") or {}).get("deleted_sentences")
            or []
        ):
            if isinstance(item, dict):
                self.ctx.deleted_sentences.append(dict(item))
        # §2.4: the citations track records every sentence it deleted with
        # the claim it carried; the packet must list them beside the paper.
        for item in (
            (finalize_result.get("references") or {}).get("deleted_sentences")
            or []
        ):
            if not isinstance(item, dict):
                continue
            entry = dict(item)
            entry.setdefault("section", "references")
            known = {
                str(existing.get("sentence", ""))
                for existing in self.ctx.deleted_sentences
                if isinstance(existing, dict)
            }
            if str(entry.get("sentence", "")) not in known:
                self.ctx.deleted_sentences.append(entry)
        compile_repair = (finalize_result.get("compile") or {}).get("repair")
        if isinstance(compile_repair, dict):
            known_compile = {
                (
                    str(existing.get("stage", "")),
                    str(existing.get("reason", "")),
                    str(existing.get("sentence", "")),
                )
                for existing in self.ctx.deleted_sentences
                if isinstance(existing, dict)
            }
            for field_name in ("deleted_refs", "deleted_echoes"):
                for item in compile_repair.get(field_name) or []:
                    if not isinstance(item, dict):
                        continue
                    entry = dict(item)
                    entry.setdefault("section", "compile")
                    sig = (
                        str(entry.get("stage", "")),
                        str(entry.get("reason", "")),
                        str(entry.get("sentence", "")),
                    )
                    if sig not in known_compile:
                        self.ctx.deleted_sentences.append(entry)
                        known_compile.add(sig)

        cfg = self.config.get("verification", {}) or {}
        enabled = cfg.get("enabled", True)
        blocking = bool(cfg.get("blocking", False))
        blocking_codes = set(cfg.get("blocking_codes") or [])

        payload: dict[str, Any] = {"enabled": bool(enabled)}
        findings: list = []
        if enabled:
            try:
                from src.invariants import findings_to_json, run_invariants

                findings = run_invariants(self.ctx.output_dir)
                payload = {**payload, **findings_to_json(findings)}
            except Exception as exc:  # noqa: BLE001
                # A broken detector must not look like a clean run.
                payload["error"] = f"{type(exc).__name__}: {exc}"
                self._log("Orchestrator", f"VERIFYING battery failed: {exc}")

        try:
            with open(
                os.path.join(self.ctx.output_dir, "invariants.json"),
                "w",
                encoding="utf-8",
            ) as f:
                json.dump(payload, f, indent=2, default=str)
        except OSError as exc:
            self._log("Orchestrator", f"Could not write invariants.json: {exc}")

        # Instruction compliance. Nothing in this pipeline has ever been
        # able to say whether a Critic instruction was acted on: the one
        # archived instruction whose disposition is documented was
        # applied WITHOUT DISCLOSURE, and two others were ignored, and
        # none of the three left a trace anywhere. An obligation closes
        # when its own test passes against the produced manuscript, never
        # because an agent reported compliance.
        obligations_summary: dict = {}
        try:
            from src.obligations import derive_obligations, record_obligations

            obligations = derive_obligations(self.ctx.review_report)
            if obligations:
                paper_path = os.path.join(self.ctx.output_dir, "paper.tex")
                paper = None
                if os.path.exists(paper_path):
                    with open(paper_path, encoding="utf-8", errors="replace") as f:
                        paper = f.read()
                # Phase 1j batch 34: an obligation withheld from the Writer
                # (it asks for a figure the engine's population supersedes)
                # is recorded as withheld, with its reason, and not evaluated;
                # its detail says which of its values the paper prints.
                obligations_summary = record_obligations(
                    self.ctx.review_report,
                    self.ctx.results_object,
                    self.ctx.data_report,
                    paper,
                )
                with open(
                    os.path.join(self.ctx.output_dir, "obligations.json"),
                    "w",
                    encoding="utf-8",
                ) as f:
                    json.dump(obligations_summary, f, indent=2, default=str)
                by = obligations_summary["by_status"]
                self._log(
                    "Orchestrator",
                    f"Writer obligations: {obligations_summary['n_obligations']} "
                    f"({', '.join(f'{k}={v}' for k, v in sorted(by.items()))})",
                )
        except Exception as exc:  # noqa: BLE001
            self._log("Orchestrator", f"Obligation evaluation failed: {exc}")

        # Optional LLM judge over the finished manuscript. Strictly
        # opt-in (`verification.judge_enabled`), and OFF by default.
        #
        # Off is the honest default for two reasons. It costs a call per
        # run plus one per figure, and -- more importantly -- an A/B that
        # measures whether the pipeline PRODUCES fewer defects must not
        # have a judge in one arm FINDING more of them. Its marginal
        # recovery over the deterministic battery is measured separately,
        # offline, against the answer key.
        verification_report: dict = {}
        if cfg.get("judge_enabled", False):
            try:
                from src.agents.verifier import Verifier

                verifier = Verifier(self.ctx, self.config)
                verifier.skills = self._match_skills_for_stage("Verifier")
                verification_report = verifier.run()
                vf = verification_report.get("findings") or []
                self._log(
                    "Orchestrator",
                    f"Verifier: {len(vf)} finding(s) kept, "
                    f"{verification_report.get('n_dropped_by_validator', 0)} "
                    "dropped by the validator",
                )
            except Exception as exc:  # noqa: BLE001
                self._log("Orchestrator", f"Verifier failed (non-fatal): {exc}")
                verification_report = {"ran": False, "error": str(exc)}

        criticals = [f for f in findings if f.severity == "critical"]
        gate = self.ctx.review_gate_result or {}
        review = self.ctx.review_report or {}
        unverified = bool(review.get("unverified"))

        if blocking_codes:
            blockers = [f for f in criticals if f.code in blocking_codes]
        elif blocking:
            blockers = criticals
        else:
            blockers = []

        # Everything the run learned about itself is an input to the
        # release decision, not a sentence in a report nobody reads. The
        # decision function is pure and lives in src/release.py so it can
        # be exercised offline over a scenario matrix; see
        # tests/test_release_decision.py and scripts/release_matrix.py.
        #
        # ctx.errors is snapshotted BEFORE this stage appends anything of
        # its own -- a release decision that read the error it had just
        # written would always be describing itself.
        from src.agents.base import TRUNCATION_ERROR_PREFIX
        from src.release import (
            ReleaseInvariantError,
            decide_release,
            fail_closed_fact_codes,
            observations_from_finalize,
            release_invariant_violations,
            truncation_release_count,
            truncation_summary,
            unknown_fail_closed_codes,
        )

        # Phase 1d section 1: a truncation is release evidence only when
        # the content of the truncated response was used. A retry that
        # replaced it is logged as truncated_output_replaced and does not
        # block. A checkpoint written before the per-call ledger existed
        # keeps the old fail-closed count: no record is not the same fact
        # as "replaced".
        truncation_records = getattr(self.ctx, "truncation_records", []) or []
        truncation = truncation_summary(truncation_records)
        used_truncations = truncation_release_count(truncation_records)
        if not truncation["n_records"]:
            used_truncations = sum(
                1
                for e in self.ctx.errors
                if str(e).startswith(TRUNCATION_ERROR_PREFIX)
            )
            truncation["n_used"] = used_truncations
            truncation["source"] = "ctx.errors (no per-call records)"
        else:
            truncation["source"] = "ctx.truncation_records"

        # §3: methods quality is a review-packet fact, checked on the run's
        # own artifacts. It never changes the release decision.
        try:
            from src.methods_quality import assess_run

            self.ctx.methods_quality = assess_run(
                output_dir=self.ctx.output_dir,
                spec=self.ctx.research_spec,
                results=self.ctx.results_object,
                data_report=self.ctx.data_report,
            )
        except Exception as exc:  # noqa: BLE001 - a review fact must not abort
            self._log("Orchestrator", f"Methods-quality assessment skipped: {exc}")

        # Phase 1d section 1 approved fail-closed facts, observed by the
        # in-pipeline finalize on the artifact that will be released.
        finalize_flags = finalize_result.get("fail_closed") or {}
        check_by_code = (finalize_result.get("checks") or {}).get("by_code") or {}
        finalize_references = finalize_result.get("references") or {}
        placeholder_text = 0
        if finalize_flags.get("placeholder_text"):
            placeholder_text = int(check_by_code.get("placeholder_text", 0)) or 1
        figure_caption_mismatch = 0
        if finalize_flags.get("figure_caption_mismatch"):
            figure_caption_mismatch = (
                int(check_by_code.get("figure_caption_mismatch", 0)) or 1
            )
        reference_not_verified = 0
        reference_verified_share: float | None = None
        if finalize_result.get("ran"):
            if finalize_references.get("ran"):
                reference_not_verified = int(
                    finalize_references.get("not_found") or 0
                )
                share = finalize_references.get("verified_share")
                reference_verified_share = (
                    float(share) if isinstance(share, (int, float)) else None
                )
            elif finalize_references:
                # The step ran but could not verify the bibliography: 0%
                # is the honest share, and 0% is below the target.
                reference_verified_share = 0.0

        # Phase 1e approved facts observed by finalize, with the writing-stage
        # primary flag as a fallback for a run whose finalize was skipped.
        finalize_observations = observations_from_finalize(finalize_result)
        finalize_observations["primary_analysis_failed"] = bool(
            finalize_observations.get("primary_analysis_failed")
            or self.ctx.primary_analysis_failed
        )
        release_policy = cfg.get("release_policy") or {}
        for bad in unknown_fail_closed_codes(release_policy):
            self._log(
                "Orchestrator",
                f"verification.release_policy.fail_closed_on names unknown "
                f"signal '{bad}' -- ignored (known: see src/release.py)",
            )
        # Phase 1f section 3: the environment fact is also read from the
        # artifacts here, so a VERIFYING-only replay (and a run whose analysis
        # stage ran under an older code path) still observes it.
        environment_missing_value = self.ctx.environment_missing
        try:
            import json as _json

            from src.environment_gate import environment_missing_from_artifacts

            artifacts_results = self.ctx.results_object
            if not isinstance(artifacts_results, dict) or not artifacts_results:
                results_path = os.path.join(self.ctx.output_dir, "results.json")
                if os.path.exists(results_path):
                    with open(results_path, encoding="utf-8") as _fh:
                        artifacts_results = _json.load(_fh)
            env_gate = environment_missing_from_artifacts(
                artifacts_results if isinstance(artifacts_results, dict) else {},
                self.ctx.data_report
                or _json.load(open(os.path.join(self.ctx.output_dir, "data_report.json"), encoding="utf-8"))
                if os.path.exists(os.path.join(self.ctx.output_dir, "data_report.json"))
                else {},
                self.ctx.research_spec,
            )
            if env_gate and not environment_missing_value:
                environment_missing_value = env_gate["summary"]
                self.ctx.environment_missing = environment_missing_value
                self._log(
                    "Orchestrator",
                    "Environment gate (VERIFYING): " + env_gate["summary"],
                )
        except Exception as exc:  # noqa: BLE001 - observation must not abort
            self._log("Orchestrator", f"Environment gate (VERIFYING) skipped: {exc}")
        observations: dict[str, Any] = {
            "critical_findings": [f.code for f in criticals],
            "blocking_codes_hit": [f.code for f in blockers],
            "battery_error": payload.get("error"),
            "check_error_count": sum(
                1 for f in findings if f.code == "INV_CHECK_ERROR"
            ),
            "truncation_count": used_truncations,
            "review_gate": gate,
            "critic_unverified": unverified,
            "run_errors": list(self.ctx.errors),
            "verification_enabled": bool(enabled),
            "policy": release_policy,
            "environment_missing": environment_missing_value,
            # Phase 1h section 3 (J21): the LaTeX error count is the LAST
            # compile's count. compile.repair is the pre-fallback repair record,
            # so reading it made a successful diagnosed fallback still block.
            "latex_errors_after_repair": self._release_latex_error_count(
                finalize_result
            ),
            "raw_key_in_pdf": int(
                (self.ctx.pdf_integrity or {}).get("raw_key_occurrences") or 0
            ),
            "unresolved_reference": int(
                (self.ctx.latex_repair or {}).get("reference_errors") or 0
            )
            + int((self.ctx.pdf_integrity or {}).get("placeholder_refs") or 0),
            "unknown_value_in_primary_claim": len(
                getattr(self.ctx, "unknown_primary_claims", []) or []
            ),
            "placeholder_text": placeholder_text,
            "figure_caption_mismatch": figure_caption_mismatch,
            "reference_not_verified": reference_not_verified,
            "reference_verified_share": reference_verified_share,
            "finalize_error": finalize_result.get("error"),
        }
        # Phase 1e approved fail-closed facts observed by finalize. Without this
        # the 1e batch released papers whose finalize record had
        # code_identifier_in_prose / required_display_missing etc. set: the gate
        # existed but the evidence never reached it (H1).
        observations.update(finalize_observations)
        decision = decide_release(**observations)
        released = decision.released
        # Phase 1f section 2.2: released means no fact. The check reads the
        # same observation mapping the decision was given, against the
        # approved + configured fail-closed set -- so a producer whose fact is
        # wired into neither path cannot pass silently. A violation is
        # written into run_status.json and then raised; the terminal writer
        # leaves the run ABORTED with the violation named.
        fail_closed_codes = fail_closed_fact_codes(release_policy)
        invariant_violations = release_invariant_violations(
            released, observations, fail_closed_codes
        )
        invariant_error: Optional[ReleaseInvariantError] = None
        if invariant_violations:
            invariant_error = ReleaseInvariantError(invariant_violations)
            released = False
            self.ctx.errors.append(str(invariant_error))
            self._log(
                "Orchestrator",
                "RELEASE INVARIANT VIOLATED: " + str(invariant_error),
            )
        status = {
            "released": released,
            "reason": (
                str(invariant_error) if invariant_error is not None else decision.reason
            ),
            "release": (
                {
                    **decision.to_dict(),
                    "status": "blocked",
                    "released": False,
                    "invariant_violations": invariant_violations,
                }
                if invariant_error is not None
                else decision.to_dict()
            ),
            "release_invariant": {
                "checked": True,
                "fail_closed_codes": list(fail_closed_codes),
                "violations": invariant_violations,
            },
            "blocking_mode": "codes" if blocking_codes else ("all" if blocking else "advisory"),
            "invariant_counts": payload.get("counts", {}),
            "invariant_codes": payload.get("codes", []),
            "blocking_findings": [f.code for f in blockers],
            "review_gate_passed": gate.get("passed"),
            "review_gate_score": gate.get("final_score"),
            "critic_verdict": review.get("effective_verdict") or review.get("overall_verdict"),
            "critic_unverified": unverified,
            "writer_obligations": {
                k: obligations_summary.get(k)
                for k in ("n_obligations", "by_status", "compliance_rate")
            }
            if obligations_summary
            else None,
            "verifier": {
                "ran": bool(verification_report.get("ran")),
                "n_findings": len(verification_report.get("findings") or []),
                "n_dropped_by_validator": verification_report.get(
                    "n_dropped_by_validator"
                ),
            }
            if verification_report
            else None,
            "run_dir": self.ctx.output_dir,
            "timestamp": datetime.utcnow().isoformat(),
        }
        # Journal-format check (2026-11-01): a deterministic statement about
        # the compiled manuscript, recorded in the run's status file so a
        # reader of run_status.json never has to guess which template the
        # Writer used. Advisory: it does not enter the release decision.
        status["journal_format"] = journal_format_status(
            self.config, self.ctx.output_dir
        )
        status["latex_repair"] = self.ctx.latex_repair
        status["writer_stage_latex"] = self.ctx.writer_stage_latex
        status["pdf_integrity"] = self.ctx.pdf_integrity
        # Phase 1d section 3: the record that says the released PDF was
        # produced by this pipeline stage, not by a script after the run.
        finalize_compile = finalize_result.get("compile") or {}
        status["finalize"] = finalize_result
        # Phase 1h section 3 (J1/J19): the single required-display fact list, so
        # the round gate consumes this record instead of recomputing a count
        # from the assembler's placement plan.
        status["display_status"] = finalize_result.get("display_status")
        status["truncation"] = truncation
        status["reference_verification"] = finalize_references or None
        status["released_pdf"] = {
            "path": os.path.join(self.ctx.output_dir, "paper.pdf"),
            "produced_by": (
                "VERIFYING.finalize" if finalize_compile else "WRITING"
            ),
            "produced_inside_verifying": bool(finalize_compile),
            "sha256": finalize_compile.get("pdf_sha256"),
            "pages": finalize_compile.get("pages"),
            "errors_after": finalize_compile.get("errors_after"),
            "diagnostic_pdf": finalize_compile.get("diagnostic_pdf"),
        }
        status["unknown_key_rewrites"] = getattr(
            self.ctx, "unknown_key_rewrites", 0
        )
        status["deleted_sentences"] = getattr(self.ctx, "deleted_sentences", [])
        status["unknown_primary_claims"] = getattr(
            self.ctx, "unknown_primary_claims", []
        )
        status["methods_quality"] = getattr(self.ctx, "methods_quality", None)
        # Phase 1f section 2.4: the smoke gate needs three facts that used to
        # live only in memory -- the stage-0 preflight result (image digest and
        # package check green), the primary-estimate observation, and the
        # manuscript transformation chain.
        status["preflight"] = getattr(self.ctx, "preflight", None)
        # The trial of 2026-11-18: errors a host check caught and went on.
        status["swallowed_host_errors"] = list(
            getattr(self.ctx, "swallowed_host_errors", None) or []
        )
        # Phase 1h section 3 (J1): the analysis record says WHAT HAPPENED, from
        # finalize's spec-level primary-analysis check. The 1g gate read only a
        # writer-stage boolean, so its text could not distinguish "keys are
        # present, one unrelated error was recorded" from "the estimator never
        # ran". The writer-stage heuristic is kept only for a run whose
        # finalize never produced the record.
        status["analysis"] = self._analysis_status_record(finalize_result)
        status["transforms"] = finalize_result.get("transforms") or {}
        status["display_retry"] = getattr(self.ctx, "display_retry", None)
        # Phase 1h section 3 (J7): required figures host-built after ANALYZING.
        status["display_generation"] = getattr(
            self.ctx, "display_generation", None
        )
        status["literature_filter"] = getattr(self.ctx, "literature_filter", None)
        # Phase 1e section 7: the frozen code and analysis environment of this
        # cell, so "one frozen commit" is checkable from each run_status.json.
        try:
            status["provenance"] = run_provenance(self.config, self.ctx)
        except Exception as exc:  # noqa: BLE001 - provenance never blocks a release
            status["provenance"] = {"error": str(exc)}
        # PHASE1I section 4.5 (I14 / K1-K2): when the revision cycles ran out,
        # the Critic's open numbered issues are part of the release record. The
        # record carries, per issue, the diagnosis, each named number's value
        # before and after the cycle, whether it was addressed, and where the
        # number appears in the released PDF, so the falsifier checks the
        # issue against the page rather than against an opinion.
        try:
            from src.critic_open_issues import (
                build_record,
                open_issues_for_release,
                write_record,
            )

            paper_tex = ""
            paper_tex_path = os.path.join(self.ctx.output_dir, "paper.tex")
            if os.path.exists(paper_tex_path):
                with open(
                    paper_tex_path, encoding="utf-8", errors="replace"
                ) as handle:
                    paper_tex = handle.read()
            numbers_tex = ""
            numbers_tex_path = os.path.join(self.ctx.output_dir, "numbers.tex")
            if os.path.exists(numbers_tex_path):
                with open(
                    numbers_tex_path, encoding="utf-8", errors="replace"
                ) as handle:
                    numbers_tex = handle.read()
            open_issue_record = build_record(
                list(getattr(self.ctx, "critic_issue_history", None) or []),
                cycle=int(getattr(self.ctx, "revision_cycle", 0) or 0),
                paper_tex=paper_tex,
                pdf_path=os.path.join(self.ctx.output_dir, "paper.pdf"),
                numbers_tex=numbers_tex,
            )
            record_path = write_record(self.ctx.output_dir, open_issue_record)
            self.ctx.critic_open_issues_record = open_issue_record
            release_view = open_issues_for_release(open_issue_record)
            release_view["path"] = record_path
            status["critic_open_issues"] = release_view
            if isinstance(status.get("release"), dict):
                status["release"]["critic_open_issues"] = {
                    "path": record_path,
                    "n_open": open_issue_record["counts"]["n_open"],
                    "n_not_addressed": open_issue_record["counts"][
                        "n_not_addressed"
                    ],
                    "open_issue_ids": [
                        issue.get("issue_id")
                        for issue in release_view.get("open_issues") or []
                        if issue.get("issue_id")
                    ],
                }
            self._log(
                "Orchestrator",
                "Critic open issues in the release record: "
                + str(open_issue_record["counts"]["n_open"])
                + " open, "
                + str(open_issue_record["counts"]["n_not_addressed"])
                + " not addressed ("
                + record_path
                + ")",
            )
        except Exception as exc:  # noqa: BLE001 - a record never blocks a release
            self._log(
                "Orchestrator", "Critic open-issue record skipped: " + str(exc)
            )
        if status["journal_format"].get("summary"):
            self._log("Orchestrator", status["journal_format"]["summary"])
        try:
            with open(
                os.path.join(self.ctx.output_dir, "run_status.json"),
                "w",
                encoding="utf-8",
            ) as f:
                json.dump(status, f, indent=2, default=str)
        except OSError as exc:
            self._log("Orchestrator", f"Could not write run_status.json: {exc}")

        counts = payload.get("counts", {})
        self._log(
            "Orchestrator",
            "Invariant battery: "
            f"{counts.get('critical', 0)} critical, {counts.get('major', 0)} major, "
            f"{counts.get('minor', 0)} minor "
            f"({', '.join(payload.get('codes', [])) or 'none'})",
        )

        # The paperwork beside the paper (Phase 1b §1). The Critic report and
        # the invariant findings used to be printed into the manuscript; they
        # belong here, where a human reads them before the paper.
        try:
            from src.review_packet import (
                save_unresolved_pdf,
                unresolved_criticals,
                write_review_packet,
                write_unresolved_issues,
            )

            reference_report = None
            reference_path = os.path.join(
                self.ctx.output_dir, "references_verification.json"
            )
            if os.path.exists(reference_path):
                try:
                    with open(reference_path, encoding="utf-8") as fh:
                        reference_report = json.load(fh)
                except (OSError, ValueError):
                    reference_report = None

            write_review_packet(
                self.ctx.output_dir,
                status=status,
                findings=findings,
                review_report=self.ctx.review_report,
                journal_format=status.get("journal_format"),
                latex_repair=self.ctx.latex_repair,
                deleted_sentences=getattr(self.ctx, "deleted_sentences", []),
                unknown_primary_claims=getattr(self.ctx, "unknown_primary_claims", []),
                software_versions=getattr(self.ctx, "software_versions", None),
                methods_quality=getattr(self.ctx, "methods_quality", None),
                reference_report=reference_report,
                finalize=finalize_result,
                truncation=truncation,
            )
            if not decision.released:
                write_unresolved_issues(
                    self.ctx.output_dir,
                    review_report=self.ctx.review_report,
                    status=status,
                    run_dir=self.ctx.output_dir,
                )
                draft = save_unresolved_pdf(self.ctx.output_dir)
                if draft:
                    self._log(
                        "Orchestrator",
                        "Draft saved as paper_draft_unresolved.pdf "
                        f"({len(unresolved_criticals(self.ctx.review_report))} "
                        "unresolved critical issue(s) recorded)",
                    )
        except Exception as exc:  # noqa: BLE001 - paperwork must not abort a run
            self._log("Orchestrator", f"Could not write the review packet: {exc}")

        try:
            from qmars.provenance_dag import emit_provenance_bundle

            if os.path.isfile(os.path.join(self.ctx.output_dir, "results.json")) or os.path.isfile(
                os.path.join(self.ctx.output_dir, "paper.tex")
            ):
                emit_provenance_bundle(self.ctx.output_dir, track="empirical")
        except Exception as exc:  # noqa: BLE001 - provenance bundle must not abort VERIFYING
            self._log("Orchestrator", f"Could not write provenance bundle: {exc}")

        if invariant_error is not None:
            self.ctx.current_state = PipelineState.ABORTED
            self._save_checkpoint()
            raise invariant_error
        self.ctx.completed_stages.append("VERIFYING")
        if not decision.released:
            self.ctx.current_state = PipelineState.INCOMPLETE
            self.ctx.errors.append(
                "Release blocked by "
                + ", ".join(decision.to_dict()["blocked_by"])
                + f": {decision.reason}"
            )
            self._log(
                "Orchestrator",
                f"VERIFYING: release BLOCKED → INCOMPLETE ({status['reason']})",
            )
        else:
            self.ctx.current_state = PipelineState.COMPLETED
            self._log(
                "Orchestrator",
                f"VERIFYING stage complete → COMPLETED "
                f"(release={decision.status}: {status['reason']})",
            )
            # V7 M4.2: fail-closed Scientific KG admission after run_status.json is written.
            from src.stages.v7_hooks import run_stage7_scientific_kg_admission_hook

            _, _, self.findings_memory = run_stage7_scientific_kg_admission_hook(
                ctx=self.ctx,
                config=self.config,
                findings_memory=getattr(self, "findings_memory", None),
                log_fn=lambda msg: self._log("Orchestrator", msg),
            )
        self._save_checkpoint()

    # ------------------------------------------------------------------
    # Revision cascade (SPEC §5.3)
    # ------------------------------------------------------------------

    def _execute_revisions(self) -> None:
        """Re-run the targeted agent and everything downstream of it.

        ``revision_instructions`` may now carry a ``Writer`` key, which
        this loop deliberately ignores: CRITIQUING precedes WRITING, so
        at revision time the Writer has not run and there is nothing to
        re-run. Those instructions are obligations on the manuscript the
        Writer is about to produce, and they are delivered at WRITING by
        :meth:`_writer_obligations`.
        """
        if not self.ctx.review_report:
            return
        agent_order = self.task_template.get_agent_order()
        instructions = self.ctx.review_report.get("revision_instructions") or {}
        if not isinstance(instructions, dict):
            # Phase 1i P0: an older record may hold the flattened string; a
            # non-mapping is a recording artefact, not a reason to skip the
            # revision silently on every later cycle. Treat it as no targeted
            # instruction and say so.
            self._log(
                "Orchestrator",
                "revision_instructions is not an agent->instruction mapping ("
                + type(instructions).__name__
                + "); no targeted revision this cycle",
            )
            instructions = {}
        targeted = [a for a in agent_order if instructions.get(a)]
        if not targeted:
            return
        start_idx = agent_order.index(targeted[0])
        for agent_name in agent_order[start_idx:]:
            try:
                self._run_agent(
                    agent_name,
                    revision_instructions=instructions.get(agent_name),
                )
            except _StageAbort as exc:
                # A deterministic guard ended the run. ctx.current_state is
                # already ABORTED; stop walking downstream agents rather than
                # generating more artifacts nobody will read, and PROPAGATE the
                # abort. Phase 1i round-2 x1mtheff_itr: this used to return
                # normally, so _run_revising marked REVISING complete, the run
                # kept cycling on the dead design and then wrote a paper from
                # stale null estimates; finalize only noticed at release.
                self._log(
                    "Orchestrator",
                    f"Revision cascade aborted at {agent_name}: {exc}",
                )
                raise

    def _run_agent(
        self,
        agent_name: str,
        revision_instructions: Optional[str] = None,
    ) -> None:
        agent_map = {
            "ProblemFormulator": self.problem_formulator,
            "DataEngineer": self.data_engineer,
            "Analyst": self.analyst,
        }
        agent = agent_map[agent_name]
        self._inject_skills(agent, agent_name)
        if agent_name == "ProblemFormulator":
            # Phase 3b.6 / 6.6 wire-up: in revision mode, the PF must see
            # the cycle-0 spec to preserve its locked invariants (estimand,
            # method battery, methodological_concerns, etc.). 3b.5's
            # F-LOCKED-SPEC-INVARIANTS evidence: without this wiring, PF
            # cycle-1 re-derived everything from scratch and silently
            # dropped the cycle-0 ESC-07 flag, renamed methods, and
            # restricted the adjustment set without justification.
            #
            # Preference order for the spec to preserve:
            #   1. self.ctx.research_spec (the cycle-0 PF refinement) when
            #      it exists — captures both the original locked
            #      invariants AND PF's prior analysis (e.g., flagged
            #      ESC-07 concerns).
            #   2. self.ctx.locked_research_spec (the CLI-loaded spec) as
            #      a fallback for the unlikely case of revising before
            #      cycle 0 emitted anything.
            prior_spec = (
                self.ctx.research_spec or self.ctx.locked_research_spec
            )
            # The CLI-loaded locked spec is the authoritative statement of what
            # the study may promise; a revision cycle may refine prose but not
            # add analyses (PHASE1E_INSTRUCTIONS section 6.2). Prefer it for the
            # ProblemFormulator's reconciliation, then merge the refined spec.
            reconcile_against = (
                self.ctx.locked_research_spec or prior_spec
            )
            result = agent.run(
                revision_instructions=revision_instructions,
                locked_research_spec=reconcile_against,
            )
        else:
            if agent_name == "Analyst":
                # Phase 1j batch 43: the design files pass the collinearity
                # guard before a revision cycle's Analyst reads them, as the
                # first pass's do before the first analysis. Round 109: the
                # cycle's DataEngineer wrote train_X.csv again with the four
                # columns the guard had dropped, and nothing guarded it. Not
                # right after the DataEngineer: there the host rewrites none
                # of the data stage's files (src/host_selftest.py, batch 31).
                self._apply_collinearity_guard(
                    "revision cycle "
                    + str(int(getattr(self.ctx, "revision_cycle", 0) or 0))
                    + ", before the Analyst"
                )
            result = agent.run(revision_instructions=revision_instructions)
        if agent_name == "ProblemFormulator":
            self.ctx.research_spec = self._carry_locked_guidance(
                result.get("research_spec")
            )
            self.ctx.literature_context = result.get("literature_context")
            self.ctx.retrieved_literature = result.get("retrieved_literature")
            self._save_formulating_outputs()
        elif agent_name == "DataEngineer":
            # Audit issue 6: this branch used to assign the dict and move
            # on, skipping the three deterministic guards the first pass
            # runs (validation retry, analytic-n floor, post-DE pre-flight
            # contract). A revision could therefore ship a data_report the
            # first pass would have aborted on. Same guards, same
            # retry-then-abort semantics; _StageAbort propagates so the
            # cascade stops instead of feeding a terminated run.
            #
            # The fix trial (2026-11-15): the new report is the run's report
            # BEFORE the guards run, as on the first pass (_run_engineering).
            # The guards write what the host records into self.ctx.data_report
            # and into data_report.json (the positivity guard's record, the
            # constant columns it dropped). With the assignment only after
            # them, those records went into the report that was being
            # replaced: the file had them and the run's own report did not.
            # Of the 28 recorded 1j runs with a guard record on disk, 26 had a
            # DataEngineer revision, and in 23 of those the Analyst of the
            # same cycle was told that no passing guard record was available
            # and the Critic and the Writer were shown a report without it,
            # while the falsifier read the file. Dev round 102's x1mtheff_itr:
            # the DataEngineer had written a record of its own under the same
            # key, the reconcile step took that for the guard's, and the paper
            # said no common-support restriction was performed where the
            # file's record says one was.
            #
            # One difference from the first pass is kept. A guard that aborts
            # (_StageAbort) ends the run, and the run's report is then the
            # report that failed, as there. Any other error in the guards (a
            # retry call that raises, a size that is no number) does not end a
            # revision cycle: _run_revising logs it and the run goes on to
            # WRITING. The report that was never validated must not be the one
            # the paper is written from, so the earlier report is put back,
            # as it stayed before this fix.
            earlier_report = self.ctx.data_report
            self.ctx.data_report = result
            try:
                result = self._validate_de_outputs(result)
            except _StageAbort:
                raise
            except Exception:
                self.ctx.data_report = earlier_report
                raise
            self.ctx.data_report = result
        elif agent_name == "Analyst":
            # Round-5 fix: a revision-cycle Analyst adoption must run the same
            # deterministic analysis contracts as the ANALYZING seam. The
            # generic branch used to assign the raw LLM result, so a revision
            # silently replaced the canonical results.json (round-4
            # ho_itr/ho_cau: a pooled positivity diagnostic survived a passed
            # Q46 guard). The single _adopt_analysis_result helper is now the
            # only place that assigns an adopted Analyst result.
            result = self._adopt_analysis_result(result)
            # The trial, run 6: a revision is a whole new script, and two of
            # them left out the declared primary analysis. Check it now and
            # ask once more, with the Critic's instructions kept.
            result = self._declared_primary_retry(
                result,
                revision_instructions,
                where="revision cycle "
                + str(int(getattr(self.ctx, "revision_cycle", 0) or 0)),
            )

    # ------------------------------------------------------------------
    # Output file helpers
    # ------------------------------------------------------------------

    def _save_formulating_outputs(self) -> None:
        """Persist research_spec.json and literature_context.json to the run directory."""
        if self.ctx.research_spec is not None:
            path = os.path.join(self.ctx.output_dir, "research_spec.json")
            with open(path, "w", encoding="utf-8") as f:
                json.dump(self.ctx.research_spec, f, indent=2)
        if self.ctx.literature_context is not None:
            path = os.path.join(self.ctx.output_dir, "literature_context.json")
            with open(path, "w", encoding="utf-8") as f:
                json.dump(self.ctx.literature_context, f, indent=2)
        # Arc P3: the full retrieved pool the Writer draws depth from.
        # Persisted so a resumed run (and post-hoc analysis of how deep
        # the pool actually was) does not lose it.
        if getattr(self.ctx, "retrieved_literature", None) is not None:
            path = os.path.join(self.ctx.output_dir, "retrieved_literature.json")
            with open(path, "w", encoding="utf-8") as f:
                json.dump(self.ctx.retrieved_literature, f, indent=2)

    # ------------------------------------------------------------------
    # Checkpoint helpers
    # ------------------------------------------------------------------

    def _synthesize_pre_critic_report(self, pre_result: PreCriticResult) -> dict:
        """Build a minimal review_report from pre-critic failures without an LLM call.

        ABORT is the default for a critical failure, and overwhelmingly the
        right one: an empty model battery or an unanswerable question is not
        fixed by spending another cycle, and a paper written on top of it
        carries the UNVERIFIED block.

        pcc_08 is the exception, and the only one. It fires when a research
        spec DECLARED an analysis (required_analyses) that results.json does
        not contain -- a missing piece of work, not a broken object. Re-running
        the Analyst with that instruction is a real fix, so a critical set
        containing only pcc_08 becomes REVISE and the caller's existing cycle
        guard bounds it.
        """
        critical_ids = {
            failure.check_id
            for failure in pre_result.failures
            if str(failure.severity).lower() == "critical"
        }
        # pcc_07 and pcc_08 detect the same defect from different evidence (the
        # question's wording, and the spec's own declaration). Run 3 showed the
        # declared-but-unrun case arriving as BOTH, which made the carve-out
        # miss. When pcc_08 is present the pair is actionable; either alone from
        # pcc_07 is not, because prose alone cannot say what result key was
        # owed.
        # pcc_08 is only MAJOR, so a spec that declares its analyses and an
        # Analyst that skips them arrives as critical={pcc_07}, major={pcc_08}
        # -- and a rule keyed on the critical set alone still aborted. Run
        # run_20261031_161306 did exactly that: three declared analyses, none
        # produced, ABORT. The declaration is the evidence, at any severity.
        declared = "pcc_08" in {f.check_id for f in pre_result.failures}
        actionable_only = declared and critical_ids <= {"pcc_07", "pcc_08"}
        verdict = (
            "REVISE"
            if (not pre_result.has_critical or actionable_only)
            else "ABORT"
        )

        def _issues_for(agent: str) -> list[dict]:
            return [
                {
                    "severity": f.severity,
                    "category": f.check_id,
                    "description": f.message,
                    "recommendation": f.message,
                    "target_agent": agent,
                }
                for f in pre_result.failures
                if f.target_agent == agent
            ]

        ri: dict[str, Optional[str]] = {
            "ProblemFormulator": None,
            "DataEngineer": None,
            "Analyst": None,
        }
        for f in pre_result.failures:
            if f.target_agent in ri and ri[f.target_agent] is None:
                ri[f.target_agent] = f.message

        return {
            "overall_verdict": verdict,
            "overall_quality_score": 1,
            "problem_formulation_review": {"score": 5, "issues": _issues_for("ProblemFormulator")},
            "data_preparation_review": {"score": 1, "issues": _issues_for("DataEngineer")},
            "analysis_review": {"score": 1, "issues": _issues_for("Analyst")},
            "substantive_review": {
                "score": 1,
                "educational_meaningfulness": "Pre-Critic automated check failed before substantive review.",
                "issues": [],
            },
            "revision_instructions": ri,
            "_source": "pre_critic_short_circuit",
        }

    def _save_checkpoint(self) -> None:
        path = os.path.join(self.ctx.output_dir, "checkpoint.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.ctx.to_dict(), f, indent=2)

    def _load_checkpoint(self) -> None:
        path = os.path.join(self.ctx.output_dir, "checkpoint.json")
        if not os.path.exists(path):
            return
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        loaded = PipelineContext.from_dict(data)
        # Mutate in-place so agent references stay valid
        self.ctx.current_state = loaded.current_state
        self.ctx.completed_stages = loaded.completed_stages
        self.ctx.revision_cycle = loaded.revision_cycle
        self.ctx.research_spec = loaded.research_spec
        self.ctx.literature_context = loaded.literature_context
        self.ctx.retrieved_literature = loaded.retrieved_literature
        self.ctx.data_report = loaded.data_report
        self.ctx.results_object = loaded.results_object
        self.ctx.review_report = loaded.review_report
        self.ctx.paper_text = loaded.paper_text
        self.ctx.review_gate_result = loaded.review_gate_result
        # Phase 1d §1: the per-call truncation ledger crosses the checkpoint,
        # so a resumed run keeps the used/replaced distinction rather than
        # falling back to counting historical TRUNCATED messages.
        self.ctx.truncation_records = loaded.truncation_records
        # The trial of 2026-11-18: so does the list of errors a host check
        # caught and went on from; a resumed run's status holds the entries
        # from before the resume.
        self.ctx.swallowed_host_errors = list(
            getattr(loaded, "swallowed_host_errors", None) or []
        )
        self.ctx.errors = loaded.errors
        self.ctx.log = loaded.log
        # Phase 1j batch 54a: the run's own registry record crosses the
        # checkpoint. Only the context field is restored; the active registry
        # is set by src.main or the replay bench, never here.
        self.ctx.run_registry = loaded.run_registry
        self._log("Orchestrator", f"Resumed from checkpoint (state={loaded.current_state})")
        # Phase 1j WP4: a resumed run restored results_object raw, skipping the
        # contracts every adoption path applies (probability calibration, ITR
        # contract, DIF n, measurement rules, SE anomaly flags and the Q46
        # positivity reconcile) -- the 1i batch Q46 check found every causal
        # cell reconcile-bypassed. The same idempotent sequence runs here.
        if isinstance(self.ctx.results_object, dict) and self.ctx.results_object:
            self.ctx.results_object = self._adopt_analysis_result(self.ctx.results_object, resumed=True)
            self._log("Orchestrator", "Resume: re-applied the analysis contracts to the checkpointed results")

    # ------------------------------------------------------------------
    # Logging and cost tracking
    # ------------------------------------------------------------------

    def _log(self, agent: str, message: str) -> None:
        entry = {
            "timestamp": datetime.utcnow().isoformat(),
            "agent": agent,
            "message": message,
        }
        self.ctx.log.append(entry)
        log_path = os.path.join(self.ctx.output_dir, "pipeline.log")
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(f"{entry['timestamp']} [{agent}] {message}\n")

    def _handle_run_guard_stop(self, stop: RunGuardStop) -> None:
        """Record a per-run limit stop; end the run ABORTED and not released.

        This is not an error path: nothing already written is deleted and
        nothing is re-raised.  run_status.json carries the limit, the spend,
        the calls, the stage and the time, and its release decision is
        blocked, so the generated round report can list the run with its
        reason.
        """
        reason = stop.reason
        self.ctx.terminal_reason = reason
        self.ctx.current_state = PipelineState.ABORTED
        setattr(self.ctx, "run_guard_stop", stop.to_dict())
        self._log("Orchestrator", "RUN GUARD STOP: " + reason)
        try:
            write_stop_status(
                self.ctx.output_dir,
                stop,
                terminal_state=state_name(self.ctx.current_state),
                swallowed_host_errors=list(
                    getattr(self.ctx, "swallowed_host_errors", None) or []
                ),
            )
        except Exception as exc:  # noqa: BLE001 - the terminal writer is the fallback
            self._log(
                "Orchestrator",
                "Could not write the run-guard run_status.json: " + str(exc),
            )

    def _check_cost(self) -> None:
        """Make stage boundaries enforce the same per-run limits as the calls.

        Phase 1j T3 replaced the old after-the-fact warning (and its $5.00
        budget) with the per-run guard: a run stops before the LLM call that
        would follow a spend past pipeline.cost_budget_usd ($1.50) or 400
        billed calls. This keeps that check at the stage boundaries too; it is
        a stop, not a warning, so it strengthens the old check.
        """
        guard = getattr(self, "run_guard", None) or getattr(self.ctx, "run_guard", None)
        if guard is None:
            return
        guard.before_call(
            stage=str(getattr(self.ctx, "current_state", "") or ""),
            agent="orchestrator-stage-boundary",
        )

    def _update_findings_memory(self) -> None:
        """Persist this run's findings to the cross-run memory store (non-fatal)."""
        if self.findings_memory is None:
            return
        try:
            run_id = os.path.basename(self.ctx.output_dir)
            start_time = getattr(self.ctx, "run_start_time", "")
            runtime_minutes: float | None = None
            if start_time:
                try:
                    from datetime import timezone
                    start_dt = datetime.fromisoformat(start_time.replace("Z", "+00:00"))
                    now_dt = datetime.now(timezone.utc)
                    runtime_minutes = (now_dt - start_dt).total_seconds() / 60.0
                except Exception:
                    pass
            entry = RunEntry.from_pipeline_context(
                ctx=self.ctx,
                run_id=run_id,
                runtime_minutes=runtime_minutes,
                api_cost_usd=None,
            )
            self.findings_memory = FindingsMemory.record_run_atomic(
                self.findings_memory.path, entry
            )
            self._log("Orchestrator", f"FindingsMemory updated: {run_id}")
        except Exception as exc:
            self._log("Orchestrator", f"FindingsMemory update failed (non-fatal): {exc}")

    def _abort(self, reason: str) -> None:
        self.ctx.terminal_reason = reason
        self.ctx.errors.append(reason)
        self.ctx.current_state = PipelineState.ABORTED
        self._log("Orchestrator", f"ABORTED: {reason}")
        self._save_checkpoint()
        self._update_findings_memory()

logger = logging.getLogger(__name__)
