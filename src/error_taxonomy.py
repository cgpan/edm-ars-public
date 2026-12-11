"""A small, testable taxonomy for DataEngineer execution failures.

The Phase 1b evaluation lost 11 of 16 cells in ENGINEERING. The tracebacks
were not all the same problem, and a generic "try again" prompt did not say
which one it was. This module names the class and carries the targeted hint
into the retry prompt.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from src import dataset_texts


@dataclass(frozen=True)
class FailureClass:
    code: str
    hint: str


CLASSES: tuple[tuple[str, str, str], ...] = (
    (
        "out_of_memory",
        r"MemoryError|Killed|out of memory|Cannot allocate memory|exit code 137",
        "The process ran out of memory. Read only analytic_input.csv, select "
        "the columns you need, and avoid materialising the raw CSV (which is "
        "not available to the DataEngineer's code at all).",
    ),
    (
        "missing_column",
        r"KeyError:\s*['\"](?P<column>[^'\"]+)['\"]",
        "A column the code expects is absent. The analytic_input.csv manifest "
        "lists every available column; use those names, and do not re-derive "
        "a declared variable that the extractor already wrote.",
    ),
    (
        "dtype",
        r"dtype|NAType|float\(\) argument|Cannot convert|could not convert|"
        r"unsupported operand type|StringDtype",
        "A column has the wrong type. Read the CSV without coercing, use "
        "pd.to_numeric(..., errors='coerce') for continuous columns, and "
        "keep categorical labels as strings.",
    ),
    (
        "missing_values",
        r"NaN|NA values|missing values|contains null|Input contains NaN",
        "Missing values remain. The extractor maps the registry's missing "
        "codes to NA; impute predictors on the training split only and never "
        "impute the outcome.",
    ),
    (
        "file_not_found",
        r"FileNotFoundError|No such file or directory",
        "A path is wrong. Read the Analytic input path from the prompt "
        "exactly; write outputs to the Output Directory exactly.",
    ),
    (
        "syntax",
        r"SyntaxError|IndentationError|invalid syntax",
        "The generated Python does not parse. Return one complete, runnable "
        "script.",
    ),
    (
        "validation",
        r"validation_passed|constant|zero variance|too small|degenerate",
        "The artifacts failed a deterministic validation. Fix the named "
        "property; do not weaken the check.",
    ),
    (
        "timeout",
        r"Timeout|timed out",
        "The code exceeded the time limit. Reduce the work: the analytic "
        "input is small, so a slow path is usually an accidental full scan.",
    ),
)


#: A nullable integer column still carrying NA is a distinct dtype failure
#: from the generic "keep categorical labels as strings" class. Phase 1h
#: section 3 (J6): the 1g retry hint said "keep categorical labels as strings"
#: while the generated code crashed three times on "cannot convert NA to
#: integer", so the model changed nothing that mattered.
_NA_TO_INTEGER_RE = re.compile(r"cannot convert NA to integer", re.IGNORECASE)
_NA_TO_INTEGER_HINT = (
    "A nullable integer column still contains NA, and pandas cannot cast NA "
    "to int with astype(int). Fix this in code: either keep the column as "
    "pandas' nullable Int64 dtype (pd.array(values, dtype='Int64')) or "
    "impute/drop the NA rows on the TRAINING split before the cast -- never "
    "cast NA to int, and never impute the treatment column."
)


def _apply_raw_file_words(hint: str, dataset_name: Any) -> str:
    words = dataset_texts.raw_file_words(dataset_name)
    if words == "raw CSV":
        return hint
    return hint.replace("raw CSV", words)


def classify_execution_error(
    stderr: str, dataset_name: Any = None
) -> FailureClass:
    text = stderr or ""
    for code, pattern, hint in CLASSES:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            hint = _apply_raw_file_words(hint, dataset_name)
            if code == "missing_column":
                column = match.groupdict().get("column")
                if column:
                    hint = hint + f" Missing column: {column}."
            elif code == "dtype" and _NA_TO_INTEGER_RE.search(text):
                hint = _NA_TO_INTEGER_HINT
            return FailureClass(code=code, hint=hint)
    return FailureClass(
        code="unknown",
        hint="Read the traceback, identify the first failing line, and change "
        "only what is needed to fix it.",
    )

_OOM_HINT = (
    "The process ran out of memory. Read only analytic_input.csv, select the "
    "columns you need, and avoid materialising the raw CSV (which is not "
    "available to the DataEngineer's code at all)."
)
_TIMEOUT_HINT = (
    "The code exceeded the time limit. Reduce the work: the analytic input is "
    "small, so a slow path is usually an accidental full scan."
)


def classify_execution_result(
    *,
    stderr: str = "",
    returncode: int | None = None,
    oom_killed: bool = False,
    timed_out: bool = False,
    dataset_name: Any = None,
) -> FailureClass:
    """Classify an execution from the executor's structured facts (I32).

    I32: the out-of-memory class used to match only 'Killed' / 'exit code 137'
    *in stderr*. A Docker OOM kill leaves stderr empty, so the class never
    fired and the retry said nothing. The sandbox now reports exit_code and
    Docker's OOMKilled flag; this function reads them before falling back to
    the stderr taxonomy.
    """
    oom_hint = _apply_raw_file_words(_OOM_HINT, dataset_name)
    if oom_killed:
        return FailureClass(
            code="out_of_memory",
            hint=oom_hint + " Docker reports OOMKilled=true for the attempt.",
        )
    if returncode == 137:
        return FailureClass(
            code="out_of_memory",
            hint=oom_hint
            + " The attempt exited with code 137 (128 + SIGKILL), the usual "
            "out-of-memory kill; stderr is empty for exactly this case.",
        )
    if timed_out:
        return FailureClass(code="timeout", hint=_TIMEOUT_HINT)
    if isinstance(returncode, int) and returncode < 0:
        signal = -returncode
        if signal == 9:
            return FailureClass(
                code="out_of_memory",
                hint=oom_hint
                + " The attempt was killed by SIGKILL (signal 9); the container "
                "kill for an exhausted memory limit is the common cause.",
            )
        return FailureClass(
            code="process_killed",
            hint=(
                "The process was killed by signal "
                + str(signal)
                + " before it could write a traceback. Reduce memory/time use "
                "and read only analytic_input.csv."
            ),
        )
    return classify_execution_error(stderr, dataset_name=dataset_name)


@dataclass(frozen=True)
class ContractFailure:
    """A violated results-artifact contract, with its repair hint."""

    code: str
    detail: str
    hint: str


def classify_analyst_contract(state: str) -> ContractFailure:
    """Classify why the Analyst's results artifact is unusable.

    Phase 1d section 6: two p1j cells exited 0 and wrote no results.json; the
    generic parse-error message gave the retry nothing to act on. The state is
    known deterministically (missing / invalid / something else), so the
    classification is exact rather than a guess from a traceback.
    """
    if state == "missing":
        return ContractFailure(
            code="missing_results_json",
            detail="absent (the code exited 0 but wrote no results.json)",
            hint=(
                "The generated analysis ran but never wrote its results "
                "artifact. Write results.json with the completed metrics; do "
                "not skip the write, do not write it to another filename, and "
                "do not print it only to stdout."
            ),
        )
    if state == "invalid":
        return ContractFailure(
            code="invalid_results_json",
            detail="present but not a valid JSON object",
            hint=(
                "results.json exists but cannot be parsed as one JSON object. "
                "Serialize plain Python types (str/int/float/list/dict/None) "
                "with json.dump(..., default=float); remove comments, trailing "
                "commas and bare NaN/Infinity tokens."
            ),
        )
    return ContractFailure(
        code="unusable_results_json",
        detail=f"unusable (state={state!r})",
        hint=(
            "The results artifact is not usable. Rewrite it as one valid JSON "
            "object containing every required results key."
        ),
    )
