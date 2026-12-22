from __future__ import annotations

import json
import os
import re
import shutil
from datetime import datetime
from typing import Any, Optional

from src import dataset_texts
from src import registry_resolver
from src.agents.base import BaseAgent, TruncatedResponseError
from src.causal_frame import CAUSAL_TASK_TYPES as CAUSAL_FRAME_TASK_TYPES
from src.causal_frame import prompt_lines as causal_frame_prompt_lines

# Path to the deterministic analysis helpers module (relative to this file).
# The helpers live at src/analysis_helpers.py -- one level up from this
# file (which lives in src/agents/). The pre-Phase-2c-recovery version
# pointed at src/agents/analysis_helpers.py and silently failed every
# copy; the LLM retry loop masked the bug because the LLM eventually
# generated inline code that didn't need the helper.
_HELPERS_SRC = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "analysis_helpers.py",
)
# V4 psychometrics: the psy_* helpers call the R bridge; copy it flat
# next to analysis_helpers.py so output-dir execution can import it.
_R_BRIDGE_SRC = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "r_bridge.py",
)
# Phase 1e section 3.2: figures are made only through the certified plotting
# helpers, the same way analyses go through analysis_helpers. Copy the module
# into the output dir so generated code can import it flat.
_PLOT_HELPERS_SRC = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "plot_helpers.py",
)
# Phase 1i: plot_helpers imports reader_labels flat in the sandbox (its host
# import is src.reader_labels). Copy it flat next to plot_helpers.py, or the
# sandbox figure code dies at import time with "No module named reader_labels".
_READER_LABELS_SRC = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "reader_labels.py",
)
# V9 M3: certified empirical causal batteries (staggered DiD, RD, IV/2SLS)
# re-exported by analysis_helpers via flat-import fallback inside Docker.
_EMPIRICAL_CAUSAL_DESIGNS_SRC = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "empirical_causal_designs.py",
)


def copy_sandbox_helpers(output_dir: str) -> tuple[list[str], str | None]:
    """Copy the flat-import helper modules the sandbox executes into output_dir.

    Phase 1i fix (round-1 record suite): the sandbox executes the generated
    code from the run directory, which imports analysis_helpers, plot_helpers,
    r_bridge and (through plot_helpers) reader_labels flat. This is the one
    producer of that copy set; scripts/scan_sandbox_imports.py declares the
    same files as first-party sandbox modules. Returns (copied_names,
    error_message); an OSError is reported, never raised.
    """
    copies = (
        (_HELPERS_SRC, "analysis_helpers.py"),
        (_R_BRIDGE_SRC, "r_bridge.py"),
        (_READER_LABELS_SRC, "reader_labels.py"),
        (_PLOT_HELPERS_SRC, "plot_helpers.py"),
        (_EMPIRICAL_CAUSAL_DESIGNS_SRC, "empirical_causal_designs.py"),
    )
    copied: list[str] = []
    try:
        for source, name in copies:
            if not os.path.exists(source):
                continue
            shutil.copy2(source, os.path.join(output_dir, name))
            copied.append(name)
    except OSError as exc:
        return copied, f"WARNING: Could not copy sandbox helpers: {exc}"
    return copied, None

# Required top-level keys in results.json for the PREDICTION task type
# (SPEC §4.3). This set is prediction-shaped: `all_models`, `top_features`
# and `subgroup_performance` do not exist in a psychometrics or causal
# results object. Do NOT apply it unconditionally — resolve the active
# task type's contract through Analyst._required_results_keys() instead
# (G4 / F-P5-PSY-SCHEMA-KEYS: applying this set to every task type
# injected a phantom "results.json is missing required keys: [...]" error
# into every psychometrics and causal run, which the Critic then read as
# a genuine analysis failure).
_REQUIRED_KEYS = {
    "best_model",
    "best_metric_value",
    "primary_metric",
    "all_models",
    "top_features",
    "subgroup_performance",
    "figures_generated",
    "tables_generated",
    "errors",
    "warnings",
}

# Fallback contract for task types whose TaskTemplate declares no
# required results keys: the two lists every downstream consumer reads.
_MINIMUM_REQUIRED_KEYS = {"errors", "warnings"}

# Per-task-type contracts known to the Analyst. This exists only because
# TaskTemplate does not yet expose a required-results-keys hook; once
# `get_required_results_keys()` lands on the templates (see
# src/task_template.py) this table should be deleted and the hook used
# for every task type.
_TASK_REQUIRED_KEYS: dict[str, set[str]] = {
    "prediction": _REQUIRED_KEYS,
}

# Block keys inside results.json["measurement_results"] are named
# "<METHOD_ID>_<label>" (e.g. "P1_ctt", "P6_invariance"). Used by the
# post-Analyst method-battery scope assertion (G3).
_METHOD_BLOCK_RE = re.compile(r"^([A-Za-z]+[0-9]+)")

# Default AUC threshold above which leakage is suspected (overridden by TaskTemplate)
_AUC_SUSPICION_THRESHOLD_DEFAULT = 0.95

# Backward-compatible alias for tests that import this constant
_AUC_SUSPICION_THRESHOLD = _AUC_SUSPICION_THRESHOLD_DEFAULT

# ---------------------------------------------------------------------------
# Error classification for targeted repair prompts (inspired by AutoResearchClaw)
# ---------------------------------------------------------------------------

_REPAIR_HINTS: dict[str, str] = {
    "ImportError": (
        "The error is an ImportError. Only use packages available in the sandbox: "
        "scikit-learn, xgboost, shap, pandas, numpy, matplotlib, seaborn. "
        "Do NOT import lightgbm — use xgboost instead."
    ),
    "MemoryError": (
        "The error is a MemoryError. Reduce memory usage: "
        "(1) set n_estimators ≤ 100 for RF/XGBoost; "
        "(2) set SHAP sample cap to ≤ 500 rows; "
        "(3) avoid storing large intermediate arrays."
    ),
    "ConvergenceWarning": (
        "The error involves convergence. Fix: "
        "increase MLP max_iter to 1000, add early_stopping=True; "
        "increase LogisticRegression max_iter to 2000."
    ),
    "FileNotFoundError": (
        "The error is a FileNotFoundError. "
        "All file paths MUST be ABSOLUTE. "
        "Use the paths from the ## Data File Paths section in the original prompt exactly."
    ),
    "NameError": (
        "The error is a NameError: the code references a variable before it is defined. "
        "Use ONLY names your own script defines; the traceback's 'Did you mean' line names the "
        "defined variable that was intended. Replace EVERY occurrence of the undefined name — "
        "including inside try/except fallback blocks, where the same typo often hides — and do not "
        "invent new names."
    ),
    "KeyError": (
        "The error is a KeyError, likely because the target column name was hardcoded as "
        "'target' or 'y'. The target column in train_y.csv is named after the ACTUAL outcome "
        "variable (e.g. 'X4EVRATNDCLG', 'X3TGPAMAT'). Read it dynamically: "
        "target_col = pd.read_csv('train_y.csv').columns[0]; "
        "train_y = pd.read_csv('train_y.csv')[target_col].values"
    ),
    "SHAPTimeout": (
        "SHAP computation timed out. Apply the fallback rule: "
        "skip SHAP for MLP and use the next-best non-MLP individual model for all SHAP outputs. "
        "Document the fallback in results.json.warnings."
    ),
    "ValueError": (
        "The error is a ValueError. Check: "
        "(1) that y arrays have the correct shape (1-D); "
        "(2) that label encoders are fit on train, then applied to test; "
        "(3) that no NaN values remain in the feature matrices."
    ),
    "TypeError": (
        "The error is a TypeError. Check: "
        "that all feature columns are numeric after encoding, "
        "and that sparse matrices are converted to dense where required by SHAP."
    ),
    "RuntimeError": (
        "Fix the runtime error shown in stderr. "
        "Wrap each model training block in a try/except that logs errors to "
        "results['errors'] and continues to the next model."
    ),
}


def _sanitize_nonfinite(
    obj: Any, path: str = "$"
) -> tuple[Any, list[str]]:
    """Replace non-finite reals (NaN/Inf) with None, returning the
    sanitized structure and the JSON-paths of every replacement.

    I3 (AERA_OPEN audit): a NaN follow-wave probe crashed
    ``json.dump(..., allow_nan=False)`` mid-stream, truncating
    results.json and killing the REVISING stage. Review hardening:
    matches ``numbers.Real`` rather than bare ``float`` so numpy
    float32/float64 scalars are caught and normalized to Python floats,
    and non-finite float dict KEYS (which also crash strict dumps) are
    sanitized too.
    """
    import numbers

    if isinstance(obj, bool):
        return obj, []
    if isinstance(obj, numbers.Real) and not isinstance(obj, int):
        v = float(obj)
        if v != v or v in (float("inf"), float("-inf")):
            return None, [path]
        return v, []
    if isinstance(obj, dict):
        out: dict = {}
        paths: list[str] = []
        for k, v in obj.items():
            k2 = k
            if (
                isinstance(k, numbers.Real)
                and not isinstance(k, (bool, int))
                and (float(k) != float(k) or float(k) in (float("inf"), float("-inf")))
            ):
                k2 = "non-finite-key"
                paths.append(f"{path}.<key>")
            out[k2], sub = _sanitize_nonfinite(v, f"{path}.{k2}")
            paths.extend(sub)
        return out, paths
    if isinstance(obj, list):
        out_l: list = []
        paths = []
        for i, v in enumerate(obj):
            clean, sub = _sanitize_nonfinite(v, f"{path}[{i}]")
            out_l.append(clean)
            paths.extend(sub)
        return out_l, paths
    return obj, []


def _classify_error(stderr: str) -> str:
    """Classify an execution error from stderr into a category for targeted repair."""
    s = stderr.lower()
    if "importerror" in s or "modulenotfounderror" in s or "no module named" in s:
        return "ImportError"
    if "memoryerror" in s or "out of memory" in s or "oom" in s:
        # Docker OOM-kill produces exit code 137 and "killed" in stderr/stdout
        return "MemoryError"
    if "convergencewarning" in s or "did not converge" in s or "max_iter" in s:
        return "ConvergenceWarning"
    if "filenotfounderror" in s or "no such file or directory" in s:
        return "FileNotFoundError"
    if "shap" in s and ("timeout" in s or "timeouterror" in s or "timed out" in s):
        return "SHAPTimeout"
    # Phase 1h round-1 F3: undefined names used to fall through to the generic
    # RuntimeError hint, so a repeated typo survived all regenerations (the
    # paired-dropout cell referenced train_y_use in its try AND its except
    # branches four times).
    if "nameerror" in s or ("name '" in s and "not defined" in s):
        return "NameError"
    if "keyerror" in s:
        return "KeyError"
    if "valueerror" in s:
        return "ValueError"
    if "typeerror" in s:
        return "TypeError"
    return "RuntimeError"


_NAME_ERROR_RE = re.compile(r"NameError: name '([^']+)' is not defined")
_DID_YOU_MEAN_RE = re.compile(r"Did you mean: '([^']+)'\?")


def _undefined_name_detail(stderr: str) -> str:
    """The undefined name and the traceback's own suggestion (F3).

    A NameError carried in the retry prompt must name WHAT is undefined and
    WHICH defined variable the interpreter suggests, or the model regenerates
    the same typo (round-1 paired-dropout cell: 4 attempts, same train_y_use).
    """
    text = str(stderr or "")
    match = _NAME_ERROR_RE.search(text)
    if match is None:
        return ""
    name = match.group(1)
    suggestion = _DID_YOU_MEAN_RE.search(text)
    if suggestion is not None:
        return (
            "The undefined name is "
            + repr(name)
            + "; the traceback suggests "
            + repr(suggestion.group(1))
            + ". Replace every occurrence of "
            + repr(name)
            + " with "
            + repr(suggestion.group(1))
            + " (including inside try/except fallback blocks)."
        )
    return (
        "The undefined name is "
        + repr(name)
        + "; define it before use or remove the reference, and check the "
        "try/except fallback blocks for the same name."
    )


#: Task types whose positivity guard is estimand-aware (Q46 round-3 supersession).
_POSITIVITY_GUARD_TASK_TYPES = ("causal_soo", "causal_itr")


def positivity_guard_contract_block(data_report: dict, research_spec: dict) -> str:
    """The Q46 estimand-aware positivity contract for causal Analyst prompts.

    Round-3 fix (Lead-approved Q46 supersession): the DE contract already
    measured positivity on the population the estimand describes and stored
    its record under data_report["positivity_guard"]. For an ATT the guard
    discards the treated-only off-support rows and records the restricted
    population; the Analyst must consume that record and must not recompute a
    pooled both-arms tail fraction and abort on it (round-3 ho_cau: the
    Analyst record said abort at 40.2% pooled while the guard passed on the
    treated-only population). For ATE/full-population estimands the historical
    both-arms diagnostic schema is unchanged.

    Returns the prompt block, or "" when the run is not a causal analysis.
    """
    family = str((research_spec or {}).get("task_type") or "")
    if family not in _POSITIVITY_GUARD_TASK_TYPES:
        return ""
    guard = (data_report or {}).get("positivity_guard")
    lines = [
        "",
        "## POSITIVITY GUARD - Q46 estimand-aware contract (mandatory)",
        "The causal data contract already measured positivity on the",
        "population this estimand describes and stored the record in",
        "data_report['positivity_guard'] (also causal_positivity.json).",
        "CONSUME that record before computing any positivity diagnostic of",
        "your own: do not recompute a pooled treated+control tail fraction",
        "as the decision measure and never abort the analysis on one.",
    ]
    if isinstance(guard, dict) and guard.get("decision") == "pass":
        estimand = str(guard.get("estimand") or "")
        lines += ["The guard PASSED: estimand=" + repr(estimand) + "."]
        if estimand == "ATT":
            lines += [
                "ATT: the guard discarded the treated-only off-support rows.",
                "Restrict the ATT analysis to the guard restricted population",
                "(" + str(guard.get("n_treated_used"))
                + " treated students; discarded "
                + str(guard.get("n_discarded_outside_control_support")) + ").",
                "Record results['positivity_diagnostics'] with:",
                "  source='q46_estimand_aware_guard', estimand='ATT',",
                "  decision='pass', guard_decision='pass',",
                "  n_treated_used, n_control_used,",
                "  n_discarded_outside_control_support, discard_rule,",
                "  restricted_population, tail_fraction_measured,",
                "  tail_fraction_meaning",
                "and keep any consumer keys you already computed (trim_thresholds,",
                "n_trimmed, n_after_trim, ps_min, ps_max). NEVER write",
                "decision='abort' for an ATT because a pooled tail fraction",
                "exceeds .10: the tail percentage is informational for an ATT.",
                "The ANALYZING seam preserves your record under",
                "results['positivity_diagnostics_analyst'] and rewrites the",
                "reconciled keys - so state your own record accurately.",
            ]
        else:
            lines += [
                "ATE/full-population: keep the historical both-arms diagnostic",
                "schema and the declared-overlap exclusions by arm; the ATE",
                "abort rule is unchanged. Record the guard record as the",
                "source of the decision, not a second pooled abort.",
            ]
    else:
        lines += [
            "No passing guard record is available on this run: compute the",
            "historical diagnostic but label it source='analyst_pooled' and",
            "do NOT claim the guard passed. A guard ABORT means the run cannot",
            "estimate this estimand; do not override it with a passing",
            "recomputation.",
        ]
    return "\n".join(lines) + "\n"

class Analyst(BaseAgent):
    """Trains, tunes, and evaluates an ML model battery on prepared HSLS:09 splits.

    Generates a Python analysis script via the LLM, executes it in a subprocess,
    reads results.json from the output directory, validates the schema, and flags
    suspicious AUC values.
    """

    MAX_RETRIES = 3
    #: Phase 1d section 6: retries for a CONTRACT violation -- the code exited 0
    #: but did not write its contracted results.json. Separate from MAX_RETRIES,
    #: which retries code that crashed.
    CONTRACT_RETRIES = 2
    # Generous timeout for code that includes SHAP computation (SPEC §4.3).
    # Class attribute so it stays patchable; the effective value comes from
    # _exec_timeout_s(), which lets config.yaml raise it without an edit here.
    EXEC_TIMEOUT_S = 600

    def _exec_timeout_s(self) -> int:
        """Execution timeout, widened when the battery is trained twice.

        600s fits one pass of the battery. It does NOT fit a journal-track
        run where the minority class falls below
        class_imbalance.minority_threshold, SMOTE triggers, and
        ablation_enabled trains the whole battery a second time to compare
        against it. That run timed out three times in a row -- three
        analyst calls, 21 minutes apart -- and each retry regenerated code
        that was never the problem.

        Doubling the work is a known, inspectable condition, so the budget
        follows it rather than making the operator discover the ceiling.
        """
        config = getattr(self, "config", None) or {}
        pipeline = config.get("pipeline") or {}
        configured = pipeline.get("analysis_exec_timeout_s")
        if isinstance(configured, (int, float)) and configured > 0:
            return int(configured)

        timeout = int(self.EXEC_TIMEOUT_S)
        imbalance = config.get("class_imbalance") or {}
        if imbalance.get("ablation_enabled"):
            timeout *= 2
        return timeout

    def _analyst_max_tokens(self) -> int:
        """Respect configured per_stage_max_tokens.analyst under V7."""
        if bool((((getattr(self, "config", None) or {}).get("v7")) or {}).get("enabled", False)):
            return max(16000, int(getattr(self, "max_tokens", 0) or 0))
        return 16000

    def run(
        self,
        data_report: dict | None = None,
        research_spec: dict | None = None,
        revision_instructions: str | None = None,
        **kwargs: Any,
    ) -> dict:
        report = data_report if data_report is not None else self.ctx.data_report
        spec = research_spec if research_spec is not None else self.ctx.research_spec

        if report is None:
            raise ValueError("data_report is required but not found in kwargs or context")
        if spec is None:
            raise ValueError("research_spec is required but not found in kwargs or context")

        # Copy deterministic helpers into output_dir so generated code can import
        # them flat (analysis_helpers, plot_helpers, r_bridge, reader_labels).
        _copied, helper_error = copy_sandbox_helpers(self.ctx.output_dir)
        if helper_error:
            self.ctx.log.append({
                "timestamp": __import__("datetime").datetime.utcnow().isoformat(),
                "agent": self.agent_name,
                "message": helper_error,
            })

        user_message = self._build_user_message(report, spec, revision_instructions)
        prompt_message = self._with_generated_script_guard(user_message)
        analyst_max_tokens = self._analyst_max_tokens()
        llm_response = self._call_llm_for_code(prompt_message, max_tokens=analyst_max_tokens)

        try:
            code = self._extract_code_block(llm_response)
        except ValueError:
            # LLM omitted code fences — re-prompt explicitly
            llm_response = self._call_llm_for_code(
                prompt_message
                + "\n\nIMPORTANT: Your previous response contained no ```python code block. "
                "You MUST output your complete Python solution inside a ```python ... ``` fence. "
                "Start your response with ```python on the first line.",
                max_tokens=analyst_max_tokens,
            )
            code = self._extract_code_block(llm_response)
        last_response = llm_response
        self._log_code_block_choice(llm_response, code)

        # V6 (audit issue 6): clear the artifacts this stage is contracted
        # to produce BEFORE running the code. _read_results prefers a
        # results.json on disk over anything in the model's response, which
        # is the right call -- the file was written by code that ran, and
        # the response text was not. But the presence check could not tell
        # THIS attempt's file from a previous revision cycle's file: if the
        # rerun crashed, the stale file was read back and re-attributed to
        # the failed attempt, so a Critic could score last cycle's numbers
        # and may even PASS them. Clearing first makes the preference safe.
        self._clear_stage_outputs()

        # Execute with up to MAX_RETRIES retry attempts on failure
        for attempt in range(self.MAX_RETRIES + 1):
            exec_result = self.execute_code(code, timeout_s=self._exec_timeout_s())
            if exec_result["returncode"] == 0:
                break
            if attempt == self.MAX_RETRIES:
                self.ctx.errors.append(
                    f"Analyst: code execution failed after {self.MAX_RETRIES + 1} "
                    f"attempts. Last stderr: {exec_result['stderr'][:500]}"
                )
                break
            partial_results = self._read_partial_results()
            fix_message = self._build_fix_message(code, exec_result, attempt + 1, partial_results)
            fix_response = self._call_llm_for_code(fix_message, max_tokens=analyst_max_tokens)
            last_response = fix_response
            try:
                fixed_code = self._extract_code_block(fix_response)
            except ValueError:
                # LLM returned no new code block — stop retrying
                break
            if self._fix_is_partial(fixed_code, code):
                # Phase 1i round-2 ho_cau: a retry answer can be a patch that
                # references names from the script it edits (the executed
                # "patch" failed at once with "name 'df_m1' is not defined").
                # The pipeline executes the extracted block as a complete
                # program, so ask once for the complete corrected script.
                self.ctx.log.append({
                    "timestamp": datetime.utcnow().isoformat(),
                    "agent": self.agent_name,
                    "message": (
                        "Analyst retry returned a partial patch ("
                        + str(len(fixed_code))
                        + " chars vs "
                        + str(len(code))
                        + "); asking for the complete script"
                    ),
                })
                complete_message = (
                    fix_message
                    + "\n\nIMPORTANT: your previous reply was a partial "
                    "patch or snippet. Return the COMPLETE corrected Python "
                    "script, self-contained and runnable as one program, in "
                    "one python fenced block. Do not return a diff."
                )
                complete_response = self._call_llm_for_code(complete_message, max_tokens=analyst_max_tokens)
                last_response = complete_response
                try:
                    fixed_code = self._extract_code_block(complete_response)
                except ValueError:
                    break
            code = fixed_code

        # A1: execution status gates whether the model's own response may
        # be used as a source of metrics. An empty stdout with a non-zero
        # return code is what a timeout looks like, and it is precisely
        # when the response text is least trustworthy.
        execution_ok = exec_result["returncode"] == 0 and bool(
            exec_result.get("stdout", "").strip()
        )
        execution_detail = (
            f"returncode={exec_result['returncode']}, "
            f"stdout={'empty' if not exec_result.get('stdout', '').strip() else 'present'}, "
            f"stderr={exec_result.get('stderr', '')[:300]}"
        )
        if not execution_ok:
            self.ctx.errors.append(
                f"Analyst: analysis execution did not succeed ({execution_detail}). "
                "Metrics were not taken from the response text."
            )

        # Phase 1d section 6: an analysis that exits 0 but does not write its
        # contracted artifact is a FAILURE, not a success. Two p1j cells
        # (causal_itr r2, x1mtheff_x4college r1) died with
        #   results.json was not written and could not be parsed from LLM output
        # and the retry loop above never fired, because it only inspects the
        # exit code. Classify the contract violation, retry with a targeted
        # message (which file, which keys, how to write it), and record the
        # attempts so the run packet says what happened.
        contract_record: dict[str, Any] | None = None
        if execution_ok:
            state, _ = self._results_artifact_state()
            if state != "ok":
                code, last_response, exec_result, contract_record = (
                    self._run_contract_retries(user_message, code, state)
                )
                execution_ok = exec_result["returncode"] == 0 and bool(
                    exec_result.get("stdout", "").strip()
                )
                execution_detail = (
                    f"returncode={exec_result['returncode']}, "
                    f"stdout={'empty' if not exec_result.get('stdout', '').strip() else 'present'}, "
                    f"stderr={exec_result.get('stderr', '')[:300]}"
                )
                self._write_contract_record(contract_record)
                if not execution_ok:
                    self.ctx.errors.append(
                        "Analyst: analysis execution did not succeed after the "
                        f"results-artifact retry ({execution_detail}). "
                        "Metrics were not taken from the response text."
                    )

        results = self._read_results(
            last_response,
            execution_ok=execution_ok,
            execution_detail=execution_detail,
            contract_class=(contract_record or {}).get("classification"),
        )
        results = self._verify_figures_on_disk(results)
        results = self._validate_results(results)
        # G3: deterministic post-Analyst scope assertion against the
        # locked spec (no-op unless the spec declares a method_battery).
        results = self._check_method_battery_scope(results, spec)

        # Persist to disk. allow_nan=False: NaN/Infinity are NOT valid
        # JSON — Python emits bare `NaN` tokens that json.load accepts
        # but strict parsers reject (a sparse-matrix CTT run produced 47
        # NaN item stats this way). I3 (AERA_OPEN audit): a NaN that
        # slips through must NOT crash the stage — json.dump STREAMS
        # into the open file, so the raise left a truncated, invalid
        # results.json on disk and the whole REVISING stage fell over,
        # discarding an otherwise-correct revision. Sanitize non-finite
        # floats to null (recording each path in warnings), serialize to
        # a string first, and only then touch the file.
        results, nonfinite_paths = _sanitize_nonfinite(results)
        if nonfinite_paths:
            # The sandbox-written file may carry warnings as a non-list
            # (review finding: a string here crashed the append).
            w = results.get("warnings")
            if not isinstance(w, list):
                results["warnings"] = [str(w)] if w else []
            results["warnings"].append(
                "Non-finite values (NaN/Inf) recorded as null at: "
                + ", ".join(nonfinite_paths[:20])
                + (" ..." if len(nonfinite_paths) > 20 else "")
            )
            self.ctx.log.append(
                {
                    "timestamp": datetime.utcnow().isoformat(),
                    "agent": self.agent_name,
                    "message": (
                        f"Sanitized {len(nonfinite_paths)} non-finite "
                        "value(s) to null before serializing results.json "
                        "(I3 guard)"
                    ),
                }
            )
        serialized = json.dumps(results, indent=2, allow_nan=False)
        results_path = os.path.join(self.ctx.output_dir, "results.json")
        with open(results_path, "w", encoding="utf-8") as f:
            f.write(serialized)

        return results

    # ------------------------------------------------------------------
    # Message builders
    # ------------------------------------------------------------------


    _DISPLAY_DATA_CONTRACT = {
    "prediction": [
        "REQUIRED ANALYSIS OUTPUT (used by the deterministic display fallback;",
        "  these are numbers, not figures):",
        "  results['roc_curves'] = {model_name: {fpr: [...], tpr: [...],",
        "  auc: <float>, auc_ci_lower: <float|null>, auc_ci_upper: <float|null>,",
        "  precision: [...], recall: [...], pr_auc: <float|null>}} for every",
        "  model in results['all_models'], INCLUDING results['best_model'].",
        "  Compute them from the held-out test predictions you already have for",
        "  the model metrics, with sklearn.metrics.roc_curve,",
        "  sklearn.metrics.precision_recall_curve and sklearn.metrics.auc, and",
        "  store them before writing results.json. ALSO record the per-model",
        "  row arrays the one calculator reads: results['test_predictions'] =",
        "  {y_true: [...], models: {model_name: [score, ...], ...},",
        "  partition: 'test'} -- the true label and EVERY model's score on the",
        "  same held-out test rows. The pipeline computes every model's AUC, its",
        "  95% CI and its ROC/PR curve from that record with one method; without",
        "  it the table prints the analysis's own all_models numbers and the",
        "  figure keeps the recorded arrays. If neither a per-model record nor",
        "  roc_curves exists the required ROC/PR figure cannot be drawn and the",
        "  run blocks with required_display_missing.",
        "roc_pr_plot: curves = list (<=4 models) of {name, fpr, tpr, auc,",
        "  auc_ci_lower, auc_ci_upper, recall, precision, pr_auc,",
        "  pr_auc_ci_lower, pr_auc_ci_upper}; compute the curves from the",
        "  held-out test predictions with sklearn.metrics.roc_curve and",
        "  precision_recall_curve. Pass base_rate = the test positive rate.",
        "calibration_plot: bins = equal-frequency deciles of the CALIBRATED",
        "  predicted risk (results.calibration['bins'] from",
        "  calibrated_probability_pipeline), rows {predicted, observed, n,",
        "  ci_lower, ci_upper}; the plotted series is the calibrated",
        "  probability scale, so pass prediction_scale='calibrated'. A raw",
        "  series may be drawn only with prediction_scale='raw' (the helper",
        "  then labels the note raw); never plot raw bins as calibration.",
        "  calibration_intercept and calibration_slope are the calibrated",
        "  metrics. record results['calibration'] = block['calibration'] (the",
        "  canonical calibrated block: model, prediction_scale='calibrated',",
        "  brier_base_rate, calibrated bins, and the raw block nested and",
        "  labelled raw). NEVER assign a raw compute_calibration_metrics",
        "  block to results['calibration']: the Writer/Critic/release read",
        "  that key and would report the model as worse than a constant.",
        "attribution_plot: features = results.top_features rows with a",
        "  readable registry label and shap_mean_abs (mean |SHAP|, log-odds",
        "  unit); a bar chart, not a beeswarm. Record results['shap_sample_n']",
        "  = the number of rows the SHAP values were actually computed on",
        "  (after any cap/subsample; e.g. 1,000 of the test split), then",
        "  pass n = results['shap_sample_n'] and partition_n = the size of",
        "  the plotted partition (len(test_y) / data_report['n_test']), never",
        "  len(test_predictions) and never the analytic n. The note and",
        "  sidecar then disclose both 'a random subsample of N of the M test",
        "  rows'; never describe the subsample as the test split.",
        "partial_dependence_plot is appendix-only: one small-multiples figure",
        "  with panels {feature, x, y, rug, x_label}.",
    ],
    "causal_soo": [
        "forest_plot: rows = one per estimator from results.estimates",
        "  {label (method name), estimate (point_estimate), ci_lower,",
        "  ci_upper, n}. This is the key-result figure.",
        "love_plot: rows = {variable (registry label), level (level label),",
        "  smd_pre, smd_post} from results.balance_diagnostics (the",
        "  propensity-model balance map); convert raw covariate keys to",
        "  registry labels - the helper refuses raw codes.",
        "overlap_plot: groups = exactly two keys (treated / comparison) with",
        "  the raw estimated propensity-score arrays; pass",
        "  trim_bounds=results.positivity_diagnostics.trim_thresholds.",
        "  The arrays are not in results.json by default: save them under",
        "  results['propensity_scores'] = {'treated': [...], 'comparison':",
        "  [...]} so the deterministic display fallback can render the figure.",
    ],
    "causal_itr": [
        "policy_values_plot: values = [{label: 'Learned rule', value:",
        "  results.estimates.M7.policy_value}, {label: 'Treat all', value:",
        "  value_treat_all}, {label: 'Treat none', value: value_treat_none},",
        "  {label: 'Best constant rule', value: max(treat_all, treat_none)}];",
        "  include ci_lower/ci_upper where recorded (the value-gain row has",
        "  a recorded CI). Use the word value only where the spec allows;",
        "  for the reframed associational spec label the axis as the",
        "  estimated probability of college attendance.",
        "policy_tree_plot: rule must be a STRUCTURED dict, not the text:",
        "  {feature (registry label), threshold, unit_label, left, right}",
        "  with leaves {leaf: true, action, value, n}. Parse the fitted tree",
        "  in the analysis, or call",
        "  plot_helpers.policy_rule_from_text(results.estimates.M6.policy_rule_text,",
        "  feature_labels={code: label}, class_actions={1: 'Prioritize', 0:",
        "  'Do not prioritize'}) and pass its result. Record leaf values if",
        "  the analysis has them.",
    ],
    "psychometrics": [
        "psychometric_info_plot: curves = [{label, theta,",
        "  information}] from results.measurement_results.P4_grm",
        "  (theta_grid, test_information), mode='information'; OR curves of",
        "  {label, theta, se} with mode='se'. All curves share one mode,",
        "  <=5 curves. For the invariance spec there is no P4_grm block:",
        "  use the conditional SE/information the ladder or CFA can supply,",
        "  else record not_estimable.",
        "loadings_dotplot: items = results.measurement_results.P3_cfa.loadings",
        "  rows {item: registry label, loading: est_std, ci_lower, ci_upper}",
        "  (CI = est_std -/+ 1.96*se); optional appendix figure.",
        "dif_dotplot: items = results.measurement_results.P5_dif.<group>",
        "  rows {item: registry label, effect: delta_pseudo_r2, flagged};",
        "  the flagging thresholds are drawn by the helper. Pass",
        "  dif_record=results['measurement_results']['P5_dif']: the helper",
        "  derives each facet's n from the recorded DIF analyses themselves",
        "  (P5_dif[<group>]['n']) and writes it into the note and sidecar.",
        "  NEVER pass facet_ns by hand and never use the analytic n or the",
        "  group-sum n: the round-1 psy_hsls figure recorded n=19,125 for",
        "  both facets where the recorded analyses used n=18,472 and 7,694.",
        "DIF recorded n: call",
        "  analysis_helpers.psy_dif(items_df, group, levels=<compared grouping",
        "  levels>) - the helper applies the level restriction itself and its",
        "  returned n/groups describe the listwise rows the models actually",
        "  analysed. Assign the returned block unchanged. NEVER overwrite",
        "  dif['n'] (not with len(sub_items), not with the analytic n):",
        "  round-2 psy_hsls set dif['n'] = len(sub_items), so the paper text",
        "  printed 7,977 while the figure note printed 7,694 for one",
        "  analysed sample.",
        "TABLES need data in results.json too: psy_tab1_items requires a",
        "  response distribution per item - add",
        "  items[i]['response_distribution'] = percentage (or frequency) per",
        "  response category to results.measurement_results.P1_ctt;",
        "  psy_tab0_invariance requires the ladder stages under",
        "  results.measurement_results.P6_invariance.<group>",
        "  (steps: [{step, delta_chisq, delta_cfi, delta_rmsea, decision}]).",
    ],
}

    def _display_contract_block(self, research_spec: dict) -> str:
        """Phase 1e section 3.1/3.2: required displays are produced in analysis.

        The locked spec declares its required displays with stable ids and the
        certified helper that renders each one. Figures go through
        src/plot_helpers.py (copied flat into the output dir), which writes a
        vector PDF and a recorded sidecar; the pipeline assembles and checks
        them. A display whose data do not exist must be recorded as
        not_estimable, never fabricated.
        """
        displays = []
        if isinstance(research_spec, dict):
            displays = research_spec.get("required_displays") or []
        if not isinstance(displays, list):
            return ""
        figures = [
            item for item in displays
            if isinstance(item, dict) and str(item.get("kind")) == "figure"
        ]
        # Phase 1j WP5: figures whose data the analysis engine records are drawn
        # by the pipeline from the engine's records (figure_contract
        # ENGINE_FIGURE_HELPERS); the Analyst does not draw them.
        engine_kind = {"causal_soo": "causal", "psychometrics": "psychometrics"}.get(
            str((research_spec or {}).get("task_type") or "") if isinstance(research_spec, dict) else ""
        )
        try:
            from src.figure_contract import ENGINE_FIGURE_HELPERS

            engine_helpers = ENGINE_FIGURE_HELPERS.get(engine_kind or "", frozenset())
        except Exception:  # noqa: BLE001 - never lose the prompt over a displays module
            engine_helpers = frozenset()
        engine_figures = [item for item in figures if str(item.get("helper") or "") in engine_helpers]
        figures = [item for item in figures if item not in engine_figures]
        tables = [
            item for item in displays
            if isinstance(item, dict) and str(item.get("kind")) == "table"
        ]
        if not figures and not tables and not engine_figures:
            return ""
        lines = [
            "",
            "## REQUIRED DISPLAYS (Phase 1e sections 3.1-3.2)",
            "The locked research spec declares the displays this study must",
            "produce. Figures are produced DURING this analysis through the",
            "certified helper named in the spec entry; tables are generated by",
            "the pipeline from results.json, so their numbers must exist there.",
        ]
        if engine_figures:
            lines += [
                "",
                "Drawn by the pipeline from the analysis engine's records -- do NOT",
                "draw these and do NOT compute their arrays (the engine records the",
                "estimates, covariate balance, propensity scores and measurement",
                "blocks they need): "
                + ", ".join(repr(str(item.get("id"))) for item in engine_figures) + ".",
            ]
        if figures:
            lines += [
                "",
                "For each required FIGURE, import plot_helpers and call the named",
                "helper exactly once, with out_dir=OUTPUT_DIR and the display id:",
                "  import os, plot_helpers",
                "  plot_helpers.apply_style()",
                "  plot_helpers.<helper>(<data>, out_dir=os.environ.get('OUTPUT_DIR', '.'),",
                "      id='<id>', model='<model display name>', estimand='<estimand>',",
                "      sample='<sample>', partition='<partition>', n=<n>, ...)",
                "Required figures (id, helper, estimand):",
            ]
            for item in figures:
                signature = ""
                helper_name = str(item.get("helper") or "")
                try:  # the signature is the contract; show it to the model
                    from src import plot_helpers as _plot_helpers
                    helper = getattr(_plot_helpers, helper_name)
                    import inspect as _inspect
                    signature = str(_inspect.signature(helper))
                except Exception:  # noqa: BLE001 - optional aid only
                    signature = ""
                lines.append(
                    "- id=" + repr(str(item.get("id")))
                    + " helper=" + repr(helper_name)
                    + (" signature=" + signature if signature else "")
                    + " estimand=" + repr(str(item.get("estimand")))
                    + " title=" + repr(str(item.get("title")))
                )
            lines += [
                "The helper writes <id>.pdf and fig_<id>.json in OUTPUT_DIR and",
                "records model/estimand/sample-or-partition/n/values. Do NOT draw",
                "these figures by hand, do NOT write a placeholder sidecar, and do",
                "NOT paste raw variable codes into labels (the helper refuses them;",
                "pass registry labels or let it convert model names). If a required",
                "figure's data do not exist in this analysis, write",
                "results['display_status']['<id>'] = {'status': 'not_estimable',",
                "'reason': '<why>'} and do not fabricate a plot.",
                "Optional appendix figures are listed with required=false and are",
                "not needed for release.",
            ]
        family = ""
        if isinstance(research_spec, dict):
            family = str(research_spec.get("task_type") or "")
        contract = list(Analyst._DISPLAY_DATA_CONTRACT.get(family) or [])
        if contract and dataset_texts.is_generated(
            getattr(getattr(self, "ctx", None), "dataset_name", None)
        ):
            contract_text = "\n".join(contract)
            swaps: tuple[tuple[str, str], ...] = ()
            if family == "causal_itr":
                swaps = (
                    (
                        "  for the reframed associational spec label the axis as the\n"
                        "  estimated probability of college attendance.",
                        "  for a reframed associational spec label the axis as the\n"
                        "  estimated outcome under the rule.",
                    ),
                )
            elif family == "psychometrics":
                swaps = (
                    (
                        "  NEVER pass facet_ns by hand and never use the analytic n or the\n"
                        "  group-sum n: the round-1 psy_hsls figure recorded n=19,125 for\n"
                        "  both facets where the recorded analyses used n=18,472 and 7,694.",
                        "  NEVER pass facet_ns by hand and never substitute the analytic n or\n"
                        "  the group-sum n for the listwise analysed n of each DIF facet.",
                    ),
                    (
                        "  dif['n'] (not with len(sub_items), not with the analytic n):\n"
                        "  round-2 psy_hsls set dif['n'] = len(sub_items), so the paper text\n"
                        "  printed 7,977 while the figure note printed 7,694 for one\n"
                        "  analysed sample.",
                        "  dif['n'] (not with len(sub_items), not with the analytic n), or\n"
                        "  the paper text and the figure note will disagree on the analysed n.",
                    ),
                )
            for old, new in swaps:
                found = contract_text.count(old)
                if found != 1:
                    raise registry_resolver.RunRegistryError(
                        "Analyst._DISPLAY_DATA_CONTRACT["
                        + repr(family)
                        + "] holds "
                        + repr(old[:60])
                        + " "
                        + str(found)
                        + " times, expected 1; the display contract changed after its "
                        "generated-run words were written."
                    )
                contract_text = contract_text.replace(old, new, 1)
            contract = contract_text.splitlines()
        if contract:
            lines += [
                "",
                "DATA CONTRACT for this study type (the helpers raise if the",
                "shape is wrong; derived arrays not in results.json must be",
                "computed in this analysis and saved under the stated keys):",
            ] + ["- " + line for line in contract]
        # Phase 1f section 4.1: the display producer registry's machine-readable
        # array contract, generated from the same registry the spec-lock gate
        # and the host-side fallback read.
        try:
            from src.figure_contract import analyst_display_contract_block, spec_family

            # Phase 1j WP5: the registry is keyed by display family ("causal",
            # "itr", "psychometric"), not task type; passing the task type left
            # this block empty for every study type except prediction.
            registry_block = analyst_display_contract_block(spec_family(research_spec))
        except Exception:  # noqa: BLE001 - never lose the prompt over a displays module
            registry_block = ""
        if registry_block:
            lines += [
                "",
                "DISPLAY PRODUCER REGISTRY (every required display id must have",
                "these result arrays recorded; the host-side fallback builds the",
                "display from them):",
                registry_block,
            ]
        if tables:
            lines += [
                "",
                "Required tables (numbers must be present in results.json):",
            ]
            for item in tables:
                lines.append(
                    "- id=" + repr(str(item.get("id")))
                    + " title=" + repr(str(item.get("title")))
                )
        return "\n".join(lines) + "\n"

    def _build_user_message(
        self,
        data_report: dict,
        research_spec: dict,
        revision_instructions: str | None,
    ) -> str:
        message = self._build_user_message_impl(
            data_report, research_spec, revision_instructions
        )
        message += positivity_guard_contract_block(data_report, research_spec)
        return message + self._display_contract_block(research_spec)

    def _build_user_message_impl(
        self,
        data_report: dict,
        research_spec: dict,
        revision_instructions: str | None,
    ) -> str:
        output_dir = self.ctx.output_dir
        # Inject pipeline configuration (MLP toggle, class imbalance settings)
        mlp_enabled = self.config.get("pipeline", {}).get("mlp_enabled", True)
        imbalance_cfg = self.config.get("class_imbalance", {})

        # causal_did: split-less panel contract — the prediction-shaped
        # file list below would be a lie (no train/test CSVs exist), and
        # the first live run showed the LLM GUESSES a filename when the
        # panel is not named explicitly (F-B1-ANALYST-PANEL-FILENAME:
        # it tried analytic_panel.csv; DataEngineer writes
        # panel_analytic.csv).
        if research_spec.get("task_type") == "causal_did":
            parts = [
                "## Data Report",
                "```json",
                json.dumps(data_report, indent=2),
                "```",
                "",
                "## Research Specification",
                "```json",
                json.dumps(research_spec, indent=2),
                "```",
                "",
                "## Data File Path (EXACT — do not guess or rename)",
                f"- analytic panel: `{os.path.join(output_dir, 'panel_analytic.csv')}`",
                "",
                "There is NO train/test split in DiD mode — the estimator runs "
                "on the full panel. Load exactly this file.",
                "",
                "## Analysis Helpers (REQUIRED — import and use these, do NOT reimplement)",
                "`analysis_helpers.py` is available in your working directory.",
                "```python",
                "import analysis_helpers",
                "core = analysis_helpers.did_gap_in_gaps(df, outcome_col, group_col, post_col)",
                "probe = analysis_helpers.did_placebo_follow_wave(df, base_col, follow_col, group_col, post_col)",
                "```",
                "",
                f"Write results.json to `{os.path.join(output_dir, 'results.json')}` "
                "conforming to the schema in your system prompt.",
            ]
            if revision_instructions:
                parts += ["", "## Revision Instructions", revision_instructions]
            return "\n".join(parts)

        parts = [
            "## Configuration",
            f"- mlp_enabled: {str(mlp_enabled).lower()}",
            f"- minority_threshold: {imbalance_cfg.get('minority_threshold', 0.20)}",
            "",
            # Phase 1j batch 47 (class B, what the Analyst is told): name the
            # model and the scale of the training probabilities, and keep the
            # calibration pipeline's threshold block out of this key. In dev
            # round 110 that block replaced this record and nothing named the
            # rule of the threshold every model's metrics used.
            "DECISION THRESHOLD (section 6/H20; required for any thresholded metric):",
            "  compute it ONCE on the TRAINING set with",
            "  analysis_helpers.decision_threshold_from_training(y_train, train_prob,",
            "  capacity=<the capacity the locked spec states, else None>,",
            "  model_name=<the model whose training probabilities train_prob holds>,",
            "  prediction_scope=<'in_sample' when that model was fitted on these same",
            "  training rows, 'out_of_fold' when the probabilities come from held-out",
            "  folds>) and pass the SAME threshold to classification_metrics for EVERY",
            "  model. Record results['decision_threshold'] = {threshold, rule, n_train,",
            "  train_base_rate, flag_rate_train} and state the rule in Methods. Never",
            "  overwrite results['decision_threshold'] with the calibration pipeline's",
            "  threshold block: that block stays at",
            "  results['probability_calibration']['threshold']. A 0.50 threshold is",
            "  allowed only when the locked spec says why; at a low base rate it flags",
            "  nobody and its precision/recall are meaningless.",
            "",
        ]
        # Phase 1j batch 54c (class B, what the Analyst is told): a run with
        # its own registry declares no replicate weights, so replace the
        # replicate-weight (BRR) block with the unweighted-estimates block;
        # without one, keep the message byte for byte as before.
        if getattr(self.ctx, "run_registry", None):
            parts += [
                "UNWEIGHTED ESTIMATES:",
                "  this run's registry declares no replicate weights, so no weighted",
                "  or replicate-variance estimate is made. Never call the unweighted",
                "  analytic sample representative of a population.",
            ]
        else:
            # The fix trial (2026-11-10, owner-approved wording change): this
            # block was headed "TABLE 1 WITH BRR STANDARD ERRORS" and asked for
            # "every Table 1 population descriptor". No table of the paper
            # prints the payload (no display builder reads table1_brr), and
            # both causal papers released in round 2 wrote that Table 1 uses
            # BRR replicate weights.
            parts += [
                "WEIGHTED DESCRIPTIVES WITH BRR STANDARD ERRORS (section 6/Q30; every HSLS spec):",
                "  analytic_input.csv carries the source row key and the replicate",
                "  family that matches the analysis wave; data_manifest.json ['brr']",
                "  names family, full_sample_weight, row_key and replicate_columns.",
                "  Compute every weighted population descriptor with",
                "  analysis_helpers.table1_brr(frame, variables, weight_col=...,",
                "  replicate_columns=..., group_col=...) (or weighted_mean_brr for a",
                "  single scalar) and save results['table1_brr'] = the payload.",
                "  The payload is a record only: no table of the paper prints it, so",
                "  never call it Table 1 and never write that a table reports it.",
                "  State the weight and the replicate family in Methods; never call an",
                "  unweighted analytic sample nationally representative.",
            ]
        parts += [
            f"- smote_random_state: {imbalance_cfg.get('smote_random_state', 42)}",
            f"- smote_k_neighbors: {imbalance_cfg.get('smote_k_neighbors', 5)}",
            f"- fbeta_beta: {imbalance_cfg.get('fbeta_beta', 2)}",
            f"- ablation_enabled: {str(imbalance_cfg.get('ablation_enabled', True)).lower()}",
            "",
            "## Data Report",
            "```json",
            json.dumps(data_report, indent=2),
            "```",
            "",
            "## Research Specification",
            "```json",
            json.dumps(research_spec, indent=2),
            "```",
            "",
            "## Data File Paths",
            f"- train_X: `{os.path.join(output_dir, 'train_X.csv')}`",
            f"- train_y: `{os.path.join(output_dir, 'train_y.csv')}`",
            f"- test_X:  `{os.path.join(output_dir, 'test_X.csv')}`",
            f"- test_y:  `{os.path.join(output_dir, 'test_y.csv')}`",
            f"- test_protected (subgroup labels, pre-encoding): "
            f"`{os.path.join(output_dir, 'test_protected.csv')}`",
            "",
            "**CRITICAL: The target column in train_y.csv/test_y.csv is named after the "
            f"actual outcome variable (`{research_spec.get('outcome_variable', 'UNKNOWN')}`), "
            "NOT 'target'. Load it as:**",
            "```python",
            "train_y_df = pd.read_csv(train_y_path)",
            "target_col = train_y_df.columns[0]  # actual variable name",
            "train_y_arr = train_y_df[target_col].values",
            "```",
            "",
            "## Analysis Helpers (REQUIRED — import and use these, do NOT reimplement)",
            "`analysis_helpers.py` is available in your working directory "
            "(the orchestrator copies it in before your code runs).",
            "```python",
            "import analysis_helpers",
            "",
            "# SHAP — always use safe_shap_values; never call explainer.shap_values() directly",
            "shap_vals = analysis_helpers.safe_shap_values(explainer, X_shap)",
            "",
            "# SHAP plots",
            "saved = analysis_helpers.save_shap_plots(shap_vals, X_shap, output_dir)",
            "",
            "# PDP plots (top 3 features by mean |SHAP|)",
            "saved += analysis_helpers.save_pdp_plots(model, train_X, top_feat_names, output_dir)",
            "",
            "# Subgroup analysis — ALWAYS use this; never reconstruct from test_X columns",
            "subgroup_results = analysis_helpers.run_subgroup_analysis(",
            "    model, test_X, test_y_arr, 'test_protected.csv',",
            "    research_spec['subgroup_analyses'], is_classification, warnings_list",
            ")",
            "",
            "# Bootstrap CI",
            "ci_lower, ci_upper = analysis_helpers.bootstrap_ci(y_true, y_pred, metric_fn)",
            "```",
            "",
            "## Output Directory",
            f"`{output_dir}`",
            "",
            "## Task",
            (
                "Generate Python analysis code that trains the model battery "
                "(see Configuration section above for mlp_enabled and class_imbalance settings), "
                "tunes hyperparameters via 5-fold inner CV on the training set only, "
                "builds StackingEnsemble from the tuned base models, evaluates all models "
                "on the held-out test set, applies SMOTE if class imbalance is detected "
                "(with ablation comparison if enabled), computes SHAP interpretability "
                "outputs for the best individual model (StackingEnsemble excluded from SHAP), "
                "generates all required figures and CSVs, and writes results.json to the "
                "Output Directory above. "
                "Use absolute paths for all file writes — do NOT rely on the working directory."
            ),
        ]
        task_type = str(research_spec.get("task_type") or "")
        if task_type in CAUSAL_FRAME_TASK_TYPES and task_type != "causal_did":
            parts += causal_frame_prompt_lines(output_dir)
        if revision_instructions:
            parts += [
                "",
                "## Revision Instructions from Critic",
                revision_instructions,
            ]
        return "\n".join(parts)

    def _build_fix_message(
        self,
        code: str,
        exec_result: dict,
        attempt: int,
        partial_results: dict | None = None,
    ) -> str:
        error_type = _classify_error(exec_result["stderr"])
        if error_type == "KeyError" and dataset_texts.is_generated(
            getattr(getattr(self, "ctx", None), "dataset_name", None)
        ):
            hint = (
                "The error is a KeyError, likely because the target column name was hardcoded as "
                "'target' or 'y'. The target column in train_y.csv is named after the ACTUAL outcome "
                "variable from research_spec. Read it dynamically: "
                "target_col = pd.read_csv('train_y.csv').columns[0]; "
                "train_y = pd.read_csv('train_y.csv')[target_col].values"
            )
        else:
            hint = _REPAIR_HINTS.get(error_type, _REPAIR_HINTS["RuntimeError"])

        # Use last 3K of stderr (AutoResearchClaw pattern) for maximum context
        stderr_snippet = exec_result["stderr"][-3000:]
        stdout_snippet = exec_result["stdout"][-500:]

        parts = [
            f"The Python analysis code failed (attempt {attempt}/{self.MAX_RETRIES}).",
            "",
            f"**Error type: {error_type}**",
            f"**Targeted fix required:** {hint}",
            "",
            "## Failed Code",
            f"```python\n{code}\n```",
            "",
            "## stderr (last 3 000 chars)",
            f"```\n{stderr_snippet}\n```",
        ]
        if error_type == "NameError":
            undefined_detail = _undefined_name_detail(
                exec_result.get("stderr", "")
            )
            if undefined_detail:
                parts.insert(4, "")
                parts.insert(5, "**Undefined name:** " + undefined_detail)

        if stdout_snippet.strip():
            parts += [
                "",
                "## stdout (last 500 chars)",
                f"```\n{stdout_snippet}\n```",
            ]

        # If partial results were written before the crash, tell the LLM to preserve them
        if partial_results and partial_results.get("all_models"):
            completed_models = list(partial_results["all_models"].keys())
            parts += [
                "",
                "## Partial Results Already Written",
                f"These models already completed and are in results.json: {completed_models}.",
                "Preserve them — do NOT re-train models that already succeeded.",
                "Only fix the failing model(s) and write the complete merged results.json.",
            ]

        parts += [
            "",
            "Output a corrected ```python code block. "
            "Apply all the same analysis requirements from the original prompt: "
            "model battery per Configuration (check mlp_enabled); "
            "inner CV tuning; test-set evaluation only; SMOTE if imbalanced; "
            "SHAP for best individual model; all figures and CSVs; results.json.",
        ]
        return "\n".join(parts)

    def _read_partial_results(self) -> dict | None:
        """Read results.json if it was partially written before a crash."""
        results_path = os.path.join(self.ctx.output_dir, "results.json")
        if not os.path.exists(results_path):
            return None
        try:
            with open(results_path, encoding="utf-8") as f:
                return json.load(f)
        except (json.JSONDecodeError, OSError):
            return None

    # ------------------------------------------------------------------
    # Parsing helpers
    # ------------------------------------------------------------------

    def _code_continuation_request(self, partial_text: str) -> str:
        """Ask for the remainder of a code answer the provider cut off.

        Phase 1i round-3: the round-2 ho_itr analyst code-generation response
        was cut at the 16,000-token ceiling (stop_reason=length) and the
        partial code was executed as the answer, so required displays never
        got their recording. A continuation asks only for the missing tail.
        """
        return (
            "Your previous Python answer was cut off at the token ceiling. "
            "Continue EXACTLY where it stopped: output only the remaining "
            "Python lines (no explanations, no repeated lines, no new opening "
            "fence). If the answer had a fenced code block, finish it with a "
            "closing fence. Tail of the cut-off answer:\n"
            + str(partial_text or "")[-4000:]
        )

    @staticmethod
    def _join_code_continuation(partial_text: str, continuation: str) -> str:
        """Join a cut-off code answer with its continuation, fences balanced."""
        fence = chr(96) * 3
        partial = str(partial_text or "").rstrip()
        tail = str(continuation or "").strip()
        if tail.startswith(fence):
            tail = re.sub(r"^" + re.escape(fence) + r"[^\n]*\n?", "", tail)
        tail = re.sub(r"\n?" + re.escape(fence) + r"\s*$", "", tail).rstrip()
        combined = partial + ("\n" + tail if tail else "")
        if combined.count(fence) % 2 == 1:
            combined += "\n" + fence
        return combined

    def _mark_code_truncation_replaced(self) -> None:
        """Flip the latest used truncation record to replaced-by-continuation."""
        try:
            records = getattr(self.ctx, "truncation_records", None) or []
        except Exception:  # noqa: BLE001
            return
        for record in reversed(records):
            if record.get("agent") != self.agent_name or not record.get("used"):
                continue
            record["used"] = False
            record["disposition"] = "truncated_output_replaced"
            record["retried"] = True
            record["replaced_by_retry"] = True
            record["replaced_at"] = datetime.utcnow().isoformat()
            return

    def _call_llm_for_code(self, *args: Any, **kwargs: Any) -> str:
        """Call the LLM for a code answer; continue a cut-off answer once.

        Phase 1i round-3 (ho_itr round-2): a code-generation response cut off
        at the token ceiling used to be executed as-is, so the program was
        never complete and its displays were never recorded. Here the call
        asks the base agent to raise on truncation; on a raise the answer is
        continued ONCE (asking only for the missing tail), the pieces are
        joined with balanced fences, and the truncation ledger record is
        marked replaced-by-retry. If the continuation fails, the original
        partial text is returned and its used-record stays in place, so the
        release still blocks on truncated_output.
        """
        try:
            return self.call_llm(*args, on_truncation="raise", **kwargs)
        except TruncatedResponseError as exc:
            self.ctx.log.append({
                "timestamp": datetime.utcnow().isoformat(),
                "agent": self.agent_name,
                "message": (
                    "Analyst code answer was cut off ("
                    + str(len(exc.partial_text))
                    + " chars, stop_reason="
                    + repr(exc.stop_reason)
                    + ", max_tokens="
                    + str(exc.max_tokens)
                    + "); attempting one continuation before execution"
                ),
            })
            try:
                continuation = self.call_llm(
                    self._code_continuation_request(exc.partial_text),
                    max_tokens=kwargs.get("max_tokens") or exc.max_tokens,
                    on_truncation="raise",
                )
            except Exception as continuation_exc:  # noqa: BLE001
                self.ctx.log.append({
                    "timestamp": datetime.utcnow().isoformat(),
                    "agent": self.agent_name,
                    "message": (
                        "Analyst code continuation failed ("
                        + str(continuation_exc)
                        + "); the partial answer is used and the truncation "
                        "record stays used=true (release blocks)"
                    ),
                })
                return exc.partial_text
            combined = self._join_code_continuation(
                exc.partial_text, str(continuation or "")
            )
            self._mark_code_truncation_replaced()
            self.ctx.log.append({
                "timestamp": datetime.utcnow().isoformat(),
                "agent": self.agent_name,
                "message": (
                    "Analyst continued a cut-off code answer: "
                    + str(len(exc.partial_text))
                    + " chars + "
                    + str(len(str(continuation or "")))
                    + " chars; truncation record marked replaced-by-retry"
                ),
            })
            return combined

    #: The file the analysis stage is contracted to write. Of several python
    #: blocks in one reply, the one that is the analysis names it.
    RESULT_FILE_MARKER = "results.json"

    @staticmethod
    def _python_blocks(text: str) -> list[str]:
        """Every ```python block of a reply, in order."""
        return [
            match.group(1).strip()
            for match in re.finditer(r"```python\s*\n(.*?)```", text, re.DOTALL)
        ]

    def _with_generated_script_guard(self, user_message: str) -> str:
        """Append the single-script guard at call time on generated runs only (preserving b54c _build_user_message pins)."""
        if not getattr(getattr(self, "ctx", None), "run_registry", None):
            return user_message
        return (
            user_message
            + "\n\nSINGLE SCRIPT ONLY (no interactive shell or bash tool exists): "
            "start your reply with ```python on line 1 and write ONE self-contained "
            "Python script that loads the data and writes results.json; never split "
            "code across multiple fenced blocks and never emit tool-call XML."
        )

    @staticmethod
    def _exported_names(code: str) -> Optional[set[str]]:
        import ast
        import symtable

        try:
            ast.parse(code)
            top = symtable.symtable(code, "<analyst>", "exec")
        except (SyntaxError, ValueError):
            return None
        return {
            s.get_name()
            for s in top.get_symbols()
            if s.is_assigned() or s.is_imported()
        }

    @staticmethod
    def _mutated_names(code: str) -> Optional[set[str]]:
        """Top-level container names mutated in place (e.g. results['k'] = ..., df.update(...))."""
        import ast

        try:
            tree = ast.parse(code)
        except SyntaxError:
            return None
        mutating_methods = frozenset(
            {"update", "append", "extend", "setdefault", "pop", "insert", "clear", "remove"}
        )
        mutated: set[str] = set()

        def _root_name(node: ast.AST) -> Optional[str]:
            cur = node
            while isinstance(cur, ast.Subscript):
                cur = cur.value
            if isinstance(cur, ast.Name):
                return cur.id
            return None

        def _walk_top(stmts: list[ast.stmt]) -> None:
            for stmt in stmts:
                if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    continue
                if isinstance(stmt, ast.Assign):
                    for tgt in stmt.targets:
                        if isinstance(tgt, ast.Subscript):
                            rname = _root_name(tgt)
                            if rname:
                                mutated.add(rname)
                elif isinstance(stmt, (ast.AugAssign, ast.AnnAssign)) and isinstance(
                    stmt.target, ast.Subscript
                ):
                    rname = _root_name(stmt.target)
                    if rname:
                        mutated.add(rname)
                elif isinstance(stmt, ast.Delete):
                    for tgt in stmt.targets:
                        if isinstance(tgt, ast.Subscript):
                            rname = _root_name(tgt)
                            if rname:
                                mutated.add(rname)
                elif isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call):
                    func = stmt.value.func
                    if isinstance(func, ast.Attribute) and func.attr in mutating_methods:
                        rname = _root_name(func.value)
                        if rname:
                            mutated.add(rname)
                elif isinstance(stmt, (ast.If, ast.For, ast.AsyncFor, ast.While)):
                    _walk_top(stmt.body)
                    _walk_top(stmt.orelse)
                elif isinstance(stmt, (ast.With, ast.AsyncWith)):
                    _walk_top(stmt.body)
                elif isinstance(stmt, ast.Try):
                    _walk_top(stmt.body)
                    for h in stmt.handlers:
                        _walk_top(h.body)
                    _walk_top(stmt.orelse)
                    _walk_top(stmt.finalbody)

        _walk_top(tree.body)
        return mutated

    @staticmethod
    def _unbound_load_names(code: str) -> Optional[set[str]]:
        import ast
        import builtins
        import symtable

        try:
            tree = ast.parse(code)
            top = symtable.symtable(code, "<analyst>", "exec")
        except (SyntaxError, ValueError):
            return None

        builtin_names = frozenset(dir(builtins)) | {
            "__name__",
            "__file__",
            "__doc__",
            "__package__",
            "__spec__",
            "__annotations__",
            "__builtins__",
        }
        top_bound = {
            s.get_name()
            for s in top.get_symbols()
            if s.is_assigned() or s.is_imported()
        }
        unbound: set[str] = {
            s.get_name()
            for s in top.get_symbols()
            if s.is_referenced()
            and not (s.is_assigned() or s.is_imported())
            and s.get_name() not in builtin_names
        }

        stack = list(top.get_children())
        while stack:
            child = stack.pop()
            stack.extend(child.get_children())
            for sym in child.get_symbols():
                if (
                    sym.is_global()
                    and sym.is_referenced()
                    and sym.get_name() not in top_bound
                    and sym.get_name() not in builtin_names
                ):
                    unbound.add(sym.get_name())

        seen_bound: set[str] = set()

        def _collect_target_names(target: ast.AST, acc: set[str]) -> None:
            if isinstance(target, ast.Name):
                acc.add(target.id)
            elif isinstance(target, (ast.Tuple, ast.List)):
                for elt in target.elts:
                    _collect_target_names(elt, acc)
            elif isinstance(target, ast.Starred):
                _collect_target_names(target.value, acc)
            else:
                _scan_expr(target, frozenset())

        def _scan_expr(node: Optional[ast.AST], local_vars: frozenset[str]) -> None:
            if node is None:
                return
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    for dec in node.decorator_list:
                        _scan_expr(dec, local_vars)
                    for dflt in node.args.defaults:
                        _scan_expr(dflt, local_vars)
                    for kdflt in node.args.kw_defaults:
                        _scan_expr(kdflt, local_vars)
                elif isinstance(node, ast.ClassDef):
                    for dec in node.decorator_list:
                        _scan_expr(dec, local_vars)
                    for base in node.bases:
                        _scan_expr(base, local_vars)
                elif isinstance(node, ast.Lambda):
                    for dflt in node.args.defaults:
                        _scan_expr(dflt, local_vars)
                    for kdflt in node.args.kw_defaults:
                        _scan_expr(kdflt, local_vars)
                return
            if isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
                comp_locals = set(local_vars)
                for gen in node.generators:
                    _scan_expr(gen.iter, frozenset(comp_locals))
                    tgt_names: set[str] = set()
                    _collect_target_names(gen.target, tgt_names)
                    comp_locals.update(tgt_names)
                    for cond in gen.ifs:
                        _scan_expr(cond, frozenset(comp_locals))
                if isinstance(node, ast.DictComp):
                    _scan_expr(node.key, frozenset(comp_locals))
                    _scan_expr(node.value, frozenset(comp_locals))
                else:
                    _scan_expr(node.elt, frozenset(comp_locals))
                return
            if isinstance(node, ast.NamedExpr):
                _scan_expr(node.value, local_vars)
                if isinstance(node.target, ast.Name):
                    seen_bound.add(node.target.id)
                return
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
                if (
                    node.id not in seen_bound
                    and node.id not in local_vars
                    and node.id not in builtin_names
                ):
                    unbound.add(node.id)
                return
            for child_node in ast.iter_child_nodes(node):
                _scan_expr(child_node, local_vars)

        def _scan_stmts(stmts: list[ast.stmt]) -> None:
            for stmt in stmts:
                if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    _scan_expr(stmt, frozenset())
                    seen_bound.add(stmt.name)
                elif isinstance(stmt, ast.ClassDef):
                    _scan_expr(stmt, frozenset())
                    seen_bound.add(stmt.name)
                elif isinstance(stmt, ast.Import):
                    for alias in stmt.names:
                        seen_bound.add(alias.asname or alias.name.split(".", 1)[0])
                elif isinstance(stmt, ast.ImportFrom):
                    for alias in stmt.names:
                        if alias.name != "*":
                            seen_bound.add(alias.asname or alias.name)
                elif isinstance(stmt, ast.Assign):
                    _scan_expr(stmt.value, frozenset())
                    for tgt in stmt.targets:
                        _collect_target_names(tgt, seen_bound)
                elif isinstance(stmt, ast.AnnAssign):
                    if stmt.value is not None:
                        _scan_expr(stmt.value, frozenset())
                    if stmt.value is not None or not isinstance(stmt.target, ast.Name):
                        _collect_target_names(stmt.target, seen_bound)
                elif isinstance(stmt, ast.AugAssign):
                    if isinstance(stmt.target, ast.Name):
                        if stmt.target.id not in seen_bound and stmt.target.id not in builtin_names:
                            unbound.add(stmt.target.id)
                        _scan_expr(stmt.value, frozenset())
                        seen_bound.add(stmt.target.id)
                    else:
                        _scan_expr(stmt.target, frozenset())
                        _scan_expr(stmt.value, frozenset())
                elif isinstance(stmt, (ast.For, ast.AsyncFor)):
                    _scan_expr(stmt.iter, frozenset())
                    _collect_target_names(stmt.target, seen_bound)
                    _scan_stmts(stmt.body)
                    _scan_stmts(stmt.orelse)
                elif isinstance(stmt, (ast.With, ast.AsyncWith)):
                    for item in stmt.items:
                        _scan_expr(item.context_expr, frozenset())
                        if item.optional_vars is not None:
                            _collect_target_names(item.optional_vars, seen_bound)
                    _scan_stmts(stmt.body)
                elif isinstance(stmt, ast.If):
                    _scan_expr(stmt.test, frozenset())
                    _scan_stmts(stmt.body)
                    _scan_stmts(stmt.orelse)
                elif isinstance(stmt, ast.While):
                    _scan_expr(stmt.test, frozenset())
                    _scan_stmts(stmt.body)
                    _scan_stmts(stmt.orelse)
                elif isinstance(stmt, ast.Try):
                    _scan_stmts(stmt.body)
                    for handler in stmt.handlers:
                        _scan_expr(handler.type, frozenset())
                        if handler.name:
                            seen_bound.add(handler.name)
                        _scan_stmts(handler.body)
                    _scan_stmts(stmt.orelse)
                    _scan_stmts(stmt.finalbody)
                else:
                    for child_node in ast.iter_child_nodes(stmt):
                        if isinstance(child_node, ast.expr):
                            _scan_expr(child_node, frozenset())

        _scan_stmts(tree.body)
        return unbound

    @staticmethod
    def _extract_code_block(text: str) -> str:
        """Extract the ```python block that is the analysis, not simply the first one.

        2026-11-17. The first block was taken, whatever it was. In dev round
        105 the reply of ho_pred_college_application's second revision opened
        with two short blocks that only looked at the data (40 and 20 lines)
        and then held the whole analysis (814 lines, with the declared primary
        analysis). The host ran the 40 lines, found no results.json, and asked
        for a "contract repair" of those 40 lines; the repaired script it got
        back no longer held the primary analysis, the retry went the same way,
        and the run was blocked on primary_analysis_failed (and, apart from
        this, on a table that did not fit the page).

        One python block: that block, as before. Several: of the blocks that
        name results.json, the FIRST one that is at least half as long, in
        characters, as the longest of them; when no block names results.json,
        the first block, as before. So the rule differs from the old one in
        two cases: the first block does not name the file and a later one
        does (a short look at the data before the script is passed over); or
        the first block names the file and a later one that names it is more
        than twice as long (a short look at the written file is not taken for
        the script; a short script before a reader more than twice its length
        would lose to the reader). Of two blocks of like length that both
        name the file (a script and a second part, a script and an
        alternative, a quoted old script and its correction) the first is run,
        as it always was: in the four runs whose replies were read for this
        change no reply has two blocks naming the file, and nothing recorded
        says the later one is the better choice.
        """
        blocks = Analyst._python_blocks(text)
        if len(blocks) > 1:
            named_indices = [
                idx for idx, block in enumerate(blocks) if Analyst.RESULT_FILE_MARKER in block
            ]
            if named_indices:
                longest = max(len(blocks[idx]) for idx in named_indices)
                chosen_idx = next(
                    idx for idx in named_indices if 2 * len(blocks[idx]) >= longest
                )
                chosen = blocks[chosen_idx]
                if chosen_idx > 0:
                    initial_needed = Analyst._unbound_load_names(chosen)
                    if initial_needed:
                        needed = set(initial_needed)
                        selected_indices: list[int] = []
                        for idx in range(chosen_idx - 1, -1, -1):
                            blk = blocks[idx]
                            if Analyst.RESULT_FILE_MARKER in blk:
                                continue
                            b_bound = Analyst._exported_names(blk)
                            b_mutated = Analyst._mutated_names(blk)
                            b_unbound = Analyst._unbound_load_names(blk)
                            if b_bound is None or b_mutated is None or b_unbound is None:
                                continue
                            if (b_bound | b_mutated) & needed:
                                selected_indices.append(idx)
                                needed = (needed - b_bound) | b_unbound
                                if not needed:
                                    break
                        if (
                            selected_indices
                            and len(needed) < len(initial_needed)
                            and not (needed - initial_needed)
                        ):
                            ordered = [blocks[idx] for idx in reversed(selected_indices)] + [chosen]
                            return "\n\n".join(ordered)
                return chosen
        if blocks:
            return blocks[0]
        # Fall back to any fenced block
        match = re.search(r"```\s*\n(.*?)```", text, re.DOTALL)
        if match:
            return match.group(1).strip()
        raise ValueError("No Python code block found in LLM response")

    def _log_code_block_choice(self, text: str, code: str) -> None:
        """One log entry when the first reply of a run held more than one python block: how many, and which is run.

        2026-11-17: the host logged neither, and the run of the wrong block in
        dev round 105 could be read only from the saved prompts. The entry
        goes to the context's log (checkpoint.json), not to pipeline.log, and
        only for the reply run() extracts first; the replies of the fix loop,
        of the re-ask for a complete script and of the contract repair leave
        none.
        """
        try:
            blocks = self._python_blocks(text)
            if len(blocks) < 2:
                return
            if code in blocks:
                detail = (
                    "block "
                    + str(blocks.index(code) + 1)
                    + " ("
                    + str(len(code.splitlines()))
                    + " lines) is run"
                )
            else:
                joined_n = sum(1 for blk in blocks if blk and blk in code)
                detail = (
                    "joined "
                    + str(max(2, joined_n))
                    + " blocks ("
                    + str(len(code.splitlines()))
                    + " lines) is run"
                )
            self.ctx.log.append({
                "timestamp": __import__("datetime").datetime.utcnow().isoformat(),
                "agent": self.agent_name,
                "message": (
                    "Analyst reply held " + str(len(blocks)) + " python blocks; " + detail
                ),
            })
        except Exception:  # noqa: BLE001 - a log line never blocks the analysis
            return

    @staticmethod
    def _fix_is_partial(fixed_code: str, previous_code: str) -> bool:
        """True when a retry's code is a patch, not a complete program.

        Phase 1i round-2 ho_cau: the executed retry blocks were small snippets
        that referenced names defined in the script they were editing, so each
        raised NameError at line 12. The execution path runs the extracted
        block as a whole program; a block under 40% of the previous script
        (and under 120 lines) is treated as a patch and the agent is asked once
        for the complete corrected script.
        """
        previous = str(previous_code or "")
        fixed = str(fixed_code or "")
        if not previous.strip() or not fixed.strip():
            return False
        if len(fixed) >= 0.4 * len(previous):
            return False
        return len(fixed.splitlines()) < 120

    @staticmethod
    def _extract_json_block(text: str) -> str:
        """Extract the first ```json ... ``` block from LLM output."""
        match = re.search(r"```json\s*\n(.*?)```", text, re.DOTALL)
        if match:
            return match.group(1).strip()
        raise ValueError("No JSON block found in LLM response")

    #: Files this stage is contracted to produce. Cleared before every
    #: execution so a crashed attempt cannot leave an earlier cycle's
    #: results sitting where _read_results will find them.
    STAGE_OUTPUTS: tuple[str, ...] = (
        "results.json",
        "model_comparison.csv",
        "feature_importance.csv",
        "subgroup_performance.csv",
    )

    def _clear_stage_outputs(self) -> None:
        """Remove this stage's previous outputs before re-running it."""
        removed = []
        for name in self.STAGE_OUTPUTS:
            path = os.path.join(self.ctx.output_dir, name)
            if os.path.exists(path):
                try:
                    os.remove(path)
                    removed.append(name)
                except OSError:
                    pass
        if removed:
            self.ctx.log.append(
                {
                    "timestamp": datetime.utcnow().isoformat(),
                    "agent": self.agent_name,
                    "message": (
                        "Cleared stale stage outputs before execution: "
                        + ", ".join(removed)
                    ),
                }
            )

    # ------------------------------------------------------------------
    # Phase 1d section 6: the results-artifact contract
    # ------------------------------------------------------------------

    def _results_artifact_state(self) -> tuple[str, dict[str, Any] | None]:
        """State of the contracted results artifact: ok / missing / invalid.

        A run whose code exited 0 but left no usable results.json is not a
        success; before Phase 1d it silently became an honest empty result and
        the cell died in ANALYZING without a retry (itr r2, x4college r1).
        """
        path = os.path.join(self.ctx.output_dir, "results.json")
        if not os.path.exists(path):
            return "missing", None
        try:
            with open(path, encoding="utf-8") as fh:
                data = json.load(fh)
        except (OSError, ValueError):
            return "invalid", None
        if not isinstance(data, dict):
            return "invalid", None
        return "ok", data

    def _build_contract_fix_message(
        self, code: str, state: str, attempt: int
    ) -> str:
        from src.error_taxonomy import classify_analyst_contract

        failure = classify_analyst_contract(state)
        required = ", ".join(sorted(_REQUIRED_KEYS))
        fence = chr(96) * 3
        return (
            "Your analysis code ran to completion (exit code 0), but the run "
            "cannot use its output: results.json is "
            f"{failure.detail}. This is contract repair attempt "
            f"{attempt}/{self.CONTRACT_RETRIES}.\n\n"
            f"{failure.hint}\n\n"
            "Required artifact: one valid JSON object named results.json, "
            "written in the working directory of the executed code (the "
            "Output Directory). It must contain at least these keys: "
            f"{required}.\n\n"
            "End your script with code of this shape:\n"
            "    import json, os\n"
            "    with open(os.path.join(os.getcwd(), 'results.json'), 'w', "
            "encoding='utf-8') as fh:\n"
            "        json.dump(results, fh, indent=2, default=float)\n\n"
            "Do not change analyses that already ran; make the artifact "
            "complete and truthful. Return the COMPLETE corrected Python "
            "script in exactly one " + fence + "python code block.\n\n"
            "Current script:\n" + fence + "python\n" + code[:12000] + "\n" + fence
        )

    def _run_contract_retries(
        self, user_message: str, code: str, state: str
    ) -> tuple[str, str, dict[str, Any], dict[str, Any]]:
        """Retry a contract violation with a classified, targeted message.

        Returns (code, last_response, exec_result, record). The record is
        written beside the run's artifacts as analysis_retry.json, so the
        packet can show that the pipeline recognised the failure class rather
        than dying with a generic parse error.
        """
        from src.error_taxonomy import classify_analyst_contract

        record: dict[str, Any] = {
            "classification": classify_analyst_contract(state).code,
            "attempts": [],
            "recovered": False,
        }
        response = ""
        exec_result: dict[str, Any] = {
            "returncode": 1,
            "stdout": "",
            "stderr": "contract retry was not executed",
        }
        current_state = state
        for attempt in range(1, self.CONTRACT_RETRIES + 1):
            fix_message = self._build_contract_fix_message(
                code, current_state, attempt
            )
            response = self._call_llm_for_code(fix_message, max_tokens=self._analyst_max_tokens())
            try:
                code = self._extract_code_block(response)
            except ValueError:
                record["attempts"].append(
                    {"attempt": attempt, "outcome": "no_code_block"}
                )
                break
            exec_result = self.execute_code(
                code, timeout_s=self._exec_timeout_s()
            )
            stdout_present = bool(exec_result.get("stdout", "").strip())
            execution_ok = exec_result["returncode"] == 0 and stdout_present
            state_after, _ = self._results_artifact_state()
            record["attempts"].append(
                {
                    "attempt": attempt,
                    "returncode": exec_result["returncode"],
                    "stdout_present": stdout_present,
                    "results_state": state_after,
                }
            )
            if execution_ok and state_after == "ok":
                record["recovered"] = True
                record["classification"] = "recovered"
                break
            if not execution_ok:
                # A crash after the contract retry is reported honestly; the
                # MAX_RETRIES loop above owns crash repair, not this one.
                record["classification"] = (
                    "execution_failed:"
                    + _classify_error(exec_result.get("stderr", ""))
                )
                break
            current_state = state_after
        return code, response, exec_result, record

    def _write_contract_record(self, record: dict[str, Any] | None) -> None:
        if not record:
            return
        self.ctx.log.append(
            {
                "timestamp": datetime.utcnow().isoformat(),
                "agent": self.agent_name,
                "message": (
                    "Analyst results-artifact contract repair: "
                    + json.dumps(record, default=str)[:800]
                ),
            }
        )
        path = os.path.join(self.ctx.output_dir, "analysis_retry.json")
        try:
            with open(path, "w", encoding="utf-8") as fh:
                json.dump(record, fh, indent=2, default=str)
        except OSError:
            pass

    def _read_results(
        self,
        fallback_llm_response: str,
        execution_ok: bool = True,
        execution_detail: str = "",
        contract_class: str | None = None,
    ) -> dict:
        """Read results.json written by the generated code.

        The LLM-response fallback is a LAST RESORT and is refused outright
        when the code did not run.

        A1. The Analyst's script hit the executor timeout, so
        ``subprocess.TimeoutExpired`` returned empty stdout and no
        results.json was written. This method then parsed the JSON block
        the LLM had helpfully appended after its code — a block the model
        AUTHORED rather than computed. results.json went on to report five
        trained models (AUC 0.823 / 0.83 / 0.81 / 0.79 / 0.78),
        calibration, an ablation and eight figures, with zero figures on
        disk, no model ever fitted, and ``errors: []``. The run looked
        normal and a paper was written from it.

        An earlier attempt of the same study failed honestly with
        ``all_models: {}`` and was obviously unusable. The silent path is
        far more dangerous than the crash, so when execution fails the
        honest empty object is the ONLY acceptable output.
        """
        results_path = os.path.join(self.ctx.output_dir, "results.json")
        if os.path.exists(results_path):
            try:
                with open(results_path, encoding="utf-8") as f:
                    data = json.load(f)
            except (OSError, ValueError) as exc:
                return self._failed_results(
                    "results.json exists but is not a usable JSON object "
                    f"({type(exc).__name__}: {exc}).",
                    classification=contract_class,
                )
            if isinstance(data, dict):
                return data
            return self._failed_results(
                "results.json exists but is not a JSON object "
                f"(got {type(data).__name__}).",
                classification=contract_class,
            )

        if not execution_ok:
            return self._failed_results(
                "Analysis code did not execute successfully and wrote no "
                "results.json. Metrics were NOT taken from the model's "
                "response text, which would have reported computations that "
                "never ran. "
                + (execution_detail or ""),
                classification=contract_class,
            )

        # Execution reported success but produced no results.json. The
        # response block is accepted here only because the code did run;
        # every figure it claims is still checked against disk downstream.
        try:
            raw_json = self._extract_json_block(fallback_llm_response)
            parsed = json.loads(raw_json)
        except (ValueError, json.JSONDecodeError):
            return self._failed_results(
                "results.json was not written and could not be parsed from "
                "LLM output",
                classification=contract_class,
            )
        parsed.setdefault("warnings", []).append(
            "results.json was absent; metrics were parsed from the analysis "
            "response rather than read from an artifact written by the code. "
            "Treat them as unverified."
        )
        return parsed

    @staticmethod
    def _failed_results(reason: str, classification: str | None = None) -> dict:
        """An honest empty results object carrying the reason it is empty."""
        if classification:
            reason = f"[{classification}] " + reason
        return {
            "best_model": "",
            "best_metric_value": 0.0,
            "primary_metric": "",
            "all_models": {},
            "top_features": [],
            "subgroup_performance": {},
            "figures_generated": [],
            "tables_generated": [],
            "errors": [reason.strip()],
            "warnings": [],
        }

    #: Images in the output dir that are not analysis figures.
    _NON_FIGURE_PNG_PREFIXES: tuple[str, ...] = ("lsar_", "_tmp", "thumb_")

    def _verify_figures_on_disk(self, results: dict) -> dict:
        """Reconcile ``figures_generated`` against the output directory.

        BOTH directions, and that is the point.

        Outward: a figure name in results.json is a claim about a file.
        The fabricated run listed eight figures with none on disk.

        Inward: a PNG on disk that nothing claims is a figure the paper
        will never show. This half used to be missing, and it cost a
        whole paper. One causal run wrote ``love_plot.png``,
        ``propensity_overlap.png`` and ``cate_distribution.png``, then a
        revision cycle re-ran the analysis and returned a results.json
        with ``figures_generated: []``. The early return on an empty
        list meant nothing noticed; the Writer reads the same list
        (writer.py), so the delivered paper carried zero figures --
        a causal paper whose headline number is a balance statistic and
        whose own checklist requires a balance plot. The files were on
        disk the whole time.
        """
        claimed = results.get("figures_generated")
        if not isinstance(claimed, list):
            claimed = []

        present, missing = [], []
        for fig in claimed:
            if not isinstance(fig, str):
                continue
            path = os.path.join(self.ctx.output_dir, os.path.basename(fig))
            (present if os.path.exists(path) else missing).append(fig)

        if missing:
            results.setdefault("errors", []).append(
                f"{len(missing)} figure(s) reported by the analysis do not "
                f"exist on disk and were removed from results.json: "
                f"{', '.join(sorted(missing)[:8])}"
                + (" ..." if len(missing) > 8 else "")
            )

        claimed_names = {os.path.basename(f) for f in present}
        try:
            on_disk = sorted(
                f
                for f in os.listdir(self.ctx.output_dir)
                if f.lower().endswith((".png", ".pdf", ".jpg", ".jpeg"))
                and not f.startswith(self._NON_FIGURE_PNG_PREFIXES)
                and not f.startswith("paper")
            )
        except OSError:
            on_disk = []

        unclaimed = [f for f in on_disk if f not in claimed_names]
        if unclaimed:
            present = present + unclaimed
            results.setdefault("warnings", [])
            if not isinstance(results["warnings"], list):
                results["warnings"] = [str(results["warnings"])]
            results["warnings"].append(
                f"{len(unclaimed)} figure(s) were on disk but absent from "
                f"figures_generated and have been added so the Writer can "
                f"use them: {', '.join(unclaimed[:8])}"
                + (" ..." if len(unclaimed) > 8 else "")
            )

        results["figures_generated"] = present
        return results

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------

    def _required_results_keys(self) -> set[str]:
        """Return the required top-level results.json keys for this task type.

        Source of truth is the TaskTemplate: if it declares the contract
        (``get_required_results_keys()`` or a ``REQUIRED_RESULTS_KEYS``
        attribute) that declaration wins. Templates that declare nothing
        fall back to the minimum contract (errors/warnings) — never to
        the prediction schema, which is what produced the phantom
        "missing required keys" error on psychometrics and causal runs
        (G4 / F-P5-PSY-SCHEMA-KEYS).

        Prediction keeps its full SPEC §4.3 contract via
        :data:`_TASK_REQUIRED_KEYS` until the templates grow the hook.
        """
        template = getattr(self, "task_template", None)

        declared: Any = None
        getter = getattr(template, "get_required_results_keys", None)
        if callable(getter):
            try:
                declared = getter()
            except Exception:  # a broken hook must not break a healthy run
                declared = None
        if declared is None:
            declared = getattr(template, "REQUIRED_RESULTS_KEYS", None)
        if declared is not None and not isinstance(declared, (str, bytes)):
            try:
                return {str(k) for k in declared}
            except TypeError:
                pass

        task_name = ""
        try:
            if template is not None:
                task_name = str(template.get_name())
        except Exception:
            task_name = ""
        return set(_TASK_REQUIRED_KEYS.get(task_name, _MINIMUM_REQUIRED_KEYS))

    def _validate_results(self, results: dict) -> dict:
        """Enforce schema requirements and flag suspicious AUC values."""
        results.setdefault("errors", [])
        results.setdefault("warnings", [])

        # Check required top-level keys (task-type-specific, never the
        # prediction schema by default — see _required_results_keys)
        required_keys = self._required_results_keys()
        missing_keys = required_keys - results.keys()
        if missing_keys:
            results["errors"].append(
                f"results.json is missing required keys: {sorted(missing_keys)}"
            )

        # Ensure all_models is a dict (may be empty on total failure).
        # Only add a type error when the key is present but the wrong type;
        # missing keys are already covered by the block above.
        if "all_models" in results and not isinstance(results["all_models"], dict):
            results["errors"].append("results.json 'all_models' must be a dict")
            results["all_models"] = {}
        elif "all_models" not in results:
            results["all_models"] = {}

        # Flag suspicious metric values (potential data leakage)
        primary = results.get("primary_metric", "")
        outcome_type = "binary" if primary == "AUC" else "continuous"
        eval_metrics = self.task_template.get_evaluation_metrics(outcome_type)
        suspicion_threshold = eval_metrics.get(
            "suspicion_threshold", _AUC_SUSPICION_THRESHOLD_DEFAULT
        )

        if primary == "AUC" and suspicion_threshold is not None:
            best_auc = results.get("best_metric_value", 0.0)
            if isinstance(best_auc, (int, float)) and best_auc > suspicion_threshold:
                results["warnings"].append(
                    f"Suspiciously high AUC detected: {best_auc:.4f} > "
                    f"{suspicion_threshold}. Potential data leakage — "
                    "Critic should investigate."
                )
            # Also check per-model AUC values
            for model_name, metrics in results.get("all_models", {}).items():
                model_auc = metrics.get("auc", 0.0)
                if isinstance(model_auc, (int, float)) and model_auc > suspicion_threshold:
                    results["warnings"].append(
                        f"Suspiciously high AUC for {model_name}: {model_auc:.4f}. "
                        "Potential data leakage."
                    )

        # Ensure top_features is a list. Only complain about ABSENCE when
        # the task type actually contracts for it — a measurement or DiD
        # results.json legitimately has no SHAP feature ranking, and the
        # warning was reaching the Critic as a real defect (same phantom
        # class as the missing-keys error above). A present-but-wrong-type
        # value is always a defect, whatever the task type.
        if "top_features" in results or "top_features" in required_keys:
            if not isinstance(results.get("top_features"), list):
                results["warnings"].append(
                    "top_features is missing or not a list; defaulting to []"
                )
                results["top_features"] = []

        # Validate ablation presence for imbalanced classification
        data_report = getattr(self.ctx, "data_report", None) or {}
        is_imbalanced = data_report.get("is_imbalanced", False)
        ablation_enabled = self.config.get("class_imbalance", {}).get("ablation_enabled", True)
        if is_imbalanced and ablation_enabled and results.get("ablation") is None:
            results["warnings"].append(
                "data_report.is_imbalanced is true and ablation_enabled is true, "
                "but results.json contains no 'ablation' key. "
                "The Analyst may not have performed the SMOTE ablation comparison."
            )

        return results

    # ------------------------------------------------------------------
    # Post-Analyst method-battery scope assertion (G3)
    # ------------------------------------------------------------------

    @staticmethod
    def _block_method_id(block_key: str) -> str:
        """Map a measurement_results block key to its method ID.

        ``"P1_ctt" -> "P1"``, ``"P6_invariance" -> "P6"``, ``"P1" -> "P1"``.
        Returns ``""`` for keys with no ``<letters><digits>`` prefix:
        ``measurement_results`` may carry ancillary non-method entries and
        flagging those as scope creep would be exactly the kind of phantom
        complaint this pass is removing elsewhere. A method whose block is
        misnamed still surfaces — as the (more serious) missing-block error.
        """
        match = _METHOD_BLOCK_RE.match(block_key.strip())
        if match:
            return match.group(1).upper()
        return ""

    def _log_scope(self, message: str) -> None:
        """Append a scope-assertion line to the pipeline context log."""
        log = getattr(self.ctx, "log", None)
        if isinstance(log, list):
            log.append(
                {
                    "timestamp": datetime.utcnow().isoformat(),
                    "agent": self.agent_name,
                    "message": message,
                }
            )

    def _check_method_battery_scope(self, results: dict, research_spec: dict) -> dict:
        """Assert the produced blocks match the locked ``method_battery``.

        Deterministic post-Analyst check mirroring the orchestrator's
        post-DE pre-flight in spirit: the locked research_spec is the
        contract, and drift from it is reported explicitly rather than
        discovered by reading a 24-minute run's output (G3 /
        F-P5-BATTERY-SCOPE-CREEP — the Analyst ran the full P1-P7 battery
        against a locked ``["P1","P7"]`` in 1 of 2 observed runs).

        Severity, following the pre-flight's "report, do not crash a
        healthy run" stance:
          * MISSING requested blocks -> ``results["errors"]`` (the locked
            battery was not delivered; this IS an analysis failure).
          * EXTRA unrequested blocks -> ``results["warnings"]`` (wasted
            compute and unusable output the Critic would otherwise reason
            about as if it were requested).

        No-op when the spec declares no ``method_battery`` (prediction and
        causal task types), so this never fires prediction-shaped noise.
        """
        results.setdefault("errors", [])
        results.setdefault("warnings", [])

        battery = research_spec.get("method_battery") if research_spec else None
        if not isinstance(battery, list) or not battery:
            return results

        requested: list[str] = []
        for method in battery:
            method_id = str(method).strip().upper()
            if method_id and method_id not in requested:
                requested.append(method_id)
        if not requested:
            return results

        blocks = results.get("measurement_results")
        if not isinstance(blocks, dict):
            message = (
                f"METHOD BATTERY SCOPE VIOLATION: the locked method_battery is "
                f"{requested}, but results.json has no 'measurement_results' "
                f"dict — none of the requested methods produced a block."
            )
            results["errors"].append(message)
            self._log_scope(message)
            return results

        produced: dict[str, list[str]] = {}
        for block_key in blocks:
            method_id = self._block_method_id(str(block_key))
            if not method_id:
                continue
            produced.setdefault(method_id, []).append(str(block_key))

        missing = [m for m in requested if m not in produced]
        extra_ids = [m for m in sorted(produced) if m not in requested]
        extra_keys = sorted(k for m in extra_ids for k in produced[m])

        if missing:
            message = (
                f"METHOD BATTERY SCOPE VIOLATION: the locked method_battery is "
                f"{requested}, but results.json.measurement_results has no block "
                f"for {missing}. Present blocks: {sorted(blocks)}. Every locked "
                f"method must produce its block — a silently dropped method is "
                f"an analysis failure, not a stylistic choice."
            )
            results["errors"].append(message)
            self._log_scope(message)

        if extra_keys:
            message = (
                f"METHOD BATTERY SCOPE CREEP: results.json.measurement_results "
                f"contains unrequested blocks {extra_keys} (method IDs "
                f"{extra_ids}); the locked method_battery is {requested}. These "
                f"methods were never requested — they cost compute and must not "
                f"be reported as findings."
            )
            results["warnings"].append(message)
            self._log_scope(message)

        if not missing and not extra_keys:
            self._log_scope(
                f"Method-battery scope check passed: measurement_results blocks "
                f"match the locked method_battery {requested}"
            )

        return results
