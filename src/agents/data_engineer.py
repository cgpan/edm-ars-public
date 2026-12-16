from __future__ import annotations

import json
import os
import re
import shutil
from datetime import datetime
from typing import Any

import pandas as pd
import yaml

from src import dataset_texts
from src.agents.base import BaseAgent, parse_llm_json
from src.derived_recipes import (
    DerivedVariableError,
    RecipeError,
    SpecVariableSubstitutedError,
    check_analytic_input_file,
    merge_locked_derived_variables,
    resolve_derived_variables,
    spec_role_variables,
)

# Path to the deterministic analysis helpers module. Mirrors the constant
# in src/agents/analyst.py so both agents copy from the same source. The
# helpers live at src/analysis_helpers.py -- one level up from this file.
_HELPERS_SRC = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "analysis_helpers.py",
)

#: Output cap (Phase 1j WP-T T4): 1.5 x the DataEngineer's 1i 99th-percentile
#: completion (6,156 tokens -> 9,234), lowered from 12,288 and never raised.
#: Evidence: runs/phase1j_output_caps.md.
_DATA_OUTPUT_MAX_TOKENS = 9234


class DataEngineer(BaseAgent):
    """Prepares analysis-ready train/test splits from raw HSLS:09 data."""

    #: Total attempts per ENGINEERING task. The owner's §2.2.3 says up to 3;
    #: Phase 1b used MAX_RETRIES + 1 = 4.
    MAX_ATTEMPTS = 3

    def _de_max_tokens(self) -> int:
        """Respect configured per_stage_max_tokens.data_engineer under V7."""
        if bool((((getattr(self, "config", None) or {}).get("v7")) or {}).get("enabled", False)):
            return max(_DATA_OUTPUT_MAX_TOKENS, int(getattr(self, "max_tokens", 0) or 0))
        return _DATA_OUTPUT_MAX_TOKENS

    def run(
        self,
        research_spec: dict | None = None,
        revision_instructions: str | None = None,
        **kwargs: Any,
    ) -> dict:
        spec = research_spec if research_spec is not None else self.ctx.research_spec
        if spec is None:
            raise ValueError(
                "research_spec is required but not found in kwargs or context"
            )

        registry = self.load_registry()
        self._registry = registry
        # Phase 1h H5: the prompt carries only the registry entries this spec
        # uses. The full registry stays available internally for value labels,
        # recipes and codebook checks.
        from src.registry_context import registry_for_prompt

        prompt_spec = merge_locked_derived_variables(
            spec, getattr(self.ctx, "locked_research_spec", None)
        )
        registry_yaml = yaml.dump(
            registry_for_prompt(registry, prompt_spec),
            default_flow_style=False,
            allow_unicode=True,
        )

        # Phase 1g section 7.2: the ProblemFormulator rewrites research_spec.json
        # from the LLM response, so the locked spec's derived-variable
        # declarations are carried into this run explicitly (I30). A derived
        # variable named by role but not declared there is resolved against the
        # dataset registry, and an unresolved one fails at extraction.
        spec = merge_locked_derived_variables(
            spec, getattr(self.ctx, "locked_research_spec", None)
        )
        self._spec = spec
        self._extraction_failed = ""
        declarations, declaration_problems = resolve_derived_variables(
            spec, registry, strict=False
        )
        if declaration_problems:
            self.ctx.log.append(
                {
                    "timestamp": datetime.utcnow().isoformat(),
                    "agent": self.agent_name,
                    "message": (
                        "Derived-variable declaration warning(s): "
                        + "; ".join(declaration_problems)
                    ),
                }
            )

        # section 2.2.1: deterministic extraction before any generated code
        # runs. One small typed file replaces the 9,614-column raw CSV. The
        # generated code never sees the raw data (I32): this agent's executor
        # runs with raw_data_path=None, so there is no /data/raw mount and no
        # RAW_DATA_PATH in the container environment.
        self._extraction = None
        try:
            from src.data_extraction import extract_analytic_input

            extraction = extract_analytic_input(
                dataset_name=self.ctx.dataset_name,
                raw_path=self.ctx.raw_data_path,
                spec=spec,
                registry=registry,
                output_dir=self.ctx.output_dir,
                adapter=getattr(self, "dataset_adapter", None),
                locked_spec=getattr(self.ctx, "locked_research_spec", None),
                run_registry=getattr(self.ctx, "run_registry", None),
            )
            self._extraction = extraction
            setattr(self.ctx, "analytic_input_path", extraction.path)
            self.ctx.log.append(
                {
                    "timestamp": datetime.utcnow().isoformat(),
                    "agent": self.agent_name,
                    "message": (
                        "Deterministic extraction: "
                        f"{extraction.n_rows} rows x {extraction.n_columns} "
                        f"columns -> analytic_input.csv; derived "
                        f"{extraction.derived or 'none'}"
                    ),
                }
            )
        except DerivedVariableError as exc:
            # I30/I31: an unresolved derived variable is a failure to report,
            # never a reason to fall back to another variable or to the raw CSV.
            # Stop the run at ENGINEERING.
            message = (
                "Deterministic extraction cannot honour the locked spec: "
                + str(exc)
            )
            self.ctx.errors.append(message)
            self.ctx.log.append(
                {
                    "timestamp": datetime.utcnow().isoformat(),
                    "agent": self.agent_name,
                    "message": "ENGINEERING stopped: " + message,
                }
            )
            raise DerivedVariableError(message) from exc
        except Exception as exc:  # noqa: BLE001 - record, then abort below
            self._extraction_failed = str(exc)
            self.ctx.errors.append(
                "Deterministic data extraction failed: "
                + str(exc)
                + ". The DataEngineer must not fall back to the "
                + self._raw_file_words()
                + " (I32); the run will report the failure."
            )
            self.ctx.log.append(
                {
                    "timestamp": datetime.utcnow().isoformat(),
                    "agent": self.agent_name,
                    "message": (
                        "Deterministic extraction failed: "
                        + str(exc)
                        + (
                            " -- raw-data-file fallback is disabled (I32)"
                            if dataset_texts.is_generated(
                                getattr(self.ctx, "dataset_name", None)
                            )
                            else " -- raw-CSV fallback is disabled (I32)"
                        )
                    ),
                }
            )

        # Phase 1j batch 30: a causal run whose students with a treatment
        # value the host could not count stops here, before the paid call. The
        # host knows it from its own extraction; no data code can give the
        # host its count. The orchestrator ends the run as a defect of the
        # host (host_check_defect), with no retry.
        if self._extraction:
            not_run = self._uncountable_causal_run(spec)
            if not_run is not None:
                self.ctx.log.append(
                    {
                        "timestamp": datetime.utcnow().isoformat(),
                        "agent": self.agent_name,
                        "message": "ENGINEERING not run: " + not_run["host_check_defect"],
                    }
                )
                return not_run

        de_max_tokens = self._de_max_tokens()
        user_message = self._build_user_message(spec, registry_yaml, revision_instructions)
        llm_response = self.call_llm(user_message, max_tokens=de_max_tokens)

        try:
            code = self._extract_code_block(llm_response)
        except ValueError:
            # LLM omitted code fences — re-prompt explicitly
            llm_response = self.call_llm(
                user_message
                + "\n\nIMPORTANT: Your previous response contained no ```python code block. "
                "You MUST output your complete Python solution inside a ```python ... ``` fence. "
                "Start your response with ```python on the first line.",
                max_tokens=de_max_tokens,
            )
            code = self._extract_code_block(llm_response)
        last_response = llm_response

        # Save generated code for debugging (the output dir exists in a real
        # run; create it defensively for a failed extraction or a unit test).
        os.makedirs(self.ctx.output_dir, exist_ok=True)
        code_path = os.path.join(self.ctx.output_dir, "data_engineer_generated.py")
        with open(code_path, "w", encoding="utf-8") as f:
            f.write(code)

        # Copy deterministic helpers into output_dir so generated code can
        # `import analysis_helpers`. Mirrors the Analyst's pattern
        # (src/agents/analyst.py); pre-Phase-2c the DataEngineer was
        # missing this copy and the helper-using code path failed
        # intermittently. Failure to copy is logged but non-fatal — some
        # generated code may inline reconstruction logic and not need the
        # helper.
        helpers_dst = os.path.join(self.ctx.output_dir, "analysis_helpers.py")
        try:
            shutil.copy2(_HELPERS_SRC, helpers_dst)
        except OSError as exc:
            self.ctx.log.append({
                "timestamp": datetime.utcnow().isoformat(),
                "agent": self.agent_name,
                "message": f"WARNING: Could not copy analysis_helpers.py: {exc}",
            })

        # Clear the artifacts this stage is contracted to produce, so a
        # crashed attempt cannot leave an earlier one's files behind for
        # validation to read as though they were this attempt's output.
        #
        # That is not hypothetical. A run whose retry died at
        # "Analytic sample too small to split (n=0)" -- before it reached
        # any imputation -- was reported to the operator as "NaN values
        # remain in train_X: 11735 cells", counted from the PREVIOUS
        # attempt's train_X.csv. The real failure was in a different
        # error string entirely, and the diagnosis the operator acted on
        # described a file the failing attempt never wrote.
        self._clear_stage_outputs()

        # Execute with up to MAX_ATTEMPTS attempts on failure. Each failure is
        # classified and the classification goes into the retry prompt
        # (§2.2.3), so "try again" is not the whole instruction.
        execution_ok = False
        last_stderr = ""
        failure_log: list[dict[str, Any]] = []
        for attempt in range(self.MAX_ATTEMPTS):
            exec_result = self.execute_code(code)
            if exec_result["returncode"] == 0:
                execution_ok = True
                break
            last_stderr = exec_result.get("stderr") or ""
            from src.error_taxonomy import classify_execution_result

            # I32: classify from the executor's structured result, not just
            # stderr. Docker's OOMKilled flag and a SIGKILL/137 exit code are
            # exactly the cases where stderr is empty.
            classified = classify_execution_result(
                stderr=last_stderr,
                returncode=exec_result.get("returncode"),
                oom_killed=bool(exec_result.get("oom_killed")),
                timed_out=bool(exec_result.get("timed_out")),
                dataset_name=getattr(self.ctx, "dataset_name", None),
            )
            failure_record = {
                "attempt": attempt + 1,
                "class": classified.code,
                "stderr_tail": " ".join(last_stderr.strip().splitlines()[-4:])[:800],
                "exit_code": exec_result.get(
                    "exit_code", exec_result.get("returncode")
                ),
                "oom_killed": bool(exec_result.get("oom_killed")),
                "timed_out": bool(exec_result.get("timed_out")),
                "signal": exec_result.get("signal"),
            }
            failure_log.append(failure_record)
            # I38: keep the script that just failed BEFORE the retry overwrites
            # the generated-code evidence.  preserve_failed_script() in the
            # orchestrator copies _generated_script.py, which only the disabled
            # host fallback writes, so a failed Docker-path script was lost on
            # every retry (0 preserved scripts in the 1f batch).
            self._preserve_failed_code(code, attempt + 1)
            self.ctx.log.append(
                {
                    "timestamp": datetime.utcnow().isoformat(),
                    "agent": self.agent_name,
                    "message": (
                        f"DataEngineer attempt {attempt + 1} failed "
                        f"[{classified.code}; exit code "
                        f"{failure_record['exit_code']}; oom_killed="
                        f"{failure_record['oom_killed']}; timed_out="
                        f"{failure_record['timed_out']}]: {last_stderr[:300]}"
                    ),
                }
            )
            if attempt == self.MAX_ATTEMPTS - 1:
                self.ctx.errors.append(
                    "DataEngineer: code execution failed after "
                    f"{self.MAX_ATTEMPTS} attempts "
                    f"({', '.join(item['class'] for item in failure_log)}). "
                    "Exit codes: "
                    + str([item.get("exit_code") for item in failure_log])
                    + "; oom_killed: "
                    + str([bool(item.get("oom_killed")) for item in failure_log])
                    + ". Last stderr: "
                    + last_stderr[:500]
                )
                break
            fix_message = self._build_fix_message(
                code, exec_result, attempt + 1, classified
            )
            fix_response = self.call_llm(fix_message, max_tokens=de_max_tokens)
            last_response = fix_response
            try:
                code = self._extract_code_block(fix_response)
            except ValueError:
                # No new code block returned — stop retrying
                break
            self._clear_stage_outputs()

        data_report = self._read_data_report(last_response)
        if not execution_ok:
            # Say what actually happened. Validating the directory now would
            # describe files no successful attempt produced. I32: when the
            # executor reports it, the exit code, Docker OOMKilled flag and the
            # timeout fact are carried into the report so an empty stderr is no
            # longer indistinguishable from an out-of-memory kill.
            data_report["validation_passed"] = False
            data_report["execution_failed"] = True
            data_report.setdefault("warnings", [])
            if not isinstance(data_report["warnings"], list):
                data_report["warnings"] = [str(data_report["warnings"])]
            last_failure = failure_log[-1] if failure_log else {}
            oom = bool(last_failure.get("oom_killed"))
            timed_out = bool(last_failure.get("timed_out"))
            exit_code = last_failure.get("exit_code")
            execution_detail = ""
            if oom:
                execution_detail = (
                    "The process was killed by Docker for exceeding the memory "
                    "limit (OOMKilled, exit code " + str(exit_code) + "). The "
                    "DataEngineer must read only analytic_input.csv; the "
                    + self._raw_file_words()
                    + " is not available to its code."
                )
            elif timed_out:
                execution_detail = (
                    "The process exceeded the execution timeout; reduce the work "
                    "and read only analytic_input.csv."
                )
            if execution_detail:
                data_report["warnings"].insert(0, execution_detail)
            data_report["warnings"].insert(
                0,
                "DataEngineer code did not execute successfully; no output "
                "files were produced by this stage. Last error: "
                + " ".join(last_stderr.strip().splitlines()[-3:])[:400],
            )
            data_report["failure_detail"] = {
                "exit_code": exit_code,
                "oom_killed": oom,
                "timed_out": timed_out,
                "stderr_tail": " ".join(last_stderr.strip().splitlines()[-3:])[:400],
            }
        else:
            data_report = self._validate_outputs(data_report)

        if self._extraction_failed:
            data_report["validation_passed"] = False
            data_report.setdefault("warnings", []).insert(
                0,
                "Deterministic extraction failed ("
                + self._extraction_failed
                + "); no model-generated data preparation was accepted. The "
                + self._raw_file_words()
                + " is not available to the DataEngineer (I32).",
            )

        # I33: record the observed value labels per variable so a bad recode can
        # be diagnosed (and so a zero-row recode prints the label set).
        data_report["value_labels"] = self._value_label_report()

        if failure_log:
            data_report["failure_taxonomy"] = failure_log
            failures_path = os.path.join(
                self.ctx.output_dir, "engineering_failures.json"
            )
            try:
                with open(failures_path, "w", encoding="utf-8") as fh:
                    json.dump(
                        {
                            "attempts": len(failure_log),
                            "classes": [item["class"] for item in failure_log],
                            "failures": failure_log,
                            # I32: what an empty stderr cannot say itself.
                            "exit_codes": [
                                item.get("exit_code") for item in failure_log
                            ],
                            "oom_killed": [
                                bool(item.get("oom_killed"))
                                for item in failure_log
                            ],
                            "timed_out": [
                                bool(item.get("timed_out"))
                                for item in failure_log
                            ],
                        },
                        fh,
                        indent=2,
                    )
            except OSError:
                pass

        report_path = os.path.join(self.ctx.output_dir, "data_report.json")
        with open(report_path, "w", encoding="utf-8") as f:
            json.dump(data_report, f, indent=2)

        # I31: after the DataEngineer, recompute every declared derived column
        # from its declared source on the analytic input and compare. A
        # difference (or a column built from anything else) is
        # spec_variable_substituted: blocks from the start and stops at
        # ENGINEERING. Rewrites data_report.json with the fact set, then raises.
        self._verify_spec_variables(data_report)

        return data_report

    # ------------------------------------------------------------------
    # Message builders
    # ------------------------------------------------------------------

    def _raw_file_words(self) -> str:
        return dataset_texts.raw_file_words(
            getattr(self.ctx, "dataset_name", None)
        )

    def _build_user_message(
        self,
        spec: dict,
        registry_yaml: str,
        revision_instructions: str | None,
    ) -> str:
        parts = [
            "## Research Specification",
            "```json",
            json.dumps(spec, indent=2),
            "```",
            "",
            "## Dataset Registry (YAML)",
            "```yaml",
            registry_yaml,
            "```",
            "",
        ]
        if self._extraction:
            derived = self._derived_manifest()
            derived_lines = []
            for name, meta in derived.items():
                labels = (meta.get("recipe") or {}).get("output_labels") or {}
                derived_lines.append(
                    "- "
                    + name
                    + ": sources "
                    + str(meta.get("source_columns"))
                    + "; labels "
                    + json.dumps(labels, ensure_ascii=False)
                )
            parts += [
                "## Analytic input (REQUIRED)",
                "Path: " + str(self._extraction.path),
                "Manifest: " + str(self._extraction.manifest_path),
                "Rows: "
                + str(self._extraction.n_rows)
                + "; columns: "
                + str(self._extraction.n_columns),
                "Columns: " + ", ".join(self._extraction.columns),
                (
                    "Derived variables already present (use them as-is; never "
                    "re-derive them from another column):"
                    if derived_lines
                    else "No derived variables are present in this file."
                ),
                *derived_lines,
                "",
                "Read ONLY analytic_input.csv. It is already typed, and the "
                "host has already read these reserved codes as empty cells: "
                + self._emptied_codes_sentence()
                + " Never turn numbers into missing values from ONE list of "
                "codes for the whole file: a number inside a column's range "
                "in the registry, such as -1.00 on a standardised scale, is "
                "a value. "
                "The raw data file is NOT available to your code: "
                "RAW_DATA_PATH is unset and the "
                + self._raw_file_words()
                + " is not mounted, so the "
                "raw path (including any host path) must not appear in your "
                "script. Do NOT re-derive a variable that is already in the "
                "file. Split, encode, impute and write the train/test artifacts "
                "from this input.",
                "If a variable the spec names is missing from the analytic "
                "input, raise a ValueError that names it and report the failure "
                "in data_report.json. A missing source is a failure to report, "
                "never a reason to choose another column.",
                "",
                self._value_label_context(),
                "",
                # Phase 1j batch 30: the rule for students with no treatment
                # value, with the host's own numbers, in one place.
                *self._treatment_instruction_lines(),
            ]
        else:
            parts += [
                "## Analytic input (REQUIRED)",
                "The deterministic extraction FAILED before the DataEngineer "
                "could start: " + (self._extraction_failed or "unknown error"),
                "The raw data file is NOT available to your code (no "
                "RAW_DATA_PATH and no /data/raw mount). Do NOT attempt to read "
                "the "
                + self._raw_file_words()
                + " and do not fabricate data.",
                "Write a data_report.json with validation_passed=false and "
                "execution_failed=true that names the extraction failure, then "
                "stop.",
                "",
            ]
        parts += [
            "## Output Directory",
            str(self.ctx.output_dir),
            "## Task",
            (
                "Generate Python data preparation code and the expected data_report.json. "
                "Save all output CSV files and data_report.json to the Output Directory above. "
                "Use absolute paths when writing files -- do NOT rely on the working directory."
            ),
        ]
        if revision_instructions:
            parts += [
                "",
                "## Revision Instructions from Critic",
                revision_instructions,
            ]
        return "\n".join(parts)

    def _derived_manifest(self) -> dict[str, dict]:
        """The derived-variable declarations THIS spec uses, from data_manifest.json.

        Phase 1i I18: the Phase 1h extractor resolved every registry recipe and
        the prompt listed them all, so every dev DataEngineer prompt carried the
        HO-3-only derived variables. The extractor now resolves only the recipes
        the spec uses; this filter is the second line of defence, so a stale
        manifest (one written before the fix, or reused from another spec) still
        cannot put another study's derived names in the prompt.
        """
        if not self._extraction:
            return {}
        path = getattr(self._extraction, "manifest_path", "")
        if not path or not os.path.exists(path):
            return {}
        try:
            with open(path, encoding="utf-8") as handle:
                manifest = json.load(handle)
        except (OSError, json.JSONDecodeError):
            return {}
        declared = manifest.get("derived_variables")
        if not isinstance(declared, dict):
            return {}
        from src.derived_recipes import spec_referenced_names

        spec = getattr(self, "_spec", None) or getattr(self.ctx, "research_spec", None) or {}
        used = spec_referenced_names(spec)
        return {
            str(name): meta
            for name, meta in declared.items()
            if str(name) in used
        }

    def _value_label_report(self) -> dict[str, dict]:
        """Observed labels/values for the spec's binary/categorical variables.

        I33: a binary recode comes from each variable's own labels. Recording
        the observed label set lets the retry text and the validation error
        print it when a recode leaves 0 rows.
        """
        if not self._extraction:
            return {}
        roles = spec_role_variables(self._spec)
        if not roles:
            return {}
        path = getattr(self._extraction, "path", "")
        if not path or not os.path.exists(path):
            return {}
        columns = [name for name in roles if name in set(self._extraction.columns)]
        if not columns:
            return {}
        report: dict[str, dict] = {}
        try:
            frame = pd.read_csv(path, usecols=columns, low_memory=False)
        except Exception:  # noqa: BLE001 - label context is best-effort
            return {}
        registry = getattr(self, "_registry", {}) or {}
        try:
            from src.derived_recipes import registry_variable_entries

            entries = registry_variable_entries(registry)
        except Exception:  # noqa: BLE001
            entries = {}
        for name in columns:
            if name not in frame.columns:
                continue
            series = frame[name]
            counts = series.value_counts(dropna=False).head(10)
            observed = {}
            for value, count in counts.items():
                key = "<NA>" if pd.isna(value) else str(value)
                observed[key] = int(count)
            entry = entries.get(name) or {}
            raw_codes_map = entry.get("codebook_codes") or {}
            if not raw_codes_map:
                ds_name = getattr(getattr(self, "ctx", None), "dataset_name", None) or (
                    registry.get("name") if isinstance(registry, dict) else None
                )
                if dataset_texts.is_generated(ds_name):
                    cb = entry.get("codebook")
                    if isinstance(cb, dict):
                        raw_codes_map = cb.get("real_value_labels") or {}
            report[name] = {
                "role": roles.get(name, ""),
                "observed": observed,
                "registry_codebook_codes": {
                    str(key): str(value) for key, value in raw_codes_map.items()
                },
            }
        return report

    def _value_label_context(self) -> str:
        report = self._value_label_report()
        header = (
            "## Value labels (I33: recode each variable from ITS OWN labels, "
            "never a global Yes/No map)"
        )
        if not report:
            return header + "\nNo binary/categorical spec variable is available."
        try:
            with open(
                os.path.join(self.ctx.output_dir, "data_manifest.json"),
                encoding="utf-8",
            ) as handle:
                manifest = json.load(handle)
        except (OSError, ValueError, AttributeError, TypeError):
            manifest = None
        file_value_labels: dict[str, Any] = {}
        file_value_labels_left_out: dict[str, Any] = {}
        if isinstance(manifest, dict) and manifest.get("source_kind") in (
            "sav",
            "zsav",
        ):
            raw_labels = manifest.get("file_value_labels")
            if isinstance(raw_labels, dict):
                file_value_labels = raw_labels
            raw_left_out = manifest.get("file_value_labels_left_out")
            if isinstance(raw_left_out, dict):
                file_value_labels_left_out = raw_left_out
        fold_file_label = None
        if file_value_labels:
            from src.spss_extraction import fold_file_label as _fold_file_label

            fold_file_label = _fold_file_label
        lines = [header]
        for name, info in report.items():
            lines.append(
                "- " + name + " (" + str(info.get("role") or "variable") + "): "
                "observed " + json.dumps(info.get("observed") or {}, ensure_ascii=False)
            )
            var_file_labels = file_value_labels.get(name)
            if isinstance(var_file_labels, dict) and var_file_labels and fold_file_label is not None:
                folded_map: dict[str, str] = {}
                for raw_code, raw_label in var_file_labels.items():
                    if not isinstance(raw_code, str) or not isinstance(raw_label, str):
                        continue
                    code_key = fold_file_label(raw_code)
                    label_val = fold_file_label(raw_label)
                    if code_key is None or label_val is None:
                        continue
                    if code_key not in folded_map:
                        folded_map[code_key] = label_val
                if folded_map:
                    label_line = (
                        "  file value labels (code: label): "
                        + json.dumps(folded_map, ensure_ascii=False)
                    )
                    extra = file_value_labels_left_out.get(name)
                    if (
                        isinstance(extra, int)
                        and not isinstance(extra, bool)
                        and extra > 0
                    ):
                        label_line += f"; and {extra} more codes the file labels"
                    lines.append(label_line)
            registry_codes = info.get("registry_codebook_codes") or {}
            if registry_codes:
                lines.append(
                    "  registry codebook labels: "
                    + json.dumps(registry_codes, ensure_ascii=False)
                )
        lines.append(
            "Map a binary variable from exactly these labels (and its registry "
            "codebook). If the observed label set has no Yes/No values, a global "
            "Yes/No map leaves 0 rows: raise a ValueError that prints the observed "
            "label set instead."
        )
        return "\n".join(lines)

    @staticmethod
    def _stderr_hint(stderr: str) -> str:
        """Targeted diagnosis hints for cryptic pandas/sklearn errors the
        LLM repeatedly fails to root-cause from the traceback alone
        (F-A2-DE-DUPLICATE-KEEP-COLS: deepseek saw the to_numeric
        TypeError three times without connecting it to duplicate column
        labels)."""
        hints = []
        if "arg must be a list, tuple, 1-d array, or Series" in stderr:
            hints.append(
                "DIAGNOSIS: this TypeError almost always means DUPLICATE "
                "COLUMN LABELS — `df[col]` returned a DataFrame, not a "
                "Series, because `col` appears twice (e.g. a variable "
                "listed in both predictors and subgroup columns). Build "
                "the column selection with list(dict.fromkeys([...])) "
                "so every label is unique."
            )
        if "cannot reindex on an axis with duplicate labels" in stderr:
            hints.append(
                "DIAGNOSIS: duplicate column labels in the frame — "
                "de-duplicate the selection list before slicing."
            )
        return ("\n\n" + "\n".join(hints)) if hints else ""

    @staticmethod
    def _execution_facts(exec_result: dict) -> str:
        """The executor's structured facts for the retry prompt (I32).

        Empty stderr used to be indistinguishable from OOM; the sandbox now
        reports exit_code / oom_killed / timed_out and the retry text says
        exactly which happened.
        """
        facts = []
        exit_code = exec_result.get("exit_code", exec_result.get("returncode"))
        if exit_code is not None:
            facts.append("exit code " + str(exit_code))
        if exec_result.get("signal") is not None:
            facts.append("signal " + str(exec_result.get("signal")))
        if exec_result.get("oom_killed"):
            facts.append(
                "Docker reports OOMKilled=true (the process exceeded the memory "
                "limit)"
            )
        if exec_result.get("timed_out"):
            facts.append("the process exceeded the execution timeout")
        if not facts:
            return ""
        return "\n\nExecution result: " + "; ".join(facts) + "."

    def _build_fix_message(
        self, code: str, exec_result: dict, attempt: int, classified: Any = None
    ) -> str:
        BT = chr(96) * 3
        classification = ""
        if classified is not None:
            classification = (
                f"\n\n## Failure class: {classified.code}\n"
                f"{classified.hint}\n"
            )
        return (
            f"The Python code you generated failed to execute "
            f"(attempt {attempt}/{self.MAX_ATTEMPTS}).\n"
            + classification
            + self._execution_facts(exec_result)
            + "\n\n## Failed Code\n"
            + BT + "python\n" + code + "\n" + BT + "\n\n"
            + "## stderr\n"
            + BT + "\n" + exec_result["stderr"][:2000] + "\n" + BT
            + self._stderr_hint(exec_result.get("stderr", ""))
            + "\n\n## stdout\n"
            + BT + "\n" + exec_result["stdout"][:500] + "\n" + BT + "\n\n"
            + self._value_label_context()
            + "\n\nPlease output a corrected "
            + BT + "python code block followed by the expected "
            + BT + "json data_report block. Apply all the same data "
            + "preparation requirements as before. Read only analytic_input.csv."
        )

    # ------------------------------------------------------------------
    # Parsing helpers
    # ------------------------------------------------------------------

    #: Markers of the fenced block that WRITES the stage's outputs.  The first
    #: fenced block in a response is often a small probe (I38, ho_itr_r1: a
    #: 9-line nrows=5 probe ran, no output files were written, and the run
    #: aborted).  Choosing by what a block writes fixes the cause, not a signal.
    OUTPUT_WRITE_MARKERS: tuple[str, ...] = (
        "to_csv(",
        "json.dump(",
        "data_report.json",
        "write_text(",
        "to_parquet(",
        "to_pickle(",
        "savefig(",
        "np.save(",
        "savetxt(",
        "write_csv(",
        "data_report =",
    )

    @classmethod
    def _fenced_code_blocks(cls, text: str) -> list[str]:
        """Every python/plain fenced block, in response order."""
        blocks: list[str] = []
        for match in re.finditer(
            r"```([A-Za-z0-9_+-]*)\s*\n(.*?)```", text, re.DOTALL
        ):
            language = (match.group(1) or "").lower()
            code = (match.group(2) or "").strip()
            if not code:
                continue
            if language not in ("python", "py", ""):
                continue
            blocks.append(code)
        return blocks

    @staticmethod
    def _block_writes_outputs(code: str) -> bool:
        return any(marker in (code or "") for marker in DataEngineer.OUTPUT_WRITE_MARKERS)

    @classmethod
    def _extract_code_block(cls, text: str) -> str:
        """Extract the fenced block that writes the outputs, not the first one.

        Phase 1g section 7.2 / I38: run the block that writes the stage
        contract files.  When no block contains an output-writing marker the
        last block is used (a response's deliverable is its final block); when
        no fenced block exists the caller's re-prompt path runs as before.
        """
        blocks = cls._fenced_code_blocks(text)
        if not blocks:
            raise ValueError("No Python code block found in LLM response")
        for code in reversed(blocks):
            if cls._block_writes_outputs(code):
                return code
        return blocks[-1]

    def _preserve_failed_code(self, code: str, attempt: int) -> str:
        """Keep the exact code that failed (I38), one file per attempt.

        data_engineer_generated.py is overwritten by the next attempt, and the
        orchestrator's preserve_failed_script() copies _generated_script.py,
        which only the disabled host fallback writes -- so a Docker-path failed
        script was never kept.  Best effort: a copy failure never masks the
        original failure.
        """
        if not code or not getattr(self.ctx, "output_dir", ""):
            return ""
        path = os.path.join(
            str(self.ctx.output_dir), f"_failed_script_attempt{int(attempt)}.py"
        )
        try:
            with open(path, "w", encoding="utf-8") as handle:
                handle.write(code)
        except OSError:
            return ""
        return path

    @staticmethod
    def _extract_json_block(text: str) -> str:
        """Extract the first ```json ... ``` block from LLM output."""
        match = re.search(r"```json\s*\n(.*?)```", text, re.DOTALL)
        if match:
            return match.group(1).strip()
        raise ValueError("No JSON block found in LLM response")

    # ------------------------------------------------------------------
    # Execution environment and post-DataEngineer spec checks (I30-I33)
    # ------------------------------------------------------------------
    def execute_code(self, code: str, timeout_s: int = 300) -> dict:
        """Run generated code WITHOUT the raw data (I32).

        The DataEngineer stage reads only the deterministic extract, so the
        executor is given no raw path: the container has no /data/raw mount and
        no RAW_DATA_PATH. This is the environment half of the
        prompt/user-message/environment agreement; the other half is in
        agent_prompts/data_engineer.yaml and the user message.
        """
        return self._executor.run(
            code=code,
            output_dir=self.ctx.output_dir,
            raw_data_path=None,
            timeout_s=timeout_s,
        )

    def _recode_issues(self) -> list[str]:
        """I33: a binary recode that leaves 0 rows (or one class) is a hard error.

        The message prints the observed label set, so the retry learns which
        labels to map -- never a global Yes/No map.
        """
        extraction = getattr(self, "_extraction", None)
        if not extraction:
            return []
        path = getattr(extraction, "path", "")
        if not path or not os.path.exists(path):
            return []
        roles = spec_role_variables(self._spec)
        if not roles:
            return []
        columns = [
            name for name in roles if name in set(getattr(extraction, "columns", []) or [])
        ]
        if not columns:
            return []
        issues: list[str] = []
        try:
            frame = pd.read_csv(path, usecols=columns, low_memory=False)
        except Exception:  # noqa: BLE001 - the validation below reports file errors
            return issues
        labels = self._value_label_report()
        for name, role in roles.items():
            if name not in frame.columns:
                continue
            series = frame[name]
            seen = series.dropna()
            label_set = json.dumps(
                (labels.get(name) or {}).get("observed") or {}, ensure_ascii=False
            )
            if len(seen) == 0:
                issues.append(
                    f"{role or 'variable'} '{name}' has 0 observed rows in "
                    f"analytic_input.csv; observed label set: {label_set}. A "
                    "recode that leaves 0 rows is a hard error -- map the "
                    "variable from its own labels, never a global Yes/No map."
                )
            elif seen.nunique() < 2 and str(
                (self._spec.get("outcome_type") or "")
            ).lower() in ("binary", "categorical"):
                if name == str(self._spec.get("outcome_variable") or ""):
                    issues.append(
                        f"Outcome '{name}' has only one observed class "
                        f"({sorted(map(str, seen.unique()))}); observed label set: "
                        f"{label_set}. Map the variable from its own labels, "
                        "never a global Yes/No map."
                    )
        for artifact in ("train_y.csv", "test_y.csv"):
            artifact_path = os.path.join(self.ctx.output_dir, artifact)
            if not os.path.exists(artifact_path):
                continue
            try:
                artifact_frame = pd.read_csv(artifact_path)
            except Exception:  # noqa: BLE001
                continue
            if len(artifact_frame) == 0:
                issues.append(
                    artifact + " has 0 rows after the outcome recode; observed "
                    "label sets: "
                    + json.dumps(
                        {name: (labels.get(name) or {}).get("observed") or {} for name in roles},
                        ensure_ascii=False,
                    )
                )
        return issues

    def _verify_spec_variables(self, data_report: dict) -> None:
        """I31: recompute every declared derived column and compare (fail-closed).

        A difference, or a delivered column whose declared source is absent
        ("a column built from anything else"), is spec_variable_substituted.
        The fact blocks from the start: data_report.json is rewritten with the
        flag/findings and SpecVariableSubstitutedError stops the run at
        ENGINEERING.
        """
        if not self._extraction:
            return
        declarations, _problems = resolve_derived_variables(
            self._spec, getattr(self, "_registry", {}), strict=False
        )
        path = getattr(self._extraction, "path", "")
        try:
            outcome = check_analytic_input_file(path, declarations, self._spec)
        except RecipeError as exc:
            outcome = {
                "ok": False,
                "findings": [
                    {
                        "code": "spec_variable_substituted",
                        "severity": "error",
                        "message": "the derived-variable recipes cannot be "
                        "recomputed on the analytic input: " + str(exc),
                        "where": "analytic_input.csv",
                        "snippet": "",
                        "source": "derived_recipes",
                    }
                ],
                "checked": {},
            }
        findings = list(outcome.get("findings") or [])
        if not findings:
            return
        message = "spec_variable_substituted: " + "; ".join(
            str(finding.get("message") or "") for finding in findings[:3]
        )
        data_report["validation_passed"] = False
        data_report["spec_variable_substituted"] = True
        data_report["spec_variable_findings"] = findings
        warnings = data_report.setdefault("warnings", [])
        if not isinstance(warnings, list):
            warnings = data_report["warnings"] = [str(warnings)]
        warnings.insert(0, message)
        self.ctx.errors.append(message)
        self.ctx.log.append(
            {
                "timestamp": datetime.utcnow().isoformat(),
                "agent": self.agent_name,
                "message": "ENGINEERING stopped: " + message,
            }
        )
        report_path = os.path.join(self.ctx.output_dir, "data_report.json")
        try:
            with open(report_path, "w", encoding="utf-8") as handle:
                json.dump(data_report, handle, indent=2)
        except OSError:
            pass
        raise SpecVariableSubstitutedError(message, findings)

    def _read_data_report(self, fallback_llm_response: str) -> dict:
        """Read data_report.json written by the generated code, or fall back to LLM JSON."""
        report_path = os.path.join(self.ctx.output_dir, "data_report.json")
        if os.path.exists(report_path):
            with open(report_path, encoding="utf-8") as f:
                return json.load(f)
        # Try to parse the JSON block from the LLM response
        try:
            raw_json = self._extract_json_block(fallback_llm_response)
            return json.loads(raw_json)
        except (ValueError, json.JSONDecodeError):
            pass
        # Last resort: return a minimal report flagged as failed
        return {
            "dataset": self.ctx.dataset_name,
            "original_n": 0,
            "analytic_n": 0,
            "n_train": 0,
            "n_test": 0,
            "outcome_variable": "",
            "outcome_type": "",
            "class_balance": None,
            "n_predictors_raw": 0,
            "n_predictors_encoded": 0,
            "missingness_summary": {},
            "variables_flagged": [],
            "validation_passed": False,
            "warnings": ["data_report.json was not written and could not be parsed from LLM output"],
        }

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------

    #: Files this stage is contracted to produce. Cleared before every
    #: execution attempt so a crash cannot leave an earlier attempt's
    #: output to be validated as though it were this one's.
    STAGE_OUTPUTS: tuple[str, ...] = (
        "train_X.csv",
        "train_y.csv",
        "test_X.csv",
        "test_y.csv",
        "train_school_ids.csv",
        "test_school_ids.csv",
        "test_protected.csv",
        "items_analytic.csv",
        "panel_analytic.csv",
        "data_report.json",
        # Phase 1j batch 30: the record of the host's comparison of the two
        # design files with its count; a later attempt must not leave an
        # earlier attempt's "passed".
        "treatment_check.json",
    )

    def _clear_stage_outputs(self) -> None:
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

    def _validate_outputs(self, data_report: dict) -> dict:
        """
        Read the generated CSVs and enforce SPEC §4.2 validation checks.
        Mutates and returns data_report with updated fields and any new warnings.

        causal_did runs use a split-less panel contract instead — see
        :meth:`_validate_panel_outputs`.
        """
        spec = getattr(self.ctx, "research_spec", None) or {}
        if spec.get("task_type") == "causal_did":
            return self._validate_panel_outputs(data_report)
        if spec.get("task_type") == "psychometrics":
            return self._validate_items_outputs(data_report)

        output_dir = self.ctx.output_dir
        issues: list[str] = list(self._recode_issues())

        # Check all four required CSV files exist
        required_files = ["train_X.csv", "train_y.csv", "test_X.csv", "test_y.csv"]
        for fname in required_files:
            if not os.path.exists(os.path.join(output_dir, fname)):
                issues.append(f"Missing output file: {fname}")

        # Check test_protected.csv (non-fatal warning if missing — subgroup analysis
        # will be skipped by Analyst but the pipeline can continue)
        if not os.path.exists(os.path.join(output_dir, "test_protected.csv")):
            data_report.setdefault("warnings", []).append(
                "test_protected.csv was not written; subgroup analysis will be skipped."
            )

        if issues:
            data_report["validation_passed"] = False
            data_report.setdefault("warnings", []).extend(issues)
            self._ensure_multilevel_warning(data_report)
            return data_report

        # Load CSVs
        try:
            train_X = pd.read_csv(os.path.join(output_dir, "train_X.csv"))
            train_y = pd.read_csv(os.path.join(output_dir, "train_y.csv"))
            test_X = pd.read_csv(os.path.join(output_dir, "test_X.csv"))
            test_y = pd.read_csv(os.path.join(output_dir, "test_y.csv"))
        except Exception as exc:
            data_report["validation_passed"] = False
            data_report.setdefault("warnings", []).append(
                f"Failed to read output CSV files: {exc}"
            )
            self._ensure_multilevel_warning(data_report)
            return data_report

        # Check: no NaN remaining
        for name, df in [
            ("train_X", train_X),
            ("train_y", train_y),
            ("test_X", test_X),
            ("test_y", test_y),
        ]:
            nan_count = int(df.isna().sum().sum())
            if nan_count > 0:
                issues.append(f"NaN values remain in {name}: {nan_count} cells")

        # Check: no zero-variance (constant) predictors. Phase 3b.5 narrow
        # exception #1: drop+warn instead of fail. Zero-variance one-hot
        # columns are an artifact of school-aware splits where rare
        # categories appear in test but not train (or vice versa). They
        # carry no predictive/causal signal and the prediction model
        # battery + causal estimators are robust to dropping them. The
        # original behavior (validation fail) blocks downstream Analyst /
        # Critic / Writer / LSAR stages from running on otherwise-valid
        # data — that is in scope for unblocking under the in-phase fix
        # policy. The DataEngineer agent's generated code should also
        # drop these proactively (post-3b.5 skill-content work).
        zero_var_cols = [
            col for col in train_X.columns if train_X[col].nunique() <= 1
        ]
        if zero_var_cols:
            train_X = train_X.drop(columns=zero_var_cols)
            test_X = test_X.drop(columns=zero_var_cols, errors="ignore")
            train_X.to_csv(os.path.join(output_dir, "train_X.csv"), index=False)
            test_X.to_csv(os.path.join(output_dir, "test_X.csv"), index=False)
            data_report.setdefault("warnings", []).append(
                f"Dropped {len(zero_var_cols)} zero-variance predictor(s) "
                f"introduced during one-hot encoding (rare categories in "
                f"test but not train, or vice versa): {zero_var_cols}"
            )

        # Update report with ground-truth counts from files
        data_report["n_train"] = len(train_X)
        data_report["n_test"] = len(test_X)
        data_report["n_predictors_encoded"] = len(train_X.columns)

        # Phase 1j batch 30: in a causal run the two design files hold the
        # students the host counted from its own extraction (an outcome and a
        # treatment value), in the host's arms. Compared here, in this
        # agent's own validation, so that it runs on every execution of the
        # data stage: the first, a retry, a revision cycle's. Where the host
        # could not count, the check fails closed and says whose fault it is.
        if spec.get("task_type") in ("causal_soo", "causal_itr"):
            from src import treatment_facts
            from src.causal_data_contract import repair_dummied_treatment

            # The host's own repair first: a treatment written as a pair of
            # dummy columns (<name>_0, <name>_1) is collapsed to one column
            # by the host after this validation (three of the 38 recorded
            # causal runs, one of them released with the right students).
            # The check below knows one column, so the same repair runs
            # here, and its note is kept as the orchestrator keeps it.
            try:
                repair_note = repair_dummied_treatment(output_dir, spec)
            except (ValueError, TypeError, KeyError) as exc:
                # A pair the repair cannot collapse (one of the two columns
                # has empty cells: the cast to 0/1 raises). A fault of the
                # files, which the data stage gets its retry for.
                repair_note = None
                issues.append(
                    "The treatment is written as a pair of dummy columns that cannot be "
                    "read as one 0/1 column ("
                    + type(exc).__name__
                    + ": "
                    + (str(exc).splitlines() or [""])[0][:160]
                    + "). Write ONE treatment column that holds only 0 and 1, with no "
                    "empty cell, in train_X.csv and test_X.csv."
                )
            if repair_note:
                data_report.setdefault("warnings", []).append(repair_note)
                # The orchestrator logged this repair when it made it; it
                # finds nothing to repair now, so the line is written here.
                self.ctx.log.append(
                    {
                        "timestamp": datetime.utcnow().isoformat(),
                        "agent": self.agent_name,
                        "message": repair_note,
                    }
                )
                train_X = pd.read_csv(os.path.join(output_dir, "train_X.csv"))
                test_X = pd.read_csv(os.path.join(output_dir, "test_X.csv"))
                data_report["n_predictors_encoded"] = len(train_X.columns)

            facts = self._treatment_facts()
            treatment_record: dict = {}
            treatment_faults = treatment_facts.check_files(
                facts, train_X, test_X, data_report, spec, treatment_record
            )
            # The record of the comparison is a file of its own in the run's
            # folder. It is not put into the data report, whose every number
            # becomes a key the Writer may print.
            try:
                with open(
                    os.path.join(output_dir, "treatment_check.json"), "w", encoding="utf-8"
                ) as handle:
                    json.dump(treatment_record, handle, indent=2)
                    handle.write(chr(10))
            except OSError:
                pass
            if treatment_faults and not (
                isinstance(facts, dict) and facts.get("countable")
            ):
                # Not a fault the data code can repair: the orchestrator
                # stops the run as a defect of the host and spends no retry.
                data_report["host_check_defect"] = treatment_faults[0]
            issues.extend(treatment_faults)

        # Propagate issues
        if issues:
            data_report["validation_passed"] = False
            data_report.setdefault("warnings", []).extend(issues)

        self._ensure_multilevel_warning(data_report)
        return data_report

    def _uncountable_causal_run(self, spec: dict) -> dict | None:
        """The report of a causal run the host could not count, or None.

        Returned before the data stage's model call, so that nothing is paid
        for a run that cannot be checked.
        """
        if (spec or {}).get("task_type") not in ("causal_soo", "causal_itr"):
            return None
        facts = self._treatment_facts()
        if isinstance(facts, dict) and facts.get("countable"):
            return None
        why = facts.get("why_not") if isinstance(facts, dict) else None
        sentence = (
            "The host could not count the students who have a treatment value ("
            + (str(why) if why else "data_manifest.json holds no treatment_facts for this causal run")
            + "), so the files of a data stage could not be checked against it. "
            "The data stage was not run."
        )
        return {
            "validation_passed": False,
            "analytic_n": 0,
            "warnings": [sentence],
            "host_check_defect": sentence,
        }

    def _emptied_codes_sentence(self) -> str:
        """What the host's extraction read as no value in this run's file.

        Reads ``data_manifest.json`` and states the extraction's rule in
        words, then lists the columns and codes emptied in this file:

        - For an SPSS manifest (``source_kind`` ``"sav"`` or ``"zsav"``),
          states the SPSS file's own rule (values and ranges the file declares
          as missing, codes each variable's registry entry lists, and blank
          text values), lists columns from ``reserved_code_cells``, and also
          lists ``undeclared_like_missing`` codes that stayed values.
        - For every other readable manifest (CSV runs, or a missing or other
          ``source_kind``), keeps the NCES CSV words and lists numeric columns
          from ``reserved_code_cells``.
        - For a missing, unreadable, or malformed manifest (including one whose
          ``columns`` entry is not a mapping), keeps the NCES CSV words, lists
          none, and states that the manifest could not be read.

        It claims nothing about a column it does not list beyond what the
        rule says.
        """
        rule = (
            "in a continuous variable, -8 and -9; in a continuous variable that "
            "has a range in the registry, every whole negative number below "
            "that range; and the codes a variable's own registry entry lists."
        )
        tail = (
            " In a continuous variable that has no range in the registry, a "
            "reserved code other than -8 and -9 is still a number in the file. "
            "In a categorical or binary variable the missing-value labels "
            "(text) are empty cells too and are not listed here; where such a "
            "variable is stored as numbers, a reserved code may still be a "
            "number in the file: read the variable's codes in the registry."
        )
        try:
            with open(
                os.path.join(self.ctx.output_dir, "data_manifest.json"), encoding="utf-8"
            ) as handle:
                manifest = json.load(handle)
        except (OSError, ValueError, AttributeError):
            manifest = None
        columns = manifest.get("columns") if isinstance(manifest, dict) else None
        if not isinstance(columns, dict):
            return (
                rule
                + " (The manifest of this file could not be read, so the columns "
                "it did this in are not listed here.)"
                + tail
            )
        named = []
        for name in sorted(columns):
            cells = columns[name].get("reserved_code_cells") if isinstance(columns[name], dict) else None
            if isinstance(cells, dict) and cells:
                named.append(name + " (" + ", ".join(sorted(cells)) + ")")
        if manifest.get("source_kind") in ("sav", "zsav"):
            spss_rule = (
                "in every variable, the values and the ranges the data file "
                "itself declares as missing, the codes a variable's own "
                "registry entry lists, and in a text variable a blank value."
            )
            if not named:
                here = " In this file no variable held a declared or listed code."
            else:
                here = " In this file, by column (codes): " + "; ".join(named[:40])
                if len(named) > 40:
                    here += (
                        "; and "
                        + str(len(named) - 40)
                        + " more columns, listed in data_manifest.json under reserved_code_cells"
                    )
                here += "."
            undeclared = []
            for name in sorted(columns):
                cells = (
                    columns[name].get("undeclared_like_missing")
                    if isinstance(columns[name], dict)
                    else None
                )
                if isinstance(cells, dict) and cells:
                    undeclared.append(name + " (" + ", ".join(sorted(cells)) + ")")
            if undeclared:
                undeclared_here = (
                    " In this file, codes the file labels like missing but does "
                    "not declare, and the registry does not list, are still "
                    "values, by column (codes): "
                    + "; ".join(undeclared[:40])
                )
                if len(undeclared) > 40:
                    undeclared_here += (
                        "; and "
                        + str(len(undeclared) - 40)
                        + " more columns, listed in data_manifest.json under undeclared_like_missing"
                    )
                undeclared_here += "."
            else:
                undeclared_here = ""
            spss_tail = (
                " A value the file does not declare as missing and the "
                "registry does not list is a value."
            )
            return spss_rule + here + undeclared_here + spss_tail
        if not named:
            here = " In this file no continuous variable held such a code."
        else:
            here = " In this file, by column (codes): " + "; ".join(named[:40])
            if len(named) > 40:
                here += (
                    "; and "
                    + str(len(named) - 40)
                    + " more columns, listed in data_manifest.json under reserved_code_cells"
                )
            here += "."
        return rule + here + tail

    def _treatment_instruction_lines(self) -> list[str]:
        from src import treatment_facts

        return treatment_facts.instruction_lines(self._treatment_facts())

    def _treatment_facts(self) -> dict | None:
        """The host's count of who has a treatment value, from data_manifest.json."""
        path = os.path.join(self.ctx.output_dir, "data_manifest.json")
        try:
            with open(path, encoding="utf-8") as handle:
                manifest = json.load(handle)
        except (OSError, ValueError):
            return None
        facts = manifest.get("treatment_facts") if isinstance(manifest, dict) else None
        return facts if isinstance(facts, dict) else None

    def _validate_panel_outputs(self, data_report: dict) -> dict:
        """causal_did panel contract (V4 Phase B): split-less validation.

        Checks panel_analytic.csv against the research_spec's design
        columns instead of the prediction-mode train/test artifacts.
        """
        output_dir = self.ctx.output_dir
        spec = getattr(self.ctx, "research_spec", None) or {}
        issues: list[str] = list(self._recode_issues())

        path = os.path.join(output_dir, "panel_analytic.csv")
        if not os.path.exists(path):
            issues.append("Missing output file: panel_analytic.csv")
        else:
            try:
                panel = pd.read_csv(path)
            except Exception as exc:
                panel = None
                issues.append(f"Failed to read panel_analytic.csv: {exc}")
            if panel is not None:
                group = spec.get("group_variable", "")
                post = spec.get("post_variable", "")
                outcome = (spec.get("outcome") or {}).get("variable", "")
                required = [c for c in (group, post, outcome) if c]
                missing = [c for c in required if c not in panel.columns]
                if missing:
                    issues.append(
                        f"panel_analytic.csv missing required columns: {missing}"
                    )
                else:
                    if len(panel) < 1000:
                        issues.append(
                            f"Panel too small: {len(panel)} rows < 1000"
                        )
                    if panel[outcome].isna().any():
                        issues.append(
                            f"Primary outcome '{outcome}' has NaN rows — "
                            "drop them, never impute an outcome."
                        )
                    for col in (group, post):
                        vals = set(pd.unique(panel[col].dropna()))
                        if not vals <= {0, 1}:
                            issues.append(
                                f"Design column '{col}' is not binary 0/1: "
                                f"{sorted(vals)[:6]}"
                            )
                    cells = panel.groupby([group, post]).size()
                    if len(cells) < 4 or int(cells.min()) < 200:
                        issues.append(
                            f"Degenerate 2x2 design: cell counts "
                            f"{cells.to_dict()} (need all four cells >= 200)"
                        )
                    data_report["analytic_n"] = len(panel)
                    data_report["n_train"] = len(panel)
                    data_report["n_test"] = 0  # no split by design

        if issues:
            data_report["validation_passed"] = False
            data_report.setdefault("warnings", []).extend(issues)
        self._ensure_multilevel_warning(data_report)
        return data_report

    def _validate_items_outputs(self, data_report: dict) -> dict:
        """psychometrics item-matrix contract (V4): split-less validation.

        Checks items_analytic.csv against the research_spec's item and
        grouping columns; items must be integer categories or NaN, never
        imputed (missingness is expected and reported, not an error).
        """
        output_dir = self.ctx.output_dir
        spec = getattr(self.ctx, "research_spec", None) or {}
        issues: list[str] = list(self._recode_issues())

        path = os.path.join(output_dir, "items_analytic.csv")
        if not os.path.exists(path):
            issues.append("Missing output file: items_analytic.csv")
        else:
            try:
                items = pd.read_csv(path)
            except Exception as exc:
                items = None
                issues.append(f"Failed to read items_analytic.csv: {exc}")
            if items is not None:
                item_cols = spec.get("item_columns") or []
                if spec.get("item_construction"):
                    # log-mode WINS over any item_columns the PF refine
                    # step invented (F-W2-PF-ITEMCOLS: its output schema
                    # demands the field, so it fills it with junk)
                    item_cols = []
                if not item_cols and spec.get("item_construction"):
                    # log-mode: items are DERIVED (t<template_id> columns)
                    item_cols = [c for c in items.columns
                                 if str(c).startswith("t")
                                 and str(c) != "user_id"]
                    if len(item_cols) < 3:
                        issues.append(
                            "Log-mode item matrix has fewer than 3 derived "
                            f"item columns ({len(item_cols)})")
                    if not os.path.exists(os.path.join(output_dir,
                                                       "q_matrix.json")):
                        issues.append(
                            "Missing q_matrix.json (required in "
                            "item_construction mode)")
                group_cols = spec.get("grouping_vars") or []
                missing = [c for c in item_cols + group_cols
                           if c not in items.columns]
                if missing:
                    issues.append(
                        f"items_analytic.csv missing columns: {missing}")
                else:
                    if len(items) < 1000:
                        issues.append(
                            f"Item matrix too small: {len(items)} rows < 1000")
                    for c in item_cols:
                        v = pd.to_numeric(items[c], errors="coerce")
                        vals = set(v.dropna().unique())
                        if not vals:
                            issues.append(f"Item '{c}' has no observed values")
                        elif not all(float(x).is_integer() and 0 <= x <= 10
                                     for x in vals):
                            # 0/1 = binary correctness (CDM/log data);
                            # 1..k = Likert categories - both valid
                            issues.append(
                                f"Item '{c}' has non-categorical values: "
                                f"{sorted(vals)[:6]} (expect integers 0-10; "
                                "sentinels must be NaN)")
                        if v.notna().mean() < 0.5:
                            data_report.setdefault("warnings", []).append(
                                f"Item '{c}' is {100*(1-v.notna().mean()):.0f}% "
                                "missing - flag as limitation.")
                    data_report["analytic_n"] = int(len(items))
                    data_report["n_train"] = int(len(items))
                    data_report["n_test"] = 0  # no split by design
                    # Phase 1j WP4: one checked reverse-coding step. The
                    # prompt asks the generated code to reverse-key items;
                    # the direction is CHECKED here against the non-reversed
                    # anchor items, and an item still scored the other way is
                    # reversed by code (never twice). The record is what the
                    # analysis and the paper read.
                    reverse = [c for c in (spec.get("reverse_items") or []) if c in items.columns]
                    if reverse:
                        from src.analysis_engine import check_item_direction, reverse_items_in_code

                        check = check_item_direction(items, item_cols, reverse)
                        flip = [c for c, row in check["items"].items() if row["state"] == "not_reversed"]
                        if flip:
                            codes = spec.get("response_codes") or None
                            items = reverse_items_in_code(items, flip, codes)
                            items.to_csv(path, index=False)
                            check = dict(check, reversed_by_code=flip, after=check_item_direction(items, item_cols, reverse))
                        undetermined = [c for c, row in check["items"].items() if row["state"] == "undetermined"]
                        if undetermined:
                            data_report.setdefault("warnings", []).append(
                                "reverse-keyed item(s) with no clear direction against the anchor items: "
                                + ", ".join(undetermined))
                        data_report["reverse_coding"] = check
                        data_report["reversed_applied"] = reverse

        if issues:
            data_report["validation_passed"] = False
            data_report.setdefault("warnings", []).extend(issues)
        self._ensure_multilevel_warning(data_report)
        self._populate_generated_survey_design(
            data_report,
            list(items.columns) if items is not None else [],
        )
        return data_report

    def _populate_generated_survey_design(
        self, data_report: dict, analytic_cols: list[str]
    ) -> None:
        """Record code-free survey_design facts on generated psychometric runs (B64-2b/S2)."""
        ds_name = getattr(getattr(self, "ctx", None), "dataset_name", None)
        if not dataset_texts.is_generated(ds_name):
            return
        reg = getattr(self, "_registry", None)
        reg_sd = reg.get("survey_design") if isinstance(reg, dict) else None
        if not isinstance(reg_sd, dict):
            reg_sd = {}
        manifest: dict[str, Any] = {}
        manifest_path = os.path.join(self.ctx.output_dir, "data_manifest.json")
        if os.path.exists(manifest_path):
            try:
                with open(manifest_path, encoding="utf-8") as handle:
                    loaded = json.load(handle)
                if isinstance(loaded, dict):
                    manifest = loaded
            except (OSError, ValueError):
                manifest = {}
        manifest_cols = manifest.get("columns") if isinstance(manifest.get("columns"), dict) else {}
        extract_cols = set(getattr(getattr(self, "_extraction", None), "columns", None) or ())
        if not extract_cols and manifest_cols:
            extract_cols = {str(k) for k in manifest_cols}
        analytic_set = {str(c) for c in (analytic_cols or ())}

        cluster_cfg = reg_sd.get("cluster") if isinstance(reg_sd.get("cluster"), dict) else {}
        cluster_unit = str(cluster_cfg.get("unit") or "school").strip().lower() or "school"
        cluster_col = str(cluster_cfg.get("id_variable") or "").strip() or None
        cluster_in_extract = bool(cluster_col and cluster_col in extract_cols)
        cluster_in_analytic = bool(cluster_col and cluster_col in analytic_set)
        n_clusters_in_extract: int | None = None
        if cluster_col and isinstance(manifest_cols.get(cluster_col), dict):
            raw_nu = manifest_cols[cluster_col].get("n_unique")
            if isinstance(raw_nu, int) and not isinstance(raw_nu, bool) and raw_nu > 0:
                n_clusters_in_extract = raw_nu
        if n_clusters_in_extract is None and cluster_in_extract:
            ext_path = getattr(getattr(self, "_extraction", None), "path", "")
            if ext_path and os.path.exists(ext_path):
                try:
                    ser = pd.read_csv(ext_path, usecols=[cluster_col], low_memory=False)[cluster_col]
                    n_clusters_in_extract = int(ser.dropna().nunique())
                except Exception:  # noqa: BLE001
                    n_clusters_in_extract = None

        weights_cfg = reg_sd.get("weights") if isinstance(reg_sd.get("weights"), dict) else {}
        weight_col = (
            str(
                weights_cfg.get("primary_weight")
                or reg_sd.get("documented_primary_weight")
                or ""
            ).strip()
            or None
        )
        weight_in_extract = bool(weight_col and weight_col in extract_cols)
        # Batch 66 (B66-3): say where a documented weight lives when the host
        # extract does not carry it (round 119's paper put it "in the extract").
        weight_tail = (
            "the survey's sampling weight is documented in its codebook, is absent "
            "from the host data extract, and is not applied."
            if weight_col and not weight_in_extract
            else "sampling weights are not applied."
        )

        if cluster_in_extract and not cluster_in_analytic:
            note = (
                f"The {cluster_unit} identifier is present in the host data extract "
                "but excluded from the item analysis matrix and not modeled in "
                "single-level estimation; " + weight_tail
            )
        elif cluster_in_extract and cluster_in_analytic:
            note = (
                f"The {cluster_unit} identifier is present in the extract and item "
                "analysis matrix; single-level psychometric models do not model "
                "clustering, and " + weight_tail
            )
        else:
            note = (
                "No cluster identifier or sampling weight is modeled in this "
                "unweighted single-level analysis."
            )
            if weight_col and not weight_in_extract:
                note += " The survey's sampling weight is documented in its codebook and is absent from the host data extract."

        data_report["survey_design"] = {
            "cluster_unit": cluster_unit,
            "cluster_column": cluster_col,
            "cluster_in_extract": cluster_in_extract,
            "cluster_in_analytic_file": cluster_in_analytic,
            "cluster_modeled": False,
            "n_clusters_in_extract": n_clusters_in_extract,
            "weight_column": weight_col,
            "weight_in_extract": weight_in_extract,
            "weight_modeled": False,
            "note": note,
        }
        report_path = os.path.join(self.ctx.output_dir, "data_report.json")
        if os.path.exists(report_path):
            try:
                with open(report_path, "w", encoding="utf-8") as handle:
                    json.dump(data_report, handle, indent=2)
            except OSError:
                pass

    def _ensure_multilevel_warning(self, data_report: dict) -> None:
        multilevel_msg = self.dataset_adapter.get_multilevel_warning()
        if multilevel_msg is None:
            return
        warnings = data_report.setdefault("warnings", [])
        if not any(multilevel_msg in w for w in warnings):
            warnings.append(multilevel_msg)
