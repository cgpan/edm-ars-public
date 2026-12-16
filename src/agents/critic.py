"""Critic agent: reviews all pipeline outputs and issues PASS/REVISE/ABORT verdicts."""
from __future__ import annotations

import json
import os
import re
from datetime import datetime
from typing import Any

import yaml

from src import dataset_texts, prompt_layout
from src.agents.base import BaseAgent, TruncatedResponseError, parse_llm_json
from src.results_view import agent_data_report_view, agent_results_view

_VALID_VERDICTS = {"PASS", "REVISE", "ABORT"}
# Default valid agents for revision targeting (overridden by TaskTemplate at runtime)
_DEFAULT_VALID_AGENTS = {"ProblemFormulator", "DataEngineer", "Analyst"}

# Backward-compatible alias for tests that import this constant
_VALID_AGENTS = _DEFAULT_VALID_AGENTS

_REQUIRED_REVIEW_KEYS = {
    "overall_verdict",
    "overall_quality_score",
    "problem_formulation_review",
    "data_preparation_review",
    "analysis_review",
    "substantive_review",
    "revision_instructions",
}


_OPTIONAL_REVIEW_KEYS: set[str] = {"novelty_review"}

#: Phase 1g section 7.2 I37: the Critic has its own token budget.  The review is
#: one large JSON deliverable (LENS A/B/C scratchpad + the report), and 8,192
#: tokens cut both cycle-2 responses in rev2_ITR_r3 mid-JSON.  The prompt YAML
#: carries the budget; this floor keeps a config that predates the key from
#: resolving back to the old 8,192 ceiling.
#: Phase 1j WP-T T4: 1.5 x the Critic's 1i 99th-percentile completion (10,736
#: tokens -> 16,104), lowered from the old 16,384 floor; never raised.
#: Evidence: runs/phase1j_output_caps.md.
_CRITIC_MIN_MAX_TOKENS = 16104
#: One truncation retry doubles the budget, never past this ceiling.
_CRITIC_MAX_MAX_TOKENS = 65536

#: Appended to the second call when the first response hit the ceiling: a
#: shorter schema needs less room, so the retry changes both the budget and the
#: shape it asks for.
_COMPACT_SCHEMA_INSTRUCTION = (
    "\n\nCOMPACT SCHEMA (the previous response was cut off at the token "
    "ceiling). Re-emit the COMPLETE review_report as ONE json code block and "
    "nothing else: keep these top-level keys - overall_verdict, "
    "overall_quality_score, problem_formulation_review, data_preparation_review, "
    "analysis_review, substantive_review, revision_instructions; make every "
    "section a short object (score + at most 3 short issue strings); put each "
    "agents revision instructions in one short sentence list; omit "
    "novelty_review, all explanatory prose and every repeated quotation."
)


class Critic(BaseAgent):
    """Reviews research_spec, data_report, and results to issue a quality verdict."""

    def run(
        self,
        research_spec: dict | None = None,
        data_report: dict | None = None,
        results_object: dict | None = None,
        revision_cycle: int | None = None,
        findings_memory_summary: str = "",
        pre_critic_failures: list | None = None,
        **kwargs: Any,
    ) -> dict:
        """
        Args:
            research_spec: ProblemFormulator output (falls back to ctx if None).
            data_report: DataEngineer output (falls back to ctx if None).
            results_object: Analyst output (falls back to ctx if None).
            revision_cycle: Current revision cycle (falls back to ctx.revision_cycle).

        Returns:
            review_report dict matching the SPEC §4.4 schema.
        """
        spec = research_spec if research_spec is not None else self.ctx.research_spec
        report = data_report if data_report is not None else self.ctx.data_report
        results = results_object if results_object is not None else self.ctx.results_object
        cycle = revision_cycle if revision_cycle is not None else self.ctx.revision_cycle

        # V7 M3.3: Parallel Clean-Context Critic (Methodologist + Substantive
        # concurrent threads + deterministic merger) when gated on.
        v7_cfg = (getattr(self, "config", None) or {}).get("v7") or {}
        pc_cfg = (
            v7_cfg.get("parallel_critic")
            if isinstance(v7_cfg.get("parallel_critic"), dict)
            else {}
        )
        if v7_cfg.get("enabled", False) and pc_cfg.get("enabled", False):
            from src.agents.parallel_critic import run_parallel_critic

            return run_parallel_critic(
                critic_agent=self,
                research_spec=spec,
                data_report=report,
                results_object=results,
                revision_cycle=cycle,
                findings_memory_summary=findings_memory_summary,
                pre_critic_failures=pre_critic_failures or [],
            )

        registry = self.load_registry()
        # Phase 1h H5: only the registry entries this spec uses reach the prompt.
        from src.registry_context import registry_for_prompt

        registry = registry_for_prompt(registry, spec)
        task_template = self.load_task_template()
        checklist = self._load_checklist()

        user_message = self._build_user_message(
            research_spec=spec,
            literature_context=self.ctx.literature_context,
            data_report=report,
            results_object=results,
            registry=registry,
            task_template=task_template,
            checklist=checklist,
            revision_cycle=cycle,
            findings_memory_summary=findings_memory_summary,
            pre_critic_failures=pre_critic_failures or [],
        )

        llm_response = self._review_response(user_message)

        # Phase 1g section 7.2 I37: parse the LAST COMPLETE JSON object, never
        # the whole text.  The LENS A/B/C scratchpad precedes the deliverable,
        # and a response cut off at the token ceiling has no closing fence, so
        # both an unterminated block and the raw text are unusable.
        json_text = self._extract_last_json_object(llm_response)
        try:
            review_report = parse_llm_json(json_text)
        except json.JSONDecodeError as first_err:
            # F-B2-CRITIC-MALFORMED-JSON (Phase B first live run): the LLM
            # occasionally emits an unterminated string / malformed JSON.
            # One targeted re-prompt before the SPEC §8 abort — same
            # philosophy as the DE/Analyst fix loops.  The re-prompt asks for
            # the compact schema and the Critic's own (larger) budget.
            self.ctx.log.append({
                "timestamp": datetime.utcnow().isoformat(),
                "agent": self.agent_name,
                "message": (
                    f"Critic response JSON malformed ({first_err}); "
                    "one re-prompt retry before abort."
                ),
            })
            retry_response = self._call_critic_llm(
                user_message
                + "\n\nIMPORTANT: Your previous response's JSON was malformed "
                f"({first_err}). Re-emit the COMPLETE review_report as a single "
                "valid ```json code block. Escape all quotes and newlines "
                "inside strings; do not truncate."
                + _COMPACT_SCHEMA_INSTRUCTION,
                max_tokens=self._review_retry_budget(self._critic_budget()),
                on_truncation="record",
            )
            json_text = self._extract_last_json_object(retry_response)
            review_report = parse_llm_json(json_text)  # 2nd failure aborts per SPEC §8
            llm_response = retry_response
        review_report = self._validate_review_report(review_report)

        # Persist reasoning scratchpad for debugging (everything before the last ```json)
        json_fence_pos = llm_response.rfind("```json")
        if json_fence_pos > 0:
            reasoning = llm_response[:json_fence_pos].strip()
            if reasoning:
                reasoning_path = os.path.join(self.ctx.output_dir, "critic_reasoning.txt")
                with open(reasoning_path, "w", encoding="utf-8") as f:
                    f.write(reasoning)

        # Persist to disk. The orchestrator writes the effective verdict
        # and the `unverified` flag onto this dict AFTER this returns, so
        # persist_review_report() is called again from there; this write
        # is the crash-safe copy.
        self.persist_review_report(review_report)
        return review_report

    def persist_review_report(self, review_report: dict) -> str:
        """Write ``review_report.json``. Safe to call more than once.

        The file used to be written here and never again, while the
        effective verdict and the `unverified` flag were stamped onto the
        in-memory dict by the orchestrator a few lines later. So the
        persisted artifact -- the one every downstream reader, every
        audit and every archived run actually has -- carried only the
        LLM's raw verdict and no flag at all. Six recent runs on disk
        show `unverified` in checkpoint.json and absent from
        review_report.json beside it, one of them with the two
        disagreeing. The orchestrator calls this again once the verdict
        is settled.
        """
        report_path = os.path.join(self.ctx.output_dir, "review_report.json")
        with open(report_path, "w", encoding="utf-8") as f:
            json.dump(review_report, f, indent=2)
        return report_path

    @staticmethod
    def _extract_last_json_block(text: str) -> str:
        """Extract the last ```json ... ``` block from an LLM response.

        The multi-persona reasoning protocol produces LENS A/B/C prose before the
        final JSON block. We want the *last* JSON block so the reasoning scratchpad
        doesn't confuse ``parse_llm_json``.
        """
        matches = list(re.finditer(r"```json\s*\n(.*?)```", text, re.DOTALL))
        if matches:
            return matches[-1].group(1).strip()
        # No fenced block — return the full response and let parse_llm_json handle it
        return text

    # ------------------------------------------------------------------
    # I37: own token budget, truncation retry, last complete JSON object
    # ------------------------------------------------------------------

    def _critic_budget(self) -> int:
        """The Critic's own output budget; never the old 8,192 ceiling."""
        base = int(getattr(self, "max_tokens", 0) or 0)
        return max(base, _CRITIC_MIN_MAX_TOKENS)

    def _review_retry_budget(self, budget: int) -> int:
        """A larger budget for the one truncation retry (capped)."""
        doubled = max(int(budget) * 2, int(budget) + 4096)
        return min(doubled, _CRITIC_MAX_MAX_TOKENS)

    def _call_critic_llm(
        self,
        user_message: str,
        *,
        max_tokens: int,
        on_truncation: str = "raise",
    ) -> str:
        """Invoke Critic LLM, caching run-constant head via ``cache_prefix`` in V7."""
        v7_enabled = bool((((getattr(self, "config", None) or {}).get("v7")) or {}).get("enabled", False))
        marker = "\n\n## data_report.json\n"
        if v7_enabled and getattr(self, "_provider", "") == "anthropic" and marker in user_message:
            head, tail = user_message.split(marker, 1)
            try:
                return self.call_llm(
                    "## data_report.json\n" + tail,
                    max_tokens=max_tokens,
                    on_truncation=on_truncation,
                    cache_prefix=head,
                )
            except TypeError as exc:
                if "cache_prefix" not in str(exc):
                    raise
        return self.call_llm(
            user_message, max_tokens=max_tokens, on_truncation=on_truncation
        )

    def _review_response(self, user_message: str) -> str:
        """One review call, with ONE truncation-aware retry.

        The provider's stop reason is read through the base agent's
        on_truncation="raise" policy, so a "length" finish is a fact rather
        than something inferred from the text.  The retry doubles the budget
        and asks for the compact schema.  If the retry is cut too, the last
        complete JSON object in its partial text is still usable (the caller
        parses it); the truncation record stays used, so the run blocks on
        truncated_output honestly.
        """
        budget = self._critic_budget()
        try:
            return self._call_critic_llm(
                user_message, max_tokens=budget, on_truncation="raise"
            )
        except TruncatedResponseError as first:
            self.ctx.log.append({
                "timestamp": datetime.utcnow().isoformat(),
                "agent": self.agent_name,
                "message": (
                    "Critic response truncated at the "
                    f"{getattr(first, 'max_tokens', budget)}-token ceiling "
                    f"(stop_reason={getattr(first, 'stop_reason', 'length')!r}); "
                    "one retry with a larger budget and the compact schema."
                ),
            })
            retry_budget = self._review_retry_budget(budget)
            try:
                retry_text = self._call_critic_llm(
                    user_message + _COMPACT_SCHEMA_INSTRUCTION,
                    max_tokens=retry_budget,
                    on_truncation="raise",
                )
            except TruncatedResponseError as second:
                # Keep the final truncation record as used: its content (the
                # last complete JSON object) is what the review will use.  The
                # earlier truncated response was superseded.
                self._mark_truncations_replaced(keep=1)
                self.ctx.log.append({
                    "timestamp": datetime.utcnow().isoformat(),
                    "agent": self.agent_name,
                    "message": (
                        "Critic retry truncated again at the "
                        f"{getattr(second, 'max_tokens', retry_budget)}-token "
                        "ceiling; parsing the last complete JSON object from "
                        "the partial response."
                    ),
                })
                return str(getattr(second, "partial_text", "") or "")
            self._mark_truncations_replaced(keep=0)
            return retry_text

    def _mark_truncations_replaced(self, *, keep: int = 0) -> None:
        """Mark the Critic's superseded truncation records as not used.

        Phase 1d section 1: a truncation blocks only when its content was
        used.  A response the larger-budget retry replaced was not used, so
        its record must not make truncated_output fire.
        """
        try:
            records = self._truncation_records()
        except Exception:  # noqa: BLE001 - the release fact still has ctx.errors
            return
        mine = [
            record
            for record in records
            if isinstance(record, dict)
            and record.get("agent") == self.agent_name
            and not record.get("replaced_by_retry")
            and str(record.get("disposition") or "") == "truncated_output_used"
            and record.get("policy") == "raise"
        ]
        superseded = mine[: max(0, len(mine) - int(keep))]
        for record in superseded:
            record["used"] = False
            record["disposition"] = "truncated_output_replaced"
            record["retried"] = True
            record["replaced_by_retry"] = True
            record["replaced_at"] = datetime.utcnow().isoformat()
        if superseded:
            self.ctx.log.append({
                "timestamp": datetime.utcnow().isoformat(),
                "agent": self.agent_name,
                "message": (
                    "TRUNCATION REPLACED BY RETRY (truncated_output_replaced): "
                    + str(len(superseded))
                    + " Critic response(s) were superseded by a larger-budget "
                    "retry; their content was not used."
                ),
            })

    @staticmethod
    def _is_complete_json_object(text: str) -> bool:
        try:
            payload = json.loads(text)
        except (TypeError, ValueError):
            return False
        return isinstance(payload, dict)

    @classmethod
    def _extract_last_json_object(cls, text: str) -> str:
        """The last COMPLETE JSON object in an LLM response.

        Never returns an unterminated block and never returns the whole text.
        A complete fenced JSON block is preferred (the multi-persona protocol
        puts the deliverable last); otherwise the last balanced object anywhere
        in the response, which is what a response cut off mid-fence still
        yields when its JSON object completed before the cut.
        """
        source = text or ""
        matches = list(re.finditer(r"```json\s*\n(.*?)```", source, re.DOTALL))
        if matches:
            candidate = matches[-1].group(1).strip()
            if cls._is_complete_json_object(candidate):
                return candidate
        decoder = json.JSONDecoder()
        best = ""
        index = 0
        while True:
            start = source.find("{", index)
            if start < 0:
                break
            try:
                payload, end = decoder.raw_decode(source[start:])
            except json.JSONDecodeError:
                index = start + 1
                continue
            if isinstance(payload, dict):
                best = source[start:start + end]
                index = start + end
            else:
                index = start + 1
        return best

    # ------------------------------------------------------------------
    # File loaders
    # ------------------------------------------------------------------

    def _load_checklist(self) -> dict:
        """Load the methodological checklist YAML used during review."""
        checklist_path = self.task_template.get_critic_checklist_path()
        with open(checklist_path, encoding="utf-8") as f:
            raw_text = f.read()
        source = "rubric:" + os.path.basename(checklist_path)
        dataset_name = getattr(getattr(self, "ctx", None), "dataset_name", None)
        raw_text = dataset_texts.substitute(source, raw_text, dataset_name)
        return yaml.safe_load(raw_text) or {}

    # ------------------------------------------------------------------
    # Message builders
    # ------------------------------------------------------------------

    #: Config settings that checklist rows are written as conditions on.
    #: Each earned its place by appearing in a rule the Critic is asked to
    #: apply: an_01 keys off mlp_enabled, the SMOTE rows off
    #: minority_threshold and ablation_enabled.
    CHECKLIST_CONFIG_KEYS: tuple[tuple[str, str], ...] = (
        ("pipeline", "mlp_enabled"),
        ("class_imbalance", "minority_threshold"),
        ("class_imbalance", "ablation_enabled"),
        ("pipeline", "random_state"),
        ("pipeline", "task_type"),
    )

    def _checklist_relevant_config(self) -> dict:
        """Report the settings the checklist's conditional rows depend on.

        The checklist says "at least 5 individual model families ... (When
        `mlp_enabled: false`, 4 individual + Stacking = 5 total is
        acceptable.)". The shipped default IS false, so four models is the
        correct outcome -- but the only occurrence of `mlp_enabled` in the
        rendered prompt was inside that rule's own text. The Critic was
        handed a condition and never told whether it held, so it could not
        apply the carve-out and flagged an_01 major on a run that had done
        nothing wrong. Every prediction run on the default config earned
        the same unavoidable finding.

        This is the same shape as guidance that reaches one agent and no
        other: the rule existed, the fact needed to evaluate it did not
        arrive.
        """
        config = getattr(self, "config", None) or {}
        relevant: dict = {}
        for section, key in self.CHECKLIST_CONFIG_KEYS:
            block = config.get(section)
            if isinstance(block, dict) and key in block:
                relevant[f"{section}.{key}"] = block[key]
        return relevant

    @staticmethod
    def _compact_literature_for_v7(literature_context: dict | None) -> dict:
        """Compact ``literature_context`` for Critic under V7.

        Keeps citation metadata, novelty evidence, retrieval summary, and
        filter_report counts while omitting verbose raw abstracts (>240 chars),
        venue-audit dumps, and dropped off-domain titles/abstracts.
        """
        if not isinstance(literature_context, dict):
            return {}
        compact: dict = {}
        for keep_key in ("search_query", "novelty_evidence", "retrieval"):
            if keep_key in literature_context:
                compact[keep_key] = literature_context[keep_key]
        papers = literature_context.get("papers")
        if isinstance(papers, list):
            slim_papers: list[dict] = []
            for p in papers:
                if not isinstance(p, dict):
                    continue
                entry: dict = {}
                for k in ("citation_key", "title", "year", "venue", "relevance_tag"):
                    if p.get(k) is not None:
                        entry[k] = p[k]
                authors = p.get("authors")
                if isinstance(authors, list):
                    entry["authors"] = authors[:4]
                elif authors:
                    entry["authors"] = authors
                abstract = str(p.get("abstract") or "").strip()
                if abstract:
                    entry["abstract"] = (
                        abstract[:240] + "..." if len(abstract) > 240 else abstract
                    )
                slim_papers.append(entry)
            compact["papers"] = slim_papers
        fr = literature_context.get("filter_report")
        if isinstance(fr, dict):
            fr_summary = {
                k: fr[k]
                for k in (
                    "n_in",
                    "n_relevant",
                    "n_tangential",
                    "n_tangential_kept",
                    "n_off_domain",
                    "n_kept",
                    "n_dropped",
                    "n_seeded",
                    "thin_pool",
                    "pool_empty",
                )
                if k in fr
            }
            ref_comp = fr.get("reference_composition")
            if isinstance(ref_comp, dict) and "band_met" in ref_comp:
                fr_summary["band_met"] = ref_comp["band_met"]
            compact["filter_report_summary"] = fr_summary
        return compact

    @staticmethod
    def _compact_results_for_v7(results_view: dict) -> dict:
        """Trim oversized error dumps, raw curve arrays, and per-unit vectors from Critic's results view under V7."""
        if not isinstance(results_view, dict):
            return {}

        _DROP_FIG_KEYS = frozenset({"values", "encodings_v2", "points", "series", "rows"})

        def _trim(val: Any, *, in_errors: bool = False, in_figs: bool = False) -> Any:
            if isinstance(val, str):
                cap = 400 if in_errors else 1200
                if len(val) > cap:
                    return val[:cap] + f"... [truncated {len(val) - cap} chars]"
                return val
            if isinstance(val, list):
                if len(val) > 20 and all(
                    isinstance(x, (int, float)) and not isinstance(x, bool) for x in val[:20]
                ):
                    return f"[{len(val)} numeric values omitted]"
                if len(val) > 30 and all(
                    isinstance(x, (int, float, bool, str, type(None))) for x in val[:30]
                ):
                    return {
                        "_summarized_list_len": len(val),
                        "head": val[:5],
                        "tail": val[-2:],
                    }
                if len(val) > 50:
                    return [
                        _trim(x, in_errors=in_errors, in_figs=in_figs)
                        for x in val[:15]
                    ] + [f"... [{len(val) - 15} more items omitted]"]
                return [_trim(x, in_errors=in_errors, in_figs=in_figs) for x in val]
            if isinstance(val, dict):
                items = [
                    (k, v)
                    for k, v in val.items()
                    if not (in_figs and k in _DROP_FIG_KEYS)
                ]
                if len(items) > 60:
                    head_dict = {
                        k: _trim(v, in_errors=in_errors, in_figs=in_figs)
                        for k, v in items[:20]
                    }
                    head_dict["_omitted_keys"] = len(items) - 20
                    return head_dict
                return {
                    k: _trim(v, in_errors=in_errors, in_figs=in_figs)
                    for k, v in items
                }
            return val

        out: dict[str, Any] = {}
        for k, v in results_view.items():
            if k in ("errors", "warnings"):
                out[k] = _trim(v, in_errors=True)
            elif k == "figures_metadata":
                out[k] = _trim(v, in_figs=True)
            else:
                out[k] = _trim(v)
        return out

    def _build_user_message(
        self,
        research_spec: dict | None,
        literature_context: dict | None,
        data_report: dict | None,
        results_object: dict | None,
        registry: dict,
        task_template: dict,
        checklist: dict,
        revision_cycle: int,
        findings_memory_summary: str = "",
        pre_critic_failures: list | None = None,
    ) -> str:
        """Assemble the Critic's user message.

        See ``_checklist_relevant_config`` for why the run's configuration
        is included: several checklist rows are conditional on settings the
        Critic could not otherwise observe.
        """
        max_cycles = self.ctx.max_revision_cycles
        at_max = revision_cycle >= max_cycles

        # Phase 1j WP-T T1: the run-shared blocks first, then the per-call
        # artifacts, then the per-call tail. The T0 replay
        # (runs/phase1j_cache_layout.md) found the three YAML blocks identical
        # in 98 of 98 consecutive Critic-call pairs, while results.json changed
        # in 96: the registry stays first so a shared prefix survives when the
        # revision cycle changes the artifacts.
        #
        # The Task Template and the Methodological Checklist stay AFTER the
        # artifacts, where the Critic has read them in every run since 1g: T1
        # first moved them to the front, and the owner's review of 2026-11-06
        # put them back: moving them costs 5.5 points of same-run cache
        # (7.9 points same-round) in the after-T1 table, about $0.002 a run at
        # the smoke rounds' price, and it is a prompt-order change the Critic's
        # judgment does not need. The registry and the other run-stable blocks
        # stay first (owner's call, 2026-11-06).
        parts = [
            "## Dataset Registry (YAML)\n"
            + prompt_layout.yaml_block(
                yaml.dump(registry, default_flow_style=False, allow_unicode=True)
            ),
            "## Run Configuration (settings this run's checklist depends on)\n"
            + prompt_layout.json_block(self._checklist_relevant_config()),
        ]
        if findings_memory_summary:
            # Near-constant across a run's calls (96 of 98 pairs in the T0
            # replay): keep it in the shared head, where it is served from
            # the cache, instead of in the per-call tail.
            parts += [
                "## Findings Memory Summary\n" + findings_memory_summary,
            ]
        v7_enabled = bool((((getattr(self, "config", None) or {}).get("v7")) or {}).get("enabled", False))
        lit_for_prompt = (
            self._compact_literature_for_v7(literature_context)
            if v7_enabled
            else (literature_context or {})
        )
        results_view = agent_results_view(results_object or {})
        if v7_enabled:
            results_view = self._compact_results_for_v7(results_view)
        parts += [
            "## research_spec.json\n" + prompt_layout.json_block(research_spec or {}),
            "## literature_context.json\n"
            + prompt_layout.json_block(lit_for_prompt),
            "## data_report.json\n"
            + prompt_layout.data_report_block(agent_data_report_view(data_report or {}, results_object)),
            "## results.json\n"
            # Phase 1j WP1: the compact view (per-unit arrays summarized out).
            + prompt_layout.json_block(results_view),
            # Owner's review of T1: read the template and the checklist after
            # the artifacts, as in 1g-1i, not before them.
            "## Task Template\n"
            + prompt_layout.yaml_block(
                yaml.dump(task_template, default_flow_style=False, allow_unicode=True)
            ),
            "## Methodological Checklist\n"
            + prompt_layout.yaml_block(
                yaml.dump(checklist, default_flow_style=False, allow_unicode=True)
            ),
        ]

        if at_max:
            # Report the true verdict. This block used to say "If your
            # verdict would be REVISE, set it to PASS instead", and the
            # orchestrator does not need that: _run_critiquing already
            # routes REVISE-at-max-cycles to WRITING with unverified=True.
            # What the instruction did do was corrupt the only
            # LLM-vs-deterministic cross-check in the pipeline --
            # verdict_evaluator compares the LLM's verdict string against
            # its own recomputation and logs a disagreement, so telling
            # the model to relabel REVISE as PASS made `llm_disagreement`
            # read False in precisely the runs where the model disagreed.
            # One run shipped at PASS with quality_score 9/10 holding
            # eight critical defects.
            parts.append(
                "- NOTE: Max revision cycles have been reached, so no further "
                "revision is possible. Report your TRUE verdict anyway. A "
                "REVISE here does not abort the run: the orchestrator writes "
                "the paper with a mandatory UNVERIFIED warning block and "
                "attaches your full report. Do NOT soften the verdict to PASS "
                "-- the warning block is the only thing that tells a reader "
                "the issues were left unresolved."
            )

        if pre_critic_failures:
            failure_lines = [
                f"- [{f.severity}] {f.check_id} (target: {f.target_agent}): {f.message}"
                for f in pre_critic_failures
            ]
            parts += [
                "## Pre-Critic Automated Checks (already confirmed — do not re-derive)\n"
                "The following issues were detected deterministically before this review:\n"
                + "\n".join(failure_lines)
                + "\nTreat these as confirmed findings when scoring the relevant sections.",
            ]

        # T1: the revision counter changes on every call, so it closes the
        # prompt: attempt counters stay out of the shared head (plan section
        # 8.2), and an earlier differing byte would cut the cached prefix.
        parts += [
            "## Revision Context\n"
            f"- current_revision_cycle: {revision_cycle}\n"
            f"- max_revision_cycles: {max_cycles}",
        ]
        return prompt_layout.compose_blocks(parts)

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------

    def _validate_review_report(self, report: dict) -> dict:
        """
        Ensure the review_report conforms to the expected schema.

        - All required keys present (defaulted to None if missing).
        - overall_verdict is one of PASS / REVISE / ABORT.
        - revision_instructions only targets known agents.
        """
        # The cascade order is what _execute_revisions may RE-RUN. The
        # Writer is not in it and must not be: CRITIQUING precedes
        # WRITING, so at this point the Writer has not run yet and there
        # is nothing to re-run.
        #
        # But that list was also used to decide which instructions were
        # allowed to EXIST, and those are different questions. Across 19
        # archived reports the Critic addressed 41 findings to the Writer
        # -- a third of everything it found -- and every one was deleted
        # here, six runs carrying the receipt in _validation_errors. A
        # project skill (prediction-critic-checklist row sv_05) tells the
        # Critic to write into that key. It was writing into a hole.
        #
        # Writer-addressed instructions are now kept and carried forward
        # to the Writer's first invocation, where they are obligations on
        # the manuscript it is about to produce.
        cascade_agents = set(self.task_template.get_agent_order())
        valid_agents = cascade_agents | {"Writer"}

        # Default missing required keys
        for key in _REQUIRED_REVIEW_KEYS:
            if key not in report:
                report[key] = None

        # Validate verdict
        verdict = report.get("overall_verdict", "")
        if verdict not in _VALID_VERDICTS:
            report.setdefault("_validation_errors", []).append(
                f"Invalid verdict '{verdict}' replaced with ABORT"
            )
            report["overall_verdict"] = "ABORT"

        # Validate and normalise revision_instructions
        raw_ri = report.get("revision_instructions")
        if not isinstance(raw_ri, dict):
            report["revision_instructions"] = {a: None for a in valid_agents}
        else:
            valid_ri: dict[str, Any] = {}
            for agent, instr in raw_ri.items():
                if agent in valid_agents:
                    valid_ri[agent] = instr
                else:
                    report.setdefault("_validation_errors", []).append(
                        f"revision_instructions targeted unknown agent '{agent}'; ignored"
                    )
            # Ensure every valid agent has an entry (even if None)
            for agent in valid_agents:
                valid_ri.setdefault(agent, None)
            report["revision_instructions"] = valid_ri

        return report
