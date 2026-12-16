"""V7 M1.2 offline tests: Section Micro-Falsifier verbatim-quote validation,
bounded 2-turn surgical repair, locked \\val{} / \\cite{} token preservation,
Run-Local Lessons, Cross-Section Sync, and Writer section-split routing.
"""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from src.agents.micro_falsifier import (
    MicroFalsifier,
    REPORT_FILENAME,
    build_artifact_ground_truth,
    locate_quote_span,
    parse_and_validate_findings,
    repair_span_with_locks,
)
from src.agents.writer import Writer


SAMPLE_SECTION = (
    r"\section{Methods}" "\n"
    r"The analytic sample included \val{data_report.analytic_n} students drawn from HSLS:09 \cite{ingels2011}."
    " Among treated students, the overall college attendance rate was "
    r"\val{data_report.outcome_rate}\% according to Table~\ref{tab:cau_tab1_balance}." "\n\n"
    r"Covariate balance was assessed using standardized mean differences across all baseline variables."
)

from src.numbers import NumberEntry

SAMPLE_ENTRIES = [
    NumberEntry(key="data_report.original_n", macro="val", value=23503, rendered="23,503", source="data_report.original_n", label="original N", kind="int"),
    NumberEntry(key="data_report.analytic_n", macro="val", value=14120, rendered="14,120", source="data_report.analytic_n", label="analytic N", kind="int"),
    NumberEntry(key="data_report.outcome_rate", macro="val", value=71.4, rendered="71.4", source="data_report.outcome_rate", label="overall outcome rate", kind="pct"),
    NumberEntry(key="results.estimates.M2.point_estimate", macro="val", value=0.068, rendered="0.068", source="results.estimates.M2.point_estimate", label="M2 ATT estimate", kind="float"),
    NumberEntry(key="results.estimates.M2.ci_lower", macro="val", value=0.041, rendered="0.041", source="results.estimates.M2.ci_lower", label="M2 CI lower", kind="float"),
    NumberEntry(key="results.estimates.M2.ci_upper", macro="val", value=0.095, rendered="0.095", source="results.estimates.M2.ci_upper", label="M2 CI upper", kind="float"),
    NumberEntry(key="results.meta.confidence_level", macro="val", value=95, rendered="95", source="results.meta.confidence_level", label="confidence level", kind="int"),
]

SAMPLE_MACRO_MAP = {e.key: e.rendered for e in SAMPLE_ENTRIES}


def _stub_ctx(tmp_path: Path) -> SimpleNamespace:
    return SimpleNamespace(
        dataset_name="hsls09_public",
        task_type="causal_soo",
        output_dir=str(tmp_path),
        revision_cycle=0,
        current_state="WRITING",
        log=[],
        errors=[],
        truncation_records=[],
        deleted_sentences=[],
        unknown_key_rewrites=0,
        research_spec={
            "task_type": "causal_soo",
            "dataset": "hsls09_public",
            "research_question": "Does math self-efficacy predict college attendance?",
            "primary_method": "M2",
            "manipulable_treatment": False,
        },
        data_report={
            "original_n": 23503,
            "analytic_n": 14120,
            "outcome_rate": 0.714,
        },
        results_object={
            "estimates": {
                "M2": {"point_estimate": 0.068, "ci_lower": 0.041, "ci_upper": 0.095}
            }
        },
    )


def _fake_micro_falsifier(tmp_path: Path, responses: list[str]) -> MicroFalsifier:
    mf = MicroFalsifier.__new__(MicroFalsifier)
    mf.ctx = _stub_ctx(tmp_path)
    mf.config = {}
    mf.agent_name = "micro_falsifier"
    mf._provider = "anthropic"
    mf.model = "claude-sonnet-5-5"
    mf.max_tokens = 4096
    mf.calls = []
    it = iter(responses)

    def _fake_call(user_message: str, **kwargs):
        mf.calls.append({"user_message": user_message, **kwargs})
        return next(it)

    mf.call_llm = _fake_call  # type: ignore[method-assign]
    return mf


# ---------------------------------------------------------------------------
# 1. Deterministic Verbatim-Quote Validator
# ---------------------------------------------------------------------------


class TestVerbatimQuoteValidation:
    def test_keeps_exact_quote_with_val_macro_and_drops_fabricated_quote(self) -> None:
        raw = json.dumps(
            {
                "findings": [
                    {
                        "severity": "error",
                        "category": "n_conflation",
                        "verbatim_quote": r"Among treated students, the overall college attendance rate was \val{data_report.outcome_rate}\%",
                        "artifact_path": "data_report.outcome_rate",
                        "contradiction": "71.4% is the overall analytic sample rate, not the treated-arm rate.",
                        "suggested_fix": "State that 71.4% is the overall analytic sample college attendance rate.",
                    },
                    {
                        "severity": "error",
                        "category": "n_conflation",
                        "verbatim_quote": "This paraphrased sentence never appears anywhere in the manuscript text",
                        "artifact_path": "data_report.analytic_n",
                        "contradiction": "Invented mismatch.",
                        "suggested_fix": "None.",
                    },
                    {
                        "severity": "warning",
                        "category": "other",
                        "verbatim_quote": "Covariate balance was assessed using standardized mean differences across all baseline variables.",
                        "artifact_path": "results.balance",
                        "contradiction": "The prose quality could be improved for smoother flow.",
                        "suggested_fix": "Rewrite for style.",
                    },
                    {
                        "severity": "error",
                        "category": "numeric_or_macro_mismatch",
                        "verbatim_quote": "Covariate balance was assessed using standardized mean differences",
                        "artifact_path": "results.balance",
                        "contradiction": "The two values agree and there is no discrepancy.",
                        "suggested_fix": "",
                    },
                ]
            }
        )
        kept, dropped, parse_err = parse_and_validate_findings(raw, SAMPLE_SECTION)
        assert parse_err is None
        assert len(kept) == 1
        assert kept[0]["category"] == "n_conflation"
        assert len(dropped) == 3
        reasons = [d["reason"] for d in dropped]
        assert any("literal substring" in r for r in reasons)
        assert any("prose quality" in r for r in reasons)
        assert any("self-negating" in r for r in reasons)

    def test_locate_quote_span_preserves_val_dots_inside_sentence(self) -> None:
        loc = locate_quote_span(
            SAMPLE_SECTION,
            r"Among treated students, the overall college attendance rate was \val{data_report.outcome_rate}\%",
        )
        assert loc is not None
        s, e, span, mode = loc
        assert mode == "sentence"
        assert r"\val{data_report.outcome_rate}" in span
        assert r"Table~\ref{tab:cau_tab1_balance}." in span
        assert SAMPLE_SECTION[s:e] == span


# ---------------------------------------------------------------------------
# 2. Locked Token Preservation & Bounded 2-Turn Surgical Repair
# ---------------------------------------------------------------------------


class TestLockedRepairAndBounds:
    def test_repair_preserves_locked_val_and_cite_tokens(self, tmp_path: Path) -> None:
        span = (
            r"Among treated students, the overall college attendance rate was "
            r"\val{data_report.outcome_rate}\% as noted by \cite{ingels2011}."
        )
        finding = {
            "severity": "error",
            "category": "n_conflation",
            "verbatim_quote": span,
            "artifact_path": "data_report.outcome_rate",
            "contradiction": "Overall rate attributed to treated students.",
            "suggested_fix": "Attribute the rate to the overall analytic sample.",
        }

        def _good_repair(prompt: str) -> str:
            # The prompt locks \val{...} as ⟦0⟧ and \cite{...} as ⟦1⟧.
            return "Across the overall analytic sample, the college attendance rate was ⟦0⟧\\% as noted by ⟦1⟧."

        out = repair_span_with_locks(
            span,
            [finding],
            repair_call=_good_repair,
            allowed_keys=[e.key for e in SAMPLE_ENTRIES],
            macro_map=SAMPLE_MACRO_MAP,
            rewrites_log_path=str(tmp_path / "rewrites.json"),
            where="Methods (turn 1)",
        )
        assert out["accepted"] is True
        assert r"\val{data_report.outcome_rate}" in out["restored"]
        assert r"\cite{ingels2011}" in out["restored"]
        assert "overall analytic sample" in out["restored"]
        assert (tmp_path / "rewrites.json").is_file()

    def test_repair_rejects_dropped_val_or_bare_digits_or_causal_verb(self) -> None:
        span = r"Among treated students, the rate was \val{data_report.outcome_rate}\% \cite{ingels2011}."
        finding = {
            "severity": "error",
            "category": "n_conflation",
            "verbatim_quote": span,
            "artifact_path": "data_report.outcome_rate",
            "contradiction": "Attributed to treated arm.",
            "suggested_fix": "Attribute to full sample.",
        }

        # Case A: dropped locked \val{} placeholder
        res_dropped = repair_span_with_locks(
            span,
            [finding],
            repair_call=lambda _p: "Across the sample, the rate was high ⟦1⟧.",
            allowed_keys=[e.key for e in SAMPLE_ENTRIES],
            macro_map=SAMPLE_MACRO_MAP,
        )
        assert res_dropped["accepted"] is False
        assert any("locked token" in r for r in res_dropped["reasons"])

        # Case B: typed bare digits outside placeholder
        res_digits = repair_span_with_locks(
            span,
            [finding],
            repair_call=lambda _p: "Across all 14120 students, the rate was ⟦0⟧\\% ⟦1⟧.",
            allowed_keys=[e.key for e in SAMPLE_ENTRIES],
            macro_map=SAMPLE_MACRO_MAP,
        )
        assert res_digits["accepted"] is False
        assert any("digits outside" in r for r in res_digits["reasons"])

        # Case C: introduced new causal verb
        res_causal = repair_span_with_locks(
            span,
            [finding],
            repair_call=lambda _p: "Math efficacy causes higher attendance at ⟦0⟧\\% ⟦1⟧.",
            allowed_keys=[e.key for e in SAMPLE_ENTRIES],
            macro_map=SAMPLE_MACRO_MAP,
        )
        assert res_causal["accepted"] is False
        assert any("causal verb" in r for r in res_causal["reasons"])

    def test_max_2_repair_turns_cap_enforced_and_only_edited_spans_rechecked(
        self, tmp_path: Path
    ) -> None:
        err_quote = r"Among treated students, the overall college attendance rate was \val{data_report.outcome_rate}\%"
        initial_json = json.dumps(
            {
                "findings": [
                    {
                        "severity": "error",
                        "category": "n_conflation",
                        "verbatim_quote": err_quote,
                        "artifact_path": "data_report.outcome_rate",
                        "contradiction": "Attributed overall rate to treated arm.",
                        "suggested_fix": "Attribute to full sample.",
                    }
                ]
            }
        )
        # Re-check 1 still flags an error in the edited span; re-check 2 still flags -> stops at cap 2!
        recheck1_json = json.dumps(
            {
                "findings": [
                    {
                        "severity": "error",
                        "category": "n_conflation",
                        "verbatim_quote": r"In the first revision, attendance was \val{data_report.outcome_rate}\%",
                        "artifact_path": "data_report.outcome_rate",
                        "contradiction": "Still ambiguous about sample stage.",
                        "suggested_fix": "Name the analytic sample.",
                    }
                ]
            }
        )
        recheck2_json = json.dumps(
            {
                "findings": [
                    {
                        "severity": "error",
                        "category": "n_conflation",
                        "verbatim_quote": r"In the second revision, attendance was \val{data_report.outcome_rate}\%",
                        "artifact_path": "data_report.outcome_rate",
                        "contradiction": "Still missing qualifier.",
                        "suggested_fix": "Add qualifier.",
                    }
                ]
            }
        )
        mf = _fake_micro_falsifier(tmp_path, [initial_json, recheck1_json, recheck2_json])
        repair_outputs = iter(
            [
                "In the first revision, attendance was ⟦0⟧\\% according to ⟦1⟧.",
                "In the second revision, attendance was ⟦0⟧\\% according to ⟦1⟧.",
                "SHOULD NEVER BE CALLED ON TURN 3",
            ]
        )
        repair_calls = 0

        def _repair(_p: str) -> str:
            nonlocal repair_calls
            repair_calls += 1
            return next(repair_outputs)

        updated, rep, lessons = mf.audit_and_repair_section(
            section_name="Methods",
            section_tex=SAMPLE_SECTION,
            artifact_context="ARTIFACTS",
            entries=SAMPLE_ENTRIES,
            macro_map=SAMPLE_MACRO_MAP,
            repair_call=_repair,
            max_repair_turns=5,  # intentionally >2; module enforces hard cap of 2!
        )
        assert repair_calls == 2
        assert len(rep["repair_turns"]) == 2
        assert len(mf.calls) == 3  # 1 initial audit + 2 targeted span rechecks
        # Verify recheck prompt ONLY sends the edited span, NOT the untouched paragraph.
        assert "Covariate balance was assessed" not in mf.calls[1]["user_message"]
        assert mf.calls[0]["cache_prefix"] == "ARTIFACTS"
        assert len(lessons) == 1
        assert "n_conflation" in lessons[0]
        assert "In the second revision" in updated


# ---------------------------------------------------------------------------
# 3. Cross-Section Sync Pass & End-to-End Writer Section-Split Integration
# ---------------------------------------------------------------------------


class TestCrossSectionSyncAndWriterIntegration:
    def test_cross_section_sync_catches_and_repairs_abstract_drift(
        self, tmp_path: Path
    ) -> None:
        abstract_tex = (
            r"Using HSLS:09 (\val{data_report.original_n} students), we estimate the association "
            r"between ninth-grade math self-efficacy and college attendance "
            r"(ATT = \val{results.estimates.M2.point_estimate}, \val{results.meta.confidence_level}\% CI "
            r"[\val{results.estimates.M2.ci_lower}, \val{results.estimates.M2.ci_upper}])."
        )
        results_tex = (
            r"\section{Results}" "\n"
            r"In the analytic sample of \val{data_report.analytic_n} students, the matched ATT was "
            r"\val{results.estimates.M2.point_estimate} (\val{results.meta.confidence_level}\% CI "
            r"[\val{results.estimates.M2.ci_lower}, \val{results.estimates.M2.ci_upper}])."
        )
        discussion_tex = (
            r"\section{Discussion}" "\n"
            r"These observational associations suggest higher self-efficacy aligns with higher attendance."
        )

        sync_json = json.dumps(
            {
                "findings": [
                    {
                        "severity": "error",
                        "category": "cross_section_contradiction",
                        "target_section": "Abstract",
                        "verbatim_quote": r"Using HSLS:09 (\val{data_report.original_n} students), we estimate",
                        "artifact_path": "data_report.analytic_n",
                        "contradiction": "Abstract cites original_n (23,503) instead of analytic_n (14,120) reported in Results.",
                        "suggested_fix": r"Replace \val{data_report.original_n} with \val{data_report.analytic_n}.",
                    }
                ]
            }
        )
        mf = _fake_micro_falsifier(tmp_path, [sync_json])

        def _swap_repair(prompt: str) -> str:
            # Keep ⟦0⟧ (HSLS:09) and replace ⟦1⟧ (\val{data_report.original_n})
            # with the verified \val{data_report.analytic_n}
            assert "data_report.analytic_n" in prompt
            return (
                r"Using ⟦0⟧ (\val{data_report.analytic_n} students), we estimate the association "
                "between ninth-grade math self-efficacy and college attendance "
                "(ATT = ⟦2⟧, ⟦3⟧\\% CI [⟦4⟧, ⟦5⟧])."
            )

        new_abs, new_secs, sync_rep = mf.audit_cross_section_sync(
            abstract_text=abstract_tex,
            sections_by_name={"Results": results_tex, "Discussion": discussion_tex},
            artifact_context="ARTIFACTS",
            entries=SAMPLE_ENTRIES,
            macro_map=SAMPLE_MACRO_MAP,
            repair_call=_swap_repair,
        )
        assert sync_rep["ran"] is True
        assert sync_rep["n_repaired"] == 1
        assert sync_rep["clean"] is True
        assert r"\val{data_report.analytic_n}" in new_abs
        assert r"\val{data_report.original_n}" not in new_abs
        assert new_secs["Results"] == results_tex

    def test_writer_sectionwise_routes_roles_caches_prefix_and_runs_micro_falsifier(
        self, tmp_path: Path
    ) -> None:
        w = Writer.__new__(Writer)
        w.ctx = _stub_ctx(tmp_path)
        w.agent_name = "writer"
        w.model = "claude-haiku-5-5"
        w._provider = "anthropic"
        w._effort = "low"
        w._provider_cfg = SimpleNamespace(base_url=None, effort="low", omit_temperature=True)
        w.max_tokens = 16384
        w.system_prompt = "Writer system prompt"
        w.temperature = 0.3
        w.skills = None
        w._executor = MagicMock()
        w.task_template = MagicMock()
        w.dataset_adapter = MagicMock()
        w.config = {
            "llm_provider": "anthropic",
            "v7": {
                "enabled": True,
                "section_split_writer": True,
                "micro_falsifier": {
                    "enabled": True,
                    "max_repair_turns": 2,
                    "cross_section_sync": True,
                },
            },
            "per_stage_providers": {
                "writer": {"provider": "anthropic", "model": "claude-haiku-5-5"},
                "writer_technical": {"provider": "anthropic", "model": "claude-haiku-5-5"},
                "writer_prose": {"provider": "anthropic", "model": "claude-sonnet-5-5"},
                "micro_falsifier": {"provider": "anthropic", "model": "claude-sonnet-5-5"},
            },
        }

        routed_calls: list[dict] = []

        def _make_stub_caller(role: str, model: str) -> SimpleNamespace:
            def _call_llm(user_message: str, **kwargs) -> str:
                routed_calls.append({"role": role, "model": model, "msg": user_message, **kwargs})
                if "front matter only" in user_message:
                    return (
                        r"\title{Self-Efficacy and College Attendance}" "\n"
                        r"\shorttitle{Self-Efficacy and College}" "\n"
                        r"\begin{abstract}" "\n"
                        r"Using HSLS:09 (\val{data_report.analytic_n} students), we find an ATT of "
                        r"\val{results.estimates.M2.point_estimate} (\val{results.meta.confidence_level}\% CI "
                        r"[\val{results.estimates.M2.ci_lower}, \val{results.estimates.M2.ci_upper}])." "\n"
                        r"\end{abstract}" "\n"
                        r"\keywords{self-efficacy, college attendance, HSLS:09, matching}"
                    )
                if "bibliography only" in user_message:
                    return "```bibtex\n@article{ingels2011, title={HSLS:09}, year={2011}}\n```"
                if "CONTRADICTION(S) TO FIX" in user_message:
                    return (
                        "Across the overall analytic sample, the college attendance rate was "
                        "⟦0⟧\\% according to ⟦1⟧."
                    )
                if r"\section{Methods}" in user_message:
                    return (
                        SAMPLE_SECTION
                        + "\nSUMMARY: Described sample and matching methods."
                    )
                for sec in ("Introduction", "Related Work", "Results", "Discussion", "Limitations and Future Directions"):
                    if f"\\section{{{sec}}}" in user_message:
                        return f"\\section{{{sec}}}\nClean prose for {sec} using \\val{{data_report.analytic_n}}.\nSUMMARY: Covered {sec}."
                return "Clean fallback text."

            caller = SimpleNamespace(
                _provider="anthropic",
                model=model,
                max_tokens=16384,
                call_llm=_call_llm,
                _call_llm_recovering=lambda *a, **kw: _call_llm(*a, **kw),
            )
            return caller

        tech_caller = _make_stub_caller("writer_technical", "claude-haiku-5-5")
        prose_caller = _make_stub_caller("writer_prose", "claude-sonnet-5-5")
        w._role_callers = {
            "writer_technical": tech_caller,
            "writer_prose": prose_caller,
        }

        # Script MicroFalsifier responses:
        # Abstract -> clean, Intro -> clean, Related Work -> clean,
        # Methods -> 1 error (repaired on turn 1 -> recheck clean!),
        # Results -> clean, Discussion -> clean, Limitations -> clean,
        # Cross-Section Sync -> clean.
        methods_err = json.dumps(
            {
                "findings": [
                    {
                        "severity": "error",
                        "category": "n_conflation",
                        "verbatim_quote": r"Among treated students, the overall college attendance rate was \val{data_report.outcome_rate}\%",
                        "artifact_path": "data_report.outcome_rate",
                        "contradiction": "Overall rate attributed to treated arm.",
                        "suggested_fix": "Attribute the rate to the overall analytic sample.",
                    }
                ]
            }
        )
        clean_json = '{"findings": []}'
        mf = _fake_micro_falsifier(
            tmp_path,
            [
                clean_json,   # Abstract
                clean_json,   # Introduction
                clean_json,   # Related Work
                methods_err,  # Methods initial audit
                clean_json,   # Methods edited-span recheck (resolved!)
                clean_json,   # Results
                clean_json,   # Discussion
                clean_json,   # Limitations
                clean_json,   # Cross-Section Sync
            ],
        )
        w._micro_falsifier_override = mf

        synthetic, bibtex = w._run_journal_sectionwise(
            base_context="SHARED RUN BASE CONTEXT",
            fallback_bibtex="@article{fallback, year={2020}}",
            entries=SAMPLE_ENTRIES,
        )

        # Verify section-split routing:
        by_task = {}
        for c in routed_calls:
            msg = c["msg"]
            if "front matter only" in msg:
                by_task["Front"] = c
            elif "bibliography only" in msg:
                by_task["Bibliography"] = c
            elif "CONTRADICTION(S) TO FIX" in msg:
                by_task["MethodsRepair"] = c
            else:
                for sec in ("Introduction", "Related Work", "Methods", "Results", "Discussion", "Limitations and Future Directions"):
                    if f"\\section{{{sec}}}" in msg:
                        by_task[sec] = c

        assert by_task["Front"]["role"] == "writer_prose"
        assert by_task["Introduction"]["role"] == "writer_prose"
        assert by_task["Related Work"]["role"] == "writer_prose"
        assert by_task["Discussion"]["role"] == "writer_prose"
        assert by_task["Limitations and Future Directions"]["role"] == "writer_prose"
        assert by_task["Methods"]["role"] == "writer_technical"
        assert by_task["Results"]["role"] == "writer_technical"
        assert by_task["Bibliography"]["role"] == "writer_technical"

        # Verify Anthropic cache_prefix was passed on every section call.
        for key in ("Front", "Introduction", "Methods", "Results", "Discussion", "Bibliography"):
            assert by_task[key].get("cache_prefix") == "SHARED RUN BASE CONTEXT"

        # Verify Run-Local Lesson from Methods error was injected into Results & Discussion!
        assert "RUN-LOCAL LESSONS" in by_task["Results"]["msg"]
        assert "n_conflation" in by_task["Results"]["msg"]
        assert "RUN-LOCAL LESSONS" in by_task["Discussion"]["msg"]

        # Verify repaired text landed in the final synthetic manuscript and \val{} survived.
        assert "Across the overall analytic sample, the college attendance rate was" in synthetic
        assert r"\val{data_report.outcome_rate}" in synthetic
        assert "Among treated students, the overall college attendance rate" not in synthetic
        assert "ingels2011" in bibtex

        # Verify micro_falsifier_report.json persisted cleanly.
        report_path = tmp_path / REPORT_FILENAME
        assert report_path.is_file()
        report = json.loads(report_path.read_text(encoding="utf-8"))
        assert report["summary"]["sections_audited"] == 7
        assert report["summary"]["total_validated_errors"] == 1
        assert report["summary"]["total_repaired"] == 1
        assert report["summary"]["total_unresolved_errors"] == 0
        assert report["summary"]["falsifier_clean"] is True
        assert report["cross_section_sync"]["ran"] is True

    def test_repair_corrective_retry_recovers_from_bare_digits_and_offers_matched_val_keys(self) -> None:
        span = r"The analytic sample had \val{data_report.original_n} students."
        finding = {
            "severity": "error",
            "category": "n_conflation",
            "verbatim_quote": span,
            "artifact_path": "data_report.analytic_n",
            "contradiction": "Analytic sample is 14,120, not 23,503.",
            "suggested_fix": "Report the analytic sample of 14,120 students.",
        }
        prompts_seen: list[str] = []
        outputs = iter(
            [
                "The analytic sample had 14,120 students.",  # attempt 1: bare digits -> rejected
                r"The analytic sample had \val{data_report.analytic_n} students.",  # attempt 2: clean!
            ]
        )

        def _retry_repair(p: str) -> str:
            prompts_seen.append(p)
            return next(outputs)

        res = repair_span_with_locks(
            span,
            [finding],
            repair_call=_retry_repair,
            allowed_keys=[e.key for e in SAMPLE_ENTRIES],
            macro_map=SAMPLE_MACRO_MAP,
        )
        assert res["accepted"] is True
        assert len(prompts_seen) == 2
        assert "PREVIOUS ATTEMPT REJECTED FOR" in prompts_seen[1]
        assert r"\val{data_report.analytic_n}" in res["restored"]

    def test_strip_scaffolding_removes_assembler_meta_echo_on_section_heading(self) -> None:
        from src.agents.writer import strip_scaffolding

        dirty = (
            r"\section{Method} is written by the assembler; the body below is the Method section content."
            "\n\n\\subsection{Data}\nClean body."
        )
        cleaned, stats = strip_scaffolding(dirty)
        assert "written by the assembler" not in cleaned
        assert r"\section{Method}" in cleaned
        assert r"\subsection{Data}" in cleaned
        assert stats.get("assembler_meta") == 1

    def test_strip_scaffolding_removes_empty_lstlisting_and_haiku_scratchpad(self) -> None:
        from src.agents.writer import strip_scaffolding

        dirty = (
            "\\section{Results}\n\n"
            "Hmm. The Results section must report estimates via \\val  keys in the restricted subset. Let me write.\n\n"
            "\\subsection{Item Descriptives}\nBody text.\n\n"
            "\\section{Limitations and Future Work}\n"
            "\\begin{lstlisting}[language=TeX]\n"
            "\\end{lstlisting}\n\n"
            "Actual limitations paragraph."
        )
        cleaned, stats = strip_scaffolding(dirty)
        assert "lstlisting" not in cleaned
        assert "Hmm." not in cleaned
        assert "Let me write" not in cleaned
        assert "Actual limitations paragraph." in cleaned
        assert stats.get("lstlisting_stripped") == 1
        assert stats.get("scratchpad_stripped", 0) >= 1

    def test_inline_macro_preview_and_latex_brace_safe_json_extraction(self) -> None:
        from src.agents.micro_falsifier import (
            _last_json_block,
            render_inline_macro_preview,
        )

        sec = r"School clusters yielded \val{data_report.analytic_n} students."
        annotated = render_inline_macro_preview(sec, SAMPLE_MACRO_MAP)
        assert r"\val{data_report.analytic_n}«=14,120»" in annotated

        # Quote carrying inline «=...» annotation still validates against raw section_tex!
        raw_reply = (
            'Checking \\val{data_report.analytic_n} first.\n'
            '{"findings": [{"severity": "error", "category": "n_conflation", '
            '"verbatim_quote": "School clusters yielded \\\\val{data_report.analytic_n}«=14,120» students.", '
            '"artifact_path": "data_report.analytic_n", '
            '"contradiction": "Analytic N is not a cluster count.", '
            '"suggested_fix": "State student count rather than cluster count."}]}'
        )
        extracted = _last_json_block(raw_reply)
        assert '"findings"' in extracted
        kept, dropped, err = parse_and_validate_findings(raw_reply, sec)
        assert err is None
        assert len(kept) == 1
        assert "«=" not in kept[0]["verbatim_quote"]

    def test_locate_quote_span_isolates_subsection_heading_for_repair(self) -> None:
        sec = (
            "\\subsection{Five Models Reach Statistically Indistinguishable Discrimination}\n\n"
            "Only logistic regression and elastic net were compared via DeLong test."
        )
        loc = locate_quote_span(sec, "Five Models Reach Statistically Indistinguishable Discrimination")
        assert loc is not None
        s, e, span, mode = loc
        assert span == "\\subsection{Five Models Reach Statistically Indistinguishable Discrimination}"
        assert mode == "sentence"

    def test_visible_text_length_ratio_accepts_short_sentence_adding_val_macros(self) -> None:
        from src import rewrite_contract
        from src.agents.micro_falsifier import validate_factual_repair

        # Adding two long \val{...} keys to a short sentence should not be
        # rejected by raw character length inflation.
        orig = "The E-value was not reported here."
        masked, mapping = rewrite_contract.protect(orig)
        repaired = (
            r"The E-value is \val{results.estimates.M2.point_estimate} "
            r"and the sample is \val{data_report.analytic_n}."
        )
        ok, reasons, restored = validate_factual_repair(
            orig,
            masked,
            repaired,
            mapping,
            allowed_keys=[e.key for e in SAMPLE_ENTRIES],
            allow_key_swap=True,
        )
        assert ok is True, f"unexpected rejection: {reasons}"
        assert r"\val{results.estimates.M2.point_estimate}" in restored

    def test_software_talk_scrub_preserves_sentence_initial_capitalization(self) -> None:
        from src.latex_repair import sanitise_software_talk

        tex = "The E-value is 1.26. DoWhy refuters were not evaluated in this run."
        cleaned, count = sanitise_software_talk(tex)
        assert count >= 1
        assert ". Sensitivity refutation analyses were not evaluated" in cleaned

    def test_number_rewrite_rejects_value_withheld_placeholder(self) -> None:
        from src.number_rewrite import check_reply

        masked = "The largest effect was ⟦0⟧ = «na», just under the ⟦1⟧ cutoff."
        reply = "The largest effect was ⟦0⟧ = [value withheld], just under the ⟦1⟧ cutoff."
        reasons = check_reply(masked, reply, keyed=(), dropped=("na",))
        assert any("placeholder" in r for r in reasons)

    def test_strip_scaffolding_removes_parenthetical_raw_nces_codes_only(self) -> None:
        from src.agents.writer import strip_scaffolding

        dirty = (
            r"The exposure is mathematics self-efficacy (X1MTHEFF), "
            r"and the median is \val{data_report.treatment.X1MTHEFF_median} (SD = 1.0)."
        )
        cleaned, stats = strip_scaffolding(dirty)
        assert "(X1MTHEFF)" not in cleaned
        assert "mathematics self-efficacy, and" in cleaned
        assert r"\val{data_report.treatment.X1MTHEFF_median}" in cleaned
        assert "(SD = 1.0)" in cleaned
        assert stats.get("raw_parenthetical_codes") == 1

    def test_artifact_ground_truth_includes_figure_metadata_ground_truth(self) -> None:
        gt = build_artifact_ground_truth(
            results_object={
                "figures_metadata": [
                    {
                        "id": "pred_fig3_attribution",
                        "title": "Feature Attribution",
                        "model": "XGBoost",
                        "subsample_n": 1000,
                        "tick_labels": ["Mathematics achievement", "SES"],
                    }
                ]
            }
        )
        assert "FIGURE METADATA GROUND TRUTH" in gt
        assert "XGBoost" in gt
        assert "1000" in gt
