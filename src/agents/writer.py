"""Writer agent: synthesises all pipeline outputs into a complete LaTeX research paper."""
from __future__ import annotations

import json
import os
import re
from datetime import datetime
from typing import Any, Optional, Sequence

from src import dataset_texts
from src import prompt_layout
from src.agents.base import BaseAgent, TruncatedResponseError
from src.obligations import review_report_view
from src.results_view import (
    agent_data_report_view,
    agent_key_entries,
    agent_position_notes,
    agent_results_view,
)
from src.citations import (
    build_bibtex,
    format_citation_key_block,
    reconcile_citations,
    venue_citation_target,
)
from src.latex_quality import LatexQualityReport, check_latex_quality
from src.manuscript_linter import (
    UNVERIFIED_BLOCK,
    UNVERIFIED_MARKER,
    run_is_unverified,
)
from src.venues import TemplateStyleError, resolve_venue, resolve_gate_venue

#: I1a (AERA_OPEN audit): the Writer invented values for every null field
#: in its rendered results JSON. Nulls are now rendered as this loud
#: marker so "make something up" is never the path of least resistance.
NOT_AVAILABLE_MARKER = (
    "NOT AVAILABLE - this value was not computed; "
    "do NOT report a number for it"
)


def _writer_research_spec(research_spec: dict | None, results: dict | None = None) -> dict:
    """The research spec as the Writer may read it (Phase 1h section 4.3).

    The 1g rendered Writer prompt dumped the whole spec JSON, whose
    required_displays entries print the producer's keys ("helper",
    "sidecar", "file", "graphic") next to every display; the Writer copied
    that pipeline vocabulary into prose. display_text.spec_for_writer() returns
    a copy with those keys stripped and the registered reader noun phrase for
    each display added. No analysis field is changed.

    Batch 49 (49.1) & Batch 73: a display the build path will not build (or
    that contract_not_estimable marks not_estimable) is left out
    (_unbuilt_display_ids), as in the display plan block.
    """
    from src.display_text import spec_for_writer

    return spec_for_writer(
        research_spec or {},
        leave_out=_unbuilt_display_ids(research_spec, results=results),
    )


def _has_untruncated_small_love_plot(results: dict | None) -> bool:
    """True when a causal run has <=20 balance covariates so cau_fig_a1_love_full duplicates cau_fig2_love."""
    if not isinstance(results, dict):
        return False
    fmeta = results.get("figures_metadata")
    if isinstance(fmeta, list):
        for item in fmeta:
            if not isinstance(item, dict):
                continue
            ident = str(item.get("id") or item.get("figure_id") or "")
            if ident == "cau_fig2_love":
                enc2 = item.get("encodings_v2")
                if isinstance(enc2, dict) and enc2.get("truncated") is not None:
                    return False
                vals = item.get("values")
                if isinstance(vals, list) and 1 <= len(vals) <= 20:
                    return True
    bt = results.get("balance_table")
    if isinstance(bt, list) and bt:
        return 1 <= len(bt) <= 20
    bd = results.get("balance_diagnostics")
    if isinstance(bd, dict):
        for m_name in ("M2", "M3", "M4", "M1"):
            blk = bd.get(m_name)
            pre = blk.get("pre_adjustment_smd") if isinstance(blk, dict) else None
            if isinstance(pre, dict) and pre:
                return 1 <= len(pre) <= 20
    return False


def _unbuilt_display_ids(research_spec: dict | None, results: dict | None = None) -> frozenset[str]:
    """The spec's display ids the build path will not build (batch 49, 49.1 & batch 73/74).

    figure_contract.display_build_gate decides for gated optional displays,
    itr_contract.contract_not_estimable decides for contract-verified no-split
    policy-tree displays when *results* is supplied, and optional
    cau_fig_a1_love_full is omitted when <=20 balance rows make it redundant.
    """
    displays = research_spec.get("required_displays") if isinstance(research_spec, dict) else None
    if not isinstance(displays, list):
        return frozenset()
    out: set[str] = set()
    try:
        from src.figure_contract import display_build_gate

        for item in displays:
            if isinstance(item, dict) and display_build_gate(item) is not None:
                out.add(str(item.get("id")))
    except Exception:  # noqa: BLE001 - never lose the prompt over a displays module
        pass
    if isinstance(results, dict):
        try:
            from src.itr_contract import contract_not_estimable

            for disp_id in contract_not_estimable(results):
                out.add(str(disp_id))
        except Exception:  # noqa: BLE001
            pass
        if _has_untruncated_small_love_plot(results):
            for item in displays:
                if (
                    isinstance(item, dict)
                    and str(item.get("id") or "") == "cau_fig_a1_love_full"
                    and not bool(item.get("required", True))
                ):
                    out.add("cau_fig_a1_love_full")
    return frozenset(out)


class WriterIntegrityError(RuntimeError):
    """A primary claim cites a key that does not exist after two rewrites.

    §2.1.5: the run fails closed. The caller records
    unknown_value_in_primary_claim and writes no claim-bearing manuscript.
    """

    def __init__(self, message: str, *, section: str = "", keys: list[str] | None = None) -> None:
        super().__init__(message)
        self.section = section
        self.keys = list(keys or [])


def _mark_null_values(obj: Any) -> Any:
    """Deep-copy a JSON-like structure replacing None leaves with
    :data:`NOT_AVAILABLE_MARKER` (prompt rendering only — artifacts on
    disk keep real nulls)."""
    if obj is None:
        return NOT_AVAILABLE_MARKER
    if isinstance(obj, dict):
        return {k: _mark_null_values(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_mark_null_values(v) for v in obj]
    return obj

def _count_tabular_spec_cols(spec: str) -> int:
    """Count column specifiers in a LaTeX tabular spec string, e.g. 'lrrrr' → 5."""
    # Remove brace groups (e.g. p{3cm}, @{}, >{}) and vertical bars
    cleaned = re.sub(r"\{[^}]*\}", "", spec)
    return len(re.findall(r"[lrcpmb]", cleaned))


def _check_tabular_column_counts(latex: str) -> list[str]:
    """Return warnings for any tabular environment where spec column count != row column count."""
    warnings: list[str] = []
    tabular_re = re.compile(
        r"\\begin\{tabular\}\{([^}]+)\}(.*?)\\end\{tabular\}", re.DOTALL
    )
    # Lines that are not data rows
    skip_re = re.compile(
        r"^\s*\\(toprule|midrule|bottomrule|hline|cline|multicolumn|caption|label)\b"
    )
    for m in tabular_re.finditer(latex):
        spec = m.group(1)
        body = m.group(2)
        spec_cols = _count_tabular_spec_cols(spec)
        for raw_row in body.split("\\\\"):
            row = raw_row.strip()
            if not row or skip_re.match(row):
                continue
            # Count unescaped & characters
            clean = re.sub(r"\\&", "", row)
            row_cols = clean.count("&") + 1
            if row_cols != spec_cols:
                snippet = row[:60].replace("\n", " ")
                warnings.append(
                    f"Tabular column mismatch: spec '{{{spec}}}' = {spec_cols} cols "
                    f"but row has {row_cols} cols. Row: '{snippet}'"
                )
    return warnings


def _check_figure_ref_label_pairs(latex: str) -> list[str]:
    """Warn when a \\ref{fig:xxx} has no matching \\label{fig:xxx} in a figure environment."""
    warnings: list[str] = []
    refs = set(re.findall(r"\\ref\{(fig:[^}]+)\}", latex))
    labels = set(re.findall(r"\\label\{(fig:[^}]+)\}", latex))
    for ref in sorted(refs):
        if ref not in labels:
            warnings.append(
                f"\\ref{{{ref}}} has no matching \\label{{{ref}}} — will render as '??' in PDF. "
                "Add a full \\begin{figure}...\\end{figure} block with this label."
            )
    return warnings


def _check_wide_table_resizebox(latex: str) -> list[str]:
    """Warn when a tabular with 5+ columns is not wrapped in \\resizebox."""
    warnings: list[str] = []
    tabular_re = re.compile(r"\\begin\{tabular\}\{([^}]+)\}", re.DOTALL)
    for m in tabular_re.finditer(latex):
        spec = m.group(1)
        n_cols = _count_tabular_spec_cols(spec)
        if n_cols >= 5:
            # Check if \resizebox appears within ~200 chars before this tabular
            start = max(0, m.start() - 200)
            context_before = latex[start : m.start()]
            if r"\resizebox" not in context_before:
                warnings.append(
                    f"Wide table ({n_cols} columns, spec '{{{spec}}}') is not wrapped in "
                    r"\resizebox{\columnwidth}{!}{...} — will overflow column width in sigconf layout."
                )
    return warnings


_S2_FAILURE_BIB_COMMENT = (
    "% Semantic Scholar API was unavailable; citations are placeholders only.\n"
)

def _extract_braced_arg(text: str, command: str) -> str:
    """Return the balanced-brace argument of ``command`` (e.g. ``\\abstract``).

    A plain regex cannot do this: abstracts contain nested braces
    (``\\emph{...}``, ``$x_{1}$``), and a non-greedy match stops at the
    first closing brace, silently truncating the text.
    """
    idx = text.find(command + "{")
    if idx == -1:
        return ""
    start = idx + len(command) + 1
    depth = 1
    for i in range(start, len(text)):
        ch = text[i]
        if ch == "{" and text[i - 1] != "\\":
            depth += 1
        elif ch == "}" and text[i - 1] != "\\":
            depth -= 1
            if depth == 0:
                return text[start:i].strip()
    return ""


# Sentinel used when a CONFERENCE template cannot be loaded at all.
#
# This is acmart, and it is conference-only on purpose: a journal run must
# never receive it. `_load_template(version="journal")` raises
# `TemplateStyleError` instead, because the defect of 2026-11-01 was not that
# the stub existed -- it was that a journal run could ship an ACM paper and
# nothing anywhere said so.
_MINIMAL_STUB_TEX = (
    r"\documentclass[sigconf]{acmart}" + "\n"
    r"\usepackage{booktabs}" + "\n"
    r"\usepackage{graphicx}" + "\n"
    r"\title{Untitled Manuscript}" + "\n"
    r"\begin{document}" + "\n"
    r"\begin{abstract}" + "\n"
    r"% Writer agent could not parse LaTeX from LLM response." + "\n"
    r"\end{abstract}" + "\n"
    r"\maketitle" + "\n"
    r"\end{document}" + "\n"
)


def strip_scaffolding(latex: str) -> tuple[str, dict[str, int]]:
    """Remove writer scaffolding that must never reach the manuscript.

    A7. Every one of five journal-track papers shipped with three
    artefacts printed into the compiled PDF:

      * ``SUMMARY:`` paragraphs — the sectionwise writer's own per-section
        handoff notes ("This section motivated the study by ..."), six per
        paper. The prompt ASKS for them, for the next section's context;
        nothing was stripping them afterwards.
      * markdown fences (```` ```latex ````), 6-11 per paper, pasted
        straight into the .tex.
      * a duplicated ``\\section{X}`` — emitted once by the assembler and
        again inside the fenced block.

    LSAR read them as "repeated auto-generated summaries" and
    "placeholder-like text", which is exactly what a human reviewer would
    have concluded.

    Returns the cleaned text and a count per artefact, so callers can log
    what was removed rather than cleaning silently.
    """
    stats = {"fences": 0, "summaries": 0, "duplicate_headings": 0}
    if not latex:
        return latex, stats

    # 1. Markdown fences on their own line.
    latex, stats["fences"] = re.subn(
        r"^[ \t]*```(?:latex|tex|python)?[ \t]*$\n?", "", latex, flags=re.M
    )

    # 2. SUMMARY: handoff notes, to the next blank line or end of text.
    latex, stats["summaries"] = re.subn(
        r"^SUMMARY:.*?(?=\n[ \t]*\n|\Z)", "", latex, flags=re.M | re.S
    )

    # 3. A heading immediately repeated. Keep the first.
    latex, stats["duplicate_headings"] = re.subn(
        r"(\\(?:sub)*section\*?\{([^}]*)\})\s*\n(?:\s*\n)*\\(?:sub)*section\*?\{\2\}",
        r"\1",
        latex,
    )

    # Collapse the blank runs the removals leave behind.
    latex = re.sub(r"\n{4,}", "\n\n\n", latex)
    return latex, stats


class Writer(BaseAgent):
    """Generates paper.tex (ACM acmart sigconf) and references.bib from pipeline outputs."""

    def run(
        self,
        research_spec: dict | None = None,
        literature_context: dict | None = None,
        data_report: dict | None = None,
        results_object: dict | None = None,
        review_report: dict | None = None,
        outline: dict | None = None,
        **kwargs: Any,
    ) -> str:
        """
        Args:
            research_spec: ProblemFormulator output (falls back to ctx).
            literature_context: S2 papers + novelty evidence (falls back to ctx).
            data_report: DataEngineer output (falls back to ctx).
            results_object: Analyst output (falls back to ctx).
            review_report: Critic output (falls back to ctx).
            outline: OutlineAgent output (None → v1 placeholder-filling path).

        Returns:
            The full LaTeX paper text (also written to ``paper.tex``).
        """
        spec = research_spec if research_spec is not None else self.ctx.research_spec
        lit = literature_context if literature_context is not None else self.ctx.literature_context
        report = data_report if data_report is not None else self.ctx.data_report
        results = results_object if results_object is not None else self.ctx.results_object
        review = review_report if review_report is not None else self.ctx.review_report

        # Fall back to ctx outline if not provided directly
        if outline is None:
            outline = getattr(self.ctx, "paper_outline", None)

        # Sanitize paper IDs for BibTeX compatibility (: → _ in keys)
        lit = self._sanitize_paper_ids(lit)

        # Audit issue 2: every reported number is a macro generated from the
        # artifacts, not a numeral the model transcribes from a JSON dump.
        # numbers.tex is written before the prompt is built so the prompt can
        # name exactly the macros that exist.
        verified_numbers = self._write_numbers_tex(report, results)
        generated_tables = self._write_generated_tables(results, report)

        # Section 2.3: one contract for models, figures and tables. The
        # figure sidecars are written before the prompt is built so the
        # captions the Writer must use are generated from artifacts, and the
        # same sidecars are checked after the paper is written.
        figure_sidecars = self._write_figure_sidecars(results, report)
        writer_prompt = self._build_writer_contract(
            results, report, figure_sidecars, verified_numbers, spec
        )

        # Build BibTeX pre-populated from S2 metadata (LLM may refine/override)
        fallback_bibtex = self._build_bibtex(lit)

        # Choose template and message builder based on outline availability.
        #
        # The style comes from ONE place now: the venue profile when the run
        # configures writer.venue, else the writer.venue_format key. Before
        # this, a profile derived from the *review gate's* venue overwrote an
        # explicit `venue_format: journal`, which is how a journal run compiled
        # the ACM conference template (see src/venues.py, 2026-11-01).
        venue_format, venue_profile = self._resolve_writing_style()
        template_text = self._template_text_for_run(venue_format, venue_profile)
        from src.venues import structure_block

        sectionwise = venue_format == "journal" and outline is not None
        if outline is not None:
            user_message = self._build_user_message_with_outline(
                outline=outline,
                research_spec=spec,
                literature_context=lit,
                data_report=report,
                results_object=results,
                review_report=review,
                template_text="" if sectionwise else template_text,
                sectionwise=sectionwise,
            )
        else:
            user_message = self._build_user_message(
                research_spec=spec,
                literature_context=lit,
                data_report=report,
                results_object=results,
                review_report=review,
                template_text=template_text,
            )

        # The verified-numbers block is the only sanctioned source of a
        # reported numeral. It goes first: the model reads it before the
        # results dump it would otherwise transcribe.
        structure = structure_block(venue_profile) if venue_profile else ""
        # §4: versions come from the sandbox image pins, not from the model.
        try:
            from src.versions import environment_versions, versions_block, write_versions

            # I12 / K10: the run's own start-up record supplies the R runtime
            # (run_environment.json); the block must not leave the model to
            # state its own prior.
            software_versions = environment_versions(self.ctx.output_dir)
            write_versions(self.ctx.output_dir, software_versions)
            version_text = versions_block(software_versions)
            setattr(self.ctx, "software_versions", software_versions)
        except Exception as exc:  # noqa: BLE001 - never lose the paper
            version_text = ""
            self.ctx.errors.append(f"Could not read software versions: {exc}")
        # The contract blocks replace the ad-hoc generated-tables block; the
        # verified-numbers block still travels on its own path below (and
        # sectionwise passes it per section), so it is excluded here.
        contract_blocks = [
            block
            for block in ((writer_prompt or {}).get("blocks") or [])
            if block and block != verified_numbers
        ]
        prefix_blocks = list(contract_blocks) if contract_blocks else [generated_tables]
        # Phase 1j WP-T T1: the run-shared blocks come first, in a fixed
        # order -- the Writer's shared content, the contract blocks, the
        # software versions and the venue structure. Every call the
        # invocation makes then differs only after this head, so the
        # provider cache serves it at the cache rate (src/prompt_layout.py).
        base_context = prompt_layout.compose_blocks(
            user_message, prefix_blocks, version_text, structure
        )

        if sectionwise:
            # E2a: journal manuscripts are generated SECTION BY SECTION
            # (a single 16k-token call cannot reach ~8000 words), then
            # assembled into a synthetic full-latex document that flows
            # through the same reassembly path below.
            #
            # §2.1.5: each section call gets only the keys relevant to it.
            # The full inventory is still the oracle for validation, but a
            # 300-row table in every prompt is an invitation to guess.
            #
            # T1: the per-section numbers block, the drafts so far and the
            # section brief are appended AFTER base_context by
            # _run_journal_sectionwise, so consecutive section calls share the
            # whole head byte-for-byte.
            try:
                paper_tex, bibtex = self._run_journal_sectionwise(
                    base_context=base_context,
                    fallback_bibtex=fallback_bibtex,
                    profile=venue_profile,
                    numbers_block=verified_numbers,
                    # Phase 1j batch 34: the list the Writer is shown; in a
                    # run whose engine supplied the estimates never the
                    # full list, even when this cycle's numbers step failed.
                    entries=(
                        self._agent_entries
                        if getattr(self, "_agent_entries", None) is not None
                        else agent_key_entries(getattr(self, "_numbers_entries", []) or [], results)
                    ),
                )
            except WriterIntegrityError as exc:
                # Fail closed: record the fact, write no claim-bearing
                # manuscript, and let the release decision block the run.
                self.ctx.unknown_primary_claims.append(
                    {
                        "section": exc.section,
                        "keys": exc.keys,
                        "message": str(exc),
                    }
                )
                self.ctx.errors.append(str(exc))
                self.ctx.log.append(
                    {
                        "timestamp": datetime.utcnow().isoformat(),
                        "agent": self.agent_name,
                        "message": f"WRITER FAILED CLOSED: {exc}",
                    }
                )
                paper_tex, bibtex = _MINIMAL_STUB_TEX, fallback_bibtex
        else:
            # Whole-paper path (one call per invocation): the verified-numbers
            # list is run-shared, so T1 closes the shared head with it rather
            # than leading the message with it.
            base_context = prompt_layout.compose_blocks(
                base_context, verified_numbers
            )
            llm_response = self._call_llm_recovering(
                base_context, max_tokens=self.max_tokens
            )
            paper_tex = self._extract_latex(llm_response)
            bibtex = self._extract_bibtex(llm_response) or fallback_bibtex

        # Reassemble from the clean template to prevent preamble corruption.
        # The LLM often modifies \makeatletter / \renewcommand\@copyrightpermission
        # blocks, causing broken first pages in the compiled PDF.
        #
        # This used to be gated on `outline is not None`, which is not a
        # property of the preamble. When OutlineAgent failed -- a truncated
        # JSON response -- the Writer fell back to the v1 message, reassembly
        # was skipped, and the model's own preamble shipped. One delivered
        # paper came back with `\end{CCSXML}` rewritten as `</CCSXML>`: a
        # plausible-looking XML repair that leaves a `comment` environment
        # open to end of file. pdflatex aborted, no PDF was produced, and the
        # run was released. Another run's raw Writer output carries the same
        # corruption and shipped a correct paper -- because it had an outline
        # and therefore got reassembled. The outline decided whether the
        # preamble was protected, and it has no business deciding that.
        #
        # The v1 fallback already hands the LLM the v2 template
        # (F-A4-V1-TEMPLATE-MISSING, see _load_template), so the placeholders
        # reassembly needs are there. The explicit check says so out loud
        # rather than relying on it.
        #
        # The `\maketitle` condition is the real precondition, stated
        # plainly: reassembly locates the body as whatever follows
        # `\maketitle`, so a response that never wrote one yields an empty
        # body, and substituting that into the template turns a short
        # manuscript into a long empty one -- a worse artifact than the
        # corruption being prevented.
        if (
            paper_tex not in (_MINIMAL_STUB_TEX,)
            and "%%PLACEHOLDER:PAPER_BODY%%" in template_text
            and "\\maketitle" in paper_tex
        ):
            paper_tex = self._reassemble_from_template(paper_tex, template_text)

        # A journal manuscript carries no ACM constructs. Description is the
        # one the Writer emits on purpose (the figure-discipline skill asks for
        # it), so it is converted to a comment here rather than shipped or
        # silently dropped: the alt text stays in the source, the PDF does not
        # change, and src/journal_format.py's check stays honest.
        if venue_format == "journal":
            from src.journal_format import strip_acm_commands

            paper_tex, n_stripped = strip_acm_commands(paper_tex)
            if n_stripped:
                self.ctx.log.append(
                    {
                        "timestamp": datetime.utcnow().isoformat(),
                        "agent": self.agent_name,
                        "message": (
                            f"journal style: converted {n_stripped} acmart "
                            "\\Description command(s) to comments"
                        ),
                    }
                )

        # Validate template structure and log any warnings
        if paper_tex not in (_MINIMAL_STUB_TEX, template_text):
            structure_warnings = self._validate_template_structure(
                paper_tex, style=venue_format
            )
            for w in structure_warnings:
                self.ctx.log.append(
                    {
                        "timestamp": datetime.utcnow().isoformat(),
                        "agent": self.agent_name,
                        "message": f"LaTeX structure warning: {w}",
                    }
                )

            # Deterministic fix: LLM sometimes drops backslash on \includegraphics
            paper_tex = re.sub(
                r"(?m)^(\s*)includegraphics\b",
                r"\1\\includegraphics",
                paper_tex,
            )

            # Crutch-phrase / placeholder quality scan (inspired by AutoResearchClaw quality.py)
            quality_report = check_latex_quality(paper_tex)
            for w in quality_report.to_warning_strings():
                self.ctx.log.append(
                    {
                        "timestamp": datetime.utcnow().isoformat(),
                        "agent": self.agent_name,
                        "message": f"LaTeX quality warning: {w}",
                    }
                )
            # One repair attempt if fixable errors found.
            # Phase 1e section 2.5: the whole-document LLM "model repair" is
            # removed for journal manuscripts. LaTeX repair and restricted-
            # subset violations are handled paragraph by paragraph in finalize
            # (deterministic assembler + linter), so a whole-document rewrite
            # can no longer silently replace sections the checks validated.
            if quality_report.has_errors and venue_format == "journal":
                self.ctx.log.append(
                    {
                        "timestamp": datetime.utcnow().isoformat(),
                        "agent": self.agent_name,
                        "message": (
                            "Whole-document model repair skipped for journal "
                            "style (Phase 1e section 2.5); paragraph-level "
                            "repair runs in finalize."
                        ),
                    }
                )
            elif quality_report.has_errors:
                repair_msg = self._build_quality_repair_prompt(paper_tex, quality_report)
                repaired_response = self._call_llm_recovering(
                    repair_msg, max_tokens=self.max_tokens
                )
                repaired_tex = self._extract_latex(repaired_response)
                repaired_bib = self._extract_bibtex(repaired_response)
                # Only accept repair if it is a complete document (has \documentclass)
                if (
                    repaired_tex not in (_MINIMAL_STUB_TEX, template_text)
                    and r"\documentclass" in repaired_tex
                ):
                    paper_tex = repaired_tex
                    if repaired_bib:
                        bibtex = repaired_bib

        # F-A5-MISSING-BIBLIOGRAPHY (Phase A attempt 3): deterministic
        # guard on every path — a paper without \bibliography compiles to
        # a PDF with no References section, which the LSAR sanity check
        # rightly rejects. Inject the standard commands before
        # \end{document} when both bibliography forms are absent.
        if (
            "\\bibliography{" not in paper_tex
            and "\\begin{thebibliography}" not in paper_tex
            and "\\printbibliography" not in paper_tex  # biblatex (journal)
            and "\\end{document}" in paper_tex
        ):
            paper_tex = paper_tex.replace(
                "\\end{document}",
                "\\bibliographystyle{ACM-Reference-Format}\n"
                "\\bibliography{references}\n\n"
                "\\end{document}",
                1,
            )
            self.ctx.log.append(
                {
                    "timestamp": datetime.utcnow().isoformat(),
                    "agent": self.agent_name,
                    "message": (
                        "Injected missing \\bibliographystyle/\\bibliography "
                        "before \\end{document} (F-A5 deterministic guard)."
                    ),
                }
            )

        # Arc P3: deterministic citation reconciliation. This is the last
        # point at which paper_tex and bibtex are both final and still in
        # memory — after the sectionwise assembly, the template
        # reassembly, the quality-repair branch (which can replace
        # `bibtex`) and the F-A5 guard, but before either touches disk.
        #
        # When real retrieved papers exist, the bibliography is rebuilt
        # DETERMINISTICALLY from that metadata rather than trusting the
        # model's own bib output: an LLM-authored reference list invents
        # entries (29 fabricated venues found across shipped papers), and
        # the sectionwise path leaves the two artifacts causally
        # independent (F-E2A-SECTIONWISE-BIB-DRIFT: 22 dangling keys).
        pool_papers = (lit or {}).get("papers") or []
        if pool_papers:
            bibtex = build_bibtex(pool_papers)
        paper_tex, bibtex, cite_stats = reconcile_citations(
            paper_tex,
            bibtex,
            pool_papers,
            log=lambda message: self.ctx.log.append(
                {
                    "timestamp": datetime.utcnow().isoformat(),
                    "agent": self.agent_name,
                    "message": message,
                }
            ),
        )
        self.ctx.log.append(
            {
                "timestamp": datetime.utcnow().isoformat(),
                "agent": self.agent_name,
                "message": self._bib_reconciliation_message(cite_stats),
            }
        )

        # I2 (AERA_OPEN audit): the SPEC section 4.5 UNVERIFIED block is
        # injected DETERMINISTICALLY — it used to be prompt rule 6 only,
        # and the one run that needed it omitted it while also
        # fabricating numbers. Never again an LLM-obedience rule.
        paper_tex = self._inject_unverified_flag(paper_tex, review)

        # Write outputs
        paper_path = os.path.join(self.ctx.output_dir, "paper.tex")
        with open(paper_path, "w", encoding="utf-8") as f:
            f.write(paper_tex)

        bib_path = os.path.join(self.ctx.output_dir, "references.bib")
        with open(bib_path, "w", encoding="utf-8") as f:
            f.write(bibtex)

        # Audit issue 2: reconcile the manuscript's macros against the numbers
        # this run derived. Recorded on ctx, so a paper that used a macro
        # nobody defined shows up in run_status.json, not only in this log.
        try:
            self.report_macro_usage(paper_tex)
        except Exception as exc:  # noqa: BLE001 - never lose the paper
            self.ctx.log.append(
                {
                    "timestamp": datetime.utcnow().isoformat(),
                    "agent": self.agent_name,
                    "message": f"Macro reconciliation failed: {exc}",
                }
            )

        # Section 2.3 post-validation: unnamed "best model", table columns the
        # table does not have, canonical-key conflicts, figure caption/sidecar
        # mismatches. Findings are written to writer_contract_findings.json and
        # recorded on ctx; the release track can also call the same functions
        # directly from VERIFYING.
        self._post_validate_contract(paper_tex)

        return paper_tex

    # ------------------------------------------------------------------
    # I2: deterministic UNVERIFIED flag (SPEC section 4.5)
    # ------------------------------------------------------------------

    def _inject_unverified_flag(
        self, paper_tex: str, review_report: dict | None
    ) -> str:
        """No-op: pipeline internals no longer appear in the manuscript.

        Owner decision, Phase 1b §1. Until 2026-11-01 a manuscript whose
        Critic never reached PASS opened with

            WARNING: This paper has unresolved methodological issues ...

        in a quote environment, and closed with the Critic's report dumped as
        verbatim JSON in an appendix. Every Phase 1 paper had both, so a
        reader met the pipeline's internal verdict before the research
        question -- and a reviewer read "unresolved methodological issues"
        before the first sentence of the paper.

        The facts still exist, in the artifacts rather than the manuscript:
        run_status.json (release decision), review_packet.md (Critic report,
        invariant findings, run status) and, for a run that ends INCOMPLETE,
        unresolved_issues.md. A released run's remaining major or minor
        issues become Limitations obligations the Writer must satisfy.

        Kept as a method because the call site and its tests exist; it is
        deliberately inert.
        """
        return paper_tex

    # ------------------------------------------------------------------
    # E2a: sectionwise journal generation
    # ------------------------------------------------------------------

    JOURNAL_SECTIONS: list[tuple[str, int]] = [
        ("Introduction", 1400),
        ("Related Work", 1750),
        ("Methods", 1750),
        ("Results", 1500),
        ("Discussion", 1200),
        ("Limitations and Future Directions", 500),
    ]

    @staticmethod
    def _document_needs_continuation(text: str) -> bool:
        r"""True when a cut-off response is an incomplete LaTeX document.

        Phase 1i round 2 (paired cell): a Writer response cut off inside the
        abstract left \begin{abstract} open to \end{document} and the run
        blocked on the resulting LaTeX error. A LaTeX document is
        continuable; a JSON payload is not, so only \documentclass text is
        continued.
        """
        value = str(text or "")
        if "\\documentclass" not in value:
            return False
        try:
            from src.latex_repair import incomplete_document_problems

            return bool(incomplete_document_problems(value))
        except Exception:  # noqa: BLE001 - detection is best effort
            return "\\end{document}" not in value

    @staticmethod
    def _continuation_request(partial: str) -> str:
        tail = str(partial or "")[-6000:]
        return (
            "Your previous response was cut off at the token limit before the "
            "LaTeX document was complete. Continue it from exactly where it "
            "stopped. Output ONLY the continuation text (the rest of the "
            "document, including the closing braces and \\end{document}), with "
            "no repetition and no preamble. The response currently ends with:"
            "\n\n" + tail
        )

    @staticmethod
    def _join_continuation(partial: str, extra: str) -> str:
        if not extra:
            return partial
        limit = min(4000, len(partial), len(extra))
        for size in range(limit, 0, -1):
            if partial[-size:] == extra[:size]:
                return partial + extra[size:]
        return partial + extra

    def _mark_truncation_replaced(self) -> None:
        """Flip the latest used truncation record to replaced-by-retry."""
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

    def _call_llm_recovering(self, *args: Any, **kwargs: Any) -> str:
        """Call the LLM; on a truncated LaTeX document, continue it once.

        The Writer is the one stage that can do something useful with an
        incomplete answer: a manuscript cut off at the ceiling is still a
        manuscript, and the reassembly path below repairs its structure from
        whatever was written. So this asks for the raise and then keeps
        :attr:'partial_text' -- the truncation stays recorded by
        'BaseAgent._guard_truncation' and is a deliberate choice rather than a
        silent fallback.

        Phase 1i round 2: a cut-off LaTeX document is continued once with a
        "continue from where you stopped" request, and the truncation record is
        marked replaced-by-retry so a successful continuation does not block
        the release. A continuation that fails leaves the original partial
        text and the used-record in place (the release still blocks correctly).

        Every other stage parses its output as an answer (JSON, a table, a
        verdict), so they keep the default 'record' behaviour: a truncated
        'results.json' must not be read as if it were complete.
        """
        try:
            return self.call_llm(*args, on_truncation="raise", **kwargs)
        except TruncatedResponseError as exc:
            self.ctx.log.append(
                {
                    "timestamp": datetime.utcnow().isoformat(),
                    "agent": self.agent_name,
                    "message": (
                        "Writer recovered "
                        f"{len(exc.partial_text)} characters from a response "
                        f"the provider cut off (stop_reason={exc.stop_reason!r}, "
                        f"max_tokens={exc.max_tokens})."
                    ),
                }
            )
            # Fake/subclass agents used by tests and recovery harnesses may not
            # carry the continuation helpers. Preserve the previous contract
            # (keep the partial text) when they are absent; the real Writer
            # always has them.
            needs_continuation = getattr(self, "_document_needs_continuation", None)
            continuation_request = getattr(self, "_continuation_request", None)
            join_continuation = getattr(self, "_join_continuation", None)
            mark_replaced = getattr(self, "_mark_truncation_replaced", None)
            if (
                needs_continuation is not None
                and continuation_request is not None
                and join_continuation is not None
                and needs_continuation(exc.partial_text)
            ):
                try:
                    continuation = self.call_llm(
                        continuation_request(exc.partial_text),
                        max_tokens=kwargs.get("max_tokens") or exc.max_tokens,
                        on_truncation="raise",
                    )
                except Exception as continuation_exc:  # noqa: BLE001
                    self.ctx.log.append(
                        {
                            "timestamp": datetime.utcnow().isoformat(),
                            "agent": self.agent_name,
                            "message": (
                                "Writer continuation attempt failed ("
                                + str(continuation_exc)
                                + "); the partial text is still used and the "
                                "release blocks on the truncation record."
                            ),
                        }
                    )
                    return exc.partial_text
                combined = join_continuation(
                    exc.partial_text, str(continuation or "")
                )
                if mark_replaced is not None:
                    mark_replaced()
                self.ctx.log.append(
                    {
                        "timestamp": datetime.utcnow().isoformat(),
                        "agent": self.agent_name,
                        "message": (
                            "Writer continued a cut-off LaTeX document: "
                            + str(len(exc.partial_text))
                            + " chars + "
                            + str(len(str(continuation or "")))
                            + " chars; incomplete after join="
                            + str(needs_continuation(combined))
                        ),
                    }
                )
                return combined
            return exc.partial_text

    #: Per-section obligations that the venue's requirements put on the text,
    #: keyed by a substring of the section name. The journal-format check
    #: (src/journal_format.py) tests exactly these, so the instruction and the
    #: check come from the same requirement rather than from each other.
    JOURNAL_SECTION_REQUIREMENTS: dict[str, str] = {
        "introduction": (
            "End the section with this study's research questions, stated "
            "explicitly (RQ1, RQ2, ...), after motivating the study."
        ),
        "prior literature": (
            "Synthesise the prior literature; do not list papers one by one."
        ),
        "literature": (
            "Synthesise the prior literature; do not list papers one by one."
        ),
        "framework": "State the conceptual or theoretical framework the study tests.",
        "method": (
            "Cover, under subheadings: (a) data and sample, (b) measures, "
            "(c) analytic strategy. In (c) state explicitly how survey weights "
            "were handled and how clustering was handled. If the public file "
            "has no weights or no cluster identifier, say so and say what the "
            "analysis did instead (e.g. unweighted; observations treated as "
            "independent). Silence on either point fails the venue's "
            "reporting requirement."
        ),
        "results": "Report the estimates with their uncertainty; no interpretation.",
        "discussion": (
            "State the implications, then the limitations, then what future "
            "work should do. Use those words."
        ),
        "limitation": (
            "State the limitations explicitly, then what future work should do."
        ),
    }

    @staticmethod
    def _section_citation_rule(section_name: str) -> str:
        lowered = str(section_name or "").strip().lower()
        if "result" in lowered or "finding" in lowered:
            return (
                "Do NOT include \\parencite or \\textcite literature citations "
                "in this section (cite methodological and prior-literature "
                "sources in Introduction, Method, or Discussion only)."
            )
        if "method" in lowered:
            return (
                "Cite methodological, estimator, and software sources "
                "parenthetically with \\parencite{key} rather than narrative "
                "\\textcite{key}, and attribute to each cited work only claims "
                "stated in its abstract in the literature context."
            )
        return "Use \\parencite/\\textcite for citations keyed to the literature context."

    #: Abstract length asked for when the venue profile states no limit.
    JOURNAL_ABSTRACT_WORDS: tuple[int, int] = (150, 250)

    def _journal_abstract_range(self, profile: Any = None) -> tuple[int, int]:
        """The abstract length to ask for, from the venue's own limit.

        AERA Open caps the abstract at 150 words. The Writer used to ask for
        150-250 regardless, so every journal manuscript would have failed the
        venue's own limit on the one element a reviewer reads first.
        """
        limit = getattr(profile, "abstract_words_max", None) if profile else None
        if not limit:
            return self.JOURNAL_ABSTRACT_WORDS
        limit = int(limit)
        low = max(60, min(int(limit * 0.75), limit))
        return low, limit

    def _journal_sections(self, profile: Any = None) -> list[tuple[str, int]]:
        """Section plan: the venue profile's when it has one, else the default.

        The profile is the venue's published structure, so it is the better
        answer when present. It is filtered to the six narrative sections the
        sectionwise writer produces; a profile that lists a section the writer
        does not generate would otherwise silently shorten the paper.
        """
        body_markers = (
            "introduction",
            "literature",
            "prior",
            "related work",
            "background",
            "theoretical",
            "conceptual",
            "framework",
            "method",
            "data",
            "results",
            "findings",
            "discussion",
            "conclusion",
            "limitation",
        )
        skip = ("abstract", "keyword", "reference", "appendix", "acknowledg")
        planned = [
            (s.section, s.words)
            for s in getattr(profile, "structure", ())
            if any(m in s.section.lower() for m in body_markers)
            and not any(k in s.section.lower() for k in skip)
        ]
        # A profile that plans fewer than four narrative sections is not a
        # manuscript plan (it would silently ship a three-section paper);
        # the default is the safer answer.
        return planned if len(planned) >= 4 else self.JOURNAL_SECTIONS

    #: Phase 1j batch 28. What the Discussion is told when the section plan has,
    #: after it, a section that names limitations and future work. The
    #: instruction above told the Discussion to state the limitations and the
    #: future work and told the next section to state them again: in 56 of the
    #: 60 recorded 1j runs the Discussion carried a Limitations subsection, and
    #: the assembler then merged the two passages (enforce_single_sections).
    #: The journal-format check asks a Discussion for limitations, and for
    #: future work, only when no top-level title names them
    #: (src/journal_format.py), so with such a section in the plan this
    #: instruction and that check ask for the same thing.
    DISCUSSION_WITH_OWN_LIMITATIONS: str = (
        "Interpret the findings and state their implications (use that word), "
        "with the scope each claim needs. The paper's limitations and its "
        "future work are written in their own section, which follows this "
        "one: do not list them here, and write no subsection for them under "
        "any name."
    )

    #: Added to the instruction of a section whose own name names limitations
    #: and future work. A second heading that the structure check reads as
    #: Limitations or Future (src/journal_format.find_duplicate_sections: any
    #: heading level; "future", "further work", "next steps") is the blocking
    #: finding MS_DUPLICATE_SECTION, and the assembler removes only some such
    #: headings, leaving the text under the subsection before it.
    LIMITATIONS_ONE_HEADING: str = (
        " Write this section as paragraphs under its one heading, with no "
        "subsection headings: a second heading that names limitations, future "
        "work, further work or next steps is a format error."
    )

    @staticmethod
    def _names_limitations_and_future(name: str) -> bool:
        lowered = str(name or "").lower()
        return "limitation" in lowered and "future" in lowered

    def _section_requirement(
        self, name: str, plan: Optional[Sequence[str]] = None
    ) -> str:
        """The obligations this section carries for the venue.

        ``plan`` is the names of the sections this run writes, in order. A
        Discussion that the plan follows with sections naming limitations and
        future work is not asked for them a second time; with any other plan,
        or with none, its instruction is the one of
        JOURNAL_SECTION_REQUIREMENTS. A section whose own name names both
        gets LIMITATIONS_ONE_HEADING after its instruction, whatever the plan.
        A section named for limitations alone (the JEDM and JLA plans) keeps
        its old instruction, and the Discussion before it keeps its own: those
        plans still ask for the future work twice, and batch 28 does not
        change them.
        """
        lowered = name.lower()
        names = [str(other) for other in (plan or ())]
        if "discussion" in lowered and "limitation" not in lowered and name in names:
            later = [other.lower() for other in names[names.index(name) + 1:]]
            if any("limitation" in other for other in later) and any(
                "future" in other for other in later
            ):
                return self.DISCUSSION_WITH_OWN_LIMITATIONS
        for key, text in self.JOURNAL_SECTION_REQUIREMENTS.items():
            if key in lowered:
                if key == "limitation" and self._names_limitations_and_future(name):
                    return text + self.LIMITATIONS_ONE_HEADING
                return text
        return ""

    # ------------------------------------------------------------------
    # §2.1.5: section-scoped keys and validation
    # ------------------------------------------------------------------

    @staticmethod
    def _section_key_filter(name: str, entries: list) -> list:
        """The keys a section may legitimately cite.

        Narrow on purpose: a 300-row table in every prompt is a haystack the
        model samples from, and the narrow table is also the validation set.
        """
        low = name.lower()
        data = [e for e in entries if e.key.startswith("data_report.")]
        results = [e for e in entries if e.key.startswith("results.")]
        icc = [e for e in entries if e.key.startswith("results.icc")]
        if any(word in low for word in ("introduction", "related", "literature", "background", "theor")):
            return data
        if any(word in low for word in ("method", "data", "measure", "analytic")):
            # Measurement studies report reliability/fit coefficients in the
            # Method/Measures section; excluding the measurement keys there
            # made the Writer cite keys its section block did not show.
            measurement = [
                e for e in entries
                if e.key.startswith("results.measurement_results")
            ]
            return data + icc + measurement
        if any(word in low for word in ("result", "finding")):
            return results + data
        if any(word in low for word in ("discussion", "limitation", "conclusion", "future")):
            return results + data
        return entries

    @staticmethod
    def _icc_keys(entries: list) -> list[str]:
        return [
            e.key
            for e in entries
            if e.key.startswith("results.icc")
            and getattr(e, "validated", None) is False
        ]

    def _section_numbers_block(self, name: str, entries: list) -> tuple[str, list]:
        from src.numbers import verified_numbers_block

        selected = self._section_key_filter(name, entries)
        if not selected:
            return (
                "## Verified numbers\n"
                "This section must not report a numeric result. If a sentence "
                "needs a number, write the claim without it.",
                selected,
            )
        block = verified_numbers_block(
            selected, limit=max(len(selected), 1),
            notes=getattr(self, "_position_notes", None),
            describes=getattr(self, "_describes", None),
        )
        # Phase 1j WP3: every section call sees the code-written sentences.
        try:
            from src.fact_sheet import code_sentences_block

            fixed = code_sentences_block(getattr(self, "_code_sentences", {}) or {})
        except Exception:  # noqa: BLE001
            fixed = ""
        if fixed:
            block = block + "\n\n" + fixed
        # The fix trial (2026-11-13): and the planned analyses without an estimate.
        unrecorded = str(getattr(self, "_unrecorded_block", "") or "")
        if unrecorded:
            block = block + "\n\n" + unrecorded
        return block, selected

    @staticmethod
    def _abstract_text(front: str) -> tuple[str, str, str]:
        """(abstract text, prefix, suffix) for in-place validation/rewrite."""
        match = re.search(
            r"\\begin\{abstract\}(.*?)\\end\{abstract\}", front, re.DOTALL
        )
        if match:
            return match.group(1), front[: match.start(1)], front[match.end(1):]
        match = re.search(r"\\abstract\{", front)
        if match:
            start = match.end()
            depth = 1
            i = start
            while i < len(front) and depth:
                if front[i] == "{" and front[i - 1] != "\\":
                    depth += 1
                elif front[i] == "}" and front[i - 1] != "\\":
                    depth -= 1
                i += 1
            return front[start: i - 1], front[:start], front[i:]
        return "", front, ""

    def _revise_until_valid(
        self,
        *,
        name: str,
        body: str,
        allowed: list,
        entries: list,
        abstract: bool = False,
    ) -> str:
        """Two targeted rewrites, then the delete-or-fail rule of §1."""
        from src.key_validation import (
            abstract_scan_text,
            delete_unknown_sentences,
            is_primary,
            notation_numerals,
            protected_signature,
            rewrite_prompt,
            sentence_containing,
            validate_section,
        )

        icc_keys = self._icc_keys(entries)
        if abstract:
            # Phase 1j batch 47: the abstract check reads sub- and superscripts
            # as notation; the record says when it did (the round's EXERCISED
            # line).
            notation = notation_numerals(body)
            if notation:
                self.ctx.log.append(
                    {
                        "timestamp": datetime.utcnow().isoformat(),
                        "agent": self.agent_name,
                        "message": (
                            f"Abstract check for '{name}': {len(notation)} numeral(s) "
                            "read as notation (a sub- or superscript), not as typed "
                            "numbers: " + ", ".join(notation[:8])
                        ),
                    }
                )
        rewrites_run = 0
        # "Unknown key" must mean "not in numbers.tex at all". The section
        # block is a prompt-size device, not an integrity rule: a key that the
        # run's own inventory defines is not unknown just because the Writer
        # cited it in a section whose excerpt did not list it. A psychometrics
        # Method section that cited a real cronbach_alpha key was failing the
        # Writer closed on a key the compile could have resolved.
        allowed_keys = [e.key for e in entries]
        for attempt in range(2):
            validation = validate_section(
                body, allowed_keys, abstract=abstract, icc_keys=icc_keys
            )
            if validation.ok:
                return body
            problems: list[str] = []
            for key in validation.unknown:
                problems.append(f"unknown key: {key}")
            for key in validation.caveat_missing:
                problems.append(
                    f"{key} is on reconstructed clusters and the sentence does "
                    "not say 'unvalidated' or 'reconstructed'"
                )
            if validation.bare_numerals:
                problems.append(
                    "unkeyed numeral(s) in the abstract: "
                    + ", ".join(validation.bare_numerals[:8])
                )
            prompt = rewrite_prompt(
                section=name,
                tex=body,
                allowed=allowed_keys,
                problems=problems,
                abstract=abstract,
            )
            # A section rewrite returns the WHOLE section; 8000 truncated
            # long Methods/Results rewrites (recorded as used truncations).
            response = self._call_llm_recovering(
                prompt, max_tokens=max(16384, int(self.max_tokens or 0))
            )
            rewrites_run += 1
            candidate = self._extract_latex(response)
            if not candidate or candidate == _MINIMAL_STUB_TEX:
                candidate, _ = strip_scaffolding(str(response or ""))
                candidate = candidate.strip()
            if not candidate:
                break
            before = validation
            after = validate_section(
                candidate, allowed_keys, abstract=abstract, icc_keys=icc_keys
            )
            before_score = (
                len(before.unknown),
                len(before.caveat_missing),
                len(before.bare_numerals),
            )
            after_score = (
                len(after.unknown),
                len(after.caveat_missing),
                len(after.bare_numerals),
            )
            protected_before = protected_signature(body, allowed_keys)
            protected_after = protected_signature(candidate, allowed_keys)
            if after_score < before_score and protected_after == protected_before:
                body = candidate
                self.ctx.unknown_key_rewrites += 1
                self.ctx.log.append(
                    {
                        "timestamp": datetime.utcnow().isoformat(),
                        "agent": self.agent_name,
                        "message": (
                            f"Key rewrite {attempt + 1} for '{name}' accepted: "
                            f"{problems[:3]}"
                        ),
                    }
                )
                continue
            self.ctx.log.append(
                {
                    "timestamp": datetime.utcnow().isoformat(),
                    "agent": self.agent_name,
                    "message": (
                        f"Key rewrite {attempt + 1} for '{name}' rejected: "
                        "no strict improvement or a protected span changed"
                    ),
                }
            )
            break

        validation = validate_section(
            body, allowed_keys, abstract=abstract, icc_keys=icc_keys
        )
        if validation.ok:
            return body

        # Rewrites failed. The approved rule is to delete the sentence and
        # the claim it carries -- never to ship a typed numeral or an unknown
        # key. This applies to the abstract and to primary claims too: failing
        # the whole run closed produced stubs whose yield is zero and whose
        # integrity is not better (the offending claim was simply absent from
        # any paper at all). Deletion is recorded in deleted_sentences.
        if abstract:
            body, deleted = delete_unknown_sentences(body, allowed_keys)
            for item in deleted:
                item["section"] = name
                self.ctx.deleted_sentences.append(item)
            for key in validation.caveat_missing:
                match = re.search(re.escape(key), body)
                if match is None:
                    continue
                start, end, sentence = sentence_containing(body, match.start())
                body = body[:start] + body[end:]
                self.ctx.deleted_sentences.append(
                    {
                        "section": name,
                        "key": key,
                        "sentence": " ".join(sentence.split())[:500],
                        "reason": (
                            "abstract claim cited a reconstructed-cluster key "
                            "without the unvalidated caveat"
                        ),
                    }
                )
            for token in validation.bare_numerals:
                pattern = re.compile(
                    r"(?<![A-Za-z0-9])" + re.escape(token) + r"(?![A-Za-z0-9])"
                )
                guard = 0
                while guard < 20:
                    guard += 1
                    # Phase 1j batch 47: the token is found where the check
                    # found it, in the abstract as the check reads it (same
                    # positions): never in a \val key path, a citation or a
                    # sub- or superscript of notation.
                    match = pattern.search(abstract_scan_text(body))
                    if match is None:
                        break
                    start, end, sentence = sentence_containing(body, match.start())
                    body = body[:start] + body[end:]
                    self.ctx.deleted_sentences.append(
                        {
                            "section": name,
                            "key": token,
                            "sentence": " ".join(sentence.split())[:500],
                            "reason": (
                                "abstract sentence kept an unkeyed numeral "
                                f"after {rewrites_run} "
                                + ("rewrite" if rewrites_run == 1 else "rewrites")
                            ),
                        }
                    )
            revalidation = validate_section(
                body, allowed_keys, abstract=True, icc_keys=icc_keys
            )
            if revalidation.ok and body.strip():
                self.ctx.log.append(
                    {
                        "timestamp": datetime.utcnow().isoformat(),
                        "agent": self.agent_name,
                        "message": (
                            f"Abstract: deleted sentence(s) that could not be "
                            f"rewritten without a typed numeral or unknown key "
                            f"(remaining {len(body.split())} words)"
                        ),
                    }
                )
                return body
            raise WriterIntegrityError(
                "abstract still has an unknown number key or an unkeyed "
                f"numeral after two rewrites and deletion: {revalidation.to_dict()}",
                section=name,
                keys=revalidation.unknown,
            )

        body, deleted = delete_unknown_sentences(body, allowed_keys)
        for item in deleted:
            item["section"] = name
            self.ctx.deleted_sentences.append(item)
            self.ctx.log.append(
                {
                    "timestamp": datetime.utcnow().isoformat(),
                    "agent": self.agent_name,
                    "message": (
                        f"Deleted a sentence in '{name}' that kept unknown key "
                        f"{item['key']} after two rewrites"
                    ),
                }
            )
        # Remove sentences that cite an ICC key without the caveat.
        for key in validation.caveat_missing:
            match = re.search(re.escape(key), body)
            if match is None:
                continue
            start, end, sentence = sentence_containing(body, match.start())
            body = body[:start] + body[end:]
            self.ctx.deleted_sentences.append(
                {
                    "section": name,
                    "key": key,
                    "sentence": " ".join(sentence.split())[:500],
                    "reason": "ICC claim did not state that clusters are unvalidated",
                }
            )
        return body

    def _run_journal_sectionwise(
        self,
        base_context: str,
        fallback_bibtex: str,
        profile: Any = None,
        *,
        numbers_block: str = "",
        entries: list | None = None,
    ) -> tuple[str, str]:
        """Generate a journal manuscript section by section (~8000 words).

        Each section is its own LLM call carrying the full run context plus
        brief summaries of the sections already written. §2.1.5 gives each
        call only the keys relevant to it, and validates the returned section
        before it is appended.
        """
        entries = list(entries or getattr(self, "_numbers_entries", []) or [])

        # 1) Front matter: title / abstract / keywords. The abstract is a
        # primary claim by definition, so it gets the full inventory and the
        # strictest validation.
        abs_lo, abs_hi = self._journal_abstract_range(profile)
        # T1: the section brief goes last. The shared context comes first, then
        # the run-constant verified-numbers list, then the task (plan 8.2).
        if dataset_texts.is_generated(
            getattr(getattr(self, "ctx", None), "dataset_name", None)
        ):
            _texts = dataset_texts.texts_for_run(self.ctx)
            _quoted = _texts.quoted_name()
            _name_clause = (
                f", and write {_quoted} plain (without quotation marks) and verbatim"
                if _quoted
                else ""
            )
        else:
            _name_clause = ", and keep 'HSLS:09' exactly as written"
        front_task = (
            "## TASK (front matter only)\n"
            "Write ONLY the manuscript front matter as LaTeX: a"
            " \\title{...} line, a \\shorttitle{...} line (the running head:"
            " at most 50 characters, WHOLE words only, no ellipsis; write a"
            " genuine short title, NOT the first words of a longer full title"
            f"{_name_clause}), a"
            " \\begin{abstract}...\\end{abstract}"
            f" block ({abs_lo}-{abs_hi} words, the venue's own limit), and a"
            " \\keywords{...} line (4-6 keywords). Nothing else - no"
            " sections, no preamble. Every numeral in the abstract MUST be a "
            "\\val{<key>} from the Verified-numbers block (a four-digit year "
            "is the only exception). Do not type a percentage, a p-value, an "
            "AUC or a sample size as text. If you report a confidence "
            "interval, write its level as \\val{results.meta.confidence_level}"
            "\\% rather than typing 95."
            "\n\nABSTRACT CONTRACT (checked; failing it blocks release):"
            " the abstract states, in this order: (1) the question; (2) the data"
            " and the sample with n; (3) the design and the estimator; (4) the"
            " primary estimate WITH its interval (this sentence MUST contain the"
            " \\val keys for the primary estimate and for both interval bounds);"
            " (5) the main secondary result, if there is one; (6) the scope of"
            " the conclusion. Do not describe the paper's own honesty or"
            " contribution; report the finding. Use policy or intervention"
            " language ONLY if the research_spec declares a manipulable"
            " treatment. Never claim national representativeness unless a"
            " weighted estimate is reported."
        )
        front_resp = self._call_llm_recovering(
            prompt_layout.compose_blocks(base_context, numbers_block, front_task),
            max_tokens=4000,
        )
        front = self._extract_latex(front_resp)
        if not front or front == _MINIMAL_STUB_TEX:
            front = front_resp
        abstract_text, prefix, suffix = self._abstract_text(front)
        revised = self._revise_until_valid(
            name="Abstract",
            body=abstract_text,
            allowed=entries,
            entries=entries,
            abstract=True,
        )
        if revised != abstract_text:
            front = prefix + revised + suffix

        sections_tex: list[str] = []
        summaries: list[str] = []
        section_plan = self._journal_sections(profile)
        plan_names = [planned_name for planned_name, _ in section_plan]
        for name, words in section_plan:
            prior = (
                "\n".join(f"- {s}" for s in summaries)
                if summaries else "(none yet)"
            )
            section_block, allowed = self._section_numbers_block(name, entries)
            # T1: per-call blocks go after the shared head, in this order:
            # the draft so far (one-line section summaries), the section's
            # number subset, then the section brief last of all.
            summaries_block = (
                "## SECTIONS ALREADY WRITTEN (one-line summaries)\n" + prior
            )
            section_task = (
                f"## TASK (one section only)\n"
                f"Write ONLY the \\section{{{name}}} of the journal "
                f"manuscript as LaTeX body text, targeting ~{words} words"
                + (
                    ". "
                    if self._names_limitations_and_future(name)
                    else " (subsections allowed). "
                )
                + self._section_requirement(name, plan_names)
                + " Report every number as \\val{<key>} using a key from "
                "this section's Verified-numbers block, exactly; never type a "
                "numeral. If a quantity is not in that block, write the claim "
                "without a number. "
                + self._section_citation_rule(name)
                + " Do NOT repeat "
                "content summarized above; do NOT write any other "
                "section; no preamble, no \\end{document}. Then, after "
                "the LaTeX block, output one line starting with "
                "'SUMMARY:' - a single sentence summarizing what this "
                "section covered (for the next section's context)."
                "\n\nRESTRICTED LATEX SUBSET (a linter rejects anything else):"
                " paragraphs, \\subsection, \\subsubsection, \\val, \\ref,"
                " the citation commands, inline and display math, \\emph, and"
                " the display placeholder lines. Do NOT write \\section (the"
                " assembler adds the heading), \\usepackage, \\title,"
                " abstract environments, raw figure/table environments,"
                " \\includegraphics, \\caption or display \\label commands."
                "\n\nDISPLAYS: the run context lists the required displays with"
                " their ids. Cite each display in exactly one sentence using"
                " Figure~\\ref{fig:<id>} or Table~\\ref{tab:<id>}, and put the"
                " placeholder line [[FIGURE:<id>]] or [[TABLE:<id>]] on its own"
                " line immediately after the paragraph where the display is"
                " first mentioned. Never invent a display id, never write a"
                " display the context does not list, and do not describe a"
                " figure beyond its recorded metadata."
            )
            resp = self._call_llm_recovering(
                prompt_layout.compose_blocks(
                    base_context, summaries_block, section_block, section_task
                ),
                max_tokens=12000,
            )
            body = self._extract_latex(resp)
            if body == _MINIMAL_STUB_TEX:
                body = ""

            if not body.strip() and not str(resp or "").strip():
                self.ctx.log.append(
                    {
                        "timestamp": datetime.utcnow().isoformat(),
                        "agent": self.agent_name,
                        "message": (
                            f"Journal sectionwise: '{name}' returned nothing "
                            "usable; one targeted retry"
                        ),
                    }
                )
                retry_task = (
                    "## TASK (one section only, retry)\n"
                    f"Write ONLY the \\section{{{name}}} of the journal "
                    f"manuscript as LaTeX body text, targeting ~{words} words. "
                    + self._section_requirement(name, plan_names)
                )
                resp = self._call_llm_recovering(
                    prompt_layout.compose_blocks(
                        base_context, summaries_block, section_block, retry_task
                    ),
                    max_tokens=12000,
                )
                body = self._extract_latex(resp)
                if body == _MINIMAL_STUB_TEX:
                    body = ""

            if not body or "\\section" not in body:
                salvaged, _ = strip_scaffolding(body or resp)
                body = f"\\section{{{name}}}\n" + salvaged.lstrip()
            body, sec_stats = strip_scaffolding(body)
            if any(sec_stats.values()):
                self._log_scaffolding(name, sec_stats)

            heading = f"\\section{{{name}}}"
            if body.strip() and heading not in body and f"\\section*{{{name}}}" not in body:
                existing = re.search(r"\\section\*?\{[^{}]*\}", body)
                if existing:
                    body = body[: existing.start()] + heading + body[existing.end():]
                    why = "carried a different section heading; renamed it"
                else:
                    body = heading + "\n" + body.lstrip()
                    why = "lost its heading; restored it so the section cannot vanish"
                self.ctx.log.append(
                    {
                        "timestamp": datetime.utcnow().isoformat(),
                        "agent": self.agent_name,
                        "message": f"Journal sectionwise: '{name}' {why}",
                    }
                )

            # §2.1.5: validate BEFORE the section joins the manuscript.
            body = self._revise_until_valid(
                name=name,
                body=body,
                allowed=allowed,
                entries=entries,
                abstract=False,
            )
            sections_tex.append(body)
            m = re.search(r"SUMMARY:\s*(.+)", resp)
            summaries.append(
                f"{name}: {m.group(1).strip()[:200]}" if m else name
            )
            self.ctx.log.append({
                "timestamp": datetime.utcnow().isoformat(),
                "agent": self.agent_name,
                "message": (
                    f"Journal sectionwise: '{name}' written "
                    f"(~{len(body.split())} words)"
                ),
            })

        bib_task = (
            "## TASK (bibliography only)\n"
            "Output ONLY a bibtex code block containing every entry "
            "cited in a manuscript about this study, keyed to the "
            "literature context paperIds."
        )
        bib_resp = self._call_llm_recovering(
            prompt_layout.compose_blocks(base_context, bib_task),
            max_tokens=12000,
        )
        bibtex = self._extract_bibtex(bib_resp) or fallback_bibtex

        synthetic = (
            front.strip()
            + "\n\\maketitle\n\n"
            + "\n\n".join(sections_tex)
            + "\n\n\\end{document}\n"
        )
        return synthetic, bibtex

    # ------------------------------------------------------------------
    # Template reassembly (v2 preamble protection)
    # ------------------------------------------------------------------

    @staticmethod
    def _extract_braced_arg(latex: str, command: str) -> str | None:
        """Extract the braced argument of a LaTeX command, handling nested braces.

        Example: ``_extract_braced_arg(text, r"\\title")`` on
        ``\\title{Predicting \\textbf{STEM} Achievement}`` returns
        ``Predicting \\textbf{STEM} Achievement``.
        """
        pattern = re.escape(command) + r"(?:\[[^\]]*\])?\s*\{"
        match = re.search(pattern, latex)
        if not match:
            return None
        start = match.end()
        depth = 1
        i = start
        while i < len(latex) and depth > 0:
            if latex[i] == "{":
                depth += 1
            elif latex[i] == "}":
                depth -= 1
            i += 1
        if depth != 0:
            return None
        return latex[start : i - 1]


    #: Formal names for the acknowledgments block. The template used to
    #: hardcode HSLS:09, which put a false provenance statement in every
    #: paper built on another dataset -- and because the block lives in
    #: the protected template region, the Writer could not fix it.
    DATASET_CITATIONS = {
        "hsls09_public": "High School Longitudinal Study of 2009 (HSLS:09) public-use",
        "els_2002": "Education Longitudinal Study of 2002 (ELS:2002) public-use",
        "did_els_hsls_panel": (
            "Education Longitudinal Study of 2002 (ELS:2002) and High School "
            "Longitudinal Study of 2009 (HSLS:09) public-use"
        ),
        "assistments_0910": "ASSISTments 2009-2010 skill-builder public",
    }

    def _author_line(self) -> str:
        """Author names for the journal byline.

        A7. The public template shipped
        ``\\authorsnames{EDM-ARS, AI\\_Name, Human\\_Author\\_Name}`` and
        those placeholder names printed, unfilled, in five compiled
        manuscripts. A placeholder in a byline reads to a reviewer as an
        unfinished draft.

        Names come from ``config['paper']['authors']`` when set. The
        default is EDM-ARS alone: the system genuinely is the author of
        what it produced, and a human who wants credit should have to say
        so rather than inherit a name from a template.
        """
        # getattr: reassembly is exercised on bare Writer instances built
        # with object.__new__, which carry no config. A byline helper must
        # not be the thing that breaks template reassembly.
        config = getattr(self, "config", None) or {}
        configured = (config.get("paper") or {}).get("authors")
        if isinstance(configured, str) and configured.strip():
            return configured.strip()
        if isinstance(configured, (list, tuple)):
            names = [str(a).strip() for a in configured if str(a).strip()]
            if names:
                return ", ".join(names)
        return "EDM-ARS"

    def _log_scaffolding(self, where: str, stats: dict[str, int]) -> None:
        """Record what was stripped, so cleaning is never silent."""
        removed = ", ".join(f"{k}={v}" for k, v in stats.items() if v)
        self.ctx.log.append({
            "timestamp": datetime.utcnow().isoformat(),
            "agent": self.agent_name,
            "message": f"Stripped writer scaffolding from {where}: {removed}",
        })

    def _dataset_citation(self) -> str:
        """Formal dataset name for the acknowledgments block.

        Falls back to the raw dataset identifier rather than to a default
        dataset name: an unfamiliar identifier in the acknowledgments is a
        visible prompt to add an entry, whereas defaulting to HSLS:09
        silently reintroduces the false-provenance bug this replaced.
        """
        name = getattr(getattr(self, "ctx", None), "dataset_name", "") or ""
        if dataset_texts.is_generated(name):
            texts = dataset_texts.texts_for_run(self.ctx)
            return texts.display_name or "the dataset"
        return self.DATASET_CITATIONS.get(name, name or "the study")

    def _reassemble_from_template(self, llm_latex: str, template: str) -> str:
        """Extract content from the LLM's LaTeX and insert it into the clean template.

        The LLM frequently corrupts the ACM preamble (e.g. dropping a backslash from
        ``\\renewcommand\\@copyrightpermission``).  By extracting only the *content*
        sections and substituting them into the pristine template, the preamble is
        guaranteed to remain intact.
        """
        # --- Title ---
        title = self._extract_braced_arg(llm_latex, r"\title") or "Untitled"

        # --- Running head (Phase 1e G7) ---
        # The old fallback cut the title at 47 characters and appended "...",
        # which is what every released paper printed as its running head. APA
        # asks for a short title of at most 50 characters of whole words, no
        # ellipsis. Use the Writer's own \shorttitle when it satisfies that,
        # else a deterministic whole-word truncation.
        from src.assembler import running_head as _running_head

        writer_short = (self._extract_braced_arg(llm_latex, r"\shorttitle") or "").strip()
        short_ok = (
            bool(writer_short)
            and len(writer_short) <= 50
            and "..." not in writer_short
            and "\u2026" not in writer_short
            and _running_head(writer_short) == writer_short
        )
        short_title = writer_short if short_ok else _running_head(title)

        # --- Abstract ---
        # Accept BOTH abstract forms. The prompt asks for the
        # \begin{abstract} environment, but apa7 (the journal template)
        # documents \abstract{...}, and the model follows the class it
        # can see. Matching only the environment produced a manuscript
        # with a literally empty \abstract{} that LSAR rejected outright
        # ("No abstract found"), costing the entire review (F-P5-EMPTY-ABSTRACT).
        abstract_match = re.search(
            r"\\begin\{abstract\}(.*?)\\end\{abstract\}", llm_latex, re.DOTALL
        )
        if abstract_match:
            abstract = abstract_match.group(1).strip()
        else:
            abstract = _extract_braced_arg(llm_latex, r"\abstract")

        # --- Keywords ---
        keywords = self._extract_braced_arg(llm_latex, r"\keywords") or ""

        # --- Body (between \maketitle and the first structural boundary) ---
        body_match = re.search(
            r"\\maketitle\s*(.*?)"
            r"(?=\\begin\{acks\}|\\appendix\b|\\bibliographystyle"
            r"|\\printbibliography|\\end\{document\})",
            llm_latex,
            re.DOTALL,
        )
        if body_match:
            body = body_match.group(1).strip()
        else:
            # No closing boundary anywhere. Either the model never opened
            # a body, or its response was CUT OFF at the token limit
            # before it could close one.
            #
            # This used to yield body = "" and no complaint. A run that
            # produced a full 69 KB manuscript, truncated mid-sentence at
            # the 16,000-token ceiling, shipped a 287-byte paper.tex
            # containing a title, a bibliography command and
            # \end{document} -- and the pipeline recorded it COMPLETED.
            # Keep whatever the model did write, and say what happened.
            tail = re.search(r"\\maketitle\s*(.*)", llm_latex, re.DOTALL)
            body = tail.group(1).strip() if tail else ""
            if body:
                self.ctx.log.append(
                    {
                        "timestamp": datetime.utcnow().isoformat(),
                        "agent": self.agent_name,
                        "message": (
                            "Writer response had no closing structural "
                            "boundary (no \\end{document}, \\bibliographystyle "
                            "or \\appendix) -- it was almost certainly cut off "
                            f"at the token limit. Recovered {len(body)} "
                            "characters of body rather than emitting an empty "
                            "paper. RAISE per_stage_max_tokens.writer."
                        ),
                    }
                )
                self.ctx.errors.append(
                    "Writer response was truncated at the token limit; the "
                    "manuscript body was recovered from an unterminated "
                    "document and may end mid-sentence."
                )
        # A7: last line of defence. The sectionwise path sanitises each
        # section, but the single-shot path lands here directly, and a
        # fence or SUMMARY: note in the compiled PDF is indistinguishable
        # to a reviewer from a paper that was never finished.
        body, body_stats = strip_scaffolding(body)
        if any(body_stats.values()):
            self._log_scaffolding("assembled body", body_stats)

        # --- Appendix (optional) ---
        appendix = ""
        appendix_match = re.search(
            r"(\\appendix\b.*?)(?=\\end\{document\})", llm_latex, re.DOTALL
        )
        if appendix_match:
            appendix = appendix_match.group(1).strip()

        # --- Substitute into clean template ---
        result = template
        result = result.replace("%%PLACEHOLDER:TITLE%%", title)
        result = result.replace("%%PLACEHOLDER:SHORTTITLE%%", short_title)
        result = result.replace("%%PLACEHOLDER:ABSTRACT%%", abstract)
        result = result.replace("%%PLACEHOLDER:KEYWORDS%%", keywords)
        result = result.replace("%%PLACEHOLDER:PAPER_BODY%%", body)
        result = result.replace(
            "%%PLACEHOLDER:DATASET_CITATION%%", self._dataset_citation()
        )
        result = result.replace("%%PLACEHOLDER:AUTHORS%%", self._author_line())
        result = result.replace("%%PLACEHOLDER:APPENDIX%%", appendix)

        return result

    # ------------------------------------------------------------------
    # Template loading
    # ------------------------------------------------------------------

    def _resolve_writing_style(self) -> tuple[str, Any]:
        """Return ``("journal"|"conference", profile-or-None)`` for this run.

        ONE answer per run, derived in one place:

        * `writer.venue` names a profile -> that profile's style wins. A
          conflicting `writer.venue_format` is logged, not obeyed: the profile
          is the richer statement (it also carries the section plan, the
          length target and the LSAR venue).
        * no profile -> `writer.venue_format`, defaulting to conference, which
          is the pre-profile behaviour an old config expects.

        The review gate's venue is NOT consulted. That fallback is what made
        every journal run compile acmart.
        """
        from src.venues import resolve_venue

        profile = resolve_venue(self.config)
        explicit = (self.config.get("writer") or {}).get("venue_format")
        if profile is not None:
            style = "journal" if profile.style == "journal" else "conference"
            if explicit and explicit != style:
                self.ctx.log.append(
                    {
                        "timestamp": datetime.utcnow().isoformat(),
                        "agent": self.agent_name,
                        "message": (
                            f"writer.venue_format={explicit!r} conflicts with "
                            f"venue profile {profile.name} ({profile.style}); "
                            "the profile wins"
                        ),
                    }
                )
            return style, profile
        return ("journal" if explicit == "journal" else "conference"), None

    def _template_for_style(self, style: str, profile: Any = None) -> str:
        """Load the template the requested style needs, and prove it matches.

        Raises `TemplateStyleError` when a journal run cannot load a journal
        template or the file it loaded is an ACM one. Failing here costs a
        run; shipping an ACM paper to a journal venue costs the result's
        meaning.
        """
        return self._load_template(
            version="journal" if style == "journal" else "v2", profile=profile
        )

    def _template_text_for_run(
        self, venue_format: str, venue_profile: Any = None
    ) -> str:
        """Return the template text for the run, substituted for generated runs."""
        return dataset_texts.substitute(
            "template:journal" if venue_format == "journal" else "template:conference",
            self._template_for_style(venue_format, venue_profile),
            getattr(self.ctx, "dataset_name", None),
        )

    def _load_template(self, version: str = "v1", profile: Any = None) -> str:
        """Load the LaTeX paper template.

        Args:
            version: ``"v1"`` for the original placeholder template,
                     ``"v2"`` for the outline-first single-body template,
                     ``"journal"`` for the APA 7 manuscript template.
            profile: the venue profile, whose ``template`` is used when the
                     config names no path for this style.

        Each style reads ITS OWN config key. ``"journal"`` used to read
        ``paper_template_v2`` -- the acmart file -- so a run that set that key
        produced an ACM preamble while asking for a journal manuscript.
        """
        if version == "journal":
            key = "paper_template_journal"
            default_path = "templates/paper_template_journal.tex"
        elif version == "v2":
            key = "paper_template_v2"
            default_path = "templates/paper_template_v2.tex"
        else:
            key = "paper_template"
            default_path = "templates/paper_template.tex"
        # Try config-specified path first (relative to cwd / project root)
        template_path = (self.config.get("paths") or {}).get(key) or (
            getattr(profile, "template", None) or default_path
        )
        # If relative, resolve from project root (two levels up from this file)
        if not os.path.isabs(template_path):
            project_root = os.path.dirname(
                os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            )
            abs_path = os.path.join(project_root, template_path)
            if os.path.exists(abs_path):
                template_path = abs_path
        try:
            with open(template_path, encoding="utf-8") as f:
                text = f.read()
        except OSError:
            # F-A4-V1-TEMPLATE-MISSING (Phase A attempt 3): the repo ships
            # only paper_template_v2.tex; the v1 fallback path handed the
            # LLM a minimal stub, which produced a paper with a corrupted
            # preamble and NO bibliography. Fall back to the v2 template
            # text (correct preamble + \bibliography lines for the LLM to
            # mirror) before resorting to the stub.
            if version == "v1":
                v2_path = "templates/paper_template_v2.tex"
                if not os.path.isabs(v2_path):
                    project_root = os.path.dirname(
                        os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
                    )
                    v2_abs = os.path.join(project_root, v2_path)
                else:
                    v2_abs = v2_path
                try:
                    with open(v2_abs, encoding="utf-8") as f:
                        self.ctx.log.append(
                            {
                                "timestamp": datetime.utcnow().isoformat(),
                                "agent": self.agent_name,
                                "message": (
                                    f"v1 template missing at {template_path}; "
                                    "using v2 template text as reference."
                                ),
                            }
                        )
                        return f.read()
                except OSError:
                    pass
            if version == "journal":
                # No ACM stub, no conference template, no silent downgrade.
                raise TemplateStyleError(
                    f"journal template not found at {template_path}; refusing "
                    "to write a journal manuscript on the ACM conference "
                    "template (set paths.paper_template_journal)"
                )
            self.ctx.log.append(
                {
                    "timestamp": datetime.utcnow().isoformat(),
                    "agent": self.agent_name,
                    "message": f"Could not load paper template from {template_path}; using minimal stub.",
                }
            )
            return _MINIMAL_STUB_TEX

        if version == "journal":
            self._assert_journal_template(text, template_path)
        return text

    def _assert_journal_template(self, text: str, template_path: str) -> None:
        """A journal template must be apa7 and must not be an ACM one."""
        preamble = text.split(r"\begin{document}", 1)[0]
        match = re.search(r"\\documentclass(?:\[[^\]]*\])?\{([^}]+)\}", preamble)
        if match is None:
            raise TemplateStyleError(
                f"{template_path}: no \\documentclass in the preamble"
            )
        klass = match.group(1).strip()
        if "acmart" in klass or "acm" in klass.lower():
            raise TemplateStyleError(
                f"{template_path}: journal run loaded an ACM class "
                f"(\\documentclass{{{klass}}}); refusing to compile acmart "
                "for a journal venue"
            )
        if klass != "apa7":
            raise TemplateStyleError(
                f"{template_path}: a journal venue needs the apa7 class, "
                f"got \\documentclass{{{klass}}}"
            )

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------

    @staticmethod
    def _validate_template_structure(latex: str, style: str = "conference") -> list[str]:
        """Check that the structural elements the STYLE needs are intact.

        Conference (``style="conference"``) keeps the original acmart
        checklist. Journal manuscripts are checked against the apa7 template's
        own markers instead -- before this, every journal manuscript produced
        a page of "Missing \\documentclass[sigconf]{acmart}" warnings and no
        journal structure check at all.

        Returns a list of warning strings (non-fatal; logged but not raised).
        """
        warnings: list[str] = []
        if style == "journal":
            if r"\documentclass" not in latex or "apa7" not in latex.split(
                r"\begin{document}", 1
            )[0]:
                warnings.append("Journal manuscript is not typeset with the apa7 class")
            if r"\begin{document}" not in latex:
                warnings.append("Missing \\begin{document}")
            if r"\begin{abstract}" not in latex and r"\abstract{" not in latex:
                warnings.append("Missing an abstract")
            if r"\maketitle" not in latex:
                warnings.append("Missing \\maketitle")
            if "EDM-ARS" not in latex:
                warnings.append(
                    "Fixed author block appears to have been removed or modified"
                )
            return warnings

        if r"\documentclass[sigconf]{acmart}" not in latex:
            warnings.append("Missing or modified \\documentclass[sigconf]{acmart}")
        if r"\begin{document}" not in latex:
            warnings.append("Missing \\begin{document}")
        if r"\begin{abstract}" not in latex:
            warnings.append("Missing \\begin{abstract}")
        if r"\maketitle" not in latex:
            warnings.append("Missing \\maketitle")

        # Abstract must come before \maketitle (ACM acmart requirement)
        if r"\begin{abstract}" in latex and r"\maketitle" in latex:
            abstract_pos = latex.index(r"\begin{abstract}")
            maketitle_pos = latex.index(r"\maketitle")
            if abstract_pos > maketitle_pos:
                warnings.append(
                    r"\begin{abstract} appears after \maketitle — will cause compile error"
                )

        # \begin{abstract} must be inside \begin{document}
        if r"\begin{document}" in latex and r"\begin{abstract}" in latex:
            doc_pos = latex.index(r"\begin{document}")
            abstract_pos = latex.index(r"\begin{abstract}")
            if abstract_pos < doc_pos:
                warnings.append(
                    r"\begin{abstract} is before \begin{document} — will cause compile error"
                )

        if r"\begin{acks}" not in latex:
            warnings.append("Missing \\begin{acks} environment (required by acmart)")
        if r"\bibliographystyle{ACM-Reference-Format}" not in latex:
            warnings.append("Missing \\bibliographystyle{ACM-Reference-Format}")
        # The invariant is that EDM-ARS remains credited as an author, not
        # that any particular person is named. The human and AI author
        # entries are placeholders a user of this repository fills in, so
        # asserting on their literal text would flag every customised
        # template as tampered with.
        if "EDM-ARS" not in latex:
            warnings.append("Fixed author block appears to have been removed or modified")

        # AI-generated paper disclaimer and copyright suppression
        if r"\setcopyright{none}" not in latex:
            warnings.append("Missing \\setcopyright{none} — ACM copyright text will appear")
        if r"\settopmatter{printacmref=false}" not in latex:
            warnings.append(
                "Missing \\settopmatter{printacmref=false} — "
                "'ACM Reference Format:' block will appear"
            )
        if "AI-Generated Research Paper" not in latex:
            warnings.append(
                "AI-generated paper disclaimer was removed or modified"
            )
        if "Anonymous Conference" not in latex:
            warnings.append(
                "\\acmConference was modified — must remain 'Anonymous Conference'"
            )

        # Check for unfilled placeholders
        remaining = re.findall(r"%%PLACEHOLDER:\w+%%", latex)
        if remaining:
            warnings.append(f"Unfilled placeholders remain: {remaining}")

        # Check tabular column count consistency
        warnings.extend(_check_tabular_column_counts(latex))

        # Check for \declaration{...} antipattern (declaration must be inside braces)
        declaration_antipatterns = re.findall(
            r"\\(small|footnotesize|large|Large|LARGE|normalsize|itshape|bfseries|ttfamily)\{",
            latex,
        )
        if declaration_antipatterns:
            warnings.append(
                f"Font/size declaration(s) used as commands (must be inside braces, not before them): "
                f"{declaration_antipatterns}. "
                r"Use {\small text} not \small{text}."
            )

        # Check for loose table footnotes placed after \end{table} instead of inside threeparttable
        loose_note = re.search(
            r"\\end\{table\}.*?\\noindent\s*\{?\\(small|footnotesize)",
            latex,
            re.DOTALL,
        )
        if loose_note:
            warnings.append(
                r"Loose table footnote detected after \end{table}. "
                "Use threeparttable with \\begin{tablenotes} inside the float instead — "
                "loose notes separate from the table when it floats."
            )

        # Check that every \ref{fig:xxx} has a matching \label{fig:xxx}
        warnings.extend(_check_figure_ref_label_pairs(latex))

        # Check for wide tables (5+ columns) missing \resizebox
        warnings.extend(_check_wide_table_resizebox(latex))

        return warnings

    # ------------------------------------------------------------------
    # BibTeX generation
    # ------------------------------------------------------------------

    @staticmethod
    def _written_literature_context(literature_context: dict | None) -> dict | None:
        """The literature context as the Writer's prompt renders it (N13 Part 4).

        filter_report and each paper's seed_id are left out: their
        canon_selection and injected_seeds name works by bare id that the
        retrieved pool may not hold, and the Writer cited such works in round
        1's ho_pred and round 2's ho_psy_efficacy and psy_els. Both stay in
        every run record (literature_context_expanded.json) and in every other
        agent's prompt; only the Writer's prompt view drops them.
        """
        if not literature_context:
            return literature_context
        rendered = {
            key: value
            for key, value in literature_context.items()
            if key != "filter_report"
        }
        papers = rendered.get("papers")
        if papers:
            rendered["papers"] = [
                {key: value for key, value in paper.items() if key != "seed_id"}
                for paper in papers
            ]
        return rendered

    @staticmethod
    def _bib_reconciliation_message(cite_stats: dict) -> str:
        """The "Bib reconciliation" log line (round twelve Part 2).

        Each count is under its own name: the invented keys found (by name),
        the citations removed, the sentences deleted and the sentences
        deferred. The old line printed the removed-citation count as "invented
        keys stripped": round 2's psy_els deferred the sentence that kept three
        invented keys, so the record read "0 invented keys stripped".
        """
        invented = list(cite_stats.get("invented_keys") or [])
        message = (
            "Bib reconciliation: "
            f"{cite_stats.get('cited', 0)} keys cited, "
            f"{cite_stats.get('bib_entries', 0)} bib entries, "
            f"{cite_stats.get('backfilled', 0)} back-filled, "
            f"invented keys found {len(invented)}"
        )
        if invented:
            message += " (" + ", ".join(invented) + ")"
        message += (
            f", citations removed {cite_stats.get('stripped', 0)}, "
            f"sentences deleted {cite_stats.get('sentences_deleted', 0)}, "
            f"sentences deferred {cite_stats.get('sentences_deferred', 0)}"
        )
        if cite_stats.get("skipped"):
            message += " (" + str(cite_stats["skipped"]) + ")"
        return message

    @staticmethod
    def _sanitize_paper_ids(literature_context: dict | None) -> dict | None:
        """Replace colons in paper IDs with underscores for BibTeX key compatibility."""
        if not literature_context:
            return literature_context
        papers = literature_context.get("papers")
        if not papers:
            return literature_context
        sanitized = []
        for p in papers:
            pid = p.get("paperId", "")
            if ":" in pid:
                sanitized.append({**p, "paperId": pid.replace(":", "_")})
            else:
                sanitized.append(p)
        return {**literature_context, "papers": sanitized}

    def _citation_key_block(self, literature_context: dict | None) -> str:
        """Arc P3 prompt block: the only citation keys the model may use.

        Reads the venue target from the mined anchor norms so the writer
        is told how deep the reference list must be for THIS venue
        (EDM ~34, JEDM ~62, JLA ~65 by anchor median).
        """
        papers = (literature_context or {}).get("papers") or []
        if not papers:
            return ""
        # The manuscript's venue, not the gate's: a journal paper needs the
        # journal's reference depth even when the gate is configured elsewhere.
        venue, _profile = resolve_gate_venue(self.config)
        try:
            target = venue_citation_target(venue)
        except Exception:
            target = None
        return format_citation_key_block(papers, target=target)

    def _write_numbers_tex(self, data_report: dict | None, results: dict | None) -> str:
        """Emit numbers.tex and return the prompt block that names its macros.

        A failure here must not cost the run a paper, so it degrades to an
        empty block; but the failure IS recorded, because a paper written
        without a verified-numbers block is a paper whose numbers nobody
        generated.
        """
        # The fix trial (2026-11-10): this cycle's notes replace an earlier
        # cycle's before anything below can fail, so a section's table never
        # carries notes that were built from another cycle's artifacts.
        self._position_notes = {}
        self._describes = {}
        self._unrecorded_block = ""
        # Phase 1j batch 34: and this cycle's list of shown keys.
        self._agent_entries = None
        try:
            from src.numbers import (
                check_macro_usage,
                inventory,
                primary_result_keys,
                render_macros,
                verified_numbers_block,
            )

            # Phase 1f H13: the keys the locked spec names as the primary
            # analysis's results are never cut by the macro cap, so the Writer
            # can cite the estimate the abstract must lead with.
            spec = (
                getattr(self.ctx, "research_spec", None)
                or getattr(self.ctx, "locked_research_spec", None)
                or {}
            )
            entries = inventory(
                results, data_report, required_keys=primary_result_keys(spec)
            )
            path = os.path.join(self.ctx.output_dir, "numbers.tex")
            with open(path, "w", encoding="utf-8") as fh:
                fh.write(render_macros(entries))
            self.ctx.log.append(
                {
                    "timestamp": datetime.utcnow().isoformat(),
                    "agent": self.agent_name,
                    "message": (
                        f"Generated numbers.tex with {len(entries)} macro(s) "
                        "from results.json/data_report.json"
                    ),
                }
            )
            self._numbers_entries = entries  # kept for the post-run check
            # Phase 1j batch 34: when the analysis engine supplied the
            # estimates, the keys of the records its population supersedes
            # (src/results_view.py) leave the tables the Writer is shown and
            # the list a section is validated against; numbers.tex, the fact
            # sheet and the notes are built from the full list, as before.
            self._agent_entries = agent_key_entries(entries, results)
            # Phase 1j WP3: the typed fact sheet (role, population, unit,
            # label per key) and the sentence families code writes from it.
            # The fix trial (2026-11-10, class B): which record and which grid
            # point a value belongs to, computed from the artifacts. The notes
            # are built from the whole list, so a section's shorter table
            # carries the same notes. position_notes.json says what this
            # cycle's Writer was shown, an empty record included.
            notes_error = ""
            try:
                from src.fact_position import position_notes

                self._position_notes = position_notes(entries, results, data_report)
                from src.fact_position import describes_overrides

                self._describes = describes_overrides(entries, results, data_report)
            except Exception as exc:  # noqa: BLE001 - the numbers block still stands
                self._position_notes = {}
                self._describes = {}
                notes_error = str(exc)
                self.ctx.errors.append(
                    "Writer could not build the position notes: " + notes_error
                )
            # Phase 1j batch 34: the notes as the Writer is shown them (and
            # as position_notes.json records them): no clause pointing to a
            # key the engine's population supersedes.
            self._position_notes = agent_position_notes(self._position_notes, results)
            try:
                from src.fact_position import write_position_notes

                write_position_notes(
                    self.ctx.output_dir, self._position_notes, error=notes_error
                )
            except Exception as exc:  # noqa: BLE001 - the record is advisory
                self.ctx.errors.append(
                    "Writer could not write position_notes.json: " + str(exc)
                )
            block = verified_numbers_block(
                self._agent_entries, notes=self._position_notes, describes=self._describes
            )
            try:
                from src.fact_sheet import (
                    code_sentences,
                    code_sentences_block,
                    facts_from_entries,
                    write_fact_sheet,
                )

                write_fact_sheet(self.ctx.output_dir, facts_from_entries(entries))
                # The fix trial (2026-11-14): the file the falsifier reads says
                # for each key what this Writer's key table says it describes.
                try:
                    from src.fact_sheet import fact_sheet_populations_from_key_table

                    fact_sheet_populations_from_key_table(
                        self.ctx.output_dir, dict(getattr(self, "_describes", None) or {})
                    )
                except Exception as exc:  # noqa: BLE001 - the file as written still stands
                    self.ctx.errors.append(
                        "Writer could not align the fact sheet with the key table: " + str(exc)
                    )
                outcome = spec.get("outcome") if isinstance(spec, dict) else None
                definition = str(outcome.get("definition") or "") if isinstance(outcome, dict) else ""
                # Phase 1j batch 32: how the code placed a clause, or why it
                # left one out, goes to the record's "notes" and never into the
                # sentences the Writer is shown.
                sentence_notes: dict = {}
                sentences = code_sentences(
                    results or {}, data_report or {}, entries, definition, notes=sentence_notes
                )
                self._code_sentences = sentences
                with open(
                    os.path.join(self.ctx.output_dir, "code_sentences.json"), "w", encoding="utf-8"
                ) as fh:
                    json.dump(
                        {"schema": "phase1j-code-sentences/1", "sentences": sentences, "notes": sentence_notes},
                        fh,
                        indent=2,
                    )
                fixed = code_sentences_block(sentences)
                if fixed:
                    block = block + "\n\n" + fixed
            except Exception as exc:  # noqa: BLE001 - the numbers block still stands
                self.ctx.errors.append("Writer could not build the fact sheet: " + str(exc))
            # The fix trial (2026-11-13, class B): the analyses the spec plans
            # and the results hold no estimate for, said after the key table
            # (src/unrecorded_analyses.py). unrecorded_analyses.json says what
            # this cycle's Writer was shown, an empty record included.
            try:
                from src.unrecorded_analyses import (
                    unrecorded_analyses,
                    unrecorded_analyses_block,
                    write_unrecorded_analyses,
                )

                unrecorded = unrecorded_analyses(spec, results, data_report)
                self._unrecorded_block = unrecorded_analyses_block(unrecorded)
                write_unrecorded_analyses(
                    self.ctx.output_dir, unrecorded, block=self._unrecorded_block
                )
                if self._unrecorded_block:
                    block = block + "\n\n" + self._unrecorded_block
            except Exception as exc:  # noqa: BLE001 - the numbers block still stands
                self._unrecorded_block = ""
                self.ctx.errors.append(
                    "Writer could not list the analyses without a record: " + str(exc)
                )
                # No block was shown: the record says so, and why.
                try:
                    from src.unrecorded_analyses import (
                        empty_record,
                        write_unrecorded_analyses,
                    )

                    write_unrecorded_analyses(
                        self.ctx.output_dir, empty_record(), block="", error=str(exc)
                    )
                except Exception:  # noqa: BLE001 - the record is advisory
                    pass
            return block
        except Exception as exc:  # noqa: BLE001 - never lose the paper
            self.ctx.errors.append(
                f"Writer could not generate numbers.tex: {exc}. Every numeral "
                "in this manuscript was typed by the model and is unverified."
            )
            # No table was built, so no note was shown: say so in the record.
            try:
                from src.fact_position import write_position_notes

                write_position_notes(
                    self.ctx.output_dir, {}, error="numbers.tex was not generated"
                )
            except Exception:  # noqa: BLE001 - the record is advisory
                pass
            return ""

    def _write_figure_sidecars(
        self, results: dict | None, data_report: dict | None = None
    ) -> list[dict]:
        """Write fig_<stem>.json for every available figure (section 2.3).

        The sidecar records the model, estimand, binning, plotted values, n
        and threshold. Captions are generated from it, so a figure can only be
        described as what it is. The Analyst records the metadata; when it did
        not, the sidecar says so (recorded: false) and the prompt forbids
        model-specific claims about that figure.
        """
        try:
            from src.figure_contract import build_sidecars, write_sidecars

            figures = self._available_figures(results)
            sidecars = build_sidecars(
                self.ctx.output_dir,
                results,
                data_report or self.ctx.data_report,
                figures=figures,
            )
            written = write_sidecars(self.ctx.output_dir, sidecars)
            self.ctx.log.append(
                {
                    "timestamp": datetime.utcnow().isoformat(),
                    "agent": self.agent_name,
                    "message": (
                        f"Generated {len(written)} figure sidecar(s) under "
                        "fig_<name>.json"
                    ),
                }
            )
            self._figure_sidecars = written
            return written
        except Exception as exc:  # noqa: BLE001 - never lose the paper
            self.ctx.errors.append(
                f"Writer could not generate figure sidecars: {exc}. Figure "
                "captions will be described without artifact metadata."
            )
            return []

    def _display_plan_block(
        self,
        spec: dict | None,
        results: dict | None,
    ) -> str:
        """Phase 1e section 3.1: the display plan the Writer must cite.

        Every required display has a stable id; the Writer cites it and puts
        the placeholder line where the float is first mentioned, and writes no
        figure/table environment itself (the deterministic assembler owns
        floats and APA captions).
        """
        displays = []
        if isinstance(spec, dict):
            displays = spec.get("required_displays") or []
        if not isinstance(displays, list) or not displays:
            return ""
        # Batch 49 (49.1) & Batch 73: a display the build path will not build
        # (including contract_not_estimable) is not listed, so the Writer neither
        # cites nor counts it.
        unbuilt = _unbuilt_display_ids(spec, results=results)
        lines = [
            "## REQUIRED DISPLAYS (Phase 1e section 3.1)",
            "Each display below is REQUIRED. Cite each one in exactly one sentence",
            "with Figure~\\ref{fig:<id>} or Table~\\ref{tab:<id>}, then put the",
            "placeholder line [[FIGURE:<id>]] or [[TABLE:<id>]] on its own line",
            "immediately after the paragraph where it is first mentioned. Do not",
            "write figure/table environments, \\includegraphics, \\caption or",
            "display \\label commands, and do not invent ids.",
        ]
        for item in displays:
            if not isinstance(item, dict):
                continue
            identifier = str(item.get("id"))
            if identifier in unbuilt:
                continue
            kind = str(item.get("kind"))
            title = str(item.get("title") or "")
            required = bool(item.get("required", True))
            marker = "required" if required else "optional appendix"
            lines.append(
                "- id=" + identifier + " kind=" + kind + " (" + marker + ") title=" + repr(title)
            )
        return "\n".join(lines) + "\n"

    def _build_writer_contract(
        self,
        results: dict | None,
        data_report: dict | None,
        figures: list[dict] | None,
        numbers_block: str,
        spec: dict | None = None,
    ) -> dict:
        """One contract for models, figures, tables and canonical keys."""
        try:
            from src.writer_contract import writer_contract

            contract = writer_contract(
                self.ctx,
                results,
                tables=getattr(self, "_generated_tables", None),
                figures=figures,
                numbers=numbers_block,
                data_report=data_report,
                spec=spec,
            )
            display_block = self._display_plan_block(spec, results)
            if display_block:
                blocks = list(contract.get("blocks") or [])
                blocks.append(display_block)
                contract["blocks"] = blocks
                contract["combined"] = "\n\n".join(blocks)
                contract["display_plan"] = display_block
            self._writer_contract = contract
            self.ctx.log.append(
                {
                    "timestamp": datetime.utcnow().isoformat(),
                    "agent": self.agent_name,
                    "message": (
                        "Writer contract built: "
                        f"models={len(contract.get('allowed_model_names') or [])}, "
                        f"figures={len(contract.get('figure_sidecars') or [])}, "
                        f"tables={len(contract.get('tables_contract') or {})}"
                    ),
                }
            )
            return contract
        except Exception as exc:  # noqa: BLE001 - never lose the paper
            self.ctx.errors.append(
                f"Writer could not build the model/table/figure contract: {exc}. "
                "The manuscript may describe models and tables without the "
                "single-source-of-truth contract."
            )
            return {}

    def _post_validate_contract(self, paper_tex: str) -> dict:
        """Hold the finished manuscript against the contract (section 2.3).

        Records every finding to writer_contract_findings.json and ctx.log; a
        critical violation is also an error, because it is a fact about the
        manuscript (the release decision can fail closed on it). Never raises.
        """
        contract = getattr(self, "_writer_contract", None)
        if not isinstance(contract, dict) or not contract:
            return {}
        try:
            from src.writer_contract import post_validate, write_findings

            report = post_validate(paper_tex, contract)
            write_findings(self.ctx.output_dir, report)
            for finding in report.get("findings") or []:
                self.ctx.log.append(
                    {
                        "timestamp": datetime.utcnow().isoformat(),
                        "agent": self.agent_name,
                        "message": (
                            "Writer contract finding ["
                            + str(finding.get("code"))
                            + "]: "
                            + str(finding.get("message"))
                        ),
                    }
                )
            critical = [
                finding
                for finding in (report.get("findings") or [])
                if str(finding.get("severity")) == "critical"
            ]
            if critical:
                codes = sorted({str(finding.get("code")) for finding in critical})
                self.ctx.errors.append(
                    "Writer contract: "
                    + str(len(critical))
                    + " critical violation(s): "
                    + ", ".join(codes)
                )
            return report
        except Exception as exc:  # noqa: BLE001 - never lose the paper
            self.ctx.errors.append(f"Writer contract post-validation failed: {exc}")
            return {}

    def _write_generated_tables(
        self, results: dict | None, data_report: dict | None = None
    ) -> str:
        """Write tables/*.tex from the artifacts and return the prompt block.

        A cell typed by the Writer is checked against nothing; a cell in a
        generated table was produced by the same code path that produced
        results.json. Degrades to an empty block, recording why.
        """
        try:
            from src.tables import tables_block, write_tables

            tables = write_tables(
                results, self.ctx.output_dir, data_report=data_report
            )
            self._generated_tables = tables
            self.ctx.log.append(
                {
                    "timestamp": datetime.utcnow().isoformat(),
                    "agent": self.agent_name,
                    "message": (
                        "Generated "
                        + (", ".join(t.name for t in tables) if tables else "no tables")
                        + " under tables/"
                    ),
                }
            )
            return tables_block(tables)
        except Exception as exc:  # noqa: BLE001 - never lose the paper
            self.ctx.errors.append(
                f"Writer could not generate tables from the artifacts: {exc}. "
                "Any table in this manuscript was typed by the model."
            )
            return ""

    def report_macro_usage(self, paper_tex: str) -> dict[str, Any]:
        """Reconcile the finished manuscript's macros against numbers.tex."""
        from src.numbers import check_macro_usage

        entries = getattr(self, "_numbers_entries", [])
        usage = check_macro_usage(paper_tex, entries)
        if usage["unknown"]:
            self.ctx.errors.append(
                "Manuscript uses macro(s) numbers.tex never defines: "
                + ", ".join(usage["unknown"][:10])
            )
        self.ctx.log.append(
            {
                "timestamp": datetime.utcnow().isoformat(),
                "agent": self.agent_name,
                "message": (
                    f"numbers.tex reconciliation: {usage['defined']} defined, "
                    f"{usage['used']} used, {len(usage['unknown'])} unknown, "
                    f"{len(usage['unused'])} unused"
                ),
            }
        )
        return usage

    def _build_bibtex(self, literature_context: dict | None) -> str:
        """
        Generate BibTeX entries from S2 literature_context.papers.

        Delegates to the deterministic builder in ``src.citations`` so the
        Writer, the reconciler and the review gate can never disagree
        about entry formatting. Falls back to a placeholder comment if
        papers is empty or None.
        """
        if not literature_context:
            return _S2_FAILURE_BIB_COMMENT
        return build_bibtex(literature_context.get("papers") or [])

    def _build_quality_repair_prompt(
        self, paper_tex: str, quality_report: LatexQualityReport
    ) -> str:
        """Build a repair prompt listing all quality issues found in the generated LaTeX."""
        issues_str = "\n".join(
            f"  - {w}" for w in quality_report.to_warning_strings()
        )
        return (
            "The LaTeX paper you generated has quality issues that must be fixed:\n\n"
            f"{issues_str}\n\n"
            "## Required Fixes\n"
            "1. Replace every `(not shown)` phrase with the actual result value from the pipeline data.\n"
            "2. Replace every `[Insert ...]` placeholder with real content.\n"
            "3. Remove all `TODO` and `FIXME` markers.\n"
            "4. Replace every `%%PLACEHOLDER:X%%` with the appropriate content.\n"
            "5. Replace `[Author, Year]` citation placeholders with `\\cite{paperId}` if papers "
            "are available, otherwise remove the placeholder.\n\n"
            "Output the COMPLETE corrected paper in a ```latex code block. "
            "If you also have updated BibTeX, output it in a ```bibtex code block. "
            "Do NOT introduce any new placeholder phrases.\n\n"
            "## Original Paper\n"
            f"```latex\n{paper_tex}\n```"
        )

    # ------------------------------------------------------------------
    # Message builders
    # ------------------------------------------------------------------

    def _obligation_block(
        self,
        review_report: dict | None,
        results_object: dict | None = None,
        data_report: dict | None = None,
    ) -> str:
        """Critic findings addressed to the Writer, as instructions.

        See :mod:`src.obligations`. These were deleted by the Critic's own
        validator before the report was ever saved -- 41 of them across 19
        archived runs -- so the Writer has never been told about a single
        one.
        """
        from src.obligations import render_for_writer, writer_obligations

        try:
            # Phase 1j batch 34: an obligation that asks for a figure the
            # engine's population supersedes is not addressed to the Writer,
            # and such a figure is masked in the others' text.
            return render_for_writer(writer_obligations(review_report, results_object, data_report))
        except Exception:  # noqa: BLE001 - never lose a paper over a prompt block
            return ""

    #: Images in the output dir that are not analysis figures.
    _NON_FIGURE_PREFIXES: tuple[str, ...] = ("lsar_", "_tmp", "thumb_", "paper")

    def _available_figures(self, results_object: dict | None) -> list[str]:
        """Figures the paper may embed: the claimed list UNION the disk.

        ``results_object["figures_generated"]`` alone was the source here,
        and it is a claim, not an observation. A causal run produced
        ``love_plot.png``, ``propensity_overlap.png`` and
        ``cate_distribution.png``; its revision cycle then re-ran the
        analysis and returned ``figures_generated: []``. The Writer was
        told the run had no figures and wrote a paper with none, while
        all three sat in the output directory -- including the balance
        plot its own checklist required. Enumerating the directory is
        cheap and cannot be wrong about what exists.

        The Analyst now reconciles the same two sources
        (``_verify_figures_on_disk``); this is the backstop for the case
        where results.json was restored from a checkpoint written before
        that ran.
        """
        not_est_stems: set[str] = set()
        if isinstance(results_object, dict):
            try:
                from src.itr_contract import contract_not_estimable

                not_est_stems = {str(k) for k in contract_not_estimable(results_object)}
            except Exception:  # noqa: BLE001
                not_est_stems = set()
            if _has_untruncated_small_love_plot(results_object):
                spec_obj = getattr(getattr(self, "ctx", None), "research_spec", None)
                req_disps = spec_obj.get("required_displays") if isinstance(spec_obj, dict) else None
                is_req = any(
                    isinstance(d, dict)
                    and str(d.get("id") or "") == "cau_fig_a1_love_full"
                    and bool(d.get("required", True))
                    for d in (req_disps if isinstance(req_disps, list) else ())
                )
                if not is_req:
                    not_est_stems.add("cau_fig_a1_love_full")
        claimed = (results_object or {}).get("figures_generated") or []
        figures = [
            f
            for f in claimed
            if isinstance(f, str)
            and os.path.splitext(os.path.basename(f))[0] not in not_est_stems
        ]
        seen = {os.path.basename(f) for f in figures}
        try:
            on_disk = sorted(
                f
                for f in os.listdir(self.ctx.output_dir)
                if f.lower().endswith((".png", ".pdf", ".jpg", ".jpeg"))
                and not f.startswith(self._NON_FIGURE_PREFIXES)
                and os.path.splitext(os.path.basename(f))[0] not in not_est_stems
            )
        except OSError:
            return figures
        figures.extend(f for f in on_disk if f not in seen)
        return figures

    #: The Writer's run-shared blocks, in the fixed T1 order (plan section
    #: 8.2): spec, compact results view, data report, literature, citation
    #: keys, critique, obligations, outline, figures, template, then the
    #: generation task. Every call of one Writer invocation sends exactly
    #: these bytes, in this order, before any per-call block; the journal path
    #: then appends the draft so far, the per-section number subset and the
    #: section brief (src/prompt_layout.py, _run_journal_sectionwise).
    SHARED_HEAD_ORDER = (
        "research_spec",
        "results_view",
        "data_report",
        "literature_context",
        "citation_keys",
        "review_report",
        "obligations",
        "paper_outline",
        "available_figures",
        "template",
        "task",
    )

    def _writer_shared_blocks(
        self,
        *,
        research_spec: dict | None,
        literature_context: dict | None,
        data_report: dict | None,
        results_object: dict | None,
        review_report: dict | None,
        outline: dict | None,
        template_text: str,
    ) -> list[str]:
        """The run-shared Writer prompt blocks, in T1's cache-friendly order.

        Phase 1j WP-T T1: the blocks are serialized deterministically and
        compactly (src/prompt_layout.py) and ordered spec -> compact results
        view -> data report -> literature -> citation keys -> review report
        -> obligations -> outline -> figures -> template. Per-call blocks
        (section numbers, the drafts so far, the section brief) are appended
        after this list by the caller, so two calls of one run share a
        byte-identical head. The same information as before T1; only the order
        and the JSON format change.
        """
        figures = self._available_figures(results_object)
        if isinstance(research_spec, dict) and isinstance(results_object, dict):
            extra_unbuilt = _unbuilt_display_ids(research_spec, results=results_object) - _unbuilt_display_ids(research_spec)
            if extra_unbuilt:
                research_spec = {
                    **research_spec,
                    "required_displays": [
                        d for d in (research_spec.get("required_displays") or [])
                        if not (isinstance(d, dict) and str(d.get("id")) in extra_unbuilt)
                    ],
                }
        # N13 Part 4: the Writer's prompt leaves out filter_report and each
        # paper's seed_id (they name works by bare id the pool may not hold);
        # the run record and every other agent's prompt keep both.
        writer_literature = self._written_literature_context(literature_context)
        parts = [
            "## research_spec.json\n"
            + prompt_layout.json_block(_writer_research_spec(research_spec)),
            "## results.json\n"
            # I1a: nulls render as loud NOT-AVAILABLE markers so the
            # model never pads a missing value with an invented number.
            # Phase 1j WP1: per-unit arrays are summarized out of the view
            # (src/results_view.py); results.json on disk keeps them.
            + prompt_layout.json_block(
                _mark_null_values(agent_results_view(results_object or {}))
            ),
            "## data_report.json\n"
            + prompt_layout.data_report_block(agent_data_report_view(data_report or {}, results_object)),
            "## literature_context.json\n"
            + prompt_layout.json_block(writer_literature or {}),
            # Arc P3: enumerate the legal citation keys explicitly. The
            # JSON above was the only signal before, and the model
            # invented keys that no bib entry could satisfy.
            self._citation_key_block(writer_literature),
            "## review_report.json\n"
            # Phase 1j batch 34: an instruction that asks for a figure the
            # engine's population supersedes is withheld (src/obligations.py).
            + prompt_layout.json_block(
                review_report_view(review_report or {}, results_object, data_report)
            ),
            # The raw report above has been in this prompt all along
            # and changed nothing: no rule anywhere tells the Writer
            # to act on it, and an undifferentiated JSON blob is not
            # an instruction. This block is, and the manuscript is
            # checked against it afterwards.
            self._obligation_block(review_report, results_object, data_report),
        ]
        if outline is not None:
            parts += [
                "## Paper Outline\n" + prompt_layout.json_block(outline),
            ]
        parts += [
            "## Available Figures\n"
            + ("\n".join(f"- {fig}" for fig in figures) if figures else "(none)"),
        ]
        if template_text:
            parts += [
                "--- TEMPLATE START ---\n" + template_text + "\n--- TEMPLATE END ---",
            ]
        return parts

    def _build_user_message(
        self,
        research_spec: dict | None,
        literature_context: dict | None,
        data_report: dict | None,
        results_object: dict | None,
        review_report: dict | None,
        template_text: str = "",
    ) -> str:
        parts = self._writer_shared_blocks(
            research_spec=research_spec,
            literature_context=literature_context,
            data_report=data_report,
            results_object=results_object,
            review_report=review_report,
            outline=None,
            template_text=template_text,
        )
        task = (
            "Fill in all %%PLACEHOLDER:SLOT_NAME%% markers in the template above "
            "with the appropriate content based on all the inputs provided. "
            "Output the COMPLETE filled-in template in a ```latex code block. "
            "Also output the references.bib content in a ```bibtex code block. "
            "Follow all requirements in the system prompt exactly. "
            "Do NOT modify the template structure — only replace the placeholder markers."
        )
        return prompt_layout.compose_blocks(parts, "## Task\n" + task)

    def _build_user_message_with_outline(
        self,
        outline: dict,
        research_spec: dict | None,
        literature_context: dict | None,
        data_report: dict | None,
        results_object: dict | None,
        review_report: dict | None,
        template_text: str = "",
        *,
        sectionwise: bool = False,
    ) -> str:
        """Build the user message for outline-first paper generation.

        sectionwise=True is the journal path. Leaving the full-paper task and
        the template in the context produced a model that answered the
        full-paper task (a complete acmart document) when asked for front
        matter; the abstract guard then failed the run for the template's
        numerals rather than the paper's.
        """
        parts = self._writer_shared_blocks(
            research_spec=research_spec,
            literature_context=literature_context,
            data_report=data_report,
            results_object=results_object,
            review_report=review_report,
            outline=outline,
            template_text=template_text,
        )
        BT = chr(96) * 3
        if sectionwise:
            task = (
                "This manuscript is generated in SEPARATE section calls. "
                "Follow the per-section instruction that follows this "
                "context. Do not write the whole paper, do not copy a "
                "template preamble, and do not output a bibliography."
            )
        else:
            task = (
                "Generate the paper following the outline above. "
                "Fill %%PLACEHOLDER:TITLE%%, %%PLACEHOLDER:ABSTRACT%%, and "
                "%%PLACEHOLDER:KEYWORDS%% in the template. "
                "For %%PLACEHOLDER:PAPER_BODY%%, generate ALL sections and "
                "subsections following the outline structure; use the "
                "section titles, emphasis levels, and word targets from "
                "the outline. Use section and subsection commands. "
                "Output the COMPLETE filled-in template in a "
                + BT + "latex code block. "
                "Also output the references.bib content in a "
                + BT + "bibtex code block. "
                "Follow all requirements in the system prompt exactly. "
                "Do NOT add sections not in the outline. "
                "The narrative_hook should inform the opening of the "
                "Introduction. "
                "CRITICAL: Do NOT modify the document preamble (everything "
                "before the document environment). Copy it EXACTLY as-is "
                "from the template, including the makeatletter block. "
                "Do NOT change the author block, shortauthors, or CCS "
                "concepts."
            )
        return prompt_layout.compose_blocks(parts, "## Task\n" + task)

    # ------------------------------------------------------------------
    # Parsing helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _extract_latex(text: str) -> str:
        """
        Extract the LaTeX document from the LLM response.

        Priority:
          1. ```latex ... ``` fenced block
          2. \\documentclass ... \\end{document} span
          3. Minimal stub fallback
        """
        match = re.search(r"```latex\s*\n(.*?)```", text, re.DOTALL)
        if match:
            candidate = match.group(1).strip()
            # Only accept if it is a complete document; otherwise fall through
            if r"\documentclass" in candidate:
                return candidate
        # Fall back to any \documentclass...\end{document} span
        match = re.search(
            r"(\\documentclass.*?\\end\{document\})", text, re.DOTALL
        )
        if match:
            return match.group(1).strip()
        return _MINIMAL_STUB_TEX

    @staticmethod
    def _extract_bibtex(text: str) -> str:
        """
        Extract the BibTeX block from the LLM response.

        Returns an empty string if no ```bibtex block is found
        (caller uses the pre-built fallback in that case).
        """
        match = re.search(r"```bibtex\s*\n(.*?)```", text, re.DOTALL)
        if match:
            return match.group(1).strip() + "\n"
        return ""
