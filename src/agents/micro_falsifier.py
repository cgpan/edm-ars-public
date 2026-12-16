"""V7 M1.2 — In-loop Section Micro-Falsifier & Cross-Section Sync Auditor.

Runs immediately after each section inside ``Writer._run_journal_sectionwise()``
when ``v7.micro_falsifier.enabled`` is true. Built on ``verifier.py``'s
verbatim-quote validation architecture and ``rewrite_contract.py``'s locked
token protection:

1. Receives a **clean context**: only the single section's LaTeX + compact
   run-constant artifact ground truth (passed via ``cache_prefix`` so
   Anthropic prompt caching hits across every section call) + ``numbers.tex``
   macro definitions for macros cited in the section.
2. Emits structured JSON findings with ``severity`` (``"error"`` | ``"warning"``),
   ``category``, ``verbatim_quote``, ``artifact_path``, ``contradiction``, and
   ``suggested_fix``.
3. Deterministic validator drops any finding whose ``verbatim_quote`` is not a
   literal (or normalized) substring of the section, lacks evidence, is
   self-negating, or raises opinion/style complaints.
4. Bounded surgical repair (max 2 turns per section): routes ONLY validated
   ``error``-level findings through ``rewrite_contract.py`` locking intact
   ``\\val{}``, ``\\cite{}``, ``\\ref{}``, display placeholders, and math, then
   re-checks only the edited sentence(s).
5. Distills compact 1-line Run-Local Lessons for subsequent sections of the
   same run, runs a 1-call Cross-Section Sync pass auditing Abstract vs.
   Results vs. Discussion, and persists ``micro_falsifier_report.json``.
"""
from __future__ import annotations

import json
import os
import re
from collections import Counter
from datetime import datetime
from typing import Any, Callable, Mapping, Sequence

from src import rewrite_contract
from src.agents.base import BaseAgent, parse_llm_json
from src.agents.verifier import (
    BANNED_CATEGORY_WORDS,
    _SELF_NEGATING,
    _normalize_for_quote_match,
)

SCHEMA_VERSION = "v7-micro-falsifier/1"
REPORT_FILENAME = "micro_falsifier_report.json"

VALID_SEVERITIES: frozenset[str] = frozenset({"error", "warning"})

VALID_CATEGORIES: frozenset[str] = frozenset(
    {
        "n_conflation",
        "unprinted_table_column",
        "ci_overlap_overclaim",
        "direction_or_sign_flip",
        "estimand_or_population_mismatch",
        "unsupported_causal_or_policy_claim",
        "numeric_or_macro_mismatch",
        "display_or_citation_mismatch",
        "method_or_measurement_error",
        "cross_section_contradiction",
        "claim_card_prohibition_violation",
        "other",
    }
)

SELF_CERTIFIED_KEYS: frozenset[str] = frozenset(
    {
        "validation_passed",
        "match",
        "significant",
        "converged",
        "passed",
        "model_quality_gate",
    }
)

#: Regex matching \val{key} macros in section text.
_VAL_MACRO_RE = re.compile(r"\\val\{([^{}]+)\}")

#: Strictly immutable token kinds when locking spans for factual prose repair.
_IMMUTABLE_LOCK_RE = re.compile(
    r"^(?:"
    r"\\(?:val|value|num|ref|eqref|autoref|pageref|cref|Cref|label|"
    r"cite[a-zA-Z]*|Citep?|Textcite|parencite|textcite|autocite|footcite)\*?"
    r"(?:\[[^\]]*\]){0,2}\s*\{[^{}]*\}(?:\s*\{[^{}]*\})?"
    r"|\[\[(?:FIGURE|TABLE):[^\]]+\]\]"
    r"|\$\$.*\$\$"
    r"|\$[^$\n]*\$"
    r"|\\\[.*\\\]"
    r"|\\\(.*\\\)"
    r")$",
    re.DOTALL,
)

_CITE_OR_DISPLAY_RE = re.compile(
    r"\\(?:cite[a-zA-Z]*|Citep?|Textcite|parencite|textcite|autocite|footcite|"
    r"ref|eqref|autoref|pageref|cref|Cref|label)\*?(?:\[[^\]]*\]){0,2}\s*\{[^{}]*\}"
    r"|\[\[(?:FIGURE|TABLE):[^\]]+\]\]"
)

MICRO_FALSIFIER_SYSTEM_PROMPT = """You are an exacting, adversarial scientific micro-falsifier auditing ONE section of a quantitative education research manuscript against its verified run artifacts.

Your ONLY job is to catch genuine factual, statistical, methodological, or display contradictions between the section prose and the provided artifacts.

Check rigorously for these high-severity error classes:
1. n_conflation: Conflating raw/original N, analytic N, pre-trim vs. post-trim N, matched control N, complete-case N, test-split cluster counts vs. full-sample reconstructed cluster counts (e.g., citing results.icc.n_clusters=185 for total reconstructed clusters=925), or attributing an overall sample rate/class_balance to the treated arm (or vice versa).
2. unprinted_table_column: Claiming a column, metric, or test statistic appears in Table X or Figure Y when that table/figure schema in PRINTED TABLE SCHEMAS does NOT print it (e.g., claiming Table 1 shows item-total correlations or BRR replicate standard errors when Table 1 only prints counts/rates or response distributions/mean/SD/missingness, or citing JSON-only fields as table columns).
3. ci_overlap_overclaim: Claiming subgroup differences or non-null effects are statistically reliable/significant when confidence intervals overlap substantially or include zero/null, conflating estimator spread with CI width, OR claiming "all N models are statistically indistinguishable" (in Abstract, headings, or prose) when model_comparison_test only tested a single pair.
4. direction_or_sign_flip: Stating a positive/negative effect direction, SHAP feature sign, or baseline-vs-full model ordering opposite to the artifact value behind a \\val{...} macro.
5. estimand_or_population_mismatch: Mismatching ATT vs. ATE vs. CATE vs. ITR value, claiming national representativeness for unweighted estimates, misstating policy-tree split thresholds / treat-all vs. learned-rule gains, or attributing calibration metrics to a specific model when results.calibration.model is null/unrecorded.
6. unsupported_causal_or_policy_claim: Using intervention/policy/causal-impact wording when research_spec sets manipulable_treatment=false or claim_constraints forbid it, or ignoring post-adjustment covariate imbalance (max |SMD| > 0.10).
7. numeric_or_macro_mismatch: Prose interpretation contradicts the resolved value shown in \\val{key}«=value» (wrong units, wrong percentage scaling, wrong count, wrong macro cited — such as a plotting grid coordinate theta_grid.* cited as an item threshold — wrong min/max range endpoints against ALL items/rows in artifacts, or rounding self-contradictions like stating a rounded value of ".02" is "below the .02 threshold" without clarifying the underlying unrounded value).
8. method_or_measurement_error: E.g., stating a k-category graded response model (GRM) has k thresholds instead of k-1, claiming all factor models use full-information missing-data handling when primary WLSMV is limited-information/pairwise-present, claiming unexecuted/missing analyses ran, claiming the data report does not state whether missing covariates were imputed or dropped when participant_flow.stages explicitly records rows_dropped_missing_covariates, OR claiming in Limitations that a recorded & reported quantity (like E-values or policy values) was "not reported".
9. display_or_citation_mismatch: Referring to a display id, variable, raw dataset variable code in prose (e.g., X1MTHEFF, X1SES, X4EVRATNDCLG, BYS89A, S1M...), figure model/sample-size attribution (check FROZEN DISPLAY SCHEMAS / FIGURE METADATA GROUND TRUTH — e.g., claiming a figure shows Random Forest on 3,463 rows when Figure 3 metadata records XGBoost on 1,000 rows, or claiming feature orderings agree when they swap), or dataset provenance that contradicts the artifacts. IMPORTANT: FROZEN DISPLAY SCHEMAS (when present) is the authoritative ground truth for which figures and tables exist on disk and are placed in the PDF; NEVER claim a figure with graphic_exists=true in FROZEN DISPLAY SCHEMAS is missing or removed based on earlier analysis warnings/errors.
10. claim_card_prohibition_violation: Violating ANY explicit **PROHIBITION** in the deterministic SECTION CLAIM CARDS or FROZEN DISPLAY SCHEMAS (e.g., conflating training-split class balance with analytic sample or treated arm, hiding failing robust WLSMV fit indices, quoting wrong min/max loading bounds, claiming unprinted table columns, or inventing unrecorded E-value cutoffs).

STRICT RULES:
- Return ONLY valid JSON: {"findings": [...]}.
- NEVER raise opinions about writing style, prose quality, novelty, or alternative methods you wish the authors had used.
- Every finding MUST include:
  - "severity": "error" (objective contradiction that would fail an external factual audit) or "warning" (minor ambiguity or precision caveat)
  - "category": one of the categories above (or "other")
  - "verbatim_quote": an EXACT verbatim substring (5-40 words) copied from the section text below (omit any «=...» inline value annotations when quoting; keep \\val{...} macros as written)
  - "artifact_path": the exact key path in the artifacts proving the contradiction
  - "contradiction": 1-2 concrete sentences stating what the quote claims vs. what the artifact actually shows
  - "suggested_fix": a minimal factual wording correction (keep existing valid \\val{...} and \\cite{...} tokens intact unless the macro key itself is wrong, in which case name the exact valid key from the Verified-numbers table)
- If the section has NO factual contradictions, return {"findings": []}. Do NOT invent minor complaints to fill space.
"""


# ---------------------------------------------------------------------------
# Artifact ground-truth helpers
# ---------------------------------------------------------------------------


def _strip_self_certified(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {
            k: _strip_self_certified(v)
            for k, v in obj.items()
            if k not in SELF_CERTIFIED_KEYS
        }
    if isinstance(obj, list):
        return [_strip_self_certified(v) for v in obj]
    return obj


def _read_json_file(path: str) -> Any:
    try:
        with open(path, encoding="utf-8", errors="replace") as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return None


def _extract_table_schemas_from_dir(output_dir: str | None) -> list[dict[str, Any]]:
    """Extract printed column headers from generated ``tables/*.tex`` files."""
    if not output_dir:
        return []
    tables_dir = os.path.join(output_dir, "tables")
    if not os.path.isdir(tables_dir):
        return []
    schemas: list[dict[str, Any]] = []
    for fname in sorted(os.listdir(tables_dir)):
        if not fname.endswith(".tex"):
            continue
        path = os.path.join(tables_dir, fname)
        try:
            text = open(path, encoding="utf-8", errors="replace").read()
        except OSError:
            continue
        caption_m = re.search(r"\\caption\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}", text)
        label_m = re.search(r"\\label\{([^{}]+)\}", text)
        # Extract header row between \toprule and \midrule.
        hdr_m = re.search(r"\\toprule(.*?)\\midrule", text, re.DOTALL)
        cols: list[str] = []
        if hdr_m:
            raw_hdr = hdr_m.group(1)
            raw_hdr = re.sub(r"\\multicolumn\{\d+\}\{[^{}]*\}\{([^{}]*)\}", r"\1", raw_hdr)
            raw_hdr = re.sub(r"\\cmidrule(?:\([^)]*\))?\{[^{}]*\}", "", raw_hdr)
            lines = [ln.strip() for ln in raw_hdr.split("\\\\") if ln.strip()]
            if lines:
                last_hdr = lines[-1]
                cols = [
                    re.sub(r"\s+", " ", re.sub(r"\\[a-zA-Z]+\*?\{([^{}]*)\}", r"\1", c)).strip()
                    for c in re.split(r"(?<!\\)&", last_hdr)
                ]
        schemas.append(
            {
                "file": fname,
                "label": label_m.group(1) if label_m else "",
                "caption": caption_m.group(1).strip()[:200] if caption_m else "",
                "printed_columns": [c for c in cols if c],
            }
        )
    return schemas


def _build_in_memory_table_schemas(
    research_spec: Mapping[str, Any] | None,
    data_report: Mapping[str, Any] | None,
    results_object: Mapping[str, Any] | None,
    output_dir: str | None,
) -> list[dict[str, Any]]:
    """Build deterministic printed table column schemas before Finalize runs.

    During WRITING, ``output_dir/tables/*.tex`` has not been written yet; calling
    ``src.tables.build_apa_table`` in memory gives MicroFalsifier the exact
    printed column headers, captions, and row counts of Table 1..N.
    """
    if not research_spec or not results_object:
        return []
    try:
        from src import tables as tables_mod
    except Exception:  # noqa: BLE001
        return []
    spec_dict = dict(research_spec)
    res_dict = dict(results_object)
    dr_dict = dict(data_report) if isinstance(data_report, Mapping) else {}
    try:
        labels = tables_mod.variable_label_map(output_dir, dr_dict)
    except Exception:  # noqa: BLE001
        labels = {}
    schemas: list[dict[str, Any]] = []
    try:
        display_ids = list(tables_mod._required_table_ids(spec_dict))
    except Exception:  # noqa: BLE001
        return []
    for idx, display_id in enumerate(display_ids, 1):
        try:
            built = tables_mod.build_apa_table(
                display_id, spec_dict, res_dict, data_report=dr_dict, labels=labels
            )
            if built is None:
                continue
            caption = str(built.get("caption") or tables_mod._table_title(spec_dict, display_id))
            record = tables_mod._build_table_record(display_id, built, caption=caption)
            header = tables_mod.table_printed_header(record)
            schemas.append(
                {
                    "table_number": f"Table {idx}",
                    "id": display_id,
                    "label": f"tab:{display_id}",
                    "caption": caption[:200],
                    "printed_columns": [str(c) for c in header if str(c).strip()],
                    "n_rows": int(record.get("n_rows") or 0),
                }
            )
        except Exception:  # noqa: BLE001
            continue
    return schemas


def build_macro_lookup(entries: Sequence[Any] | None = None, output_dir: str | None = None) -> dict[str, str]:
    """Build ``key -> rendered_value`` lookup from NumberEntry objects and/or ``numbers.tex``."""
    lookup: dict[str, str] = {}
    for entry in entries or ():
        key = getattr(entry, "key", None)
        if not key and isinstance(entry, Mapping):
            key = entry.get("key")
        if not key:
            continue
        val = (
            getattr(entry, "formatted", None)
            or getattr(entry, "display", None)
            or getattr(entry, "rendered", None)
            or getattr(entry, "value", None)
        )
        if val is None and isinstance(entry, Mapping):
            val = entry.get("formatted") or entry.get("display") or entry.get("value")
        if val is not None:
            lookup[str(key)] = str(val)
    if output_dir:
        numbers_path = os.path.join(output_dir, "numbers.tex")
        if os.path.isfile(numbers_path):
            try:
                text = open(numbers_path, encoding="utf-8", errors="replace").read()
                for m in re.finditer(
                    r"\\expandafter\\(?:def|newcommand|providecommand)\s*\\csname\s+(?:num|val)@([^{}\\]+)\\endcsname\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}",
                    text,
                ):
                    lookup.setdefault(m.group(1).strip(), m.group(2).strip())
                for m in re.finditer(
                    r"\\defval\{([^{}]+)\}\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}",
                    text,
                ):
                    lookup.setdefault(m.group(1).strip(), m.group(2).strip())
            except OSError:
                pass
    return lookup


def build_artifact_ground_truth(
    *,
    output_dir: str | None = None,
    research_spec: Mapping[str, Any] | None = None,
    data_report: Mapping[str, Any] | None = None,
    results_object: Mapping[str, Any] | None = None,
    entries: Sequence[Any] | None = None,
    max_total_chars: int = 60_000,
) -> str:
    """Build a compact, run-constant artifact ground-truth block (suitable for ``cache_prefix``)."""
    parts: list[str] = ["## VERIFIED RUN ARTIFACTS (GROUND TRUTH)"]

    # M2: Prioritize FROZEN DISPLAY SCHEMAS and DETERMINISTIC CLAIM LEDGER at the
    # top of ground truth so they are NEVER truncated by max_total_chars.
    display_schemas = _read_json_file(os.path.join(output_dir, "display_schemas.json")) if output_dir else None
    claim_ledger = _read_json_file(os.path.join(output_dir, "claim_ledger.json")) if output_dir else None

    if display_schemas:
        try:
            from src.display_subgraph import format_display_schemas_for_prompt

            ds_formatted = format_display_schemas_for_prompt(display_schemas, max_chars=9_000)
        except Exception:  # noqa: BLE001
            ds_formatted = "### display_schemas.json\n```json\n" + json.dumps(display_schemas, indent=1, default=str)[:8_000] + "\n```"
        if ds_formatted:
            parts.append(ds_formatted)

    if claim_ledger:
        try:
            from src.claim_ledger import format_claim_ledger_overview

            cl_formatted = format_claim_ledger_overview(claim_ledger, max_chars=14_000)
        except Exception:  # noqa: BLE001
            cl_formatted = "### claim_ledger.json\n```json\n" + json.dumps(claim_ledger, indent=1, default=str)[:8_000] + "\n```"
        if cl_formatted:
            parts.append(cl_formatted)

    if research_spec:
        spec_slice = {
            k: research_spec.get(k)
            for k in (
                "task_id",
                "task_type",
                "dataset",
                "research_question",
                "treatment",
                "outcome",
                "target_estimand_hint",
                "primary_method",
                "comparator_method",
                "secondary_methods",
                "primary_analysis",
                "manipulable_treatment",
                "claim_constraints",
                "weighting",
                "adjustment_set",
                "sensitivity_adjustment_set",
            )
            if k in research_spec
        }
        displays = research_spec.get("required_displays")
        if isinstance(displays, list):
            spec_slice["required_displays"] = [
                {
                    "id": d.get("id"),
                    "kind": d.get("kind"),
                    "title": d.get("title"),
                    "required": d.get("required"),
                }
                for d in displays
                if isinstance(d, Mapping)
            ]
        parts.append(
            "### research_spec.json (key fields)\n```json\n"
            + json.dumps(_strip_self_certified(spec_slice), indent=1, default=str)[:6_000]
            + "\n```"
        )

    if data_report:
        dr_cap = 10_000
        dr_blob = json.dumps(_strip_self_certified(dict(data_report)), indent=1, default=str)
        if len(dr_blob) > dr_cap:
            dr_blob = dr_blob[:dr_cap] + "\n... [data_report truncated]"
        parts.append("### data_report.json\n```json\n" + dr_blob + "\n```")

    if results_object:
        try:
            from src.results_view import compact_results_view

            compact = compact_results_view(dict(results_object))
        except Exception:  # noqa: BLE001
            compact = dict(results_object)
        if isinstance(compact, dict):
            compact = dict(compact)
            existing_fig_ids = {
                str(fig["display_id"])
                for fig in ((display_schemas or {}).get("figures") or [])
                if isinstance(fig, Mapping) and fig.get("graphic_exists") and fig.get("display_id")
            }
            for log_key in ("errors", "warnings"):
                raw_list = compact.get(log_key)
                if isinstance(raw_list, list):
                    cleaned_logs: list[str] = []
                    for entry in raw_list:
                        s = str(entry)
                        if (
                            existing_fig_ids
                            and "do not exist on disk" in s.lower()
                            and any(fid in s for fid in existing_fig_ids)
                        ):
                            continue
                        cleaned_logs.append(s[:280] + ("..." if len(s) > 280 else ""))
                    compact[log_key] = cleaned_logs
        res_cap = 18_000
        res_blob = json.dumps(_strip_self_certified(compact), indent=1, default=str)
        if len(res_blob) > res_cap:
            res_blob = res_blob[:res_cap] + "\n... [results truncated]"
        parts.append("### results.json (compact)\n```json\n" + res_blob + "\n```")

        # Surface engine.method_disagreements and adaptive_probes explicitly so
        # they are never lost when results.json exceeds res_cap.
        extra_truth: dict[str, Any] = {}
        eng_blk = results_object.get("engine")
        if isinstance(eng_blk, Mapping) and isinstance(eng_blk.get("method_disagreements"), list):
            extra_truth["engine.method_disagreements"] = eng_blk["method_disagreements"]
        ap_blk = results_object.get("adaptive_probes")
        if isinstance(ap_blk, Mapping) and ap_blk.get("probes"):
            extra_truth["adaptive_probes"] = ap_blk
        if extra_truth:
            parts.append(
                "### ENGINE METHOD DISAGREEMENTS & ADAPTIVE PROBES GROUND TRUTH\n```json\n"
                + json.dumps(_strip_self_certified(extra_truth), indent=1, default=str)[:5_000]
                + "\n```"
            )

    if not display_schemas:
        table_schemas = _extract_table_schemas_from_dir(output_dir)
        if not table_schemas:
            table_schemas = _build_in_memory_table_schemas(
                research_spec, data_report, results_object, output_dir
            )
        if table_schemas:
            parts.append(
                "### PRINTED TABLE SCHEMAS (EXACT columns each table actually prints)\n```json\n"
                + json.dumps(table_schemas, indent=1, default=str)[:6_000]
                + "\n```"
            )

    # Extract concise figure metadata (model, sample size, caption, feature order)
    # so MicroFalsifier can verify figure attributions even when results.json is capped.
    if isinstance(results_object, Mapping) and isinstance(results_object.get("figures_metadata"), list):
        fig_summaries: list[dict[str, Any]] = []
        for idx_f, fm in enumerate(results_object["figures_metadata"], 1):
            if not isinstance(fm, Mapping):
                continue
            item_f: dict[str, Any] = {"figure_index": idx_f}
            for k in (
                "id",
                "figure_id",
                "name",
                "filename",
                "title",
                "caption",
                "subtitle",
                "model",
                "model_name",
                "n",
                "n_rows",
                "sample_size",
                "subsample_n",
                "tick_labels",
                "features",
                "x_label",
                "y_label",
                "note",
            ):
                if fm.get(k) is not None:
                    v = fm[k]
                    item_f[k] = v[:15] if isinstance(v, list) else (str(v)[:240] if isinstance(v, str) else v)
            fig_summaries.append(item_f)
        if fig_summaries:
            parts.append(
                "### FIGURE METADATA GROUND TRUTH (EXACT model, sample size, and labels per figure)\n```json\n"
                + json.dumps(fig_summaries, indent=1, default=str)[:4_000]
                + "\n```"
            )

    fact_sheet = _read_json_file(os.path.join(output_dir, "fact_sheet.json")) if output_dir else None
    if fact_sheet and not claim_ledger:
        fs_blob = json.dumps(_strip_self_certified(fact_sheet), indent=1, default=str)[:6_000]
        parts.append("### fact_sheet.json\n```json\n" + fs_blob + "\n```")

    macro_map = build_macro_lookup(entries=entries, output_dir=output_dir)
    if macro_map:
        macro_lines = [f"- \\val{{{k}}} = {v}" for k, v in sorted(macro_map.items())]
        macro_block = "\n".join(macro_lines)
        if len(macro_block) > 10_000:
            macro_block = macro_block[:10_000] + "\n... [macro list truncated]"
        parts.append("### Verified numbers.tex macro table\n" + macro_block)

    joined = "\n\n".join(parts)
    if len(joined) > max_total_chars:
        joined = joined[:max_total_chars] + "\n... [ground truth capped]"
    return joined


def format_section_macros(section_tex: str, macro_map: Mapping[str, str]) -> str:
    """Resolve every ``\\val{key}`` cited in ``section_tex`` so the falsifier sees exact values."""
    cited = sorted(set(_VAL_MACRO_RE.findall(section_tex or "")))
    if not cited:
        return "(no \\val{} macros cited in this section)"
    lines = []
    for key in cited:
        if key in macro_map:
            lines.append(f"- \\val{{{key}}} = {macro_map[key]}")
        else:
            lines.append(f"- \\val{{{key}}} = [UNKNOWN KEY — NOT IN numbers.tex]")
    return "\n".join(lines)


_INLINE_PREVIEW_RE = re.compile(r"«=[^»]*»")


def render_inline_macro_preview(section_tex: str, macro_map: Mapping[str, str]) -> str:
    """Annotate every ``\\val{key}`` inline as ``\\val{key}«=value»`` for audit visibility."""
    if not section_tex or not macro_map:
        return section_tex or ""

    def _sub(match: re.Match[str]) -> str:
        key = match.group(1)
        val = macro_map.get(key)
        if val is None:
            return match.group(0) + "«=UNKNOWN_KEY»"
        return match.group(0) + f"«={val}»"

    return _VAL_MACRO_RE.sub(_sub, section_tex)


def _strip_inline_macro_preview(text: str) -> str:
    """Strip any ``«=...»`` inline annotations copied back by the falsifier."""
    return _INLINE_PREVIEW_RE.sub("", str(text or ""))


# ---------------------------------------------------------------------------
# Deterministic verbatim-quote validator
# ---------------------------------------------------------------------------


def _collapse_ws(text: str) -> str:
    return re.sub(r"\s+", " ", str(text or "")).strip()


def _quote_in_section(quote: str, section_tex: str) -> bool:
    """True when ``quote`` is a literal or LaTeX-normalized substring of ``section_tex``."""
    clean_quote = _strip_inline_macro_preview(quote)
    q_raw = _collapse_ws(clean_quote)
    s_raw = _collapse_ws(section_tex)
    if not q_raw or not s_raw:
        return False
    if q_raw in s_raw:
        return True
    if q_raw.lower() in s_raw.lower():
        return True
    norm_q = _normalize_for_quote_match(clean_quote)
    norm_s = _normalize_for_quote_match(section_tex)
    if len(norm_q) >= 12 and norm_q in norm_s:
        return True
    return False


def _last_json_block(text: str) -> str:
    """Extract the last valid JSON object (preferring one containing ``findings``)."""
    source = str(text or "")
    fence = source.rfind("```json")
    if fence >= 0:
        end = source.find("```", fence + 7)
        candidate = source[fence + 7 : end if end > 0 else len(source)].strip()
        try:
            obj = parse_llm_json(candidate)
            if isinstance(obj, dict):
                return candidate
        except Exception:  # noqa: BLE001
            pass
    # Scan balanced JSON objects so LaTeX braces like \val{...} in leading prose
    # never poison JSON extraction.
    decoder = json.JSONDecoder()
    best_findings = ""
    best_any = ""
    idx = 0
    while True:
        pos = source.find("{", idx)
        if pos < 0:
            break
        try:
            obj, end_rel = decoder.raw_decode(source[pos:])
        except json.JSONDecodeError:
            idx = pos + 1
            continue
        if isinstance(obj, dict):
            raw_obj = source[pos : pos + end_rel]
            best_any = raw_obj
            if "findings" in obj:
                best_findings = raw_obj
            idx = pos + end_rel
        else:
            idx = pos + 1
    if best_findings:
        return best_findings
    if best_any:
        return best_any
    start, stop = source.find("{"), source.rfind("}")
    return source[start : stop + 1] if start >= 0 and stop > start else source


def parse_and_validate_findings(
    raw_response: str,
    section_tex: str,
    *,
    max_findings: int = 8,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], str | None]:
    """Parse JSON response and deterministically validate every finding's verbatim quote.

    Returns ``(kept, dropped, parse_error)``.
    """
    if not isinstance(raw_response, str) or not raw_response.strip():
        return [], [], "empty response"
    try:
        payload = parse_llm_json(_last_json_block(raw_response))
    except Exception as exc:  # noqa: BLE001
        return [], [], f"{type(exc).__name__}: {exc}"
    if not isinstance(payload, dict) or not isinstance(payload.get("findings"), list):
        return [], [], "response had no findings list"

    kept: list[dict[str, Any]] = []
    dropped: list[dict[str, Any]] = []
    seen_quotes: set[str] = set()

    for idx, item in enumerate(payload["findings"]):
        if not isinstance(item, dict):
            dropped.append({"index": idx, "reason": "finding is not an object"})
            continue
        if len(kept) >= max_findings:
            dropped.append(
                {
                    "index": idx,
                    "reason": f"over the {max_findings}-finding cap",
                    "verbatim_quote": str(item.get("verbatim_quote") or item.get("quote") or "")[:160],
                }
            )
            continue

        severity = str(item.get("severity") or "").strip().lower()
        if severity not in VALID_SEVERITIES:
            dropped.append(
                {
                    "index": idx,
                    "reason": f"invalid severity {severity!r} (expected 'error' or 'warning')",
                    "verbatim_quote": str(item.get("verbatim_quote") or item.get("quote") or "")[:160],
                }
            )
            continue

        quote = _strip_inline_macro_preview(
            str(item.get("verbatim_quote") or item.get("quote") or "").strip()
        ).strip()
        artifact_path = str(item.get("artifact_path") or "").strip()
        contradiction = str(item.get("contradiction") or item.get("problem") or "").strip()
        suggested_fix = str(item.get("suggested_fix") or "").strip()
        raw_cat = str(item.get("category") or "other").strip().lower()
        category = raw_cat if raw_cat in VALID_CATEGORIES else "other"

        reason: str | None = None
        if not artifact_path:
            reason = "no artifact_path evidence"
        elif not contradiction:
            reason = "no contradiction explanation"
        elif not quote:
            reason = "no verbatim_quote"
        elif len(quote.split()) > 60:
            reason = f"verbatim_quote too long ({len(quote.split())} words > 60)"
        else:
            norm_q = _normalize_for_quote_match(quote)
            has_val = bool(_VAL_MACRO_RE.search(quote))
            if len(norm_q) < 12 and not (has_val and len(_collapse_ws(quote)) >= 12):
                reason = "verbatim_quote too short to locate reliably"
            elif not _quote_in_section(quote, section_tex):
                reason = "verbatim_quote is not a literal substring of the section"

        if reason is None:
            combined_text = f"{contradiction} {suggested_fix} {raw_cat}".lower()
            for banned in BANNED_CATEGORY_WORDS:
                if banned in combined_text:
                    reason = f"out of contract: reads as {banned!r}"
                    break
        if reason is None and _SELF_NEGATING.search(contradiction):
            reason = "self-negating finding (concludes values agree)"

        if reason is None:
            dedup_key = _normalize_for_quote_match(quote) + "|" + category
            if dedup_key in seen_quotes:
                reason = "duplicate finding for same quote and category"
            else:
                seen_quotes.add(dedup_key)

        if reason is not None:
            dropped.append(
                {
                    "index": idx,
                    "reason": reason,
                    "severity": severity,
                    "category": raw_cat,
                    "verbatim_quote": quote[:200],
                }
            )
            continue

        kept.append(
            {
                "id": f"MF{len(kept) + 1}",
                "severity": severity,
                "category": category,
                "verbatim_quote": quote[:500],
                "artifact_path": artifact_path[:250],
                "contradiction": contradiction[:600],
                "suggested_fix": suggested_fix[:600],
                "target_section": str(item.get("target_section") or "").strip(),
            }
        )

    return kept, dropped, None


# ---------------------------------------------------------------------------
# Span location & locked surgical repair
# ---------------------------------------------------------------------------


def _find_quote_offsets(section_tex: str, quote: str) -> tuple[int, int] | None:
    """Locate character offsets ``(start, end)`` of ``quote`` in ``section_tex``."""
    if not section_tex or not quote:
        return None
    stripped = _strip_inline_macro_preview(quote).strip()
    pos = section_tex.find(stripped)
    if pos >= 0:
        return pos, pos + len(stripped)

    # Whitespace-flexible regex match (handles line wrapping in LaTeX).
    tokens = stripped.split()
    if tokens:
        pattern = r"\s+".join(re.escape(tok) for tok in tokens)
        m = re.search(pattern, section_tex, flags=re.IGNORECASE)
        if m:
            return m.start(), m.end()

    # Fallback: match normalized words with flexible LaTeX tokens between them.
    norm_words = [w for w in _normalize_for_quote_match(quote).split() if len(w) >= 2]
    if len(norm_words) >= 3:
        anchor_words = norm_words[: min(6, len(norm_words))]
        fuzzy = r"[\s\S]{0,60}?".join(re.escape(w) for w in anchor_words)
        m = re.search(fuzzy, section_tex, flags=re.IGNORECASE)
        if m:
            return m.start(), m.end()
    return None


def _sentence_spans_in_paragraph(paragraph: str) -> list[tuple[int, int]]:
    """Split a LaTeX paragraph into ``(start, end)`` sentence spans safely."""
    if not paragraph:
        return []
    # Protect common abbreviations and decimal/macro dots by masking positions.
    abbrevs = (
        "e.g.", "i.e.", "et al.", "vs.", "Fig.", "Figs.", "No.", "cf.",
        "ca.", "approx.", "Dr.", "Mr.", "Ms.", "Mrs.", "Prof.", "p.", "pp.",
    )
    masked = list(paragraph)
    # Mask dots inside {...} (e.g. \val{results.estimates.M2.point_estimate})
    depth = 0
    for i, ch in enumerate(masked):
        if ch == "{" and (i == 0 or masked[i - 1] != "\\"):
            depth += 1
        elif ch == "}" and (i == 0 or masked[i - 1] != "\\"):
            depth = max(0, depth - 1)
        elif ch in ".!?" and depth > 0:
            masked[i] = "\x01"
    # Mask dots inside inline math $...$
    in_math = False
    for i, ch in enumerate(masked):
        if ch == "$" and (i == 0 or masked[i - 1] != "\\"):
            in_math = not in_math
        elif ch in ".!?" and in_math:
            masked[i] = "\x01"
    masked_str = "".join(masked)
    for abbr in abbrevs:
        start = 0
        while True:
            idx = masked_str.find(abbr, start)
            if idx == -1:
                break
            masked_str = (
                masked_str[:idx]
                + abbr.replace(".", "\x01")
                + masked_str[idx + len(abbr) :]
            )
            start = idx + len(abbr)
    # Mask decimal points (digit.digit) and single-letter initials (A.)
    masked_str = re.sub(r"(?<=\d)\.(?=\d)", "\x01", masked_str)
    masked_str = re.sub(r"\b([A-Z])\.", lambda m: m.group(1) + "\x01", masked_str)

    spans: list[tuple[int, int]] = []
    cur = 0
    for m in re.finditer(r"[.!?]+(?:\s+|$)", masked_str):
        end = m.end()
        # Trim trailing whitespace from span end while advancing cur past it.
        sent_end = end
        while sent_end > cur and paragraph[sent_end - 1].isspace():
            sent_end -= 1
        if sent_end > cur:
            spans.append((cur, sent_end))
        cur = end
        while cur < len(paragraph) and paragraph[cur].isspace():
            cur += 1
    if cur < len(paragraph):
        tail_end = len(paragraph)
        while tail_end > cur and paragraph[tail_end - 1].isspace():
            tail_end -= 1
        if tail_end > cur:
            spans.append((cur, tail_end))
    return spans or [(0, len(paragraph))]


def locate_quote_span(
    section_tex: str, verbatim_quote: str
) -> tuple[int, int, str, str] | None:
    """Locate the enclosing sentence (or paragraph if multi-sentence) for ``verbatim_quote``.

    Returns ``(start, end, span_text, mode)`` where ``mode`` is ``"sentence"``
    or ``"paragraph"``, or ``None`` if the quote cannot be anchored.
    """
    offsets = _find_quote_offsets(section_tex, verbatim_quote)
    if offsets is None:
        return None
    q_start, q_end = offsets

    # Find paragraph boundaries (\n\n separated) containing q_start..q_end.
    p_start = section_tex.rfind("\n\n", 0, q_start)
    p_start = 0 if p_start == -1 else p_start + 2
    p_end = section_tex.find("\n\n", q_end)
    p_end = len(section_tex) if p_end == -1 else p_end

    # Skip leading section/subsection command lines ONLY when the quote lies
    # after them; if the quote itself is inside a \subsection{...} heading,
    # isolate that heading line so it can be repaired surgically.
    para = section_tex[p_start:p_end]
    heading_offset = 0
    while True:
        hm = re.match(
            r"^[ \t]*\\(?:sub)*section\*?\{[^{}]*\}[ \t]*(?:\n+|$)",
            para[heading_offset:],
        )
        if not hm:
            break
        line_start = p_start + heading_offset
        line_end = line_start + hm.end()
        if q_start < line_end:
            trimmed = section_tex[line_start:line_end].strip()
            trim_start = section_tex.find(trimmed, line_start, line_end)
            return trim_start, trim_start + len(trimmed), trimmed, "sentence"
        heading_offset += hm.end()
    p_start += heading_offset
    para = section_tex[p_start:p_end]

    if not para.strip():
        return None

    rel_start = max(0, q_start - p_start)
    rel_end = min(len(para), q_end - p_start)

    sent_spans = _sentence_spans_in_paragraph(para)
    covering = [
        (s, e)
        for s, e in sent_spans
        if not (e <= rel_start or s >= rel_end)
    ]
    if len(covering) == 1:
        s, e = covering[0]
        return p_start + s, p_start + e, para[s:e], "sentence"

    # Quote spans multiple sentences (or paragraph fallback): keep paragraph trim.
    lead_ws = len(para) - len(para.lstrip())
    trail_ws = len(para) - len(para.rstrip())
    clean_start = p_start + lead_ws
    clean_end = p_end - trail_ws
    return clean_start, clean_end, section_tex[clean_start:clean_end], "paragraph"


_DOTTED_KEY_RE = re.compile(r"\b(?:data_report|results)\.[A-Za-z0-9_.-]+[A-Za-z0-9_]")
_NUMERIC_TOKEN_RE = re.compile(r"(?<![A-Za-z0-9_])(?:\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?)(?![A-Za-z0-9_])")


def _extract_suggested_valid_keys(
    findings: Sequence[Mapping[str, Any]],
    span_text: str,
    allowed_keys: set[str],
    macro_map: Mapping[str, str] | None = None,
) -> list[str]:
    """Return valid ``allowed_keys`` explicitly named by findings or matching cited numbers."""
    existing = set(_VAL_MACRO_RE.findall(span_text or ""))
    suggested: list[str] = []

    def _add(key: str) -> None:
        if key in allowed_keys and key not in existing and key not in suggested:
            suggested.append(key)

    # Reverse index from normalized rendered value -> keys (for offering exact
    # verified \val{} macros whenever the falsifier quotes a ground-truth number
    # like 3,490 or 14,042 or 1.23).
    val_to_keys: dict[str, list[str]] = {}
    for k, v in (macro_map or {}).items():
        if k not in allowed_keys:
            continue
        norm_v = str(v or "").replace("{,}", ",").replace(",", "").strip()
        if norm_v:
            val_to_keys.setdefault(norm_v, []).append(k)

    for f in findings:
        ap = str(f.get("artifact_path") or "").strip()
        blob = f"{f.get('suggested_fix', '')} {ap} {f.get('contradiction', '')}"
        for m in _VAL_MACRO_RE.finditer(blob):
            _add(m.group(1).strip())
        for m in _DOTTED_KEY_RE.finditer(blob):
            key = m.group(0).strip().rstrip(".")
            _add(key)
        # Handle shorthand like "results.sensitivity.e_value_point / e_value_ci"
        if "/" in ap:
            parts = [p.strip() for p in ap.split("/") if p.strip()]
            prefix = ""
            if parts and "." in parts[0]:
                prefix = parts[0].rsplit(".", 1)[0] + "."
            for part in parts:
                _add(part)
                if prefix and "." not in part:
                    _add(prefix + part)
        # Match cited ground-truth numeric tokens against verified macro_map
        # (prefer keys whose path tokens overlap with artifact_path).
        ap_tokens = set(re.findall(r"[a-z0-9]+", ap.lower()))
        for num_m in _NUMERIC_TOKEN_RE.finditer(blob):
            raw_num = num_m.group(0).replace(",", "")
            if len(raw_num) < 2 and "." not in raw_num:
                continue
            cand_keys = val_to_keys.get(raw_num) or []
            if not cand_keys:
                continue
            scored = sorted(
                cand_keys,
                key=lambda k: -len(ap_tokens & set(re.findall(r"[a-z0-9]+", k.lower()))),
            )
            for k in scored[:2]:
                _add(k)
    return suggested


def _clean_repair_output(text: str) -> str:
    out = (text or "").strip()
    if out.startswith("```"):
        out = re.sub(r"^```(?:latex|tex)?\s*", "", out)
        out = re.sub(r"\s*```$", "", out)
    out = out.strip()
    # Strip wrapping quotes if the model added them around a single sentence.
    if len(out) >= 2 and out[0] == '"' and out[-1] == '"' and out.count('"') == 2:
        out = out[1:-1].strip()
    return out


def _braces_balanced(text: str) -> bool:
    depth = 0
    for i, ch in enumerate(text):
        if ch == "{" and (i == 0 or text[i - 1] != "\\"):
            depth += 1
        elif ch == "}" and (i == 0 or text[i - 1] != "\\"):
            depth -= 1
            if depth < 0:
                return False
    return depth == 0


_REPORTING_VERBS_NO_AUTOCAP: frozenset[str] = frozenset(
    {
        "show", "shows", "showed", "find", "finds", "found", "report", "reports",
        "reported", "demonstrate", "demonstrates", "demonstrated", "argue", "argues",
        "argued", "note", "notes", "noted", "suggest", "suggests", "suggested",
        "examine", "examines", "examined", "document", "documents", "documented",
        "establish", "establishes", "established", "confirm", "confirms", "confirmed",
    }
)
_CAPITAL_SENTENCE_STARTERS: frozenset[str] = frozenset(
    {"The", "This", "These", "Those", "A", "An", "In", "On", "We", "Our", "However", "Although", "While", "Because"}
)
_LEADING_QUOTE_RE = re.compile(r"^(?:``|\"|'|\\(?:textit|emph|textbf)\{)?")


def _lowercase_starts_in_span(text: str) -> list[dict[str, Any]]:
    """Run the release LaTeX sentence-start checker on one prose span."""
    raw = (text or "").strip()
    if not raw:
        return []
    try:
        from src.latex_sentence_checks import lowercase_sentence_starts

        return lowercase_sentence_starts("\\begin{document}\n" + raw + "\n\\end{document}\n")
    except Exception:  # noqa: BLE001
        return []


def _preserve_sentence_initial_case(original: str, restored: str, mode: str) -> str:
    """Restore sentence-initial capitalization when an LLM repair lowercased the first word.

    Only applies to single-sentence repairs whose original opened with a capital
    letter and whose repair opens with a clean non-verb word (not a broken
    fragment such as ``three The largest gain ...`` or an orphaned reporting verb).
    """
    if mode != "sentence":
        return restored
    orig = (original or "").lstrip()
    out = (restored or "").lstrip()
    if not orig or not out:
        return restored
    om = _LEADING_QUOTE_RE.match(orig)
    rm = _LEADING_QUOTE_RE.match(out)
    o_idx = om.end() if om else 0
    r_idx = rm.end() if rm else 0
    if o_idx >= len(orig) or r_idx >= len(out):
        return restored
    if not orig[o_idx].isupper() or not out[r_idx].islower():
        return restored
    # Do not auto-capitalize LaTeX commands, exempt tokens, particles, bare
    # reporting verbs, or fragment prefixes like "three The largest gain...".
    if r_idx > 0 and out[r_idx - 1] == "\\":
        return restored
    tokens = re.findall(r"[A-Za-z][A-Za-z\-']*", out[r_idx : r_idx + 80])
    if not tokens:
        return restored
    w1 = tokens[0]
    w1_low = w1.lower()
    try:
        from src.latex_sentence_checks import LOWER_START_EXEMPT, _NAME_PARTICLES
    except Exception:  # noqa: BLE001
        LOWER_START_EXEMPT, _NAME_PARTICLES = frozenset(), frozenset()
    if w1_low in LOWER_START_EXEMPT or w1_low in _REPORTING_VERBS_NO_AUTOCAP:
        return restored
    if len(tokens) >= 2 and w1_low in _NAME_PARTICLES and tokens[1][:1].isupper():
        return restored
    if len(tokens) >= 2 and tokens[1] in _CAPITAL_SENTENCE_STARTERS:
        return restored
    lead_ws_len = len(restored) - len(restored.lstrip())
    cap_pos = lead_ws_len + r_idx
    return restored[:cap_pos] + restored[cap_pos].upper() + restored[cap_pos + 1 :]


def validate_factual_repair(
    original: str,
    masked: str,
    rewritten_masked: str,
    mapping: dict[str, str],
    *,
    allowed_keys: Sequence[str],
    is_abstract: bool = False,
    allow_key_swap: bool = False,
    mode: str = "sentence",
) -> tuple[bool, list[str], str]:
    """Validate a factual repair against ``rewrite_contract`` token locks and key rules.

    Unlike style-pass paraphrasing, factual repair is *supposed* to correct the
    contradictory prose claim, while strictly preserving intact ``\\val{}``,
    ``\\cite{}``, ``\\ref{}``, display placeholders, math, and verified-number
    discipline.
    """
    reasons: list[str] = []
    output = _clean_repair_output(rewritten_masked)
    if not output:
        return False, ["empty repair output"], original

    if "\n\n" in output:
        reasons.append("repair split into multiple paragraphs")

    # Foreign placeholder check (never allow literal ⟦number⟧ or unmatched ⟦/⟧).
    foreign: list[str] = []
    for m in rewrite_contract._BRACKET_TOKEN_RE.finditer(output):
        tok = m.group(0)
        if not rewrite_contract.PLACEHOLDER_RE.fullmatch(tok) or tok not in mapping:
            foreign.append(tok)
    residual_brackets = rewrite_contract._BRACKET_TOKEN_RE.sub("", output)
    if (
        rewrite_contract.PLACEHOLDER_OPEN in residual_brackets
        or rewrite_contract.PLACEHOLDER_CLOSE in residual_brackets
    ):
        foreign.append("unmatched bracket character")
    if foreign:
        reasons.append("foreign placeholder token(s): " + ", ".join(sorted(set(foreign))[:6]))

    # Strictly preserve immutable locked placeholders (\val{}, \cite{}, \ref{},
    # display placeholders, math). When allow_key_swap is True, \val{} tokens
    # may be swapped to another allowed_key, while \cite{}, \ref{}, displays,
    # and math remain locked.
    expected_counts = Counter(rewrite_contract._placeholders(masked))
    got_counts = Counter(rewrite_contract._placeholders(output))
    for ph, count in expected_counts.items():
        tok = mapping.get(ph, "")
        is_val = bool(_VAL_MACRO_RE.fullmatch(tok.strip()))
        is_immutable = bool(_IMMUTABLE_LOCK_RE.match(tok.strip()))
        if is_immutable and not (allow_key_swap and is_val):
            if got_counts.get(ph, 0) != count:
                reasons.append(
                    f"locked token {tok!r} ({ph}) changed count ({count} -> {got_counts.get(ph, 0)})"
                )
    # Disallow duplicating any placeholder that wasn't duplicated in input.
    for ph, count in got_counts.items():
        if count > expected_counts.get(ph, 0):
            reasons.append(f"placeholder {ph} duplicated ({expected_counts.get(ph, 0)} -> {count})")

    # Whitespace adjacency around surviving locked placeholders.
    if not allow_key_swap and sorted(rewrite_contract._placeholders(masked)) == sorted(
        rewrite_contract._placeholders(output)
    ):
        if rewrite_contract._placeholder_spacing(masked) != rewrite_contract._placeholder_spacing(output):
            reasons.append("locked-token whitespace changed (number_spacing rule)")

    # No new bare digits outside placeholders (and outside valid \val{...} keys
    # when allow_key_swap is True).
    residual = rewrite_contract._strip_placeholders(output)
    input_residual = rewrite_contract._strip_placeholders(masked)
    if allow_key_swap:
        residual_no_val = _VAL_MACRO_RE.sub(" ", residual)
        input_no_val = _VAL_MACRO_RE.sub(" ", input_residual)
        new_digits = Counter(re.findall(r"\d", residual_no_val)) - Counter(re.findall(r"\d", input_no_val))
    else:
        new_digits = Counter(re.findall(r"\d", residual)) - Counter(re.findall(r"\d", input_residual))
    if new_digits:
        reasons.append(
            "digits outside a placeholder (" + "".join(sorted(new_digits.elements())) + " new)"
        )

    # No new causal verbs introduced.
    orig_verbs = rewrite_contract._causal_verbs(input_residual)
    new_verbs = rewrite_contract._causal_verbs(residual)
    for verb in set(new_verbs):
        if new_verbs.count(verb) > orig_verbs.count(verb):
            reasons.append(f"new causal verb introduced: {verb!r}")
            break

    # No assistant/meta leakage.
    if rewrite_contract._looks_like_assistant(output):
        reasons.append("assistant text in repair output")

    restored = rewrite_contract.unmask(output, mapping)
    restored = _preserve_sentence_initial_case(original, restored, mode)

    # Guard against introducing any lowercase sentence start (which would later
    # fail release under citation_subject_missing / MS_SENTENCE_LOWERCASE_START).
    orig_lc = {(f["word"], f["snippet"][:60]) for f in _lowercase_starts_in_span(original)}
    new_lc = [
        f
        for f in _lowercase_starts_in_span(restored)
        if (f["word"], f["snippet"][:60]) not in orig_lc
    ]
    if new_lc:
        words = ", ".join(repr(f["word"]) for f in new_lc[:3])
        reasons.append(
            f"repair introduced lowercase sentence start ({words}); every sentence must begin with a capital letter and a complete subject"
        )

    # Guard against introducing raw code/JSON identifiers (snake_case or dotted
    # paths such as results.json or measurement_results) outside \val{} macros,
    # which would fail release under code_identifier_in_prose.
    _prose_strip_re = re.compile(
        r"\\(?:val|value|num|ref|eqref|autoref|pageref|cref|Cref|label|"
        r"cite[a-zA-Z]*|Citep?|Textcite|parencite|textcite|autocite|footcite)\*?"
        r"(?:\[[^\]]*\]){0,2}\s*\{[^{}]*\}|\$[^$\n]*\$"
    )
    _code_ident_re = re.compile(
        r"\b(?:[a-zA-Z][a-zA-Z0-9]*\\?_[a-zA-Z0-9_\\]+|[a-zA-Z][a-zA-Z0-9_]*\.(?:json|csv|yaml|py|tex|measurement_results|results|data_report)\b|[a-z]+_[a-z0-9_]+\.[a-z0-9_]+)\b"
    )
    _orig_code_ids = set(_code_ident_re.findall(_prose_strip_re.sub(" ", original)))
    _new_code_ids = sorted(
        set(_code_ident_re.findall(_prose_strip_re.sub(" ", restored))) - _orig_code_ids
    )
    if _new_code_ids:
        reasons.append(
            "repair introduced raw code/JSON identifier(s) in prose ("
            + ", ".join(repr(x) for x in _new_code_ids[:3])
            + "); describe quantities in plain English instead"
        )

    # Math preservation & balanced braces.
    math_ok, math_reasons = rewrite_contract.validate_math_preserved(original, restored)
    if not math_ok:
        reasons.extend(math_reasons)
    if not _braces_balanced(restored):
        reasons.append("unbalanced LaTeX braces")

    # Sanity length bounds measured on visible text (replacing long \val{...}
    # key strings with a short placeholder so adding 1-2 verified \val{} macros
    # to a short sentence never trips a false bloat rejection).
    vis_orig = _VAL_MACRO_RE.sub("0.00", original).strip()
    vis_restored = _VAL_MACRO_RE.sub("0.00", restored).strip()
    orig_len = max(len(vis_orig), 1)
    ratio = len(vis_restored) / orig_len
    upper_bound = 3.20 if orig_len < 250 else 2.50
    if ratio < 0.25 or ratio > upper_bound:
        reasons.append(f"repair length ratio {ratio:.2f} outside [0.25, {upper_bound:.2f}]")

    # Verify all \val{} keys are in allowed_keys (and abstract has no bare numerals).
    if allowed_keys:
        try:
            from src.key_validation import validate_section

            kv = validate_section(restored, list(allowed_keys), abstract=is_abstract)
            if kv.unknown:
                reasons.append("unknown \\val{} key(s): " + ", ".join(kv.unknown[:5]))
            if is_abstract and kv.bare_numerals:
                reasons.append("unkeyed numeral(s) in abstract: " + ", ".join(kv.bare_numerals[:5]))
        except Exception:  # noqa: BLE001
            pass

    if allow_key_swap:
        # Ensure all original citations & display refs/placeholders survive verbatim.
        orig_cites = Counter(_CITE_OR_DISPLAY_RE.findall(original))
        new_cites = Counter(_CITE_OR_DISPLAY_RE.findall(restored))
        if orig_cites != new_cites:
            reasons.append("citation or display reference changed during key-swap repair")

    return (not reasons), reasons, restored


def repair_span_with_locks(
    span_text: str,
    findings: Sequence[Mapping[str, Any]],
    *,
    repair_call: Callable[[str], str],
    allowed_keys: Sequence[str],
    macro_map: Mapping[str, str] | None = None,
    is_abstract: bool = False,
    mode: str = "sentence",
    rewrites_log_path: str | None = None,
    where: str = "",
    force_allow_key_swap: bool = False,
) -> dict[str, Any]:
    """Repair one sentence/paragraph using ``rewrite_contract.protect`` token locks.

    Allows 1 immediate corrective retry when the first attempt trips a
    deterministic lock/digit check (e.g., typing a bare numeral instead of a
    verified ``\\val{}`` macro).
    """
    allowed_set = set(allowed_keys or ())
    lookup = macro_map or {}
    suggested_swap_keys = _extract_suggested_valid_keys(
        findings, span_text, allowed_set, macro_map=lookup
    )
    allow_key_swap = bool(suggested_swap_keys) or bool(force_allow_key_swap)

    masked, mapping = rewrite_contract.protect(span_text)

    # Provide a legend of what each locked placeholder stands for so the repair
    # model understands the locked values without altering placeholder syntax.
    legend_lines: list[str] = []
    for ph, tok in mapping.items():
        val_m = _VAL_MACRO_RE.fullmatch(tok.strip())
        if val_m and val_m.group(1) in lookup:
            legend_lines.append(f"  {ph} = {tok} (value: {lookup[val_m.group(1)]})")
        else:
            legend_lines.append(f"  {ph} = {tok}")

    findings_lines = [
        f"- [{f.get('category')}] Artifact {f.get('artifact_path')}: {f.get('contradiction')}"
        + (f" Suggested fix: {f.get('suggested_fix')}" if f.get("suggested_fix") else "")
        for f in findings
    ]

    swap_clause = ""
    if allow_key_swap and suggested_swap_keys:
        swap_items = ", ".join(
            f"\\val{{{k}}} (= {lookup[k]})" if k in lookup else f"\\val{{{k}}}"
            for k in suggested_swap_keys[:8]
        )
        swap_clause = (
            "\n- VERIFIED REPLACEMENT/ADDITIONAL KEYS YOU MAY USE: "
            f"{swap_items}. NEVER type any raw numeral or digit directly; if a number is "
            "needed, cite one of the verified \\val{...} keys above (or remove an erroneous "
            "\\val{...} placeholder and state the point qualitatively without numerals). "
            "Keep all other placeholders (citations, references, intact \\val{} macros) verbatim."
        )
    elif allow_key_swap:
        swap_clause = (
            "\n- ERRONEOUS \\val{} REMOVAL ALLOWED: If a locked \\val{...} placeholder itself "
            "renders the wrong number or unit in the PDF, you may REMOVE that erroneous \\val{...} "
            "placeholder and state the verified claim qualitatively without typing any raw digits. "
            "Keep all citations, references, math, and intact \\val{} placeholders verbatim."
        )

    unit_word = "sentence" if mode == "sentence" else "paragraph"
    base_prompt = (
        f"Rewrite ONLY the following single {unit_word} of an academic manuscript to resolve "
        f"the factual contradiction(s) listed below.\n\n"
        f"CONTRADICTION(S) TO FIX:\n"
        + "\n".join(findings_lines)
        + "\n\nLOCKED TOKENS (preserve these placeholders verbatim, with spaces intact):\n"
        + ("\n".join(legend_lines) if legend_lines else "  (none)")
        + "\n\nRULES:\n"
        "- Copy every ⟦N⟧ placeholder verbatim (do NOT invent new ⟦...⟧ labels and NEVER type any bare digits like 1.5 or 3,490 outside placeholders or verified \\val{...} macros).\n"
        "- Do NOT introduce causal verbs (causes, drives, leads to, improves) that were not in the input.\n"
        "- Every sentence in your output must begin with a capital letter and a complete grammatical subject.\n"
        "- NEVER write raw JSON filenames, dotted artifact paths, or snake_case code identifiers (e.g., results.json, measurement_results, P4_grm) in reader prose; describe them in plain English.\n"
        "- Do NOT add explanations, preambles, or markdown fences. Return ONLY the revised "
        f"{unit_word} as plain LaTeX."
        + swap_clause
        + f"\n\nORIGINAL ({unit_word}, with locked placeholders):\n{masked}\n"
    )

    ok = False
    changed = False
    reasons: list[str] = []
    restored = span_text
    raw_output = ""

    prompt = base_prompt
    for attempt_num in (1, 2):
        raw_output = repair_call(prompt)
        ok, reasons, restored = validate_factual_repair(
            span_text,
            masked,
            raw_output,
            mapping,
            allowed_keys=allowed_keys,
            is_abstract=is_abstract,
            allow_key_swap=allow_key_swap,
            mode=mode,
        )
        changed = ok and restored.strip() != span_text.strip()

        if rewrites_log_path:
            rewrite_contract.append_rewrite_log(
                rewrites_log_path,
                {
                    "kind": "micro_falsifier",
                    "where": where,
                    "attempt": attempt_num,
                    "accepted": bool(changed),
                    "reasons": reasons,
                    "judge": None,
                    "original": span_text,
                    "output": restored if ok else raw_output,
                },
            )
        if changed or ok:
            break
        # Corrective retry with exact deterministic rejection feedback.
        prompt = (
            base_prompt
            + "\nPREVIOUS ATTEMPT REJECTED FOR: "
            + "; ".join(reasons)
            + "\nFix ONLY those contract violations: do NOT type ANY raw digits "
            "(use ONLY the ⟦N⟧ placeholders or verified \\val{...} keys listed above, "
            "or phrase qualitatively without digits), keep every required ⟦N⟧ placeholder "
            "exactly once, and return ONLY the revised "
            f"{unit_word}."
        )

    return {
        "accepted": bool(changed),
        "valid": ok,
        "reasons": reasons,
        "original": span_text,
        "restored": restored if changed else span_text,
        "allow_key_swap": allow_key_swap,
    }


def distill_run_local_lesson(section_name: str, finding: Mapping[str, Any]) -> str:
    """Create a compact 1-line Run-Local Lesson for subsequent sections of the same run."""
    cat = str(finding.get("category") or "other")
    ap = str(finding.get("artifact_path") or "").strip()
    contradiction = _collapse_ws(str(finding.get("contradiction") or ""))
    fix = _collapse_ws(str(finding.get("suggested_fix") or ""))
    detail = fix if fix else contradiction
    if len(detail) > 150:
        detail = detail[:147].rstrip() + "..."
    ref = f" ({ap})" if ap else ""
    return f"[{section_name} / {cat}{ref}]: {detail}"


# ---------------------------------------------------------------------------
# MicroFalsifier Agent
# ---------------------------------------------------------------------------


#: Strict pattern for survey/NCES/ELS/TIMSS/PISA raw dataset variable codes
#: (must be >=4 chars, start with uppercase letters followed by a digit, e.g.
#: X1TXMTSCOR, X1SCHOOLBEL, BYS89A, BSBM19A, ST004D01T; never matches M1/R2/F1).
_RAW_DATASET_CODE_TOKEN_RE = re.compile(r"\b([A-Z]{1,4}\d[A-Z0-9_]{2,})\b")
_PROTECTED_LATEX_MASK_RE = re.compile(
    r"\\(?:val|value|label|ref|eqref|autoref|pageref|cref|Cref|"
    r"cite[a-zA-Z]*|Citep?|Textcite|parencite|textcite|autocite|footcite|"
    r"includegraphics|input|include|url|href|begin|end)\*?"
    r"(?:\[[^\]]*\]){0,2}\s*\{[^{}]*\}"
    r"|\$\$[\s\S]*?\$\$|\$[^$\n]*\$"
    r"|(?<!\\)%[^\n]*"
)


def _collect_run_variable_labels(ctx: Any) -> dict[str, str]:
    """Build {RAW_CODE: human_label} from ctx.data_report and ctx.research_spec."""
    labels: dict[str, str] = {}
    if ctx is None:
        return labels
    from src.raw_codes import SAFE_PROSE_ACRONYMS

    def _register(code: Any, label: Any = "") -> None:
        if not isinstance(code, str):
            return
        tok = code.strip()
        if not tok or tok in SAFE_PROSE_ACRONYMS:
            return
        if not _RAW_DATASET_CODE_TOKEN_RE.fullmatch(tok):
            return
        lbl = str(label or "").strip() if isinstance(label, str) else ""
        if tok not in labels or (lbl and not labels[tok]):
            labels[tok] = lbl

    dr = getattr(ctx, "data_report", None)
    if isinstance(dr, Mapping):
        for key in ("value_labels", "item_labels", "variable_labels", "column_descriptions"):
            val = dr.get(key)
            if isinstance(val, Mapping):
                for k, v in val.items():
                    if isinstance(v, Mapping):
                        _register(k, v.get("label") or v.get("description") or "")
                    elif isinstance(v, str):
                        _register(k, v)
                    else:
                        _register(k, "")
        for key in ("missingness_summary", "variables", "columns"):
            val = dr.get(key)
            if isinstance(val, Mapping):
                for k in val.keys():
                    _register(k, "")
            elif isinstance(val, (list, tuple)):
                for item in val:
                    if isinstance(item, str):
                        _register(item, "")
                    elif isinstance(item, Mapping):
                        _register(item.get("name") or item.get("code"), item.get("label") or "")

    spec = getattr(ctx, "research_spec", None)
    if isinstance(spec, Mapping):
        def _walk_spec(obj: Any) -> None:
            if isinstance(obj, Mapping):
                for k, v in obj.items():
                    _register(k, v if isinstance(v, str) and len(v) < 120 else "")
                    _walk_spec(v)
            elif isinstance(obj, (list, tuple)):
                for item in obj:
                    if isinstance(item, str):
                        _register(item, "")
                    else:
                        _walk_spec(item)

        _walk_spec(spec)
    return labels


def deterministic_raw_variable_code_findings(
    section_tex: str,
    ctx: Any,
    *,
    max_findings: int = 4,
) -> list[dict[str, Any]]:
    """Deterministically detect bare raw dataset variable codes in reader prose.

    Skips LaTeX protected commands (\\val, \\varname, \\cite, \\ref, \\label,
    math, comments) and emits pre-validated findings carrying the exact
    reader-facing label(s) from data_report/research_spec so MicroFalsifier's
    surgical repair replaces them during drafting at $0 extra LLM audit cost.
    """
    if not section_tex or ctx is None:
        return []
    known = _collect_run_variable_labels(ctx)
    if not known:
        return []

    # Mask protected LaTeX regions with same-length spaces to preserve offsets.
    masked = _PROTECTED_LATEX_MASK_RE.sub(lambda m: " " * len(m.group(0)), section_tex)
    findings: list[dict[str, Any]] = []
    seen_quotes: set[str] = set()

    # Scan sentence-by-sentence using exact offsets in section_tex.
    cursor = 0
    for seg in re.split(r"(?<=[.!?])\s+|\n\n+", masked):
        idx = masked.find(seg, cursor)
        if idx == -1:
            continue
        cursor = idx + len(seg)
        hits: list[str] = []
        for m in _RAW_DATASET_CODE_TOKEN_RE.finditer(seg):
            code = m.group(1)
            if code in known and code not in hits:
                hits.append(code)
        if not hits:
            continue
        orig_seg = section_tex[idx : idx + len(seg)].strip()
        if not orig_seg or orig_seg in seen_quotes:
            continue
        seen_quotes.add(orig_seg)
        # Keep verbatim_quote concise while guaranteed an exact substring.
        quote = orig_seg
        if len(quote) > 260:
            first_pos = orig_seg.find(hits[0])
            lo = max(0, first_pos - 60)
            hi = min(len(orig_seg), first_pos + 180)
            quote = orig_seg[lo:hi].strip()
        label_hints = [
            f"{c} -> '{known[c]}'" if known.get(c) else f"{c} -> plain-English construct label"
            for c in hits[:6]
        ]
        findings.append(
            {
                "id": f"MF_RAWCODE_{len(findings) + 1}",
                "severity": "error",
                "category": "display_or_citation_mismatch",
                "verbatim_quote": quote,
                "artifact_path": "data_report.value_labels",
                "contradiction": (
                    "Raw dataset variable code(s) ("
                    + ", ".join(hits[:6])
                    + ") appear in reader-facing prose instead of plain-English construct labels."
                ),
                "suggested_fix": (
                    "Replace raw dataset variable code(s) with readable English labels ("
                    + "; ".join(label_hints)
                    + ") while keeping all \\val{...} and \\cite{...} tokens unchanged."
                ),
                "target_section": "",
            }
        )
        if len(findings) >= max_findings:
            break
    return findings


class MicroFalsifier(BaseAgent):
    """Clean-context in-loop section auditor and cross-section sync checker."""

    def __init__(
        self,
        context: Any,
        config: dict,
        **kwargs: Any,
    ) -> None:
        super().__init__(context, "micro_falsifier", config, **kwargs)
        # Always use the lean falsifier system prompt (never 120K Writer skills).
        self.system_prompt = MICRO_FALSIFIER_SYSTEM_PROMPT
        self.skills = None

    def run(self, **kwargs: Any) -> dict[str, Any]:
        """Audit a single section if invoked directly."""
        section_name = str(kwargs.get("section_name") or "Section")
        section_tex = str(kwargs.get("section_tex") or "")
        artifact_context = str(kwargs.get("artifact_context") or "")
        macro_map = kwargs.get("macro_map") or {}
        max_findings = int(kwargs.get("max_findings", 8))
        return self.audit_section(
            section_name=section_name,
            section_tex=section_tex,
            artifact_context=artifact_context,
            macro_map=macro_map,
            max_findings=max_findings,
        )

    def _call_with_cache(
        self,
        dynamic_prompt: str,
        *,
        artifact_context: str,
        max_tokens: int = 3000,
        effort_override: str | None = None,
    ) -> str:
        call_kwargs: dict[str, Any] = {"max_tokens": max_tokens}
        if artifact_context:
            call_kwargs["cache_prefix"] = artifact_context
        if effort_override is not None:
            call_kwargs["effort_override"] = effort_override
        try:
            return self.call_llm(dynamic_prompt, **call_kwargs)
        except TypeError as exc:
            if "effort_override" in str(exc) and "effort_override" in call_kwargs:
                call_kwargs.pop("effort_override", None)
                return self.call_llm(dynamic_prompt, **call_kwargs)
            raise

    def audit_section(
        self,
        *,
        section_name: str,
        section_tex: str,
        artifact_context: str,
        macro_map: Mapping[str, str] | None = None,
        max_findings: int = 8,
        section_claim_cards: str = "",
    ) -> dict[str, Any]:
        """Audit one section against the cached artifact ground truth."""
        if not (section_tex or "").strip():
            return {
                "section": section_name,
                "findings": [],
                "errors": [],
                "warnings": [],
                "dropped": [],
                "parse_error": None,
            }
        cited_block = format_section_macros(section_tex, macro_map or {})
        annotated_tex = render_inline_macro_preview(section_tex, macro_map or {})
        claim_clause = (
            f"\n\n{section_claim_cards}\n"
            if (section_claim_cards or "").strip()
            else ""
        )
        dynamic_prompt = (
            f"## SECTION TO AUDIT: {section_name}\n\n"
            f"### Macros cited in this section (resolved values)\n{cited_block}"
            f"{claim_clause}\n\n"
            f"### Section LaTeX (inline «=value» shows each \\val{{...}} macro's rendered value)\n"
            f"```latex\n{annotated_tex}\n```\n\n"
            f"Audit ONLY this section against the VERIFIED RUN ARTIFACTS, FROZEN DISPLAY SCHEMAS, and SECTION CLAIM CARDS above. "
            f"Check every numeric claim, range min/max endpoint, model comparison test count, calibration model attribution, "
            f"macro semantic/rounding match, explicit PROHIBITION, and table/figure column claim. "
            f"Return at most {max_findings} findings as strict JSON: "
            f'{{"findings": [{{"severity": "error"|"warning", "category": "...", '
            f'"verbatim_quote": "...", "artifact_path": "...", '
            f'"contradiction": "...", "suggested_fix": "..."}}]}}. '
            f'Omit «=...» annotations in verbatim_quote. '
            f'If there are no factual contradictions, return {{"findings": []}}.'
        )
        raw = self._call_with_cache(
            dynamic_prompt,
            artifact_context=artifact_context,
            max_tokens=min(6144, int(self.max_tokens or 6144)),
        )
        kept, dropped, parse_error = parse_and_validate_findings(
            raw, section_tex, max_findings=max_findings
        )
        # Deterministic $0 pre-scan for bare raw dataset variable codes (e.g.
        # X1TXMTSCOR, X1SCHOOLBEL) that LLM auditors can overlook when the same
        # codes appear inside research_spec.json in their context.
        det_raw = deterministic_raw_variable_code_findings(
            section_tex, getattr(self, "ctx", None)
        )
        if det_raw:
            existing_quotes = {str(f.get("verbatim_quote") or "") for f in kept}
            for df in det_raw:
                q = str(df.get("verbatim_quote") or "")
                if q and q not in existing_quotes and not any(
                    q in eq or eq in q for eq in existing_quotes if eq
                ):
                    kept.append(df)
                    existing_quotes.add(q)
        errors = [f for f in kept if f["severity"] == "error"]
        warnings_list = [f for f in kept if f["severity"] == "warning"]
        return {
            "section": section_name,
            "findings": kept,
            "errors": errors,
            "warnings": warnings_list,
            "dropped": dropped,
            "parse_error": parse_error,
        }

    def recheck_edited_spans(
        self,
        *,
        section_name: str,
        edited_items: Sequence[Mapping[str, Any]],
        artifact_context: str,
        macro_map: Mapping[str, str] | None = None,
        max_findings: int = 6,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], str | None]:
        """Re-check ONLY the edited sentence(s)/paragraph(s) after a surgical repair turn."""
        if not edited_items:
            return [], [], None
        edited_text = "\n\n".join(str(item["restored"]) for item in edited_items)
        cited_block = format_section_macros(edited_text, macro_map or {})
        blocks: list[str] = []
        for idx, item in enumerate(edited_items, 1):
            issue_desc = "; ".join(
                f"[{f.get('category')}] {f.get('contradiction')}"
                for f in (item.get("findings") or [])
            )
            annotated_restored = render_inline_macro_preview(
                str(item["restored"]), macro_map or {}
            )
            blocks.append(
                f"### Edited Span {idx}\n"
                f"Prior contradiction(s): {issue_desc}\n"
                f"Revised LaTeX:\n```latex\n{annotated_restored}\n```"
            )
        dynamic_prompt = (
            f"## TARGETED RE-CHECK AFTER SURGICAL REPAIR ({section_name})\n\n"
            f"### Macros cited in edited span(s)\n{cited_block}\n\n"
            + "\n\n".join(blocks)
            + "\n\nCheck ONLY the revised LaTeX spans above against the VERIFIED RUN ARTIFACTS. "
            "Report ONLY remaining or newly introduced objective errors (with exact verbatim_quote "
            "from the revised LaTeX above). If all contradictions are resolved, return "
            '{"findings": []}.'
        )
        raw = self._call_with_cache(
            dynamic_prompt,
            artifact_context=artifact_context,
            max_tokens=min(2500, int(self.max_tokens or 2500)),
        )
        return parse_and_validate_findings(raw, edited_text, max_findings=max_findings)

    def audit_and_repair_section(
        self,
        *,
        section_name: str,
        section_tex: str,
        artifact_context: str,
        entries: Sequence[Any] | None = None,
        macro_map: Mapping[str, str] | None = None,
        repair_call: Callable[[str], str] | None = None,
        is_abstract: bool = False,
        max_repair_turns: int = 2,
        max_findings: int = 8,
        section_claim_cards: str = "",
    ) -> tuple[str, dict[str, Any], list[str]]:
        """Audit a single section and run up to ``max_repair_turns`` bounded surgical repairs."""
        output_dir = getattr(self.ctx, "output_dir", None)
        lookup = dict(macro_map) if macro_map is not None else build_macro_lookup(entries, output_dir)
        allowed_keys = [getattr(e, "key", e.get("key") if isinstance(e, Mapping) else "") for e in (entries or ())]
        allowed_keys = [k for k in allowed_keys if k]
        rewrites_log_path = os.path.join(output_dir, "rewrites.json") if output_dir else None

        initial = self.audit_section(
            section_name=section_name,
            section_tex=section_tex,
            artifact_context=artifact_context,
            macro_map=lookup,
            max_findings=max_findings,
            section_claim_cards=section_claim_cards,
        )
        active_errors = list(initial["errors"])
        lessons: list[str] = [
            distill_run_local_lesson(section_name, f) for f in active_errors
        ]

        current_tex = section_tex
        repair_turns: list[dict[str, Any]] = []
        n_repaired = 0
        capped_turns = max(0, min(int(max_repair_turns), 2))

        if active_errors and repair_call is not None and capped_turns > 0:
            for turn_idx in range(1, capped_turns + 1):
                # Group active errors by located span in current_tex.
                grouped: dict[tuple[int, int], dict[str, Any]] = {}
                unlocated: list[dict[str, Any]] = []
                for finding in active_errors:
                    loc = locate_quote_span(current_tex, finding["verbatim_quote"])
                    if loc is None:
                        unlocated.append(finding)
                        continue
                    s, e, span_text, mode = loc
                    # Merge into any overlapping existing span.
                    merged_key = None
                    for (es, ee) in list(grouped.keys()):
                        if not (e <= es or s >= ee):
                            merged_key = (es, ee)
                            break
                    if merged_key is not None:
                        old = grouped.pop(merged_key)
                        ns, ne = min(merged_key[0], s), max(merged_key[1], e)
                        grouped[(ns, ne)] = {
                            "start": ns,
                            "end": ne,
                            "span_text": current_tex[ns:ne],
                            "mode": "paragraph" if (ns, ne) != merged_key else old["mode"],
                            "findings": old["findings"] + [finding],
                        }
                    else:
                        grouped[(s, e)] = {
                            "start": s,
                            "end": e,
                            "span_text": span_text,
                            "mode": mode,
                            "findings": [finding],
                        }

                if not grouped:
                    repair_turns.append(
                        {
                            "turn": turn_idx,
                            "attempted": 0,
                            "applied": 0,
                            "reason": "no error quotes could be anchored to spans",
                        }
                    )
                    break

                # Apply edits back-to-front so earlier offsets stay valid.
                turn_attempts: list[dict[str, Any]] = []
                edited_items: list[dict[str, Any]] = []
                for (s, e) in sorted(grouped.keys(), reverse=True):
                    grp = grouped[(s, e)]
                    outcome = repair_span_with_locks(
                        grp["span_text"],
                        grp["findings"],
                        repair_call=repair_call,
                        allowed_keys=allowed_keys,
                        macro_map=lookup,
                        is_abstract=is_abstract,
                        mode=grp["mode"],
                        rewrites_log_path=rewrites_log_path,
                        where=f"{section_name} (turn {turn_idx})",
                    )
                    turn_attempts.append(
                        {
                            "accepted": outcome["accepted"],
                            "reasons": outcome["reasons"],
                            "n_findings": len(grp["findings"]),
                        }
                    )
                    if outcome["accepted"]:
                        current_tex = (
                            current_tex[:s] + outcome["restored"] + current_tex[e:]
                        )
                        edited_items.append(
                            {
                                "restored": outcome["restored"],
                                "findings": grp["findings"],
                            }
                        )

                applied_count = len(edited_items)
                if applied_count == 0:
                    repair_turns.append(
                        {
                            "turn": turn_idx,
                            "attempted": len(turn_attempts),
                            "applied": 0,
                            "attempts": turn_attempts,
                            "remaining_errors": len(active_errors),
                        }
                    )
                    break

                # Re-check ONLY the edited sentence(s)/paragraph(s).
                re_kept, re_dropped, re_parse_err = self.recheck_edited_spans(
                    section_name=section_name,
                    edited_items=edited_items,
                    artifact_context=artifact_context,
                    macro_map=lookup,
                    max_findings=max_findings,
                )
                re_errors = [f for f in re_kept if f["severity"] == "error"]
                # Count errors resolved in the spans we edited.
                targeted_before = sum(len(it["findings"]) for it in edited_items)
                resolved_this_turn = max(0, targeted_before - len(re_errors))
                n_repaired += resolved_this_turn
                active_errors = unlocated + re_errors
                repair_turns.append(
                    {
                        "turn": turn_idx,
                        "attempted": len(turn_attempts),
                        "applied": applied_count,
                        "attempts": turn_attempts,
                        "recheck_errors": re_errors,
                        "recheck_dropped": len(re_dropped),
                        "recheck_parse_error": re_parse_err,
                        "remaining_errors": len(active_errors),
                    }
                )
                if not active_errors:
                    break

        section_report: dict[str, Any] = {
            "section": section_name,
            "initial_errors": initial["errors"],
            "initial_warnings": initial["warnings"],
            "initial_dropped": initial["dropped"],
            "parse_error": initial["parse_error"],
            "repair_turns": repair_turns,
            "n_repaired": n_repaired,
            "unresolved_errors": active_errors,
            "clean": len(active_errors) == 0 and initial["parse_error"] is None,
        }
        return current_tex, section_report, lessons

    def audit_cross_section_sync(
        self,
        *,
        abstract_text: str,
        sections_by_name: Mapping[str, str],
        artifact_context: str,
        entries: Sequence[Any] | None = None,
        macro_map: Mapping[str, str] | None = None,
        repair_call: Callable[[str], str] | None = None,
        max_findings: int = 8,
    ) -> tuple[str, dict[str, str], dict[str, Any]]:
        """Run 1 lightweight cross-section sync audit across Abstract, Results, and Discussion.

        Directly catches ``abstract_missing_primary_result``, RQ promise-delivery
        gaps, sample-``n`` drift across sections, and Discussion overreach.
        """
        output_dir = getattr(self.ctx, "output_dir", None)
        lookup = dict(macro_map) if macro_map is not None else build_macro_lookup(entries, output_dir)
        allowed_keys = [getattr(e, "key", e.get("key") if isinstance(e, Mapping) else "") for e in (entries or ())]
        allowed_keys = [k for k in allowed_keys if k]
        rewrites_log_path = os.path.join(output_dir, "rewrites.json") if output_dir else None

        updated_abstract = abstract_text
        updated_sections = dict(sections_by_name)

        # Select ALL core sections for holistic cross-section + final factual sync
        # without truncating Method or Limitations (which frequently hold cluster,
        # missing-data, E-value, and policy-value contradictions).
        ann_abstract = render_inline_macro_preview(abstract_text, lookup)
        excerpts: list[str] = [f"### Abstract\n```latex\n{ann_abstract}\n```"]
        combined_for_macros = abstract_text
        section_lookup_norm: dict[str, str] = {"abstract": "__ABSTRACT__"}
        for sec_name, sec_body in sections_by_name.items():
            low = sec_name.lower()
            section_lookup_norm[low] = sec_name
            cap = 12_000
            snippet = sec_body if len(sec_body) <= cap else (sec_body[:cap] + "\n% [excerpt truncated]")
            ann_snippet = render_inline_macro_preview(snippet, lookup)
            excerpts.append(f"### {sec_name}\n```latex\n{ann_snippet}\n```")
            combined_for_macros += "\n" + snippet

        cited_block = format_section_macros(combined_for_macros, lookup)
        dynamic_prompt = (
            "## HOLISTIC CROSS-SECTION & FINAL FACTUAL AUDIT (Full Manuscript Draft)\n\n"
            f"### Macros cited across sections (resolved values)\n{cited_block}\n\n"
            + "\n\n".join(excerpts)
            + "\n\nPerform an adversarial final audit of the ENTIRE manuscript above against VERIFIED RUN ARTIFACTS "
            "and PRINTED TABLE SCHEMAS. Flag every remaining objective factual error:\n"
            "1. Abstract vs. Results: Does the Abstract report the primary estimand, point estimate, and CI? Does any Abstract/heading claim overreach (e.g., claiming all 5 models are 'statistically indistinguishable' when model_comparison_test only tested 1 pair)?\n"
            "2. Cross-section contradictions & sample-frame conflation: Are sample sizes (n), subgroup counts (NEVER call analytic-sample sex/race counts like 5,562/6,101 'extract' counts when the full extract has larger counts in data_report.value_labels), evaluation samples (test split n_test vs. full cross-fitted analytic_n), cluster counts (reconstructed clusters vs. test-split clusters), missing-data mechanisms (NEVER assert in Discussion/Limitations that an estimator like MLR uses FIML or likelihood-based missingness handling when Method/Results say the artifacts do not document it, and never conflate WLSMV pairwise-present with FIML), and E-values/policy values consistent across Abstract, Intro, Method, Results, Discussion, and Limitations (flag if Limitations says something is 'not reported' when Results/Tables report it)?\n"
            "3. Range endpoints, outcome polarity & macro precision: Check every stated min/max range ('from X to Y', 'highest/lowest', 'band ending near Z', subgroup AUC ranges distinguishing estimable vs. non-estimable cells) against ALL items/rows in artifacts; verify outcome polarity (e.g., if outcome=1 is non-completion/dropout at 0.18, then completion is 0.82 — never flip completion vs. non-completion); never claim national-sample scope on unweighted analyses; and flag any rounding self-contradiction (e.g., '\\val{...}«=.02» below the .02 threshold').\n"
            "4. Table/display, raw code & attribution claims: Flag any prose claim that a Table prints a column NOT listed in PRINTED TABLE SCHEMAS (e.g. uniform/nonuniform DIF columns in Table 4, item-total correlations or BRR replicate SEs in Table 1), any raw NCES/ELS variable code in prose (e.g. X1MTHEFF, X1SES, BYS89A), any figure attribution contradicting FIGURE METADATA GROUND TRUTH (e.g., wrong model name, wrong sample/subsample size, wrong predictor count or feature ordering), or attributing calibration to a specific model when results.calibration.model is null/unrecorded or claiming Brier scores are calibrated when records say raw/uncalibrated.\n\n"
            f"Return at most {max_findings} findings as strict JSON: "
            '{"findings": [{"severity": "error"|"warning", "category": "...", '
            '"target_section": "Abstract"|"Method"|"Results"|"Discussion"|"Limitations and Future Work"|<exact section name>, '
            '"verbatim_quote": "<exact substring from target_section, omitting «=...»>", '
            '"artifact_path": "...", "contradiction": "...", "suggested_fix": "..."}]}. '
            'If the manuscript is factually clean and mutually consistent, return {"findings": []}.'
        )
        raw = self._call_with_cache(
            dynamic_prompt,
            artifact_context=artifact_context,
            max_tokens=min(8192, int(self.max_tokens or 8192)),
            effort_override="high",
        )

        # Validate quotes against the full combined text first, then resolve target section.
        full_corpus = abstract_text + "\n\n" + "\n\n".join(sections_by_name.values())
        kept, dropped, parse_error = parse_and_validate_findings(
            raw, full_corpus, max_findings=max_findings
        )
        errors = [f for f in kept if f["severity"] == "error"]
        warnings_list = [f for f in kept if f["severity"] == "warning"]

        repaired_items: list[dict[str, Any]] = []
        unresolved: list[dict[str, Any]] = []

        if errors and repair_call is not None:
            for finding in errors:
                # Resolve which section actually contains the verbatim quote.
                target_name = self._resolve_sync_target(
                    finding.get("target_section", ""),
                    finding["verbatim_quote"],
                    updated_abstract,
                    updated_sections,
                )
                if target_name is None:
                    unresolved.append(finding)
                    continue
                is_abs = target_name == "__ABSTRACT__"
                target_tex = updated_abstract if is_abs else updated_sections[target_name]
                loc = locate_quote_span(target_tex, finding["verbatim_quote"])
                if loc is None:
                    unresolved.append(finding)
                    continue
                s, e, span_text, mode = loc
                outcome = repair_span_with_locks(
                    span_text,
                    [finding],
                    repair_call=repair_call,
                    allowed_keys=allowed_keys,
                    macro_map=lookup,
                    is_abstract=is_abs,
                    mode=mode,
                    rewrites_log_path=rewrites_log_path,
                    where=f"cross_section_sync:{'Abstract' if is_abs else target_name}",
                )
                if outcome["accepted"]:
                    new_tex = target_tex[:s] + outcome["restored"] + target_tex[e:]
                    if is_abs:
                        updated_abstract = new_tex
                    else:
                        updated_sections[target_name] = new_tex
                    repaired_items.append(
                        {
                            "target_section": "Abstract" if is_abs else target_name,
                            "finding_id": finding["id"],
                            "accepted": True,
                        }
                    )
                else:
                    repaired_items.append(
                        {
                            "target_section": "Abstract" if is_abs else target_name,
                            "finding_id": finding["id"],
                            "accepted": False,
                            "reasons": outcome["reasons"],
                        }
                    )
                    unresolved.append(finding)
        else:
            unresolved = list(errors)

        sync_report: dict[str, Any] = {
            "ran": True,
            "errors": errors,
            "warnings": warnings_list,
            "dropped": dropped,
            "parse_error": parse_error,
            "repairs": repaired_items,
            "n_repaired": sum(1 for r in repaired_items if r.get("accepted")),
            "unresolved_errors": unresolved,
            "clean": len(unresolved) == 0 and parse_error is None,
        }
        return updated_abstract, updated_sections, sync_report

    @staticmethod
    def _resolve_sync_target(
        declared_target: str,
        quote: str,
        abstract_text: str,
        sections_by_name: Mapping[str, str],
    ) -> str | None:
        decl_low = (declared_target or "").strip().lower()
        if "abstract" in decl_low and _quote_in_section(quote, abstract_text):
            return "__ABSTRACT__"
        for sec_name, body in sections_by_name.items():
            if decl_low and decl_low in sec_name.lower() and _quote_in_section(quote, body):
                return sec_name
        # Fallback: scan Abstract then sections in order.
        if _quote_in_section(quote, abstract_text):
            return "__ABSTRACT__"
        for sec_name, body in sections_by_name.items():
            if _quote_in_section(quote, body):
                return sec_name
        return None


def build_report(
    *,
    model: str,
    provider: str,
    section_reports: Sequence[Mapping[str, Any]],
    sync_report: Mapping[str, Any] | None,
    lessons: Sequence[str],
) -> dict[str, Any]:
    """Assemble the complete ``micro_falsifier_report.json`` payload."""
    total_errors = sum(len(r.get("initial_errors") or []) for r in section_reports)
    total_warnings = sum(len(r.get("initial_warnings") or []) for r in section_reports)
    total_dropped = sum(len(r.get("initial_dropped") or []) for r in section_reports)
    total_repaired = sum(int(r.get("n_repaired") or 0) for r in section_reports)
    total_unresolved = sum(len(r.get("unresolved_errors") or []) for r in section_reports)
    any_parse_error = any(bool(r.get("parse_error")) for r in section_reports)

    if isinstance(sync_report, Mapping) and sync_report.get("ran"):
        total_errors += len(sync_report.get("errors") or [])
        total_warnings += len(sync_report.get("warnings") or [])
        total_dropped += len(sync_report.get("dropped") or [])
        total_repaired += int(sync_report.get("n_repaired") or 0)
        total_unresolved += len(sync_report.get("unresolved_errors") or [])
        any_parse_error = any_parse_error or bool(sync_report.get("parse_error"))

    return {
        "schema_version": SCHEMA_VERSION,
        "timestamp": datetime.utcnow().isoformat(),
        "enabled": True,
        "model": model,
        "provider": provider,
        "sections": list(section_reports),
        "cross_section_sync": dict(sync_report) if isinstance(sync_report, Mapping) else {"ran": False},
        "run_local_lessons": list(lessons),
        "summary": {
            "sections_audited": len(section_reports),
            "total_validated_errors": total_errors,
            "total_validated_warnings": total_warnings,
            "total_dropped_by_validator": total_dropped,
            "total_repaired": total_repaired,
            "total_unresolved_errors": total_unresolved,
            "any_parse_error": any_parse_error,
            "falsifier_clean": (total_unresolved == 0 and not any_parse_error),
        },
    }


def persist_report(output_dir: str | None, report: Mapping[str, Any]) -> str | None:
    """Write ``micro_falsifier_report.json`` into ``output_dir`` (best-effort)."""
    if not output_dir:
        return None
    path = os.path.join(output_dir, REPORT_FILENAME)
    try:
        os.makedirs(output_dir, exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=2, default=str)
        return path
    except OSError:
        return None
