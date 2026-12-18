"""V7 Post-Compile PDF Falsifier + Bounded Surgical Repair Loop.

Audits the freshly compiled ``paper.pdf`` against the run's ground-truth
artifacts (``results.json``, ``fact_sheet.json``, ``data_report.json``,
``research_spec.json``) on the configured provider/model (e.g., ``deepseek-flash``),
maps error-level PDF quotes back to exact sentences/paragraphs in ``paper.tex``
through a macro-expanded shadow index, repairs ONLY flagged spans via
``rewrite_contract.protect`` + ``validate_factual_repair``, and recompiles
``paper.pdf`` with automatic rollback if compilation fails.

Runs inside ``finalize_manuscript()`` right after the first clean release
compile and BEFORE the final release battery, so every deterministic check
(``pdf_integrity``, ``figure_checks``, ``prose_checks``, ``citation_subject_missing``)
evaluates the exact repaired ``paper.tex`` and ``paper.pdf``.
"""
from __future__ import annotations

import copy
import json
import os
import re
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from src.agents.micro_falsifier import (
    _VAL_MACRO_RE,
    _lowercase_starts_in_span,
    _sentence_spans_in_paragraph,
    build_macro_lookup,
    repair_span_with_locks,
)
from src.agents.provider_resolver import resolve_provider_for_stage
from src.cost import TokenUsage, cost_usd, extract_usage, load_pricing
from src.latex_repair import escape_specials

SCHEMA_VERSION = "v7-pdf-falsifier-repair/1"
REPORT_FILENAME = "pdf_falsifier_repair.json"

ERROR_LEVEL_SEVERITIES: frozenset[str] = frozenset({"error", "critical"})
KNOWN_SEVERITIES: frozenset[str] = frozenset({"error", "critical", "warning", "info", "note"})

MAX_RECORD_CHARS = 550_000

PDF_FALSIFIER_PROMPT = """\
You are an independent falsifier for an automated research manuscript. Your job
is to find statements the paper makes that its own records contradict. You are
not a copy-editor: judge the paper against the records supplied below, not
against outside knowledge or your own expectations of what the study should
report.

Checklist:
1. Required displays: each required table and figure is present, placed in the
   paper, and shown in the PDF; a sidecar file alone is not presence.
2. Tables: not clipped, not empty, and the header is not printed twice.
3. Raw identifiers: no variable code or pipeline identifier appears in prose or
   tables where a reader-facing label belongs.
4. Display sentences: every display sentence, note, title and caption is true
   and complete against the run's records; a note never names a statistic,
   column or series the display does not show.
5. Prose numbers: a printed value's unit does not contradict its record (for
   example 0.04% printed for a 4.36% rate); a role word (for example "of the
   treated") is not bound to the wrong kind of key; summary, range, ordering,
   change, and interval claims are not refuted by the printed numbers; no raw
   NCES or item identifier appears in prose.
6. Figures: no raw code is drawn in a figure; no label collision or encoding
   conflict; figure prose matches figure metadata (model, sample size, units).
7. In addition, anything else in the paper that its own records contradict is a
   finding, even if it is outside the criteria above.

Return ONLY one JSON object, no prose and no code fences:
{"findings": [
  {"severity": "error" | "warning" | "info",
   "page": <PDF page number, or null if the quote cannot be placed>,
   "quote": "<the paper's exact words, at most 40 words>",
   "record": "<the record that contradicts it: its key/path and value>",
   "why": "<one sentence stating the contradiction>"}
]}

severity "error" means the paper asserts something the records contradict or
that the records cannot support; "warning" means an ambiguity or a claim the
records cannot fully check; "info" is a note. If nothing is contradicted,
return {"findings": []}. Never invent a record value: quote the record you used.
Keep your internal reasoning concise and focused; finish with the JSON object
promptly well before the output token ceiling.
"""


# ---------------------------------------------------------------------------
# PDF extraction & compact ground-truth payload
# ---------------------------------------------------------------------------


def extract_pdf_pages_text(pdf_path: Path) -> str:
    """Extract page-delimited text from ``paper.pdf``."""
    try:
        import fitz  # type: ignore[import-not-found]

        doc = fitz.open(str(pdf_path))
        try:
            pages = [f"=== PAGE {i + 1} ===\n{page.get_text('text')}" for i, page in enumerate(doc)]
        finally:
            doc.close()
        return "\n\n".join(pages)
    except Exception:  # noqa: BLE001
        pass
    try:
        from pypdf import PdfReader  # type: ignore[import-not-found]

        reader = PdfReader(str(pdf_path))
        pages = [
            f"=== PAGE {i + 1} ===\n{page.extract_text() or ''}"
            for i, page in enumerate(reader.pages)
        ]
        return "\n\n".join(pages)
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(f"Could not extract text from {pdf_path}: {exc}") from exc


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _compact_json(value: Any) -> str:
    return json.dumps(value, separators=(",", ":"), default=str)


def _load_or_build_fact_sheet(run_dir: Path, results: dict, data_report: dict) -> dict:
    recorded = _read_json(run_dir / "fact_sheet.json")
    if isinstance(recorded, dict):
        return recorded
    try:
        from src import fact_sheet as fact_sheet_mod

        facts = [asdict(fact) for fact in fact_sheet_mod.build_fact_sheet(results, data_report)]
        return {"schema": "phase1j-fact-sheet/1", "n_facts": len(facts), "facts": facts}
    except Exception as exc:  # noqa: BLE001
        return {"status": "fact_sheet_unavailable", "error": str(exc)}


def _compact_fact_sheet_text(fact_sheet: Mapping[str, Any]) -> str:
    facts = [f for f in (fact_sheet.get("facts") or [])]
    head = {k: v for k, v in fact_sheet.items() if k != "facts"}
    if not facts:
        return _compact_json({**head, "facts": []})
    key_sets = {tuple(f.keys()) for f in facts if isinstance(f, dict)}
    if len(key_sets) == 1 and all(isinstance(f, dict) for f in facts) and len(next(iter(key_sets))) > 0:
        keys = list(next(iter(key_sets)))
        head = {**head, "fact_keys": keys}
        rows = [[f[k] for k in keys] for f in facts]
        lines = ",\n".join(_compact_json(r) for r in rows)
        hparts = [_compact_json(k) + ":" + _compact_json(v) for k, v in head.items()]
        return "{" + ",".join(hparts + ['"facts":[\n' + lines + "\n]"]) + "}"
    hparts = [_compact_json(k) + ":" + _compact_json(v) for k, v in head.items()]
    lines = ",\n".join(_compact_json(f) for f in facts)
    return "{" + ",".join(hparts + ['"facts":[\n' + lines + "\n]"]) + "}"


def prune_methodology_audit_records(
    run_dir: Path,
    results: Mapping[str, Any],
    fact_sheet: Mapping[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Prune redundant unreferenced pairwise contrasts from 9+ cell methodological audit payloads.

    Preserves 100% of ``simulation_cells``, ``empirical_illustration``, ``simulation_summary``,
    provenance metadata, baseline-scenario contrasts, and every ``named_contrasts`` entry cited
    in ``paper.tex`` or ``tables/*.tex``, keeping 24-36 cell falsifier prompts under 100k tokens.
    """
    sim_cells = results.get("simulation_cells")
    if not (isinstance(sim_cells, Mapping) and len(sim_cells) > 8):
        return dict(results), (dict(fact_sheet) if isinstance(fact_sheet, Mapping) else None)

    tex_src = (
        (run_dir / "paper.tex").read_text(encoding="utf-8", errors="replace")
        if (run_dir / "paper.tex").is_file()
        else ""
    )
    if (run_dir / "tables").is_dir():
        for tf in sorted((run_dir / "tables").glob("*.tex")):
            tex_src += "\n" + tf.read_text(encoding="utf-8", errors="replace")

    ref_nc_prefixes = {
        m.group(1)
        for m in re.finditer(r"results\.named_contrasts\.([A-Za-z0-9_]+\.[A-Za-z0-9_]+)", tex_src)
    }
    has_nc = isinstance(results.get("named_contrasts"), Mapping) and bool(results.get("named_contrasts"))
    drop_keys = {"paired_contrasts", "pairwise_comparisons"} if has_nc else set()
    pruned_res = {k: v for k, v in results.items() if k not in drop_keys}

    baseline_sc = ""
    nc_all = results.get("named_contrasts")
    if isinstance(nc_all, Mapping):
        kept_nc: dict[str, Any] = {}
        for idx_sc, (sc_k, sc_v) in enumerate(nc_all.items()):
            if idx_sc == 0:
                baseline_sc = str(sc_k)
            if not isinstance(sc_v, Mapping):
                continue
            sub_nc = {
                pair_k: pair_v
                for pair_k, pair_v in sc_v.items()
                if idx_sc == 0 or f"{sc_k}.{pair_k}" in ref_nc_prefixes
            }
            if sub_nc:
                kept_nc[str(sc_k)] = sub_nc
        pruned_res["named_contrasts"] = kept_nc

    pruned_fs: dict[str, Any] | None = dict(fact_sheet) if isinstance(fact_sheet, Mapping) else None
    if pruned_fs is not None and isinstance(pruned_fs.get("facts"), list):
        kept_facts: list[Any] = []
        for f in pruned_fs["facts"]:
            if not isinstance(f, Mapping):
                kept_facts.append(f)
                continue
            fid = str(f.get("id") or f.get("source") or f.get("path") or "")
            if has_nc and fid.startswith(("results.paired_contrasts.", "results.pairwise_comparisons.")):
                continue
            if fid.startswith("results.named_contrasts."):
                parts = fid.split(".")
                if len(parts) >= 4:
                    sc_name, pair_name = parts[2], parts[3]
                    if sc_name != baseline_sc and f"{sc_name}.{pair_name}" not in ref_nc_prefixes:
                        continue
            kept_facts.append(f)
        pruned_fs = {**pruned_fs, "n_facts": len(kept_facts), "facts": kept_facts}

    return pruned_res, pruned_fs


def build_pdf_audit_prompt(output_dir: str | Path) -> dict[str, Any]:
    """Build the full PDF text + compact run-records audit prompt."""
    run_dir = Path(output_dir)
    pdf_path = run_dir / "paper.pdf"
    if not pdf_path.is_file():
        raise FileNotFoundError(f"paper.pdf not found in {run_dir}")

    results = _read_json(run_dir / "results.json")
    data_report = _read_json(run_dir / "data_report.json")
    if not isinstance(results, dict):
        results = {}
    if not isinstance(data_report, dict):
        data_report = {}

    recorded_fs = _read_json(run_dir / "fact_sheet.json")
    results_for_audit, pruned_fs = prune_methodology_audit_records(
        run_dir,
        results,
        recorded_fs if isinstance(recorded_fs, dict) else None,
    )
    fact_sheet = (
        pruned_fs
        if pruned_fs is not None
        else _load_or_build_fact_sheet(run_dir, results_for_audit, data_report)
    )

    from src.results_view import compact_results_view

    compact_view = compact_results_view(results_for_audit)

    records_parts = [
        _compact_json("compact_results_view") + ":" + _compact_json(compact_view),
        _compact_json("fact_sheet") + ":" + _compact_fact_sheet_text(fact_sheet),
        _compact_json("data_report") + ":" + _compact_json(data_report),
    ]
    records_text = "{" + ",".join(records_parts) + "}"
    if len(records_text) > MAX_RECORD_CHARS:
        # Trim large data_report fields if oversized rather than aborting finalize.
        trimmed_dr = {
            k: v
            for k, v in data_report.items()
            if k not in ("columns", "column_profiles", "raw_preview", "sample_rows")
        }
        records_parts[2] = _compact_json("data_report") + ":" + _compact_json(trimmed_dr)
        records_text = "{" + ",".join(records_parts) + "}"
        if len(records_text) > MAX_RECORD_CHARS:
            records_text = records_text[:MAX_RECORD_CHARS]

    pdf_text = extract_pdf_pages_text(pdf_path)
    prompt = (
        PDF_FALSIFIER_PROMPT
        + "\nRun records (JSON):\n"
        + records_text
        + "\n\n=== MANUSCRIPT PDF TEXT (EXTRACTED BY PAGE) ===\n"
        + pdf_text
        + "\n"
    )
    return {
        "pdf_path": str(pdf_path),
        "pdf_chars": len(pdf_text),
        "records_chars": len(records_text),
        "prompt": prompt,
    }


def parse_audit_findings(raw_text: str) -> tuple[list[dict[str, Any]], str]:
    """Parse JSON findings from the falsifier response (fail-closed on severity)."""
    text = (raw_text or "").strip()
    if not text:
        return [], "empty_response"
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text).strip()

    obj: Any = None
    try:
        obj = json.loads(text)
    except ValueError:
        s0, e0 = text.find("{"), text.rfind("}")
        if s0 >= 0 and e0 > s0:
            try:
                obj = json.loads(text[s0 : e0 + 1])
            except ValueError:
                obj = None
    if not isinstance(obj, dict) or not isinstance(obj.get("findings"), list):
        return [], "parse_failed"

    parsed: list[dict[str, Any]] = []
    for item in obj["findings"]:
        if not isinstance(item, Mapping):
            continue
        sev_raw = str(item.get("severity") or "").strip().lower()
        recognised = sev_raw in KNOWN_SEVERITIES
        is_err = (sev_raw in ERROR_LEVEL_SEVERITIES) or (not recognised)
        page_val = item.get("page")
        try:
            page_num = int(page_val) if page_val is not None else None
        except (TypeError, ValueError):
            page_num = None
        parsed.append(
            {
                "severity": sev_raw or "unknown",
                "severity_recognised": recognised,
                "is_error": is_err,
                "page": page_num,
                "quote": str(item.get("quote") or "").strip(),
                "record": str(item.get("record") or "").strip(),
                "why": str(item.get("why") or "").strip(),
            }
        )
    return parsed, "parsed"


# ---------------------------------------------------------------------------
# Macro-expanded shadow index: PDF quote -> exact raw paper.tex span
# ---------------------------------------------------------------------------

_SIMPLE_WRAPPER_RE = re.compile(
    r"\\(?:textit|textbf|emph|texttt|textrm|textsf|textsc)\{"
)
_CITE_CMD_RE = re.compile(
    r"\\(?:parencite|textcite|autocite|footcite|citep|citet|cite[a-zA-Z]*)\*?"
    r"(?:\[[^\]]*\]){0,2}\s*\{[^{}]*\}"
)
_REF_CMD_RE = re.compile(
    r"\\(?:ref|eqref|autoref|pageref|cref|Cref)\*?\s*\{[^{}]*\}"
)


def _clean_macro_rendered(val: str) -> str:
    """Convert a ``numbers.tex`` macro body into its PDF-visible string."""
    s = str(val or "")
    s = s.replace("{,}", ",")
    s = s.replace(r"\%", "%")
    s = s.replace(r"\&", "&")
    s = s.replace(r"\_", "_")
    s = s.replace("~", " ")
    s = s.replace("--", "–")
    return s.strip()


def build_macro_expanded_index(
    tex: str, macro_map: Mapping[str, str]
) -> tuple[str, list[int]]:
    """Expand ``\\val{...}`` and light LaTeX punctuation while tracking raw ``tex`` offsets.

    Returns ``(expanded, offset_map)`` where ``len(expanded) == len(offset_map)``
    and ``offset_map[i]`` gives the starting character index in raw ``tex`` that
    produced ``expanded[i]``.
    """
    out_chars: list[str] = []
    offsets: list[int] = []
    n = len(tex)
    i = 0

    def _emit(piece: str, orig_pos: int) -> None:
        for ch in piece:
            out_chars.append(ch)
            offsets.append(orig_pos)

    # Track wrapper braces (from \textit{...}, \textbf{...}, etc.) so we drop
    # only their matching closing '}' without disturbing other braces.
    wrapper_brace_depths: list[int] = []
    brace_depth = 0

    while i < n:
        ch = tex[i]
        # Skip LaTeX comments (unescaped % to end of line).
        if ch == "%" and (i == 0 or tex[i - 1] != "\\"):
            nl = tex.find("\n", i)
            i = n if nl == -1 else nl
            continue

        # \val{key} -> expanded PDF value mapped to the macro's start index.
        if tex.startswith("\\val{", i):
            close = tex.find("}", i + 5)
            if close != -1:
                key = tex[i + 5 : close]
                rendered = _clean_macro_rendered(macro_map.get(key, ""))
                if rendered:
                    _emit(rendered, i)
                else:
                    _emit(tex[i : close + 1], i)
                i = close + 1
                continue

        # Simple formatting wrappers: drop \textit{ and its matching }.
        wm = _SIMPLE_WRAPPER_RE.match(tex, i)
        if wm:
            brace_depth += 1
            wrapper_brace_depths.append(brace_depth)
            i = wm.end()
            continue

        # Escaped punctuation: \%, \&, \_, \$ -> single visible char.
        if ch == "\\" and i + 1 < n and tex[i + 1] in "%&_$#":
            _emit(tex[i + 1], i)
            i += 2
            continue

        # Citations & cross-references -> short space marker so surrounding prose matches.
        if ch == "\\":
            cm = _CITE_CMD_RE.match(tex, i)
            if cm:
                _emit(" ", i)
                i = cm.end()
                continue
            rm = _REF_CMD_RE.match(tex, i)
            if rm:
                _emit("1", i)
                i = rm.end()
                continue

        if ch == "{" and (i == 0 or tex[i - 1] != "\\"):
            brace_depth += 1
            _emit(ch, i)
            i += 1
            continue
        if ch == "}" and (i == 0 or tex[i - 1] != "\\"):
            if wrapper_brace_depths and wrapper_brace_depths[-1] == brace_depth:
                wrapper_brace_depths.pop()
                brace_depth = max(0, brace_depth - 1)
                i += 1
                continue
            brace_depth = max(0, brace_depth - 1)
            _emit(ch, i)
            i += 1
            continue

        # TeX quotes & dashes & non-breaking space.
        if tex.startswith("``", i) or tex.startswith("''", i):
            _emit('"', i)
            i += 2
            continue
        if tex.startswith("---", i):
            _emit("—", i)
            i += 3
            continue
        if tex.startswith("--", i):
            _emit("–", i)
            i += 2
            continue
        if ch == "~":
            _emit(" ", i)
            i += 1
            continue

        _emit(ch, i)
        i += 1

    return "".join(out_chars), offsets


def _normalize_with_map(text: str) -> tuple[str, list[int]]:
    """Normalize whitespace/quotes/dashes to lowercase while preserving char offsets."""
    out: list[str] = []
    omap: list[int] = []
    prev_space = True
    for idx, ch in enumerate(text):
        if ch in "\u2018\u2019`":
            ch = "'"
        elif ch in '\u201c\u201d':
            ch = '"'
        elif ch in "\u2013\u2014\u2212":
            ch = "-"
        elif ch == "\u00a0":
            ch = " "
        if ch.isspace():
            if not prev_space:
                out.append(" ")
                omap.append(idx)
                prev_space = True
            continue
        out.append(ch.lower())
        omap.append(idx)
        prev_space = False
    return "".join(out).strip(), omap


def _protected_tex_regions(tex: str) -> list[tuple[int, int]]:
    """Return raw ``(start, end)`` regions in ``tex`` that must NOT be edited.

    Protects preamble, ``\\begin{tabular}...\\end{tabular}``, ``\\begin{figure}``
    graphics commands, and bibliography blocks. Note that ``\\begin{tablenotes}``
    and ``\\caption{...}`` remain editable prose.
    """
    regions: list[tuple[int, int]] = []
    # Preamble before \begin{document}
    doc_m = re.search(r"\\begin\{document\}", tex)
    if doc_m:
        # Allow \abstract{...} even if placed in preamble (apa7 puts \abstract before \begin{document}!)
        abs_span = _find_abstract_brace_span(tex)
        if abs_span is not None and abs_span[1] <= doc_m.start():
            regions.append((0, abs_span[0]))
            regions.append((abs_span[1], doc_m.end()))
        else:
            regions.append((0, doc_m.end()))

    for env in ("tabular", "tabularx", "longtable", "equation", "align", "align*"):
        for m in re.finditer(
            rf"\\begin\{{{re.escape(env)}\}}[\s\S]*?\\end\{{{re.escape(env)}\}}",
            tex,
        ):
            regions.append((m.start(), m.end()))
    for m in re.finditer(r"\\includegraphics(?:\[[^\]]*\])?\{[^{}]*\}", tex):
        regions.append((m.start(), m.end()))
    for m in re.finditer(r"\\(?:bibliography|printbibliography)\b[^\n]*", tex):
        regions.append((m.start(), m.end()))
    return regions


def _find_abstract_brace_span(tex: str) -> tuple[int, int] | None:
    """Return ``(inner_start, inner_end)`` of ``\\abstract{...}`` or ``\\begin{abstract}...\\end{abstract}``."""
    m = re.search(r"\\begin\{abstract\}([\s\S]*?)\\end\{abstract\}", tex)
    if m:
        return m.start(1), m.end(1)
    m2 = re.search(r"\\abstract\{", tex)
    if not m2:
        return None
    start = m2.end()
    depth = 1
    i = start
    while i < len(tex) and depth > 0:
        if tex[i] == "{" and (i == 0 or tex[i - 1] != "\\"):
            depth += 1
        elif tex[i] == "}" and (i == 0 or tex[i - 1] != "\\"):
            depth -= 1
            if depth == 0:
                return start, i
        i += 1
    return None


def _in_protected_region(pos: int, end: int, protected: Sequence[tuple[int, int]]) -> bool:
    return any(not (end <= ps or pos >= pe) for ps, pe in protected)


def _match_quote_in_expanded(
    expanded: str,
    offset_map: Sequence[int],
    quote: str,
    protected: Sequence[tuple[int, int]],
) -> tuple[int, int] | None:
    """Locate ``quote`` in ``expanded`` and map back to raw ``(tex_start, tex_end)``."""
    q_raw = (quote or "").strip()
    if len(q_raw) < 6 or not expanded or not offset_map:
        return None

    norm_exp, exp_map = _normalize_with_map(expanded)
    norm_q, _ = _normalize_with_map(q_raw)
    if not norm_q:
        return None

    def _to_raw(e_start: int, e_end: int) -> tuple[int, int] | None:
        if e_start < 0 or e_end <= e_start or e_start >= len(offset_map):
            return None
        r_start = offset_map[e_start]
        r_end = offset_map[min(e_end - 1, len(offset_map) - 1)] + 1
        # If r_end landed inside a \val{...} macro, extend to its closing '}'.
        val_open = expanded  # unused, use raw check by caller if needed
        _ = val_open
        if _in_protected_region(r_start, r_end, protected):
            return None
        return r_start, r_end

    # Tier 1: exact normalized substring match (skipping protected matches).
    search_from = 0
    while True:
        idx = norm_exp.find(norm_q, search_from)
        if idx == -1:
            break
        e_start = exp_map[idx]
        e_end = exp_map[min(idx + len(norm_q) - 1, len(exp_map) - 1)] + 1
        mapped = _to_raw(e_start, e_end)
        if mapped is not None:
            return mapped
        search_from = idx + 1

    # Tier 2: ordered token anchor regex (handles hyphenation, citation insertions,
    # and minor PDF punctuation/rounding differences).
    tokens = re.findall(r"[a-z0-9]+(?:\.[0-9]+)?", norm_q)
    # Prefer informative tokens (length >= 3 or numeric).
    anchors = [t for t in tokens if len(t) >= 3 or any(c.isdigit() for c in t)]
    if len(anchors) >= 3:
        chosen = anchors[:10]
        pat = r"[\s\S]{0,90}?".join(re.escape(tok) for tok in chosen)
        for m in re.finditer(pat, norm_exp):
            e_start = exp_map[m.start()]
            e_end = exp_map[min(m.end() - 1, len(exp_map) - 1)] + 1
            mapped = _to_raw(e_start, e_end)
            if mapped is not None:
                return mapped

    # Tier 3: best sentence-level token overlap in expanded text.
    q_set = {t for t in tokens if len(t) >= 4 or any(c.isdigit() for c in t)}
    if len(q_set) < 3:
        return None
    best: tuple[float, int, int] | None = None
    for pm in re.finditer(r"[^\n]+(?:\n[^\n]+)*", expanded):
        para = pm.group(0)
        if len(para.strip()) < 20:
            continue
        p_off = pm.start()
        for s_rel, e_rel in _sentence_spans_in_paragraph(para):
            s_abs, e_abs = p_off + s_rel, p_off + e_rel
            mapped = _to_raw(s_abs, e_abs)
            if mapped is None:
                continue
            sent_norm, _ = _normalize_with_map(para[s_rel:e_rel])
            s_tokens = set(re.findall(r"[a-z0-9]+(?:\.[0-9]+)?", sent_norm))
            hits = len(q_set & s_tokens)
            recall = hits / len(q_set)
            if recall >= 0.65 and hits >= 3:
                if best is None or recall > best[0]:
                    best = (recall, mapped[0], mapped[1])
    if best is not None:
        return best[1], best[2]
    return None


def locate_pdf_quote_in_tex(
    tex: str, quote: str, macro_map: Mapping[str, str]
) -> dict[str, Any] | None:
    """Locate a rendered PDF ``quote`` in raw ``paper.tex`` and expand to an editable span.

    Returns ``{"start", "end", "span_text", "mode", "is_abstract", "prefix"}``
    where ``start..end`` is the exact slice of ``tex`` to replace.
    """
    expanded, offset_map = build_macro_expanded_index(tex, macro_map)
    protected = _protected_tex_regions(tex)
    raw_hit = _match_quote_in_expanded(expanded, offset_map, quote, protected)
    if raw_hit is None:
        return None
    q_start, q_end = raw_hit

    # Extend q_end if it fell mid-\val{...} macro.
    val_m = re.search(r"\\val\{[^{}]*\}", tex[max(0, q_end - 80) : min(len(tex), q_end + 120)])
    if val_m:
        abs_vs = max(0, q_end - 80) + val_m.start()
        abs_ve = max(0, q_end - 80) + val_m.end()
        if abs_vs < q_end < abs_ve:
            q_end = abs_ve

    abs_span = _find_abstract_brace_span(tex)
    is_abstract = bool(abs_span and abs_span[0] <= q_start and q_end <= abs_span[1])

    # Determine safe container bounds (never cross \abstract{...}, \begin{tablenotes}, \caption{...}, or \n\n).
    bound_lo = abs_span[0] if is_abstract and abs_span else 0
    bound_hi = abs_span[1] if is_abstract and abs_span else len(tex)

    p_start = tex.rfind("\n\n", bound_lo, q_start)
    p_start = bound_lo if p_start == -1 else p_start + 2
    p_end = tex.find("\n\n", q_end, bound_hi)
    p_end = bound_hi if p_end == -1 else p_end

    # Narrow further if inside \begin{tablenotes}...\end{tablenotes} or single \item line.
    para = tex[p_start:p_end]
    if "\\begin{tablenotes}" in para or "\\end{tablenotes}" in para or "\\item" in para:
        line_start = tex.rfind("\n", p_start, q_start)
        line_start = p_start if line_start == -1 else line_start + 1
        line_end = tex.find("\n", q_end, p_end)
        line_end = p_end if line_end == -1 else line_end
        p_start, p_end = line_start, line_end
        para = tex[p_start:p_end]

    # Preserve leading structural markers (\item \textit{Note.} , \section{...}, \caption{)
    lead_skip = 0
    for pat in (
        r"^[ \t]*\\item\s+\\textit\{Note\.\}\s*",
        r"^[ \t]*\\item\s+",
        r"^[ \t]*\\(?:sub)*section\*?\{[^{}]*\}[ \t]*\n+",
    ):
        pm = re.match(pat, para[lead_skip:])
        if pm and (p_start + lead_skip + pm.end()) <= q_start:
            lead_skip += pm.end()
    # If inside \caption{...}, stay strictly inside the caption braces.
    cap_m = re.match(r"^[ \t]*\\caption\{", para[lead_skip:])
    if cap_m and (p_start + lead_skip + cap_m.end()) <= q_start:
        cap_inner_start = p_start + lead_skip + cap_m.end()
        depth = 1
        ci = cap_inner_start
        while ci < p_end and depth > 0:
            if tex[ci] == "{" and (ci == 0 or tex[ci - 1] != "\\"):
                depth += 1
            elif tex[ci] == "}" and (ci == 0 or tex[ci - 1] != "\\"):
                depth -= 1
                if depth == 0:
                    p_start, p_end = cap_inner_start, ci
                    lead_skip = 0
                    break
            ci += 1

    p_start += lead_skip
    para = tex[p_start:p_end]
    # Never include trailing \end{...} or \begin{...} lines inside the editable paragraph.
    end_env_m = re.search(r"\n[ \t]*\\(?:begin|end)\{[a-zA-Z*]+\}", para)
    if end_env_m and (p_start + end_env_m.start()) >= q_end:
        p_end = p_start + end_env_m.start()
        para = tex[p_start:p_end]
    if not para.strip():
        return None

    rel_s = max(0, q_start - p_start)
    rel_e = min(len(para), q_end - p_start)
    sent_spans = _sentence_spans_in_paragraph(para)
    covering = [(s, e) for s, e in sent_spans if not (e <= rel_s or s >= rel_e)]
    if len(covering) == 1:
        s, e = covering[0]
        abs_s, abs_e = p_start + s, p_start + e
        mode = "sentence"
    else:
        lead_ws = len(para) - len(para.lstrip())
        trail_ws = len(para) - len(para.rstrip())
        abs_s = p_start + lead_ws
        abs_e = p_end - trail_ws
        mode = "paragraph"

    if abs_e <= abs_s or _in_protected_region(abs_s, abs_e, protected):
        return None
    span_text = tex[abs_s:abs_e]
    # Refuse spans containing structural LaTeX environment commands.
    if re.search(r"\\(?:begin|end)\{(?:table|tabular|figure|document|abstract)\b", span_text):
        return None
    return {
        "start": abs_s,
        "end": abs_e,
        "span_text": span_text,
        "mode": mode,
        "is_abstract": is_abstract,
    }


# ---------------------------------------------------------------------------
# Provider calls (DeepSeek Flash / OpenAI / Anthropic / Gemini)
# ---------------------------------------------------------------------------


def _call_llm_text(
    *,
    provider: str,
    model: str,
    prompt: str,
    system_prompt: str | None = None,
    max_tokens: int = 16384,
    agent_label: str = "pdf_falsifier_repair",
    pdf_path: Path | None = None,
    use_native_pdf: bool = True,
    config: Mapping[str, Any] | None = None,
) -> tuple[str, str | None, TokenUsage]:
    """Execute one LLM completion with native-PDF multimodal support on Anthropic + streaming."""
    prov = (provider or "deepseek").strip().lower()
    if prov == "anthropic":
        from src.claude_cli_backend import call_claude_detailed, resolve_claude_backend

        if resolve_claude_backend(config) == "cli":
            cli_res = call_claude_detailed(
                prompt=prompt,
                model=model,
                system_prompt=system_prompt or "",
                backend="cli",
                config=config,
                max_tokens=int(max_tokens),
                pdf_path=(
                    pdf_path
                    if (
                        use_native_pdf
                        and pdf_path is not None
                        and pdf_path.is_file()
                        and pdf_path.stat().st_size > 100
                    )
                    else None
                ),
                unsupported_param_policy="warn",
            )
            meta = cli_res.metadata
            usage = TokenUsage(
                agent=agent_label,
                model=meta.actual_model or model,
                provider="anthropic",
                prompt_tokens=meta.total_prompt_tokens,
                completion_tokens=meta.output_tokens,
                cached_prompt_tokens=meta.cache_read_input_tokens,
                cache_creation_tokens=meta.cache_creation_input_tokens,
                timestamp=meta.timestamp,
                backend="cli",
                billing_mode="subscription_included",
                estimated_api_equivalent_cost_usd=meta.estimated_api_equivalent_cost_usd,
                request_id=meta.request_id,
                claude_code_version=meta.claude_code_version,
            )
            return cli_res.text, meta.stop_reason, usage

        import base64
        import anthropic  # type: ignore[import-not-found]

        client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
        user_content: Any = prompt
        if (
            use_native_pdf
            and pdf_path is not None
            and pdf_path.is_file()
            and pdf_path.stat().st_size > 100
        ):
            pdf_b64 = base64.b64encode(pdf_path.read_bytes()).decode("ascii")
            split_marker = "\n\n=== MANUSCRIPT PDF TEXT (EXTRACTED BY PAGE) ===\n"
            if split_marker in prompt:
                static_prefix, dyn_pdf_txt = prompt.split(split_marker, 1)
                user_content = [
                    {
                        "type": "text",
                        "text": static_prefix,
                        "cache_control": {"type": "ephemeral"},
                    },
                    {
                        "type": "document",
                        "source": {
                            "type": "base64",
                            "media_type": "application/pdf",
                            "data": pdf_b64,
                        },
                        "cache_control": {"type": "ephemeral"},
                    },
                    {
                        "type": "text",
                        "text": "=== MANUSCRIPT PDF TEXT (EXTRACTED BY PAGE) ===\n" + dyn_pdf_txt,
                    },
                ]
            else:
                user_content = [
                    {
                        "type": "text",
                        "text": prompt,
                        "cache_control": {"type": "ephemeral"},
                    },
                    {
                        "type": "document",
                        "source": {
                            "type": "base64",
                            "media_type": "application/pdf",
                            "data": pdf_b64,
                        },
                        "cache_control": {"type": "ephemeral"},
                    },
                ]
        req: dict[str, Any] = {
            "model": model,
            "max_tokens": int(max_tokens),
            "messages": [{"role": "user", "content": user_content}],
        }
        if system_prompt:
            req["system"] = system_prompt
        with client.messages.stream(**req) as stream:
            msg = stream.get_final_message()
        text = "".join(
            getattr(b, "text", "") or ""
            for b in getattr(msg, "content", [])
            if getattr(b, "type", None) == "text"
        )
        usage = extract_usage(msg, agent_label, model, "anthropic")
        usage.timestamp = datetime.now(timezone.utc).isoformat()
        return text, getattr(msg, "stop_reason", None), usage

    import openai  # type: ignore[import-not-found]

    if prov == "gemini":
        api_key = os.environ["GEMINI_API_KEY"]
        base_url = "https://generativelanguage.googleapis.com/v1beta/openai/"
    elif prov == "openai":
        api_key = os.environ["OPENAI_API_KEY"]
        base_url = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")
    else:
        api_key = os.environ["DEEPSEEK_API_KEY"]
        base_url = os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com")

    client = openai.OpenAI(api_key=api_key, base_url=base_url)
    messages: list[dict[str, str]] = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": prompt})

    is_reasoning = any(tok in model.lower() for tok in ("reasoner", "v4-pro", "r1", "flash"))
    eff_max = max(int(max_tokens), 65536) if (prov == "deepseek" and is_reasoning and max_tokens >= 16000) else (
        max(int(max_tokens), 16384) if (prov == "deepseek" and is_reasoning) else int(max_tokens)
    )
    kwargs: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": eff_max,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if not (prov == "deepseek" and is_reasoning):
        kwargs["temperature"] = 0.0

    last_exc: Exception | None = None
    text_parts: list[str] = []
    stop_reason: str | None = None
    last_usage_chunk: Any = None
    for attempt in range(3):
        text_parts = []
        stop_reason = None
        last_usage_chunk = None
        try:
            stream = client.chat.completions.create(**kwargs)
            for chunk in stream:
                if getattr(chunk, "usage", None) is not None:
                    last_usage_chunk = chunk
                choices = getattr(chunk, "choices", None) or []
                if choices:
                    delta = getattr(choices[0], "delta", None)
                    if delta is not None and getattr(delta, "content", None):
                        text_parts.append(str(delta.content))
                    fr = getattr(choices[0], "finish_reason", None)
                    if fr:
                        stop_reason = str(fr)
            last_exc = None
            text = "".join(text_parts)
            # DeepSeek reasoning models occasionally exhaust max_tokens inside
            # chain-of-thought on long clean PDFs, returning empty content with
            # finish_reason="length". Retry once with an explicit brevity nudge.
            if (not text.strip() or stop_reason == "length") and attempt < 2:
                retry_msgs = list(messages)
                retry_msgs[-1] = {
                    "role": "user",
                    "content": retry_msgs[-1]["content"]
                    + "\n\nCRITICAL: Keep internal reasoning very brief and emit ONLY the final JSON object immediately.",
                }
                kwargs["messages"] = retry_msgs
                time.sleep(1.5)
                continue
            break
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            if attempt < 2:
                time.sleep(2.0 * (attempt + 1))
    if last_exc is not None:
        raise last_exc

    text = "".join(text_parts)
    if last_usage_chunk is not None:
        usage = extract_usage(last_usage_chunk, agent_label, model, prov)
    else:
        usage = TokenUsage(agent=agent_label, model=model, provider=prov)
    usage.timestamp = datetime.now(timezone.utc).isoformat()
    return text, stop_reason, usage


def _record_usage(ctx: Any, output_dir: str, usage: TokenUsage) -> None:
    if ctx is not None and hasattr(ctx, "token_usage") and isinstance(ctx.token_usage, list):
        ctx.token_usage.append(usage)
    tu_path = os.path.join(output_dir, "token_usage.jsonl")
    try:
        row = {
            "agent": usage.agent,
            "model": usage.model,
            "provider": usage.provider,
            "prompt_tokens": usage.prompt_tokens,
            "completion_tokens": usage.completion_tokens,
            "cached_prompt_tokens": usage.cached_prompt_tokens,
            "reasoning_tokens": getattr(usage, "reasoning_tokens", 0),
            "stage": "PipelineState.FINALIZING",
            "timestamp": usage.timestamp,
            "cache_creation_tokens": usage.cache_creation_tokens,
            "total_tokens": usage.prompt_tokens + usage.completion_tokens,
        }
        with open(tu_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(row) + "\n")
    except OSError:
        pass


# ---------------------------------------------------------------------------
# Main Post-Compile PDF Falsifier + Surgical Repair Loop
# ---------------------------------------------------------------------------


def _resolve_loop_config(config: Mapping[str, Any] | None) -> dict[str, Any]:
    v7_cfg = (config or {}).get("v7") or {}
    pfr_cfg = v7_cfg.get("pdf_falsifier_repair") if isinstance(v7_cfg, Mapping) else None
    if not isinstance(pfr_cfg, Mapping):
        pfr_cfg = {}
    enabled = bool(pfr_cfg.get("enabled", False))
    max_passes = max(1, min(int(pfr_cfg.get("max_passes", 2) or 2), 3))
    max_findings = max(1, min(int(pfr_cfg.get("max_findings_per_pass", 8) or 8), 16))
    prov = str(pfr_cfg.get("provider") or "").strip().lower()
    model = str(pfr_cfg.get("model") or "").strip()
    if not prov or not model:
        try:
            spec = resolve_provider_for_stage("micro_falsifier", dict(config or {}))
            prov = prov or spec.provider
            model = model or spec.model
        except Exception:  # noqa: BLE001
            prov = prov or "deepseek"
            model = model or "deepseek-flash"
    return {
        "enabled": enabled,
        "max_passes": max_passes,
        "max_findings_per_pass": max_findings,
        "provider": prov,
        "model": model,
    }


def _to_micro_finding(f: Mapping[str, Any]) -> dict[str, Any]:
    """Adapt a PDF falsifier finding into ``repair_span_with_locks`` finding shape."""
    why = str(f.get("why") or "").strip()
    rec = str(f.get("record") or "").strip()
    return {
        "severity": "error",
        "category": "pdf_falsifier_contradiction",
        "verbatim_quote": str(f.get("quote") or "").strip(),
        "artifact_path": rec[:300],
        "contradiction": why,
        "suggested_fix": (
            f"Align this sentence strictly with the verified record ({rec[:260]}). "
            "If a cited \\val{...} macro renders the wrong number or unit (such as 0.04% for a 4.36% rate "
            "or a count macro used as a scale median), replace it with a verified \\val{...} key from the "
            "allowed list or remove the wrong macro and state the verified claim cleanly without introducing raw digits."
        ),
    }


def _repair_single_pass(
    *,
    tex: str,
    error_findings: Sequence[Mapping[str, Any]],
    macro_map: Mapping[str, str],
    allowed_keys: Sequence[str],
    repair_fn: Callable[[str], str],
    max_findings: int = 8,
    rewrites_log_path: str | None = None,
) -> tuple[str, list[dict[str, Any]], list[dict[str, Any]]]:
    """Anchor & surgically repair error-level findings on ``tex`` (bottom-to-top)."""
    anchored_groups: dict[tuple[int, int], dict[str, Any]] = {}
    unanchored: list[dict[str, Any]] = []

    for f in list(error_findings)[:max_findings]:
        quote = str(f.get("quote") or "").strip()
        loc = locate_pdf_quote_in_tex(tex, quote, macro_map)
        if loc is None:
            unanchored.append(
                {
                    "page": f.get("page"),
                    "quote": quote[:160],
                    "why": str(f.get("why") or "")[:200],
                    "reason": "quote could not be anchored to editable prose in paper.tex",
                }
            )
            continue
        key = (int(loc["start"]), int(loc["end"]))
        # Merge overlapping spans into one paragraph-safe span if needed.
        merged_key = None
        for ek in list(anchored_groups.keys()):
            if not (key[1] <= ek[0] or key[0] >= ek[1]):
                merged_key = ek
                break
        if merged_key is not None:
            grp = anchored_groups.pop(merged_key)
            new_s = min(merged_key[0], key[0])
            new_e = max(merged_key[1], key[1])
            grp["start"] = new_s
            grp["end"] = new_e
            grp["span_text"] = tex[new_s:new_e]
            grp["mode"] = "paragraph" if (new_s != key[0] or new_e != key[1]) else grp["mode"]
            grp["findings"].append(f)
            anchored_groups[(new_s, new_e)] = grp
        else:
            anchored_groups[key] = {**loc, "findings": [f]}

    # Apply edits from bottom to top so string offsets stay valid.
    new_tex = tex
    repairs_log: list[dict[str, Any]] = []
    for (span_s, span_e), grp in sorted(anchored_groups.items(), key=lambda kv: -kv[0][0]):
        span_text = grp["span_text"]
        micro_findings = [_to_micro_finding(f) for f in grp["findings"]]
        # Allow key swap whenever the span contains \val{} macros (so wrong/misscaled
        # macros like minority_pct or observed.0.1 can be swapped or cleanly removed).
        has_val = bool(_VAL_MACRO_RE.search(span_text))
        rep = repair_span_with_locks(
            span_text,
            micro_findings,
            repair_call=repair_fn,
            allowed_keys=allowed_keys,
            macro_map=macro_map,
            is_abstract=bool(grp.get("is_abstract")),
            mode=str(grp.get("mode") or "sentence"),
            rewrites_log_path=rewrites_log_path,
            where="post_compile_pdf_falsifier",
            force_allow_key_swap=has_val,
        )
        entry: dict[str, Any] = {
            "mode": grp.get("mode"),
            "is_abstract": bool(grp.get("is_abstract")),
            "n_findings": len(grp["findings"]),
            "quotes": [str(f.get("quote") or "")[:120] for f in grp["findings"]],
            "accepted": bool(rep.get("accepted")),
            "reasons": list(rep.get("reasons") or []),
        }
        if rep.get("accepted"):
            repaired_span = str(rep.get("restored") or "")
            # Ensure no inline unescaped % right after \val{...}
            repaired_span, _esc_report = escape_specials(repaired_span)
            # Double-check zero newly introduced lowercase sentence starts.
            orig_lc = {(x["word"], x["snippet"][:60]) for x in _lowercase_starts_in_span(span_text)}
            new_lc = [
                x
                for x in _lowercase_starts_in_span(repaired_span)
                if (x["word"], x["snippet"][:60]) not in orig_lc
            ]
            if new_lc:
                entry["accepted"] = False
                entry["reasons"].append(
                    "rejected post-repair lowercase sentence start: "
                    + ", ".join(repr(x["word"]) for x in new_lc[:3])
                )
            elif repaired_span != span_text:
                new_tex = new_tex[:span_s] + repaired_span + new_tex[span_e:]
                entry["changed"] = True
                entry["before_preview"] = span_text[:200]
                entry["after_preview"] = repaired_span[:200]
            else:
                entry["changed"] = False
        repairs_log.append(entry)

    return new_tex, repairs_log, unanchored


def run_pdf_falsifier_repair_loop(
    output_dir: str,
    config: Mapping[str, Any] | None,
    *,
    compile_fn: Callable[[], Mapping[str, Any]],
    log: Callable[[str], None] = lambda _msg: None,
    ctx: Any = None,
    audit_call: Callable[[str], tuple[str, str | None, TokenUsage]] | None = None,
    repair_call: Callable[[str], tuple[str, TokenUsage]] | None = None,
    force_enable: bool = False,
    max_passes_override: int | None = None,
) -> dict[str, Any]:
    """Run the bounded post-compile PDF falsifier + surgical repair loop.

    Parameters
    ----------
    output_dir:
        Run output directory containing compiled ``paper.pdf``, ``paper.tex``,
        ``numbers.tex``, ``results.json``, and ``data_report.json``.
    config:
        Pipeline configuration dict (reads ``v7.pdf_falsifier_repair``).
    compile_fn:
        Zero-argument callable that compiles ``output_dir/paper.tex`` to
        ``paper.pdf`` and returns a compile record dict with boolean ``"clean"``.
    log:
        Logging callback (matching ``finalize_manuscript``).
    ctx:
        Optional ``PipelineContext`` for metering usage to ``ctx.token_usage``.
    audit_call / repair_call:
        Optional dependency-injected LLM callables for offline unit testing.
    force_enable:
        Force execution even when ``v7.pdf_falsifier_repair.enabled`` is false
        (used by standalone replay scripts).
    """
    cfg = _resolve_loop_config(config)
    if not cfg["enabled"] and not force_enable:
        return {"ran": False, "why": "v7.pdf_falsifier_repair.enabled is false"}

    max_passes = (
        max(1, min(int(max_passes_override), 3))
        if max_passes_override is not None
        else cfg["max_passes"]
    )
    provider = cfg["provider"]
    model = cfg["model"]
    max_findings = cfg["max_findings_per_pass"]

    tex_path = Path(output_dir) / "paper.tex"
    pdf_path = Path(output_dir) / "paper.pdf"
    if not tex_path.is_file() or not pdf_path.is_file():
        return {"ran": False, "why": "paper.tex or paper.pdf missing"}

    macro_map = build_macro_lookup(output_dir=output_dir)
    allowed_keys = sorted(macro_map.keys())
    pricing = load_pricing(dict(config or {})) if config else {}
    rewrites_log_path = os.path.join(output_dir, "rewrites.json")

    usages: list[TokenUsage] = []

    from src.claude_cli_backend import resolve_claude_backend

    cli_mode = provider == "anthropic" and resolve_claude_backend(config) == "cli"
    default_native_pdf = not cli_mode
    use_native_pdf = bool(
        ((config or {}).get("v7") or {}).get("pdf_falsifier_repair", {}).get("native_pdf", default_native_pdf)
        if isinstance(((config or {}).get("v7") or {}).get("pdf_falsifier_repair"), Mapping)
        else default_native_pdf
    )

    def _default_audit(prompt: str) -> tuple[str, str | None, TokenUsage]:
        return _call_llm_text(
            provider=provider,
            model=model,
            prompt=prompt,
            max_tokens=16384,
            agent_label="pdf_falsifier_audit",
            pdf_path=pdf_path if provider == "anthropic" else None,
            use_native_pdf=use_native_pdf,
            config=config,
        )

    def _default_repair(prompt: str) -> tuple[str, TokenUsage]:
        text, _stop, usage = _call_llm_text(
            provider=provider,
            model=model,
            prompt=prompt,
            system_prompt=(
                "You are a precise scientific editor repairing factual contradictions in LaTeX prose. "
                "Follow every token-lock rule strictly. Return ONLY the revised LaTeX span."
            ),
            max_tokens=4096,
            agent_label="pdf_falsifier_repair",
            config=config,
        )
        return text, usage

    do_audit = audit_call or _default_audit
    do_repair_raw = repair_call or _default_repair

    def _repair_wrapper(prompt: str) -> str:
        text, usage = do_repair_raw(prompt)
        usages.append(usage)
        _record_usage(ctx, output_dir, usage)
        return text

    passes_log: list[dict[str, Any]] = []
    total_repairs_applied = 0
    last_compile: dict[str, Any] | None = None
    final_errors: int | None = None
    final_warnings: int | None = None
    stopped_reason = "max_passes_reached"

    for pass_idx in range(1, max_passes + 1):
        try:
            payload = build_pdf_audit_prompt(output_dir)
        except Exception as exc:  # noqa: BLE001
            passes_log.append({"pass": pass_idx, "error": f"payload_failed: {exc}"})
            stopped_reason = "payload_failed"
            break

        try:
            raw_resp, stop_reason, audit_usage = do_audit(payload["prompt"])
            usages.append(audit_usage)
            _record_usage(ctx, output_dir, audit_usage)
        except Exception as exc:  # noqa: BLE001
            passes_log.append({"pass": pass_idx, "error": f"audit_call_failed: {exc}"})
            stopped_reason = "audit_call_failed"
            log(f"Finalize (d3): PDF falsifier pass {pass_idx} failed: {exc}")
            break

        findings, parse_status = parse_audit_findings(raw_resp)
        err_findings = [f for f in findings if f.get("is_error")]
        warn_findings = [f for f in findings if f.get("severity") == "warning"]
        final_errors = len(err_findings)
        final_warnings = len(warn_findings)

        pass_entry: dict[str, Any] = {
            "pass": pass_idx,
            "stop_reason": stop_reason,
            "parse_status": parse_status,
            "n_errors": len(err_findings),
            "n_warnings": len(warn_findings),
            "error_findings": err_findings[:max_findings],
            "repairs": [],
            "unanchored": [],
            "recompiled": False,
            "rolled_back": False,
        }
        log(
            f"Finalize (d3): PDF falsifier pass {pass_idx} ({provider}:{model}): "
            f"{len(err_findings)} error(s), {len(warn_findings)} warning(s) (parse={parse_status})"
        )

        if parse_status != "parsed":
            passes_log.append(pass_entry)
            stopped_reason = parse_status
            break

        if not err_findings:
            passes_log.append(pass_entry)
            stopped_reason = "clean"
            break

        tex_before = tex_path.read_text(encoding="utf-8")
        tex_after, repairs_log, unanchored = _repair_single_pass(
            tex=tex_before,
            error_findings=err_findings,
            macro_map=macro_map,
            allowed_keys=allowed_keys,
            repair_fn=_repair_wrapper,
            max_findings=max_findings,
            rewrites_log_path=rewrites_log_path,
        )
        pass_entry["repairs"] = repairs_log
        pass_entry["unanchored"] = unanchored
        n_changed = sum(1 for r in repairs_log if r.get("accepted") and r.get("changed"))

        if n_changed == 0 or tex_after == tex_before:
            passes_log.append(pass_entry)
            stopped_reason = "no_applicable_repairs"
            log(
                f"Finalize (d3): pass {pass_idx} made 0 applicable repairs "
                f"(unanchored={len(unanchored)}); stopping loop"
            )
            break

        # Write candidate paper.tex and recompile; roll back if compile is not clean!
        tex_path.write_text(tex_after, encoding="utf-8")
        comp_rec = dict(compile_fn() or {})
        pass_entry["recompiled"] = True
        pass_entry["compile_clean"] = bool(comp_rec.get("clean"))
        if not comp_rec.get("clean"):
            tex_path.write_text(tex_before, encoding="utf-8")
            rollback_comp = dict(compile_fn() or {})
            last_compile = rollback_comp
            pass_entry["rolled_back"] = True
            pass_entry["rollback_compile_clean"] = bool(rollback_comp.get("clean"))
            passes_log.append(pass_entry)
            stopped_reason = "compile_rollback"
            log(
                f"Finalize (d3): pass {pass_idx} recompile failed; rolled back "
                f"{n_changed} repair(s) to preserve clean PDF"
            )
            break

        last_compile = comp_rec
        total_repairs_applied += n_changed
        passes_log.append(pass_entry)
        log(
            f"Finalize (d3): pass {pass_idx} applied {n_changed} surgical repair(s) "
            f"and recompiled paper.pdf cleanly"
        )

    total_cost = sum(float(cost_usd(u, pricing) or 0.0) for u in usages)
    report: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "ran": True,
        "provider": provider,
        "model": model,
        "max_passes": max_passes,
        "passes_executed": len(passes_log),
        "stopped_reason": stopped_reason,
        "initial_errors": passes_log[0].get("n_errors") if passes_log else None,
        "final_errors_observed": final_errors,
        "final_warnings_observed": final_warnings,
        "total_repairs_applied": total_repairs_applied,
        "clean_on_last_audit": stopped_reason == "clean",
        "usage": {
            "n_calls": len(usages),
            "prompt_tokens": sum(u.prompt_tokens for u in usages),
            "cached_prompt_tokens": sum(u.cached_prompt_tokens for u in usages),
            "completion_tokens": sum(u.completion_tokens for u in usages),
            "cost_usd": round(total_cost, 6),
        },
        "passes": passes_log,
    }
    if last_compile is not None:
        report["last_compile"] = copy.deepcopy(last_compile)

    try:
        (Path(output_dir) / REPORT_FILENAME).write_text(
            json.dumps(report, indent=2) + "\n", encoding="utf-8"
        )
    except OSError:
        pass
    return report
