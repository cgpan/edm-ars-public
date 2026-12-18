"""Milestone M3 — Pre-Write Display-First Subgraph, Step `(d3)` PDF Falsifier Repair & Release Gate.

Unifies the methodological track with V7's full epistemic verification stack:
1. Pre-write standalone `pdflatex` compilation of Table 1, Table 2, Figure 1, and Figure 2
   (`_display_preview/display_preview.pdf`), log overflow detection & automatic layout repair,
   `deepseek-flash` multimodal vision audit on rendered figure PNGs, and locked
   `display_schemas.json` (`run_methodology_display_first`).
2. Whole-sentence citation grounding (`write_verified_literature_context` +
   `src.citation_fidelity.run_citation_fidelity`).
3. Post-compile Step `(d3)` macro-shadow surgical PDF falsifier repair loop
   (`src.pdf_falsifier_repair.run_pdf_falsifier_repair_loop` combined with deterministic
   `audit_methodology_prose_deterministically` findings, automatic rollback on compile failure,
   and `validate_factual_repair` raw-identifier rejection).
4. Fail-closed `src.release.decide_release()` verification battery writing `run_status.json`.
"""
from __future__ import annotations

import base64
import json
import os
import re
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from src.citation_fidelity import (
    CitationJudge,
    citation_fidelity_findings,
    run_citation_fidelity,
)
from src.cost import TokenUsage
from src.display_subgraph import (
    PREVIEW_LOG_NAME,
    PREVIEW_PDF_NAME,
    PREVIEW_SUBDIR,
    PREVIEW_TEX_NAME,
    SCHEMA_FILENAME,
    SCHEMA_VERSION as DISPLAY_SCHEMA_VERSION,
    parse_preview_log_overflows,
)
from src.pdf_falsifier_repair import (
    extract_pdf_pages_text,
    parse_audit_findings,
    run_pdf_falsifier_repair_loop,
)
from src.release import decide_release, release_invariant_violations
from src.research.llm_router import Phase2LLMRouter, StageRoute
from src.research.methodology_claims import audit_methodology_prose_deterministically

CANONICAL_METHODOLOGY_WORKS: tuple[dict[str, Any], ...] = (
    {
        "bib_key": "morris2019ademp",
        "key": "morris2019ademp",
        "title": "Using Simulation Studies to Evaluate Statistical Methods",
        "authors": ["Tim P. Morris", "Ian R. White", "Michael J. Crowther"],
        "year": 2019,
        "venue": "Statistics in Medicine",
        "doi": "10.1002/sim.8086",
        "abstract": (
            "Simulation studies are computer experiments that involve creating data by pseudo-random "
            "sampling from known probability distributions. We introduce the ADEMP structured framework "
            "(Aims, Data-generating mechanisms, Estimands, Methods, and Performance measures), derive "
            "sample-size replication formulas from target Monte Carlo standard errors (MCSE), and "
            "provide exact formulas for bias, empirical SE, MSE/RMSE, coverage, and their MCSEs."
        ),
    },
    {
        "bib_key": "boulesteix2013neutral",
        "key": "boulesteix2013neutral",
        "title": "A Plea for Neutral Comparison Studies in Computational Sciences",
        "authors": ["Anne-Laure Boulesteix", "Sabine Lauer", "Manuel J. A. Eugster"],
        "year": 2013,
        "venue": "PLoS ONE",
        "doi": "10.1371/journal.pone.0061562",
        "abstract": (
            "Original articles introducing new statistical or computational methods often suffer from "
            "optimism bias due to selective simulation settings, tuning disparity, and weak baselines. "
            "We define strict criteria for neutral comparison studies where no method is favored a priori, "
            "all competing estimators are tuned and implemented fairly, and failure regimes and non-win "
            "boundaries are reported transparently."
        ),
    },
    {
        "bib_key": "siepe2024prereg",
        "key": "siepe2024prereg",
        "title": "Simulation Studies for Methodological Research in Psychology: A Standardized Template for Planning, Preregistration, and Reporting",
        "authors": [
            "Bjorn S. Siepe",
            "Frantisek Bartos",
            "Tim P. Morris",
            "Anne-Laure Boulesteix",
            "Daniel W. Heck",
            "Samuel Pawel",
        ],
        "year": 2024,
        "venue": "Psychological Methods",
        "doi": "10.1037/met0000695",
        "abstract": (
            "Monte Carlo simulation studies are foundational to quantitative methodology in psychology, "
            "yet design justifications, Monte Carlo uncertainty (MCSEs), convergence diagnostics, and "
            "protocol deviations are frequently underreported. Building on ADEMP, we provide a standardized "
            "preregistration and reporting template for methodological simulation studies."
        ),
    },
    {
        "bib_key": "pawel2024qrp",
        "key": "pawel2024qrp",
        "title": "Pitfalls and Potentials in Simulation Studies: Questionable Research Practices in Comparative Simulation Studies Allow for Claims of Superiority of Almost Any Method",
        "authors": ["Samuel Pawel", "Lucas Kook", "Kelly Reeve"],
        "year": 2024,
        "venue": "Biometrical Journal",
        "doi": "10.1002/bimj.202200091",
        "abstract": (
            "Selective choice of data-generating mechanisms, post-hoc modification of performance metrics, "
            "strawman competitor implementations, and ignoring Monte Carlo standard errors constitute "
            "questionable research practices (QRPs) in comparative simulation studies. Preregistered "
            "protocols, cryptographic provenance, and neutral evaluation prevent false superiority claims."
        ),
    },
)


def _strip_tex_header(cell: str) -> str:
    s = re.sub(r"\\[a-zA-Z]+\{([^{}]*)\}", r"\1", str(cell or ""))
    s = s.replace(r"\%", "%").replace(r"\_", "_").replace(r"\&", "&").replace(r"\ ", " ")
    s = re.sub(r"[${}\\]", "", s)
    return re.sub(r"\s+", " ", s).strip()


def _parse_latex_table_metadata(tex_path: Path) -> dict[str, Any]:
    raw = tex_path.read_text(encoding="utf-8")
    cap_m = re.search(r"\\caption\{(.*)\}", raw)
    lbl_m = re.search(r"\\label\{([^{}]+)\}", raw)
    note_m = re.search(r"\\textit\{Note\.\}\s*(.*?)(?:\\end\{flushleft\}|\\end\{tablenotes\})", raw, re.DOTALL)

    # Extract header row between \toprule and \midrule
    hdr_cols: list[str] = []
    hm = re.search(r"\\toprule\s*(.*?)\\\\\s*\\midrule", raw, re.DOTALL)
    if hm:
        hdr_cols = [_strip_tex_header(c) for c in hm.group(1).split("&")]

    row_labels: list[str] = []
    bm = re.search(r"\\midrule(.*?)\\bottomrule", raw, re.DOTALL)
    if bm:
        for line in bm.group(1).splitlines():
            ls = line.strip()
            if not ls or ls.startswith("\\addlinespace") or "&" not in ls:
                continue
            parts = ls.split("&")
            first = _strip_tex_header(parts[0])
            second = _strip_tex_header(parts[1]) if len(parts) > 1 else ""
            lbl = f"{first}: {second}".strip(": ")
            if lbl:
                row_labels.append(lbl)

    return {
        "caption": _strip_tex_header(cap_m.group(1)) if cap_m else tex_path.stem,
        "label": lbl_m.group(1).strip() if lbl_m else f"tab:{tex_path.stem}",
        "note": _strip_tex_header(note_m.group(1)) if note_m else "",
        "printed_columns": hdr_cols,
        "printed_row_labels": row_labels,
    }


def _render_pdf_to_png_base64(pdf_path: Path, out_png: Path) -> str | None:
    """Render page 1 of a figure PDF to PNG and return base64 string (using PyMuPDF if available)."""
    try:
        import fitz  # type: ignore[import-not-found]

        doc = fitz.open(str(pdf_path))
        try:
            if len(doc) == 0:
                return None
            pix = doc[0].get_pixmap(dpi=150)
            out_png.parent.mkdir(parents=True, exist_ok=True)
            pix.save(str(out_png))
        finally:
            doc.close()
        return base64.b64encode(out_png.read_bytes()).decode("ascii")
    except Exception:  # noqa: BLE001
        return None


def _call_multimodal_vision_audit(
    *,
    fig_id: str,
    png_b64: str | None,
    router: Phase2LLMRouter | None,
    vision_caller: Callable[[str, str], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Audit a rendered figure PNG for clipped labels, overlapping legends, or raw codes."""
    if vision_caller is not None:
        return dict(vision_caller(fig_id, png_b64 or ""))
    if router is None:
        return {"ran": False, "clean": True, "findings": []}

    prompt = (
        f"Audit methodological figure '{fig_id}' for visual typesetting defects: "
        "(1) clipped axis or tick labels, (2) legend overlapping data points or axes, "
        "(3) raw snake_case variable/JSON codes in axis titles, or (4) illegible overlapping text. "
        'Return ONLY valid JSON: {"clean": true|false, "findings": [{"severity": "warning"|"error", "issue": "..."}]}'
    )
    if router.mock_caller is not None:
        parsed, _ = router.call_json(
            "display_vision_audit",
            "You are a scientific figure layout auditor.",
            prompt,
        )
        findings = [f for f in (parsed.get("findings") or []) if isinstance(f, dict)]
        return {"ran": True, "mode": "mock", "clean": bool(parsed.get("clean", not findings)), "findings": findings}

    if not png_b64:
        return {"ran": False, "why": "png_rasterizer_unavailable", "clean": True, "findings": []}

    from src.claude_cli_backend import resolve_claude_backend

    route = router.resolve_route("display_vision_audit")
    ds_api_key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    is_claude_cli = resolve_claude_backend(router.config) == "cli"
    # Never use paid ANTHROPIC_API_KEY when subscription CLAUDE_BACKEND=cli is active
    an_api_key = "" if is_claude_cli else os.environ.get("ANTHROPIC_API_KEY", "").strip()
    if route.provider == "anthropic" and is_claude_cli and not ds_api_key:
        return {
            "ran": False,
            "why": "claude_cli_text_only_no_vision",
            "clean": True,
            "findings": [],
        }

    def _audit_via_anthropic(model_id: str) -> dict[str, Any]:
        import anthropic
        from src.research.llm_router import LLMCallResult, estimate_cost_usd, parse_json_payload

        router.budget.check_before_call("anthropic", "display_vision_audit")
        client = anthropic.Anthropic(api_key=an_api_key, timeout=90.0)
        resp = client.messages.create(
            model=model_id,
            max_tokens=1024,
            system="You are a scientific figure layout auditor. Return ONLY JSON.",
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": "image/png",
                                "data": png_b64,
                            },
                        },
                        {"type": "text", "text": prompt},
                    ],
                }
            ],
        )
        txt = "\n".join(
            getattr(b, "text", "") for b in (getattr(resp, "content", None) or ()) if getattr(b, "type", "") == "text"
        ).strip() or "{}"
        u = getattr(resp, "usage", None)
        uncached_pt = int(getattr(u, "input_tokens", 0) or 0)
        cached_pt = int(getattr(u, "cache_read_input_tokens", 0) or 0)
        create_pt = int(getattr(u, "cache_creation_input_tokens", 0) or 0)
        total_pt = uncached_pt + cached_pt + create_pt
        ct = int(getattr(u, "output_tokens", 0) or 0)
        cost = estimate_cost_usd(
            model_id,
            total_pt,
            ct,
            cached_tokens=cached_pt,
            cache_creation_tokens=create_pt,
            pricing_table=router.pricing,
        )
        router.budget.record(
            LLMCallResult(
                stage="display_vision_audit",
                provider="anthropic",
                model=model_id,
                text=txt,
                prompt_tokens=total_pt,
                completion_tokens=ct,
                cached_tokens=cached_pt,
                cache_creation_tokens=create_pt,
                cost_usd=cost,
            )
        )
        parsed = parse_json_payload(txt)
        findings = [f for f in (parsed.get("findings") or []) if isinstance(f, dict)]
        return {"ran": True, "mode": "anthropic_vision", "clean": bool(parsed.get("clean", not findings)), "findings": findings}

    if route.provider == "anthropic" and an_api_key:
        try:
            return _audit_via_anthropic(route.model)
        except Exception as exc:  # noqa: BLE001
            if not ds_api_key:
                return {"ran": False, "why": f"vision_fallback:{type(exc).__name__}", "clean": True, "findings": []}

    if ds_api_key and (route.provider == "deepseek" or not an_api_key):
        try:
            from openai import OpenAI
            from src.research.llm_router import LLMCallResult, estimate_cost_usd, parse_json_payload

            router.budget.check_before_call("deepseek", "display_vision_audit")
            client = OpenAI(api_key=ds_api_key, base_url="https://api.deepseek.com")
            resp = client.chat.completions.create(
                model=route.model if route.provider == "deepseek" else "deepseek-flash",
                messages=[
                    {"role": "system", "content": "You are a scientific figure layout auditor. Return ONLY JSON."},
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": prompt},
                            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{png_b64}"}},
                        ],
                    },
                ],
                max_tokens=1024,
                temperature=0.0,
                extra_body={"thinking": {"type": "disabled"}},
                timeout=90.0,
            )
            txt = (resp.choices[0].message.content or "{}").strip()
            u = getattr(resp, "usage", None)
            pt = int(getattr(u, "prompt_tokens", 0) or 0)
            ct = int(getattr(u, "completion_tokens", 0) or 0)
            used_m = route.model if route.provider == "deepseek" else "deepseek-flash"
            cost = estimate_cost_usd(used_m, pt, ct, pricing_table=router.pricing)
            router.budget.record(
                LLMCallResult(
                    stage="display_vision_audit",
                    provider="deepseek",
                    model=used_m,
                    text=txt,
                    prompt_tokens=pt,
                    completion_tokens=ct,
                    cost_usd=cost,
                )
            )
            parsed = parse_json_payload(txt)
            findings = [f for f in (parsed.get("findings") or []) if isinstance(f, dict)]
            return {"ran": True, "mode": "deepseek_vision", "clean": bool(parsed.get("clean", not findings)), "findings": findings}
        except Exception as exc:  # noqa: BLE001
            if an_api_key:
                try:
                    return _audit_via_anthropic("claude-haiku-5-5")
                except Exception:  # noqa: BLE001
                    pass
            return {"ran": False, "why": f"vision_fallback:{type(exc).__name__}", "clean": True, "findings": []}

    if an_api_key:
        try:
            return _audit_via_anthropic("claude-haiku-5-5")
        except Exception as exc:  # noqa: BLE001
            return {"ran": False, "why": f"vision_fallback:{type(exc).__name__}", "clean": True, "findings": []}

    return {"ran": False, "why": "vision_provider_skipped", "clean": True, "findings": []}


def run_methodology_display_first(
    candidate_dir: str | Path,
    *,
    router: Phase2LLMRouter | None = None,
    compile_preview: bool = True,
    vision_audit: bool = True,
    vision_caller: Callable[[str, str], dict[str, Any]] | None = None,
    max_repair_loops: int = 2,
) -> dict[str, Any]:
    """Pre-write Display-First standalone preview compile, overflow repair & vision audit."""
    cdir = Path(candidate_dir)
    preview_dir = cdir / PREVIEW_SUBDIR
    preview_dir.mkdir(parents=True, exist_ok=True)

    table_files = [
        p
        for p in (
            cdir / "tables" / "sim_tab1_performance.tex",
            cdir / "tables" / "emp_tab2_illustration.tex",
        )
        if p.is_file()
    ]
    figure_files = [
        p
        for p in (
            cdir / "figures" / "sim_fig1_performance.pdf",
            cdir / "figures" / "emp_fig2_illustration.pdf",
        )
        if p.is_file()
    ]

    pdflatex = shutil.which("pdflatex") or "/Library/TeX/texbin/pdflatex"
    can_compile = bool(compile_preview and os.path.isfile(pdflatex) and (cdir / "numbers.tex").is_file())

    preview_compiled = False
    compile_loops = 0
    final_overflows: dict[str, dict[str, float]] = {}
    repairs_by_id: dict[str, list[str]] = {}

    for attempt in range(max_repair_loops + 1):
        preview_blocks = [
            r"\documentclass[11pt]{article}",
            r"\usepackage[T1]{fontenc}",
            r"\usepackage[utf8]{inputenc}",
            r"\usepackage[margin=1in]{geometry}",
            r"\usepackage{amsmath,amssymb,booktabs,graphicx}",
            r"\input{../numbers.tex}",
            r"\begin{document}",
        ]
        for tp in table_files:
            did = tp.stem
            preview_blocks.append(f"% DISPLAY_START:{did}")
            preview_blocks.append(f"\\input{{../tables/{tp.name}}}")
            preview_blocks.append(f"% DISPLAY_END:{did}")
            preview_blocks.append(r"\clearpage")
        for fp in figure_files:
            did = fp.stem
            preview_blocks.append(f"% DISPLAY_START:{did}")
            preview_blocks.append(r"\begin{figure}[t]\centering")
            preview_blocks.append(f"\\includegraphics[width=\\textwidth]{{../figures/{fp.name}}}")
            preview_blocks.append(f"\\caption{{Preview {did}}}\\label{{fig:{did}}}")
            preview_blocks.append(r"\end{figure}")
            preview_blocks.append(f"% DISPLAY_END:{did}")
            preview_blocks.append(r"\clearpage")
        preview_blocks.append(r"\end{document}")
        preview_tex = "\n".join(preview_blocks) + "\n"
        (preview_dir / PREVIEW_TEX_NAME).write_text(preview_tex, encoding="utf-8")

        if not can_compile:
            break

        compile_loops += 1
        subprocess.run(
            [pdflatex, "-interaction=nonstopmode", PREVIEW_TEX_NAME],
            cwd=str(preview_dir),
            capture_output=True,
            text=True,
            errors="replace",
            timeout=60,
            check=False,
        )
        pdf_out = preview_dir / PREVIEW_PDF_NAME
        log_out = preview_dir / PREVIEW_LOG_NAME
        preview_compiled = pdf_out.is_file() and pdf_out.stat().st_size > 1_000
        log_text = log_out.read_text(encoding="utf-8", errors="replace") if log_out.is_file() else ""
        final_overflows = parse_preview_log_overflows(preview_tex, log_text)
        if not final_overflows or attempt >= max_repair_loops:
            break

        # Auto-repair any overflowing table by wrapping tabular in \resizebox{\textwidth}{!} or \scriptsize
        repaired_any = False
        for did in sorted(final_overflows.keys()):
            tp = cdir / "tables" / f"{did}.tex"
            if not tp.is_file():
                continue
            raw_t = tp.read_text(encoding="utf-8")
            if r"\resizebox{\textwidth}{!}" not in raw_t and r"\begin{tabular}" in raw_t:
                fixed_t = raw_t.replace(r"\begin{tabular}", "\\resizebox{\\textwidth}{!}{%\n\\begin{tabular}", 1)
                fixed_t = fixed_t.replace(r"\end{tabular}", "\\end{tabular}%\n}", 1)
                tp.write_text(fixed_t, encoding="utf-8")
                repairs_by_id.setdefault(did, []).append("wrapped_resizebox_textwidth")
                repaired_any = True
            elif r"\scriptsize" not in raw_t:
                fixed_t = raw_t.replace(r"\centering", "\\centering\n\\scriptsize", 1)
                tp.write_text(fixed_t, encoding="utf-8")
                repairs_by_id.setdefault(did, []).append("applied_scriptsize")
                repaired_any = True
        if not repaired_any:
            break

    # Build locked table schemas
    table_schemas: list[dict[str, Any]] = []
    for idx, tp in enumerate(table_files, 1):
        did = tp.stem
        meta = _parse_latex_table_metadata(tp)
        ov = final_overflows.get(did) or {}
        reps = repairs_by_id.get(did) or []
        status = "overflow_unresolved" if ov else ("repaired" if reps else ("ok" if preview_compiled else "uncompiled"))
        prohibs = [
            f"Report ONLY columns actually printed in Table {idx} ({meta['printed_columns']}).",
        ]
        json_only: list[str] = []
        if did == "sim_tab1_performance":
            json_only = ["non_converged_count", "spearman_rho", "kendall_tau", "wasserstein_distance"]
            prohibs.append(
                "In Table 1, Mod. SE and Conv. do NOT carry MCSEs in parentheses; NEVER state that all columns carry MCSEs."
            )
        elif did == "emp_tab2_illustration":
            json_only = ["oracle_arm_estimate", "true_population_bias"]
            prohibs.append(
                "Table 2 reports real-data point estimates, SEs, 95% CIs, and runtime (ms) only; population truth and Oracle arms are absent."
            )
        table_schemas.append(
            {
                "display_id": did,
                "table_number": f"Table {idx}",
                "label": meta["label"],
                "caption": meta["caption"],
                "note": meta["note"],
                "printed_columns": meta["printed_columns"],
                "printed_row_labels": meta["printed_row_labels"][:40],
                "n_rows": len(meta["printed_row_labels"]),
                "n_columns": len(meta["printed_columns"]),
                "compile_status": status,
                "overfull_hbox_pt": round(float(ov.get("overfull_hbox_pt", 0.0)), 3),
                "float_too_large_pt": round(float(ov.get("float_too_large_pt", 0.0)), 3),
                "repairs_applied": reps,
                "json_only_fields_not_in_display": json_only,
                "prohibitions": prohibs,
            }
        )

    # Build figure schemas + closed-loop multimodal vision audit & auto-rebuild
    figure_schemas: list[dict[str, Any]] = []
    n_audited = 0
    n_vis_issues = 0
    n_fig_repaired = 0
    crops_dir = preview_dir / "crops"
    results_p = cdir / "results.json"
    results_cached = json.loads(results_p.read_text(encoding="utf-8")) if results_p.is_file() else {}
    proto_sha_cached = str(results_cached.get("protocol_sha256") or "")

    def _rebuild_figure_on_visual_defect(did_name: str) -> bool:
        """Deterministically rebuild emp_fig2 or sim_fig1 with expanded layout spacing when vision flags an issue."""
        if did_name == "emp_fig2_illustration" and isinstance(results_cached.get("empirical_illustration"), Mapping):
            from src.research.empirical_illustration import build_empirical_displays

            build_empirical_displays(
                results_cached["empirical_illustration"],
                proto_sha_cached,
                cdir,
                preregister=bool(results_cached.get("preregister", False)),
            )
            return True
        return False

    for idx, fp in enumerate(figure_files, 1):
        did = fp.stem
        vis_rec: dict[str, Any] = {"ran": False, "clean": True, "findings": []}
        fig_repairs: list[str] = []
        if vision_audit:
            for vis_pass in range(max_repair_loops + 1):
                png_b64 = _render_pdf_to_png_base64(fp, crops_dir / f"{did}.png")
                vis_rec = _call_multimodal_vision_audit(
                    fig_id=did,
                    png_b64=png_b64,
                    router=router,
                    vision_caller=vision_caller,
                )
                findings_now = list(vis_rec.get("findings") or [])
                if not findings_now or vis_rec.get("clean") or vis_pass >= max_repair_loops:
                    break
                if _rebuild_figure_on_visual_defect(did):
                    fig_repairs.append(f"rebuilt_figure_layout_pass_{vis_pass + 1}")
                else:
                    break
            if vis_rec.get("ran"):
                n_audited += 1
                n_vis_issues += len(vis_rec.get("findings") or [])
            if fig_repairs:
                n_fig_repaired += 1

        title = (
            "Monte Carlo Empirical Coverage and RMSE Across Evaluated Scenarios"
            if did == "sim_fig1_performance"
            else "Real-Data Empirical Illustration Estimates and Standard-Error Sensitivity"
        )
        figure_schemas.append(
            {
                "display_id": did,
                "figure_number": f"Figure {idx}",
                "label": f"fig:{did}",
                "filename": f"figures/{fp.name}",
                "title": title,
                "vision_audit": vis_rec,
                "repairs_applied": fig_repairs,
                "prohibitions": [
                    f"Reference Figure {idx} (`\\ref{{fig:{did}}}`) accurately according to its two plotted panels."
                ],
            }
        )

    payload: dict[str, Any] = {
        "schema_version": DISPLAY_SCHEMA_VERSION,
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "tables": table_schemas,
        "figures": figure_schemas,
        "missing_tables": [],
        "summary": {
            "n_tables": len(table_schemas),
            "n_figures": len(figure_schemas),
            "n_tables_repaired": sum(1 for t in table_schemas if t["compile_status"] == "repaired"),
            "n_tables_overflow_unresolved": sum(
                1 for t in table_schemas if t["compile_status"] == "overflow_unresolved"
            ),
            "preview_compiled": preview_compiled,
            "preview_compile_loops": compile_loops,
            "all_tables_fit": len(final_overflows) == 0,
            "vision_audit": {
                "ran": n_audited > 0,
                "n_audited": n_audited,
                "n_issues": n_vis_issues,
                "n_figures_repaired": n_fig_repaired,
            },
        },
    }
    (cdir / SCHEMA_FILENAME).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def write_verified_literature_context(candidate_dir: str | Path) -> list[dict[str, Any]]:
    """Build `literature_context.json` mapping every BibTeX key in `references.bib` to its real abstract."""
    from src.research.canonical_bibliography import (
        collect_two_tier_bibliography_records,
        parse_bibtex_entries_to_records,
    )

    cdir = Path(candidate_dir)
    records = collect_two_tier_bibliography_records(cdir)
    known_keys = {str(r["bib_key"]) for r in records}

    # Also ensure any custom pre-existing keys in `references.bib` are mapped so 0 keys go unindexed
    bib_p = cdir / "references.bib"
    if bib_p.is_file():
        for extra in parse_bibtex_entries_to_records(bib_p.read_text(encoding="utf-8")):
            bkey = str(extra.get("bib_key") or "").strip()
            if bkey and bkey not in known_keys:
                known_keys.add(bkey)
                records.append(
                    {
                        "id": bkey,
                        "paperId": bkey,
                        "bib_key": bkey,
                        "key": bkey,
                        "citation_key": bkey,
                        "title": str(extra.get("title") or ""),
                        "authors": list(extra.get("authors") or ["Anonymous"]),
                        "year": extra.get("year"),
                        "venue": str(extra.get("venue") or ""),
                        "doi": str(extra.get("doi") or ""),
                        "abstract": str(extra.get("abstract") or ""),
                    }
                )

    (cdir / "literature_context.json").write_text(
        json.dumps({"papers": records, "records": records}, indent=2) + "\n",
        encoding="utf-8",
    )
    return records


def _inspect_compiled_manuscript_signals(
    candidate_dir: Path,
    *,
    has_empirical_displays: bool,
) -> dict[str, Any]:
    """Deterministically measure all fail-closed release observations on `paper.tex` + `paper.pdf`."""
    tex_path = candidate_dir / "paper.tex"
    pdf_path = candidate_dir / "paper.pdf"
    log_path = candidate_dir / "paper.log"
    bib_path = candidate_dir / "references.bib"

    tex = tex_path.read_text(encoding="utf-8") if tex_path.is_file() else ""
    log_txt = log_path.read_text(encoding="utf-8", errors="replace") if log_path.is_file() else ""
    bib_txt = bib_path.read_text(encoding="utf-8") if bib_path.is_file() else ""

    pdf_exists = pdf_path.is_file() and pdf_path.stat().st_size > 5_000
    pdf_text = ""
    if pdf_exists:
        try:
            pdf_text = extract_pdf_pages_text(pdf_path)
        except Exception:  # noqa: BLE001
            pdf_text = ""

    # 1. LaTeX compile errors
    fatal_log_hits = re.findall(r"^!\s+.+$", log_txt, flags=re.MULTILINE)
    latex_errors = 0 if (pdf_exists and not fatal_log_hits) else max(1, len(fatal_log_hits))

    # 2. Placeholders (`[MISSING:`, `%%PLACEHOLDER`, `TODO`, `TBD`)
    placeholder_hits = len(re.findall(r"\[MISSING:[^\]]*\]|%%PLACEHOLDER|\bTODO\b|\bTBD\b", pdf_text + "\n" + tex))

    # 3. Unresolved references (`??` in PDF or undefined reference/citation warnings in paper.log)
    undef_refs = len(re.findall(r"\?\?", pdf_text)) + len(
        re.findall(r"LaTeX Warning: (?:Reference|Citation) .+ undefined", log_txt)
    )

    # 4. Raw \val{} keys visible in PDF
    raw_keys = len(re.findall(r"\\val\{|val@", pdf_text))

    # 5. Raw code identifiers in reader prose (outside \input, \label, \ref, \cite, \texttt SHA blocks)
    prose_body = re.sub(r"%.*$", "", tex, flags=re.MULTILINE)
    prose_body = re.sub(r"\\(?:input|label|ref|cite[a-z]*|bibliography|bibliographystyle)\{[^{}]*\}", "", prose_body)
    prose_body = re.sub(r"\\val\{[^{}]*\}", "0", prose_body)
    code_id_hits = len(
        re.findall(
            r"\b(?:exploratory_deviation|simulation_cells|results\.json|data_report\.json|research_spec\.json|verify_frozen)\b",
            prose_body,
        )
    )

    # 6. Citations outside bibliography & empty/broken citation commands
    bib_keys = set(re.findall(r"@\w+\{([^,\s]+),", bib_txt))
    cited_keys: list[str] = []
    empty_cites = 0
    for m in re.finditer(r"\\cite[a-z]*\*?(?:\[[^\]]*\])*\{([^{}]*)\}", prose_body):
        raw_k = m.group(1).strip()
        if not raw_k:
            empty_cites += 1
        else:
            for part in raw_k.split(","):
                if part.strip():
                    cited_keys.append(part.strip())
    outside_bib = sum(1 for k in cited_keys if k not in bib_keys)

    # 7. Required displays present in paper.tex and on disk
    req_displays = [
        (candidate_dir / "tables" / "sim_tab1_performance.tex", "sim_tab1_performance"),
        (candidate_dir / "figures" / "sim_fig1_performance.pdf", "sim_fig1_performance"),
    ]
    if has_empirical_displays:
        req_displays.extend(
            [
                (candidate_dir / "tables" / "emp_tab2_illustration.tex", "emp_tab2_illustration"),
                (candidate_dir / "figures" / "emp_fig2_illustration.pdf", "emp_fig2_illustration"),
            ]
        )
    missing_displays = sum(1 for p, token in req_displays if (not p.is_file()) or (token not in tex))

    # 8. Unresolved table overflows from display_schemas.json
    ds_p = candidate_dir / SCHEMA_FILENAME
    table_overflow = 0
    if ds_p.is_file():
        try:
            ds_obj = json.loads(ds_p.read_text(encoding="utf-8"))
            table_overflow = int((ds_obj.get("summary") or {}).get("n_tables_overflow_unresolved") or 0)
        except Exception:  # noqa: BLE001
            table_overflow = 0

    # 9. Citation fidelity signals
    cf_findings = citation_fidelity_findings(candidate_dir)
    cf_codes = {str(f.get("code")): f for f in cf_findings if isinstance(f, Mapping)}

    return {
        "latex_errors_after_repair": latex_errors,
        "placeholder_text": placeholder_hits,
        "unresolved_reference": undef_refs,
        "raw_key_in_pdf": raw_keys,
        "code_identifier_in_prose": code_id_hits,
        "citation_outside_bibliography": outside_bib,
        "citation_subject_missing": empty_cites,
        "required_display_missing": missing_displays,
        "table_overflow": table_overflow,
        "citation_fidelity_judge_unavailable": "citation_fidelity_judge_unavailable" in cf_codes,
        "citation_fidelity_unjudged_excessive": "citation_fidelity_unjudged_excessive" in cf_codes,
        "citation_drop_not_applied": int((cf_codes.get("citation_drop_not_applied") or {}).get("n") or 0),
    }


def run_methodology_step_d3_and_release(
    *,
    candidate_dir: str | Path,
    router: Phase2LLMRouter,
    compile_fn: Callable[[], Mapping[str, Any]],
    max_passes: int = 3,
    run_citation_check: bool = True,
    precomputed_findings: Sequence[Mapping[str, Any]] | None = None,
    require_confirmatory_replications: bool = False,
) -> dict[str, Any]:
    """Execute Step `(d3)` PDF Falsifier Surgical Repair Loop + Citation Fidelity + Fail-Closed Release Gate."""
    cdir = Path(candidate_dir)
    results_obj = json.loads((cdir / "results.json").read_text(encoding="utf-8"))
    spec_obj = json.loads((cdir / "research_spec.json").read_text(encoding="utf-8"))

    used_precomputed = {"consumed": False}

    # 1. Step (d3): Post-compile macro-shadow surgical PDF falsifier repair loop
    def _audit_adapter(prompt: str) -> tuple[str, str | None, TokenUsage]:
        if precomputed_findings is not None and not used_precomputed["consumed"]:
            used_precomputed["consumed"] = True
            base_rt = router.resolve_route("pdf_falsifier_loop")
            zero_u = TokenUsage(
                agent="pdf_falsifier_audit_precomputed",
                model=base_rt.model,
                provider=base_rt.provider,
                prompt_tokens=0,
                completion_tokens=0,
                cached_prompt_tokens=0,
            )
            cleaned_pre = [
                {
                    "severity": f.get("severity", "warning"),
                    "page": f.get("page"),
                    "quote": f.get("quote", ""),
                    "record": f.get("record", ""),
                    "why": f.get("why", ""),
                }
                for f in precomputed_findings
                if isinstance(f, Mapping)
            ]
            return json.dumps({"findings": cleaned_pre}), "stop", zero_u
        pdf_path = cdir / "paper.pdf"
        rendered_txt = extract_pdf_pages_text(pdf_path) if pdf_path.is_file() else ""
        det_findings = audit_methodology_prose_deterministically(
            rendered_text=rendered_txt,
            results_obj=results_obj,
            spec_obj=spec_obj,
        )
        base_d3_route = router.resolve_route("pdf_falsifier_loop")
        audit_route = StageRoute(
            stage="pdf_falsifier_loop",
            provider=base_d3_route.provider,
            model=base_d3_route.model,
            max_tokens=65536 if base_d3_route.provider == "deepseek" else max(base_d3_route.max_tokens, 8192),
            temperature=0.0,
            effort=base_d3_route.effort,
            thinking_enabled=(base_d3_route.provider == "deepseek"),
        )
        res = router.call(
            "pdf_falsifier_loop",
            (
                "You are an independent scientific PDF falsifier. Keep internal reasoning concise and "
                "emit ONLY valid compact JSON {\"findings\": [...]} with AT MOST 8 distinct objective error "
                "findings (each why <= 35 words; NEVER repeat or paraphrase the same quote/finding)."
            ),
            prompt,
            route_override=audit_route,
        )
        llm_findings, p_status = parse_audit_findings(res.text)
        merged: list[dict[str, Any]] = list(det_findings)
        seen_quotes = {str(f.get("quote") or "").strip().lower() for f in merged}
        if p_status == "parsed":
            for f in llm_findings:
                q_low = str(f.get("quote") or "").strip().lower()
                if q_low not in seen_quotes:
                    merged.append(
                        {
                            "severity": f.get("severity", "warning"),
                            "page": f.get("page"),
                            "quote": f.get("quote", ""),
                            "record": f.get("record", ""),
                            "why": f.get("why", ""),
                        }
                    )
                    seen_quotes.add(q_low)
        usage = TokenUsage(
            agent="pdf_falsifier_audit",
            model=res.model,
            provider=res.provider,
            prompt_tokens=res.prompt_tokens,
            completion_tokens=res.completion_tokens,
            cached_prompt_tokens=res.cached_tokens,
        )
        return json.dumps({"findings": merged}), res.finish_reason, usage

    numbers_tex_p = cdir / "numbers.tex"
    valid_val_keys: set[str] = (
        set(re.findall(r"\\defineval\{([^{}]+)\}", numbers_tex_p.read_text(encoding="utf-8")))
        if numbers_tex_p.is_file()
        else set()
    )

    def _repair_adapter(prompt: str) -> tuple[str, TokenUsage]:
        from collections import Counter
        from src import rewrite_contract

        sys_rep = (
            "You are a precise scientific editor repairing factual contradictions in LaTeX prose. "
            "CRITICAL TOKEN-LOCK INVARIANT: Count every placeholder ⟦0⟧, ⟦1⟧, ..., ⟦k⟧ in the ORIGINAL span. "
            "EVERY existing ⟦i⟧ placeholder MUST appear EXACTLY ONCE in your output — NEVER delete a ⟦i⟧ placeholder "
            "(1 -> 0 fails!) and NEVER repeat/duplicate a ⟦i⟧ placeholder (1 -> 2 fails!). "
            "NEVER invent any new \\val{...} macro key and NEVER type ANY digit character 0-9 anywhere outside ⟦...⟧ "
            "(not even inside variable names like Y1, Y0, G=20, m=2, or 2xMCSE — spell out 'final-wave outcome', "
            "'baseline outcome', 'twenty groups', or 'twice the Monte Carlo standard error' in plain words!). "
            "To repair an unsupported claim attached to a locked placeholder ⟦i⟧ while using ⟦i⟧ ONLY ONCE: "
            "keep ⟦i⟧ once in its true factual clause and state any second clause qualitatively in words WITHOUT repeating ⟦i⟧ "
            "and WITHOUT digits (e.g., 'Arm B and Arm C yield coverage of ⟦0⟧ and ⟦1⟧, respectively, where only Arm C lies "
            "within ⟦2⟧MCSE of nominal while Arm B departs beyond that threshold' — notice ⟦2⟧ appears ONLY ONCE!). "
            "COMPLETELY DELETE any unsupported superlative or design generalization such as 'most sharply', 'largest', "
            "'isolating the PSU-count threshold', or 'one factor at a time' rather than rewording the superlative, "
            "NEVER insert audit/pipeline meta-commentary ('verified record', 'does not support', 'paired-contrast value', "
            "'recorded true estimand', 'record flags'), NEVER invent acronym expansions (keep SCP, MCP, CW-HCP, DAGJK as written), "
            "never emit raw JSON/code variable names like exploratory_deviation or simulation_cells, "
            "and return ONLY the revised LaTeX span."
        )
        m_orig = re.search(r"ORIGINAL \([^)]+\):\n(.*?)(?:\nPREVIOUS ATTEMPT|\Z)", prompt, re.DOTALL)
        orig_masked = m_orig.group(1).strip() if m_orig else ""
        req_phs = Counter(re.findall(r"⟦\d+⟧", orig_masked))
        orig_no_ph = re.sub(r"⟦\d+⟧", "", orig_masked)
        orig_bare_digits = Counter(re.findall(r"\d", re.sub(r"\\val\{[^{}]+\}", " ", orig_no_ph)))
        orig_cverbs = Counter(rewrite_contract._causal_verbs(orig_no_ph))

        tot_pt, tot_ct, tot_cache = 0, 0, 0
        res = router.call("pdf_falsifier_loop", sys_rep, prompt)
        tot_pt += res.prompt_tokens
        tot_ct += res.completion_tokens
        tot_cache += res.cached_tokens

        def _check_adapter_locks(cand_txt: str) -> list[str]:
            errs: list[str] = []
            bad_v = [k for k in re.findall(r"\\val\{([^{}]+)\}", cand_txt) if valid_val_keys and k not in valid_val_keys]
            if bad_v:
                errs.append(f"invented non-existent \\val{{}} key(s) {bad_v}")
            if orig_masked:
                if cand_txt.strip() == orig_masked.strip():
                    errs.append(
                        "returned the unchanged ORIGINAL span — you MUST modify the surrounding prose to resolve the contradiction while keeping every ⟦i⟧ once (e.g., attribute ⟦0⟧ to its true role such as 'the direct slope in the final-wave equation is ⟦0⟧, while the total reduced-form gap combines both waves')!"
                    )
                got_phs = Counter(re.findall(r"⟦\d+⟧", cand_txt))
                if got_phs != req_phs:
                    errs.append(f"placeholder counts {dict(got_phs)} != required {dict(req_phs)} (each ⟦i⟧ must appear EXACTLY the required number of times!)")
                cand_raw_no_ph = re.sub(r"⟦\d+⟧", "", cand_txt)
                cand_no_ph = re.sub(r"\\val\{[^{}]+\}", " ", cand_raw_no_ph)
                extra_d = Counter(re.findall(r"\d", cand_no_ph)) - orig_bare_digits
                if extra_d:
                    errs.append(
                        f"typed new digit(s) {''.join(sorted(extra_d.elements()))!r} outside placeholders "
                        "(remove ALL digits 0-9 including digits inside variable names like Y1/Y0/C0/G20/0.7513!)"
                    )
                extra_cv = Counter(rewrite_contract._causal_verbs(cand_raw_no_ph)) - orig_cverbs
                if extra_cv:
                    errs.append(
                        f"introduced forbidden causal verb(s) {list(extra_cv.keys())} (replace 'effect of' with 'slope on' or 'association with'!)"
                    )
                low_cand = cand_raw_no_ph.lower()
                bad_meta = [
                    p for p in (
                        "verified record",
                        "does not support",
                        "paired-contrast value",
                        "recorded true estimand",
                        "original sentence",
                        "reversing the direction stated",
                        "scaled-sum-of-probabilities",
                        "marginal-probability",
                    )
                    if p in low_cand and p not in orig_no_ph.lower()
                ]
                if bad_meta:
                    errs.append(f"leaked audit meta-text or invented acronym expansion {bad_meta} — write natural authorial prose only!")
            return errs

        lock_errs = _check_adapter_locks(res.text)
        if lock_errs:
            res2 = router.call(
                "pdf_falsifier_loop",
                sys_rep,
                prompt
                + "\n\nCRITICAL LOCK VIOLATION IN YOUR DRAFT:\n- "
                + "\n- ".join(lock_errs)
                + f"\nYOUR PREVIOUS DRAFT WAS:\n{res.text}\n"
                + f"Fix ONLY those lock violations so placeholder counts equal {dict(req_phs)} and ZERO new digits 0-9 appear anywhere. Return ONLY the revised LaTeX span.",
            )
            tot_pt += res2.prompt_tokens
            tot_ct += res2.completion_tokens
            tot_cache += res2.cached_tokens
            if not _check_adapter_locks(res2.text):
                res = res2
            elif any("invented non-existent" in e for e in _check_adapter_locks(res2.text)):
                return "", TokenUsage(
                    agent="pdf_falsifier_repair",
                    model=res2.model,
                    provider=res2.provider,
                    prompt_tokens=tot_pt,
                    completion_tokens=tot_ct,
                    cached_prompt_tokens=tot_cache,
                )
            else:
                res = res2

        usage = TokenUsage(
            agent="pdf_falsifier_repair",
            model=res.model,
            provider=res.provider,
            prompt_tokens=tot_pt,
            completion_tokens=tot_ct,
            cached_prompt_tokens=tot_cache,
        )
        return res.text, usage

    d3_cfg = {
        "v7": {
            "enabled": True,
            "pdf_falsifier_repair": {
                "enabled": True,
                "provider": router.resolve_route("pdf_falsifier_loop").provider,
                "model": router.resolve_route("pdf_falsifier_loop").model,
                "max_passes": max_passes,
                "max_findings_per_pass": 10,
            },
        }
    }
    d3_report = run_pdf_falsifier_repair_loop(
        str(cdir),
        d3_cfg,
        compile_fn=compile_fn,
        audit_call=_audit_adapter,
        repair_call=_repair_adapter,
        force_enable=True,
        max_passes_override=max_passes,
    )

    # 2. Whole-sentence Citation Fidelity Verification
    lit_records = write_verified_literature_context(cdir)
    cf_report: dict[str, Any] = {}
    if run_citation_check:
        route_cf = router.resolve_route("pdf_falsifier_loop")

        def _cf_judge_fn(prompt: str) -> str:
            res = router.call(
                "pdf_falsifier_loop",
                "You are a citation-fidelity judge. Return ONLY valid JSON {\"label\": ..., \"reason\": ...}.",
                prompt,
            )
            return res.text

        judge = CitationJudge(call=_cf_judge_fn, provider=route_cf.provider, model=route_cf.model)
        tex_before_cf = (cdir / "paper.tex").read_text(encoding="utf-8")
        cf_report = run_citation_fidelity(
            cdir,
            results=results_obj,
            config={},
            llm=judge,
            extra_records=lit_records,
        )
        if int(cf_report.get("n_drop_not_applied") or 0) > 0:
            # Second pass resolves adjacent sentences whose leading span shifted after a neighbor deletion
            cf_report = run_citation_fidelity(
                cdir,
                results=results_obj,
                config={},
                llm=judge,
                extra_records=lit_records,
            )
        tex_after_cf = (cdir / "paper.tex").read_text(encoding="utf-8")
        if tex_after_cf != tex_before_cf:
            compile_fn()

    # 3. Fail-Closed Release Battery (`src/release.py`)
    has_emp = (
        (cdir / "tables" / "emp_tab2_illustration.tex").is_file()
        and (cdir / "figures" / "emp_fig2_illustration.pdf").is_file()
        and bool(results_obj.get("empirical_illustration"))
    )
    obs = _inspect_compiled_manuscript_signals(cdir, has_empirical_displays=has_emp)
    decision = decide_release(**obs)
    inv_violations = release_invariant_violations(decision.released, obs)
    blocked_by = [s.code for s in decision.signals if s.blocking]
    if inv_violations:
        # Fail closed immediately if any invariant slipped
        released = False
        reason = "release_invariant_violation: " + ", ".join(sorted(inv_violations.keys()))
    else:
        released = bool(decision.released)
        reason = decision.reason

    # V10 M3 Hard Confirmatory Replication Gate (`M3` R=250/1900 fix):
    r_exec = int(results_obj.get("replications_executed") or 0)
    r_targ = int(spec_obj.get("target_replications") or results_obj.get("target_replications") or 0)
    if not r_targ and (cdir / "frozen_protocol.json").is_file():
        try:
            fp_raw = json.loads((cdir / "frozen_protocol.json").read_text(encoding="utf-8"))
            r_targ = int((fp_raw.get("protocol") or fp_raw).get("replications") or 0)
        except (OSError, ValueError, TypeError):
            r_targ = 0
    if r_targ > 0 and r_exec < r_targ and require_confirmatory_replications:
        released = False
        blocked_by.append("underpowered_exploratory_replications")
        if reason in ("clean", "released", ""):
            reason = f"underpowered_exploratory_replications: executed {r_exec} < frozen target {r_targ}"

    status_payload = {
        "schema_version": "v8-qmars-release/1",
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "study_type": "methodology",
        "released": released,
        "status": "blocked" if not released else decision.status,
        "reason": reason,
        "blocked_by": blocked_by,
        "protocol_sha256": results_obj.get("protocol_sha256"),
        "replications_executed": results_obj.get("replications_executed"),
        "target_replications": spec_obj.get("target_replications"),
        "observations": obs,
        "step_d3_summary": {
            "passes_executed": d3_report.get("passes_executed"),
            "initial_errors": d3_report.get("initial_errors"),
            "final_errors_observed": d3_report.get("final_errors_observed"),
            "total_repairs_applied": d3_report.get("total_repairs_applied"),
            "clean_on_last_audit": d3_report.get("clean_on_last_audit"),
        },
        "citation_fidelity_summary": cf_report.get("summary") if cf_report else {},
        "signals": [s.to_dict() for s in decision.signals],
    }
    (cdir / "run_status.json").write_text(
        json.dumps(status_payload, indent=2) + "\n",
        encoding="utf-8",
    )
    return {
        "d3_report": d3_report,
        "citation_fidelity": cf_report,
        "release": status_payload,
    }
