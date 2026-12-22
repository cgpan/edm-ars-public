#!/usr/bin/env python
"""V7 post-hoc independent falsifier audit runner (Anthropic + Cross-Family Gemini/DeepSeek).

Reuses ``scripts/phase1j_falsifier.py``'s exact PDF + artifact payload builder,
adversarial prompt, and parser without modifying any frozen Phase 1j ledgers or
cap registers:
- ``--provider anthropic`` (default): Claude Sonnet 5.5 with native PDF document block,
  writing ``<run_dir>/v7_posthoc_falsifier.json``.
- ``--provider gemini``: Gemini 2.5 Pro with native inline PDF (multimodal tables +
  figures!), writing ``<run_dir>/v7_posthoc_falsifier_gemini.json``.
- ``--provider deepseek``: DeepSeek V4 Pro / Flash using page-delimited PDF text +
  exact artifacts, writing ``<run_dir>/v7_posthoc_falsifier_deepseek.json``.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests
import yaml
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

load_dotenv(ROOT / ".env")

import anthropic  # type: ignore[import-not-found]

from scripts import phase1j_falsifier as p1j
from src.cost import TokenUsage, cost_usd, extract_usage, load_pricing

_DEFAULT_MODELS: dict[str, str] = {
    "anthropic": p1j.MODEL,
    "gemini": "gemini-2.5-pro",
    "deepseek": "deepseek-flash",
}


def _extract_pdf_pages_text(pdf_path: Path) -> str:
    """Extract page-delimited text from paper.pdf for text-only cross-family checks."""
    try:
        import fitz  # type: ignore[import-not-found]

        doc = fitz.open(str(pdf_path))
        pages = [f"=== PAGE {i + 1} ===\n{page.get_text('text')}" for i, page in enumerate(doc)]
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


def _call_anthropic(
    payload: dict[str, Any],
    model: str,
    max_tokens: int,
    *,
    text_mode: bool = False,
    config: dict[str, Any] | None = None,
) -> tuple[str, str | None, TokenUsage]:
    from src.claude_cli_backend import (
        UnsupportedClaudeParameterError,
        call_claude_detailed,
        resolve_claude_backend,
    )

    if resolve_claude_backend(config) == "cli":
        if not text_mode:
            raise UnsupportedClaudeParameterError(
                "CLAUDE_BACKEND=cli supports text input only and cannot send binary native_pdf "
                "attachments. Re-run with --text-mode or switch CLAUDE_BACKEND=api explicitly."
            )
        pdf_text = _extract_pdf_pages_text(Path(payload["pdf_path"]))
        full_prompt = (
            f"{payload['prompt']}\n\n=== RENDERED MANUSCRIPT PDF TEXT (BY PAGE) ===\n{pdf_text}"
        )
        eff_cfg = dict(config or {})
        eff_cli_cfg = dict(eff_cfg.get("claude_cli") or {})
        eff_cli_cfg.setdefault("timeout_sec", 480)
        eff_cfg["claude_cli"] = eff_cli_cfg
        cli_res = call_claude_detailed(
            prompt=full_prompt,
            model=model,
            backend="cli",
            config=eff_cfg,
            max_tokens=int(max_tokens),
            effort=p1j.OUTPUT_EFFORT,
            unsupported_param_policy="warn",
        )
        meta = cli_res.metadata
        usage = TokenUsage(
            agent="v7_posthoc_falsifier_sonnet_text",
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
        return cli_res.text, (meta.stop_reason or "end_turn"), usage

    prompt_str = str(payload["prompt"])
    prompt_block: dict[str, Any] = {"type": "text", "text": prompt_str}
    if len(prompt_str) >= 2048:
        prompt_block["cache_control"] = {"type": "ephemeral"}
    if text_mode:
        pdf_text = _extract_pdf_pages_text(Path(payload["pdf_path"]))
        request: dict[str, Any] = {
            "model": model,
            "max_tokens": int(max_tokens),
            "messages": [
                {
                    "role": "user",
                    "content": [
                        prompt_block,
                        {
                            "type": "text",
                            "text": f"\n\n=== RENDERED MANUSCRIPT PDF TEXT (BY PAGE) ===\n{pdf_text}",
                        },
                    ],
                }
            ],
        }
    else:
        request = p1j.build_request(payload, model=model, max_tokens=max_tokens)
        orig_blocks = list((request.get("messages") or [{}])[0].get("content") or [])
        doc_blocks = [b for b in orig_blocks if isinstance(b, dict) and b.get("type") == "document"]
        if doc_blocks:
            request["messages"] = [
                {
                    "role": "user",
                    "content": [prompt_block, *doc_blocks],
                }
            ]
    client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
    with client.messages.stream(**request) as stream:
        message = stream.get_final_message()
    stop_reason = getattr(message, "stop_reason", None)
    text = "".join(
        getattr(block, "text", "") or ""
        for block in getattr(message, "content", [])
        if getattr(block, "type", None) == "text"
    )
    if stop_reason == "max_tokens" and not text.strip():
        retry_req = dict(request)
        retry_req["max_tokens"] = max(32000, int(request.get("max_tokens", 16000)) * 2)
        with client.messages.stream(**retry_req) as stream_retry:
            message = stream_retry.get_final_message()
        stop_reason = getattr(message, "stop_reason", None)
        text = "".join(
            getattr(block, "text", "") or ""
            for block in getattr(message, "content", [])
            if getattr(block, "type", None) == "text"
        )
    agent_lbl = "v7_posthoc_falsifier_sonnet_text" if text_mode else "v7_posthoc_falsifier"
    usage = extract_usage(message, agent_lbl, model, "anthropic")
    return text, stop_reason, usage


def _call_gemini(payload: dict[str, Any], model: str, max_tokens: int) -> tuple[str, str | None, TokenUsage]:
    api_key = os.environ["GEMINI_API_KEY"]
    pdf_b64 = base64.b64encode(Path(payload["pdf_path"]).read_bytes()).decode("ascii")
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    body = {
        "contents": [
            {
                "role": "user",
                "parts": [
                    {"inline_data": {"mime_type": "application/pdf", "data": pdf_b64}},
                    {"text": payload["prompt"]},
                ],
            }
        ],
        "generationConfig": {
            "maxOutputTokens": int(max_tokens),
            "temperature": 0.0,
        },
    }
    resp = requests.post(url, params={"key": api_key}, json=body, timeout=300)
    if resp.status_code != 200:
        raise RuntimeError(f"Gemini API HTTP {resp.status_code}: {resp.text[:500]}")
    data = resp.json()
    cand = (data.get("candidates") or [{}])[0]
    parts = ((cand.get("content") or {}).get("parts")) or []
    text = "".join(str(p.get("text") or "") for p in parts if isinstance(p, dict) and not p.get("thought"))
    stop_reason = cand.get("finishReason")
    um = data.get("usageMetadata") or {}
    prompt_tok = int(um.get("promptTokenCount") or 0)
    cached_tok = int(um.get("cachedContentTokenCount") or 0)
    comp_tok = int(um.get("candidatesTokenCount") or 0) + int(um.get("thoughtsTokenCount") or 0)
    usage = TokenUsage(
        agent="v7_posthoc_falsifier_gemini",
        model=model,
        provider="gemini",
        prompt_tokens=prompt_tok,
        completion_tokens=comp_tok,
        cached_prompt_tokens=cached_tok,
        timestamp=datetime.now(timezone.utc).isoformat(),
    )
    return text, stop_reason, usage


def _call_deepseek(payload: dict[str, Any], model: str, max_tokens: int) -> tuple[str, str | None, TokenUsage]:
    import openai  # type: ignore[import-not-found]

    client = openai.OpenAI(
        api_key=os.environ["DEEPSEEK_API_KEY"],
        base_url=os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com"),
    )
    pdf_text = _extract_pdf_pages_text(Path(payload["pdf_path"]))
    full_prompt = (
        "=== MANUSCRIPT PDF TEXT (EXTRACTED BY PAGE) ===\n"
        + pdf_text
        + "\n\n"
        + payload["prompt"]
        + "\nKeep your internal reasoning concise and emit the final JSON object promptly well before the token limit.\n"
    )
    is_reasoning = any(tok in model.lower() for tok in ("reasoner", "v4-pro", "r1", "flash"))
    kwargs: dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": full_prompt}],
        "max_tokens": max(int(max_tokens), 65536) if is_reasoning else min(int(max_tokens), 8192),
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if not is_reasoning:
        kwargs["temperature"] = 0.0
    text_parts: list[str] = []
    stop_reason: str | None = None
    last_usage_chunk: Any = None
    last_exc: Exception | None = None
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
            if (not "".join(text_parts).strip() or stop_reason == "length") and attempt < 2:
                kwargs["messages"] = [
                    {
                        "role": "user",
                        "content": full_prompt
                        + "\nCRITICAL: Keep internal reasoning very brief and emit ONLY the final JSON object immediately.",
                    }
                ]
                import time

                time.sleep(1.5)
                continue
            break
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            if attempt < 2:
                import time

                time.sleep(2.0 * (attempt + 1))
    if last_exc is not None:
        raise last_exc
    text = "".join(text_parts)
    if last_usage_chunk is not None:
        usage = extract_usage(last_usage_chunk, "v7_posthoc_falsifier_deepseek", model, "deepseek")
    else:
        usage = TokenUsage(agent="v7_posthoc_falsifier_deepseek", model=model, provider="deepseek")
    usage.timestamp = datetime.now(timezone.utc).isoformat()
    return text, stop_reason, usage


def audit_run_dir(
    run_dir: Path,
    *,
    provider: str = "anthropic",
    model: str | None = None,
    max_tokens: int = p1j.DEFAULT_MAX_TOKENS,
    diagnostic: bool = False,
    text_mode: bool = False,
    output_name: str | None = None,
    config_path: Path = ROOT / "runs" / "v7_claude_default.yaml",
) -> dict[str, Any]:
    """Run one fresh independent falsifier audit on ``run_dir`` and persist JSON."""
    prov = str(provider or "anthropic").strip().lower()
    if prov not in _DEFAULT_MODELS:
        raise ValueError(f"Unsupported provider {prov!r}; expected one of {sorted(_DEFAULT_MODELS)}")
    resolved_model = model or _DEFAULT_MODELS[prov]

    raw_res_probe = p1j.read_json(run_dir / "results.json") or {}
    sim_cells_probe = raw_res_probe.get("simulation_cells") if isinstance(raw_res_probe, dict) else None
    is_meta_analysis_run = (run_dir / "frozen_meta_protocol.json").is_file()
    is_large_meth_grid = (
        (run_dir / "frozen_protocol.json").is_file()
        and isinstance(sim_cells_probe, dict)
        and len(sim_cells_probe) > 8
    )

    if is_meta_analysis_run:
        raw_dr = p1j.read_json(run_dir / "data_report.json") or {}
        raw_pf = p1j.read_json(run_dir / "prisma_flow.json") or {}
        raw_cl = p1j.read_json(run_dir / "claim_ledger.json") or {}
        raw_vg = p1j.read_json(run_dir / "visual_geometry_report.json") or {}
        raw_status = p1j.read_json(run_dir / "run_status.json") or {}
        pdf_p = run_dir / "paper.pdf"
        if not pdf_p.is_file():
            raise p1j.FalsifierError(f"{run_dir.name}: paper.pdf not found")
        pdf_b = pdf_p.read_bytes()
        records = {
            "results": raw_res_probe,
            "prisma_flow": raw_pf,
            "data_report": raw_dr,
            "claim_ledger": raw_cl,
            "visual_geometry_report": {"total_errors": raw_vg.get("total_errors", 0)},
            "provenance_verified": (run_dir / "provenance_manifest.json").is_file() and (run_dir / "ro-crate-metadata.json").is_file(),
        }
        rec_txt = p1j.records_json_text(records)
        payload = {
            "cell": run_dir.name,
            "run_dir": str(run_dir),
            "diagnostic": bool(diagnostic),
            "released": bool(raw_status.get("released", True)),
            "release_blocked_by": [],
            "pdf_path": str(pdf_p),
            "pdf_sha256": p1j.sha256_file(pdf_p),
            "pdf_bytes": len(pdf_b),
            "records": records,
            "records_text": rec_txt,
            "records_chars": len(rec_txt),
            "prompt": p1j.FALSIFIER_PROMPT + "\n=== RECORDS ===\n" + rec_txt + "\n",
        }
    elif is_large_meth_grid:
        from src.pdf_falsifier_repair import prune_methodology_audit_records
        from src.results_view import compact_results_view as _compact_rv

        raw_dr = p1j.read_json(run_dir / "data_report.json") or {}
        raw_status = p1j.read_json(run_dir / "run_status.json") or {}
        if not diagnostic and raw_status.get("released") is not True:
            raise p1j.FalsifierError(f"{run_dir.name}: run is not released (pass --diagnostic to audit)")
        pdf_p = run_dir / "paper.pdf"
        if not pdf_p.is_file():
            raise p1j.FalsifierError(f"{run_dir.name}: paper.pdf not found")
        pdf_b = pdf_p.read_bytes()
        recorded_fs = p1j.read_json(run_dir / "fact_sheet.json")
        pruned_res, pruned_fs = prune_methodology_audit_records(
            run_dir,
            raw_res_probe,
            recorded_fs if isinstance(recorded_fs, dict) else None,
        )
        fact_sheet_obj = (
            pruned_fs
            if pruned_fs is not None
            else p1j._load_fact_sheet(run_dir, pruned_res, raw_dr)
        )
        records = {
            "compact_results_view": _compact_rv(pruned_res),
            "fact_sheet": fact_sheet_obj,
            "data_report": raw_dr,
        }
        rec_txt = p1j.records_json_text(records)
        payload = {
            "cell": run_dir.name,
            "run_dir": str(run_dir),
            "diagnostic": bool(diagnostic),
            "released": bool(raw_status.get("released") is True),
            "release_blocked_by": list(raw_status.get("blocked_by") or []) if diagnostic else [],
            "pdf_path": str(pdf_p),
            "pdf_sha256": p1j.sha256_file(pdf_p),
            "pdf_bytes": len(pdf_b),
            "records": records,
            "records_text": rec_txt,
            "records_chars": len(rec_txt),
            "prompt": p1j.FALSIFIER_PROMPT + "\n=== RECORDS ===\n" + rec_txt + "\n",
        }
    else:
        payload = p1j.build_payload(run_dir, diagnostic=diagnostic)
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    if prov == "anthropic":
        text, stop_reason, usage = _call_anthropic(
            payload, resolved_model, max_tokens, text_mode=text_mode, config=cfg
        )
        ok_stops = {"end_turn"}
    elif prov == "gemini":
        text, stop_reason, usage = _call_gemini(payload, resolved_model, max_tokens)
        ok_stops = {"STOP", "stop"}
    else:
        text, stop_reason, usage = _call_deepseek(payload, resolved_model, max_tokens)
        ok_stops = {"stop", "STOP"}

    findings, parse_status = p1j.parse_findings(text)
    error_findings = [
        f for f in findings if f.get("severity") == "error" or not f.get("severity_recognised")
    ]
    warning_findings = [f for f in findings if f.get("severity") == "warning"]

    falsifier_failure = None
    if stop_reason not in ok_stops:
        falsifier_failure = f"stop_reason={stop_reason!r}"
    elif parse_status != "parsed":
        falsifier_failure = parse_status

    error_free = falsifier_failure is None and p1j.is_clean(findings)
    clean = bool(error_free and payload["released"])

    pricing = load_pricing(cfg)
    call_cost = cost_usd(usage, pricing)

    pdf_file_p = Path(payload["pdf_path"]) if payload.get("pdf_path") else (run_dir / "paper.pdf")
    paper_pdf_sha256 = (
        hashlib.sha256(pdf_file_p.read_bytes()).hexdigest()
        if pdf_file_p.is_file()
        else ""
    )

    result: dict[str, Any] = {
        "schema_version": "v7-posthoc-falsifier/1",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "cell": payload["cell"],
        "run_dir": str(run_dir),
        "paper_pdf_sha256": paper_pdf_sha256,
        "provider": prov,
        "model": resolved_model,
        "mode": "extracted_pdf_text" if (prov == "deepseek" or text_mode) else "native_pdf",
        "released": payload["released"],
        "diagnostic": diagnostic,
        "stop_reason": stop_reason,
        "parse_status": parse_status,
        "falsifier_failure": falsifier_failure,
        "error_free": error_free,
        "clean": clean,
        "n_errors": len(error_findings),
        "n_warnings": len(warning_findings),
        "findings": findings,
        "usage": {
            "prompt_tokens": usage.prompt_tokens,
            "cached_prompt_tokens": usage.cached_prompt_tokens,
            "cache_creation_tokens": usage.cache_creation_tokens,
            "completion_tokens": usage.completion_tokens,
            "cost_usd": round(call_cost or 0.0, 6),
            "billed_cost_usd": round(call_cost or 0.0, 6),
            "backend": usage.backend,
            "billing_mode": usage.billing_mode,
            "estimated_api_equivalent_cost_usd": (
                round(float(usage.estimated_api_equivalent_cost_usd), 6)
                if usage.estimated_api_equivalent_cost_usd is not None
                else None
            ),
        },
        "raw_response": text,
    }
    if output_name:
        fname = output_name
    elif prov == "anthropic" and text_mode:
        fname = "v7_posthoc_falsifier_sonnet_text.json"
    elif prov == "anthropic":
        fname = "v7_posthoc_falsifier.json"
    else:
        fname = f"v7_posthoc_falsifier_{prov}.json"
    out_path = run_dir / fname
    out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description="Run independent V7 post-hoc falsifier audit.")
    parser.add_argument("--run-dir", action="append", required=True, help="Run directory containing paper.pdf")
    parser.add_argument("--diagnostic", action="store_true", help="Allow reading unreleased papers")
    parser.add_argument("--provider", choices=sorted(_DEFAULT_MODELS), default="anthropic")
    parser.add_argument("--model", default=None)
    parser.add_argument("--text-mode", action="store_true", help="Audit page-delimited extracted PDF text instead of native PDF block")
    parser.add_argument("--output-name", default=None, help="Optional custom output JSON filename inside run_dir")
    args = parser.parse_args()

    total_cost = 0.0
    n_clean = 0
    for raw_dir in args.run_dir:
        run_dir = Path(raw_dir).resolve()
        res = audit_run_dir(
            run_dir,
            provider=args.provider,
            model=args.model,
            diagnostic=args.diagnostic,
            text_mode=args.text_mode,
            output_name=args.output_name,
        )
        total_cost += res["usage"]["cost_usd"]
        if res["clean"]:
            n_clean += 1
        status = "CLEAN" if res["clean"] else ("ERROR_FREE_UNRELEASED" if res["error_free"] else "DIRTY")
        print(
            f"[{status:21s}] ({res['provider']}:{res['model']}) {run_dir.name}: "
            f"errors={res['n_errors']} warnings={res['n_warnings']} "
            f"stop={res['stop_reason']} cost=${res['usage']['cost_usd']:.4f}"
        )
        for f in res["findings"]:
            if f.get("severity") == "error" or not f.get("severity_recognised"):
                print(f"    ERR p.{f.get('page')}: {f.get('why', '')[:140]}")
    print(f"\nSummary ({args.provider}): {n_clean}/{len(args.run_dir)} falsifier-clean | audit spend=${total_cost:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
