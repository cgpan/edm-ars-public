"""Unified CLI router for QMARS (`python -m qmars`).

Subcommands:
- Methodology primary track (default workflow):
    python -m qmars discover --prompt "..." --work-dir ... [--venue ...] [--domain ...]
    python -m qmars confirm  --work-dir ... --select 1 [--note "..."]
    python -m qmars run      --work-dir ... [--stages freeze,execute,manuscript,audit] [--venue ...] [--certify-sonnet]
    python -m qmars status   --work-dir ... [--json]
- Empirical V7 12-state engine subcommand:
    python -m qmars empirical [all src.main flags, e.g. --dry-run --research-spec ...]
- Unseen dataset onboarding subcommand:
    python -m qmars onboard   [all src.dataset_stage flags, e.g. --files ... --docs ...]
"""
from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from qmars import SYSTEM_FULL_NAME, SYSTEM_NAME, __version__
from qmars.env import get_env, sync_legacy_env

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

load_dotenv(REPO_ROOT / ".env")

from qmars.empirical_design import (
    confirm_empirical_candidates,
    discover_empirical_gaps,
    freeze_empirical_design,
    reconcile_empirical_deviations,
)
from qmars.kernel.llm import UnifiedLLMRouter
from qmars.provenance_dag import emit_provenance_bundle, verify_pipeline_bundle
from qmars.research_loop import spawn_methodological_study_from_empirical
from src.research.auto_gap_discovery import (
    confirm_gap_candidates,
    discover_methodological_gaps,
)
from src.research.live_scan import SUPPORTED_DOMAINS
from src.research.llm_router import (
    V8_DEFAULT_PROFILE_PATH,
    Phase2BudgetTracker,
    Phase2LLMRouter,
)
from src.research.phase2_orchestrator import (
    CustomSimRunner,
    load_session_state,
    run_downstream_for_confirmed,
    save_session_state,
)
from src.research.scan import Transport


def _build_router(
    args: argparse.Namespace,
    work_dir: Path,
    injected_router: Phase2LLMRouter | None = None,
) -> Phase2LLMRouter:
    if injected_router is not None:
        return injected_router
    budget = Phase2BudgetTracker.load_or_create(
        work_dir / "budget_ledger.json",
        total_cap_usd=float(getattr(args, "total_cap", 5.00)),
        anthropic_cap_usd=float(getattr(args, "anthropic_cap", 2.50)),
        deepseek_cap_usd=float(getattr(args, "deepseek_cap", 2.50)),
    )
    return UnifiedLLMRouter(
        profile_path=Path(getattr(args, "profile", V8_DEFAULT_PROFILE_PATH)),
        budget=budget,
        deepseek_only=bool(getattr(args, "deepseek_only", False)),
        token_usage_jsonl_path=work_dir / "token_usage.jsonl",
    )


def _cmd_discover(
    args: argparse.Namespace,
    *,
    router: Phase2LLMRouter | None = None,
    transport: Transport | None = None,
) -> int:
    work_dir = Path(args.work_dir)
    rt = _build_router(args, work_dir, router)
    track = str(getattr(args, "track", "methodology") or "methodology").strip().lower()
    if track == "meta_analysis":
        from qmars.meta_analysis import (
            confirm_meta_analysis_candidates,
            discover_meta_analysis_gaps,
        )

        meta_res = discover_meta_analysis_gaps(
            researcher_prompt=args.prompt,
            work_dir=work_dir,
            router=rt,
            transport=transport,
            dataset_id=getattr(args, "dataset", None),
            stage_registry_yaml=getattr(args, "stage_registry", None),
            pdf_corpus_dir=getattr(args, "pdf_corpus_dir", None),
            synthesis_mode=getattr(args, "synthesis_mode", None),
            domain=args.domain,
            target_venue=args.venue,
            max_candidates=args.n_candidates,
            preregister=bool(getattr(args, "preregister", False)),
            repo_root=REPO_ROOT,
        )
        if getattr(args, "hands_off", False):
            confirm_meta_analysis_candidates(
                work_dir=work_dir,
                selected_ids=[1],
                note="Auto-confirmed top-ranked meta-analysis candidate via --hands-off mode",
            )
        print(json.dumps(meta_res, indent=2))
        return 0

    if track == "empirical":
        ds_name = getattr(args, "dataset", None)
        if not ds_name:
            raise ValueError("`qmars discover --track empirical` requires `--dataset <dataset_id>`.")
        emp_res = discover_empirical_gaps(
            researcher_prompt=args.prompt,
            dataset_name=str(ds_name),
            work_dir=work_dir,
            router=rt,
            transport=transport,
            max_candidates=args.n_candidates,
            domain=args.domain,
            target_venue=args.venue,
            preregister=bool(getattr(args, "preregister", False)),
            repo_root=REPO_ROOT,
        )
        if getattr(args, "hands_off", False):
            confirm_empirical_candidates(
                work_dir=work_dir,
                selected_ids=[1],
                note="Auto-confirmed top-ranked empirical candidate via --hands-off mode",
            )
        print(json.dumps(emp_res, indent=2))
        return 0

    print(f"[{SYSTEM_NAME} Discover] Prompt: {args.prompt}")
    print(
        f"[{SYSTEM_NAME} Discover] Domain: {args.domain} | Venue: {args.venue or 'auto'} | "
        f"Profile: {args.profile} | deepseek_only={args.deepseek_only}"
    )
    session = discover_methodological_gaps(
        researcher_prompt=args.prompt,
        work_dir=work_dir,
        repo_root=REPO_ROOT,
        router=rt,
        transport=transport,
        n_candidates=args.n_candidates,
        years=(args.year_from, args.year_to),
        per_query=args.per_query,
        include_openalex=args.include_openalex,
        domain=args.domain,
        venue=args.venue,
    )
    if getattr(args, "preregister", False) or getattr(args, "ademp", False):
        st = load_session_state(work_dir)
        st["preregister"] = bool(getattr(args, "preregister", False))
        st["ademp_framing"] = bool(getattr(args, "ademp", False) or getattr(args, "preregister", False))
        save_session_state(work_dir, st)
    if getattr(args, "hands_off", False):
        confirm_gap_candidates(
            work_dir=work_dir,
            selected_ids=[1],
            sign_off_note="Auto-confirmed top-ranked candidate via --hands-off mode",
        )
    print(
        f"\n[Discovery Complete] Retrieved {session.n_papers_retrieved} unique papers | "
        f"{len(session.local_datasets)} local datasets cataloged | "
        f"spend=${session.budget_summary['total_spend_usd']:.4f} "
        f"({session.budget_summary['by_provider_usd']})"
    )
    print("\nRanked Gap Candidates (ALL sign_off=PENDING -- awaiting your confirmation):")
    for c in session.candidates:
        print(
            f"  [{c.candidate_id}] {c.short_title}\n"
            f"      Type={c.gap_memo.gap_type} | Journal={c.target_journal} | "
            f"Dataset={c.recommended_dataset} | Score={c.overall_score:.1f} "
            f"(Nov={c.novelty_score:.1f}, Feas={c.feasibility_score:.1f}, Rig={c.rigor_score:.1f}) | "
            f"Neighbours={len(c.gap_memo.nearest_neighbours)}"
        )
    print(f"\nReview full brief: {session.report_md_path}")
    print(
        f"Confirm with: python -m qmars confirm --work-dir {work_dir} --select 1 --note \"Approved\""
    )
    return 0


def _cmd_confirm(args: argparse.Namespace) -> int:
    work_dir = Path(args.work_dir)
    st_peek = load_session_state(work_dir)
    if st_peek.get("track") == "meta_analysis":
        from qmars.meta_analysis import confirm_meta_analysis_candidates

        meta_conf = confirm_meta_analysis_candidates(
            work_dir=work_dir,
            selected_ids=args.select,
            note=args.note,
        )
        print(json.dumps(meta_conf, indent=2))
        return 0
    if st_peek.get("track") == "empirical":
        emp_conf = confirm_empirical_candidates(
            work_dir=work_dir,
            selected_ids=args.select,
            note=args.note,
        )
        print(json.dumps(emp_conf, indent=2))
        return 0
    res = confirm_gap_candidates(
        work_dir=work_dir,
        selected_ids=args.select,
        sign_off_note=args.note,
    )
    print(f"[{SYSTEM_NAME} Confirmed] status={res['status']} | confirmed_ids={res['confirmed_candidate_ids']}")
    for rec in res["approved"]:
        print(
            f"  - Candidate {rec['candidate_id']}: sign_off={rec['sign_off']} | "
            f"gap_memo_sha256={rec['gap_memo_sha256'][:16]}... | dir={rec['candidate_dir']}"
        )
    print(f"\nNext: python -m qmars run --work-dir {work_dir}")
    return 0


def _cmd_run(
    args: argparse.Namespace,
    *,
    router: Phase2LLMRouter | None = None,
    custom_runner: CustomSimRunner | None = None,
) -> int:
    work_dir = Path(args.work_dir)
    rt = _build_router(args, work_dir, router)
    st_cur = load_session_state(work_dir)
    if st_cur.get("track") == "meta_analysis":
        from qmars.meta_analysis import (
            confirm_meta_analysis_candidates,
            run_meta_analysis_downstream,
        )

        if getattr(args, "hands_off", False) and not (st_cur.get("confirmed_candidate_ids") or []):
            confirm_meta_analysis_candidates(
                work_dir=work_dir,
                selected_ids=args.select or [1],
                note="Auto-confirmed via qmars run --hands-off mode",
            )
        stages = [s.strip() for s in args.stages.split(",") if s.strip()]
        prereg_arg = True if getattr(args, "preregister", False) else None
        meta_out = run_meta_analysis_downstream(
            work_dir=work_dir,
            router=rt,
            stages=stages,
            candidate_ids=args.select or None,
            venue=args.venue,
            compile_pdf=not args.no_pdf,
            preregister=prereg_arg,
            resume=bool(getattr(args, "resume", False)),
            repo_root=REPO_ROOT,
        )
        print(json.dumps(meta_out, indent=2))
        return 0

    if st_cur.get("track") == "empirical":
        from src.research.v7_bridge import HumanSignOffRequiredError

        if getattr(args, "hands_off", False) and not (st_cur.get("confirmed_candidate_ids") or []):
            confirm_empirical_candidates(
                work_dir=work_dir,
                selected_ids=args.select or [1],
                note="Auto-confirmed via qmars run --hands-off mode",
            )
            st_cur = load_session_state(work_dir)
        confirmed_ids = [int(x) for x in (st_cur.get("confirmed_candidate_ids") or [])]
        if not confirmed_ids:
            raise HumanSignOffRequiredError(
                f"Empirical session at {work_dir} has 0 confirmed candidates. Run `qmars confirm` first."
            )
        targets = [int(i) for i in args.select] if args.select else confirmed_ids
        stages = [s.strip() for s in args.stages.split(",") if s.strip()]
        eff_prereg = bool(st_cur.get("preregister", False) or getattr(args, "preregister", False))
        eff_venue = args.venue or st_cur.get("target_venue")
        out_by_cid: dict[str, Any] = {}
        for cid in targets:
            cdir = Path(st_cur["candidate_dirs"][str(cid)])
            c_summary: dict[str, Any] = {"candidate_dir": str(cdir)}
            if "freeze" in stages:
                c_summary["freeze"] = freeze_empirical_design(
                    candidate_dir=cdir,
                    router=rt,
                    target_venue=eff_venue,
                    preregister=eff_prereg,
                    repo_root=REPO_ROOT,
                )
            if "reconcile" in stages or (cdir / "results.json").is_file():
                c_summary["deviations"] = reconcile_empirical_deviations(cdir)
            if "audit" in stages and (cdir / "results.json").is_file():
                from src.research.empirical_review_gate import score_empirical_study

                emit_provenance_bundle(cdir, track="empirical")
                gate = score_empirical_study(cdir, router=rt)
                emit_provenance_bundle(cdir, track="empirical")
                c_summary["empirical_review_gate"] = gate.to_dict()
            out_by_cid[str(cid)] = c_summary
        st_cur["status"] = "empirical_downstream_completed"
        save_session_state(work_dir, st_cur)
        rt.budget.save(work_dir / "budget_ledger.json")
        print(json.dumps({"track": "empirical", "work_dir": str(work_dir), "candidates": out_by_cid}, indent=2))
        return 0

    if getattr(args, "hands_off", False) and not (st_cur.get("confirmed_candidate_ids") or []):
        confirm_gap_candidates(
            work_dir=work_dir,
            selected_ids=args.select or [1],
            sign_off_note="Auto-confirmed via qmars run --hands-off mode",
        )
    stages = [s.strip() for s in args.stages.split(",") if s.strip()]
    prereg_arg = True if getattr(args, "preregister", False) else None
    ademp_arg = True if getattr(args, "ademp", False) else None
    res = run_downstream_for_confirmed(
        work_dir=work_dir,
        router=rt,
        stages=stages,
        candidate_ids=args.select or None,
        custom_runner=custom_runner,
        dry_run_reps=args.dry_run_reps,
        compile_pdf=not args.no_pdf,
        certify_sonnet=args.certify_sonnet,
        venue=args.venue,
        preregister=prereg_arg,
        ademp_framing=ademp_arg,
        resume=bool(getattr(args, "resume", False)),
    )
    print(json.dumps(res, indent=2))
    return 0


def _cmd_status(args: argparse.Namespace) -> int:
    work_dir = Path(args.work_dir)
    state = load_session_state(work_dir)
    budget_p = work_dir / "budget_ledger.json"
    budget = json.loads(budget_p.read_text(encoding="utf-8")) if budget_p.is_file() else {}
    if getattr(args, "json", False):
        print(json.dumps({"work_dir": str(work_dir), "state": state, "budget": budget}, indent=2))
        return 0
    print(f"System     : {SYSTEM_NAME} ({__version__})")
    print(f"Work Dir   : {work_dir}")
    print(f"Status     : {state.get('status')}")
    print(f"Domain     : {state.get('domain', 'general')}")
    print(f"Venue      : {state.get('target_venue') or 'auto'}")
    print(f"Prompt     : {state.get('researcher_prompt')}")
    print(f"Confirmed  : {state.get('confirmed_candidate_ids')}")
    print(
        f"Total Cost : ${budget.get('total_spend_usd', 0.0):.4f} | "
        f"By Provider: {budget.get('by_provider_usd', {})}"
    )
    for cid, st in sorted((state.get("candidate_stages") or {}).items()):
        print(f"  Candidate {cid}: {st}")
    return 0


def _cmd_spawn_methods(args: argparse.Namespace) -> int:
    kg_p = Path(args.findings_memory) if getattr(args, "findings_memory", None) else None
    rep = spawn_methodological_study_from_empirical(
        args.from_empirical,
        work_dir=args.work_dir,
        hands_off=bool(getattr(args, "hands_off", False)),
        preregister=bool(getattr(args, "preregister", False)),
        findings_memory_path=kg_p,
    )
    print(json.dumps(rep, indent=2))
    return 0


def _cmd_verify_pipeline(args: argparse.Namespace) -> int:
    run_dir = Path(args.run_dir)
    rep = verify_pipeline_bundle(
        run_dir,
        emit_if_missing=bool(getattr(args, "emit_if_missing", False)),
    )
    if getattr(args, "json", False):
        print(json.dumps(rep, indent=2))
    else:
        verdict = "PASS" if rep["verified"] else "FAIL"
        print(
            f"[QMARS verify-pipeline] {verdict} | track={rep['track']} | "
            f"artifacts={rep['n_artifacts_checked']} | macros={rep['n_macros_verified']} | "
            f"trace_events={rep['n_trace_events_verified']}"
        )
        for err in rep.get("errors") or []:
            print(f"  ERROR: {err}")
    return 0 if rep["verified"] else 1


def _cmd_verify_theory(args: argparse.Namespace) -> int:
    from src.research.symbolic_proof_verifier import verify_study_symbolic_theory

    rep = verify_study_symbolic_theory(
        args.run_dir,
        proposition_ids=getattr(args, "proposition", None) or None,
        write_report=not bool(getattr(args, "no_write", False)),
    )
    if getattr(args, "json", False):
        print(json.dumps(rep.to_dict(), indent=2))
    else:
        verdict = "PASS" if rep.verified else "FAIL"
        print(
            f"[QMARS verify-theory] {verdict} | propositions={rep.n_propositions_verified}/{rep.n_propositions_checked} "
            f"| custom_script={rep.custom_script_executed} (ok={rep.custom_script_verified})"
        )
        for p in rep.propositions:
            print(f"  - [{ 'OK' if p.verified else 'FAIL' }] {p.proposition_id}: {p.title}")
    return 0 if rep.verified else 1


def _cmd_revise_rr(args: argparse.Namespace) -> int:
    from qmars.rr_loop import run_adversarial_rr_revision

    explicit_profile = getattr(args, "profile", None)
    live_flag = bool(getattr(args, "live_llm", False))
    offline_flag = bool(getattr(args, "offline", False))
    is_offline = True
    if live_flag or (explicit_profile is not None and not offline_flag):
        is_offline = False
    default_v12_prof = REPO_ROOT / "runs" / "v12_qmars_claude_cli_sonnet_haiku.yaml"
    fallback_prof = default_v12_prof if default_v12_prof.is_file() else (REPO_ROOT / "runs" / "v11_qmars_claude_cli_sonnet_haiku.yaml")
    eff_profile = explicit_profile or str(fallback_prof)

    rep = run_adversarial_rr_revision(
        args.run_dir,
        venue=getattr(args, "venue", None),
        track=getattr(args, "track", None),
        offline=is_offline,
        compile_pdf=not bool(getattr(args, "no_pdf", False)),
        profile_path=eff_profile if not is_offline else None,
    )
    if getattr(args, "json", False):
        print(json.dumps(rep, indent=2))
    else:
        print(
            f"[QMARS revise-rr] {rep['post_revision_decision']} | venue={rep['venue']} | track={rep['track']} | "
            f"resolved={rep['n_items_resolved']}/{rep['n_items_total']} | parity={rep['post_revision_metrics']['parity_score']}/10 | "
            f"vis_errors={rep['post_revision_metrics']['visual_geometry_errors']} | "
            f"sympy={rep['post_revision_metrics']['sympy_propositions_verified']} | "
            f"prov_verified={rep['provenance_verified']} | spend=${rep['api_spend_usd']:.4f}"
        )
    return 0 if rep["provenance_verified"] and rep["n_items_resolved"] == rep["n_items_total"] else 1


def _cmd_ingest_venue(args: argparse.Namespace) -> int:
    from qmars.venue_ingest import ingest_venue_from_pdf_corpus

    out_yaml = args.output_yaml
    if out_yaml is None and getattr(args, "register", False):
        slug = str(args.venue_id).strip().lower()
        out_yaml = str(REPO_ROOT / "data_registry" / "venues" / f"{slug}.yaml")

    rep = ingest_venue_from_pdf_corpus(
        args.pdf_dir,
        venue_id=args.venue_id,
        full_name=getattr(args, "full_name", None),
        track=getattr(args, "track", "auto"),
        abstract_words_max=getattr(args, "abstract_max", None),
        guidelines_url=getattr(args, "guidelines_url", "") or "",
        output_yaml_path=out_yaml,
        output_report_json=getattr(args, "output_json", None),
    )
    if getattr(args, "json", False):
        print(json.dumps(rep, indent=2))
    else:
        bw = rep["norms"]["body_words"]
        rf = rep["norms"]["refs"]
        eq = rep["norms"]["display_equations"]
        print(
            f"[QMARS ingest-venue] {rep['venue_id']} ({rep['full_name']}) | "
            f"track={rep['inferred_track']} | n_pdfs={rep['n_pdfs_profiled']} | "
            f"body_words_med={bw['median']} (P25={bw['p25']}) | refs_med={rf['median']} | eqs_med={eq['median']} | "
            f"yaml={rep['output_yaml_path'] or 'not-written'}"
        )
    return 0


def _cmd_compare_venues(args: argparse.Namespace) -> int:
    from qmars.venue_loop import compare_venues_for_runs

    payload = compare_venues_for_runs(
        args.run_dir,
        venue=getattr(args, "venue", None),
        track=getattr(args, "track", None),
        output_md=getattr(args, "output_md", None),
        output_json=getattr(args, "output_json", None),
    )
    if getattr(args, "json", False):
        print(json.dumps(payload, indent=2))
    else:
        print(payload["markdown"])
    return 0 if (not getattr(args, "strict", False) or payload["n_passed"] == payload["n_runs"]) else 1


def _cmd_run_loop(
    args: argparse.Namespace,
    *,
    router: Phase2LLMRouter | None = None,
    custom_runner: CustomSimRunner | None = None,
) -> int:
    from qmars.venue_loop import run_venue_parity_loop

    work_dir = Path(args.work_dir)
    rt = _build_router(args, work_dir, router)
    prereg_arg = True if getattr(args, "preregister", False) else None
    ademp_arg = True if getattr(args, "ademp", False) else None
    rep = run_venue_parity_loop(
        work_dir=work_dir,
        router=rt,
        max_cycles=int(args.max_cycles),
        venue=args.venue,
        candidate_ids=args.select or None,
        custom_runner=custom_runner,
        compile_pdf=not args.no_pdf,
        certify_sonnet=args.certify_sonnet,
        hands_off=bool(getattr(args, "hands_off", False)),
        preregister=prereg_arg,
        ademp_framing=ademp_arg,
    )
    print(json.dumps(rep, indent=2))
    return 0 if (not getattr(args, "strict", False) or rep["converged"]) else 1


def _delegate_empirical(forwarded_argv: Sequence[str]) -> int:
    """Delegate `python -m qmars empirical ...` directly to `src.main.main()`."""
    from src import main as empirical_main

    fwd = list(forwarded_argv)
    cfg_env = get_env("QMARS_CONFIG")
    if cfg_env and not any(a == "--config" or a.startswith("--config=") for a in fwd):
        fwd = ["--config", cfg_env, *fwd]

    old_argv = sys.argv
    try:
        sys.argv = ["python -m qmars empirical", *fwd]
        return int(empirical_main.main())
    finally:
        sys.argv = old_argv


def _cmd_extract_effects(
    args: argparse.Namespace,
    *,
    router: Phase2LLMRouter | None = None,
) -> int:
    from src.meta_pdf_extractor import (
        confirm_extracted_coding,
        extract_effects_from_pdf_corpus,
    )

    work_dir = Path(args.work_dir)
    st = load_session_state(work_dir) if (work_dir / "session_state.json").is_file() else {}
    pdf_dir = getattr(args, "pdf_corpus_dir", None) or st.get("pdf_corpus_dir")
    if not pdf_dir:
        raise ValueError("`qmars extract-effects` requires `--pdf-corpus-dir <dir>` (or discovery session pdf_corpus_dir).")
    rt = _build_router(args, work_dir, router)
    prompt_txt = getattr(args, "prompt", None) or str(st.get("researcher_prompt") or "Extract quantitative primary-study effect sizes.")
    audit = extract_effects_from_pdf_corpus(
        pdf_dir,
        work_dir=work_dir,
        synthesis_prompt=prompt_txt,
        router=rt,
    )
    if getattr(args, "hands_off", False):
        audit = confirm_extracted_coding(
            work_dir,
            approve_all=True,
            note="Auto-confirmed 100% PyMuPDF quote-verified rows via --hands-off",
            hands_off=True,
        )
    if getattr(args, "json", False):
        print(json.dumps(audit, indent=2))
    else:
        print(
            f"[QMARS extract-effects] sign_off={audit['coding_sign_off']} | K={audit['included_studies_k']} "
            f"| M={audit['included_effects_m']} | quarantined={audit['n_quarantined_rows']} "
            f"| quote_verified={audit['all_included_host_quote_verified']}"
        )
    return 0


def _cmd_confirm_coding(args: argparse.Namespace) -> int:
    from src.meta_pdf_extractor import confirm_extracted_coding

    drops = [x.strip() for x in (getattr(args, "drop_es_ids", "") or "").split(",") if x.strip()]
    audit = confirm_extracted_coding(
        args.work_dir,
        approve_all=bool(getattr(args, "approve_all", True)),
        drop_es_ids=drops,
        note=args.note,
        hands_off=bool(getattr(args, "hands_off", False)),
    )
    if getattr(args, "json", False):
        print(json.dumps(audit, indent=2))
    else:
        print(
            f"[QMARS confirm-coding] {audit['coding_sign_off']} | K={audit['included_studies_k']} "
            f"| M={audit['included_effects_m']} | csv={audit['dataset_csv']}"
        )
    return 0


def _delegate_onboard(forwarded_argv: Sequence[str]) -> int:
    """Delegate `python -m qmars onboard ...` to `src.meta_onboard` (if `--meta-table`) or `src.dataset_stage`."""
    fwd = list(forwarded_argv)
    if any(a == "--meta-table" or a.startswith("--meta-table=") for a in fwd):
        from src import meta_onboard

        return int(meta_onboard.main(fwd))
    from src import dataset_stage

    cfg_env = get_env("QMARS_CONFIG")
    if (
        cfg_env
        and "--live" in fwd
        and not any(a == "--config" or a.startswith("--config=") for a in fwd)
    ):
        fwd = ["--config", cfg_env, *fwd]
    return int(dataset_stage.main(fwd))


def _cmd_gate_review(args: argparse.Namespace) -> int:
    """Invoke external QMAR v2.0.0 Five-Gate Gatekeeper as a sealed black-box subprocess."""
    import os
    import subprocess

    run_dir = Path(args.run_dir).resolve()
    pdf_path = run_dir / "paper.pdf"
    if not pdf_path.is_file():
        print(f"Error: paper.pdf not found in {run_dir}", file=sys.stderr)
        return 1

    qmar_home_raw = (
        get_env("QMAR_HOME")
        or get_env("QMARS_LSAR_HOME")
        or str(REPO_ROOT.parent / "LSAR-public")
    )
    qmar_root = Path(os.path.expandvars(qmar_home_raw)).expanduser().resolve()
    if not (qmar_root / "qmar" / "__main__.py").is_file():
        print(
            f"Error: QMAR v2.0.0 not found at {qmar_root}. Set QMAR_HOME to the QMAR repository root.",
            file=sys.stderr,
        )
        return 1

    venv_py = qmar_root / ".venv" / "bin" / "python"
    qmar_py = str(venv_py) if (venv_py.is_file() and os.access(str(venv_py), os.X_OK)) else sys.executable
    out_dir = run_dir / "qmar_v2_review"
    out_dir.mkdir(parents=True, exist_ok=True)

    venue_arg = args.venue or "auto"
    cmd = [
        qmar_py,
        "-m",
        "qmar",
        "review",
        str(pdf_path),
        "--venue",
        str(venue_arg),
        "--track",
        str(args.track),
        "--samples",
        str(args.samples),
        "--output-dir",
        str(out_dir),
        "--bundle-dir",
        str(run_dir),
        "--json",
    ]
    if args.strict:
        cmd.append("--strict-gate")

    proc = subprocess.run(
        cmd,
        cwd=str(qmar_root),
        capture_output=True,
        text=True,
        shell=False,
    )
    rep_path = out_dir / "QMAR_Gate_Report.json"
    md_path = out_dir / "QMAR_Gate_Report.md"
    if rep_path.is_file():
        (run_dir / "qmar_v2_gate_report.json").write_text(
            rep_path.read_text(encoding="utf-8"), encoding="utf-8"
        )
    if md_path.is_file():
        (run_dir / "qmar_v2_gate_report.md").write_text(
            md_path.read_text(encoding="utf-8"), encoding="utf-8"
        )

    if args.json and rep_path.is_file():
        print(rep_path.read_text(encoding="utf-8"))
    elif proc.stdout.strip():
        print(proc.stdout.strip())
    if proc.stderr.strip() and proc.returncode not in (0, 2):
        print(proc.stderr.strip(), file=sys.stderr)
    return int(proc.returncode)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m qmars",
        description=f"{SYSTEM_NAME} ({__version__}) -- {SYSTEM_FULL_NAME}",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"{SYSTEM_NAME} {__version__} ({SYSTEM_FULL_NAME})",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # discover
    p_disc = sub.add_parser(
        "discover",
        help="Phase A (methodology default): multi-source scan + local datasets -> ranked pending GapMemos",
    )
    p_disc.add_argument("--prompt", required=True, help="Free-text research prompt")
    p_disc.add_argument("--work-dir", required=True, help="Output directory for this discovery session")
    p_disc.add_argument(
        "--track",
        default="methodology",
        choices=["methodology", "empirical", "meta_analysis"],
        help="Study track: 'methodology' (default), 'empirical', or 'meta_analysis'",
    )
    p_disc.add_argument(
        "--dataset",
        default=None,
        help="Dataset registry ID for `--track empirical` or `--track meta_analysis` (schema-only discovery, zero raw row peeking)",
    )
    p_disc.add_argument(
        "--synthesis-mode",
        default=None,
        choices=["pairwise_che", "masem", "nma"],
        help="Synthesis engine mode for `--track meta_analysis` (pairwise_che, masem, or nma)",
    )
    p_disc.add_argument(
        "--pdf-corpus-dir",
        default=None,
        help="Directory of local full-text primary-study PDFs for `--track meta_analysis` Input Regime B",
    )
    p_disc.add_argument(
        "--stage-registry",
        default=None,
        help="Path to onboarded `<stage_dir>/registry.yaml` from `qmars onboard --meta-table`",
    )
    p_disc.add_argument(
        "--venue",
        default=None,
        help="Optional target venue profile (e.g. PSYCHOLOGICAL_METHODS, PSYCHOMETRIKA, JEBS, MBR, BRM, BIOMETRICAL_JOURNAL, STATISTICS_IN_MEDICINE)",
    )
    p_disc.add_argument(
        "--domain",
        default="general",
        choices=list(SUPPORTED_DOMAINS),
        help="Domain focus for Crossref methodological journal ISSNs & prompt framing (default: general)",
    )
    p_disc.add_argument("--n-candidates", type=int, default=3)
    p_disc.add_argument("--year-from", type=int, default=2020)
    p_disc.add_argument("--year-to", type=int, default=2026)
    p_disc.add_argument("--per-query", type=int, default=12)
    p_disc.add_argument("--include-openalex", action="store_true")
    p_disc.add_argument("--profile", default=str(V8_DEFAULT_PROFILE_PATH))
    p_disc.add_argument("--deepseek-only", action="store_true")
    p_disc.add_argument("--total-cap", type=float, default=5.00)
    p_disc.add_argument("--anthropic-cap", type=float, default=2.50)
    p_disc.add_argument("--deepseek-cap", type=float, default=2.50)
    p_disc.add_argument(
        "--preregister",
        action="store_true",
        help="Opt-in: enable formal preregistration & in-manuscript SHA-256 protocol disclosure (off by default)",
    )
    p_disc.add_argument(
        "--ademp",
        action="store_true",
        help="Opt-in: use explicit Morris et al. (2019) ADEMP headings & framing (off by default)",
    )
    p_disc.add_argument(
        "--hands-off",
        action="store_true",
        help="Opt-in hands-off mode: automatically confirm top-ranked candidate #1 after discovery",
    )

    # confirm
    p_conf = sub.add_parser(
        "confirm",
        help="Mandatory human sign-off gate approving selected candidate gap(s)",
    )
    p_conf.add_argument("--work-dir", required=True)
    p_conf.add_argument(
        "--select",
        type=int,
        action="append",
        required=True,
        help="Candidate rank ID(s) to approve",
    )
    p_conf.add_argument(
        "--note",
        default="Approved by researcher via qmars confirm",
        help="Human approval note recorded in provenance",
    )

    # run
    p_run = sub.add_parser(
        "run",
        help="Phase B (methodology): run freeze/execute/manuscript/audit on human-confirmed gap(s)",
    )
    p_run.add_argument("--work-dir", required=True)
    p_run.add_argument("--stages", default="freeze,execute,manuscript,audit")
    p_run.add_argument("--select", type=int, action="append", help="Optional subset of confirmed candidate IDs")
    p_run.add_argument("--venue", default=None, help="Optional target venue profile override")
    p_run.add_argument("--dry-run-reps", type=int, default=None, help="Optional exploratory reduced replication count")
    p_run.add_argument("--no-pdf", action="store_true")
    p_run.add_argument(
        "--certify-sonnet",
        action="store_true",
        help="Run optional final Claude Sonnet 5.5 native-PDF certification after DeepSeek CLEAN",
    )
    p_run.add_argument("--profile", default=str(V8_DEFAULT_PROFILE_PATH))
    p_run.add_argument("--deepseek-only", action="store_true")
    p_run.add_argument("--total-cap", type=float, default=5.00)
    p_run.add_argument("--anthropic-cap", type=float, default=2.50)
    p_run.add_argument("--deepseek-cap", type=float, default=2.50)
    p_run.add_argument(
        "--preregister",
        action="store_true",
        help="Opt-in: enable formal preregistration & in-manuscript SHA-256 protocol disclosure (off by default)",
    )
    p_run.add_argument(
        "--ademp",
        action="store_true",
        help="Opt-in: use explicit Morris et al. (2019) ADEMP headings & framing (off by default)",
    )
    p_run.add_argument(
        "--hands-off",
        action="store_true",
        help="Opt-in hands-off mode: auto-confirm candidate #1 if awaiting human confirmation",
    )
    p_run.add_argument(
        "--resume",
        action="store_true",
        help="Resume downstream DAG execution from intact hash-verified dag_checkpoint.json nodes",
    )

    # status
    p_st = sub.add_parser(
        "status",
        help="Inspect session state, confirmed gaps, SHA-256 digests, and USD spend",
    )
    p_st.add_argument("--work-dir", required=True)
    p_st.add_argument("--json", action="store_true", help="Emit status as JSON")

    # verify-pipeline
    p_vp = sub.add_parser(
        "verify-pipeline",
        help="Offline ($0 API) cryptographic verifier for W3C PROV-O, RO-Crate, hash-chain & \\val{} macro lineage",
    )
    p_vp.add_argument("--run-dir", required=True, help="Candidate, empirical run, or Phase 2 session directory")
    p_vp.add_argument(
        "--emit-if-missing",
        action="store_true",
        help="Emit provenance bundle first if verifying a pre-V9 run directory",
    )
    p_vp.add_argument("--json", action="store_true", help="Emit verification report as JSON")

    # verify-theory (V11 M3)
    p_vt = sub.add_parser(
        "verify-theory",
        help="Offline ($0 API) SymPy computer-algebra proof & asymptotic bias verifier",
    )
    p_vt.add_argument("--run-dir", required=True, help="Study/candidate directory")
    p_vt.add_argument("--proposition", action="append", default=None, help="Explicit proposition ID(s) to verify")
    p_vt.add_argument("--no-write", action="store_true", help="Do not write symbolic_proof_report.json")
    p_vt.add_argument("--json", action="store_true", help="Emit JSON report")

    # revise-rr (V11 M5 / L1)
    p_rr = sub.add_parser(
        "revise-rr",
        help="Run 3-Referee + Associate Editor R&R audit, surgical upgrades & RESPONSE_TO_REVIEWERS.pdf ($0 offline default)",
    )
    p_rr.add_argument("--run-dir", required=True, help="Study/candidate directory to audit and revise")
    p_rr.add_argument("--venue", default=None, help="Optional venue profile override")
    p_rr.add_argument("--track", default=None, choices=["methodology", "empirical", "meta_analysis"], help="Optional study track override")
    p_rr.add_argument("--offline", action="store_true", default=False, help="Zero-cost ($0.00) deterministic mode (default unless --live-llm or --profile is passed)")
    p_rr.add_argument("--live-llm", action="store_true", help="Opt-in live subscription CLI 3-Referee R&R & surgical LaTeX rewriter")
    p_rr.add_argument("--profile", default=None, help="Routing profile for live LLM R&R mode (default: runs/v11_qmars_claude_cli_sonnet_haiku.yaml)")
    p_rr.add_argument("--no-pdf", action="store_true", help="Skip pdflatex compilation")
    p_rr.add_argument("--json", action="store_true", help="Emit JSON summary")

    # ingest-venue (V11 M6)
    p_iv = sub.add_parser(
        "ingest-venue",
        help="Zero-shot ($0 API) PDF corpus profiler emitting a pure 7-bit ASCII VenueProfile YAML + norms report",
    )
    p_iv.add_argument("--pdf-dir", required=True, help="Directory of published sample PDFs for the target venue")
    p_iv.add_argument("--venue-id", required=True, help="Canonical uppercase venue ID (e.g., JREE, JEM, BIOMETRICS)")
    p_iv.add_argument("--full-name", default=None, help="Human-readable full journal title")
    p_iv.add_argument("--track", default="auto", choices=["auto", "methodology", "empirical"], help="Track classification")
    p_iv.add_argument("--abstract-max", type=int, default=None, help="Optional explicit abstract word cap")
    p_iv.add_argument("--guidelines-url", default="", help="Optional publisher author-guidelines URL")
    p_iv.add_argument("--output-yaml", default=None, help="Explicit output path for VenueProfile YAML")
    p_iv.add_argument("--register", action="store_true", help="Write directly to data_registry/venues/<venue_id>.yaml")
    p_iv.add_argument("--output-json", default=None, help="Optional output path for JSON corpus norms report")
    p_iv.add_argument("--json", action="store_true", help="Print JSON payload")

    # spawn-methods
    p_sm = sub.add_parser(
        "spawn-methods",
        help="Spawn a data-calibrated methodological simulation GapMemo session from a completed empirical run",
    )
    p_sm.add_argument("--from-empirical", required=True, help="Completed empirical run directory")
    p_sm.add_argument("--work-dir", required=True, help="Output directory for spawned methodological session")
    p_sm.add_argument(
        "--hands-off",
        action="store_true",
        help="Opt-in hands-off mode: auto-confirm the spawned GapMemo",
    )
    p_sm.add_argument(
        "--preregister",
        action="store_true",
        help="Opt-in formal preregistration / ADEMP framing (off by default)",
    )
    p_sm.add_argument("--findings-memory", default=None, help="Optional FindingsMemory YAML path to record KG v3 edges")

    # compare-venues (V10 M5)
    p_cv = sub.add_parser(
        "compare-venues",
        help="Offline ($0 API) deterministic venue-corpus parity audit comparing run(s) against published journal norms",
    )
    p_cv.add_argument(
        "--run-dir",
        action="append",
        required=True,
        help="Run/candidate directory, session directory, or glob pattern (repeatable)",
    )
    p_cv.add_argument("--venue", default=None, help="Optional venue profile override")
    p_cv.add_argument("--track", default=None, choices=["methodology", "empirical", "meta_analysis"], help="Optional study track override")
    p_cv.add_argument("--output-md", default=None, help="Optional output path for Markdown comparison table")
    p_cv.add_argument("--output-json", default=None, help="Optional output path for JSON comparison payload")
    p_cv.add_argument("--json", action="store_true", help="Print JSON payload instead of Markdown table")
    p_cv.add_argument("--strict", action="store_true", help="Exit 1 if any evaluated run has venue-parity errors")

    # run-loop (V10 M5)
    p_rl = sub.add_parser(
        "run-loop",
        help="Run V10 self-correcting Plan -> Execute -> Synthesize -> VenueParity + 7-D Review -> Upstream Repair loop",
    )
    p_rl.add_argument("--work-dir", required=True, help="Session working directory")
    p_rl.add_argument("--max-cycles", type=int, default=2, help="Maximum closed-loop convergence cycles (default: 2)")
    p_rl.add_argument("--select", type=int, action="append", help="Optional subset of confirmed candidate IDs")
    p_rl.add_argument("--venue", default=None, help="Optional target venue profile override")
    p_rl.add_argument("--no-pdf", action="store_true")
    p_rl.add_argument("--certify-sonnet", action="store_true")
    p_rl.add_argument("--profile", default=str(REPO_ROOT / "runs" / "v12_qmars_claude_cli_sonnet_haiku.yaml"))
    p_rl.add_argument("--deepseek-only", action="store_true")
    p_rl.add_argument("--total-cap", type=float, default=7.00)
    p_rl.add_argument("--anthropic-cap", type=float, default=7.00)
    p_rl.add_argument("--deepseek-cap", type=float, default=0.00)
    p_rl.add_argument("--preregister", action="store_true")
    p_rl.add_argument("--ademp", action="store_true")
    p_rl.add_argument("--hands-off", action="store_true")
    p_rl.add_argument("--strict", action="store_true", help="Exit 1 if loop does not converge within --max-cycles")

    # extract-effects (V12 M0/M5)
    p_ee = sub.add_parser(
        "extract-effects",
        help="Run PRISMA 2020 dual-pass full-text PDF quantitative extraction & PyMuPDF quote provenance audit",
    )
    p_ee.add_argument("--work-dir", required=True, help="Meta-analysis session directory")
    p_ee.add_argument("--pdf-corpus-dir", default=None, help="Directory of local full-text primary-study PDFs")
    p_ee.add_argument("--prompt", default=None, help="Optional PICO/PECO extraction prompt override")
    p_ee.add_argument("--profile", default=str(REPO_ROOT / "runs" / "v12_qmars_claude_cli_sonnet_haiku.yaml"))
    p_ee.add_argument("--deepseek-only", action="store_true")
    p_ee.add_argument("--total-cap", type=float, default=7.00)
    p_ee.add_argument("--anthropic-cap", type=float, default=7.00)
    p_ee.add_argument("--deepseek-cap", type=float, default=0.00)
    p_ee.add_argument("--hands-off", action="store_true", help="Auto-confirm ONLY if 100% of extracted rows carry host-verified PDF quotes")
    p_ee.add_argument("--json", action="store_true")

    # confirm-coding (V12 M0/M5)
    p_cc = sub.add_parser(
        "confirm-coding",
        help="Human confirmation gate approving verified full-text PDF effect extractions before pooling",
    )
    p_cc.add_argument("--work-dir", required=True, help="Meta-analysis session directory containing extraction_audit.json")
    p_cc.add_argument("--approve-all", action="store_true", default=True, help="Approve all host-verified rows (default: True)")
    p_cc.add_argument("--drop-es-ids", default="", help="Optional comma-separated es_id values to drop during review")
    p_cc.add_argument("--note", default="Approved by researcher via qmars confirm-coding")
    p_cc.add_argument("--hands-off", action="store_true")
    p_cc.add_argument("--json", action="store_true")

    # gate-review (QMAR v2.0.0 sealed external black-box gatekeeper subprocess)
    p_gr = sub.add_parser(
        "gate-review",
        help="Invoke external QMAR v2.0.0 Five-Gate Gatekeeper via isolated black-box subprocess",
    )
    p_gr.add_argument("--run-dir", required=True, help="Completed candidate/run directory containing paper.pdf")
    p_gr.add_argument("--venue", default=None, help="Target venue key (defaults to run's venue or auto)")
    p_gr.add_argument("--track", default="auto", choices=["auto", "empirical", "methodology", "meta_analysis"])
    p_gr.add_argument("--samples", type=int, default=3, help="Initial adversarial referee draws (default: 3)")
    p_gr.add_argument("--strict", action="store_true", help="Exit 2 when QMAR gatekeeper does not certify PASS")
    p_gr.add_argument("--json", action="store_true", help="Print QMAR_Gate_Report JSON to stdout")

    # empirical (documented in --help; raw args intercepted before parse_args)
    sub.add_parser(
        "empirical",
        help="Run V7 12-state empirical study pipeline (delegates all flags to src.main)",
    )

    # onboard (documented in --help; raw args intercepted before parse_args)
    sub.add_parser(
        "onboard",
        help="Onboard unseen dataset + technical documentation (delegates all flags to src.dataset_stage)",
    )

    return parser


def main(
    argv: Sequence[str] | None = None,
    *,
    router: Phase2LLMRouter | None = None,
    transport: Transport | None = None,
    custom_runner: CustomSimRunner | None = None,
) -> int:
    """Primary QMARS CLI dispatcher."""
    sync_legacy_env()
    raw_argv = list(sys.argv[1:] if argv is None else argv)

    if raw_argv and raw_argv[0] == "empirical":
        return _delegate_empirical(raw_argv[1:])
    if raw_argv and raw_argv[0] == "onboard":
        return _delegate_onboard(raw_argv[1:])

    parser = build_parser()
    args = parser.parse_args(raw_argv)

    if args.command == "discover":
        return _cmd_discover(args, router=router, transport=transport)
    if args.command == "confirm":
        return _cmd_confirm(args)
    if args.command == "run":
        return _cmd_run(args, router=router, custom_runner=custom_runner)
    if args.command == "status":
        return _cmd_status(args)
    if args.command == "verify-pipeline":
        return _cmd_verify_pipeline(args)
    if args.command == "verify-theory":
        return _cmd_verify_theory(args)
    if args.command == "revise-rr":
        return _cmd_revise_rr(args)
    if args.command == "ingest-venue":
        return _cmd_ingest_venue(args)
    if args.command == "spawn-methods":
        return _cmd_spawn_methods(args)
    if args.command == "compare-venues":
        return _cmd_compare_venues(args)
    if args.command == "run-loop":
        return _cmd_run_loop(args, router=router, custom_runner=custom_runner)
    if args.command == "extract-effects":
        return _cmd_extract_effects(args, router=router)
    if args.command == "confirm-coding":
        return _cmd_confirm_coding(args)
    if args.command == "gate-review":
        return _cmd_gate_review(args)
    raise ValueError(f"Unhandled subcommand: {args.command!r}")
