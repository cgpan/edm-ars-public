#!/usr/bin/env python
"""EDM-ARS V7 Phase 2 Automated Prompt-Driven Methodological Pipeline CLI.

Two-phase human-in-the-loop workflow (default routing: deepseek-flash + claude-haiku-5-5):

  1. Discover gaps automatically from a researcher's prompt (STOPS at confirmation gate):
       .venv/bin/python scripts/v7_phase2_orchestrate.py discover \\
         --prompt "Compare multilevel missing-data imputation methods for longitudinal growth models" \\
         --work-dir output/v7_phase2_auto_demo

  2. Review ``gap_candidates.md`` and explicitly confirm one or more gap(s):
       .venv/bin/python scripts/v7_phase2_orchestrate.py confirm \\
         --work-dir output/v7_phase2_auto_demo --select 1 --note "Approved for ADEMP execution"

  3. Run downstream stages (ADEMP Red-Teamer + SHA-256 freeze -> simulation -> manuscript -> audit):
       .venv/bin/python scripts/v7_phase2_orchestrate.py run \\
         --work-dir output/v7_phase2_auto_demo [--stages freeze,execute,manuscript,audit]

  4. Inspect session status, SHA-256 digests, and per-provider spend:
       .venv/bin/python scripts/v7_phase2_orchestrate.py status \\
         --work-dir output/v7_phase2_auto_demo
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

load_dotenv(ROOT / ".env")

from src.research.auto_gap_discovery import (
    confirm_gap_candidates,
    discover_methodological_gaps,
)
from src.research.llm_router import (
    DEFAULT_PROFILE_PATH,
    Phase2BudgetTracker,
    Phase2LLMRouter,
)
from src.research.phase2_orchestrator import (
    load_session_state,
    run_downstream_for_confirmed,
)


def _build_router(args: argparse.Namespace, work_dir: Path) -> Phase2LLMRouter:
    budget = Phase2BudgetTracker.load_or_create(
        work_dir / "budget_ledger.json",
        total_cap_usd=float(getattr(args, "total_cap", 5.00)),
        anthropic_cap_usd=float(getattr(args, "anthropic_cap", 2.50)),
        deepseek_cap_usd=float(getattr(args, "deepseek_cap", 2.50)),
    )
    return Phase2LLMRouter(
        profile_path=Path(getattr(args, "profile", DEFAULT_PROFILE_PATH)),
        budget=budget,
        deepseek_only=bool(getattr(args, "deepseek_only", False)),
    )


def _cmd_discover(args: argparse.Namespace) -> int:
    work_dir = Path(args.work_dir)
    router = _build_router(args, work_dir)
    print(f"[Phase 2 Discover] Prompt: {args.prompt}")
    print(f"[Phase 2 Discover] Profile: {args.profile} | deepseek_only={args.deepseek_only}")
    session = discover_methodological_gaps(
        researcher_prompt=args.prompt,
        work_dir=work_dir,
        repo_root=ROOT,
        router=router,
        n_candidates=args.n_candidates,
        years=(args.year_from, args.year_to),
        per_query=args.per_query,
        include_openalex=args.include_openalex,
    )
    print(f"\n[Discovery Complete] Retrieved {session.n_papers_retrieved} unique papers | "
          f"{len(session.local_datasets)} local datasets cataloged | "
          f"spend=${session.budget_summary['total_spend_usd']:.4f} "
          f"({session.budget_summary['by_provider_usd']})")
    print("\nRanked Gap Candidates (ALL sign_off=PENDING — awaiting your confirmation):")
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
        f"Confirm with: .venv/bin/python scripts/v7_phase2_orchestrate.py confirm "
        f"--work-dir {work_dir} --select 1 --note \"Approved\""
    )
    return 0


def _cmd_confirm(args: argparse.Namespace) -> int:
    work_dir = Path(args.work_dir)
    res = confirm_gap_candidates(
        work_dir=work_dir,
        selected_ids=args.select,
        sign_off_note=args.note,
    )
    print(f"[Confirmed!] status={res['status']} | confirmed_ids={res['confirmed_candidate_ids']}")
    for rec in res["approved"]:
        print(
            f"  - Candidate {rec['candidate_id']}: sign_off={rec['sign_off']} | "
            f"gap_memo_sha256={rec['gap_memo_sha256'][:16]}... | dir={rec['candidate_dir']}"
        )
    print(
        f"\nNext: .venv/bin/python scripts/v7_phase2_orchestrate.py run --work-dir {work_dir}"
    )
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    work_dir = Path(args.work_dir)
    router = _build_router(args, work_dir)
    stages = [s.strip() for s in args.stages.split(",") if s.strip()]
    res = run_downstream_for_confirmed(
        work_dir=work_dir,
        router=router,
        stages=stages,
        candidate_ids=args.select or None,
        dry_run_reps=args.dry_run_reps,
        compile_pdf=not args.no_pdf,
        certify_sonnet=args.certify_sonnet,
    )
    print(json.dumps(res, indent=2))
    return 0


def _cmd_status(args: argparse.Namespace) -> int:
    work_dir = Path(args.work_dir)
    state = load_session_state(work_dir)
    budget_p = work_dir / "budget_ledger.json"
    budget = json.loads(budget_p.read_text(encoding="utf-8")) if budget_p.is_file() else {}
    print(f"Work Dir   : {work_dir}")
    print(f"Status     : {state.get('status')}")
    print(f"Prompt     : {state.get('researcher_prompt')}")
    print(f"Confirmed  : {state.get('confirmed_candidate_ids')}")
    print(f"Total Cost : ${budget.get('total_spend_usd', 0.0):.4f} | By Provider: {budget.get('by_provider_usd', {})}")
    for cid, st in sorted((state.get("candidate_stages") or {}).items()):
        print(f"  Candidate {cid}: {st}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="EDM-ARS V7 Phase 2 Automated Prompt-Driven Gap Discovery & Downstream Pipeline"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # discover
    p_disc = sub.add_parser("discover", help="Phase A: scan literature + local datasets -> ranked pending GapMemos")
    p_disc.add_argument("--prompt", required=True, help="Researcher's free-text methodological research prompt")
    p_disc.add_argument("--work-dir", required=True, help="Output directory for this discovery session")
    p_disc.add_argument("--n-candidates", type=int, default=3)
    p_disc.add_argument("--year-from", type=int, default=2020)
    p_disc.add_argument("--year-to", type=int, default=2026)
    p_disc.add_argument("--per-query", type=int, default=12)
    p_disc.add_argument("--include-openalex", action="store_true")
    p_disc.add_argument("--profile", default=str(DEFAULT_PROFILE_PATH))
    p_disc.add_argument("--deepseek-only", action="store_true")
    p_disc.add_argument("--total-cap", type=float, default=5.00)
    p_disc.add_argument("--anthropic-cap", type=float, default=2.50)
    p_disc.add_argument("--deepseek-cap", type=float, default=2.50)
    p_disc.set_defaults(func=_cmd_discover)

    # confirm
    p_conf = sub.add_parser("confirm", help="Mandatory human sign-off gate approving selected candidate gap(s)")
    p_conf.add_argument("--work-dir", required=True)
    p_conf.add_argument("--select", type=int, action="append", required=True, help="Candidate rank ID(s) to approve")
    p_conf.add_argument("--note", required=True, help="Explicit human approval note recorded in provenance")
    p_conf.set_defaults(func=_cmd_confirm)

    # run
    p_run = sub.add_parser("run", help="Phase B: run downstream freeze/execute/manuscript/audit on confirmed gap(s)")
    p_run.add_argument("--work-dir", required=True)
    p_run.add_argument("--stages", default="freeze,execute,manuscript,audit")
    p_run.add_argument("--select", type=int, action="append", help="Optional subset of confirmed candidate IDs")
    p_run.add_argument("--dry-run-reps", type=int, default=None, help="Optional exploratory reduced replication count")
    p_run.add_argument("--no-pdf", action="store_true")
    p_run.add_argument("--certify-sonnet", action="store_true", help="Run optional final Claude Sonnet 5.5 native-PDF audit after DeepSeek CLEAN")
    p_run.add_argument("--profile", default=str(DEFAULT_PROFILE_PATH))
    p_run.add_argument("--deepseek-only", action="store_true")
    p_run.add_argument("--total-cap", type=float, default=5.00)
    p_run.add_argument("--anthropic-cap", type=float, default=2.50)
    p_run.add_argument("--deepseek-cap", type=float, default=2.50)
    p_run.set_defaults(func=_cmd_run)

    # status
    p_st = sub.add_parser("status", help="Inspect session state, confirmed gaps, SHA-256 digests, and spend")
    p_st.add_argument("--work-dir", required=True)
    p_st.set_defaults(func=_cmd_status)

    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
