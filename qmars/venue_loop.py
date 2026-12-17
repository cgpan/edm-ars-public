"""QMARS Version 10 (`v10.0.0`) Closed-Loop Venue-Parity Orchestrator (`qmars/venue_loop.py`).

Implements the continuous self-correcting scientific research cycle:
  `Make Plan / Freeze -> Execute -> Synthesize Manuscript -> Compare Results with Venue
   (VenueParityComparator + Calibrated 7-D Review Gate) -> Check Limitations & Stage-Owner
   Routing -> Targeted Upstream Invalidation & Re-Execution -> Re-Verify`.
"""
from __future__ import annotations

import glob
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from qmars.empirical_design import (
    confirm_empirical_candidates,
    freeze_empirical_design,
    reconcile_empirical_deviations,
)
from qmars.kernel.contracts import utc_now_iso
from qmars.provenance_dag import emit_provenance_bundle, verify_pipeline_bundle
from qmars.replication_export import export_replication_package
from src.research.auto_gap_discovery import confirm_gap_candidates
from src.research.canonical_bibliography import write_two_tier_bibliography_bundle
from src.research.empirical_review_gate import score_empirical_study
from src.research.llm_router import Phase2LLMRouter
from src.research.methods_review_gate import score_methodological_study
from src.research.phase2_orchestrator import (
    REPO_ROOT,
    CustomSimRunner,
    load_session_state,
    run_downstream_for_confirmed,
    save_session_state,
)
from src.research.v7_bridge import HumanSignOffRequiredError
from src.research.venue_parity import (
    STAGE_DGP_OR_CODE,
    STAGE_DISCOVERY_BIB,
    STAGE_DISPLAY_GRAPHICS,
    STAGE_FORMAT_GOVERNANCE,
    STAGE_OPEN_SCIENCE,
    STAGE_PROSE_SYNTHESIS,
    STAGE_THEORY_MATH,
    VenueParityComparator,
    VenueParityReport,
    render_venue_comparison_markdown,
)


def resolve_run_directories(raw_specs: Sequence[str | Path]) -> list[Path]:
    """Expand explicit paths, globs, or Phase 2 session directories into concrete run/candidate directories."""
    resolved: list[Path] = []
    seen: set[Path] = set()
    for spec in raw_specs:
        s = str(spec)
        matches = [Path(m) for m in sorted(glob.glob(s))] if any(ch in s for ch in "*?[") else [Path(s)]
        for p in matches:
            if not p.is_dir():
                continue
            sess_p = p / "session_state.json"
            if (
                sess_p.is_file()
                and not (p / "paper.tex").is_file()
                and not (p / "results.json").is_file()
            ):
                try:
                    st = json.loads(sess_p.read_text(encoding="utf-8"))
                    cdirs = st.get("candidate_dirs") or {}
                    conf = [str(x) for x in (st.get("confirmed_candidate_ids") or list(cdirs.keys()))]
                    for cid in conf:
                        if cid in cdirs and Path(cdirs[cid]).is_dir():
                            cp = Path(cdirs[cid]).resolve()
                            if cp not in seen:
                                seen.add(cp)
                                resolved.append(cp)
                    continue
                except (OSError, ValueError):
                    pass
            rp = p.resolve()
            if rp not in seen:
                seen.add(rp)
                resolved.append(rp)
    return resolved


def compare_venues_for_runs(
    run_specs: Sequence[str | Path],
    *,
    venue: str | None = None,
    track: str | None = None,
    output_md: str | Path | None = None,
    output_json: str | Path | None = None,
) -> dict[str, Any]:
    """Evaluate 1..N run directories against V10 empirical venue norms (`$0` API spend)."""
    targets = resolve_run_directories(run_specs)
    if not targets:
        raise FileNotFoundError(f"No valid run or candidate directories matched: {list(run_specs)}")

    comparator = VenueParityComparator()
    reports: list[VenueParityReport] = []
    for rdir in targets:
        rep = comparator.evaluate(rdir, venue=venue, track=track)
        (rdir / "venue_parity_report.json").write_text(
            json.dumps(rep.to_dict(), indent=2) + "\n",
            encoding="utf-8",
        )
        reports.append(rep)

    markdown = render_venue_comparison_markdown(reports)
    if output_md is not None:
        md_p = Path(output_md)
        md_p.parent.mkdir(parents=True, exist_ok=True)
        md_p.write_text(markdown, encoding="utf-8")

    payload = {
        "schema_version": "v10-venue-comparison/1",
        "generated_at": utc_now_iso(),
        "n_runs": len(reports),
        "n_passed": sum(1 for r in reports if r.passed),
        "mean_parity_score": round(sum(r.parity_score for r in reports) / max(len(reports), 1), 3),
        "reports": [r.to_dict() for r in reports],
        "markdown": markdown,
    }
    if output_json is not None:
        js_p = Path(output_json)
        js_p.parent.mkdir(parents=True, exist_ok=True)
        js_p.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def _apply_upstream_stage_repairs(
    candidate_dir: Path,
    parity_rep: VenueParityReport,
    gate_flags: Sequence[str],
    *,
    cycle_idx: int,
    track: str,
) -> dict[str, Any]:
    """Invalidate owned upstream stage checkpoints & write targeted repair directives for Cycle `cycle_idx + 1`."""
    owners = set(parity_rep.stage_routing_plan.keys())
    actions: list[str] = []
    next_stages: list[str] = []
    ckpt_dir = candidate_dir / "draft_sections"

    def _clear_section_ckpts(sec_ids: Sequence[str]) -> None:
        if not ckpt_dir.is_dir():
            return
        for sid in sec_ids:
            for suf in (".tex", "_mf.json"):
                fp = ckpt_dir / f"{sid}{suf}"
                if fp.is_file():
                    fp.unlink()
                    actions.append(f"invalidated_section:{sid}")

    if STAGE_OPEN_SCIENCE in owners or not (candidate_dir / "replication_package" / "README.md").is_file():
        export_replication_package(candidate_dir, track=track)
        actions.append("rebuilt_replication_package")

    if STAGE_DISCOVERY_BIB in owners:
        write_two_tier_bibliography_bundle(candidate_dir)
        _clear_section_ckpts(("introduction", "theory", "discussion"))
        actions.append("enriched_two_tier_bibliography")
        if "manuscript" not in next_stages:
            next_stages.append("manuscript")

    if STAGE_DGP_OR_CODE in owners:
        _clear_section_ckpts(("abstract", "theory", "methods", "results", "empirical", "discussion"))
        for st_name in ("execute", "manuscript"):
            if st_name not in next_stages:
                next_stages.append(st_name)
        actions.append("scheduled_confirmatory_reexecution")

    if STAGE_THEORY_MATH in owners:
        _clear_section_ckpts(("theory",))
        if "manuscript" not in next_stages:
            next_stages.append("manuscript")

    if STAGE_DISPLAY_GRAPHICS in owners:
        _clear_section_ckpts(("results", "empirical"))
        if "manuscript" not in next_stages:
            next_stages.append("manuscript")

    if STAGE_PROSE_SYNTHESIS in owners or STAGE_FORMAT_GOVERNANCE in owners or gate_flags:
        _clear_section_ckpts(("abstract", "introduction", "methods", "results", "empirical", "discussion"))
        if "manuscript" not in next_stages:
            next_stages.append("manuscript")

    if not next_stages:
        _clear_section_ckpts(("abstract", "theory", "results", "discussion"))
        next_stages.append("manuscript")

    directives = [
        f"[{f.code} -> {f.stage_owner}] {f.message} (observed={f.observed}, target={f.target})"
        for f in parity_rep.findings
    ]
    directives.extend(f"[REVIEW_GATE_FLAG] {flg}" for flg in gate_flags)

    feedback_payload = {
        "cycle": cycle_idx,
        "updated_at": utc_now_iso(),
        "venue": parity_rep.venue,
        "triggered_stage_owners": sorted(owners),
        "actions_applied": actions,
        "next_stages": next_stages,
        "remediation_directives": directives,
    }
    (candidate_dir / "venue_loop_feedback.json").write_text(
        json.dumps(feedback_payload, indent=2) + "\n",
        encoding="utf-8",
    )
    return feedback_payload


def run_venue_parity_loop(
    *,
    work_dir: str | Path,
    router: Phase2LLMRouter,
    max_cycles: int = 2,
    venue: str | None = None,
    candidate_ids: Sequence[int] | None = None,
    custom_runner: CustomSimRunner | None = None,
    compile_pdf: bool = True,
    certify_sonnet: bool = False,
    hands_off: bool = False,
    preregister: bool | None = None,
    ademp_framing: bool | None = None,
) -> dict[str, Any]:
    """Execute the V10 Closed-Loop Research & Venue-Parity Convergence Engine (`1..max_cycles`)."""
    wdir = Path(work_dir)
    st = load_session_state(wdir)
    track = str(st.get("track") or "methodology")

    if hands_off and not (st.get("confirmed_candidate_ids") or []):
        if track == "empirical":
            confirm_empirical_candidates(
                work_dir=wdir,
                selected_ids=candidate_ids or [1],
                note="Auto-confirmed via qmars run-loop --hands-off",
            )
        else:
            confirm_gap_candidates(
                work_dir=wdir,
                selected_ids=candidate_ids or [1],
                sign_off_note="Auto-confirmed via qmars run-loop --hands-off",
            )
        st = load_session_state(wdir)

    confirmed = [int(x) for x in (st.get("confirmed_candidate_ids") or [])]
    if not confirmed:
        raise HumanSignOffRequiredError(
            f"Session at {wdir} has 0 confirmed candidates. Run `qmars confirm` (or pass `--hands-off`) first."
        )
    targets = [int(i) for i in candidate_ids] if candidate_ids else confirmed
    eff_venue = venue or st.get("target_venue") or None
    comparator = VenueParityComparator()

    cycles_history: list[dict[str, Any]] = []
    next_stages_by_cid: dict[int, list[str]] = {
        cid: ["freeze", "execute", "manuscript"] for cid in targets
    }
    converged = False

    for cycle in range(1, max(1, int(max_cycles)) + 1):
        cycle_rec: dict[str, Any] = {
            "cycle": cycle,
            "started_at": utc_now_iso(),
            "candidates": {},
        }
        all_cids_converged = True

        if track == "empirical":
            eff_prereg = bool(st.get("preregister", False) if preregister is None else preregister)
            for cid in targets:
                cdir = Path(st["candidate_dirs"][str(cid)])
                if not (cdir / "frozen_empirical_design.json").is_file():
                    freeze_empirical_design(
                        candidate_dir=cdir,
                        router=router,
                        target_venue=eff_venue,
                        preregister=eff_prereg,
                        repo_root=REPO_ROOT,
                    )
                if (cdir / "results.json").is_file():
                    reconcile_empirical_deviations(cdir)
                export_replication_package(cdir, track="empirical")
                parity = comparator.evaluate(cdir, venue=eff_venue, track="empirical")
                (cdir / "venue_parity_report.json").write_text(
                    json.dumps(parity.to_dict(), indent=2) + "\n", encoding="utf-8"
                )
                emit_provenance_bundle(cdir, track="empirical")
                gate = score_empirical_study(cdir, router=router)
                emit_provenance_bundle(cdir, track="empirical")
                vbundle = verify_pipeline_bundle(cdir)
                cid_ok = bool(parity.passed and gate.passed and vbundle["verified"])
                repair_plan: dict[str, Any] = {}
                if not cid_ok and cycle < max_cycles:
                    all_cids_converged = False
                    repair_plan = _apply_upstream_stage_repairs(
                        cdir, parity, gate.deterministic_flags, cycle_idx=cycle, track="empirical"
                    )
                elif not cid_ok:
                    all_cids_converged = False
                cycle_rec["candidates"][str(cid)] = {
                    "candidate_dir": str(cdir),
                    "converged": cid_ok,
                    "parity_passed": parity.passed,
                    "parity_score": parity.parity_score,
                    "parity_errors": parity.error_count,
                    "review_gate_passed": gate.passed,
                    "review_gate_median": gate.overall_median,
                    "provenance_verified": vbundle["verified"],
                    "stage_routing_plan": parity.stage_routing_plan,
                    "limitations_delta": parity.limitations_delta,
                    "repair_plan": repair_plan,
                }
        else:
            # Execute needed stages per candidate (ALWAYS confirmatory full replications inside run-loop: dry_run_reps=None!)
            union_stages: list[str] = []
            for st_name in ("freeze", "execute", "manuscript"):
                if any(st_name in next_stages_by_cid[cid] for cid in targets):
                    union_stages.append(st_name)
            if union_stages:
                run_downstream_for_confirmed(
                    work_dir=wdir,
                    router=router,
                    stages=union_stages,
                    candidate_ids=targets,
                    custom_runner=custom_runner,
                    dry_run_reps=None,
                    compile_pdf=compile_pdf,
                    certify_sonnet=certify_sonnet,
                    venue=eff_venue,
                    preregister=preregister,
                    ademp_framing=ademp_framing,
                    resume=False,
                )
            st = load_session_state(wdir)
            for cid in targets:
                cdir = Path(st["candidate_dirs"][str(cid)])
                parity = comparator.evaluate(cdir, venue=eff_venue, track="methodology")
                (cdir / "venue_parity_report.json").write_text(
                    json.dumps(parity.to_dict(), indent=2) + "\n", encoding="utf-8"
                )
                gate = score_methodological_study(
                    cdir,
                    router=router,
                    certify_sonnet=certify_sonnet,
                )
                emit_provenance_bundle(cdir, track="methodology")
                vbundle = verify_pipeline_bundle(cdir)
                cid_ok = bool(parity.passed and gate.passed and vbundle["verified"])
                repair_plan = {}
                if not cid_ok and cycle < max_cycles:
                    all_cids_converged = False
                    repair_plan = _apply_upstream_stage_repairs(
                        cdir, parity, gate.deterministic_flags, cycle_idx=cycle, track="methodology"
                    )
                    next_stages_by_cid[cid] = list(repair_plan["next_stages"])
                elif not cid_ok:
                    all_cids_converged = False
                cycle_rec["candidates"][str(cid)] = {
                    "candidate_dir": str(cdir),
                    "converged": cid_ok,
                    "parity_passed": parity.passed,
                    "parity_score": parity.parity_score,
                    "parity_errors": parity.error_count,
                    "review_gate_passed": gate.passed,
                    "review_gate_median": gate.overall_median,
                    "provenance_verified": vbundle["verified"],
                    "stage_routing_plan": parity.stage_routing_plan,
                    "limitations_delta": parity.limitations_delta,
                    "repair_plan": repair_plan,
                }

        cycle_rec["finished_at"] = utc_now_iso()
        cycle_rec["all_converged"] = all_cids_converged
        cycles_history.append(cycle_rec)
        if all_cids_converged:
            converged = True
            break

    st = load_session_state(wdir)
    st["venue_loop_converged"] = converged
    st["venue_loop_cycles_executed"] = len(cycles_history)
    save_session_state(wdir, st)
    router.budget.save(wdir / "budget_ledger.json")

    summary_payload = {
        "schema_version": "v10-venue-parity-loop/1",
        "work_dir": str(wdir),
        "track": track,
        "venue": eff_venue,
        "converged": converged,
        "cycles_executed": len(cycles_history),
        "max_cycles": max_cycles,
        "cycles": cycles_history,
    }
    (wdir / "venue_loop_history.json").write_text(
        json.dumps(summary_payload, indent=2) + "\n", encoding="utf-8"
    )

    # Render human-readable cycle progression Markdown report
    md = [
        "# QMARS V10 Closed-Loop Venue-Parity Convergence Report",
        "",
        f"- **Work Dir**: `{wdir}`",
        f"- **Track**: `{track}` | **Target Venue**: `{eff_venue or 'auto'}`",
        f"- **Converged**: `{converged}` ({len(cycles_history)}/{max_cycles} cycle(s))",
        "",
        "| Cycle | Candidate | Parity Score | Parity Errors | 7-D Review Median | Provenance | Converged | Triggered Stage Owners |",
        "| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |",
    ]
    for cyc in cycles_history:
        cnum = cyc["cycle"]
        for cid_s, crec in cyc["candidates"].items():
            owners_s = ", ".join(sorted((crec.get("stage_routing_plan") or {}).keys())) or "(none)"
            md.append(
                f"| {cnum} | #{cid_s} | {crec['parity_score']:.1f} | {crec['parity_errors']} | "
                f"{crec['review_gate_median']:.2f} | {'PASS' if crec['provenance_verified'] else 'FAIL'} | "
                f"{'YES' if crec['converged'] else 'NO'} | {owners_s} |"
            )
    (wdir / "VENUE_LOOP_REPORT.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    return summary_payload
