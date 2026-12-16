"""V7 M4.4 — Modular Stage Hooks extracted out of ``src/orchestrator.py``.

Every hook is strictly gated behind ``v7.enabled`` + its subsystem flag and
fails gracefully (non-fatal) so legacy V6 / Phase 1j pipelines remain unaffected.
"""
from __future__ import annotations

from typing import Any, Callable, Mapping, Sequence


def _v7_cfg(config: Mapping[str, Any] | None) -> dict[str, Any]:
    raw = (config or {}).get("v7")
    return dict(raw) if isinstance(raw, Mapping) else {}


def filter_v7_skills(
    *,
    config: Mapping[str, Any] | None,
    task_type: str | None,
    agent_name: str,
    skills: list[Any],
) -> list[Any]:
    """V7 M2.3 lean context skill scoping (gated behind ``v7.enabled`` + ``v7.claim_ledger``).

    Keeps the rendered system prompt byte-identical across section calls
    (preserving Anthropic prompt caching) while pruning skills superseded by
    Display-First Subgraph and Claim Cards.
    """
    cfg = config or {}
    v7 = _v7_cfg(cfg)
    cl_cfg = v7.get("claim_ledger") if isinstance(v7.get("claim_ledger"), Mapping) else {}
    if not (v7.get("enabled") and cl_cfg.get("enabled") and cl_cfg.get("lean_skills", True)):
        return skills

    role = str(agent_name or "").strip().lower()
    venue_cfg = cfg.get("writer") if isinstance(cfg.get("writer"), Mapping) else {}
    is_journal = (
        str(venue_cfg.get("venue_format") or "").lower() == "journal"
        or bool(venue_cfg.get("venue"))
    )
    drop_names: set[str] = set()
    if role in ("writer", "writer_prose", "writer_technical"):
        if is_journal:
            drop_names.add("acm-acmart-sigconf-template")
        drop_names.update(
            {
                "r-bridge-execution",
                "train-only-preprocessing",
                "shap-explainer-selection",
                "cluster-id-reconstruction-from-fingerprints",
                "latex-figure-discipline",
                "latex-table-discipline",
                "nature-figure-audit",
                "bootstrap-confidence-intervals",
                "clustered-bootstrap-ci-and-icc",
                "class-imbalance-parity",
                "subgroup-fairness-analysis",
                "calibration-reporting",
                "prediction-rigor-extensions",
                "causal-dag-identification",
                "causal-balance-diagnostics",
                "causal-positivity-diagnostics",
                "causal-sensitivity-unmeasured-confounding",
                "causal-estimand-definition",
                "sensitivity-analysis-high-missingness",
                "paper-section-content-prediction",
                "psychometrics-measurement-protocol",
                "hsls09-causal-conventions",
                "survey-weights-brr-replicate",
                "unverified-flag-and-appendix",
            }
        )
    elif role in ("critic", "critic_methodologist", "critic_substantive"):
        if is_journal:
            drop_names.add("acm-acmart-sigconf-template")
        drop_names.update(
            {
                "r-bridge-execution",
                "latex-figure-discipline",
                "latex-table-discipline",
                "bibtex-from-literature-context",
                "unverified-flag-and-appendix",
            }
        )
        tt = str(task_type or "").strip().lower()
        if tt and tt != "prediction":
            drop_names.update(
                {
                    "shap-explainer-selection",
                    "subgroup-fairness-analysis",
                    "calibration-reporting",
                    "class-imbalance-parity",
                    "prediction-rigor-extensions",
                    "inner-cv-tuning-discipline",
                    "train-only-preprocessing",
                }
            )
    else:
        return skills

    kept = [s for s in skills if getattr(s, "name", None) not in drop_names]
    return kept if kept else skills


def run_stage1_red_team_hook(
    *,
    ctx: Any,
    config: Mapping[str, Any] | None,
    problem_formulator: Any,
    carry_locked_guidance: Callable[[Any], Any],
    user_prompt: str | None,
    findings_memory_summary: str,
    executor: Any,
    task_template: Any,
    dataset_adapter: Any,
    log_fn: Callable[[str], None],
) -> dict[str, Any] | None:
    """V7 M3.1 Stage 1 Methodological Red-Teamer hook (unlocked runs only)."""
    v7 = _v7_cfg(config)
    rt_cfg = v7.get("red_teamer") if isinstance(v7.get("red_teamer"), Mapping) else {}
    if not (
        v7.get("enabled", False)
        and rt_cfg.get("enabled", False)
        and getattr(ctx, "locked_research_spec", None) is None
        and isinstance(getattr(ctx, "research_spec", None), dict)
    ):
        return None
    try:
        from src.agents.red_teamer import run_stage1_red_team_cycle

        patched_spec, patched_lit, rt_report = run_stage1_red_team_cycle(
            ctx=ctx,
            config=dict(config or {}),
            problem_formulator=problem_formulator,
            research_spec=ctx.research_spec,
            literature_context=ctx.literature_context,
            retrieved_literature=ctx.retrieved_literature,
            user_prompt=user_prompt,
            findings_memory_summary=findings_memory_summary,
            executor=executor,
            task_template=task_template,
            dataset_adapter=dataset_adapter,
            log_fn=log_fn,
        )
        ctx.research_spec = carry_locked_guidance(patched_spec)
        if patched_lit is not None:
            ctx.literature_context = patched_lit
        setattr(ctx, "red_team_report", rt_report)
        return rt_report
    except Exception as rt_exc:  # noqa: BLE001 - non-fatal Stage 1 guard
        ctx.errors.append(
            f"V7 Red-Teamer failed (non-fatal): {type(rt_exc).__name__}: {rt_exc}"
        )
        log_fn(f"WARNING: V7 Red-Teamer failed: {rt_exc}")
        return None


def run_stage3_self_heal_hook(
    *,
    ctx: Any,
    config: Mapping[str, Any] | None,
    results_object: Any,
    re_adopt_fn: Callable[..., Any],
    persist_fn: Callable[[], None],
    executor: Any,
    task_template: Any,
    dataset_adapter: Any,
    log_fn: Callable[[str], None],
) -> Any:
    """V7 M3.2 Diagnostics Self-Heal hook (bounded certified host recovery actions)."""
    v7 = _v7_cfg(config)
    if not v7.get("enabled", False):
        return results_object
    try:
        from src.agents.investigator import run_diagnostics_self_heal

        result, heal_rec = run_diagnostics_self_heal(
            ctx=ctx,
            config=dict(config or {}),
            results_object=results_object if isinstance(results_object, dict) else {},
            re_adopt_fn=re_adopt_fn,
            executor=executor,
            task_template=task_template,
            dataset_adapter=dataset_adapter,
            log_fn=log_fn,
        )
        if isinstance(result, dict) and heal_rec.get("triggered"):
            if isinstance(ctx.results_object, dict) and ctx.results_object is not result:
                ctx.results_object.update(result)
            persist_fn()
        return result
    except Exception as heal_exc:  # noqa: BLE001 - non-fatal guard
        ctx.errors.append(
            f"V7 Diagnostics Self-Heal failed (non-fatal): {type(heal_exc).__name__}: {heal_exc}"
        )
        log_fn(f"WARNING: V7 Diagnostics Self-Heal failed: {heal_exc}")
        return results_object


def run_stage3_adaptive_investigator_hook(
    *,
    ctx: Any,
    config: Mapping[str, Any] | None,
    results_object: Any,
    persist_fn: Callable[[], None],
    executor: Any,
    task_template: Any,
    dataset_adapter: Any,
    log_fn: Callable[[str], None],
) -> Any:
    """V7 M3.2 1-Step Adaptive Investigator hook (max 2 pre-certified host probes)."""
    v7 = _v7_cfg(config)
    if not v7.get("enabled", False):
        return results_object
    try:
        from src.agents.investigator import run_adaptive_investigator

        result, ap_rec = run_adaptive_investigator(
            ctx=ctx,
            config=dict(config or {}),
            results_object=results_object if isinstance(results_object, dict) else {},
            executor=executor,
            task_template=task_template,
            dataset_adapter=dataset_adapter,
            log_fn=log_fn,
        )
        if isinstance(result, dict) and not ap_rec.get("skipped"):
            if isinstance(ctx.results_object, dict) and ctx.results_object is not result:
                ctx.results_object.update(result)
            persist_fn()
        return result
    except Exception as ap_exc:  # noqa: BLE001 - non-fatal Stage 3 enrichment
        ctx.errors.append(
            f"V7 Adaptive Investigator failed (non-fatal): {type(ap_exc).__name__}: {ap_exc}"
        )
        log_fn(f"WARNING: V7 Adaptive Investigator failed: {ap_exc}")
        return results_object


def run_stage5_prewrite_compilers_hook(
    *,
    ctx: Any,
    config: Mapping[str, Any] | None,
    log_fn: Callable[[str], None],
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """V7 M2 Display-First Pre-Write Subgraph + Deterministic Epistemic Compiler hook."""
    v7 = _v7_cfg(config)
    if not v7.get("enabled", False):
        return None, None
    df_cfg = v7.get("display_first") if isinstance(v7.get("display_first"), Mapping) else {}
    cl_cfg = v7.get("claim_ledger") if isinstance(v7.get("claim_ledger"), Mapping) else {}
    spec = (
        getattr(ctx, "research_spec", None)
        or getattr(ctx, "locked_research_spec", None)
        or {}
    )
    results = getattr(ctx, "results_object", None) or {}
    data_report = getattr(ctx, "data_report", None) or {}

    display_schemas: dict[str, Any] | None = None
    if df_cfg.get("enabled", False):
        log_fn("Running V7 Display-First Pre-Write Subgraph")
        try:
            from src.display_subgraph import run_display_subgraph

            display_schemas = run_display_subgraph(
                output_dir=ctx.output_dir,
                research_spec=spec,
                results_object=results,
                data_report=data_report,
                config=dict(config or {}),
                ctx=ctx,
                compile_preview=bool(df_cfg.get("compile_preview", True)),
                max_repair_loops=int(df_cfg.get("max_repair_loops", 2)),
                vision_audit=bool(df_cfg.get("vision_audit", False)),
                log_fn=log_fn,
            )
            ctx.display_schemas = display_schemas
        except Exception as exc:  # noqa: BLE001 - non-fatal, recorded
            ctx.errors.append(
                f"V7 Display-First Subgraph failed (non-fatal): {type(exc).__name__}: {exc}"
            )
            log_fn(f"WARNING: Display-First Subgraph failed: {exc}")

    ledger: dict[str, Any] | None = None
    if cl_cfg.get("enabled", False):
        log_fn("Running V7 Deterministic Epistemic Compiler")
        try:
            from src.claim_ledger import compile_claim_ledger

            ledger = compile_claim_ledger(
                research_spec=spec,
                data_report=data_report,
                results_object=results,
                display_schemas=display_schemas,
                output_dir=ctx.output_dir,
            )
            ctx.claim_ledger = ledger
            log_fn(
                f"Epistemic Compiler complete ({ledger.get('study_family')}): "
                f"{ledger.get('n_claims', 0)} Claim Cards, "
                f"{ledger.get('n_prohibitions', 0)} explicit prohibitions -> claim_ledger.json"
            )
        except Exception as exc:  # noqa: BLE001 - non-fatal, recorded
            ctx.errors.append(
                f"V7 Epistemic Compiler failed (non-fatal): {type(exc).__name__}: {exc}"
            )
            log_fn(f"WARNING: Epistemic Compiler failed: {exc}")
    return display_schemas, ledger


def run_stage7_scientific_kg_admission_hook(
    *,
    ctx: Any,
    config: Mapping[str, Any] | None,
    findings_memory: Any,
    log_fn: Callable[[str], None],
    phase2_gap_links: Sequence[str] | None = None,
) -> tuple[bool, list[str], Any]:
    """V7 M4.2 post-VERIFYING fail-closed Scientific KG admission hook.

    Admits the run into ``FindingsMemory.verified_studies`` ONLY when
    ``v7.enabled`` and ``v7.scientific_kg.enabled`` are True AND the run passes
    fail-closed release AND Stage 6 Micro-Falsifier (``falsifier_clean == True``).
    """
    v7 = _v7_cfg(config)
    kg_cfg = v7.get("scientific_kg") if isinstance(v7.get("scientific_kg"), Mapping) else {}
    if not (v7.get("enabled", False) and kg_cfg.get("enabled", False)):
        return False, ["v7.scientific_kg disabled"], findings_memory
    if findings_memory is None:
        return False, ["findings_memory disabled"], findings_memory
    try:
        from src.findings_memory import FindingsMemory

        admitted, reasons, updated_mem = FindingsMemory.admit_from_run_dir_atomic(
            findings_memory.path,
            ctx.output_dir,
            phase2_gap_links=phase2_gap_links,
            require_posthoc_clean=bool(kg_cfg.get("require_posthoc_clean", False)),
        )
        if admitted:
            log_fn(f"Scientific KG v2 admitted verified study: {ctx.output_dir}")
        else:
            log_fn(
                f"Scientific KG v2 admission withheld ({'; '.join(reasons)})"
            )
        return admitted, reasons, updated_mem
    except Exception as exc:  # noqa: BLE001 - non-fatal
        log_fn(f"WARNING: Scientific KG v2 admission failed (non-fatal): {exc}")
        return False, [str(exc)], findings_memory
