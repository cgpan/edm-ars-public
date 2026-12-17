"""Empirical Gap Discovery, Human Confirmation, Cryptographic Design Lock & Domain Framing
(`qmars/empirical_design.py` — V9 M3).

Brings the `discover -> confirm -> freeze-gap -> run` human-gated workflow and background
cryptographic design lineage (`frozen_empirical_design.json` + locked `research_spec.json`)
to empirical studies while keeping standard social-science framing (`preregister=False`) as
the default and formal preregistration (`--preregister`) as an opt-in option.
"""
from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from qmars.kernel.contracts import sha256_json, utc_now_iso
from src.findings_memory import FindingsMemory
from src.research.llm_router import Phase2LLMRouter
from src.research.scan import Transport
from src.research.v7_bridge import HumanSignOffRequiredError
from src.venues import VenueProfile, load_venue

REPO_ROOT = Path(__file__).resolve().parents[1]

SUPPORTED_EMPIRICAL_TASKS: frozenset[str] = frozenset(
    {
        "causal_soo",
        "causal_did",
        "causal_staggered_did",
        "causal_rd",
        "causal_iv",
        "causal_itr",
        "prediction",
        "psychometrics",
    }
)

DOMAIN_PERSONAS: dict[str, str] = {
    "education": (
        "quantitative education and learning-sciences researcher grounding analyses in institutional, "
        "classroom/school clustering, longitudinal cohort, and equity/measurement context"
    ),
    "psychology": (
        "quantitative and empirical psychologist emphasizing construct validity, reliability/invariance, "
        "exact effect sizes with 95% confidence intervals, and clear separation of primary vs exploratory analyses"
    ),
    "epidemiology": (
        "observational epidemiologist and biostatistician framing analyses around explicit target estimands, "
        "confounding DAG justification, positivity/overlap diagnostics, and quantitative bias/sensitivity bounds"
    ),
    "sociology": (
        "quantitative sociologist examining stratification, institutional context, panel/cohort dynamics, "
        "complex survey design weights, and compositional versus structural explanations"
    ),
    "economics": (
        "applied microeconomist prioritizing credible quasi-experimental identification (SOO, DiD/event-study, "
        "RD, IV/2SLS), cluster-robust inference, falsification placebos, and economic magnitude interpretation"
    ),
    "public_policy": (
        "empirical public-policy researcher evaluating program/policy effects, subgroup heterogeneity, "
        "external validity caveats, and actionable decision thresholds"
    ),
    "general": (
        "quantitative social-science researcher combining transparent identification assumptions, "
        "design-appropriate uncertainty quantification, diagnostic honesty, and reproducible reporting"
    ),
}


def build_domain_empirical_framing_block(
    *,
    domain: str = "general",
    venue_profile: VenueProfile | None = None,
    preregister: bool = False,
) -> str:
    """Build domain-general and venue-aware framing guidance for empirical stages."""
    dom_key = (domain or "general").strip().lower()
    persona = DOMAIN_PERSONAS.get(dom_key, DOMAIN_PERSONAS["general"])
    venue_str = (
        f"{venue_profile.full_name} ({venue_profile.name}, reporting standard: "
        f"{venue_profile.reporting_standard.get('name', 'APA_JARS_Quant')})"
        if venue_profile is not None
        else "peer-reviewed quantitative social-science journal (APA 7 / JARS-Quant)"
    )
    prereg_rule = (
        "- **Opt-In Preregistration Mode (`--preregister` ON):** Explicitly disclose the frozen design SHA-256 "
        "digest and report any post-diagnostic adaptations under a formal Pre-Analysis Plan Deviations subsection."
        if preregister
        else (
            "- **Standard Social-Science Framing (`--preregister` OFF, Default):** Use natural domain headings "
            "(e.g., 'Data and Research Design', 'Identification Strategy', 'Empirical Results', 'Robustness and "
            "Sensitivity Analyses'). Do NOT use 'Preregistered Pre-Analysis Plan' or 'ADEMP' jargon and do NOT "
            "print raw 64-character SHA-256 hex digests in reader-facing prose; distinguish primary design "
            "specifications from post-diagnostic exploratory/sensitivity probes in clear academic prose."
        )
    )
    return "\n".join(
        [
            "## DOMAIN & VENUE EMPIRICAL FRAMING CONTRACT",
            f"- **Domain Persona (`{dom_key}`):** Write and reason as a {persona}.",
            f"- **Target Venue:** {venue_str}.",
            prereg_rule,
        ]
    )


def load_dataset_schema_without_peeking(
    dataset_name: str,
    *,
    repo_root: str | Path | None = None,
) -> dict[str, Any]:
    """Load ONLY schema metadata from `data_registry/datasets/<dataset_name>.yaml`.

    Strictly prohibits reading raw `.csv`, `.parquet`, `.sav`, or `.dta` respondent rows
    during gap discovery and design locking (zero outcome-treatment correlation peeking).
    """
    root = Path(repo_root) if repo_root is not None else REPO_ROOT
    clean_id = re.sub(r"[^A-Za-z0-9_.-]+", "", dataset_name.strip())
    yaml_path = root / "data_registry" / "datasets" / f"{clean_id}.yaml"
    if not yaml_path.is_file():
        raise FileNotFoundError(
            f"Dataset schema card not found at {yaml_path}. Onboard the dataset first via `qmars onboard`."
        )
    raw = yaml.safe_load(yaml_path.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise TypeError(f"Malformed dataset YAML at {yaml_path}")

    # Extract strictly schema-level fields (variable names, waves, design feasibility, pitfalls)
    vars_block = raw.get("variables") or {}
    outcomes = [
        {
            "name": v.get("name"),
            "label": v.get("label"),
            "type": v.get("type"),
            "wave": v.get("wave"),
            "pct_missing": v.get("pct_missing"),
        }
        for v in (vars_block.get("outcomes") or [])
        if isinstance(v, Mapping) and v.get("name")
    ]
    predictors: list[dict[str, Any]] = []
    preds_raw = vars_block.get("predictors") or {}
    if isinstance(preds_raw, Mapping):
        for group_name, items in preds_raw.items():
            if isinstance(items, list):
                for v in items:
                    if isinstance(v, Mapping) and v.get("name"):
                        predictors.append(
                            {
                                "group": str(group_name),
                                "name": v.get("name"),
                                "label": v.get("label"),
                                "type": v.get("type"),
                                "wave": v.get("wave"),
                                "pct_missing": v.get("pct_missing"),
                            }
                        )
    elif isinstance(preds_raw, list):
        for v in preds_raw:
            if isinstance(v, Mapping) and v.get("name"):
                predictors.append(
                    {
                        "group": "general",
                        "name": v.get("name"),
                        "label": v.get("label"),
                        "type": v.get("type"),
                        "wave": v.get("wave"),
                    }
                )

    return {
        "dataset_name": str(raw.get("name") or clean_id),
        "full_name": str(raw.get("full_name") or clean_id),
        "data_structure": str(raw.get("data_structure") or ""),
        "levels": dict(raw.get("levels") or {}),
        "temporal_order": list(raw.get("temporal_order") or []),
        "missingness": dict(raw.get("missingness") or {}),
        "outcomes": outcomes,
        "predictors": predictors,
        "design_feasibility": dict(raw.get("design_feasibility") or {}),
        "canonical_research_questions": dict(raw.get("canonical_research_questions") or {}),
        "common_pitfalls": list(raw.get("common_pitfalls") or []),
        "raw_data_peeked": False,
    }


@dataclass(frozen=True)
class EmpiricalGapCandidate:
    """Structured empirical research candidate awaiting human sign-off."""

    candidate_id: int
    title: str
    research_question: str
    task_type: str
    dataset_name: str
    domain: str
    estimand: str
    outcome_variable: str
    treatment_or_focal_variable: str
    adjustment_set: tuple[str, ...] = ()
    cluster_or_weight_variable: str = ""
    running_or_instrument_variable: str = ""
    identification_assumptions: tuple[str, ...] = ()
    primary_estimator: str = ""
    falsification_and_sensitivity_plan: tuple[str, ...] = ()
    subgroup_and_multiplicity_plan: str = ""
    nearest_neighbours: tuple[dict[str, str], ...] = ()
    novelty_over_kg: str = ""
    sign_off: str = "pending"
    sign_off_note: str = ""

    def canonical_payload(self) -> dict[str, Any]:
        return {
            "title": self.title,
            "research_question": self.research_question,
            "task_type": self.task_type,
            "dataset_name": self.dataset_name,
            "domain": self.domain,
            "estimand": self.estimand,
            "outcome_variable": self.outcome_variable,
            "treatment_or_focal_variable": self.treatment_or_focal_variable,
            "adjustment_set": list(self.adjustment_set),
            "cluster_or_weight_variable": self.cluster_or_weight_variable,
            "running_or_instrument_variable": self.running_or_instrument_variable,
            "identification_assumptions": list(self.identification_assumptions),
            "primary_estimator": self.primary_estimator,
            "falsification_and_sensitivity_plan": list(self.falsification_and_sensitivity_plan),
            "subgroup_and_multiplicity_plan": self.subgroup_and_multiplicity_plan,
            "nearest_neighbours": [dict(n) for n in self.nearest_neighbours],
            "novelty_over_kg": self.novelty_over_kg,
        }

    def digest(self) -> str:
        return sha256_json(self.canonical_payload())

    def to_dict(self) -> dict[str, Any]:
        out = {"candidate_id": self.candidate_id, **self.canonical_payload()}
        out["sign_off"] = self.sign_off
        out["sign_off_note"] = self.sign_off_note
        out["gap_sha256"] = self.digest()
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> EmpiricalGapCandidate:
        t_type = str(data.get("task_type") or "causal_soo").strip().lower()
        if t_type not in SUPPORTED_EMPIRICAL_TASKS:
            t_type = "causal_soo"
        return cls(
            candidate_id=int(data.get("candidate_id") or 1),
            title=str(data.get("title") or "Untitled Empirical Study").strip(),
            research_question=str(data.get("research_question") or "").strip(),
            task_type=t_type,
            dataset_name=str(data.get("dataset_name") or "").strip(),
            domain=str(data.get("domain") or "general").strip(),
            estimand=str(data.get("estimand") or "").strip(),
            outcome_variable=str(data.get("outcome_variable") or "").strip(),
            treatment_or_focal_variable=str(data.get("treatment_or_focal_variable") or "").strip(),
            adjustment_set=tuple(str(x) for x in (data.get("adjustment_set") or ())),
            cluster_or_weight_variable=str(data.get("cluster_or_weight_variable") or "").strip(),
            running_or_instrument_variable=str(data.get("running_or_instrument_variable") or "").strip(),
            identification_assumptions=tuple(str(x) for x in (data.get("identification_assumptions") or ())),
            primary_estimator=str(data.get("primary_estimator") or "").strip(),
            falsification_and_sensitivity_plan=tuple(
                str(x) for x in (data.get("falsification_and_sensitivity_plan") or ())
            ),
            subgroup_and_multiplicity_plan=str(data.get("subgroup_and_multiplicity_plan") or "").strip(),
            nearest_neighbours=tuple(
                {str(k): str(v) for k, v in n.items()}
                for n in (data.get("nearest_neighbours") or ())
                if isinstance(n, Mapping)
            ),
            novelty_over_kg=str(data.get("novelty_over_kg") or "").strip(),
            sign_off=str(data.get("sign_off") or "pending").strip(),
            sign_off_note=str(data.get("sign_off_note") or "").strip(),
        )


def require_empirical_signoff(cand: EmpiricalGapCandidate) -> None:
    if cand.sign_off != "approved":
        raise HumanSignOffRequiredError(
            f"Empirical candidate #{cand.candidate_id} ({cand.title!r}) has sign_off={cand.sign_off!r}. "
            "Run `qmars confirm` (or pass `--hands-off`) before freezing and executing."
        )


@dataclass(frozen=True)
class FrozenEmpiricalDesign:
    """Cryptographically locked empirical research design specification."""

    title: str
    research_question: str
    task_type: str
    dataset_name: str
    domain: str
    target_venue: str
    estimand: str
    outcome_variable: str
    treatment_or_focal_variable: str
    adjustment_set: tuple[str, ...]
    cluster_or_weight_variable: str
    running_or_instrument_variable: str
    identification_assumptions: tuple[str, ...]
    primary_estimator: str
    falsification_and_sensitivity_plan: tuple[str, ...]
    subgroup_and_multiplicity_plan: str
    gap_candidate_sha256: str
    preregister: bool = False
    pitfall_guards: tuple[str, ...] = field(default_factory=tuple)

    def to_canonical_dict(self) -> dict[str, Any]:
        return {
            "title": self.title,
            "research_question": self.research_question,
            "task_type": self.task_type,
            "dataset_name": self.dataset_name,
            "domain": self.domain,
            "target_venue": self.target_venue,
            "estimand": self.estimand,
            "outcome_variable": self.outcome_variable,
            "treatment_or_focal_variable": self.treatment_or_focal_variable,
            "adjustment_set": list(self.adjustment_set),
            "cluster_or_weight_variable": self.cluster_or_weight_variable,
            "running_or_instrument_variable": self.running_or_instrument_variable,
            "identification_assumptions": list(self.identification_assumptions),
            "primary_estimator": self.primary_estimator,
            "falsification_and_sensitivity_plan": list(self.falsification_and_sensitivity_plan),
            "subgroup_and_multiplicity_plan": self.subgroup_and_multiplicity_plan,
            "gap_candidate_sha256": self.gap_candidate_sha256,
            "preregister": self.preregister,
            "pitfall_guards": list(self.pitfall_guards),
        }

    def digest(self) -> str:
        return sha256_json(self.to_canonical_dict())

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> FrozenEmpiricalDesign:
        inner = data["design"] if isinstance(data.get("design"), Mapping) else data
        return cls(
            title=str(inner.get("title") or ""),
            research_question=str(inner.get("research_question") or ""),
            task_type=str(inner.get("task_type") or "causal_soo"),
            dataset_name=str(inner.get("dataset_name") or ""),
            domain=str(inner.get("domain") or "general"),
            target_venue=str(inner.get("target_venue") or "AERA_OPEN"),
            estimand=str(inner.get("estimand") or ""),
            outcome_variable=str(inner.get("outcome_variable") or ""),
            treatment_or_focal_variable=str(inner.get("treatment_or_focal_variable") or ""),
            adjustment_set=tuple(str(x) for x in (inner.get("adjustment_set") or ())),
            cluster_or_weight_variable=str(inner.get("cluster_or_weight_variable") or ""),
            running_or_instrument_variable=str(inner.get("running_or_instrument_variable") or ""),
            identification_assumptions=tuple(str(x) for x in (inner.get("identification_assumptions") or ())),
            primary_estimator=str(inner.get("primary_estimator") or ""),
            falsification_and_sensitivity_plan=tuple(
                str(x) for x in (inner.get("falsification_and_sensitivity_plan") or ())
            ),
            subgroup_and_multiplicity_plan=str(inner.get("subgroup_and_multiplicity_plan") or ""),
            gap_candidate_sha256=str(inner.get("gap_candidate_sha256") or ""),
            preregister=bool(inner.get("preregister", False)),
            pitfall_guards=tuple(str(x) for x in (inner.get("pitfall_guards") or ())),
        )

    def to_v7_research_spec(self, design_sha256: str) -> dict[str, Any]:
        """Project locked design into a V7-compatible `research_spec.json`."""
        spec: dict[str, Any] = {
            "title": self.title,
            "research_question": self.research_question,
            "task_type": "causal_did" if self.task_type == "causal_staggered_did" else self.task_type,
            "causal_subdesign": self.task_type,
            "dataset": self.dataset_name,
            "dataset_name": self.dataset_name,
            "domain": self.domain,
            "target_venue": self.target_venue,
            "estimand": self.estimand,
            "outcome_variable": self.outcome_variable,
            "treatment_variable": self.treatment_or_focal_variable,
            "adjustment_set": list(self.adjustment_set),
            "predictor_set": [
                {"variable": v, "role": "confounder_or_covariate"} for v in self.adjustment_set
            ],
            "cluster_variable": self.cluster_or_weight_variable or None,
            "identification_assumptions": list(self.identification_assumptions),
            "primary_estimator": self.primary_estimator,
            "sensitivity_analyses": list(self.falsification_and_sensitivity_plan),
            "subgroup_and_multiplicity_plan": self.subgroup_and_multiplicity_plan,
            "pitfall_guards": list(self.pitfall_guards),
            "design_lock_sha256": design_sha256,
            "gap_candidate_sha256": self.gap_candidate_sha256,
            "preregister": self.preregister,
        }
        if self.task_type == "causal_rd" and self.running_or_instrument_variable:
            spec["running_variable"] = self.running_or_instrument_variable
        elif self.task_type == "causal_iv" and self.running_or_instrument_variable:
            spec["instrument_variable"] = self.running_or_instrument_variable
        elif self.task_type == "causal_staggered_did" and self.running_or_instrument_variable:
            spec["cohort_timing_variable"] = self.running_or_instrument_variable
        return spec


def verify_frozen_empirical_design(
    path_or_payload: str | Path | Mapping[str, Any],
) -> tuple[FrozenEmpiricalDesign, str, bool]:
    """Verify SHA-256 integrity of `frozen_empirical_design.json`."""
    raw = (
        json.loads(Path(path_or_payload).read_text(encoding="utf-8"))
        if isinstance(path_or_payload, (str, Path))
        else dict(path_or_payload)
    )
    design = FrozenEmpiricalDesign.from_dict(raw)
    recorded_sha = str(raw.get("design_sha256") or "")
    recomputed_sha = design.digest()
    return design, recomputed_sha, (bool(recorded_sha) and recorded_sha == recomputed_sha)


def _extract_json_block(text: str) -> Any:
    cleaned = text.strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", cleaned, re.DOTALL)
    if fence:
        cleaned = fence.group(1).strip()
    return json.loads(cleaned)


def discover_empirical_gaps(
    *,
    researcher_prompt: str,
    dataset_name: str,
    work_dir: str | Path,
    router: Phase2LLMRouter,
    transport: Transport | None = None,
    max_candidates: int = 3,
    domain: str = "general",
    target_venue: str | None = None,
    preregister: bool = False,
    findings_memory_path: str | Path | None = None,
    repo_root: str | Path | None = None,
) -> dict[str, Any]:
    """Phase A (Empirical): schema-only dataset inspection + KG check + ranked pending candidates -> STOP."""
    root = Path(repo_root) if repo_root is not None else REPO_ROOT
    out = Path(work_dir)
    out.mkdir(parents=True, exist_ok=True)

    schema_card = load_dataset_schema_without_peeking(dataset_name, repo_root=root)
    (out / "dataset_schema_lock.json").write_text(json.dumps(schema_card, indent=2) + "\n", encoding="utf-8")

    venue_prof: VenueProfile | None = None
    if target_venue:
        venue_prof = load_venue(target_venue, root / "data_registry" / "venues")
        from src.research.live_scan import validate_venue_dataset_compatibility

        ds_ok, ds_reason = validate_venue_dataset_compatibility(
            venue_prof.name,
            schema_card["dataset_name"],
            root,
        )
        if not ds_ok:
            raise ValueError(
                f"Incompatible venue-dataset pairing for `{venue_prof.name}` and `{schema_card['dataset_name']}`: {ds_reason}"
            )

    kg_summary = ""
    kg_p = Path(findings_memory_path) if findings_memory_path else (root / "findings_memory" / "memory.yaml")
    if kg_p.is_file():
        mem = FindingsMemory.load(str(kg_p))
        kg_summary = mem.to_summary_str(dataset_name=schema_card["dataset_name"])

    lit_records: list[dict[str, Any]] = []
    if transport is not None:
        from src.research.live_scan import run_live_literature_scan

        scan_res = run_live_literature_scan(
            researcher_prompt,
            domain=domain,
            transport=transport,
            max_per_source=10,
        )
        lit_records = [dict(r) for r in (scan_res.get("records") or [])[:15]]
    (out / "literature_scan.json").write_text(json.dumps({"records": lit_records}, indent=2) + "\n", encoding="utf-8")

    framing_blk = build_domain_empirical_framing_block(
        domain=domain,
        venue_profile=venue_prof,
        preregister=preregister,
    )
    sys_prompt = (
        "You are a senior quantitative researcher proposing rigorous empirical research designs from "
        "dataset schema metadata (WITHOUT peeking at raw data rows) and prior Scientific KG history.\n"
        f"{framing_blk}\n"
        "Return ONLY valid JSON: {\"candidates\": [ ... ]} with 1 to "
        f"{max_candidates} ranked empirical study candidates."
    )
    usr_prompt = (
        f"RESEARCHER PROMPT: {researcher_prompt}\n\n"
        f"DATASET SCHEMA METADATA (ZERO RAW ROW PEEKING):\n{json.dumps(schema_card, indent=2)}\n\n"
        f"PRIOR SCIENTIFIC KNOWLEDGE GRAPH SUMMARY:\n{kg_summary[:4000] or '(none)'}\n\n"
        f"VERIFIED LITERATURE RECORDS:\n{json.dumps(lit_records[:10], indent=2)}\n"
    )
    res = router.call("gap_synthesis", sys_prompt, usr_prompt)
    parsed = _extract_json_block(res.text)
    raw_list = parsed.get("candidates") if isinstance(parsed, Mapping) else parsed
    if not isinstance(raw_list, list) or not raw_list:
        raise ValueError("Empirical gap synthesis returned zero candidates.")

    candidates: list[EmpiricalGapCandidate] = []
    for idx, item in enumerate(raw_list[:max_candidates], start=1):
        if not isinstance(item, Mapping):
            continue
        merged = dict(item)
        merged["candidate_id"] = idx
        merged.setdefault("dataset_name", schema_card["dataset_name"])
        merged.setdefault("domain", domain)
        merged["sign_off"] = "pending"
        candidates.append(EmpiricalGapCandidate.from_dict(merged))

    cands_dir = out / "candidates"
    cands_dir.mkdir(parents=True, exist_ok=True)
    cand_dirs: dict[str, str] = {}
    for c in candidates:
        cdir = cands_dir / f"candidate_{c.candidate_id:02d}"
        cdir.mkdir(parents=True, exist_ok=True)
        (cdir / "empirical_gap_pending.json").write_text(json.dumps(c.to_dict(), indent=2) + "\n", encoding="utf-8")
        (cdir / "verified_neighbours_metadata.json").write_text(
            json.dumps(lit_records, indent=2) + "\n",
            encoding="utf-8",
        )
        cand_dirs[str(c.candidate_id)] = str(cdir)

    (out / "empirical_gap_candidates.json").write_text(
        json.dumps({"candidates": [c.to_dict() for c in candidates]}, indent=2) + "\n",
        encoding="utf-8",
    )

    md_lines = [
        f"# Empirical Study Candidates (`{schema_card['dataset_name']}`)",
        "",
        f"- **Prompt**: {researcher_prompt}",
        f"- **Domain**: `{domain}` | **Venue**: `{venue_prof.name if venue_prof else 'auto'}`",
        "- **Raw Data Row Peeking**: `False` (schema-only discovery)",
        "",
    ]
    for c in candidates:
        md_lines.extend(
            [
                f"## Candidate #{c.candidate_id}: {c.title}",
                f"- **Research Question**: {c.research_question}",
                f"- **Design / Task Type**: `{c.task_type}` (`{c.primary_estimator}`)",
                f"- **Estimand**: {c.estimand}",
                f"- **Outcome / Focal**: `{c.outcome_variable}` / `{c.treatment_or_focal_variable}`",
                f"- **Adjustment Set**: `{', '.join(c.adjustment_set) or '(none)'}`",
                f"- **Falsification & Sensitivity Plan**: {'; '.join(c.falsification_and_sensitivity_plan)}",
                "",
            ]
        )
    (out / "gap_candidates.md").write_text("\n".join(md_lines), encoding="utf-8")

    session_state = {
        "schema_version": "v9-empirical-session/1",
        "track": "empirical",
        "status": "awaiting_human_confirmation",
        "updated_at": utc_now_iso(),
        "researcher_prompt": researcher_prompt,
        "dataset_name": schema_card["dataset_name"],
        "domain": domain,
        "target_venue": venue_prof.name if venue_prof else target_venue,
        "preregister": bool(preregister),
        "n_candidates": len(candidates),
        "confirmed_candidate_ids": [],
        "candidate_dirs": cand_dirs,
        "candidate_stages": {},
    }
    (out / "session_state.json").write_text(json.dumps(session_state, indent=2) + "\n", encoding="utf-8")
    router.budget.save(out / "budget_ledger.json")
    return {
        "track": "empirical",
        "work_dir": str(out),
        "dataset_name": schema_card["dataset_name"],
        "n_candidates": len(candidates),
        "candidates_markdown": str(out / "gap_candidates.md"),
        "status": "awaiting_human_confirmation",
    }


def confirm_empirical_candidates(
    *,
    work_dir: str | Path,
    selected_ids: Sequence[int],
    note: str = "Confirmed by human researcher",
) -> dict[str, Any]:
    """Approve selected empirical candidates and unlock downstream design freezing."""
    out = Path(work_dir)
    state_p = out / "session_state.json"
    state = json.loads(state_p.read_text(encoding="utf-8"))
    cands_raw = json.loads((out / "empirical_gap_candidates.json").read_text(encoding="utf-8"))["candidates"]
    by_id = {int(c["candidate_id"]): EmpiricalGapCandidate.from_dict(c) for c in cands_raw}

    chosen = sorted({int(i) for i in selected_ids})
    missing = [i for i in chosen if i not in by_id]
    if missing:
        raise ValueError(f"Unknown empirical candidate ID(s): {missing}. Available: {sorted(by_id)}")

    updated_list: list[dict[str, Any]] = []
    for cid, cand in sorted(by_id.items()):
        cdir = Path(state["candidate_dirs"][str(cid)])
        if cid in chosen:
            approved = EmpiricalGapCandidate.from_dict(
                {**cand.to_dict(), "sign_off": "approved", "sign_off_note": note}
            )
            (cdir / "empirical_gap_memo.json").write_text(
                json.dumps(approved.to_dict(), indent=2) + "\n",
                encoding="utf-8",
            )
            updated_list.append(approved.to_dict())
        else:
            updated_list.append(cand.to_dict())

    (out / "empirical_gap_candidates.json").write_text(
        json.dumps({"candidates": updated_list}, indent=2) + "\n",
        encoding="utf-8",
    )
    state["status"] = "confirmed"
    state["confirmed_candidate_ids"] = chosen
    state["confirmation_note"] = note
    state["updated_at"] = utc_now_iso()
    state_p.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
    return {
        "track": "empirical",
        "work_dir": str(out),
        "status": "confirmed",
        "confirmed_candidate_ids": chosen,
    }


def _validate_schema_feasibility(cand: EmpiricalGapCandidate, schema_card: Mapping[str, Any]) -> list[str]:
    """Deterministic pre-freeze feasibility & pitfall checks on an empirical design."""
    feas = schema_card.get("design_feasibility") or {}
    issues: list[str] = []
    known_outcomes = {str(o.get("name")) for o in (schema_card.get("outcomes") or []) if isinstance(o, Mapping)}
    known_preds = {str(p.get("name")) for p in (schema_card.get("predictors") or []) if isinstance(p, Mapping)}
    all_known = known_outcomes | known_preds

    if all_known and cand.outcome_variable and cand.outcome_variable not in all_known:
        issues.append(f"Outcome variable {cand.outcome_variable!r} is not in dataset schema {sorted(all_known)}.")
    if cand.task_type == "causal_rd":
        rvs = list(feas.get("running_variables") or [])
        if not rvs and not cand.running_or_instrument_variable:
            issues.append("causal_rd requires a continuous running variable in design_feasibility.running_variables.")
    if cand.task_type == "causal_iv":
        ivs = list(feas.get("candidate_instruments") or [])
        if not ivs and not cand.running_or_instrument_variable:
            issues.append("causal_iv requires a valid instrument in design_feasibility.candidate_instruments.")
    if cand.task_type in ("causal_did", "causal_staggered_did"):
        tvs = list(feas.get("policy_timing_variables") or [])
        if not tvs and not cand.running_or_instrument_variable:
            issues.append(f"{cand.task_type} requires policy/cohort timing variable(s).")
    return issues


def freeze_empirical_design(
    *,
    candidate_dir: str | Path,
    router: Phase2LLMRouter,
    dataset_schema: Mapping[str, Any] | None = None,
    target_venue: str | None = None,
    preregister: bool = False,
    repo_root: str | Path | None = None,
) -> dict[str, Any]:
    """Fail-closed human sign-off check -> Stage 1 Red-Team -> SHA-256 `frozen_empirical_design.json` + `research_spec.json`."""
    root = Path(repo_root) if repo_root is not None else REPO_ROOT
    cdir = Path(candidate_dir)
    approved_p = cdir / "empirical_gap_memo.json"
    pending_p = cdir / "empirical_gap_pending.json"
    if approved_p.is_file():
        cand = EmpiricalGapCandidate.from_dict(json.loads(approved_p.read_text(encoding="utf-8")))
        require_empirical_signoff(cand)
    elif pending_p.is_file():
        cand = EmpiricalGapCandidate.from_dict(json.loads(pending_p.read_text(encoding="utf-8")))
        require_empirical_signoff(cand)
    else:
        raise HumanSignOffRequiredError(f"No approved empirical_gap_memo.json found in {cdir}. Run `confirm` first.")

    schema_card = (
        dict(dataset_schema)
        if dataset_schema is not None
        else load_dataset_schema_without_peeking(cand.dataset_name, repo_root=root)
    )
    det_issues = _validate_schema_feasibility(cand, schema_card)
    if det_issues:
        raise ValueError(f"Empirical design failed deterministic feasibility check: {'; '.join(det_issues)}")

    pitfall_guards = tuple(
        f"{p.get('id')}: {p.get('check')}"
        for p in (schema_card.get("common_pitfalls") or [])
        if isinstance(p, Mapping) and p.get("id") and p.get("check")
    )

    venue_name = target_venue or "AERA_OPEN"
    if venue_name:
        venue_name = load_venue(venue_name, root / "data_registry" / "venues").name

    rt_sys = (
        "You are a cross-family Identification & Methodology Red-Teamer auditing an empirical study design "
        "BEFORE any raw data analysis begins. Check for post-treatment collider conditioning, temporal ordering "
        "errors, infeasible instruments/cutoffs, or estimand-estimator mismatch. Return ONLY JSON: "
        "{\"verdict\": \"PASS\"|\"REVISE\", \"issues\": [...], \"patched_adjustment_set\": [...] (optional)}."
    )
    rt_usr = (
        f"CANDIDATE DESIGN:\n{json.dumps(cand.to_dict(), indent=2)}\n\n"
        f"DATASET SCHEMA & PITFALLS:\n{json.dumps(schema_card, indent=2)}\n"
    )
    rt_res = router.call("protocol_red_team", rt_sys, rt_usr)
    try:
        rt_obj = _extract_json_block(rt_res.text)
    except ValueError:
        rt_obj = {"verdict": "PASS", "issues": []}
    (cdir / "red_team_report.json").write_text(json.dumps(rt_obj, indent=2) + "\n", encoding="utf-8")

    adj_set = cand.adjustment_set
    patched = False
    if (
        isinstance(rt_obj, Mapping)
        and rt_obj.get("verdict") == "REVISE"
        and isinstance(rt_obj.get("patched_adjustment_set"), list)
    ):
        known_preds = {str(p.get("name")) for p in (schema_card.get("predictors") or []) if isinstance(p, Mapping)}
        cand_patched = tuple(str(v) for v in rt_obj["patched_adjustment_set"] if not known_preds or str(v) in known_preds)
        if cand_patched:
            adj_set = cand_patched
            patched = True

    design = FrozenEmpiricalDesign(
        title=cand.title,
        research_question=cand.research_question,
        task_type=cand.task_type,
        dataset_name=cand.dataset_name,
        domain=cand.domain,
        target_venue=venue_name,
        estimand=cand.estimand,
        outcome_variable=cand.outcome_variable,
        treatment_or_focal_variable=cand.treatment_or_focal_variable,
        adjustment_set=adj_set,
        cluster_or_weight_variable=cand.cluster_or_weight_variable,
        running_or_instrument_variable=cand.running_or_instrument_variable,
        identification_assumptions=cand.identification_assumptions,
        primary_estimator=cand.primary_estimator,
        falsification_and_sensitivity_plan=cand.falsification_and_sensitivity_plan,
        subgroup_and_multiplicity_plan=cand.subgroup_and_multiplicity_plan,
        gap_candidate_sha256=cand.digest(),
        preregister=bool(preregister),
        pitfall_guards=pitfall_guards,
    )
    d_sha = design.digest()
    frozen_payload = {
        "schema_version": "v9-frozen-empirical-design/1",
        "frozen_at": utc_now_iso(),
        "design_sha256": d_sha,
        "gap_candidate_sha256": cand.digest(),
        "red_team_verdict": rt_obj.get("verdict", "PASS") if isinstance(rt_obj, Mapping) else "PASS",
        "patched_pre_freeze": patched,
        "design": design.to_canonical_dict(),
    }
    (cdir / "frozen_empirical_design.json").write_text(
        json.dumps(frozen_payload, indent=2) + "\n",
        encoding="utf-8",
    )
    v7_spec = design.to_v7_research_spec(d_sha)
    (cdir / "research_spec.json").write_text(json.dumps(v7_spec, indent=2) + "\n", encoding="utf-8")

    # V10 (L1 fix): Build synchronized two-tier references.bib + literature_context.json for empirical study
    from src.research.canonical_bibliography import write_two_tier_bibliography_bundle

    emp_bib_keys, _ = write_two_tier_bibliography_bundle(cdir, repo_root=root)
    return {
        "candidate_dir": str(cdir),
        "design_sha256": d_sha,
        "gap_candidate_sha256": cand.digest(),
        "verdict": frozen_payload["red_team_verdict"],
        "patched_pre_freeze": patched,
        "n_verified_references": len(emp_bib_keys),
        "research_spec_path": str(cdir / "research_spec.json"),
        "frozen_design_path": str(cdir / "frozen_empirical_design.json"),
    }


def reconcile_empirical_deviations(run_dir: str | Path) -> dict[str, Any]:
    """Compare executed empirical artifacts against `frozen_empirical_design.json` and emit
    `design_deviations.json` + Claim Card `CLM_EMP_DESIGN_PROVENANCE`.
    """
    rdir = Path(run_dir)
    fp = rdir / "frozen_empirical_design.json"
    if not fp.is_file():
        return {"has_frozen_design": False, "deviations": [], "exploratory_probes": []}

    design, d_sha, valid_lock = verify_frozen_empirical_design(fp)
    if not valid_lock:
        raise RuntimeError(f"frozen_empirical_design.json failed SHA-256 verification in {rdir}")

    deviations: list[str] = []
    exploratory_probes: list[str] = []

    if (rdir / "adaptive_probes.json").is_file():
        probes_raw = json.loads((rdir / "adaptive_probes.json").read_text(encoding="utf-8"))
        items = probes_raw.get("probes") if isinstance(probes_raw, Mapping) else probes_raw
        if isinstance(items, list):
            for p in items:
                if isinstance(p, Mapping):
                    pname = str(p.get("probe_id") or p.get("name") or "post_diagnostic_probe")
                    why = str(p.get("trigger") or p.get("reason") or "triggered by sample diagnostics")
                    exploratory_probes.append(f"{pname} ({why})")

    if (rdir / "decision_overwrites.json").is_file():
        ov_raw = json.loads((rdir / "decision_overwrites.json").read_text(encoding="utf-8"))
        ov_items = ov_raw.get("overwrites") if isinstance(ov_raw, Mapping) else ov_raw
        if isinstance(ov_items, list):
            for ov in ov_items:
                if isinstance(ov, Mapping):
                    deviations.append(
                        f"{ov.get('field', 'parameter')}: {ov.get('from')} -> {ov.get('to')} ({ov.get('reason', 'host guard')})"
                    )

    prohibitions = [
        "NEVER present post-diagnostic adaptive probes or subgroup sensitivity checks as primary design hypotheses.",
    ]
    if not design.preregister:
        prohibitions.append(
            "STANDARD SOCIAL-SCIENCE FRAMING: Do NOT claim formal preregistration or print raw 64-character SHA-256 hex digests in reader-facing prose."
        )

    claim_card = {
        "claim_id": "CLM_EMP_DESIGN_PROVENANCE",
        "category": "design_provenance",
        "scope": "methods_and_results",
        "design_sha256": d_sha,
        "preregister": design.preregister,
        "primary_estimand": design.estimand,
        "primary_estimator": design.primary_estimator,
        "deviations": deviations,
        "post_diagnostic_exploratory_probes": exploratory_probes,
        "supported_claim": (
            f"Primary analyses estimate {design.estimand} via {design.primary_estimator}; "
            f"{len(exploratory_probes)} post-diagnostic sensitivity/exploratory probe(s) and "
            f"{len(deviations)} data-driven specification adjustment(s) are reported separately."
        ),
        "prohibitions": prohibitions,
    }

    report = {
        "schema_version": "v9-empirical-deviations/1",
        "design_sha256": d_sha,
        "design_lock_verified": True,
        "preregister": design.preregister,
        "deviations": deviations,
        "post_diagnostic_exploratory_probes": exploratory_probes,
        "claim_card": claim_card,
    }
    (rdir / "design_deviations.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    ledger_p = rdir / "claim_ledger.json"
    if ledger_p.is_file():
        ledger = json.loads(ledger_p.read_text(encoding="utf-8"))
        if isinstance(ledger, dict):
            cards_key = "cards" if "cards" in ledger else ("claims" if "claims" in ledger else "cards")
            existing = [
                c
                for c in (ledger.get(cards_key) or [])
                if isinstance(c, Mapping) and c.get("claim_id") != "CLM_EMP_DESIGN_PROVENANCE"
            ]
            existing.append(claim_card)
            ledger[cards_key] = existing
            ledger_p.write_text(json.dumps(ledger, indent=2) + "\n", encoding="utf-8")

    return report
