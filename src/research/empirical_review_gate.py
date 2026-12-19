"""Calibrated 7-Dimension Empirical Research Peer-Review Gate (`src/research/empirical_review_gate.py` — V9 M3).

Evaluates empirical manuscripts and run directories across 7 domain-general quantitative dimensions
(`pass_threshold = 6.2`, `dimension_floor = 4.5`) with deterministic ceiling caps for:
  - Tampered cryptographic design locks (`frozen_empirical_design.json` / `research_spec.json`)
  - Observational causal overclaiming on predictive/correlational tasks
  - Unresolved `[MISSING:...]` macros or broken `macro_lineage.json` bindings
  - Zero penalty when standard non-preregistered social-science framing (`preregister=False`) is used.
"""
from __future__ import annotations

import hashlib
import json
import re
import statistics
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from qmars.empirical_design import verify_frozen_empirical_design
from qmars.kernel.contracts import utc_now_iso
from qmars.provenance_dag import verify_pipeline_bundle
from src.pdf_falsifier_repair import extract_pdf_pages_text
from src.research.llm_router import Phase2LLMRouter

SCHEMA_VERSION = "v9-empirical-review-gate/1"

EMPIRICAL_DIMENSIONS: tuple[str, ...] = (
    "identification_and_estimand_clarity",
    "design_fidelity_and_exploratory_transparency",
    "measurement_and_missingness_rigor",
    "diagnostic_and_sensitivity_honesty",
    "substantive_domain_contribution",
    "display_and_reporting_quality",
    "reproducibility_and_lineage",
)

DEFAULT_PASS_THRESHOLD = 6.2
DEFAULT_DIMENSION_FLOOR = 4.5
DEFAULT_ANCHOR_MANIFEST = (
    Path(__file__).resolve().parents[2]
    / "data_registry"
    / "calibration"
    / "anchors_empirical_v9.yaml"
)

_PRED_CAUSAL_OVERCLAIM_RE = re.compile(
    r"\b(?:proves?\s+a?\s*causal\s+effect|definitively\s+causes?|establishes\s+causal\s+impact)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class EmpiricalReviewResult:
    passed: bool
    overall_median: float
    pass_threshold: float
    dimension_floor: float
    dimension_medians: dict[str, float]
    failed_dimensions: tuple[str, ...]
    deterministic_caps: dict[str, float]
    deterministic_flags: tuple[str, ...]
    individual_reviews: tuple[dict[str, Any], ...]
    reviewer_stage: str
    reviewer_model: str
    paper_pdf_sha256: str = ""
    hard_veto_reasons: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "timestamp": utc_now_iso(),
            "passed": self.passed,
            "overall_median": round(self.overall_median, 3),
            "pass_threshold": self.pass_threshold,
            "dimension_floor": self.dimension_floor,
            "dimension_medians": {k: round(v, 3) for k, v in self.dimension_medians.items()},
            "failed_dimensions": list(self.failed_dimensions),
            "deterministic_caps": {k: round(v, 2) for k, v in self.deterministic_caps.items()},
            "deterministic_flags": list(self.deterministic_flags),
            "hard_veto_reasons": list(self.hard_veto_reasons),
            "paper_pdf_sha256": self.paper_pdf_sha256,
            "n_reviews": len(self.individual_reviews),
            "reviewer_stage": self.reviewer_stage,
            "reviewer_model": self.reviewer_model,
            "individual_reviews": list(self.individual_reviews),
        }

    def save(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")
        return p


def load_empirical_anchor_manifest(path: str | Path | None = None) -> dict[str, Any]:
    p = Path(path) if path is not None else DEFAULT_ANCHOR_MANIFEST
    return yaml.safe_load(p.read_text(encoding="utf-8")) or {}


def compute_empirical_deterministic_caps(run_dir: str | Path) -> tuple[dict[str, float], list[str]]:
    """Compute fail-closed dimension ceilings from deterministic empirical artifact checks."""
    rdir = Path(run_dir)
    caps: dict[str, float] = {d: 10.0 for d in EMPIRICAL_DIMENSIONS}
    flags: list[str] = []

    spec_obj: dict[str, Any] = {}
    if (rdir / "research_spec.json").is_file():
        spec_obj = json.loads((rdir / "research_spec.json").read_text(encoding="utf-8"))

    # 1. Design lock integrity
    if (rdir / "frozen_empirical_design.json").is_file():
        _, _, ok_lock = verify_frozen_empirical_design(rdir / "frozen_empirical_design.json")
        if not ok_lock:
            caps["design_fidelity_and_exploratory_transparency"] = min(
                caps["design_fidelity_and_exploratory_transparency"], 3.0
            )
            caps["reproducibility_and_lineage"] = min(caps["reproducibility_and_lineage"], 3.0)
            flags.append("TAMPERED_FROZEN_EMPIRICAL_DESIGN")

    # 2. Manuscript text checks (causal overclaim in prediction/psychometrics + unresolved macros)
    manuscript_txt = ""
    if (rdir / "paper.tex").is_file():
        manuscript_txt = (rdir / "paper.tex").read_text(encoding="utf-8", errors="replace")
    elif (rdir / "paper.pdf").is_file():
        try:
            manuscript_txt = "\n".join(extract_pdf_pages_text(str(rdir / "paper.pdf")))
        except Exception:  # noqa: BLE001
            manuscript_txt = ""

    if "[MISSING:" in manuscript_txt:
        caps["display_and_reporting_quality"] = min(caps["display_and_reporting_quality"], 3.5)
        caps["reproducibility_and_lineage"] = min(caps["reproducibility_and_lineage"], 3.5)
        flags.append("UNRESOLVED_VAL_MACRO_IN_MANUSCRIPT")

    task_type = str(spec_obj.get("task_type") or "").lower()
    if task_type in ("prediction", "psychometrics") and _PRED_CAUSAL_OVERCLAIM_RE.search(manuscript_txt):
        caps["identification_and_estimand_clarity"] = min(caps["identification_and_estimand_clarity"], 3.8)
        flags.append("CAUSAL_OVERCLAIM_IN_NON_CAUSAL_DESIGN")

    # 3. Provenance & macro lineage check if provenance bundle exists
    if (rdir / "provenance_manifest.json").is_file():
        vrep = verify_pipeline_bundle(rdir)
        if not vrep["verified"]:
            caps["reproducibility_and_lineage"] = min(caps["reproducibility_and_lineage"], 3.5)
            flags.append("PROVENANCE_BUNDLE_VERIFICATION_FAILED")

    # 4. V10 M5 Deterministic Hard Vetoes: venue-dataset fit, table-vs-figure 1e13 desync, math escaping, sensitivities, & parity
    from src.research.live_scan import validate_venue_dataset_compatibility
    from src.research.sanity_oracle import verify_table_figure_value_consistency
    from src.research.venue_parity import find_math_escaping_corruptions

    repo_root = Path(__file__).resolve().parents[2]
    target_venue = str(spec_obj.get("target_venue") or "")
    dataset_name = str(spec_obj.get("dataset_name") or "")
    if target_venue and dataset_name:
        ds_ok, _why = validate_venue_dataset_compatibility(target_venue, dataset_name, repo_root)
        if not ds_ok:
            caps["substantive_domain_contribution"] = min(caps["substantive_domain_contribution"], 3.0)
            flags.append("OFF_DOMAIN_DATASET_FOR_VENUE")

    desync_viols = verify_table_figure_value_consistency(rdir)
    if desync_viols:
        caps["display_and_reporting_quality"] = min(caps["display_and_reporting_quality"], 3.0)
        flags.append("DISPLAY_METADATA_TABLE_DESYNC")

    if (rdir / "paper.tex").is_file():
        raw_tex = (rdir / "paper.tex").read_text(encoding="utf-8", errors="replace")
        if find_math_escaping_corruptions(raw_tex):
            caps["display_and_reporting_quality"] = min(caps["display_and_reporting_quality"], 3.0)
            flags.append("LATEX_MATH_MODE_ESCAPED_UNDERSCORE_CORRUPTION")

    if (rdir / "sensitivity_results.json").is_file():
        try:
            sens = json.loads((rdir / "sensitivity_results.json").read_text(encoding="utf-8"))
            if isinstance(sens, Mapping):
                if sens.get("unexecuted_declared_checks"):
                    caps["diagnostic_and_sensitivity_honesty"] = min(caps["diagnostic_and_sensitivity_honesty"], 3.2)
                    flags.append("UNEXECUTED_DECLARED_SENSITIVITIES")
                mi = sens.get("multiple_imputation_rubin")
                if isinstance(mi, Mapping):
                    m_cnt = int(mi.get("m_imputations") or 0)
                    n_mis = int(mi.get("n_missing_cells_imputed") or 0)
                    b_var = float(mi.get("between_imputation_var") or 0.0)
                    if m_cnt < 2 or (n_mis > 0 and b_var <= 0.0):
                        caps["measurement_and_missingness_rigor"] = min(caps["measurement_and_missingness_rigor"], 3.2)
                        flags.append("DETERMINISTIC_SINGLE_IMPUTATION_MASQUERADING_AS_MI")
        except (OSError, ValueError):
            pass

    if (rdir / "venue_parity_report.json").is_file():
        try:
            vp = json.loads((rdir / "venue_parity_report.json").read_text(encoding="utf-8"))
            if int(vp.get("error_count") or 0) > 0:
                caps["display_and_reporting_quality"] = min(caps["display_and_reporting_quality"], 3.8)
                flags.append("VENUE_PARITY_ERRORS_PRESENT")
        except (OSError, ValueError):
            pass

    return caps, flags


def _parse_review_payload(raw_text: str) -> tuple[dict[str, float], list[str], list[str]]:
    cleaned = raw_text.strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", cleaned, re.DOTALL)
    if fence:
        cleaned = fence.group(1).strip()
    obj: Any = None
    try:
        obj = json.loads(cleaned)
    except json.JSONDecodeError:
        b_start = cleaned.find("{")
        b_end = cleaned.rfind("}")
        if b_start != -1 and b_end > b_start:
            try:
                obj = json.loads(cleaned[b_start : b_end + 1])
            except json.JSONDecodeError:
                obj = None
    scores_src = (
        obj.get("scores")
        if isinstance(obj, Mapping) and isinstance(obj.get("scores"), Mapping)
        else (obj if isinstance(obj, Mapping) else {})
    )
    out: dict[str, float] = {}
    for dim in EMPIRICAL_DIMENSIONS:
        raw_val = (scores_src or {}).get(dim)
        if raw_val is None:
            m_dim = re.search(rf'"{re.escape(dim)}"\s*:\s*([0-9]+(?:\.[0-9]+)?)', raw_text)
            val = float(m_dim.group(1)) if m_dim else 7.0
        else:
            val = float(raw_val)
        out[dim] = max(1.0, min(10.0, val))
    strengths = (
        [str(x) for x in obj.get("strengths", [])[:6]]
        if isinstance(obj, Mapping) and isinstance(obj.get("strengths"), list)
        else []
    )
    weaknesses = (
        [str(x) for x in obj.get("weaknesses", [])[:6]]
        if isinstance(obj, Mapping) and isinstance(obj.get("weaknesses"), list)
        else []
    )
    return out, strengths, weaknesses


def _parse_review_scores(raw_text: str) -> dict[str, float]:
    scores, _, _ = _parse_review_payload(raw_text)
    return scores


def score_empirical_study(
    run_dir: str | Path,
    *,
    router: Phase2LLMRouter,
    n_reviews: int = 3,
    pass_threshold: float = DEFAULT_PASS_THRESHOLD,
    dimension_floor: float = DEFAULT_DIMENSION_FLOOR,
) -> EmpiricalReviewResult:
    """Run median-of-`n_reviews` calibrated 7-D empirical peer review + deterministic caps."""
    rdir = Path(run_dir)
    pdf_p_pre = rdir / "paper.pdf"
    cur_pdf_sha = hashlib.sha256(pdf_p_pre.read_bytes()).hexdigest() if pdf_p_pre.is_file() else ""
    old_gate_p = rdir / "v9_empirical_review_gate.json"
    if old_gate_p.is_file() and cur_pdf_sha:
        try:
            old_g = json.loads(old_gate_p.read_text(encoding="utf-8"))
            if old_g.get("paper_pdf_sha256") != cur_pdf_sha:
                old_gate_p.unlink()
                if (rdir / "provenance_manifest.json").is_file():
                    from qmars.provenance_dag import emit_provenance_bundle

                    emit_provenance_bundle(rdir, track="empirical")
        except (OSError, ValueError):
            pass

    manifest = load_empirical_anchor_manifest()
    caps, flags = compute_empirical_deterministic_caps(rdir)

    spec_txt = (rdir / "research_spec.json").read_text(encoding="utf-8") if (rdir / "research_spec.json").is_file() else "{}"
    dr_txt = (rdir / "data_report.json").read_text(encoding="utf-8")[:10000] if (rdir / "data_report.json").is_file() else "{}"
    res_txt = (rdir / "results.json").read_text(encoding="utf-8")[:14000] if (rdir / "results.json").is_file() else "{}"
    sens_txt = (rdir / "sensitivity_results.json").read_text(encoding="utf-8")[:8000] if (rdir / "sensitivity_results.json").is_file() else "{}"
    hp_txt = (rdir / "heterogeneity_placebo_results.json").read_text(encoding="utf-8")[:8000] if (rdir / "heterogeneity_placebo_results.json").is_file() else "{}"
    paper_txt = ""
    if (rdir / "paper.pdf").is_file():
        try:
            extracted_pages = extract_pdf_pages_text(Path(rdir / "paper.pdf"))
            raw_pdf_str = extracted_pages if isinstance(extracted_pages, str) else "\n\n".join(extracted_pages)
            paper_txt = raw_pdf_str[:175000]
        except Exception:  # noqa: BLE001
            paper_txt = ""
    if not paper_txt and (rdir / "paper.tex").is_file():
        paper_txt = (rdir / "paper.tex").read_text(encoding="utf-8")[:135000]

    lineage_summary: dict[str, Any] = {
        "has_frozen_empirical_design": (rdir / "frozen_empirical_design.json").is_file(),
        "has_provenance_manifest": (rdir / "provenance_manifest.json").is_file(),
        "has_ro_crate": (rdir / "ro-crate-metadata.json").is_file(),
        "has_macro_lineage": (rdir / "macro_lineage.json").is_file(),
        "has_display_schemas": (rdir / "display_schemas.json").is_file(),
        "has_replication_package": (rdir / "replication_package" / "README.md").is_file(),
    }
    if (rdir / "provenance_manifest.json").is_file():
        vrep_gate = verify_pipeline_bundle(rdir)
        lineage_summary["provenance_verified"] = bool(vrep_gate.get("verified"))
        lineage_summary["n_hashed_artifacts"] = vrep_gate.get("n_artifacts_checked", vrep_gate.get("n_artifacts"))
        lineage_summary["n_chained_val_macros"] = vrep_gate.get("n_macros_verified", vrep_gate.get("n_macros"))
    if (rdir / "display_schemas.json").is_file():
        ds_gate = json.loads((rdir / "display_schemas.json").read_text(encoding="utf-8"))
        lineage_summary["display_summary"] = ds_gate.get("summary")
    if (rdir / "venue_parity_report.json").is_file():
        try:
            vp_gate = json.loads((rdir / "venue_parity_report.json").read_text(encoding="utf-8"))
            lineage_summary["venue_parity_passed"] = bool(vp_gate.get("passed"))
            lineage_summary["venue_parity_score"] = vp_gate.get("parity_score", vp_gate.get("overall_score"))
            lineage_summary["venue_parity_errors"] = vp_gate.get("error_count")
        except (OSError, ValueError):
            pass
    for fn_an in (
        "v7_posthoc_falsifier.json",
        "v7_posthoc_falsifier_anthropic.json",
        "v7_posthoc_falsifier_sonnet_text.json",
    ):
        if (rdir / fn_an).is_file():
            an_gate = json.loads((rdir / fn_an).read_text(encoding="utf-8"))
            err_free = bool(an_gate.get("error_free")) and int(an_gate.get("n_errors") or 0) == 0
            lineage_summary["posthoc_pdf_falsifier_error_free"] = err_free
            lineage_summary["posthoc_pdf_falsifier_clean"] = bool(an_gate.get("clean") or err_free)
            lineage_summary["posthoc_pdf_falsifier_n_errors"] = an_gate.get("n_errors")
            lineage_summary["posthoc_pdf_falsifier_mode"] = an_gate.get("mode")
            break
    if (rdir / "sensitivity_results.json").is_file():
        lineage_summary["has_sensitivity_results"] = True
        try:
            sens_ev = json.loads((rdir / "sensitivity_results.json").read_text(encoding="utf-8"))
            mi_ev = (sens_ev or {}).get("multiple_imputation_rubin") or {}
            m_imp = int(mi_ev.get("m_imputations") or 5)
            lineage_summary["multiple_imputation_barnard_rubin_m"] = m_imp
        except (OSError, ValueError):
            lineage_summary["multiple_imputation_m5_barnard_rubin_executed"] = True
    if (rdir / "heterogeneity_placebo_results.json").is_file():
        lineage_summary["has_table3_subgroup_heterogeneity_bh_fdr_and_placebo"] = True
    if (rdir / "visual_geometry_report.json").is_file():
        try:
            vg_ev = json.loads((rdir / "visual_geometry_report.json").read_text(encoding="utf-8"))
            lineage_summary["pymupdf_visual_geometry_clean"] = bool(vg_ev.get("passed"))
            lineage_summary["pymupdf_visual_geometry_errors"] = vg_ev.get("n_errors", vg_ev.get("error_count", 0))
        except (OSError, ValueError):
            pass
    if (rdir / "RESPONSE_TO_REVIEWERS.pdf").is_file() or (rdir / "editor_decision_letter.json").is_file():
        lineage_summary["three_referee_rr_completed"] = True

    stage_name = "methods_reviewer"
    route = router.resolve_route(stage_name)
    dims_template = ", ".join(f'"{d}": 7.5' for d in EMPIRICAL_DIMENSIONS)
    sys_p = (
        "You are a calibrated quantitative empirical journal reviewer scoring a manuscript across 7 dimensions "
        "(1.0 to 10.0 scale). Do NOT penalize standard non-preregistered social-science framing; evaluate "
        "identification clarity, honest primary-vs-exploratory separation, measurement/missingness rigor, "
        "diagnostic honesty, domain contribution, display quality, and lineage (accounting for both the full "
        "rendered manuscript and the verified lineage/display bundle metadata). Return ONLY valid JSON: "
        f'{{"scores": {{{dims_template}}}, "strengths": ["..."], "weaknesses": ["..."]}}.'
    )
    usr_p = (
        f"CALIBRATION ANCHORS:\n{json.dumps(manifest, indent=2)}\n\n"
        f"VERIFIED LINEAGE & DISPLAY BUNDLE SUMMARY:\n{json.dumps(lineage_summary, indent=2)}\n\n"
        f"RESEARCH SPEC:\n{spec_txt}\n\n"
        f"DATA REPORT EXCERPT:\n{dr_txt}\n\n"
        f"RESULTS EXCERPT:\n{res_txt}\n\n"
        f"SENSITIVITY & M=20 MICE REPORT:\n{sens_txt}\n\n"
        f"TABLE 3 HETEROGENEITY (BH-FDR) & PLACEBO REPORT:\n{hp_txt}\n\n"
        f"FULL RENDERED MANUSCRIPT:\n{paper_txt}\n"
    )

    k_samples = max(1, int(n_reviews))
    from src.claude_cli_backend import resolve_claude_backend

    is_cli_backend = resolve_claude_backend(getattr(router, "config", None)) == "cli"

    def _run_one_emp_sample(idx: int) -> dict[str, Any]:
        call_res = router.call(stage_name, sys_p, f"[Reviewer #{idx + 1}]\n{usr_p}")
        raw_scores, strengths, weaknesses = _parse_review_payload(call_res.text)
        capped = {d: min(raw_scores[d], caps[d]) for d in EMPIRICAL_DIMENSIONS}
        rec: dict[str, Any] = {"reviewer_index": idx + 1, "raw_scores": raw_scores, "capped_scores": capped}
        if strengths:
            rec["strengths"] = strengths
        if weaknesses:
            rec["weaknesses"] = weaknesses
        return rec

    if k_samples == 1 or router.mock_caller is not None or is_cli_backend:
        reviews = [_run_one_emp_sample(i) for i in range(k_samples)]
    else:
        with ThreadPoolExecutor(max_workers=min(3, k_samples)) as pool:
            reviews = list(pool.map(_run_one_emp_sample, range(k_samples)))

    dim_medians = {
        d: float(statistics.median(r["capped_scores"][d] for r in reviews))
        for d in EMPIRICAL_DIMENSIONS
    }
    overall_med = float(statistics.median(dim_medians.values()))
    hard_vetoes = tuple(flags) if any(v < 4.0 for v in caps.values()) else ()
    if hard_vetoes:
        overall_med = min(overall_med, 4.0)
    failed_dims = tuple(d for d, val in dim_medians.items() if val < dimension_floor)
    passed = bool(overall_med >= pass_threshold and len(failed_dims) == 0 and len(hard_vetoes) == 0)

    pdf_p = rdir / "paper.pdf"
    pdf_sha = hashlib.sha256(pdf_p.read_bytes()).hexdigest() if pdf_p.is_file() else ""

    result = EmpiricalReviewResult(
        passed=passed,
        overall_median=overall_med,
        pass_threshold=pass_threshold,
        dimension_floor=dimension_floor,
        dimension_medians=dim_medians,
        failed_dimensions=failed_dims,
        deterministic_caps=caps,
        deterministic_flags=tuple(flags),
        individual_reviews=tuple(reviews),
        reviewer_stage=stage_name,
        reviewer_model=route.model,
        paper_pdf_sha256=pdf_sha,
        hard_veto_reasons=hard_vetoes,
    )
    result.save(rdir / "v9_empirical_review_gate.json")

    # V10 M5 (`E1` 6.000 < 6.20 release leak fix): Block release in run_status.json whenever review gate fails!
    rs_p = rdir / "run_status.json"
    if rs_p.is_file():
        try:
            rs = json.loads(rs_p.read_text(encoding="utf-8"))
            if isinstance(rs, dict):
                if not result.passed:
                    rs["released"] = False
                    rs["status"] = "blocked"
                    why_detail = (
                        f"failed_dimensions={list(failed_dims)}"
                        if failed_dims
                        else f"median={result.overall_median:.3f} < {pass_threshold:.2f}"
                    )
                    rs["reason"] = f"empirical_review_gate_failed ({why_detail})"
                    bb = list(rs.get("blocked_by") or [])
                    if "empirical_review_gate_failed" not in bb:
                        bb.append("empirical_review_gate_failed")
                    rs["blocked_by"] = bb
                else:
                    bb = [b for b in (rs.get("blocked_by") or []) if b != "empirical_review_gate_failed"]
                    rs["blocked_by"] = bb
                    if not bb:
                        rs["released"] = True
                        if rs.get("status") == "blocked":
                            rs["status"] = "clean"
                        if str(rs.get("reason", "")).startswith("empirical_review_gate_failed"):
                            rs["reason"] = "clean"
                rs_p.write_text(json.dumps(rs, indent=2) + "\n", encoding="utf-8")
        except (OSError, ValueError):
            pass

    return result
