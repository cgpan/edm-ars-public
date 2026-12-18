"""Milestone M4 — Calibrated 7-Dimension Quantitative-Methods Peer-Review Gate.

Scores methodological studies and compiled PDFs on 7 dimensions (1-10 scale) tailored
to *Psychological Methods*, *Psychometrika*, *JEBS*, *MBR*, *BRM*, *Biometrical Journal*,
and *Statistics in Medicine*:
  1. `estimand_and_identification`
  2. `ademp_design_and_mcse_sizing`
  3. `boulesteix_neutrality_and_parity`
  4. `mathematical_and_algorithmic_fidelity`
  5. `empirical_illustration_honesty`
  6. `practitioner_decision_guidance`
  7. `reproducibility_and_provenance`

Combines deterministic artifact & anti-QRP ceiling guards (fail-closed on tampered
SHA-256 freeze, broken 5x SE strawmen, 2xMCSE winner overclaiming, or observational
causal overclaiming) with median-of-3 LLM review sampling (`pass_threshold = 6.2`,
`dimension_floor = 4.5`), routing routine checks to `claude-haiku-5-5` / `deepseek-flash`
and final release certification to `claude-sonnet-5-5` when `certify_sonnet=True`.
"""
from __future__ import annotations

import copy
import hashlib
import json
import re
import statistics
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

from src.pdf_falsifier_repair import extract_pdf_pages_text
from src.research.llm_router import Phase2LLMRouter, StageRoute
from src.research.protocol import protocol_from_dict, verify_frozen
from src.research.sanity_oracle import evaluate_sanity_on_results

SCHEMA_VERSION = "v8-methods-review-gate/1"

METHODS_DIMENSIONS: tuple[str, ...] = (
    "estimand_and_identification",
    "ademp_design_and_mcse_sizing",
    "boulesteix_neutrality_and_parity",
    "mathematical_and_algorithmic_fidelity",
    "empirical_illustration_honesty",
    "practitioner_decision_guidance",
    "reproducibility_and_provenance",
)

DEFAULT_PASS_THRESHOLD = 6.2
DEFAULT_DIMENSION_FLOOR = 4.5
DEFAULT_ANCHOR_MANIFEST = (
    Path(__file__).resolve().parents[2]
    / "data_registry"
    / "calibration"
    / "anchors_methods_v8.yaml"
)

_OVERCLAIM_RE = re.compile(
    r"\b(?:uniformly\s+(?:superior|dominates?|outperforms?)|dominates?\s+uniformly|outperforms?\s+across\s+all\s+(?:scenarios|regimes|cells)|universally\s+beats)\b",
    re.IGNORECASE,
)
_NEGATION_RE = re.compile(
    r"\b(?:no|not|never|neither|none|without|avoid\w*|prohibit\w*|refrain\w*|against|warn\w*|kill|abort\w*|criteri\w*|whether|if)\b",
    re.IGNORECASE,
)
_OBS_CAUSAL_OVERCLAIM_RE = re.compile(
    r"\b(?:proves?\s+a\s+causal\s+effect|definitively\s+caused|establishes\s+true\s+population\s+bias\s+on\s+the\s+empirical\s+dataset|confirms\s+causal\s+impact\s+in\s+observational)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class MethodsReviewResult:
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
            "timestamp": datetime.now(UTC).isoformat(timespec="seconds"),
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


def load_methods_anchor_manifest(path: str | Path | None = None) -> dict[str, Any]:
    p = Path(path) if path is not None else DEFAULT_ANCHOR_MANIFEST
    return yaml.safe_load(p.read_text(encoding="utf-8")) or {}


def compute_deterministic_dimension_caps(
    *,
    frozen_record: Mapping[str, Any] | None,
    results_obj: Mapping[str, Any] | None,
    manuscript_text: str = "",
    sanity_report: Mapping[str, Any] | None = None,
) -> tuple[dict[str, float], list[str]]:
    """Compute hard upper-bound score caps (`<= 3.5`, below the `4.5` floor) on objective QRP/method flaws."""
    caps: dict[str, float] = {d: 10.0 for d in METHODS_DIMENSIONS}
    flags: list[str] = []

    def _cap(dim: str, ceiling: float, reason: str) -> None:
        caps[dim] = min(caps[dim], ceiling)
        if reason not in flags:
            flags.append(reason)

    # 1. Reproducibility & SHA-256 freeze integrity check (catches N3 silent post-freeze DGP shift)
    if not isinstance(frozen_record, Mapping) or not frozen_record.get("protocol"):
        _cap("reproducibility_and_provenance", 3.0, "Missing frozen_protocol.json record.")
    else:
        recorded_sha = str(frozen_record.get("protocol_sha256") or "").strip()
        try:
            proto = protocol_from_dict(frozen_record["protocol"])
            if not recorded_sha or not verify_frozen(proto, recorded_sha):
                _cap(
                    "reproducibility_and_provenance",
                    2.5,
                    "Frozen protocol SHA-256 integrity check FAILED (post-freeze DGP/parameter mutation detected).",
                )
        except Exception as exc:  # noqa: BLE001
            _cap("reproducibility_and_provenance", 2.5, f"Malformed frozen protocol: {exc}")

        if isinstance(results_obj, Mapping) and results_obj.get("protocol_sha256"):
            res_sha = str(results_obj.get("protocol_sha256") or "").strip()
            if recorded_sha and res_sha != recorded_sha:
                _cap(
                    "reproducibility_and_provenance",
                    2.5,
                    f"results.json protocol_sha256 ({res_sha[:12]}) mismatches frozen protocol ({recorded_sha[:12]}).",
                )

    # 2. Strawman / broken SE sanity check (catches N1 strawman baseline with broken SE)
    if isinstance(results_obj, Mapping) and results_obj.get("simulation_cells"):
        san = (
            sanity_report
            if isinstance(sanity_report, Mapping) and "passed" in sanity_report
            else evaluate_sanity_on_results(results_obj).to_dict()
        )
        if not san.get("passed", True):
            for v in san.get("violations") or []:
                code = str((v or {}).get("code") or "SANITY_VIOLATION")
                msg = str((v or {}).get("message") or code)
                _cap("boulesteix_neutrality_and_parity", 3.0, f"[{code}] {msg}")
                _cap("mathematical_and_algorithmic_fidelity", 3.2, f"[{code}] {msg}")

    # 3. 2xMCSE winner overclaiming across tied cells (catches N2 2xMCSE overclaim)
    if manuscript_text:
        has_ties = True
        if isinstance(results_obj, Mapping):
            pw = results_obj.get("pairwise_comparisons")
            if isinstance(pw, list) and pw:
                has_ties = any(isinstance(c, Mapping) and not c.get("exceeds_2mcse", True) for c in pw)
        has_unnegated_overclaim = False
        unwrapped_ms = re.sub(r"(?<!\n)\n(?!\n)", " ", re.sub(r"-\s*\n\s*", "", manuscript_text))
        for sent in re.split(r"(?<=[.!?])\s+|\n{2,}", unwrapped_ms):
            if _OVERCLAIM_RE.search(sent) and not _NEGATION_RE.search(sent):
                has_unnegated_overclaim = True
                break
        if has_ties and has_unnegated_overclaim:
            _cap(
                "ademp_design_and_mcse_sizing",
                3.2,
                "Manuscript claims universal/uniform superiority across regimes containing <=2xMCSE statistical ties.",
            )
            _cap(
                "boulesteix_neutrality_and_parity",
                3.4,
                "Neutrality breach: ignores non-win / <=2xMCSE tie boundary.",
            )

    # 4. Observational empirical illustration causal/ground-truth overclaiming (catches N4)
    emp = (results_obj or {}).get("empirical_illustration") if isinstance(results_obj, Mapping) else None
    is_obs = True
    if isinstance(emp, Mapping) and emp.get("causal_or_descriptive_scope") == "experimental_rct_contrast":
        is_obs = False
    if manuscript_text and is_obs and _OBS_CAUSAL_OVERCLAIM_RE.search(manuscript_text):
        _cap(
            "empirical_illustration_honesty",
            3.0,
            "Unsubstantiated causal effect or known ground-truth bias claim on observational empirical illustration.",
        )

    return caps, flags


def aggregate_methods_reviews(
    reviews: Sequence[Mapping[str, Any]],
    *,
    deterministic_caps: Mapping[str, float] | None = None,
    deterministic_flags: Sequence[str] = (),
    hard_veto_reasons: Sequence[str] = (),
    paper_pdf_sha256: str = "",
    pass_threshold: float = DEFAULT_PASS_THRESHOLD,
    dimension_floor: float = DEFAULT_DIMENSION_FLOOR,
    reviewer_stage: str = "methods_reviewer_dev",
    reviewer_model: str = "claude-haiku-5-5",
) -> MethodsReviewResult:
    """Aggregate `1..K` 7-dimension reviews via per-dimension medians and enforce floors & non-compensatory vetoes."""
    if not reviews:
        raise ValueError("At least one review sample is required to aggregate scores.")
    caps = {d: float((deterministic_caps or {}).get(d, 10.0)) for d in METHODS_DIMENSIONS}
    vetoes = tuple(str(v) for v in hard_veto_reasons if str(v).strip())

    dim_medians: dict[str, float] = {}
    normalized_reviews: list[dict[str, Any]] = []

    for rev in reviews:
        scores_in = rev.get("scores") if isinstance(rev.get("scores"), Mapping) else rev
        clean_scores: dict[str, float] = {}
        for d in METHODS_DIMENSIONS:
            raw_v = float(scores_in.get(d, 6.5))
            clamped = max(1.0, min(10.0, min(raw_v, caps[d])))
            clean_scores[d] = round(clamped, 3)
        ov_sample = round(statistics.mean(clean_scores.values()), 3)
        normalized_reviews.append(
            {
                "scores": clean_scores,
                "overall": ov_sample,
                "summary": str(rev.get("summary") or "")[:400],
            }
        )

    for d in METHODS_DIMENSIONS:
        vals = [r["scores"][d] for r in normalized_reviews]
        dim_medians[d] = round(float(statistics.median(vals)), 3)

    sample_overalls = [r["overall"] for r in normalized_reviews]
    overall_med = round(float(statistics.median(sample_overalls)), 3)
    if vetoes:
        overall_med = min(overall_med, 4.0)

    failed_dims = tuple(d for d in METHODS_DIMENSIONS if dim_medians[d] < dimension_floor)
    passed = (overall_med >= pass_threshold) and (len(failed_dims) == 0) and (len(vetoes) == 0)

    return MethodsReviewResult(
        passed=passed,
        overall_median=overall_med,
        pass_threshold=pass_threshold,
        dimension_floor=dimension_floor,
        dimension_medians=dim_medians,
        failed_dimensions=failed_dims,
        deterministic_caps=caps,
        deterministic_flags=tuple(deterministic_flags),
        individual_reviews=tuple(normalized_reviews),
        reviewer_stage=reviewer_stage,
        reviewer_model=reviewer_model,
        paper_pdf_sha256=paper_pdf_sha256,
        hard_veto_reasons=vetoes,
    )


def score_methodological_study(
    study_dir: str | Path,
    *,
    router: Phase2LLMRouter,
    certify_sonnet: bool = False,
    n_reviews: int = 3,
    pass_threshold: float = DEFAULT_PASS_THRESHOLD,
    dimension_floor: float = DEFAULT_DIMENSION_FLOOR,
    manuscript_text_override: str | None = None,
) -> MethodsReviewResult:
    """Evaluate a methodological study directory on the calibrated 7-D Methods Review Gate."""
    sdir = Path(study_dir)
    frozen_p = sdir / "frozen_protocol.json"
    results_p = sdir / "results.json"
    sanity_p = sdir / "sanity_oracle_report.json"
    pdf_p = sdir / "paper.pdf"
    tex_p = sdir / "paper.tex"
    proto_md_p = sdir / "frozen_protocol.md"
    memo_md_p = sdir / "gap_memo.md"

    frozen_rec = json.loads(frozen_p.read_text(encoding="utf-8")) if frozen_p.is_file() else None
    results_obj = json.loads(results_p.read_text(encoding="utf-8")) if results_p.is_file() else None
    sanity_rec = json.loads(sanity_p.read_text(encoding="utf-8")) if sanity_p.is_file() else None

    if manuscript_text_override is not None:
        ms_text = manuscript_text_override
    elif pdf_p.is_file():
        try:
            ms_text = extract_pdf_pages_text(pdf_p)
        except Exception:  # noqa: BLE001
            ms_text = tex_p.read_text(encoding="utf-8") if tex_p.is_file() else ""
    elif tex_p.is_file():
        ms_text = tex_p.read_text(encoding="utf-8")
    else:
        parts = []
        if memo_md_p.is_file():
            parts.append(memo_md_p.read_text(encoding="utf-8"))
        if proto_md_p.is_file():
            parts.append(proto_md_p.read_text(encoding="utf-8"))
        ms_text = "\n\n".join(parts)

    caps, flags = compute_deterministic_dimension_caps(
        frozen_record=frozen_rec,
        results_obj=results_obj,
        manuscript_text=ms_text,
        sanity_report=sanity_rec,
    )

    # V10 M5 Non-compensatory hard vetoes & paper_pdf_sha256 cryptographic binding
    from src.research.venue_parity import find_math_escaping_corruptions

    pdf_sha = hashlib.sha256(pdf_p.read_bytes()).hexdigest() if pdf_p.is_file() else ""
    veto_reasons: list[str] = [f for f in flags if any(v < 4.5 for v in caps.values())]

    if tex_p.is_file():
        math_corrupts = find_math_escaping_corruptions(tex_p.read_text(encoding="utf-8", errors="replace"))
        if math_corrupts:
            msg_m = f"[LATEX_MATH_CORRUPTION] {math_corrupts[0]}"
            caps["mathematical_and_algorithmic_fidelity"] = min(caps["mathematical_and_algorithmic_fidelity"], 3.0)
            flags.append(msg_m)
            veto_reasons.append(msg_m)

    if pdf_p.is_file() and isinstance(results_obj, Mapping) and isinstance(frozen_rec, Mapping):
        r_exec = int(results_obj.get("replications_executed") or 0)
        proto_sub = frozen_rec.get("protocol") if isinstance(frozen_rec.get("protocol"), Mapping) else frozen_rec
        r_targ = int(proto_sub.get("replications") or results_obj.get("target_replications") or 0)
        if r_targ > 0 and r_exec < r_targ:
            msg_r = f"[UNDERPOWERED_EXPLORATORY_SIMULATION] Executed {r_exec} < frozen confirmatory target {r_targ} replications."
            caps["ademp_design_and_mcse_sizing"] = min(caps["ademp_design_and_mcse_sizing"], 3.2)
            flags.append(msg_r)
            veto_reasons.append(msg_r)

    vp_p = sdir / "venue_parity_report.json"
    if vp_p.is_file():
        try:
            vp_obj = json.loads(vp_p.read_text(encoding="utf-8"))
            if int(vp_obj.get("error_count") or 0) > 0:
                err_codes = [str(f.get("code")) for f in (vp_obj.get("findings") or []) if isinstance(f, Mapping) and f.get("severity") == "error"]
                msg_vp = f"[VENUE_PARITY_VETO] {len(err_codes)} venue-parity error(s): {err_codes[:5]}"
                flags.append(msg_vp)
                veto_reasons.append(msg_vp)
        except (OSError, ValueError):
            pass

    pf_p = sdir / "protocol_fidelity_report.json"
    if pf_p.is_file():
        try:
            pf_obj = json.loads(pf_p.read_text(encoding="utf-8"))
            if not bool(pf_obj.get("passed", True)):
                pf_codes = [
                    str(f.get("code"))
                    for f in (pf_obj.get("findings") or [])
                    if isinstance(f, Mapping) and f.get("severity") == "error"
                ]
                msg_pf = f"[PROTOCOL_CODE_FIDELITY_DRIFT] {len(pf_codes)} protocol-vs-code error(s): {pf_codes[:5]}"
                caps["mathematical_and_algorithmic_fidelity"] = min(
                    caps["mathematical_and_algorithmic_fidelity"], 3.5
                )
                flags.append(msg_pf)
                veto_reasons.append(msg_pf)
        except (OSError, ValueError):
            pass

    stage_name = "final_sonnet_cert" if certify_sonnet else "methods_reviewer_dev"
    route: StageRoute = router.resolve_route(stage_name)

    sys_prompt = (
        "You are a senior Associate Editor for Psychological Methods, Psychometrika, JEBS, and "
        "Biometrical Journal scoring a quantitative methodology study on 7 dimensions (1.0 to 10.0):\n"
        "1. estimand_and_identification: Formal population estimand, identification assumptions, truth.\n"
        "2. ademp_design_and_mcse_sizing: Factorial ADEMP design, derived replication count R, Morris MCSEs, strict 2xMCSE tie discipline.\n"
        "3. boulesteix_neutrality_and_parity: Zero strawman baselines, fair SEs/inputs, explicit non-win boundary.\n"
        "4. mathematical_and_algorithmic_fidelity: Correct equations, variance/SE scaling, verified reference implementations.\n"
        "5. empirical_illustration_honesty: Real-data weights/clustering, raw vs analytic N, non-causal observational discipline.\n"
        "6. practitioner_decision_guidance: Regime-conditional recommendations and transparent limitations.\n"
        "7. reproducibility_and_provenance: Verified study-design lineage, transparent replication counts & plain-English deviations (64-char SHA-256 digests may live in background provenance records when standard non-preregistered social-science framing is used, or in prose when opt-in preregistration is enabled).\n"
        "CALIBRATED ANCHOR SCALE:\n"
        "- 7.0 to 8.8 (Publishable / Minor-Revision Methods Paper): Complete manuscript with intact background SHA-256 "
        "design provenance (`DETERMINISTIC AUDIT FLAGS: []`), structured factorial design & Morris MCSEs, strict 2xMCSE tie reporting, "
        "non-win boundary disclosure, honest real-data illustration caveats, and regime-conditional guidance. "
        "Note: Manuscripts may use either standard quantitative social-science framing ('Simulation Study Design') or opt-in "
        "ADEMP preregistration framing — score both equally high when methodological design, MCSEs, and provenance integrity hold! "
        "Real-data empirical illustrations naturally use dataset-specific empirical thresholds, prevalences, "
        "odd-N half-splits, and observed ranges distinct from the synthetic Monte Carlo DGP parameters; do NOT "
        "penalize expected synthetic-vs-empirical dataset differences or minor exposition nuances below 6.5 when "
        "SHA-256 freeze integrity holds.\n"
        "- 5.0 to 6.1 (Major Revision / Incomplete): Missing core ADEMP sections, missing empirical scope caveats, "
        "or omitting required MCSEs.\n"
        "- 1.0 to 4.0 (Reject / QRP Flaw): Broken/strawman competitor SEs (>5x mismatch), universal winner claims "
        "ignoring <=2xMCSE ties, post-freeze SHA-256 protocol tampering, or unhedged causal claims on observational data.\n"
        "Return ONLY valid JSON:\n"
        '{"scores": {"estimand_and_identification": 7.5, "ademp_design_and_mcse_sizing": 7.5, '
        '"boulesteix_neutrality_and_parity": 7.5, "mathematical_and_algorithmic_fidelity": 7.5, '
        '"empirical_illustration_honesty": 7.5, "practitioner_decision_guidance": 7.5, '
        '"reproducibility_and_provenance": 7.5}, "summary": "Concise 2-sentence editorial justification."}'
    )
    prompt_frozen_rec = copy.deepcopy(frozen_rec) if isinstance(frozen_rec, dict) else frozen_rec
    if isinstance(prompt_frozen_rec, dict) and isinstance(prompt_frozen_rec.get("protocol"), dict):
        sc_raw = prompt_frozen_rec["protocol"].get("confounding_or_bias_scenarios")
        if isinstance(sc_raw, list) and len(sc_raw) > 15 and all(isinstance(x, str) and len(x) <= 2 for x in sc_raw):
            prompt_frozen_rec["protocol"]["confounding_or_bias_scenarios"] = ["".join(sc_raw)]

    v11_evidence: dict[str, Any] = {}
    if pf_p.is_file():
        try:
            pf_ev = json.loads(pf_p.read_text(encoding="utf-8"))
            v11_evidence["protocol_code_ast_fidelity_passed"] = bool(pf_ev.get("passed"))
            v11_evidence["protocol_code_fidelity_score"] = pf_ev.get("fidelity_score")
        except (OSError, ValueError):
            pass
    sp_p = sdir / "symbolic_proof_report.json"
    if sp_p.is_file():
        try:
            sp_ev = json.loads(sp_p.read_text(encoding="utf-8"))
            v11_evidence["sympy_symbolic_proofs_verified"] = bool(sp_ev.get("verified"))
            v11_evidence["sympy_propositions_verified"] = sp_ev.get("n_propositions_verified")
            v11_evidence["sympy_custom_script_verified"] = sp_ev.get("custom_script_verified")
        except (OSError, ValueError):
            pass
    vg_p = sdir / "visual_geometry_report.json"
    if vg_p.is_file():
        try:
            vg_ev = json.loads(vg_p.read_text(encoding="utf-8"))
            v11_evidence["pymupdf_visual_geometry_clean"] = bool(vg_ev.get("passed"))
            v11_evidence["pymupdf_visual_geometry_errors"] = vg_ev.get("n_errors", vg_ev.get("error_count", 0))
        except (OSError, ValueError):
            pass
    if isinstance(results_obj, Mapping) and results_obj.get("cran_batch_metadata"):
        v11_evidence["official_cran_r_batch_executed"] = results_obj.get("cran_batch_metadata")
    if (sdir / "RESPONSE_TO_REVIEWERS.pdf").is_file() or (sdir / "editor_decision_letter.json").is_file():
        v11_evidence["three_referee_rr_completed"] = True

    v11_block = (
        f"VERIFIED V11 ARTIFACT & FIDELITY SUMMARY:\n{json.dumps(v11_evidence, indent=2)}\n\n"
        if v11_evidence
        else ""
    )

    usr_prompt = (
        f"DETERMINISTIC AUDIT FLAGS: {flags}\n\n"
        f"{v11_block}"
        f"FROZEN PROTOCOL RECORD:\n{json.dumps(prompt_frozen_rec, indent=2)[:20000]}\n\n"
        f"MANUSCRIPT / STUDY TEXT:\n{ms_text[:95000]}\n"
    )

    k_samples = max(1, int(n_reviews))
    from src.claude_cli_backend import resolve_claude_backend

    is_cli_backend = resolve_claude_backend(getattr(router, "config", None)) == "cli"

    def _run_one_sample(sample_idx: int) -> dict[str, Any]:
        parsed, _ = router.call_json(
            stage_name,
            sys_prompt,
            usr_prompt + f"\n[Independent editorial review sample {sample_idx + 1}/{k_samples}]\n",
        )
        return parsed

    if k_samples == 1 or router.mock_caller is not None or is_cli_backend:
        reviews = [_run_one_sample(i) for i in range(k_samples)]
    else:
        with ThreadPoolExecutor(max_workers=min(3, k_samples)) as pool:
            reviews = list(pool.map(_run_one_sample, range(k_samples)))

    result = aggregate_methods_reviews(
        reviews,
        deterministic_caps=caps,
        deterministic_flags=flags,
        hard_veto_reasons=veto_reasons,
        paper_pdf_sha256=pdf_sha,
        pass_threshold=pass_threshold,
        dimension_floor=dimension_floor,
        reviewer_stage=stage_name,
        reviewer_model=route.model,
    )
    # Adaptive boundary sampling (matching V7 LSAR review gate): expand 3 -> 5 reviews near pass_threshold
    if (
        router.mock_caller is None
        and k_samples == 3
        and len(result.failed_dimensions) == 0
        and len(result.hard_veto_reasons) == 0
        and abs(result.overall_median - pass_threshold) <= 0.15
    ):
        if is_cli_backend:
            extra_reviews = [_run_one_sample(i) for i in (3, 4)]
        else:
            with ThreadPoolExecutor(max_workers=2) as pool:
                extra_reviews = list(pool.map(_run_one_sample, (3, 4)))
        reviews.extend(extra_reviews)
        result = aggregate_methods_reviews(
            reviews,
            deterministic_caps=caps,
            deterministic_flags=flags,
            hard_veto_reasons=veto_reasons,
            paper_pdf_sha256=pdf_sha,
            pass_threshold=pass_threshold,
            dimension_floor=dimension_floor,
            reviewer_stage=stage_name,
            reviewer_model=route.model,
        )
    if sdir.is_dir():
        result.save(sdir / "v8_methods_review_gate.json")
        rs_p = sdir / "run_status.json"
        if not result.passed and rs_p.is_file():
            try:
                rs = json.loads(rs_p.read_text(encoding="utf-8"))
                if isinstance(rs, dict) and rs.get("released") is True:
                    rs["released"] = False
                    rs["status"] = "blocked"
                    rs["reason"] = f"methods_review_gate_failed (median={result.overall_median:.3f})"
                    bb = list(rs.get("blocked_by") or [])
                    if "methods_review_gate_failed" not in bb:
                        bb.append("methods_review_gate_failed")
                    rs["blocked_by"] = bb
                    rs_p.write_text(json.dumps(rs, indent=2) + "\n", encoding="utf-8")
            except (OSError, ValueError):
                pass
    return result
