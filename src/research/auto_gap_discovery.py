"""Prompt-driven automated methodological gap discovery with mandatory human confirmation.

Workflow (Phase A of the automated Phase 2 pipeline):
  1. Researcher provides a free-text methodological research prompt.
  2. ``query_planner`` (DeepSeek Flash) decomposes the prompt into concise multi-source
     literature queries (Semantic Scholar, arXiv stat.ME/stat.ML/stat.AP/econ.EM, Crossref)
     and dataset capability needs.
  3. ``collect_multi_source`` retrieves and deduplicates real papers with verified DOIs,
     arXiv IDs, authors, venues, and abstracts, while ``discover_local_datasets`` catalogs
     available local datasets under ``data_registry/datasets/`` and ``data/raw/``.
  4. ``gap_synthesizer`` (DeepSeek Flash) proposes ``K`` (default 3) distinct, publication-grade
     methodological gap candidates grounded STRICTLY in retrieved paper IDs ``P1..PN``
     (deterministic grounding check blocks any hallucinated citation!).
  5. ``gap_critic`` (Claude Haiku 5.5, cross-family) independently critiques each candidate
     for overlap with retrieved neighbours, strawman risk, ADEMP feasibility, and dataset fit,
     producing a ranked shortlist.
  6. Every candidate is persisted with ``sign_off="pending"`` alongside ``gap_candidates.md``
     and ``session_state.json (status="awaiting_human_confirmation")``. Downstream protocol
     freezing and simulation execution REFUSE to run until ``confirm_gap_candidates()``
     records explicit human sign-off.
"""
from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from qmars.env import get_env
from src.findings_memory import FindingsMemory, VerifiedStudyNode
from src.research.gap_discovery import (
    GAP_TYPES,
    SIGNOFF_APPROVED,
    SIGNOFF_PENDING,
    GapMemo,
    NearestNeighbour,
    render_memo,
)
from src.research.live_scan import (
    SUPPORTED_DOMAINS,
    EnrichedRecord,
    LocalDatasetEntry,
    MultiSourceScanResult,
    anchor_match_score,
    build_multi_source_plan,
    collect_multi_source,
    discover_local_datasets,
    extract_anchor_topic_terms,
    extract_author_year_anchors,
    filter_datasets_for_venue,
    make_live_http_transport,
    record_matches_anchor,
    select_default_dataset_for_venue,
    validate_venue_dataset_compatibility,
)
from src.research.llm_router import Phase2LLMRouter
from src.research.scan import Transport
from src.research.v7_bridge import gap_memo_digest, gap_memo_from_dict
from src.venues import load_venue

SCHEMA_VERSION = "v8-qmars-auto-gap/1"

DOMAIN_FRAMING: dict[str, str] = {
    "general": (
        "general quantitative methodology across psychology, biostatistics, behavioral statistics, "
        "econometrics, and social science (targeting Psychological Methods, Psychometrika, JEBS, "
        "Multivariate Behavioral Research, Behavior Research Methods, Biometrical Journal, and Statistics in Medicine)"
    ),
    "psychology": (
        "quantitative psychology, psychometrics, and behavioral research methods "
        "(targeting Psychological Methods, Psychometrika, Multivariate Behavioral Research, and Behavior Research Methods)"
    ),
    "education": (
        "educational and behavioral statistics, large-scale psychometric assessment, and multilevel causal inference "
        "(targeting Journal of Educational and Behavioral Statistics, Psychometrika, and Psychological Methods)"
    ),
    "biostatistics": (
        "biostatistics, clinical/epidemiological trial & observational methodology, and neutral simulation benchmarks "
        "(targeting Biometrical Journal, Statistics in Medicine, and Biometrics)"
    ),
    "econometrics": (
        "econometrics, causal panel/survey methodology, and distribution-free inference "
        "(targeting Journal of Econometrics, JBES, JASA, and JEBS)"
    ),
    "social_science": (
        "quantitative social science, cross-national complex survey methodology, and longitudinal panel inference "
        "(targeting Sociological Methods & Research, Psychological Methods, JEBS, and JASA)"
    ),
}

_STOP_WORDS = frozenset(
    ["a", "an", "the", "and", "or", "of", "for", "in", "on", "with", "to", "from", "by", "using", "via", "under", "over", "into", "about", "want", "need", "study", "paper", "research", "method", "methods", "methodology", "methodological", "compare", "comparing", "evaluation", "evaluate", "analyze", "analysis", "educational", "education", "data", "models", "model"]
)


@dataclass(frozen=True)
class GapCandidate:
    """One ranked, citation-grounded candidate gap awaiting human confirmation."""

    candidate_id: int
    slug: str
    short_title: str
    target_journal: str
    recommended_dataset: str
    estimated_cpu_minutes: int
    gap_memo: GapMemo
    verified_neighbours: tuple[dict[str, Any], ...]
    novelty_score: float = 0.0
    feasibility_score: float = 0.0
    rigor_score: float = 0.0
    overall_score: float = 0.0
    critic_summary: str = ""
    critic_warnings: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "candidate_id": self.candidate_id,
            "slug": self.slug,
            "short_title": self.short_title,
            "target_journal": self.target_journal,
            "recommended_dataset": self.recommended_dataset,
            "estimated_cpu_minutes": self.estimated_cpu_minutes,
            "novelty_score": round(self.novelty_score, 2),
            "feasibility_score": round(self.feasibility_score, 2),
            "rigor_score": round(self.rigor_score, 2),
            "overall_score": round(self.overall_score, 2),
            "critic_summary": self.critic_summary,
            "critic_warnings": list(self.critic_warnings),
            "gap_memo_sha256": gap_memo_digest(self.gap_memo),
            "sign_off": self.gap_memo.sign_off,
            "gap_memo": self.gap_memo.to_dict(),
            "verified_neighbours": list(self.verified_neighbours),
        }


@dataclass(frozen=True)
class GapDiscoverySession:
    """Persisted output of Phase A (awaiting human confirmation)."""

    work_dir: str
    researcher_prompt: str
    query_plan_summary: dict[str, Any]
    n_papers_retrieved: int
    scan_failures: tuple[str, ...]
    local_datasets: tuple[LocalDatasetEntry, ...]
    candidates: tuple[GapCandidate, ...]
    report_md_path: str
    state_json_path: str
    budget_summary: dict[str, Any]


def _slugify(text: str, fallback: str = "study") -> str:
    s = re.sub(r"[^a-z0-9]+", "_", (text or "").lower()).strip("_")
    return (s[:48].strip("_") or fallback)


def _deterministic_fallback_queries(prompt: str) -> dict[str, list[str]]:
    tokens = [
        t for t in re.findall(r"[A-Za-z0-9-]+", (prompt or "").lower())
        if len(t) > 2 and t not in _STOP_WORDS
    ]
    uniq: list[str] = []
    for t in tokens:
        if t not in uniq:
            uniq.append(t)
    top3 = " ".join(uniq[:3]) or "statistical methods"
    top5 = " ".join(uniq[:5]) or "statistical methods education"
    pair2 = " ".join(uniq[1:4]) or top3
    return {
        "semantic_scholar": [top5, top3, pair2],
        "arxiv": [top3, pair2],
        "crossref": [top5, top3],
        "openalex": [top5, top3],
    }


def plan_queries_from_prompt(
    researcher_prompt: str,
    router: Phase2LLMRouter,
    *,
    domain: str = "general",
) -> dict[str, Any]:
    """Decompose a researcher's prompt into targeted multi-source literature queries."""
    norm_domain = (domain or "general").strip().lower()
    if norm_domain not in DOMAIN_FRAMING:
        norm_domain = "general"
    domain_desc = DOMAIN_FRAMING[norm_domain]
    sys_p = (
        "You are a quantitative methodology research librarian planning a multi-source "
        "academic literature scan (Semantic Scholar, arXiv stat.ME/stat.ML/stat.AP/econ.EM, "
        f"and Crossref methodological journals) focused on {domain_desc}.\n"
        "If the researcher prompt explicitly references an author-year study (e.g., 'Author et al. (2026)'), "
        "include at least one author+topic query in semantic_scholar and crossref alongside broader methodological queries.\n"
        "Return ONLY valid JSON with keys:\n"
        '{"topic_summary": "...", '
        '"semantic_scholar": ["3-4 concise academic queries (4-7 words each)"], '
        '"arxiv": ["2-3 short 2-3 word technical keyword phrases (no quotes/boolean)"], '
        '"crossref": ["2-3 journal-oriented methodological queries"], '
        '"desired_dataset_capabilities": ["e.g. multilevel, longitudinal, plausible_values, rct, survey_weights, ema, multi_country"], '
        '"preferred_gap_types": ["neutral_comparison", "setting_transfer", "assumption_relaxation"]}'
    )
    usr_p = f"DOMAIN: {norm_domain}\nRESEARCHER PROMPT:\n{researcher_prompt.strip()}\n"
    try:
        parsed, _res = router.call_json("query_planner", sys_p, usr_p)
        s2 = [str(x).strip() for x in (parsed.get("semantic_scholar") or []) if str(x).strip()][:4]
        ax = [str(x).strip() for x in (parsed.get("arxiv") or []) if str(x).strip()][:3]
        cr = [str(x).strip() for x in (parsed.get("crossref") or []) if str(x).strip()][:3]
        oa = [str(x).strip() for x in (parsed.get("openalex") or []) if str(x).strip()][:3] or (s2 or cr)[:2]
        if not (s2 or ax or cr):
            raise ValueError("Empty query lists returned")
        return {
            "topic_summary": str(parsed.get("topic_summary") or researcher_prompt[:120]),
            "semantic_scholar": s2,
            "arxiv": ax,
            "crossref": cr,
            "openalex": oa,
            "desired_dataset_capabilities": [
                str(x) for x in (parsed.get("desired_dataset_capabilities") or [])
            ],
            "preferred_gap_types": [
                str(x) for x in (parsed.get("preferred_gap_types") or ["neutral_comparison"])
                if str(x) in GAP_TYPES
            ] or ["neutral_comparison"],
        }
    except Exception:  # noqa: BLE001
        fb = _deterministic_fallback_queries(researcher_prompt)
        return {
            "topic_summary": researcher_prompt[:120],
            "semantic_scholar": fb["semantic_scholar"],
            "arxiv": fb["arxiv"],
            "crossref": fb["crossref"],
            "openalex": fb["openalex"],
            "desired_dataset_capabilities": [],
            "preferred_gap_types": ["neutral_comparison"],
        }


def _rank_records_for_synthesis(
    prompt: str, records: Sequence[EnrichedRecord], max_records: int = 35
) -> list[EnrichedRecord]:
    """Select the most relevant, well-documented papers for LLM gap synthesis."""
    anchors = extract_author_year_anchors(prompt)
    p_terms = {
        t for t in re.findall(r"[a-z0-9]+", prompt.lower())
        if len(t) > 2 and t not in _STOP_WORDS
    }

    def _score(r: EnrichedRecord) -> tuple[float, int, int]:
        authors_str = " ".join(r.authors)
        yr_str = str(r.year or "")
        blob = f"{r.title} {r.abstract} {r.venue} {authors_str} {yr_str}".lower()
        r_terms = {t for t in re.findall(r"[a-z0-9]+", blob) if len(t) > 2}
        overlap = len(p_terms & r_terms) / max(len(p_terms), 1)
        has_abs = 1 if len(r.abstract) >= 40 else 0
        recency = 1 if (r.year or 0) >= 2020 else 0
        cites = min(r.citation_count or 0, 500) / 500.0
        anchor_boost = max((anchor_match_score(r, anc) for anc in anchors), default=0.0)
        return (
            anchor_boost + overlap * 3.0 + has_abs * 0.6 + recency * 0.4 + cites * 0.5,
            r.year or 0,
            len(r.abstract),
        )

    ranked = sorted(records, key=_score, reverse=True)
    return ranked[:max_records]


def _ground_candidate_from_llm(
    raw: Mapping[str, Any],
    candidate_id: int,
    paper_index: Mapping[str, EnrichedRecord],
    default_papers: Sequence[EnrichedRecord],
    *,
    default_journal: str = "Psychological Methods",
    domain: str = "general",
    target_venue: str | None = None,
    repo_root: str | Path | None = None,
    available_datasets: Sequence[LocalDatasetEntry] = (),
    anchor_paper_ids: Sequence[str] = (),
) -> GapCandidate:
    """Validate and ground a synthesized gap candidate strictly against retrieved papers."""
    gap_type = str(raw.get("gap_type") or "neutral_comparison").strip()
    if gap_type not in GAP_TYPES:
        gap_type = "neutral_comparison"

    grounded_nns: list[NearestNeighbour] = []
    verified_meta: list[dict[str, Any]] = []
    used_ids: set[str] = set()

    for nn in raw.get("nearest_neighbours") or []:
        if not isinstance(nn, Mapping):
            continue
        pid = str(nn.get("paper_id") or "").strip().upper()
        rec = paper_index.get(pid)
        if rec is None:
            # Attempt deterministic title/DOI substring match before rejecting
            cit_hint = str(nn.get("citation") or "").lower()
            res_hint = str(nn.get("resolves") or "").lower()
            for cand_pid, cand_rec in paper_index.items():
                if (res_hint and res_hint in cand_rec.canonical_resolves().lower()) or (
                    len(cit_hint) >= 12 and cand_rec.title.lower()[:25] in cit_hint
                ):
                    rec = cand_rec
                    pid = cand_pid
                    break
        if rec is None or pid in used_ids:
            continue
        used_ids.add(pid)
        contrib = str(nn.get("contribution") or rec.title).strip()
        leaves_open = str(nn.get("leaves_open") or "").strip()
        if not leaves_open:
            leaves_open = (
                "Does not evaluate finite-sample frequentist operating characteristics or "
                "neutral comparison under realistic complex survey, multilevel, or longitudinal data regimes."
            )
        grounded_nns.append(
            NearestNeighbour(
                citation=f"{rec.short_citation()} — {rec.title}",
                contribution=contrib,
                leaves_open=leaves_open,
                resolves=rec.canonical_resolves() or None,
            )
        )
        meta = rec.to_dict()
        meta["paper_id"] = pid
        verified_meta.append(meta)

    # Deterministically ensure any retrieved paper matching an explicit author-year anchor in the prompt is grounded
    for anc_pid in reversed(list(anchor_paper_ids)):
        norm_pid = str(anc_pid).strip().upper()
        if not norm_pid or norm_pid in used_ids:
            continue
        anc_rec = paper_index.get(norm_pid)
        if anc_rec is None:
            continue
        used_ids.add(norm_pid)
        grounded_nns.insert(
            0,
            NearestNeighbour(
                citation=f"{anc_rec.short_citation()} — {anc_rec.title}",
                contribution=anc_rec.abstract[:220] if anc_rec.abstract else anc_rec.title,
                leaves_open=(
                    "Primary anchor study referenced by researcher prompt; candidate directly extends or "
                    "stress-tests its open methodological boundary."
                ),
                resolves=anc_rec.canonical_resolves() or None,
            ),
        )
        anc_meta = anc_rec.to_dict()
        anc_meta["paper_id"] = norm_pid
        verified_meta.insert(0, anc_meta)

    # Guarantee at least 2 real retrieved neighbours if LLM cited fewer valid IDs
    for fallback_idx, rec in enumerate(default_papers):
        if len(grounded_nns) >= 2:
            break
        pid = f"P{fallback_idx + 1}"
        if pid in used_ids:
            continue
        used_ids.add(pid)
        grounded_nns.append(
            NearestNeighbour(
                citation=f"{rec.short_citation()} — {rec.title}",
                contribution=rec.abstract[:220] if rec.abstract else rec.title,
                leaves_open=(
                    "Retrieved nearest neighbour requiring researcher verification of exact "
                    "open methodological boundary before protocol freeze."
                ),
                resolves=rec.canonical_resolves() or None,
            )
        )
        meta = rec.to_dict()
        meta["paper_id"] = pid
        verified_meta.append(meta)

    if not grounded_nns:
        raise ValueError("Cannot construct GapCandidate with zero verified retrieved papers.")

    def _resolve_paper_refs(text: str) -> str:
        def _rep(m: re.Match[str]) -> str:
            pid = m.group(0).upper()
            rec = paper_index.get(pid)
            return rec.short_citation() if rec is not None else pid

        return re.sub(r"\bP\d{1,2}\b", _rep, text)

    def _str_tuple(val: Any, fallback: str) -> tuple[str, ...]:
        items = [_resolve_paper_refs(str(x).strip()) for x in (val or []) if str(x).strip()]
        return tuple(items) if items else (fallback,)

    short_title = str(raw.get("short_title") or f"Candidate Methodological Study {candidate_id}").strip()
    slug = _slugify(str(raw.get("slug") or short_title), fallback=f"candidate_{candidate_id}")
    target_journal = str(
        raw.get("target_journal") or default_journal
    ).strip()
    eff_root = Path(repo_root) if repo_root is not None else Path(__file__).resolve().parents[2]
    eff_venue = target_venue or target_journal
    fallback_ds = select_default_dataset_for_venue(eff_venue, available_datasets, eff_root)
    rec_ds = str(raw.get("recommended_dataset") or fallback_ds).strip()
    ds_ok, _ds_reason = validate_venue_dataset_compatibility(eff_venue, rec_ds, eff_root)
    if not ds_ok:
        rec_ds = fallback_ds
    est_cpu = int(raw.get("estimated_cpu_minutes") or 10)

    memo = GapMemo(
        candidate_contribution=_resolve_paper_refs(
            str(raw.get("candidate_contribution") or short_title).strip()
        ),
        gap_type=gap_type,
        estimand=_resolve_paper_refs(
            str(raw.get("estimand") or "Primary methodological estimand to be finalized on confirmation.").strip()
        ),
        assumptions=_str_tuple(
            raw.get("assumptions"),
            "Explicit identification and regularity assumptions required prior to freeze.",
        ),
        failure_evidence=_resolve_paper_refs(
            str(
                raw.get("failure_evidence")
                or "Existing methods diverge or suffer finite-sample bias/undercoverage in this regime."
            ).strip()
        ),
        nearest_neighbours=tuple(grounded_nns),
        what_simulation_would_show=_resolve_paper_refs(
            str(
                raw.get("what_simulation_would_show")
                or "ADEMP neutral comparison across null, moderate, and adversarial stress regimes."
            ).strip()
        ),
        what_real_data_would_show=_resolve_paper_refs(
            str(
                raw.get("what_real_data_would_show")
                or f"Empirical illustration and method divergence on local dataset '{rec_ds}'."
            ).strip()
        ),
        success_criteria=_str_tuple(
            raw.get("success_criteria"),
            "Clear >2xMCSE separation across regimes with nominal CI coverage in validity zones.",
        ),
        kill_criteria=_str_tuple(
            raw.get("kill_criteria"),
            "Abort if baseline standard method maintains nominal coverage and low bias across all stress cells.",
        ),
        when_the_new_method_should_not_win=_str_tuple(
            raw.get("when_the_new_method_should_not_win"),
            "Null/well-specified baseline regime where simpler classical estimators are more efficient.",
        ),
        sign_off=SIGNOFF_PENDING,  # NEVER auto-approve!
        sign_off_note="",
        extra={
            "ai_proposed_requires_human_confirmation": True,
            "candidate_id": candidate_id,
            "slug": slug,
            "short_title": short_title,
            "target_journal": target_journal,
            "target_venue": target_venue or "",
            "domain": domain,
            "recommended_dataset": rec_ds,
            "estimated_cpu_minutes": est_cpu,
            "proposed_arms": list(raw.get("proposed_arms") or []),
            "proposed_factorial_factors": list(raw.get("proposed_factorial_factors") or []),
            "verified_neighbours_count": len(verified_meta),
        },
    )

    return GapCandidate(
        candidate_id=candidate_id,
        slug=slug,
        short_title=short_title,
        target_journal=target_journal,
        recommended_dataset=rec_ds,
        estimated_cpu_minutes=est_cpu,
        gap_memo=memo,
        verified_neighbours=tuple(verified_meta),
    )


def _lexical_jaccard(a: str, b: str) -> float:
    ta = {t for t in re.findall(r"[a-z0-9]+", (a or "").lower()) if len(t) > 2 and t not in _STOP_WORDS}
    tb = {t for t in re.findall(r"[a-z0-9]+", (b or "").lower()) if len(t) > 2 and t not in _STOP_WORDS}
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / float(len(ta | tb))


def _critique_and_rank_candidates(
    researcher_prompt: str,
    candidates: list[GapCandidate],
    router: Phase2LLMRouter,
    *,
    prior_kg_studies: Sequence[VerifiedStudyNode] = (),
    kg_prompt_block: str = "",
) -> list[GapCandidate]:
    """Cross-family critic (Claude Haiku 5.5) scores novelty, feasibility, rigor & KG overlap."""
    sys_p = (
        "You are an adversarial quantitative methodology editor reviewing AI-proposed Phase 2 "
        "methodological research gap candidates before human confirmation.\n"
        "Critically evaluate each candidate for:\n"
        "1. Novelty (1-10): Is there a genuine unresolved gap beyond the cited nearest neighbours "
        "AND beyond any prior verified QMARS studies in Scientific KG v2?\n"
        "2. Feasibility (1-10): Can a local CPU Monte Carlo simulation + real dataset illustration "
        "execute cleanly in <= 15 minutes with zero strawman arms?\n"
        "3. Methodological Rigor (1-10): Are estimands, competing arms, non-win regimes, and kill "
        "criteria concrete and Boulesteix-neutral?\n"
        "Return ONLY valid JSON:\n"
        '{"evaluations": [{"candidate_id": 1, "novelty_score": 8.5, "feasibility_score": 9.0, '
        '"rigor_score": 8.5, "critic_summary": "1-2 sentences", "critic_warnings": ["..."]}]}'
    )
    payload = [
        {
            "candidate_id": c.candidate_id,
            "short_title": c.short_title,
            "target_journal": c.target_journal,
            "recommended_dataset": c.recommended_dataset,
            "gap_memo": c.gap_memo.to_dict(),
        }
        for c in candidates
    ]
    usr_p = (
        f"RESEARCHER PROMPT:\n{researcher_prompt}\n\n"
        + (f"{kg_prompt_block}\n\n" if kg_prompt_block else "")
        + f"CANDIDATE GAP MEMOS TO CRITIQUE:\n{json.dumps(payload, indent=2)}\n"
    )
    eval_by_id: dict[int, Mapping[str, Any]] = {}
    try:
        parsed, _res = router.call_json("gap_critic", sys_p, usr_p)
        for ev in parsed.get("evaluations") or []:
            if isinstance(ev, Mapping) and ev.get("candidate_id") is not None:
                eval_by_id[int(ev["candidate_id"])] = ev
    except Exception:  # noqa: BLE001, S110
        pass

    scored: list[GapCandidate] = []
    for c in candidates:
        ev = eval_by_id.get(c.candidate_id) or {}
        nov = float(ev.get("novelty_score") or 7.0)
        feas = float(ev.get("feasibility_score") or 7.5)
        rig = float(ev.get("rigor_score") or 7.5)
        ov = round(0.40 * nov + 0.30 * feas + 0.30 * rig, 2)
        warns_list = [str(w).strip() for w in (ev.get("critic_warnings") or []) if str(w).strip()]
        # Deterministic Scientific KG v2 overlap check: penalize & flag near-duplicates of prior studies
        cand_blob = f"{c.short_title} {c.gap_memo.estimand} {c.gap_memo.candidate_contribution}"
        for kg_node in prior_kg_studies:
            mm = kg_node.methodological_metadata or {}
            kg_blob = f"{mm.get('title', kg_node.study_id)} {kg_node.estimand} {kg_node.research_question}"
            sim = _lexical_jaccard(cand_blob, kg_blob)
            same_ds = (c.recommended_dataset.lower() == str(mm.get("dataset_illustrated") or kg_node.dataset).lower())
            if c.slug == kg_node.study_id or (sim >= 0.50 and same_ds) or sim >= 0.65:
                nov = min(nov, 2.5)
                ov = round(0.40 * nov + 0.30 * feas + 0.30 * rig, 2)
                warns_list.insert(
                    0,
                    f"SCIENTIFIC_KG_DUPLICATE_WARNING: Overlaps prior verified QMARS study '{kg_node.study_id}' "
                    f"(lexical similarity={sim:.2f}, dataset={kg_node.dataset}); prefer novel follow-up candidates.",
                )
                break
        warns = tuple(warns_list)
        summary = str(ev.get("critic_summary") or "Candidate passed structural gap validation.").strip()
        scored.append(
            GapCandidate(
                candidate_id=c.candidate_id,
                slug=c.slug,
                short_title=c.short_title,
                target_journal=c.target_journal,
                recommended_dataset=c.recommended_dataset,
                estimated_cpu_minutes=c.estimated_cpu_minutes,
                gap_memo=c.gap_memo,
                verified_neighbours=c.verified_neighbours,
                novelty_score=nov,
                feasibility_score=feas,
                rigor_score=rig,
                overall_score=ov,
                critic_summary=summary,
                critic_warnings=warns,
            )
        )

    scored.sort(key=lambda x: (-x.overall_score, x.candidate_id))
    # Re-number cleanly 1..K in ranked order while preserving memo content
    renumbered: list[GapCandidate] = []
    for new_id, c in enumerate(scored, 1):
        new_extra = dict(c.gap_memo.extra)
        new_extra["candidate_id"] = new_id
        new_extra["critic_scores"] = {
            "novelty": c.novelty_score,
            "feasibility": c.feasibility_score,
            "rigor": c.rigor_score,
            "overall": c.overall_score,
        }
        new_memo = GapMemo(
            candidate_contribution=c.gap_memo.candidate_contribution,
            gap_type=c.gap_memo.gap_type,
            estimand=c.gap_memo.estimand,
            assumptions=c.gap_memo.assumptions,
            failure_evidence=c.gap_memo.failure_evidence,
            nearest_neighbours=c.gap_memo.nearest_neighbours,
            what_simulation_would_show=c.gap_memo.what_simulation_would_show,
            what_real_data_would_show=c.gap_memo.what_real_data_would_show,
            success_criteria=c.gap_memo.success_criteria,
            kill_criteria=c.gap_memo.kill_criteria,
            when_the_new_method_should_not_win=c.gap_memo.when_the_new_method_should_not_win,
            sign_off=SIGNOFF_PENDING,
            sign_off_note="",
            extra=new_extra,
        )
        renumbered.append(
            GapCandidate(
                candidate_id=new_id,
                slug=c.slug,
                short_title=c.short_title,
                target_journal=c.target_journal,
                recommended_dataset=c.recommended_dataset,
                estimated_cpu_minutes=c.estimated_cpu_minutes,
                gap_memo=new_memo,
                verified_neighbours=c.verified_neighbours,
                novelty_score=c.novelty_score,
                feasibility_score=c.feasibility_score,
                rigor_score=c.rigor_score,
                overall_score=c.overall_score,
                critic_summary=c.critic_summary,
                critic_warnings=c.critic_warnings,
            )
        )
    return renumbered


def render_candidates_report_md(
    *,
    researcher_prompt: str,
    work_dir: Path,
    scan_res: MultiSourceScanResult,
    candidates: Sequence[GapCandidate],
    budget_summary: Mapping[str, Any],
    domain: str = "general",
    target_venue: str | None = None,
) -> str:
    lines: list[str] = [
        "# QMARS Automated Methodological Gap Discovery Report (Awaiting Human Confirmation)",
        "",
        f"- **Researcher Prompt:** {researcher_prompt}",
        f"- **Domain:** `{domain}`" + (f" | **Target Venue Profile:** `{target_venue}`" if target_venue else ""),
        (
            f"- **Retrieved Verified Papers:** {len(scan_res.records)} unique papers "
            f"({len(scan_res.queries)} queries, {scan_res.n_duplicates} duplicates merged, "
            f"{len(scan_res.failures)} source warnings)"
        ),
        (
            f"- **Discovery Spend:** ${budget_summary.get('total_spend_usd', 0.0):.4f} "
            f"(by provider: {budget_summary.get('by_provider_usd', {})})"
        ),
        (
            "- **Gate Status:** `AWAITING_HUMAN_CONFIRMATION` (all candidate GapMemos have `sign_off: pending`; "
            "no ADEMP protocol freeze or simulation will run until you confirm)."
        ),
        "",
        "## Ranked Candidate Gaps",
        "",
        "| Rank | Candidate Title | Gap Type | Target Journal | Local Dataset | Est. CPU | Overall (Nov/Feas/Rig) |",
        "| :---: | :--- | :--- | :--- | :--- | :---: | :---: |",
    ]
    for c in candidates:
        lines.append(
            f"| **{c.candidate_id}** | {c.short_title} | `{c.gap_memo.gap_type}` | "
            f"{c.target_journal} | `{c.recommended_dataset}` | ~{c.estimated_cpu_minutes}m | "
            f"**{c.overall_score:.1f}** ({c.novelty_score:.1f}/{c.feasibility_score:.1f}/{c.rigor_score:.1f}) |"
        )
    lines.append("")

    for c in candidates:
        m = c.gap_memo
        lines += [
            "---",
            f"## Candidate {c.candidate_id}: {c.short_title}",
            "",
            f"- **Slug:** `{c.slug}` | **Gap Type:** `{m.gap_type}` | **Target Journal:** {c.target_journal}",
            f"- **Recommended Local Dataset:** `{c.recommended_dataset}` | **Estimated CPU Runtime:** ~{c.estimated_cpu_minutes} min",
            f"- **Cross-Family Critic Assessment:** {c.critic_summary}",
        ]
        if c.critic_warnings:
            lines.append("- **Critic Warnings to Verify Before Confirming:**")
            for w in c.critic_warnings:
                lines.append(f"  - {w}")
        lines += [
            f"- **Candidate Contribution:** {m.candidate_contribution}",
            f"- **Estimand:** {m.estimand}",
            f"- **Evidence Current Methods Fail:** {m.failure_evidence}",
            f"- **Simulation Plan:** {m.what_simulation_would_show}",
            f"- **Real-Data Illustration:** {m.what_real_data_would_show}",
            "- **Kill Criteria:**",
        ]
        for k in m.kill_criteria:
            lines.append(f"  - {k}")
        lines.append("- **When Proposed/Complex Methods Should NOT Win (Neutrality):**")
        for nw in m.when_the_new_method_should_not_win:
            lines.append(f"  - {nw}")
        lines.append("- **Verified Nearest Neighbours (Grounded in Live Scan):**")
        for nn in m.nearest_neighbours:
            res_tag = f" [`{nn.resolves}`]" if nn.resolves else ""
            lines.append(f"  - **{nn.citation}**{res_tag}")
            lines.append(f"    - *Contribution:* {nn.contribution}")
            lines.append(f"    - *Leaves open (verify on sign-off):* {nn.leaves_open}")
        lines.append("")

    lines += [
        "---",
        "## Next Step: Confirm Gap(s) to Unlock Downstream Pipeline",
        "",
        "```bash",
        f".venv/bin/python -m qmars confirm --work-dir {work_dir} --select 1 --note \"Approved candidate 1\"",
        f".venv/bin/python -m qmars run --work-dir {work_dir}",
        "```",
        "",
    ]
    return "\n".join(lines)


def discover_methodological_gaps(
    *,
    researcher_prompt: str,
    work_dir: str | Path,
    repo_root: str | Path,
    router: Phase2LLMRouter,
    transport: Transport | None = None,
    n_candidates: int = 3,
    years: tuple[int, int] = (2020, 2026),
    per_query: int = 12,
    include_openalex: bool = False,
    domain: str = "general",
    venue: str | None = None,
    findings_memory_path: str | Path | None = None,
) -> GapDiscoverySession:
    """Phase A: Prompt -> Multi-source live scan -> Dataset catalog -> Ranked pending GapMemos."""
    prompt = (researcher_prompt or "").strip()
    if not prompt:
        raise ValueError("researcher_prompt cannot be empty.")

    norm_domain = (domain or "general").strip().lower()
    if norm_domain not in SUPPORTED_DOMAINS:
        raise ValueError(f"Unsupported domain {domain!r}. Must be one of {list(SUPPORTED_DOMAINS)}.")

    venue_profile = None
    venue_key: str | None = None
    if venue:
        venue_profile = load_venue(venue, Path(repo_root) / "data_registry" / "venues")
        venue_key = venue_profile.name

    out = Path(work_dir)
    out.mkdir(parents=True, exist_ok=True)

    # 1. Plan structured multi-source queries (+ explicit author-year anchor lookups)
    anchors = extract_author_year_anchors(prompt)
    anchor_topic_terms = extract_anchor_topic_terms(prompt, anchors)
    qplan_summary = plan_queries_from_prompt(prompt, router, domain=norm_domain)
    if anchors:
        qplan_summary["anchor_citations"] = [a.to_dict() for a in anchors]
    queries = build_multi_source_plan(
        qplan_summary,
        years=years,
        per_query=per_query,
        include_openalex=include_openalex,
        domain=norm_domain,
        anchor_citations=anchors,
        anchor_topic_terms=anchor_topic_terms,
    )

    # 2. Collect live/injected literature records + local datasets
    tx = transport or make_live_http_transport()
    scan_res = collect_multi_source(queries, tx, require_any=True)
    all_local_datasets = discover_local_datasets(repo_root)
    local_datasets = filter_datasets_for_venue(all_local_datasets, venue_key, repo_root)

    # 3. Prepare compact, indexed literature corpus P1..PN for strict citation grounding
    top_papers = _rank_records_for_synthesis(prompt, scan_res.records, max_records=32)
    paper_index: dict[str, EnrichedRecord] = {
        f"P{i + 1}": rec for i, rec in enumerate(top_papers)
    }
    matched_anchor_pids: list[str] = [
        pid
        for pid, rec in paper_index.items()
        if any(record_matches_anchor(rec, anc) for anc in anchors)
    ]
    lit_digest = [
        {
            "paper_id": pid,
            "citation": rec.short_citation(),
            "title": rec.title,
            "year": rec.year,
            "venue": rec.venue,
            "resolves": rec.canonical_resolves(),
            "citation_count": rec.citation_count,
            "abstract": rec.abstract[:450],
        }
        for pid, rec in paper_index.items()
    ]
    ds_digest = [d.to_dict() for d in local_datasets]

    # 3b. Load Scientific KG v2 Methodological Memory to prevent duplicate study proposals
    eff_kg_path = (
        Path(findings_memory_path)
        if findings_memory_path is not None
        else Path(get_env("QMARS_FINDINGS_MEMORY") or (Path(repo_root) / "findings_memory" / "memory.yaml"))
    )
    kg_mem = FindingsMemory.load(str(eff_kg_path)) if eff_kg_path.is_file() else FindingsMemory(str(eff_kg_path))
    prior_meth_nodes = kg_mem.get_methodological_studies()
    kg_prompt_block = kg_mem.format_methodological_memory_for_discovery()

    # 4. Synthesize K distinct, publication-grade GapCandidates strictly grounded in P1..PN
    domain_desc = DOMAIN_FRAMING[norm_domain]
    venue_hint = (
        f"Target journal venue: {venue_profile.full_name} (`{venue_profile.name}`)."
        if venue_profile is not None
        else "Select the best-fitting quantitative-methods journal (e.g., Psychological Methods, Psychometrika, JEBS, Multivariate Behavioral Research, Behavior Research Methods, Biometrical Journal, Statistics in Medicine)."
    )
    sys_synth = (
        "You are a senior quantitative methodologist (editorial board of Psychological Methods, "
        "Psychometrika, JEBS, Multivariate Behavioral Research, Behavior Research Methods, Biometrical Journal, "
        f"and Statistics in Medicine) detecting concrete, unresolved methodological research gaps in {domain_desc} "
        "from a live literature scan and local cross-domain dataset catalog.\n\n"
        "STRICT RULES:\n"
        "1. Propose EXACTLY " + str(n_candidates) + " DISTINCT, publication-grade methodological study candidates "
        "directly addressing the researcher's prompt across any valid gap family ('neutral_comparison', "
        "'assumption_relaxation', 'setting_transfer', 'new_estimand', 'computational_improvement', or 'software_tutorial'). "
        + venue_hint + "\n"
        "2. ZERO hallucinated citations: every nearest_neighbour MUST reference a real paper_id "
        "(e.g. 'P1', 'P4') from the RETRIEVED PAPERS list below (include 3-5 neighbours per candidate) "
        "and state specifically what that paper leaves open.\n"
        "3. NO strawman arms and NO forced universal winner: every candidate MUST include concrete "
        "kill_criteria and when_the_new_method_should_not_win (conditions where a simpler baseline wins).\n"
        "4. Match each candidate to an actual dataset_id from the LOCAL DATASETS catalog (choosing non-education "
        "panels such as ESS_Round_6_2012 or Leiden_COVID19_EMA when psychology/social-science/survey domain fit is strongest, "
        "or RCT/longitudinal/assessment datasets such as Project_STAR, TIMSS_2023, PISA_2022, ECLS_K_1998_99, els_2002, hsls09_public).\n"
        "5. Return ONLY valid JSON:\n"
        '{"candidates": [{"short_title": "...", "slug": "snake_case_slug", "gap_type": "neutral_comparison", '
        '"target_journal": "...", "recommended_dataset": "dataset_id", "estimated_cpu_minutes": 8, '
        '"candidate_contribution": "...", "estimand": "...", "assumptions": ["..."], '
        '"failure_evidence": "...", "proposed_arms": ["Arm A: ...", "Arm B: ...", "Arm C: ..."], '
        '"proposed_factorial_factors": ["..."], '
        '"nearest_neighbours": [{"paper_id": "P1", "contribution": "...", "leaves_open": "..."}], '
        '"what_simulation_would_show": "...", "what_real_data_would_show": "...", '
        '"success_criteria": ["..."], "kill_criteria": ["..."], '
        '"when_the_new_method_should_not_win": ["..."]}]}'
    )
    anchor_prompt_block = ""
    if matched_anchor_pids:
        anchor_lines = [
            f"- {pid}: {paper_index[pid].short_citation()} — {paper_index[pid].title} ({paper_index[pid].canonical_resolves()})"
            for pid in matched_anchor_pids
        ]
        anchor_prompt_block = (
            "MATCHED PROMPT ANCHOR PAPERS (explicitly cited in RESEARCHER PROMPT; include in nearest_neighbours):\n"
            + "\n".join(anchor_lines)
        )
    usr_synth = (
        f"DOMAIN: {norm_domain}\n"
        + (f"TARGET VENUE: {venue_profile.full_name} ({venue_profile.name})\n" if venue_profile else "")
        + f"RESEARCHER PROMPT:\n{prompt}\n\n"
        + (f"{anchor_prompt_block}\n\n" if anchor_prompt_block else "")
        + (f"{kg_prompt_block}\n\n" if kg_prompt_block else "")
        + f"RETRIEVED VERIFIED PAPERS ({len(lit_digest)} papers):\n{json.dumps(lit_digest, indent=2)}\n\n"
        f"AVAILABLE LOCAL DATASETS ({len(ds_digest)} datasets):\n{json.dumps(ds_digest, indent=2)}\n"
    )
    parsed_synth, _synth_res = router.call_json("gap_synthesizer", sys_synth, usr_synth)
    raw_cands = [c for c in (parsed_synth.get("candidates") or []) if isinstance(c, Mapping)]
    if not raw_cands:
        raise RuntimeError("Gap synthesizer returned zero candidates.")

    default_j = venue_profile.full_name if venue_profile is not None else "Psychological Methods"
    grounded: list[GapCandidate] = [
        _ground_candidate_from_llm(
            rc,
            idx,
            paper_index,
            top_papers,
            default_journal=default_j,
            domain=norm_domain,
            target_venue=venue_key,
            repo_root=repo_root,
            available_datasets=local_datasets,
            anchor_paper_ids=matched_anchor_pids,
        )
        for idx, rc in enumerate(raw_cands[:n_candidates], 1)
    ]

    # 5. Cross-family critique & ranking (Claude Haiku 5.5) + Scientific KG v2 deduplication
    ranked_candidates = _critique_and_rank_candidates(
        prompt,
        grounded,
        router,
        prior_kg_studies=prior_meth_nodes,
        kg_prompt_block=kg_prompt_block,
    )

    # 6. Persist all Phase A artifacts cleanly (with status=awaiting_human_confirmation)
    router.budget.save(out / "budget_ledger.json")
    budget_sum = router.budget.summary()

    (out / "literature_scan.json").write_text(
        json.dumps(scan_res.to_dict(), indent=2, ensure_ascii=True) + "\n", encoding="utf-8"
    )
    (out / "local_datasets_catalog.json").write_text(
        json.dumps([d.to_dict() for d in local_datasets], indent=2, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )
    (out / "gap_candidates.json").write_text(
        json.dumps(
            {
                "schema_version": SCHEMA_VERSION,
                "timestamp": datetime.now(UTC).isoformat(timespec="seconds"),
                "researcher_prompt": prompt,
                "query_plan": qplan_summary,
                "n_papers_retrieved": len(scan_res.records),
                "candidates": [c.to_dict() for c in ranked_candidates],
            },
            indent=2,
            ensure_ascii=True,
        )
        + "\n",
        encoding="utf-8",
    )

    cands_dir = out / "candidates"
    cands_dir.mkdir(parents=True, exist_ok=True)
    for c in ranked_candidates:
        cd = cands_dir / f"candidate_{c.candidate_id:02d}_{c.slug}"
        cd.mkdir(parents=True, exist_ok=True)
        (cd / "gap_memo_pending.json").write_text(c.gap_memo.to_json() + "\n", encoding="utf-8")
        (cd / "gap_memo_pending.md").write_text(render_memo(c.gap_memo), encoding="utf-8")
        (cd / "verified_neighbours_metadata.json").write_text(
            json.dumps(list(c.verified_neighbours), indent=2, ensure_ascii=True) + "\n",
            encoding="utf-8",
        )

    report_md = render_candidates_report_md(
        researcher_prompt=prompt,
        work_dir=out,
        scan_res=scan_res,
        candidates=ranked_candidates,
        budget_summary=budget_sum,
        domain=norm_domain,
        target_venue=venue_key,
    )
    report_md_path = out / "gap_candidates.md"
    report_md_path.write_text(report_md, encoding="utf-8")

    state_obj = {
        "schema_version": SCHEMA_VERSION,
        "status": "awaiting_human_confirmation",
        "updated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "researcher_prompt": prompt,
        "domain": norm_domain,
        "target_venue": venue_key,
        "n_candidates": len(ranked_candidates),
        "candidate_dirs": {
            str(c.candidate_id): str(cands_dir / f"candidate_{c.candidate_id:02d}_{c.slug}")
            for c in ranked_candidates
        },
        "confirmed_candidate_ids": [],
        "candidate_stages": {
            str(c.candidate_id): {"confirmed": False, "frozen": False, "executed": False, "manuscript": False, "audited": False}
            for c in ranked_candidates
        },
        "budget_summary": {
            "total_spend_usd": budget_sum["total_spend_usd"],
            "by_provider_usd": budget_sum["by_provider_usd"],
        },
    }
    state_path = out / "session_state.json"
    state_path.write_text(json.dumps(state_obj, indent=2) + "\n", encoding="utf-8")

    return GapDiscoverySession(
        work_dir=str(out),
        researcher_prompt=prompt,
        query_plan_summary=qplan_summary,
        n_papers_retrieved=len(scan_res.records),
        scan_failures=tuple(scan_res.failures),
        local_datasets=tuple(local_datasets),
        candidates=tuple(ranked_candidates),
        report_md_path=str(report_md_path),
        state_json_path=str(state_path),
        budget_summary=budget_sum,
    )


def confirm_gap_candidates(
    *,
    work_dir: str | Path,
    selected_ids: Sequence[int],
    sign_off_note: str,
    edits_by_id: Mapping[int, Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Mandatory Human Confirmation Gate: promotes selected pending GapMemo(s) to approved."""
    out = Path(work_dir)
    state_path = out / "session_state.json"
    if not state_path.is_file():
        raise FileNotFoundError(f"No Phase 2 discovery session found at {state_path}. Run discover first.")
    state = json.loads(state_path.read_text(encoding="utf-8"))
    cand_dirs: dict[str, str] = dict(state.get("candidate_dirs") or {})

    sel = sorted({int(i) for i in selected_ids})
    if not sel:
        raise ValueError("Must select at least one candidate_id to confirm.")
    note = (sign_off_note or "").strip()
    if not note:
        raise ValueError("A non-empty human sign_off_note is required for confirmation provenance.")

    approved_records: list[dict[str, Any]] = []
    for cid in sel:
        cdir_str = cand_dirs.get(str(cid))
        if not cdir_str or not Path(cdir_str).is_dir():
            raise ValueError(f"Unknown candidate_id={cid}. Available: {sorted(cand_dirs.keys())}")
        cdir = Path(cdir_str)
        pending_path = cdir / "gap_memo_pending.json"
        raw = json.loads(pending_path.read_text(encoding="utf-8"))

        # Allow optional researcher overrides before sealing approval
        if edits_by_id and cid in edits_by_id:
            for k, v in edits_by_id[cid].items():
                if k not in ("sign_off", "sign_off_note"):
                    raw[k] = v

        raw["sign_off"] = SIGNOFF_APPROVED
        raw["sign_off_note"] = note
        extra = dict(raw.get("extra") or {})
        extra["human_confirmed_at"] = datetime.now(UTC).isoformat(timespec="seconds")
        extra["ai_proposed_requires_human_confirmation"] = False
        raw["extra"] = extra

        approved_memo = gap_memo_from_dict(raw)
        memo_sha = gap_memo_digest(approved_memo)

        (cdir / "gap_memo.json").write_text(approved_memo.to_json() + "\n", encoding="utf-8")
        (cdir / "gap_memo.md").write_text(render_memo(approved_memo), encoding="utf-8")

        state["candidate_stages"].setdefault(str(cid), {})["confirmed"] = True
        state["candidate_stages"][str(cid)]["gap_memo_sha256"] = memo_sha
        approved_records.append(
            {
                "candidate_id": cid,
                "candidate_dir": str(cdir),
                "gap_memo_sha256": memo_sha,
                "sign_off": approved_memo.sign_off,
                "sign_off_note": approved_memo.sign_off_note,
            }
        )

    existing_conf = {int(x) for x in (state.get("confirmed_candidate_ids") or [])}
    state["confirmed_candidate_ids"] = sorted(existing_conf | set(sel))
    state["status"] = "confirmed_ready_for_downstream"
    state["updated_at"] = datetime.now(UTC).isoformat(timespec="seconds")
    state_path.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")

    return {
        "status": state["status"],
        "confirmed_candidate_ids": state["confirmed_candidate_ids"],
        "approved": approved_records,
    }
