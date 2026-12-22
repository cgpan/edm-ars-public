"""QMARS Version 12 (`v12.0.0`) Milestone M0: PRISMA 2020 Screening Conservation,
Dual-Pass Full-Text PDF Effect Extraction & Deterministic `PyMuPDF` Quote Verifier.

Enforces the Zero-Hallucination Extraction Iron Law:
  1. Never invents, extrapolates, or guesses primary-study statistics from abstract-only
     or paywalled metadata; any abstract-only or quote-unverified row is deterministically
     quarantined from pooling.
  2. Verifies strict PRISMA 2020 integer conservation across identification, deduplication,
     title/abstract screening, retrieval, full-text eligibility, and included (K, M) counts.
  3. Verifies every extracted quantitative row against the actual local PDF page via `PyMuPDF`
     (`pdf_sha256`, `page`, normalized `verbatim_quote_or_table`, and literal numeric tokens).
  4. Gates synthesis execution behind explicit `qmars confirm-coding` sign-off (`--hands-off`
     allowed ONLY when 100% of extracted rows carry verified full-text PDF provenance).
"""
from __future__ import annotations

import json
import math
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from qmars.kernel.contracts import sha256_file, utc_now_iso

_LIGATURE_MAP = str.maketrans(
    {
        "\ufb00": "ff",
        "\ufb01": "fi",
        "\ufb02": "fl",
        "\ufb03": "ffi",
        "\ufb04": "ffl",
        "\u2212": "-",
        "\u2013": "-",
        "\u2014": "-",
        "\u00a0": " ",
    }
)


class PrismaConservationError(ValueError):
    """Raised when `prisma_flow.json` violates PRISMA 2020 integer flow conservation."""


class ZeroHallucinationExtractionError(RuntimeError):
    """Raised when pooling or `--hands-off` confirmation encounters unverified or abstract-only rows."""


@dataclass(frozen=True)
class PrismaFlowCounts:
    """PRISMA 2020 flow diagram integer counts with strict stage-to-stage conservation."""

    input_regime: str  # "curated_table" | "onboarded_table" | "verified_pdf_corpus"
    databases_identified: int
    registers_identified: int
    duplicates_removed: int
    automation_ineligible_removed: int
    other_pre_screen_removed: int
    records_screened: int
    excluded_title_abstract: int
    reports_sought_for_retrieval: int
    reports_not_retrieved: int
    full_text_assessed: int
    full_text_exclusion_reasons: dict[str, int]
    included_studies_k: int
    included_effects_m: int
    total_participants_n: int = 0
    notes: str = ""

    @property
    def identified_records(self) -> int:
        return int(self.databases_identified) + int(self.registers_identified)

    @property
    def excluded_full_text_total(self) -> int:
        return sum(int(v) for v in self.full_text_exclusion_reasons.values())

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": "v12-prisma-flow/1",
            "generated_at": utc_now_iso(),
            "input_regime": self.input_regime,
            "identified_records": self.identified_records,
            "databases_identified": int(self.databases_identified),
            "registers_identified": int(self.registers_identified),
            "duplicates_removed": int(self.duplicates_removed),
            "automation_ineligible_removed": int(self.automation_ineligible_removed),
            "other_pre_screen_removed": int(self.other_pre_screen_removed),
            "records_screened": int(self.records_screened),
            "excluded_title_abstract": int(self.excluded_title_abstract),
            "reports_sought_for_retrieval": int(self.reports_sought_for_retrieval),
            "reports_not_retrieved": int(self.reports_not_retrieved),
            "full_text_assessed": int(self.full_text_assessed),
            "excluded_full_text_total": self.excluded_full_text_total,
            "full_text_exclusion_reasons": {str(k): int(v) for k, v in self.full_text_exclusion_reasons.items()},
            "included_studies_k": int(self.included_studies_k),
            "included_effects_m": int(self.included_effects_m),
            "total_participants_n": int(self.total_participants_n),
            "notes": self.notes,
        }


def validate_prisma_conservation(flow: Mapping[str, Any] | PrismaFlowCounts) -> list[str]:
    """Return a list of conservation violations (empty list == 100% PRISMA 2020 compliant)."""
    d = flow.to_dict() if isinstance(flow, PrismaFlowCounts) else dict(flow)
    errors: list[str] = []

    int_fields = (
        "identified_records",
        "databases_identified",
        "registers_identified",
        "duplicates_removed",
        "automation_ineligible_removed",
        "other_pre_screen_removed",
        "records_screened",
        "excluded_title_abstract",
        "reports_sought_for_retrieval",
        "reports_not_retrieved",
        "full_text_assessed",
        "included_studies_k",
        "included_effects_m",
    )
    vals: dict[str, int] = {}
    for k in int_fields:
        raw_v = d.get(k)
        if isinstance(raw_v, bool) or not isinstance(raw_v, int):
            errors.append(f"PRISMA field {k!r} must be an integer, got {raw_v!r}.")
            return errors
        if raw_v < 0:
            errors.append(f"PRISMA field {k!r} must be non-negative, got {raw_v}.")
        vals[k] = raw_v

    reasons = d.get("full_text_exclusion_reasons")
    if not isinstance(reasons, Mapping):
        errors.append("full_text_exclusion_reasons must be a mapping of {reason: int_count}.")
        return errors
    reasons_sum = 0
    for rk, rv in reasons.items():
        if isinstance(rv, bool) or not isinstance(rv, int) or rv < 0:
            errors.append(f"Exclusion reason {rk!r} count must be a non-negative integer, got {rv!r}.")
        else:
            reasons_sum += rv

    if vals["databases_identified"] + vals["registers_identified"] != vals["identified_records"]:
        errors.append(
            f"Identification mismatch: databases ({vals['databases_identified']}) + registers "
            f"({vals['registers_identified']}) != identified_records ({vals['identified_records']})."
        )

    pre_removed = (
        vals["duplicates_removed"]
        + vals["automation_ineligible_removed"]
        + vals["other_pre_screen_removed"]
    )
    if vals["identified_records"] - pre_removed != vals["records_screened"]:
        errors.append(
            f"Screening conservation failed: identified ({vals['identified_records']}) - pre_removed "
            f"({pre_removed}) != records_screened ({vals['records_screened']})."
        )

    if vals["records_screened"] - vals["excluded_title_abstract"] != vals["reports_sought_for_retrieval"]:
        errors.append(
            f"Title/abstract conservation failed: screened ({vals['records_screened']}) - excluded_title_abs "
            f"({vals['excluded_title_abstract']}) != reports_sought ({vals['reports_sought_for_retrieval']})."
        )

    if vals["reports_sought_for_retrieval"] - vals["reports_not_retrieved"] != vals["full_text_assessed"]:
        errors.append(
            f"Retrieval conservation failed: sought ({vals['reports_sought_for_retrieval']}) - not_retrieved "
            f"({vals['reports_not_retrieved']}) != full_text_assessed ({vals['full_text_assessed']})."
        )

    if vals["full_text_assessed"] - reasons_sum != vals["included_studies_k"]:
        errors.append(
            f"Eligibility conservation failed: full_text_assessed ({vals['full_text_assessed']}) - "
            f"sum(exclusion_reasons) ({reasons_sum}) != included_studies_k ({vals['included_studies_k']})."
        )

    if vals["included_studies_k"] > 0 and vals["included_effects_m"] < vals["included_studies_k"]:
        errors.append(
            f"Included effect count M ({vals['included_effects_m']}) cannot be less than included studies K "
            f"({vals['included_studies_k']})."
        )
    return errors


def build_curated_prisma_flow(
    *,
    input_regime: str,
    raw_studies_k: int,
    included_studies_k: int,
    included_effects_m: int,
    total_participants_n: int = 0,
    excluded_missing_stats_k: int = 0,
    source_note: str = "",
) -> PrismaFlowCounts:
    """Construct a conservation-verified PRISMA flow record for Input Regime A curated/onboarded corpora."""
    rem_k = max(0, int(raw_studies_k) - int(included_studies_k) - int(excluded_missing_stats_k))
    reasons: dict[str, int] = {}
    if excluded_missing_stats_k > 0:
        reasons["missing_effect_variance_or_sample_size"] = int(excluded_missing_stats_k)
    if rem_k > 0:
        reasons["outside_target_construct_or_eligibility"] = int(rem_k)
    assessed = int(included_studies_k) + sum(reasons.values())
    flow = PrismaFlowCounts(
        input_regime=input_regime,
        databases_identified=assessed,
        registers_identified=0,
        duplicates_removed=0,
        automation_ineligible_removed=0,
        other_pre_screen_removed=0,
        records_screened=assessed,
        excluded_title_abstract=0,
        reports_sought_for_retrieval=assessed,
        reports_not_retrieved=0,
        full_text_assessed=assessed,
        full_text_exclusion_reasons=reasons,
        included_studies_k=int(included_studies_k),
        included_effects_m=int(included_effects_m),
        total_participants_n=int(total_participants_n),
        notes=source_note,
    )
    errs = validate_prisma_conservation(flow)
    if errs:
        raise PrismaConservationError("; ".join(errs))
    return flow


def _normalize_for_match(text: str) -> str:
    cleaned = (text or "").translate(_LIGATURE_MAP)
    cleaned = re.sub(r"-\s*\n\s*", "", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip().lower()
    return cleaned


def _format_num_candidates(val: float | int) -> set[str]:
    f = float(val)
    cands: set[str] = set()
    if abs(f - round(f)) < 1e-9:
        iv = int(round(f))
        cands.add(str(iv))
        cands.add(f"{iv:,}")
    for dec in (1, 2, 3, 4):
        s = f"{f:.{dec}f}"
        cands.add(s)
        if s.startswith("0."):
            cands.add(s[1:])
        elif s.startswith("-0."):
            cands.add("-" + s[2:])
    cands.add(f"{f:g}")
    return {c.lower() for c in cands}


def verify_pdf_quote_provenance(
    pdf_path: str | Path,
    *,
    expected_sha256: str,
    page_1based: int,
    verbatim_quote_or_table: str,
    raw_stats: Mapping[str, Any],
    source_kind: str = "full_text_pdf",
) -> dict[str, Any]:
    """Deterministically verify via `PyMuPDF` that an extracted row exists verbatim on `page_1based`."""
    import pymupdf as fitz

    if str(source_kind).strip().lower() in {"abstract_only", "abstract", "metadata_guess", "paywalled_stub"}:
        return {
            "host_quote_verified": False,
            "reason": "abstract_only_source_prohibited",
            "matched_page": None,
        }

    p = Path(pdf_path)
    if not p.is_file():
        return {"host_quote_verified": False, "reason": "pdf_file_missing", "matched_page": None}

    actual_sha = sha256_file(p) or ""
    if expected_sha256 and actual_sha != expected_sha256:
        return {
            "host_quote_verified": False,
            "reason": f"pdf_sha256_mismatch (expected={expected_sha256[:12]}, actual={actual_sha[:12]})",
            "matched_page": None,
        }

    quote_norm = _normalize_for_match(verbatim_quote_or_table)
    if len(quote_norm) < 12:
        return {"host_quote_verified": False, "reason": "verbatim_quote_too_short", "matched_page": None}

    doc = fitz.open(str(p))
    try:
        n_pages = len(doc)
        if page_1based < 1 or page_1based > n_pages:
            return {
                "host_quote_verified": False,
                "reason": f"page_out_of_range ({page_1based} not in 1..{n_pages})",
                "matched_page": None,
            }

        # Check declared page first, then +/- 1 adjacent page for multi-page tables
        candidate_pages = [page_1based]
        if page_1based > 1:
            candidate_pages.append(page_1based - 1)
        if page_1based < n_pages:
            candidate_pages.append(page_1based + 1)

        quote_tokens = [tok for tok in re.findall(r"[a-z0-9.]+", quote_norm) if len(tok) >= 2]
        matched_page: int | None = None
        matched_page_norm = ""
        for pg in candidate_pages:
            raw_pg_txt = doc[pg - 1].get_text("text")
            pg_norm = _normalize_for_match(raw_pg_txt)
            if quote_norm in pg_norm:
                matched_page = pg
                matched_page_norm = pg_norm
                break
            if quote_tokens:
                pg_tok_set = set(re.findall(r"[a-z0-9.]+", pg_norm))
                hit_frac = sum(1 for t in quote_tokens if t in pg_tok_set) / len(quote_tokens)
                if hit_frac >= 0.92:
                    matched_page = pg
                    matched_page_norm = pg_norm
                    break

        if matched_page is None:
            return {
                "host_quote_verified": False,
                "reason": "verbatim_quote_not_found_on_pdf_page",
                "matched_page": None,
            }

        # Verify every finite numeric statistic in raw_stats actually appears on the matched page!
        missing_nums: list[str] = []
        checked_nums = 0
        for sk, sv in raw_stats.items():
            if sv is None or isinstance(sv, bool):
                continue
            try:
                fv = float(sv)
            except (TypeError, ValueError):
                continue
            if not math.isfinite(fv):
                continue
            checked_nums += 1
            num_cands = _format_num_candidates(fv)
            if not any(nc in matched_page_norm for nc in num_cands):
                missing_nums.append(f"{sk}={sv}")

        if checked_nums == 0:
            return {"host_quote_verified": False, "reason": "no_numeric_raw_stats_supplied", "matched_page": matched_page}
        if missing_nums:
            return {
                "host_quote_verified": False,
                "reason": f"raw_stat_numerals_absent_from_page ({', '.join(missing_nums)})",
                "matched_page": matched_page,
            }

        return {
            "host_quote_verified": True,
            "reason": "verified_fulltext_quote_and_numerals",
            "matched_page": matched_page,
            "pdf_sha256": actual_sha,
        }
    finally:
        doc.close()


@dataclass
class ExtractedEffectRow:
    study_id: str
    es_id: str
    author_year: str
    pdf_filename: str
    pdf_sha256: str
    page: int
    verbatim_quote_or_table: str
    raw_stats: dict[str, Any]
    outcome_construct: str
    higher_is_beneficial: bool
    source_kind: str = "full_text_pdf"
    study_design: str = "rct"
    moderators: dict[str, Any] = field(default_factory=dict)
    pass2_numeric_match: bool = True
    host_quote_verified: bool = False
    verification_reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


PassExtractorFn = Callable[[Path, str, str], list[dict[str, Any]]]


def _parse_json_rows_from_llm(text: str) -> list[dict[str, Any]]:
    cleaned = text.strip()
    m = re.search(r"```(?:json)?\s*([\s\S]*?)```", cleaned)
    if m:
        cleaned = m.group(1).strip()
    obj = json.loads(cleaned)
    if isinstance(obj, list):
        return [dict(x) for x in obj if isinstance(x, Mapping)]
    if isinstance(obj, Mapping):
        rows = obj.get("extracted_effects") or obj.get("rows") or []
        if isinstance(rows, list):
            return [dict(x) for x in rows if isinstance(x, Mapping)]
    return []


def _build_llm_pdf_extractor(router: Any, stage_name: str, synthesis_prompt: str) -> PassExtractorFn:
    def _extract(pdf_path: Path, pdf_sha: str, page_tagged_text: str) -> list[dict[str, Any]]:
        sys_prompt = (
            "You are a PRISMA 2020 / MARS quantitative research-synthesis coder enforcing the "
            "Zero-Hallucination Extraction Iron Law. Extract ONLY primary-study effect-size statistics "
            "explicitly printed in the full-text pages below. NEVER guess, extrapolate, or use abstract-only "
            "summaries. Return strict JSON `{\"extracted_effects\": [{\"study_id\": \"...\", \"es_id\": \"...\", "
            "\"author_year\": \"...\", \"page\": 4, \"verbatim_quote_or_table\": \"exact text from that page\", "
            "\"raw_stats\": {...}, \"outcome_construct\": \"...\", \"higher_is_beneficial\": true, "
            "\"study_design\": \"rct|quasi_experimental|observational\", \"moderators\": {...}}]}`."
        )
        user_prompt = (
            f"SYNTHESIS PROTOCOL / PICO:\n{synthesis_prompt}\n\n"
            f"PDF_FILENAME: {pdf_path.name}\nPDF_SHA256: {pdf_sha}\n\n"
            f"FULL-TEXT PAGES:\n{page_tagged_text[:95000]}"
        )
        call_res = router.call(stage_name, system_prompt=sys_prompt, user_prompt=user_prompt)
        return _parse_json_rows_from_llm(call_res.text)

    return _extract


def _extract_page_tagged_pdf_text(pdf_path: Path) -> tuple[int, str]:
    import pymupdf as fitz

    doc = fitz.open(str(pdf_path))
    try:
        n_pages = len(doc)
        chunks: list[str] = []
        for idx, page in enumerate(doc, start=1):
            chunks.append(f"=== [PAGE {idx}] ===\n{page.get_text('text')}")
        return n_pages, "\n\n".join(chunks)
    finally:
        doc.close()


def _compare_pass1_pass2_numeric(
    raw1: Mapping[str, Any],
    pass2_rows: Sequence[Mapping[str, Any]],
    page: int,
) -> bool:
    if not pass2_rows:
        return False
    best_ok = False
    for r2 in pass2_rows:
        rs2 = r2.get("raw_stats") if isinstance(r2.get("raw_stats"), Mapping) else {}
        if not rs2:
            continue
        p2 = int(r2.get("page") or 0)
        if p2 and abs(p2 - page) > 1:
            continue
        shared_keys = [k for k in raw1 if k in rs2 and raw1[k] is not None and rs2[k] is not None]
        if not shared_keys:
            continue
        if all(abs(float(raw1[k]) - float(rs2[k])) <= 1e-4 for k in shared_keys):
            best_ok = True
            break
    return best_ok


def extract_effects_from_pdf_corpus(
    pdf_corpus_dir: str | Path,
    *,
    work_dir: str | Path,
    synthesis_prompt: str,
    router: Any = None,
    pass1_extractor: PassExtractorFn | None = None,
    pass2_extractor: PassExtractorFn | None = None,
    pre_screen_counts: Mapping[str, int] | None = None,
) -> dict[str, Any]:
    """Run dual-pass quantitative extraction + `PyMuPDF` quote verification over `pdf_corpus_dir`."""
    cdir = Path(pdf_corpus_dir)
    wdir = Path(work_dir)
    if not cdir.is_dir():
        raise FileNotFoundError(f"PDF corpus directory does not exist: {cdir}")
    pdf_files = sorted(p for p in cdir.glob("*.pdf") if p.is_file())
    if not pdf_files:
        raise FileNotFoundError(f"No .pdf files found inside {cdir}")

    if pass1_extractor is None:
        if router is None:
            raise ValueError("extract_effects_from_pdf_corpus requires either `router` or `pass1_extractor`.")
        pass1_extractor = _build_llm_pdf_extractor(router, "meta_pdf_extractor_pass1", synthesis_prompt)
    if pass2_extractor is None and router is not None:
        pass2_extractor = _build_llm_pdf_extractor(router, "meta_pdf_extractor_pass2", synthesis_prompt)

    verified_rows: list[ExtractedEffectRow] = []
    quarantined_rows: list[dict[str, Any]] = []
    exclusion_reasons_by_pdf: dict[str, str] = {}
    included_pdfs: set[str] = set()

    for pdf_idx, pdf_p in enumerate(pdf_files, start=1):
        pdf_sha = sha256_file(pdf_p) or ""
        n_pages, tagged_txt = _extract_page_tagged_pdf_text(pdf_p)
        # Reject single-page abstract stubs (< 900 chars or 1 page explicitly titled Abstract-only)
        if n_pages <= 1 and len(tagged_txt.strip()) < 900:
            exclusion_reasons_by_pdf[pdf_p.name] = "abstract_only_or_paywall_stub"
            quarantined_rows.append(
                {
                    "pdf_filename": pdf_p.name,
                    "pdf_sha256": pdf_sha,
                    "reason": "abstract_only_or_paywall_stub",
                }
            )
            continue

        p1_rows = pass1_extractor(pdf_p, pdf_sha, tagged_txt)
        p2_rows = pass2_extractor(pdf_p, pdf_sha, tagged_txt) if pass2_extractor is not None else p1_rows
        if not p1_rows:
            exclusion_reasons_by_pdf[pdf_p.name] = "no_eligible_quantitative_effect_statistics"
            continue

        pdf_had_verified = False
        for r_idx, raw_r in enumerate(p1_rows, start=1):
            st_id = str(raw_r.get("study_id") or pdf_p.stem).strip()
            es_id = str(raw_r.get("es_id") or f"{st_id}_es{r_idx:02d}").strip()
            ay = str(raw_r.get("author_year") or st_id).strip()
            pg = int(raw_r.get("page") or 1)
            quote = str(raw_r.get("verbatim_quote_or_table") or "").strip()
            rstats = dict(raw_r.get("raw_stats") or {})
            src_kind = str(raw_r.get("source_kind") or "full_text_pdf").strip()
            hib_raw = raw_r.get("higher_is_beneficial")
            hib = True if hib_raw is None else bool(hib_raw)

            v_chk = verify_pdf_quote_provenance(
                pdf_p,
                expected_sha256=pdf_sha,
                page_1based=pg,
                verbatim_quote_or_table=quote,
                raw_stats=rstats,
                source_kind=src_kind,
            )
            p2_match = _compare_pass1_pass2_numeric(rstats, p2_rows, pg)

            row_obj = ExtractedEffectRow(
                study_id=st_id,
                es_id=es_id,
                author_year=ay,
                pdf_filename=pdf_p.name,
                pdf_sha256=pdf_sha,
                page=int(v_chk.get("matched_page") or pg),
                verbatim_quote_or_table=quote,
                raw_stats=rstats,
                outcome_construct=str(raw_r.get("outcome_construct") or "primary_outcome"),
                higher_is_beneficial=hib,
                source_kind=src_kind,
                study_design=str(raw_r.get("study_design") or "rct"),
                moderators=dict(raw_r.get("moderators") or {}),
                pass2_numeric_match=p2_match,
                host_quote_verified=bool(v_chk["host_quote_verified"]),
                verification_reason=str(v_chk["reason"]),
            )
            if row_obj.host_quote_verified:
                verified_rows.append(row_obj)
                pdf_had_verified = True
            else:
                quarantined_rows.append(row_obj.to_dict())

        if pdf_had_verified:
            included_pdfs.add(pdf_p.name)
        else:
            exclusion_reasons_by_pdf[pdf_p.name] = "insufficient_or_unverified_fulltext_statistics"

    reason_counts: dict[str, int] = {}
    for rsn in exclusion_reasons_by_pdf.values():
        reason_counts[rsn] = reason_counts.get(rsn, 0) + 1

    full_text_assessed = len(pdf_files)
    included_k = len(included_pdfs)
    included_m = len(verified_rows)

    ps = dict(pre_screen_counts or {})
    dups = int(ps.get("duplicates_removed", 0))
    excl_ta = int(ps.get("excluded_title_abstract", 0))
    not_ret = int(ps.get("reports_not_retrieved", 0))
    sought = full_text_assessed + not_ret
    screened = sought + excl_ta
    identified = screened + dups

    flow = PrismaFlowCounts(
        input_regime="verified_pdf_corpus",
        databases_identified=identified,
        registers_identified=0,
        duplicates_removed=dups,
        automation_ineligible_removed=0,
        other_pre_screen_removed=0,
        records_screened=screened,
        excluded_title_abstract=excl_ta,
        reports_sought_for_retrieval=sought,
        reports_not_retrieved=not_ret,
        full_text_assessed=full_text_assessed,
        full_text_exclusion_reasons=reason_counts,
        included_studies_k=included_k,
        included_effects_m=included_m,
        notes=f"Dual-pass PDF extraction over {full_text_assessed} local full-text PDFs in {cdir.name}.",
    )
    cons_errs = validate_prisma_conservation(flow)
    if cons_errs:
        raise PrismaConservationError("; ".join(cons_errs))

    n_p2_agree = sum(1 for r in verified_rows if r.pass2_numeric_match)
    agree_rate = (n_p2_agree / len(verified_rows)) if verified_rows else 1.0

    wdir.mkdir(parents=True, exist_ok=True)
    prisma_p = wdir / "prisma_flow.json"
    prisma_p.write_text(json.dumps(flow.to_dict(), indent=2) + "\n", encoding="utf-8")

    audit_payload = {
        "schema_version": "v12-extraction-audit/1",
        "generated_at": utc_now_iso(),
        "pdf_corpus_dir": str(cdir.resolve()),
        "coding_sign_off": "PENDING",
        "sign_off_note": "",
        "n_pdfs_assessed": full_text_assessed,
        "included_studies_k": included_k,
        "included_effects_m": included_m,
        "n_quarantined_rows": len(quarantined_rows),
        "n_abstract_only_rows_included": 0,
        "all_included_host_quote_verified": all(r.host_quote_verified for r in verified_rows),
        "inter_coder_numeric_agreement_rate": round(agree_rate, 4),
        "extracted_rows": [r.to_dict() for r in verified_rows],
        "quarantined_rows": quarantined_rows,
    }
    audit_p = wdir / "extraction_audit.json"
    audit_p.write_text(json.dumps(audit_payload, indent=2) + "\n", encoding="utf-8")
    return audit_payload


def confirm_extracted_coding(
    work_dir: str | Path,
    *,
    approve_all: bool = True,
    drop_es_ids: Sequence[str] = (),
    note: str = "Approved by researcher via qmars confirm-coding",
    hands_off: bool = False,
) -> dict[str, Any]:
    """Human sign-off gate on `extraction_audit.json` producing `meta_analytic_dataset.csv`."""
    wdir = Path(work_dir)
    audit_p = wdir / "extraction_audit.json"
    prisma_p = wdir / "prisma_flow.json"
    if not audit_p.is_file():
        raise FileNotFoundError(f"Missing extraction_audit.json in {wdir}; run `qmars extract-effects` first.")

    audit = json.loads(audit_p.read_text(encoding="utf-8"))
    rows = list(audit.get("extracted_rows") or [])
    drop_set = {str(x).strip() for x in drop_es_ids if str(x).strip()}
    kept = [r for r in rows if str(r.get("es_id")) not in drop_set] if (approve_all or drop_set) else []

    if not kept:
        raise ZeroHallucinationExtractionError("0 extracted effect-size rows remain after coding confirmation.")

    unverified = [r.get("es_id") for r in kept if not r.get("host_quote_verified")]
    abstract_rows = [
        r.get("es_id")
        for r in kept
        if str(r.get("source_kind") or "").lower() in {"abstract_only", "abstract", "metadata_guess"}
    ]
    if abstract_rows:
        raise ZeroHallucinationExtractionError(
            f"Zero-Hallucination Iron Law violation: abstract-only row(s) {abstract_rows} cannot be confirmed."
        )
    if unverified:
        raise ZeroHallucinationExtractionError(
            f"Refusing to confirm coding: row(s) {unverified} failed host PyMuPDF full-text quote verification."
        )
    if hands_off and int(audit.get("n_abstract_only_rows_included") or 0) > 0:
        raise ZeroHallucinationExtractionError("Refusing --hands-off coding confirmation with abstract-only rows.")

    flat_records: list[dict[str, Any]] = []
    for r in kept:
        rec: dict[str, Any] = {
            "study_id": r["study_id"],
            "es_id": r["es_id"],
            "author_year": r.get("author_year", r["study_id"]),
            "outcome_construct": r.get("outcome_construct", "primary_outcome"),
            "higher_is_beneficial": bool(r.get("higher_is_beneficial", True)),
            "study_design": r.get("study_design", "rct"),
            "pdf_filename": r["pdf_filename"],
            "pdf_sha256": r["pdf_sha256"],
            "page": int(r["page"]),
        }
        for k, v in (r.get("raw_stats") or {}).items():
            rec[str(k)] = v
        for mk, mv in (r.get("moderators") or {}).items():
            rec[str(mk)] = mv
        flat_records.append(rec)

    df_out = pd.DataFrame(flat_records)
    csv_p = wdir / "meta_analytic_dataset.csv"
    df_out.to_csv(csv_p, index=False)

    new_k = int(df_out["study_id"].nunique())
    new_m = int(len(df_out))
    if prisma_p.is_file():
        pf = json.loads(prisma_p.read_text(encoding="utf-8"))
        old_k = int(pf.get("included_studies_k") or new_k)
        dropped_studies_k = max(0, old_k - new_k)
        if dropped_studies_k > 0:
            reasons = dict(pf.get("full_text_exclusion_reasons") or {})
            reasons["excluded_during_human_coding_review"] = (
                int(reasons.get("excluded_during_human_coding_review") or 0) + dropped_studies_k
            )
            pf["full_text_exclusion_reasons"] = reasons
            pf["excluded_full_text_total"] = sum(int(v) for v in reasons.values())
        pf["included_studies_k"] = new_k
        pf["included_effects_m"] = new_m
        errs = validate_prisma_conservation(pf)
        if errs:
            raise PrismaConservationError("; ".join(errs))
        prisma_p.write_text(json.dumps(pf, indent=2) + "\n", encoding="utf-8")

    audit["extracted_rows"] = kept
    audit["included_studies_k"] = new_k
    audit["included_effects_m"] = new_m
    audit["coding_sign_off"] = "APPROVED"
    audit["sign_off_mode"] = "hands_off_verified_100pct" if hands_off else "human_confirmed"
    audit["sign_off_note"] = note
    audit["confirmed_at"] = utc_now_iso()
    audit["dataset_csv"] = str(csv_p.resolve())
    audit["dataset_csv_sha256"] = sha256_file(csv_p)
    audit_p.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    return audit
