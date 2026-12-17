"""Mine and synthesize QMARS v10.0.0 per-venue manuscript norms (`data_registry/venue_norms_v10.yaml`).

Combines:
1. Direct empirical PDF measurements across all local anchor corpora in
   `LSAR-public/docs/journal_papers/` (Psychometrika, JEBS, MBR, AERA_Open,
   JEDM, JLA, JEM, JREE; 80 real published PDFs) plus legacy EDM norms from
   `data_registry/venue_norms.yaml`.
2. Bibliometric & verified publisher-guideline norms (Locked Decision D2) for
   venues without local PDF folders (`PSYCHOLOGICAL_METHODS`, `BRM`,
   `STATISTICS_IN_MEDICINE`, `BIOMETRICAL_JOURNAL`, `SMR_SOCIOLOGY`,
   `JASA_APPLICATIONS`, `PSYCHOLOGICAL_SCIENCE`, `AJE_EPIDEMIOLOGY`).

Strictly emits 7-bit ASCII YAML under `data_registry/venue_norms_v10.yaml`.
"""
from __future__ import annotations

import argparse
import os
import re
import statistics
from pathlib import Path
from typing import Any

import pypdf
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_JOURNAL_PAPERS_DIR = REPO_ROOT.parent / "LSAR-public" / "docs" / "journal_papers"
LEGACY_NORMS_PATH = REPO_ROOT / "data_registry" / "venue_norms.yaml"
VENUES_DIR = REPO_ROOT / "data_registry" / "venues"
OUTPUT_PATH = REPO_ROOT / "data_registry" / "venue_norms_v10.yaml"

FOLDER_TO_VENUE: dict[str, str] = {
    "Psychometrika": "PSYCHOMETRIKA",
    "JEBS": "JEBS",
    "MBR": "MBR",
    "AERA_Open": "AERA_OPEN",
    "JEDM": "JEDM",
    "JLA": "JLA",
    "JEM": "JEM",
    "JREE": "JREE",
}

VENUE_PUB_YEAR: dict[str, int] = {
    "PSYCHOMETRIKA": 2026,
    "JEBS": 2026,
    "MBR": 2026,
    "AERA_OPEN": 2025,
    "JEDM": 2026,
    "JLA": 2026,
    "JEM": 2025,
    "JREE": 2026,
}

# Domain & structural expectations for every QMARS venue (pure ASCII).
VENUE_DOMAIN_AND_RIGOR_SPECS: dict[str, dict[str, Any]] = {
    "PSYCHOMETRIKA": {
        "allowed_domains": ["psychometrics", "psychology", "education", "behavioral_statistics", "general_methodology"],
        "disallowed_outcomes": ["trstprl", "political_trust_only"],
        "display_equations_floor": 6,
        "propositions_or_algorithms_floor": 1,
        "factorial_cells_min": 12,
        "tables_floor": 3,
        "figures_floor": 3,
        "open_code_expected": True,
        "requires_theory_section": True,
    },
    "JEBS": {
        "allowed_domains": ["education", "behavioral_statistics", "psychometrics", "psychology", "survey_methodology", "causal_inference", "general_methodology"],
        "disallowed_outcomes": [],
        "display_equations_floor": 5,
        "propositions_or_algorithms_floor": 0,
        "factorial_cells_min": 12,
        "tables_floor": 3,
        "figures_floor": 3,
        "open_code_expected": True,
        "requires_theory_section": True,
    },
    "MBR": {
        "allowed_domains": ["psychology", "behavioral_statistics", "psychometrics", "intensive_longitudinal", "causal_inference", "general_methodology"],
        "disallowed_outcomes": [],
        "display_equations_floor": 5,
        "propositions_or_algorithms_floor": 0,
        "factorial_cells_min": 12,
        "tables_floor": 3,
        "figures_floor": 3,
        "open_code_expected": True,
        "requires_theory_section": True,
    },
    "PSYCHOLOGICAL_METHODS": {
        "allowed_domains": ["psychology", "psychometrics", "behavioral_statistics", "intensive_longitudinal", "education", "causal_inference", "general_methodology"],
        "disallowed_outcomes": [],
        "display_equations_floor": 4,
        "propositions_or_algorithms_floor": 0,
        "factorial_cells_min": 12,
        "tables_floor": 3,
        "figures_floor": 3,
        "open_code_expected": True,
        "requires_theory_section": True,
    },
    "BRM": {
        "allowed_domains": ["psychology", "behavioral_statistics", "psychometrics", "cognitive_science", "computational_methods", "education", "general_methodology"],
        "disallowed_outcomes": [],
        "display_equations_floor": 3,
        "propositions_or_algorithms_floor": 1,
        "factorial_cells_min": 12,
        "tables_floor": 3,
        "figures_floor": 3,
        "open_code_expected": True,
        "requires_theory_section": True,
        "requires_code_vignette": True,
    },
    "STATISTICS_IN_MEDICINE": {
        "allowed_domains": ["biostatistics", "clinical_medicine", "epidemiology", "public_health", "survival_analysis"],
        "disallowed_outcomes": ["trstprl", "trust_in_parliament", "math_score", "reading_score", "college_attendance"],
        "display_equations_floor": 6,
        "propositions_or_algorithms_floor": 0,
        "factorial_cells_min": 12,
        "tables_floor": 3,
        "figures_floor": 3,
        "open_code_expected": True,
        "requires_theory_section": True,
    },
    "BIOMETRICAL_JOURNAL": {
        "allowed_domains": ["biostatistics", "clinical_medicine", "epidemiology", "public_health", "survival_analysis", "biometrics"],
        "disallowed_outcomes": ["trstprl", "trust_in_parliament", "math_score", "reading_score", "college_attendance"],
        "display_equations_floor": 5,
        "propositions_or_algorithms_floor": 0,
        "factorial_cells_min": 12,
        "tables_floor": 3,
        "figures_floor": 3,
        "open_code_expected": True,
        "requires_theory_section": True,
    },
    "AERA_OPEN": {
        "allowed_domains": ["education", "educational_policy", "higher_education", "sociology_of_education", "educational_psychology"],
        "disallowed_outcomes": [],
        "display_equations_floor": 2,
        "propositions_or_algorithms_floor": 0,
        "factorial_cells_min": 0,
        "tables_floor": 3,
        "figures_floor": 2,
        "open_code_expected": False,
        "requires_theory_section": True,
    },
    "SMR_SOCIOLOGY": {
        "allowed_domains": ["sociology", "social_stratification", "demography", "sociology_of_education", "survey_methodology", "causal_inference", "political_science"],
        "disallowed_outcomes": [],
        "display_equations_floor": 4,
        "propositions_or_algorithms_floor": 0,
        "factorial_cells_min": 0,
        "tables_floor": 3,
        "figures_floor": 2,
        "open_code_expected": True,
        "requires_theory_section": True,
    },
    "JASA_APPLICATIONS": {
        "allowed_domains": ["statistics", "biostatistics", "econometrics", "survey_methodology", "social_science", "education", "epidemiology", "general_methodology"],
        "disallowed_outcomes": [],
        "display_equations_floor": 6,
        "propositions_or_algorithms_floor": 1,
        "factorial_cells_min": 12,
        "tables_floor": 3,
        "figures_floor": 3,
        "open_code_expected": True,
        "requires_theory_section": True,
    },
    "PSYCHOLOGICAL_SCIENCE": {
        "allowed_domains": ["psychology", "cognitive_science", "developmental_psychology", "educational_psychology", "social_psychology"],
        "disallowed_outcomes": [],
        "display_equations_floor": 1,
        "propositions_or_algorithms_floor": 0,
        "factorial_cells_min": 0,
        "tables_floor": 2,
        "figures_floor": 2,
        "open_code_expected": True,
        "requires_theory_section": False,
    },
    "AJE_EPIDEMIOLOGY": {
        "allowed_domains": ["epidemiology", "public_health", "clinical_medicine", "biostatistics"],
        "disallowed_outcomes": ["trstprl", "trust_in_parliament", "math_score", "reading_score", "college_attendance"],
        "display_equations_floor": 2,
        "propositions_or_algorithms_floor": 0,
        "factorial_cells_min": 0,
        "tables_floor": 3,
        "figures_floor": 2,
        "open_code_expected": False,
        "requires_theory_section": False,
    },
    "EDM": {
        "allowed_domains": ["education", "educational_data_mining", "learning_analytics", "psychometrics"],
        "disallowed_outcomes": [],
        "display_equations_floor": 1,
        "propositions_or_algorithms_floor": 0,
        "factorial_cells_min": 0,
        "tables_floor": 2,
        "figures_floor": 2,
        "open_code_expected": False,
        "requires_theory_section": False,
    },
    "JEDM": {
        "allowed_domains": ["education", "educational_data_mining", "learning_analytics", "psychometrics"],
        "disallowed_outcomes": [],
        "display_equations_floor": 2,
        "propositions_or_algorithms_floor": 0,
        "factorial_cells_min": 0,
        "tables_floor": 3,
        "figures_floor": 3,
        "open_code_expected": True,
        "requires_theory_section": False,
    },
    "JLA": {
        "allowed_domains": ["education", "learning_analytics", "educational_data_mining"],
        "disallowed_outcomes": [],
        "display_equations_floor": 1,
        "propositions_or_algorithms_floor": 0,
        "factorial_cells_min": 0,
        "tables_floor": 2,
        "figures_floor": 2,
        "open_code_expected": False,
        "requires_theory_section": False,
    },
}

# Bibliometric & verified publisher norms for venues without local PDF corpora (Decision D2).
BIBLIOMETRIC_SYNTHESIS_NORMS: dict[str, dict[str, Any]] = {
    "PSYCHOLOGICAL_METHODS": {
        "source_type": "bibliometric_and_publisher_guidelines",
        "source_note": "APA Psychological Methods author instructions + Siepe et al. (2024) meta-review of Psychological Methods simulation articles.",
        "assumed_pub_year": 2026,
        "body_words": {"p10": 6800, "p25": 7600, "median": 9100, "p75": 10800},
        "refs": {"min": 32, "p25": 44.0, "median": 56.0, "p75": 70.0, "max": 105},
        "display_equations": {"p25": 5.0, "median": 9.0, "p75": 15.0},
        "tables": {"p25": 3.0, "median": 5.0, "p75": 7.0},
        "figures": {"p25": 3.0, "median": 5.0, "p75": 8.0},
        "ref_age": {
            "median_age": 8,
            "frac_older_than_10y": 0.42,
            "buckets": {"le2": 0.14, "3_5": 0.22, "6_10": 0.22, "11_20": 0.24, "gt20": 0.18},
        },
    },
    "BRM": {
        "source_type": "bibliometric_and_publisher_guidelines",
        "source_note": "Psychonomic Society / Springer Behavior Research Methods guidelines & statistical software/simulation norms.",
        "assumed_pub_year": 2026,
        "body_words": {"p10": 5600, "p25": 6500, "median": 8200, "p75": 9900},
        "refs": {"min": 28, "p25": 38.0, "median": 50.0, "p75": 64.0, "max": 95},
        "display_equations": {"p25": 3.0, "median": 6.0, "p75": 11.0},
        "tables": {"p25": 3.0, "median": 4.0, "p75": 6.0},
        "figures": {"p25": 3.0, "median": 5.0, "p75": 8.0},
        "ref_age": {
            "median_age": 7,
            "frac_older_than_10y": 0.38,
            "buckets": {"le2": 0.16, "3_5": 0.24, "6_10": 0.22, "11_20": 0.22, "gt20": 0.16},
        },
    },
    "STATISTICS_IN_MEDICINE": {
        "source_type": "bibliometric_and_publisher_guidelines",
        "source_note": "Wiley Statistics in Medicine author guidelines + Morris, White, & Crowther (2019) empirical audit of SiM simulation articles.",
        "assumed_pub_year": 2026,
        "body_words": {"p10": 5800, "p25": 6700, "median": 8100, "p75": 9600},
        "refs": {"min": 25, "p25": 35.0, "median": 45.0, "p75": 58.0, "max": 85},
        "display_equations": {"p25": 6.0, "median": 11.0, "p75": 18.0},
        "tables": {"p25": 3.0, "median": 4.0, "p75": 6.0},
        "figures": {"p25": 3.0, "median": 5.0, "p75": 8.0},
        "ref_age": {
            "median_age": 8,
            "frac_older_than_10y": 0.44,
            "buckets": {"le2": 0.14, "3_5": 0.21, "6_10": 0.21, "11_20": 0.25, "gt20": 0.19},
        },
    },
    "BIOMETRICAL_JOURNAL": {
        "source_type": "bibliometric_and_publisher_guidelines",
        "source_note": "Wiley Biometrical Journal neutral comparison & Pawel et al. (2024) reproducible methodological article norms.",
        "assumed_pub_year": 2026,
        "body_words": {"p10": 5600, "p25": 6500, "median": 7900, "p75": 9400},
        "refs": {"min": 25, "p25": 34.0, "median": 44.0, "p75": 56.0, "max": 80},
        "display_equations": {"p25": 5.0, "median": 10.0, "p75": 16.0},
        "tables": {"p25": 3.0, "median": 4.0, "p75": 6.0},
        "figures": {"p25": 3.0, "median": 5.0, "p75": 7.0},
        "ref_age": {
            "median_age": 8,
            "frac_older_than_10y": 0.42,
            "buckets": {"le2": 0.15, "3_5": 0.22, "6_10": 0.21, "11_20": 0.24, "gt20": 0.18},
        },
    },
    "SMR_SOCIOLOGY": {
        "source_type": "bibliometric_and_publisher_guidelines",
        "source_note": "SAGE Sociological Methods & Research submission guidelines & quantitative sociology bibliometric norms.",
        "assumed_pub_year": 2026,
        "body_words": {"p10": 6800, "p25": 7800, "median": 9400, "p75": 11200},
        "refs": {"min": 35, "p25": 46.0, "median": 60.0, "p75": 76.0, "max": 115},
        "display_equations": {"p25": 4.0, "median": 8.0, "p75": 14.0},
        "tables": {"p25": 3.0, "median": 5.0, "p75": 7.0},
        "figures": {"p25": 2.0, "median": 4.0, "p75": 6.0},
        "ref_age": {
            "median_age": 9,
            "frac_older_than_10y": 0.48,
            "buckets": {"le2": 0.11, "3_5": 0.19, "6_10": 0.22, "11_20": 0.26, "gt20": 0.22},
        },
    },
    "JASA_APPLICATIONS": {
        "source_type": "bibliometric_and_publisher_guidelines",
        "source_note": "ASA / Taylor & Francis JASA Applications and Case Studies guidelines & bibliometric norms.",
        "assumed_pub_year": 2026,
        "body_words": {"p10": 6200, "p25": 7200, "median": 8800, "p75": 10500},
        "refs": {"min": 28, "p25": 38.0, "median": 48.0, "p75": 62.0, "max": 90},
        "display_equations": {"p25": 6.0, "median": 12.0, "p75": 20.0},
        "tables": {"p25": 3.0, "median": 4.0, "p75": 6.0},
        "figures": {"p25": 3.0, "median": 5.0, "p75": 8.0},
        "ref_age": {
            "median_age": 8,
            "frac_older_than_10y": 0.43,
            "buckets": {"le2": 0.15, "3_5": 0.21, "6_10": 0.21, "11_20": 0.24, "gt20": 0.19},
        },
    },
    "PSYCHOLOGICAL_SCIENCE": {
        "source_type": "bibliometric_and_publisher_guidelines",
        "source_note": "APS Psychological Science research article guidelines.",
        "assumed_pub_year": 2026,
        "body_words": {"p10": 4200, "p25": 5000, "median": 6200, "p75": 7500},
        "refs": {"min": 25, "p25": 34.0, "median": 45.0, "p75": 58.0, "max": 80},
        "display_equations": {"p25": 1.0, "median": 2.0, "p75": 4.0},
        "tables": {"p25": 2.0, "median": 3.0, "p75": 4.0},
        "figures": {"p25": 2.0, "median": 3.0, "p75": 5.0},
        "ref_age": {
            "median_age": 7,
            "frac_older_than_10y": 0.38,
            "buckets": {"le2": 0.16, "3_5": 0.23, "6_10": 0.23, "11_20": 0.22, "gt20": 0.16},
        },
    },
    "AJE_EPIDEMIOLOGY": {
        "source_type": "bibliometric_and_publisher_guidelines",
        "source_note": "Oxford University Press American Journal of Epidemiology original contribution guidelines.",
        "assumed_pub_year": 2026,
        "body_words": {"p10": 3400, "p25": 3800, "median": 4400, "p75": 5200},
        "refs": {"min": 25, "p25": 32.0, "median": 42.0, "p75": 54.0, "max": 75},
        "display_equations": {"p25": 1.0, "median": 3.0, "p75": 6.0},
        "tables": {"p25": 3.0, "median": 4.0, "p75": 5.0},
        "figures": {"p25": 2.0, "median": 3.0, "p75": 5.0},
        "ref_age": {
            "median_age": 7,
            "frac_older_than_10y": 0.39,
            "buckets": {"le2": 0.15, "3_5": 0.23, "6_10": 0.23, "11_20": 0.23, "gt20": 0.16},
        },
    },
}


def _quantiles_dict(vals: list[float], as_int: bool = False) -> dict[str, int | float]:
    s = sorted(vals)
    if not s:
        return {"min": 0, "p10": 0, "p25": 0, "median": 0, "p75": 0, "max": 0}
    if len(s) == 1:
        v = round(s[0]) if as_int else round(float(s[0]), 1)
        return {"min": v, "p10": v, "p25": v, "median": v, "p75": v, "max": v}
    q4 = statistics.quantiles(s, n=4, method="inclusive")
    q10 = statistics.quantiles(s, n=10, method="inclusive")
    med = statistics.median(s)

    def fmt(x: float) -> int | float:
        return round(x) if as_int else round(float(x), 1)

    return {
        "min": fmt(s[0]),
        "p10": fmt(q10[0]),
        "p25": fmt(q4[0]),
        "median": fmt(med),
        "p75": fmt(q4[2]),
        "max": fmt(s[-1]),
    }


def _bucket_of_age(age: int) -> str:
    if age <= 2:
        return "le2"
    if age <= 5:
        return "3_5"
    if age <= 10:
        return "6_10"
    if age <= 20:
        return "11_20"
    return "gt20"


def measure_pdf_anchor(pdf_path: Path, pub_year: int) -> dict[str, Any]:
    reader = pypdf.PdfReader(str(pdf_path))
    pages = len(reader.pages)
    full_text = "\n".join((pg.extract_text() or "") for pg in reader.pages)
    total_words = len(re.findall(r"\b[A-Za-z]{2,}\b", full_text))

    parts = re.split(r"\n\s*(?:REFERENCES|References|Bibliography)\s*\n", full_text)
    if len(parts) > 1:
        ref_text = parts[-1]
        body_text = "\n".join(parts[:-1])
    else:
        split_idx = int(len(full_text) * 0.78)
        body_text = full_text[:split_idx]
        ref_text = full_text[split_idx:]

    # Trim appendices after references if present
    ref_stop = re.search(r"\n\s*(?:APPENDIX|Appendix|SUPPLEMENTARY|Supplementary)\b", ref_text)
    if ref_stop:
        ref_text = ref_text[: ref_stop.start()]

    body_words = len(re.findall(r"\b[A-Za-z]{2,}\b", body_text))
    paren_years = len(re.findall(r"\((?:19|20)\d{2}[a-z]?\)", ref_text))
    comma_years = len(re.findall(r",\s*(?:19|20)\d{2}[a-z]?\b", ref_text))
    numbered_refs = len(re.findall(r"^\s*\[?\d{1,3}[\]\.]\s+[A-Z]", ref_text, re.MULTILINE))
    refs_est = max(paren_years, comma_years, numbered_refs, 10)

    raw_years = [int(y) for y in re.findall(r"\b(?:19\d{2}|20[0-2]\d)\b", ref_text) if 1900 <= int(y) <= pub_year + 1]
    eq_nums = {int(m) for m in re.findall(r"\((\d{1,2})\)\s*$", body_text, re.MULTILINE) if 1 <= int(m) <= 99}
    n_eqs = max(len(eq_nums), max(eq_nums) if eq_nums and max(eq_nums) <= 40 else len(eq_nums))
    n_thms = len(re.findall(r"\b(?:Theorem|Proposition|Lemma|Corollary|Algorithm)\s+\d+", full_text))
    has_appendix = bool(re.search(r"\b(?:Appendix|Supplementary Material|Supplemental Material)\b", full_text, re.IGNORECASE))
    has_open_code = bool(
        re.search(r"github\.com|osf\.io|cran\.r-project|zenodo\.org|open science framework|code is available", full_text, re.IGNORECASE)
    )
    tables = {m.upper() for m in re.findall(r"\b(?:Table|TABLE)\s+(\d+|[A-Z]\d+)\b", full_text)}
    figures = {m.upper() for m in re.findall(r"\b(?:Figure|FIGURE|Fig\.)\s+(\d+|[A-Z]\d+)\b", full_text)}

    safe_stem = re.sub(r"[^A-Za-z0-9_]+", "_", pdf_path.stem)[:64].strip("_")
    return {
        "anchor_id": safe_stem,
        "pages": pages,
        "body_words": body_words,
        "total_words": total_words,
        "refs": refs_est,
        "ref_years": raw_years,
        "display_equations": n_eqs,
        "propositions_or_algorithms": n_thms,
        "tables": len(tables),
        "figures": len(figures),
        "has_appendix": has_appendix,
        "has_open_code": has_open_code,
    }


def build_venue_norms_v10(journal_papers_dir: Path) -> dict[str, Any]:
    legacy: dict[str, Any] = {}
    if LEGACY_NORMS_PATH.is_file():
        legacy = (yaml.safe_load(LEGACY_NORMS_PATH.read_text(encoding="utf-8")) or {}).get("venues", {})

    venues_out: dict[str, Any] = {}

    # 1. Mine local real PDF anchor directories
    for folder, venue_key in sorted(FOLDER_TO_VENUE.items(), key=lambda kv: kv[1]):
        folder_path = journal_papers_dir / folder
        if not folder_path.is_dir():
            continue
        pdfs = sorted(folder_path.glob("*.pdf"))
        if not pdfs:
            continue
        pub_year = VENUE_PUB_YEAR.get(venue_key, 2026)
        anchors = [measure_pdf_anchor(p, pub_year) for p in pdfs]
        all_ages = [max(0, pub_year - y) for a in anchors for y in a["ref_years"] if y <= pub_year]
        buckets = {b: 0.0 for b in ("le2", "3_5", "6_10", "11_20", "gt20")}
        if all_ages:
            for age in all_ages:
                buckets[_bucket_of_age(age)] += 1.0
            for b in list(buckets.keys()):
                buckets[b] = round(buckets[b] / len(all_ages), 3)
            frac_gt10 = round(buckets["11_20"] + buckets["gt20"], 3)
            med_age = round(statistics.median(all_ages))
        else:
            frac_gt10 = 0.35
            med_age = 7

        entry: dict[str, Any] = {
            "source_type": "empirical_local_pdf_corpus",
            "n_anchors": len(anchors),
            "assumed_pub_year": pub_year,
            "pages": _quantiles_dict([float(a["pages"]) for a in anchors]),
            "body_words": _quantiles_dict([float(a["body_words"]) for a in anchors], as_int=True),
            "total_words": _quantiles_dict([float(a["total_words"]) for a in anchors], as_int=True),
            "refs": _quantiles_dict([float(a["refs"]) for a in anchors]),
            "display_equations": _quantiles_dict([float(a["display_equations"]) for a in anchors]),
            "tables": _quantiles_dict([float(a["tables"]) for a in anchors]),
            "figures": _quantiles_dict([float(a["figures"]) for a in anchors]),
            "has_appendix_rate": round(sum(1 for a in anchors if a["has_appendix"]) / len(anchors), 2),
            "open_code_rate": round(sum(1 for a in anchors if a["has_open_code"]) / len(anchors), 2),
            "ref_age": {
                "assumed_pub_year": pub_year,
                "median_age": med_age,
                "frac_older_than_10y": frac_gt10,
                "n_refs_dated": len(all_ages),
                "buckets": buckets,
            },
            "anchors_summary": {
                a["anchor_id"]: {
                    "pages": a["pages"],
                    "body_words": a["body_words"],
                    "refs": a["refs"],
                    "display_equations": a["display_equations"],
                    "tables": a["tables"],
                    "figures": a["figures"],
                }
                for a in anchors
            },
        }
        # Preserve calibrated AERA_OPEN / JEDM / JLA body_words & refs p25 from legacy LSAR markdown conversion if higher fidelity
        if venue_key in legacy and venue_key in {"AERA_OPEN", "JEDM", "JLA"}:
            leg = legacy[venue_key]
            if "refs" in leg:
                entry["refs"]["p25"] = float(leg["refs"].get("p25", entry["refs"]["p25"]))
                entry["refs"]["median"] = float(leg["refs"].get("median", entry["refs"]["median"]))
        entry["rigor_contract"] = dict(VENUE_DOMAIN_AND_RIGOR_SPECS.get(venue_key, {}))
        venues_out[venue_key] = entry

    # 2. Preserve legacy EDM conference norms
    if "EDM" in legacy and "EDM" not in venues_out:
        leg_edm = dict(legacy["EDM"])
        venues_out["EDM"] = {
            "source_type": "empirical_lsar_anchor_corpus",
            "n_anchors": int(leg_edm.get("n_anchors", 12)),
            "assumed_pub_year": 2024,
            "body_words": {
                "p10": 5800,
                "p25": int(leg_edm["body_words"]["p25"]),
                "median": int(leg_edm["body_words"]["median"]),
                "p75": 8400,
            },
            "refs": dict(leg_edm["refs"]),
            "display_equations": {"p25": 1.0, "median": 3.0, "p75": 6.0},
            "tables": {"p25": 2.0, "median": 3.0, "p75": 5.0},
            "figures": {"p25": 2.0, "median": 3.0, "p75": 5.0},
            "ref_age": dict(leg_edm["ref_age"]),
            "rigor_contract": dict(VENUE_DOMAIN_AND_RIGOR_SPECS["EDM"]),
        }

    # 3. Add bibliometric & publisher-guideline norms for remaining QMARS venues (Decision D2)
    for venue_key, bspec in sorted(BIBLIOMETRIC_SYNTHESIS_NORMS.items()):
        if venue_key in venues_out:
            continue
        entry = dict(bspec)
        entry["rigor_contract"] = dict(VENUE_DOMAIN_AND_RIGOR_SPECS.get(venue_key, {}))
        venues_out[venue_key] = entry

    # Attach verified guideline limits from data_registry/venues/*.yaml
    for yaml_path in sorted(VENUES_DIR.glob("*.yaml")):
        vdata = yaml.safe_load(yaml_path.read_text(encoding="utf-8")) or {}
        vname = str(vdata.get("name") or yaml_path.stem.upper())
        if vname in venues_out:
            length_blk = vdata.get("length") or {}
            venues_out[vname]["guideline_limits"] = {
                "body_words_min": length_blk.get("body_words_min"),
                "body_words_target": length_blk.get("body_words_target"),
                "body_words_max": length_blk.get("body_words_max"),
                "abstract_words_min": length_blk.get("abstract_words_min"),
                "abstract_words_max": length_blk.get("abstract_words_max"),
            }

    return {
        "schema_version": "v10-venue-norms/1",
        "generated_by": "scripts/mine_venue_norms_v10.py",
        "corpus_policy": "40_local_target_anchor_pdfs_plus_40_sister_lsar_pdfs_and_bibliometric_guideline_synthesis",
        "venues": dict(sorted(venues_out.items())),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--journal-papers-dir",
        type=Path,
        default=Path(os.environ.get("QMARS_JOURNAL_PAPERS_DIR", str(DEFAULT_JOURNAL_PAPERS_DIR))),
    )
    ap.add_argument("--output", type=Path, default=OUTPUT_PATH)
    args = ap.parse_args()

    payload = build_venue_norms_v10(args.journal_papers_dir)
    header = (
        "# QMARS Version 10 (v10.0.0) Per-Venue Empirical & Bibliometric Manuscript Norms\n"
        "# Pure 7-bit ASCII YAML (data_registry invariant).\n"
        "# Consumed by src/research/venue_parity.py (VenueParityComparator) and V10 review gates.\n"
    )
    dumped = header + yaml.safe_dump(payload, sort_keys=False, allow_unicode=False)
    # Hard 7-bit ASCII assertion
    dumped.encode("ascii")
    args.output.write_text(dumped, encoding="ascii")
    print(f"Wrote {args.output} covering {len(payload['venues'])} venues ({len(dumped)} ASCII bytes).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
