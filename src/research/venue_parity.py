"""QMARS Version 10 (`v10.0.0`) Deterministic Venue-Corpus Parity Comparator (`$0` API spend).

Benchmarks any generated manuscript bundle (`paper.tex`, expanded `\\input` tables,
`paper.pdf`, `references.bib`, `results.json`, `frozen_protocol.json` /
`frozen_empirical_design.json`, `tables/`, `figures/`, `replication_package/`)
against empirical & bibliometric norms of real published articles at the target
venue (`data_registry/venue_norms_v10.yaml` + `data_registry/venues/<venue>.yaml`).

Every detected gap is tagged with a `stage_owner` so the V10 Inner Loop
(`qmars/venue_loop.py`) routes repairs to the responsible upstream stage rather
than patching around structural or experimental failures in prose.
"""
from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import pypdf
import yaml

from src.venues import VenueProfile, load_venue

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_NORMS_V10_PATH = REPO_ROOT / "data_registry" / "venue_norms_v10.yaml"

# Stage owners for closed-loop upstream invalidation & repair routing
STAGE_DISCOVERY_BIB = "DISCOVERY_BIB"
STAGE_DGP_OR_CODE = "DGP_OR_ESTIMATOR_CODE"
STAGE_THEORY_MATH = "THEORY_MATH_SECTION"
STAGE_DISPLAY_GRAPHICS = "DISPLAY_GRAPHICS"
STAGE_PROSE_SYNTHESIS = "PROSE_SYNTHESIS"
STAGE_FORMAT_GOVERNANCE = "FORMAT_GOVERNANCE"
STAGE_OPEN_SCIENCE = "OPEN_SCIENCE_PKG"

# Classical estimator / test keywords requiring seminal bibliography attribution when invoked
_SEMINAL_ATTRIBUTION_RULES: tuple[tuple[str, re.Pattern[str], tuple[str, ...]], ...] = (
    ("Croon (2002) factor-score correction", re.compile(r"\bCroon\b", re.IGNORECASE), ("croon",)),
    ("Rubin (1987) / Mislevy (1991) plausible values", re.compile(r"\bplausible[- ]values?\b", re.IGNORECASE), ("rubin", "mislevy")),
    ("Nickell (1981) dynamic panel bias", re.compile(r"\bNickell\b", re.IGNORECASE), ("nickell",)),
    ("DuMouchel & Duncan (1983) weight pretest", re.compile(r"\bDuMouchel\b", re.IGNORECASE), ("dumouchel",)),
    ("Pfeffermann (1993) informative sampling weights", re.compile(r"\bPfeffermann\b", re.IGNORECASE), ("pfeffermann",)),
    ("Bell & McCaffrey (2002) / Pustejovsky CR2 variance", re.compile(r"\b(?:Bell[-–]+McCaffrey|CR2)\b"), ("bell", "mccaffrey", "pustejovsky", "imbens")),
    ("Asparouhov, Hamaker, & Muthen (2018) DSEM", re.compile(r"\bDSEM\b|\bdynamic structural equation\b", re.IGNORECASE), ("asparouhov", "hamaker")),
    ("Callaway & Sant'Anna (2021) staggered DiD", re.compile(r"\bCallaway\b|\bstaggered difference-in-differences\b", re.IGNORECASE), ("callaway", "goodman")),
    ("Page et al. (2021) PRISMA 2020 statement", re.compile(r"\bPRISMA\s*2020\b", re.IGNORECASE), ("page2021prisma", "prisma")),
    ("Pustejovsky & Tipton (2022) / Hedges et al. (2010) CHE & RVE", re.compile(r"\b(?:correlated[- ]and[- ]hierarchical|Pustejovsky\s*(?:&|and|\\&)\s*Tipton)\b", re.IGNORECASE), ("pustejovsky", "hedges", "tipton")),
    ("Vevea & Hedges (1995) step-function selection model (3PSM)", re.compile(r"\b(?:3PSM|Vevea)\b", re.IGNORECASE), ("vevea",)),
    ("Stanley & Doucouliagos (2014) PET-PEESE", re.compile(r"\bPET[-–]+PEESE\b", re.IGNORECASE), ("stanley", "doucouliagos")),
    ("Pustejovsky & Rodgers (2019) modified Egger asymmetry", re.compile(r"\bPustejovsky\s*(?:&|and|\\&)\s*Rodgers\b", re.IGNORECASE), ("pustejovsky2019testing", "rodgers")),
    ("Mathur & VanderWeele (2020) publication-bias sensitivity", re.compile(r"\bMathur\s*(?:&|and|\\&)\s*VanderWeele\b", re.IGNORECASE), ("mathur",)),
)

# Pidgin tokens created by naive snake_case.replace("_", " ").title()
_PIDGIN_DISPLAY_PATTERN = re.compile(
    r"\b(?:Crve|Iate|Cate|Highcv|Clusterrobust|Clusterweighted|Crossfitted|Crosstted|Plausiblevalues|"
    r"Sitefe|Sitediff|Personmeancentered|Nickellcorrected|Pooleduncentered|Shortt|Highmiss|Lowmiss|"
    r"Cc Mu|Cc Gap|Mice Mu|Ipw Mu|Aipw Mu)\b"
)

_RAW_SNAKE_IN_DISPLAY_PATTERN = re.compile(
    r"\b(?:ESS_Round_6_2012|Leiden_COVID19_EMA|TIMSS_2023|Project_STAR|hsls09_public|els_2002|"
    r"did_els_hsls_panel|DID_GAP_CHANGE|arm_[a-z]_[a-z0-9_]+|stress_[a-z0-9_]+|null_baseline)\b"
)

_THEORY_HEADING_KEYWORDS = (
    "theoretical",
    "model",
    "estimand",
    "identification",
    "asymptotic",
    "algorithm",
    "formulation",
    "notation",
    "framework",
    "competing methods",
)

# Protected math regions for LaTeX AST math-corruption detection
_MATH_SPAN_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\\begin\{(equation|align|gather|multline|eqnarray)\*?\}(.*?)\\end\{\1\*?\}", re.DOTALL),
    re.compile(r"\\\[(.*?)\\\]", re.DOTALL),
    re.compile(r"\\\((.*?)\\\)", re.DOTALL),
    re.compile(r"\$\$(.*?)\$\$", re.DOTALL),
    re.compile(r"(?<!\\)\$(?!\$)([^$\n]+?)(?<!\\)\$"),
)

# Dataset -> intrinsic domain mapping for pre-contract fallback checks
_DATASET_INTRINSIC_DOMAINS: dict[str, set[str]] = {
    "ESS_Round_6_2012": {"sociology", "political_science", "survey_methodology", "social_science"},
    "TIMSS_2023": {"education", "psychometrics", "behavioral_statistics"},
    "PISA_2022": {"education", "psychometrics", "behavioral_statistics"},
    "ICCS_2016": {"education", "psychometrics"},
    "Project_STAR": {"education", "behavioral_statistics", "causal_inference"},
    "hsls09_public": {"education", "educational_policy", "higher_education", "sociology_of_education", "behavioral_statistics", "psychology", "psychometrics", "causal_inference"},
    "els_2002": {"education", "educational_policy", "sociology_of_education", "behavioral_statistics", "psychology", "causal_inference"},
    "did_els_hsls_panel": {"education", "sociology", "social_stratification", "sociology_of_education", "causal_inference"},
    "Leiden_COVID19_EMA": {"psychology", "intensive_longitudinal", "psychometrics", "behavioral_statistics"},
    "assistments_0910": {"education", "educational_data_mining", "learning_analytics", "psychometrics"},
    "nhanes_clinical_survey": {"biostatistics", "clinical_medicine", "epidemiology", "public_health", "survey_methodology"},
    "pbc_colon_clinical_survival": {"biostatistics", "clinical_medicine", "epidemiology", "survival_analysis"},
    "actg175_hiv_rct": {"biostatistics", "clinical_medicine", "epidemiology", "survival_analysis", "causal_inference"},
    "meta_konstantopoulos2011": {"education", "educational_policy", "educational_psychology", "behavioral_statistics", "general_methodology"},
    "meta_bangertdrowns2004": {"education", "educational_psychology", "educational_policy", "psychology", "behavioral_statistics", "general_methodology"},
    "meta_assink2016": {"psychology", "educational_psychology", "criminology", "sociology", "behavioral_statistics", "general_methodology"},
    "meta_bcg_clinical": {"clinical_medicine", "epidemiology", "biostatistics", "public_health", "general_methodology"},
    "meta_craft2003_masem": {"psychology", "educational_psychology", "psychometrics", "behavioral_statistics", "general_methodology"},
    "meta_becker2007_masem": {"psychology", "educational_psychology", "psychometrics", "behavioral_statistics", "general_methodology"},
    "meta_hasselblad1998_nma": {"clinical_medicine", "epidemiology", "public_health", "psychology", "biostatistics", "behavioral_statistics", "general_methodology"},
}


@dataclass(frozen=True)
class VenueParityFinding:
    code: str
    severity: str  # "error" | "warning"
    stage_owner: str
    message: str
    observed: Any = None
    target: Any = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class VenueParityReport:
    venue: str
    track: str
    run_dir: str
    passed: bool
    parity_score: float
    paper_pdf_sha256: str
    metrics: dict[str, Any] = field(default_factory=dict)
    venue_benchmarks: dict[str, Any] = field(default_factory=dict)
    findings: list[VenueParityFinding] = field(default_factory=list)
    stage_routing_plan: dict[str, list[str]] = field(default_factory=dict)
    limitations_delta: list[str] = field(default_factory=list)

    @property
    def error_count(self) -> int:
        return sum(1 for f in self.findings if f.severity == "error")

    @property
    def warning_count(self) -> int:
        return sum(1 for f in self.findings if f.severity == "warning")

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": "v10-venue-parity/1",
            "venue": self.venue,
            "track": self.track,
            "run_dir": self.run_dir,
            "passed": self.passed,
            "parity_score": round(self.parity_score, 3),
            "error_count": self.error_count,
            "warning_count": self.warning_count,
            "paper_pdf_sha256": self.paper_pdf_sha256,
            "metrics": self.metrics,
            "venue_benchmarks": self.venue_benchmarks,
            "findings": [f.to_dict() for f in self.findings],
            "stage_routing_plan": self.stage_routing_plan,
            "limitations_delta": self.limitations_delta,
        }


def load_venue_norms_v10(norms_path: Path | None = None) -> dict[str, Any]:
    path = Path(norms_path) if norms_path is not None else DEFAULT_NORMS_V10_PATH
    if not path.is_file():
        raise FileNotFoundError(f"Missing V10 venue norms YAML at {path}")
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def find_math_escaping_corruptions(tex: str) -> list[str]:
    """Detect escaped underscores (`\\_`) or raw broken tokens inside LaTeX math mode (outside \\text{} boxes)."""
    corruptions: list[str] = []
    # Strip LaTeX comments before scanning
    uncommented = "\n".join(re.sub(r"(?<!\\)%.*$", "", line) for line in tex.splitlines())
    text_box_re = re.compile(r"\\(?:text|textrm|textbf|textit|texttt|varname|code|mbox)\{[^{}]*\}")
    for pat in _MATH_SPAN_PATTERNS:
        for m in pat.finditer(uncommented):
            body = m.group(2) if m.lastindex and m.lastindex >= 2 else m.group(1)
            pure_math = text_box_re.sub("", body)
            if r"\_" in pure_math:
                snippet = re.sub(r"\s+", " ", body.strip())[:120]
                corruptions.append(f"Escaped underscore `\\_` inside math mode: {snippet}")
    return corruptions


def _expand_tex_inputs(tex: str, base_dir: Path) -> tuple[str, list[str]]:
    inputs = re.findall(r"\\input\{([^}]+)\}", tex)
    expanded = tex
    for inp in inputs:
        clean = inp.strip()
        if clean in {"numbers", "numbers.tex"}:
            continue
        candidate = base_dir / (clean if clean.endswith(".tex") else f"{clean}.tex")
        if candidate.is_file():
            expanded = expanded.replace(
                f"\\input{{{inp}}}",
                candidate.read_text(encoding="utf-8", errors="replace"),
            )
    return expanded, inputs


def _load_macro_map(base_dir: Path) -> dict[str, str]:
    """Parse `numbers.tex` macro definitions (`val@` and `num@`) so `\\val{key}` expands for word/format audits."""
    macro_map: dict[str, str] = {}
    num_p = base_dir / "numbers.tex"
    if not num_p.is_file():
        return macro_map
    txt = num_p.read_text(encoding="utf-8", errors="replace")
    for m in re.finditer(r"\\expandafter\\(?:def|newcommand)\\csname\s*(?:val|num)@([^\\]+)\\endcsname\{([^}]*)\}", txt):
        macro_map[m.group(1).strip()] = m.group(2).strip()
    for m in re.finditer(r"\\namedef\{(?:val|num)@([^}]+)\}\{([^}]*)\}", txt):
        macro_map[m.group(1).strip()] = m.group(2).strip()
    return macro_map


def _extract_abstract_words(tex: str, macro_map: Mapping[str, str]) -> tuple[int, str]:
    m = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", tex, re.DOTALL)
    if not m:
        m = re.search(
            r"\\abstract\{(.*?)\}\s*(?:\\keywords|\\authornote|\\input|\\IfFileExists|\\begin\{document\})",
            tex,
            re.DOTALL,
        )
    if not m:
        return 0, ""
    raw = m.group(1)

    def repl_val(match: re.Match[str]) -> str:
        k = match.group(1).strip()
        return macro_map.get(k, "0.00")

    expanded = re.sub(r"\\val\{([^}]+)\}", repl_val, raw)
    expanded = re.sub(r"\\(?:cite|citep|citet|parencite|textcite|autocite)[a-zA-Z*]*\{([^}]+)\}", "AuthorYear", expanded)
    expanded = re.sub(r"\\[a-zA-Z]+\*?(?:\[[^\]]*\])?", " ", expanded)
    expanded = re.sub(r"[{}$~]", " ", expanded)
    words = re.findall(r"\b[A-Za-z0-9][A-Za-z0-9.\-]*\b", expanded)
    return len(words), re.sub(r"\s+", " ", expanded).strip()


def _extract_prose_body_words(tex: str, pdf_text: str) -> int:
    """Count prose body words excluding frontmatter, tables, bibliography, and macros."""
    body_m = re.search(r"\\begin\{document\}(.*?)\\end\{document\}", tex, re.DOTALL)
    src = body_m.group(1) if body_m else tex
    # Remove abstract, tables, equations, and bibliography blocks from TeX
    src = re.sub(r"\\begin\{abstract\}.*?\\end\{abstract\}", " ", src, flags=re.DOTALL)
    src = re.sub(r"\\begin\{(table|longtable|threeparttable|tabular[xy*]?)\*?\}.*?\\end\{\1\*?\}", " ", src, flags=re.DOTALL)
    src = re.sub(r"\\input\{tables/[^}]+\}", " ", src)
    src = re.sub(r"\\bibliography\{[^}]+\}|\\printbibliography", " ", src)
    src = re.sub(r"(?<!\\)%.*$", " ", src, flags=re.MULTILINE)
    src = re.sub(r"\\val\{[^}]+\}", " 0.10 ", src)
    src = re.sub(r"\\(?:cite|citep|citet|parencite|textcite|autocite)[a-zA-Z*]*\{[^}]+\}", " Author2024 ", src)
    src = re.sub(r"\\[a-zA-Z]+\*?(?:\[[^\]]*\])?", " ", src)
    tex_prose_words = len(re.findall(r"\b[A-Za-z]{2,}\b", src))
    if pdf_text:
        pre_ref = re.split(r"\n\s*(?:REFERENCES|References)\s*\n", pdf_text, maxsplit=1)[0]
        pdf_words = len(re.findall(r"\b[A-Za-z]{2,}\b", pre_ref))
        # Take conservative prose estimate when tables inflate PDF words
        return min(pdf_words, max(tex_prose_words, int(pdf_words * 0.82))) if pdf_words > 0 else tex_prose_words
    return tex_prose_words


def _infer_venue_and_track(run_dir: Path, tex: str) -> tuple[str, str]:
    if (run_dir / "frozen_meta_protocol.json").is_file() or (run_dir / "prisma_flow.json").is_file():
        track = "meta_analysis"
    elif (run_dir / "frozen_protocol.json").is_file():
        track = "methodology"
    else:
        track = "empirical"
    # 1. Check frozen_protocol / frozen_meta_protocol / research_spec / empirical_gap_memo / gap_memo (top-level, protocol, and extra)
    for fn, keys in (
        ("frozen_meta_protocol.json", ("target_venue", "venue", "target_journal")),
        ("meta_gap_memo.json", ("target_venue", "venue", "target_journal")),
        ("frozen_protocol.json", ("target_venue", "venue", "target_journal")),
        ("frozen_empirical_design.json", ("target_venue", "venue", "target_journal")),
        ("gap_memo.json", ("target_venue", "venue", "target_journal")),
        ("research_spec.json", ("venue", "target_venue", "target_journal")),
        ("journal_format.json", ("venue", "target_venue")),
    ):
        fp = run_dir / fn
        if fp.is_file():
            try:
                data = json.loads(fp.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if not isinstance(data, Mapping):
                continue
            inner = data.get("protocol", data)
            inner_map = inner if isinstance(inner, Mapping) else {}
            extra_map: Mapping[str, Any] = {}
            if isinstance(inner_map.get("extra"), Mapping):
                extra_map = inner_map["extra"]
            elif isinstance(data.get("extra"), Mapping):
                extra_map = data["extra"]
            for k in keys:
                v = data.get(k) or inner_map.get(k) or extra_map.get(k)
                if v:
                    return _normalize_venue_key(str(v)), track
    # 2. Check session_state.json two levels up
    sess = run_dir.parent.parent / "session_state.json"
    if sess.is_file():
        try:
            sdata = json.loads(sess.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            sdata = {}
        sv = sdata.get("target_venue") or sdata.get("venue")
        if sv:
            return _normalize_venue_key(str(sv)), track
    # 3. Check Target Venue in TeX or folder name
    m = re.search(r"Target Venue:\s*([A-Za-z &()]+)", tex)
    if m:
        return _normalize_venue_key(m.group(1).strip()), track
    folder_hint = f"{run_dir.parent.parent.name}_{run_dir.name}".lower()
    for vk in (
        "psychometrika",
        "psychological_methods",
        "psychological_science",
        "statistics_in_medicine",
        "biometrical_journal",
        "aje_epidemiology",
        "jasa_applications",
        "jree",
        "jem",
        "jebs",
        "brm",
        "mbr",
        "aera_open",
        "smr",
    ):
        if vk in folder_hint:
            return ("SMR_SOCIOLOGY" if vk == "smr" else vk.upper()), track
    return ("PSYCHOLOGICAL_METHODS" if track == "methodology" else "AERA_OPEN"), track


def _normalize_venue_key(raw: str) -> str:
    s = raw.strip()
    mapping = {
        "journal of educational and behavioral statistics": "JEBS",
        "jebs": "JEBS",
        "psychometrika": "PSYCHOMETRIKA",
        "psychological methods": "PSYCHOLOGICAL_METHODS",
        "psychological science": "PSYCHOLOGICAL_SCIENCE",
        "behavior research methods": "BRM",
        "brm": "BRM",
        "statistics in medicine": "STATISTICS_IN_MEDICINE",
        "biometrical journal": "BIOMETRICAL_JOURNAL",
        "multivariate behavioral research": "MBR",
        "mbr": "MBR",
        "aera open": "AERA_OPEN",
        "sociological methods & research": "SMR_SOCIOLOGY",
        "sociological methods and research": "SMR_SOCIOLOGY",
        "smr": "SMR_SOCIOLOGY",
        "smr_sociology": "SMR_SOCIOLOGY",
        "american journal of epidemiology": "AJE_EPIDEMIOLOGY",
        "aje": "AJE_EPIDEMIOLOGY",
        "aje_epidemiology": "AJE_EPIDEMIOLOGY",
        "journal of the american statistical association": "JASA_APPLICATIONS",
        "journal of the american statistical association (applications and case studies)": "JASA_APPLICATIONS",
        "jasa": "JASA_APPLICATIONS",
        "jasa_applications": "JASA_APPLICATIONS",
        "journal of educational measurement": "JEM",
        "jem": "JEM",
        "journal of research on educational effectiveness": "JREE",
        "jree": "JREE",
        "research synthesis methods": "RESEARCH_SYNTHESIS_METHODS",
        "rsm": "RESEARCH_SYNTHESIS_METHODS",
        "research_synthesis_methods": "RESEARCH_SYNTHESIS_METHODS",
        "psychological bulletin": "PSYCHOLOGICAL_BULLETIN",
        "psych_bull": "PSYCHOLOGICAL_BULLETIN",
        "pbull": "PSYCHOLOGICAL_BULLETIN",
        "psychological_bulletin": "PSYCHOLOGICAL_BULLETIN",
        "review of educational research": "REVIEW_OF_EDUCATIONAL_RESEARCH",
        "rer": "REVIEW_OF_EDUCATIONAL_RESEARCH",
        "review_of_educational_research": "REVIEW_OF_EDUCATIONAL_RESEARCH",
        "journal of educational data mining": "JEDM",
        "jedm": "JEDM",
        "journal of learning analytics": "JLA",
        "jla": "JLA",
        "edm": "EDM",
    }
    low = s.lower()
    if low in mapping:
        return mapping[low]
    try:
        return load_venue(s).name
    except Exception:  # noqa: BLE001
        return re.sub(r"[^A-Za-z0-9]+", "_", s).strip("_").upper()


class VenueParityComparator:
    """Deterministic comparator benchmarking a QMARS manuscript bundle against its target venue."""

    def __init__(
        self,
        *,
        norms_path: Path | None = None,
        venues_dir: Path | None = None,
        datasets_dir: Path | None = None,
    ) -> None:
        self.norms_payload = load_venue_norms_v10(norms_path)
        self.venues_norms: dict[str, Any] = self.norms_payload.get("venues", {})
        self.venues_dir = Path(venues_dir) if venues_dir is not None else (REPO_ROOT / "data_registry" / "venues")
        self.datasets_dir = Path(datasets_dir) if datasets_dir is not None else (REPO_ROOT / "data_registry" / "datasets")

    def evaluate(
        self,
        run_dir: str | Path,
        *,
        venue: str | None = None,
        track: str | None = None,
        write_report: bool = False,
    ) -> VenueParityReport:
        rdir = Path(run_dir)
        tex_path = rdir / "paper.tex"
        pdf_path = rdir / "paper.pdf"
        bib_path = rdir / "references.bib"

        tex = tex_path.read_text(encoding="utf-8", errors="replace") if tex_path.is_file() else ""
        inferred_venue, inferred_track = _infer_venue_and_track(rdir, tex)
        venue_key = _normalize_venue_key(venue) if venue else inferred_venue
        track_key = (track or inferred_track).strip().lower()

        profile: VenueProfile = load_venue(venue_key, venues_dir=self.venues_dir)
        vnorm: dict[str, Any] = dict(self.venues_norms.get(venue_key) or {})
        rigor: dict[str, Any] = dict(vnorm.get("rigor_contract") or {})

        pdf_sha256 = ""
        pdf_pages = 0
        pdf_text = ""
        if pdf_path.is_file():
            pdf_bytes = pdf_path.read_bytes()
            pdf_sha256 = hashlib.sha256(pdf_bytes).hexdigest()
            try:
                reader = pypdf.PdfReader(str(pdf_path))
                pdf_pages = len(reader.pages)
                pdf_text = "\n".join((pg.extract_text() or "") for pg in reader.pages)
            except (OSError, ValueError, pypdf.errors.PdfStreamError):
                pdf_pages = 0

        expanded_tex, tex_inputs = _expand_tex_inputs(tex, rdir)
        macro_map = _load_macro_map(rdir)
        findings: list[VenueParityFinding] = []

        # --- 1. Abstract word count vs venue portal cap ---
        abs_words, abs_plain = _extract_abstract_words(tex, macro_map)
        abs_max = profile.abstract_words_max or (vnorm.get("guideline_limits") or {}).get("abstract_words_max") or 250
        abs_min = _opt_int((profile.length or {}).get("abstract_words_min")) or 60
        if abs_words == 0:
            findings.append(
                VenueParityFinding(
                    code="ABSTRACT_MISSING",
                    severity="error",
                    stage_owner=STAGE_FORMAT_GOVERNANCE,
                    message="Manuscript is missing an abstract block.",
                    observed=0,
                    target=f"{abs_min}-{abs_max} words",
                )
            )
        elif abs_words > abs_max:
            findings.append(
                VenueParityFinding(
                    code="ABSTRACT_EXCEEDS_PORTAL_MAX",
                    severity="error",
                    stage_owner=STAGE_FORMAT_GOVERNANCE,
                    message=f"Abstract length ({abs_words} words) exceeds {profile.full_name} hard cap ({abs_max} words).",
                    observed=abs_words,
                    target=abs_max,
                )
            )
        elif abs_words < abs_min:
            findings.append(
                VenueParityFinding(
                    code="ABSTRACT_BELOW_MIN",
                    severity="warning",
                    stage_owner=STAGE_FORMAT_GOVERNANCE,
                    message=f"Abstract length ({abs_words} words) is below {profile.full_name} floor ({abs_min} words).",
                    observed=abs_words,
                    target=abs_min,
                )
            )

        # --- 2. Body prose word count vs guideline minimum & real venue P25 ---
        body_words = _extract_prose_body_words(tex, pdf_text)
        body_min = profile.body_words_min or int((vnorm.get("body_words") or {}).get("p10", 6000))
        real_body_p25 = int((vnorm.get("body_words") or {}).get("p25", body_min))
        real_body_median = int((vnorm.get("body_words") or {}).get("median", profile.body_words_target or 8500))
        if body_words < body_min:
            findings.append(
                VenueParityFinding(
                    code="BODY_WORDS_BELOW_VENUE_MIN",
                    severity="error",
                    stage_owner=STAGE_PROSE_SYNTHESIS,
                    message=(
                        f"Body prose length ({body_words} words) is below {profile.full_name} minimum "
                        f"({body_min} words; real venue median = {real_body_median})."
                    ),
                    observed=body_words,
                    target=body_min,
                )
            )
        elif body_words < real_body_p25:
            findings.append(
                VenueParityFinding(
                    code="BODY_WORDS_BELOW_CORPUS_P25",
                    severity="warning",
                    stage_owner=STAGE_PROSE_SYNTHESIS,
                    message=f"Body prose length ({body_words} words) sits below real {profile.full_name} P25 ({real_body_p25} words).",
                    observed=body_words,
                    target=real_body_p25,
                )
            )

        # --- 3. Venue section schema parity & dedicated Theory/Model section ---
        sections = [s.strip() for s in re.findall(r"\\section\*?\{([^}]+)\}", tex)]
        has_theory_section = any(
            any(kw in sec.lower() for kw in _THEORY_HEADING_KEYWORDS)
            and "simulation" not in sec.lower()
            and "empirical" not in sec.lower()
            and "introduction" not in sec.lower()
            for sec in sections
        )
        if rigor.get("requires_theory_section", False) and track_key == "methodology" and not has_theory_section:
            expected_secs = profile.section_names()
            findings.append(
                VenueParityFinding(
                    code="MISSING_DEDICATED_THEORY_MODEL_SECTION",
                    severity="error",
                    stage_owner=STAGE_THEORY_MATH,
                    message=(
                        f"Manuscript skips {profile.full_name}'s dedicated theoretical/mathematical/algorithmic "
                        f"formulation section (present sections: {sections}; venue structure: {expected_secs})."
                    ),
                    observed=sections,
                    target=expected_secs,
                )
            )
        # Check broken roadmap promise (e.g., B1 promising identification & algorithm sections not in headings)
        if re.search(
            r"remainder of the paper describes.*identification.*estimation and computational algorithm",
            tex,
            re.IGNORECASE,
        ) and not any("identification" in s.lower() or "algorithm" in s.lower() for s in sections):
            findings.append(
                VenueParityFinding(
                    code="BROKEN_ROADMAP_SECTION_PROMISE",
                    severity="error",
                    stage_owner=STAGE_THEORY_MATH,
                    message="Introduction roadmap promises identification/algorithm sections that do not exist in manuscript headings.",
                    observed=sections,
                    target="Matching \\section headings for every roadmap-promised section",
                )
            )

        # --- 4. Bibliography depth & seminal method attribution ---
        cited_keys: set[str] = set()
        for cm in re.findall(
            r"\\(?:cite|citep|citet|parencite|textcite|autocite|citealp|citeauthor)[a-zA-Z*]*\{([^}]+)\}",
            expanded_tex,
        ):
            for k in cm.split(","):
                if k.strip():
                    cited_keys.add(k.strip())
        bib_text = bib_path.read_text(encoding="utf-8", errors="replace") if bib_path.is_file() else ""
        bib_entries = re.findall(r"@\w+\s*\{\s*([^,\s]+)", bib_text)
        bib_years = [int(y) for y in re.findall(r"year\s*=\s*[\{\"']?((?:19|20)\d{2})[\}\"']?", bib_text)]

        venue_refs_p25 = float((vnorm.get("refs") or {}).get("p25", 35.0))
        venue_refs_median = float((vnorm.get("refs") or {}).get("median", 50.0))
        citation_floor = max(25 if profile.is_conference else 32, round(venue_refs_p25 * 0.80))
        if len(cited_keys) < citation_floor:
            findings.append(
                VenueParityFinding(
                    code="CITATION_STARVATION_BELOW_VENUE_FLOOR",
                    severity="error",
                    stage_owner=STAGE_DISCOVERY_BIB,
                    message=(
                        f"Only {len(cited_keys)} unique references cited ({len(bib_entries)} in references.bib), "
                        f"far below {profile.full_name} floor ({citation_floor}; real venue median = {venue_refs_median})."
                    ),
                    observed=len(cited_keys),
                    target=citation_floor,
                )
            )

        bib_lower = bib_text.lower()
        missing_seminals: list[str] = []
        for label, trigger_re, author_tokens in _SEMINAL_ATTRIBUTION_RULES:
            if trigger_re.search(tex) and not any(tok in bib_lower for tok in author_tokens):
                missing_seminals.append(label)
        if missing_seminals:
            findings.append(
                VenueParityFinding(
                    code="MISSING_SEMINAL_METHOD_CITATIONS",
                    severity="error",
                    stage_owner=STAGE_DISCOVERY_BIB,
                    message=f"Manuscript evaluates or names classical methods without citing their foundational papers: {missing_seminals}.",
                    observed=missing_seminals,
                    target="100% seminal DOI attribution in references.bib",
                )
            )

        pub_year = int(vnorm.get("assumed_pub_year", 2026))
        older_refs = [y for y in bib_years if (pub_year - y) > 6]
        if bib_years and (len(older_refs) / len(bib_years)) < 0.15 and len(bib_years) >= 8:
            findings.append(
                VenueParityFinding(
                    code="RECENCY_WINDOW_TRUNCATION_NO_CLASSICS",
                    severity="warning",
                    stage_owner=STAGE_DISCOVERY_BIB,
                    message="Fewer than 15% of bibliography entries predate the last 6 years, indicating narrow search-window truncation.",
                    observed=round(len(older_refs) / len(bib_years), 3),
                    target=">= 0.25 pre-6-year foundational scholarship share",
                )
            )

        # --- 5. Mathematical equation density & LaTeX math AST cleanliness ---
        n_display_eqs = (
            len(re.findall(r"\\begin\{(?:equation|align|gather|multline)\*?\}", tex))
            + len(re.findall(r"\\\[", tex))
            + len(re.findall(r"\$\$(?!\$)", tex)) // 2
        )
        eq_floor = int(rigor.get("display_equations_floor", 3))
        if n_display_eqs < eq_floor:
            findings.append(
                VenueParityFinding(
                    code="DISPLAY_EQUATIONS_BELOW_VENUE_FLOOR",
                    severity="error",
                    stage_owner=STAGE_THEORY_MATH,
                    message=(
                        f"Manuscript contains only {n_display_eqs} display equations, below {profile.full_name} "
                        f"quantitative rigor floor ({eq_floor} numbered equations)."
                    ),
                    observed=n_display_eqs,
                    target=eq_floor,
                )
            )

        math_corruptions = find_math_escaping_corruptions(expanded_tex)
        if math_corruptions:
            findings.append(
                VenueParityFinding(
                    code="LATEX_MATH_MODE_ESCAPED_UNDERSCORE_CORRUPTION",
                    severity="error",
                    stage_owner=STAGE_THEORY_MATH,
                    message=f"Corrupted LaTeX math mode escaping detected ({len(math_corruptions)} occurrence(s)): {math_corruptions[0]}",
                    observed=math_corruptions,
                    target="0 escaped `\\_` tokens inside math environments",
                )
            )

        # --- 6. Template, frontmatter, keywords, & mid-body legacy branding ---
        docclass_m = re.search(r"\\documentclass(?:\[[^\]]*\])?\{([^}]+)\}", tex)
        docclass = docclass_m.group(1).strip() if docclass_m else ""
        has_keywords = bool(re.search(r"\\keywords\{|Keywords:|\\textbf\{Keywords", tex, re.IGNORECASE))
        if not has_keywords:
            findings.append(
                VenueParityFinding(
                    code="MISSING_KEYWORDS_BLOCK",
                    severity="error",
                    stage_owner=STAGE_FORMAT_GOVERNANCE,
                    message=f"{profile.full_name} requires a Keywords line/block (`\\keywords{{...}}`), which is absent.",
                    observed=False,
                    target=True,
                )
            )
        if re.search(r"\\date\{[^}]*(?:Target Venue:|Frozen ADEMP Digest:)", tex):
            findings.append(
                VenueParityFinding(
                    code="DEBUG_METADATA_IN_DATE_HEADER",
                    severity="error",
                    stage_owner=STAGE_FORMAT_GOVERNANCE,
                    message="`\\date{...}` prints internal pipeline debug strings (`Target Venue:` / `Frozen ADEMP Digest:`).",
                    observed="debug string in \\date{}",
                    target="Clean date or empty \\date{}",
                )
            )
        body_only = tex.split("\\begin{document}", 1)[-1] if "\\begin{document}" in tex else tex
        if "EDM-ARS, an automated educational data mining research system" in body_only:
            findings.append(
                VenueParityFinding(
                    code="LEGACY_EDM_ARS_BODY_BOILERPLATE_LEAK",
                    severity="error",
                    stage_owner=STAGE_FORMAT_GOVERNANCE,
                    message="Legacy mid-body sentence `'EDM-ARS, an automated educational data mining research system'` leaked into manuscript body.",
                    observed="EDM-ARS body stamp",
                    target="Unified QMARS attribution restricted to frontmatter/author note (Decision D4)",
                )
            )
        if profile.required_class == "apa7" and docclass == "article" and "quant_journal" not in tex:
            findings.append(
                VenueParityFinding(
                    code="WRONG_DOCUMENT_CLASS_FOR_VENUE",
                    severity="error",
                    stage_owner=STAGE_FORMAT_GOVERNANCE,
                    message=f"{profile.full_name} requires `apa7` or configured venue template (`{profile.template}`), but manuscript compiled with bare `article`.",
                    observed=docclass,
                    target=profile.required_class,
                )
            )

        # --- 7. Orphaned displays & display density ---
        n_tables = len(re.findall(r"\\begin\{(?:table|longtable)\*?\}", expanded_tex))
        n_figures = len(re.findall(r"\\begin\{figure\*?\}", expanded_tex))
        included_graphics = set(re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", expanded_tex))
        input_norm = {i.strip() if i.strip().endswith(".tex") else f"{i.strip()}.tex" for i in tex_inputs}

        orphaned_files: list[str] = []
        tables_dir = rdir / "tables"
        if tables_dir.is_dir():
            for tf in sorted(tables_dir.glob("*.tex")):
                rel = f"tables/{tf.name}"
                if rel not in input_norm and tf.name not in tex and tf.stem not in expanded_tex:
                    orphaned_files.append(rel)
        figures_dir = rdir / "figures"
        if figures_dir.is_dir():
            for ff in sorted(figures_dir.glob("*.pdf")):
                rel = f"figures/{ff.name}"
                if rel not in included_graphics and ff.stem not in expanded_tex:
                    orphaned_files.append(rel)
        if orphaned_files:
            findings.append(
                VenueParityFinding(
                    code="ORPHANED_DISPLAY_ARTIFACTS_ON_DISK",
                    severity="error",
                    stage_owner=STAGE_DISPLAY_GRAPHICS,
                    message=f"Generated display files exist on disk but are never included in `paper.tex`: {orphaned_files}.",
                    observed=orphaned_files,
                    target="100% of generated tables/figures rendered in main text or \\appendix",
                )
            )

        tables_floor = int(rigor.get("tables_floor", 3))
        figures_floor = int(rigor.get("figures_floor", 2))
        if n_tables < tables_floor:
            findings.append(
                VenueParityFinding(
                    code="TABLE_COUNT_BELOW_VENUE_FLOOR",
                    severity="warning",
                    stage_owner=STAGE_DISPLAY_GRAPHICS,
                    message=f"Manuscript includes {n_tables} rendered table(s), below {profile.full_name} norm ({tables_floor}+).",
                    observed=n_tables,
                    target=tables_floor,
                )
            )
        if n_figures < figures_floor:
            findings.append(
                VenueParityFinding(
                    code="FIGURE_COUNT_BELOW_VENUE_FLOOR",
                    severity="warning",
                    stage_owner=STAGE_DISPLAY_GRAPHICS,
                    message=f"Manuscript includes {n_figures} rendered figure(s), below {profile.full_name} norm ({figures_floor}+).",
                    observed=n_figures,
                    target=figures_floor,
                )
            )

        # --- 8. Phantom appendix promises & confessed unexecuted experiments ---
        has_appendix_cmd = bool(re.search(r"\\appendix\b|\\section\*?\{Appendix", expanded_tex, re.IGNORECASE))
        if re.search(r"\bin a sensitivity appendix\b|\bin Appendix\s+[A-Z1-9]\b", tex, re.IGNORECASE) and not has_appendix_cmd:
            findings.append(
                VenueParityFinding(
                    code="PHANTOM_APPENDIX_PROMISED_IN_PROSE",
                    severity="error",
                    stage_owner=STAGE_DISPLAY_GRAPHICS,
                    message="Prose references an appendix or sensitivity appendix, but no `\\appendix` section exists in `paper.tex`.",
                    observed=False,
                    target=True,
                )
            )
        if re.search(
            r"have no recorded output,\s*and we report no results from them|"
            r"Because the grid was not realized,\s*no crossover can be assessed|"
            r"Crossover Grid collapsed to a single cell",
            tex,
            re.IGNORECASE,
        ):
            findings.append(
                VenueParityFinding(
                    code="UNEXECUTED_SENSITIVITY_OR_COLLAPSED_DGP_SHIPPED",
                    severity="error",
                    stage_owner=STAGE_DGP_OR_CODE,
                    message="Manuscript confesses that planned sensitivity runs or primary crossover DGP grids failed to execute instead of repairing code upstream.",
                    observed="unexecuted experiment confessed in prose",
                    target="100% realized DGP grids and executed sensitivity checks before drafting",
                )
            )

        # --- 9. Factorial depth, confirmatory replications, & domain compatibility ---
        results_data: dict[str, Any] = {}
        res_p = rdir / "results.json"
        if res_p.is_file():
            try:
                results_data = json.loads(res_p.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                results_data = {}

        n_dgp_cells = len(results_data.get("simulation_cells") or {})
        reps_exec = results_data.get("replications_executed")
        reps_target = results_data.get("target_replications")
        if track_key == "methodology":
            cells_min = int(rigor.get("factorial_cells_min", 12))
            if 0 < n_dgp_cells < cells_min:
                findings.append(
                    VenueParityFinding(
                        code="FACTORIAL_GRID_TOO_SMALL_OFAT",
                        severity="error",
                        stage_owner=STAGE_DGP_OR_CODE,
                        message=(
                            f"Simulation evaluates only {n_dgp_cells} DGP scenarios (one-factor-at-a-time scale), "
                            f"below V10 crossed-factorial standard ({cells_min}+ cells) for {profile.full_name}."
                        ),
                        observed=n_dgp_cells,
                        target=cells_min,
                    )
                )
            if isinstance(reps_exec, (int, float)) and isinstance(reps_target, (int, float)) and int(reps_exec) < int(reps_target):
                findings.append(
                    VenueParityFinding(
                        code="REPLICATIONS_BELOW_FROZEN_TARGET",
                        severity="error",
                        stage_owner=STAGE_DGP_OR_CODE,
                        message=f"Executed replications ({reps_exec}) fell below frozen protocol target ({reps_target}).",
                        observed=reps_exec,
                        target=reps_target,
                    )
                )

        # Domain-dataset compatibility check
        emp_blk = results_data.get("empirical_illustration") or {}
        if not emp_blk and (rdir / "empirical_illustration_output.json").is_file():
            try:
                emp_blk = json.loads((rdir / "empirical_illustration_output.json").read_text(encoding="utf-8"))
            except (OSError, ValueError):
                emp_blk = {}
        dataset_id = str(
            emp_blk.get("dataset_id")
            or results_data.get("dataset_id")
            or self._read_dataset_from_spec(rdir)
            or ""
        ).strip()
        outcome_var = str(emp_blk.get("outcome_col") or emp_blk.get("outcome_variable") or "").strip().lower()
        allowed_domains = set(rigor.get("allowed_domains") or [])
        disallowed_outcomes = {str(x).lower() for x in (rigor.get("disallowed_outcomes") or [])}
        if dataset_id and allowed_domains:
            ds_domains = self._resolve_dataset_domains(dataset_id)
            if ds_domains and ds_domains.isdisjoint(allowed_domains):
                findings.append(
                    VenueParityFinding(
                        code="OFF_DOMAIN_EMPIRICAL_DATASET_FOR_VENUE",
                        severity="error",
                        stage_owner=STAGE_DISCOVERY_BIB,
                        message=(
                            f"Dataset `{dataset_id}` (domains={sorted(ds_domains)}) is out of scope for "
                            f"{profile.full_name} (allowed_domains={sorted(allowed_domains)})."
                        ),
                        observed={"dataset_id": dataset_id, "domains": sorted(ds_domains)},
                        target=sorted(allowed_domains),
                    )
                )
        if outcome_var and outcome_var in disallowed_outcomes:
            findings.append(
                VenueParityFinding(
                    code="DISALLOWED_OUTCOME_FOR_VENUE_SCOPE",
                    severity="error",
                    stage_owner=STAGE_DGP_OR_CODE,
                    message=f"Outcome `{outcome_var}` on `{dataset_id}` is out of scope for {profile.full_name}.",
                    observed=outcome_var,
                    target=f"not in {sorted(disallowed_outcomes)}",
                )
            )

        # Check public-use vs restricted-use fabrication (e.g., M3 claiming restricted-use on hsls09_public)
        if "public" in dataset_id.lower() and re.search(r"in the study['\u2019]s restricted-use data", pdf_text or tex, re.IGNORECASE):
            findings.append(
                VenueParityFinding(
                    code="PUBLIC_USE_DATASET_MISLABELED_RESTRICTED",
                    severity="error",
                    stage_owner=STAGE_PROSE_SYNTHESIS,
                    message=f"Prose claims variables come from restricted-use data files when dataset `{dataset_id}` is public-use.",
                    observed="restricted-use claim on public dataset",
                    target="Accurate public-use dataset provenance",
                )
            )

        # --- 10. Display typography, pidgin labels, & numeric formatting hygiene ---
        table_blocks = "\n".join(
            re.findall(r"\\begin\{(?:table|longtable|threeparttable)\*?\}.*?\\end\{(?:table|longtable|threeparttable)\*?\}", expanded_tex, re.DOTALL)
        )
        visible_table_blocks = re.sub(
            r"\\(?:val|label|ref|eqref|input|includegraphics|cite[a-z]*\*?)\{[^{}]*\}",
            " ",
            table_blocks,
        )
        pidgin_hits = sorted(set(_PIDGIN_DISPLAY_PATTERN.findall(visible_table_blocks + "\n" + pdf_text)))
        if pidgin_hits:
            findings.append(
                VenueParityFinding(
                    code="PIDGIN_SNAKE_CASE_TITLE_LABELS_IN_DISPLAYS",
                    severity="error",
                    stage_owner=STAGE_DISPLAY_GRAPHICS,
                    message=f"Tables/figures contain naive snake_case-titleized pidgin labels instead of canonical acronyms: {pidgin_hits[:6]}.",
                    observed=pidgin_hits[:8],
                    target="Canonical display_short_label / display_full_label strings",
                )
            )
        raw_snake_hits = sorted(set(_RAW_SNAKE_IN_DISPLAY_PATTERN.findall(visible_table_blocks)))
        if raw_snake_hits:
            findings.append(
                VenueParityFinding(
                    code="RAW_CODE_IDENTIFIERS_IN_TABLES",
                    severity="error",
                    stage_owner=STAGE_DISPLAY_GRAPHICS,
                    message=f"Tables/notes expose raw pipeline or dataset code identifiers: {raw_snake_hits[:6]}.",
                    observed=raw_snake_hits[:8],
                    target="Human-readable dataset and estimand names",
                )
            )

        def _repl_macro(match: re.Match[str]) -> str:
            return macro_map.get(match.group(1).strip(), match.group(0))

        macro_expanded_tex = re.sub(r"\\val\{([^}]+)\}", _repl_macro, expanded_tex)
        combined_surface = f"{abs_plain}\n{pdf_text}\n{macro_expanded_tex}"
        if re.search(r"(?:-|\u2212)0\.0000\b", combined_surface):
            findings.append(
                VenueParityFinding(
                    code="SIGNED_NEGATIVE_ZERO_IN_PROSE",
                    severity="error",
                    stage_owner=STAGE_PROSE_SYNTHESIS,
                    message="Rendered text prints signed negative zero (`-0.0000`) due to unscaled fixed-decimal truncation.",
                    observed="-0.0000",
                    target="Scaled scientific units (`x 10^-3`) or unsigned `0.000`",
                )
            )
        if re.search(r"\b\d+\.000\s+non-converged\s+replications\b", combined_surface, re.IGNORECASE):
            findings.append(
                VenueParityFinding(
                    code="INTEGER_COUNT_PRINTED_AS_DECIMAL",
                    severity="error",
                    stage_owner=STAGE_PROSE_SYNTHESIS,
                    message="Integer replication count is formatted as a 3-decimal float (`0.000 non-converged replications`).",
                    observed="0.000 non-converged replications",
                    target="Integer formatting (`0 non-converged replications`)",
                )
            )
        if (
            "shows the association is fragile" in combined_surface
            and "not a verdict that a result is fragile" in combined_surface
        ):
            findings.append(
                VenueParityFinding(
                    code="SELF_CONTRADICTORY_PATCH_SCAR_IN_PROSE",
                    severity="error",
                    stage_owner=STAGE_PROSE_SYNTHESIS,
                    message="Abstract/body contains self-contradictory E-value fragility sentences produced by automated patch injection.",
                    observed="fragile vs not-fragile self-contradiction",
                    target="Internally coherent sensitivity interpretation",
                )
            )

        # --- 11. Open-science replication package & code vignette ---
        rep_dir = rdir / "replication_package"
        has_rep_pkg = (rep_dir / "README.md").is_file()
        if rigor.get("open_code_expected", False) and not has_rep_pkg:
            findings.append(
                VenueParityFinding(
                    code="MISSING_OPEN_SCIENCE_REPLICATION_PACKAGE",
                    severity="warning",
                    stage_owner=STAGE_OPEN_SCIENCE,
                    message=f"Real {profile.full_name} papers routinely include open code/replication materials (80%-100%), but `replication_package/README.md` is absent.",
                    observed=False,
                    target=True,
                )
            )
        if rigor.get("requires_code_vignette", False) and not re.search(r"\\begin\{(?:lstlisting|verbatim)\}", expanded_tex):
            findings.append(
                VenueParityFinding(
                    code="MISSING_SOFTWARE_WORKFLOW_CODE_VIGNETTE",
                    severity="error",
                    stage_owner=STAGE_OPEN_SCIENCE,
                    message=f"{profile.full_name} software/methods workflows require an inline or appendix runnable code vignette.",
                    observed=False,
                    target=True,
                )
            )

        # --- Aggregate score & stage routing ---
        n_err = sum(1 for f in findings if f.severity == "error")
        n_warn = sum(1 for f in findings if f.severity == "warning")
        parity_score = max(0.0, 10.0 - 1.15 * n_err - 0.35 * n_warn)
        passed = n_err == 0

        routing: dict[str, list[str]] = {}
        for f in findings:
            routing.setdefault(f.stage_owner, []).append(f"{f.code}: {f.message}")

        limitations_delta = [f"[{f.severity.upper()} | {f.stage_owner}] {f.code}: {f.message}" for f in findings]

        metrics = {
            "pages": pdf_pages,
            "abstract_words": abs_words,
            "body_prose_words": body_words,
            "sections": sections,
            "has_dedicated_theory_section": has_theory_section,
            "unique_cited_refs": len(cited_keys),
            "bib_entries": len(bib_entries),
            "display_equations": n_display_eqs,
            "math_escaping_corruptions": len(math_corruptions),
            "tables_rendered": n_tables,
            "figures_rendered": n_figures,
            "orphaned_displays": orphaned_files,
            "n_dgp_cells": n_dgp_cells,
            "replications_executed": reps_exec,
            "target_replications": reps_target,
            "dataset_id": dataset_id,
            "outcome_variable": outcome_var,
            "has_keywords": has_keywords,
            "has_replication_package": has_rep_pkg,
        }
        benchmarks = {
            "abstract_words_max": abs_max,
            "body_words_min": body_min,
            "real_body_words_p25": real_body_p25,
            "real_body_words_median": real_body_median,
            "citation_floor": citation_floor,
            "real_refs_median": venue_refs_median,
            "display_equations_floor": eq_floor,
            "factorial_cells_min": rigor.get("factorial_cells_min", 0),
        }

        report = VenueParityReport(
            venue=venue_key,
            track=track_key,
            run_dir=str(rdir),
            passed=passed,
            parity_score=parity_score,
            paper_pdf_sha256=pdf_sha256,
            metrics=metrics,
            venue_benchmarks=benchmarks,
            findings=findings,
            stage_routing_plan=routing,
            limitations_delta=limitations_delta,
        )
        if write_report and rdir.is_dir():
            out_json = rdir / "venue_parity_report.json"
            out_json.write_text(json.dumps(report.to_dict(), indent=2) + "\n", encoding="utf-8")
        return report

    def _read_dataset_from_spec(self, rdir: Path) -> str:
        for fn in ("research_spec.json", "frozen_empirical_design.json", "data_manifest.json", "gap_memo.json"):
            fp = rdir / fn
            if fp.is_file():
                try:
                    d = json.loads(fp.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    continue
                for k in ("dataset", "dataset_name", "dataset_id", "recommended_dataset"):
                    if d.get(k):
                        return str(d[k])
        return ""

    def _resolve_dataset_domains(self, dataset_id: str) -> set[str]:
        # 1. Check data_registry/datasets/<id>.yaml if present
        candidates = [
            self.datasets_dir / f"{dataset_id}.yaml",
            self.datasets_dir / f"{dataset_id.lower()}.yaml",
        ]
        for cp in candidates:
            if cp.is_file():
                try:
                    y = yaml.safe_load(cp.read_text(encoding="utf-8")) or {}
                except (OSError, yaml.YAMLError):
                    continue
                doms = y.get("allowed_domains") or y.get("domains") or y.get("domain")
                if isinstance(doms, str):
                    return {doms.lower()}
                if isinstance(doms, list) and doms:
                    return {str(x).lower() for x in doms}
        return set(_DATASET_INTRINSIC_DOMAINS.get(dataset_id, set()))


def _opt_int(val: Any) -> int | None:
    if isinstance(val, bool) or val is None:
        return None
    if isinstance(val, (int, float)):
        return int(val)
    return None


def render_venue_comparison_markdown(reports: Sequence[VenueParityReport], title: str = "QMARS Venue-Parity Benchmark & Limitations Report") -> str:
    """Render a multi-study venue comparison scorecard and upstream limitation delta in Markdown."""
    lines = [
        f"# {title}",
        "",
        "| Study Dir | Venue | Track | Parity Score | Verdict | Words (Obs / Real Med) | Abstract (Obs / Cap) | Refs (Obs / Floor) | Eqs (Obs / Floor) | Errors | Warnings |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in reports:
        m = r.metrics
        b = r.venue_benchmarks
        sname = Path(r.run_dir).parent.parent.name if Path(r.run_dir).parent.name == "candidates" else Path(r.run_dir).name
        verdict = "PASS" if r.passed else "FAIL"
        lines.append(
            f"| `{sname}` | `{r.venue}` | `{r.track}` | `{r.parity_score:.2f}/10` | **{verdict}** | "
            f"`{m.get('body_prose_words')}` / `{b.get('real_body_words_median')}` | "
            f"`{m.get('abstract_words')}` / `{b.get('abstract_words_max')}` | "
            f"`{m.get('unique_cited_refs')}` / `{b.get('citation_floor')}` | "
            f"`{m.get('display_equations')}` / `{b.get('display_equations_floor')}` | "
            f"`{r.error_count}` | `{r.warning_count}` |"
        )
    lines.append("")
    lines.append("## Detailed Limitation Diagnosis & Upstream Stage Routing")
    lines.append("")
    for r in reports:
        sname = Path(r.run_dir).parent.parent.name if Path(r.run_dir).parent.name == "candidates" else Path(r.run_dir).name
        lines.append(f"### `{sname}` (`{r.venue}`, score `{r.parity_score:.2f}/10`, `{'PASS' if r.passed else 'FAIL'}`)")
        if not r.findings:
            lines.append("- Zero venue-parity defects detected.")
        else:
            for stage, items in sorted(r.stage_routing_plan.items()):
                lines.append(f"- **Stage Owner `{stage}`:**")
                for it in items:
                    lines.append(f"  - {it}")
        lines.append("")
    return "\n".join(lines)
