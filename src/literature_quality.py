"""Phase 1c/1d section 4-5: literature relevance and source quality.

The Phase 1b case against the corpus was not "too few references" but "the
wrong ones": obscure venues (JETBIS) sat beside a thin dropout-prediction
core. Phase 1c scored every retrieved paper with a logged token-overlap
threshold, dropped off-domain items and flagged low-visibility venues.

Phase 1d section 5 keeps the semantic score as a fallback and adds:

* the relevance judgment in :mod:`src.literature_relevance` (DeepSeek,
  collision rules, tangential cap, thin-pool re-search, seed injection) —
  this module owns the pipeline entry point :func:`filter_and_annotate`
  and delegates to it when the judgment is available;
* OpenAlex venue quality: works count, 2-year mean citedness, h-index and
  DOAJ listing scored against one logged rule, with bottom-tier flags;
* the reference-age distribution and the "no pre-2020 reference" flag
  (F26); and
* loading/selecting the verified foundational seed works from
  `data_registry/literature_seeds.yaml`, plus the out-of-band seed
  verification used by `scripts/seed_references.py`.

The module never invents a paper and never rewrites metadata.
"""
from __future__ import annotations

import json
import os
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Optional

_STOP = {
    "the", "a", "an", "and", "or", "of", "in", "on", "for", "to", "with",
    "by", "from", "is", "are", "was", "were", "be", "this", "that", "these",
    "those", "as", "at", "it", "its", "their", "we", "our", "using", "use",
    "study", "paper", "research", "effect", "effects", "analysis",
}

#: Threshold on the token-overlap score. Calibrated by inspection on the
#: Phase 1b dropout corpus: a paper that shares no content word with the
#: question scores 0; a relevant dropout/self-efficacy paper scores >= .10.
DEFAULT_RELEVANCE_THRESHOLD = 0.05

#: Path of the seed registry (dataset + topic -> verified foundational works).
LITERATURE_SEEDS_PATH = (
    Path(__file__).resolve().parents[1] / "data_registry" / "literature_seeds.yaml"
)

#: OpenAlex endpoint for venue records.
OPENALEX_SOURCES_URL = "https://api.openalex.org/sources"

#: One logged rule, used for every venue so the decision is auditable. A
#: venue is bottom tier when any quantitative signal is below the floor; a
#: missing OpenAlex record is bottom tier because the quality cannot be
#: established. DOAJ listing is reported but is not disqualifying (many
#: legitimate journals are not in DOAJ).
OPENALEX_VENUE_RULE: dict[str, Any] = {
    "works_count_min": 1000,
    "two_yr_mean_citedness_min": 1.0,
    "h_index_min": 20,
    "require_doaj": False,
    "missing_record_is_bottom": True,
    "quantitative_flags": (
        "low_works_count",
        "low_two_yr_mean_citedness",
        "low_h_index",
    ),
    "source": "OpenAlex /sources: summary_stats (2yr_mean_citedness, h_index), "
    "works_count, is_in_doaj",
}

#: The four F27 venues measured by tests and the report.
F27_VENUES: tuple[str, ...] = (
    "International Journal of Research Publication and Reviews",
    "Journal of Artificial Intelligence, Machine Learning and Neural Network",
    "International Journal of Computer Science and Mobile Computing",
    "Zambia ICT Journal",
)

#: Politeness delay between default OpenAlex/Crossref HTTP calls.
_HTTP_DELAY_S = 1.1

_OPENALEX_CACHE: dict[str, Optional[dict[str, Any]]] = {}

VenueFetcher = Callable[[str], Optional[Mapping[str, Any]]]
HttpFetcher = Callable[[str, Optional[Mapping[str, Any]]], tuple[int, str]]


# ---------------------------------------------------------------------------
# Phase 1c semantic relevance (kept as the fallback)
# ---------------------------------------------------------------------------


def _tokens(text: str) -> set[str]:
    return {
        token
        for token in re.findall(r"[a-z][a-z0-9-]{2,}", (text or "").lower())
        if token not in _STOP
    }


def _question_tokens(spec: Mapping[str, Any]) -> set[str]:
    parts = [
        str(spec.get("research_question") or ""),
        str(spec.get("outcome_variable") or spec.get("outcome") or ""),
        str(spec.get("target_population") or ""),
        str(spec.get("task_type") or ""),
    ]
    for key in ("predictor_set", "item_columns", "adjustment_set", "covariates"):
        value = spec.get(key)
        if isinstance(value, list):
            parts.extend(str(item) for item in value)
        elif isinstance(value, str):
            parts.append(value)
    return _tokens(" ".join(parts))


def relevance_score(paper: Mapping[str, Any], question: set[str]) -> float:
    """Share of the question's content words present in title+abstract."""
    if not question:
        return 1.0
    text = _tokens(
        str(paper.get("title") or "") + " " + str(paper.get("abstract") or "")
    )
    if not text:
        return 0.0
    return round(len(text & question) / len(question), 3)


# ---------------------------------------------------------------------------
# PHASE1I section 5.4 (I33 / K17): the domain gate
# ---------------------------------------------------------------------------
#
# "An item is relevant only if its title or abstract is about education,
# learning or the study's construct." The recorded phase-1h pools contained
# items the LLM judgment (or its token-overlap fallback) had labelled relevant
# while they were about myocardial infarction, cancer care, perinatal
# depression, corporate maturity mismatch or natural-gas dependence. That is
# not a threshold to tune: it is a domain boundary, so it is checked
# deterministically here, before the score/judgment ordering decides anything.

#: Terms that mark a work as about education or learning. Kept broad enough for
#: HSLS/ELS constructs (postsecondary access, course-taking, achievement) and
#: narrow enough that clinical/business/finance work does not pass by accident.
#: Education/learning terms that can stand alone as domain evidence.
EDUCATION_DOMAIN_TERMS: tuple[str, ...] = (
    "educational",
    "student",
    "students",
    "learner",
    "learners",
    # "learning" alone is the machine-learning collision (a cardiology paper
    # that uses ML is not about learning); the education senses are phrases.
    "student learning",
    "learning outcomes",
    "learning environment",
    "learning gains",
    "learning analytics",
    "learning disabilities",
    "achievement",
    "classroom",
    "classrooms",
    "teacher",
    "teachers",
    "teaching",
    "curriculum",
    "curricula",
    "instructional",
    "pedagogy",
    "pedagogical",
    "undergraduate",
    "undergraduates",
    "postsecondary",
    # "secondary" alone is a clinical "secondary outcome"; the education
    # senses are phrases.
    "secondary education",
    "secondary school",
    "secondary schools",
    "high school",
    "high-school",
    "k-12",
    "dropout",
    "dropouts",
    "school enrollment",
    "college enrollment",
    "coursework",
    "course-taking",
    "course taking",
    "literacy",
    "numeracy",
    "stem education",
    "stem students",
    "stem field",
)

#: Education words whose single occurrence in an ABSTRACT is not evidence of
#: domain: "levels of education" is a demographic covariate and "American
#: College of Surgeons" is a venue name. They count in the TITLE, or when at
#: least two distinct ones appear in the abstract.
WEAK_EDUCATION_DOMAIN_TERMS: tuple[str, ...] = (
    "education",
    "school",
    "schools",
    "schooling",
    "academic",
    "academics",
    "college",
    "colleges",
    "university",
    "universities",
)

#: Terms that name the constructs the pipeline studies. A measured psychology or
#: mathematics construct is relevant even when the work does not say "school";
#: it is the study's construct, which section 5.4 allows explicitly.
STUDY_CONSTRUCT_TERMS: tuple[str, ...] = (
    # Bare "efficacy" is clinical (treatment efficacy); the study's construct
    # is the self-efficacy family.
    "self-efficacy",
    "self efficacy",
    # Bare "interest" is a conflict-of-interest statement; the education senses
    # are phrases.
    "math interest",
    "mathematics interest",
    "academic interest",
    "student interest",
    "identity",
    "motivation",
    "engagement",
    "belonging",
    "mathematics",
    "math",
    "maths",
    "attendance",
    "attainment",
    "persistence",
    "retention",
    "mindset",
    "self-concept",
    "self concept",
    "stereotype",
    "ap/ib",
    "advanced placement",
)


def _contains_terms(text: str, terms: Iterable[str]) -> list[str]:
    """The terms present in text, by word-boundary/literal match."""
    lowered = " " + " ".join(str(text or "").lower().split()) + " "
    found: list[str] = []
    for term in terms:
        needle = str(term).lower()
        if not needle:
            continue
        if needle in lowered:
            found.append(needle)
    return found


def study_construct_terms(spec: Mapping[str, Any]) -> list[str]:
    """The study-construct terms this spec declares or names.

    The spec's research question, outcome, item/scale fields and explicit
    constructs are scanned for the construct vocabulary above; a spec may also
    declare additional construct phrases directly. Only phrases that appear in
    the spec text count, so this cannot become a generic "everything passes".
    """
    parts: list[str] = []
    for key in (
        "research_question",
        "target_population",
        "outcome",
        "outcome_variable",
        "scale_name",
        "constructs",
        "study_constructs",
        "item_columns",
        "predictor_set",
        "subgroup_analyses",
        "primary_analysis",
    ):
        value = spec.get(key)
        if isinstance(value, list):
            parts.extend(str(item) for item in value)
        elif isinstance(value, dict):
            parts.extend(str(item) for item in value.values())
        elif value is not None:
            parts.append(str(value))
    constructed = _contains_terms(" ".join(parts), STUDY_CONSTRUCT_TERMS)
    explicit: list[str] = []
    for key in ("constructs", "study_constructs"):
        value = spec.get(key)
        if isinstance(value, list):
            explicit.extend(
                str(item).strip().lower() for item in value if str(item).strip()
            )
    return sorted(set(constructed + explicit))


def domain_relevance(
    paper: Mapping[str, Any],
    spec: Mapping[str, Any],
) -> dict[str, Any]:
    """Is this item about education, learning or the study's construct?

    Section 5.4 (I33/K17). Reads title and abstract only -- the fields a
    retrieved record actually carries -- and returns the matched terms and a
    reason, so a dropped item is explainable in the filter report. A record
    with neither field is not relevant: an unverifiable claim about its domain
    is not evidence that it has one.
    """
    title = str(paper.get("title") or "")
    abstract = str(paper.get("abstract") or "")
    text = title + " " + abstract
    strong_title = _contains_terms(title, EDUCATION_DOMAIN_TERMS)
    weak_title = _contains_terms(title, WEAK_EDUCATION_DOMAIN_TERMS)
    strong_abstract = _contains_terms(abstract, EDUCATION_DOMAIN_TERMS)
    weak_abstract = _contains_terms(abstract, WEAK_EDUCATION_DOMAIN_TERMS)
    # A single education word in an abstract is not evidence of domain (a
    # clinical paper reports participants' education level, or names the
    # American College of Surgeons). Title evidence stands alone; abstract
    # evidence needs a strong term or two distinct weak ones.
    education_evidence = (
        strong_title
        + weak_title
        if (strong_title or weak_title)
        else (strong_abstract if strong_abstract else (weak_abstract if len(weak_abstract) >= 2 else []))
    )
    education = education_evidence
    construct = _contains_terms(text, tuple(study_construct_terms(spec)))
    relevant = bool(education or construct)
    if education:
        reason = "title or abstract is about education/learning (" + ", ".join(
            education[:4]
        ) + ")"
    elif construct:
        reason = "title or abstract names the study's construct (" + ", ".join(
            construct[:4]
        ) + ")"
    elif not text.strip():
        reason = "no title or abstract to establish relevance"
    else:
        reason = (
            "title or abstract mentions no education, learning or "
            "study-construct term"
        )
    return {
        "relevant": relevant,
        "education_terms": education,
        "construct_terms": construct,
        "reason": reason,
    }


#: Definition of a complete bibliography entry for the release gate (PHASE1I
#: section 5.4 / I33): identity fields plus a source field, and not marked as
#: unverified. Mirrors the E4 report's definition so the pipeline and the
#: report measure one thing.
BIBLIOGRAPHY_COMPLETE_DEFINITION = (
    "an entry is complete when it carries author, title and year AND at least "
    "one of DOI / venue (journal, booktitle, publisher or institution) AND is "
    "not marked 'UNVERIFIED ... all fields'"
)


def bibliography_entry_completeness(
    entries: Iterable[Mapping[str, Any]],
) -> dict[str, Any]:
    """How many parsed bibliography entries are complete (section 5.4 / I33).

    Entries are the parsed shape from parse_bibliography_entries (fields set,
    comment text, type). Returns the counts, the definition, and the keys and
    missing fields of every incomplete entry so the caller can drop them.
    """
    rows = list(entries or [])
    n_complete = 0
    n_unverified_misc = 0
    incomplete: list[dict[str, Any]] = []
    for entry in rows:
        fields = {str(field).lower() for field in (entry.get("fields") or [])}
        comment = str(entry.get("comment") or "")
        marked_unverified = "all fields" in comment
        if str(entry.get("type") or "").lower() == "misc" and marked_unverified:
            n_unverified_misc += 1
        has_identity = {"author", "title", "year"} <= fields
        has_source = bool(
            {"doi", "journal", "booktitle", "publisher", "institution"} & fields
        )
        missing = []
        if not has_identity:
            missing.append("author/title/year")
        if not has_source:
            missing.append("doi/venue")
        if marked_unverified:
            missing.append("unverified all fields")
        if has_identity and has_source and not marked_unverified:
            n_complete += 1
        else:
            incomplete.append(
                {
                    "key": entry.get("key"),
                    "type": entry.get("type"),
                    "field_count": len(fields),
                    "missing": missing,
                }
            )
    n = len(rows)
    return {
        "n_entries": n,
        "n_complete": n_complete,
        "share": round(n_complete / n, 4) if n else None,
        "n_unverified_misc": n_unverified_misc,
        "n_incomplete": len(incomplete),
        "incomplete": incomplete,
        "definition": BIBLIOGRAPHY_COMPLETE_DEFINITION,
    }


def _has_doi(paper: Mapping[str, Any]) -> bool:
    if paper.get("doi"):
        return True
    external = paper.get("externalIds") or {}
    return bool(external.get("DOI"))


def venue_quality(paper: Mapping[str, Any]) -> dict[str, Any]:
    venue = str(paper.get("venue") or "").strip()
    flags = []
    if not _has_doi(paper):
        flags.append("no_doi")
    if not venue:
        flags.append("no_venue")
    if paper.get("year") is None:
        flags.append("no_year")
    if len(venue) <= 8 and venue and venue.upper() == venue and " " not in venue:
        # Acronyms are normal (JEDM, AERA); a single-token all-caps venue with
        # no DOI is the low-visibility shape worth flagging.
        if not _has_doi(paper):
            flags.append("low_visibility_venue")
    return {"venue": venue, "has_doi": _has_doi(paper), "flags": sorted(set(flags))}


# ---------------------------------------------------------------------------
# Relevance judgment wiring (section 5)
# ---------------------------------------------------------------------------


def _python_network_defaults_enabled() -> bool:
    """Whether the default LLM/OpenAlex paths may run.

    Mirrors src.literature_relevance.network_defaults_enabled: inside pytest
    or when EDMARS_OFFLINE / EDMARS_LITERATURE_JUDGE is off, defaults are
    disabled so the test suite stays hermetic.
    """
    from src.literature_relevance import network_defaults_enabled

    return network_defaults_enabled()


def _constructs_from_spec(spec: Mapping[str, Any]) -> list[str]:
    constructs: list[str] = []
    for key in ("constructs", "predictor_labels", "item_columns", "predictor_set"):
        value = spec.get(key)
        if isinstance(value, list):
            constructs.extend(str(item) for item in value if item)
    for key in ("outcome", "outcome_variable", "target_population"):
        value = spec.get(key)
        if isinstance(value, str) and value:
            constructs.append(value)
        elif isinstance(value, Mapping):
            definition = value.get("definition") or value.get("variable")
            if definition:
                constructs.append(str(definition))
    return constructs


def _load_literature_config(config: Optional[Mapping[str, Any]]) -> dict[str, Any]:
    if config and isinstance(config, Mapping):
        return dict(config.get("literature") or {})
    from src.literature_relevance import load_pipeline_config

    return dict((load_pipeline_config().get("literature") or {}))


def load_literature_seeds(
    path: Optional[Path | str] = None,
) -> dict[str, Any]:
    """Load data_registry/literature_seeds.yaml; empty dict on absence/error."""
    seed_path = Path(path) if path is not None else LITERATURE_SEEDS_PATH
    try:
        import yaml

        if not seed_path.exists():
            return {}
        data = yaml.safe_load(seed_path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:  # noqa: BLE001 - a broken seed file must not stop a run
        return {}


def _topic_matches(topic: Mapping[str, Any], text: str) -> bool:
    keywords = topic.get("keywords") or []
    if not keywords:
        return False
    haystack = " " + re.sub(r"[^a-z0-9]+", " ", (text or "").lower()).strip() + " "
    for keyword in keywords:
        needle = " " + re.sub(r"[^a-z0-9]+", " ", str(keyword).lower()).strip() + " "
        if needle.strip() and needle in haystack:
            return True
    return False


def _spec_variable_names(spec: Mapping[str, Any]) -> list[str]:
    """Extract variable names from a research spec.

    The ProblemFormulator writes predictor_set entries as objects
    ({"variable": "X1MTHEFF", "rationale": ...}) but older specs and tests
    write plain strings; both shapes must be understood. item_columns,
    covariates and adjustment_set are read the same way.
    """
    names: list[str] = []

    def _add(value: Any) -> None:
        if isinstance(value, str):
            names.append(value)
        elif isinstance(value, Mapping):
            for key in ("variable", "name", "column", "id", "code"):
                candidate = value.get(key)
                if isinstance(candidate, str):
                    names.append(candidate)

    for key in (
        "predictor_set",
        "item_columns",
        "covariates",
        "adjustment_set",
        "rule_covariates",
    ):
        value = spec.get(key)
        if isinstance(value, list):
            for item in value:
                _add(item)
        elif isinstance(value, (str, Mapping)):
            _add(value)
    _add(spec.get("outcome_variable"))
    return names


def _infer_dataset(spec: Mapping[str, Any], datasets: Mapping[str, Any]) -> str:
    """Infer the dataset from variable-name prefixes when the spec omits it.

    The ProblemFormulator's research_spec carries predictor and outcome
    variable names but not always a dataset field. Each dataset in the seed
    registry may declare variable_prefixes (e.g. X1/S1 for HSLS:09); the
    dataset with the most matching variable names wins. When nothing matches,
    no dataset is inferred: a spec for another dataset never silently
    receives seeds from the wrong file.
    """
    if not datasets:
        return ""
    names = _spec_variable_names(spec)
    best_name, best_hits = "", 0
    for dataset_name, dataset_block in datasets.items():
        prefixes = [
            str(prefix).upper()
            for prefix in (dataset_block.get("variable_prefixes") or [])
        ]
        hits = sum(
            1 for name in names if name and any(name.upper().startswith(p) for p in prefixes)
        )
        if hits > best_hits:
            best_name, best_hits = str(dataset_name), hits
    return best_name if best_hits else ""


def seed_works_for_spec(
    spec: Mapping[str, Any],
    *,
    payload: Optional[Mapping[str, Any]] = None,
    path: Optional[Path | str] = None,
    max_works: int = 20,
) -> list[dict[str, Any]]:
    """Verified seed works relevant to a research spec's dataset and topic.

    The dataset is taken from the spec when present and inferred from the
    variable-name prefixes otherwise (see _infer_dataset). A dataset's topics
    are selected by keyword overlap with the spec text; a dataset with no
    matching topic contributes nothing (rather than every seed). Only works
    whose verification.status is "verified" are returned.
    """
    data = dict(payload) if payload is not None else load_literature_seeds(path)
    if str(data.get("schema") or "") == "literature_seeds_v2":
        # Phase 1e section 5.1: the shipped registry is topic/method keyed.
        # This public function keeps its name for callers (ProblemFormulator,
        # scripts, tests) and returns the same record shape seed_to_paper and
        # filter_literature consume.
        from src.literature_seeds import select_seeds

        return select_seeds(spec, payload=data, max_seeds=max_works)
    datasets = data.get("datasets") or {}
    dataset = str(
        spec.get("dataset")
        or spec.get("dataset_name")
        or spec.get("dataset_id")
        or ""
    ).strip()
    if not dataset:
        dataset = _infer_dataset(spec, datasets)
    if not dataset or dataset not in datasets:
        return []
    text = " ".join(
        str(spec.get(key) or "")
        for key in ("research_question", "outcome", "outcome_variable", "task_type")
    )
    text += " " + " ".join(
        str(item) for item in (spec.get("predictor_set") or []) if item
    )
    selected: list[dict[str, Any]] = []
    seen: set[str] = set()
    for topic in datasets[dataset].get("topics") or []:
        if not _topic_matches(topic, text):
            continue
        for work in topic.get("seed_works") or []:
            verification = work.get("verification") or {}
            if str(verification.get("status") or "") != "verified":
                continue
            work_id = str(work.get("id") or work.get("title") or "")
            if not work_id or work_id in seen:
                continue
            seen.add(work_id)
            selected.append(dict(work))
            if len(selected) >= max_works:
                return selected
    return selected


def venue_substitutions(payload: Optional[Mapping[str, Any]] = None) -> list[dict[str, Any]]:
    """The logged low-visibility-venue -> stronger-source substitutions."""
    data = dict(payload) if payload is not None else load_literature_seeds()
    substitutions = data.get("venue_substitutions") or []
    return [dict(item) for item in substitutions if isinstance(item, Mapping)]


# ---------------------------------------------------------------------------
# OpenAlex venue quality (section 5)
# ---------------------------------------------------------------------------


def _default_http(url: str, params: Optional[Mapping[str, Any]] = None) -> tuple[int, str]:
    """Polite requests+certifi GET used by the default fetchers."""
    if not _python_network_defaults_enabled():
        raise RuntimeError(
            "network defaults are disabled (pytest or EDMARS_OFFLINE); "
            "inject a fetcher instead"
        )
    import certifi
    import requests

    time.sleep(_HTTP_DELAY_S)
    response = requests.get(
        url,
        params=dict(params or {}),
        timeout=40,
        verify=certifi.where(),
        headers={
            "User-Agent": "edmars-literature/1.0 (mailto:edmars-literature@example.org)"
        },
    )
    return response.status_code, response.text


def _default_openalex_fetch(name: str) -> Optional[Mapping[str, Any]]:
    """Fetch the best OpenAlex /sources record for a venue name."""
    cache_key = re.sub(r"[^a-z0-9]+", " ", name.lower()).strip()
    if cache_key in _OPENALEX_CACHE:
        return _OPENALEX_CACHE[cache_key]
    status, body = _default_http(
        OPENALEX_SOURCES_URL, {"search": name, "per_page": 5}
    )
    if status != 200:
        return None
    try:
        items = json.loads(body).get("results") or []
    except ValueError:
        return None
    if not items:
        _OPENALEX_CACHE[cache_key] = None
        return None

    def _jac(a: str, b: str) -> float:
        ta = {t for t in re.findall(r"[a-z0-9]+", (a or "").lower()) if len(t) > 2}
        tb = {t for t in re.findall(r"[a-z0-9]+", (b or "").lower()) if len(t) > 2}
        return len(ta & tb) / max(1, len(ta | tb))

    best = max(items, key=lambda item: _jac(name, str(item.get("display_name") or "")))
    _OPENALEX_CACHE[cache_key] = best
    return best


def venue_rule_description() -> dict[str, Any]:
    """The logged venue rule, copied into every report."""
    return {**OPENALEX_VENUE_RULE, "quantitative_flags": list(
        OPENALEX_VENUE_RULE["quantitative_flags"]
    )}


def score_venue(
    name: str, *, fetch: Optional[VenueFetcher] = None
) -> dict[str, Any]:
    """Score one venue against the logged OpenAlex rule.

    Injectable fetch (name -> OpenAlex source record or None) keeps this
    offline-testable; the default fetcher is polite, certifi-verified and
    cached per process.
    """
    venue = str(name or "").strip()
    fetcher = fetch or _default_openalex_fetch
    record = fetcher(venue) if venue else None
    flags: list[str] = []
    metrics: dict[str, Any] = {
        "works_count": None,
        "two_yr_mean_citedness": None,
        "h_index": None,
        "i10_index": None,
        "is_in_doaj": None,
    }
    matched_name = ""
    openalex_id = ""
    if not record:
        flags.append("openalex_missing")
    else:
        matched_name = str(record.get("display_name") or "")
        openalex_id = str(record.get("id") or "")
        stats = record.get("summary_stats") or {}
        metrics = {
            "works_count": record.get("works_count"),
            "two_yr_mean_citedness": stats.get("2yr_mean_citedness"),
            "h_index": stats.get("h_index"),
            "i10_index": stats.get("i10_index"),
            "is_in_doaj": record.get("is_in_doaj"),
        }
        rule = OPENALEX_VENUE_RULE
        works = metrics["works_count"]
        citedness = metrics["two_yr_mean_citedness"]
        h_index = metrics["h_index"]
        if isinstance(works, (int, float)) and works < rule["works_count_min"]:
            flags.append("low_works_count")
        if isinstance(citedness, (int, float)) and (
            citedness < rule["two_yr_mean_citedness_min"]
        ):
            flags.append("low_two_yr_mean_citedness")
        if isinstance(h_index, (int, float)) and h_index < rule["h_index_min"]:
            flags.append("low_h_index")
        if metrics["is_in_doaj"] is False:
            flags.append("not_in_doaj")
    quantitative = [flag for flag in flags if flag in OPENALEX_VENUE_RULE["quantitative_flags"]]
    bottom_tier = bool(quantitative) or (
        "openalex_missing" in flags and OPENALEX_VENUE_RULE["missing_record_is_bottom"]
    )
    return {
        "venue": venue,
        "matched_name": matched_name,
        "openalex_id": openalex_id,
        "metrics": metrics,
        "flags": flags,
        "bottom_tier": bottom_tier,
        "rule": venue_rule_description(),
    }


def score_venues(
    names: Iterable[str],
    *,
    fetch: Optional[VenueFetcher] = None,
    max_venues: int = 12,
) -> dict[str, dict[str, Any]]:
    """Score up to max_venues unique venues (report-capped to bound cost)."""
    scored: dict[str, dict[str, Any]] = {}
    for name in names:
        venue = str(name or "").strip()
        if not venue or venue in scored:
            continue
        if len(scored) >= max_venues:
            break
        scored[venue] = score_venue(venue, fetch=fetch)
    return scored


def bottom_tier_venues(venue_report: Mapping[str, Mapping[str, Any]]) -> list[dict[str, Any]]:
    return [
        dict(score)
        for score in venue_report.values()
        if bool(score.get("bottom_tier"))
    ]


# ---------------------------------------------------------------------------
# Reference age (F26)
# ---------------------------------------------------------------------------


def _year_of(paper: Mapping[str, Any]) -> Optional[int]:
    raw = paper.get("year")
    try:
        year = int(raw)
    except (TypeError, ValueError):
        return None
    return year if 1900 <= year <= 2100 else None


def reference_age_distribution(papers: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """Age distribution of a reference list, with the pre-2020 count."""
    years = [year for year in (_year_of(paper) for paper in papers) if year is not None]
    by_year: dict[int, int] = {}
    by_decade: dict[str, int] = {}
    for year in years:
        by_year[year] = by_year.get(year, 0) + 1
        decade = str((year // 10) * 10) + "s"
        by_decade[decade] = by_decade.get(decade, 0) + 1
    n = len(years)
    pre_2020 = sum(1 for year in years if year < 2020)
    ordered = sorted(years)
    median = None
    if ordered:
        middle = len(ordered) // 2
        median = (
            ordered[middle]
            if len(ordered) % 2
            else (ordered[middle - 1] + ordered[middle]) / 2
        )
    return {
        "n": n,
        "n_with_year": n,
        "by_year": dict(sorted(by_year.items())),
        "by_decade": dict(sorted(by_decade.items())),
        "pre_2020": pre_2020,
        "share_pre_2020": round(pre_2020 / n, 3) if n else 0.0,
        "oldest_year": ordered[0] if ordered else None,
        "newest_year": ordered[-1] if ordered else None,
        "median_year": median,
    }


def reference_recency_flag(
    papers: Iterable[Mapping[str, Any]], *, cutoff: int = 2020
) -> dict[str, Any]:
    """Flag a reference list with no work published before the cutoff (F26)."""
    paper_list = list(papers)
    years = [year for year in (_year_of(paper) for paper in paper_list) if year is not None]
    before = [year for year in years if year < cutoff]
    return {
        "cutoff": cutoff,
        "n": len(years),
        "n_before_cutoff": len(before),
        "no_pre_2020_reference": bool(years) and not before,
        "oldest_year": min(years) if years else None,
        "newest_year": max(years) if years else None,
    }


def assess_reference_age(papers: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """One combined age/recency block for a report."""
    paper_list = list(papers)
    return {
        "age": reference_age_distribution(paper_list),
        "recency": reference_recency_flag(paper_list),
    }


# ---------------------------------------------------------------------------
# Fixture checks: deterministic reference age and venue quality (F26 / F27)
# ---------------------------------------------------------------------------

#: Venues measured as low-visibility in the p1j dropout r1 corpus (F27) with
#: the OpenAlex rule above on 2026-11-01. Kept as a static, offline list so
#: the fixture check is deterministic; the live OpenAlex scorer above is the
#: general path and this list is the frozen evidence the check asserts on.
LOW_VISIBILITY_VENUES: tuple[str, ...] = (
    "International Journal of Research Publication and Reviews",
    "Journal of Artificial Intelligence, Machine Learning and Neural Network",
    "International Journal of Computer Science and Mobile Computing",
    "Zambia ICT Journal",
    "Intelligent Methods in Engineering Sciences",
    "International Journal of Global Perspectives in Academic Research",
    "JUITA Jurnal Informatika",
    "Journal of Elementary and Secondary School",
    "ACADEME University of Bohol Graduate School and Professional Studies",
)

#: Frozen OpenAlex /sources measurements for the four venues the owner named
#: in F27 (retrieved 2026-11-01); used only to enrich the finding message.
F27_OPENALEX_EVIDENCE: dict[str, dict[str, Any]] = {
    "International Journal of Research Publication and Reviews": {
        "works_count": 11666,
        "two_yr_mean_citedness": 0.421,
        "h_index": 30,
        "is_in_doaj": False,
    },
    "Journal of Artificial Intelligence, Machine Learning and Neural Network": {
        "works_count": 207,
        "two_yr_mean_citedness": 1.205,
        "h_index": 13,
        "is_in_doaj": False,
    },
    "International Journal of Computer Science and Mobile Computing": {
        "works_count": 815,
        "two_yr_mean_citedness": 0.697,
        "h_index": 16,
        "is_in_doaj": False,
    },
    "Zambia ICT Journal": {
        "works_count": 102,
        "two_yr_mean_citedness": 0.5,
        "h_index": 8,
        "is_in_doaj": False,
    },
}

#: Year before which at least one reference must exist (F26).
RECENCY_FLOOR_YEAR = 2020

_BIB_ENTRY_RE = re.compile(r"@\w+\s*\{\s*([^,]+),", re.IGNORECASE)
_BIB_FIELD_RE = re.compile(r"(\w+)\s*=\s*(\{[^{}]*\}|\"[^\"]*\"|[^,\n]+)")


def _normalize_venue_name(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (name or "").lower()).strip()


_NORMALIZED_LOW_VISIBILITY = {
    _normalize_venue_name(venue) for venue in LOW_VISIBILITY_VENUES
}


def _bib_venue(entry_chunk: str) -> str:
    for match in _BIB_FIELD_RE.finditer(entry_chunk):
        if match.group(1).lower() in {"journal", "booktitle"}:
            value = match.group(2).strip()
            if value.startswith("{") and value.endswith("}"):
                value = value[1:-1]
            elif value.startswith('"') and value.endswith('"'):
                value = value[1:-1]
            return re.sub(r"\s+", " ", value).strip()
    return ""


def audit_references_file(path: str) -> list[dict[str, Any]]:
    """Deterministic F26/F27 findings for one references.bib file.

    Produces two finding codes:

    * no_pre2020_references -- the bibliography has no work published before
      2020 (F26), with the year histogram in the finding;
    * low_visibility_venue -- a reference appears in a venue on the static
      low-visibility list measured with the OpenAlex rule (F27), with the
      venue's frozen metrics in the finding when it is one of the four
      venues the owner named.

    The function reads only the file; it never calls the network. It is the
    producer scripts/fixture_recall.py imports (see _literature_checks).
    """
    text = Path(path).read_text(encoding="utf-8", errors="replace")
    findings: list[dict[str, Any]] = []

    # --- F26: reference age -------------------------------------------------
    years: list[int] = []
    for match in re.finditer(
        r"^\s*year\s*=\s*\{?(\d{4})\}?", text, re.MULTILINE
    ):
        years.append(int(match.group(1)))
    if len(years) >= 5:
        histogram: dict[int, int] = {}
        for year in years:
            histogram[year] = histogram.get(year, 0) + 1
        pre_floor = [year for year in years if year < RECENCY_FLOOR_YEAR]
        if not pre_floor:
            findings.append(
                {
                    "code": "no_pre2020_references",
                    "where": str(path),
                    "snippet": "references.bib year = {2024|2025|2026}",
                    "message": (
                        "reference list has no work published before "
                        + str(RECENCY_FLOOR_YEAR)
                        + ": n="
                        + str(len(years))
                        + ", oldest="
                        + str(min(years))
                        + ", by_year="
                        + str(dict(sorted(histogram.items())))
                    ),
                    "detail": (
                        "recency skew: every retrieved work is recent, so no "
                        "foundational work is cited; seed the literature, "
                        "not only the queries"
                    ),
                    "n": len(years),
                    "oldest_year": min(years),
                    "newest_year": max(years),
                    "by_year": dict(sorted(histogram.items())),
                }
            )

    # --- F27: low-visibility venues ----------------------------------------
    venues: dict[str, list[str]] = {}
    for entry in _BIB_ENTRY_RE.finditer(text):
        key = entry.group(1).strip()
        start = entry.end()
        end = text.find("\n@", start)
        chunk = text[start: end if end != -1 else len(text)]
        venue = _bib_venue(chunk)
        normalized = _normalize_venue_name(venue)
        if normalized and normalized in _NORMALIZED_LOW_VISIBILITY:
            venues.setdefault(venue, []).append(key)
    for venue, keys in venues.items():
        evidence = F27_OPENALEX_EVIDENCE.get(venue)
        if evidence:
            metrics = (
                "OpenAlex h_index="
                + str(evidence["h_index"])
                + ", 2yr_mean_citedness="
                + str(evidence["two_yr_mean_citedness"])
                + ", works_count="
                + str(evidence["works_count"])
                + ", is_in_doaj="
                + str(evidence["is_in_doaj"])
            )
        else:
            metrics = "on the measured low-visibility venue list"
        findings.append(
            {
                "code": "low_visibility_venue",
                "where": str(path),
                "snippet": venue,
                "message": (
                    "low-visibility venue '"
                    + venue
                    + "' ("
                    + metrics
                    + "); "
                    + str(len(keys))
                    + " reference(s): "
                    + ", ".join(keys[:5])
                ),
                "detail": (
                    "a DOI does not make a venue credible; score venues by "
                    "works count, citedness, h-index and DOAJ listing, and "
                    "replace a weaker source when a stronger one makes the "
                    "same point"
                ),
                "venue": venue,
                "keys": keys,
                "n": len(keys),
                "openalex": evidence,
            }
        )
    return findings


# ---------------------------------------------------------------------------
# Seed verification (used by scripts/seed_references.py)
# ---------------------------------------------------------------------------

_SEED_TITLE_THRESHOLD = 0.80


def _norm_title(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (text or "").lower()).strip()


def title_similarity(a: str, b: str) -> float:
    """Jaccard similarity on title tokens (0..1)."""
    ta = {t for t in _norm_title(a).split() if len(t) > 2}
    tb = {t for t in _norm_title(b).split() if len(t) > 2}
    if not ta or not tb:
        return 0.0
    return round(len(ta & tb) / max(1, len(ta | tb)), 3)


def _crossref_title(http: HttpFetcher, doi: str) -> dict[str, Any]:
    status, body = http("https://api.crossref.org/works/" + doi, None)
    if status != 200:
        return {"source": "crossref_doi", "status": "http_" + str(status)}
    try:
        message = json.loads(body)["message"]
    except (ValueError, KeyError):
        return {"source": "crossref_doi", "status": "unparsable"}
    titles = message.get("title") or []
    return {
        "source": "crossref_doi",
        "status": "ok",
        "title": titles[0] if titles else "",
        "doi": message.get("DOI"),
        "type": message.get("type"),
    }


def _openalex_doi(http: HttpFetcher, doi: str) -> dict[str, Any]:
    status, body = http(
        "https://api.openalex.org/works/https://doi.org/" + doi, None
    )
    if status != 200:
        return {"source": "openalex_doi", "status": "http_" + str(status)}
    try:
        item = json.loads(body)
    except ValueError:
        return {"source": "openalex_doi", "status": "unparsable"}
    return {
        "source": "openalex_doi",
        "status": "ok",
        "title": item.get("title") or "",
        "id": item.get("id"),
    }


def _openalex_title(http: HttpFetcher, title: str) -> dict[str, Any]:
    status, body = http(
        "https://api.openalex.org/works", {"search": title, "per_page": 5}
    )
    if status != 200:
        return {"source": "openalex_search", "status": "http_" + str(status)}
    try:
        items = json.loads(body).get("results") or []
    except ValueError:
        return {"source": "openalex_search", "status": "unparsable"}
    if not items:
        return {"source": "openalex_search", "status": "no_results"}
    best = max(items, key=lambda item: title_similarity(title, item.get("title") or ""))
    return {
        "source": "openalex_search",
        "status": "ok",
        "title": best.get("title") or "",
        "id": best.get("id"),
        "year": best.get("publication_year"),
    }


def _openalex_isbn(http: HttpFetcher, isbn: str) -> dict[str, Any]:
    status, body = http(
        "https://api.openalex.org/works", {"filter": "isbn:" + isbn, "per_page": 3}
    )
    if status != 200:
        return {"source": "openalex_isbn", "status": "http_" + str(status)}
    try:
        items = json.loads(body).get("results") or []
    except ValueError:
        return {"source": "openalex_isbn", "status": "unparsable"}
    if not items:
        return {"source": "openalex_isbn", "status": "no_results"}
    return {
        "source": "openalex_isbn",
        "status": "ok",
        "title": items[0].get("title") or "",
        "id": items[0].get("id"),
    }


def _openlibrary_isbn(http: HttpFetcher, isbn: str) -> dict[str, Any]:
    status, body = http(
        "https://openlibrary.org/api/books",
        {"bibkeys": "ISBN:" + isbn, "format": "json", "jscmd": "data"},
    )
    if status != 200:
        return {"source": "openlibrary_isbn", "status": "http_" + str(status)}
    try:
        record = json.loads(body).get("ISBN:" + isbn)
    except ValueError:
        return {"source": "openlibrary_isbn", "status": "unparsable"}
    if not record:
        return {"source": "openlibrary_isbn", "status": "no_record"}
    return {
        "source": "openlibrary_isbn",
        "status": "ok",
        "title": record.get("title") or "",
        "key": record.get("key"),
    }


def verify_seed_work(
    work: Mapping[str, Any],
    *,
    http: Optional[HttpFetcher] = None,
) -> dict[str, Any]:
    """Verify one seed record against Crossref / OpenAlex / OpenLibrary.

    A record is verified when any consulted source returns a title whose
    Jaccard similarity to the seed title is at least 0.80 (the same
    threshold the citation verifier uses). The default HTTP is polite,
    certifi-verified and disabled under pytest/offline; tests inject a
    fetcher.

    Returns a copy of the work with date-stamped checks and a
    verification: {status, source, similarity, checked_at} block.
    """
    fetcher = http or _default_http
    title = str(work.get("title") or "").strip()
    checks: list[dict[str, Any]] = []
    if not title:
        checks.append({"source": "record", "status": "missing_title"})
    doi = re.sub(r"\\", "", str(work.get("doi") or "")).strip()
    isbn = re.sub(r"[^0-9Xx]", "", str(work.get("isbn") or "")).strip()
    openalex_id = str(work.get("openalex_id") or "").strip()
    if title and doi:
        checks.append(_crossref_title(fetcher, doi))
        checks.append(_openalex_doi(fetcher, doi))
    if title and isbn:
        checks.append(_openalex_isbn(fetcher, isbn))
        checks.append(_openlibrary_isbn(fetcher, isbn))
    if title and openalex_id:
        status, body = fetcher("https://api.openalex.org/works/" + openalex_id, None)
        if status == 200:
            try:
                item = json.loads(body)
                checks.append(
                    {
                        "source": "openalex_id",
                        "status": "ok",
                        "title": item.get("title") or "",
                        "id": item.get("id"),
                    }
                )
            except ValueError:
                checks.append({"source": "openalex_id", "status": "unparsable"})
        else:
            checks.append({"source": "openalex_id", "status": "http_" + str(status)})
    if title and not doi and not isbn and not openalex_id:
        checks.append(_openalex_title(fetcher, title))
    if title and doi and not any(check.get("status") == "ok" for check in checks):
        # A bad DOI must not hide a record that OpenAlex indexes by title.
        checks.append(_openalex_title(fetcher, title))
    for check in checks:
        if check.get("status") == "ok":
            check["similarity"] = title_similarity(title, str(check.get("title") or ""))
    best = max([check.get("similarity") or 0.0 for check in checks] or [0.0])
    ok_checks = [check for check in checks if check.get("status") == "ok"]
    best_check = max(ok_checks, key=lambda c: c.get("similarity") or 0.0) if ok_checks else None
    verified = bool(best_check) and (best_check.get("similarity") or 0.0) >= _SEED_TITLE_THRESHOLD
    return {
        **dict(work),
        "checks": checks,
        "best_similarity": best,
        "verification": {
            "status": "verified" if verified else "unverifiable",
            "source": (best_check or {}).get("source"),
            "similarity": (best_check or {}).get("similarity"),
            "checked_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "threshold": _SEED_TITLE_THRESHOLD,
        },
    }


# ---------------------------------------------------------------------------
# The pipeline entry point
# ---------------------------------------------------------------------------


def _merge_seed_works(
    payload: Mapping[str, Any],
    spec: Mapping[str, Any],
    config: Optional[Mapping[str, Any]] = None,
) -> list[dict[str, Any]]:
    """Seed records for one spec: topic/method selection in schema v2.

    The per-dataset registry of Phase 1d (schema literature_seeds_v1) keeps
    working for legacy callers and tests; the shipped registry is
    literature_seeds_v2 and is selected by TOPIC and METHOD (G20).
    """
    schema = str((payload or {}).get("schema") or "")
    if schema == "literature_seeds_v2":
        from src.literature_seeds import select_seeds

        return select_seeds(spec, payload=payload, config=config)
    return seed_works_for_spec(spec, payload=payload)


def filter_and_annotate(
    papers: Iterable[dict[str, Any]],
    spec: dict[str, Any],
    *,
    threshold: float = DEFAULT_RELEVANCE_THRESHOLD,
    seeds: Iterable[str] = (),
    judge: Optional[Callable[[str], str]] = None,
    config: Optional[Mapping[str, Any]] = None,
    search_again: Optional[
        Callable[[str, list[str], int], Iterable[Mapping[str, Any]]]
    ] = None,
    seed_payload: Optional[Mapping[str, Any]] = None,
    output_dir: Optional[str] = None,
    run_guard: Any = None,
    stage: str = "FORMULATING",
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Filter retrieved papers, in the shape the ProblemFormulator expects.

    Phase 1d wiring: when the deep relevance judgment is available (an
    injected judge, or the repo-configured provider outside tests), this
    delegates to :func:`src.literature_relevance.filter_literature` and
    converts the result into the legacy (kept, report) pair. Without a
    judgment the Phase 1c threshold path runs and still injects the verified
    seed works; the legacy title-substring seed argument keeps its Phase 1c
    meaning so existing callers and tests are unchanged.

    The report always carries the keys the Phase 1c call site reads
    (threshold, n_in, n_kept, n_dropped, dropped, low_visibility,
    n_low_visibility, question_terms) and adds judge, reference age,
    venue quality and seed counts.
    """
    from src.literature_relevance import (
        make_llm_judge,
        network_defaults_enabled,
        seed_to_paper,
    )

    paper_list = list(papers)
    legacy_seed_strings = [str(seed) for seed in seeds if str(seed or "").strip()]
    lit_cfg = _load_literature_config(config)
    payload = (
        dict(seed_payload)
        if seed_payload is not None
        else load_literature_seeds()
    )
    seed_records = _merge_seed_works(payload, spec, config)
    judgment_enabled = lit_cfg.get("relevance_judgment", True)
    effective_judge = judge
    if effective_judge is None and judgment_enabled and network_defaults_enabled():
        effective_judge = make_llm_judge(
            config,
            output_dir=output_dir,
            run_guard=run_guard,
            stage=stage,
        )
    use_judgment_path = not legacy_seed_strings and effective_judge is not None

    if use_judgment_path:
        from src.literature_relevance import filter_literature

        result = filter_literature(
            spec,
            _constructs_from_spec(spec),
            paper_list,
            config,
            judge=effective_judge,
            search_again=search_again,
            seeds=seed_records,
            output_dir=output_dir,
            run_guard=run_guard,
            stage=stage,
        )
        kept = result["kept"]
        report = dict(result["report"])
        # PHASE1I section 5.4 (I33/K17): the domain gate runs before any
        # ordering. An item is relevant only if its title or abstract is about
        # education, learning or the study's construct; the recorded pools
        # carried off-domain clinical/business/finance items the judgment had
        # labelled relevant.
        gate_kept: list[dict[str, Any]] = []
        gate_dropped: list[dict[str, Any]] = []
        for paper in kept:
            if paper.get("seeded") or paper.get("seed_reference"):
                gate_kept.append(paper)
                continue
            verdict = domain_relevance(paper, spec)
            if verdict["relevant"]:
                gate_kept.append(paper)
            else:
                gate_dropped.append(
                    {
                        "title": str(paper.get("title") or "")[:160],
                        "reason": "off_domain_rule",
                        "domain": verdict["reason"],
                        "relevance": paper.get("relevance"),
                    }
                )
        if gate_dropped:
            kept = gate_kept
            report["n_kept"] = len(kept)
            report["n_dropped"] = int(report.get("n_dropped") or 0) + len(
                gate_dropped
            )
            existing_dropped = list(report.get("dropped") or [])
            existing_dropped.extend(gate_dropped)
            report["dropped"] = existing_dropped[:30]
        report["domain_gate"] = {
            "n_dropped": len(gate_dropped),
            "dropped": gate_dropped[:30],
            "definition": (
                "an item is relevant only if its title or abstract is about "
                "education, learning or the study's construct"
            ),
            "construct_terms": study_construct_terms(spec),
        }
        # Venue quality: score unique venues unless scoring is disabled.
        venue_scores: dict[str, dict[str, Any]] = {}
        scoring_enabled = lit_cfg.get("venue_quality", True)
        if scoring_enabled:
            venue_names = [
                str(paper.get("venue") or "")
                for paper in (kept + result["dropped"])
                if paper.get("venue")
            ]
            try:
                venue_scores = score_venues(venue_names)
            except Exception as exc:  # noqa: BLE001 - scoring is advisory
                report["venue_quality_error"] = f"{type(exc).__name__}: {exc}"
        low_visibility: list[dict[str, Any]] = []
        for paper in kept:
            venue = str(paper.get("venue") or "")
            score = venue_scores.get(venue)
            if score is None:
                continue
            paper["source_quality"] = {
                "venue": venue,
                "flags": list(score.get("flags") or []),
                "bottom_tier": bool(score.get("bottom_tier")),
                "openalex_id": score.get("openalex_id"),
            }
            if score.get("bottom_tier"):
                low_visibility.append(
                    {
                        "title": str(paper.get("title") or "")[:160],
                        "venue": venue,
                        "flags": list(score.get("flags") or []),
                    }
                )
        report["low_visibility"] = low_visibility[:30]
        report["n_low_visibility"] = len(low_visibility)
        report["venue_quality"] = venue_scores
        report["venue_rule"] = venue_rule_description()
        report["question_terms"] = len(_question_tokens(spec))
        # Phase 1e section 5.2: rank by relevance and citation count, never
        # by date. Seeds stay appended after the ranked retrieval.
        seeded = [paper for paper in kept if paper.get("seeded") or paper.get("seed_reference")]
        retrieved = [paper for paper in kept if paper not in seeded]
        kept = rank_by_relevance_and_citations(retrieved) + seeded
        report["ranking"] = {
            "order": "relevance label, then semantic score, then citation count (never date)",
        }
        report["canon_counts"] = canon_counts_of(kept)
        report["canon_selection"] = [
            {
                "id": str(seed.get("id") or ""),
                "canon": dict(seed.get("canon") or seed.get("seed_canon") or {}),
            }
            for seed in seed_records
        ]
        report["venue_rule_v2"] = phase1e_venue_rule_description()
        report["venue_audit"] = assess_reference_venues(
            [
                {
                    "title": str(paper.get("title") or ""),
                    "venue": str(paper.get("venue") or ""),
                    "source_quality": paper.get("source_quality") or {},
                }
                for paper in kept
            ],
            seeds_payload=payload,
        )
        report["reference_age"] = reference_age_distribution(kept)
        report["reference_recency"] = reference_recency_flag(kept)
        report["seed_substitutions"] = venue_substitutions(payload)
        report["threshold"] = DEFAULT_RELEVANCE_THRESHOLD
        return kept, report

    # ---- Phase 1c threshold path (fallback and legacy callers) ----------
    question = _question_tokens(spec)
    seed_keys = {str(seed).lower() for seed in legacy_seed_strings if seed}
    kept: list[dict[str, Any]] = []
    dropped: list[dict[str, Any]] = []
    low_visibility: list[dict[str, Any]] = []
    domain_gate_dropped: list[dict[str, Any]] = []
    for paper in paper_list:
        score = relevance_score(paper, question)
        title = str(paper.get("title") or "")
        seeded = bool(seed_keys) and any(seed in title.lower() for seed in seed_keys)
        quality = venue_quality(paper)
        if not seeded:
            verdict = domain_relevance(paper, spec)
            if not verdict["relevant"]:
                domain_gate_dropped.append(
                    {
                        "title": title[:160],
                        "relevance_score": score,
                        "venue": quality["venue"],
                        "reason": "off_domain_rule",
                        "domain": verdict["reason"],
                    }
                )
                dropped.append(
                    {
                        "title": title[:160],
                        "relevance_score": score,
                        "venue": quality["venue"],
                        "reason": "off_domain_rule",
                    }
                )
                continue
        annotated = {
            **paper,
            "relevance_score": score,
            "source_quality": quality,
            "seeded": seeded,
        }
        if quality["flags"]:
            low_visibility.append(
                {
                    "title": title[:160],
                    "venue": quality["venue"],
                    "flags": quality["flags"],
                }
            )
        if seeded or score >= threshold:
            kept.append(annotated)
        else:
            dropped.append(
                {
                    "title": title[:160],
                    "relevance_score": score,
                    "venue": quality["venue"],
                }
            )
    # Phase 1c compatibility fallback: when there is no model judgment (no
    # provider, or an offline run) the ProblemFormulator must still receive
    # the retrieved papers it used to receive. The empty-pool rescue belongs
    # to this fallback only; the judgment path above never rescues junk.
    empty_pool_rescued = False
    if not kept and dropped:
        rescued = sorted(
            dropped, key=lambda item: -float(item.get("relevance_score") or 0)
        )[:3]
        rescued_scores = {item["title"] for item in rescued}
        dropped = [item for item in dropped if item["title"] not in rescued_scores]
        kept = [
            {
                **paper,
                "relevance_score": relevance_score(paper, question),
                "source_quality": venue_quality(paper),
                "seeded": False,
            }
            for paper in paper_list
            if str(paper.get("title") or "")[:160] in rescued_scores
        ]
        empty_pool_rescued = True
    kept.sort(key=lambda p: (-float(p.get("relevance_score") or 0), p.get("year") or 0))

    # Verified foundational seeds are injected even on the fallback path, so
    # the Writer pool carries pre-2020 work whenever the seed registry is
    # available (section 5); only verified works are injected.
    injected_seeds: list[dict[str, Any]] = []
    known_titles = [str(paper.get("title") or "") for paper in kept]
    # A legacy caller that passes seed strings asked for the Phase 1c
    # title-substring behaviour; it does not also get the topic/method
    # registry injected (the pipeline never passes seed strings).
    seed_iterable = [] if legacy_seed_strings else seed_records
    for seed in seed_iterable:
        verification = seed.get("verification") or {}
        if not isinstance(verification, Mapping):
            continue
        if str(verification.get("status") or "") != "verified":
            continue
        if len(injected_seeds) >= DEFAULT_SEED_INJECTION_CAP:
            break
        paper = seed_to_paper(seed)
        if any(
            title_similarity(
                str(paper.get("title") or ""), known
            )
            >= 0.9
            for known in known_titles
            if known
        ):
            continue
        injected_seeds.append(paper)
    kept.extend(injected_seeds)

    kept = rank_by_relevance_and_citations(
        [paper for paper in kept if not (paper.get("seeded") or paper.get("seed_reference"))]
    ) + [paper for paper in kept if paper.get("seeded") or paper.get("seed_reference")]
    report = {
        "schema": "literature_filter_v1_fallback",
        "judge": {"mode": "semantic", "provider": None, "model": None},
        "threshold": threshold,
        "n_in": len(paper_list),
        "n_kept": len(kept),
        "n_dropped": len(dropped),
        "dropped": dropped[:30],
        "low_visibility": low_visibility[:30],
        "n_low_visibility": len(low_visibility),
        "question_terms": len(question),
        "domain_gate": {
            "n_dropped": len(domain_gate_dropped),
            "dropped": domain_gate_dropped[:30],
            "definition": (
                "an item is relevant only if its title or abstract is about "
                "education, learning or the study's construct"
            ),
            "construct_terms": study_construct_terms(spec),
        },
        "thin_pool": len(kept) < DEFAULT_MIN_RELEVANT_POOL,
        "pool_empty": not kept,
        "empty_pool_rescued": empty_pool_rescued,
        "n_seeded": len(injected_seeds),
        "injected_seeds": [paper.get("seed_id") for paper in injected_seeds],
        "reference_age": reference_age_distribution(kept),
        "reference_recency": reference_recency_flag(kept),
        "venue_rule": venue_rule_description(),
        "canon_counts": canon_counts_of(kept),
        "canon_selection": [
            {
                "id": str(seed.get("id") or ""),
                "canon": dict(seed.get("canon") or seed.get("seed_canon") or {}),
            }
            for seed in seed_records
        ],
        "venue_rule_v2": phase1e_venue_rule_description(),
        "venue_audit": assess_reference_venues(
            [
                {
                    "title": str(paper.get("title") or ""),
                    "venue": str(paper.get("venue") or ""),
                    "source_quality": paper.get("source_quality") or {},
                }
                for paper in kept
            ],
            seeds_payload=payload,
        ),
    }
    return kept, report


#: One more than the Writer's five-reference grounding minimum.
DEFAULT_MIN_RELEVANT_POOL = 6

#: Maximum verified seeds injected on the legacy fallback path. Matches
#: literature_relevance.DEFAULT_MAX_SEED_INJECTIONS: deep enough for the
#: section-8 canon requirement (>= 5 topic-canon, >= 3 methods-canon).
DEFAULT_SEED_INJECTION_CAP = 18


def write_report(output_dir: str, report: dict[str, Any]) -> None:
    try:
        with open(
            os.path.join(output_dir, "literature_filter.json"), "w", encoding="utf-8"
        ) as fh:
            json.dump(report, fh, indent=2)
    except OSError:
        pass


# ---------------------------------------------------------------------------
# Phase 1e section 5.2: venue rule, relevance/citation ranking, filtered-pool
# top-up and the released-paper reference check
# ---------------------------------------------------------------------------

#: The Phase 1e venue rule (PHASE1E_INSTRUCTIONS section 5.2). One logged rule
#: for every reference list, so a decision can be audited after the run.
PHASE1E_VENUE_RULE: dict[str, Any] = {
    "non_core_share_max": 0.2,
    "h_index_min": 5,
    "h_index_exception": (
        "a work below the h-index floor is allowed only when it is the only "
        "source for a fact the paper needs; the exception is recorded"
    ),
    "source": "OpenAlex /sources: is_core, summary_stats.h_index, is_in_doaj",
    "ranking": "relevance then citation count, never date",
    "missing_source_policy": (
        "a venue without source data is counted as non-core and reported as "
        "venue_data_unavailable; no h-index is invented"
    ),
}


def phase1e_venue_rule_description() -> dict[str, Any]:
    """Copy of the logged venue rule for reports (never mutated by callers)."""
    return dict(PHASE1E_VENUE_RULE)


def _citation_count(record: Mapping[str, Any]) -> int:
    """Citation count from S2, Crossref or OpenAlex records (0 if absent)."""
    for key in ("cited_by_count", "citationCount", "is-referenced-by-count"):
        value = record.get(key)
        try:
            count = int(value)
        except (TypeError, ValueError):
            continue
        if count >= 0:
            return count
    return 0


def relevance_rank(record: Mapping[str, Any]) -> int:
    """0 for a relevant item, 1 for tangential, 2 for anything else."""
    label = str(record.get("relevance") or "").strip().lower()
    if label == "relevant":
        return 0
    if label == "tangential":
        return 1
    return 2


def rank_by_relevance_and_citations(
    papers: Iterable[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Rank a pool by relevance and citation count - not by date (section 5.2).

    Date never appears in the sort key: the recency-composition duty belongs
    to the citation-depth top-up, and ranking by date is what produced the
    Phase 1d recency skew (G22).
    """
    items = [dict(paper) for paper in papers or [] if isinstance(paper, Mapping)]

    def key(paper: Mapping[str, Any]) -> tuple[Any, ...]:
        return (
            relevance_rank(paper),
            -float(paper.get("relevance_score") or 0.0),
            -_citation_count(paper),
            str(paper.get("title") or ""),
        )

    return sorted(items, key=key)


def canon_counts_of(papers: Iterable[Mapping[str, Any]]) -> dict[str, int]:
    """Canon counts of a pool, delegating to src.literature_seeds."""
    from src.literature_seeds import canon_counts

    return canon_counts(papers)


def canon_requirement_of(papers: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """Section-8 canon requirement for a pool or a bibliography."""
    from src.literature_seeds import canon_requirement_met

    return canon_requirement_met(papers)


def venue_core_status(entry: Mapping[str, Any]) -> dict[str, Any]:
    """Normalize one reference's venue evidence to a core status.

    Accepts either a stored seed venue_record (OpenAlex source data) or a
    source_quality block produced by the old venue scorer. When neither is
    available the status is "unavailable" - the check then reports that it
    could not see the venue instead of inventing a metric.
    """
    record = entry.get("venue_record")
    if isinstance(record, Mapping) and record:
        availability = str(record.get("availability") or "")
        is_core = record.get("is_core")
        h_index = record.get("h_index")
        doaj = record.get("is_in_doaj")
        source_type = record.get("source_type")
        if availability == "openalex" or is_core is not None or h_index is not None:
            return {
                "availability": "openalex",
                "is_core": is_core,
                "h_index": h_index,
                "is_in_doaj": doaj,
                "source_type": source_type,
            }
        return {
            "availability": "unavailable",
            "is_core": None,
            "h_index": None,
            "is_in_doaj": None,
            "source_type": source_type,
        }
    quality = entry.get("source_quality")
    if isinstance(quality, Mapping) and quality:
        flags = list(quality.get("flags") or [])
        if "openalex_missing" in flags:
            return {
                "availability": "unavailable",
                "is_core": None,
                "h_index": None,
                "is_in_doaj": None,
                "source_type": None,
            }
        metrics = quality.get("metrics") or {}
        return {
            "availability": "openalex",
            "is_core": quality.get("is_core"),
            "h_index": metrics.get("h_index"),
            "is_in_doaj": metrics.get("is_in_doaj"),
            "source_type": None,
        }
    return {
        "availability": "unavailable",
        "is_core": None,
        "h_index": None,
        "is_in_doaj": None,
        "source_type": None,
    }


def assess_reference_venues(
    entries: Iterable[Mapping[str, Any]],
    *,
    seeds_payload: Optional[Mapping[str, Any]] = None,
) -> dict[str, Any]:
    """Audit one reference list against the section-5.2 venue rule.

    Returns counts and findings. Conservative readings are explicit:

    * a venue with no OpenAlex source data counts as non-core for the 20% cap;
    * the h-index floor applies only where an h-index was observed, and an
      entry may record an exception (the only source for a fact);
    * every unobservable measure is reported as a finding, never filled in.
    """
    rule = PHASE1E_VENUE_RULE
    n = n_core = n_non_core = n_unknown = 0
    h_index_violations: list[dict[str, Any]] = []
    exceptions: list[dict[str, Any]] = []
    unknown_entries: list[dict[str, Any]] = []
    for entry in entries or []:
        if not isinstance(entry, Mapping):
            continue
        n += 1
        status = venue_core_status(entry)
        venue = str(entry.get("venue") or "")
        title = str(entry.get("title") or "")
        if status["availability"] != "openalex":
            n_unknown += 1
            if len(unknown_entries) < 20:
                unknown_entries.append({"title": title[:120], "venue": venue})
            continue
        is_core = status.get("is_core")
        if is_core is True:
            n_core += 1
        else:
            n_non_core += 1
        h_index = status.get("h_index")
        if isinstance(h_index, (int, float)) and h_index < rule["h_index_min"]:
            exception = bool(entry.get("h_index_floor_exception"))
            item = {
                "title": title[:120],
                "venue": venue,
                "h_index": h_index,
                "exception": exception,
                "exception_reason": str(entry.get("h_index_exception_reason") or ""),
            }
            if exception:
                exceptions.append(item)
            else:
                h_index_violations.append(item)
    observed = n_core + n_non_core
    # The cap is evaluated on OBSERVED venues only: missing OpenAlex data is a
    # missing measurement, not evidence of a low-tier venue (owner point G28).
    # The conservative share (unknown counted as non-core) is reported beside
    # it and never used to fail a paper.
    non_core_share = round(n_non_core / observed, 4) if observed else None
    conservative_share = round((n_non_core + n_unknown) / n, 4) if n else None
    findings: list[dict[str, Any]] = []
    if n_unknown:
        findings.append(
            {
                "code": "venue_data_unavailable",
                "detail": (
                    f"{n_unknown} of {n} reference(s) have no OpenAlex source "
                    "record; the 20% non-core cap and the h-index floor could "
                    "not be evaluated for them"
                ),
                "n": n_unknown,
                "n_observed": observed,
                "fail_closed": False,
                "sample": unknown_entries,
            }
        )
    min_observed = 5
    if n and observed < min_observed:
        findings.append(
            {
                "code": "venue_rule_insufficient_observation",
                "detail": (
                    f"only {observed} of {n} reference(s) have a venue record; "
                    "the non-core share cannot be evaluated on fewer than "
                    f"{min_observed} observed venues"
                ),
                "n": observed,
                "fail_closed": False,
            }
        )
    elif non_core_share is not None and non_core_share > rule["non_core_share_max"]:
        findings.append(
            {
                "code": "non_core_share_exceeded",
                "detail": (
                    f"{n_non_core} of {observed} references with a venue record "
                    f"are from non-core venues ({non_core_share:.1%} > "
                    f"{rule['non_core_share_max']:.0%})"
                ),
                "n": n_non_core,
                "n_observed": observed,
                "non_core_share": non_core_share,
                "non_core_share_conservative": conservative_share,
                "fail_closed": True,
            }
        )
    if h_index_violations:
        findings.append(
            {
                "code": "venue_h_index_below_floor",
                "detail": (
                    f"{len(h_index_violations)} reference(s) come from a venue "
                    f"with h-index below {rule['h_index_min']} and no recorded "
                    "exception"
                ),
                "n": len(h_index_violations),
                "venues": h_index_violations[:10],
                "fail_closed": True,
            }
        )
    return {
        "rule": phase1e_venue_rule_description(),
        "n": n,
        "n_core": n_core,
        "n_non_core": n_non_core,
        "n_unknown": n_unknown,
        "n_observed": observed,
        "non_core_share": non_core_share,
        "non_core_share_conservative": conservative_share,
        "h_index_floor_violations": h_index_violations,
        "h_index_exceptions": exceptions,
        "findings": findings,
        "available": observed > 0,
    }


def reference_age_profile(
    papers: Iterable[Mapping[str, Any]], *, paper_year: Optional[int] = None
) -> dict[str, Any]:
    """Age distribution of a reference list relative to the paper's year.

    Reports exactly the section-5.4 measures: median age, share older than ten
    years, share from the last two years, with the n each share rests on.
    """
    current = int(paper_year) if paper_year else datetime.now(timezone.utc).year
    years = [year for year in (_year_of(paper) for paper in papers or []) if year]
    ages = [current - year for year in years]
    ages.sort()
    n = len(ages)
    median: Optional[float] = None
    if ages:
        middle = n // 2
        median = float(ages[middle]) if n % 2 else (ages[middle - 1] + ages[middle]) / 2.0
    return {
        "paper_year": current,
        "n": n,
        "median_age": median,
        "share_older_than_10y": round(sum(1 for age in ages if age > 10) / n, 4) if n else None,
        "share_last_2y": round(sum(1 for age in ages if age <= 2) / n, 4) if n else None,
        "min_age": ages[0] if ages else None,
        "max_age": ages[-1] if ages else None,
    }


#: Marker words of the languages observed in the Phase 1d released papers
#: (Indonesian titles, G22), plus a few other common non-English sets.
_LANGUAGE_MARKERS: dict[str, frozenset[str]] = {
    "id": frozenset(
        {"dan", "untuk", "dengan", "dalam", "pada", "yang", "terhadap", "siswa",
         "pengaruh", "analisis", "penelitian", "kemampuan", "belajar", "matematis"}
    ),
    "es": frozenset({"el", "la", "los", "las", "de", "del", "para", "con", "una", "sobre"}),
    "pt": frozenset({"os", "as", "dos", "das", "para", "com", "uma", "sobre"}),
    "fr": frozenset({"les", "des", "du", "une", "pour", "avec", "dans", "sur"}),
    "de": frozenset({"der", "die", "das", "und", "von", "mit", "fur", "einer"}),
}

_ENGLISH_MARKERS = frozenset(
    {"the", "of", "and", "in", "for", "with", "on", "from", "study", "analysis",
     "effect", "effects", "school", "students", "between", "using", "toward",
     "teachers", "achievement", "measurement", "prediction"}
)


def detect_non_english_title(title: str) -> dict[str, Any]:
    """Heuristic language flag for a reference title (English-only rule, 5.2).

    This does not claim a language classifier: it looks for marker words of the
    languages observed in the Phase 1d corpus and reports what it saw. A title
    with no English marker and several markers of one other language is
    flagged; the release check records the evidence so a human can confirm.
    """
    tokens = [
        token for token in re.findall(r"[a-z]+", str(title or "").lower()) if len(token) > 1
    ]
    if not tokens:
        return {"language": "unknown", "markers": [], "non_english": False}
    token_set = set(tokens)
    scores = {
        language: len(token_set & markers)
        for language, markers in _LANGUAGE_MARKERS.items()
    }
    english = len(token_set & _ENGLISH_MARKERS)
    best_language = max(scores, key=lambda language: scores[language])
    best_score = scores[best_language]
    markers = sorted(token_set & _LANGUAGE_MARKERS[best_language])
    non_english = best_score >= 2 and english == 0 and best_score > english
    return {
        "language": best_language if non_english else ("en" if english else "unknown"),
        "markers": markers,
        "non_english": non_english,
    }


#: BibTeX field regex; titles contain braces, so the parser walks balanced
#: braces instead of trusting a flat regex.
_FIELD_NAME_RE = re.compile(r"([A-Za-z][A-Za-z0-9_-]*)\s*=\s*")


def _read_braced(text: str, index: int) -> tuple[str, int]:
    """Read a balanced {...} value starting at index; returns (value, end)."""
    depth = 0
    start = index
    while index < len(text):
        char = text[index]
        if char == "\\":
            index += 2
            continue
        if char == "{":
            depth += 1
            if depth == 1:
                start = index + 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return text[start:index], index + 1
        index += 1
    return text[start:], len(text)


def parse_bibliography_entries(bib_text: str) -> list[dict[str, Any]]:
    """Parse a references.bib into key + the fields the checks need.

    Only the fields the literature checks read are kept (title, year, journal/
    booktitle, doi, author); nothing is reconstructed and missing fields stay
    missing.
    """
    text = bib_text or ""
    entries: list[dict[str, Any]] = []
    for match in re.finditer(r"@([A-Za-z]+)\s*\{\s*([^,\s]+)\s*,", text):
        entry_type = match.group(1).lower()
        key = match.group(2).strip()
        cursor = match.end()
        next_match = re.search(r"\n@[A-Za-z]+\s*\{", text[cursor:])
        end = cursor + (next_match.start() if next_match else len(text) - cursor)
        chunk = text[cursor:end]
        fields: dict[str, str] = {}
        index = 0
        while index < len(chunk):
            field = _FIELD_NAME_RE.search(chunk, index)
            if not field:
                break
            value, after = _read_braced(chunk, field.end())
            fields[field.group(1).lower()] = value.strip()
            index = after
        venue = ""
        for venue_key in ("journal", "booktitle", "publisher", "note"):
            if fields.get(venue_key):
                venue = fields[venue_key]
                break
        entries.append(
            {
                "key": key,
                "type": entry_type,
                "title": fields.get("title", ""),
                "year": fields.get("year", ""),
                "venue": venue,
                "doi": fields.get("doi", ""),
                "authors": fields.get("author", ""),
            }
        )
    return entries


def _normalize_doi(raw: Any) -> str:
    value = str(raw or "").strip().lower()
    value = re.sub(r"^https?://(dx\.)?doi\.org/", "", value)
    value = re.sub(r"^doi:", "", value)
    return value.strip()


def _norm_title(title: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", str(title or "").lower()))


def join_bibliography_with_seeds(
    entries: Iterable[Mapping[str, Any]],
    *,
    seeds_payload: Optional[Mapping[str, Any]] = None,
) -> list[dict[str, Any]]:
    """Attach the verified seed record (if any) to each bibliography entry.

    Joins on DOI first, then on normalized title with a similarity check; a
    match is evidence that the bibliography cited a canon work. Unmatched
    entries keep seed_id=None.
    """
    from src.literature_seeds import canon_topics

    payload = dict(seeds_payload) if seeds_payload is not None else load_literature_seeds()
    by_doi: dict[str, dict[str, Any]] = {}
    by_title: dict[str, dict[str, Any]] = {}
    for topic_id, topic in canon_topics(payload).items():
        for work in topic.get("works") or []:
            if not isinstance(work, Mapping):
                continue
            if str((work.get("verification") or {}).get("status") or "") != "verified":
                continue
            record = {**dict(work), "seed_topic": topic_id}
            doi = _normalize_doi(work.get("doi"))
            if doi:
                by_doi[doi] = record
            by_title[_norm_title(str(work.get("title") or ""))] = record
    joined: list[dict[str, Any]] = []
    for entry in entries or []:
        if not isinstance(entry, Mapping):
            continue
        item = dict(entry)
        seed = None
        doi = _normalize_doi(item.get("doi"))
        if doi and doi in by_doi:
            seed = by_doi[doi]
        else:
            title_key = _norm_title(str(item.get("title") or ""))
            candidate = by_title.get(title_key)
            if candidate is None and title_key:
                best_similarity = 0.0
                for _key, record in by_title.items():
                    similarity = title_similarity(
                        str(item.get("title") or ""), str(record.get("title") or "")
                    )
                    if similarity >= 0.85 and similarity > best_similarity:
                        candidate = record
                        best_similarity = similarity
            if candidate is not None:
                seed = candidate
        item["seed_id"] = str(seed.get("id") or "") if seed else None
        item["seed_topic"] = str(seed.get("seed_topic") or "") if seed else ""
        item["venue_record"] = seed.get("venue_record") if seed else None
        item["language"] = seed.get("language") if seed else None
        joined.append(item)
    return joined


def _load_run_spec(run_dir: Path) -> dict[str, Any]:
    """Best-effort research spec for a finished run (for canon classification)."""
    for name in ("research_spec.json", "spec.json"):
        path = run_dir / name
        if not path.exists():
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(data, Mapping):
            return dict(data)
    checkpoint = run_dir / "checkpoint.json"
    if checkpoint.exists():
        try:
            data = json.loads(checkpoint.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            data = {}
        if isinstance(data, Mapping):
            for key in ("research_spec", "spec"):
                value = data.get(key)
                if isinstance(value, Mapping):
                    return dict(value)
            context = data.get("context")
            if isinstance(context, Mapping) and isinstance(context.get("research_spec"), Mapping):
                return dict(context["research_spec"])
    paper = run_dir / "paper.tex"
    if paper.exists():
        try:
            text = paper.read_text(encoding="utf-8", errors="ignore")[:6000]
        except OSError:
            text = ""
        return {"research_question": text}
    return {}


def _load_run_filter_report(run_dir: Path) -> dict[str, Any]:
    """The run's own literature filter decisions (phase 1d/1e format)."""
    path = run_dir / "literature_filter.json"
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return dict(data) if isinstance(data, Mapping) else {}


def _load_run_kept_titles(run_dir: Path) -> list[str]:
    """Titles the run's filter kept (literature_context.json)."""
    path = run_dir / "literature_context.json"
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    papers = data.get("papers") if isinstance(data, Mapping) else data
    return [
        str(paper.get("title") or "")
        for paper in (papers or [])
        if isinstance(paper, Mapping) and paper.get("title")
    ]


def released_reference_audit(
    run_dir: str | os.PathLike[str],
    *,
    seeds_payload: Optional[Mapping[str, Any]] = None,
    spec: Optional[Mapping[str, Any]] = None,
    paper_year: Optional[int] = None,
) -> dict[str, Any]:
    """Join a released paper's bibliography against the run's own filter work.

    Reads references.bib, the run's literature_filter.json decisions,
    literature_context.json (kept titles) and the verified seed registry, then:

    * flags a bibliography entry that matches one of the run's OWN off-domain /
      dropped decisions (citation-depth leakage, the 38 off-domain references
      of Phase 1d);
    * counts the canon works actually cited (topic_canon, methods_canon);
    * applies the section-5.2 venue rule and the English-only rule;
    * reports the reference-age profile.

    Everything unobservable is reported as unobservable; nothing is assumed.
    """
    root = Path(run_dir)
    bib_path = root / "references.bib"
    bib_text = bib_path.read_text(encoding="utf-8") if bib_path.exists() else ""
    entries = parse_bibliography_entries(bib_text)
    report = _load_run_filter_report(root)
    kept_titles = _load_run_kept_titles(root)
    payload = dict(seeds_payload) if seeds_payload is not None else load_literature_seeds()
    run_spec = dict(spec) if spec is not None else _load_run_spec(root)

    dropped = [
        dict(item)
        for item in (report.get("dropped") or [])
        if isinstance(item, Mapping)
        and str(item.get("relevance") or "") in ("off-domain", "")
    ]
    off_domain_titles = [str(item.get("title") or "") for item in dropped if item.get("title")]

    joined = join_bibliography_with_seeds(entries, seeds_payload=payload)
    canon_tags: dict[str, dict[str, Any]] = {}
    try:
        from src.literature_seeds import canon_tags_by_id

        canon_tags = canon_tags_by_id(payload, run_spec)
    except (ValueError, OSError, ImportError):
        canon_tags = {}

    findings: list[dict[str, Any]] = []
    join_rows: list[dict[str, Any]] = []
    canon_citations: list[dict[str, Any]] = []
    non_english: list[dict[str, Any]] = []
    for item in joined:
        title = str(item.get("title") or "")
        status = "not_in_filter_report"
        matched_off_domain = None
        for off_title in off_domain_titles:
            if title_similarity(title, off_title) >= 0.85:
                matched_off_domain = off_title
                break
        if matched_off_domain is not None:
            status = "dropped_by_run_filter"
        elif any(title_similarity(title, kept_title) >= 0.85 for kept_title in kept_titles):
            status = "kept_by_run_filter"
        elif item.get("seed_id"):
            status = "canon_seed"
        language = detect_non_english_title(title)
        if language.get("non_english"):
            non_english.append(
                {
                    "title": title[:160],
                    "language": language.get("language"),
                    "markers": language.get("markers"),
                }
            )
        venue_status = venue_core_status(item)
        if venue_status.get("availability") != "openalex" and item.get("seed_id") is None:
            scores = report.get("venue_quality") or {}
            venue_name = str(item.get("venue") or "")
            if venue_name and venue_name in scores:
                venue_status = venue_core_status(
                    {"source_quality": scores[venue_name]}
                )
        seed_id = item.get("seed_id")
        tags = canon_tags.get(seed_id or "", {})
        if tags.get("topic"):
            canon_citations.append(
                {
                    "key": item.get("key"),
                    "seed_id": seed_id,
                    "topic_canon": bool(tags.get("topic")),
                    "methods_canon": bool(tags.get("methods")),
                    "title": title[:160],
                }
            )
        join_rows.append(
            {
                "key": item.get("key"),
                "title": title[:160],
                "year": item.get("year"),
                "venue": item.get("venue"),
                "seed_id": seed_id,
                "filter_status": status,
                "matched_off_domain_decision": matched_off_domain,
                "language": language.get("language"),
                "venue_core_status": venue_status.get("is_core"),
                "venue_h_index": venue_status.get("h_index"),
                "venue_availability": venue_status.get("availability"),
            }
        )

    leaked = [row for row in join_rows if row["filter_status"] == "dropped_by_run_filter"]
    if leaked:
        findings.append(
            {
                "code": "reference_from_offdomain_filter",
                "detail": (
                    f"{len(leaked)} bibliography entr(y/ies) match this run's "
                    "own off-domain filter decisions (citation-depth top-up "
                    "bypassed the relevance-filtered pool)"
                ),
                "n": len(leaked),
                "entries": leaked[:20],
                "fail_closed": True,
            }
        )
    topup = [row for row in join_rows if row["filter_status"] == "not_in_filter_report"]
    if topup:
        findings.append(
            {
                "code": "reference_outside_filtered_pool",
                "detail": (
                    f"{len(topup)} bibliography entr(y/ies) are not in the run's "
                    "kept literature_context and did not match a dropped "
                    "decision; they came from the citation-depth pool and "
                    "cannot be certified as relevance-filtered"
                ),
                "n": len(topup),
                "entries": topup[:20],
                "fail_closed": False,
            }
        )
    tagged = [
        {"seed_id": row["seed_id"], "seed_canon": dict(canon_tags.get(row["seed_id"] or "", {}))}
        for row in join_rows
        if row["seed_id"]
    ]
    counts = canon_counts_of(tagged)
    requirement = canon_requirement_of(tagged)
    if entries and not requirement["met"]:
        findings.append(
            {
                "code": "canon_requirement_not_met",
                "detail": (
                    f"bibliography cites {counts['topic_canon']} topic-canon "
                    f"work(s) and {counts['methods_canon']} methods-canon "
                    f"work(s); required {requirement['required']}"
                ),
                "counts": counts,
                "required": requirement["required"],
                "fail_closed": True,
            }
        )
    if non_english:
        findings.append(
            {
                "code": "reference_non_english",
                "detail": f"{len(non_english)} reference title(s) flagged non-English",
                "n": len(non_english),
                "entries": non_english[:10],
                "fail_closed": True,
            }
        )
    # Venue evidence: seeds carry OpenAlex source records; retrieved venues may
    # be scored in the run's own report. Anything else is unavailable.
    scored: list[dict[str, Any]] = []
    scores = report.get("venue_quality") or {}
    for item in joined:
        entry = dict(item)
        if entry.get("seed_id") is None:
            venue_name = str(entry.get("venue") or "")
            if venue_name and venue_name in scores:
                entry["source_quality"] = scores[venue_name]
        scored.append(entry)
    venue_audit = assess_reference_venues(scored, seeds_payload=payload)
    findings.extend(venue_audit["findings"])
    age = reference_age_profile(
        [{"year": item.get("year")} for item in entries if item.get("year")],
        paper_year=paper_year,
    )
    return {
        "schema": "released_reference_audit_v1",
        "run_dir": str(root),
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "spec_family_hint": str(run_spec.get("task_type") or "") or None,
        "n_bibliography_entries": len(entries),
        "n_joined_to_seeds": sum(1 for item in joined if item.get("seed_id")),
        "filter_report_present": bool(report),
        "filter_n_in": report.get("n_in"),
        "filter_n_dropped": report.get("n_dropped"),
        "filter_off_domain_decisions": len(off_domain_titles),
        "canon_counts": counts,
        "canon_requirement": requirement,
        "canon_citations": canon_citations,
        "non_english": non_english,
        "venue_audit": venue_audit,
        "reference_age": age,
        "join_status_counts": _count_by(join_rows, "filter_status"),
        "findings": findings,
        "ok": not any(finding.get("fail_closed") for finding in findings),
        "entries": join_rows,
    }


def _count_by(rows: Iterable[Mapping[str, Any]], field: str) -> dict[str, int]:
    counts: dict[str, int] = {}
    for row in rows or []:
        key = str(row.get(field) or "")
        counts[key] = counts.get(key, 0) + 1
    return counts


def run_released_reference_checks(
    run_dir: str | os.PathLike[str],
    *,
    config: Optional[Mapping[str, Any]] = None,
    spec: Optional[Mapping[str, Any]] = None,
) -> list[dict[str, Any]]:
    """Finalize entry point: audit a released paper's references.

    Writes reference_check.json in the run directory and returns the findings
    list ({code, detail, n, fail_closed}) for the gate track to map into
    release facts. An unavailable check is reported as a finding, never
    silently skipped (owner point G28).
    """
    _ = config  # accepted for the finalize call signature; rule is static
    root = Path(run_dir)
    audit = released_reference_audit(root, spec=spec)
    try:
        (root / "reference_check.json").write_text(
            json.dumps(audit, indent=2) + "\n", encoding="utf-8"
        )
    except OSError:
        pass
    return list(audit.get("findings") or [])


# ---------------------------------------------------------------------------
# Phase 1e section 5.2: citation-depth top-up draws only from the
# relevance-filtered pool
# ---------------------------------------------------------------------------


def _off_domain_titles_from_context(ctx: Any) -> list[str]:
    """Off-domain titles the run's own filter dropped."""
    report = getattr(ctx, "literature_filter", None)
    if not isinstance(report, Mapping):
        lit = getattr(ctx, "literature_context", None)
        if isinstance(lit, Mapping):
            report = lit.get("filter_report")
    titles: list[str] = []
    if isinstance(report, Mapping):
        for item in report.get("dropped") or []:
            if isinstance(item, Mapping) and item.get("title"):
                titles.append(str(item["title"]))
    return titles


def filtered_literature_pool(ctx: Any) -> list[dict[str, Any]]:
    """The relevance-filtered pool the citation-depth top-up may draw from.

    Phase 1d passed the raw retrieval pool to the top-up, so 38 off-domain
    bibliography entries shipped (PHASE1D_REPORT section 3.7 item 3). The
    filtered pool is what the run's filter actually kept:
    ctx.literature_context["papers"] (relevant + tangential-kept + verified
    seeds). Retrieval items the filter dropped are never returned, and a
    defensive title check drops any item that matches one of the run's own
    off-domain decisions.
    """
    lit = getattr(ctx, "literature_context", None)
    papers = lit.get("papers") if isinstance(lit, Mapping) else None
    pool = [dict(paper) for paper in (papers or []) if isinstance(paper, Mapping)]
    # Phase 1i round-2 E4: the ProblemFormulator's own JSON selects only 10-20
    # papers out of the 100-cell retrieval pool, and the depth top-up previously
    # had only that thin selection to draw from ("pool exhausted at 15 papers").
    # The four round-2 cells that fell out of the anchor age band were exactly
    # the ones whose filtered pool was thin, so the top-up could not add the
    # recent in-domain works the retrieval had already returned. A retrieved
    # record is eligible only when the DETERMINISTIC domain gate says it is
    # about education/learning or the study's construct; no model judgment is
    # added here and off-domain decisions stay out. Duplicates by paperId or
    # title are removed.
    spec = getattr(ctx, "research_spec", None)
    spec = spec if isinstance(spec, Mapping) else {}
    retrieved = getattr(ctx, "retrieved_literature", None)
    retrieved_papers = (
        retrieved.get("papers") if isinstance(retrieved, Mapping) else None
    ) or []
    seen_ids = {str(paper.get("paperId") or "") for paper in pool}
    seen_titles = {str(paper.get("title") or "").strip().lower() for paper in pool}
    authoritative_by_id: dict[str, Mapping[str, Any]] = {}
    authoritative_by_title: dict[str, Mapping[str, Any]] = {}
    for paper in retrieved_papers:
        if not isinstance(paper, Mapping):
            continue
        if paper.get("paperId"):
            authoritative_by_id[str(paper.get("paperId"))] = paper
        if paper.get("title"):
            authoritative_by_title[str(paper.get("title")).strip().lower()] = paper
    # The selected papers are the model's transcription: they lose the
    # retrieval ranking and citation signals the composition needs (observed
    # as degraded_signals=['retrieval_rank','influentialCitationCount'] on the
    # round-2 thin-pool cells, which stopped the depth top-up after one paper).
    # Emit the AUTHORITATIVE record for a selected paper, keeping only the
    # selected position (the LLM-judged relevance order).
    pool = [
        {
            **dict(paper),
            **dict(
                authoritative_by_id.get(str(paper.get("paperId") or ""))
                or authoritative_by_title.get(
                    str(paper.get("title") or "").strip().lower()
                )
                or {}
            ),
        }
        for paper in pool
    ]
    extra: list[dict[str, Any]] = []
    for paper in retrieved_papers:
        if not isinstance(paper, Mapping):
            continue
        paper_id = str(paper.get("paperId") or "")
        title = str(paper.get("title") or "").strip().lower()
        if paper_id and paper_id in seen_ids:
            continue
        if title and title in seen_titles:
            continue
        try:
            verdict = domain_relevance(paper, spec)
        except Exception:  # noqa: BLE001 - a gate bug never adds an item
            verdict = None
        if not isinstance(verdict, Mapping) or not verdict.get("relevant"):
            continue
        extra.append(dict(paper))
        if paper_id:
            seen_ids.add(paper_id)
        if title:
            seen_titles.add(title)
    pool.extend(extra)
    banned_titles = _off_domain_titles_from_context(ctx)
    if banned_titles:
        pool = [
            paper
            for paper in pool
            if not any(
                title_similarity(str(paper.get("title") or ""), banned) >= 0.85
                for banned in banned_titles
            )
        ]
    return pool


def expand_literature_for_depth_within_filtered_pool(
    ctx: Any,
    target: int,
    *,
    profile: Optional[Mapping[str, float]] = None,
    now_year: Optional[int] = None,
    stats: Optional[dict[str, Any]] = None,
) -> list[dict[str, Any]]:
    """Citation-depth top-up over the relevance-filtered pool only.

    Drop-in replacement for the orchestrator's direct call to
    expand_literature_pool(selected, raw_pool, ...): the pool is
    filtered_literature_pool, so the top-up can never add an item the run's
    own filter dropped. If the filtered pool cannot reach the venue target the
    paper is shorter, not off-domain (the approved Phase 1e fix).
    """
    from src.citations import expand_literature_pool

    lit = getattr(ctx, "literature_context", None) or {}
    selected = [
        dict(paper) for paper in (lit.get("papers") or []) if isinstance(paper, Mapping)
    ]
    pool = filtered_literature_pool(ctx)
    details = stats if stats is not None else {}
    details["pool_size"] = len(pool)
    details["selected_size"] = len(selected)
    details["pool_source"] = "filtered_literature_pool"
    if not pool:
        details["reason"] = "empty filtered pool"
        return selected
    year = int(now_year) if now_year else datetime.now(timezone.utc).year
    return expand_literature_pool(
        selected,
        pool,
        max(0, int(target)),
        profile=profile,
        now_year=year,
        stats=details,
    )



# ---------------------------------------------------------------------------
# PHASE 1f section 8 / H24: the reference profile the report generates
# ---------------------------------------------------------------------------
#
# scripts/reference_profile.py printed [min, max] under a p10-p90 label (H24).
# The report generator needs true percentiles and a per-paper row per released
# 1f cell. The percentile helper and the row builder live here (the module the
# report already imports) so the label and the number cannot disagree.

#: Which anchors failed to parse: fewer parsed reference entries than this is
#: treated as a parsing failure, not an empty reference list.
MIN_PARSED_REFERENCE_ENTRIES = 5


def true_percentile(values: Iterable[float], q: float) -> Optional[float]:
    """Linear-interpolated percentile (numpy's default), or None if empty."""
    numbers = sorted(float(value) for value in values if value is not None)
    if not numbers:
        return None
    if len(numbers) == 1:
        return numbers[0]
    q = min(max(float(q), 0.0), 1.0)
    position = (len(numbers) - 1) * q
    lower = int(position)
    upper = min(lower + 1, len(numbers) - 1)
    if lower == upper:
        return numbers[lower]
    fraction = position - lower
    return numbers[lower] + (numbers[upper] - numbers[lower]) * fraction


def anchor_reference_profile(anchors: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """True p10/p90 for the anchor corpus, with the parse failures named.

    anchors are the per-paper rows scripts/reference_profile.py writes
    (n_reference_entries, median_age, share_last_2y, canon_any, ...). The
    previous report printed [min, max] as if it were [p10, p90]; this function
    returns both, under labels that say which is which.
    """
    rows = [dict(row) for row in anchors or () if isinstance(row, Mapping)]
    parsed_ok = [
        row
        for row in rows
        if int(row.get("n_reference_entries") or 0) >= MIN_PARSED_REFERENCE_ENTRIES
    ]
    failures: list[dict[str, Any]] = []
    for row in rows:
        n_parsed = int(row.get("n_reference_entries") or 0)
        if n_parsed >= MIN_PARSED_REFERENCE_ENTRIES:
            continue
        failures.append(
            {
                "paper": str(row.get("label") or row.get("paper") or ""),
                "venue": str(row.get("venue") or ""),
                "year": row.get("year"),
                "n_refs_parsed": n_parsed,
                "reason": (
                    "reference-section text parse recovered fewer than "
                    + str(MIN_PARSED_REFERENCE_ENTRIES)
                    + " entries from the PDF"
                ),
                "pdf": str(row.get("pdf") or ""),
            }
        )

    def _stats(field: str) -> dict[str, Optional[float]]:
        values = [row.get(field) for row in parsed_ok]
        return {
            "p10": true_percentile(values, 0.10),
            "p90": true_percentile(values, 0.90),
        }

    def _minmax(field: str) -> dict[str, Optional[float]]:
        values = sorted(float(v) for v in (row.get(field) for row in parsed_ok) if v is not None)
        return {
            "min": values[0] if values else None,
            "max": values[-1] if values else None,
        }

    return {
        "n_papers": len(rows),
        "n_parsed_ok": len(parsed_ok),
        "n_parse_failures": len(failures),
        "parse_failures": failures,
        "last_2y_share": _stats("share_last_2y"),
        "last_2y_share_minmax": _minmax("share_last_2y"),
        "canon_count": _stats("canon_any"),
        "canon_count_minmax": _minmax("canon_any"),
        "median_age": _stats("median_age"),
        "median_age_minmax": _minmax("median_age"),
        "share_older_than_10y": _stats("share_older_than_10y"),
        "share_older_than_10y_minmax": _minmax("share_older_than_10y"),
        "off_domain_share": _stats("off_domain_share"),
        "percentiles_are_true": True,
        "previous_label_bug": (
            "scripts/reference_profile.py printed [min, max] under a p10-p90 "
            "label (H24); these are linear-interpolated true percentiles"
        ),
    }


def phase1f_paper_reference_row(
    run_dir: str | Path,
    *,
    cell: str,
    family: str = "dev",
    paper_year: Optional[int] = None,
) -> dict[str, Any]:
    """One per-paper row for runs/phase1f_reference_profile.json.

    Reads only the run's own artifacts through released_reference_audit plus
    finalize.json. A measurement the run did not record is returned as the
    string "not measured: <reason>" rather than null, so the report generator
    cannot print an empty cell as a zero.
    """
    import json as _json

    run = Path(run_dir)

    def _load_json(name: str) -> Any:
        try:
            return _json.loads((run / name).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None

    row: dict[str, Any] = {"cell": str(cell), "family": str(family)}
    if not (run / "references.bib").exists():
        reason = "not measured: no references.bib in the run directory"
        for key in (
            "n_references", "n_verified", "n_placeholder_or_malformed",
            "topic_canon", "methods_canon", "non_core_share",
            "median_reference_age", "last_2y_share", "off_domain_joins",
        ):
            row[key] = reason
        return row
    try:
        audit = released_reference_audit(run, paper_year=paper_year)
    except (ValueError, OSError, ImportError) as exc:  # pragma: no cover
        audit = None
        audit_error = f"not measured: reference audit failed ({type(exc).__name__}: {exc})"
    if audit is None:
        for key in (
            "n_references", "n_verified", "n_placeholder_or_malformed",
            "topic_canon", "methods_canon", "non_core_share",
            "median_reference_age", "last_2y_share", "off_domain_joins",
        ):
            row[key] = audit_error
    else:
        age = audit.get("reference_age") or {}
        venue_audit = audit.get("venue_audit") or {}
        counts = audit.get("canon_counts") or {}
        non_core = venue_audit.get("non_core_share")
        row.update(
            {
                "n_references": audit.get("n_bibliography_entries"),
                "topic_canon": counts.get("topic_canon"),
                "methods_canon": counts.get("methods_canon"),
                "non_core_share": (
                    non_core
                    if non_core is not None
                    else "not measured: no venue records"
                ),
                "median_reference_age": age.get("median_age"),
                "last_2y_share": age.get("share_last_2y"),
                "off_domain_joins": sum(
                    1
                    for entry in audit.get("entries") or ()
                    if entry.get("filter_status") == "dropped_by_run_filter"
                ),
            }
        )
    finalize = _load_json("finalize.json") or {}
    reference_report = finalize.get("references") or {}
    bibliography = reference_report.get("bibliography") or {}
    repairs = finalize.get("content_repairs") or {}
    evalue = repairs.get("evalue_citation") or {}
    row["n_verified"] = reference_report.get(
        "verified", "not measured: no finalize reference record"
    )
    if "n_placeholder_or_malformed" not in row:
        placeholders = reference_report.get("placeholder_authors")
        row["n_placeholder_or_malformed"] = (
            len(placeholders)
            if isinstance(placeholders, list)
            else "not measured: no placeholder record"
        )
    row["evalue_msgs_uncited_before"] = evalue.get(
        "uncited_before", "not measured: no E-value repair record"
    )
    row["evalue_msgs_uncited_after"] = evalue.get(
        "uncited_after", "not measured: no E-value repair record"
    )
    row["evalue_autocite_fired"] = bool(evalue.get("fired"))
    row["bib_author_normalization"] = {
        "replaced": int(bibliography.get("n_author_lists_replaced") or 0),
        "dropped": int(bibliography.get("n_entries_dropped") or 0),
    }
    return row

# ---------------------------------------------------------------------------
# PHASE1H H31: per-run reference position against the pre-2022 anchor profile
# ---------------------------------------------------------------------------


def _run_paper_year(run: Path) -> tuple[int, str]:
    """The run's own year: finalize.json, then run_status.json, then now."""
    for name in ("finalize.json", "run_status.json"):
        try:
            payload = json.loads((run / name).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        stamp = str(payload.get("timestamp") or "")
        match = re.search(r"(?:19|20)\d{2}", stamp)
        if match:
            return int(match.group(0)), name + ":timestamp"
    return datetime.now(timezone.utc).year, "current year"


def reference_position(
    run_dir: str | Path,
    *,
    paper_year: Optional[int] = None,
) -> dict[str, Any]:
    """One run's E4 reference position against the pre-2022 anchor profile.

    H31: reads the run's own references.bib through the pipeline parser
    (:func:`parse_bibliography_entries`) and reports the section-5.4 measures,
    the pre-2022 p10-p90 band they are judged against, and the inside/outside
    verdict per measure. The smoke round calls this for every fresh draft so
    every draft's position is recorded; E4 must not be inferred from a
    different producer. paper_year defaults to the run's own finalize /
    run_status timestamp year, the same rule
    scripts/reference_profile_phase1g.py uses.
    """
    from src.literature_relevance import (
        ANCHOR_LAST_2Y_BAND,
        ANCHOR_MEDIAN_AGE_BAND,
        ANCHOR_REFERENCE_AGE_PROFILE,
    )

    run = Path(run_dir)
    row: dict[str, Any] = {
        "run_dir": str(run),
        "cell": run.name,
        "profile": {
            bucket: round(float(ANCHOR_REFERENCE_AGE_PROFILE[bucket]), 4)
            for bucket in ("le2", "3_5", "6_10", "11_20", "gt20")
        },
        "band": {
            "median_age": [
                float(ANCHOR_MEDIAN_AGE_BAND[0]),
                float(ANCHOR_MEDIAN_AGE_BAND[1]),
            ],
            "last_2y_share": [
                float(ANCHOR_LAST_2Y_BAND[0]),
                float(ANCHOR_LAST_2Y_BAND[1]),
            ],
            "source": "runs/phase1g_pre2022_anchor_profile.json",
        },
    }
    bib_path = run / "references.bib"
    if not bib_path.exists():
        row["measured"] = False
        row["reason"] = "not measured: no references.bib in the run directory"
        return row
    try:
        bib = bib_path.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        row["measured"] = False
        row["reason"] = "not measured: could not read references.bib (" + str(exc) + ")"
        return row
    entries = parse_bibliography_entries(bib)
    year, year_source = (
        (int(paper_year), "argument")
        if paper_year
        else _run_paper_year(run)
    )
    age = reference_age_profile(entries, paper_year=year)
    median_age = age.get("median_age")
    last_2y_share = age.get("share_last_2y")
    inside_median = (
        median_age is not None
        and ANCHOR_MEDIAN_AGE_BAND[0] <= float(median_age) <= ANCHOR_MEDIAN_AGE_BAND[1]
    )
    inside_last2 = (
        last_2y_share is not None
        and ANCHOR_LAST_2Y_BAND[0]
        <= float(last_2y_share)
        <= ANCHOR_LAST_2Y_BAND[1]
    )
    failed = [
        measure
        for measure, inside in (
            ("median_age", inside_median),
            ("last_2y_share", inside_last2),
        )
        if not inside
    ]
    row.update(
        {
            "measured": True,
            "paper_year": year,
            "paper_year_source": year_source,
            "n_references": len(entries),
            "n_dated": age.get("n"),
            "median_age": median_age,
            "last_2y_share": last_2y_share,
            "share_older_than_10y": age.get("share_older_than_10y"),
            "inside": {
                "median_age": inside_median,
                "last_2y_share": inside_last2,
            },
            "failed_measures": failed,
            "e4_age_verdict": not failed,
        }
    )
    return row


def draft_reference_positions(
    run_dirs: Iterable[str | Path],
    *,
    paper_year: Optional[int] = None,
) -> dict[str, Any]:
    """The smoke-round input: every fresh draft's position + target/achieved.

    Returns one row per run (see :func:`reference_position`) with the pre-2022
    target bands, the achieved median age / last-2-year share and the
    pass/fail per draft. The round verdict generator records this artifact so a
    passed round also states where its drafts sit against E4.
    """
    rows = [
        reference_position(path, paper_year=paper_year)
        for path in run_dirs or ()
    ]
    measured = [row for row in rows if row.get("measured")]
    inside = [row["cell"] for row in measured if row.get("e4_age_verdict")]
    outside = [row["cell"] for row in measured if not row.get("e4_age_verdict")]
    return {
        "schema": "phase1h-draft-reference-positions-v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "measure": "pre-2022 p10-p90 on median reference age and last-2-year share",
        "profile": {
            "source_artifact": "runs/phase1g_pre2022_anchor_profile.json",
            "calibration_n": 24,
            "median_age_band": [3.15, 11.35],
            "last_2y_share_band": [0.0613, 0.4706],
        },
        "n_drafts": len(rows),
        "n_measured": len(measured),
        "n_inside": len(inside),
        "in_band": inside,
        "out_of_band": outside,
        "drafts": rows,
    }
