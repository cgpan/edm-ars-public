"""Phase 1d section 5: relevance judgment for retrieved literature.

Phase 1c decided relevance with a token-overlap threshold (0.05). That
threshold cannot tell a school-dropout paper from a neural-network
"dropout" paper, nor school engagement from short-video or patient
"engagement": the two keyword collisions named in F25. This module replaces
the threshold with a judgment:

1. Deterministic collision rules for the two known collisions. These are
   cheap, explainable and high precision; they fire before any model call.
2. An LLM relevance judgment for every other candidate. The model is given
   the research question, the constructs and the candidate's title, venue,
   year and abstract, and returns JSON with
   {"relevance": "relevant"|"tangential"|"off-domain", "reason": "..."}.
   The default judge is the repo's configured provider (DeepSeek in the
   Phase 1d evaluation; see config.yaml); a callable can be injected so the
   tests never touch the network.
3. Off-domain items are dropped. Tangential items are capped at a small
   number per run (default 4). When the relevant pool is thin the caller's
   search_again hook is invoked once; junk is never kept just to avoid an
   empty pool (the Phase 1c rescue of the top-3 dropped items is gone).
4. Seed references are injected from data_registry/literature_seeds.yaml so
   the Writer pool contains foundational work even when retrieval is
   recency-skewed (F26). Seeds are verified out of band by
   scripts/seed_references.py; only entries whose verification status is
   "verified" are injected.

The stable pipeline API is filter_literature. It returns a dict with kept,
dropped, decisions, injected_seeds and report; the report carries the same
n_in / n_kept / n_dropped / threshold keys the Phase 1c ProblemFormulator
log line already reads, plus the new counts. An empty or unavailable model
falls back to the Phase 1c semantic threshold so a network failure cannot
silently change the pool's meaning.
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Optional

RELEVANT = "relevant"
TANGENTIAL = "tangential"
OFF_DOMAIN = "off-domain"
VALID_LABELS: tuple[str, ...] = (RELEVANT, TANGENTIAL, OFF_DOMAIN)

#: Maximum number of tangential items kept per run. Section 5 says 3-5; 4 is
#: the middle of that range and the value measured on the Phase 1b corpus
#: (a run with more than four tangential items read as a literature review
#: of adjacent fields rather than of the question).
DEFAULT_TANGENTIAL_CAP = 4

#: Below this many clearly relevant items the pool is called thin and the
#: search_again hook is invoked once. Six is one more than the minimum number
#: of references the Writer is asked to ground (5).
DEFAULT_MIN_RELEVANT_POOL = 6

#: Maximum number of candidates sent to the model in one filter call. The
#: retrieval pool is capped near 120-130 records by the search layer; this
#: bound exists so a pathological pool cannot turn into a budget incident.
DEFAULT_MAX_JUDGED = 120

#: Candidates per model call. 12 keeps one prompt small enough not to hit
#: the 8k response ceiling in the Phase 1c provider configuration.
DEFAULT_JUDGE_BATCH_SIZE = 12

#: Seed records offered to one run. Phase 1e section 8 requires at least five
#: topic-canon works including at least three methods-canon works, so the pool
#: must be deep enough for the Writer to satisfy that without citing all of it.
#:
#: PHASE1F section 6: the caller already selected a family depth
#: (src.literature_seeds.select_seeds applies the family's own limit), so the
#: filter injects every record it is given; a config value still caps it.
DEFAULT_MAX_SEED_INJECTIONS = 18

#: Target share of references from the last two years, from the same
#: composition profile src.citations uses for the citation-depth top-up
#: (default block; pinned to the citations fallback by a test). The anchor
#: reference lists carry about a quarter of their references from the last two
#: years; a retrieved pool that is mostly 2024-2026 papers is why the dropout
#: family shipped a 47-57% share.
DEFAULT_REFERENCE_AGE_PROFILE: dict[str, float] = {
    "le2": 0.246,
    "3_5": 0.237,
    "6_10": 0.241,
    "11_20": 0.170,
    "gt20": 0.106,
}


def _record_citation_count(record: Mapping[str, Any]) -> int:
    for key in ("cited_by_count", "citationCount", "is-referenced-by-count"):
        value = record.get(key)
        try:
            count = int(value)
        except (TypeError, ValueError):
            continue
        if count >= 0:
            return count
    return 0


def _record_age(record: Mapping[str, Any], now_year: int) -> Optional[int]:
    try:
        year = int(record.get("year"))
    except (TypeError, ValueError):
        return None
    if year < 1500 or year > now_year + 1:
        return None
    return now_year - year


#: Pooled pre-2022 anchor age distribution: the target the Writer's reference
#: pool is composed to (H31). Derived from runs/phase1g_pre2022_anchor_profile.json
#: (24 pre-2022 open-access human anchors, 1,028 dated references) as the
#: n_dated-weighted bin shares; the four values sum to 1.0. A reference list
#: composed to this profile has a median age near the anchors' p50 (5.0y)
#: instead of the canon-seed median (Phase 1g released papers: 23y), which is
#: why the old one-sided composition failed E4's [3.15, 11.35]y p10-p90 band.
#: tests/test_phase1h_refs.py recomputes the shares from the artifact and pins
#: this constant to it.
ANCHOR_REFERENCE_AGE_PROFILE: dict[str, float] = {
    "le2": 0.2315,
    "3_5": 0.2247,
    "6_10": 0.2276,
    "11_20": 0.1877,
    "gt20": 0.1284,
}

#: The E4 bands the composer repairs its own output into: the pre-2022
#: profile's p10-p90 for median reference age and last-2-year share
#: (runs/phase1g_pre2022_anchor_profile.json). Pinned by the artifact test.
ANCHOR_MEDIAN_AGE_BAND: tuple[float, float] = (3.15, 11.35)
ANCHOR_LAST_2Y_BAND: tuple[float, float] = (0.0613, 0.4706)

#: Canon requirement from PHASE1E_INSTRUCTIONS section 8: the Writer must be
#: able to cite at least five topic-canon works including at least three
#: methods-canon works. The composition protects those seeds; it drops only
#: canon seeds beyond this minimum.
CANON_MIN_TOPIC = 5
CANON_MIN_METHODS = 3

_AGE_BINS: tuple[str, ...] = ("le2", "3_5", "6_10", "11_20", "gt20")


def _age_bucket(age: int) -> str:
    """Age (years) -> fixed bin id; the same bins src.citations uses."""
    if age <= 2:
        return "le2"
    if age <= 5:
        return "3_5"
    if age <= 10:
        return "6_10"
    if age <= 20:
        return "11_20"
    return "gt20"


def _allocate_age_slots(target: int, profile: Mapping[str, float]) -> dict[str, int]:
    """Largest-remainder slot allocation; ties go to the older bin."""
    if target <= 0:
        return {bucket: 0 for bucket in _AGE_BINS}
    exact = {
        bucket: target * float(profile.get(bucket, 0.0)) for bucket in _AGE_BINS
    }
    slots = {bucket: int(exact[bucket]) for bucket in _AGE_BINS}
    short = target - sum(slots.values())
    order = sorted(
        _AGE_BINS,
        key=lambda bucket: (
            -(exact[bucket] - int(exact[bucket])),
            -_AGE_BINS.index(bucket),
        ),
    )
    for bucket in order[: max(0, short)]:
        slots[bucket] += 1
    return slots


def _canon_flags(record: Mapping[str, Any]) -> tuple[bool, bool]:
    """(topic-canon, methods-canon) for a seed; legacy seeds count as topic."""
    canon = record.get("seed_canon") or record.get("canon") or {}
    if not isinstance(canon, Mapping):
        canon = {}
    return bool(canon.get("topic", True)), bool(canon.get("methods", False))


def _reference_profile(
    records: Iterable[Mapping[str, Any]], now: int
) -> dict[str, Any]:
    """Median age, last-2y share and bin fractions of a reference list."""
    ages = sorted(
        age
        for age in (_record_age(record, now) for record in records)
        if age is not None
    )
    n = len(ages)
    if not n:
        return {
            "n": 0,
            "median_age": None,
            "last_2y_share": None,
            "bucket_fractions": {bucket: 0.0 for bucket in _AGE_BINS},
        }
    middle = n // 2
    median = (
        float(ages[middle])
        if n % 2
        else (ages[middle - 1] + ages[middle]) / 2.0
    )
    counts = {bucket: 0 for bucket in _AGE_BINS}
    for age in ages:
        counts[_age_bucket(age)] += 1
    return {
        "n": n,
        "median_age": median,
        "last_2y_share": round(sum(1 for age in ages if age <= 2) / n, 4),
        "bucket_fractions": {
            bucket: round(counts[bucket] / n, 4) for bucket in _AGE_BINS
        },
    }


def _band_met(achieved: Mapping[str, Any]) -> bool:
    median = achieved.get("median_age")
    last_2y = achieved.get("last_2y_share")
    if median is None or last_2y is None:
        return False
    return (
        ANCHOR_MEDIAN_AGE_BAND[0] <= float(median) <= ANCHOR_MEDIAN_AGE_BAND[1]
        and ANCHOR_LAST_2Y_BAND[0] <= float(last_2y) <= ANCHOR_LAST_2Y_BAND[1]
    )


def compose_reference_pool(
    kept: list[dict[str, Any]],
    *,
    profile: Optional[Mapping[str, float]] = None,
    now_year: Optional[int] = None,
    target: Optional[int] = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Compose the kept pool to the pre-2022 anchor reference-age profile.

    H31 cause: the Phase 1e/1f rule kept every canon seed and every older
    retrieved record and trimmed only *recent* retrieved records (one-sided).
    With the canon seed set 68.3% of the released 1f bibliographies and a
    seed-only median age of 23 years, that rule pinned the manuscript median
    age at 13-16.5 years against the anchors' p90 of 11.35. This two-sided
    composition allocates the pool's age bins by the pooled pre-2022 anchor
    distribution, protects the canon minimum (5 topic + 3 methods seeds),
    drops the over-quota old items as well as the over-quota recent ones, and
    then repairs the achieved median age / last-2-year share into the
    pre-2022 p10-p90 band when the pool has substitutes. The pool's members
    are only re-ordered/re-selected; nothing is invented or fetched. The
    report records the target profile, the achieved distribution and whether
    the band was met, so a pool that cannot reach the band is reported, not
    silently shipped.

    The Writer cites most of the pool it is given, so the pool's age
    composition is the manuscript's reference-age composition.
    """
    target_profile = dict(profile or ANCHOR_REFERENCE_AGE_PROFILE)
    now = int(now_year or datetime.now(timezone.utc).year)
    pool = [dict(record) for record in kept or ()]
    seeds = [
        record
        for record in pool
        if record.get("seeded") or record.get("seed_reference")
    ]
    retrieved = [record for record in pool if record not in seeds]
    report: dict[str, Any] = {
        "profile_le2": float(target_profile.get("le2", 0.0)),
        "profile": {
            bucket: round(float(target_profile.get(bucket, 0.0)), 4)
            for bucket in _AGE_BINS
        },
        "now_year": now,
        "n_seeds": len(seeds),
        "n_retrieved_before": len(retrieved),
        "n_recent_before": 0,
        "n_recent_after": 0,
        "n_retrieved_after": len(retrieved),
        "n_dropped": 0,
        "dropped_titles": [],
        "band": {
            "median_age": list(ANCHOR_MEDIAN_AGE_BAND),
            "last_2y_share": list(ANCHOR_LAST_2Y_BAND),
            "source": "runs/phase1g_pre2022_anchor_profile.json",
        },
        "achieved": {},
        "band_met": False,
        "reason": "",
    }
    if not retrieved or not seeds:
        report["reason"] = "composition not applied (no seeds or no retrieved pool)"
        report["achieved"] = _reference_profile(pool, now)
        report["band_met"] = _band_met(report["achieved"])
        return pool, report

    dated = [record for record in pool if _record_age(record, now) is not None]
    if not dated:
        report["reason"] = "composition not applied (no dated records)"
        report["achieved"] = _reference_profile(pool, now)
        report["band_met"] = _band_met(report["achieved"])
        return pool, report

    # --- protected canon minimum (methods first, then topic) -------------
    methods = [seed for seed in seeds if _canon_flags(seed)[1]]
    topic = [seed for seed in seeds if _canon_flags(seed)[0]]
    protected: list[dict[str, Any]] = []
    for seed in sorted(
        methods,
        key=lambda record: (
            -_record_citation_count(record),
            str(record.get("title") or ""),
        ),
    )[:CANON_MIN_METHODS]:
        protected.append(seed)
    have_topic = {id(seed) for seed in protected if _canon_flags(seed)[0]}
    for seed in sorted(
        topic,
        key=lambda record: (
            -_record_citation_count(record),
            str(record.get("title") or ""),
        ),
    ):
        if len(have_topic) >= CANON_MIN_TOPIC:
            break
        if id(seed) in have_topic:
            continue
        protected.append(seed)
        have_topic.add(id(seed))
    protected_ids = {id(seed) for seed in protected}

    # --- slot allocation at the pool's own size --------------------------
    target_count = (
        int(target) if isinstance(target, int) and target > 0 else len(dated)
    )
    slots = _allocate_age_slots(min(target_count, len(dated)), target_profile)
    by_bucket: dict[str, list[dict[str, Any]]] = {
        bucket: [] for bucket in _AGE_BINS
    }
    for record in dated:
        by_bucket[_age_bucket(_record_age(record, now))].append(record)

    def _rank(record: Mapping[str, Any]) -> tuple[Any, ...]:
        is_seed = bool(record.get("seeded") or record.get("seed_reference"))
        # PHASE1I section 5.4 (I33/K17): relevance FIRST, then citations. The
        # pre-1i composition ordered citations first, so a highly-cited
        # off-topic record outranked a more relevant one inside its age bin
        # (the replaced test's "the most relevant recent paper is kept"
        # assertion is restored in tests/test_phase1f_refs.py).
        return (
            0 if id(record) in protected_ids else (1 if is_seed else 2),
            -float(record.get("relevance_score") or 0.0),
            -_record_citation_count(record),
            str(record.get("title") or ""),
        )

    chosen: list[dict[str, Any]] = []
    chosen_ids: set[int] = set()
    for record in protected:
        if id(record) not in chosen_ids:
            chosen.append(record)
            chosen_ids.add(id(record))
    for bucket in _AGE_BINS:
        room = max(
            0,
            slots[bucket]
            - sum(
                1
                for record in chosen
                if _age_bucket(_record_age(record, now)) == bucket
            ),
        )
        for record in sorted(by_bucket[bucket], key=_rank):
            if room <= 0:
                break
            if id(record) in chosen_ids:
                continue
            chosen.append(record)
            chosen_ids.add(id(record))
            room -= 1

    # --- repair the achieved band by swapping in available substitutes ---
    def _achieved() -> dict[str, Any]:
        return _reference_profile(
            [record for record in pool if id(record) in chosen_ids], now
        )

    guard = 0
    achieved = _achieved()
    while not _band_met(achieved) and guard < 200:
        guard += 1
        median = achieved.get("median_age")
        last_2y = achieved.get("last_2y_share")
        if median is None:
            break
        if median > ANCHOR_MEDIAN_AGE_BAND[1]:
            added = False
            for bucket in ("6_10", "3_5", "le2"):
                for record in sorted(by_bucket[bucket], key=_rank):
                    if id(record) in chosen_ids:
                        continue
                    if bucket == "le2":
                        ages = [
                            age
                            for age in (_record_age(r, now) for r in chosen)
                            if age is not None
                        ]
                        recent = sum(1 for age in ages if age <= 2)
                        if (recent + 1) / (len(ages) + 1) > (
                            ANCHOR_LAST_2Y_BAND[1]
                        ):
                            continue
                    chosen.append(record)
                    chosen_ids.add(id(record))
                    added = True
                    break
                if added:
                    break
            if not added:
                break
        elif median < ANCHOR_MEDIAN_AGE_BAND[0]:
            added = False
            for bucket in ("11_20", "gt20", "6_10"):
                for record in sorted(by_bucket[bucket], key=_rank):
                    if id(record) in chosen_ids:
                        continue
                    chosen.append(record)
                    chosen_ids.add(id(record))
                    added = True
                    break
                if added:
                    break
            if not added:
                break
        elif last_2y is not None and last_2y > ANCHOR_LAST_2Y_BAND[1]:
            removable = [
                record
                for record in chosen
                if id(record) not in protected_ids
                and _record_age(record, now) is not None
                and _record_age(record, now) <= 2
            ]
            if not removable:
                break
            drop = min(removable, key=_rank)
            chosen.remove(drop)
            chosen_ids.discard(id(drop))
        elif last_2y is not None and last_2y < ANCHOR_LAST_2Y_BAND[0]:
            added = False
            for record in sorted(by_bucket["le2"], key=_rank):
                if id(record) in chosen_ids:
                    continue
                chosen.append(record)
                chosen_ids.add(id(record))
                added = True
                break
            if not added:
                break
        else:
            break
        achieved = _achieved()

    composed = [record for record in pool if id(record) in chosen_ids]
    dropped = [record for record in pool if id(record) not in chosen_ids]
    achieved = _reference_profile(composed, now)
    report.update(
        {
            "target_slots": slots,
            "target_count": min(target_count, len(dated)),
            "achieved": achieved,
            "achieved_buckets": {
                bucket: sum(
                    1
                    for record in composed
                    if _record_age(record, now) is not None
                    and _age_bucket(_record_age(record, now)) == bucket
                )
                for bucket in _AGE_BINS
            },
            "n_protected_seeds": len(protected),
            "n_dropped": len(dropped),
            "dropped_titles": [
                str(record.get("title") or "")[:160] for record in dropped
            ],
            "n_recent_before": sum(
                1
                for record in pool
                if _record_age(record, now) is not None
                and _record_age(record, now) <= 2
            ),
            "n_recent_after": sum(
                1
                for record in composed
                if _record_age(record, now) is not None
                and _record_age(record, now) <= 2
            ),
            "n_retrieved_after": sum(
                1
                for record in composed
                if not (record.get("seeded") or record.get("seed_reference"))
            ),
            "band_met": _band_met(achieved),
            "reason": (
                "two-sided composition to the pooled pre-2022 anchor profile "
                "(H31); canon minimum protected"
                if _band_met(achieved)
                else "two-sided composition applied but the candidate pool "
                "cannot reach the pre-2022 band"
            ),
        }
    )
    return composed, report

#: Phase 1c semantic threshold, kept as the fallback and as the report's
#: threshold key (the ProblemFormulator log line still reads it).
DEFAULT_SEMANTIC_THRESHOLD = 0.05

#: Environment switch: when set to one of these the default network paths
#: (LLM judge) are disabled for offline work.
_OFF_ENV = {"0", "off", "false", "no", "disabled"}

Judge = Callable[[str], str]

_STOP = {
    "the", "a", "an", "and", "or", "of", "in", "on", "for", "to", "with",
    "by", "from", "is", "are", "was", "were", "be", "this", "that", "these",
    "those", "as", "at", "it", "its", "their", "we", "our", "using", "use",
    "study", "paper", "research", "effect", "effects", "analysis",
}

#: Unambiguous education / student terms. "dropout" itself is deliberately
#: NOT here: it is the ambiguous term the collision rule resolves.
_EDUCATION_TERMS = {
    "school", "schools", "student", "students", "pupil", "pupils",
    "high school", "middle school", "elementary school", "secondary school",
    "graduate", "graduates", "graduation", "classroom", "classrooms",
    "teacher", "teachers", "enrollment", "enrolment", "education",
    "educational", "academic", "academic achievement", "grade", "grades",
    "ninth grade", "high-school", "college", "university", "undergraduate",
    "attendance", "absenteeism", "curriculum", "campus", "school district",
    "k-12", "student achievement",
}

#: Terms that mark the neural-network sense of "dropout".
_NEURAL_DROPOUT_TERMS = {
    "neural", "neurons", "deep learning", "network", "networks",
    "transformer", "transformers", "convolution", "convolutional",
    "regularization", "regularisation", "overfitting", "overfit",
    "dropout layer", "dropout rate", "dropout probability",
    "dropout operation", "activation", "attention", "segmentation",
    "mnist", "cifar", "imagenet", "language model", "language models",
    "llm", "llms", "generative model", "batch normalization", "encoder",
    "decoder", "architecture", "monte-carlo dropout", "monte carlo dropout",
    "frequency dropout", "variational dropout", "bayesian neural",
    "recurrent", "lstm", "gru", "cnn", "rnn", "gpt", "training epochs",
    "model training", "hidden layers", "skip connection",
}

#: Terms that mark the non-school senses of "engagement".
_NON_SCHOOL_ENGAGEMENT_TERMS = {
    "short video", "short videos", "short-video", "video recommendation",
    "multimodal models", "user engagement", "customer engagement",
    "consumer engagement", "brand", "marketing", "social media",
    "social-media", "audience", "audiences", "patient", "patients",
    "patient engagement", "healthcare", "health care", "clinical",
    "hospital", "medical", "therapy", "treatment", "adherence",
    "digital intervention", "technology prototypes", "technology prototype",
    "mobile app", "app engagement", "website engagement", "click-through",
    "streaming", "viewers", "recommendation system", "online platform users",
}

_TOKEN_RE = re.compile(r"[a-z][a-z0-9'-]{2,}")


def _tokens(text: str) -> set[str]:
    return {t for t in _TOKEN_RE.findall((text or "").lower()) if t not in _STOP}


def _normalized(text: str) -> str:
    return " " + re.sub(r"[^a-z0-9]+", " ", (text or "").lower()).strip() + " "


def _has_any(text: str, terms: Iterable[str]) -> bool:
    """True when any single-token or multi-word term is present in text."""
    haystack = _normalized(text)
    for term in terms:
        needle = _normalized(term)
        if needle.strip() and needle in haystack:
            return True
    return False


def _item_text(item: Mapping[str, Any]) -> str:
    parts = [
        str(item.get("title") or ""),
        str(item.get("abstract") or ""),
        str(item.get("venue") or ""),
    ]
    return " ".join(parts)


def _item_title(item: Mapping[str, Any]) -> str:
    return str(item.get("title") or "").strip()


# ---------------------------------------------------------------------------
# Deterministic collision rules (F25)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Judgment:
    """One relevance verdict, with where it came from."""

    relevance: str
    reason: str = ""
    source: str = "heuristic"
    rule: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "relevance": self.relevance,
            "reason": self.reason,
            "source": self.source,
            "rule": self.rule,
        }


def collision_judgment(item: Mapping[str, Any]) -> Optional[Judgment]:
    """Return an off-domain judgment for a known keyword collision, else None.

    Two collisions are named in F25 and are decided deterministically:

    * "dropout" in a neural-network/ML architecture sense (regularisation)
      versus students leaving school;
    * "engagement" with short videos, patients, customers or users versus
      school engagement.

    The rules fire only when the off-domain vocabulary is present AND the
    unambiguous education vocabulary is absent, so a genuine dropout
    prediction or school-engagement paper that also mentions neural networks
    or videos is not swept up.
    """
    text = _item_text(item)
    lowered = text.lower()
    has_education = _has_any(text, _EDUCATION_TERMS)

    if "dropout" in lowered and not has_education and _has_any(
        text, _NEURAL_DROPOUT_TERMS
    ):
        return Judgment(
            relevance=OFF_DOMAIN,
            reason=(
                "neural-network dropout (regularisation), not students "
                "leaving school"
            ),
            source="collision_rule",
            rule="dropout_neural_collision",
        )

    if "engagement" in lowered and not has_education and _has_any(
        text, _NON_SCHOOL_ENGAGEMENT_TERMS
    ):
        return Judgment(
            relevance=OFF_DOMAIN,
            reason=(
                "engagement with short videos/patients/users, not school "
                "engagement"
            ),
            source="collision_rule",
            rule="engagement_non_school_collision",
        )

    return None


# ---------------------------------------------------------------------------
# LLM judgment
# ---------------------------------------------------------------------------

_JUDGE_SYSTEM = """You are screening retrieved papers for a literature review.
Classify EACH candidate's relevance to the research question and its constructs.

Definitions:
- relevant: studies the same construct-outcome relationship, the same prediction
  task or the same estimand as the research question, in any population, country
  or level of schooling. A different sample alone never makes a paper tangential.
- tangential: adjacent context (a related construct or outcome), or a method the
  analysis directly needs, but not evidence about the research question.
- off-domain: a different phenomenon that merely shares a keyword. A paper about
  the same phenomenon in another population is relevant or tangential, never
  off-domain.

Known keyword collisions to reject as off-domain:
- "dropout": neural-network regularisation (dropout layers, frequency dropout,
  Monte-Carlo dropout, segmentation, language models) is NOT students leaving
  school.
- "engagement": short videos, patients, customers, users or social-media
  audiences are NOT school engagement.

Return ONLY valid JSON, no prose, no code fences:
{"decisions": [{"index": 0, "relevance": "relevant|tangential|off-domain", "reason": "<= 20 words"}]}
Emit exactly one decision per candidate."""

_RETRY_REMINDER = (
    "\n\nYour previous answer was not valid JSON with one decision per "
    "candidate. Return ONLY the JSON object described above."
)


def _format_candidate(
    index: int, item: Mapping[str, Any], abstract_chars: int = 600
) -> str:
    title = _item_title(item) or "(untitled)"
    year = item.get("year")
    venue = str(item.get("venue") or "").strip()
    authors = item.get("authors") or []
    if isinstance(authors, list):
        authors_txt = ", ".join(str(a) for a in authors[:4])
    else:
        authors_txt = str(authors)
    abstract = re.sub(r"\s+", " ", str(item.get("abstract") or "")).strip()
    if len(abstract) > abstract_chars:
        abstract = abstract[:abstract_chars].rstrip() + "..."
    bits = [str(index) + ". " + title]
    meta = " | ".join(
        part for part in (str(year) if year else "", venue, authors_txt) if part
    )
    if meta:
        bits.append("   (" + meta + ")")
    if abstract:
        bits.append("   Abstract: " + abstract)
    return "\n".join(bits)


def build_judge_prompt(
    candidates: list[Mapping[str, Any]],
    rq: str,
    constructs: list[str],
) -> str:
    """Prompt for one batch. Exposed for tests and for the audit trail."""
    lines = [_JUDGE_SYSTEM, "", "Research question: " + (rq or "(not supplied)")]
    if constructs:
        lines.append("Constructs of interest: " + "; ".join(constructs))
    lines.append("")
    lines.append("Candidates (" + str(len(candidates)) + "):")
    for offset, item in enumerate(candidates):
        lines.append(_format_candidate(offset, item))
    return "\n".join(lines)


def _normalize_label(raw: Any) -> Optional[str]:
    if not isinstance(raw, str):
        return None
    value = raw.strip().lower().replace("_", "-").replace(" ", "-")
    if value in VALID_LABELS:
        return value
    if value in {"offdomain", "off-domain", "irrelevant", "off-topic"}:
        return OFF_DOMAIN
    if value in {"tangential", "adjacent", "contextual"}:
        return TANGENTIAL
    if value in {"relevant", "on-topic", "direct"}:
        return RELEVANT
    return None


def parse_judge_response(
    text: str, expected: int
) -> tuple[dict[int, Judgment], list[str]]:
    """Parse the model's JSON decisions. Returns (by_index, problems)."""
    decisions: dict[int, Judgment] = {}
    problems: list[str] = []
    if not isinstance(text, str) or not text.strip():
        return decisions, ["empty model response"]
    candidate = text.strip()
    candidate = re.sub(r"^\s*" + chr(96) * 3 + r"(?:json)?\s*", "", candidate)
    candidate = re.sub(r"\s*" + chr(96) * 3 + r"\s*$", "", candidate)
    start = candidate.find("{")
    end = candidate.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return decisions, ["no JSON object in model response"]
    try:
        payload = json.loads(candidate[start : end + 1])
    except ValueError as exc:
        return decisions, ["invalid JSON: " + str(exc)]
    if isinstance(payload, dict):
        raw_decisions = payload.get("decisions") or payload.get("results") or []
    elif isinstance(payload, list):
        raw_decisions = payload
    else:  # pragma: no cover - defensive
        raw_decisions = []
    if not isinstance(raw_decisions, list):
        return decisions, ["decisions is not a list"]
    for entry in raw_decisions:
        if not isinstance(entry, dict):
            problems.append("non-object decision")
            continue
        try:
            index = int(entry.get("index"))
        except (TypeError, ValueError):
            problems.append("decision without integer index")
            continue
        label = _normalize_label(entry.get("relevance"))
        if label is None:
            problems.append("invalid relevance label at index " + str(index))
            continue
        reason = re.sub(r"\s+", " ", str(entry.get("reason") or "")).strip()[:300]
        decisions[index] = Judgment(
            relevance=label, reason=reason, source="llm", rule=""
        )
    if len(decisions) != expected:
        missing = sorted(set(range(expected)) - set(decisions))
        if missing:
            problems.append("no decision for index(es) " + str(missing[:8]))
    return decisions, problems


@dataclass
class LLMJudge:
    """A callable wrapper that carries the provider/model for the report."""

    call: Callable[[str], str]
    provider: str = ""
    model: str = ""

    def __call__(self, prompt: str) -> str:
        return self.call(prompt)


def _config_path() -> Path:
    return Path(__file__).resolve().parents[1] / "config.yaml"


def load_pipeline_config() -> dict[str, Any]:
    """Best-effort load of the repo config; empty dict if unavailable."""
    try:
        import yaml

        path = _config_path()
        if not path.exists():
            return {}
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:  # noqa: BLE001 - missing/broken config is not fatal
        return {}


def network_defaults_enabled() -> bool:
    """Whether default network paths (LLM judge) may run.

    Inside pytest (PYTEST_CURRENT_TEST is set by pytest during a test call)
    the network paths are off unless a test explicitly injects a callable.
    That keeps the suite hermetic without asking every test to patch the
    module.
    """
    if os.environ.get("EDMARS_LITERATURE_JUDGE", "").strip().lower() in _OFF_ENV:
        return False
    if os.environ.get("EDMARS_OFFLINE", "").strip().lower() in {"1", "true", "yes"}:
        return False
    if os.environ.get("PYTEST_CURRENT_TEST"):
        return False
    return True


def _provider_api_key(provider: str) -> str:
    if provider == "gemini":
        return (os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or "").strip()
    env_name = {
        "deepseek": "DEEPSEEK_API_KEY",
        "openai": "OPENAI_API_KEY",
        "anthropic": "ANTHROPIC_API_KEY",
        "minimax": "MINIMAX_API_KEY",
    }.get(provider, "ANTHROPIC_API_KEY")
    return os.environ.get(env_name, "").strip()


def make_llm_judge(
    config: Optional[Mapping[str, Any]] = None,
    *,
    output_dir: Optional[str] = None,
    run_guard: Any = None,
    stage: str = "FORMULATING",
    agent: str = "literature_relevance_judge",
) -> Optional[LLMJudge]:
    """Build the repo-configured relevance judge, or None when unavailable.

    Phase 1j T3: when the judge is built for a live run, output_dir makes
    every judged call write one row to the run's token_usage.jsonl and
    run_guard checks the per-run limits before the call and counts it after.
    This call path is inside the ProblemFormulator stage and used to bill
    with no row anywhere in the run's ledger.

    Provider/model resolution uses the same
    src.agents.provider_resolver.resolve_provider_for_stage the agents use,
    with the problem_formulator stage as the key (literature work runs
    there). API keys come only from the environment (loaded from .env by
    src.main); nothing is hardcoded and nothing is logged.

    Returns None when the network path is disabled, when the provider SDK or
    key is missing, or when the provider is unsupported. Callers then fall
    back to the semantic threshold.
    """
    if not network_defaults_enabled():
        return None
    cfg: Mapping[str, Any] = config if config is not None else load_pipeline_config()
    lit_cfg = cfg.get("literature") or {}
    rel_cfg = lit_cfg.get("relevance_judge") if isinstance(lit_cfg, Mapping) else None
    if not isinstance(rel_cfg, Mapping) or not rel_cfg.get("model"):
        rel_cfg = lit_cfg.get("citation_fidelity") if isinstance(lit_cfg, Mapping) else None
    resolved_base_url: str | None = None
    if isinstance(rel_cfg, Mapping) and rel_cfg.get("model"):
        model = str(rel_cfg["model"]).strip()
        provider = str(rel_cfg.get("provider") or cfg.get("llm_provider") or "deepseek").strip()
        resolved_base_url = rel_cfg.get("base_url")
    else:
        try:
            from src.agents.provider_resolver import resolve_provider_for_stage

            resolved = resolve_provider_for_stage("problem_formulator", dict(cfg))
        except Exception:  # noqa: BLE001 - bad config means fallback, not crash
            return None
        provider = resolved.name
        model = resolved.model or "deepseek-flash"
        resolved_base_url = resolved.base_url
    from src.claude_cli_backend import resolve_claude_backend

    use_claude_cli = provider == "anthropic" and resolve_claude_backend(cfg) == "cli"
    api_key = _provider_api_key(provider)
    if not api_key and not use_claude_cli:
        return None

    def _before_call() -> None:
        if run_guard is not None:
            run_guard.before_call(stage=stage, agent=agent)

    def _meter(response: Any) -> None:
        if not output_dir:
            return
        from src.cost import record_response_usage

        usage = record_response_usage(
            str(output_dir),
            response,
            agent=agent,
            model=model,
            provider=provider,
            stage=stage,
        )
        if run_guard is not None and usage is not None:
            run_guard.observe(usage)

    try:
        if provider in ("deepseek", "openai", "gemini"):
            import openai  # type: ignore[import-not-found]

            provider_block = dict(cfg.get(provider) or {})
            base_url = resolved_base_url or provider_block.get("base_url")
            if not base_url and provider == "gemini":
                base_url = os.environ.get(
                    "GEMINI_BASE_URL",
                    "https://generativelanguage.googleapis.com/v1beta/openai/",
                )
            client_kwargs: dict[str, Any] = {"api_key": api_key}
            if base_url:
                client_kwargs["base_url"] = base_url
            client = openai.OpenAI(**client_kwargs)

            def _call(prompt: str) -> str:
                _before_call()
                req_kwargs: dict[str, Any] = {
                    "model": model,
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": 0,
                    "max_tokens": 1600,
                }
                if provider == "deepseek":
                    # Phase 1j Part 3: disable DeepSeek's default thinking mode.
                    req_kwargs["extra_body"] = {"thinking": {"type": "disabled"}}
                response = client.chat.completions.create(**req_kwargs)
                _meter(response)
                return response.choices[0].message.content or ""

            return LLMJudge(_call, provider=provider, model=model)
        if use_claude_cli:
            from src.claude_cli_backend import call_claude_detailed
            from src.cost import TokenUsage, record_usage

            def _call_anthropic_cli(prompt: str) -> str:
                _before_call()
                cli_res = call_claude_detailed(
                    prompt=prompt,
                    model=model,
                    backend="cli",
                    config=cfg,
                    effort="low",
                    max_tokens=1600,
                    unsupported_param_policy="warn",
                )
                if output_dir:
                    meta = cli_res.metadata
                    usage = TokenUsage(
                        agent=agent,
                        model=meta.actual_model or model,
                        provider=provider,
                        prompt_tokens=meta.total_prompt_tokens,
                        completion_tokens=meta.output_tokens,
                        cached_prompt_tokens=meta.cache_read_input_tokens,
                        cache_creation_tokens=meta.cache_creation_input_tokens,
                        stage=stage,
                        timestamp=meta.timestamp,
                        backend="cli",
                        billing_mode="subscription_included",
                        estimated_api_equivalent_cost_usd=meta.estimated_api_equivalent_cost_usd,
                        request_id=meta.request_id,
                        claude_code_version=meta.claude_code_version,
                    )
                    record_usage(str(output_dir), usage)
                    if run_guard is not None:
                        run_guard.observe(usage)
                return cli_res.text

            return LLMJudge(_call_anthropic_cli, provider=provider, model=model)
        if provider in ("anthropic", "minimax"):
            import anthropic  # type: ignore[import-not-found]
            from src.agents.base import should_omit_temperature

            client_kwargs = {"api_key": api_key}
            if provider == "minimax":
                minimax_block = dict(cfg.get("minimax") or {})
                client_kwargs["base_url"] = resolved_base_url or minimax_block.get(
                    "base_url", "https://api.minimax.io/anthropic"
                )
            client = anthropic.Anthropic(**client_kwargs)
            omit_temp = should_omit_temperature(model, provider=provider)
            is_haiku5 = "haiku-5" in str(model or "").lower()

            def _call_anthropic(prompt: str) -> str:
                _before_call()
                req_kwargs: dict[str, Any] = {
                    "model": model,
                    "max_tokens": 1600,
                    "messages": [{"role": "user", "content": prompt}],
                }
                if omit_temp and provider == "anthropic":
                    req_kwargs["output_config"] = {"effort": "low"}
                    if is_haiku5:
                        req_kwargs["thinking"] = {"type": "disabled"}
                response = client.messages.create(**req_kwargs)
                _meter(response)
                blocks = [
                    getattr(block, "text", "")
                    for block in getattr(response, "content", [])
                    if getattr(block, "type", "text") == "text"
                ]
                return "".join(block for block in blocks if isinstance(block, str))

            return LLMJudge(_call_anthropic, provider=provider, model=model)
    except Exception:  # noqa: BLE001 - SDK missing/import failure -> fallback
        return None
    return None


def _judge_descriptor(judge: Optional[Any]) -> dict[str, Any]:
    if judge is None:
        return {"mode": "semantic", "provider": None, "model": None}
    return {
        "mode": "llm",
        "provider": str(getattr(judge, "provider", "") or ""),
        "model": str(getattr(judge, "model", "") or ""),
    }


# ---------------------------------------------------------------------------
# Semantic fallback
# ---------------------------------------------------------------------------


def _semantic_score(item: Mapping[str, Any], question: set[str]) -> float:
    if not question:
        return 1.0
    text = _tokens(_item_text(item))
    if not text:
        return 0.0
    return len(text & question) / len(question)


def semantic_judgment(item: Mapping[str, Any], question: set[str]) -> Judgment:
    """Phase 1c behaviour as a fallback: pass the threshold or drop."""
    score = _semantic_score(item, question)
    if score >= DEFAULT_SEMANTIC_THRESHOLD:
        return Judgment(
            relevance=RELEVANT,
            reason="token overlap %.2f >= %.2f"
            % (score, DEFAULT_SEMANTIC_THRESHOLD),
            source="semantic_fallback",
            rule="semantic_threshold",
        )
    return Judgment(
        relevance=OFF_DOMAIN,
        reason="token overlap %.2f < %.2f"
        % (score, DEFAULT_SEMANTIC_THRESHOLD),
        source="semantic_fallback",
        rule="semantic_threshold",
    )


def _question_tokens_from(rq: Any, constructs: Iterable[str]) -> set[str]:
    parts = [str(rq or "")]
    parts.extend(str(c) for c in constructs if c)
    return _tokens(" ".join(parts))


# ---------------------------------------------------------------------------
# The pipeline API
# ---------------------------------------------------------------------------


def _title_key(title: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (title or "").lower()).strip()


def _title_similar(a: str, b: str) -> bool:
    ka, kb = _title_key(a), _title_key(b)
    if not ka or not kb:
        return False
    if ka == kb:
        return True
    ta, tb = set(ka.split()), set(kb.split())
    return len(ta & tb) / max(1, len(ta | tb)) >= 0.9


def _judge_candidates(
    items: list[dict[str, Any]],
    rq: str,
    constructs: list[str],
    *,
    judge: Optional[Any],
    question: set[str],
    max_judged: int,
    batch_size: int,
) -> tuple[list[Judgment], dict[str, Any]]:
    """Judge every item, collision rules first, model second, semantics last."""
    judgments: list[Judgment] = []
    pending: list[int] = []
    for index, item in enumerate(items):
        collision = collision_judgment(item)
        if collision is not None:
            judgments.append(collision)
        else:
            judgments.append(Judgment(relevance=RELEVANT, source="unset"))
            pending.append(index)

    meta: dict[str, Any] = {
        "judge": _judge_descriptor(judge),
        "n_collision_rules": sum(
            1 for judgment in judgments if judgment.source == "collision_rule"
        ),
        "n_judged_by_model": 0,
        "n_semantic_fallback": 0,
        "judge_problems": [],
    }
    if not pending:
        return judgments, meta

    if judge is None:
        for index in pending:
            judgments[index] = semantic_judgment(items[index], question)
            meta["n_semantic_fallback"] += 1
        return judgments, meta

    to_judge = pending[: max(0, max_judged)]
    overflow = pending[max(0, max_judged) :]
    for batch_start in range(0, len(to_judge), batch_size):
        batch_indices = to_judge[batch_start : batch_start + batch_size]
        batch_items = [items[i] for i in batch_indices]
        prompt = build_judge_prompt(batch_items, rq, constructs)
        decisions: dict[int, Judgment] = {}
        problem_sets: list[list[str]] = []
        for attempt in range(2):
            try:
                raw = judge(prompt if attempt == 0 else prompt + _RETRY_REMINDER)
            except Exception as exc:  # noqa: BLE001 - model failure is not fatal
                meta["judge_problems"].append(
                    "judge call failed: " + type(exc).__name__ + ": " + str(exc)
                )
                break
            attempt_decisions, attempt_problems = parse_judge_response(
                raw, len(batch_items)
            )
            # Phase 1j Part 3: a retry must not discard a valid decision the
            # first attempt already found. The 1i retries came back empty and
            # used to wipe a partial first answer.
            for offset, judgment in attempt_decisions.items():
                decisions.setdefault(offset, judgment)
            problem_sets.append(attempt_problems)
            if len(decisions) == len(batch_items):
                break
        if len(decisions) < len(batch_items):
            # Report a partial batch too, not only an entirely empty one.
            meta["judge_problems"].extend(
                (problem_sets[-1] if problem_sets else [])[:3]
            )
        for offset, global_index in enumerate(batch_indices):
            if offset in decisions:
                judgments[global_index] = decisions[offset]
                meta["n_judged_by_model"] += 1
            else:
                judgments[global_index] = semantic_judgment(
                    items[global_index], question
                )
                meta["n_semantic_fallback"] += 1
    for global_index in overflow:
        judgments[global_index] = semantic_judgment(items[global_index], question)
        meta["n_semantic_fallback"] += 1
    return judgments, meta


def _annotate(
    item: Mapping[str, Any],
    judgment: Judgment,
    extra: Optional[Mapping[str, Any]] = None,
) -> dict[str, Any]:
    annotated = dict(item)
    annotated["relevance"] = judgment.relevance
    annotated["relevance_reason"] = judgment.reason
    annotated["relevance_source"] = judgment.source
    if judgment.rule:
        annotated["relevance_rule"] = judgment.rule
    if judgment.source.startswith("collision_rule"):
        annotated["collision_rule"] = judgment.rule
    if extra:
        annotated.update(dict(extra))
    return annotated


def seed_to_paper(seed: Mapping[str, Any]) -> dict[str, Any]:
    """Convert one verified seed record into a Writer-pool paper record."""
    doi = str(seed.get("doi") or "").strip()
    seed_id = str(seed.get("id") or _title_key(str(seed.get("title") or "")))
    paper: dict[str, Any] = {
        "paperId": "seed_" + seed_id,
        "title": str(seed.get("title") or ""),
        "authors": [str(a) for a in (seed.get("authors") or [])],
        "year": seed.get("year"),
        "venue": str(seed.get("venue") or ""),
        "source": "seed",
        "seed_reference": True,
        "seeded": True,
        "relevance": RELEVANT,
        "relevance_reason": "verified foundational seed reference",
        "relevance_source": "seed",
        "verification_status": "SEED_VERIFIED",
        "seed_id": seed_id,
    }
    if doi:
        paper["doi"] = doi
        paper["externalIds"] = {"DOI": doi}
    openalex_id = str(seed.get("openalex_id") or "").strip()
    if openalex_id:
        paper["openalex_id"] = openalex_id
    abstract = str(seed.get("abstract") or "").strip()
    if abstract:
        # The citation-fidelity judge (section 5.3) reads this abstract; a
        # seed without one is recorded as not judged, never guessed.
        paper["abstract"] = abstract
    canon = seed.get("canon")
    if isinstance(canon, Mapping):
        paper["seed_canon"] = dict(canon)
        paper["seed_role"] = str(canon.get("role") or "")
    elif seed.get("canon_role"):
        # Seed records read straight from the registry carry canon_role, not
        # the selected-record canon block.
        role = str(seed.get("canon_role") or "")
        paper["seed_canon"] = {
            "topic": True,
            "methods": role == "methods",
            "topics": [],
            "role": role,
        }
        paper["seed_role"] = role
    return paper


def filter_literature(
    rq: Any,
    constructs: Iterable[str] | None,
    retrieved_items: Iterable[Mapping[str, Any]] | None,
    config: Optional[Mapping[str, Any]] = None,
    *,
    judge: Optional[Any] = None,
    search_again: Optional[
        Callable[[str, list[str], int], Iterable[Mapping[str, Any]]]
    ] = None,
    seeds: Iterable[Mapping[str, Any]] | None = None,
    tangential_cap: Optional[int] = None,
    min_relevant_pool: Optional[int] = None,
    max_judged: Optional[int] = None,
    batch_size: int = DEFAULT_JUDGE_BATCH_SIZE,
    output_dir: Optional[str] = None,
    run_guard: Any = None,
    stage: str = "FORMULATING",
) -> dict[str, Any]:
    """The section-5 literature filter: judgment, cap, seeds, age summary.

    Parameters
    ----------
    rq:
        Research question as a string (a research-spec dict is accepted; its
        research_question is used when present).
    constructs:
        Construct / predictor labels that define what relevant means.
    retrieved_items:
        Candidate paper records from the retrieval layer. Each is a mapping
        with at least title; abstract, venue, year and authors are used when
        present.
    config:
        The run config (only the literature section is consulted; all keys
        optional).
    judge:
        Callable prompt -> response text for the model judgment. When
        omitted, the repo-configured provider is used if available and the
        network defaults are enabled.
    search_again:
        Optional hook called once when the relevant pool is thin:
        search_again(rq, constructs, deficit) -> new candidate records.
        Junk is still never rescued into the pool.
    seeds:
        Verified seed works (already filtered to status == verified).
    tangential_cap / min_relevant_pool / max_judged:
        Override the module defaults; the config keys
        literature.tangential_cap etc. are used when unset.
    """
    lit_cfg = dict((config or {}).get("literature") or {})
    if tangential_cap is None:
        tangential_cap = int(lit_cfg.get("tangential_cap", DEFAULT_TANGENTIAL_CAP))
    if min_relevant_pool is None:
        min_relevant_pool = int(
            lit_cfg.get("min_relevant_pool", DEFAULT_MIN_RELEVANT_POOL)
        )
    if max_judged is None:
        max_judged = int(lit_cfg.get("max_judged", DEFAULT_MAX_JUDGED))

    if isinstance(rq, Mapping):
        spec = rq
        rq_text = str(spec.get("research_question") or "")
        construct_list = [
            str(c) for c in (constructs or spec.get("constructs") or [])
        ]
    else:
        rq_text = str(rq or "")
        construct_list = [str(c) for c in (constructs or [])]
    question = _question_tokens_from(rq_text, construct_list)

    raw_items = [dict(item) for item in (retrieved_items or []) if item]
    items: list[dict[str, Any]] = []
    for item in raw_items:
        if any(_title_similar(_item_title(item), _item_title(known)) for known in items):
            continue
        items.append(item)

    effective_judge = judge
    if effective_judge is None and lit_cfg.get("relevance_judgment", True):
        effective_judge = make_llm_judge(
            config,
            output_dir=output_dir,
            run_guard=run_guard,
            stage=stage,
        )

    judgments, judge_meta = _judge_candidates(
        items,
        rq_text,
        construct_list,
        judge=effective_judge,
        question=question,
        max_judged=max(0, max_judged),
        batch_size=max(1, batch_size),
    )

    decisions: list[dict[str, Any]] = []
    relevant: list[dict[str, Any]] = []
    tangential: list[dict[str, Any]] = []
    off_domain: list[dict[str, Any]] = []
    for index, item in enumerate(items):
        score = round(_semantic_score(item, question), 3)
        judgment = judgments[index]
        annotated = _annotate(item, judgment, {"relevance_score": score})
        decisions.append(
            {
                "index": index,
                "title": _item_title(item)[:200],
                "venue": str(item.get("venue") or ""),
                "year": item.get("year"),
                **judgment.to_dict(),
                "semantic_score": score,
            }
        )
        if judgment.relevance == RELEVANT:
            relevant.append(annotated)
        elif judgment.relevance == TANGENTIAL:
            tangential.append(annotated)
        else:
            off_domain.append(annotated)

    def _score_of(record: Mapping[str, Any]) -> float:
        return float(record.get("relevance_score") or 0.0)

    tangential.sort(key=lambda r: -_score_of(r))
    tangential_kept = tangential[: max(0, tangential_cap)]
    tangential_dropped = tangential[max(0, tangential_cap) :]

    report: dict[str, Any] = {
        "schema": "literature_filter_v2",
        "judge": judge_meta["judge"],
        "threshold": DEFAULT_SEMANTIC_THRESHOLD,
        "tangential_cap": tangential_cap,
        "min_relevant_pool": min_relevant_pool,
        "max_judged": max_judged,
        "n_in": len(items),
        "n_relevant": len(relevant),
        "n_tangential": len(tangential),
        "n_tangential_kept": len(tangential_kept),
        "n_off_domain": len(off_domain),
        "n_collision_rules": judge_meta["n_collision_rules"],
        "n_judged_by_model": judge_meta["n_judged_by_model"],
        "n_semantic_fallback": judge_meta["n_semantic_fallback"],
        "judge_problems": judge_meta["judge_problems"][:5],
        "collision_rules": _count_rules(decisions),
    }

    # ---- thin pool: one more search, never a junk rescue -----------------
    thin_pool = len(relevant) < min_relevant_pool
    searched_again = False
    n_from_second_search = 0
    if thin_pool and search_again is not None:
        searched_again = True
        deficit = max(0, min_relevant_pool - len(relevant))
        try:
            extra_items = [
                dict(item)
                for item in (search_again(rq_text, construct_list, deficit) or [])
                if item
            ]
        except Exception as exc:  # noqa: BLE001 - a failed second search is logged
            extra_items = []
            report["search_again_error"] = type(exc).__name__ + ": " + str(exc)
        new_items = [
            item
            for item in extra_items
            if not any(
                _title_similar(_item_title(item), _item_title(known))
                for known in items
            )
        ]
        if new_items:
            extra_judgments, _extra_meta = _judge_candidates(
                new_items,
                rq_text,
                construct_list,
                judge=effective_judge,
                question=question,
                max_judged=max(0, max_judged),
                batch_size=max(1, batch_size),
            )
            for extra_index, item in enumerate(new_items):
                score = round(_semantic_score(item, question), 3)
                judgment = extra_judgments[extra_index]
                annotated = _annotate(item, judgment, {"relevance_score": score})
                decision = {
                    "index": len(items) + extra_index,
                    "title": _item_title(item)[:200],
                    "venue": str(item.get("venue") or ""),
                    "year": item.get("year"),
                    **judgment.to_dict(),
                    "semantic_score": score,
                    "from_second_search": True,
                }
                decisions.append(decision)
                if judgment.relevance == RELEVANT:
                    relevant.append(annotated)
                    n_from_second_search += 1
                elif judgment.relevance == TANGENTIAL:
                    tangential.append(annotated)
                else:
                    off_domain.append(annotated)
            tangential.sort(key=lambda r: -_score_of(r))
            tangential_kept = tangential[: max(0, tangential_cap)]
            tangential_dropped = tangential[max(0, tangential_cap) :]
            items.extend(new_items)
    report.update(
        {
            "thin_pool": thin_pool,
            "searched_again": searched_again,
            "n_from_second_search": n_from_second_search,
            "pool_empty": not relevant and not tangential_kept,
        }
    )

    # ---- verified foundational seeds ------------------------------------
    injected_seeds: list[dict[str, Any]] = []
    seed_records = [record for record in (seeds or []) if record]
    if "max_seed_injections" in lit_cfg:
        max_seed_injections = int(lit_cfg.get("max_seed_injections") or 0)
    else:
        max_seed_injections = len(seed_records)
    known_titles = [_item_title(item) for item in items] + [
        _item_title(record) for record in tangential
    ]
    for seed in seed_records:
        if len(injected_seeds) >= max(0, max_seed_injections):
            break
        verification = seed.get("verification") or {}
        status = ""
        if isinstance(verification, Mapping):
            status = str(verification.get("status") or "")
        if status != "verified":
            continue
        paper = seed_to_paper(seed)
        if not paper["title"]:
            continue
        if any(_title_similar(paper["title"], known) for known in known_titles):
            continue
        injected_seeds.append(paper)
        known_titles.append(paper["title"])
    report["n_seeded"] = len(injected_seeds)
    report["injected_seeds"] = [paper["seed_id"] for paper in injected_seeds]

    kept: list[dict[str, Any]] = []
    for record in relevant:
        kept.append({**record, "seeded": False})
    for record in tangential_kept:
        kept.append({**record, "seeded": False})
    kept.extend(injected_seeds)
    # PHASE1F section 6: reference composition is a per-family retrieval fix
    # (the dropout family's retrieved pool was recency-skewed, 47-57% of its
    # references from the last two years). A family opts in in the registry so
    # the change cannot silently reshape the other families' bibliographies.
    compose_enabled = False
    try:
        from src.literature_seeds import classify_spec, load_seeds

        registry = load_seeds()
        spec_mapping = (
            rq
            if isinstance(rq, Mapping)
            else {"research_question": str(rq or ""), "task_type": ""}
        )
        family_name = classify_spec(spec_mapping, None)
        family_block = (registry.get("spec_families") or {}).get(family_name) or {}
        compose_enabled = bool(family_block.get("reference_composition"))
    except (ValueError, OSError, ImportError):
        compose_enabled = False
    if compose_enabled:
        kept, composition = compose_reference_pool(
            kept, now_year=int(lit_cfg.get("now_year") or 0) or None
        )
    else:
        composition = {"reason": "reference composition is not enabled for this family"}
    report["reference_composition"] = composition
    report["n_kept"] = len(kept)
    report["n_dropped"] = len(off_domain) + len(tangential_dropped)
    report["dropped"] = [
        {
            "title": str(record.get("title") or "")[:160],
            "relevance": str(record.get("relevance") or ""),
            "reason": str(record.get("relevance_reason") or "")[:200],
            "rule": str(record.get("relevance_rule") or ""),
        }
        for record in (off_domain + tangential_dropped)[:40]
    ]
    report["n_low_visibility"] = 0  # filled by the quality layer when it scores venues

    return {
        "kept": kept,
        "dropped": [dict(record) for record in (off_domain + tangential_dropped)],
        "tangential_kept": [dict(record) for record in tangential_kept],
        "off_domain": [dict(record) for record in off_domain],
        "decisions": decisions,
        "injected_seeds": injected_seeds,
        "report": report,
    }


def _count_rules(decisions: Iterable[Mapping[str, Any]]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for decision in decisions:
        rule = str(decision.get("rule") or "")
        if rule:
            counts[rule] = counts.get(rule, 0) + 1
    return counts


def seed_paper_is_verified(seed: Mapping[str, Any]) -> bool:
    """True when a seed record's verification block says verified."""
    verification = seed.get("verification") or {}
    if isinstance(verification, Mapping):
        return str(verification.get("status") or "") == "verified"
    return False
