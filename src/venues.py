r"""Venue profiles: the manuscript's style is data, not a branch.

Audit section 7: "make style and venue configurable - conference (ACM sigconf)
or journal (APA 7), chosen through venue profiles in data_registry/. Each
profile carries structure, length, the reporting standards to follow ... and
the matching LSAR venue."

Before this, the style came from one config key (writer.venue_format) with no
structure, no length target and no reporting standard attached, and the LSAR
venue was a separate string in a different block -- two places to get wrong.

2026-11-01, the ACM-output root cause. Three defects composed to make every
Phase 1 paper compile with \documentclass[sigconf]{acmart}:

1. `resolve_venue` used `writer.venue or review_gate.venue`, so the *review
   gate's* venue decided the *manuscript's* style. The shipped config has
   `review_gate.venue: EDM` and no writer venue, so every run resolved to the
   EDM conference profile.
2. The Writer let a resolved profile overwrite an explicit
   `writer.venue_format: journal`, so even the run configs that asked for a
   journal paper got the conference template.
3. A configured-but-unloadable venue returned None (conference behaviour)
   instead of failing, so a typo degraded silently to ACM output.

This module now keeps the two questions apart: :func:`resolve_venue` answers
"what is the manuscript written for" (writer.venue only, strict), and
:func:`resolve_gate_venue` answers "which LSAR venue reviews it" (the
manuscript venue's `lsar_venue`, falling back to review_gate.venue only when
no manuscript venue is configured).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import yaml

VENUES_DIR = Path("data_registry") / "venues"

CONFERENCE = "conference"
JOURNAL = "journal"
STYLES = (CONFERENCE, JOURNAL)

#: Each style reads its OWN config key. The journal path used to read
#: `paper_template_v2` (the acmart file), so setting that key in a journal
#: run silently produced an ACM preamble.
TEMPLATE_KEYS = {JOURNAL: "paper_template_journal", CONFERENCE: "paper_template_v2"}

DEFAULT_TEMPLATES = {
    JOURNAL: "templates/paper_template_journal.tex",
    CONFERENCE: "templates/paper_template_v2.tex",
}

#: The LaTeX class each style must be typeset with, unless the profile names
#: another one (the journal-format check reads `required_class`).
REQUIRED_CLASS = {JOURNAL: "apa7", CONFERENCE: "acmart"}


class VenueError(ValueError):
    """A venue profile is missing or malformed."""


class TemplateStyleError(RuntimeError):
    """A template does not match the style the run asked for.

    Raised rather than shipped: producing an conference-template manuscript
    for a journal venue is exactly the defect this class exists to make
    impossible to do silently.
    """


def _opt_int(value: Any) -> Optional[int]:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return int(value)
    return None


@dataclass(frozen=True)
class Section:
    section: str
    words: int


@dataclass(frozen=True)
class VenueProfile:
    name: str
    full_name: str
    style: str
    template: str
    lsar_venue: str
    lsar_calibrated: bool
    reporting_standard: dict[str, Any]
    structure: tuple[Section, ...]
    length: dict[str, Any]
    source: str = ""
    latex_class: str = ""
    guidelines: dict[str, Any] = field(default_factory=dict)

    @property
    def is_conference(self) -> bool:
        return self.style == CONFERENCE

    @property
    def required_class(self) -> str:
        """The LaTeX class this venue's manuscripts must use."""
        return self.latex_class or REQUIRED_CLASS[self.style]

    @property
    def template_key(self) -> str:
        """The `paths.` key this profile's template is configured under."""
        return TEMPLATE_KEYS[self.style]

    def section_names(self) -> list[str]:
        return [s.section for s in self.structure]

    # -- length limits -------------------------------------------------
    @property
    def body_words_target(self) -> Optional[int]:
        return _opt_int(self.length.get("body_words_target"))

    @property
    def body_words_max(self) -> Optional[int]:
        return _opt_int(self.length.get("body_words_max"))

    @property
    def body_words_min(self) -> Optional[int]:
        return _opt_int(self.length.get("body_words_min"))

    @property
    def abstract_words_max(self) -> Optional[int]:
        return _opt_int(self.length.get("abstract_words_max"))

    # -- author guidelines ---------------------------------------------
    @property
    def guidelines_url(self) -> str:
        return str(self.guidelines.get("url") or "")

    @property
    def guidelines_retrieved_at(self) -> str:
        return str(self.guidelines.get("retrieved_at") or "")

    @property
    def limits_verified(self) -> bool:
        """False when the limits are APA-7 defaults, not the venue's own.

        An UNVERIFIED limit is reported, never enforced: the check says what
        the manuscript counts and that the limit could not be confirmed.
        """
        return bool(self.guidelines.get("verified")) and bool(
            self.body_words_max or self.abstract_words_max
        )

    @property
    def qmar_venue(self) -> str:
        return self.lsar_venue

    @property
    def qmar_calibrated(self) -> bool:
        return self.lsar_calibrated

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "full_name": self.full_name,
            "style": self.style,
            "template": self.template,
            "lsar_venue": self.lsar_venue,
            "lsar_calibrated": self.lsar_calibrated,
            "qmar_venue": self.qmar_venue,
            "qmar_calibrated": self.qmar_calibrated,
            "reporting_standard": self.reporting_standard,
            "structure": [
                {"section": s.section, "words": s.words} for s in self.structure
            ],
            "length": self.length,
            "latex_class": self.required_class,
            "guidelines": self.guidelines,
            "limits_verified": self.limits_verified,
        }


def _require(data: dict[str, Any], key: str, source: str) -> Any:
    if key not in data:
        raise VenueError(f"{source}: missing required key '{key}'")
    return data[key]


def parse_profile(data: dict[str, Any], *, source: str = "<memory>") -> VenueProfile:
    """Validate and build a profile. Raises VenueError on anything missing."""
    style = str(_require(data, "style", source))
    if style not in STYLES:
        raise VenueError(f"{source}: style must be one of {list(STYLES)}, got {style!r}")
    raw_structure = data.get("structure") or []
    sections: list[Section] = []
    for entry in raw_structure:
        if not isinstance(entry, dict) or "section" not in entry:
            raise VenueError(f"{source}: each structure entry needs a 'section'")
        words = entry.get("words", 0)
        sections.append(Section(section=str(entry["section"]), words=int(words)))
    return VenueProfile(
        name=str(_require(data, "name", source)),
        full_name=str(data.get("full_name") or data.get("name")),
        style=style,
        template=str(_require(data, "template", source)),
        lsar_venue=str(data.get("qmar_venue") or data.get("lsar_venue") or ""),
        lsar_calibrated=bool(
            data.get("qmar_calibrated", data.get("lsar_calibrated", False))
        ),
        reporting_standard=dict(data.get("reporting_standard") or {}),
        structure=tuple(sections),
        length=dict(data.get("length") or {}),
        source=source,
        latex_class=str(data.get("latex_class") or ""),
        guidelines=dict(data.get("guidelines") or {}),
    )


_VENUE_ALIASES: dict[str, str] = {
    "jebs": "jebs",
    "journal of educational and behavioral statistics": "jebs",
    "mbr": "mbr",
    "multivariate behavioral research": "mbr",
    "brm": "brm",
    "behavior research methods": "brm",
    "psychological methods": "psychological_methods",
    "psychometrika": "psychometrika",
    "biometrical journal": "biometrical_journal",
    "statistics in medicine": "statistics_in_medicine",
    "aera open": "aera_open",
    "smr": "smr_sociology",
    "smr_sociology": "smr_sociology",
    "sociological methods & research": "smr_sociology",
    "sociological methods and research": "smr_sociology",
    "aje": "aje_epidemiology",
    "aje_epidemiology": "aje_epidemiology",
    "american journal of epidemiology": "aje_epidemiology",
    "jasa": "jasa_applications",
    "jasa_applications": "jasa_applications",
    "journal of the american statistical association": "jasa_applications",
    "journal of the american statistical association (applications and case studies)": "jasa_applications",
    "psychological science": "psychological_science",
    "jem": "jem",
    "journal of educational measurement": "jem",
    "jree": "jree",
    "journal of research on educational effectiveness": "jree",
    "rsm": "research_synthesis_methods",
    "research_synthesis_methods": "research_synthesis_methods",
    "research synthesis methods": "research_synthesis_methods",
    "psych_bull": "psychological_bulletin",
    "pbull": "psychological_bulletin",
    "psychological_bulletin": "psychological_bulletin",
    "psychological bulletin": "psychological_bulletin",
    "rer": "review_of_educational_research",
    "review_of_educational_research": "review_of_educational_research",
    "review of educational research": "review_of_educational_research",
    "jedm": "jedm",
    "journal of educational data mining": "jedm",
    "jla": "jla",
    "journal of learning analytics": "jla",
    "edm": "edm",
    "edm: international conference on educational data mining": "edm",
}


def _norm_venue_title(text: str) -> str:
    import re

    t = (text or "").strip().lower().replace("&", " and ")
    t = re.sub(r"\([^)]*\)", " ", t)
    return re.sub(r"\s+", " ", t).strip(" :,-_")


def load_venue(name: str, venues_dir: Optional[Path] = None) -> VenueProfile:
    """Load a venue profile by ID, slug, or full journal title (case-insensitive).

    Accepts canonical profile stems (``'PSYCHOLOGICAL_METHODS'``, ``'JEBS'``) as well
    as human-readable journal titles emitted by discovery (``'Psychological Methods'``,
    ``'Journal of Educational and Behavioral Statistics'``, ``'Sociological Methods & Research'``).
    """
    import re

    root = Path(venues_dir) if venues_dir is not None else VENUES_DIR
    raw = (name or "").strip()
    low = raw.lower()
    snake = re.sub(r"[^a-z0-9]+", "_", low).strip("_")

    candidates: list[Path] = []
    if low:
        candidates.append(root / f"{low}.yaml")
    if snake and snake != low:
        candidates.append(root / f"{snake}.yaml")
    alias_stem = _VENUE_ALIASES.get(low) or _VENUE_ALIASES.get(_norm_venue_title(low))
    if alias_stem:
        candidates.append(root / f"{alias_stem}.yaml")

    path: Optional[Path] = next((p for p in candidates if p.is_file()), None)
    if path is None and root.is_dir() and low:
        norm_q = _norm_venue_title(low)
        for yp in sorted(root.glob("*.yaml")):
            try:
                ydata = yaml.safe_load(yp.read_text(encoding="utf-8")) or {}
            except (OSError, yaml.YAMLError):
                continue
            y_name = str(ydata.get("name") or "").strip().lower()
            y_full = str(ydata.get("full_name") or "").strip().lower()
            if low in {y_name, y_full} or (norm_q and norm_q == _norm_venue_title(y_full)):
                path = yp
                break

    if path is None or not path.exists():
        available = (
            sorted(p.stem.upper() for p in root.glob("*.yaml")) if root.exists() else []
        )
        raise VenueError(
            f"no venue profile for {name!r} in {root} (available: {available})"
        )
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return parse_profile(data, source=str(path))


def available_venues(venues_dir: Optional[Path] = None) -> list[str]:
    root = Path(venues_dir) if venues_dir is not None else VENUES_DIR
    if not root.exists():
        return []
    return sorted(p.stem.upper() for p in root.glob("*.yaml"))


def resolve_venue(
    config: dict[str, Any], *, venues_dir: Optional[Path] = None
) -> Optional[VenueProfile]:
    """The venue this **manuscript** is written for, or None when none is set.

    Only `writer.venue` is consulted. The review gate's venue is a review
    concern and used to be the fallback here, which is how the shipped
    `review_gate.venue: EDM` made every journal run compile the ACM
    conference template.

    A configured name that does not load raises :class:`VenueError`. Falling
    back to conference is exactly the silent degradation this fixes.

    None keeps the pre-profile behaviour for an old config: the Writer's own
    `writer.venue_format` key decides, defaulting to conference.
    """
    writer = (config or {}).get("writer") or {}
    name = writer.get("venue")
    if not name:
        return None
    return load_venue(str(name), venues_dir)


def resolve_gate_venue(
    config: dict[str, Any], *, venues_dir: Optional[Path] = None
) -> tuple[Optional[str], Optional[VenueProfile]]:
    """(LSAR venue name, profile) the review gate should score against.

    The manuscript's venue wins, because the profile already carries the
    matching `lsar_venue` -- "the style and the gate cannot drift apart" was
    the claim; this is the code that makes it true. `review_gate.venue` is
    the answer only when no manuscript venue is configured.
    """
    profile = resolve_venue(config, venues_dir=venues_dir)
    gate_cfg = (config or {}).get("review_gate") or {}
    configured = gate_cfg.get("venue")
    if profile is not None and profile.lsar_venue:
        return profile.lsar_venue, profile
    return (str(configured) if configured else None), None


def structure_block(profile: Optional[VenueProfile]) -> str:
    """Prompt-ready section plan, or an empty string when there is no profile."""
    if profile is None or not profile.structure:
        return ""
    lines = [
        f"## Venue structure ({profile.full_name}, {profile.style})",
        "Write to this section plan. The word counts are targets, not caps.",
        "",
    ]
    for section in profile.structure:
        lines.append(f"- {section.section}: ~{section.words} words")
    if profile.body_words_target:
        lines.append(f"- Whole body target: ~{profile.body_words_target} words")
    standard = profile.reporting_standard or {}
    if standard.get("name") and standard["name"] != "none":
        lines.append(
            f"- Reporting standard: {standard['name']} ({standard.get('version', '')}). "
            "Every element it requires must appear."
        )
    return "\n".join(lines)
