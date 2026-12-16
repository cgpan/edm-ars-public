"""Rewrite pipeline machinery out of the prose (Phase 1b §6).

The owner's review found manuscripts containing "IDF-02", "ESC-07", "the
protocol's tier-3 exclusion rules", "certified psychometrics wrappers",
"sentinel", and file names like results.json. INV_SCAFFOLDING_LEAKED already
detects some of this; nothing rewrote it, so the finding was recorded and the
paper shipped with the jargon.

This module is the repair. It is deliberately conservative: each pattern has a
written replacement, and a substitution is only made when the replacement is
true regardless of the numbers (a spec code becomes "the analysis plan", a file
name becomes "the analysis output"). Nothing here paraphrases a result.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Iterator, Optional


def _split_protected(tex: str) -> Iterator[tuple[str, bool]]:
    """Yield (chunk, is_protected): math, verbatim, comments and command
    arguments are protected so a rewrite cannot touch code or a literal."""
    from src.latex_repair import _TABULAR_ENVS, _VERBATIM_ARG_COMMANDS, _VERBATIM_ENVS

    i = 0
    n = len(tex)
    buffer: list[str] = []
    math = False
    env_stack: list[str] = []

    def flush() -> Iterator[tuple[str, bool]]:
        if buffer:
            yield "".join(buffer), False
            buffer.clear()

    while i < n:
        ch = tex[i]
        if ch == "%" and (i == 0 or tex[i - 1] != "\\"):
            yield from flush()
            end = tex.find("\n", i)
            end = n if end == -1 else end
            yield tex[i:end], True
            i = end
            continue
        if ch == "$" and (i == 0 or tex[i - 1] != "\\"):
            yield from flush()
            math = not math
            yield ch, True
            i += 1
            continue
        if math:
            yield ch, True
            i += 1
            continue
        if ch == "\\":
            match = re.match(r"\\([A-Za-z@]+)", tex[i:])
            if not match:
                buffer.append(tex[i:i + 2])
                i += 2
                continue
            name = match.group(1)
            if name in ("begin", "end"):
                arg = re.match(r"\s*\{([^{}]*)\}", tex[i + 1 + len(name):])
                if arg:
                    env = arg.group(1)
                    if name == "begin":
                        env_stack.append(env)
                    elif env in env_stack:
                        env_stack.remove(env)
            if name in _VERBATIM_ARG_COMMANDS or name in (
                "texttt",
                "textbf",
                "textit",
                "emph",
                "code",
                "varname",
                # The Author Note is a disclosure about the run, not the
                # paper's argument: the owner's rule is that pipeline
                # vocabulary is allowed there and nowhere else (§2.5), so
                # both the rewrite and the finding pass must see it as
                # protected rather than silently editing the disclosure.
                "authornote",
                # \IfFileExists{numbers.tex}{...}: its argument is a FILE, and
                # rewriting it silently disables the numbers include -- every
                # \val in the document became an undefined control sequence.
                "IfFileExists",
                "InputIfFileExists",
                "usepackage",
                "documentclass",
            ):
                yield from flush()
                j = i + 1 + len(name)
                yield tex[i:j], True
                while j < n and tex[j] in " \t":
                    yield tex[j], True
                    j += 1
                while j < n and tex[j] in "[{":
                    open_ch, close_ch = tex[j], "]" if tex[j] == "[" else "}"
                    depth, start = 0, j
                    while j < n:
                        if tex[j] == open_ch and (j == 0 or tex[j - 1] != "\\"):
                            depth += 1
                        elif tex[j] == close_ch and (j == 0 or tex[j - 1] != "\\"):
                            depth -= 1
                            if depth == 0:
                                j += 1
                                break
                        j += 1
                    yield tex[start:j], True
                i = j
                continue
            buffer.append(tex[i:i + 1 + len(name)])
            i += 1 + len(name)
            continue
        if any(env in _VERBATIM_ENVS for env in env_stack):
            yield from flush()
            yield ch, True
            i += 1
            continue
        buffer.append(ch)
        i += 1
    yield from flush()

#: (pattern, replacement, why). Order matters: longer forms first.
REWRITES: tuple[tuple[str, str, str], ...] = (
    (
        r"\b(?:spec|issue|task|prompt|rule)[- ]?(?:code\s+)?([A-Z]{2,4})-(\d{2})\b",
        "the pre-specified analysis step",
        "spec and issue codes are internal identifiers",
    ),
    (
        r"\b[A-Z]{2,4}-\d{2}\b",
        "the pre-specified analysis step",
        "a bare spec code",
    ),
    (
        r"\b(?:the\s+)?protocol'?s?\s+tier[- ]?\d+\s+(?:exclusion\s+)?rules?\b",
        "the pre-specified exclusion criteria",
        "protocol tiers are internal",
    ),
    (
        r"\btier[- ]?\d+\s+(?:exclusion\s+)?rules?\b",
        "pre-specified exclusion criteria",
        "protocol tiers are internal",
    ),
    (
        r"\bcertified\s+(?:psychometrics?|estimation|causal)\s+wrappers?\b",
        "analysis functions",
        "the certification is internal to the pipeline",
    ),
    (
        r"\bcertified\s+wrappers?\b",
        "analysis functions",
        "the certification is internal to the pipeline",
    ),
    (
        r"\bcertified\s+estimators?\b",
        "estimator",
        "the certification is internal to the pipeline",
    ),
    (
        r"\b(?:the\s+)?deterministic\s+design\s+reports?\b",
        "the design evaluation",
        "design_selector report header is internal scaffolding",
    ),
    (
        r"\b(?:the\s+)?design\s+feasibility\s+reports?\b",
        "the design evaluation",
        "design_selector report header is internal scaffolding",
    ),
    (
        r"\bsentinels?\b",
        "the check",
        "sentinel is pipeline vocabulary",
    ),
    (
        r"\bresults\.json\b",
        "the analysis output",
        "a file name",
    ),
    (
        r"\bdata_report\.json\b",
        "the data summary",
        "a file name",
    ),
    (
        r"\bnumbers\.tex\b",
        "the reported statistics",
        "a file name",
    ),
    (
        r"\b(?:the\s+)?research specification\b",
        "the analysis plan",
        "pipeline vocabulary",
    ),
    (
        r"\b(?:the\s+)?research spec\b",
        "the analysis plan",
        "pipeline vocabulary",
    ),
    # The fix trial (2026-11-13, after run 10): one word that stands where the
    # matched word stood, before a noun as well as after a verb. The phrase
    # this rule wrote until then ("based on an analysis plan fixed before the
    # analysis") fits only after a verb: eight recorded 1j papers hold it, and
    # in seven of them it stands before a noun, 26 times ("a based on an
    # analysis plan fixed before the analysis value-gain threshold", "The
    # based on an analysis plan fixed before the analysis rule"). The claim is
    # the same: fixed in advance, with no public registration said.
    # After a negation the word is kept as what it denies: "not preregistered"
    # says there was no public registration, which is true, and "not
    # pre-specified" would deny that anything was fixed in advance ("the
    # thresholds were pre-specified but not preregistered"). These three come
    # before the rule below, which would otherwise take the word first. The
    # two prefixed forms keep their first sound, so the article before them
    # still fits.
    # A denial is "not", "never", "nor", "neither" or a form of "be" or "have"
    # ending in "n't", then at most two of four words that leave it a denial
    # ("not been", "not yet been"). "Not only preregistered" is no denial and
    # is left to the rule below, and so are a denial with any other word in
    # between and "didn't preregistered ..." (there the word is no predicate).
    (
        r"(\bnot|\bnever|\bnor|\bneither|\b(?:is|was|are|were|has|have|had)n['\u2019]t)((?:\s+(?:been|being|yet|ever)){0,2})\s+pre-?registered\b",
        r"\1\2 publicly registered",
        "a public registration is denied, not claimed",
    ),
    (
        r"\bnon-?pre-?registered\b",
        "non-registered",
        "a public registration is denied, not claimed",
    ),
    (
        r"\bun-?pre-?registered\b",
        "unregistered",
        "a public registration is denied, not claimed",
    ),
    (
        r"\bpre-?registered\b",
        "pre-specified",
        "a public registration is claimed without one",
    ),
    (
        r"\bpre-?registration\b",
        "a pre-specified internal analysis plan",
        "a public registration is claimed without one",
    ),
    (
        r"\bthe pipeline\b",
        "the study workflow",
        "pipeline vocabulary",
    ),
    (
        r"\bthe (?:Writer|Analyst) agent\b",
        "the analysis",
        "agent names are internal",
    ),
    (
        r"\bthe Critic\b",
        "the reviewer",
        "agent names are internal",
    ),
)

#: Phase 1d §2.5: internal vocabulary the legacy REWRITES did not cover.
#:
#: The owner's list is "agent names, states, config keys and file names
#: (registry, gate, audit, run, artifact, stored, spec, Critic, obligation...)"
#: plus the five phrases the p1j paper printed (F7).  Six of those words --
#: registry, gate, audit, run, artifact, stored -- are also ordinary English,
#: and p1j uses "artifacts" and "audit" legitimately ("artifacts of temporal
#: representation", "subgroup-performance audit").  A bare-word pattern would
#: fire on every clean paper, so each is matched only in its pipeline
#: collocation, which is the form the leak actually takes; the category names
#: the internal object a hit belongs to.  Every entry has a replacement that is
#: true regardless of the numbers, so rewrite_jargon stays a repair.
_SCAFFOLD_TERMS: tuple[tuple[str, str, str, str], ...] = (
    # -- the five phrases the p1j manuscript printed (F7) ---------------
    (
        r"\b(?:the\s+)?(?:pre-?specified|automated|automatic)\s+quality\s+gate\b",
        "the pre-specified performance floor",
        "a quality gate is internal selection machinery (§2.5 F7)",
        "gate",
    ),
    (
        r"\b(?:the\s+)?quality\s+gate\b",
        "the pre-specified performance floor",
        "a quality gate is internal selection machinery (§2.5 F7)",
        "gate",
    ),
    (
        r"\b(?:the\s+)?automated\s+audit\s+flags?\b",
        "the subgroup review identifies",
        "the automated audit is pipeline machinery (§2.5 F7)",
        "audit",
    ),
    (
        r"\b(?:the\s+)?registry(?:'s|’s)\s+(?:pre-specified\s+)?(?:exclusion|inclusion)\s+criteria\b",
        "the pre-specified exclusion criteria",
        "the variable registry is pipeline machinery (§2.5 F7)",
        "registry",
    ),
    (
        r"\bexcluded\s+by\s+the\s+registry(?:'s|’s)?\b",
        "excluded by the analysis plan",
        "the variable registry is pipeline machinery (§2.5 F7)",
        "registry",
    ),
    (
        r"\b(?:the\s+)?stored\s+(contrast|value|estimate|result|coefficient|difference)\b",
        r"the \1",
        "'stored' is pipeline vocabulary for a saved key (§2.5 F7)",
        "stored",
    ),
    (
        r"\bthe run recorded a failure\b",
        "an error occurred",
        "a run is pipeline machinery, not a study subject (§2.5 F7)",
        "run",
    ),
    (
        r"\bthe run\s+(recorded|logged|reported|failed|succeeded|produced|wrote)\b",
        r"the analysis \1",
        "a run is pipeline machinery, not a study subject (§2.5)",
        "run",
    ),
    # -- file names and artifact vocabulary ------------------------------
    (
        r"\b(?:the\s+)?run'?s?\s+own\s+artifacts?\b",
        "the study's own outputs",
        "the run's artifacts are internal (§2.5)",
        "artifact",
    ),
    (
        r"\b(?:[A-Za-z0-9_][A-Za-z0-9_.-]*?)\.(?:json|yaml|yml)\b",
        "the analysis output",
        "a run artifact file name (§2.5)",
        "file name",
    ),
    (
        r"\b(?:run_status|invariants|obligations)\b",
        "the run record",
        "a run artifact name (§2.5)",
        "file name",
    ),
    (
        r"\b(?:the\s+)?(?:writer\s+)?obligations?\s+(?:list|ids?|json)\b",
        "the writing conditions",
        "obligations are internal Writer conditions (§2.5)",
        "obligation",
    ),
    (
        r"\bwriter\s+obligations?\b",
        "writing condition",
        "obligations are internal Writer conditions (§2.5)",
        "obligation",
    ),
    (
        r"\bWO\d{2}\b",
        "the writing condition",
        "obligation IDs are internal identifiers (§2.5)",
        "obligation",
    ),
    # -- gates, specs, states -------------------------------------------
    (
        r"\b(?:the\s+)?(?:release|review|acceptance|pre-critic)\s+gate\b",
        "the release threshold",
        "gates are internal decision machinery (§2.5)",
        "gate",
    ),
    (
        r"\bthe\s+(?:research\s+)?spec(?:ification)?\s+codes?\b",
        "the pre-specified analysis step",
        "spec codes are internal identifiers (§2.5)",
        "spec",
    ),
    (
        r"\b(?:(?:the|The)\s+)?(?-i:INITIALIZING|PROBLEM_FORMULATION|DATA_ENGINEERING|"
        r"ANALYZING|WRITING|VERIFYING|REVISING|REFINING|COMPLETED|INCOMPLETE|"
        r"ABORTED)(?:\s+(?:stage|state|phase))?\b",
        "the study stage",
        "pipeline state names are internal (§2.5)",
        "state",
    ),
    (
        r"\b(?:the\s+)?(?-i:ProblemFormulator|DataEngineer|OutlineAgent|BaseAgent|SkillRegistry)\b",
        "the analysis workflow",
        "agent and infrastructure class names are internal (§2.5)",
        "agent",
    ),
    (
        r"\b(?:the\s+)?(?-i:Critic)\b",
        "the reviewer",
        "the Critic agent is internal (§2.5)",
        "agent",
    ),
    (
        r"\b(?:the\s+)?(?-i:Writer|Analyst|Verifier)\b",
        "the analysis",
        "agent names are internal (§2.5)",
        "agent",
    ),
    (
        r"\b(?:the|our)\s+(?:variable\s+|data\s+)?registry\b",
        "the data documentation",
        "the variable registry is internal (§2.5)",
        "registry",
    ),
    (
        r"\b(?:the\s+)?(?:run'?s?\s+|pipeline\s+)artifacts?\b",
        "the study's outputs",
        "run artifacts are internal outputs (§2.5)",
        "artifact",
    ),
    (
        r"\b(?:the\s+)?(?:pre-?critic|post-?critic|critic)\s+(?:pass|stage|report|verdict|checklist)\b",
        "the internal review",
        "the Critic pass is internal machinery (§2.5)",
        "agent",
    ),
)

_CACHED_DISCOVERED: tuple[tuple[str, str, str, str], ...] | None = None


def _repo_root() -> Any:
    """The checkout root, when jargon.py is imported from one."""
    from pathlib import Path

    here = Path(__file__).resolve()
    root = here.parent.parent
    return root if (root / "config.yaml").exists() else None


def discover_jargon_terms() -> tuple[tuple[str, str, str, str], ...]:
    """Terms read from the codebase itself: config keys, agent names, files.

    §2.5 says the list of internal terms is built from the codebase, not
    hand-copied.  This walks the checkout once and harvests:

    * agent class names from src/agents/*.py (class X(BaseAgent));
    * snake_case / dotted config keys from config.yaml (a raw key in prose
      is a leak whether or not this module has a curated pattern for it);
    * quoted artifact file names (*.json, *.yaml, *.tex, *.log, *.md) in
      src/*.py and src/agents/*.py.

    Returns (pattern, replacement, why, category) rows.  Never raises: on a
    checkout without config.yaml it returns the curated set only, so the
    module behaves the same way when installed elsewhere.
    """
    global _CACHED_DISCOVERED
    if _CACHED_DISCOVERED is not None:
        return _CACHED_DISCOVERED
    rows: list[tuple[str, str, str, str]] = []
    root = _repo_root()
    if root is not None:
        agents: set[str] = set()
        files: set[str] = set()
        for path in (root / "src" / "agents").glob("*.py"):
            text = path.read_text(encoding="utf-8", errors="replace")
            agents.update(re.findall(r"class\s+([A-Z][A-Za-z0-9_]*)\(BaseAgent\)", text))
        for path in list(root.glob("src/*.py")) + list((root / "src" / "agents").glob("*.py")):
            text = path.read_text(encoding="utf-8", errors="replace")
            files.update(
                re.findall(
                    r"[\"']([a-z][a-z0-9_]*(?:\.[a-z0-9_]+){0,2}\.(?:json|yaml|yml|tex|log|md))[\"']",
                    text,
                )
            )
        if agents:
            names = "|".join(sorted(agents, key=len, reverse=True))
            rows.append(
                (
                    r"\b(?:the\s+)?(?-i:" + names + r")\b",
                    "the analysis workflow",
                    "agent class names come from src/agents (§2.5)",
                    "agent",
                )
            )
        keys: set[str] = set()
        try:
            import yaml

            loaded = yaml.safe_load((root / "config.yaml").read_text(encoding="utf-8")) or {}

            def _walk(node: object, prefix: str) -> None:
                if isinstance(node, dict):
                    for k, v in node.items():
                        name = str(k)
                        dotted = f"{prefix}.{name}" if prefix else name
                        if re.fullmatch(r"[a-z][a-z0-9_]*", name) and ("_" in name or prefix):
                            keys.add(dotted)
                        _walk(v, dotted)

            _walk(loaded, "")
        except Exception:  # noqa: BLE001 - a missing/broken config adds nothing
            pass
        # Only keys that cannot be ordinary prose: snake_case or dotted names.
        concrete = sorted(
            (k for k in keys if ("_" in k or "." in k) and len(k) > 5),
            key=len,
            reverse=True,
        )
        if concrete:
            rows.append(
                (
                    r"\b(?:" + "|".join(re.escape(k) for k in concrete[:80]) + r")\b",
                    "the analysis setting",
                    "config keys come from config.yaml (§2.5)",
                    "config key",
                )
            )
        artifact_names = sorted(files - {"paper.tex", "template.tex"}, key=len, reverse=True)
        if artifact_names:
            rows.append(
                (
                    r"\b(?:" + "|".join(re.escape(f) for f in artifact_names[:80]) + r")\b",
                    "the analysis output",
                    "artifact file names appear in src/ and run output dirs (§2.5)",
                    "file name",
                )
            )
    _CACHED_DISCOVERED = tuple(rows)
    return _CACHED_DISCOVERED


@dataclass(frozen=True)
class JargonTerm:
    """One internal-vocabulary pattern: what to rewrite and how to classify it."""

    pattern: str
    replacement: str
    why: str
    category: str = "pipeline"
    flags: int = re.IGNORECASE

    @property
    def regex(self) -> re.Pattern[str]:
        return re.compile(self.pattern, self.flags)


@dataclass(frozen=True)
class JargonHit:
    """One reader-visible internal term."""

    term: str
    replacement: str
    why: str
    category: str
    line: int
    context: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "term": self.term,
            "replacement": self.replacement,
            "why": self.why,
            "category": self.category,
            "line": self.line,
            "context": self.context,
        }


def _term_table() -> tuple[JargonTerm, ...]:
    """Curated rewrites + the §2.5 scaffold list + codebase-derived terms.

    Order matters: rewrite_jargon applies patterns in order, and the specific
    legacy REWRITES keep their precedence over the generic additions.
    """
    seen: set[str] = set()
    terms: list[JargonTerm] = []

    def _add(pattern: str, replacement: str, why: str, category: str) -> None:
        if pattern in seen:
            return
        seen.add(pattern)
        terms.append(
            JargonTerm(pattern=pattern, replacement=replacement, why=why, category=category)
        )

    for pattern, replacement, why in REWRITES:
        _add(pattern, replacement, why, "pipeline")
    for pattern, replacement, why, category in _SCAFFOLD_TERMS:
        _add(pattern, replacement, why, category)
    for pattern, replacement, why, category in discover_jargon_terms():
        _add(pattern, replacement, why, category)
    return tuple(terms)


_TERMS: tuple[JargonTerm, ...] = _term_table()
_COMPILED = tuple((term.regex, term.replacement, term.why) for term in _TERMS)

_GENERATED_WRAPPER_MOD = (
    r"(?:(?:psychometrics?|estimation|causal|statistical|ordinal|invariance|R)\s+)?"
)
#: Batch 67 (B67-2 / S2): singular/article-preserving rewrites for generated
#: runs only, keeping the 284 hand-written folder hashes byte-identical.
_GENERATED_TERMS: tuple[JargonTerm, ...] = (
    JargonTerm(
        pattern=r"\ba\s+certified\s+" + _GENERATED_WRAPPER_MOD + r"wrapper\b",
        replacement="an analysis function",
        why="the certification is internal to the pipeline",
        category="pipeline",
    ),
    JargonTerm(
        pattern=r"\bcertified\s+" + _GENERATED_WRAPPER_MOD + r"wrappers\b",
        replacement="analysis functions",
        why="the certification is internal to the pipeline",
        category="pipeline",
    ),
    JargonTerm(
        pattern=r"\bcertified\s+" + _GENERATED_WRAPPER_MOD + r"wrapper\b",
        replacement="analysis function",
        why="the certification is internal to the pipeline",
        category="pipeline",
    ),
    JargonTerm(
        pattern=r"\ba\s+certified\s+" + _GENERATED_WRAPPER_MOD + r"estimator\b",
        replacement="an estimator",
        why="the certification is internal to the pipeline",
        category="pipeline",
    ),
    JargonTerm(
        pattern=r"\bcertified\s+" + _GENERATED_WRAPPER_MOD + r"estimators\b",
        replacement="estimators",
        why="the certification is internal to the pipeline",
        category="pipeline",
    ),
    JargonTerm(
        pattern=r"\bcertified\s+" + _GENERATED_WRAPPER_MOD + r"estimator\b",
        replacement="estimator",
        why="the certification is internal to the pipeline",
        category="pipeline",
    ),
)

#: Internal terms grouped by the internal object each one names; the finding
#: pass reports the category so a rewrite can be routed to a skill.
JARGON_CATEGORIES: dict[str, tuple[str, ...]] = {}
for _term in _TERMS:
    JARGON_CATEGORIES[_term.category] = JARGON_CATEGORIES.get(_term.category, ()) + (
        _term.pattern,
    )


def _context(tex: str, start: int, end: int, width: int = 48) -> str:
    left = tex[max(0, start - width):start].replace("\n", " ")
    right = tex[end:end + width].replace("\n", " ")
    return "…" + left + "[[" + tex[start:end] + "]]" + right + "…"


def detect_jargon(tex: str) -> list[JargonHit]:
    """Every internal term a reader would see, with its source line.

    Protected chunks (math, verbatim, comments, command arguments and the
    Author Note) are skipped: the Author Note is allowed to name the run.
    Overlapping matches keep the longest span, so "the pre-specified quality
    gate" is one finding, not three.
    """
    if not tex:
        return []
    from src import registry_resolver

    gen_active = registry_resolver.active() is not None
    active_terms = (_GENERATED_TERMS + _TERMS) if gen_active else _TERMS
    spans: list[tuple[int, int, JargonTerm]] = []
    offset = 0
    for chunk, protected in _split_protected(tex):
        if not protected:
            for term in active_terms:
                for match in term.regex.finditer(chunk):
                    if match.group(0):
                        spans.append((offset + match.start(), offset + match.end(), term))
        offset += len(chunk)
    spans.sort(key=lambda s: (s[0], -(s[1] - s[0])))
    hits: list[JargonHit] = []
    last_end = -1
    for start, end, term in spans:
        if start < last_end:
            continue
        line = tex.count("\n", 0, start) + 1
        hit = tex[start:end]
        rep = term.regex.sub(term.replacement, hit, count=1)
        if gen_active and (term in _GENERATED_TERMS) and hit[:1].isupper() and rep[:1].islower():
            rep = rep[:1].upper() + rep[1:]
        hits.append(
            JargonHit(
                term=hit,
                replacement=rep,
                why=term.why,
                category=term.category,
                line=line,
                context=_context(tex, start, end),
            )
        )
        last_end = end
    return hits


def _at_sentence_start(text: str, index: int) -> bool:
    """True when a match begins a sentence or a paragraph in this chunk."""
    j = index - 1
    while j >= 0 and text[j] in " \t":
        j -= 1
    if j < 0:
        return True
    if text[j] in ".!?":
        return True
    if text[j] == "\n":
        k = j
        while k >= 0 and text[k] in " \t\r\n":
            k -= 1
        # A blank line (\n\n) always starts a new paragraph/sentence, even when
        # preceded by a heading command such as \subsubsection{Missing data}.
        if "\n" in text[k + 1 : j]:
            return True
        if k < 0 or text[k] in ".!?:":
            return True
        line_before = text[text.rfind("\n", 0, k + 1) + 1 : k + 1].strip()
        if _ECHO_HEADING_LINE.fullmatch(line_before):
            return True
        return False
    return False


def _apply_term(
    text: str,
    term: "JargonTerm",
    *,
    preserve_match_case: bool = False,
) -> tuple[str, int]:
    """Apply one term to one unprotected chunk, keeping sentence capitals.

    A replacement written in lower case ("the analysis") must not turn
    "The Critic flagged it." into "the analysis flagged it." -- that would make
    the rewrite itself create the lower-case-sentence-start defect this phase
    checks for. Matching per occurrence lets the first letter be raised when
    the span begins a sentence.
    """
    pieces: list[str] = []
    last = 0
    count = 0
    for match in term.regex.finditer(text):
        replacement = match.expand(term.replacement)
        if replacement[:1].islower() and (
            _at_sentence_start(text, match.start())
            or (preserve_match_case and match.group(0)[:1].isupper())
        ):
            replacement = replacement[:1].upper() + replacement[1:]
        pieces.append(text[last:match.start()])
        pieces.append(replacement)
        last = match.end()
        count += 1
    if not count:
        return text, 0
    pieces.append(text[last:])
    return "".join(pieces), count


#: Batch 35: the Writer's echo of its own section instruction. Two recorded
#: papers open their Limitations with one ("The limitations and future-work
#: section is written below as LaTeX body text under its single heading, with
#: every number bound to a verified key."; p1j_r1 and p1j_r107, both
#: ho_pred_college_application), and no other recorded paper has a sentence
#: that names LaTeX. The instruction says "as LaTeX body text" and "a key
#: from this section's Verified-numbers block"; a sentence that names LaTeX
#: together with those words describes how the manuscript was produced and
#: says nothing about the study, so it is removed whole and recorded. Nothing
#: else in a sentence is rewritten.
_ECHO_NAME = re.compile(r"\bLaTeX\b")
#: Both recorded echoes hold "written below" and "body text"; one of those two
#: is required, so a study sentence that names LaTeX beside an "assembler" or
#: a "verified key" stays (the batch's review, note 10).
_ECHO_WORDS = re.compile(r"\b(?:body\s+text|written\s+below)\b", re.IGNORECASE)
#: A whole plain sentence: a capital letter, then text with no backslash,
#: brace, dollar or percent sign and no other sentence end, then ".", "!" or
#: "?" followed by a space, a line end or the end of the text. It may run
#: over a line break (hard-wrapped prose) but never over a blank line.
_ECHO_CANDIDATE = re.compile(r"[A-Z][^.!?\\{}$%]*[.!?](?=\s|$)")
_ECHO_HEADING_LINE = re.compile(
    r"\\(?:section|subsection|subsubsection|paragraph|subparagraph)\*?\{[^{}\n]*\}"
)
_ECHO_WHY = (
    "the Writer's echo of its own instruction (how the manuscript was "
    "produced, not the study): removed whole"
)


def _starts_a_sentence(tex: str, start: int) -> bool:
    """Does the whole text before ``start`` end a sentence or a paragraph?

    True at the start of the text, after a blank line, after a line that is
    only a heading command, and after ".", "!" or "?" (with any closing
    quote or bracket). False after anything else, a closing brace of a
    command, a math span, a citation or a comment sign among them: the batch's
    review showed a chunk-wise reading cutting the tail off such a sentence.
    """
    before = tex[:start]
    stripped = before.rstrip()
    if not stripped:
        return True
    gap = before[len(stripped):]
    if re.search(r"\n[ \t\r]*\n", gap):
        return True
    probe = stripped
    while probe and probe[-1] in "'\"\u2019\u201d)]":
        probe = probe[:-1]
    if probe and probe[-1] in ".!?":
        return True
    if "\n" in gap:
        line = stripped[stripped.rfind("\n") + 1:].strip()
        if _ECHO_HEADING_LINE.fullmatch(line):
            return True
    return False


def _protected_intervals(tex: str) -> list[tuple[int, int]]:
    """The (start, end) offsets of every span _split_protected protects."""
    spans: list[tuple[int, int]] = []
    position = 0
    for chunk, is_protected in _split_protected(tex):
        if is_protected:
            spans.append((position, position + len(chunk)))
        position += len(chunk)
    return spans


def _remove_instruction_echoes(tex: str) -> tuple[str, list[str]]:
    """Remove each whole sentence of the text that echoes the Writer's instruction.

    Read on the whole text, never chunk by chunk: a candidate is removed only
    when it is a whole plain sentence (``_ECHO_CANDIDATE``) that starts a
    sentence or a paragraph in the whole text (``_starts_a_sentence``) and
    names LaTeX with one of the instruction's own phrases. The whitespace
    before it stays; the spaces after it on the same line go with it.
    """
    text = tex or ""
    removed: list[str] = []
    out: list[str] = []
    position = 0
    search_from = 0
    protected: Optional[list[tuple[int, int]]] = None
    while True:
        match = _ECHO_CANDIDATE.search(text, search_from)
        if match is None:
            break
        sentence = match.group(0)
        # A line break inside a candidate is a hard-wrapped sentence going on
        # only when a lower-case word (or "LaTeX") follows it. A blank line, or
        # a line that starts with anything else, ends the unit: the line
        # before it (with no end mark of its own) must not go with an echo,
        # and the search starts again after the break, so an echo that follows
        # such a line is still seen (second look, finding 2).
        broken = re.search(r"\n[ \t\r]*(?![a-z]|LaTeX)", sentence)
        if broken is not None:
            search_from = match.start() + broken.start() + 1
            continue
        search_from = match.end()
        if not (_ECHO_NAME.search(sentence) and _ECHO_WORDS.search(sentence)):
            continue
        if not _starts_a_sentence(text, match.start()):
            continue
        # Never inside a span the jargon pass protects (a comment, a
        # verbatim-type environment, a table, math, a protected argument such
        # as an author note): second look, finding 1.
        if protected is None:
            protected = _protected_intervals(text)
        if any(low < match.end() and match.start() < high for low, high in protected):
            continue
        end = match.end()
        while end < len(text) and text[end] in " \t":
            end += 1
        out.append(text[position: match.start()])
        removed.append(" ".join(sentence.split()))
        position = end
        search_from = end
    if not removed:
        return tex, []
    out.append(text[position:])
    return "".join(out), removed


def rewrite_jargon(tex: str) -> tuple[str, list[dict[str, Any]]]:
    """Replace pipeline vocabulary in prose; leave code, math and commands.

    Returns the rewritten text and what changed, so the run log and the
    review packet can show it rather than silently editing a manuscript.
    """
    changed: list[dict[str, Any]] = []
    out: list[str] = []
    from src import registry_resolver

    gen_active = registry_resolver.active() is not None
    active_terms = (_GENERATED_TERMS + _TERMS) if gen_active else _TERMS
    tex, echoes = _remove_instruction_echoes(tex)
    for chunk, protected in _split_protected(tex):
        if protected:
            out.append(chunk)
            continue
        text = chunk
        for term in active_terms:
            text, count = _apply_term(
                text,
                term,
                preserve_match_case=(gen_active and (term in _GENERATED_TERMS)),
            )
            if count:
                changed.append(
                    {
                        "pattern": term.pattern,
                        "replacement": term.replacement,
                        "count": count,
                        "why": term.why,
                        "category": term.category,
                    }
                )
        out.append(text)
    if echoes:
        changed.append(
            {
                "pattern": "instruction echo (LaTeX with the instruction's own words)",
                "replacement": "(sentence removed)",
                "count": len(echoes),
                "why": _ECHO_WHY,
                "category": "instruction_echo",
                "sentences": echoes,
            }
        )
    return "".join(out), changed


def allowed_registration_sentence(has_registry_id: bool) -> str:
    """The only two sentences a manuscript may use about prior specification."""
    if has_registry_id:
        return "The analysis was preregistered; the registration is cited in the text."
    return (
        "The analysis plan was specified before the analysis; it was not "
        "publicly registered."
    )
