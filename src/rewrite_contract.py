r"""The single rewrite contract for every LLM rewriter (PHASE1E_INSTRUCTIONS section 2.4).

Four rewriters touch the manuscript: the sentence rewriter, the consistency
rewriter, the citation rewriter and the style pass (section 4).  Before this
module each had its own accept rule, so a rewrite the sentence pass would
reject could land through another path.  The owner's contract is one set of
rules for all of them:

1. Lock the tokens that must not change before the model sees the text:
   \val{}, citation commands, \ref/\label, inline and display math, every
   number, URLs, figure and table mentions, and variable codes.  Each becomes
   an opaque placeholder such as ⟦7⟧.
2. Accept a rewrite only if
   * the multiset of placeholders is unchanged;
   * no digit appears outside a placeholder;
   * no proper noun, citation or causal verb appears that the input did not
     have;
   * there is no assistant text;
   * the output is one paragraph (or one sentence, in sentence mode);
   * the length is 50-120% of the input;
   * for the style pass's rewrites only (Phase 1j batch 51.3), none of four
     damages these rules and the judge let through: two the lock forces (a
     stranded number word, a lock-forced agreement slip) and two the judge
     misses (a dropped enumeration word, a dropped "than").
3. Run an equivalence judge (DeepSeek, temperature 0) on the original and the
   rewrite.  It returns JSON listing the claims added, dropped or changed in
   strength; accept only if all three lists are empty.  (Until Phase 1j
   batch 28 there was one exception, a duplicate sentence the global edit of
   section 4.4 dropped; that edit no longer drops anything.)
4. If anything fails, keep the ORIGINAL text, never splice partial output,
   and log every attempt to rewrites.json.

The module is pure except for the injected callables and the optional log
file; tests exercise it with a fake model and a fake judge.
"""
from __future__ import annotations

import json
import os
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

from src import raw_codes

PLACEHOLDER_OPEN = "\u27e6"
PLACEHOLDER_CLOSE = "\u27e7"
PLACEHOLDER_RE = re.compile(r"\u27e6(\d+)\u27e7")

#: A rewrite that is shorter than this share of the input has dropped content;
#: longer than the ceiling has added it.
MIN_LENGTH_RATIO = 0.50
MAX_LENGTH_RATIO = 1.20

#: Causal verbs the contract forbids introducing (section 2.4).  A rewrite may
#: keep the input's causal language but may not create a new causal claim.
CAUSAL_VERBS: tuple[str, ...] = (
    "causes",
    "cause",
    "caused",
    "causing",
    "leads to",
    "lead to",
    "led to",
    "drives",
    "drive",
    "drove",
    "improves",
    "improve",
    "improved",
    "effect of",
    "effects of",
)

#: The judge's instructions.  Temperature 0 is the caller's job (an injected
#: judge_call); the prompt is fixed here so the judgement is auditable.
JUDGE_PROMPT = """You compare two versions of one academic sentence or paragraph.

ORIGINAL:
<<<ORIGINAL>>>

REWRITTEN:
<<<REWRITTEN>>>

The rewrite must not change meaning. Return ONLY valid JSON with exactly
these three keys, each a list of short strings:

{"claims_added": [], "claims_dropped": [], "claims_strengthened": []}

- claims_added: a claim, number, comparison, citation or causal statement in
  the rewrite that the original does not make.
- claims_dropped: a claim in the original that the rewrite no longer makes.
- claims_strengthened: a hedge weakened or an association stated as causal
  (e.g. "is associated with" -> "causes"), or a quantity made more precise.

Do not explain. Return the JSON object only."""

#: Assistant-text forms the contract rejects in an output (owner section 1
#: list; the release fact itself is produced by
#: src.manuscript_checks.check_assistant_text).
# Phase 1e regression (prose track): SPAN/SENTENCE are the model-leak tokens
# only in CAPITALS.  A case-insensitive match rejected ordinary academic prose
# ("the next sentence", "the span of the interval") and blocked the style
# pass.  Chat phrases stay case-insensitive; the two leaked tokens do not.
_ASSISTANT_RE = re.compile(
    r"(?i:\b(?:I need to|you provided|please provide|here is the|"
    r"I(?:'ll|'ve|'m)|as an AI|let me know|hope this helps|rewritten)\b)"
    r"|\b(?:SPAN|SENTENCE)\b"
)

#: Proper nouns are capitalized tokens.  A rewrite may keep the input's proper
#: nouns; it may not introduce new ones (a fabricated model, place or author).
_PROPER_NOUN_RE = re.compile(r"\b[A-Z][A-Za-z'\u2019-]{1,}\b")

#: Sentence boundaries, for the one-sentence rule (abbreviations protected).
_ABBREVIATIONS: tuple[str, ...] = (
    "e.g.",
    "i.e.",
    "et al.",
    "vs.",
    "Fig.",
    "Figs.",
    "No.",
    "cf.",
    "ca.",
    "approx.",
    "Dr.",
    "Mr.",
    "Ms.",
    "Mrs.",
    "Prof.",
    "St.",
    "Jr.",
    "Sr.",
    "p.",
    "pp.",
)

#: Spelled-out numbers ("one in twenty", "one-third", "twenty-one", "twice")
#: are locked exactly like digits (PHASE1G_INSTRUCTIONS section 6.1). The style
#: pass used to replace them with a literal bracket token instead, which then
#: failed the compile (I10: "near one in twenty" -> "near \u27e6number\u27e7").
_NUMBER_WORD = (
    r"(?:one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|"
    r"thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|twenty|"
    r"thirty|forty|fifty|sixty|seventy|eighty|ninety|hundred|thousand|million)"
)
_FRACTION_WORD = r"(?:half|thirds?|quarters?|fifths?|sixths?|sevenths?|eighths?|tenths?)"
_SPELLED_NUMBER_RE = re.compile(
    r"(?<![\w-])(?:"
    + _NUMBER_WORD
    + r"(?:[-\s]" + _NUMBER_WORD + r")*"
    + r"(?:\s+(?:in|out\s+of)\s+" + _NUMBER_WORD + r"(?:[-\s]" + _NUMBER_WORD + r")*)?"
    + r"|" + _NUMBER_WORD + r"[-\s]" + _FRACTION_WORD
    + r"|twice|thrice"
    + r")(?![\w-])",
    re.IGNORECASE,
)

#: Tokens locked before the model sees the text, in matching order.  The
#: first alternative that matches at a position wins, so the multi-character
#: commands are before bare numbers.
_LOCK_PATTERNS: tuple[re.Pattern[str], ...] = (
    # Spelled-out numbers, before the bare-number pattern (section 6.1).
    _SPELLED_NUMBER_RE,
    # The Writer's float placeholders are locked whole.
    re.compile(r"\[\[(?:FIGURE|TABLE):[^\]]+\]\]"),
    # \val, \ref, \label, \cite and \textcite-style commands, with their
    # optional arguments (the key/label argument is the locked token).
    re.compile(
        r"\\(?:val|value|num|ref|eqref|autoref|pageref|cref|Cref|label|"
        r"cite[a-zA-Z]*|Citep?|Textcite|parencite|textcite|autocite|"
        r"footcite)\*?"
        r"(?:\[[^\]]*\]){0,2}\s*\{[^{}]*\}"
        r"(?:\s*\{[^{}]*\})?"
    ),
    # URLs: \url{}, \href{url}{text} and bare http(s) URLs.
    re.compile(r"\\url\s*\{[^{}]*\}|\\href\s*\{[^{}]*\}\s*\{[^{}]*\}"),
    re.compile(r"https?://[^\s{}]+"),
    # Variable codes (the Writer may name one at first mention).
    re.compile(r"(?<![A-Za-z0-9_])(?:X\d[A-Z][A-Z0-9_]{2,})(?![A-Za-z0-9_])"),
    # snake_case identifiers and dotted code paths.
    re.compile(
        r"(?<![A-Za-z0-9_])[a-z][a-z0-9]*(?:_[a-z0-9]+)+(?:\.[a-z0-9_]+)*"
        r"(?![A-Za-z0-9_])"
    ),
    # Figure/table mentions: the number is part of a cross-reference.
    re.compile(
        r"(?i)\b(?:Figure|Fig\.|Table|Appendix|Section|Eq\.|Equation)\s+"
        r"(?:[A-Z]?\d+[A-Za-z]?|[A-Z]\b)"
    ),
    # Display and inline math.
    re.compile(r"\$\$.*?\$\$", re.DOTALL),
    re.compile(r"\$[^$\n]*\$"),
    re.compile(r"\\\[.*?\\\]", re.DOTALL),
    re.compile(r"\\\(.*?\\\)"),
    # Alphanumeric codes: the code is locked whole, so "P6", "M1", "RQ3" and
    # "HSLS:09" do not leave an unlocked digit behind (style-pass dry run on
    # the real 1d papers: 6/88 and 20/86 eligible paragraphs carried such
    # labels and every rewrite was rejected as "digits outside a placeholder").
    re.compile(r"(?<![A-Za-z0-9_])(?:[A-Z]{1,5}\d{1,3}|[A-Z]{2,6}:\d{1,4})(?![A-Za-z0-9_])"),
    # Every number: integers with optional separators, decimals, signs,
    # percentages, intervals.  Locked last so "Figure 2" and "0.95" split
    # consistently.  Leading-dot bounded statistics (.95, .015) are digits the
    # contract must lock too: an unlocked ".95" could be retyped as ".96"
    # without adding a digit, and the rewrite would pass the new-digits rule.
    re.compile(
        r"(?<![A-Za-z0-9_.])"
        r"[-\u2212]?(?:"
        r"(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)*"
        r"|\.\d+"
        r")"
        r"(?:\s*[-\u2212\u2013]\s*[-\u2212]?(?:"
        r"(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)*"
        r"|\.\d+"
        r"))?"
        r"\s*%?"
        r"(?![A-Za-z0-9_])"
    ),
)


@dataclass
class RewriteAttempt:
    """One model attempt and the contract's verdict on it."""

    attempt: int
    accepted: bool
    reasons: list[str] = field(default_factory=list)
    output: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "attempt": self.attempt,
            "accepted": self.accepted,
            "reasons": list(self.reasons),
            "output": self.output,
        }


def protect(text: str) -> tuple[str, dict[str, str]]:
    """Lock every token section 2.4 names and return (masked, placeholder -> text).

    The placeholders are opaque to the model: ⟦0⟧, ⟦1⟧, ... in order of
    first appearance.  The mapping is the only way back to the original
    tokens; validate_rewrite never needs to unmask.
    """
    source = text or ""
    mapping: dict[str, str] = {}
    pieces: list[str] = []
    index_by_token: dict[str, int] = {}

    active = raw_codes.active_code_set()
    patterns: tuple[re.Pattern[str], ...] = (
        (*_LOCK_PATTERNS[:5], active.all_pattern, *_LOCK_PATTERNS[5:])
        if active is not None and active.all_pattern is not None
        else _LOCK_PATTERNS
    )

    position = 0
    length = len(source)
    while position < length:
        chosen: Optional[re.Match[str]] = None
        for pattern in patterns:
            match = pattern.match(source, position)
            if match and (chosen is None or match.end() > chosen.end()):
                chosen = match
        if chosen is None:
            pieces.append(source[position])
            position += 1
            continue
        token = chosen.group(0)
        placeholder_index = index_by_token.get(token)
        if placeholder_index is None:
            placeholder_index = len(index_by_token)
            index_by_token[token] = placeholder_index
        placeholder = PLACEHOLDER_OPEN + str(placeholder_index) + PLACEHOLDER_CLOSE
        mapping[placeholder] = token
        pieces.append(placeholder)
        position = chosen.end()
    return "".join(pieces), mapping


def unmask(rewritten: str, mapping: dict[str, str]) -> str:
    """Replace placeholders with their original tokens (the inverse of protect).

    An accepted rewrite comes back in MASKED space; the caller writes
    unmask(result["text"], result["mapping"]) into the manuscript.  A
    placeholder that has no mapping is left verbatim so a contract violation
    is visible in the output rather than silently dropped.
    """

    def replace(match: re.Match[str]) -> str:
        return mapping.get(match.group(0), match.group(0))

    return PLACEHOLDER_RE.sub(replace, rewritten or "")


def _placeholders(text: str) -> list[str]:
    return [match.group(0) for match in PLACEHOLDER_RE.finditer(text or "")]


#: Any bracket token, valid or foreign (\u27e6number\u27e7, \u27e6citation\u27e7, ...).
_BRACKET_TOKEN_RE = re.compile(
    PLACEHOLDER_OPEN + r"[^" + PLACEHOLDER_CLOSE + r"\n]*" + PLACEHOLDER_CLOSE
)


def _placeholder_spacing(text: str) -> list[tuple[str, bool, bool]]:
    """(placeholder, unglued-before, unglued-after) for every locked-token occurrence.

    The multiset is compared before/after a rewrite; a placeholder keeps the
    boundary separation class it had, so unmask cannot join " .95" to "above.95"
    or "\\emph{above}.95" while allowing normal punctuation (",", ";", "\\%").
    """
    profile: list[tuple[str, bool, bool]] = []
    for match in PLACEHOLDER_RE.finditer(text or ""):
        start, end = match.start(), match.end()
        left_glued = start > 0 and bool(text) and (
            text[start - 1].isalnum() or text[start - 1] == "}"
        )
        right_glued = end < len(text) and bool(text) and (
            text[end].isalnum()
            or (text[end] == "\\" and end + 1 < len(text) and text[end + 1].isalpha())
        )
        profile.append((match.group(0), not left_glued, not right_glued))
    return sorted(profile)


def _strip_placeholders(text: str) -> str:
    return PLACEHOLDER_RE.sub(" ", text or "")


def _sentences(text: str) -> list[str]:
    protected = text
    for abbreviation in _ABBREVIATIONS:
        protected = protected.replace(abbreviation, abbreviation.replace(".", "\x01"))
    protected = re.sub(
        r"\b([A-Z])\.", lambda match: match.group(1) + "\x01", protected
    )
    pieces = re.split(r"(?<=[.!?])\s+", protected)
    return [piece.replace("\x01", ".") for piece in pieces if piece.strip()]


def _proper_nouns(text: str) -> list[str]:
    """Capitalized tokens that are not the first word of a sentence."""
    tokens: list[str] = []
    for sentence in _sentences(text):
        words = re.findall(r"\S+", sentence)
        for index, word in enumerate(words):
            cleaned = re.sub(r"^[^\w]+|[^\w]+$", "", word)
            if index == 0:
                continue
            for match in _PROPER_NOUN_RE.finditer(cleaned):
                tokens.append(match.group(0))
    return tokens


def _causal_verbs(text: str) -> list[str]:
    lowered = (text or "").lower()
    found: list[str] = []
    for verb in CAUSAL_VERBS:
        pattern = r"\b" + re.escape(verb) + r"\b"
        found.extend([verb] * len(re.findall(pattern, lowered)))
    return found


def _looks_like_assistant(text: str) -> bool:
    return bool(_ASSISTANT_RE.search(text or ""))


# ---------------------------------------------------------------------------
# Phase 1j batch 51.3: four refusals for the style pass's rewrites
# ---------------------------------------------------------------------------
#
# The lock keeps a spelled-out number word, the pronoun "one" included, and the
# judge is shown the masked reply (rewrite_with_contract below), so a rewrite
# that removes the words around a locked "one" can pass both: "a limitation in
# one.", "for the one,", "with no causal one" (checks 1 and 4). Checks 2 and 3
# are not made by the lock: the judge passes an orphaned enumeration member and
# a comparative that lost its object. On the recorded runs the paragraph pass
# damaged about 4.0% of its 1,260 accepted rewrites (8 of a seeded 200) and the
# targeted repair 35 of its 430 (the count in the builder's
# reviews/n30/b51/style_pass_count.md). The four checks below are the final
# forms of the replay reviews/n30/b51/replay_checks.py, ported with their
# behaviour unchanged. Over the replay's 1,709 units (the paragraph pass's 1,260
# accepted rewrites, the targeted repair's 430 applied ones, the number rule's
# 19 reworded attempts) they refuse 26 (12 of the paragraph pass, 14 of the
# targeted repair), every one read as damaged, and none of the other callers'
# 212 accepted rewrites. Given again to the contract, all 3,221 accepted
# attempts of the two kinds on record (2,514 and 707, the attempts the style
# pass did not apply among them) give 37 refusals: the 26, and 11 attempts that
# never reached a paper, of which 3 read as sound or borderline: "no one
# assigns it" (check 4a reads the verb as a plural noun), "with no fixed value
# of one-half" (check 1 reads a fraction numeral), "remain unsupported without
# one" (check 1 keys its form by its words, so a synonym makes a new form).
# The forms were shaped on these same records, so the catch and the
# false-refusal counts are both optimistic: on eight rewrites a reviewer wrote,
# they refused four read as sound; those four and the three above are pinned in
# tests/test_phase1j_b51_style_checks.py as known refusals. They run only for
# the style pass's two kinds (see rewrite_with_contract), where a refusal costs
# a second attempt or keeps the original text; in the number rule two refusals
# delete a sentence, so the number rule's direct call does not run them.
#
# Every check reads both texts through _style_view: each is locked afresh by
# protect(), every locked token that is not a spelled-out number becomes "X",
# a spelled-out number word stays as written (so a number word the model typed
# is read as well as a locked one), LaTeX commands and braces go. Each check
# refuses when the rewrite holds its form more often than the original.

_STYLE_TOKEN_RE = re.compile(r"[A-Za-z][A-Za-z'\u2019-]*|[,;:.!?()\"]")
_STYLE_CLAUSE_END_RE = re.compile(r"\s*(?:[,;:.!?)]|$)")
_STYLE_PREPOSITIONS = frozenset(
    "of in on at for from with without into onto upon by as including excluding "
    "beyond across among amongst between within over under about toward towards "
    "through throughout after before against like unlike per via despite except "
    "besides beside around behind below above near along alongside inside outside "
    "regarding concerning versus vs".split()
)
_STYLE_ARTICLES = frozenset("a an the".split())
_STYLE_DETERMINERS = _STYLE_ARTICLES | frozenset(
    "this that these those its their our his her my your each every any some "
    "another which what whose either neither such".split()
)
_STYLE_COPULAS = frozenset(
    "is are was were be been being remains remain remained becomes become became "
    "seems seem seemed appears appear appeared stays stay stayed".split()
)
_STYLE_CLOSED = _STYLE_PREPOSITIONS | _STYLE_DETERMINERS | _STYLE_COPULAS | frozenset(
    "no not nor and or but so yet if then than to it they we he she them us him "
    "who whom whether only just exactly least most more less also still even never "
    "always almost nearly very has have had do does did can could will would should "
    "may might must shall x".split()
) | frozenset(
    "one two three four five six seven eight nine ten eleven twelve twenty thirty "
    "forty fifty hundred thousand million half twice".split()
)
_STYLE_COORDINATORS = frozenset(["and", "or", ","])

#: Check 2's members: an ordinal opening a sentence or a clause, "the" allowed.
_STYLE_MEMBER_RE = re.compile(
    r"(?:^|(?<=[.!?;:]))\s*(?:(?i:the)\s+)?"
    r"((?i:first|firstly|second|secondly|third|thirdly|fourth|fourthly|fifth|fifthly|sixth))\b"
)
_STYLE_ORDINAL_STEM = {
    "first": "first", "firstly": "first", "second": "second", "secondly": "second",
    "third": "third", "thirdly": "third", "fourth": "fourth", "fourthly": "fourth",
    "fifth": "fifth", "fifthly": "fifth", "sixth": "sixth",
}

#: Check 3's comparatives: these words, or a word of five letters or more in
#: -er that is not on the second list.
_STYLE_COMPARATIVES = frozenset(
    "more less fewer lesser better worse rather greater larger smaller higher lower "
    "longer shorter stronger weaker wider narrower earlier later faster slower "
    "easier harder older younger".split()
)
_STYLE_ER_NOT_COMPARATIVE = frozenset(
    "other whether either neither never ever over under after number paper order "
    "power consider together however matter former latter outer inner upper "
    "cluster answer partner user layer filter parameter register computer center "
    "letter member chapter quarter water border corner master barrier teacher "
    "researcher counter summer manner reader writer speaker another rather".split()
)

#: Check 4's word tests.
_STYLE_PLURAL_NOT = ("ss", "us", "is", "ics", "ous")
_STYLE_VERB_S = frozenset(
    "does has is was goes fits shows makes means says gives takes uses needs".split()
)
_STYLE_ONE_RE = re.compile(r"(?<![\w-])one(?![\w-])", re.IGNORECASE)
_STYLE_PLURAL_FORM = "a locked 'one' before a plural noun"
_STYLE_QUANTIFIER_FORM = "a quantifier put before the locked numeral 'one'"
_STYLE_BARE_FORM = "'one' before a word, no determiner"
_STYLE_CAPITAL_FORM = "a capitalised locked number word that no longer opens a sentence"

#: The kinds rewrite_with_contract runs the four checks for: the two the style
#: pass sends (src/style_pass.py, the paragraph pass and the targeted repair).
#: Keying on the kind keeps src/style_pass.py, a file the detector freeze
#: records hash, untouched.
STYLE_CHECK_KINDS: frozenset[str] = frozenset({"style_pass", "targeted_repair"})


def _style_matches(pattern: re.Pattern[str], text: str) -> list[re.Match[str]]:
    """Every non-overlapping match of pattern in text, in order."""
    out: list[re.Match[str]] = []
    position = 0
    while position <= len(text):
        match = pattern.search(text, position)
        if not match:
            break
        out.append(match)
        position = match.end() if match.end() > match.start() else match.start() + 1
    return out


def _style_norm(text: str) -> str:
    return " ".join((text or "").split())


def _style_view(text: str) -> str:
    """The text the four checks read: locked afresh by protect(); every locked
    token that is not a spelled-out number becomes X; the spelled-out numbers
    stay as written; LaTeX commands and braces go."""
    masked, mapping = protect(text or "")

    def put(match: re.Match[str]) -> str:
        token = mapping.get(match.group(0), "")
        return token if _SPELLED_NUMBER_RE.fullmatch(token) else " X "

    out = PLACEHOLDER_RE.sub(put, masked)
    out = re.sub(r"\\[A-Za-z]+\*?", " ", out)
    out = re.sub(r"\\(.)", r"\1", out)
    for old, new in (("{", " "), ("}", " "), ("~", " "), ("``", '"'), ("''", '"')):
        out = out.replace(old, new)
    return _style_norm(out)


def _style_words_before(text: str, end: int) -> list[str]:
    return [match.group(0).lower() for match in _style_matches(_STYLE_TOKEN_RE, text[:end])]


def _style_words_after(text: str, start: int) -> list[str]:
    return [match.group(0).lower() for match in _style_matches(_STYLE_TOKEN_RE, text[start:])]


def _style_adjective_like(word: str) -> bool:
    return bool(word) and word[0].isalpha() and word not in _STYLE_CLOSED


def _stranded_number_forms(text: str) -> Counter:
    """Check 1's forms in one viewed text (see _stranded_number_word)."""
    forms: Counter = Counter()
    for match in _style_matches(_SPELLED_NUMBER_RE, text):
        number = _style_norm(match.group(0).lower())
        parts = number.replace("-", " ").split()
        if len(parts) > 1 and len(set(parts)) == 1:
            forms[("a number word written twice", "", number)] += 1
            continue
        if not _STYLE_CLAUSE_END_RE.match(text, match.end()):
            continue
        left = _style_words_before(text, match.start())
        w1 = left[-1] if left else ""
        w2 = left[-2] if len(left) > 1 else ""
        if w1 in _STYLE_PREPOSITIONS:
            forms[("after a preposition", w2 + " " + w1, number)] += 1
            continue
        if w1 in _STYLE_ARTICLES:
            forms[("after an article", w2 + " " + w1, number)] += 1
            continue
        if not _style_adjective_like(w1):
            continue
        k = len(left) - 1
        phrase = [w1]
        while k >= 1:
            if _style_adjective_like(left[k - 1]):
                phrase.insert(0, left[k - 1])
                k -= 1
                continue
            if k >= 2 and left[k - 1] in _STYLE_COORDINATORS and _style_adjective_like(left[k - 2]):
                phrase[:0] = [left[k - 2], left[k - 1]]
                k -= 2
                continue
            break
        anchor = left[k - 1] if k >= 1 else ""
        if anchor == "no" or anchor in _STYLE_COPULAS:
            forms[(
                "after an adjective that 'no' or a copula opens",
                anchor + " " + " ".join(phrase),
                number,
            )] += 1
    return forms


def _stranded_number_word(original: str, restored: str) -> str:
    """Check 1, a stranded number word: in the rewrite, a spelled-out number
    word (one the contract locked in the original or one the model typed: both
    texts are read afresh) that ends a clause (a comma, semicolon, colon, full
    stop, question mark, exclamation mark, closing parenthesis or the end
    follows it) and stands (a) right after a preposition other than "than" and
    "to" ("in one.", "from one,", "including one."); (b) right after an
    article, whatever precedes it ("for the one,", "is the one,"); (c) after
    an adjective phrase that "no" or a copula opens ("with no causal one",
    "with no causal or predictive one", "is usable or misleading one",
    "remains insufficient one"); or, anywhere, (d) a number word written twice
    ("one one", which the lock holds as one token). Refused when the rewrite
    holds such a form, word for word, more often than the original. "More than
    one" and "reduced to one" are ordinary numerals. Every spelled-out number
    word is read, fraction numerals too ("of one-half" is form (a)), and a form
    is keyed by its words: the two words before the number in (a) and (b), the
    opening word and the adjective phrase in (c), so a rewrite that only
    changes one of those words ("unlicensed without one" made "unsupported
    without one") holds a new form and is refused. Returns the reason, or "".
    """
    before = _stranded_number_forms(_style_view(original))
    after = _stranded_number_forms(_style_view(restored))
    for item, n in sorted(after.items()):
        if n > before.get(item, 0):
            return item[0] + ": '" + _style_norm(item[1] + " " + item[2]) + "'"
    return ""


def _style_openers(text: str) -> Counter:
    return Counter(match.group(1).lower() for match in _style_matches(_STYLE_MEMBER_RE, text))


def _style_ordinal_count(text: str, stem: str) -> int:
    return len(_style_matches(re.compile(r"\b" + stem + r"(?:ly)?\b", re.IGNORECASE), text))


def _dropped_enumeration(original: str, restored: str) -> str:
    """Check 2, a dropped enumeration word. The members are "first",
    "firstly", "second", "secondly", "third", "thirdly", "fourth", "fourthly",
    "fifth", "fifthly" and "sixth", in any case, with or without "the" before
    them ("The second"), each opening a sentence or a clause (at the start, or
    after a full stop, question mark, exclamation mark, semicolon or colon).
    "Finally" and "Lastly" are no members: dropping the last member orphans
    nothing. A member is lost when no sentence or clause of the rewrite opens
    with it and its ordinal word is fewer in the rewrite (so "First, we fit"
    made "We first fit" keeps it). Refused when a member is lost and another
    member still opens a sentence or clause of the rewrite (an orphan inside
    the unit), or when the lost member was the unit's only one: the series runs
    outside the unit, where the contract cannot look, so that case is refused
    blind (right on every recorded case; a lone "First," with no "Second"
    anywhere would be refused too). A unit that held two or more members and
    lost them all passes. Returns the reason, or "".
    """
    viewed_before, viewed_after = _style_view(original), _style_view(restored)
    stems_before: Counter = Counter()
    stems_after: Counter = Counter()
    for word, n in _style_openers(viewed_before).items():
        stems_before[_STYLE_ORDINAL_STEM[word]] += n
    for word, n in _style_openers(viewed_after).items():
        stems_after[_STYLE_ORDINAL_STEM[word]] += n
    lost = sorted(
        stem
        for stem in stems_before
        if stems_after.get(stem, 0) == 0
        and _style_ordinal_count(viewed_after, stem) < _style_ordinal_count(viewed_before, stem)
    )
    if not lost:
        return ""
    if sum(stems_after.values()) > 0:
        return "member lost while another member still opens a sentence: " + ", ".join(lost)
    if sum(stems_before.values()) == 1:
        return (
            "the unit's only member lost (the series runs outside the unit): "
            + ", ".join(lost)
        )
    return ""


def _style_comparative_heads(text: str) -> Counter:
    """The comparative each "than" belongs to: the nearest comparative word
    within four words before it, with no clause mark between ("rather" stops
    the search)."""
    paired: Counter = Counter()
    tokens = [match.group(0).lower() for match in _style_matches(_STYLE_TOKEN_RE, text)]
    for i, word in enumerate(tokens):
        if word != "than":
            continue
        for j in range(i - 1, max(-1, i - 5), -1):
            prior = tokens[j]
            if prior in ",;:.!?()":
                break
            if prior == "rather":
                break
            if prior in _STYLE_COMPARATIVES or (
                len(prior) > 4 and prior.endswith("er") and prior not in _STYLE_ER_NOT_COMPARATIVE
            ):
                paired[prior] += 1
                break
    return paired


def _style_word_count(text: str, word: str) -> int:
    return len(_style_matches(re.compile(r"\b" + re.escape(word) + r"\b", re.IGNORECASE), text))


def _dropped_than(original: str, restored: str) -> str:
    """Check 3, a dropped "than": each "than" belongs to the nearest
    comparative within four words before it, with no clause mark between
    ("more", "less", "fewer", "better", "worse", "greater", "larger",
    "smaller", "higher", "lower" and the like, or a word of five letters or
    more in -er that is not on a short list of non-comparatives); "rather" is
    left out ("rather than" is the contrast the style pass removes). Refused
    when a comparative loses a "than" of its own while the comparative itself
    stays, that is when its count without a "than" rises ("more faithfully
    than alpha alone" made "more faithfully"). Returns the reason, or "".
    """
    viewed_before, viewed_after = _style_view(original), _style_view(restored)
    paired_before = _style_comparative_heads(viewed_before)
    paired_after = _style_comparative_heads(viewed_after)
    for head in sorted(paired_before):
        alone_before = _style_word_count(viewed_before, head) - paired_before[head]
        alone_after = _style_word_count(viewed_after, head) - paired_after.get(head, 0)
        if paired_after.get(head, 0) < paired_before[head] and alone_after > alone_before:
            return "a comparative left without its 'than': " + head
    return ""


def _style_plural_like(word: str) -> bool:
    return (
        len(word) >= 4
        and word.endswith("s")
        and not word.endswith(_STYLE_PLURAL_NOT)
        and word not in _STYLE_VERB_S
        and word not in _STYLE_CLOSED
    )


def _style_one_noun_forms(text: str) -> Counter:
    forms: Counter = Counter()
    for match in _style_matches(_STYLE_ONE_RE, text):
        right = _style_words_after(text, match.end())[:2]
        left = _style_words_before(text, match.start())
        w1 = right[0] if right else ""
        w2 = right[1] if len(right) > 1 else ""
        if not _style_adjective_like(w1):
            continue
        if _style_plural_like(w1):
            forms[(_STYLE_PLURAL_FORM, "one " + w1)] += 1
        elif not w1.endswith("s") and _style_plural_like(w2):
            forms[(_STYLE_PLURAL_FORM, "one " + w1 + " " + w2)] += 1
        l1 = left[-1] if left else ""
        l2 = left[-2] if len(left) > 1 else ""
        if l1 == "single" and l2 in ("no", "any", "a", "the"):
            forms[(_STYLE_QUANTIFIER_FORM, l2 + " single one " + w1)] += 1
        elif l1 in _STYLE_ARTICLES:
            # An article put before such a "one" ("in the one region") is not
            # refused: the replay's variant that refused it refused sound
            # rewrites too, and was not taken.
            pass
        elif l1 not in _STYLE_DETERMINERS and l1 not in ("no", "single", "any"):
            forms[(_STYLE_BARE_FORM, "one " + w1)] += 1
    return forms


def _style_capital_forms(text: str) -> Counter:
    forms: Counter = Counter()
    for match in _style_matches(_SPELLED_NUMBER_RE, text):
        token = match.group(0)
        if not token[0].isupper():
            continue
        prior = text[: match.start()].rstrip()
        if not prior or prior[-1] in '.!?:"(':
            continue
        left = _style_words_before(text, match.start())
        forms[(_STYLE_CAPITAL_FORM, (left[-1] if left else "") + " " + token)] += 1
    return forms


def _lock_agreement_slip(original: str, restored: str) -> str:
    """Check 4, a lock-forced agreement slip (the model sees a token, not the
    word "one" or its capital). In the rewrite: (a) "one" before a plural noun
    in the noun phrase right after it ("holding across one estimation
    methods"): the next word, or the word after a next word not in -s, is a
    content word of four letters or more in -s that is not a word in -ss, -us,
    -is, -ics or -ous and not one of the fourteen verbs listed ("does", "has",
    "is", "was", "goes", "fits", "shows", "makes", "means", "says", "gives",
    "takes", "uses", "needs"), so any other verb in -s after a pronoun "one"
    reads as a plural noun ("no one assigns it" is refused); (b) "no single",
    "any single", "a single"
    or "the single" put before "one" and a word that, in the original, followed
    a "one" with no determiner ("rather than one affect score" made "with no
    single one affect score"); (c) a capitalised spelled-out number word that
    no longer opens a sentence: neither the start nor a full stop, question
    mark, exclamation mark, colon, quotation mark or opening parenthesis is
    before it ("Three base-year variables" made "The Three base-year
    variables"). Each refuses when the rewrite holds it more often than the
    original. Returns the reason, or "".
    """
    viewed_before, viewed_after = _style_view(original), _style_view(restored)
    capitals_before = _style_capital_forms(viewed_before)
    capitals_after = _style_capital_forms(viewed_after)
    for item, n in sorted(capitals_after.items()):
        if n > capitals_before.get(item, 0):
            return item[0] + ": '" + item[1] + "'"
    forms_before = _style_one_noun_forms(viewed_before)
    forms_after = _style_one_noun_forms(viewed_after)
    for item, n in sorted(forms_after.items()):
        if item[0] == _STYLE_BARE_FORM or n <= forms_before.get(item, 0):
            continue
        if item[0] == _STYLE_QUANTIFIER_FORM:
            word = item[1].rsplit(" one ", 1)[1]
            if forms_before.get((_STYLE_BARE_FORM, "one " + word), 0) == 0:
                continue
        return item[0] + ": '" + item[1] + "'"
    return ""


#: The four checks, in the order their reasons are reported.
_STYLE_CHECKS: tuple[tuple[str, str, Callable[[str, str], str]], ...] = (
    ("1", "a stranded number word", _stranded_number_word),
    ("2", "a dropped enumeration word", _dropped_enumeration),
    ("3", "a dropped 'than'", _dropped_than),
    ("4", "a lock-forced agreement slip", _lock_agreement_slip),
)


def style_check_reasons(original: str, restored: str) -> list[str]:
    """The four batch 51.3 checks on a style-pass rewrite: one reason per
    check that refuses it, "style check <n> (<name>): <form>"; empty when
    none does. *restored* is the rewrite unmasked (unmask(output, mapping))."""
    reasons: list[str] = []
    for number, name, check in _STYLE_CHECKS:
        found = check(original or "", restored or "")
        if found:
            reasons.append("style check " + number + " (" + name + "): " + found)
    return reasons


def validate_rewrite(
    original: str,
    masked: str,
    rewritten: str,
    mapping: dict[str, str],
    *,
    allow_multiset_change: bool = False,
    mode: str = "sentence",
    style_checks: bool = False,
) -> tuple[bool, list[str]]:
    """All acceptance rules of PHASE1E_INSTRUCTIONS section 2.4.

    Args:
        original: the text the model never saw (the unit being rewritten).
        masked: protect(original)'s masked text, what the model received.
        rewritten: the model's output, which must still be masked.
        mapping: protect's placeholder -> original-token map.
        allow_multiset_change: a caller that may drop a whole
            placeholder/sentence sets it; paragraph rewrites never can. (It
            was written for the global duplicate-edit of section 4.4, which
            since Phase 1j batch 28 drops nothing and does not call this.)
        mode: "sentence" or "paragraph" for the one-unit rule.
        style_checks: run batch 51.3's four checks (rule 4c below).
            rewrite_with_contract sets it for the style pass's two kinds
            only (STYLE_CHECK_KINDS); every other caller, the number rule's
            direct call among them, leaves it off.

    Returns:
        (accepted, reasons).  Empty reasons means accepted; any rule that
        fails appends one human-readable reason and the rewrite is rejected.
    """
    reasons: list[str] = []
    output = rewritten or ""

    # 1. The multiset of placeholders is unchanged.
    expected = sorted(_placeholders(masked))
    got = sorted(_placeholders(output))
    if not allow_multiset_change and expected != got:
        reasons.append(
            "placeholder multiset changed (expected "
            + str(len(expected))
            + ", got "
            + str(len(got))
            + "); a locked token was dropped, added or rewritten"
        )

    # 1b. Every bracket token in the output must be a placeholder THIS input
    # carried (section 6.1). The 1f style prompt said the token form was
    # "\u27e6number\u27e7", so accepted rewrites typed literal "\u27e6number\u27e7" /
    # "\u27e6citation\u27e7" into paper.tex and broke the compile (I10, 8 rewrites
    # in 7 cells). A token that is not \u27e6digits\u27e7 in the input mapping is
    # foreign, and so is an unmatched bracket character.
    foreign: list[str] = []
    for match in _BRACKET_TOKEN_RE.finditer(output):
        token = match.group(0)
        if not PLACEHOLDER_RE.fullmatch(token) or token not in mapping:
            foreign.append(token)
    residual_brackets = _BRACKET_TOKEN_RE.sub("", output)
    if PLACEHOLDER_OPEN in residual_brackets or PLACEHOLDER_CLOSE in residual_brackets:
        foreign.append("unmatched bracket character")
    if foreign:
        reasons.append(
            "foreign placeholder token(s) not carried by the input: "
            + ", ".join(sorted(set(foreign))[:8])
        )

    # 1c. A locked token keeps its whitespace adjacency. Losing the space
    # before a number is how "at or above .95" became "at or above.95" in the
    # 1f release (I24: 65 word.decimal joins in four released psychometric
    # papers); the unmask step re-inserts the original token, so the contract
    # must reject a rewrite that moves a placeholder onto the word.
    if not allow_multiset_change and expected == got:
        if _placeholder_spacing(masked) != _placeholder_spacing(output):
            reasons.append(
                "locked-token whitespace changed: a word and a locked token "
                "were joined or split (number_spacing rule)"
            )

    # 2. No NEW digits outside placeholders.  A rewrite may not type or
    # change a number.  Digits the input already carried outside placeholders
    # (an estimator label protect() did not lock, e.g. an unusual code) are
    # allowed to survive: the rule is about new digits, not about a lock the
    # masker missed.
    residual = _strip_placeholders(output)
    input_residual = _strip_placeholders(masked)
    input_digits = Counter(re.findall(r"\d", input_residual))
    output_digits = Counter(re.findall(r"\d", residual))
    new_digits = output_digits - input_digits
    if new_digits:
        reasons.append(
            "digits outside a placeholder: a rewrite may not type or change "
            "a number (" + "".join(sorted(new_digits.elements())) + " new)"
        )

    # 3. No new proper noun, citation or causal verb.
    original_text = _strip_placeholders(masked)
    original_nouns = set(_proper_nouns(original_text))
    new_nouns = [
        noun for noun in _proper_nouns(residual) if noun not in original_nouns
    ]
    if new_nouns:
        reasons.append(
            "new proper noun(s): " + ", ".join(sorted(set(new_nouns))[:8])
        )
    original_verbs = _causal_verbs(original_text)
    new_verbs = _causal_verbs(residual)
    for verb in set(new_verbs):
        if new_verbs.count(verb) > original_verbs.count(verb):
            reasons.append(
                "new causal verb: '" + verb + "' (the input did not use it)"
            )
            break

    # 4. No assistant text.
    if _looks_like_assistant(output):
        reasons.append(
            "assistant text in the rewrite (addressed to a user/editor)"
        )

    # 4b. Math survives the rewrite (PHASE1I section 1, K9). Locked math comes
    # back byte-identical through unmask; an unbalanced delimiter the masker
    # could not lock (the ho_psy_interest step-11 shape) is rejected here.
    restored = unmask(output, mapping)
    math_ok, math_reasons = validate_math_preserved(original, restored)
    if not math_ok:
        reasons.extend(math_reasons)

    # 4c. Phase 1j batch 51.3, the style pass's rewrites only: a stranded
    # number word, a dropped enumeration word, a dropped "than", a lock-forced
    # agreement slip (style_check_reasons above). Checks 1 and 4 are the lock's
    # work: it keeps a locked "one" whose words went, and the judge sees only a
    # placeholder there. Checks 2 and 3 are what the judge passes: an orphaned
    # enumeration member, a comparative that lost its object.
    if style_checks:
        reasons.extend(style_check_reasons(original, restored))

    # 5. One paragraph (or one sentence, in sentence mode) in the paper's voice.
    if re.search(r"\n\s*\n", output.strip()):
        reasons.append("the rewrite is more than one paragraph")
    if mode == "sentence":
        stripped = _strip_placeholders(output)
        if len(_sentences(stripped)) > 1:
            reasons.append("the rewrite is more than one sentence")
    stripped_output = output.strip()
    if not stripped_output:
        reasons.append("the rewrite is empty")

    # 6. Length 50-120% of the input (placeholders counted as one token each).
    original_length = len(masked.strip())
    output_length = len(stripped_output)
    if original_length:
        ratio = output_length / original_length
        if ratio < MIN_LENGTH_RATIO:
            reasons.append(
                "the rewrite is " + f"{ratio:.0%}" + " of the input length (minimum 50%)"
            )
        elif ratio > MAX_LENGTH_RATIO:
            reasons.append(
                "the rewrite is " + f"{ratio:.0%}" + " of the input length (maximum 120%)"
            )
    return (not reasons), reasons


# ---------------------------------------------------------------------------
# PHASE1I K9: math survives every rewrite
# ---------------------------------------------------------------------------
#
# The ho_psy_interest cell lost the closing display delimiter at step 11, the
# LLM consistency review: the sentence it rewrote began with a stray "\]" (the
# sentence-boundary finder had started the unit mid-equation), the model
# returned prose without it, and no rule noticed. With the display left open,
# the name-label pass then treated the equation as prose and deleted
# \lambda_4 and \lambda_5 from the PDF.
#
# The guard below rejects any rewrite that changes a math span or leaves a
# math delimiter unbalanced, for every rewriter that goes through
# validate_rewrite (sentence, consistency, citation and style pass), and it is
# called directly by finalize's consistency splice. It is deliberately
# conservative: math that was locked by protect() comes back byte-identical
# through unmask, so a difference is a real change, not a formatting artifact.


def _math_tokens(text: str) -> list[str]:
    """The ordered math delimiter tokens in text, honouring TeX escapes."""
    source = text or ""
    tokens: list[str] = []
    index = 0
    length = len(source)
    while index < length:
        char = source[index]
        if char == "\\":
            if index + 1 < length and source[index + 1] in "([":
                tokens.append(source[index: index + 2])
                index += 2
                continue
            if index + 1 < length and source[index + 1] in ")]":
                tokens.append(source[index: index + 2])
                index += 2
                continue
            index += 2
            continue
        if char == "%":
            newline = source.find("\n", index)
            index = length if newline == -1 else newline + 1
            continue
        if char == "$":
            if index + 1 < length and source[index + 1] == "$":
                tokens.append("$$")
                index += 2
            else:
                tokens.append("$")
                index += 1
            continue
        index += 1
    return tokens


def math_delimiter_imbalance(text: str) -> dict[str, int]:
    """Net unmatched math delimiters, per delimiter type.

    A balanced document returns all zeros. The value changes exactly when a
    rewrite opens or closes a math span the original did not (the K9 shape:
    a dropped closing display bracket).
    """
    counts: dict[str, int] = {
        "dollar": 0,
        "display_open": 0,
        "display_close": 0,
        "inline_open": 0,
        "inline_close": 0,
    }
    for token in _math_tokens(text):
        if token == "$":
            counts["dollar"] += 1
        elif token == "$$":
            continue
        elif token == "\\[":
            counts["display_open"] += 1
        elif token == "\\]":
            counts["display_close"] += 1
        elif token == "\\(":
            counts["inline_open"] += 1
        elif token == "\\)":
            counts["inline_close"] += 1
    # A paired dollars count is balanced; an odd one (inside one paragraph)
    # leaves the document open.
    imbalance = {
        "dollar": counts["dollar"] % 2,
        "display": counts["display_open"] - counts["display_close"],
        "inline": counts["inline_open"] - counts["inline_close"],
    }
    return imbalance


def math_spans(text: str) -> list[str]:
    r"""Normalised math spans in text, in order.

    Balanced $...$, $$...$$, \(...\) and \[...\] spans are returned whole.
    Phase 1i section 3: an unclosed display is treated as math up to the end of
    its paragraph, so a rewrite that drops a closing bracket cannot hide the
    equation by leaving it unbalanced.
    """
    source = text or ""
    spans: list[str] = []
    index = 0
    length = len(source)
    while index < length:
        char = source[index]
        if char == "%":
            newline = source.find("\n", index)
            index = length if newline == -1 else newline + 1
            continue
        if char == "\\" and index + 1 < length:
            opener = source[index: index + 2]
            if opener == "\\[":
                closer = "\\]"
            elif opener == "\\(":
                closer = "\\)"
            else:
                index += 2
                continue
            found = source.find(closer, index + 2)
            if found == -1:
                paragraph_end = source.find("\n\n", index)
                end = length if paragraph_end == -1 else paragraph_end
                spans.append(_normalise_math(source[index:end]))
                index = end
                continue
            spans.append(_normalise_math(source[index: found + len(closer)]))
            index = found + len(closer)
            continue
        if char == "$":
            if index + 1 < length and source[index + 1] == "$":
                found = source.find("$$", index + 2)
                if found == -1:
                    index += 2
                    continue
                spans.append(_normalise_math(source[index: found + 2]))
                index = found + 2
                continue
            found = source.find("$", index + 1)
            while found != -1 and source[found - 1] == "\\":
                found = source.find("$", found + 1)
            if found == -1:
                index += 1
                continue
            spans.append(_normalise_math(source[index: found + 1]))
            index = found + 1
            continue
        index += 1
    return spans


def _normalise_math(span: str) -> str:
    return " ".join((span or "").split())


def validate_math_preserved(
    original: str, rewritten: str
) -> tuple[bool, list[str]]:
    """True when a rewrite keeps every math span and the delimiter balance.

    Returns (ok, reasons). Any change to a math span's content, or any change
    in the document's delimiter imbalance, rejects the rewrite; the caller
    keeps the text it had (PHASE1I section 1, K9).
    """
    reasons: list[str] = []
    original_spans = math_spans(original)
    rewritten_spans = math_spans(rewritten)
    if original_spans != rewritten_spans:
        dropped = [
            span for span in original_spans if span not in rewritten_spans
        ]
        added = [span for span in rewritten_spans if span not in original_spans]
        detail = []
        if dropped:
            detail.append("dropped/changed: " + "; ".join(dropped[:3]))
        if added:
            detail.append("new/changed: " + "; ".join(added[:3]))
        reasons.append(
            "math span changed (" + " | ".join(detail) + ")"
        )
    original_imbalance = math_delimiter_imbalance(original)
    rewritten_imbalance = math_delimiter_imbalance(rewritten)
    if original_imbalance != rewritten_imbalance:
        reasons.append(
            "math delimiter balance changed (before "
            + str(original_imbalance)
            + ", after "
            + str(rewritten_imbalance)
            + "); a rewrite may not open or close a math span"
        )
    return (not reasons), reasons


def parse_judge_payload(text: str) -> dict[str, list[str]]:
    """Read the judge's JSON lists, tolerating a code fence or prose wrapper."""
    raw = (text or "").strip()
    if raw.startswith("\x60\x60\x60"):
        raw = re.sub(r"^\x60\x60\x60(?:json)?\s*", "", raw)
        raw = re.sub(r"\x60\x60\x60\s*$", "", raw).strip()
    payload: Any = None
    try:
        payload = json.loads(raw)
    except ValueError:
        match = re.search(r"\{.*\}", raw, re.DOTALL)
        if match:
            try:
                payload = json.loads(match.group(0))
            except ValueError:
                payload = None
    if not isinstance(payload, dict):
        return {
            "claims_added": ["judge output was not JSON"],
            "claims_dropped": [],
            "claims_strengthened": [],
        }
    aliases = {
        "claims_added": ("claims_added", "added"),
        "claims_dropped": ("claims_dropped", "dropped"),
        "claims_strengthened": (
            "claims_strengthened",
            "strengthened",
            "changed_in_strength",
        ),
    }
    result: dict[str, list[str]] = {}
    for canonical, names in aliases.items():
        value: Any = None
        for name in names:
            if name in payload:
                value = payload[name]
                break
        if isinstance(value, list):
            result[canonical] = [str(item) for item in value]
        else:
            result[canonical] = [] if value in (None, "", []) else [str(value)]
    return result


def append_rewrite_log(
    log_path: str | os.PathLike[str], entry: dict[str, Any]
) -> dict[str, Any]:
    """Append one attempt record to rewrites.json and return the payload.

    The file records every attempt across every rewriter in one run:
    {"attempts": [{"kind", "where", "attempt", "accepted", "reasons",
    "judge", "original", "output"}]}.  A write failure never blocks a
    rewrite: the return value reaches finalize.json either way.
    """
    path = str(log_path)
    payload: dict[str, Any] = {"attempts": []}
    try:
        if os.path.exists(path):
            with open(path, encoding="utf-8", errors="replace") as handle:
                loaded = json.load(handle)
            if isinstance(loaded, dict) and isinstance(loaded.get("attempts"), list):
                payload = loaded
    except (OSError, ValueError):
        payload = {"attempts": []}
    payload["attempts"].append(entry)
    try:
        directory = os.path.dirname(path)
        if directory:
            os.makedirs(directory, exist_ok=True)
        temporary = path + ".tmp"
        with open(temporary, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, default=str)
        os.replace(temporary, path)
    except OSError:
        pass
    return payload


def rewrite_with_contract(
    original: str,
    *,
    llm_call: Callable[[str], str],
    judge_call: Optional[Callable[[str, str], Any]] = None,
    max_attempts: int = 2,
    mode: str = "sentence",
    allow_multiset_change: bool = False,
    kind: str = "rewrite",
    where: str = "",
    log_path: Optional[str | os.PathLike[str]] = None,
    allow_missing_judge: bool = False,
) -> dict[str, Any]:
    """Rewrite one sentence or paragraph under the section 2.4 contract.

    llm_call receives the MASKED text (locked tokens replaced by ⟦i⟧) and
    must return masked text with the same placeholders.  judge_call receives
    (original, rewritten) as plain text and returns either a dict with
    claims_added/claims_dropped/claims_strengthened or raw JSON text; it must
    run DeepSeek at temperature 0.  When judge_call is None the rewrite is
    rejected unless the caller explicitly passes allow_missing_judge=True
    (fail closed: an equivalence claim needs a judge).

    Returns:
        {"accepted": bool, "text": final text (original when rejected),
         "attempts": int, "rejection_reasons": [str], "judge": dict|None,
         "masked": str, "mapping": dict}

    The returned "text" is in the ORIGINAL space when rejected and in the
    MASKED space when accepted; callers that need LaTeX text unmask with the
    mapping protect() returned.

    Phase 1j batch 51.3: for the kinds in STYLE_CHECK_KINDS ("style_pass" and
    "targeted_repair", the style pass's two) validate_rewrite also runs the
    four style checks. A refusal comes before the judge, so it costs no judge
    call; the attempt's reasons name the check in rewrites.json, and the
    caller's next attempt, if it has one, is made as before.
    """
    original_text = original or ""
    masked, mapping = protect(original_text)
    style_checks = kind in STYLE_CHECK_KINDS
    attempts: list[RewriteAttempt] = []
    judge_result: Optional[dict[str, Any]] = None
    final_reasons: list[str] = []
    accepted = False
    final_output = masked

    for attempt_number in range(1, max(1, int(max_attempts)) + 1):
        try:
            raw_output = llm_call(masked)
        except Exception as exc:  # noqa: BLE001 - a model failure keeps the original
            reason = "llm_call raised " + type(exc).__name__ + ": " + str(exc)[:200]
            attempts.append(
                RewriteAttempt(attempt=attempt_number, accepted=False, reasons=[reason])
            )
            final_reasons = [reason]
            if log_path is not None:
                append_rewrite_log(
                    log_path,
                    {
                        "kind": kind,
                        "where": where,
                        "attempt": attempt_number,
                        "accepted": False,
                        "reasons": [reason],
                        "original": original_text,
                        "output": "",
                    },
                )
            continue
        output = str(raw_output if raw_output is not None else "").strip()
        ok, reasons = validate_rewrite(
            original_text,
            masked,
            output,
            mapping,
            allow_multiset_change=allow_multiset_change,
            mode=mode,
            style_checks=style_checks,
        )
        judge_attempt: Optional[dict[str, Any]] = None
        if ok and judge_call is None and not allow_missing_judge:
            ok = False
            reasons = reasons + [
                "equivalence judge did not run; an unsupervised rewrite is rejected"
            ]
        elif ok and judge_call is not None:
            try:
                judged = judge_call(original_text, output)
            except Exception as exc:  # noqa: BLE001 - judge failure rejects
                ok = False
                reasons = reasons + [
                    "equivalence judge raised "
                    + type(exc).__name__
                    + ": "
                    + str(exc)[:200]
                ]
            else:
                judge_attempt = (
                    parse_judge_payload(judged) if isinstance(judged, str) else judged
                )
                if not isinstance(judge_attempt, dict):
                    judge_attempt = parse_judge_payload(str(judged))
                extra = [
                    str(item)
                    for key in (
                        "claims_added",
                        "claims_dropped",
                        "claims_strengthened",
                    )
                    for item in (judge_attempt.get(key) or [])
                ]
                if extra:
                    ok = False
                    reasons = reasons + ["judge: " + item for item in extra]
        attempt = RewriteAttempt(
            attempt=attempt_number, accepted=ok, reasons=reasons, output=output
        )
        attempts.append(attempt)
        for reason in reasons:
            if reason not in final_reasons:
                final_reasons.append(reason)
        if log_path is not None:
            append_rewrite_log(
                log_path,
                {
                    "kind": kind,
                    "where": where,
                    "attempt": attempt_number,
                    "accepted": ok,
                    "reasons": list(reasons),
                    "judge": judge_attempt,
                    "original": original_text,
                    "output": output,
                },
            )
        if ok:
            accepted = True
            final_output = output
            judge_result = judge_attempt
            break

    return {
        "accepted": accepted,
        "text": final_output if accepted else original_text,
        "attempts": len(attempts),
        "rejection_reasons": [] if accepted else final_reasons,
        "judge": judge_result,
        "masked": masked,
        "mapping": mapping,
        "attempt_log": [attempt.to_dict() for attempt in attempts],
    }


def make_deepseek_judge(
    model: str,
    *,
    base_url: Optional[str] = None,
    api_key: Optional[str] = None,
    client: Any = None,
    timeout_s: float = 120.0,
) -> Callable[[str, str], dict[str, list[str]]]:
    """Build the section 2.4 equivalence judge: DeepSeek at temperature 0.

    The model id comes from config (never hardcoded here); the API key comes
    from the environment (.env) and is never logged or printed.  Tests inject
    a fake client or pass judge_call directly, so this factory is the only
    network path.
    """
    response_client = client
    if response_client is None:
        from openai import OpenAI  # type: ignore[import-not-found]

        key = api_key if api_key is not None else os.environ.get("DEEPSEEK_API_KEY", "")
        resolved_base = (
            base_url
            if base_url is not None
            else os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
        )
        if not key:
            raise RuntimeError("DEEPSEEK_API_KEY is not set; the judge cannot run")
        response_client = OpenAI(api_key=key, base_url=resolved_base, timeout=timeout_s)

    def judge(original: str, rewritten: str) -> dict[str, list[str]]:
        prompt = JUDGE_PROMPT.replace("<<<ORIGINAL>>>", original).replace(
            "<<<REWRITTEN>>>", rewritten
        )
        completion = response_client.chat.completions.create(
            model=model,
            temperature=0,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are an exacting academic editor. You return only "
                        "the requested JSON."
                    ),
                },
                {"role": "user", "content": prompt},
            ],
        )
        content = completion.choices[0].message.content
        return parse_judge_payload(str(content or ""))

    return judge
