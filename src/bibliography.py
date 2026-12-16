"""Bibliography entries built from public metadata, never from a model.

PHASE1D_INSTRUCTIONS.md section 2.4 item 3: the reference list is built from
Crossref metadata (volume, issue, and pages or article number; HTML entities
decoded and journal subtitles dropped; proper nouns and acronyms protected in
sentence-case titles). Section 2.4 item 4: the Writer lists only works cited.

The Phase 1c bibliography was rendered from Semantic Scholar pool records,
which carry title, author, year, venue and DOI and nothing else. That is why
none of the 55 DOI references in the fixture gave volume, issue or pages
(F28), why a venue arrived as "Education and Information Technologies :
Official Journal of the IFIP technical committee on Education", why an HTML
entity rendered literally as "&amp;", and why Information appeared as "Inf.".
The data was never missing at Crossref; it was missing at the source the
builder read.

Design rules, all deterministic and testable offline:

* the metadata source is Crossref (through src.reference_resolver's
  transport, so certifi TLS, retries, rate limits and the cache are shared);
* a missing Crossref field is OMITTED, never fabricated; the entry is marked
  with the fields the source could not confirm;
* a reference with no Crossref record keeps the fields its own .bib entry
  carries and is marked unverified -- the old entry is real data, not a guess;
* DOI and URL values are emitted verbatim. Escaping a DOI underscore breaks
  the link (fixture F4); text fields are escaped exactly once.
"""
from __future__ import annotations

import html
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional

from src.reference_resolver import (
    Reference,
    Transport,
    authors_need_repair,
    make_network_transport,
    normalize_author_list,
    normalize_doi,
    normalize_isbn,
    normalize_person_name,
    own_author_families,
)

# ---------------------------------------------------------------------------
# Protected terms
# ---------------------------------------------------------------------------
#
# Sentence case lowercases everything except the first word, the first word
# after a colon or dash, and proper nouns / acronyms. The list below is the
# project's protected-term list: names that appear in this literature and must
# keep their casing when a Title Case source string is converted to sentence
# case (fixture F28 lists the ones that were lowercased: Peru, Colombia, PISA,
# UK, ChatGPT, MOOCs).
#
# It is combined with two structural rules that catch names no list can
# enumerate: a token with a capital after its first character (ChatGPT,
# XGBoost, FsQCA) and an all-capitals token of length >= 2 (STEM, PISA) are
# already in their intended form and are left alone. An operator can extend the
# list from config["bibliography"]["protected_terms"].

_PROTECTED_TERMS: tuple[str, ...] = (
    # Datasets, surveys, organisations, systems
    "ABROCA", "ACT", "ADASYN", "AI", "AIED", "AUC", "APA", "BERT", "BRR",
    "CatBoost", "ChatGPT", "CNN", "COVID-19", "DEA", "EDM", "ELS", "EU",
    "FsQCA", "GAN", "GPA", "GPT", "GPT-3", "GPT-4", "HCI", "HSLS", "HSL",
    "ISELDP",
    "IB", "ICC", "IEEE", "IFIP", "K-12", "K12", "LA", "LAK", "LightGBM",
    "LIME", "LLM", "LLMs", "LMS", "LSTM", "MAE", "ML", "MOOC", "MOOCs",
    "MSE", "NCES", "NLP", "OECD", "OpenAI", "PIRLS", "PISA", "PR-AUC",
    "PSU", "R2", "RMSE", "RNN", "ROC", "SAT", "SD", "SE", "SHAP", "SMOTE",
    "STEAM", "STEM", "SVM", "TIMSS", "U.S.", "U.K.", "UN", "UNESCO", "US",
    "USA", "XGBoost", "UK", "BKT", "DKT", "IRT", "DIF", "PSU", "SEM", "CFA",
    "EFA", "LCA", "HLM", "GEE", "OLS", "IV", "RCT", "DiD", "KD",
    # Places and demonyms
    "Africa", "African", "America", "American", "Asia", "Asian", "Australia",
    "Australian", "Bangladesh", "Belgium", "Brazil", "Brazilian", "Britain",
    "British", "Canada", "Canadian", "China", "Chinese", "Colombia",
    "Colombian", "Denmark", "Dutch", "East Africa", "East African", "England",
    "English", "Europe", "European", "Finland", "Finnish", "France", "French",
    "Germany", "German", "Ghana", "Ghanaian", "India", "Indian", "Indonesia",
    "Indonesian", "Iran", "Iranian", "Ireland", "Irish", "Israel", "Israel",
    "Italy", "Italian", "Japan", "Japanese", "Korea", "Korean", "Latin America",
    "Latin American", "Malaysia", "Malaysian", "Mexico", "Mexican", "Morocco",
    "Moroccan", "Netherlands", "New Zealand", "Nigeria", "Nigerian", "Northern Ireland",
    "Norway", "Norwegian", "Pakistan", "Pakistani", "Peru", "Peruvian",
    "Philippines", "Poland", "Polish", "Portugal", "Portuguese", "Russia",
    "Russian", "Saudi Arabia", "Scotland", "Scottish", "Singapore", "South Africa",
    "South African", "Spain", "Spanish", "Sub-Saharan Africa", "Sweden",
    "Swedish", "Switzerland", "Taiwan", "Thailand", "Turkey", "Turkish",
    "United Kingdom", "United States", "Vietnam", "Wales", "Welsh",
    # Named instruments, frameworks, companies and tests
    "Bandura", "Bourdieu", "Bronfenbrenner", "DeLong", "Dweck", "Finn",
    "Gardner", "Goodenow", "Maslow", "Rumberger", "Vygotsky", "Allensworth",
    "Balfanz", "Fredricks", "Google", "IBM", "Microsoft", "SPSS", "Stata",
    "Python", "R", "scikit-learn", "TensorFlow", "PyTorch",
)

#: Venue abbreviations that are not acronyms but standard journal-title
#: abbreviations in the retrieved pool. Expanded, not protected, because the
#: bibliography must spell the container title out (fixture F28: "Inf.").
_CONTAINER_ABBREVIATIONS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bInf\."), "Information"),
    (re.compile(r"\bProc\."), "Proceedings"),
    (re.compile(r"\bJ\."), "Journal"),
    (re.compile(r"\bRes\."), "Research"),
    (re.compile(r"\bSci\."), "Science"),
    (re.compile(r"\bEduc\."), "Education"),
    (re.compile(r"\bComput\."), "Computing"),
    (re.compile(r"\bTechnol\."), "Technology"),
)

_HTML_TAG_RE = re.compile(r"<[^>]+>")
_WHITESPACE_RE = re.compile(r"\s+")
_SUBTITLE_SEP_RE = re.compile(r"\s*:\s+")
_LATEX_SPECIALS = {
    "&": r"\&",
    "%": r"\%",
    "$": r"\$",
    "#": r"\#",
    "_": r"\_",
}


def default_protected_terms() -> tuple[str, ...]:
    """The shipped protected-term list, longest phrase first."""
    return tuple(sorted(_PROTECTED_TERMS, key=lambda term: (-len(term), term)))


def load_protected_terms(extra: Optional[Iterable[str]] = None) -> tuple[str, ...]:
    """Default list merged with an operator-supplied extension."""
    terms = {term for term in _PROTECTED_TERMS if term}
    for term in extra or ():
        text = str(term).strip()
        if text:
            terms.add(text)
    return tuple(sorted(terms, key=lambda term: (-len(term), term)))


def _protected_lookup(terms: Iterable[str]) -> dict[str, str]:
    return {term.lower(): term for term in terms}


#: Batch 35: a title can come encoded more than once. Dev round 107 printed
#: "participants&#39;" from "participants&amp;amp;#39;", decoded once here and
#: once in latex_escape_text. Five rounds cover every form seen; a title that
#: still changes after them is left as it stands.
_UNESCAPE_ROUNDS = 5


def unescape_fully(value: Any) -> str:
    """Decode HTML character references until the text no longer changes."""
    text = str(value or "")
    for _ in range(_UNESCAPE_ROUNDS):
        decoded = html.unescape(text)
        if decoded == text:
            break
        text = decoded
    return text


def clean_metadata_text(raw: Any) -> str:
    """Decode entities, strip markup, collapse whitespace.

    Crossref titles sometimes carry JATS/HTML fragments and HTML entities:
    "&amp;" printed literally is fixture F28. This is the one place entities
    are decoded, so no downstream caller can print them again.
    """
    text = unescape_fully(raw)
    text = _HTML_TAG_RE.sub(" ", text)
    text = text.replace("{", "").replace("}", "")
    return _WHITESPACE_RE.sub(" ", text).strip()


# ---------------------------------------------------------------------------
# Title sentence case
# ---------------------------------------------------------------------------


def _is_acronym_word(word: str) -> bool:
    """A token already in its intended casing: STEM, ChatGPT, XGBoost, UK."""
    letters = [ch for ch in word if ch.isalpha()]
    if not letters:
        return False
    if len(letters) >= 2 and all(ch.isupper() for ch in letters):
        return True
    # Any capital after the first letter ("ChatGPT", "XGBoost", "FsQCA").
    return any(ch.isupper() for ch in letters[1:])


def _capitalize_first_letter(word: str) -> str:
    match = re.search(r"[A-Za-z]", word)
    if not match:
        return word
    index = match.start()
    return word[:index] + word[index].upper() + word[index + 1:]


def _lowercase_word(word: str) -> str:
    """Lowercase a word, keeping apostrophes and quoting intact."""
    return word.lower()


def _case_token(
    token: str,
    *,
    index: int,
    capitalize: bool,
    lookup: dict[str, str],
) -> str:
    """Case one whitespace-delimited title token."""
    # Split leading/trailing punctuation so "(PISA," keeps its punctuation.
    match = re.match(r"^([^\w]*(?:[\w'’.\-]+)[^\w]*)$", token)
    core_match = re.search(r"[\w'’.\-]+", token)
    if not core_match:
        return token
    core = core_match.group(0)
    prefix = token[: core_match.start()]
    suffix = token[core_match.end():]

    canonical = lookup.get(core.lower())
    if canonical is not None:
        cased = canonical
    elif _is_acronym_word(core):
        cased = core
    elif core == "I":
        cased = "I"
    elif capitalize:
        cased = _capitalize_first_letter(core)
    else:
        cased = _lowercase_word(core)
    return prefix + cased + suffix


def sentence_case_title(
    title: str,
    protected_terms: Optional[Iterable[str]] = None,
) -> str:
    """APA sentence case with protected proper nouns and acronyms.

    Capitalizes the first word and the first word after a colon or dash;
    lowercases every other word unless it is a protected term, an acronym or a
    mixed-case name. A source Title Case title therefore becomes sentence case
    without damaging Peru, Colombia, PISA, UK, ChatGPT or MOOCs (fixture F28).
    """
    text = clean_metadata_text(title)
    if not text:
        return ""
    terms = tuple(protected_terms or default_protected_terms())
    lookup = _protected_lookup(terms)
    # Multi-word protected phrases must survive as one unit: casing the words
    # separately can never protect "Northern Ireland" as a name. The spaces
    # inside a matched phrase become a sentinel that is restored after casing.
    phrase_lookup: dict[str, str] = {}
    working = text
    for term in sorted(terms, key=lambda item: (-len(item), item)):
        if " " not in term:
            continue
        pattern = re.compile(
            r"(?<![\w])" + re.escape(term) + r"(?![\w])", re.IGNORECASE
        )
        sentinel = term.replace(" ", "\x00")
        phrase_lookup[sentinel.lower()] = term
        working = pattern.sub(lambda match, s=sentinel: s, working)
    tokens = working.split(" ")
    out: list[str] = []
    capitalize_next = True
    for index, token in enumerate(tokens):
        if not token:
            continue
        if "\x00" in token:
            cased = phrase_lookup.get(token.lower(), token.replace("\x00", " "))
        else:
            cased = _case_token(
                token,
                index=index,
                capitalize=capitalize_next,
                lookup=lookup,
            )
        out.append(cased)
        # APA: capitalize the first word after a colon or an em/en dash.
        stripped = token.rstrip()
        capitalize_next = False
        if stripped.endswith((":", "\u2014", "\u2013")) and not stripped.endswith("::"):
            capitalize_next = True
    return " ".join(out)


def clean_container_title(raw: Any) -> str:
    """A journal/venue name without its subtitle or abbreviation noise.

    "Education and Information Technologies : Official Journal of the IFIP
    technical committee on Education" becomes "Education and Information
    Technologies"; "Inf." becomes "Information".
    """
    text = clean_metadata_text(raw)
    if not text:
        return ""
    first = _SUBTITLE_SEP_RE.split(text, maxsplit=1)[0].strip()
    if not first:
        first = text
    for pattern, replacement in _CONTAINER_ABBREVIATIONS:
        first = pattern.sub(replacement, first)
    first = _WHITESPACE_RE.sub(" ", first).strip()
    return first


# ---------------------------------------------------------------------------
# LaTeX field rendering
# ---------------------------------------------------------------------------


def latex_escape_text(value: str) -> str:
    """Escape a prose field exactly once. Braces are removed first: metadata
    never carries TeX structure, and a stray brace breaks the entry."""
    text = unescape_fully(value)
    text = text.replace("{", "").replace("}", "")
    for char, escaped in _LATEX_SPECIALS.items():
        text = text.replace(char, escaped)
    return text


def protect_proper_nouns(
    text: str, protected_terms: Optional[Iterable[str]] = None
) -> str:
    """Brace-protect proper nouns and acronyms in a LaTeX title field.

    biblatex-apa applies its sentence-case pass at typeset time and lowercases
    every word that is not brace-protected; that is why the fixture PDF prints
    "in peru", "pisa" and "chatgpt" while references.bib capitalizes them
    (fixture F28). Wrapping the canonical spelling in braces tells the case
    transformation to leave it alone; the braces are not printed.
    """
    terms = [
        term
        for term in (protected_terms or default_protected_terms())
        if len(term) >= 2 and not term.isdigit()
    ]
    result = text
    for term in sorted(terms, key=lambda item: (-len(item), item)):
        escaped = latex_escape_text(term)
        pattern = re.compile(
            r"(?<![A-Za-z0-9{])" + re.escape(escaped) + r"(?![A-Za-z0-9}])"
        )
        result = pattern.sub(lambda match: "{" + match.group(0) + "}", result)
    return result


def _escape_doi_field(value: str) -> str:
    r"""DOIs and URLs are emitted verbatim.

    The Phase 1c compile pass escaped the underscore inside the Torsney DOI
    (https://doi.org/10.33009/fsop_jpss137190), which makes the hyperlink a
    dead URL (fixture F4). A DOI is an identifier, not prose.
    """
    return str(value or "").strip()


#: A one-letter lower-case initial WITH its dot ("t."). The fix trial
#: (2026-11-10): the dot was unescaped, so any two-letter lower-case token
#: matched as "letter + any character" and a family-name particle became an
#: initial ("de Matos, Margarida Gaspar" -> "D. Matos, ..."; round 2's
#: psy_hsls printed "D. Matos, M. G." and was blocked for a one-letter family
#: name). Only a real initial is uppercased now; "de", "la", "el", "al" stay.
_LOWER_INITIAL_RE = re.compile(r"(?<![A-Za-z0-9.])([a-z])\.(?=\s|$)")


def _uppercase_name_initials(name: str) -> str:
    """Uppercase one-letter given-name initials ("Khatun, t. Rokeya")."""
    match = _LOWER_INITIAL_RE.search(str(name or ""))
    if match is None:
        return str(name)
    return _LOWER_INITIAL_RE.sub(lambda m: m.group(1).upper() + ".", str(name))


# ---------------------------------------------------------------------------
# Round nine (2026-11-09, N10 Part 4): fields the LaTeX setup cannot typeset
# ---------------------------------------------------------------------------
#: Identifier fields are emitted byte-verbatim: never transliterated or dropped.
_BIB_IDENTIFIER_FIELDS = frozenset({"doi", "url", "eprint", "urldate", "isbn"})
#: Fields that carry the entry's identity; an untypesettable value makes the
#: entry incomplete for the completeness gate instead of being edited.
_BIB_IDENTITY_TEXT_FIELDS = frozenset({"title", "author", "year"})

_BIB_LINE_FIELD_RE = re.compile(
    r"^(?P<lead>\s*)(?P<name>[A-Za-z][A-Za-z0-9_-]*)(?P<eq>\s*=\s*)"
    r"\{(?P<value>.*)\}(?P<comma>,?)\s*$"
)
_BIB_AUTHOR_AND_RE = re.compile(r"\s+and\s+", re.IGNORECASE)


def latex_untypesettable_chars(value: Any) -> list[str]:
    """Characters in a bibliography field the paper's pdflatex setup cannot set.

    The run's template compiles with pdflatex and biblatex-apa: ASCII and Latin-
    script letters typeset; members of other scripts and non-ASCII decimal
    digits do not (a combining mark is stripped by the existing pass, and
    ordinary punctuation/symbols are left to that pass as well).
    Round 1: psy_els's Arabic journal field was the 44 "Unicode character ...
    not set up for use with LaTeX" errors. Returns the distinct characters in
    source order.
    """
    import unicodedata

    bad: list[str] = []
    for char in str(value or ""):
        if ord(char) < 128:
            continue
        category = unicodedata.category(char)
        if category[0] == "L" and unicodedata.name(char, "").startswith("LATIN"):
            continue
        if category[0] != "L" and category != "Nd":
            continue
        if char not in bad:
            bad.append(char)
    return bad


def ascii_transliteration(value: Any) -> Optional[str]:
    """An ASCII form of a field value, or None when no full transliteration exists.

    Compatibility decomposition maps what it can to ASCII (a circled digit to
    its number, a Latin accent to its base letter) and drops combining marks; a
    character with no ASCII decomposition (an Arabic letter) leaves the value
    untransliterable, so the caller removes the field instead.
    """
    import unicodedata

    out: list[str] = []
    for char in unicodedata.normalize("NFKD", str(value or "")):
        if unicodedata.combining(char):
            continue
        if ord(char) < 128:
            out.append(char)
            continue
        return None
    text = "".join(out).strip()
    return text or None


#: The fix trial (2026-11-15): typographic characters the paper's pdflatex
#: setup refuses that have an exact typewriter spelling. Dev round 102's
#: x1mtheff_itr was a finished paper blocked at release by one LaTeX error,
#: "Unicode character (U+2032) not set up for use with LaTeX": a reference the
#: run had fetched spelled "university's" with a prime in its title. A prime
#: and a Unicode space are punctuation, so neither the letter rule below nor
#: the completeness gate looks at them, and the template declares neither.
#: Measured on this host's pdflatex under the template's own preamble: every
#: character of this table and every Unicode space but the no-break space is
#: refused, the curly quotes and the dashes are set. The keys are built from
#: their code points: no character of this table stands in the source.
_BIB_TYPEWRITER_SPELLINGS: dict[str, str] = {
    chr(code): spelling
    for code, spelling in (
        (0x2032, "'"),       # prime
        (0x2033, "''"),      # double prime
        (0x2034, "'''"),     # triple prime
        (0x2057, "''''"),    # quadruple prime
        (0x2035, "`"),       # reversed prime
        (0x2036, "``"),      # reversed double prime
        (0x2037, "```"),     # reversed triple prime
        (0x201B, "`"),       # single high-reversed-9 quotation mark
        (0x201F, "``"),      # double high-reversed-9 quotation mark
        (0x2212, "-"),       # minus sign
        # A Windows-1252 quotation mark or dash that was read as Latin-1
        # arrives as a C1 control character: "university" + U+0092 + "s".
        (0x0091, "`"),       # left single quotation mark
        (0x0092, "'"),       # right single quotation mark, the apostrophe
        (0x0093, "``"),      # left double quotation mark
        (0x0094, "''"),      # right double quotation mark
        (0x0096, "--"),      # en dash
        (0x0097, "---"),     # em dash
    )
}
#: Characters str.splitlines takes for the end of a line, other than the line
#: feed and the carriage return: a vertical tab, a form feed, three ASCII
#: separators and the next-line control. Inside a field value each is spelled
#: as a space, like the line and paragraph separators (categories Zl and Zp).
_BIB_LINE_BREAKS = "".join(chr(code) for code in (0x0B, 0x0C, 0x1C, 0x1D, 0x1E, 0x85))
#: The no-break space and the soft hyphen: pdflatex sets both; left alone.
_BIB_SET_BY_PDFLATEX = (chr(0x00A0), chr(0x00AD))
#: The three line endings a bibliography file can have.
_BIB_LINE_END_RE = re.compile("(" + chr(13) + chr(10) + "|" + chr(10) + "|" + chr(13) + ")")
#: A howpublished value that holds a link is kept byte for byte, like a url.
_BIB_LINK_RE = re.compile(r"://|www\.|\\url|\\href|\\path", re.IGNORECASE)


def typewriter_spelling(value: Any) -> tuple[str, list[str]]:
    """Spell the typographic characters pdflatex refuses the typewriter's way.

    A prime becomes an apostrophe, a reversed prime a grave accent, the minus
    sign a hyphen, and a Unicode space (a thin space, a narrow no-break space,
    an ideographic space, a line or paragraph separator, a form feed) an
    ordinary space. An invisible format character (category Cf: a word joiner,
    a direction mark, an invisible operator) and a control character (category
    Cc) are spelled as nothing; six control characters that are a
    Windows-1252 quotation mark or dash read as Latin-1 are spelled as that
    mark. Left alone: the tab, the no-break space and the soft hyphen, which
    pdflatex sets, and the zero-width characters the escape pass already
    removes (src.latex_repair._COMBINING_MARK_RE), so that what that pass did
    before is unchanged. Returns the text and the distinct characters
    replaced, in source order.
    """
    import unicodedata

    from src.latex_repair import _COMBINING_MARK_RE

    out: list[str] = []
    replaced: list[str] = []
    for char in str(value or ""):
        code = ord(char)
        spelling: Optional[str]
        if char in _BIB_LINE_BREAKS:
            spelling = " "
        elif char in _BIB_TYPEWRITER_SPELLINGS:
            spelling = _BIB_TYPEWRITER_SPELLINGS[char]
        elif code in (0x09, 0x0A, 0x0D) or 0x20 <= code < 0x7F or char in _BIB_SET_BY_PDFLATEX:
            spelling = None
        elif _COMBINING_MARK_RE.fullmatch(char):
            spelling = None
        else:
            category = unicodedata.category(char)
            if category in ("Zs", "Zl", "Zp"):
                spelling = " "
            elif category in ("Cf", "Cc"):
                spelling = ""
            else:
                spelling = None
        if spelling is None:
            out.append(char)
            continue
        out.append(spelling)
        if char not in replaced:
            replaced.append(char)
    return "".join(out), replaced


def sanitise_bib_unicode_fields(bib_text: str) -> tuple[str, list[dict[str, Any]]]:
    """Edit bibliography fields pdflatex cannot typeset, before the compile.

    A non-identifier field value with a character the template cannot typeset is
    replaced by its ASCII transliteration when one exists, and otherwise removed
    from the entry; DOI/URL-style identifiers are never touched. Title, author
    and year are left for the completeness gate, which then counts the entry as
    incomplete so its citations leave by the WP2 sentence rule. Every edit is
    returned for the run's records.

    The fix trial (2026-11-15): before that, in every field but an identifier,
    a file, a doi-url or a howpublished that holds a link (the fields the
    escape pass keeps byte for byte, src.latex_repair._BIB_URL_FIELDS), title,
    author and year included, a typographic character with an exact
    typewriter spelling is spelled that way (typewriter_spelling); the edit is
    recorded like the others. The text is read line by line at line feeds and
    carriage returns only, and every line keeps its own ending, so that a
    field whose value holds another line-ending character (a line separator, a
    form feed) is still one field and is respelled, and a text with nothing to
    do comes back byte for byte. With str.splitlines such a value was cut in
    two and no rule read it.
    """
    from src.latex_repair import _BIB_URL_FIELDS

    verbatim = _BIB_IDENTIFIER_FIELDS | (_BIB_URL_FIELDS - {"howpublished"})
    pieces = _BIB_LINE_END_RE.split(str(bib_text or ""))
    lines, endings = pieces[0::2], pieces[1::2] + [""]
    edits: list[dict[str, Any]] = []
    entry_key = ""
    out: list[str] = []
    for line, ending in zip(lines, endings):
        entry_match = re.match(r"^\s*@\w+\{\s*([^,\s]+)\s*,", line)
        if entry_match:
            entry_key = entry_match.group(1)
            out.append(line + ending)
            continue
        field_match = _BIB_LINE_FIELD_RE.match(line)
        if field_match is None or not entry_key:
            out.append(line + ending)
            continue
        name = field_match.group("name").lower()
        value = field_match.group("value")
        linked = name == "howpublished" and _BIB_LINK_RE.search(value) is not None
        if name not in verbatim and not linked:
            spelled, swapped = typewriter_spelling(value)
            if swapped:
                edits.append(
                    {
                        "key": entry_key,
                        "field": name,
                        "action": "typographic character(s) given their typewriter spelling",
                        "detail": ", ".join(
                            "U+" + format(ord(char), "04X") for char in swapped[:8]
                        ),
                    }
                )
                value = spelled
                line = (
                    field_match.group("lead")
                    + field_match.group("name")
                    + field_match.group("eq")
                    + "{" + value + "}"
                    + field_match.group("comma")
                )
        bad = latex_untypesettable_chars(value)
        if (
            not bad
            or name in _BIB_IDENTIFIER_FIELDS
            or name in _BIB_IDENTITY_TEXT_FIELDS
        ):
            out.append(line + ending)
            continue
        detail = ", ".join("U+" + format(ord(char), "04X") for char in bad[:8])
        replacement = ascii_transliteration(value)
        if replacement is not None:
            edits.append(
                {
                    "key": entry_key,
                    "field": name,
                    "action": "replaced by ASCII transliteration",
                    "detail": detail,
                }
            )
            out.append(
                field_match.group("lead")
                + field_match.group("name")
                + field_match.group("eq")
                + "{" + replacement + "}"
                + field_match.group("comma")
                + ending
            )
        else:
            edits.append(
                {
                    "key": entry_key,
                    "field": name,
                    "action": "removed (no ASCII transliteration)",
                    "detail": detail,
                }
            )
    return "".join(out), edits


_GROUP_AUTHOR_RE = re.compile(r"\{[^{}]*\}")


def _split_author_names(value: Any) -> list[str]:
    """Split an author field on " and " outside braces.

    Round ten (2026-11-09, N11 Part 3): a braced group author may contain the
    word And inside its name ("Korean Association For Learner-Centered
    Curriculum And Instruction"). BibTeX only splits an author field on and at
    brace depth 0, so these readers must too; otherwise the group name's own
    And looks like a joiner.
    """
    text = str(value or "")
    groups: list[str] = []
    marker = chr(0)

    def protect(match: Any) -> str:
        groups.append(match.group(0))
        return marker + str(len(groups) - 1) + marker

    protected = _GROUP_AUTHOR_RE.sub(protect, text)
    parts = _BIB_AUTHOR_AND_RE.split(protected)
    return [
        re.sub(
            marker + r"(\d+)" + marker,
            lambda found: groups[int(found.group(1))],
            part,
        ).strip()
        for part in parts
    ]


def author_family_problem(value: Any) -> str:
    """Why a BibTeX author field cannot identify a person, or empty.

    Round nine (N10 Part 4 item 2): an empty author name, or a family name of a
    single letter, is not a checkable author; the entry counts as incomplete for
    the completeness gate. Round ten (N11 Part 3): a fully braced name is one
    group author, not a person, so its family-name shape is not a person check.
    """
    text = str(value or "").strip()
    if not text:
        return "empty author list"
    for raw in _split_author_names(text):
        name = raw.strip().strip(",").strip()
        if not name:
            return "an empty author name"
        if name.startswith("{") and name.endswith("}") and len(name) > 2:
            continue
        if "," in name:
            family = name.split(",", 1)[0].strip()
        else:
            # BibTeX reads a comma-less name as "First ... Last": the family
            # name is the LAST token. A one-letter last token is the same
            # single-letter-family defect in a different shape (round 1
            # psy_els: "Morales-GarcíaA. Wilter C." printed "C., M.-G. W.").
            tokens = name.split()
            family = tokens[-1] if tokens else ""
        if not family:
            return "an empty family name"
        letters = "".join(char for char in family if char.isalpha())
        if len(letters) <= 1:
            return "a single-letter family name"
    return ""


def _escape_author_field(author_field: str) -> str:
    """Escape an author field once, keeping a group author's braces.

    latex_escape_text removes braces (in prose fields braces are TeX structure,
    never metadata). A fully braced group author needs its braces at the BibTeX
    level to stay one author, so only a whole braced name keeps them.
    """
    escaped: list[str] = []
    for part in _split_author_names(author_field):
        name = part.strip()
        if not name:
            continue
        if name.startswith("{") and name.endswith("}") and len(name) > 2:
            escaped.append("{" + latex_escape_text(name[1:-1].strip()) + "}")
        else:
            escaped.append(latex_escape_text(name))
    return " and ".join(escaped)


def format_author_list(authors: Iterable[str]) -> str:
    """BibTeX author field: canonical "Family, Given" names joined by " and ".

    Phase 1d joined raw metadata strings with " and ", which only works when a
    family name happens to be the final token. H11's two production entries
    show the two failure classes: a two-initial family name ("Laxmi G. C.")
    and affiliation tokens inside the author list. The normalization in
    src.reference_resolver refuses both and rewrites the rest canonically; an
    entry whose whole author list is refused returns "" and is handled by the
    caller (replaced from Crossref/OpenAlex or dropped).
    """
    # Round ten (2026-11-09, N11 Part 3): a fully braced name is already one
    # group author ({Name}); keep it as it is instead of normalising it as a
    # person. It goes first, so the " and " joins never sit between a name that
    # ends in And and the name after it.
    raw = [str(name or "").strip() for name in authors]
    groups = [
        "{" + name[1:-1].strip() + "}"
        for name in raw
        if len(name) > 2 and name.startswith("{") and name.endswith("}")
    ]
    people = [
        name for name in raw
        if name and not (len(name) > 2 and name.startswith("{") and name.endswith("}"))
    ]
    names, _rejected = normalize_author_list(people)
    # Round nine (N10 Part 4 item 2): never write an empty name.
    names = [name for name in names if str(name or "").strip()]
    if not names and not groups:
        return ""
    # Phase 1i round 2 (paired placeholder_text): a source record carried a
    # lower-case given-name initial ("Khatun, t. Rokeya"), which the reader-
    # visible placeholder check correctly reports as a misparsed author name.
    # Initials are uppercase in APA/BibTeX; this fixes the producer, not the
    # check, and leaves particles and full given names untouched.
    names = [_uppercase_name_initials(name) for name in names]
    # Round nine (N10 Part 4 item 2): a corporate name that ends in "And" (a
    # Crossref organisation inverted as a person) must not be joined to the next
    # author: "Kim, Dong-Ryool and Instruction, ... And and Yang, ..." is the
    # "and and" shape biber skips. Put such a name last, where no joiner follows
    # it, so the field never contains " and and ".
    ordered: list[str] = []
    for name in names:
        if ordered and re.search(r"(?i)(?:^|\s)and$", str(ordered[-1]).strip()):
            ordered.insert(len(ordered) - 1, name)
        else:
            ordered.append(name)
    return " and ".join(groups + ordered)


def _format_page_range(raw: Any) -> str:
    text = clean_metadata_text(raw)
    if not text:
        return ""
    # Crossref page ranges may use a single hyphen; APA wants an en dash.
    match = re.fullmatch(r"(\d+)\s*[-–]\s*(\d+)", text)
    if match:
        return match.group(1) + "--" + match.group(2)
    return text


# ---------------------------------------------------------------------------
# The record
# ---------------------------------------------------------------------------

_ENTRY_TYPE_MAP = {
    "journal-article": "article",
    "proceedings-article": "inproceedings",
    "book": "book",
    "monograph": "book",
    "edited-book": "book",
    "reference-book": "book",
    "book-chapter": "incollection",
    "book-section": "incollection",
    "book-part": "incollection",
    "report": "techreport",
    "posted-content": "misc",
    "dissertation": "phdthesis",
    "dataset": "misc",
    "peer-review": "misc",
    "standard": "misc",
}

#: Fields whose absence from the metadata source is reported, not invented.
_REPORTABLE_FIELDS = (
    "authors",
    "year",
    "title",
    "container_title",
    "volume",
    "issue",
    "pages_or_article_number",
)


@dataclass
class BibliographyRecord:
    """One reference list entry, with the fields its source could confirm."""

    key: str
    entry_type: str = "misc"
    title: str = ""
    authors: tuple[str, ...] = ()
    year: Optional[int] = None
    container_title: str = ""
    volume: str = ""
    issue: str = ""
    pages: str = ""
    article_number: str = ""
    doi: str = ""
    url: str = ""
    publisher: str = ""
    isbn: str = ""
    note: str = ""
    edition: str = ""
    #: Fields the metadata source could not confirm. Reported, never filled.
    unverified_fields: tuple[str, ...] = ()
    #: True when the whole record came from the .bib entry (no source record).
    metadata_unverified: bool = False
    #: Where the author list came from (H11: never guessed, never an
    #: affiliation). "crossref_family_given", "openalex_authorship_display_names"
    #: or "" when the entry's own .bib values were used.
    author_source: str = ""
    #: Raw author values that were refused (affiliation tokens, placeholders).
    removed_author_tokens: tuple[str, ...] = ()
    source: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "entry_type": self.entry_type,
            "title": self.title,
            "authors": list(self.authors),
            "year": self.year,
            "container_title": self.container_title,
            "volume": self.volume,
            "issue": self.issue,
            "pages": self.pages,
            "article_number": self.article_number,
            "doi": self.doi,
            "url": self.url,
            "publisher": self.publisher,
            "isbn": self.isbn,
            "note": self.note,
            "unverified_fields": list(self.unverified_fields),
            "metadata_unverified": self.metadata_unverified,
            "author_source": self.author_source,
            "removed_author_tokens": list(self.removed_author_tokens),
            "source": self.source,
        }

    def bibtex(self, *, mark_unverified: bool = True) -> str:
        """Render this record as one BibTeX entry.

        Fields are emitted only when the source supplied them. DOI/URL values
        are byte-verbatim; text fields are escaped once. Unverified fields are
        marked in a comment above the entry so a reader can see what the
        source did not confirm.
        """
        lines: list[str] = []
        unverified = list(self.unverified_fields)
        if self.removed_author_tokens and not self.metadata_unverified:
            unverified = unverified + [
                "author list (" + str(len(self.removed_author_tokens))
                + " non-person token(s) removed)"
            ]
        if self.metadata_unverified:
            unverified = ["all fields (no metadata source record)"] + [
                item for item in unverified
                if item != "all fields (no metadata source record)"
            ]
        if mark_unverified and unverified:
            lines.append("% UNVERIFIED (" + self.key + "): " + ", ".join(unverified))
        entry_type = self.entry_type
        lines.append("@" + entry_type + "{" + self.key + ",")
        author_field = format_author_list(self.authors)
        if author_field:
            lines.append("  author    = {" + _escape_author_field(author_field) + "},")
        if self.title:
            title_text = protect_proper_nouns(latex_escape_text(self.title))
            lines.append("  title     = {" + title_text + "},")
        if self.year:
            lines.append("  year      = {" + str(self.year) + "},")
        container_field = ""
        if entry_type == "article":
            container_field = "journal"
        elif entry_type in ("inproceedings", "incollection"):
            container_field = "booktitle"
        elif entry_type == "techreport":
            container_field = "institution"
        if container_field and self.container_title:
            lines.append(
                "  " + container_field + " = {"
                + latex_escape_text(self.container_title) + "},"
            )
        if self.volume:
            lines.append("  volume    = {" + latex_escape_text(self.volume) + "},")
        if self.issue:
            lines.append("  number    = {" + latex_escape_text(self.issue) + "},")
        if self.pages:
            lines.append("  pages     = {" + self.pages + "},")
        elif self.article_number:
            # biblatex-apa renders eid as "Article <n>" (APA 7 article number).
            lines.append("  eid       = {" + latex_escape_text(self.article_number) + "},")
        note = self.note
        if not note and not container_field and self.container_title:
            note = self.container_title
        if note:
            lines.append("  note      = {" + latex_escape_text(note) + "},")
        if self.edition:
            lines.append("  edition   = {" + latex_escape_text(self.edition) + "},")
        if self.publisher:
            lines.append("  publisher = {" + latex_escape_text(self.publisher) + "},")
        if self.isbn:
            lines.append("  isbn      = {" + latex_escape_text(self.isbn) + "},")
        if self.doi:
            lines.append("  doi       = {" + _escape_doi_field(self.doi) + "},")
        elif self.url:
            lines.append("  url       = {" + _escape_doi_field(self.url) + "},")
        lines.append("}")
        return "\n".join(lines)


def _crossref_year(message: dict[str, Any]) -> Optional[int]:
    for field_name in (
        "published-print",
        "published-online",
        "issued",
        "published",
        "created",
    ):
        block = message.get(field_name)
        if not isinstance(block, dict):
            continue
        parts = block.get("date-parts") or []
        if parts and isinstance(parts[0], list) and parts[0]:
            try:
                return int(parts[0][0])
            except (TypeError, ValueError):
                continue
    return None


#: BibTeX name suffixes that belong in the SECOND comma part ("von Last,
#: Jr, First").  Round-3 arbitration (Lead): this is the ONE canonical suffix
#: position for every safety net, because biber/biblatex read a three-part name
#: as von Last, Jr, First -- "Engelhard, George, Jr." would print "Engelhard,
#: J." while "Engelhard, Jr., George" prints "Engelhard, G., Jr.".
_NAME_SUFFIX_TOKENS = (
    "jr", "jr.", "sr", "sr.", "ii", "iii", "iv", "v", "vi",
)
#: A single-letter initial with period (e.g. "R.", "M.", "V.") — never a
#: generational suffix (Roman numeral "V" carries no period). Some Crossref
#: publishers (e.g. Serbian CEON/CEES journals) place a patronymic middle
#: initial in the Crossref ``suffix`` field; folding it into the given name
#: prevents biber from printing ``Vulović, N., R.``.
_SINGLE_INITIAL_PERIOD_RE = re.compile(r"^[A-Za-z]\.$")


def canonical_bibtex_author_name(name: str) -> str:
    """The ONE canonical BibTeX author name: "von Last, Jr, First".

    Accepts the shapes the reference pipeline produces or receives:
      "Family, Given"              -> unchanged
      "Family, Given, Suffix"      -> "Family, Suffix, Given"
      "Family, Given,, Suffix"     -> "Family, Suffix, Given"  (round-3 bug)
      "Family, Suffix, Given"      -> unchanged (already canonical)
      "Family, Given, R."          -> "Family, Given R." (non-suffix middle initial)
      "Family, R., Given"          -> "Family, Given R." (misfiled initial in suffix slot)
      "Family"                     -> unchanged
    An empty comma part is never emitted (biber rejects the whole entry:
    "Name ... has too many commas, skipping entry", which drops the entry from
    paper.bbl and leaves the citation undefined).  Lossless: no token is
    invented or dropped (aside from empty comma parts).
    """
    parts = [part.strip() for part in str(name or "").split(",")]
    cleaned = [part for part in parts if part]
    if not cleaned:
        return ""
    if len(cleaned) == 1:
        return cleaned[0]
    if len(cleaned) == 2:
        return cleaned[0] + ", " + cleaned[1]
    if cleaned[1].lower() in _NAME_SUFFIX_TOKENS:
        # already "Last, Suffix, First"
        return cleaned[0] + ", " + cleaned[1] + ", " + " ".join(cleaned[2:])
    if cleaned[-1].lower() in _NAME_SUFFIX_TOKENS:
        # "Last, Given, Suffix" (including the empty-comma variant): the final
        # piece is a generational suffix; move it to the second part.
        return cleaned[0] + ", " + cleaned[-1] + ", " + " ".join(cleaned[1:-1])
    # Neither part 1 nor the final part is a generational suffix (e.g. a
    # patronymic middle initial "R."/"M."/"V." emitted in Crossref's suffix
    # field or previously placed in the second comma slot). Keep all post-family
    # parts in the single First field so biber never renders ", N., R.".
    if (
        len(cleaned) == 3
        and _SINGLE_INITIAL_PERIOD_RE.fullmatch(cleaned[1])
        and not _SINGLE_INITIAL_PERIOD_RE.fullmatch(cleaned[2])
    ):
        return cleaned[0] + ", " + cleaned[2] + " " + cleaned[1]
    return cleaned[0] + ", " + " ".join(cleaned[1:])


def _crossref_authors(
    message: dict[str, Any],
    *,
    key: str = "",
    log: Optional[Any] = None,
) -> tuple[str, ...]:
    """Canonical authors from a Crossref record: persons, or group authors.

    Crossref carries family and given as separate fields, so the authoritative
    order is known; the Phase 1f H11 fix is to emit that order instead of the
    ambiguous "Given Family" join. A Crossref author with a name but no
    family/given is an organisation.

    Round nine (N10 Part 4 item 2): an organisation is not a person; when the
    record also names at least one person, the organisation is omitted (it used
    to be inverted into a person name, and the join produced the " and and "
    shape biber skipped: round-1 x4college's two unresolved references).

    Round ten (2026-11-09, N11 Part 3): when organisations are a record's only
    authors, each is kept as ONE braced group author ({Name}) instead of being
    dropped; a group-authored work keeps its author and its citations, and the
    braces keep any And inside the name out of the " and " joins. Every omitted
    organisation is logged with the entry's key and its name.
    """
    people: list[str] = []
    organisations: list[str] = []
    for item in message.get("author") or []:
        if not isinstance(item, dict):
            continue
        # Strip trailing/duplicate separators: Crossref occasionally carries
        # "George," in the given field.  Appending ", Jr." produced
        # "Engelhard, George,, Jr.", which biber rejects ("Name ... has too
        # many commas, skipping entry"): the entry is silently absent from
        # paper.bbl, so the released paper prints "?" for that citation
        # (round-3 psy_hsls / x1mtheff_itr / ho_pred unresolved_reference).
        family = clean_metadata_text(item.get("family")).strip().strip(",").strip()
        given = clean_metadata_text(item.get("given")).strip().strip(",").strip()
        suffix = clean_metadata_text(item.get("suffix")).strip().strip(",").strip()
        name = clean_metadata_text(item.get("name")).strip().strip(",").strip()
        # Publishers such as CEON/CEES store patronymic middle initials ("R.",
        # "M.", "V.") in Crossref's suffix field. Fold a single-letter initial
        # into given names so biblatex prints "Family, G. M." instead of
        # "Family, G., M." (which triggers placeholder_text).
        if suffix and _SINGLE_INITIAL_PERIOD_RE.fullmatch(suffix):
            given = (given + " " + suffix).strip()
            suffix = ""
        if family:
            base = normalize_person_name((given + " " + family).strip())
            if base:
                # ONE canonical form for every producer/safety net (Lead
                # round-3 arbitration): "von Last, Jr, First".
                people.append(
                    canonical_bibtex_author_name(
                        base + (", " + suffix if suffix else "")
                    )
                )
            continue
        organisation = name.strip().strip("{}").strip()
        if organisation and organisation not in organisations:
            organisations.append(organisation)
    if people:
        for organisation in organisations:
            if callable(log):
                log(
                    "Bibliography: omitted Crossref organisation author "
                    + repr(organisation) + " for entry " + repr(str(key))
                    + " (an organisation is not a person; the entry keeps its "
                    "person authors)"
                )
        return tuple(people)
    # Organisations only: each one braced group author, so BibTeX reads one
    # name and its own And cannot start a new author.
    return tuple("{" + organisation + "}" for organisation in organisations)


def record_from_crossref(
    key: str,
    message: dict[str, Any],
    *,
    protected_terms: Optional[Iterable[str]] = None,
    log: Optional[Any] = None,
) -> BibliographyRecord:
    """One bibliography record from a Crossref message. Never invents."""
    title = ""
    titles = message.get("title") or []
    if titles:
        title = sentence_case_title(str(titles[0]), protected_terms)
    container = ""
    containers = message.get("container-title") or []
    if containers:
        container = clean_container_title(str(containers[0]))
    authors = _crossref_authors(message, key=key, log=log)
    year = _crossref_year(message)
    volume = cleanup_field(message.get("volume"))
    issue = cleanup_field(message.get("issue"))
    pages = _format_page_range(message.get("page"))
    article_number = cleanup_field(message.get("article-number"))
    doi = normalize_doi(message.get("DOI"))
    publisher = cleanup_field(message.get("publisher"))
    isbn = ""
    for raw in message.get("ISBN") or []:
        normalized = normalize_isbn(raw)
        if normalized:
            isbn = normalized
            break
    raw_type = str(message.get("type") or "").strip().lower()
    entry_type = _ENTRY_TYPE_MAP.get(raw_type, "misc")
    if entry_type in ("article", "inproceedings") and not container:
        entry_type = "misc"
    note = ""
    if raw_type == "posted-content":
        note = "Preprint"
    elif entry_type in ("book", "misc") and publisher:
        note = ""
    container_value = container

    missing: list[str] = []
    if not authors:
        missing.append("authors")
    if year is None:
        missing.append("year")
    if not title:
        missing.append("title")
    if not container_value and entry_type in ("article", "inproceedings", "techreport"):
        missing.append("container_title")
    if not volume and entry_type not in ("book", "misc", "techreport"):
        missing.append("volume")
    if not issue and entry_type not in ("book", "misc", "techreport"):
        missing.append("issue")
    if not pages and not article_number and entry_type not in ("book", "misc", "techreport"):
        missing.append("pages_or_article_number")
    return BibliographyRecord(
        key=key,
        entry_type=entry_type,
        title=title,
        authors=authors,
        year=year,
        container_title=container_value,
        volume=volume,
        issue=issue,
        pages=pages,
        article_number=article_number,
        doi=doi,
        url=cleanup_field(message.get("URL")),
        publisher=publisher,
        isbn=isbn,
        note=note,
        unverified_fields=tuple(missing),
        metadata_unverified=False,
        author_source="crossref_family_given",
        source="crossref",
    )


def cleanup_field(raw: Any) -> str:
    """Printable text for one metadata field; empty when absent."""
    if raw is None:
        return ""
    if isinstance(raw, list):
        return str(raw[0]).strip() if raw else ""
    if isinstance(raw, dict):
        return ""
    return clean_metadata_text(raw)


def record_from_reference(
    reference: Reference,
    *,
    protected_terms: Optional[Iterable[str]] = None,
) -> BibliographyRecord:
    """Fallback record from the .bib entry itself.

    Used only when the metadata source has no record: the entry's own fields
    are real data the Writer was given, so keeping them is not fabricating.
    The record is marked unverified because no source confirmed it.
    """
    raw = reference.raw or {}
    title = sentence_case_title(reference.title, protected_terms)
    container = clean_container_title(
        raw.get("journal") or raw.get("booktitle") or ""
    )
    entry_type = (reference.entry_type or "").lower() or "misc"
    if entry_type not in ("article", "inproceedings", "incollection", "book",
                          "techreport", "misc", "phdthesis"):
        entry_type = "misc"
    note = clean_metadata_text(raw.get("note") or "")
    publisher = clean_metadata_text(raw.get("publisher") or "")
    url = str(reference.url or "").strip()
    normalized_authors, removed_author_tokens = normalize_author_list(
        [clean_metadata_text(a) for a in reference.authors if a]
    )
    return BibliographyRecord(
        key=reference.key,
        entry_type=entry_type,
        title=title,
        authors=tuple(normalized_authors),
        removed_author_tokens=tuple(removed_author_tokens),
        year=reference.year,
        container_title=container,
        volume=clean_metadata_text(raw.get("volume") or ""),
        issue=clean_metadata_text(raw.get("number") or raw.get("issue") or ""),
        pages=clean_metadata_text(raw.get("pages") or ""),
        doi=normalize_doi(reference.doi),
        url=url,
        publisher=publisher,
        isbn=normalize_isbn(reference.isbn),
        note=note,
        metadata_unverified=True,
        source="bibtex",
    )


# ---------------------------------------------------------------------------
# Building
# ---------------------------------------------------------------------------


def _as_record(entry: Any, protected_terms: Optional[Iterable[str]]) -> Optional[BibliographyRecord]:
    if isinstance(entry, BibliographyRecord):
        return entry
    if isinstance(entry, Reference):
        return record_from_reference(entry, protected_terms=protected_terms)
    if isinstance(entry, dict):
        nested = entry.get("crossref") or entry.get("crossref_message")
        key = str(entry.get("key") or entry.get("bibtex_key") or "").strip()
        if nested and key:
            return record_from_crossref(key, nested, protected_terms=protected_terms)
        if not key:
            return None
        return BibliographyRecord(
            key=key,
            entry_type=str(entry.get("entry_type") or "misc"),
            title=sentence_case_title(
                str(entry.get("title") or ""), protected_terms
            ),
            authors=tuple(
                normalize_author_list(
                    [str(a) for a in (entry.get("authors") or ()) if str(a).strip()]
                )[0]
            ),
            year=entry.get("year") if isinstance(entry.get("year"), int) else None,
            container_title=clean_container_title(
                entry.get("container_title")
                or entry.get("journal")
                or entry.get("booktitle")
                or ""
            ),
            volume=str(entry.get("volume") or ""),
            issue=str(entry.get("issue") or ""),
            pages=str(entry.get("pages") or ""),
            article_number=str(entry.get("article_number") or ""),
            doi=normalize_doi(entry.get("doi")),
            url=str(entry.get("url") or ""),
            publisher=str(entry.get("publisher") or ""),
            isbn=normalize_isbn(entry.get("isbn")),
            note=str(entry.get("note") or ""),
            unverified_fields=tuple(entry.get("unverified_fields") or ()),
            metadata_unverified=bool(entry.get("metadata_unverified")),
            source=str(entry.get("source") or ""),
        )
    return None


def build_bibliography(
    entries: Iterable[Any],
    *,
    protected_terms: Optional[Iterable[str]] = None,
    mark_unverified: bool = True,
) -> str:
    """Render a full references.bib from metadata records.

    Accepts BibliographyRecord, Reference, or normalized dict entries (and
    dicts carrying a nested "crossref" message). Entries are rendered in the
    caller's order; duplicate keys keep the first. A missing field is omitted;
    an unverified field is marked, never invented.
    """
    rendered: list[str] = []
    seen: set[str] = set()
    for entry in entries or ():
        record = _as_record(entry, protected_terms)
        if record is None or not record.key or record.key in seen:
            continue
        seen.add(record.key)
        rendered.append(record.bibtex(mark_unverified=mark_unverified))
    if not rendered:
        return ""
    return "\n\n".join(rendered) + "\n"


@dataclass
class EnrichmentStats:
    """What the bibliography builder did, for the run's report.

    The H11 counters are the audit trail for PHASE1F_INSTRUCTIONS section 6:
    how many author lists were replaced from an authoritative record, how many
    non-person tokens were removed, and which entries had to be dropped
    because their author list could not be normalized at all.
    """

    n_entries: int = 0
    n_crossref: int = 0
    n_fallback: int = 0
    n_replaced: int = 0
    n_dropped: int = 0
    author_tokens_removed: int = 0
    absent_fields: dict[str, int] = field(default_factory=dict)
    unverified_keys: list[str] = field(default_factory=list)
    sources: dict[str, int] = field(default_factory=dict)
    replaced: list[dict[str, Any]] = field(default_factory=list)
    dropped: list[dict[str, Any]] = field(default_factory=list)
    removed_author_tokens: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_entries": self.n_entries,
            "n_from_crossref": self.n_crossref,
            "n_fallback": self.n_fallback,
            "n_author_lists_replaced": self.n_replaced,
            "n_entries_dropped": self.n_dropped,
            "n_author_tokens_removed": self.author_tokens_removed,
            "absent_fields": dict(sorted(self.absent_fields.items())),
            "unverified_keys": list(self.unverified_keys),
            "sources": dict(sorted(self.sources.items())),
            "replaced": list(self.replaced[:20]),
            "dropped": list(self.dropped[:20]),
            "removed_author_tokens": list(self.removed_author_tokens[:20]),
        }


def enrich_with_crossref(
    references: Iterable[Reference],
    transport: Optional[Transport],
    *,
    protected_terms: Optional[Iterable[str]] = None,
    log: Optional[Any] = None,
) -> tuple[list[BibliographyRecord], EnrichmentStats]:
    """Build records for references, from Crossref when it has a record.

    One request per DOI, served from the verifier's cache when the same DOI was
    just resolved. A failed request falls back to the entry's own fields and is
    marked unverified -- a network failure must never delete a real reference.

    PHASE1F_INSTRUCTIONS section 6 / H11: when a reference's author list cannot
    be normalized (an affiliation token, a one-letter family name, a
    placeholder), the entry is replaced from an authoritative Crossref/OpenAlex
    record whose identity check passes. If no such record can be found, the
    entry's own authors are normalized; an entry whose whole author list is
    non-person values is dropped (its citing sentences are then handled by the
    finalize citation-key repair under the rewrite contract).
    """
    records: list[BibliographyRecord] = []
    stats = EnrichmentStats()
    logger = log or (lambda message: None)
    for reference in references:
        record: Optional[BibliographyRecord] = None
        needs_repair = authors_need_repair(reference.authors)
        doi = normalize_doi(reference.doi)
        if transport is not None and doi:
            try:
                message = crossref_metadata_for(doi, transport)
            except Exception as exc:  # noqa: BLE001 - fallback is the point
                logger(f"Crossref metadata unavailable for {doi}: {exc}")
                message = None
            if message:
                candidate = record_from_crossref(
                    reference.key,
                    message,
                    protected_terms=protected_terms,
                    log=logger,
                )
                if candidate.authors:
                    record = candidate
                    stats.n_crossref += 1
                    for absent in record.unverified_fields:
                        stats.absent_fields[absent] = (
                            stats.absent_fields.get(absent, 0) + 1
                        )
        if record is None and needs_repair:
            replacement = authoritative_author_record(
                reference,
                transport,
                protected_terms=protected_terms,
                log=logger,
            )
            if replacement is not None:
                record = replacement
                stats.n_replaced += 1
                stats.replaced.append(
                    {
                        "key": reference.key,
                        "source": replacement.source,
                        "authors": list(replacement.authors[:10]),
                        "doi": replacement.doi,
                    }
                )
        if record is None:
            normalized_authors, rejected = normalize_author_list(
                [clean_metadata_text(a) for a in reference.authors if a]
            )
            if not normalized_authors:
                stats.n_dropped += 1
                stats.dropped.append(
                    {
                        "key": reference.key,
                        "title": reference.title,
                        "reason": (
                            "author list is not attributable to people and no "
                            "authoritative Crossref/OpenAlex record matched"
                        ),
                        "rejected": [str(item)[:120] for item in rejected[:10]],
                    }
                )
                logger(
                    "Bibliography (H11): dropped entry "
                    + reference.key
                    + " (author list cannot be normalized; no authoritative "
                    + "record matched)"
                )
                continue
            record = record_from_reference(
                reference, protected_terms=protected_terms
            )
            stats.n_fallback += 1
            stats.unverified_keys.append(reference.key)
        if record.removed_author_tokens:
            stats.author_tokens_removed += len(record.removed_author_tokens)
            stats.removed_author_tokens.append(
                {
                    "key": reference.key,
                    "tokens": list(record.removed_author_tokens[:10]),
                }
            )
        stats.n_entries += 1
        stats.sources[record.source] = stats.sources.get(record.source, 0) + 1
        records.append(record)
    return records, stats


# ---------------------------------------------------------------------------
# PHASE 1f section 6 / H11: authoritative replacement of a malformed entry
# ---------------------------------------------------------------------------
#
# The retrieved-paper pool is Semantic Scholar's, and its author lists are
# sometimes polluted with affiliation fragments. An entry whose author list
# cannot be normalized is replaced from an authoritative record (Crossref
# first, because it carries family and given separately; then OpenAlex, whose
# authorship display names are the approved source) or dropped. The identity
# check below is deliberately strict: title plus at least two shared author
# family names (one, for a single-author record, with near-exact title). A
# replacement is never made on a title resemblance alone.

OPENALEX_WORKS_URL = "https://api.openalex.org/works"
CROSSREF_SEARCH_URL = "https://api.crossref.org/works"

_OPENALEX_TYPE_MAP = {
    "article": "article",
    "book": "book",
    "book-chapter": "incollection",
    "dissertation": "phdthesis",
    "report": "techreport",
    "preprint": "misc",
    "review": "article",
    "dataset": "misc",
    "standard": "misc",
    "letter": "misc",
    "editorial": "misc",
    "paratext": "misc",
    "libguides": "misc",
}

_CROSSREF_SELECT = (
    "DOI,title,author,issued,container-title,type,publisher,ISBN,"
    "volume,issue,page,article-number"
)


def _title_tokens(title: str) -> set[str]:
    return {t for t in re.findall(r"[a-z0-9]+", (title or "").lower()) if len(t) > 2}


def _title_quality(reference_title: str, candidate_title: str) -> dict[str, float]:
    """Jaccard / containment / intersection of two titles' content tokens."""
    a = _title_tokens(reference_title)
    b = _title_tokens(candidate_title)
    intersection = a & b
    union = a | b
    smaller = min(len(a), len(b))
    return {
        "jaccard": round(len(intersection) / len(union), 3) if union else 0.0,
        "containment": round(len(intersection) / smaller, 3) if smaller else 0.0,
        "intersection": float(len(intersection)),
        "n_reference": float(len(a)),
        "n_candidate": float(len(b)),
    }


def main_title(text: str) -> str:
    """Title before its subtitle (the part two editions always share)."""
    return re.split(r"\s*[:?]\s*", str(text or ""), maxsplit=1)[0].strip()


def same_work(
    reference: Reference,
    candidate_title: str,
    candidate_author_names: Iterable[str],
    candidate_year: Any,
) -> bool:
    """Whether an authoritative candidate is the same work as the entry.

    Title evidence must be strong, and author evidence must corroborate it: a
    replacement that swaps the work behind a citation is exactly the
    fabrication this project forbids.
    """
    quality = _title_quality(reference.title, candidate_title)
    quality_main = _title_quality(
        main_title(reference.title), main_title(candidate_title)
    )
    title_ok = (
        quality_main["jaccard"] >= 0.8
        or quality["jaccard"] >= 0.8
        or (
            quality_main["containment"] >= 0.85
            and quality_main["intersection"] >= 5
        )
        or (quality["containment"] >= 0.85 and quality["intersection"] >= 6)
    )
    if not title_ok:
        return False
    year_ok = True
    if reference.year and candidate_year:
        try:
            year_ok = abs(int(reference.year) - int(candidate_year)) <= 1
        except (TypeError, ValueError):
            year_ok = True
    own_families = own_author_families(reference.authors)
    candidate_families: list[str] = []
    for raw in candidate_author_names or ():
        canonical = normalize_person_name(str(raw or ""))
        if not canonical:
            continue
        family = " ".join(
            re.findall(r"[a-z0-9]+", canonical.split(",", 1)[0].lower())
        )
        if family and family not in candidate_families:
            candidate_families.append(family)
    if not candidate_families:
        return False
    if not own_families:
        return year_ok and (
            quality_main["jaccard"] >= 0.9 or quality["jaccard"] >= 0.9
        )
    overlap = len(set(own_families) & set(candidate_families))
    if overlap >= 2:
        return True
    if overlap == 1 and year_ok and (
        quality_main["jaccard"] >= 0.8
        or (quality_main["containment"] >= 0.9 and quality_main["intersection"] >= 4)
    ):
        return True
    return False


def _openalex_author_names(work: Mapping[str, Any]) -> list[str]:
    """OpenAlex authorship display names, and only those.

    The institution fields of an authorship (institutions,
    raw_affiliation_strings, raw_author_name) are never read as names: the
    owner's H11 example is exactly an affiliation token printed as an author.
    """
    names: list[str] = []
    for authorship in work.get("authorships") or []:
        if not isinstance(authorship, Mapping):
            continue
        author = authorship.get("author") or {}
        name = str(author.get("display_name") or "").strip()
        if name:
            names.append(name)
    return names


def _crossref_author_names(item: Mapping[str, Any]) -> list[str]:
    names: list[str] = []
    for author in item.get("author") or []:
        if not isinstance(author, Mapping):
            continue
        given = str(author.get("given") or "").strip()
        family = str(author.get("family") or "").strip()
        name = str(author.get("name") or "").strip()
        if family and given:
            names.append(given + " " + family)
        elif family:
            names.append(family)
        elif name:
            names.append(name)
    return names


def _openalex_embedded_venue(work: Mapping[str, Any]) -> str:
    primary = work.get("primary_location") or {}
    source = primary.get("source") if isinstance(primary, Mapping) else None
    if isinstance(source, Mapping):
        return str(source.get("display_name") or "")
    return ""


def _openalex_embedded_publisher(work: Mapping[str, Any]) -> str:
    primary = work.get("primary_location") or {}
    source = primary.get("source") if isinstance(primary, Mapping) else None
    organization = (
        source.get("host_organization_name") if isinstance(source, Mapping) else ""
    )
    return str(organization or "")


def record_from_openalex_work(
    key: str,
    work: Mapping[str, Any],
    *,
    protected_terms: Optional[Iterable[str]] = None,
) -> Optional[BibliographyRecord]:
    """Bibliography record from one OpenAlex work record.

    Authors come from authorships[].author.display_name only (the approved
    source for H11). A work whose display names cannot be normalized yields no
    record: the caller drops the entry rather than printing an institution.
    """
    title = clean_metadata_text(work.get("title") or work.get("display_name"))
    if not title:
        return None
    authors, rejected = normalize_author_list(_openalex_author_names(work))
    if not authors:
        return None
    if rejected:
        # A dirty record is not a source of truth for the author list.
        return None
    raw_type = str(work.get("type") or "").strip().lower()
    entry_type = _OPENALEX_TYPE_MAP.get(raw_type, "misc")
    container = clean_container_title(_openalex_embedded_venue(work))
    if entry_type in ("article", "inproceedings") and not container:
        entry_type = "misc"
    biblio = work.get("biblio") or {}
    if not isinstance(biblio, Mapping):
        biblio = {}
    volume = cleanup_field(biblio.get("volume"))
    issue = cleanup_field(biblio.get("issue"))
    first_page = cleanup_field(biblio.get("first_page"))
    last_page = cleanup_field(biblio.get("last_page"))
    pages = ""
    if first_page and last_page and first_page != last_page:
        pages = _format_page_range(first_page + "-" + last_page)
    elif first_page:
        pages = first_page
    doi = normalize_doi(work.get("doi"))
    year_value = work.get("publication_year")
    try:
        year = int(year_value) if year_value is not None else None
    except (TypeError, ValueError):
        year = None
    missing: list[str] = []
    if not year:
        missing.append("year")
    if entry_type in ("article", "inproceedings", "techreport") and not container:
        missing.append("container_title")
    if entry_type in ("article", "inproceedings"):
        if not volume:
            missing.append("volume")
        if not issue:
            missing.append("issue")
        if not pages:
            missing.append("pages_or_article_number")
    return BibliographyRecord(
        key=key,
        entry_type=entry_type,
        title=sentence_case_title(title, protected_terms),
        authors=tuple(authors),
        year=year,
        container_title=container,
        volume=volume,
        issue=issue,
        pages=pages,
        doi=doi,
        url=str(work.get("id") or ""),
        publisher=_openalex_embedded_publisher(work),
        unverified_fields=tuple(missing),
        metadata_unverified=False,
        author_source="openalex_authorship_display_names",
        source="openalex_replacement",
    )


def _request_json(
    transport: Transport, url: str, params: Mapping[str, Any]
) -> Optional[Any]:
    try:
        body, status = transport(url, dict(params))
    except Exception:  # noqa: BLE001 - a search failure is not fatal
        return None
    if status != 200:
        return None
    try:
        return json.loads(body)
    except (TypeError, ValueError):
        return None


def authoritative_author_record(
    reference: Reference,
    transport: Optional[Transport],
    *,
    protected_terms: Optional[Iterable[str]] = None,
    log: Optional[Any] = None,
) -> Optional[BibliographyRecord]:
    """Replace one entry's metadata from Crossref or OpenAlex.

    Crossref is asked first because its family/given fields are structured;
    OpenAlex is the fallback and its authorship display names are the approved
    author source. The identity check (same_work) must pass for every
    candidate, so a record is only substituted for the same work. Returns None
    when no authoritative record matches (the caller drops the entry) or the
    network is unavailable.
    """
    if transport is None:
        return None
    logger = log or (lambda message: None)
    queries: list[str] = []
    for text in (main_title(reference.title), reference.title):
        query = " ".join(str(text or "").split())
        if query and query not in queries:
            queries.append(query)
    if not queries:
        return None
    crossref_params: dict[str, Any] = {"rows": "5", "select": _CROSSREF_SELECT}
    for query in queries:
        params = dict(crossref_params)
        params["query.bibliographic"] = query
        document = _request_json(transport, CROSSREF_SEARCH_URL, params)
        message = document.get("message") if isinstance(document, Mapping) else None
        items = message.get("items") if isinstance(message, Mapping) else None
        for item in items or []:
            if not isinstance(item, Mapping):
                continue
            titles = item.get("title") or []
            candidate_title = str(titles[0]) if titles else ""
            if not same_work(
                reference,
                candidate_title,
                _crossref_author_names(item),
                _crossref_year(dict(item)),
            ):
                continue
            record = record_from_crossref(
                reference.key,
                dict(item),
                protected_terms=protected_terms,
                log=logger,
            )
            if not record.authors:
                continue
            logger(
                "Bibliography (H11): replaced author metadata for "
                + reference.key
                + " from Crossref ("
                + str(item.get("DOI") or "")
                + ")"
            )
            return record
    for query in queries:
        document = _request_json(
            transport, OPENALEX_WORKS_URL, {"search": query, "per-page": "5"}
        )
        results = document.get("results") if isinstance(document, Mapping) else None
        for work in results or []:
            if not isinstance(work, Mapping):
                continue
            candidate_title = str(work.get("title") or work.get("display_name") or "")
            if not same_work(
                reference,
                candidate_title,
                _openalex_author_names(work),
                work.get("publication_year"),
            ):
                continue
            record = record_from_openalex_work(
                reference.key, work, protected_terms=protected_terms
            )
            if record is None:
                continue
            logger(
                "Bibliography (H11): replaced author metadata for "
                + reference.key
                + " from OpenAlex ("
                + str(work.get("id") or "")
                + ")"
            )
            return record
    return None


def crossref_metadata_for(
    doi: str, transport: Transport
) -> Optional[dict[str, Any]]:
    """Crossref message for a DOI through an already-built transport."""
    from src.reference_resolver import crossref_metadata

    return crossref_metadata(doi, transport)


def fetch_crossref_metadata(
    doi: str,
    *,
    transport: Optional[Transport] = None,
    cache_dir: Optional[str] = None,
    config: Optional[dict[str, Any]] = None,
) -> Optional[dict[str, Any]]:
    """Fetch one DOI's Crossref record with certifi TLS, retries and cache.

    Public metadata only; returns None when Crossref has no record. This is the
    standalone entry point for scripts and the slow/live test tier.
    """
    active = transport
    if active is None:
        active = make_network_transport(config, cache_dir=cache_dir)
    return crossref_metadata_for(doi, active)


def format_bibliography_block(
    entries: Iterable[Any],
    *,
    protected_terms: Optional[Iterable[str]] = None,
    max_entries: int = 120,
) -> str:
    """Prompt block listing the bibliography entries the Writer may cite.

    The bibliography lists cited works; the Writer is never required to cite
    every retrieved item (section 2.4 item 4, fixture F25).
    """
    records = [
        record
        for record in (_as_record(entry, protected_terms) for entry in entries or ())
        if record is not None
    ]
    if not records:
        return ""
    lines = [
        "## Bibliography Entries (cite only these works)",
        "",
        "Every reference below is real public metadata. Cite a work only "
        "where it supports the sentence; do not cite retrieved items merely "
        "because they were retrieved. The reference list contains exactly the "
        "works cited.",
        "",
    ]
    for record in records[:max_entries]:
        authors = format_author_list(record.authors) or "No author"
        year = str(record.year) if record.year else "n.d."
        venue = record.container_title or record.note
        lines.append(
            "- " + record.key + " | " + authors + " (" + year + "). "
            + record.title + ". " + venue
        )
    if len(records) > max_entries:
        lines.append("- ... and " + str(len(records) - max_entries) + " more")
    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# PHASE 1d section 2.1/2.4: deterministic read-only bibliography audit
# ---------------------------------------------------------------------------
#
# The F28 defect is a metadata defect visible in the built reference list:
# no volume/issue/pages, an HTML entity printed literally, a journal subtitle
# carried into the container name, an abbreviated container ("Inf."), and
# proper nouns that the APA sentence-case pass will lowercase because they are
# not brace-protected in the .bib title. This audit reads the .bib only; it
# never edits it and never reaches the network.

_AUDIT_PROPER_NOUNS: tuple[str, ...] = (
    "Peru", "Peruvian", "Colombia", "Colombian", "PISA", "UK",
    "ChatGPT", "MOOC", "MOOCs", "Ghanaian", "ISELDP", "Indian", "Moroccan",
)

_AUDIT_ENTITY_RE = re.compile(r"&(?:amp|lt|gt|quot|apos|#\d+);", re.IGNORECASE)
_AUDIT_CONTAINER_SUBTITLE_RE = re.compile(r"\s+:\s+\S")
_AUDIT_CONTAINER_ABBREV_RE = re.compile(
    r"\b(?:Inf|J|Proc|Res|Sci|Comput|Technol|Educ|Int|Jnl|Q|Rev)\."
)
_BIB_BLOCK_RE = re.compile(
    r"@(?P<type>\w+)\s*\{\s*(?P<key>[^,\s]+)\s*,(?P<body>.*?)(?=\n@|\Z)",
    re.DOTALL,
)
_BIB_FIELD_RAW_RE = re.compile(
    r"(?P<name>\w+)\s*=\s*(?P<value>\{(?:[^{}]|\{[^{}]*\})*\}|\"[^\"]*\"|[^,\n]+)"
)


def _raw_bib_entries(text: str) -> list[dict[str, Any]]:
    """BibTeX entries with their RAW field values and source line numbers."""
    entries: list[dict[str, Any]] = []
    for match in _BIB_BLOCK_RE.finditer(text or ""):
        fields: dict[str, str] = {}
        for field_match in _BIB_FIELD_RAW_RE.finditer(match.group("body")):
            raw_value = field_match.group("value").strip()
            if (
                raw_value.startswith("{")
                and raw_value.endswith("}")
            ) or (
                raw_value.startswith('"') and raw_value.endswith('"')
            ):
                raw_value = raw_value[1:-1]
            fields[field_match.group("name").lower()] = raw_value.strip()
        line = text.count("\n", 0, match.start()) + 1
        # The completeness marker is a % comment line ABOVE the entry, so the
        # raw field reader alone cannot see it; capture the contiguous comment
        # block or the gate would call every marked entry complete.
        comment_lines: list[str] = []
        for previous in reversed(text[: match.start()].rstrip().splitlines()):
            if previous.strip().startswith("%"):
                comment_lines.append(previous.strip())
            else:
                break
        entries.append(
            {
                "type": match.group("type").lower(),
                "key": match.group("key").strip(),
                "fields": fields,
                "line": line,
                "comment": " ".join(reversed(comment_lines)),
            }
        )
    return entries


# ---------------------------------------------------------------------------
# PHASE1I section 5.4 (I33 / K17): the bibliography completeness gate
# ---------------------------------------------------------------------------
#
# "Fill in the venue, volume, pages and DOI from Crossref or Semantic Scholar.
# A work that cannot be completed isn't cited." The released phase-1h drafts
# carried 83 of 265 entries (26 of 68 in the released papers) as bare @misc
# records marked "UNVERIFIED ... all fields": author, title and year only, no
# venue and no DOI. That is a citation a reader cannot check, so the production
# bibliography path drops such an entry AND its citations, and the gate fails
# closed if one survives.

#: Definition shared with the E4 report (scripts/phase1i_reference_positions.py)
#: so the pipeline gate and the report measure the same thing.
COMPLETE_ENTRY_DEFINITION = (
    "an entry is complete when it carries author, title and year AND at least "
    "one of DOI / venue (journal, booktitle, publisher or institution) AND is "
    "not marked 'UNVERIFIED ... all fields'"
)

_IDENTITY_FIELDS = frozenset({"author", "title", "year"})
_SOURCE_FIELDS = frozenset(
    {"doi", "journal", "booktitle", "publisher", "institution"}
)


def entry_completeness(entry: Mapping[str, Any]) -> dict[str, Any]:
    """Is one bibliography entry complete (section 5.4 / I33)?

    Accepts the parsed shape from the audit/completeness readers: type, key,
    fields (mapping or iterable of names) and comment text.
    """
    fields = entry.get("fields")
    if isinstance(fields, Mapping):
        names = {str(name).lower() for name in fields}
        values = {str(name).lower(): str(value or "") for name, value in fields.items()}
    else:
        names = {str(field).lower() for field in (fields or [])}
        values = {}
    comment = str(entry.get("comment") or "")
    marked_unverified = "all fields" in comment
    missing: list[str] = []
    if not _IDENTITY_FIELDS <= names:
        missing.append("author/title/year")
    if not (_SOURCE_FIELDS & names):
        missing.append("doi/venue")
    if marked_unverified:
        missing.append("marked UNVERIFIED all fields")
    # A field that exists but is empty is not a completed field.
    empty = sorted(
        name
        for name in ("doi", "journal", "booktitle")
        if name in names and values and not values.get(name, "").strip()
    )
    if empty:
        missing.append("empty " + "/".join(empty))
    # Round nine (N10 Part 4 item 2): an author list with an empty name or a
    # single-letter family name, and an identity field (title, author, year) the
    # LaTeX setup cannot typeset, are both citations a reader cannot check.
    author_value = values.get("author", "")
    if author_value:
        family_problem = author_family_problem(author_value)
        if family_problem:
            missing.append("author list: " + family_problem)
    for identity_field in ("title", "author", "year"):
        if identity_field in values and latex_untypesettable_chars(
            values[identity_field]
        ):
            missing.append("untypesettable character(s) in " + identity_field)
    return {
        "key": entry.get("key"),
        "complete": not missing,
        "missing": missing,
        "definition": COMPLETE_ENTRY_DEFINITION,
    }


def incomplete_bib_entries(bib_text: str) -> list[dict[str, Any]]:
    """The incomplete entries in a references.bib, with what they lack."""
    rows: list[dict[str, Any]] = []
    for entry in _raw_bib_entries(bib_text or ""):
        verdict = entry_completeness(entry)
        if not verdict["complete"]:
            rows.append(
                {
                    "key": verdict["key"],
                    "type": entry.get("type"),
                    "missing": verdict["missing"],
                }
            )
    return rows


def bibliography_completeness(bib_text: str) -> dict[str, Any]:
    """Counts, the incomplete keys and the definition for a references.bib."""
    entries = _raw_bib_entries(bib_text or "")
    incomplete = incomplete_bib_entries(bib_text or "")
    n = len(entries)
    n_unverified_misc = sum(
        1
        for item in incomplete
        if "marked UNVERIFIED all fields" in (item.get("missing") or [])
    )
    return {
        "n_entries": n,
        "n_complete": n - len(incomplete),
        "share": round((n - len(incomplete)) / n, 4) if n else None,
        "n_incomplete": len(incomplete),
        "n_unverified_misc": n_unverified_misc,
        "incomplete": incomplete,
        "definition": COMPLETE_ENTRY_DEFINITION,
    }


def _bib_source_path(source: Any) -> Path:
    path = Path(source)
    if path.is_dir():
        return path / "references.bib"
    return path


def audit_bibliography(source: Any) -> list[dict[str, Any]]:
    """Read-only audit of a references.bib for the F28 metadata defects.

    Accepts a run directory (its references.bib is used) or a .bib path.
    Returns findings, each with code, kind, key, field, where and snippet:

    * REFERENCE_VOLUME_MISSING -- a DOI-bearing journal/conference entry with
      no volume, number, pages or article number anywhere. Crossref carries
      volume or pages for all 55 DOIs in the fixture; the metadata was dropped,
      not absent.
    * REFERENCE_ENTITY_UNESCAPED -- an HTML entity (&amp;, &lt;, &#38;) is
      still in a field value, so the PDF prints the entity (fixture: Kelly).
    * REFERENCE_CONTAINER_SUBTITLE -- the journal/booktitle carries a subtitle
      after " : " (fixture: "... Technologies : Official Journal of the IFIP").
    * REFERENCE_ABBREVIATED_CONTAINER -- the container is abbreviated
      ("Inf." stands for Information, fixture Cordova-Esparza).
    * REFERENCE_TITLE_PROPER_NOUN_LOWERCASED -- a protected proper noun is
      present in the title without brace protection (kind "unbraced": the APA
      sentence-case pass will lowercase it, which is what the fixture PDF
      shows: peru, colombia, pisa, uk, chatgpt, moocs) or it is already spelled
      lowercase (kind "lowercased").

    Codes fire once per affected entry/field. A clean bibliography returns [].
    """
    bib_path = _bib_source_path(source)
    if not bib_path.exists():
        return [
            {
                "code": "REFERENCE_AUDIT_NO_BIB",
                "kind": "missing",
                "key": "",
                "field": "",
                "where": str(bib_path),
                "snippet": "",
                "message": "no references.bib to audit",
            }
        ]
    text = bib_path.read_text(encoding="utf-8", errors="replace")
    findings: list[dict[str, Any]] = []

    def add(
        code: str,
        kind: str,
        key: str,
        field: str,
        line: int,
        snippet: str,
        message: str,
    ) -> None:
        findings.append(
            {
                "code": code,
                "kind": kind,
                "key": key,
                "field": field,
                "where": str(bib_path) + ":" + str(line),
                "snippet": " ".join(str(snippet or "").split())[:200],
                "message": message,
            }
        )

    for entry in _raw_bib_entries(text):
        fields = entry["fields"]
        key = entry["key"]
        line = entry["line"]
        title = fields.get("title", "")
        container = fields.get("journal") or fields.get("booktitle") or ""
        doi = normalize_doi(fields.get("doi", ""))

        if (
            doi
            and entry["type"] in ("article", "inproceedings", "incollection")
            and container
            and not fields.get("volume")
            and not fields.get("number")
            and not fields.get("pages")
            and not fields.get("eid")
        ):
            add(
                "REFERENCE_VOLUME_MISSING",
                "volume_issue_pages",
                key,
                "volume",
                line,
                title or container,
                "entry carries a DOI and a container but no volume, number, "
                "pages or article number; Crossref has this metadata "
                "(fixture F28)",
            )

        for field_name, value in fields.items():
            entity = _AUDIT_ENTITY_RE.search(value)
            if entity:
                add(
                    "REFERENCE_ENTITY_UNESCAPED",
                    "html_entity",
                    key,
                    field_name,
                    line,
                    value,
                    "HTML entity " + entity.group(0) + " is printed literally "
                    "(fixture F28: &amp;)",
                )

        if container and _AUDIT_CONTAINER_SUBTITLE_RE.search(container):
            add(
                "REFERENCE_CONTAINER_SUBTITLE",
                "container_subtitle",
                key,
                "journal",
                line,
                container,
                "journal name carries its subtitle; drop everything after "
                "' : ' (fixture F28)",
            )

        if container and _AUDIT_CONTAINER_ABBREV_RE.search(container + " "):
            add(
                "REFERENCE_ABBREVIATED_CONTAINER",
                "abbreviated_container",
                key,
                "journal",
                line,
                container,
                "container name is abbreviated; spell it out (fixture F28: "
                "'Inf.' for Information)",
            )

        title_lower = title.lower()
        for term in _AUDIT_PROPER_NOUNS:
            lowered = re.search(r"\b" + re.escape(term.lower()) + r"\b", title_lower)
            if lowered and term.lower() == term:
                continue
            protected = re.search(
                r"(?<!\{)\b" + re.escape(term) + r"\b(?!\})", title
            )
            if protected:
                add(
                    "REFERENCE_TITLE_PROPER_NOUN_LOWERCASED",
                    "unbraced",
                    key,
                    "title",
                    line,
                    title,
                    "proper noun " + term + " is not brace-protected, so the "
                    "APA sentence-case pass lowercases it (fixture F28)",
                )
                break
            lower_form = re.search(
                r"(?<![A-Za-z\{])" + re.escape(term.lower()) + r"(?![A-Za-z\}])",
                title,
            )
            if lower_form:
                add(
                    "REFERENCE_TITLE_PROPER_NOUN_LOWERCASED",
                    "lowercased",
                    key,
                    "title",
                    line,
                    title,
                    "proper noun " + term + " is spelled lowercase in the "
                    "title",
                )
                break
    return findings



# ---------------------------------------------------------------------------
# PHASE 1f section 6 / H12: deterministic E-value method citation
# ---------------------------------------------------------------------------
#
# PHASE1F_INSTRUCTIONS section 6: "wherever an E-value is reported, cite
# VanderWeele and Ding (2017) automatically from the verified seeds, and take
# the interpretation from the template (1e section 6)". The Phase 1e CAU
# papers report E-values in paragraphs that cite nothing at all (a research
# question, a contribution list, a results paragraph); the source was cited
# elsewhere or, in some runs, only in the bibliography block. This repair:
#
# 1. finds the method source in the bibliography (or appends the verified seed
#    record when the Writer never cited it);
# 2. inserts one \parencite into every paragraph that reports an E-value and
#    carries no citation command, at the end of its first E-value sentence;
# 3. inserts the standard interpretation sentence, derived from the 1e section
#    6 template, after the first cited E-value sentence that reports a number;
# 4. reports how many paragraphs carried an E-value, how many citations were
#    inserted, whether the bibliography entry had to be added, and the
#    advisory MS_EVALUE_UNCITED findings that remain.
#
# It never cites an unverified work: the seed record must carry
# verification.status == "verified" (src.literature_seeds.evalue_method_seed).

_EVALUE_RE = re.compile(r"\bE[-\s]?value\b", re.IGNORECASE)
_CITE_COMMAND_RE = re.compile(
    r"\\(?:[A-Za-z]*cite[A-Za-z]*|Citep?|Textcite)\*?(?:\[[^\]]*\])*\{[^{}]*\}"
)
#: Tokens that end in a period but not a sentence (insertion must not land there).
_SENTENCE_ABBREVIATIONS = frozenset(
    {
        "e.g", "i.e", "et al", "vs", "cf", "fig", "figs", "no", "nos", "dr",
        "prof", "approx", "ca", "eq", "eqs", "sec", "ref", "refs", "vol",
        "vols", "pp", "p",
    }
)


#: Phase 1j batch 38: commands whose braces hold prose a citation may sit in.
#: (Not \\text or \\mbox, which stand inside equations: the second look.)
_PROSE_COMMANDS = frozenset(
    {"abstract", "emph", "footnote", "textbf", "textit", "textsc", "underline"}
)
#: What may follow "E-value" inside the same word: "E-value's", "E-value-based";
#: not "/", so "E-value/Rosenbaum" is cited at "E-value" (the second look).
_EVALUE_WORD_TAIL_RE = re.compile(r"[\w'\u2019-]*")


def _in_prose(text: str, position: int) -> bool:
    """Is ``position`` in prose (batch 38)?

    Outside every brace group, or inside groups opened by a prose command
    (\\abstract, \\emph, \\footnote ...) or by bare braces. Inside a heading,
    a caption, a key, a label, a reference or a citation it is not.
    """
    stack: list[str] = []
    index = 0
    while index < position:
        char = text[index]
        if char == "\\":
            command = re.match(r"\\([A-Za-z]+)\*?\s*(?:\[[^\]]*\])?\s*\{", text[index:])
            if command and index + command.end() <= position:
                stack.append(command.group(1))
                index += command.end()
                continue
            index += 2
            continue
        if char == "{":
            stack.append("")
        elif char == "}":
            if stack:
                stack.pop()
        index += 1
    return all(name == "" or name in _PROSE_COMMANDS for name in stack)


def _find_evalue_sentence_end(paragraph: str) -> Optional[int]:
    """Index of the terminal punctuation of the first E-value sentence.

    Brace depth is tracked so a "." inside \val{results...} or another macro is
    never mistaken for a sentence end; likely abbreviations are skipped.
    Returns None when the sentence has no terminator (the caller appends).
    """
    match = _EVALUE_RE.search(paragraph or "")
    if match is None:
        return None
    depth = 0
    index = match.end()
    length = len(paragraph)
    while index < length:
        char = paragraph[index]
        if char == "\\":
            index += 2
            continue
        if char == "{":
            depth += 1
            index += 1
            continue
        if char == "}":
            depth = max(0, depth - 1)
            index += 1
            continue
        if depth == 0 and char in ".!?":
            following = paragraph[index + 1] if index + 1 < length else " "
            if following.isspace() or index + 1 >= length:
                prefix = paragraph[:index].rstrip()
                token = re.split(r"\s+", prefix)[-1].lower().strip(",;:()") if prefix else ""
                if char == "." and (
                    token in _SENTENCE_ABBREVIATIONS
                    or re.fullmatch(r"[a-z]", token)
                ):
                    index += 1
                    continue
                return index
        if depth == 0 and char == "\n":
            return index
        index += 1
    return None


def find_bibliography_key_for_authors(
    bib_text: str, first_author: str, second_author: str
) -> str:
    """Key of the bibliography entry authored by both names ("" when absent).

    Used to cite the writer's existing entry when there is one, instead of
    adding a second entry for the same work.
    """
    first = str(first_author or "").lower()
    second = str(second_author or "").lower()
    if not first or not second:
        return ""
    for match in re.finditer(r"@\w+\s*\{\s*([^,\s]+)\s*,", bib_text or ""):
        chunk = (bib_text or "")[match.start(): match.start() + 1200].lower()
        author_match = re.search(r"author\s*=\s*\{(.*?)\}\s*,", chunk, re.DOTALL)
        authors = author_match.group(1) if author_match else chunk
        if first in authors and second in authors:
            return match.group(1).strip()
    return ""


def record_from_verified_seed(
    seed: Mapping[str, Any], *, key: Optional[str] = None
) -> Optional[BibliographyRecord]:
    """Bibliography record for a stored, verified seed.

    A repair may only cite a verified work; an unverified stored record returns
    None so the caller records "seed unavailable" instead of inventing a
    citation.

    The record has no note. Until 2026-11-17 its note was "verified seed
    (<sources>)", and a note prints: the reference list of every paper that
    took the E-value's source from the seeds ended that entry with
    "[verified seed (crossref_search, openalex_doi)]". The verification
    sources are the audit trail's, and they are kept there: the caller stores
    src.literature_seeds.evalue_seed_evidence(seed) in the run's
    content_repairs.evalue_citation.
    """
    verification = seed.get("verification") or {}
    if not isinstance(verification, Mapping):
        return None
    if str(verification.get("status") or "") != "verified":
        return None
    seed_id = str(seed.get("id") or "").strip()
    if not seed_id:
        return None
    raw_type = str(seed.get("kind") or "article").strip().lower()
    entry_type = _ENTRY_TYPE_MAP.get(raw_type, "article")
    authors, rejected = normalize_author_list(seed.get("authors") or [])
    if not authors or rejected:
        return None
    year_value = seed.get("year")
    try:
        year = int(year_value) if year_value is not None else None
    except (TypeError, ValueError):
        year = None
    return BibliographyRecord(
        key=key or ("seed_" + seed_id),
        entry_type=entry_type,
        title=sentence_case_title(str(seed.get("title") or "")),
        authors=tuple(authors),
        year=year,
        container_title=clean_container_title(seed.get("venue")),
        doi=normalize_doi(seed.get("doi")),
        url=str(seed.get("openalex_id") or ""),
        metadata_unverified=False,
        author_source="seed_registry_verified",
        source="seed_registry",
    )


def _evalue_interpretation_present(tex: str) -> bool:
    """True when the manuscript already states the standard interpretation."""
    lowered = str(tex or "").lower()
    return "minimum strength" in lowered and (
        "unmeasured confound" in lowered or "confounding" in lowered
    )


def _evalue_reports_value(paragraph: str) -> bool:
    """True when an E-value mention in the paragraph is followed by a value."""
    for match in _EVALUE_RE.finditer(paragraph or ""):
        window = paragraph[match.end(): match.end() + 90]
        if re.search(r"\d", window) or "\\val" in window:
            return True
    return False


def count_evalue_uncited(tex: str, bib_text: str) -> int:
    """Advisory MS_EVALUE_UNCITED findings the check battery would report.

    The E-value source rule is advisory in Phase 1f (H12: it is not the
    fail-closed citation fact); this counter is how the repair reports what is
    left for the methods track. It reads the same checker the battery uses, so
    the count cannot drift from the finding.
    """
    try:
        from src.manuscript_checks import check_citation_outside_bibliography

        findings = check_citation_outside_bibliography(tex, [], bib_text)
    except Exception:  # noqa: BLE001 - a counter must never abort finalize
        return -1
    return sum(
        1
        for finding in findings
        if getattr(finding, "code", "") == "MS_EVALUE_UNCITED"
    )


def ensure_evalue_method_citation(
    tex: str,
    bib_text: str,
    *,
    seed_payload: Optional[Mapping[str, Any]] = None,
) -> tuple[str, str, dict[str, Any]]:
    """Cite the verified E-value source wherever the paper reports an E-value.

    Returns (tex, bib_text, record). Never raises and never cites an
    unverified work: when the seed is unavailable the text and bibliography are
    returned unchanged and the record says why.
    """
    from src.literature_seeds import (
        evalue_interpretation_sentence,
        evalue_method_seed,
        evalue_seed_evidence,
    )

    record: dict[str, Any] = {
        "fired": False,
        "key": "",
        "inserted": 0,
        "paragraphs_with_evalue": 0,
        "paragraphs_uncited": 0,
        "added_entry": False,
        "interpretation_inserted": False,
        "interpretation_source": "src.methods_checks.E_VALUE_TEMPLATE",
        "uncited_before": 0,
        "uncited_after": 0,
        "seed": {},
        "reason": "",
    }
    seed = evalue_method_seed(seed_payload)
    record["seed"] = (
        evalue_seed_evidence(seed)
        if seed is not None
        else {
            "available": False,
            "reason": "E-value method seed absent or unverified",
        }
    )
    if seed is None:
        record["reason"] = "E-value method seed is absent or unverified"
        return tex, bib_text, record
    if not _EVALUE_RE.search(tex or ""):
        record["reason"] = "no E-value mention in the manuscript"
        return tex, bib_text, record
    record["fired"] = True
    record["uncited_before"] = count_evalue_uncited(tex, bib_text)

    key = find_bibliography_key_for_authors(bib_text, "vanderweele", "ding")
    if not key:
        entry = record_from_verified_seed(seed)
        if entry is None:
            record["fired"] = False
            record["reason"] = "verified seed record cannot be rendered"
            return tex, bib_text, record
        key = entry.key
        bib_text = (bib_text or "").rstrip() + "\n\n" + entry.bibtex(
            mark_unverified=False
        ) + "\n"
        record["added_entry"] = True
    record["key"] = key

    interpretation_present = _evalue_interpretation_present(tex)
    record["interpretation_present"] = interpretation_present
    # The sentence is plain text from the 1e template and holds "95%". It goes
    # into paper.tex, where a bare percent sign starts a comment and LaTeX
    # drops the rest of the line from the PDF. Escape it once, like every
    # other prose field this module writes.
    interpretation = latex_escape_text(evalue_interpretation_sentence())
    interpretation_inserted = False
    parts = re.split(r"(\n[ \t]*\n)", tex or "")
    inserted = 0
    skipped_no_prose = 0
    paragraphs_with_evalue = 0
    for index in range(0, len(parts), 2):
        paragraph = parts[index]
        if not _EVALUE_RE.search(paragraph):
            continue
        paragraphs_with_evalue += 1
        if _CITE_COMMAND_RE.search(paragraph):
            continue
        citation = " \\parencite{" + key + "}"
        # Phase 1j batch 38: the citation goes right after the words "E-value",
        # not at the end of their sentence. Round 108's paper read "It is
        # fragile to unmeasured confounding by the E-value and Rosenbaum
        # criteria, and it runs opposite to the nearest prior finding (VanderWeele
        # & Ding, 2017)": the methods paper cited as a finding (a reader by the
        # owner's standard caught it). The first mention in prose counts,
        # inside a prose command's braces too (\\abstract, \\emph, \\footnote).
        mention = next(
            (
                found
                for found in _EVALUE_RE.finditer(paragraph)
                if _in_prose(paragraph, found.start())
            ),
            None,
        )
        if mention is None:
            # Phase 1j batch 38 (its review): a paragraph whose only mention is
            # in a heading, a caption, a key or a reference gets no citation;
            # the old place put a lone citation right after the heading.
            skipped_no_prose += 1
            continue
        # The citation follows the whole word: "E-value's", "E-value-based".
        word_end = mention.end() + len(_EVALUE_WORD_TAIL_RE.match(paragraph, mention.end()).group(0))
        new_paragraph = paragraph[:word_end] + citation + paragraph[word_end:]
        # The end of the cited sentence, found from the mention used.
        end = _find_evalue_sentence_end(paragraph[mention.start():])
        if end is not None:
            end += mention.start() + len(citation)
        inserted += 1
        if (
            not interpretation_inserted
            and not interpretation_present
            and _evalue_reports_value(paragraph)
        ):
            # After the cited sentence: the definition belongs with the first
            # E-value that reports an actual number.
            if end is None:
                insert_at = len(new_paragraph)
            else:
                insert_at = end + 1
            new_paragraph = (
                new_paragraph[:insert_at]
                + " " + interpretation
                + new_paragraph[insert_at:]
            )
            interpretation_inserted = True
        parts[index] = new_paragraph
    tex = "".join(parts)
    record["inserted"] = inserted
    record["skipped_no_prose_mention"] = skipped_no_prose
    record["paragraphs_with_evalue"] = paragraphs_with_evalue
    record["paragraphs_uncited"] = inserted
    record["interpretation_inserted"] = interpretation_inserted
    record["uncited_after"] = count_evalue_uncited(tex, bib_text)
    return tex, bib_text, record

