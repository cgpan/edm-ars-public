"""Phase 1j batch 36: the Writer's turn of the number rule, without the model.

A flagged sentence reaches the Writer with each unsupported number marked by
occurrence as «na», «nb», ... (every other number, citation and LaTeX token
is locked by src.rewrite_contract.protect as before; a mark holds no digit
and no capital, so protect leaves it alone). For each mark the
prompt lists the keys src.number_keys offers, by letter. The Writer answers
with a small JSON object: for each mark a letter or "none"; and, when any
mark is "none", the sentence rewritten without those marks; or the single
word DELETE. The host writes \\val{key} for a letter: nothing is typed by the
model in a key's place.

This module builds the prompt, reads the reply and checks the marks; the
locked-token rules stay with src.rewrite_contract.validate_rewrite.
"""
from __future__ import annotations

import json
import re
from typing import Any, Iterable, Mapping, Optional, Sequence

MARK_OPEN = "«"
MARK_CLOSE = "»"
MARK_NAMES = "abcdefghijklmnop"
MARK_RE = re.compile("«" + r"n([a-p])" + "»")
LETTERS = "ABCDEFGH"

#: Number words a reworded sentence may not bring in (finding L, item 2 of the
#: review of 2026-11-17: the contract's own pattern did not know them).
EXTRA_NUMBER_WORDS = re.compile(
    r"\b(?:half|halves|a third|thirds|a quarter|quarters|a tenth|tenths|"
    r"a twentieth|double|doubled|twice|triple|tripled|zero|none of|dozen)\b",
    re.I,
)


def mark_name(index: int) -> str:
    """"na" for the first mark (index 1), "nb" for the second, ..."""
    if not 1 <= index <= len(MARK_NAMES):
        raise ValueError("at most " + str(len(MARK_NAMES)) + " marks a sentence")
    return "n" + MARK_NAMES[index - 1]


def mark_id(index: int) -> str:
    return MARK_OPEN + mark_name(index) + MARK_CLOSE


def mark_numbers(sentence: str, spans: Sequence[tuple[int, int]]) -> tuple[str, list[dict[str, Any]]]:
    """Replace each span (sentence offsets, in order, not overlapping) with a mark."""
    marks: list[dict[str, Any]] = []
    out: list[str] = []
    position = 0
    for index, (start, end) in enumerate(sorted(spans), 1):
        if start < position or not (0 <= start < end <= len(sentence)):
            raise ValueError("number spans overlap or fall outside the sentence")
        out.append(sentence[position:start])
        out.append(mark_id(index))
        marks.append({"id": mark_id(index), "index": index, "number": sentence[start:end], "start": start, "end": end})
        position = end
    out.append(sentence[position:])
    return "".join(out), marks


def describe_offers(marks: Sequence[Mapping[str, Any]], offers: Sequence[Mapping[str, Any]]) -> str:
    """The prompt's list of marks and their offered keys, by letter."""
    lines: list[str] = []
    for mark, offer in zip(marks, offers):
        lines.append(mark["id"] + " was typed as " + str(mark["number"]) + ".")
        offered = list(offer.get("offered") or [])
        if not offered:
            lines.append("  No recorded result is this quantity: answer \"none\" for " + mark["id"] + ".")
            continue
        for letter, item in zip(LETTERS, offered):
            label = str(item.get("label") or item.get("key"))
            lines.append(
                "  " + letter + ": " + label + " (prints " + str(item.get("rendered")) + ")"
            )
        lines.append("  or \"none\" if none of these is the quantity the sentence means.")
    return "\n".join(lines)


def number_prompt(masked_marked: str, marks: Sequence[Mapping[str, Any]], offers: Sequence[Mapping[str, Any]]) -> str:
    """The Writer's instruction for one flagged sentence."""
    ids = ", ".join(mark["id"] for mark in marks)
    return (
        "The sentence below states number(s) that no recorded result key supports; "
        "each is marked " + ids + ". For each mark, choose the letter of the "
        "recorded result that IS the quantity the sentence means there, or "
        "\"none\". The host will print the chosen result in the mark's place; "
        "you never type a number.\n\n"
        + describe_offers(marks, offers)
        + "\n\nAnswer with ONE line of JSON and nothing else:\n"
        "{\"choices\": {\"na\": \"A\" or \"none\", ...}, \"sentence\": \"...\"}\n"
        "Give \"sentence\" only when some mark is \"none\": the sentence rewritten "
        "so it makes the same point without the number at each \"none\" mark. "
        "In it, keep every mark you chose a letter for exactly where it stands, "
        "keep every placeholder of the form ⟦n⟧ exactly as written (those are "
        "locked numbers, citations and LaTeX tokens), add no number in digits or "
        "words (no fraction, share or percent either), and keep the tense and "
        "voice. Inside the JSON string write every backslash twice (\\\\). If "
        "the sentence says nothing once "
        "those numbers are gone, answer the single word DELETE instead of JSON.\n\n"
        "SENTENCE:\n" + masked_marked
    )


def parse_number_reply(text: str, mark_ids: Iterable[str]) -> dict[str, Any]:
    """{"delete", "choices" {id: letter|"none"}, "sentence", "error"}. DELETE is read first."""
    wanted = [str(mark).strip(MARK_OPEN + MARK_CLOSE) for mark in mark_ids]  # "na", "nb", ...
    result: dict[str, Any] = {"delete": False, "choices": {}, "sentence": None, "error": None}
    raw = (text or "").strip()
    if raw.strip("`").strip().upper().rstrip(".") == "DELETE":
        result["delete"] = True
        return result
    match = re.search(r"\{.*\}", raw, re.S)
    if not match:
        result["error"] = "the reply is neither DELETE nor a JSON object"
        return result
    try:
        payload = json.loads(match.group(0))
    except ValueError as exc:
        result["error"] = "the reply's JSON does not parse: " + str(exc)[:80]
        return result
    choices = payload.get("choices") if isinstance(payload, dict) else None
    if not isinstance(choices, dict):
        result["error"] = "the reply has no choices object"
        return result
    for name in wanted:
        value = choices.get(name)
        if value is None:
            value = choices.get(MARK_OPEN + name + MARK_CLOSE)
        value = str(value or "").strip()
        if value.lower() == "none":
            result["choices"][name] = "none"
        elif len(value) == 1 and value.upper() in LETTERS:
            result["choices"][name] = value.upper()
        else:
            result["error"] = "no valid choice for " + name
            return result
    sentence = payload.get("sentence")
    if isinstance(sentence, str) and sentence.strip():
        result["sentence"] = sentence.strip()
    return result


def _mark_spacing(text: str) -> list[tuple[str, bool, bool]]:
    """(mark, space before, space after) for every mark, in order."""
    out = []
    for match in MARK_RE.finditer(text):
        before = match.start() > 0 and text[match.start() - 1].isspace()
        after = match.end() < len(text) and text[match.end()].isspace()
        out.append((match.group(0), before, after))
    return out


def check_marks(masked_marked: str, reply_sentence: str, keyed: Iterable[str], dropped: Iterable[str]) -> list[str]:
    """Reasons to refuse a reworded sentence on its marks (empty: none)."""
    reasons: list[str] = []
    keyed_ids = [MARK_OPEN + str(k).strip(MARK_OPEN + MARK_CLOSE) + MARK_CLOSE for k in keyed]
    dropped_ids = [MARK_OPEN + str(k).strip(MARK_OPEN + MARK_CLOSE) + MARK_CLOSE for k in dropped]
    found = [match.group(0) for match in MARK_RE.finditer(reply_sentence)]
    for mark in keyed_ids:
        if found.count(mark) != 1:
            reasons.append("a mark with a chosen key must stand exactly once: " + mark)
    for mark in dropped_ids:
        if mark in found:
            reasons.append("a mark answered none is still in the sentence: " + mark)
    foreign = [mark for mark in found if mark not in keyed_ids and mark not in dropped_ids]
    if foreign:
        reasons.append("a mark the input did not carry: " + ", ".join(sorted(set(foreign))))
    stray = MARK_RE.sub("", reply_sentence)
    if MARK_OPEN in stray or MARK_CLOSE in stray:
        reasons.append("an unmatched mark character")
    kept_before = [item for item in _mark_spacing(masked_marked) if item[0] in keyed_ids]
    kept_after = [item for item in _mark_spacing(reply_sentence) if item[0] in keyed_ids]
    if sorted(kept_before) != sorted(kept_after):
        reasons.append("a kept mark lost or gained its space beside a word (number_spacing rule)")
    merely_removed = masked_marked
    cut_with_sequences = masked_marked
    for mark in dropped_ids:
        merely_removed = merely_removed.replace(mark, "")
        # Batch 37's review, finding 1: a number cut out together with the
        # backslash sequences touching it ("\\ensuremath{-}", "\\%") is
        # also merely removed.
        cut_with_sequences = re.sub(
            r"(?:\\[A-Za-z]+(?:\{[^{}]*\})?|\\.)*" + re.escape(mark) + r"(?:\\[A-Za-z]+|\\.)*",
            "",
            cut_with_sequences,
        )
    reply_words = " ".join(reply_sentence.split())
    if reply_words in (" ".join(merely_removed.split()), " ".join(cut_with_sequences.split())):
        reasons.append("the reply is the input with the number merely removed")
    new_words = {
        word.lower() for word in EXTRA_NUMBER_WORDS.findall(reply_sentence)
    } - {word.lower() for word in EXTRA_NUMBER_WORDS.findall(masked_marked)}
    if new_words:
        reasons.append("number word(s) brought in: " + ", ".join(sorted(new_words)))
    return reasons


#: Batch 36's review, finding 2: a removed number must not come back in words
#: ("four hundredths", "ninety-five", "one in twenty", "five percent", "a
#: fifth"). The input's own number words are locked placeholders, so a word
#: here in the reply's plain text is a new one. "one", "first" and "second"
#: are left out: they are common words and none of them alone states a value.
NUMBER_WORD_TOKENS = re.compile(
    r"\b(?:zero|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|"
    r"thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|twenty|"
    r"thirty|forty|fifty|sixty|seventy|eighty|ninety|hundreds?|thousands?|millions?|"
    r"billions?|half|halves|thirds?|fourths?|quarters?|fifths?|sixths?|sevenths?|eighths?|"
    r"ninths?|tenths?|twentieths?|hundredths?|thousandths?|percent|percentages?|"
    r"per\s+cent|dozens?|twice|thrice|double[sd]?|triple[sd]?|quadruple[sd]?|"
    r"\w+fold)\b|[\u00bc-\u00be\u2150-\u215e]",
    re.IGNORECASE,
)
_PLACEHOLDER_OR_MARK = re.compile("⟦\\d+⟧|" + MARK_OPEN + r"n[a-p]" + MARK_CLOSE)
_CONTROL = re.compile(r"[\x00-\x1f\x7f]")
#: A backslash sequence: a command, or a backslash and the one character
#: after it ("\\%", "\\,", a doubled backslash).
_SEQUENCE = re.compile(r"\\(?:[A-Za-z]+|.)", re.S)
#: How near a "none" mark a backslash sequence may be lost with its number
#: ("\\ensuremath{-}" before a removed figure).
_NEAR_DROPPED = 15


def check_reply(
    masked_marked: str,
    reply_sentence: str,
    keyed: Iterable[str],
    dropped: Iterable[str] = (),
) -> list[str]:
    """Reasons to refuse a reworded sentence on its own text (empty: none).

    - a number, fraction or percent word the input's plain text did not have
      (finding 2);
    - a control character (a backslash the Writer did not double in its JSON
      reply turns "\\textit" into a tab; finding 3), or a LaTeX command
      changed, added or lost outside the locked tokens;
    - the marks with a chosen key out of their order (finding 1; the host
      also runs the tie again on the reworded sentence).
    """
    reasons: list[str] = []
    before_plain = _PLACEHOLDER_OR_MARK.sub(" ", masked_marked)
    after_plain = _PLACEHOLDER_OR_MARK.sub(" ", reply_sentence)
    def counts(text: str) -> dict[str, int]:
        found: dict[str, int] = {}
        for match in NUMBER_WORD_TOKENS.finditer(text):
            word = " ".join(match.group(0).lower().split())
            found[word] = found.get(word, 0) + 1
        return found
    before_words, after_words = counts(before_plain), counts(after_plain)
    new = sorted(word for word, n in after_words.items() if n > before_words.get(word, 0))
    if new:
        reasons.append("number word(s) the sentence did not have: " + ", ".join(new))
    if set(_CONTROL.findall(reply_sentence)) - set(_CONTROL.findall(masked_marked)):
        reasons.append("a control character in the reworded sentence (an undoubled backslash in the JSON reply)")
    # Second look, finding 2: every backslash sequence is compared. One added,
    # changed or doubled is refused; one lost is allowed only beside a mark
    # answered "none" (it went with its number).
    dropped_ids = [MARK_OPEN + str(k).strip(MARK_OPEN + MARK_CLOSE) + MARK_CLOSE for k in dropped]
    # A sequence may be lost only when the number token nearest to it is a
    # mark answered "none" (batch 37's review, finding 2: the "\\%" of a kept
    # number must stay).
    tokens = [(m.start(), m.end(), m.group(0)) for m in _PLACEHOLDER_OR_MARK.finditer(masked_marked)]
    near: list[tuple[int, int]] = []
    for mark in dropped_ids:
        position = masked_marked.find(mark)
        if position >= 0:
            near.append((position - _NEAR_DROPPED, position + len(mark) + _NEAR_DROPPED))

    def nearest_token(at: int) -> str:
        best = ("", None)
        for start, end, text in tokens:
            distance = start - at if at < start else (at - end if at >= end else 0)
            if best[1] is None or distance < best[1]:
                best = (text, distance)
        return best[0]
    before_all: dict[str, int] = {}
    before_kept: dict[str, int] = {}
    for match in _SEQUENCE.finditer(masked_marked):
        if _PLACEHOLDER_OR_MARK.match(masked_marked, match.start()):
            continue
        before_all[match.group(0)] = before_all.get(match.group(0), 0) + 1
        if not (
            any(low <= match.start() < high for low, high in near)
            and nearest_token(match.start()) in dropped_ids
        ):
            before_kept[match.group(0)] = before_kept.get(match.group(0), 0) + 1
    after_all: dict[str, int] = {}
    for match in _SEQUENCE.finditer(reply_sentence):
        after_all[match.group(0)] = after_all.get(match.group(0), 0) + 1
    if any(n > before_all.get(seq, 0) for seq, n in after_all.items()):
        reasons.append("a LaTeX command or backslash sequence added, changed or doubled outside the locked tokens")
    elif any(n > after_all.get(seq, 0) for seq, n in before_kept.items()):
        reasons.append("a LaTeX command or backslash sequence lost away from a removed number")
    # A LaTeX special character that lost its backslash ("\\&" to "&",
    # "\\#" to "#"): batch 37's review, finding 3.
    bare = lambda text: sorted(re.findall(r"(?<!\\)[&#_^]", text))
    before_bare, after_bare = bare(before_plain), bare(after_plain)
    if any(after_bare.count(char) > before_bare.count(char) for char in set(after_bare)):
        reasons.append("a LaTeX special character (&, #, _ or ^) without its backslash")
    keyed_ids = [MARK_OPEN + str(k).strip(MARK_OPEN + MARK_CLOSE) + MARK_CLOSE for k in keyed]
    order_before = [m.group(0) for m in MARK_RE.finditer(masked_marked) if m.group(0) in keyed_ids]
    order_after = [m.group(0) for m in MARK_RE.finditer(reply_sentence) if m.group(0) in keyed_ids]
    if order_after and order_before != order_after:
        reasons.append("marks with a chosen key changed their order")
    # V7 M1: reject bracketed placeholder/redaction stubs (e.g. "[value withheld]")
    # introduced by the rewriter when refusing to key a numeral.
    _placeholder_re = re.compile(
        r"\[\s*(?:value\s+(?:withheld|omitted|redacted|unavailable|missing|tbd)|"
        r"redacted|withheld|omitted|placeholder|tbd)\s*\]",
        re.IGNORECASE,
    )
    if _placeholder_re.search(after_plain) and not _placeholder_re.search(before_plain):
        reasons.append("placeholder or redaction stub introduced in reworded sentence")
    return reasons


def write_keys(text_with_marks: str, keys: Mapping[str, str]) -> str:
    """Put \\val{key} in place of each keyed mark (keys: "na" -> key)."""
    def replace(match: re.Match[str]) -> str:
        name = "n" + match.group(1)
        key = keys.get(name)
        return "\\val{" + key + "}" if key else match.group(0)

    return MARK_RE.sub(replace, text_with_marks)
