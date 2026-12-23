"""Phase 1f section 5.6: registry labels for identifiers in prose.

The Writer sees raw keys in its verified-numbers table and sometimes copies a
raw identifier into reader-visible prose: a survey variable (X1MTHEFF), a
pipeline-derived name (dropout_derived), a result-key leaf (p_overall), an
argument name (sample_weight) or a model class name (StackingEnsemble).
Section 5.6 requires those to be written out with their registry labels before
the release checks run, except in exactly two places:

* the parenthetical code at first mention in Measures ("math self-efficacy
  (X1MTHEFF)");
* the variables table.

This module is deterministic and offline. It never calls a model, and it
leaves val keys, citations, references, math and floats untouched.

Public API::

    replace_identifiers_in_prose(paper_tex, results, dataset)
        -> (new_tex, record)

    identifier_labels(results, dataset) -> {identifier: label}
    key_label(key, results, dataset) -> label for one result key (Writer table)
    registry_label(name, dataset) -> registry label or None
"""
from __future__ import annotations

import bisect
import re
from pathlib import Path
from typing import Any, Iterable, Sequence

from src import registry_resolver

REPO_ROOT = Path(__file__).resolve().parent.parent
REGISTRY_DIR = REPO_ROOT / "data_registry" / "datasets"
B = chr(92)  # a LaTeX backslash, built without source-level escapes

#: Model class names -> the written-out name used in prose and figures.
MODEL_CLASS_LABELS: dict[str, str] = {
    "StackingEnsemble": "stacking ensemble",
    "StackingClassifier": "stacking ensemble",
    "LogisticRegression": "logistic regression",
    "ElasticNet": "elastic net",
    "RandomForest": "random forest",
    "RandomForestRegressor": "random forest",
    "GradientBoosting": "gradient boosting",
    "GradientBoostingClassifier": "gradient boosting",
    "MLPClassifier": "multilayer perceptron",
    "DecisionTreeClassifier": "decision tree",
}
#: Names that are already written out in prose: never rewritten.
_MODEL_KEEP = frozenset({"XGBoost", "LightGBM", "CatBoost", "AUC", "CI"})

#: Argument/parameter names that reach prose from method descriptions.
ARGUMENT_LABELS: dict[str, str] = {
    "sample_weight": "sample weight",
    "class_weight": "class weight",
    "random_state": "random seed",
    "test_size": "test-set share",
    "n_estimators": "number of trees",
    "max_depth": "maximum tree depth",
    "min_samples_leaf": "minimum leaf size",
    "learning_rate": "learning rate",
    "random_common_cause": "random common cause",
    "placebo_treatment_refuter": "placebo treatment refuter",
    "data_subset_refuter": "data subset refuter",
    "add_unobserved_common_cause": "unobserved common cause",
    "placebo_treatment": "placebo treatment",
    "min_effect_size": "minimum effect size",
    "groupby": "grouping variable",
    "n_splits": "number of folds",
    "n_repeats": "number of repeats",
}

#: Result-key leaves whose meaning is not the mechanical humanisation.
RESULT_KEY_LABELS: dict[str, str] = {
    "p_overall": "overall p-value",
    "p_overall_dif": "overall DIF p-value",
    "p_adj": "adjusted p-value",
    "delta_rmsea": "change in RMSEA",
    "delta_cfi": "change in CFI",
    "auc_ci_lower": "AUC confidence-interval lower bound",
    "auc_ci_upper": "AUC confidence-interval upper bound",
    "n_positive_true": "number of positive cases",
    "n_positive_pred": "number of predicted positive cases",
    "n_negative_true": "number of negative cases",
}

#: Section titles whose parenthetical code is allowed to keep raw identifiers.
MEASURES_SECTION_KEYWORDS: tuple[str, ...] = (
    "measure",
    "measurement",
    "variable",
    "instrument",
)


def _command_arg(command: str) -> re.Pattern[str]:
    """Match one LaTeX command with a brace argument (no nested braces)."""
    return re.compile(
        re.escape(B + command) + re.escape("{") + "[^{}]*" + re.escape("}")
    )


_ACRONYM_RE = re.compile("^[A-Z0-9]+")
_ESCAPE_RE = re.compile("(?<!" + B + B + ")([&%#])")
_PROTECTED_ENVS = (
    "table",
    "table*",
    "figure",
    "figure*",
    "longtable",
    "tabular",
    "tabular*",
    "equation",
    "equation*",
    "align",
    "align*",
    "eqnarray",
    "eqnarray*",
    "displaymath",
    "math",
    "verbatim",
    "verbatim*",
    "lstlisting",
    "minted",
    "tikzpicture",
)
_PROTECTED_INLINE = (
    _command_arg("val"),
    _command_arg("ref"),
    _command_arg("label"),
    _command_arg("input"),
    re.compile(
        re.escape(B + "includegraphics") + "[^}]*" + re.escape("}")
    ),
    re.compile(
        re.escape(B)
        + "[A-Za-z]*cite[A-Za-z]*"
        + "[^}]*"
        + re.escape("}")
    ),
    _command_arg("url"),
    re.compile(
        re.escape(B + "href")
        + re.escape("{")
        + "[^{}]*"
        + re.escape("}")
        + re.escape("{")
        + "[^{}]*"
        + re.escape("}")
    ),
    re.compile("https?://" + B + "S+"),
    # Assembler display placeholders ([[TABLE:id]], [[FIGURE:id]]): syntax the
    # assembler consumes, not a machine token in prose. A label repair that
    # removed one would delete the display from the paper.
    re.compile(r"\[\[(?:TABLE|FIGURE):[^\]]*\]\]"),
)


def _math_spans(tex: str) -> list[tuple[int, int]]:
    r"""Inline/display math spans, as (start, end), computed like TeX.

    Phase 1h (J28): the old pair of regexes ("$" [^$]* "$") paired the wrong
    dollar signs in a sentence with an unmatched one, so the span covering
    $ell_1$ was misaligned and the I27 repair rewrote "ell_1" -> "ell 1".
    A scanner that tracks the delimiters TeX uses ($...$, $$...$$, (...),
    [...]) is what "never touches math mode" has to mean.
    """
    spans: list[tuple[int, int]] = []
    index = 0
    length = len(tex)
    while index < length:
        char = tex[index]
        if char == "%" and (index == 0 or tex[index - 1] != B):
            # A comment is not math: the Phase 1b template's own note
            # ('% "Missing $ inserted" error') holds an unmatched dollar.
            newline = tex.find("\n", index)
            index = length if newline == -1 else newline + 1
            continue
        if char == B:
            if index + 1 < length and tex[index + 1] in "([":
                closer = B + (")" if tex[index + 1] == "(" else "]")
                found = tex.find(closer, index + 2)
                if found != -1:
                    spans.append((index, found + len(closer)))
                    index = found + len(closer)
                    continue
                if tex[index + 1] == "[":
                    # Phase 1i section 3 (I11/K9): an unclosed display
                    # equation is math up to the end of its paragraph, in
                    # TeX terms the next blank line. Phase 1h treated it as
                    # prose and the name-label pass rewrote inside the
                    # equation; the LLM-rewrite guard is the first line of
                    # defence, this is the second.
                    paragraph_end = tex.find(chr(10) + chr(10), index + 2)
                    end = length if paragraph_end == -1 else paragraph_end
                    spans.append((index, end))
                    index = end
                    continue
            index += 2
            continue
        if char == "$" and (index == 0 or tex[index - 1] != B):
            if index + 1 < length and tex[index + 1] == "$":
                found = tex.find("$$", index + 2)
                if found != -1:
                    spans.append((index, found + 2))
                    index = found + 2
                    continue
            else:
                cursor = index + 1
                while cursor < length:
                    if tex[cursor] == "$" and tex[cursor - 1] != B:
                        break
                    cursor += 1
                if cursor < length:
                    spans.append((index, cursor + 1))
                    index = cursor + 1
                    continue
        index += 1
    return spans
_SECTION_RE = re.compile(
    re.escape(B)
    + "(?:section|subsection)"
    + B
    + "*?"
    + re.escape("{")
    + "([^{}]*)"
    + re.escape("}")
)
_WRAPPED_RE = re.compile(
    re.escape(B)
    + "(?:texttt|emph)"
    + re.escape("{")
    + "([A-Za-z0-9_]+)"
    + re.escape("}")
)
_TOKEN_CANDIDATE_RE = re.compile("[A-Za-z][A-Za-z0-9_]*")


def _dataset_files(dataset: str | Sequence[str] | None) -> list[Path]:
    """The hand-written registry files read for ``dataset`` (None: all of them).

    Phase 1j batch 54b (the note's point 5): while a run registry is active no
    hand-written file is read, for a name or for none. The resolver checks the
    name with no parse (another dataset's is refused) and no file is listed;
    sites 5 and 6 take the run registry from the resolver before they come
    here. With none active the files are listed as before.
    """
    if registry_resolver.active_for_name(dataset) is not None:
        return []
    if dataset is None:
        files = sorted(REGISTRY_DIR.glob("*.yaml"))
        # The HSLS registry is the primary one for the dev specs; load it last
        # so its labels win on a name shared with another dataset.
        files.sort(key=lambda path: (path.stem == "hsls09_public", path.stem))
        return files
    names = [dataset] if isinstance(dataset, str) else list(dataset)
    files = []
    for name in names:
        candidate = REGISTRY_DIR / (str(name) + ".yaml")
        if candidate.is_file():
            files.append(candidate)
    return files


_VARIABLE_NAME_RE = re.compile("^[A-Z][A-Z0-9_]{1,}$")


def _registry_pairs(node: Any) -> Iterable[tuple[str, str, bool]]:
    """(variable name, label, derived) for real survey variables only.

    The registry also carries category values ("female", "correct", "cohort")
    as name/label pairs; those are ordinary English words and must never be
    rewritten in prose. A variable name is an upper-case code (X1SES, BYMATHSE,
    W1STUDENT) or a flagged derived name (dropout_derived).
    """
    if isinstance(node, dict):
        name = node.get("name")
        label = node.get("label")
        derived = bool(node.get("derived"))
        if (
            isinstance(name, str)
            and isinstance(label, str)
            and label.strip()
            and (_VARIABLE_NAME_RE.match(name.strip()) or derived)
        ):
            yield name.strip(), label.strip(), derived
        for value in node.values():
            yield from _registry_pairs(value)
    elif isinstance(node, list):
        for value in node:
            yield from _registry_pairs(value)


_REGISTRY_CACHE: dict[tuple[str, ...], dict[str, str]] = {}


def _reader_registry_label(variable: str, registry_label: str) -> str:
    """The ONE reader label for a registry variable (src/reader_labels.py).

    Phase 1i I11/I23: the normalisation rule (wave prefix, "Scale of
    student's" frame, NCES abbreviations, embedded raw codes) lives in
    src.reader_labels; this module must not duplicate it. A failure keeps the
    raw registry label rather than losing the paper.
    """
    try:
        from src.reader_labels import reader_label

        return reader_label(variable, registry_label) or registry_label
    except Exception:  # noqa: BLE001 - labels are presentation, never fatal
        return registry_label


def _registry_extra_labels(payload: dict) -> dict[str, str]:
    """Item-bank wording and survey-weight names as reader labels.

    Phase 1i round 1 (raw identifier producer fix): the registry carries item
    wordings ("confidence in doing an excellent job on tests") and the survey
    weight variables (W1STUDENT), and the Writer printed the raw codes
    instead. The wording/weight name is formatted by the ONE label producer,
    src.reader_labels.reader_label, exactly like every variable label.
    """
    labels: dict[str, str] = {}
    from src.reader_labels import reader_label

    item_banks = payload.get("item_banks") or {}
    for bank in item_banks.values() if isinstance(item_banks, dict) else ():
        item_labels = bank.get("item_labels") if isinstance(bank, dict) else None
        if not isinstance(item_labels, dict):
            continue
        for code, wording in item_labels.items():
            if isinstance(code, str) and isinstance(wording, str) and wording.strip():
                labels[code] = str(reader_label(item_wording=wording)).strip()
    weights = ((payload.get("survey_design") or {}).get("weights") or {})
    if not isinstance(weights, dict):
        return labels
    wave_labels: dict[str, str] = {}
    waves = payload.get("waves") or {}
    for key, wave in waves.items() if isinstance(waves, dict) else ():
        if not isinstance(wave, dict):
            continue
        for token in re.split(r"[/,\s]+", str(wave.get("prefix") or "")):
            if token:
                wave_labels[token] = str(wave.get("label") or key)
    primary = str(weights.get("primary_weight") or "")
    for code in weights.get("variables") or []:
        if not isinstance(code, str):
            continue
        match = re.match(r"([A-Z][0-9])STUDENT$", code)
        if not match:
            continue
        wave = wave_labels.get(match.group(1), match.group(1))
        kind = "full-sample" if code == primary else "sample"
        labels[code] = _reader_registry_label(
            code, wave + " " + kind + " student analysis weight"
        )
    return labels


#: Phase 1j batch 54b (R3): the label caches key a run registry by its sha256,
#: as (_RUN_REGISTRY_KEY, sha256). Every key made from hand-written files is a
#: tuple of paths that end in ".yaml" (or the empty tuple), so the two kinds
#: never meet: an entry made with no run registry active is never served while
#: one is active, nor the reverse, and two runs whose registries share a path
#: never share labels.
_RUN_REGISTRY_KEY = "run registry sha256"


def _run_registry(
    dataset: str | Sequence[str] | None,
) -> registry_resolver.ActiveRegistry | None:
    """Sites 5 and 6 (batch 54b): the active run registry's record, checked, or None.

    None when no run registry is active: the site runs its present code. While
    one is active the resolver applies its rules with no parse
    (registry_resolver.active_for_name; S1 of 54b's diff review): the site's
    own name or no name (the note's point 5) gives the record, and another
    name, an empty one or a list of names is refused. The site then looks in
    its cache by _run_cache_key and parses the registry only on a miss.
    """
    return registry_resolver.active_for_name(dataset)


def _run_cache_key(current: registry_resolver.ActiveRegistry) -> tuple[str, ...]:
    """R3: the cache key of a run registry, by the sha256 of its checked bytes."""
    return (_RUN_REGISTRY_KEY, current.sha256)


def _add_variable_labels(labels: dict[str, str], payload: dict) -> None:
    """Site 5's handling of one parsed registry.

    Moved unchanged out of load_registry_labels in batch 54b, so that a run
    registry is labelled exactly as a hand-written one.
    """
    for name, label, _derived in _registry_pairs(payload.get("variables")):
        labels[name] = _reader_registry_label(name, label)
    labels.update(_registry_extra_labels(payload))


def _generated_survey_design_labels(payload: dict) -> dict[str, str]:
    """Survey-design identifier labels for an active generated run registry (B64-2a/S2)."""
    labels: dict[str, str] = {}
    sd = payload.get("survey_design")
    if not isinstance(sd, dict):
        return labels
    id_var = str(sd.get("id_variable") or "").strip()
    if id_var and _VARIABLE_NAME_RE.match(id_var):
        labels[id_var] = "student identifier"
    stratum_var = str(sd.get("stratum_var") or "").strip()
    if stratum_var and _VARIABLE_NAME_RE.match(stratum_var):
        labels[stratum_var] = "sampling stratum identifier"
    cluster = sd.get("cluster")
    if isinstance(cluster, dict):
        c_var = str(cluster.get("id_variable") or "").strip()
        c_unit = str(cluster.get("unit") or "school").strip().lower() or "school"
        if c_var and _VARIABLE_NAME_RE.match(c_var):
            labels[c_var] = f"{c_unit} identifier"
    weights = sd.get("weights")
    weight_codes: list[str] = []
    if isinstance(weights, dict):
        if weights.get("primary_weight"):
            weight_codes.append(str(weights["primary_weight"]).strip())
        for w_code in weights.get("variables") or []:
            if isinstance(w_code, str) and w_code.strip():
                weight_codes.append(w_code.strip())
    if sd.get("documented_primary_weight"):
        weight_codes.append(str(sd["documented_primary_weight"]).strip())
    for w_code in weight_codes:
        if w_code and _VARIABLE_NAME_RE.match(w_code):
            labels.setdefault(w_code, "sampling weight")
    return labels


def _generated_item_bank_stems(payload: dict) -> dict[str, str]:
    """Shared Q-indexed or single-letter item-bank stems -> lower-case bank display name."""
    stems: dict[str, str] = {}
    item_banks = payload.get("item_banks")
    if not isinstance(item_banks, dict):
        return stems
    for bank in item_banks.values():
        if not isinstance(bank, dict):
            continue
        raw_items = list(bank.get("items") or ())
        if not raw_items and isinstance(bank.get("item_labels"), dict):
            raw_items = list(bank["item_labels"].keys())
        counts: dict[str, int] = {}
        for raw_code in raw_items:
            code = str(raw_code or "").strip()
            m_q = re.match(r"^([A-Z]{2,}\d{2,})Q\d+[A-Z0-9]*$", code)
            if m_q:
                stem = m_q.group(1)
                counts[stem] = counts.get(stem, 0) + 1
        disp = str(bank.get("display_name") or "").strip().lower() or "target"
        for stem, cnt in counts.items():
            if cnt >= 2 and len(stem) >= 4:
                stems[stem] = disp
    return stems


def load_registry_labels(
    dataset: str | Sequence[str] | None = None,
) -> dict[str, str]:
    """variable/derived name -> registry label for the run's dataset.

    Phase 1j batch 54b (site 5): while a run registry is active its labels
    come from it, with the same handling (_add_variable_labels), cached under
    its sha256 (R3); no hand-written file is read. The resolver's rules come
    first, with no parse, on every call; the cache is looked up next, and the
    registry (served from memory) is parsed only on a miss (S1 of 54b's diff
    review). With none active the present code runs.
    """
    import yaml

    current = _run_registry(dataset)
    if current is not None:
        run_key = _run_cache_key(current)
        if run_key in _REGISTRY_CACHE:
            return dict(_REGISTRY_CACHE[run_key])
        run_labels: dict[str, str] = {}
        parsed_content = current.content()
        _add_variable_labels(run_labels, parsed_content)
        for sd_code, sd_label in _generated_survey_design_labels(parsed_content).items():
            run_labels.setdefault(sd_code, sd_label)
        _REGISTRY_CACHE[run_key] = run_labels
        return dict(run_labels)
    files = _dataset_files(dataset)
    key = tuple(str(path) for path in files)
    if key in _REGISTRY_CACHE:
        return dict(_REGISTRY_CACHE[key])
    labels: dict[str, str] = {}
    for path in files:
        try:
            payload = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        except (OSError, ValueError):
            continue
        _add_variable_labels(labels, payload)
    _REGISTRY_CACHE[key] = labels
    return dict(labels)


def registry_label(
    name: str, dataset: str | Sequence[str] | None = None
) -> str | None:
    return load_registry_labels(dataset).get(str(name))


_ITEM_LABEL_CACHE: dict[tuple[str, ...], dict[str, str]] = {}


def _add_item_labels(labels: dict[str, str], payload: dict) -> None:
    """Site 6's handling of one parsed registry.

    Moved unchanged out of _item_code_labels in batch 54b, so that a run
    registry's item wording is read exactly as a hand-written one's.
    """
    item_banks = payload.get("item_banks") or {}
    for bank in item_banks.values() if isinstance(item_banks, dict) else ():
        item_labels = bank.get("item_labels") if isinstance(bank, dict) else None
        if not isinstance(item_labels, dict):
            continue
        for code, wording in item_labels.items():
            if isinstance(code, str) and isinstance(wording, str) and wording.strip():
                labels[code] = " ".join(str(wording).split())


def _item_code_labels(dataset: str | Sequence[str] | None) -> dict[str, str]:
    """item-bank code -> its registry item wording (one label producer).

    Phase 1j batch 54b (site 6): as load_registry_labels, from the run
    registry while one is active (_add_item_labels), cached under its sha256
    (R3), the rules first and the parse only on a miss (S1); no hand-written
    file is read. With none active the present code runs.
    """
    import yaml

    current = _run_registry(dataset)
    if current is not None:
        run_key = _run_cache_key(current)
        if run_key in _ITEM_LABEL_CACHE:
            return dict(_ITEM_LABEL_CACHE[run_key])
        run_labels: dict[str, str] = {}
        _add_item_labels(run_labels, current.content())
        _ITEM_LABEL_CACHE[run_key] = run_labels
        return dict(run_labels)
    files = _dataset_files(dataset)
    key = tuple(str(path) for path in files)
    if key in _ITEM_LABEL_CACHE:
        return dict(_ITEM_LABEL_CACHE[key])
    labels: dict[str, str] = {}
    for path in files:
        try:
            payload = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        except (OSError, ValueError):
            continue
        _add_item_labels(labels, payload)
    _ITEM_LABEL_CACHE[key] = labels
    return dict(labels)


#: Sections whose parentheticals follow an item wording (Measures / Method).
_MEASURES_TITLE_WORDS = ("method", "measure", "instrument")


def clean_item_codes_in_prose(
    paper_tex: str, *, dataset: str | Sequence[str] | None = None
) -> tuple[str, dict[str, Any]]:
    """Write item-bank codes out as their registry wording (Phase 1i round 1).

    The Writer printed item codes (S1MTESTS, S1MPERSON1, ...) in reader prose:
    in Measures parentheticals after the wording, and inline in Limitations /
    Analytic Strategy. The item wording is registry data (item_banks.
    item_labels), formatted by the one reader-label producer. Rules:

    * a parenthetical that contains only item codes in a Measures/Method
      section is dropped: the sentence already states the items;
    * any other item code is replaced by its wording;
    * protected spans (math, citations, tables, the variables table) are
      never touched, and the raw codes-table exception is kept.

    Deterministic and idempotent; returns (text, record).
    """
    tex = str(paper_tex or "")
    record: dict[str, Any] = {"ran": False, "n_parentheticals_dropped": 0, "n_codes_replaced": 0, "by_code": {}}
    item_labels = _item_code_labels(dataset)
    if not tex or not item_labels:
        record["why"] = "no item wording available"
        return tex, record
    record["ran"] = True
    protected = _protected_ranges(tex)
    section_matches = list(_SECTION_RE.finditer(tex))
    section_starts = [match.start() for match in section_matches]
    section_titles = [match.group(1).strip() for match in section_matches]

    # Pass A: drop parentheticals that carry item codes only, in Measures/Method.
    paren_re = re.compile(r"[ \t]{0,2}\(([^()\n]*)\)")
    pieces: list[str] = []
    cursor = 0
    for match in paren_re.finditer(tex):
        if _is_protected(protected, match.start(), match.end()):
            continue
        codes = [part.strip() for part in match.group(1).split(",")]
        if not codes or any(code not in item_labels for code in codes):
            continue
        section = _section_title_at(section_starts, section_titles, match.start()).lower()
        if not any(word in section for word in _MEASURES_TITLE_WORDS):
            continue
        # Only a bare (CODE, CODE) list is dropped; a parenthetical with prose
        # is left for pass B to rewrite code by code.
        if any(not re.fullmatch(r"[A-Z][A-Z0-9_]+", code) for code in codes):
            continue
        pieces.append(tex[cursor:match.start()])
        pieces.append("")
        cursor = match.end()
        record["n_parentheticals_dropped"] += 1
        for code in codes:
            record["by_code"].setdefault(code, {"wording": item_labels[code], "count": 0})
    if record["n_parentheticals_dropped"]:
        pieces.append(tex[cursor:])
        tex = "".join(pieces)

    # Pass B: every remaining item code becomes its wording.
    protected = _protected_ranges(tex)
    tokens = sorted(item_labels, key=len, reverse=True)
    token_re = re.compile(r"(?<![A-Za-z0-9_])(" + "|".join(re.escape(token) for token in tokens) + r")(?![A-Za-z0-9_])")
    pieces = []
    cursor = 0
    for match in token_re.finditer(tex):
        if _is_protected(protected, match.start(), match.end()):
            continue
        code = match.group(1)
        wording = item_labels[code]
        if _sentence_initial(tex, match.start()):
            wording = wording[:1].upper() + wording[1:]
        pieces.append(tex[cursor:match.start()])
        pieces.append(_escape_label(wording))
        cursor = match.end()
        record["n_codes_replaced"] += 1
        record["by_code"].setdefault(code, {"wording": item_labels[code], "count": 0})
        record["by_code"][code]["count"] += 1
    if record["n_codes_replaced"]:
        pieces.append(tex[cursor:])
        tex = "".join(pieces)

    # Pass C: an item-bank family stem (BYS89 for BYS89A/B/L/R/U) is not a
    # reader label either; deleting it leaves the grammatical phrase
    # ("the five BYS89 items" -> "the five items"). Only stems derived from
    # one-letter-suffixed item codes are touched.
    stems: set[str] = set()
    for code in item_labels:
        match = re.fullmatch(r"([A-Z]+[0-9]+)[A-Z]", code)
        if match:
            stems.add(match.group(1))
    if stems:
        protected = _protected_ranges(tex)
        stem_re = re.compile(
            r"[ \t]{0,2}\b(?:" + "|".join(sorted(map(re.escape, stems), key=len, reverse=True)) + r")\b"
        )
        pieces = []
        cursor = 0
        for match in stem_re.finditer(tex):
            if _is_protected(protected, match.start(), match.end()):
                continue
            pieces.append(tex[cursor:match.start()])
            pieces.append("")
            cursor = match.end()
            # do not leave a double space behind ("five  items"); never touch a
            # protected span to do it
            if (
                cursor < len(tex)
                and tex[cursor] == " "
                and match.start() > 0
                and tex[match.start() - 1] == " "
            ):
                cursor += 1
            record["n_family_stems_dropped"] = int(record.get("n_family_stems_dropped") or 0) + 1
        if cursor:
            pieces.append(tex[cursor:])
            tex = "".join(pieces)

    # Pass D (Batch 64 B64-2a / S2): on an active generated run registry, clean
    # shared Q-indexed item-bank stems (e.g. ST292 for ST292Q01JA..ST292Q06JA).
    current_reg = _run_registry(dataset)
    if current_reg is not None:
        q_stems = _generated_item_bank_stems(current_reg.content())
        noun_tail = (
            r"(?:items?|scales?|scores?|batter(?:y|ies)|constructs?|"
            r"instruments?|subscales?|measures?|indicators?|forms?|questions?|"
            r"data|responses?|analyses|analysis|models?|samples?|subsamples?|waves?)\b"
        )
        for stem in sorted(q_stems, key=len, reverse=True):
            bank_disp = q_stems[stem]
            esc_stem = re.escape(stem)
            # D1: parenthetical (STEM)
            protected = _protected_ranges(tex)
            paren_stem_re = re.compile(r"[ \t]{0,2}\(" + esc_stem + r"\)")
            pieces = []
            cursor = 0
            for match in paren_stem_re.finditer(tex):
                if _is_protected(protected, match.start(), match.end()):
                    continue
                pieces.append(tex[cursor:match.start()])
                cursor = match.end()
                record["n_parentheticals_dropped"] += 1
            if cursor:
                pieces.append(tex[cursor:])
                tex = "".join(pieces)

            # D2: preposition + standalone STEM -> preposition + the <bank> scale
            protected = _protected_ranges(tex)
            prep_stem_re = re.compile(
                r"\b(for|on|of|in|to|from|across)\s+(?:the\s+)?"
                + esc_stem
                + r"\b(?!\s+(?:[A-Za-z0-9-]+\s+){0,3}"
                + noun_tail
                + r")(?=[,.;:!?)]|$|\s+(?:in|on|at|across|within|among|between|"
                + r"under|with|without|by|from|to|for|and|or|but|as|is|was|are|"
                + r"were|has|have|had)\b)",
                re.IGNORECASE,
            )
            pieces = []
            cursor = 0
            for match in prep_stem_re.finditer(tex):
                if _is_protected(protected, match.start(), match.end()):
                    continue
                prep = match.group(1)
                replacement = _escape_label(f"{prep} the {bank_disp} scale")
                pieces.append(tex[cursor:match.start()])
                pieces.append(replacement)
                cursor = match.end()
                record["n_codes_replaced"] += 1
                record["by_code"].setdefault(
                    stem, {"wording": f"the {bank_disp} scale", "count": 0}
                )
                record["by_code"][stem]["count"] += 1
            if cursor:
                pieces.append(tex[cursor:])
                tex = "".join(pieces)

            # D3: remaining bare STEM ("six ST292 items" -> "six items", etc.)
            protected = _protected_ranges(tex)
            bare_stem_re = re.compile(r"[ \t]{0,2}\b" + esc_stem + r"\b")
            pieces = []
            cursor = 0
            for match in bare_stem_re.finditer(tex):
                if _is_protected(protected, match.start(), match.end()):
                    continue
                pieces.append(tex[cursor:match.start()])
                cursor = match.end()
                if (
                    cursor < len(tex)
                    and tex[cursor] == " "
                    and match.start() > 0
                    and tex[match.start() - 1] == " "
                ):
                    cursor += 1
                record["n_family_stems_dropped"] = (
                    int(record.get("n_family_stems_dropped") or 0) + 1
                )
            if cursor:
                pieces.append(tex[cursor:])
                tex = _cleanup_removal_spacing("".join(pieces))
    return tex, record


def _humanise(identifier: str) -> str:
    token = str(identifier or "")
    token = re.sub("(?<=[a-z0-9])(?=[A-Z])", " ", token)
    token = token.replace("_", " ")
    token = re.sub(B + "s+", " ", token).strip()
    return token.lower()


def _result_leaf_labels(results: Any) -> dict[str, str]:
    """Result-key leaves that carry an underscore become written-out labels."""
    labels: dict[str, str] = {}
    if not isinstance(results, dict):
        return labels

    def walk(node: Any, depth: int = 0) -> None:
        if depth > 8:
            return
        if isinstance(node, dict):
            for key, value in node.items():
                token = str(key)
                if (
                    "_" in token
                    and len(token) >= 6
                    and not token.startswith("_")
                    and not token.isupper()
                    and re.fullmatch("[a-z][a-z0-9_]*", token)
                ):
                    labels.setdefault(token, _humanise(token))
                walk(value, depth + 1)
        elif isinstance(node, list):
            for value in node[:3]:
                walk(value, depth + 1)

    walk(results)
    return labels


_GENERATED_METHOD_VALUE_LABELS: dict[str, str] = {
    "available_rest_mean": "available-item rest mean",
    "complete_case": "complete-case rest score",
    "pairwise_present": "pairwise-present correlation",
    "listwise_complete": "listwise deletion",
}


def identifier_labels(
    results: Any = None, dataset: str | Sequence[str] | None = None
) -> dict[str, str]:
    """Every identifier and its written-out label for one run."""
    labels: dict[str, str] = {}
    labels.update(load_registry_labels(dataset))
    labels.update(MODEL_CLASS_LABELS)
    labels.update(ARGUMENT_LABELS)
    labels.update(RESULT_KEY_LABELS)
    if _run_registry(dataset) is not None:
        for m_key, m_lbl in _GENERATED_METHOD_VALUE_LABELS.items():
            labels.setdefault(m_key, m_lbl)
    labels.update(_result_leaf_labels(results))
    for token in _MODEL_KEEP:
        labels.pop(token, None)
    return labels


def key_label(
    key: str,
    *,
    results: Any = None,
    dataset: str | Sequence[str] | None = None,
    _precomputed_leaves: dict[str, str] | None = None,
    _precomputed_registry: dict[str, str] | None = None,
) -> str:
    """The Writer-table label for one result key (section 5.6)."""
    text = str(key or "").strip()
    if not text:
        return ""
    leaf = re.split("[.\\[]", text)[-1].strip(" ]")
    explicit = RESULT_KEY_LABELS.get(leaf)
    if explicit:
        return explicit
    leaves = _precomputed_leaves if _precomputed_leaves is not None else _result_leaf_labels(results)
    if leaf in leaves:
        return leaves[leaf]
    registry = _precomputed_registry if _precomputed_registry is not None else load_registry_labels(dataset)
    for part in text.replace("results.", "").replace("data_report.", "").split("."):
        label = registry.get(part)
        if label:
            return label
    return _humanise(leaf)


def _escape_label(label: str) -> str:
    return _ESCAPE_RE.sub(lambda match: B + match.group(1), str(label))


def _sentence_initial(text: str, position: int) -> bool:
    index = position - 1
    while index >= 0 and text[index] in " " + chr(9) + chr(10):
        index -= 1
    if index < 0:
        return True
    return text[index] in ".!?:("


def _cased_label(label: str, *, capitalise: bool) -> str:
    text = str(label)
    first = text.split(" ", 1)[0] if text else ""
    if capitalise:
        if text and text[0].islower():
            return text[0].upper() + text[1:]
        return text
    if not text:
        return text
    if _ACRONYM_RE.match(first) and (
        any(char.isdigit() for char in first) or first.isupper()
    ):
        return text
    if text[0].isupper():
        return text[0].lower() + text[1:]
    return text


def _section_title_at(
    starts: Sequence[int], titles: Sequence[str], position: int
) -> str:
    index = bisect.bisect_right(starts, position) - 1
    if 0 <= index < len(titles):
        return titles[index]
    return ""


def _inside_parenthetical(tex: str, start: int, end: int) -> bool:
    open_index = tex.rfind("(", 0, start)
    if open_index < 0:
        return False
    close_index = tex.rfind(")", 0, start)
    if close_index > open_index:
        return False
    close_after = tex.find(")", end)
    return close_after >= 0


def _protected_ranges(tex: str) -> list[tuple[int, int]]:
    ranges: list[tuple[int, int]] = list(_math_spans(tex))
    for pattern in _PROTECTED_INLINE:
        for match in pattern.finditer(tex):
            ranges.append((match.start(), match.end()))
    env_pattern = re.compile(
        re.escape(B + "begin")
        + re.escape("{")
        + "("
        + "|".join(re.escape(env) for env in _PROTECTED_ENVS)
        + ")"
        + re.escape("}")
    )
    for match in env_pattern.finditer(tex):
        env = match.group(1)
        close = re.compile(
            re.escape(B + "end") + re.escape("{") + re.escape(env) + re.escape("}")
        ).search(tex, match.end())
        if close:
            ranges.append((match.start(), close.end()))
    ranges.sort()
    return ranges


def _is_protected(ranges: Sequence[tuple[int, int]], start: int, end: int) -> bool:
    index = bisect.bisect_left(ranges, (start, -1))
    candidates = []
    if index > 0:
        candidates.append(ranges[index - 1])
    if index < len(ranges):
        candidates.append(ranges[index])
    return any(
        range_start <= start and end <= range_end
        for range_start, range_end in candidates
    )


def _cleanup_removal_spacing(tex: str) -> str:
    r"""Clean the sentence glue around removed machine tokens, decimal-safe.

    Phase 1h round-1 F6 (the number_spacing and table_text_mismatch causes): the
    first version ran re.sub(r" +([,.;:])", r"\1", tex) over the whole
    manuscript whenever a token was removed. That stripped the space before
    every period, including decimal points ("no more than .01" ->
    "no more than.01") and formatted table values ("< .001" -> "<.001"), so the
    released PDF disagreed with the table records. The cleanup is now scoped:

    * it never touches a protected span: val/cite/label/url keys, math,
      texttt, tables, figures and the bibliography are byte-identical (the
      token replacements already skip them; the cleanup must too);
    * a decimal point keeps its space: re.sub(r" +\.(?!\d)", ".", chunk) uses
      the same negative lookahead src/citations.py already uses;
    * only the sentence glue a removal can break is cleaned: doubled spaces,
      and a space before a comma, semicolon or colon.
    """
    ranges = _protected_ranges(tex)
    gen_active = registry_resolver.active() is not None

    def clean(chunk: str) -> str:
        chunk = re.sub(r"[ \t]{2,}", " ", chunk)
        if gen_active:
            chunk = re.sub(
                r";\s*the\s+(?:method|estimator|handling|procedure|option)\s+is\s+"
                r"(?:recorded|stored|logged)\s+as\s+(?=[,.;:])",
                "",
                chunk,
                flags=re.IGNORECASE,
            )
        chunk = re.sub(r" +([,;:])", r"\1", chunk)
        chunk = re.sub(r" +\.(?!\d)", ".", chunk)
        return chunk

    pieces: list[str] = []
    cursor = 0
    for start, end in ranges:
        if start < cursor:
            continue
        pieces.append(clean(tex[cursor:start]))
        pieces.append(tex[start:end])
        cursor = end
    pieces.append(clean(tex[cursor:]))
    return "".join(pieces)


def replace_identifiers_in_prose(
    paper_tex: str,
    *,
    results: Any = None,
    dataset: str | Sequence[str] | None = None,
) -> tuple[str, dict[str, Any]]:
    """Section 5.6: write identifiers out with their registry labels."""
    tex = str(paper_tex or "")
    record: dict[str, Any] = {
        "ran": False,
        "n_replaced": 0,
        "by_token": {},
        "n_kept_measures_parenthetical": 0,
        "n_kept_protected": 0,
    }
    if not tex:
        record["why"] = "empty manuscript"
        return tex, record
    # Phase 1i round 1: item-bank codes are raw identifiers in reader prose.
    # Rewrite them with their registry wording FIRST, so the generic label scan
    # does not keep (or half-replace) an item code in a Measures parenthetical.
    tex, item_record = clean_item_codes_in_prose(tex, dataset=dataset)
    record["item_codes"] = item_record
    current_reg = _run_registry(dataset)
    record["n_replaced"] += int(item_record.get("n_codes_replaced") or 0)
    if current_reg is not None:
        record["n_replaced"] += (
            int(item_record.get("n_parentheticals_dropped") or 0)
            + int(item_record.get("n_family_stems_dropped") or 0)
        )
    labels = identifier_labels(results, dataset)
    if not labels:
        record["why"] = "no registry labels available"
        return tex, record
    record["ran"] = True
    generated_design_codes: set[str] = set()
    if current_reg is not None:
        generated_design_codes = set(
            _generated_survey_design_labels(current_reg.content())
        )
        # Unwrap \varname{CODE} and unescape CODE\_REST for known active-registry
        # codes outside protected spans so prose code leaks are caught cleanly.
        protected_pre = _protected_ranges(tex)
        varname_re = re.compile(re.escape(B + "varname{") + r"([A-Za-z0-9_\\]+)\}")
        pieces_pre: list[str] = []
        cur_pre = 0
        for m_vn in varname_re.finditer(tex):
            if _is_protected(protected_pre, m_vn.start(), m_vn.end()):
                continue
            inner = m_vn.group(1).replace(B + "_", "_")
            if inner in labels:
                pieces_pre.append(tex[cur_pre:m_vn.start()])
                pieces_pre.append(inner)
                cur_pre = m_vn.end()
        if cur_pre:
            pieces_pre.append(tex[cur_pre:])
            tex = "".join(pieces_pre)

        escaped_codes = [c for c in labels if "_" in c and _VARIABLE_NAME_RE.match(c)]
        if escaped_codes:
            protected_pre = _protected_ranges(tex)
            esc_alt = "|".join(
                re.escape(c.replace("_", B + "_"))
                for c in sorted(escaped_codes, key=len, reverse=True)
            )
            esc_re = re.compile(r"(?<![A-Za-z0-9_])(" + esc_alt + r")(?![A-Za-z0-9_])")
            pieces_pre = []
            cur_pre = 0
            for m_ec in esc_re.finditer(tex):
                if _is_protected(protected_pre, m_ec.start(), m_ec.end()):
                    continue
                pieces_pre.append(tex[cur_pre:m_ec.start()])
                pieces_pre.append(m_ec.group(1).replace(B + "_", "_"))
                cur_pre = m_ec.end()
            if cur_pre:
                pieces_pre.append(tex[cur_pre:])
                tex = "".join(pieces_pre)

        # Drop redundant parenthetical (CODE) after its own label or an ID/weight noun
        # without adding CODE to by_token (M4: by_token only records labels written).
        if generated_design_codes:
            protected_pre = _protected_ranges(tex)
            sd_alt = "|".join(
                re.escape(c) for c in sorted(generated_design_codes, key=len, reverse=True)
            )
            paren_sd_re = re.compile(
                r"[ \t]{0,2}\((?:\\(?:texttt|emph)\{)?(" + sd_alt + r")\}?\)"
            )
            pieces_pre = []
            cur_pre = 0
            for m_sd in paren_sd_re.finditer(tex):
                if _is_protected(protected_pre, m_sd.start(), m_sd.end()):
                    continue
                before_sd = tex[max(0, m_sd.start() - 48):m_sd.start()].lower()
                sd_lbl = str(labels.get(m_sd.group(1)) or "").lower()
                if (sd_lbl and sd_lbl in before_sd) or re.search(
                    r"\b(?:identifier|id|column|variable|weight|stratum|cluster)s?\s*$",
                    before_sd,
                ):
                    pieces_pre.append(tex[cur_pre:m_sd.start()])
                    cur_pre = m_sd.end()
                    record["n_parentheticals_dropped"] = (
                        int(record.get("n_parentheticals_dropped") or 0) + 1
                    )
                    record["n_replaced"] += 1
            if cur_pre:
                pieces_pre.append(tex[cur_pre:])
                tex = "".join(pieces_pre)

    protected = _protected_ranges(tex)
    section_matches = list(_SECTION_RE.finditer(tex))
    section_starts = [match.start() for match in section_matches]
    section_titles = [match.group(1).strip() for match in section_matches]
    seen_first_mention: set[tuple[str, str]] = set()

    def _replace(match: re.Match[str], wrapped: bool) -> str:
        token = match.group(1) if wrapped else match.group(0)
        label = labels.get(token)
        if label is None:
            return match.group(0)
        start, end = match.start(), match.end()
        if _is_protected(protected, start, end):
            record["n_kept_protected"] += 1
            return match.group(0)
        section = _section_title_at(section_starts, section_titles, start)
        lowered_section = section.lower()
        in_measures = (
            any(word in lowered_section for word in MEASURES_SECTION_KEYWORDS)
            and token not in generated_design_codes
        )
        if in_measures and _inside_parenthetical(tex, start, end):
            record["n_kept_measures_parenthetical"] += 1
            return match.group(0)
        key = (section, token)
        first = key not in seen_first_mention
        seen_first_mention.add(key)
        if in_measures and not first:
            record["n_kept_measures_parenthetical"] += 1
            return match.group(0)
        replacement = _escape_label(
            _cased_label(label, capitalise=_sentence_initial(tex, start))
        )
        entry = record["by_token"].setdefault(
            token, {"label": label, "count": 0, "sections": []}
        )
        entry["count"] += 1
        if section not in entry["sections"]:
            entry["sections"].append(section)
        record["n_replaced"] += 1
        return replacement

    def _scan(text: str) -> str:
        output: list[str] = []
        cursor = 0
        index = 0
        while index < len(text):
            char = text[index]
            if char == B:
                match = _WRAPPED_RE.match(text, index)
                if match and labels.get(match.group(1)):
                    output.append(text[cursor:index])
                    output.append(_replace(match, True))
                    index = match.end()
                    cursor = index
                    continue
                index += 1
                if index < len(text):
                    index += 1
                continue
            if char.isalpha():
                match = _TOKEN_CANDIDATE_RE.match(text, index)
                if match and labels.get(match.group(0)):
                    output.append(text[cursor:index])
                    output.append(_replace(match, False))
                    index = match.end()
                    cursor = index
                    continue
                index = match.end() if match else index + 1
                continue
            index += 1
        output.append(text[cursor:])
        return "".join(output)

    edited = _scan(tex)
    record["n_tokens_replaced"] = len(record["by_token"])
    return edited, record

#: Software-internal names that are code identifiers under section 1 even
#: without snake_case: the sensitivity-analysis integrator exposes "refuters"
#: by name in results.json, and a Writer that copies them prints software
#: runtime talk in reader prose (smoke cell p1f_rev2_x1mtheff_x4college_r1
#: blocked on "The random-common-cause refuter"). These are deterministic
#: repairs of reader prose, applied before the release checks like the
#: registry labels above.
_RUNTIME_PHRASES: tuple[tuple[re.Pattern[str], str], ...] = tuple(
    (re.compile(pattern, re.IGNORECASE), replacement)
    for pattern, replacement in (
        (
            r"\bthe random[- ]common[- ]cause refuters?\b",
            "a sensitivity analysis that adds a random common cause",
        ),
        (
            r"\bthe placebo[- ]treatment refuters?\b",
            "a placebo-treatment sensitivity analysis",
        ),
        # The fix trial (2026-11-10): the release check reads "the placebo
        # refuter" as runtime talk too, but only the longer form above was
        # rewritten, so round 2's x1mtheff_itr was blocked on "The placebo
        # refuter returned ...". With this entry every form that check names
        # (sensitivity, placebo, random-common-cause, data-subset,
        # unobserved-confounding) is rewritten here.
        (
            r"\bthe placebo refuters?\b",
            "a placebo-treatment sensitivity analysis",
        ),
        (
            r"\bthe data[- ]subset refuters?\b",
            "a data-subset sensitivity analysis",
        ),
        (
            r"\bthe unobserved[- ]confounding refuters?\b",
            "an unobserved-confounding sensitivity analysis",
        ),
        (
            r"\bthe (?:sensitivity|robustness|identification) refuters?\b",
            "a sensitivity analysis",
        ),
        # Phase 1i round-1 fix: pipeline-vocabulary words the Writer still used
        # in their analysis-tool sense. Each rewrite changes only the
        # analysis-set sense; the ordinary English/psychometric senses are
        # filtered by the prose detector, not rewritten here.
        (
            r"\b(?:a |the )?certified (?:Python[- ]to[- ]R|R|Python) bridge\b",
            "a fixed analysis interface",
        ),
        (
            r"\bthe certified bridge\b",
            "the fixed analysis interface",
        ),
        (
            r"\bthe certified estimation path\b",
            "the fixed estimation path",
        ),
        (
            r"\bthe certified (?:analysis )?(?:path|wrapper)\b",
            "the fixed analysis interface",
        ),
        (
            r"\bthe four[- ]estimator battery\b",
            "the set of four estimators",
        ),
        (
            r"\ba four[- ]estimator battery\b",
            "a set of four estimators",
        ),
        (
            r"\ba battery of estimators\b",
            "a set of estimators",
        ),
        (
            r"\bthe estimator battery\b",
            "the set of estimators",
        ),
        (
            r"\boutside that battery\b",
            "outside that analysis set",
        ),
    )
)


def _capitalise_at_sentence_start(
    tex: str, start: int, replacement: str, matched: str = ""
) -> str:
    """Match the sentence case of the position a replacement lands in.

    Every phrase in _RUNTIME_PHRASES opens with a common word (the, a,
    outside, certified), so a capital at the start of the MATCHED text is the
    Writer's own sentence capital, and it is kept. The three characters before
    the match do not show every sentence start: after a heading, a table, an
    item or a blank line they end in a brace or a newline, and "The placebo
    refuter returned ..." became "a placebo-treatment sensitivity analysis
    returned ...", a lower-case sentence start that the release check blocks.
    """
    prefix = tex[max(0, start - 3) : start]
    stripped = prefix.rstrip()
    if (
        matched[:1].isupper()
        or stripped.endswith((".", "!", "?", ":"))
        or not stripped
    ):
        return replacement[:1].upper() + replacement[1:]
    return replacement


def replace_runtime_terms_in_prose(paper_tex: str) -> tuple[str, dict[str, Any]]:
    """Section 1/5.6: describe software-integration internals in plain prose.

    Idempotent; protected LaTeX spans are left alone. Returns the text and a
    record so finalize can put it in the transform chain and the report.
    """
    tex = str(paper_tex or "")
    record: dict[str, Any] = {"ran": False, "n_replaced": 0, "by_phrase": {}}
    if not tex:
        record["why"] = "empty manuscript"
        return tex, record
    record["ran"] = True
    for pattern, replacement in _RUNTIME_PHRASES:
        # The ranges are offsets into the text as it is NOW. An earlier
        # phrase's rewrite changes the length of the text, so ranges taken
        # once, before the loop, point at the wrong characters for every later
        # phrase: prose could be read as protected and left as it was.
        protected = _protected_ranges(tex)

        def _sub(match: re.Match[str]) -> str:
            if _is_protected(protected, match.start(), match.end()):
                return match.group(0)
            updated = _capitalise_at_sentence_start(
                tex, match.start(), replacement, match.group(0)
            )
            record["n_replaced"] += 1
            key = pattern.pattern
            record["by_phrase"][key] = record["by_phrase"].get(key, 0) + 1
            return updated

        tex = pattern.sub(_sub, tex)
    return tex, record


#: Machine tokens that must never reach reader prose even though no registry
#: label applies: a cell's own run id, output paths, and generic snake_case
#: parameter names. Phase 1f smoke cells wrote "... A prior run in this
#: research program, p1f_rev2_x1mtheff_x4college_r1, posed ..." (writer leak)
#: and a parameter name in a sentence; the code_identifier_in_prose check fired
#: on both and blocked the cell, correctly.
_MACHINE_TOKEN_PATTERNS: tuple[tuple[re.Pattern[str], str, bool], ...] = (
    (
        re.compile(
            r"A prior run in this research program,\s*(?:the\s+)?"
            r"p[0-9][a-z]?(?:\\?_rev\d+)(?:\\?_[A-Za-z0-9]+)*"
            r"(?:\\?_r\d+)?,?",
            re.IGNORECASE,
        ),
        "A prior study in this research program",
        True,
    ),
    (
        re.compile(
            r"\b(?:output/)?p[0-9][a-z]?(?:\\?_rev\d+)(?:\\?_[A-Za-z0-9]+)*"
            r"(?:\\?_r\d+)?\b"
        ),
        "an earlier study",
        False,
    ),
    (
        re.compile(r"\boutput/[A-Za-z0-9_./\\\\-]+"),
        "the analysis workspace",
        False,
    ),
    (
        re.compile(r"\brun_\d{8}_\d{6}\b"),
        "an earlier study",
        False,
    ),
)

#: A snake_case token (raw or LaTeX-escaped) in prose: name the quantity in
#: words. Protected spans (`\val`, `\cite`, `\label`, ...) are untouched.
_SNAKE_TOKEN_RE = re.compile(r"\b([a-z][a-z0-9]*)((?:\\?_[a-z0-9]+)+)\b")


def _machine_words(identifier: str) -> str:
    """Reader words for a snake_case identifier: no machine token survives."""
    plain = identifier.replace(B + "_", "_")
    parts = [part for part in plain.split("_") if part]
    # Drop the survey column code prefix (x1_, x3_, s1_, by_, f1_).
    if parts and re.fullmatch(r"(?:x[0-9]|s[0-9]|by|f[0-9]|p[0-9])[a-z]?", parts[0]):
        parts = parts[1:]
    if not parts:
        return ""
    replacement = " ".join(parts)
    replacement = re.sub(r"\s+", " ", replacement).strip()
    return replacement


def replace_machine_tokens_in_prose(
    paper_tex: str,
    display_titles: dict[str, str] | None = None,
    labels: dict[str, str] | None = None,
) -> tuple[str, dict[str, Any]]:
    r"""Section 1/5.6 (Phase 1h J28): registry label or removal, never a respell.

    Phase 1g I27 replaced the 1f respelling with another one: the DRP Writer
    text \texttt{dropout\_derived} reached the page as \emph{dropout derived}
    (invented words, emphasis where a variable was), and the scan rewrote
    inside math mode: $\ell_1$ became $\ell 1$ (the ITR paper.tex:188 defect).
    The owner's rule for the repair is now:

    * a registered display title when the token is a display id;
    * otherwise the identifier's registry label (dropout_derived ->
      "high school non-completion indicator (derived)" from
      data_registry/datasets/hsls09_public.yaml);
    * otherwise remove the token. Never respell it, never wrap it in emphasis,
      never touch math mode.

    labels is the run's identifier-label map; finalize passes
    identifier_labels(results, dataset). When omitted the registry labels are
    loaded directly, so the function is deterministic on its own.
    """
    tex = str(paper_tex or "")
    titles = {
        " ".join(str(key).replace("_", " ").split()).lower(): str(value)
        for key, value in (display_titles or {}).items()
    }
    record: dict[str, Any] = {"ran": False, "n_replaced": 0, "by_kind": {}}
    if not tex:
        record["why"] = "empty manuscript"
        return tex, record
    record["ran"] = True
    if labels is None:
        # Finalize passes identifier_labels(results, dataset); the standalone
        # default is the same label map without run-recorded result leaves, so
        # a curated label (sample weight, overall p-value, registry label) is
        # used and an unknown token is removed -- never mechanically respelt.
        labels = identifier_labels(None, None)
    protected = _protected_ranges(tex)

    def _display_title_for(token: str) -> str:
        key = " ".join(_machine_words(token).split()).lower()
        return titles.get(key) or titles.get(
            " ".join(token.replace(B + "_", "_").split("_")).lower()
        ) or ""

    def _label_for(token: str, start: int) -> str:
        label = str((labels or {}).get(token) or "").strip()
        if not label:
            return ""
        return _escape_label(
            _cased_label(label, capitalise=_sentence_initial(tex, start))
        )

    candidates: list[tuple[int, int, int, str, str]] = []
    for pattern, replacement, capitalise in _MACHINE_TOKEN_PATTERNS:
        for match in pattern.finditer(tex):
            candidates.append(
                (match.start(), match.end(), 0 if capitalise else 1, replacement, "run_id_or_path")
            )
    candidates.sort(key=lambda item: (item[0], item[2]))

    pieces: list[str] = []
    position = 0
    for start, end, _order, replacement, kind in candidates:
        if start < position:
            continue
        if _is_protected(protected, start, end):
            continue
        pieces.append(tex[position:start])
        pieces.append(
            _capitalise_at_sentence_start(tex, start, replacement)
            if _order == 0
            else replacement
        )
        position = end
        record["n_replaced"] += 1
        record["by_kind"][kind] = record["by_kind"].get(kind, 0) + 1
    pieces.append(tex[position:])
    tex = "".join(pieces)

    # The raw-variable-code preamble is not reader language either.
    tex = re.sub(r"(?i)\b(?:the\s+)?raw variable code\s+", "", tex)

    protected = _protected_ranges(tex)

    def _resolve(match: re.Match[str]) -> str:
        if _is_protected(protected, match.start(), match.end()):
            return match.group(0)
        token = match.group(0)
        title = _display_title_for(token)
        if title:
            record["n_replaced"] += 1
            record["by_kind"]["display_title"] = (
                record["by_kind"].get("display_title", 0) + 1
            )
            return title
        label = _label_for(token, match.start())
        record["n_replaced"] += 1
        if label:
            record["by_kind"]["registry_label"] = (
                record["by_kind"].get("registry_label", 0) + 1
            )
            return label
        record["by_kind"]["identifier_removed"] = (
            record["by_kind"].get("identifier_removed", 0) + 1
        )
        return ""

    # 	exttt{<machine token>} becomes the real words, not a respelling.
    texttt_display = re.compile(
        r"\\texttt\{([a-z][a-z0-9]*(?:\\?_[a-z0-9]+)+)\}"
    )

    def _texttt(match: re.Match[str]) -> str:
        if _is_protected(protected, match.start(), match.end()):
            return match.group(0)
        token = match.group(1).replace(B + "_", "_")
        record["n_replaced"] += 1
        title = _display_title_for(token)
        if title:
            record["by_kind"]["texttt_display_title"] = (
                record["by_kind"].get("texttt_display_title", 0) + 1
            )
            return title
        label = _label_for(token, match.start())
        if label:
            record["by_kind"]["texttt_registry_label"] = (
                record["by_kind"].get("texttt_registry_label", 0) + 1
            )
            return label
        record["by_kind"]["texttt_removed"] = (
            record["by_kind"].get("texttt_removed", 0) + 1
        )
        return ""

    tex = texttt_display.sub(_texttt, tex)
    protected = _protected_ranges(tex)
    tex = _SNAKE_TOKEN_RE.sub(_resolve, tex)
    if any(
        record["by_kind"].get(kind)
        for kind in ("identifier_removed", "texttt_removed")
    ):
        # Phase 1h round-1 F6: clean only the sentence glue, decimal-safe and
        # outside protected spans; a decimal point or a table float is never
        # rewritten (the round-1 cells lost ".01" spaces and "< .001" here).
        cleaned = _cleanup_removal_spacing(tex)
        if cleaned != tex:
            record["by_kind"]["cleanup"] = 1
            tex = cleaned
    return tex, record
