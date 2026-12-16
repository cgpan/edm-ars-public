"""Dataset stage (Phase 1j batch 59, J9; dataset stage parts 4, 6, and 7).

Given raw data files, technical documentation (PDF, ``.xlsx`` codebook, or
text/Markdown), a generated dataset name (``gen_...``), and a research
question, this stage:

1. Verifies the dataset name (``gen_...``, not hand-written) and output folder
   (never inside ``data_registry/``, ``data/raw/``, ``runs/fixtures/``, or any
   input data/doc folder) BEFORE creating directories or writing any byte.
2. Runs :mod:`src.dataset_reader` (part 5) and loads documentation via
   :mod:`src.dataset_docs` (``pdftotext`` + stdlib ``.xlsx``, zero installs).
3. Enforces the strict resume contract: if ``<stage_dir>/dataset_stage_report.json``
   already exists and matches the current inputs and file hashes, returns with
   zero model calls; refuses tampered files, symlinks, or mismatched inputs.
4. Strips every ``host_only`` count wrapper from the reader output and builds
   a compact, zero-data-row prompt for Call 1 (survey design reading) and
   Call 2 (question -> study kind, variables, and spec).
5. Host-verifies every model claim against cited documentation passages
   (:func:`src.dataset_docs.verify_passage`) and the file dictionary; verifies
   numeric counts against the documentation FIRST (zero formula fallback on
   counts or variable names) and only then against host-only reader counts.
6. Enforces current EDM-ARS scope limits plainly (single file, no joins, no
   multi-country stacking, no plausible-value variables, no replicate
   variance, no ``causal_did``, no one-wave ``prediction``, no dead variables
   with ``pct_missing >= 99%`` measured on the host with SPSS ``user_missing=True``).
7. Reuses :mod:`src.onboarding` (``FieldDraft``, ``TIER_DRAFT = 2``) and
   :mod:`src.ideation.feasibility` (``feasibility.screen``), staging candidate
   ``registry.yaml`` and ``research_spec.json`` in a temporary directory and
   validating through :func:`src.registry_resolver.read_given`,
   :func:`src.registry_resolver.activated`,
   :func:`src.main.load_locked_research_spec`, and ``feasibility.screen``
   BEFORE committing a single file to ``<stage_dir>``.
8. On any refusal with a valid (non-forbidden) ``<stage_dir>``, writes a plain
   ``run_outcome.md`` and terminal ``run_status.json`` (never a traceback,
   never partial ``registry.yaml``/``research_spec.json``) and exits ``2``.

Handoff to the pipeline::

    python -m src.main \\
      --run-registry <stage_dir>/registry.yaml \\
      --research-spec <stage_dir>/research_spec.json \\
      --output-dir <run_dir>

Batch 59 exercises this module strictly with a scripted/injectable model
callable (US$0, zero network/API calls). Live API wiring belongs to Batch 60
(J10, owner-gated).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
import tempfile
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Collection, Mapping, Optional, Sequence

import yaml

from src import analysis_engine
from src import cost as cost_mod
from src import dataset_docs
from src import dataset_reader
from src import derived_recipes
from src import item_tables
from src import onboarding
from src import registry_resolver
from src import run_guard
from src import run_outcome
from src import spss_extraction
from src import spss_files
from src import table_checks
from src.ideation import feasibility

__all__ = [
    "SCHEMA",
    "REPORT_FILE",
    "REGISTRY_FILE",
    "SPEC_FILE",
    "RUN_STATUS_FILE",
    "DEAD_MISSING_PCT",
    "LIVE_MAX_COST_USD",
    "LIVE_MAX_LLM_CALLS",
    "LIVE_DEFAULT_MAX_TOKENS",
    "SUPPORTED_TASK_TYPES",
    "ModelCaller",
    "DatasetStageStop",
    "StageResult",
    "check_stage_out_dir",
    "sanitize_reader_for_model",
    "assert_no_host_only_markers",
    "build_compact_variable_catalog",
    "verify_design_claims",
    "resolve_live_stage_model",
    "resolve_live_stage_limits",
    "make_live_deepseek_caller",
    "run_dataset_stage",
    "main",
]

SCHEMA = "edm-ars dataset_stage 1"
REPORT_FILE = "dataset_stage_report.json"
REGISTRY_FILE = registry_resolver.REGISTRY_FILE
SPEC_FILE = "research_spec.json"
RUN_STATUS_FILE = "run_status.json"
DEAD_MISSING_PCT = 99.0
LIVE_MAX_COST_USD = 0.25
LIVE_MAX_LLM_CALLS = 6
LIVE_DEFAULT_MAX_TOKENS = 8192
SUPPORTED_TASK_TYPES: frozenset[str] = frozenset(
    {"psychometrics", "causal_soo", "causal_itr", "prediction"}
)
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_WORD_RE = re.compile(r"[A-Za-z0-9_]{3,}")
_STOPWORDS: frozenset[str] = frozenset(
    {
        "the", "and", "for", "with", "that", "this", "from", "among", "using",
        "into", "across", "their", "what", "which", "how", "are", "was", "were",
        "does", "study", "analysis", "data", "dataset", "students", "student",
        "scale", "evaluate", "examine", "predict", "effect", "impact", "pisa",
        "timss", "2022", "2023", "united", "states", "usa",
    }
)
_UNIT_STOPWORDS: frozenset[str] = _STOPWORDS - {
    "student", "students", "school", "schools", "teacher", "teachers",
    "class", "classes", "item", "items", "child", "children", "pupil", "pupils",
}
_UNIT_MODIFIERS: frozenset[str] = frozenset(
    {
        "year", "years", "aged", "old", "first", "second", "third", "fourth",
        "fifth", "sixth", "seventh", "eighth", "ninth", "tenth", "eleventh",
        "twelfth", "grade", "grades", "secondary", "primary", "elementary",
        "middle", "high", "sampled", "participating", "eligible", "assessed",
        "enrolled", "target", "surveyed", "selected", "individual", "national",
        "international", "public", "private", "regular", "full", "time",
        "level", "unit", "units", "record", "records", "row", "rows",
        "observation", "observations", "file", "files", "per", "each", "one", "ones",
    }
)
_IRREGULAR_UNIT_FORMS: dict[str, tuple[str, ...]] = {
    "child": ("child", "children"),
    "children": ("child", "children"),
    "person": ("person", "persons", "people"),
    "persons": ("person", "persons", "people"),
    "people": ("person", "persons", "people"),
}


def _expand_unit_token_forms(
    tokens: Sequence[str],
    *,
    exclude_modifiers: bool = True,
) -> list[str]:
    """Expand unit-of-analysis nouns with safe singular/plural forms (B62-1, S1)."""
    candidates: list[str] = []
    for raw in tokens:
        tok = str(raw or "").strip().lower()
        if len(tok) < 3:
            continue
        candidates.append(tok)
        if tok in _IRREGULAR_UNIT_FORMS:
            candidates.extend(_IRREGULAR_UNIT_FORMS[tok])
            continue
        if not tok.endswith("s"):
            if len(tok) >= 4 and tok.endswith("y") and tok[-2] not in "aeiou":
                candidates.append(tok[:-1] + "ies")
            elif tok.endswith(("s", "x", "z", "ch", "sh")):
                candidates.append(tok + "es")
            else:
                candidates.append(tok + "s")
        elif tok.endswith(("ss", "us", "is")):
            candidates.append(tok + "es")
        elif tok.endswith("ies") and len(tok) > 4 and tok not in ("series", "species"):
            candidates.append(tok[:-3] + "y")
        elif tok == "campuses":
            candidates.append("campus")
        elif tok.endswith(("sses", "xes", "zes", "ches", "shes")) and len(tok) > 4:
            candidates.append(tok[:-2])
        elif len(tok) > 3:
            candidates.append(tok[:-1])
    out: list[str] = []
    seen: set[str] = set()
    for form in candidates:
        if len(form) < 3 or form in _UNIT_STOPWORDS:
            continue
        if exclude_modifiers and form in _UNIT_MODIFIERS:
            continue
        if form not in seen:
            seen.add(form)
            out.append(form)
    return out

ModelCaller = Callable[[str, str, str], str]


class DatasetStageStop(ValueError):
    """A plain, human-readable stop of the dataset stage (never a traceback)."""

    def __init__(
        self,
        reason: str,
        *,
        code: str = "stage_refused",
        forbidden_output: bool = False,
        task_type: Optional[str] = None,
    ) -> None:
        super().__init__(reason)
        self.reason = str(reason)
        self.code = str(code)
        self.forbidden_output = bool(forbidden_output)
        self.task_type = task_type


@dataclass(frozen=True)
class StageResult:
    """Result of a completed (or resumed) dataset stage run."""

    stage_dir: str
    dataset_name: str
    task_type: str
    registry_path: str
    spec_path: str
    report_path: str
    registry_sha256: str
    spec_sha256: str
    subset_rows: int
    resumed: bool = False
    model_calls_made: int = 0
    feasibility_verdict: str = "CLEAN"
    dropped_claims: tuple[dict[str, Any], ...] = ()
    formula_fallback_used: bool = False


# ---------------------------------------------------------------------------
# Path & output-folder guards (M1)
# ---------------------------------------------------------------------------


def _fixtures_folders(config: Optional[Mapping[str, Any]]) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = [
        ("runs/fixtures", os.path.abspath("runs/fixtures")),
        ("the project's runs/fixtures/", str(_PROJECT_ROOT / "runs" / "fixtures")),
    ]
    dedup: list[tuple[str, str]] = []
    seen: set[str] = set()
    for label, path in out:
        norm = os.path.normpath(path)
        if norm not in seen:
            seen.add(norm)
            dedup.append((label, path))
    return dedup


def _check_not_in_fixtures(stage_dir: str, config: Optional[Mapping[str, Any]]) -> None:
    named_run = os.path.normpath(os.path.abspath(stage_dir))
    resolved_run = os.path.realpath(stage_dir)
    walked = [
        registry_resolver._identity(folder)
        for folder in registry_resolver._existing_folders_up(named_run)
    ]
    for label, value in _fixtures_folders(config):
        named = os.path.normpath(os.path.abspath(value))
        resolved = os.path.realpath(value)
        for how, seen_run, seen_fix in (
            ("as named", named_run, named),
            ("as resolved", resolved_run, resolved),
        ):
            if registry_resolver._inside(seen_run, seen_fix):
                raise DatasetStageStop(
                    f"The stage output folder {named_run} is {label} ({seen_fix}) or "
                    f"lies inside it ({how}); the dataset stage writes nothing into "
                    "locked fixture folders. " + registry_resolver.START_TAIL,
                    code="forbidden_output_dir",
                    forbidden_output=True,
                )
        ident = registry_resolver._identity(named)
        if ident is not None and ident in walked:
            raise DatasetStageStop(
                f"The stage output folder {named_run} is {label} ({named}) or "
                "lies inside it (by identity); the dataset stage writes nothing into "
                "locked fixture folders. " + registry_resolver.START_TAIL,
                code="forbidden_output_dir",
                forbidden_output=True,
            )


def check_stage_out_dir(
    stage_dir: str | os.PathLike[str],
    *,
    data_files: Sequence[str | os.PathLike[str]],
    doc_files: Sequence[str | os.PathLike[str]],
    config: Optional[Mapping[str, Any]] = None,
) -> str:
    """Refuse forbidden output folders BEFORE creating any directory or writing any byte (M1)."""
    raw = os.fspath(stage_dir)
    if not raw or not str(raw).strip():
        raise DatasetStageStop(
            "No stage output folder (--out) was given. " + registry_resolver.START_TAIL,
            code="forbidden_output_dir",
            forbidden_output=True,
        )
    try:
        registry_resolver.check_run_folder(raw, config)
        # S3 / S3_SL: unconditionally protect <project_root>/data/raw/ and data_registry/
        # independently of cwd and even when caller passes a custom --raw-data-dir.
        registry_resolver.check_run_folder(
            raw,
            {
                "paths": {
                    "raw_data": str(_PROJECT_ROOT / "data" / "raw"),
                    "data_registry": str(_PROJECT_ROOT / "data_registry"),
                }
            },
        )
        if config is not None:
            registry_resolver.check_run_folder(raw, None)
    except registry_resolver.RunRegistryError as exc:
        raise DatasetStageStop(
            str(exc), code="forbidden_output_dir", forbidden_output=True
        ) from exc
    _check_not_in_fixtures(raw, config)
    all_inputs = [os.fspath(p) for p in data_files] + [os.fspath(p) for p in doc_files]
    try:
        dataset_reader.check_out(Path(raw), all_inputs)
    except dataset_reader.ReaderError as exc:
        raise DatasetStageStop(
            str(exc) + " " + registry_resolver.START_TAIL,
            code="forbidden_output_dir",
            forbidden_output=True,
        ) from exc
    return os.path.abspath(raw)


# ---------------------------------------------------------------------------
# Sanitization of reader output for model prompts (Part 4 circular-count guard)
# ---------------------------------------------------------------------------


def _is_host_only_wrapper(obj: Any) -> bool:
    return (
        isinstance(obj, Mapping)
        and obj.get("host_only") is True
        and set(obj.keys()) == {"host_only", "value"}
    )


def sanitize_reader_for_model(obj: Any) -> Any:
    """Recursively remove every ``{"host_only": True, "value": ...}`` entry."""
    if _is_host_only_wrapper(obj):
        return None
    if isinstance(obj, Mapping):
        cleaned: dict[str, Any] = {}
        for key, val in obj.items():
            if _is_host_only_wrapper(val):
                continue
            cleaned[key] = sanitize_reader_for_model(val)
        return cleaned
    if isinstance(obj, list):
        return [
            sanitize_reader_for_model(item)
            for item in obj
            if not _is_host_only_wrapper(item)
        ]
    if isinstance(obj, tuple):
        return [
            sanitize_reader_for_model(item)
            for item in obj
            if not _is_host_only_wrapper(item)
        ]
    return obj


def assert_no_host_only_markers(obj: Any) -> None:
    """Raise AssertionError if any ``host_only`` key remains in *obj*."""
    if isinstance(obj, Mapping):
        if "host_only" in obj:
            raise AssertionError("host_only marker leaked into model payload")
        for val in obj.values():
            assert_no_host_only_markers(val)
    elif isinstance(obj, (list, tuple)):
        for item in obj:
            assert_no_host_only_markers(item)


def _host_value(field_obj: Any) -> Any:
    if _is_host_only_wrapper(field_obj):
        return field_obj["value"]
    return field_obj


# ---------------------------------------------------------------------------
# Compact prompt builders (zero host_only counts, zero data rows; J12-S1)
# ---------------------------------------------------------------------------


def _extract_query_keywords(text: str) -> list[str]:
    words = [w.lower() for w in _WORD_RE.findall(str(text or ""))]
    return list(dict.fromkeys(w for w in words if w not in _STOPWORDS))


def _relativize_file_path_for_prompt(
    fpath: Any,
    raw_data_dir: str | os.PathLike[str] | None = None,
) -> Any:
    """Relativize a reader file path against *raw_data_dir* so host paths never enter prompts (B60-M1)."""
    if not isinstance(fpath, str) or not fpath:
        return fpath
    if raw_data_dir is None:
        if not os.path.isabs(fpath):
            return fpath.replace("\\", "/")
        return os.path.basename(fpath)
    raw_norm = os.path.normpath(os.path.abspath(str(raw_data_dir)))
    raw_real = os.path.realpath(raw_norm)
    fabs = os.path.normpath(os.path.abspath(fpath))
    freal = os.path.realpath(fpath)
    try:
        if fabs != raw_norm and os.path.commonpath([raw_norm, fabs]) == raw_norm:
            return os.path.relpath(fabs, raw_norm).replace("\\", "/")
    except ValueError:
        pass
    try:
        if freal != raw_real and os.path.commonpath([raw_real, freal]) == raw_real:
            return os.path.relpath(freal, raw_real).replace("\\", "/")
    except ValueError:
        pass
    return os.path.basename(fpath)


def _compact_file_overview(
    sanitized_reader: Mapping[str, Any],
    raw_data_dir: str | os.PathLike[str] | None = None,
) -> list[dict[str, Any]]:
    """Compact design-level summary of every file (zero host_only counts, zero row values)."""
    overview: list[dict[str, Any]] = []
    for frec in sanitized_reader.get("files") or []:
        if not isinstance(frec, Mapping):
            continue
        item: dict[str, Any] = {
            "path": _relativize_file_path_for_prompt(frec.get("path"), raw_data_dir),
            "kind": frec.get("kind"),
            "read": frec.get("read"),
            "bytes": frec.get("bytes"),
        }
        if frec.get("read") and "candidates" in frec:
            cands = dict(frec.get("candidates") or {})
            # Drop verbose single_column search diagnostics from prompt; keep high-signal candidates
            cands.pop("identifier_search", None)
            item["candidates"] = cands
            # Include a small sample of variable names/labels only if file is small (<= 60 vars)
            variables = frec.get("variables") or []
            if len(variables) <= 60:
                item["variables_preview"] = [
                    {
                        "name": v.get("name"),
                        "label": v.get("label"),
                        "measure": v.get("measure"),
                        "type": v.get("type"),
                    }
                    for v in variables
                    if isinstance(v, Mapping)
                ]
        elif frec.get("why_not_read"):
            item["why_not_read"] = frec.get("why_not_read")
        elif frec.get("read_error"):
            item["read_error"] = frec.get("read_error")
        overview.append(item)
    return overview


def build_compact_variable_catalog(
    file_record: Mapping[str, Any],
    question: str,
    *,
    max_vars: int = 180,
    exclude_vars: Optional[Collection[str]] = None,
) -> list[dict[str, Any]]:
    """Build a bounded, zero-data-row variable catalog for Call 2 (J12-S1, B60-S1)."""
    excluded = {str(v) for v in (exclude_vars or ()) if v}
    variables = [
        v
        for v in (file_record.get("variables") or [])
        if isinstance(v, Mapping) and str(v.get("name") or "") not in excluded
    ]
    keywords = _extract_query_keywords(question)

    # Identify numbered families so a match on one item includes its sibling scale items
    fam_members_by_var: dict[str, list[str]] = {}
    cands = file_record.get("candidates") or {}
    for fam_key in ("other_numbered_sets", "numbered_sets_by_name"):
        for fam in cands.get(fam_key) or []:
            if isinstance(fam, Mapping) and isinstance(fam.get("members"), list):
                members = [str(m) for m in fam["members"]]
                if 2 <= len(members) <= 30:
                    for m in members:
                        fam_members_by_var[m] = members

    scored: list[tuple[int, int, Mapping[str, Any]]] = []
    for idx, var in enumerate(variables):
        blob_parts = [str(var.get("name") or ""), str(var.get("label") or "")]
        vlabels = var.get("value_labels")
        if isinstance(vlabels, Mapping):
            for pair in (vlabels.get("real_codes") or [])[:12]:
                if isinstance(pair, list) and len(pair) >= 2:
                    blob_parts.append(str(pair[1]))
        blob = " ".join(blob_parts).lower()
        score = sum(1 for kw in keywords if kw in blob)
        scored.append((-score, idx, var))

    scored.sort(key=lambda t: (t[0], t[1]))
    chosen_names: list[str] = []
    chosen_set: set[str] = set()
    by_name = {str(v.get("name") or ""): v for v in variables}

    def _add(name: str) -> None:
        if name in by_name and name not in chosen_set and len(chosen_names) < max_vars:
            chosen_set.add(name)
            chosen_names.append(name)

    for neg_score, _idx, var in scored:
        name = str(var.get("name") or "")
        _add(name)
        if neg_score < 0 and name in fam_members_by_var:
            for sibling in fam_members_by_var[name]:
                _add(sibling)
        if len(chosen_names) >= max_vars:
            break

    catalog: list[dict[str, Any]] = []
    for name in chosen_names:
        v = by_name[name]
        entry: dict[str, Any] = {
            "name": name,
            "label": v.get("label"),
            "measure": v.get("measure"),
            "type": v.get("type"),
        }
        vlabels = v.get("value_labels")
        if isinstance(vlabels, Mapping):
            real_codes = vlabels.get("real_codes") or []
            if real_codes:
                entry["real_value_labels"] = real_codes[:12]
        decl = v.get("declared_missing")
        if isinstance(decl, Mapping):
            entry["has_declared_missing"] = bool(
                decl.get("values") or decl.get("ranges")
            )
        catalog.append(entry)
    return catalog


def _parse_model_json(raw_text: Any, call_name: str) -> dict[str, Any]:
    """Parse a model JSON response cleanly, turning any malformed output into DatasetStageStop (S4)."""
    if not isinstance(raw_text, str) or not raw_text.strip():
        raise DatasetStageStop(
            f"The model returned an empty response for {call_name}.",
            code="malformed_model_response",
        )
    text = raw_text.strip()
    text = re.sub(r"^```(?:json)?\s*\n?", "", text, flags=re.MULTILINE)
    text = re.sub(r"\n?```\s*$", "", text, flags=re.MULTILINE).strip()
    try:
        parsed = json.loads(text)
    except ValueError as exc:
        raise DatasetStageStop(
            f"The model returned invalid JSON for {call_name}: {exc}",
            code="malformed_model_response",
        ) from exc
    if not isinstance(parsed, dict):
        raise DatasetStageStop(
            f"The model response for {call_name} must be a JSON object "
            f"(got {type(parsed).__name__}).",
            code="malformed_model_response",
        )
    return parsed


# ---------------------------------------------------------------------------
# Subset parsing and reconciliation (M6)
# ---------------------------------------------------------------------------


def _normalize_subset_obj(raw: Any, source: str) -> Optional[dict[str, Any]]:
    if raw is None:
        return None
    if not isinstance(raw, Mapping):
        raise DatasetStageStop(
            f"{source} subset must be a mapping {{variable, value}}.",
            code="invalid_subset",
        )
    if not raw:
        return None
    if set(raw.keys()) != {"variable", "value"}:
        raise DatasetStageStop(
            f"{source} subset must carry only 'variable' and 'value' keys.",
            code="invalid_subset",
        )
    var = raw.get("variable")
    val = raw.get("value")
    if not isinstance(var, str) or not var.strip():
        raise DatasetStageStop(
            f"{source} subset variable must be a non-empty string.",
            code="invalid_subset",
        )
    if isinstance(val, list):
        raise DatasetStageStop(
            "A subset of several values (several countries stacked) is not supported yet.",
            code="multi_country_unsupported",
        )
    valid_val = isinstance(val, str) or (
        not isinstance(val, bool)
        and (isinstance(val, int) or (isinstance(val, float) and math.isfinite(val)))
    )
    if not valid_val or (isinstance(val, str) and not val.strip()):
        raise DatasetStageStop(
            f"{source} subset value must be one non-empty string or one finite number.",
            code="invalid_subset",
        )
    return {"variable": var.strip(), "value": val.strip() if isinstance(val, str) else val}


def _subsets_equal(a: Mapping[str, Any], b: Mapping[str, Any]) -> bool:
    if a["variable"] != b["variable"]:
        return False
    va, vb = a["value"], b["value"]
    if isinstance(va, str) and isinstance(vb, str):
        return va.rstrip() == vb.rstrip()
    try:
        return float(va) == float(vb)
    except (TypeError, ValueError):
        return str(va).strip() == str(vb).strip()


def _reconcile_subset(
    cli_subset: Optional[dict[str, Any]],
    call1_subset: Optional[dict[str, Any]],
    call2_subset: Optional[dict[str, Any]],
) -> Optional[dict[str, Any]]:
    """Reconcile CLI, Call 1, and Call 2 subsets (M6: CLI authoritative; conflicts stop)."""
    if cli_subset is not None:
        for label, other in (("Call 1", call1_subset), ("Call 2", call2_subset)):
            if other is not None and not _subsets_equal(cli_subset, other):
                raise DatasetStageStop(
                    f"{label} proposed subset {other['variable']}={other['value']!r}, "
                    f"which conflicts with the requested subset "
                    f"{cli_subset['variable']}={cli_subset['value']!r}.",
                    code="subset_conflict",
                )
        return dict(cli_subset)
    if call1_subset is not None and call2_subset is not None:
        if not _subsets_equal(call1_subset, call2_subset):
            raise DatasetStageStop(
                f"Call 1 subset {call1_subset['variable']}={call1_subset['value']!r} "
                f"disagrees with Call 2 subset {call2_subset['variable']}={call2_subset['value']!r}.",
                code="subset_conflict",
            )
        return dict(call1_subset)
    return dict(call1_subset or call2_subset) if (call1_subset or call2_subset) else None


# ---------------------------------------------------------------------------
# Primary file containment & variable helpers (S4)
# ---------------------------------------------------------------------------


def _resolve_primary_file(
    claimed_file: Any,
    reader_output: Mapping[str, Any],
    raw_data_dir: Path,
) -> tuple[dict[str, Any], str]:
    """Verify claimed primary_data_file matches one caller-supplied readable file inside raw_data_dir."""
    if isinstance(claimed_file, (list, Mapping)):
        raise DatasetStageStop(
            "This run reads one data file. A question that needs files joined or "
            "stacked is not supported yet.",
            code="join_unsupported",
        )
    if not isinstance(claimed_file, str) or not claimed_file.strip():
        raise DatasetStageStop(
            "Call 1 did not name a primary_data_file.",
            code="missing_primary_data_file",
        )
    rel = claimed_file.strip()
    if os.path.isabs(rel) or ".." in registry_resolver._name_parts(rel):
        raise DatasetStageStop(
            f"primary_data_file {rel!r} must be a relative path inside raw_data_dir with no '..'.",
            code="invalid_primary_data_file",
        )
    raw_norm = os.path.normpath(os.path.abspath(str(raw_data_dir)))
    joined = os.path.normpath(os.path.join(raw_norm, rel))
    if joined == raw_norm or os.path.commonpath([raw_norm, joined]) != raw_norm:
        raise DatasetStageStop(
            f"primary_data_file {rel!r} lies outside raw_data_dir ({raw_norm}).",
            code="invalid_primary_data_file",
        )
    raw_real = os.path.realpath(raw_norm)
    joined_real = os.path.realpath(joined)
    exact_matches: list[tuple[dict[str, Any], str]] = []
    base_matches: list[tuple[dict[str, Any], str]] = []
    for frec in reader_output.get("files") or []:
        if not isinstance(frec, dict):
            continue
        fpath = str(frec.get("path") or "")
        if not fpath:
            continue
        fabs = os.path.normpath(os.path.abspath(fpath))
        freal = os.path.realpath(fpath)
        if os.path.commonpath([raw_norm, fabs]) == raw_norm:
            cand_rel = os.path.relpath(fabs, raw_norm).replace("\\", "/")
        elif os.path.commonpath([raw_real, freal]) == raw_real:
            cand_rel = os.path.relpath(freal, raw_real).replace("\\", "/")
        else:
            continue
        if fabs == joined or freal == joined_real:
            exact_matches.append((frec, cand_rel))
        elif os.path.basename(fpath) == rel:
            base_matches.append((frec, cand_rel))
    matched: Optional[dict[str, Any]] = None
    if len(exact_matches) == 1:
        matched, rel = exact_matches[0]
    elif len(exact_matches) > 1:
        raise DatasetStageStop(
            f"primary_data_file {claimed_file!r} matches multiple input files.",
            code="ambiguous_primary_data_file",
        )
    elif len(base_matches) == 1:
        matched, rel = base_matches[0]
    elif len(base_matches) > 1:
        raise DatasetStageStop(
            f"primary_data_file basename {claimed_file!r} matches multiple input files "
            f"({', '.join(r for _, r in base_matches[:5])}); cite the relative path instead.",
            code="ambiguous_primary_data_file",
        )
    if matched is None:
        raise DatasetStageStop(
            f"primary_data_file {claimed_file!r} is not among the caller's --files inside {raw_norm}.",
            code="primary_file_not_in_inputs",
        )
    if not matched.get("read") or matched.get("read_error"):
        raise DatasetStageStop(
            f"primary_data_file {rel!r} could not be read by dataset_reader "
            f"({matched.get('read_error') or matched.get('why_not_read') or 'unreadable'}).",
            code="primary_file_unreadable",
        )
    kind = str(matched.get("kind") or "").lower()
    if kind not in ("sav", "zsav", "csv"):
        raise DatasetStageStop(
            f"primary_data_file {rel!r} has unsupported kind {kind!r}; only .sav, .zsav, and .csv are supported.",
            code="primary_file_unsupported_kind",
        )
    return matched, rel


def _parse_positive_int_count(raw: Any) -> tuple[Optional[int], Optional[str]]:
    """Parse an optional positive integer count (rejecting bool, <=0, and non-integer strings; M1)."""
    if raw is None:
        return None, None
    if isinstance(raw, bool):
        return None, "count must be a positive integer, not boolean"
    if isinstance(raw, int):
        if raw <= 0:
            return None, f"count must be positive (got {raw})"
        return raw, None
    if isinstance(raw, str):
        s = raw.strip()
        if s.isascii() and s.isdigit() and int(s) > 0:
            return int(s), None
        return None, f"count string {raw!r} is not a positive integer"
    return None, f"count must be a positive integer (got {type(raw).__name__})"


def _expect_str_list(
    raw: Any,
    field_name: str,
    *,
    task_type: Optional[str] = None,
) -> list[str]:
    """Validate that *raw* is None or a list of non-empty strings (M3; never splits a bare str)."""
    if raw is None:
        return []
    if not isinstance(raw, list):
        raise DatasetStageStop(
            f"{field_name} must be a list of strings (got {type(raw).__name__}).",
            code="malformed_model_response",
            task_type=task_type,
        )
    out: list[str] = []
    for item in raw:
        if not isinstance(item, str) or not item.strip():
            raise DatasetStageStop(
                f"{field_name} entries must be non-empty strings (got {item!r}).",
                code="malformed_model_response",
                task_type=task_type,
            )
        out.append(item.strip())
    return out


def _require_var_in_dict(
    name: Any,
    var_by_name: Mapping[str, Mapping[str, Any]],
    lower_to_name: Mapping[str, str],
    filename: str,
    role: str,
) -> str:
    if not isinstance(name, str) or not name.strip():
        raise DatasetStageStop(
            f"Missing variable name for {role}.",
            code="missing_variable",
        )
    tok = name.strip()
    if tok in var_by_name:
        return tok
    alt = lower_to_name.get(tok.lower())
    if alt is not None:
        raise DatasetStageStop(
            f"In {filename}, {role} {tok!r} is spelled {alt!r}.",
            code="variable_spelling_mismatch",
        )
    raise DatasetStageStop(
        f"{role} {tok!r} is not a variable of {filename}.",
        code="unknown_variable",
    )


def _match_reader_set(
    claimed_vars: Sequence[str],
    claimed_pattern: Optional[str],
    reader_sets: Sequence[Mapping[str, Any]],
) -> Optional[Mapping[str, Any]]:
    """Match a claimed replicate/PV set against reader sets by pattern or member overlap (S4)."""
    claimed_set = {str(v).strip() for v in claimed_vars if isinstance(v, str) and v.strip()}
    if claimed_pattern:
        pat_norm = claimed_pattern.strip().lower()
        for rset in reader_sets:
            if str(rset.get("pattern") or "").strip().lower() == pat_norm:
                return rset
    if claimed_set:
        best: Optional[Mapping[str, Any]] = None
        best_overlap = 0
        for rset in reader_sets:
            members = {str(m) for m in (rset.get("members") or [])}
            overlap = len(claimed_set & members)
            if overlap > best_overlap:
                best_overlap = overlap
                best = rset
        if best is not None and best_overlap > 0:
            return best
    if len(reader_sets) == 1 and not claimed_set and not claimed_pattern:
        return reader_sets[0]
    return None


# ---------------------------------------------------------------------------
# Call 1 host verification (Part 4; M2, M4, M6, S4)
# ---------------------------------------------------------------------------


def verify_design_claims(
    call1: Mapping[str, Any],
    reader_output: Mapping[str, Any],
    corpus: dataset_docs.DocumentCorpus,
    *,
    raw_data_dir: Path,
    cli_subset: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Host-verify every Call 1 design claim against documentation passages and file declarations."""
    if call1.get("needs_join") is True:
        raise DatasetStageStop(
            "This run reads one data file. A question that needs files joined or "
            "stacked is not supported yet.",
            code="join_unsupported",
        )
    if call1.get("needs_multi_country") is True:
        raise DatasetStageStop(
            "A question that stacks several countries is not supported yet.",
            code="multi_country_unsupported",
        )

    file_record, rel_data_file = _resolve_primary_file(
        call1.get("primary_data_file"), reader_output, raw_data_dir
    )
    filename = os.path.basename(rel_data_file)
    is_sav = str(file_record.get("kind") or "").lower() in ("sav", "zsav")
    variables = [v for v in (file_record.get("variables") or []) if isinstance(v, Mapping)]
    var_by_name = {str(v["name"]): v for v in variables if isinstance(v.get("name"), str)}
    lower_to_name: dict[str, str] = {}
    for vname in var_by_name:
        lower_to_name.setdefault(vname.lower(), vname)
    cands = file_record.get("candidates") if isinstance(file_record.get("candidates"), Mapping) else {}

    verified_claims: dict[str, Any] = {}
    dropped_claims: list[dict[str, Any]] = []
    formula_fallback_used = False

    # Required item 1: unit_of_analysis (B62-1, S1)
    unit_block = call1.get("unit_of_analysis")
    if not isinstance(unit_block, Mapping) or not isinstance(unit_block.get("value"), str) or not unit_block["value"].strip():
        raise DatasetStageStop(
            "Call 1 did not declare a unit_of_analysis with a documentation citation.",
            code="design_verification_failed",
        )
    unit_val = unit_block["value"].strip()
    raw_unit_words = [
        w
        for w in _WORD_RE.findall(unit_val.lower())
        if w not in _UNIT_STOPWORDS and len(w) >= 4
    ]
    non_mod_words = [w for w in raw_unit_words if w not in _UNIT_MODIFIERS]
    unit_base_words = non_mod_words if non_mod_words else raw_unit_words
    unit_tokens = _expand_unit_token_forms(
        unit_base_words, exclude_modifiers=bool(non_mod_words)
    )
    if not unit_tokens:
        raise DatasetStageStop(
            f"Required design claim 'unit_of_analysis' ({unit_val!r}) carries no verifiable unit noun.",
            code="design_verification_failed",
        )
    unit_check = dataset_docs.verify_passage(
        corpus,
        unit_block.get("citation"),
        required_tokens=(),
        required_any_tokens=unit_tokens,
    )
    if not unit_check.ok:
        raise DatasetStageStop(
            f"Required design claim 'unit_of_analysis' failed passage verification: {unit_check.reason}",
            code="design_verification_failed",
        )
    verified_claims["unit_of_analysis"] = {
        "value": unit_val,
        "citation_check": unit_check.to_dict(),
    }

    # Required item 2: waves / temporal_order
    waves_block = call1.get("waves")
    if not isinstance(waves_block, Mapping):
        raise DatasetStageStop(
            "Call 1 did not declare 'waves' (temporal_order) with a documentation citation.",
            code="design_verification_failed",
        )
    raw_order = waves_block.get("temporal_order")
    if (
        not isinstance(raw_order, list)
        or not raw_order
        or not all(isinstance(w, str) and w.strip() for w in raw_order)
    ):
        raise DatasetStageStop(
            "Call 1 'waves.temporal_order' must be a non-empty list of wave names.",
            code="design_verification_failed",
        )
    temporal_order = [w.strip() for w in raw_order]
    waves_check = dataset_docs.verify_passage(corpus, waves_block.get("citation"))
    if not waves_check.ok:
        raise DatasetStageStop(
            f"Required design claim 'waves' failed passage verification: {waves_check.reason}",
            code="design_verification_failed",
        )
    verified_claims["waves"] = {
        "temporal_order": temporal_order,
        "citation_check": waves_check.to_dict(),
    }

    # Subset (reconcile CLI vs Call 1; verify variable exists and optional citation; B62-2 / M1)
    raw_c1_subset = call1.get("subset")
    c1_subset_citation = None
    if isinstance(raw_c1_subset, Mapping) and "citation" in raw_c1_subset:
        c1_subset_citation = raw_c1_subset.get("citation")
        raw_c1_subset = {k: v for k, v in raw_c1_subset.items() if k != "citation"}
    call1_subset = _normalize_subset_obj(raw_c1_subset, "Call 1")
    if cli_subset is not None and call1_subset is not None and not _subsets_equal(cli_subset, call1_subset):
        raise DatasetStageStop(
            f"Call 1 subset {call1_subset['variable']}={call1_subset['value']!r} conflicts "
            f"with CLI subset {cli_subset['variable']}={cli_subset['value']!r}.",
            code="subset_conflict",
        )
    active_c1_subset = cli_subset or call1_subset
    if active_c1_subset is not None:
        if not is_sav:
            raise DatasetStageStop(
                "A subset is read only from an SPSS file (.sav or .zsav) in this version.",
                code="subset_unsupported_on_csv",
            )
        _require_var_in_dict(
            active_c1_subset["variable"], var_by_name, lower_to_name, filename, "subset variable"
        )
        if c1_subset_citation is not None:
            sub_check = dataset_docs.verify_passage(
                corpus,
                c1_subset_citation,
                required_tokens=[active_c1_subset["variable"]],
            )
            if not sub_check.ok:
                if cli_subset is not None and dataset_docs.verify_passage(corpus, c1_subset_citation).ok:
                    dropped_claims.append(
                        {
                            "claim": "subset.citation",
                            "value": dict(active_c1_subset),
                            "reason": sub_check.reason,
                        }
                    )
                    verified_claims["subset"] = dict(active_c1_subset)
                else:
                    raise DatasetStageStop(
                        f"Required subset citation failed verification: {sub_check.reason}",
                        code="design_verification_failed",
                    )
            else:
                verified_claims["subset"] = {
                    **active_c1_subset,
                    "citation_check": sub_check.to_dict(),
                }
        else:
            verified_claims["subset"] = dict(active_c1_subset)

    # Optional item: identifier & cluster_id_variable
    id_block = call1.get("identifier")
    verified_id_var: Optional[str] = None
    verified_cluster_var: Optional[str] = None
    if isinstance(id_block, Mapping):
        raw_id = id_block.get("id_variable")
        if isinstance(raw_id, str) and raw_id.strip():
            cand_id = raw_id.strip()
            id_cit = id_block.get("id_citation") or id_block.get("citation")
            if cand_id not in var_by_name:
                dropped_claims.append(
                    {"claim": "identifier.id_variable", "value": cand_id, "reason": f"not in {filename}"}
                )
            else:
                chk = dataset_docs.verify_passage(corpus, id_cit, required_tokens=[cand_id])
                if not chk.ok:
                    dropped_claims.append(
                        {"claim": "identifier.id_variable", "value": cand_id, "reason": chk.reason}
                    )
                else:
                    verified_id_var = cand_id
                    verified_claims["id_variable"] = {
                        "variable": cand_id,
                        "citation_check": chk.to_dict(),
                    }
        raw_cluster = id_block.get("cluster_id_variable")
        if isinstance(raw_cluster, str) and raw_cluster.strip():
            cand_cl = raw_cluster.strip()
            cl_cit = id_block.get("cluster_citation") or id_block.get("citation")
            if cand_cl not in var_by_name:
                dropped_claims.append(
                    {"claim": "identifier.cluster_id_variable", "value": cand_cl, "reason": f"not in {filename}"}
                )
            elif registry_resolver.CLUSTER_ID_FORM.fullmatch(cand_cl) is None:
                dropped_claims.append(
                    {"claim": "identifier.cluster_id_variable", "value": cand_cl, "reason": "invalid cluster column name form"}
                )
            else:
                chk = dataset_docs.verify_passage(corpus, cl_cit, required_tokens=[cand_cl])
                if not chk.ok:
                    dropped_claims.append(
                        {"claim": "identifier.cluster_id_variable", "value": cand_cl, "reason": chk.reason}
                    )
                else:
                    verified_cluster_var = cand_cl
                    verified_claims["cluster_id_variable"] = {
                        "variable": cand_cl,
                        "citation_check": chk.to_dict(),
                    }

    # Optional item: documented weights (M4: stored as documented_primary_weight, weights.available stays false!)
    weights_block = call1.get("weights")
    documented_weights: list[str] = []
    documented_primary_weight: Optional[str] = None
    if isinstance(weights_block, Mapping):
        pw = weights_block.get("primary_weight")
        if isinstance(pw, str) and pw.strip():
            pw = pw.strip()
            if pw not in var_by_name:
                dropped_claims.append(
                    {"claim": "weights.primary_weight", "value": pw, "reason": f"not in {filename}"}
                )
            else:
                chk = dataset_docs.verify_passage(
                    corpus, weights_block.get("citation"), required_tokens=[pw]
                )
                sav_weights = (
                    {str(w.get("name")) for w in (cands.get("weights") or []) if isinstance(w, Mapping)}
                    if is_sav
                    else set()
                )
                if not chk.ok:
                    dropped_claims.append(
                        {"claim": "weights.primary_weight", "value": pw, "reason": chk.reason}
                    )
                elif is_sav and sav_weights and pw not in sav_weights:
                    dropped_claims.append(
                        {
                            "claim": "weights.primary_weight",
                            "value": pw,
                            "reason": f"{pw!r} is not among dataset_reader weight candidates",
                        }
                    )
                else:
                    documented_primary_weight = pw
                    documented_weights.append(pw)
                    verified_claims["weights"] = {
                        "primary_weight": pw,
                        "citation_check": chk.to_dict(),
                    }

    # Optional item: replicate_weights (PISA BRR-FAY replicate sets OR TIMSS jackknife pairs, M2/M6/S4)
    rep_block = call1.get("replicate_weights")
    documented_replicate_design: Optional[dict[str, Any]] = None
    verified_rep_vars: set[str] = set()
    if isinstance(rep_block, Mapping) and (
        rep_block.get("method")
        or rep_block.get("zone_variable")
        or rep_block.get("count") is not None
        or rep_block.get("variables") is not None
    ):
        method = str(rep_block.get("method") or "").strip()
        zone_var = rep_block.get("zone_variable")
        rep_code_var = rep_block.get("replicate_code_variable")
        raw_factor = rep_block.get("factor")
        factor: Any = raw_factor.strip() if isinstance(raw_factor, str) else raw_factor
        if factor == "":
            factor = None
        claimed_count, count_err = _parse_positive_int_count(rep_block.get("count"))
        claimed_vars = _expect_str_list(
            rep_block.get("variables"), "Call 1 'replicate_weights.variables'"
        )
        claimed_pattern = (
            str(rep_block.get("pattern")).strip()
            if isinstance(rep_block.get("pattern"), str) and rep_block["pattern"].strip()
            else None
        )
        rep_cit = rep_block.get("citation")
        ctx_toks = [t for t in re.split(r"[\s/_-]+", method) if len(t) >= 3]
        rep_norm_p = (
            dataset_docs.normalize_passage_text(rep_cit.get("passage"))
            if isinstance(rep_cit, Mapping) and isinstance(rep_cit.get("passage"), str)
            else ""
        )
        chosen_fctx: Sequence[str] = ()
        for f_cand in [*ctx_toks, "fay", "replicate", "replicates", "jackknife"]:
            if f_cand and dataset_docs._token_in_normalized_passage(
                f_cand, rep_norm_p, allow_number_words=False
            ):
                chosen_fctx = (f_cand,)
                break
        if not chosen_fctx:
            chosen_fctx = tuple(ctx_toks[:1]) or ("replicate",)

        if count_err is not None:
            dropped_claims.append(
                {
                    "claim": "replicate_weights",
                    "value": rep_block.get("count"),
                    "reason": f"invalid replicate count: {count_err}",
                }
            )
        elif isinstance(zone_var, str) and zone_var.strip() and isinstance(rep_code_var, str) and rep_code_var.strip():
            # Jackknife zone + replicate code pair (TIMSS style, M6, B62-3/B62-4/S3)
            z_name = zone_var.strip()
            r_name = rep_code_var.strip()
            if z_name not in var_by_name or r_name not in var_by_name:
                dropped_claims.append(
                    {
                        "claim": "replicate_weights",
                        "value": {"zone_variable": z_name, "replicate_code_variable": r_name},
                        "reason": "zone or replicate_code variable missing from file dictionary",
                    }
                )
            else:
                req_counts = [claimed_count] if claimed_count is not None else []
                eff_jk_count = claimed_count
                eff_jk_factor = factor
                jk_factor_drop_reason: Optional[str] = None
                jk_count_drop_reason: Optional[str] = None
                chk = dataset_docs.verify_passage(
                    corpus,
                    rep_cit,
                    required_tokens=[z_name, r_name],
                    required_count_tokens=req_counts,
                    formula_tokens=[factor] if factor is not None else (),
                    formula_context_tokens=chosen_fctx,
                    allow_formula_tokens=factor is not None,
                )
                if not chk.ok and factor is not None:
                    chk_no_f = dataset_docs.verify_passage(
                        corpus,
                        rep_cit,
                        required_tokens=[z_name, r_name],
                        required_count_tokens=req_counts,
                        formula_tokens=(),
                        allow_formula_tokens=False,
                    )
                    if chk_no_f.ok:
                        jk_factor_drop_reason = chk.reason
                        eff_jk_factor = None
                        chk = chk_no_f
                if not chk.ok and req_counts:
                    chk_no_c = dataset_docs.verify_passage(
                        corpus,
                        rep_cit,
                        required_tokens=[z_name, r_name],
                        required_count_tokens=(),
                        formula_tokens=[eff_jk_factor] if eff_jk_factor is not None else (),
                        formula_context_tokens=chosen_fctx,
                        allow_formula_tokens=eff_jk_factor is not None,
                    )
                    if chk_no_c.ok:
                        jk_count_drop_reason = chk.reason
                        eff_jk_count = None
                        chk = chk_no_c
                    elif eff_jk_factor is not None:
                        chk_vars_only = dataset_docs.verify_passage(
                            corpus,
                            rep_cit,
                            required_tokens=[z_name, r_name],
                            required_count_tokens=(),
                            formula_tokens=(),
                            allow_formula_tokens=False,
                        )
                        if chk_vars_only.ok:
                            jk_count_drop_reason = chk.reason
                            jk_factor_drop_reason = chk_no_c.reason
                            eff_jk_count = None
                            eff_jk_factor = None
                            chk = chk_vars_only
                jk_pairs = cands.get("jackknife_pairs") or [] if is_sav else []
                jk_matched = any(
                    isinstance(p, Mapping)
                    and p.get("zone") == z_name
                    and p.get("replicate_code") == r_name
                    for p in jk_pairs
                )
                if not chk.ok:
                    dropped_claims.append(
                        {"claim": "replicate_weights", "value": method or "jackknife", "reason": chk.reason}
                    )
                elif is_sav and jk_pairs and not jk_matched:
                    dropped_claims.append(
                        {
                            "claim": "replicate_weights",
                            "value": {"zone_variable": z_name, "replicate_code_variable": r_name},
                            "reason": "pair not matched in dataset_reader jackknife_pairs",
                        }
                    )
                else:
                    if jk_count_drop_reason is not None:
                        dropped_claims.append(
                            {
                                "claim": "replicate_weights.count",
                                "value": claimed_count,
                                "reason": jk_count_drop_reason,
                            }
                        )
                    if jk_factor_drop_reason is not None:
                        dropped_claims.append(
                            {
                                "claim": "replicate_weights.factor",
                                "value": factor,
                                "reason": jk_factor_drop_reason,
                            }
                        )
                    if chk.formula_fallback_used:
                        formula_fallback_used = True
                    verified_rep_vars.update([z_name, r_name])
                    documented_replicate_design = {
                        "kind": "jackknife_pair",
                        "method": method or "JRR",
                        "zone_variable": z_name,
                        "replicate_code_variable": r_name,
                        "count": eff_jk_count,
                        "factor": eff_jk_factor,
                        "formula_fallback_used": chk.formula_fallback_used,
                    }
                    verified_claims["replicate_weights"] = {
                        **documented_replicate_design,
                        "citation_check": chk.to_dict(),
                    }
        else:
            # Replicate-weight set (PISA BRR-FAY style; B62-4 / S3)
            missing_rep = [v for v in claimed_vars if v not in var_by_name]
            if missing_rep:
                dropped_claims.append(
                    {
                        "claim": "replicate_weights",
                        "value": missing_rep[:5],
                        "reason": f"replicate variable(s) not in {filename}",
                    }
                )
            else:
                req_counts = [claimed_count] if claimed_count is not None else []
                # M1/M2: require method/concept cue or named variable (including end-member), and NEVER exempt numeric count!
                rep_cues = list(
                    dict.fromkeys(
                        ctx_toks
                        + ["replicate", "replicates", "brr", "fay", "jackknife", "balanced repeated"]
                        + claimed_vars[:3]
                        + claimed_vars[-1:]
                    )
                )
                eff_set_factor = factor
                set_factor_drop_reason: Optional[str] = None
                chk = dataset_docs.verify_passage(
                    corpus,
                    rep_cit,
                    required_tokens=(),
                    required_any_tokens=rep_cues,
                    required_count_tokens=req_counts,
                    formula_tokens=[factor] if factor is not None else (),
                    formula_context_tokens=chosen_fctx,
                    allow_formula_tokens=factor is not None,
                )
                if not chk.ok and factor is not None:
                    chk_no_f = dataset_docs.verify_passage(
                        corpus,
                        rep_cit,
                        required_tokens=(),
                        required_any_tokens=rep_cues,
                        required_count_tokens=req_counts,
                        formula_tokens=(),
                        allow_formula_tokens=False,
                    )
                    if chk_no_f.ok:
                        set_factor_drop_reason = chk.reason
                        eff_set_factor = None
                        chk = chk_no_f
                if not chk.ok:
                    dropped_claims.append(
                        {"claim": "replicate_weights", "value": method, "reason": chk.reason}
                    )
                else:
                    matched_set = (
                        _match_reader_set(
                            claimed_vars, claimed_pattern, cands.get("replicate_sets") or []
                        )
                        if is_sav
                        else None
                    )
                    host_count = (
                        _host_value(matched_set.get("n_members"))
                        if isinstance(matched_set, Mapping)
                        else None
                    )
                    if (
                        is_sav
                        and req_counts
                        and host_count is not None
                        and int(host_count) != int(claimed_count)
                    ):
                        dropped_claims.append(
                            {
                                "claim": "replicate_weights",
                                "value": claimed_count,
                                "reason": (
                                    f"documented replicate count {claimed_count} disagrees "
                                    f"with host reader count {host_count}"
                                ),
                            }
                        )
                    elif is_sav and req_counts and matched_set is None:
                        dropped_claims.append(
                            {
                                "claim": "replicate_weights",
                                "value": claimed_count,
                                "reason": "no matching replicate set found in dataset_reader output",
                            }
                        )
                    else:
                        if set_factor_drop_reason is not None:
                            dropped_claims.append(
                                {
                                    "claim": "replicate_weights.factor",
                                    "value": factor,
                                    "reason": set_factor_drop_reason,
                                }
                            )
                        if chk.formula_fallback_used:
                            formula_fallback_used = True
                        if isinstance(matched_set, Mapping):
                            verified_rep_vars.update(
                                str(m) for m in (matched_set.get("members") or [])
                            )
                        verified_rep_vars.update(claimed_vars)
                        # M1: NEVER stamp host_count when documentation did not state a verified count!
                        documented_replicate_design = {
                            "kind": "replicate_set",
                            "method": method or "replicate_weights",
                            "count": claimed_count if req_counts else None,
                            "factor": eff_set_factor,
                            "pattern": (
                                matched_set.get("pattern")
                                if isinstance(matched_set, Mapping)
                                else claimed_pattern
                            ),
                            "formula_fallback_used": chk.formula_fallback_used,
                        }
                        verified_claims["replicate_weights"] = {
                            **documented_replicate_design,
                            "citation_check": chk.to_dict(),
                        }

    # Optional items: plausible_values (M1/M2/M3/M5/S4)
    verified_pv_sets: list[dict[str, Any]] = []
    verified_pv_vars: set[str] = set()
    raw_pvs = call1.get("plausible_values")
    if raw_pvs is not None and not isinstance(raw_pvs, list):
        raise DatasetStageStop(
            f"Call 1 'plausible_values' must be a list (got {type(raw_pvs).__name__}).",
            code="malformed_model_response",
        )
    for pv_entry in raw_pvs or []:
        if not isinstance(pv_entry, Mapping):
            raise DatasetStageStop(
                "Call 1 'plausible_values' entries must be JSON objects.",
                code="malformed_model_response",
            )
        domain = str(pv_entry.get("domain") or "unknown").strip()
        pv_vars = _expect_str_list(
            pv_entry.get("variables"), f"Call 1 'plausible_values[{domain}].variables'"
        )
        pv_count, pv_count_err = _parse_positive_int_count(pv_entry.get("count"))
        pv_pattern = (
            str(pv_entry.get("pattern")).strip()
            if isinstance(pv_entry.get("pattern"), str) and pv_entry["pattern"].strip()
            else None
        )
        if pv_count_err is not None:
            dropped_claims.append(
                {
                    "claim": f"plausible_values[{domain}]",
                    "value": pv_entry.get("count"),
                    "reason": f"invalid plausible-value count: {pv_count_err}",
                }
            )
            continue
        missing_pv = [v for v in pv_vars if v not in var_by_name]
        if missing_pv:
            dropped_claims.append(
                {
                    "claim": f"plausible_values[{domain}]",
                    "value": missing_pv[:5],
                    "reason": f"plausible-value variable(s) not in {filename}",
                }
            )
            continue
        req_counts = [pv_count] if pv_count is not None else []
        pv_cues = list(
            dict.fromkeys(
                ["plausible", "plausible value", "plausible values", "pv"]
                + pv_vars[:3]
                + pv_vars[-1:]
            )
        )
        # M1/M2: count & PV cue MUST be verified in documentation with allow_formula_tokens=False!
        chk = dataset_docs.verify_passage(
            corpus,
            pv_entry.get("citation"),
            required_tokens=(),
            required_any_tokens=pv_cues,
            required_count_tokens=req_counts,
            allow_formula_tokens=False,
        )
        if not chk.ok:
            dropped_claims.append(
                {"claim": f"plausible_values[{domain}]", "value": pv_count, "reason": chk.reason}
            )
            continue
        matched_pv = (
            _match_reader_set(
                pv_vars, pv_pattern, cands.get("plausible_value_sets") or []
            )
            if is_sav
            else None
        )
        host_pv_count = (
            _host_value(matched_pv.get("n_members"))
            if isinstance(matched_pv, Mapping)
            else None
        )
        if is_sav and req_counts and host_pv_count is not None and int(host_pv_count) != int(pv_count):
            dropped_claims.append(
                {
                    "claim": f"plausible_values[{domain}]",
                    "value": pv_count,
                    "reason": (
                        f"documented plausible-value count {pv_count} disagrees "
                        f"with host reader count {host_pv_count}"
                    ),
                }
            )
            continue
        if is_sav and req_counts and matched_pv is None:
            dropped_claims.append(
                {
                    "claim": f"plausible_values[{domain}]",
                    "value": pv_count,
                    "reason": "no matching plausible_value_set found in dataset_reader output",
                }
            )
            continue
        members = (
            [str(m) for m in (matched_pv.get("members") or [])]
            if isinstance(matched_pv, Mapping)
            else pv_vars
        )
        verified_pv_vars.update(members)
        # M1: NEVER stamp len(members) when documentation did not state a verified count!
        verified_pv_sets.append(
            {
                "domain": domain,
                "count": pv_count if req_counts else None,
                "variables": members,
                "citation_check": chk.to_dict(),
            }
        )
    if verified_pv_sets:
        verified_claims["plausible_values"] = verified_pv_sets

    # Optional: missing_codes_convention
    miss_block = call1.get("missing_codes_convention")
    if isinstance(miss_block, Mapping) and miss_block.get("citation"):
        chk = dataset_docs.verify_passage(corpus, miss_block.get("citation"))
        if chk.ok:
            verified_claims["missing_codes_convention"] = {
                "summary": str(miss_block.get("summary") or "").strip(),
                "citation_check": chk.to_dict(),
            }
        else:
            dropped_claims.append(
                {"claim": "missing_codes_convention", "value": miss_block.get("summary"), "reason": chk.reason}
            )

    # Collect ALL plausible-value and Tier-3 names from BOTH reader and verified Call 1 (M5, S4)
    all_pv_vars = set(verified_pv_vars)
    tier3_exact: set[str] = set(documented_weights) | set(verified_rep_vars)
    if verified_id_var:
        tier3_exact.add(verified_id_var)
    if is_sav:
        for rpv in cands.get("plausible_value_sets") or []:
            if isinstance(rpv, Mapping):
                all_pv_vars.update(str(m) for m in (rpv.get("members") or []))
        for rw in cands.get("weights") or []:
            if isinstance(rw, Mapping) and isinstance(rw.get("name"), str):
                tier3_exact.add(rw["name"])
        for rrset in cands.get("replicate_sets") or []:
            if isinstance(rrset, Mapping):
                tier3_exact.update(str(m) for m in (rrset.get("members") or []))
        for rjk in cands.get("jackknife_pairs") or []:
            if isinstance(rjk, Mapping):
                if isinstance(rjk.get("zone"), str):
                    tier3_exact.add(rjk["zone"])
                if isinstance(rjk.get("replicate_code"), str):
                    tier3_exact.add(rjk["replicate_code"])
        for rid in cands.get("identifiers") or []:
            if isinstance(rid, Mapping) and isinstance(rid.get("name"), str):
                tier3_exact.add(rid["name"])

    return {
        "file_record": file_record,
        "rel_data_file": rel_data_file,
        "filename": filename,
        "is_sav": is_sav,
        "var_by_name": var_by_name,
        "lower_to_name": lower_to_name,
        "temporal_order": temporal_order,
        "call1_subset": call1_subset,
        "unit_of_analysis": unit_val,
        "id_variable": verified_id_var,
        "cluster_id_variable": verified_cluster_var,
        "documented_primary_weight": documented_primary_weight,
        "documented_weights": documented_weights,
        "documented_replicate_design": documented_replicate_design,
        "all_pv_vars": all_pv_vars,
        "tier3_exact": tier3_exact,
        "verified_claims": verified_claims,
        "dropped_claims": dropped_claims,
        "formula_fallback_used": formula_fallback_used,
        "dataset_title": call1.get("dataset_title") if isinstance(call1.get("dataset_title"), Mapping) else {},
        "source_citation": str(call1.get("source_citation") or "").strip(),
    }


# ---------------------------------------------------------------------------
# Host subset row count & missing-share measurement (M5, M6)
# ---------------------------------------------------------------------------


def _measure_host_subset_and_missing(
    raw_path: Path,
    *,
    is_sav: bool,
    columns: Sequence[str],
    subset: Optional[Mapping[str, Any]],
    var_missing_codes: Mapping[str, list[Any]],
    var_value_codes: Mapping[str, list[Any]],
    level_cols: Optional[Sequence[str]] = None,
    out_levels: Optional[dict[str, set[str]]] = None,
) -> tuple[int, dict[str, float]]:
    """Measure exact subset row count and per-column pct_missing on the host.

    Reads ONLY the requested columns (+ subset column), never sends any row
    value to the model, uses ``user_missing=True`` on SPSS files to mask both
    system-missing and declared missing values/ranges, and honors ``CELL_CAP``.
    """
    import pandas as pd

    filename = raw_path.name
    unique_cols = list(dict.fromkeys(str(c) for c in columns if str(c).strip()))
    sub_var = str(subset["variable"]) if subset else None
    sub_val = subset["value"] if subset else None
    read_cols = list(unique_cols)
    level_col_set = {str(c) for c in (level_cols or ()) if str(c) in unique_cols}
    if sub_var and sub_var not in read_cols:
        read_cols.append(sub_var)
    if not read_cols:
        raise DatasetStageStop(
            f"No raw columns to measure in {filename}.",
            code="no_columns_to_measure",
        )

    if is_sav:
        import pyreadstat

        try:
            _, meta = pyreadstat.read_sav(
                str(raw_path), metadataonly=True, user_missing=True
            )
        except Exception as exc:
            raise DatasetStageStop(
                f"{filename} metadata could not be read ({type(exc).__name__}).",
                code="data_read_error",
            ) from exc
        if meta.number_rows is None:
            raise DatasetStageStop(
                f"{filename} does not report its row count, so it is not read.",
                code="data_read_error",
            )
        total_rows = int(meta.number_rows)
        cells = total_rows * len(read_cols)
        if cells > spss_extraction.CELL_CAP:
            raise DatasetStageStop(
                f"{filename} holds {total_rows} rows; reading {len(read_cols)} columns is "
                f"{cells} cells, above the limit of {spss_extraction.CELL_CAP}.",
                code="cell_cap_exceeded",
            )
        try:
            frame, _ = pyreadstat.read_sav(
                str(raw_path),
                usecols=read_cols,
                user_missing=True,
                disable_datetime_conversion=True,
                apply_value_formats=False,
            )
        except Exception as exc:
            raise DatasetStageStop(
                f"{filename} could not be read ({type(exc).__name__}).",
                code="data_read_error",
            ) from exc
        readstat_types = getattr(meta, "readstat_variable_types", None) or {}
        missing_ranges = getattr(meta, "missing_ranges", None) or {}

        if sub_var is not None:
            sub_is_text = readstat_types.get(sub_var) == "string"
            if sub_is_text:
                target_text = str(sub_val).rstrip()
                ser = frame[sub_var]
                keep = (ser.notna() & (ser.astype(str).str.rstrip() == target_text)).astype(bool)
            else:
                try:
                    target_num = float(sub_val)
                except (TypeError, ValueError) as exc:
                    raise DatasetStageStop(
                        f"Subset value {sub_val!r} is not numeric for numeric variable {sub_var!r}.",
                        code="invalid_subset",
                    ) from exc
                nums = pd.to_numeric(frame[sub_var], errors="coerce")
                keep = (nums == target_num).fillna(False).astype(bool)
            frame = frame.loc[keep].reset_index(drop=True)

        n_rows = int(len(frame))
        if n_rows < 2:
            raise DatasetStageStop(
                f"The selected sample in {filename} holds {n_rows} row(s); at least 2 rows are required.",
                code="empty_or_tiny_subset",
            )

        pct_by_col: dict[str, float] = {}
        for col in unique_cols:
            is_text = readstat_types.get(col) == "string"
            declared = spss_extraction._DeclaredMissing.from_meta(
                missing_ranges.get(col), is_text=is_text
            )
            reg_miss = var_missing_codes.get(col) or []
            reg_val = var_value_codes.get(col) or []
            # S2: match spss_extraction.py:560-566 -- refuse value_codes declared missing by the .sav file!
            for item in reg_val:
                if declared.matches_value(item, is_text=is_text):
                    raise DatasetStageStop(
                        f"Variable {col!r} lists {item!r} in value_codes, "
                        f"but {filename} declares it as a missing value/range.",
                        code="codebook_code_conflict",
                    )
            if is_text:
                series = frame[col]
                non_null = series.notna()
                stripped = series.where(~non_null, series.astype(str).str.rstrip())
                empty_mask = (non_null & (stripped == "")).astype(bool)
                decl_mask = declared.mask_text(stripped, non_null)
                rm_targets = {c.rstrip() for c in reg_miss if isinstance(c, str)}
                rv_targets = {c.rstrip() for c in reg_val if isinstance(c, str)}
                rm_mask = (
                    (non_null & stripped.isin(rm_targets).fillna(False)).astype(bool)
                    if rm_targets
                    else pd.Series(False, index=frame.index, dtype=bool)
                )
                rv_mask = (
                    (non_null & stripped.isin(rv_targets).fillna(False)).astype(bool)
                    if rv_targets
                    else pd.Series(False, index=frame.index, dtype=bool)
                )
                is_missing = (~non_null) | empty_mask | decl_mask | (rm_mask & ~rv_mask)
                if out_levels is not None and col in level_col_set:
                    gl = analysis_engine.group_labels(stripped[~is_missing]).dropna()
                    out_levels[col] = {str(v) for v in gl.unique()[:25]}
            else:
                numbers = pd.to_numeric(frame[col], errors="coerce").astype("float64")
                decl_mask = declared.mask_numeric(numbers)
                rm_nums = [
                    float(c)
                    for c in reg_miss
                    if isinstance(c, (int, float)) and not isinstance(c, bool)
                ]
                rv_nums = [
                    float(c)
                    for c in reg_val
                    if isinstance(c, (int, float)) and not isinstance(c, bool)
                ]
                rm_mask = (
                    numbers.isin(rm_nums).fillna(False).astype(bool)
                    if rm_nums
                    else pd.Series(False, index=frame.index, dtype=bool)
                )
                rv_mask = (
                    numbers.isin(rv_nums).fillna(False).astype(bool)
                    if rv_nums
                    else pd.Series(False, index=frame.index, dtype=bool)
                )
                is_missing = numbers.isna() | decl_mask | (rm_mask & ~rv_mask)
                if out_levels is not None and col in level_col_set:
                    gl = analysis_engine.group_labels(numbers[~is_missing]).dropna()
                    out_levels[col] = {str(v) for v in gl.unique()[:25]}
            pct_by_col[col] = round(float(is_missing.mean() * 100.0), 2)
        return n_rows, pct_by_col

    # CSV path (M6: no subset allowed; chunked read honoring CELL_CAP)
    n_rows = 0
    miss_counts = {col: 0 for col in unique_cols}
    chunk_rows = max(1, min(100_000, spss_extraction.CELL_CAP // max(1, len(unique_cols))))
    loaded_ok = False
    last_exc: Optional[Exception] = None
    csv_levels: dict[str, set[str]] = {c: set() for c in level_col_set}
    for enc in ("utf-8", "latin-1"):
        try:
            n_rows = 0
            miss_counts = {col: 0 for col in unique_cols}
            csv_levels = {c: set() for c in level_col_set}
            for chunk in pd.read_csv(
                raw_path, usecols=unique_cols, encoding=enc, chunksize=chunk_rows, low_memory=False
            ):
                n_rows += int(len(chunk))
                if n_rows * len(unique_cols) > spss_extraction.CELL_CAP:
                    raise DatasetStageStop(
                        f"{filename} exceeds cell cap {spss_extraction.CELL_CAP} on selected columns.",
                        code="cell_cap_exceeded",
                    )
                for col in unique_cols:
                    ser = chunk[col]
                    rm = var_missing_codes.get(col) or []
                    rv = var_value_codes.get(col) or []
                    mask = ser.isna()
                    if ser.dtype == object or str(ser.dtype).startswith("str"):
                        stripped = ser.astype(str).str.strip()
                        mask = mask | (ser.notna() & (stripped == ""))
                        rm_str = {str(c).strip() for c in rm}
                        rv_str = {str(c).strip() for c in rv}
                        if rm_str:
                            mask = mask | (ser.notna() & stripped.isin(rm_str) & ~stripped.isin(rv_str))
                    else:
                        rm_num = [float(c) for c in rm if isinstance(c, (int, float)) and not isinstance(c, bool)]
                        rv_num = [float(c) for c in rv if isinstance(c, (int, float)) and not isinstance(c, bool)]
                        if rm_num:
                            mask = mask | (ser.isin(rm_num) & ~ser.isin(rv_num))
                    miss_counts[col] += int(mask.sum())
                    if out_levels is not None and col in level_col_set and len(csv_levels[col]) < 25:
                        gl = analysis_engine.group_labels(ser[~mask]).dropna()
                        for v in gl.unique():
                            csv_levels[col].add(str(v))
                            if len(csv_levels[col]) >= 25:
                                break
            loaded_ok = True
            break
        except DatasetStageStop:
            raise
        except UnicodeDecodeError as exc:
            last_exc = exc
            continue
        except Exception as exc:
            raise DatasetStageStop(
                f"{filename} could not be read ({type(exc).__name__}).",
                code="data_read_error",
            ) from exc
    if not loaded_ok:
        raise DatasetStageStop(
            f"{filename} could not be decoded ({type(last_exc).__name__ if last_exc else 'error'}).",
            code="data_read_error",
        )
    if n_rows < 2:
        raise DatasetStageStop(
            f"{filename} holds {n_rows} row(s); at least 2 rows are required.",
            code="empty_or_tiny_subset",
        )
    pct_by_col = {
        col: round(float(miss_counts[col]) / float(n_rows) * 100.0, 2)
        for col in unique_cols
    }
    if out_levels is not None:
        out_levels.update(csv_levels)
    return n_rows, pct_by_col


# ---------------------------------------------------------------------------
# Display-name sanitization & codebook code type-matching (M4)
# ---------------------------------------------------------------------------


def _sanitize_name_text(raw: Any, fallback: str, limit: int) -> str:
    """Ensure display_name / full_name satisfies registry_resolver.NAME_TEXT_FORM."""
    text = " ".join(str(raw or "").split())
    text = re.sub(r"-{2,}", "-", text)
    text = re.sub(r"'{2,}", "'", text)
    # Strip any characters outside allowed ASCII set
    text = re.sub(r"[^A-Za-z0-9 :().,/'-]", "", text).strip()
    text = re.sub(r"\s+", " ", text).strip()
    while text and not re.match(r"^[A-Za-z0-9]", text):
        text = text[1:].strip()
    if len(text) > limit:
        text = text[:limit].rstrip()
    while text and not re.search(r"[A-Za-z0-9).']$", text):
        text = text[:-1].rstrip()
    if (
        text
        and len(text) <= limit
        and registry_resolver.NAME_TEXT_FORM.fullmatch(text) is not None
        and registry_resolver.NAME_DOUBLED_MARK.search(text) is None
    ):
        return text
    return fallback[:limit]


def _coerce_codebook_codes(
    raw_codes: Any,
    *,
    is_numeric: bool,
    allow_mixed: bool = False,
) -> list[Any]:
    if not isinstance(raw_codes, list):
        return []
    out: list[Any] = []
    seen: set[tuple[str, Any]] = set()
    for item in raw_codes:
        if isinstance(item, bool) or item is None:
            continue
        if allow_mixed:
            if isinstance(item, (int, float)) and math.isfinite(float(item)):
                val: Any = int(item) if float(item).is_integer() else float(item)
                key: tuple[str, Any] = ("num", float(val))
            elif isinstance(item, str):
                s = item.rstrip()
                if not s:
                    continue
                try:
                    num = float(s.strip())
                except ValueError:
                    val = s
                    key = ("str", s)
                else:
                    if math.isfinite(num):
                        val = int(num) if num.is_integer() else num
                        key = ("num", float(val))
                    else:
                        continue
            else:
                continue
        elif is_numeric:
            if isinstance(item, (int, float)) and math.isfinite(float(item)):
                val = int(item) if float(item).is_integer() else float(item)
            elif isinstance(item, str):
                try:
                    num = float(item.strip())
                except ValueError:
                    continue
                if not math.isfinite(num):
                    continue
                val = int(num) if num.is_integer() else num
            else:
                continue
            key = ("num", float(val))
        else:
            val = str(item).rstrip()
            if not val:
                continue
            key = ("str", val)
        if key not in seen:
            seen.add(key)
            out.append(val)
    return out


# ---------------------------------------------------------------------------
# Strict resume check (S1, S2, M3)
# ---------------------------------------------------------------------------


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _fingerprint_data_files(
    data_files: Sequence[str | os.PathLike[str]],
    raw_data_dir: Path,
) -> list[dict[str, Any]]:
    """Deterministic, fast fingerprint of caller --files for strict resume (S1)."""
    raw_resolved = raw_data_dir.resolve()
    fps: list[dict[str, Any]] = []
    for item in data_files:
        p = Path(item)
        if not p.is_file():
            raise DatasetStageStop(
                f"Data file does not exist: {item}",
                code="missing_data_files",
            )
        p_res = p.resolve()
        try:
            rel_path = str(p_res.relative_to(raw_resolved)).replace("\\", "/")
        except ValueError:
            rel_path = p.name
        size = int(p_res.stat().st_size)
        h = hashlib.sha256()
        if size <= 1_048_576:
            h.update(p_res.read_bytes())
            mode = "full_sha256"
        else:
            h.update(f"{size}:".encode("ascii"))
            with p_res.open("rb") as fh:
                h.update(fh.read(65_536))
                fh.seek(max(0, size - 65_536))
                h.update(fh.read(65_536))
            mode = "head_tail_sha256"
        fps.append(
            {
                "rel_path": rel_path,
                "size": size,
                "fingerprint_mode": mode,
                "fingerprint": h.hexdigest(),
            }
        )
    fps.sort(key=lambda d: (d["rel_path"], d["size"], d["fingerprint"]))
    return fps


def _try_resume(
    stage_dir: Path,
    *,
    dataset_name: str,
    question_sha256: str,
    cli_subset: Optional[dict[str, Any]],
    doc_hashes: Mapping[str, str],
    data_files_fp: Sequence[Mapping[str, Any]],
) -> Optional[StageResult]:
    """Enforce the strict resume contract (S1, S2, M3): zero model calls on exact match, loud stop on tamper/mismatch."""
    report_path = stage_dir / REPORT_FILE
    reg_path = stage_dir / REGISTRY_FILE
    spec_path = stage_dir / SPEC_FILE

    for p in (report_path, reg_path, spec_path):
        if p.is_symlink():
            raise DatasetStageStop(
                f"Stage file {p.name} in {stage_dir} is a symlink; symlinks are refused.",
                code="resume_symlink_refused",
            )

    if not report_path.exists():
        existing = [p.name for p in (reg_path, spec_path) if p.exists()]
        if existing:
            raise DatasetStageStop(
                f"Stage folder {stage_dir} already contains {', '.join(existing)} "
                f"without {REPORT_FILE}; refusing to overwrite unrecorded files.",
                code="stage_folder_not_empty",
            )
        return None

    try:
        report = json.loads(report_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise DatasetStageStop(
            f"Existing {REPORT_FILE} in {stage_dir} is unreadable or malformed ({type(exc).__name__}).",
            code="resume_report_corrupt",
        ) from exc
    if not isinstance(report, dict) or report.get("schema") != SCHEMA:
        raise DatasetStageStop(
            f"Existing {REPORT_FILE} in {stage_dir} has unexpected schema {report.get('schema') if isinstance(report, dict) else None!r}.",
            code="resume_report_corrupt",
        )

    if report.get("dataset_name") != dataset_name:
        raise DatasetStageStop(
            f"Existing {REPORT_FILE} is for dataset {report.get('dataset_name')!r}, "
            f"not {dataset_name!r}. Start a new stage folder.",
            code="resume_input_mismatch",
        )
    if report.get("question_sha256") != question_sha256:
        raise DatasetStageStop(
            f"Existing {REPORT_FILE} was generated for a different research question. "
            "Start a new stage folder.",
            code="resume_input_mismatch",
        )
    raw_rec_subset = report.get("cli_subset")
    try:
        recorded_cli_subset = _normalize_subset_obj(raw_rec_subset, "recorded report")
    except DatasetStageStop as exc:
        raise DatasetStageStop(
            f"Existing {REPORT_FILE} has malformed 'cli_subset': {exc.reason}",
            code="resume_report_corrupt",
        ) from exc
    if (cli_subset is None) != (recorded_cli_subset is None) or (
        cli_subset is not None
        and recorded_cli_subset is not None
        and not _subsets_equal(cli_subset, recorded_cli_subset)
    ):
        raise DatasetStageStop(
            f"Existing {REPORT_FILE} recorded subset {recorded_cli_subset!r}, "
            f"not {cli_subset!r}. Start a new stage folder.",
            code="resume_input_mismatch",
        )
    rec_doc_hashes = report.get("doc_hashes")
    if not isinstance(rec_doc_hashes, dict) or not all(
        isinstance(k, str) and isinstance(v, str) for k, v in rec_doc_hashes.items()
    ):
        raise DatasetStageStop(
            f"Existing {REPORT_FILE} has malformed 'doc_hashes'.",
            code="resume_report_corrupt",
        )
    if rec_doc_hashes != dict(doc_hashes):
        raise DatasetStageStop(
            f"Documentation files changed since {REPORT_FILE} was recorded. "
            "Start a new stage folder.",
            code="resume_input_mismatch",
        )
    rec_data_files = report.get("data_files")
    if not isinstance(rec_data_files, list) or not all(
        isinstance(item, dict) for item in rec_data_files
    ):
        raise DatasetStageStop(
            f"Existing {REPORT_FILE} has missing or malformed 'data_files' fingerprints.",
            code="resume_report_corrupt",
        )
    if rec_data_files != [dict(item) for item in data_files_fp]:
        raise DatasetStageStop(
            f"Input data files (--files) changed since {REPORT_FILE} was recorded. "
            "Start a new stage folder.",
            code="resume_input_mismatch",
        )

    rec_subset_rows = report.get("subset_rows")
    if isinstance(rec_subset_rows, bool) or not isinstance(rec_subset_rows, int) or rec_subset_rows < 0:
        raise DatasetStageStop(
            f"Existing {REPORT_FILE} has invalid 'subset_rows' ({rec_subset_rows!r}).",
            code="resume_report_corrupt",
        )
    rec_dropped = report.get("dropped_claims")
    if rec_dropped is not None and not isinstance(rec_dropped, list):
        raise DatasetStageStop(
            f"Existing {REPORT_FILE} has invalid 'dropped_claims' ({type(rec_dropped).__name__}).",
            code="resume_report_corrupt",
        )

    rec_reg_sha = str(report.get("registry_sha256") or "")
    rec_spec_sha = str(report.get("spec_sha256") or "")
    if not _SHA256_RE.fullmatch(rec_reg_sha) or not _SHA256_RE.fullmatch(rec_spec_sha):
        raise DatasetStageStop(
            f"Existing {REPORT_FILE} has missing or invalid registry/spec hashes.",
            code="resume_report_corrupt",
        )
    if not reg_path.is_file() or not spec_path.is_file():
        raise DatasetStageStop(
            f"Existing {REPORT_FILE} expects {REGISTRY_FILE} and {SPEC_FILE}, "
            "but one or both are missing.",
            code="resume_file_missing",
        )
    cur_reg_sha = _sha256_file(reg_path)
    cur_spec_sha = _sha256_file(spec_path)
    if cur_reg_sha != rec_reg_sha:
        raise DatasetStageStop(
            f"{REGISTRY_FILE} sha256 ({cur_reg_sha}) does not match recorded "
            f"{REPORT_FILE} sha256 ({rec_reg_sha}).",
            code="resume_hash_mismatch",
        )
    if cur_spec_sha != rec_spec_sha:
        raise DatasetStageStop(
            f"{SPEC_FILE} sha256 ({cur_spec_sha}) does not match recorded "
            f"{REPORT_FILE} sha256 ({rec_spec_sha}).",
            code="resume_hash_mismatch",
        )
    return StageResult(
        stage_dir=str(stage_dir),
        dataset_name=dataset_name,
        task_type=str(report.get("task_type") or ""),
        registry_path=str(reg_path),
        spec_path=str(spec_path),
        report_path=str(report_path),
        registry_sha256=cur_reg_sha,
        spec_sha256=cur_spec_sha,
        subset_rows=rec_subset_rows,
        resumed=True,
        model_calls_made=0,
        feasibility_verdict=str(report.get("feasibility_verdict") or "CLEAN"),
        dropped_claims=tuple(rec_dropped or ()),
        formula_fallback_used=bool(report.get("formula_fallback_used")),
    )


# ---------------------------------------------------------------------------
# Terminal refusal writer (M1, J10-M3)
# ---------------------------------------------------------------------------


def _write_stage_status(
    stage_dir: Path,
    *,
    terminal_state: str,
    released: Optional[bool],
    dataset_name: str,
    task_type: Optional[str] = None,
    stop_reason: Optional[str] = None,
) -> None:
    status_path = stage_dir / RUN_STATUS_FILE
    if status_path.exists():
        return
    payload: dict[str, Any] = {
        "schema": SCHEMA,
        "status_written_by": "dataset_stage",
        "terminal_state": terminal_state,
        "released": released,
        "dataset": dataset_name,
        "task_type": task_type,
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    if stop_reason is not None:
        payload["stop_reason"] = stop_reason
    status_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _write_stage_refusal(
    stage_dir: Path,
    *,
    dataset_name: str,
    task_type: Optional[str],
    question: str,
    reason: str,
) -> None:
    """Write run_outcome.md and terminal run_status.json into a VALID stage_dir (M1)."""
    stage_dir.mkdir(parents=True, exist_ok=True)
    status_path = stage_dir / RUN_STATUS_FILE
    if not status_path.exists():
        run_outcome.write_run_outcome(
            str(stage_dir),
            dataset=dataset_name,
            task_type=task_type,
            user_prompt=question,
            refused=reason,
        )
        _write_stage_status(
            stage_dir,
            terminal_state="STAGE_REFUSED",
            released=False,
            dataset_name=dataset_name,
            task_type=task_type,
            stop_reason=reason,
        )


# ---------------------------------------------------------------------------
# Prompt text builders (Part 4 & Part 6)
# ---------------------------------------------------------------------------


_CALL1_SYSTEM_PROMPT = (
    "You are the EDM-ARS Dataset Design Reader. Read the sanitized file summary "
    "(all row counts and set sizes are omitted) and the provided documentation "
    "excerpts. Return ONLY ONE valid JSON object (no markdown commentary) with "
    "these keys:\n"
    "- primary_data_file: string path of the chosen single data file from files_overview.\n"
    "- needs_join: boolean (true ONLY if answering the question requires joining multiple files).\n"
    "- needs_multi_country: boolean (true ONLY if stacking multiple countries is required).\n"
    "- dataset_title: {\"display_name\": \"<=80 ASCII chars\", \"full_name\": \"<=160 ASCII chars\"}.\n"
    "- source_citation: string bibliographic citation of the dataset technical report.\n"
    "- unit_of_analysis: REQUIRED {\"value\": \"<e.g. student respondent>\", \"citation\": <citation>}.\n"
    "- waves: REQUIRED {\"temporal_order\": [\"<wave_id>\", ...], \"citation\": <citation>}.\n"
    "- subset: optional {\"variable\": \"<col>\", \"value\": \"<val>\", \"citation\": <citation>} (must match requested_subset if given).\n"
    "- identifier: optional {\"id_variable\": \"<record_id_col>\", \"id_citation\": <citation>, "
    "\"cluster_id_variable\": \"<school_or_cluster_id_col>\", \"cluster_citation\": <citation>}.\n"
    "- weights: optional {\"primary_weight\": \"<weight_col>\", \"citation\": <citation>}.\n"
    "- replicate_weights: optional {\"method\": \"<e.g. BRR-FAY or JRR>\", \"count\": <optional positive int or null; include ONLY if that exact count appears in the same cited passage>, "
    "\"factor\": \"<optional e.g. 0.5; include ONLY if that factor appears in the same cited passage>\", \"pattern\": \"<optional pattern from candidates>\", "
    "\"variables\": [\"<rep_col_1>\", ...], \"zone_variable\": \"<optional jk zone>\", "
    "\"replicate_code_variable\": \"<optional jk rep>\", \"citation\": <citation>}.\n"
    "- plausible_values: optional list of [{\"domain\": \"<domain>\", \"count\": <optional positive int or null; include ONLY if that exact count appears in the same cited passage>, "
    "\"pattern\": \"<optional pattern>\", \"variables\": [\"<pv_col_1>\", ...], \"citation\": <citation>}].\n"
    "- missing_codes_convention: optional {\"summary\": \"<short text>\", \"citation\": <citation>}.\n\n"
    "CITATION OBJECT FORMAT (<citation>):\n"
    "- For a PDF or text/Markdown excerpt (has integer 'page'): "
    "{\"document\": \"<exact document string from documentation_excerpts>\", \"page\": <exact 1-based integer page>, "
    "\"passage\": \"<exact verbatim contiguous substring of 12 to 1200 chars copied directly from that excerpt>\"}.\n"
    "- For an .xlsx codebook excerpt (has string 'sheet'): "
    "{\"document\": \"<exact document string>\", \"sheet\": \"<exact sheet string>\", "
    "\"passage\": \"<exact verbatim contiguous substring of 12 to 1200 chars copied from that excerpt>\"}.\n"
    "CRITICAL VERIFICATION RULES:\n"
    "1. Copy 'passage' character-for-character from documentation_excerpts; NEVER paraphrase, add '...', or invent page numbers.\n"
    "2. Every cited 'passage' MUST contain the claim's anchoring token(s): "
    "unit_of_analysis.citation.passage must contain the unit noun from unit_of_analysis.value (e.g. 'student' or 'respondent'); "
    "when claiming a variable name (id_variable, cluster_id_variable, primary_weight, subset.variable, zone_variable, replicate_code_variable), "
    "a replicate_weights.factor, or a numeric count (replicate_weights.count, plausible_values[i].count), that exact variable name, factor, or count (digits or number word) MUST appear inside 'passage'; "
    "replicate-set citations must include a replicate variable name or 'replicate'/'BRR'/'Fay'/'jackknife', and plausible_values citations must include a PV variable name or 'plausible'/'PV'. "
    "If no provided excerpt states an optional item or sub-field verbatim, omit it (or set optional count/factor to null) rather than guessing."
)

_CALL2_SYSTEM_PROMPT = (
    "You are the EDM-ARS Research Spec & Variable Selector. Map the user's "
    "research question to one supported study kind (psychometrics, causal_soo, "
    "causal_itr, or prediction) using ONLY variables present in variable_catalog "
    "(never use plausible_value_variables_excluded or tier3_excluded_variables). "
    "EDM-ARS analyzes one unweighted file without plausible-value combination or "
    "replicate variance, refuses prediction on one-wave data, and refuses causal_did "
    "on non-panel datasets. Return ONLY ONE valid JSON object with:\n"
    "- can_answer: boolean (false if question cannot be answered honestly within limits).\n"
    "- refusal_reason: string (when can_answer is false).\n"
    "- requires_join / requires_multi_country / requires_plausible_values / requires_replicate_variance: booleans.\n"
    "- task_type: one of \"psychometrics\", \"causal_soo\", \"causal_itr\", \"prediction\".\n"
    "- spec: JSON object of study specification fields:\n"
    "  * For \"psychometrics\": REQUIRED \"research_question\" (str), \"scale_name\" (str), "
    "\"construct_type\" (\"reflective\"), \"factor_structure\" (e.g. \"1-factor\"), "
    "\"item_columns\" (list of >=3 numeric item variable names from variable_catalog), "
    "\"factor_model\" (lavaan string, e.g. \"SCALE =~ ITEM1 + ITEM2 + ITEM3\", where LHS latent name is NOT a raw column name), "
    "\"grouping_vars\" (list of discrete categorical grouping variable names from variable_catalog, e.g. gender; NEVER continuous scale indices), "
    "\"method_battery\" (subset/all of [\"P1\", \"P2\", \"P3\", \"P4\", \"P5\", \"P6\"]), "
    "\"response_labels\" (JSON object mapping label string -> numeric integer code, e.g. {\"Strongly agree\": 1, \"Agree\": 2, \"Disagree\": 3, \"Strongly disagree\": 4} matching real_value_labels), "
    "optional \"grouping_levels\" (object mapping any >2-category grouping_var to a list of >=2 compared level labels/codes, e.g. {\"SES_QUARTILE\": [\"Lowest\", \"Highest\"]}), "
    "and optional \"reverse_items\" (list of item names if reverse-keyed).\n"
    "  * For \"causal_soo\": REQUIRED \"treatment\" ({\"variable\": \"...\", \"operationalization\": \"...\"}), "
    "\"outcome\" ({\"variable\": \"...\", \"type\": \"binary\"|\"continuous\"}), \"adjustment_set\" (list of covariate names), "
    "\"target_estimand_hint\" (\"ATE\" or \"ATT\"), \"primary_method\" (\"M4\"|\"M1\"|\"M2\"|\"M3\"), \"comparator_method\" (\"M1\").\n"
    "  * For \"causal_itr\": same as causal_soo plus REQUIRED \"rule_covariates\" (non-empty subset of adjustment_set), \"primary_method\": \"M6\", "
    "and optional \"heterogeneity_subgroups\" (list of discrete subgroup variable names).\n"
    "  * For \"prediction\": REQUIRED \"outcome_variable\" (str), \"predictor_set\" (list of variable names from an earlier wave than outcome).\n"
    "- variable_declarations: list of objects for EVERY variable used in spec:\n"
    "  {\"name\": \"<exact var name>\", \"label\": \"<clean human-readable label without raw code>\", "
    "\"type\": \"ordinal\"|\"categorical\"|\"continuous\"|\"binary\", "
    "\"protected_attribute\": <true for demographic/grouping vars, else false>, "
    "\"value_codes\": [<valid non-missing codes from real_value_labels if discrete/ordinal>], "
    "\"wave\": \"<optional wave id from verified_design.temporal_order when multi-wave>\", "
    "\"missing_codes\": [<optional undocumented missing codes if cited in documentation>], "
    "\"citation\": \"file_declaration\" OR {\"document\": \"<exact document string from documentation_excerpts>\", "
    "\"page\": <1-based integer page for PDF/text> OR \"sheet\": \"<exact sheet string for .xlsx codebook, never 'page'>\", "
    "\"passage\": \"<exact verbatim contiguous substring of 12 to 1200 chars from documentation_excerpts containing <exact var name>, never '...'>\"} "
    "(if <exact var name> does not appear verbatim in documentation_excerpts, you MUST set \"citation\": \"file_declaration\")}."
)


def _split_prose_and_xlsx_corpora(
    corpus: dataset_docs.DocumentCorpus,
    sanitized_reader: Mapping[str, Any],
) -> tuple[dataset_docs.DocumentCorpus, dataset_docs.DocumentCorpus]:
    """Split prose documents (.pdf/.md/.txt) from .xlsx codebooks, preferring matching file-stem sheets."""
    prose_docs = tuple(d for d in corpus.documents if d.kind != "xlsx")
    raw_xlsx_docs = tuple(d for d in corpus.documents if d.kind == "xlsx")
    input_stems = {
        Path(str(f.get("path") or "")).stem.lower()
        for f in (sanitized_reader.get("files") or [])
        if isinstance(f, Mapping) and f.get("path")
    }
    filtered_xlsx: list[dataset_docs.LoadedDocument] = []
    for doc in raw_xlsx_docs:
        matched_units = tuple(
            u for u in doc.units if str(u.locator).lower() in input_stems
        )
        if matched_units:
            filtered_xlsx.append(
                dataset_docs.LoadedDocument(
                    path=doc.path,
                    name=doc.name,
                    rel_name=doc.rel_name,
                    kind=doc.kind,
                    sha256=doc.sha256,
                    units=matched_units,
                    truncated=doc.truncated,
                )
            )
        else:
            filtered_xlsx.append(doc)
    return (
        dataset_docs.DocumentCorpus(
            documents=prose_docs, ambiguous_basenames=corpus.ambiguous_basenames
        ),
        dataset_docs.DocumentCorpus(
            documents=tuple(filtered_xlsx), ambiguous_basenames=corpus.ambiguous_basenames
        ),
    )


def _dedup_excerpts(items: Sequence[Mapping[str, Any]], limit: int) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    seen: set[tuple[Any, Any, Any, str]] = set()
    for item in items:
        key = (
            item.get("document"),
            item.get("page"),
            item.get("sheet"),
            str(item.get("excerpt") or ""),
        )
        if key not in seen:
            seen.add(key)
            out.append(dict(item))
            if len(out) >= limit:
                break
    return out


def _retrieve_call1_excerpts(
    corpus: dataset_docs.DocumentCorpus,
    sanitized_reader: Mapping[str, Any],
    cli_subset: Optional[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Retrieve high-signal prose pages and codebook variable snippets for Call 1 (zero host_only counts)."""
    prose_corpus, xlsx_corpus = _split_prose_and_xlsx_corpora(corpus, sanitized_reader)
    id_toks: list[str] = []
    wt_toks: list[str] = []
    rep_toks: list[str] = []
    pv_toks: list[str] = []
    for frec in sanitized_reader.get("files") or []:
        if not isinstance(frec, Mapping):
            continue
        cands = frec.get("candidates") if isinstance(frec.get("candidates"), Mapping) else {}
        for x in (cands.get("identifiers") or [])[:4]:
            if isinstance(x, Mapping) and isinstance(x.get("name"), str):
                id_toks.append(x["name"])
        for x in (cands.get("weights") or [])[:4]:
            if isinstance(x, Mapping) and isinstance(x.get("name"), str):
                wt_toks.append(x["name"])
        for rs in (cands.get("replicate_sets") or [])[:2]:
            if isinstance(rs, Mapping) and rs.get("members"):
                rep_toks.append(str(rs["members"][0]))
                rep_toks.append(str(rs["members"][-1]))
        for jk in (cands.get("jackknife_pairs") or [])[:2]:
            if isinstance(jk, Mapping):
                for jk_key in ("zone", "replicate_code"):
                    if isinstance(jk.get(jk_key), str):
                        rep_toks.append(jk[jk_key])
        for pv in (cands.get("plausible_value_sets") or [])[:2]:
            if isinstance(pv, Mapping) and pv.get("members"):
                members = list(pv["members"])
                pv_toks.append(str(members[0]))
                if len(members) > 1:
                    pv_toks.append(str(members[-1]))

    prose_excerpts: list[dict[str, Any]] = []
    xlsx_excerpts: list[dict[str, Any]] = []
    if prose_corpus.documents:
        prose_topics: list[tuple[list[str], int]] = [
            (
                [
                    "respondent", "target population", "student files", "public-use files",
                    "unit of analysis", "longitudinal", "cross-sectional", "wave",
                ],
                4,
            ),
            (id_toks + ["merged to the school", "school id", "student id", "cluster"], 3),
            (
                wt_toks + rep_toks + [
                    "sampling weight", "replicate weights", "replicate estimates",
                    "fay", "jackknife",
                ],
                4,
            ),
            (pv_toks + ["plausible values are produced", "plausible values", "missing"], 3),
        ]
        if cli_subset and isinstance(cli_subset.get("variable"), str):
            prose_topics.append(([cli_subset["variable"]], 2))
        for terms, k in prose_topics:
            prose_excerpts.extend(
                dataset_docs.search_docs(
                    prose_corpus, terms, max_passages=k, window_chars=3200
                )
            )
    if xlsx_corpus.documents:
        var_probes: list[str] = []
        if cli_subset and isinstance(cli_subset.get("variable"), str):
            var_probes.append(cli_subset["variable"])
        for tok in id_toks[:3] + wt_toks[:2] + rep_toks[:2] + pv_toks[:2]:
            if tok not in var_probes:
                var_probes.append(tok)
        for tok in var_probes[:10]:
            xlsx_excerpts.extend(
                dataset_docs.search_docs(
                    xlsx_corpus, [tok], max_passages=1, window_chars=500
                )
            )
        xlsx_excerpts.extend(
            dataset_docs.search_docs(
                xlsx_corpus, ["Valid Skip", "Not Applicable"], max_passages=1, window_chars=500
            )
        )
    deduped = _dedup_excerpts(prose_excerpts, limit=12) + _dedup_excerpts(xlsx_excerpts, limit=12)
    if not deduped:
        deduped = _dedup_excerpts(
            dataset_docs.search_docs(
                corpus,
                ["weight", "replicate", "identifier", "student", "missing", "wave"],
                max_passages=12,
                window_chars=1200,
            ),
            limit=12,
        )
    return deduped


def _retrieve_call2_excerpts(
    corpus: dataset_docs.DocumentCorpus,
    sanitized_reader: Mapping[str, Any],
    q_keywords: Sequence[str],
    catalog: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Retrieve prose + family-diverse codebook excerpts matching the question and catalog (B62-6c, S2)."""
    prose_corpus, xlsx_corpus = _split_prose_and_xlsx_corpora(corpus, sanitized_reader)
    prose_excerpts: list[dict[str, Any]] = []
    xlsx_excerpts: list[dict[str, Any]] = []
    terms = list(q_keywords) or ["scale", "questionnaire", "variable", "missing"]
    if prose_corpus.documents:
        prose_excerpts.extend(
            dataset_docs.search_docs(
                prose_corpus, terms, max_passages=6, window_chars=2400
            )
        )
    if xlsx_corpus.documents:
        top_names = [
            str(entry["name"])
            for entry in list(catalog)[:24]
            if isinstance(entry, Mapping) and isinstance(entry.get("name"), str) and entry["name"]
        ]
        chosen_probes: list[str] = []
        seen_families: set[str] = set()
        for vname in top_names:
            m_fam = re.match(r"^[A-Za-z]+\d+", vname)
            fam = m_fam.group(0).upper() if m_fam is not None else vname[:5].upper()
            if fam not in seen_families:
                seen_families.add(fam)
                chosen_probes.append(vname)
                if len(chosen_probes) >= 12:
                    break
        if len(chosen_probes) < 12:
            for vname in top_names:
                if vname not in chosen_probes:
                    chosen_probes.append(vname)
                    if len(chosen_probes) >= 12:
                        break
        for vname in chosen_probes:
            xlsx_excerpts.extend(
                dataset_docs.search_docs(
                    xlsx_corpus, [vname], max_passages=1, window_chars=500
                )
            )
    deduped = _dedup_excerpts(prose_excerpts, limit=6) + _dedup_excerpts(xlsx_excerpts, limit=12)
    if not deduped:
        deduped = _dedup_excerpts(
            dataset_docs.search_docs(corpus, terms, max_passages=12, window_chars=1200),
            limit=12,
        )
    return deduped


def _build_call1_user_prompt(
    dataset_name: str,
    question: str,
    sanitized_reader: Mapping[str, Any],
    doc_excerpts: Sequence[Mapping[str, Any]],
    cli_subset: Optional[Mapping[str, Any]],
    raw_data_dir: str | os.PathLike[str] | None = None,
) -> str:
    payload = {
        "dataset_name": dataset_name,
        "question": question,
        "requested_subset": dict(cli_subset) if cli_subset else None,
        "files_overview": _compact_file_overview(sanitized_reader, raw_data_dir=raw_data_dir),
        "documentation_excerpts": list(doc_excerpts),
    }
    assert_no_host_only_markers(payload)
    return json.dumps(payload, indent=2, ensure_ascii=False)


def _build_call2_user_prompt(
    dataset_name: str,
    question: str,
    design_summary: Mapping[str, Any],
    variable_catalog: Sequence[Mapping[str, Any]],
    doc_excerpts: Sequence[Mapping[str, Any]],
    active_subset: Optional[Mapping[str, Any]],
) -> str:
    payload = {
        "dataset_name": dataset_name,
        "question": question,
        "active_subset": dict(active_subset) if active_subset else None,
        "verified_design": {
            "primary_data_file": design_summary["rel_data_file"],
            "unit_of_analysis": design_summary["unit_of_analysis"],
            "temporal_order": design_summary["temporal_order"],
            "id_variable": design_summary["id_variable"],
            "cluster_id_variable": design_summary["cluster_id_variable"],
            "documented_primary_weight": design_summary["documented_primary_weight"],
            "documented_replicate_design": design_summary["documented_replicate_design"],
            "plausible_value_variables_excluded": sorted(design_summary["all_pv_vars"]),
            "tier3_excluded_variables": sorted(design_summary["tier3_exact"]),
            "supported_study_kinds": sorted(SUPPORTED_TASK_TYPES),
        },
        "variable_catalog": list(variable_catalog),
        "documentation_excerpts": list(doc_excerpts),
    }
    assert_no_host_only_markers(payload)
    return json.dumps(payload, indent=2, ensure_ascii=False)


# ---------------------------------------------------------------------------
# Spec & Registry assembly + temp-dir validation before commit (Part 6 & 7)
# ---------------------------------------------------------------------------

_SAFE_FACTOR_TAG_RE = re.compile(r"^[A-Z]{3,16}$")
_FALLBACK_FACTOR_TAGS: tuple[str, ...] = (
    "FACA",
    "FACB",
    "FACC",
    "FACD",
    "FACE",
    "FACF",
    "FACG",
    "FACH",
)


def _is_safe_factor_lhs(tag: str, forbidden_upper: set[str]) -> bool:
    if not _SAFE_FACTOR_TAG_RE.fullmatch(tag):
        return False
    if tag in forbidden_upper:
        return False
    if table_checks._RAW_CODE_RE.search(tag) is not None:
        return False
    if table_checks._SNAKE_CASE_RE.search(tag) is not None:
        return False
    if table_checks._RESULT_KEY_RE.search(tag) is not None:
        return False
    return True


def _sanitize_factor_model_lhs(raw_model: str, forbidden_upper: set[str]) -> str:
    """Rewrite unsafe generated factor_model LHS names (e.g. F1, math_anxiety) to clean [A-Z]{3,16} tags (M-5-a)."""
    lines = str(raw_model or "").replace(";", "\n").splitlines()
    remap: dict[str, str] = {}
    used_tags: set[str] = set()
    for line in lines:
        if "=~" not in line:
            continue
        lhs = line.split("=~", 1)[0].strip()
        if not lhs or lhs in remap:
            continue
        if _is_safe_factor_lhs(lhs, forbidden_upper) and lhs not in used_tags:
            remap[lhs] = lhs
            used_tags.add(lhs)
            continue
        alpha = re.sub(r"[^A-Za-z]+", "", lhs).upper()[:12]
        if _is_safe_factor_lhs(alpha, forbidden_upper) and alpha not in used_tags:
            remap[lhs] = alpha
            used_tags.add(alpha)
            continue
        chosen_tag = "FACTOR"
        for cand in _FALLBACK_FACTOR_TAGS:
            if _is_safe_factor_lhs(cand, forbidden_upper) and cand not in used_tags:
                chosen_tag = cand
                break
        remap[lhs] = chosen_tag
        used_tags.add(chosen_tag)

    if not remap or all(k == v for k, v in remap.items()):
        return raw_model

    rebuilt: list[str] = []
    for line in lines:
        stripped = line.strip()
        if not stripped:
            continue
        if "=~" in stripped:
            lhs_part, rhs_part = stripped.split("=~", 1)
            lhs_clean = lhs_part.strip()
            new_lhs = remap.get(lhs_clean, lhs_clean)
            rebuilt.append(f"{new_lhs} =~ {rhs_part.strip()}")
        else:
            updated_line = stripped
            for old_name, new_name in remap.items():
                if old_name != new_name:
                    updated_line = re.sub(
                        rf"\b{re.escape(old_name)}\b", new_name, updated_line
                    )
            rebuilt.append(updated_line)
    return "\n".join(rebuilt)


def _infer_psychometric_ordinal_items(
    spec: Mapping[str, Any],
    item_cols: Sequence[str],
    decl_by_name: Mapping[str, Mapping[str, Any]],
    var_by_name: Mapping[str, Mapping[str, Any]],
) -> bool:
    resp_labels = spec.get("response_labels")
    if isinstance(resp_labels, Mapping) and 2 <= len(resp_labels) <= 10:
        return True
    resp_codes = spec.get("response_codes")
    if isinstance(resp_codes, list) and 2 <= len(resp_codes) <= 10:
        return True
    if not item_cols:
        return False
    for col in item_cols:
        decl = decl_by_name.get(col) or {}
        dtype = str(decl.get("type") or "").strip().lower()
        if dtype == "continuous":
            return False
        if dtype in {"ordinal", "binary"}:
            continue
        fmeta = var_by_name.get(col) or {}
        measure = str(fmeta.get("measure") or "").strip().lower()
        if measure == "scale":
            return False
        v_codes = decl.get("value_codes")
        if isinstance(v_codes, list) and 2 <= len(v_codes) <= 10:
            continue
        real_codes = ((fmeta.get("value_labels") or {}).get("real_codes")) if isinstance(fmeta.get("value_labels"), Mapping) else None
        if isinstance(real_codes, list) and 2 <= len(real_codes) <= 10:
            continue
        if measure != "ordinal":
            return False
    return True


def _synthesize_psychometric_displays(
    battery: Sequence[str], has_groups: bool, *, ordinal_items: bool = True
) -> list[dict[str, Any]]:
    bset = set(battery)
    main_entries: list[dict[str, Any]] = []
    appendix_entries: list[dict[str, Any]] = []

    if "P6" in bset and has_groups:
        main_entries.append(
            {
                "id": "psy_tab0_invariance",
                "kind": "table",
                "title": "Measurement Invariance Tests by Grouping Variable",
                "required": True,
                "main_text": True,
                "file": "tables/psy_tab0_invariance.tex",
            }
        )
    if "P1" in bset and ordinal_items:
        main_entries.append(
            {
                "id": "psy_tab1_items",
                "kind": "table",
                "title": "Item Descriptions and Response Distributions",
                "required": True,
                "main_text": True,
                "file": "tables/psy_tab1_items.tex",
            }
        )
    if "P3" in bset:
        main_entries.append(
            {
                "id": "psy_tab2_fit",
                "kind": "table",
                "title": "Model Fit Statistics",
                "required": True,
                "main_text": True,
                "file": "tables/psy_tab2_fit.tex",
            }
        )
        main_entries.append(
            {
                "id": "psy_tab3_loadings",
                "kind": "table",
                "title": "Standardized Loadings and Reliability",
                "required": True,
                "main_text": True,
                "file": "tables/psy_tab3_loadings.tex",
            }
        )
    if "P5" in bset and has_groups:
        main_entries.append(
            {
                "id": "psy_tab4_dif",
                "kind": "table",
                "title": "Differential Item Functioning by Item",
                "required": True,
                "main_text": True,
                "file": "tables/psy_tab4_dif.tex",
            }
        )
    if "P4" in bset:
        main_entries.append(
            {
                "id": "psy_fig1_information",
                "kind": "figure",
                "title": "Test Information and Conditional Standard Error",
                "required": True,
                "main_text": True,
                "graphic": "psy_fig1_information.pdf",
                "sidecar": "fig_psy_fig1_information.json",
                "helper": "psychometric_info_plot",
                "estimand": "test_information",
            }
        )
        if "P3" in bset:
            appendix_entries.append(
                {
                    "id": "psy_fig_a1_loadings",
                    "kind": "figure",
                    "title": "Standardized Loadings With Confidence Intervals",
                    "required": False,
                    "main_text": False,
                    "order": 101,
                    "graphic": "psy_fig_a1_loadings.pdf",
                    "sidecar": "fig_psy_fig_a1_loadings.json",
                    "helper": "loadings_dotplot",
                    "estimand": "standardized_loading",
                }
            )
    elif "P3" in bset:
        main_entries.append(
            {
                "id": "psy_fig1_loadings",
                "kind": "figure",
                "title": "Standardized Loadings With Confidence Intervals",
                "required": True,
                "main_text": True,
                "graphic": "psy_fig1_loadings.pdf",
                "sidecar": "fig_psy_fig1_loadings.json",
                "helper": "loadings_dotplot",
                "estimand": "standardized_loading",
            }
        )
    if "P5" in bset and has_groups:
        main_entries.append(
            {
                "id": "psy_fig2_dif",
                "kind": "figure",
                "title": "DIF Effect Sizes Against Flagging Thresholds",
                "required": True,
                "main_text": True,
                "graphic": "psy_fig2_dif.pdf",
                "sidecar": "fig_psy_fig2_dif.json",
                "helper": "dif_dotplot",
                "estimand": "dif_effect_size",
            }
        )

    for idx, entry in enumerate(main_entries, start=1):
        entry["order"] = idx
    return main_entries + appendix_entries


def _normalize_psychometric_spec(
    spec: dict[str, Any],
    *,
    decl_by_name: Mapping[str, Mapping[str, Any]],
    var_by_name: Mapping[str, Mapping[str, Any]],
    derived_decl_names: set[str],
) -> None:
    item_cols = [str(c).strip() for c in (spec.get("item_columns") or []) if str(c).strip()]
    grouping_vars = list(
        dict.fromkeys(str(g).strip() for g in (spec.get("grouping_vars") or []) if str(g).strip())
    )
    spec["grouping_vars"] = grouping_vars

    raw_battery = [str(m).strip().upper() for m in (spec.get("method_battery") or []) if str(m).strip()]
    if not isinstance(spec.get("estimator_plan"), Mapping):
        ordinal_items = _infer_psychometric_ordinal_items(
            spec, item_cols, decl_by_name, var_by_name
        )
        if ordinal_items:
            spec["estimator_plan"] = {
                "primary": "WLSMV",
                "ordinal_items": True,
                "numeric_sensitivity": "MLR",
                "declaration": (
                    "Ordinal CFA with WLSMV is the primary estimator for the ordinal items; "
                    "MLR on numeric-scored items is a labelled sensitivity analysis."
                ),
            }
        else:
            spec["estimator_plan"] = {
                "primary": "MLR",
                "ordinal_items": False,
                "declaration": (
                    "Robust maximum likelihood (MLR) CFA is the primary estimator for "
                    "continuous indicators."
                ),
            }
    else:
        ordinal_items = bool(spec["estimator_plan"].get("ordinal_items"))

    if not raw_battery:
        if ordinal_items:
            raw_battery = (
                ["P1", "P2", "P3", "P4", "P5", "P6"]
                if grouping_vars
                else ["P1", "P2", "P3", "P4"]
            )
        else:
            raw_battery = (
                ["P1", "P2", "P3", "P6"]
                if grouping_vars
                else ["P1", "P2", "P3"]
            )
    bset = set(raw_battery)
    if not grouping_vars:
        bset.discard("P5")
        bset.discard("P6")
    # Diff-M-1: continuous indicators cannot fit polytomous GRM (P4) or ordinal logistic DIF (P5)
    if not ordinal_items:
        bset.discard("P4")
        bset.discard("P5")
    # M-3-a: P2 (omega), P5, and P6 require P3 CFA fit/loadings for engine & psy_tab2_fit
    if bset & {"P2", "P5", "P6"}:
        bset.add("P3")
    ordered_battery = [m for m in analysis_engine.PSY_BATTERY if m in bset]
    if "P7" in bset and ordinal_items:
        ordered_battery.append("P7")
    if not ordered_battery:
        ordered_battery = ["P1", "P3"]
    spec["method_battery"] = ordered_battery

    if isinstance(spec.get("factor_model"), str) and spec["factor_model"].strip():
        forbidden_upper = {c.upper() for c in var_by_name} | {d.upper() for d in derived_decl_names} | {c.upper() for c in item_cols}
        spec["factor_model"] = _sanitize_factor_model_lhs(spec["factor_model"], forbidden_upper)

    raw_pa = spec.get("primary_analysis")
    cand_method = ""
    if isinstance(raw_pa, Mapping):
        cand_method = str(raw_pa.get("method") or "").strip().upper()
    elif isinstance(raw_pa, str):
        cand_method = raw_pa.strip().upper()
    engine_battery = [m for m in ordered_battery if m in analysis_engine.PSY_BATTERY]
    if cand_method not in engine_battery or (cand_method in {"P5", "P6"} and not grouping_vars):
        # M-3-b: prefer P6, P3, P4, P2, P1 ahead of P5
        cand_method = next(
            (m for m in ("P6", "P3", "P4", "P2", "P1", "P5") if m in engine_battery),
            engine_battery[0] if engine_battery else "P3",
        )

    need_pa_synth = (
        not isinstance(raw_pa, Mapping)
        or str(raw_pa.get("method") or "").strip().upper() != cand_method
        or not raw_pa.get("result_keys")
    )
    if need_pa_synth:
        if cand_method == "P6":
            pa_obj: dict[str, Any] = {
                "method": "P6",
                "label": "measurement invariance ladder (configural -> metric -> scalar) across grouping variables",
                "result_keys": [f"measurement_results.P6_invariance.{g}" for g in grouping_vars],
                "require_no_error": True,
            }
        elif cand_method == "P3":
            pa_obj = {
                "method": "P3",
                "label": (
                    "ordinal CFA (WLSMV) measurement model"
                    if ordinal_items
                    else "confirmatory factor analysis (MLR) measurement model"
                ),
                "result_keys": [
                    "measurement_results.P3_cfa.fit",
                    "measurement_results.P3_cfa.loadings",
                    "measurement_results.P3_cfa.estimator",
                ],
                "require_no_error": True,
            }
            if ordinal_items:
                pa_obj["estimator_requirement"] = {
                    "path": "measurement_results.P3_cfa.estimator",
                    "equals": "WLSMV",
                }
        elif cand_method == "P4":
            pa_obj = {
                "method": "P4",
                "label": "graded-response item calibration and marginal reliability",
                "result_keys": [
                    "measurement_results.P4_grm.params",
                    "measurement_results.P4_grm.marginal_reliability",
                ],
                "require_no_error": True,
            }
        elif cand_method == "P5":
            pa_obj = {
                "method": "P5",
                "label": "ordinal logistic differential item functioning across grouping variables",
                "result_keys": [f"measurement_results.P5_dif.{g}" for g in grouping_vars],
                "require_no_error": True,
            }
        elif cand_method == "P2":
            pa_obj = {
                "method": "P2",
                "label": "model-based omega reliability",
                "result_keys": ["measurement_results.P2_omega.omega_total"],
                "require_no_error": True,
            }
        else:
            pa_obj = {
                "method": "P1",
                "label": "classical test theory reliability and item descriptives",
                "result_keys": [
                    "measurement_results.P1_ctt.cronbach_alpha",
                    "measurement_results.P1_ctt.items",
                ],
                "require_no_error": True,
            }
        spec["primary_analysis"] = pa_obj

    if not isinstance(spec.get("required_displays"), list) or not spec["required_displays"]:
        spec["required_displays"] = _synthesize_psychometric_displays(
            ordered_battery, bool(grouping_vars), ordinal_items=ordinal_items
        )
        spec.setdefault("display_limit_main_text", 7)


def _normalize_causal_spec(spec: dict[str, Any], *, task_type: str) -> None:
    from src import figure_contract
    from src.causal_data_contract import _canonical_estimand

    estimand = (
        _canonical_estimand(spec.get("estimand"))
        or _canonical_estimand(spec.get("target_estimand_hint"))
        or "ATE"
    )
    spec["estimand"] = estimand
    spec["target_estimand_hint"] = estimand
    if not str(spec.get("comparator_method") or "").strip():
        spec["comparator_method"] = "M1"

    raw_sec = spec.get("secondary_methods")
    sec_list = (
        [str(m).strip().upper() for m in raw_sec if isinstance(m, str) and m.strip()]
        if isinstance(raw_sec, list)
        else []
    )

    if task_type == "causal_soo":
        pm = str(spec.get("primary_method") or "M4").strip().upper()
        if pm not in {"M1", "M2", "M3", "M4", "M5"} or (pm == "M2" and estimand != "ATT"):
            pm = "M4"
        spec["primary_method"] = pm
        if not sec_list:
            sec_list = ["M2", "M3", "M4", "M5"] if estimand == "ATT" else ["M3", "M4", "M5"]
        if estimand != "ATT":
            sec_list = [m for m in sec_list if m != "M2"]
        spec["secondary_methods"] = list(dict.fromkeys(sec_list))

        raw_pa = spec.get("primary_analysis")
        if (
            not isinstance(raw_pa, Mapping)
            or str(raw_pa.get("method") or "").strip().upper() != pm
            or not raw_pa.get("result_keys")
        ):
            spec["primary_analysis"] = {
                "method": pm,
                "label": f"{pm} ({estimand}) causal effect estimate with confidence interval",
                "result_keys": [
                    f"estimates.{pm}.point_estimate",
                    f"estimates.{pm}.se",
                    f"estimates.{pm}.ci_lower",
                    f"estimates.{pm}.ci_upper",
                ],
                "require_no_error": True,
            }
    elif task_type == "causal_itr":
        spec["primary_method"] = "M6"
        if not sec_list:
            sec_list = (
                ["M2", "M3", "M4", "M5", "M7"]
                if estimand == "ATT"
                else ["M3", "M4", "M5", "M7"]
            )
        else:
            if estimand != "ATT":
                sec_list = [m for m in sec_list if m != "M2"]
            if "M7" not in sec_list:
                sec_list.append("M7")
        spec["secondary_methods"] = list(dict.fromkeys(sec_list))

        raw_pa = spec.get("primary_analysis")
        if not isinstance(raw_pa, Mapping) or not raw_pa.get("result_keys"):
            spec["primary_analysis"] = {
                "method": "M7",
                "label": (
                    "cross-fitted policy-value evaluation of the learned pre-treatment "
                    "assignment rule: value gain versus the best constant assignment rule, "
                    "with its cluster-bootstrap confidence interval"
                ),
                "result_keys": [
                    "estimates.M7.value_gain_vs_best_constant",
                    "estimates.M7.gain_ci_lower",
                    "estimates.M7.gain_ci_upper",
                ],
                "require_no_error": True,
            }
        if not isinstance(spec.get("required_displays"), list) or not spec["required_displays"]:
            has_itr_subgroups = bool(
                spec.get("heterogeneity_subgroups") or spec.get("subgroup_analyses")
            )
            itr_main = [
                dict(entry)
                for entry in figure_contract.default_plan("itr")["main"]
                if has_itr_subgroups or entry.get("id") != "itr_tab3_subgroups"
            ]
            for idx, entry in enumerate(itr_main, start=1):
                entry["order"] = idx
            spec["required_displays"] = itr_main
            spec.setdefault("display_limit_main_text", 7)


def _build_spec_and_registry(
    *,
    dataset_name: str,
    question: str,
    call2: Mapping[str, Any],
    design: Mapping[str, Any],
    corpus: dataset_docs.DocumentCorpus,
    cli_subset: Optional[dict[str, Any]],
    raw_data_dir: Path,
) -> tuple[dict[str, Any], dict[str, Any], int, dict[str, Any], list[dict[str, Any]]]:
    """Verify Call 2, measure host missingness, build registry + spec dicts, and build onboarding summary."""
    from src.main import SPEC_KEYS_HONOURED, SPEC_KEYS_METADATA

    if call2.get("can_answer") is False:
        reason = str(call2.get("refusal_reason") or "").strip() or (
            "The research question cannot be answered with this dataset and the "
            "current EDM-ARS study kinds."
        )
        raise DatasetStageStop(reason, code="question_refused")
    if call2.get("requires_join") is True:
        raise DatasetStageStop(
            "This run reads one data file. A question that needs files joined or "
            "stacked is not supported yet.",
            code="join_unsupported",
        )
    if call2.get("requires_multi_country") is True:
        raise DatasetStageStop(
            "A question that stacks several countries is not supported yet.",
            code="multi_country_unsupported",
        )
    if call2.get("requires_plausible_values") is True:
        raise DatasetStageStop(
            "This question requires plausible-value achievement scores; "
            "this version of EDM-ARS does not combine plausible values yet.",
            code="plausible_values_unsupported",
        )
    if call2.get("requires_replicate_variance") is True:
        raise DatasetStageStop(
            "This question requires replicate-weight variance estimation; "
            "generated registries declare replicate weights unavailable in this version.",
            code="replicate_variance_unsupported",
        )

    task_type = str(call2.get("task_type") or "").strip()
    if task_type == "causal_did":
        raise DatasetStageStop(
            "causal_did reads only the ELS:2002 and HSLS:09 panel in this version.",
            code="causal_did_unsupported",
            task_type=task_type,
        )
    if task_type not in SUPPORTED_TASK_TYPES:
        raise DatasetStageStop(
            f"Unsupported study kind {task_type!r}; supported kinds are "
            f"{sorted(SUPPORTED_TASK_TYPES)}.",
            code="unsupported_task_type",
            task_type=task_type or None,
        )
    temporal_order: list[str] = list(design["temporal_order"])
    if task_type == "prediction" and len(temporal_order) < 2:
        wave_desc = (
            f"only one wave ({temporal_order[0]!r})"
            if len(temporal_order) == 1
            else "no waves"
        )
        raise DatasetStageStop(
            f"This run asks for a prediction study, but the data hold {wave_desc}, "
            "so no predictor comes before the outcome. A prediction study needs at least two waves.",
            code="one_wave_prediction_refused",
            task_type=task_type,
        )

    # Reconcile final subset across CLI, Call 1, and Call 2 (M6, C1)
    raw_c2_subset = call2.get("subset")
    c2_subset_citation = None
    if isinstance(raw_c2_subset, Mapping) and "citation" in raw_c2_subset:
        c2_subset_citation = raw_c2_subset.get("citation")
        raw_c2_subset = {k: v for k, v in raw_c2_subset.items() if k != "citation"}
    call2_subset = _normalize_subset_obj(raw_c2_subset, "Call 2")
    final_subset = _reconcile_subset(cli_subset, design["call1_subset"], call2_subset)

    var_by_name: Mapping[str, Mapping[str, Any]] = design["var_by_name"]
    lower_to_name: Mapping[str, str] = design["lower_to_name"]
    filename: str = design["filename"]
    is_sav: bool = design["is_sav"]

    c2_dropped_claims: list[dict[str, Any]] = []
    if final_subset is not None:
        if not is_sav:
            raise DatasetStageStop(
                "A subset is read only from an SPSS file (.sav or .zsav) in this version.",
                code="subset_unsupported_on_csv",
                task_type=task_type,
            )
        _require_var_in_dict(
            final_subset["variable"], var_by_name, lower_to_name, filename, "subset variable"
        )
        if c2_subset_citation is not None:
            sub2_chk = dataset_docs.verify_passage(
                corpus,
                c2_subset_citation,
                required_tokens=[final_subset["variable"]],
            )
            if not sub2_chk.ok:
                subset_already_verified = (
                    cli_subset is not None
                    or "citation_check" in (design.get("verified_claims") or {}).get("subset", {})
                )
                if subset_already_verified and dataset_docs.verify_passage(corpus, c2_subset_citation).ok:
                    c2_dropped_claims.append(
                        {
                            "claim": "call2.subset.citation",
                            "value": dict(final_subset),
                            "reason": sub2_chk.reason,
                        }
                    )
                else:
                    raise DatasetStageStop(
                        f"Call 2 subset citation failed verification: {sub2_chk.reason}",
                        code="design_verification_failed",
                        task_type=task_type,
                    )

    # Validate variable_declarations first (so prediction wave lookup can use them, M3)
    raw_decls = call2.get("variable_declarations")
    if raw_decls is None:
        raw_decls = []
    if not isinstance(raw_decls, list):
        raise DatasetStageStop(
            "Call 2 'variable_declarations' must be a list.",
            code="malformed_model_response",
            task_type=task_type,
        )
    decl_by_name: dict[str, Mapping[str, Any]] = {}
    for entry in raw_decls:
        if not isinstance(entry, Mapping):
            raise DatasetStageStop(
                "Call 2 'variable_declarations' entries must be JSON objects.",
                code="malformed_model_response",
                task_type=task_type,
            )
        if isinstance(entry.get("name"), str) and entry["name"].strip():
            decl_by_name[entry["name"].strip()] = entry

    # Build spec strictly within SPEC_KEYS_HONOURED | SPEC_KEYS_METADATA (M4)
    allowed_spec_keys = SPEC_KEYS_HONOURED | SPEC_KEYS_METADATA
    raw_spec = call2.get("spec") if isinstance(call2.get("spec"), Mapping) else call2
    spec: dict[str, Any] = {
        "task_type": task_type,
        "dataset": dataset_name,
        "research_question": str(
            raw_spec.get("research_question") or call2.get("research_question") or question
        ).strip(),
    }
    for key, val in raw_spec.items():
        if key in ("task_type", "dataset", "research_question"):
            continue
        if key in allowed_spec_keys and val is not None:
            spec[key] = val

    # M3: strict field-type checks on Call 2 spec fields (prevent TypeError/AttributeError)
    for list_field in ("item_columns", "grouping_vars", "reverse_items", "subgroup_vars", "method_battery"):
        if list_field in spec:
            spec[list_field] = _expect_str_list(
                spec[list_field], f"Call 2 '{list_field}'", task_type=task_type
            )
    if "predictor_set" in spec:
        raw_preds = spec["predictor_set"]
        if not isinstance(raw_preds, list):
            raise DatasetStageStop(
                f"Call 2 'predictor_set' must be a list (got {type(raw_preds).__name__}).",
                code="malformed_model_response",
                task_type=task_type,
            )
        norm_preds: list[Any] = []
        for pred in raw_preds:
            if isinstance(pred, str) and pred.strip():
                pname = pred.strip()
                if task_type == "prediction":
                    pdecl = decl_by_name.get(pname) or {}
                    pitem: dict[str, Any] = {"variable": pname}
                    if isinstance(pdecl.get("wave"), str) and pdecl["wave"].strip():
                        pitem["wave"] = pdecl["wave"].strip()
                    norm_preds.append(pitem)
                else:
                    norm_preds.append(pname)
            elif isinstance(pred, Mapping):
                pdict = dict(pred)
                if "variable" not in pdict and isinstance(pdict.get("name"), str) and pdict["name"].strip():
                    pdict["variable"] = pdict["name"].strip()
                norm_preds.append(pdict)
            else:
                raise DatasetStageStop(
                    f"Call 2 'predictor_set' entries must be strings or objects (got {type(pred).__name__}).",
                    code="malformed_model_response",
                    task_type=task_type,
                )
        spec["predictor_set"] = norm_preds
    for adj_field in ("adjustment_set", "sensitivity_adjustment_set"):
        if adj_field in spec:
            raw_adj = spec[adj_field]
            if not isinstance(raw_adj, list):
                raise DatasetStageStop(
                    f"Call 2 '{adj_field}' must be a list (got {type(raw_adj).__name__}).",
                    code="malformed_model_response",
                    task_type=task_type,
                )
            for item in raw_adj:
                if not (isinstance(item, str) and item.strip()) and not isinstance(item, Mapping):
                    raise DatasetStageStop(
                        f"Call 2 '{adj_field}' entries must be strings or objects (got {type(item).__name__}).",
                        code="malformed_model_response",
                        task_type=task_type,
                    )
    for obj_field in ("treatment", "outcome"):
        if obj_field in spec and not isinstance(spec[obj_field], (str, Mapping)):
            raise DatasetStageStop(
                f"Call 2 '{obj_field}' must be a string or JSON object (got {type(spec[obj_field]).__name__}).",
                code="malformed_model_response",
                task_type=task_type,
            )

    # Validate psychometric response_labels direction (label -> code)
    if task_type == "psychometrics" and spec.get("response_labels") is not None:
        try:
            spec["response_labels"] = item_tables.canonical_response_labels(
                spec["response_labels"], where="research_spec.response_labels"
            )
        except ValueError as exc:
            raise DatasetStageStop(
                f"Invalid psychometric response_labels: {exc}",
                code="invalid_response_labels",
                task_type=task_type,
            ) from exc

    # M4: normalize derived_variables to validated list[dict] for spec & registry mirroring
    derived_decl_names: set[str] = set()
    derived_sources: set[str] = set()
    normalized_derived_list: list[dict[str, Any]] = []
    raw_derived = spec.get("derived_variables")
    if raw_derived is not None:
        if isinstance(raw_derived, Mapping):
            for dname, dbody in raw_derived.items():
                if not isinstance(dname, str) or not dname.strip() or not isinstance(dbody, Mapping):
                    raise DatasetStageStop(
                        "Call 2 'derived_variables' mapping entries must map non-empty names to JSON objects.",
                        code="malformed_model_response",
                        task_type=task_type,
                    )
                entry_copy = dict(dbody)
                entry_copy["name"] = dname.strip()
                normalized_derived_list.append(entry_copy)
        elif isinstance(raw_derived, list):
            for dbody in raw_derived:
                if not isinstance(dbody, Mapping) or not isinstance(dbody.get("name"), str) or not dbody["name"].strip():
                    raise DatasetStageStop(
                        "Call 2 'derived_variables' list entries must be JSON objects with a non-empty 'name'.",
                        code="malformed_model_response",
                        task_type=task_type,
                    )
                entry_copy = dict(dbody)
                entry_copy["name"] = dbody["name"].strip()
                normalized_derived_list.append(entry_copy)
        else:
            raise DatasetStageStop(
                f"Call 2 'derived_variables' must be a list or mapping (got {type(raw_derived).__name__}).",
                code="malformed_model_response",
                task_type=task_type,
            )
        for entry_copy in normalized_derived_list:
            dname = entry_copy["name"]
            derived_decl_names.add(dname)
            srcs = _expect_str_list(
                entry_copy.get("source_columns"),
                f"Call 2 'derived_variables[{dname}].source_columns'",
                task_type=task_type,
            )
            entry_copy["source_columns"] = srcs
            derived_sources.update(srcs)
        spec["derived_variables"] = normalized_derived_list

    # Batch 61 (Part 1, M-3, M-5-a): normalize psychometric and causal spec contracts before variable/engine checks
    if task_type == "psychometrics":
        _normalize_psychometric_spec(
            spec,
            decl_by_name=decl_by_name,
            var_by_name=var_by_name,
            derived_decl_names=derived_decl_names,
        )
    elif task_type in ("causal_soo", "causal_itr"):
        _normalize_causal_spec(spec, task_type=task_type)

    # M2: Gather EVERY spec role variable across derived_recipes + feasibility + reverse_items + factor_model + subgroup_of_interest_for_m5
    role_vars: dict[str, str] = dict(derived_recipes.spec_role_variables(spec))
    try:
        feas_vars = feasibility.spec_variable_names(spec)
    except (TypeError, AttributeError, ValueError) as exc:
        raise DatasetStageStop(
            f"Call 2 spec contains malformed variable fields ({exc}).",
            code="malformed_model_response",
            task_type=task_type,
        ) from exc
    for fname, frole in feas_vars:
        if isinstance(fname, str) and fname.strip():
            role_vars.setdefault(fname.strip(), str(frole or "spec_variable"))
    for rev_item in spec.get("reverse_items") or []:
        role_vars.setdefault(rev_item, "reverse_item")
    for sens_item in spec.get("sensitivity_adjustment_set") or []:
        if isinstance(sens_item, str) and sens_item.strip():
            role_vars.setdefault(sens_item.strip(), "sensitivity_covariate")
        elif isinstance(sens_item, Mapping):
            for skey in ("variable", "name"):
                sval = sens_item.get(skey)
                if isinstance(sval, str) and sval.strip():
                    role_vars.setdefault(sval.strip(), "sensitivity_covariate")
                    break
    if spec.get("factor_model") is not None:
        raw_fm = spec.get("factor_model")
        if not isinstance(raw_fm, str) or not raw_fm.strip():
            raise DatasetStageStop(
                f"Call 2 'factor_model' must be a non-empty lavaan model string (got {type(raw_fm).__name__}).",
                code="malformed_model_response",
                task_type=task_type,
            )
        try:
            fm_map = feasibility._factor_items(raw_fm)
        except (TypeError, AttributeError, ValueError) as exc:
            raise DatasetStageStop(
                f"Call 2 'factor_model' is malformed ({exc}).",
                code="malformed_model_response",
                task_type=task_type,
            ) from exc
        # M1_SL: _factor_items returns {latent_factor: [rhs_items]}; iterate RHS indicators,
        # never LHS latent factor keys, stripping optional lavaan loading prefixes (e.g. 1*ITEM).
        for rhs_items in fm_map.values():
            for raw_term in rhs_items:
                if not isinstance(raw_term, str):
                    continue
                rhs_var = raw_term.strip().split("*")[-1].strip()
                if rhs_var:
                    role_vars.setdefault(rhs_var, "factor_model_item")
    sub_m5 = spec.get("subgroup_of_interest_for_m5")
    if isinstance(sub_m5, str) and sub_m5.strip():
        role_vars.setdefault(sub_m5.strip(), "subgroup_of_interest_for_m5")
    elif isinstance(sub_m5, Mapping):
        for skey in ("variable", "name"):
            sval = sub_m5.get(skey)
            if isinstance(sval, str) and sval.strip():
                role_vars.setdefault(sval.strip(), "subgroup_of_interest_for_m5")
    elif sub_m5 is not None:
        raise DatasetStageStop(
            f"Call 2 'subgroup_of_interest_for_m5' must be a string or object (got {type(sub_m5).__name__}).",
            code="malformed_model_response",
            task_type=task_type,
        )

    all_pv_vars: set[str] = set(design["all_pv_vars"])
    tier3_exact: set[str] = set(design["tier3_exact"])

    # M2_SL: derived variable names must be fresh columns -- never shadowing raw/PV/Tier-3 columns
    # or chaining another derived variable.
    for dname in sorted(derived_decl_names):
        if dname in var_by_name or dname in all_pv_vars or dname in tier3_exact:
            raise DatasetStageStop(
                f"Derived variable {dname!r} shadows an existing column in {filename}; "
                "choose a distinct derived variable name.",
                code="derived_variable_shadowing",
                task_type=task_type,
            )
        if dname in derived_sources:
            raise DatasetStageStop(
                f"Derived variable {dname!r} cannot appear as a source_columns input "
                "(chained or self-referential derived variables are not supported).",
                code="derived_variable_chaining",
                task_type=task_type,
            )

    all_study_raw_vars: list[str] = []
    # Check spec role variables (skipping declared derived output names only)
    for vname in list(role_vars.keys()):
        if vname in derived_decl_names:
            continue
        checked = _require_var_in_dict(
            vname, var_by_name, lower_to_name, filename, f"spec variable ({role_vars.get(vname, 'spec_variable')})"
        )
        if checked not in all_study_raw_vars:
            all_study_raw_vars.append(checked)
    # M2_SL: ALWAYS validate derived_sources in a separate loop never skipped by derived_decl_names!
    for vname in sorted(derived_sources):
        checked = _require_var_in_dict(
            vname, var_by_name, lower_to_name, filename, "spec variable (derived_source)"
        )
        if checked not in all_study_raw_vars:
            all_study_raw_vars.append(checked)
    if not all_study_raw_vars:
        raise DatasetStageStop(
            "Call 2 named no usable study variables for this question.",
            code="no_study_variables",
            task_type=task_type,
        )

    # M5: Refuse any plausible-value variable in ANY spec role or derived source!
    pv_hits = sorted(v for v in all_study_raw_vars if v in all_pv_vars)
    if pv_hits:
        raise DatasetStageStop(
            f"Variable(s) {', '.join(pv_hits)} belong to a plausible-value set; "
            "this version of EDM-ARS does not combine plausible values yet.",
            code="plausible_values_unsupported",
            task_type=task_type,
        )

    # S4: Refuse Tier-3 weights/replicates/jackknife/IDs in substantive study roles
    tier3_hits = sorted(v for v in all_study_raw_vars if v in tier3_exact)
    if tier3_hits:
        raise DatasetStageStop(
            f"Tier-3 design variable(s) {', '.join(tier3_hits)} (weights, replicate "
            "weights, jackknife design variables, or record IDs) cannot enter substantive study roles.",
            code="tier3_variable_in_study_role",
            task_type=task_type,
        )

    # Psychometric items must be numeric on SAV
    if task_type == "psychometrics":
        for item_col in spec.get("item_columns") or []:
            if isinstance(item_col, str) and item_col in var_by_name:
                if is_sav and var_by_name[item_col].get("type") == "string":
                    raise DatasetStageStop(
                        f"Psychometric item {item_col!r} is a string variable in {filename}; numeric items are required.",
                        code="incompatible_variable_type",
                        task_type=task_type,
                    )

    # Verify variable declarations & build onboarding.FieldDraft records (M3)
    var_missing_codes: dict[str, list[Any]] = {}
    var_value_codes: dict[str, list[Any]] = {}
    field_drafts: list[onboarding.FieldDraft] = []
    dropped_var_citations: list[dict[str, Any]] = list(c2_dropped_claims)
    all_reg_var_names = list(dict.fromkeys(all_study_raw_vars + [n for n in decl_by_name if n in var_by_name and n not in tier3_exact]))

    for vname in all_reg_var_names:
        fmeta = var_by_name[vname]
        decl = decl_by_name.get(vname) or {}
        if is_sav:
            is_num = fmeta.get("type") != "string"
            m_codes = _coerce_codebook_codes(decl.get("missing_codes"), is_numeric=is_num)
            v_codes = _coerce_codebook_codes(decl.get("value_codes"), is_numeric=is_num)
        else:
            # S2: CSV has type="not declared"; preserve both numeric and string codes
            m_codes = _coerce_codebook_codes(decl.get("missing_codes"), is_numeric=False, allow_mixed=True)
            v_codes = _coerce_codebook_codes(decl.get("value_codes"), is_numeric=False, allow_mixed=True)
        # Ensure missing_codes and value_codes are disjoint (M4 / check_value_codes)
        m_keys = {registry_resolver._code_key(c) for c in m_codes}
        overlap = [c for c in v_codes if registry_resolver._code_key(c) in m_keys]
        if overlap:
            raise DatasetStageStop(
                f"Variable {vname!r} lists {overlap[0]!r} in both missing_codes and value_codes.",
                code="codebook_code_conflict",
                task_type=task_type,
            )
        var_missing_codes[vname] = m_codes
        var_value_codes[vname] = v_codes

        cit = decl.get("citation")
        if cit is not None and cit != "file_declaration":
            chk = dataset_docs.verify_passage(corpus, cit, required_tokens=[vname])
            if chk.ok:
                confidence = onboarding.DOCUMENTED
                prov = {"source": chk.document, "locator": chk.locator}
            else:
                dropped_var_citations.append(
                    {"claim": f"variable[{vname}].citation", "value": vname, "reason": chk.reason}
                )
                confidence = onboarding.UNVERIFIED
                prov = {"source": "file_declaration", "file": filename}
        else:
            confidence = onboarding.UNVERIFIED
            prov = {"source": "file_declaration", "file": filename}

        vtype = str(decl.get("type") or "").strip().lower()
        if vtype not in ("continuous", "ordinal", "categorical", "binary"):
            measure = str(fmeta.get("measure") or "").lower()
            if measure == "scale":
                vtype = "continuous"
            elif measure == "ordinal":
                vtype = "ordinal"
            else:
                vtype = "categorical"
        vlabel = str(decl.get("label") or fmeta.get("label") or vname).strip()
        field_drafts.append(
            onboarding.FieldDraft(
                name=vname,
                label=vlabel,
                type=vtype,
                provenance=prov,
                confidence=confidence,
                missing_codes=[{"code": c} for c in m_codes],
            )
        )

    # Host-measure subset row count and per-column pct_missing (M5, M6, Batch 61 M-4-b)
    raw_path = raw_data_dir / design["rel_data_file"]
    raw_group_cols = (
        [
            str(g)
            for g in (spec.get("grouping_vars") or [])
            if str(g) not in derived_decl_names and str(g) in all_reg_var_names
        ]
        if task_type == "psychometrics"
        else []
    )
    group_levels_by_col: dict[str, set[str]] = {}
    subset_rows, pct_by_col = _measure_host_subset_and_missing(
        raw_path,
        is_sav=is_sav,
        columns=all_reg_var_names,
        subset=final_subset,
        var_missing_codes=var_missing_codes,
        var_value_codes=var_value_codes,
        level_cols=raw_group_cols,
        out_levels=group_levels_by_col,
    )

    # Dead-variable refusal (pct_missing >= 99.0, matching feasibility.py:962-981)
    dead = [
        f"{v} ({pct_by_col[v]}% missing)"
        for v in all_study_raw_vars
        if pct_by_col.get(v, 0.0) >= DEAD_MISSING_PCT
    ]
    if dead:
        raise DatasetStageStop(
            f"Variable(s) carry no usable data on the selected sample (pct_missing >= 99%): "
            f"{', '.join(sorted(dead))}.",
            code="dead_variable",
            task_type=task_type,
        )

    # Batch 61 M-4-b: host grouping-level preflight for psychometrics DIF/invariance
    if task_type == "psychometrics" and ({"P5", "P6"} & set(spec.get("method_battery") or [])):
        raw_gl = spec.get("grouping_levels")
        gl_dict: dict[str, Any] = dict(raw_gl) if isinstance(raw_gl, Mapping) else {}
        for gvar in spec.get("grouping_vars") or []:
            if gvar in derived_decl_names:
                continue
            pop_levels = group_levels_by_col.get(gvar, set())
            if len(pop_levels) < 2:
                raise DatasetStageStop(
                    f"Grouping variable {gvar!r} has {len(pop_levels)} populated non-missing level(s) "
                    "on the selected sample; at least 2 levels are required for DIF and invariance.",
                    code="degenerate_grouping_variable",
                    task_type=task_type,
                )
            if len(pop_levels) == 2:
                gl_dict.pop(gvar, None)
            else:
                typed_entry = gl_dict.get(gvar)
                valid_typed = (
                    [str(x).strip() for x in typed_entry if str(x).strip()]
                    if isinstance(typed_entry, list)
                    else []
                )
                real_pairs = (
                    (var_by_name.get(gvar) or {}).get("value_labels", {}).get("real_codes")
                    if isinstance((var_by_name.get(gvar) or {}).get("value_labels"), Mapping)
                    else None
                )
                label_to_code: dict[str, str] = {}
                if isinstance(real_pairs, list):
                    for pair in real_pairs:
                        if isinstance(pair, list) and len(pair) >= 2:
                            c_str = str(int(float(pair[0]))) if isinstance(pair[0], (int, float)) and float(pair[0]).is_integer() else str(pair[0]).strip()
                            label_to_code[str(pair[1]).strip()] = c_str
                matched_typed = [
                    lv
                    for lv in dict.fromkeys(valid_typed)
                    if lv in pop_levels or label_to_code.get(lv) in pop_levels
                ]
                if len(matched_typed) < 2:
                    raise DatasetStageStop(
                        f"Grouping variable {gvar!r} has {len(pop_levels)} populated levels on the selected "
                        "sample, so research_spec.grouping_levels must name at least 2 populated levels to compare.",
                        code="untyped_multilevel_grouping",
                        task_type=task_type,
                    )
                gl_dict[gvar] = matched_typed
        if gl_dict:
            spec["grouping_levels"] = gl_dict
        else:
            spec.pop("grouping_levels", None)

    # Determine subgroup/grouping variables that MUST carry protected_attribute: true (M4)
    subgroup_vars = {
        name for name, role in feasibility.spec_variable_names(spec) if role == "subgroup"
    }
    for dentry in normalized_derived_list:
        if dentry["name"] in subgroup_vars:
            subgroup_vars.update(str(s) for s in (dentry.get("source_columns") or []))
    outcome_names = {
        name for name, role in feasibility.spec_variable_names(spec) if role == "outcome"
    }
    item_names = set(str(i) for i in (spec.get("item_columns") or []) if isinstance(i, str))

    outcomes_entries: list[dict[str, Any]] = []
    predictors_by_cat: dict[str, list[dict[str, Any]]] = {}
    draft_by_name = {d.name: d for d in field_drafts}

    for vname in all_reg_var_names:
        draft = draft_by_name[vname]
        decl = decl_by_name.get(vname) or {}
        fmeta = var_by_name[vname]
        entry: dict[str, Any] = {
            "name": vname,
            "label": draft.label,
            "type": draft.type,
            "pct_missing": pct_by_col[vname],
            "provenance": draft.provenance,
            "confidence": draft.confidence,
        }
        # Wave metadata (required for prediction; default to temporal_order[0] for single-wave)
        wave_val = decl.get("wave")
        if isinstance(wave_val, str) and wave_val.strip() in temporal_order:
            entry["wave"] = wave_val.strip()
        elif len(temporal_order) == 1:
            entry["wave"] = temporal_order[0]
        # M4: protected_attribute: true on grouping/subgroup/demographic variables
        if vname in subgroup_vars or decl.get("protected_attribute") is True:
            entry["protected_attribute"] = True
        # Codebook value/missing codes
        cb_block: dict[str, Any] = {}
        if var_missing_codes.get(vname):
            cb_block["missing_codes"] = var_missing_codes[vname]
        if var_value_codes.get(vname):
            cb_block["value_codes"] = var_value_codes[vname]
        vlabels = fmeta.get("value_labels")
        if isinstance(vlabels, Mapping) and vlabels.get("real_codes"):
            cb_block["real_value_labels"] = {
                str(pair[0]): str(pair[1])
                for pair in vlabels["real_codes"][:30]
                if isinstance(pair, list) and len(pair) >= 2
            }
        if cb_block:
            entry["codebook"] = cb_block

        is_outcome_role = vname in outcome_names or str(decl.get("role") or "") == "outcome"
        if is_outcome_role:
            outcomes_entries.append(entry)
        else:
            cat = str(decl.get("category") or "").strip()
            if not cat:
                cat = "demographic" if (vname in subgroup_vars or entry.get("protected_attribute")) else "substantive"
            predictors_by_cat.setdefault(cat, []).append(entry)

    # Guarantee non-empty variables.outcomes / variables.predictors shape
    if not outcomes_entries and not predictors_by_cat:
        raise DatasetStageStop("No registry variable entries could be built.", code="empty_registry", task_type=task_type)

    # Display names sanitized to NAME_TEXT_FORM (M4)
    title_block = design["dataset_title"]
    fallback_disp = dataset_name.replace("_", " ").strip()
    display_name = _sanitize_name_text(title_block.get("display_name"), fallback_disp, 80)
    full_name = _sanitize_name_text(title_block.get("full_name"), display_name, 160)

    # Survey design block (M4: weights.available: false, replicate_weights.available: false)
    survey_design: dict[str, Any] = {
        "weights": {
            "available": False,
            "reason": (
                "Current EDM-ARS analysis engines produce unweighted estimates on "
                "one country's analytic sample."
            ),
        },
        "replicate_weights": {
            "available": False,
            "reason": (
                "Replicate-variance estimation is not enabled for generated "
                "registries in this version."
            ),
        },
        "cluster": (
            {"available": True, "id_variable": design["cluster_id_variable"]}
            if design["cluster_id_variable"]
            else {"available": False}
        ),
    }
    if design["id_variable"]:
        survey_design["id_variable"] = design["id_variable"]
    if design["documented_primary_weight"]:
        survey_design["documented_primary_weight"] = design["documented_primary_weight"]
    if design["documented_weights"]:
        survey_design["documented_weights"] = list(design["documented_weights"])
    if design["documented_replicate_design"]:
        survey_design["documented_replicate_design"] = dict(design["documented_replicate_design"])

    registry: dict[str, Any] = {
        "name": dataset_name,
        "display_name": display_name,
        "full_name": full_name,
        "tier": onboarding.TIER_DRAFT,
        "tier_note": (
            "Machine-generated run-scoped registry draft (Tier 2). "
            "Never promoted into data_registry/datasets/."
        ),
        "data_file": design["rel_data_file"],
        "levels": {"student": int(subset_rows)},
        "temporal_order": temporal_order,
        "survey_design": survey_design,
        "variables": {
            "outcomes": outcomes_entries,
            "predictors": predictors_by_cat,
        },
        "design_feasibility": {
            "itr_ready": task_type == "causal_itr",
            "policy_timing_variables": [],
        },
        "tier3_exclusion_rules": {
            "exact_matches": sorted(tier3_exact),
        },
    }
    if design["source_citation"]:
        registry["source_citation"] = design["source_citation"]
    if final_subset is not None:
        registry["subset"] = dict(final_subset)

    # M4 / S1_SL: mirror normalized derived_variables into registry["derived_variables"]
    # with host-verified codebook provenance (never copying unverified model strings verbatim).
    if normalized_derived_list:
        reg_derived: dict[str, dict[str, Any]] = {}
        for dentry in normalized_derived_list:
            dname = str(dentry["name"])
            mirrored = {k: v for k, v in dentry.items() if k != "name"}
            srcs = dentry.get("source_columns") or []
            src_prov = (
                dict(draft_by_name[srcs[0]].provenance)
                if srcs and srcs[0] in draft_by_name
                else {"source": "file_declaration", "file": filename}
            )
            raw_cb = mirrored.get("codebook")
            verified_cb: dict[str, Any] = src_prov
            if isinstance(raw_cb, Mapping) and raw_cb.get("document") and raw_cb.get("passage"):
                cb_chk = dataset_docs.verify_passage(
                    corpus,
                    raw_cb,
                    required_tokens=(),
                    required_any_tokens=srcs,
                )
                if cb_chk.ok:
                    verified_cb = {"source": cb_chk.document, "locator": cb_chk.locator}
                else:
                    dropped_var_citations.append(
                        {
                            "claim": f"derived_variables[{dname}].codebook",
                            "value": dname,
                            "reason": cb_chk.reason,
                        }
                    )
            mirrored["codebook"] = verified_cb
            reg_derived[dname] = mirrored
        registry["derived_variables"] = reg_derived

    # Item banks for psychometrics (M4)
    if task_type == "psychometrics" and item_names:
        ordered_items = [str(c) for c in (spec.get("item_columns") or []) if isinstance(c, str)]
        scale_key = re.sub(r"[^a-z0-9_]+", "_", str(spec.get("scale_name") or "scale").lower()).strip("_") or "scale"
        item_labels_map = {
            c: draft_by_name[c].label if c in draft_by_name else str(var_by_name[c].get("label") or c)
            for c in ordered_items
            if c in var_by_name
        }
        bank: dict[str, Any] = {
            "scale_name": str(spec.get("scale_name") or scale_key),
            "items": ordered_items,
            "item_labels": item_labels_map,
        }
        if spec.get("response_labels"):
            bank["response_labels"] = dict(spec["response_labels"])
        if spec.get("reverse_items"):
            bank["reverse_items"] = list(spec["reverse_items"])
        registry["item_banks"] = {scale_key: bank}

    onboarding_summary = {
        "tier": onboarding.TIER_DRAFT,
        "n_fields": len(field_drafts),
        "n_documented": sum(1 for d in field_drafts if d.confidence == onboarding.DOCUMENTED),
        "n_unverified": sum(1 for d in field_drafts if d.confidence == onboarding.UNVERIFIED),
        "n_contradicted": sum(1 for d in field_drafts if d.confidence == onboarding.CONTRADICTED),
    }
    return registry, spec, subset_rows, onboarding_summary, dropped_var_citations


def _validate_staged_outputs(
    registry: Mapping[str, Any],
    spec: Mapping[str, Any],
    *,
    dataset_name: str,
    task_type: str,
    header_columns: Sequence[str],
    config: Optional[Mapping[str, Any]],
) -> tuple[bytes, bytes, str]:
    """Validate candidate registry & spec inside a TemporaryDirectory BEFORE committing (M4)."""
    from src.main import load_locked_research_spec

    reg_bytes = yaml.safe_dump(dict(registry), sort_keys=False, allow_unicode=False).encode("utf-8")
    spec_bytes = (json.dumps(dict(spec), indent=2, ensure_ascii=True) + "\n").encode("utf-8")

    with tempfile.TemporaryDirectory(prefix="edmars_stage_validate_") as td:
        tmp_dir = Path(td)
        tmp_reg = tmp_dir / REGISTRY_FILE
        tmp_spec = tmp_dir / SPEC_FILE
        tmp_reg.write_bytes(reg_bytes)
        tmp_spec.write_bytes(spec_bytes)

        try:
            given = registry_resolver.read_given(str(tmp_reg), config=config)
        except registry_resolver.RunRegistryError as exc:
            raise DatasetStageStop(
                f"Generated registry failed start validation: {exc}",
                code="registry_validation_failed",
                task_type=task_type,
            ) from exc

        record = {
            "path": REGISTRY_FILE,
            "sha256": given.sha256,
            "source": str(tmp_reg),
        }
        try:
            with registry_resolver.activated(str(tmp_dir), record):
                # M4: validate derived_variables mirror & recipe contracts strictly BEFORE commit!
                derived_map, derived_problems = derived_recipes.resolve_derived_variables(
                    dict(spec), dict(registry), strict=True
                )
                if derived_problems:
                    raise DatasetStageStop(
                        f"Derived variable validation failed: {'; '.join(derived_problems)}",
                        code="derived_variable_validation_failed",
                        task_type=task_type,
                    )
                load_locked_research_spec(
                    str(tmp_spec),
                    dataset=dataset_name,
                    run_registry_name=dataset_name,
                )
                effective_columns = list(dict.fromkeys([*header_columns, *derived_map.keys()]))
                if task_type == "psychometrics":
                    analysis_engine.psychometric_plan_from_spec(dict(spec), effective_columns)
                elif task_type == "causal_soo":
                    raw_t = spec.get("treatment")
                    t_col = (
                        str(raw_t.get("variable") or "").strip()
                        if isinstance(raw_t, Mapping)
                        else str(raw_t or "").strip()
                    )
                    raw_y = spec.get("outcome")
                    y_col = (
                        str(raw_y.get("variable") or "").strip()
                        if isinstance(raw_y, Mapping)
                        else str(raw_y or "").strip()
                    )
                    c_plan = analysis_engine.plan_from_spec(
                        dict(spec),
                        {"treatment_col": t_col, "outcome_col": y_col},
                        effective_columns,
                    )
                    if "M2" in c_plan.methods and c_plan.estimand != "ATT":
                        raise analysis_engine.EngineError(
                            f"M2 matching estimates the ATT only; the plan declares {c_plan.estimand}"
                        )
                ctx = feasibility.make_context(
                    dict(spec),
                    dataset=dataset_name,
                    task_type=task_type,
                    registry=dict(registry),
                    registry_path=str(tmp_reg),
                    columns=list(header_columns),
                    use_column_cache=False,
                )
                report = feasibility.screen(
                    dict(spec),
                    candidate_id=dataset_name,
                    context=ctx,
                )
        except DatasetStageStop:
            raise
        except (
            registry_resolver.RunRegistryError,
            ValueError,
            OSError,
            TypeError,
            AttributeError,
            KeyError,
        ) as exc:
            raise DatasetStageStop(
                f"Generated spec failed structural/display validation: {exc}",
                code="spec_validation_failed",
                task_type=task_type,
            ) from exc

        if report.verdict == feasibility.KILL:
            details = "; ".join(f"{c.code}: {c.message}" for c in report.kills)
            raise DatasetStageStop(
                f"Feasibility screen refused the generated spec ({details}).",
                code="feasibility_kill",
                task_type=task_type,
            )
        return reg_bytes, spec_bytes, report.verdict


# ---------------------------------------------------------------------------
# Main orchestrator entry point
# ---------------------------------------------------------------------------


def _resolve_stage_inputs(
    items: Sequence[str | os.PathLike[str]],
    raw_dir: Path,
) -> list[str]:
    """Resolve relative input paths against *raw_dir* when not present at cwd, without dereferencing symlinks."""
    resolved: list[str] = []
    for item in items:
        raw_str = os.fspath(item)
        p = Path(raw_str)
        if not p.is_absolute() and not os.path.lexists(raw_str) and os.path.lexists(str(raw_dir / p)):
            resolved.append(str(raw_dir / p))
        else:
            resolved.append(raw_str)
    return resolved


def run_dataset_stage(
    *,
    data_files: Sequence[str | os.PathLike[str]],
    doc_files: Sequence[str | os.PathLike[str]],
    dataset_name: str,
    question: str,
    stage_dir: str | os.PathLike[str],
    model_caller: ModelCaller,
    raw_data_dir: str | os.PathLike[str] | None = None,
    subset: Optional[Mapping[str, Any]] = None,
    config: Optional[Mapping[str, Any]] = None,
) -> StageResult:
    """Run the full dataset stage (parts 4, 6, and 7) with *model_caller*."""
    # 0. Validate output dir BEFORE writing anything (M1: forbidden dir -> zero writes!)
    raw_dir = Path(raw_data_dir).resolve() if raw_data_dir is not None else (
        Path(str(((config or {}).get("paths") or {}).get("raw_data") or "data/raw/")).resolve()
    )
    eff_config: dict[str, Any] = dict(config or {})
    eff_paths = dict(eff_config.get("paths") or {})
    eff_paths["raw_data"] = str(raw_dir)
    eff_config["paths"] = eff_paths

    resolved_data_files = _resolve_stage_inputs(data_files, raw_dir)
    resolved_doc_files = _resolve_stage_inputs(doc_files, raw_dir)

    # S3_SL: check both caller's original config (before raw_data_dir override) and effective config
    if config is not None:
        check_stage_out_dir(
            stage_dir,
            data_files=resolved_data_files,
            doc_files=resolved_doc_files,
            config=config,
        )
    stage_abs = Path(
        check_stage_out_dir(
            stage_dir,
            data_files=resolved_data_files,
            doc_files=resolved_doc_files,
            config=eff_config,
        )
    )

    calls_tracker = getattr(model_caller, "_live_calls_tracker", None)
    local_calls = 0

    def _tracked_caller(call_name: str, sys_prompt: str, usr_prompt: str) -> str:
        nonlocal local_calls
        local_calls += 1
        return model_caller(call_name, sys_prompt, usr_prompt)

    task_type_hint: Optional[str] = None
    try:
        # 1. Validate generated dataset name (gen_..., not hand-written)
        if not isinstance(dataset_name, str) or not registry_resolver.NAME_FORM.fullmatch(dataset_name):
            raise DatasetStageStop(
                f"Dataset name {dataset_name!r} is invalid; a generated dataset name "
                "must begin with 'gen_' followed by 1 to 60 lowercase ASCII letters, "
                "digits, or underscores. " + registry_resolver.START_TAIL,
                code="invalid_dataset_name",
            )
        try:
            registry_resolver.check_not_hand_written(dataset_name, eff_config, "dataset_stage")
        except registry_resolver.RunRegistryError as exc:
            raise DatasetStageStop(str(exc), code="hand_written_name_refused") from exc

        if not isinstance(question, str) or not question.strip():
            raise DatasetStageStop(
                "A non-empty research question is required.",
                code="missing_question",
            )
        if not resolved_data_files:
            raise DatasetStageStop("At least one data file (--files) is required.", code="missing_data_files")
        if not resolved_doc_files:
            raise DatasetStageStop("At least one documentation file (--docs) is required.", code="missing_doc_files")

        cli_subset = _normalize_subset_obj(subset, "CLI")
        question_clean = question.strip()
        question_sha256 = hashlib.sha256(question_clean.encode("utf-8")).hexdigest()

        # 2. Load documentation corpus (zero installs) & fingerprint input data files (S1)
        try:
            corpus = dataset_docs.load_documents(resolved_doc_files, base_dir=raw_dir)
        except dataset_docs.DocumentReadError as exc:
            raise DatasetStageStop(str(exc), code="doc_read_error") from exc
        doc_hashes = corpus.hashes()
        data_files_fp = _fingerprint_data_files(resolved_data_files, raw_dir)

        # 3. Strict resume check BEFORE any reader/model call (S1, S2, M3)
        resumed = _try_resume(
            stage_abs,
            dataset_name=dataset_name,
            question_sha256=question_sha256,
            cli_subset=cli_subset,
            doc_hashes=doc_hashes,
            data_files_fp=data_files_fp,
        )
        if resumed is not None:
            return resumed

        # 4. Run host dataset_reader (part 5)
        subset_tuple = (
            (str(cli_subset["variable"]), str(cli_subset["value"]))
            if cli_subset is not None
            else None
        )
        try:
            reader_output = dataset_reader.describe(
                [os.fspath(p) for p in resolved_data_files],
                subset=subset_tuple,
                counts_only=False,
            )
        except dataset_reader.ReaderError as exc:
            raise DatasetStageStop(str(exc), code="dataset_reader_error") from exc

        sanitized_reader = sanitize_reader_for_model(reader_output)
        assert_no_host_only_markers(sanitized_reader)

        # 4b. V7 M4.1 — Verified Dataset Semantic Cache lookup (gated on v7.dataset_memory.enabled)
        v7_cfg = eff_config.get("v7") if isinstance(eff_config.get("v7"), Mapping) else {}
        dm_cfg = v7_cfg.get("dataset_memory") if isinstance(v7_cfg.get("dataset_memory"), Mapping) else {}
        dm_enabled = bool(v7_cfg.get("enabled", False) and dm_cfg.get("enabled", False))
        dataset_mem = None
        cached_dm_entry: Optional[dict[str, Any]] = None
        dm_hit = False
        dm_cache_key: Optional[str] = None
        design: Optional[dict[str, Any]] = None
        call1_prompt = ""
        if dm_enabled:
            from src import dataset_memory as _dm

            cache_dir = str(dm_cfg.get("cache_dir") or _dm.DEFAULT_CACHE_DIR)
            dataset_mem = _dm.DatasetMemory(cache_dir)
            dm_cache_key, _, _ = _dm.compute_cache_key(data_files_fp, doc_hashes, subset=cli_subset)
            cached_dm_entry = dataset_mem.lookup(data_files_fp, doc_hashes, subset=cli_subset)
            if cached_dm_entry is not None:
                rebuilt = _dm.reconstruct_design_from_cache(
                    cached_dm_entry, reader_output, cli_subset=cli_subset
                )
                if rebuilt is not None:
                    design = rebuilt
                    dm_hit = True

        # 5. Call 1: Survey design reading (Part 4) — skipped at $0 on verified cache hit
        if design is None:
            design_excerpts = _retrieve_call1_excerpts(
                corpus, sanitized_reader, cli_subset
            )
            call1_prompt = _build_call1_user_prompt(
                dataset_name,
                question_clean,
                sanitized_reader,
                design_excerpts,
                cli_subset,
                raw_data_dir=raw_dir,
            )
            call1_raw = _tracked_caller("dataset_stage_design", _CALL1_SYSTEM_PROMPT, call1_prompt)
            call1 = _parse_model_json(call1_raw, "Call 1 (design reading)")
            design = verify_design_claims(
                call1,
                reader_output,
                corpus,
                raw_data_dir=raw_dir,
                cli_subset=cli_subset,
            )

        # 6. Call 2: Question -> study kind, variables, and spec (Part 6)
        q_keywords = _extract_query_keywords(question_clean)
        exclude_vars = set(design["all_pv_vars"]) | set(design["tier3_exact"])
        if cached_dm_entry is not None:
            exclude_vars |= set(cached_dm_entry.get("dead_variables") or [])
        catalog = build_compact_variable_catalog(
            design["file_record"],
            question_clean,
            exclude_vars=exclude_vars,
        )
        q_excerpts = _retrieve_call2_excerpts(
            corpus, sanitized_reader, q_keywords, catalog
        )
        active_sub = cli_subset or design["call1_subset"]
        call2_prompt = _build_call2_user_prompt(
            dataset_name, question_clean, design, catalog, q_excerpts, active_sub
        )
        if dm_enabled and cached_dm_entry is not None:
            from src import dataset_memory as _dm

            cached_block = _dm.format_cached_facts_for_call2(cached_dm_entry)
            if cached_block:
                call2_prompt = call2_prompt + "\n\n" + cached_block
        call2_raw = _tracked_caller("dataset_stage_question", _CALL2_SYSTEM_PROMPT, call2_prompt)
        call2 = _parse_model_json(call2_raw, "Call 2 (question and variables)")
        if isinstance(call2.get("task_type"), str):
            task_type_hint = call2["task_type"].strip() or None

        try:
            registry, spec, subset_rows, onboarding_summary, dropped_var_cits = _build_spec_and_registry(
                dataset_name=dataset_name,
                question=question_clean,
                call2=call2,
                design=design,
                corpus=corpus,
                cli_subset=cli_subset,
                raw_data_dir=raw_dir,
            )
        except DatasetStageStop as exc:
            if dm_enabled and dataset_mem is not None and exc.code == "dead_variable":
                dead_names = re.findall(r"([A-Za-z0-9_]+)\s*\(\d+(?:\.\d+)?%\s*missing\)", str(exc))
                if dead_names:
                    try:
                        dataset_mem.record_dead_variables_atomic(
                            data_files_fp, doc_hashes, dead_names, design=design, subset=cli_subset
                        )
                    except Exception:  # noqa: BLE001
                        pass
            raise
        task_type = str(spec["task_type"])
        task_type_hint = task_type

        # 7. Temp-dir validation (read_given + activated + load_locked_research_spec + feasibility.screen, M4)
        header_cols = list(design["var_by_name"].keys())
        reg_bytes, spec_bytes, feas_verdict = _validate_staged_outputs(
            registry,
            spec,
            dataset_name=dataset_name,
            task_type=task_type,
            header_columns=header_cols,
            config=eff_config,
        )

        # 7b. V7 M4.1 — Atomically record ONLY host-verified claims to DatasetMemory
        if dm_enabled and dataset_mem is not None:
            try:
                dataset_mem.record_verified_atomic(
                    data_files_fp,
                    doc_hashes,
                    design=design,
                    registry=registry,
                    spec=spec,
                    subset=cli_subset,
                    question_sha256=question_sha256,
                    question=question_clean,
                )
            except Exception:  # noqa: BLE001 - cache persistence never fails a valid run
                pass

        # 8. Commit validated artifacts atomically to <stage_dir>
        stage_abs.mkdir(parents=True, exist_ok=True)
        reg_path = stage_abs / REGISTRY_FILE
        spec_path = stage_abs / SPEC_FILE
        report_path = stage_abs / REPORT_FILE

        reg_path.write_bytes(reg_bytes)
        spec_path.write_bytes(spec_bytes)
        reg_sha = registry_resolver.sha256_of(reg_bytes)
        spec_sha = registry_resolver.sha256_of(spec_bytes)
        all_dropped = list(design["dropped_claims"]) + list(dropped_var_cits)
        actual_calls = (
            int(calls_tracker["n"])
            if isinstance(calls_tracker, dict) and "n" in calls_tracker
            else local_calls
        )

        report_payload: dict[str, Any] = {
            "schema": SCHEMA,
            "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "dataset_name": dataset_name,
            "task_type": task_type,
            "question": question_clean,
            "question_sha256": question_sha256,
            "primary_data_file": design["rel_data_file"],
            "cli_subset": cli_subset,
            "subset": registry.get("subset"),
            "subset_rows": subset_rows,
            "registry_file": REGISTRY_FILE,
            "registry_sha256": reg_sha,
            "spec_file": SPEC_FILE,
            "spec_sha256": spec_sha,
            "reader_sha256": (reader_output.get("reader") or {}).get("sha256"),
            "data_files": data_files_fp,
            "doc_hashes": doc_hashes,
            "verified_claims": design["verified_claims"],
            "dropped_claims": all_dropped,
            "formula_fallback_used": design["formula_fallback_used"],
            "onboarding": onboarding_summary,
            "feasibility_verdict": feas_verdict,
            "model_calls_made": actual_calls,
            "prompt_chars": {
                "call1": len(call1_prompt),
                "call2": len(call2_prompt),
            },
            "dataset_memory": {
                "enabled": dm_enabled,
                "hit": dm_hit,
                "call1_skipped": dm_hit,
                "cache_key": dm_cache_key,
            },
        }
        report_path.write_text(
            json.dumps(report_payload, indent=2, ensure_ascii=True) + "\n",
            encoding="utf-8",
        )
        _write_stage_status(
            stage_abs,
            terminal_state="STAGE_COMPLETED",
            released=None,
            dataset_name=dataset_name,
            task_type=task_type,
        )
        return StageResult(
            stage_dir=str(stage_abs),
            dataset_name=dataset_name,
            task_type=task_type,
            registry_path=str(reg_path),
            spec_path=str(spec_path),
            report_path=str(report_path),
            registry_sha256=reg_sha,
            spec_sha256=spec_sha,
            subset_rows=subset_rows,
            resumed=False,
            model_calls_made=actual_calls,
            feasibility_verdict=feas_verdict,
            dropped_claims=tuple(all_dropped),
            formula_fallback_used=bool(design["formula_fallback_used"]),
        )
    except run_guard.RunGuardStop as stop:
        stage_abs.mkdir(parents=True, exist_ok=True)
        run_outcome.write_run_outcome(
            str(stage_abs),
            dataset=str(dataset_name or ""),
            task_type=task_type_hint,
            user_prompt=str(question or ""),
            refused=stop.reason,
        )
        run_guard.write_stop_status(
            str(stage_abs),
            stop,
            terminal_state="ABORTED",
        )
        raise
    except DatasetStageStop as exc:
        if not exc.forbidden_output:
            _write_stage_refusal(
                stage_abs,
                dataset_name=str(dataset_name or ""),
                task_type=exc.task_type or task_type_hint,
                question=str(question or ""),
                reason=exc.reason,
            )
        raise
    finally:
        if stage_abs.is_dir() and (stage_abs / cost_mod.USAGE_FILENAME).is_file():
            cost_mod.write_summary(str(stage_abs), eff_config)


# ---------------------------------------------------------------------------
# Scripted & opt-in Live DeepSeek callers + CLI entry point (Batch 59 & 60)
# ---------------------------------------------------------------------------


def resolve_live_stage_model(config: Optional[Mapping[str, Any]]) -> str:
    """Resolve and validate the live DeepSeek stage model from config.yaml (J10-M1)."""
    cfg = dict(config or {})
    provider = str(cfg.get("llm_provider") or "").strip().lower()
    if provider != "deepseek":
        raise DatasetStageStop(
            f"Live dataset_stage requires llm_provider='deepseek' in config.yaml (got {provider!r}).",
            code="invalid_live_provider",
        )
    ds_block = cfg.get("deepseek")
    models_map = ds_block.get("models") if isinstance(ds_block, Mapping) else None
    raw_model = (
        (models_map.get("dataset_stage") or models_map.get("problem_formulator"))
        if isinstance(models_map, Mapping)
        else None
    )
    if not isinstance(raw_model, str) or not raw_model.strip():
        raise DatasetStageStop(
            "config.yaml deepseek.models lacks a 'dataset_stage' or 'problem_formulator' model.",
            code="missing_live_model",
        )
    model = raw_model.strip()
    lower_model = model.lower()
    if "pro" in lower_model or "qwen" in lower_model:
        raise DatasetStageStop(
            f"Model {model!r} is forbidden in Phase 1j (only deepseek-flash is permitted; never Pro or Qwen).",
            code="forbidden_live_model",
        )
    pricing = cost_mod.load_pricing(cfg)
    if model not in pricing:
        raise DatasetStageStop(
            f"Model {model!r} has no rate in config.yaml pricing.per_million_tokens.",
            code="unpriced_live_model",
        )
    return model


def resolve_live_stage_limits(
    config: Optional[Mapping[str, Any]],
    *,
    max_cost_usd: Optional[float] = None,
    max_llm_calls: Optional[int] = None,
) -> run_guard.GuardLimits:
    """Resolve effective stage RunGuard limits clamped strictly within T3 and stage ceilings (J10-M1, M4)."""
    base = run_guard.limits_from_config(dict(config or {}))
    if base.max_cost_usd is None or base.max_cost_usd <= 0:
        raise DatasetStageStop(
            "config.yaml pipeline.cost_budget_usd must be a positive number for --live.",
            code="invalid_guard_config",
        )
    if base.max_calls is None or base.max_calls <= 0:
        raise DatasetStageStop(
            "config.yaml pipeline.max_llm_calls must be a positive integer for --live.",
            code="invalid_guard_config",
        )
    ceiling_cost = min(float(base.max_cost_usd), LIVE_MAX_COST_USD)
    ceiling_calls = min(int(base.max_calls), LIVE_MAX_LLM_CALLS)

    eff_cost = ceiling_cost
    if max_cost_usd is not None:
        if (
            isinstance(max_cost_usd, bool)
            or not isinstance(max_cost_usd, (int, float))
            or not math.isfinite(float(max_cost_usd))
            or float(max_cost_usd) <= 0
            or float(max_cost_usd) > ceiling_cost + 1e-12
        ):
            raise DatasetStageStop(
                f"--max-cost-usd must lie in (0, {ceiling_cost}] (got {max_cost_usd!r}).",
                code="invalid_guard_config",
            )
        eff_cost = min(ceiling_cost, float(max_cost_usd))

    eff_calls = ceiling_calls
    if max_llm_calls is not None:
        if (
            isinstance(max_llm_calls, bool)
            or not isinstance(max_llm_calls, int)
            or max_llm_calls < 1
            or max_llm_calls > ceiling_calls
        ):
            raise DatasetStageStop(
                f"--max-llm-calls must be an integer in [1, {ceiling_calls}] (got {max_llm_calls!r}).",
                code="invalid_guard_config",
            )
        eff_calls = min(ceiling_calls, int(max_llm_calls))

    return run_guard.GuardLimits(max_cost_usd=eff_cost, max_calls=eff_calls)


def make_live_deepseek_caller(
    stage_dir: str | os.PathLike[str],
    config: Optional[Mapping[str, Any]],
    *,
    max_cost_usd: Optional[float] = None,
    max_llm_calls: Optional[int] = None,
    client: Any = None,
    load_env: bool = True,
) -> ModelCaller:
    """Create a RunGuard-enforced, UTC-metered DeepSeek caller for --live (Batch 60, J10-M1 & J12-S2)."""
    cfg = dict(config or {})
    if load_env and client is None:
        from dotenv import load_dotenv

        load_dotenv()

    model = resolve_live_stage_model(cfg)
    limits = resolve_live_stage_limits(
        cfg, max_cost_usd=max_cost_usd, max_llm_calls=max_llm_calls
    )
    stage_path = Path(stage_dir)
    guard = run_guard.RunGuard(str(stage_path), config=cfg, limits=limits)

    if client is None:
        api_key = os.environ.get("DEEPSEEK_API_KEY")
        if not api_key:
            raise DatasetStageStop(
                "DEEPSEEK_API_KEY is not set in the environment or .env.",
                code="missing_api_key",
            )
        try:
            import openai  # type: ignore[import-not-found]
        except ImportError as exc:
            raise DatasetStageStop(
                "The openai SDK is required for --live DeepSeek calls.",
                code="missing_openai_sdk",
            ) from exc
        ds_block = cfg.get("deepseek") if isinstance(cfg.get("deepseek"), Mapping) else {}
        base_url = (
            str(ds_block.get("base_url") or "").strip()
            or os.environ.get("DEEPSEEK_BASE_URL")
            or "https://api.deepseek.com"
        )
        client = openai.OpenAI(api_key=api_key, base_url=base_url)

    tracker = {"n": 0}

    def _write_capture(call_name: str, filename: str, content: str, append: bool) -> None:
        try:
            cdir = stage_path / "prompts" / call_name
            cdir.mkdir(parents=True, exist_ok=True)
            cpath = cdir / filename
            mode = "a" if (append and cpath.exists()) else "w"
            with cpath.open(mode, encoding="utf-8") as fh:
                if mode == "a":
                    fh.write("\n\n--- retry within same stage call ---\n\n")
                fh.write(content)
                if not content.endswith("\n"):
                    fh.write("\n")
        except OSError:
            pass

    def _call(call_name: str, system_prompt: str, user_prompt: str) -> str:
        if '"host_only"' in user_prompt:
            raise AssertionError("host_only marker leaked into live user_prompt")
        messages: list[dict[str, str]] = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        for attempt in range(2):
            stage_path.mkdir(parents=True, exist_ok=True)
            guard.before_call(stage="DATASET_STAGE", agent=call_name)
            _write_capture(
                call_name,
                "rendered_prompt.txt",
                f"=== SYSTEM ===\n{system_prompt}\n\n=== MESSAGES ({len(messages)}) ===\n"
                + json.dumps(messages[1:], ensure_ascii=False, indent=2),
                append=(attempt > 0),
            )
            try:
                response = client.chat.completions.create(
                    model=model,
                    messages=messages,
                    max_tokens=LIVE_DEFAULT_MAX_TOKENS,
                    temperature=0.0,
                    response_format={"type": "json_object"},
                    extra_body={"thinking": {"type": "disabled"}},
                )
            except Exception as exc:  # noqa: BLE001 - RunGuardStop is BaseException and is never caught here
                raise DatasetStageStop(
                    f"DeepSeek API call failed during {call_name} ({type(exc).__name__}): {exc}",
                    code="api_error",
                ) from exc

            choices = getattr(response, "choices", None) or []
            raw_text = (
                (getattr(choices[0].message, "content", None) or "")
                if choices
                else ""
            )
            usage = cost_mod.extract_usage(response, call_name, model, "deepseek")
            usage.timestamp = datetime.now(timezone.utc).isoformat()
            usage.stage = "DATASET_STAGE"
            cost_mod.record_usage(str(stage_path), usage)
            guard.observe(usage)
            tracker["n"] += 1
            _write_capture(call_name, "response_raw.txt", raw_text, append=(attempt > 0))

            try:
                _parse_model_json(raw_text, call_name)
                return raw_text
            except DatasetStageStop as parse_exc:
                if attempt == 0:
                    # J12-S2: retry carries ONLY schema/parse error text; NEVER host_only counts or data rows!
                    retry_msg = (
                        f"Your previous reply could not be parsed as a JSON object ({parse_exc.reason}). "
                        "Return ONLY one valid JSON object conforming to the system prompt schema, "
                        "with no surrounding prose or markdown fences."
                    )
                    messages = [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                        {"role": "assistant", "content": raw_text[:4000]},
                        {"role": "user", "content": retry_msg},
                    ]
                    continue
                raise
        raise AssertionError("unreachable")

    setattr(_call, "_live_calls_tracker", tracker)
    return _call


def _make_scripted_caller(script_path: str | os.PathLike[str]) -> ModelCaller:
    try:
        payload = json.loads(Path(script_path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise DatasetStageStop(
            f"Could not read --scripted-responses file {script_path!r}: {exc}",
            code="scripted_responses_error",
        ) from exc
    if not isinstance(payload, dict):
        raise DatasetStageStop(
            "--scripted-responses must be a JSON object mapping call names to responses.",
            code="scripted_responses_error",
        )

    def _call(call_name: str, _system_prompt: str, _user_prompt: str) -> str:
        if call_name not in payload:
            raise DatasetStageStop(
                f"--scripted-responses has no entry for {call_name!r}.",
                code="scripted_responses_error",
            )
        resp = payload[call_name]
        if isinstance(resp, str):
            return resp
        return json.dumps(resp)

    return _call


def _parse_cli_subset(
    subset_eq: Optional[str],
    subset_var: Optional[str],
    subset_value: Optional[str],
) -> Optional[dict[str, Any]]:
    if subset_eq is not None and (subset_var is not None or subset_value is not None):
        raise DatasetStageStop(
            "Pass either --subset COL=VAL or --subset-var/--subset-value, not both.",
            code="invalid_subset",
            forbidden_output=True,
        )
    if (subset_var is None) != (subset_value is None):
        raise DatasetStageStop(
            "--subset-var and --subset-value must be given together.",
            code="invalid_subset",
            forbidden_output=True,
        )
    if subset_eq is not None:
        col, sep, val = subset_eq.partition("=")
        if not sep or not col.strip() or not val.strip():
            raise DatasetStageStop(
                "--subset takes <column>=<value> with non-empty column and value.",
                code="invalid_subset",
                forbidden_output=True,
            )
        return {"variable": col.strip(), "value": val.strip()}
    if subset_var is not None and subset_value is not None:
        if not subset_var.strip() or not subset_value.strip():
            raise DatasetStageStop(
                "--subset-var and --subset-value must be non-empty.",
                code="invalid_subset",
                forbidden_output=True,
            )
        return {"variable": subset_var.strip(), "value": subset_value.strip()}
    return None


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m src.dataset_stage",
        description=(
            "Dataset stage (parts 4 & 6): read data declarations and documentation, "
            "verify design and question claims, and write run-scoped registry.yaml + research_spec.json."
        ),
    )
    parser.add_argument("--files", nargs="+", required=True, help="data files to inspect")
    parser.add_argument("--docs", nargs="+", required=True, help="documentation files (.pdf, .xlsx, .txt, .md)")
    parser.add_argument("--name", required=True, help="generated dataset name (gen_...)")
    parser.add_argument("--question", required=True, help="natural-language research question")
    parser.add_argument("--out", required=True, help="stage output folder (never data_registry/, data/raw/, runs/fixtures/)")
    parser.add_argument("--raw-data-dir", default=None, help="base raw data folder (default: data/raw)")
    parser.add_argument("--subset", default=None, help="optional <column>=<value> single-value subset")
    parser.add_argument("--subset-var", default=None, help="optional subset column name (paired with --subset-value)")
    parser.add_argument("--subset-value", default=None, help="optional subset value (paired with --subset-var)")
    parser.add_argument("--config", default=None, help="path to config.yaml (default: repo config.yaml for --live)")
    parser.add_argument("--max-cost-usd", type=float, default=None, help="live stage cost limit in USD (<= 0.25)")
    parser.add_argument("--max-llm-calls", type=int, default=None, help="live stage call limit (<= 6)")
    mode_group = parser.add_mutually_exclusive_group(required=True)
    mode_group.add_argument(
        "--scripted-responses",
        default=None,
        help="JSON file mapping 'dataset_stage_design' and 'dataset_stage_question' to scripted model responses (US$0)",
    )
    mode_group.add_argument(
        "--live",
        action="store_true",
        help="opt-in live DeepSeek stage execution under RunGuard and src/cost.py",
    )
    args = parser.parse_args(argv)
    stage_out_abs: Optional[Path] = None
    eff_cfg_live: Optional[dict[str, Any]] = None
    try:
        cli_subset = _parse_cli_subset(args.subset, args.subset_var, args.subset_value)
        loaded_cfg: Optional[dict[str, Any]] = None
        if args.config is not None:
            cfg_file = Path(args.config)
            try:
                loaded_cfg = yaml.safe_load(cfg_file.read_text(encoding="utf-8")) or {}
            except (OSError, yaml.YAMLError) as exc:
                raise DatasetStageStop(
                    f"Could not read --config {args.config!r}: {exc}",
                    code="invalid_config",
                    forbidden_output=True,
                ) from exc
        elif args.live:
            loaded_cfg = cost_mod.root_config()

        if args.live:
            raw_dir_check = (
                Path(args.raw_data_dir).resolve()
                if args.raw_data_dir is not None
                else Path(
                    str(((loaded_cfg or {}).get("paths") or {}).get("raw_data") or "data/raw/")
                ).resolve()
            )
            eff_cfg_live = dict(loaded_cfg or {})
            eff_live_paths = dict(eff_cfg_live.get("paths") or {})
            eff_live_paths["raw_data"] = str(raw_dir_check)
            eff_cfg_live["paths"] = eff_live_paths
            res_files = _resolve_stage_inputs(args.files, raw_dir_check)
            res_docs = _resolve_stage_inputs(args.docs, raw_dir_check)
            if loaded_cfg is not None:
                check_stage_out_dir(
                    args.out,
                    data_files=res_files,
                    doc_files=res_docs,
                    config=loaded_cfg,
                )
            stage_out_abs = Path(
                check_stage_out_dir(
                    args.out,
                    data_files=res_files,
                    doc_files=res_docs,
                    config=eff_cfg_live,
                )
            )
            caller = make_live_deepseek_caller(
                args.out,
                loaded_cfg,
                max_cost_usd=args.max_cost_usd,
                max_llm_calls=args.max_llm_calls,
            )
        else:
            caller = _make_scripted_caller(args.scripted_responses)

        result = run_dataset_stage(
            data_files=args.files,
            doc_files=args.docs,
            dataset_name=args.name,
            question=args.question,
            stage_dir=args.out,
            model_caller=caller,
            raw_data_dir=args.raw_data_dir,
            subset=cli_subset,
            config=loaded_cfg,
        )
    except run_guard.RunGuardStop as stop:
        print(f"dataset_stage: {stop.reason}", file=sys.stderr)
        return 3
    except DatasetStageStop as exc:
        if (
            stage_out_abs is not None
            and not exc.forbidden_output
            and not (stage_out_abs / RUN_STATUS_FILE).is_file()
        ):
            _write_stage_refusal(
                stage_out_abs,
                dataset_name=str(args.name or ""),
                task_type=exc.task_type,
                question=str(args.question or ""),
                reason=exc.reason,
            )
            if stage_out_abs.is_dir() and (stage_out_abs / cost_mod.USAGE_FILENAME).is_file():
                cost_mod.write_summary(str(stage_out_abs), eff_cfg_live or loaded_cfg)
        print(f"dataset_stage: {exc.reason}", file=sys.stderr)
        return 2
    print(
        json.dumps(
            {
                "stage_dir": result.stage_dir,
                "dataset_name": result.dataset_name,
                "task_type": result.task_type,
                "registry_path": result.registry_path,
                "spec_path": result.spec_path,
                "report_path": result.report_path,
                "registry_sha256": result.registry_sha256,
                "spec_sha256": result.spec_sha256,
                "subset_rows": result.subset_rows,
                "resumed": result.resumed,
                "model_calls_made": result.model_calls_made,
                "feasibility_verdict": result.feasibility_verdict,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
