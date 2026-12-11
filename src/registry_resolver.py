"""A registry the run itself holds (Phase 1j batch 54a; the dataset stage's parts 1 and 3).

Until this batch a run's dataset reached the code only by name: each reader
opened ``data_registry/datasets/<name>.yaml`` on the day it ran, and no run
record held the registry's path or hash. A run may now be given one registry
file of its own (``src.main --run-registry <file>``). The host copies it into
the run folder as ``registry.yaml`` once, at the start, records its sha256 in
the run's context as ``run_registry`` (``{"path": "registry.yaml", "sha256":
..., "source": ...}``), and activates it here for the run's whole life.

The rules, as ``docs/b54_design.md`` (its block "After the look") states them:

* **Checked once, served from memory** (point 1). The run's ``registry.yaml``
  is read once, when it is activated (a fresh start, a resume, a replay). Its
  sha256 is checked against the recorded one and the checked bytes are kept.
  While it is active, every site takes a fresh parse of those bytes from here
  and keeps its own handling of the parsed file. No site opens the file again,
  so a change to the file during a run cannot reach the run. A resume or a
  replay whose file no longer matches is refused at activation.
* **The value** (point 4) is the plain module global ``_ACTIVE``, and it
  carries its run folder: a site that knows its own folder refuses an active
  registry of another folder. Only ``src/main.py`` and the replay bench's
  ``run_verifying_stage`` set it, through :func:`activated`, which refuses to
  nest and resets in ``finally`` (also on ``SystemExit`` and on a refusal).
  It is not an environment variable: the subprocess executor hands
  ``os.environ`` to generated code. Import this module only as
  ``from src import registry_resolver``; a flat import would make a second
  module with a value of its own.
* **The name** (point 2, narrowed after 54a's diff review) is ``gen_`` and
  then 1 to 60 lower-case ASCII letters, digits or underscores, in full. No
  hand-written registry, adapter or name-keyed table has a name of that form,
  and a name of it holds no separator, dot, space or upper-case letter, so
  R4.1's test of ``data_registry/datasets/<name>.yaml`` looks at the very file
  a site would open; that one name has no such file and no adapter (R4.1).
* **The data file** (point 3) is a relative name joined to ``paths.raw_data``
  and stays inside it; it is a ``.csv``, ``.sav`` or ``.zsav`` file (R4.5;
  Phase 1j batch 55b).
* **Replicate weights** are declared unavailable (R4.4, R7), and a registry
  that names a second registry (``tier2_config.auto_generated_file``) is
  refused (point 14).
* **Display names and clusters** (Phase 1j batch 56a-1): optional
  ``display_name`` and ``full_name`` are ASCII text within their limits, and
  ``survey_design.cluster`` declares only a column of the file.

Every refusal is a :class:`RunRegistryError` (a ``ValueError``) with a plain
message. These checks and refusals are class B (point 12).

Limits (point 15): the hash shows an accident, not a deliberate edit, because
generated code can write the run folder. None of the four modules copied into
the sandbox names this module (``reader_labels`` reaches it only through
``src.tables``, at call time, on the host; C7 of 54b's diff review), and
nothing here reads a data file.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import math
import os
import re
from dataclasses import dataclass, field
from typing import Any, Iterator, Mapping, Optional

import yaml

#: The run registry's file in the run folder, and the path its record names.
REGISTRY_FILE = "registry.yaml"

#: Every run registry's name begins with it (the note's point 2, F21).
NAME_PREFIX = "gen_"

#: The whole form of a run registry's name (rule 1 after 54a's diff review):
#: the prefix, then 1 to 60 lower-case ASCII letters, digits or underscores.
NAME_FORM = re.compile(r"gen_[a-z0-9_]{1,60}")

#: The allowed text form of ``display_name`` and ``full_name`` (Phase 1j batch
#: 56a-1): ASCII letters, digits, plain spaces and ``: ( ) , . / ' -``,
#: beginning with a letter or digit and ending with a letter, digit or one of
#: ``) . '``.
NAME_TEXT_FORM = re.compile(r"[A-Za-z0-9](?:[A-Za-z0-9 :().,/'-]*[A-Za-z0-9).'])?")

#: Doubled ``-`` or ``'`` refused inside ``display_name`` and ``full_name``.
NAME_DOUBLED_MARK = re.compile(r"--|''")

#: The allowed column-name form of ``survey_design.cluster.id_variable``
#: (Phase 1j batch 56a-1): 1 to 64 ASCII letters, digits or underscores,
#: beginning with a letter.
CLUSTER_ID_FORM = re.compile(r"[A-Za-z][A-Za-z0-9_]{0,63}")

#: CSV suffix for data files, decided on its name in any case (R4.5); Phase 1j
#: batch 55b also admits SPSS ``.sav`` and ``.zsav`` files.
DATA_FILE_SUFFIX = ".csv"

#: Names of compressed files, refused with a message of their own (point 3).
COMPRESSED_SUFFIXES: tuple[str, ...] = (
    ".gz", ".bz2", ".xz", ".zip", ".zst", ".tar", ".tgz", ".7z", ".lz4", ".lzma",
)

#: The tail of every refusal at a run's start: nothing has been spent.
START_TAIL = "No API call has been made."

_SHA256 = re.compile(r"[0-9a-f]{64}")
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class RunRegistryError(ValueError):
    """A run registry was refused. The message says why, in plain words."""


def _start_refusal(message: str) -> RunRegistryError:
    return RunRegistryError(message.rstrip() + " " + START_TAIL)


def sha256_of(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


@dataclass(frozen=True)
class GivenRegistry:
    """The file given with ``--run-registry``, read once and checked (step a)."""

    path: str
    data: bytes = field(repr=False)
    sha256: str
    name: str


@dataclass(frozen=True)
class ActiveRegistry:
    """The run registry that is active for this process's run."""

    run_dir: str
    path: str
    sha256: str
    name: str
    record: Mapping[str, Any]
    data: bytes = field(repr=False)

    def content(self) -> dict:
        """A fresh parse of the checked bytes; the caller may change it."""
        return _parse(self.data, self.path)


#: The active run registry, or None. Set only by :func:`activated`.
_ACTIVE: Optional[ActiveRegistry] = None


def active() -> Optional[ActiveRegistry]:
    """The run registry active in this process, or None."""
    return _ACTIVE


def _folder(path: Any) -> str:
    return os.path.realpath(os.fspath(path))


def _parse(data: bytes, where: str) -> dict:
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise RunRegistryError(
            "The run registry " + where + " is not UTF-8 text (" + str(exc.reason) + ")."
        ) from exc
    try:
        parsed = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        first = (str(exc).splitlines() or [type(exc).__name__])[0]
        raise RunRegistryError(
            "The run registry " + where + " does not parse as YAML: " + first + "."
        ) from exc
    if not isinstance(parsed, dict):
        raise RunRegistryError(
            "The run registry " + where + " is not a mapping of fields (it parses as "
            + type(parsed).__name__ + ")."
        )
    return parsed


# ---------------------------------------------------------------------------
# The fields (R2, R4, the note's points 2, 3, 8 and 14)
# ---------------------------------------------------------------------------


def variable_entries(registry: Mapping[str, Any]) -> list[dict]:
    """The registry's variable entries, outcomes first, as the readers walk them."""
    variables = registry.get("variables")
    if not isinstance(variables, Mapping):
        return []
    entries: list[dict] = []
    outcomes = variables.get("outcomes")
    if isinstance(outcomes, list):
        entries.extend(entry for entry in outcomes if isinstance(entry, dict))
    predictors = variables.get("predictors")
    if isinstance(predictors, Mapping):
        for group in predictors.values():
            if isinstance(group, list):
                entries.extend(entry for entry in group if isinstance(entry, dict))
    return entries


def check_readable(registry: Mapping[str, Any], where: str) -> str:
    """The fields every reader needs: its name and its variables (R2, R4.2).

    Returns the registry's name. ``variables`` is read as the hand-written
    registries hold it and as the readers walk it: ``outcomes`` a list and
    ``predictors`` a mapping of lists, each entry a mapping with a name.
    """
    name = registry.get("name")
    if not isinstance(name, str) or not name.strip():
        raise RunRegistryError("The run registry " + where + " has no name.")
    if not NAME_FORM.fullmatch(name):
        raise RunRegistryError(
            "The run registry " + where + " is named " + repr(name) + "; a run registry's "
            "name must begin with " + repr(NAME_PREFIX) + " and go on with 1 to 60 "
            "lower-case letters, digits or underscores and nothing else, a form no "
            "hand-written registry or adapter has."
        )
    variables = registry.get("variables")
    if not isinstance(variables, Mapping) or not variables:
        raise RunRegistryError("The run registry " + where + " has no variables.")
    outcomes = variables.get("outcomes", [])
    predictors = variables.get("predictors", {})
    if not isinstance(outcomes, list):
        raise RunRegistryError(
            "The run registry " + where + ": variables.outcomes is not a list."
        )
    if not isinstance(predictors, Mapping) or not all(
        isinstance(group, list) for group in predictors.values()
    ):
        raise RunRegistryError(
            "The run registry " + where + ": variables.predictors is not a mapping of lists."
        )
    listed = list(outcomes) + [entry for group in predictors.values() for entry in group]
    for entry in listed:
        if not isinstance(entry, dict) or not isinstance(entry.get("name"), str) or not entry["name"].strip():
            raise RunRegistryError(
                "The run registry " + where + " lists a variable entry with no name."
            )
    if not listed:
        raise RunRegistryError("The run registry " + where + " names no variable.")
    return name


def _hand_written_folders(config: Optional[Mapping[str, Any]]) -> list[str]:
    paths = (config or {}).get("paths") or {}
    configured = str(paths.get("data_registry") or "data_registry")
    folders = [os.path.abspath(configured), os.path.join(_PROJECT_ROOT, "data_registry")]
    return list(dict.fromkeys(folders))


def check_not_hand_written(name: str, config: Optional[Mapping[str, Any]], where: str) -> None:
    """R4.1 on the registry's one name: no hand-written registry file, no adapter."""
    from src.dataset_adapter import _DATASET_REGISTRY

    if name in _DATASET_REGISTRY:
        raise RunRegistryError(
            "The run registry " + where + " is named " + repr(name) + ", which has an "
            "adapter of its own; a run registry never takes the name of a hand-written dataset."
        )
    for folder in _hand_written_folders(config):
        candidate = os.path.join(folder, "datasets", name + ".yaml")
        if os.path.lexists(candidate):
            raise RunRegistryError(
                "The run registry " + where + " is named " + repr(name) + ", which has a "
                "hand-written registry file (" + candidate + "); a run registry never "
                "takes the name of a hand-written dataset."
            )


def check_replicate_weights(registry: Mapping[str, Any], where: str) -> None:
    """R4.4 and R7: a run registry declares replicate weights unavailable."""
    design = registry.get("survey_design")
    weights = design.get("replicate_weights") if isinstance(design, Mapping) else None
    available = weights.get("available") if isinstance(weights, Mapping) else None
    if available is not False:
        raise RunRegistryError(
            "The run registry " + where + " must declare "
            "survey_design.replicate_weights.available: false (it declares "
            + repr(available) + "): a run with a run registry makes no replicate-variance "
            "estimate."
        )


def check_no_second_registry(registry: Mapping[str, Any], where: str) -> None:
    """Point 14: a registry that names a second registry file is refused."""
    tier2 = registry.get("tier2_config")
    if isinstance(tier2, Mapping) and "auto_generated_file" in tier2:
        raise RunRegistryError(
            "The run registry " + where + " carries tier2_config.auto_generated_file, "
            "which names a second registry file; a run reads only its own registry."
        )


def sample_size(registry: Mapping[str, Any], where: str) -> int:
    """Point 8: ``levels.student``, an int greater than zero, is the generic
    adapter's sample size (greater than zero: rule 2 after 54a's diff review)."""
    levels = registry.get("levels")
    student = levels.get("student") if isinstance(levels, Mapping) else None
    if isinstance(student, bool) or not isinstance(student, int) or student <= 0:
        raise RunRegistryError(
            "The run registry " + where + " must give levels.student as a whole number "
            "greater than zero (it gives " + repr(student) + ")."
        )
    return student


def _name_parts(name: str) -> list[str]:
    separators = {"/", os.sep} | ({os.altsep} if os.altsep else set())
    parts = [name]
    for separator in separators:
        parts = [piece for part in parts for piece in part.split(separator)]
    return parts


def check_data_file(registry: Mapping[str, Any], config: Optional[Mapping[str, Any]], where: str) -> str:
    """Point 3: the data file's name, joined to ``paths.raw_data``, stays inside it.

    The joined path is checked after ``os.path.normpath``, not a link's target:
    the raw files are links into a shared cache. The name is a ``.csv``,
    ``.sav`` or ``.zsav`` file (in any case; Phase 1j batch 55b), and the name
    of a compressed wrapper file is refused. Returns the name as the registry
    gives it.
    """
    data_file = registry.get("data_file")
    # Phase 1j batch 55a, class B: one data file only; joins and stacks are refused.
    if isinstance(data_file, (list, Mapping)):
        raise RunRegistryError(
            "This run reads one data file. A question that needs files joined or "
            "stacked is not supported yet."
        )
    if not isinstance(data_file, str) or not data_file.strip():
        raise RunRegistryError("The run registry " + where + " names no data_file.")
    paths = (config or {}).get("paths") or {}
    raw = os.path.normpath(os.path.abspath(str(paths.get("raw_data") or "data/raw/")))
    joined = os.path.normpath(os.path.join(raw, data_file))
    if joined == raw or os.path.commonpath([raw, joined]) != raw:
        raise RunRegistryError(
            "The run registry " + where + " names the data file " + repr(data_file)
            + ", which is not inside the data folder paths.raw_data (" + raw + ")."
        )
    if os.path.isabs(data_file):
        raise RunRegistryError(
            "The run registry " + where + " names the data file " + repr(data_file)
            + " by an absolute path; it is a name relative to paths.raw_data."
        )
    if ".." in _name_parts(data_file):
        raise RunRegistryError(
            "The run registry " + where + " names the data file " + repr(data_file)
            + ", which has a '..' part; it is a name inside paths.raw_data."
        )
    # Phase 1j batch 55b, class B: admit .csv, .sav and .zsav; refuse wrapper
    # compression suffixes first so demo.sav.gz is refused as compressed.
    lowered = data_file.lower()
    if lowered.endswith(COMPRESSED_SUFFIXES):
        raise RunRegistryError(
            "The run registry " + where + " names a compressed data file ("
            + repr(data_file) + "); this version reads an uncompressed .csv, or "
            "a .sav or .zsav file (a .zsav is compressed by SPSS itself and is read)."
        )
    from src.spss_files import spss_kind

    if not lowered.endswith(DATA_FILE_SUFFIX) and spss_kind(data_file) is None:
        raise RunRegistryError(
            "The run registry " + where + " names the data file " + repr(data_file)
            + ", which is not a .csv, .sav or .zsav file: this version reads no "
            "other kind."
        )
    return data_file


def check_subset(registry: Mapping[str, Any]) -> None:
    """Phase 1j batch 55a, class B: optional single-variable, single-value subset."""
    if "subset" not in registry:
        return
    subset = registry["subset"]
    if (
        not isinstance(subset, Mapping)
        or set(subset.keys()) != {"variable", "value"}
        or not isinstance(subset["variable"], str)
        or not subset["variable"].strip()
    ):
        raise RunRegistryError(
            "The run registry's subset is not one variable and one value: "
            "write subset: {variable: <name>, value: <one value>}."
        )
    value = subset["value"]
    if isinstance(value, list):
        raise RunRegistryError(
            "A subset of several values (several countries stacked) is not supported yet."
        )
    valid_value = (
        isinstance(value, str)
        or (
            not isinstance(value, bool)
            and (
                isinstance(value, int)
                or (isinstance(value, float) and math.isfinite(value))
            )
        )
    )
    if not valid_value:
        raise RunRegistryError(
            "The run registry's subset value must be one string or one finite number."
        )
    if isinstance(value, str) and not value.strip():
        raise RunRegistryError(
            "The run registry's subset value is empty: a subset names one value."
        )
    from src.spss_files import spss_kind

    data_file = registry.get("data_file")
    if not isinstance(data_file, str) or spss_kind(data_file) is None:
        raise RunRegistryError(
            "A subset is read only from an SPSS file (.sav or .zsav) in this version."
        )


def _is_code_number(value: Any) -> bool:
    return not isinstance(value, bool) and (
        isinstance(value, int)
        or (isinstance(value, float) and math.isfinite(value))
    )


def _code_key(value: Any) -> Optional[tuple[str, Any]]:
    if _is_code_number(value):
        return ("num", value)
    if isinstance(value, str):
        return ("str", value.rstrip())
    return None


def _format_code(code: Any) -> str:
    if isinstance(code, str):
        return "'" + code.rstrip() + "'"
    if isinstance(code, float) and code.is_integer():
        return str(int(code))
    return str(code)


def check_value_codes(registry: Mapping[str, Any], where: str) -> None:
    """Phase 1j batch 55b, class B: optional codebook.value_codes on variable entries."""
    for entry in variable_entries(registry):
        codebook = entry.get("codebook")
        if not isinstance(codebook, Mapping) or "value_codes" not in codebook:
            continue
        variable = str(entry.get("name") or "")
        value_codes = codebook["value_codes"]
        if not isinstance(value_codes, list):
            raise RunRegistryError(
                "The run registry " + where + ": codebook.value_codes of "
                + variable + " must be a list of numbers or strings."
            )
        for item in value_codes:
            if isinstance(item, bool):
                raise RunRegistryError(
                    "The run registry " + where + ": codebook.value_codes of "
                    + variable + " holds " + repr(item)
                    + ": YAML reads an unquoted yes, no, on or off as true or "
                    "false, so write that code in quotes."
                )
            if not (_is_code_number(item) or isinstance(item, str)):
                raise RunRegistryError(
                    "The run registry " + where + ": codebook.value_codes of "
                    + variable + " must be a list of numbers or strings."
                )
        missing_codes = codebook.get("missing_codes")
        if not isinstance(missing_codes, list):
            continue
        missing_keys: set[tuple[str, Any]] = set()
        for item in missing_codes:
            key = _code_key(item)
            if key is not None:
                missing_keys.add(key)
        for item in value_codes:
            if _code_key(item) in missing_keys:
                raise RunRegistryError(
                    "The run registry " + where + " lists " + _format_code(item)
                    + " as both a missing code and a value code of " + variable + "."
                )


def check_names(registry: Mapping[str, Any], where: str) -> None:
    """Phase 1j batch 56a-1, class B: optional display_name and full_name."""
    for field_name, noun, limit in (
        ("display_name", "display name", 80),
        ("full_name", "full name", 160),
    ):
        value = registry.get(field_name)
        if value is None:
            continue
        if (
            not isinstance(value, str)
            or len(value) > limit
            or NAME_TEXT_FORM.fullmatch(value) is None
            or NAME_DOUBLED_MARK.search(value) is not None
        ):
            raise RunRegistryError(
                "The run registry " + where + " gives " + field_name + " " + repr(value)
                + "; a " + noun + " is 1 to " + str(limit) + " characters of ASCII letters, "
                "digits, plain spaces and the marks : ( ) , . / ' -, begins with a letter "
                "or a digit, ends with a letter, a digit or one of ) . ', and holds no "
                "doubled - or '."
            )


def check_clusters(registry: Mapping[str, Any], where: str) -> None:
    """Phase 1j batch 56a-1, class B: optional survey_design.cluster declaration."""
    design = registry.get("survey_design")
    if not isinstance(design, Mapping) or "cluster" not in design or design["cluster"] is None:
        return
    cluster = design["cluster"]
    if not isinstance(cluster, Mapping):
        raise RunRegistryError(
            "The run registry " + where + ": survey_design.cluster is not a mapping."
        )
    if "available" in cluster and not isinstance(cluster["available"], bool):
        raise RunRegistryError(
            "The run registry " + where + ": survey_design.cluster.available is "
            + repr(cluster["available"]) + "; write true or false."
        )
    if cluster.get("reconstructed_by") is not None:
        raise RunRegistryError(
            "The run registry " + where + " gives survey_design.cluster.reconstructed_by; "
            "a run registry declares a cluster only by a column of its own file "
            "(available: true and its id_variable), and clusters rebuilt from other "
            "variables are not read for it."
        )
    reconstructed_from = cluster.get("reconstructed_from")
    if reconstructed_from is not None and not (
        isinstance(reconstructed_from, list) and len(reconstructed_from) == 0
    ):
        raise RunRegistryError(
            "The run registry " + where + " gives survey_design.cluster.reconstructed_from; "
            "a run registry declares a cluster only by a column of its own file "
            "(available: true and its id_variable), and clusters rebuilt from other "
            "variables are not read for it."
        )
    available = cluster.get("available")
    id_variable = cluster.get("id_variable")
    if available is True:
        if not isinstance(id_variable, str) or CLUSTER_ID_FORM.fullmatch(id_variable) is None:
            raise RunRegistryError(
                "The run registry " + where + " declares survey_design.cluster.available: "
                "true, and its id_variable is " + repr(id_variable) + "; a cluster's "
                "id_variable is a column name of 1 to 64 ASCII letters, digits or "
                "underscores, beginning with a letter."
            )
    elif id_variable is not None:
        raise RunRegistryError(
            "The run registry " + where + " gives survey_design.cluster.id_variable "
            + repr(id_variable) + " without available: true; give id_variable only "
            "with available: true."
        )


def check_start(registry: Mapping[str, Any], config: Optional[Mapping[str, Any]], where: str) -> str:
    """Every check of step (a), before the run folder is chosen. Returns the name."""
    name = check_readable(registry, where)
    check_not_hand_written(name, config, where)
    check_replicate_weights(registry, where)
    check_no_second_registry(registry, where)
    sample_size(registry, where)
    check_data_file(registry, config, where)
    check_subset(registry)
    check_value_codes(registry, where)
    check_names(registry, where)
    check_clusters(registry, where)
    return name


def _inside(path: str, folder: str) -> bool:
    """True when ``path`` is ``folder`` or lies inside it (by path parts)."""
    return os.path.commonpath([path, folder]) == folder


def _identity(path: str) -> Optional[tuple[int, int]]:
    """An existing folder's ``(st_dev, st_ino)``, links followed; None if it is not there."""
    try:
        info = os.stat(path)
    except OSError:
        return None
    return (info.st_dev, info.st_ino)


def _existing_folders_up(path: str) -> Iterator[str]:
    """The path and each of its parents up to the root, those that exist."""
    current = path
    while True:
        if os.path.exists(current):
            yield current
        parent = os.path.dirname(current)
        if parent == current:
            return
        current = parent


def _data_folders(config: Optional[Mapping[str, Any]]) -> list[tuple[str, str]]:
    """Rule 3's folders with their names: R4.1's registry folders, then paths.raw_data.

    The registry folders are ``_hand_written_folders(config)`` (point 2 after
    the second look), so rule 3 and R4.1 name the same folders.
    """
    paths = (config or {}).get("paths") or {}
    configured = os.path.abspath(str(paths.get("data_registry") or "data_registry"))
    folders = [
        ("paths.data_registry" if folder == configured else "the project's data_registry/", folder)
        for folder in _hand_written_folders(config)
    ]
    folders.append(("paths.raw_data", str(paths.get("raw_data") or "data/raw/")))
    return folders


def _run_folder_refusal(run: str, key: str, data: str, how: str) -> RunRegistryError:
    return _start_refusal(
        "The run folder " + run + " is the data folder " + key + " (" + data + ") or "
        "lies inside it, " + how + "; a run with a run registry writes nothing there. "
        "Choose another --output-dir or another paths.output_base."
    )


def check_run_folder(run_dir: Any, config: Optional[Mapping[str, Any]]) -> None:
    """Rule 3 after 54a's diff review (C10): no run folder in a data folder.

    With --run-registry, a run folder (given by --output-dir or chosen by
    default) that is or lies inside a registry folder of R4.1 or
    ``paths.raw_data`` is refused before anything is written. The folders are
    compared as named (``normpath`` of ``abspath``) and as resolved
    (``realpath``), so a link on either side does not hide it, and, after the
    second look, by identity: each existing folder on the run folder's path,
    from its ``abspath`` up to the root, against each data folder's
    ``(st_dev, st_ino)``, so a spelling in another case on a case-blind disk,
    or a second spelling such as ``/System/Volumes/Data``, does not hide it
    either. The two text comparisons stay for the parts that do not exist yet.
    """
    run = os.fspath(run_dir)
    named_run = os.path.normpath(os.path.abspath(run))
    resolved_run = os.path.realpath(run)
    walked = [_identity(folder) for folder in _existing_folders_up(named_run)]
    for key, value in _data_folders(config):
        named = os.path.normpath(os.path.abspath(value))
        resolved = os.path.realpath(value)
        for how, folder_seen, data_seen in (
            ("as named", named_run, named),
            ("as resolved", resolved_run, resolved),
        ):
            if _inside(folder_seen, data_seen):
                raise _run_folder_refusal(named_run, key, data_seen, how)
        identity = _identity(named)
        if identity is not None and identity in walked:
            raise _run_folder_refusal(
                named_run, key, named, "by identity (the same folder under another spelling)"
            )


# ---------------------------------------------------------------------------
# Steps (a), (c) and (d) of src/main.py (the note's point 7)
# ---------------------------------------------------------------------------


def read_given(path: Any, *, config: Optional[Mapping[str, Any]]) -> GivenRegistry:
    """Step (a): read the file given with ``--run-registry`` once and check it."""
    shown = repr(str(path))
    absolute = os.path.abspath(os.fspath(path)) if str(path) else ""
    if not absolute or not os.path.isfile(absolute):
        raise _start_refusal(
            "The run registry " + shown + " given with --run-registry is not there "
            "(no such file)."
        )
    try:
        with open(absolute, "rb") as handle:
            data = handle.read()
    except OSError as exc:
        # Rule 5 after 54a's diff review: a file that cannot be read (a
        # permission error, say) is a refusal like the others.
        raise _start_refusal(
            "The run registry " + shown + " given with --run-registry cannot be read ("
            + type(exc).__name__ + ")."
        ) from exc
    try:
        registry = _parse(data, shown)
        name = check_start(registry, config, shown)
    except RunRegistryError as exc:
        raise _start_refusal(str(exc)) from exc
    return GivenRegistry(path=absolute, data=data, sha256=sha256_of(data), name=name)


def _checked_record(recorded: Any, where: str) -> dict:
    if not isinstance(recorded, Mapping):
        raise RunRegistryError(where + " holds no run registry record.")
    if recorded.get("path") != REGISTRY_FILE:
        raise RunRegistryError(
            where + " records a run registry at " + repr(recorded.get("path"))
            + "; a run registry is always the run folder's " + REGISTRY_FILE + "."
        )
    digest = recorded.get("sha256")
    if not isinstance(digest, str) or not _SHA256.fullmatch(digest):
        raise RunRegistryError(where + " records no sha256 for its run registry.")
    return dict(recorded)


def install(run_dir: Any, given: GivenRegistry) -> dict:
    """Step (d), a fresh start: copy the checked file to the run folder's registry.yaml.

    A folder that already holds ``registry.yaml`` is refused, never
    overwritten, and so is a source that is that very file. The bytes written
    are the ones checked at step (a); the copy is then read back and hashed.
    Returns the record the run's context carries.
    """
    folder = os.path.abspath(os.fspath(run_dir))
    destination = os.path.join(folder, REGISTRY_FILE)
    if (
        os.path.exists(destination)
        and os.path.exists(given.path)
        and os.path.samefile(given.path, destination)
    ):
        raise _start_refusal(
            "The file given with --run-registry is this run folder's own " + REGISTRY_FILE
            + " (" + destination + "); a run registry is copied into a new run folder, "
            "never onto itself. Start a new run folder."
        )
    if os.path.lexists(destination):
        # Rule 6 after 54a's diff review: --resume is named only where a
        # checkpoint is there to resume from.
        advice = (
            "Start a new run folder, or resume this one with --resume."
            if os.path.exists(os.path.join(folder, "checkpoint.json"))
            else "Start a new run folder."
        )
        raise _start_refusal(
            "The run folder " + folder + " already holds " + REGISTRY_FILE + "; a run "
            "registry is written once and never overwritten. " + advice
        )
    # Point 4 after the second look: any other OSError (a permission error, a
    # full disk) when the folder is made or the copy is written or read back is
    # a refusal like the others; src.main writes the page where it can.
    try:
        os.makedirs(folder, exist_ok=True)
    except OSError as exc:
        raise _start_refusal(
            "The run folder " + folder + " cannot be made (" + type(exc).__name__ + ")."
        ) from exc
    try:
        with open(destination, "xb") as handle:
            handle.write(given.data)
    except FileExistsError as exc:
        raise _start_refusal(
            "A " + REGISTRY_FILE + " appeared in the run folder " + folder + " while this "
            "start was writing its own; a run registry is never overwritten. Start a new "
            "run folder."
        ) from exc
    except OSError as exc:
        raise _start_refusal(
            "The run registry cannot be written to " + destination + " ("
            + type(exc).__name__ + ")."
        ) from exc
    try:
        with open(destination, "rb") as handle:
            copied = handle.read()
    except OSError as exc:
        raise _start_refusal(
            "The copy " + destination + " cannot be read back (" + type(exc).__name__ + ")."
        ) from exc
    digest = sha256_of(copied)
    if digest != given.sha256:
        raise _start_refusal(
            "The copy " + destination + " (sha256 " + digest + ") is not the file that was "
            "checked (sha256 " + given.sha256 + ")."
        )
    return {"path": REGISTRY_FILE, "sha256": digest, "source": given.path}


def _folder_file(folder: str) -> tuple[str, bytes]:
    path = os.path.join(folder, REGISTRY_FILE)
    if not os.path.lexists(path):
        raise RunRegistryError("The run folder's " + REGISTRY_FILE + " is missing (" + path + ").")
    if os.path.islink(path) or not os.path.isfile(path):
        raise RunRegistryError(
            "The run folder's " + REGISTRY_FILE + " (" + path + ") is not a regular file "
            "in the run folder."
        )
    with open(path, "rb") as handle:
        return path, handle.read()


def check_resume(run_dir: Any, given: GivenRegistry) -> dict:
    """Step (c), a resume: the checkpoint records the run registry, and both files match it.

    Nothing is copied. A folder that holds ``registry.yaml`` and no checkpoint
    is refused (start a new folder). Returns the record the checkpoint holds.
    """
    folder = os.path.abspath(os.fspath(run_dir))
    checkpoint_path = os.path.join(folder, "checkpoint.json")
    if not os.path.exists(checkpoint_path):
        if os.path.lexists(os.path.join(folder, REGISTRY_FILE)):
            raise _start_refusal(
                "The run folder " + folder + " holds " + REGISTRY_FILE + " and no "
                "checkpoint.json, so nothing records which registry it holds; it cannot be "
                "resumed. Start a new run folder."
            )
        raise _start_refusal(
            "--resume with --run-registry needs the run's checkpoint.json, which records "
            "its run registry; " + folder + " has none. Start without --resume, in a new "
            "run folder."
        )
    try:
        with open(checkpoint_path, encoding="utf-8") as handle:
            checkpoint = json.load(handle)
    except (OSError, ValueError) as exc:
        raise _start_refusal(
            "The checkpoint " + checkpoint_path + " cannot be read (" + type(exc).__name__
            + "), so the run registry it records cannot be checked."
        ) from exc
    recorded = checkpoint.get("run_registry") if isinstance(checkpoint, dict) else None
    if not recorded:
        raise _start_refusal(
            "This run folder's checkpoint records no run registry, and the resume names one ("
            + given.path + "). A run that started without a run registry is resumed without "
            "--run-registry."
        )
    try:
        record = _checked_record(recorded, "This run folder's checkpoint")
    except RunRegistryError as exc:
        raise _start_refusal(str(exc)) from exc
    if given.sha256 != record["sha256"]:
        raise _start_refusal(
            "The file given with --run-registry (" + given.path + ", sha256 " + given.sha256
            + ") is not the one this run started with (sha256 " + record["sha256"]
            + "). A run is resumed with its own registry."
        )
    try:
        path, data = _folder_file(folder)
    except RunRegistryError as exc:
        raise _start_refusal(str(exc)) from exc
    digest = sha256_of(data)
    if digest != record["sha256"]:
        raise _start_refusal(
            "The run folder's " + REGISTRY_FILE + " (" + path + ", sha256 " + digest
            + ") is not the one its checkpoint records (sha256 " + record["sha256"] + ")."
        )
    return record


# ---------------------------------------------------------------------------
# Activation (step e, and the replay)
# ---------------------------------------------------------------------------


def _read_checked(run_dir: Any, recorded: Any) -> ActiveRegistry:
    """Read the run folder's registry.yaml once and check it against its record."""
    folder = _folder(run_dir)
    record = _checked_record(recorded, "The run registry record")
    path, data = _folder_file(folder)
    digest = sha256_of(data)
    if digest != record["sha256"]:
        raise RunRegistryError(
            "The run folder's " + REGISTRY_FILE + " (" + path + ", sha256 " + digest
            + ") is not the one recorded for the run (sha256 " + record["sha256"] + ")."
        )
    registry = _parse(data, path)
    name = check_readable(registry, path)
    return ActiveRegistry(
        run_dir=folder, path=path, sha256=digest, name=name, record=record, data=data
    )


@contextlib.contextmanager
def activated(run_dir: Any, recorded: Any) -> Iterator[ActiveRegistry]:
    """Make the run folder's registry the active one for the time of the block.

    The file is read once and checked here (its record, its sha256, its parse,
    its name and variables); a refusal leaves nothing active. A second
    activation while one is active is refused and leaves the first in place.
    The value is reset in ``finally``, so it never outlives its block.
    """
    global _ACTIVE
    if _ACTIVE is not None:
        raise RunRegistryError(
            "A run registry is already active in this process (run folder "
            + _ACTIVE.run_dir + "); activations do not nest, and a second one is refused."
        )
    checked = _read_checked(run_dir, recorded)
    _ACTIVE = checked
    try:
        yield checked
    finally:
        _ACTIVE = None


# ---------------------------------------------------------------------------
# What a site asks (sites 1 to 3 in batch 54a, sites 4 to 7 in batch 54b)
# ---------------------------------------------------------------------------


def registry_for_run(ctx: Any) -> Optional[dict]:
    """The active run registry's content, for a site that has the run's context.

    None when no run registry is active and the context records none: the
    site then runs its present code, unchanged. Refused (the note's points 4
    and 6): the context records a run registry and none is active (it is never
    read from a hand-written file instead); the active registry is the one of
    another run folder; or the context and the active registry disagree.
    """
    recorded = getattr(ctx, "run_registry", None)
    current = _ACTIVE
    if current is None:
        if recorded:
            raise RunRegistryError(
                "This run's context records a run registry, and none is active in this "
                "process; a run registry is read only through its activation, never from a "
                "hand-written file."
            )
        return None
    output_dir = getattr(ctx, "output_dir", None)
    if output_dir and _folder(output_dir) != current.run_dir:
        raise RunRegistryError(
            "The run registry active in this process belongs to the run folder "
            + current.run_dir + ", and this site belongs to " + str(output_dir)
            + "; a registry of another run is never read."
        )
    if not isinstance(recorded, Mapping) or recorded.get("sha256") != current.sha256:
        said = recorded.get("sha256") if isinstance(recorded, Mapping) else recorded
        raise RunRegistryError(
            "This run's context and the run registry active in this process disagree "
            "(the context records " + repr(said) + ", the active one is "
            + current.sha256 + ")."
        )
    return current.content()


def active_for_name(dataset: Any, *, output_dir: Any = None) -> Optional[ActiveRegistry]:
    """The active run registry's record, for a site asked by name, checked with no parse.

    The rules of :func:`registry_for_name`, applied here and only here (batch
    54b's diff review, S1): None when no run registry is active; while one is
    active, a truthy ``output_dir`` that is not its run folder (compared by
    ``realpath``) is refused before the name is looked at, and then any name
    but its own or None is refused (an empty one and a list too). Otherwise the
    active :class:`ActiveRegistry` itself is returned (its name, sha256 and
    record), and nothing is parsed, so a site with a cache keyed by the sha256
    (``name_labels``, sites 5 and 6) applies the rules on every call and parses
    only on a miss.
    """
    current = _ACTIVE
    if current is None:
        return None
    if output_dir and _folder(output_dir) != current.run_dir:
        raise RunRegistryError(
            "The run registry active in this process belongs to the run folder "
            + current.run_dir + ", and this site belongs to " + str(output_dir)
            + "; a registry of another run is never read."
        )
    if dataset is not None and dataset != current.name:
        raise RunRegistryError(
            "A run registry for dataset " + repr(current.name) + " is active in this "
            "process; dataset " + repr(dataset) + " is refused while it is: a run with a run "
            "registry reads only its own registry."
        )
    return current


def registry_for_name(dataset: Any, *, output_dir: Any = None) -> Optional[dict]:
    """The active run registry's content, for a site asked for a dataset by name.

    None when no run registry is active: the site runs its present code. While
    one is active it is served for its own name, and for a site asked for no
    name (None); another name is refused (the note's point 5).

    Batch 54b (the note's point 4): a site that knows its run folder but not
    the run's context (site 4 when it is given ``output_dir``, site 7) passes
    that folder. While a run registry is active, a folder that is not the
    active registry's run folder (compared by ``realpath``) is refused before
    the name is looked at, so a registry of another run is never read. With no
    ``output_dir`` only the name is checked, as in batch 54a.

    The rules are :func:`active_for_name`'s (S1 of 54b's diff review); this
    function applies them first and only then parses.
    """
    current = active_for_name(dataset, output_dir=output_dir)
    return current.content() if current is not None else None
