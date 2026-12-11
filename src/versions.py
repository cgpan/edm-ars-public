"""Software versions come from the environment that ran the analysis.

The paper the owner read said "scikit-learn (version 1.x)". That is not a
version; it is a placeholder that no artifact supports. The sandbox image is
built from a pinned requirements file and a pinned base image, so those pins
are the honest answer for the Python stack. The R packages are read from the
R image's own manifest when one is present, and otherwise reported as "not
available" rather than guessed.

The Writer receives a block that says: use these strings exactly, never a
range or an "x".
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any, Optional

_ROOT = Path(__file__).resolve().parents[1]
_REQUIREMENTS = _ROOT / "requirements-sandbox.txt"
_DOCKERFILE = _ROOT / "Dockerfile"
_R_MANIFEST = _ROOT / "r_versions.json"

_R_PACKAGES = ("lavaan", "mirt")
_RUN_ENVIRONMENT = "run_environment.json"


def _python_base() -> str:
    try:
        text = _DOCKERFILE.read_text(encoding="utf-8")
    except OSError:
        return "unknown"
    match = re.search(r"^FROM\s+python:([0-9.]+)", text, re.MULTILINE)
    return match.group(1) if match else "unknown"


def _pinned_packages() -> dict[str, str]:
    versions: dict[str, str] = {}
    try:
        lines = _REQUIREMENTS.read_text(encoding="utf-8").splitlines()
    except OSError:
        return versions
    for line in lines:
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        match = re.match(r"([A-Za-z0-9_.-]+)==([^\s;#]+)", line)
        if match:
            versions[match.group(1)] = match.group(2)
    return versions


def r_versions() -> dict[str, str]:
    """Pinned R package versions from the built image's manifest."""
    try:
        payload = json.loads(_R_MANIFEST.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    if not isinstance(payload, dict):
        return {}
    return {str(k): str(v) for k, v in payload.items()}


def _r_runtime_record(output_dir: Optional[str]) -> Optional[dict[str, str]]:
    """The R runtime the run itself recorded, from run_environment.json.

    Phase 1i section 3 (I12 / K10): the Writer prompt's version block listed the
    Python stack and the R packages but never R itself, so the model stated its
    own prior ("R 4.4") while the run's recorded image says 4.2.2. The started
    run writes run_environment.json before any LLM stage (the preflight record);
    the R runtime version and image come from there and nowhere else. A run with
    no record gets no R line, never an invented version.
    """
    if not output_dir:
        return None
    try:
        payload = json.loads(
            Path(os.path.join(str(output_dir), _RUN_ENVIRONMENT)).read_text(
                encoding="utf-8"
            )
        )
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(payload, dict):
        return None
    record = payload.get("r_runtime")
    if not isinstance(record, dict):
        checked = payload.get("checked")
        record = checked.get("r_runtime") if isinstance(checked, dict) else None
    if not isinstance(record, dict):
        return None
    version = record.get("version")
    if not isinstance(version, str) or not re.fullmatch(
        r"\d+(?:\.\d+)+", version.strip()
    ):
        return None
    found = {"version": version.strip()}
    image = record.get("image")
    if isinstance(image, str) and image.strip():
        found["image"] = image.strip()
    return found


def environment_versions(output_dir: Optional[str] = None) -> dict[str, Any]:
    """A dict of exact versions, with the provenance of each group.

    output_dir is optional: when given, the run's own run_environment.json
    record supplies the R runtime version (I12); without it the R runtime is
    absent rather than guessed.
    """
    packages = _pinned_packages()
    record: dict[str, Any] = {
        "source": "sandbox image pins (Dockerfile + requirements-sandbox.txt)",
        "python": _python_base(),
        "python_packages": packages,
        "r_packages": r_versions(),
        "r_source": (
            "r_versions.json baked from the R image"
            if r_versions()
            else "not available (no R image manifest)"
        ),
    }
    runtime = _r_runtime_record(output_dir)
    if runtime:
        record["r_runtime"] = runtime
    return record


def versions_block(versions: Optional[dict[str, Any]] = None) -> str:
    versions = versions or environment_versions()
    packages = versions.get("python_packages") or {}
    lines = [
        "## Software versions (use these exact strings; never write 1.x)",
        f"- Python {versions.get('python', 'unknown')}",
    ]
    for name in sorted(packages):
        lines.append(f"- {name} {packages[name]}")
    runtime = versions.get("r_runtime") or {}
    runtime_version = ""
    if isinstance(runtime, dict):
        value = str(runtime.get("version") or "").strip()
        if re.fullmatch(r"\d+(?:\.\d+)+", value):
            runtime_version = value
    if runtime_version:
        # I12 / K10: the R runtime is the run's own recorded version. It is
        # data, like every other entry: quote it, never respell it.
        lines.append(f"- R {runtime_version}")
    r_pkgs = versions.get("r_packages") or {}
    if r_pkgs:
        for name in sorted(r_pkgs):
            lines.append(f"- R package {name} {r_pkgs[name]}")
    elif not runtime_version:
        lines.append(
            "- R: no R package manifest is available for this run; do not "
            "report an R package version."
        )
    lines.append(
        "Write these into the Methods exactly as shown: quote every version "
        "string verbatim, never respell, round or abbreviate one, and never "
        "state a version that is not listed. If a package or runtime is not "
        "listed, do not name a version for it."
    )
    return "\n".join(lines)


def write_versions(output_dir: str, versions: Optional[dict[str, Any]] = None) -> str:
    versions = versions or environment_versions()
    path = os.path.join(output_dir, "software_versions.json")
    try:
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(versions, fh, indent=2)
    except OSError:
        pass
    return path


# -- Phase 1d §2.2: versions are data, not prose -----------------------------
#
# A version is a fact from the environment that ran the analysis, not a number
# the Writer reports. The Phase 1c "APA prose decimals" rewrite did not know
# that, and the released p1j paper printed "imbalanced-learn .12.4",
# "shap .46.0" and "seaborn .13.2" -- and even \setlength{\bibhang}{.5in}.
# The rewrite is gone; these helpers make the remaining passes version-aware:
# the number audit must not read a version as a study decimal, and a mangled
# version is a finding.

_MANIFEST_FILENAME = "software_versions.json"


def manifest(output_dir: Optional[str] = None) -> dict[str, Any]:
    """This run's software manifest.

    Reads output_dir/software_versions.json when the run wrote one; otherwise
    the environment the pipeline itself is running in (Dockerfile +
    requirements-sandbox.txt + r_versions.json). Never guesses a version.
    """
    if output_dir:
        path = os.path.join(output_dir, _MANIFEST_FILENAME)
        try:
            payload = json.loads(Path(path).read_text(encoding="utf-8"))
            if isinstance(payload, dict) and payload:
                return payload
        except (OSError, json.JSONDecodeError):
            pass
    return environment_versions()


def flatten_versions(versions: Optional[dict[str, Any]] = None) -> dict[str, str]:
    """name -> exact version string, for the Python, package and R groups."""
    versions = versions or environment_versions()
    flat: dict[str, str] = {}
    python = versions.get("python")
    if python and str(python).strip().lower() != "unknown":
        flat["python"] = str(python)
    for name, version in (versions.get("python_packages") or {}).items():
        flat[str(name)] = str(version)
    for name, version in (versions.get("r_packages") or {}).items():
        flat[str(name)] = str(version)
    return flat


def version_strings(versions: Optional[dict[str, Any]] = None) -> list[str]:
    """Every exact version string in the manifest, sorted."""
    return sorted(set(flatten_versions(versions).values()))


def _name_pattern(name: str) -> str:
    """A package name as a case-insensitive regex that tolerates separators."""
    parts = [re.escape(part) for part in re.split(r"[-_ ]+", name) if part]
    return r"[-_ ]?".join(parts)


_VERSION_TOKEN = re.compile(r"v?\d+(?:\.\d+)+(?:[a-zA-Z0-9.]+)?")


def _version_like(token: str) -> str:
    """Normalise a printed version token for comparison (v1.2.3 -> 1.2.3)."""
    token = token.strip().strip("(),;")
    if token[:1] in ("v", "V"):
        token = token[1:]
    return token


def find_version_occurrences(
    text: str, versions: Optional[dict[str, Any]] = None
) -> list[dict[str, Any]]:
    """Every "package version" occurrence in prose, with the exact token seen."""
    flat = flatten_versions(versions)
    occurrences: list[dict[str, Any]] = []
    for name in sorted(flat, key=len, reverse=True):
        pattern = re.compile(
            r"(?i)(?<![A-Za-z0-9_-])(" + _name_pattern(name) + r")\s*[=:(]?\s*"
            r"(v?\d+(?:\.\d+)+|\.\d+(?:\.\d+)+)"
        )
        for match in pattern.finditer(text or ""):
            occurrences.append(
                {
                    "name": name,
                    "expected": flat[name],
                    "found": _version_like(match.group(2)),
                    "start": match.start(2),
                    "end": match.end(2),
                    "snippet": " ".join(text[match.start(): match.end() + 60].split())[:240],
                }
            )
    return occurrences


def _is_mangled(found: str, expected: str) -> bool:
    """True when the printed token is not the exact manifest version."""
    # "0.12.4" printed as ".12.4" (leading digit eaten), as "0.12"
    # (truncated), or as "12.4" -- any mismatch for a named package is damage.
    return _version_like(found) != _version_like(expected)


def find_mangled_versions(
    text: str, versions: Optional[dict[str, Any]] = None
) -> list[dict[str, Any]]:
    """Software versions damaged by a rewrite (F1).

    Returns one dict per mangled occurrence: name, expected, found, start, end
    and a snippet. None of the pipeline's formatters may create one.
    """
    mangled: list[dict[str, Any]] = []
    for occurrence in find_version_occurrences(text, versions):
        if _is_mangled(occurrence["found"], occurrence["expected"]):
            mangled.append(occurrence)
    return mangled


def render_version(
    name: str,
    version: Optional[str] = None,
    versions: Optional[dict[str, Any]] = None,
) -> str:
    """The exact "name version" string, verbatim from the manifest.

    Raises KeyError when the manifest does not pin the package, and ValueError
    when the caller asks for a different version than the manifest has. A
    formatter that cannot do this must not print a version at all.
    """
    flat = flatten_versions(versions)
    expected = flat.get(name)
    if expected is None:
        raise KeyError(f"no manifest version for {name!r}")
    if version is not None and _version_like(str(version)) != _version_like(expected):
        raise ValueError(
            f"{name} version {version!r} is not the manifest version {expected!r}"
        )
    return f"{name} {expected}"


def is_version_token(
    text: str,
    start: int,
    end: int,
    versions: Optional[dict[str, Any]] = None,
) -> bool:
    """True when text[start:end] is part of a software-version mention.

    Used by the number audit so "scikit-learn 0.12.4" is never read as a study
    decimal (and a mangled ".12.4" stays a version finding, not a bounded
    statistic).
    """
    token = text[start:end]
    version = _version_like(token)
    if version in set(version_strings(versions)):
        return True
    if token.startswith(".") and ("0" + token) in set(version_strings(versions)):
        return True
    flat = flatten_versions(versions)
    before = text[max(0, start - 40): start]
    for name in flat:
        if re.search(r"(?i)(?<![A-Za-z0-9_-])" + _name_pattern(name) + r"\s*[=:(]?\s*$", before):
            return True
    if re.search(r"(?i)\b(?:version|versions|v)\s*[=:]?\s*$", before):
        return True
    return False
