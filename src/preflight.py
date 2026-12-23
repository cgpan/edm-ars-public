"""Preflight: refuse to spend a token on a run that cannot finish.

Phase 1 spent $0.24 and forty minutes on a psychometrics paper whose GRM arm
died with "there is no package called 'mirt'", then wrote 9,194 words about a
crash. The missing package was knowable before the first call.

This module answers one question -- can this run do the work it is about to
start? -- and the answer is a list of problems, not a warning. The orchestrator
turns any blocking problem into environment_missing, which the release policy
fails closed on.

Checks:
  * Docker, when the sandbox is enabled (generated code must not run on the
    host), and the sandbox image;
  * the image's Python stack: every import derived by
    scripts/scan_sandbox_imports.py is imported inside the image that will run
    the generated code (H7: the r3 image lacked dowhy and econml, the import
    check did not test them, and twelve causal/ITR cells spent tokens before
    dying on "No module named 'dowhy'");
  * pdflatex and biber, which every run needs to produce a PDF;
  * Rscript plus the R packages the task type's helpers library();
  * LSAR importable, when the review gate is enabled;
  * the locked spec's declared variables (Phase 1g section 7.2): each derived
    variable names a source column present in the raw header, its recipe is
    mirrored by the dataset registry, and every variable the spec names by role
    is either a raw header column or a declared derived variable. A missing
    source is a failure to report, never a reason to substitute (I30/I31).
"""
from __future__ import annotations

import importlib.util
import json
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

#: R packages each task type needs, from the library() calls in r_helpers/.
#: (The r4 image build check checks the full derived list, including these; this
#: map is the per-task-type subset checked inside the image at stage 0.)
R_PACKAGES_BY_TASK: dict[str, tuple[str, ...]] = {
    "psychometrics": ("lavaan", "mirt", "CDM", "MASS"),
    "causal_soe": (),
    "causal_soo": (),
    "causal_itr": (),
    "causal_did": (),
    "prediction": (),
}


@dataclass
class Problem:
    component: str
    detail: str
    blocking: bool = True
    fix: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "component": self.component,
            "detail": self.detail,
            "blocking": self.blocking,
            "fix": self.fix,
        }


@dataclass
class Preflight:
    problems: list[Problem] = field(default_factory=list)
    checked: dict[str, Any] = field(default_factory=dict)

    @property
    def blocking(self) -> list[Problem]:
        return [p for p in self.problems if p.blocking]

    @property
    def ok(self) -> bool:
        return not self.blocking

    def summary(self) -> str:
        if self.ok:
            return "preflight ok"
        return "; ".join(f"{p.component}: {p.detail}" for p in self.blocking)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "problems": [p.to_dict() for p in self.problems],
            "checked": dict(self.checked),
            "summary": self.summary(),
        }


def _docker_problem(sandbox_cfg: dict[str, Any]) -> Problem | None:
    if not sandbox_cfg.get("enabled", False):
        return Problem(
            component="docker",
            detail=(
                "sandbox.enabled is false: generated code would run on the "
                "host, which is not allowed"
            ),
            fix="start Docker (colima) and set sandbox.enabled: true",
        )
    try:
        import docker  # type: ignore[import-not-found]
    except Exception as exc:  # noqa: BLE001
        return Problem("docker", f"the docker SDK is not importable ({exc})")
    try:
        client = docker.from_env()
        client.ping()
    except Exception as exc:  # noqa: BLE001
        return Problem(
            "docker",
            f"the daemon is not reachable ({exc})",
            fix="colima start, then docker context use colima",
        )
    image = sandbox_cfg.get("image", "edm-ars-sandbox:latest")
    try:
        client.images.get(image)
    except Exception:  # noqa: BLE001
        return Problem(
            "docker",
            f"the sandbox image {image!r} is not built",
            fix=f"docker build -t {image} .",
        )
    return None


def _tex_problems() -> list[Problem]:
    problems: list[Problem] = []
    for tool in ("pdflatex", "biber"):
        if shutil.which(tool) is None:
            problems.append(
                Problem("tex", f"{tool} is not on PATH", fix=f"install {tool}")
            )
    return problems


def _r_problems(
    task_type: str,
    sandbox_cfg: dict[str, Any] | None = None,
    record: dict[str, Any] | None = None,
) -> list[Problem]:
    """The R check runs INSIDE the image that will execute the helper.

    A host R with mirt says nothing about the container. Phase 1b's GRM arm
    failed with "there is no package called 'mirt'" after spending tokens,
    because the host had the package and the image did not.

    Phase 1h section 7: the record dict receives the R runtime version the
    image reports (record["version"]) so software_version_mismatch reads the
    run's own environment record instead of a git-ignored 1f file.
    """
    needed = R_PACKAGES_BY_TASK.get(task_type, ())
    if isinstance(record, dict):
        record.setdefault("checked", False)
        record.setdefault("packages", {})
        record.setdefault("version", None)
    if not needed:
        return []
    script = "; ".join(
        ["cat('__R_RUNTIME__:', paste(R.version$major, R.version$minor, sep='.'), '\\n')"]
        + [
            f"cat('{package}:', requireNamespace('{package}', quietly=TRUE), '\\n')"
            for package in needed
        ]
    )
    sandbox_cfg = sandbox_cfg or {}
    image = str(sandbox_cfg.get("image") or "edm-ars-sandbox:latest")
    use_image = bool(sandbox_cfg.get("enabled", False)) and shutil.which("docker") is not None
    if use_image:
        command = [
            "docker",
            "run",
            "--rm",
            "--entrypoint",
            "Rscript",
            image,
            "-e",
            script,
        ]
    else:
        if shutil.which("Rscript") is None:
            return [Problem("r", "Rscript is not on PATH", fix="install R")]
        command = ["Rscript", "-e", script]
    try:
        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=180,
            env={**os.environ},
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return [Problem("r", f"Rscript could not be run ({exc})")]
    if result.returncode != 0:
        return [
            Problem(
                "r",
                f"R check failed in {image if use_image else 'the host'}: "
                + (result.stderr or "")[-400:],
                fix="rebuild the sandbox R image (Dockerfile.r)",
            )
        ]
    if isinstance(record, dict):
        record["checked"] = True
        record["image"] = image if use_image else None
        record["packages"] = {}
        for line in (result.stdout or "").splitlines():
            if ":" not in line:
                continue
            name, value = line.split(":", 1)
            name, value = name.strip(), value.strip()
            if name == "__R_RUNTIME__":
                record["version"] = value or None
            elif value.upper() in ("TRUE", "FALSE"):
                record["packages"][name] = value.upper() == "TRUE"
    missing = []
    for line in (result.stdout or "").splitlines():
        if ":" in line and not line.startswith("__R_RUNTIME__:"):
            name, value = line.split(":", 1)
            if value.strip().upper() != "TRUE":
                missing.append(name.strip())
    if missing:
        return [
            Problem(
                "r",
                f"R package(s) missing in {image if use_image else 'the host'}: "
                f"{', '.join(missing)}",
                fix="rebuild the sandbox R image (Dockerfile.r) with the pinned packages",
            )
        ]
    return []


#: Repository root (preflight.py lives in src/).
_REPO_ROOT = Path(__file__).resolve().parent.parent

#: The single source of the sandbox import list. The r4 image build check runs
#: this same script inside the image; preflight runs the same derivation on the
#: host and imports its result inside the image the run will use. There is no
#: second, hand-typed copy to drift (H7).
SANDBOX_IMPORT_SCANNER = "scripts/scan_sandbox_imports.py"

#: The probe imports each name and prints one PREFLIGHT_RESULT line. Any
#: exception (not just ImportError) is a missing/unusable import: a package
#: that is installed but cannot import is an environment problem too.
_PYTHON_PROBE_TIMEOUT_S = 300


def _load_sandbox_scanner() -> Any:
    """Load scripts/scan_sandbox_imports.py as a module (shared derivation)."""
    path = _REPO_ROOT / SANDBOX_IMPORT_SCANNER
    if not path.is_file():
        raise FileNotFoundError(f"{SANDBOX_IMPORT_SCANNER} is missing")
    spec = importlib.util.spec_from_file_location(
        "edmars_sandbox_import_scanner", path
    )
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {SANDBOX_IMPORT_SCANNER}")
    module = importlib.util.module_from_spec(spec)
    # dataclasses resolves annotations through sys.modules; register first.
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(spec.name, None)
        raise
    return module


def _module_list_sha256(modules: tuple[str, ...]) -> str:
    """Deterministic hash of the checked Python module list."""
    import hashlib

    payload = json.dumps(list(modules), separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _python_probe_script(modules: tuple[str, ...]) -> str:
    """The program run inside the image: import every derived module."""
    sha = _module_list_sha256(modules)
    lines = [
        "import importlib, json",
        "modules = " + json.dumps(list(modules)),
        "errors = {}",
        "versions = {}",
        "for name in modules:",
        "    try:",
        "        module = importlib.import_module(name)",
        "        versions[name] = str(getattr(module, '__version__', ''))",
        "    except BaseException as exc:",
        "        errors[name] = type(exc).__name__ + ': ' + str(exc)",
        "print('PREFLIGHT_RESULT:' + json.dumps({'ok': not errors, "
        "'n': len(modules), 'sha256': " + repr(sha) + ", "
        "'errors': errors, 'versions': versions}))",
    ]
    return "\n".join(lines)


def _parse_python_probe(stdout: str) -> dict[str, Any] | None:
    """The last PREFLIGHT_RESULT line as data (imports may print warnings)."""
    for line in reversed((stdout or "").splitlines()):
        if line.startswith("PREFLIGHT_RESULT:"):
            try:
                parsed = json.loads(line.split(":", 1)[1])
            except ValueError:
                return None
            return parsed if isinstance(parsed, dict) else None
    return None


def _python_imports_problem(
    sandbox_cfg: dict[str, Any] | None = None,
    modules: tuple[str, ...] | None = None,
) -> tuple[Problem | None, dict[str, Any]]:
    """Import the derived sandbox module list INSIDE the image.

    Returns (problem, record). `problem` is None only when every module
    imported. A missing module is blocking, so the orchestrator records
    `environment_missing` and aborts before the first token (H7).
    """
    sandbox_cfg = sandbox_cfg or {}
    image = str(sandbox_cfg.get("image") or "edm-ars-sandbox:latest")
    #: The smoke gate and the runner read this record. It always carries an
    #: explicit "ok" and "missing" so a checker never has to infer greenness
    #: from the absence of a key.
    record: dict[str, Any] = {
        "image": image,
        "checked": False,
        "ok": False,
        "missing": [],
    }
    if not sandbox_cfg.get("enabled", False):
        record["reason"] = "sandbox disabled; no image to check"
        return None, record
    if shutil.which("docker") is None:
        record["reason"] = "docker CLI not on PATH"
        return None, record

    if modules is None:
        try:
            manifest = _load_sandbox_scanner().derive(_REPO_ROOT)
            modules = tuple(manifest.python_modules)
            record["manifest_sha256"] = manifest.sha256
        except BaseException as exc:  # noqa: BLE001 - a broken scanner blocks
            record["reason"] = (
                f"the derived sandbox import list cannot be computed "
                f"({type(exc).__name__}: {exc})"
            )
            return (
                Problem(
                    "python",
                    "the derived sandbox import list cannot be computed "
                    f"({type(exc).__name__}: {exc})",
                    fix=(
                        f"restore {SANDBOX_IMPORT_SCANNER}; it is the single "
                        "source of the sandbox import list"
                    ),
                ),
                record,
            )
    if not modules:
        record["reason"] = "the derived sandbox import list is empty"
        return (
            Problem(
                "python",
                "the derived sandbox import list is empty",
                fix=f"restore the sources scanned by {SANDBOX_IMPORT_SCANNER}",
            ),
            record,
        )

    record["sha256"] = _module_list_sha256(modules)
    record["modules"] = len(modules)
    command = [
        "docker",
        "run",
        "--rm",
        "--entrypoint",
        "python",
        image,
        "-c",
        _python_probe_script(modules),
    ]
    try:
        completed = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=_PYTHON_PROBE_TIMEOUT_S,
            env={**os.environ},
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return (
            Problem(
                "python",
                f"the Python import check could not run in {image} ({exc})",
                fix=f"rebuild {image} from Dockerfile.sandbox_r4",
            ),
            record,
        )

    probe = _parse_python_probe(completed.stdout or "")
    if probe is not None:
        record["versions"] = probe.get("versions") or {}
        record["errors"] = probe.get("errors") or {}
        if probe.get("ok"):
            record["checked"] = True
            record["ok"] = True
            record["missing"] = []
            return None, record
        missing = sorted(probe.get("errors") or {})
        record["missing"] = missing
        detail = (
            f"python package(s) unimportable in {image}: {', '.join(missing)}"
            if missing
            else f"the Python import check failed in {image}"
        )
        return (
            Problem(
                "python",
                detail,
                fix=(
                    "add the package to requirements-sandbox.txt and rebuild "
                    "Dockerfile.sandbox_r4"
                ),
            ),
            record,
        )
    tail = ((completed.stderr or "") + (completed.stdout or ""))[-400:]
    record["reason"] = (
        f"the Python import check in {image} produced no result "
        f"(exit {completed.returncode}): {tail}"
    )
    return (
        Problem(
            "python",
            f"the Python import check in {image} produced no result "
            f"(exit {completed.returncode}): {tail}",
            fix=f"rebuild {image} from Dockerfile.sandbox_r4",
        ),
        record,
    )


def _image_digest(sandbox_cfg: dict[str, Any] | None = None) -> str | None:
    """The image's content id (sha256:...), recorded with the preflight."""
    sandbox_cfg = sandbox_cfg or {}
    if not sandbox_cfg.get("enabled", False):
        return None
    image = str(sandbox_cfg.get("image") or "edm-ars-sandbox:latest")
    try:
        import docker  # type: ignore[import-not-found]

        return str(docker.from_env().images.get(image).id or "") or None
    except BaseException:  # noqa: BLE001 - a digest is evidence, not a check
        return None


def _lsar_problem(config: dict[str, Any]) -> Problem | None:
    gate = config.get("review_gate") or {}
    if not gate.get("enabled", False):
        return None
    home = (
        os.environ.get("QMAR_HOME")
        or os.environ.get("QMARS_LSAR_HOME")
        or os.environ.get("LSAR_HOME")
        or gate.get("qmar_project_path")
        or gate.get("lsar_project_path")
        or ""
    )
    if not home:
        return Problem(
            "lsar",
            "review_gate.enabled is true but QMAR_HOME / LSAR_HOME is not set",
            fix="export QMAR_HOME=<path to the QMAR/LSAR checkout>",
        )
    expanded = os.path.expandvars(str(home))
    if not os.path.isdir(expanded):
        return Problem(
            "lsar",
            f"QMAR_HOME / LSAR_HOME does not exist: {expanded}",
            fix="export QMAR_HOME=<path to the QMAR/LSAR checkout>",
        )
    if os.path.isfile(os.path.join(expanded, "qmar", "__main__.py")):
        return None
    if importlib.util.find_spec("lsar") is None:
        return Problem(
            "lsar",
            "the lsar package is not importable from this interpreter",
            fix="pip install the QMAR/LSAR requirements or point QMAR_HOME at QMAR v2.0.0",
        )
    return None


def spec_variable_problems(
    spec: dict[str, Any] | None,
    registry: dict[str, Any] | None = None,
    raw_header: list[str] | None = None,
) -> tuple[list[Problem], dict[str, Any]]:
    """Stage-0 spec check (I30/I31): every spec variable has a declared source.

    Runs before any token is spent: each declared derived variable must mirror
    the registry's recipe and name source columns that exist in the raw header,
    and every variable the spec names by role must be either a raw header
    column or a declared derived variable. Returns (problems, record).
    """
    from src.derived_recipes import resolve_derived_variables, spec_role_variables

    spec = spec if isinstance(spec, dict) else {}
    record: dict[str, Any] = {
        "spec_present": bool(spec),
        "declared": [],
        "sources": {},
    }
    if not spec:
        return [], record
    declarations, declaration_problems = resolve_derived_variables(
        spec, registry or {}, strict=True
    )
    problems: list[Problem] = []
    fix = (
        "Declare source_columns and a threshold/recode recipe in the locked "
        "spec's derived_variables and mirror it in the dataset registry's "
        "derived_variables; never substitute another column."
    )
    for text in declaration_problems:
        problems.append(Problem("spec_variables", text, fix=fix))
    header = {str(name) for name in (raw_header or [])}
    for name, declaration in declarations.items():
        record["declared"].append(name)
        record["sources"][name] = list(declaration.get("source_columns") or [])
        if not declaration.get("declared_by_spec"):
            continue
        missing = [
            column
            for column in declaration.get("source_columns") or []
            if column not in header
        ] if header else []
        if missing:
            problems.append(
                Problem(
                    "spec_variables",
                    f"derived variable {name!r}: declared source column(s) "
                    f"{missing} are not in the raw header ({len(header)} "
                    "columns); the analytic input cannot hold the variable "
                    "built from its declared source",
                    fix=fix,
                )
            )
    if header:
        for name, role in spec_role_variables(spec).items():
            if name in declarations:
                continue
            if name not in header:
                problems.append(
                    Problem(
                        "spec_variables",
                        f"spec {role or 'variable'} {name!r} is neither a raw "
                        "header column nor a declared derived variable; "
                        "extraction would silently drop it (I30: a missing "
                        "source is a failure to report, never a substitution)",
                        fix=fix,
                    )
                )
    record["problems"] = [problem.detail for problem in problems]
    return problems, record


def analytic_input_problems(
    output_dir: str,
    spec: dict[str, Any] | None,
    registry: dict[str, Any] | None = None,
) -> tuple[list[Problem], dict[str, Any]]:
    """After extraction: the analytic input holds every spec variable.

    The DataEngineer calls the same check immediately after deterministic
    extraction (before any LLM code runs); this entry point is for the stage-0
    preflight on a replay/bench that already has an extract on disk.
    """
    from src.derived_recipes import (
        check_analytic_input_file,
        resolve_derived_variables,
    )

    spec = spec if isinstance(spec, dict) else {}
    path = os.path.join(output_dir, "analytic_input.csv")
    declarations, _problems = resolve_derived_variables(
        spec, registry or {}, strict=False
    )
    outcome = check_analytic_input_file(path, declarations, spec)
    problems = [
        Problem(
            "spec_variables",
            str(item.get("message") or ""),
            fix=(
                "The analytic input must carry every spec variable built from "
                "its declared source; never substitute another column."
            ),
        )
        for item in outcome.get("findings") or []
    ]
    return problems, {
        "ok": not problems,
        "checked": outcome.get("checked") or {},
    }


#: Configured paths a run must have before its first LLM call (Phase 1h
#: section 3 / J15).  A path that does not exist is a start-up failure, not a
#: paper fact: otherwise the run spends tokens discovering it.  Each rule names
#: the config path, the expected kind, and the feature whose enablement makes
#: the path required.
_CONFIGURED_PATH_RULES: tuple[tuple[str, str, str], ...] = (
    ("paths.data_registry", "dir", "always"),
    ("paths.raw_data", "dir", "always"),
    ("paths.agent_prompts", "dir", "always"),
    ("paths.paper_template", "file", "always"),
    ("paths.paper_template_journal", "file", "always"),
    ("paths.output_base", "dir", "always"),
    ("verification.style_pass.calibration_path", "file", "style_pass"),
    ("verification.style_pass.detector_freeze_path", "file", "detector_freeze"),
    ("verification.finalize.fixture_calibration", "file", "finalize_fixtures"),
    ("verification.finalize.fixture_recall", "file", "finalize_fixtures"),
    ("review_gate.calibration_path", "file", "review_gate"),
    ("review_gate.lsar_config_path", "file", "review_gate"),
)


def _config_value(config: dict[str, Any], dotted: str) -> Any:
    node: Any = config
    for part in dotted.split("."):
        if not isinstance(node, dict):
            return None
        node = node.get(part)
    return node


def _configured_path_enabled(config: dict[str, Any], feature: str) -> bool:
    if feature == "always":
        return True
    verification = config.get("verification") or {}
    if feature == "style_pass":
        return bool((verification.get("style_pass") or {}).get("enabled", False))
    if feature == "detector_freeze":
        style = verification.get("style_pass") or {}
        return bool(style.get("detector_freeze_path") or style.get("freeze_path"))
    if feature == "finalize_fixtures":
        finalize = verification.get("finalize") or {}
        return bool(finalize.get("enabled", False))
    if feature == "review_gate":
        return bool((config.get("review_gate") or {}).get("enabled", False))
    return False


def configured_path_problems(
    config: dict[str, Any] | None,
) -> tuple[list[Problem], dict[str, Any]]:
    """Every configured path must exist before the first LLM call (J15).

    Returns (problems, record). A missing path is blocking: the run stops in
    preflight, before any token is spent. The record lands in
    run_status.preflight.checked.configured_paths for the round gate.
    """
    config = config if isinstance(config, dict) else {}
    problems: list[Problem] = []
    record: dict[str, Any] = {}
    placeholder = chr(36) + "{"
    for dotted, kind, feature in _CONFIGURED_PATH_RULES:
        if not _configured_path_enabled(config, feature):
            continue
        raw = _config_value(config, dotted)
        if raw is None or (isinstance(raw, str) and not raw.strip()):
            continue
        value = str(raw).strip()
        entry: dict[str, Any] = {"kind": kind, "value": value}
        if placeholder in value:
            entry["ok"] = False
            entry["reason"] = "unexpanded environment variable in the configured path"
            problems.append(
                Problem(
                    "configured_path",
                    f"{dotted}={value!r} still contains an environment placeholder; "
                    "set the environment variable or fix the config",
                    fix="export the variable named in the config path",
                )
            )
            record[dotted] = entry
            continue
        resolved = value if os.path.isabs(value) else str(_REPO_ROOT / value)
        entry["resolved"] = resolved
        ok = os.path.isdir(resolved) if kind == "dir" else os.path.isfile(resolved)
        entry["ok"] = ok
        if not ok:
            entry["reason"] = "does not exist"
            problems.append(
                Problem(
                    "configured_path",
                    f"{dotted}={value!r} ({resolved}) does not exist; a configured "
                    "path that does not exist stops the run before the first LLM "
                    "call",
                    fix="create the file/directory or point the config at the "
                    "frozen artifact (never run without it)",
                )
            )
        record[dotted] = entry
    return problems, record


def run_preflight(
    config: dict[str, Any],
    *,
    task_type: str,
    check_docker: bool = True,
    spec: dict[str, Any] | None = None,
    registry: dict[str, Any] | None = None,
    raw_header: list[str] | None = None,
    analytic_input_dir: str | None = None,
) -> Preflight:
    """Every check, as data. Never raises: a checker that raises is a bug."""
    result = Preflight()
    sandbox_cfg = config.get("sandbox") or {}
    # Phase 1h section 3 (J15): a missing configured path stops the run before
    # the first LLM call. This runs first because it is free.
    path_problems, path_record = configured_path_problems(config)
    result.problems.extend(path_problems)
    result.checked["configured_paths"] = path_record
    docker_ok = False
    if check_docker:
        problem = _docker_problem(sandbox_cfg)
        result.checked["docker"] = "ok" if problem is None else problem.detail
        docker_ok = problem is None
        if problem is not None:
            result.problems.append(problem)

    # H7: the Python causal stack is checked inside the image that will run the
    # generated code, before the first token. The list comes from the same
    # static scan the r4 image build check uses.
    if check_docker and docker_ok:
        python_problem, python_record = _python_imports_problem(sandbox_cfg)
        if python_problem is not None:
            result.problems.append(python_problem)
        result.checked["python_imports"] = python_record
    elif check_docker:
        result.checked["python_imports"] = {
            "image": str(sandbox_cfg.get("image") or ""),
            "checked": False,
            "ok": False,
            "missing": [],
            "reason": "the Docker/image check failed; not re-running imports",
        }
    result.checked["image"] = {
        "name": str(sandbox_cfg.get("image") or ""),
        "digest": _image_digest(sandbox_cfg) if check_docker else None,
    }
    tex = _tex_problems()
    result.checked["tex"] = "ok" if not tex else "; ".join(p.detail for p in tex)
    result.problems.extend(tex)

    r_record: dict[str, Any] = {}
    r = _r_problems(task_type, config.get("sandbox") or {}, r_record)
    result.checked["r"] = "ok" if not r else "; ".join(p.detail for p in r)
    result.checked["r_runtime"] = r_record
    result.problems.extend(r)

    lsar = _lsar_problem(config)
    result.checked["lsar"] = "ok" if lsar is None else lsar.detail
    if lsar is not None:
        result.problems.append(lsar)

    # Phase 1g section 7.2 (I30/I31): the stage-0 spec check. Optional so the
    # pre-1g call site (which passes no spec) keeps its behaviour unchanged.
    if isinstance(spec, dict) and spec:
        spec_problems, spec_record = spec_variable_problems(
            spec, registry, raw_header
        )
        result.problems.extend(spec_problems)
        if analytic_input_dir:
            input_problems, input_record = analytic_input_problems(
                analytic_input_dir, spec, registry
            )
            result.problems.extend(input_problems)
            spec_record["analytic_input"] = input_record
        result.checked["spec_variables"] = spec_record
    return result
