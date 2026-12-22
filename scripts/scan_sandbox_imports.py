#!/usr/bin/env python
"""Derive the sandbox import list from the code the sandbox actually runs.

Why this exists (H7, Phase 1e)
-----------------------------
The clean r3 image shipped neither `dowhy` nor `econml`. The image's import
check tested neither, and the stage-0 preflight checked the R packages but not
the Python causal stack, so twelve causal/ITR cells spent tokens and only then
reported "No module named 'dowhy'". The fix cannot be a hand-typed list in the
Dockerfile: a hand-typed list is exactly what drifted from the image the first
time. This script derives the list from the repository's own sources, and the
same derivation is used by:

* the r4 image build check (fails the build when any name is missing),
* the stage-0 preflight (fails the run as `environment_missing` before any
  token is spent).

What is scanned (and why each source is in scope)
-------------------------------------------------
1. `SANDBOX_MODULES` -- the modules copied into the run directory and executed
   inside the image: `analysis_helpers.py`, `plot_helpers.py`, `r_bridge.py`,
   `reader_labels.py` and the certified helper producers under `src/figures/`.
   Their top-level imports must be importable in the image by construction.
2. `TASK_TEMPLATE_SOURCES` -- the task-type prompts and template modules
   (`agent_prompts/*.yaml`, `data_registry/task_templates/*.yaml`,
   `src/task_template.py`): the task-level declaration of what the generated
   code may use.
3. `DECLARED_ANALYSIS_SOURCES` -- the methodology and task-type skill bodies
   (`skills/methodology/**/SKILL.md`, `skills/task-type/**/SKILL.md`). This is
   where the generated code's libraries are declared. Two machine-readable
   forms are read: Python import statements inside code fences, and the
   "**Primary library:** `module`" declaration of a *method* skill (a skill
   whose title carries an `(M<n>)` id, e.g. the M5 causal forest's
   `econml.dml.CausalForestDML`). The dataset layer is deliberately excluded:
   its Python examples load host-side skill resources (a `Skill` object and
   the YAML registry); that code never runs inside the sandbox.
4. `R_HELPERS` -- the `library()` calls of `r_helpers/*.R`, the R packages the
   certified psychometric helpers need in the image.

Standard-library modules and first-party modules (`src.*`, `analysis_helpers`,
`plot_helpers`, `r_bridge`, `reader_labels`, `figures`) are excluded: the first
are present in every Python image, the second are copied into the run
directory.

Output
------
`--json-out PATH` writes a deterministic JSON manifest (sorted import names,
sorted provenance, list hash). `--check` imports every derived module in the
current interpreter and exits non-zero if one is missing. `--r-check-script`
writes an Rscript that fails unless every derived R package is installed.

Usage:
    python scripts/scan_sandbox_imports.py
    python scripts/scan_sandbox_imports.py --json-out runs/phase1f_r4_imports.json
    python scripts/scan_sandbox_imports.py --check
    python scripts/scan_sandbox_imports.py --r-check-script /tmp/check_r.R
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import re
import sys
import textwrap
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path

SCHEMA = "phase1f_sandbox_imports/1"

#: Modules copied into the run directory / executed inside the image.
#: Phase 1i: src/reader_labels.py is copied flat next to plot_helpers.py (the
#: sandbox fallback in plot_helpers imports it flat, exactly like
#: analysis_helpers), so it is a scanned sandbox module and a first-party name.
SANDBOX_MODULE_GLOBS: tuple[str, ...] = (
    "src/analysis_helpers.py",
    "src/empirical_causal_designs.py",
    "src/plot_helpers.py",
    "src/r_bridge.py",
    "src/reader_labels.py",
    # Phase 1j WP4: the analysis engine is copied flat into the run directory
    # and run there (causal M1-M5 and the psychometric battery).
    "src/analysis_engine.py",
    "src/figures/**/*.py",
)

#: Task-template declarations: the task-type prompts and template modules.
TASK_TEMPLATE_GLOBS: tuple[str, ...] = (
    "agent_prompts/*.yaml",
    "data_registry/task_templates/*.yaml",
)

#: Python template modules: where the TaskTemplate subclasses live.
TASK_TEMPLATE_MODULES: tuple[str, ...] = ("src/task_template.py",)

#: Skill layers whose bodies declare the generated analysis code's imports.
DECLARED_ANALYSIS_GLOBS: tuple[str, ...] = (
    "skills/methodology/**/SKILL.md",
    "skills/task-type/**/SKILL.md",
)

#: Skill layers excluded from the declared-analysis scan, with the reason.
EXCLUDED_SKILL_LAYERS: Mapping[str, str] = {
    "skills/dataset": (
        "dataset-layer code examples load host-side skill resources (the "
        "Skill object and the YAML registry); that code is never executed in "
        "the sandbox"
    ),
    "skills/writing": "writing-layer skills do not generate analysis code",
}

#: R helper code (the certified psychometric helpers).
R_HELPER_GLOB = "r_helpers/*.R"

#: First-party module names (copied into the run dir); not pip packages.
FIRST_PARTY_MODULES: frozenset[str] = frozenset(
    {"src", "qmars", "analysis_helpers", "empirical_causal_designs", "plot_helpers", "r_bridge", "figures",
     "reader_labels", "analysis_engine", "task_template", "meta_effect_calculus", "meta_analysis_engine",
     "meta_displays", "meta_claim_cards", "meta_onboard", "meta_pdf_extractor", "tests", "scripts", "conftest"}
)

_PY_FENCE = re.compile(r"```(?:python|py)[ \t]*\n(.*?)\n[ \t]*```", re.DOTALL)
_R_LIBRARY = re.compile(r"""library\s*\(\s*["']?([A-Za-z][A-Za-z0-9._]*)["']?\s*\)""")
_METHOD_TITLE = re.compile(r"\(M\d+\)")
_PRIMARY_LIBRARY = re.compile(r"Primary library[^\n]*", re.IGNORECASE)
_BACKTICKED = re.compile(r"`([A-Za-z_][A-Za-z0-9_.]*)`")


class ScanError(RuntimeError):
    """A source the derivation depends on cannot be read or parsed."""


@dataclass(frozen=True)
class ImportManifest:
    """The derived sandbox import list, with provenance, deterministically."""

    python_modules: tuple[str, ...]
    r_packages: tuple[str, ...]
    python_provenance: dict[str, tuple[str, ...]]
    r_provenance: dict[str, tuple[str, ...]]

    @property
    def sha256(self) -> str:
        payload = json.dumps(
            {"python_modules": list(self.python_modules),
             "r_packages": list(self.r_packages)},
            sort_keys=True,
            separators=(",", ":"),
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def to_dict(self) -> dict:
        return {
            "schema": SCHEMA,
            "python_modules": list(self.python_modules),
            "r_packages": list(self.r_packages),
            "counts": {
                "python_modules": len(self.python_modules),
                "r_packages": len(self.r_packages),
            },
            "provenance": {
                "python": {k: list(v) for k, v in self.python_provenance.items()},
                "r": {k: list(v) for k, v in self.r_provenance.items()},
            },
            "sha256": self.sha256,
        }


def _stdlib_names() -> frozenset[str]:
    names = getattr(sys, "stdlib_module_names", None)
    if names is None:  # pragma: no cover - Python < 3.10
        names = set(sys.builtin_module_names)
    return frozenset(names) | {"__future__"}


def _rel(root: Path, path: Path) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def _iter_python_imports(tree: ast.AST) -> Iterable[tuple[str, int]]:
    """Every imported top-level module name and the line it is imported on."""
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield alias.name, node.lineno
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            yield node.module, node.lineno


def _iter_code_fences(text: str) -> Iterable[tuple[int, str]]:
    """(first line number, dedented code) for every Python code fence."""
    for match in _PY_FENCE.finditer(text):
        start_line = text[: match.start()].count("\n") + 2
        yield start_line, textwrap.dedent(match.group(1))


def _python_file_imports(path: Path) -> list[tuple[str, int]]:
    try:
        source = path.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(path))
    except (OSError, SyntaxError, ValueError) as exc:
        raise ScanError(f"cannot parse Python source {path}: {exc}") from exc
    return list(_iter_python_imports(tree))


def _text_imports(path: Path) -> list[tuple[str, int]]:
    """Imports from the Python code fences of a Markdown/YAML file.

    A fence that does not parse is skipped rather than fatal: skill bodies are
    documentation and may contain pseudo-code. A skipped fence is not a silent
    omission of a real import because the same skill also declares its primary
    library in prose, which *is* scanned.
    """
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ScanError(f"cannot read {path}: {exc}") from exc
    found: list[tuple[str, int]] = []
    for start_line, code in _iter_code_fences(text):
        try:
            tree = ast.parse(code)
        except (SyntaxError, ValueError):
            continue
        for module, line in _iter_python_imports(tree):
            found.append((module, start_line + line - 1))
    return found


def _primary_libraries(path: Path) -> list[tuple[str, int]]:
    """The first backticked module of each 'Primary library' statement.

    Only called for *method* skills (title carries an (M<n>) id), whose
    declared primary library the generated analysis code must import. A
    statement without a backticked module ("custom implementation") declares
    no package and yields nothing.
    """
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ScanError(f"cannot read {path}: {exc}") from exc
    found: list[tuple[str, int]] = []
    for match in _PRIMARY_LIBRARY.finditer(text):
        line = text[: match.start()].count("\n") + 1
        tokens = _BACKTICKED.findall(match.group(0))
        if tokens:
            found.append((tokens[0], line))
    return found


def _r_libraries(path: Path) -> list[tuple[str, int]]:
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ScanError(f"cannot read {path}: {exc}") from exc
    return [
        (match.group(1), text[: match.start()].count("\n") + 1)
        for match in _R_LIBRARY.finditer(text)
    ]


def _add(
    provenance: dict[str, set[str]], module: str, location: str
) -> None:
    top = module.split(".")[0]
    if not top:
        return
    if top in _stdlib_names() or top in FIRST_PARTY_MODULES:
        return
    provenance.setdefault(top, set()).add(location)


def _files(root: Path, patterns: Iterable[str]) -> list[Path]:
    found: list[Path] = []
    for pattern in patterns:
        found.extend(root.glob(pattern))
    return sorted({path for path in found if path.is_file()})


def _is_method_skill(path: Path) -> bool:
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ScanError(f"cannot read {path}: {exc}") from exc
    title = next((line for line in text.splitlines() if line.startswith("# ")), "")
    return bool(_METHOD_TITLE.search(title))


def derive(root: str | Path | None = None) -> ImportManifest:
    """Statically derive the sandbox import list for the repository at *root*."""
    repo = Path(root) if root is not None else Path(__file__).resolve().parents[1]
    if not repo.is_dir():
        raise ScanError(f"repository root does not exist: {repo}")

    python: dict[str, set[str]] = {}
    r_packages: dict[str, set[str]] = {}

    # 1. The modules executed inside the sandbox.
    for path in _files(repo, SANDBOX_MODULE_GLOBS):
        for module, line in _python_file_imports(path):
            _add(python, module, f"{_rel(repo, path)}:{line}")

    # 2. Task templates: prompts and YAML template declarations.
    for path in _files(repo, TASK_TEMPLATE_GLOBS):
        for module, line in _text_imports(path):
            _add(python, module, f"{_rel(repo, path)}:{line}")

    # 3. Task-template Python modules (host-side; stdlib-only in practice, but
    #    scanned so a new third-party import cannot be missed).
    for relative in TASK_TEMPLATE_MODULES:
        path = repo / relative
        if path.is_file():
            for module, line in _python_file_imports(path):
                _add(python, module, f"{relative}:{line}")

    # 4. Declared analysis code: the methodology and task-type skills.
    for path in _files(repo, DECLARED_ANALYSIS_GLOBS):
        for module, line in _text_imports(path):
            _add(python, module, f"{_rel(repo, path)}:{line}")
        if _is_method_skill(path):
            for module, line in _primary_libraries(path):
                _add(python, module, f"{_rel(repo, path)}:{line}")

    # 5. The R packages the certified R helpers library().
    for path in _files(repo, (R_HELPER_GLOB,)):
        for package, line in _r_libraries(path):
            r_packages.setdefault(package, set()).add(
                f"{_rel(repo, path)}:{line}"
            )

    return ImportManifest(
        python_modules=tuple(sorted(python)),
        r_packages=tuple(sorted(r_packages)),
        python_provenance={k: tuple(sorted(v)) for k, v in sorted(python.items())},
        r_provenance={k: tuple(sorted(v)) for k, v in sorted(r_packages.items())},
    )


def check_python_imports(modules: Iterable[str]) -> list[str]:
    """Import every module in the current interpreter; return the failures."""
    import importlib

    failures: list[str] = []
    for name in modules:
        try:
            importlib.import_module(name)
        except BaseException as exc:  # noqa: BLE001 - any failure is a finding
            failures.append(f"{name}: {type(exc).__name__}: {exc}")
    return failures


def imported_versions(modules: Iterable[str]) -> dict[str, str]:
    """The imported version of each module (empty when it does not import)."""
    import importlib

    versions: dict[str, str] = {}
    for name in modules:
        try:
            module = importlib.import_module(name)
        except BaseException:  # noqa: BLE001,S112 - absence is the finding elsewhere
            continue
        versions[name] = str(getattr(module, "__version__", ""))
    return versions


def r_check_script(packages: Iterable[str]) -> str:
    """An Rscript that exits non-zero unless every package is installed."""
    quoted = ", ".join(json.dumps(package) for package in packages)
    return "\n".join(
        [
            f"packages <- c({quoted})",
            "missing <- character(0)",
            "for (p in packages) {",
            "  if (!requireNamespace(p, quietly = TRUE)) missing <- c(missing, p)",
            "}",
            'if (length(missing)) {',
            '  cat("R IMPORT CHECK FAILED: missing", paste(missing, collapse = ", "), "\n")',
            "  quit(status = 1)",
            "}",
            'cat("R IMPORT CHECK OK (", length(packages), "packages)\n")',
            "",
        ]
    )


def _manifest_json(manifest: ImportManifest) -> str:
    return json.dumps(manifest.to_dict(), indent=2, sort_keys=True) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--root",
        default=None,
        help="repository root (default: the parent of this script's directory)",
    )
    parser.add_argument(
        "--json-out", default=None, help="write the deterministic manifest JSON"
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="import every derived Python module in this interpreter",
    )
    parser.add_argument(
        "--r-check-script",
        default=None,
        help="write an Rscript that fails unless every derived R package exists",
    )
    args = parser.parse_args(argv)

    try:
        manifest = derive(args.root)
    except ScanError as exc:
        print(f"SANDBOX IMPORT SCAN FAILED: {exc}", file=sys.stderr)
        return 2

    if not manifest.python_modules:
        print(
            "SANDBOX IMPORT SCAN FAILED: the derived Python import list is empty",
            file=sys.stderr,
        )
        return 2

    print(
        f"derived {len(manifest.python_modules)} Python imports and "
        f"{len(manifest.r_packages)} R packages "
        f"(sha256 {manifest.sha256})"
    )
    print("python:", ", ".join(manifest.python_modules))
    print("R:", ", ".join(manifest.r_packages))

    if args.json_out:
        out = Path(args.json_out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(_manifest_json(manifest), encoding="utf-8")
        print(f"manifest written to {out}")

    if args.check:
        failures = check_python_imports(manifest.python_modules)
        if failures:
            print("PYTHON IMPORT CHECK FAILED:", file=sys.stderr)
            for failure in failures:
                print(f"  missing: {failure}", file=sys.stderr)
            return 1
        print(f"PYTHON IMPORT CHECK OK ({len(manifest.python_modules)} modules)")
        # The resolved import versions, derived from the imported modules
        # themselves (no hand-typed version list to drift).
        for name, version in imported_versions(manifest.python_modules).items():
            print(f"  {name}=={version or 'unknown'}")

    if args.r_check_script:
        out = Path(args.r_check_script)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(r_check_script(manifest.r_packages), encoding="utf-8")
        print(f"R check script written to {out}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
