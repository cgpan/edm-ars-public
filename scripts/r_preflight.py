#!/usr/bin/env python
"""R certified-helper pre-flight: run the offline helper tests in the pinned image.

Why this exists
---------------
Phase 1d released three psychometrics papers whose central invariance analysis
never executed: "R script invariance_ladder.R error: missing value where
TRUE/FALSE needed". The bug is invisible on a developer host (R 4.5.3 /
lavaan 0.7.3 silently accepts an empty group.equal; the pinned image's lavaan
0.6.14 does not), so a test that passes on the host proves nothing about the
environment the pipeline actually runs in. This preflight therefore:

* runs inside the sandbox image by default (edm-ars-sandbox:r4: R 4.2.2,
  lavaan 0.6.14, mirt 1.40, CDM 8.2.6);
* asserts those pinned versions and prints them into its JSON record;
* records the image digest (Phase 1e section 1.4: every run_status records it);
* runs every r_helpers/tests/*.R, requiring exit status 0 AND a final
  "PREFLIGHT_RESULT: {...}" line that says passed=true (a test whose harness
  does not report is an unknown, not a pass);
* parses every r_helpers/*.R (a certified helper that no longer parses must
  never reach a run);
* exits non-zero and prints a loud "R PREFLIGHT FAILED" block on any failure.

Usage
-----
    python scripts/r_preflight.py
    python scripts/r_preflight.py --image edm-ars-sandbox:r4
    DOCKER_HOST=unix://$HOME/.colima/docker.sock python scripts/r_preflight.py
    python scripts/r_preflight.py --host --allow-version-mismatch   # dev only
    python scripts/r_preflight.py --json-out work/phase1e_r_preflight.json
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Optional

ROOT = Path(__file__).resolve().parents[1]
HELPERS_DIR = ROOT / "r_helpers"
TESTS_DIR = HELPERS_DIR / "tests"
VERSIONS_FILE = ROOT / "r_versions.json"
DEFAULT_IMAGE = "edm-ars-sandbox:r4"
EXPECTED_R = "4.2.2"
EXPECTED_PACKAGES: dict[str, str] = {
    "lavaan": "0.6.14",
    "mirt": "1.40",
    "CDM": "8.2.6",
}
RESULT_PREFIX = "PREFLIGHT_RESULT:"
CONTAINER_ROOT = "/repo"
TIMEOUT_S = 600

_VERSION_PROBE = (
    'p <- function(n) tryCatch(as.character(packageVersion(n)), '
    'error = function(e) NA_character_); '
    'cat(jsonlite::toJSON(list(r = as.character(getRversion()), '
    'lavaan = p("lavaan"), mirt = p("mirt"), CDM = p("CDM"), '
    'jsonlite = p("jsonlite")), auto_unbox = TRUE))'
)

_PARSE_CHECK = "\n".join(
    [
        f'files <- list.files("{CONTAINER_ROOT}/r_helpers", pattern = "[.]R$", full.names = TRUE)',
        "bad <- character(0)",
        "for (f in files) {",
        '  msg <- tryCatch({ parse(f); "" }, error = function(e) conditionMessage(e))',
        "  if (nzchar(msg)) bad <- c(bad, paste(basename(f), msg))",
        "}",
        'if (length(bad)) { cat(paste(bad, collapse = " | ")); quit(status = 1) }',
        'cat("PARSE_OK", length(files))',
    ]
)


class CommandResult:
    """Minimal subprocess result (the tests inject this type)."""

    def __init__(self, returncode: int, stdout: str = "", stderr: str = "") -> None:
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = stderr


def _run_command(command: list[str], timeout: int, env: Optional[dict[str, str]] = None) -> CommandResult:
    """Run one command. The only place this module touches subprocess."""
    try:
        completed = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=timeout,
            env=env or os.environ.copy(),
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return CommandResult(returncode=124, stdout="", stderr=f"{type(exc).__name__}: {exc}")
    return CommandResult(
        returncode=int(completed.returncode),
        stdout=completed.stdout or "",
        stderr=completed.stderr or "",
    )


def load_pinned_versions() -> dict[str, str]:
    """Pinned R package versions from r_versions.json (may be partial)."""
    try:
        data = json.loads(VERSIONS_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return {
        str(key): str(value)
        for key, value in data.items()
        if isinstance(value, (str, int, float))
    }


def discover_tests() -> list[Path]:
    """Every r_helpers/tests/*.R, sorted, so the run order is deterministic."""
    if not TESTS_DIR.is_dir():
        return []
    return sorted(TESTS_DIR.glob("*.R"))


def resolve_docker() -> tuple[Optional[str], Optional[str]]:
    """Return (docker_host, problem). Falls back to colima's socket.

    The pipeline host has no default docker context but runs Docker through
    colima; rather than making every caller export DOCKER_HOST, detect the
    colima socket when the default daemon is unreachable.
    """
    if shutil.which("docker") is None:
        return None, "the docker CLI is not on PATH"
    host = os.environ.get("DOCKER_HOST") or None
    probe = _run_command(["docker", "info", "--format", "{{.ServerVersion}}"], timeout=60)
    if probe.returncode == 0:
        return host, None
    colima = Path.home() / ".colima" / "docker.sock"
    if colima.exists():
        host = f"unix://{colima}"
        env = os.environ.copy()
        env["DOCKER_HOST"] = host
        probe = _run_command(["docker", "info", "--format", "{{.ServerVersion}}"], timeout=60, env=env)
        if probe.returncode == 0:
            return host, None
    return None, "the docker daemon is not reachable (start colima or set DOCKER_HOST)"


def image_digest(image: str, docker_host: Optional[str]) -> Optional[str]:
    env = os.environ.copy()
    if docker_host:
        env["DOCKER_HOST"] = docker_host
    result = _run_command(
        ["docker", "image", "inspect", "--format", "{{.Id}}", image],
        timeout=60,
        env=env,
    )
    if result.returncode != 0:
        return None
    digest = result.stdout.strip()
    return digest or None


def _mode_command(mode: str, image: Optional[str], script_args: list[str]) -> list[str]:
    """Build the R invocation for the chosen environment."""
    if mode == "host":
        return ["Rscript", "--vanilla", *script_args]
    if not image:
        raise ValueError("image mode needs an image name")
    return [
        "docker",
        "run",
        "--rm",
        "--entrypoint",
        "Rscript",
        "-v",
        f"{ROOT}:{CONTAINER_ROOT}:ro",
        "-e",
        f"EDM_ARS_R_HELPERS={CONTAINER_ROOT}/r_helpers",
        image,
        "--vanilla",
        *script_args,
    ]


def _container_path(path: Path) -> str:
    """Map a path under the repo to its read-only mount location."""
    try:
        relative = path.resolve().relative_to(ROOT)
    except ValueError:
        return str(path)
    return f"{CONTAINER_ROOT}/{relative.as_posix()}"


def _command_env(mode: str, docker_host: Optional[str]) -> dict[str, str]:
    env = os.environ.copy()
    if mode == "docker" and docker_host:
        env["DOCKER_HOST"] = docker_host
    return env


def probe_versions(
    mode: str,
    image: Optional[str],
    docker_host: Optional[str],
    timeout: int = 120,
) -> dict[str, Any]:
    """Ask the R environment for its version and the pinned package versions."""
    script = _VERSION_PROBE
    command = _mode_command(mode, image, ["-e", script])
    result = _run_command(command, timeout=timeout, env=_command_env(mode, docker_host))
    parsed: dict[str, Any] = {}
    text = (result.stdout or "").strip()
    if text:
        try:
            parsed = json.loads(text[text.find("{"): text.rfind("}") + 1])
        except ValueError:
            parsed = {}
    return {
        "ok": result.returncode == 0 and bool(parsed),
        "returncode": result.returncode,
        "versions": parsed,
        "stderr_tail": (result.stderr or "")[-2000:],
        "stdout_tail": text[-2000:],
    }


def _actual_version(actual: dict[str, Any], name: str) -> str:
    """Version of *name* in the probe record (R is reported under the key 'r')."""
    key = "r" if name == "R" else name
    return str(actual.get(key) or "")


def version_problems(actual: dict[str, Any]) -> list[str]:
    """Every pinned R/package version that does not match the record."""
    problems: list[str] = []
    r_version = _actual_version(actual, "R")
    if r_version != EXPECTED_R:
        problems.append(f"R is {r_version or 'unknown'}, expected {EXPECTED_R}")
    expected_packages = dict(EXPECTED_PACKAGES)
    expected_packages.update(
        {k: v for k, v in load_pinned_versions().items() if k in EXPECTED_PACKAGES}
    )
    for name, expected in sorted(expected_packages.items()):
        found = _actual_version(actual, name) or "missing"
        if found != expected:
            problems.append(f"{name} is {found}, expected {expected}")
    return problems


def static_parse_check(
    mode: str,
    image: Optional[str],
    docker_host: Optional[str],
    timeout: int = 120,
) -> dict[str, Any]:
    """Parse every certified R helper (a helper that cannot parse must not run)."""
    command = _mode_command(mode, image, ["-e", _PARSE_CHECK])
    result = _run_command(command, timeout=timeout, env=_command_env(mode, docker_host))
    passed = result.returncode == 0 and "PARSE_OK" in (result.stdout or "")
    return {
        "passed": passed,
        "returncode": result.returncode,
        "stdout_tail": (result.stdout or "")[-4000:],
        "stderr_tail": (result.stderr or "")[-2000:],
    }


def parse_result_line(stdout: str) -> tuple[Optional[dict[str, Any]], Optional[str]]:
    """Read the PREFLIGHT_RESULT JSON line. Missing/garbled is a failure."""
    for line in reversed((stdout or "").splitlines()):
        stripped = line.strip()
        if not stripped.startswith(RESULT_PREFIX):
            continue
        payload = stripped[len(RESULT_PREFIX):].strip()
        try:
            parsed = json.loads(payload)
        except ValueError as exc:
            return None, f"PREFLIGHT_RESULT line is not valid JSON ({exc})"
        if not isinstance(parsed, dict):
            return None, "PREFLIGHT_RESULT is not a JSON object"
        return parsed, None
    return None, "no PREFLIGHT_RESULT line in the test output"


def run_test(
    test_path: Path,
    mode: str,
    image: Optional[str],
    docker_host: Optional[str],
    timeout: int = TIMEOUT_S,
) -> dict[str, Any]:
    """Run one synthetic helper test and interpret its contract."""
    if mode == "docker":
        script = _container_path(test_path)
    else:
        script = str(test_path)
    command = _mode_command(mode, image, [script])
    started = time.time()
    result = _run_command(command, timeout=timeout, env=_command_env(mode, docker_host))
    duration = round(time.time() - started, 3)
    reported, report_error = parse_result_line(result.stdout or "")
    failures: list[str] = []
    if result.returncode != 0:
        failures.append(f"exit status {result.returncode}")
    if report_error:
        failures.append(report_error)
    elif not reported.get("passed"):
        failures.append("test reported passed=false")
        failures.extend(str(item) for item in (reported.get("failures") or []))
    return {
        "name": test_path.stem,
        "script": str(test_path),
        "passed": not failures,
        "duration_s": duration,
        "assertions": (reported or {}).get("assertions"),
        "reported_failures": (reported or {}).get("failures") or [],
        "failures": failures,
        "stdout_tail": (result.stdout or "")[-6000:],
        "stderr_tail": (result.stderr or "")[-4000:],
    }


def _resolve_image(explicit: Optional[str]) -> str:
    if explicit:
        return explicit
    env_image = os.environ.get("EDM_ARS_R_IMAGE")
    if env_image:
        return env_image
    try:
        import yaml  # type: ignore[import-not-found]

        with open(ROOT / "config.yaml", encoding="utf-8") as handle:
            config = yaml.safe_load(handle) or {}
        configured = (config.get("sandbox") or {}).get("image")
        if configured:
            return str(configured)
    except Exception:  # noqa: BLE001 - config is optional for this script
        # yaml may be absent or config.yaml unreadable; the documented fallback
        # image is the correct behaviour, not an error.
        pass
    return DEFAULT_IMAGE


def build_record(args: argparse.Namespace) -> dict[str, Any]:
    """Run the whole pre-flight and return the JSON record."""
    record: dict[str, Any] = {
        "schema": "phase1e_r_preflight/1",
        "mode": "host" if args.host else "docker",
        "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "expected": {"R": EXPECTED_R, **EXPECTED_PACKAGES},
        "failures": [],
        "tests": [],
        "ok": False,
    }
    docker_host: Optional[str] = None
    image: Optional[str] = None
    if args.host:
        if shutil.which("Rscript") is None:
            record["failures"].append("--host was requested but Rscript is not on PATH")
            return record
    else:
        docker_host, problem = resolve_docker()
        image = _resolve_image(args.image)
        record["image"] = image
        record["docker_host"] = docker_host
        if problem:
            record["failures"].append(problem)
            return record
        record["image_digest"] = image_digest(image, docker_host)
        if record.get("image_digest") is None:
            record["failures"].append(
                f"the docker image {image!r} is not available (build it before the evaluation)"
            )
            return record

    tests = discover_tests()
    if not tests:
        record["failures"].append(f"no R helper tests found under {TESTS_DIR}")
        return record
    if args.tests:
        wanted = {name.lower() for name in args.tests}
        tests = [path for path in tests if path.stem.lower() in wanted]
        if not tests:
            record["failures"].append(f"no test matches --tests {args.tests!r}")
            return record
    record["tests_expected"] = [path.stem for path in tests]

    probe = probe_versions(record["mode"], image, docker_host, timeout=args.timeout)
    record["actual"] = probe.get("versions") or {}
    record["version_check"] = {
        "probed": bool(probe.get("ok")),
        "problems": version_problems(record["actual"]) if probe.get("ok") else [],
        "stdout_tail": probe.get("stdout_tail"),
        "stderr_tail": probe.get("stderr_tail"),
    }
    if not probe.get("ok"):
        record["failures"].append("could not read R/package versions from the environment")
    elif record["version_check"]["problems"] and not (
        args.allow_version_mismatch and record["mode"] == "host"
    ):
        record["failures"].extend(record["version_check"]["problems"])

    parse = static_parse_check(record["mode"], image, docker_host, timeout=args.timeout)
    record["static_parse"] = parse
    if not parse["passed"]:
        record["failures"].append("one or more r_helpers/*.R files do not parse")

    for test_path in tests:
        result = run_test(test_path, record["mode"], image, docker_host, timeout=args.timeout)
        record["tests"].append(result)
        if not result["passed"]:
            detail = "; ".join(result["failures"]) or "failed"
            record["failures"].append(f"{result['name']}: {detail}")

    record["ok"] = not record["failures"]
    record["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    return record


def _print_summary(record: dict[str, Any]) -> None:
    mode = record.get("mode")
    where = record.get("image") or "host R"
    print(f"R preflight: {mode} ({where})")
    if record.get("image_digest"):
        print(f"  image digest: {record['image_digest']}")
    expected = record.get("expected") or {}
    actual = record.get("actual") or {}
    for name in ["R", *sorted(k for k in expected if k != "R")]:
        found = _actual_version(actual, name) or "unknown"
        print(f"  {name}: expected {expected.get(name)}, found {found}")
    parse = record.get("static_parse") or {}
    print(f"  static parse of r_helpers/*.R: {'ok' if parse.get('passed') else 'FAILED'}")
    for test in record.get("tests") or []:
        status = "PASS" if test.get("passed") else "FAIL"
        print(
            f"  [{status}] {test['name']} "
            f"({test.get('assertions')} assertions, {test.get('duration_s')}s)"
        )
    if record.get("ok"):
        print("R PREFLIGHT OK")
        return
    print(file=sys.stderr)
    print("=" * 72, file=sys.stderr)
    print("R PREFLIGHT FAILED", file=sys.stderr)
    for failure in record.get("failures") or []:
        print(f"  - {failure}", file=sys.stderr)
    for test in record.get("tests") or []:
        if test.get("passed"):
            continue
        print(f"\n--- {test['name']} stdout (tail) ---", file=sys.stderr)
        print((test.get("stdout_tail") or "").strip()[-3000:], file=sys.stderr)
        if test.get("stderr_tail"):
            print(f"--- {test['name']} stderr (tail) ---", file=sys.stderr)
            print((test.get("stderr_tail") or "").strip()[-2000:], file=sys.stderr)
    print("=" * 72, file=sys.stderr)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", default=None,
                        help=f"docker image to run the tests in (default: config sandbox image, else {DEFAULT_IMAGE})")
    parser.add_argument("--host", action="store_true",
                        help="run on the host Rscript instead of docker (development only)")
    parser.add_argument("--allow-version-mismatch", action="store_true",
                        help="with --host, do not fail on a non-pinned R/package version")
    parser.add_argument("--tests", nargs="*", default=None,
                        help="only run tests with these file stems (e.g. invariance_synthetic)")
    parser.add_argument("--timeout", type=int, default=TIMEOUT_S,
                        help="per-command timeout in seconds")
    parser.add_argument("--json-out", default=None,
                        help="write the full JSON record to this path")
    parser.add_argument("--quiet", action="store_true", help="only print failures")
    return parser


def main(argv: Optional[list[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    record = build_record(args)
    if args.json_out:
        try:
            out_path = Path(args.json_out)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
        except OSError as exc:
            print(f"warning: could not write --json-out: {exc}", file=sys.stderr)
    if not args.quiet or not record.get("ok"):
        _print_summary(record)
    return 0 if record.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
