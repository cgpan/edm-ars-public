"""Sandboxed code execution for EDM-ARS.

Provides two executor implementations:
- SubprocessExecutor: bare subprocess.run() (fast, no isolation)
- DockerSandbox: Docker-container-based execution (isolated, resource-limited)

Use create_executor(config) to get the appropriate executor based on config.yaml.
"""
from __future__ import annotations

import os
import re
import pathlib
import subprocess
import sys
import warnings
from typing import TYPE_CHECKING, Any, Optional

try:
    import docker  # type: ignore[import-not-found]
    import docker.errors  # type: ignore[import-not-found]
    import requests.exceptions  # type: ignore[import-not-found]
    _DOCKER_AVAILABLE = True
except ImportError:
    _DOCKER_AVAILABLE = False
    docker = None  # type: ignore[assignment]



#: Constructs that fail on at least one supported host, mapped to what to
#: do instead. Each entry earned its place by breaking a real run.
UNPORTABLE_CONSTRUCTS: dict[str, str] = {
    "signal.SIGALRM": (
        "signal.SIGALRM is Unix-only and raises AttributeError on Windows. "
        "The executor already enforces a hard timeout, so generated code "
        "must not set its own."
    ),
    "signal.alarm": (
        "signal.alarm is Unix-only. The executor already enforces a hard "
        "timeout; remove the in-code timeout entirely."
    ),
    "signal.setitimer": (
        "signal.setitimer is Unix-only. The executor enforces the timeout."
    ),
    "os.fork": (
        "os.fork is unavailable on Windows. Use joblib or "
        "concurrent.futures if parallelism is genuinely needed."
    ),
    "resource.setrlimit": (
        "the resource module is Unix-only. Memory limits are enforced by "
        "the sandbox, not by generated code."
    ),
}


#: Patterns that run without error but do something other than what the
#: surrounding code claims. Unlike UNPORTABLE_CONSTRUCTS these do not
#: crash -- that is exactly why they need a machine to catch them.
SILENT_MISBEHAVIOUR = [
    (
        # IterativeImputer models each feature from the OTHERS. Given one
        # column there are no others, so it degenerates to the column
        # mean -- while the surrounding code records the method as
        # "IterativeImputer" and the manuscript repeats it. Five papers
        # named a multivariate imputer and performed mean-fill on
        # variables missing 28-36%.
        re.compile(
            r"IterativeImputer\([^)]*\)[\s\S]{0,400}?\.fit_transform\(\s*"
            r"[A-Za-z_][A-Za-z0-9_]*\s*\[\s*\[\s*[A-Za-z_'\"]"
        ),
        "IterativeImputer appears to be fitted on a single-column "
        "selection (df[[col]]). With one column it has no other features "
        "to model from and silently degenerates to MEAN imputation, while "
        "the recorded imputation_method still says IterativeImputer. Fit "
        "it once on the full numeric predictor block (training rows only), "
        "or record the method that actually ran.",
    ),
]


#: BLAS/OpenMP thread-pool controls, read once at import time by the numeric
#: backends. Setting them after numpy is imported is a no-op, which is why
#: they are injected into the CHILD process environment rather than set here.
BLAS_THREAD_VARS = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
)

#: Threads per worker process. 2 is deliberate, not tuned: the generated
#: analysis code fits models with n_jobs=-1, so scikit-learn already spawns
#: one worker per core. Leaving the inner pools uncapped means each of those
#: workers spawns its own core-count of BLAS threads on top.
DEFAULT_INNER_THREADS = 2

#: The Dockerfile that produces each sandbox image tag. A rebuild from the
#: project-root Dockerfile would silently produce a prediction-only image with
#: no R and no causal stack (Phase 1e's clean r3 rebuild lost dowhy/econml that
#: way); the tag therefore selects the file that really builds it.
SANDBOX_DOCKERFILES: dict[str, str] = {
    "edm-ars-sandbox:r3": "Dockerfile.sandbox_r3",
    "edm-ars-sandbox:r4": "Dockerfile.sandbox_r4",
}


def sandbox_dockerfile(image: str) -> str:
    """The project-root Dockerfile that produces *image*."""
    return SANDBOX_DOCKERFILES.get(str(image), "Dockerfile")


def blas_thread_env(base: dict[str, str] | None = None) -> dict[str, str]:
    """Cap the inner BLAS/OpenMP pools for generated analysis code.

    Observed on a 28-core Windows host: the generated script fits with
    n_jobs=-1, scikit-learn spawns one worker per core, and each worker's
    BLAS spawns its own threads inside that. 32 processes contended for 28
    cores and the battery ran SLOWER than a capped run -- so the analysis
    stage hit its execution timeout and burned all three retries, 21
    minutes apart, without ever being genuinely compute-bound.

    Capping the inner pools leaves n_jobs=-1 parallelising ACROSS models,
    which is the level that actually helps, and stops the nesting.

    This also matters under Docker: nano_cpus caps the container's CPU
    quota, but scikit-learn still reads the host core count and sizes its
    pool from that, so it oversubscribes inside the quota.

    An operator who has already set any of these vars keeps their value.
    """
    env = dict(base if base is not None else os.environ)
    threads = os.environ.get("EDMARS_INNER_THREADS", str(DEFAULT_INNER_THREADS))
    for var in BLAS_THREAD_VARS:
        env.setdefault(var, threads)
    return env


def check_silent_misbehaviour(code: str) -> list[str]:
    """Return a message for each pattern that misreports what it does.

    Separate from portability because the failure mode is the opposite:
    these run cleanly and produce plausible output. Nothing downstream
    can notice, which is why the check has to happen before execution.
    """
    return [msg for pattern, msg in SILENT_MISBEHAVIOUR if pattern.search(code)]


def check_portability(code: str) -> list[str]:
    """Return a message for every unportable construct found in *code*.

    Empty list means nothing known-unportable was found. This is a
    substring scan, not a parse: the point is to catch the handful of
    idioms that have actually broken runs, cheaply, before execution.
    """
    findings: list[str] = []
    for construct, guidance in UNPORTABLE_CONSTRUCTS.items():
        if construct in code:
            findings.append(f"{construct}: {guidance}")
    return findings


#: Environment override for the host fallback. The test suite and CI have no
#: Docker daemon and exercise the fallback path deliberately; a real run should
#: not be able to turn it on by accident, which is why the config key is the
#: primary switch and this is documented as a harness hook.
HOST_FALLBACK_ENV = "EDM_ARS_ALLOW_HOST_FALLBACK"


class SandboxUnavailableError(RuntimeError):
    """The sandbox was requested, could not be reached, and fallback is off."""


def host_fallback_allowed(sandbox_cfg: dict[str, Any]) -> bool:
    """Is running generated code on the host explicitly permitted?

    Audit ground rule (brief section 4): "Today, if Docker is unreachable, the
    code silently falls back to running on the host with only a warning. Make
    that fallback an explicit opt-in." The default is therefore NO: a run whose
    sandbox is unavailable stops and says so, rather than executing a model's
    code unsandboxed on the operator's machine.
    """
    if sandbox_cfg.get("allow_host_fallback") is True:
        return True
    return os.environ.get(HOST_FALLBACK_ENV, "").strip() in ("1", "true", "yes")


def _fallback_or_raise(
    sandbox_cfg: dict[str, Any],
    reason: str,
    *,
    exc: Exception | None = None,
) -> SubprocessExecutor:
    """Return a host executor, or refuse loudly. Never both."""
    if not host_fallback_allowed(sandbox_cfg):
        raise SandboxUnavailableError(
            reason
            + ". Generated analysis code was NOT run: executing it on the host "
            "is an explicit opt-in (sandbox.allow_host_fallback: true) and it "
            "is off. Start Docker, or opt in deliberately."
        )
    warnings.warn(reason + ". Falling back to subprocess (opted in).",
                  RuntimeWarning, stacklevel=3)
    return SubprocessExecutor()


def execution_result(
    stdout: str = "",
    stderr: str = "",
    returncode: int = -1,
    *,
    exit_code: Optional[int] = None,
    oom_killed: bool = False,
    timed_out: bool = False,
    signal: Optional[int] = None,
) -> dict[str, Any]:
    """The executor result contract (I32).

    stderr alone cannot say why a process died: an OOM kill leaves an empty
    stderr, and a container's exit code is not a traceback. Every executor
    returns the structured facts here so the DataEngineer can record them in
    engineering_failures.json and the taxonomy can classify them.

    Keys: stdout, stderr, returncode, exit_code, oom_killed, timed_out, signal.
    """
    resolved_exit = returncode if exit_code is None else exit_code
    resolved_signal = signal
    if resolved_signal is None and isinstance(returncode, int) and returncode < 0:
        resolved_signal = -returncode
    return {
        "stdout": stdout,
        "stderr": stderr,
        "returncode": returncode,
        "exit_code": resolved_exit,
        "oom_killed": bool(oom_killed),
        "timed_out": bool(timed_out),
        "signal": resolved_signal,
    }


class SubprocessExecutor:
    """Execute LLM-generated code via bare subprocess.run().

    Mirrors the interface of DockerSandbox.run() so the two are interchangeable.
    """

    def run(
        self,
        code: str,
        output_dir: str,
        raw_data_path: str | None = None,
        timeout_s: int = 300,
    ) -> dict[str, Any]:
        """Run *code* as a Python -c invocation in *output_dir*.

        Parameters
        ----------
        code:
            Python source string to execute.
        output_dir:
            Working directory for the subprocess (files written here).
        raw_data_path:
            Ignored by SubprocessExecutor (path is embedded in the code by the
            agent). Accepted for interface parity with DockerSandbox.
        timeout_s:
            Hard timeout in seconds; returns returncode -1 on expiry.

        Returns
        -------
        dict with keys: stdout, stderr, returncode, exit_code, oom_killed,
        timed_out, signal (see execution_result) -- I32: stderr alone cannot
        say why a process died.
        """
        # Write code to a temp file instead of passing via -c to avoid
        # Windows command-line length limit (WinError 206, ~32k char cap).
        problems = check_portability(code)
        if problems:
            # Fail loudly and early rather than letting each model raise
            # AttributeError separately into results.errors, where the
            # Analyst files them away and the pipeline writes a paper
            # about an analysis that never ran.
            detail = "; ".join(problems)
            return {
                "stdout": "",
                "stderr": (
                    "PORTABILITY CHECK FAILED before execution. "
                    f"{detail} Rewrite the code without it and retry."
                ),
                "returncode": 2,
                "exit_code": 2,
                "oom_killed": False,
                "timed_out": False,
                "signal": None,
            }

        misbehaviour = check_silent_misbehaviour(code)
        if misbehaviour:
            # Blocked rather than warned. This code runs cleanly and
            # produces plausible output while doing something other than
            # what it records, so letting it proceed means a manuscript
            # that misstates its own methods -- and nothing downstream can
            # tell. The stage has a retry path; a clear message there is
            # cheaper than a wrong paper.
            detail = " ".join(misbehaviour)
            return {
                "stdout": "",
                "stderr": (
                    "SILENT-MISBEHAVIOUR CHECK FAILED before execution. "
                    f"{detail}"
                ),
                "returncode": 3,
                "exit_code": 3,
                "oom_killed": False,
                "timed_out": False,
                "signal": None,
            }

        script_path = os.path.join(output_dir, "_generated_script.py")
        try:
            with open(script_path, "w", encoding="utf-8") as fh:
                fh.write(code)
            # sys.executable, not the literal "python": a bare "python" does
            # not exist on most macOS and Linux hosts (only "python3" does),
            # so every host-fallback execution died with FileNotFoundError --
            # nine tests in this repository's own suite failed on it, and a
            # live run would have lost its analysis the same way. The
            # interpreter running the pipeline is the one that has the
            # dependencies installed, which is what this path is for.
            result = subprocess.run(
                [sys.executable, script_path],
                capture_output=True,
                text=True,
                timeout=timeout_s,
                cwd=output_dir,
                env=blas_thread_env(),
            )
            return execution_result(
                result.stdout, result.stderr, result.returncode
            )
        except subprocess.TimeoutExpired:
            return execution_result(
                "", f"Timeout after {timeout_s}s", -1, timed_out=True
            )
        finally:
            if os.path.exists(script_path):
                os.remove(script_path)


class DockerSandbox:
    """Execute LLM-generated code inside a Docker container.

    The container runs as a non-root ``sandbox`` user with no network access,
    capped memory and CPU, and ephemeral filesystem state (only the bind-mounted
    volumes persist).

    Volume mounts
    -------------
    * output_dir  → /workspace  (read-write)
    * dirname(raw_data_path)  → /data/raw  (read-only)

    Environment variables injected
    --------------------------------
    * OUTPUT_DIR=/workspace
    * RAW_DATA_PATH=/data/raw/{filename} -- only when the caller supplies a
      raw path. The DataEngineer supplies none (I32): its generated code must
      read the deterministic extract, never the raw CSV.
    """

    def __init__(
        self,
        image: str = "edm-ars-sandbox:latest",
        memory_limit: str = "4g",
        cpu_count: int = 2,
        network_disabled: bool = True,
        auto_build: bool = True,
    ) -> None:
        self.image = image
        self.memory_limit = memory_limit
        self.cpu_count = cpu_count
        self.network_disabled = network_disabled
        self.auto_build = auto_build
        #: Set by create_executor from sandbox.allow_host_fallback.
        #: Default False: a sandbox that fails mid-run must not silently
        #: execute the model's code on the operator's host.
        self.allow_host_fallback: bool = False
        self._client: Any = None  # lazy-initialised on first run()

    def _fallback(self, reason: str) -> "SubprocessExecutor":
        """The host executor, or a refusal. Never a silent switch."""
        if not getattr(self, "allow_host_fallback", False) and not host_fallback_allowed({}):
            raise SandboxUnavailableError(
                reason
                + ". Generated analysis code was NOT run: host execution is an "
                "explicit opt-in (sandbox.allow_host_fallback: true)."
            )
        warnings.warn(reason + ". Falling back to subprocess (opted in).",
                      RuntimeWarning, stacklevel=2)
        return SubprocessExecutor()

    def _get_client(self) -> Any:
        """Return (and cache) a docker.DockerClient."""
        if self._client is None:
            if not _DOCKER_AVAILABLE:
                raise RuntimeError("docker Python SDK is not installed")
            self._client = docker.from_env()
        return self._client

    def _build_image(self) -> None:
        """Build the sandbox image from the Dockerfile that defines it.

        Building every tag from the project-root Dockerfile is wrong for the
        rN tags: that file has no R and no causal stack. The tag selects its
        Dockerfile (see SANDBOX_DOCKERFILES).
        """
        project_root = str(pathlib.Path(__file__).parent.parent)
        client = self._get_client()
        dockerfile = sandbox_dockerfile(self.image)
        print(
            f"[DockerSandbox] Building image {self.image} from "
            f"{project_root} ({dockerfile}) ..."
        )
        build_kwargs: dict[str, Any] = {"path": project_root, "tag": self.image, "rm": True}
        if dockerfile != "Dockerfile":
            build_kwargs["dockerfile"] = dockerfile
        client.images.build(**build_kwargs)
        print(f"[DockerSandbox] Image {self.image} built successfully.")

    def run(
        self,
        code: str,
        output_dir: str,
        raw_data_path: str | None = None,
        timeout_s: int = 300,
    ) -> dict[str, Any]:
        """Execute *code* inside a Docker container.

        Falls back to SubprocessExecutor on:
        - docker.errors.ImageNotFound (and auto-build fails)
        - Any docker.errors.DockerException

        Parameters
        ----------
        code:
            Python source string passed to ``python -c <code>``.
        output_dir:
            Host path mounted at /workspace inside the container (rw).
        raw_data_path:
            Optional host path to the raw data file. Its parent directory is
            mounted read-only at /data/raw. Injects RAW_DATA_PATH env var.
        timeout_s:
            Seconds to wait for the container to finish before killing it.

        Returns
        -------
        dict with keys: stdout, stderr, returncode, exit_code, oom_killed,
        timed_out, signal (see execution_result) -- I32: stderr alone cannot
        say why a process died.
        """
        try:
            client = self._get_client()
        except Exception as exc:
            return self._fallback(
                f"DockerSandbox: cannot connect to Docker daemon ({exc})"
            ).run(
                code=code, output_dir=output_dir,
                raw_data_path=raw_data_path, timeout_s=timeout_s,
            )

        # Build volume-mount dict
        output_abs = os.path.abspath(output_dir)
        output_parent = os.path.dirname(output_abs)
        # Phase 1b: the SAME directories at their host paths as well as at
        # /workspace and /data/raw. Generated code is written against the
        # paths the agent was shown, and those are host paths; without this a
        # container run died at read_csv("<host>/data/raw/...") and aborted
        # with "data_report.json was not written". Only the output tree and
        # the raw-data tree are mounted -- never the repository root, which
        # holds .env.
        volumes: dict[str, dict[str, str]] = {
            output_abs: {"bind": "/workspace", "mode": "rw"},
            output_parent: {"bind": output_parent, "mode": "rw"},
        }
        # blas_thread_env with an explicit base: the container gets only
        # OUTPUT_DIR plus the thread caps, never a copy of the host env.
        #
        # Phase 1e: the container runs as the host uid, so the image user's
        # HOME (/home/sandbox) is not writable; matplotlib then tries to make
        # /.config, prints a permission warning and (on a read-only mount) can
        # fail to save a figure. Give the container a writable HOME and
        # MPLCONFIGDIR; both are evaluated per container, so nothing persists.
        environment: dict[str, str] = blas_thread_env(
            {
                "OUTPUT_DIR": "/workspace",
                "HOME": "/tmp",
                "MPLCONFIGDIR": "/tmp/mplconfig",
            }
        )

        # §2.3: the certified R helpers must exist at a path the copied
        # r_bridge can find. The container's cwd is /workspace (the output
        # dir), so an upward walk never reaches the repository; mount the
        # helpers read-only at /r_helpers and point the bridge at them.
        helpers = pathlib.Path(__file__).resolve().parent.parent / "r_helpers"
        if helpers.is_dir():
            volumes[str(helpers)] = {"bind": "/r_helpers", "mode": "ro"}
            environment["EDM_ARS_R_HELPERS"] = "/r_helpers"

        if raw_data_path is not None:
            raw_data_abs = os.path.abspath(raw_data_path)
            # The public data files are symlinks into a shared cache, and a
            # symlink whose target is not mounted dangles inside the
            # container ("data exists False" with the file plainly on disk).
            # Resolve first, then mount every directory either path needs.
            raw_real = os.path.realpath(raw_data_abs)
            raw_data_dir = os.path.dirname(raw_real)
            raw_filename = os.path.basename(raw_real)
            volumes[raw_data_dir] = {"bind": "/data/raw", "mode": "ro"}
            for directory in (
                os.path.dirname(raw_data_abs),
                os.path.dirname(os.path.dirname(raw_real)),
            ):
                if directory and directory not in volumes:
                    volumes[directory] = {"bind": directory, "mode": "ro"}
            environment["RAW_DATA_PATH"] = f"/data/raw/{raw_filename}"
            environment["RAW_DATA_PATH_HOST"] = raw_data_abs

        # nano_cpus: Docker API takes CPU quota as integer nanoseconds per second
        nano_cpus = int(self.cpu_count * 1e9)

        container: Any = None
        try:
            container = client.containers.create(
                self.image,
                # A LIST, not a string: docker-py shlex-splits a string
                # command, so a multi-line program arrived at "python -c" as
                # its first word ("import") and died with a SyntaxError. The
                # image's ENTRYPOINT is ["python", "-c"], so the list is one
                # argument: the whole program.
                command=[code],
                volumes=volumes,
                environment=environment,
                mem_limit=self.memory_limit,
                nano_cpus=nano_cpus,
                network_disabled=self.network_disabled,
                working_dir="/workspace",
                # The host's uid/gid, not the image's "sandbox" user: the
                # mounted output directory is owned by the operator, and a
                # container running as a different uid writes nothing and
                # exits 0 -- the pipeline then reports "no output files were
                # produced" with an empty error, which is what happened to the
                # first three Docker runs.
                user=f"{os.getuid()}:{os.getgid()}",
            )
            container.start()

            try:
                exit_result = container.wait(timeout=timeout_s)
                returncode: int = exit_result.get("StatusCode", -1)
            except Exception:
                # Covers requests.exceptions.ReadTimeout and docker APIError
                try:
                    container.kill()
                except Exception:
                    pass
                return execution_result(
                    "", f"Timeout after {timeout_s}s", -1, timed_out=True
                )

            stdout_bytes: bytes = container.logs(stdout=True, stderr=False)
            stderr_bytes: bytes = container.logs(stdout=False, stderr=True)
            # I32: Docker knows what an empty stderr cannot say. The container
            # state carries the real exit code and the OOMKilled flag; record
            # both in the result so engineering_failures.json can report them.
            state: dict[str, Any] = {}
            try:
                container.reload()
                state = (getattr(container, "attrs", {}) or {}).get("State") or {}
            except Exception:  # noqa: BLE001 - container may already be gone
                state = {}
            oom_killed = bool(state.get("OOMKilled"))
            container_exit = state.get("ExitCode", returncode)
            try:
                container_exit = int(container_exit)
            except (TypeError, ValueError):
                container_exit = returncode
            return execution_result(
                stdout_bytes.decode("utf-8", errors="replace"),
                stderr_bytes.decode("utf-8", errors="replace"),
                returncode,
                exit_code=container_exit,
                oom_killed=oom_killed,
            )

        except Exception as exc:
            # Catch docker.errors.ImageNotFound and docker.errors.DockerException.
            # We avoid referencing docker.errors.* directly so that this code remains
            # safe even when the docker SDK is partially mocked in tests.
            exc_type_name = type(exc).__name__
            if exc_type_name == "ImageNotFound":
                if self.auto_build:
                    try:
                        self._build_image()
                        # Retry once after building
                        return self.run(
                            code=code, output_dir=output_dir,
                            raw_data_path=raw_data_path, timeout_s=timeout_s,
                        )
                    except Exception as build_exc:
                        return self._fallback(
                            f"DockerSandbox: image build failed ({build_exc})"
                        ).run(
                            code=code, output_dir=output_dir,
                            raw_data_path=raw_data_path, timeout_s=timeout_s,
                        )
                return self._fallback(
                    f"DockerSandbox: image {self.image!r} not found and "
                    f"auto_build=False"
                ).run(
                    code=code, output_dir=output_dir,
                    raw_data_path=raw_data_path, timeout_s=timeout_s,
                )
            elif _DOCKER_AVAILABLE and isinstance(exc, docker.errors.DockerException):
                return self._fallback(
                    f"DockerSandbox: DockerException ({exc})"
                ).run(
                    code=code, output_dir=output_dir,
                    raw_data_path=raw_data_path, timeout_s=timeout_s,
                )
            else:
                # Re-raise unexpected exceptions
                raise

        finally:
            if container is not None:
                try:
                    container.remove(force=True)
                except Exception:
                    pass


def run_captured(cmd: list[str], cwd: str | None, timeout_s: int) -> dict[str, Any]:
    """Run a command, capturing its output as text even when it is not UTF-8.

    pdflatex and biber emit 8-bit bytes -- 0xbb in run_20261031_203534 -- and
    strict decoding turned a SUCCESSFUL compile into 'WRITING failed' after
    paper.pdf had already been written (900,895 bytes). A compiler's own
    chatter must never decide whether a manuscript exists.

    Extracted from compile_latex so the behaviour can be tested without TeX.
    """
    try:
        proc = subprocess.run(
            cmd,
            cwd=cwd,
            capture_output=True,
            text=True,
            errors="replace",
            timeout=timeout_s,
        )
    except FileNotFoundError:
        return {
            "cmd": " ".join(cmd),
            "returncode": -1,
            "stdout": "",
            "stderr": f"{cmd[0]!r} not found - is it installed and on PATH?",
        }
    except subprocess.TimeoutExpired:
        return {
            "cmd": " ".join(cmd),
            "returncode": -2,
            "stdout": "",
            "stderr": f"Timed out after {timeout_s}s",
        }
    return {
        "cmd": " ".join(cmd),
        "returncode": proc.returncode,
        "stdout": proc.stdout[-2000:] if proc.stdout else "",
        "stderr": proc.stderr[-2000:] if proc.stderr else "",
    }

def compile_latex(output_dir: str, tex_file: str = "paper.tex", timeout_s: int = 120) -> dict[str, Any]:
    """Run the full pdflatex → bibtex → pdflatex → pdflatex compilation sequence.

    Args:
        output_dir: Directory containing the .tex and .bib files (used as cwd).
        tex_file:   Name of the main .tex file (no path prefix).
        timeout_s:  Timeout per individual command in seconds.

    Returns:
        dict with keys:
          ``success`` (bool), ``steps`` (list of step result dicts with
          ``cmd``, ``returncode``, ``stdout``, ``stderr``).
    """
    base = tex_file.replace(".tex", "")
    steps_results: list[dict[str, Any]] = []

    def _run(cmd: list[str]) -> dict[str, Any]:
        """Delegate to run_captured: one decoding policy for every tool."""
        return run_captured(cmd, output_dir, timeout_s)

    pdflatex_cmd = ["pdflatex", "-interaction=nonstopmode", tex_file]

    # V4 wave-2: apa7 journal manuscripts use biblatex/biber
    # (\addbibresource + \printbibliography); ACM conference papers use
    # bibtex. Pick the bibliography engine from the tex source.
    bib_engine = ["bibtex", base]
    try:
        with open(os.path.join(output_dir, tex_file), encoding="utf-8") as f:
            _tex_src = f.read()
        if "biblatex" in _tex_src or "\\addbibresource" in _tex_src:
            bib_engine = ["biber", base]
    except OSError:
        pass

    for cmd in [
        pdflatex_cmd,
        bib_engine,
        pdflatex_cmd,
        pdflatex_cmd,
    ]:
        result = _run(cmd)
        steps_results.append(result)
        # If pdflatex exits non-zero on first pass, abort early
        if result["returncode"] not in (0, 1) and cmd == pdflatex_cmd:
            break

    success = all(s["returncode"] in (0, 1) for s in steps_results)
    return {"success": success, "steps": steps_results}


def create_executor(config: dict[str, Any]) -> DockerSandbox | SubprocessExecutor:
    """Return the appropriate executor based on ``config["sandbox"]``.

    If sandbox.enabled is False (or the key is absent), returns SubprocessExecutor.
    If Docker daemon is not reachable, emits a RuntimeWarning and returns
    SubprocessExecutor.
    """
    sandbox_cfg: dict[str, Any] = config.get("sandbox", {})
    if not sandbox_cfg.get("enabled", False):
        return SubprocessExecutor()

    if not _DOCKER_AVAILABLE:
        return _fallback_or_raise(
            sandbox_cfg,
            "sandbox.enabled is true but the docker Python SDK is not installed",
        )

    try:
        client = docker.from_env()
        client.ping()
    except Exception as exc:
        return _fallback_or_raise(
            sandbox_cfg,
            f"sandbox.enabled is true but Docker daemon is not reachable ({exc})",
            exc=exc,
        )

    sandbox = DockerSandbox(
        image=sandbox_cfg.get("image", "edm-ars-sandbox:latest"),
        memory_limit=sandbox_cfg.get("memory_limit", "4g"),
        cpu_count=sandbox_cfg.get("cpu_count", 2),
        network_disabled=sandbox_cfg.get("network_disabled", True),
        auto_build=sandbox_cfg.get("auto_build", True),
    )
    sandbox.allow_host_fallback = host_fallback_allowed(sandbox_cfg)
    return sandbox
