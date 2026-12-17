"""Unified Sandbox Runner (`qmars/kernel/sandbox_runner.py`) for Methodological & Empirical scripts.

Enforces identical pre-execution portability (`check_portability`), silent-misbehaviour
(`check_silent_misbehaviour`), BLAS thread-pool capping (`blas_thread_env`), and optional
network-disabled Docker container isolation (`DockerSandbox`) across both tracks.
"""
from __future__ import annotations

import contextlib
import os
import subprocess
import sys
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from qmars.env import get_env
from qmars.kernel.contracts import sha256_file
from src.sandbox import (
    BLAS_THREAD_VARS,
    DEFAULT_INNER_THREADS,
    SandboxUnavailableError,
    blas_thread_env,
    check_portability,
    check_silent_misbehaviour,
)

try:
    import docker  # type: ignore[import-not-found]

    _HAS_DOCKER_SDK = True
except ImportError:
    docker = None  # type: ignore[assignment]
    _HAS_DOCKER_SDK = False


@dataclass(frozen=True)
class SandboxScriptResult:
    """Structured execution telemetry from running a generated Python script."""

    returncode: int
    stdout: str
    stderr: str
    timed_out: bool
    backend: str
    script_path: str
    script_sha256: str | None
    elapsed_sec: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "returncode": self.returncode,
            "stdout": self.stdout,
            "stderr": self.stderr,
            "timed_out": self.timed_out,
            "backend": self.backend,
            "script_path": self.script_path,
            "script_sha256": self.script_sha256,
            "elapsed_sec": round(self.elapsed_sec, 4),
        }


class UnifiedSandboxRunner:
    """Executes Python scripts inside network-disabled Docker (when enabled) or BLAS-capped host subprocess."""

    def __init__(
        self,
        repo_root: str | Path,
        *,
        sandbox_config: Mapping[str, Any] | None = None,
    ) -> None:
        self.repo_root = Path(repo_root).resolve()
        cfg = dict(sandbox_config or {})
        self.docker_enabled = bool(cfg.get("enabled", False))
        self.image = str(cfg.get("image") or "edm-ars-sandbox:r4")
        self.memory_limit = str(cfg.get("memory_limit") or "4g")
        self.cpu_count = int(cfg.get("cpu_count") or 2)
        if "allow_host_fallback" in cfg and cfg["allow_host_fallback"] is not None:
            self.allow_host_fallback = bool(cfg["allow_host_fallback"])
        else:
            env_raw = get_env("QMARS_ALLOW_HOST_FALLBACK")
            self.allow_host_fallback = (
                True if env_raw is None else env_raw.strip().lower() in ("1", "true", "yes")
            )

    def preflight_code_checks(self, code: str) -> list[str]:
        """Run shared portability and silent-misbehaviour checks from `src/sandbox.py`."""
        issues: list[str] = []
        for p in check_portability(code):
            issues.append(f"PORTABILITY: {p}")
        for m in check_silent_misbehaviour(code):
            issues.append(f"SILENT_MISBEHAVIOUR: {m}")
        return issues

    def _docker_usable(self) -> bool:
        if not self.docker_enabled or not _HAS_DOCKER_SDK:
            return False
        try:
            client = docker.from_env()
            try:
                client.images.get(self.image)
                return True
            finally:
                client.close()
        except Exception:  # noqa: BLE001
            return False

    def run_python_script(
        self,
        script_path: str | Path,
        args: Sequence[str],
        *,
        work_dir: str | Path,
        timeout_s: int = 180,
        extra_env: Mapping[str, str] | None = None,
        read_only_data_path: str | Path | None = None,
    ) -> SandboxScriptResult:
        sp = Path(script_path).resolve()
        wdir = Path(work_dir).resolve()
        wdir.mkdir(parents=True, exist_ok=True)
        script_hash = sha256_file(sp)

        if sp.is_file():
            code_txt = sp.read_text(encoding="utf-8", errors="replace")
            code_issues = self.preflight_code_checks(code_txt)
            if code_issues:
                return SandboxScriptResult(
                    returncode=2,
                    stdout="",
                    stderr="\n".join(code_issues),
                    timed_out=False,
                    backend="preflight_blocked",
                    script_path=str(sp),
                    script_sha256=script_hash,
                    elapsed_sec=0.0,
                )

        if self.docker_enabled:
            if self._docker_usable():
                return self._run_in_docker(
                    sp,
                    args,
                    wdir=wdir,
                    timeout_s=timeout_s,
                    extra_env=extra_env,
                    read_only_data_path=read_only_data_path,
                    script_hash=script_hash,
                )
            if not self.allow_host_fallback:
                raise SandboxUnavailableError(
                    f"Docker sandbox image {self.image!r} is unreachable and allow_host_fallback=False."
                )

        return self._run_on_host(
            sp,
            args,
            timeout_s=timeout_s,
            extra_env=extra_env,
            script_hash=script_hash,
        )

    def _run_on_host(
        self,
        sp: Path,
        args: Sequence[str],
        *,
        timeout_s: int,
        extra_env: Mapping[str, str] | None,
        script_hash: str | None,
    ) -> SandboxScriptResult:
        env = blas_thread_env(dict(os.environ))
        env["PYTHONPATH"] = str(self.repo_root)
        if extra_env:
            for k, v in extra_env.items():
                env[str(k)] = str(v)

        t0 = time.perf_counter()
        try:
            proc = subprocess.run(
                [sys.executable, str(sp), *[str(a) for a in args]],
                cwd=str(self.repo_root),
                env=env,
                capture_output=True,
                text=True,
                errors="replace",
                timeout=timeout_s,
                check=False,
            )
            return SandboxScriptResult(
                returncode=proc.returncode,
                stdout=proc.stdout,
                stderr=proc.stderr,
                timed_out=False,
                backend="host_subprocess",
                script_path=str(sp),
                script_sha256=script_hash,
                elapsed_sec=time.perf_counter() - t0,
            )
        except subprocess.TimeoutExpired as exc:
            out_s = exc.stdout.decode("utf-8", "replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
            err_s = exc.stderr.decode("utf-8", "replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
            return SandboxScriptResult(
                returncode=-1,
                stdout=out_s,
                stderr=f"{err_s}\nTimeout after {timeout_s}s".strip(),
                timed_out=True,
                backend="host_subprocess",
                script_path=str(sp),
                script_sha256=script_hash,
                elapsed_sec=time.perf_counter() - t0,
            )

    def _run_in_docker(
        self,
        sp: Path,
        args: Sequence[str],
        *,
        wdir: Path,
        timeout_s: int,
        extra_env: Mapping[str, str] | None,
        read_only_data_path: str | Path | None,
        script_hash: str | None,
    ) -> SandboxScriptResult:
        client = docker.from_env()
        t0 = time.perf_counter()
        volumes: dict[str, dict[str, str]] = {
            str(self.repo_root): {"bind": "/repo", "mode": "ro"},
            str(wdir): {"bind": "/workspace", "mode": "rw"},
        }
        path_map: list[tuple[str, str]] = [(str(wdir), "/workspace"), (str(self.repo_root), "/repo")]
        if read_only_data_path is not None:
            dp = Path(read_only_data_path).resolve()
            data_parent = dp.parent if dp.is_file() else dp
            if str(data_parent) not in volumes:
                volumes[str(data_parent)] = {"bind": "/data_ro", "mode": "ro"}
                path_map.append((str(data_parent), "/data_ro"))

        def _translate(arg_val: str) -> str:
            for host_p, cont_p in path_map:
                if arg_val == host_p or arg_val.startswith(host_p + os.sep):
                    return cont_p + arg_val[len(host_p) :]
            return arg_val

        cont_env = {v: str(DEFAULT_INNER_THREADS) for v in BLAS_THREAD_VARS}
        cont_env["PYTHONPATH"] = "/repo"
        if extra_env:
            for k, v in extra_env.items():
                cont_env[str(k)] = str(v)

        cmd = ["python3", _translate(str(sp)), *[_translate(str(a)) for a in args]]
        container = None
        try:
            container = client.containers.run(
                self.image,
                command=cmd,
                volumes=volumes,
                environment=cont_env,
                working_dir="/workspace",
                network_disabled=True,
                mem_limit=self.memory_limit,
                nano_cpus=int(self.cpu_count * 1e9),
                detach=True,
            )
            wait_res = container.wait(timeout=timeout_s)
            rc = int(wait_res.get("StatusCode", -1))
            out_s = container.logs(stdout=True, stderr=False).decode("utf-8", errors="replace")
            err_s = container.logs(stdout=False, stderr=True).decode("utf-8", errors="replace")
            return SandboxScriptResult(
                returncode=rc,
                stdout=out_s,
                stderr=err_s,
                timed_out=False,
                backend="docker",
                script_path=str(sp),
                script_sha256=script_hash,
                elapsed_sec=time.perf_counter() - t0,
            )
        except Exception as exc:  # noqa: BLE001
            return SandboxScriptResult(
                returncode=-1,
                stdout="",
                stderr=f"Docker execution failed/timed out: {exc}",
                timed_out="timeout" in str(exc).lower() or "read timed out" in str(exc).lower(),
                backend="docker",
                script_path=str(sp),
                script_sha256=script_hash,
                elapsed_sec=time.perf_counter() - t0,
            )
        finally:
            if container is not None:
                with contextlib.suppress(Exception):
                    container.remove(force=True)
            client.close()
