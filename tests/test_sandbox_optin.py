"""The host-execution fallback is an explicit opt-in (brief section 4).

Before this, an unreachable Docker daemon produced a RuntimeWarning and the
generated analysis code ran on the host anyway. The rule now: a run whose
sandbox is unavailable stops and says so, unless the operator opted in.
"""
from __future__ import annotations

import pytest

from src.sandbox import (
    HOST_FALLBACK_ENV,
    SandboxUnavailableError,
    SubprocessExecutor,
    create_executor,
    host_fallback_allowed,
)


class TestTheSwitch:
    def test_the_default_is_no(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv(HOST_FALLBACK_ENV, raising=False)
        assert host_fallback_allowed({}) is False
        assert host_fallback_allowed({"allow_host_fallback": False}) is False

    def test_the_config_key_opts_in(self) -> None:
        assert host_fallback_allowed({"allow_host_fallback": True}) is True

    def test_the_environment_hook_opts_in(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv(HOST_FALLBACK_ENV, "1")
        assert host_fallback_allowed({}) is True

    def test_a_falsey_environment_value_does_not(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv(HOST_FALLBACK_ENV, "0")
        assert host_fallback_allowed({}) is False

    def test_a_string_true_is_not_accepted_from_config(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # "true" is not True; a YAML typo must not silently enable host runs.
        # The suite sets the env hook, so it has to be cleared to test config.
        monkeypatch.delenv(HOST_FALLBACK_ENV, raising=False)
        assert host_fallback_allowed({"allow_host_fallback": "true"}) is False


class TestFactory:
    def test_sandbox_disabled_still_uses_the_subprocess_executor(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv(HOST_FALLBACK_ENV, raising=False)
        executor = create_executor({"sandbox": {"enabled": False}})
        assert isinstance(executor, SubprocessExecutor)

    def test_an_unreachable_daemon_refuses_without_the_opt_in(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv(HOST_FALLBACK_ENV, raising=False)
        import src.sandbox as sandbox_module

        class Boom(Exception):
            pass

        original = sandbox_module.docker
        sandbox_module.docker = type(
            "FakeDocker", (), {"from_env": staticmethod(lambda: (_ for _ in ()).throw(Boom("no daemon")))}
        )
        try:
            with pytest.raises(SandboxUnavailableError, match="allow_host_fallback"):
                create_executor({"sandbox": {"enabled": True, "auto_build": False}})
        finally:
            sandbox_module.docker = original

    def test_the_opt_in_returns_the_subprocess_executor(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv(HOST_FALLBACK_ENV, raising=False)
        import src.sandbox as sandbox_module

        class Boom(Exception):
            pass

        original = sandbox_module.docker
        sandbox_module.docker = type(
            "FakeDocker", (), {"from_env": staticmethod(lambda: (_ for _ in ()).throw(Boom("no daemon")))}
        )
        try:
            with pytest.warns(RuntimeWarning, match="opted in"):
                executor = create_executor(
                    {"sandbox": {"enabled": True, "auto_build": False,
                                 "allow_host_fallback": True}}
                )
            assert isinstance(executor, SubprocessExecutor)
        finally:
            sandbox_module.docker = original


class TestMidRunFallback:
    def test_a_failed_container_refuses_without_the_opt_in(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from src.sandbox import DockerSandbox

        monkeypatch.delenv(HOST_FALLBACK_ENV, raising=False)

        sandbox = DockerSandbox(auto_build=False)
        sandbox.allow_host_fallback = False
        with pytest.raises(SandboxUnavailableError, match="NOT run"):
            sandbox._fallback("container failed")

    def test_the_opt_in_warns_and_returns_the_host_executor(self) -> None:
        from src.sandbox import DockerSandbox

        sandbox = DockerSandbox(auto_build=False)
        sandbox.allow_host_fallback = True
        with pytest.warns(RuntimeWarning, match="opted in"):
            executor = sandbox._fallback("container failed")
        assert isinstance(executor, SubprocessExecutor)
