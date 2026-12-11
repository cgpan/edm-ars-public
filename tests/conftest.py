"""Pytest configuration: registers custom markers and handles integration test skipping."""
import os

import pytest


# ---------------------------------------------------------------------------
# Sealed-failure withholding (Phase 1j Part 1, 2026-11-07)
# ---------------------------------------------------------------------------
#: A sealed test file has "heldout_sealed" in its name. A failing pytest test
#: normally prints its own source and values into the traceback, so a failing
#: sealed test would put sealed text into any log that is read afterwards. Keep
#: the failure and its test id, but replace the traceback, values and captured
#: output with one fixed line -- at collection and at run time.
SEALED_FAILURE_MARKER = "heldout_sealed"
#: A traceback frame whose file name carries either marker means the printed
#: source can belong to a sealed module even when the failing test file is
#: ordinarily named, so the details are withheld too (round two, 2026-11-07).
SEALED_FRAME_MARKERS = ("heldout_sealed", "seal_heldout")
WITHHELD_FAILURE_LINE = (
    "sealed-failure details withheld: this file is sealed; read only the FAILED line.\n"
)


def _is_sealed_failure_nodeid(nodeid: object) -> bool:
    return SEALED_FAILURE_MARKER in str(nodeid or "").replace("\\", "/")


def _names_sealed_source(path: object) -> bool:
    """True when a traceback frame's file NAME marks a sealed module."""
    text = str(path or "").replace("\\", "/")
    name = text.rsplit("/", 1)[-1]
    return any(marker in name for marker in SEALED_FRAME_MARKERS)


def _traceback_passes_through_sealed_source(frames: object) -> bool:
    """True when any traceback frame comes from a sealed-named module."""
    if frames is None:
        return False
    try:
        entries = list(frames)  # type: ignore[arg-type]
    except TypeError:  # pragma: no cover - unexpected pytest internals
        return False
    for entry in entries:
        if _names_sealed_source(getattr(entry, "path", None)):
            return True
        # Older pytest versions expose the frame's path as a py.path.local.
        if _names_sealed_source(getattr(entry, "fspath", None)):
            return True
    return False


def _call_passes_through_sealed_source(call: object) -> bool:
    excinfo = getattr(call, "excinfo", None)
    if excinfo is None:
        return False
    return _traceback_passes_through_sealed_source(
        getattr(excinfo, "traceback", None)
    )


def _report_passes_through_sealed_source(item: object, call: object) -> bool:
    return _is_sealed_failure_nodeid(getattr(item, "nodeid", "")) or (
        _call_passes_through_sealed_source(call)
    )


def _withhold_failure_details(report: object) -> None:
    report.longrepr = WITHHELD_FAILURE_LINE  # type: ignore[attr-defined]
    sections = getattr(report, "sections", None)
    if sections is not None:
        report.sections = []  # type: ignore[attr-defined]


def _longrepr_names_sealed_source(report: "pytest.CollectReport") -> bool:
    """Collection errors carry no live excinfo; scan the report text instead."""
    try:
        text = str(report.longrepr or "")
    except Exception:  # pragma: no cover - a longrepr that cannot be printed
        return False
    return any(marker in text for marker in SEALED_FRAME_MARKERS)


def pytest_collectreport(report: "pytest.CollectReport") -> None:
    """Withhold a collection error that is sealed or passes through a sealed module."""
    if not report.failed:
        return
    if _is_sealed_failure_nodeid(report.nodeid) or _longrepr_names_sealed_source(report):
        _withhold_failure_details(report)


@pytest.hookimpl(wrapper=True)
def pytest_runtest_makereport(item: "pytest.Item", call: "pytest.CallInfo"):
    """Withhold a failure that is sealed or passes through a sealed module."""
    report = yield
    if report.failed and _report_passes_through_sealed_source(item, call):
        _withhold_failure_details(report)
    return report


@pytest.fixture(autouse=True, scope="session")
def _offline_suite() -> "object":
    """Enforce the documented contract: the suite makes no live API call.

    It said so in the README, and it was not true. Several tests reach
    Semantic Scholar for real and only pass because the retry backoff is
    survivable -- on a slow-network day the same 2.5-minute suite took over
    20 minutes, and the results depended on a third party. Blocking outbound
    connects turns that into an immediate ConnectionRefusedError, which every
    provider client in this repository already handles by degrading (that is
    what the code does when S2 is down).

    Loopback is allowed: a test that wants a local server still can.
    """
    import socket

    real_connect = socket.socket.connect

    def guarded_connect(self: "socket.socket", address: object) -> object:
        host = address[0] if isinstance(address, tuple) else ""
        if host in ("127.0.0.1", "::1", "localhost", ""):
            return real_connect(self, address)  # type: ignore[arg-type]
        raise ConnectionRefusedError(
            f"the test suite is offline; a live connection to {host!r} was "
            "attempted. Mock the client instead."
        )

    # Retries are the other half of the problem. With the network blocked a
    # Semantic Scholar call fails immediately and the client backs off 1 s,
    # 2 s, 4 s -- so blocking the socket made the suite SLOWER, not faster.
    # Retry policy is a property of production; a test that wants to
    # exercise it can assert on the call count, which is the part that
    # matters. Sleep is a no-op for the duration of the session and the
    # durations are recorded so a test can still inspect them.
    import time as _time

    real_sleep = _time.sleep
    slept: list[float] = []

    def no_sleep(seconds: float) -> None:
        slept.append(seconds)

    socket.socket.connect = guarded_connect  # type: ignore[method-assign]
    _time.sleep = no_sleep  # type: ignore[assignment]
    try:
        yield slept
    finally:
        socket.socket.connect = real_connect  # type: ignore[method-assign]
        _time.sleep = real_sleep  # type: ignore[assignment]


@pytest.fixture(autouse=True)
def _allow_host_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    """The suite has no Docker daemon and tests the fallback path on purpose.

    Since the fallback became an explicit opt-in (brief section 4), a run that
    cannot reach Docker stops unless it is allowed to execute on the host.
    Every executor test here exercises exactly that path, so the harness opts
    in explicitly -- the same variable an operator would set, not a test-only
    backdoor.
    """
    monkeypatch.setenv("EDM_ARS_ALLOW_HOST_FALLBACK", "1")


@pytest.fixture(autouse=True)
def _set_fake_llm_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    """Ensure API keys are always set so unit tests can instantiate agents.

    Unit tests mock ``anthropic.Anthropic`` and never make real API calls, but
    ``BaseAgent.__init__`` validates the env var at construction time regardless
    of which provider (anthropic or minimax) is active in config.yaml.
    Integration tests override this with the real key via the environment.
    """
    if not os.environ.get("ANTHROPIC_API_KEY"):
        monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-fake-key-for-unit-testing")
    if not os.environ.get("MINIMAX_API_KEY"):
        monkeypatch.setenv("MINIMAX_API_KEY", "sk-minimax-fake-key-for-unit-testing")
    # 3b.10.5 added the deepseek + openai providers; without fakes for
    # them, any test constructing an agent under a deepseek/openai config
    # fails when run in isolation (the full suite only passed because an
    # earlier test imported src.main, whose module-level load_dotenv()
    # leaked the real keys into the process — an import-order dependence
    # fixed here in V4 Arc H / 3b.23.7).
    if not os.environ.get("DEEPSEEK_API_KEY"):
        monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-deepseek-fake-key-for-unit-testing")
    if not os.environ.get("OPENAI_API_KEY"):
        monkeypatch.setenv("OPENAI_API_KEY", "sk-openai-fake-key-for-unit-testing")


@pytest.fixture(autouse=True)
def _isolate_arxiv_client(
    tmp_path: "os.PathLike[str]", monkeypatch: pytest.MonkeyPatch
) -> None:
    """Keep the shared arXiv client offline, fast, and per-test.

    Three separate leaks to close, all of them the test suite's fault rather
    than the client's:

    * a response cached by one test would be served to the next as if it had
      been fetched, so the cache directory is pointed at the test's tmp_path;
    * the client enforces a three-second floor between requests, and the
      suite makes hundreds of mocked requests;
    * retry backoff would sleep 2 s and 4 s on the tests that simulate a
      failure.

    The clock and sleep hooks exist on the client for exactly this; no test
    patches the stdlib time module.
    """
    monkeypatch.setenv("EDM_ARS_CACHE_DIR", str(tmp_path / "arxiv_cache"))

    from src.arxiv_client import ArxivClient

    monkeypatch.setattr(ArxivClient, "SLEEP", staticmethod(lambda _s: None))


@pytest.fixture(autouse=True)
def _isolate_findings_memory(
    tmp_path: "os.PathLike[str]", monkeypatch: pytest.MonkeyPatch
) -> None:
    """Keep test runs out of the repository's findings_memory store.

    config.yaml points findings_memory at a repo-relative path, tests load
    that real config, and every orchestrator run appends its run_id (a
    pytest tmp_path basename) to the store. Because the file is gitignored
    the pollution was invisible. Audit issue 12(c).
    """
    monkeypatch.setenv("EDM_ARS_FINDINGS_MEMORY", str(tmp_path / "findings_memory.yaml"))


@pytest.fixture(autouse=True)
def _no_live_review_gate(request: pytest.FixtureRequest,
                         monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep the orchestrator's REVIEWING stage offline in unit tests.

    Proven leak (2026-07-11, Arc P4): ``config.yaml`` ships
    ``review_gate.enabled: true``, and tests/test_end_to_end.py loads that
    real config while stubbing only the agents' ``run()`` methods. A
    socket probe showed each e2e test opening live HTTPS connections from
    ``orchestrator._run_writing -> OutlineAgent.run -> call_llm`` and from
    LSAR's own ``metadata_extractor``. They survive only because conftest
    injects a fake key that 401s -- but ``src/main.py`` calls
    ``load_dotenv()`` at import, so once any test imports it the REAL key
    is in ``os.environ`` and those become billed requests. Arc P4 adds
    revision cycles, multiplying them.

    Tests that genuinely exercise the gate construct ``ReviewGate``
    directly (tests/test_calibrated_gate.py, tests/test_arc_p3_p4.py) and
    are unaffected; this only neutralizes the orchestrator-level
    integration path. Opt out with ``@pytest.mark.live_review_gate``.
    """
    if request.node.get_closest_marker("live_review_gate"):
        return
    try:
        import src.orchestrator as orch
    except Exception:  # pragma: no cover - src not importable in some units
        return

    class _OfflineReviewGate:
        def __init__(self, *a: object, **kw: object) -> None:
            pass

        def run_gate(self) -> dict:
            return {
                "cycles_used": 0, "max_cycles": 0, "final_score": 0.0,
                "final_recommendation": "Skipped (offline test)",
                "per_cycle_scores": [], "final_review_path": None,
                "passed": False, "offline_stub": True,
            }

    monkeypatch.setattr(orch, "ReviewGate", _OfflineReviewGate)

    try:
        from src.agents.outline_agent import OutlineAgent

        monkeypatch.setattr(
            OutlineAgent, "run",
            lambda self, *a, **kw: (_ for _ in ()).throw(
                RuntimeError("OutlineAgent disabled in offline tests")
            ),
        )
    except Exception:  # pragma: no cover
        pass


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--run-integration",
        action="store_true",
        default=False,
        help="Run integration tests that require ANTHROPIC_API_KEY and make real API calls",
    )


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line(
        "markers",
        "integration: mark test as an integration test requiring ANTHROPIC_API_KEY",
    )
    config.addinivalue_line(
        "markers",
        "live_review_gate: opt out of the offline ReviewGate stub (makes "
        "real LSAR + provider calls; use only with --run-integration)",
    )
    config.addinivalue_line(
        "markers",
        "slow: a full certification gate (simulation battery or R bridge). "
        "Runs by default; deselect with: pytest -m 'not slow'",
    )


def pytest_collection_modifyitems(
    config: pytest.Config, items: list[pytest.Item]
) -> None:
    if not config.getoption("--run-integration"):
        skip_marker = pytest.mark.skip(
            reason="Integration test: pass --run-integration flag to run"
        )
        for item in items:
            if "integration" in item.keywords:
                item.add_marker(skip_marker)
