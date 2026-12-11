"""Batch 31: the host's self-test, and which slips it finds.

src/host_selftest.py builds the host as a run builds it (the Orchestrator by
its own constructor) and runs its ENGINEERING stage on a small built design,
as the three kinds of causal run the dev specs declare, with the data stage's
model call replaced by a function that writes the files. The round runner
runs it before it launches anything.

These tests pin what the self-test is for. It passes on this code. It fails
when the line that was dead for 148 recorded passes is planted again, and
when an error is swallowed as a pass, which is what hid that line. And it
fails for a slip in each branch the recorded causal cells took and the first
cut of this self-test did not enter (the batch's review planted them: 0 of 6
checks failed then): the ATT branch of the positivity record, the declared
overlap population, the path after the one targeted retry.
"""
from __future__ import annotations

import pytest

ATT = "a treatment effect with an ATT estimand: the stage and a revision's data stage on a healthy design"
OVERLAP = "a treatment rule with a declared overlap population: the stage and a revision's data stage on a healthy design"
PLAIN = "a treatment rule that declares no estimand: the stage and a revision's data stage on a healthy design"
RETRY = "a rank-deficient design is sent back and the retry's design passes"
RETRY_FAILS = "a design that stays rank-deficient ends the run as a contract abort"
CONSTANT = "a column constant in the test file is dropped and recorded"
DUMMIED = "a treatment written as a pair of dummy columns is repaired"
MISSING = "a missing design file is the data stage's to write again"
INFINITE = "an infinite cell is the data stage's to repair"
# Batch 30 added the tenth check.
COUNT = "the data stage's validation holds its files to the host's count of treatment values"


def _failed(record: dict) -> set[str]:
    return {entry["check"] for entry in record["checks"] if not entry["ok"]}


def test_the_selftest_passes_on_this_code_and_walks_the_three_kinds() -> None:
    from src import host_selftest

    record = host_selftest.post_de_selftest()
    assert record["problems"] == [], record["problems"]
    assert record["schema"] == "host-selftest/2"
    assert record["n_checks"] == 10 and record["n_failed"] == 0
    assert [entry["check"] for entry in record["checks"]] == [
        ATT, OVERLAP, PLAIN, RETRY, RETRY_FAILS, CONSTANT, DUMMIED, MISSING, INFINITE, COUNT,
    ]


def test_the_selftest_needs_no_key_and_no_docker_and_leaves_the_environment_as_it_was(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Where the round runner starts it, no provider key is in the environment.

    A run loads its keys when src.main is imported; the self-test is not
    src.main. The second cut of the self-test built the host by its
    constructor, which asks for a key, and passed only under the test
    harness's stand-in key: from the bare environment of the run procedure
    it failed 9 of 9, and every round, dry or paid, would have refused to
    start.
    """
    import os

    from src import host_selftest

    for name in host_selftest.KEY_VARIABLES + (host_selftest.HOST_FALLBACK_VARIABLE,):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("DOCKER_HOST", "unix:///nonexistent/host-selftest.sock")
    record = host_selftest.post_de_selftest()
    assert record["problems"] == [], record["problems"]
    assert record["n_checks"] == 10
    for name in host_selftest.KEY_VARIABLES + (host_selftest.HOST_FALLBACK_VARIABLE,):
        assert name not in os.environ, name
    # A value that was there is put back as it was.
    monkeypatch.setenv("DEEPSEEK_API_KEY", "what-was-there")
    with host_selftest._selftest_environment():
        assert os.environ["DEEPSEEK_API_KEY"] == host_selftest.PLACEHOLDER
    assert os.environ["DEEPSEEK_API_KEY"] == "what-was-there"


def test_the_selftest_writes_nothing_outside_its_temporary_folder(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src import host_selftest

    monkeypatch.chdir(tmp_path)
    host_selftest.post_de_selftest()
    assert list(tmp_path.iterdir()) == []


def test_the_selftest_cannot_pay_for_a_model_call() -> None:
    from pathlib import Path

    from src import host_selftest

    with pytest.raises(RuntimeError, match="makes no model call"):
        host_selftest._no_model_call("anything")
    import tempfile

    with tempfile.TemporaryDirectory() as tmp, host_selftest._selftest_environment():
        orch = host_selftest._host(Path(tmp) / "run", host_selftest.KINDS[0][1], lambda _call: None)
        for agent in (orch.problem_formulator, orch.data_engineer, orch.analyst, orch.critic, orch.writer):
            assert agent.call_llm is host_selftest._no_model_call
        assert orch.findings_memory is None
        # Built for the causal task type its spec declares.
        assert orch.ctx.task_type == "causal_soo"


def test_the_dead_line_planted_again_fails_the_selftest(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import src.orchestrator as orchestrator_module
    from src import host_selftest

    def dead_line(*_args, **_kwargs):
        raise NameError("name 'train_X' is not defined")

    monkeypatch.setattr(orchestrator_module, "_resolve_treatment_column", dead_line)
    record = host_selftest.post_de_selftest()
    failed = _failed(record)
    # Every check whose design reaches the line; the two that are sent back
    # for their files before it do not.
    assert {ATT, OVERLAP, PLAIN, RETRY, RETRY_FAILS, CONSTANT, DUMMIED} <= failed
    assert not {MISSING, INFINITE} & failed
    assert any("host_check_defect" in problem and "NameError" in problem for problem in record["problems"])


def test_an_error_swallowed_as_a_pass_fails_the_selftest(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The handler as it was: log the error, treat it as a pass, go on."""
    import src.orchestrator as orchestrator_module
    from src import host_selftest
    from src.orchestrator import Orchestrator

    def dead_line(*_args, **_kwargs):
        raise NameError("name 'train_X' is not defined")

    def as_it_was(self, where, exc):
        self._log(
            "Orchestrator",
            f"Post-DE pre-flight probe error (non-fatal, treated as pass): {exc}",
        )

    monkeypatch.setattr(orchestrator_module, "_resolve_treatment_column", dead_line)
    monkeypatch.setattr(Orchestrator, "_host_check_could_not_run", as_it_was)
    record = host_selftest.post_de_selftest()
    text = " | ".join(record["problems"])
    assert "the log holds 'treated as pass'" in text
    assert "the design check left no record" in text
    # The deficient design is no longer sent back either: it passes in silence.
    assert RETRY in _failed(record)
    assert "the data stage was called 1 time(s), not 2" in text


def test_a_slip_in_the_att_branch_of_the_positivity_record_fails_the_att_kind(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """All 7 recorded treatment-effect runs took this branch."""
    from src import host_selftest
    from src.orchestrator import Orchestrator

    real = Orchestrator._record_positivity_guard

    def slip(self, record):
        if str(record.get("estimand")) == "ATT":
            raise NameError("name 'planted_in_the_att_branch' is not defined")
        return real(self, record)

    monkeypatch.setattr(Orchestrator, "_record_positivity_guard", slip)
    failed = _failed(host_selftest.post_de_selftest())
    assert ATT in failed
    assert OVERLAP not in failed and PLAIN not in failed


def test_a_slip_in_the_declared_overlap_branch_fails_that_kind(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """13 recorded treatment-rule runs took this branch."""
    from src import host_selftest
    from src.orchestrator import Orchestrator

    real = Orchestrator._record_positivity_guard

    def slip(self, record):
        if record.get("overlap_population"):
            raise NameError("name 'planted_in_the_overlap_branch' is not defined")
        return real(self, record)

    monkeypatch.setattr(Orchestrator, "_record_positivity_guard", slip)
    failed = _failed(host_selftest.post_de_selftest())
    assert OVERLAP in failed
    assert ATT not in failed and PLAIN not in failed


def test_a_slip_on_the_path_after_the_retry_fails_the_retry_checks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Live, such a slip would end a run as "ENGINEERING failed" after a paid retry."""
    from src import host_selftest
    from src.orchestrator import Orchestrator

    real = Orchestrator._log

    def slip(self, agent, message):
        if str(message).startswith("Post-DE pre-flight violation"):
            raise NameError("name 'planted_on_the_retry_path' is not defined")
        return real(self, agent, message)

    monkeypatch.setattr(Orchestrator, "_log", slip)
    failed = _failed(host_selftest.post_de_selftest())
    assert {RETRY, RETRY_FAILS, MISSING, INFINITE} <= failed
    assert not {ATT, OVERLAP, PLAIN} & failed


def test_a_host_that_cannot_be_built_is_a_problem_and_no_crash(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src import host_selftest

    def no_host(*_args, **_kwargs):
        raise OSError("provider 'deepseek' selected but its key is not set")

    monkeypatch.setattr(host_selftest, "_host", no_host)
    record = host_selftest.post_de_selftest()
    assert record["n_failed"] == 10
    assert all("raised OSError" in problem for problem in record["problems"])


def test_a_slip_in_the_treatment_count_fails_its_check_and_no_other(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Batch 30: the new check of the data stage's files is in the self-test too."""
    from src import host_selftest, treatment_facts

    def slip(*_args, **_kwargs):
        raise NameError("name 'planted_in_the_treatment_count' is not defined")

    monkeypatch.setattr(treatment_facts, "check_files", slip)
    assert _failed(host_selftest.post_de_selftest()) == {COUNT}

    # And a check that passes everything is found out by the files it must fail.
    monkeypatch.setattr(treatment_facts, "check_files", lambda *_a, **_k: [])
    record = host_selftest.post_de_selftest()
    assert _failed(record) == {COUNT}
    assert any("were not failed with their own numbers" in problem for problem in record["problems"])


def test_the_cached_record_is_run_once(monkeypatch: pytest.MonkeyPatch) -> None:
    from src import host_selftest

    calls = []

    def counted():
        calls.append(1)
        return {"schema": "host-selftest/2", "problems": ["planted"], "n_checks": 1, "n_failed": 1}

    monkeypatch.setattr(host_selftest, "post_de_selftest", counted)
    monkeypatch.setattr(host_selftest, "_CACHE", None)
    assert host_selftest.problems() == ["planted"]
    assert host_selftest.problems() == ["planted"]
    assert len(calls) == 1
    assert host_selftest.result(fresh=True)["problems"] == ["planted"]
    assert len(calls) == 2
