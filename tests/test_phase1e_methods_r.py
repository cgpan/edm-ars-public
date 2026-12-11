"""Offline tests for scripts/r_preflight.py (Phase 1e section 6.1).

The R helper tests themselves are executed by the preflight inside the pinned
docker image; these tests cover the Python wrapper's contract with a mocked
runner -- discovery, command construction, result parsing, version gating and
the loud failure path. No docker daemon is touched.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "r_preflight.py"


def _load_module():
    spec = importlib.util.spec_from_file_location("phase1e_r_preflight", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture()
def preflight():
    return _load_module()


def _args(**overrides) -> argparse.Namespace:
    base = dict(  # noqa: C408 - kwargs then updated with overrides
        host=False,
        image="edm-ars-sandbox:r3",
        allow_version_mismatch=False,
        tests=None,
        timeout=30,
        json_out=None,
        quiet=True,
    )
    base.update(overrides)
    return argparse.Namespace(**base)


# ---------------------------------------------------------------------------
# discovery + command construction
# ---------------------------------------------------------------------------


def test_discovers_the_synthetic_helper_tests(preflight) -> None:
    names = {path.name for path in preflight.discover_tests()}
    assert "invariance_synthetic.R" in names
    assert "cfa_ordered_synthetic.R" in names


def test_docker_command_uses_entrypoint_and_read_only_repo_mount(preflight) -> None:
    command = preflight._mode_command(
        "docker", "edm-ars-sandbox:r3", ["/repo/r_helpers/tests/x.R"]
    )
    assert command[:2] == ["docker", "run"]
    assert command[command.index("--entrypoint") + 1] == "Rscript"
    assert "--rm" in command
    mount = command[command.index("-v") + 1]
    assert mount.endswith(":/repo:ro")
    assert command[-2:] == ["/repo/r_helpers/tests/x.R"][-2:] or command[-1].endswith("x.R")
    assert "edm-ars-sandbox:r3" in command
    # the EDM_ARS_R_HELPERS env var points the test at the mounted helpers
    assert any(str(part).startswith("EDM_ARS_R_HELPERS=/repo/r_helpers") for part in command)


def test_host_command_uses_rscript(preflight) -> None:
    command = preflight._mode_command("host", None, ["tests/x.R"])
    assert command == ["Rscript", "--vanilla", "tests/x.R"]


def test_container_path_maps_repo_paths(preflight) -> None:
    mapped = preflight._container_path(ROOT / "r_helpers" / "tests" / "a.R")
    assert mapped == "/repo/r_helpers/tests/a.R"


# ---------------------------------------------------------------------------
# version gate
# ---------------------------------------------------------------------------


def test_version_problems_accepts_pinned_versions(preflight) -> None:
    actual = {"r": "4.2.2", "lavaan": "0.6.14", "mirt": "1.40", "CDM": "8.2.6"}
    assert preflight.version_problems(actual) == []


def test_version_problems_reports_every_mismatch(preflight) -> None:
    actual = {"r": "4.5.3", "lavaan": "0.7.3", "mirt": "1.48", "CDM": "8.3.14"}
    problems = preflight.version_problems(actual)
    assert len(problems) == 4
    assert any("R is 4.5.3" in problem for problem in problems)
    assert any("lavaan is 0.7.3" in problem for problem in problems)
    assert any("CDM is 8.3.14" in problem for problem in problems)


def test_version_problems_reports_missing_package(preflight) -> None:
    problems = preflight.version_problems({"r": "4.2.2"})
    assert any("lavaan is missing" in problem for problem in problems)


# ---------------------------------------------------------------------------
# result parsing
# ---------------------------------------------------------------------------


def test_parse_result_line_reads_the_last_result(preflight) -> None:
    stdout = (
        "== test ==\n"
        "  ok: one\n"
        'PREFLIGHT_RESULT: {"test": "x", "passed": true, "assertions": 3, '
        '"failures": []}\n'
    )
    parsed, error = preflight.parse_result_line(stdout)
    assert error is None
    assert parsed == {
        "test": "x",
        "passed": True,
        "assertions": 3,
        "failures": [],
    }


def test_parse_result_line_missing_is_a_failure(preflight) -> None:
    parsed, error = preflight.parse_result_line("plain output only")
    assert parsed is None
    assert error is not None and "no PREFLIGHT_RESULT" in error


def test_parse_result_line_malformed_is_a_failure(preflight) -> None:
    parsed, error = preflight.parse_result_line("PREFLIGHT_RESULT: {not json}")
    assert parsed is None
    assert error is not None and "not valid JSON" in error


# ---------------------------------------------------------------------------
# run_test contract
# ---------------------------------------------------------------------------


def test_run_test_success(preflight, monkeypatch) -> None:
    monkeypatch.setattr(
        preflight,
        "_run_command",
        lambda command, timeout, env=None: preflight.CommandResult(
            0,
            'PREFLIGHT_RESULT: {"test": "x", "passed": true, "assertions": 7, '
            '"failures": []}',
            "",
        ),
    )
    result = preflight.run_test(
        preflight.TESTS_DIR / "invariance_synthetic.R", "docker", "img", None
    )
    assert result["passed"] is True
    assert result["assertions"] == 7
    assert result["failures"] == []


def test_run_test_nonzero_exit_fails(preflight, monkeypatch) -> None:
    monkeypatch.setattr(
        preflight,
        "_run_command",
        lambda command, timeout, env=None: preflight.CommandResult(1, "boom", "stderr"),
    )
    result = preflight.run_test(
        preflight.TESTS_DIR / "invariance_synthetic.R", "docker", "img", None
    )
    assert result["passed"] is False
    assert any("exit status 1" in failure for failure in result["failures"])


def test_run_test_reported_failure_fails(preflight, monkeypatch) -> None:
    reported = json.dumps(
        {
            "test": "invariance_synthetic",
            "passed": False,
            "assertions": 2,
            "failures": ["scalar does not hold"],
        }
    )
    monkeypatch.setattr(
        preflight,
        "_run_command",
        lambda command, timeout, env=None: preflight.CommandResult(
            0, "  FAIL: scalar does not hold\nPREFLIGHT_RESULT: " + reported, ""
        ),
    )
    result = preflight.run_test(
        preflight.TESTS_DIR / "invariance_synthetic.R", "docker", "img", None
    )
    assert result["passed"] is False
    assert "scalar does not hold" in " ".join(result["failures"])


# ---------------------------------------------------------------------------
# build_record end-to-end with a mocked runner
# ---------------------------------------------------------------------------


def _fake_runner(preflight, *, versions: dict, test_passed: bool = True):
    result_line = json.dumps(
        {
            "test": "synthetic",
            "passed": test_passed,
            "assertions": 5,
            "failures": [] if test_passed else ["assertion failed"],
        }
    )

    def runner(command, timeout, env=None):
        joined = " ".join(str(part) for part in command)
        if "packageVersion" in joined:
            return preflight.CommandResult(0, json.dumps(versions), "")
        if "PARSE_OK" in joined:
            return preflight.CommandResult(0, "PARSE_OK 6", "")
        if str(command[-1]).endswith(".R"):
            return preflight.CommandResult(
                0 if test_passed else 1, "PREFLIGHT_RESULT: " + result_line, ""
            )
        return preflight.CommandResult(0, "", "")

    return runner


def test_build_record_host_mode_fails_on_version_mismatch(preflight, monkeypatch) -> None:
    monkeypatch.setattr(preflight.shutil, "which", lambda name: "/usr/bin/Rscript")
    monkeypatch.setattr(
        preflight,
        "_run_command",
        _fake_runner(
            preflight,
            versions={
                "r": "4.5.3",
                "lavaan": "0.7.3",
                "mirt": "1.48",
                "CDM": "8.3.14",
            },
        ),
    )
    record = preflight.build_record(_args(host=True))
    assert record["ok"] is False
    assert any("lavaan is 0.7.3" in failure for failure in record["failures"])
    # the tests themselves passed; the version gate is what failed
    assert all(test["passed"] for test in record["tests"])


def test_build_record_host_mode_allow_version_mismatch(preflight, monkeypatch) -> None:
    monkeypatch.setattr(preflight.shutil, "which", lambda name: "/usr/bin/Rscript")
    monkeypatch.setattr(
        preflight,
        "_run_command",
        _fake_runner(
            preflight,
            versions={
                "r": "4.5.3",
                "lavaan": "0.7.3",
                "mirt": "1.48",
                "CDM": "8.3.14",
            },
        ),
    )
    record = preflight.build_record(_args(host=True, allow_version_mismatch=True))
    assert record["ok"] is True


def test_build_record_docker_mode_records_image_digest(preflight, monkeypatch) -> None:
    monkeypatch.setattr(preflight, "resolve_docker", lambda: ("unix:///sock", None))
    monkeypatch.setattr(
        preflight,
        "image_digest",
        lambda image, host: "sha256:" + "a" * 64,
    )
    monkeypatch.setattr(
        preflight,
        "_run_command",
        _fake_runner(
            preflight,
            versions={
                "r": "4.2.2",
                "lavaan": "0.6.14",
                "mirt": "1.40",
                "CDM": "8.2.6",
            },
        ),
    )
    record = preflight.build_record(_args())
    assert record["ok"] is True
    assert record["image"] == "edm-ars-sandbox:r3"
    assert record["image_digest"] == "sha256:" + "a" * 64
    assert record["docker_host"] == "unix:///sock"
    assert record["actual"]["lavaan"] == "0.6.14"


def test_build_record_missing_image_fails(preflight, monkeypatch) -> None:
    monkeypatch.setattr(preflight, "resolve_docker", lambda: (None, None))
    monkeypatch.setattr(preflight, "image_digest", lambda image, host: None)
    record = preflight.build_record(_args())
    assert record["ok"] is False
    assert any("is not available" in failure for failure in record["failures"])


def test_build_record_docker_unreachable_fails(preflight, monkeypatch) -> None:
    monkeypatch.setattr(
        preflight, "resolve_docker", lambda: (None, "the docker daemon is not reachable")
    )
    record = preflight.build_record(_args())
    assert record["ok"] is False
    assert any("docker daemon" in failure for failure in record["failures"])


def test_build_record_failing_test_fails_loudly(preflight, monkeypatch) -> None:
    monkeypatch.setattr(preflight.shutil, "which", lambda name: "/usr/bin/Rscript")
    monkeypatch.setattr(
        preflight,
        "_run_command",
        _fake_runner(
            preflight,
            versions={"r": "4.2.2", "lavaan": "0.6.14", "mirt": "1.40", "CDM": "8.2.6"},
            test_passed=False,
        ),
    )
    record = preflight.build_record(_args(host=True))
    assert record["ok"] is False
    assert any("assertion failed" in failure for failure in record["failures"])


# ---------------------------------------------------------------------------
# CLI behaviour
# ---------------------------------------------------------------------------


def test_main_returns_nonzero_and_prints_failure_block(preflight, monkeypatch, capsys) -> None:
    monkeypatch.setattr(
        preflight,
        "build_record",
        lambda args: {
            "ok": False,
            "mode": "docker",
            "image": "edm-ars-sandbox:r3",
            "failures": ["invariance_synthetic: scalar does not hold"],
            "tests": [
                {
                    "name": "invariance_synthetic",
                    "passed": False,
                    "failures": ["scalar does not hold"],
                }
            ],
            "expected": {"R": "4.2.2"},
            "actual": {},
        },
    )
    monkeypatch.setattr(preflight, "_print_summary", preflight._print_summary)
    code = preflight.main(["--image", "edm-ars-sandbox:r3"])
    captured = capsys.readouterr()
    assert code == 1
    assert "R PREFLIGHT FAILED" in captured.err


def test_main_returns_zero_on_success(preflight, monkeypatch) -> None:
    monkeypatch.setattr(
        preflight,
        "build_record",
        lambda args: {
            "ok": True,
            "mode": "docker",
            "image": "edm-ars-sandbox:r3",
            "failures": [],
            "tests": [],
            "expected": {"R": "4.2.2"},
            "actual": {"r": "4.2.2"},
        },
    )
    assert preflight.main(["--quiet"]) == 0


def test_main_writes_json_out(preflight, monkeypatch, tmp_path) -> None:
    record = {"ok": True, "mode": "host", "failures": [], "tests": []}
    monkeypatch.setattr(preflight, "build_record", lambda args: record)
    out_path = tmp_path / "preflight.json"
    assert preflight.main(["--json-out", str(out_path), "--quiet"]) == 0
    assert json.loads(out_path.read_text()) == record
