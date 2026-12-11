"""Regression: the orchestrator must pass finalize's Phase 1e facts to the gate.

The Phase 1e n=30 batch ran with the gate wired in src/release.py but the
orchestrator call site passed only the Phase 1d flags, so released papers kept
code_identifier_in_prose / required_display_missing facts. This source-level
test keeps the call site honest.

Phase 1f section 2.2 replaced the keyword-splat with a single observation
mapping so the SAME observations can be re-checked by the "released means no
fact" invariant. The guarantee this file protects is unchanged and now
stronger: finalize's facts must reach decide_release, and the invariant must
re-read the identical mapping.
"""
from __future__ import annotations

import inspect

from src import orchestrator


def _verifying_source() -> str:
    return inspect.getsource(orchestrator.Orchestrator._run_verifying)


def test_verifying_stage_feeds_finalize_observations_to_decide_release() -> None:
    source = _verifying_source()
    assert "observations_from_finalize" in source
    update_at = source.index("observations.update(finalize_observations)")
    call_at = source.index("decision = decide_release(**observations)")
    assert update_at < call_at, (
        "finalize observations must be merged into the observation mapping "
        "BEFORE decide_release reads it"
    )


def test_release_invariant_checks_the_same_observation_mapping() -> None:
    source = _verifying_source()
    call_at = source.index("decision = decide_release(**observations)")
    invariant_at = source.index("release_invariant_violations(", call_at)
    assert call_at < invariant_at
    assert "ReleaseInvariantError" in source
    assert "raise invariant_error" in source


def test_released_means_no_fact_is_recorded_in_run_status() -> None:
    source = _verifying_source()
    assert '"release_invariant"' in source
    assert '"violations": invariant_violations' in source
