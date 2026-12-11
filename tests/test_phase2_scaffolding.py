"""Phase 2 scaffolding: the gap memo and the frozen protocol (brief section 8).

Neither module mechanises research judgement. What they mechanise is the
bookkeeping that stops an unchecked claim being called a gap, and the freeze
that stops a protocol following its results.
"""
from __future__ import annotations

import json

import pytest

from src.research.gap_discovery import (
    GAP_TYPES,
    GapMemo,
    GapMemoError,
    NearestNeighbour,
    coverage_replications,
    render_memo,
    summarise_gap_types,
)
from src.research.protocol import (
    PerformanceTarget,
    ProtocolError,
    SimulationProtocol,
    protocol_from_dict,
    render_protocol,
    verify_frozen,
)


def _neighbour(**over: object) -> NearestNeighbour:
    data: dict = {
        "citation": "Kim & Zubizarreta (ICML 2023)",
        "contribution": "nonparametric doubly robust fair CATE, iid data",
        "leaves_open": "cluster structure, individual vs cluster weighting",
        "resolves": "arXiv:2306.03625",
    }
    data.update(over)
    return NearestNeighbour(**data)  # type: ignore[arg-type]


def _memo(**over: object) -> GapMemo:
    data: dict = {
        "candidate_contribution": "nonparametric fair multilevel CATE for policies",
        "gap_type": "setting_transfer",
        "estimand": "individual-weighted multilevel CATE",
        "assumptions": ("no unmeasured cluster-level confounding",),
        "failure_evidence": "existing methods assume iid sampling",
        "nearest_neighbours": (_neighbour(),),
        "what_simulation_would_show": "coverage holds under 20% ICC",
        "what_real_data_would_show": "policy value improves on HSLS:09",
        "success_criteria": ("nominal coverage within MCSE",),
        "kill_criteria": ("bias exceeds 2x MCSE under null",),
        "when_the_new_method_should_not_win": ("iid, fully observed settings",),
    }
    data.update(over)
    return GapMemo(**data)  # type: ignore[arg-type]


class TestNearestNeighbour:
    def test_leaves_open_is_required(self) -> None:
        with pytest.raises(GapMemoError, match="leaves_open"):
            _neighbour(leaves_open="  ")

    def test_a_citation_is_required(self) -> None:
        with pytest.raises(GapMemoError, match="citation"):
            _neighbour(citation="")

    def test_a_contribution_is_required(self) -> None:
        with pytest.raises(GapMemoError, match="contribution"):
            _neighbour(contribution="")


class TestGapMemo:
    def test_a_complete_memo_is_valid(self) -> None:
        memo = _memo()
        assert memo.gap_type in GAP_TYPES
        assert memo.may_proceed is False, "nothing starts without sign-off"

    def test_no_nearest_neighbour_is_not_a_gap(self) -> None:
        with pytest.raises(GapMemoError, match="nearest_neighbours"):
            _memo(nearest_neighbours=())

    def test_an_unknown_gap_type_is_rejected(self) -> None:
        with pytest.raises(GapMemoError, match="gap_type"):
            _memo(gap_type="cool idea")

    def test_success_and_kill_criteria_are_both_required(self) -> None:
        with pytest.raises(GapMemoError, match="success_criteria"):
            _memo(success_criteria=())
        with pytest.raises(GapMemoError, match="kill_criteria"):
            _memo(kill_criteria=())

    def test_assumptions_are_required(self) -> None:
        with pytest.raises(GapMemoError, match="assumptions"):
            _memo(assumptions=())

    def test_an_approved_memo_may_proceed(self) -> None:
        assert _memo(sign_off="approved").may_proceed is True

    def test_easy_mode_types_are_marked(self) -> None:
        assert _memo(gap_type="neutral_comparison").is_easy_mode is True
        assert _memo(gap_type="new_estimand").is_easy_mode is False

    def test_the_memo_renders_its_evidence(self) -> None:
        text = render_memo(_memo())
        assert "leaves open" in text
        assert "Kim & Zubizarreta" in text
        assert "Kill criteria" in text

    def test_it_serialises(self) -> None:
        payload = json.loads(_memo().to_json())
        assert payload["nearest_neighbours"][0]["resolves"] == "arXiv:2306.03625"

    def test_type_counts(self) -> None:
        counts = summarise_gap_types([_memo(), _memo(gap_type="neutral_comparison")])
        assert counts["setting_transfer"] == 1
        assert counts["neutral_comparison"] == 1
        assert counts["new_estimand"] == 0


class TestReplicationArithmetic:
    def test_the_briefs_worked_example(self) -> None:
        """0.005 MCSE on 95% coverage needs about 1,900 replications."""
        assert coverage_replications(0.005, 0.95) == 1900

    def test_a_looser_target_needs_fewer(self) -> None:
        assert coverage_replications(0.01, 0.95) < 1900

    def test_it_rounds_up(self) -> None:
        # 1/(4*0.01**2) = 2500 exactly at p=0.5
        assert coverage_replications(0.01, 0.5) == 2500

    def test_bad_inputs_are_rejected(self) -> None:
        with pytest.raises(ValueError):
            coverage_replications(0.0, 0.95)
        with pytest.raises(ValueError):
            coverage_replications(0.005, 1.5)


def _protocol(**over: object) -> SimulationProtocol:
    data: dict = {
        "title": "Multilevel fair CATE: a neutral comparison",
        "gap_type": "neutral_comparison",
        "aims": "compare three estimators under cluster confounding",
        "data_generating_mechanism": "two-level normal model, ICC 0.05-0.30",
        "estimands": "individual- and cluster-weighted CATE",
        "methods": "A, B, C with cluster-robust SEs",
        "performance_measures": (PerformanceTarget("coverage", 0.005, 0.95),),
        "seeds": (42, 43),
        "software": "R 4.5.1",
        "gap_memo_sha256": "deadbeef",
    }
    data.update(over)
    return SimulationProtocol(**data)  # type: ignore[arg-type]


class TestProtocol:
    def test_a_complete_protocol_is_valid_and_sized(self) -> None:
        protocol = _protocol()
        assert protocol.replications == 1900

    def test_every_ademp_component_is_required(self) -> None:
        for name in ("aims", "data_generating_mechanism", "estimands", "methods"):
            with pytest.raises(ProtocolError, match=name):
                _protocol(**{name: " "})

    def test_no_performance_target_is_an_error(self) -> None:
        with pytest.raises(ProtocolError, match="performance_measures"):
            _protocol(performance_measures=())

    def test_seeds_are_required(self) -> None:
        with pytest.raises(ProtocolError, match="seeds"):
            _protocol(seeds=())

    def test_a_gap_memo_digest_is_required(self) -> None:
        with pytest.raises(ProtocolError, match="gap_memo_sha256"):
            _protocol(gap_memo_sha256="")


class TestFreeze:
    def test_the_digest_is_stable(self) -> None:
        assert _protocol().digest() == _protocol().digest()

    def test_editing_the_protocol_changes_the_digest(self) -> None:
        frozen = _protocol().digest()
        assert _protocol(seeds=(42,)).digest() != frozen

    def test_the_digest_is_sha256_hex(self) -> None:
        digest = _protocol().digest()
        assert len(digest) == 64 and all(c in "0123456789abcdef" for c in digest)

    def test_verify_frozen_accepts_the_right_digest(self) -> None:
        protocol = _protocol()
        assert verify_frozen(protocol, protocol.digest()) is True

    def test_verify_frozen_rejects_an_edit(self) -> None:
        frozen = _protocol().digest()
        assert verify_frozen(_protocol(aims="something else"), frozen) is False

    def test_the_frozen_record_carries_both(self) -> None:
        record = _protocol().frozen_record()
        assert record["protocol_sha256"] == _protocol().digest()
        assert record["protocol"]["gap_type"] == "neutral_comparison"

    def test_a_round_trip_preserves_the_digest(self) -> None:
        original = _protocol()
        rebuilt = protocol_from_dict(original.to_dict())
        assert rebuilt.digest() == original.digest()

    def test_the_rendered_protocol_ends_with_the_digest(self) -> None:
        protocol = _protocol()
        text = render_protocol(protocol)
        assert "ADEMP" not in text.split("## A - Aims")[0]
        assert protocol.digest() in text
        assert "Replications for the run:** 1900" in text
