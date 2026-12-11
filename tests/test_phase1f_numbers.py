"""Phase 1f section 6 / Q33: value-aware integer rendering and the PDF scan."""
from __future__ import annotations

from src import numbers as number_module
from src.number_audit import _audit_pdf_count_decimals
from src.numbers import inventory


def test_json_integer_renders_as_a_count() -> None:
    entries = {entry.key: entry for entry in inventory({"n_students": 17335, "seed": 42})}
    assert entries["results.n_students"].kind == number_module.COUNT
    assert entries["results.n_students"].rendered == "17{,}335"
    assert entries["results.seed"].kind == number_module.COUNT
    assert entries["results.seed"].rendered == "42"


def test_integral_float_on_a_non_statistic_key_is_a_count() -> None:
    entries = {entry.key: entry for entry in inventory({"participant_flow": {"dropped": 10615.0}})}
    entry = entries["results.participant_flow.dropped"]
    assert entry.kind == number_module.COUNT
    assert entry.rendered == "10{,}615"


def test_integral_float_on_a_fixed_precision_key_stays_a_statistic() -> None:
    entries = {entry.key: entry for entry in inventory({"delta": 0.0, "auc": 1.0})}
    assert entries["results.delta"].kind != number_module.COUNT
    assert entries["results.auc"].kind != number_module.COUNT


def test_degrees_of_freedom_is_a_count() -> None:
    entries = {
        entry.key: entry
        for entry in inventory({"measurement_results": {"fit": {"df": 26.0}}})
    }
    assert entries["results.measurement_results.fit.df"].kind == number_module.COUNT
    assert entries["results.measurement_results.fit.df"].rendered == "26"


def test_item_count_per_factor_is_a_count() -> None:
    entries = {
        entry.key: entry
        for entry in inventory({"P2_omega": {"items_per_factor": {"EFF": 4.0}}})
    }
    entry = entries["results.P2_omega.items_per_factor.EFF"]
    assert entry.kind == number_module.COUNT
    assert entry.rendered == "4"


def test_pdf_scan_flags_a_count_printed_as_decimal() -> None:
    entries = [
        {"key": "k1", "kind": number_module.COUNT, "rendered": "1{,}004", "value": 1004.0},
        {"key": "k2", "kind": number_module.GENERAL, "rendered": "120.00", "value": 120.0},
    ]
    pages = [
        "The sample included 1,004.00 students. The mean score was 120.00 in the "
        "treated group."
    ]
    findings = _audit_pdf_count_decimals(pages, entries)
    assert len(findings) == 1
    assert findings[0]["code"] == "count_as_decimal"
    assert "1,004.00" in findings[0]["snippet"]


def test_pdf_scan_does_not_flag_a_statistic() -> None:
    entries = [{"key": "k", "kind": number_module.GENERAL, "rendered": "120.00", "value": 120.0}]
    findings = _audit_pdf_count_decimals(
        ["The mean score was 120.00 in the treated group."], entries
    )
    assert findings == []
