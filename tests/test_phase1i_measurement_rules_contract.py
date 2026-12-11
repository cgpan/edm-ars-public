"""Round-5 measurement rules contract: CFA fit and DIF thresholds recorded.

Batch dev-B adjudication (verifier-a + verifier-b, all TRUE): the generated
analysis put OBSERVED fit values under rule-named keys (psy_interest r1:
fit_rule.cfi == fit.cfi == .9937) or omitted fit_rule entirely (psy_interest r3
/ psy_efficacy r2), and P5_dif recorded no threshold, so the Writer printed
observed values as thresholds ("both above the .994 threshold", "the .002
threshold"). ensure_measurement_rules records the certified thresholds under
explicit keys at every Analyst adoption; observed values stay in fit.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path
from types import SimpleNamespace

from src.analysis_output_contract import (
    DIF_RULE_THRESHOLDS,
    FIT_RULE_THRESHOLDS,
    ensure_measurement_rules,
)
from src.orchestrator import Orchestrator

ROOT = Path(__file__).resolve().parents[1]
BATCH = {
    "interest_r1": ROOT / "output" / "p1i_ho_psy_interest_identity_invariance_r1",
    "interest_r3": ROOT / "output" / "p1i_ho_psy_interest_identity_invariance_r3",
    "efficacy_r2": ROOT / "output" / "p1i_ho_psy_efficacy_calibration_r2",
}


def _recorded(cell: str) -> dict:
    path = BATCH[cell] / "results.json"
    if not path.is_file():
        raise FileNotFoundError(path)
    return json.loads(path.read_text(encoding="utf-8"))


def test_recorded_psy_interest_r1_fit_rule_is_thresholds_only() -> None:
    results = _recorded("interest_r1")
    before_fit = copy.deepcopy(results["measurement_results"]["P3_cfa"]["fit"])
    ensure_measurement_rules(results)
    block = results["measurement_results"]["P3_cfa"]
    assert block["fit"] == before_fit  # observed values untouched
    rule = block["fit_rule"]
    assert rule["thresholds"] == FIT_RULE_THRESHOLDS
    # The old bug: observed values duplicated under rule-named keys.
    for observed_key in ("cfi", "tli", "rmsea", "srmr"):
        assert observed_key not in rule
    # The .95 target applies to TLI too; .90 is the recorded adequate
    # fallback, not a replacement. TLI .9842 misses .95 but clears .90.
    assert rule["thresholds"]["tli"] == 0.95
    assert rule["thresholds"]["tli_adequate"] == 0.90
    # TLI .9842 clears BOTH the .95 target and the .90 adequate fallback; the
    # batch defect was that the Writer called .994 the threshold, not that TLI
    # failed the real .95 rule.
    assert rule["cfi_pass"] is True
    assert rule["tli_pass"] is True
    assert rule["tli_adequate_pass"] is True
    assert rule["rmsea_pass"] is False  # RMSEA .1141 > .06
    assert rule["srmr_pass"] is True
    assert rule["overall_pass"] is False
    # An existing sentence carrying both the .95 target and the .90 adequate
    # fallback is preserved rather than overwritten by the shorter wording.
    assert ".95" in rule["rule"] and ".90" in rule["rule"]
    assert rule["rule"] == (
        "CFI/TLI >= .95 (adequate >= .90), RMSEA <= .06, SRMR <= .08"
    )


def test_absent_fit_rule_is_created_in_every_psychometric_cell() -> None:
    for cell in ("interest_r3", "efficacy_r2"):
        results = _recorded(cell)
        assert results["measurement_results"]["P3_cfa"].get("fit_rule") is None
        ensure_measurement_rules(results)
        rule = results["measurement_results"]["P3_cfa"]["fit_rule"]
        assert rule["thresholds"] == FIT_RULE_THRESHOLDS
        for observed_key in ("cfi", "tli", "rmsea", "srmr"):
            assert observed_key not in rule
    efficacy = _recorded("efficacy_r2")
    ensure_measurement_rules(efficacy)
    rule = efficacy["measurement_results"]["P3_cfa"]["fit_rule"]
    # efficacy r2 fit: cfi .9997, tli .9990, rmsea .0581, srmr .0123.
    assert rule["cfi_pass"] is True
    assert rule["tli_pass"] is True
    assert rule["tli_adequate_pass"] is True
    assert rule["rmsea_pass"] is True
    assert rule["srmr_pass"] is True
    assert rule["overall_pass"] is True
    assert rule["rule"] == (
        "CFI >= .95; TLI >= .95 (adequate >= .90); RMSEA <= .06; SRMR <= .08"
    )


def test_p5_dif_rule_thresholds_are_recorded_and_items_untouched() -> None:
    results = _recorded("interest_r1")
    before = copy.deepcopy(results["measurement_results"]["P5_dif"])
    ensure_measurement_rules(results)
    after = results["measurement_results"]["P5_dif"]
    for group, block in after.items():
        assert block["items"] == before[group]["items"]
        assert block["n"] == before[group]["n"]
        assert block["groups"] == before[group]["groups"]
        assert block["rule"]["thresholds"] == DIF_RULE_THRESHOLDS
        # The R helper's sentence is preserved in the rule block.
        assert block["rule"]["rule"]
    assert after["X1SEX"]["flag_rule"] == before["X1SEX"]["flag_rule"]
    # Idempotent.
    once = copy.deepcopy(results)
    ensure_measurement_rules(results)
    assert results == once


def test_results_without_measurement_blocks_are_unchanged() -> None:
    payload = {"estimates": {"M1": {"att": 0.1}}, "measurement_results": {}}
    before = copy.deepcopy(payload)
    assert ensure_measurement_rules(payload) == before
    assert ensure_measurement_rules({"estimates": {}}) == {"estimates": {}}


def test_the_orchestrator_canonicaliser_records_the_rules(tmp_path: Path) -> None:
    results = _recorded("interest_r1")
    orchestrator = object.__new__(Orchestrator)
    orchestrator.ctx = SimpleNamespace(
        # Never the recorded folder: adoption steps write files there (1j: the
        # decision step's decision_overwrites.json landed in the 1i record).
        output_dir=str(tmp_path),
        data_report={},
        errors=[],
        results_object=None,
    )
    orchestrator.log = []
    orchestrator._log = lambda *args, **kwargs: orchestrator.log.append(
        " ".join(str(arg) for arg in args)
    )
    canonical = orchestrator._canonicalise_analysis_result(copy.deepcopy(results))
    assert canonical["measurement_results"]["P3_cfa"]["fit_rule"]["thresholds"] == (
        FIT_RULE_THRESHOLDS
    )
    assert canonical["measurement_results"]["P5_dif"]["X1SEX"]["rule"][
        "thresholds"
    ] == DIF_RULE_THRESHOLDS
