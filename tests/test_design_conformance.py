"""Design conformance (audit issue 3; corrected by Phase 1d F22).

The HSLS:09 public extract DOES carry its student analysis weights and the 200
BRR replicate weights per family; STRAT_ID and psu are suppressed, and BRR
variance does not need them. The registry's old "no usable weight" declaration
was false and is corrected here (F22, owner-approved). These tests pin the
corrected declarations, the checks, and the cases where they must stay silent.
"""
from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from src.design_conformance import (
    check_design_claims,
    describe_design,
    load_design,
)

REGISTRY_DIR = Path(__file__).parent.parent / "data_registry" / "datasets"


def _registry(name: str) -> dict:
    return yaml.safe_load((REGISTRY_DIR / f"{name}.yaml").read_text())


@pytest.fixture(scope="module")
def hsls() -> dict:
    return _registry("hsls09_public")


@pytest.fixture(scope="module")
def els() -> dict:
    return _registry("els_2002")


class TestDeclarationsExist:
    def test_hsls_declares_student_weights_and_brr_replicates(
        self, hsls: dict
    ) -> None:
        """F22 correction: the extract carries W1STUDENT and 200 BRR replicates."""
        design = load_design(hsls)
        assert design is not None
        assert design["weights"]["available"] is True
        assert "W1STUDENT" in design["weights"]["variables"]
        assert "f22" in design["weights"]["reason"].lower()
        replicate = design["replicate_weights"]
        assert replicate["available"] is True
        assert replicate["n_replicates"] == 200
        assert replicate["type"] == "BRR"
        assert replicate["variance_formula"].startswith("var(")
        provenance = " ".join(
            str(item.get("url", ""))
            for item in design["weights"]["provenance"]
        )
        assert "2015036_student.pdf" in provenance
        assert "2020004.pdf" in provenance

    def test_hsls_declares_the_reconstruction_and_its_unvalidated_status(
        self, hsls: dict
    ) -> None:
        cluster = load_design(hsls)["cluster"]
        assert cluster["available"] is False
        assert cluster["reconstructed_by"] == "reconstruct_school_ids"
        assert len(cluster["reconstructed_from"]) == 7
        assert cluster["validated_against_ground_truth"] is False

    def test_els_declares_a_real_cluster_id(self, els: dict) -> None:
        cluster = load_design(els)["cluster"]
        assert cluster["available"] is True
        assert cluster["id_variable"] == "F1SCH_ID"
        assert cluster["validated_against_ground_truth"] is True

    def test_every_core_field_is_present(self, hsls: dict) -> None:
        design = load_design(hsls)
        for key in (
            "weights",
            "strata",
            "psu",
            "replicate_weights",
            "cluster",
            "default_stance",
        ):
            assert key in design


class TestWeightClaims:
    def test_a_weighted_claim_is_no_longer_flagged_after_f22(
        self, hsls: dict
    ) -> None:
        """The extract has BRR replicate weights, so a weighted claim is supportable."""
        report = check_design_claims(
            "We report survey-weighted prevalence estimates with BRR standard errors.",
            hsls,
        )
        codes = [f.code for f in report.findings]
        assert "DESIGN_WEIGHT_CLAIM_UNSUPPORTED" not in codes

    def test_brr_standard_error_claim_is_supported(self, hsls: dict) -> None:
        report = check_design_claims(
            "Standard errors are design-based and use the BRR replicate weights.",
            hsls,
        )
        assert not any(
            f.code == "DESIGN_WEIGHT_CLAIM_UNSUPPORTED" for f in report.findings
        )

    def test_a_weighted_claim_without_declared_weights_is_still_flagged(
        self,
    ) -> None:
        """The check itself is unchanged; only the false declaration was corrected."""
        registry = {
            "survey_design": {
                "weights": {"available": False, "reason": "no weight variable"},
                "cluster": {"available": False},
            }
        }
        report = check_design_claims(
            "We report survey-weighted prevalence estimates.", registry
        )
        assert any(
            f.code == "DESIGN_WEIGHT_CLAIM_UNSUPPORTED" for f in report.findings
        )

    def test_design_based_standard_error_without_weights_is_still_flagged(
        self,
    ) -> None:
        registry = {
            "survey_design": {
                "weights": {"available": False, "reason": "no weight variable"},
                "cluster": {"available": False},
            }
        }
        report = check_design_claims(
            "Standard errors are design-based and account for stratification.",
            registry,
        )
        assert any(
            f.code == "DESIGN_WEIGHT_CLAIM_UNSUPPORTED" for f in report.findings
        )

    def test_discussing_weights_as_a_limitation_is_not_flagged(
        self, hsls: dict
    ) -> None:
        """The false positive that would make the check useless."""
        report = check_design_claims(
            "The estimates are unweighted and should not be read as population "
            "representative of the national cohort.",
            hsls,
        )
        assert report.findings == []

    def test_an_undescribed_claim_passes(self, hsls: dict) -> None:
        assert check_design_claims("The model achieves a lower RMSE.", hsls).ok


class TestClusterClaims:
    def test_cluster_robust_claim_on_hsls_is_allowed_by_the_reconstruction(
        self, hsls: dict
    ) -> None:
        # A reconstruction IS declared, so the claim is supportable -- but the
        # paper still has to say the clusters are approximate, which is what
        # the ICC rule below enforces.
        report = check_design_claims(
            "We use cluster-robust standard errors.", hsls
        )
        assert not any(
            f.code == "DESIGN_CLUSTER_CLAIM_UNSUPPORTED" for f in report.findings
        )

    def test_cluster_claim_without_any_cluster_information_is_flagged(self) -> None:
        registry = {
            "survey_design": {
                "weights": {"available": False},
                "cluster": {"available": False},
            }
        }
        report = check_design_claims("We report cluster-robust estimates.", registry)
        assert any(
            f.code == "DESIGN_CLUSTER_CLAIM_UNSUPPORTED" for f in report.findings
        )


class TestIccClaims:
    def test_negligible_icc_without_a_cluster_count_is_flagged(
        self, hsls: dict
    ) -> None:
        report = check_design_claims(
            "The ICC is 0.03, which is negligible.", hsls
        )
        assert any(
            f.code == "DESIGN_ICC_WITHOUT_CLUSTER_COUNT" for f in report.findings
        )

    def test_icc_on_reconstructed_clusters_is_flagged(self, hsls: dict) -> None:
        report = check_design_claims(
            "Across 948 school clusters the ICC is 0.03, a negligible ICC.",
            hsls,
        )
        codes = [f.code for f in report.findings]
        assert "DESIGN_ICC_ON_RECONSTRUCTED_CLUSTERS" in codes
        assert "DESIGN_ICC_WITHOUT_CLUSTER_COUNT" not in codes

    def test_the_same_claim_on_validated_clusters_is_clean(self, els: dict) -> None:
        report = check_design_claims(
            "Across 752 school clusters the ICC is 0.03, which is negligible.",
            els,
        )
        assert report.findings == []


class TestSilence:
    def test_an_undeclared_registry_produces_no_findings(self) -> None:
        report = check_design_claims("We report survey-weighted estimates.", {})
        assert report.findings == []
        assert report.declared is False

    def test_none_registry_is_safe(self) -> None:
        assert check_design_claims("anything", None).ok

    def test_describe_design_is_prompt_ready(self, hsls: dict) -> None:
        text = describe_design(load_design(hsls))
        assert "NOT available" in text
        assert "NOT validated against true membership" in text

    def test_describe_design_handles_absence(self) -> None:
        assert "No survey design" in describe_design(None)
