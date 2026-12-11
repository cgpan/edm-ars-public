"""Batch 54c (R7): the Analyst's unweighted-estimates block for a run registry.

When ``self.ctx.run_registry`` holds a run registry's record,
``Analyst._build_user_message_impl`` replaces the twelve-line replicate-weight
(BRR) block with one neutral unweighted-estimates block (class B, what the
Analyst is told). Without a run registry (including a stand-in context with no
``run_registry`` attribute), the message is byte for byte what it was before
batch 54c, pinned here by sha256 on three fixture specs. The
difference-in-differences branch returns before the block and is unchanged in
either case.

The pins cover the whole message for these three specs: the specs' JSON,
``_display_contract_block`` (for the HSLS spec, the signatures of its three
figure helpers; for the HSLS and ELS specs, the registry block of
``figure_contract``) and the positivity block, which is empty for all three.
A later batch that changes any part of the message these specs reach will fail
these pins and must re-pin them (a class-B change of an expected value). A
change that reaches only ``causal_soo`` or ``causal_itr`` messages, such as the
positivity block's text, is not caught here. An empty record (``{}``) counts as
no run registry, as in the rest of the batch, and a case pins that.

No model call, no network, and nothing is written to disk.
"""
from __future__ import annotations

import hashlib
import json
import types
from pathlib import Path
from types import SimpleNamespace

import pytest

from src import registry_resolver as rr
from src.agents.analyst import Analyst
from src.context import PipelineContext

ROOT = Path(__file__).resolve().parent.parent
FIXTURES = ROOT / "runs" / "fixtures"


@pytest.fixture(autouse=True)
def no_run_registry_left_active():
    """A test that leaves a run registry active fails (the note's point 4)."""
    assert rr.active() is None, "a run registry was active before this test began"
    yield
    left = rr.active()
    if left is not None:
        rr._ACTIVE = None
        pytest.fail("this test left a run registry active (run folder " + left.run_dir + ")")


#: Sha256 hex digests of Analyst._build_user_message(...) encoded as UTF-8,
#: computed by the supervising engineer (not by the author of this test) on
#: branch b123 at 298fb14 with no run registry.
PINNED: dict[str, str] = {
    "spec_ho_pred_college_application": "93567ae2f59d4c5b2dfd81cc6070ba557260ff50330a228382a5a0e19e3c926e",
    "spec_psy_els_mathse_calibration": "ad25a4ae3bb603c0fbd9fcfa5d9648720f4e679cae1617170741939887301d01",
    "spec_did_ses_gap": "57ebfa162bb5a776849bad43a831ad2e9cda64e647d58c2fe50d9b97a45eb36c",
}

NON_DID_SPECS: tuple[str, ...] = (
    "spec_ho_pred_college_application",
    "spec_psy_els_mathse_calibration",
)

RUN_REGISTRY: dict[str, str] = {
    "path": "registry.yaml",
    "sha256": "0" * 64,
    "source": "gen_demo.yaml",
}

UNWEIGHTED_SENTENCE = (
    "UNWEIGHTED ESTIMATES: this run's registry declares no replicate weights, "
    "so no weighted or replicate-variance estimate is made. Never call the "
    "unweighted analytic sample representative of a population."
)

BRR_LINES: tuple[str, ...] = (
    "WEIGHTED DESCRIPTIVES WITH BRR STANDARD ERRORS (section 6/Q30; every HSLS spec):",
    "  analytic_input.csv carries the source row key and the replicate",
    "  family that matches the analysis wave; data_manifest.json ['brr']",
    "  names family, full_sample_weight, row_key and replicate_columns.",
    "  Compute every weighted population descriptor with",
    "  analysis_helpers.table1_brr(frame, variables, weight_col=...,",
    "  replicate_columns=..., group_col=...) (or weighted_mean_brr for a",
    "  single scalar) and save results['table1_brr'] = the payload.",
    "  The payload is a record only: no table of the paper prints it, so",
    "  never call it Table 1 and never write that a table reports it.",
    "  State the weight and the replicate family in Methods; never call an",
    "  unweighted analytic sample nationally representative.",
)


def squeezed(phrase: str) -> str:
    return "".join(phrase.split())


def _load_spec(spec_name: str) -> dict:
    with (FIXTURES / f"{spec_name}.json").open(encoding="utf-8") as handle:
        return json.load(handle)


def _build_with_ctx(spec_name: str, ctx: SimpleNamespace | PipelineContext) -> str:
    spec = _load_spec(spec_name)
    fake = SimpleNamespace(
        ctx=ctx,
        config={"pipeline": {"mlp_enabled": True}, "class_imbalance": {}},
        MAX_RETRIES=3,
    )
    fake._build_user_message_impl = types.MethodType(
        Analyst._build_user_message_impl, fake
    )
    fake._display_contract_block = types.MethodType(
        Analyst._display_contract_block, fake
    )
    return Analyst._build_user_message(
        fake, {"note": "a fixed data report for the pins"}, spec, None
    )


def message(spec_name: str, run_registry: dict | None = None) -> str:
    ctx = SimpleNamespace(
        output_dir="/nonexistent/edmars-54c-pins",
        run_registry=run_registry,
    )
    return _build_with_ctx(spec_name, ctx)


def message_digest(spec_name: str) -> str:
    return hashlib.sha256(message(spec_name).encode("utf-8")).hexdigest()


def extract_weighting_block(text: str) -> str:
    """The lines between the blank line after DECISION THRESHOLD and - smote_random_state."""
    end = text.index("\n- smote_random_state:")
    start = text.rindex("\n\n", 0, end) + 2
    return text[start:end]


class TestPinnedMessagesWithoutRunRegistry:
    @pytest.mark.parametrize("spec_name", tuple(PINNED))
    def test_message_matches_pinned_digest(self, spec_name: str) -> None:
        assert message_digest(spec_name) == PINNED[spec_name]

    @pytest.mark.parametrize("spec_name", tuple(PINNED))
    def test_context_without_run_registry_attribute_matches_pin(
        self, spec_name: str
    ) -> None:
        ctx = SimpleNamespace(output_dir="/nonexistent/edmars-54c-pins")
        text = _build_with_ctx(spec_name, ctx)
        assert hashlib.sha256(text.encode("utf-8")).hexdigest() == PINNED[spec_name]

    @pytest.mark.parametrize("spec_name", NON_DID_SPECS)
    def test_empty_run_registry_matches_pin(self, spec_name: str) -> None:
        text = message(spec_name, run_registry={})
        assert hashlib.sha256(text.encode("utf-8")).hexdigest() == PINNED[spec_name]


class TestRunRegistryReplacesBrrBlock:
    @pytest.mark.parametrize("spec_name", NON_DID_SPECS)
    def test_unweighted_block_words_and_layout(self, spec_name: str) -> None:
        text = message(spec_name, run_registry=RUN_REGISTRY)
        assert squeezed(UNWEIGHTED_SENTENCE) in squeezed(text)
        new_block = extract_weighting_block(text)
        assert squeezed(new_block) == squeezed(UNWEIGHTED_SENTENCE)
        assert " ".join(new_block.split()) == UNWEIGHTED_SENTENCE
        assert not new_block.endswith("\n")
        lines = new_block.splitlines()
        assert len(lines) >= 2
        assert lines[0].startswith("UNWEIGHTED ESTIMATES:")
        assert all(
            line.startswith("  ") and not line.startswith("   ")
            for line in lines[1:]
        )

    @pytest.mark.parametrize("spec_name", NON_DID_SPECS)
    def test_none_of_the_twelve_brr_lines_appear(self, spec_name: str) -> None:
        text = message(spec_name, run_registry=RUN_REGISTRY)
        assert len(BRR_LINES) == 12
        assert BRR_LINES[0].startswith("WEIGHTED DESCRIPTIVES WITH BRR STANDARD ERRORS")
        assert "table1_brr" in BRR_LINES[5]
        for line in BRR_LINES:
            assert line not in text
        block = extract_weighting_block(text)
        assert "WEIGHTED DESCRIPTIVES WITH BRR STANDARD ERRORS" not in block
        assert "table1_brr" not in block

    @pytest.mark.parametrize("spec_name", NON_DID_SPECS)
    def test_everything_outside_the_block_is_unchanged(self, spec_name: str) -> None:
        without_reg = message(spec_name)
        with_reg = message(spec_name, run_registry=RUN_REGISTRY)
        old_block = "\n".join(BRR_LINES)
        new_block = extract_weighting_block(with_reg)
        assert extract_weighting_block(without_reg) == old_block
        assert squeezed(new_block) == squeezed(UNWEIGHTED_SENTENCE)
        assert " ".join(new_block.split()) == UNWEIGHTED_SENTENCE
        assert not new_block.endswith("\n")
        assert with_reg.count(new_block) == 1
        assert with_reg.replace(new_block, old_block, 1) == without_reg


class TestDifferenceInDifferencesUnchanged:
    def test_did_message_is_same_with_and_without_run_registry_and_matches_pin(
        self,
    ) -> None:
        without_reg = message("spec_did_ses_gap")
        with_reg = message("spec_did_ses_gap", run_registry=RUN_REGISTRY)
        assert with_reg == without_reg
        assert message_digest("spec_did_ses_gap") == PINNED["spec_did_ses_gap"]
        assert (
            hashlib.sha256(with_reg.encode("utf-8")).hexdigest()
            == PINNED["spec_did_ses_gap"]
        )
        assert "UNWEIGHTED ESTIMATES:" not in with_reg


class TestWithRealPipelineContext:
    def test_real_pipeline_context_with_and_without_run_registry(self) -> None:
        spec_name = "spec_ho_pred_college_application"
        ctx_with_reg = PipelineContext(
            dataset_name="gen_demo",
            raw_data_path="/nonexistent/raw",
            output_dir="/nonexistent/edmars-54c-pins",
            run_registry=RUN_REGISTRY,
        )
        with_reg = _build_with_ctx(spec_name, ctx_with_reg)
        assert with_reg == message(spec_name, run_registry=RUN_REGISTRY)
        new_block = extract_weighting_block(with_reg)
        assert squeezed(new_block) == squeezed(UNWEIGHTED_SENTENCE)
        assert " ".join(new_block.split()) == UNWEIGHTED_SENTENCE
        assert not new_block.endswith("\n")

        ctx_without_reg = PipelineContext(
            dataset_name="gen_demo",
            raw_data_path="/nonexistent/raw",
            output_dir="/nonexistent/edmars-54c-pins",
        )
        without_reg = _build_with_ctx(spec_name, ctx_without_reg)
        assert (
            hashlib.sha256(without_reg.encode("utf-8")).hexdigest()
            == PINNED[spec_name]
        )
