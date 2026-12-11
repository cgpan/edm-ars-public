"""Conformance between a manuscript's design claims and the declared design.

The audit (issue 3) found that nothing in the pipeline checked whether survey
weights or clustering were handled: weights are structurally excluded by the
dataset registries, yet a paper could still say "survey-weighted" and nothing
contradicted it, and a "negligible ICC" claim could be built on a pseudo-cluster
reconstruction that was never validated against ground truth.

This module is the deterministic half of the fix: dataset registries now carry a
survey_design block, and these functions check what the manuscript claims
against what the data actually supports. They are pure -- text and a mapping in,
findings out -- so every rule is testable without a model or a run.

Nothing here blocks a release. False-positive cost is real (a paper may discuss
weights as a limitation rather than use them), so findings are advisory until
somebody measures the rate.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Optional

#: Phrases that assert a weighted / population-representative inference.
_WEIGHT_CLAIM = re.compile(
    r"\b(?:survey[- ]weighted|weighted (?:estimate|estimates|analysis|regression|"
    r"prevalence|proportion)|population[- ]representative|nationally "
    r"representative|design[- ]based\b|"
    r"sampling weights? (?:were|was) applied)\b",
    re.IGNORECASE,
)

#: A negation cue within this many characters BEFORE a match means the
#: manuscript is describing what it did not do. "Survey weights are not
#: available, so estimates are unweighted and not population representative"
#: contains both a weight word and "population representative", and flagging
#: it would be exactly the false positive that gets a check switched off.
_NEGATION_WINDOW = 90
_NEGATION = re.compile(
    r"\b(?:not|no|none|never|cannot|can't|unable|unweighted|"
    r"without|unsupported|unavailable|absent|lacks?)\b",
    re.IGNORECASE,
)


#: A sentence that describes a hypothetical/future analysis is not a claim
#: about the reported inference ("A design-based analysis, once a row-keyed
#: extract is available, would let ..."). The independent sample of this
#: fact's hits found 4/36 false positives of exactly this shape: the ELS
#: calibration cells' explicit disclaimers.
_CONDITIONAL = re.compile(
    r"\b(?:would|could|if|once|when|future|planned|should be read|"
    r"were available|is available|becomes available|may be possible)\b",
    re.IGNORECASE,
)
#: A sentence that explicitly withholds the claim: an explicit disclaimer must
#: not fire even when the same paragraph discusses the unavailable weights.
_DISCLAIMER = re.compile(
    r"(?:"
    r"no\s+[^.]{0,60}?(?:representativeness|representative)\s+claim"
    r"|makes?\s+no\s+[^.]{0,60}?claim"
    r"|not\s+(?:the\s+)?(?:nationally|national|population|survey)[^.]{0,20}representative"
    r"|no\s+(?:weighted|design-based|survey-weighted)[^.]{0,60}?(?:reported|used|applied|estimate)"
    r"|(?:is|are)\s+unweighted"
    r"|unweighted\s+estimates?"
    r"|cannot\s+be\s+(?:used|aligned|applied)"
    r")",
    re.IGNORECASE,
)
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")

#: Batch 69 (B69-5d / Audit N4 / S4): generated-run disclaimer & third-party
#: survey-literature background helpers (active only under registry_resolver).
_GENERATED_EXTRA_DISCLAIMER = re.compile(
    r"\b(?:this\s+study|we)\s+(?:do|does)\s+not\s+(?:provide|offer|estimate|produce)\b",
    re.IGNORECASE,
)
_GENERAL_SURVEY_BG_RE = re.compile(
    r"\b(?:large[- ]scale|international|cross[- ]national|national\s+and\s+international|"
    r"educational|major|public[- ]use)\s+(?:surveys?|assessments?|studies|programs?|programmes?)\b"
    r"|\\textcite\s*\{[^{}]+\}",
    re.IGNORECASE,
)
_CURRENT_STUDY_TOKEN_RE = re.compile(
    r"\b(?:this\s+(?:study|sample|cohort|assessment|extract)|the\s+present\s+study|"
    r"our\s+(?:study|sample|cohort|analysis|estimates?|results?|findings?|data|model)|"
    r"we\s+(?:analyze|analyse|estimate|use|obtain|report|draw|fit|compute)|"
    r"these\s+(?:estimates?|results?|findings?|inferences?)|"
    r"the\s+(?:[a-z-]+\s+)?(?:estimates?|results?|findings?|inferences?)\s+(?:are|is|represent|provide)\b|"
    r"the\s+analytic\s+sample|here)\b",
    re.IGNORECASE,
)


def is_exempt_generated_weight_sentence(
    text: str, match_start: int, match_end: int
) -> bool:
    """True when a weight/national match in a generated manuscript is a disclaimer or generic literature background."""
    window = text[max(0, match_start - _NEGATION_WINDOW): match_end]
    if _NEGATION.search(window):
        return True
    sentence_start, sentence_end = _sentence_span(text, match_start)
    sent = text[sentence_start:sentence_end]
    if _CONDITIONAL.search(sent):
        return True
    paragraph_start, paragraph_end = _paragraph_span(text, match_start)
    para = text[paragraph_start:paragraph_end]
    if _DISCLAIMER.search(para) or _GENERATED_EXTRA_DISCLAIMER.search(para):
        return True
    if (
        (_DISCLAIMER.search(text) or _GENERATED_EXTRA_DISCLAIMER.search(text))
        and _GENERAL_SURVEY_BG_RE.search(sent)
        and not _CURRENT_STUDY_TOKEN_RE.search(sent)
    ):
        return True
    return False


def _sentence_span(text: str, position: int) -> tuple[int, int]:
    paragraph_start = text.rfind("\n\n", 0, position)
    paragraph_start = 0 if paragraph_start < 0 else paragraph_start + 2
    paragraph_end = text.find("\n\n", position)
    paragraph_end = len(text) if paragraph_end < 0 else paragraph_end
    offset = paragraph_start
    for sentence in _SENTENCE_SPLIT.split(text[paragraph_start:paragraph_end]):
        if offset <= position < offset + len(sentence) + 1:
            return offset, offset + len(sentence)
        offset += len(sentence) + 1
    return paragraph_start, paragraph_end


def _paragraph_span(text: str, position: int) -> tuple[int, int]:
    start = text.rfind("\n\n", 0, position)
    start = 0 if start < 0 else start + 2
    end = text.find("\n\n", position)
    return start, (len(text) if end < 0 else end)


def _claim_present(pattern: "re.Pattern[str]", text: str) -> bool:
    """True when *text* ASSERTS the claim, ignoring disclaimers/hypotheticals.

    Phase 1h section 1 fix rule (independent label sample: 4/36 hits false):
    the ELS calibration cells explicitly withhold the claim ("No national-
    representativeness claim is made ... no weighted or replicate-weighted
    estimate is reported") and still fired because the 1g matcher only looked
    for a negation cue in the 90 characters before a word match. The claim is
    unsupported only when the text asserts representativeness/weighting the
    declared design cannot support: a negation cue in the matching window, a
    conditional/future sentence, or an explicit disclaimer in the same
    paragraph means it does not.
    """
    from src import registry_resolver

    gen_active = registry_resolver.active() is not None
    scan_text = re.sub(r"(?<!\\)%[^\n]*", "", text) if gen_active else text
    for match in pattern.finditer(scan_text):
        if gen_active and pattern is _WEIGHT_CLAIM:
            if is_exempt_generated_weight_sentence(scan_text, match.start(), match.end()):
                continue
            return True
        window = scan_text[max(0, match.start() - _NEGATION_WINDOW): match.end()]
        if _NEGATION.search(window):
            continue
        sentence_start, sentence_end = _sentence_span(scan_text, match.start())
        if _CONDITIONAL.search(scan_text[sentence_start:sentence_end]):
            continue
        paragraph_start, paragraph_end = _paragraph_span(scan_text, match.start())
        if _DISCLAIMER.search(scan_text[paragraph_start:paragraph_end]):
            continue
        return True
    return False

#: Phrases that assert the clustering was accounted for.
_CLUSTER_CLAIM = re.compile(
    r"\b(?:cluster[- ]robust|clustered (?:standard error|bootstrap|variance)|"
    r"accounts? for (?:the )?(?:school[- ]level )?clustering|"
    r"adjust(?:ed)? (?:the )?standard errors? for clustering)\b",
    re.IGNORECASE,
)

#: The specific claim the HSLS skill used to encourage.
_NEGLIGIBLE_ICC = re.compile(
    r"\bnegligible\s+ICC\b|\bICC\s*(?:is|=|<)\s*0?\.0[0-9]", re.IGNORECASE
)

_ICC_MENTION = re.compile(r"\bICC\b|intraclass correlation", re.IGNORECASE)

#: A cluster count stated in the prose, e.g. "948 school clusters".
_CLUSTER_COUNT = re.compile(
    r"(\d{2,6})\s*(?:school |school-level |pseudo-)?(?:clusters?|schools)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class DesignFinding:
    """One mismatch between a claim and the declared design."""

    code: str
    severity: str
    detail: str

    def to_dict(self) -> dict[str, Any]:
        return {"code": self.code, "severity": self.severity, "detail": self.detail}


@dataclass
class DesignReport:
    findings: list[DesignFinding] = field(default_factory=list)
    declared: bool = False
    dataset: Optional[str] = None

    @property
    def ok(self) -> bool:
        return not self.findings

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "declared": self.declared,
            "dataset": self.dataset,
            "findings": [f.to_dict() for f in self.findings],
        }


def load_design(registry: Optional[dict[str, Any]]) -> Optional[dict[str, Any]]:
    """The survey_design block of a dataset registry, or None."""
    if not isinstance(registry, dict):
        return None
    design = registry.get("survey_design")
    return design if isinstance(design, dict) else None


def _available(design: dict[str, Any], key: str) -> bool:
    block = design.get(key)
    return bool(isinstance(block, dict) and block.get("available"))


def check_design_claims(
    paper_text: str,
    registry: Optional[dict[str, Any]],
    *,
    dataset: Optional[str] = None,
) -> DesignReport:
    """Check a manuscript's design claims against a dataset's declared design.

    Three rules, each the one the audit named:

    1. a weighted or population-representative claim when the file carries no
       weights is unsupported;
    2. a cluster-robust claim when the file carries no cluster identifier and
       no reconstruction is declared is unsupported;
    3. "negligible ICC" when the file has no validated cluster identifier needs
       the cluster count stated in the same manuscript, because the claim rests
       on a reconstruction whose membership was never verified.

    A registry with no survey_design block is reported as declared=False and
    produces no findings: the check cannot know, and inventing a requirement
    out of silence is how a house rule gets a bad reputation.
    """
    design = load_design(registry)
    report = DesignReport(declared=design is not None, dataset=dataset)
    if design is None:
        return report
    text = paper_text or ""

    if _claim_present(_WEIGHT_CLAIM, text) and not _available(design, "weights"):
        reason = ((design.get("weights") or {}).get("reason") or "").strip()
        report.findings.append(
            DesignFinding(
                code="DESIGN_WEIGHT_CLAIM_UNSUPPORTED",
                severity="critical",
                detail=(
                    "the manuscript claims a weighted or population-representative "
                    "inference, but the declared design for this dataset has no "
                    "usable weight variable. State the claim as unsupported, or "
                    "remove it." + (f" Declared reason: {reason}" if reason else "")
                ),
            )
        )

    cluster_block = design.get("cluster") or {}
    cluster_usable = _available(design, "cluster") or bool(
        cluster_block.get("reconstructed_by")
    )
    if _claim_present(_CLUSTER_CLAIM, text) and not cluster_usable:
        report.findings.append(
            DesignFinding(
                code="DESIGN_CLUSTER_CLAIM_UNSUPPORTED",
                severity="critical",
                detail=(
                    "the manuscript claims clustered standard errors, but the "
                    "declared design for this dataset has neither a cluster "
                    "identifier nor a declared reconstruction."
                ),
            )
        )

    if _NEGLIGIBLE_ICC.search(text) and _ICC_MENTION.search(text):
        count_match = _CLUSTER_COUNT.search(text)
        validated = bool(cluster_block.get("validated_against_ground_truth"))
        if not count_match:
            report.findings.append(
                DesignFinding(
                    code="DESIGN_ICC_WITHOUT_CLUSTER_COUNT",
                    severity="major",
                    detail=(
                        "the manuscript draws a conclusion from a negligible ICC "
                        "without stating how many clusters produced it. The ICC is "
                        "only as meaningful as the cluster definition behind it; "
                        "report the count and its provenance."
                    ),
                )
            )
        if not validated and cluster_block.get("reconstructed_by"):
            report.findings.append(
                DesignFinding(
                    code="DESIGN_ICC_ON_RECONSTRUCTED_CLUSTERS",
                    severity="major",
                    detail=(
                        "the ICC rests on clusters reconstructed by "
                        + str(cluster_block.get("reconstructed_by"))
                        + ", which the declared design says cannot be validated "
                        "against true membership. Any ICC-derived conclusion must "
                        "say so."
                    ),
                )
            )
    return report


def describe_design(design: Optional[dict[str, Any]]) -> str:
    """One-paragraph, prompt-ready description of a declared design.

    Injected into the DataEngineer/Analyst context so the constraint arrives
    with the variables rather than as a rule to remember.
    """
    if not design:
        return "No survey design is declared for this dataset."
    lines = ["Declared survey design for this dataset:"]
    for key, label in (
        ("weights", "weight variable"),
        ("strata", "strata"),
        ("psu", "PSU"),
        ("replicate_weights", "replicate weights"),
    ):
        block = design.get(key) or {}
        state = "available" if block.get("available") else "NOT available"
        lines.append(f"  - {label}: {state}")
    cluster = design.get("cluster") or {}
    if cluster.get("available"):
        lines.append(f"  - cluster id: {cluster.get('id_variable')} (real)")
    elif cluster.get("reconstructed_by"):
        lines.append(
            "  - cluster id: none; pseudo-clusters may be reconstructed by "
            + str(cluster.get("reconstructed_by"))
            + " and are NOT validated against true membership"
        )
    else:
        lines.append("  - cluster id: NOT available")
    stance = (design.get("default_stance") or "").strip()
    if stance:
        lines.append(f"  - default stance: {stance}")
    return "\n".join(lines)
