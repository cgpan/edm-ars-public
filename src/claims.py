r"""Prose claims that can be checked against the numbers, and are.

Audit section 7 asks for "a claims ledger that ties every claim to an
artifact". The numeric half already exists: src/numbers.py generates one LaTeX
macro per artifact value and src/invariants.py reconciles tables and prose
numerals against the same artifacts. What was missing is the *comparative*
sentence -- the one a reader actually takes away:

    "XGBoost outperformed the baseline on the held-out set."

That sentence contains no numeral, so nothing checked it, and it can be false
while every number in the paper is correct. This module extracts the comparative
shapes that name two models, resolves both against results.json, and reports
whether the artifact supports the claim, contradicts it, or cannot speak to it.

Everything here is deterministic and offline. It is deliberately narrow: it
handles the sentences that can be decided from the artifact, and says
"unverifiable" for the rest rather than guessing.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Optional

SUPPORTED = "supported"
CONTRADICTED = "contradicted"
UNVERIFIABLE = "unverifiable"

#: Comparative verbs that assert an ordering. "outperformed" and "beat" are
#: unambiguous; "improved on" is included because the Writer uses it for the
#: same relation.
_BETTER = (
    r"outperformed|out-performed|beat|surpassed|exceeded|improved on|"
    r"performed better than|was better than|did better than|"
    r"had (?:a )?higher|achieved (?:a )?higher|showed (?:a )?higher"
)
_WORSE = (
    r"underperformed|was worse than|performed worse than|did worse than|"
    r"had (?:a )?lower|achieved (?:a )?lower|showed (?:a )?lower"
)

#: A model name may contain letters, digits, dots, hyphens, plus, spaces and
#: parentheses -- "XGBoost", "Logistic Regression", "StackingEnsemble",
#: "ElasticNet (L1)".
# A model name is one or more Title-case tokens ("Random Forest", "XGBoost",
# "ElasticNet (L1)"). A lazy catch-all truncated "Random Forest" to "Random",
# which then matched no model in the artifact and was reported unverifiable --
# a false UNVERIFIABLE is as useless as a false SUPPORTED.
_MODEL = (
    r"(?:[A-Z][A-Za-z0-9.+\-()]*)(?:\s+(?:[A-Z][A-Za-z0-9.+\-()]*))*"
)

# Scoped case-insensitivity on the RELATION only. With re.IGNORECASE on the
# whole pattern, the model class [A-Z] matched lowercase words too, so
# "Random Forest on the held-out set" became one model name.
_CLAIM_RE = re.compile(
    rf"(?P<subject>{_MODEL})\s+(?P<relation>(?i:{_BETTER}|{_WORSE}))\s+"
    rf"(?:the\s+)?(?P<object>{_MODEL})(?=[\s.,;:]|$)"
)

#: Words that are never a model name, so a sentence like "the model
#: outperformed the baseline" does not become a claim about "model".
_STOPWORDS = frozenset(
    {
        "the", "a", "an", "our", "their", "its", "this", "that", "these",
        "those", "model", "models", "method", "methods", "approach",
        "baseline", "baselines", "best", "final", "result", "results",
        "analysis", "estimate", "estimates", "we", "it", "they", "both",
        "each", "all", "overall", "comparison", "primary", "proposed",
    }
)

#: Metrics where a LOWER value is better.
_LOWER_IS_BETTER = frozenset({"rmse", "mae", "mse", "log_loss", "logloss", "aic", "bic"})


@dataclass(frozen=True)
class ComparativeClaim:
    """One sentence asserting that model A beat model B."""

    subject: str
    object: str
    better: bool
    sentence: str
    relation: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "subject": self.subject,
            "object": self.object,
            "better": self.better,
            "relation": self.relation,
            "sentence": self.sentence,
        }


@dataclass(frozen=True)
class ClaimCheck:
    claim: ComparativeClaim
    status: str
    detail: str
    subject_value: Optional[float] = None
    object_value: Optional[float] = None
    metric: str = ""

    def to_dict(self) -> dict[str, Any]:
        payload = self.claim.to_dict()
        payload.update(
            {
                "status": self.status,
                "detail": self.detail,
                "metric": self.metric,
                "subject_value": self.subject_value,
                "object_value": self.object_value,
            }
        )
        return payload


#: Articles that precede a model name in ordinary prose. "The Random Forest
#: model reported RMSE" must yield the model "Random Forest", not "The Random".
_ARTICLES = ("the", "a", "an", "our", "this", "that", "these", "those")


def _clean(name: str) -> str:
    cleaned = re.sub(r"\s+", " ", name).strip(" .,;:")
    words = cleaned.split()
    while words and words[0].lower() in _ARTICLES:
        words = words[1:]
    return " ".join(words)


def _is_model_like(name: str) -> bool:
    cleaned = _clean(name).lower()
    if not cleaned or cleaned in _STOPWORDS:
        return False
    # A stopword at the head ("the model") is the giveaway; check the first word.
    return cleaned.split()[0] not in _STOPWORDS


def _sentences(text: str) -> list[str]:
    stripped = re.sub(r"\s+", " ", text or "")
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", stripped) if s.strip()]


def extract_comparative_claims(paper_text: str) -> list[ComparativeClaim]:
    r"""Every sentence that asserts an ordering between two named models.

    LaTeX commands are stripped first: a sentence carrying \cite or a macro
    should still be readable, and the numbers in it are checked elsewhere.
    """
    text = (paper_text or "").replace("~", " ")
    text = re.sub(r"\\[A-Za-z]+\*?(?:\[[^\]]*\])?(?:\{[^{}]*\})?", " ", text)
    claims: list[ComparativeClaim] = []
    for sentence in _sentences(text):
        for match in _CLAIM_RE.finditer(sentence):
            subject = _clean(match.group("subject"))
            obj = _clean(match.group("object"))
            if not (_is_model_like(subject) and _is_model_like(obj)):
                continue
            relation = match.group("relation")
            better = re.search(_WORSE, relation, re.IGNORECASE) is None
            claims.append(
                ComparativeClaim(
                    subject=subject,
                    object=obj,
                    better=better,
                    sentence=sentence,
                    relation=relation,
                )
            )
    return claims


def _metric_key(metric: Optional[str]) -> str:
    key = (metric or "").lower().replace("-", "_").replace(" ", "_")
    aliases = {
        "auc_roc": "auc",
        "roc_auc": "auc",
        "r2": "r2",
        "r_squared": "r2",
        "f1_score": "f1",
    }
    return aliases.get(key, key)


def _lookup(models: dict[str, Any], name: str) -> Optional[tuple[str, Any]]:
    """Find a model by name, case- and punctuation-insensitively.

    Falls back to a prefix match in either direction, because prose says
    "the Random Forest model" where the artifact says RandomForest. The
    fallback is accepted only when exactly ONE key matches, so an ambiguous
    reference stays unresolved instead of picking a neighbour.
    """
    wanted = re.sub(r"[^a-z0-9]", "", name.lower())
    normalised = {
        str(model_name): re.sub(r"[^a-z0-9]", "", str(model_name).lower())
        for model_name in models
    }
    for model_name, key in normalised.items():
        if key == wanted:
            row = models[model_name]
            return (str(model_name), row) if isinstance(row, dict) else None
    for suffix in ("model", "models", "classifier"):
        if wanted.endswith(suffix) and len(wanted) > len(suffix):
            trimmed = wanted[: -len(suffix)]
            for model_name, key in normalised.items():
                if key == trimmed:
                    row = models[model_name]
                    return (str(model_name), row) if isinstance(row, dict) else None
    candidates = [
        (model_name, key)
        for model_name, key in normalised.items()
        if key.startswith(wanted) or wanted.startswith(key)
    ]
    if len(candidates) == 1:
        model_name = candidates[0][0]
        row = models[model_name]
        return (str(model_name), row) if isinstance(row, dict) else None
    return None


def _value(row: dict[str, Any], metric: str) -> Optional[float]:
    for key in (metric, metric + "_mean", metric + "_value"):
        value = row.get(key)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return float(value)
    return None


def verify_comparative_claims(
    claims: list[ComparativeClaim],
    results: Optional[dict[str, Any]],
) -> list[ClaimCheck]:
    """Decide each claim against results.all_models, or say it cannot.

    UNVERIFIABLE is a real answer: the models may be named differently in the
    artifact, or the metric may not be in all_models. What is never done is
    treating an unresolved claim as supported.
    """
    models = (results or {}).get("all_models")
    if not isinstance(models, dict) or not models:
        return [
            ClaimCheck(claim=claim, status=UNVERIFIABLE,
                       detail="results.json has no all_models to check against")
            for claim in claims
        ]

    metric = _metric_key((results or {}).get("primary_metric"))
    available = {
        key
        for row in models.values()
        if isinstance(row, dict)
        for key in row
        if isinstance(row.get(key), (int, float))
    }
    if metric not in available:
        # Fall back to AUC then RMSE, the two the battery always reports.
        for candidate in ("auc", "rmse"):
            if candidate in available:
                metric = candidate
                break

    checks: list[ClaimCheck] = []
    for claim in claims:
        subject = _lookup(models, claim.subject)
        other = _lookup(models, claim.object)
        if subject is None or other is None:
            missing = claim.subject if subject is None else claim.object
            checks.append(
                ClaimCheck(
                    claim=claim,
                    status=UNVERIFIABLE,
                    detail=f"'{missing}' is not a model in results.json",
                    metric=metric,
                )
            )
            continue
        subject_value = _value(subject[1], metric)
        object_value = _value(other[1], metric)
        if subject_value is None or object_value is None:
            checks.append(
                ClaimCheck(
                    claim=claim,
                    status=UNVERIFIABLE,
                    detail=f"{metric} is missing for one of the two models",
                    metric=metric,
                    subject_value=subject_value,
                    object_value=object_value,
                )
            )
            continue

        lower_is_better = metric in _LOWER_IS_BETTER
        subject_is_better = (
            subject_value < object_value if lower_is_better else subject_value > object_value
        )
        # A tie in the artifact cannot support a directional sentence.
        if subject_value == object_value:
            checks.append(
                ClaimCheck(
                    claim=claim,
                    status=CONTRADICTED,
                    detail=f"{metric} is identical for both models ({subject_value})",
                    metric=metric,
                    subject_value=subject_value,
                    object_value=object_value,
                )
            )
            continue

        agrees = subject_is_better == claim.better
        checks.append(
            ClaimCheck(
                claim=claim,
                status=SUPPORTED if agrees else CONTRADICTED,
                detail=(
                    f"{subject[0]} {metric}={subject_value:.4g} vs "
                    f"{other[0]} {metric}={object_value:.4g}"
                    + (" (lower is better)" if lower_is_better else "")
                ),
                metric=metric,
                subject_value=subject_value,
                object_value=object_value,
            )
        )
    return checks


# ---------------------------------------------------------------------------
# Metric attribution: "Model X achieved an AUC of 0.812"
# ---------------------------------------------------------------------------

#: A metric name, optionally preceded by an article and followed by a number
#: within a few tokens: "an AUC of 0.812", "RMSE = 0.61", "accuracy 0.79".
_METRIC_NAMES = (
    r"auc(?:[-\s]?roc)?|rmse|mae|accuracy|precision|recall|f1(?:[-\s]?score)?|"
    r"r\^?2|r\s?squared|log\s?loss"
)
_METRIC_CLAIM_RE = re.compile(
    r"(?P<model>(?:[A-Z][A-Za-z0-9.+\-()]*)(?:\s+(?:[A-Z][A-Za-z0-9.+\-()]*))*)"
    r"[^.?!;]{0,80}?"
    r"\b(?P<metric>(?i:" + _METRIC_NAMES + r"))\b"
    r"[^.?!;0-9]{0,12}?"
    r"(?P<value>-?\d+\.\d{2,})",
)

_METRIC_ALIASES = {
    "aucroc": "auc",
    "auc": "auc",
    "rmse": "rmse",
    "mae": "mae",
    "accuracy": "accuracy",
    "precision": "precision",
    "recall": "recall",
    "f1": "f1",
    "f1score": "f1",
    "r2": "r2",
    "rsquared": "r2",
    "logloss": "log_loss",
}

#: Values print at three decimals; a manuscript may round to two. Matching is
#: therefore done at the precision the manuscript chose, never exactly.
def _metric_key(name: str) -> str:
    key = re.sub(r"[^a-z0-9]", "", (name or "").lower())
    return _METRIC_ALIASES.get(key, key)


@dataclass(frozen=True)
class MetricClaim:
    """One sentence attributing a metric value to a named model."""

    model: str
    metric: str
    value: float
    sentence: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "metric": self.metric,
            "value": self.value,
            "sentence": self.sentence,
        }


def extract_metric_claims(paper_text: str) -> list[MetricClaim]:
    r"""Every "Model X ... metric ... value" attribution in the text."""
    text = (paper_text or "").replace("~", " ")
    text = re.sub(r"\\[A-Za-z]+\*?(?:\[[^\]]*\])?(?:\{[^{}]*\})?", " ", text)
    claims: list[MetricClaim] = []
    for sentence in _sentences(text):
        for match in _METRIC_CLAIM_RE.finditer(sentence):
            model = _clean(match.group("model"))
            if not _is_model_like(model):
                continue
            metric = _metric_key(match.group("metric"))
            try:
                value = float(match.group("value"))
            except ValueError:  # pragma: no cover - the pattern guarantees digits
                continue
            claims.append(
                MetricClaim(
                    model=model, metric=metric, value=value, sentence=sentence
                )
            )
    return claims


def _agrees(printed: float, artifact: float) -> bool:
    """Does an artifact value round to the printed one?"""
    for decimals in (2, 3):
        if round(artifact, decimals) == round(printed, decimals):
            return True
    return False


def verify_metric_claims(
    claims: list[MetricClaim],
    results: Optional[dict[str, Any]],
) -> list[ClaimCheck]:
    """Check that each attributed value belongs to the model it is attributed to.

    INV_PROSE_NUMERAL_UNBOUND already checks that a value exists SOMEWHERE in
    the artifacts. That is not the same claim: "Random Forest achieved an AUC of
    0.812" passes it whenever 0.812 is XGBoost's, which is a misattribution a
    reader has no way to catch.
    """
    models = (results or {}).get("all_models")
    checks: list[ClaimCheck] = []
    for claim in claims:
        if not isinstance(models, dict) or not models:
            checks.append(
                ClaimCheck(
                    claim=ComparativeClaim(  # type: ignore[arg-type]
                        subject=claim.model,
                        object="",
                        better=True,
                        sentence=claim.sentence,
                        relation="metric",
                    ),
                    status=UNVERIFIABLE,
                    detail="results.json has no all_models to check against",
                    metric=claim.metric,
                )
            )
            continue
        found = _lookup(models, claim.model)
        if found is None:
            checks.append(
                ClaimCheck(
                    claim=ComparativeClaim(subject=claim.model, object="",
                                           better=True, sentence=claim.sentence,
                                           relation="metric"),
                    status=UNVERIFIABLE,
                    detail=f"'{claim.model}' is not a model in results.json",
                    metric=claim.metric,
                )
            )
            continue
        actual = _value(found[1], claim.metric)
        if actual is None:
            checks.append(
                ClaimCheck(
                    claim=ComparativeClaim(subject=claim.model, object="",
                                           better=True, sentence=claim.sentence,
                                           relation="metric"),
                    status=UNVERIFIABLE,
                    detail=f"{claim.metric} is not recorded for {found[0]}",
                    metric=claim.metric,
                )
            )
            continue
        if _agrees(claim.value, actual):
            status, detail = SUPPORTED, f"{found[0]} {claim.metric}={actual:.4g}"
        else:
            elsewhere = [
                name
                for name, row in models.items()
                if isinstance(row, dict)
                and _value(row, claim.metric) is not None
                and _agrees(claim.value, _value(row, claim.metric) or 0.0)
            ]
            status = CONTRADICTED
            detail = (
                f"{found[0]} {claim.metric}={actual:.4g}, not {claim.value}"
                + (
                    f"; {claim.value} is {', '.join(elsewhere)}'s value"
                    if elsewhere
                    else ""
                )
            )
        checks.append(
            ClaimCheck(
                claim=ComparativeClaim(subject=claim.model, object="",
                                       better=True, sentence=claim.sentence,
                                       relation="metric"),
                status=status,
                detail=detail,
                metric=claim.metric,
                subject_value=claim.value,
                object_value=actual,
            )
        )
    return checks


def summarise(checks: list[ClaimCheck]) -> dict[str, Any]:
    counts = {SUPPORTED: 0, CONTRADICTED: 0, UNVERIFIABLE: 0}
    for check in checks:
        counts[check.status] = counts.get(check.status, 0) + 1
    return {
        "n": len(checks),
        "counts": counts,
        "contradicted": [c.to_dict() for c in checks if c.status == CONTRADICTED],
        "checks": [c.to_dict() for c in checks],
    }
