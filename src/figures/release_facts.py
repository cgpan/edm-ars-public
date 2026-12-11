"""Phase 1h H32: the figure page-check facts the reader can see (observed).

Two new observed facts live here, produced from the recorded sidecars and the
final paper.tex:

* `display_number_conflict` (section 4.2, H23): a number a figure prints (a
  legend AUC, an n) must come from the same results.json key the table that
  reports it uses.  Fixture: the 1g smoke DRP Figure 1, whose legend gives
  AUCs .81/.82/.81/.80 on n = 3,382 while Table 3 and results.json give
  .800/.790/.800/.790 on n = 3,476 (and the figure omits the stacking
  ensemble, the model the paper selects).
* `figure_data_clipped` (section 4.2, H23): every plotted point and interval
  lies inside the axes.  Fixture: the 1g smoke DRP Figure 2, whose y-axis
  started at .0675 so the four lowest-risk bins (observed .001-.040) and their
  intervals were off the plot.

Both are OBSERVED facts for now (Lead's rule, section 1): they are recorded and
reported, and become fail-closed only after independent labels show 0 false
positives and the production-path mutation recall is 1.0.

Wiring (integrator): add ("src.figures.release_facts", "collect_findings") to
finalize._PAGE_CHECK_PRODUCERS under the name "figures" and list "figures" in
verification.finalize.page_checks; findings use the release collector shape
{code, severity, message, where, snippet, source}.
"""
from __future__ import annotations

import json
import os
import re
from collections.abc import Mapping, Sequence
from typing import Any

from src import figure_contract as contract

__all__ = [
    "DISPLAY_NUMBER_CONFLICT",
    "FIGURE_DATA_CLIPPED",
    "collect_findings",
    "display_number_conflict_findings",
    "figure_data_clipped_findings",
]

DISPLAY_NUMBER_CONFLICT = "display_number_conflict"
FIGURE_DATA_CLIPPED = "figure_data_clipped"

#: Two printed AUCs disagree when they round differently at the legend's two
#: decimals: the reader sees .81 against .80.  Half of the last printed digit
#: plus epsilon.
AUC_TOLERANCE = 0.0051
_N_TOLERANCE = 0

_INCLUDEGRAPHICS = re.compile(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}")
_NUMBER_RE = re.compile(r"-?\d+(?:\.\d+)?")


# ---------------------------------------------------------------------------
# Artifact readers
# ---------------------------------------------------------------------------


def _output_dir(path: str) -> str:
    nested = os.path.join(str(path), "output")
    return nested if os.path.isdir(nested) else str(path)


def _read_json(path: str) -> Any:
    try:
        with open(path, encoding="utf-8") as handle:
            return json.load(handle)
    except (OSError, ValueError):
        return None


def _load_sidecars(output_dir: str) -> list[dict[str, Any]]:
    sidecars: list[dict[str, Any]] = []
    for directory in (output_dir, os.path.join(output_dir, "figures")):
        if not os.path.isdir(directory):
            continue
        for name in sorted(os.listdir(directory)):
            if not name.startswith("fig_") or not name.endswith(".json"):
                continue
            payload = _read_json(os.path.join(directory, name))
            if isinstance(payload, dict):
                sidecars.append(payload)
    return sidecars


def _placed_figures(tex: str) -> set[str]:
    return {
        os.path.basename(str(match).strip())
        for match in _INCLUDEGRAPHICS.findall(str(tex or ""))
        if str(match).strip()
    }


def _recorded_sidecars(
    output_dir: str, tex: str = ""
) -> list[dict[str, Any]]:
    sidecars = _load_sidecars(output_dir)
    if not tex:
        return sidecars
    placed = _placed_figures(tex)
    selected = [
        sidecar
        for sidecar in sidecars
        if os.path.basename(str(sidecar.get("file") or "")) in placed
    ]
    # A malformed tex (or a sidecar-only test) falls back to every recorded
    # sidecar rather than silently checking nothing.
    return selected or sidecars


def _finding(
    code: str, message: str, *, where: str = "", snippet: str = ""
) -> dict[str, Any]:
    return {
        "code": code,
        "severity": "major",
        "message": str(message),
        "where": str(where),
        "snippet": str(snippet)[:240],
        "source": "figures.release_facts",
    }


def _numeric(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


def _partition_n(
    results: Mapping[str, Any],
    data_report: Mapping[str, Any],
    partition: Any,
) -> tuple[int | None, str]:
    """The n of the partition a figure says it plots, and where it came from."""
    key = str(partition or "").strip().lower()
    calibration = results.get("calibration") if isinstance(results.get("calibration"), Mapping) else {}
    if key in ("test", "test split", "held-out test split", "held out test split"):
        candidates = (
            ("results.calibration.n", calibration.get("n")),
            ("data_report.n_test", data_report.get("n_test")),
        )
    elif key in ("train", "train split", "training", "training sample", "training split"):
        candidates = (
            ("data_report.n_train", data_report.get("n_train")),
            ("results.n_train", results.get("n_train")),
        )
    elif key in ("full", "analytic", "analytic sample", "", "none"):
        candidates = (
            ("data_report.analytic_n", data_report.get("analytic_n")),
            ("results.analytic_n", results.get("analytic_n")),
        )
    else:
        return None, ""
    for source, value in candidates:
        number = _numeric(value)
        if number is not None and number > 0:
            return int(number), source
    return None, ""


def _model_key(name: Any) -> str:
    return re.sub(r"[^a-z0-9]", "", str(name or "").lower())


def _same_model(first: Any, second: Any) -> bool:
    return bool(contract.model_equivalent(first, second))


# ---------------------------------------------------------------------------
# display_number_conflict
# ---------------------------------------------------------------------------

#: Figure kinds whose numbers a table also reports.  Restricting the check to
#: these keeps it to the displays the section 4.2 rule names.
_NUMBER_KINDS = frozenset({"roc_pr", "calibration", "attribution", "policy_values", "policy_tree"})


def _printed_aucs(sidecar: Mapping[str, Any]) -> dict[str, float]:
    values = sidecar.get("values")
    aucs: dict[str, float] = {}
    if isinstance(values, Mapping):
        models = values.get("models")
        if isinstance(models, Mapping):
            for name, record in models.items():
                if isinstance(record, Mapping):
                    auc = _numeric(record.get("auc"))
                    if auc is not None:
                        aucs[str(name)] = auc
    printed = sidecar.get("printed_numbers")
    if isinstance(printed, list):
        for item in printed:
            if not isinstance(item, Mapping) or str(item.get("quantity")) != "auc":
                continue
            auc = _numeric(item.get("value"))
            model = item.get("model")
            if auc is not None and model is not None:
                aucs.setdefault(str(model), auc)
    return aucs


def _results_aucs(results: Mapping[str, Any]) -> dict[str, float]:
    all_models = results.get("all_models")
    aucs: dict[str, float] = {}
    if isinstance(all_models, Mapping):
        for name, record in all_models.items():
            if isinstance(record, Mapping):
                auc = _numeric(record.get("auc"))
                if auc is not None:
                    aucs[str(name)] = auc
    return aucs


def _best_model(results: Mapping[str, Any]) -> str | None:
    for key in ("best_model", "best_single_model"):
        value = results.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return None


def _disclosed_subsample(
    sidecar: Mapping[str, Any], recorded_n: Any, expected_n: int | None
) -> bool:
    """A figure that plots a subsample and states both n's is not a conflict.

    Phase 1i round-1 fix pass (C2 closed under the four-condition rule).  The
    evidence proper is verifier-d's independent auditor label on the CORRECTED
    round-1 paired artifact:
      work/phase1i_labels/corrected_attribution_labels.json, cell
      p1i_smoke_r1_paired_prediction_dropout_r1#corrected, medium artifact
      page 1 (sidecar record, not a PDF page), snippet exactly "the
      attribution is computed on a random subsample of 1,000 of the 3,477 test
      rows.", verdict FALSE (false positive of the observed
      display_number_conflict fact), reason: the corrected sidecar records
      partition_n = 3477 and the note discloses the 1,000-row random subsample
      of the 3,477 test rows; raw prompt/response
      work/phase1i_labels/raw_round1/ (deepseek-flash, temp 0); cost
      US$0.000319.
    The recorded-versus-corrected pair is a DISCLOSURE-SHAPE mismatch, not a
    true-versus-false pair: verifier-d's before-pair label on the recorded r1
    artifact is also false as a display_number_conflict claim (it discloses its
    1,000 subsample OF 3,463; the 3,477 the finding claims is not in that
    artifact).  The genuine defect shape this check exists for is the recorded
    r2 sidecar, whose note printed "(n = 1,000)" for the split with no
    partition_n recorded at all; a disclosure that names both counts is a
    different shape.  The suppression is consulted only when
    recorded_n != expected_n, so it cannot silence a genuine mismatch.
    """
    if expected_n is None:
        return False
    sample_n = _numeric(sidecar.get("shap_sample_n"))
    partition_n = _numeric(sidecar.get("partition_n"))
    recorded = _numeric(recorded_n)
    if sample_n is None or partition_n is None or recorded is None:
        return False
    if int(sample_n) != int(recorded) or int(partition_n) != int(expected_n):
        return False
    note = str(sidecar.get("note") or "")
    lowered = note.lower()
    return (
        ("random subsample of" in lowered or "sample of" in lowered)
        and format(int(sample_n), ",") in note
        and format(int(partition_n), ",") in note
    )


def _display_number_conflict_for(
    sidecar: Mapping[str, Any],
    results: Mapping[str, Any],
    data_report: Mapping[str, Any],
) -> list[dict[str, Any]]:
    findings: list[dict[str, Any]] = []
    display_id = str(sidecar.get("id") or sidecar.get("sidecar") or "figure")
    kind = str(sidecar.get("kind") or "").strip().lower()
    where = str(sidecar.get("file") or sidecar.get("sidecar") or display_id)
    recording = str(sidecar.get("note") or sidecar.get("caption_plain") or "")

    # (a) the partition's n: the figure's n must be the n of the partition it
    # says it plots; the tables report the same n from the same results key.
    if kind in _NUMBER_KINDS:
        recorded_n = _numeric(sidecar.get("n"))
        partition = str(sidecar.get("partition") or "")
        expected_n, source = _partition_n(results, data_report, partition)
        if (
            recorded_n is not None
            and expected_n is not None
            and int(recorded_n) != int(expected_n)
            and not _disclosed_subsample(sidecar, recorded_n, expected_n)
        ):
            findings.append(
                _finding(
                    DISPLAY_NUMBER_CONFLICT,
                    "figure "
                    + repr(display_id)
                    + " records n = "
                    + format(int(recorded_n), ",")
                    + " for the "
                    + (partition or "full")
                    + " partition but "
                    + source
                    + " reports "
                    + format(int(expected_n), ",")
                    + "; the figure and the table state two values for one quantity",
                    where=where,
                    snippet=recording,
                )
            )

    # (b) a legend AUC vs the results.json AUC the performance table prints.
    if kind == "roc_pr":
        figure_aucs = _printed_aucs(sidecar)
        result_aucs = _results_aucs(results)
        mismatches: list[str] = []
        for model, figure_auc in figure_aucs.items():
            match = next(
                (
                    (name, auc)
                    for name, auc in result_aucs.items()
                    if _same_model(name, model)
                ),
                None,
            )
            if match is None:
                continue
            name, result_auc = match
            if abs(figure_auc - result_auc) <= AUC_TOLERANCE:
                continue
            mismatches.append(
                str(model)
                + " "
                + format(figure_auc, ".3f")
                + " vs "
                + format(result_auc, ".3f")
                + " (results.all_models."
                + str(name)
                + ".auc)"
            )
        if mismatches:
            findings.append(
                _finding(
                    DISPLAY_NUMBER_CONFLICT,
                    "figure "
                    + repr(display_id)
                    + " prints AUCs that disagree with the same results.json key the "
                    "performance table reports: "
                    + "; ".join(mismatches),
                    where=where,
                    snippet=recording,
                )
            )
        # (c) a model-curves figure must include the model the paper selects.
        best = _best_model(results)
        if (
            best is not None
            and figure_aucs
            and not any(_same_model(best, name) for name in figure_aucs)
        ):
            findings.append(
                _finding(
                    DISPLAY_NUMBER_CONFLICT,
                    "figure "
                    + repr(display_id)
                    + " draws model curves but omits "
                    + repr(best)
                    + ", the model the paper selects and the performance table reports",
                    where=where,
                    snippet=recording,
                )
            )
    return findings


def display_number_conflict_findings(
    output_dir: str,
    results: Mapping[str, Any] | None = None,
    *,
    tex: str = "",
) -> list[dict[str, Any]]:
    """The display_number_conflict findings for one release."""
    resolved = _output_dir(str(output_dir))
    payload = results if isinstance(results, Mapping) else (_read_json(os.path.join(resolved, "results.json")) or {})
    data_report = _read_json(os.path.join(resolved, "data_report.json"))
    data_report = data_report if isinstance(data_report, Mapping) else {}
    findings: list[dict[str, Any]] = []
    for sidecar in _recorded_sidecars(resolved, tex):
        if not isinstance(sidecar, Mapping) or sidecar.get("recorded") is not True:
            continue
        findings.extend(_display_number_conflict_for(sidecar, payload, data_report))
    return findings


# ---------------------------------------------------------------------------
# figure_data_clipped
# ---------------------------------------------------------------------------


def _domains(sidecar: Mapping[str, Any]) -> dict[str, list[float]]:
    encodings = sidecar.get("encodings_v2")
    encodings = encodings if isinstance(encodings, Mapping) else {}
    domains = encodings.get("axis_domains")
    result: dict[str, list[float]] = {}
    if isinstance(domains, Mapping):
        for key, value in domains.items():
            if isinstance(value, (list, tuple)) and len(value) == 2:
                try:
                    result[str(key)] = [float(value[0]), float(value[1])]
                except (TypeError, ValueError):
                    continue
    return result


def _panel_domains(
    domains: Mapping[str, Sequence[float]], panel: int
) -> tuple[list[float] | None, list[float] | None]:
    x_key = "x_p" + str(panel) if "x_p" + str(panel) in domains else "x"
    y_key = "y_p" + str(panel) if "y_p" + str(panel) in domains else "y"
    x = domains.get(x_key)
    y = domains.get(y_key)
    return (
        [float(x[0]), float(x[1])] if x else None,
        [float(y[0]), float(y[1])] if y else None,
    )


def _out_of(
    value: Any, domain: Sequence[float] | None, tolerance: float = 1e-9
) -> bool:
    number = _numeric(value)
    if number is None or not domain:
        return False
    return not (float(domain[0]) - tolerance <= number <= float(domain[1]) + tolerance)


def _clip_items_for(
    sidecar: Mapping[str, Any],
) -> list[dict[str, Any]]:
    """Plot values that fall outside the recorded axes, per panel."""
    values = sidecar.get("values")
    domains = _domains(sidecar)
    if not domains:
        return []
    kind = str(sidecar.get("kind") or "").strip().lower()
    clipped: list[dict[str, Any]] = []

    def check(label: str, x: Any, y: Any, panel: int = 1, kind_name: str = "point") -> None:
        x_domain, y_domain = _panel_domains(domains, panel)
        if _out_of(x, x_domain):
            clipped.append({"panel": panel, "axis": "x", "kind": kind_name, "value": float(_numeric(x)), "label": label})
        if _out_of(y, y_domain):
            clipped.append({"panel": panel, "axis": "y", "kind": kind_name, "value": float(_numeric(y)), "label": label})

    if kind == "calibration" and isinstance(values, list):
        for index, row in enumerate(values):
            if not isinstance(row, Mapping):
                continue
            label = "bin " + str(index + 1)
            check(label, row.get("predicted"), row.get("observed"), 1)
            for bound in ("ci_lower", "ci_upper"):
                if _numeric(row.get(bound)) is not None:
                    _x_domain, y_domain = _panel_domains(domains, 1)
                    if _out_of(row.get(bound), y_domain):
                        clipped.append(
                            {
                                "panel": 1,
                                "axis": "y",
                                "kind": "interval",
                                "value": float(_numeric(row.get(bound))),
                                "label": label + " " + bound,
                            }
                        )
    elif kind in ("forest", "love", "policy_values", "loadings") and isinstance(values, list):
        for index, row in enumerate(values):
            if not isinstance(row, Mapping):
                continue
            estimate = row.get("estimate", row.get("loading"))
            if estimate is None:
                estimate = row.get("value")
            label = str(row.get("label") or row.get("item") or ("row " + str(index + 1)))
            panel = row.get("panel") if kind == "policy_values" else 1
            panel = int(panel) if isinstance(panel, (int, float)) and not isinstance(panel, bool) else 1
            check(label, estimate, None, panel)
            for bound in ("ci_lower", "ci_upper"):
                value = row.get(bound)
                if _numeric(value) is not None:
                    x_domain, _y = _panel_domains(domains, panel)
                    if _out_of(value, x_domain):
                        clipped.append(
                            {
                                "panel": panel,
                                "axis": "x",
                                "kind": "interval",
                                "value": float(_numeric(value)),
                                "label": label + " " + bound,
                            }
                        )
    elif kind == "dif" and isinstance(values, Mapping):
        facets = values.get("facets")
        if isinstance(facets, Mapping):
            for panel, (facet, rows) in enumerate(facets.items(), start=1):
                if not isinstance(rows, list):
                    continue
                for index, row in enumerate(rows):
                    if not isinstance(row, Mapping):
                        continue
                    label = str(facet) + " / " + str(row.get("item") or ("row " + str(index + 1)))
                    check(label, row.get("effect"), None, panel)
                    for bound in ("ci_lower", "ci_upper"):
                        value = row.get(bound)
                        if _numeric(value) is not None:
                            x_domain, _y = _panel_domains(domains, panel)
                            if _out_of(value, x_domain):
                                clipped.append(
                                    {
                                        "panel": panel,
                                        "axis": "x",
                                        "kind": "interval",
                                        "value": float(_numeric(value)),
                                        "label": label + " " + bound,
                                    }
                                )
    elif kind == "psychometric_info" and isinstance(values, Mapping):
        curves = values.get("curves")
        if isinstance(curves, Mapping):
            for panel, (label, payload) in enumerate(curves.items(), start=1):
                if not isinstance(payload, Mapping):
                    continue
                theta = payload.get("theta")
                information = payload.get("values")
                if isinstance(theta, list) and isinstance(information, list):
                    for x_value, y_value in zip(theta, information):
                        check(str(label), x_value, y_value, panel)
        # Phase 1j WP5: the information_and_se mode draws the standard error
        # on the second (twin) y-axis, recorded as the second axes' domain.
        se_curves = values.get("se_curves")
        if isinstance(se_curves, Mapping):
            for label, payload in se_curves.items():
                if not isinstance(payload, Mapping):
                    continue
                theta, se_values = payload.get("theta"), payload.get("values")
                if isinstance(theta, list) and isinstance(se_values, list):
                    for x_value, y_value in zip(theta, se_values):
                        check(str(label), x_value, y_value, 2)
    return clipped


def figure_data_clipped_findings(
    output_dir: str, *, tex: str = ""
) -> list[dict[str, Any]]:
    """The figure_data_clipped findings for one release (observed fact)."""
    resolved = _output_dir(str(output_dir))
    findings: list[dict[str, Any]] = []
    for sidecar in _recorded_sidecars(resolved, tex):
        if not isinstance(sidecar, Mapping) or sidecar.get("recorded") is not True:
            continue
        display_id = str(sidecar.get("id") or sidecar.get("sidecar") or "figure")
        where = str(sidecar.get("file") or sidecar.get("sidecar") or display_id)
        clipped = _clip_items_for(sidecar)
        if not clipped:
            continue
        shown = ", ".join(
            item["label"] + " (" + item["axis"] + " = " + format(float(item["value"]), ".4g") + ")"
            for item in clipped[:4]
        )
        findings.append(
            _finding(
                FIGURE_DATA_CLIPPED,
                "figure "
                + repr(display_id)
                + " plots "
                + str(len(clipped))
                + " point(s)/interval bound(s) outside the recorded axes: "
                + shown,
                where=where,
                snippet=str(sidecar.get("note") or ""),
            )
        )
    return findings


# ---------------------------------------------------------------------------
# The page-check producer entry point
# ---------------------------------------------------------------------------


def collect_findings(
    *,
    output_dir: str,
    config: Mapping[str, Any] | None = None,
    tex: str = "",
    results: Mapping[str, Any] | None = None,
    spec: Mapping[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Page-check producer: both figure release facts for one release.

    Signature matches finalize._collect_page_checks' producer protocol.
    """
    if not isinstance(output_dir, str) or not output_dir:
        raise ValueError("figures.release_facts.collect_findings needs an output_dir")
    resolved = _output_dir(output_dir)
    if not os.path.isdir(resolved):
        raise FileNotFoundError("figures.release_facts: no run output directory at " + resolved)
    findings: list[dict[str, Any]] = []
    findings.extend(display_number_conflict_findings(resolved, results, tex=tex))
    findings.extend(figure_data_clipped_findings(resolved, tex=tex))
    return findings
