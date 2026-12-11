"""§3: record whether the methods-quality practices were actually used.

The brief asks for a review-packet finding, not a prompt: for every
psychometric or causal run, state whether ordinal Likert modelling,
cluster-robust SEs on a real cluster id, weights, DIF matching, a
non-median-split exposure, and balance/overlap/refuters were present. A
"not done" here is meant to trigger a skill or helper change, not another
paragraph of prose.

Every answer is derived from the run's own artifacts or from the declared
design. Nothing is inferred from the manuscript's claims.
"""
from __future__ import annotations

import json
import os
import re
from typing import Any, Optional

import yaml

from src import dataset_texts, registry_resolver


def _extract_cluster_var(cluster_spec: Any) -> Optional[str]:
    if isinstance(cluster_spec, str) and cluster_spec.strip():
        return cluster_spec.strip()
    if isinstance(cluster_spec, dict):
        for key in ("id_variable", "variable", "name"):
            val = cluster_spec.get(key)
            if isinstance(val, str) and val.strip():
                return val.strip()
    return None


def _generated_cluster_id(output_dir: str, data_report: dict[str, Any]) -> Optional[str]:
    design = data_report.get("survey_design")
    if isinstance(design, dict):
        cid = _extract_cluster_var(design.get("cluster"))
        if cid:
            return cid
    active = registry_resolver.active()
    if active is not None:
        try:
            reg_design = active.content().get("survey_design")
            if isinstance(reg_design, dict):
                cid = _extract_cluster_var(reg_design.get("cluster"))
                if cid:
                    return cid
        except Exception:  # noqa: BLE001
            pass
    if output_dir:
        reg_path = os.path.join(output_dir, "registry.yaml")
        if os.path.isfile(reg_path):
            try:
                with open(reg_path, encoding="utf-8") as fh:
                    reg_data = yaml.safe_load(fh)
                if isinstance(reg_data, dict):
                    reg_design = reg_data.get("survey_design")
                    if isinstance(reg_design, dict):
                        cid = _extract_cluster_var(reg_design.get("cluster"))
                        if cid:
                            return cid
            except (OSError, yaml.YAMLError):
                pass
        man_path = os.path.join(output_dir, "data_manifest.json")
        if os.path.isfile(man_path):
            try:
                with open(man_path, encoding="utf-8") as fh:
                    man = json.load(fh)
                cols = man.get("columns") if isinstance(man, dict) else None
                if isinstance(cols, dict):
                    for col_name, meta in cols.items():
                        if isinstance(meta, dict) and meta.get("role") == "cluster":
                            return str(col_name)
            except (OSError, ValueError):
                pass
    return None


def _positive_cluster_se_used(node: Any) -> bool:
    if isinstance(node, dict):
        for k, v in node.items():
            kl = str(k).lower()
            if kl in ("cluster_applied", "clustered_se", "cluster_robust"):
                if v is True:
                    return True
            elif kl in ("se_cluster", "cluster_col", "cluster_variable"):
                if v is True or (
                    v not in (None, False, "", 0, 0.0)
                    and not (isinstance(v, str) and v.strip().lower() in ("none", "null", "false"))
                ):
                    return True
            elif kl in ("se_type", "se_method", "vcov", "estimator_se") and isinstance(v, str):
                vl = v.strip().lower()
                if "cluster" in vl and "uncluster" not in vl and vl != "none":
                    return True
            if _positive_cluster_se_used(v):
                return True
    elif isinstance(node, list):
        return any(_positive_cluster_se_used(item) for item in node)
    return False


def _positive_weights_used(node: Any) -> bool:
    if isinstance(node, dict):
        for k, v in node.items():
            kl = str(k).lower()
            if kl in ("weighted", "weights_applied", "weighted_analysis"):
                if v is True:
                    return True
            elif kl in (
                "sample_weight",
                "survey_weight",
                "primary_weight",
                "weight_col",
                "weight_variable",
                "weighted_estimates",
            ):
                if v is True or (
                    v not in (None, False, "", 0, 0.0)
                    and not (
                        isinstance(v, str)
                        and v.strip().lower() in ("none", "null", "false", "unweighted")
                    )
                ):
                    return True
            if _positive_weights_used(v):
                return True
    elif isinstance(node, list):
        return any(_positive_weights_used(item) for item in node)
    return False


def _walk_keys(node: Any, prefix: str = "") -> set[str]:
    found: set[str] = set()
    if isinstance(node, dict):
        for key, value in node.items():
            path = f"{prefix}.{key}" if prefix else str(key)
            found.add(path.lower())
            found |= _walk_keys(value, path)
    elif isinstance(node, list):
        for item in node:
            found |= _walk_keys(item, prefix)
    return found


def _has(keys: set[str], *needles: str) -> bool:
    return any(any(needle in key for key in keys) for needle in needles)


def _serialized(node: Any) -> str:
    try:
        return json.dumps(node, default=str).lower()
    except (TypeError, ValueError):
        return str(node).lower()


def assess_run(
    *,
    output_dir: str,
    spec: Optional[dict[str, Any]],
    results: Optional[dict[str, Any]],
    data_report: Optional[dict[str, Any]],
) -> list[dict[str, Any]]:
    spec = spec or {}
    results = results or {}
    data_report = data_report or {}
    task = str(spec.get("task_type") or "")
    keys = _walk_keys(results)
    blob = _serialized(results)
    report_blob = _serialized(data_report)
    findings: list[dict[str, Any]] = []

    if task == "psychometrics":
        ordinal = (
            "wlsmv" in blob
            or "ordered" in blob
            or "polychoric" in blob
            or "ordinal" in blob
        )
        findings.append(
            {
                "check": "Likert items analysed as ordinal (WLSMV/ordered)",
                "done": ordinal,
                "detail": "results mention WLSMV/ordered/polychoric"
                if ordinal
                else "no ordinal estimator found in results.json",
            }
        )
        dif = _has(keys, "dif", "measurement_invariance.dif") or "dif" in blob
        findings.append(
            {
                "check": "DIF matched on the relevant subscale or latent estimate",
                "done": dif,
                "detail": "DIF block present" if dif else "no DIF block in results.json",
            }
        )
        # An ELS run has a real school id; an HSLS run does not.
        gen_dataset = (
            spec.get("dataset") or data_report.get("dataset") or results.get("dataset")
        )
        if dataset_texts.is_generated(gen_dataset):
            cluster_id = _generated_cluster_id(output_dir, data_report)
            cluster_done = bool(cluster_id) and _positive_cluster_se_used(results)
            findings.append(
                {
                    "check": "Cluster-robust SEs where a real cluster id exists",
                    "done": cluster_done,
                    "detail": (
                        f"cluster id {cluster_id} used for cluster-robust SEs"
                        if cluster_done
                        else (
                            f"cluster id {cluster_id} present in extract; cluster-robust SEs not used"
                            if cluster_id
                            else "no cluster id declared for this dataset"
                        )
                    ),
                }
            )
            weights_done = _positive_weights_used(results)
            findings.append(
                {
                    "check": "Weights used for population or descriptive claims",
                    "done": weights_done,
                    "detail": (
                        "weighted analysis present"
                        if weights_done
                        else "unweighted; survey weights were not applied in estimation"
                    ),
                }
            )
        else:
            cluster_id = None
            design = data_report.get("survey_design") or {}
            cluster = design.get("cluster") or {}
            cluster_id = cluster.get("id_variable")
            if cluster_id is None:
                cluster_id = (
                    (data_report.get("school_reconstruction") or {}).get("source")
                    or None
                )
            has_cluster = cluster_id is not None or _has(keys, "cluster", "n_clusters")
            findings.append(
                {
                    "check": "Cluster-robust SEs where a real cluster id exists",
                    "done": bool(cluster_id) and _has(keys, "cluster", "se_cluster"),
                    "detail": (
                        f"cluster id {cluster_id}"
                        if cluster_id
                        else "no real cluster id in this file; reconstructed clusters "
                        "may support sensitivity analysis only"
                    ),
                }
            )
            weights = _has(keys, "weight", "weighted") or "weight" in report_blob
            findings.append(
                {
                    "check": "Weights used for population or descriptive claims",
                    "done": weights,
                    "detail": "weighted analysis present"
                    if weights
                    else "unweighted; the registry says no usable weight is available",
                }
            )

    if task.startswith("causal"):
        treatment = spec.get("treatment")
        operationalization = ""
        if isinstance(treatment, dict):
            operationalization = str(treatment.get("operationalization") or "")
        median_split = "median" in operationalization.lower() and "split" in operationalization.lower()
        findings.append(
            {
                "check": "Causal exposure not median-split without an estimand reason",
                "done": not median_split,
                "detail": operationalization or "no operationalization declared",
            }
        )
        balance = _has(keys, "balance", "smd", "love_plot")
        overlap = _has(keys, "overlap", "propensity", "common_support")
        refuters = _has(keys, "refuter", "placebo", "sensitivity", "e_value", "evalue")
        findings.append(
            {
                "check": "Balance, overlap and refuters exist",
                "done": balance and overlap and refuters,
                "detail": f"balance={balance}, overlap={overlap}, refuters={refuters}",
            }
        )

    if _prediction_relevant(task, results, data_report):
        try:
            facts = prediction_methods_facts(
                output_dir, spec=spec, results=results, data_report=data_report
            )
            findings.extend(prediction_quality_checks(facts))
        except Exception as exc:  # noqa: BLE001 - facts must never crash VERIFYING
            findings.append(
                {
                    "check": "Prediction methods facts",
                    "done": False,
                    "detail": f"methods facts could not be computed: {exc}",
                }
            )

    if not findings:
        findings.append(
            {
                "check": "Methods-quality checks",
                "done": True,
                "detail": f"not applicable to task_type={task or 'unknown'}",
            }
        )
    try:
        path = os.path.join(output_dir, "methods_quality.json")
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(findings, fh, indent=2)
    except OSError:
        pass
    return findings


# ---------------------------------------------------------------------------
# Phase 1d section 4: prediction-methods facts (F19-F23)
# ---------------------------------------------------------------------------
# The brief asks this module to record whether a methods practice was used,
# derived from the run's own artifacts and never from the manuscript. The
# functions below read the generated analysis code as TEXT (never execute it),
# plus results.json / data_report.json / research_spec.json. methods_checks.py
# turns the same facts into stable finding codes for VERIFYING; keeping the
# derivation here means the two cannot disagree.

_CODE_FILES = (
    "data_engineer_generated.py",
    "analysis_code.py",
    "analyst_generated.py",
)
_PROMPT_STAGES = ("analyst", "data_engineer")
_PYTHON_FENCE = re.compile(r"```python[ \t]*\n(.*?)```", re.DOTALL)
_SPLIT_MARKER = re.compile(
    r"train_test_split\s*\(|GroupShuffleSplit\s*\(|StratifiedGroupKFold\s*\(|"
    r"train_idx\s*,\s*test_idx\s*=|train_df\s*=\s*df\.iloc|"
    r"train_X\s*,\s*test_X\s*=",
)
_PREPROCESSOR = re.compile(
    r"(StandardScaler|MinMaxScaler|RobustScaler|SimpleImputer|IterativeImputer|"
    r"KNNImputer|OneHotEncoder|OrdinalEncoder|PCA|SMOTE)\s*\("
)
_FULL_DATA = re.compile(
    r"\b(full_df|analytic_input|df_all|all_data|full_data|X_all|data)\b|"
    r"\bdf\b"
)
_RAW_SHAP_CALL = re.compile(r"(?<!safe_)shap_values\s*\(")

#: Model constructors and the imbalance mechanism each family can accept.
MODEL_FAMILIES: dict[str, tuple[str, str]] = {
    "XGBoost": (r"\bXGBClassifier\s*\(", r"scale_pos_weight|class_weight"),
    "LightGBM": (
        r"\bLGBMClassifier\s*\(",
        r"scale_pos_weight|is_unbalance|class_weight",
    ),
    "CatBoost": (r"\bCatBoostClassifier\s*\(", r"auto_class_weights|class_weight"),
    "RandomForest": (r"\bRandomForestClassifier\s*\(", r"class_weight"),
    "ExtraTrees": (r"\bExtraTreesClassifier\s*\(", r"class_weight"),
    "LogisticRegression": (r"\bLogisticRegression\s*\(", r"class_weight"),
    "SGDClassifier": (r"\bSGDClassifier\s*\(", r"class_weight"),
    "DecisionTree": (r"\bDecisionTreeClassifier\s*\(", r"class_weight"),
    "GradientBoosting": (
        r"\bGradientBoostingClassifier\s*\(",
        r"sample_weight",
    ),
    "MLP": (r"\bMLPClassifier\s*\(", r"sample_weight"),
    "Stacking": (r"\bStackingClassifier\s*\(", r""),
}


def _read_text(path: str) -> str:
    try:
        with open(path, encoding="utf-8", errors="replace") as fh:
            return fh.read()
    except OSError:
        return ""


def extract_python_blocks(text: str) -> list[str]:
    """Return the fenced python blocks of an LLM response (or the text itself)."""
    blocks = [match.group(1) for match in _PYTHON_FENCE.finditer(text or "")]
    if blocks:
        return blocks
    stripped = (text or "").strip()
    if stripped.startswith(("import ", "from ", "def ", "#", "\"\"\"")):
        return [stripped]
    return []


def read_generated_code(output_dir: str) -> dict[str, str]:
    """Read every generated-code artifact of a run as text. Never executes it."""
    code: dict[str, str] = {}
    for name in _CODE_FILES:
        path = os.path.join(output_dir, name)
        if os.path.exists(path):
            code[name] = _read_text(path)
    prompts_dir = os.path.join(output_dir, "prompts")
    for stage in _PROMPT_STAGES:
        stage_dir = os.path.join(prompts_dir, stage)
        if not os.path.isdir(stage_dir):
            continue
        for cycle in sorted(os.listdir(stage_dir)):
            response = os.path.join(stage_dir, cycle, "response_raw.txt")
            if not os.path.isfile(response):
                continue
            blocks = extract_python_blocks(_read_text(response))
            if blocks:
                code[f"{stage}/{cycle}/response_raw.txt"] = "\n\n".join(blocks)
    return code


def _combined(code: dict[str, str]) -> str:
    return "\n\n".join(code.values())


def _call_arguments(text: str, open_index: int) -> str:
    """Return the argument text of a call whose '(' is at open_index."""
    depth = 0
    quote = ""
    escaped = False
    chars: list[str] = []
    for index in range(open_index, len(text)):
        char = text[index]
        if quote:
            chars.append(char)
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == quote:
                quote = ""
            continue
        if char in ("'", '"'):
            quote = char
            chars.append(char)
            continue
        if char == "(":
            depth += 1
            if depth == 1:
                continue
        elif char == ")":
            depth -= 1
            if depth == 0:
                break
        chars.append(char)
    return "".join(chars)


def _constructor_calls(code: dict[str, str], pattern: str) -> list[dict[str, str]]:
    calls: list[dict[str, str]] = []
    regex = re.compile(pattern)
    for filename, text in code.items():
        for match in regex.finditer(text):
            paren = text.find("(", match.start())
            if paren < 0:
                continue
            calls.append(
                {
                    "file": filename,
                    "line": str(text.count("\n", 0, match.start()) + 1),
                    "args": _call_arguments(text, paren),
                }
            )
    return calls


def detect_resampling_usage(
    results: Optional[dict[str, Any]],
    code_text: str,
) -> dict[str, Any]:
    """Whether a global resampling step (e.g. SMOTE) was actually used.

    Imbalance parity can be achieved by a global resampling step instead of
    class weights, but only if it was APPLIED. The generated code calls
    analysis_helpers.apply_smote and the helper declines under a group-aware
    split; the decision is recorded in results.warnings. Static code presence
    alone would therefore misclassify the declined case (the p1j dropout run
    is exactly this: SMOTE present in code, declined by the helper, XGBoost
    left unweighted).
    """
    results = results or {}
    text = _serialized(results)
    in_code = bool(
        re.search(r"apply_smote\s*\(|\bSMOTE\s*\(", code_text or "")
    )
    declined = bool(
        re.search(r"smote was not applied|smote declined|smote not applied", text)
    )
    applied = bool(re.search(r"smote_applied.?: ?true|smote was applied", text))
    effective = bool(applied) or (in_code and not declined)
    return {
        "in_code": in_code,
        "applied_from_results": applied,
        "declined_from_results": declined,
        "effective": effective,
    }


def detect_class_weight_usage(
    code: dict[str, str],
    results: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Which model families carry an imbalance mechanism, and which do not (F20)."""
    combined = _combined(code)
    results = results or {}
    mlp_disabled = bool(
        re.search(r"MLP_ENABLED\s*=\s*False", combined, re.IGNORECASE)
    )
    families: dict[str, dict[str, Any]] = {}
    for family, (pattern, mechanism) in MODEL_FAMILIES.items():
        calls = _constructor_calls(code, pattern)
        if not calls:
            continue
        if family == "MLP" and mlp_disabled:
            families[family] = {
                "files": sorted({call["file"] for call in calls}),
                "lines": [call["line"] for call in calls],
                "mechanism": mechanism,
                "weighted": True,
                "skipped_disabled": True,
            }
            continue
        weighted = False
        found_mechanisms: list[str] = []
        for call in calls:
            if mechanism and re.search(mechanism, call["args"], re.IGNORECASE):
                weighted = True
                found_mechanisms.append(mechanism)
            elif family in ("GradientBoosting", "MLP") and "sample_weight" in combined:
                weighted = True
                found_mechanisms.append("sample_weight")
        if family == "Stacking":
            weighted = True
            found_mechanisms.append("base learners")
        families[family] = {
            "files": sorted({call["file"] for call in calls}),
            "lines": [call["line"] for call in calls],
            "mechanism": mechanism,
            "weighted": weighted,
            "found": sorted(set(found_mechanisms)),
        }
    families = _families_actually_fitted(families, results)
    weighted_families = sorted(
        name
        for name, entry in families.items()
        if entry["weighted"] and not entry.get("skipped_disabled")
    )
    unweighted_families = sorted(
        name
        for name, entry in families.items()
        if not entry["weighted"] and not entry.get("skipped_disabled")
    )
    resampling = detect_resampling_usage(results, combined)
    return {
        "families": families,
        "weighted_families": weighted_families,
        "unweighted_families": unweighted_families,
        "class_weights_used": bool(weighted_families),
        "any_weights_or_unweighted": bool(families),
        "resampling": resampling,
        "parity_violation": bool(unweighted_families)
        and not resampling["effective"],
    }


def _normalise_name(value: object) -> str:
    return "".join(ch for ch in str(value).lower() if ch.isalnum())


_FAMILY_MODEL_NAMES: dict[str, tuple[str, ...]] = {
    "XGBoost": ("xgboost", "xgb"),
    "LightGBM": ("lightgbm", "lgbm"),
    "CatBoost": ("catboost",),
    "RandomForest": ("randomforest",),
    "ExtraTrees": ("extratrees", "extrarandomforest"),
    "LogisticRegression": ("logisticregression", "logistic"),
    "SGDClassifier": ("elasticnet", "sgdclassifier", "sgd"),
    "DecisionTree": ("decisiontree",),
    "GradientBoosting": ("gradientboosting", "gradientboostingclassifier"),
    "MLP": ("mlp", "mlpclassifier"),
    "Stacking": ("stackingensemble", "stacking"),
}


def _families_actually_fitted(
    families: dict[str, dict[str, Any]],
    results: dict[str, Any],
) -> dict[str, dict[str, Any]]:
    """Keep only families whose model actually appears in results.all_models.

    Chatty generated code often imports a fallback family it never uses (the
    p1j dropout run imports LGBMClassifier in a try-block but fits no
    LightGBM model). The imbalance finding is about the models that produced
    the reported metrics, so intersect with all_models when it exists.
    """
    models = results.get("all_models")
    if not isinstance(models, dict) or not models:
        return families
    fitted = {_normalise_name(name) for name in models}
    if not fitted:
        return families
    kept: dict[str, dict[str, Any]] = {}
    for family, entry in families.items():
        needles = [
            _normalise_name(needle)
            for needle in _FAMILY_MODEL_NAMES.get(family, (family.lower(),))
        ]
        if any(needle and needle in name for name in fitted for needle in needles):
            kept[family] = entry
    return kept or families


def detect_preprocessing_scope(code: dict[str, str]) -> list[dict[str, str]]:
    """Find preprocessing fitted on full data / before the train-test split.

    F19-style uncertainty is about claims; this is about leakage. A scaler,
    imputer or resampler fitted on the combined frame is a silent
    methodological invalidity, so the checker reads the generated code text:
    any preprocessing call that (a) appears before the file's split marker, or
    (b) is applied to a full-data frame (df/full_df/analytic_input/...), is a
    violation.
    """
    violations: list[dict[str, str]] = []
    for filename, text in code.items():
        lines = text.splitlines()
        split_line = None
        for index, line in enumerate(lines):
            if _SPLIT_MARKER.search(line):
                split_line = index
                break
        for index, line in enumerate(lines):
            if not _PREPROCESSOR.search(line):
                continue
            window = "\n".join(lines[index : index + 4])
            fits = bool(re.search(r"\.(fit|fit_transform|fit_resample)\s*\(", window))
            if not fits:
                continue
            full_data = bool(_FULL_DATA.search(window))
            before_split = split_line is not None and index < split_line
            if full_data and (before_split or split_line is None):
                violations.append(
                    {
                        "where": f"{filename}:{index + 1}",
                        "line": line.strip()[:200],
                        "reason": (
                            "preprocessing is fitted on the full frame"
                            + (" before the train/test split" if before_split else "")
                        ),
                    }
                )
            elif before_split and re.search(
                r"(?<![A-Za-z_])df\s*\[|\bdf\.", window
            ):
                violations.append(
                    {
                        "where": f"{filename}:{index + 1}",
                        "line": line.strip()[:200],
                        "reason": "preprocessing is fitted before the split",
                    }
                )
    return violations


def detect_shap_handling(
    code: dict[str, str],
    helper_text: str,
    results: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Whether SHAP went through the certified helper and handles (n, p, 2) (F23)."""
    results = results or {}
    combined = _combined(code)
    raw_calls = []
    for filename, text in code.items():
        for match in _RAW_SHAP_CALL.finditer(text):
            raw_calls.append(
                {
                    "where": f"{filename}:{text.count(chr(10), 0, match.start()) + 1}",
                }
            )
    text_results = _serialized(results)
    failures = [
        item
        for item in (
            list(results.get("errors") or []) + list(results.get("warnings") or [])
        )
        if "shap" in str(item).lower()
        and any(
            token in str(item).lower()
            for token in ("fail", "error", "index", "array", "shape")
        )
    ]
    helper_3d = bool(
        re.search(r"ndim\s*==\s*3", helper_text or "")
        and re.search(r"shape\[\s*-1\s*\]\s*==\s*2", helper_text or "")
    )
    return {
        "raw_calls": raw_calls,
        "uses_safe_helper": "safe_shap_values" in combined,
        "helper_has_3d_handling": helper_3d,
        "failures": [str(item) for item in failures],
        "top_features_present": bool(results.get("top_features")),
        "shap_used": bool(
            "shap" in combined.lower() or "TreeExplainer" in combined
        ),
        "results_has_3d_mention": "shape[-1] == 2" in text_results
        or "(n, p, 2)" in text_results,
    }


def _base_rate(data_report: dict[str, Any]) -> Optional[float]:
    balance = data_report.get("class_balance") or {}
    if not isinstance(balance, dict):
        return None
    positive = balance.get("class_1")
    try:
        value = float(positive)
    except (TypeError, ValueError):
        return None
    if 0.0 < value < 1.0:
        return value
    return None


def subgroup_cell_facts(
    results: dict[str, Any],
    data_report: Optional[dict[str, Any]] = None,
    *,
    min_positive: int = 10,
    min_n: int = 10,
) -> dict[str, Any]:
    """Per-cell n/n_positive/CI facts from results.subgroup_performance (F19)."""
    data_report = data_report or {}
    rate = _base_rate(data_report)
    cells: list[dict[str, Any]] = []
    subgroups = results.get("subgroup_performance")
    if not isinstance(subgroups, dict):
        subgroups = {}
    for attribute, levels in subgroups.items():
        if not isinstance(levels, dict):
            continue
        for level, cell in levels.items():
            if not isinstance(cell, dict):
                continue
            n = cell.get("n")
            try:
                n_int = int(n) if n is not None else None
            except (TypeError, ValueError):
                n_int = None
            n_positive = None
            estimated = False
            for key in ("n_positive", "n_positive_true", "positives"):
                value = cell.get(key)
                if isinstance(value, (int, float)):
                    n_positive = int(value)
                    break
            if n_positive is None and n_int is not None and rate is not None:
                n_positive = int(round(n_int * rate))
                estimated = True
            has_ci = any(
                isinstance(cell.get(f"{metric}_ci_lower"), (int, float))
                and isinstance(cell.get(f"{metric}_ci_upper"), (int, float))
                for metric in ("auc", "rmse", "mae", "accuracy", "pr_auc")
            ) or (
                isinstance(cell.get("ci_lower"), (int, float))
                and isinstance(cell.get("ci_upper"), (int, float))
            )
            explicit_estimable = cell.get("estimable")
            estimable = True
            if explicit_estimable is False:
                estimable = False
            if n_int is not None and n_int < min_n:
                estimable = False
            if n_positive is not None and n_positive < min_positive:
                estimable = False
            cells.append(
                {
                    "attribute": str(attribute),
                    "level": str(level),
                    "n": n_int,
                    "n_positive": n_positive,
                    "n_positive_estimated": estimated,
                    "has_ci": has_ci,
                    "estimable": estimable,
                    "where": f"results.json:subgroup_performance.{attribute}.{level}",
                }
            )
    missing_ci = [cell for cell in cells if cell["estimable"] and not cell["has_ci"]]
    not_estimable = [cell for cell in cells if not cell["estimable"]]
    explicit_n_positive = [
        cell for cell in cells if cell["n_positive"] is not None and not cell["n_positive_estimated"]
    ]
    return {
        "cells": cells,
        "missing_ci": missing_ci,
        "not_estimable": not_estimable,
        "n_cells": len(cells),
        "all_cells_have_explicit_n_positive": len(explicit_n_positive) == len(cells),
        "attributes": sorted({cell["attribute"] for cell in cells}),
        "estimated_from_base_rate": rate is not None,
    }


def calibration_facts(
    results: dict[str, Any],
    code_facts: dict[str, Any],
    code_text: str = "",
) -> dict[str, Any]:
    """Whether Brier skill and weight-aware recalibration are reported (F21)."""
    results = results or {}
    calibration = results.get("calibration")
    calibration = calibration if isinstance(calibration, dict) else {}
    blob = _serialized(results)
    has_skill = any(
        token in blob
        for token in ("brier_skill", "brier skill", "bss", "skill_score")
    )
    # Cox calibration_slope/intercept are DIAGNOSTICS of miscalibration, not
    # evidence of recalibration; only an explicit recalibrated block counts.
    calibrated_keys = [
        key
        for key in calibration
        if any(
            token in str(key).lower()
            for token in (
                "calibrated_",
                "recalibrat",
                "calibration_method",
                "calibration_model",
                "isotonic",
                "platt",
            )
        )
    ]
    recalibrated_in_code = bool(
        re.search(
            r"calibration_report|calibrate_probabilities|IsotonicRegression",
            code_text or "",
        )
    )
    class_weights_used = bool(code_facts.get("class_weights_used"))
    recalibrated = bool(calibrated_keys) or recalibrated_in_code
    return {
        "calibration_reported": bool(calibration),
        "brier_reported": "brier" in blob,
        "has_brier_skill_score": has_skill,
        "class_weights_used": class_weights_used,
        "recalibrated": recalibrated,
        "recalibration_keys": calibrated_keys,
        "recalibration_in_code": recalibrated_in_code,
        "probability_metrics_reported": any(
            token in blob for token in ("brier", "ece", "calibration")
        ),
    }


def sample_accounting_facts(
    data_report: dict[str, Any],
    results: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Whether analytic_n, n_train and n_test reconcile (ITR triage)."""
    results = results or {}
    analytic = data_report.get("analytic_n")
    n_train = data_report.get("n_train")
    n_test = data_report.get("n_test")

    def _as_int(value: Any) -> Optional[int]:
        try:
            return int(value) if value is not None else None
        except (TypeError, ValueError):
            return None

    analytic_i, train_i, test_i = _as_int(analytic), _as_int(n_train), _as_int(n_test)
    split_sum = (train_i + test_i) if train_i is not None and test_i is not None else None
    mismatch = (
        analytic_i is not None
        and split_sum is not None
        and analytic_i != split_sum
    )
    balance = data_report.get("class_balance") or {}
    counts = []
    if isinstance(balance, dict):
        for value in balance.values():
            if isinstance(value, (int, float)) and (
                isinstance(value, int) or float(value) >= 1.0
            ):
                counts.append(int(round(float(value))))
    balance_sum = sum(counts) if len(counts) >= 2 else None
    balance_wrong_sample = (
        balance_sum is not None
        and analytic_i is not None
        and balance_sum != analytic_i
        and test_i is not None
        and balance_sum == test_i
    )
    trim = (results.get("positivity_diagnostics") or {}).get("n_trimmed")
    return {
        "analytic_n": analytic_i,
        "n_train": train_i,
        "n_test": test_i,
        "split_sum": split_sum,
        "mismatch": bool(mismatch),
        "class_balance_count_sum": balance_sum,
        "class_balance_wrong_sample": bool(balance_wrong_sample),
        "n_trimmed": _as_int(trim),
    }


def spec_soundness_facts(spec: Optional[dict[str, Any]]) -> dict[str, Any]:
    """Whether a causal spec declares a manipulable exposure / intervention."""
    spec = spec or {}
    task = str(spec.get("task_type") or "")
    treatment = spec.get("treatment")
    variable = ""
    operationalization = ""
    if isinstance(treatment, dict):
        variable = str(treatment.get("variable") or "")
        operationalization = str(treatment.get("operationalization") or "")
    else:
        variable = str(treatment or "")
    hypothetical = spec.get("hypothetical_intervention") or spec.get(
        "intervention"
    )
    non_manipulable_names = (
        "MTHEFF",
        "MTHID",
        "MTHUTI",
        "MTHINT",
        "SCHOOLBEL",
        "STUEDEXPCT",
        "PAREDU",
    )
    named_non_manipulable = any(token in variable.upper() for token in non_manipulable_names)
    derived_split = bool(
        re.search(r"median|tertile|quartile|split|above.?median", operationalization, re.I)
    )
    causal = task.startswith("causal")
    is_itr = task == "causal_itr"
    requires_intervention = bool(
        causal
        and (is_itr or named_non_manipulable or derived_split)
        and not hypothetical
    )
    return {
        "task_type": task,
        "treatment_variable": variable,
        "operationalization": operationalization,
        "has_hypothetical_intervention_block": bool(hypothetical),
        "named_non_manipulable_construct": bool(named_non_manipulable),
        "derived_cutpoint": derived_split,
        "causal": causal,
        "requires_hypothetical_intervention": bool(requires_intervention),
    }


def prediction_methods_facts(
    output_dir: str,
    *,
    spec: Optional[dict[str, Any]] = None,
    results: Optional[dict[str, Any]] = None,
    data_report: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """All method facts methods_checks.py needs, derived from run artifacts."""
    if results is None:
        results = _load_json(os.path.join(output_dir, "results.json"))
    if data_report is None:
        data_report = _load_json(os.path.join(output_dir, "data_report.json"))
    spec = spec or _load_json(os.path.join(output_dir, "research_spec.json"))
    helper_text = _read_text(os.path.join(output_dir, "analysis_helpers.py"))
    code = read_generated_code(output_dir)
    code_text = _combined(code)
    class_weight = detect_class_weight_usage(code, results)
    calibration = calibration_facts(results, class_weight, code_text)
    subgroup = subgroup_cell_facts(
        results, data_report, min_positive=10, min_n=10
    )
    return {
        "task_type": str((spec or {}).get("task_type") or ""),
        "code_files": sorted(code),
        "code_chars": sum(len(text) for text in code.values()),
        "class_weight": class_weight,
        "preprocessing": {
            "violations": detect_preprocessing_scope(code),
        },
        "shap": detect_shap_handling(code, helper_text, results),
        "subgroup": subgroup,
        "calibration": calibration,
        "sample_accounting": sample_accounting_facts(data_report, results),
        "spec_soundness": spec_soundness_facts(spec),
        "imbalanced": bool(data_report.get("is_imbalanced"))
        if isinstance(data_report, dict)
        else False,
        "results": results,
        "data_report": data_report,
        "spec": spec,
    }


def _load_json(path: str) -> dict[str, Any]:
    try:
        with open(path, encoding="utf-8") as fh:
            loaded = json.load(fh)
    except (OSError, ValueError):
        return {}
    return loaded if isinstance(loaded, dict) else {}


def prediction_quality_checks(facts: dict[str, Any]) -> list[dict[str, Any]]:
    """The methods-quality facts for a prediction run, as done/not-done rows."""
    checks: list[dict[str, Any]] = []
    subgroup = facts.get("subgroup") or {}
    calibration = facts.get("calibration") or {}
    class_weight = facts.get("class_weight") or {}
    preprocessing = facts.get("preprocessing") or {}
    shap = facts.get("shap") or {}

    cells = subgroup.get("cells") or []
    estimable_cells = [cell for cell in cells if cell.get("estimable")]
    missing_ci = subgroup.get("missing_ci") or []
    no_explicit = [
        cell
        for cell in estimable_cells
        if cell.get("n_positive") is None or cell.get("n_positive_estimated")
    ]
    subgroup_ok = bool(cells) and not missing_ci and not no_explicit
    checks.append(
        {
            "check": "Subgroup cells report n_positive and a 95% CI",
            "done": subgroup_ok,
            "detail": (
                "not applicable: no subgroup cells in results.json"
                if not cells
                else (
                    "all estimable cells carry n_positive and an interval"
                    if subgroup_ok
                    else (
                        f"{len(missing_ci)} estimable cell(s) lack an interval; "
                        f"{len(no_explicit)} cell(s) lack n_positive "
                        "(estimated values do not count)"
                    )
                )
            ),
        }
    )
    serialized_results = _serialized(facts.get("results") or {})
    difference_reported = any(
        token in serialized_results
        for token in ("subgroup_difference", "difference_ci", "claim_permitted")
    )
    checks.append(
        {
            "check": "Subgroup comparisons carry a CI for the difference",
            "done": (not estimable_cells) or difference_reported,
            "detail": (
                "no estimable subgroup cells to compare"
                if not estimable_cells
                else (
                    "a difference interval is recorded"
                    if difference_reported
                    else "no difference interval recorded; a direction is not a finding"
                )
            ),
        }
    )
    unweighted = class_weight.get("unweighted_families") or []
    resampling = class_weight.get("resampling") or {}
    parity_violation = bool(class_weight.get("parity_violation"))
    checks.append(
        {
            "check": "Class imbalance handled the same way for every model",
            "done": not parity_violation,
            "detail": (
                "no classifier constructors found in generated code"
                if not class_weight.get("any_weights_or_unweighted")
                else (
                    "a global resampling step covers every model"
                    if resampling.get("effective")
                    else (
                        "no model family is left unweighted"
                        if not unweighted
                        else "unweighted model family/families: "
                        + ", ".join(unweighted)
                    )
                )
            ),
        }
    )
    checks.append(
        {
            "check": "Calibration reports a Brier skill score against the base rate",
            "done": (not calibration.get("calibration_reported"))
            or calibration.get("has_brier_skill_score", False),
            "detail": (
                "no calibration block"
                if not calibration.get("calibration_reported")
                else (
                    "Brier skill score present"
                    if calibration.get("has_brier_skill_score")
                    else "Brier/ECE reported without the base-rate skill score"
                )
            ),
        }
    )
    checks.append(
        {
            "check": "Probability metrics recalibrated when class weights were used",
            "done": (not calibration.get("class_weights_used"))
            or calibration.get("recalibrated", False),
            "detail": (
                "no class weights used"
                if not calibration.get("class_weights_used")
                else (
                    "recalibration block present"
                    if calibration.get("recalibrated")
                    else "class weights used but no recalibration recorded"
                )
            ),
        }
    )
    violations = preprocessing.get("violations") or []
    checks.append(
        {
            "check": "Preprocessing (imputation/scaling) fit on training data only",
            "done": not violations,
            "detail": (
                "no generated code to inspect"
                if not facts.get("code_files")
                else (
                    "no leakage found in the code text"
                    if not violations
                    else f"{len(violations)} preprocessing fit-before-split/full-data finding(s)"
                )
            ),
        }
    )
    raw_calls = shap.get("raw_calls") or []
    shap_ok = (
        not shap.get("shap_used")
        or (
            shap.get("uses_safe_helper")
            and not raw_calls
            and (
                shap.get("helper_has_3d_handling")
                or not _binary_forest_in_code(facts)
            )
        )
    )
    checks.append(
        {
            "check": "SHAP uses the certified helper that handles (n, p, 2)",
            "done": shap_ok,
            "detail": (
                "SHAP not used in generated code"
                if not shap.get("shap_used")
                else (
                    "certified helper used"
                    if shap_ok
                    else (
                        "helper copy lacks 3-D handling or code calls raw shap_values"
                    )
                )
            ),
        }
    )
    return checks


def _binary_forest_in_code(facts: dict[str, Any]) -> bool:
    families = (facts.get("class_weight") or {}).get("families") or {}
    return any(name in families for name in ("RandomForest", "XGBoost", "ExtraTrees"))


def _prediction_relevant(
    task: str,
    results: dict[str, Any],
    data_report: dict[str, Any],
) -> bool:
    if task == "prediction":
        return True
    if task.startswith("causal"):
        return False
    return "all_models" in results or "calibration" in results
