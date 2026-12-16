"""V7 M4.1 — Verified Dataset Semantic Cache (``src/dataset_memory.py``).

Caches *strictly host-verified* dataset onboarding facts produced by
``src/dataset_stage.py`` (quote-matched ``dataset_docs.verify_passage`` claims,
host-measured missingness/dead variables, verified reverse-coding maps, and
survey weight / cluster caveats), keyed deterministically by
``(raw_file_sha256, doc_file_sha256[, subset])``.

Safety invariants:
- Fail-closed keying: any 1-byte change in any raw data file or documentation
  file changes the cache key and forces fresh verification.
- Zero unverified persistence: claims without passing host verification
  (``citation_check.ok == True`` / ``confidence == "documented"`` / host-measured
  stats) are stripped before writing.
- Zero row-value leakage: only schema metadata, missing-code declarations, and
  verified codebook excerpts are stored — never raw respondent rows.
- Concurrency-safe persistence via ``fcntl.flock`` + atomic temp-file rename.
"""
from __future__ import annotations

import fcntl
import hashlib
import json
import os
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import yaml

SCHEMA_VERSION = "v7-dataset-memory/1"
DEFAULT_CACHE_DIR = "findings_memory/dataset_cache"


# ---------------------------------------------------------------------------
# Deterministic cache keying
# ---------------------------------------------------------------------------


def _normalize_subset_for_key(subset: Mapping[str, Any] | None) -> dict[str, str] | None:
    if not isinstance(subset, Mapping):
        return None
    var = str(subset.get("variable") or "").strip()
    val = subset.get("value")
    if not var or val is None or not str(val).strip():
        return None
    return {"variable": var, "value": str(val).strip()}


def _canonical_raw_manifest(
    raw_files_fp: Mapping[str, Any] | Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Normalize data file fingerprints into a sorted, deterministic list."""
    rows: list[dict[str, Any]] = []
    if isinstance(raw_files_fp, Mapping):
        for name, sha in sorted(raw_files_fp.items(), key=lambda kv: str(kv[0])):
            rows.append({"path": str(name), "sha256": str(sha)})
    else:
        for item in raw_files_fp:
            if not isinstance(item, Mapping):
                continue
            sha = str(item.get("sha256") or "").strip()
            rel = str(item.get("path") or item.get("filename") or "").strip()
            if not sha and not rel:
                continue
            rows.append(
                {
                    "path": rel,
                    "sha256": sha,
                    "size_bytes": item.get("size_bytes"),
                    "mode": str(item.get("mode") or "full_sha256"),
                }
            )
        rows.sort(key=lambda r: (r["path"], r["sha256"]))
    return rows


def _canonical_doc_manifest(doc_hashes: Mapping[str, Any]) -> dict[str, str]:
    return {
        str(k): str(v)
        for k, v in sorted(doc_hashes.items(), key=lambda kv: str(kv[0]))
        if str(k).strip() and str(v).strip()
    }


def compute_cache_key(
    raw_files_fp: Mapping[str, Any] | Sequence[Mapping[str, Any]],
    doc_hashes: Mapping[str, Any],
    *,
    subset: Mapping[str, Any] | None = None,
) -> tuple[str, str, str]:
    """Compute ``(cache_key, raw_file_sha256, doc_file_sha256)``.

    Any modification to raw data fingerprints, documentation hashes, or
    declared subset produces a distinct ``cache_key``.
    """
    raw_norm = _canonical_raw_manifest(raw_files_fp)
    doc_norm = _canonical_doc_manifest(doc_hashes)
    raw_sha = hashlib.sha256(
        json.dumps(raw_norm, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    doc_sha = hashlib.sha256(
        json.dumps(doc_norm, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    key_payload = {
        "schema_version": SCHEMA_VERSION,
        "raw_file_sha256": raw_sha,
        "doc_file_sha256": doc_sha,
        "subset": _normalize_subset_for_key(subset),
    }
    cache_key = hashlib.sha256(
        json.dumps(key_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    return cache_key, raw_sha, doc_sha


# ---------------------------------------------------------------------------
# Host-verification admission filter
# ---------------------------------------------------------------------------


def _citation_check_ok(obj: Any) -> bool:
    if not isinstance(obj, Mapping):
        return False
    chk = obj.get("citation_check")
    if isinstance(chk, Mapping) and chk.get("ok") is True:
        return True
    # Also accept pre-verified citation dict carrying document + locator + ok=True
    if obj.get("ok") is True and obj.get("document"):
        return True
    # Provenance block from dataset_stage Call 2 verified_passage -> onboarding.DOCUMENTED
    if (
        str(obj.get("confidence") or "").lower() == "documented"
        and isinstance(obj.get("provenance"), Mapping)
        and str(obj["provenance"].get("source") or "").strip() not in ("", "file_declaration")
    ):
        return True
    return False


def filter_verified_claims(raw_claims: Mapping[str, Any] | None) -> dict[str, Any]:
    """Keep ONLY host-verified (``verify_passage`` ok) entries from *raw_claims*."""
    if not isinstance(raw_claims, Mapping):
        return {}
    kept: dict[str, Any] = {}
    for key, val in raw_claims.items():
        if isinstance(val, Mapping):
            if _citation_check_ok(val):
                kept[str(key)] = json.loads(json.dumps(dict(val), default=str))
            elif key == "subset" and (val.get("source") == "cli" or val.get("variable")):
                # CLI-pinned subset is a host-supplied parameter, not an unverified doc claim
                if val.get("source") == "cli" or _citation_check_ok(val):
                    kept[str(key)] = json.loads(json.dumps(dict(val), default=str))
        elif isinstance(val, list):
            verified_items = [
                json.loads(json.dumps(dict(item), default=str))
                for item in val
                if isinstance(item, Mapping) and _citation_check_ok(item)
            ]
            if verified_items:
                kept[str(key)] = verified_items
    return kept


def _iter_registry_variables(registry: Mapping[str, Any]) -> list[tuple[str, Mapping[str, Any]]]:
    """Yield ``(var_name, var_meta)`` across both nested and flat registry schemas."""
    out: list[tuple[str, Mapping[str, Any]]] = []
    raw_vars = registry.get("variables")
    if not isinstance(raw_vars, Mapping):
        return out

    def _collect_list(seq: Any) -> None:
        if not isinstance(seq, list):
            return
        for item in seq:
            if isinstance(item, Mapping) and str(item.get("name") or "").strip():
                out.append((str(item["name"]).strip(), item))

    # Real dataset_stage / Tier-1 registry layout: variables.{outcomes, predictors.{...}}
    has_structured = any(k in raw_vars for k in ("outcomes", "predictors", "treatments", "items"))
    if has_structured:
        for top_key in ("outcomes", "treatments", "items"):
            _collect_list(raw_vars.get(top_key))
        preds = raw_vars.get("predictors")
        if isinstance(preds, list):
            _collect_list(preds)
        elif isinstance(preds, Mapping):
            for group_list in preds.values():
                _collect_list(group_list)
    else:
        for vname, vmeta in raw_vars.items():
            if isinstance(vmeta, Mapping) and str(vname).strip():
                out.append((str(vname).strip(), vmeta))
    return out


def _extract_verified_variables_and_maps(
    registry: Mapping[str, Any] | None,
    spec: Mapping[str, Any] | None = None,
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]], dict[str, dict[str, Any]], list[str]]:
    """Extract verified variable descriptions, reverse-coding maps, missingness, and dead vars."""
    verified_vars: dict[str, dict[str, Any]] = {}
    reverse_maps: dict[str, dict[str, Any]] = {}
    missing_decls: dict[str, dict[str, Any]] = {}
    dead_vars: set[str] = set()

    if not isinstance(registry, Mapping):
        return verified_vars, reverse_maps, missing_decls, []

    # Collect reverse-coded variable names declared in spec/registry
    rev_names: set[str] = set()
    if isinstance(spec, Mapping):
        for k in ("reverse_coded_items", "reverse_items", "reverse_coded"):
            raw = spec.get(k)
            if isinstance(raw, list):
                rev_names.update(str(x).strip() for x in raw if str(x).strip())
        # Also inspect constructs / item specs if present
        for item in spec.get("items") or []:
            if isinstance(item, Mapping) and item.get("reverse_coded") is True and item.get("variable"):
                rev_names.add(str(item["variable"]).strip())

    for vstr, vmeta in _iter_registry_variables(registry):
        codebook = vmeta.get("codebook") if isinstance(vmeta.get("codebook"), Mapping) else {}

        # Host-measured missingness and dead-variable detection
        pct = vmeta.get("pct_missing")
        pct_val: float | None = None
        if isinstance(pct, (int, float)):
            pct_val = round(float(pct), 4)
            if pct_val >= 99.0:
                dead_vars.add(vstr)
        m_codes = vmeta.get("missing_codes") if vmeta.get("missing_codes") is not None else codebook.get("missing_codes")
        clean_mcodes: list[Any] = []
        if isinstance(m_codes, list):
            for mc in m_codes:
                if isinstance(mc, Mapping) and "code" in mc:
                    clean_mcodes.append(mc["code"])
                else:
                    clean_mcodes.append(mc)

        conf = str(vmeta.get("confidence") or "").strip().lower()
        prov = vmeta.get("provenance") if isinstance(vmeta.get("provenance"), Mapping) else {}
        prov_src = str(prov.get("source") or "").strip()
        is_doc_verified = conf == "documented" and prov_src not in ("", "file_declaration")
        is_file_verified = prov_src == "file_declaration" and bool(prov.get("file"))

        if is_doc_verified or is_file_verified or pct_val is not None:
            missing_decls[vstr] = {
                "missing_codes": clean_mcodes,
                "pct_missing_host": pct_val,
                "verified_source": prov_src if is_doc_verified else "host_measured",
            }

        # Only persist variable semantic descriptions when verified against codebook/SPSS metadata
        if is_doc_verified or is_file_verified:
            entry: dict[str, Any] = {
                "label": str(vmeta.get("label") or vstr).strip(),
                "type": str(vmeta.get("type") or "").strip(),
                "confidence": "documented" if is_doc_verified else "file_metadata",
                "provenance": dict(prov),
                "missing_codes": clean_mcodes,
            }
            if pct_val is not None:
                entry["pct_missing_host"] = pct_val
            val_codes = vmeta.get("value_codes") or codebook.get("value_codes")
            if isinstance(val_codes, list) and val_codes:
                entry["value_codes"] = list(val_codes)[:32]
            val_labels = vmeta.get("value_labels") or codebook.get("real_value_labels")
            if isinstance(val_labels, Mapping) and val_labels:
                entry["value_labels"] = {
                    str(k): str(v) for k, v in list(val_labels.items())[:32]
                }
            verified_vars[vstr] = entry

        # Reverse-coding map (only when backed by verified codebook/file metadata)
        is_rev = bool(vmeta.get("reverse_coded")) or vstr in rev_names
        if is_rev and (is_doc_verified or is_file_verified):
            reverse_maps[vstr] = {
                "reverse_coded": True,
                "label": str(vmeta.get("label") or vstr).strip(),
                "provenance": dict(prov),
                "scale_direction": str(vmeta.get("scale_direction") or "reversed_to_higher_construct"),
            }

    return verified_vars, reverse_maps, missing_decls, sorted(dead_vars)


def build_verified_cache_entry(
    *,
    cache_key: str,
    raw_file_sha256: str,
    doc_file_sha256: str,
    data_files_fp: Mapping[str, Any] | Sequence[Mapping[str, Any]],
    doc_hashes: Mapping[str, Any],
    design: Mapping[str, Any],
    registry: Mapping[str, Any] | None = None,
    spec: Mapping[str, Any] | None = None,
    subset: Mapping[str, Any] | None = None,
    dead_variables: Sequence[str] | None = None,
    question_sha256: str | None = None,
    question: str | None = None,
) -> dict[str, Any]:
    """Construct a sanitized, host-verified DatasetMemory cache entry."""
    verified_claims = filter_verified_claims(design.get("verified_claims"))
    verified_vars, reverse_maps, missing_decls, reg_dead = _extract_verified_variables_and_maps(
        registry, spec
    )
    all_dead = sorted(set(reg_dead) | {str(d).strip() for d in (dead_variables or []) if str(d).strip()})

    # Survey weight & cluster caveats derived strictly from verified claims
    rep_design = design.get("documented_replicate_design")
    caveats: dict[str, Any] = {
        "primary_weight": design.get("documented_primary_weight"),
        "documented_weights": sorted(str(w) for w in (design.get("documented_weights") or [])),
        "cluster_id_variable": design.get("cluster_id_variable"),
        "id_variable": design.get("id_variable"),
        "replicate_design": json.loads(json.dumps(rep_design, default=str)) if rep_design else None,
        "weights_verified": "weights" in verified_claims,
        "replicate_weights_verified": "replicate_weights" in verified_claims,
        "cluster_verified": "cluster_id_variable" in verified_claims,
        "plausible_values_verified": "plausible_values" in verified_claims,
    }

    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    entry: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "cache_key": cache_key,
        "raw_file_sha256": raw_file_sha256,
        "doc_file_sha256": doc_file_sha256,
        "subset": _normalize_subset_for_key(subset),
        "created_at": now,
        "updated_at": now,
        "data_files": _canonical_raw_manifest(data_files_fp),
        "doc_hashes": _canonical_doc_manifest(doc_hashes),
        "design_snapshot": {
            "rel_data_file": str(design.get("rel_data_file") or ""),
            "filename": str(design.get("filename") or ""),
            "is_sav": bool(design.get("is_sav", False)),
            "temporal_order": list(design.get("temporal_order") or []),
            "call1_subset": (
                dict(design["call1_subset"])
                if isinstance(design.get("call1_subset"), Mapping)
                else None
            ),
            "unit_of_analysis": design.get("unit_of_analysis"),
            "id_variable": design.get("id_variable"),
            "cluster_id_variable": design.get("cluster_id_variable"),
            "documented_primary_weight": design.get("documented_primary_weight"),
            "documented_weights": sorted(str(w) for w in (design.get("documented_weights") or [])),
            "documented_replicate_design": (
                json.loads(json.dumps(rep_design, default=str)) if rep_design else None
            ),
            "all_pv_vars": sorted(str(v) for v in (design.get("all_pv_vars") or [])),
            "tier3_exact": sorted(str(v) for v in (design.get("tier3_exact") or [])),
            "formula_fallback_used": bool(design.get("formula_fallback_used", False)),
            "dataset_title": (
                dict(design["dataset_title"])
                if isinstance(design.get("dataset_title"), Mapping)
                else {}
            ),
            "source_citation": str(design.get("source_citation") or "").strip(),
        },
        "verified_claims": verified_claims,
        "verified_variables": verified_vars,
        "reverse_coding_maps": reverse_maps,
        "missingness_declarations": missing_decls,
        "survey_weight_and_cluster_caveats": caveats,
        "dead_variables": all_dead,
        "questions_seen": [],
    }
    if question_sha256:
        entry["questions_seen"].append(
            {
                "question_sha256": str(question_sha256),
                "question_preview": str(question or "")[:180],
                "recorded_at": now,
            }
        )
    return entry


def _merge_cache_entries(existing: Mapping[str, Any], incoming: Mapping[str, Any]) -> dict[str, Any]:
    """Merge verified variable facts, reverse-coding maps, missingness, and dead vars."""
    merged = json.loads(json.dumps(dict(existing), default=str))
    merged["updated_at"] = incoming.get("updated_at") or datetime.now(timezone.utc).isoformat(timespec="seconds")

    # Prefer incoming design snapshot if populated
    inc_ds = incoming.get("design_snapshot")
    if isinstance(inc_ds, Mapping) and inc_ds.get("filename"):
        merged["design_snapshot"] = dict(inc_ds)

    # Union verified_claims (newer verified entries overwrite same claim key)
    vc = dict(merged.get("verified_claims") or {})
    for k, v in (incoming.get("verified_claims") or {}).items():
        vc[k] = v
    merged["verified_claims"] = vc

    # Merge verified_variables (prefer "documented" over "file_metadata")
    vv = dict(merged.get("verified_variables") or {})
    for vname, vinfo in (incoming.get("verified_variables") or {}).items():
        prev = vv.get(vname)
        if not isinstance(prev, Mapping):
            vv[vname] = dict(vinfo)
        elif prev.get("confidence") == "documented" and vinfo.get("confidence") != "documented":
            # Keep documented description, refresh host-measured pct_missing if present
            updated = dict(prev)
            if vinfo.get("pct_missing_host") is not None:
                updated["pct_missing_host"] = vinfo["pct_missing_host"]
            vv[vname] = updated
        else:
            vv[vname] = dict(vinfo)
    merged["verified_variables"] = vv

    # Merge reverse_coding_maps & missingness_declarations
    rcm = dict(merged.get("reverse_coding_maps") or {})
    rcm.update(dict(incoming.get("reverse_coding_maps") or {}))
    merged["reverse_coding_maps"] = rcm

    md = dict(merged.get("missingness_declarations") or {})
    md.update(dict(incoming.get("missingness_declarations") or {}))
    merged["missingness_declarations"] = md

    if isinstance(incoming.get("survey_weight_and_cluster_caveats"), Mapping):
        merged["survey_weight_and_cluster_caveats"] = dict(incoming["survey_weight_and_cluster_caveats"])

    merged["dead_variables"] = sorted(
        set(merged.get("dead_variables") or []) | set(incoming.get("dead_variables") or [])
    )

    seen_q = {
        str(q.get("question_sha256") or "")
        for q in (merged.get("questions_seen") or [])
        if isinstance(q, Mapping)
    }
    q_list = list(merged.get("questions_seen") or [])
    for q in incoming.get("questions_seen") or []:
        if isinstance(q, Mapping):
            qsha = str(q.get("question_sha256") or "")
            if qsha and qsha not in seen_q:
                seen_q.add(qsha)
                q_list.append(dict(q))
    merged["questions_seen"] = q_list[-50:]
    return merged


# ---------------------------------------------------------------------------
# DatasetMemory persistent store
# ---------------------------------------------------------------------------


class DatasetMemory:
    """Persistent SHA-256-keyed cache of host-verified dataset onboarding facts."""

    def __init__(self, cache_dir: str | os.PathLike[str] = DEFAULT_CACHE_DIR) -> None:
        self.cache_dir = Path(cache_dir)

    def _entry_path(self, cache_key: str) -> Path:
        return self.cache_dir / f"{cache_key}.json"

    def lookup(
        self,
        raw_files_fp: Mapping[str, Any] | Sequence[Mapping[str, Any]],
        doc_hashes: Mapping[str, Any],
        *,
        subset: Mapping[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        """Return the verified cache entry for exact ``(raw_sha, doc_sha, subset)`` or ``None``."""
        cache_key, raw_sha, doc_sha = compute_cache_key(raw_files_fp, doc_hashes, subset=subset)
        path = self._entry_path(cache_key)
        if not path.is_file():
            return None
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        if not isinstance(payload, dict):
            return None
        # Fail-closed double check of stored hashes
        if (
            payload.get("schema_version") != SCHEMA_VERSION
            or payload.get("cache_key") != cache_key
            or payload.get("raw_file_sha256") != raw_sha
            or payload.get("doc_file_sha256") != doc_sha
        ):
            return None
        return payload

    def record_verified_atomic(
        self,
        raw_files_fp: Mapping[str, Any] | Sequence[Mapping[str, Any]],
        doc_hashes: Mapping[str, Any],
        *,
        design: Mapping[str, Any],
        registry: Mapping[str, Any] | None = None,
        spec: Mapping[str, Any] | None = None,
        subset: Mapping[str, Any] | None = None,
        dead_variables: Sequence[str] | None = None,
        question_sha256: str | None = None,
        question: str | None = None,
    ) -> dict[str, Any]:
        """Atomically persist (merging if present) host-verified claims for this dataset."""
        cache_key, raw_sha, doc_sha = compute_cache_key(raw_files_fp, doc_hashes, subset=subset)
        incoming = build_verified_cache_entry(
            cache_key=cache_key,
            raw_file_sha256=raw_sha,
            doc_file_sha256=doc_sha,
            data_files_fp=raw_files_fp,
            doc_hashes=doc_hashes,
            design=design,
            registry=registry,
            spec=spec,
            subset=subset,
            dead_variables=dead_variables,
            question_sha256=question_sha256,
            question=question,
        )
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        path = self._entry_path(cache_key)
        lock_path = self.cache_dir / f"{cache_key}.lock"
        with open(lock_path, "a+", encoding="utf-8") as lock_fh:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
            try:
                final_payload = incoming
                if path.is_file():
                    try:
                        existing = json.loads(path.read_text(encoding="utf-8"))
                        if isinstance(existing, Mapping) and existing.get("cache_key") == cache_key:
                            final_payload = _merge_cache_entries(existing, incoming)
                    except (OSError, ValueError):
                        pass
                tmp_path = self.cache_dir / f"{cache_key}.{os.getpid()}.{threading.get_ident()}.tmp"
                try:
                    tmp_path.write_text(
                        json.dumps(final_payload, indent=2, ensure_ascii=True) + "\n",
                        encoding="utf-8",
                    )
                    os.replace(tmp_path, path)
                finally:
                    if tmp_path.exists():
                        try:
                            tmp_path.unlink()
                        except OSError:
                            pass
                return final_payload
            finally:
                fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)

    def record_dead_variables_atomic(
        self,
        raw_files_fp: Mapping[str, Any] | Sequence[Mapping[str, Any]],
        doc_hashes: Mapping[str, Any],
        dead_variables: Sequence[str],
        *,
        design: Mapping[str, Any] | None = None,
        subset: Mapping[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        """Record host-observed dead variables (>=99% missing) even if a stage stops."""
        clean_dead = sorted({str(v).strip() for v in dead_variables if str(v).strip()})
        if not clean_dead:
            return None
        if design is None:
            existing = self.lookup(raw_files_fp, doc_hashes, subset=subset)
            if existing is None:
                return None
            design = existing.get("design_snapshot") or {}
        return self.record_verified_atomic(
            raw_files_fp,
            doc_hashes,
            design=design,
            subset=subset,
            dead_variables=clean_dead,
        )

    def seed_from_stage_dir(self, stage_dir: str | os.PathLike[str]) -> dict[str, Any] | None:
        """Populate the cache from an existing completed ``dataset_stage`` directory."""
        sdir = Path(stage_dir)
        report_path = sdir / "dataset_stage_report.json"
        reg_path = sdir / "registry.yaml"
        spec_path = sdir / "research_spec.json"
        if not report_path.is_file() or not reg_path.is_file():
            return None
        try:
            report = json.loads(report_path.read_text(encoding="utf-8"))
            registry = yaml.safe_load(reg_path.read_text(encoding="utf-8")) or {}
            spec = (
                json.loads(spec_path.read_text(encoding="utf-8"))
                if spec_path.is_file()
                else None
            )
        except (OSError, ValueError, yaml.YAMLError):
            return None
        data_files_fp = report.get("data_files") or []
        doc_hashes = report.get("doc_hashes") or {}
        if not data_files_fp or not doc_hashes:
            return None
        rel_data_file = str(report.get("primary_data_file") or registry.get("data_file") or "")
        filename = Path(rel_data_file).name if rel_data_file else ""
        sd_blk = registry.get("survey_design") if isinstance(registry.get("survey_design"), Mapping) else {}
        weights_blk = registry.get("weights") if isinstance(registry.get("weights"), Mapping) else {}
        cluster_blk = sd_blk.get("cluster") if isinstance(sd_blk.get("cluster"), Mapping) else {}
        rep_blk = (
            sd_blk.get("documented_replicate_design")
            if isinstance(sd_blk.get("documented_replicate_design"), Mapping)
            else (registry.get("replicate_weights") if isinstance(registry.get("replicate_weights"), Mapping) else None)
        )
        primary_w = sd_blk.get("documented_primary_weight") or weights_blk.get("primary")
        doc_w = list(sd_blk.get("documented_weights") or weights_blk.get("documented") or [])
        id_var = sd_blk.get("id_variable") or registry.get("id_variable")
        cluster_var = cluster_blk.get("id_variable") or registry.get("cluster_id_variable")
        vc = report.get("verified_claims") or {}
        design_stub: dict[str, Any] = {
            "rel_data_file": rel_data_file,
            "filename": filename,
            "is_sav": filename.lower().endswith(".sav"),
            "temporal_order": list(registry.get("temporal_order") or []),
            "call1_subset": report.get("subset"),
            "unit_of_analysis": registry.get("unit_of_analysis") or (vc.get("unit_of_analysis") or {}).get("value"),
            "id_variable": id_var,
            "cluster_id_variable": cluster_var,
            "documented_primary_weight": primary_w,
            "documented_weights": doc_w,
            "documented_replicate_design": rep_blk,
            "all_pv_vars": sorted(
                {
                    str(m)
                    for pv in (vc.get("plausible_values") or [])
                    if isinstance(pv, Mapping)
                    for m in (pv.get("members") or [])
                }
            ),
            "tier3_exact": sorted(
                set(str(w) for w in doc_w)
                | ({str(id_var)} if id_var else set())
            ),
            "verified_claims": vc,
            "formula_fallback_used": bool(report.get("formula_fallback_used", False)),
            "dataset_title": registry.get("dataset_title") or {"short": registry.get("display_name", "")},
            "source_citation": str(registry.get("source_citation") or ""),
        }
        return self.record_verified_atomic(
            data_files_fp,
            doc_hashes,
            design=design_stub,
            registry=registry,
            spec=spec,
            subset=report.get("cli_subset"),
            question_sha256=report.get("question_sha256"),
            question=report.get("question"),
        )


# ---------------------------------------------------------------------------
# Reconstructing live Call-1 `design` & Call-2 cached context
# ---------------------------------------------------------------------------


def reconstruct_design_from_cache(
    cached_entry: Mapping[str, Any],
    reader_output: Mapping[str, Any],
    *,
    cli_subset: Mapping[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Rebuild ``dataset_stage``'s Call-1 ``design`` dict from *cached_entry* + live *reader_output*.

    Returns ``None`` (fail-closed cache miss) if the cached primary file or any
    cached structural variable no longer matches ``reader_output``.
    """
    snap = cached_entry.get("design_snapshot")
    if not isinstance(snap, Mapping):
        return None
    files = reader_output.get("files")
    if not isinstance(files, list) or not files:
        return None

    target_rel = str(snap.get("rel_data_file") or "")
    target_fn = str(snap.get("filename") or "")
    matched_rec: Mapping[str, Any] | None = None
    for frec in files:
        if not isinstance(frec, Mapping):
            continue
        f_rel = str(frec.get("relative_path") or frec.get("path") or "")
        f_name = str(frec.get("filename") or Path(f_rel).name)
        if (target_rel and f_rel == target_rel) or (target_fn and f_name == target_fn):
            matched_rec = frec
            break
    if matched_rec is None and len(files) == 1 and isinstance(files[0], Mapping):
        matched_rec = files[0]
    if matched_rec is None:
        return None

    raw_vars = matched_rec.get("variables")
    if not isinstance(raw_vars, list) or not raw_vars:
        return None
    var_by_name: dict[str, dict[str, Any]] = {}
    lower_to_name: dict[str, str] = {}
    for v in raw_vars:
        if isinstance(v, Mapping) and v.get("name"):
            vn = str(v["name"])
            var_by_name[vn] = dict(v)
            lower_to_name[vn.lower()] = vn

    # Verify cached structural column names still exist in live file header
    for field_name in ("id_variable", "cluster_id_variable", "documented_primary_weight"):
        vname = snap.get(field_name)
        if vname and str(vname) not in var_by_name:
            return None
    doc_weights = [str(w) for w in (snap.get("documented_weights") or [])]
    if any(w not in var_by_name for w in doc_weights):
        return None

    is_sav = bool(snap.get("is_sav", str(matched_rec.get("filename") or "").lower().endswith(".sav")))
    call1_subset = (
        dict(snap["call1_subset"]) if isinstance(snap.get("call1_subset"), Mapping) else None
    )
    if cli_subset is not None:
        call1_subset = dict(cli_subset)

    return {
        "file_record": dict(matched_rec),
        "rel_data_file": target_rel or str(matched_rec.get("relative_path") or matched_rec.get("filename") or ""),
        "filename": target_fn or str(matched_rec.get("filename") or ""),
        "is_sav": is_sav,
        "var_by_name": var_by_name,
        "lower_to_name": lower_to_name,
        "temporal_order": list(snap.get("temporal_order") or []),
        "call1_subset": call1_subset,
        "unit_of_analysis": snap.get("unit_of_analysis"),
        "id_variable": snap.get("id_variable"),
        "cluster_id_variable": snap.get("cluster_id_variable"),
        "documented_primary_weight": snap.get("documented_primary_weight"),
        "documented_weights": set(doc_weights),
        "documented_replicate_design": snap.get("documented_replicate_design"),
        "all_pv_vars": set(str(v) for v in (snap.get("all_pv_vars") or [])),
        "tier3_exact": set(str(v) for v in (snap.get("tier3_exact") or [])),
        "verified_claims": dict(cached_entry.get("verified_claims") or {}),
        "dropped_claims": [],
        "formula_fallback_used": bool(snap.get("formula_fallback_used", False)),
        "dataset_title": dict(snap.get("dataset_title") or {}),
        "source_citation": str(snap.get("source_citation") or ""),
        "_reconstructed_from_dataset_memory": True,
    }


def format_cached_facts_for_call2(
    cached_entry: Mapping[str, Any] | None,
    *,
    max_chars: int = 4000,
) -> str:
    """Render host-verified cached variable facts & caveats for Call-2 prompt enrichment."""
    if not isinstance(cached_entry, Mapping):
        return ""
    lines: list[str] = [
        "## Verified Dataset Semantic Cache (Host-Verified Facts from Prior Onboarding)",
        "The following metadata was previously verified against the exact same raw data and documentation hashes (SHA-256 matched). Reuse these facts directly without re-discovering them:",
    ]
    caveats = cached_entry.get("survey_weight_and_cluster_caveats")
    if isinstance(caveats, Mapping):
        lines.append(
            f"- Survey design caveats: primary_weight={caveats.get('primary_weight')}, "
            f"cluster_id={caveats.get('cluster_id_variable')}, "
            f"replicate_weights_verified={bool(caveats.get('replicate_weights_verified'))}"
        )
    dead = cached_entry.get("dead_variables") or []
    if dead:
        lines.append("- Host-observed dead variables (>=99% missing; DO NOT select): " + ", ".join(str(d) for d in dead[:30]))
    rev = cached_entry.get("reverse_coding_maps") or {}
    if isinstance(rev, Mapping) and rev:
        rev_items = [f"{k} ({v.get('scale_direction', 'reversed')})" for k, v in list(rev.items())[:20]]
        lines.append("- Verified reverse-coded variables: " + ", ".join(rev_items))
    vvars = cached_entry.get("verified_variables") or {}
    if isinstance(vvars, Mapping) and vvars:
        lines.append("- Verified variable descriptions & missingness:")
        for vname, info in list(vvars.items())[:40]:
            if not isinstance(info, Mapping):
                continue
            pct = info.get("pct_missing_host")
            pct_str = f", pct_missing={pct}%" if pct is not None else ""
            mc = info.get("missing_codes") or []
            mc_str = f", missing_codes={mc[:6]}" if mc else ""
            lines.append(
                f"  - {vname} [{info.get('type', '?')}, {info.get('confidence', '?')}]: "
                f"{str(info.get('label') or vname)[:100]}{pct_str}{mc_str}"
            )
    block = "\n".join(lines)
    if len(block) > max_chars:
        block = block[:max_chars] + "\n... [cached facts truncated]"
    return block
