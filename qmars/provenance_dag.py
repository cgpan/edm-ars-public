r"""Cryptographic Pipeline Lineage, W3C PROV-O / RO-Crate Packaging, Macro Data-Chaining,
and Offline Verification (`qmars/provenance_dag.py`).

Provides background, zero-API-cost (`$0`) end-to-end research traceability across BOTH
methodological and empirical QMARS studies without cluttering reader-facing manuscript prose:
  1. `env_lock.json`            — Git commit SHA, kernel version, Python/package/R versions.
  2. `pipeline_trace.jsonl`     — Append-only SHA-256 hash-chained DAG stage execution ledger.
  3. `macro_lineage.json`       — Maps every `\val{<key>}` in `paper.tex` & `tables/*.tex` to its
                                  rendered `numbers.tex` token, raw `results.json`/`data_report.json`
                                  leaf value + SHA-256, producer script SHA-256, upstream design lock,
                                  and governing Claim Card IDs.
  4. `provenance_manifest.json` — W3C PROV-O JSON-LD (`prov:Entity`, `prov:Activity`, `prov:Agent`)
                                  and complete per-artifact SHA-256 checksum table.
  5. `ro-crate-metadata.json`   — RO-Crate 1.1 JSON-LD research object descriptor.
  6. `PIPELINE_TRACE.md`        — Human-readable Markdown audit dossier.
  7. `verify_pipeline_bundle`   — Fail-closed offline cryptographic & `\val{}` lineage verifier.
"""
from __future__ import annotations

import importlib.metadata
import json
import platform
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import qmars
from qmars.kernel import KERNEL_VERSION
from qmars.kernel.contracts import (
    NodeExecutionRecord,
    StudyTrack,
    sha256_file,
    sha256_json,
    utc_now_iso,
)
from src.numbers import inventory
from src.provenance import git_sha, spec_hash
from src.research.protocol import protocol_from_dict, verify_frozen

REPO_ROOT = Path(__file__).resolve().parents[1]
GENESIS_HASH = "0" * 64

_TRACKED_PACKAGES: tuple[str, ...] = (
    "numpy",
    "scipy",
    "pandas",
    "scikit-learn",
    "statsmodels",
    "matplotlib",
    "pyyaml",
)

_SELF_BUNDLE_FILES: frozenset[str] = frozenset(
    {
        "provenance_manifest.json",
        "ro-crate-metadata.json",
        "PIPELINE_TRACE.md",
    }
)

_VAL_REF_RE = re.compile(r"\\val\s*\{([^{}]+)\}")
_DEFINEVAL_PREFIX = r"\defineval{"
_EMP_CSNAME_PREFIX = r"\expandafter\newcommand\csname num@"
_EMP_CSNAME_MID = r"\endcsname{"


# ---------------------------------------------------------------------------
# 1. Environment & Code Lock (`env_lock.json`)
# ---------------------------------------------------------------------------
def build_environment_lock(
    run_dir: str | Path,
    *,
    repo_root: str | Path | None = None,
) -> dict[str, Any]:
    """Capture code commit SHA and runtime package versions into `env_lock.json`."""
    rdir = Path(run_dir)
    root = Path(repo_root) if repo_root is not None else REPO_ROOT
    pkgs: dict[str, str | None] = {}
    for pkg in _TRACKED_PACKAGES:
        try:
            pkgs[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            pkgs[pkg] = None

    r_env: Any = None
    r_ver_p = rdir / "r_versions.json"
    if r_ver_p.is_file():
        try:
            r_env = json.loads(r_ver_p.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            r_env = None

    payload: dict[str, Any] = {
        "schema_version": "v9-env-lock/1",
        "captured_at": utc_now_iso(),
        "qmars_version": qmars.__version__,
        "kernel_version": KERNEL_VERSION,
        "git_sha": git_sha(root),
        "python_version": platform.python_version(),
        "platform_machine": platform.machine(),
        "python_packages": pkgs,
        "r_environment": r_env,
    }
    rdir.mkdir(parents=True, exist_ok=True)
    (rdir / "env_lock.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


# ---------------------------------------------------------------------------
# 2. Append-Only Hash-Chained Execution Ledger (`pipeline_trace.jsonl`)
# ---------------------------------------------------------------------------
class PipelineTraceLedger:
    """Append-only SHA-256 hash-chained log of DAG stage executions."""

    def __init__(self, trace_path: str | Path) -> None:
        self.trace_path = Path(trace_path)

    def _read_tail(self) -> tuple[int, str]:
        if not self.trace_path.is_file():
            return -1, GENESIS_HASH
        lines = [ln.strip() for ln in self.trace_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if not lines:
            return -1, GENESIS_HASH
        last = json.loads(lines[-1])
        return int(last["event_index"]), str(last["event_sha256"])

    def append_node_event(
        self,
        rec: NodeExecutionRecord,
        *,
        extra: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        prev_idx, prev_sha = self._read_tail()
        body: dict[str, Any] = {
            "schema_version": "v9-pipeline-trace/1",
            "event_index": prev_idx + 1,
            "timestamp": rec.finished_at or utc_now_iso(),
            "node_id": rec.node_id,
            "track": rec.track,
            "status": rec.status,
            "elapsed_sec": round(rec.elapsed_sec, 4),
            "input_digests": dict(sorted(rec.input_digests.items())),
            "output_digests": dict(sorted(rec.output_digests.items())),
            "error": rec.error,
            "prev_event_sha256": prev_sha,
        }
        if extra:
            body["extra"] = dict(extra)
        ev_sha = sha256_json(body)
        entry = {**body, "event_sha256": ev_sha}
        self.trace_path.parent.mkdir(parents=True, exist_ok=True)
        with self.trace_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, sort_keys=True) + "\n")
        return entry

    @staticmethod
    def verify_chain(trace_path: str | Path) -> tuple[int, list[str]]:
        """Verify genesis anchor, index monotonicity, prev-hash links, and per-entry digests."""
        tp = Path(trace_path)
        if not tp.is_file():
            return 0, []
        errors: list[str] = []
        raw_lines = [ln.strip() for ln in tp.read_text(encoding="utf-8").splitlines() if ln.strip()]
        expected_prev = GENESIS_HASH
        for idx, raw in enumerate(raw_lines):
            try:
                obj = json.loads(raw)
            except ValueError as exc:
                errors.append(f"pipeline_trace.jsonl line {idx}: invalid JSON ({exc})")
                break
            if not isinstance(obj, dict):
                errors.append(f"pipeline_trace.jsonl line {idx}: entry is not a JSON object")
                break
            recorded_sha = str(obj.get("event_sha256") or "")
            body = {k: v for k, v in obj.items() if k != "event_sha256"}
            recomputed_sha = sha256_json(body)
            if obj.get("event_index") != idx:
                errors.append(
                    f"pipeline_trace.jsonl line {idx}: event_index={obj.get('event_index')!r} != expected {idx}"
                )
            if obj.get("prev_event_sha256") != expected_prev:
                errors.append(
                    f"pipeline_trace.jsonl line {idx}: broken hash chain "
                    f"(prev_event_sha256={obj.get('prev_event_sha256')!r} != {expected_prev!r})"
                )
            if recorded_sha != recomputed_sha:
                errors.append(
                    f"pipeline_trace.jsonl line {idx}: tampered event digest "
                    f"(recorded={recorded_sha[:16]}... != recomputed={recomputed_sha[:16]}...)"
                )
            expected_prev = recorded_sha
        return len(raw_lines), errors


# ---------------------------------------------------------------------------
# 3. `\val{}` Macro Parsing & Data-Chaining (`macro_lineage.json`)
# ---------------------------------------------------------------------------
def _extract_braced(line: str, open_brace_idx: int) -> tuple[str, int] | None:
    """Extract balanced `{...}` content starting at `open_brace_idx`."""
    if open_brace_idx >= len(line) or line[open_brace_idx] != "{":
        return None
    depth = 0
    chars: list[str] = []
    for i in range(open_brace_idx, len(line)):
        ch = line[i]
        if ch == "{":
            if depth > 0:
                chars.append(ch)
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return "".join(chars), i + 1
            chars.append(ch)
        else:
            chars.append(ch)
    return None


def parse_numbers_tex_definitions(numbers_tex_path: str | Path) -> dict[str, str]:
    """Parse macro definitions from both methodological and empirical `numbers.tex` formats."""
    p = Path(numbers_tex_path)
    if not p.is_file():
        return {}
    defs: dict[str, str] = {}
    for raw_line in p.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("%"):
            continue
        if line.startswith(_DEFINEVAL_PREFIX):
            first = _extract_braced(line, len(_DEFINEVAL_PREFIX) - 1)
            if first is not None:
                key, next_idx = first
                second = _extract_braced(line, next_idx)
                if second is not None:
                    defs[key.strip()] = second[0]
        elif line.startswith(_EMP_CSNAME_PREFIX):
            mid_pos = line.find(_EMP_CSNAME_MID, len(_EMP_CSNAME_PREFIX))
            if mid_pos != -1:
                key = line[len(_EMP_CSNAME_PREFIX) : mid_pos].strip()
                val_open = mid_pos + len(_EMP_CSNAME_MID) - 1
                val_parsed = _extract_braced(line, val_open)
                if val_parsed is not None:
                    defs[key] = val_parsed[0]
    return defs


def _strip_latex_comment(line: str) -> str:
    """Strip unescaped `%` comments from one LaTeX line."""
    for i, ch in enumerate(line):
        if ch == "%" and (i == 0 or line[i - 1] != "\\"):
            return line[:i]
    return line


def extract_referenced_val_macros(run_dir: str | Path) -> dict[str, list[str]]:
    """Return `{macro_key: [relative_tex_files_using_it]}` across `paper.tex` and `tables/*.tex`."""
    rdir = Path(run_dir)
    tex_files: list[Path] = []
    if (rdir / "paper.tex").is_file():
        tex_files.append(rdir / "paper.tex")
    tables_dir = rdir / "tables"
    if tables_dir.is_dir():
        tex_files.extend(sorted(tables_dir.glob("*.tex")))

    usage: dict[str, set[str]] = {}
    for tf in tex_files:
        rel = tf.relative_to(rdir).as_posix()
        for raw_ln in tf.read_text(encoding="utf-8", errors="replace").splitlines():
            clean_ln = _strip_latex_comment(raw_ln)
            for m in _VAL_REF_RE.finditer(clean_ln):
                k = m.group(1).strip()
                if k:
                    usage.setdefault(k, set()).add(rel)
    return {k: sorted(v) for k, v in sorted(usage.items())}


def _resolve_dot_path(root_obj: Any, dotted_suffix: str) -> tuple[bool, Any]:
    """Traverse nested dicts/lists using dot-separated tokens (with hyphens/underscores fallback)."""
    if not dotted_suffix:
        return True, root_obj
    parts = dotted_suffix.split(".")
    cur = root_obj
    idx = 0
    while idx < len(parts):
        tok = parts[idx]
        if isinstance(cur, Mapping):
            if tok in cur:
                cur = cur[tok]
                idx += 1
                continue
            # Handle keys containing dots by greedy join check
            matched_compound = False
            for end_j in range(len(parts), idx + 1, -1):
                cand = ".".join(parts[idx:end_j])
                if cand in cur:
                    cur = cur[cand]
                    idx = end_j
                    matched_compound = True
                    break
            if matched_compound:
                continue
            return False, None
        if isinstance(cur, Sequence) and not isinstance(cur, (str, bytes)) and tok.isdigit():
            pos = int(tok)
            if 0 <= pos < len(cur):
                cur = cur[pos]
                idx += 1
                continue
        return False, None
    return True, cur


def detect_study_track(run_dir: str | Path) -> StudyTrack:
    rdir = Path(run_dir)
    if (rdir / "frozen_meta_protocol.json").is_file() or (rdir / "prisma_flow.json").is_file():
        return "meta_analysis"
    if (rdir / "results.json").is_file():
        try:
            r_peek = json.loads((rdir / "results.json").read_text(encoding="utf-8"))
            if isinstance(r_peek, Mapping) and r_peek.get("track") == "meta_analysis":
                return "meta_analysis"
        except (OSError, ValueError):
            pass
    if (rdir / "frozen_protocol.json").is_file():
        return "methodology"
    if (rdir / "frozen_empirical_design.json").is_file() or (rdir / "research_spec.json").is_file():
        return "empirical"
    return "methodology"


def _resolve_producer_script(
    run_dir: Path,
    *,
    track: StudyTrack,
    macro_key: str,
) -> tuple[str, str | None]:
    """Identify the relative producer script inside `run_dir` (or engine module) and its SHA-256."""
    if track == "meta_analysis":
        return "host:src/meta_analysis_engine.py", sha256_file(REPO_ROOT / "src" / "meta_analysis_engine.py")
    if track == "methodology":
        if macro_key.startswith("results.empirical_illustration.") and (run_dir / "generated_empirical.py").is_file():
            return "generated_empirical.py", sha256_file(run_dir / "generated_empirical.py")
        if (run_dir / "generated_sim.py").is_file():
            return "generated_sim.py", sha256_file(run_dir / "generated_sim.py")
        return "host:src/research/phase2_orchestrator.py", None

    # Empirical track
    if macro_key.startswith("data_report."):
        for cand in ("data_engineer_generated.py", "data_engineer_code.py"):
            if (run_dir / cand).is_file():
                return cand, sha256_file(run_dir / cand)
        return "host:src/agents/data_engineer.py", None

    for cand in ("analyst_generated.py", "analysis_engine.py", "analyst_code.py"):
        if (run_dir / cand).is_file():
            return cand, sha256_file(run_dir / cand)
    return "host:src/agents/analyst.py", None


def _extract_claim_cards_list(ledger_obj: Any) -> list[Mapping[str, Any]]:
    if isinstance(ledger_obj, Mapping):
        for k in ("cards", "claims", "claim_cards"):
            val = ledger_obj.get(k)
            if isinstance(val, list):
                return [c for c in val if isinstance(c, Mapping)]
    if isinstance(ledger_obj, list):
        return [c for c in ledger_obj if isinstance(c, Mapping)]
    return []


def _match_governing_claims(
    macro_key: str,
    cards: Sequence[Mapping[str, Any]],
    *,
    card_blobs: Sequence[tuple[str, str]] | None = None,
) -> list[str]:
    matched: list[str] = []
    parts = [p for p in macro_key.split(".") if len(p) >= 4 and p not in ("results", "data_report", "simulation_cells", "named_contrasts")]
    serialized = (
        card_blobs
        if card_blobs is not None
        else [
            (str(c.get("claim_id") or c.get("id") or ""), json.dumps(c, sort_keys=True, default=str))
            for c in cards
            if str(c.get("claim_id") or c.get("id") or "")
        ]
    )
    for cid, blob in serialized:
        if macro_key in blob or any(tok in blob for tok in parts[:2]):
            matched.append(cid)
    if not matched:
        # Fallback to study-wide anchor cards if present
        for cid, _ in serialized[:2]:
            matched.append(cid)
    return matched


def _inspect_design_lock(run_dir: Path, track: StudyTrack) -> dict[str, Any]:
    if (run_dir / "frozen_meta_protocol.json").is_file():
        from qmars.meta_analysis import verify_frozen_meta_protocol

        fmp = run_dir / "frozen_meta_protocol.json"
        m_proto, m_sha, m_ok = verify_frozen_meta_protocol(fmp)
        return {
            "kind": "frozen_meta_protocol",
            "artifact": "frozen_meta_protocol.json",
            "file_sha256": sha256_file(fmp),
            "protocol_sha256": m_sha,
            "canonical_sha256": m_sha,
            "frozen_valid": m_ok,
            "title": m_proto.study_title,
            "dataset": m_proto.dataset_id,
            "synthesis_mode": m_proto.synthesis_mode,
            "preregister": m_proto.preregister,
        }
    if (run_dir / "frozen_protocol.json").is_file():
        fp = run_dir / "frozen_protocol.json"
        raw = json.loads(fp.read_text(encoding="utf-8"))
        proto_dict = raw["protocol"] if isinstance(raw.get("protocol"), dict) else raw
        proto = protocol_from_dict(proto_dict)
        rec_sha = str(raw.get("protocol_sha256") or proto.digest())
        return {
            "kind": "frozen_protocol",
            "artifact": "frozen_protocol.json",
            "file_sha256": sha256_file(fp),
            "protocol_sha256": rec_sha,
            "frozen_valid": verify_frozen(proto, rec_sha),
            "gap_memo_sha256": proto.gap_memo_sha256,
            "title": proto.title,
            "preregister": bool(proto.extra.get("preregister", False)),
        }
    if (run_dir / "frozen_empirical_design.json").is_file():
        from qmars.empirical_design import verify_frozen_empirical_design

        fep = run_dir / "frozen_empirical_design.json"
        emp_design, emp_sha, emp_ok = verify_frozen_empirical_design(fep)
        return {
            "kind": "frozen_empirical_design",
            "artifact": "frozen_empirical_design.json",
            "file_sha256": sha256_file(fep),
            "canonical_sha256": emp_sha,
            "frozen_valid": emp_ok,
            "gap_candidate_sha256": emp_design.gap_candidate_sha256,
            "title": emp_design.title,
            "dataset": emp_design.dataset_name,
            "preregister": emp_design.preregister,
        }
    if (run_dir / "research_spec.json").is_file():
        sp = run_dir / "research_spec.json"
        raw_spec = json.loads(sp.read_text(encoding="utf-8"))
        return {
            "kind": "research_spec",
            "artifact": "research_spec.json",
            "file_sha256": sha256_file(sp),
            "canonical_sha256": spec_hash(raw_spec),
            "title": str(raw_spec.get("title") or raw_spec.get("research_question") or "Empirical Study"),
            "dataset": raw_spec.get("dataset") or raw_spec.get("dataset_name"),
        }
    return {
        "kind": "unlocked",
        "artifact": None,
        "file_sha256": None,
        "track": track,
    }


def build_macro_lineage(
    run_dir: str | Path,
    *,
    track: StudyTrack | None = None,
) -> dict[str, Any]:
    """Compile end-to-end `\val{<key>}` data-chaining map into `macro_lineage.json`."""
    rdir = Path(run_dir)
    eff_track = track or detect_study_track(rdir)
    defs = parse_numbers_tex_definitions(rdir / "numbers.tex")
    referenced = extract_referenced_val_macros(rdir)

    results_p = rdir / "results.json"
    dr_p = rdir / "data_report.json"
    results_obj = json.loads(results_p.read_text(encoding="utf-8")) if results_p.is_file() else {}
    dr_obj = json.loads(dr_p.read_text(encoding="utf-8")) if dr_p.is_file() else {}
    results_sha = sha256_file(results_p)
    dr_sha = sha256_file(dr_p)
    numbers_sha = sha256_file(rdir / "numbers.tex")

    inv_by_key: dict[str, Any] | None = None

    ledger_p = rdir / "claim_ledger.json"
    cards: list[Mapping[str, Any]] = []
    if ledger_p.is_file():
        try:
            cards = _extract_claim_cards_list(json.loads(ledger_p.read_text(encoding="utf-8")))
        except (OSError, ValueError):
            cards = []

    design_lock = _inspect_design_lock(rdir, eff_track)
    design_sha = (
        design_lock.get("protocol_sha256")
        or design_lock.get("canonical_sha256")
        or design_lock.get("file_sha256")
    )

    dataset_id = (
        dr_obj.get("dataset_name")
        or dr_obj.get("dataset")
        or dr_obj.get("empirical_illustration_dataset")
        or ((results_obj.get("empirical_illustration") or {}).get("dataset_id") if isinstance(results_obj, Mapping) else None)
    )
    dataset_sha = (
        dr_obj.get("dataset_sha256")
        or dr_obj.get("input_file_sha256")
        or ((results_obj.get("empirical_illustration") or {}).get("data_sha256") if isinstance(results_obj, Mapping) else None)
    )

    card_blobs: list[tuple[str, str]] = [
        (str(c.get("claim_id") or c.get("id") or ""), json.dumps(c, sort_keys=True, default=str))
        for c in cards
        if str(c.get("claim_id") or c.get("id") or "")
    ]
    producer_cache: dict[str, tuple[str, str | None]] = {}

    macros_map: dict[str, dict[str, Any]] = {}
    unresolved: list[str] = []

    for key, used_in in referenced.items():
        in_numbers = key in defs
        rendered = defs.get(key)
        artifact_source: str | None = None
        artifact_sha: str | None = None
        found_raw = False
        raw_val: Any = None

        if key.startswith("results."):
            artifact_source = "results.json"
            artifact_sha = results_sha
            found_raw, raw_val = _resolve_dot_path(results_obj, key[len("results.") :])
        elif key.startswith("data_report."):
            artifact_source = "data_report.json"
            artifact_sha = dr_sha
            found_raw, raw_val = _resolve_dot_path(dr_obj, key[len("data_report.") :])

        if not found_raw:
            if inv_by_key is None:
                inv_by_key = {}
                if results_obj or dr_obj:
                    for entry in inventory(results_obj, dr_obj, max_macros=8000):
                        inv_by_key[entry.key] = entry
            if key in inv_by_key:
                ent = inv_by_key[key]
                found_raw = True
                raw_val = ent.value
                if artifact_source is None:
                    artifact_source = "data_report.json" if str(ent.source).startswith("data_report") else "results.json"
                    artifact_sha = dr_sha if artifact_source == "data_report.json" else results_sha

        prod_bucket = (
            "emp_illus"
            if (eff_track == "methodology" and key.startswith("results.empirical_illustration."))
            else ("dr" if (eff_track != "methodology" and key.startswith("data_report.")) else "main")
        )
        if prod_bucket not in producer_cache:
            producer_cache[prod_bucket] = _resolve_producer_script(rdir, track=eff_track, macro_key=key)
        prod_script, prod_sha = producer_cache[prod_bucket]
        is_resolved = bool(
            in_numbers
            and rendered is not None
            and "[MISSING:" not in rendered
            and artifact_source is not None
            and artifact_sha is not None
        )
        if not is_resolved:
            unresolved.append(key)

        macros_map[key] = {
            "rendered_value": rendered,
            "raw_json_value": raw_val if found_raw else None,
            "json_leaf_resolved": found_raw,
            "numbers_tex_sha256": numbers_sha,
            "artifact_source": artifact_source,
            "artifact_sha256": artifact_sha,
            "producer_script": prod_script,
            "producer_script_sha256": prod_sha,
            "upstream_design_lock_sha256": design_sha,
            "dataset_id": dataset_id,
            "dataset_sha256": dataset_sha,
            "governing_claim_cards": _match_governing_claims(key, cards, card_blobs=card_blobs),
            "referenced_in": used_in,
            "resolved": is_resolved,
        }

    payload: dict[str, Any] = {
        "schema_version": "v9-macro-lineage/1",
        "generated_at": utc_now_iso(),
        "track": eff_track,
        "numbers_tex_defined_count": len(defs),
        "referenced_macro_count": len(referenced),
        "resolved_macro_count": len(referenced) - len(unresolved),
        "unresolved_macros": unresolved,
        "macros": macros_map,
    }
    (rdir / "macro_lineage.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


# ---------------------------------------------------------------------------
# 4. Artifact Discovery, W3C PROV-O JSON-LD, RO-Crate 1.1 & Audit Dossier
# ---------------------------------------------------------------------------
def _encoding_format_for(rel_path: str) -> str:
    if rel_path.endswith(".json"):
        return "application/json"
    if rel_path.endswith(".jsonl"):
        return "application/x-ndjson"
    if rel_path.endswith(".tex"):
        return "application/x-tex"
    if rel_path.endswith(".bib"):
        return "application/x-bibtex"
    if rel_path.endswith(".pdf"):
        return "application/pdf"
    if rel_path.endswith(".py"):
        return "text/x-python"
    if rel_path.endswith((".yaml", ".yml")):
        return "application/yaml"
    if rel_path.endswith(".md"):
        return "text/markdown"
    return "application/octet-stream"


def _role_for_artifact(rel_path: str) -> str:
    exact_roles = {
        "gap_memo.json": "confirmed_gap_memo",
        "empirical_gap_memo.json": "confirmed_gap_memo",
        "meta_gap_memo.json": "confirmed_gap_memo",
        "frozen_protocol.json": "design_lock",
        "frozen_empirical_design.json": "design_lock",
        "frozen_meta_protocol.json": "design_lock",
        "prisma_flow.json": "prisma_2020_flow_accounting",
        "extraction_audit.json": "fulltext_extraction_provenance_audit",
        "meta_prepared_effects.csv": "harmonized_effect_size_table",
        "v12_meta_review_gate.json": "meta_analysis_review_gate",
        "research_spec.json": "design_lock",
        "generated_sim.py": "simulation_code",
        "generated_empirical.py": "empirical_illustration_code",
        "data_engineer_generated.py": "data_engineering_code",
        "analyst_generated.py": "analysis_code",
        "analysis_engine.py": "analysis_code",
        "sanity_oracle_report.json": "sanity_oracle",
        "data_report.json": "data_report",
        "results.json": "primary_results",
        "numbers.tex": "locked_number_macros",
        "claim_ledger.json": "claim_cards",
        "display_schemas.json": "display_contract",
        "section_contract.json": "section_contract",
        "references.bib": "verified_bibliography",
        "paper.tex": "manuscript_source",
        "paper.pdf": "compiled_manuscript_pdf",
        "run_status.json": "release_gate_status",
        "v8_methods_review_gate.json": "methods_review_gate",
        "v9_empirical_review_gate.json": "empirical_review_gate",
        "venue_parity_report.json": "venue_parity_audit",
        "protocol_fidelity_report.json": "protocol_code_ast_fidelity_audit",
        "symbolic_proof_report.json": "sympy_symbolic_proof_verification",
        "verify_theory.py": "custom_symbolic_proof_script",
        "heterogeneity_placebo_results.json": "empirical_heterogeneity_placebo_battery",
        "editor_decision_letter.json": "adversarial_rr_decision_letter",
        "RESPONSE_TO_REVIEWERS.md": "response_to_reviewers_markdown",
        "RESPONSE_TO_REVIEWERS.pdf": "response_to_reviewers_pdf",
        "sensitivity_results.json": "sensitivity_battery",
        "replication_package/manifest.json": "open_science_replication_manifest",
        "dag_checkpoint.json": "dag_checkpoint",
        "pipeline_trace.jsonl": "execution_hash_chain",
        "env_lock.json": "environment_lock",
        "macro_lineage.json": "macro_data_lineage",
    }
    if rel_path in exact_roles:
        return exact_roles[rel_path]
    if rel_path.startswith("tables/"):
        return "table_display"
    if rel_path.startswith("figures/") or rel_path.endswith(".pdf"):
        return "figure_display"
    return "supporting_artifact"


def collect_pipeline_artifacts(run_dir: Path) -> dict[str, dict[str, Any]]:
    """Collect deterministic SHA-256 checksums for key research artifacts in `run_dir`."""
    candidates: list[str] = [
        "gap_memo.json",
        "empirical_gap_memo.json",
        "meta_gap_memo.json",
        "frozen_protocol.json",
        "frozen_empirical_design.json",
        "frozen_meta_protocol.json",
        "prisma_flow.json",
        "extraction_audit.json",
        "meta_prepared_effects.csv",
        "research_spec.json",
        "generated_sim.py",
        "generated_empirical.py",
        "data_engineer_generated.py",
        "analyst_generated.py",
        "analysis_engine.py",
        "sanity_oracle_report.json",
        "data_report.json",
        "results.json",
        "numbers.tex",
        "claim_ledger.json",
        "display_schemas.json",
        "section_contract.json",
        "references.bib",
        "paper.tex",
        "paper.pdf",
        "run_status.json",
        "v8_methods_review_gate.json",
        "v9_empirical_review_gate.json",
        "v12_meta_review_gate.json",
        "venue_parity_report.json",
        "protocol_fidelity_report.json",
        "prefreeze_benchmark_report.json",
        "symbolic_proof_report.json",
        "verify_theory.py",
        "visual_geometry_report.json",
        "v7_posthoc_falsifier_sonnet_text.json",
        "heterogeneity_placebo_results.json",
        "referee_reports_v11.json",
        "editor_decision_letter.json",
        "RESPONSE_TO_REVIEWERS.md",
        "RESPONSE_TO_REVIEWERS.pdf",
        "sensitivity_results.json",
        "replication_package/manifest.json",
        "dag_checkpoint.json",
        "pipeline_trace.jsonl",
        "env_lock.json",
        "macro_lineage.json",
    ]
    if (run_dir / "tables").is_dir():
        for p in sorted((run_dir / "tables").glob("*.tex")):
            candidates.append(p.relative_to(run_dir).as_posix())
    if (run_dir / "figures").is_dir():
        for p in sorted((run_dir / "figures").glob("*.pdf")):
            candidates.append(p.relative_to(run_dir).as_posix())
    # Top-level empirical figure PDFs (e.g. cau_fig1_forest.pdf), excluding diagnostic/unresolved drafts
    for p in sorted(run_dir.glob("*_fig*.pdf")):
        rel = p.relative_to(run_dir).as_posix()
        if rel not in candidates:
            candidates.append(rel)

    artifacts: dict[str, dict[str, Any]] = {}
    for rel in candidates:
        if rel in _SELF_BUNDLE_FILES:
            continue
        fp = run_dir / rel
        if fp.is_file():
            digest = sha256_file(fp)
            if digest is not None:
                artifacts[rel] = {
                    "sha256": digest,
                    "size_bytes": fp.stat().st_size,
                    "role": _role_for_artifact(rel),
                    "encoding_format": _encoding_format_for(rel),
                }
    return artifacts


def emit_provenance_bundle(
    run_dir: str | Path,
    *,
    track: StudyTrack | None = None,
    repo_root: str | Path | None = None,
) -> dict[str, Any]:
    """Emit W3C PROV-O (`provenance_manifest.json`), RO-Crate 1.1 (`ro-crate-metadata.json`),
    `env_lock.json`, `macro_lineage.json`, and `PIPELINE_TRACE.md` into `run_dir`.
    """
    rdir = Path(run_dir)
    eff_track = track or detect_study_track(rdir)
    env_lock = build_environment_lock(rdir, repo_root=repo_root)
    macro_lineage = build_macro_lineage(rdir, track=eff_track)
    design_lock = _inspect_design_lock(rdir, eff_track)
    artifacts = collect_pipeline_artifacts(rdir)
    now_iso = utc_now_iso()

    # Build W3C PROV-O `@graph`
    graph: list[dict[str, Any]] = [
        {
            "@id": "urn:qmars:agent:unified-kernel",
            "@type": "prov:SoftwareAgent",
            "prov:label": f"QMARS Unified Kernel {KERNEL_VERSION}",
            "qmars:version": env_lock["qmars_version"],
            "qmars:git_sha": env_lock["git_sha"],
        }
    ]

    # Populate `prov:Activity` nodes from `dag_checkpoint.json` if available
    ckpt_p = rdir / "dag_checkpoint.json"
    output_to_activity: dict[str, str] = {}
    activity_inputs: dict[str, list[str]] = {}
    if ckpt_p.is_file():
        try:
            ckpt = json.loads(ckpt_p.read_text(encoding="utf-8"))
            for nid, rec in (ckpt.get("records") or {}).items():
                if not isinstance(rec, Mapping):
                    continue
                act_id = f"urn:qmars:activity:{nid}"
                in_keys = sorted((rec.get("input_digests") or {}).keys())
                out_keys = sorted((rec.get("output_digests") or {}).keys())
                activity_inputs[act_id] = in_keys
                for ok in out_keys:
                    output_to_activity[ok] = act_id
                graph.append(
                    {
                        "@id": act_id,
                        "@type": "prov:Activity",
                        "prov:label": f"Stage {nid}",
                        "prov:startedAtTime": rec.get("started_at"),
                        "prov:endedAtTime": rec.get("finished_at"),
                        "prov:wasAssociatedWith": "urn:qmars:agent:unified-kernel",
                        "prov:used": [f"urn:qmars:entity:{ik}" for ik in in_keys],
                        "qmars:status": rec.get("status"),
                    }
                )
        except (OSError, ValueError):
            pass

    if not any(g.get("@type") == "prov:Activity" for g in graph):
        fallback_act = f"urn:qmars:activity:{eff_track}-pipeline"
        graph.append(
            {
                "@id": fallback_act,
                "@type": "prov:Activity",
                "prov:label": f"QMARS {eff_track} research pipeline",
                "prov:endedAtTime": now_iso,
                "prov:wasAssociatedWith": "urn:qmars:agent:unified-kernel",
            }
        )
        for rel in artifacts:
            output_to_activity[rel] = fallback_act

    # Derive canonical upstream dependencies for key artifacts
    default_derivations: dict[str, tuple[str, ...]] = {
        "results.json": ("frozen_protocol.json", "research_spec.json", "data_report.json", "generated_sim.py"),
        "numbers.tex": ("results.json", "data_report.json"),
        "claim_ledger.json": ("results.json", "data_report.json", "frozen_protocol.json", "research_spec.json"),
        "paper.tex": ("numbers.tex", "claim_ledger.json", "display_schemas.json", "references.bib"),
        "paper.pdf": ("paper.tex", "numbers.tex", "references.bib"),
        "macro_lineage.json": ("paper.tex", "numbers.tex", "results.json", "data_report.json", "claim_ledger.json"),
    }

    for rel, meta in artifacts.items():
        ent: dict[str, Any] = {
            "@id": f"urn:qmars:entity:{rel}",
            "@type": "prov:Entity",
            "prov:label": rel,
            "qmars:role": meta["role"],
            "qmars:sha256": meta["sha256"],
            "qmars:size_bytes": meta["size_bytes"],
        }
        act_id = output_to_activity.get(rel)
        if act_id:
            ent["prov:wasGeneratedBy"] = act_id
        derived = [d for d in default_derivations.get(rel, ()) if d in artifacts]
        if not derived and act_id and act_id in activity_inputs:
            derived = [d for d in activity_inputs[act_id] if d in artifacts and d != rel]
        if derived:
            ent["prov:wasDerivedFrom"] = [f"urn:qmars:entity:{d}" for d in derived]
        graph.append(ent)

    prov_manifest: dict[str, Any] = {
        "@context": "https://www.w3.org/ns/prov.jsonld",
        "schema_version": "v9-w3c-prov/1",
        "generated_at": now_iso,
        "track": eff_track,
        "design_lock": design_lock,
        "environment": {
            "qmars_version": env_lock["qmars_version"],
            "kernel_version": env_lock["kernel_version"],
            "git_sha": env_lock["git_sha"],
            "python_version": env_lock["python_version"],
        },
        "macro_summary": {
            "referenced_macro_count": macro_lineage["referenced_macro_count"],
            "resolved_macro_count": macro_lineage["resolved_macro_count"],
            "unresolved_macros": macro_lineage["unresolved_macros"],
        },
        "artifacts": artifacts,
        "@graph": graph,
    }
    prov_path = rdir / "provenance_manifest.json"
    prov_path.write_text(json.dumps(prov_manifest, indent=2) + "\n", encoding="utf-8")
    prov_sha = sha256_file(prov_path)

    # Emit RO-Crate 1.1 Metadata (`ro-crate-metadata.json`)
    ro_graph: list[dict[str, Any]] = [
        {
            "@id": "ro-crate-metadata.json",
            "@type": "CreativeWork",
            "conformsTo": {"@id": "https://w3id.org/ro/crate/1.1"},
            "about": {"@id": "./"},
        },
        {
            "@id": "./",
            "@type": "Dataset",
            "name": str(design_lock.get("title") or f"QMARS {eff_track.title()} Study"),
            "description": f"Cryptographically traceable QMARS {eff_track} research pipeline bundle.",
            "datePublished": now_iso,
            "hasPart": [{"@id": rel} for rel in sorted(artifacts)] + [{"@id": "provenance_manifest.json"}],
        },
        {
            "@id": "provenance_manifest.json",
            "@type": "File",
            "name": "W3C PROV-O Provenance Manifest",
            "encodingFormat": "application/ld+json",
            "sha256": prov_sha,
        },
    ]
    for rel, meta in sorted(artifacts.items()):
        ro_graph.append(
            {
                "@id": rel,
                "@type": "File",
                "name": rel,
                "description": meta["role"],
                "encodingFormat": meta["encoding_format"],
                "contentSize": str(meta["size_bytes"]),
                "sha256": meta["sha256"],
            }
        )
    ro_crate = {
        "@context": "https://w3id.org/ro/crate/1.1/context",
        "@graph": ro_graph,
    }
    (rdir / "ro-crate-metadata.json").write_text(json.dumps(ro_crate, indent=2) + "\n", encoding="utf-8")

    # Emit human-readable Markdown dossier (`PIPELINE_TRACE.md`)
    trace_count = 0
    trace_ok = True
    if (rdir / "pipeline_trace.jsonl").is_file():
        trace_count, trace_errs = PipelineTraceLedger.verify_chain(rdir / "pipeline_trace.jsonl")
        trace_ok = len(trace_errs) == 0

    run_released: bool | None = None
    if (rdir / "run_status.json").is_file():
        try:
            run_released = bool(json.loads((rdir / "run_status.json").read_text(encoding="utf-8")).get("released"))
        except (OSError, ValueError):
            run_released = None

    md_lines: list[str] = [
        "# QMARS Cryptographic Pipeline Traceability Dossier",
        "",
        f"- **Study Title**: {design_lock.get('title') or 'Untitled Study'}",
        f"- **Study Track**: `{eff_track}`",
        f"- **Generated At (UTC)**: `{now_iso}`",
        f"- **QMARS / Kernel Version**: `{env_lock['qmars_version']}` / `{env_lock['kernel_version']}`",
        f"- **Git Commit SHA**: `{env_lock['git_sha'] or 'untracked'}`",
        f"- **Release Gate Status**: `{run_released}`",
        f"- **W3C PROV-O Manifest SHA-256**: `{prov_sha}`",
        "",
        "## 1. Design Lock",
        "",
        f"- **Lock Type**: `{design_lock.get('kind')}`",
        f"- **Artifact**: `{design_lock.get('artifact')}`",
        f"- **File SHA-256**: `{design_lock.get('file_sha256')}`",
    ]
    if design_lock.get("protocol_sha256"):
        md_lines.append(f"- **Canonical Protocol SHA-256**: `{design_lock['protocol_sha256']}`")
    if design_lock.get("canonical_sha256"):
        md_lines.append(f"- **Canonical Spec SHA-256**: `{design_lock['canonical_sha256']}`")

    md_lines.extend(
        [
            "",
            "## 2. Hash-Chained Execution Ledger",
            "",
            f"- **Recorded Stage Events**: `{trace_count}`",
            f"- **Hash-Chain Continuity Verified**: `{trace_ok}`",
            "",
            "## 3. Locked `\\val{}` Macro Data-Chaining",
            "",
            f"- **Macros Defined in `numbers.tex`**: `{macro_lineage['numbers_tex_defined_count']}`",
            f"- **Macros Referenced in Manuscript & Tables**: `{macro_lineage['referenced_macro_count']}`",
            f"- **Macros Cryptographically Chained to JSON & Producer Script**: `{macro_lineage['resolved_macro_count']}`",
            f"- **Unresolved Macros**: `{len(macro_lineage['unresolved_macros'])}`",
            "",
            "| Macro Key | Rendered | Source Artifact | Producer Script |",
            "| :--- | :--- | :--- | :--- |",
        ]
    )
    for m_key, m_info in list(macro_lineage["macros"].items())[:25]:
        rend = str(m_info.get("rendered_value") or "").replace("|", "\\|")
        md_lines.append(
            f"| `{m_key}` | `{rend}` | `{m_info.get('artifact_source')}` | `{m_info.get('producer_script')}` |"
        )
    if len(macro_lineage["macros"]) > 25:
        md_lines.append(
            f"| *(+{len(macro_lineage['macros']) - 25} more in `macro_lineage.json`)* | ... | ... | ... |"
        )

    md_lines.extend(
        [
            "",
            "## 4. Sealed Artifact Checksums (SHA-256)",
            "",
            "| Artifact | Role | Bytes | SHA-256 |",
            "| :--- | :--- | ---: | :--- |",
        ]
    )
    for rel, meta in sorted(artifacts.items()):
        md_lines.append(f"| `{rel}` | `{meta['role']}` | {meta['size_bytes']} | `{meta['sha256']}` |")
    md_lines.append("")
    (rdir / "PIPELINE_TRACE.md").write_text("\n".join(md_lines), encoding="utf-8")

    return {
        "track": eff_track,
        "provenance_manifest": str(prov_path),
        "provenance_manifest_sha256": prov_sha,
        "ro_crate_metadata": str(rdir / "ro-crate-metadata.json"),
        "macro_lineage": str(rdir / "macro_lineage.json"),
        "env_lock": str(rdir / "env_lock.json"),
        "pipeline_trace_md": str(rdir / "PIPELINE_TRACE.md"),
        "n_artifacts": len(artifacts),
        "referenced_macros": macro_lineage["referenced_macro_count"],
        "unresolved_macros": macro_lineage["unresolved_macros"],
    }


# ---------------------------------------------------------------------------
# 5. Offline Cryptographic Verifier (`verify_pipeline_bundle`)
# ---------------------------------------------------------------------------
def _verify_single_run_dir(
    rdir: Path,
    *,
    emit_if_missing: bool = False,
) -> dict[str, Any]:
    errors: list[str] = []
    warnings: list[str] = []

    prov_p = rdir / "provenance_manifest.json"
    ro_p = rdir / "ro-crate-metadata.json"
    ml_p = rdir / "macro_lineage.json"
    env_p = rdir / "env_lock.json"

    if emit_if_missing and not prov_p.is_file():
        emit_provenance_bundle(rdir)

    for req_p in (prov_p, ro_p, ml_p, env_p):
        if not req_p.is_file():
            errors.append(f"Missing required provenance artifact: {req_p.name}")

    if errors:
        return {
            "verified": False,
            "track": detect_study_track(rdir),
            "run_dir": str(rdir),
            "n_artifacts_checked": 0,
            "n_macros_verified": 0,
            "n_trace_events_verified": 0,
            "errors": errors,
            "warnings": warnings,
        }

    try:
        prov = json.loads(prov_p.read_text(encoding="utf-8"))
        ro_crate = json.loads(ro_p.read_text(encoding="utf-8"))
        macro_lin = json.loads(ml_p.read_text(encoding="utf-8"))
        json.loads(env_p.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return {
            "verified": False,
            "track": detect_study_track(rdir),
            "run_dir": str(rdir),
            "n_artifacts_checked": 0,
            "n_macros_verified": 0,
            "n_trace_events_verified": 0,
            "errors": [f"Malformed JSON in provenance bundle: {exc}"],
            "warnings": warnings,
        }

    track = str(prov.get("track") or detect_study_track(rdir))
    if prov.get("@context") != "https://www.w3.org/ns/prov.jsonld":
        errors.append(f"Invalid W3C PROV-O @context in provenance_manifest.json: {prov.get('@context')!r}")
    if ro_crate.get("@context") != "https://w3id.org/ro/crate/1.1/context":
        errors.append(f"Invalid RO-Crate 1.1 @context in ro-crate-metadata.json: {ro_crate.get('@context')!r}")

    # 1. Verify cryptographic design lock
    dlock = prov.get("design_lock") or {}
    if (rdir / "frozen_protocol.json").is_file():
        try:
            raw_fp = json.loads((rdir / "frozen_protocol.json").read_text(encoding="utf-8"))
            proto_dict = raw_fp["protocol"] if isinstance(raw_fp.get("protocol"), dict) else raw_fp
            proto = protocol_from_dict(proto_dict)
            rec_proto_sha = str(raw_fp.get("protocol_sha256") or "")
            live_proto_sha = proto.digest()
            if not verify_frozen(proto, rec_proto_sha):
                errors.append(
                    f"frozen_protocol.json failed verify_frozen() integrity check "
                    f"(recorded={rec_proto_sha[:16]}... != recomputed={live_proto_sha[:16]}...)"
                )
            if dlock.get("protocol_sha256") and dlock["protocol_sha256"] != live_proto_sha:
                errors.append(
                    f"frozen_protocol.json canonical SHA-256 mismatch "
                    f"(manifest={dlock['protocol_sha256'][:16]}... != live={live_proto_sha[:16]}...)"
                )
            if (rdir / "results.json").is_file():
                res_obj = json.loads((rdir / "results.json").read_text(encoding="utf-8"))
                res_psha = res_obj.get("protocol_sha256")
                if res_psha and res_psha != live_proto_sha:
                    errors.append(
                        f"results.json protocol_sha256 ({str(res_psha)[:16]}...) does not match "
                        f"frozen_protocol.json ({live_proto_sha[:16]}...)"
                    )
        except Exception as exc:  # noqa: BLE001
            errors.append(f"frozen_protocol.json cryptographic verification failed: {exc}")
    elif (rdir / "frozen_meta_protocol.json").is_file():
        from qmars.meta_analysis import verify_frozen_meta_protocol

        _, live_meta_sha, meta_ok = verify_frozen_meta_protocol(rdir / "frozen_meta_protocol.json")
        if not meta_ok:
            errors.append("frozen_meta_protocol.json failed verify_frozen_meta_protocol() SHA-256 check")
        if dlock.get("protocol_sha256") and dlock["protocol_sha256"] != live_meta_sha:
            errors.append("frozen_meta_protocol.json canonical SHA-256 mismatch against sealed design_lock")
        if (rdir / "results.json").is_file():
            res_obj = json.loads((rdir / "results.json").read_text(encoding="utf-8"))
            res_psha = res_obj.get("protocol_sha256")
            if res_psha and res_psha != live_meta_sha:
                errors.append(
                    f"results.json protocol_sha256 ({str(res_psha)[:16]}...) does not match "
                    f"frozen_meta_protocol.json ({live_meta_sha[:16]}...)"
                )
    elif (rdir / "frozen_empirical_design.json").is_file():
        from qmars.empirical_design import verify_frozen_empirical_design

        _, live_emp_sha, emp_ok = verify_frozen_empirical_design(rdir / "frozen_empirical_design.json")
        if not emp_ok:
            errors.append("frozen_empirical_design.json failed verify_frozen_empirical_design() SHA-256 check")
        if dlock.get("canonical_sha256") and dlock["canonical_sha256"] != live_emp_sha:
            errors.append("frozen_empirical_design.json canonical SHA-256 mismatch against sealed design_lock")
        if (rdir / "research_spec.json").is_file():
            try:
                rspec = json.loads((rdir / "research_spec.json").read_text(encoding="utf-8"))
                if rspec.get("design_lock_sha256") and rspec["design_lock_sha256"] != live_emp_sha:
                    errors.append("research_spec.json design_lock_sha256 does not match frozen_empirical_design.json")
            except (OSError, ValueError) as exc:
                errors.append(f"research_spec.json parse failure: {exc}")
    elif (rdir / "research_spec.json").is_file():
        live_spec_file_sha = sha256_file(rdir / "research_spec.json")
        if dlock.get("file_sha256") and dlock["file_sha256"] != live_spec_file_sha:
            errors.append("research_spec.json SHA-256 mismatch against sealed design_lock")
        try:
            raw_spec = json.loads((rdir / "research_spec.json").read_text(encoding="utf-8"))
            live_canon = spec_hash(raw_spec)
            if dlock.get("canonical_sha256") and dlock["canonical_sha256"] != live_canon:
                errors.append("research_spec.json canonical spec_hash mismatch against sealed design_lock")
        except (OSError, ValueError) as exc:
            errors.append(f"research_spec.json parse failure: {exc}")

    # 2. Verify append-only execution hash chain if present
    n_trace_events = 0
    if (rdir / "pipeline_trace.jsonl").is_file():
        n_trace_events, chain_errs = PipelineTraceLedger.verify_chain(rdir / "pipeline_trace.jsonl")
        errors.extend(chain_errs)

    # 3. Verify every sealed artifact SHA-256 in provenance_manifest.json & ro-crate-metadata.json
    sealed_artifacts = prov.get("artifacts") or {}
    n_checked = 0
    for rel, meta in sorted(sealed_artifacts.items()):
        fp = rdir / rel
        if not fp.is_file():
            errors.append(f"Missing sealed artifact on disk: {rel}")
            continue
        live_sha = sha256_file(fp)
        expected_sha = meta.get("sha256")
        n_checked += 1
        if live_sha != expected_sha:
            errors.append(
                f"Artifact tampered after provenance seal: {rel} "
                f"(sealed={str(expected_sha)[:16]}... != disk={str(live_sha)[:16]}...)"
            )

    for node in ro_crate.get("@graph") or []:
        if isinstance(node, Mapping) and node.get("@type") == "File":
            fid = str(node.get("@id") or "")
            if not fid:
                continue
            fp = rdir / fid
            if not fp.is_file():
                errors.append(f"RO-Crate File entry missing on disk: {fid}")
                continue
            live_sha = sha256_file(fp)
            if node.get("sha256") and live_sha != node.get("sha256"):
                errors.append(f"RO-Crate File SHA-256 mismatch for {fid}")

    # 4. Verify live `\val{}` macro data-chaining across paper.tex & tables/*.tex
    live_defs = parse_numbers_tex_definitions(rdir / "numbers.tex")
    live_refs = extract_referenced_val_macros(rdir)
    recorded_macros = macro_lin.get("macros") or {}
    n_macros_ok = 0

    for tex_rel in ["paper.tex"] + (
        [p.relative_to(rdir).as_posix() for p in sorted((rdir / "tables").glob("*.tex"))]
        if (rdir / "tables").is_dir()
        else []
    ):
        tp = rdir / tex_rel
        if tp.is_file():
            txt = tp.read_text(encoding="utf-8", errors="replace")
            if "[MISSING:" in txt:
                errors.append(f"Unresolved [MISSING:...] token found in {tex_rel}")

    for m_key in live_refs:
        if m_key not in live_defs:
            errors.append(f"Referenced macro \\val{{{m_key}}} is undefined in numbers.tex")
            continue
        rec = recorded_macros.get(m_key)
        if not isinstance(rec, Mapping):
            errors.append(f"Referenced macro \\val{{{m_key}}} is absent from macro_lineage.json")
            continue
        if not rec.get("resolved"):
            errors.append(f"Referenced macro \\val{{{m_key}}} is marked unresolved in macro_lineage.json")
            continue
        src_art = rec.get("artifact_source")
        if src_art not in ("results.json", "data_report.json") or not (rdir / str(src_art)).is_file():
            errors.append(f"Macro \\val{{{m_key}}} lacks valid upstream artifact_source ({src_art!r})")
            continue
        n_macros_ok += 1

    # 5. V10 M5 Cryptographic `paper_pdf_sha256` Binding Verification across Audit/Review/Parity Artifacts (`L12` fix)
    pdf_file = rdir / "paper.pdf"
    if pdf_file.is_file():
        live_pdf_sha = sha256_file(pdf_file)
        bound_audit_files = (
            "v7_posthoc_falsifier.json",
            "v7_posthoc_falsifier_anthropic.json",
            "v7_posthoc_falsifier_sonnet_text.json",
            "v7_posthoc_falsifier_gemini.json",
            "v7_posthoc_falsifier_deepseek.json",
            "v8_methods_review_gate.json",
            "v9_empirical_review_gate.json",
            "venue_parity_report.json",
        )
        for afname in bound_audit_files:
            af_p = rdir / afname
            if not af_p.is_file():
                continue
            try:
                af_obj = json.loads(af_p.read_text(encoding="utf-8"))
            except (OSError, ValueError) as exc:
                errors.append(f"Malformed audit artifact {afname}: {exc}")
                continue
            if not isinstance(af_obj, Mapping):
                continue
            rec_pdf_sha = str(af_obj.get("paper_pdf_sha256") or "").strip()
            if rec_pdf_sha and live_pdf_sha and rec_pdf_sha != live_pdf_sha:
                errors.append(
                    f"Stale audit artifact {afname}: bound paper_pdf_sha256 ({rec_pdf_sha[:16]}...) "
                    f"!= live paper.pdf ({live_pdf_sha[:16]}...) -- post-audit PDF recompile detected!"
                )

    sym_p = rdir / "symbolic_proof_report.json"
    if sym_p.is_file():
        try:
            sym_obj = json.loads(sym_p.read_text(encoding="utf-8"))
            if not bool(sym_obj.get("verified", False)):
                errors.append("symbolic_proof_report.json reports verified=False (failed SymPy proof or custom verify_theory.py)")
        except (OSError, ValueError) as exc:
            errors.append(f"symbolic_proof_report.json parse failure: {exc}")

    return {
        "verified": len(errors) == 0,
        "track": track,
        "run_dir": str(rdir),
        "n_artifacts_checked": n_checked,
        "n_macros_verified": n_macros_ok,
        "n_trace_events_verified": n_trace_events,
        "errors": errors,
        "warnings": warnings,
    }


def verify_pipeline_bundle(
    run_dir: str | Path,
    *,
    emit_if_missing: bool = False,
) -> dict[str, Any]:
    """Offline (`$0` API) cryptographic verifier for a run/candidate directory (or Phase 2 session dir)."""
    rdir = Path(run_dir)
    if not rdir.is_dir():
        return {
            "verified": False,
            "track": "unknown",
            "run_dir": str(rdir),
            "n_artifacts_checked": 0,
            "n_macros_verified": 0,
            "n_trace_events_verified": 0,
            "errors": [f"Run directory does not exist: {rdir}"],
            "warnings": [],
        }

    # If pointed at a multi-candidate Phase 2 session root, verify all confirmed candidate directories
    sess_p = rdir / "session_state.json"
    if (
        sess_p.is_file()
        and not (rdir / "frozen_protocol.json").is_file()
        and not (rdir / "research_spec.json").is_file()
        and not (rdir / "results.json").is_file()
    ):
        state = json.loads(sess_p.read_text(encoding="utf-8"))
        confirmed = [str(x) for x in (state.get("confirmed_candidate_ids") or [])]
        cdirs = state.get("candidate_dirs") or {}
        targets = [Path(cdirs[cid]) for cid in confirmed if cid in cdirs]
        if not targets:
            return {
                "verified": False,
                "track": "methodology",
                "run_dir": str(rdir),
                "n_artifacts_checked": 0,
                "n_macros_verified": 0,
                "n_trace_events_verified": 0,
                "errors": [f"Session directory {rdir} has no confirmed candidate directories to verify."],
                "warnings": [],
            }
        sub_reports = [_verify_single_run_dir(td, emit_if_missing=emit_if_missing) for td in targets]
        all_errs = [f"[{Path(r['run_dir']).name}] {e}" for r in sub_reports for e in r["errors"]]
        return {
            "verified": all(r["verified"] for r in sub_reports),
            "track": "methodology_session",
            "run_dir": str(rdir),
            "n_artifacts_checked": sum(r["n_artifacts_checked"] for r in sub_reports),
            "n_macros_verified": sum(r["n_macros_verified"] for r in sub_reports),
            "n_trace_events_verified": sum(r["n_trace_events_verified"] for r in sub_reports),
            "candidates": sub_reports,
            "errors": all_errs,
            "warnings": [w for r in sub_reports for w in r["warnings"]],
        }

    return _verify_single_run_dir(rdir, emit_if_missing=emit_if_missing)
